"""Compact parent-pointer search with compiled sparse reservation-price expansion.

Geometry and final columns remain owned by the simulator. Numeric successor scans,
label writes, expiry and reservation unions are compiled. Best-first uses a Python
priority queue; forward DP uses waypoint buckets. Timed footprints use exact clocks
and a fresh row table each pricing call.
"""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from collections.abc import Mapping, Sequence
import math
import sys
import time
from typing import AbstractSet, TYPE_CHECKING

if TYPE_CHECKING:
    import cython

import numpy as np

from ..route_cost import evaluate_cost, level_altitude_s
from ..route_domain import RowKey
from .model import SearchSettings
from .model import Route
from .search import Cell, ZetaGraph, SearchResult
from .geometry import volume_spatial_cells
from .history import PriceHistory as PythonPriceHistory
from .history_guard import HistoryGuard
from .price_floor import (
    prepare_price_floor, price_floor, snap_certificate, snap_prices, snapped_lower_bound,
)
from .multi_route import (
    SpatiallyDistinctPool, multi_route_pool_eligible, multi_route_snapped_cutoff,
)
from .kernel import (
    apply_timed_edge, build_successor_scan, evaluate_edge, partition_expired,
    prepare_timed_edge, prepare_windowed_edge, write_label,
)
from .timing import edge_end_times
from .priority import ClosestFirstQueue, PruningQueue
from .forward import ForwardFrontier, ForwardLimit, ForwardTopology


class _QueuedDestinationStop(Exception):
    """Interrupt a successor batch while its pre-pop bound still covers all siblings."""


class _Labels:
    """Growing numeric prefix storage; paths and reservation unions are never copied here."""

    def __init__(self, compiled: bool = False, native: bool = False) -> None:
        """Allocate a small initial arena that grows only when surviving labels need it."""
        self.ints = np.empty((7, 1024), dtype=np.int64)
        self.floats = np.empty((4, 1024), dtype=np.float64)
        self.int_view = memoryview(self.ints)
        self.float_view = memoryview(self.floats)
        self.retired: list[int] = []
        self.floors: list[float] = []
        self.size = 0
        self.compiled = compiled
        self.native = native

    def add(
        self, node: cython.Py_ssize_t, parent: cython.Py_ssize_t,
        context: cython.Py_ssize_t, paid: cython.Py_ssize_t, sequence: cython.Py_ssize_t,
        terminal: bool, first: bool, stamp: float, length: float, positive: float,
        canonical_length: float, retired: object, floor: float = -math.inf,
    ) -> cython.Py_ssize_t:
        """Store one surviving prefix while retaining its arbitrary-size signed charge.

        Parameters
        ------------
        - node (Py_ssize_t): current waypoint index.
        - parent (Py_ssize_t): previous label index, or -1 at a root.
        - context (Py_ssize_t): departure and endpoint-choice context index.
        - paid (Py_ssize_t): interned live reservation-set index.
        - sequence (Py_ssize_t): exact segment-length sequence index.
        - terminal (bool): whether the destination endpoint role was used.
        - first (bool): whether the first horizontal segment is still pending.
        - stamp (float): exact prefix arrival timestamp.
        - length (float): sequentially accumulated physical length.
        - positive (float): accumulated nonnegative reservation charge.
        - canonical_length (float): separately accumulated builder length.
        - retired (object): Python integer charge; must never be narrowed to a C integer.
        - floor (float): inherited completion-cost lower bound.

        Return
        --------
        - output (Py_ssize_t): stable index of the stored prefix.
        """
        index: cython.Py_ssize_t = self.size
        if index == self.ints.shape[1]:
            ints = np.empty((7, index * 2), dtype=np.int64)
            floats = np.empty((4, index * 2), dtype=np.float64)
            ints[:, :index], floats[:, :index] = self.ints, self.floats
            self.ints, self.floats = ints, floats
            self.int_view = memoryview(self.ints)
            self.float_view = memoryview(self.floats)
        if self.native:
            integer_view: cython.longlong[:, ::1] = self.int_view
            float_view: cython.double[:, ::1] = self.float_view
            integer_view[0, index] = node
            integer_view[1, index] = parent
            integer_view[2, index] = context
            integer_view[3, index] = paid
            integer_view[4, index] = sequence
            integer_view[5, index] = terminal
            integer_view[6, index] = first
            float_view[0, index] = stamp
            float_view[1, index] = length
            float_view[2, index] = positive
            float_view[3, index] = canonical_length
        elif self.compiled:
            write_label(self.ints, self.floats, index, node, parent, context, paid,
                        sequence, terminal, first, stamp, length, positive, canonical_length)
        else:
            self.ints[:, index] = node, parent, context, paid, sequence, terminal, first
            self.floats[:, index] = stamp, length, positive, canonical_length
        self.retired.append(retired)
        self.floors.append(floor)
        self.size += 1
        return index

    def path(self, label: cython.Py_ssize_t, cells: tuple[Cell, ...]) -> tuple[Cell, ...]:
        """Reconstruct a physical path only when canonical sink validation requires it."""
        path = []
        integer_view: cython.longlong[:, ::1] = self.int_view
        index: cython.Py_ssize_t = label
        while index >= 0:
            path.append(cells[integer_view[0, index]])
            index = integer_view[1, index]
        return tuple(reversed(path))


class _RowTable:
    """Sparse exact cell/time prices and forbidden rows, grouped by spatial cell."""

    def __init__(
        self, prices: Mapping[RowKey, float], forbidden: AbstractSet[RowKey],
    ) -> None:
        """Pack nonzero prices and all hard exclusions into stable integer row ids."""
        self.rows = tuple(prices) + tuple(row for row in forbidden if row not in prices)
        self.ids = {row: index for index, row in enumerate(self.rows)}
        self.blocked = np.array([row in forbidden for row in self.rows], dtype=np.bool_)
        self.positive = np.array([max(0.0, prices.get(row, 0.0)) for row in self.rows])
        groups: defaultdict[tuple[int, int, int], list[tuple[int, int]]] = defaultdict(list)
        for index, row in enumerate(self.rows):
            if row.kind == "cell":
                groups[row[1:4]].append((row.step, index))
        self.spaces = {space: index for index, space in enumerate(groups)}
        offsets, steps, ids = [0], [], []
        for values in groups.values():
            for step, row in sorted(values):
                steps.append(step)
                ids.append(row)
            offsets.append(len(steps))
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.steps = np.asarray(steps, dtype=np.int64)
        self.row_ids = np.asarray(ids, dtype=np.int64)
        self.marks = np.zeros(len(self.rows), dtype=np.int64)
        self.generation = 0


def search_compact(
    graph: ZetaGraph, duals: Mapping[RowKey, float], settings: SearchSettings,
    *, known_routes: Sequence[Route] = (), forbidden_rows: AbstractSet[RowKey] = frozenset(),
    deadline: float | None = None, _native_loop: bool = False,
    _compiled_history_type: type | None = None,
    _compiled_coverage_type: type | None = None,
    _compiled_state_type: type | None = None,
    _compiled_queue_type: type | None = None,
    _compiled_suffix_type: type | None = None,
) -> SearchResult:
    """Price the declared universe with compact prefixes and compiled exact row unions.

    Parameters
    ------------
    - graph (ZetaGraph): simulator-owned finite route universe and geometry authority.
    - duals (Mapping[RowKey, float]): frozen finite prices; signed values remain unchanged.
    - settings (SearchSettings): objective, tolerance and optional target cost.
    - known_routes (Sequence[Route]): candidate incumbents, independently recanonicalized.
    - forbidden_rows (AbstractSet[RowKey]): unavailable capacity rows, including zero-price rows.
    - deadline (float | None): monotonic cutoff; incomplete work retains a valid frontier bound.
    - _native_loop (bool): use direct typed-buffer label writes in the compiled extension.
    - _compiled_history_type (type | None): exact history helper built into the same native
      binary; selected only by the explicit compiled_history option.
    - _compiled_coverage_type (type | None): persistent coverage helper built into the same
      binary; selected only by the explicit compiled_route_coverage option.
    - _compiled_state_type (type | None): native exact state-key index, independent of
      traversal or connection geometry; selected by native_state_index.
    - _compiled_queue_type (type | None): native typed-buffer best-first queue built into
      the same native binary.
    - _compiled_suffix_type (type | None): native typed-memoryview SuffixTableBound helper
      built into the same native binary.

    Return
    --------
    - output (SearchResult): feasible best route, safe reduced-cost upper bound and status.
      Geometry preparation and first-use compilation are included in its wall time.
    """
    started = time.perf_counter()
    if (deadline is not None and not math.isfinite(deadline)):
        raise ValueError("flight dual and deadline must be finite")
    prices = {RowKey(row): float(value) for row, value in duals.items() if value != 0.0}
    if any(not math.isfinite(value) for value in prices.values()):
        raise ValueError("row prices must be finite")
    forbidden_rows = frozenset(RowKey(row) for row in forbidden_rows)
    # Labels, floors and histories see only the search vector; incumbents use both.
    exact_prices, snap = prices, None
    if graph.options.price_snap:
        prices, snap = snap_prices(exact_prices, settings.epsilon)
        if not snap.rows:
            prices, snap = exact_prices, None
    negative, price_error = prepare_price_floor(prices.values())
    cfg, fg = graph.cfg, graph.fg
    model = settings.model
    best: float = math.inf
    reported, reported_cost, reported_improves = None, math.inf, False
    exact_claim_prices: dict[frozenset[RowKey], float] = {}
    pricing_margin: float = (settings.target_cost or 0.0)
    improvement_tolerance: float = settings.epsilon
    gain_stop: float = settings.gain_stop
    early_return: bool = graph.options.early_return and settings.target_cost is not None
    # Prefixes at or above ``limit`` are discarded: the incumbent, or also the pricing target
    # under target_cutoff. Withheld negative prices can lower a route by at most their total,
    # so the snapped-space target is raised by it; finish() re-derives the full-price bound.
    cut: float = (pricing_margin - (0.0 if snap is None else snap.negative_mass)
                  if early_return and graph.options.target_cutoff else math.inf)
    limit: float = cut
    incumbent = None
    known_canonical: set[Route] = set()
    distinct_pool = (
        SpatiallyDistinctPool(settings.max_routes, settings.max_spatial_overlap)
        if settings.max_routes > 1
        else None
    )
    first_hit_expanded: cython.Py_ssize_t = -1
    opt_expanded: cython.Py_ssize_t = -1
    proven_optimal: bool = False
    claim_prices: dict[frozenset[RowKey], float] = {}
    if graph.options.compiled_route_coverage:
        if _native_loop and _compiled_coverage_type is not None:
            if not isinstance(graph.route_coverage, _compiled_coverage_type):
                graph.route_coverage = _compiled_coverage_type(graph.route_coverage.max_routes)
        elif deadline is None or time.perf_counter() < deadline:
            raise RuntimeError("compiled_route_coverage requires the prepared native coverage helper")
        # Expired native loading returns the ordinary interrupted-setup bound below;
        # the existing deadline checks prohibit a search with an uncompiled helper.
    route_prices = graph.route_coverage.bind(prices) if graph.options.route_coverage_cache else None
    check_queued = graph.options.queue_destination_check and (
        early_return or settings.target_cost is None
    )
    queued_checks = 0
    queued_check_s = 0.0
    early_candidate_ready = False
    expanded = generated = edge_evaluations = successor_pops = 0
    tol: float = min(1e-7, settings.epsilon * 0.1)
    global_floor = (
        _zeta_price_floor(0.0, 0.0, negative, price_error, tol)  # noqa: F821
        if _native_loop
        else price_floor(0.0, 0.0, negative, price_error, tol)
    )
    forward_dp = graph.options.traversal == "forward_dp"
    lazy = graph.options.lazy_successors and not forward_dp
    frontier = topology = None
    active_floor = global_floor
    topology_setup_s = incumbent_setup_s = 0.0
    queue_is_native: cython.bint = bool(_native_loop and _compiled_queue_type is not None)
    nqueue: _NativeClosestFirstQueue = (  # noqa: F821
        _compiled_queue_type() if queue_is_native else None
    )
    queue = nqueue if queue_is_native else ClosestFirstQueue()
    compiled_search = graph.options.compiled_search
    labels: _Labels = _Labels(compiled_search, _native_loop)
    # The native loader appends this class to the same module as the search loop.
    state_index: _StateIndex = None  # noqa: F821
    if graph.options.native_state_index:
        if _native_loop and _compiled_state_type is not None:
            state_index = _compiled_state_type()
        elif deadline is None or time.perf_counter() < deadline:
            raise RuntimeError("native_state_index requires the prepared native state helper")
    cells = tuple(sorted(graph.cells | {cell for _index, cell, _steps in graph.origins}
                         | {cell for _index, cell in graph.destinations}))
    cell_ids = {cell: index for index, cell in enumerate(cells)}
    unique_goals = tuple(dict.fromkeys(goal for _index, goal in graph.destinations))
    goal_to_gidx = {goal: idx for idx, goal in enumerate(unique_goals)}
    turns = graph.turns
    # Heading classes widen the state key as node * count + class; one class leaves it unchanged.
    heading_count: cython.Py_ssize_t = 1 if turns is None else turns.count
    turn_rejected = 0
    node_marks = bytearray(len(cells))
    state_marks = bytearray(len(cells) * heading_count)
    table: _RowTable = _RowTable(prices, forbidden_rows)
    history_type = PythonPriceHistory
    if graph.options.compiled_history:
        if _native_loop and _compiled_history_type is not None:
            history_type = _compiled_history_type
        elif deadline is None or time.perf_counter() < deadline:
            raise RuntimeError("compiled_history requires the prepared native history helper")
        # An expired build deadline uses the existing interrupted-setup bound; the
        # deadline checks below prevent any search with this uncompiled helper.
    history = (
        history_type({table.ids[row]: price for row, price in prices.items()},
                     group_skips=graph.options.history_group_skips,
                     merge_equivalent=graph.options.merge_equivalent_histories,
                     merge_shorter=graph.options.merge_shorter_histories)
        if graph.options.expire_history or graph.options.history_dominance else None
    )
    history_guard = HistoryGuard(graph, model, prices) if graph.options.strong_history_dominance else None
    # A guarded merge leaves at most its endpoint margin unproven. Keeping that band above
    # the cut lets exhausting below it certify whenever the uncut search would.
    if math.isfinite(cut) and history_guard is not None and graph.options.history_dominance:
        cut += max((m for oi, *_ in graph.origins for di, _ in graph.destinations
                    if (m := history_guard.margin(oi, di)) is not None), default=0.0)
        limit = cut
    merge_shorter = (graph.options.merge_shorter_histories
                     and math.isfinite(model.air_weight) and model.air_weight >= 0.0)
    row_ends = np.asarray([(row.step + 1) * cfg.dt_s for row in table.rows])
    expired_rows = 0
    completion_bounds = None
    suffix_bound = None
    nsuffix: _NativeSuffixBound = None  # noqa: F821
    prune_only = False
    dp_outcome = None
    checked_terminals: set[int] = set()
    endpoint_dp_at: cython.Py_ssize_t = (
        min(int(graph.options.endpoint_dp_after), sys.maxsize)
        if graph.options.endpoint_dp_check
        else -1
    )
    endpoint_dp_floor: float = -math.inf
    endpoint_dp_states = 0
    endpoint_dp_checks = endpoint_dp_stops = endpoint_dp_handoffs = 0
    endpoint_dp_s = 0.0
    activate_at = (graph.options.arrival_pruning_after
                   if graph.options.arrival_pruning == "lazy" else -1)
    lattice_bound = None
    bound_build_s = 0.0
    bound_lookups = bound_pruned = 0
    contexts: list[tuple[int, int | None, int | None, Cell, float, float | None]] = []
    empty_paid = np.empty(0, dtype=np.int64)
    paid_arrays: list[np.ndarray] = [empty_paid]
    paid_ids: dict[bytes, int] = {b"": 0}
    sequence_ids: dict[tuple[int, float], int] = {}
    seen: set[tuple[object, ...]] = set()
    target_cache: dict[tuple[int, int, int], tuple[tuple[float, int, float, float], ...]] = {}
    target_rejections: dict[tuple[int, int, int], int] = {}
    target_arrays: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}
    scans: dict[int, tuple] = {}
    edge_cache: dict[tuple[int, int, bool, bool], tuple | None] = {}
    timed_cache: OrderedDict[tuple[int, int, bool, bool, float], tuple] = OrderedDict()
    cache_budget = graph.options.timed_cache_bytes
    persistent_timing = graph.options.persistent_timing_cache
    if graph.options.leg_cache or persistent_timing:
        from .leg_cache import get_footprint, get_timing
    cache_size = cache_peak = cache_hits = cache_misses = 0
    sequence_cache: dict[tuple[int, int, int, bool, bool], int] = {}
    sink_cache = {}
    # Spatial geometry is independent of the current dual vector and survives LP rounds.
    if not hasattr(graph, "_compact_geometry"):
        graph._compact_geometry = {}
    geometry = graph._compact_geometry
    cached_gd = geometry.get("_goal_dists") if "goal_distance" not in graph.__dict__ else None
    if cached_gd is not None and cached_gd[0] == unique_goals and cached_gd[1] == len(cells):
        goal_dists_arr = cached_gd[2]
    else:
        goal_dists_arr = np.empty((max(1, len(unique_goals)), max(1, len(cells))), dtype=np.float64)
        for g_idx, g_cell in enumerate(unique_goals):
            for n_idx, c_cell in enumerate(cells):
                goal_dists_arr[g_idx, n_idx] = graph.goal_distance(c_cell, g_cell)
        if "goal_distance" not in graph.__dict__:
            geometry["_goal_dists"] = (unique_goals, len(cells), goal_dists_arr)
    goal_dists: cython.double[:, ::1] = memoryview(goal_dists_arr)
    max_ctx: cython.Py_ssize_t = max(
        1,
        max(0, fg.latest_departure_step - fg.base_step + 1)
        * max(1, len(graph.active_levels))
        * max(1, len(graph.origins))
        * max(1, len(graph.destinations)),
    )
    ctx_level: cython.longlong[::1] = memoryview(np.zeros(max_ctx, dtype=np.int64))
    ctx_goal_idx: cython.longlong[::1] = memoryview(np.empty(max_ctx, dtype=np.int64))
    ctx_goal_node: cython.longlong[::1] = memoryview(np.empty(max_ctx, dtype=np.int64))
    ctx_ground: cython.double[::1] = memoryview(np.empty(max_ctx, dtype=np.float64))
    ctx_fold: cython.double[::1] = memoryview(np.empty(max_ctx, dtype=np.float64))
    ctx_has_fold: cython.longlong[::1] = memoryview(np.zeros(max_ctx, dtype=np.int64))
    ctx_has_margin: cython.longlong[::1] = memoryview(np.zeros(max_ctx, dtype=np.int64))
    ctx_margin: cython.double[::1] = memoryview(np.zeros(max_ctx, dtype=np.float64))

    def finish(complete: bool, reason: str, floor: float) -> SearchResult:
        """Keep every unexplored scan represented in a minimization frontier bound."""
        route, cost = (incumbent, best) if snap is None else (reported, reported_cost)
        raw = snapped_lower_bound(min(best, floor), snap)
        rc = pricing_margin - cost
        upper = pricing_margin - raw
        uncertainty = 0.0 if history is None else history.merge_error_bound
        if uncertainty > 0.0:
            upper = math.nextafter(max(rc, upper) + uncertainty, math.inf)
            # A bound, not an incumbent: target_cutoff can finish with no route found.
            if complete and math.isfinite(raw):
                complete = early_return and upper <= improvement_tolerance
                reason = "no_improvement" if complete else "merge_uncertainty"
        if snap is not None:
            complete, reason = snap_certificate(
                complete, reason, raw, cost, upper, settings.target_cost,
                improvement_tolerance, tol, reported_improves)
        lower = math.nextafter(raw - uncertainty, -math.inf) if uncertainty > 0.0 else raw
        if endpoint_dp_floor == math.inf and cost == math.inf:
            raw = math.inf
            lower = math.inf
            uncertainty = 0.0
            upper = -math.inf
            complete = True
            reason = "no_improvement" if early_return else "infeasible"
        elif math.isfinite(endpoint_dp_floor) and endpoint_dp_floor <= cost + 1e-8:
            dp_floor = min(endpoint_dp_floor, cost)
            if dp_floor > lower:
                raw = dp_floor
                lower = dp_floor
                uncertainty = 0.0
                upper = pricing_margin - dp_floor
                if early_return and upper <= improvement_tolerance and reason in (
                    "no_improvement", "gain_bound", "merge_uncertainty", "snap_uncertainty", "search_cap",
                ):
                    complete = True
                    reason = "no_improvement"
            if (
                not early_return
                and route is not None
                and dp_floor >= cost - tol
                and reason in ("optimal", "merge_uncertainty", "snap_uncertainty", "search_cap")
            ):
                raw = min(cost, max(lower, dp_floor))
                lower = raw
                uncertainty = 0.0
                upper = pricing_margin - lower
                complete = True
                reason = "optimal"
        total_table_states = (
            (0 if completion_bounds is None else completion_bounds.table_states)
            + endpoint_dp_states
        )
        extra_routes = distinct_pool.extras_excluding(route) if distinct_pool is not None else ()
        return SearchResult(route, cost, lower, complete, reason,
                                 expanded, generated, time.perf_counter() - started,
                                 edge_evaluations, successor_pops,
                                 0 if history is None else history.pruned, expired_rows,
                                 0 if history is None else history.comparisons,
                                 bound_build_s,
                                 total_table_states,
                                 bound_lookups, bound_pruned,
                                 cache_hits, cache_misses, cache_peak,
                                 strong_history_pruned=0 if history is None else history.strong_pruned,
                                 history_group_reject_skips=0 if history is None else history.group_reject_skips,
                                 history_group_replace_skips=0 if history is None else history.group_replace_skips,
                                 route_coverage_hits=0 if route_prices is None else route_prices.hits,
                                 route_coverage_misses=0 if route_prices is None else route_prices.misses,
                                 equivalent_histories_merged=0 if history is None else history.merged,
                                 merge_error_bound=uncertainty,
                                 lattice_bound_calls=int(lattice_bound is not None),
                                 shorter_histories_merged=0 if history is None else history.shorter_merged,
                                 topology_setup_s=topology_setup_s,
                                 incumbent_setup_s=incumbent_setup_s,
                                 dp_waypoints=0 if frontier is None else frontier.visited,
                                 dp_peak_pending=0 if frontier is None else frontier.peak_pending, raw_lower_bound=raw,
                                 turn_rejected=turn_rejected, waypoint_states=node_marks.count(1),
                                 heading_states=state_marks.count(1),
                                 snapped_rows=0 if snap is None else snap.rows,
                                 snapped_positive_mass=0.0 if snap is None else snap.positive_mass,
                                 snapped_negative_mass=0.0 if snap is None else snap.negative_mass,
                                 queued_destination_checks=queued_checks,
                                 queued_destination_check_s=queued_check_s,
                                 endpoint_dp_checks=endpoint_dp_checks,
                                 endpoint_dp_stops=endpoint_dp_stops,
                                 endpoint_dp_handoffs=endpoint_dp_handoffs,
                                 endpoint_dp_s=endpoint_dp_s,
                                 extra_routes=extra_routes)

    def accept(
        column: Route,
        *,
        known: bool = False,
        queued: bool = False,
        already_canonical: bool = False,
        label: int = -1,
        seed_fallback: bool = False,
        from_endpoint_dp: bool = False,
    ) -> None:
        """Use only canonical full-volume coefficients to update the feasible cutoff."""
        nonlocal best, incumbent, early_candidate_ready, limit, first_hit_expanded
        nonlocal reported, reported_cost, reported_improves
        canonical = column if already_canonical else graph.canonical_route(column, model)
        if canonical is None or not canonical.claims.isdisjoint(forbidden_rows):
            if queued and label >= 0:
                checked_terminals.add(label)
            return
        if queued and canonical in known_canonical:
            if label >= 0:
                checked_terminals.add(label)
            return
        if (early_return or distinct_pool is not None) and known:
            known_canonical.add(canonical)
        # Equal reservation unions have the same price only within this frozen-dual call.
        dual_cost = claim_prices.get(canonical.claims)
        if dual_cost is None:
            dual_cost = (route_prices.price(canonical.claims) if route_prices is not None
                         else math.fsum(prices.get(row, 0.0) for row in canonical.claims))
            claim_prices[canonical.claims] = dual_cost
        value = canonical.physical_cost + dual_cost
        if snap is not None:
            # The search cutoff stays snapped; reporting and early exits use full prices.
            exact_cost = exact_claim_prices.get(canonical.claims)
            if exact_cost is None:
                exact_cost = math.fsum(exact_prices.get(row, 0.0) for row in canonical.claims)
                exact_claim_prices[canonical.claims] = exact_cost
            exact_value = canonical.physical_cost + exact_cost
            beats_target = pricing_margin - exact_value > settings.epsilon
            improves = beats_target and settings.accepts(canonical.physical_cost, exact_cost)
            if queued and beats_target and not improves:
                return
            if queued and label >= 0:
                checked_terminals.add(label)
            if distinct_pool is not None and not known and canonical not in known_canonical:
                if multi_route_pool_eligible(
                    exact_value, canonical.physical_cost, exact_cost,
                    settings, early_return=early_return,
                ):
                    if first_hit_expanded < 0 and not seed_fallback:
                        first_hit_expanded = expanded
                    distinct_pool.try_add(exact_value, value, canonical)
            if exact_value < reported_cost:
                reported, reported_cost, reported_improves = canonical, exact_value, improves
                if distinct_pool is None:
                    early_candidate_ready = (early_return and reported_improves
                                             and canonical not in known_canonical)
            if distinct_pool is None:
                if value < best:
                    best, incumbent = value, canonical
                    limit = min(best, cut)
            else:
                if value < best:
                    best, incumbent = value, canonical
                if len(distinct_pool) >= settings.max_routes:
                    limit = min(limit, multi_route_snapped_cutoff(distinct_pool, best, snap))
                if (early_return and not known and not seed_fallback
                        and reported_improves and reported not in known_canonical
                        and (from_endpoint_dp
                             or len(distinct_pool) >= settings.max_routes
                             or settings.extra_route_expansions == 0)):
                    early_candidate_ready = True
            return
        beats_target = (early_return and canonical not in known_canonical
                        and pricing_margin - value > settings.epsilon)
        improves = beats_target and settings.accepts(canonical.physical_cost, dual_cost)
        if queued and beats_target and not improves:
            return
        if queued and label >= 0:
            checked_terminals.add(label)
        if distinct_pool is None:
            if value < best:
                # Both associations must pass epsilon, or the driver could reject an early exit.
                best, incumbent = value, canonical
                limit = min(best, cut)
                early_candidate_ready = improves
            return
        if not known and canonical not in known_canonical:
            if multi_route_pool_eligible(
                value, canonical.physical_cost, dual_cost, settings, early_return=early_return,
            ):
                if first_hit_expanded < 0 and not seed_fallback:
                    first_hit_expanded = expanded
                distinct_pool.try_add(value, value, canonical)
        improved_best = value < best
        if improved_best:
            best, incumbent = value, canonical
        if len(distinct_pool) >= settings.max_routes:
            limit = min(limit, multi_route_snapped_cutoff(distinct_pool, best, None))
        if (early_return and not known and not seed_fallback
                and incumbent is not None and incumbent not in known_canonical
                and (improved_best or not from_endpoint_dp)
                and (from_endpoint_dp
                     or len(distinct_pool) >= settings.max_routes
                     or settings.extra_route_expansions == 0)
                and pricing_margin - best > settings.epsilon
                and settings.accepts(incumbent.physical_cost, claim_prices[incumbent.claims])):
            early_candidate_ready = True

    def bound(context: int, length: float, remaining: float, positive: float) -> float:
        """Use the reference's admissible geometric and all-negative-credit relaxation."""
        c_idx: cython.Py_ssize_t = context
        cost: cython.double = ctx_ground[c_idx]
        if ctx_has_fold[c_idx] and graph.reference > 1e-9:
            detour: cython.double = length + remaining + ctx_fold[c_idx] - graph.reference
            if detour > 0.0:
                cost += model.air_weight * detour / cfg.nominal_speed_mps
        if _native_loop:
            return _zeta_price_floor(cost, positive, negative, price_error, tol)  # noqa: F821
        return price_floor(cost, positive, negative, price_error, tol)

    def check_destination(label: int, *, queued: bool = False) -> None:
        """Rebuild and validate the sink with the same canonical claims at insertion and pop."""
        context = labels.int_view[2, label]
        c_idx: cython.Py_ssize_t = context
        lv = int(ctx_level[c_idx])
        stamp: float = labels.float_view[0, label]
        sink_key = (stamp, lv)
        sink_entry = sink_cache.get(sink_key)
        if sink_entry is None:
            sink_rows = graph.rows(graph.endpoint(False, stamp, lv))
            sink_blocked = not sink_rows.isdisjoint(forbidden_rows)
            cutoff = stamp - max(0.0, cfg.time_buffer_s)
            sink_priced = tuple(table.ids[row] for row in sink_rows if row in prices)
            sink_live_pos = tuple(
                rid for rid in sink_priced
                if table.positive[rid] > 0.0
                and (not graph.options.expire_history or row_ends[rid] > cutoff)
            )
            sink_entry = (sink_blocked, sink_priced, sink_live_pos)
            sink_cache[sink_key] = sink_entry
        sink_blocked, sink_priced, sink_live_pos = sink_entry
        if sink_blocked:
            if queued:
                checked_terminals.add(label)
            return
        paid = set(paid_arrays[labels.int_view[3, label]])
        snapped_prune_cut = best
        exact_prune_cut = reported_cost
        if distinct_pool is not None:
            snapped_prune_cut = min(limit, multi_route_snapped_cutoff(distinct_pool, best, snap))
            target_exact = (pricing_margin - settings.epsilon
                            if (early_return or settings.target_cost is not None) else math.inf)
            pool_exact = min(target_exact, distinct_pool.kth_exact_cost())
            exact_prune_cut = (max(reported_cost, pool_exact)
                               if math.isfinite(reported_cost) else pool_exact)
        if math.isfinite(snapped_prune_cut) or (snap is not None and math.isfinite(exact_prune_cut)):
            sink_added = (
                math.fsum(float(table.positive[rid]) for rid in sink_live_pos if rid not in paid)
                if sink_live_pos
                else 0.0
            )
            sink_floor = bound(
                context, labels.float_view[1, label], 0.0, labels.float_view[2, label] + sink_added,
            )
            if sink_floor >= snapped_prune_cut and (
                snap is None or snapped_lower_bound(sink_floor, snap) >= exact_prune_cut
            ):
                if queued:
                    checked_terminals.add(label)
                return
        dep, oi, di, _goal, _ground, _fold = contexts[context]
        path = labels.path(label, cells)
        column = Route(fg.request.flight_id, dep, lv, oi, di, path, 0.0)
        canonical = graph.canonical_route(column, model)
        if canonical is None:
            if queued:
                checked_terminals.add(label)
            return
        paid.update(sink_priced)
        canonical_paid = {table.ids[row] for row in canonical.claims if row in prices}
        if history is None:
            matches = paid == canonical_paid
        else:
            cutoff = stamp - max(0.0, cfg.time_buffer_s)
            canonical_live = ({row for row in canonical_paid if row_ends[row] > cutoff}
                              if graph.options.expire_history else canonical_paid)
            matches = (paid == canonical_live and labels.retired[label]
                       + history.charge(paid) == history.charge(canonical_paid))
        if not matches:
            raise AssertionError("compiled and canonical reservation prices disagree")
        accept(canonical, queued=queued, already_canonical=True, label=label)

    def intern_paid(paid: np.ndarray) -> int:
        """Intern immutable sorted row-id sets, with byte equality rather than hash-only equality."""
        if paid.shape[0] == 0:
            return 0
        key = paid.tobytes()
        index = paid_ids.get(key)
        if index is None:
            index = len(paid_arrays)
            paid_ids[key] = index
            paid_arrays.append(paid)
        return index

    def enqueue(
        node: int, parent: int, context: int, paid: np.ndarray, sequence: int,
        terminal: bool, first: bool, stamp: float, length: float, positive: float, floor: float,
        canonical_length: float = 0.0, retired: int = 0, heading: int = 0,
    ) -> None:
        """Expire paid rows and apply the reference's exact future-state comparisons."""
        nonlocal generated, expired_rows, bound_lookups, bound_pruned, queued_checks, queued_check_s
        if graph.options.expire_history and paid.shape[0] > 0:
            cutoff = stamp - max(0.0, cfg.time_buffer_s)
            if compiled_search:
                paid, expired = partition_expired(paid, row_ends, cutoff)
                expired_rows += len(expired)
                retired += history.charge(expired.tolist())
            else:
                expired = row_ends[paid] <= cutoff
                expired_rows += int(np.count_nonzero(expired))
                retired += history.charge(paid[expired].tolist())
                paid = paid[~expired]
        c_idx: cython.Py_ssize_t = context
        ordering_floor = floor
        if completion_bounds is not None:
            bound_lookups += 1
            if prune_only and parent >= 0:
                floor = max(floor, labels.floors[parent])
            floor = max(floor, completion_bounds.floor_ids(
                cells[node], contexts[context][3], stamp, length, positive,
                ctx_ground[c_idx], negative, contexts[context][5], paid, terminal,
            ))
            if floor >= limit:
                bound_pruned += 1
                return
        if nsuffix is not None:
            bound_lookups += 1
            if parent >= 0:
                floor = max(floor, labels.floors[parent])
            floor = max(floor, nsuffix.floor_at(
                node, c_idx, stamp, length, positive, paid, terminal, first, heading,
            ))
            if floor >= limit:
                bound_pruned += 1
                return
        elif suffix_bound is not None:
            bound_lookups += 1
            if parent >= 0:
                floor = max(floor, labels.floors[parent])
            floor = max(floor, suffix_bound.floor_indexed(
                node, context, stamp, length, positive,
                paid, terminal, first, heading,
            ))
            if floor >= limit:
                bound_pruned += 1
                return
        key = None
        paid_id = intern_paid(paid) if state_index is not None else None
        state_node = node * heading_count + heading
        if ctx_has_fold[c_idx] or graph.reference <= 1e-9:
            has_margin: cython.bint = bool(ctx_has_margin[c_idx])
            margin = ctx_margin[c_idx] if has_margin else None
            if state_index is not None:
                key, broad_key, length_key = state_index.keys(
                    state_node, context, stamp, length, canonical_length, terminal, first,
                    sequence, has_margin, merge_shorter,
                )
            else:
                key = state_node, context, stamp, length, canonical_length, terminal, first, sequence
                broad_key = key[:-1] if has_margin else None
                length_key = key[:3] + key[5:7] if merge_shorter else None
            if graph.options.history_dominance:
                history_paid = paid.tolist() if paid_id is None else paid
                if not has_margin:
                    accepted = history.accept(key, history_paid, retired, labels.size,
                                              paid_id=paid_id)
                else:
                    accepted = history.accept(key, history_paid, retired, labels.size,
                                              broad_key=broad_key, margin=margin,
                                              length_key=length_key,
                                              lengths=(length, canonical_length) if merge_shorter else None,
                                              paid_id=paid_id)
                if history.recently_dead:
                    if queue_is_native:
                        for discarded in history.recently_dead:
                            nqueue.discard(discarded)
                            scans.pop(discarded, None)
                    else:
                        for discarded in history.recently_dead:
                            queue.discard(discarded)
                            scans.pop(discarded, None)
                    history.recently_dead.clear()
                if not accepted:
                    return
        if paid_id is None:
            paid_id = intern_paid(paid)
        if key is not None and not graph.options.history_dominance and graph.options.merge_identical_states:
            exact = ((key, paid_id, retired) if state_index is not None
                     else key + (paid_id, retired))
            if exact in seen:
                return
            seen.add(exact)
        label = labels.add(node, parent, context, paid_id, sequence, terminal, first,
                           stamp, length, positive, canonical_length, retired,
                           floor if (completion_bounds is not None or suffix_bound is not None) else -math.inf)
        if forward_dp:
            frontier.add(node, label, floor)
        else:
            dist: cython.double = goal_dists[ctx_goal_idx[c_idx], node]
            if queue_is_native:
                nqueue.push_work(ordering_floor if prune_only else floor, dist, label, 0, label, 0)
            else:
                queue.push(ordering_floor if prune_only else floor, dist, label, (0, label, 0))
        generated += 1
        node_marks[node] = 1
        state_marks[state_node] = 1
        if terminal and check_queued:
            check_started = time.perf_counter()
            if deadline is not None and check_started >= deadline:
                raise _QueuedDestinationStop("deadline")
            check_destination(label, queued=True)
            checked_at = time.perf_counter()
            queued_check_s += checked_at - check_started
            queued_checks += 1
            if deadline is not None and checked_at >= deadline:
                raise _QueuedDestinationStop("deadline")
            if early_candidate_ready:
                raise _QueuedDestinationStop("improving_column")
        if forward_dp and graph.options.max_labels is not None and generated >= graph.options.max_labels:
            raise ForwardLimit("search_cap")

    def heading_of(label: int) -> int:
        """Recover a stored prefix's incoming heading class from its parent waypoint."""
        if turns is None:
            return 0
        integer_view: cython.longlong[:, ::1] = labels.int_view
        index: cython.Py_ssize_t = label
        parent: cython.Py_ssize_t = integer_view[1, index]
        if parent < 0:
            return 0
        return turns.heading(cells[integer_view[0, parent]], cells[integer_view[0, index]])

    def targets(label: int) -> tuple[tuple[float, int, float, float], ...]:
        """Cache geometry-only successor ordering per node, destination and heading class."""
        nonlocal turn_rejected
        integer_view: cython.longlong[:, ::1] = labels.int_view
        index: cython.Py_ssize_t = label
        node, context = integer_view[0, index], integer_view[2, index]
        goal = contexts[context][3]
        heading = heading_of(label)
        key = node, int(ctx_goal_node[context]), heading
        if key not in target_cache:
            entries = []
            reachable = None if topology is None else topology.reaches(int(ctx_goal_node[context]))
            neighbors = tuple(graph.neighbors(cells[node]) if topology is None else
                              (cells[int(i)] for i in topology.targets[
                                  topology.offsets[node]:topology.offsets[node + 1]]
                               if reachable[i]))
            if heading:
                # Legality depends on the incoming link; geometry below stays heading-free.
                allowed = turns.allowed[heading]
                origin = cells[node]
                legal = tuple(target for target in neighbors
                              if (target[0] - origin[0], target[1] - origin[1]) in allowed)
                target_rejections[key] = len(neighbors) - len(legal)
                neighbors = legal
            for target in neighbors:
                distance = math.dist(graph.point(cells[node]), graph.point(target))
                remaining = (math.dist(graph.point(target), graph.point(goal))
                             if lattice_bound is None else lattice_bound.remaining(target, goal))
                entries.append((distance + remaining, cell_ids[target], distance, remaining))
            target_cache[key] = tuple(entries)
        if heading:
            turn_rejected += target_rejections[key]
        return target_cache[key]

    def push_scan(label: int, start: int) -> None:
        """Push the first surviving deferred leg at or after start, or drop an exhausted scan."""
        c_idx: cython.Py_ssize_t = int(labels.int_view[2, label])
        g_idx: cython.longlong = ctx_goal_idx[c_idx]
        if compiled_search:
            _entries, _indices, floors = scans[label]
            if start < len(floors) and floors[start] < limit:
                t_node: cython.Py_ssize_t = _entries[_indices[start]][1]
                dist: cython.double = goal_dists[g_idx, t_node]
                if queue_is_native:
                    nqueue.push_work(float(floors[start]), dist, label, 1, label, start)
                else:
                    queue.push(float(floors[start]), dist, label, (1, label, start))
            else:
                scans.pop(label, None)
            return
        entries = scans[label]
        for index in range(start, len(entries)):
            cand_floor, _entry = entries[index]
            if cand_floor < limit:
                dist = goal_dists[g_idx, _entry[1]]
                if queue_is_native:
                    nqueue.push_work(cand_floor, dist, label, 1, label, index)
                else:
                    queue.push(cand_floor, dist, label, (1, label, index))
                return
        scans.pop(label, None)

    def schedule(label: int, start: int) -> None:
        """Queue the first surviving deferred successor; every later one has no lower bound."""
        integer_view: cython.longlong[:, ::1] = labels.int_view
        float_view: cython.double[:, ::1] = labels.float_view
        index: cython.Py_ssize_t = label
        context = integer_view[2, index]
        length: float = float_view[1, index]
        positive: float = float_view[2, index]
        if compiled_search:
            if start == 0:
                c_idx: cython.Py_ssize_t = context
                entries = targets(label)
                key = integer_view[0, index], int(ctx_goal_node[c_idx]), heading_of(label)
                if key not in target_arrays:
                    target_arrays[key] = (
                        np.array([entry[2] for entry in entries], dtype=np.float64),
                        np.array([entry[3] for entry in entries], dtype=np.float64),
                    )
                dists_arr, rems_arr = target_arrays[key]
                ground_c: cython.double = ctx_ground[c_idx]
                fold_c: cython.double = ctx_fold[c_idx] if ctx_has_fold[c_idx] else math.nan
                parent_floor = -math.inf if prune_only else labels.floors[label]
                if _native_loop:
                    indices, floors = _native_successor_scan(  # noqa: F821
                        dists_arr, rems_arr, length, positive, parent_floor, ground_c,
                        fold_c, graph.reference, model.air_weight, cfg.nominal_speed_mps,
                        negative, tol, graph.max_length, limit, price_error,
                    )
                else:
                    indices, floors = build_successor_scan(
                        dists_arr, rems_arr, length, positive, parent_floor, ground_c,
                        fold_c, graph.reference, model.air_weight, cfg.nominal_speed_mps,
                        negative, tol, graph.max_length, limit, price_error,
                    )
                scans[label] = entries, indices, floors
            push_scan(label, start)
            return
        if start == 0:
            candidates = []
            for entry in targets(label):
                _order, _target, distance, remaining = entry
                lower = length + distance
                if lower + remaining <= graph.max_length + 1e-7:
                    cand_floor = bound(context, lower, remaining, positive)
                    if not prune_only:
                        cand_floor = max(labels.floors[label], cand_floor)
                    if cand_floor < limit:
                        candidates.append((cand_floor, entry))
            # Sort actual floating bounds rather than algebraically equivalent geometric sums.
            scans[label] = tuple(sorted(candidates, key=lambda candidate: candidate[0]))
        push_scan(label, start)

    def prepared_edge(node: int, target: int, first: bool, terminal: bool, lv: int) -> tuple | None:
        """Prepare only requested static edges and only spatial groups relevant to this call."""
        nonlocal edge_evaluations
        edge_evaluations += 1
        key = (node, target, first, terminal, lv)
        if key in edge_cache:
            return edge_cache[key]
        if key not in geometry:
            parts = (
                graph.parts(cells[node], cells[target], first, terminal)
                if lv == 0
                else graph.parts(cells[node], cells[target], first, terminal, lv)
            )
            geometry[key] = None if parts is None else (
                np.array([part.duration for part in parts]),
                np.array([part.length for part in parts]),
                tuple(
                    get_footprint(part.shape, cfg, ground_pad_rows=fg.ground_pad_rows)
                    if graph.options.leg_cache
                    else volume_spatial_cells(part.shape, cfg, ground_pad_rows=fg.ground_pad_rows)
                    for part in parts
                ),
            )
        static = geometry[key]
        if static is None:
            edge_cache[key] = None
            return None
        durations, lengths, covered = static
        offsets, spaces = [0], []
        for part_cells in covered:
            spaces.extend(table.spaces[cell] for cell in part_cells if cell in table.spaces)
            offsets.append(len(spaces))
        # Preserve Python's sum semantics for the canonical length key, once per edge.
        result = (durations, lengths, np.asarray(offsets, dtype=np.int64),
                  np.asarray(spaces, dtype=np.int64), sum(float(value) for value in lengths),
                  tuple(float(value) for value in durations) if persistent_timing else None)
        edge_cache[key] = result
        return result

    def expand(label: int, entry: tuple[float, int, float, float]) -> None:
        """Evaluate both legal endpoint roles without losing their unopened alternatives."""
        nonlocal cache_size, cache_peak, cache_hits, cache_misses
        if forward_dp and deadline is not None and time.perf_counter() >= deadline:
            raise ForwardLimit("deadline")
        integer_view: cython.longlong[:, ::1] = labels.int_view
        float_view: cython.double[:, ::1] = labels.float_view
        index: cython.Py_ssize_t = label
        node = integer_view[0, index]
        context = integer_view[2, index]
        parent_paid = paid_arrays[integer_view[3, index]]
        sequence = integer_view[4, index]
        first: bool = bool(integer_view[6, index])
        stamp: float = float_view[0, index]
        length: float = float_view[1, index]
        positive: float = float_view[2, index]
        canonical_length: float = float_view[3, index]
        _order, target, distance, remaining = entry
        lower = length + distance
        if lower + remaining > graph.max_length + 1e-7:
            return
        if max(labels.floors[label], bound(context, lower, remaining, positive)) >= limit:
            return
        roles = (False,)
        if target == ctx_goal_node[context]:
            roles = (True, False)
        c_idx_e: cython.Py_ssize_t = context
        lv = int(ctx_level[c_idx_e])
        for terminal in roles:
            data = prepared_edge(node, target, first, terminal, lv)
            if data is None:
                continue
            durations, lengths, offsets, spaces, canonical_increment, duration_key = data
            absolute_times = graph.options.arrival_snap_s > 0.0
            cached = None
            if cache_budget:
                timed_key = (node, target, first, terminal, stamp, lv)
                cached = timed_cache.get(timed_key)
            if cached is not None:
                cache_hits += 1
                child_stamp, encountered, blocked = cached
            else:
                if persistent_timing:
                    ends, firsts, stops = get_timing(
                        stamp, duration_key, graph.options.arrival_snap_s,
                        graph.options.speed_fraction, cfg.dt_s, cfg.time_buffer_s,
                    )
                    if spaces.shape[0] == 0:
                        child_stamp = float(ends[ends.shape[0] - 1]) if ends.shape[0] > 0 else stamp
                        encountered = empty_paid
                        blocked = False
                    else:
                        table.generation += 1
                        cached = prepare_windowed_edge(
                            stamp, ends, firsts, stops, offsets, spaces, table.offsets,
                            table.steps, table.row_ids, table.blocked, table.marks, table.generation,
                        )
                        child_stamp, encountered, blocked = cached
                else:
                    table.generation += 1
                    times = np.asarray(edge_end_times(
                        stamp, durations, graph.options.arrival_snap_s, graph.options.speed_fraction,
                    )) if absolute_times else durations
                if cache_budget and not persistent_timing:
                    cached = prepare_timed_edge(
                        stamp, times, offsets, spaces, table.offsets, table.steps,
                        table.row_ids, table.blocked, table.marks, table.generation,
                        cfg.dt_s, cfg.time_buffer_s, absolute_times,
                    )
                    child_stamp, encountered, blocked = cached
                if cache_budget:
                    if persistent_timing and cached is None:
                        cached = (child_stamp, encountered, blocked)
                    cache_misses += 1
                    # Account for array payload plus estimated Python entry overhead.
                    entry_bytes = encountered.nbytes + 512
                    if entry_bytes <= cache_budget:
                        while cache_size + entry_bytes > cache_budget:
                            _key, evicted = timed_cache.popitem(last=False)
                            cache_size -= evicted[1].nbytes + 512
                        timed_cache[timed_key] = cached
                        cache_size += entry_bytes
                        cache_peak = max(cache_peak, cache_size)
                elif not persistent_timing:
                    child_stamp, child_length, paid, added, blocked = evaluate_edge(
                        stamp, length, parent_paid, times, lengths, offsets, spaces,
                        table.offsets, table.steps, table.row_ids, table.blocked, table.positive,
                        table.marks, table.generation, cfg.dt_s, cfg.time_buffer_s,
                        absolute_times,
                    )
            if blocked:
                continue
            if cache_budget or persistent_timing:
                if encountered.shape[0] == 0:
                    child_length = length
                    len_view: cython.double[::1] = lengths
                    li: cython.Py_ssize_t
                    for li in range(len_view.shape[0]):
                        child_length = child_length + len_view[li]
                    paid = parent_paid
                    added = 0.0
                else:
                    table.generation += 1
                    child_length, paid, added = apply_timed_edge(
                        length, parent_paid, lengths, encountered, table.positive,
                        table.marks, table.generation,
                    )
            if child_length + remaining > graph.max_length + 1e-7:
                continue
            child_positive = positive + added
            floor = bound(context, child_length, remaining, child_positive)
            if not prune_only:
                floor = max(labels.floors[label], floor)
            if floor >= limit:
                continue
            sequence_key = sequence, node, target, first, terminal
            child_sequence = sequence_cache.get(sequence_key)
            if child_sequence is None:
                child_sequence = sequence
                for part_length in lengths:
                    key = child_sequence, float(part_length)
                    identifier = sequence_ids.get(key)
                    if identifier is None:
                        identifier = len(sequence_ids) + 1
                        sequence_ids[key] = identifier
                    child_sequence = identifier
                # This memo is optional; avoid a second unbounded history structure.
                if len(sequence_cache) < 32768:
                    sequence_cache[sequence_key] = child_sequence
            enqueue(target, label, context, paid, child_sequence, terminal, False,
                    child_stamp, child_length, child_positive, floor,
                    canonical_length + canonical_increment,
                    labels.retired[label],
                    # A sink has no continuation, so every heading is future-equivalent.
                    0 if turns is None or terminal else turns.heading(cells[node], cells[target]))

    def prepare_completion() -> None:
        """Prepare and bind the selected proof once, preserving pending distance-ordered work."""
        nonlocal completion_bounds, bound_build_s, prune_only, queue, nqueue, queue_is_native
        from .completion import CompletionBounds
        prepared = CompletionBounds.build(graph, prices, model, deadline)
        bound_build_s += prepared.build_s
        if prepared.components:
            prepared.bind(table.rows)
            completion_bounds = prepared
            if graph.options.arrival_pruning != "off":
                prune_only = True
                queue = PruningQueue.from_pending(queue, labels.floors)
                nqueue = None
                queue_is_native = False

    def install_suffix_bound(prepared_bound: object) -> None:
        """Bind the 1-leg Endpoint DP suffix table and rescore/prune all live queue work in place."""
        nonlocal activate_at, suffix_bound, nsuffix, prune_only, queue, nqueue, queue_is_native
        nonlocal bound_lookups, bound_pruned
        activate_at = -1
        prune_only = False
        prepared_bound.bind(table.rows, prices, negative, price_error, tol)  # type: ignore[attr-defined]
        suffix_bound = prepared_bound
        if _native_loop and _compiled_suffix_type is not None:
            nsuffix = _compiled_suffix_type(prepared_bound, contexts, cells)
        else:
            nsuffix = None
            prepared_bound.bind_search_tables(cells, contexts)  # type: ignore[attr-defined]
        pending = nqueue.live_entries() if queue_is_native else queue.live_entries()
        if _native_loop and _compiled_queue_type is not None:
            queue_is_native = True
            nqueue = _compiled_queue_type()
            queue = nqueue
        else:
            queue_is_native = False
            nqueue = None
            queue = ClosestFirstQueue()
        for old_floor, lbl, work in pending:
            lbl_kind, _lbl_id, lbl_idx = work
            lbl_node = int(labels.int_view[0, lbl])
            lbl_ctx = int(labels.int_view[2, lbl])
            lbl_paid = paid_arrays[int(labels.int_view[3, lbl])]
            lbl_term = bool(labels.int_view[5, lbl])
            lbl_first = bool(labels.int_view[6, lbl])
            lbl_stamp = float(labels.float_view[0, lbl])
            lbl_len = float(labels.float_view[1, lbl])
            lbl_pos = float(labels.float_view[2, lbl])
            lbl_hdg = 0 if lbl_term else heading_of(lbl)
            bound_lookups += 1
            sb_val = (
                nsuffix.floor_at(
                    lbl_node, lbl_ctx, lbl_stamp, lbl_len, lbl_pos,
                    lbl_paid, lbl_term, lbl_first, lbl_hdg,
                )
                if nsuffix is not None
                else suffix_bound.floor_indexed(
                    lbl_node, lbl_ctx, lbl_stamp, lbl_len, lbl_pos,
                    lbl_paid, lbl_term, lbl_first, lbl_hdg,
                )
            )
            new_lbl_floor = (
                max(old_floor, labels.floors[lbl], sb_val)
                if lbl_kind == 0
                else max(labels.floors[lbl], sb_val)
            )
            if new_lbl_floor >= limit:
                bound_pruned += 1
                if lbl_kind:
                    scans.pop(lbl, None)
                continue
            labels.floors[lbl] = new_lbl_floor
            if lbl_kind == 0:
                lbl_dist = goal_dists[ctx_goal_idx[lbl_ctx], lbl_node]
                if queue_is_native:
                    nqueue.push_work(new_lbl_floor, lbl_dist, lbl, lbl_kind, _lbl_id, lbl_idx)
                else:
                    queue.push(new_lbl_floor, lbl_dist, lbl, work)
            else:
                if compiled_search:
                    np.maximum(scans[lbl][2], new_lbl_floor, out=scans[lbl][2])
                else:
                    scans[lbl] = tuple((max(fl, new_lbl_floor), ent) for fl, ent in scans[lbl])
                push_scan(lbl, lbl_idx)

    try:
        setup_started = time.perf_counter()
        for column in known_routes:
            if deadline is not None and time.perf_counter() >= deadline:
                return finish(False, "deadline", global_floor)
            accept(column, known=True)
        if incumbent is None:
            for column in graph.seed_routes(model, deadline, forbidden_rows):
                accept(column, seed_fallback=True)
        incumbent_setup_s = time.perf_counter() - setup_started
        if early_candidate_ready:
            # Roots are not built yet; retain the same global floor used on interrupted setup.
            return finish(False, "improving_column", global_floor)
        if forward_dp:
            setup_started = time.perf_counter()
            try:
                topology = ForwardTopology.build(graph, deadline)
            except TimeoutError:
                topology_setup_s = time.perf_counter() - setup_started
                return finish(False, "deadline", global_floor)
            topology_setup_s = time.perf_counter() - setup_started
            assert topology.cells == cells
            frontier = ForwardFrontier(topology)
        if graph.options.lattice_distance_bound or graph.options.hub_distance:
            from .lattice_bound import LatticeDistanceBound
            bound_started = time.perf_counter()
            lattice_bound = LatticeDistanceBound.build(graph, model, prices, history_guard,
                                                       deadline=deadline)
            bound_build_s += time.perf_counter() - bound_started
        if graph.options.requested_bounds and activate_at < 0:
            prepare_completion()
        for dep in range(fg.base_step, fg.latest_departure_step + 1):
            if deadline is not None and time.perf_counter() >= deadline:
                return finish(False, "deadline", global_floor)
            ground_s = (dep - fg.base_step) * cfg.dt_s
            ground_only = model.evaluate(ground_s=ground_s)
            # Even granting every negative row price cannot rescue this or a later departure.
            if (
                _zeta_price_floor(ground_only, 0.0, negative, price_error, tol)  # noqa: F821
                if _native_loop
                else price_floor(ground_only, 0.0, negative, price_error, tol)
            ) >= limit:
                break
            for lv in graph.active_levels:
                base_cost = evaluate_cost(model, ground_s=ground_s, altitude_s=level_altitude_s(cfg, lv))
                if (
                    _zeta_price_floor(base_cost, 0.0, negative, price_error, tol)  # noqa: F821
                    if _native_loop
                    else price_floor(base_cost, 0.0, negative, price_error, tol)
                ) >= limit:
                    continue
                origin_rows = graph.rows(graph.endpoint(True, dep * cfg.dt_s, lv))
                if not origin_rows.isdisjoint(forbidden_rows):
                    continue
                paid = np.asarray(sorted(table.ids[row] for row in origin_rows if row in prices), dtype=np.int64)
                positive = math.fsum(prices[row] for row in origin_rows if prices.get(row, 0.0) > 0.0)
                for oi, start, lane_steps in graph.origins:
                    for di, goal in graph.destinations:
                        if topology is not None and not topology.reaches(cell_ids[goal])[cell_ids[start]]:
                            continue
                        remaining = (math.dist(graph.point(start), graph.point(goal))
                                     if lattice_bound is None else lattice_bound.remaining(start, goal))
                        if remaining > graph.max_length + 1e-7:
                            continue
                        context = len(contexts)
                        fold_len = graph.fold_length(oi, di)
                        contexts.append((dep, oi, di, goal, base_cost, fold_len))
                        ctx_level[context] = lv
                        ctx_goal_idx[context] = goal_to_gidx[goal]
                        ctx_goal_node[context] = cell_ids[goal]
                        ctx_ground[context] = base_cost
                        ctx_has_fold[context] = 0 if fold_len is None else 1
                        ctx_fold[context] = 0.0 if fold_len is None else float(fold_len)
                        margin_val = None if history_guard is None else history_guard.margin(oi, di)
                        ctx_has_margin[context] = 0 if margin_val is None else 1
                        ctx_margin[context] = 0.0 if margin_val is None else float(margin_val)
                        stamp = (dep + fg.takeoff_steps[lv] + lane_steps) * cfg.dt_s
                        floor = bound(context, 0.0, remaining, positive)
                        if floor < limit:
                            enqueue(cell_ids[start], -1, context, paid, 0, False, True,
                                    stamp, 0.0, positive, floor)
                            if graph.options.max_labels is not None and generated >= graph.options.max_labels:
                                return finish(False, "search_cap", global_floor)

        break_floor: cython.double = math.inf
        while ((nqueue if queue_is_native else queue)
               or (frontier is not None and frontier.peek() is not None)):
            floor = frontier.floor if forward_dp else (
                nqueue.floor() if queue_is_native else queue.floor()
            )
            if floor >= best - tol:
                if not proven_optimal:
                    proven_optimal = True
                    opt_expanded = expanded
                target_exhausted = (
                    settings.target_cost is not None
                    and snapped_lower_bound(floor, snap) >= pricing_margin - settings.epsilon
                )
                if (distinct_pool is None or len(distinct_pool) >= settings.max_routes
                        or floor >= limit - tol or target_exhausted
                        or (early_return and first_hit_expanded >= 0
                            and expanded - first_hit_expanded >= settings.extra_route_expansions)
                        or (not early_return and opt_expanded >= 0
                            and expanded - opt_expanded >= settings.extra_route_expansions)):
                    return finish(True, "optimal", min(best, floor))
            if floor >= limit:
                # Every remaining prefix reaches the pricing target (target_cutoff).
                break_floor = floor
                break
            # All departure roots and deferred continuations are represented in this bound.
            uncertainty = 0.0 if history is None else history.merge_error_bound
            certified_upper = pricing_margin - snapped_lower_bound(min(best, floor), snap)
            if snap is not None:
                certified_upper = max(certified_upper, pricing_margin - reported_cost)
            if uncertainty > 0.0:
                certified_upper = math.nextafter(certified_upper + uncertainty, math.inf)
            if early_return and certified_upper <= improvement_tolerance:
                return finish(True, "no_improvement", floor)
            if early_candidate_ready:
                return finish(proven_optimal, "optimal" if proven_optimal else "improving_column",
                              min(best, floor))
            if (distinct_pool is not None
                    and ((early_return and first_hit_expanded >= 0
                          and expanded - first_hit_expanded >= settings.extra_route_expansions)
                         or (not early_return and proven_optimal and opt_expanded >= 0
                             and expanded - opt_expanded >= settings.extra_route_expansions))):
                return finish(proven_optimal, "optimal" if proven_optimal else "improving_column",
                              min(best, floor))
            if early_return and certified_upper < gain_stop:
                return finish(proven_optimal, "optimal" if proven_optimal else "gain_bound",
                              min(best, floor))
            if deadline is not None and time.perf_counter() >= deadline:
                return finish(proven_optimal, "optimal" if proven_optimal else "deadline",
                              min(best, floor))
            if ((graph.options.max_expansions is not None
                 and expanded >= graph.options.max_expansions)
                    or (graph.options.max_labels is not None
                        and generated >= graph.options.max_labels)):
                return finish(proven_optimal, "optimal" if proven_optimal else "search_cap",
                              min(best, floor))
            if endpoint_dp_at >= 0 and expanded >= endpoint_dp_at:
                endpoint_dp_at = -1
                from .endpoint_dp import run_endpoint_dp_check
                active_cost = best if snap is None else reported_cost
                dp_outcome = run_endpoint_dp_check(
                    graph, exact_prices, settings, forbidden_rows, known_canonical,
                    incumbent_cost=active_cost, deadline=deadline, skip_bound_on_stop=True,
                )
                endpoint_dp_checks += 1
                endpoint_dp_s += dp_outcome.elapsed_s
                bound_build_s += dp_outcome.elapsed_s
                endpoint_dp_states += dp_outcome.table_states
                if deadline is not None and time.perf_counter() >= deadline:
                    return finish(proven_optimal, "optimal" if proven_optimal else "deadline",
                                  min(best, floor))
                if dp_outcome.route is not None:
                    accept(dp_outcome.route, already_canonical=True, from_endpoint_dp=True)
                for dp_extra in dp_outcome.extra_routes:
                    accept(dp_extra, already_canonical=True, from_endpoint_dp=True)
                active_route, active_cost = (incumbent, best) if snap is None else (reported, reported_cost)
                if math.isfinite(dp_outcome.cost_floor):
                    if dp_outcome.cost_floor > active_cost + 1e-8:
                        raise AssertionError(
                            f"Endpoint DP cost floor {dp_outcome.cost_floor} exceeds feasible incumbent {active_cost}"
                        )
                    endpoint_dp_floor = max(endpoint_dp_floor, min(dp_outcome.cost_floor, active_cost))
                elif dp_outcome.cost_floor == math.inf:
                    if math.isfinite(active_cost):
                        raise AssertionError(
                            f"Endpoint DP certified infeasible (+inf) despite feasible incumbent {active_cost}"
                        )
                    endpoint_dp_floor = math.inf
                handoff_bound = dp_outcome.suffix_bound if graph.options.endpoint_dp_table_handoff else None
                handoff_builder = (
                    dp_outcome.build_suffix_bound if graph.options.endpoint_dp_table_handoff else None
                )
                dp_outcome = None
                if early_return:
                    if endpoint_dp_floor > -math.inf:
                        dp_upper = pricing_margin - endpoint_dp_floor
                        if dp_upper <= improvement_tolerance:
                            endpoint_dp_stops += 1
                            return finish(True, "no_improvement", floor)
                        if early_candidate_ready:
                            endpoint_dp_stops += 1
                            return finish(proven_optimal, "optimal" if proven_optimal else "improving_column",
                                          min(best, floor))
                        if dp_upper < gain_stop:
                            endpoint_dp_stops += 1
                            return finish(proven_optimal, "optimal" if proven_optimal else "gain_bound",
                                          min(best, floor))
                    elif early_candidate_ready:
                        endpoint_dp_stops += 1
                        return finish(proven_optimal, "optimal" if proven_optimal else "improving_column",
                                      min(best, floor))
                else:
                    if (
                        (
                            distinct_pool is None
                            or len(distinct_pool) >= settings.max_routes
                            or settings.extra_route_expansions == 0
                            or (
                                settings.target_cost is not None
                                and endpoint_dp_floor >= pricing_margin - settings.epsilon
                            )
                        )
                        and active_route is not None
                        and endpoint_dp_floor >= active_cost - tol
                    ):
                        endpoint_dp_stops += 1
                        return finish(True, "optimal", floor)
                    if active_route is None and endpoint_dp_floor == math.inf:
                        endpoint_dp_stops += 1
                        return finish(True, "infeasible", math.inf)
                if handoff_bound is None and handoff_builder is not None:
                    handoff_started = time.perf_counter()
                    handoff_bound = handoff_builder()
                    handoff_elapsed = time.perf_counter() - handoff_started
                    endpoint_dp_s += handoff_elapsed
                    bound_build_s += handoff_elapsed
                    if deadline is not None and time.perf_counter() >= deadline:
                        handoff_builder = None
                        handoff_bound = None
                        return finish(proven_optimal, "optimal" if proven_optimal else "deadline",
                                      min(best, floor))
                handoff_builder = None
                if handoff_bound is not None:
                    endpoint_dp_handoffs += 1
                    install_suffix_bound(handoff_bound)
                    handoff_bound = None
                continue
            if activate_at >= 0 and expanded >= activate_at:
                activate_at = -1
                prepare_completion()
                # Check the same live frontier and the original deadline after setup.
                continue
            if forward_dp:
                label_floor, label = frontier.pop()
                active_floor = label_floor
                if ((history is not None and label in history.dead) or label_floor >= limit):
                    continue
                kind = index = 0
            else:
                if queue_is_native:
                    nqueue.pop_step(floor, limit)
                    kind, label, index = nqueue.last_kind, nqueue.last_wlabel, nqueue.last_index
                else:
                    kind, label, index = queue.pop(floor, limit)
                if prune_only and labels.floors[label] >= limit:
                    if kind:
                        scans.pop(label, None)
                    continue
            if kind:
                successor_pops += 1
                entry = (scans[label][0][scans[label][1][index]] if compiled_search
                         else scans[label][index][1])
                schedule(label, index + 1)
                expand(label, entry)
                continue
            expanded += 1
            if labels.int_view[5, label]:
                if label not in checked_terminals:
                    check_destination(label)
                if forward_dp and early_candidate_ready:
                    return finish(proven_optimal, "optimal" if proven_optimal else "improving_column",
                                  min(best, frontier.floor))
                continue
            if lazy:
                schedule(label, 0)
            else:
                for entry in targets(label):
                    expand(label, entry)
        if proven_optimal:
            return finish(True, "optimal", min(best, break_floor))
        if best > limit:
            # Exhausted below the target: nothing improves, but the incumbent is not proven optimal.
            return finish(True, "no_improvement", limit)
        return finish(True, "optimal" if incumbent else "infeasible", best)
    except _QueuedDestinationStop as stopped:
        # The pre-pop minimum covers the active edge's second role and any unscanned siblings.
        if proven_optimal and str(stopped) == "improving_column":
            return finish(True, "optimal", min(best, floor))
        return finish(False, str(stopped), floor)
    except ForwardLimit as stopped:
        # The active parent covers every child omitted by an interrupted successor batch.
        if proven_optimal:
            return finish(True, "optimal", min(best, active_floor, frontier.floor))
        return finish(False, str(stopped), min(active_floor, frontier.floor))
    finally:
        # Cython closure environments retain helpers that point back to the whole search.
        # Break those references on every exit so arenas are released without waiting for GC.
        bound = enqueue = intern_paid = prepared_edge = targets = heading_of = None
        push_scan = schedule = prepare_completion = install_suffix_bound = None
        check_destination = accept = suffix_bound = nsuffix = nqueue = dp_outcome = None
