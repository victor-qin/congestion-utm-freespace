"""Whole-schedule column-generation orchestration.

This module deliberately contains no capacity-row geometry and no optimization
backend details.  It wires the three owners together instead: ``network``
certifies canonical claims, ``pricing`` searches one flight's finite DAG, and
``master`` solves the restricted master problem.  Keeping that boundary sharp
also makes the final repair pass use exactly the same column universe and row
semantics as the LP/IP loop.
"""

from __future__ import annotations

import gc
import heapq
import logging

import collections
from contextlib import ExitStack
import math
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ...config import SimConfig
from ...ledger import ReservationLedger
from ...types import FlightRequest, OperationalIntent, as_terminal
from .objective import DELAY_MODEL, CostModel, cost_model, evaluate_cost, level_altitude_s
from .network import (
    FlightGraph,
    FlightGraphInfeasible,
    RowIndex,
    RowKey,
    StaticTerminalCatalog,
    build_flight_graph,
    column_claims,
    shifted_claims_are_exact,
    terminal_catalog,
)
from .master import BackendDualSelection, BackendLpResult, BackendTimeout, RestrictedMaster
from .master import gurobi_lp_method as _gurobi_lp_method
from .master import gurobi_threads as _gurobi_threads
from .params import ColGenParams
from .pricing import (
    DualView,
    PricingTimeout,
    find_feasible_column,
    price_flight,
    seed_column,
    _seed_columns_per_level,
    _shortest_seed,
)
from .pricing_pool import PricingPool, certified_sweep_columns, make_pricing_platform, price_sweep
from .pricing_platform import PricingProblem
from .translate import Column, column_to_intent
from .worker_hosts import pool_host_counts

log = logging.getLogger(__name__)

_FEASIBILITY_TOL = 1e-7
_REDUCED_COST_TOL = 1e-9
_OBJECTIVE_TOL = 1e-8
# Nudge per unit of load/capacity for `emptiest_airspace_tiebreak`. Small enough to act as
# a tie-break: offline on the 1,537-flight cohort's min-norm duals, 25 of 5,135 pricings on
# nudged duals returned a route that was not an exact tie, losing at most 1.1e-5 s of true
# reduced cost.
_EMPTIEST_AIRSPACE_DELTA = 1e-7


def _dual_rule(params: ColGenParams) -> str | None:
    """The rule `master.select_duals` applies after every complete LP, or ``None``."""
    return ("min_price" if params.min_price_duals
            else "min_norm" if params.min_norm_duals is True else None)


def _check_dual_rule_backend(dual_rule: str | None, backend_name: str) -> None:
    """Reject dual-selection rules on backends without a secondary dual solver.

    Parameters
    ------------
    - dual_rule (str | None): ``"min_price"``, ``"min_norm"``, or ``None``.
    - backend_name (str): resolved backend name on the restricted master.

    Return
    --------
    - output (None): returns cleanly when ``dual_rule`` is compatible with ``backend_name``.
    """
    if dual_rule is not None and backend_name != "gurobi":
        raise ValueError(
            f"{dual_rule}_duals needs the Gurobi backend, but this solve resolved to "
            f"{backend_name!r}; set solver='gurobi' or turn {dual_rule}_duals off"
        )


@dataclass(frozen=True, slots=True)
class _PricingDuals:
    """Pricing dual vector, dual objective, and selection diagnostics for one CG round.

    Attributes
    ------------
    - row_duals (dict[RowKey, float]): capacity prices dispatched to pricing.
    - flight_duals (dict[int, float]): per-flight ``pi_f`` duals matching ``row_duals``.
    - dual_objective (float): ``b^T y`` of the duals dispatched to pricing.
    - selection (str): ``"lp"``, the applied ``dual_rule``, or ``"fallback"``.
    - status (str | None): backend status of the secondary solve, or ``"pricing_deadline"``.
    - elapsed_s (float): monotonic wall seconds spent inside secondary dual selection.
    - fell_back (bool): ``True`` when the secondary solve ran and declined to replace duals.

    """

    row_duals: dict[RowKey, float]
    flight_duals: dict[int, float]
    dual_objective: float
    selection: str
    status: str | None = None
    elapsed_s: float = 0.0
    fell_back: bool = False


def _select_pricing_duals(
    master: RestrictedMaster,
    dual_rule: str | None,
    lp_objective: float,
    row_duals: dict[RowKey, float],
    pricing_deadline: float,
    *,
    run_select: Callable[[str], BackendDualSelection] | None = None,
    log_fallback: bool = False,
) -> _PricingDuals:
    """Select the dual vector and matching ``b^T y`` objective for one pricing round.

    Parameters
    ------------
    - master (RestrictedMaster): master holding the just-solved LP and secondary solver.
    - dual_rule (str | None): ``"min_price"``, ``"min_norm"``, or ``None``.
    - lp_objective (float): objective of the clean ordinary LP just solved.
    - row_duals (dict[RowKey, float]): ordinary LP capacity prices from ``solve_lp``.
    - pricing_deadline (float): ``time.monotonic()`` cutoff for pricing and dual selection.
    - run_select (Callable[[str], BackendDualSelection] | None): optional wrapper around
      ``master.select_duals`` (used by ``ColGenSolver`` to record ``stage_s["select_duals"]``).
    - log_fallback (bool): whether to emit an info log line when selection falls back.

    Return
    --------
    - output (_PricingDuals): duals, dual objective, and round diagnostics for pricing.
    """
    flight_duals = master.flight_duals
    if dual_rule is None:
        return _PricingDuals(row_duals, flight_duals, lp_objective, "lp")
    remaining_s = pricing_deadline - time.monotonic()
    if remaining_s <= 0.0:
        return _PricingDuals(
            row_duals, flight_duals, lp_objective, "lp", status="pricing_deadline",
        )
    master.backend.time_limit_s = remaining_s
    selector = master.select_duals if run_select is None else run_select
    selection_started = time.monotonic()
    selection = selector(dual_rule)
    elapsed_s = time.monotonic() - selection_started
    if selection.row_duals is None:
        if log_fallback:
            log.info("  %s duals: %s, pricing on the LP's duals", dual_rule, selection.status)
        return _PricingDuals(
            row_duals,
            flight_duals,
            lp_objective,
            "fallback",
            status=selection.status,
            elapsed_s=elapsed_s,
            fell_back=True,
        )
    return _PricingDuals(
        dict(selection.row_duals),
        master.flight_duals,
        selection.dual_objective,
        dual_rule,
        status=selection.status,
        elapsed_s=elapsed_s,
    )


def _pricing_selection_stats(params: ColGenParams) -> dict[str, Any]:
    """Describe the selected pricing implementation even when setup stops early.

    Parameters
    ------------
    - params (ColGenParams): selected device, backend and numeric mode.

    Return
    --------
    - output (dict[str, Any]): configuration and zero-work defaults for pricing diagnostics.
    """
    return {
        "worker_seed_routes": params.worker_seed_routes,
        "initial_routes": params.initial_routes,
        "astar_initialization_s": 0.0,
        "astar_initialization_complete": False,
        "astar_accepted_routes": 0,
        "astar_imported_routes": 0,
        "astar_rejected_routes": {},
        "astar_nominal_fallback_routes": 0,
        "seed_pool_setup_s": 0.0,
        "pricing_device": params.pricing_device,
        "pricing_gpu_backend": params.pricing_gpu_backend,
        "pricing_cpu_recompute": params.pricing_cpu_recompute,
        "pricing_gpu_validate_routes": params.pricing_gpu_validate_routes,
        "pricing_gpu_prepare_workers": params.pricing_gpu_prepare_workers,
        "pricing_gpu_prepare_batch_size": params.pricing_gpu_prepare_batch_size,
        "pricing_gpu_prepare_max_bytes": params.pricing_gpu_prepare_max_bytes,
        "pricing_gpu_prepare_cache_bytes": params.pricing_gpu_prepare_cache_bytes,
        # Both change the answer, so a run must record which ran.
        "dual_rule": _dual_rule(params),
        "emptiest_airspace_tiebreak": params.effective_emptiest_airspace_tiebreak,
        "pricing_bound_certified": False,
        "pricing_search_complete": False,
        "last_pricing_status": "not_started",
        "pricing_failure_status": None,
        "gpu_dispatches": 0,
        "gpu_batches": 0,
        "gpu_cpu_recomputations": 0,
        "gpu_canonical_validations": 0,
        "gpu_canonical_validation_skips": 0,
        "gpu_canonical_rejections": 0,
        "gpu_unchecked_rejections": 0,
        "gpu_labels": 0,
        "approximate_pricing_sweeps": 0,
        "approximate_pricing_wall_s": 0.0,
    }


@dataclass(frozen=True, slots=True)
class ColGenResult:
    """Selected columns and diagnostics for one whole-schedule solve.

    A flight absent from :attr:`columns` is either an exhaustive optimizer
    denial or a compute-cap artifact.  ``budget_denied_flight_ids`` and
    ``search_exhausted_flight_ids`` partition those cases for ``batch.run_batch``,
    which turns the distinction into a :class:`DenialReason`.

    ``global_integer_gap`` (also exposed as ``ip_gap``) certifies the returned
    schedule against the global pricing bound. ``restricted_ip_gap`` and
    ``ip_optimal`` describe only the final IP over its generated column pool.
    """

    columns: dict[int, Column]
    stats: dict[str, Any]
    # With a dual-selection rule on, the master LP over the final pool, solved last (after the
    # final IP and repair) and returned with its own, unselected duals (see `_real_dual_lp`).
    # ``None`` with the rule off, when no budget remained, or when that LP failed.
    real_dual_lp: BackendLpResult | None = None
    # Lifted 3D OperationalIntents when unified 2D + post-hoc 3D lift runs
    # (``cell_capacity > 1`` and ``len(cfg.flight_levels_m) == cell_capacity``).
    # ``None`` on standard 3D or pure 2D sector solves.
    intents: dict[int, OperationalIntent] | None = None


def _fixed_loads(fixed_claims: Sequence[frozenset[RowKey]]) -> dict[RowKey, int]:
    """Aggregate already committed claims without losing repeated occupancy."""

    loads: Counter[RowKey] = Counter()
    for claim_set in fixed_claims:
        for raw_key in frozenset(claim_set):
            key = raw_key if isinstance(raw_key, RowKey) else RowKey(raw_key)
            loads[key] += 1
    return dict(loads)


def _coverage_diagnostics(master, x, rc_by_flight, benefit) -> dict:
    """Cross-reference LP coverage against the flights whose reduced cost is ~M.

    A flight the LP leaves uncovered has a slack cover constraint, so complementary
    slackness sets its dual to zero and pricing reports ``rc = M - cost - dual_cost``,
    i.e. roughly the whole benefit.  Those terms then dominate the Lagrangian bound
    ``LP + sum(max(0, rc))``.  This measures the overlap directly rather than inferring
    it, and reports the largest column cost -- the quantity that actually bounds how
    small ``M`` is allowed to be.

    Parameters
    ------------
    - master (RestrictedMaster): the solved master, read for its ``columns``.
    - x (Sequence[float]): the LP primal solution, one weight per master column.
    - rc_by_flight (Mapping[int, float]): per-flight reduced cost from the last pricing sweep.
    - benefit (float): the per-flight benefit ``M`` the near-``M`` test compares against.

    Return
    --------
    - output (dict): ``max_column_cost`` plus the counts ``n_uncovered``, ``n_rc_near_M``, and
      their overlap ``n_overlap``.
    """

    coverage: dict[int, float] = collections.defaultdict(float)
    max_cost = 0.0
    for value, column in zip(np.asarray(x, dtype=float), master.columns, strict=False):
        coverage[column.flight_id] += float(value)
        if column.delay_s > max_cost:
            max_cost = float(column.delay_s)
    uncovered = {f for f, v in coverage.items() if v < 1.0 - 1e-6}
    contaminated = {f for f, rc in rc_by_flight.items() if rc > 0.5 * float(benefit)}
    return {
        "max_column_cost": max_cost,
        "n_uncovered": len(uncovered),
        "n_rc_near_M": len(contaminated),
        "n_overlap": len(uncovered & contaminated),
    }


def _canonical_column(
    column: Column, graph: FlightGraph, cfg: SimConfig, *, model: CostModel | None = None
) -> Column:
    """Certify claims, and reprice imported columns in the current solve's model.

    Internal pricing columns already carry certified costs. Imported seeds may come
    from another objective or config, so their stored cost is never authoritative.
    """

    intent = None if model is None else column_to_intent(column, graph.request, cfg)
    claims = column_claims(column, graph, cfg, _intent=intent)
    cost = column.delay_s if model is None else model.intent_cost(intent, cfg)
    if column.claims == claims and column.delay_s == cost:
        return column
    return replace(column, claims=claims, delay_s=cost)


def _shift_claims(claims: Sequence[RowKey] | frozenset[RowKey], steps: int) -> frozenset[RowKey]:
    """Translate every canonical capacity claim by whole lattice periods."""

    if steps == 0:
        return frozenset(claims)
    shifted: set[RowKey] = set()
    for row in claims:
        if row.kind == "cell":
            q, r = row.cell_coord
            shifted.add(RowKey.cell(q, r, row.level, row.step + steps))
        else:
            shifted.add(RowKey.term(row.terminal_id, row.step + steps))
    return frozenset(shifted)


def _shift_column(
    column: Column, departure_step: int, cfg: SimConfig, model: CostModel = DELAY_MODEL
) -> Column:
    """Return the same certified spatial route at a later integer departure.

    Parameters
    ------------
    - column (Column): the seed whose spatial route is preserved.
    - departure_step (int): the new departure step; must be at or after ``column``'s own.
    - cfg (SimConfig): supplies ``dt_s`` for the added ground-delay term.
    - model (CostModel): supplies ``ground_weight`` for the added delay; defaults to
      ``DELAY_MODEL``.

    Return
    --------
    - output (Column): the route at ``departure_step`` with ground delay added and claims
      shifted; raises ``ValueError`` if ``departure_step`` is earlier than the column's.
    """

    delta = departure_step - column.departure_step
    if delta < 0:
        raise ValueError("a seed column can only be shifted later")
    return replace(
        column,
        departure_step=departure_step,
        return_departure_step=(
            None
            if column.return_departure_step is None
            else column.return_departure_step + delta
        ),
        # A pure clock translation adds GROUND delay only; the route, and so the air
        # term, is invariant.  See colgen.objective.
        delay_s=column.delay_s + model.ground_weight * (delta * cfg.dt_s),
        claims=_shift_claims(column.claims, delta),
    )


def _retime_column(
    column: Column,
    departure_step: int,
    graph: FlightGraph,
    cfg: SimConfig,
    model: CostModel,
    *,
    air_hold_s: float,
    air_detour_s: float,
) -> Column:
    """Re-time a certified route and price its absolute ground and preserved air terms."""

    delta = departure_step - column.departure_step
    ret_step = None if column.return_departure_step is None else column.return_departure_step + delta
    delay_s = (
        0.0
        if ret_step is not None
        else evaluate_cost(
            model,
            ground_s=(departure_step - graph.base_step) * cfg.dt_s,
            air_hold_s=air_hold_s,
            air_detour_s=air_detour_s,
            altitude_s=level_altitude_s(cfg, column.level),
        )
    )
    shifted = replace(
        column,
        departure_step=departure_step,
        return_departure_step=ret_step,
        claims=_shift_claims(column.claims, delta),
        delay_s=delay_s,
    )
    return _canonical_column(shifted, graph, cfg, model=model if shifted.is_round_trip else None)


def _column_latest_departure(column: Column, graph: FlightGraph) -> int:
    """Return the latest legal departure step for pure time-shifts of ``column``."""
    latest = graph.leg_latest_departure(
        column.level, column.origin_lane_idx, len(column.cell_path) - 1
    )
    if column.is_round_trip:
        ret_graph = graph.return_graph
        assert ret_graph is not None and column.return_departure_step is not None
        ret_latest = ret_graph.leg_latest_departure(
            column.level, column.return_origin_lane_idx, len(column.return_cell_path) - 1
        )
        latest = min(latest, column.departure_step + (ret_latest - column.return_departure_step))
    return latest


def _add_departure_ladder(
    master, seed, graph, cfg, model, steps: int, stride: int = 1,
    *, forbidden_rows: AbstractSet[RowKey] = frozenset(),
) -> int:
    """Offer the master `steps` pure clock translations of one flight's seed.

    One rung of the warm pool's init (see context/figures/cg_loop.png).
    Pricing otherwise spends its early iterations rediscovering exactly these (most of the
    columns a converged solve adds after the first are time shifts of a route already in
    the pool).  A shift is a `_shift_column` translation -- arithmetic, no DP -- so handing
    them over up front converts that search into addition.

    Depth has a knee; more is not better.  Past the largest delay any optimal schedule
    actually uses, extra rungs add departures no schedule wants and tied columns feed the
    master's degeneracy instead of resolving it.  So the useful depth is set by the
    solution's slip, not by `max_ground_delay_s` (which permits far more).  Denser traffic
    slips further and moves the knee, so the shipped depth is calibrated, not universal.

    Parameters
    ------------
    - master (RestrictedMaster): receives each rung via ``master.add_column``.
    - seed (Column): the flight's seed column whose clock is translated.
    - graph (FlightGraph): the flight's pricing graph, supplying the departure/horizon bounds.
    - cfg (SimConfig): supplies ``dt_s`` and lattice geometry.
    - model (CostModel): cost weights for each shifted column's ``delay_s``.
    - steps (int): maximum number of departure alternatives to offer.
    - stride (int): lattice steps between alternatives; trades resolution for span.
    - forbidden_rows (AbstractSet[RowKey]): fixed-claim walls that any added rung must avoid.

    Return
    --------
    - output (int): the number of ladder columns added (``0`` when ``steps <= 0`` or none fit
      before the flight's latest feasible departure).
    """

    if steps <= 0:
        return 0
    if stride < 1:
        raise ValueError("stride must be positive")
    # BOTH bounds, stated.  `latest_departure_step` alone is not the limit: this path must
    # also arrive by `max_step`, which is the bound `_initial_feasible_selection` computes
    # explicitly for the same reason.  Leaving it to be caught as a `ValueError` from
    # `column_claims` works -- the horizon is the only shift-dependent failure, since a
    # clock translation leaves the wall verdict and the detour budget invariant, and it is
    # monotone in `step` so `break` is right -- but `column_claims` raises `ValueError` for
    # eight other reasons too, and every one of them would be silently read as "the ladder
    # ended here" rather than as the regression it would be.
    latest = _column_latest_departure(seed, graph)
    max_ground_steps = graph.max_ground_steps
    added = 0
    # `steps` stays a COLUMN COUNT under any stride -- the span is `steps * stride` -- so
    # the two knobs are independent and the calibrated depth above keeps its meaning.
    # `latest` still truncates, so a strided ladder on a tight horizon simply yields fewer
    # rungs rather than overshooting it.
    for k in range(1, steps + 1):
        step = seed.departure_step + k * stride
        if step > latest:
            break
        delta = step - seed.departure_step
        if seed.is_round_trip:
            assert seed.return_departure_step is not None
            new_ret_dep = seed.return_departure_step + delta
            new_arr_1 = graph.outbound_arrival_step(
                step, seed.origin_lane_idx, len(seed.cell_path) - 1, seed.level
            )
            new_ret_base = graph.return_base_step(new_arr_1, seed.level)
            if not new_ret_base <= new_ret_dep <= new_ret_base + max_ground_steps:
                continue
            exact_shift = shifted_claims_are_exact(seed, graph, cfg, step)
            shifted = replace(
                seed,
                departure_step=step,
                return_departure_step=new_ret_dep,
                claims=frozenset(),
                delay_s=seed.delay_s + model.ground_weight * (delta * cfg.dt_s),
            )
            try:
                canonical = _canonical_column(
                    shifted, graph, cfg, model=None if exact_shift else model
                )
            except ValueError:
                continue
        else:
            shifted = replace(
                seed, departure_step=step, claims=frozenset(),
                delay_s=seed.delay_s + model.ground_weight * (delta * cfg.dt_s),
            )
            canonical = _canonical_column(shifted, graph, cfg)
        if forbidden_rows and not canonical.claims.isdisjoint(forbidden_rows):
            continue
        master.add_column(canonical)
        added += 1
    return added


def _initial_feasible_selection(
    seeds: Mapping[int, Column],
    graphs: Mapping[int, FlightGraph],
    fixed_loads: Mapping[RowKey, int],
    row_index: RowIndex,
    cfg: SimConfig,
    *,
    deadline: float | None = None,
    model: CostModel = DELAY_MODEL,
    level_seeds: Mapping[int, Sequence[Column]] | None = None,
) -> dict[int, Column]:
    """Greedily ground-shift seed paths into a globally feasible RMP incumbent.

    This is an acceleration, not a restriction: nominal seeds remain in the
    master, and pricing can add every route in the original universe.  Seeding
    the RMP with a real all-flight incumbent prevents a time-capped solve from
    discarding known coverage and then repeating the same search in repair.

    Parameters
    ------------
    - seeds (Mapping[int, Column]): flight id -> the flight's nominal seed column.
    - graphs (Mapping[int, FlightGraph]): flight id -> the flight's pricing graph.
    - fixed_loads (Mapping[RowKey, int]): pre-committed row occupancy every pick must respect.
    - row_index (RowIndex): supplies each capacity row's ``cap``.
    - cfg (SimConfig): supplies ``dt_s`` and geometry.
    - deadline (float | None): ``time.monotonic`` cutoff; ``None`` disables the timeout.
    - model (CostModel): cost weights for each shift's ``delay_s``; defaults to ``DELAY_MODEL``.
    - level_seeds (Mapping[int, Sequence[Column]] | None): optional per-flight nominal seeds
      across multiple cruise levels; when a flight has more than one seed, shifts are tried in
      ascending ``delay_s`` order across levels before falling back to longer ground holds.

    Return
    --------
    - output (dict[int, Column]): flight id -> chosen shifted column, sorted by flight id;
      flights that never fit (or that the deadline cut off) are omitted.
    """

    selected: dict[int, Column] = {}
    loads: Counter[RowKey] = Counter(fixed_loads)
    order = sorted(
        (graphs[flight_id] for flight_id in seeds),
        key=lambda graph: (graph.request.t_departure, graph.request.flight_id),
    )
    for graph in order:
        if deadline is not None and time.monotonic() >= deadline:
            break
        flight_id = graph.request.flight_id
        seed = seeds[flight_id]
        base_seeds = tuple(level_seeds.get(flight_id, ())) if level_seeds is not None else ()
        max_ground_steps = graph.max_ground_steps
        if len(base_seeds) <= 1:
            latest_departure = _column_latest_departure(seed, graph)
            for departure_step in range(seed.departure_step, latest_departure + 1):
                if deadline is not None and time.monotonic() >= deadline:
                    return dict(sorted(selected.items()))
                candidate = _shift_column(seed, departure_step, cfg, model)
                if candidate.is_round_trip:
                    assert candidate.return_departure_step is not None
                    arr_1 = graph.outbound_arrival_step(
                        departure_step, candidate.origin_lane_idx, len(candidate.cell_path) - 1,
                        candidate.level,
                    )
                    ret_base = graph.return_base_step(arr_1, candidate.level)
                    if not ret_base <= candidate.return_departure_step <= ret_base + max_ground_steps:
                        continue
                if any(loads[row] + 1 > row_index.cap(row) for row in candidate.claims):
                    continue
                # Time translation is exact for this fixed path.  Re-run the
                # authoritative gate once for the chosen shift as a defensive
                # assertion against future claim-window changes.
                if candidate.is_round_trip:
                    try:
                        candidate = _canonical_column(candidate, graph, cfg, model=model)
                    except ValueError:
                        continue
                else:
                    candidate = _canonical_column(candidate, graph, cfg)
                if any(loads[row] + 1 > row_index.cap(row) for row in candidate.claims):
                    continue
                selected[flight_id] = candidate
                loads.update(candidate.claims)
                break
            continue

        latest_by_idx = [_column_latest_departure(bs, graph) for bs in base_seeds]
        heap: list[tuple[float, int, int, int]] = [
            (bs.delay_s, bs.departure_step, bs.level, idx)
            for idx, bs in enumerate(base_seeds)
            if bs.departure_step <= latest_by_idx[idx]
        ]
        heapq.heapify(heap)
        while heap:
            if deadline is not None and time.monotonic() >= deadline:
                return dict(sorted(selected.items()))
            _cost, departure_step, _lv, idx = heapq.heappop(heap)
            base_seed = base_seeds[idx]
            next_step = departure_step + 1
            if next_step <= latest_by_idx[idx]:
                heapq.heappush(
                    heap,
                    (
                        base_seed.delay_s
                        + model.ground_weight * ((next_step - base_seed.departure_step) * cfg.dt_s),
                        next_step,
                        base_seed.level,
                        idx,
                    ),
                )
            candidate = _shift_column(base_seed, departure_step, cfg, model)
            if candidate.is_round_trip:
                assert candidate.return_departure_step is not None
                arr_1 = graph.outbound_arrival_step(
                    departure_step, candidate.origin_lane_idx, len(candidate.cell_path) - 1,
                    candidate.level,
                )
                ret_base = graph.return_base_step(arr_1, candidate.level)
                if not ret_base <= candidate.return_departure_step <= ret_base + max_ground_steps:
                    continue
            if any(loads[row] + 1 > row_index.cap(row) for row in candidate.claims):
                continue
            if candidate.is_round_trip:
                try:
                    candidate = _canonical_column(candidate, graph, cfg, model=model)
                except ValueError:
                    continue
            else:
                candidate = _canonical_column(candidate, graph, cfg)
            if any(loads[row] + 1 > row_index.cap(row) for row in candidate.claims):
                continue
            selected[flight_id] = candidate
            loads.update(candidate.claims)
            break
    return dict(sorted(selected.items()))


def _greedy_feasible_selection(
    graphs: Mapping[int, FlightGraph],
    fixed_loads: Mapping[RowKey, int],
    row_index: RowIndex,
    cfg: SimConfig,
    params: ColGenParams,
    *,
    deadline: float,
    initial: Mapping[int, Column] | None = None,
) -> tuple[dict[int, Column], bool]:
    """Improve a complete seed incumbent with lazy best-first local searches.

    The shifted-seed schedule above is a cheap fallback, but it cannot route
    around a busy cell.  This post-first-LP pass removes one flight at a time
    from the incumbent, asks the pricing topology for a lower-delay replacement
    avoiding every other selected column, and restores the old column when no
    improvement is found.  A timeout therefore keeps a complete feasible
    schedule instead of discarding a partially built prefix.  It remains only
    an incumbent heuristic and never contributes to a global bound.

    Parameters
    ------------
    - graphs (Mapping[int, FlightGraph]): flight id -> the flight's pricing graph.
    - fixed_loads (Mapping[RowKey, int]): pre-committed row occupancy every pick must respect.
    - row_index (RowIndex): supplies each capacity row's ``cap``.
    - cfg (SimConfig): supplies geometry and, with ``params``, the cost model.
    - params (ColGenParams): supplies ``n_heuristic_tries`` (the candidate cap) and cost weights.
    - deadline (float): ``time.monotonic`` cutoff for the whole sweep.
    - initial (Mapping[int, Column] | None): the complete incumbent to improve; ``None`` starts
      from an empty selection.

    Return
    --------
    - output (tuple[dict[int, Column], bool]): the improved selection sorted by flight id, and
      a flag that is ``True`` only when every candidate flight was tried within the deadline.
    """

    model = cost_model(cfg, params)
    selected: dict[int, Column] = dict(initial or {})
    loads = _loads_for(selected, fixed_loads)
    saturated = {
        row for row, load in loads.items() if load >= row_index.cap(row)
    }

    def remove_claims(claims: frozenset[RowKey]) -> None:
        for row in claims:
            old_load = loads[row]
            new_load = old_load - 1
            if new_load:
                loads[row] = new_load
            else:
                del loads[row]
            if old_load >= row_index.cap(row) and new_load < row_index.cap(row):
                saturated.discard(row)

    def add_claims(claims: frozenset[RowKey]) -> None:
        for row in claims:
            old_load = loads[row]
            new_load = old_load + 1
            loads[row] = new_load
            if old_load < row_index.cap(row) <= new_load:
                saturated.add(row)

    order = sorted(
        (
            graph
            for graph in graphs.values()
            if graph.request.flight_id not in selected
            or selected[graph.request.flight_id].delay_s > _OBJECTIVE_TOL
        ),
        key=lambda graph: (
            -selected[graph.request.flight_id].delay_s
            if graph.request.flight_id in selected
            else -math.inf,
            graph.request.t_departure,
            graph.request.flight_id,
        ),
    )
    candidate_limit = max(64, params.n_heuristic_tries * 16)
    completed = len(order) <= candidate_limit
    order = order[:candidate_limit]
    for graph_index, graph in enumerate(order):
        if time.monotonic() >= deadline:
            return dict(sorted(selected.items())), False
        flight_id = graph.request.flight_id
        incumbent = selected.pop(flight_id, None)
        if incumbent is not None:
            remove_claims(incumbent.claims)

        now = time.monotonic()
        attempts_remaining = len(order) - graph_index
        # Reserve an equal share for every remaining flight.  Easy A* searches
        # return early and donate their unused share; a hard flight times out
        # locally instead of preventing the rest of the sweep from being tried.
        flight_deadline = min(deadline, now + (deadline - now) / attempts_remaining)
        try:
            candidate = find_feasible_column(
                graph,
                cfg,
                forbidden_rows=saturated,
                improve_below_delay_s=(
                    None if incumbent is None else incumbent.delay_s
                ),
                deadline=flight_deadline,
                model=model,
            )
        except PricingTimeout:
            completed = False
            if incumbent is not None:
                selected[flight_id] = incumbent
                add_claims(incumbent.claims)
            continue
        if candidate is None or (
            incumbent is not None
            and not _better_selection(
                {flight_id: candidate},
                {flight_id: incumbent},
                benefit=0.0,
            )
        ):
            if incumbent is not None:
                selected[flight_id] = incumbent
                add_claims(incumbent.claims)
            continue
        candidate = _canonical_column(candidate, graph, cfg)
        if any(loads[row] + 1 > row_index.cap(row) for row in candidate.claims):
            raise RuntimeError(
                f"greedy pricing returned an infeasible column for flight "
                f"{graph.request.flight_id}"
            )
        selected[flight_id] = candidate
        add_claims(candidate.claims)
    return dict(sorted(selected.items())), completed


def _column_key(column: Column) -> tuple[Any, ...]:
    """A backend-independent tie-break key for reproducible incumbents."""

    base = (
        column.departure_step,
        column.level,
        -1 if column.origin_lane_idx is None else column.origin_lane_idx,
        -1 if column.dest_lane_idx is None else column.dest_lane_idx,
        column.cell_path,
    )
    if not column.is_round_trip:
        return base
    return (
        *base,
        column.return_departure_step,
        -1 if column.return_origin_lane_idx is None else column.return_origin_lane_idx,
        -1 if column.return_dest_lane_idx is None else column.return_dest_lane_idx,
        column.return_cell_path,
    )


def _selection_key(selection: Mapping[int, Column]) -> tuple[Any, ...]:
    return tuple((flight_id, _column_key(selection[flight_id])) for flight_id in sorted(selection))


def _selection_objective(selection: Mapping[int, Column], benefit: float) -> float:
    # ``delay_s`` already carries whatever the objective weights made it -- see
    # colgen.objective -- so this stays a plain difference.
    return math.fsum(benefit - column.delay_s for column in selection.values())


def _better_selection(
    candidate: Mapping[int, Column],
    incumbent: Mapping[int, Column],
    benefit: float,
) -> bool:
    """Compare maximize-sense incumbents, with a deterministic exact-tie rule.

    Parameters
    ------------
    - candidate (Mapping[int, Column]): the proposed selection.
    - incumbent (Mapping[int, Column]): the selection to beat.
    - benefit (float): the per-flight benefit ``M`` both selections are scored against.

    Return
    --------
    - output (bool): ``True`` when ``candidate`` scores higher (maximize sense), or on an exact
      tie has the lexicographically smaller selection key.
    """

    candidate_obj = _selection_objective(candidate, benefit)
    incumbent_obj = _selection_objective(incumbent, benefit)
    if candidate_obj > incumbent_obj + _OBJECTIVE_TOL:
        return True
    if incumbent_obj > candidate_obj + _OBJECTIVE_TOL:
        return False
    return _selection_key(candidate) < _selection_key(incumbent)


def _emptiest_airspace_duals(
    capacity_duals: Mapping[Any, float], master: RestrictedMaster, x: Sequence[float],
    delta: float,
) -> tuple[dict[Any, float], float, int]:
    """
    Nudge the round's capacity prices toward empty airspace for pricing.

    Every row the LP solution ``x`` loads (fixed loads included) gains
    ``delta * load / capacity``. Any nonnegative row multipliers give a valid Lagrangian
    bound, so the nudged prices still bound the master if ``b^T y`` grows by the nudge times
    each row's right-hand side ``capacity - fixed load``; that increase is returned.

    Parameters
    ------------
    - capacity_duals (Mapping[Any, float]): the row prices pricing would otherwise use.
    - master (RestrictedMaster): the master whose pool ``x`` indexes (loads, capacities).
    - x (Sequence[float]): the row-clean LP solution the duals belong to.
    - delta (float): nudge per unit of load / capacity.

    Return
    --------
    - output (tuple[dict[Any, float], float, int]): nudged prices, the increase of
      ``b^T y``, and the number of rows nudged.
    """
    nudged = dict(capacity_duals)
    increase: list[float] = []
    loads = master.fractional_loads(x)
    for row, load in loads.items():
        cap = master.row_index.cap(row)
        if cap <= 0 or load <= 0.0:
            continue
        step = delta * load / cap
        nudged[row] = nudged.get(row, 0.0) + step
        increase.append((cap - master.fixed_loads.get(row, 0)) * step)
    return nudged, math.fsum(increase), len(increase)


def _relative_revenue_gap(upper_bound: float, rmp_value: float) -> float:
    """The paper's gap, equations (10) and (11): ``(UB - RMP) / RMP``.

    Measured on the maximize objective, whose scale includes ``n * M``.  That
    normalization is the whole difference from :func:`_relative_cost_gap`: the same
    absolute slack reads as a tiny fraction of revenue here but a large fraction of cost
    there, for the identical solution.  The paper's thresholds (0.01% for the LP, 0.1% for
    the heuristic) are calibrated against this revenue scale.
    """

    if not math.isfinite(upper_bound) or not math.isfinite(rmp_value):
        return math.inf
    # Test the numerator before the scale.  A bound that coincides with the RMP has
    # closed, and that is true at any scale including zero -- which is reachable here,
    # because a one-flight master whose only column exactly consumes its benefit prices
    # out at objective 0.  Dividing first would report that tight bound as `inf`.
    absolute = max(0.0, upper_bound - rmp_value)
    if absolute <= 0.0:
        return 0.0
    denominator = abs(rmp_value)
    if denominator <= 0.0:
        return math.inf
    return absolute / denominator


def _relative_cost_gap(cost_upper_bound: float, cost_lower_bound: float) -> float:
    """Return a relative minimization gap in transformed delay currency.

    Master revenue includes the large per-flight benefit ``M``.  Normalizing a
    gap by that revenue would make a few seconds of delay look converged.  The
    equivalent minimization objective charges delay to selected flights and
    ``M`` to an omitted flight; its scale is the one the configured gaps mean.
    """

    if not math.isfinite(cost_upper_bound) or not math.isfinite(cost_lower_bound):
        return math.inf
    return max(0.0, cost_upper_bound - cost_lower_bound) / max(1.0, abs(cost_upper_bound))


def _integer_gap_stats(
    upper_bound: float, objective: float, total_benefit: float, params: ColGenParams
) -> dict[str, float | bool]:
    """Global certificates for the returned integer schedule, including repair.

    The restricted IP's own bound cannot certify columns outside its pool. Keep
    that diagnostic separate, and use the pricing bound on every result path.
    """

    revenue_gap = _relative_revenue_gap(upper_bound, objective)
    cost_gap = _relative_cost_gap(total_benefit - objective, total_benefit - upper_bound)
    gap = revenue_gap if params.gap_metric == "revenue" else cost_gap
    return {
        "global_integer_gap": gap,
        "global_integer_gap_cost": cost_gap,
        "global_integer_gap_revenue": revenue_gap,
        "ip_gap": gap,
        "ip_gap_met": gap <= params.ip_gap,
        "ip_gap_revenue": revenue_gap,
    }


def _loads_for(
    selection: Mapping[int, Column], fixed_loads: Mapping[RowKey, int]
) -> Counter[RowKey]:
    loads: Counter[RowKey] = Counter(fixed_loads)
    for column in selection.values():
        loads.update(column.claims)
    return loads


def _assert_claim_feasible(
    selection: Mapping[int, Column],
    fixed_loads: Mapping[RowKey, int],
    row_index: RowIndex,
) -> Counter[RowKey]:
    """Independently referee an integer selection against all canonical claims.

    Parameters
    ------------
    - selection (Mapping[int, Column]): the integer selection under audit.
    - fixed_loads (Mapping[RowKey, int]): pre-committed occupancy folded into the totals.
    - row_index (RowIndex): supplies each capacity row's ``cap``.

    Return
    --------
    - output (Counter[RowKey]): the aggregate per-row load (selection plus fixed); raises
      ``RuntimeError`` if any row's load exceeds its capacity.
    """

    loads = _loads_for(selection, fixed_loads)
    for row, load in loads.items():
        capacity = row_index.cap(row)
        if load > capacity:
            raise RuntimeError(
                f"colgen returned row-infeasible selection at {tuple(row)!r}: "
                f"load {load} > capacity {capacity}"
            )
    return loads


def _static_wall_conflict(
    intents: Sequence[OperationalIntent],
    cfg: SimConfig,
    static_terminals: Iterable[Any] = (),
) -> tuple[int, int] | None:
    """Return the first ``(flight_id, -1)`` violating a permanent static terminal wall.

    Replays accepted intents against a static-terminal-only ledger without committing
    dynamic flight volumes, so 2D multi-capacity schedules (deferred height assignment)
    still enforce permanent terminal walls while bypassing single-altitude inter-flight
    3D collision checks.

    Parameters
    ------------
    - intents (Sequence[OperationalIntent]): accepted intents to check against static walls.
    - cfg (SimConfig): configures the fresh replay ledger.
    - static_terminals (Iterable[Any]): ``(center, Terminal)`` pairs registered permanently.

    Return
    --------
    - output (tuple[int, int] | None): ``(flight_id, -1)`` on the first static-wall hit,
      or ``None`` when all accepted intents clear every static terminal wall.
    """
    led = ReservationLedger(cfg)
    for center, term in static_terminals:
        led.register_static_terminal(center, term)
    for intent in intents:
        if not intent.accepted or not intent.volumes:
            continue
        hits = led.conflicts(intent.volumes)
        if hits:
            return (intent.request.flight_id, hits[0][0])
    return None


def _has_clique(
    core_nodes: list[int],
    core_adj: dict[int, set[int]],
    target: int,
    budget: int = 5000,
) -> bool:
    """Search ``core_nodes`` for a clique of size ``target`` within ``budget`` steps.

    Returns ``False`` both when no such clique exists and when ``budget`` is exhausted;
    exact colorability is still determined by :func:`_color_component_dsatur`.
    """
    if target <= 1:
        return len(core_nodes) >= target
    if len(core_nodes) < target:
        return False
    if target == 2:
        return any(core_adj[u] for u in core_nodes)
    ordered = sorted(core_nodes, key=lambda u: (-len(core_adj[u]), u))
    pos = {u: i for i, u in enumerate(ordered)}
    fwd = {u: [v for v in sorted(core_adj[u]) if pos[v] > pos[u]] for u in ordered}
    steps = 0
    for u in ordered:
        cands = fwd[u]
        if len(cands) < target - 1:
            continue
        stack: list[tuple[int, list[int], int]] = [(1, cands, 0)]
        while stack:
            size, pool, idx = stack.pop()
            need = target - size
            if need <= 0:
                return True
            if len(pool) - idx < need:
                continue
            steps += 1
            if steps > budget:
                return False
            v = pool[idx]
            stack.append((size, pool, idx + 1))
            v_nbrs = core_adj[v]
            next_pool = [w for w in pool[idx + 1:] if w in v_nbrs]
            if len(next_pool) >= need - 1:
                if need == 1:
                    return True
                stack.append((size + 1, next_pool, 0))
    return False


def _color_component_dsatur(
    core_nodes: list[int],
    core_adj: dict[int, set[int]],
    k: int,
    node_budget: int = 10_000,
    deadline: float | None = None,
) -> tuple[bool | None, dict[int, int]]:
    """Attempt exact ``k``-coloring on a ``k``-core via bounded DSATUR backtracking.

    Parameters
    ------------
    - core_nodes (list[int]): vertices remaining after ``k``-degeneracy peeling.
    - core_adj (dict[int, set[int]]): induced adjacency lists over ``core_nodes``.
    - k (int): number of static cruise levels (``cell_capacity``).
    - node_budget (int): backtracking node cap per connected component.
    - deadline (float | None): optional ``time.monotonic`` cap bounding diagnostic runtime.

    Return
    --------
    - output (tuple[bool | None, dict[int, int]]): ``(colorable, assignment)`` where
      ``colorable`` is ``True`` (proven exact coloring found), ``False`` (proven impossible),
      or ``None`` (search hit ``node_budget`` or ``deadline``).
    """
    colors: dict[int, int] = {v: -1 for v in core_nodes}
    ordered = sorted(core_nodes, key=lambda v: (-len(core_adj[v]), v))
    u0 = ordered[0]
    u1 = max(core_adj[u0], key=lambda v: (len(core_adj[v]), -v))
    colors[u0] = 0
    colors[u1] = 1
    nbr_color_counts: dict[int, list[int]] = {v: [0] * k for v in core_nodes}
    for v in core_adj[u0]:
        nbr_color_counts[v][0] += 1
    for v in core_adj[u1]:
        nbr_color_counts[v][1] += 1

    # Stack stores undo frames for exact iterative DSATUR backtracking.
    uncolored = set(core_nodes) - {u0, u1}
    nodes_visited = 0

    def _pick_next() -> tuple[int, list[int]]:
        """Choose the uncolored vertex with highest saturation, then uncolored degree."""
        best_v = -1
        best_key = (-1, -1, 0)
        for v in uncolored:
            counts = nbr_color_counts[v]
            sat = sum(1 for c_cnt in counts if c_cnt > 0)
            rem_deg = sum(1 for w in core_adj[v] if w in uncolored)
            key = (sat, rem_deg, -v)
            if key > best_key:
                best_key = key
                best_v = v
        counts = nbr_color_counts[best_v]
        return best_v, [c for c in range(k) if counts[c] == 0]

    if not uncolored:
        return True, colors

    v_init, opts_init = _pick_next()
    max_init = 1
    opts_init = [c for c in opts_init if c <= min(max_init + 1, k - 1)]
    frames: list[tuple[int, list[int], int, int]] = [(v_init, opts_init, 0, max_init)]
    budget_hit = False
    while frames:
        v, opts, idx, prev_max = frames[-1]
        if idx >= len(opts):
            frames.pop()
            if colors[v] >= 0:
                old_c = colors[v]
                colors[v] = -1
                uncolored.add(v)
                for w in core_adj[v]:
                    nbr_color_counts[w][old_c] -= 1
            continue
        if colors[v] >= 0:
            old_c = colors[v]
            for w in core_adj[v]:
                nbr_color_counts[w][old_c] -= 1
            colors[v] = -1
            uncolored.add(v)
        c = opts[idx]
        frames[-1] = (v, opts, idx + 1, prev_max)
        nodes_visited += 1
        if nodes_visited > node_budget or (
            deadline is not None and (nodes_visited & 63) == 0 and time.monotonic() >= deadline
        ):
            budget_hit = True
            break
        colors[v] = c
        uncolored.remove(v)
        for w in core_adj[v]:
            nbr_color_counts[w][c] += 1
        if not uncolored:
            return True, colors
        next_max = c if c > prev_max else prev_max
        nv, nopts = _pick_next()
        cap_c = next_max + 1 if next_max + 1 < k - 1 else k - 1
        nopts = [nc for nc in nopts if nc <= cap_c]
        if not nopts:
            # Immediate backtrack without pushing a dead frame.
            colors[v] = -1
            uncolored.add(v)
            for w in core_adj[v]:
                nbr_color_counts[w][c] -= 1
            continue
        frames.append((nv, nopts, 0, next_max))
    return (None if budget_hit else False), {}


def _greedy_dsatur_with_unspill(
    core_nodes: list[int],
    core_adj: dict[int, set[int]],
    k: int,
) -> dict[int, int]:
    """Assign a conflict-free partial static ``k``-coloring, leaving blocked nodes at ``-1``."""
    colors: dict[int, int] = {v: -1 for v in core_nodes}
    uncolored = set(core_nodes)
    nbr_color_counts: dict[int, list[int]] = {v: [0] * k for v in core_nodes}
    while uncolored:
        best_v = max(
            uncolored,
            key=lambda v: (
                sum(1 for cnt in nbr_color_counts[v] if cnt > 0),
                len(core_adj[v]),
                -v,
            ),
        )
        uncolored.remove(best_v)
        free = next((c for c in range(k) if nbr_color_counts[best_v][c] == 0), -1)
        if free >= 0:
            colors[best_v] = free
            for w in core_adj[best_v]:
                nbr_color_counts[w][free] += 1
    # One-pass unspill: try shifting a unique color blocker to another free color.
    for u in sorted(v for v in core_nodes if colors[v] < 0):
        for c in range(k):
            blockers = [w for w in core_adj[u] if colors[w] == c]
            if len(blockers) != 1:
                continue
            blocker = blockers[0]
            alt = next(
                (c2 for c2 in range(k) if c2 != c and nbr_color_counts[blocker][c2] == 0),
                -1,
            )
            if alt >= 0:
                colors[blocker] = alt
                for w in core_adj[blocker]:
                    nbr_color_counts[w][c] -= 1
                    nbr_color_counts[w][alt] += 1
                colors[u] = c
                for w in core_adj[u]:
                    nbr_color_counts[w][c] += 1
                break
    return colors


def _color_component_bipartite_bfs(
    core_nodes: list[int],
    core_adj: dict[int, set[int]],
) -> tuple[bool, dict[int, int]]:
    """Test exact 2-colorability (bipartiteness) on ``core_nodes`` in ``O(|V| + |E|)`` via BFS.

    Each bipartite component is oriented so the larger side takes color ``0`` (more flights
    on the lowest cruise level).

    Parameters
    ------------
    - core_nodes (list[int]): vertices in the component to test.
    - core_adj (dict[int, set[int]]): induced undirected adjacency lists over ``core_nodes``.

    Return
    --------
    - output (tuple[bool, dict[int, int]]): ``(is_bipartite, colors)``; ``colors`` is empty
      when an odd cycle is found.
    """
    colors: dict[int, int] = {}
    for start in sorted(core_nodes):
        if start in colors:
            continue
        side_0: list[int] = [start]
        side_1: list[int] = []
        colors[start] = 0
        queue = collections.deque((start,))
        while queue:
            u = queue.popleft()
            next_c = 1 - colors[u]
            for w in core_adj[u]:
                existing = colors.get(w)
                if existing is None:
                    colors[w] = next_c
                    (side_0 if next_c == 0 else side_1).append(w)
                    queue.append(w)
                elif existing != next_c:
                    return False, {}
        if len(side_1) > len(side_0):
            for v in side_0:
                colors[v] = 1
            for v in side_1:
                colors[v] = 0
    return True, colors


def _odd_cycle_transversal_colors(
    core_nodes: list[int],
    core_adj: dict[int, set[int]],
    *,
    max_nodes: int = 200,
    time_limit_s: float = 1.0,
) -> dict[int, int] | None:
    """Compute a minimum-spill partial 2-coloring via exact Odd Cycle Transversal MILP.

    Parameters
    ------------
    - core_nodes (list[int]): vertices of an unbipartite component.
    - core_adj (dict[int, set[int]]): induced undirected adjacency lists over ``core_nodes``.
    - max_nodes (int): upper cap on component size before falling back to greedy unspill.
    - time_limit_s (float): solver wall-clock cap passed to HiGHS.

    Return
    --------
    - output (dict[int, int] | None): partial coloring mapping vertices to ``{0, 1, -1}``
      (``-1`` marks spilled flights), or ``None`` when capped or no incumbent is found.
    """
    n = len(core_nodes)
    if n == 0 or n > max_nodes:
        return None
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csc_matrix

    pos = {v: i for i, v in enumerate(core_nodes)}
    edges = [(pos[u], pos[w]) for u in core_nodes for w in core_adj[u] if w > u]
    n_vars = 3 * n
    # Variable layout: [x_{i,0} (0..n-1), x_{i,1} (n..2n-1), y_i (2n..3n-1)].
    c_obj = np.zeros(n_vars, dtype=float)
    spill_penalty = float(n + 1)
    c_obj[n : 2 * n] = 1.0
    c_obj[2 * n :] = spill_penalty

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    lb: list[float] = []
    ub: list[float] = []
    r_idx = 0
    for i in range(n):
        rows.extend((r_idx, r_idx, r_idx))
        cols.extend((i, n + i, 2 * n + i))
        vals.extend((1.0, 1.0, 1.0))
        lb.append(1.0)
        ub.append(1.0)
        r_idx += 1
    for i, j in edges:
        for color in (0, 1):
            offset = color * n
            rows.extend((r_idx, r_idx))
            cols.extend((offset + i, offset + j))
            vals.extend((1.0, 1.0))
            lb.append(-np.inf)
            ub.append(1.0)
            r_idx += 1
    mat = csc_matrix((vals, (rows, cols)), shape=(r_idx, n_vars))
    res = milp(
        c=c_obj,
        integrality=np.ones(n_vars, dtype=np.uint8),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(mat, np.asarray(lb), np.asarray(ub)),
        options={"disp": False, "presolve": True, "time_limit": time_limit_s},
    )
    if res.x is None or not np.all(np.isfinite(res.x)):
        return None
    sol = np.rint(np.clip(res.x, 0.0, 1.0))
    colors: dict[int, int] = {}
    for i, v in enumerate(core_nodes):
        if sol[2 * n + i] > 0.5:
            colors[v] = -1
        elif sol[i] > 0.5:
            colors[v] = 0
        else:
            colors[v] = 1
    return colors


def _sector_capacity_diagnostics(
    selection: Mapping[int, Column],
    fixed_loads: Mapping[RowKey, int],
    params: ColGenParams,
    *,
    n_levels: int = 1,
) -> dict[str, Any]:
    """Summarize 2D airspace cell occupancy and static ``k``-level colorability diagnostics.

    Parameters
    ------------
    - selection (Mapping[int, Column]): selected columns keyed by flight ID.
    - fixed_loads (Mapping[RowKey, int]): pre-committed row loads folded into occupancy.
    - params (ColGenParams): supplies ``cell_capacity`` and ``ground_pad_capacity``.
    - n_levels (int): configured physical flight-level count for non-unified solves.

    Return
    --------
    - output (dict[str, Any]): audit mode, cell/ground-pad peak occupancies, occupancy
      histogram, and static ``k``-coloring summary (marked ``applicable=False`` on physical
      ``cell_capacity == 1`` solves).
    """
    cell_cap = int(params.cell_capacity)
    ground_cap = int(params.ground_pad_capacity)
    audit_mode = "row_capacity_2d" if (cell_cap > 1 or ground_cap > 1) else "physical_3d"

    loads: Counter[RowKey] = Counter(fixed_loads)
    ordered_fids = sorted(selection)
    n_flights = len(ordered_fids)
    if cell_cap == 1:
        for fid in ordered_fids:
            for row in selection[fid].claims:
                loads[row] += 1
        cell_hist: Counter[int] = Counter()
        ground_peak = 0
        for row, load in loads.items():
            if row[0] != "cell" or load <= 0:
                continue
            if row[3] < 0:
                if load > ground_peak:
                    ground_peak = load
            else:
                cell_hist[load] += 1
        cell_peak = max(cell_hist, default=0)
        eff_levels = max(
            int(n_levels),
            max((int(col.level) + 1 for col in selection.values()), default=1),
            max((int(row[3]) + 1 for row in fixed_loads if row[0] == "cell" and row[3] >= 0), default=1),
        )
        level_counts = Counter(int(col.level) for col in selection.values())
        return {
            "cell_capacity": cell_cap,
            "ground_pad_capacity": ground_cap,
            "collision_audit_mode": audit_mode,
            "cell_row_peak_occupancy": int(cell_peak),
            "cell_row_occupancy_histogram": {
                int(occ): int(cnt) for occ, cnt in sorted(cell_hist.items())
            },
            "ground_pad_peak_occupancy": int(ground_peak),
            "static_level_coloring": {
                "applicable": False,
                "k_levels": int(eff_levels),
                "served_flights": int(n_flights),
                "conflict_edges": None,
                "conflict_flights": None,
                "max_clique_lower_bound": int(max(cell_peak, int(n_flights > 0))),
                "colorable": None,
                "cell_claim_graph_colorable": None,
                "customer_cylinder_overflight_pairs": None,
                "static_level_flights": int(n_flights) if cell_peak <= 1 else None,
                "dynamic_level_change_flights": 0 if cell_peak <= 1 else None,
                "level_assignment_counts": {
                    int(lv): int(cnt) for lv, cnt in sorted(level_counts.items())
                },
            },
            "lift_3d": None,
        }

    # Track first claimant lazily so single-occupant rows never allocate 1-element lists.
    first_holder: dict[RowKey, int] = {}
    row_holders: dict[RowKey, list[int]] = {}
    pad_triples: list[set[tuple[int, int, int]]] = [set() for _ in range(n_flights)]
    shared_with_fixed = False
    for v, fid in enumerate(ordered_fids):
        for row in selection[fid].claims:
            loads[row] += 1
            if row[0] != "cell":
                continue
            if row[3] < 0:
                pad_triples[v].add((row[1], row[2], row[4]))
                continue
            if fixed_loads.get(row, 0) > 0:
                shared_with_fixed = True
            prev = first_holder.get(row)
            if prev is None:
                first_holder[row] = v
            else:
                holders = row_holders.get(row)
                if holders is None:
                    row_holders[row] = [prev, v]
                else:
                    holders.append(v)

    cell_hist = Counter()
    ground_peak = 0
    for row, load in loads.items():
        if row[0] != "cell" or load <= 0:
            continue
        if row[3] < 0:
            if load > ground_peak:
                ground_peak = load
        else:
            cell_hist[load] += 1
    cell_peak = max(cell_hist, default=0)

    adj: list[set[int]] = [set() for _ in range(n_flights)]
    cyl_overflight_pairs: set[tuple[int, int]] = set()
    max_clique_lb = max(cell_peak, int(n_flights > 0))
    for row, holders in row_holders.items():
        m = len(holders)
        if m > max_clique_lb:
            max_clique_lb = m
        triple = (row[1], row[2], row[4])
        for i in range(m):
            u = holders[i]
            au = adj[u]
            u_pad = triple in pad_triples[u]
            for j in range(i + 1, m):
                w = holders[j]
                au.add(w)
                adj[w].add(u)
                if u_pad or triple in pad_triples[w]:
                    cyl_overflight_pairs.add((u, w) if u < w else (w, u))

    conflict_edges = sum(len(nbrs) for nbrs in adj) // 2
    conflict_flights = sum(1 for nbrs in adj if nbrs)
    if max_clique_lb < 3 and conflict_edges > 0:
        for u in range(n_flights):
            au = adj[u]
            if len(au) < 2:
                continue
            for v in au:
                if v <= u:
                    continue
                if any(w > v and w in adj[v] for w in au):
                    max_clique_lb = 3
                    break
            if max_clique_lb >= 3:
                break

    k = cell_cap
    dsatur_deadline = time.monotonic() + 1.0
    colors = [-1] * n_flights
    visited = [False] * n_flights
    comp_verdicts: list[bool | None] = []
    for start in range(n_flights):
        if visited[start]:
            continue
        comp: list[int] = []
        queue = collections.deque((start,))
        visited[start] = True
        while queue:
            u = queue.popleft()
            comp.append(u)
            for w in adj[u]:
                if not visited[w]:
                    visited[w] = True
                    queue.append(w)
        if len(comp) == 1:
            colors[start] = 0
            comp_verdicts.append(True)
            continue
        comp.sort()
        comp_set = set(comp)
        deg = {v: len(adj[v] & comp_set) for v in comp}
        peel_queue = collections.deque(v for v in comp if deg[v] < k)
        peeled_set = set(peel_queue)
        peel_stack: list[int] = []
        while peel_queue:
            v = peel_queue.popleft()
            peel_stack.append(v)
            for w in adj[v]:
                if w in comp_set and w not in peeled_set:
                    deg[w] -= 1
                    if deg[w] < k:
                        peeled_set.add(w)
                        peel_queue.append(w)
        core = [v for v in comp if v not in peeled_set]
        if not core:
            comp_verdicts.append(True)
        else:
            core_set = set(core)
            core_adj = {v: adj[v] & core_set for v in core}
            if k == 1:
                comp_verdicts.append(False)
                core_colors = _greedy_dsatur_with_unspill(core, core_adj, k)
            elif k == 2:
                bipartite, bip_colors = _color_component_bipartite_bfs(core, core_adj)
                if bipartite:
                    comp_verdicts.append(True)
                    core_colors = bip_colors
                else:
                    if 3 > max_clique_lb and _has_clique(core, core_adj, 3):
                        max_clique_lb = 3
                    comp_verdicts.append(False)
                    oct_colors = _odd_cycle_transversal_colors(core, core_adj)
                    core_colors = (
                        oct_colors
                        if oct_colors is not None
                        else _greedy_dsatur_with_unspill(core, core_adj, k)
                    )
            elif _has_clique(core, core_adj, k + 1):
                if k + 1 > max_clique_lb:
                    max_clique_lb = k + 1
                comp_verdicts.append(False)
                core_colors = _greedy_dsatur_with_unspill(core, core_adj, k)
            else:
                verdict, exact_colors = _color_component_dsatur(
                    core, core_adj, k, deadline=dsatur_deadline
                )
                comp_verdicts.append(verdict)
                core_colors = (
                    exact_colors
                    if verdict is True
                    else _greedy_dsatur_with_unspill(core, core_adj, k)
                )
            for v, col in core_colors.items():
                colors[v] = col
        # Every peeled vertex had < k remaining neighbors when removed, so a color exists.
        for v in reversed(peel_stack):
            used = {colors[w] for w in adj[v] if colors[w] >= 0}
            free = next((c for c in range(k) if c not in used), -1)
            colors[v] = free

    assert all(
        colors[u] != colors[w]
        for u in range(n_flights)
        if colors[u] >= 0
        for w in adj[u]
        if w > u
    )
    if cell_peak > cell_cap or any(v is False for v in comp_verdicts):
        claim_graph_colorable: bool | None = False
    elif shared_with_fixed or any(v is None for v in comp_verdicts):
        claim_graph_colorable = None
    else:
        claim_graph_colorable = True
    overall_colorable: bool | None = False if cyl_overflight_pairs else claim_graph_colorable
    level_counts = Counter(c for c in colors if c >= 0)
    static_assigned = sum(level_counts.values())
    return {
        "cell_capacity": cell_cap,
        "ground_pad_capacity": ground_cap,
        "collision_audit_mode": audit_mode,
        "cell_row_peak_occupancy": int(cell_peak),
        "cell_row_occupancy_histogram": {
            int(occ): int(cnt) for occ, cnt in sorted(cell_hist.items())
        },
        "ground_pad_peak_occupancy": int(ground_peak),
        "static_level_coloring": {
            "applicable": True,
            "k_levels": int(k),
            "served_flights": int(n_flights),
            "conflict_edges": int(conflict_edges),
            "conflict_flights": int(conflict_flights),
            "max_clique_lower_bound": int(max_clique_lb),
            "colorable": overall_colorable,
            "cell_claim_graph_colorable": claim_graph_colorable,
            "customer_cylinder_overflight_pairs": int(len(cyl_overflight_pairs)),
            "static_level_flights": int(static_assigned),
            "dynamic_level_change_flights": int(n_flights - static_assigned),
            "level_assignment_counts": {
                int(lv): int(cnt) for lv, cnt in sorted(level_counts.items())
            },
        },
        "lift_3d": None,
    }


def _backend_name(master: RestrictedMaster) -> str:
    explicit = getattr(master, "backend_name", None)
    if explicit is not None:
        return str(explicit)
    backend = getattr(master, "backend", None)
    if backend is None:
        backend = getattr(master, "_backend", None)
    if backend is None:
        return "unknown"
    return type(backend).__name__.removesuffix("Backend").lower()


def _dual_regime_stats(backend_name: str) -> dict[str, int | None]:
    """WHICH DUAL VECTOR PRICED THIS RUN, keyed off the backend that ACTUALLY ran.

    Recorded because these are answer-affecting: the same pool priced under simplex and
    under barrier reaches materially different objectives, so an archived run without them
    cannot be compared to anything.  ``lp_method`` ``-1`` is Gurobi's automatic choice;
    ``2 / 0`` is barrier without crossover, the default.

    Keyed on the RESOLVED backend rather than on ``params.solver``, and the difference is
    the whole point: ``solver="auto"`` falls back to HiGHS whenever gurobipy is missing, so
    a `params`-keyed test reports ``lp_method=2`` for a run HiGHS actually priced -- exactly
    the mislabelling these fields exist to prevent.  ``None`` means "no Gurobi LP ran", which
    covers HiGHS, the auto fall-back, and the exits that never build a master at all.

    Returned as a dict spliced into each stats block with ``**``, because
    `test_every_exit_reports_the_same_stats_keys` pins the key SET across all three exits
    and hand-copying these keys into three dicts is what produced a duplicated pair before.
    """

    if backend_name != "gurobi":
        return {"lp_method": None, "lp_crossover": None, "gurobi_threads": None}
    method, crossover = _gurobi_lp_method()
    return {
        "lp_method": method,
        "lp_crossover": crossover,
        "gurobi_threads": _gurobi_threads(),
    }


def _real_dual_lp(master: RestrictedMaster, deadline: float) -> tuple[BackendLpResult | None, str]:
    """Solve the master LP over the current pool and return it with its own duals.

    The same LP the generation loop solves -- violated capacity rows are materialized and the
    LP re-solved until none remain -- but no dual-selection rule is applied afterwards.

    Parameters
    ------------
    - master (RestrictedMaster): the live master; its ``last_*`` LP state is overwritten.
    - deadline (float): ``time.monotonic()`` wall limit for the whole step.

    Return
    --------
    - output (tuple[BackendLpResult | None, str]): the LP and ``"solved"``, or ``None`` and
      ``"time_limit"`` when the deadline passed first, or ``"failed"`` when the backend
      raised (a non-optimal status, or a Gurobi error such as out of memory).
    """
    while True:
        remaining_s = deadline - time.monotonic()
        if remaining_s <= 0.0:
            return None, "time_limit"
        master.backend.time_limit_s = max(1e-6, remaining_s)
        try:
            objective, row_duals, x = master.solve_lp()
            clean = not master.add_violated_rows(x, _FEASIBILITY_TOL)
        except BackendTimeout:
            return None, "time_limit"
        except Exception:
            # A diagnostic run after the answer is final: losing it must not lose the solve.
            # `gurobipy.GurobiError` is not a RuntimeError, hence the broad catch.
            log.warning("final-pool LP for real duals failed", exc_info=True)
            return None, "failed"
        if clean:
            return BackendLpResult(objective, master.flight_duals, row_duals, x), "solved"


def _pre_master_timeout_result(
    flight_ids: Sequence[int],
    started: float,
    params: ColGenParams,
    *,
    stage: str = "startup",
    graphs: Mapping[int, FlightGraph] | None = None,
    catalog: StaticTerminalCatalog | None = None,
    graph_build_elapsed_s: float = 0.0,
    seed_elapsed_s: float = 0.0,
    seed_pool_setup_s: float = 0.0,
    seeds_completed: int = 0,
    seed_flights_processed: int = 0,
    master: RestrictedMaster | None = None,
    time_to_master_s: float = 0.0,
    seedless_flight_ids: Sequence[int] = (),
    graph_infeasible_flight_ids: Sequence[int] = (),
    fixed_loads: Mapping[RowKey, int] | None = None,
    n_levels: int = 1,
) -> ColGenResult:
    """Return an explicit compute-cap verdict before a usable master exists.

    Parameters
    ------------
    - flight_ids (Sequence[int]): every flight in the batch; all are denied as
      search-exhausted and priced at ``params.M`` each.
    - started (float): the ``time.monotonic`` timestamp the solve began, for the elapsed and
      overrun stats.
    - params (ColGenParams): solver config; supplies ``M``, ``time_limit_s``, ``gap_metric``,
      ``objective``, ``ip_time_limit_s``, and ``warm_start_planner``.
    - stage (str): the pre-master stage that ran out of time, recorded as
      ``preprocessing_stage``.
    - graphs (Mapping[int, FlightGraph] | None): graphs built so far, read for arc-cache and
      corridor-materialization counts.
    - catalog (StaticTerminalCatalog | None): supplies the static-terminal and wall-index
      counts; ``None`` reports zeros.
    - graph_build_elapsed_s (float): seconds spent building graphs, echoed into stats.
    - seed_elapsed_s (float): seconds spent seeding, including worker startup when enabled.
    - seed_pool_setup_s (float): the part of seeding spent starting CPU workers.
    - seeds_completed (int): number of seed columns completed before the cutoff.
    - seed_flights_processed (int): number of flights the seeding loop reached.
    - master (RestrictedMaster | None): partial master, read for its backend name and column
      count; ``None`` reports backend ``"none"``.
    - time_to_master_s (float): seconds until the master was (nearly) ready, echoed into stats.
    - seedless_flight_ids (Sequence[int]): flights with no seed column, recorded sorted.

    Return
    --------
    - output (ColGenResult): a result with empty ``columns`` and a stats dict flagging a
      ``time_limit`` termination with every flight search-exhausted.
    """

    elapsed_s = time.monotonic() - started
    denied = tuple(flight_ids)
    graph_infeasible = frozenset(graph_infeasible_flight_ids)
    heuristic_cost = len(denied) * params.M
    graph_values = tuple((graphs or {}).values())
    arc_stats: Counter[str] = Counter()
    for graph in graph_values:
        arc_stats.update(graph.arc_cache_stats)
    wall_stats = {} if catalog is None else catalog.wall_index.stats
    backend_name = "none" if master is None else _backend_name(master)
    return ColGenResult(
        columns={},
        stats={
            **_pricing_selection_stats(params),
            "backend": backend_name,
            "iterations": 0,
            "termination_reason": "time_limit",
            "lp_objectives": (),
            "lower_bounds": (),
            "upper_bounds": (),
            "cost_upper_bounds": (),
            "cost_lower_bounds": (),
            "lp_gaps": (),
            "heuristic_objectives": (),
            "heuristic_costs": (),
            "iteration_ip_calls": 0,
            "iteration_ip_wall_s": 0.0,
            "iteration_ip_records": (),
            "final_lp_objective": -math.inf,
            "upper_bound": math.inf,
            "cost_upper_bound": math.inf,
            "cost_lower_bound": -math.inf,
            "lp_gap": math.inf,
            "heuristic_objective": 0.0,
            "heuristic_cost": heuristic_cost,
            # The full path's gap and timing keys, at the values a pre-master timeout
            # actually implies.  `batch.run_batch` reads five of these by name; a missing
            # one logged as "unknown" on exactly the run whose cost you most want to see.
            "gap_metric": params.gap_metric,
            "lp_gap_revenue": math.inf,
            "lp_gap_cost": math.inf,
            "heuristic_gap_revenue": math.inf,
            "heuristic_gap_cost": math.inf,
            **_integer_gap_stats(math.inf, 0.0, heuristic_cost, params),
            "pricing_wall_s": 0.0,
            "pricing_task_total_s": 0.0,
            "pricing_pool_setup_s": 0.0,
            "n_pricing_workers": 0,
            "pricing_worker_hosts": {},
            "kernel_priced": 0,
            "kernel_fell_back": 0,
            "pricing_worker_lost": 0,
            "kernel_label_restarts": 0,
            "kernel_budget_declined": 0,
            "kernel_declined_by_reason": {},
            "seeded_columns": 0,
            "ladder_columns": 0,
            **_dual_regime_stats(backend_name),
            "ip_elapsed_s": 0.0,
            "ip_time_limit_s": params.ip_time_limit_s,
            "ip_reserve_s": params.effective_ip_reserve_s,
            "ip_eager_rows": 0,
            "ip_separation_rounds": 0,
            "ip_setup_s": 0.0,
            "ip_trajectory": (),
            "ip_objective": None,
            "ip_upper_bound": None,
            "ip_cost_lower_bound": None,
            "ip_cost_upper_bound": None,
            "restricted_ip_gap": None,
            "ip_status": "time_limit_skipped",
            "ip_optimal": None,
            "ip_skipped": True,
            "objective": 0.0,
            "objective_name": params.objective,
            "master_objective": 0.0,
            "selected_flights": 0,
            "denied_flight_ids": denied,
            "budget_denied_flight_ids": tuple(f for f in denied if f in graph_infeasible),
            "search_exhausted_flight_ids": tuple(f for f in denied if f not in graph_infeasible),
            "repair_added": 0,
            "seedless_flight_ids": tuple(sorted(set(seedless_flight_ids) | graph_infeasible)),
            "warm_start_planner": params.warm_start_planner,
            "initial_heuristic_strategy": "time_limit",
            "initial_heuristic_flights": 0,
            "initial_heuristic_delay_s": 0.0,
            "initial_greedy_completed": False,
            "initial_greedy_flights": 0,
            "initial_greedy_elapsed_s": 0.0,
            "initial_seed_columns": seeds_completed,
            "graphs_built": len(graph_values),
            "seeds_completed": seeds_completed,
            "seed_flights_processed": seed_flights_processed,
            "preprocessing_stage": stage,
            "graph_build_elapsed_s": graph_build_elapsed_s,
            "seed_elapsed_s": seed_elapsed_s,
            "seed_pool_setup_s": seed_pool_setup_s,
            "time_to_master_s": time_to_master_s,
            "static_terminal_count": 0 if catalog is None else len(catalog.entries),
            "static_excluded_cells": 0 if catalog is None else catalog.excluded_cell_count,
            "corridor_domains_materialized": sum(
                bool(getattr(graph.corridor_cells, "is_materialized", True))
                for graph in graph_values
            ),
            "arc_expanded_nodes": arc_stats["expanded_nodes"],
            "arc_checks": arc_stats["arc_checks"],
            "arc_cache_hits": arc_stats["cache_hits"],
            "arc_allowed": arc_stats["allowed_arcs"],
            "arc_blocked": arc_stats["blocked_arcs"],
            "wall_index_queries": int(wall_stats.get("queries", 0)),
            "wall_index_candidates": int(wall_stats.get("candidates", 0)),
            "pricing_flights_completed": 0,
            "pricing_certified_columns": 0,
            "pricing_revalidated_columns": 0,
            "pricing_sweeps_completed": 0,
            "cheap_pricing_sweeps": 0,
            "exact_pricing_sweeps": 0,
            "cheap_pricing_wall_s": 0.0,
            "exact_pricing_wall_s": 0.0,
            "pricing_timeout_flight_id": None,
            "n_columns": 0 if master is None else len(master.columns),
            "n_materialized_rows": 0,
            "lazy_rows_added": 0,
            "lazy_row_rounds": 0,
            "dual_selection_fallbacks": 0,
            "real_dual_lp_status": "not_run",
            "real_dual_lp_s": 0.0,
            "real_dual_lp_objective": None,
            **_sector_capacity_diagnostics({}, fixed_loads or {}, params, n_levels=n_levels),
            "time_limit_overrun_s": max(0.0, elapsed_s - params.time_limit_s),
            "elapsed_s": elapsed_s,
        },
    )


class _ParentHeap:
    """The solver process's cyclic-garbage-collection policy for one ``solve``.

    Setup builds a large, long-lived, acyclic heap (graphs, rows, the master and its
    columns). On a 1,537-flight solve every parent collection of 50 ms or more reclaimed
    nothing, yet the full passes over that heap cost ~25 s, most of it while setup was
    still growing it. So collection is off during setup, and at ``freeze`` everything alive
    moves to the permanent generation and collection resumes for what the loop allocates.
    The loop freezes at every iteration, so a full collection scans one iteration's
    survivors rather than every column added since setup. Every exit unfreezes and restores
    the caller's enabled setting.

    Entering collects once first. Otherwise the first ``freeze`` would also pin garbage
    left by earlier work for this whole solve: back-to-back GPU-priced solves leave
    reference cycles holding whole flight graphs, and each solve kept every earlier one's.

    ``gc.unfreeze`` releases everything frozen, not only what this froze. Do not skip the
    policy when objects are already frozen on entry: CPython 3.12 starts with 375 immortal
    tuples frozen, so such a guard never engages there. Releasing them is harmless.

    Attributes
    ------------
    - collecting (bool): whether automatic collection was enabled on entry.
    """

    def __enter__(self) -> "_ParentHeap":
        """Record the caller's setting, stop automatic collection, and clear existing garbage."""
        self.collecting = gc.isenabled()
        gc.disable()
        gc.collect()
        return self

    def freeze(self) -> None:
        """Exempt every live object from later collections, then resume the caller's setting."""
        gc.freeze()
        if self.collecting:
            gc.enable()

    def __exit__(self, *exc_info: object) -> None:
        """Release the frozen heap and restore the caller's setting, on every exit path."""
        gc.unfreeze()
        (gc.enable if self.collecting else gc.disable)()


class ColGenSolver:
    """Whole-schedule column generation solver orchestrating restricted master LP and pricing DAGs."""

    def solve(
        self,
        requests: Sequence[FlightRequest],
        cfg: SimConfig,
        static_terms,
        params: ColGenParams,
        *,
        fixed_claims: Sequence[frozenset[RowKey]] = (),
        on_iteration=None,
        seed_columns: Mapping[int, Sequence[Column]] | None = None,
    ) -> ColGenResult:
        """Solve whole-schedule flight scheduling and deconfliction via column generation.

        The loop shape (warm pool → master LP → price against duals → add columns → repeat,
        then a final restricted-master IP) is in context/figures/cg_loop.png.

        Pricing is a sweep over the flights: each subproblem is independent given the
        iteration's duals, so the loop order affects only which columns a timed-out sweep
        managed to reach, never their value.  A sweep that FINISHES is therefore
        answer-identical whether run in-process or across worker processes; a sweep that
        hits ``pricing_deadline`` is not, because the deadline is a wall clock and a pool
        gets further through ``pricing_order`` before it, keeping a longer accepted prefix
        (more pricing inside the same budget, not the same answer -- see
        :mod:`.pricing_pool`).  Parallelism is configured only through
        ``params.n_pricing_workers``; there is no separate ``parallel=`` argument.
        ``worker_seed_routes`` optionally starts CPU workers during nominal seeding. It
        preserves completed seeds and ladders, but wall deadlines can retain a different
        prefix. Parent geometry and greedy work remain; startup is included in seed time.

        Parameters
        ------------
        - requests (Sequence[FlightRequest]): the flights to schedule together; flight ids
          must be unique.
        - cfg (SimConfig): geometry, timestep, and cost configuration for the whole solve.
        - static_terms: static terminal/wall catalogue (often a generator owned by the
          simulation); snapshotted once so every flight graph sees the same walls.
        - params (ColGenParams): network and solver controls (backend, gaps, time limits,
          worker count, ladder/bootstrap depth).
        - fixed_claims (Sequence[frozenset[RowKey]]): capacity claims already committed by
          flights outside this batch (the rolling-horizon seam); their load is reserved
          before this batch is placed.
        - on_iteration: optional callback invoked once per iteration with a dict of that
          iteration's master state (LP objective, global upper bound, gaps, column and
          dual diagnostics), including an interrupted pricing sweep marked by
          ``pricing_search_complete=False``. Without it the bound and gap surface only in
          the final stats, so a killed or watched run discards them.
        - seed_columns (Mapping[int, Sequence[Column]] | None): optional warm-start columns
          per flight.  ORDER is load-bearing: element 0 is that flight's entry in the
          candidate incumbent, elements 1.. are pool contents only.  Every column is
          re-canonicalised through the same claim gate, so a warm start cannot introduce a
          trajectory pricing could not have produced.

        Return
        --------
        - output (ColGenResult): the selected column per placed flight plus a stats dict
          (termination reason, bounds, gaps, IP diagnostics, and the denial partition).

        ``lp_columns`` and read-only ``lp_x`` are aligned snapshots; new columns
        added after that LP have zero values, with ``lp_column_count`` identifying the
        original LP prefix. ``master`` remains live and may grow after the callback.
        """
        # The clock starts before the entry collection so the time limit covers it too.
        started = time.monotonic()
        with _ParentHeap() as heap, ExitStack() as resources:
            return self._solve(
                requests, cfg, static_terms, params, fixed_claims=fixed_claims,
                on_iteration=on_iteration, seed_columns=seed_columns, heap=heap, resources=resources,
                started=started,
            )

    def _solve(
        self,
        requests: Sequence[FlightRequest],
        cfg: SimConfig,
        static_terms,
        params: ColGenParams,
        *,
        fixed_claims: Sequence[frozenset[RowKey]],
        on_iteration,
        seed_columns: Mapping[int, Sequence[Column]] | None,
        heap: _ParentHeap,
        resources: ExitStack,
        started: float,
    ) -> ColGenResult:
        """Body of :meth:`solve`, which documents every other parameter.

        Parameters
        ------------
        - heap (_ParentHeap): the entered GC policy; frozen at the start of every iteration.
        - resources (ExitStack): closes an early-started pool on every return or exception.
        - started (float): ``time.monotonic()`` at entry to :meth:`solve`; every budget counts
          from here.

        Return
        --------
        - output (ColGenResult): as :meth:`solve`.
        """
        pricing_wall_s = 0.0
        pricing_task_total_s = 0.0
        pricing_pool_setup_s = 0.0
        # Every compiled-pricing counter each sweep reported, summed: `priced`, `fell_back`,
        # the label-pool `label_restarts` / `budget_declined` pair, and one
        # `declined_<reason>` key per `pricing.Declined` cause that fired.
        kernel_counters: Counter[str] = Counter()
        deadline = started + params.time_limit_s
        # Hold back the configured final-IP stage budget. An incomplete
        # pricing sweep cannot certify a global bound, but every completed
        # column is still valid and can improve that final incumbent.
        ip_reserve_s = params.effective_ip_reserve_s
        pricing_deadline = deadline - ip_reserve_s
        ordered_requests = tuple(sorted(requests, key=lambda request: request.flight_id))
        flight_ids = tuple(request.flight_id for request in ordered_requests)
        if len(set(flight_ids)) != len(flight_ids):
            raise ValueError("colgen requests must have unique flight_id values")
        from .lift_3d import (
            is_unified_3d_lift,
            lift_2d_schedule_to_3d,
            project_fixed_claims_to_2d,
        )

        cfg_full = cfg
        fixed_claims_full = tuple(frozenset(claims) for claims in fixed_claims)
        unified_3d = is_unified_3d_lift(cfg_full, params)
        if unified_3d:
            cfg = replace(cfg_full, flight_levels_m=(cfg_full.flight_levels_m[0],))
            fixed_claims = project_fixed_claims_to_2d(fixed_claims_full, cfg_full.n_levels)
        if params.initial_routes == "astar" and seed_columns:
            raise ValueError("initial_routes='astar' cannot combine with seed_columns")

        committed_loads = _fixed_loads(fixed_claims)
        for row, load in committed_loads.items():
            if row.kind == "cell":
                row_cap = params.ground_pad_capacity if row.level < 0 else params.cell_capacity
                if load > row_cap:
                    raise ValueError(
                        f"fixed claims already exceed capacity at {tuple(row)!r}: "
                        f"load {load} > capacity {row_cap}"
                    )
        if not ordered_requests:
            if any(row.kind == "term" for row in committed_loads):
                empty_ri = RowIndex(
                    cell_capacity=params.cell_capacity,
                    ground_pad_capacity=params.ground_pad_capacity,
                )
                for _center, raw_terminal in terminal_catalog((), static_terms, cfg).entries:
                    terminal = as_terminal(raw_terminal)
                    if terminal is not None:
                        empty_ri.register_terminal(terminal)
                for row, load in committed_loads.items():
                    if load > empty_ri.cap(row):
                        raise ValueError(
                            f"fixed claims already exceed capacity at {tuple(row)!r}: "
                            f"load {load} > capacity {empty_ri.cap(row)}"
                        )
            return ColGenResult(
                columns={},
                stats={
                    **_pricing_selection_stats(params),
                    "backend": "none",
                    "iterations": 0,
                    "termination_reason": "empty",
                    "lp_objectives": (),
                    "lower_bounds": (),
                    "upper_bounds": (),
                    "cost_upper_bounds": (),
                    "cost_lower_bounds": (),
                    "lp_gaps": (),
                    "heuristic_objectives": (),
                    "heuristic_costs": (),
                    "iteration_ip_calls": 0,
                    "iteration_ip_wall_s": 0.0,
                    "iteration_ip_records": (),
                    "final_lp_objective": 0.0,
                    "upper_bound": 0.0,
                    "cost_upper_bound": 0.0,
                    "cost_lower_bound": 0.0,
                    "lp_gap": 0.0,
                    "heuristic_objective": 0.0,
                    "heuristic_cost": 0.0,
                    "gap_metric": params.gap_metric,
                    "lp_gap_revenue": 0.0,
                    "lp_gap_cost": 0.0,
                    "heuristic_gap_revenue": 0.0,
                    "heuristic_gap_cost": 0.0,
                    **_integer_gap_stats(0.0, 0.0, 0.0, params),
                    "pricing_wall_s": 0.0,
                    "pricing_task_total_s": 0.0,
                    "pricing_pool_setup_s": 0.0,
                    "n_pricing_workers": 0,
                    "pricing_worker_hosts": {},
                    "kernel_priced": 0,
                    "kernel_fell_back": 0,
                    "pricing_worker_lost": 0,
                    "kernel_label_restarts": 0,
                    "kernel_budget_declined": 0,
                    "kernel_declined_by_reason": {},
                    "seeded_columns": 0,
                    "ladder_columns": 0,
                    # "none": this exit precedes any master, so no LP ran to have duals.
                    **_dual_regime_stats("none"),
                    "ip_elapsed_s": 0.0,
                    "ip_time_limit_s": params.ip_time_limit_s,
                    "ip_reserve_s": params.effective_ip_reserve_s,
                    "ip_eager_rows": 0,
                    "ip_separation_rounds": 0,
                    "ip_setup_s": 0.0,
                    "ip_trajectory": (),
                    "ip_objective": None,
                    "ip_upper_bound": None,
                    "ip_cost_lower_bound": None,
                    "ip_cost_upper_bound": None,
                    "restricted_ip_gap": None,
                    "ip_status": "skipped",
                    "ip_optimal": None,
                    "ip_skipped": True,
                    "objective": 0.0,
                    "objective_name": params.objective,
                    "master_objective": 0.0,
                    "selected_flights": 0,
                    "denied_flight_ids": (),
                    "repair_added": 0,
                    "seedless_flight_ids": (),
                    "budget_denied_flight_ids": (),
                    "search_exhausted_flight_ids": (),
                    "warm_start_planner": params.warm_start_planner,
                    "initial_heuristic_strategy": "empty",
                    "initial_heuristic_flights": 0,
                    "initial_heuristic_delay_s": 0.0,
                    "initial_greedy_completed": True,
                    "initial_greedy_flights": 0,
                    "initial_greedy_elapsed_s": 0.0,
                    "initial_seed_columns": 0,
                    "graphs_built": 0,
                    "seeds_completed": 0,
                    "seed_flights_processed": 0,
                    "preprocessing_stage": "empty",
                    "graph_build_elapsed_s": 0.0,
                    "seed_elapsed_s": 0.0,
                    "time_to_master_s": 0.0,
                    "static_terminal_count": 0,
                    "static_excluded_cells": 0,
                    "corridor_domains_materialized": 0,
                    "arc_expanded_nodes": 0,
                    "arc_checks": 0,
                    "arc_cache_hits": 0,
                    "arc_allowed": 0,
                    "arc_blocked": 0,
                    "wall_index_queries": 0,
                    "wall_index_candidates": 0,
                    "pricing_flights_completed": 0,
                    "pricing_certified_columns": 0,
                    "pricing_revalidated_columns": 0,
                    "pricing_sweeps_completed": 0,
                    "cheap_pricing_sweeps": 0,
                    "exact_pricing_sweeps": 0,
                    "cheap_pricing_wall_s": 0.0,
                    "exact_pricing_wall_s": 0.0,
                    "pricing_timeout_flight_id": None,
                    "n_columns": 0,
                    "n_materialized_rows": 0,
                    "lazy_rows_added": 0,
                    "lazy_row_rounds": 0,
                    "dual_selection_fallbacks": 0,
                    "real_dual_lp_status": "not_run",
                    "real_dual_lp_s": 0.0,
                    "real_dual_lp_objective": None,
                    **_sector_capacity_diagnostics({}, committed_loads, params, n_levels=cfg.n_levels),
                    "time_limit_overrun_s": 0.0,
                    "elapsed_s": time.monotonic() - started,
                },
            )

        # ``static_terms`` is commonly a generator owned by the simulation.  Every
        # graph must see the identical wall catalogue, so snapshot it once.
        if not params.seed_nominal_routes and not any((seed_columns or {}).values()):
            raise ValueError("seed_nominal_routes=False requires non-empty seed_columns")
        if params.pricing_device == "gpu" and cfg.n_levels != 1:
            raise NotImplementedError(
                "GPU colgen pricing currently supports a single flight level; "
                "use pricing_device='cpu'"
            )
        if params.pricing_device == "gpu" and any(
            request.return_to_origin for request in ordered_requests
        ):
            raise NotImplementedError(
                "GPU colgen pricing does not yet support round-trip itineraries; use pricing_device='cpu'"
            )
        use_ground_pad_rows = bool(
            params.cell_capacity > 1
            or params.ground_pad_capacity > 1
            or any(row.kind == "cell" and row.level == -1 for row in committed_loads)
            or any(
                request.return_to_origin
                or request.parked_since_s is not None
                or request.pad_hold_after_s > 0.0
                for request in ordered_requests
            )
        )
        if not cfg.terminal_airspace_always_active and any(
            as_terminal(request.origin_terminal) is not None
            or as_terminal(request.dest_terminal) is not None
            for request in ordered_requests
        ):
            raise NotImplementedError(
                "colgen v1 requires terminal_airspace_always_active=True for terminal endpoints"
            )
        graph_build_started = time.monotonic()
        static_catalog = terminal_catalog(ordered_requests, static_terms, cfg)
        static_term_snapshot = static_catalog.entries
        row_index = RowIndex(
            cell_capacity=params.cell_capacity,
            ground_pad_capacity=params.ground_pad_capacity,
        )
        # Register static and request-endpoint terminals before graph building so
        # early-exit timeouts never return with overcapacity fixed claims.
        for _center, raw_terminal in static_term_snapshot:
            terminal = as_terminal(raw_terminal)
            if terminal is not None:
                row_index.register_terminal(terminal)
        for row, load in committed_loads.items():
            if load > row_index.cap(row):
                raise ValueError(
                    f"fixed claims already exceed capacity at {tuple(row)!r}: "
                    f"load {load} > capacity {row_index.cap(row)}"
                )
        graphs: dict[int, FlightGraph] = {}
        graph_infeasible: set[int] = set()
        for request in ordered_requests:
            if time.monotonic() >= pricing_deadline:
                return _pre_master_timeout_result(
                    flight_ids,
                    started,
                    params,
                    stage="graph_build",
                    graphs=graphs,
                    catalog=static_catalog,
                    graph_build_elapsed_s=time.monotonic() - graph_build_started,
                    graph_infeasible_flight_ids=tuple(graph_infeasible),
                    fixed_loads=committed_loads,
                    n_levels=cfg.n_levels,
                )
            try:
                graphs[request.flight_id] = build_flight_graph(
                    request,
                    cfg,
                    static_catalog,
                    params,
                    _ground_pad_rows=use_ground_pad_rows,
                )
            except FlightGraphInfeasible as exc:
                graph_infeasible.add(request.flight_id)
                log.info("colgen flight %s has no usable graph: %s", request.flight_id, exc)
        graph_build_elapsed_s = time.monotonic() - graph_build_started
        if time.monotonic() >= pricing_deadline:
            return _pre_master_timeout_result(
                flight_ids,
                started,
                params,
                stage="graph_build",
                graphs=graphs,
                catalog=static_catalog,
                graph_build_elapsed_s=graph_build_elapsed_s,
                graph_infeasible_flight_ids=tuple(graph_infeasible),
                fixed_loads=committed_loads,
                n_levels=cfg.n_levels,
            )

        # One objective for the whole solve, threaded into seeding, the greedy
        # heuristic and pricing.  See colgen.objective.
        model = cost_model(cfg, params)

        for graph in graphs.values():
            for terminal_id, capacity in graph.terminal_capacities.items():
                row_index.register_terminal(terminal_id, capacity)
        for row, load in committed_loads.items():
            if load > row_index.cap(row):
                raise ValueError(
                    f"fixed claims already exceed capacity at {tuple(row)!r}: "
                    f"load {load} > capacity {row_index.cap(row)}"
                )
        forbidden_rows = frozenset(
            row for row, load in committed_loads.items() if load >= row_index.cap(row)
        )

        master = RestrictedMaster(
            flight_ids,
            row_index,
            params,
            seed=cfg.seed,
            fixed_loads=committed_loads,
        )
        dual_rule = _dual_rule(params)
        _check_dual_rule_backend(dual_rule, _backend_name(master))
        time_to_master_s = time.monotonic() - started
        seedless_flights: set[int] = set(graph_infeasible)
        seeds: dict[int, Column] = {}
        ladder_columns = 0
        astar_bases: dict[int, Column] = {}
        astar_stats: dict[str, Any] = {}
        astar_fallbacks = 0
        seed_started = time.monotonic()
        if params.initial_routes == "astar":
            from .warm_start import astar_initial_routes

            try:
                astar_bases, astar_stats = astar_initial_routes(
                    ordered_requests, cfg, static_term_snapshot, graphs, model, pricing_deadline,
                    stats=astar_stats,
                )
            except PricingTimeout:
                result = _pre_master_timeout_result(
                    flight_ids, started, params, stage="astar_initialization", graphs=graphs,
                    catalog=static_catalog, graph_build_elapsed_s=graph_build_elapsed_s,
                    seed_elapsed_s=time.monotonic() - seed_started, master=master,
                    time_to_master_s=time_to_master_s,
                    graph_infeasible_flight_ids=tuple(graph_infeasible),
                    fixed_loads=committed_loads,
                    n_levels=cfg.n_levels,
                )
                result.stats.update(astar_stats)
                return result
        # Keep one pool across initialization and pricing. Register cleanup before startup:
        # seeding, canonical insertion and warm-start validation can all exit early.
        pricing_requests = tuple(r for r in ordered_requests if r.flight_id in graphs)
        sweep_pool = (
            None
            if params.pricing_device == "gpu" or params.n_pricing_workers == 0 or not graphs
            else PricingPool(
                pricing_requests,
                cfg,
                params,
                static_catalog,
                forbidden_rows=forbidden_rows,
                ground_pad_rows=use_ground_pad_rows,
            )
        )
        if sweep_pool is not None:
            resources.callback(sweep_pool.close)
        worker_seeds = (
            sweep_pool.seed_routes(tuple(graphs), pricing_deadline)
            if params.worker_seed_routes and params.seed_nominal_routes and sweep_pool is not None
            and params.initial_routes == "nominal"
            else None
        )
        if worker_seeds is not None and worker_seeds.kernel_counters.get("pool_worker_lost"):
            raise RuntimeError("pricing worker lost during initial-route generation")
        seed_results = ({} if worker_seeds is None
                        else dict(zip(worker_seeds.flight_ids, worker_seeds.columns)))
        worker_extra_seeds: dict[int, list[Column]] = collections.defaultdict(list)
        if worker_seeds is not None and cfg.n_levels > 1:
            for extra_col in worker_seeds.extra_columns:
                if extra_col.flight_id in seed_results:
                    worker_extra_seeds[extra_col.flight_id].append(extra_col)
        level_seeds: dict[int, tuple[Column, ...]] = {}
        for flight_id in (graphs if params.seed_nominal_routes else ()):
            raw_extra_seeds: Sequence[Column] = ()
            try:
                if params.initial_routes == "astar" and time.monotonic() >= pricing_deadline:
                    raise PricingTimeout
                seed = None
                used_astar = False
                if flight_id in astar_bases:
                    candidate = _canonical_column(
                        astar_bases[flight_id], graphs[flight_id], cfg, model=model
                    )
                    if not forbidden_rows or candidate.claims.isdisjoint(forbidden_rows):
                        seed = candidate
                        used_astar = True
                if not used_astar:
                    if worker_seeds is not None:
                        # Parent insertion has its own cost; a finished worker batch must not
                        # bypass the solve's cutoff while canonicalizing a long seed prefix.
                        if (flight_id == worker_seeds.timeout_flight_id
                                or time.monotonic() >= pricing_deadline):
                            raise PricingTimeout
                        seed = seed_results[flight_id]
                    else:
                        seed_builder = _shortest_seed if params.pricing_device == "gpu" else seed_column
                        seed = seed_builder(
                            graphs[flight_id], cfg, forbidden_rows=forbidden_rows,
                            deadline=pricing_deadline, model=model
                        )
                        if seed is not None and params.initial_routes == "astar":
                            astar_fallbacks += 1
                    if seed is not None and cfg.n_levels > 1 and params.pricing_device != "gpu":
                        if worker_seeds is not None:
                            raw_extra_seeds = worker_extra_seeds.get(flight_id, ())
                        else:
                            try:
                                raw_extra_seeds = _seed_columns_per_level(
                                    graphs[flight_id], cfg, forbidden_rows=forbidden_rows,
                                    deadline=pricing_deadline, model=model,
                                )
                            except ValueError:
                                raw_extra_seeds = ()
                if seed is None:
                    seedless_flights.add(flight_id)
                    continue
            except PricingTimeout:
                result = _pre_master_timeout_result(
                    flight_ids,
                    started,
                    params,
                    stage="seeding",
                    graphs=graphs,
                    catalog=static_catalog,
                    graph_build_elapsed_s=graph_build_elapsed_s,
                    seed_elapsed_s=time.monotonic() - seed_started,
                    seed_pool_setup_s=0.0 if worker_seeds is None else worker_seeds.pool_setup_s,
                    seeds_completed=len(seeds),
                    seed_flights_processed=len(seeds) + len(seedless_flights),
                    master=master,
                    time_to_master_s=time_to_master_s,
                    seedless_flight_ids=tuple(seedless_flights),
                    graph_infeasible_flight_ids=tuple(graph_infeasible),
                    fixed_loads=committed_loads,
                    n_levels=cfg.n_levels,
                )
                result.stats.update(astar_stats)
                result.stats["astar_nominal_fallback_routes"] = astar_fallbacks
                return result
            except ValueError:
                # A disconnected/static-blocked graph is a legitimate
                # optimizer-verdict denial, not a batch-wide solver failure.
                # Its <=1 flight row can remain empty while other flights run.
                seedless_flights.add(flight_id)
                continue
            seed = _canonical_column(seed, graphs[flight_id], cfg)
            if forbidden_rows and not seed.claims.isdisjoint(forbidden_rows):
                seedless_flights.add(flight_id)
                continue
            seeds[flight_id] = seed
            master.add_column(seed)
            ladder_columns += _add_departure_ladder(
                master, seed, graphs[flight_id], cfg, model,
                params.seed_ladder_steps, params.seed_ladder_stride,
                forbidden_rows=forbidden_rows,
            )
            if raw_extra_seeds:
                flight_level_cols: list[Column] = [seed]
                for extra in raw_extra_seeds:
                    try:
                        canonical_extra = _canonical_column(extra, graphs[flight_id], cfg)
                    except ValueError:
                        continue
                    if canonical_extra == seed:
                        continue
                    if forbidden_rows and not canonical_extra.claims.isdisjoint(forbidden_rows):
                        continue
                    master.add_column(canonical_extra)
                    flight_level_cols.append(canonical_extra)
                if len(flight_level_cols) > 1:
                    level_seeds[flight_id] = tuple(flight_level_cols)
        seed_elapsed_s = time.monotonic() - seed_started

        shifted_seed_heuristic = _initial_feasible_selection(
            seeds,
            graphs,
            committed_loads,
            row_index,
            cfg,
            deadline=pricing_deadline,
            model=model,
            level_seeds=level_seeds or None,
        ) if params.seed_nominal_routes else {}
        # Keep initialization deliberately small: one certified shortest seed
        # per flight plus at most one time-shifted seed selected by the cheap
        # claim-feasible pass above.  Route alternatives belong to reduced-cost
        # pricing after the first LP, not to an eager all-flight prepass.
        greedy_heuristic: dict[int, Column] = {}
        greedy_completed = False
        greedy_elapsed_s = 0.0
        initial_heuristic = dict(shifted_seed_heuristic)
        initial_heuristic_strategy = (
            "astar_routes" if params.initial_routes == "astar" else
            "shifted_seeds" if params.seed_nominal_routes else "provided_only"
        )
        best_heuristic = dict(initial_heuristic)
        for column in initial_heuristic.values():
            master.add_column(column)
        # Optional warm start.  The policy above is a deliberate bet -- that route
        # alternatives are cheaper to discover by reduced-cost pricing than to enumerate
        # up front -- and `seed_columns` is how that bet gets tested rather than assumed.
        # Every column still goes through the same canonical claim gate, so it cannot
        # introduce a trajectory pricing could not have produced.
        #
        # The ORDER of each flight's sequence is load-bearing: element 0 is the flight's
        # entry in the candidate INCUMBENT assembled below, and elements 1.. are pool
        # contents alone.  `warm_start.build` relies on that -- it returns the repaired,
        # mutually row-feasible column first and its departure-shifted alternatives after --
        # so a caller that re-orders a sequence silently changes which schedule is offered
        # as the incumbent, not just which columns exist.  A caller with no incumbent to
        # propose can pass any order it likes; the feasibility and improvement guards below
        # reject a candidate that is not jointly claim-feasible or not better than the
        # heuristic.
        seeded_columns = 0
        seeded_first: dict[int, Column] = {}
        for flight_id, extras in (seed_columns or {}).items():
            if flight_id not in flight_ids:
                raise KeyError(f"seed_columns names flight {flight_id}, which is not in this batch")
            if flight_id in graph_infeasible:
                continue
            for position, column in enumerate(extras):
                canonical = _canonical_column(column, graphs[flight_id], cfg, model=model)
                if forbidden_rows and not canonical.claims.isdisjoint(forbidden_rows):
                    continue
                master.add_column(canonical)
                seeded_columns += 1
                if position == 0:
                    seeded_first[flight_id] = canonical
                    half_width = params.provided_seed_ladder_steps
                    if half_width:
                        graph = graphs[flight_id]
                        _add_departure_ladder(
                            master, canonical, graph, cfg, model, half_width,
                            forbidden_rows=forbidden_rows,
                        )
                        # Earlier variants cannot predate the requested lattice
                        # departure. Pure clock shifts preserve certified geometry.
                        before = min(half_width, canonical.departure_step - graph.base_step)
                        intent = column_to_intent(canonical, graph.request, cfg)
                        air_hold_s = intent.air_hold_s
                        air_detour_s = intent.air_detour_m / cfg.nominal_speed_mps
                        for steps in range(1, before + 1):
                            if canonical.is_round_trip:
                                try:
                                    retimed = _retime_column(
                                        canonical,
                                        canonical.departure_step - steps,
                                        graph,
                                        cfg,
                                        model,
                                        air_hold_s=air_hold_s,
                                        air_detour_s=air_detour_s,
                                    )
                                except ValueError:
                                    continue
                            else:
                                retimed = _retime_column(
                                    canonical,
                                    canonical.departure_step - steps,
                                    graph,
                                    cfg,
                                    model,
                                    air_hold_s=air_hold_s,
                                    air_detour_s=air_detour_s,
                                )
                            if forbidden_rows and not retimed.claims.isdisjoint(forbidden_rows):
                                continue
                            master.add_column(retimed)
        # The seed columns are also a candidate INCUMBENT, not only pool contents.  Adding
        # them to the pool alone leaves them reachable exclusively through the final IP --
        # and when that IP is truncated the run returns the shifted-seed heuristic instead,
        # so a caller who supplied a whole better schedule gets none of it.  Taking it as
        # the incumbent makes the truncated-IP fallback the BETTER of the two schedules.
        #
        # Guarded, not assumed: the seeds are only an incumbent if they are jointly claim
        # feasible (a caller's schedule need not be, and a warm start must never smuggle in
        # an infeasible selection) and only if they actually beat the heuristic.
        #
        # The flights the seeds do NOT name are re-picked around them rather than left on
        # their shifted-seed columns.  Overlaying the seeds on the heuristic is the obvious
        # reading and it does not work: the few routes the graph cannot express keep
        # heuristic columns that clash with the seeded ones, `is_claim_feasible` fails on
        # the overlay, and the whole warm start is thrown away.  `complete_selection` pins
        # the seeds and fills the rest greedily, so a leftover flight can only cost what
        # its own best compatible column costs.
        if seeded_first:
            seeds_feasible = master.is_claim_feasible(seeded_first)
            candidate = (
                (master.complete_selection(seeded_first) if params.seed_nominal_routes
                 else dict(seeded_first))
                if seeds_feasible else {}
            )
            # WHY a warm start was refused is not recoverable after the fact: a candidate
            # missing k flights loses on `k*M` while a clashing one never gets built at
            # all, and both surface only as `initial_heuristic_strategy == "shifted_seeds"`.
            # The two point at completely different fixes, so the run has to log which one
            # happened.
            log.info(
                "  warm start: %d seeds, pins %s, completed to %d/%d flights, "
                "objective %.1f vs heuristic %.1f",
                len(seeded_first),
                "feasible" if seeds_feasible else "INFEASIBLE",
                len(candidate),
                len(flight_ids),
                _selection_objective(candidate, params.M) if candidate else -math.inf,
                _selection_objective(best_heuristic, params.M),
            )
            if candidate and _selection_objective(candidate, params.M) > _selection_objective(
                best_heuristic, params.M
            ):
                # BOTH, and they have to move together.  `initial_heuristic` is what
                # `initial_heuristic_flights` / `initial_heuristic_delay_s` are computed
                # from, while `initial_heuristic_strategy` is set here -- so updating only
                # the strategy leaves a run reporting "seed_columns" beside the flight count
                # and delay of the shifted-seed selection it just replaced, which is a
                # sentence about two different schedules.
                initial_heuristic = candidate
                best_heuristic = candidate
                initial_heuristic_strategy = "seed_columns"
        if best_heuristic:
            master.set_heuristic(best_heuristic)

        rng = np.random.default_rng(cfg.seed)
        total_benefit = len(flight_ids) * params.M
        lp_objectives: list[float] = []
        upper_bounds: list[float] = []
        cost_upper_bounds: list[float] = []
        cost_lower_bounds: list[float] = []
        lp_gaps: list[float] = []
        # Previous iteration's capacity duals, kept only to measure dual movement.
        # Tailing-off with a frozen bound has two very different causes -- duals
        # converging slowly, or duals oscillating -- and they call for opposite fixes
        # (more iterations vs. stabilization).  ||pi_k - pi_{k-1}|| separates them.
        prev_capacity_duals: dict | None = None
        heuristic_objectives: list[float] = []
        heuristic_costs: list[float] = []
        lazy_rows_added = 0
        lazy_row_rounds = 0
        dual_selection_fallbacks = 0
        termination_reason = "iteration_limit"
        last_upper_bound = math.inf
        last_lp_objective = -math.inf
        last_x: np.ndarray | None = None
        iterations = 0
        pricing_flights_completed = 0
        pricing_certified_columns = pricing_revalidated_columns = 0
        pricing_sweeps_completed = 0
        cheap_pricing_sweeps = exact_pricing_sweeps = 0
        cheap_pricing_wall_s = exact_pricing_wall_s = 0.0
        approximate_pricing_sweeps = 0
        approximate_pricing_wall_s = 0.0
        last_pricing_status = "not_started"
        last_pricing_complete = False
        pricing_failure_status: str | None = None
        pricing_timeout_flight_id: int | None = None
        iteration_ip_records: list[dict[str, Any]] = []

        pricing_platform = make_pricing_platform(params) if params.pricing_device == "gpu" else None
        try:
            for iteration in range(params.max_iterations):
                heap.freeze()
                # One line per iteration BEFORE any of its work, so a run that wedges says
                # which iteration it wedged in.  The stage lines below say where inside it.
                log.info(
                    "colgen iteration %d/%d: %d columns in the master",
                    iteration + 1, params.max_iterations, len(master.columns),
                )
                # Wall for THIS iteration, so the stage timers can be checked against the
                # clock rather than trusted.  The residual `iteration_wall_s - sweep_s -
                # sum(stage_s)` is the block nothing names, and on a 4,636-flight run that
                # residual was 146 s of a 192 s serial tail -- the largest single term in
                # the solve, invisible because only the parts someone thought to time were
                # reported.  A total cannot expose it; only a per-iteration wall can.
                iteration_started = time.monotonic()
                # Per-iteration stage timings.  The master block was one unattributed lump in
                # the serial tail, and "the LP is slow" is only one of four candidates in it:
                # the LP itself, the lazy-row re-solve loop around it, `_canonical_column`
                # (run once per priced column, in the parent), and `add_column`.
                stage_s: dict[str, float] = collections.defaultdict(float)
                stage_n: dict[str, int] = collections.defaultdict(int)

                def _timed(key, fn, *a, **kw):
                    t0 = time.perf_counter()
                    try:
                        return fn(*a, **kw)
                    finally:
                        stage_s[key] += time.perf_counter() - t0
                        stage_n[key] += 1

                if time.monotonic() >= pricing_deadline:
                    termination_reason = "time_limit"
                    break

                # A bound is meaningful only for the full claim-feasible relaxation.
                # Materialize violated rows and re-solve until the current LP is clean.
                lp_complete = False
                while True:
                    remaining_s = pricing_deadline - time.monotonic()
                    if remaining_s <= 0.0:
                        break
                    master.backend.time_limit_s = max(1e-6, remaining_s)
                    try:
                        lp_objective, capacity_duals, x = _timed("solve_lp", master.solve_lp)
                    except BackendTimeout:
                        break
                    added_rows = _timed(
                        "add_violated_rows", master.add_violated_rows, x, _FEASIBILITY_TOL
                    )
                    if not added_rows:
                        lp_complete = True
                        break
                    lazy_rows_added += added_rows
                    lazy_row_rounds += 1
                if not lp_complete:
                    termination_reason = "time_limit"
                    break

                iterations = iteration + 1
                last_lp_objective = float(lp_objective)
                last_x = np.asarray(x, dtype=float)
                columns_at_lp = len(master.columns)
                # `dual_objective` is b^T y of the duals pricing uses, which is what the
                # Lagrangian bound below must add the reduced costs to.
                chosen_duals = _select_pricing_duals(
                    master,
                    dual_rule,
                    last_lp_objective,
                    capacity_duals,
                    pricing_deadline,
                    run_select=lambda rule: _timed("select_duals", master.select_duals, rule),
                    log_fallback=True,
                )
                capacity_duals = chosen_duals.row_duals
                dual_selection, dual_objective = chosen_duals.selection, chosen_duals.dual_objective
                dual_selection_status = chosen_duals.status
                dual_selection_fallbacks += int(chosen_duals.fell_back)
                # Pricing may see nudged prices; `capacity_duals` stays the selected duals
                # for the round record, and `dual_objective` follows the prices priced on.
                # Built here, before the greedy stage adds columns `last_x` does not index.
                pricing_duals, nudged_rows = capacity_duals, 0
                if params.effective_emptiest_airspace_tiebreak:
                    pricing_duals, nudge_objective, nudged_rows = _timed(
                        "emptiest_airspace", _emptiest_airspace_duals, capacity_duals, master,
                        last_x, _EMPTIEST_AIRSPACE_DELTA,
                    )
                    dual_objective += nudge_objective

                # LNS needs something to start from; `best_heuristic` is the greedy seed on
                # iteration 1 and a real incumbent after, so it is never empty here -- but
                # guard anyway, because an empty incumbent would silently return {} and
                # look like a heuristic that found nothing.
                if params.iteration_ip_time_limit_s > 0.0:
                    # The IP below sees this sweep's new columns. Keep the previous
                    # feasible incumbent available to pricing until that call finishes.
                    heuristic = dict(best_heuristic)
                elif params.lns_destroy_flights and best_heuristic:
                    heuristic = _timed(
                        "lns_heuristic", master.lns_heuristic, last_x, rng,
                        best_heuristic, params.lns_destroy_flights, params.n_heuristic_tries,
                        deadline=pricing_deadline,
                        lp_objective=last_lp_objective,
                    )
                else:
                    heuristic = _timed(
                        "round_heuristic", master.round_heuristic, last_x, rng,
                        params.n_heuristic_tries,
                    )
                heuristic = _timed(
                    "canonical_heuristic",
                    lambda h: {
                        flight_id: _canonical_column(column, graphs[flight_id], cfg)
                        for flight_id, column in h.items()
                    },
                    heuristic,
                )
                _assert_claim_feasible(heuristic, committed_loads, row_index)
                if not best_heuristic or _better_selection(heuristic, best_heuristic, params.M):
                    best_heuristic = dict(heuristic)
                    master.set_heuristic(best_heuristic)

                if iteration == 0 and params.seed_nominal_routes:
                    # The first LP has now established the real column-generation
                    # cycle.  Build at most one route-aware incumbent column per
                    # flight using the same lazy topology, bounded independently of
                    # the pricing loop.
                    #
                    # The budget is per FLIGHT and clamped only by the absolute
                    # `pricing_deadline`.  The shipped rate is 0, which disables the stage
                    # outright (see `greedy_budget_s_per_flight` for why), so none of this
                    # arithmetic runs by default.  An ENABLED rate's cost scales with batch
                    # size, so a very large batch wants its rate chosen rather than copied.
                    greedy_started = time.monotonic()
                    # PER FLIGHT, because the stage divides its budget across candidates and a
                    # fixed total therefore starves as the batch grows -- each search then gets
                    # far less than one density search needs.  A fixed total also breaks
                    # reproducibility above a few hundred flights: when nearly every candidate
                    # is decided by a stopwatch, machine load picks the winners.
                    greedy_budget_s = params.greedy_budget_s_per_flight * len(flight_ids)
                    greedy_deadline = min(pricing_deadline, greedy_started + greedy_budget_s)
                    greedy_heuristic, greedy_completed = _greedy_feasible_selection(
                        graphs,
                        committed_loads,
                        row_index,
                        cfg,
                        params,
                        deadline=greedy_deadline,
                        initial=best_heuristic,
                    )
                    greedy_elapsed_s = time.monotonic() - greedy_started
                    for column in greedy_heuristic.values():
                        _timed("add_column", master.add_column, column)
                    if greedy_heuristic and _better_selection(
                        greedy_heuristic,
                        best_heuristic,
                        params.M,
                    ):
                        best_heuristic = dict(greedy_heuristic)
                        master.set_heuristic(best_heuristic)

                best_reduced_costs: list[float] = []
                pricing_upper_bounds: list[float] = []
                rc_by_flight: dict[int, float] = {}
                priced_columns: list[Column] = []
                # The LP and the heuristic are done; pricing is the long block that follows.
                # Naming the handoff is what turns "it is still going" into "it is in the
                # part that takes minutes", which is the whole question while watching a run.
                log.info(
                    "  master LP + heuristic done in %.1fs (%d rows materialized); pricing next",
                    sum(stage_s.values()),
                    len(getattr(master, "materialized_rows", ()) or ()),
                )
                pricing_order = sorted(
                    graphs,
                    key=lambda flight_id: (
                        flight_id in best_heuristic,
                        -best_heuristic[flight_id].delay_s
                        if flight_id in best_heuristic
                        else -math.inf,
                        flight_id,
                    ),
                )
                pricing_complete = True
                dual_view = DualView(pricing_duals, cfg)
                flight_duals = master.flight_duals
                # Per-iteration sweep cost, which is the whole cost of a solve.  A total
                # cannot answer "is pricing getting cheaper as the cutoffs tighten, or is
                # iteration 80 as expensive as iteration 1" -- and that question decides
                # whether more iterations are affordable.
                pricing_exact = (
                    not params.cheap_pricing
                    or iterations % params.exact_pricing_interval == 0
                    or iterations == params.max_iterations
                )
                iteration_sweep_s = cheap_attempt_s = 0.0
                cheap_columns_added = 0
                iteration_task_total_s = 0.0
                iteration_flight_records = []
                while True:
                    sweep_started = time.perf_counter()
                    requested_exact = pricing_exact
                    sweep = price_sweep(
                        pricing_order,
                        pricing_requests,
                        graphs,
                        cfg,
                        params,
                        static_catalog,
                        pricing_duals,
                        dual_view,
                        flight_duals,
                        best_heuristic,
                        forbidden_rows=forbidden_rows,
                        deadline=pricing_deadline,
                        pool=sweep_pool,
                        heuristic_only=not pricing_exact,
                        **({"platform": pricing_platform} if pricing_platform is not None else {}),
                    )
                    pricing_exact = requested_exact and sweep.certified
                    pricing_upper_bounds.extend(
                        sweep.reduced_costs if sweep.upper_bounds is None else sweep.upper_bounds
                    )
                    last_pricing_status = sweep.status
                    last_pricing_complete = sweep.complete
                    if params.pricing_device == "gpu":
                        pricing_flights_completed += sum(
                            bool(record.get("search_complete")) for record in sweep.flight_records
                        )
                    # Consumed in index order, which is what keeps a parallel sweep's answer equal
                    # to the sequential one: `master.upper_bound` sums these with plain `sum`, and
                    # float addition is not associative.  `SweepResult` has already discarded
                    # everything at or past the first timeout, reproducing the loop's `break`.
                    certified_ids = {
                        id(column) for column in _timed(
                            "pricing_certificate_check", certified_sweep_columns,
                            sweep, graphs, cfg, params, static_catalog,
                        )
                    }
                    for flight_id, reduced_cost, column in zip(
                        sweep.flight_ids, sweep.reduced_costs, sweep.columns, strict=True
                    ):
                        if params.pricing_device == "cpu":
                            pricing_flights_completed += 1
                        best_reduced_costs.append(reduced_cost)
                        rc_by_flight[flight_id] = reduced_cost
                        if column is not None and reduced_cost > _REDUCED_COST_TOL:
                            if id(column) in certified_ids:
                                pricing_certified_columns += 1
                                priced_columns.append(column)
                            else:
                                pricing_revalidated_columns += 1
                                try:
                                    canonical = _timed(
                                        "canonical_priced", _canonical_column,
                                        column, graphs[flight_id], cfg, model=model,
                                    )
                                except (ValueError, NotImplementedError):
                                    if params.pricing_gpu_validate_routes:
                                        raise
                                    kernel_counters["gpu_unchecked_rejections"] += 1
                                    continue
                                if forbidden_rows and not canonical.claims.isdisjoint(forbidden_rows):
                                    kernel_counters["gpu_unchecked_rejections"] += 1
                                    continue
                                priced_columns.append(canonical)
                    # Extra candidates improve the pool without adding another bound term
                    # for the same flight. Pricing certifies each against the same duals.
                    for column in sweep.extra_columns:
                        if id(column) in certified_ids:
                            pricing_certified_columns += 1
                            priced_columns.append(column)
                        else:
                            pricing_revalidated_columns += 1
                            priced_columns.append(_timed(
                                "canonical_priced", _canonical_column,
                                column, graphs[column.flight_id], cfg, model=model,
                            ))
                    if not sweep.complete:
                        pricing_complete = False
                        pricing_timeout_flight_id = sweep.timeout_flight_id
                        if params.pricing_device == "gpu":
                            pricing_failure_status = sweep.status

                    attempt_s = time.perf_counter() - sweep_started
                    iteration_sweep_s += attempt_s
                    pricing_wall_s += attempt_s
                    if params.pricing_device == "gpu" and (
                        not params.pricing_cpu_recompute or not params.pricing_gpu_validate_routes
                    ):
                        approximate_pricing_wall_s += attempt_s
                    elif requested_exact:
                        exact_pricing_wall_s += attempt_s
                    else:
                        cheap_pricing_wall_s += attempt_s
                        cheap_attempt_s += attempt_s
                    # Production telemetry, summed across the solve.  A compiled-path fallback is
                    # the one regression nothing else can see: same column, same objective, 3-4.5x
                    # the time.  `sweep_task_total_s` against `pricing_wall_s * n_workers` is the
                    # pool's occupancy, which is the difference between "parallelism is not paying"
                    # and "parallelism is paying and the machine is saturated".
                    iteration_task_total_s += sweep.task_total_s
                    iteration_flight_records.extend(
                        dict(record, pricing_exact=pricing_exact) for record in sweep.flight_records
                    )
                    pricing_task_total_s += sweep.task_total_s
                    pricing_pool_setup_s += sweep.pool_setup_s
                    kernel_counters.update(sweep.kernel_counters)

                    log.info(
                        "  pricing returned %d columns in %.1fs (%d with positive reduced "
                        "cost); back to the master LP + heuristic",
                        len(priced_columns), attempt_s,
                        sum(1 for rc in sweep.reduced_costs if rc > 0.0),
                    )
                    before_pricing = len(master.columns)
                    for column in sorted(
                        priced_columns, key=lambda item: (item.flight_id, _column_key(item))
                    ):
                        _timed("add_column", master.add_column, column)
                    if not pricing_complete:
                        # A LOST WORKER and an expired clock both end the sweep the same way,
                        # and reporting them the same way would send a reader to the wrong
                        # knob: one means "raise the time limit", the other means "a worker
                        # died, probably to the OOM killer -- lower `n_pricing_workers`".
                        # Same reason `ip_not_proven` exists rather than reusing `time_limit`.
                        termination_reason = (
                            "pricing_worker_lost"
                            if sweep.kernel_counters.get("pool_worker_lost")
                            else ("time_limit" if sweep.status in {"deadline", "complete"}
                                  else f"pricing_{sweep.status}")
                        )
                        break
                    pricing_sweeps_completed += 1

                    if pricing_exact:
                        exact_pricing_sweeps += 1
                    elif params.pricing_device == "gpu":
                        approximate_pricing_sweeps += 1
                    else:
                        cheap_pricing_sweeps += 1
                        cheap_columns_added = len(master.columns) - before_pricing
                        if cheap_columns_added == 0:
                            # A restricted search cannot certify stagnation. Retry all
                            # flights with the SAME LP duals through the exact oracle.
                            pricing_exact = True
                            best_reduced_costs.clear()
                            pricing_upper_bounds.clear()
                            rc_by_flight.clear()
                            priced_columns.clear()
                            log.info("  cheap pricing stalled; running a full sweep")
                            continue
                    break
                iteration_ip_info = {}
                if pricing_complete and params.iteration_ip_time_limit_s > 0.0:
                    incumbent_cost = total_benefit - _selection_objective(best_heuristic, params.M)
                    master.backend.ip_gap = (
                        params.ip_gap * max(incumbent_cost, 1.0) / max(1.0, total_benefit)
                    )
                    rows_before_ip = len(master.materialized_rows)
                    ip_round_started = time.monotonic()
                    ip_candidate = _timed(
                        "iteration_ip", master.solve_ip, best_heuristic,
                        deadline=pricing_deadline,
                        budget_s=params.iteration_ip_time_limit_s,
                        eager=params.iteration_ip_eager,
                        max_eager_rows=params.max_eager_ip_rows,
                        search=params.iteration_ip_search,
                    )
                    if params.iteration_ip_search:
                        ip_candidate = _timed(
                            "canonical_iteration_ip",
                            lambda: {
                                fid: _canonical_column(column, graphs[fid], cfg)
                                for fid, column in ip_candidate.items()
                            },
                        )
                        _assert_claim_feasible(ip_candidate, committed_loads, row_index)
                        if _better_selection(ip_candidate, best_heuristic, params.M):
                            best_heuristic = dict(ip_candidate)
                        master.set_heuristic(best_heuristic)
                    # Rows-only returns the incumbent solve_ip just recorded, unchanged, so
                    # there is nothing to canonicalize, re-check or compare.
                    elif (params.max_eager_ip_rows is not None and not master.last_ip_eager_rows
                          and master.bindable_rows - master.materialized_rows):
                        # materialize_bindable_rows is all-or-nothing under its cap.
                        log.warning("  rows-only IP step added no rows: pending bindable rows "
                                    "exceed max_eager_ip_rows=%d", params.max_eager_ip_rows)
                    iteration_ip_info = {
                        "iteration": iterations,
                        "budget_s": params.iteration_ip_time_limit_s,
                        "wall_s": time.monotonic() - ip_round_started,
                        "status": master.last_ip_status,
                        "optimal": master.last_ip_optimal,
                        "columns": len(master.columns),
                        "rows_added": len(master.materialized_rows) - rows_before_ip,
                        "separation_rounds": master.last_ip_rounds,
                        "covered": len(best_heuristic),
                        "cost": total_benefit - _selection_objective(best_heuristic, params.M),
                    }
                    iteration_ip_records.append(iteration_ip_info)
                    log.info("  iteration IP: %s, %d/%d flights, cost %.3f in %.2fs",
                             iteration_ip_info["status"], len(best_heuristic), len(flight_ids),
                             iteration_ip_info["cost"], iteration_ip_info["wall_s"])

                # Restricted-search scores underestimate the best reduced costs.
                # Only an exact sweep supplies a new valid global bound. Between
                # exact sweeps retain the previous certificate (infinity initially).
                raw_upper_bound = (
                    master.upper_bound(dual_objective, pricing_upper_bounds)
                    if pricing_complete and pricing_exact else last_upper_bound
                )
                # Each iteration's value is a valid global upper bound.  Their
                # running minimum remains valid and removes harmless solver jitter.
                last_upper_bound = min(last_upper_bound, max(last_lp_objective, raw_upper_bound))
                # Transform maximize revenue back to the user objective before
                # measuring gaps.  Revenue-scale gaps are diluted by n*M and can
                # incorrectly certify a trajectory that is tens of seconds worse.
                cost_upper_bound = total_benefit - last_lp_objective
                cost_lower_bound = total_benefit - last_upper_bound
                heuristic_objective = _selection_objective(best_heuristic, params.M)
                heuristic_cost = total_benefit - heuristic_objective
                # Both scales are computed every iteration so neither is lost; only which one
                # the thresholds are applied to depends on params.gap_metric.
                lp_gap_cost = _relative_cost_gap(cost_upper_bound, cost_lower_bound)
                heuristic_gap_cost = _relative_cost_gap(heuristic_cost, cost_lower_bound)
                lp_gap_revenue = _relative_revenue_gap(last_upper_bound, last_lp_objective)
                heuristic_gap_revenue = _relative_revenue_gap(
                    last_upper_bound, heuristic_objective
                )
                if params.gap_metric == "revenue":
                    lp_gap, heuristic_gap = lp_gap_revenue, heuristic_gap_revenue
                else:
                    lp_gap, heuristic_gap = lp_gap_cost, heuristic_gap_cost

                if pricing_complete:
                    lp_objectives.append(last_lp_objective)
                    upper_bounds.append(last_upper_bound)
                    cost_upper_bounds.append(cost_upper_bound)
                    cost_lower_bounds.append(cost_lower_bound)
                    lp_gaps.append(lp_gap)
                    heuristic_objectives.append(heuristic_objective)
                    heuristic_costs.append(heuristic_cost)

                if on_iteration is not None:
                    # Reduced-cost spread.  The bound is LP + sum(max(0, rc)), so whether the
                    # gap is a few pathological flights or all of them uniformly decides
                    # whether this is targetable or structural -- and the values are already
                    # computed here and otherwise discarded.
                    positives = sorted(v for v in best_reduced_costs if v > 0.0)
                    def _pct(frac: float) -> float:
                        if not positives:
                            return 0.0
                        return positives[min(len(positives) - 1, int(frac * len(positives)))]

                    # Dual movement over the union of both iterations' support.
                    dual_l2 = dual_linf = float("nan")
                    if prev_capacity_duals is not None:
                        keys = set(capacity_duals) | set(prev_capacity_duals)
                        diffs = [
                            capacity_duals.get(k, 0.0) - prev_capacity_duals.get(k, 0.0)
                            for k in keys
                        ]
                        dual_l2 = math.sqrt(math.fsum(d * d for d in diffs))
                        dual_linf = max((abs(d) for d in diffs), default=0.0)

                    callback_columns = master.columns
                    callback_x = np.pad(last_x, (0, len(callback_columns) - len(last_x)))
                    callback_x.setflags(write=False)
                    on_iteration({
                        "iteration": iterations,
                        "lp_objective": last_lp_objective,
                        "upper_bound": last_upper_bound,
                        "raw_upper_bound": raw_upper_bound,
                        "cost_upper_bound": cost_upper_bound,
                        "cost_lower_bound": cost_lower_bound,
                        "lp_gap": lp_gap,
                        "lp_gap_revenue": lp_gap_revenue,
                        "lp_gap_cost": lp_gap_cost,
                        "heuristic_gap_revenue": heuristic_gap_revenue,
                        "heuristic_gap_cost": heuristic_gap_cost,
                        "heuristic_cost": heuristic_cost,
                        "heuristic_gap": heuristic_gap,
                        # The live master, for analysis that has to ask it something the
                        # scalars above cannot answer -- solving the IP at THIS iteration
                        # being the motivating case, since the difference between the
                        # rounding heuristic and the true restricted IP is exactly what
                        # `heuristic_cost` alone cannot show.  Callers that mutate it own the
                        # consequences; the solver reads back only `last_ip_*`, which its own
                        # final solve overwrites.
                        "master": master,
                        # Immutable callback snapshot. Priced variables appended
                        # since the LP have value zero; only the first lp_column_count
                        # variables participated in that solve. The live master may
                        # grow again, so retained callbacks must use lp_columns.
                        "lp_x": callback_x,
                        "lp_columns": callback_columns,
                        "lp_column_count": columns_at_lp,
                        # This iteration's capacity duals, by row.  `dual_nonzero` counts them
                        # but cannot say WHICH rows are expensive, and that is the question
                        # behind "why do the new columns conflict": pricing steers every
                        # flight away from the same few hot rows at once, so their proposals
                        # collide on the alternatives.
                        "capacity_duals": capacity_duals,
                        # This iteration's pricing cost -- the wall the solver spent in the
                        # sweep, which is very nearly the wall of the whole iteration.
                        "sweep_s": iteration_sweep_s,
                        "pricing_exact": pricing_exact,
                        "pricing_device": params.pricing_device,
                        "pricing_gpu_backend": params.pricing_gpu_backend,
                        "pricing_cpu_recompute": params.pricing_cpu_recompute,
                        "pricing_gpu_validate_routes": params.pricing_gpu_validate_routes,
                        "pricing_bound_certified": math.isfinite(last_upper_bound),
                        "pricing_search_complete": pricing_complete,
                        "pricing_failure_status": pricing_failure_status,
                        "pricing_timeout_flight_id": pricing_timeout_flight_id,
                        "last_pricing_status": last_pricing_status,
                        "gpu_dispatches": kernel_counters.get("gpu_dispatches", 0),
                        "gpu_unchecked_rejections": kernel_counters.get("gpu_unchecked_rejections", 0),
                        "cheap_sweep_s": cheap_attempt_s,
                        "cheap_columns_added": cheap_columns_added,
                        # The work the sweep actually did, against the wall above.  With a
                        # pool, `sweep_task_total_s / (sweep_s * n_workers)` is the fraction of
                        # worker-seconds spent computing; the rest is workers idle behind a
                        # straggler.  That distinguishes scheduling loss from dispatch overhead,
                        # and only the latter is something `chunksize` can address.
                        "sweep_task_total_s": iteration_task_total_s,
                        # Per-flight rows behind that sum, in `pricing_order` index order.  The
                        # sum says how much work the sweep did; only these say WHERE it went,
                        # and a pool's wall clock is set by its slowest single task rather than
                        # by the total.  Available under a pool as well as sequentially, which
                        # `prof_colgen_cutoff.py` cannot be: its instrumentation rebinds a
                        # module global in this process and a spawned worker imports its own.
                        "sweep_flight_records": tuple(iteration_flight_records),
                        "columns": len(master.columns),
                        "columns_added": len(priced_columns),
                        "rc_sum": math.fsum(positives),
                        "rc_n_positive": len(positives),
                        "rc_max": positives[-1] if positives else 0.0,
                        "rc_p50": _pct(0.5),
                        "rc_p90": _pct(0.9),
                        "dual_l2": dual_l2,
                        "dual_linf": dual_linf,
                        "dual_nonzero": sum(1 for v in capacity_duals.values() if v != 0.0),
                        "elapsed_s": time.monotonic() - started,
                        # This iteration alone, against which `sweep_s` and `stage_s` are a
                        # partial accounting.  Their residual is the unattributed block.
                        "iteration_wall_s": time.monotonic() - iteration_started,
                        **_coverage_diagnostics(master, callback_x, rc_by_flight, params.M),
                        "stage_s": dict(stage_s),
                        "stage_n": dict(stage_n),
                        # Per-try outcomes of this iteration's rounding heuristic, and how
                        # many columns the LP left integral enough to commit outright.  The
                        # stage has never once beaten the greedy seed at scale, and without
                        # these a reader cannot tell a try that stranded one flight (costing
                        # a full M) from one that was merely slower everywhere.
                        "round_stats": dict(getattr(master, "last_round_stats", {}) or {}),
                        "iteration_ip": dict(iteration_ip_info),
                        "lazy_rows_added": lazy_rows_added,
                        "lazy_row_rounds": lazy_row_rounds,
                        # Which duals this round priced against: the LP's own ("lp"), the
                        # rule's re-selection ("min_price" / "min_norm"), or the LP's after a
                        # failed one ("fallback", with the second solve's Gurobi status).
                        "dual_selection": dual_selection,
                        "dual_selection_status": dual_selection_status,
                        "dual_objective": dual_objective,
                        "emptiest_airspace_rows": nudged_rows,
                    })
                # Preserve failed-sweep diagnostics before leaving for final IP, without
                # treating partial scores as a proof of convergence.
                if not pricing_complete:
                    break
                prev_capacity_duals = dict(capacity_duals)

                new_columns_since_lp = len(master.columns) > columns_at_lp
                # The pricing bound remains valid when this sweep banks columns, and the
                # final IP already sees them, so an in-threshold gap terminates immediately
                # once `min_iterations` is met or no new columns were banked.
                if (pricing_exact and lp_gap <= params.lp_gap
                        and (iteration + 1 >= params.min_iterations
                             or (len(master.columns) == before_pricing and not new_columns_since_lp))):
                    termination_reason = "lp_gap"
                    break
                if pricing_exact and best_heuristic and heuristic_gap <= params.ip_gap:
                    termination_reason = "heuristic_gap"
                    break
                if (pricing_exact and sweep.upper_bounds is not None
                        and len(master.columns) == before_pricing and not new_columns_since_lp
                        and any(bound > _REDUCED_COST_TOL for bound in pricing_upper_bounds)):
                    termination_reason = "pricing_bound_gap"
                    break
                if pricing_exact and not priced_columns and not new_columns_since_lp:
                    termination_reason = "no_improving_columns"
                    break

                if pricing_exact and len(master.columns) == before_pricing and not new_columns_since_lp:
                    termination_reason = "no_new_columns"
                    break
                if (params.pricing_device == "gpu" and not pricing_exact
                        and len(master.columns) == before_pricing and not new_columns_since_lp):
                    termination_reason = "approximate_no_new_columns"
                    break
            else:
                termination_reason = "iteration_limit"
        finally:
            # Before the final IP, deliberately: each worker holds ~3 GB and the MILP is
            # this solve's other memory peak, so releasing them here rather than at
            # function exit keeps the two peaks from overlapping.  A `finally` because it
            # has to cover all three exits -- running out of iterations, every `break`
            # (including the time limit), and an exception on any of them.
            if sweep_pool is not None:
                sweep_pool.close()
            if pricing_platform is not None:
                pricing_platform.close_preparation()

        # The heuristic is a genuine incumbent on both backends and a MIP start
        # on Gurobi.  It may prove the requested IP gap before a final MILP is
        # useful; otherwise let the backend solve and independently compare.
        incumbent = dict(best_heuristic)
        heuristic_objective = _selection_objective(incumbent, params.M)
        heuristic_cost = total_benefit - heuristic_objective
        final_cost_lower_bound = total_benefit - last_upper_bound
        heuristic_gap = _relative_cost_gap(heuristic_cost, final_cost_lower_bound)
        ip_skipped = bool(incumbent) and heuristic_gap <= params.ip_gap
        ip_objective: float | None = None
        ip_upper_bound: float | None = None
        ip_cost_lower_bound: float | None = None
        ip_cost_upper_bound: float | None = None
        restricted_ip_gap: float | None = None
        ip_elapsed_s = 0.0
        ip_status = "skipped"
        ip_optimal: bool | None = None
        if not ip_skipped and time.monotonic() >= deadline:
            ip_skipped = True
            ip_status = "time_limit_skipped"
            termination_reason = "time_limit"
        elif not ip_skipped:
            # The IP gets its OWN budget, not "whatever is left".  Both bounds are real:
            # `deadline` keeps the solve inside the time limit it was given, and
            # `ip_time_limit_s` keeps a loop that converged early from handing the MILP
            # hours (see ColGenParams.ip_time_limit_s).  Whichever binds first wins.
            # `ip_time_limit_s` is handed to `solve_ip` as a BUDGET rather than folded into
            # a deadline here, because eager row materialization happens inside `solve_ip`
            # and is setup, not search: pre-shrinking the deadline would charge that setup
            # to the solver and starve the MILP.  The whole-solve `deadline` still binds
            # and is still the hard wall.
            master.backend.time_limit_s = max(1e-6, params.ip_time_limit_s)
            master.set_heuristic(incumbent)
            # Re-scale the MIP tolerance now that the incumbent's COST is known.
            # `create_backend` can only assume the worst case (cost -> 0) and so hands the
            # backend `ip_gap / (n*M)` -- an ABSOLUTE tolerance of `ip_gap` revenue units,
            # orders of magnitude tighter than the user-facing `ip_gap` reads as and a
            # measured cause of the final MILP blowing up.  Here the incumbent gives a real
            # cost scale, so the same user-facing tolerance can be expressed against it.
            # `max(..., 1.0)` keeps the conservative value when cost is genuinely tiny,
            # which is the case the original conversion was protecting.
            incumbent_cost = total_benefit - _selection_objective(incumbent, params.M)
            revenue_scale = max(1.0, total_benefit)
            master.backend.ip_gap = params.ip_gap * max(incumbent_cost, 1.0) / revenue_scale
            # Timed because it was the one unattributed block left in the solve, and "the
            # IP is slow" is a hypothesis that needs a number before anyone acts on it: a
            # converged pool can spend nearly all its wall in pricing and almost none here.
            ip_started = time.monotonic()
            ip_selection = master.solve_ip(
                deadline=deadline,
                budget_s=params.ip_time_limit_s,
                max_eager_rows=params.max_eager_ip_rows,
            )
            ip_elapsed_s = time.monotonic() - ip_started
            ip_selection = {
                flight_id: _canonical_column(column, graphs[flight_id], cfg)
                for flight_id, column in ip_selection.items()
            }
            _assert_claim_feasible(ip_selection, committed_loads, row_index)
            ip_objective = _selection_objective(ip_selection, params.M)
            ip_upper_bound = master.last_ip_bound
            ip_cost_upper_bound = total_benefit - ip_objective
            # This bound certifies only the generated column pool. Global gap
            # fields are calculated below from the final schedule after repair.
            if ip_upper_bound is not None:
                ip_cost_lower_bound = total_benefit - ip_upper_bound
                restricted_ip_gap = (
                    _relative_revenue_gap(ip_upper_bound, ip_objective)
                    if params.gap_metric == "revenue"
                    else _relative_cost_gap(ip_cost_upper_bound, ip_cost_lower_bound)
                )
            ip_status = master.last_ip_status or "unknown"
            ip_optimal = master.last_ip_optimal
            if ip_optimal is False and termination_reason not in {
                "time_limit", "iteration_limit"
            }:
                # The restricted IP could not PROVE its selection optimal over the pool it
                # was given.  That is a different fact from the CG loop running out of
                # budget: the loop may have converged on `lp_gap` with only the final MILP
                # left uncertified, and only the second is fixed by raising the time limit.
                # Both mean an absent flight is unproven rather than physically impossible,
                # so the denial partition below treats them alike -- but the reason a run
                # reports is read by a person, and "time_limit" sent them to the wrong knob.
                #
                # The IP can also fail to prove because it ran out of WALL CLOCK -- it gets
                # only the small `ip_reserve_s` tail -- and that really is a budget
                # exhaustion, whatever the loop did before it.  Distinguish the two here
                # rather than calling both uncertified, or a sweep filtering runs on
                # `planner_termination == "time_limit"` silently drops them.
                termination_reason = (
                    "time_limit" if time.monotonic() >= deadline else "ip_not_proven"
                )
            if not incumbent or _better_selection(ip_selection, incumbent, params.M):
                incumbent = dict(ip_selection)

        # A ≤1 flight row keeps every RMP feasible.  Recover omitted flights in
        # planned-departure order by pricing with already saturated rows removed
        # from their DAG.  Failure here is the optimizer's budget denial verdict.
        incumbent = {
            flight_id: _canonical_column(column, graphs[flight_id], cfg)
            for flight_id, column in incumbent.items()
        }
        loads = _assert_claim_feasible(incumbent, committed_loads, row_index)
        repair_added = 0
        search_exhausted_flights: set[int] = set()
        repair_order = sorted(
            (graph for flight_id, graph in graphs.items() if flight_id not in incumbent),
            key=lambda graph: (graph.request.t_departure, graph.request.flight_id),
        )
        saturated = {
            row for row, load in loads.items() if load >= row_index.cap(row)
        }
        for repair_index, graph in enumerate(repair_order):
            if time.monotonic() >= deadline:
                termination_reason = "time_limit"
                search_exhausted_flights.update(
                    pending.request.flight_id for pending in repair_order[repair_index:]
                )
                break
            repair_deadline = False
            try:
                if pricing_platform is None:
                    _reduced_cost, repaired = price_flight(
                        graph,
                        {},
                        0.0,
                        cfg,
                        params,
                        forbidden_rows=saturated,
                        require_improving=False,
                        deadline=deadline,
                    )
                else:
                    repair_options = pricing_platform.options
                    pricing_platform.options = replace(repair_options, prepare_workers=0)
                    try:
                        outcome, = pricing_platform.price_batch((PricingProblem(
                            graph, cfg, params, {}, 0.0, forbidden_rows=frozenset(saturated),
                            require_improving=False,
                        ),), deadline=deadline)
                    finally:
                        pricing_platform.options = repair_options
                    repaired = outcome.column
                    kernel_counters["gpu_batches"] += 1
                    for counter, key in (("gpu_dispatches", "gpu_dispatches"),
                                         ("gpu_cpu_recomputations", "cpu_recomputations"),
                                         ("gpu_canonical_validations", "canonical_validations"),
                                         ("gpu_canonical_validation_skips", "canonical_validation_skips"),
                                         ("gpu_canonical_rejections", "canonical_rejections"),
                                         ("gpu_labels", "labels")):
                        kernel_counters[counter] += int(outcome.stats.get(key, 0))
                    if not outcome.search_complete:
                        pricing_failure_status = outcome.status
                        search_exhausted_flights.add(graph.request.flight_id)
                    if repaired is None and not outcome.certified:
                        search_exhausted_flights.add(graph.request.flight_id)
                    repair_deadline = outcome.status == "deadline"
                    if repair_deadline and repaired is None:
                        raise PricingTimeout("GPU repair reached the solver deadline")
            except PricingTimeout:
                termination_reason = "time_limit"
                search_exhausted_flights.update(
                    pending.request.flight_id for pending in repair_order[repair_index:]
                )
                break
            if repaired is None:
                continue
            try:
                repaired = _canonical_column(repaired, graph, cfg)
            except (ValueError, NotImplementedError):
                if params.pricing_gpu_validate_routes:
                    raise
                repaired = None
            if repaired is not None and any(
                loads[row] + 1 > row_index.cap(row) for row in repaired.claims
            ):
                if params.pricing_gpu_validate_routes:
                    raise RuntimeError(
                        f"repair pricing returned an infeasible column for flight "
                        f"{graph.request.flight_id}"
                    )
                repaired = None
            if repaired is None:
                kernel_counters["gpu_unchecked_rejections"] += 1
                search_exhausted_flights.add(graph.request.flight_id)
            else:
                incumbent[graph.request.flight_id] = repaired
                for row in repaired.claims:
                    old_load = loads[row]
                    new_load = old_load + 1
                    loads[row] = new_load
                    if old_load < row_index.cap(row) <= new_load:
                        saturated.add(row)
                repair_added += 1
            if repair_deadline:
                # An incomplete GPU search can still return a validated incumbent.
                termination_reason = "time_limit"
                search_exhausted_flights.update(
                    pending.request.flight_id for pending in repair_order[repair_index + 1:]
                )
                break

        incumbent = dict(sorted(incumbent.items()))
        _assert_claim_feasible(incumbent, committed_loads, row_index)
        sector_diagnostics = _sector_capacity_diagnostics(
            incumbent, committed_loads, params, n_levels=cfg_full.n_levels
        )
        lifted_intents: dict[int, OperationalIntent] | None = None
        if unified_3d and incumbent:
            lift_res = lift_2d_schedule_to_3d(
                incumbent,
                master.columns,
                ordered_requests,
                cfg_full,
                static_catalog,
                params,
                pricing_mode="dp",
                fixed_claims_3d=fixed_claims_full,
                deadline=deadline,
            )
            incumbent = lift_res.columns
            lifted_intents = lift_res.intents
            sector_diagnostics["collision_audit_mode"] = "unified_2d_lifted_3d"
            sector_diagnostics["lift_3d"] = lift_res.diagnostics
            unplaced_3d = set(lift_res.diagnostics.get("unplaced_flight_ids", ()))
            if unplaced_3d:
                search_exhausted_flights.update(unplaced_3d)
        elif unified_3d:
            lifted_intents = {}
            sector_diagnostics["collision_audit_mode"] = "unified_2d_lifted_3d"
        denied = tuple(flight_id for flight_id in flight_ids if flight_id not in incumbent)
        # Every truncated exit, by whatever mechanism: a flight the solve did not place is
        # then a compute-cap artifact, not the optimizer's verdict that no plan exists.
        if termination_reason in {
            "time_limit", "iteration_limit", "ip_not_proven", "pricing_worker_lost",
            "pricing_bound_gap",
        } or (params.pricing_device == "gpu" and (
            not params.pricing_cpu_recompute or not params.pricing_gpu_validate_routes
            or pricing_failure_status is not None
        )):
            search_exhausted_flights.update(set(denied) - graph_infeasible)
        search_exhausted = tuple(
            flight_id for flight_id in denied if flight_id in search_exhausted_flights
        )
        budget_denied = tuple(
            flight_id for flight_id in denied if flight_id not in search_exhausted_flights
        )
        # NOT seconds under every objective: `Column.delay_s` carries whatever currency the
        # cost model priced in, so at objective="total_cost" this is weighted cost units
        # (1*ground + 3*air).  Reported beside `objective_name` for that reason -- the run
        # folder's own delay metrics, computed from the filed intents, are the seconds.
        objective_value = math.fsum(column.delay_s for column in incumbent.values())
        master_objective = _selection_objective(incumbent, params.M)
        # Every LP above handed pricing re-selected duals, so the last real ones belong to an
        # older pool. Re-solve the final master's LP for its own. LAST, after the final IP and
        # repair, so a diagnostic can neither take their budget nor change the answer; the
        # eager rows the IP added are valid capacity rows, which leave the LP's optimum unchanged.
        # Count the solve's rows first: rows this LP adds are not the solve's.
        n_materialized_rows = len(getattr(master, "materialized_rows", ()))
        real_dual_lp: BackendLpResult | None = None
        real_dual_lp_status, real_dual_lp_s = "not_run", 0.0
        if dual_rule is not None and math.isfinite(last_lp_objective):
            real_dual_lp_started = time.monotonic()
            real_dual_lp, real_dual_lp_status = _real_dual_lp(master, deadline)
            real_dual_lp_s = time.monotonic() - real_dual_lp_started
        elapsed_s = time.monotonic() - started
        arc_stats: Counter[str] = Counter()
        for graph in graphs.values():
            arc_stats.update(graph.arc_cache_stats)
        corridor_domains_materialized = sum(
            bool(getattr(graph.corridor_cells, "is_materialized", True))
            for graph in graphs.values()
        )

        # A LOST WORKER OUTRANKS EVERY LATER REASON, and it has to be re-asserted here
        # because four phases downstream of the generation loop overwrite
        # `termination_reason` on their own terms -- skipping the final IP, failing to
        # prove it, and two repair paths -- all of which report `time_limit` or
        # `ip_not_proven`. Every one of those tells a reader to raise a budget, which is
        # the wrong action: a worker that vanished without an exception is the OOM killer,
        # and the fix is FEWER workers. The generation loop's fault is also the earlier
        # fact, so it is the one that explains the rest.
        #
        # Derived from the counter rather than tracked in a second flag: `kernel_counters`
        # already accumulates it across sweeps, so there is no way for the two to disagree.
        worker_losses = kernel_counters.get("pool_worker_lost", 0)
        if worker_losses:
            termination_reason = "pricing_worker_lost"
        elif pricing_failure_status is not None:
            termination_reason = ("time_limit" if pricing_failure_status == "deadline"
                                  else f"pricing_{pricing_failure_status}")
        stats: dict[str, Any] = {
            **_pricing_selection_stats(params),
            "backend": _backend_name(master),
            "iterations": iterations,
            "termination_reason": termination_reason,
            "lp_objectives": tuple(lp_objectives),
            "lower_bounds": tuple(lp_objectives),
            "upper_bounds": tuple(upper_bounds),
            "cost_upper_bounds": tuple(cost_upper_bounds),
            "cost_lower_bounds": tuple(cost_lower_bounds),
            "lp_gaps": tuple(lp_gaps),
            "heuristic_objectives": tuple(heuristic_objectives),
            "heuristic_costs": tuple(heuristic_costs),
            "iteration_ip_calls": len(iteration_ip_records),
            "iteration_ip_wall_s": sum(record["wall_s"] for record in iteration_ip_records),
            "iteration_ip_records": tuple(iteration_ip_records),
            "final_lp_objective": last_lp_objective,
            "upper_bound": last_upper_bound,
            "cost_upper_bound": total_benefit - last_lp_objective,
            "cost_lower_bound": final_cost_lower_bound,
            "lp_gap": (
                (
                    _relative_revenue_gap(last_upper_bound, last_lp_objective)
                    if params.gap_metric == "revenue"
                    else _relative_cost_gap(
                        total_benefit - last_lp_objective, final_cost_lower_bound
                    )
                )
                if math.isfinite(last_lp_objective)
                else math.inf
            ),
            "lp_gap_revenue": (
                _relative_revenue_gap(last_upper_bound, last_lp_objective)
                if math.isfinite(last_lp_objective)
                else math.inf
            ),
            "lp_gap_cost": (
                _relative_cost_gap(
                    total_benefit - last_lp_objective, final_cost_lower_bound
                )
                if math.isfinite(last_lp_objective)
                else math.inf
            ),
            # The heuristic gap on both scales, for the same reason the LP's is reported on
            # both: `gap_metric` decides which one gates, and a run that stopped on
            # `heuristic_gap` cannot otherwise be asked how converged it really was -- these
            # were computed every iteration and then discarded with the loop frame.
            # `heuristic_gap_cost` is also the quantity the `ip_skipped` decision uses.
            "heuristic_gap_revenue": _relative_revenue_gap(
                last_upper_bound, heuristic_objective
            ),
            "heuristic_gap_cost": _relative_cost_gap(
                heuristic_cost, final_cost_lower_bound
            ),
            **_integer_gap_stats(last_upper_bound, master_objective, total_benefit, params),
            "gap_metric": params.gap_metric,
            "heuristic_objective": heuristic_objective,
            "heuristic_cost": heuristic_cost,
            # Native IP diagnostics describe the final restricted master.
            # ``cost_lower_bound`` above remains the global pricing bound.
            "ip_objective": ip_objective,
            "ip_upper_bound": ip_upper_bound,
            "ip_cost_lower_bound": ip_cost_lower_bound,
            "ip_cost_upper_bound": ip_cost_upper_bound,
            "restricted_ip_gap": restricted_ip_gap,
            "ip_status": ip_status,
            "ip_optimal": ip_optimal,
            "ip_skipped": ip_skipped,
            "ip_elapsed_s": ip_elapsed_s,
            # Reported alongside the elapsed time so a reader can tell an IP that finished
            # from one the cap cut off, without inferring it from `ip_optimal` alone.
            "ip_time_limit_s": params.ip_time_limit_s,
            "ip_reserve_s": params.effective_ip_reserve_s,
            # Rows the bindability filter pre-materialized, and how many separation rounds
            # were still needed afterwards.  A nonzero round count after an eager solve is
            # the signal that some violable row was not predicted -- worth a look, since the
            # filter is supposed to be exact rather than approximate.
            "ip_eager_rows": 0 if ip_skipped else master.last_ip_eager_rows,
            "ip_separation_rounds": 0 if ip_skipped else master.last_ip_rounds,
            "ip_setup_s": 0.0 if ip_skipped else master.last_ip_setup_s,
            # (elapsed_s, incumbent, bound) per MILP incumbent, Gurobi only -- scipy's
            # `milp` exposes no callback, so this is empty on HiGHS.  Recorded because the
            # final MILP is otherwise a black box: a 25-minute solve and a hang look
            # identical, and "would a looser ip_gap have stopped it, and when" is
            # unanswerable without the trajectory.  Both values are in MAXIMIZE revenue
            # sense, matching `ip_upper_bound`.
            "ip_trajectory": (() if ip_skipped else
                              tuple(getattr(master, "last_ip_trajectory", ()) or ())),
            # ``objective`` is the user-facing minimization objective.  The
            # maximize-sense master value is retained under an explicit name.
            "objective": objective_value,
            "objective_name": params.objective,
            "master_objective": master_objective,
            "selected_flights": len(incumbent),
            "denied_flight_ids": denied,
            "budget_denied_flight_ids": budget_denied,
            "search_exhausted_flight_ids": search_exhausted,
            "repair_added": repair_added,
            "seedless_flight_ids": tuple(sorted(seedless_flights)),
            "warm_start_planner": params.warm_start_planner,
            "initial_heuristic_strategy": initial_heuristic_strategy,
            "initial_heuristic_flights": len(initial_heuristic),
            "initial_heuristic_delay_s": math.fsum(
                column.delay_s for column in initial_heuristic.values()
            ),
            "initial_greedy_completed": greedy_completed,
            "initial_greedy_flights": len(greedy_heuristic),
            "initial_greedy_elapsed_s": greedy_elapsed_s,
            "initial_seed_columns": len(seeds),
            "graphs_built": len(graphs),
            "seeds_completed": len(seeds),
            "seed_flights_processed": len(flight_ids),
            "preprocessing_stage": "complete",
            "graph_build_elapsed_s": graph_build_elapsed_s,
            "seed_elapsed_s": seed_elapsed_s,
            **astar_stats,
            "astar_nominal_fallback_routes": astar_fallbacks,
            "seed_pool_setup_s": 0.0 if worker_seeds is None else worker_seeds.pool_setup_s,
            "time_to_master_s": time_to_master_s,
            "corridor_domains_materialized": corridor_domains_materialized,
            "static_terminal_count": len(static_catalog.entries),
            "static_excluded_cells": static_catalog.excluded_cell_count,
            "arc_expanded_nodes": arc_stats["expanded_nodes"],
            "arc_checks": arc_stats["arc_checks"],
            "arc_cache_hits": arc_stats["cache_hits"],
            "arc_allowed": arc_stats["allowed_arcs"],
            "arc_blocked": arc_stats["blocked_arcs"],
            "wall_index_queries": static_catalog.wall_index.stats["queries"],
            "wall_index_candidates": static_catalog.wall_index.stats["candidates"],
            "pricing_flights_completed": pricing_flights_completed,
            "pricing_certified_columns": pricing_certified_columns,
            "pricing_revalidated_columns": pricing_revalidated_columns,
            "pricing_sweeps_completed": pricing_sweeps_completed,
            "cheap_pricing_sweeps": cheap_pricing_sweeps,
            "exact_pricing_sweeps": exact_pricing_sweeps,
            "cheap_pricing_wall_s": cheap_pricing_wall_s,
            "exact_pricing_wall_s": exact_pricing_wall_s,
            "approximate_pricing_sweeps": approximate_pricing_sweeps,
            "approximate_pricing_wall_s": approximate_pricing_wall_s,
            "pricing_bound_certified": math.isfinite(last_upper_bound),
            "pricing_search_complete": last_pricing_complete,
            "last_pricing_status": last_pricing_status,
            "pricing_failure_status": pricing_failure_status,
            "gpu_dispatches": kernel_counters.get("gpu_dispatches", 0),
            "gpu_batches": kernel_counters.get("gpu_batches", 0),
            "gpu_cpu_recomputations": kernel_counters.get("gpu_cpu_recomputations", 0),
            "gpu_canonical_validations": kernel_counters.get("gpu_canonical_validations", 0),
            "gpu_canonical_validation_skips": kernel_counters.get("gpu_canonical_validation_skips", 0),
            "gpu_canonical_rejections": kernel_counters.get("gpu_canonical_rejections", 0),
            "gpu_unchecked_rejections": kernel_counters.get("gpu_unchecked_rejections", 0),
            "gpu_labels": kernel_counters.get("gpu_labels", 0),
            "pricing_timeout_flight_id": pricing_timeout_flight_id,
            # Total pricing wall across every sweep.  Pricing is where a solve spends
            # its time, so this against `elapsed_s` says how much of the run was the
            # subproblem and how much was the master.
            "pricing_wall_s": pricing_wall_s,
            # What the sweep's workers COMPUTED, against the wall above.  Divided by
            # `pricing_wall_s * n_pricing_workers` this is the pool's occupancy; equal to
            # `pricing_wall_s` when the sweep ran sequentially.  Without it a slow run
            # cannot be told apart from a badly-scheduled one after the fact.
            "pricing_task_total_s": pricing_task_total_s,
            # Seconds spent STARTING workers, across the solve.  Under a solve-scoped
            # pool this is paid on the first sweep and never again, so a value near
            # `pricing_wall_s` means the pool is being rebuilt and the workers are cold.
            "pricing_pool_setup_s": pricing_pool_setup_s,
            "n_pricing_workers": params.n_pricing_workers if params.pricing_device == "cpu" else 0,
            "pricing_worker_hosts": pool_host_counts(sweep_pool),
            # Exact-pricing calls and how many fell back to the pure-Python reference.
            # A fallback returns the SAME column 3-4.5x slower, so it moves no other number
            # in this dict; a nonzero count is the only way a run reports that its compiled
            # path was not actually serving it.
            "kernel_priced": kernel_counters.get("priced", 0),
            "kernel_fell_back": kernel_counters.get("fell_back", 0),
            # WHY it fell back, which the count alone cannot say: "numba is missing" and "a
            # partial expansion saturated on real data" call for opposite responses, and the
            # warning that distinguishes them goes to stderr and dies with the process.  The
            # pair below is the label pool's precursor and its failure -- restarts climbing
            # while declines stay 0 is a run paying for the pool it needs without having lost
            # the compiled path yet.
            "kernel_label_restarts": kernel_counters.get("label_restarts", 0),
            "kernel_budget_declined": kernel_counters.get("budget_declined", 0),
            # Its own key rather than a member of the histogram below, which filters to
            # `declined_*`: a worker that disappeared is not a pricing verdict, and the
            # evidence has to survive even when `termination_reason` does not -- a run that
            # lost a worker and then also ran out of clock should still show WHY.
            "pricing_worker_lost": worker_losses,
            "kernel_declined_by_reason": {
                key.removeprefix("declined_"): value
                for key, value in sorted(kernel_counters.items())
                if key.startswith("declined_")
            },
            "n_columns": len(master.columns),
            "seeded_columns": seeded_columns,
            "ladder_columns": ladder_columns,
            **_dual_regime_stats(_backend_name(master)),
            "n_materialized_rows": n_materialized_rows,
            "lazy_rows_added": lazy_rows_added,
            "lazy_row_rounds": lazy_row_rounds,
            "dual_selection_fallbacks": dual_selection_fallbacks,
            "real_dual_lp_status": real_dual_lp_status,
            "real_dual_lp_s": real_dual_lp_s,
            "real_dual_lp_objective": (
                None if real_dual_lp is None else real_dual_lp.objective
            ),
            **sector_diagnostics,
            "time_limit_overrun_s": max(0.0, elapsed_s - params.time_limit_s),
            "elapsed_s": elapsed_s,
        }
        return ColGenResult(
            columns=incumbent,
            stats=stats,
            real_dual_lp=real_dual_lp,
            intents=lifted_intents,
        )


__all__ = ["ColGenResult", "ColGenSolver"]
