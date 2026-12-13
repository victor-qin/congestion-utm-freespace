"""Reverse integer-clock Endpoint DP check and SuffixTableBound handoff for Zeta* pricing."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Iterator, Mapping, Set as AbstractSet
from contextlib import closing
from dataclasses import dataclass, field
from fractions import Fraction
import heapq
import math
import time
from typing import TYPE_CHECKING

import numpy as np
from numba import njit

from ...geometry import BoxSpec, CylinderSpec
from ...volumes import column_dwell_s, exit_radius, fold_corners_to_columns
from ..reservation_windows import terminal_claim_steps
from ..route_cost import CostModel
from ..route_domain import RowKey
from .completion_geometry import distance_error, geometry
from .geometry import volume_spatial_cells
from .leg_cache import get_footprint, get_timing
from .model import Cell, Route, SearchSettings
from .timing import edge_end_times

if TYPE_CHECKING:
    from .search import ZetaGraph

INF: int = 1 << 60
_INF_TICKS: int = 1 << 29
DEFAULT_MAX_TABLE_STATES: int = 64_000_000
_EMPTY_FROZENSET: frozenset[RowKey] = frozenset()


class _DeclineEndpointDP(Exception):
    """Signal that a flight or dual vector falls outside the proved Endpoint DP envelope."""


def _require(condition: bool, reason: str) -> None:
    """Decline the optional Endpoint DP check cleanly even when Python runs with -O."""
    if not condition:
        raise _DeclineEndpointDP(reason)


def _check_deadline(deadline: float | None) -> None:
    """Stop preparation before publishing an incomplete certificate past the pricing cutoff."""
    if deadline is not None and time.perf_counter() >= deadline:
        raise TimeoutError("Endpoint DP preparation exceeded the pricing deadline")


@njit(cache=True, nogil=True)
def propagate(
    table: np.ndarray,
    active: np.ndarray,
    min_ticks_to_goal: np.ndarray,
    targets: np.ndarray,
    durations: np.ndarray,
    cost: np.ndarray,
    headings: np.ndarray,
    allowed: np.ndarray,
) -> None:
    """
    Minimize integer-clock suffix cost backward over every turn-legal outgoing link.

    Parameters
    ------------
    - table (np.ndarray): mutable int64 DP array of shape (ticks, n_cells, n_headings).
    - active (np.ndarray): mutable uint8 reachability bitmap of shape (ticks, n_cells).
    - min_ticks_to_goal (np.ndarray): int32 static reverse tick lower bound per cell.
    - targets (np.ndarray): int32 target cell index per (cell, direction), or -1 if absent.
    - durations (np.ndarray): int32 1-second tick duration per (cell, direction).
    - cost (np.ndarray): int64 quantized physical air cost per (cell, direction).
    - headings (np.ndarray): int64 incoming heading class produced by each direction.
    - allowed (np.ndarray): bool turn-legality matrix of shape (n_headings, n_directions).

    Return
    --------
    - output (None): updates table and active in place in descending tick order.
    """
    n_ticks = table.shape[0]
    n_nodes = table.shape[1]
    n_headings = table.shape[2]
    n_edges = targets.shape[1]
    for tick in range(n_ticks - 1, -1, -1):
        rem_budget = n_ticks - 1 - tick
        for node in range(n_nodes):
            if min_ticks_to_goal[node] > rem_budget:
                continue
            best = table[tick, node]
            reached = active[tick, node] != 0
            for edge in range(n_edges):
                neighbor = targets[node, edge]
                if neighbor < 0:
                    continue
                destination_tick = tick + durations[node, edge]
                if destination_tick >= n_ticks or active[destination_tick, neighbor] == 0:
                    continue
                dest_val = table[destination_tick, neighbor, headings[edge]]
                if dest_val >= INF:
                    continue
                value = dest_val + cost[node, edge]
                for heading in range(n_headings):
                    if allowed[heading, edge] and value < best[heading]:
                        best[heading] = value
                        reached = True
            if reached:
                active[tick, node] = 1


def warm_endpoint_dp() -> None:
    """Trigger Numba compilation or cache load of propagate on a minimal 1-state table."""
    table = np.full((1, 1, 1), INF, dtype=np.int64)
    active = np.zeros((1, 1), dtype=np.uint8)
    min_ticks = np.zeros(1, dtype=np.int32)
    targets = np.full((1, 1), -1, dtype=np.int32)
    durations = np.zeros((1, 1), dtype=np.int32)
    cost = np.zeros((1, 1), dtype=np.int64)
    headings = np.zeros(1, dtype=np.int64)
    allowed = np.ones((1, 1), dtype=np.bool_)
    propagate(table, active, min_ticks, targets, durations, cost, headings, allowed)


@dataclass(slots=True)
class _EndpointSpec:
    """
    Static spatial footprint or shared terminal specification for an endpoint cylinder.

    Attributes
    ------------
    - term_id (Hashable): shared terminal identifier, or None for a customer hover pad.
    - spatial_cells (frozenset[tuple[int, int, int]]): hex/level cells for non-terminal endpoints.
    - hover_s (float): hovering dwell duration in seconds.
    - dwell_s (float): vertical climb/descent dwell duration in seconds.
    """

    term_id: Hashable
    spatial_cells: frozenset[tuple[int, int, int]]
    hover_s: float
    dwell_s: float


@dataclass(slots=True)
class _EndpointDPStatic:
    """
    Price-independent static topology and cached spatial footprints for Endpoint DP on one ZetaGraph.

    Attributes
    ------------
    - cells (tuple[Cell, ...]): ordered corridor cells indexed by DP node id.
    - outgoing (tuple[tuple[object, ...], ...]): static forward topology links per node.
    - cell_ids (dict[Cell, int]): mapping from axial cell to DP node index.
    - dest_entries (tuple[tuple[int | None, Cell, int], ...]): allowed destination lanes and nodes.
    - allowed (np.ndarray): boolean turn-legality matrix of shape (n_headings, n_dirs).
    - headings (np.ndarray): incoming turn-class index produced per direction.
    - targets (np.ndarray): target DP node index per (node, dir), or -1.
    - durations (np.ndarray): integer 1s step ticks per (node, dir).
    - unique_metres (tuple[Fraction, ...]): deduplicated exact edge lengths across corridor directions.
    - edge_sources (np.ndarray): int32 source node indices per active corridor edge.
    - edge_js (np.ndarray): int32 offset direction indices per active corridor edge.
    - edge_metre_ids (np.ndarray): int32 indices into ``unique_metres`` per active corridor edge.
    - reverse (dict[int, list[tuple[int, int, object]]]): incoming edges keyed by destination node.
    - min_ticks_to_goal (np.ndarray): reverse-Dijkstra minimum ticks to any destination node.
    - distance_guard (float): whole-route geometric arithmetic guard from distance_error.
    - edge_limit (int): maximum link count bound from distance_error.
    - subpart_limit (int): upper bound on corridor subpart count per route.
    - ratio_max (Fraction): maximum ticks-per-metre ratio across all corridor links.
    - minimum_root_dist (float): smallest Euclidean origin-to-destination endpoint distance.
    - base_tick (int): earliest discrete cruise start clock index across origin lanes.
    - orig_fold_frac (dict[int | None, Fraction]): exact origin fold distance per origin lane.
    - dest_fold_frac (tuple[Fraction, ...]): exact dest fold distance per destination entry.
    - origin_endpoint (_EndpointSpec): static spatial footprint/terminal spec at origin.
    - sink_endpoint (_EndpointSpec): static spatial footprint/terminal spec at destination.
    - costs_by_contrib (dict[Fraction, np.ndarray]): quantized air cost matrix keyed by cost contribution.
    - fold_by_contrib (dict[Fraction, tuple[dict, dict, dict, list[int]]]): folded endpoint cache per contrib.
    - edge_footprints (dict[tuple[int, int, bool, bool], tuple | None]): lazy cached spatial subpart footprints.
    """

    cells: tuple[Cell, ...]
    outgoing: tuple[tuple[object, ...], ...]
    cell_ids: dict[Cell, int]
    dest_entries: tuple[tuple[int | None, Cell, int], ...]
    allowed: np.ndarray
    headings: np.ndarray
    targets: np.ndarray
    durations: np.ndarray
    unique_metres: tuple[Fraction, ...]
    edge_sources: np.ndarray
    edge_js: np.ndarray
    edge_metre_ids: np.ndarray
    reverse: dict[int, list[tuple[int, int, object]]]
    min_ticks_to_goal: np.ndarray
    distance_guard: float
    edge_limit: int
    subpart_limit: int
    ratio_max: Fraction
    minimum_root_dist: float
    base_tick: int
    orig_fold_frac: dict[int | None, Fraction]
    dest_fold_frac: tuple[Fraction, ...]
    origin_endpoint: _EndpointSpec
    sink_endpoint: _EndpointSpec
    costs_by_contrib: dict[Fraction, np.ndarray] = field(default_factory=dict)
    fold_by_contrib: dict[Fraction, tuple[dict[int | None, Fraction], dict[int | None, float], dict[tuple[int | None, int | None, Cell], float], list[int]]] = field(default_factory=dict)
    edge_footprints: dict[
        tuple[int, int, bool, bool],
        tuple[tuple[float, ...], int, tuple[frozenset[tuple[int, int, int]], ...]] | None,
    ] = field(default_factory=dict)


def _endpoint_spec(graph: ZetaGraph, origin: bool) -> _EndpointSpec:
    """
    Validate and extract static spatial footprint or terminal metadata for one endpoint.

    Parameters
    ------------
    - graph (ZetaGraph): flight graph owning endpoint geometry and protected terminals.
    - origin (bool): True to extract the origin endpoint, False for the destination endpoint.

    Return
    --------
    - output (_EndpointSpec): static spatial footprint and dwell durations for the endpoint.
    """
    fg, cfg = graph.fg, graph.cfg
    point, term = (
        (fg.request.origin, fg.origin_terminal)
        if origin
        else (fg.request.dest, fg.dest_terminal)
    )
    dwell_s = float(column_dwell_s(point, term, cfg, fg.levels[0]))
    hover_s = float(cfg.hover_time_s)
    if term is not None:
        _require(term.id in graph.protected, "unprotected_terminal")
        graph.row_index.cap(RowKey.term(term.id, 0))
        return _EndpointSpec(term.id, frozenset(), hover_s, dwell_s)
    radius = cfg.effective_hover_radius_m
    shape = CylinderSpec(
        cx=float(point[0]),
        cy=float(point[1]),
        radius=radius,
        z_lo=cfg.ground_level_m,
        z_hi=cfg.airspace_ceiling_m,
    )
    spatial = (
        get_footprint(shape, cfg)
        if graph.options.leg_cache
        else volume_spatial_cells(shape, cfg)
    )
    return _EndpointSpec(None, spatial, hover_s, dwell_s)


def _dp_options_key(graph: ZetaGraph) -> tuple[object, ...]:
    """
    Build a cache key covering every ZetaOptions and validator knob affecting DP topology.

    Parameters
    ------------
    - graph (ZetaGraph): flight graph whose search options and validator determine DP structure.

    Return
    --------
    - output (tuple[object, ...]): hashable key invalidating ``_EndpointDPStatic`` on option changes.
    """
    opt = graph.options
    return (
        graph.endpoint_validator is None,
        opt.connection_mode,
        opt.connection_radius_m,
        opt.forward_cruise,
        opt.turn_below_90,
        opt.arrival_snap_s,
        opt.speed_fraction,
        opt.leg_cache,
    )


def _cached_static_dp(graph: ZetaGraph) -> _EndpointDPStatic | None:
    """
    Return cached static DP topology for ``graph`` or re-raise a cached static decline reason.

    Parameters
    ------------
    - graph (ZetaGraph): flight graph owning ``_endpoint_dp_static``.

    Return
    --------
    - output (_EndpointDPStatic | None): cached static DP object on hit, or None on miss.
    """
    key = _dp_options_key(graph)
    cached_entry = getattr(graph, "_endpoint_dp_static", None)
    if isinstance(cached_entry, tuple) and len(cached_entry) == 2 and cached_entry[0] == key:
        payload = cached_entry[1]
        if isinstance(payload, str):
            raise _DeclineEndpointDP(payload)
        if isinstance(payload, _EndpointDPStatic):
            return payload
    return None


def _validate_static_dp_header(graph: ZetaGraph) -> None:
    """
    Validate graph-level Endpoint DP eligibility checks prior to building corridor topology.

    Parameters
    ------------
    - graph (ZetaGraph): flight graph owning endpoints, options, and turn classes.

    Return
    --------
    - output (None): raises ``_DeclineEndpointDP`` if any static prerequisite fails.
    """
    fg, cfg, options = graph.fg, graph.cfg, graph.options
    _require(
        graph.endpoint_validator is None and graph.turns is not None,
        "unsupported_graph_mode",
    )
    _require(len(fg.levels) == 1, "unsupported_levels")
    _require(
        (fg.origin_terminal is not None) or (fg.dest_terminal is not None),
        "unsupported_terminals",
    )
    _require(
        not (
            fg.origin_terminal is not None
            and fg.dest_terminal is not None
            and fg.origin_terminal.id == fg.dest_terminal.id
        ),
        "shared_origin_dest_terminal",
    )
    _require(bool(graph.origins) and bool(graph.destinations), "unsupported_endpoints")
    if fg.origin_terminal is None:
        _require(len(graph.origins) == 1 and graph.origins[0][0] is None, "unsupported_endpoints")
    if fg.dest_terminal is None:
        _require(len(graph.destinations) == 1 and graph.destinations[0][0] is None, "unsupported_endpoints")
    _require((cfg.dt_s, cfg.time_buffer_s) == (4, 4), "unsupported_dt_or_buffer")
    _require((options.arrival_snap_s, options.speed_fraction) == (1.0, 0.05), "unsupported_arrival_snap")
    _require(math.isfinite(graph.reference) and graph.reference > 0.0, "nonpositive_reference")
    _require(math.isfinite(graph.max_length) and 0.0 < graph.max_length < 2**16, "max_length_out_of_range")

    if fg.origin_terminal is not None:
        roots = [graph.point(cell) for _, cell, _ in graph.origins]
        min_exit = exit_radius(fg.origin_terminal, cfg)
        _require(
            all(math.dist(root[:2], fg.request.origin[:2]) >= min_exit for root in roots),
            "origin_inside_exit_radius",
        )
    if fg.dest_terminal is not None:
        dest_pts = [graph.point(cell) for _, cell in graph.destinations]
        min_dest_exit = exit_radius(fg.dest_terminal, cfg)
        _require(
            all(math.dist(pt[:2], fg.request.dest[:2]) >= min_dest_exit for pt in dest_pts),
            "dest_inside_exit_radius",
        )
    _require(
        all(graph.fold_length(oi, di) is not None for oi, _, _ in graph.origins for di, _ in graph.destinations),
        "fold_not_retained",
    )


def _get_static_dp(
    graph: ZetaGraph, deadline: float | None, *, header_validated: bool = False,
) -> _EndpointDPStatic:
    """
    Validate graph eligibility and reuse price-independent DP topology across LP rounds.

    Parameters
    ------------
    - graph (ZetaGraph): flight graph and exact reservation/timing authority.
    - deadline (float | None): monotonic cutoff shared with pricing.
    - header_validated (bool): True when caller already ran ``_validate_static_dp_header``.

    Return
    --------
    - output (_EndpointDPStatic): validated static DP topology, edge durations/lengths, and caches.
    """
    cached = _cached_static_dp(graph)
    if cached is not None:
        return cached
    key = _dp_options_key(graph)
    try:
        return _build_static_dp(graph, key, deadline, header_validated=header_validated)
    except _DeclineEndpointDP as exc:
        graph._endpoint_dp_static = (key, str(exc))  # type: ignore[attr-defined]
        raise


def _build_static_dp(
    graph: ZetaGraph,
    key: tuple[object, ...],
    deadline: float | None,
    *,
    header_validated: bool = False,
) -> _EndpointDPStatic:
    """Build and cache validated price-independent Endpoint DP topology for ``graph``."""
    fg, cfg, options = graph.fg, graph.cfg, graph.options
    if not header_validated:
        _validate_static_dp_header(graph)

    static = geometry(graph, None, deadline)
    if static is None:
        raise TimeoutError("Endpoint DP topology preparation exceeded the pricing deadline")
    cells, outgoing = static
    dist_err_info = distance_error(graph, cells, outgoing)
    _require(dist_err_info is not None, "unsupported_distance_guard")
    assert dist_err_info is not None
    distance_guard, edge_limit, _ = dist_err_info
    _require(edge_limit < 256, "edge_limit_exceeded")

    offsets = {offset: k for k, offset in enumerate(graph._offsets)}
    cell_ids = {cell: k for k, cell in enumerate(cells)}
    dest_entries_list: list[tuple[int | None, Cell, int]] = []
    for di, d_cell in graph.destinations:
        _require(d_cell in cell_ids, "unreachable_target_cell")
        dest_entries_list.append((di, d_cell, cell_ids[d_cell]))
    dest_entries = tuple(dest_entries_list)
    assert graph.turns is not None
    # Class 0 is unconstrained (roots/sinks); every cruise link produces a positive TurnClasses index 1..count-1.
    allowed = np.asarray(
        [[offset in choices for offset in offsets] for choices in graph.turns.allowed[1:]],
        dtype=np.bool_,
    )
    headings = np.asarray([graph.turns.classes[offset] - 1 for offset in offsets], dtype=np.int64)
    _require(allowed.shape[0] > 0 and bool(np.all(headings >= 0)), "invalid_turn_classes")
    targets = np.full((len(cells), len(offsets)), -1, dtype=np.int32)
    durations = np.zeros_like(targets)
    reverse: defaultdict[int, list[tuple[int, int, object]]] = defaultdict(list)
    # Deduplicate duration/length Fraction checks over a few dozen unique duration/length tuples
    # instead of repeating Fraction construction and scalar norms across ~90k–170k edges.
    step_ticks_by_durs: dict[tuple[float, ...], int] = {}
    metre_id_by_lengths: dict[tuple[float, ...], int] = {}
    unique_metres: list[Fraction] = []
    ratio_by_pair: dict[tuple[int, int], Fraction] = {}
    edge_sources_list: list[int] = []
    edge_js_list: list[int] = []
    edge_metre_id_list: list[int] = []
    edges_by_subcount: dict[int, tuple[list[int], list[int], list[tuple[float, ...]]]] = {}
    ratio_max = Fraction(0)
    min_subpart = math.inf
    saw_edge = False
    for source, edges in enumerate(outgoing):
        _check_deadline(deadline)
        x, y = cells[source]
        for edge in edges:
            saw_edge = True
            end = edge.target
            offset = (cells[end][0] - x, cells[end][1] - y)
            j = offsets[offset]
            durs = edge.durations
            step_ticks = step_ticks_by_durs.get(durs)
            if step_ticks is None:
                _require(len(durs) >= 1, "unexpected_edge_subparts")
                nominal = math.fsum(durs)
                step_ticks = round(nominal)
                _require(
                    step_ticks >= 1 and abs(nominal - step_ticks) < 0.5 - 1e-3,
                    "non_integer_edge_ticks",
                )
                _require(
                    nominal / (1.0 + options.speed_fraction) < step_ticks - 1e-3,
                    "speed_upper_margin",
                )
                _require(
                    nominal / (1.0 - options.speed_fraction) > step_ticks + 1e-3,
                    "speed_lower_margin",
                )
                step_ticks_by_durs[durs] = step_ticks
            lens = edge.lengths
            count = len(lens)
            m_id = metre_id_by_lengths.get(lens)
            if m_id is None:
                _require(count >= 1, "unexpected_edge_subparts")
                for l_val in lens:
                    if l_val < min_subpart:
                        min_subpart = l_val
                metres = sum(map(Fraction, lens))
                _require(metres > 0, "empty_corridor_edges")
                m_id = len(unique_metres)
                unique_metres.append(metres)
                metre_id_by_lengths[lens] = m_id
            pair_key = (step_ticks, m_id)
            ratio = ratio_by_pair.get(pair_key)
            if ratio is None:
                ratio = step_ticks / unique_metres[m_id]
                ratio_by_pair[pair_key] = ratio
            if ratio > ratio_max:
                ratio_max = ratio
            targets[source, j] = end
            durations[source, j] = step_ticks
            edge_sources_list.append(source)
            edge_js_list.append(j)
            edge_metre_id_list.append(m_id)
            reverse[end].append((source, j, edge))
            bucket = edges_by_subcount.get(count)
            if bucket is None:
                bucket = ([], [], [])
                edges_by_subcount[count] = bucket
            bucket[0].append(source)
            bucket[1].append(end)
            bucket[2].append(lens)

    if not saw_edge:
        min_subpart = 0.0
    _require(math.isfinite(min_subpart) and min_subpart > 0.0, "empty_corridor_edges")
    subpart_limit = max(2 * edge_limit, math.ceil((graph.max_length + 1e-7) / min_subpart))
    if edges_by_subcount:
        cell_xy = np.asarray([graph.point(c)[:2] for c in cells], dtype=np.float64)
        for count, (src_list, dst_list, len_list) in edges_by_subcount.items():
            _check_deadline(deadline)
            src_arr = np.asarray(src_list, dtype=np.int32)
            dst_arr = np.asarray(dst_list, dtype=np.int32)
            starts = cell_xy[src_arr]
            ends = cell_xy[dst_arr]
            deltas = ends - starts
            fracs = (np.arange(count + 1, dtype=np.float64) / float(count))[None, :, None]
            canonical_pts = starts[:, None, :] + fracs * deltas[:, None, :]
            _require(
                bool(
                    np.array_equal(canonical_pts[:, 0, :], starts)
                    and np.array_equal(canonical_pts[:, -1, :], ends)
                ),
                "noncanonical_edge_endpoints",
            )
            canonical_parts = np.linalg.norm(np.diff(canonical_pts, axis=1), axis=2)
            expected_lens = np.asarray(len_list, dtype=np.float64)
            _require(bool(np.array_equal(canonical_parts, expected_lens)), "noncanonical_edge_lengths")

    _require(ratio_max > 0, "empty_corridor_edges")
    _require(distance_guard > 2 * edge_limit * math.ulp(graph.max_length + 1e-7), "insufficient_distance_guard")

    # Compute exact static reverse minimum ticks to any destination node for goal-cone skipping.
    min_ticks_to_goal = np.full(len(cells), _INF_TICKS, dtype=np.int32)
    pq: list[tuple[int, int]] = []
    for _, _, dest_node in dest_entries:
        if min_ticks_to_goal[dest_node] > 0:
            min_ticks_to_goal[dest_node] = 0
            heapq.heappush(pq, (0, dest_node))
    while pq:
        d_cur, node = heapq.heappop(pq)
        if d_cur > int(min_ticks_to_goal[node]):
            continue
        for source, j, _ in reverse.get(node, ()):
            cand_t = d_cur + int(durations[source, j])
            if cand_t < int(min_ticks_to_goal[source]):
                min_ticks_to_goal[source] = cand_t
                heapq.heappush(pq, (cand_t, source))

    base_tick = (fg.base_step + fg.takeoff_steps[0] + min(steps for _, _, steps in graph.origins)) * 4
    minimum_root_dist = min(
        math.dist(graph.point(o_cell), graph.point(d_cell))
        for _, o_cell, _ in graph.origins
        for _, d_cell in graph.destinations
    )

    orig_fold_frac: dict[int | None, Fraction] = {}
    dest_fold_frac_list: list[Fraction] = []
    orig_xy = np.asarray(fg.request.origin, float)[:2]
    dest_xy = np.asarray(fg.request.dest, float)[:2]
    ref_dest_pt = np.asarray(graph.point(dest_entries[0][1]))
    ref_start_pt = np.asarray(graph.point(graph.origins[0][1]))
    for oi, start, _ in graph.origins:
        start_pt = np.asarray(graph.point(start))
        if fg.origin_terminal is None:
            o_dist = float(np.linalg.norm(np.asarray([start_pt[:2] - orig_xy]), axis=1)[0])
        else:
            folded_o = fold_corners_to_columns(
                [start_pt, ref_dest_pt], fg.request.origin, fg.request.dest,
                fg.origin_terminal, None, cfg,
            )
            _require(
                len(folded_o) == 3 and np.array_equal(folded_o[1], start_pt),
                "unexpected_endpoint_fold",
            )
            o_dist = float(np.linalg.norm(np.asarray([folded_o[0][:2] - start_pt[:2]]), axis=1)[0])
        orig_fold_frac[oi] = Fraction(o_dist)
    for _d_idx, (_di, goal_cell, _) in enumerate(dest_entries):
        goal_pt = np.asarray(graph.point(goal_cell))
        if fg.dest_terminal is None:
            d_dist = float(np.linalg.norm(np.asarray([dest_xy - goal_pt[:2]]), axis=1)[0])
        else:
            folded_d = fold_corners_to_columns(
                [ref_start_pt, goal_pt], fg.request.origin, fg.request.dest,
                None, fg.dest_terminal, cfg,
            )
            _require(
                len(folded_d) == 3 and np.array_equal(folded_d[1], goal_pt),
                "unexpected_endpoint_fold",
            )
            d_dist = float(np.linalg.norm(np.asarray([folded_d[2][:2] - goal_pt[:2]]), axis=1)[0])
        dest_fold_frac_list.append(Fraction(d_dist))
    if fg.origin_terminal is not None and fg.dest_terminal is not None:
        for _oi, start, _ in graph.origins:
            start_pt = np.asarray(graph.point(start))
            for _di, goal_cell, _ in dest_entries:
                goal_pt = np.asarray(graph.point(goal_cell))
                folded_both = fold_corners_to_columns(
                    [start_pt, goal_pt], fg.request.origin, fg.request.dest,
                    fg.origin_terminal, fg.dest_terminal, cfg,
                )
                expected_len = 4
                s_idx = 1
                _require(
                    len(folded_both) == expected_len
                    and np.array_equal(folded_both[s_idx], start_pt)
                    and np.array_equal(folded_both[s_idx + 1], goal_pt),
                    "unexpected_endpoint_fold",
                )

    origin_endpoint = _endpoint_spec(graph, origin=True)
    sink_endpoint = _endpoint_spec(graph, origin=False)
    _check_deadline(deadline)

    result = _EndpointDPStatic(
        cells=cells,
        outgoing=outgoing,
        cell_ids=cell_ids,
        dest_entries=dest_entries,
        allowed=allowed,
        headings=headings,
        targets=targets,
        durations=durations,
        unique_metres=tuple(unique_metres),
        edge_sources=np.asarray(edge_sources_list, dtype=np.int32),
        edge_js=np.asarray(edge_js_list, dtype=np.int32),
        edge_metre_ids=np.asarray(edge_metre_id_list, dtype=np.int32),
        reverse=dict(reverse),
        min_ticks_to_goal=min_ticks_to_goal,
        distance_guard=distance_guard,
        edge_limit=edge_limit,
        subpart_limit=subpart_limit,
        ratio_max=ratio_max,
        minimum_root_dist=minimum_root_dist,
        base_tick=base_tick,
        orig_fold_frac=orig_fold_frac,
        dest_fold_frac=tuple(dest_fold_frac_list),
        origin_endpoint=origin_endpoint,
        sink_endpoint=sink_endpoint,
    )
    graph._endpoint_dp_static = (key, result)  # type: ignore[attr-defined]
    return result


def _static_edge_footprints(
    graph: ZetaGraph,
    dp_static: _EndpointDPStatic,
    source: int,
    end: int,
    is_first: bool,
    is_last: bool,
) -> tuple[tuple[float, ...], int, tuple[frozenset[tuple[int, int, int]], ...]] | None:
    """
    Return cached durations, step ticks, and subpart spatial footprints for one DP directed link.

    Parameters
    ------------
    - graph (ZetaGraph): flight graph owning corridor geometry and wall checks.
    - dp_static (_EndpointDPStatic): static topology and persistent edge-footprint cache.
    - source (int): source DP node index.
    - end (int): target DP node index.
    - is_first (bool): whether this link starts a route at an origin lane.
    - is_last (bool): whether this link terminates a route at a destination lane.

    Return
    --------
    - output (tuple | None): ``(durations, step_ticks, footprints)`` or None if edge is forbidden.
    """
    key = (source, end, is_first, is_last)
    if key in dp_static.edge_footprints:
        return dp_static.edge_footprints[key]
    parts = graph.parts(dp_static.cells[source], dp_static.cells[end], is_first, is_last)
    if parts is None:
        dp_static.edge_footprints[key] = None
        return None
    ds = tuple(part.duration for part in parts)
    theoretical = next(edge for edge in dp_static.outgoing[source] if edge.target == end)
    _require(
        ds == theoretical.durations and tuple(part.length for part in parts) == theoretical.lengths,  # type: ignore[attr-defined]
        "suffix_part_geometry_mismatch",
    )
    use_leg_cache = graph.options.leg_cache
    cfg = graph.cfg
    footprints = []
    for part in parts:
        _require(isinstance(part.shape, BoxSpec), "unexpected_corridor_shape")
        footprints.append(
            get_footprint(part.shape, cfg) if use_leg_cache else volume_spatial_cells(part.shape, cfg)
        )
    step_ticks = round(math.fsum(ds))
    entry = (ds, step_ticks, tuple(footprints))
    dp_static.edge_footprints[key] = entry
    return entry


@dataclass(slots=True)
class SuffixTableBound:
    """
    Admissible completion-cost bound backed by the 1-leg Endpoint DP table over [tick, hex, heading].

    Subtracting live prefix row charges against ``suffix_keys`` on non-terminal states and against
    ``sink_keys`` on terminal destination states prevents double-counting shared 4D buffered rows
    across Link L-1, final Link L, and customer hover while retaining all non-overlapping charges.

    Attributes
    ------------
    - table (np.ndarray): int64 cost-to-go units of shape (ticks, n_cells, n_headings) for >=1 remaining link.
    - first_step_table (dict[int, np.ndarray]): int64 cost-to-go units per origin cell index for first=True roots.
    - sink_units (np.ndarray): int64 customer-hover reservation units of shape (ticks,) for terminal=True states.
    - suffix_keys (frozenset[RowKey]): positive rows charged anywhere in a final link or customer hover.
    - sink_keys (frozenset[RowKey]): positive rows charged anywhere in customer hover alone.
    - units (dict[RowKey, int]): exact-price downward-quantized integer weights at scale 2**-34.
    - lane_fold_m (dict[int | None, float]): downward-rounded folded base endpoint distances per origin lane.
    - cell_ids (dict[Cell, int]): mapping from waypoint cell (q, r) to DP node index.
    - base_tick (int): earliest 1-second integer clock index represented at tick 0.
    - ticks (int): number of 1-second ticks covered by table and sink_units.
    - last_departure (int): latest departure step covered by the DP horizon.
    - n_headings (int): number of turn-legality heading classes in table.
    - quantum (float): dyadic unit value 2**-34.
    - coeff_pos (float): downward-rounded air_weight / nominal_speed_mps multiplier for nonnegative delta_m.
    - coeff_neg (float): upward-rounded air_weight / nominal_speed_mps multiplier for negative delta_m.
    - reference (float): reference trajectory distance subtracted by the detour objective.
    - max_length (float): maximum admissible horizontal air path length for this flight.
    - rounding_guard (float): outward whole-route floating-point rounding allowance.
    - table_states (int): total entries in table (ticks * n_cells * n_headings).
    - pair_fold_m (dict[tuple[int | None, int | None, Cell], float]): exact downward-rounded
      endpoint fold distance per (origin_lane, dest_lane, goal_cell) context.
    """

    table: np.ndarray
    first_step_table: dict[int, np.ndarray]
    sink_units: np.ndarray
    suffix_keys: frozenset[RowKey]
    sink_keys: frozenset[RowKey]
    units: dict[RowKey, int]
    lane_fold_m: dict[int | None, float]
    cell_ids: dict[Cell, int]
    base_tick: int
    ticks: int
    last_departure: int
    n_headings: int
    quantum: float
    coeff_pos: float
    coeff_neg: float
    reference: float
    max_length: float
    rounding_guard: float
    table_states: int
    pair_fold_m: dict[tuple[int | None, int | None, Cell], float]
    _bound_ready: bool = False
    _suffix_row_prices: np.ndarray | None = None
    _sink_row_prices: np.ndarray | None = None
    _withheld_suffix_units: int = 0
    _withheld_sink_units: int = 0
    _negative: float = 0.0
    _combined_guard: float = 0.0

    def bind(
        self,
        rows: tuple[RowKey, ...],
        search_prices: Mapping[RowKey, float],
        negative: float,
        price_error: float,
        tol: float,
    ) -> None:
        """
        Pack search-vector row overlap arrays and price_snap withholding allowances for one search call.

        Parameters
        ------------
        - rows (tuple[RowKey, ...]): Zeta* _RowTable.rows ordering used by integer paid arrays.
        - search_prices (Mapping[RowKey, float]): active search prices (after price_snap if enabled).
        - negative (float): total negative search-price credit from prepare_price_floor.
        - price_error (float): floating-point summation guard from prepare_price_floor.
        - tol (float): Zeta* numerical tolerance subtracted from price floors.

        Return
        --------
        - output (None): populates packed lookup arrays on self in place.
        """
        scale = Fraction(self.quantum)
        self._suffix_row_prices = np.array(
            [max(0.0, float(search_prices.get(r, 0.0))) if r in self.suffix_keys else 0.0 for r in rows],
            dtype=np.float64,
        )
        self._sink_row_prices = np.array(
            [max(0.0, float(search_prices.get(r, 0.0))) if r in self.sink_keys else 0.0 for r in rows],
            dtype=np.float64,
        )
        # Deduct any sub-epsilon exact units withheld from search_prices by price_snap so floors
        # remain admissible in Zeta*'s snapped search space as well as at full prices.
        self._withheld_suffix_units = sum(
            max(0, self.units.get(r, 0) - int(Fraction(max(0.0, float(search_prices.get(r, 0.0)))) // scale))
            for r in self.suffix_keys
        )
        self._withheld_sink_units = sum(
            max(0, self.units.get(r, 0) - int(Fraction(max(0.0, float(search_prices.get(r, 0.0)))) // scale))
            for r in self.sink_keys
        )
        self._negative = float(negative)
        self._combined_guard = math.nextafter(
            math.nextafter(self.rounding_guard + float(price_error), math.inf) + float(tol),
            math.inf,
        )
        self._bound_ready = True

    def floor_ids(
        self,
        cell: Cell,
        context_tuple: tuple[int, int | None, int | None, Cell, float, float | None],
        stamp: float,
        length: float,
        positive_paid: float,
        paid: np.ndarray,
        terminal: bool,
        first: bool,
        heading: int,
    ) -> float:
        """
        Evaluate a conservative completion-cost lower bound for one Zeta* prefix state.

        Parameters
        ------------
        - cell (Cell): current waypoint hex coordinates.
        - context_tuple (tuple): Zeta* context (departure_step, oi, di, goal, ground_cost, fold_m).
        - stamp (float): exact arrival timestamp at cell in seconds.
        - length (float): sequentially accumulated horizontal path length in metres.
        - positive_paid (float): accumulated positive search-price subtotal across all seen prefix rows.
        - paid (np.ndarray): sorted unique integer row IDs currently live (unexpired) on this prefix.
        - terminal (bool): True when the final link to goal has already been traversed.
        - first (bool): True at an unexpanded root before the first cruise link.
        - heading (int): incoming TurnClasses index (0 at roots and terminal sinks).

        Return
        --------
        - output (float): admissible completion floor in search-price objective units, or -inf if outside scope.
        """
        if not self._bound_ready:
            raise RuntimeError("SuffixTableBound.bind() must be called before floor_ids()")
        dep, oi, di, goal, ground, fold_m = context_tuple
        lane_fold = self.lane_fold_m.get(oi)
        exact_fold = self.pair_fold_m.get((oi, di, goal))
        if exact_fold is None or lane_fold is None or fold_m is None or dep > self.last_departure:
            return -math.inf
        if not (math.isfinite(stamp) and math.isfinite(length) and math.isfinite(positive_paid)):
            return -math.inf
        rounded_stamp = round(stamp)
        if abs(stamp - rounded_stamp) > 1e-9:
            return -math.inf
        tick = int(rounded_stamp) - self.base_tick
        if tick < 0 or tick >= self.ticks:
            return -math.inf

        if terminal:
            if cell != goal:
                return -math.inf
            raw_units = int(self.sink_units[tick])
            withheld = self._withheld_sink_units
            row_prices = self._sink_row_prices
            active_fold = exact_fold
        else:
            dp_node = self.cell_ids.get(cell)
            if dp_node is None:
                return -math.inf
            if first:
                first_arr = self.first_step_table.get(dp_node)
                raw_units = int(first_arr[tick]) if first_arr is not None else int(self.table[tick, dp_node].min())
            else:
                dp_heading = heading - 1
                if dp_heading < 0 or dp_heading >= self.n_headings:
                    return -math.inf
                raw_units = int(self.table[tick, dp_node, dp_heading])
            withheld = self._withheld_suffix_units
            row_prices = self._suffix_row_prices
            active_fold = lane_fold

        if raw_units >= INF:
            return math.inf if length <= self.max_length + 1e-7 else -math.inf

        eff_units = raw_units - withheld if raw_units > withheld else 0
        if row_prices is None:
            return -math.inf
        n_paid = int(paid.shape[0])
        if n_paid == 0:
            interior_positive = positive_paid if positive_paid > 0.0 else 0.0
        else:
            ov = float(row_prices[paid].sum())
            if ov <= 0.0:
                interior_positive = positive_paid if positive_paid > 0.0 else 0.0
            else:
                # Upper-bound floating-point sum of live suffix-overlapping rows so subtraction rounds down.
                ov_up = ov + (n_paid + 2) * math.ulp(ov)
                interior_positive = (
                    max(0.0, math.nextafter(positive_paid - ov_up, -math.inf))
                    if positive_paid > ov_up
                    else 0.0
                )

        s1 = math.nextafter(length + active_fold, -math.inf)
        delta_m = math.nextafter(s1 - self.reference, -math.inf)
        coeff = self.coeff_pos if delta_m >= 0.0 else self.coeff_neg
        air_offset = math.nextafter(coeff * delta_m, -math.inf)
        rem_value = math.nextafter(eff_units * self.quantum, -math.inf)

        total = math.nextafter(ground + air_offset, -math.inf)
        total = math.nextafter(total + rem_value, -math.inf)
        total = math.nextafter(total + interior_positive, -math.inf)
        total = math.nextafter(total + self._negative, -math.inf)
        total = math.nextafter(total - self._combined_guard, -math.inf)
        return total if math.isfinite(total) else -math.inf


@dataclass(frozen=True, slots=True)
class EndpointDPOutcome:
    """
    Whole-domain exact-price certificate, witness route, and 1-leg table from the Endpoint DP check.

    Attributes
    ------------
    - route (Route | None): canonical full-volume witness route reconstructed from the best DP stage.
    - cost_floor (float): outward-rounded exact-price cost lower bound across all feasible routes, or -inf.
    - upper_gain (float): outward-rounded reduced-cost upper bound (target_cost - cost_floor), or inf.
    - suffix_bound (SuffixTableBound | None): 1-leg suffix table for re-ordering Zeta* on fallback.
    - table_states (int): total [tick, hex, heading] entries allocated across executed DP stages.
    - elapsed_s (float): wall seconds spent inside the Endpoint DP check.
    - two_end_used (bool): whether adaptive 2-end refinement (first 2 + last 2 links) was executed.
    - declined_reason (str | None): eligibility guard or deadline reason if the DP check declined.
    """

    route: Route | None
    cost_floor: float
    upper_gain: float
    suffix_bound: SuffixTableBound | None
    table_states: int
    elapsed_s: float
    two_end_used: bool = False
    declined_reason: str | None = None


def _endpoint_row_union(graph: ZetaGraph, route: Route) -> set[RowKey]:
    """Collect all reservation rows covered by takeoff, first two links, and last two links plus customer hover."""
    intent = graph.intent(route)
    path = route.cell_path
    first_two_parts = [graph.parts(a, b, i == 0, False) for i, (a, b) in enumerate(zip(path[:2], path[1:3]))]
    last_pairs = list(zip(path[-3:-1], path[-2:]))
    last_two_parts = [graph.parts(a, b, False, i + 1 == len(last_pairs)) for i, (a, b) in enumerate(last_pairs)]
    if any(parts is None for parts in (*first_two_parts, *last_two_parts)):
        return set()
    first_two = sum(len(parts) for parts in first_two_parts if parts is not None)
    last_two = sum(len(parts) for parts in last_two_parts if parts is not None)
    endpoint_volumes = (*intent.volumes[: 1 + first_two], *intent.volumes[-(last_two + 1) :])
    return set().union(*(graph.rows(vol) for vol in endpoint_volumes))


def _certificates_with_handoff(
    graph: ZetaGraph,
    prices: Mapping[RowKey, float],
    model: CostModel,
    margin: float,
    forbidden_rows: AbstractSet[RowKey],
    suffix_depths: tuple[int, ...],
    *,
    deadline: float | None = None,
    max_table_states: int | None = None,
    prefix_schedule: tuple[int, ...] | None = None,
    retain_bound: bool = True,
) -> Iterator[tuple[dict[str, object], Route | None, SuffixTableBound | None]]:
    """
    Run the 1-leg (and optional 2-end) Endpoint DP while optionally capturing the 1-leg SuffixTableBound.

    Parameters
    ------------
    - graph (ZetaGraph): flight graph and exact reservation/timing authority.
    - prices (Mapping[RowKey, float]): full frozen dual vector.
    - model (CostModel): physical cost weights.
    - margin (float): target cost threshold (e.g., M - pi_f).
    - forbidden_rows (AbstractSet[RowKey]): hard-excluded capacity rows (supported only when empty).
    - suffix_depths (tuple[int, ...]): sequence of suffix link counts, starting with 1.
    - deadline (float | None): monotonic cutoff shared with pricing.
    - max_table_states (int | None): dense table state ceiling per stage.
    - prefix_schedule (tuple[int, ...] | None): matching prefix link counts per stage.
    - retain_bound (bool): whether to materialize and retain the 1-leg SuffixTableBound.

    Return
    --------
    - output (Iterator[tuple[dict[str, object], Route | None, SuffixTableBound | None]]): setup metadata
      followed by per-stage certificates, canonical witness routes, and the 1-leg SuffixTableBound.
    """
    started = time.perf_counter()
    fg, cfg, options = graph.fg, graph.cfg, graph.options
    flight = fg.request.flight_id
    _check_deadline(deadline)

    _require(math.isfinite(model.ground_weight) and model.ground_weight > 0.0, "nonpositive_ground_weight")
    _require(math.isfinite(model.air_weight) and model.air_weight > 0.0, "nonpositive_air_weight")
    _require(math.isfinite(cfg.nominal_speed_mps) and cfg.nominal_speed_mps > 0.0, "invalid_nominal_speed")
    _require(not forbidden_rows, "forbidden_rows_nonempty")
    _require(all(math.isfinite(p) and p >= 0.0 for p in prices.values()), "negative_or_nonfinite_prices")
    _require(math.isfinite(margin) and 0.0 <= margin < 2**16, "margin_out_of_range")
    _require(
        bool(suffix_depths) and suffix_depths[0] == 1 and all(1 <= d <= 4 for d in suffix_depths),
        "invalid_suffix_depths",
    )

    # Any departure past last_departure incurs a ground-delay cost exceeding margin on its own.
    ground_step_cost = 4.0 * float(model.ground_weight)
    last_departure = min(
        fg.latest_departure_step,
        fg.base_step + math.floor((margin + 1.0) / ground_step_cost),
    )
    while (
        last_departure < fg.latest_departure_step
        and ground_step_cost * (last_departure + 1 - fg.base_step) <= margin
    ):
        last_departure += 1
    late_floor = (
        math.nextafter(ground_step_cost * (last_departure + 1 - fg.base_step), -math.inf)
        if last_departure < fg.latest_departure_step
        else math.inf
    )

    header_validated = False
    if max_table_states is not None and graph._cells is not None and _cached_static_dp(graph) is None:
        key = _dp_options_key(graph)
        try:
            _validate_static_dp_header(graph)
        except _DeclineEndpointDP as exc:
            graph._endpoint_dp_static = (key, str(exc))  # type: ignore[attr-defined]
            raise
        header_validated = True
        assert graph.turns is not None
        min_orig_steps = min(steps for _, _, steps in graph.origins)
        max_orig_steps = max(steps for _, _, steps in graph.origins)
        min_root_span = (last_departure - fg.base_step + max_orig_steps - min_orig_steps) * 4
        # Soundness relies on speed_upper_margin: every surviving edge satisfies
        # step_ticks > nominal / (1 + speed_fraction) >= metres / ((1 + speed_fraction) * v).
        min_cruise_ticks = math.ceil(
            (graph.max_length + 1e-7) / ((1.0 + options.speed_fraction) * cfg.nominal_speed_mps)
        )
        min_ticks_est = min_root_span + min_cruise_ticks + 1
        if min_ticks_est * len(graph._cells) * (len(graph.turns.allowed) - 1) > max_table_states:
            _require(False, "table_states_exceeded")

    dp_static = _get_static_dp(graph, deadline, header_validated=header_validated)

    contribution = Fraction(model.air_weight) / Fraction(cfg.nominal_speed_mps)
    coeff_f = float(contribution)
    coeff_pos = math.nextafter(coeff_f, -math.inf) if Fraction(coeff_f) > contribution else coeff_f
    coeff_neg = math.nextafter(coeff_f, math.inf) if Fraction(coeff_f) < contribution else coeff_f

    quantum = 2.0**-34
    scale = Fraction(quantum)
    units = {row: int(Fraction(price) // scale) for row, price in prices.items() if price > 0.0}
    positive_keys = frozenset(row for row, value in units.items() if value)
    _require(sum(units.values()) * quantum + 20_000.0 < (2**52) * quantum, "unit_sum_overflow")

    # Index active positive rows once by spatial cell or terminal id for fast slice filtering.
    priced_by_space: dict[tuple[int, int, int], dict[int, RowKey]] = defaultdict(dict)
    priced_by_term: dict[Hashable, dict[int, RowKey]] = defaultdict(dict)
    for row in positive_keys:
        if row[0] == "cell":
            priced_by_space[(row[1], row[2], row[3])][row[4]] = row
        elif row[0] == "term":
            priced_by_term[row[1]][row[2]] = row
        else:
            _require(False, "unsupported_row_kind")

    base_tick = dp_static.base_tick
    last_root = (last_departure + fg.takeoff_steps[0] + max(steps for _, _, steps in graph.origins)) * 4
    cells = dp_static.cells
    cell_ids = dp_static.cell_ids
    dest_entries = dp_static.dest_entries
    allowed = dp_static.allowed
    headings = dp_static.headings
    targets = dp_static.targets
    durations = dp_static.durations
    reverse = dp_static.reverse
    min_ticks_to_goal = dp_static.min_ticks_to_goal
    distance_guard = dp_static.distance_guard
    edge_limit = dp_static.edge_limit
    subpart_limit = dp_static.subpart_limit
    ratio_max = dp_static.ratio_max
    minimum_root_dist = dp_static.minimum_root_dist

    arithmetic_scale = 2.0**18
    rounding_guard = math.nextafter(
        float(contribution) * (subpart_limit + 2) * math.ulp(arithmetic_scale)
        + 64 * math.ulp(arithmetic_scale),
        math.inf,
    )
    _require(
        max(1.0, float(contribution)) * (graph.max_length + 2.0 * options.connection_radius_m)
        < arithmetic_scale / 4.0,
        "air_scale_overflow",
    )
    max_ground_cost = ground_step_cost * max(0, last_departure - fg.base_step)
    _require(
        math.fsum(prices.values()) + margin + max_ground_cost + graph.max_length < arithmetic_scale / 2.0,
        "total_scale_overflow",
    )

    costs = dp_static.costs_by_contrib.get(contribution)
    if costs is None:
        costs = np.zeros(targets.shape, dtype=np.int64)
        if dp_static.edge_sources.size:
            unit_vals = np.fromiter(
                (int(contribution * m // scale) for m in dp_static.unique_metres),
                dtype=np.int64,
                count=len(dp_static.unique_metres),
            )
            costs[dp_static.edge_sources, dp_static.edge_js] = unit_vals[dp_static.edge_metre_ids]
        dp_static.costs_by_contrib[contribution] = costs

    budget = Fraction(graph.max_length + 1e-7) + Fraction(distance_guard)
    horizon = last_root + math.ceil(budget * ratio_max)
    _require(0 < base_tick <= horizon < 2**13, "clock_horizon_out_of_range")
    ticks = horizon - base_tick + 1
    table_states = ticks * len(cells) * int(allowed.shape[0])
    _require(max_table_states is None or table_states <= max_table_states, "table_states_exceeded")

    yield (
        dict(
            flight=flight,
            nodes=len(cells),
            ticks=ticks,
            root_first=fg.base_step,
            root_last=last_departure,
            late_floor=late_floor,
            rounding_guard=rounding_guard,
            edge_limit=edge_limit,
            horizon=horizon,
            quantum=quantum,
            margin=margin,
            table_states=table_states,
            setup_s=time.perf_counter() - started,
        ),
        None,
        None,
    )

    prefixes = (0,) * len(suffix_depths) if prefix_schedule is None else prefix_schedule
    _require(
        len(prefixes) == len(suffix_depths) and all(p in (0, 1, 2, 3) for p in prefixes),
        "invalid_prefix_schedule",
    )
    # Match ZetaGraph's +1e-8/+1e-7 edge-connection slack so no legal 1-link (or <=k-link) route slips inside the DP's >=2-link envelope.
    edge_radius = options.connection_radius_m + 1e-7
    _require(minimum_root_dist > suffix_depths[0] * edge_radius, "route_too_short")

    cached_fold = dp_static.fold_by_contrib.get(contribution)
    if cached_fold is None:
        endpoint_lengths: dict[int | None, Fraction] = {}
        lane_fold_m: dict[int | None, float] = {}
        pair_fold_m: dict[tuple[int | None, int | None, Cell], float] = {}
        dest_fold_delta_units: list[int] = []
        min_dest_fold_frac = min(dp_static.dest_fold_frac)
        for oi, _, _ in graph.origins:
            base_frac = dp_static.orig_fold_frac[oi] + min_dest_fold_frac
            endpoint_lengths[oi] = base_frac
            base_f = float(base_frac)
            lane_fold_m[oi] = math.nextafter(base_f, -math.inf) if Fraction(base_f) > base_frac else base_f
        for d_idx, (di, goal_cell, _) in enumerate(dest_entries):
            dest_frac = dp_static.dest_fold_frac[d_idx]
            dest_fold_delta_units.append(
                int((contribution * (dest_frac - min_dest_fold_frac)) // scale)
            )
            for oi, _, _ in graph.origins:
                pair_frac = dp_static.orig_fold_frac[oi] + dest_frac
                pf = float(pair_frac)
                pair_fold_m[(oi, di, goal_cell)] = (
                    math.nextafter(pf, -math.inf) if Fraction(pf) > pair_frac else pf
                )
        cached_fold = (endpoint_lengths, lane_fold_m, pair_fold_m, dest_fold_delta_units)
        dp_static.fold_by_contrib[contribution] = cached_fold
    endpoint_lengths, lane_fold_m, pair_fold_m, dest_fold_delta_units = cached_fold

    suffix_keys_acc: set[RowKey] = set()
    sink_keys_acc: set[RowKey] = set()
    empty_series: list[frozenset[RowKey]] = [_EMPTY_FROZENSET] * ticks
    ds_windows_cache: dict[tuple[float, ...], list[tuple[tuple[int, int], ...]]] = {}
    claim_series_cache: dict[tuple[int, int, bool], list[frozenset[RowKey]] | None] = {}

    def ds_windows(ds: tuple[float, ...], step_ticks: int) -> list[tuple[tuple[int, int], ...]]:
        """Compute and validate subpart reservation period windows per integer clock once per ds."""
        cached_w = ds_windows_cache.get(ds)
        if cached_w is not None:
            return cached_w
        persistent_timing = options.persistent_timing_cache
        snap_s = options.arrival_snap_s
        speed_frac = options.speed_fraction
        dt_f = float(cfg.dt_s)
        buf_f = float(cfg.time_buffer_s)
        windows: list[tuple[tuple[int, int], ...]] = []
        for clock in range(base_tick, horizon + 1):
            _check_deadline(deadline)
            if persistent_timing:
                ends, firsts, stops = get_timing(float(clock), ds, snap_s, speed_frac, dt_f, buf_f)
                _require(float(ends[-1]) == clock + step_ticks, "suffix_clock_drift")
                windows.append(tuple((int(a), int(b)) for a, b in zip(firsts, stops, strict=True)))
            else:
                stamp = float(clock)
                part_wins = []
                for arrival in edge_end_times(stamp, ds, snap_s, speed_frac):
                    periods = terminal_claim_steps(stamp - buf_f, arrival + buf_f, cfg)
                    part_wins.append((periods.start, periods.stop))
                    stamp = arrival
                _require(stamp == clock + step_ticks, "suffix_clock_drift")
                windows.append(tuple(part_wins))
        ds_windows_cache[ds] = windows
        return windows

    def claim_series(source: int, end: int, is_last: bool) -> list[frozenset[RowKey]] | None:
        """Return every exact positive row claimed by one suffix edge at each integer tick."""
        key = (source, end, is_last)
        if key in claim_series_cache:
            return claim_series_cache[key]
        _check_deadline(deadline)
        static_edge = _static_edge_footprints(graph, dp_static, source, end, False, is_last)
        if static_edge is None:
            claim_series_cache[key] = None
            return None
        ds, step_ticks, footprints = static_edge
        windows = ds_windows(ds, step_ticks)
        part_maps = tuple(
            tuple(priced_by_space[sp] for sp in fp if sp in priced_by_space)
            for fp in footprints
        )
        if not any(part_maps):
            claim_series_cache[key] = empty_series
            return empty_series
        active_parts = tuple((idx, maps) for idx, maps in enumerate(part_maps) if maps)
        result: list[frozenset[RowKey]] = []
        for win_row in windows:
            rows: set[RowKey] = set()
            for part_idx, maps in active_parts:
                first_step, stop_step = win_row[part_idx]
                for step_idx in range(first_step, stop_step):
                    for step_map in maps:
                        hit = step_map.get(step_idx)
                        if hit is not None:
                            rows.add(hit)
            frozen = frozenset(rows) if rows else _EMPTY_FROZENSET
            result.append(frozen)
            if frozen:
                suffix_keys_acc.update(frozen)
        claim_series_cache[key] = result
        return result

    sink_spec = dp_static.sink_endpoint
    if sink_spec.term_id is not None:
        sink_term_map = priced_by_term.get(sink_spec.term_id)
        sink_cell_maps: tuple[dict[int, RowKey], ...] = ()
    else:
        sink_term_map = None
        sink_cell_maps = tuple(
            priced_by_space[sp] for sp in sink_spec.spatial_cells if sp in priced_by_space
        )
    if (sink_spec.term_id is not None and not sink_term_map) or (
        sink_spec.term_id is None and not sink_cell_maps
    ):
        sink_rows = empty_series
        sink_units = np.zeros(ticks, dtype=np.int64)
    else:
        sink_rows = []
        sink_hover_s = sink_spec.hover_s
        sink_dwell_s = sink_spec.dwell_s
        for clock in range(base_tick, horizon + 1):
            _check_deadline(deadline)
            t0 = float(clock)
            t1 = t0 + sink_hover_s + sink_dwell_s
            periods = terminal_claim_steps(t0, t1, cfg)
            if sink_term_map is not None:
                s_rows = frozenset(
                    hit for s in periods if (hit := sink_term_map.get(s)) is not None
                )
            else:
                rows_set: set[RowKey] = set()
                for s in periods:
                    for step_map in sink_cell_maps:
                        hit = step_map.get(s)
                        if hit is not None:
                            rows_set.add(hit)
                s_rows = frozenset(rows_set) if rows_set else _EMPTY_FROZENSET
            sink_rows.append(s_rows)
            if s_rows:
                sink_keys_acc.update(s_rows)
                suffix_keys_acc.update(s_rows)
        sink_units = np.asarray(
            [sum(units[r] for r in rows) if rows else 0 for rows in sink_rows],
            dtype=np.int64,
        )

    def sequences(
        length: int, end: int, next_offset: int | None = None,
    ) -> Iterator[tuple[tuple[int, int, int, object, bool], ...]]:
        """Enumerate legal final edge sequences backward, enforcing interior turn classes."""
        if length == 0:
            yield ()
            return
        is_last = next_offset is None
        for source, j, edge in reverse.get(end, ()):
            if next_offset is not None and not allowed[headings[j], next_offset]:
                continue
            if claim_series(source, end, is_last) is None:
                continue
            for tail in sequences(length - 1, source, j):
                yield (*tail, (source, end, j, edge, is_last))

    captured_bound: SuffixTableBound | None = None
    table: np.ndarray | None = None
    active: np.ndarray | None = None
    ground_weight_frac = Fraction(model.ground_weight)

    orig_spec = dp_static.origin_endpoint
    if orig_spec.term_id is not None:
        orig_term_map = priced_by_term.get(orig_spec.term_id)
        orig_cell_maps: tuple[dict[int, RowKey], ...] = ()
    else:
        orig_term_map = None
        orig_cell_maps = tuple(
            priced_by_space[sp] for sp in orig_spec.spatial_cells if sp in priced_by_space
        )
    orig_has_prices = (
        bool(orig_term_map) if orig_spec.term_id is not None else bool(orig_cell_maps)
    )
    orig_hover_s = orig_spec.hover_s
    orig_dwell_s = orig_spec.dwell_s

    for suffix_links, prefix_links in zip(suffix_depths, prefixes, strict=True):
        _check_deadline(deadline)
        if suffix_links > 1 or prefix_links > 0:
            _require(
                minimum_root_dist > (suffix_links + max(1, prefix_links)) * edge_radius,
                "route_too_short_for_refinement",
            )
        begin = time.perf_counter()
        if table is None or captured_bound is not None:
            table = np.full((ticks, len(cells), allowed.shape[0]), INF, dtype=np.int64)
            active = np.zeros((ticks, len(cells)), dtype=np.uint8)
        else:
            table.fill(INF)
            assert active is not None
            active.fill(0)
        count = 0
        suffix_catalog: defaultdict[
            int, list[tuple[int, tuple[tuple[int, int, int, object, bool], ...]]]
        ] = defaultdict(list)
        for d_idx, (_di, _goal_cell, dest_node) in enumerate(dest_entries):
            dest_delta = dest_fold_delta_units[d_idx]
            for sequence in sequences(suffix_links, dest_node):
                count += 1
                src, _, j, _, _ = sequence[0]
                seed_headings = np.flatnonzero(allowed[:, j])
                suffix_catalog[src].append((d_idx, sequence))
                elapsed = 0
                arrays: list[tuple[int, list[frozenset[RowKey]]]] = []
                suffix_cost = dest_delta
                for source, end, edge_j, _edge, is_last in sequence:
                    series = claim_series(source, end, is_last)
                    _require(series is not None, "missing_suffix_series")
                    assert series is not None
                    arrays.append((elapsed, series))
                    elapsed += int(durations[source, edge_j])
                    suffix_cost += int(costs[source, edge_j])
                if elapsed >= ticks:
                    continue
                if all(series is empty_series for _, series in arrays) and sink_rows is empty_series:
                    values = np.full(ticks - elapsed, suffix_cost, dtype=np.int64)
                else:
                    values = np.asarray([
                        suffix_cost + sum(
                            units[r] for r in sink_rows[tick + elapsed].union(
                                *(series[tick + offset] for offset, series in arrays),
                            )
                        )
                        for tick in range(ticks - elapsed)
                    ], dtype=np.int64)
                for heading in seed_headings:
                    current = table[: len(values), src, heading]
                    np.minimum(current, values, out=current)
                active[: len(values), src] = 1
        propagate(table, active, min_ticks_to_goal, targets, durations, costs, headings, allowed)

        if retain_bound and suffix_links == 1 and captured_bound is None:
            first_step_table: dict[int, np.ndarray] = {}
            for _, origin_cell, _ in graph.origins:
                src_idx = cell_ids[origin_cell]
                if src_idx in first_step_table:
                    continue
                arr = np.full(ticks, INF, dtype=np.int64)
                for j_idx, tgt in enumerate(targets[src_idx]):
                    if tgt < 0 or _static_edge_footprints(graph, dp_static, src_idx, int(tgt), True, False) is None:
                        continue
                    dur = int(durations[src_idx, j_idx])
                    if dur >= ticks:
                        continue
                    cand = int(costs[src_idx, j_idx]) + table[dur:, int(tgt), int(headings[j_idx])]
                    np.minimum(arr[: ticks - dur], cand, out=arr[: ticks - dur])
                first_step_table[src_idx] = arr
            captured_bound = SuffixTableBound(
                table=table,
                first_step_table=first_step_table,
                sink_units=sink_units,
                suffix_keys=frozenset(suffix_keys_acc),
                sink_keys=frozenset(sink_keys_acc),
                units=units,
                lane_fold_m=lane_fold_m,
                cell_ids=cell_ids,
                base_tick=base_tick,
                ticks=ticks,
                last_departure=last_departure,
                n_headings=int(allowed.shape[0]),
                quantum=quantum,
                coeff_pos=coeff_pos,
                coeff_neg=coeff_neg,
                reference=float(graph.reference),
                max_length=float(graph.max_length),
                rounding_guard=rounding_guard,
                table_states=table_states,
                pair_fold_m=pair_fold_m,
            )

        stage_suffix_keys = frozenset(suffix_keys_acc)
        prefix_rows_cache: dict[tuple[int, int, int, int, bool], frozenset[RowKey] | None] = {}

        def prefix_rows(source: int, edge: int, target: int, tick: int, first: bool) -> frozenset[RowKey] | None:
            """Price exact source-role volumes outside every row the active stage's suffix could charge."""
            p_key = (source, edge, target, tick, first)
            if p_key in prefix_rows_cache:
                return prefix_rows_cache[p_key]
            static_edge = _static_edge_footprints(graph, dp_static, source, target, first, False)
            if static_edge is None:
                prefix_rows_cache[p_key] = None
                return None
            ds, step_ticks, footprints = static_edge
            _require(step_ticks == int(durations[source, edge]), "prefix_clock_drift")
            win_row = ds_windows(ds, step_ticks)[tick]
            rows: set[RowKey] = set()
            for part_idx, fp in enumerate(footprints):
                first_step, stop_step = win_row[part_idx]
                for sp in fp:
                    step_map = priced_by_space.get(sp)
                    if step_map is None:
                        continue
                    for step_idx in range(first_step, stop_step):
                        hit = step_map.get(step_idx)
                        if hit is not None and hit not in stage_suffix_keys:
                            rows.add(hit)
            res = frozenset(rows) if rows else _EMPTY_FROZENSET
            prefix_rows_cache[p_key] = res
            return res

        def best_prefix(
            source: int,
            tick: int,
            heading: int | None,
            remaining: int,
            charged: frozenset[RowKey],
            physical: int,
            best: int,
            path: tuple[int, ...],
        ) -> tuple[int, tuple[tuple[int, ...], int, int, frozenset[RowKey]] | None]:
            """
            Search initial cruise links with branch-and-bound against the reverse suffix table.

            Parameters
            ------------
            - source (int): current DP cell index.
            - tick (int): 0-based clock offset from base_tick at source.
            - heading (int | None): incoming 0-based turn-class index, or None at takeoff root.
            - remaining (int): remaining prefix links to expand (>= 1).
            - charged (frozenset[RowKey]): non-suffix positive rows accumulated along this prefix.
            - physical (int): quantized physical air cost accumulated along this prefix.
            - best (int): active branch-and-bound upper cutoff in integer units.
            - path (tuple[int, ...]): DP cell indices visited from the takeoff root through source.

            Return
            --------
            - output (tuple[int, tuple | None]): tightest quantized root cost and winning prefix tuple.
            """
            selected = None
            for j, target in enumerate(targets[source]):
                if target < 0 or (heading is not None and not allowed[heading, j]):
                    continue
                nt = int(tick + durations[source, j])
                if nt >= ticks:
                    continue
                spent = int(costs[source, j]) + physical
                lower = spent + int(table[nt, target, headings[j]])
                if lower >= best:
                    continue
                if _static_edge_footprints(graph, dp_static, source, int(target), heading is None, False) is None:
                    continue
                paid = charged
                if prefix_links:
                    p_rows = prefix_rows(source, j, target, tick, heading is None)
                    _require(p_rows is not None, "missing_prefix_rows")
                    assert p_rows is not None
                    if p_rows:
                        paid = charged.union(p_rows)
                optimistic = lower + sum(units[r] for r in paid)
                if optimistic >= best:
                    continue
                next_path = (*path, int(target))
                if remaining == 1:
                    selected = (next_path, nt, int(headings[j]), paid)
                    best = optimistic
                else:
                    value, found = best_prefix(
                        int(target), nt, int(headings[j]), remaining - 1, paid, spent, best, next_path,
                    )
                    if found is not None:
                        best, selected = value, found
            return best, selected

        best_total = INF
        root_floor = math.inf
        root: tuple[int, int | None] | None = None
        legal_roots = 0
        winning_first: tuple[tuple[int, ...], int, int, frozenset[RowKey]] | None = None
        for departure in range(fg.base_step, last_departure + 1):
            _check_deadline(deadline)
            ground_steps = (departure - fg.base_step) * 4
            if not orig_has_prices:
                origin_pos = _EMPTY_FROZENSET
            else:
                t0_orig = departure * 4.0
                periods = terminal_claim_steps(t0_orig, t0_orig + orig_hover_s + orig_dwell_s, cfg)
                o_set: set[RowKey] = set()
                if orig_term_map is not None:
                    for s in periods:
                        hit = orig_term_map.get(s)
                        if hit is not None and hit not in stage_suffix_keys:
                            o_set.add(hit)
                else:
                    for s in periods:
                        for step_map in orig_cell_maps:
                            hit = step_map.get(s)
                            if hit is not None and hit not in stage_suffix_keys:
                                o_set.add(hit)
                origin_pos = frozenset(o_set) if o_set else _EMPTY_FROZENSET
            origin_phys = 0
            for lane, cell, lane_steps in graph.origins:
                start_clock = (departure + fg.takeoff_steps[0] + lane_steps) * 4
                correction = int(
                    (
                        ground_weight_frac * ground_steps
                        + contribution * (endpoint_lengths[lane] - Fraction(graph.reference))
                    )
                    // scale
                )
                source = cell_ids[cell]
                best, first_sel = best_prefix(
                    source,
                    start_clock - base_tick,
                    None,
                    max(1, prefix_links),
                    origin_pos,
                    origin_phys,
                    best_total - correction,
                    (source,),
                )
                if first_sel is None:
                    continue
                legal_roots += 1
                lattice_floor = int(best) + correction
                _require(abs(lattice_floor) < 2**52, "lattice_floor_overflow")
                floor = math.nextafter(lattice_floor * quantum - rounding_guard, -math.inf)
                if floor < root_floor:
                    root_floor, root = floor, (departure, lane)
                    winning_first = first_sel
                    best_total = lattice_floor

        total_floor = min(late_floor, root_floor)
        _require(math.isfinite(total_floor), "nonfinite_total_floor")
        upper = math.nextafter(margin - total_floor, math.inf)
        record: dict[str, object] = dict(
            flight=flight,
            suffix_links=suffix_links,
            prefix_links=prefix_links,
            suffixes=count,
            priced_cost_floor=total_floor,
            root_floor=root_floor,
            best_relaxed_root=root,
            root_incumbents=legal_roots,
            upper_gain=upper,
            elapsed_s=time.perf_counter() - begin,
        )
        if winning_first is None or root is None:
            _check_deadline(deadline)
            yield record, None, captured_bound
            continue

        prefix_nodes, tick, heading, prefix_paid = winning_first
        node = prefix_nodes[-1]
        path = [cells[i] for i in prefix_nodes]
        witness_charged: set[RowKey] = set()
        winning_di: int | None = None
        while True:
            _check_deadline(deadline)
            value = int(table[tick, node, heading])
            ties = []
            for j, target in enumerate(targets[node]):
                next_tick = int(tick + durations[node, j])
                if target < 0 or not allowed[heading, j] or next_tick >= ticks:
                    continue
                if int(table[next_tick, target, headings[j]]) + int(costs[node, j]) == value:
                    open_wall = _static_edge_footprints(graph, dp_static, node, int(target), False, False) is not None
                    ties.append((not open_wall, int(target), next_tick, int(headings[j])))
            if ties:
                _blocked, node, tick, heading = min(ties)
                path.append(cells[node])
                continue
            found = False
            for d_idx, sequence in suffix_catalog[node]:
                if not allowed[heading, sequence[0][2]]:
                    continue
                total_ticks = sum(int(durations[source, j]) for source, _, j, _, _ in sequence)
                if tick + total_ticks >= ticks:
                    continue
                elapsed = 0
                charged: set[RowKey] = set()
                air_cost = dest_fold_delta_units[d_idx]
                for source, end, j, _edge, is_last in sequence:
                    series = claim_series(source, end, is_last)
                    _require(series is not None, "missing_witness_series")
                    assert series is not None
                    charged.update(series[tick + elapsed])
                    elapsed += int(durations[source, j])
                    air_cost += int(costs[source, j])
                if tick + elapsed >= ticks:
                    continue
                charged.update(sink_rows[tick + elapsed])
                if air_cost + sum(units[r] for r in charged) == value:
                    path.extend(cells[end] for _, end, _, _, _ in sequence)
                    tick += elapsed
                    witness_charged = charged
                    winning_di = dest_entries[d_idx][0]
                    found = True
                    break
            _require(found, "witness_reconstruction_failed")
            break

        candidate = Route(flight, root[0], 0, root[1], winning_di, tuple(path), 0.0)
        route = graph.canonical_route(candidate, model)
        if route is not None:
            retained = set(witness_charged)
            _require(retained.isdisjoint(prefix_paid), "prefix_suffix_row_overlap")
            retained.update(prefix_paid)
            _require(retained.issubset(route.claims), "retained_rows_outside_canonical_claims")
            omitted = sorted(
                ((prices.get(row, 0.0), row) for row in route.claims - retained if prices.get(row, 0.0) > 0.0),
                reverse=True,
            )
            claims_cost = math.fsum(prices.get(row, 0.0) for row in route.claims)
            gain = margin - (route.physical_cost + claims_cost)
            _require(gain <= upper + 1e-8, "canonical_gain_exceeds_bound")
            _require(graph.intent(route).volumes[-1].t_start == tick + base_tick, "arrival_clock_mismatch")
            record.update(
                omitted_rows=omitted,
                canonical_gain=gain,
                canonical_physical=route.physical_cost,
                canonical_claim_cost=claims_cost,
            )
        _check_deadline(deadline)
        yield record, route, captured_bound


def build_suffix_table_bound(
    graph: ZetaGraph,
    prices: Mapping[RowKey, float],
    model: CostModel,
    margin: float,
    forbidden_rows: AbstractSet[RowKey] = frozenset(),
    *,
    deadline: float | None = None,
    max_table_states: int = DEFAULT_MAX_TABLE_STATES,
) -> SuffixTableBound | None:
    """
    Build the 1-leg Endpoint DP SuffixTableBound standalone for direct unit-test and diagnostic use.

    Parameters
    ------------
    - graph (ZetaGraph): flight graph and exact reservation/timing authority.
    - prices (Mapping[RowKey, float]): full frozen dual vector.
    - model (CostModel): physical cost weights.
    - margin (float): target cost threshold (e.g., M - pi_f).
    - forbidden_rows (AbstractSet[RowKey]): hard-excluded capacity rows (must be empty).
    - deadline (float | None): optional monotonic cutoff.
    - max_table_states (int): dense table state ceiling.

    Return
    --------
    - output (SuffixTableBound | None): prepared suffix bound, or None if an eligibility guard declines.
    """
    gen = _certificates_with_handoff(
        graph,
        prices,
        model,
        margin,
        forbidden_rows,
        (1,),
        deadline=deadline,
        max_table_states=max_table_states,
        prefix_schedule=(0,),
    )
    try:
        with closing(gen):
            next(gen)
            _record, _route, bound = next(gen)
            return bound
    except (_DeclineEndpointDP, TimeoutError):
        return None


def run_endpoint_dp_check(
    graph: ZetaGraph,
    exact_prices: Mapping[RowKey, float],
    settings: SearchSettings,
    forbidden_rows: AbstractSet[RowKey] = frozenset(),
    known_routes: AbstractSet[Route] = frozenset(),
    *,
    deadline: float | None = None,
) -> EndpointDPOutcome:
    """
    Execute the 1-leg (and adaptive 2-end) Endpoint DP check and return its route, bound, and 1-leg table.

    Parameters
    ------------
    - graph (ZetaGraph): active flight graph suspended at the expansion checkpoint.
    - exact_prices (Mapping[RowKey, float]): full un-snapped frozen dual vector.
    - settings (SearchSettings): physical cost weights, target_cost, epsilon, and gain_stop.
    - forbidden_rows (AbstractSet[RowKey]): hard-excluded reservations.
    - known_routes (AbstractSet[Route]): canonical routes already in the master pool.
    - deadline (float | None): monotonic cutoff shared with Zeta*.

    Return
    --------
    - output (EndpointDPOutcome): witness route, exact-price cost floor, and 1-leg SuffixTableBound.
    """
    started = time.perf_counter()
    if settings.target_cost is None or not graph.options.early_return:
        return EndpointDPOutcome(
            None, -math.inf, math.inf, None, 0, time.perf_counter() - started, declined_reason="no_early_return_target",
        )
    if deadline is not None and (not math.isfinite(deadline) or started >= deadline):
        return EndpointDPOutcome(
            None, -math.inf, math.inf, None, 0, time.perf_counter() - started, declined_reason="deadline",
        )

    margin = float(settings.target_cost)
    model = settings.model
    opt = graph.options
    total_states = 0
    two_end_used = False
    captured_bound: SuffixTableBound | None = None
    best_route: Route | None = None
    best_floor = -math.inf
    best_upper = math.inf

    try:
        edge_radius = opt.connection_radius_m + 1e-7
        deep_supported = (
            bool(graph.origins)
            and bool(graph.destinations)
            and min(
                math.dist(graph.point(o_cell), graph.point(d_cell))
                for _, o_cell, _ in graph.origins
                for _, d_cell in graph.destinations
            )
            > 4.0 * edge_radius
        )
        depths = (1, 2) if deep_supported else (1,)
        prefixes = (0, 2) if deep_supported else (0,)

        gen = _certificates_with_handoff(
            graph,
            exact_prices,
            model,
            margin,
            forbidden_rows,
            depths,
            deadline=deadline,
            max_table_states=opt.endpoint_dp_max_states,
            prefix_schedule=prefixes,
            retain_bound=opt.endpoint_dp_table_handoff,
        )
        with closing(gen) as series:
            setup, _, _ = next(series)
            stage_states = int(setup["table_states"])  # type: ignore[arg-type]
            first, first_route, captured_bound = next(series)
            total_states += stage_states
            best_route = first_route
            best_floor = float(first["priced_cost_floor"])  # type: ignore[arg-type]
            best_upper = float(first["upper_gain"])  # type: ignore[arg-type]

            first_gain = float(first.get("canonical_gain", -math.inf))  # type: ignore[arg-type]
            first_claim_cost = float(first.get("canonical_claim_cost", math.inf))  # type: ignore[arg-type]
            first_improves = (
                first_route is not None
                and first_route not in known_routes
                and first_gain > settings.epsilon
                and settings.accepts(first_route.physical_cost, first_claim_cost)
            )
            effective_stop = max(settings.epsilon, settings.gain_stop)
            if (
                deep_supported
                and first_route is not None
                and not first_improves
                and best_upper >= effective_stop
            ):
                supporting = _endpoint_row_union(graph, first_route)
                omitted = first.get("omitted_rows", ())
                recoverable = math.fsum(
                    p for p, row in omitted  # type: ignore[misc]
                    if row in supporting
                )
                if recoverable >= best_upper - effective_stop:
                    try:
                        second, refined_route, _ = next(series)
                        two_end_used = True
                        total_states += stage_states
                        second_floor = float(second["priced_cost_floor"])  # type: ignore[arg-type]
                        if second_floor >= best_floor:
                            best_floor = second_floor
                            best_upper = float(second["upper_gain"])  # type: ignore[arg-type]
                        if refined_route is not None:
                            refined_gain = float(second.get("canonical_gain", -math.inf))  # type: ignore[arg-type]
                            refined_claim_cost = float(second.get("canonical_claim_cost", math.inf))  # type: ignore[arg-type]
                            refined_improves = (
                                refined_route not in known_routes
                                and refined_gain > settings.epsilon
                                and settings.accepts(refined_route.physical_cost, refined_claim_cost)
                            )
                            if (
                                best_route is None
                                or (refined_improves and not first_improves)
                                or (refined_improves == first_improves and refined_gain > first_gain)
                            ):
                                best_route = refined_route
                    except (_DeclineEndpointDP, TimeoutError):
                        pass
    except (_DeclineEndpointDP, TimeoutError) as exc:
        return EndpointDPOutcome(
            best_route,
            best_floor,
            best_upper,
            captured_bound,
            total_states,
            time.perf_counter() - started,
            two_end_used=two_end_used,
            declined_reason=str(exc) or type(exc).__name__,
        )

    return EndpointDPOutcome(
        best_route,
        best_floor,
        best_upper,
        captured_bound,
        total_states,
        time.perf_counter() - started,
        two_end_used=two_end_used,
    )
