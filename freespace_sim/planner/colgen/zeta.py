"""Column-generation adapter to the shared Zeta route search."""
from __future__ import annotations
from collections.abc import Callable, Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass, fields, replace
from functools import partial
import math
import time
from ...config import SimConfig
from ...types import OperationalIntent
from ...volumes import column_dwell_s
from ..zeta.model import Route, SearchSettings
from ..zeta.search import ZetaGraph as RouteGraph, ZetaOptions as ZetaOptions, search
from .network import FlightGraph, RowIndex, RowKey
from .objective import CostModel, cost_model, evaluate_cost, level_altitude_s
from .params import ColGenParams
from .translate import Column
from .zeta_round_trip import RoundTripZetaState, price_round_trip_zeta

Cell = tuple[int, int]
Point = tuple[float, float, float]

@dataclass(frozen=True, slots=True)
class ZetaPricingResult:
    """A feasible route, a reduced-cost upper bound, and a pricing certificate.

    ``complete`` includes ``no_improvement``: no route can improve the master above
    its tolerance, even when the returned route is not the exact pricing optimum.

    Attributes
    ------------
    - equivalent_histories_merged (int): guarded equal-price histories represented by another prefix.
    - merge_error_bound (float): whole-route numerical allowance included in upper_bound.
    - shorter_histories_merged (int): subset of guarded merges comparing both lengths.
    - turn_rejected (int): declared successors skipped by the opt-in turn rule.
    - waypoint_states, heading_states (int): distinct waypoints and waypoint/heading pairs
      among enqueued labels.
    - snapped_rows, snapped_positive_mass, snapped_negative_mass: rows withheld by the
      opt-in price_snap and their totals; reduced costs and bounds use the full prices.
    - queued_destination_checks (int): full destination validations during insertion.
    - queued_destination_check_s (float): elapsed seconds in those validations.
    - endpoint_dp_checks (int): Endpoint DP checkpoints invoked during search.
    - endpoint_dp_stops (int): searches settled immediately by the Endpoint DP certificate.
    - endpoint_dp_handoffs (int): 1-leg SuffixTableBound handoffs wired into Zeta* on fallback.
    - endpoint_dp_s (float): elapsed seconds spent inside the Endpoint DP check.
    - extra_columns (tuple[Column, ...]): additional spatially distinct improving columns
      returned when ``params.columns_per_flight > 1``.
    - shifted_columns (tuple[Column, ...]): time-shifted departure micro-ladder columns
      synthesized around improving spatial routes when ``params.zeta_detour_ladder_steps > 0``.
    """

    column: Column | None
    reduced_cost: float
    upper_bound: float
    complete: bool
    reason: str
    expanded: int
    generated: int
    wall_s: float
    edge_evaluations: int = 0
    successor_pops: int = 0
    history_pruned: int = 0
    history_expired_rows: int = 0
    history_comparisons: int = 0
    bound_build_s: float = 0.0
    bound_table_states: int = 0
    bound_lookups: int = 0
    bound_pruned: int = 0
    timed_cache_hits: int = 0
    timed_cache_misses: int = 0
    timed_cache_peak_bytes: int = 0
    shared_leg_cache_hits: int = 0
    shared_leg_cache_misses: int = 0
    shared_footprint_cache_hits: int = 0
    shared_footprint_cache_misses: int = 0
    persistent_timing_cache_hits: int = 0
    persistent_timing_cache_misses: int = 0
    strong_history_pruned: int = 0
    history_group_reject_skips: int = 0
    history_group_replace_skips: int = 0
    route_coverage_hits: int = 0
    route_coverage_misses: int = 0
    equivalent_histories_merged: int = 0
    merge_error_bound: float = 0.0
    lattice_bound_calls: int = 0
    shorter_histories_merged: int = 0
    topology_setup_s: float = 0.0
    incumbent_setup_s: float = 0.0
    dp_waypoints: int = 0
    dp_peak_pending: int = 0
    turn_rejected: int = 0
    waypoint_states: int = 0
    heading_states: int = 0
    snapped_rows: int = 0
    snapped_positive_mass: float = 0.0
    snapped_negative_mass: float = 0.0
    queued_destination_checks: int = 0
    queued_destination_check_s: float = 0.0
    endpoint_dp_checks: int = 0
    endpoint_dp_stops: int = 0
    endpoint_dp_handoffs: int = 0
    endpoint_dp_s: float = 0.0
    extra_columns: tuple[Column, ...] = ()
    shifted_columns: tuple[Column, ...] = ()



def _route(column: Column) -> Route:
    """Convert a master column to a route without trusting its coefficients."""
    return Route(column.flight_id, column.departure_step, column.level, column.origin_lane_idx,
                 column.dest_lane_idx, column.cell_path, column.delay_s, column.claims)

def _column(route: Route | None) -> Column | None:
    """Attach a canonical route to the master's column value type."""
    return None if route is None else Column(
        route.flight_id, route.departure_step, route.level, route.origin_lane_idx,
        route.dest_lane_idx, route.cell_path, route.physical_cost, route.claims)

class ZetaGraph(RouteGraph):
    """CG compatibility facade over the shared graph and its persistent caches.

    Attributes
    ------------
    - options (ZetaOptions): unchanged search domain and optimization switches.
    """

    def __init__(
        self,
        fg: FlightGraph,
        cfg: SimConfig,
        row_index: RowIndex,
        options: ZetaOptions = ZetaOptions(),
        *,
        endpoint_validator: Callable[[OperationalIntent], bool] | None = None,
    ) -> None:
        """Initialize single-leg or 2-leg round-trip Zeta route domains."""
        req = fg.request
        if req.parked_since_s is not None or req.pad_hold_after_s > 0.0:
            raise NotImplementedError(
                f"flight {req.flight_id}: Zeta column generation does not support "
                "single-leg parked_since_s or pad_hold_after_s holds"
            )
        if fg.return_graph is None and not req.return_to_origin:
            self._round_trip: RoundTripZetaState | None = None
            super().__init__(
                fg, cfg, row_index, options, endpoint_validator=endpoint_validator,
            )
            return
        rt = RoundTripZetaState(
            fg, cfg, row_index, options, endpoint_validator=endpoint_validator,
        )
        self.__dict__.update(rt.out_graph.__dict__)
        self._round_trip = rt
        self.fg = fg
        self.active_levels = tuple(range(len(fg.levels)))
        self.endpoint_validator = endpoint_validator
        self._rt_topology_built = False

    def prepare(self, deadline: float | None = None) -> bool:
        """Materialize corridor and reverse-Dijkstra goal tables on every active leg."""
        if self._round_trip is not None:
            return self._round_trip.prepare(deadline)
        return super().prepare(deadline)

    def cache_certified_column(self, column: Column, model: CostModel) -> None:
        """Store a worker-certified column in the active canonicalization cache."""
        if self._round_trip is not None:
            self._round_trip.cache_certified_column(column, model)
            return
        if not column.is_round_trip:
            self._canonical[
                (
                    column.flight_id,
                    column.departure_step,
                    column.level,
                    column.origin_lane_idx,
                    column.dest_lane_idx,
                    column.cell_path,
                    model,
                )
            ] = _route(column)

    def shift_seed_column(
        self, base_col: Column, delta_steps: int, model: CostModel,
    ) -> Column | None:
        """Shift a seed column forward by ``delta_steps`` and recanonicalize."""
        if self._round_trip is not None:
            return self._round_trip.shift_seed_column(base_col, delta_steps, model)
        return self.canonical_column(
            replace(base_col, departure_step=base_col.departure_step + delta_steps),
            model,
        )

    def intent(self, column: Column | Route) -> OperationalIntent:
        """Keep CG reporting labels while using the shared reservation builder."""
        if self._round_trip is not None:
            if not isinstance(column, Column):
                raise TypeError("round-trip ZetaGraph.intent requires a composite Column")
            return self._round_trip.intent(column)
        return replace(super().intent(column), planner="colgen")

    def canonical_column(self, column: Column, model: CostModel) -> Column | None:
        """Validate master coefficients through the shared route authority."""
        if self._round_trip is not None:
            return self._round_trip.canonical_column(column, model)
        if column.is_round_trip:
            return None
        return _column(self.canonical_route(_route(column), model))

    def seed_columns(self, params: ColGenParams, deadline: float | None = None) -> tuple[Column, ...]:
        """Adapt shared nominal routes to master columns."""
        if self._round_trip is not None:
            return self._round_trip.seed_columns(params, deadline)
        return tuple(_column(route) for route in super().seed_routes(cost_model(self.cfg, params), deadline))

def _improves(cost: float, dual_cost: float, *, model: CostModel, params: ColGenParams, pi_f: float) -> bool:
    """Preserve the master's separate floating-point reduced-cost guard."""
    return model.reduced_cost(benefit=params.M, cost=cost, dual_cost=dual_cost, pi_f=pi_f) > params.epsilon

def _is_power_of_two(value: float) -> bool:
    """Return True if a finite positive float is an exact power of two."""
    return math.isfinite(value) and value > 0.0 and math.frexp(value)[0] == 0.5


def _is_dyadic_16(value: float) -> bool:
    """Return True if ``value`` is finite, below ``2**32``, and an integer multiple of ``2**-16``."""
    return math.isfinite(value) and abs(value) < 2**32 and (value * 65536.0).is_integer()


def shift_claims_fast(claims: AbstractSet[RowKey], delta_steps: int) -> frozenset[RowKey]:
    """Translate canonical cell and terminal RowKey timestamps by ``delta_steps`` periods.

    Parameters
    ------------
    - claims (AbstractSet[RowKey]): canonical cell and terminal occupancy keys.
    - delta_steps (int): signed integer period offset to add to each key's step.

    Return
    --------
    - output (frozenset[RowKey]): time-translated reservation keys.
    """
    if delta_steps == 0:
        return claims if isinstance(claims, frozenset) else frozenset(claims)
    return frozenset(
        tuple.__new__(
            RowKey,
            (row[0], row[1], row[2], row[3], row[4] + delta_steps)
            if row[0] == "cell"
            else (row[0], row[1], row[2] + delta_steps),
        )
        for row in claims
    )


def can_shift_column_steps(
    graph: ZetaGraph,
    base_col: Column,
    base_intent: OperationalIntent,
    min_delta_steps: int,
    max_delta_steps: int,
) -> bool:
    """Verify that shifting ``base_col`` by integer steps in ``[min, max]`` preserves exact claims.

    Parameters
    ------------
    - graph (ZetaGraph): flight graph owning the route geometry and static walls.
    - base_col (Column): canonicalized column at its anchor departure step.
    - base_intent (OperationalIntent): translated intent of ``base_col``.
    - min_delta_steps (int): most negative step offset in the shift range (<= 0).
    - max_delta_steps (int): most positive step offset in the shift range (>= 0).

    Return
    --------
    - output (bool): True iff direct ``+delta_steps`` RowKey arithmetic matches full
      recanonicalization bit-for-bit across all integer offsets in ``[min_delta_steps, max_delta_steps]``.
    """
    if (
        min_delta_steps > max_delta_steps
        or (min_delta_steps == 0 and max_delta_steps == 0)
        or base_col.is_round_trip
        or graph.endpoint_validator is not None
        or not base_intent.accepted
        or base_intent.volumes is None
    ):
        return False
    dt = float(graph.cfg.dt_s)
    if not _is_power_of_two(dt) or dt < 2**-16:
        return False
    t_buf = float(graph.cfg.time_buffer_s)
    if t_buf < 0.0 or not _is_dyadic_16(t_buf):
        return False
    snap = float(graph.options.arrival_snap_s)
    hover_s = float(graph.cfg.hover_time_s)
    if not (
        _is_power_of_two(snap)
        and snap >= 2**-16
        and (dt / snap).is_integer()
        and hover_s >= 0.0
        and _is_dyadic_16(hover_s)
        and (hover_s / snap).is_integer()
    ):
        return False
    min_shift_s = min(0, min_delta_steps) * dt
    max_shift_s = max(0, max_delta_steps) * dt
    max_abs_shift_s = max(abs(min_delta_steps), abs(max_delta_steps)) * dt
    if any(
        abs(float(v.t_start)) + max_abs_shift_s >= 2**32
        or abs(float(v.t_end)) + max_abs_shift_s >= 2**32
        for v in base_intent.volumes
    ):
        return False
    min_t_start = min((float(v.t_start) for v in base_intent.volumes), default=0.0) + min_shift_s
    max_t_end = max((float(v.t_end) for v in base_intent.volumes), default=0.0) + max_shift_s
    wall_start_cap = 0.0 if min_delta_steps >= 0 else min(0.0, min_t_start - 1.0)
    if not all(
        float(w.t_start) <= wall_start_cap and float(w.t_end) >= max_t_end + 1.0
        for w in graph.fg.static_walls
    ):
        return False

    z = float(graph.cfg.flight_levels_m[base_col.level])
    origin_dwell_s = float(column_dwell_s(graph.fg.request.origin, graph.fg.origin_terminal, graph.cfg, z))
    dest_dwell_s = float(column_dwell_s(graph.fg.request.dest, graph.fg.dest_terminal, graph.cfg, z))
    inexact_timestamps: set[tuple[int, int]] = set()
    if not _is_dyadic_16(origin_dwell_s):
        inexact_timestamps.add((0, 1))

    path = base_col.cell_path
    n_edges = len(path) - 1
    sf = float(graph.options.speed_fraction)
    vol_idx = 1
    stamp_exact = True
    for idx in range(n_edges):
        parts = graph.parts(path[idx], path[idx + 1], idx == 0, idx + 1 == n_edges, base_col.level)
        if parts is None:
            return False
        nsub = len(parts)
        if vol_idx + nsub >= len(base_intent.volumes):
            return False
        durations = [float(p.duration) for p in parts]
        start_0 = float(base_intent.volumes[vol_idx].t_start) + t_buf
        end_0 = float(base_intent.volumes[vol_idx + nsub - 1].t_end) - t_buf
        nominal = math.fsum(durations)
        target = start_0 + nominal
        grid_pos = target / snap
        rounded_grid = round(grid_pos)
        if abs(grid_pos - rounded_grid) <= 1e-5 and (
            not stamp_exact or not _is_dyadic_16(nominal) or not grid_pos.is_integer()
        ):
            return False
        if abs(abs(grid_pos - rounded_grid) - 0.5) <= 1e-5:
            return False
        before = math.floor(grid_pos)
        lower = nominal / (1.0 + sf)
        upper = nominal / (1.0 - sf)
        for cand in (before * snap, (before + 1) * snap):
            elapsed = cand - start_0
            if abs(elapsed - lower) <= 1e-5 or abs(elapsed - upper) <= 1e-5:
                return False
        snapped_edge = (end_0 / snap).is_integer() and (lower < end_0 - start_0 < upper)
        end_exact = snapped_edge or (stamp_exact and all(_is_dyadic_16(d) for d in durations))
        sub_exact = (
            stamp_exact
            and snapped_edge
            and (nsub & (nsub - 1)) == 0
            and all(d == durations[0] for d in durations)
            and _is_dyadic_16((end_0 - start_0) / nsub)
        )
        for k in range(nsub):
            v_i = vol_idx + k
            if k == 0 and not stamp_exact:
                inexact_timestamps.add((v_i, 0))
            if k > 0 and not sub_exact:
                inexact_timestamps.add((v_i, 0))
            if k + 1 < nsub and not sub_exact:
                inexact_timestamps.add((v_i, 1))
            if k + 1 == nsub and not end_exact:
                inexact_timestamps.add((v_i, 1))
        stamp_exact = end_exact
        vol_idx += nsub
    if vol_idx != len(base_intent.volumes) - 1:
        return False
    last_v = len(base_intent.volumes) - 1
    if not stamp_exact:
        inexact_timestamps.add((last_v, 0))
    if not (stamp_exact and _is_dyadic_16(dest_dwell_s)):
        inexact_timestamps.add((last_v, 1))

    boundary_guard_s = max(1e-5 * dt, 1e-5)
    for v_i, vol in enumerate(base_intent.volumes):
        for side, bound_t in ((0, float(vol.t_start)), (1, float(vol.t_end))):
            q = bound_t / dt
            rq = round(q)
            if abs(bound_t - rq * dt) <= boundary_guard_s:
                if (v_i, side) in inexact_timestamps:
                    return False
                if not _is_dyadic_16(bound_t) or not q.is_integer():
                    return False
    return True


def synthesize_shifted_columns(
    graph: ZetaGraph,
    anchor: Column,
    model: CostModel,
    steps: int,
    forbidden_rows: AbstractSet[RowKey] = frozenset(),
    *,
    duals: Mapping[RowKey, float] | None = None,
    pi_f: float = 0.0,
    benefit: float = 0.0,
    epsilon: float = 1e-6,
    improving_only: bool = False,
    deadline: float | None = None,
) -> tuple[Column, ...]:
    """Synthesize up to ``+-steps`` departure-shifted columns along ``anchor``'s spatial route.

    Parameters
    ------------
    - graph (ZetaGraph): flight graph owning corridor geometry and canonical validation.
    - anchor (Column): newly discovered improving route whose spatial path is translated.
    - model (CostModel): solve objective weights.
    - steps (int): maximum half-width of departure offsets around ``anchor.departure_step``.
    - forbidden_rows (AbstractSet[RowKey]): hard-excluded capacity rows.
    - duals (Mapping[RowKey, float] | None): frozen capacity prices when filtering by reduced cost.
    - pi_f (float): flight dual for reduced-cost evaluation.
    - benefit (float): per-flight benefit ``M`` for reduced-cost evaluation.
    - epsilon (float): strict reduced-cost acceptance tolerance.
    - improving_only (bool): keep only shifted rungs with ``rc > epsilon`` under ``duals``.
    - deadline (float | None): monotonic cutoff.

    Return
    --------
    - output (tuple[Column, ...]): feasible canonical shifted columns ordered by ``|delta|`` ascending.
    """
    if steps <= 0:
        return ()
    dt = float(graph.cfg.dt_s)
    base_step = graph.fg.base_step
    latest_step = graph.fg.latest_departure_step
    deltas = [
        delta
        for k in range(1, steps + 1)
        for delta in (-k, k)
        if base_step <= anchor.departure_step + delta <= latest_step
    ]
    if not deltas:
        return ()
    anchor_col = graph.canonical_column(anchor, model)
    if anchor_col is None:
        return ()
    anchor_intent = graph.intent(anchor_col)
    if not anchor_intent.accepted:
        return ()
    fast = can_shift_column_steps(graph, anchor_col, anchor_intent, min(deltas), max(deltas))
    shifted: list[Column] = []
    if fast:
        air_hold_s = float(anchor_intent.air_hold_s)
        air_detour_s = float(anchor_intent.air_detour_m) / float(graph.cfg.nominal_speed_mps)
        for delta in deltas:
            if deadline is not None and time.perf_counter() >= deadline:
                break
            dep = anchor_col.departure_step + delta
            claims = shift_claims_fast(anchor_col.claims, delta)
            if not claims.isdisjoint(forbidden_rows):
                continue
            delay_s = evaluate_cost(
                model,
                ground_s=(dep - base_step) * dt,
                air_hold_s=air_hold_s,
                air_detour_s=air_detour_s,
                altitude_s=level_altitude_s(graph.cfg, anchor_col.level),
            )
            col = Column(
                anchor_col.flight_id,
                dep,
                anchor_col.level,
                anchor_col.origin_lane_idx,
                anchor_col.dest_lane_idx,
                anchor_col.cell_path,
                delay_s,
                claims,
            )
            graph._canonical[
                (
                    col.flight_id,
                    dep,
                    col.level,
                    col.origin_lane_idx,
                    col.dest_lane_idx,
                    col.cell_path,
                    model,
                )
            ] = _route(col)
            if improving_only and duals is not None:
                rc = model.reduced_cost(
                    benefit=benefit,
                    cost=delay_s,
                    dual_cost=math.fsum(duals.get(row, 0.0) for row in claims),
                    pi_f=pi_f,
                )
                if rc <= epsilon:
                    continue
            shifted.append(col)
    else:
        for delta in deltas:
            if deadline is not None and time.perf_counter() >= deadline:
                break
            dep = anchor_col.departure_step + delta
            if anchor_col.is_round_trip:
                # Round trips keep their customer-pad slack and re-derive the return step.
                col = graph.shift_seed_column(anchor_col, delta, model)
            else:
                col = graph.canonical_column(replace(anchor_col, departure_step=dep), model)
            if col is None or not col.claims.isdisjoint(forbidden_rows):
                continue
            if improving_only and duals is not None:
                rc = model.reduced_cost(
                    benefit=benefit,
                    cost=col.delay_s,
                    dual_cost=math.fsum(duals.get(row, 0.0) for row in col.claims),
                    pi_f=pi_f,
                )
                if rc <= epsilon:
                    continue
            shifted.append(col)
    return tuple(shifted)


def _ladder_columns(
    graph: RouteGraph,
    anchors: Sequence[Column],
    known_columns: Sequence[Column],
    model: CostModel,
    params: ColGenParams,
    duals: Mapping[RowKey, float],
    pi_f: float,
    forbidden_rows: AbstractSet[RowKey],
    deadline: float | None,
) -> tuple[Column, ...]:
    """Build micro-ladder shifts around improving anchors, skipping anchors and known columns.

    Parameters
    ------------
    - graph (RouteGraph): flight graph owning canonical validation.
    - anchors (Sequence[Column]): priced primary and extra columns.
    - known_columns (Sequence[Column]): pool columns; claimless ones are canonicalized first.
    - model (CostModel): solve objective weights.
    - params (ColGenParams): ladder width, tolerance and benefit.
    - duals (Mapping[RowKey, float]): frozen capacity prices.
    - pi_f (float): flight dual.
    - forbidden_rows (AbstractSet[RowKey]): hard-excluded capacity rows.
    - deadline (float | None): monotonic cutoff.

    Return
    --------
    - output (tuple[Column, ...]): new shifted columns in anchor then ``|delta|`` order.
    """
    seen_shifted: set[Column] = set(anchors)
    for kc in known_columns:
        if kc.claims:
            seen_shifted.add(kc)
        else:
            canon_kc = graph.canonical_column(kc, model)
            if canon_kc is not None and abs(canon_kc.delay_s - kc.delay_s) <= 1e-12:
                seen_shifted.add(canon_kc)
    built_shifts: list[Column] = []
    for anchor in anchors:
        anchor_rc = model.reduced_cost(
            benefit=params.M,
            cost=anchor.delay_s,
            dual_cost=math.fsum(duals.get(row, 0.0) for row in anchor.claims),
            pi_f=pi_f,
        )
        if anchor_rc <= params.epsilon:
            continue
        for col in synthesize_shifted_columns(
            graph,
            anchor,
            model,
            params.zeta_detour_ladder_steps,
            forbidden_rows,
            duals=duals,
            pi_f=pi_f,
            benefit=params.M,
            epsilon=params.epsilon,
            improving_only=params.zeta_detour_ladder_improving_only,
            deadline=deadline,
        ):
            if col not in seen_shifted:
                seen_shifted.add(col)
                built_shifts.append(col)
    return tuple(built_shifts)


def price_zeta(
    graph: RouteGraph, duals: Mapping[RowKey, float], pi_f: float, params: ColGenParams,
    *, known_columns: Sequence[Column] = (), forbidden_rows: AbstractSet[RowKey] = frozenset(),
    deadline: float | None = None,
) -> ZetaPricingResult:
    """Translate a frozen master objective into shared search and back to reduced costs.

    Parameters
    ------------
    - graph (RouteGraph): reusable route graph and geometry caches.
    - duals (Mapping[RowKey, float]): signed current reservation prices.
    - pi_f (float): finite request dual.
    - params (ColGenParams): objective and master improvement tolerance.
    - known_columns (Sequence[Column]): supplied routes, revalidated by search.
    - forbidden_rows (AbstractSet[RowKey]): saturated reservation rows.
    - deadline (float | None): absolute cutoff covering setup and search.

    Return
    --------
    - output (ZetaPricingResult): master column, reduced-cost bound and complete work evidence.
    """
    started = time.perf_counter()
    if not math.isfinite(pi_f):
        raise ValueError("flight dual must be finite")
    rt = getattr(graph, "_round_trip", None)
    if rt is not None:
        rt_result = price_round_trip_zeta(
            graph,
            rt,
            duals,
            pi_f,
            params,
            known_columns=known_columns,
            forbidden_rows=forbidden_rows,
            deadline=deadline,
        )
        rt_col = rt_result.column
        if params.zeta_detour_ladder_steps <= 0 or rt_col is None:
            return rt_result
        rt_shifts = _ladder_columns(
            graph, (rt_col,), known_columns, cost_model(graph.cfg, params), params,
            duals, pi_f, forbidden_rows, deadline,
        )
        return replace(
            rt_result, shifted_columns=rt_shifts, wall_s=time.perf_counter() - started,
        )
    model = cost_model(graph.cfg, params)
    max_routes = (
        params.columns_per_flight
        if params.zeta_columns_per_flight is None
        else params.zeta_columns_per_flight
    )
    settings = SearchSettings(
        model,
        params.epsilon,
        params.M - pi_f,
        partial(_improves, model=model, params=params, pi_f=pi_f),
        gain_stop=params.zeta_pricing_gain_stop,
        max_routes=max_routes,
        max_spatial_overlap=params.zeta_spatial_overlap_max,
        extra_route_expansions=params.zeta_multi_route_expansions,
    )
    result = search(graph, duals, settings, known_routes=tuple(_route(c) for c in known_columns),
                      forbidden_rows=forbidden_rows, deadline=deadline)
    margin = params.M - pi_f
    rc = margin - result.priced_cost
    upper = margin - result.raw_lower_bound
    if result.merge_error_bound > 0.0:
        upper = math.nextafter(max(rc, upper) + result.merge_error_bound, math.inf)
    counters = {field.name: getattr(result, field.name) for field in fields(result)
                if field.name not in {"route", "priced_cost", "lower_bound", "raw_lower_bound", "extra_routes"}}
    column = _column(result.route)
    extra_columns = tuple(col for col in (_column(r) for r in result.extra_routes) if col is not None)
    shifted_columns: tuple[Column, ...] = ()
    if params.zeta_detour_ladder_steps > 0 and column is not None:
        shifted_columns = _ladder_columns(
            graph, (column, *extra_columns), known_columns, model, params,
            duals, pi_f, forbidden_rows, deadline,
        )
    counters["wall_s"] = time.perf_counter() - started
    return ZetaPricingResult(
        column, rc, max(rc, upper), **counters,
        extra_columns=extra_columns, shifted_columns=shifted_columns,
    )
