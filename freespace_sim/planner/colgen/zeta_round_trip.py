"""Two-leg round-trip itinerary pricing and composition for experimental Zeta CG."""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Callable, Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass, replace
import heapq
import math
import time
from typing import TYPE_CHECKING

from ...config import SimConfig
from ...geometry import CylinderSpec
from ...types import DenialReason, FlightRequest, IntentStatus, OperationalIntent, as_terminal
from ...volumes import Volume4D, column_dwell_s, exit_radius, ground_dwell_reservation
from ..reservation_windows import terminal_claim_steps
from ..zeta.geometry import anyangle_to_intent, reservation_claims, volume_spatial_cells
from ..zeta.model import Route, SearchSettings
from ..zeta.search import SearchResult, ZetaGraph as RouteGraph, ZetaOptions, search
from .network import FlightGraph, RowIndex, RowKey
from .objective import CostModel, cost_model
from .params import ColGenParams
from .translate import Column, _join_round_trip, _outbound_request, _return_request

if TYPE_CHECKING:
    from .zeta import ZetaPricingResult

Cell = tuple[int, int]

_SUBGRAPH_CACHE_CAP = 64
# Takeoff-row sets cached across all hold subgraphs of one flight; each set spans the whole
# [rb, d2) hold, so an unbounded cache grows with the square of the ground-delay horizon.
_HOLD_ROWS_CACHE_BUDGET = 200_000
# Composite canonicalizations kept per flight before the cache is reset.
_RT_CANONICAL_CACHE_CAP = 20_000
# Known single-leg routes paired per side when composing incumbents from the column pool.
_PAIR_TOP_K = 6
_RT_CONT_TERM_ID = "__zeta_rt_rb__"
_RT_OOB_CONT_ROW = RowKey.term(_RT_CONT_TERM_ID, -1)

_SUMMED_SEARCH_COUNTERS: tuple[str, ...] = (
    "expanded",
    "generated",
    "edge_evaluations",
    "successor_pops",
    "history_pruned",
    "history_expired_rows",
    "history_comparisons",
    "bound_build_s",
    "bound_lookups",
    "bound_pruned",
    "timed_cache_hits",
    "timed_cache_misses",
    "shared_leg_cache_hits",
    "shared_leg_cache_misses",
    "shared_footprint_cache_hits",
    "shared_footprint_cache_misses",
    "persistent_timing_cache_hits",
    "persistent_timing_cache_misses",
    "strong_history_pruned",
    "history_group_reject_skips",
    "history_group_replace_skips",
    "route_coverage_hits",
    "route_coverage_misses",
    "equivalent_histories_merged",
    "lattice_bound_calls",
    "shorter_histories_merged",
    "topology_setup_s",
    "incumbent_setup_s",
    "dp_waypoints",
    "turn_rejected",
    "snapped_rows",
    "snapped_positive_mass",
    "snapped_negative_mass",
    "queued_destination_checks",
    "queued_destination_check_s",
    "endpoint_dp_checks",
    "endpoint_dp_stops",
    "endpoint_dp_handoffs",
    "endpoint_dp_s",
)

_MAX_SEARCH_COUNTERS: tuple[str, ...] = (
    "bound_table_states",
    "timed_cache_peak_bytes",
    "dp_peak_pending",
    "waypoint_states",
    "heading_states",
)


def _step_release_s(step: int, dt_s: float) -> float:
    """Return a synthetic departure timestamp whose ``ceil(t / dt_s)`` equals ``step``."""
    stamp = step * dt_s
    while step > 0 and int(math.ceil(stamp / dt_s)) > step:
        stamp = math.nextafter(stamp, -math.inf)
    return stamp


def _rejected(req: FlightRequest, reason: DenialReason) -> OperationalIntent:
    """Keep the original request and planner label on a rejected itinerary."""
    return OperationalIntent(
        request=req, status=IntentStatus.REJECTED, volumes=[], centerline=[],
        denial_reason=reason, planner="colgen",
    )


def _out_route_from_column(column: Column) -> Route:
    """Extract the outbound leg ``Route`` from a composite round-trip ``Column``."""
    return Route(
        column.flight_id,
        column.departure_step,
        column.level,
        column.origin_lane_idx,
        column.dest_lane_idx,
        column.cell_path,
        0.0,
    )


def _ret_route_from_column(column: Column) -> Route:
    """Extract the return leg ``Route`` from a composite round-trip ``Column``."""
    assert column.return_departure_step is not None
    return Route(
        column.flight_id,
        column.return_departure_step,
        column.level,
        column.return_origin_lane_idx,
        column.return_dest_lane_idx,
        column.return_cell_path,
        0.0,
    )


def _share_static_geometry(target: RouteGraph, source: RouteGraph) -> None:
    """Share departure-step-independent spatial caches between sibling single-leg graphs."""
    target._cells = source._cells
    target._points = source._points
    target._points_by_level = source._points_by_level
    target._goal_distances = source._goal_distances
    target._edges = source._edges
    target._edge_lengths = source._edge_lengths
    target._neighbors = source._neighbors
    target._turn_neighbors = source._turn_neighbors
    target._hub_distance_tables = source._hub_distance_tables
    target._seeds = source._seeds
    target._seeds_by_level = source._seeds_by_level
    for attr in (
        "_compact_geometry",
        "_forward_topology",
        "_completion_bound_topology",
        "_future_price_geometry",
    ):
        if hasattr(source, attr):
            setattr(target, attr, getattr(source, attr))


def _propagate_static_geometry(sub: RouteGraph, master: RouteGraph) -> None:
    """Publish newly built departure-independent topology/bound tables back to ``master``."""
    for attr in (
        "_forward_topology",
        "_completion_bound_topology",
        "_future_price_geometry",
    ):
        if hasattr(sub, attr) and not hasattr(master, attr):
            setattr(master, attr, getattr(sub, attr))


def _improves_margin(
    cost: float,
    dual_cost: float,
    *,
    model: CostModel,
    params: ColGenParams,
    pi_f: float,
) -> bool:
    """Match ``RestrictedMaster``'s exact reduced-cost improvement predicate."""
    return (
        model.reduced_cost(benefit=params.M, cost=cost, dual_cost=dual_cost, pi_f=pi_f)
        > params.epsilon
    )


def _forward_dag_longest_lengths(
    out_graph: RouteGraph,
) -> dict[tuple[Cell, Cell], float]:
    """Compute exact upper bounds on path length per ``(origin_cell, dest_cell)`` in forward DAGs."""
    if not out_graph.options.forward_cruise:
        return {}
    req = out_graph.fg.request
    dx = float(req.dest[0] - req.origin[0])
    dy = float(req.dest[1] - req.origin[1])
    if dx == 0.0 and dy == 0.0:
        return {}
    orig_cells = {c for _, c, _ in out_graph.origins}
    dest_cells = {c for _, c in out_graph.destinations}
    all_cells = out_graph.cells | orig_cells | dest_cells
    ordered = sorted(
        all_cells,
        key=lambda c: out_graph.point(c)[0] * dx + out_graph.point(c)[1] * dy,
        reverse=True,
    )
    result: dict[tuple[Cell, Cell], float] = {}
    for goal in dest_cells:
        longest: dict[Cell, float] = {goal: 0.0}
        for u in ordered:
            if u == goal:
                continue
            pt_u = out_graph.point(u)
            best = -math.inf
            for v in out_graph.neighbors(u):
                rem = longest.get(v)
                if rem is not None:
                    cand = math.dist(pt_u, out_graph.point(v)) + rem
                    if cand > best:
                        best = cand
            if best > -math.inf:
                longest[u] = best
        for start in orig_cells:
            if start in longest:
                result[(start, goal)] = longest[start]
    return result


@dataclass(frozen=True)
class _LandingHoverVolume(Volume4D):
    """Marker subclass identifying the outbound customer-pad landing cylinder in ``rows()``."""


@dataclass(frozen=True)
class _TakeoffHoldVolume(Volume4D):
    """Marker subclass identifying the return customer-pad takeoff cylinder in ``rows()``."""


class _OutboundTurnaroundGraph(RouteGraph):
    """Outbound ``RouteGraph`` charging turnaround pad dwell ``[landed_s, rb * dt)`` and ``rb`` continuation."""

    def __init__(
        self,
        fg: FlightGraph,
        cfg: SimConfig,
        row_index: RowIndex,
        options: ZetaOptions,
        *,
        turnaround_s: float,
        dwell_shape: object,
        min_rb: int,
        max_rb: int,
        active_levels: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__(fg, cfg, row_index, options, active_levels=active_levels)
        self._turnaround_s = float(turnaround_s)
        self._dt_s = float(cfg.dt_s)
        self._dwell_shape = dwell_shape
        self._min_rb = int(min_rb)
        self._max_rb = int(max_rb)
        self._fg_by_hi: dict[int, FlightGraph] = {fg.latest_departure_step: fg}
        self._orig_rows_cache: dict[tuple[str, float, float], frozenset[RowKey]] = {}
        self._sink_rows_cache: dict[tuple[float, float], frozenset[RowKey]] = {}

    def _landed_and_rb(self, t_start: float, t_end: float) -> tuple[float, int]:
        """Compute ``landed_s = max(v.t_end)`` and integer ``rb`` matching ``intent()``."""
        landed_s = float(t_start) + max(float(t_end - t_start), float(self.cfg.time_buffer_s))
        rb = int(math.ceil((landed_s + self._turnaround_s) / self._dt_s))
        return landed_s, rb

    def endpoint(self, origin: bool, stamp: float, level: int = 0) -> Volume4D:
        """Tag the destination hover cylinder so ``rows()`` appends turnaround and ``rb`` rows."""
        vol = super().endpoint(origin, stamp, level)
        if origin:
            return vol
        return _LandingHoverVolume(vol.shape, vol.t_start, vol.t_end, vol.terminal_id)

    def rows(self, volume: Volume4D) -> frozenset[RowKey]:
        """Include mandatory turnaround pad rows and synthetic ``rb`` continuation row."""
        if not isinstance(volume, _LandingHoverVolume):
            # Only terminal cylinders have rows fixed by (terminal, times); tagged exit-lane
            # corridor boxes claim shape-dependent cells and must not share this cache.
            if volume.terminal_id is not None and isinstance(volume.shape, CylinderSpec):
                okey = (volume.terminal_id, float(volume.t_start), float(volume.t_end))
                ocached = self._orig_rows_cache.get(okey)
                if ocached is not None:
                    return ocached
                ores = super().rows(volume)
                self._orig_rows_cache[okey] = ores
                return ores
            return super().rows(volume)
        ckey = (float(volume.t_start), float(volume.t_end))
        cached = self._sink_rows_cache.get(ckey)
        if cached is not None:
            return cached
        base = super().rows(volume)
        landed_s, rb = self._landed_and_rb(volume.t_start, volume.t_end)
        if rb < self._min_rb or rb > self._max_rb:
            res = base | frozenset((_RT_OOB_CONT_ROW,))
            self._sink_rows_cache[ckey] = res
            return res
        cont_row = frozenset((RowKey.term(_RT_CONT_TERM_ID, rb),))
        if rb * self._dt_s <= landed_s + 1e-9:
            res = base | cont_row
        else:
            turn_vol = Volume4D(self._dwell_shape, landed_s, rb * self._dt_s)  # type: ignore[arg-type]
            res = base | super().rows(turn_vol) | cont_row
        self._sink_rows_cache[ckey] = res
        return res

    def canonical_route(self, column: Route, model: CostModel) -> Route | None:
        """Validate outbound route and attach turnaround pad rows plus its ``rb`` continuation row."""
        key = (
            column.flight_id,
            column.departure_step,
            column.level,
            column.origin_lane_idx,
            column.dest_lane_idx,
            column.cell_path,
            model,
        )
        if key in self._canonical:
            return self._canonical[key]
        res = super().canonical_route(column, model)
        if res is None:
            return None
        base_intent = self.intent(column)
        landed_s = float(max(v.t_end for v in base_intent.volumes))
        rb = int(math.ceil((landed_s + self._turnaround_s) / self._dt_s))
        assert self._min_rb <= rb <= self._max_rb, (rb, self._min_rb, self._max_rb)
        extra_claims = set((RowKey.term(_RT_CONT_TERM_ID, rb),))
        if rb * self._dt_s > landed_s + 1e-9:
            turn_vol = Volume4D(self._dwell_shape, landed_s, rb * self._dt_s)  # type: ignore[arg-type]
            if self._hits_static_wall(turn_vol):
                self._canonical[key] = None
                return None
            extra_claims.update(super().rows(turn_vol))
        tagged = replace(res, claims=res.claims | frozenset(extra_claims))
        self._canonical[key] = tagged
        return tagged


class _ReturnHoldGraph(RouteGraph):
    """Return ``RouteGraph`` anchored at ``rb`` charging voluntary customer-pad hold ``[rb, d_2)``."""

    def __init__(
        self,
        fg: FlightGraph,
        cfg: SimConfig,
        row_index: RowIndex,
        options: ZetaOptions,
        *,
        rb: int,
        dwell_shape: object,
        dwell_cells: frozenset[tuple[int, int, int]],
        active_levels: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__(fg, cfg, row_index, options, active_levels=active_levels)
        self._rb = int(rb)
        self._dt_s = float(cfg.dt_s)
        self._dwell_shape = dwell_shape
        self._fg_by_hi: dict[int, FlightGraph] = {fg.latest_departure_step: fg}
        self._orig_rows_cache: dict[tuple[float, float], frozenset[RowKey]] = {}
        self._cached_rows = 0
        self._dwell_cells = dwell_cells

    def clear_row_cache(self) -> None:
        """Drop cached takeoff-plus-hold row sets (rebuilt on demand)."""
        self._orig_rows_cache.clear()
        self._cached_rows = 0

    def _hold_rows(self, d2: int) -> frozenset[RowKey]:
        """Build customer-pad hold rows for ``[rb, d2)`` without the shared claim LRU.

        Equal to ``super().rows(Volume4D(dwell_shape, rb * dt, d2 * dt))`` for this untagged
        dwell volume, but long holds never enter the process-wide ``_cell_claims`` cache.
        """
        periods = terminal_claim_steps(self._rb * self._dt_s, d2 * self._dt_s, self.cfg)
        return frozenset(
            RowKey.cell(q, r, level, step)
            for q, r, level in self._dwell_cells
            for step in periods
        )

    def endpoint(self, origin: bool, stamp: float, level: int = 0) -> Volume4D:
        """Tag the origin hover cylinder so ``rows()`` prepends extra hold ``[rb, d_2)``."""
        vol = super().endpoint(origin, stamp, level)
        if not origin:
            return vol
        return _TakeoffHoldVolume(vol.shape, vol.t_start, vol.t_end, vol.terminal_id)

    def rows(self, volume: Volume4D) -> frozenset[RowKey]:
        """Include voluntary customer-pad hold rows ``[rb, d_2)`` on takeoff."""
        if not isinstance(volume, _TakeoffHoldVolume):
            return super().rows(volume)
        ckey = (float(volume.t_start), float(volume.t_end))
        cached = self._orig_rows_cache.get(ckey)
        if cached is not None:
            return cached
        base = super().rows(volume)
        d2 = int(round(float(volume.t_start) / self._dt_s))
        res = base if d2 <= self._rb else base | self._hold_rows(d2)
        self._orig_rows_cache[ckey] = res
        self._cached_rows += len(res)
        return res

    def canonical_route(self, column: Route, model: CostModel) -> Route | None:
        """Validate return route and attach voluntary customer-pad hold rows ``[rb, d_2)``."""
        key = (
            column.flight_id,
            column.departure_step,
            column.level,
            column.origin_lane_idx,
            column.dest_lane_idx,
            column.cell_path,
            model,
        )
        if key in self._canonical:
            return self._canonical[key]
        res = super().canonical_route(column, model)
        if res is None or column.departure_step <= self._rb:
            return res
        hold_vol = Volume4D(
            self._dwell_shape,  # type: ignore[arg-type]
            self._rb * self._dt_s,
            column.departure_step * self._dt_s,
        )
        if self._hits_static_wall(hold_vol):
            self._canonical[key] = None
            return None
        tagged = replace(res, claims=res.claims | self._hold_rows(column.departure_step))
        self._canonical[key] = tagged
        return tagged


class RoundTripZetaState:
    """Persistent 2-leg route graphs, sub-window views, and canonical caches for a round trip.

    Attributes
    ------------
    - fg (FlightGraph): authoritative round-trip flight domain (``fg.return_graph is not None``).
    - cfg (SimConfig): physical and reservation parameters shared by both legs.
    - row_index (RowIndex): registered terminal capacity lookup.
    - options (ZetaOptions): declared any-angle connection and search settings.
    - out_graph (RouteGraph): single-leg outbound ``RouteGraph``.
    - ret_master_graph (RouteGraph): widened single-leg return ``RouteGraph`` covering all
      reachable ``return_departure_step`` values across slowed/detoured outbound arrivals.
    """

    def __init__(
        self,
        fg: FlightGraph,
        cfg: SimConfig,
        row_index: RowIndex,
        options: ZetaOptions,
        endpoint_validator: Callable[[OperationalIntent], bool] | None = None,
        *,
        level: int | None = None,
    ) -> None:
        """Construct outbound and widened return single-leg ``RouteGraph`` authorities.

        Parameters
        ------------
        - fg (FlightGraph): round-trip flight graph with ``return_graph`` populated.
        - cfg (SimConfig): unchanged simulator configuration.
        - row_index (RowIndex): master terminal capacity authority.
        - options (ZetaOptions): Zeta search domain and optimization flags.
        - endpoint_validator (Callable | None): optional whole-intent validator.
        - level (int | None): fixed cruise level index for a single-level substate;
          ``None`` builds per-level substates when ``len(fg.levels) > 1``.

        Return
        --------
        - output (None): initializes persistent single-leg graphs and pad-dwell metadata.
        """
        req = fg.request
        if as_terminal(req.dest_terminal) is not None:
            raise NotImplementedError(
                f"flight {req.flight_id}: Zeta colgen round-trip itineraries require a "
                "non-terminal customer destination (dest_terminal is None)"
            )
        assert fg.return_graph is not None
        if level is None and len(fg.levels) > 1:
            substates = tuple(
                RoundTripZetaState(fg, cfg, row_index, options, endpoint_validator, level=lv)
                for lv in range(len(fg.levels))
            )
            self.__dict__.update(substates[0].__dict__)
            self.level: int | None = None
            self.substates: tuple[RoundTripZetaState, ...] | None = substates
            return
        lv = 0 if level is None else int(level)
        self.level = lv
        self.substates = None
        self.fg = fg
        self.cfg = cfg
        self.row_index = row_index
        self.options = options
        self.endpoint_validator = endpoint_validator
        self.dt_s = float(cfg.dt_s)
        self.turnaround_s = float(
            cfg.turnaround_s if req.turnaround_s is None else req.turnaround_s
        )
        out_fg = replace(fg, request=_outbound_request(req), return_graph=None)
        self.out_graph = RouteGraph(out_fg, cfg, row_index, options, active_levels=(lv,))
        self.out_graph._compact_geometry = {}  # type: ignore[attr-defined]

        sf = float(options.speed_fraction) if float(options.arrival_snap_s) > 0.0 else 0.0
        speed = float(cfg.nominal_speed_mps)
        ret_orig_climb_s = float(column_dwell_s(req.dest, None, cfg, fg.levels[lv]))
        out_dest_dwell_s = float(cfg.hover_time_s) + ret_orig_climb_s
        dag_longest = _forward_dag_longest_lengths(self.out_graph)
        min_landed_candidates: list[float] = []
        max_landed_candidates: list[float] = []
        for oi, orig_cell, orig_steps in self.out_graph.origins:
            for di, dest_cell in self.out_graph.destinations:
                if dag_longest and (orig_cell, dest_cell) not in dag_longest:
                    continue
                euclid_m = math.dist(
                    self.out_graph.point(orig_cell, lv), self.out_graph.point(dest_cell, lv),
                )
                max_len_m = self.out_graph.max_length
                if (orig_cell, dest_cell) in dag_longest:
                    max_len_m = min(max_len_m, dag_longest[(orig_cell, dest_cell)] + 1e-4)
                fold_m = self.out_graph.fold_length(oi, di)
                if math.isfinite(float(cfg.max_detour_factor)) and self.out_graph.reference > 1e-9:
                    if fold_m is not None:
                        detour_cap_m = (
                            max(0.0, float(cfg.max_detour_factor) * self.out_graph.reference - fold_m)
                            + 1e-4
                        )
                    else:
                        orig_pad_m = (
                            float(exit_radius(fg.origin_terminal, cfg))
                            if fg.origin_terminal is not None
                            else 0.0
                        )
                        detour_cap_m = (
                            float(cfg.max_detour_factor) * self.out_graph.reference
                            + orig_pad_m
                            + 1e-4
                        )
                    max_len_m = min(max_len_m, detour_cap_m)
                if euclid_m > max_len_m + 1e-3:
                    continue
                min_c_s = euclid_m / ((1.0 + max(0.0, sf)) * speed)
                min_landed_candidates.append(
                    (fg.base_step + fg.takeoff_steps[lv] + orig_steps) * self.dt_s
                    + min_c_s
                    + out_dest_dwell_s
                )
                max_parts = max(
                    1,
                    int(math.ceil(max_len_m / float(cfg.corridor_segment_len_m))) + 4,
                )
                max_c_s = (max_len_m / speed + max_parts * 1e-3) / max(1e-6, 1.0 - sf)
                max_landed_candidates.append(
                    (fg.base_step + fg.takeoff_steps[lv] + orig_steps) * self.dt_s
                    + max_c_s
                    + max(out_dest_dwell_s, float(cfg.time_buffer_s))
                )
        min_landed_s = min(
            min_landed_candidates,
            default=(fg.base_step + fg.takeoff_steps[lv]) * self.dt_s + out_dest_dwell_s,
        )
        max_landed_at_base_s = max(
            max_landed_candidates,
            default=(fg.base_step + fg.takeoff_steps[lv]) * self.dt_s
            + self.out_graph.max_length / speed
            + max(out_dest_dwell_s, float(cfg.time_buffer_s)),
        )
        self.min_rb = max(
            0,
            int(math.ceil((min_landed_s + self.turnaround_s) / self.dt_s - 1e-9)),
        )
        self.max_rb_at_base = max(
            self.min_rb,
            int(math.ceil((max_landed_at_base_s + self.turnaround_s) / self.dt_s + 1e-9)),
        )
        self.max_rb = self.max_rb_at_base + (fg.latest_departure_step - fg.base_step)
        self.max_d2 = self.max_rb + fg.max_ground_steps

        base_ret = fg.return_graph
        max_ret_cruise_s = (
            (base_ret.max_air_hops * self.out_graph.pitch) / float(cfg.nominal_speed_mps)
            + (2 * base_ret.max_air_hops + 4) * 1e-3
        ) / max(1e-6, 1.0 - sf)
        ret_dest_dwell_s = float(cfg.hover_time_s) + float(
            column_dwell_s(req.origin, fg.origin_terminal, cfg, fg.levels[lv])
        )
        self.ret_span_steps = max(
            base_ret.max_step - base_ret.latest_departure_step,
            base_ret.takeoff_steps[lv]
            + int(
                math.ceil(
                    (max_ret_cruise_s + max(ret_dest_dwell_s, float(cfg.time_buffer_s)))
                    / self.dt_s
                )
            )
            + 4,
        )
        ret_wide_fg = self._return_window(base_ret, self.min_rb, self.max_d2)
        self.ret_master_graph = RouteGraph(
            ret_wide_fg, ret_wide_fg._cfg, row_index, options, active_levels=(lv,),
        )
        self.ret_master_graph._compact_geometry = {}  # type: ignore[attr-defined]

        sample_dwell = ground_dwell_reservation(req.dest, 0.0, self.dt_s, cfg)
        self.dwell_shape = sample_dwell.shape
        self.dwell_spatial_cells = volume_spatial_cells(
            sample_dwell.shape, cfg, ground_pad_rows=fg.ground_pad_rows,
        )
        self.pad_cells_m1 = frozenset(
            (q, r)
            for q, r, level in self.dwell_spatial_cells
            if level == -1
        )
        origin_pad_disjoint = fg.origin_terminal is not None
        if not origin_pad_disjoint:
            orig_sample = ground_dwell_reservation(req.origin, 0.0, self.dt_s, cfg)
            orig_cells = {
                (q, r)
                for q, r, level in volume_spatial_cells(
                    orig_sample.shape, cfg, ground_pad_rows=fg.ground_pad_rows,
                )
                if level == -1
            }
            origin_pad_disjoint = self.pad_cells_m1.isdisjoint(orig_cells)
        self.pad_level_isolated = bool(fg.ground_pad_rows) and origin_pad_disjoint and (
            float(cfg.flight_levels_m[lv]) - float(cfg.corridor_height_m) / 2.0
            > float(cfg.ground_level_m) + float(cfg.ground_box_height_m) + 1e-8
        )
        self.ret_pre_rb_steps = max(
            0,
            int(math.ceil((float(cfg.time_buffer_s) - ret_orig_climb_s) / self.dt_s + 1e-9)),
        )
        self.out_turn_free_steps = (
            max(0, int(math.floor((self.turnaround_s - 1e-9) / self.dt_s)))
            if (self.pad_level_isolated and self.turnaround_s > 1e-9)
            else 0
        )
        self.strict_step_split = self.turnaround_s >= 0.0 and (
            ret_orig_climb_s >= float(cfg.time_buffer_s) - 1e-9
            or (
                self.pad_level_isolated
                and self.ret_pre_rb_steps <= self.out_turn_free_steps
            )
        )
        buf_steps = int(math.ceil(max(0.0, float(cfg.time_buffer_s)) / self.dt_s)) + 1
        self.min_out_step = max(0, fg.base_step - buf_steps)
        self.max_out_step = max(0, self.max_rb - 1)
        self.max_out_non_pad_step = max(0, self.max_rb - 1 - self.out_turn_free_steps)
        self.min_ret_step = max(0, self.min_rb - self.ret_pre_rb_steps)
        self.max_ret_step = ret_wide_fg.max_step + buf_steps

        # The endpoint proof applies only to these clocks and disjoint leg windows.
        check = bool(
            options.endpoint_dp_check and self.strict_step_split
            and cfg.dt_s == 4.0 and cfg.time_buffer_s == 4.0
        )
        self.exact_return_options = replace(options, endpoint_dp_check=check, early_return=False)
        self.early_hold_options = replace(
            self.exact_return_options, early_return=True, target_cutoff=True
        )
        self.exact_out_options = replace(self.exact_return_options, arrival_pruning="off")
        self.early_out_options = replace(self.exact_out_options, early_return=True)

        self._rt_canonical: dict[tuple[object, ...], Column | None] = {}
        self._out_landed_cache: dict[tuple[object, ...], tuple[float, int, int]] = {}
        self._out_takeoff_rows_cache: dict[int, frozenset[RowKey]] = {}
        self._ret_takeoff_rows_cache: dict[int, frozenset[RowKey]] = {}
        self._ret_land_rows_cache: dict[float, frozenset[RowKey]] = {}
        self._ret_fg_by_hi: dict[int, FlightGraph] = {self.max_d2: ret_wide_fg}
        self._ret_hold_subgraphs: OrderedDict[int, _ReturnHoldGraph] = OrderedDict()
        self._free_ret_cache: dict[CostModel, tuple[float, float, Route | None]] = {}
        self._free_ret_arr_offset_s: dict[CostModel, float] = {}
        max_wall_t = (self.max_ret_step + 4) * self.dt_s
        self.static_walls_permanent = all(
            float(w.t_start) <= 0.0 and float(w.t_end) >= max_wall_t
            for w in self.ret_master_graph.fg.static_walls
        )
        self.out_turn_graph = _OutboundTurnaroundGraph(
            out_fg,
            cfg,
            row_index,
            options,
            turnaround_s=self.turnaround_s,
            dwell_shape=self.dwell_shape,
            min_rb=self.min_rb,
            max_rb=self.max_rb,
            active_levels=(lv,),
        )
        _share_static_geometry(self.out_turn_graph, self.out_graph)

    def prepare(self, deadline: float | None = None) -> bool:
        """Prepare reverse-Dijkstra and corridor caches on both single-leg graphs."""
        if self.substates is not None:
            return all(sub.prepare(deadline) for sub in self.substates)
        ok_out = self.out_graph.prepare(deadline)
        _share_static_geometry(self.out_turn_graph, self.out_graph)
        ok_ret = self.ret_master_graph.prepare(deadline)
        return ok_out and ok_ret

    def _canonical_key(self, column: Column, model: CostModel) -> tuple[object, ...]:
        """Build the immutable lookup key for ``self._rt_canonical``."""
        return (
            column.flight_id,
            column.departure_step,
            column.level,
            column.origin_lane_idx,
            column.dest_lane_idx,
            column.cell_path,
            column.return_departure_step,
            column.return_origin_lane_idx,
            column.return_dest_lane_idx,
            column.return_cell_path,
            model,
        )

    def cache_certified_column(self, column: Column, model: CostModel) -> None:
        """Pre-warm ``_rt_canonical`` from a worker-certified round-trip ``Column``."""
        if self.substates is not None:
            if 0 <= column.level < len(self.substates):
                self.substates[column.level].cache_certified_column(column, model)
            return
        if column.is_round_trip and column.claims and column.level == self.level:
            self._rt_canonical[self._canonical_key(column, model)] = column

    def outbound_timing(
        self, out_route: Route, *, intent: OperationalIntent | None = None,
    ) -> tuple[float, int, int] | None:
        """Return ``(landed_s, s_arr_ceil, return_base_step)`` for a feasible outbound route.

        Parameters
        ------------
        - out_route (Route): single-leg outbound route candidate.
        - intent (OperationalIntent | None): its translated intent when already available.

        Return
        --------
        - output (tuple[float, int, int] | None): ``(landed_s, ceil(landed_s / dt), rb)``,
          or ``None`` when ``out_route`` fails single-leg translation.
        """
        key = (
            out_route.departure_step,
            out_route.level,
            out_route.origin_lane_idx,
            out_route.dest_lane_idx,
            out_route.cell_path,
        )
        cached = self._out_landed_cache.get(key)
        if cached is not None:
            return cached
        out_intent = intent if intent is not None else self.out_graph.intent(out_route)
        if not out_intent.accepted or not out_intent.volumes:
            return None
        landed_s = float(max(v.t_end for v in out_intent.volumes))
        s_arr = int(math.ceil(landed_s / self.dt_s - 1e-12))
        rb = int(math.ceil((landed_s + self.turnaround_s) / self.dt_s))
        res = (landed_s, s_arr, rb)
        self._out_landed_cache[key] = res
        return res

    def _translate_parts(
        self, out_intent: OperationalIntent, back_route: Route, landed_s: float,
    ) -> tuple[OperationalIntent, list[Volume4D] | None]:
        """Translate the return against the actual release and combine the accepted legs."""
        req = self.fg.request
        departure_s = landed_s + self.turnaround_s
        back_intent = anyangle_to_intent(
            back_route,
            _return_request(req, landed_s, departure_s),
            self.cfg,
            arrival_snap_s=self.options.arrival_snap_s,
            speed_fraction=self.options.speed_fraction,
        )
        if not back_intent.accepted or not back_intent.volumes:
            return replace(back_intent, request=req, planner="colgen"), None
        joined = _join_round_trip(req, self.cfg, out_intent, back_intent, landed_s)
        if joined is None:
            return _rejected(req, DenialReason.CONFLICT_FILED), None
        return joined

    def intent(self, column: Column) -> OperationalIntent:
        """Compose both any-angle legs and the customer-pad ground dwell into one intent."""
        if self.substates is not None:
            if not (0 <= column.level < len(self.substates)):
                return _rejected(self.fg.request, DenialReason.NO_PATH)
            return self.substates[column.level].intent(column)
        if column.return_departure_step is None or column.level != self.level:
            return _rejected(self.fg.request, DenialReason.NO_PATH)
        out_intent = self.out_graph.intent(_out_route_from_column(column))
        if not out_intent.accepted or not out_intent.volumes:
            return replace(out_intent, request=self.fg.request, planner="colgen")
        landed_s = float(max(v.t_end for v in out_intent.volumes))
        if column.return_departure_step < math.ceil((landed_s + self.turnaround_s) / self.dt_s):
            return _rejected(self.fg.request, DenialReason.BUDGET_EXCEEDED)
        return self._translate_parts(out_intent, _ret_route_from_column(column), landed_s)[0]

    def canonical_column(self, column: Column, model: CostModel) -> Column | None:
        """Validate both legs, pad dwell, budgets, and walls, returning canonical coefficients.

        Parameters
        ------------
        - column (Column): untrusted candidate round-trip column.
        - model (CostModel): active solve objective weights.

        Return
        --------
        - output (Column | None): validated canonical ``Column``, or ``None`` if infeasible.
        """
        if self.substates is not None:
            if not (0 <= column.level < len(self.substates)):
                return None
            return self.substates[column.level].canonical_column(column, model)
        if (
            column.return_departure_step is None
            or column.flight_id != self.fg.request.flight_id
            or column.level != self.level
        ):
            return None
        key = self._canonical_key(column, model)
        if key in self._rt_canonical:
            return self._rt_canonical[key]

        if len(self._rt_canonical) >= _RT_CANONICAL_CACHE_CAP:
            self._rt_canonical.clear()
        out_route = _out_route_from_column(column)
        out_canon = self.out_graph.canonical_route(out_route, model)
        if out_canon is None:
            self._rt_canonical[key] = None
            return None
        # Same return window as pricing and the DP domain: rb <= d2 <= rb + max_ground_steps.
        out_intent = self.out_graph.intent(out_route)
        timing = self.outbound_timing(out_route, intent=out_intent)
        if timing is None or not (
            timing[2] <= column.return_departure_step <= timing[2] + self.fg.max_ground_steps
        ):
            self._rt_canonical[key] = None
            return None
        back_route = _ret_route_from_column(column)
        ret_canon = self.ret_master_graph.canonical_route(back_route, model)
        if ret_canon is None:
            self._rt_canonical[key] = None
            return None

        composed, dwell = self._translate_parts(out_intent, back_route, timing[0])
        if (
            dwell is None
            or any(self.out_graph._hits_static_wall(v) for v in dwell)
            or (self.endpoint_validator is not None and not self.endpoint_validator(composed))
        ):
            self._rt_canonical[key] = None
            return None

        dwell_claims = (
            reservation_claims(
                dwell,
                self.cfg,
                row_index=self.row_index,
                protected_terminal_ids=self.out_graph.protected,
                ground_pad_rows=self.fg.ground_pad_rows,
            )
            if dwell
            else frozenset()
        )
        claims = out_canon.claims | dwell_claims | ret_canon.claims
        result = replace(column, delay_s=model.intent_cost(composed, self.cfg), claims=claims)
        self._rt_canonical[key] = result
        return result

    def seed_columns(
        self, params: ColGenParams, deadline: float | None = None,
    ) -> tuple[Column, ...]:
        """Build nominal base-departure round-trip seed columns across permitted lane pairs.

        Parameters
        ------------
        - params (ColGenParams): objective configuration for seed canonicalization.
        - deadline (float | None): optional monotonic ``time.perf_counter()`` cutoff.

        Return
        --------
        - output (tuple[Column, ...]): canonical nominal round-trip columns sorted by cost.
        """
        if self.substates is not None:
            all_cols: list[Column] = []
            for sub in self.substates:
                if deadline is not None and time.perf_counter() >= deadline:
                    break
                all_cols.extend(sub.seed_columns(params, deadline=deadline))
            all_cols.sort(key=lambda c: (c.delay_s, c.level, c.cell_path, c.return_cell_path))
            return tuple(all_cols)
        assert self.level is not None
        lv = self.level
        model = cost_model(self.cfg, params)
        out_seeds = self.out_graph.seed_routes(model, deadline)
        _share_static_geometry(self.out_turn_graph, self.out_graph)
        self.ret_master_graph.seed_routes(model, deadline)
        ret_paths = self.ret_master_graph._level_seeds(lv) or ()
        if not out_seeds or not ret_paths:
            return ()
        fid = self.fg.request.flight_id
        cols: list[Column] = []
        seen_raw: set[tuple[object, ...]] = set()
        primary_ret = ret_paths[0]
        primary_out = out_seeds[0]
        pairings: list[tuple[Route, tuple[int | None, int | None, tuple[Cell, ...]]]] = [
            (out_r, primary_ret) for out_r in out_seeds
        ]
        pairings.extend((primary_out, ret_p) for ret_p in ret_paths[1:])
        for out_route, (roi, rdi, ret_path) in pairings:
            if deadline is not None and time.perf_counter() >= deadline:
                break
            pair_key = (
                out_route.origin_lane_idx,
                out_route.dest_lane_idx,
                out_route.cell_path,
                roi,
                rdi,
                ret_path,
            )
            if pair_key in seen_raw:
                continue
            seen_raw.add(pair_key)
            timing = self.outbound_timing(out_route)
            if timing is None:
                continue
            _landed_s, _s_arr, rb = timing
            raw = Column(
                flight_id=fid,
                departure_step=out_route.departure_step,
                level=lv,
                origin_lane_idx=out_route.origin_lane_idx,
                dest_lane_idx=out_route.dest_lane_idx,
                cell_path=out_route.cell_path,
                delay_s=0.0,
                return_departure_step=rb,
                return_origin_lane_idx=roi,
                return_dest_lane_idx=rdi,
                return_cell_path=ret_path,
            )
            canon = self.canonical_column(raw, model)
            if canon is not None:
                cols.append(canon)
        cols.sort(key=lambda c: (c.delay_s, c.level, c.cell_path, c.return_cell_path))
        return tuple(cols)

    def shift_seed_column(
        self, base_col: Column, delta_steps: int, model: CostModel,
    ) -> Column | None:
        """Shift a round-trip seed forward by ``delta_steps`` preserving return pad slack."""
        if self.substates is not None:
            if not (0 <= base_col.level < len(self.substates)):
                return None
            return self.substates[base_col.level].shift_seed_column(base_col, delta_steps, model)
        if base_col.return_departure_step is None:
            return None
        out_route = _out_route_from_column(base_col)
        base_timing = self.outbound_timing(out_route)
        new_dep = base_col.departure_step + delta_steps
        shifted_out = replace(out_route, departure_step=new_dep)
        new_timing = self.outbound_timing(shifted_out)
        if base_timing is None or new_timing is None:
            new_ret_dep = base_col.return_departure_step + delta_steps
        else:
            pad_extra = max(0, base_col.return_departure_step - base_timing[2])
            new_ret_dep = new_timing[2] + pad_extra
        return self.canonical_column(
            replace(
                base_col,
                departure_step=new_dep,
                return_departure_step=new_ret_dep,
                claims=frozenset(),
            ),
            model,
        )

    def out_takeoff_rows(self, dep1: int) -> frozenset[RowKey]:
        """Return cached reservation rows claimed by the outbound takeoff at ``dep1``."""
        assert self.level is not None
        rows = self._out_takeoff_rows_cache.get(dep1)
        if rows is None:
            rows = self.out_graph.rows(self.out_graph.endpoint(True, dep1 * self.dt_s, self.level))
            self._out_takeoff_rows_cache[dep1] = rows
        return rows

    def ret_takeoff_rows(self, d2: int) -> frozenset[RowKey]:
        """Return cached reservation rows claimed by the return customer-pad takeoff at ``d2``."""
        assert self.level is not None
        rows = self._ret_takeoff_rows_cache.get(d2)
        if rows is None:
            rows = self.ret_master_graph.rows(
                self.ret_master_graph.endpoint(True, d2 * self.dt_s, self.level)
            )
            self._ret_takeoff_rows_cache[d2] = rows
        return rows

    def ret_land_rows(self, arr_s: float) -> frozenset[RowKey]:
        """Return cached reservation rows claimed by the return landing cylinder at ``arr_s``."""
        assert self.level is not None
        rows = self._ret_land_rows_cache.get(arr_s)
        if rows is None:
            rows = self.ret_master_graph.rows(
                self.ret_master_graph.endpoint(False, arr_s, self.level)
            )
            self._ret_land_rows_cache[arr_s] = rows
        return rows

    def _return_window(
        self, base: FlightGraph, first: int, last: int,
    ) -> FlightGraph:
        """Anchor a return search at its release and allow every departure in its window."""
        cfg = replace(
            self.cfg,
            max_ground_delay_s=max(float(self.cfg.max_ground_delay_s), (last - first + 2) * self.dt_s),
        )
        return replace(
            base,
            _cfg=cfg,
            request=replace(base.request, t_departure=_step_release_s(first, self.dt_s)),
            base_step=first,
            latest_departure_step=last,
            max_step=last + self.ret_span_steps,
        )

    def ret_hold_graph(self, rb: int) -> _ReturnHoldGraph:
        """Return a dual-independent `_ReturnHoldGraph` anchored at ``rb``."""
        cached = self._ret_hold_subgraphs.get(rb)
        if cached is not None:
            self._ret_hold_subgraphs.move_to_end(rb)
            return cached
        hi_d2 = min(self.max_d2, rb + self.fg.max_ground_steps)
        sub_fg = self._return_window(self.ret_master_graph.fg, rb, hi_d2)
        assert self.level is not None
        sub = _ReturnHoldGraph(
            sub_fg,
            sub_fg._cfg,
            self.row_index,
            self.options,
            rb=rb,
            dwell_shape=self.dwell_shape,
            dwell_cells=self.dwell_spatial_cells,
            active_levels=(self.level,),
        )
        _share_static_geometry(sub, self.ret_master_graph)
        self._ret_hold_subgraphs[rb] = sub
        while len(self._ret_hold_subgraphs) > _SUBGRAPH_CACHE_CAP:
            self._ret_hold_subgraphs.popitem(last=False)
        return sub

    def enforce_hold_row_budget(self) -> None:
        """Clear every hold subgraph's takeoff-row cache once their total exceeds the budget."""
        total = sum(g._cached_rows for g in self._ret_hold_subgraphs.values())
        if total > _HOLD_ROWS_CACHE_BUDGET:
            for g in self._ret_hold_subgraphs.values():
                g.clear_row_cache()


class _LegSearches:
    """Run the leg searches for one round trip under a shared expansion limit.

    Attributes
    ------------
    - rt (RoundTripZetaState): persistent graphs and search options.
    - params (ColGenParams): improvement and gain thresholds.
    - deadline (float | None): common monotonic cutoff.
    - values (dict): aggregated diagnostics for the pricing result.
    """

    def __init__(
        self,
        rt: RoundTripZetaState,
        params: ColGenParams,
        deadline: float | None,
        *,
        max_expansions_override: int | None = None,
    ) -> None:
        """Start a fresh budget without clearing any graph caches."""
        self.rt = rt
        self.params = params
        self.deadline = deadline
        self.max_expansions = (
            rt.options.max_expansions if max_expansions_override is None else max_expansions_override
        )
        self.values: dict[str, int | float] = {
            name: 0.0 if name.endswith(("_s", "_mass")) else 0
            for name in (*_SUMMED_SEARCH_COUNTERS, *_MAX_SEARCH_COUNTERS)
        }

    @property
    def remaining(self) -> int | None:
        """Count only priced expansions against the per-flight limit."""
        limit = self.max_expansions
        return None if limit is None else int(limit) - int(self.values["expanded"])

    def run(
        self,
        leg_graph: RouteGraph,
        leg_duals: Mapping[RowKey, float],
        leg_model: CostModel,
        target_cost: float | None,
        known_leg: Sequence[Route] = (),
        *,
        allow_early: bool = False,
        active_forbidden: AbstractSet[RowKey],
        hi_dep: int | None = None,
        count_budget: bool = True,
    ) -> SearchResult:
        """Temporarily cap one leg, then restore its graph and aggregate its diagnostics.

        Parameters
        ------------
        - leg_graph (RouteGraph): outbound, plain return or hold graph.
        - leg_duals (Mapping): prices assigned to this leg.
        - leg_model (CostModel): objective for this search.
        - target_cost (float | None): optional cutoff for early termination.
        - known_leg (Sequence[Route]): incumbent routes.
        - allow_early (bool): use target-based stopping rules.
        - active_forbidden (AbstractSet[RowKey]): unavailable capacity rows.
        - hi_dep (int | None): optional latest departure in this pass.
        - count_budget (bool): exclude the unpriced return template from the expansion limit.

        Return
        --------
        - output (SearchResult): leg result including its lower bound and merge error.
        """
        rt = self.rt
        remaining = self.remaining if count_budget else None
        if remaining is not None and remaining <= 0:
            return SearchResult(
                None, math.inf, -math.inf, False, "search_cap", 0, 0, 0.0,
                raw_lower_bound=-math.inf,
            )
        if leg_graph is rt.out_turn_graph:
            options = rt.early_out_options if allow_early else rt.exact_out_options
        else:
            options = rt.early_hold_options if allow_early else rt.exact_return_options
        if remaining is not None and options.max_expansions != remaining:
            options = replace(options, max_expansions=remaining)
        settings = SearchSettings(
            model=leg_model,
            epsilon=self.params.epsilon,
            target_cost=target_cost if target_cost is not None and math.isfinite(target_cost) else None,
            gain_stop=self.params.zeta_pricing_gain_stop,
        )
        saved_opt, saved_fg = leg_graph.options, leg_graph.fg
        try:
            leg_graph.options = options
            if hi_dep is not None:
                cache = (
                    leg_graph._fg_by_hi
                    if isinstance(leg_graph, (_OutboundTurnaroundGraph, _ReturnHoldGraph))
                    else rt._ret_fg_by_hi
                )
                if hi_dep not in cache:
                    span = saved_fg.max_step - saved_fg.latest_departure_step
                    cache[hi_dep] = replace(
                        saved_fg, latest_departure_step=hi_dep, max_step=hi_dep + span
                    )
                leg_graph.fg = cache[hi_dep]
            res = search(
                leg_graph, leg_duals, settings, known_routes=tuple(known_leg),
                forbidden_rows=active_forbidden, deadline=self.deadline,
            )
        finally:
            leg_graph.options, leg_graph.fg = saved_opt, saved_fg
        assert rt.level is not None
        if (
            leg_graph is rt.out_turn_graph
            and rt.out_graph._level_seeds(rt.level) is None
            and rt.out_turn_graph._level_seeds(rt.level) is not None
        ):
            # A worker can receive a stolen flight before its nominal seeds.
            rt.out_graph._set_level_seeds(
                rt.level, rt.out_turn_graph._level_seeds(rt.level) or (),
            )
        elif isinstance(leg_graph, _ReturnHoldGraph):
            _propagate_static_geometry(leg_graph, rt.ret_master_graph)
            rt.enforce_hold_row_budget()
        if count_budget:
            for name in _SUMMED_SEARCH_COUNTERS:
                self.values[name] += getattr(res, name)
            for name in _MAX_SEARCH_COUNTERS:
                self.values[name] = max(self.values[name], getattr(res, name))
        else:
            self.values["incumbent_setup_s"] += float(res.wall_s)
        return res


def _pad_step_tables_and_horizon(
    rt: RoundTripZetaState,
    duals: Mapping[RowKey, float],
    forbidden_rows: AbstractSet[RowKey],
) -> tuple[list[float], list[int], int]:
    """Precompute pad dwell step prefix sums, next-wall table, and max active step in one pass."""
    n_steps = rt.max_d2 + 4
    step_price = [0.0] * n_steps
    blocked = [False] * n_steps
    dwell_cells = rt.dwell_spatial_cells
    max_ret_s = rt.max_ret_step
    max_active_step = -1
    for row, val in duals.items():
        if val == 0.0:
            continue
        is_cell = row[0] == "cell"
        s_idx = int(row[4]) if is_cell else int(row[2])
        if s_idx <= max_ret_s and s_idx > max_active_step:
            max_active_step = s_idx
        if (
            dwell_cells
            and is_cell
            and 0 <= s_idx < n_steps
            and (row[1], row[2], row[3]) in dwell_cells
        ):
            step_price[s_idx] += float(val)
    for row in forbidden_rows:
        is_cell = row[0] == "cell"
        s_idx = int(row[4]) if is_cell else int(row[2])
        if s_idx <= max_ret_s and s_idx > max_active_step:
            max_active_step = s_idx
        if (
            dwell_cells
            and is_cell
            and 0 <= s_idx < n_steps
            and (row[1], row[2], row[3]) in dwell_cells
        ):
            blocked[s_idx] = True
    prefix = [0.0] * (n_steps + 1)
    for s in range(n_steps):
        prefix[s + 1] = prefix[s] + step_price[s]
    next_wall = [n_steps] * (n_steps + 1)
    cur = n_steps
    for s in range(n_steps - 1, -1, -1):
        if blocked[s]:
            cur = s
        next_wall[s] = cur
    return prefix, next_wall, max_active_step


def _partition_duals_for_lower_bound(
    rt: RoundTripZetaState,
    duals: Mapping[RowKey, float],
) -> tuple[Mapping[RowKey, float], Mapping[RowKey, float], tuple[tuple[RowKey, float], ...]]:
    """Partition duals between outbound+turnaround and hold+return with zero positive overcount."""
    if rt.strict_step_split or not duals:
        return duals, duals, ()
    duals_ret: dict[RowKey, float] = {}
    overlaps: list[tuple[RowKey, float]] = []
    min_ret = rt.min_ret_step
    max_out = rt.max_out_non_pad_step if rt.pad_level_isolated else rt.max_out_step
    for row, price in duals.items():
        val = float(price)
        if val == 0.0:
            continue
        is_cell = row[0] == "cell"
        s_idx = int(row[4]) if is_cell else int(row[2])
        is_isolated_pad = is_cell and row[3] == -1 and rt.pad_level_isolated
        if (
            not is_isolated_pad
            and rt.min_out_step <= s_idx <= max_out
            and min_ret <= s_idx <= rt.max_ret_step
            and val > 0.0
        ):
            overlaps.append((row, val))
        else:
            duals_ret[row] = val
    return duals, duals_ret, tuple(overlaps)


def price_round_trip_zeta(
    graph: RouteGraph,
    rt: RoundTripZetaState,
    duals: Mapping[RowKey, float],
    pi_f: float,
    params: ColGenParams,
    *,
    known_columns: Sequence[Column] = (),
    forbidden_rows: AbstractSet[RowKey] = frozenset(),
    deadline: float | None = None,
) -> ZetaPricingResult:
    """Price one round-trip flight with 2-leg Zeta* searches and certified dual bounds.

    When the outbound and return reservation windows can overlap (``strict_step_split`` is
    False, e.g. ``time_buffer_s`` longer than turnaround plus climb), positive duals on the
    overlap are split conservatively between legs; the bound stays sound but may end
    ``decomposition_gap`` instead of certifying zero gap.

    Parameters
    ------------
    - graph (RouteGraph): outer ``ZetaGraph`` facade owning ``_forward_topology`` flags.
    - rt (RoundTripZetaState): persistent outbound/return ``RouteGraph``s and caches.
    - duals (Mapping[RowKey, float]): signed master capacity row duals.
    - pi_f (float): flight Packing constraint dual.
    - params (ColGenParams): objective weights, improvement tolerance, and gain-stop settings.
    - known_columns (Sequence[Column]): master pool columns for this flight.
    - forbidden_rows (AbstractSet[RowKey]): saturated capacity rows from fixed claims.
    - deadline (float | None): monotonic ``time.perf_counter()`` cutoff.

    Return
    --------
    - output (ZetaPricingResult): winning round-trip ``Column``, reduced cost, certified
      ``upper_bound``, and aggregated search diagnostics.
    """
    from .zeta import ZetaPricingResult

    if rt.substates is None:
        res, _raw_lb = _price_round_trip_zeta_level(
            graph,
            rt,
            duals,
            pi_f,
            params,
            known_columns=known_columns,
            forbidden_rows=forbidden_rows,
            deadline=deadline,
        )
        return res

    started = time.perf_counter()
    if not math.isfinite(pi_f):
        raise ValueError("flight dual must be finite")
    model = cost_model(rt.cfg, params)
    nz_duals = {r: v for r, v in duals.items() if v != 0.0}
    margin = params.M - pi_f
    early_return = bool(rt.options.early_return)
    agg: dict[str, int | float] = {
        name: 0.0 if name.endswith(("_s", "_mass")) else 0
        for name in (*_SUMMED_SEARCH_COUNTERS, *_MAX_SEARCH_COUNTERS)
    }
    best_col: Column | None = None
    best_cost = math.inf
    best_rc = -math.inf
    all_known_set: set[Column] = set()
    for col in known_columns:
        if deadline is not None and time.perf_counter() >= deadline:
            return ZetaPricingResult(
                column=best_col,
                reduced_cost=best_rc,
                upper_bound=math.inf,
                complete=False,
                reason="deadline",
                wall_s=time.perf_counter() - started,
                merge_error_bound=0.0,
                **agg,  # type: ignore[arg-type]
            )
        if not (0 <= col.level < len(rt.substates)):
            continue
        canon = rt.substates[col.level].canonical_column(col, model)
        if canon is None or not canon.claims.isdisjoint(forbidden_rows):
            continue
        all_known_set.add(canon)
        dual_sum = math.fsum(nz_duals.get(r, 0.0) for r in canon.claims)
        total_cost = canon.delay_s + dual_sum
        rc = model.reduced_cost(
            benefit=params.M, cost=canon.delay_s, dual_cost=dual_sum, pi_f=pi_f,
        )
        if total_cost < best_cost - 1e-12 or (
            abs(total_cost - best_cost) <= 1e-12 and rc > best_rc
        ):
            best_col = canon
            best_cost = total_cost
            best_rc = rc

    global_lb = math.inf
    global_merge_err = 0.0
    all_complete = True
    exit_reason = ""
    remaining_exp = rt.options.max_expansions

    for sub in rt.substates:
        assert sub.level is not None
        known_lv = tuple(c for c in known_columns if c.level == sub.level)
        # In early-return mode, keep prior_best unbounded so a known improving column
        # on an earlier level cannot close a later level before it checks for a new column.
        sub_res, sub_raw_lb = _price_round_trip_zeta_level(
            graph,
            sub,
            nz_duals,
            pi_f,
            params,
            known_columns=known_lv,
            forbidden_rows=forbidden_rows,
            deadline=deadline,
            prior_best_cost=math.inf if early_return else best_cost,
            prior_best_rc=-math.inf if early_return else best_rc,
            max_expansions_override=remaining_exp,
        )
        for name in _SUMMED_SEARCH_COUNTERS:
            agg[name] += getattr(sub_res, name)
        for name in _MAX_SEARCH_COUNTERS:
            agg[name] = max(agg[name], getattr(sub_res, name))
        if remaining_exp is not None:
            remaining_exp = max(0, remaining_exp - sub_res.expanded)
        if sub_res.merge_error_bound > global_merge_err:
            global_merge_err = sub_res.merge_error_bound
        if sub_raw_lb < global_lb:
            global_lb = sub_raw_lb
        if sub_res.column is not None:
            sub_total = margin - sub_res.reduced_cost
            if sub_total < best_cost - 1e-12 or (
                abs(sub_total - best_cost) <= 1e-12 and sub_res.reduced_cost > best_rc
            ):
                best_col = sub_res.column
                best_cost = sub_total
                best_rc = sub_res.reduced_cost
        if not sub_res.complete:
            all_complete = False
            if not exit_reason:
                exit_reason = sub_res.reason
        if sub_res.reason == "deadline":
            return ZetaPricingResult(
                column=best_col,
                reduced_cost=best_rc,
                upper_bound=math.inf,
                complete=False,
                reason="deadline",
                wall_s=time.perf_counter() - started,
                merge_error_bound=global_merge_err,
                **agg,  # type: ignore[arg-type]
            )
        if (
            early_return
            and sub_res.reason == "improving_column"
            and sub_res.column is not None
            and sub_res.column not in all_known_set
        ):
            upper = (
                math.inf
                if sub is not rt.substates[-1]
                else max(best_rc, sub_res.reduced_cost, margin - min(global_lb, best_cost))
            )
            if global_merge_err > 0.0 and math.isfinite(upper):
                upper = math.nextafter(upper + global_merge_err, math.inf)
            return ZetaPricingResult(
                column=sub_res.column,
                reduced_cost=sub_res.reduced_cost,
                upper_bound=upper,
                complete=False,
                reason="improving_column",
                wall_s=time.perf_counter() - started,
                merge_error_bound=global_merge_err,
                **agg,  # type: ignore[arg-type]
            )
        if remaining_exp is not None and remaining_exp <= 0 and sub is not rt.substates[-1]:
            all_complete = False
            exit_reason = exit_reason or "search_cap"
            global_lb = -math.inf
            break

    upper = max(best_rc, margin - min(global_lb, best_cost))
    if global_merge_err > 0.0 and math.isfinite(upper):
        upper = math.nextafter(upper + global_merge_err, math.inf)
    if all_complete:
        if best_col is not None:
            reason = "no_improvement" if (early_return and upper <= params.epsilon + 1e-9) else "optimal"
        else:
            reason = "no_improvement" if early_return else "infeasible"
    else:
        reason = exit_reason or "decomposition_gap"
    return ZetaPricingResult(
        column=best_col,
        reduced_cost=best_rc,
        upper_bound=upper,
        complete=all_complete,
        reason=reason,
        wall_s=time.perf_counter() - started,
        merge_error_bound=global_merge_err,
        **agg,  # type: ignore[arg-type]
    )


def _price_round_trip_zeta_level(
    graph: RouteGraph,
    rt: RoundTripZetaState,
    duals: Mapping[RowKey, float],
    pi_f: float,
    params: ColGenParams,
    *,
    known_columns: Sequence[Column] = (),
    forbidden_rows: AbstractSet[RowKey] = frozenset(),
    deadline: float | None = None,
    prior_best_cost: float = math.inf,
    prior_best_rc: float = -math.inf,
    max_expansions_override: int | None = None,
) -> tuple[ZetaPricingResult, float]:
    """Price one fixed cruise level of a round-trip flight with 2-leg Zeta* searches."""
    from .zeta import ZetaPricingResult

    assert rt.level is not None
    lv = rt.level
    started = time.perf_counter()
    if not math.isfinite(pi_f):
        raise ValueError("flight dual must be finite")
    # Every leg search and bound table rescans the price map; zero prices never change a cost.
    duals = {row: val for row, val in duals.items() if val != 0.0}
    model = cost_model(rt.cfg, params)
    margin = params.M - pi_f
    early_return = bool(rt.options.early_return)
    legs = _LegSearches(rt, params, deadline, max_expansions_override=max_expansions_override)

    best_col: Column | None = None
    best_cost = math.inf
    best_rc = -math.inf
    known_set: set[Column] = set()
    known_out_routes: list[Route] = []
    seen_out_keys: set[tuple[object, ...]] = set()
    known_ret_by_d2: dict[int, list[Route]] = {}
    seen_ret_keys: set[tuple[object, ...]] = set()
    # Cheapest composite total seen per single-leg route, used to rank pairing candidates.
    leg_best_cost: dict[tuple[bool, tuple[object, ...]], float] = {}

    def _leg_key(route: Route) -> tuple[object, ...]:
        """Identify a single-leg route by departure, lanes, and cell path."""
        return (route.departure_step, route.origin_lane_idx, route.dest_lane_idx, route.cell_path)

    def _top_routes(routes: Sequence[Route], outbound: bool) -> Sequence[Route]:
        """Keep the ``_PAIR_TOP_K`` known routes with the cheapest composites (stable ties)."""
        if len(routes) <= _PAIR_TOP_K:
            return tuple(routes)
        return heapq.nsmallest(
            _PAIR_TOP_K,
            routes,
            key=lambda r: leg_best_cost.get((outbound, _leg_key(r)), math.inf),
        )

    def _consider_column(raw_col: Column, *, is_known: bool = False) -> Column | None:
        """Canonicalize ``raw_col``, check walls, and update the incumbent best composite."""
        nonlocal best_col, best_cost, best_rc
        canon = rt.canonical_column(raw_col, model)
        if canon is None:
            return None
        if is_known:
            known_set.add(canon)
        if not canon.claims.isdisjoint(forbidden_rows):
            return None
        dual_sum = math.fsum(duals.get(row, 0.0) for row in canon.claims)
        total_cost = canon.delay_s + dual_sum
        rc = model.reduced_cost(
            benefit=params.M, cost=canon.delay_s, dual_cost=dual_sum, pi_f=pi_f,
        )
        if total_cost < best_cost - 1e-12 or (
            abs(total_cost - best_cost) <= 1e-12 and rc > best_rc
        ):
            best_col = canon
            best_cost = total_cost
            best_rc = rc
        out_r = _out_route_from_column(canon)
        out_k = _leg_key(out_r)
        if total_cost < leg_best_cost.get((True, out_k), math.inf):
            leg_best_cost[(True, out_k)] = total_cost
        if out_k not in seen_out_keys:
            seen_out_keys.add(out_k)
            known_out_routes.append(out_r)
        ret_r = _ret_route_from_column(canon)
        ret_k = _leg_key(ret_r)
        if total_cost < leg_best_cost.get((False, ret_k), math.inf):
            leg_best_cost[(False, ret_k)] = total_cost
        if ret_k not in seen_ret_keys:
            seen_ret_keys.add(ret_k)
            known_ret_by_d2.setdefault(ret_r.departure_step, []).append(ret_r)
        return canon

    inc_started = time.perf_counter()
    for col in known_columns:
        if deadline is not None and time.perf_counter() >= deadline:
            return (
                ZetaPricingResult(
                    best_col,
                    best_rc,
                    math.inf,
                    False,
                    "deadline",
                    0,
                    0,
                    time.perf_counter() - started,
                ),
                -math.inf,
            )
        _consider_column(col, is_known=True)
    if best_col is None:
        for seed_col in rt.seed_columns(params, deadline=deadline):
            _consider_column(seed_col, is_known=False)
    legs.values["incumbent_setup_s"] += time.perf_counter() - inc_started

    def _upper_bound(lower_bound: float, merge_err: float) -> float:
        """Round the reported gain bound outward after including the best known column."""
        upper = max(best_rc, margin - min(lower_bound, best_cost))
        if merge_err > 0.0 and math.isfinite(upper):
            return math.nextafter(upper + merge_err, math.inf)
        return upper

    def _gain_stop(lower_bound: float, merge_err: float) -> bool:
        """Apply the gain threshold to the same bound reported to the solver."""
        return (
            early_return
            and params.zeta_pricing_gain_stop > 0.0
            and _upper_bound(lower_bound, merge_err) < params.zeta_pricing_gain_stop
        )

    def _build_result(
        reason: str, lower_bound: float = -math.inf, merge_err: float = 0.0,
        *, complete: bool = False,
    ) -> tuple[ZetaPricingResult, float]:
        """Report the best column, its pricing certificate, and work across both legs."""
        if (
            hasattr(rt.out_turn_graph, "_forward_topology")
            or hasattr(rt.out_graph, "_forward_topology")
            or hasattr(rt.ret_master_graph, "_forward_topology")
        ):
            graph._rt_topology_built = True  # type: ignore[attr-defined]
        return (
            ZetaPricingResult(
                column=best_col,
                reduced_cost=best_rc,
                upper_bound=_upper_bound(lower_bound, merge_err),
                complete=complete,
                reason=reason,
                wall_s=time.perf_counter() - started,
                merge_error_bound=merge_err,
                **legs.values,  # type: ignore[arg-type]
            ),
            min(lower_bound, best_cost),
        )

    if deadline is not None and time.perf_counter() >= deadline:
        return _build_result("deadline")

    pad_prefix, pad_next_wall, max_active_step = _pad_step_tables_and_horizon(
        rt, duals, forbidden_rows,
    )
    duals_out_base, duals_ret_lb, overlap_rows = _partition_duals_for_lower_bound(rt, duals)

    def _try_compose(out_route: Route, ret_route: Route) -> Column | None:
        """Compose ``(out_route, ret_route)`` if ``d_2`` fits ``out_route``'s turnaround window."""
        timing = rt.outbound_timing(out_route)
        if timing is None:
            return None
        landed_s, _s_arr, rb = timing
        d2 = ret_route.departure_step
        if d2 < rb or d2 > rb + rt.fg.max_ground_steps:
            return None
        s_land_floor = max(0, int(math.floor(landed_s / rt.dt_s)))
        if d2 > s_land_floor and pad_next_wall[min(s_land_floor, len(pad_next_wall) - 1)] < d2:
            return None
        raw = Column(
            flight_id=rt.fg.request.flight_id,
            departure_step=out_route.departure_step,
            level=out_route.level,
            origin_lane_idx=out_route.origin_lane_idx,
            dest_lane_idx=out_route.dest_lane_idx,
            cell_path=out_route.cell_path,
            delay_s=0.0,
            return_departure_step=d2,
            return_origin_lane_idx=ret_route.origin_lane_idx,
            return_dest_lane_idx=ret_route.dest_lane_idx,
            return_cell_path=ret_route.cell_path,
        )
        return _consider_column(raw, is_known=False)

    def _has_new_improver() -> bool:
        """Return True when ``best_col`` is a new master-improving column."""
        return (
            best_col is not None
            and best_col not in known_set
            and _improves_margin(
                best_col.delay_s,
                best_cost - best_col.delay_s,
                model=model,
                params=params,
                pi_f=pi_f,
            )
        )

    def _bound_closes(raw_lb: float, m_err: float) -> tuple[bool, str]:
        """Check whether ``raw_lb`` (with ``m_err``) closes the search certificate."""
        # Closing a certificate tests the remaining search space before taking
        # the maximum with the incumbent. Merging may leave that test undecided.
        eff_best_cost = min(best_cost, prior_best_cost)
        eff_best_rc = max(best_rc, prior_best_rc)
        rem_no_merge = margin - min(raw_lb, eff_best_cost)
        rem_with_merge = (
            math.nextafter(rem_no_merge + m_err, math.inf) if m_err > 0.0 else rem_no_merge
        )
        if early_return and not _has_new_improver():
            if max(eff_best_rc, rem_with_merge) <= params.epsilon + 1e-9:
                return True, "no_improvement"
            if m_err > 0.0 and max(eff_best_rc, rem_no_merge) <= params.epsilon + 1e-9:
                return False, "merge_uncertainty"
        if best_col is not None or math.isfinite(prior_best_cost):
            if rem_with_merge <= eff_best_rc + 1e-7 + 1e-9:
                return True, "optimal"
            if m_err > 0.0 and rem_no_merge <= eff_best_rc + 1e-7 + 1e-9:
                return False, "merge_uncertainty"
        elif raw_lb == math.inf:
            return True, "no_improvement" if early_return else "infeasible"
        return False, ""

    if rt.out_turn_graph._level_seeds(lv) is None and rt.out_graph._level_seeds(lv) is not None:
        _share_static_geometry(rt.out_turn_graph, rt.out_graph)

    out_neg_floor = math.fsum(v for v in duals_out_base.values() if v < 0.0)
    ret_neg_floor = math.fsum(v for v in duals_ret_lb.values() if v < 0.0)
    max_p_idx = len(pad_prefix) - 1
    pad_neg_floor = math.fsum(
        min(0.0, pad_prefix[s + 1] - pad_prefix[s]) for s in range(max_p_idx)
    )
    d2_free = max(rt.min_rb, max_active_step + rt.ret_pre_rb_steps + 1)

    # --- Search A: Global return air+dual lower bound ---
    free_entry = rt._free_ret_cache.get(model) if rt.static_walls_permanent else None
    if free_entry is None and rt.static_walls_permanent:
        seed_ret_one = [
            Route(rt.fg.request.flight_id, rt.min_rb, lv, roi, rdi, rpath, 0.0)
            for roi, rdi, rpath in (rt.ret_master_graph._level_seeds(lv) or ())[:4]
        ]
        res_free = legs.run(
            rt.ret_master_graph,
            {},
            model,
            None,
            seed_ret_one,
            allow_early=False,
            active_forbidden=frozenset(),
            hi_dep=rt.min_rb,
            count_budget=False,
        )
        if res_free.reason == "deadline":
            return _build_result("deadline")
        is_free_complete = res_free.complete or res_free.reason == "merge_uncertainty"
        if is_free_complete:
            free_entry = (
                res_free.raw_lower_bound,
                res_free.merge_error_bound,
                res_free.route,
            )
            rt._free_ret_cache[model] = free_entry
            if res_free.route is not None:
                f_int = rt.ret_master_graph.intent(res_free.route)
                if f_int.accepted and f_int.volumes:
                    rt._free_ret_arr_offset_s[model] = (
                        float(f_int.volumes[-1].t_start) - rt.min_rb * rt.dt_s
                    )

    capped_reason: str | None = None
    ret0_route: Route | None = None
    if (
        free_entry is not None
        and ret_neg_floor == 0.0
        and d2_free <= rt.max_d2
    ):
        l_ret0_raw, err_ret0, free_tmpl = free_entry
        if l_ret0_raw == math.inf:
            return _build_result(
                "no_improvement" if early_return else "infeasible", math.inf, complete=True,
            )
        if free_tmpl is not None:
            ret0_route = replace(free_tmpl, departure_step=d2_free)
    else:
        search_a_hi = min(rt.max_d2, d2_free) if rt.static_walls_permanent else rt.max_d2
        tiny_wg = 1e-12
        ret_zero_model = replace(model, ground_weight=tiny_wg)
        ret0_wg_slack = tiny_wg * max(0, search_a_hi - rt.min_rb) * rt.dt_s
        all_known_ret = [
            r
            for d2_k, group in known_ret_by_d2.items()
            if d2_k <= search_a_hi
            for r in group
        ]
        if free_entry is not None and free_entry[2] is not None and d2_free <= search_a_hi:
            all_known_ret.append(replace(free_entry[2], departure_step=d2_free))
        res_ret0 = legs.run(
            rt.ret_master_graph,
            duals_ret_lb,
            ret_zero_model,
            None,
            all_known_ret,
            allow_early=False,
            active_forbidden=forbidden_rows,
            hi_dep=search_a_hi,
        )
        if res_ret0.reason == "deadline":
            return _build_result("deadline")
        if res_ret0.raw_lower_bound == math.inf and res_ret0.complete:
            return _build_result(
                "no_improvement" if early_return else "infeasible", math.inf, complete=True,
            )
        l_ret0_raw = res_ret0.raw_lower_bound - ret0_wg_slack
        err_ret0 = res_ret0.merge_error_bound
        ret0_route = res_ret0.route
        if not res_ret0.complete and res_ret0.reason != "merge_uncertainty":
            capped_reason = res_ret0.reason

    quick_global_lb = out_neg_floor + pad_neg_floor + l_ret0_raw
    true_wg_step = model.ground_weight * rt.dt_s
    wg_step = max(1e-6, true_wg_step)
    buf_free_steps = int(math.ceil(max(0.0, float(rt.cfg.time_buffer_s)) / rt.dt_s)) + 1
    d1_free = max(rt.fg.base_step, max_active_step + buf_free_steps)

    def _ensure_out_seeds() -> tuple[tuple[int | None, int | None, tuple[Cell, ...]], ...]:
        """Materialize outbound nominal seeds once and share them across outbound graphs."""
        if rt.out_graph._level_seeds(lv) is None:
            turn_seeds = rt.out_turn_graph._level_seeds(lv)
            if turn_seeds is not None:
                rt.out_graph._set_level_seeds(lv, turn_seeds)
            else:
                rt.out_graph.seed_routes(model, deadline)
                _share_static_geometry(rt.out_turn_graph, rt.out_graph)
        return rt.out_graph._level_seeds(lv) or ()

    # Probe free-sky shifted seed if all known incumbents are heavily dual-penalized,
    # keeping Search B's root horizon tight without pre-empting cheaper spatial detours.
    if (
        d1_free <= rt.fg.latest_departure_step
        and best_cost > true_wg_step * (d1_free - rt.fg.base_step) + 120.0
        and free_entry is not None
        and free_entry[2] is not None
    ):
        out_seeds_now = _ensure_out_seeds()
        if out_seeds_now:
            oi0, di0, path0 = out_seeds_now[0]
            probe_out = Route(rt.fg.request.flight_id, d1_free, lv, oi0, di0, path0, 0.0)
            t_probe = rt.outbound_timing(probe_out)
            if t_probe is not None and t_probe[2] <= rt.max_d2:
                _try_compose(probe_out, replace(free_entry[2], departure_step=t_probe[2]))

    if ret0_route is not None and ret0_route.departure_step < d2_free:
        for out_r in _top_routes(known_out_routes, True):
            _try_compose(out_r, ret0_route)
        d2_target = ret0_route.departure_step
        for oi, di, o_path in _ensure_out_seeds()[:2]:
            base_r = Route(rt.fg.request.flight_id, rt.fg.base_step, lv, oi, di, o_path, 0.0)
            t0 = rt.outbound_timing(base_r)
            if t0 is None:
                continue
            dep1_cand = min(
                rt.fg.latest_departure_step,
                max(rt.fg.base_step, rt.fg.base_step + d2_target - t0[2]),
            )
            _try_compose(
                Route(rt.fg.request.flight_id, dep1_cand, lv, oi, di, o_path, 0.0),
                ret0_route,
            )

    # --- Initialize 1D continuation lower bound Cont_LB[rb] for each integer rb ---
    active_d2_scan_hi = (
        min(rt.max_d2, d2_free)
        if (rt.static_walls_permanent and ret_neg_floor == 0.0)
        else rt.max_d2
    )
    ret_d2_lb: dict[int, float] = {}
    for d2 in range(rt.min_rb, active_d2_scan_hi + 1):
        t_rows = rt.ret_takeoff_rows(d2)
        if not t_rows.isdisjoint(forbidden_rows):
            ret_d2_lb[d2] = math.inf
            continue
        t_pos = math.fsum(
            v for r in t_rows if (v := duals_ret_lb.get(r, 0.0)) > 0.0
        )
        ret_d2_lb[d2] = max(l_ret0_raw, t_pos + ret_neg_floor)

    cont_raw_lb: dict[int, float] = {}
    exact_pad_split = rt.strict_step_split or rt.pad_level_isolated
    can_truncate_free_tail = (
        rt.static_walls_permanent and ret_neg_floor == 0.0 and pad_neg_floor == 0.0
    )
    for rb_k in range(rt.min_rb, rt.max_rb + 1):
        if can_truncate_free_tail and rb_k >= d2_free:
            cont_raw_lb[rb_k] = l_ret0_raw
            continue
        d2_lim = min(
            rt.max_d2,
            rb_k + rt.fg.max_ground_steps,
            pad_next_wall[min(rb_k, len(pad_next_wall) - 1)],
        )
        scan_hi = min(d2_lim, max(rb_k, d2_free)) if can_truncate_free_tail else d2_lim
        best_c = math.inf
        for d2 in range(rb_k, scan_hi + 1):
            r_lb = ret_d2_lb.get(d2, l_ret0_raw)
            if r_lb == math.inf:
                continue
            raw_hold = pad_prefix[min(d2, max_p_idx)] - pad_prefix[min(rb_k, max_p_idx)]
            hold_dual = raw_hold if exact_pad_split else min(0.0, raw_hold)
            cand = model.ground_weight * (d2 - rb_k) * rt.dt_s + hold_dual + r_lb
            if cand < best_c:
                best_c = cand
        cont_raw_lb[rb_k] = best_c

    max_cont_err = err_ret0
    # Membership marks a settled return window, including windows with no route.
    exact_rb: dict[int, Route | None] = {}
    rb_probe_count: dict[int, int] = {}
    rb_last_target: dict[int, float] = {}
    shared_hold_duals: dict[RowKey, float] | None = (
        dict(duals_ret_lb) if overlap_rows else None
    )

    snap_pad = 1e-4 if rt.options.price_snap else 0.0

    def _active_eff_margin() -> float:
        """Return the active composite margin above which routes cannot improve."""
        eff_best_cost = min(best_cost, prior_best_cost)
        if early_return:
            return min(margin, eff_best_cost) if _has_new_improver() else margin
        return eff_best_cost + params.epsilon if math.isfinite(eff_best_cost) else math.inf

    def _finalize_benders_exit(final_lb: float, final_err: float) -> tuple[ZetaPricingResult, float]:
        """Select the exact completion flag and reason for the achieved global bound."""
        closed, reason = _bound_closes(final_lb, final_err)
        if not reason:
            if early_return and _has_new_improver():
                reason = "improving_column"
            elif capped_reason is not None:
                reason = capped_reason
            elif _gain_stop(final_lb, final_err):
                reason = "gain_bound"
            else:
                reason = "decomposition_gap"
        return _build_result(reason, final_lb, final_err, complete=closed)

    def _evaluate_rb_continuation(
        rb_val: int,
        lb_out_for_rb: float,
        c_out_actual: float,
        out_cand_for_rb: Route,
    ) -> bool:
        """Solve `_ReturnHoldGraph` at ``rb_val`` with target pruning and update ``cont_raw_lb``."""
        nonlocal max_cont_err, capped_reason
        if can_truncate_free_tail and rb_val >= d2_free and free_entry is not None:
            free_lb, free_err, free_tmpl = free_entry
            if free_err > max_cont_err:
                max_cont_err = free_err
            cont_raw_lb[rb_val] = max(cont_raw_lb.get(rb_val, -math.inf), free_lb)
            exact_rb[rb_val] = (
                replace(free_tmpl, departure_step=rb_val) if free_tmpl is not None else None
            )
            return False
        hi_static = min(rt.max_d2, rb_val + rt.fg.max_ground_steps)
        d2_lim = min(
            hi_static,
            pad_next_wall[min(rb_val, len(pad_next_wall) - 1)],
        )
        if can_truncate_free_tail:
            d2_lim = min(d2_lim, max(rb_val, d2_free))
        if d2_lim < rb_val:
            exact_rb[rb_val] = None
            cont_raw_lb[rb_val] = math.inf
            return False
        hold_graph = rt.ret_hold_graph(rb_val)
        if shared_hold_duals is None:
            hold_duals: Mapping[RowKey, float] = duals_ret_lb
        else:
            lo_ov = max(0, rb_val - rt.ret_pre_rb_steps)
            hi_ov = max(0, rb_val - rt.out_turn_free_steps)
            for o_row, o_val in overlap_rows:
                s_ov = int(o_row[4]) if o_row[0] == "cell" else int(o_row[2])
                if lo_ov <= s_ov < hi_ov:
                    shared_hold_duals.pop(o_row, None)
                else:
                    shared_hold_duals[o_row] = o_val
            hold_duals = shared_hold_duals
        known_sub = [
            r for d2 in range(rb_val, d2_lim + 1) for r in known_ret_by_d2.get(d2, ())
        ]
        if known_sub and known_out_routes:
            top_sub = _top_routes(known_sub, False)
            for o_r in _top_routes(known_out_routes, True):
                for k_ret in top_sub:
                    _try_compose(o_r, k_ret)
            if early_return and _has_new_improver():
                return False
        eff_m = _active_eff_margin()
        target_max = (
            eff_m - lb_out_for_rb + max_cont_err + snap_pad
            if (math.isfinite(eff_m) and math.isfinite(lb_out_for_rb))
            else math.inf
        )
        target_cand = (
            eff_m - c_out_actual + max_cont_err + snap_pad
            if early_return and math.isfinite(eff_m) and math.isfinite(c_out_actual)
            else target_max
        )
        probes = rb_probe_count.get(rb_val, 0)
        prev_target = rb_last_target.get(rb_val, -math.inf)
        cur_rb_lb = cont_raw_lb.get(rb_val, -math.inf)
        use_level_probe = (
            early_return
            and probes < 2
            and math.isfinite(target_cand)
            and target_cand > max(prev_target, cur_rb_lb) + 0.25
            and target_cand < target_max - 0.5
        )
        probe_targets: list[tuple[float, bool]] = []
        if use_level_probe:
            probe_targets.append((target_cand, True))
        if math.isfinite(target_max) and target_max > prev_target + 1e-6:
            probe_targets.append((target_max, False))

        for hold_target, is_level in probe_targets:
            rb_probe_count[rb_val] = rb_probe_count.get(rb_val, 0) + 1
            rb_last_target[rb_val] = hold_target
            res_hold = legs.run(
                hold_graph,
                hold_duals,
                model,
                hold_target,
                known_sub,
                allow_early=True,
                active_forbidden=forbidden_rows,
                hi_dep=d2_lim,
            )
            if res_hold.reason == "deadline":
                return True
            if res_hold.route is not None:
                _try_compose(out_cand_for_rb, res_hold.route)
                for o_r in _top_routes(known_out_routes, True):
                    _try_compose(o_r, res_hold.route)
                if early_return and _has_new_improver():
                    if res_hold.merge_error_bound > max_cont_err:
                        max_cont_err = res_hold.merge_error_bound
                    return False
            prev_lb = cont_raw_lb.get(rb_val, -math.inf)
            updated_lb = max(prev_lb, res_hold.raw_lower_bound)
            if res_hold.reason == "no_improvement" and res_hold.complete:
                if res_hold.merge_error_bound > max_cont_err:
                    max_cont_err = res_hold.merge_error_bound
                cont_raw_lb[rb_val] = updated_lb
                if not is_level:
                    exact_rb[rb_val] = res_hold.route
                return False
            if (
                early_return
                and not res_hold.complete
                and res_hold.reason != "improving_column"
            ):
                if res_hold.merge_error_bound > max_cont_err:
                    max_cont_err = res_hold.merge_error_bound
                cont_raw_lb[rb_val] = updated_lb
                if is_level and res_hold.reason in ("gain_bound", "merge_uncertainty", "snap_uncertainty") and updated_lb > prev_lb + 1e-3:
                    return False
                if res_hold.reason != "merge_uncertainty":
                    capped_reason = capped_reason or res_hold.reason
                exact_rb[rb_val] = res_hold.route
                return False
            if (
                early_return
                and is_level
                and updated_lb > prev_lb + 1e-3
                and updated_lb >= hold_target - max(params.epsilon, params.zeta_pricing_gain_stop) - res_hold.merge_error_bound - snap_pad - 1e-6
            ):
                if res_hold.merge_error_bound > max_cont_err:
                    max_cont_err = res_hold.merge_error_bound
                cont_raw_lb[rb_val] = updated_lb
                return False
            if res_hold.route is not None and res_hold.route not in known_sub:
                known_sub = [res_hold.route, *known_sub]

        res_exact = legs.run(
            hold_graph,
            hold_duals,
            model,
            None,
            known_sub,
            allow_early=False,
            active_forbidden=forbidden_rows,
            hi_dep=d2_lim,
        )
        if res_exact.reason == "deadline":
            return True
        if not res_exact.complete and res_exact.reason != "merge_uncertainty":
            capped_reason = capped_reason or res_exact.reason
        if res_exact.merge_error_bound > max_cont_err:
            max_cont_err = res_exact.merge_error_bound
        cont_raw_lb[rb_val] = max(cont_raw_lb.get(rb_val, -math.inf), res_exact.raw_lower_bound)
        exact_rb[rb_val] = res_exact.route
        return False

    def _pair_out_with_free_return(
        out_route: Route,
        rb_val: int,
        c_out_est: float,
        eff_m_lim: float,
    ) -> None:
        """Pair ``out_route`` with ``free_tmpl`` at ``rb_val`` and the best active ``d_2 > rb_val``."""
        if free_entry is None or free_entry[2] is None:
            return
        if (
            math.isfinite(eff_m_lim)
            and math.isfinite(c_out_est)
            and c_out_est + l_ret0_raw > eff_m_lim + max_cont_err + snap_pad + 1.0
        ):
            return
        ret_tmpl = free_entry[2]
        _try_compose(out_route, replace(ret_tmpl, departure_step=rb_val))
        if early_return and _has_new_improver():
            return
        d2_hi = min(
            rt.max_d2,
            rb_val + rt.fg.max_ground_steps,
            pad_next_wall[min(rb_val, len(pad_next_wall) - 1)],
        )
        if can_truncate_free_tail:
            d2_hi = min(d2_hi, max(rb_val, d2_free))
        if math.isfinite(eff_m_lim) and math.isfinite(c_out_est):
            rem_steps = max(
                0,
                int((eff_m_lim + max_cont_err + snap_pad - c_out_est - l_ret0_raw) / wg_step) + 1,
            )
            d2_hi = min(d2_hi, rb_val + rem_steps)
        if d2_hi <= rb_val:
            return
        free_arr_off = rt._free_ret_arr_offset_s.get(model)
        base_pad = pad_prefix[min(rb_val, max_p_idx)]
        best_d2 = -1
        best_score = math.inf
        for d2_s in range(rb_val + 1, d2_hi + 1):
            rt_rows = rt.ret_takeoff_rows(d2_s)
            if not rt_rows.isdisjoint(forbidden_rows):
                continue
            r_dual = math.fsum(duals.get(r, 0.0) for r in rt_rows)
            if free_arr_off is not None:
                rl_rows = rt.ret_land_rows(d2_s * rt.dt_s + free_arr_off)
                if not rl_rows.isdisjoint(forbidden_rows):
                    continue
                r_dual += math.fsum(
                    duals.get(r, 0.0) for r in rl_rows if r not in rt_rows
                )
            score = (
                (d2_s - rb_val) * wg_step
                + (pad_prefix[min(d2_s, max_p_idx)] - base_pad)
                + r_dual
            )
            if score < best_score:
                best_score = score
                best_d2 = d2_s
        if best_d2 > rb_val:
            _try_compose(out_route, replace(ret_tmpl, departure_step=best_d2))

    def _probe_congested_shifted_seeds(eff_m_lim: float) -> None:
        """Scan active-horizon ``(dep_1, d_2)`` seed pairs in ``O(active_steps)`` via a monotonic deque."""
        if (
            rt.fg.latest_departure_step <= rt.fg.base_step
            or free_entry is None
            or free_entry[2] is None
        ):
            return
        cut_cost = min(eff_m_lim, best_cost)
        if not math.isfinite(cut_cost) or cut_cost <= l_ret0_raw + wg_step:
            return
        out_seeds_probe = _ensure_out_seeds()
        ret_tmpl = free_entry[2]
        free_arr_off = rt._free_ret_arr_offset_s.get(model)
        s1_budget = int((cut_cost - l_ret0_raw) / wg_step)
        s1_cap = rt.fg.latest_departure_step - rt.fg.base_step
        if can_truncate_free_tail:
            s1_cap = min(s1_cap, max(0, d1_free - rt.fg.base_step))
        max_s1 = min(s1_cap, s1_budget)
        if max_s1 <= 0:
            return
        max_hold = min(rt.fg.max_ground_steps, max(0, s1_budget))
        land_pad_span = max(1, int(math.ceil((float(rt.cfg.hover_time_s) + 20.0) / rt.dt_s)))
        for oi0, di0, path0 in out_seeds_probe[:2]:
            base_out0 = Route(rt.fg.request.flight_id, rt.fg.base_step, lv, oi0, di0, path0, 0.0)
            t_base0 = rt.outbound_timing(base_out0)
            if t_base0 is None:
                continue
            landed0, _, rb0 = t_base0
            d2_scan_max = min(rt.max_d2, rb0 + max_s1 + max_hold)
            if can_truncate_free_tail:
                d2_scan_max = min(d2_scan_max, max(rb0 + max_s1, d2_free))
            n_d2 = d2_scan_max - rb0 + 1
            if n_d2 <= 0:
                continue
            ret_est = [math.inf] * n_d2
            has_any_ret = False
            for idx_d2 in range(n_d2):
                d2_s = rb0 + idx_d2
                rt_rows = rt.ret_takeoff_rows(d2_s)
                if not rt_rows.isdisjoint(forbidden_rows):
                    continue
                r_dual = math.fsum(duals.get(r, 0.0) for r in rt_rows)
                if free_arr_off is not None:
                    rl_rows = rt.ret_land_rows(d2_s * rt.dt_s + free_arr_off)
                    if not rl_rows.isdisjoint(forbidden_rows):
                        continue
                    r_dual += math.fsum(
                        duals.get(r, 0.0) for r in rl_rows if r not in rt_rows
                    )
                ret_est[idx_d2] = (
                    d2_s * wg_step + pad_prefix[min(d2_s, max_p_idx)] + r_dual
                )
                has_any_ret = True
            if not has_any_ret:
                continue
            win: deque[tuple[int, float]] = deque()
            r_pushed = rb0 - 1
            cand_pairs: list[tuple[float, int, int]] = []
            for s1 in range(0, max_s1 + 1):
                dep1_s = rt.fg.base_step + s1
                rb_s = rb0 + s1
                if rb_s > rt.max_rb or rb_s > d2_scan_max:
                    break
                d2_hi_s = min(
                    d2_scan_max,
                    rb_s + max_hold,
                    pad_next_wall[min(rb_s, len(pad_next_wall) - 1)],
                )
                if d2_hi_s < rb_s:
                    continue
                if r_pushed < rb_s - 1:
                    win.clear()
                    r_pushed = rb_s - 1
                while r_pushed < d2_hi_s:
                    r_pushed += 1
                    rv = ret_est[r_pushed - rb0]
                    if math.isfinite(rv):
                        while win and win[-1][1] >= rv:
                            win.pop()
                        win.append((r_pushed, rv))
                while win and win[0][0] < rb_s:
                    win.popleft()
                if not win:
                    continue
                ot_rows = rt.out_takeoff_rows(dep1_s)
                if not ot_rows.isdisjoint(forbidden_rows):
                    continue
                best_d2_s, best_r_val = win[0]
                o_dual = math.fsum(duals.get(r, 0.0) for r in ot_rows)
                s_land_lo = max(
                    0, int(math.floor((landed0 + s1 * rt.dt_s) / rt.dt_s)) - land_pad_span
                )
                pad_out_est = (
                    pad_prefix[min(rb_s, max_p_idx)] - pad_prefix[min(s_land_lo, max_p_idx)]
                )
                est_tot = (
                    s1 * wg_step
                    + o_dual
                    + pad_out_est
                    + (best_r_val - rb_s * wg_step - pad_prefix[min(rb_s, max_p_idx)])
                )
                cand_pairs.append((est_tot, dep1_s, best_d2_s))
            cand_pairs.sort()
            for _est, dep1_s, d2_s in cand_pairs[:4]:
                _try_compose(
                    Route(rt.fg.request.flight_id, dep1_s, lv, oi0, di0, path0, 0.0),
                    replace(ret_tmpl, departure_step=d2_s),
                )
                if early_return and _has_new_improver():
                    return

    # --- Benders refinement over 1D integer turnaround step rb ---
    use_early_out = early_return
    best_global_lb = quick_global_lb
    best_global_err = max_cont_err
    out_duals: dict[RowKey, float] = dict(duals_out_base)
    active_cont_keys: list[RowKey] = []
    did_shifted_seed_probe = False

    while True:
        if deadline is not None and time.perf_counter() >= deadline:
            return _build_result("deadline", best_global_lb, best_global_err)
        eff_m_now = _active_eff_margin()
        pruned_rb_lb = math.inf
        eligible_cont: list[float] = []
        for c_val in cont_raw_lb.values():
            if c_val == math.inf:
                continue
            if math.isfinite(eff_m_now) and c_val + out_neg_floor > eff_m_now + max_cont_err + 1e-4:
                if c_val + out_neg_floor < pruned_rb_lb:
                    pruned_rb_lb = c_val + out_neg_floor
            else:
                eligible_cont.append(c_val)
        if not eligible_cont:
            return _finalize_benders_exit(pruned_rb_lb, max_cont_err)
        c_shift = min(eligible_cont)
        for k_old in active_cont_keys:
            out_duals.pop(k_old, None)
        active_cont_keys.clear()
        out_forbidden = set(forbidden_rows)
        out_forbidden.add(_RT_OOB_CONT_ROW)
        for rb_k, c_val in cont_raw_lb.items():
            r_key = RowKey.term(_RT_CONT_TERM_ID, rb_k)
            if c_val == math.inf or (
                math.isfinite(eff_m_now)
                and c_val + out_neg_floor > eff_m_now + max_cont_err + 1e-4
            ):
                out_forbidden.add(r_key)
            else:
                delta = c_val - c_shift
                if delta > 0.0:
                    out_duals[r_key] = delta
                    active_cont_keys.append(r_key)

        # Under early_return, compact.py uses settings.target_cost as pricing_margin
        # (subtracting epsilon internally). Include max_cont_err so early no_improvement
        # only fires when floor + c_shift - (out_err + max_cont_err) >= margin - epsilon.
        out_hi_dep: int | None = None
        omitted_out_lb = math.inf
        if use_early_out:
            out_target: float | None = eff_m_now - c_shift + max_cont_err + snap_pad
            if (
                math.isfinite(out_target)
                and true_wg_step >= 1e-3
                and rt.fg.latest_departure_step > rt.fg.base_step
            ):
                # Exact per-step ground cost (never the clamped wg_step) keeps omitted_out_lb
                # a true lower bound; +0.1 slack stays far above merge_error_bound.
                s1_cap = max(
                    0,
                    int(math.ceil((out_target - out_neg_floor + 0.1) / true_wg_step)),
                )
                if rt.fg.base_step + s1_cap < rt.fg.latest_departure_step:
                    out_hi_dep = rt.fg.base_step + s1_cap
                    omitted_out_lb = (s1_cap + 1) * true_wg_step + out_neg_floor + c_shift
        else:
            out_target = None

        res_out = legs.run(
            rt.out_turn_graph,
            out_duals,
            model,
            out_target,
            (),
            allow_early=use_early_out,
            active_forbidden=frozenset(out_forbidden),
            hi_dep=out_hi_dep,
        )
        if res_out.reason == "deadline":
            return _build_result("deadline", best_global_lb, best_global_err)
        if not res_out.complete and res_out.reason not in ("merge_uncertainty", "improving_column"):
            capped_reason = capped_reason or res_out.reason

        raw_iter_lb = (
            omitted_out_lb
            if res_out.raw_lower_bound == math.inf
            else min(res_out.raw_lower_bound + c_shift, omitted_out_lb)
        )
        iter_lb = min(raw_iter_lb, pruned_rb_lb)
        iter_err = max(res_out.merge_error_bound + max_cont_err, max_cont_err)
        if iter_lb > best_global_lb:
            best_global_lb = iter_lb
            best_global_err = iter_err

        out_cand = res_out.route
        if out_cand is not None:
            if ret0_route is not None:
                _try_compose(out_cand, ret0_route)
            timing_cand = rt.outbound_timing(out_cand)
            rb_star = timing_cand[2] if timing_cand is not None else None
            if rb_star is not None:
                hi_known_d2 = rb_star + rt.fg.max_ground_steps
                window_rets = [
                    ret_r
                    for d2_cand, ret_group in known_ret_by_d2.items()
                    if rb_star <= d2_cand <= hi_known_d2
                    for ret_r in ret_group
                ]
                for ret_r in _top_routes(window_rets, False):
                    _try_compose(out_cand, ret_r)
                if early_return and _has_new_improver():
                    return _build_result("improving_column", best_global_lb, best_global_err)

                closed_now, reason = _bound_closes(best_global_lb, best_global_err)
                if closed_now:
                    return _build_result(reason, best_global_lb, best_global_err, complete=True)
                if _gain_stop(best_global_lb, best_global_err):
                    return _finalize_benders_exit(best_global_lb, best_global_err)

                cont_delta_star = out_duals.get(RowKey.term(_RT_CONT_TERM_ID, rb_star), 0.0)
                c_out_actual = (
                    res_out.priced_cost - cont_delta_star
                    if math.isfinite(res_out.priced_cost)
                    else math.inf
                )
                was_already_exact = rb_star in exact_rb
                prev_rb_lb = cont_raw_lb.get(rb_star, c_shift)
                witness_can_improve = (
                    not use_early_out
                    or not math.isfinite(eff_m_now)
                    or not math.isfinite(c_out_actual)
                    or c_out_actual + prev_rb_lb <= eff_m_now + max_cont_err + snap_pad + 1e-6
                )
                if not was_already_exact and witness_can_improve:
                    lb_out_star = max(
                        out_neg_floor,
                        (res_out.raw_lower_bound - res_out.merge_error_bound)
                        - (prev_rb_lb - c_shift),
                    )
                    hit_deadline = _evaluate_rb_continuation(
                        rb_star, lb_out_star, c_out_actual, out_cand,
                    )
                    if hit_deadline:
                        return _build_result("deadline", best_global_lb, best_global_err)
                best_ret_rb = exact_rb.get(rb_star)
                if best_ret_rb is not None:
                    _try_compose(out_cand, best_ret_rb)
                if not early_return or not _has_new_improver():
                    _pair_out_with_free_return(out_cand, rb_star, c_out_actual, eff_m_now)
                if (
                    not did_shifted_seed_probe
                    and (not early_return or not _has_new_improver())
                    and cont_raw_lb.get(rb_star, -math.inf) > prev_rb_lb + wg_step
                ):
                    did_shifted_seed_probe = True
                    _probe_congested_shifted_seeds(eff_m_now)
                if early_return and _has_new_improver():
                    return _build_result("improving_column", best_global_lb, best_global_err)
                made_progress = (
                    rb_star in exact_rb
                    or cont_raw_lb.get(rb_star, -math.inf) > prev_rb_lb + 1e-9
                )
                remaining = legs.remaining
                budget_exhausted = remaining is not None and remaining <= 0
                if not budget_exhausted and not was_already_exact and made_progress:
                    continue
                if not budget_exhausted and use_early_out and res_out.reason == "improving_column":
                    # Only reachable inside the tiny merge_err band or asymmetric buffer-overlap split;
                    # run one final exact outbound pass to settle the global lower bound.
                    use_early_out = False
                    continue

        return _finalize_benders_exit(best_global_lb, best_global_err)
