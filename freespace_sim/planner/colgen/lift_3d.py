"""Post-hoc 3D height assignment, mid-flight level switching, and downward route nudging.

Supports unified 2D multi-capacity sector solves (``cell_capacity = K`` with
``len(cfg.flight_levels_m) == K`` and ``ground_pad_capacity = 1``) across ``K >= 2`` cruise
levels (primarily ``K in {2, 3, 4, 5}``):

- Stage 0 translates the 2D schedule at level 0 with untagged customer hover cylinders capped
  at ``z_endpoint + corridor_height_m / 2`` and enforces ``level(overflight) > level(pad)``.
  Static assignment uses exact ``O(|V| + |E|)`` BFS + 2-SAT propagation for ``K = 2`` (falling
  back to Odd Cycle Transversal MILP on odd cycles or overflight chains) and a min-spill /
  min-climb MILP for ``K >= 3``. Spilled flights attempt independent static levels, chord-ramp
  mid-flight level switches, and a bounded 1-flight 3D repair fallback.
- Stage 1 performs a zero-search candidate-pool downward nudge using all generated 2D columns,
  prioritizing ``"mid"`` flights ahead of high static levels and checking global static
  recoloring as a tie-break.
- Stage 2 runs bounded single-level downward searches (Zeta* or DP) across levels ``0..K-2``
  (plus ``only_mid=True`` on ``K-1``) and verifies every returned intent against the full 3D
  ledger, ``TerminalCapacity``, optional fixed 3D loads, and 2D sector row capacities.
"""

from __future__ import annotations

import collections
from collections.abc import Iterable, Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass, replace
import math
import os
import time
from typing import Any

import numpy as np

from ...config import SimConfig
from ...conflict import volumes_conflict
from ...cost import endpoint_altitude_change_m, trajectory_cost
from ...geometry import CylinderSpec
from ...ledger import ReservationLedger
from ...types import (
    DenialReason,
    FlightRequest,
    OperationalIntent,
    Terminal,
    as_terminal,
)
from ...verify import find_interflight_conflict
from ...volumes import (
    Volume4D,
    column_dwell_s,
    corridor_segment_volume,
    enroute_detour_m,
    enroute_flown_m,
    enroute_reference_m,
    ground_dwell_reservation,
    hover_reservation,
    segment_overlaps_column,
    terminal_radius,
)
from ..route_domain import (
    FlightGraphInfeasible,
    RowIndex,
    RowKey,
    StaticTerminalCatalog,
    build_flight_graph,
)
from ..route_geometry import route_to_intent
from ..terminal_capacity import TerminalCapacity
from ..zeta.geometry import anyangle_to_intent, reservation_claims
from ..zeta.model import Route, SearchSettings
from ..zeta.planner import _claim_scope
from ..zeta.search import ZetaGraph as RouteGraph, ZetaOptions, search as zeta_search
from .objective import CostModel, cost_model, evaluate_cost, level_altitude_s
from .params import ColGenParams
from .pricing import find_feasible_column
from .translate import Column, _join_round_trip, _outbound_request, _return_request


@dataclass(frozen=True, slots=True)
class Lift3DResult:
    """Verified 3D lifted schedule, updated columns, and stage-by-stage diagnostics.

    Attributes
    ------------
    - columns (dict[int, Column]): lifted columns keyed by flight ID with assigned static
      level (initial level for ``"mid"`` switches), 3D objective cost in ``delay_s``, and
      projected 2D sector claims.
    - intents (dict[int, OperationalIntent]): verified 3D operational intents with capped
      untagged customer hover cylinders.
    - diagnostics (dict[str, Any]): per-stage costs, timings, spill/repair counts,
      mid-flight switch counts, level distribution, and unplaced flight IDs.
    """

    columns: dict[int, Column]
    intents: dict[int, OperationalIntent]
    diagnostics: dict[str, Any]


def is_unified_3d_lift(cfg: SimConfig, params: ColGenParams) -> bool:
    """Validate ``cell_capacity`` vs. ``cfg.flight_levels_m`` and select 3D lift mode.

    Parameters
    ------------
    - cfg (SimConfig): simulator configuration supplying ``flight_levels_m``.
    - params (ColGenParams): solver parameters supplying ``cell_capacity`` and
      ``ground_pad_capacity``.

    Return
    --------
    - output (bool): ``True`` when the solve runs unified 2D ``cell_capacity=K`` followed
      by post-hoc ``K``-level 3D lift; ``False`` for standard 3D or pure 2D sector mode.
    """
    if params.cell_capacity > 1:
        if cfg.n_levels not in (1, params.cell_capacity):
            raise ValueError(
                "cell_capacity > 1 requires a single nominal flight level "
                "(len(cfg.flight_levels_m) == 1) or len(cfg.flight_levels_m) == cell_capacity"
            )
        if cfg.n_levels == params.cell_capacity and params.ground_pad_capacity != 1:
            raise ValueError(
                "unified 2D + 3D lift (len(cfg.flight_levels_m) == cell_capacity) "
                "requires ground_pad_capacity=1"
            )
    return bool(params.cell_capacity > 1 and cfg.n_levels == params.cell_capacity)


def project_fixed_claims_to_2d(
    fixed_claims: Iterable[AbstractSet[RowKey]],
    n_levels: int,
) -> list[frozenset[RowKey]]:
    """Project 3D ``fixed_claims`` onto unified 2D sector rows while preserving multiplicity.

    Parameters
    ------------
    - fixed_claims (Iterable[AbstractSet[RowKey]]): pre-committed row-claim sets.
    - n_levels (int): number of configured cruise levels ``K``.

    Return
    --------
    - output (list[frozenset[RowKey]]): projected claim sets where each distinct original
      cruise level contributes separately to ``(q, r, 0, step)`` load; ``level < 0`` and
      terminal rows are kept verbatim.
    """
    projected: list[frozenset[RowKey]] = []
    for claims in fixed_claims:
        non_air: list[RowKey] = []
        by_level: dict[int, list[RowKey]] = collections.defaultdict(list)
        for row in claims:
            if row.kind == "cell" and row.level >= 0:
                if row.level >= n_levels:
                    raise ValueError(
                        f"fixed claim row level {row.level} outside [0, {n_levels})"
                    )
                by_level[row.level].append(RowKey.cell(row[1], row[2], 0, row[4]))
            else:
                non_air.append(row)
        if non_air:
            projected.append(frozenset(non_air))
        for lv in sorted(by_level):
            projected.append(frozenset(by_level[lv]))
    return projected


def _cap_customer_cylinders(
    intent: OperationalIntent,
    leg_req: FlightRequest,
    cfg_3d: SimConfig,
) -> OperationalIntent:
    """Cap untagged customer takeoff/landing hover cylinders at ``z_endpoint + h/2``."""
    if not intent.accepted or not intent.volumes or not intent.centerline:
        return intent
    half = float(cfg_3d.corridor_height_m) / 2.0
    vols = list(intent.volumes)
    changed = False
    if (
        as_terminal(leg_req.origin_terminal) is None
        and isinstance(vols[0].shape, CylinderSpec)
        and vols[0].terminal_id is None
    ):
        z0 = float(intent.centerline[0][0][2])
        cap_z = z0 + half
        if vols[0].shape.z_hi > cap_z + 1e-9:
            vols[0] = replace(vols[0], shape=replace(vols[0].shape, z_hi=cap_z))
            changed = True
    if (
        as_terminal(leg_req.dest_terminal) is None
        and isinstance(vols[-1].shape, CylinderSpec)
        and vols[-1].terminal_id is None
    ):
        z1 = float(intent.centerline[-1][0][2])
        cap_z = z1 + half
        if vols[-1].shape.z_hi > cap_z + 1e-9:
            vols[-1] = replace(vols[-1], shape=replace(vols[-1].shape, z_hi=cap_z))
            changed = True
    return replace(intent, volumes=vols) if changed else intent


def _translate_single_leg_3d(
    col: Column,
    leg_req: FlightRequest,
    cfg_3d: SimConfig,
    *,
    pricing_mode: str,
    arrival_snap_s: float,
    speed_fraction: float,
) -> OperationalIntent:
    """Translate one single-leg column onto ``cfg_3d`` with capped customer cylinders."""
    if pricing_mode == "zeta":
        route = Route(
            flight_id=col.flight_id,
            departure_step=col.departure_step,
            level=col.level,
            origin_lane_idx=col.origin_lane_idx,
            dest_lane_idx=col.dest_lane_idx,
            cell_path=col.cell_path,
            physical_cost=0.0,
        )
        intent = anyangle_to_intent(
            route,
            leg_req,
            cfg_3d,
            arrival_snap_s=arrival_snap_s,
            speed_fraction=speed_fraction,
        )
    else:
        intent = route_to_intent(col, leg_req, cfg_3d, planner="colgen")
    if not intent.accepted or not intent.volumes:
        return intent
    intent = _cap_customer_cylinders(intent, leg_req, cfg_3d)
    if leg_req.parked_since_s is None and leg_req.pad_hold_after_s <= 0.0:
        return replace(intent, cost=trajectory_cost(intent, cfg_3d))
    pre_holds: list[Volume4D] = []
    post_holds: list[Volume4D] = []
    if leg_req.parked_since_s is not None and as_terminal(leg_req.origin_terminal) is None:
        takeoff = float(intent.volumes[0].t_start)
        if takeoff > leg_req.parked_since_s + 1e-9:
            pre_holds.append(
                ground_dwell_reservation(
                    leg_req.origin, leg_req.parked_since_s, takeoff - leg_req.parked_since_s, cfg_3d
                )
            )
    if leg_req.pad_hold_after_s > 0.0 and as_terminal(leg_req.dest_terminal) is None:
        release = float(max(v.t_end for v in intent.volumes))
        post_holds.append(
            ground_dwell_reservation(leg_req.dest, release, leg_req.pad_hold_after_s, cfg_3d)
        )
    if pre_holds or post_holds:
        intent = replace(intent, volumes=[*pre_holds, *intent.volumes, *post_holds])
    return replace(intent, cost=trajectory_cost(intent, cfg_3d))


def translate_column_3d(
    col: Column,
    req: FlightRequest,
    cfg_3d: SimConfig,
    *,
    level: int | None = None,
    return_level: int | None = None,
    pricing_mode: str = "zeta",
    arrival_snap_s: float = 1.0,
    speed_fraction: float = 0.05,
) -> tuple[OperationalIntent, int | None]:
    """Translate a one-way or round-trip column to 3D with capped customer hover cylinders.

    For round trips, ``return_departure_step`` is advanced to at least
    ``ceil((landed_s + turnaround_s) / dt_s)`` so climbing to a higher outbound cruise level
    never leaves the return leg starting before landing completes.

    Parameters
    ------------
    - col (Column): discrete 2D or 3D column to translate.
    - req (FlightRequest): matching flight request.
    - cfg_3d (SimConfig): full ``K``-level simulator configuration.
    - level (int | None): override outbound (and default return) cruise level index.
    - return_level (int | None): optional independent cruise level for a round-trip return.
    - pricing_mode (str): ``"zeta"`` (any-angle timing) or ``"dp"`` (exact lattice timing).
    - arrival_snap_s (float): Zeta arrival-grid snap period (s).
    - speed_fraction (float): Zeta fractional horizontal speed allowance.

    Return
    --------
    - output (tuple[OperationalIntent, int | None]): translated 3D intent and the effective
      ``return_departure_step`` (``None`` for one-way flights).
    """
    out_lv = col.level if level is None else int(level)
    if not col.is_round_trip:
        out_col = replace(col, level=out_lv)
        intent = _translate_single_leg_3d(
            out_col,
            req,
            cfg_3d,
            pricing_mode=pricing_mode,
            arrival_snap_s=arrival_snap_s,
            speed_fraction=speed_fraction,
        )
        return intent, None

    ret_lv = out_lv if return_level is None else int(return_level)
    out_req = _outbound_request(req)
    out_col = Column(
        flight_id=col.flight_id,
        departure_step=col.departure_step,
        level=out_lv,
        origin_lane_idx=col.origin_lane_idx,
        dest_lane_idx=col.dest_lane_idx,
        cell_path=col.cell_path,
        delay_s=0.0,
    )
    out_intent = _translate_single_leg_3d(
        out_col,
        out_req,
        cfg_3d,
        pricing_mode=pricing_mode,
        arrival_snap_s=arrival_snap_s,
        speed_fraction=speed_fraction,
    )
    if not out_intent.accepted or not out_intent.volumes:
        return replace(out_intent, request=req, planner="colgen"), None

    landed = float(max(v.t_end for v in out_intent.volumes))
    turnaround = cfg_3d.turnaround_s if req.turnaround_s is None else float(req.turnaround_s)
    assert col.return_departure_step is not None
    min_ret_step = int(math.ceil((landed + turnaround) / cfg_3d.dt_s))
    eff_ret_step = max(int(col.return_departure_step), min_ret_step)
    back_req = _return_request(req, landed, landed + turnaround)
    back_col = Column(
        flight_id=col.flight_id,
        departure_step=eff_ret_step,
        level=ret_lv,
        origin_lane_idx=col.return_origin_lane_idx,
        dest_lane_idx=col.return_dest_lane_idx,
        cell_path=col.return_cell_path,
        delay_s=0.0,
    )
    back_intent = _translate_single_leg_3d(
        back_col,
        back_req,
        cfg_3d,
        pricing_mode=pricing_mode,
        arrival_snap_s=arrival_snap_s,
        speed_fraction=speed_fraction,
    )
    if not back_intent.accepted or not back_intent.volumes:
        return replace(back_intent, request=req, planner="colgen"), eff_ret_step
    joined = _join_round_trip(req, cfg_3d, out_intent, back_intent, landed)
    if joined is None:
        return (
            replace(
                out_intent,
                request=req,
                status=out_intent.status.REJECTED,
                denial_reason=DenialReason.CONFLICT_FILED,
                volumes=[],
                centerline=[],
                planner="colgen",
            ),
            eff_ret_step,
        )
    composed = joined[0]
    composed = replace(composed, cost=trajectory_cost(composed, cfg_3d))
    return composed, eff_ret_step


def _intent_level_info(intent: OperationalIntent, cfg_3d: SimConfig) -> tuple[str, int]:
    """Return ``(label, initial_level_index)`` for a translated 3D intent."""
    if not intent.centerline:
        return "0", 0
    levels = cfg_3d.flight_levels_m
    first_z = float(intent.centerline[0][0][2])
    first_lv = cfg_3d.nearest_level(first_z)
    zs = {round(float(p[2]), 1) for p, _ in intent.centerline}
    if len(zs) == 1:
        z = next(iter(zs))
        for lv, lz in enumerate(levels):
            if abs(z - lz) < 1e-3:
                return f"{lz:g}m", lv
    return "mid", first_lv


def _intent_excess_alt_s(intent: OperationalIntent, cfg_3d: SimConfig) -> float:
    """Excess climb/descent seconds above ``flight_levels_m[0]`` across all legs."""
    n_legs = 1 + len(getattr(intent, "leg_starts", ()) or ())
    base_alt_m = 2.0 * (cfg_3d.flight_levels_m[0] - cfg_3d.ground_level_m)
    excess_m = max(0.0, float(intent.altitude_change_m) - n_legs * base_alt_m)
    return 0.0 if excess_m <= 0.0 else excess_m / float(cfg_3d.climb_rate_mps)


def _intent_gd_cost(intent: OperationalIntent, model_3d: CostModel, cfg_3d: SimConfig) -> float:
    """Ground delay + air hold + lateral detour cost in ``model_3d`` units."""
    return evaluate_cost(
        model_3d,
        ground_s=float(intent.ground_delay_s),
        air_hold_s=float(intent.air_hold_s),
        air_detour_s=float(intent.air_detour_m) / float(cfg_3d.nominal_speed_mps),
    )


def _intent_alt_cost(intent: OperationalIntent, model_3d: CostModel, cfg_3d: SimConfig) -> float:
    """Excess altitude cost above ``flight_levels_m[0]`` in ``model_3d`` units."""
    alt_s = _intent_excess_alt_s(intent, cfg_3d)
    return 0.0 if alt_s == 0.0 else evaluate_cost(model_3d, ground_s=0.0, altitude_s=alt_s)


def _projected_2d_claims(
    volumes: Sequence[Volume4D],
    cfg_2d: SimConfig,
    row_index_2d: RowIndex,
    protected_ids: AbstractSet[Any],
) -> frozenset[RowKey]:
    """Convert 3D volumes to unified 2D sector claims (level >= 0 collapsed to 0)."""
    raw = reservation_claims(
        volumes,
        cfg_2d,
        row_index=row_index_2d,
        protected_terminal_ids=protected_ids,
        ground_pad_rows=True,
    )
    return frozenset(
        RowKey.cell(r[1], r[2], 0, r[4]) if (r[0] == "cell" and r[3] >= 0) else r
        for r in raw
    )


def _summarize_schedule(
    intents_3d: Mapping[int, OperationalIntent],
    requests: Sequence[FlightRequest],
    cfg_3d: SimConfig,
    model_3d: CostModel,
    terms: Sequence[tuple[Any, Terminal]],
    *,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize cost components, level counts, and independent 3D conflict verification."""
    ordered = [
        intents_3d[r.flight_id]
        for r in sorted(requests, key=lambda r: (r.t_request, r.flight_id))
        if r.flight_id in intents_3d
    ]
    conflict = find_interflight_conflict(ordered, cfg_3d, terms)
    verified = conflict is None and len(ordered) == len(requests)
    ground_s = math.fsum(i.ground_delay_s for i in ordered)
    hold_s = math.fsum(i.air_hold_s for i in ordered)
    detour_s = math.fsum(i.air_detour_m / cfg_3d.nominal_speed_mps for i in ordered)
    alt_s = math.fsum(_intent_excess_alt_s(i, cfg_3d) for i in ordered)
    g_cost = model_3d.evaluate(ground_s=ground_s)
    h_cost = model_3d.evaluate(ground_s=0.0, air_hold_s=hold_s)
    d_cost = model_3d.evaluate(ground_s=0.0, air_detour_s=detour_s)
    a_cost = evaluate_cost(model_3d, ground_s=0.0, altitude_s=alt_s)
    lv_counts: collections.Counter[str] = collections.Counter(
        _intent_level_info(i, cfg_3d)[0] for i in ordered
    )
    ordered_keys = [f"{lz:g}m" for lz in cfg_3d.flight_levels_m] + ["mid"]
    return {
        "verified_3d": verified,
        "conflict": list(conflict) if conflict is not None else None,
        "served": len(ordered),
        "ground_s": ground_s,
        "air_hold_s": hold_s,
        "detour_s": detour_s,
        "ground_cost": g_cost,
        "hold_cost": h_cost,
        "detour_cost": d_cost,
        "gd_cost": g_cost + h_cost + d_cost,
        "excess_alt_s": alt_s,
        "excess_alt_cost": a_cost,
        "total_3d_cost": g_cost + h_cost + d_cost + a_cost,
        "level_counts": {k: int(lv_counts[k]) for k in ordered_keys if lv_counts[k]},
        **(dict(extra) if extra else {}),
    }


def _prefer_recolor(direct_s: Mapping[str, Any], recol_s: Mapping[str, Any]) -> bool:
    """Accept global static recoloring when strictly cheaper or tying with fewer mid switches."""
    if not recol_s["verified_3d"] and direct_s["verified_3d"]:
        return False
    if recol_s["served"] < direct_s["served"]:
        return False
    if recol_s["served"] > direct_s["served"]:
        return True
    d_cost = float(direct_s["total_3d_cost"])
    r_cost = float(recol_s["total_3d_cost"])
    d_mid = int(direct_s["level_counts"].get("mid", 0))
    r_mid = int(recol_s["level_counts"].get("mid", 0))
    return (r_cost < d_cost - 1e-4) or (abs(r_cost - d_cost) <= 1e-4 and r_mid < d_mid)


def _color_component_k2_bfs_2sat(
    comp: Sequence[int],
    adj_3d: Sequence[AbstractSet[int]],
    comp_overflights: Sequence[tuple[int, int]],
    alt_cost_lv1: Mapping[int, float],
) -> tuple[bool, dict[int, int]]:
    """Exact ``O(|V| + |E|)`` BFS + 2-SAT static 2-coloring for ``K = 2`` levels.

    Directed customer-pad overflights ``(vp, vo)`` force ``color[vp] = 0`` and ``color[vo] = 1``.
    Free bipartite components orient the side with higher total level-1 climb cost onto ``0``.

    Parameters
    ------------
    - comp (Sequence[int]): vertex indices in this connected component.
    - adj_3d (Sequence[AbstractSet[int]]): undirected ``BoxSpec`` conflict adjacency.
    - comp_overflights (Sequence[tuple[int, int]]): ``(pad_v, over_v)`` pairs inside ``comp``.
    - alt_cost_lv1 (Mapping[int, float]): level-1 excess climb cost per vertex.

    Return
    --------
    - output (tuple[bool, dict[int, int]]): ``(ok, colors)``; ``ok`` is ``False`` on any odd
      cycle or overflight-chain contradiction.
    """
    comp_set = set(comp)
    colors: dict[int, int] = {}
    queue: collections.deque[int] = collections.deque()

    for vp, vo in comp_overflights:
        if vp == vo:
            return False, {}
        if colors.get(vp) == 1 or colors.get(vo) == 0:
            return False, {}
        if vp not in colors:
            colors[vp] = 0
            queue.append(vp)
        if vo not in colors:
            colors[vo] = 1
            queue.append(vo)

    while queue:
        u = queue.popleft()
        next_c = 1 - colors[u]
        for w in adj_3d[u]:
            if w not in comp_set:
                continue
            existing = colors.get(w)
            if existing is None:
                colors[w] = next_c
                queue.append(w)
            elif existing != next_c:
                return False, {}

    for start in sorted(comp):
        if start in colors:
            continue
        side_0 = [start]
        side_1: list[int] = []
        colors[start] = 0
        q2: collections.deque[int] = collections.deque((start,))
        while q2:
            u = q2.popleft()
            next_c = 1 - colors[u]
            for w in adj_3d[u]:
                if w not in comp_set:
                    continue
                existing = colors.get(w)
                if existing is None:
                    colors[w] = next_c
                    (side_0 if next_c == 0 else side_1).append(w)
                    q2.append(w)
                elif existing != next_c:
                    return False, {}
        cost_keep = math.fsum(alt_cost_lv1[v] for v in side_1)
        cost_flip = math.fsum(alt_cost_lv1[v] for v in side_0)
        if cost_flip < cost_keep - 1e-9 or (
            abs(cost_flip - cost_keep) <= 1e-9 and len(side_0) < len(side_1)
        ):
            for v in side_0:
                colors[v] = 1
            for v in side_1:
                colors[v] = 0

    for u in comp:
        for w in adj_3d[u]:
            if w in comp_set and w > u and colors[u] == colors[w]:
                return False, {}
    for vp, vo in comp_overflights:
        if not (colors[vp] == 0 and colors[vo] == 1):
            return False, {}
    return True, colors


def _greedy_unspill_colors(
    comp: Sequence[int],
    adj_3d: Sequence[AbstractSet[int]],
    k: int,
) -> dict[int, int]:
    """Conflict-free partial ``k``-coloring fallback when a MILP hits its time limit."""
    comp_set = set(comp)
    core_adj = {v: adj_3d[v] & comp_set for v in comp}
    colors: dict[int, int] = {v: -1 for v in comp}
    uncolored = set(comp)
    counts: dict[int, list[int]] = {v: [0] * k for v in comp}
    while uncolored:
        best_v = max(
            uncolored,
            key=lambda v: (
                sum(1 for c in counts[v] if c > 0),
                len(core_adj[v]),
                -v,
            ),
        )
        uncolored.remove(best_v)
        free = next((c for c in range(k) if counts[best_v][c] == 0), -1)
        if free >= 0:
            colors[best_v] = free
            for w in core_adj[best_v]:
                counts[w][free] += 1
    return colors


def _color_component_milp(
    comp: Sequence[int],
    adj_3d: Sequence[AbstractSet[int]],
    comp_overflights: Sequence[tuple[int, int]],
    k: int,
    alt_costs: Sequence[Sequence[float]],
    *,
    prefer_gurobi: bool = False,
    time_limit_s: float = 15.0,
) -> dict[int, int]:
    """Solve minimum-spill, minimum-climb ``k``-coloring (OCT for ``k = 2``) via MILP.

    Parameters
    ------------
    - comp (Sequence[int]): connected component vertices.
    - adj_3d (Sequence[AbstractSet[int]]): undirected ``BoxSpec`` conflict adjacency.
    - comp_overflights (Sequence[tuple[int, int]]): ``(pad_v, over_v)`` constraints inside
      ``comp``.
    - k (int): number of cruise levels.
    - alt_costs (Sequence[Sequence[float]]): ``alt_costs[v][c]`` climb cost for vertex ``v``
      at level ``c``.
    - prefer_gurobi (bool): try ``gurobipy`` first when True; fall back cleanly to HiGHS.
    - time_limit_s (float): solver wall-clock cap.

    Return
    --------
    - output (dict[int, int]): assignment mapping each vertex in ``comp`` to ``0..k-1`` or
      ``-1`` (spilled).
    """
    if time_limit_s <= 0.0:
        return _greedy_unspill_colors(comp, adj_3d, k)
    comp_set = set(comp)
    edges = [(u, w) for u in comp for w in adj_3d[u] if w in comp_set and w > u]
    m_spill = max(
        20_000.0,
        math.fsum(float(alt_costs[v][k - 1]) for v in comp) + 100.0,
    )

    if prefer_gurobi:
        try:
            import gurobipy as gp
            from gurobipy import GRB

            env = gp.Env(empty=True)
            env.setParam("OutputFlag", 0)
            env.setParam("Threads", min(4, os.cpu_count() or 1))
            env.setParam("TimeLimit", max(0.1, time_limit_s))
            env.start()
            try:
                m = gp.Model(env=env)
                m.setParam("MIPGap", 0.0)
                x = {(v, c): m.addVar(vtype=GRB.BINARY) for v in comp for c in range(k)}
                y = {v: m.addVar(vtype=GRB.BINARY) for v in comp}
                for v in comp:
                    m.addConstr(gp.quicksum(x[v, c] for c in range(k)) + y[v] == 1)
                for u, w in edges:
                    for c in range(k):
                        m.addConstr(x[u, c] + x[w, c] <= 1)
                for vp, vo in comp_overflights:
                    if vp == vo:
                        m.addConstr(y[vp] == 1)
                        continue
                    m.addConstr(
                        gp.quicksum(c * x[vo, c] for c in range(1, k))
                        - gp.quicksum(c * x[vp, c] for c in range(1, k))
                        + float(k) * (y[vp] + y[vo])
                        >= 1.0
                    )
                m.setObjective(
                    m_spill * gp.quicksum(y.values())
                    + gp.quicksum(alt_costs[v][c] * x[v, c] for v in comp for c in range(1, k)),
                    GRB.MINIMIZE,
                )
                m.optimize()
                if m.SolCount > 0:
                    return {
                        v: (-1 if y[v].X > 0.5 else max(range(k), key=lambda c: x[v, c].X))
                        for v in comp
                    }
            finally:
                env.dispose()
        except Exception:
            pass

    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csc_matrix

    n = len(comp)
    pos = {v: i for i, v in enumerate(comp)}
    n_vars = n * (k + 1)
    # Layout: [x_{i, c} at i*k + c for c in 0..k-1, y_i at n*k + i].
    c_obj = np.zeros(n_vars, dtype=float)
    for i, v in enumerate(comp):
        for c in range(1, k):
            c_obj[i * k + c] = float(alt_costs[v][c])
        c_obj[n * k + i] = m_spill

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    lb: list[float] = []
    ub: list[float] = []
    r_idx = 0
    for i in range(n):
        for c in range(k):
            rows.append(r_idx)
            cols.append(i * k + c)
            vals.append(1.0)
        rows.append(r_idx)
        cols.append(n * k + i)
        vals.append(1.0)
        lb.append(1.0)
        ub.append(1.0)
        r_idx += 1
    for u, w in edges:
        iu, iw = pos[u], pos[w]
        for c in range(k):
            rows.extend((r_idx, r_idx))
            cols.extend((iu * k + c, iw * k + c))
            vals.extend((1.0, 1.0))
            lb.append(-np.inf)
            ub.append(1.0)
            r_idx += 1
    for vp, vo in comp_overflights:
        if vp == vo:
            ip = pos[vp]
            rows.append(r_idx)
            cols.append(n * k + ip)
            vals.append(1.0)
            lb.append(1.0)
            ub.append(1.0)
            r_idx += 1
            continue
        ip, io = pos[vp], pos[vo]
        for c in range(1, k):
            rows.append(r_idx)
            cols.append(io * k + c)
            vals.append(float(c))
            rows.append(r_idx)
            cols.append(ip * k + c)
            vals.append(-float(c))
        rows.extend((r_idx, r_idx))
        cols.extend((n * k + ip, n * k + io))
        vals.extend((float(k), float(k)))
        lb.append(1.0)
        ub.append(np.inf)
        r_idx += 1

    mat = csc_matrix((vals, (rows, cols)), shape=(r_idx, n_vars))
    res = milp(
        c=c_obj,
        integrality=np.ones(n_vars, dtype=np.uint8),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(mat, np.asarray(lb), np.asarray(ub)),
        options={"disp": False, "presolve": True, "mip_rel_gap": 0.0, "time_limit": max(0.1, time_limit_s)},
    )
    if res.x is None or not np.all(np.isfinite(res.x)):
        return _greedy_unspill_colors(comp, adj_3d, k)
    sol = np.rint(np.clip(res.x, 0.0, 1.0))
    out: dict[int, int] = {}
    for i, v in enumerate(comp):
        if sol[n * k + i] > 0.5:
            out[v] = -1
        else:
            out[v] = max(range(k), key=lambda c: sol[i * k + c])
    return out


def _build_timed_leg_intent(
    pts_t: Sequence[tuple[np.ndarray, float]],
    base_intent: OperationalIntent,
    leg_req: FlightRequest,
    cfg_3d: SimConfig,
    origin_term: Terminal | None,
    dest_term: Terminal | None,
) -> tuple[OperationalIntent, float]:
    """Rebuild corridor volumes, capped endpoint cylinders, and costs after a z-ramp edit."""
    z0, z1 = float(pts_t[0][0][2]), float(pts_t[-1][0][2])
    o_xy = np.asarray(leg_req.origin, float)[:2] if origin_term is not None else None
    d_xy = np.asarray(leg_req.dest, float)[:2] if dest_term is not None else None
    o_r = terminal_radius(origin_term, cfg_3d) if origin_term is not None else 0.0
    d_r = terminal_radius(dest_term, cfg_3d) if dest_term is not None else 0.0
    edges: list[Volume4D] = []
    cum_dz = 0.0
    for (p0, t0), (p1, t1) in zip(pts_t, pts_t[1:]):
        tid = (
            origin_term.id
            if o_xy is not None and segment_overlaps_column(p0, p1, o_xy, o_r, cfg_3d)
            else dest_term.id
            if d_xy is not None and segment_overlaps_column(p0, p1, d_xy, d_r, cfg_3d)
            else None
        )
        edges.append(corridor_segment_volume(p0, t0, p1, t1, cfg_3d, terminal_id=tid))
        cum_dz += abs(float(p1[2]) - float(p0[2]))
    if cfg_3d.fixed_exit_lanes and edges and (origin_term is not None or dest_term is not None):
        if origin_term is not None:
            edges[0] = replace(edges[0], terminal_id=origin_term.id)
        if dest_term is not None and not (origin_term is not None and len(edges) == 1):
            edges[-1] = replace(edges[-1], terminal_id=dest_term.id)
    half = float(cfg_3d.corridor_height_m) / 2.0
    assert base_intent.volumes is not None
    o_vol = hover_reservation(
        leg_req.origin,
        float(base_intent.volumes[0].t_start),
        cfg_3d,
        terminal_id=origin_term.id if origin_term else None,
        radius=terminal_radius(origin_term, cfg_3d) if origin_term else None,
        z_hi=(z0 + half) if origin_term is None else None,
        climb_time_s=column_dwell_s(leg_req.origin, origin_term, cfg_3d, z0),
    )
    d_vol = hover_reservation(
        leg_req.dest,
        float(pts_t[-1][1]),
        cfg_3d,
        terminal_id=dest_term.id if dest_term else None,
        radius=terminal_radius(dest_term, cfg_3d) if dest_term else None,
        z_hi=(z1 + half) if dest_term is None else None,
        climb_time_s=column_dwell_s(leg_req.dest, dest_term, cfg_3d, z1),
    )
    ref = enroute_reference_m(leg_req.origin, leg_req.dest, origin_term, dest_term, cfg_3d)
    flown = enroute_flown_m(
        [p for p, _ in pts_t], leg_req.origin, leg_req.dest, origin_term, dest_term, cfg_3d
    )
    vols: list[Volume4D] = [o_vol, *edges, d_vol]
    if leg_req.parked_since_s is not None and origin_term is None and o_vol.t_start > leg_req.parked_since_s + 1e-9:
        vols.insert(
            0,
            ground_dwell_reservation(
                leg_req.origin, leg_req.parked_since_s, float(o_vol.t_start) - leg_req.parked_since_s, cfg_3d
            ),
        )
    if leg_req.pad_hold_after_s > 0.0 and dest_term is None:
        release = float(max(v.t_end for v in vols))
        vols.append(ground_dwell_reservation(leg_req.dest, release, leg_req.pad_hold_after_s, cfg_3d))
    rebuilt = replace(
        base_intent,
        volumes=vols,
        centerline=list(pts_t),
        air_detour_m=enroute_detour_m(flown, ref),
        altitude_change_m=endpoint_altitude_change_m(z0, z1, cum_dz, cfg_3d),
    )
    return replace(rebuilt, cost=trajectory_cost(rebuilt, cfg_3d)), cum_dz


def _speed_and_climb_ok(
    pts_t: Sequence[tuple[np.ndarray, float]],
    cfg_3d: SimConfig,
    speed_fraction: float,
) -> bool:
    """Verify horizontal speed and vertical climb-rate limits along every segment."""
    v_lo = cfg_3d.nominal_speed_mps * (1.0 - speed_fraction) - 1e-6
    v_hi = cfg_3d.nominal_speed_mps * (1.0 + speed_fraction) + 1e-6
    for (p0, t0), (p1, t1) in zip(pts_t, pts_t[1:]):
        dt = float(t1) - float(t0)
        if dt <= 1e-9:
            return False
        if abs(float(p1[2]) - float(p0[2])) / float(cfg_3d.climb_rate_mps) > dt + 1e-9:
            return False
        horiz = math.hypot(float(p1[0] - p0[0]), float(p1[1] - p0[1]))
        if not (v_lo <= horiz / dt <= v_hi):
            return False
    return True


def _fixed_loads_allow(
    volumes: Sequence[Volume4D],
    cfg_3d: SimConfig,
    row_index_3d: RowIndex,
    protected_ids: AbstractSet[Any],
    fixed_loads_3d: Mapping[RowKey, int],
) -> bool:
    """Return ``True`` when ``volumes`` do not exceed ``row_index_3d`` on fixed 3D rows."""
    if not fixed_loads_3d:
        return True
    claims = reservation_claims(
        volumes,
        cfg_3d,
        row_index=row_index_3d,
        protected_terminal_ids=protected_ids,
        ground_pad_rows=True,
    )
    return all(fixed_loads_3d.get(row, 0) < row_index_3d.cap(row) for row in claims)


def _find_bad_leg_segs(
    pts_t: Sequence[tuple[np.ndarray, float]],
    leg_req: FlightRequest,
    cfg_3d: SimConfig,
    led_3d: ReservationLedger,
    row_index_3d: RowIndex,
    protected_ids: AbstractSet[Any],
    fixed_loads_3d: Mapping[RowKey, int],
    origin_term: Terminal | None,
    dest_term: Terminal | None,
    z: float,
) -> list[int]:
    """Return indices of cruise segments at level ``z`` that hit ``led_3d`` or fixed claims."""
    o_xy = np.asarray(leg_req.origin, float)[:2] if origin_term is not None else None
    d_xy = np.asarray(leg_req.dest, float)[:2] if dest_term is not None else None
    o_r = terminal_radius(origin_term, cfg_3d) if origin_term is not None else 0.0
    d_r = terminal_radius(dest_term, cfg_3d) if dest_term is not None else 0.0
    bad: list[int] = []
    for k, ((p0, t0), (p1, t1)) in enumerate(zip(pts_t, pts_t[1:])):
        a = (float(p0[0]), float(p0[1]), z)
        b = (float(p1[0]), float(p1[1]), z)
        tid = (
            origin_term.id
            if o_xy is not None and segment_overlaps_column(a, b, o_xy, o_r, cfg_3d)
            else dest_term.id
            if d_xy is not None and segment_overlaps_column(a, b, d_xy, d_r, cfg_3d)
            else None
        )
        if cfg_3d.fixed_exit_lanes:
            if k == 0 and origin_term is not None:
                tid = origin_term.id
            if (
                k == len(pts_t) - 2
                and dest_term is not None
                and not (origin_term is not None and len(pts_t) == 2)
            ):
                tid = dest_term.id
        seg = corridor_segment_volume(a, t0, b, t1, cfg_3d, terminal_id=tid)
        if led_3d.any_conflict([seg]) or not _fixed_loads_allow(
            [seg], cfg_3d, row_index_3d, protected_ids, fixed_loads_3d
        ):
            bad.append(k)
    return bad


def _try_leg_mid_flight_switch(
    base_by_l: Mapping[int, OperationalIntent],
    leg_req: FlightRequest,
    cfg_3d: SimConfig,
    model_3d: CostModel,
    led_3d: ReservationLedger,
    tcap_3d: TerminalCapacity,
    row_index_3d: RowIndex,
    protected_ids: AbstractSet[Any],
    fixed_loads_3d: Mapping[RowKey, int],
    *,
    speed_fraction: float,
    extra_admit: Any = None,
) -> tuple[OperationalIntent | None, int]:
    """Search 1-step (``la -> lb``) and 2-step (``la -> lb -> la``) chord-ramp switches."""
    levels = cfg_3d.flight_levels_m
    k_levels = len(levels)
    origin_term = as_terminal(leg_req.origin_terminal)
    dest_term = as_terminal(leg_req.dest_terminal)
    bad_by_l = {
        la: _find_bad_leg_segs(
            base_by_l[la].centerline or (),
            leg_req,
            cfg_3d,
            led_3d,
            row_index_3d,
            protected_ids,
            fixed_loads_3d,
            origin_term,
            dest_term,
            levels[la],
        )
        for la in range(k_levels)
    }
    best: tuple[float, float, int, OperationalIntent] | None = None
    pairs = sorted(
        ((la, lb) for la in range(k_levels) for lb in range(k_levels) if lb != la),
        key=lambda p: (abs(p[1] - p[0]), p[0], p[1]),
    )

    def _admitted(ci: OperationalIntent) -> bool:
        if not ci.volumes or led_3d.any_conflict(ci.volumes):
            return False
        if not tcap_3d.reservation_admitted(ci.volumes, origin_term, dest_term):
            return False
        if not _fixed_loads_allow(ci.volumes, cfg_3d, row_index_3d, protected_ids, fixed_loads_3d):
            return False
        if extra_admit is not None and not extra_admit(ci):
            return False
        return True

    for max_m in (10, None):
        for la, lb in pairs:
            bad = bad_by_l[la]
            if not bad:
                continue
            base_la = base_by_l[la]
            pts_t = base_la.centerline
            if not pts_t:
                continue
            za, zb = float(levels[la]), float(levels[lb])
            min_r = max(1, math.ceil(abs(zb - za) / (float(cfg_3d.climb_rate_mps) * float(cfg_3d.dt_s))))
            max_r = min(len(pts_t) - 1, max(2, min_r + 1))
            i0, i1 = bad[0], bad[-1]
            m_lim = (i0 + 1) if max_m is None else min(i0 + 1, max_m + 1)

            # 1-step transition la -> lb covering all bad segments starting at i0.
            for r in range(min_r, max_r + 1):
                for m in range(m_lim):
                    s, e = i0 - m, i0 - m + r
                    if e >= len(pts_t):
                        continue
                    cand_pts = [
                        (
                            np.array(
                                [
                                    p[0],
                                    p[1],
                                    za if k <= s else zb if k >= e else za + ((k - s) / r) * (zb - za),
                                ],
                                dtype=float,
                            ),
                            t,
                        )
                        for k, (p, t) in enumerate(pts_t)
                    ]
                    if not _speed_and_climb_ok(cand_pts, cfg_3d, speed_fraction):
                        continue
                    ci, cdz = _build_timed_leg_intent(
                        cand_pts, base_la, leg_req, cfg_3d, origin_term, dest_term
                    )
                    if _admitted(ci):
                        ac = _intent_alt_cost(ci, model_3d, cfg_3d)
                        cand_key = (ac, cdz)
                        if best is None or cand_key < best[:2]:
                            best = (ac, cdz, la, ci)

            # 2-step out-and-back transition la -> lb -> la around [i0, i1].
            for r in range(min_r, max_r + 1):
                for m in range(m_lim):
                    su, eu = i0 - m, i0 - m + r
                    for pb in range(6):
                        sd, ed = i1 + 1 + pb, i1 + 1 + pb + r
                        if eu > sd or ed >= len(pts_t):
                            continue
                        cand_pts = [
                            (
                                np.array(
                                    [
                                        pt[0],
                                        pt[1],
                                        za
                                        if (k <= su or k >= ed)
                                        else za + ((k - su) / r) * (zb - za)
                                        if k < eu
                                        else zb
                                        if k <= sd
                                        else zb + ((k - sd) / r) * (za - zb),
                                    ],
                                    dtype=float,
                                ),
                                t,
                            )
                            for k, (pt, t) in enumerate(pts_t)
                        ]
                        if not _speed_and_climb_ok(cand_pts, cfg_3d, speed_fraction):
                            continue
                        ci, cdz = _build_timed_leg_intent(
                            cand_pts, base_la, leg_req, cfg_3d, origin_term, dest_term
                        )
                        if _admitted(ci):
                            ac = _intent_alt_cost(ci, model_3d, cfg_3d)
                            cand_key = (ac, cdz)
                            if best is None or cand_key < best[:2]:
                                best = (ac, cdz, la, ci)
        if best is not None:
            return best[3], best[2]
    return None, 0


def _lift_spilled_flight(
    col: Column,
    req: FlightRequest,
    cfg_3d: SimConfig,
    model_3d: CostModel,
    led_3d: ReservationLedger,
    tcap_3d: TerminalCapacity,
    row_index_3d: RowIndex,
    protected_ids: AbstractSet[Any],
    fixed_loads_3d: Mapping[RowKey, int],
    *,
    pricing_mode: str,
    arrival_snap_s: float,
    speed_fraction: float,
    extra_admit: Any = None,
) -> tuple[OperationalIntent | None, int, int | None]:
    """Try static levels (incl. independent round-trip legs), then mid-flight chord ramps."""
    k_levels = cfg_3d.n_levels
    origin_term = as_terminal(req.origin_terminal)
    dest_term = as_terminal(req.dest_terminal)

    def _admitted(intent: OperationalIntent) -> bool:
        return (
            intent.accepted
            and bool(intent.volumes)
            and not led_3d.any_conflict(intent.volumes)
            and tcap_3d.reservation_admitted(intent.volumes, origin_term, dest_term)
            and _fixed_loads_allow(intent.volumes, cfg_3d, row_index_3d, protected_ids, fixed_loads_3d)
            and (extra_admit is None or extra_admit(intent))
        )

    if not col.is_round_trip:
        base_by_l: dict[int, OperationalIntent] = {}
        best_static: tuple[float, int, OperationalIntent] | None = None
        for la in range(k_levels):
            intent, _ = translate_column_3d(
                col,
                req,
                cfg_3d,
                level=la,
                pricing_mode=pricing_mode,
                arrival_snap_s=arrival_snap_s,
                speed_fraction=speed_fraction,
            )
            if intent.accepted and intent.volumes:
                base_by_l[la] = intent
                if _admitted(intent):
                    ac = _intent_alt_cost(intent, model_3d, cfg_3d)
                    if best_static is None or (ac, la) < best_static[:2]:
                        best_static = (ac, la, intent)
        if best_static is not None:
            return best_static[2], best_static[1], None
        if len(base_by_l) < k_levels:
            return None, 0, None
        switched, init_lv = _try_leg_mid_flight_switch(
            base_by_l,
            req,
            cfg_3d,
            model_3d,
            led_3d,
            tcap_3d,
            row_index_3d,
            protected_ids,
            fixed_loads_3d,
            speed_fraction=speed_fraction,
            extra_admit=extra_admit,
        )
        return switched, init_lv, None

    # Round-trip: try static (la_out, la_ret) pairs cheapest-first before mid-flight switches.
    best_rt: tuple[float, int, int, OperationalIntent, int | None] | None = None
    for la_out in range(k_levels):
        for la_ret in range(k_levels):
            intent, eff_ret = translate_column_3d(
                col,
                req,
                cfg_3d,
                level=la_out,
                return_level=la_ret,
                pricing_mode=pricing_mode,
                arrival_snap_s=arrival_snap_s,
                speed_fraction=speed_fraction,
            )
            if _admitted(intent):
                ac = _intent_alt_cost(intent, model_3d, cfg_3d)
                key = (ac, la_out, la_ret)
                if best_rt is None or key < best_rt[:3]:
                    best_rt = (ac, la_out, la_ret, intent, eff_ret)
    if best_rt is not None:
        return best_rt[3], best_rt[1], best_rt[4]

    # Fall back to mid-flight switch on the outbound leg (with static return) or return leg.
    assert col.return_departure_step is not None
    out_req = _outbound_request(req)
    turnaround = cfg_3d.turnaround_s if req.turnaround_s is None else float(req.turnaround_s)
    for ret_lv in range(k_levels):
        out_bases: dict[int, OperationalIntent] = {}
        for la in range(k_levels):
            oc = Column(
                col.flight_id, col.departure_step, la,
                col.origin_lane_idx, col.dest_lane_idx, col.cell_path, 0.0,
            )
            oi = _translate_single_leg_3d(
                oc, out_req, cfg_3d,
                pricing_mode=pricing_mode,
                arrival_snap_s=arrival_snap_s,
                speed_fraction=speed_fraction,
            )
            if oi.accepted and oi.volumes:
                out_bases[la] = oi
        if len(out_bases) < k_levels:
            break

        def _rt_out_admit(cand_out: OperationalIntent, _rlv: int = ret_lv) -> bool:
            landed = float(max(v.t_end for v in cand_out.volumes or ()))
            min_rs = int(math.ceil((landed + turnaround) / cfg_3d.dt_s))
            ers = max(int(col.return_departure_step or 0), min_rs)
            bc = Column(
                col.flight_id, ers, _rlv,
                col.return_origin_lane_idx, col.return_dest_lane_idx, col.return_cell_path, 0.0,
            )
            bi = _translate_single_leg_3d(
                bc, _return_request(req, landed, landed + turnaround), cfg_3d,
                pricing_mode=pricing_mode, arrival_snap_s=arrival_snap_s, speed_fraction=speed_fraction,
            )
            if not bi.accepted or not bi.volumes:
                return False
            joined = _join_round_trip(req, cfg_3d, cand_out, bi, landed)
            return joined is not None and _admitted(joined[0])

        sw_out, init_out = _try_leg_mid_flight_switch(
            out_bases, out_req, cfg_3d, model_3d, led_3d, tcap_3d,
            row_index_3d, protected_ids, fixed_loads_3d,
            speed_fraction=speed_fraction, extra_admit=_rt_out_admit,
        )
        if sw_out is not None and sw_out.volumes:
            landed = float(max(v.t_end for v in sw_out.volumes))
            min_rs = int(math.ceil((landed + turnaround) / cfg_3d.dt_s))
            ers = max(int(col.return_departure_step), min_rs)
            bc = Column(
                col.flight_id, ers, ret_lv,
                col.return_origin_lane_idx, col.return_dest_lane_idx, col.return_cell_path, 0.0,
            )
            bi = _translate_single_leg_3d(
                bc, _return_request(req, landed, landed + turnaround), cfg_3d,
                pricing_mode=pricing_mode, arrival_snap_s=arrival_snap_s, speed_fraction=speed_fraction,
            )
            joined = _join_round_trip(req, cfg_3d, sw_out, bi, landed)
            if joined is not None:
                return replace(joined[0], cost=trajectory_cost(joined[0], cfg_3d)), init_out, ers

    for out_lv in range(k_levels):
        oc = Column(
            col.flight_id, col.departure_step, out_lv,
            col.origin_lane_idx, col.dest_lane_idx, col.cell_path, 0.0,
        )
        oi = _translate_single_leg_3d(
            oc, out_req, cfg_3d,
            pricing_mode=pricing_mode, arrival_snap_s=arrival_snap_s, speed_fraction=speed_fraction,
        )
        if not _admitted(oi) or not oi.volumes:
            continue
        landed = float(max(v.t_end for v in oi.volumes))
        min_rs = int(math.ceil((landed + turnaround) / cfg_3d.dt_s))
        ers = max(int(col.return_departure_step), min_rs)
        ret_req = _return_request(req, landed, landed + turnaround)
        ret_bases: dict[int, OperationalIntent] = {}
        for la in range(k_levels):
            bc = Column(
                col.flight_id, ers, la,
                col.return_origin_lane_idx, col.return_dest_lane_idx, col.return_cell_path, 0.0,
            )
            bi = _translate_single_leg_3d(
                bc, ret_req, cfg_3d,
                pricing_mode=pricing_mode, arrival_snap_s=arrival_snap_s, speed_fraction=speed_fraction,
            )
            if bi.accepted and bi.volumes:
                ret_bases[la] = bi
        if len(ret_bases) < k_levels:
            continue

        def _rt_ret_admit(cand_ret: OperationalIntent, _oi: OperationalIntent = oi, _l: float = landed) -> bool:
            joined = _join_round_trip(req, cfg_3d, _oi, cand_ret, _l)
            return joined is not None and _admitted(joined[0])

        sw_ret, _ = _try_leg_mid_flight_switch(
            ret_bases, ret_req, cfg_3d, model_3d, led_3d, tcap_3d,
            row_index_3d, protected_ids, fixed_loads_3d,
            speed_fraction=speed_fraction, extra_admit=_rt_ret_admit,
        )
        if sw_ret is not None:
            joined = _join_round_trip(req, cfg_3d, oi, sw_ret, landed)
            if joined is not None:
                return replace(joined[0], cost=trajectory_cost(joined[0], cfg_3d)), out_lv, ers
    return None, 0, None


def _build_live_ledger(
    intents_3d: Mapping[int, OperationalIntent],
    cfg_3d: SimConfig,
    terms: Sequence[tuple[Any, Terminal]],
) -> tuple[ReservationLedger, TerminalCapacity]:
    """Build a dynamic 3D ledger with ``TerminalCapacity`` tracking commit and release."""
    led = ReservationLedger(cfg_3d)
    tcap = TerminalCapacity(cfg_3d, led, track_removal=True)
    led.subscribe(tcap.on_commit)
    led.subscribe_release(tcap.on_release)
    for center, term in terms:
        led.register_static_terminal(center, term)
    for fid, intent in intents_3d.items():
        if intent.accepted and intent.volumes:
            led.commit(fid, intent.volumes)
    return led, tcap


def _scoped_sat_rows(
    graph: Any,
    target_lv: int,
    sat_by_ls: Mapping[tuple[int, int], set[RowKey]],
    sat_terms: AbstractSet[RowKey],
    cfg_3d: SimConfig,
    *,
    map_level_to_zero: bool = False,
) -> frozenset[RowKey]:
    """Filter saturated 3D rows to the local bounding box and time window of ``graph``."""
    sc = _claim_scope(graph)
    pitch = float(cfg_3d.corridor_segment_len_m)
    row_h = pitch * math.sqrt(3.0) / 2.0
    s0 = math.floor(sc.t_start / cfg_3d.dt_s) - 2
    s1 = math.ceil(sc.t_end / cfg_3d.dt_s) + 2
    xmin = min(b[0] for b in sc.xy_boxes) - 3.0 * pitch
    xmax = max(b[2] for b in sc.xy_boxes) + 3.0 * pitch
    ymin = min(b[1] for b in sc.xy_boxes) - 3.0 * pitch
    ymax = max(b[3] for b in sc.xy_boxes) + 3.0 * pitch
    r_lo = math.floor(ymin / row_h) - 2
    r_hi = math.ceil(ymax / row_h) + 2
    out = set(sat_terms)
    for st in range(s0, s1 + 1):
        for r in sat_by_ls.get((target_lv, st), ()):
            if r_lo <= r[2] <= r_hi:
                hx = pitch * (r[1] + 0.5 * r[2])
                if xmin <= hx <= xmax:
                    out.add(RowKey.cell(r[1], r[2], 0, r[4]) if map_level_to_zero else r)
        for r in sat_by_ls.get((-1, st), ()):
            if r_lo <= r[2] <= r_hi:
                hx = pitch * (r[1] + 0.5 * r[2])
                if xmin <= hx <= xmax:
                    out.add(r)
    return frozenset(out)


def _search_single_flight_3d_level(
    req: FlightRequest,
    target_lv: int,
    cfg_3d: SimConfig,
    catalog: StaticTerminalCatalog,
    params_1lvl: ColGenParams,
    model_3d: CostModel,
    row_index_3d: RowIndex,
    led_3d: ReservationLedger,
    tcap_3d: TerminalCapacity,
    protected_ids: AbstractSet[Any],
    fixed_loads_3d: Mapping[RowKey, int],
    sat_by_ls: Mapping[tuple[int, int], set[RowKey]],
    sat_terms: AbstractSet[RowKey],
    *,
    pricing_mode: str,
    zeta_options: ZetaOptions | None,
    target_total_cost: float,
    deadline_mono: float,
) -> tuple[Column | None, OperationalIntent | None, bool]:
    """Run one bounded single-level route search targeting ``target_lv``.

    Return
    --------
    - output (tuple): ``(column_or_none, intent_or_none, timed_out)``.
    """
    rem_s = deadline_mono - time.monotonic()
    if rem_s <= 0.0:
        return None, None, True
    n_legs = 2 if req.return_to_origin else 1
    lv_alt = evaluate_cost(model_3d, ground_s=0.0, altitude_s=level_altitude_s(cfg_3d, target_lv, legs=n_legs))
    gd_budget = target_total_cost - lv_alt
    if gd_budget < -1e-6:
        return None, None, False
    o_t, d_t = as_terminal(req.origin_terminal), as_terminal(req.dest_terminal)
    use_zeta = pricing_mode == "zeta" and req.parked_since_s is None and req.pad_hold_after_s <= 0.0
    arrival_snap_s = float(zeta_options.arrival_snap_s) if zeta_options is not None else 0.0
    speed_fraction = float(zeta_options.speed_fraction) if zeta_options is not None else 0.05

    if use_zeta:
        from .zeta import ZetaGraph
        from .zeta_round_trip import price_round_trip_zeta

        base_opts = ZetaOptions() if zeta_options is None else zeta_options
        search_opts = replace(
            base_opts,
            max_expansions=min(int(base_opts.max_expansions), 80_000),
            max_labels=min(int(base_opts.max_labels), 80_000),
            seed_ladder_steps=min(int(base_opts.seed_ladder_steps), 5) or 5,
            early_return=True,
            endpoint_dp_check=False,
        )
        cfg_z = replace(cfg_3d, planner="zeta")
        try:
            if not req.return_to_origin:
                catalog_z = StaticTerminalCatalog(catalog.entries, cfg_z)
                fg = build_flight_graph(req, cfg_z, catalog_z, params_1lvl, _ground_pad_rows=True)
                max_dep = min(
                    fg.latest_departure_step,
                    fg.base_step + max(
                        0,
                        math.floor(max(0.0, gd_budget) / (max(1e-9, model_3d.ground_weight) * cfg_3d.dt_s)),
                    ),
                )
                fg = replace(fg, latest_departure_step=max_dep)

                def _validator(intent: OperationalIntent) -> bool:
                    capped = _cap_customer_cylinders(intent, req, cfg_3d)
                    return (
                        not led_3d.any_conflict(capped.volumes or ())
                        and tcap_3d.reservation_admitted(capped.volumes or (), o_t, d_t)
                        and _fixed_loads_allow(capped.volumes or (), cfg_3d, row_index_3d, protected_ids, fixed_loads_3d)
                    )

                rg = RouteGraph(
                    fg, cfg_z, row_index_3d, options=search_opts,
                    endpoint_validator=_validator, active_levels=(target_lv,),
                )
                fsat = _scoped_sat_rows(rg, target_lv, sat_by_ls, sat_terms, cfg_3d)
                res = zeta_search(
                    rg,
                    {},
                    SearchSettings(model=model_3d, target_cost=target_total_cost),
                    forbidden_rows=fsat,
                    deadline=time.perf_counter() + rem_s,
                )
                timed_out = res.reason == "deadline"
                if res.route is None:
                    return None, None, timed_out
                cand_col = Column(
                    flight_id=req.flight_id,
                    departure_step=res.route.departure_step,
                    level=target_lv,
                    origin_lane_idx=res.route.origin_lane_idx,
                    dest_lane_idx=res.route.dest_lane_idx,
                    cell_path=res.route.cell_path,
                    delay_s=0.0,
                )
                intent, _ = translate_column_3d(
                    cand_col, req, cfg_3d, level=target_lv,
                    pricing_mode="zeta", arrival_snap_s=arrival_snap_s, speed_fraction=speed_fraction,
                )
                return cand_col, intent, timed_out

            # Round-trip search runs on a single-level cfg matching target_lv.
            cfg_lv = replace(cfg_z, flight_levels_m=(cfg_3d.flight_levels_m[target_lv],))
            catalog_lv = StaticTerminalCatalog(catalog.entries, cfg_lv)
            fg_lv = build_flight_graph(req, cfg_lv, catalog_lv, params_1lvl, _ground_pad_rows=True)
            zg = ZetaGraph(
                fg_lv, cfg_lv, row_index_3d, options=search_opts,
                endpoint_validator=lambda it: (
                    not led_3d.any_conflict(_cap_customer_cylinders(it, _outbound_request(req), cfg_3d).volumes or ())
                    and tcap_3d.reservation_admitted(
                        _cap_customer_cylinders(it, _outbound_request(req), cfg_3d).volumes or (), o_t, d_t
                    )
                ),
            )
            assert zg._round_trip is not None
            fsat_lv = _scoped_sat_rows(
                zg, target_lv, sat_by_ls, sat_terms, cfg_3d, map_level_to_zero=True
            )
            pi_f = float(params_1lvl.M) - max(0.0, gd_budget)
            rt_res = price_round_trip_zeta(
                zg, zg._round_trip, {}, pi_f, params_1lvl,
                forbidden_rows=fsat_lv,
                deadline=time.perf_counter() + rem_s,
            )
            timed_out = rt_res.reason == "deadline"
            if rt_res.column is None:
                return None, None, timed_out
            cand_col = replace(rt_res.column, level=target_lv, delay_s=0.0)
            intent, eff_ret = translate_column_3d(
                cand_col, req, cfg_3d, level=target_lv,
                pricing_mode="zeta", arrival_snap_s=arrival_snap_s, speed_fraction=speed_fraction,
            )
            if eff_ret is not None:
                cand_col = replace(cand_col, return_departure_step=eff_ret)
            return cand_col, intent, timed_out
        except (FlightGraphInfeasible, TimeoutError):
            return None, None, time.monotonic() >= deadline_mono

    # DP fallback (exact lattice timing, including single-leg pad holds).
    try:
        catalog_dp = catalog if catalog._cfg == cfg_3d else StaticTerminalCatalog(catalog.entries, cfg_3d)
        fg = build_flight_graph(req, cfg_3d, catalog_dp, params_1lvl, _ground_pad_rows=True)
        rg_scope = RouteGraph(
            fg, cfg_3d, row_index_3d,
            options=ZetaOptions(arrival_snap_s=0.0), active_levels=(target_lv,),
        )
        fsat = _scoped_sat_rows(rg_scope, target_lv, sat_by_ls, sat_terms, cfg_3d)
        cand = find_feasible_column(
            fg,
            cfg_3d,
            forbidden_rows=fsat,
            improve_below_delay_s=target_total_cost,
            deadline=deadline_mono,
            model=model_3d,
            _level=target_lv,
        )
        if cand is None:
            return None, None, time.monotonic() >= deadline_mono
        intent, eff_ret = translate_column_3d(
            cand, req, cfg_3d, level=target_lv,
            pricing_mode="dp", arrival_snap_s=0.0, speed_fraction=0.05,
        )
        if eff_ret is not None:
            cand = replace(cand, return_departure_step=eff_ret)
        return cand, intent, False
    except (FlightGraphInfeasible, TimeoutError):
        return None, None, time.monotonic() >= deadline_mono


def lift_2d_schedule_to_3d(
    selection_2d: Mapping[int, Column],
    candidate_pool: Sequence[Column],
    requests: Sequence[FlightRequest],
    cfg_3d: SimConfig,
    catalog: StaticTerminalCatalog,
    params: ColGenParams,
    *,
    pricing_mode: str = "zeta",
    zeta_options: ZetaOptions | None = None,
    fixed_claims_3d: Iterable[AbstractSet[RowKey]] = (),
    deadline: float | None = None,
) -> Lift3DResult:
    """Lift a unified 2D ``cell_capacity = K`` schedule to verified ``K``-level 3D intents.

    Parameters
    ------------
    - selection_2d (Mapping[int, Column]): 2D master incumbent keyed by flight ID.
    - candidate_pool (Sequence[Column]): all 2D candidate columns available for Stage 1 nudge.
    - requests (Sequence[FlightRequest]): cohort requests.
    - cfg_3d (SimConfig): full ``K``-level simulator config (``K == params.cell_capacity``).
    - catalog (StaticTerminalCatalog): unified static + request-endpoint terminal catalog.
    - params (ColGenParams): solver parameters (objective, solver preference, capacities).
    - pricing_mode (str): ``"zeta"`` or ``"dp"`` translation and Stage-2 search mode.
    - zeta_options (ZetaOptions | None): Zeta timing/search options when ``pricing_mode == "zeta"``.
    - fixed_claims_3d (Iterable[AbstractSet[RowKey]]): pre-committed 3D claims enforced on lift.
    - deadline (float | None): optional ``time.monotonic()`` cutoff bounding repair and nudge.

    Return
    --------
    - output (Lift3DResult): verified 3D columns, intents, and stage diagnostics.
    """
    started = time.monotonic()
    k_levels = cfg_3d.n_levels
    cfg_2d = replace(cfg_3d, flight_levels_m=(cfg_3d.flight_levels_m[0],))
    terms = catalog.entries
    req_by_id = {r.flight_id: r for r in requests}
    model_3d = cost_model(cfg_3d, params)
    params_1lvl = replace(params, cell_capacity=1, ground_pad_capacity=1)
    protected_ids = frozenset(t.id for _, t in terms)
    row_index_3d = RowIndex(
        {t.id: t.capacity for _, t in terms},
        cell_capacity=1,
        ground_pad_capacity=1,
    )
    row_index_2d = RowIndex(
        {t.id: t.capacity for _, t in terms},
        cell_capacity=params.cell_capacity,
        ground_pad_capacity=params.ground_pad_capacity,
    )
    fixed_loads_3d: collections.Counter[RowKey] = collections.Counter(
        row for claims in fixed_claims_3d for row in frozenset(claims)
    )
    fixed_loads_2d: collections.Counter[RowKey] = collections.Counter(
        row
        for claims in project_fixed_claims_to_2d(fixed_claims_3d, k_levels)
        for row in claims
    )
    arrival_snap_s = (
        float(zeta_options.arrival_snap_s)
        if (pricing_mode == "zeta" and zeta_options is not None)
        else 0.0
    )
    speed_fraction = (
        float(zeta_options.speed_fraction)
        if (pricing_mode == "zeta" and zeta_options is not None)
        else 0.05
    )
    eff_deadline = math.inf if deadline is None else float(deadline)
    prefer_gurobi = params.solver == "gurobi"

    def _row_2d_claims(intent: OperationalIntent) -> frozenset[RowKey]:
        return _projected_2d_claims(intent.volumes or (), cfg_2d, row_index_2d, protected_ids)

    def _row_3d_claims(intent: OperationalIntent) -> frozenset[RowKey]:
        return reservation_claims(
            intent.volumes or (),
            cfg_3d,
            row_index=row_index_3d,
            protected_terminal_ids=protected_ids,
            ground_pad_rows=True,
        )

    def _run_stage0_static_and_lift(
        sel: Mapping[int, Column],
        *,
        allow_repair: bool = False,
    ) -> tuple[
        dict[int, OperationalIntent],
        dict[int, Column],
        dict[str, Any],
        list[int],
    ]:
        ordered_fids = sorted(sel)
        fid_to_v = {fid: idx for idx, fid in enumerate(ordered_fids)}
        n = len(ordered_fids)
        intents_0 = {
            fid: translate_column_3d(
                sel[fid],
                req_by_id[fid],
                cfg_3d,
                level=0,
                pricing_mode=pricing_mode,
                arrival_snap_s=arrival_snap_s,
                speed_fraction=speed_fraction,
            )[0]
            for fid in ordered_fids
        }
        led_0 = ReservationLedger(cfg_3d)
        adj_3d: list[set[int]] = [set() for _ in range(n)]
        overflight_pairs: set[tuple[int, int]] = set()
        ground_band_top = float(cfg_3d.ground_level_m) + float(cfg_3d.ground_box_height_m) + 1e-6
        for fid in ordered_fids:
            u = fid_to_v[fid]
            vols = intents_0[fid].volumes or ()
            for pfid, pvol in led_0.conflicts(vols):
                if pfid == -1:
                    continue
                w = fid_to_v[pfid]
                for ivol in vols:
                    if not volumes_conflict(ivol, pvol):
                        continue
                    ic = isinstance(ivol.shape, CylinderSpec)
                    pc = isinstance(pvol.shape, CylinderSpec)
                    if not ic and not pc:
                        adj_3d[u].add(w)
                        adj_3d[w].add(u)
                    elif ic and not pc and ivol.terminal_id is None and ivol.shape.z_hi > ground_band_top:
                        overflight_pairs.add((u, w))
                    elif pc and not ic and pvol.terminal_id is None and pvol.shape.z_hi > ground_band_top:
                        overflight_pairs.add((w, u))
            led_0.commit(fid, vols)

        undir: list[set[int]] = [set(s) for s in adj_3d]
        for vp, vo in overflight_pairs:
            if vp != vo:
                undir[vp].add(vo)
                undir[vo].add(vp)
        alt_costs = [
            [
                evaluate_cost(
                    model_3d,
                    ground_s=0.0,
                    altitude_s=level_altitude_s(
                        cfg_3d, c, legs=2 if sel[fid].is_round_trip else 1
                    ),
                )
                for c in range(k_levels)
            ]
            for fid in ordered_fids
        ]
        alt_cost_lv1 = {v: alt_costs[v][1] for v in range(n)}
        colors = [0] * n
        visited = [False] * n
        coloring_methods: collections.Counter[str] = collections.Counter()
        for start in range(n):
            if visited[start]:
                continue
            comp: list[int] = []
            q: collections.deque[int] = collections.deque((start,))
            visited[start] = True
            while q:
                u = q.popleft()
                comp.append(u)
                for w in undir[u]:
                    if not visited[w]:
                        visited[w] = True
                        q.append(w)
            if len(comp) == 1:
                colors[start] = 0
                continue
            comp_set = set(comp)
            comp_ov = [(vp, vo) for vp, vo in overflight_pairs if vp in comp_set and vo in comp_set]
            if k_levels == 2:
                ok_bip, bip_cols = _color_component_k2_bfs_2sat(comp, adj_3d, comp_ov, alt_cost_lv1)
                if ok_bip:
                    coloring_methods["k2_bfs_2sat"] += 1
                    for v, c in bip_cols.items():
                        colors[v] = c
                    continue
            rem_t = min(15.0, max(0.2, eff_deadline - time.monotonic()))
            coloring_methods["milp_oct" if k_levels == 2 else "milp"] += 1
            milp_cols = _color_component_milp(
                comp,
                adj_3d,
                comp_ov,
                k_levels,
                alt_costs,
                prefer_gurobi=prefer_gurobi,
                time_limit_s=rem_t,
            )
            for v, c in milp_cols.items():
                colors[v] = c

        led_3d, tcap_3d = _build_live_ledger({}, cfg_3d, terms)
        s0_loads_2d: collections.Counter[RowKey] = collections.Counter(fixed_loads_2d)

        def _s0_2d_allows(intent: OperationalIntent) -> bool:
            cl2 = _row_2d_claims(intent)
            return all(s0_loads_2d[r] < row_index_2d.cap(r) for r in cl2)

        def _s0_commit_2d(intent: OperationalIntent) -> None:
            s0_loads_2d.update(_row_2d_claims(intent))

        intents_3d: dict[int, OperationalIntent] = {}
        cols_out: dict[int, Column] = {}
        spilled_fids: list[int] = []
        for v, fid in enumerate(ordered_fids):
            c = colors[v]
            if c < 0:
                spilled_fids.append(fid)
                continue
            req = req_by_id[fid]
            intent, eff_ret = translate_column_3d(
                sel[fid],
                req,
                cfg_3d,
                level=c,
                pricing_mode=pricing_mode,
                arrival_snap_s=arrival_snap_s,
                speed_fraction=speed_fraction,
            )
            o_t, d_t = as_terminal(req.origin_terminal), as_terminal(req.dest_terminal)
            if (
                intent.accepted
                and intent.volumes
                and not led_3d.any_conflict(intent.volumes)
                and tcap_3d.reservation_admitted(intent.volumes, o_t, d_t)
                and _fixed_loads_allow(intent.volumes, cfg_3d, row_index_3d, protected_ids, fixed_loads_3d)
                and _s0_2d_allows(intent)
            ):
                led_3d.commit(fid, intent.volumes)
                _s0_commit_2d(intent)
                intents_3d[fid] = intent
                cols_out[fid] = replace(
                    sel[fid],
                    level=c,
                    return_departure_step=eff_ret if sel[fid].is_round_trip else None,
                    delay_s=model_3d.intent_cost(intent, cfg_3d),
                )
            else:
                spilled_fids.append(fid)

        repaired_fids: list[int] = []
        unplaced_fids: list[int] = []
        for fid in spilled_fids:
            req = req_by_id[fid]
            lifted, init_lv, eff_ret = _lift_spilled_flight(
                sel[fid],
                req,
                cfg_3d,
                model_3d,
                led_3d,
                tcap_3d,
                row_index_3d,
                protected_ids,
                fixed_loads_3d,
                pricing_mode=pricing_mode,
                arrival_snap_s=arrival_snap_s,
                speed_fraction=speed_fraction,
                extra_admit=_s0_2d_allows,
            )
            if lifted is not None and lifted.volumes:
                led_3d.commit(fid, lifted.volumes)
                _s0_commit_2d(lifted)
                intents_3d[fid] = lifted
                cols_out[fid] = replace(
                    sel[fid],
                    level=init_lv,
                    return_departure_step=eff_ret if sel[fid].is_round_trip else None,
                    delay_s=model_3d.intent_cost(lifted, cfg_3d),
                )
                continue
            if not allow_repair:
                unplaced_fids.append(fid)
                continue

            # 1-flight 3D repair fallback: pool candidates (+ shifts), then bounded search.
            o_t, d_t = as_terminal(req.origin_terminal), as_terminal(req.dest_terminal)
            placed = False
            cands = list(pool_by_fid.get(fid, ()))
            for pcol in cands:
                for lv in range(k_levels):
                    cand_it, eff_ret_p = translate_column_3d(
                        pcol, req, cfg_3d, level=lv,
                        pricing_mode=pricing_mode, arrival_snap_s=arrival_snap_s, speed_fraction=speed_fraction,
                    )
                    if (
                        cand_it.accepted
                        and cand_it.volumes
                        and not led_3d.any_conflict(cand_it.volumes)
                        and tcap_3d.reservation_admitted(cand_it.volumes, o_t, d_t)
                        and _fixed_loads_allow(cand_it.volumes, cfg_3d, row_index_3d, protected_ids, fixed_loads_3d)
                        and _s0_2d_allows(cand_it)
                    ):
                        led_3d.commit(fid, cand_it.volumes)
                        _s0_commit_2d(cand_it)
                        intents_3d[fid] = cand_it
                        cols_out[fid] = replace(
                            pcol,
                            level=lv,
                            return_departure_step=eff_ret_p if pcol.is_round_trip else None,
                            delay_s=model_3d.intent_cost(cand_it, cfg_3d),
                        )
                        repaired_fids.append(fid)
                        placed = True
                        break
                if placed:
                    break
            if not placed and time.monotonic() < eff_deadline - 0.1:
                loads_3d: collections.Counter[RowKey] = collections.Counter(fixed_loads_3d)
                sat_ls: dict[tuple[int, int], set[RowKey]] = collections.defaultdict(set)
                sat_t: set[RowKey] = set()
                for row, ld in loads_3d.items():
                    if ld >= row_index_3d.cap(row):
                        (sat_ls[(row[3], row[4])] if row[0] == "cell" else sat_t).add(row)
                for p_it in intents_3d.values():
                    for row in _row_3d_claims(p_it):
                        loads_3d[row] += 1
                        if loads_3d[row] >= row_index_3d.cap(row):
                            (sat_ls[(row[3], row[4])] if row[0] == "cell" else sat_t).add(row)
                for lv in range(k_levels):
                    rem_flight = min(2.0, max(0.2, eff_deadline - time.monotonic()))
                    scol, sit, _to = _search_single_flight_3d_level(
                        req,
                        lv,
                        cfg_3d,
                        catalog,
                        params_1lvl,
                        model_3d,
                        row_index_3d,
                        led_3d,
                        tcap_3d,
                        protected_ids,
                        fixed_loads_3d,
                        sat_ls,
                        sat_t,
                        pricing_mode=pricing_mode,
                        zeta_options=zeta_options,
                        target_total_cost=float(params.M),
                        deadline_mono=min(eff_deadline, time.monotonic() + rem_flight),
                    )
                    if (
                        scol is not None
                        and sit is not None
                        and sit.accepted
                        and sit.volumes
                        and not led_3d.any_conflict(sit.volumes)
                        and tcap_3d.reservation_admitted(sit.volumes, o_t, d_t)
                        and _fixed_loads_allow(sit.volumes, cfg_3d, row_index_3d, protected_ids, fixed_loads_3d)
                        and _s0_2d_allows(sit)
                    ):
                        led_3d.commit(fid, sit.volumes)
                        _s0_commit_2d(sit)
                        intents_3d[fid] = sit
                        cols_out[fid] = replace(
                            scol,
                            delay_s=model_3d.intent_cost(sit, cfg_3d),
                        )
                        repaired_fids.append(fid)
                        placed = True
                        break
            if not placed:
                unplaced_fids.append(fid)

        meta = {
            "edges_3d": sum(len(s) for s in adj_3d) // 2,
            "box_cyl_overflight_pairs": len(overflight_pairs),
            "spilled_count": len(spilled_fids),
            "repaired_count": len(repaired_fids),
            "unplaced_flight_ids": unplaced_fids,
            "coloring_methods": dict(sorted(coloring_methods.items())),
        }
        return intents_3d, cols_out, meta, unplaced_fids

    # Build deduplicated candidate pool per flight for Stage 0 repair and Stage 1 nudge.
    pool_by_fid: dict[int, list[Column]] = collections.defaultdict(list)
    seen_key: dict[int, set[tuple[Any, ...]]] = collections.defaultdict(set)
    for src in (candidate_pool, selection_2d.values()):
        for col in src:
            key = (
                col.departure_step,
                col.origin_lane_idx,
                col.dest_lane_idx,
                col.cell_path,
                col.return_departure_step,
                col.return_origin_lane_idx,
                col.return_dest_lane_idx,
                col.return_cell_path,
            )
            if key not in seen_key[col.flight_id]:
                seen_key[col.flight_id].add(key)
                pool_by_fid[col.flight_id].append(col)
    for fid in pool_by_fid:
        pool_by_fid[fid].sort(key=lambda c: c.delay_s)

    # --- Stage 0 ---
    t0 = time.monotonic()
    intents_cur, sel_cur, s0_meta, unplaced_0 = _run_stage0_static_and_lift(
        selection_2d, allow_repair=True
    )
    s0_summary = _summarize_schedule(intents_cur, requests, cfg_3d, model_3d, terms, extra=s0_meta)
    w0 = time.monotonic() - t0
    if s0_summary["conflict"] is not None:
        raise RuntimeError(f"post-hoc 3D lift Stage 0 conflict: {s0_summary['conflict']}")

    # Maintain projected 2D sector loads so Stage 1/2 keep violated_rows == 0.
    loads_2d: collections.Counter[RowKey] = collections.Counter(fixed_loads_2d)
    claims_2d_by_fid: dict[int, frozenset[RowKey]] = {}
    for fid, it in intents_cur.items():
        cl2 = _row_2d_claims(it)
        claims_2d_by_fid[fid] = cl2
        loads_2d.update(cl2)

    def _can_replace_2d(fid: int, new_cl2: frozenset[RowKey]) -> bool:
        old_cl2 = claims_2d_by_fid.get(fid, frozenset())
        for row in new_cl2:
            if row not in old_cl2 and loads_2d[row] >= row_index_2d.cap(row):
                return False
        return True

    def _has_work(intents_map: Mapping[int, OperationalIntent]) -> bool:
        return any(
            _intent_alt_cost(it, model_3d, cfg_3d) > 1e-6
            or _intent_level_info(it, cfg_3d)[0] == "mid"
            for it in intents_map.values()
        )

    # --- Stage 1: Zero-search candidate-pool downward nudge ---
    t1 = time.monotonic()
    s1_nudged_fids: set[int] = set()
    s1_summary = s0_summary
    if _has_work(intents_cur) and time.monotonic() < eff_deadline - 0.1 and not unplaced_0:
        sel_s1 = dict(sel_cur)
        intents_s1 = dict(intents_cur)
        for outer in range(2):
            if time.monotonic() >= eff_deadline - 0.1:
                break
            led, tcap = _build_live_ledger(intents_s1, cfg_3d, terms)
            inner_moves = 0
            for _inner in range(3):
                if time.monotonic() >= eff_deadline - 0.1:
                    break
                moved = 0
                elevated = []
                for fid, it in intents_s1.items():
                    ac = _intent_alt_cost(it, model_3d, cfg_3d)
                    is_mid = 1 if _intent_level_info(it, cfg_3d)[0] == "mid" else 0
                    if ac > 1e-6 or is_mid:
                        elevated.append((-is_mid, -ac, -(_intent_gd_cost(it, model_3d, cfg_3d) + ac), fid))
                elevated.sort()
                for neg_is_mid, _neg_ac, _neg_tot, fid in elevated:
                    if time.monotonic() >= eff_deadline - 0.1:
                        break
                    is_mid = neg_is_mid == -1
                    req = req_by_id[fid]
                    o_t, d_t = as_terminal(req.origin_terminal), as_terminal(req.dest_terminal)
                    cur_it = intents_s1[fid]
                    cur_total = _intent_gd_cost(cur_it, model_3d, cfg_3d) + _intent_alt_cost(cur_it, model_3d, cfg_3d)
                    n_legs = 2 if sel_s1[fid].is_round_trip else 1
                    lv_alt_costs = [
                        evaluate_cost(model_3d, ground_s=0.0, altitude_s=level_altitude_s(cfg_3d, lv, legs=n_legs))
                        for lv in range(k_levels)
                    ]
                    min_step_alt = lv_alt_costs[1] if k_levels > 1 else 0.0
                    cands: list[tuple[int, float, int, Column]] = []
                    for col in pool_by_fid.get(fid, ()):
                        max_delay = cur_total if not is_mid else cur_total + 5.0
                        if col.delay_s >= max_delay - 1e-4:
                            break
                        for lv in range(k_levels - 1):
                            est = col.delay_s + lv_alt_costs[lv]
                            if est < cur_total - 1e-4:
                                cands.append((0, est, lv, col))
                        if is_mid and k_levels >= 2:
                            top_lv = k_levels - 1
                            est_top = col.delay_s + lv_alt_costs[top_lv]
                            if est_top <= cur_total + max(5.0, min_step_alt * 0.5):
                                cands.append((1, est_top, top_lv, col))
                    if not cands:
                        continue
                    cands.sort(key=lambda t: (t[0], t[1], t[2]))
                    led.release_many([fid])
                    old_cl2 = claims_2d_by_fid[fid]
                    accepted = False
                    for prio, _est, lv, col in cands:
                        cand_it, eff_ret = translate_column_3d(
                            col, req, cfg_3d, level=lv,
                            pricing_mode=pricing_mode, arrival_snap_s=arrival_snap_s, speed_fraction=speed_fraction,
                        )
                        if not cand_it.accepted or not cand_it.volumes:
                            continue
                        cand_total = _intent_gd_cost(cand_it, model_3d, cfg_3d) + _intent_alt_cost(cand_it, model_3d, cfg_3d)
                        if prio == 0 and cand_total >= cur_total - 1e-4:
                            continue
                        if prio == 1 and cand_total > cur_total + max(5.0, min_step_alt * 0.5):
                            continue
                        new_cl2 = _row_2d_claims(cand_it)
                        if (
                            not led.any_conflict(cand_it.volumes)
                            and tcap.reservation_admitted(cand_it.volumes, o_t, d_t)
                            and _fixed_loads_allow(cand_it.volumes, cfg_3d, row_index_3d, protected_ids, fixed_loads_3d)
                            and _can_replace_2d(fid, new_cl2)
                        ):
                            led.commit(fid, cand_it.volumes)
                            for r in old_cl2:
                                loads_2d[r] -= 1
                            for r in new_cl2:
                                loads_2d[r] += 1
                            claims_2d_by_fid[fid] = new_cl2
                            intents_s1[fid] = cand_it
                            sel_s1[fid] = replace(
                                col,
                                level=lv,
                                return_departure_step=eff_ret if col.is_round_trip else None,
                                delay_s=model_3d.intent_cost(cand_it, cfg_3d),
                            )
                            s1_nudged_fids.add(fid)
                            moved += 1
                            accepted = True
                            break
                    if not accepted:
                        led.commit(fid, cur_it.volumes)
                inner_moves += moved
                if moved == 0:
                    break
            if inner_moves == 0:
                break
            direct_s1 = _summarize_schedule(intents_s1, requests, cfg_3d, model_3d, terms)
            recol_it, recol_sel, _rmeta, recol_unplaced = _run_stage0_static_and_lift(sel_s1, allow_repair=False)
            if not recol_unplaced:
                recol_s1 = _summarize_schedule(recol_it, requests, cfg_3d, model_3d, terms)
                recol_loads: collections.Counter[RowKey] = collections.Counter(fixed_loads_2d)
                recol_claims = {f: _row_2d_claims(it) for f, it in recol_it.items()}
                for cl in recol_claims.values():
                    recol_loads.update(cl)
                recol_2d_ok = all(ld <= row_index_2d.cap(r) for r, ld in recol_loads.items())
                if recol_2d_ok and _prefer_recolor(direct_s1, recol_s1):
                    intents_s1 = recol_it
                    sel_s1 = recol_sel
                    claims_2d_by_fid = recol_claims
                    loads_2d = recol_loads
                    s1_summary = recol_s1
                else:
                    s1_summary = direct_s1
            else:
                s1_summary = direct_s1
            if outer == 0 and s1_summary["level_counts"].get("mid", 0) == 0 and inner_moves == 0:
                break
        intents_cur = intents_s1
        sel_cur = sel_s1
    w1 = time.monotonic() - t1

    # --- Stage 2: Bounded single-level downward route search (0..K-2 + only_mid on K-1) ---
    t2 = time.monotonic()
    s2_nudged_fids: set[int] = set()
    s2_summary = s1_summary
    s2_searches = 0
    s2_timeouts = 0
    if _has_work(intents_cur) and time.monotonic() < eff_deadline - 0.25 and not unplaced_0:
        intents_s2 = dict(intents_cur)
        sel_s2 = dict(sel_cur)
        led, tcap = _build_live_ledger(intents_s2, cfg_3d, terms)
        claims_3d_by_fid: dict[int, frozenset[RowKey]] = {
            fid: _row_3d_claims(it) for fid, it in intents_s2.items()
        }
        loads_3d: collections.Counter[RowKey] = collections.Counter(fixed_loads_3d)
        sat_by_ls: dict[tuple[int, int], set[RowKey]] = collections.defaultdict(set)
        sat_terms: set[RowKey] = set()
        for row, ld in loads_3d.items():
            if ld >= row_index_3d.cap(row):
                (sat_by_ls[(row[3], row[4])] if row[0] == "cell" else sat_terms).add(row)
        for cl in claims_3d_by_fid.values():
            for row in cl:
                loads_3d[row] += 1
                if loads_3d[row] >= row_index_3d.cap(row):
                    (sat_by_ls[(row[3], row[4])] if row[0] == "cell" else sat_terms).add(row)

        for outer in range(2):
            if outer > 0 and s2_summary["level_counts"].get("mid", 0) == 0:
                break
            if time.monotonic() >= eff_deadline - 0.25:
                break
            outer_moved = 0
            level_passes: list[tuple[int, bool, float]] = [
                (lv, False, -0.25) for lv in range(k_levels - 1)
            ]
            level_passes.append((k_levels - 1, True, 10.0))
            for target_lv, only_mid, cost_slack in level_passes:
                if time.monotonic() >= eff_deadline - 0.25:
                    break
                elevated = []
                for fid, it in intents_s2.items():
                    ac = _intent_alt_cost(it, model_3d, cfg_3d)
                    is_mid = 1 if _intent_level_info(it, cfg_3d)[0] == "mid" else 0
                    if only_mid and not is_mid:
                        continue
                    n_legs = 2 if sel_s2[fid].is_round_trip else 1
                    tgt_alt = evaluate_cost(
                        model_3d, ground_s=0.0, altitude_s=level_altitude_s(cfg_3d, target_lv, legs=n_legs)
                    )
                    if only_mid or ac > tgt_alt + 0.5:
                        elevated.append((-is_mid, -ac, -(_intent_gd_cost(it, model_3d, cfg_3d) + ac), fid))
                elevated.sort()
                for _neg_is_mid, _neg_ac, _neg_tot, fid in elevated:
                    if time.monotonic() >= eff_deadline - 0.25:
                        break
                    req = req_by_id[fid]
                    o_t, d_t = as_terminal(req.origin_terminal), as_terminal(req.dest_terminal)
                    cur_it = intents_s2[fid]
                    cur_total = _intent_gd_cost(cur_it, model_3d, cfg_3d) + _intent_alt_cost(cur_it, model_3d, cfg_3d)
                    target_c = cur_total + cost_slack
                    old_cl3 = claims_3d_by_fid[fid]
                    old_cl2 = claims_2d_by_fid[fid]

                    led.release_many([fid])
                    for row in old_cl3:
                        loads_3d[row] -= 1
                        if loads_3d[row] < row_index_3d.cap(row):
                            (sat_by_ls[(row[3], row[4])] if row[0] == "cell" else sat_terms).discard(row)

                    per_flight_s = 2.0 if only_mid else 1.2
                    s2_searches += 1
                    cand_col, cand_it, timed_out = _search_single_flight_3d_level(
                        req,
                        target_lv,
                        cfg_3d,
                        catalog,
                        params_1lvl,
                        model_3d,
                        row_index_3d,
                        led,
                        tcap,
                        protected_ids,
                        fixed_loads_3d,
                        sat_by_ls,
                        sat_terms,
                        pricing_mode=pricing_mode,
                        zeta_options=zeta_options,
                        target_total_cost=target_c,
                        deadline_mono=min(eff_deadline - 0.1, time.monotonic() + per_flight_s),
                    )
                    if timed_out:
                        s2_timeouts += 1
                    accepted = False
                    if cand_col is not None and cand_it is not None and cand_it.accepted and cand_it.volumes:
                        cand_total = _intent_gd_cost(cand_it, model_3d, cfg_3d) + _intent_alt_cost(cand_it, model_3d, cfg_3d)
                        cost_ok = (cand_total <= target_c + 1e-3) if only_mid else (cand_total < cur_total - 1e-3)
                        new_cl2 = _row_2d_claims(cand_it)
                        if (
                            cost_ok
                            and not led.any_conflict(cand_it.volumes)
                            and tcap.reservation_admitted(cand_it.volumes, o_t, d_t)
                            and _fixed_loads_allow(cand_it.volumes, cfg_3d, row_index_3d, protected_ids, fixed_loads_3d)
                            and _can_replace_2d(fid, new_cl2)
                        ):
                            led.commit(fid, cand_it.volumes)
                            new_cl3 = _row_3d_claims(cand_it)
                            claims_3d_by_fid[fid] = new_cl3
                            for row in new_cl3:
                                loads_3d[row] += 1
                                if loads_3d[row] >= row_index_3d.cap(row):
                                    (sat_by_ls[(row[3], row[4])] if row[0] == "cell" else sat_terms).add(row)
                            for r in old_cl2:
                                loads_2d[r] -= 1
                            for r in new_cl2:
                                loads_2d[r] += 1
                            claims_2d_by_fid[fid] = new_cl2
                            intents_s2[fid] = cand_it
                            sel_s2[fid] = replace(
                                cand_col,
                                level=target_lv,
                                delay_s=model_3d.intent_cost(cand_it, cfg_3d),
                            )
                            s2_nudged_fids.add(fid)
                            outer_moved += 1
                            accepted = True
                    if not accepted:
                        led.commit(fid, cur_it.volumes)
                        for row in old_cl3:
                            loads_3d[row] += 1
                            if loads_3d[row] >= row_index_3d.cap(row):
                                (sat_by_ls[(row[3], row[4])] if row[0] == "cell" else sat_terms).add(row)

            if outer_moved == 0:
                break
            direct_s2 = _summarize_schedule(intents_s2, requests, cfg_3d, model_3d, terms)
            recol_it2, recol_sel2, _rm2, recol_unplaced2 = _run_stage0_static_and_lift(sel_s2, allow_repair=False)
            if not recol_unplaced2:
                recol_s2 = _summarize_schedule(recol_it2, requests, cfg_3d, model_3d, terms)
                recol_loads2: collections.Counter[RowKey] = collections.Counter(fixed_loads_2d)
                recol_claims2 = {f: _row_2d_claims(it) for f, it in recol_it2.items()}
                for cl in recol_claims2.values():
                    recol_loads2.update(cl)
                recol_2d_ok2 = all(ld <= row_index_2d.cap(r) for r, ld in recol_loads2.items())
                if recol_2d_ok2 and _prefer_recolor(direct_s2, recol_s2):
                    intents_s2 = recol_it2
                    sel_s2 = recol_sel2
                    claims_2d_by_fid = recol_claims2
                    loads_2d = recol_loads2
                    s2_summary = recol_s2
                    led, tcap = _build_live_ledger(intents_s2, cfg_3d, terms)
                    claims_3d_by_fid = {fid: _row_3d_claims(it) for fid, it in intents_s2.items()}
                    loads_3d = collections.Counter(fixed_loads_3d)
                    sat_by_ls = collections.defaultdict(set)
                    sat_terms = set()
                    for row, ld in loads_3d.items():
                        if ld >= row_index_3d.cap(row):
                            (sat_by_ls[(row[3], row[4])] if row[0] == "cell" else sat_terms).add(row)
                    for cl in claims_3d_by_fid.values():
                        for row in cl:
                            loads_3d[row] += 1
                            if loads_3d[row] >= row_index_3d.cap(row):
                                (sat_by_ls[(row[3], row[4])] if row[0] == "cell" else sat_terms).add(row)
                else:
                    s2_summary = direct_s2
            else:
                s2_summary = direct_s2
        intents_cur = intents_s2
        sel_cur = sel_s2
    w2 = time.monotonic() - t2

    # Final independent 3D verification and 2D claim projection onto returned columns.
    final_ordered = [
        intents_cur[r.flight_id]
        for r in sorted(requests, key=lambda r: (r.t_request, r.flight_id))
        if r.flight_id in intents_cur
    ]
    final_conflict = find_interflight_conflict(final_ordered, cfg_3d, terms)
    if final_conflict is not None:
        raise RuntimeError(f"post-hoc 3D lift produced a 3D conflict: {final_conflict}")

    final_cols: dict[int, Column] = {
        fid: replace(
            sel_cur[fid],
            delay_s=model_3d.intent_cost(intents_cur[fid], cfg_3d),
            claims=claims_2d_by_fid[fid],
        )
        for fid in sorted(intents_cur)
    }

    final_summary = _summarize_schedule(intents_cur, requests, cfg_3d, model_3d, terms)
    diagnostics: dict[str, Any] = {
        "k_levels": int(k_levels),
        "flight_levels_m": tuple(float(z) for z in cfg_3d.flight_levels_m),
        "customer_hover_capped": True,
        "overflight_ordering_enforced": True,
        "edges_3d": s0_meta["edges_3d"],
        "box_cyl_overflight_pairs": s0_meta["box_cyl_overflight_pairs"],
        "spilled_count": s0_meta["spilled_count"],
        "repaired_count": s0_meta["repaired_count"],
        "unplaced_flight_ids": s0_meta["unplaced_flight_ids"],
        "coloring_methods": s0_meta["coloring_methods"],
        "stage0": {**s0_summary, "wall_s": w0},
        "stage1": {**s1_summary, "nudged_flights": len(s1_nudged_fids), "wall_s": w1},
        "stage2": {
            **s2_summary,
            "nudged_flights": len(s2_nudged_fids),
            "searches": s2_searches,
            "timeouts": s2_timeouts,
            "wall_s": w2,
        },
        "final": final_summary,
        "total_wall_s": time.monotonic() - started,
    }
    return Lift3DResult(columns=final_cols, intents=dict(sorted(intents_cur.items())), diagnostics=diagnostics)
