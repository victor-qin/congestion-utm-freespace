"""Parallel spatial route-diversity primitives for Zeta* column generation.

Provides worker-local obstacle scoping over ``RowKey`` reservations, multi-round
parallel initialization, and obstacle-avoiding searches during column generation
(see ``/context/figures/zeta_spatial_density.png``).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Hashable, Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass, replace
import math
import time
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from ...config import SimConfig
from ..hexgrid import hex_distance
from ..route_domain import RowIndex, RowKey
from ..zeta.model import SearchSettings
from ..zeta.multi_route import corners_spatial_key
from ..zeta.planner import _claim_scope
from ..zeta.search import search
from .master import RestrictedMaster
from .objective import cost_model
from .params import ColGenParams
from .row_tracker import FlightRowTracker
from .translate import Column
from .zeta import ZetaGraph, _column, _route, price_zeta, synthesize_shifted_columns

if TYPE_CHECKING:
    from .day_raghavan import DayRaghavanResult
    from .drift_pricing import RmpMatrix
    from .zeta_pool import ZetaPricingPool


_INIT_JACOBI_ROUNDS: int = 3
_CG_OBSTACLE_BUDGET: int = 88
_OBSTACLE_MAX_EXPANSIONS: int = 8_000
_DR_SPATIAL_MAX_EXPANSIONS: int = 8_000
_DR_SPATIAL_PRICE_TOL: float = 1e-3


@dataclass(frozen=True, slots=True)
class ObstacleView:
    """Per-flight delta defining hard-excluded rows for one obstacle-avoiding search.

    Attributes
    ------------
    - exempt_rows (frozenset[RowKey]): base-sweep rows subtracted for this flight.
    - extra_forbidden (frozenset[RowKey]): additional space-time hotspot cells blocked for
      this view.
    - pi_f (float | None): optional payoff cutoff for zero-dual ``price_zeta`` pruning
      (``reduced_cost = (M - delay_s) - pi_f > epsilon``); ``None`` runs unpruned ``search()``.
    - fallback_extra_forbidden (frozenset[RowKey]): optional relaxed ``extra_forbidden`` set
      retried when the primary cutoff view finds no new improving column.
    - fallback_exempt_rows (frozenset[RowKey]): base-sweep rows subtracted when running the
      relaxed fallback view.
    """

    exempt_rows: frozenset[RowKey] = frozenset()
    extra_forbidden: frozenset[RowKey] = frozenset()
    pi_f: float | None = None
    fallback_extra_forbidden: frozenset[RowKey] = frozenset()
    fallback_exempt_rows: frozenset[RowKey] = frozenset()


@dataclass(frozen=True, slots=True)
class ZetaObstacleResult:
    """Discovered routes from one flight's obstacle-avoiding view sweep.

    Attributes
    ------------
    - primary_columns (tuple[Column | None, ...]): best canonical feasible route found per view.
    - columns (tuple[Column, ...]): unseen canonical routes and micro-ladder shifts discovered.
    - complete (bool): True if every requested view completed without cap or deadline exit.
    - reason (str): completion status (``complete``, ``search_cap``, ``deadline``, etc.).
    - expanded (int): summed search expansions across requested views.
    - generated (int): summed generated labels across requested views.
    - wall_s (float): elapsed search wall time across requested views.
    """

    primary_columns: tuple[Column | None, ...]
    columns: tuple[Column, ...]
    complete: bool
    reason: str
    expanded: int
    generated: int
    wall_s: float


@dataclass(frozen=True, slots=True)
class ClaimableScope:
    """Conservative envelope of every ``RowKey`` a flight graph can ever claim.

    Attributes
    ------------
    - claimable_qr (frozenset[tuple[int, int]]): 2D hex coordinates reachable by any corridor
      segment or endpoint hover cylinder.
    - claimable_terms (frozenset[Hashable]): protected terminal IDs this flight can claim.
    - min_step (int): earliest integer claim period.
    - max_step (int): latest integer claim period.
    """

    claimable_qr: frozenset[tuple[int, int]]
    claimable_terms: frozenset[Hashable]
    min_step: int
    max_step: int

    def contains(self, row: RowKey) -> bool:
        """Return True iff ``row`` falls inside this graph's conservative claim envelope."""
        if row[0] == "cell":
            return self.min_step <= row[4] <= self.max_step and (row[1], row[2]) in self.claimable_qr
        return self.min_step <= row[2] <= self.max_step and row[1] in self.claimable_terms


def graph_claimable_scope(graph: ZetaGraph) -> ClaimableScope:
    """Compute and cache a conservative superset of all ``RowKey``s ``graph`` can claim.

    Parameters
    ------------
    - graph (ZetaGraph): flight graph owning corridor cells, endpoints, and timing bounds.

    Return
    --------
    - output (ClaimableScope): cached spatial-temporal scope envelope for obstacle filtering.
    """
    opt = graph.options
    cache_key = (
        opt.connection_radius_m,
        opt.seed_validation_radius_m,
        opt.speed_fraction,
    )
    cached = getattr(graph, "_cached_claimable_scope", None)
    if cached is not None and cached[0] == cache_key:
        return cached[1]

    rt = getattr(graph, "_round_trip", None)
    if rt is None:
        scope = _claim_scope(graph)
        xy_boxes = scope.xy_boxes
        extra_qr: frozenset[tuple[int, int]] = frozenset()
        claimable_terms = frozenset(graph.protected)
        t_start = scope.t_start
        t_end = scope.t_end
    else:
        scope_out = _claim_scope(rt.out_graph)
        scope_ret = _claim_scope(rt.ret_master_graph)
        xy_boxes = scope_out.xy_boxes + scope_ret.xy_boxes
        extra_qr = rt.pad_cells_m1
        claimable_terms = frozenset(rt.out_graph.protected) | frozenset(rt.ret_master_graph.protected)
        t_start = min(scope_out.t_start, scope_ret.t_start)
        t_end = max(scope_out.t_end, scope_ret.t_end)
    cfg = graph.cfg
    pitch = float(cfg.corridor_segment_len_m)
    radius = pitch / math.sqrt(3.0)
    row_height = pitch * math.sqrt(3.0) / 2.0
    extra_r = (
        0.0
        if opt.seed_validation_radius_m is None
        else max(0.0, float(opt.seed_validation_radius_m) - float(opt.connection_radius_m)) / 2.0
    )
    pad = radius + 1.0 + extra_r
    row_q_bounds: dict[int, list[int]] = {}
    for xmin, ymin, xmax, ymax in xy_boxes:
        r_lo = math.floor((ymin - pad) / row_height)
        r_hi = math.ceil((ymax + pad) / row_height)
        for r in range(r_lo, r_hi + 1):
            q_lo = math.floor((xmin - pad) / pitch - 0.5 * r)
            q_hi = math.ceil((xmax + pad) / pitch - 0.5 * r)
            bounds = row_q_bounds.get(r)
            if bounds is None:
                row_q_bounds[r] = [q_lo, q_hi]
            else:
                if q_lo < bounds[0]:
                    bounds[0] = q_lo
                if q_hi > bounds[1]:
                    bounds[1] = q_hi

    claimable_qr = (
        frozenset(
            (q, r)
            for r, (q_lo, q_hi) in row_q_bounds.items()
            for q in range(q_lo, q_hi + 1)
        )
        | extra_qr
    )
    dt = float(cfg.dt_s)
    min_step = math.floor(t_start / dt) - 2
    max_step = math.ceil(t_end / dt) + 2
    result = ClaimableScope(
        claimable_qr=claimable_qr,
        claimable_terms=claimable_terms,
        min_step=min_step,
        max_step=max_step,
    )
    graph._cached_claimable_scope = (cache_key, result)  # type: ignore[attr-defined]
    return result


class SweepObstacleIndex:
    """Worker-local spatial and terminal bucket index built once per obstacle sweep.

    Attributes
    ------------
    - base_by_cell (dict[tuple[int, int], list[RowKey]]): base obstacles grouped by 2D hex cell.
    - base_by_term (dict[Hashable, list[RowKey]]): base obstacles grouped by terminal ID.
    - fixed_by_cell (dict[tuple[int, int], list[RowKey]]): permanent fixed obstacles by cell.
    - fixed_by_term (dict[Hashable, list[RowKey]]): permanent fixed obstacles by terminal ID.
    """

    def __init__(
        self,
        base_forbidden: AbstractSet[RowKey],
        fixed_forbidden: AbstractSet[RowKey] = frozenset(),
    ) -> None:
        """Index ``base_forbidden`` and ``fixed_forbidden`` by spatial cell and terminal ID.

        Parameters
        ------------
        - base_forbidden (AbstractSet[RowKey]): sweep-wide committed obstacle rows.
        - fixed_forbidden (AbstractSet[RowKey]): non-exemptible rows saturated by fixed loads.

        Return
        --------
        - output (None): populates cell and terminal bucket dictionaries.
        """
        self.base_by_cell, self.base_by_term = self._index_rows(base_forbidden)
        self.fixed_by_cell, self.fixed_by_term = self._index_rows(fixed_forbidden)

    @staticmethod
    def _index_rows(
        rows: AbstractSet[RowKey],
    ) -> tuple[dict[tuple[int, int], list[RowKey]], dict[Hashable, list[RowKey]]]:
        """Group a ``RowKey`` set into ``(q, r)`` cell buckets and terminal-ID buckets."""
        by_cell: dict[tuple[int, int], list[RowKey]] = {}
        by_term: dict[Hashable, list[RowKey]] = {}
        for row in rows:
            if row[0] == "cell":
                qr = (row[1], row[2])
                bucket = by_cell.get(qr)
                if bucket is None:
                    by_cell[qr] = [row]
                else:
                    bucket.append(row)
            else:
                tid = row[1]
                bucket = by_term.get(tid)
                if bucket is None:
                    by_term[tid] = [row]
                else:
                    bucket.append(row)
        return by_cell, by_term

    def local_forbidden_for(
        self,
        graph: ZetaGraph,
        exempt_rows: AbstractSet[RowKey] = frozenset(),
        extra_forbidden: AbstractSet[RowKey] = frozenset(),
    ) -> frozenset[RowKey]:
        """Extract the exact subset of obstacle rows intersecting ``graph``'s claimable envelope.

        Parameters
        ------------
        - graph (ZetaGraph): target flight graph whose ``ClaimableScope`` filters obstacles.
        - exempt_rows (AbstractSet[RowKey]): flight's own base rows subtracted from ``base``.
        - extra_forbidden (AbstractSet[RowKey]): view-specific hotspot obstacles to enforce.

        Return
        --------
        - output (frozenset[RowKey]): local obstacle set matching full-set search behavior.
        """
        scope = graph_claimable_scope(graph)
        min_s = scope.min_step
        max_s = scope.max_step
        out: set[RowKey] = set()

        base_by_cell = self.base_by_cell
        if base_by_cell:
            for qr in scope.claimable_qr:
                rows = base_by_cell.get(qr)
                if rows is not None:
                    for row in rows:
                        if min_s <= row[4] <= max_s:
                            out.add(row)

        base_by_term = self.base_by_term
        if base_by_term:
            for tid in scope.claimable_terms:
                rows = base_by_term.get(tid)
                if rows is not None:
                    for row in rows:
                        if min_s <= row[2] <= max_s:
                            out.add(row)

        if exempt_rows:
            out.difference_update(exempt_rows)

        fixed_by_cell = self.fixed_by_cell
        if fixed_by_cell:
            for qr in scope.claimable_qr:
                rows = fixed_by_cell.get(qr)
                if rows is not None:
                    for row in rows:
                        if min_s <= row[4] <= max_s:
                            out.add(row)

        fixed_by_term = self.fixed_by_term
        if fixed_by_term:
            for tid in scope.claimable_terms:
                rows = fixed_by_term.get(tid)
                if rows is not None:
                    for row in rows:
                        if min_s <= row[2] <= max_s:
                            out.add(row)

        if extra_forbidden:
            for row in extra_forbidden:
                if scope.contains(row):
                    out.add(row)

        return frozenset(row if type(row) is RowKey else RowKey(row) for row in out)


def _pinch_corridor_rows(
    graph: ZetaGraph,
    col: Column,
    row_weights: Mapping[RowKey, float],
    *,
    max_cells: int = 1,
) -> frozenset[RowKey]:
    """Build departure-window-wide blocks on top contested interior cell(s) of ``col``.

    Parameters
    ------------
    - graph (ZetaGraph): flight graph owning endpoints and departure-step bounds.
    - col (Column): primary spatial corridor to force off its current path.
    - row_weights (Mapping[RowKey, float]): per-row contention weights from LP/init load.
    - max_cells (int): maximum distinct interior cells to pinch.

    Return
    --------
    - output (frozenset[RowKey]): interior cell reservations expanded over the flight's
      feasible departure-shift span so delayed straight-line shifts cannot reuse the corridor.
    """
    rt = getattr(graph, "_round_trip", None)
    origin_cells = tuple(cell for _oi, cell, _st in graph.origins)
    dest_cells = tuple(cell for _di, cell in graph.destinations)
    dep_span = max(0, graph.fg.latest_departure_step - graph.fg.base_step)
    dep_offset = max(0, col.departure_step - graph.fg.base_step)
    if rt is not None:
        dep_span = max(dep_span, rt.max_d2 - rt.min_rb)
        if col.return_departure_step is not None:
            dep_offset = max(dep_offset, col.return_departure_step - rt.min_rb)
    by_qr: defaultdict[tuple[int, int], list[RowKey]] = defaultdict(list)
    cell_score: Counter[tuple[int, int]] = Counter()
    for row in col.claims:
        if row[0] != "cell":
            continue
        qr = (row[1], row[2])
        if (
            min(hex_distance(qr, oc) for oc in origin_cells) <= 2
            or min(hex_distance(qr, dc) for dc in dest_cells) <= 2
        ):
            continue
        w = row_weights.get(row, 0.0)
        if w > 0.0:
            by_qr[qr].append(row)
            cell_score[qr] += w

    if cell_score:
        chosen_qrs = [
            qr
            for qr, _ in sorted(cell_score.items(), key=lambda kv: (-kv[1], kv[0]))[:max_cells]
        ]
    else:
        interior = [
            qr
            for path in (col.cell_path, col.return_cell_path)
            if len(path) > 2
            for qr in path[1:-1]
            if min(hex_distance(qr, oc) for oc in origin_cells) > 2
            and min(hex_distance(qr, dc) for dc in dest_cells) > 2
        ]
        if not interior:
            return frozenset()
        mid_qr = interior[len(interior) // 2]
        chosen_qrs = [mid_qr]
        for row in col.claims:
            if row[0] == "cell" and (row[1], row[2]) == mid_qr:
                by_qr[mid_qr].append(row)

    out: set[RowKey] = set()
    for qr in chosen_qrs:
        for row in by_qr[qr]:
            step_lo = max(0, row[4] - dep_offset - 3)
            step_hi = row[4] + dep_span + 3
            for step in range(step_lo, step_hi + 1):
                out.add(RowKey.cell(qr[0], qr[1], row[3], step))
    return frozenset(out)


def _spatial_corridor_key(column: Column) -> tuple[object, ...]:
    """Return the canonical corner signature across one-way or round-trip legs."""
    out_corners = corners_spatial_key(column.cell_path)
    if not column.is_round_trip:
        return out_corners
    return (out_corners, corners_spatial_key(column.return_cell_path))


def _col_identity_key(column: Column) -> tuple[object, ...]:
    """Return the claim-independent canonical route key for fast deduplication."""
    if not column.is_round_trip:
        return (
            column.flight_id,
            column.departure_step,
            column.level,
            column.origin_lane_idx,
            column.dest_lane_idx,
            column.cell_path,
        )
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
    )


def price_obstacle_views(
    graph: ZetaGraph,
    views: Sequence[ObstacleView],
    params: ColGenParams,
    *,
    known_columns: Sequence[Column] = (),
    base_forbidden: AbstractSet[RowKey] = frozenset(),
    fixed_forbidden: AbstractSet[RowKey] = frozenset(),
    obs_index: SweepObstacleIndex | None = None,
    deadline: float | None = None,
) -> ZetaObstacleResult:
    """Search for shortest obstacle-avoiding routes and micro-ladder shifts across ``views``.

    Parameters
    ------------
    - graph (ZetaGraph): persistent flight graph owning corridor geometry and search caches.
    - views (Sequence[ObstacleView]): one or more obstacle views for this flight.
    - params (ColGenParams): objective weights, multi-route limits, and obstacle expansion cap.
    - known_columns (Sequence[Column]): caller's existing columns (not mutated in place).
    - base_forbidden (AbstractSet[RowKey]): base obstacles when ``obs_index`` is not supplied.
    - fixed_forbidden (AbstractSet[RowKey]): permanent fixed-load obstacles never exempted.
    - obs_index (SweepObstacleIndex | None): optional pre-indexed sweep obstacle table.
    - deadline (float | None): monotonic ``time.perf_counter()`` cutoff.

    Return
    --------
    - output (ZetaObstacleResult): per-view primary routes and all newly discovered columns.
    """
    started = time.perf_counter()
    if not views:
        return ZetaObstacleResult((), (), True, "complete", 0, 0, 0.0)
    if obs_index is None:
        obs_index = SweepObstacleIndex(base_forbidden, fixed_forbidden)

    model = cost_model(graph.cfg, params)
    settings = SearchSettings(
        model,
        params.epsilon,
        target_cost=params.M,
        max_routes=1,
        max_spatial_overlap=params.zeta_spatial_overlap_max,
        extra_route_expansions=0,
    )
    rt = getattr(graph, "_round_trip", None)
    cur_known = list(known_columns)
    cur_known_routes = [_route(col) for col in cur_known] if rt is None else []
    seen_keys: set[tuple[object, ...]] = {_col_identity_key(col) for col in cur_known}
    new_columns: list[Column] = []
    primaries: list[Column | None] = []
    expanded = 0
    generated = 0
    complete = True
    reason = "complete"

    prev_options = graph.options
    prev_rt_options = rt.options if rt is not None else None
    cap_exp = _OBSTACLE_MAX_EXPANSIONS
    new_max_exp = (
        cap_exp if prev_options.max_expansions is None else min(prev_options.max_expansions, cap_exp)
    )
    obs_opts = replace(
        prev_options,
        early_return=True,
        endpoint_dp_check=False,
        endpoint_dp_table_handoff=False,
        max_expansions=new_max_exp,
    )
    dr_max_exp = (
        _DR_SPATIAL_MAX_EXPANSIONS
        if prev_options.max_expansions is None
        else min(prev_options.max_expansions, _DR_SPATIAL_MAX_EXPANSIONS)
    )
    dr_opts = replace(
        prev_options,
        early_return=True,
        target_cutoff=True,
        endpoint_dp_check=False,
        endpoint_dp_table_handoff=False,
        max_expansions=dr_max_exp,
    )
    try:
        for view in views:
            if deadline is not None and time.perf_counter() >= deadline:
                complete = False
                reason = "deadline"
                primaries.append(None)
                continue
            local_forb = obs_index.local_forbidden_for(
                graph,
                view.exempt_rows,
                view.extra_forbidden,
            )
            if view.pi_f is not None:
                graph.options = dr_opts
                if rt is not None:
                    rt.options = dr_opts
                pi_val = float(view.pi_f)
                cur_gain_stop = float(getattr(params, "zeta_pricing_gain_stop", 0.0) or 0.0)
                view_cache: list[tuple[frozenset[RowKey], int, int, float, float, int, str, bool]] | None = (
                    getattr(graph, "_dr_view_cache", None)
                )
                if view_cache is None:
                    view_cache = []
                    graph._dr_view_cache = view_cache  # type: ignore[attr-defined]

                def _lookup_dr_cache(
                    view_forb: frozenset[RowKey],
                    n_known: int,
                ) -> tuple[str, bool] | None:
                    v_len = len(view_forb)
                    v_hash = hash(view_forb)
                    for c_forb, c_hash, c_len, c_pi, c_gs, c_nk, c_reason, c_comp in view_cache:
                        if c_comp and c_reason == "no_improvement":
                            if c_len <= v_len and pi_val >= c_pi - 1e-9 and c_forb.issubset(view_forb):
                                return c_reason, True
                        elif c_reason == "gain_bound":
                            if (
                                c_len <= v_len
                                and pi_val >= c_pi - 1e-9
                                and cur_gain_stop >= c_gs - 1e-9
                                and c_forb.issubset(view_forb)
                            ):
                                return c_reason, False
                        elif (
                            c_hash == v_hash
                            and c_len == v_len
                            and abs(pi_val - c_pi) <= 1e-9
                            and abs(cur_gain_stop - c_gs) <= 1e-9
                            and n_known == c_nk
                            and c_forb == view_forb
                        ):
                            return c_reason, c_comp
                    return None

                def _record_dr_cache(
                    view_forb: frozenset[RowKey],
                    n_known: int,
                    v_reason: str,
                    v_comp: bool,
                ) -> None:
                    if v_reason == "deadline":
                        return
                    if len(view_cache) >= 16:
                        del view_cache[0]
                    view_cache.append((
                        view_forb,
                        hash(view_forb),
                        len(view_forb),
                        pi_val,
                        cur_gain_stop,
                        n_known,
                        v_reason,
                        v_comp,
                    ))

                def _run_dr_view(
                    view_forb: frozenset[RowKey],
                ) -> tuple[Column | None, list[Column], str, bool]:
                    nonlocal expanded, generated, complete, reason
                    n_known_now = len(cur_known)
                    cached_hit = _lookup_dr_cache(view_forb, n_known_now)
                    if cached_hit is not None:
                        c_reason, c_comp = cached_hit
                        if not c_comp and reason != "deadline":
                            complete = False
                            reason = c_reason
                        return None, [], c_reason, c_comp
                    priced = price_zeta(
                        graph,
                        {},
                        pi_val,
                        params,
                        known_columns=tuple(cur_known),
                        forbidden_rows=view_forb,
                        deadline=deadline,
                    )
                    expanded += priced.expanded
                    generated += priced.generated
                    if priced.reason == "deadline":
                        complete = False
                        reason = "deadline"
                    elif not priced.complete and reason != "deadline":
                        complete = False
                        reason = priced.reason
                    raw_cands = (
                        (() if priced.column is None else (priced.column,))
                        + priced.extra_columns
                        + priced.shifted_columns
                    )
                    improving: list[Column] = []
                    for cand in raw_cands:
                        if not cand.claims.isdisjoint(view_forb):
                            continue
                        rc = model.reduced_cost(
                            benefit=params.M,
                            cost=cand.delay_s,
                            dual_cost=0.0,
                            pi_f=pi_val,
                        )
                        if rc > params.epsilon:
                            improving.append(cand)
                    if not improving:
                        _record_dr_cache(view_forb, n_known_now, priced.reason, priced.complete)
                    best_imp = min(
                        improving,
                        key=lambda c: (c.delay_s, c.departure_step, _spatial_corridor_key(c)),
                        default=None,
                    )
                    return best_imp, improving, priced.reason, priced.complete

                best_imp, improving_cands, v_reason, _ = _run_dr_view(local_forb)
                added_for_view = 0
                for cand in improving_cands:
                    ckey = _col_identity_key(cand)
                    if ckey not in seen_keys:
                        seen_keys.add(ckey)
                        new_columns.append(cand)
                        cur_known.append(cand)
                        if rt is None:
                            cur_known_routes.append(_route(cand))
                        added_for_view += 1
                if (
                    added_for_view == 0
                    and view.fallback_extra_forbidden
                    and v_reason != "deadline"
                    and (deadline is None or time.perf_counter() < deadline)
                ):
                    fb_forb = obs_index.local_forbidden_for(
                        graph,
                        view.fallback_exempt_rows,
                        view.fallback_extra_forbidden,
                    )
                    if fb_forb != local_forb:
                        fb_best, fb_cands, _, _ = _run_dr_view(fb_forb)
                        if best_imp is None or (
                            fb_best is not None and fb_best.delay_s < best_imp.delay_s - 1e-9
                        ):
                            best_imp = fb_best
                        for cand in fb_cands:
                            ckey = _col_identity_key(cand)
                            if ckey not in seen_keys:
                                seen_keys.add(ckey)
                                new_columns.append(cand)
                                cur_known.append(cand)
                                if rt is None:
                                    cur_known_routes.append(_route(cand))
                primaries.append(best_imp)
                continue

            graph.options = obs_opts
            if rt is not None:
                from .zeta_round_trip import price_round_trip_zeta

                rt.options = obs_opts
                res_rt = price_round_trip_zeta(
                    graph,
                    rt,
                    {},
                    0.0,
                    params,
                    known_columns=tuple(cur_known),
                    forbidden_rows=local_forb,
                    deadline=deadline,
                )
                expanded += res_rt.expanded
                generated += res_rt.generated
                if res_rt.reason == "deadline":
                    complete = False
                    reason = "deadline"
                elif not res_rt.complete and reason != "deadline":
                    complete = False
                    reason = res_rt.reason
                res_primary = res_rt.column
                extra_cands = res_rt.extra_columns
            else:
                res = search(
                    graph,
                    {},
                    settings,
                    known_routes=tuple(cur_known_routes),
                    forbidden_rows=local_forb,
                    deadline=deadline,
                )
                expanded += res.expanded
                generated += res.generated
                if res.reason == "deadline":
                    complete = False
                    reason = "deadline"
                elif not res.complete and reason != "deadline":
                    complete = False
                    reason = res.reason
                res_primary = _column(res.route)
                extra_cands = tuple(
                    col for col in (_column(route) for route in res.extra_routes) if col is not None
                )

            primary_col = res_primary
            if primary_col is None and cur_known:
                feasible_known: list[Column] = []
                for col in cur_known:
                    c_full = col if col.claims else graph.canonical_column(col, model)
                    if c_full is not None and c_full.claims.isdisjoint(local_forb):
                        feasible_known.append(c_full)
                primary_col = min(
                    feasible_known,
                    key=lambda c: (c.delay_s, c.departure_step, _spatial_corridor_key(c)),
                    default=None,
                )
            primaries.append(primary_col)
            anchors: list[Column] = []
            candidates = (() if res_primary is None else (res_primary,)) + extra_cands
            for cand in candidates:
                ckey = _col_identity_key(cand)
                if ckey not in seen_keys:
                    seen_keys.add(ckey)
                    new_columns.append(cand)
                    cur_known.append(cand)
                    if rt is None:
                        cur_known_routes.append(_route(cand))
                    anchors.append(cand)

            if params.zeta_detour_ladder_steps > 0 and anchors:
                for anchor in anchors:
                    if deadline is not None and time.perf_counter() >= deadline:
                        complete = False
                        reason = "deadline"
                        break
                    shifted = synthesize_shifted_columns(
                        graph,
                        anchor,
                        model,
                        params.zeta_detour_ladder_steps,
                        fixed_forbidden,
                        improving_only=False,
                        deadline=deadline,
                    )
                    for scol in shifted:
                        skey = _col_identity_key(scol)
                        if skey not in seen_keys:
                            seen_keys.add(skey)
                            new_columns.append(scol)
                            cur_known.append(scol)
                            if rt is None:
                                cur_known_routes.append(_route(scol))
    finally:
        graph.options = prev_options
        if rt is not None and prev_rt_options is not None:
            rt.options = prev_rt_options

    return ZetaObstacleResult(
        primary_columns=tuple(primaries),
        columns=tuple(new_columns),
        complete=complete,
        reason=reason,
        expanded=expanded,
        generated=generated,
        wall_s=time.perf_counter() - started,
    )


def _perf_deadline(mono_deadline: float) -> float:
    """Convert a ``time.monotonic()`` deadline into an aligned ``time.perf_counter()`` cutoff."""
    return time.perf_counter() + max(0.0, mono_deadline - time.monotonic())


def _run_obstacle_dispatch(
    specs: Mapping[int, Sequence[ObstacleView]],
    base_forbidden: AbstractSet[RowKey],
    fixed_forbidden: AbstractSet[RowKey],
    graphs: Mapping[int, ZetaGraph],
    pool_by_flight: Mapping[int, Sequence[Column]],
    params: ColGenParams,
    workers: ZetaPricingPool | None,
    mono_deadline: float,
    *,
    gain_stop: float | None = None,
) -> tuple[tuple[tuple[int, ZetaObstacleResult], ...], str | None]:
    """Execute one obstacle-avoiding sweep in parallel via ``workers`` or serially.

    Parameters
    ------------
    - specs (Mapping[int, Sequence[ObstacleView]]): flight IDs mapped to obstacle views.
    - base_forbidden (AbstractSet[RowKey]): sweep-wide base obstacle row set.
    - fixed_forbidden (AbstractSet[RowKey]): permanent fixed-load saturated rows.
    - graphs (Mapping[int, ZetaGraph]): authoritative flight graphs by flight ID.
    - pool_by_flight (Mapping[int, Sequence[Column]]): current known columns per flight.
    - params (ColGenParams): objective and search controls.
    - workers (ZetaPricingPool | None): persistent worker pool, or ``None`` for serial.
    - mono_deadline (float): absolute ``time.monotonic()`` solve pricing deadline.
    - gain_stop (float | None): optional override for ``zeta_pricing_gain_stop``.

    Return
    --------
    - output (tuple[tuple[tuple[int, ZetaObstacleResult], ...], str | None]): sorted flight
      results and optional failure code (``"deadline"`` or worker failure code).
    """
    if not specs:
        return (), None
    if workers is not None:
        sweep = workers.run_obstacle_sweep(
            specs,
            base_forbidden,
            fixed_forbidden,
            pool_by_flight,
            _perf_deadline(mono_deadline),
            gain_stop=gain_stop,
        )
        return sweep.results, sweep.failure

    obs_index = SweepObstacleIndex(base_forbidden, fixed_forbidden)
    step_params = (
        params if gain_stop is None else replace(params, zeta_pricing_gain_stop=gain_stop)
    )
    serial_results: list[tuple[int, ZetaObstacleResult]] = []
    failure: str | None = None
    for fid in sorted(specs):
        if time.monotonic() >= mono_deadline:
            failure = "deadline"
            break
        res = price_obstacle_views(
            graphs[fid],
            specs[fid],
            step_params,
            known_columns=pool_by_flight.get(fid, ()),
            base_forbidden=base_forbidden,
            fixed_forbidden=fixed_forbidden,
            obs_index=obs_index,
            deadline=_perf_deadline(mono_deadline),
        )
        serial_results.append((fid, res))
        if res.reason == "deadline":
            failure = "deadline"
            break
    return tuple(serial_results), failure


def _ingest_obstacle_results(
    results: Sequence[tuple[int, ZetaObstacleResult]],
    graphs: Mapping[int, ZetaGraph],
    master: RestrictedMaster,
    pool_by_flight: dict[int, list[Column]],
    seen: set[Column],
    forbidden: AbstractSet[RowKey],
    params: ColGenParams,
    *,
    is_real_pool: bool,
) -> tuple[int, int]:
    """Validate and insert unseen obstacle-search columns into ``master`` and ``pool_by_flight``.

    Parameters
    ------------
    - results (Sequence[tuple[int, ZetaObstacleResult]]): per-flight obstacle discovery batches.
    - graphs (Mapping[int, ZetaGraph]): flight graphs used when canonicalizing worker results.
    - master (RestrictedMaster): restricted master receiving newly discovered routes.
    - pool_by_flight (dict[int, list[Column]]): per-flight column pools updated in place.
    - seen (set[Column]): deduplication set synchronized with ``master`` columns.
    - forbidden (AbstractSet[RowKey]): fixed saturated rows every candidate must avoid.
    - params (ColGenParams): cost-model weights for candidate canonicalization.
    - is_real_pool (bool): True when pooled results are already canonical on matching graphs.

    Return
    --------
    - output (tuple[int, int]): count of newly added columns and total search expansions.
    """
    added = 0
    expanded = 0
    model = None
    batch_cols: list[Column] = []
    for fid, obs_res in results:
        expanded += obs_res.expanded
        graph = graphs[fid]
        need_canon = not (is_real_pool and graph.endpoint_validator is None)
        for raw_col in obs_res.columns:
            col: Column | None = raw_col
            if need_canon:
                if model is None:
                    model = cost_model(graph.cfg, params)
                col = graph.canonical_column(raw_col, model)
            if col is None or col.flight_id != fid or not col.claims.isdisjoint(forbidden):
                raise RuntimeError("obstacle pricing returned an invalid candidate")
            if col in seen:
                continue
            seen.add(col)
            batch_cols.append(col)
            pool_by_flight[fid].append(col)
            added += 1
    if batch_cols:
        master.add_columns(batch_cols)
    return added, expanded


def _greedy_repair_selection(
    tracker_cols: Mapping[int, Column],
    row_index: RowIndex,
    fixed_loads: Mapping[RowKey, int],
    master: RestrictedMaster,
) -> dict[int, Column]:
    """Commit the lowest-cost conflict-free subset of ``tracker_cols`` and complete via master."""
    clean = FlightRowTracker(row_index, fixed_loads=fixed_loads)
    for fid, col in sorted(tracker_cols.items(), key=lambda item: (item[1].delay_s, item[0])):
        if clean.can_accept(col):
            clean.set_flight(fid, col)
    return master.complete_selection(clean.columns())


def _jacobi_subset_fids(
    conflicted: AbstractSet[int],
    tracker: FlightRowTracker,
    rng: np.random.Generator,
) -> list[int]:
    """Choose a conflict-damped ~60% subset of conflicted flights favoring non-adjacent pairs.

    Parameters
    ------------
    - conflicted (AbstractSet[int]): flight IDs participating in overloaded rows.
    - tracker (FlightRowTracker): current initial-schedule conflict adjacency tracker.
    - rng (np.random.Generator): deterministic random generator seeding tie-break order.

    Return
    --------
    - output (list[int]): sorted flight IDs selected for parallel replanning in this round.
    """
    conf_list = sorted(conflicted)
    if len(conf_list) <= 1:
        return conf_list
    target_n = max(1, math.ceil(0.6 * len(conf_list)))
    perm_idx = rng.permutation(len(conf_list))
    shuffled = [conf_list[int(i)] for i in perm_idx]
    neighbors: dict[int, set[int]] = {fid: set() for fid in conf_list}
    for a, b in tracker.conflict_pairs():
        if a in neighbors and b in neighbors:
            neighbors[a].add(b)
            neighbors[b].add(a)
    chosen: list[int] = []
    blocked_neighbors: set[int] = set()
    leftovers: list[int] = []
    for fid in shuffled:
        if fid not in blocked_neighbors:
            chosen.append(fid)
            blocked_neighbors.update(neighbors[fid])
            if len(chosen) >= target_n:
                break
        else:
            leftovers.append(fid)
    if len(chosen) < target_n:
        for fid in leftovers:
            chosen.append(fid)
            if len(chosen) >= target_n:
                break
    chosen.sort()
    return chosen


def run_parallel_init_rounds(
    *,
    graphs: Mapping[int, ZetaGraph],
    master: RestrictedMaster,
    row_index: RowIndex,
    fixed_loads: Mapping[RowKey, int],
    forbidden: frozenset[RowKey],
    pool_by_flight: dict[int, list[Column]],
    seen: set[Column],
    params: ColGenParams,
    cfg: SimConfig,
    workers: ZetaPricingPool | None,
    pricing_deadline: float,
    is_real_pool: bool,
) -> tuple[dict[int, Column], dict[str, Any]]:
    """Replan conflicting seed routes in parallel using ``FlightRowTracker``.

    Parameters
    ------------
    - graphs (Mapping[int, ZetaGraph]): flight graphs by flight ID.
    - master (RestrictedMaster): restricted master receiving all discovered route columns.
    - row_index (RowIndex): capacity authority for cell and terminal rows.
    - fixed_loads (Mapping[RowKey, int]): fixed occupancy outside this cohort.
    - forbidden (frozenset[RowKey]): rows permanently saturated by ``fixed_loads``.
    - pool_by_flight (dict[int, list[Column]]): per-flight master column pools updated in place.
    - seen (set[Column]): master column deduplication set updated in place.
    - params (ColGenParams): pricing and detour settings.
    - cfg (SimConfig): simulator configuration supplying deterministic seed.
    - workers (ZetaPricingPool | None): persistent pricing pool, or ``None`` for serial.
    - pricing_deadline (float): absolute ``time.monotonic()`` cutoff.
    - is_real_pool (bool): True when pool workers share identical ``ZetaGraph`` definitions.

    Return
    --------
    - output (tuple[dict[int, Column], dict[str, Any]]): best claim-feasible initial selection
      and structured initialization diagnostics.
    """
    started = time.monotonic()
    tracker = FlightRowTracker(row_index, fixed_loads=fixed_loads)
    for fid in sorted(graphs):
        cols = pool_by_flight.get(fid)
        if not cols:
            continue
        cheapest = min(cols, key=lambda c: (c.delay_s, c.departure_step, _spatial_corridor_key(c)))
        tracker.set_flight(fid, cheapest)

    initial_conflicted = tracker.conflicted_flights()
    initial_overloaded = tracker.overloaded_rows()
    initial_conflicts = len(initial_overloaded)
    initial_claims_by_fid = {fid: tracker._flight_claims[fid] for fid in initial_conflicted}
    initial_spatial = {
        fid: _spatial_corridor_key(col)
        for fid, col in tracker.columns().items()
    }

    init_kept = FlightRowTracker(row_index, fixed_loads=fixed_loads)
    base_order = sorted(
        tracker.columns(),
        key=lambda fid: (graphs[fid].fg.base_step, tracker._flight_column[fid].delay_s, fid),
    )
    for fid in base_order:
        for cand in sorted(pool_by_flight[fid], key=lambda c: (c.delay_s, c.departure_step)):
            if init_kept.can_accept(cand):
                init_kept.set_flight(fid, cand)
                break
    best_feasible = master.complete_selection(init_kept.columns())
    best_obj = master.objective_of(best_feasible)

    rounds_run = 0
    new_columns_total = 0
    total_expanded = 0
    flip_flights = 0
    init_failure: str | None = None
    init_rng = np.random.default_rng(cfg.seed)
    round_records: list[dict[str, Any]] = []
    pre_spatial = {_spatial_corridor_key(col) + (col.flight_id,) for col in seen}

    for r_idx in range(1, _INIT_JACOBI_ROUNDS + 1):
        if time.monotonic() >= pricing_deadline:
            init_failure = "deadline"
            break
        conflicted = tracker.conflicted_flights()
        if not conflicted:
            break

        round_started = time.monotonic()
        replan_fids = _jacobi_subset_fids(conflicted, tracker, init_rng)
        base_forbidden = tracker.saturated_rows()
        specs = {
            fid: (ObstacleView(exempt_rows=tracker.exempt_rows_for(fid)),)
            for fid in replan_fids
        }

        if not specs:
            break

        obs_results, sweep_failure = _run_obstacle_dispatch(
            specs,
            base_forbidden,
            forbidden,
            graphs,
            pool_by_flight,
            params,
            workers,
            pricing_deadline,
        )
        rounds_run += 1
        added, exp = _ingest_obstacle_results(
            obs_results,
            graphs,
            master,
            pool_by_flight,
            seen,
            forbidden,
            params,
            is_real_pool=is_real_pool,
        )
        new_columns_total += added
        total_expanded += exp

        for fid, obs_res in obs_results:
            pcol = obs_res.primary_columns[0] if obs_res.primary_columns else None
            if pcol is None or pcol not in seen:
                continue
            tracker.set_flight(fid, pcol)

        cand_sel = _greedy_repair_selection(tracker.columns(), row_index, fixed_loads, master)
        cand_obj = master.objective_of(cand_sel)
        if cand_obj > best_obj + 1e-9:
            best_feasible = cand_sel
            best_obj = cand_obj

        round_records.append({
            "round": r_idx,
            "replan_flights": len(replan_fids),
            "new_columns": added,
            "expanded": exp,
            "overloaded_rows_after": len(tracker.overloaded_rows()),
            "conflicted_flights_after": len(tracker.conflicted_flights()),
            "wall_s": time.monotonic() - round_started,
            "failure": sweep_failure,
        })
        if sweep_failure is not None:
            init_failure = sweep_failure
            break

    if (
        init_failure is None
        and initial_conflicted
        and time.monotonic() < pricing_deadline
    ):
        current_cols = tracker.columns()
        flip_fids = [
            fid
            for fid in sorted(initial_conflicted)
            if fid in current_cols
            and _spatial_corridor_key(current_cols[fid]) == initial_spatial.get(fid)
        ]
        if flip_fids:
            flip_set = set(flip_fids)
            flip_flights = len(flip_fids)
            flip_started = time.monotonic()
            flip_tracker = FlightRowTracker(row_index, fixed_loads=fixed_loads)
            partner_src = best_feasible if len(best_feasible) >= len(current_cols) else current_cols
            for fid, col in partner_src.items():
                if fid not in flip_set and flip_tracker.can_accept(col):
                    flip_tracker.set_flight(fid, col)
            flip_base = flip_tracker.saturated_rows()
            init_row_weights = {
                row: float(max(1, tracker.row_load(row))) for row in initial_overloaded
            }
            flip_specs: dict[int, tuple[ObstacleView, ...]] = {}
            for fid in flip_fids:
                my_overloaded = initial_overloaded & initial_claims_by_fid.get(fid, frozenset())
                graph = graphs[fid]
                origin_cells = tuple(cell for _oi, cell, _st in graph.origins)
                dest_cells = tuple(cell for _di, cell in graph.destinations)
                extra_rows: set[RowKey] = set(my_overloaded)
                for row in my_overloaded:
                    if row[0] == "cell":
                        qr = (row[1], row[2])
                        if (
                            min(hex_distance(qr, oc) for oc in origin_cells) > 2
                            and min(hex_distance(qr, dc) for dc in dest_cells) > 2
                        ):
                            step0 = max(0, row[4] - 4)
                            for s in range(step0, row[4] + 5):
                                extra_rows.add(RowKey.cell(row[1], row[2], row[3], s))
                extra_rows.update(
                    _pinch_corridor_rows(
                        graph,
                        current_cols[fid],
                        init_row_weights,
                        max_cells=2,
                    )
                )
                flip_specs[fid] = (ObstacleView(extra_forbidden=frozenset(extra_rows)),)
            flip_results, sweep_failure = _run_obstacle_dispatch(
                flip_specs,
                flip_base,
                forbidden,
                graphs,
                pool_by_flight,
                params,
                workers,
                pricing_deadline,
            )
            added, exp = _ingest_obstacle_results(
                flip_results,
                graphs,
                master,
                pool_by_flight,
                seen,
                forbidden,
                params,
                is_real_pool=is_real_pool,
            )
            new_columns_total += added
            total_expanded += exp
            for fid, obs_res in flip_results:
                pcol = obs_res.primary_columns[0] if obs_res.primary_columns else None
                if pcol is not None and pcol in seen and flip_tracker.can_accept(pcol):
                    flip_tracker.set_flight(fid, pcol)
            cand_sel = master.complete_selection(flip_tracker.columns())
            cand_obj = master.objective_of(cand_sel)
            if cand_obj > best_obj + 1e-9:
                best_feasible = cand_sel
                best_obj = cand_obj
            round_records.append({
                "round": "flip",
                "replan_flights": len(flip_fids),
                "new_columns": added,
                "expanded": exp,
                "wall_s": time.monotonic() - flip_started,
                "failure": sweep_failure,
            })
            if sweep_failure is not None:
                init_failure = sweep_failure

    post_spatial = {_spatial_corridor_key(col) + (col.flight_id,) for col in seen}
    init_stats = {
        "init_rounds_run": rounds_run,
        "init_wall_s": time.monotonic() - started,
        "init_new_columns": new_columns_total,
        "init_new_spatial_routes": len(post_spatial - pre_spatial),
        "init_expanded": total_expanded,
        "init_initial_conflicts": initial_conflicts,
        "init_initial_conflicted_flights": len(initial_conflicted),
        "init_final_conflicts": len(tracker.overloaded_rows()),
        "init_final_conflicted_flights": len(tracker.conflicted_flights()),
        "init_incumbent_cost": len(master.flight_ids) * params.M - best_obj,
        "init_flip_flights": flip_flights,
        "init_failure": init_failure,
        "init_history": round_records,
    }
    return best_feasible, init_stats


def _cg_lp_profile(
    master: RestrictedMaster,
    x: np.ndarray,
    graphs: Mapping[int, ZetaGraph],
    row_index: RowIndex,
    fixed_loads: Mapping[RowKey, int],
    pool_by_flight: Mapping[int, Sequence[Column]],
    params: ColGenParams,
) -> tuple[
    FlightRowTracker,
    FlightRowTracker,
    dict[int, float],
    dict[int, float],
    dict[int, float],
    dict[int, float],
    Counter[RowKey],
    dict[RowKey, set[int]],
    dict[int, list[tuple[float, Column]]],
]:
    """Build a feasible schedule and identify conflicts in the LP's preferred routes.

    Parameters
    ------------
    - master (RestrictedMaster): master whose columns are indexed by the LP solution.
    - x (np.ndarray): column weights from the last LP solve.
    - graphs (Mapping[int, ZetaGraph]): flights eligible for obstacle searches.
    - row_index (RowIndex): capacity authority for cell and terminal rows.
    - fixed_loads (Mapping[RowKey, int]): occupancy from previously committed flights.
    - pool_by_flight (Mapping[int, Sequence[Column]]): available routes, including new proposals.
    - params (ColGenParams): supplies the cost of denying a flight.

    Return
    --------
    - output (tuple): feasible and tentative reservation trackers, maximum LP weights, excess
      costs, regrets, contention scores, fractional row loads, flights using each row with
      weight at least 0.05, and each flight's LP-supported routes in preference order.
    """
    n_x = int(x.shape[0])
    supp_by_flight: dict[int, list[tuple[float, Column]]] = {}
    p_max: dict[int, float] = {}
    top_col: dict[int, Column] = {}
    exp_cost: dict[int, float] = {}
    regret: dict[int, float] = {}
    row_frac_load: Counter[RowKey] = Counter(fixed_loads)
    row_lp_flights: defaultdict[RowKey, set[int]] = defaultdict(set)

    for fid in graphs:
        supp: list[tuple[float, Column]] = []
        for c_idx in master._columns_by_flight.get(fid, ()):
            if c_idx >= n_x:
                continue
            val = float(x[c_idx])
            if val > 1e-6:
                supp.append((val, master._columns[c_idx]))
        if supp:
            supp.sort(
                key=lambda item: (
                    -item[0],
                    item[1].delay_s,
                    item[1].departure_step,
                    item[1].cell_path,
                    item[1].return_cell_path,
                )
            )
            supp_by_flight[fid] = supp
            p_max[fid] = supp[0][0]
            top_c = supp[0][1]
            top_col[fid] = top_c
            exp_cost[fid] = math.fsum(val * col.delay_s for val, col in supp)
            top_skey = _spatial_corridor_key(top_c)
            supp_regret = (
                supp[1][1].delay_s - top_c.delay_s
                if len(supp) >= 2
                else params.M - top_c.delay_s
            )
            alt_delays = [
                col.delay_s
                for col in pool_by_flight.get(fid, ())
                if _spatial_corridor_key(col) != top_skey
            ]
            spatial_regret = (min(alt_delays) if alt_delays else params.M) - top_c.delay_s
            regret[fid] = max(0.0, supp_regret, spatial_regret)
            for val, col in supp:
                for row in col.claims:
                    row_frac_load[row] += val
                    if val >= 0.05:
                        row_lp_flights[row].add(fid)
        else:
            supp_by_flight[fid] = []
            p_max[fid] = 0.0
            exp_cost[fid] = params.M
            regret[fid] = params.M
            cols = pool_by_flight.get(fid, ())
            if cols:
                top_col[fid] = min(cols, key=lambda c: (c.delay_s, c.departure_step))

    cap_cache: dict[RowKey, int] = {}

    def _cap(r: RowKey) -> int:
        c = cap_cache.get(r)
        if c is None:
            c = row_index.cap(r)
            cap_cache[r] = c
        return c

    lp_contention: dict[int, float] = {}
    for fid in graphs:
        col = top_col.get(fid)
        if col is None:
            lp_contention[fid] = 0.0
            continue
        score = 0.0
        for row in col.claims:
            rho = row_frac_load.get(row, 0.0) / _cap(row)
            if rho > 0.5:
                diff = rho - 0.5
                score += diff * diff
        lp_contention[fid] = score

    tentative_tracker = FlightRowTracker(row_index, fixed_loads=fixed_loads)
    for fid, col in top_col.items():
        tentative_tracker.set_flight(fid, col)

    base_tracker = FlightRowTracker(row_index, fixed_loads=fixed_loads)
    commit_order = sorted(
        graphs,
        key=lambda fid: (p_max[fid] < 0.95, -lp_contention[fid], -regret[fid], fid),
    )
    excess_cost: dict[int, float] = {}
    for fid in commit_order:
        seen_cands: set[Column] = set()
        candidates: list[Column] = []
        for _val, col in supp_by_flight[fid]:
            if col not in seen_cands:
                seen_cands.add(col)
                candidates.append(col)
        for col in sorted(pool_by_flight.get(fid, ()), key=lambda c: (c.delay_s, c.departure_step)):
            if col not in seen_cands:
                seen_cands.add(col)
                candidates.append(col)
        chosen: Column | None = None
        for cand in candidates:
            if base_tracker.can_accept(cand):
                chosen = cand
                break
        if chosen is not None:
            base_tracker.set_flight(fid, chosen)
            excess_cost[fid] = max(0.0, chosen.delay_s - exp_cost[fid])
        else:
            excess_cost[fid] = max(0.0, params.M - exp_cost[fid])

    return (
        base_tracker,
        tentative_tracker,
        p_max,
        excess_cost,
        regret,
        lp_contention,
        row_frac_load,
        row_lp_flights,
        supp_by_flight,
    )


class ObstaclePlan(NamedTuple):
    """Best responses against one frozen schedule.

    Attributes
    ------------
    - specs (dict): obstacle views for each selected flight.
    - base_forbidden (frozenset[RowKey]): saturated rows shared by the views.
    - base_cols (dict[int, Column]): feasible reservations used to build the views.
    """

    specs: dict[int, tuple[ObstacleView, ...]]
    base_forbidden: frozenset[RowKey]
    base_cols: dict[int, Column]


def build_cg_obstacle_specs(
    master: RestrictedMaster,
    x: np.ndarray,
    graphs: Mapping[int, ZetaGraph],
    row_index: RowIndex,
    fixed_loads: Mapping[RowKey, int],
    pool_by_flight: Mapping[int, Sequence[Column]],
    params: ColGenParams,
) -> ObstaclePlan:
    """Construct per-flight obstacle views from the current LP relaxation.

    Parameters
    ------------
    - master (RestrictedMaster): master holding the columns indexed by ``x``.
    - x (np.ndarray): current round LP primal solution vector.
    - graphs (Mapping[int, ZetaGraph]): flight graphs by flight ID.
    - row_index (RowIndex): capacity authority for cell and terminal rows.
    - fixed_loads (Mapping[RowKey, int]): fixed row occupancy counts.
    - pool_by_flight (Mapping[int, Sequence[Column]]): known master columns per flight.
    - params (ColGenParams): best-response (``br``) or hotspot (``hs``) mode and cost settings.

    Return
    --------
    - output (ObstaclePlan): views, shared obstacles and a feasible base selection.
    """
    (
        base_tracker,
        tentative_tracker,
        p_max,
        excess_cost,
        regret,
        lp_contention,
        row_frac_load,
        row_lp_flights,
        supp_by_flight,
    ) = _cg_lp_profile(master, x, graphs, row_index, fixed_loads, pool_by_flight, params)

    base_forbidden = base_tracker.saturated_rows()
    budget = _CG_OBSTACLE_BUDGET
    base_cols = base_tracker.columns()
    tent_conflicted = tentative_tracker.conflicted_flights()

    is_conflicted = {
        fid
        for fid in graphs
        if fid not in base_cols
        or excess_cost[fid] > 1e-6
        or fid in tent_conflicted
        or p_max[fid] < 0.95
    }

    def _conflict_priority_key(fid: int) -> tuple[object, ...]:
        capped_regret = min(regret[fid], 180.0)
        in_round_conflict = fid in tent_conflicted or excess_cost[fid] > 1e-6
        uncertainty_regret = (1.0 - p_max[fid]) * capped_regret + (
            0.25 * capped_regret if in_round_conflict else 0.0
        )
        return (
            fid not in base_cols,
            round(excess_cost[fid], 6),
            fid in tent_conflicted,
            round(uncertainty_regret, 6),
            round(capped_regret, 6),
            round(lp_contention[fid], 6),
            -fid,
        )

    strict = params.zeta_obstacle_mode == "br" and params.zeta_br_conflicts_only
    br_candidates = sorted(
        tent_conflicted if strict else is_conflicted, key=_conflict_priority_key, reverse=True,
    )
    if params.zeta_obstacle_mode == "br":
        br_candidates = br_candidates[:budget]
        if not br_candidates:
            return ObstaclePlan({}, base_forbidden, base_cols)

    tent_overloaded = tentative_tracker.overloaded_rows()
    row_weights: dict[RowKey, float] = {}
    for row, load in row_frac_load.items():
        cap = row_index.cap(row)
        over = max(0, tentative_tracker.row_load(row) - cap) if row in tent_overloaded else 0
        w = float(over) + max(0.0, float(load) / cap - 0.5)
        if w > 0.0:
            row_weights[row] = w

    view_a_by_fid: dict[int, ObstacleView] = {}
    for fid in br_candidates:
        exempt_a = base_tracker.exempt_rows_for(fid)
        top_c = supp_by_flight[fid][0][1] if supp_by_flight[fid] else base_cols.get(fid)
        bcol = base_cols.get(fid)
        if (
            top_c is not None
            and bcol is not None
            and _spatial_corridor_key(bcol) == _spatial_corridor_key(top_c)
        ):
            pinch_a = _pinch_corridor_rows(graphs[fid], top_c, row_weights, max_cells=1)
            if pinch_a:
                view_a_by_fid[fid] = ObstacleView(
                    exempt_rows=frozenset(exempt_a - pinch_a),
                    extra_forbidden=pinch_a,
                )
                continue
        view_a_by_fid[fid] = ObstacleView(exempt_rows=exempt_a)

    if params.zeta_obstacle_mode == "br":
        specs = {fid: (view_a_by_fid[fid],) for fid in br_candidates}
        return ObstaclePlan(specs, base_forbidden, base_cols)
    if params.zeta_obstacle_mode != "hs":
        raise ValueError(f"unsupported zeta_obstacle_mode {params.zeta_obstacle_mode!r}")

    # Space-time conflict-hotspot mode (MAPF-LNS2 style): cluster contested rows into
    # coarse space-time zones, restrict strictly to conflicted flights, and vary the
    # obstacle landscape in View B by swapping top conflicting partners + departure-wide pinch cores.
    contested_rows: set[RowKey] = set(tent_overloaded)
    for row, load in row_frac_load.items():
        if load >= 0.5 * row_index.cap(row) and len(row_lp_flights.get(row, ())) >= 2:
            contested_rows.add(row)

    zone_rows: defaultdict[tuple[object, ...], list[RowKey]] = defaultdict(list)
    for row in contested_rows:
        if row[0] == "cell":
            z_key: tuple[object, ...] = ("cell", row[3], row[1] // 4, row[2] // 4, row[4] // 6)
        else:
            z_key = ("term", row[1], row[2] // 6)
        zone_rows[z_key].append(row)

    hotspots: list[tuple[float, tuple[object, ...], set[int], list[RowKey], Counter[tuple[int, int]]]] = []
    for z_key, rows in zone_rows.items():
        score = 0.0
        z_flights: set[int] = set()
        cell_weights: Counter[tuple[int, int]] = Counter()
        for row in rows:
            cap = row_index.cap(row)
            overload = max(0, tentative_tracker.row_load(row) - cap) if row in tent_overloaded else 0
            r_weight = float(overload) + float(row_frac_load.get(row, 0.0)) / cap
            score += r_weight
            holders = tentative_tracker._row_flights.get(row)
            if holders:
                z_flights.update(holders)
            z_flights.update(row_lp_flights.get(row, ()))
            if row[0] == "cell":
                cell_weights[(row[1], row[2])] += r_weight
        hotspots.append((score, z_key, z_flights, rows, cell_weights))

    hotspots.sort(key=lambda item: (-item[0], str(item[1])))

    exempt_b_by_fid: dict[int, set[RowKey]] = {}
    extra_b_by_fid: dict[int, set[RowKey]] = {}
    hotspot_hits: Counter[int] = Counter()
    hotspot_order: list[int] = []
    hotspot_seen: set[int] = set()

    for _score, _z_key, z_flights, rows, cell_weights in hotspots:
        ranked_fids = sorted(
            (fid for fid in z_flights if fid in is_conflicted),
            key=_conflict_priority_key,
            reverse=True,
        )
        for fid in ranked_fids:
            if fid not in hotspot_seen:
                hotspot_seen.add(fid)
                hotspot_order.append(fid)

        ranked_cells = [qr for qr, _w in cell_weights.most_common()]
        cell_contested: defaultdict[tuple[int, int], list[RowKey]] = defaultdict(list)
        for row in rows:
            if row[0] == "cell":
                cell_contested[(row[1], row[2])].append(row)

        partner_cands = [p for p in z_flights if p in base_cols]
        partner_cands.sort(
            key=lambda p: (
                len(supp_by_flight[p]) >= 2 and supp_by_flight[p][1][1] != base_cols[p],
                round(lp_contention[p], 6),
                round(1.0 - p_max[p], 6),
                -p,
            ),
            reverse=True,
        )

        for fid in ranked_fids:
            if hotspot_hits[fid] >= 2:
                continue
            graph = graphs[fid]
            origin_cells = tuple(cell for _oi, cell, _st in graph.origins)
            dest_cells = tuple(cell for _di, cell in graph.destinations)
            interior_qrs = [
                qr
                for qr in ranked_cells
                if min(hex_distance(qr, oc) for oc in origin_cells) > 2
                and min(hex_distance(qr, dc) for dc in dest_cells) > 2
            ][:2]

            partner = next((p for p in partner_cands if p != fid), None)
            has_partner_swap = (
                partner is not None
                and len(supp_by_flight[partner]) >= 2
                and supp_by_flight[partner][1][1] != base_cols[partner]
            )
            if not interior_qrs and not has_partner_swap:
                continue

            hotspot_hits[fid] += 1
            exempt_b = exempt_b_by_fid.get(fid)
            if exempt_b is None:
                exempt_b = set(base_tracker.exempt_rows_for(fid))
                exempt_b_by_fid[fid] = exempt_b
                extra_b = set()
                extra_b_by_fid[fid] = extra_b
            else:
                extra_b = extra_b_by_fid[fid]

            if has_partner_swap and partner is not None:
                exempt_b.update(base_tracker.exempt_rows_for(partner))
                extra_b.update(supp_by_flight[partner][1][1].claims)

            rt = getattr(graph, "_round_trip", None)
            dep_span = max(0, graph.fg.latest_departure_step - graph.fg.base_step)
            if rt is not None:
                dep_span = max(dep_span, rt.max_d2 - rt.min_rb)
            for q, r in interior_qrs:
                for crow in cell_contested[(q, r)]:
                    step_lo = max(0, crow[4] - 3)
                    step_hi = crow[4] + dep_span + 3
                    for step in range(step_lo, step_hi + 1):
                        extra_b.add(RowKey.cell(q, r, crow[3], step))

    view_b_by_fid: dict[int, ObstacleView] = {}
    for fid in hotspot_order:
        if fid in extra_b_by_fid:
            extra_set = extra_b_by_fid[fid]
            exempt_set = exempt_b_by_fid[fid] - extra_set
            cand_b = ObstacleView(exempt_rows=frozenset(exempt_set), extra_forbidden=frozenset(extra_set))
            if cand_b != view_a_by_fid[fid]:
                view_b_by_fid[fid] = cand_b

    view_a_order = hotspot_order + [fid for fid in br_candidates if fid not in hotspot_seen]
    view_b_order = [fid for fid in hotspot_order if fid in view_b_by_fid]
    view_a_cap = max((budget * 2) // 3, budget - len(view_b_order))

    views_by_fid: defaultdict[int, list[ObstacleView]] = defaultdict(list)
    has_view_a: set[int] = set()
    remaining = budget

    for fid in view_a_order:
        if remaining <= 0 or len(has_view_a) >= view_a_cap:
            break
        views_by_fid[fid].append(view_a_by_fid[fid])
        has_view_a.add(fid)
        remaining -= 1

    for fid in view_b_order:
        if remaining <= 0:
            break
        views_by_fid[fid].append(view_b_by_fid[fid])
        remaining -= 1

    if remaining > 0:
        for fid in view_a_order:
            if remaining <= 0:
                break
            if fid not in has_view_a:
                views_by_fid[fid].append(view_a_by_fid[fid])
                has_view_a.add(fid)
                remaining -= 1

    return ObstaclePlan(
        {fid: tuple(vlist) for fid, vlist in views_by_fid.items()}, base_forbidden, base_cols,
    )


@dataclass(frozen=True, slots=True)
class DrSpatialFilterPlan:
    """Dissatisfied-flight obstacle views and counts for one dual-free Day-Raghavan round.

    Attributes
    ------------
    - specs (dict[int, tuple[ObstacleView, ...]]): per-flight cutoff obstacle views.
    - base_forbidden (frozenset[RowKey]): saturated rows of the baseline allocation ``x_hat``.
    - base_cols (dict[int, Column]): baseline served columns from ``dr_result``.
    - n_satisfied (int): flights with ``u_f^DR >= v_f^max - epsilon`` skipped with zero search.
    - n_unassigned (int): unassigned flights searched at ``pi_f = 0.0``.
    - n_delayed_zero_tax (int): delayed winners with ``p_f^DR <= epsilon`` searched against
      ``x_hat_{-f}``.
    - n_taxed_only (int): undelayed taxed winners given a blocking-row escape view.
    - n_delayed_and_taxed (int): delayed taxed winners given escape and/or faster-route views.
    - n_taxed_uncontested_skipped (int): taxed winners with no directly contested baseline row
      whose escape view was omitted.
    """

    specs: dict[int, tuple[ObstacleView, ...]]
    base_forbidden: frozenset[RowKey]
    base_cols: dict[int, Column]
    n_satisfied: int
    n_unassigned: int
    n_delayed_zero_tax: int
    n_taxed_only: int
    n_delayed_and_taxed: int
    n_taxed_uncontested_skipped: int


def build_dr_spatial_filter_specs(
    master: RestrictedMaster,
    rmp: RmpMatrix,
    dr_result: DayRaghavanResult,
    graphs: Mapping[int, ZetaGraph],
    row_index: RowIndex,
    fixed_loads: Mapping[RowKey, int],
    pool_by_flight: Mapping[int, Sequence[Column]],
    params: ColGenParams,
) -> DrSpatialFilterPlan:
    """Build zero-dual cutoff obstacle views for flights dissatisfied under Day-Raghavan.

    Parameters
    ------------
    - master (RestrictedMaster): master holding columns referenced by ``rmp`` and ``dr_result``.
    - rmp (RmpMatrix): extracted master matrix matching the columns used for ``dr_result``.
    - dr_result (DayRaghavanResult): baseline integer selection, prices, surpluses, and cuts.
    - graphs (Mapping[int, ZetaGraph]): flight graphs eligible for spatial filtering.
    - row_index (RowIndex): capacity authority for cell and terminal rows.
    - fixed_loads (Mapping[RowKey, int]): fixed row occupancies outside this cohort.
    - pool_by_flight (Mapping[int, Sequence[Column]]): known pool columns per flight.
    - params (ColGenParams): benefit ``M`` and numerical tolerance ``epsilon``.

    Return
    --------
    - output (DrSpatialFilterPlan): dissatisfied-flight views, base obstacles, and counts.
    """
    base_tracker = FlightRowTracker(row_index, fixed_loads=fixed_loads)
    for col_idx in dr_result.selected_col_indices:
        col = master._columns[int(col_idx)]
        base_tracker.set_flight(col.flight_id, col)
    base_forbidden = base_tracker.saturated_rows()
    base_cols = base_tracker.columns()

    eps = params.epsilon
    # Ignore sub-millisecond barrier-QP residuals from reference="zero" during classification.
    dr_tol = max(eps, _DR_SPATIAL_PRICE_TOL)
    u_by_fid: dict[int, float] = {}
    taxed_fids: set[int] = set()
    for fid, rec in dr_result.records.items():
        if rec.assigned:
            u_by_fid[fid] = max(0.0, float(rec.recognized_surplus))
            if rec.core_price > dr_tol and fid in base_cols and fid in graphs:
                taxed_fids.add(fid)
        else:
            u_by_fid[fid] = 0.0

    contested_rows_by_fid: defaultdict[int, set[RowKey]] = defaultdict(set)
    if taxed_fids:
        n_cols = int(rmp.objectives.size)
        has_fast_csr = (
            hasattr(master, "_csr_arrays")
            and hasattr(master, "_csr_row_keys")
            and hasattr(master, "_csr_row_caps")
            and hasattr(master, "_column_indices")
        )
        if has_fast_csr:
            csr_offsets, csr_indices, _, _, _ = master._csr_arrays()
            n_all_rows = len(master._csr_row_caps)
            csr_row_keys = master._csr_row_keys
            has_fast_csr = int(csr_offsets.size) - 1 >= n_cols and n_all_rows == len(csr_row_keys)
        if has_fast_csr:
            base_rids_by_fid: dict[int, np.ndarray] = {}
            taxed_rows_mask = np.zeros(n_all_rows, dtype=bool)
            row_taxed_holders: dict[int, list[int]] = {}
            col_indices_map = master._column_indices
            for fid in taxed_fids:
                c_base = col_indices_map.get(base_cols[fid])
                if c_base is None:
                    continue
                rids_f = csr_indices[int(csr_offsets[c_base]) : int(csr_offsets[c_base + 1])]
                base_rids_by_fid[fid] = rids_f
                if rids_f.size:
                    taxed_rows_mask[rids_f] = True
                    for rid in rids_f.tolist():
                        row_taxed_holders.setdefault(rid, []).append(fid)

            contested_rids_by_fid: defaultdict[int, set[int]] = defaultdict(set)
            # Source A: rows claimed by Day-Raghavan blocking coalitions excluding taxed flight f.
            if base_rids_by_fid and n_all_rows > 0:
                cut_stamp = np.zeros(n_all_rows, dtype=np.int32)
                stamp = 0
                for cut in dr_result.cuts:
                    if cut.rhs <= 1e-7 or not cut.coalition_col_indices:
                        continue
                    excl_taxed = [
                        fid for fid in cut.excluded_served_flight_ids if fid in base_rids_by_fid
                    ]
                    if not excl_taxed:
                        continue
                    stamp += 1
                    cols_for_claims = cut.mover_col_indices or cut.coalition_col_indices
                    for c_raw in cols_for_claims:
                        c_int = int(c_raw)
                        sl = csr_indices[int(csr_offsets[c_int]) : int(csr_offsets[c_int + 1])]
                        if sl.size:
                            cut_stamp[sl] = stamp
                    for fid in excl_taxed:
                        rids_f = base_rids_by_fid[fid]
                        if rids_f.size:
                            hits = rids_f[cut_stamp[rids_f] == stamp]
                            if hits.size:
                                contested_rids_by_fid[fid].update(hits.tolist())

                # Source B: rows on r_hat_f contested by active rival columns (v_tilde > 1e-7).
                row_flights = base_tracker._row_flights
                row_all_holders: dict[int, set[int]] = {
                    rid: row_flights[csr_row_keys[rid]]
                    for rid in row_taxed_holders
                }
                u_vec = np.asarray(
                    [u_by_fid.get(int(fid), 0.0) for fid in rmp.flight_ids],
                    dtype=np.float64,
                )
                valid_mask = rmp.col_flight_idx >= 0
                safe_fpos = np.maximum(rmp.col_flight_idx, 0)
                v_tilde = np.where(valid_mask, rmp.objectives - u_vec[safe_fpos], -1.0)
                active_rivals = np.flatnonzero(v_tilde > 1e-7)
                for c_int in active_rivals.tolist():
                    rival_fid = int(rmp.flight_ids[int(rmp.col_flight_idx[c_int])])
                    sl = csr_indices[int(csr_offsets[c_int]) : int(csr_offsets[c_int + 1])]
                    if not sl.size:
                        continue
                    hits = sl[taxed_rows_mask[sl]]
                    if not hits.size:
                        continue
                    for rid in hits.tolist():
                        holders = row_all_holders[rid]
                        if rival_fid in holders:
                            continue
                        for fid in row_taxed_holders[rid]:
                            contested_rids_by_fid[fid].add(rid)

                for fid, rids in contested_rids_by_fid.items():
                    contested_rows_by_fid[fid].update(csr_row_keys[rid] for rid in rids)
        else:
            # Source A: rows claimed by Day-Raghavan blocking coalitions excluding taxed flight f.
            for cut in dr_result.cuts:
                if cut.rhs <= 1e-7 or not cut.coalition_col_indices:
                    continue
                excl_taxed = [fid for fid in cut.excluded_served_flight_ids if fid in taxed_fids]
                if not excl_taxed:
                    continue
                cut_claims: set[RowKey] = set()
                cols_for_claims = cut.mover_col_indices or cut.coalition_col_indices
                for c_idx in cols_for_claims:
                    cut_claims.update(master._columns[int(c_idx)].claims)
                if not cut_claims:
                    continue
                for fid in excl_taxed:
                    contested_rows_by_fid[fid].update(base_cols[fid].claims & cut_claims)

            # Source B: rows on r_hat_f contested by active rival columns (v_tilde > 1e-7).
            row_flights = base_tracker._row_flights
            for c_idx in range(n_cols):
                f_pos = int(rmp.col_flight_idx[c_idx])
                if f_pos < 0:
                    continue
                rival_fid = int(rmp.flight_ids[f_pos])
                v_tilde = float(rmp.objectives[c_idx]) - u_by_fid.get(rival_fid, 0.0)
                if v_tilde <= 1e-7:
                    continue
                for row in master._columns[c_idx].claims:
                    holders = row_flights.get(row)
                    if not holders or rival_fid in holders:
                        continue
                    for fid in holders:
                        if fid in taxed_fids:
                            contested_rows_by_fid[fid].add(row)

    specs: dict[int, tuple[ObstacleView, ...]] = {}
    n_satisfied = 0
    n_unassigned = 0
    n_delayed_zero_tax = 0
    n_taxed_only = 0
    n_delayed_and_taxed = 0
    n_taxed_uncontested_skipped = 0

    for fid in sorted(graphs):
        cols = pool_by_flight.get(fid)
        min_c = min((c.delay_s for c in cols), default=0.0)
        v_max = params.M - min_c
        rec = dr_result.records.get(fid)
        if rec is None or not rec.assigned:
            n_unassigned += 1
            specs[fid] = (ObstacleView(exempt_rows=frozenset(), pi_f=0.0),)
            continue

        u_f = max(0.0, float(rec.recognized_surplus))
        if u_f >= v_max - dr_tol:
            n_satisfied += 1
            continue

        p_f = max(0.0, float(rec.core_price))
        route_cost = float(rec.route_cost)
        v_hat = float(rec.route_value)
        is_taxed = p_f > dr_tol
        is_delayed = route_cost > min_c + dr_tol
        exempt_f = base_tracker.exempt_rows_for(fid)

        if not is_taxed:
            n_delayed_zero_tax += 1
            specs[fid] = (ObstacleView(exempt_rows=exempt_f, pi_f=v_hat),)
            continue

        k_exact = frozenset(contested_rows_by_fid.get(fid, ()))
        views_list: list[ObstacleView] = []
        if k_exact:
            graph = graphs[fid]
            origin_cells = tuple(cell for _oi, cell, _st in graph.origins)
            dest_cells = tuple(cell for _di, cell in graph.destinations)
            k_interior = frozenset(
                row
                for row in k_exact
                if row[0] == "cell"
                and min(hex_distance((row[1], row[2]), oc) for oc in origin_cells) > 2
                and min(hex_distance((row[1], row[2]), dc) for dc in dest_cells) > 2
            )
            has_fb = 0 < len(k_interior) < len(k_exact)
            views_list.append(
                ObstacleView(
                    exempt_rows=frozenset(exempt_f - k_exact),
                    extra_forbidden=k_exact,
                    pi_f=u_f,
                    fallback_extra_forbidden=k_interior if has_fb else frozenset(),
                    fallback_exempt_rows=frozenset(exempt_f - k_interior) if has_fb else frozenset(),
                )
            )
            if is_delayed:
                n_delayed_and_taxed += 1
                views_list.append(ObstacleView(exempt_rows=exempt_f, pi_f=v_hat))
            else:
                n_taxed_only += 1
        else:
            n_taxed_uncontested_skipped += 1
            if is_delayed:
                n_delayed_and_taxed += 1
                views_list.append(ObstacleView(exempt_rows=exempt_f, pi_f=v_hat))

        if views_list:
            specs[fid] = tuple(views_list)

    return DrSpatialFilterPlan(
        specs=specs,
        base_forbidden=base_forbidden,
        base_cols=base_cols,
        n_satisfied=n_satisfied,
        n_unassigned=n_unassigned,
        n_delayed_zero_tax=n_delayed_zero_tax,
        n_taxed_only=n_taxed_only,
        n_delayed_and_taxed=n_delayed_and_taxed,
        n_taxed_uncontested_skipped=n_taxed_uncontested_skipped,
    )


def run_cg_obstacle_round(
    *,
    master: RestrictedMaster,
    x: np.ndarray,
    graphs: Mapping[int, ZetaGraph],
    row_index: RowIndex,
    fixed_loads: Mapping[RowKey, int],
    forbidden: frozenset[RowKey],
    pool_by_flight: dict[int, list[Column]],
    seen: set[Column],
    params: ColGenParams,
    workers: ZetaPricingPool | None,
    pricing_deadline: float,
    is_real_pool: bool,
    plan: ObstaclePlan | None = None,
    prefetched: tuple[tuple[int, ZetaObstacleResult], ...] | None = None,
    prefetched_failure: str | None = None,
    preparation_s: float = 0.0,
) -> tuple[int, dict[int, Column], dict[str, Any]]:
    """Run a parallel obstacle-avoiding search during one column generation round.

    Parameters
    ------------
    - master (RestrictedMaster): restricted master holding ``x`` columns and accepting new ones.
    - x (np.ndarray): current round LP primal solution vector.
    - graphs (Mapping[int, ZetaGraph]): flight graphs by flight ID.
    - row_index (RowIndex): capacity authority for cell and terminal rows.
    - fixed_loads (Mapping[RowKey, int]): fixed row occupancy counts.
    - forbidden (frozenset[RowKey]): permanent fixed-load saturated rows.
    - pool_by_flight (dict[int, list[Column]]): per-flight column pools updated in place.
    - seen (set[Column]): master column deduplication set updated in place.
    - params (ColGenParams): CG obstacle mode, view budget, and detour settings.
    - workers (ZetaPricingPool | None): persistent pool, or ``None`` for serial execution.
    - pricing_deadline (float): absolute ``time.monotonic()`` cutoff.
    - is_real_pool (bool): True when pool workers share identical ``ZetaGraph`` definitions.
    - plan (ObstaclePlan | None): pre-pricing LP snapshot when overlapping searches.
    - prefetched (tuple | None): results already obtained during the pricing sweep.
    - prefetched_failure (str | None): optional failure status accompanying ``prefetched``.
    - preparation_s (float): time spent planning or serial-dispatching outside ingestion.

    Return
    --------
    - output (tuple[int, dict[int, Column], dict[str, Any]]): count of newly inserted columns,
      greedy claim-feasible base candidate (for incumbent tracking), and per-round stats.
    """
    started = time.monotonic()
    specs, base_forbidden, base_cols = plan or build_cg_obstacle_specs(
        master, x, graphs, row_index, fixed_loads, pool_by_flight, params,
    )
    cand_incumbent = master.complete_selection(base_cols)
    if not specs or (prefetched is None and time.monotonic() >= pricing_deadline):
        return 0, cand_incumbent, {
            "cg_obstacle_wall_s": time.monotonic() - started + preparation_s,
            "cg_obstacle_task_s": 0.0,
            "cg_obstacle_flights": 0,
            "cg_obstacle_views": 0,
            "cg_obstacle_columns": 0,
            "cg_obstacle_expanded": 0,
            "cg_obstacle_failure": "deadline" if specs else None,
        }

    if prefetched is None:
        obs_results, sweep_failure = _run_obstacle_dispatch(
            specs, base_forbidden, forbidden, graphs, pool_by_flight, params, workers,
            pricing_deadline,
        )
    else:
        obs_results, sweep_failure = prefetched, prefetched_failure
    added, exp = _ingest_obstacle_results(
        obs_results,
        graphs,
        master,
        pool_by_flight,
        seen,
        forbidden,
        params,
        is_real_pool=is_real_pool,
    )

    best_tracker = FlightRowTracker(row_index, fixed_loads=fixed_loads)
    for fid, col in base_cols.items():
        if best_tracker.can_accept(col):
            best_tracker.set_flight(fid, col)
    for fid, obs_res in obs_results:
        for pcol in obs_res.primary_columns:
            if pcol is not None and pcol in seen and best_tracker.can_accept(pcol, ignore_flight=fid):
                cur = best_tracker._flight_column.get(fid)
                if cur is None or pcol.delay_s < cur.delay_s - 1e-9:
                    best_tracker.set_flight(fid, pcol)
    if obs_results:
        updated = master.complete_selection(best_tracker.columns())
        if master.objective_of(updated) > master.objective_of(cand_incumbent) + 1e-9:
            cand_incumbent = updated

    return added, cand_incumbent, {
        # Overlapping worker time is already included in the pricing sweep.
        "cg_obstacle_wall_s": time.monotonic() - started + preparation_s,
        "cg_obstacle_task_s": sum(res.wall_s for _, res in obs_results),
        "cg_obstacle_flights": len(specs),
        "cg_obstacle_views": sum(len(v) for v in specs.values()),
        "cg_obstacle_columns": added,
        "cg_obstacle_expanded": exp,
        "cg_obstacle_failure": sweep_failure,
    }
