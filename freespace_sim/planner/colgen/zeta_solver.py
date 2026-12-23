"""Explicit experimental CG driver for simulator-backed any-angle pricing.

The production planner registry and DP solver are deliberately independent of this
entry point. Capacity mathematics remains owned by ``RestrictedMaster``.
"""

from __future__ import annotations

import math
import os
import time
from time import perf_counter as _perf_counter
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Hashable

import numpy as np

from ...config import SimConfig
from ...types import FlightRequest, OperationalIntent, Terminal, as_terminal
from ...verify import find_interflight_conflict
from .gaps import (
    integer_gap_stats,
    lp_gap_stats,
    native_backend_ip_gap,
    restricted_ip_gap_stats,
)
from .master import BackendLpResult, BackendTimeout, RestrictedMaster, gurobi_final_ip_threads
from .network import FlightGraphInfeasible, RowIndex, RowKey, StaticTerminalCatalog, build_flight_graph
from .objective import cost_model
from .params import ColGenParams
from .solver import (
    _ParentHeap,
    _check_dual_rule_backend,
    _real_dual_lp,
    _select_pricing_duals,
)
from .translate import Column
from .worker_hosts import pool_host_counts
from ..zeta.multi_route import corners_spatial_key
from .zeta import ZetaGraph, ZetaOptions, ZetaPricingResult, price_zeta
from .zeta_pool import (
    SEARCH_BYTES_PER_LABEL,
    ZetaPricingPool,
    ZetaSeedResult,
    build_seed_columns,
    search_label_cap,
)
from . import zeta as _zeta_mod
from . import zeta_pool as _zeta_pool_mod
from .row_tracker import FlightRowTracker
from .zeta_round_trip import RoundTripZetaState
from . import spatial_diversity as _spatial_diversity_mod
from .spatial_diversity import (
    _ingest_obstacle_results,
    build_cg_obstacle_specs,
    build_dr_spatial_filter_specs,
    run_cg_obstacle_round,
    run_parallel_init_rounds,
)


@dataclass(frozen=True)
class ZetaSolveResult:
    """Selected experimental routes, independently audited intents and solve evidence.

    Attributes
    ------------
    - columns (dict[int, Column]): one selected route per served flight.
    - intents (dict[int, OperationalIntent]): matching simulator reservations.
    - stats (dict[str, Any]): timings, global bounds and completion diagnostics.
    - master (RestrictedMaster): complete generated pool for bounded analysis.
    - real_dual_lp (BackendLpResult | None): ordinary LP over the final pool with
      minimum-norm pricing enabled, when available within the solve budget.
    """

    columns: dict[int, Column]
    intents: dict[int, OperationalIntent]
    stats: dict[str, Any]
    master: RestrictedMaster
    real_dual_lp: BackendLpResult | None = None


def _terminal_catalog(
    requests: Sequence[FlightRequest],
    static_terms: Iterable[tuple[Sequence[float], Terminal]],
    cfg: SimConfig,
) -> StaticTerminalCatalog:
    """Include every endpoint terminal in permanent protection, rejecting disagreement.

    Parameters
    ------------
    - requests (Sequence[FlightRequest]): flights whose endpoint metadata is authoritative.
    - static_terms (Iterable[tuple[Sequence[float], Terminal]]): additional permanent terminals.
    - cfg (SimConfig): geometry shared with the route builders.

    Return
    --------
    - output (StaticTerminalCatalog): frozen complete permanent-terminal catalogue.
    """
    entries: dict[Hashable, tuple[tuple[float, ...], Terminal]] = {}
    supplied = list(static_terms)
    for request in requests:
        for point, raw in (
            (request.origin, request.origin_terminal),
            (request.dest, request.dest_terminal),
        ):
            terminal = as_terminal(raw)
            if terminal is not None:
                supplied.append((point, terminal))
    for point, raw in supplied:
        terminal = as_terminal(raw)
        if terminal is None:
            raise ValueError("permanent terminal metadata cannot be None")
        xyz = tuple(float(v) for v in point)
        xyz = (*xyz, cfg.ground_level_m) if len(xyz) == 2 else xyz
        entry = xyz, terminal
        previous = entries.get(terminal.id)
        if previous is not None and previous != entry:
            raise ValueError(f"inconsistent geometry or metadata for terminal {terminal.id!r}")
        entries[terminal.id] = entry
    return StaticTerminalCatalog(entries.values(), cfg)


def _keep_incumbent(
    master: RestrictedMaster,
    incumbent: dict[int, Column],
    candidate: dict[int, Column],
) -> dict[int, Column]:
    """Retain only a feasible objective improvement and record its warm start."""
    if master.objective_of(candidate) > master.objective_of(incumbent) + 1e-9:
        incumbent = candidate
    master.set_heuristic(incumbent)
    return incumbent


def _count_usable_flights(master: RestrictedMaster) -> int:
    """Count flights with at least one positive-objective column in ``master``."""
    return sum(
        1
        for fid in master.flight_ids
        if any(master._objectives[c] > 0.0 for c in master._columns_by_flight.get(fid, ()))
    )


def _run_bc_schedule_passes(
    master: RestrictedMaster,
    incumbent: dict[int, Column],
    budget_s: float,
    seed: int,
    round_tag: int,
    n_usable: int,
) -> tuple[dict[int, Column], int]:
    """Run iterated dual-free ``bc_round_heuristic`` passes until full coverage or stagnation.

    Parameters
    ------------
    - master (RestrictedMaster): restricted master owning the column pool.
    - incumbent (dict[int, Column]): current claim-feasible schedule.
    - budget_s (float): total wall-clock budget (seconds) across passes.
    - seed (int): base RNG seed.
    - round_tag (int): deterministic discriminator per CG round (e.g. pool size).
    - n_usable (int): count of flights having at least one positive-objective column.

    Return
    --------
    - output (tuple[dict[int, Column], int]): ``(updated_incumbent, passes_run)``.
    """
    master.set_heuristic(incumbent)
    if not master.columns or budget_s <= 0.0:
        return incumbent, 0
    deadline_perf = _perf_counter() + float(budget_s)
    passes = 0
    while _perf_counter() < deadline_perf - 0.01:
        prev_obj = master.objective_of(incumbent)
        cand = master.bc_round_heuristic(
            master._warm_start,
            np.random.default_rng((int(seed), int(round_tag), passes)),
            deadline=deadline_perf,
        )
        passes += 1
        incumbent = _keep_incumbent(master, incumbent, cand)
        if len(incumbent) >= n_usable:
            break
        if master.objective_of(incumbent) <= prev_obj + 1e-9:
            break
    return incumbent, passes


def _run_dr_round_schedule(
    master: RestrictedMaster,
    incumbent: dict[int, Column],
    params: ColGenParams,
    pricing_deadline: float,
    *,
    seed: int,
) -> tuple[dict[int, Column], int, int]:
    """Compute one per-round integer schedule according to ``params.zeta_dr_ip_mode``.

    Parameters
    ------------
    - master (RestrictedMaster): restricted master owning the current column pool.
    - incumbent (dict[int, Column]): current best claim-feasible integer schedule.
    - params (ColGenParams): supplies ``zeta_dr_ip_mode`` and ``zeta_dr_ip_time_limit_s``.
    - pricing_deadline (float): absolute monotonic deadline for pricing work.
    - seed (int): RNG seed for ``bc_round_heuristic`` passes.

    Return
    --------
    - output (tuple[dict[int, Column], int, int]): ``(incumbent, n_usable, bc_passes)``.
    """
    rem_ip = pricing_deadline - time.monotonic()
    if rem_ip <= 0.0:
        raise BackendTimeout("pricing deadline reached before Day-Raghavan RMP MIP")
    ip_budget = min(params.zeta_dr_ip_time_limit_s, max(1e-3, rem_ip))
    n_usable = _count_usable_flights(master)
    mode = params.zeta_dr_ip_mode
    bc_passes = 0

    if mode == "mip":
        try:
            ip_cand = master.solve_ip(
                incumbent,
                deadline=pricing_deadline,
                budget_s=ip_budget,
                eager=True,
            )
            incumbent = _keep_incumbent(master, incumbent, ip_cand)
        except BackendTimeout:
            pass
    elif mode in {"bc", "bc_final_lex"}:
        incumbent, bc_passes = _run_bc_schedule_passes(
            master, incumbent, ip_budget, seed, len(master.columns), n_usable
        )
        master.last_ip_optimal = False
        master.last_ip_objective = master.objective_of(incumbent)
    elif mode == "lex_mip":
        try:
            ip_cand = master.solve_ip(
                incumbent,
                deadline=pricing_deadline,
                budget_s=ip_budget,
                eager=True,
                lexicographic=True,
            )
            if len(ip_cand) > len(incumbent) or (
                len(ip_cand) == len(incumbent)
                and master.objective_of(ip_cand) > master.objective_of(incumbent) + 1e-9
            ):
                incumbent = ip_cand
            master.set_heuristic(incumbent)
        except BackendTimeout:
            pass
    elif mode == "bc_lex_mip":
        started = time.monotonic()
        if len(incumbent) < n_usable:
            bc_budget = min(4.0, 0.35 * ip_budget)
            incumbent, bc_passes = _run_bc_schedule_passes(
                master, incumbent, bc_budget, seed, len(master.columns), n_usable
            )
        rem_lex = max(1e-3, min(ip_budget - (time.monotonic() - started), pricing_deadline - time.monotonic()))
        if pricing_deadline > time.monotonic():
            try:
                ip_cand = master.solve_ip(
                    incumbent,
                    deadline=pricing_deadline,
                    budget_s=rem_lex,
                    eager=True,
                    lexicographic=True,
                )
                if len(ip_cand) > len(incumbent) or (
                    len(ip_cand) == len(incumbent)
                    and master.objective_of(ip_cand) > master.objective_of(incumbent) + 1e-9
                ):
                    incumbent = ip_cand
                master.set_heuristic(incumbent)
            except BackendTimeout:
                pass
    elif mode == "boolean_ls":
        from .boolean_local import solve_boolean_local

        ls_res = solve_boolean_local(
            master,
            incumbent,
            None,
            lp_cost=None,
            budget_s=ip_budget,
            run_local_search=True,
            seed=seed,
        )
        incumbent = _keep_incumbent(master, incumbent, ls_res.selection)
        master.set_heuristic(incumbent)
        master.last_ip_optimal = False
        master.last_ip_objective = master.objective_of(incumbent)
    return incumbent, n_usable, bc_passes


def _run_dr_mip_and_ccg(
    master: RestrictedMaster,
    incumbent: dict[int, Column],
    flight_ids: Sequence[int],
    params: ColGenParams,
    pricing_deadline: float,
    *,
    initial_cuts: Sequence[Any] = (),
    seed: int = 0,
    include_row_keys: bool = True,
) -> tuple[dict[int, Column], Any, Any, float, str, dict[str, Any]]:
    """Run one bounded warm-started RMP schedule step and Day-Raghavan CCG step."""
    from .day_raghavan import compute_day_raghavan_prices
    from .drift_pricing import extract_rmp_matrix, resolve_selection_indices

    rem_ip = pricing_deadline - time.monotonic()
    if rem_ip <= 0.0:
        raise BackendTimeout("pricing deadline reached before Day-Raghavan RMP MIP")

    total_benefit = len(flight_ids) * params.M
    cur_inc_cost = total_benefit - master.objective_of(incumbent)
    master.backend.ip_gap = native_backend_ip_gap(params.ip_gap, cur_inc_cost, total_benefit)

    ip_started = time.monotonic()
    incumbent, n_usable, bc_passes = _run_dr_round_schedule(
        master, incumbent, params, pricing_deadline, seed=seed
    )
    ip_s = time.monotonic() - ip_started

    rmp = extract_rmp_matrix(
        master,
        materialize_bindable=True,
        sync_backend=params.zeta_dr_ip_mode not in {"bc", "bc_final_lex", "boolean_ls"},
        include_row_keys=include_row_keys,
    )
    sel_cols = resolve_selection_indices(master, incumbent)
    rem_dr = max(0.0, pricing_deadline - time.monotonic())
    dr_budget = min(params.zeta_dr_time_limit_s, rem_dr)
    dr_backend = "gurobi" if master.backend_name == "gurobi" else "scipy"
    n_persisted_in = len(initial_cuts) if params.zeta_dr_persist_cuts else 0

    dr_started = time.monotonic()
    dr_res = compute_day_raghavan_prices(
        rmp,
        sel_cols,
        reference=params.zeta_dr_reference,
        on_better_schedule="upgrade",
        max_iters=params.zeta_dr_max_iters if dr_budget > 0.02 else 0,
        time_limit_s=dr_budget if dr_budget > 0.02 else 0.0,
        sep_time_limit_s=max(0.05, dr_budget),
        backend=dr_backend,
        initial_cuts=initial_cuts if (params.zeta_dr_persist_cuts and initial_cuts) else None,
    )
    dr_ccg_s = time.monotonic() - dr_started

    if dr_res.schedule_upgrades > 0:
        upgraded_sel = {
            master._columns[c].flight_id: master._columns[c] for c in dr_res.selected_col_indices
        }
        prev_ip_obj = master.last_ip_objective
        incumbent = _keep_incumbent(master, incumbent, upgraded_sel)
        new_w = master.objective_of(incumbent)
        if prev_ip_obj is not None and new_w > prev_ip_obj + 1e-9:
            master.last_ip_optimal = False
            master.last_ip_objective = new_w

    w_hat = master.objective_of(incumbent)
    dr_meta: dict[str, Any] = {
        "dr_ip_welfare": w_hat,
        "dr_ip_cost": total_benefit - w_hat,
        "dr_ip_s": ip_s,
        "dr_ccg_s": dr_ccg_s,
        "dr_sep_lp_s": 0.0,
        "dr_rounds": dr_res.rounds_run,
        "dr_converged": dr_res.converged,
        "dr_termination_reason": dr_res.termination_reason,
        "dr_core_revenue": dr_res.total_core_revenue,
        "dr_epsilon": dr_res.epsilon,
        "dr_schedule_upgrades": dr_res.schedule_upgrades,
        "dr_persisted_cuts_in": n_persisted_in,
        "dr_total_cuts": len(dr_res.cuts),
        "dr_ip_mode": params.zeta_dr_ip_mode,
        "dr_ip_served": len(incumbent),
        "dr_ip_denied": len(flight_ids) - len(incumbent),
        "dr_ip_usable_flights": n_usable,
        "dr_ip_fully_feasible": len(incumbent) >= n_usable,
        "dr_bc_passes": bc_passes,
        "dr_sep_lp_objective": None,
        "dr_sep_lp_status": None,
        "dr_active_columns": 0,
        "dr_bindable_rows": 0,
    }
    return incumbent, rmp, dr_res, w_hat, dr_backend, dr_meta


def _run_day_raghavan_pricing_step(
    master: RestrictedMaster,
    incumbent: dict[int, Column],
    flight_ids: Sequence[int],
    params: ColGenParams,
    pricing_deadline: float,
    *,
    initial_cuts: Sequence[Any] = (),
    seed: int = 0,
) -> tuple[
    dict[int, Column],
    dict[RowKey, float],
    dict[int, float],
    float,
    np.ndarray,
    float,
    dict[str, Any],
    tuple[Any, ...],
]:
    """Run one bounded RMP MIP, Day-Raghavan CCG, and Separation-LP step.

    Parameters
    ------------
    - master (RestrictedMaster): restricted master holding the current column pool.
    - incumbent (dict[int, Column]): current best claim-feasible integer schedule.
    - flight_ids (Sequence[int]): ordered flight IDs in the cohort.
    - params (ColGenParams): solver tolerances and inner-loop Day-Raghavan budgets.
    - pricing_deadline (float): absolute monotonic deadline for pricing work.
    - initial_cuts (Sequence[Any]): optional coalition cuts persisted from the prior CG round.

    Return
    --------
    - output (tuple): ``(incumbent, row_duals, flight_duals, rmp_dual_objective,
      obstacle_weights, w_hat, dr_meta, cuts)``.
    """
    from .day_raghavan import solve_day_raghavan_separation_lp

    incumbent, rmp, dr_res, w_hat, dr_backend, dr_meta = _run_dr_mip_and_ccg(
        master,
        incumbent,
        flight_ids,
        params,
        pricing_deadline,
        initial_cuts=initial_cuts,
        seed=seed,
    )
    rem_sep = pricing_deadline - time.monotonic()
    if rem_sep <= 0.0:
        raise BackendTimeout("pricing deadline reached before Day-Raghavan separation LP")
    sep_lp = solve_day_raghavan_separation_lp(
        rmp,
        dr_res,
        time_limit_s=rem_sep,
        backend=dr_backend,
    )
    dr_meta.update({
        "dr_sep_lp_s": sep_lp.solve_s,
        "dr_sep_lp_objective": sep_lp.dual_sep_objective,
        "dr_sep_lp_status": sep_lp.status,
        "dr_active_columns": sep_lp.active_cols,
        "dr_bindable_rows": sep_lp.bindable_rows,
    })
    return (
        incumbent,
        sep_lp.row_duals,
        sep_lp.flight_duals,
        sep_lp.rmp_dual_objective,
        sep_lp.obstacle_weights,
        w_hat,
        dr_meta,
        dr_res.cuts,
    )


def _run_dr_spatial_master_step(
    master: RestrictedMaster,
    incumbent: dict[int, Column],
    flight_ids: Sequence[int],
    params: ColGenParams,
    pricing_deadline: float,
    *,
    initial_cuts: Sequence[Any] = (),
    seed: int = 0,
) -> tuple[dict[int, Column], Any, Any, float, dict[str, Any]]:
    """Run one dual-free RMP MIP and Day-Raghavan CCG step without any LP solve.

    Parameters
    ------------
    - master (RestrictedMaster): restricted master holding the current column pool.
    - incumbent (dict[int, Column]): current best claim-feasible integer schedule.
    - flight_ids (Sequence[int]): ordered flight IDs in the cohort.
    - params (ColGenParams): solver tolerances and inner-loop Day-Raghavan budgets.
    - pricing_deadline (float): absolute monotonic deadline for pricing work.
    - initial_cuts (Sequence[Any]): optional coalition cuts persisted from the prior CG round.

    Return
    --------
    - output (tuple): ``(incumbent, rmp, dr_res, w_hat, dr_meta)``.
    """
    incumbent, rmp, dr_res, w_hat, _dr_backend, dr_meta = _run_dr_mip_and_ccg(
        master,
        incumbent,
        flight_ids,
        params,
        pricing_deadline,
        initial_cuts=initial_cuts,
        seed=seed,
        include_row_keys=False,
    )
    return incumbent, rmp, dr_res, w_hat, dr_meta


def _settled(result: ZetaPricingResult, epsilon: float) -> bool:
    """Accept a completed search or a proof left open only by its merge allowance.

    Price rounding can also widen a result labelled ``merge_uncertainty``. Subtracting the
    merge allowance must close the remaining gap; otherwise the search stays incomplete.
    The full widened bound always enters the Lagrangian bound.

    Parameters
    ------------
    - result (ZetaPricingResult): returned column, status and certified pricing bound.
    - epsilon (float): master's improvement tolerance.

    Return
    --------
    - output (bool): whether only the explicit history-merge allowance remains unproven.
    """
    return bool(result.complete) or (
        result.reason == "merge_uncertainty"
        and result.upper_bound - result.merge_error_bound
        <= max(epsilon, result.reduced_cost) + 1e-7
    )


def _round_gain_stop(params: ColGenParams, iteration: int) -> float:
    """Compute the adaptive or constant pricing gain-stop threshold for a pricing round.

    Parameters
    ------------
    - params (ColGenParams): solver tolerances and adaptive gain-stop settings.
    - iteration (int): 1-based column-generation round index.

    Return
    --------
    - output (float): gain-stop threshold applied for the pricing round.
    """
    if params.zeta_pricing_gain_stop_init is None or params.zeta_pricing_gain_stop <= 0.0:
        return params.zeta_pricing_gain_stop
    decayed = params.zeta_pricing_gain_stop_init * (
        params.zeta_pricing_gain_stop_decay ** (iteration - 1)
    )
    return max(params.zeta_pricing_gain_stop, decayed)


def _collect_priced_proposals(
    results: Sequence[tuple[int, ZetaPricingResult]],
    graphs: Mapping[int, ZetaGraph],
    model: Any,
    duals: Mapping[RowKey, float],
    flight_duals: Mapping[int, float],
    params: ColGenParams,
    forbidden: frozenset[RowKey],
    seen: set[Column],
    *,
    is_real_pool: bool = False,
) -> tuple[list[Column], int, int]:
    """Validate primary, extra, and shifted micro-ladder pricing candidates.

    Parameters
    ------------
    - results (Sequence[tuple[int, ZetaPricingResult]]): flight ID and pricing outcomes.
    - graphs (Mapping[int, ZetaGraph]): flight graphs owning canonicalization checks.
    - model (CostModel): active solve objective weights.
    - duals (Mapping[RowKey, float]): active capacity prices for reduced-cost verification.
    - flight_duals (Mapping[int, float]): active per-flight duals.
    - params (ColGenParams): solver tolerance and detour ladder settings.
    - forbidden (frozenset[RowKey]): hard-excluded rows for this sweep.
    - seen (set[Column]): columns already in the master pool.
    - is_real_pool (bool): True when results originate from persistent ``ZetaPricingPool``
      workers sharing identical graph definitions so pre-canonicalized outputs need not be
      re-canonicalized serially on the parent when ``endpoint_validator`` is ``None``.

    Return
    --------
    - output (tuple[list[Column], int, int]): unseen accepted proposals, count of accepted
      extra distinct routes, and count of accepted time-shifted micro-ladder columns.
    """
    proposals: list[Column] = []
    batch_seen: set[Column] = set()
    extra_added = 0
    ladder_added = 0

    def _add_if_new(col: Column) -> bool:
        """Append ``col`` once if absent from both the master pool and current batch."""
        if col in seen or col in batch_seen:
            return False
        batch_seen.add(col)
        proposals.append(col)
        return True

    for flight_id, result in results:
        graph = graphs[flight_id]
        cert_ready = is_real_pool and graph.endpoint_validator is None
        has_anchor = False
        if result.column is not None and result.reduced_cost > params.epsilon:
            column = result.column if cert_ready else graph.canonical_column(result.column, model)
            if (
                column is None
                or column.flight_id != flight_id
                or not column.claims.isdisjoint(forbidden)
            ):
                raise RuntimeError("pricing returned an invalid candidate")
            rc = model.reduced_cost(
                benefit=params.M,
                cost=column.delay_s,
                dual_cost=math.fsum(duals.get(row, 0.0) for row in column.claims),
                pi_f=flight_duals[flight_id],
            )
            if abs(rc - result.reduced_cost) > 1e-6:
                raise RuntimeError("pricing and canonical reduced costs disagree")
            if rc > params.epsilon:
                has_anchor = True
                _add_if_new(column)
        for extra_raw in result.extra_columns:
            extra_col = extra_raw if cert_ready else graph.canonical_column(extra_raw, model)
            if (
                extra_col is None
                or extra_col.flight_id != flight_id
                or not extra_col.claims.isdisjoint(forbidden)
            ):
                raise RuntimeError("pricing returned an invalid extra candidate")
            extra_rc = model.reduced_cost(
                benefit=params.M,
                cost=extra_col.delay_s,
                dual_cost=math.fsum(duals.get(row, 0.0) for row in extra_col.claims),
                pi_f=flight_duals[flight_id],
            )
            if extra_rc > params.epsilon:
                has_anchor = True
                if _add_if_new(extra_col):
                    extra_added += 1
        if params.zeta_detour_ladder_steps > 0 and has_anchor:
            for sh_raw in result.shifted_columns:
                sh_col = sh_raw if cert_ready else graph.canonical_column(sh_raw, model)
                if (
                    sh_col is None
                    or sh_col.flight_id != flight_id
                    or not sh_col.claims.isdisjoint(forbidden)
                ):
                    raise RuntimeError("pricing returned an invalid shifted candidate")
                if params.zeta_detour_ladder_improving_only:
                    sh_rc = model.reduced_cost(
                        benefit=params.M,
                        cost=sh_col.delay_s,
                        dual_cost=math.fsum(duals.get(row, 0.0) for row in sh_col.claims),
                        pi_f=flight_duals[flight_id],
                    )
                    if sh_rc <= params.epsilon:
                        continue
                if _add_if_new(sh_col):
                    ladder_added += 1
    return proposals, extra_added, ladder_added


def _spatial_key(column: Column) -> tuple[Any, ...]:
    """Ignore departure shifts and redundant forward-collinear waypoint knots on each leg."""
    out_corners = corners_spatial_key(column.cell_path)
    if not column.is_round_trip:
        return column.flight_id, out_corners
    return column.flight_id, out_corners, corners_spatial_key(column.return_cell_path)


def tighten_zeta_options(
    options: ZetaOptions, search_memory_bytes: int | None,
) -> ZetaOptions:
    """
    Tighten Zeta label and Endpoint-DP table caps to fit within ``search_memory_bytes``.

    Parameters
    ------------
    - options (ZetaOptions): caller or default Zeta search configuration.
    - search_memory_bytes (int | None): per-search byte cap, or ``None`` to leave untouched.

    Return
    --------
    - output (ZetaOptions): options with tightened label and Endpoint-DP caps.
    """
    if search_memory_bytes is None:
        return options
    label_budget = search_memory_bytes
    if options.endpoint_dp_check:
        checkpoint_labels = min(options.endpoint_dp_after, search_label_cap(label_budget))
        dp_budget = max(8, label_budget - checkpoint_labels * SEARCH_BYTES_PER_LABEL)
        peak_tables = 2 if options.endpoint_dp_table_handoff else 1
        dp_state_cap = max(1, dp_budget // (peak_tables * 8))
        if options.endpoint_dp_max_states > dp_state_cap:
            options = replace(options, endpoint_dp_max_states=dp_state_cap)
        if options.endpoint_dp_table_handoff:
            label_budget = max(
                SEARCH_BYTES_PER_LABEL,
                label_budget - options.endpoint_dp_max_states * 8,
            )
    label_cap = search_label_cap(label_budget)
    if options.max_labels is None or options.max_labels > label_cap:
        options = replace(options, max_labels=label_cap)
    return options


def solve_zeta(
    requests: Sequence[FlightRequest],
    cfg: SimConfig,
    static_terms: Iterable[tuple[Sequence[float], Terminal]],
    params: ColGenParams,
    *,
    options: ZetaOptions = ZetaOptions(),
    fixed_claims: Sequence[frozenset[RowKey]] = (),
    seed_columns: Mapping[int, Sequence[Column]] | None = None,
) -> ZetaSolveResult:
    """Run bounded live column generation with exact simulator-backed Zeta pricing.

    Parameters
    ------------
    - requests (Sequence[FlightRequest]): flights optimized jointly; ids must be unique.
    - cfg (SimConfig): unchanged simulator speed, geometry, terminal and departure rules.
    - static_terms (Iterable[tuple[Sequence[float], Terminal]]): permanent terminal walls.
    - params (ColGenParams): objective, departure ladder, iteration and solver budgets.
    - options (ZetaOptions): declared finite waypoint connections and pricing work caps.
    - fixed_claims (Sequence[frozenset[RowKey]]): prior reservations converted with the same
      full-volume claim semantics; their capacities remain unavailable to this batch. When
      combining fixed claims across windows that include round trips, build earlier claims
      with ``ground_pad_rows=True`` so ``level = -1`` customer-pad occupancy is represented.
    - seed_columns (Mapping[int, Sequence[Column]] | None): optional routes, recanonicalized
      before entering the pool. The prototype does not accept legacy DP claim proxies.

    Return
    --------
    - output (ZetaSolveResult): selected audited routes and evidence, including explicit
      incomplete-search status and a safe global bound even when a work cap is reached.
    """
    started = time.monotonic()
    with _ParentHeap() as heap:
        return _solve_zeta(
            requests,
            cfg,
            static_terms,
            params,
            options=options,
            fixed_claims=fixed_claims,
            seed_columns=seed_columns,
            heap=heap,
            started=started,
        )


def _solve_zeta(
    requests: Sequence[FlightRequest],
    cfg: SimConfig,
    static_terms: Iterable[tuple[Sequence[float], Terminal]],
    params: ColGenParams,
    *,
    options: ZetaOptions,
    fixed_claims: Sequence[frozenset[RowKey]],
    seed_columns: Mapping[int, Sequence[Column]] | None,
    heap: _ParentHeap,
    started: float,
) -> ZetaSolveResult:
    """Body of :func:`solve_zeta` running under the parent process's GC freeze policy."""
    ordered = tuple(sorted(requests, key=lambda request: request.flight_id))
    flight_ids = tuple(request.flight_id for request in ordered)
    if len(set(flight_ids)) != len(flight_ids):
        raise ValueError("flight ids must be unique")
    for request in ordered:
        if request.return_to_origin and as_terminal(request.dest_terminal) is not None:
            raise NotImplementedError(
                f"flight {request.flight_id}: Zeta colgen round-trip itineraries require a "
                "non-terminal customer destination (dest_terminal is None)"
            )
        if request.parked_since_s is not None or request.pad_hold_after_s > 0.0:
            raise NotImplementedError(
                f"flight {request.flight_id}: Zeta column generation does not support "
                "single-leg parked_since_s or pad_hold_after_s holds"
            )
    if not params.seed_nominal_routes and not any((seed_columns or {}).values()):
        raise ValueError("seed_nominal_routes=False requires supplied columns")
    # Graphs copy the parameter flag; one solve must not mix two route domains.
    if params.turn_below_90 != options.turn_below_90:
        raise ValueError("ColGenParams.turn_below_90 and ZetaOptions.turn_below_90 must agree")
    raw_zeta_cols_per_flight = params.zeta_columns_per_flight
    eff_cols_per_flight = (
        raw_zeta_cols_per_flight
        if raw_zeta_cols_per_flight is not None
        else (params.columns_per_flight if params.columns_per_flight != 1 else 3)
    )
    if params.columns_per_flight != eff_cols_per_flight or raw_zeta_cols_per_flight is not None:
        params = replace(
            params,
            columns_per_flight=eff_cols_per_flight,
            zeta_columns_per_flight=eff_cols_per_flight,
        )
    deadline = started + params.time_limit_s
    reserve = params.ip_reserve_s
    if reserve is None:
        reserve = min(5.0, 0.05 * params.time_limit_s)
    pricing_deadline = deadline - reserve
    is_dr_pricing = params.zeta_pricing_mode == "day_raghavan"
    is_dr_spatial = params.zeta_pricing_mode == "dr_spatial"
    if is_dr_spatial and (options.endpoint_dp_check or options.endpoint_dp_table_handoff):
        options = replace(
            options,
            endpoint_dp_check=False,
            endpoint_dp_table_handoff=False,
        )
    # The memory cap only ever tightens a caller's limits; options travel with the
    # graph definitions, so pool workers and serial pricing share the same caps.
    options = tighten_zeta_options(options, params.zeta_search_memory_bytes)
    model = cost_model(cfg, params)
    catalog = _terminal_catalog(ordered, static_terms, cfg)
    row_index = RowIndex()
    for _point, terminal in catalog.entries:
        row_index.register_terminal(terminal)
    fixed_loads = Counter(row for claims in fixed_claims for row in frozenset(claims))
    master = RestrictedMaster(flight_ids, row_index, params, fixed_loads=fixed_loads)
    if is_dr_pricing or is_dr_spatial:
        dual_rule: str | None = None
    else:
        use_min_norm = (
            master.backend_name == "gurobi" and not params.min_price_duals
            if params.min_norm_duals is None
            else params.min_norm_duals
        )
        dual_rule = "min_norm" if use_min_norm else None
        _check_dual_rule_backend(dual_rule, master.backend_name)
    forbidden = frozenset(row for row, load in fixed_loads.items() if load >= row_index.cap(row))
    use_ground_pad_rows = any(req.return_to_origin for req in ordered) or any(
        row[0] == "cell" and row[3] == -1 for row in fixed_loads
    )
    graphs: dict[int, ZetaGraph] = {}
    infeasible: dict[int, str] = {}
    graph_started = time.monotonic()
    for request in ordered:
        if time.monotonic() >= pricing_deadline:
            break
        try:
            fg = (
                build_flight_graph(request, cfg, catalog, params, _ground_pad_rows=True)
                if use_ground_pad_rows
                else build_flight_graph(request, cfg, catalog, params)
            )
            graphs[request.flight_id] = ZetaGraph(fg, cfg, row_index, options)
        except FlightGraphInfeasible as exc:
            infeasible[request.flight_id] = str(exc)
    graph_s = time.monotonic() - graph_started
    if params.zeta_rounding_mode == "bc":
        from .bc_rounding import warm_bc_rounding_kernels

        warm_bc_rounding_kernels()
    pool_by_flight: dict[int, list[Column]] = {flight_id: [] for flight_id in flight_ids}
    seen: set[Column] = set()
    provided_primary: dict[int, Column] = {}
    seed_count = 0
    seed_failure: str | None = None
    seed_records: list[dict[str, Any]] = []
    seed_task_s = seed_setup_s = 0.0
    rng = np.random.default_rng(cfg.seed)
    history: list[dict[str, Any]] = []
    obstacle_ranges: list[tuple[int, int, int]] = []
    lp_s = pricing_s = insertion_s = 0.0
    dr_ip_s = dr_ccg_s = dr_sep_lp_s = 0.0
    dr_rounds_total = dr_upgrades_total = 0
    round_w_hat = 0.0
    round_dr_meta: dict[str, Any] = {}
    dr_rmp: Any = None
    dr_res: Any = None
    persisted_dr_cuts: tuple[Any, ...] = ()
    global_upper = len(flight_ids) * params.M
    lp_objective: float | None = None
    real_dual_lp: BackendLpResult | None = None
    dual_selection_fallbacks = 0
    complete = False
    pricing_bound_certified = False
    termination = "max_iterations"
    total_expanded = total_generated = 0
    early_return_searches = no_improvement_searches = merge_allowance_searches = 0
    edge_evaluations = successor_pops = 0
    history_pruned = history_expired_rows = history_comparisons = 0
    equivalent_histories_merged = 0
    shorter_histories_merged = 0
    max_merge_error_bound = 0.0
    lattice_bound_calls = 0
    bound_build_s = 0.0
    bound_lookups = bound_pruned = 0
    lp_current = False
    x = np.empty(0, dtype=float)
    last_legacy_selection: dict[int, Column] | None = None
    extra_routes_total = 0
    ladder_columns_total = 0
    init_stats: dict[str, Any] = {
        "init_rounds_run": 0,
        "init_wall_s": 0.0,
        "init_new_columns": 0,
        "init_new_spatial_routes": 0,
        "init_expanded": 0,
        "init_initial_conflicts": 0,
        "init_initial_conflicted_flights": 0,
        "init_final_conflicts": 0,
        "init_final_conflicted_flights": 0,
        "init_incumbent_cost": None,
        "init_flip_flights": 0,
        "init_failure": None,
        "init_history": [],
    }
    cg_obstacle_wall_s = 0.0
    cg_obstacle_columns_total = 0
    cg_obstacle_expanded_total = 0
    pool_params = replace(
        params,
        zeta_work_stealing=True if params.zeta_work_stealing is None else params.zeta_work_stealing,
        zeta_async_settle=True if params.zeta_async_settle is None else params.zeta_async_settle,
    )
    workers = ZetaPricingPool(graphs, pool_params) if params.n_pricing_workers and graphs else None
    is_real_pool = isinstance(workers, _zeta_pool_mod.ZetaPricingPool)
    has_real_graphs = bool(graphs) and all(
        isinstance(g, (_zeta_mod.ZetaGraph, RoundTripZetaState)) for g in graphs.values()
    )
    can_run_obstacles = has_real_graphs and (workers is None or is_real_pool)
    try:
        seed_started = time.monotonic()
        ingested_seed_fids: set[int] = set()

        def _ingest_seed(fid: int, seed_result: ZetaSeedResult) -> None:
            """Insert streamed canonical seed columns for ``fid`` into the master once."""
            nonlocal seed_count
            if fid in ingested_seed_fids:
                return
            ingested_seed_fids.add(fid)
            new_cols: list[Column] = []
            for column in seed_result.columns:
                if column not in seen:
                    seen.add(column)
                    new_cols.append(column)
            if new_cols:
                master.add_columns(new_cols)
                pool_by_flight[fid].extend(new_cols)
                seed_count += len(new_cols)
            if seed_result.provided_primary is not None:
                provided_primary[fid] = seed_result.provided_primary

        if workers is not None:
            if is_real_pool:
                seed_sweep = workers.run_seed_sweep(
                    seed_columns or {}, forbidden, pricing_deadline, on_ordered_seed=_ingest_seed,
                )
            else:
                seed_sweep = workers.run_seed_sweep(seed_columns or {}, forbidden, pricing_deadline)
            seed_results = seed_sweep.results
            seed_failure = seed_sweep.failure
            seed_records = list(seed_sweep.flight_records)
            seed_task_s = seed_sweep.task_s
            seed_setup_s = seed_sweep.setup_s
        else:
            serial_seeds: list[tuple[int, ZetaSeedResult]] = []
            for flight_id, graph in graphs.items():
                task_started = time.monotonic()
                if task_started >= pricing_deadline:
                    seed_failure = "deadline"
                    break
                seed = build_seed_columns(
                    graph, params, (seed_columns or {}).get(flight_id, ()),
                    forbidden, pricing_deadline,
                )
                task_s = time.monotonic() - task_started
                seed_task_s += task_s
                serial_seeds.append((flight_id, seed))
                seed_records.append({
                    "flight_id": flight_id, "worker": None, "pid": os.getpid(),
                    "task_s": task_s, "columns": len(seed.columns),
                    "complete": seed.complete, "reason": seed.reason,
                })
                if not seed.complete:
                    seed_failure = seed.reason
                    break
            seed_results = tuple(serial_seeds)
        for flight_id, seed in seed_results:
            _ingest_seed(flight_id, seed)
        seed_s = time.monotonic() - seed_started
        seed_complete = (seed_failure is None and len(seed_results) == len(graphs)
                         and len(graphs) + len(infeasible) == len(flight_ids)
                         and all(seed.complete for _, seed in seed_results))
        spatial_key_cache: dict[Column, tuple[Any, ...]] = {}

        def _cached_spatial_key(col: Column) -> tuple[Any, ...]:
            key = spatial_key_cache.get(col)
            if key is None:
                key = _spatial_key(col)
                spatial_key_cache[col] = key
            return key

        seed_spatial_keys = {_cached_spatial_key(column) for column in master.columns}
        incumbent = master.complete_selection({})
        master.set_heuristic(incumbent)
        if provided_primary and master.is_claim_feasible(provided_primary):
            incumbent = _keep_incumbent(master, incumbent, master.complete_selection(provided_primary))
        if params.zeta_parallel_init and seed_failure is None and can_run_obstacles:
            if time.monotonic() >= pricing_deadline:
                init_stats["init_failure"] = "deadline"
            else:
                init_selection, init_stats = run_parallel_init_rounds(
                    graphs=graphs,
                    master=master,
                    row_index=row_index,
                    fixed_loads=fixed_loads,
                    forbidden=forbidden,
                    pool_by_flight=pool_by_flight,
                    seen=seen,
                    params=params,
                    cfg=cfg,
                    workers=workers,
                    pricing_deadline=pricing_deadline,
                    is_real_pool=is_real_pool,
                )
                incumbent = _keep_incumbent(master, incumbent, init_selection)
        init_failure = init_stats.get("init_failure")
        if seed_failure is not None:
            termination = "seed_" + seed_failure
        elif init_failure is not None:
            termination = "time_limit" if init_failure == "deadline" else "init_" + init_failure
        duals: dict[RowKey, float] = {}
        flight_duals: dict[int, float] = {}
        dual_objective = math.nan
        dual_selection = "lp"
        dual_selection_status: str | None = None
        prev_no_proposal_gain_stop: float | None = None
        for iteration in range(1, params.max_iterations + 1):
            if seed_failure is not None or init_failure is not None:
                break
            heap.freeze()
            if time.monotonic() >= pricing_deadline:
                termination = "time_limit"
                break
            if is_dr_spatial:
                if not lp_current:
                    try:
                        (
                            incumbent,
                            dr_rmp,
                            dr_res,
                            round_w_hat,
                            round_dr_meta,
                        ) = _run_dr_spatial_master_step(
                            master,
                            incumbent,
                            flight_ids,
                            params,
                            pricing_deadline,
                            initial_cuts=persisted_dr_cuts,
                            seed=cfg.seed,
                        )
                    except BackendTimeout:
                        termination = "dr_time_limit"
                        break
                    if params.zeta_dr_persist_cuts:
                        persisted_dr_cuts = dr_res.cuts
                    lp_current = True
                    dual_selection = "dr_spatial"
                    dual_selection_status = round_dr_meta["dr_termination_reason"]
                    dual_selection_s = 0.0
                    dr_ip_s += round_dr_meta["dr_ip_s"]
                    dr_ccg_s += round_dr_meta["dr_ccg_s"]
                    dr_rounds_total += round_dr_meta["dr_rounds"]
                    dr_upgrades_total += round_dr_meta["dr_schedule_upgrades"]
                    step_dr_meta = round_dr_meta
                else:
                    dual_selection_s = 0.0
                    step_dr_meta = {
                        **round_dr_meta,
                        "dr_ip_s": 0.0,
                        "dr_ccg_s": 0.0,
                        "dr_sep_lp_s": 0.0,
                        "dr_rounds": 0,
                        "dr_schedule_upgrades": 0,
                    }
                round_gain_stop = _round_gain_stop(params, iteration)
                if (
                    prev_no_proposal_gain_stop is not None
                    and round_gain_stop >= prev_no_proposal_gain_stop
                ):
                    round_gain_stop = params.zeta_pricing_gain_stop
                prep_started = time.monotonic()
                spatial_plan = build_dr_spatial_filter_specs(
                    master, dr_rmp, dr_res, graphs, row_index, fixed_loads, pool_by_flight, params,
                )
                preparation_s = time.monotonic() - prep_started
                sweep_started = time.monotonic()
                if has_real_graphs:
                    obs_results, sweep_failure = _spatial_diversity_mod._run_obstacle_dispatch(
                        spatial_plan.specs,
                        spatial_plan.base_forbidden,
                        forbidden,
                        graphs,
                        pool_by_flight,
                        params,
                        workers if is_real_pool else None,
                        pricing_deadline,
                        gain_stop=round_gain_stop,
                    )
                else:
                    obs_results, sweep_failure = (), None
                insert_started = time.monotonic()
                added, obs_exp = _ingest_obstacle_results(
                    obs_results,
                    graphs,
                    master,
                    pool_by_flight,
                    seen,
                    forbidden,
                    params,
                    is_real_pool=is_real_pool,
                )
                insertion_s += time.monotonic() - insert_started
                sweep_s = time.monotonic() - sweep_started
                pricing_s += sweep_s
                total_expanded += obs_exp
                obs_gen = sum(obs_res.generated for _, obs_res in obs_results)
                total_generated += obs_gen
                best_tracker = FlightRowTracker(row_index, fixed_loads=fixed_loads)
                for fid, col in incumbent.items():
                    if best_tracker.can_accept(col):
                        best_tracker.set_flight(fid, col)
                for fid, obs_res in obs_results:
                    for pcol in obs_res.primary_columns:
                        if (
                            pcol is not None
                            and pcol in seen
                            and best_tracker.can_accept(pcol, ignore_flight=fid)
                        ):
                            cur = best_tracker._flight_column.get(fid)
                            if cur is None or pcol.delay_s < cur.delay_s - 1e-9:
                                best_tracker.set_flight(fid, pcol)
                if obs_results:
                    incumbent = _keep_incumbent(
                        master, incumbent, master.complete_selection(best_tracker.columns()),
                    )
                dr_gain_bound_searches = sum(
                    obs_res.reason == "gain_bound" for _, obs_res in obs_results
                )
                dr_capped_searches = sum(
                    not obs_res.complete and obs_res.reason != "gain_bound"
                    for _, obs_res in obs_results
                )
                flight_pricing = [
                    {
                        "flight_id": fid,
                        "task_s": obs_res.wall_s,
                        "expanded": obs_res.expanded,
                        "generated": obs_res.generated,
                        "complete": obs_res.complete,
                        "reason": obs_res.reason,
                    }
                    for fid, obs_res in obs_results
                ]
                lp_current = added == 0
                if added > 0:
                    prev_no_proposal_gain_stop = None
                history.append({
                    "iteration": iteration,
                    "pricing_mode": params.zeta_pricing_mode,
                    "lp_objective": None,
                    "dual_selection": dual_selection,
                    "dual_selection_status": dual_selection_status,
                    "dual_selection_s": dual_selection_s,
                    "dual_objective": math.nan,
                    "raw_upper_bound": None,
                    "upper_bound": global_upper,
                    "lp_cost": None,
                    "global_cost_lower_bound": len(flight_ids) * params.M - global_upper,
                    "pricing_s": sweep_s,
                    "new_columns": added,
                    "extra_columns": 0,
                    "detour_ladder_columns": 0,
                    "gain_stop": round_gain_stop,
                    "max_reduced_cost_upper_bound": 0.0,
                    "pricing_complete": False,
                    "lp_gap": math.inf,
                    "lp_gap_cost": math.inf,
                    "lp_gap_revenue": math.inf,
                    "gap_metric": params.gap_metric,
                    "early_return_searches": 0,
                    "no_improvement_searches": sum(
                        obs_res.reason == "no_improvement" for _, obs_res in obs_results
                    ),
                    "merge_allowance_searches": 0,
                    "gain_bound_searches": dr_gain_bound_searches,
                    "capped_searches": dr_capped_searches,
                    "max_search_generated": max(
                        (obs_res.generated for _, obs_res in obs_results), default=0
                    ),
                    "search_statuses": {fid: obs_res.reason for fid, obs_res in obs_results},
                    "flight_pricing": flight_pricing,
                    "sweep_failure": sweep_failure,
                    "history_pruned": 0,
                    "history_expired_rows": 0,
                    "history_comparisons": 0,
                    "bound_build_s": 0.0,
                    "bound_table_states": 0,
                    "bound_lookups": 0,
                    "bound_pruned": 0,
                    "queued_destination_checks": 0,
                    "queued_destination_check_s": 0.0,
                    "endpoint_dp_checks": 0,
                    "endpoint_dp_stops": 0,
                    "endpoint_dp_handoffs": 0,
                    "endpoint_dp_s": 0.0,
                    "cg_obstacle_wall_s": 0.0,
                    "cg_obstacle_task_s": sum(obs_res.wall_s for _, obs_res in obs_results),
                    "cg_obstacle_preparation_s": preparation_s,
                    "cg_obstacle_selected": 0,
                    "cg_obstacle_flights": 0,
                    "cg_obstacle_views": 0,
                    "cg_obstacle_columns": 0,
                    "cg_obstacle_expanded": 0,
                    "cg_obstacle_failure": None,
                    "dr_spatial_satisfied": spatial_plan.n_satisfied,
                    "dr_spatial_unassigned": spatial_plan.n_unassigned,
                    "dr_spatial_delayed_zero_tax": spatial_plan.n_delayed_zero_tax,
                    "dr_spatial_taxed_only": spatial_plan.n_taxed_only,
                    "dr_spatial_delayed_and_taxed": spatial_plan.n_delayed_and_taxed,
                    "dr_spatial_taxed_uncontested_skipped": spatial_plan.n_taxed_uncontested_skipped,
                    "dr_spatial_flights": len(spatial_plan.specs),
                    "dr_spatial_views": sum(len(v) for v in spatial_plan.specs.values()),
                    "dr_spatial_preparation_s": preparation_s,
                    **step_dr_meta,
                })
                if sweep_failure is not None:
                    termination = "pricing_" + sweep_failure
                    break
                if added == 0:
                    if round_gain_stop > params.zeta_pricing_gain_stop and dr_gain_bound_searches > 0:
                        prev_no_proposal_gain_stop = round_gain_stop
                        continue
                    termination = "no_improving_columns"
                    break
                continue
            if not lp_current:
                lp_started = time.monotonic()
                if is_dr_pricing:
                    try:
                        (
                            incumbent,
                            duals,
                            flight_duals,
                            dual_objective,
                            x,
                            round_w_hat,
                            round_dr_meta,
                            step_dr_cuts,
                        ) = _run_day_raghavan_pricing_step(
                            master,
                            incumbent,
                            flight_ids,
                            params,
                            pricing_deadline,
                            initial_cuts=persisted_dr_cuts,
                            seed=cfg.seed,
                        )
                    except BackendTimeout:
                        termination = "dr_time_limit"
                        lp_s += time.monotonic() - lp_started
                        break
                    if params.zeta_dr_persist_cuts:
                        persisted_dr_cuts = step_dr_cuts
                    lp_current = True
                    dual_selection = "day_raghavan"
                    dual_selection_status = round_dr_meta["dr_termination_reason"]
                    dual_selection_s = 0.0
                    dr_ip_s += round_dr_meta["dr_ip_s"]
                    dr_ccg_s += round_dr_meta["dr_ccg_s"]
                    dr_sep_lp_s += round_dr_meta["dr_sep_lp_s"]
                    dr_rounds_total += round_dr_meta["dr_rounds"]
                    dr_upgrades_total += round_dr_meta["dr_schedule_upgrades"]
                    step_dr_meta = round_dr_meta
                    lp_s += time.monotonic() - lp_started
                else:
                    master.materialize_bindable_rows()
                    master.backend.time_limit_s = max(1e-6, pricing_deadline - time.monotonic())
                    try:
                        lp_objective, duals, x = master.solve_lp()
                    except BackendTimeout:
                        termination = "lp_time_limit"
                        lp_s += time.monotonic() - lp_started
                        break
                    lp_current = True
                    if dual_rule:
                        # Zeta materializes all bindable rows before solving. This ordinary LP is
                        # already the final-pool LP if no further column is inserted.
                        real_dual_lp = BackendLpResult(lp_objective, master.flight_duals, duals, x)
                    chosen_duals = _select_pricing_duals(
                        master, dual_rule, lp_objective, duals, pricing_deadline,
                    )
                    duals, flight_duals = chosen_duals.row_duals, chosen_duals.flight_duals
                    dual_objective = chosen_duals.dual_objective
                    dual_selection, dual_selection_status = (
                        chosen_duals.selection,
                        chosen_duals.status,
                    )
                    dual_selection_s = chosen_duals.elapsed_s
                    dual_selection_fallbacks += int(chosen_duals.fell_back)
                    step_dr_meta = {}
                    lp_s += time.monotonic() - lp_started
                    if params.zeta_rounding_mode == "legacy":
                        last_legacy_selection = master.round_heuristic(x, rng)
                        incumbent = _keep_incumbent(master, incumbent, last_legacy_selection)
            else:
                dual_selection_s = 0.0
                step_dr_meta = (
                    {
                        **round_dr_meta,
                        "dr_ip_s": 0.0,
                        "dr_ccg_s": 0.0,
                        "dr_sep_lp_s": 0.0,
                        "dr_rounds": 0,
                        "dr_schedule_upgrades": 0,
                    }
                    if is_dr_pricing
                    else {}
                )
            anchor_objective = round_w_hat if is_dr_pricing else lp_objective
            assert anchor_objective is not None
            round_gain_stop = _round_gain_stop(params, iteration)
            if (
                prev_no_proposal_gain_stop is not None
                and round_gain_stop >= prev_no_proposal_gain_stop
            ):
                round_gain_stop = params.zeta_pricing_gain_stop
            step_params = (
                params
                if round_gain_stop == params.zeta_pricing_gain_stop
                else replace(params, zeta_pricing_gain_stop=round_gain_stop)
            )
            bounds: list[float] = []
            statuses: dict[int, str] = {}
            sweep_complete = len(graphs) + len(infeasible) == len(flight_ids)
            plan = None
            prefetched = None
            prefetched_failure: str | None = None
            preparation_s = 0.0
            serial_obs_s = 0.0
            if params.zeta_obstacle_mode == "br" and params.zeta_br_overlap and can_run_obstacles:
                started_plan = time.monotonic()
                plan = build_cg_obstacle_specs(
                    master, x, graphs, row_index, fixed_loads, pool_by_flight, params,
                )
                preparation_s = time.monotonic() - started_plan
            sweep_started = time.monotonic()
            sweep_failure = None
            flight_pricing: list[dict[str, Any]] = []
            if workers is not None:
                sweep = workers.run_sweep(
                    duals, flight_duals, pool_by_flight, forbidden, pricing_deadline,
                    gain_stop=round_gain_stop,
                    obstacle_specs=plan.specs if plan else None,
                    obstacle_base=plan.base_forbidden if plan else frozenset(),
                )
                if plan is not None:
                    prefetched = sweep.obstacle_results
                results = sweep.results
                flight_pricing = list(sweep.flight_records)
                sweep_failure = sweep.termination_reason
                sweep_complete = sweep_complete and sweep.complete
            else:
                serial_results = []
                for flight_id, graph in graphs.items():
                    if time.monotonic() >= pricing_deadline:
                        sweep_complete = False
                        sweep_failure = "deadline"
                        break
                    task_started = time.monotonic()
                    result = price_zeta(
                        graph,
                        duals,
                        flight_duals[flight_id],
                        step_params,
                        known_columns=pool_by_flight[flight_id],
                        forbidden_rows=forbidden,
                        deadline=pricing_deadline,
                    )
                    serial_results.append((flight_id, result))
                    flight_pricing.append({
                        "flight_id": flight_id, "worker": None, "pid": os.getpid(),
                        "task_s": time.monotonic() - task_started,
                        "expanded": result.expanded, "generated": result.generated,
                        "complete": result.complete, "reason": result.reason,
                        "history_pruned": result.history_pruned,
                        "history_expired_rows": result.history_expired_rows,
                        "history_comparisons": result.history_comparisons,
                        "bound_build_s": result.bound_build_s,
                        "bound_table_states": result.bound_table_states,
                        "bound_lookups": result.bound_lookups,
                        "bound_pruned": result.bound_pruned,
                        "queued_destination_checks": result.queued_destination_checks,
                        "queued_destination_check_s": result.queued_destination_check_s,
                        "endpoint_dp_checks": result.endpoint_dp_checks,
                        "endpoint_dp_stops": result.endpoint_dp_stops,
                        "endpoint_dp_handoffs": result.endpoint_dp_handoffs,
                        "endpoint_dp_s": result.endpoint_dp_s,
                    })
                    if result.reason == "deadline":
                        sweep_failure = "deadline"
                        break
                results = tuple(serial_results)
            priced = len(results)
            gain_bound_searches = capped_searches = 0
            for flight_id, result in results:
                bounds.append(float(result.upper_bound))
                statuses[flight_id] = result.reason
                sweep_complete = sweep_complete and _settled(result, params.epsilon)
                total_expanded += result.expanded
                total_generated += result.generated
                edge_evaluations += result.edge_evaluations
                successor_pops += result.successor_pops
                history_pruned += result.history_pruned
                history_expired_rows += result.history_expired_rows
                history_comparisons += result.history_comparisons
                equivalent_histories_merged += result.equivalent_histories_merged
                shorter_histories_merged += result.shorter_histories_merged
                max_merge_error_bound = max(max_merge_error_bound, result.merge_error_bound)
                lattice_bound_calls += result.lattice_bound_calls
                bound_build_s += result.bound_build_s
                bound_lookups += result.bound_lookups
                bound_pruned += result.bound_pruned
                early_return_searches += int(result.reason == "improving_column")
                no_improvement_searches += int(result.reason == "no_improvement")
                merge_allowance_searches += int(result.reason == "merge_uncertainty")
                if result.reason == "gain_bound":
                    gain_bound_searches += 1
                elif result.reason != "improving_column" and not _settled(result, params.epsilon):
                    capped_searches += 1
            proposals, extra_added, ladder_added = _collect_priced_proposals(
                results,
                graphs,
                model,
                duals,
                flight_duals,
                params,
                forbidden,
                seen,
                is_real_pool=is_real_pool,
            )
            extra_routes_total += extra_added
            ladder_columns_total += ladder_added
            sweep_s = time.monotonic() - sweep_started
            pricing_s += sweep_s
            if (
                workers is None
                and plan is not None
                and sweep_failure is None
                and not (sweep_complete and not proposals)
            ):
                # Match workers' frozen column prefixes before inserting any dual proposals,
                # while skipping unused obstacle searches when dual pricing already converged.
                serial_obs_started = time.monotonic()
                prefetched, prefetched_failure = _spatial_diversity_mod._run_obstacle_dispatch(
                    plan.specs, plan.base_forbidden, forbidden, graphs, pool_by_flight,
                    params, None, pricing_deadline,
                )
                serial_obs_s = time.monotonic() - serial_obs_started
            all_priced = priced == len(graphs) and len(graphs) + len(infeasible) == len(flight_ids)
            raw_upper_bound = None
            if (all_priced and math.isfinite(dual_objective)
                    and all(not math.isnan(value) and value != math.inf for value in bounds)):
                raw_upper_bound = dual_objective + math.fsum(max(0.0, value) for value in bounds)
                global_upper = min(global_upper, max(anchor_objective, raw_upper_bound))
                pricing_bound_certified = True
            insert_started = time.monotonic()
            if proposals:
                master.add_columns(proposals)
                seen.update(proposals)
                for column in proposals:
                    pool_by_flight[column.flight_id].append(column)
            insertion_s += time.monotonic() - insert_started
            lp_current = not proposals
            if proposals:
                real_dual_lp = None
                prev_no_proposal_gain_stop = None
            # Use the same scales and selected metric as DP, preserving incomplete-search bounds.
            iter_lp_gaps = lp_gap_stats(
                global_upper,
                anchor_objective,
                len(flight_ids) * params.M,
                gap_metric=params.gap_metric,
                certified=pricing_bound_certified,
            )
            lp_gap = iter_lp_gaps["lp_gap"]
            lp_gap_cost = iter_lp_gaps["lp_gap_cost"]
            lp_gap_revenue = iter_lp_gaps["lp_gap_revenue"]
            history_entry = {
                "iteration": iteration,
                "pricing_mode": params.zeta_pricing_mode,
                "lp_objective": lp_objective,
                "dual_selection": dual_selection,
                "dual_selection_status": dual_selection_status,
                "dual_selection_s": dual_selection_s,
                "dual_objective": dual_objective,
                "raw_upper_bound": raw_upper_bound,
                "upper_bound": global_upper,
                "lp_cost": (
                    None if lp_objective is None else len(flight_ids) * params.M - lp_objective
                ),
                "global_cost_lower_bound": len(flight_ids) * params.M - global_upper,
                "pricing_s": sweep_s,
                "new_columns": len(proposals),
                "extra_columns": extra_added,
                "detour_ladder_columns": ladder_added,
                "gain_stop": round_gain_stop,
                "max_reduced_cost_upper_bound": max(bounds, default=0.0),
                "pricing_complete": sweep_complete,
                "lp_gap": lp_gap,
                "lp_gap_cost": lp_gap_cost,
                "lp_gap_revenue": lp_gap_revenue,
                "gap_metric": params.gap_metric,
                "early_return_searches": sum(result.reason == "improving_column"
                                             for _, result in results),
                "no_improvement_searches": sum(result.reason == "no_improvement"
                                               for _, result in results),
                "merge_allowance_searches": sum(result.reason == "merge_uncertainty"
                                                for _, result in results),
                "gain_bound_searches": gain_bound_searches,
                "capped_searches": capped_searches,
                "max_search_generated": max((result.generated for _, result in results), default=0),
                "search_statuses": statuses,
                "flight_pricing": flight_pricing,
                "sweep_failure": sweep_failure,
                "history_pruned": sum(result.history_pruned for _, result in results),
                "history_expired_rows": sum(result.history_expired_rows for _, result in results),
                "history_comparisons": sum(result.history_comparisons for _, result in results),
                "bound_build_s": sum(result.bound_build_s for _, result in results),
                "bound_table_states": sum(result.bound_table_states for _, result in results),
                "bound_lookups": sum(result.bound_lookups for _, result in results),
                "bound_pruned": sum(result.bound_pruned for _, result in results),
                "queued_destination_checks": sum(result.queued_destination_checks for _, result in results),
                "queued_destination_check_s": sum(result.queued_destination_check_s for _, result in results),
                "endpoint_dp_checks": sum(result.endpoint_dp_checks for _, result in results),
                "endpoint_dp_stops": sum(result.endpoint_dp_stops for _, result in results),
                "endpoint_dp_handoffs": sum(result.endpoint_dp_handoffs for _, result in results),
                "endpoint_dp_s": sum(result.endpoint_dp_s for _, result in results),
                "cg_obstacle_wall_s": 0.0,
                "cg_obstacle_task_s": 0.0,
                "cg_obstacle_preparation_s": preparation_s,
                "cg_obstacle_selected": 0,
                "cg_obstacle_flights": 0,
                "cg_obstacle_views": 0,
                "cg_obstacle_columns": 0,
                "cg_obstacle_expanded": 0,
                "cg_obstacle_failure": None,
                **step_dr_meta,
            }
            history.append(history_entry)
            if sweep_failure is not None:
                termination = "pricing_" + sweep_failure
                break
            if sweep_complete and not proposals:
                # A settled search's bound may exceed epsilon only by its own merge allowance.
                if max((float(result.upper_bound)
                        - (result.merge_error_bound if result.reason == "merge_uncertainty" else 0.0)
                        for _, result in results), default=0.0) > params.epsilon + 1e-7:
                    raise RuntimeError("complete pricing stalled with an improving upper bound")
                complete = True
                termination = "converged"
                break
            obs_added = 0
            if params.zeta_obstacle_mode != "off" and can_run_obstacles:
                if prefetched is None and time.monotonic() >= pricing_deadline:
                    if plan is not None:
                        incumbent = _keep_incumbent(
                            master, incumbent, master.complete_selection(plan.base_cols),
                        )
                        history_entry["cg_obstacle_wall_s"] = preparation_s
                        history_entry["cg_obstacle_failure"] = "deadline"
                        cg_obstacle_wall_s += preparation_s
                    termination = "time_limit"
                    break
                obs_added, obs_cand, obs_round_stats = run_cg_obstacle_round(
                    master=master,
                    x=x,
                    graphs=graphs,
                    row_index=row_index,
                    fixed_loads=fixed_loads,
                    forbidden=forbidden,
                    pool_by_flight=pool_by_flight,
                    seen=seen,
                    params=params,
                    workers=workers,
                    pricing_deadline=pricing_deadline,
                    is_real_pool=is_real_pool,
                    plan=plan,
                    prefetched=prefetched,
                    prefetched_failure=prefetched_failure,
                    preparation_s=preparation_s + serial_obs_s,
                )
                incumbent = _keep_incumbent(master, incumbent, obs_cand)
                history_entry.update(obs_round_stats)
                cg_obstacle_wall_s += obs_round_stats["cg_obstacle_wall_s"]
                cg_obstacle_columns_total += obs_added
                cg_obstacle_expanded_total += obs_round_stats["cg_obstacle_expanded"]
                if obs_added > 0:
                    end = len(master._columns)
                    obstacle_ranges.append((len(history) - 1, end - obs_added, end))
                    lp_current = False
                    real_dual_lp = None
                    prev_no_proposal_gain_stop = None
                obs_failure = obs_round_stats.get("cg_obstacle_failure")
                if obs_failure is not None:
                    termination = (
                        "time_limit" if obs_failure == "deadline" else "obstacle_" + obs_failure
                    )
                    break
            if lp_gap <= params.lp_gap and (iteration >= params.min_iterations or not proposals):
                termination = "lp_gap"
                break
            if not sweep_complete and not proposals and obs_added == 0:
                if round_gain_stop > params.zeta_pricing_gain_stop and gain_bound_searches > 0:
                    prev_no_proposal_gain_stop = round_gain_stop
                    continue
                termination = "pricing_limit"
                break
            # Useful incomplete proposals can change the duals, but cannot prove convergence.
    finally:
        if workers is not None:
            workers.close()
    heap.freeze()
    if real_dual_lp is not None:
        # select_duals installs pricing duals on the master. Expose its ordinary final
        # LP consistently whether this pool needed a fresh LP or kept its last one.
        master.last_row_duals = dict(real_dual_lp.row_duals)
        master.last_flight_duals = dict(real_dual_lp.flight_duals)
    if not (is_dr_pricing or is_dr_spatial) and not lp_current and time.monotonic() < pricing_deadline:
        lp_started = time.monotonic()
        master.materialize_bindable_rows()
        master.backend.time_limit_s = max(1e-6, pricing_deadline - time.monotonic())
        try:
            lp_objective, duals, x = master.solve_lp()
            lp_current = True
            if dual_rule:
                real_dual_lp = BackendLpResult(lp_objective, master.flight_duals, duals, x)
            last_legacy_selection = master.round_heuristic(x, rng)
            incumbent = _keep_incumbent(master, incumbent, last_legacy_selection)
        except BackendTimeout:
            pass
        lp_s += time.monotonic() - lp_started
    x_final = (
        x
        if lp_objective is not None and x.size == len(master.columns)
        else (
            np.pad(x, (0, len(master.columns) - x.size))
            if lp_objective is not None and 0 < x.size < len(master.columns)
            else None
        )
    )
    if last_legacy_selection is None and x_final is not None:
        last_legacy_selection = master.round_heuristic(x_final, rng)
        incumbent = _keep_incumbent(master, incumbent, last_legacy_selection)
    legacy_round_heuristic_cost = (
        None
        if last_legacy_selection is None
        else len(flight_ids) * params.M - master.objective_of(last_legacy_selection)
    )
    legacy_round_heuristic_served = (
        None if last_legacy_selection is None else len(last_legacy_selection)
    )
    legacy_best_incumbent_cost = len(flight_ids) * params.M - master.objective_of(incumbent)
    bc_heuristic_cost: float | None = None
    bc_heuristic_served: int | None = None
    bc_heuristic_swaps_1f: int | None = None
    bc_heuristic_swaps_2f: int | None = None
    bc_heuristic_unserved_repaired: int | None = None
    bc_heuristic_submip_repaired: int | None = None
    bc_heuristic_wall_s: float | None = None
    use_dr_bc_pre_ip = (
        params.zeta_rounding_mode == "bc"
        and params.zeta_final_mode == "ip"
        and x_final is None
        and (is_dr_pricing or is_dr_spatial)
        and params.zeta_dr_ip_mode != "mip"
        and len(master.columns) > 0
    )
    if params.zeta_rounding_mode == "bc" and (x_final is not None or use_dr_bc_pre_ip):
        ip_floor_s = max(0.8 * reserve, min(reserve, 0.5)) if params.ip_time_limit_s > 0.0 else 0.0
        bc_budget_s = (deadline - ip_floor_s) - time.monotonic()
        if bc_budget_s > 0.0:
            if x_final is not None:
                bc_weights = x_final
            else:
                master.set_heuristic(incumbent)
                bc_weights = master._warm_start
            bc_selection = master.bc_round_heuristic(
                bc_weights,
                np.random.default_rng(cfg.seed),
                deadline=_perf_counter() + bc_budget_s,
            )
            bc_stats = master.last_bc_round_stats
            bc_heuristic_cost = bc_stats.get("best_cost")
            bc_heuristic_served = bc_stats.get("served")
            bc_heuristic_swaps_1f = bc_stats.get("swaps_1f")
            bc_heuristic_swaps_2f = bc_stats.get("swaps_2f")
            bc_heuristic_unserved_repaired = bc_stats.get("unserved_repaired")
            bc_heuristic_submip_repaired = bc_stats.get("submip_repaired")
            bc_heuristic_wall_s = bc_stats.get("wall_s")
            incumbent = _keep_incumbent(master, incumbent, bc_selection)
    pre_ip_incumbent_cost = len(flight_ids) * params.M - master.objective_of(incumbent)
    final_started = time.monotonic()
    total_benefit = len(flight_ids) * params.M
    final_ip_s = 0.0
    bool_res: Any = None
    lp_cost_for_ls = (
        total_benefit - lp_objective
        if (lp_current and lp_objective is not None)
        else None
    )
    if (
        params.zeta_final_mode
        in ("boolean_ls", "boolean_ip", "boolean_lex_ip", "boolean_lex_lazy_ip")
        and time.monotonic() < deadline
    ):
        from .boolean_local import solve_boolean_local

        ls_rem = max(0.0, min(params.zeta_local_search_time_limit_s, deadline - time.monotonic()))
        if params.zeta_final_mode == "boolean_ls":
            if ls_rem > 0.0:
                bool_res = solve_boolean_local(
                    master,
                    incumbent,
                    x_final,
                    lp_cost=lp_cost_for_ls,
                    budget_s=ls_rem,
                    run_local_search=True,
                    seed=cfg.seed,
                )
                incumbent = _keep_incumbent(master, incumbent, bool_res.selection)
                master.last_ip_status = (
                    f"boolean_ls:{bool_res.boolean_status}:{bool_res.local_search_stop_reason}"
                )
                master.last_ip_optimal = bool(
                    lp_cost_for_ls is not None
                    and bool_res.served == len(flight_ids)
                    and bool_res.objective_cost <= lp_cost_for_ls + 1e-6
                )
                master.last_ip_setup_s = bool_res.setup_s
                master.last_ip_trajectory = tuple(
                    (float(t), float(len(flight_ids) * params.M - c))
                    for t, c in bool_res.trajectory
                )
                master.last_ip_bound = None
        elif params.zeta_final_mode in ("boolean_lex_ip", "boolean_lex_lazy_ip"):
            if ls_rem > 0.0:
                bool_res = solve_boolean_local(
                    master,
                    incumbent,
                    x_final,
                    lp_cost=lp_cost_for_ls,
                    budget_s=ls_rem,
                    run_local_search=True,
                    seed=cfg.seed,
                )
                incumbent = _keep_incumbent(master, incumbent, bool_res.selection)
                pre_ip_incumbent_cost = len(flight_ids) * params.M - master.objective_of(incumbent)
        else:
            bool_budget = (
                min(20.0, ls_rem)
                if ls_rem > 0.0
                else min(20.0, max(0.0, deadline - time.monotonic()))
            )
            if bool_budget > 0.0:
                bool_res = solve_boolean_local(
                    master,
                    incumbent,
                    x_final,
                    lp_cost=lp_cost_for_ls,
                    budget_s=bool_budget,
                    run_local_search=False,
                    seed=cfg.seed,
                )
                incumbent = _keep_incumbent(master, incumbent, bool_res.selection)
                pre_ip_incumbent_cost = len(flight_ids) * params.M - master.objective_of(incumbent)
    final_ip_threads: int | None = None
    if params.zeta_final_mode in ("ip", "boolean_ip", "boolean_lex_ip", "boolean_lex_lazy_ip"):
        ip_started = time.monotonic()
        master.backend.time_limit_s = params.time_limit_s
        total_benefit = len(flight_ids) * params.M
        master.backend.ip_gap = native_backend_ip_gap(
            params.ip_gap, pre_ip_incumbent_cost, total_benefit
        )
        final_ip_threads = gurobi_final_ip_threads()
        if (is_dr_pricing or is_dr_spatial) and lp_current and bool(master.last_ip_optimal):
            master.set_heuristic(incumbent)
        elif time.monotonic() < deadline:
            if params.zeta_final_mode == "boolean_lex_lazy_ip":
                n_pool_cols = len(master.columns)
                dr_cut_cols = {
                    int(c)
                    for cut in persisted_dr_cuts
                    for c in (*getattr(cut, "mover_col_indices", ()), *getattr(cut, "coalition_col_indices", ()))
                    if 0 <= int(c) < n_pool_cols
                }
                incumbent = master.solve_ip_lazy_lexicographic(
                    incumbent,
                    deadline=deadline,
                    budget_s=params.ip_time_limit_s,
                    active_col_indices=dr_cut_cols,
                    threads=final_ip_threads,
                )
            else:
                prev_threads: int | None = None
                if master.backend_name == "gurobi":
                    model_bg = getattr(master.backend, "_model", None)
                    raw_t = getattr(getattr(model_bg, "Params", None), "Threads", None)
                    if isinstance(raw_t, int) and not isinstance(raw_t, bool):
                        prev_threads = raw_t
                        model_bg.Params.Threads = final_ip_threads  # type: ignore[union-attr]
                try:
                    incumbent = master.solve_ip(
                        incumbent,
                        deadline=deadline,
                        budget_s=params.ip_time_limit_s,
                        eager=True,
                        lexicographic=(
                            params.zeta_final_mode == "boolean_lex_ip"
                            or params.zeta_dr_ip_mode in {"bc_final_lex", "lex_mip", "bc_lex_mip"}
                        ),
                    )
                finally:
                    if prev_threads is not None:
                        master.backend._model.Params.Threads = prev_threads  # type: ignore[attr-defined]
        final_ip_s = time.monotonic() - ip_started
    final_opt_wall_s = time.monotonic() - final_started
    pre_post_dr_cost = len(flight_ids) * params.M - master.objective_of(incumbent)
    pre_post_dr_served = len(incumbent)
    post_dr_res: Any = None
    post_dr_wall_s = 0.0
    post_dr_persisted_in = 0
    if params.zeta_post_dr_reference != "off" and len(master.columns) > 0:
        post_dr_budget = min(params.zeta_post_dr_time_limit_s, max(0.0, deadline - time.monotonic()))
        if post_dr_budget > 0.05:
            from .day_raghavan import compute_day_raghavan_prices
            from .drift_pricing import extract_rmp_matrix, resolve_selection_indices

            post_dr_started = time.monotonic()
            post_rmp = extract_rmp_matrix(
                master,
                materialize_bindable=True,
                sync_backend=False,
                include_row_keys=False,
            )
            post_sel = resolve_selection_indices(master, incumbent)
            post_dr_persisted_in = len(persisted_dr_cuts) if params.zeta_dr_persist_cuts else 0
            post_dr_res = compute_day_raghavan_prices(
                post_rmp,
                post_sel,
                reference=params.zeta_post_dr_reference,
                baseline_ip_optimal=bool(master.last_ip_optimal),
                on_better_schedule=params.zeta_post_dr_on_better_schedule,
                max_iters=800,
                time_limit_s=post_dr_budget,
                sep_time_limit_s=min(4.5, max(0.5, 0.1 * post_dr_budget)),
                cert_sep_time_limit_s=min(15.0, max(0.5, 0.25 * post_dr_budget)),
                vcg_per_flight_time_limit_s=15.0,
                backend="gurobi" if master.backend_name == "gurobi" else "scipy",
                initial_cuts=(
                    persisted_dr_cuts
                    if (params.zeta_dr_persist_cuts and persisted_dr_cuts)
                    else None
                ),
            )
            post_dr_wall_s = time.monotonic() - post_dr_started
            if post_dr_res.schedule_upgrades > 0:
                upgraded_sel = {
                    master._columns[c].flight_id: master._columns[c]
                    for c in post_dr_res.selected_col_indices
                }
                prev_obj = master.objective_of(incumbent)
                incumbent = _keep_incumbent(master, incumbent, upgraded_sel)
                master.set_heuristic(incumbent)
                if master.objective_of(incumbent) > prev_obj + 1e-9:
                    master.last_ip_optimal = False
                    master.last_ip_objective = master.objective_of(incumbent)
    audit_started = time.monotonic()
    if not master.is_claim_feasible(incumbent):
        raise RuntimeError("selected Zeta schedule overloads a reservation row")
    intents = {flight_id: graphs[flight_id].intent(column) for flight_id, column in incumbent.items()}
    if any(not intent.accepted for intent in intents.values()):
        raise RuntimeError("selected Zeta route failed final translation")
    conflict = find_interflight_conflict(list(intents.values()), cfg, catalog.entries)
    if conflict is not None:
        raise RuntimeError(f"selected Zeta reservations collide: {conflict}")
    audit_s = time.monotonic() - audit_started
    real_dual_lp_status = "solved" if real_dual_lp is not None else "not_run"
    real_dual_lp_s = 0.0
    if dual_rule and real_dual_lp is None and lp_objective is not None:
        # The pool grew and its refresh missed the pricing deadline. Only spend time
        # left after the final IP and audit on the diagnostic LP.
        diagnostic_started = time.monotonic()
        real_dual_lp, real_dual_lp_status = _real_dual_lp(master, deadline)
        real_dual_lp_s = time.monotonic() - diagnostic_started
        if real_dual_lp is not None:
            lp_objective = real_dual_lp.objective
    cost = len(flight_ids) * params.M - master.objective_of(incumbent)
    for index, start_col, end_col in obstacle_ranges:
        history[index]["cg_obstacle_selected"] = sum(
            incumbent.get(col.flight_id) == col for col in master._columns[start_col:end_col]
        )
    lower = max(0.0, len(flight_ids) * params.M - global_upper)
    if lower > cost + 1e-5:
        raise RuntimeError("global pricing bound exceeds the feasible schedule cost")
    ip_bound = master.last_ip_bound
    ip_cost_lower = (
        None if ip_bound is None or not math.isfinite(ip_bound)
        else len(flight_ids) * params.M - ip_bound
    )
    restricted_ip_gap_fields = restricted_ip_gap_stats(
        ip_bound,
        master.objective_of(incumbent),
        total_benefit,
        gap_metric=params.gap_metric,
    )
    stats: dict[str, Any] = {
        "termination_reason": termination,
        "pricing_search_complete": complete,
        "pricing_bound_certified": pricing_bound_certified,
        "dual_rule": dual_rule,
        "dual_selection_fallbacks": dual_selection_fallbacks,
        "real_dual_lp_status": real_dual_lp_status,
        "real_dual_lp_s": real_dual_lp_s,
        "real_dual_lp_objective": None if real_dual_lp is None else real_dual_lp.objective,
        "lp_objective": lp_objective,
        "upper_bound": global_upper,
        "global_bound_valid": True,
        "global_cost_lower_bound": lower,
        **lp_gap_stats(
            global_upper,
            lp_objective,
            total_benefit,
            gap_metric=params.gap_metric,
            certified=pricing_bound_certified,
        ),
        **integer_gap_stats(
            global_upper,
            master.objective_of(incumbent),
            total_benefit,
            gap_metric=params.gap_metric,
            ip_gap_threshold=params.ip_gap,
            certified=pricing_bound_certified,
        ),
        "gap_metric": params.gap_metric,
        "lp_cost": None if lp_objective is None else len(flight_ids) * params.M - lp_objective,
        "objective_cost": cost,
        "served": len(incumbent),
        "denied": len(flight_ids) - len(incumbent),
        "iterations": len(history),
        "columns": len(master.columns),
        "seed_columns": seed_count,
        "new_spatial_routes": len(
            {_cached_spatial_key(column) for column in master.columns} - seed_spatial_keys
        ),
        "selected_new_spatial_routes": sum(
            _cached_spatial_key(column) not in seed_spatial_keys for column in incumbent.values()
        ),
        "unique_rows": (
            len(master._csr_row_caps)
            if hasattr(master, "_csr_row_caps")
            else len({row for column in master.columns for row in column.claims})
        ),
        "nonzeros": (
            int(master._csr_nnz)
            if hasattr(master, "_csr_nnz")
            else sum(len(column.claims) for column in master.columns)
        ),
        "search_expanded": total_expanded,
        "search_generated": total_generated,
        "edge_evaluations": edge_evaluations,
        "successor_pops": successor_pops,
        "history_pruned": history_pruned,
        "equivalent_histories_merged": equivalent_histories_merged,
        "shorter_histories_merged": shorter_histories_merged,
        "max_merge_error_bound": max_merge_error_bound,
        "lattice_bound_calls": lattice_bound_calls,
        "history_expired_rows": history_expired_rows,
        "history_comparisons": history_comparisons,
        "bound_build_s": bound_build_s,
        "bound_lookups": bound_lookups,
        "bound_pruned": bound_pruned,
        "queued_destination_checks": sum(row["queued_destination_checks"] for row in history),
        "queued_destination_check_s": sum(row["queued_destination_check_s"] for row in history),
        "endpoint_dp_checks": sum(row["endpoint_dp_checks"] for row in history),
        "endpoint_dp_stops": sum(row["endpoint_dp_stops"] for row in history),
        "endpoint_dp_handoffs": sum(row["endpoint_dp_handoffs"] for row in history),
        "endpoint_dp_s": sum(row["endpoint_dp_s"] for row in history),
        "zeta_pricing_gain_stop": params.zeta_pricing_gain_stop,
        "zeta_pricing_gain_stop_init": params.zeta_pricing_gain_stop_init,
        "zeta_pricing_gain_stop_decay": params.zeta_pricing_gain_stop_decay,
        "zeta_parallel_init": params.zeta_parallel_init,
        "zeta_obstacle_mode": params.zeta_obstacle_mode,
        "zeta_br_conflicts_only": params.zeta_br_conflicts_only,
        "zeta_br_overlap": params.zeta_br_overlap,
        "zeta_compact_obstacles": params.zeta_compact_obstacles,
        "zeta_pricing_mode": params.zeta_pricing_mode,
        "zeta_dr_ip_time_limit_s": params.zeta_dr_ip_time_limit_s,
        "zeta_dr_ip_mode": params.zeta_dr_ip_mode,
        "zeta_dr_time_limit_s": params.zeta_dr_time_limit_s,
        "zeta_dr_max_iters": params.zeta_dr_max_iters,
        "dr_ip_wall_s": dr_ip_s,
        "dr_ccg_wall_s": dr_ccg_s,
        "dr_sep_lp_wall_s": dr_sep_lp_s,
        "dr_rounds_total": dr_rounds_total,
        "dr_schedule_upgrades_total": dr_upgrades_total,
        "cg_obstacle_wall_s": cg_obstacle_wall_s,
        "cg_obstacle_columns": cg_obstacle_columns_total,
        "cg_obstacle_expanded": cg_obstacle_expanded_total,
        **init_stats,
        "zeta_detour_ladder_steps": params.zeta_detour_ladder_steps,
        "columns_per_flight": params.columns_per_flight,
        "zeta_columns_per_flight": raw_zeta_cols_per_flight,
        "extra_columns": extra_routes_total,
        "detour_ladder_columns": ladder_columns_total,
        "zeta_rounding_mode": params.zeta_rounding_mode,
        "legacy_round_heuristic_cost": legacy_round_heuristic_cost,
        "legacy_round_heuristic_served": legacy_round_heuristic_served,
        "legacy_best_incumbent_cost": legacy_best_incumbent_cost,
        "bc_heuristic_cost": bc_heuristic_cost,
        "bc_heuristic_served": bc_heuristic_served,
        "bc_heuristic_swaps_1f": bc_heuristic_swaps_1f,
        "bc_heuristic_swaps_2f": bc_heuristic_swaps_2f,
        "bc_heuristic_unserved_repaired": bc_heuristic_unserved_repaired,
        "bc_heuristic_submip_repaired": bc_heuristic_submip_repaired,
        "bc_heuristic_wall_s": bc_heuristic_wall_s,
        "pre_ip_incumbent_cost": pre_ip_incumbent_cost,
        "gain_bound_searches": sum(row["gain_bound_searches"] for row in history),
        "capped_searches": sum(row["capped_searches"] for row in history),
        "search_label_cap": options.max_labels,
        "search_memory_bytes": params.zeta_search_memory_bytes,
        "merge_allowance_searches": merge_allowance_searches,
        "worker_graphs_released": 0 if workers is None else workers.graphs_released,
        "early_return_searches": early_return_searches,
        "no_improvement_searches": no_improvement_searches,
        "graph_infeasible": infeasible,
        "graph_build_wall_s": graph_s,
        "seed_wall_s": seed_s,
        "seed_complete": seed_complete,
        "seed_failure": seed_failure,
        "seed_flights_returned": len(seed_results),
        "seed_task_s": seed_task_s,
        "seed_pool_setup_s": seed_setup_s,
        "seed_flight_records": seed_records,
        "lp_wall_s": lp_s,
        "pricing_wall_s": pricing_s,
        "pricing_workers": 0 if workers is None else min(params.n_pricing_workers, len(graphs)),
        "pricing_worker_hosts": pool_host_counts(workers),
        "pricing_pool_setup_s": 0.0 if workers is None else workers.setup_s,
        "pricing_pool_close_s": 0.0 if workers is None else workers.close_s,
        "pricing_worker_peak_rss_bytes": {} if workers is None else workers.worker_peak_rss_bytes,
        "insertion_wall_s": insertion_s,
        "final_ip_wall_s": final_ip_s,
        "final_ip_threads": final_ip_threads,
        "final_ip_seeded_rows": master.last_ip_eager_rows,
        "final_ip_lazy_rows_added": master.last_ip_rounds,
        "zeta_final_mode": params.zeta_final_mode,
        "zeta_local_search_time_limit_s": params.zeta_local_search_time_limit_s,
        "final_opt_wall_s": final_opt_wall_s,
        "boolean_wall_s": 0.0 if bool_res is None else bool_res.boolean_wall_s,
        "boolean_search_s": 0.0 if bool_res is None else bool_res.boolean_search_s,
        "boolean_status": None if bool_res is None else bool_res.boolean_status,
        "boolean_served": None if bool_res is None else bool_res.boolean_served,
        "boolean_cost": None if bool_res is None else bool_res.boolean_cost,
        "boolean_conflicts": 0 if bool_res is None else bool_res.boolean_conflicts,
        "local_search_wall_s": 0.0 if bool_res is None else bool_res.local_search_wall_s,
        "local_search_batches": 0 if bool_res is None else bool_res.local_search_batches,
        "local_search_trials": 0 if bool_res is None else bool_res.local_search_trials,
        "local_search_stop_reason": None if bool_res is None else bool_res.local_search_stop_reason,
        "local_search_served": None if bool_res is None else bool_res.served,
        "local_search_cost": None if bool_res is None else bool_res.objective_cost,
        "pre_post_dr_cost": pre_post_dr_cost,
        "pre_post_dr_served": pre_post_dr_served,
        "post_dr_reference": params.zeta_post_dr_reference,
        "post_dr_on_better_schedule": params.zeta_post_dr_on_better_schedule,
        "post_dr_converged": None if post_dr_res is None else bool(post_dr_res.converged),
        "post_dr_termination_reason": (
            None if post_dr_res is None else post_dr_res.termination_reason
        ),
        "post_dr_rounds": 0 if post_dr_res is None else post_dr_res.rounds_run,
        "post_dr_persisted_cuts_in": post_dr_persisted_in,
        "post_dr_total_cuts": 0 if post_dr_res is None else len(post_dr_res.cuts),
        "post_dr_vcg_s": 0.0 if post_dr_res is None else post_dr_res.vcg_solve_s,
        "post_dr_ccg_s": 0.0 if post_dr_res is None else post_dr_res.ccg_solve_s,
        "post_dr_wall_s": post_dr_wall_s,
        "post_dr_core_revenue": (
            None if post_dr_res is None else post_dr_res.total_core_revenue
        ),
        "post_dr_reference_revenue": (
            None if post_dr_res is None else post_dr_res.total_reference_revenue
        ),
        "post_dr_epsilon": None if post_dr_res is None else post_dr_res.epsilon,
        "post_dr_certified_max_excess_ub": (
            None if post_dr_res is None else post_dr_res.certified_max_excess_ub
        ),
        "post_dr_final_incumbent_excess": (
            None if post_dr_res is None else post_dr_res.final_incumbent_excess
        ),
        "post_dr_schedule_upgrades": (
            0 if post_dr_res is None else post_dr_res.schedule_upgrades
        ),
        "post_dr_ir_ok": (
            None if post_dr_res is None else bool(post_dr_res.individual_rationality_ok)
        ),
        "post_dr_l2_dist_to_ref": (
            None if post_dr_res is None else post_dr_res.l2_dist_to_ref
        ),
        "post_dr_linf_dist_to_ref": (
            None if post_dr_res is None else post_dr_res.linf_dist_to_ref
        ),
        "audit_wall_s": audit_s,
        "elapsed_s": time.monotonic() - started,
        "ip_status": master.last_ip_status,
        "ip_optimal": master.last_ip_optimal,
        "ip_setup_s": master.last_ip_setup_s,
        "ip_trajectory": master.last_ip_trajectory,
        **restricted_ip_gap_fields,
        "restricted_ip_cost_lower_bound": ip_cost_lower,
        "collision_pair": conflict,
        "violated_rows": 0,
        "seed_rule": "all base-step lane-pair shortest variants; primary departure ladder",
        "timing_rule": ("nearest speed-feasible arrival grid; nominal fallback"
                        if options.arrival_snap_s else "nominal-speed horizontal segments"),
        "arrival_snap_s": options.arrival_snap_s,
        "speed_fraction": options.speed_fraction,
        "expire_history": options.expire_history,
        "history_dominance": options.history_dominance,
        "merge_equivalent_histories": options.merge_equivalent_histories,
        "merge_shorter_histories": options.merge_shorter_histories,
        "forward_cruise": options.forward_cruise,
        "turn_below_90": options.turn_below_90,
        "pricing_traversal": options.traversal,
        "native_state_index": options.native_state_index,
        "lattice_distance_bound": options.lattice_distance_bound,
        "hub_distance": options.hub_distance,
        "arrival_pruning": options.arrival_pruning,
        "arrival_pruning_after": options.arrival_pruning_after,
        "queue_destination_check": options.queue_destination_check,
        "endpoint_dp_check": options.endpoint_dp_check,
        "endpoint_dp_after": options.endpoint_dp_after,
        "endpoint_dp_table_handoff": options.endpoint_dp_table_handoff,
        "endpoint_dp_max_states": options.endpoint_dp_max_states,
        "early_return": options.early_return,
        "row_rule": "complete simulator box/cylinder coverage and terminal pad rows",
        "connection_radius_m": options.connection_radius_m,
        "connection_mode": options.connection_mode,
        "certificate_scope": (
            ("forward-only cruise; " if options.forward_cruise else "") +
            ("interior cruise turns strictly below 90 degrees; " if options.turn_below_90 else "") +
            ("configured connection graph union fixed supplied seed pool"
             if options.seed_validation_radius_m is not None else
             "full configured radius" if options.connection_mode == "full" else
             "restricted connection graph only")
        ),
        "seed_validation_radius_m": options.seed_validation_radius_m,
        "pricing_backend": options.backend,
        "compiled_loop": options.compiled_loop,
        "lazy_successors": options.lazy_successors and options.traversal != "forward_dp",
        "requested_lazy_successors": options.lazy_successors,
        "history": history,
    }
    return ZetaSolveResult(incumbent, intents, stats, master, real_dual_lp)
