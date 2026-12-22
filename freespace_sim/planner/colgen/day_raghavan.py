"""Base Day-Raghavan (2007) Core Constraint Generation with Day-Cramton (2012) quadratic payments.

Computes core-selecting (or minimum-least-core when ``x_hat`` is suboptimal) non-anonymous
payments ``p_f`` directly over an integer RMP allocation ``x_hat`` on fixed column pool
``R^{bar{tau}}``:

- Reference initialization at either RMP VCG prices (``reference="vcg"``) or zero
  (``reference="zero"``).
- Exact single-coalition separation MIP (Day & Raghavan 2007, Section 3) over bid-adjusted
  route values ``v_tilde_r = v_r - u_{f(r)}`` filtered strictly to ``v_tilde_r > active_col_tol``
  and bindable capacity rows (using LP-seeded single-tree ``cbLazy`` separation when bindable
  rows exceed ``lazy_row_threshold``).
- Two-stage Master payment problem (Day & Cramton 2012 quadratic core-selecting rule with
  least-core suboptimality guard): Stage 1 lexicographically minimizes ``epsilon`` then total
  revenue ``sum_{f in W} p_f``; Stage 2 minimizes ``0.5 * sum_{f in W} (p_f - p_f^ref)^2`` at
  fixed ``(epsilon*, mu*)``.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp, minimize
from scipy.sparse import csr_matrix, diags, vstack

from .drift_pricing import (
    RmpMatrix,
    _import_gurobi,
    _validate_selected_cols,
    compute_rmp_vcg_prices,
    extract_rmp_matrix,
    resolve_selection_indices,
)
from .master import BackendTimeout, RestrictedMaster, gurobi_threads
from .translate import Column

_VALID_REFERENCES = frozenset({"vcg", "zero"})
_VALID_BACKENDS = frozenset({"auto", "gurobi", "scipy", "highs"})
_VALID_ON_BETTER_SCHEDULE = frozenset({"keep", "upgrade"})
_FEAS_TOL = 1e-6


@dataclass(frozen=True, slots=True)
class CoreConstraintCut:
    """Single blocking-coalition core cut separated by Day-Raghavan CCG.

    Attributes
    ------------
    - round_idx (int): 1-based CCG iteration index that separated this cut.
    - coalition_flight_ids (tuple[int, ...]): sorted flight IDs ``C`` in the blocking coalition.
    - excluded_served_flight_ids (tuple[int, ...]): sorted served flights ``W \\ C`` on the cut LHS.
    - coalition_welfare (float): unadjusted welfare ``W(C) = sum_{r in x^(t)} v_r``.
    - retained_baseline_welfare (float): sum of baseline route values ``sum_{f in W intersect C} v_{r_hat_f}``.
    - rhs (float): right-hand side ``W(C) - sum_{f in W intersect C} v_{r_hat_f}`` of
      ``sum_{f in W \\ C} p_f + epsilon >= rhs``.
    - coalition_col_indices (tuple[int, ...]): sorted ``rmp`` column indices selected by the
      separating blocking coalition ``C``.
    """

    round_idx: int
    coalition_flight_ids: tuple[int, ...]
    excluded_served_flight_ids: tuple[int, ...]
    coalition_welfare: float
    retained_baseline_welfare: float
    rhs: float
    coalition_col_indices: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class DayRaghavanRoundRecord:
    """Per-round trace record for Base Day-Raghavan Core Constraint Generation.

    Attributes
    ------------
    - round_idx (int): 1-based CCG round number.
    - active_cols (int): count of columns with bid-adjusted value ``v_tilde > active_col_tol``.
    - bindable_rows (int): count of capacity rows claimed by strictly more than ``floor(B_s)``
      distinct active flights.
    - violation (float): incumbent excess above current ``epsilon``: ``excess_incumbent - eps_prev``.
    - excess_incumbent (float): ``ObjVal_sep - sum_{f in W} p_f^{(t)}``.
    - excess_ub (float): ``ObjBound_sep - sum_{f in W} p_f^{(t)}``.
    - mu (float): total payment ``sum_{f in W} p_f`` after this round (or current sum on termination).
    - epsilon (float): least-core slack ``epsilon`` after this round (or current ``epsilon`` on
      termination).
    - l2_dist_to_ref (float): Euclidean distance ``||p_W - p_W^ref||_2`` after this round.
    - sep_s (float): wall seconds spent filtering and solving separation in this round.
    - master_s (float): wall seconds spent in the two-stage master LP/QP in this round.
    - round_s (float): total wall seconds for this round.
    """

    round_idx: int
    active_cols: int
    bindable_rows: int
    violation: float
    excess_incumbent: float
    excess_ub: float
    mu: float
    epsilon: float
    l2_dist_to_ref: float
    sep_s: float
    master_s: float
    round_s: float


@dataclass(frozen=True, slots=True)
class FlightCorePriceRecord:
    """Per-flight Day-Raghavan + Day-Cramton core payment breakdown.

    Attributes
    ------------
    - flight_id (int): flight identifier.
    - assigned (bool): True iff ``x_hat`` serves this flight.
    - route_value (float): baseline route value ``v_{r_hat_f}`` if assigned else ``0.0``.
    - route_cost (float): baseline route cost ``M - v_{r_hat_f}`` if assigned else ``0.0``.
    - reference_price (float): reference payment ``p_f^ref`` (VCG lower bound or ``0.0``).
    - core_price (float): Day-Raghavan + Day-Cramton quadratic core price ``p_f^DR``.
    - recognized_surplus (float): ``u_f^DR = route_value - core_price`` if assigned else ``0.0``.
    - uplift_over_ref (float): signed difference ``core_price - reference_price``.
    """

    flight_id: int
    assigned: bool
    route_value: float
    route_cost: float
    reference_price: float
    core_price: float
    recognized_surplus: float
    uplift_over_ref: float


@dataclass(frozen=True, slots=True)
class DayRaghavanResult:
    """Cohort-wide Day-Raghavan CCG + Day-Cramton quadratic core pricing outcome.

    Attributes
    ------------
    - records (dict[int, FlightCorePriceRecord]): per-flight pricing records keyed by ``flight_id``.
    - reference_rule (str): ``"vcg"`` or ``"zero"``.
    - backend (str): ``"gurobi"`` or ``"scipy"``.
    - converged (bool): True iff separation certified ``ObjBound_sep - sum(p) <= epsilon + tol``.
    - termination_reason (str): ``"optimal"``, ``"max_iters"``, ``"time_limit"``, or
      ``"sep_time_limit_no_violated_cut"``.
    - rounds_run (int): number of CCG rounds recorded in ``trace``.
    - cuts (tuple[CoreConstraintCut, ...]): separated coalition cuts in generation order.
    - trace (tuple[DayRaghavanRoundRecord, ...]): per-round separation and master metrics.
    - baseline_welfare (float): ``w_hat = sum_{f in W} v_{r_hat_f}``.
    - total_cost_incl_denials (float): ``|F| * M - w_hat``.
    - total_reference_revenue (float): ``sum_{f in W} p_f^ref``.
    - total_core_revenue (float): ``sum_{f in W} p_f^DR``.
    - total_recognized_surplus (float): ``sum_{f in W} u_f^DR``.
    - epsilon (float): final least-core slack ``epsilon*`` (``0.0`` when ``x_hat`` is in 0-core).
    - certified_max_excess_ub (float): final separation upper bound ``ObjBound_sep - sum(p)``
      (``math.inf`` if ``max_iters == 0`` or timed out before certifying the final payment).
    - final_incumbent_excess (float): final separation incumbent ``ObjVal_sep - sum(p)``.
    - l2_dist_to_ref (float): ``||p_W^DR - p_W^ref||_2`` over served flights ``W``.
    - linf_dist_to_ref (float): ``||p_W^DR - p_W^ref||_inf`` over served flights ``W``.
    - individual_rationality_ok (bool): True iff ``0 <= p_f^DR <= v_{r_hat_f}`` for all served
      flights and ``p_f^DR == 0`` for all unassigned flights within numerical tolerance.
    - vcg_solve_s (float): wall seconds spent computing upfront VCG prices (``0.0`` if supplied
      or ``reference="zero"``).
    - ccg_solve_s (float): wall seconds spent in the CCG separation + master loop.
    - total_solve_s (float): total wall seconds for :func:`compute_day_raghavan_prices`.
    - selected_col_indices (tuple[int, ...]): final baseline column indices in ``rmp``
      (reflecting any dynamic schedule upgrades).
    - schedule_upgrades (int): number of times ``x_hat`` was upgraded during CCG.
    """

    records: dict[int, FlightCorePriceRecord]
    reference_rule: str
    backend: str
    converged: bool
    termination_reason: str
    rounds_run: int
    cuts: tuple[CoreConstraintCut, ...]
    trace: tuple[DayRaghavanRoundRecord, ...]
    baseline_welfare: float
    total_cost_incl_denials: float
    total_reference_revenue: float
    total_core_revenue: float
    total_recognized_surplus: float
    epsilon: float
    certified_max_excess_ub: float
    final_incumbent_excess: float
    l2_dist_to_ref: float
    linf_dist_to_ref: float
    individual_rationality_ok: bool
    vcg_solve_s: float
    ccg_solve_s: float
    total_solve_s: float
    selected_col_indices: tuple[int, ...] = ()
    schedule_upgrades: int = 0


@dataclass(frozen=True, slots=True)
class DayRaghavanSeparationLpResult:
    """Continuous Day-Raghavan Separation-LP duals, primal weights, and Lagrangian bound.

    Attributes
    ------------
    - status (str): ``"optimal"``, ``"trivial_zero_active"``, ``"suboptimal_projected"``, or
      ``"fallback_simplex"``.
    - backend (str): ``"gurobi"`` or ``"scipy"``.
    - active_cols (int): count of pool columns with ``v_tilde > active_col_tol``.
    - bindable_rows (int): count of bindable capacity rows over active columns.
    - primal_sep_objective (float): primal objective value of the active-column Separation LP.
    - dual_sep_objective (float): dual-feasible objective
      ``sum_f tilde_phi_f + sum_s B_s tilde_y_s`` after exact projection.
    - rmp_dual_objective (float): Lagrangian RMP upper bound
      ``sum_f (u_f^DR + tilde_phi_f) + sum_s B_s tilde_y_s``.
    - row_duals (dict[Any, float]): positive capacity duals keyed by ``RowKey`` (when
      ``rmp.cap_row_keys`` is populated) or dense row index.
    - cap_duals (np.ndarray): full-length vector ``tilde_y_s >= 0`` aligned with ``rmp.a_cap``.
    - residual_flight_duals (dict[int, float]): residual flight duals ``tilde_phi_f >= 0``.
    - flight_duals (dict[int, float]): full pricing flight duals ``u_f^DR + tilde_phi_f >= 0``.
    - primal_x (np.ndarray): Separation-LP primal weights embedded in ``0..n_cols-1``.
    - obstacle_weights (np.ndarray): blended ``0.45 * x_hat + 0.55 * x_sep_completed`` weights
      aligned with ``master._columns`` for obstacle-avoiding searches.
    - solve_s (float): wall seconds spent building and solving the Separation LP.
    """

    status: str
    backend: str
    active_cols: int
    bindable_rows: int
    primal_sep_objective: float
    dual_sep_objective: float
    rmp_dual_objective: float
    row_duals: dict[Any, float]
    cap_duals: np.ndarray
    residual_flight_duals: dict[int, float]
    flight_duals: dict[int, float]
    primal_x: np.ndarray
    obstacle_weights: np.ndarray
    solve_s: float


@dataclass(frozen=True, slots=True)
class _SeparationOutcome:
    """Internal result from one Day-Raghavan separation subproblem solve."""

    active_cols: np.ndarray
    bindable_rows: np.ndarray
    chosen_global_cols: np.ndarray
    obj_val: float
    obj_bound: float
    timed_out: bool
    sep_s: float


def _filter_active_and_bindable(
    rmp: RmpMatrix,
    a_cap_csc: Any,
    cap_int: np.ndarray,
    v_tilde: np.ndarray,
    active_col_tol: float,
) -> tuple[np.ndarray, np.ndarray, csr_matrix, np.ndarray, csr_matrix]:
    """Filter strictly positive bid-adjusted columns and bindable capacity/flight rows.

    Parameters
    ------------
    - rmp (RmpMatrix): master pool matrix.
    - a_cap_csc (csc_matrix): precomputed CSC view of ``rmp.a_cap``.
    - cap_int (np.ndarray): ``floor(rmp.cap_rhs + 1e-9)`` integer row capacities.
    - v_tilde (np.ndarray): bid-adjusted column values ``v_r - u_{f(r)}``.
    - active_col_tol (float): minimum positive threshold for retaining a column.

    Return
    --------
    - output (tuple[np.ndarray, np.ndarray, csr_matrix, np.ndarray, csr_matrix]):
      ``(active_cols, bindable_rows, a_bind, rhs_bind, f_mat)``.
    """
    active_cols = np.flatnonzero(v_tilde > active_col_tol).astype(np.int64)
    n_act = int(active_cols.size)
    if n_act == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return (
            empty_i,
            empty_i,
            csr_matrix((0, 0), dtype=np.float64),
            empty_f,
            csr_matrix((0, 0), dtype=np.float64),
        )

    act_f = rmp.col_flight_idx[active_cols]
    valid_act = act_f >= 0
    if np.any(valid_act):
        f_counts = np.bincount(act_f[valid_act], minlength=len(rmp.flight_ids))
        multi_f = np.flatnonzero(f_counts >= 2)
    else:
        multi_f = np.empty(0, dtype=np.int64)

    if multi_f.size > 0:
        f_remap = np.full(len(rmp.flight_ids), -1, dtype=np.int32)
        f_remap[multi_f] = np.arange(multi_f.size, dtype=np.int32)
        mapped = np.where(valid_act, f_remap[np.maximum(act_f, 0)], -1)
        mask_mf = mapped >= 0
        cols_mf = np.flatnonzero(mask_mf)
        f_mat = csr_matrix(
            (np.ones(cols_mf.size, dtype=np.float64), (mapped[mask_mf], cols_mf)),
            shape=(int(multi_f.size), n_act),
        )
        f_mat.sort_indices()
    else:
        f_mat = csr_matrix((0, n_act), dtype=np.float64)

    n_cap_rows = rmp.a_cap.shape[0]
    if n_cap_rows == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return active_cols, empty_i, csr_matrix((0, n_act), dtype=np.float64), empty_f, f_mat

    sub_csc = a_cap_csc[:, active_cols]
    rc = np.bincount(sub_csc.indices, minlength=n_cap_rows)
    cand = np.flatnonzero((rc > 0) & (rc > cap_int)).astype(np.int64)
    if cand.size == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return active_cols, empty_i, csr_matrix((0, n_act), dtype=np.float64), empty_f, f_mat

    sub_csr = sub_csc[cand, :].tocsr()
    row_f = act_f[sub_csr.indices]
    starts = sub_csr.indptr[:-1]
    min_f = np.minimum.reduceat(row_f, starts)
    max_f = np.maximum.reduceat(row_f, starts)
    bind_mask = (cap_int[cand] == 0) | (min_f < max_f)
    for idx_r in np.flatnonzero((cap_int[cand] >= 2) & bind_mask):
        s_i = int(sub_csr.indptr[idx_r])
        e_i = int(sub_csr.indptr[idx_r + 1])
        if len(set(row_f[s_i:e_i].tolist())) <= int(cap_int[cand[idx_r]]):
            bind_mask[idx_r] = False

    bindable_rows = cand[bind_mask]
    if bindable_rows.size == 0:
        empty_f = np.empty(0, dtype=np.float64)
        return active_cols, bindable_rows, csr_matrix((0, n_act), dtype=np.float64), empty_f, f_mat

    a_bind = sub_csr[bind_mask, :].tocsr()
    a_bind.sort_indices()
    rhs_bind = rmp.cap_rhs[bindable_rows]
    return active_cols, bindable_rows, a_bind, rhs_bind, f_mat


def _solve_separation_scipy(
    active_cols: np.ndarray,
    bindable_rows: np.ndarray,
    a_bind: csr_matrix,
    rhs_bind: np.ndarray,
    f_mat: csr_matrix,
    v_tilde_act: np.ndarray,
    ws_act: np.ndarray,
    *,
    time_limit_s: float,
    sep_started: float,
) -> _SeparationOutcome:
    """Solve the separation binary MIP via SciPy/HiGHS.

    Parameters
    ------------
    - active_cols (np.ndarray): indices of active columns in ``rmp``.
    - bindable_rows (np.ndarray): indices of bindable capacity rows in ``rmp``.
    - a_bind (csr_matrix): bindable capacity incidence matrix over ``active_cols``.
    - rhs_bind (np.ndarray): capacity limits aligned with ``a_bind``.
    - f_mat (csr_matrix): multi-column flight cover incidence matrix over ``active_cols``.
    - v_tilde_act (np.ndarray): positive bid-adjusted values on ``active_cols``.
    - ws_act (np.ndarray): feasible warm-start indicator over ``active_cols``.
    - time_limit_s (float): MIP wall-clock budget in seconds.
    - sep_started (float): monotonic timestamp when separation began.

    Return
    --------
    - output (_SeparationOutcome): incumbent columns, objective value, upper bound, and timing.
    """
    n_act = int(active_cols.size)
    parts = [mat for mat in (f_mat, a_bind) if mat.shape[0] > 0]
    if parts:
        a_all = vstack(parts, format="csr")
        rhs_parts = []
        if f_mat.shape[0] > 0:
            rhs_parts.append(np.ones(f_mat.shape[0], dtype=np.float64))
        if a_bind.shape[0] > 0:
            rhs_parts.append(rhs_bind)
        rhs_all = np.concatenate(rhs_parts)
        constraints = LinearConstraint(a_all, -np.inf, rhs_all)
    else:
        constraints = ()

    res = milp(
        c=-v_tilde_act,
        integrality=np.ones(n_act, dtype=np.uint8),
        bounds=Bounds(0.0, 1.0),
        constraints=constraints,
        options={"time_limit": max(0.01, float(time_limit_s)), "mip_rel_gap": 0.0},
    )
    ws_obj = float(np.dot(v_tilde_act, ws_act))
    raw_bound = getattr(res, "mip_dual_bound", None)
    if res.x is None:
        bound = -float(raw_bound) if (raw_bound is not None and math.isfinite(float(raw_bound))) else math.inf
        chosen = np.flatnonzero(ws_act > 0.5).astype(np.int64)
        return _SeparationOutcome(
            active_cols=active_cols,
            bindable_rows=bindable_rows,
            chosen_global_cols=active_cols[chosen],
            obj_val=ws_obj,
            obj_bound=max(ws_obj, bound),
            timed_out=True,
            sep_s=time.monotonic() - sep_started,
        )

    x_sol = np.rint(np.clip(np.asarray(res.x, dtype=np.float64), 0.0, 1.0))
    sol_obj = float(np.dot(v_tilde_act, x_sol))
    optimal = bool(res.success and res.status == 0)
    if optimal:
        bound = sol_obj
    elif raw_bound is not None and math.isfinite(float(raw_bound)):
        bound = max(sol_obj, -float(raw_bound))
    else:
        bound = math.inf
    if sol_obj < ws_obj - 1e-8:
        chosen = np.flatnonzero(ws_act > 0.5).astype(np.int64)
        sol_obj = ws_obj
    else:
        chosen = np.flatnonzero(x_sol > 0.5).astype(np.int64)
    return _SeparationOutcome(
        active_cols=active_cols,
        bindable_rows=bindable_rows,
        chosen_global_cols=active_cols[chosen],
        obj_val=sol_obj,
        obj_bound=max(sol_obj, bound),
        timed_out=not optimal,
        sep_s=time.monotonic() - sep_started,
    )


def _solve_separation_gurobi_direct(
    gp: Any,
    active_cols: np.ndarray,
    bindable_rows: np.ndarray,
    a_bind: csr_matrix,
    rhs_bind: np.ndarray,
    f_mat: csr_matrix,
    v_tilde_act: np.ndarray,
    ws_act: np.ndarray,
    *,
    mip_abs_tol: float,
    time_limit_s: float,
    threads: int,
    sep_started: float,
) -> _SeparationOutcome:
    """Solve the separation binary MIP directly with all bindable capacity rows.

    Parameters
    ------------
    - gp (Any): imported ``gurobipy`` module.
    - active_cols (np.ndarray): indices of active columns in ``rmp``.
    - bindable_rows (np.ndarray): indices of bindable capacity rows in ``rmp``.
    - a_bind (csr_matrix): bindable capacity incidence matrix over ``active_cols``.
    - rhs_bind (np.ndarray): capacity limits aligned with ``a_bind``.
    - f_mat (csr_matrix): multi-column flight cover incidence matrix over ``active_cols``.
    - v_tilde_act (np.ndarray): positive bid-adjusted values on ``active_cols``.
    - ws_act (np.ndarray): feasible warm-start indicator over ``active_cols``.
    - mip_abs_tol (float): absolute MIP optimality gap tolerance.
    - time_limit_s (float): MIP wall-clock budget in seconds.
    - threads (int): Gurobi thread count.
    - sep_started (float): monotonic timestamp when separation began.

    Return
    --------
    - output (_SeparationOutcome): incumbent columns, objective value, upper bound, and timing.
    """
    n_act = int(active_cols.size)
    m = gp.Model("dr-sep-direct")
    try:
        m.Params.OutputFlag = 0
        m.Params.Threads = threads
        m.Params.Seed = 0
        m.Params.TimeLimit = max(0.05, float(time_limit_s))
        m.Params.MIPGap = 0.0
        m.Params.MIPGapAbs = mip_abs_tol
        m.ModelSense = gp.GRB.MAXIMIZE
        x_var = m.addMVar(n_act, vtype=gp.GRB.BINARY, obj=v_tilde_act)
        if f_mat.shape[0] > 0:
            m.addMConstr(f_mat, x_var, gp.GRB.LESS_EQUAL, np.ones(f_mat.shape[0], dtype=np.float64))
        if a_bind.shape[0] > 0:
            m.addMConstr(a_bind, x_var, gp.GRB.LESS_EQUAL, rhs_bind)
        x_var.Start = ws_act
        m.optimize()

        ws_obj = float(np.dot(v_tilde_act, ws_act))
        raw_ub = float(m.ObjBound)
        if not math.isfinite(raw_ub) or abs(raw_ub) >= 0.5 * float(gp.GRB.INFINITY):
            raw_ub = math.inf
        if m.SolCount >= 1:
            x_sol = np.rint(np.asarray(x_var.X, dtype=np.float64))
            sol_obj = float(np.dot(v_tilde_act, x_sol))
            if sol_obj < ws_obj - 1e-8:
                chosen = np.flatnonzero(ws_act > 0.5).astype(np.int64)
                sol_obj = ws_obj
            else:
                chosen = np.flatnonzero(x_sol > 0.5).astype(np.int64)
        else:
            chosen = np.flatnonzero(ws_act > 0.5).astype(np.int64)
            sol_obj = ws_obj
        optimal = m.Status == gp.GRB.OPTIMAL
        obj_bound = max(sol_obj, raw_ub)
        return _SeparationOutcome(
            active_cols=active_cols,
            bindable_rows=bindable_rows,
            chosen_global_cols=active_cols[chosen],
            obj_val=sol_obj,
            obj_bound=obj_bound,
            timed_out=not optimal,
            sep_s=time.monotonic() - sep_started,
        )
    finally:
        m.dispose()


def _solve_separation_gurobi_lazy(
    gp: Any,
    active_cols: np.ndarray,
    bindable_rows: np.ndarray,
    a_bind: csr_matrix,
    rhs_bind: np.ndarray,
    f_mat: csr_matrix,
    v_tilde_act: np.ndarray,
    ws_act: np.ndarray,
    *,
    sum_p_cur: float,
    eps_cur: float,
    tol: float,
    mip_abs_tol: float,
    time_limit_s: float,
    threads: int,
    sep_started: float,
) -> _SeparationOutcome:
    """Solve large separation MIP via dual-simplex lazy LP + LP-seeded ``cbLazy`` Gurobi tree.

    Parameters
    ------------
    - gp (Any): imported ``gurobipy`` module.
    - active_cols (np.ndarray): indices of active columns in ``rmp``.
    - bindable_rows (np.ndarray): indices of bindable capacity rows in ``rmp``.
    - a_bind (csr_matrix): bindable capacity incidence matrix over ``active_cols``.
    - rhs_bind (np.ndarray): capacity limits aligned with ``a_bind``.
    - f_mat (csr_matrix): multi-column flight cover incidence matrix over ``active_cols``.
    - v_tilde_act (np.ndarray): positive bid-adjusted values on ``active_cols``.
    - ws_act (np.ndarray): feasible warm-start indicator over ``active_cols``.
    - sum_p_cur (float): current total payments ``sum_{f in W} p_f^{(t)}``.
    - eps_cur (float): current least-core slack ``epsilon^{(t)}``.
    - tol (float): core-excess convergence tolerance.
    - mip_abs_tol (float): absolute MIP optimality gap tolerance.
    - time_limit_s (float): separation wall-clock budget in seconds.
    - threads (int): Gurobi thread count.
    - sep_started (float): monotonic timestamp when separation began.

    Return
    --------
    - output (_SeparationOutcome): incumbent columns, objective value, upper bound, and timing.
    """
    n_act = int(active_cols.size)
    ws_obj = float(np.dot(v_tilde_act, ws_act))
    ws_cols = np.flatnonzero(ws_act > 0.5).astype(np.int64)
    seed_set = set(np.flatnonzero((a_bind @ ws_act) > 0.5).astype(int).tolist())

    # Stage A: Dual-simplex lazy separation LP to tighten the root bound & seed active rows.
    z_sep_lp = math.inf
    cx_lp: np.ndarray | None = None
    lp_budget = max(0.25, 0.6 * float(time_limit_s))
    m_lp = gp.Model("dr-sep-lazy-lp")
    try:
        m_lp.Params.OutputFlag = 0
        m_lp.Params.Threads = threads
        m_lp.Params.Seed = 0
        m_lp.Params.Method = 2
        m_lp.Params.Crossover = 1
        m_lp.ModelSense = gp.GRB.MAXIMIZE
        x_lp = m_lp.addMVar(n_act, lb=0.0, ub=1.0, obj=v_tilde_act)
        if f_mat.shape[0] > 0:
            m_lp.addMConstr(
                f_mat, x_lp, gp.GRB.LESS_EQUAL, np.ones(f_mat.shape[0], dtype=np.float64)
            )
        if seed_set:
            sr = sorted(seed_set)
            m_lp.addMConstr(a_bind[sr, :], x_lp, gp.GRB.LESS_EQUAL, rhs_bind[sr])
        while True:
            rem_lp = lp_budget - (time.monotonic() - sep_started)
            if rem_lp <= 0.05:
                break
            m_lp.Params.TimeLimit = rem_lp
            m_lp.optimize()
            if m_lp.Status != gp.GRB.OPTIMAL:
                break
            cand_x = np.asarray(x_lp.X, dtype=np.float64)
            viol = np.flatnonzero((a_bind @ cand_x) > rhs_bind + 1e-7)
            new_rows = [int(r) for r in viol.tolist() if int(r) not in seed_set]
            if not new_rows:
                z_sep_lp = float(m_lp.ObjVal)
                cx_lp = cand_x
                break
            m_lp.addMConstr(a_bind[new_rows, :], x_lp, gp.GRB.LESS_EQUAL, rhs_bind[new_rows])
            seed_set.update(new_rows)
            m_lp.Params.Method = 1
    finally:
        m_lp.dispose()

    # LP certificate & integral-LP shortcuts avoid building a MIP when already certified.
    if cx_lp is not None and math.isfinite(z_sep_lp):
        if z_sep_lp - sum_p_cur <= eps_cur + tol:
            return _SeparationOutcome(
                active_cols=active_cols,
                bindable_rows=bindable_rows,
                chosen_global_cols=active_cols[ws_cols],
                obj_val=ws_obj,
                obj_bound=max(ws_obj, z_sep_lp),
                timed_out=False,
                sep_s=time.monotonic() - sep_started,
            )
        if np.all((cx_lp <= 1e-6) | (cx_lp >= 1.0 - 1e-6)):
            x_int = np.rint(cx_lp)
            if not np.any((a_bind @ x_int) > rhs_bind + 1e-6):
                sol_obj = float(np.dot(v_tilde_act, x_int))
                chosen = np.flatnonzero(x_int > 0.5).astype(np.int64)
                return _SeparationOutcome(
                    active_cols=active_cols,
                    bindable_rows=bindable_rows,
                    chosen_global_cols=active_cols[chosen],
                    obj_val=sol_obj,
                    obj_bound=max(sol_obj, z_sep_lp),
                    timed_out=False,
                    sep_s=time.monotonic() - sep_started,
                )
        seed_set.update(np.flatnonzero((a_bind @ cx_lp) > 1e-3).astype(int).tolist())

    # Stage B: LP-seeded single-tree binary MIP with exact cbLazy row separation.
    rem_mip = float(time_limit_s) - (time.monotonic() - sep_started)
    if rem_mip <= 0.05:
        return _SeparationOutcome(
            active_cols=active_cols,
            bindable_rows=bindable_rows,
            chosen_global_cols=active_cols[ws_cols],
            obj_val=ws_obj,
            obj_bound=max(ws_obj, z_sep_lp),
            timed_out=True,
            sep_s=time.monotonic() - sep_started,
        )

    m_cb = gp.Model("dr-sep-cblazy")
    try:
        m_cb.Params.OutputFlag = 0
        m_cb.Params.Threads = threads
        m_cb.Params.Seed = 0
        m_cb.Params.MIPGap = 0.0
        m_cb.Params.MIPGapAbs = mip_abs_tol
        m_cb.Params.LazyConstraints = 1
        m_cb.ModelSense = gp.GRB.MAXIMIZE
        x_cb = m_cb.addMVar(n_act, vtype=gp.GRB.BINARY, obj=v_tilde_act)
        if f_mat.shape[0] > 0:
            m_cb.addMConstr(
                f_mat, x_cb, gp.GRB.LESS_EQUAL, np.ones(f_mat.shape[0], dtype=np.float64)
            )
        added_rows = set(seed_set)
        if added_rows:
            sr = sorted(added_rows)
            m_cb.addMConstr(a_bind[sr, :], x_cb, gp.GRB.LESS_EQUAL, rhs_bind[sr])
        x_cb.Start = ws_act
        m_cb.update()
        x_vars = x_cb.tolist()

        def _lazy_cb(model: Any, where: int) -> None:
            if where != gp.GRB.Callback.MIPSOL:
                return
            sol = np.asarray(model.cbGetSolution(x_vars), dtype=np.float64)
            viol = np.flatnonzero((a_bind @ sol) > rhs_bind + 1e-6)
            for row_pos in viol.tolist():
                r_int = int(row_pos)
                if r_int in added_rows:
                    continue
                added_rows.add(r_int)
                s_i = int(a_bind.indptr[r_int])
                e_i = int(a_bind.indptr[r_int + 1])
                cols_r = a_bind.indices[s_i:e_i]
                model.cbLazy(
                    gp.LinExpr([1.0] * int(cols_r.size), [x_vars[int(c)] for c in cols_r])
                    <= float(rhs_bind[r_int])
                )

        # Post-check guard ensures returned binary vector satisfies every row in a_bind.
        best_ub = z_sep_lp
        sol_obj = ws_obj
        chosen = ws_cols
        timed_out = False
        while True:
            rem_now = float(time_limit_s) - (time.monotonic() - sep_started)
            if rem_now <= 0.05:
                timed_out = True
                break
            m_cb.Params.TimeLimit = rem_now
            m_cb.optimize(_lazy_cb)
            raw_ub = float(m_cb.ObjBound)
            if math.isfinite(raw_ub) and abs(raw_ub) < 0.5 * float(gp.GRB.INFINITY):
                best_ub = min(best_ub, raw_ub)
            if m_cb.SolCount < 1:
                timed_out = True
                break
            x_sol = np.rint(np.asarray(x_cb.X, dtype=np.float64))
            viol = np.flatnonzero((a_bind @ x_sol) > rhs_bind + 1e-6)
            if viol.size == 0:
                cand_obj = float(np.dot(v_tilde_act, x_sol))
                if cand_obj >= ws_obj - 1e-8:
                    sol_obj = cand_obj
                    chosen = np.flatnonzero(x_sol > 0.5).astype(np.int64)
                timed_out = m_cb.Status != gp.GRB.OPTIMAL
                break
            rem_rows = [int(r) for r in viol.tolist() if int(r) not in added_rows]
            if not rem_rows:
                rem_rows = [int(r) for r in viol.tolist()]
            m_cb.addMConstr(a_bind[rem_rows, :], x_cb, gp.GRB.LESS_EQUAL, rhs_bind[rem_rows])
            added_rows.update(rem_rows)

        return _SeparationOutcome(
            active_cols=active_cols,
            bindable_rows=bindable_rows,
            chosen_global_cols=active_cols[chosen],
            obj_val=sol_obj,
            obj_bound=max(sol_obj, best_ub),
            timed_out=timed_out,
            sep_s=time.monotonic() - sep_started,
        )
    finally:
        m_cb.dispose()


def _solve_separation(
    rmp: RmpMatrix,
    a_cap_csc: Any,
    cap_int: np.ndarray,
    v_tilde: np.ndarray,
    sel_idx: np.ndarray,
    *,
    sum_p_cur: float,
    eps_cur: float,
    tol: float,
    active_col_tol: float,
    lazy_row_threshold: int,
    time_limit_s: float,
    gp: Any | None,
    threads: int,
) -> _SeparationOutcome:
    """Filter active/bindable sets and solve the Day-Raghavan separation MIP.

    Parameters
    ------------
    - rmp (RmpMatrix): master pool matrix.
    - a_cap_csc (Any): precomputed CSC view of ``rmp.a_cap``.
    - cap_int (np.ndarray): integer floor of ``rmp.cap_rhs``.
    - v_tilde (np.ndarray): bid-adjusted route values over all columns.
    - sel_idx (np.ndarray): baseline selected column indices.
    - sum_p_cur (float): current total payments ``sum_{f in W} p_f^{(t)}``.
    - eps_cur (float): current least-core slack ``epsilon^{(t)}``.
    - tol (float): core-excess convergence tolerance.
    - active_col_tol (float): minimum positive threshold for retaining separation columns.
    - lazy_row_threshold (int): bindable-row count above which lazy separation activates.
    - time_limit_s (float): separation wall-clock budget in seconds.
    - gp (Any | None): imported ``gurobipy`` module, or ``None`` for SciPy/HiGHS.
    - threads (int): Gurobi thread count.

    Return
    --------
    - output (_SeparationOutcome): incumbent columns, objective value, upper bound, and timing.
    """
    sep_started = time.monotonic()
    active_cols, bindable_rows, a_bind, rhs_bind, f_mat = _filter_active_and_bindable(
        rmp, a_cap_csc, cap_int, v_tilde, active_col_tol
    )
    if active_cols.size == 0:
        return _SeparationOutcome(
            active_cols=active_cols,
            bindable_rows=bindable_rows,
            chosen_global_cols=np.empty(0, dtype=np.int64),
            obj_val=0.0,
            obj_bound=0.0,
            timed_out=False,
            sep_s=time.monotonic() - sep_started,
        )

    v_tilde_act = v_tilde[active_cols]
    ws_act = np.isin(active_cols, sel_idx).astype(np.float64)
    mip_abs_tol = max(1e-7, 0.1 * float(tol))

    if gp is None:
        return _solve_separation_scipy(
            active_cols,
            bindable_rows,
            a_bind,
            rhs_bind,
            f_mat,
            v_tilde_act,
            ws_act,
            time_limit_s=time_limit_s,
            sep_started=sep_started,
        )

    if bindable_rows.size <= lazy_row_threshold:
        return _solve_separation_gurobi_direct(
            gp,
            active_cols,
            bindable_rows,
            a_bind,
            rhs_bind,
            f_mat,
            v_tilde_act,
            ws_act,
            mip_abs_tol=mip_abs_tol,
            time_limit_s=time_limit_s,
            threads=threads,
            sep_started=sep_started,
        )

    return _solve_separation_gurobi_lazy(
        gp,
        active_cols,
        bindable_rows,
        a_bind,
        rhs_bind,
        f_mat,
        v_tilde_act,
        ws_act,
        sum_p_cur=sum_p_cur,
        eps_cur=eps_cur,
        tol=tol,
        mip_abs_tol=mip_abs_tol,
        time_limit_s=time_limit_s,
        threads=threads,
        sep_started=sep_started,
    )


def _build_master_cut_matrix(
    cuts: Sequence[CoreConstraintCut],
    served_fid_to_wpos: Mapping[int, int],
    n_served: int,
) -> tuple[csr_matrix, np.ndarray, float]:
    """Assemble sparse cut matrix ``A_cuts p_W + eps >= b_cuts`` for non-empty LHS cuts.

    Parameters
    ------------
    - cuts (Sequence[CoreConstraintCut]): accumulated coalition cuts.
    - served_fid_to_wpos (Mapping[int, int]): map from served ``flight_id`` to index in ``p_W``.
    - n_served (int): number of served flights ``|W|``.

    Return
    --------
    - output (tuple[csr_matrix, np.ndarray, float]): ``(a_cuts, b_cuts, eps_cut_lb)`` where
      ``eps_cut_lb`` captures any cuts whose LHS has ``W \\ C == empty``.
    """
    row_indices: list[int] = []
    col_indices: list[int] = []
    rhs_list: list[float] = []
    eps_cut_lb = 0.0
    row_pos = 0
    for cut in cuts:
        if not cut.excluded_served_flight_ids:
            eps_cut_lb = max(eps_cut_lb, float(cut.rhs))
            continue
        for fid in cut.excluded_served_flight_ids:
            row_indices.append(row_pos)
            col_indices.append(served_fid_to_wpos[fid])
        rhs_list.append(float(cut.rhs))
        row_pos += 1
    if row_pos == 0:
        return csr_matrix((0, n_served), dtype=np.float64), np.empty(0, dtype=np.float64), eps_cut_lb
    a_cuts = csr_matrix(
        (np.ones(len(row_indices), dtype=np.float64), (row_indices, col_indices)),
        shape=(row_pos, n_served),
    )
    a_cuts.sort_indices()
    return a_cuts, np.asarray(rhs_list, dtype=np.float64), eps_cut_lb


def _solve_master_gurobi(
    gp: Any,
    v_hat_w: np.ndarray,
    p_ref_w: np.ndarray,
    a_cuts: csr_matrix,
    b_cuts: np.ndarray,
    eps_lb: float,
    threads: int,
) -> tuple[np.ndarray, float, float]:
    """Solve Day-Cramton (2012) two-stage Master LP + quadratic min-norm QP in Gurobi.

    Parameters
    ------------
    - gp (Any): imported ``gurobipy`` module.
    - v_hat_w (np.ndarray): baseline route values for served flights ``W``.
    - p_ref_w (np.ndarray): reference prices ``p_W^ref`` for served flights ``W``.
    - a_cuts (csr_matrix): non-empty coalition cut incidence matrix over ``W``.
    - b_cuts (np.ndarray): cut right-hand side values aligned with ``a_cuts``.
    - eps_lb (float): analytical lower bound on ``epsilon``.
    - threads (int): Gurobi thread count.

    Return
    --------
    - output (tuple[np.ndarray, float, float]): ``(p_W, total_revenue, epsilon)``.
    """
    m_w = int(v_hat_w.size)
    if m_w == 0:
        max_b = float(np.max(b_cuts)) if b_cuts.size > 0 else 0.0
        return np.empty(0, dtype=np.float64), 0.0, max(eps_lb, max_b)

    def _run_min_rev_lp(lb_vec: np.ndarray, b_rhs: np.ndarray) -> tuple[bool, np.ndarray]:
        m_lp = gp.Model("dr-master-stage1-rev")
        try:
            m_lp.Params.OutputFlag = 0
            m_lp.Params.Threads = threads
            m_lp.Params.Seed = 0
            m_lp.ModelSense = gp.GRB.MINIMIZE
            p_var = m_lp.addMVar(m_w, lb=lb_vec, ub=v_hat_w, obj=np.ones(m_w, dtype=np.float64))
            if a_cuts.shape[0] > 0:
                m_lp.addMConstr(a_cuts, p_var, gp.GRB.GREATER_EQUAL, b_rhs)
            m_lp.optimize()
            if m_lp.Status != gp.GRB.OPTIMAL:
                return False, np.empty(0, dtype=np.float64)
            return True, np.clip(np.asarray(p_var.X, dtype=np.float64), lb_vec, v_hat_w)
        finally:
            m_lp.dispose()

    # Exact zero-least-core fast path avoids Big-M scaling noise when x_hat lies in 0-core.
    eps_star = 0.0
    eps_fix = 0.0
    p_stage1: np.ndarray | None = None
    lb_stage = np.minimum(v_hat_w, np.maximum(0.0, p_ref_w))
    b_shift = b_cuts
    if eps_lb <= 1e-11:
        ok0, cand0 = _run_min_rev_lp(lb_stage, b_cuts)
        if ok0:
            p_stage1 = cand0

    if p_stage1 is None:
        # Stage 1a: minimize least-core slack epsilon over (p_W, epsilon).
        m_eps = gp.Model("dr-master-stage1a-eps")
        try:
            m_eps.Params.OutputFlag = 0
            m_eps.Params.Threads = threads
            m_eps.Params.Seed = 0
            m_eps.ModelSense = gp.GRB.MINIMIZE
            lb_vars = np.concatenate([np.zeros(m_w, dtype=np.float64), np.array([eps_lb])])
            ub_vars = np.concatenate([v_hat_w, np.array([gp.GRB.INFINITY])])
            obj_vars = np.concatenate([np.zeros(m_w, dtype=np.float64), np.array([1.0])])
            z_var = m_eps.addMVar(m_w + 1, lb=lb_vars, ub=ub_vars, obj=obj_vars)

            ref_rows = np.flatnonzero(p_ref_w > 1e-12)
            blocks: list[csr_matrix] = []
            rhs_parts: list[np.ndarray] = []
            if ref_rows.size > 0:
                ref_p = csr_matrix(
                    (np.ones(ref_rows.size, dtype=np.float64), (np.arange(ref_rows.size), ref_rows)),
                    shape=(ref_rows.size, m_w),
                )
                ref_e = csr_matrix(np.ones((ref_rows.size, 1), dtype=np.float64))
                blocks.append(csr_matrix(_hstack_pair(ref_p, ref_e)))
                rhs_parts.append(p_ref_w[ref_rows])
            if a_cuts.shape[0] > 0:
                cut_e = csr_matrix(np.ones((a_cuts.shape[0], 1), dtype=np.float64))
                blocks.append(csr_matrix(_hstack_pair(a_cuts, cut_e)))
                rhs_parts.append(b_cuts)
            if blocks:
                a_1a = vstack(blocks, format="csr")
                b_1a = np.concatenate(rhs_parts)
                m_eps.addMConstr(a_1a, z_var, gp.GRB.GREATER_EQUAL, b_1a)
            m_eps.optimize()
            if m_eps.Status != gp.GRB.OPTIMAL:
                raise RuntimeError(f"Gurobi Master Stage 1a LP failed with status {m_eps.Status}")
            z_sol = np.asarray(z_var.X, dtype=np.float64)
            p_1a = np.clip(z_sol[:m_w], 0.0, v_hat_w)
            eps_raw = max(eps_lb, float(z_sol[m_w]))
        finally:
            m_eps.dispose()

        needed_eps = eps_lb
        if m_w > 0:
            needed_eps = max(needed_eps, float(np.max(p_ref_w - p_1a)))
        if a_cuts.shape[0] > 0:
            needed_eps = max(needed_eps, float(np.max(b_cuts - (a_cuts @ p_1a))))
        eps_star = max(eps_raw, needed_eps)
        eps_fix = eps_star + 1e-9 * max(1.0, eps_star)
        lb_stage = np.minimum(v_hat_w, np.maximum(0.0, p_ref_w - eps_fix))
        b_shift = b_cuts - eps_fix

        ok1, p_stage1_cand = _run_min_rev_lp(lb_stage, b_shift)
        if not ok1:
            eps_fix = eps_star + 1e-6 * max(1.0, eps_star)
            lb_stage = np.minimum(v_hat_w, np.maximum(0.0, p_ref_w - eps_fix))
            b_shift = b_cuts - eps_fix
            ok1, p_stage1_cand = _run_min_rev_lp(lb_stage, b_shift)
            if not ok1:
                p_stage1_cand = np.clip(p_1a, lb_stage, v_hat_w)
        p_stage1 = p_stage1_cand

    assert p_stage1 is not None
    mu_star = float(np.sum(p_stage1))
    mu_pin = mu_star + 1e-8 * max(1.0, mu_star)

    # Stage 2: minimize 0.5 * ||p_W - p_W^ref||_2^2 at fixed (eps_fix, mu*).
    q_mat = (0.5 * diags(np.ones(m_w, dtype=np.float64))).tocsr()
    lin_obj = -p_ref_w
    ones_row = csr_matrix(np.ones((1, m_w), dtype=np.float64))
    p_qp: np.ndarray | None = None
    for method in (2, 0):
        m_qp = gp.Model("dr-master-stage2-qp")
        try:
            m_qp.Params.OutputFlag = 0
            m_qp.Params.Threads = threads
            m_qp.Params.Seed = 0
            m_qp.Params.Method = method
            p_var = m_qp.addMVar(m_w, lb=lb_stage, ub=v_hat_w)
            if a_cuts.shape[0] > 0:
                m_qp.addMConstr(a_cuts, p_var, gp.GRB.GREATER_EQUAL, b_shift)
            m_qp.addMConstr(ones_row, p_var, gp.GRB.LESS_EQUAL, np.array([mu_pin]))
            m_qp.setMObjective(q_mat, lin_obj, 0.0, sense=gp.GRB.MINIMIZE)
            m_qp.optimize()
            if m_qp.Status in (gp.GRB.OPTIMAL, gp.GRB.SUBOPTIMAL):
                cand = np.clip(np.asarray(p_var.X, dtype=np.float64), lb_stage, v_hat_w)
                rev_ok = float(np.sum(cand)) <= mu_pin + 1e-6 * max(1.0, mu_star)
                cut_ok = (
                    a_cuts.shape[0] == 0
                    or float(np.min((a_cuts @ cand) - b_shift)) >= -_FEAS_TOL
                )
                if rev_ok and cut_ok:
                    p_qp = cand
                    break
        finally:
            m_qp.dispose()

    p_final = p_stage1 if p_qp is None else p_qp
    return p_final, float(np.sum(p_final)), eps_star


def _hstack_pair(left: csr_matrix, right: csr_matrix) -> csr_matrix:
    """Horizontally stack two CSR matrices with matching row count."""
    from scipy.sparse import hstack

    return hstack([left, right], format="csr")


def _solve_master_scipy(
    v_hat_w: np.ndarray,
    p_ref_w: np.ndarray,
    a_cuts: csr_matrix,
    b_cuts: np.ndarray,
    eps_lb: float,
) -> tuple[np.ndarray, float, float]:
    """SciPy/HiGHS LP + SLSQP quadratic min-norm fallback for the Master payment problem.

    Parameters
    ------------
    - v_hat_w (np.ndarray): baseline route values for served flights ``W``.
    - p_ref_w (np.ndarray): reference prices ``p_W^ref`` for served flights ``W``.
    - a_cuts (csr_matrix): non-empty coalition cut incidence matrix over ``W``.
    - b_cuts (np.ndarray): cut right-hand side values aligned with ``a_cuts``.
    - eps_lb (float): analytical lower bound on ``epsilon``.

    Return
    --------
    - output (tuple[np.ndarray, float, float]): ``(p_W, total_revenue, epsilon)``.
    """
    m_w = int(v_hat_w.size)
    if m_w == 0:
        max_b = float(np.max(b_cuts)) if b_cuts.size > 0 else 0.0
        return np.empty(0, dtype=np.float64), 0.0, max(eps_lb, max_b)

    def _run_min_rev_highs(lb_vec: np.ndarray, b_rhs: np.ndarray) -> tuple[bool, np.ndarray]:
        bounds = list(zip(lb_vec.tolist(), v_hat_w.tolist(), strict=True))
        a_ub = -a_cuts if a_cuts.shape[0] > 0 else None
        b_ub = -b_rhs if a_cuts.shape[0] > 0 else None
        res = linprog(
            np.ones(m_w, dtype=np.float64),
            A_ub=a_ub,
            b_ub=b_ub,
            bounds=bounds,
            method="highs",
        )
        if not res.success or res.x is None:
            return False, np.empty(0, dtype=np.float64)
        return True, np.clip(np.asarray(res.x, dtype=np.float64), lb_vec, v_hat_w)

    eps_star = 0.0
    eps_fix = 0.0
    p_stage1: np.ndarray | None = None
    lb_stage = np.minimum(v_hat_w, np.maximum(0.0, p_ref_w))
    b_shift = b_cuts
    if eps_lb <= 1e-11:
        ok0, cand0 = _run_min_rev_highs(lb_stage, b_cuts)
        if ok0:
            p_stage1 = cand0

    if p_stage1 is None:
        ref_rows = np.flatnonzero(p_ref_w > 1e-12)
        blocks: list[csr_matrix] = []
        rhs_parts: list[np.ndarray] = []
        if ref_rows.size > 0:
            ref_p = csr_matrix(
                (np.ones(ref_rows.size, dtype=np.float64), (np.arange(ref_rows.size), ref_rows)),
                shape=(ref_rows.size, m_w),
            )
            ref_e = csr_matrix(np.ones((ref_rows.size, 1), dtype=np.float64))
            blocks.append(_hstack_pair(ref_p, ref_e))
            rhs_parts.append(p_ref_w[ref_rows])
        if a_cuts.shape[0] > 0:
            cut_e = csr_matrix(np.ones((a_cuts.shape[0], 1), dtype=np.float64))
            blocks.append(_hstack_pair(a_cuts, cut_e))
            rhs_parts.append(b_cuts)

        bounds_1a = list(zip([0.0] * m_w, v_hat_w.tolist(), strict=True)) + [(eps_lb, None)]
        c_1a = np.concatenate([np.zeros(m_w, dtype=np.float64), np.array([1.0])])
        a_ub_1a = -vstack(blocks, format="csr") if blocks else None
        b_ub_1a = -np.concatenate(rhs_parts) if blocks else None
        res_1a = linprog(c_1a, A_ub=a_ub_1a, b_ub=b_ub_1a, bounds=bounds_1a, method="highs")
        if not res_1a.success or res_1a.x is None:
            raise RuntimeError(f"SciPy Master Stage 1a LP failed: {res_1a.message}")
        p_1a = np.clip(np.asarray(res_1a.x[:m_w], dtype=np.float64), 0.0, v_hat_w)
        eps_raw = max(eps_lb, float(res_1a.x[m_w]))

        needed_eps = eps_lb
        if m_w > 0:
            needed_eps = max(needed_eps, float(np.max(p_ref_w - p_1a)))
        if a_cuts.shape[0] > 0:
            needed_eps = max(needed_eps, float(np.max(b_cuts - (a_cuts @ p_1a))))
        eps_star = max(eps_raw, needed_eps)
        eps_fix = eps_star + 1e-9 * max(1.0, eps_star)
        lb_stage = np.minimum(v_hat_w, np.maximum(0.0, p_ref_w - eps_fix))
        b_shift = b_cuts - eps_fix

        ok1, p_stage1_cand = _run_min_rev_highs(lb_stage, b_shift)
        if not ok1:
            eps_fix = eps_star + 1e-6 * max(1.0, eps_star)
            lb_stage = np.minimum(v_hat_w, np.maximum(0.0, p_ref_w - eps_fix))
            b_shift = b_cuts - eps_fix
            ok1, p_stage1_cand = _run_min_rev_highs(lb_stage, b_shift)
            if not ok1:
                p_stage1_cand = np.clip(p_1a, lb_stage, v_hat_w)
        p_stage1 = p_stage1_cand

    assert p_stage1 is not None
    mu_star = float(np.sum(p_stage1))
    mu_pin = mu_star + 1e-8 * max(1.0, mu_star)

    # Stage 2: SLSQP (exact gradient) over [lb_stage, v_hat_w], cuts >= b_shift, sum(p) <= mu_pin.
    a_list: list[np.ndarray] = []
    lb_c: list[np.ndarray] = []
    ub_c: list[np.ndarray] = []
    if a_cuts.shape[0] > 0:
        a_list.append(a_cuts.toarray())
        lb_c.append(b_shift)
        ub_c.append(np.full(a_cuts.shape[0], np.inf, dtype=np.float64))
    a_list.append(np.ones((1, m_w), dtype=np.float64))
    lb_c.append(np.array([-np.inf], dtype=np.float64))
    ub_c.append(np.array([mu_pin], dtype=np.float64))
    lin_con = LinearConstraint(np.vstack(a_list), np.concatenate(lb_c), np.concatenate(ub_c))
    bounds_qp = Bounds(lb_stage, v_hat_w)

    def _obj_fn(p: np.ndarray) -> float:
        diff = p - p_ref_w
        return 0.5 * float(np.dot(diff, diff))

    def _grad_fn(p: np.ndarray) -> np.ndarray:
        return p - p_ref_w

    p_best = p_stage1
    best_q = _obj_fn(p_stage1)
    for method in ("SLSQP", "trust-constr"):
        opts = {"ftol": 1e-12, "maxiter": 500} if method == "SLSQP" else {"maxiter": 500}
        res_qp = minimize(
            _obj_fn,
            p_stage1.copy(),
            jac=_grad_fn,
            method=method,
            bounds=bounds_qp,
            constraints=lin_con,
            options=opts,
        )
        if res_qp.x is None or not np.all(np.isfinite(res_qp.x)):
            continue
        cand = np.clip(np.asarray(res_qp.x, dtype=np.float64), lb_stage, v_hat_w)
        rev_ok = float(np.sum(cand)) <= mu_pin + 1e-6 * max(1.0, mu_star)
        cut_ok = (
            a_cuts.shape[0] == 0
            or float(np.min((a_cuts @ cand) - b_shift)) >= -_FEAS_TOL
        )
        if rev_ok and cut_ok and _obj_fn(cand) <= best_q + 1e-9:
            p_best = cand
            best_q = _obj_fn(cand)
            if res_qp.success:
                break

    return p_best, float(np.sum(p_best)), eps_star


def _complete_schedule_from_coalition(
    rmp: RmpMatrix,
    a_cap_csc: Any,
    chosen_cols: np.ndarray,
    sel_idx: np.ndarray,
    greedy_order: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Complete a feasible coalition into a full-pool schedule retaining baseline routes first.

    At ``reference="zero"`` Round 1, untouched baseline routes have ``v_tilde == 0`` and are
    pruned from ``active_cols``. Retaining non-conflicting baseline columns and then greedily
    filling remaining flights recovers strictly higher full-pool schedules even when
    ``coalition_welfare < w_hat``.

    Parameters
    ------------
    - rmp (RmpMatrix): extracted RMP matrix.
    - a_cap_csc (Any): precomputed CSC view of ``rmp.a_cap``.
    - chosen_cols (np.ndarray): capacity-feasible coalition column indices from separation.
    - sel_idx (np.ndarray): current baseline schedule column indices.
    - greedy_order (np.ndarray): pool column indices ordered by descending objective.

    Return
    --------
    - output (tuple[np.ndarray, float]): sorted feasible column indices and summed welfare.
    """
    n_flights = len(rmp.flight_ids)
    assigned = np.zeros(n_flights, dtype=bool)
    rem_rhs = rmp.cap_rhs.astype(np.float64, copy=True)
    indptr = a_cap_csc.indptr
    indices = a_cap_csc.indices
    data = a_cap_csc.data
    cand_cols: list[int] = []

    for c_raw in chosen_cols.tolist():
        c_int = int(c_raw)
        f_pos = int(rmp.col_flight_idx[c_int])
        if f_pos < 0 or assigned[f_pos]:
            continue
        s_i = int(indptr[c_int])
        e_i = int(indptr[c_int + 1])
        if s_i < e_i:
            rows = indices[s_i:e_i]
            vals = data[s_i:e_i]
            if not np.all(rem_rhs[rows] >= vals - 1e-9):
                continue
            rem_rhs[rows] -= vals
        assigned[f_pos] = True
        cand_cols.append(c_int)

    for c_raw in sel_idx.tolist():
        c_int = int(c_raw)
        f_pos = int(rmp.col_flight_idx[c_int])
        if f_pos < 0 or assigned[f_pos]:
            continue
        s_i = int(indptr[c_int])
        e_i = int(indptr[c_int + 1])
        if s_i < e_i:
            rows = indices[s_i:e_i]
            vals = data[s_i:e_i]
            if not np.all(rem_rhs[rows] >= vals - 1e-9):
                continue
            rem_rhs[rows] -= vals
        assigned[f_pos] = True
        cand_cols.append(c_int)

    if len(cand_cols) < n_flights:
        for c_raw in greedy_order.tolist():
            c_int = int(c_raw)
            if rmp.objectives[c_int] < 0.0:
                break
            f_pos = int(rmp.col_flight_idx[c_int])
            if f_pos < 0 or assigned[f_pos]:
                continue
            s_i = int(indptr[c_int])
            e_i = int(indptr[c_int + 1])
            if s_i < e_i:
                rows = indices[s_i:e_i]
                vals = data[s_i:e_i]
                if not np.all(rem_rhs[rows] >= vals - 1e-9):
                    continue
                rem_rhs[rows] -= vals
            assigned[f_pos] = True
            cand_cols.append(c_int)
            if len(cand_cols) == n_flights:
                break

    cand_arr = np.asarray(sorted(cand_cols), dtype=np.int64)
    cand_w = float(np.sum(rmp.objectives[cand_arr])) if cand_arr.size > 0 else 0.0
    return cand_arr, cand_w


def compute_day_raghavan_prices(
    rmp: RmpMatrix,
    selected_col_indices: Sequence[int],
    *,
    reference: str = "vcg",
    vcg_prices: Mapping[int, float] | None = None,
    baseline_ip_optimal: bool = False,
    on_better_schedule: str = "keep",
    tol: float = 1e-5,
    active_col_tol: float = 1e-7,
    lazy_row_threshold: int = 5000,
    max_iters: int = 500,
    time_limit_s: float | None = None,
    sep_time_limit_s: float = 30.0,
    vcg_per_flight_time_limit_s: float = 10.0,
    backend: str = "auto",
    threads: int | None = None,
) -> DayRaghavanResult:
    """Compute Base Day-Raghavan (2007) + Day-Cramton (2012) quadratic core payments on an RMP.

    Parameters
    ------------
    - rmp (RmpMatrix): extracted RMP capacity matrix and column objectives.
    - selected_col_indices (Sequence[int]): feasible integer baseline schedule ``x_hat``.
    - reference (str): ``"vcg"`` (VCG-nearest Day-Cramton quadratic rule) or ``"zero"``
      (minimum-norm core pricing without upfront VCG MIPs).
    - vcg_prices (Mapping[int, float] | None): optional precomputed VCG prices keyed by
      ``flight_id`` when ``reference="vcg"``.
    - baseline_ip_optimal (bool): passed through to :func:`compute_rmp_vcg_prices` when VCG
      is computed on the fly.
    - on_better_schedule (str): ``"keep"`` (default, keep baseline ``x_hat`` fixed) or
      ``"upgrade"`` (replace ``x_hat`` whenever a separation MIP yields a strictly higher
      full-pool feasible schedule).
    - tol (float): core-excess convergence tolerance ``ObjBound_sep - sum(p) <= epsilon + tol``.
    - active_col_tol (float): threshold ``v_tilde > active_col_tol`` for pruning separation cols.
    - lazy_row_threshold (int): bindable capacity row count above which LP-seeded single-tree
      ``cbLazy`` separation is used in Gurobi.
    - max_iters (int): maximum number of CCG rounds.
    - time_limit_s (float | None): optional total CCG wall-clock budget in seconds.
    - sep_time_limit_s (float): wall-clock limit per separation MIP call.
    - vcg_per_flight_time_limit_s (float): per-flight MIP limit if VCG prices are computed.
    - backend (str): ``"auto"``, ``"gurobi"``, ``"scipy"``, or ``"highs"``.
    - threads (int | None): optional Gurobi thread count override.

    Return
    --------
    - output (DayRaghavanResult): core payments, separated cuts, per-round trace, and certificates.
    """
    if reference not in _VALID_REFERENCES:
        raise ValueError(f"unknown reference rule {reference!r}; expected 'vcg' or 'zero'")
    if backend not in _VALID_BACKENDS:
        raise ValueError(f"unknown backend {backend!r}")
    if on_better_schedule not in _VALID_ON_BETTER_SCHEDULE:
        raise ValueError(
            f"unknown on_better_schedule {on_better_schedule!r}; expected 'keep' or 'upgrade'"
        )
    if max_iters < 0:
        raise ValueError(f"max_iters must be non-negative, got {max_iters}")
    if np.any(rmp.cap_rhs < -1e-7):
        raise ValueError("rmp.cap_rhs contains negative capacities")

    t_total_start = time.monotonic()
    gp = None if backend in ("scipy", "highs") else _import_gurobi()
    if backend == "gurobi" and gp is None:
        raise RuntimeError("backend='gurobi' requested, but Gurobi is unavailable")
    actual_backend = "scipy" if gp is None else "gurobi"
    n_threads = gurobi_threads() if threads is None else int(threads)

    sel_idx = _validate_selected_cols(rmp, selected_col_indices)
    n_flights = len(rmp.flight_ids)
    v_hat = np.zeros(n_flights, dtype=np.float64)
    sel_col_by_fpos = np.full(n_flights, -1, dtype=np.int64)
    for col_idx in sel_idx:
        c_int = int(col_idx)
        f_pos = int(rmp.col_flight_idx[c_int])
        obj_c = float(rmp.objectives[c_int])
        if obj_c < -1e-7:
            raise ValueError(f"selected column {c_int} has negative objective {obj_c}")
        v_hat[f_pos] = max(0.0, obj_c)
        sel_col_by_fpos[f_pos] = c_int

    served_mask = sel_col_by_fpos >= 0
    served_fpos = np.flatnonzero(served_mask).astype(np.int64)
    n_served = int(served_fpos.size)
    v_hat_w = v_hat[served_fpos]
    w_hat = float(np.sum(v_hat_w)) if n_served > 0 else 0.0
    served_fid_to_wpos = {
        int(rmp.flight_ids[int(f_pos)]): w_pos for w_pos, f_pos in enumerate(served_fpos.tolist())
    }

    p_ref_all = np.zeros(n_flights, dtype=np.float64)
    vcg_solve_s = 0.0
    if reference == "vcg":
        if vcg_prices is not None:
            for f_pos in served_fpos.tolist():
                fid = int(rmp.flight_ids[f_pos])
                if fid not in vcg_prices:
                    raise KeyError(f"missing vcg_prices entry for served flight {fid}")
            for i, fid in enumerate(rmp.flight_ids):
                if fid in vcg_prices:
                    p_ref_all[i] = max(0.0, float(vcg_prices[fid]))
        else:
            t_vcg = time.monotonic()
            vcg_eval = compute_rmp_vcg_prices(
                rmp,
                sel_idx,
                per_flight_time_limit_s=vcg_per_flight_time_limit_s,
                compute_lp_vcg=True,
                baseline_ip_optimal=baseline_ip_optimal,
                backend="highs" if gp is None else "gurobi",
                threads=n_threads,
            )
            vcg_solve_s = time.monotonic() - t_vcg
            for i, fid in enumerate(rmp.flight_ids):
                p_ref_all[i] = max(0.0, float(vcg_eval.records[fid].vcg_price_lb))

    p_ref_w = p_ref_all[served_fpos]
    p_cur = np.zeros(n_flights, dtype=np.float64)
    if n_served > 0:
        p_cur[served_fpos] = np.minimum(v_hat_w, np.maximum(0.0, p_ref_w))
    eps_cur = float(np.max(np.maximum(0.0, p_ref_all - p_cur))) if n_flights > 0 else 0.0

    # Baseline minimum epsilon from reference bounds alone (including unassigned flights).
    base_eps_lb = 0.0
    unserved_mask = ~served_mask
    if np.any(unserved_mask):
        base_eps_lb = max(base_eps_lb, float(np.max(p_ref_all[unserved_mask])))
    if n_served > 0:
        base_eps_lb = max(base_eps_lb, float(np.max(p_ref_w - v_hat_w)))

    a_cap_csc = rmp.a_cap.tocsc()
    cap_int = np.floor(rmp.cap_rhs + 1e-9).astype(np.int64)
    valid_col_mask = rmp.col_flight_idx >= 0
    safe_col_fidx = np.maximum(rmp.col_flight_idx, 0)
    greedy_order = (
        np.argsort(-rmp.objectives, kind="stable").astype(np.int64)
        if on_better_schedule == "upgrade"
        else np.empty(0, dtype=np.int64)
    )
    schedule_upgrades = 0

    t_ccg_start = time.monotonic()
    cuts: list[CoreConstraintCut] = []
    seen_cut_sigs: set[tuple[tuple[int, ...], float]] = set()
    trace: list[DayRaghavanRoundRecord] = []
    converged = False
    termination_reason = "max_iters" if max_iters == 0 else ""
    certified_max_excess_ub = math.inf
    final_incumbent_excess = math.inf
    needs_final_cert = False

    for round_idx in range(1, max_iters + 1):
        round_started = time.monotonic()
        if time_limit_s is not None and (round_started - t_ccg_start) >= float(time_limit_s):
            termination_reason = "time_limit"
            break

        rem_total = (
            float(time_limit_s) - (round_started - t_ccg_start)
            if time_limit_s is not None
            else float(sep_time_limit_s)
        )
        sep_budget = min(float(sep_time_limit_s), max(0.05, rem_total))
        sum_p_cur = float(np.sum(p_cur[served_fpos])) if n_served > 0 else 0.0
        u_flight = np.zeros(n_flights, dtype=np.float64)
        if n_served > 0:
            u_flight[served_fpos] = np.maximum(0.0, v_hat_w - p_cur[served_fpos])
        v_tilde = rmp.objectives - np.where(valid_col_mask, u_flight[safe_col_fidx], 0.0)

        sep = _solve_separation(
            rmp,
            a_cap_csc,
            cap_int,
            v_tilde,
            sel_idx,
            sum_p_cur=sum_p_cur,
            eps_cur=eps_cur,
            tol=tol,
            active_col_tol=active_col_tol,
            lazy_row_threshold=lazy_row_threshold,
            time_limit_s=sep_budget,
            gp=gp,
            threads=n_threads,
        )

        excess_inc = float(sep.obj_val - sum_p_cur)
        excess_ub = float(sep.obj_bound - sum_p_cur)
        violation = float(excess_inc - eps_cur)
        needs_final_cert = False

        if on_better_schedule == "upgrade" and sep.chosen_global_cols.size > 0:
            cand_sel, cand_w = _complete_schedule_from_coalition(
                rmp, a_cap_csc, sep.chosen_global_cols, sel_idx, greedy_order
            )
            if cand_w > w_hat + max(float(tol), 1e-6):
                sel_idx = cand_sel
                schedule_upgrades += 1
                v_hat = np.zeros(n_flights, dtype=np.float64)
                sel_col_by_fpos = np.full(n_flights, -1, dtype=np.int64)
                for col_idx in sel_idx:
                    c_int = int(col_idx)
                    f_pos = int(rmp.col_flight_idx[c_int])
                    v_hat[f_pos] = max(0.0, float(rmp.objectives[c_int]))
                    sel_col_by_fpos[f_pos] = c_int
                served_mask = sel_col_by_fpos >= 0
                served_fpos = np.flatnonzero(served_mask).astype(np.int64)
                n_served = int(served_fpos.size)
                v_hat_w = v_hat[served_fpos]
                w_hat = cand_w
                served_fid_to_wpos = {
                    int(rmp.flight_ids[int(f_pos)]): w_pos
                    for w_pos, f_pos in enumerate(served_fpos.tolist())
                }
                unserved_mask = ~served_mask
                if reference == "vcg":
                    t_vcg = time.monotonic()
                    vcg_eval = compute_rmp_vcg_prices(
                        rmp,
                        sel_idx,
                        per_flight_time_limit_s=vcg_per_flight_time_limit_s,
                        compute_lp_vcg=True,
                        baseline_ip_optimal=False,
                        backend="highs" if gp is None else "gurobi",
                        threads=n_threads,
                    )
                    vcg_solve_s += time.monotonic() - t_vcg
                    p_ref_all = np.zeros(n_flights, dtype=np.float64)
                    for i, fid in enumerate(rmp.flight_ids):
                        p_ref_all[i] = max(0.0, float(vcg_eval.records[fid].vcg_price_lb))
                else:
                    p_ref_all = np.zeros(n_flights, dtype=np.float64)
                p_ref_w = p_ref_all[served_fpos]
                base_eps_lb = 0.0
                if np.any(unserved_mask):
                    base_eps_lb = max(base_eps_lb, float(np.max(p_ref_all[unserved_mask])))
                if n_served > 0:
                    base_eps_lb = max(base_eps_lb, float(np.max(p_ref_w - v_hat_w)))

                # Re-project stored cuts using each coalition's invariant unadjusted welfare.
                v_by_fid = {int(rmp.flight_ids[i]): float(v_hat[i]) for i in range(n_flights)}
                reprojected: list[CoreConstraintCut] = []
                seen_cut_sigs.clear()
                for old_cut in cuts:
                    c_set = set(old_cut.coalition_flight_ids)
                    ret = math.fsum(
                        v_by_fid[fid]
                        for fid in old_cut.coalition_flight_ids
                        if fid in served_fid_to_wpos
                    )
                    new_rhs = float(old_cut.coalition_welfare - ret)
                    new_excl = tuple(
                        sorted(fid for fid in served_fid_to_wpos if fid not in c_set)
                    )
                    sig_r = (old_cut.coalition_flight_ids, round(new_rhs, 7))
                    if sig_r not in seen_cut_sigs:
                        seen_cut_sigs.add(sig_r)
                        reprojected.append(
                            CoreConstraintCut(
                                round_idx=old_cut.round_idx,
                                coalition_flight_ids=old_cut.coalition_flight_ids,
                                excluded_served_flight_ids=new_excl,
                                coalition_welfare=old_cut.coalition_welfare,
                                retained_baseline_welfare=ret,
                                rhs=new_rhs,
                                coalition_col_indices=old_cut.coalition_col_indices,
                            )
                        )
                cuts = reprojected

                chosen = sep.chosen_global_cols
                coalition_fpos = sorted(
                    {int(rmp.col_flight_idx[c]) for c in chosen if rmp.col_flight_idx[c] >= 0}
                )
                coalition_set = set(coalition_fpos)
                coalition_fids = tuple(
                    sorted(int(rmp.flight_ids[f_pos]) for f_pos in coalition_fpos)
                )
                excluded_fids = tuple(
                    sorted(
                        int(rmp.flight_ids[f_pos])
                        for f_pos in served_fpos.tolist()
                        if f_pos not in coalition_set
                    )
                )
                coalition_welfare = (
                    float(np.sum(rmp.objectives[chosen])) if chosen.size > 0 else 0.0
                )
                retained_welfare = math.fsum(
                    float(v_hat[f_pos]) for f_pos in coalition_fpos if served_mask[f_pos]
                )
                cut_rhs = float(coalition_welfare - retained_welfare)
                sig_new = (coalition_fids, round(cut_rhs, 7))
                if cut_rhs > tol and sig_new not in seen_cut_sigs:
                    seen_cut_sigs.add(sig_new)
                    cuts.append(
                        CoreConstraintCut(
                            round_idx=round_idx,
                            coalition_flight_ids=coalition_fids,
                            excluded_served_flight_ids=excluded_fids,
                            coalition_welfare=coalition_welfare,
                            retained_baseline_welfare=retained_welfare,
                            rhs=cut_rhs,
                            coalition_col_indices=tuple(sorted(int(c) for c in chosen.tolist())),
                        )
                    )

                master_started = time.monotonic()
                if any(c.rhs > 1e-9 for c in cuts) or base_eps_lb > 1e-11:
                    a_cuts, b_cuts, eps_cut_lb = _build_master_cut_matrix(
                        cuts, served_fid_to_wpos, n_served
                    )
                    eps_lb = max(base_eps_lb, eps_cut_lb)
                    if gp is None:
                        p_w_new, mu_new, eps_new = _solve_master_scipy(
                            v_hat_w, p_ref_w, a_cuts, b_cuts, eps_lb
                        )
                    else:
                        p_w_new, mu_new, eps_new = _solve_master_gurobi(
                            gp, v_hat_w, p_ref_w, a_cuts, b_cuts, eps_lb, n_threads
                        )
                    p_cur = np.zeros(n_flights, dtype=np.float64)
                    if n_served > 0:
                        p_cur[served_fpos] = p_w_new
                    eps_cur = float(eps_new)
                    mu_after = float(mu_new)
                else:
                    p_cur = np.zeros(n_flights, dtype=np.float64)
                    if n_served > 0:
                        p_cur[served_fpos] = np.minimum(v_hat_w, np.maximum(0.0, p_ref_w))
                    eps_cur = (
                        float(np.max(np.maximum(0.0, p_ref_all - p_cur)))
                        if n_flights > 0
                        else 0.0
                    )
                    mu_after = float(np.sum(p_cur[served_fpos])) if n_served > 0 else 0.0
                master_s = time.monotonic() - master_started
                needs_final_cert = True
                l2_now = (
                    float(np.linalg.norm(p_cur[served_fpos] - p_ref_w)) if n_served > 0 else 0.0
                )
                trace.append(
                    DayRaghavanRoundRecord(
                        round_idx=round_idx,
                        active_cols=int(sep.active_cols.size),
                        bindable_rows=int(sep.bindable_rows.size),
                        violation=violation,
                        excess_incumbent=excess_inc,
                        excess_ub=excess_ub,
                        mu=mu_after,
                        epsilon=eps_cur,
                        l2_dist_to_ref=l2_now,
                        sep_s=sep.sep_s,
                        master_s=master_s,
                        round_s=time.monotonic() - round_started,
                    )
                )
                continue

        if excess_ub <= eps_cur + tol:
            l2_now = (
                float(np.linalg.norm(p_cur[served_fpos] - p_ref_w)) if n_served > 0 else 0.0
            )
            trace.append(
                DayRaghavanRoundRecord(
                    round_idx=round_idx,
                    active_cols=int(sep.active_cols.size),
                    bindable_rows=int(sep.bindable_rows.size),
                    violation=violation,
                    excess_incumbent=excess_inc,
                    excess_ub=excess_ub,
                    mu=sum_p_cur,
                    epsilon=eps_cur,
                    l2_dist_to_ref=l2_now,
                    sep_s=sep.sep_s,
                    master_s=0.0,
                    round_s=time.monotonic() - round_started,
                )
            )
            converged = True
            termination_reason = "optimal"
            certified_max_excess_ub = excess_ub
            final_incumbent_excess = excess_inc
            break

        if excess_inc <= eps_cur + tol:
            l2_now = (
                float(np.linalg.norm(p_cur[served_fpos] - p_ref_w)) if n_served > 0 else 0.0
            )
            trace.append(
                DayRaghavanRoundRecord(
                    round_idx=round_idx,
                    active_cols=int(sep.active_cols.size),
                    bindable_rows=int(sep.bindable_rows.size),
                    violation=violation,
                    excess_incumbent=excess_inc,
                    excess_ub=excess_ub,
                    mu=sum_p_cur,
                    epsilon=eps_cur,
                    l2_dist_to_ref=l2_now,
                    sep_s=sep.sep_s,
                    master_s=0.0,
                    round_s=time.monotonic() - round_started,
                )
            )
            if time_limit_s is not None and (time.monotonic() - t_ccg_start) >= float(time_limit_s):
                termination_reason = "time_limit"
            else:
                termination_reason = "sep_time_limit_no_violated_cut"
            certified_max_excess_ub = excess_ub
            final_incumbent_excess = excess_inc
            break

        chosen = sep.chosen_global_cols
        coalition_fpos = sorted({int(rmp.col_flight_idx[c]) for c in chosen if rmp.col_flight_idx[c] >= 0})
        coalition_set = set(coalition_fpos)
        coalition_fids = tuple(sorted(int(rmp.flight_ids[f_pos]) for f_pos in coalition_fpos))
        excluded_fids = tuple(
            sorted(int(rmp.flight_ids[f_pos]) for f_pos in served_fpos.tolist() if f_pos not in coalition_set)
        )
        coalition_welfare = float(np.sum(rmp.objectives[chosen])) if chosen.size > 0 else 0.0
        retained_welfare = math.fsum(
            float(v_hat[f_pos]) for f_pos in coalition_fpos if served_mask[f_pos]
        )
        cut_rhs = float(coalition_welfare - retained_welfare)

        sig = (coalition_fids, round(cut_rhs, 7))
        if sig in seen_cut_sigs:
            l2_now = (
                float(np.linalg.norm(p_cur[served_fpos] - p_ref_w)) if n_served > 0 else 0.0
            )
            trace.append(
                DayRaghavanRoundRecord(
                    round_idx=round_idx,
                    active_cols=int(sep.active_cols.size),
                    bindable_rows=int(sep.bindable_rows.size),
                    violation=violation,
                    excess_incumbent=excess_inc,
                    excess_ub=excess_ub,
                    mu=sum_p_cur,
                    epsilon=eps_cur,
                    l2_dist_to_ref=l2_now,
                    sep_s=sep.sep_s,
                    master_s=0.0,
                    round_s=time.monotonic() - round_started,
                )
            )
            termination_reason = "sep_time_limit_no_violated_cut" if sep.timed_out else "max_iters"
            certified_max_excess_ub = excess_ub
            final_incumbent_excess = excess_inc
            break
        seen_cut_sigs.add(sig)

        cuts.append(
            CoreConstraintCut(
                round_idx=round_idx,
                coalition_flight_ids=coalition_fids,
                excluded_served_flight_ids=excluded_fids,
                coalition_welfare=coalition_welfare,
                retained_baseline_welfare=retained_welfare,
                rhs=cut_rhs,
                coalition_col_indices=tuple(sorted(int(c) for c in chosen.tolist())),
            )
        )

        master_started = time.monotonic()
        a_cuts, b_cuts, eps_cut_lb = _build_master_cut_matrix(cuts, served_fid_to_wpos, n_served)
        eps_lb = max(base_eps_lb, eps_cut_lb)
        if gp is None:
            p_w_new, mu_new, eps_new = _solve_master_scipy(v_hat_w, p_ref_w, a_cuts, b_cuts, eps_lb)
        else:
            p_w_new, mu_new, eps_new = _solve_master_gurobi(
                gp, v_hat_w, p_ref_w, a_cuts, b_cuts, eps_lb, n_threads
            )
        master_s = time.monotonic() - master_started

        if n_served > 0:
            p_cur[served_fpos] = p_w_new
        eps_cur = float(eps_new)
        needs_final_cert = True
        l2_now = float(np.linalg.norm(p_w_new - p_ref_w)) if n_served > 0 else 0.0
        trace.append(
            DayRaghavanRoundRecord(
                round_idx=round_idx,
                active_cols=int(sep.active_cols.size),
                bindable_rows=int(sep.bindable_rows.size),
                violation=violation,
                excess_incumbent=excess_inc,
                excess_ub=excess_ub,
                mu=float(mu_new),
                epsilon=eps_cur,
                l2_dist_to_ref=l2_now,
                sep_s=sep.sep_s,
                master_s=master_s,
                round_s=time.monotonic() - round_started,
            )
        )

    if not converged and needs_final_cert:
        elapsed_ccg = time.monotonic() - t_ccg_start
        if time_limit_s is not None and elapsed_ccg >= float(time_limit_s):
            termination_reason = "time_limit"
            certified_max_excess_ub = math.inf
            final_incumbent_excess = math.inf
        else:
            rem_cert = (
                min(float(sep_time_limit_s), max(0.05, float(time_limit_s) - elapsed_ccg))
                if time_limit_s is not None
                else float(sep_time_limit_s)
            )
            sum_p_cur = float(np.sum(p_cur[served_fpos])) if n_served > 0 else 0.0
            u_flight = np.zeros(n_flights, dtype=np.float64)
            if n_served > 0:
                u_flight[served_fpos] = np.maximum(0.0, v_hat_w - p_cur[served_fpos])
            v_tilde = rmp.objectives - np.where(valid_col_mask, u_flight[safe_col_fidx], 0.0)
            cert_sep = _solve_separation(
                rmp,
                a_cap_csc,
                cap_int,
                v_tilde,
                sel_idx,
                sum_p_cur=sum_p_cur,
                eps_cur=eps_cur,
                tol=tol,
                active_col_tol=active_col_tol,
                lazy_row_threshold=lazy_row_threshold,
                time_limit_s=rem_cert,
                gp=gp,
                threads=n_threads,
            )
            certified_max_excess_ub = float(cert_sep.obj_bound - sum_p_cur)
            final_incumbent_excess = float(cert_sep.obj_val - sum_p_cur)
            if certified_max_excess_ub <= eps_cur + tol:
                converged = True
                termination_reason = "optimal"
            elif not termination_reason:
                termination_reason = "max_iters"
    elif not termination_reason:
        termination_reason = "max_iters"

    ccg_solve_s = time.monotonic() - t_ccg_start
    total_solve_s = time.monotonic() - t_total_start

    records: dict[int, FlightCorePriceRecord] = {}
    ir_ok = True
    for i, fid in enumerate(rmp.flight_ids):
        assigned = bool(served_mask[i])
        val = float(v_hat[i]) if assigned else 0.0
        cost = float(rmp.benefit - val) if assigned else 0.0
        ref_p = float(p_ref_all[i])
        core_p = float(p_cur[i]) if assigned else 0.0
        surplus = val - core_p if assigned else 0.0
        if assigned:
            if core_p < -1e-7 or core_p > val + 1e-7:
                ir_ok = False
        elif abs(core_p) > 1e-9:
            ir_ok = False
        records[int(fid)] = FlightCorePriceRecord(
            flight_id=int(fid),
            assigned=assigned,
            route_value=val,
            route_cost=cost,
            reference_price=ref_p,
            core_price=core_p,
            recognized_surplus=surplus,
            uplift_over_ref=core_p - ref_p,
        )

    total_core_rev = float(np.sum(p_cur[served_fpos])) if n_served > 0 else 0.0
    total_ref_rev = float(np.sum(p_ref_w)) if n_served > 0 else 0.0
    diff_w = np.abs(p_cur[served_fpos] - p_ref_w) if n_served > 0 else np.empty(0, dtype=np.float64)
    l2_dist = float(np.linalg.norm(diff_w)) if n_served > 0 else 0.0
    linf_dist = float(np.max(diff_w)) if n_served > 0 else 0.0

    return DayRaghavanResult(
        records=records,
        reference_rule=reference,
        backend=actual_backend,
        converged=converged,
        termination_reason=termination_reason,
        rounds_run=len(trace),
        cuts=tuple(cuts),
        trace=tuple(trace),
        baseline_welfare=w_hat,
        total_cost_incl_denials=n_flights * float(rmp.benefit) - w_hat,
        total_reference_revenue=total_ref_rev,
        total_core_revenue=total_core_rev,
        total_recognized_surplus=w_hat - total_core_rev,
        epsilon=eps_cur,
        certified_max_excess_ub=certified_max_excess_ub,
        final_incumbent_excess=final_incumbent_excess,
        l2_dist_to_ref=l2_dist,
        linf_dist_to_ref=linf_dist,
        individual_rationality_ok=ir_ok,
        vcg_solve_s=vcg_solve_s,
        ccg_solve_s=ccg_solve_s,
        total_solve_s=total_solve_s,
        selected_col_indices=tuple(int(c) for c in sel_idx.tolist()),
        schedule_upgrades=schedule_upgrades,
    )


def solve_day_raghavan_separation_lp(
    rmp: RmpMatrix,
    dr_result: DayRaghavanResult,
    *,
    active_col_tol: float = 1e-7,
    time_limit_s: float | None = None,
    backend: str = "auto",
    threads: int | None = None,
) -> DayRaghavanSeparationLpResult:
    """Solve the continuous Day-Raghavan Separation LP to obtain pricing duals and bounds.

    Filters columns strictly to ``v_tilde_r = v_r - u_{f(r)}^DR > active_col_tol`` and keeps
    an explicit flight-cover constraint ``sum_{r in R_F^act(f)} x_r <= 1`` for every flight
    owning at least one active column (with no ``ub=1.0`` variable bound so flight duals
    ``tilde_phi_f`` are never absorbed into variable reduced costs). Applies exact dual
    feasibility projection ``tilde_phi_f = max(0, max_r (v_tilde_r - sum_{s in r} tilde_y_s))``
    across the full pool so ``(u_f^DR + tilde_phi_f, tilde_y_s)`` is unconditionally
    dual-feasible for Lagrangian global bounding.

    Parameters
    ------------
    - rmp (RmpMatrix): extracted RMP matrix with optional ``cap_row_keys``.
    - dr_result (DayRaghavanResult): Day-Raghavan core pricing result supplying ``u_f^DR``
      and final baseline column indices.
    - active_col_tol (float): positive threshold ``v_tilde_r > active_col_tol``.
    - time_limit_s (float | None): optional wall-clock timeout in seconds.
    - backend (str): ``"auto"``, ``"gurobi"``, ``"scipy"``, or ``"highs"``.
    - threads (int | None): optional Gurobi thread count override.

    Return
    --------
    - output (DayRaghavanSeparationLpResult): barrier/simplex duals, Lagrangian upper bound,
      and blended obstacle weights.
    """
    if backend not in _VALID_BACKENDS:
        raise ValueError(f"unknown backend {backend!r}")
    if np.any(rmp.cap_rhs < -1e-7):
        raise ValueError("rmp.cap_rhs contains negative capacities")

    started = time.monotonic()
    gp = None if backend in ("scipy", "highs") else _import_gurobi()
    if backend == "gurobi" and gp is None:
        raise RuntimeError("backend='gurobi' requested, but Gurobi is unavailable")
    actual_backend = "scipy" if gp is None else "gurobi"
    n_threads = gurobi_threads() if threads is None else int(threads)

    n_flights = len(rmp.flight_ids)
    n_cols = int(rmp.objectives.size)
    n_cap_rows = rmp.a_cap.shape[0]
    u_flight = np.zeros(n_flights, dtype=np.float64)
    for i, fid in enumerate(rmp.flight_ids):
        rec = dr_result.records.get(int(fid))
        if rec is not None and rec.assigned:
            u_flight[i] = max(0.0, float(rec.recognized_surplus))

    valid_col_mask = rmp.col_flight_idx >= 0
    safe_col_fidx = np.maximum(rmp.col_flight_idx, 0)
    v_tilde = rmp.objectives - np.where(valid_col_mask, u_flight[safe_col_fidx], 0.0)

    a_cap_csc = rmp.a_cap.tocsc()
    cap_int = np.floor(rmp.cap_rhs + 1e-9).astype(np.int64)
    active_cols, bindable_rows, a_bind, rhs_bind, _ = _filter_active_and_bindable(
        rmp, a_cap_csc, cap_int, v_tilde, active_col_tol
    )

    sel_cols = list(dr_result.selected_col_indices)
    x_hat_vec = np.zeros(n_cols, dtype=np.float64)
    if sel_cols:
        x_hat_vec[sel_cols] = 1.0

    if active_cols.size == 0:
        cap_duals = np.zeros(n_cap_rows, dtype=np.float64)
        phi_vec = np.zeros(n_flights, dtype=np.float64)
        if n_cols > 0 and np.any(valid_col_mask):
            np.maximum.at(
                phi_vec,
                rmp.col_flight_idx[valid_col_mask],
                np.maximum(0.0, v_tilde[valid_col_mask]),
            )
        dual_sep_obj = float(np.sum(phi_vec))
        rmp_dual_obj = float(np.sum(u_flight + phi_vec))
        return DayRaghavanSeparationLpResult(
            status="trivial_zero_active",
            backend=actual_backend,
            active_cols=0,
            bindable_rows=0,
            primal_sep_objective=0.0,
            dual_sep_objective=dual_sep_obj,
            rmp_dual_objective=rmp_dual_obj,
            row_duals={},
            cap_duals=cap_duals,
            residual_flight_duals={
                int(fid): float(phi_vec[i]) for i, fid in enumerate(rmp.flight_ids)
            },
            flight_duals={
                int(fid): float(u_flight[i] + phi_vec[i]) for i, fid in enumerate(rmp.flight_ids)
            },
            primal_x=np.zeros(n_cols, dtype=np.float64),
            obstacle_weights=x_hat_vec.copy(),
            solve_s=time.monotonic() - started,
        )

    # Explicit cover row for every flight with >= 1 active column so variable bounds never absorb phi.
    n_act = int(active_cols.size)
    act_f = rmp.col_flight_idx[active_cols]
    valid_act = act_f >= 0
    act_fpos_unique = (
        np.unique(act_f[valid_act]).astype(np.int64)
        if np.any(valid_act)
        else np.empty(0, dtype=np.int64)
    )
    if act_fpos_unique.size > 0:
        f_remap = np.full(n_flights, -1, dtype=np.int32)
        f_remap[act_fpos_unique] = np.arange(act_fpos_unique.size, dtype=np.int32)
        mapped = np.where(valid_act, f_remap[np.maximum(act_f, 0)], -1)
        cols_f = np.flatnonzero(mapped >= 0)
        f_mat_act = csr_matrix(
            (np.ones(cols_f.size, dtype=np.float64), (mapped[cols_f], cols_f)),
            shape=(int(act_fpos_unique.size), n_act),
        )
        f_mat_act.sort_indices()
    else:
        f_mat_act = csr_matrix((0, n_act), dtype=np.float64)

    v_tilde_act = v_tilde[active_cols]
    n_f_act = int(f_mat_act.shape[0])
    n_b = int(a_bind.shape[0])
    status = "optimal"
    primal_sep_obj = 0.0
    tilde_x_act = np.zeros(n_act, dtype=np.float64)
    raw_y_bind = np.zeros(n_b, dtype=np.float64)

    if gp is not None:
        def _solve_gurobi_sep_lp(method: int, budget: float | None) -> tuple[int, float, np.ndarray, np.ndarray]:
            m_lp = gp.Model("dr-sep-lp")
            try:
                m_lp.Params.OutputFlag = 0
                m_lp.Params.Threads = n_threads
                m_lp.Params.Seed = 0
                m_lp.Params.Method = method
                if method == 2:
                    m_lp.Params.Crossover = 0
                if budget is not None:
                    m_lp.Params.TimeLimit = max(0.01, float(budget))
                m_lp.ModelSense = gp.GRB.MAXIMIZE
                x_var = m_lp.addMVar(n_act, lb=0.0, obj=v_tilde_act)
                if n_f_act > 0:
                    m_lp.addMConstr(
                        f_mat_act, x_var, gp.GRB.LESS_EQUAL, np.ones(n_f_act, dtype=np.float64)
                    )
                c_cap = (
                    m_lp.addMConstr(a_bind, x_var, gp.GRB.LESS_EQUAL, rhs_bind)
                    if n_b > 0
                    else None
                )
                m_lp.optimize()
                st = int(m_lp.Status)
                if st in (gp.GRB.OPTIMAL, gp.GRB.SUBOPTIMAL):
                    x_val = np.maximum(0.0, np.asarray(x_var.X, dtype=np.float64))
                    y_val = (
                        np.maximum(0.0, np.asarray(c_cap.Pi, dtype=np.float64))
                        if c_cap is not None
                        else np.zeros(0, dtype=np.float64)
                    )
                    return st, float(m_lp.ObjVal), x_val, y_val
                return st, 0.0, np.zeros(n_act, dtype=np.float64), np.zeros(n_b, dtype=np.float64)
            finally:
                m_lp.dispose()

        rem_0 = (
            float(time_limit_s) - (time.monotonic() - started)
            if time_limit_s is not None
            else None
        )
        if rem_0 is not None and rem_0 <= 0.0:
            raise BackendTimeout("Day-Raghavan separation LP timed out")
        st_lp, primal_sep_obj, tilde_x_act, raw_y_bind = _solve_gurobi_sep_lp(2, rem_0)
        if st_lp == gp.GRB.TIME_LIMIT:
            raise BackendTimeout("Day-Raghavan separation LP timed out")
        if st_lp != gp.GRB.OPTIMAL:
            rem_1 = (
                float(time_limit_s) - (time.monotonic() - started)
                if time_limit_s is not None
                else None
            )
            if rem_1 is not None and rem_1 <= 0.01:
                raise BackendTimeout("Day-Raghavan separation LP timed out")
            st_retry, obj_retry, x_retry, y_retry = _solve_gurobi_sep_lp(1, rem_1)
            if st_retry == gp.GRB.TIME_LIMIT:
                raise BackendTimeout("Day-Raghavan separation LP timed out")
            if st_retry in (gp.GRB.OPTIMAL, gp.GRB.SUBOPTIMAL):
                primal_sep_obj, tilde_x_act, raw_y_bind = obj_retry, x_retry, y_retry
                status = "fallback_simplex" if st_retry == gp.GRB.OPTIMAL else "suboptimal_projected"
            elif st_lp == gp.GRB.SUBOPTIMAL:
                status = "suboptimal_projected"
            else:
                raise RuntimeError(f"Gurobi Separation LP failed with status {st_lp}/{st_retry}")
    else:
        parts = [mat for mat in (f_mat_act, a_bind) if mat.shape[0] > 0]
        rhs_parts = []
        if n_f_act > 0:
            rhs_parts.append(np.ones(n_f_act, dtype=np.float64))
        if n_b > 0:
            rhs_parts.append(rhs_bind)
        a_ub = vstack(parts, format="csr") if parts else None
        b_ub = np.concatenate(rhs_parts) if rhs_parts else None
        opts: dict[str, Any] = {}
        if time_limit_s is not None:
            rem = float(time_limit_s) - (time.monotonic() - started)
            if rem <= 0.0:
                raise BackendTimeout("Day-Raghavan separation LP timed out")
            opts["time_limit"] = max(0.01, rem)
        res = linprog(
            -v_tilde_act,
            A_ub=a_ub,
            b_ub=b_ub,
            bounds=(0.0, None),
            method="highs",
            options=opts,
        )
        if not res.success:
            if res.status == 1:
                raise BackendTimeout("Day-Raghavan separation LP timed out")
            raise RuntimeError(f"SciPy Separation LP failed: {res.message}")
        primal_sep_obj = float(-res.fun)
        tilde_x_act = np.maximum(0.0, np.asarray(res.x, dtype=np.float64))
        if n_b > 0 and res.ineqlin is not None and res.ineqlin.marginals is not None:
            marginals = np.asarray(res.ineqlin.marginals, dtype=np.float64)
            raw_y_bind = np.maximum(0.0, -marginals[n_f_act:])

    cap_duals = np.zeros(n_cap_rows, dtype=np.float64)
    if n_b > 0 and raw_y_bind.size > 0:
        cap_duals[bindable_rows] = np.maximum(0.0, raw_y_bind)

    # Exact dual-feasibility projection guarantees u_f^DR + tilde_phi_f + y^T a_r >= v_r
    # across every pool column (active or pruned), making the Lagrangian bound unconditional.
    col_cap_charge = (
        np.asarray(rmp.a_cap.T @ cap_duals, dtype=np.float64).ravel()
        if n_cap_rows > 0 and n_cols > 0
        else np.zeros(n_cols, dtype=np.float64)
    )
    g_col = v_tilde - col_cap_charge
    phi_vec = np.zeros(n_flights, dtype=np.float64)
    if n_cols > 0 and np.any(valid_col_mask):
        np.maximum.at(
            phi_vec,
            rmp.col_flight_idx[valid_col_mask],
            np.maximum(0.0, g_col[valid_col_mask]),
        )
    dual_sep_obj = float(np.sum(phi_vec) + np.dot(rmp.cap_rhs, cap_duals))
    rmp_dual_obj = float(np.sum(u_flight + phi_vec) + np.dot(rmp.cap_rhs, cap_duals))

    primal_x = np.zeros(n_cols, dtype=np.float64)
    primal_x[active_cols] = tilde_x_act
    if np.any(valid_col_mask):
        flight_mass = np.bincount(
            rmp.col_flight_idx[valid_col_mask],
            weights=primal_x[valid_col_mask],
            minlength=n_flights,
        )
        over_mask = flight_mass > 1.0 + 1e-12
        if np.any(over_mask):
            scale = np.where(over_mask, 1.0 / np.maximum(flight_mass, 1e-12), 1.0)
            primal_x[valid_col_mask] *= scale[rmp.col_flight_idx[valid_col_mask]]
            flight_mass = np.minimum(flight_mass, 1.0)
    else:
        flight_mass = np.zeros(n_flights, dtype=np.float64)

    x_sep_completed = primal_x.copy()
    for c_sel in sel_cols:
        f_pos = int(rmp.col_flight_idx[c_sel])
        if f_pos >= 0:
            x_sep_completed[c_sel] += max(0.0, 1.0 - float(flight_mass[f_pos]))
    obstacle_weights = 0.45 * x_hat_vec + 0.55 * x_sep_completed

    pos_rows = np.flatnonzero(cap_duals > 0.0).tolist()
    if rmp.cap_row_keys is not None:
        row_duals: dict[Any, float] = {
            rmp.cap_row_keys[r]: float(cap_duals[r]) for r in pos_rows
        }
    else:
        row_duals = {int(r): float(cap_duals[r]) for r in pos_rows}

    return DayRaghavanSeparationLpResult(
        status=status,
        backend=actual_backend,
        active_cols=n_act,
        bindable_rows=n_b,
        primal_sep_objective=primal_sep_obj,
        dual_sep_objective=dual_sep_obj,
        rmp_dual_objective=rmp_dual_obj,
        row_duals=row_duals,
        cap_duals=cap_duals,
        residual_flight_duals={
            int(fid): float(phi_vec[i]) for i, fid in enumerate(rmp.flight_ids)
        },
        flight_duals={
            int(fid): float(u_flight[i] + phi_vec[i]) for i, fid in enumerate(rmp.flight_ids)
        },
        primal_x=primal_x,
        obstacle_weights=obstacle_weights,
        solve_s=time.monotonic() - started,
    )


def compute_day_raghavan_prices_from_master(
    master: RestrictedMaster,
    selection: Mapping[int, Column],
    *,
    add_missing_columns: bool = False,
    **kwargs: Any,
) -> DayRaghavanResult:
    """Resolve an integer schedule on a :class:`RestrictedMaster` and run Day-Raghavan pricing.

    Parameters
    ------------
    - master (RestrictedMaster): restricted master owning columns, rows, and fixed loads.
    - selection (Mapping[int, Column]): baseline integer schedule keyed by ``flight_id``.
    - add_missing_columns (bool): forward to :func:`resolve_selection_indices` when post-IP
      repaired columns must be inserted before extracting the RMP matrix.
    - **kwargs (Any): keyword arguments forwarded to :func:`compute_day_raghavan_prices`.

    Return
    --------
    - output (DayRaghavanResult): core payments, separated cuts, per-round trace, and certificates.
    """
    sel_cols = resolve_selection_indices(master, selection, add_missing=add_missing_columns)
    rmp = extract_rmp_matrix(master)
    return compute_day_raghavan_prices(rmp, sel_cols, **kwargs)


__all__ = [
    "CoreConstraintCut",
    "DayRaghavanResult",
    "DayRaghavanRoundRecord",
    "DayRaghavanSeparationLpResult",
    "FlightCorePriceRecord",
    "compute_day_raghavan_prices",
    "compute_day_raghavan_prices_from_master",
    "solve_day_raghavan_separation_lp",
]
