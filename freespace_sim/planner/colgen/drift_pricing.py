"""DRIFT LP-dual space-time cell pricing, VCG externality evaluation, and core-excess bounds.

Implements the pricing and core-bound audit formulas from the DRIFT formulation over
either a live :class:`RestrictedMaster` or an archived CSR master matrix:

- ``p_f = min(v_{r_f}, sum_{s in r_f} y_s)`` for assigned flights (``0`` if unassigned).
- ``u_f = v_{r_f} - p_f = max(0, v_{r_f} - sum_{s in r_f} y_s)`` recognized surplus.
- ``p_f^VCG(x_hat) = w(F \\ {f}) - sum_{g != f} v_{r_g} x_hat_{r_g}`` and its exact
  equivalence to the ``(N - 1)``-flight blocking-coalition core excess ``e(F \\ {f}, x_hat, p)``.
- Alternative dual-selection rules on the degenerate LP dual polyhedron, rank-1 cell-triple
  and conflict-clique valid cuts, and Ruleset 1 surplus-maximizing IP tie-breaking.
"""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp, linprog
from scipy.sparse import csc_matrix, csr_matrix, diags, vstack

from .master import RestrictedMaster, _row_sort_key, gurobi_threads
from .network import RowKey
from .translate import Column

if TYPE_CHECKING:
    from .day_raghavan import (
        CoreConstraintCut,
        DayRaghavanResult,
        DayRaghavanRoundRecord,
        DayRaghavanSeparationLpResult,
        FlightCorePriceRecord,
        compute_day_raghavan_prices,
        compute_day_raghavan_prices_from_master,
        solve_day_raghavan_separation_lp,
    )

_TOL = 1e-7
_SUPPORT_TOL = 1e-3
_OPTIMAL_FACE_REL_TOL = 1e-7
_DUAL_PIN_REL_TOL = 1e-9
_VALID_DUAL_RULES = frozenset({
    "barrier",
    "crossover",
    "min_norm",
    "min_price",
    "max_assigned_price",
})


@dataclass(frozen=True, slots=True)
class RmpMatrix:
    """Immutable CSR representation of a restricted master problem (maximize sense).

    Attributes
    ------------
    - a_cap (csr_matrix): binary capacity incidence matrix of shape ``(n_cap_rows, n_cols)``.
    - cap_rhs (np.ndarray): effective row capacities ``B_s = cap(s) - fixed_load(s)``.
    - cap_row_keys (tuple[RowKey, ...] | None): optional capacity ``RowKey`` identifiers.
    - flight_ids (tuple[int, ...]): ordered unique flight IDs ``F``.
    - col_flight_idx (np.ndarray): ``int32`` mapping each column to its flight index in
      ``flight_ids``.
    - objectives (np.ndarray): ``float64`` maximize values ``v_r = M - c_r`` per column.
    - benefit (float): per-flight denial penalty / service benefit ``M``.
    - a_cap_csc (csc_matrix | None): optional precomputed CSC view of ``a_cap``.
    """

    a_cap: csr_matrix
    cap_rhs: np.ndarray
    cap_row_keys: tuple[RowKey, ...] | None
    flight_ids: tuple[int, ...]
    col_flight_idx: np.ndarray
    objectives: np.ndarray
    benefit: float
    a_cap_csc: csc_matrix | None = None

    def csc(self) -> csc_matrix:
        """Return a cached CSC view of ``a_cap`` (converting once when absent)."""
        return self.a_cap_csc if self.a_cap_csc is not None else self.a_cap.tocsc()


@dataclass(frozen=True, slots=True)
class FlightPriceRecord:
    """Per-flight LP-dual pricing breakdown for one integer schedule.

    Attributes
    ------------
    - flight_id (int): flight identifier.
    - assigned (bool): True iff the integer schedule assigns a route to this flight.
    - route_value (float): ``v_{r_f} = M - c_{r_f}`` if assigned, else ``0.0``.
    - route_cost (float): weighted route cost ``c_{r_f}`` if assigned, else ``0.0``.
    - raw_dual_cost (float): uncapped sum ``sum_{s in r_f} y_s`` if assigned, else ``0.0``.
    - drift_price (float): ``min(v_{r_f}, sum_{s in r_f} y_s)`` if assigned, else ``0.0``.
    - recognized_surplus (float): ``u_f = route_value - drift_price``.
    - lp_flight_dual (float | None): RMP LP flight surplus dual ``pi_f`` if provided.
    - rmp_pi_hat (float | None): ``max(0, max_{r in R_f^tau} (v_r - sum_{s in r} y_s))`` if
      evaluated over an RMP pool.
    - capped_by_value (bool): True iff ``assigned`` and ``raw_dual_cost > route_value``.
    """

    flight_id: int
    assigned: bool
    route_value: float
    route_cost: float
    raw_dual_cost: float
    drift_price: float
    recognized_surplus: float
    lp_flight_dual: float | None = None
    rmp_pi_hat: float | None = None
    capped_by_value: bool = False


@dataclass(frozen=True, slots=True)
class DriftPricingResult:
    """Cohort-wide DRIFT LP-dual pricing outcome and core-bound certificates.

    Attributes
    ------------
    - records (dict[int, FlightPriceRecord]): per-flight pricing records keyed by ``flight_id``.
    - total_welfare (float): ``w_hat = sum_f v_{r_f}``.
    - total_cost_incl_denials (float): ``N * M - w_hat``.
    - total_drift_revenue (float): ``sum_f p_f``.
    - total_recognized_surplus (float): ``sum_f u_f``.
    - dual_capacity_revenue (float | None): ``sum_s B_s y_s`` when capacity matrix/duals known.
    - rmp_dual_bound (float | None): ``sum_f rmp_pi_hat_f + sum_s B_s y_s`` when known.
    - rmp_integrality_gap (float | None): ``z_lp - w_hat`` when ``rmp_lp_objective`` is known.
    - lambda_lp (float | None): global LP gap ``UB - z_lp`` when global UB and LP obj known.
    - lambda_ip (float | None): global IP gap ``UB - w_hat`` when global UB is known.
    - assumption_u_bound_ok (bool | None): True iff Assumption 1 holds on RMP columns within tol.
    - individual_rationality_ok (bool): True iff ``u_f >= -1e-9`` for every flight.
    - zero_priced_assigned (int): number of assigned flights charged ``p_f <= 1e-6``.
    - capped_assigned (int): number of assigned flights capped at ``v_{r_f}``.
    """

    records: dict[int, FlightPriceRecord]
    total_welfare: float
    total_cost_incl_denials: float
    total_drift_revenue: float
    total_recognized_surplus: float
    dual_capacity_revenue: float | None
    rmp_dual_bound: float | None
    rmp_integrality_gap: float | None
    lambda_lp: float | None
    lambda_ip: float | None
    assumption_u_bound_ok: bool | None
    individual_rationality_ok: bool
    zero_priced_assigned: int
    capped_assigned: int


@dataclass(frozen=True, slots=True)
class LpFractionalitySummary:
    """LP solution concentration and fractionality diagnostics over an RMP pool.

    Attributes
    ------------
    - n_flights (int): total flight count ``|F|``.
    - n_columns (int): column count in the RMP pool.
    - n_fractional_columns (int): columns with ``tol < x_r < 1 - tol``.
    - lp_unserved_mass (float): ``n_flights - sum_r x_r``.
    - integral_flights (int): flights with ``peak >= 1 - tol`` or ``mass <= tol``.
    - split_flights_1pct (int): flights with at least two columns carrying ``x_r > 0.01``.
    - split_flights_5pct (int): flights with at least two columns carrying ``x_r > 0.05``.
    - median_peak_weight (float): median across flights of ``max_{r in R_f} x_r``.
    - mean_peak_weight (float): mean across flights of ``max_{r in R_f} x_r``.
    - flight_mass (np.ndarray): per-flight total LP weight.
    - flight_peak_weight (np.ndarray): per-flight maximum column LP weight.
    - flight_support_size (np.ndarray): per-flight count of columns with ``x_r > tol``.
    - selected_route_lp_weight (np.ndarray | None): LP weight on each flight's integer route.
    """

    n_flights: int
    n_columns: int
    n_fractional_columns: int
    lp_unserved_mass: float
    integral_flights: int
    split_flights_1pct: int
    split_flights_5pct: int
    median_peak_weight: float
    mean_peak_weight: float
    flight_mass: np.ndarray
    flight_peak_weight: np.ndarray
    flight_support_size: np.ndarray
    selected_route_lp_weight: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class DualSolution:
    """Solved RMP LP primal/dual solution under a named dual-selection rule.

    Attributes
    ------------
    - rule (str): requested dual-selection rule name.
    - selection_status (str): backend status of the dual-selection solve.
    - backend (str): ``"gurobi"`` or ``"highs"``.
    - lp_objective (float): optimal LP objective ``z*``.
    - dual_objective (float): ``sum_f pi_f + sum_s B_s y_s`` of the returned duals.
    - x (np.ndarray): primal LP weights of shape ``(n_cols,)``.
    - flight_duals (np.ndarray): per-flight duals ``pi_f >= 0`` of shape ``(n_flights,)``.
    - cap_duals (np.ndarray): per-row capacity duals ``y_s >= 0`` of shape ``(n_cap_rows,)``.
    - solve_s (float): total wall seconds for primal LP and dual selection.
    - slacks (np.ndarray | None): optional constraint slacks from the base LP solve, enabling
      cached secondary dual selection without re-solving the base LP.
    """

    rule: str
    selection_status: str
    backend: str
    lp_objective: float
    dual_objective: float
    x: np.ndarray
    flight_duals: np.ndarray
    cap_duals: np.ndarray
    solve_s: float
    slacks: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class CutTightenedLpResult:
    """LP tightening result after separating rank-1 cell-triple and clique valid cuts.

    Attributes
    ------------
    - base_lp_objective (float): original RMP LP objective ``z_base``.
    - tightened_lp_objective (float): cut-tightened LP objective ``z_cut``.
    - n_cell_triple_cuts (int): number of rank-1 capacity-1 cell-triple cuts added.
    - n_clique_cuts (int): number of pairwise-conflict clique cuts added.
    - rounds_run (int): separation rounds executed.
    - a_cuts (csr_matrix): binary incidence matrix of added cuts, shape ``(n_cuts, n_cols)``.
    - cut_types (tuple[str, ...]): ``"cell_triple"`` or ``"clique"`` per cut row.
    - x (np.ndarray): tightened LP primal weights.
    - flight_duals (np.ndarray): tightened flight duals ``pi_f``.
    - cap_duals (np.ndarray): tightened space-time cell duals ``y_s``.
    - cut_duals (np.ndarray): tightened cut duals ``mu_K`` (one per cut row, RHS ``1``).
    - cell_only_pricing (DriftPricingResult | None): DRIFT prices using ``cap_duals`` alone.
    - cell_plus_cut_pricing (DriftPricingResult | None): DRIFT prices including ``cut_duals``.
    - solve_s (float): wall seconds spent in separation and re-solves.
    """

    base_lp_objective: float
    tightened_lp_objective: float
    n_cell_triple_cuts: int
    n_clique_cuts: int
    rounds_run: int
    a_cuts: csr_matrix
    cut_types: tuple[str, ...]
    x: np.ndarray
    flight_duals: np.ndarray
    cap_duals: np.ndarray
    cut_duals: np.ndarray
    cell_only_pricing: DriftPricingResult | None
    cell_plus_cut_pricing: DriftPricingResult | None
    solve_s: float


@dataclass(frozen=True, slots=True)
class FlightVcgRecord:
    """Per-flight RMP VCG comparison and exact four-term gap decomposition.

    On a fixed pool ``R^tau`` with optimal LP dual ``(pi, y)``,
    ``vcg - drift == term_a - term_d - term_b - term_c``.

    Attributes
    ------------
    - flight_id (int): flight identifier.
    - assigned (bool): True iff ``x_hat`` serves this flight.
    - route_value (float): ``v_{r_f}`` if assigned, else ``0.0``.
    - drift_price (float): charged DRIFT LP-dual price ``p_f``.
    - vcg_price_lb (float): lower bound ``w_LB(F \\ {f}) - sum_{g != f} v_{r_g} x_hat_g``.
    - vcg_price_ub (float): upper bound ``min(w_UB(F \\ {f}), z(F \\ {f})) - w_others``.
    - ip_optimal (bool): True iff the ``F \\ {f}`` MIP solved to tolerance.
    - lp_vcg_price (float | None): continuous LP-VCG price
      ``z(F \\ {f}) - (z(F) - v_{r_f})`` when ``compute_lp_vcg=True``.
    - coalition_excess_lb (float): ``vcg_price_lb - drift_price == e(F \\ {f}, x_hat, p)_LB``.
    - coalition_excess_ub (float): ``vcg_price_ub - drift_price == e(F \\ {f}, x_hat, p)_UB``.
    - underpriced_strictly (bool): True iff ``coalition_excess_lb > 1e-5``.
    - term_a_f_integrality_gap (float | None): ``z(F) - w_hat``.
    - term_d_minus_f_integrality_gap (float | None): ``z(F \\ {f}) - w_LB(F \\ {f})``.
    - term_b_surplus_regret (float | None): ``pi_f - u_hat_f``.
    - term_c_dual_slack (float | None): ``z(F) - pi_f - z(F \\ {f})``.
    - fast_exact_skip (bool): True iff flight ``f`` claimed no shared row and skipped MIP.
    """

    flight_id: int
    assigned: bool
    route_value: float
    drift_price: float
    vcg_price_lb: float
    vcg_price_ub: float
    ip_optimal: bool
    lp_vcg_price: float | None
    coalition_excess_lb: float
    coalition_excess_ub: float
    underpriced_strictly: bool
    term_a_f_integrality_gap: float | None
    term_d_minus_f_integrality_gap: float | None
    term_b_surplus_regret: float | None
    term_c_dual_slack: float | None
    fast_exact_skip: bool = False


@dataclass(frozen=True, slots=True)
class VcgEvaluationResult:
    """Cohort-wide RMP VCG evaluation summary against DRIFT LP-dual prices.

    Attributes
    ------------
    - records (dict[int, FlightVcgRecord]): per-evaluated-flight VCG and excess metrics.
    - baseline_welfare (float): ``w_hat`` of the evaluated integer allocation.
    - lp_objective (float | None): ``z(F)`` when LP-VCG was solved.
    - total_drift_revenue_evaluated (float): sum of ``drift_price`` over evaluated flights.
    - total_vcg_lb_evaluated (float): sum of ``vcg_price_lb`` over evaluated flights.
    - total_vcg_ub_evaluated (float): sum of ``vcg_price_ub`` over evaluated flights.
    - n_underpriced_strict (int): count of evaluated flights with ``vcg_lb - drift > 1e-5``.
    - max_coalition_excess_lb (float): ``max_f (vcg_lb - drift)`` across evaluated flights.
    - max_coalition_excess_ub (float): ``max_f (vcg_ub - drift)`` across evaluated flights.
    - n_mip_optimal (int): number of evaluated flights solved to MIP optimality.
    - solve_s (float): total evaluation wall seconds.
    """

    records: dict[int, FlightVcgRecord]
    baseline_welfare: float
    lp_objective: float | None
    total_drift_revenue_evaluated: float
    total_vcg_lb_evaluated: float
    total_vcg_ub_evaluated: float
    n_underpriced_strict: int
    max_coalition_excess_lb: float
    max_coalition_excess_ub: float
    n_mip_optimal: int
    solve_s: float


def _import_gurobi() -> Any | None:
    """Return ``gurobipy`` if installed and backed by a working license, else ``None``."""
    try:
        import gurobipy as gp

        probe = gp.Model()
        probe.dispose()
        return gp
    except Exception:
        return None


def _flight_cover_matrix(rmp: RmpMatrix) -> csr_matrix:
    """Build the ``(n_flights, n_cols)`` binary flight-cover matrix."""
    n_flights = len(rmp.flight_ids)
    n_cols = int(rmp.objectives.size)
    mask = rmp.col_flight_idx >= 0
    cols = np.flatnonzero(mask)
    rows = rmp.col_flight_idx[mask]
    data = np.ones(cols.size, dtype=np.float64)
    mat = csr_matrix((data, (rows, cols)), shape=(n_flights, n_cols))
    mat.sort_indices()
    return mat


def _validate_selected_cols(rmp: RmpMatrix, selected_col_indices: Sequence[int]) -> np.ndarray:
    """Validate selected column indices for uniqueness, one-per-flight, and capacity."""
    n_cols = int(rmp.objectives.size)
    idx = np.asarray(list(selected_col_indices), dtype=np.int64)
    if idx.size == 0:
        return idx
    if np.any(idx < 0) or np.any(idx >= n_cols):
        raise IndexError("selected column index out of range")
    if len(set(idx.tolist())) != idx.size:
        raise ValueError("duplicate column index in selected_col_indices")
    f_idx = rmp.col_flight_idx[idx]
    if np.any(f_idx < 0):
        raise ValueError("selected column does not map to a known flight")
    if len(set(f_idx.tolist())) != f_idx.size:
        raise ValueError("selected_col_indices assigns more than one column to one flight")
    x = np.zeros(n_cols, dtype=np.float64)
    x[idx] = 1.0
    if rmp.a_cap.shape[0] > 0:
        loads = np.asarray(rmp.a_cap @ x).ravel()
        over = loads - rmp.cap_rhs
        if np.any(over > _TOL):
            worst = float(over.max())
            raise ValueError(f"selected_col_indices violates capacity by {worst:.6g}")
    return idx


def extract_rmp_matrix(
    master: RestrictedMaster,
    *,
    materialize_bindable: bool = True,
    sync_backend: bool = True,
    include_row_keys: bool = True,
) -> RmpMatrix:
    """Extract capacity CSR constraints and objectives from a :class:`RestrictedMaster`.

    Parameters
    ------------
    - master (RestrictedMaster): restricted master owning columns, rows, and fixed loads.
    - materialize_bindable (bool): include all bindable capacity rows in ``a_cap``.
    - sync_backend (bool): when True and ``materialize_bindable`` is True, materialize
      missing bindable rows onto ``master._backend``; when False, read them directly
      from ``master._bindable`` without mutating ``master._backend`` or ``master._materialized``.
    - include_row_keys (bool): when False on ``materialize_bindable=True, sync_backend=False``,
      build ``a_cap_csc`` and ``a_cap`` directly from ``master``'s append-only integer CSR
      buffers without sorting Python ``RowKey`` tuples, leaving ``cap_row_keys=None``.

    Return
    --------
    - output (RmpMatrix): immutable CSR master representation in maximize sense.
    """
    if materialize_bindable and sync_backend:
        master.materialize_bindable_rows()
    if (
        not include_row_keys
        and materialize_bindable
        and not sync_backend
        and hasattr(master, "_bindable_rids")
        and hasattr(master, "_csr_row_caps")
    ):
        csr_offsets, csr_indices, col_flight_idx, objectives, _ = master._csr_arrays()
        n_cols = int(objectives.size)
        n_all_rows = len(master._csr_row_caps)
        flight_ids = tuple(master.flight_ids)
        rid_set: set[int] = set(master._bindable_rids)
        empty_rhs: list[float] = []
        cols_by_row = master._columns_by_row
        mat_rows = master._materialized
        if mat_rows:
            for row, rhs in mat_rows.items():
                bucket = cols_by_row.get(row)
                if bucket is not None:
                    rid_set.add(int(bucket.rid))  # type: ignore[attr-defined]
                else:
                    empty_rhs.append(float(rhs))
        if len(master._bindable) > len(master._bindable_rids):
            for row in master._bindable:
                if row in mat_rows or row in cols_by_row:
                    continue
                rhs = float(master.row_index.cap(row) - master.fixed_loads.get(row, 0))
                if rhs < 0.0:
                    raise ValueError(f"fixed load exceeds capacity for row {row!r}")
                empty_rhs.append(rhs)

        n_rows_with_cols = len(rid_set)
        n_rows_total = n_rows_with_cols + len(empty_rhs)
        if n_rows_with_cols == 0 or n_cols == 0:
            a_cap_csc = csc_matrix((n_rows_total, n_cols), dtype=np.float64)
            cap_rhs = (
                np.asarray(empty_rhs, dtype=np.float64)
                if empty_rhs
                else np.empty(0, dtype=np.float64)
            )
        else:
            selected_rids = np.asarray(sorted(rid_set), dtype=np.int32)
            rem_all = master._initial_rem_caps()
            if np.any(rem_all[selected_rids] < 0):
                bad_rid = int(selected_rids[int(np.flatnonzero(rem_all[selected_rids] < 0)[0])])
                bad_row = master._csr_row_keys[bad_rid]
                raise ValueError(f"fixed load exceeds capacity for row {bad_row!r}")
            rhs_active = rem_all[selected_rids].astype(np.float64)
            cap_rhs = (
                np.concatenate([rhs_active, np.asarray(empty_rhs, dtype=np.float64)])
                if empty_rhs
                else rhs_active
            )
            remap = np.full(n_all_rows, -1, dtype=np.int32)
            remap[selected_rids] = np.arange(n_rows_with_cols, dtype=np.int32)
            mapped = remap[csr_indices]
            keep_mask = mapped >= 0
            kept_rows = mapped[keep_mask]
            cs = np.empty(keep_mask.size + 1, dtype=np.int64)
            cs[0] = 0
            np.cumsum(keep_mask, out=cs[1:])
            offsets_i64 = csr_offsets.astype(np.int64, copy=False)
            col_counts = cs[offsets_i64[1:]] - cs[offsets_i64[:-1]]
            csc_indptr = np.empty(n_cols + 1, dtype=np.int64)
            csc_indptr[0] = 0
            np.cumsum(col_counts, out=csc_indptr[1:])
            data = np.ones(kept_rows.size, dtype=np.float64)
            a_cap_csc = csc_matrix((data, kept_rows, csc_indptr), shape=(n_rows_total, n_cols))
            a_cap_csc.sort_indices()
        a_cap = a_cap_csc.tocsr()
        return RmpMatrix(
            a_cap=a_cap,
            cap_rhs=cap_rhs,
            cap_row_keys=None,
            flight_ids=flight_ids,
            col_flight_idx=col_flight_idx.copy(),
            objectives=objectives.copy(),
            benefit=float(master.params.M),
            a_cap_csc=a_cap_csc,
        )

    columns = master._columns
    n_cols = len(columns)
    flight_ids = tuple(master.flight_ids)
    col_flight_idx = np.asarray(
        [master._flight_to_idx[col.flight_id] for col in columns],
        dtype=np.int32,
    )
    objectives = np.asarray(master._objectives, dtype=np.float64)
    candidate_rows = (
        set(master._materialized) | set(master._bindable)
        if (materialize_bindable and not sync_backend)
        else master._materialized
    )
    row_keys = tuple(
        row
        for _, row in sorted(
            ((_row_sort_key(row), row) for row in candidate_rows),
            key=lambda item: item[0],
        )
    )
    indptr = np.empty(len(row_keys) + 1, dtype=np.int64)
    indptr[0] = 0
    col_chunks: list[np.ndarray] = []
    cap_rhs = np.empty(len(row_keys), dtype=np.float64)
    nnz = 0
    for row_pos, row in enumerate(row_keys):
        if row in master._materialized:
            rhs = float(master._materialized[row])
        else:
            rhs = float(master.row_index.cap(row) - master.fixed_loads.get(row, 0))
            if rhs < 0.0:
                raise ValueError(f"fixed load exceeds capacity for row {row!r}")
        cap_rhs[row_pos] = rhs
        indices = tuple(master._columns_by_row.get(row, ()))
        if indices:
            arr = np.asarray(indices, dtype=np.int32)
            col_chunks.append(arr)
            nnz += arr.size
        indptr[row_pos + 1] = nnz
    if nnz > 0:
        indices_arr = np.concatenate(col_chunks)
        data = np.ones(nnz, dtype=np.float64)
    else:
        indices_arr = np.empty(0, dtype=np.int32)
        data = np.empty(0, dtype=np.float64)
    a_cap = csr_matrix((data, indices_arr, indptr), shape=(len(row_keys), n_cols))
    a_cap.sort_indices()
    return RmpMatrix(
        a_cap=a_cap,
        cap_rhs=cap_rhs,
        cap_row_keys=row_keys if include_row_keys else None,
        flight_ids=flight_ids,
        col_flight_idx=col_flight_idx,
        objectives=objectives,
        benefit=float(master.params.M),
    )


def resolve_selection_indices(
    master: RestrictedMaster,
    selection: Mapping[int, Column],
    *,
    add_missing: bool = False,
) -> list[int]:
    """Map an integer ``flight_id -> Column`` schedule to dense ``RestrictedMaster`` indices.

    Parameters
    ------------
    - master (RestrictedMaster): restricted master owning the column pool.
    - selection (Mapping[int, Column]): selected column per served flight.
    - add_missing (bool): when True, insert post-IP repaired columns absent from ``master``
      before returning their dense indices; when False, raise ``KeyError``.

    Return
    --------
    - output (list[int]): dense column indices in ``master.flight_ids`` order.
    """
    indices: list[int] = []
    for fid in master.flight_ids:
        col = selection.get(fid)
        if col is None:
            continue
        idx = master._column_indices.get(col)
        if idx is None:
            if not add_missing:
                raise KeyError(col)
            idx = master.add_column(col)
        indices.append(idx)
    return indices


def rmp_matrix_from_full_csr(
    a_full: csr_matrix,
    rhs_full: Sequence[float],
    flight_row_indices: Sequence[int],
    col_flight_ids: Sequence[int],
    objectives: Sequence[float],
    *,
    benefit: float = 10_000.0,
    flight_ids: Sequence[int] | None = None,
) -> RmpMatrix:
    """Build an :class:`RmpMatrix` from an archived full LP/IP constraint matrix.

    Parameters
    ------------
    - a_full (csr_matrix): full constraint matrix containing both flight and capacity rows.
    - rhs_full (Sequence[float]): RHS vector aligned with ``a_full`` rows.
    - flight_row_indices (Sequence[int]): row indices in ``a_full`` corresponding to flight
      cover rows ``sum_{r in R_F(f)} x_r <= 1``.
    - col_flight_ids (Sequence[int]): owning flight ID per column.
    - objectives (Sequence[float]): maximize objective ``v_r = M - c_r`` per column.
    - benefit (float): per-flight service benefit ``M``.
    - flight_ids (Sequence[int] | None): optional explicit ordered flight ID tuple.

    Return
    --------
    - output (RmpMatrix): immutable CSR master representation containing capacity rows only.
    """
    rhs_arr = np.asarray(rhs_full, dtype=np.float64)
    col_fids = np.asarray(list(col_flight_ids), dtype=np.int64)
    obj_arr = np.asarray(objectives, dtype=np.float64)
    if a_full.shape != (rhs_arr.size, obj_arr.size) or col_fids.size != obj_arr.size:
        raise ValueError("archived matrix, rhs, col_flight_ids, and objectives shapes do not align")
    flight_row_set = set(int(i) for i in flight_row_indices)
    if flight_ids is None:
        ordered_fids: list[int] = []
        seen_fids: set[int] = set()
        for r_idx in flight_row_indices:
            row = a_full[int(r_idx)]
            if row.indices.size > 0:
                fids_in_row = {int(col_fids[c]) for c in row.indices}
                if len(fids_in_row) != 1:
                    raise ValueError(f"flight row {r_idx} spans multiple flights: {fids_in_row}")
                fid = next(iter(fids_in_row))
                if fid not in seen_fids:
                    ordered_fids.append(fid)
                    seen_fids.add(fid)
        for fid in np.unique(col_fids):
            fid_int = int(fid)
            if fid_int not in seen_fids:
                ordered_fids.append(fid_int)
                seen_fids.add(fid_int)
        norm_flight_ids = tuple(ordered_fids)
    else:
        norm_flight_ids = tuple(int(fid) for fid in flight_ids)
    fid_to_idx = {fid: idx for idx, fid in enumerate(norm_flight_ids)}
    col_flight_idx = np.asarray([fid_to_idx.get(int(fid), -1) for fid in col_fids], dtype=np.int32)
    cap_rows = np.array([i for i in range(rhs_arr.size) if i not in flight_row_set], dtype=np.int64)
    a_cap = a_full[cap_rows, :].tocsr() if cap_rows.size > 0 else csr_matrix((0, obj_arr.size))
    a_cap.sort_indices()
    cap_rhs = rhs_arr[cap_rows] if cap_rows.size > 0 else np.empty(0, dtype=np.float64)
    return RmpMatrix(
        a_cap=a_cap,
        cap_rhs=cap_rhs,
        cap_row_keys=None,
        flight_ids=norm_flight_ids,
        col_flight_idx=col_flight_idx,
        objectives=obj_arr,
        benefit=float(benefit),
    )


def _assemble_drift_pricing(
    flight_ids: Sequence[int],
    benefit: float,
    assigned_mask: np.ndarray,
    route_values: np.ndarray,
    raw_dual_costs: np.ndarray,
    *,
    lp_flight_duals: np.ndarray | None,
    rmp_pi_hats: np.ndarray | None,
    dual_capacity_revenue: float | None,
    rmp_lp_objective: float | None,
    global_upper_bound: float | None,
) -> DriftPricingResult:
    """Assemble per-flight and cohort-level DRIFT pricing diagnostics."""
    records: dict[int, FlightPriceRecord] = {}
    total_welfare = 0.0
    total_revenue = 0.0
    total_surplus = 0.0
    zero_priced = 0
    capped_assigned = 0
    min_surplus = math.inf
    max_assumption_gap = -math.inf

    for i, fid in enumerate(flight_ids):
        is_assigned = bool(assigned_mask[i])
        val = float(route_values[i]) if is_assigned else 0.0
        cost = float(benefit - val) if is_assigned else 0.0
        raw_y = float(raw_dual_costs[i]) if is_assigned else 0.0
        price = min(val, raw_y) if is_assigned else 0.0
        surplus = val - price if is_assigned else 0.0
        capped = is_assigned and raw_y > val + 1e-9
        lp_pi = None if lp_flight_duals is None else float(lp_flight_duals[i])
        pi_hat = None if rmp_pi_hats is None else float(rmp_pi_hats[i])

        records[int(fid)] = FlightPriceRecord(
            flight_id=int(fid),
            assigned=is_assigned,
            route_value=val,
            route_cost=cost,
            raw_dual_cost=raw_y,
            drift_price=price,
            recognized_surplus=surplus,
            lp_flight_dual=lp_pi,
            rmp_pi_hat=pi_hat,
            capped_by_value=capped,
        )
        total_welfare += val
        total_revenue += price
        total_surplus += surplus
        min_surplus = min(min_surplus, surplus)
        if is_assigned and price <= 1e-6:
            zero_priced += 1
        if capped:
            capped_assigned += 1
        if pi_hat is not None:
            max_assumption_gap = max(max_assumption_gap, surplus - pi_hat)

    rmp_dual_bound: float | None = None
    if rmp_pi_hats is not None and dual_capacity_revenue is not None:
        rmp_dual_bound = float(np.sum(rmp_pi_hats) + dual_capacity_revenue)

    rmp_gap = None if rmp_lp_objective is None else float(rmp_lp_objective - total_welfare)
    lambda_lp = (
        None
        if (global_upper_bound is None or rmp_lp_objective is None)
        else float(global_upper_bound - rmp_lp_objective)
    )
    lambda_ip = None if global_upper_bound is None else float(global_upper_bound - total_welfare)
    assumption_ok = None if rmp_pi_hats is None else bool(max_assumption_gap <= 1e-6)
    return DriftPricingResult(
        records=records,
        total_welfare=total_welfare,
        total_cost_incl_denials=len(flight_ids) * float(benefit) - total_welfare,
        total_drift_revenue=total_revenue,
        total_recognized_surplus=total_surplus,
        dual_capacity_revenue=dual_capacity_revenue,
        rmp_dual_bound=rmp_dual_bound,
        rmp_integrality_gap=rmp_gap,
        lambda_lp=lambda_lp,
        lambda_ip=lambda_ip,
        assumption_u_bound_ok=assumption_ok,
        individual_rationality_ok=bool(min_surplus >= -1e-9),
        zero_priced_assigned=zero_priced,
        capped_assigned=capped_assigned,
    )


def compute_drift_prices(
    flight_ids: Sequence[int],
    selection: Mapping[int, Column],
    row_duals: Mapping[RowKey, float],
    *,
    benefit: float = 10_000.0,
    flight_duals: Mapping[int, float] | None = None,
    master: RestrictedMaster | None = None,
    rmp_lp_objective: float | None = None,
    global_upper_bound: float | None = None,
) -> DriftPricingResult:
    """Compute DRIFT LP-dual prices ``p_f = min(v_{r_f}, sum_{s in r_f} y_s)`` for a schedule.

    Parameters
    ------------
    - flight_ids (Sequence[int]): ordered full cohort flight identifiers ``F``.
    - selection (Mapping[int, Column]): assigned integer route per served flight.
    - row_duals (Mapping[RowKey, float]): space-time capacity duals ``y_s``.
    - benefit (float): service benefit / denial penalty ``M``.
    - flight_duals (Mapping[int, float] | None): optional LP flight surplus duals ``pi_f``.
    - master (RestrictedMaster | None): optional master used to compute ``sum_s B_s y_s`` and
      RMP-pool ``pi_hat_f(y)`` for Assumption 1 verification.
    - rmp_lp_objective (float | None): optional final RMP LP objective ``z^{bar{tau}}``.
    - global_upper_bound (float | None): optional global Lagrangian upper bound.

    Return
    --------
    - output (DriftPricingResult): per-flight charges, surpluses, and core-bound summaries.
    """
    fids = tuple(int(fid) for fid in flight_ids)
    n = len(fids)
    clamped_duals = {row: max(0.0, float(val)) for row, val in row_duals.items()}
    assigned_mask = np.zeros(n, dtype=bool)
    route_values = np.zeros(n, dtype=np.float64)
    raw_dual_costs = np.zeros(n, dtype=np.float64)
    lp_fduals = (
        None
        if flight_duals is None
        else np.asarray([max(0.0, float(flight_duals.get(fid, 0.0))) for fid in fids], dtype=np.float64)
    )

    for i, fid in enumerate(fids):
        col = selection.get(fid)
        if col is None:
            continue
        assigned_mask[i] = True
        route_values[i] = float(benefit - col.delay_s)
        raw_dual_costs[i] = math.fsum(clamped_duals.get(row, 0.0) for row in col.claims)

    dual_cap_rev: float | None = None
    rmp_pi_hats: np.ndarray | None = None
    if master is not None:
        cap_terms = []
        for row, dual in clamped_duals.items():
            if dual <= 0.0:
                continue
            b_s = master.row_index.cap(row) - master.fixed_loads.get(row, 0)
            cap_terms.append(float(b_s) * dual)
        dual_cap_rev = math.fsum(cap_terms)
        rmp_pi_hats = np.zeros(n, dtype=np.float64)
        for i, fid in enumerate(fids):
            best_surplus = 0.0
            for col_idx in master._columns_by_flight.get(fid, ()):
                col = master._columns[col_idx]
                val = float(benefit - col.delay_s)
                y_sum = math.fsum(clamped_duals.get(row, 0.0) for row in col.claims)
                if val - y_sum > best_surplus:
                    best_surplus = val - y_sum
            rmp_pi_hats[i] = best_surplus

    return _assemble_drift_pricing(
        fids,
        float(benefit),
        assigned_mask,
        route_values,
        raw_dual_costs,
        lp_flight_duals=lp_fduals,
        rmp_pi_hats=rmp_pi_hats,
        dual_capacity_revenue=dual_cap_rev,
        rmp_lp_objective=rmp_lp_objective,
        global_upper_bound=global_upper_bound,
    )


def compute_drift_prices_from_matrix(
    rmp: RmpMatrix,
    selected_col_indices: Sequence[int],
    cap_duals: Sequence[float],
    *,
    flight_duals: Sequence[float] | None = None,
    rmp_lp_objective: float | None = None,
    global_upper_bound: float | None = None,
) -> DriftPricingResult:
    """Vectorized :func:`compute_drift_prices` directly over an :class:`RmpMatrix`.

    Parameters
    ------------
    - rmp (RmpMatrix): extracted RMP capacity matrix and column objectives.
    - selected_col_indices (Sequence[int]): chosen column indices defining ``x_hat``.
    - cap_duals (Sequence[float]): non-negative capacity duals ``y_s`` aligned with ``a_cap``.
    - flight_duals (Sequence[float] | None): optional flight duals ``pi_f`` aligned with
      ``rmp.flight_ids``.
    - rmp_lp_objective (float | None): optional RMP LP objective ``z^{bar{tau}}``.
    - global_upper_bound (float | None): optional global Lagrangian upper bound.

    Return
    --------
    - output (DriftPricingResult): per-flight charges, surpluses, and Assumption 1 audit.
    """
    y = np.maximum(np.asarray(cap_duals, dtype=np.float64), 0.0)
    if y.shape != (rmp.a_cap.shape[0],):
        raise ValueError(f"cap_duals must have shape ({rmp.a_cap.shape[0]},), got {y.shape}")
    sel_idx = _validate_selected_cols(rmp, selected_col_indices)

    col_dual_costs = (
        np.asarray(rmp.a_cap.T @ y, dtype=np.float64).ravel()
        if rmp.a_cap.shape[0] > 0
        else np.zeros(rmp.objectives.size, dtype=np.float64)
    )
    n_flights = len(rmp.flight_ids)
    assigned_mask = np.zeros(n_flights, dtype=bool)
    route_values = np.zeros(n_flights, dtype=np.float64)
    raw_dual_costs = np.zeros(n_flights, dtype=np.float64)
    for col_idx in sel_idx:
        f_pos = int(rmp.col_flight_idx[col_idx])
        assigned_mask[f_pos] = True
        route_values[f_pos] = float(rmp.objectives[col_idx])
        raw_dual_costs[f_pos] = float(col_dual_costs[col_idx])

    col_surpluses = np.maximum(rmp.objectives - col_dual_costs, 0.0)
    rmp_pi_hats = np.zeros(n_flights, dtype=np.float64)
    valid_cols = rmp.col_flight_idx >= 0
    if np.any(valid_cols):
        np.maximum.at(rmp_pi_hats, rmp.col_flight_idx[valid_cols], col_surpluses[valid_cols])

    lp_fduals = (
        None
        if flight_duals is None
        else np.maximum(np.asarray(flight_duals, dtype=np.float64), 0.0)
    )
    dual_cap_rev = float(np.dot(rmp.cap_rhs, y))
    return _assemble_drift_pricing(
        rmp.flight_ids,
        rmp.benefit,
        assigned_mask,
        route_values,
        raw_dual_costs,
        lp_flight_duals=lp_fduals,
        rmp_pi_hats=rmp_pi_hats,
        dual_capacity_revenue=dual_cap_rev,
        rmp_lp_objective=rmp_lp_objective,
        global_upper_bound=global_upper_bound,
    )


def summarize_lp_fractionality(
    x: Sequence[float],
    rmp: RmpMatrix,
    selected_col_indices: Sequence[int] | None = None,
    *,
    tol: float = 1e-6,
) -> LpFractionalitySummary:
    """Measure LP fractionality and per-flight route-splitting over an RMP solution.

    Parameters
    ------------
    - x (Sequence[float]): continuous LP column weights aligned with ``rmp.objectives``.
    - rmp (RmpMatrix): master flight mapping.
    - selected_col_indices (Sequence[int] | None): optional integer assignment columns.
    - tol (float): zero/one numerical threshold.

    Return
    --------
    - output (LpFractionalitySummary): column and flight concentration statistics.
    """
    weights = np.asarray(x, dtype=np.float64)
    n_cols = int(rmp.objectives.size)
    if weights.shape != (n_cols,):
        raise ValueError(f"x must have length {n_cols}, got {weights.size}")
    n_flights = len(rmp.flight_ids)
    clipped = np.maximum(weights, 0.0)
    valid = rmp.col_flight_idx >= 0
    f_idx = rmp.col_flight_idx[valid]
    w_valid = clipped[valid]

    flight_mass = np.bincount(f_idx, weights=w_valid, minlength=n_flights).astype(np.float64)
    flight_peak = np.zeros(n_flights, dtype=np.float64)
    np.maximum.at(flight_peak, f_idx, w_valid)
    support = np.bincount(f_idx[w_valid > tol], minlength=n_flights)
    split_1 = np.bincount(f_idx[w_valid > 0.01], minlength=n_flights)
    split_5 = np.bincount(f_idx[w_valid > 0.05], minlength=n_flights)
    integral = int(np.sum((flight_peak >= 1.0 - tol) | (flight_mass <= tol)))
    frac_cols = int(np.sum((weights > tol) & (weights < 1.0 - tol)))

    sel_lp_weights: np.ndarray | None = None
    if selected_col_indices is not None:
        sel_idx = _validate_selected_cols(rmp, selected_col_indices)
        sel_lp_weights = np.zeros(n_flights, dtype=np.float64)
        for col_idx in sel_idx:
            sel_lp_weights[int(rmp.col_flight_idx[col_idx])] = float(weights[col_idx])

    return LpFractionalitySummary(
        n_flights=n_flights,
        n_columns=n_cols,
        n_fractional_columns=frac_cols,
        lp_unserved_mass=float(n_flights - np.sum(weights)),
        integral_flights=integral,
        split_flights_1pct=int(np.sum(split_1 >= 2)),
        split_flights_5pct=int(np.sum(split_5 >= 2)),
        median_peak_weight=float(np.median(flight_peak)) if n_flights else 1.0,
        mean_peak_weight=float(np.mean(flight_peak)) if n_flights else 1.0,
        flight_mass=flight_mass,
        flight_peak_weight=flight_peak,
        flight_support_size=support.astype(np.int32),
        selected_route_lp_weight=sel_lp_weights,
    )


def _solve_secondary_dual_gurobi(
    gp: Any,
    f_mat: csr_matrix,
    a_cap: csr_matrix,
    cap_rhs: np.ndarray,
    objectives: np.ndarray,
    z_star: float,
    rule: str,
    *,
    x_primal: np.ndarray,
    slacks_all: np.ndarray,
    selected_col_indices: Sequence[int] | None,
    threads: int,
) -> tuple[str, np.ndarray, np.ndarray]:
    """Solve the secondary optimal-face / pinned dual selection LP or QP in Gurobi."""
    n_flights, n_cols = f_mat.shape
    n_cap = a_cap.shape[0]
    a_all = vstack([f_mat, a_cap], format="csr")
    rhs_all = np.concatenate([np.ones(n_flights, dtype=np.float64), cap_rhs])
    cols = a_all.T.tocsr()

    def _run_pinned_dual(method: int, q_diag: np.ndarray | None, lin_obj: np.ndarray, sense: int) -> tuple[str, np.ndarray, np.ndarray]:
        dual = gp.Model("drift-dual-select")
        try:
            dual.Params.OutputFlag = 0
            dual.Params.Threads = threads
            dual.Params.Seed = 0
            dual.Params.Method = method
            if method == 2:
                dual.Params.Crossover = 0
            y = dual.addMVar(rhs_all.size, lb=0.0)
            dual.addMConstr(cols, y, gp.GRB.GREATER_EQUAL, objectives)
            pin = z_star + _DUAL_PIN_REL_TOL * max(1.0, abs(z_star))
            dual.addMConstr(rhs_all.reshape(1, -1), y, gp.GRB.LESS_EQUAL, np.array([pin]))
            q_mat = None if q_diag is None else diags(q_diag).tocsr()
            dual.setMObjective(q_mat, lin_obj, 0.0, sense=sense)
            dual.optimize()
            if dual.Status != gp.GRB.OPTIMAL:
                return f"STATUS_{dual.Status}", np.empty(0), np.empty(0)
            vals = np.maximum(np.asarray(y.X, dtype=np.float64), 0.0)
            return "OPTIMAL", vals[:n_flights], vals[n_flights:]
        finally:
            dual.dispose()

    def _run_active_pinned_dual(
        method: int,
        q_diag_full: np.ndarray | None,
        lin_obj_full: np.ndarray | None,
        sense: int,
        name: str,
    ) -> tuple[str, np.ndarray, np.ndarray]:
        active = np.flatnonzero(slacks_all <= _SUPPORT_TOL)
        if active.size == 0:
            return "EMPTY_ACTIVE", np.empty(0), np.empty(0)
        cols_act = a_all[active, :].T.tocsr()
        rhs_act = rhs_all[active]
        lin_act = None if lin_obj_full is None else lin_obj_full[active]
        q_act = None if q_diag_full is None else diags(q_diag_full[active]).tocsr()
        dual = gp.Model(name)
        try:
            dual.Params.OutputFlag = 0
            dual.Params.Threads = threads
            dual.Params.Seed = 0
            dual.Params.Method = method
            if method == 2:
                dual.Params.Crossover = 0
                dual.Params.BarHomogeneous = 1
            y = dual.addMVar(active.size, lb=0.0)
            dual.addMConstr(cols_act, y, gp.GRB.GREATER_EQUAL, objectives)
            pin = z_star + _DUAL_PIN_REL_TOL * max(1.0, abs(z_star))
            dual.addMConstr(rhs_act.reshape(1, -1), y, gp.GRB.LESS_EQUAL, np.array([pin]))
            dual.setMObjective(q_act, lin_act, 0.0, sense=sense)
            dual.optimize()
            if dual.Status != gp.GRB.OPTIMAL:
                return f"STATUS_{dual.Status}", np.empty(0), np.empty(0)
            vals_act = np.maximum(np.asarray(y.X, dtype=np.float64), 0.0)
            vals = np.zeros(rhs_all.size, dtype=np.float64)
            vals[active] = vals_act
            return "OPTIMAL", vals[:n_flights], vals[n_flights:]
        finally:
            dual.dispose()

    def _run_face_dual(
        method: int,
        q_diag_full: np.ndarray | None,
        lin_obj_full: np.ndarray | None,
        sense: int,
        name: str,
    ) -> tuple[str, np.ndarray, np.ndarray]:
        active = np.flatnonzero(slacks_all <= _SUPPORT_TOL)
        if active.size == 0:
            return "EMPTY_ACTIVE", np.empty(0), np.empty(0)
        support = x_primal > _SUPPORT_TOL
        cols_act = a_all[active, :].T.tocsr()
        rhs_act = rhs_all[active]
        lin_act = None if lin_obj_full is None else lin_obj_full[active]
        q_act = None if q_diag_full is None else diags(q_diag_full[active]).tocsr()
        dual = gp.Model(name)
        try:
            dual.Params.OutputFlag = 0
            dual.Params.Threads = threads
            dual.Params.Seed = 0
            dual.Params.Method = method
            if method == 2:
                dual.Params.Crossover = 0
            y = dual.addMVar(active.size, lb=0.0)
            dual.addMConstr(cols_act, y, gp.GRB.GREATER_EQUAL, objectives)
            if np.any(support):
                dual.addMConstr(cols_act[support], y, gp.GRB.LESS_EQUAL, objectives[support])
            dual.setMObjective(q_act, lin_act, 0.0, sense=sense)
            dual.optimize()
            if dual.Status != gp.GRB.OPTIMAL:
                return f"STATUS_{dual.Status}", np.empty(0), np.empty(0)
            vals_act = np.maximum(np.asarray(y.X, dtype=np.float64), 0.0)
            d_obj = float(rhs_act @ vals_act)
            if abs(d_obj - z_star) > _OPTIMAL_FACE_REL_TOL * max(1.0, abs(z_star)):
                return "OFF_OPTIMAL_FACE", np.empty(0), np.empty(0)
            vals = np.zeros(rhs_all.size, dtype=np.float64)
            vals[active] = vals_act
            return "OPTIMAL", vals[:n_flights], vals[n_flights:]
        finally:
            dual.dispose()

    if rule == "min_norm":
        q_diag = np.concatenate([np.zeros(n_flights), np.full(n_cap, 0.5)])
        status, f_d, c_d = _run_face_dual(2, q_diag, None, gp.GRB.MINIMIZE, "drift-min-norm-duals")
        if status == "OPTIMAL":
            return "OPTIMAL", f_d, c_d
        status, f_d, c_d = _run_active_pinned_dual(
            2, q_diag, np.zeros(rhs_all.size, dtype=np.float64), gp.GRB.MINIMIZE, "drift-min-norm-pin"
        )
        if status == "OPTIMAL":
            return "FALLBACK_PINNED", f_d, c_d
        return f"FALLBACK_LP_{status}", np.empty(0), np.empty(0)

    if rule == "min_price":
        lin_obj = np.concatenate([
            np.zeros(n_flights, dtype=np.float64),
            cap_rhs + 1e-9,
        ])
        status, f_d, c_d = _run_active_pinned_dual(
            1, None, lin_obj, gp.GRB.MINIMIZE, "drift-min-price-active"
        )
        if status == "OPTIMAL":
            return "OPTIMAL", f_d, c_d
        status, f_d, c_d = _run_pinned_dual(1, None, lin_obj, gp.GRB.MINIMIZE)
        return ("FALLBACK_PINNED" if status == "OPTIMAL" else status), f_d, c_d

    if rule == "max_assigned_price":
        if selected_col_indices is None:
            raise ValueError("selected_col_indices is required for rule='max_assigned_price'")
        sel = np.asarray(list(selected_col_indices), dtype=np.int64)
        sel_cap_hits = (
            np.asarray(a_cap[:, sel].sum(axis=1), dtype=np.float64).ravel()
            if sel.size > 0 and n_cap > 0
            else np.zeros(n_cap, dtype=np.float64)
        )
        lin_obj = np.concatenate([
            np.zeros(n_flights, dtype=np.float64),
            sel_cap_hits - 1e-4 * (cap_rhs + 1e-9),
        ])
        status, f_d, c_d = _run_active_pinned_dual(
            1, None, lin_obj, gp.GRB.MAXIMIZE, "drift-max-assigned-active"
        )
        if status == "OPTIMAL":
            return "OPTIMAL", f_d, c_d
        status, f_d, c_d = _run_pinned_dual(1, None, lin_obj, gp.GRB.MAXIMIZE)
        if status != "OPTIMAL":
            status, f_d, c_d = _run_pinned_dual(2, None, lin_obj, gp.GRB.MAXIMIZE)
            if status == "OPTIMAL":
                status = "FALLBACK_BARRIER"
        elif status == "OPTIMAL":
            status = "FALLBACK_PINNED"
        return status, f_d, c_d

    raise ValueError(f"unsupported secondary dual rule {rule!r}")


def _solve_rmp_lp_duals_highs(
    f_mat: csr_matrix,
    a_cap: csr_matrix,
    cap_rhs: np.ndarray,
    objectives: np.ndarray,
    rule: str,
    selected_col_indices: Sequence[int] | None,
) -> tuple[str, float, np.ndarray, np.ndarray, np.ndarray]:
    """SciPy/HiGHS fallback for LP and linear dual-selection rules."""
    n_flights, n_cols = f_mat.shape
    n_cap = a_cap.shape[0]
    a_all = vstack([f_mat, a_cap], format="csr")
    rhs_all = np.concatenate([np.ones(n_flights, dtype=np.float64), cap_rhs])
    res = linprog(-objectives, A_ub=a_all, b_ub=rhs_all, bounds=(0.0, None), method="highs")
    if not res.success:
        raise RuntimeError(f"HiGHS LP failed: {res.message}")
    z_star = float(-res.fun)
    x = np.maximum(np.asarray(res.x, dtype=np.float64), 0.0)
    marginals = np.maximum(-np.asarray(res.ineqlin.marginals, dtype=np.float64), 0.0)
    f_duals = marginals[:n_flights]
    c_duals = marginals[n_flights:]
    if rule in ("barrier", "crossover"):
        return "OPTIMAL", z_star, x, f_duals, c_duals
    if rule == "min_norm":
        raise ValueError("rule='min_norm' requires Gurobi; HiGHS cannot solve QP dual selection")

    pin = z_star + _DUAL_PIN_REL_TOL * max(1.0, abs(z_star))
    a_dual_ub = vstack([-a_all.T.tocsr(), csr_matrix(rhs_all.reshape(1, -1))], format="csr")
    b_dual_ub = np.concatenate([-objectives, np.array([pin], dtype=np.float64)])
    if rule == "min_price":
        c_obj = np.concatenate([np.zeros(n_flights, dtype=np.float64), cap_rhs + 1e-9])
    elif rule == "max_assigned_price":
        if selected_col_indices is None:
            raise ValueError("selected_col_indices is required for rule='max_assigned_price'")
        sel = np.asarray(list(selected_col_indices), dtype=np.int64)
        hits = (
            np.asarray(a_cap[:, sel].sum(axis=1), dtype=np.float64).ravel()
            if sel.size > 0 and n_cap > 0
            else np.zeros(n_cap, dtype=np.float64)
        )
        c_obj = np.concatenate([
            np.zeros(n_flights, dtype=np.float64),
            -(hits - 1e-4 * (cap_rhs + 1e-9)),
        ])
    else:
        raise ValueError(f"unknown dual rule {rule!r}")
    d_res = linprog(c_obj, A_ub=a_dual_ub, b_ub=b_dual_ub, bounds=(0.0, None), method="highs")
    if not d_res.success:
        return f"HIGHS_{d_res.status}", z_star, x, f_duals, c_duals
    vals = np.maximum(np.asarray(d_res.x, dtype=np.float64), 0.0)
    return "OPTIMAL", z_star, x, vals[:n_flights], vals[n_flights:]


def solve_rmp_lp_duals(
    rmp: RmpMatrix,
    *,
    rule: str = "barrier",
    selected_col_indices: Sequence[int] | None = None,
    base_lp: DualSolution | None = None,
    backend: str = "auto",
    threads: int | None = None,
) -> DualSolution:
    """Solve the RMP LP relaxation and optionally re-select optimal dual prices.

    Parameters
    ------------
    - rmp (RmpMatrix): extracted master matrix in maximize sense.
    - rule (str): one of ``"barrier"``, ``"crossover"``, ``"min_norm"``, ``"min_price"``,
      or ``"max_assigned_price"``.
    - selected_col_indices (Sequence[int] | None): assigned columns (required for
      ``"max_assigned_price"``).
    - base_lp (DualSolution | None): optional previously solved barrier ``DualSolution``
      carrying ``slacks`` to reuse for secondary dual selection without re-solving LP.
    - backend (str): ``"auto"``, ``"gurobi"``, or ``"highs"``.
    - threads (int | None): optional Gurobi thread count override.

    Return
    --------
    - output (DualSolution): LP primal weights, non-negative flight/capacity duals, and bounds.
    """
    if rule not in _VALID_DUAL_RULES:
        raise ValueError(f"unknown dual selection rule {rule!r}")
    if backend not in ("auto", "gurobi", "highs"):
        raise ValueError(f"unknown backend {backend!r}")
    if rule == "max_assigned_price":
        if selected_col_indices is None:
            raise ValueError("selected_col_indices is required for rule='max_assigned_price'")
        _validate_selected_cols(rmp, selected_col_indices)

    started = time.monotonic()
    f_mat = _flight_cover_matrix(rmp)
    n_flights, n_cols = f_mat.shape
    gp = None if backend == "highs" else _import_gurobi()
    if backend == "gurobi" and gp is None:
        raise RuntimeError("backend='gurobi' requested, but Gurobi is unavailable")

    if gp is None:
        status, z_star, x, f_duals, c_duals = _solve_rmp_lp_duals_highs(
            f_mat, rmp.a_cap, rmp.cap_rhs, rmp.objectives, rule, selected_col_indices
        )
        dual_obj = float(np.sum(f_duals) + np.dot(rmp.cap_rhs, c_duals))
        return DualSolution(
            rule=rule,
            selection_status=status,
            backend="highs",
            lp_objective=z_star,
            dual_objective=dual_obj,
            x=x,
            flight_duals=f_duals,
            cap_duals=c_duals,
            solve_s=time.monotonic() - started,
        )

    n_threads = gurobi_threads() if threads is None else int(threads)
    if (
        base_lp is not None
        and base_lp.backend == "gurobi"
        and base_lp.slacks is not None
        and rule in ("min_norm", "min_price", "max_assigned_price")
        and base_lp.x.size == n_cols
        and base_lp.slacks.size == n_flights + rmp.a_cap.shape[0]
    ):
        z_star = float(base_lp.lp_objective)
        x = base_lp.x
        f_duals = base_lp.flight_duals
        c_duals = base_lp.cap_duals
        slacks = base_lp.slacks
    else:
        a_all = vstack([f_mat, rmp.a_cap], format="csr")
        rhs_all = np.concatenate([np.ones(n_flights, dtype=np.float64), rmp.cap_rhs])
        m = gp.Model("drift-rmp-lp")
        try:
            m.Params.OutputFlag = 0
            m.Params.Threads = n_threads
            m.Params.Seed = 0
            m.Params.Method = 2
            m.Params.Crossover = 1 if rule == "crossover" else 0
            m.ModelSense = gp.GRB.MAXIMIZE
            x_var = m.addMVar(n_cols, lb=0.0, obj=rmp.objectives)
            constrs = m.addMConstr(a_all, x_var, gp.GRB.LESS_EQUAL, rhs_all)
            m.optimize()
            if m.Status != gp.GRB.OPTIMAL:
                raise RuntimeError(f"Gurobi RMP LP failed with status {m.Status}")
            z_star = float(m.ObjVal)
            x = np.maximum(np.asarray(x_var.X, dtype=np.float64), 0.0)
            pi_all = np.maximum(np.asarray(constrs.Pi, dtype=np.float64), 0.0)
            f_duals = pi_all[:n_flights]
            c_duals = pi_all[n_flights:]
            slacks = np.asarray(constrs.Slack, dtype=np.float64)
        finally:
            m.dispose()

    sel_status = "OPTIMAL"
    if rule in ("min_norm", "min_price", "max_assigned_price"):
        sel_status, cand_f, cand_c = _solve_secondary_dual_gurobi(
            gp,
            f_mat,
            rmp.a_cap,
            rmp.cap_rhs,
            rmp.objectives,
            z_star,
            rule,
            x_primal=x,
            slacks_all=slacks,
            selected_col_indices=selected_col_indices,
            threads=n_threads,
        )
        if cand_f.size == n_flights and cand_c.size == rmp.a_cap.shape[0]:
            f_duals = cand_f
            c_duals = cand_c

    dual_obj = float(np.sum(f_duals) + np.dot(rmp.cap_rhs, c_duals))
    return DualSolution(
        rule=rule,
        selection_status=sel_status,
        backend="gurobi",
        lp_objective=z_star,
        dual_objective=dual_obj,
        x=x,
        flight_duals=f_duals,
        cap_duals=c_duals,
        solve_s=time.monotonic() - started,
        slacks=slacks,
    )


def _separate_cuts_round(
    rmp: RmpMatrix,
    x: np.ndarray,
    seen_row_sigs: set[tuple[int, ...]],
    seen_triple_sigs: set[tuple[int, int, int]],
    *,
    max_cuts: int,
    violation_tol: float,
) -> tuple[list[np.ndarray], list[str]]:
    """Separate violated rank-1 cell-triple odd-cycle cuts and conflict-clique cuts."""
    cap1_rows = np.flatnonzero(np.isclose(rmp.cap_rhs, 1.0, atol=1e-9))
    if cap1_rows.size == 0:
        return [], []
    frac_cols = np.flatnonzero((x > 1e-4) & (x < 1.0 - 1e-4))
    if frac_cols.size < 3:
        return [], []
    # Bound graph size on very large pools by prioritizing the strongest fractional columns.
    if frac_cols.size > 2500:
        order = np.argsort(-np.minimum(x[frac_cols], 1.0 - x[frac_cols]))[:2500]
        frac_cols = np.sort(frac_cols[order])

    a_cap1_frac = rmp.a_cap[cap1_rows, :][:, frac_cols].tocsr()
    # Retain only cap-1 rows carrying > 0.1 total fractional weight and >= 2 fractional columns.
    row_deg = np.diff(a_cap1_frac.indptr)
    row_mass = np.asarray(a_cap1_frac @ x[frac_cols]).ravel()
    active_mask = (row_deg >= 2) & (row_mass > 0.25)
    active_cap1 = cap1_rows[active_mask]
    if active_cap1.size < 2:
        return [], []

    a_act = rmp.a_cap[active_cap1, :][:, frac_cols].tocsr()
    # Adjacency among fractional columns via shared active cap-1 rows.
    # For cell-triple cuts, we want pairs from DIFFERENT flights sharing a cap-1 row.
    k_frac = frac_cols.size
    col_act = a_act.T.tocsr()
    pair_shared: dict[tuple[int, int], int] = {}
    neighbors: list[set[int]] = [set() for _ in range(k_frac)]
    for r_pos in range(active_cap1.size):
        start, end = a_act.indptr[r_pos], a_act.indptr[r_pos + 1]
        members = a_act.indices[start:end]
        row_orig = int(active_cap1[r_pos])
        for i_pos in range(members.size):
            u = int(members[i_pos])
            fu = int(rmp.col_flight_idx[frac_cols[u]])
            for j_pos in range(i_pos + 1, members.size):
                v = int(members[j_pos])
                fv = int(rmp.col_flight_idx[frac_cols[v]])
                if fu == fv:
                    continue
                a_node, b_node = (u, v) if u < v else (v, u)
                if (a_node, b_node) not in pair_shared:
                    pair_shared[(a_node, b_node)] = row_orig
                    neighbors[a_node].add(b_node)
                    neighbors[b_node].add(a_node)

    # Also build full conflict adjacency (cap-1 OR same flight) for greedy clique extension.
    f_frac = rmp.col_flight_idx[frac_cols]
    same_flight_groups: dict[int, list[int]] = {}
    for pos, fid_idx in enumerate(f_frac.tolist()):
        same_flight_groups.setdefault(fid_idx, []).append(pos)

    # Rank-1 cell-triple odd-cycle candidates from triangles in the cap-1 conflict graph.
    triple_candidates: list[tuple[float, tuple[int, int, int]]] = []
    clique_triangles: list[tuple[float, tuple[int, int, int]]] = []
    x_frac = x[frac_cols]
    for u in range(k_frac):
        nu = neighbors[u]
        if len(nu) < 2:
            continue
        for v in nu:
            if v <= u:
                continue
            common = nu & neighbors[v]
            for w in common:
                if w <= v:
                    continue
                lhs3 = float(x_frac[u] + x_frac[v] + x_frac[w])
                if lhs3 <= 1.0 + violation_tol:
                    continue
                r_uv = pair_shared[(u, v)]
                r_uw = pair_shared[(u, w)]
                r_vw = pair_shared[(v, w)]
                distinct_rows = tuple(sorted({r_uv, r_uw, r_vw}))
                if len(distinct_rows) == 3:
                    if distinct_rows not in seen_triple_sigs:
                        triple_candidates.append((lhs3 - 1.0, distinct_rows))
                else:
                    clique_triangles.append((lhs3 - 1.0, (u, v, w)))

    # Sort strongest violations first, prioritizing distinct cell triples.
    triple_candidates.sort(key=lambda item: -item[0])
    new_cut_cols: list[np.ndarray] = []
    new_cut_types: list[str] = []

    for _, triple in triple_candidates:
        if len(new_cut_cols) >= max_cuts:
            break
        if triple in seen_triple_sigs:
            continue
        seen_triple_sigs.add(triple)
        hit_counts = np.asarray(rmp.a_cap[list(triple), :].sum(axis=0)).ravel()
        cols_in_cut = np.flatnonzero(hit_counts >= 2).astype(np.int32)
        if cols_in_cut.size < 3:
            continue
        lhs = float(np.sum(x[cols_in_cut]))
        if lhs <= 1.0 + violation_tol:
            continue
        sig = tuple(cols_in_cut.tolist())
        if sig in seen_row_sigs:
            continue
        seen_row_sigs.add(sig)
        new_cut_cols.append(cols_in_cut)
        new_cut_types.append("cell_triple")

    # Supplement with pairwise-conflict clique cuts on remaining fractional triangles.
    if len(new_cut_cols) < max_cuts and clique_triangles:
        clique_triangles.sort(key=lambda item: -item[0])
        full_neighbors: list[set[int]] = [set(s) for s in neighbors]
        for grp in same_flight_groups.values():
            if len(grp) > 1:
                for i in range(len(grp)):
                    for j in range(i + 1, len(grp)):
                        full_neighbors[grp[i]].add(grp[j])
                        full_neighbors[grp[j]].add(grp[i])
        # Track how often a fractional column enters a clique cut this round for diversity.
        col_use: dict[int, int] = {}
        for _, (u, v, w) in clique_triangles:
            if len(new_cut_cols) >= max_cuts:
                break
            if max(col_use.get(u, 0), col_use.get(v, 0), col_use.get(w, 0)) >= 4:
                continue
            clique = [u, v, w]
            cand = full_neighbors[u] & full_neighbors[v] & full_neighbors[w]
            # Greedily extend to a maximal clique over fractional columns by weight.
            for nxt in sorted(cand, key=lambda idx: -float(x_frac[idx])):
                if all(nxt in full_neighbors[member] for member in clique):
                    clique.append(nxt)
            orig_cols = np.sort(frac_cols[np.asarray(clique, dtype=np.int64)]).astype(np.int32)
            # Extend over the full pool with any column claiming a flight/cap-1 conflict with all members.
            lhs = float(np.sum(x[orig_cols]))
            if lhs <= 1.0 + violation_tol:
                continue
            sig = tuple(orig_cols.tolist())
            if sig in seen_row_sigs:
                continue
            seen_row_sigs.add(sig)
            for m_node in clique:
                col_use[m_node] = col_use.get(m_node, 0) + 1
            new_cut_cols.append(orig_cols)
            new_cut_types.append("clique")

    del col_act
    return new_cut_cols, new_cut_types


def _rows_to_csr(row_cols_list: Sequence[np.ndarray], n_cols: int) -> csr_matrix:
    """Pack a list of sorted 1D column-index arrays into a binary CSR matrix."""
    n_rows = len(row_cols_list)
    if n_rows == 0:
        return csr_matrix((0, n_cols), dtype=np.float64)
    indptr = np.empty(n_rows + 1, dtype=np.int64)
    indptr[0] = 0
    nnz = 0
    for i, arr in enumerate(row_cols_list):
        nnz += arr.size
        indptr[i + 1] = nnz
    indices = np.concatenate(row_cols_list).astype(np.int32) if nnz else np.empty(0, dtype=np.int32)
    data = np.ones(nnz, dtype=np.float64)
    mat = csr_matrix((data, indices, indptr), shape=(n_rows, n_cols))
    mat.sort_indices()
    return mat


def tighten_rmp_lp_with_cuts(
    rmp: RmpMatrix,
    *,
    max_rounds: int = 5,
    max_cuts_per_round: int = 500,
    violation_tol: float = 1e-3,
    dual_rule: str = "barrier",
    selected_col_indices: Sequence[int] | None = None,
    threads: int | None = None,
) -> CutTightenedLpResult:
    """Tighten the RMP LP relaxation with rank-1 cell-triple and conflict-clique cuts.

    Every cut has RHS ``1.0`` and binary incidence, preserving Theorem 1 and Corollary 1's
    bounding structure while shrinking ``z_lp - w_hat`` and lifting underpriced bottlenecks.

    Parameters
    ------------
    - rmp (RmpMatrix): extracted master matrix in maximize sense.
    - max_rounds (int): maximum separation rounds.
    - max_cuts_per_round (int): maximum cuts added per round.
    - violation_tol (float): minimum cut violation ``sum_{j in K} x_j - 1``.
    - dual_rule (str): dual-selection rule applied to the final cut-tightened LP.
    - selected_col_indices (Sequence[int] | None): optional integer schedule to price and
      evaluate under both cell-only and cell-plus-cut duals.
    - threads (int | None): optional Gurobi thread count override.

    Return
    --------
    - output (CutTightenedLpResult): tightened objective, separated cuts, duals, and prices.
    """
    started = time.monotonic()
    base_sol = solve_rmp_lp_duals(
        rmp,
        rule=dual_rule,
        selected_col_indices=selected_col_indices,
        threads=threads,
    )
    n_cols = int(rmp.objectives.size)
    all_cut_cols: list[np.ndarray] = []
    all_cut_types: list[str] = []
    seen_row_sigs: set[tuple[int, ...]] = set()
    seen_triple_sigs: set[tuple[int, int, int]] = set()

    cur_rmp = rmp
    cur_sol = base_sol
    rounds_run = 0
    for _ in range(max_rounds):
        new_cols, new_types = _separate_cuts_round(
            rmp,
            cur_sol.x,
            seen_row_sigs,
            seen_triple_sigs,
            max_cuts=max_cuts_per_round,
            violation_tol=violation_tol,
        )
        if not new_cols:
            break
        rounds_run += 1
        all_cut_cols.extend(new_cols)
        all_cut_types.extend(new_types)
        a_cuts = _rows_to_csr(all_cut_cols, n_cols)
        ext_cap = vstack([rmp.a_cap, a_cuts], format="csr")
        ext_rhs = np.concatenate([rmp.cap_rhs, np.ones(len(all_cut_cols), dtype=np.float64)])
        cur_rmp = RmpMatrix(
            a_cap=ext_cap,
            cap_rhs=ext_rhs,
            cap_row_keys=None,
            flight_ids=rmp.flight_ids,
            col_flight_idx=rmp.col_flight_idx,
            objectives=rmp.objectives,
            benefit=rmp.benefit,
        )
        cur_sol = solve_rmp_lp_duals(
            cur_rmp,
            rule=dual_rule,
            selected_col_indices=selected_col_indices,
            threads=threads,
        )

    n_base_cap = rmp.a_cap.shape[0]
    a_cuts_final = _rows_to_csr(all_cut_cols, n_cols)
    cap_duals = cur_sol.cap_duals[:n_base_cap]
    cut_duals = cur_sol.cap_duals[n_base_cap:]

    cell_only_pricing = None
    cell_plus_cut_pricing = None
    if selected_col_indices is not None:
        cell_only_pricing = compute_drift_prices_from_matrix(
            rmp,
            selected_col_indices,
            cap_duals,
            flight_duals=cur_sol.flight_duals,
            rmp_lp_objective=cur_sol.lp_objective,
        )
        cell_plus_cut_pricing = compute_drift_prices_from_matrix(
            cur_rmp,
            selected_col_indices,
            cur_sol.cap_duals,
            flight_duals=cur_sol.flight_duals,
            rmp_lp_objective=cur_sol.lp_objective,
        )

    return CutTightenedLpResult(
        base_lp_objective=base_sol.lp_objective,
        tightened_lp_objective=cur_sol.lp_objective,
        n_cell_triple_cuts=sum(1 for kind in all_cut_types if kind == "cell_triple"),
        n_clique_cuts=sum(1 for kind in all_cut_types if kind == "clique"),
        rounds_run=rounds_run,
        a_cuts=a_cuts_final,
        cut_types=tuple(all_cut_types),
        x=cur_sol.x,
        flight_duals=cur_sol.flight_duals,
        cap_duals=cap_duals,
        cut_duals=cut_duals,
        cell_only_pricing=cell_only_pricing,
        cell_plus_cut_pricing=cell_plus_cut_pricing,
        solve_s=time.monotonic() - started,
    )


def solve_surplus_maximizing_ip(
    rmp: RmpMatrix,
    cap_duals: Sequence[float],
    *,
    warm_start_cols: Sequence[int] | None = None,
    time_limit_s: float = 30.0,
    threads: int | None = None,
) -> tuple[list[int], float, float]:
    """Solve the Ruleset-1 surplus-maximizing IP ``max sum_j max(0, v_j - (A^T y)_j) x_j``.

    Evaluates the paper note proposing an IP step that maximizes recognized surplus
    ``u_f`` directly at fixed prices ``y`` instead of maximizing social welfare ``v_r``.

    Parameters
    ------------
    - rmp (RmpMatrix): extracted master matrix.
    - cap_duals (Sequence[float]): fixed space-time prices ``y_s``.
    - warm_start_cols (Sequence[int] | None): optional feasible starting columns.
    - time_limit_s (float): MIP wall limit in seconds.
    - threads (int | None): optional Gurobi thread count override.

    Return
    --------
    - output (tuple[list[int], float, float]): ``(selected_cols, surplus_total, welfare_total)``.
    """
    y = np.maximum(np.asarray(cap_duals, dtype=np.float64), 0.0)
    col_dual_costs = (
        np.asarray(rmp.a_cap.T @ y, dtype=np.float64).ravel()
        if rmp.a_cap.shape[0] > 0
        else np.zeros(rmp.objectives.size, dtype=np.float64)
    )
    surplus_obj = np.maximum(rmp.objectives - col_dual_costs, 0.0)
    f_mat = _flight_cover_matrix(rmp)
    a_all = vstack([f_mat, rmp.a_cap], format="csr")
    rhs_all = np.concatenate([np.ones(len(rmp.flight_ids), dtype=np.float64), rmp.cap_rhs])
    n_cols = int(rmp.objectives.size)

    gp = _import_gurobi()
    if gp is None:
        res = milp(
            c=-surplus_obj,
            integrality=np.ones(n_cols, dtype=int),
            bounds=Bounds(0.0, 1.0),
            constraints=LinearConstraint(a_all, -np.inf, rhs_all),
            options={"time_limit": float(time_limit_s)},
        )
        if res.x is None:
            raise RuntimeError(f"HiGHS surplus IP failed: {res.message}")
        selected = np.flatnonzero(res.x > 0.5).astype(int).tolist()
        return selected, float(np.sum(surplus_obj[selected])), float(np.sum(rmp.objectives[selected]))

    m = gp.Model("drift-surplus-ip")
    try:
        m.Params.OutputFlag = 0
        m.Params.Threads = gurobi_threads() if threads is None else int(threads)
        m.Params.Seed = 0
        m.Params.TimeLimit = float(time_limit_s)
        m.ModelSense = gp.GRB.MAXIMIZE
        x_var = m.addMVar(n_cols, vtype=gp.GRB.BINARY, obj=surplus_obj)
        m.addMConstr(a_all, x_var, gp.GRB.LESS_EQUAL, rhs_all)
        if warm_start_cols is not None:
            ws = np.zeros(n_cols, dtype=np.float64)
            ws[list(warm_start_cols)] = 1.0
            x_var.Start = ws
        m.optimize()
        if m.SolCount < 1:
            raise RuntimeError(f"Gurobi surplus IP found no incumbent (status {m.Status})")
        x_sol = np.asarray(x_var.X, dtype=np.float64)
        selected = np.flatnonzero(x_sol > 0.5).astype(int).tolist()
        return selected, float(np.sum(surplus_obj[selected])), float(np.sum(rmp.objectives[selected]))
    finally:
        m.dispose()


def _uncontested_flights_mask(rmp: RmpMatrix) -> np.ndarray:
    """Return boolean mask of flights whose columns never touch any shared/binding row."""
    n_flights = len(rmp.flight_ids)
    n_cap = rmp.a_cap.shape[0]
    if n_cap == 0:
        return np.ones(n_flights, dtype=bool)
    # Count distinct flights claiming each row using row x flight incidence.
    row_to_cols = rmp.a_cap.tocsr()
    row_contested = np.zeros(n_cap, dtype=bool)
    for r in range(n_cap):
        start, end = row_to_cols.indptr[r], row_to_cols.indptr[r + 1]
        cols = row_to_cols.indices[start:end]
        cap_int = math.floor(float(rmp.cap_rhs[r]) + 1e-9)
        if cols.size <= cap_int:
            continue
        distinct_flights = len(set(rmp.col_flight_idx[cols].tolist()))
        if distinct_flights > cap_int:
            row_contested[r] = True
    # A flight is uncontested if none of its columns touch a contested row.
    col_touches_contested = (
        np.asarray(rmp.a_cap[row_contested, :].sum(axis=0)).ravel() > 0
        if np.any(row_contested)
        else np.zeros(rmp.objectives.size, dtype=bool)
    )
    uncontested = np.ones(n_flights, dtype=bool)
    for col_idx in np.flatnonzero(col_touches_contested):
        f_idx = int(rmp.col_flight_idx[col_idx])
        if f_idx >= 0:
            uncontested[f_idx] = False
    return uncontested


def _bindable_capacity_submatrix(rmp: RmpMatrix) -> tuple[csr_matrix, np.ndarray]:
    """Extract capacity rows that can bind across distinct flights in ``rmp``.

    Parameters
    ------------
    - rmp (RmpMatrix): extracted RMP capacity matrix and row capacities.

    Return
    --------
    - output (tuple[csr_matrix, np.ndarray]): ``(a_bind, rhs_bind)`` retaining only rows with
      non-zero incidence where ``cap <= 0`` or strictly more than ``floor(cap)`` distinct flights
      claim the row.
    """
    n_cap = rmp.a_cap.shape[0]
    if n_cap == 0:
        return rmp.a_cap.tocsr(), rmp.cap_rhs.astype(np.float64, copy=True)
    row_csr = rmp.a_cap.tocsr()
    row_csr.sort_indices()
    cap_int = np.floor(rmp.cap_rhs + 1e-9).astype(np.int64)
    counts = np.diff(row_csr.indptr)
    cand = np.flatnonzero((counts > 0) & ((cap_int <= 0) | (counts > cap_int))).astype(np.int64)
    if cand.size == 0:
        return csr_matrix((0, rmp.a_cap.shape[1]), dtype=np.float64), np.empty(0, dtype=np.float64)
    sub_csr = row_csr[cand, :].tocsr()
    row_f = rmp.col_flight_idx[sub_csr.indices]
    starts = sub_csr.indptr[:-1]
    min_f = np.minimum.reduceat(row_f, starts)
    max_f = np.maximum.reduceat(row_f, starts)
    bind_mask = (cap_int[cand] <= 0) | (min_f < max_f)
    for idx_r in np.flatnonzero((cap_int[cand] >= 2) & bind_mask):
        s_i = int(sub_csr.indptr[idx_r])
        e_i = int(sub_csr.indptr[idx_r + 1])
        if len(set(row_f[s_i:e_i].tolist())) <= int(cap_int[cand[idx_r]]):
            bind_mask[idx_r] = False
    if not np.any(bind_mask):
        return csr_matrix((0, rmp.a_cap.shape[1]), dtype=np.float64), np.empty(0, dtype=np.float64)
    a_bind = sub_csr[bind_mask, :].tocsr()
    a_bind.sort_indices()
    rhs_bind = rmp.cap_rhs[cand[bind_mask]].astype(np.float64, copy=True)
    return a_bind, rhs_bind


def _zero_externality_vcg_mask(
    rmp: RmpMatrix,
    a_bind: csr_matrix,
    rhs_bind: np.ndarray,
    sel_by_flight: Mapping[int, int],
    *,
    baseline_ip_optimal: bool,
) -> np.ndarray:
    """Return boolean mask of flights guaranteed to have ``p_f^VCG == 0`` identically.

    When ``baseline_ip_optimal=True`` over a binary unit-incidence matrix, performs an exact
    loss-bounded backward-vacating BFS from flights ``F_+`` with strictly higher-value pool
    columns across ``x_hat``-saturated bindable rows. Any flight not reached cannot participate
    in any strictly welfare-improving swap chain in ``F \\ {f}``, eliminating multi-hop false
    skips while still skipping unassigned and zero-externality flights.

    Parameters
    ------------
    - rmp (RmpMatrix): extracted RMP matrix.
    - a_bind (csr_matrix): bindable capacity submatrix from :func:`_bindable_capacity_submatrix`.
    - rhs_bind (np.ndarray): capacities aligned with ``a_bind``.
    - sel_by_flight (Mapping[int, int]): baseline schedule mapping ``f_idx -> col_idx``.
    - baseline_ip_optimal (bool): True iff ``sel_by_flight`` is optimal over ``rmp``.

    Return
    --------
    - output (np.ndarray): boolean array of length ``len(rmp.flight_ids)`` where ``True``
      certifies ``p_f^VCG == 0``.
    """
    n_flights = len(rmp.flight_ids)
    n_bind = a_bind.shape[0]
    if n_bind == 0:
        return np.ones(n_flights, dtype=bool)

    col_touches = np.asarray(a_bind.getnnz(axis=0)).ravel() > 0
    struct_uncontested = np.ones(n_flights, dtype=bool)
    for col_idx in np.flatnonzero(col_touches).tolist():
        f_idx = int(rmp.col_flight_idx[col_idx])
        if f_idx >= 0:
            struct_uncontested[f_idx] = False

    if not baseline_ip_optimal:
        return struct_uncontested
    if np.any(rhs_bind < -1e-7) or (a_bind.data.size and float(np.max(a_bind.data)) > 1.0 + 1e-9):
        return struct_uncontested
    if not sel_by_flight:
        return np.ones(n_flights, dtype=bool)

    cols_by_flight: list[list[int]] = [[] for _ in range(n_flights)]
    for col_i, f_i in enumerate(rmp.col_flight_idx.tolist()):
        if f_i >= 0:
            cols_by_flight[f_i].append(col_i)

    v_hat = np.zeros(n_flights, dtype=np.float64)
    for f_idx, col_idx in sel_by_flight.items():
        v_hat[f_idx] = float(rmp.objectives[col_idx])

    gain = np.zeros(n_flights, dtype=np.float64)
    for f_idx in range(n_flights):
        if cols_by_flight[f_idx]:
            best_v = max(0.0, max(float(rmp.objectives[c]) for c in cols_by_flight[f_idx]))
            if best_v > v_hat[f_idx] + 1e-7:
                gain[f_idx] = best_v - v_hat[f_idx]

    u_pos = float(np.sum(gain))
    if u_pos <= 1e-7:
        return np.ones(n_flights, dtype=bool)

    sel_cols = np.asarray(sorted(sel_by_flight.values()), dtype=np.int64)
    load = np.asarray(a_bind[:, sel_cols].sum(axis=1)).ravel()
    sat_mask = (load + 1.0) > (rhs_bind + 1e-9)
    if not np.any(sat_mask):
        return np.ones(n_flights, dtype=bool)

    a_bind_csc = a_bind.tocsc()
    holders_by_row: list[list[int]] = [[] for _ in range(n_bind)]
    for col_idx in sel_cols.tolist():
        f_idx = int(rmp.col_flight_idx[col_idx])
        if f_idx < 0:
            continue
        s_i = int(a_bind_csc.indptr[col_idx])
        e_i = int(a_bind_csc.indptr[col_idx + 1])
        for row_i in a_bind_csc.indices[s_i:e_i].tolist():
            if sat_mask[row_i]:
                holders_by_row[row_i].append(f_idx)

    needed_to_vacate = np.zeros(n_flights, dtype=bool)
    detour_expanded = np.zeros(n_flights, dtype=bool)
    queue: deque[tuple[int, bool]] = deque()
    for h_idx in np.flatnonzero(gain > 1e-7).tolist():
        queue.append((int(h_idx), True))

    indptr = a_bind_csc.indptr
    indices = a_bind_csc.indices
    objs = rmp.objectives
    loss_limit = u_pos + 1e-6

    while queue:
        q_idx, improving_only = queue.popleft()
        sel_c = sel_by_flight.get(q_idx, -1)
        v_q = v_hat[q_idx]
        for c_idx in cols_by_flight[q_idx]:
            if c_idx == sel_c:
                continue
            v_c = max(0.0, float(objs[c_idx]))
            if improving_only:
                if v_c <= v_q + 1e-7:
                    continue
            elif (v_q - v_c) > loss_limit:
                continue
            s_i = int(indptr[c_idx])
            e_i = int(indptr[c_idx + 1])
            for row_i in indices[s_i:e_i].tolist():
                if not sat_mask[row_i]:
                    continue
                for g_idx in holders_by_row[row_i]:
                    if g_idx == q_idx:
                        continue
                    needed_to_vacate[g_idx] = True
                    if not detour_expanded[g_idx]:
                        detour_expanded[g_idx] = True
                        queue.append((g_idx, False))

    skip_mask = np.ones(n_flights, dtype=bool)
    for f_idx in sel_by_flight:
        if needed_to_vacate[f_idx] and not struct_uncontested[f_idx]:
            skip_mask[f_idx] = False
    return skip_mask


def compute_rmp_lp_vcg_prices(
    rmp: RmpMatrix,
    selected_col_indices: Sequence[int],
    *,
    backend: str = "auto",
    threads: int | None = None,
) -> dict[int, float]:
    """Compute continuous LP-VCG proxy prices via one baseline LP and dual-simplex RHS flips.

    For each served flight ``f`` touching at least one bindable capacity row, evaluates
    ``p_f^LP-VCG = max(0, z_LP(F \\ {f}) - (z_LP(F) - v_{r_hat_f}))`` without solving any MIP.
    Unassigned and structurally uncontested flights receive ``0.0`` identically. Note that
    ``p_f^LP-VCG`` can exceed true integer ``p_f^VCG`` on fractional instances, so callers
    should use it as a soft Stage-2 QP reference target rather than a hard Stage-1 lower bound.

    Parameters
    ------------
    - rmp (RmpMatrix): extracted RMP capacity matrix and column objectives.
    - selected_col_indices (Sequence[int]): feasible integer baseline schedule ``x_hat``.
    - backend (str): ``"auto"``, ``"gurobi"``, or ``"highs"``/``"scipy"``.
    - threads (int | None): optional Gurobi thread count override.

    Return
    --------
    - output (dict[int, float]): non-negative LP-VCG prices keyed by ``flight_id``.
    """
    sel_idx = _validate_selected_cols(rmp, selected_col_indices)
    f_mat = _flight_cover_matrix(rmp)
    n_flights, n_cols = f_mat.shape
    if n_flights == 0:
        return {}
    sel_by_flight = {int(rmp.col_flight_idx[c]): int(c) for c in sel_idx}
    a_bind, rhs_bind = _bindable_capacity_submatrix(rmp)
    n_bind = a_bind.shape[0]
    prices: dict[int, float] = {int(fid): 0.0 for fid in rmp.flight_ids}
    if n_bind == 0 or not sel_by_flight:
        return prices

    col_touches = np.asarray(a_bind.getnnz(axis=0)).ravel() > 0
    contested = np.zeros(n_flights, dtype=bool)
    for col_idx in np.flatnonzero(col_touches).tolist():
        f_idx = int(rmp.col_flight_idx[col_idx])
        if f_idx >= 0:
            contested[f_idx] = True
    eval_indices = [f_idx for f_idx in sorted(sel_by_flight) if contested[f_idx]]
    if not eval_indices:
        return prices

    gp = None if backend in ("highs", "scipy") else _import_gurobi()
    if backend == "gurobi" and gp is None:
        raise RuntimeError("backend='gurobi' requested, but Gurobi is unavailable")

    if gp is None:
        a_all = vstack([f_mat, a_bind], format="csr")
        rhs_all = np.concatenate([np.ones(n_flights, dtype=np.float64), rhs_bind])
        lp_full = linprog(-rmp.objectives, A_ub=a_all, b_ub=rhs_all, bounds=(0.0, None), method="highs")
        if not lp_full.success or lp_full.fun is None:
            raise RuntimeError(f"HiGHS baseline LP in LP-VCG failed: {lp_full.message}")
        z_full = float(-lp_full.fun)
        x_full = np.asarray(lp_full.x, dtype=np.float64) if lp_full.x is not None else np.zeros(n_cols)
        lp_mass = np.bincount(
            np.maximum(rmp.col_flight_idx, 0),
            weights=np.where(rmp.col_flight_idx >= 0, x_full, 0.0),
            minlength=n_flights,
        )
        for f_idx in eval_indices:
            val = float(rmp.objectives[sel_by_flight[f_idx]])
            if lp_mass[f_idx] <= 1e-9:
                z_minus_f = z_full
            else:
                rhs_tmp = rhs_all.copy()
                rhs_tmp[f_idx] = 0.0
                lp_sub = linprog(
                    -rmp.objectives, A_ub=a_all, b_ub=rhs_tmp, bounds=(0.0, None), method="highs"
                )
                if not lp_sub.success or lp_sub.fun is None:
                    continue
                z_minus_f = float(-lp_sub.fun)
            prices[int(rmp.flight_ids[f_idx])] = max(0.0, float(z_minus_f - (z_full - val)))
        return prices

    n_threads = max(1, gurobi_threads() if threads is None else int(threads))
    lazy_mode = n_bind > 5000
    base_start = np.zeros(n_cols, dtype=np.float64)
    if sel_idx.size:
        base_start[sel_idx] = 1.0
    if lazy_mode:
        lp_active = set(np.flatnonzero((a_bind @ base_start) > 1e-4).astype(np.int64).tolist())
    else:
        lp_active = set(range(n_bind))

    lp_m = gp.Model("drift-lp-vcg")
    try:
        lp_m.Params.OutputFlag = 0
        lp_m.Params.Threads = n_threads
        lp_m.Params.Seed = 0
        lp_m.Params.Method = 2
        lp_m.Params.Crossover = 1
        lp_m.ModelSense = gp.GRB.MAXIMIZE
        lp_x = lp_m.addMVar(n_cols, lb=0.0, obj=rmp.objectives)
        lp_f_constrs = lp_m.addMConstr(
            f_mat, lp_x, gp.GRB.LESS_EQUAL, np.ones(n_flights, dtype=np.float64)
        )
        if lp_active:
            act_arr = np.asarray(sorted(lp_active), dtype=np.int64)
            lp_m.addMConstr(a_bind[act_arr, :], lp_x, gp.GRB.LESS_EQUAL, rhs_bind[act_arr])
        lp_m.optimize()
        if lp_m.Status != gp.GRB.OPTIMAL:
            raise RuntimeError(f"Gurobi baseline LP in LP-VCG failed with status {lp_m.Status}")
        while lazy_mode:
            cand_x = np.asarray(lp_x.X, dtype=np.float64)
            viol = np.flatnonzero((a_bind @ cand_x) > rhs_bind + _TOL)
            if viol.size == 0:
                break
            new_rows = [int(r) for r in viol.tolist() if int(r) not in lp_active]
            if not new_rows:
                raise RuntimeError("LP-VCG baseline LP violated materialized row")
            lp_m.addMConstr(a_bind[new_rows, :], lp_x, gp.GRB.LESS_EQUAL, rhs_bind[new_rows])
            lp_active.update(new_rows)
            lp_m.Params.Method = 1
            lp_m.optimize()
            if lp_m.Status != gp.GRB.OPTIMAL:
                raise RuntimeError(f"Gurobi lazy LP-VCG failed with status {lp_m.Status}")
        z_full = float(lp_m.ObjVal)
        x_full = np.asarray(lp_x.X, dtype=np.float64)
        lp_mass = np.bincount(
            np.maximum(rmp.col_flight_idx, 0),
            weights=np.where(rmp.col_flight_idx >= 0, x_full, 0.0),
            minlength=n_flights,
        )
        lp_m.Params.Method = 1
        lp_f_handles = lp_f_constrs.tolist()
        for f_idx in eval_indices:
            val = float(rmp.objectives[sel_by_flight[f_idx]])
            if lp_mass[f_idx] <= 1e-9:
                z_minus_f = z_full
            else:
                lp_f_handles[f_idx].RHS = 0.0
                z_minus_f = None
                while True:
                    lp_m.optimize()
                    if lp_m.Status != gp.GRB.OPTIMAL:
                        break
                    if not lazy_mode:
                        z_minus_f = float(lp_m.ObjVal)
                        break
                    cand_x = np.asarray(lp_x.X, dtype=np.float64)
                    viol = np.flatnonzero((a_bind @ cand_x) > rhs_bind + _TOL)
                    if viol.size == 0:
                        z_minus_f = float(lp_m.ObjVal)
                        break
                    new_rows = [int(r) for r in viol.tolist() if int(r) not in lp_active]
                    if not new_rows:
                        z_minus_f = float(lp_m.ObjVal)
                        break
                    lp_m.addMConstr(a_bind[new_rows, :], lp_x, gp.GRB.LESS_EQUAL, rhs_bind[new_rows])
                    lp_active.update(new_rows)
                lp_f_handles[f_idx].RHS = 1.0
                if z_minus_f is None:
                    continue
            prices[int(rmp.flight_ids[f_idx])] = max(0.0, float(z_minus_f - (z_full - val)))
    finally:
        lp_m.dispose()
    return prices


def _compute_vcg_highs(
    rmp: RmpMatrix,
    a_bind: csr_matrix,
    rhs_bind: np.ndarray,
    f_mat: csr_matrix,
    sel_by_flight: dict[int, int],
    w_hat: float,
    drift_map: Mapping[int, FlightPriceRecord],
    target_indices: Sequence[int],
    *,
    compute_lp_vcg: bool,
    baseline_ip_optimal: bool,
    per_flight_time_limit_s: float,
    flight_duals: np.ndarray | None,
    skip_mask: np.ndarray,
    started: float,
) -> VcgEvaluationResult:
    """HiGHS fallback for :func:`compute_rmp_vcg_prices` (for tests or Gurobi-less hosts)."""
    n_flights, n_cols = f_mat.shape
    a_all = vstack([f_mat, a_bind], format="csr") if a_bind.shape[0] > 0 else f_mat
    rhs_all = (
        np.concatenate([np.ones(n_flights, dtype=np.float64), rhs_bind])
        if a_bind.shape[0] > 0
        else np.ones(n_flights, dtype=np.float64)
    )
    z_full: float | None = None
    lp_mass = np.ones(n_flights, dtype=np.float64)
    if compute_lp_vcg:
        lp_full = linprog(-rmp.objectives, A_ub=a_all, b_ub=rhs_all, bounds=(0.0, None), method="highs")
        if lp_full.success and lp_full.fun is not None:
            z_full = float(-lp_full.fun)
            if lp_full.x is not None:
                x_full = np.asarray(lp_full.x, dtype=np.float64)
                lp_mass = np.bincount(
                    np.maximum(rmp.col_flight_idx, 0),
                    weights=np.where(rmp.col_flight_idx >= 0, x_full, 0.0),
                    minlength=n_flights,
                )

    records: dict[int, FlightVcgRecord] = {}
    for f_idx in target_indices:
        fid = int(rmp.flight_ids[f_idx])
        col_idx = sel_by_flight.get(f_idx)
        assigned = col_idx is not None
        val = float(rmp.objectives[col_idx]) if col_idx is not None else 0.0
        w_others = w_hat - val
        p_drift = drift_map[fid].drift_price if fid in drift_map else 0.0
        u_hat = val - p_drift

        z_minus_f: float | None = None
        if compute_lp_vcg and z_full is not None:
            if lp_mass[f_idx] <= 1e-9:
                z_minus_f = z_full
            else:
                rhs_tmp = rhs_all.copy()
                rhs_tmp[f_idx] = 0.0
                lp_sub = linprog(
                    -rmp.objectives, A_ub=a_all, b_ub=rhs_tmp, bounds=(0.0, None), method="highs"
                )
                z_minus_f = float(-lp_sub.fun) if lp_sub.success and lp_sub.fun is not None else None

        lp_zero_certified = z_minus_f is not None and z_minus_f <= w_others + 1e-6
        fast_skip = bool(lp_zero_certified or (baseline_ip_optimal and skip_mask[f_idx]))
        if fast_skip:
            w_lb = w_others
            w_ub = w_others
            ip_opt = True
        else:
            rhs_tmp = rhs_all.copy()
            rhs_tmp[f_idx] = 0.0
            res = milp(
                c=-rmp.objectives,
                integrality=np.ones(n_cols, dtype=int),
                bounds=Bounds(0.0, 1.0),
                constraints=LinearConstraint(a_all, -np.inf, rhs_tmp),
                options={"time_limit": float(per_flight_time_limit_s)},
            )
            w_lb = max(w_others, float(-res.fun)) if res.success and res.fun is not None else w_others
            w_ub = w_lb if res.success else (z_minus_f if z_minus_f is not None else math.inf)
            ip_opt = bool(res.success)

        if z_minus_f is not None:
            w_ub = min(w_ub, max(w_lb, z_minus_f))
        vcg_lb = max(0.0, w_lb - w_others)
        vcg_ub = max(vcg_lb, w_ub - w_others)
        lp_vcg = None if (z_full is None or z_minus_f is None) else float(z_minus_f - (z_full - val))
        pi_f = None if flight_duals is None else float(flight_duals[f_idx])
        term_a = None if z_full is None else float(z_full - w_hat)
        term_d = None if z_minus_f is None else float(z_minus_f - w_lb)
        term_b = None if pi_f is None else float(pi_f - u_hat)
        term_c = None if (z_full is None or z_minus_f is None or pi_f is None) else float(
            z_full - pi_f - z_minus_f
        )
        records[fid] = FlightVcgRecord(
            flight_id=fid,
            assigned=assigned,
            route_value=val,
            drift_price=p_drift,
            vcg_price_lb=vcg_lb,
            vcg_price_ub=vcg_ub,
            ip_optimal=ip_opt,
            lp_vcg_price=lp_vcg,
            coalition_excess_lb=vcg_lb - p_drift,
            coalition_excess_ub=vcg_ub - p_drift,
            underpriced_strictly=(vcg_lb - p_drift) > 1e-5,
            term_a_f_integrality_gap=term_a,
            term_d_minus_f_integrality_gap=term_d,
            term_b_surplus_regret=term_b,
            term_c_dual_slack=term_c,
            fast_exact_skip=fast_skip,
        )

    total_drift = math.fsum(rec.drift_price for rec in records.values())
    total_vcg_lb = math.fsum(rec.vcg_price_lb for rec in records.values())
    total_vcg_ub = math.fsum(rec.vcg_price_ub for rec in records.values())
    return VcgEvaluationResult(
        records=records,
        baseline_welfare=w_hat,
        lp_objective=z_full,
        total_drift_revenue_evaluated=total_drift,
        total_vcg_lb_evaluated=total_vcg_lb,
        total_vcg_ub_evaluated=total_vcg_ub,
        n_underpriced_strict=sum(1 for rec in records.values() if rec.underpriced_strictly),
        max_coalition_excess_lb=max((rec.coalition_excess_lb for rec in records.values()), default=0.0),
        max_coalition_excess_ub=max((rec.coalition_excess_ub for rec in records.values()), default=0.0),
        n_mip_optimal=sum(1 for rec in records.values() if rec.ip_optimal),
        solve_s=time.monotonic() - started,
    )


def compute_rmp_vcg_prices(
    rmp: RmpMatrix,
    selected_col_indices: Sequence[int],
    *,
    drift_prices: DriftPricingResult | None = None,
    dual_solution: DualSolution | None = None,
    target_flight_ids: Sequence[int] | None = None,
    per_flight_time_limit_s: float = 10.0,
    mip_gap: float = 1e-9,
    compute_lp_vcg: bool = True,
    baseline_ip_optimal: bool = False,
    backend: str = "auto",
    threads: int | None = None,
    vcg_workers: int | None = None,
    zero_externality_prefilter: bool = True,
) -> VcgEvaluationResult:
    """Compute fixed-pool RMP VCG prices and exact 4-term gaps for a schedule ``x_hat``.

    For each flight ``f`` in ``target_flight_ids`` (defaulting to the full cohort), solves
    the RMP MIP over ``F \\ {f}`` warm-started from ``x_hat_{-f}`` to obtain
    ``p_f^VCG = w(F \\ {f}) - sum_{g != f} v_{r_g} x_hat_g``, and optionally solves the
    ``F \\ {f}`` LP via warm-started dual simplex to evaluate the exact four-term
    decomposition of ``p_f^VCG - p_f^LP``.

    Parameters
    ------------
    - rmp (RmpMatrix): extracted RMP capacity matrix and column objectives.
    - selected_col_indices (Sequence[int]): feasible integer schedule ``x_hat``.
    - drift_prices (DriftPricingResult | None): precomputed DRIFT LP-dual charges ``p_f``.
    - dual_solution (DualSolution | None): optional LP duals supplying ``pi_f`` and ``z(F)``.
    - target_flight_ids (Sequence[int] | None): subset of flights to evaluate; ``None`` runs all.
    - per_flight_time_limit_s (float): Gurobi/HiGHS wall budget per leave-one-out MIP.
    - mip_gap (float): relative MIP optimality tolerance (scaled internally for ``N * M``).
    - compute_lp_vcg (bool): also solve leave-one-out LP relaxation ``z(F \\ {f})``.
    - baseline_ip_optimal (bool): enable exact zero-externality skips when ``x_hat`` is
      certified optimal over ``rmp``.
    - backend (str): ``"auto"``, ``"gurobi"``, or ``"highs"``.
    - threads (int | None): optional Gurobi total thread budget override.
    - vcg_workers (int | None): parallel Gurobi worker models for leave-one-out MIPs;
      ``None`` defaults to ``total_threads`` (1 thread per worker model).
    - zero_externality_prefilter (bool): when True and ``baseline_ip_optimal=True``, run the
      exact loss-bounded backward-vacating BFS to skip zero-externality flights identically.

    Return
    --------
    - output (VcgEvaluationResult): per-flight VCG bounds, coalition excess, and summary stats.
    """
    started = time.monotonic()
    sel_idx = _validate_selected_cols(rmp, selected_col_indices)
    f_mat = _flight_cover_matrix(rmp)
    n_flights, n_cols = f_mat.shape
    fid_to_idx = {fid: idx for idx, fid in enumerate(rmp.flight_ids)}
    sel_by_flight = {int(rmp.col_flight_idx[c]): int(c) for c in sel_idx}
    w_hat = float(np.sum(rmp.objectives[sel_idx])) if sel_idx.size else 0.0

    if target_flight_ids is None:
        target_indices = list(range(n_flights))
    else:
        target_indices = []
        for raw_fid in target_flight_ids:
            fid = int(raw_fid)
            if fid not in fid_to_idx:
                raise KeyError(f"unknown target flight_id {fid}")
            target_indices.append(fid_to_idx[fid])

    if drift_prices is None and dual_solution is not None:
        drift_prices = compute_drift_prices_from_matrix(
            rmp,
            sel_idx,
            dual_solution.cap_duals,
            flight_duals=dual_solution.flight_duals,
            rmp_lp_objective=dual_solution.lp_objective,
        )
    drift_map = {} if drift_prices is None else drift_prices.records
    flight_duals = None if dual_solution is None else dual_solution.flight_duals
    a_bind, rhs_bind = _bindable_capacity_submatrix(rmp)
    skip_mask = (
        _zero_externality_vcg_mask(
            rmp, a_bind, rhs_bind, sel_by_flight, baseline_ip_optimal=baseline_ip_optimal
        )
        if zero_externality_prefilter
        else _uncontested_flights_mask(rmp)
    )

    gp = None if backend == "highs" else _import_gurobi()
    if backend == "gurobi" and gp is None:
        raise RuntimeError("backend='gurobi' requested, but Gurobi is unavailable")
    if gp is None:
        return _compute_vcg_highs(
            rmp,
            a_bind,
            rhs_bind,
            f_mat,
            sel_by_flight,
            w_hat,
            drift_map,
            target_indices,
            compute_lp_vcg=compute_lp_vcg,
            baseline_ip_optimal=baseline_ip_optimal,
            per_flight_time_limit_s=per_flight_time_limit_s,
            flight_duals=flight_duals,
            skip_mask=skip_mask,
            started=started,
        )

    total_threads = max(1, gurobi_threads() if threads is None else int(threads))
    n_bind_rows = a_bind.shape[0]
    lazy_mode = n_bind_rows > 5000
    cols_by_flight: list[list[int]] = [[] for _ in range(n_flights)]
    for col_i, f_i in enumerate(rmp.col_flight_idx.tolist()):
        if f_i >= 0:
            cols_by_flight[f_i].append(col_i)

    base_start = np.zeros(n_cols, dtype=np.float64)
    if sel_idx.size:
        base_start[sel_idx] = 1.0

    lp_active: set[int] = set()
    z_full: float | None = None
    z_minus_map: dict[int, float | None] = {}

    if lazy_mode:
        seed_vec = base_start if dual_solution is None else (base_start + np.maximum(dual_solution.x, 0.0))
        seed_rows = np.flatnonzero((a_bind @ seed_vec) > 1e-4).astype(np.int64)
        lp_active = set(seed_rows.tolist())
    else:
        lp_active = set(range(n_bind_rows))

    if compute_lp_vcg:
        lp_m = gp.Model("drift-vcg-lp")
        try:
            lp_m.Params.OutputFlag = 0
            lp_m.Params.Threads = total_threads
            lp_m.Params.Seed = 0
            lp_m.Params.Method = 2
            lp_m.Params.Crossover = 1
            lp_m.ModelSense = gp.GRB.MAXIMIZE
            lp_x = lp_m.addMVar(n_cols, lb=0.0, obj=rmp.objectives)
            lp_f_constrs = lp_m.addMConstr(
                f_mat, lp_x, gp.GRB.LESS_EQUAL, np.ones(n_flights, dtype=np.float64)
            )
            if lp_active:
                act_arr = np.asarray(sorted(lp_active), dtype=np.int64)
                lp_m.addMConstr(a_bind[act_arr, :], lp_x, gp.GRB.LESS_EQUAL, rhs_bind[act_arr])
            lp_m.optimize()
            if lp_m.Status != gp.GRB.OPTIMAL:
                raise RuntimeError(f"Gurobi baseline LP in VCG failed with status {lp_m.Status}")
            while lazy_mode:
                cand_x = np.asarray(lp_x.X, dtype=np.float64)
                viol = np.flatnonzero((a_bind @ cand_x) > rhs_bind + _TOL)
                if viol.size == 0:
                    break
                new_rows = [int(r) for r in viol.tolist() if int(r) not in lp_active]
                if not new_rows:
                    raise RuntimeError("LP violated already-materialized capacity row")
                lp_m.addMConstr(a_bind[new_rows, :], lp_x, gp.GRB.LESS_EQUAL, rhs_bind[new_rows])
                lp_active.update(new_rows)
                lp_m.Params.Method = 1
                lp_m.optimize()
                if lp_m.Status != gp.GRB.OPTIMAL:
                    raise RuntimeError(f"Gurobi baseline lazy LP failed with status {lp_m.Status}")
            z_full = float(lp_m.ObjVal)
            x_full = np.asarray(lp_x.X, dtype=np.float64)
            lp_mass = np.bincount(
                np.maximum(rmp.col_flight_idx, 0),
                weights=np.where(rmp.col_flight_idx >= 0, x_full, 0.0),
                minlength=n_flights,
            )
            # Switch to dual simplex so changing one flight row RHS warm-starts cleanly.
            lp_m.Params.Method = 1
            lp_flight_handles = lp_f_constrs.tolist()
            if flight_duals is None:
                flight_duals = np.maximum(np.asarray(lp_f_constrs.Pi, dtype=np.float64), 0.0)
            for f_idx in target_indices:
                if lp_mass[f_idx] <= 1e-9:
                    z_minus_map[f_idx] = z_full
                    continue
                lp_flight_handles[f_idx].RHS = 0.0
                z_minus_f: float | None = None
                while True:
                    lp_m.optimize()
                    if lp_m.Status != gp.GRB.OPTIMAL:
                        break
                    if not lazy_mode:
                        z_minus_f = float(lp_m.ObjVal)
                        break
                    cand_x = np.asarray(lp_x.X, dtype=np.float64)
                    viol = np.flatnonzero((a_bind @ cand_x) > rhs_bind + _TOL)
                    if viol.size == 0:
                        z_minus_f = float(lp_m.ObjVal)
                        break
                    new_rows = [int(r) for r in viol.tolist() if int(r) not in lp_active]
                    if not new_rows:
                        z_minus_f = float(lp_m.ObjVal)
                        break
                    lp_m.addMConstr(a_bind[new_rows, :], lp_x, gp.GRB.LESS_EQUAL, rhs_bind[new_rows])
                    lp_active.update(new_rows)
                lp_flight_handles[f_idx].RHS = 1.0
                z_minus_map[f_idx] = z_minus_f
        finally:
            lp_m.dispose()

    fast_skip_map: dict[int, bool] = {}
    todo_mip: list[int] = []
    for f_idx in target_indices:
        col_idx = sel_by_flight.get(f_idx)
        val = float(rmp.objectives[col_idx]) if col_idx is not None else 0.0
        w_others = w_hat - val
        z_minus_f = z_minus_map.get(f_idx)
        lp_zero_certified = z_minus_f is not None and z_minus_f <= w_others + 1e-6
        fast_skip = bool(lp_zero_certified or (baseline_ip_optimal and skip_mask[f_idx]))
        fast_skip_map[f_idx] = fast_skip
        if not fast_skip:
            todo_mip.append(f_idx)

    mip_results: dict[int, tuple[float, float, bool]] = {}
    if todo_mip:
        seed_active = tuple(sorted(lp_active))
        req_workers = total_threads if vcg_workers is None else max(1, int(vcg_workers))
        actual_workers = min(req_workers, len(todo_mip))
        per_worker_threads = max(1, total_threads // actual_workers)

        def _solve_chunk(chunk: Sequence[int]) -> dict[int, tuple[float, float, bool]]:
            chunk_out: dict[int, tuple[float, float, bool]] = {}
            mip_active = set(seed_active)
            mip_m = gp.Model("drift-vcg-mip")
            try:
                mip_m.Params.OutputFlag = 0
                mip_m.Params.Threads = per_worker_threads
                mip_m.Params.Seed = 0
                mip_m.Params.TimeLimit = float(per_flight_time_limit_s)
                mip_m.Params.MIPGap = 0.0
                mip_m.Params.MIPGapAbs = max(1e-6, float(mip_gap))
                mip_m.ModelSense = gp.GRB.MAXIMIZE
                mip_x = mip_m.addMVar(n_cols, vtype=gp.GRB.BINARY, obj=rmp.objectives)
                mip_f_constrs = mip_m.addMConstr(
                    f_mat, mip_x, gp.GRB.LESS_EQUAL, np.ones(n_flights, dtype=np.float64)
                )
                if mip_active:
                    act_arr = np.asarray(sorted(mip_active), dtype=np.int64)
                    mip_m.addMConstr(a_bind[act_arr, :], mip_x, gp.GRB.LESS_EQUAL, rhs_bind[act_arr])
                mip_m.update()
                flight_row_handles = mip_f_constrs.tolist()
                mip_vars = mip_x.tolist()

                for f_idx in chunk:
                    col_idx = sel_by_flight.get(f_idx)
                    val = float(rmp.objectives[col_idx]) if col_idx is not None else 0.0
                    w_others = w_hat - val
                    z_minus_f = z_minus_map.get(f_idx)
                    flight_row_handles[f_idx].RHS = 0.0
                    for c_i in cols_by_flight[f_idx]:
                        mip_vars[c_i].UB = 0.0
                    start_vec = base_start.copy()
                    if col_idx is not None:
                        start_vec[col_idx] = 0.0
                    t_end = time.monotonic() + float(per_flight_time_limit_s)
                    best_ub = z_minus_f if z_minus_f is not None else math.inf
                    w_lb = w_others
                    ip_opt = False
                    while True:
                        rem_s = t_end - time.monotonic()
                        if rem_s <= 0.01:
                            break
                        mip_m.Params.TimeLimit = rem_s
                        mip_x.Start = start_vec
                        mip_m.optimize()
                        raw_ub = float(mip_m.ObjBound)
                        if math.isfinite(raw_ub) and abs(raw_ub) < 0.5 * float(gp.GRB.INFINITY):
                            best_ub = min(best_ub, raw_ub)
                        if mip_m.SolCount < 1:
                            break
                        if not lazy_mode:
                            w_lb = max(w_others, float(mip_m.ObjVal))
                            ip_opt = mip_m.Status == gp.GRB.OPTIMAL
                            break
                        cand_x = np.asarray(mip_x.X, dtype=np.float64)
                        viol = np.flatnonzero((a_bind @ cand_x) > rhs_bind + 1e-6)
                        if viol.size == 0:
                            w_lb = max(w_others, float(mip_m.ObjVal))
                            ip_opt = mip_m.Status == gp.GRB.OPTIMAL
                            break
                        new_rows = [int(r) for r in viol.tolist() if int(r) not in mip_active]
                        if not new_rows:
                            raise RuntimeError("MIP violated already-materialized capacity row")
                        mip_m.addMConstr(
                            a_bind[new_rows, :], mip_x, gp.GRB.LESS_EQUAL, rhs_bind[new_rows]
                        )
                        mip_active.update(new_rows)
                    w_ub = max(w_lb, best_ub)
                    for c_i in cols_by_flight[f_idx]:
                        mip_vars[c_i].UB = 1.0
                    flight_row_handles[f_idx].RHS = 1.0
                    chunk_out[f_idx] = (w_lb, w_ub, ip_opt)
            finally:
                mip_m.dispose()
            return chunk_out

        if actual_workers == 1:
            mip_results.update(_solve_chunk(todo_mip))
        else:
            chunks = [todo_mip[w::actual_workers] for w in range(actual_workers)]
            with ThreadPoolExecutor(max_workers=actual_workers) as pool:
                for chunk_out in pool.map(_solve_chunk, chunks):
                    mip_results.update(chunk_out)

    records: dict[int, FlightVcgRecord] = {}
    for f_idx in target_indices:
        fid = int(rmp.flight_ids[f_idx])
        col_idx = sel_by_flight.get(f_idx)
        assigned = col_idx is not None
        val = float(rmp.objectives[col_idx]) if col_idx is not None else 0.0
        w_others = w_hat - val
        p_drift = drift_map[fid].drift_price if fid in drift_map else 0.0
        u_hat = val - p_drift
        z_minus_f = z_minus_map.get(f_idx)
        fast_skip = fast_skip_map[f_idx]
        if fast_skip:
            w_lb = w_others
            w_ub = w_others
            ip_opt = True
        else:
            w_lb, w_ub, ip_opt = mip_results[f_idx]

        if z_minus_f is not None:
            w_ub = min(w_ub, max(w_lb, z_minus_f))
        vcg_lb = max(0.0, w_lb - w_others)
        vcg_ub = max(vcg_lb, w_ub - w_others)
        lp_vcg = None if (z_full is None or z_minus_f is None) else float(z_minus_f - (z_full - val))
        pi_f = None if flight_duals is None else float(flight_duals[f_idx])
        term_a = None if z_full is None else float(z_full - w_hat)
        term_d = None if z_minus_f is None else float(z_minus_f - w_lb)
        term_b = None if pi_f is None else float(pi_f - u_hat)
        term_c = (
            None
            if (z_full is None or z_minus_f is None or pi_f is None)
            else float(z_full - pi_f - z_minus_f)
        )
        records[fid] = FlightVcgRecord(
            flight_id=fid,
            assigned=assigned,
            route_value=val,
            drift_price=p_drift,
            vcg_price_lb=vcg_lb,
            vcg_price_ub=vcg_ub,
            ip_optimal=ip_opt,
            lp_vcg_price=lp_vcg,
            coalition_excess_lb=vcg_lb - p_drift,
            coalition_excess_ub=vcg_ub - p_drift,
            underpriced_strictly=(vcg_lb - p_drift) > 1e-5,
            term_a_f_integrality_gap=term_a,
            term_d_minus_f_integrality_gap=term_d,
            term_b_surplus_regret=term_b,
            term_c_dual_slack=term_c,
            fast_exact_skip=fast_skip,
        )

    total_drift = math.fsum(rec.drift_price for rec in records.values())
    total_vcg_lb = math.fsum(rec.vcg_price_lb for rec in records.values())
    total_vcg_ub = math.fsum(rec.vcg_price_ub for rec in records.values())
    return VcgEvaluationResult(
        records=records,
        baseline_welfare=w_hat,
        lp_objective=z_full,
        total_drift_revenue_evaluated=total_drift,
        total_vcg_lb_evaluated=total_vcg_lb,
        total_vcg_ub_evaluated=total_vcg_ub,
        n_underpriced_strict=sum(1 for rec in records.values() if rec.underpriced_strictly),
        max_coalition_excess_lb=max((rec.coalition_excess_lb for rec in records.values()), default=0.0),
        max_coalition_excess_ub=max((rec.coalition_excess_ub for rec in records.values()), default=0.0),
        n_mip_optimal=sum(1 for rec in records.values() if rec.ip_optimal),
        solve_s=time.monotonic() - started,
    )


__all__ = [
    "CoreConstraintCut",
    "CutTightenedLpResult",
    "DayRaghavanResult",
    "DayRaghavanRoundRecord",
    "DayRaghavanSeparationLpResult",
    "DriftPricingResult",
    "DualSolution",
    "FlightCorePriceRecord",
    "FlightPriceRecord",
    "FlightVcgRecord",
    "LpFractionalitySummary",
    "RmpMatrix",
    "VcgEvaluationResult",
    "compute_day_raghavan_prices",
    "compute_day_raghavan_prices_from_master",
    "compute_drift_prices",
    "compute_drift_prices_from_matrix",
    "compute_rmp_lp_vcg_prices",
    "compute_rmp_vcg_prices",
    "extract_rmp_matrix",
    "resolve_selection_indices",
    "rmp_matrix_from_full_csr",
    "solve_day_raghavan_separation_lp",
    "solve_rmp_lp_duals",
    "solve_surplus_maximizing_ip",
    "summarize_lp_fractionality",
    "tighten_rmp_lp_with_cuts",
]

_DAY_RAGHAVAN_EXPORTS = frozenset({
    "CoreConstraintCut",
    "DayRaghavanResult",
    "DayRaghavanRoundRecord",
    "DayRaghavanSeparationLpResult",
    "FlightCorePriceRecord",
    "compute_day_raghavan_prices",
    "compute_day_raghavan_prices_from_master",
    "solve_day_raghavan_separation_lp",
})


def __getattr__(name: str) -> Any:
    """Lazily re-export Day-Raghavan core pricing symbols to avoid circular imports."""
    if name in _DAY_RAGHAVAN_EXPORTS:
        from . import day_raghavan

        return getattr(day_raghavan, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
