"""Requirement-traced tests for DRIFT LP-dual pricing, VCG externalities, and core bounds."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from freespace_sim.config import SimConfig
from freespace_sim.planner import hexgrid as hg
from freespace_sim.planner.colgen.day_raghavan import (
    compute_day_raghavan_prices,
    compute_day_raghavan_prices_from_master,
    solve_day_raghavan_separation_lp,
)
from freespace_sim.planner.colgen.drift_pricing import (
    RmpMatrix,
    _import_gurobi,
    compute_drift_prices,
    compute_drift_prices_from_matrix,
    compute_rmp_vcg_prices,
    extract_rmp_matrix,
    resolve_selection_indices,
    rmp_matrix_from_full_csr,
    solve_rmp_lp_duals,
    solve_surplus_maximizing_ip,
    summarize_lp_fractionality,
    tighten_rmp_lp_with_cuts,
)
from freespace_sim.planner.colgen.params import ColGenParams
from freespace_sim.planner.colgen.solver import ColGenSolver
from freespace_sim.planner.colgen.zeta import ZetaOptions
from freespace_sim.planner.colgen.zeta_solver import solve_zeta
from freespace_sim.types import FlightRequest, vec


def _make_rmp(
    flight_ids: tuple[int, ...],
    cols: list[tuple[int, float, tuple[int, ...]]],
    cap_rhs: list[float],
    *,
    benefit: float = 100.0,
) -> RmpMatrix:
    """Build a synthetic ``RmpMatrix`` from ``(flight_id, value, claimed_cap_rows)``."""
    fid_to_idx = {fid: i for i, fid in enumerate(flight_ids)}
    n_cols = len(cols)
    n_rows = len(cap_rhs)
    rows: list[int] = []
    col_indices: list[int] = []
    col_flight_idx = np.empty(n_cols, dtype=np.int32)
    objectives = np.empty(n_cols, dtype=np.float64)
    for j, (fid, val, claimed) in enumerate(cols):
        col_flight_idx[j] = fid_to_idx[fid]
        objectives[j] = float(val)
        for r in claimed:
            rows.append(r)
            col_indices.append(j)
    a_cap = csr_matrix(
        (np.ones(len(rows), dtype=np.float64), (rows, col_indices)),
        shape=(n_rows, n_cols),
    )
    a_cap.sort_indices()
    return RmpMatrix(
        a_cap=a_cap,
        cap_rhs=np.asarray(cap_rhs, dtype=np.float64),
        cap_row_keys=None,
        flight_ids=flight_ids,
        col_flight_idx=col_flight_idx,
        objectives=objectives,
        benefit=benefit,
    )


def _optimal_ip_cols(rmp: RmpMatrix) -> list[int]:
    """Solve the baseline binary RMP MIP using ``solve_surplus_maximizing_ip`` at zero duals."""
    cols, _, _ = solve_surplus_maximizing_ip(rmp, np.zeros(rmp.a_cap.shape[0]))
    return cols


def test_integral_packing_lp_duals_dominate_vcg_and_min_price_matches_vcg() -> None:
    """On an integral packing LP, every optimal LP dual satisfies p_f^LP >= p_f^VCG,
    and buyer-optimal ``min_price`` duals match VCG exactly (Leonard 1983).
    """
    # Rows: 0=s1(1), 1=s2(1), 2=s3(1), 3=s4(cap 2 with fixed_load 1 -> B=1), 4=s5(cap 2).
    flight_ids = (10, 20, 30, 40)
    cols = [
        (10, 90.0, (0,)),  # 0
        (10, 70.0, (1,)),  # 1 (selected: 70 + 85 = 155 > 90 + 60)
        (20, 85.0, (0,)),  # 2 (selected)
        (20, 60.0, (2,)),  # 3
        (30, 80.0, (3,)),  # 4 (selected: 80 + 71 = 151 > 75 + 72)
        (30, 75.0, (4,)),  # 5
        (40, 72.0, (3,)),  # 6
        (40, 71.0, (4,)),  # 7 (selected)
    ]
    rmp = _make_rmp(flight_ids, cols, [1.0, 1.0, 1.0, 1.0, 2.0])
    sel_cols = _optimal_ip_cols(rmp)
    assert set(sel_cols) == {1, 2, 4, 7}

    expected_vcg = {10: 0.0, 20: 20.0, 30: 1.0, 40: 0.0}
    rules = ("barrier", "crossover", "min_price", "max_assigned_price")
    # Include min_norm when Gurobi is available.
    try:
        solve_rmp_lp_duals(rmp, rule="min_norm", backend="gurobi")
        rules = (*rules, "min_norm")
    except Exception:
        pass

    for rule in rules:
        dual_sol = solve_rmp_lp_duals(
            rmp,
            rule=rule,
            selected_col_indices=sel_cols if rule == "max_assigned_price" else None,
        )
        assert math.isclose(dual_sol.lp_objective, 306.0, abs_tol=1e-6)
        assert math.isclose(dual_sol.dual_objective, dual_sol.lp_objective, abs_tol=1e-5)

        frac = summarize_lp_fractionality(dual_sol.x, rmp, sel_cols)
        assert frac.n_fractional_columns == 0
        assert frac.integral_flights == 4
        assert frac.split_flights_5pct == 0

        drift = compute_drift_prices_from_matrix(
            rmp,
            sel_cols,
            dual_sol.cap_duals,
            flight_duals=dual_sol.flight_duals,
            rmp_lp_objective=dual_sol.lp_objective,
            global_upper_bound=dual_sol.lp_objective,
        )
        assert drift.individual_rationality_ok
        assert drift.assumption_u_bound_ok
        assert math.isclose(drift.rmp_integrality_gap or 0.0, 0.0, abs_tol=1e-6)

        vcg = compute_rmp_vcg_prices(
            rmp,
            sel_cols,
            drift_prices=drift,
            dual_solution=dual_sol,
            baseline_ip_optimal=True,
        )
        assert vcg.n_mip_optimal == 4
        assert vcg.n_underpriced_strict == 0
        assert vcg.max_coalition_excess_lb <= 1e-6
        for fid, exp in expected_vcg.items():
            rec = vcg.records[fid]
            assert math.isclose(rec.vcg_price_lb, exp, abs_tol=1e-6)
            assert math.isclose(rec.vcg_price_ub, exp, abs_tol=1e-6)
            assert rec.drift_price >= exp - 1e-6
            if rule == "min_price":
                assert math.isclose(rec.drift_price, exp, abs_tol=1e-6)
                assert math.isclose(rec.coalition_excess_lb, 0.0, abs_tol=1e-6)


def test_fractional_odd_cycle_causes_lp_dual_underpricing_below_vcg_and_cuts_restore_vcg() -> None:
    """Fractional odd cycles force LP-dual price p_1^LP < p_1^VCG across every optimal LP dual;
    4-term decomposition holds exactly and rank-1 cell-triple cuts close the gap.
    """
    # Rows: 0=sA(1), 1=sB(1), 2..4=TriA{s23,s24,s34}, 5..7=TriB{s56,s57,s67}
    flight_ids = (1, 2, 3, 4, 5, 6, 7)
    cols = [
        (1, 100.0, (0,)),     # 0: F1 via sA (IP picks sA -> blocks TriA, leaves TriB 290)
        (1, 100.0, (1,)),     # 1: F1 via sB
        (1, 80.0, ()),        # 2: F1 backup
        (2, 100.0, (2, 3)),   # 3: TriA F2
        (2, 100.0, (0, 3)),   # 4: F2 uses sA + s24
        (2, 90.0, ()),        # 5
        (3, 100.0, (2, 4)),   # 6: TriA F3
        (3, 90.0, ()),        # 7
        (4, 100.0, (3, 4)),   # 8: TriA F4
        (4, 90.0, ()),        # 9
        (5, 100.0, (5, 6)),   # 10: TriB F5
        (5, 100.0, (1, 6)),   # 11: F5 uses sB + s57
        (5, 90.0, ()),        # 12
        (6, 100.0, (5, 7)),   # 13: TriB F6
        (6, 90.0, ()),        # 14
        (7, 100.0, (6, 7)),   # 15: TriB F7
        (7, 90.0, ()),        # 16
    ]
    rmp = _make_rmp(flight_ids, cols, [1.0] * 8)
    sel_cols = _optimal_ip_cols(rmp)
    w_hat = float(sum(rmp.objectives[sel_cols]))
    assert math.isclose(w_hat, 670.0, abs_tol=1e-6)

    # Unique optimal dual on sA and sB is 5.0 < 10.0 = p_1^VCG across both barrier and min_price.
    for rule in ("barrier", "min_price"):
        dual_sol = solve_rmp_lp_duals(rmp, rule=rule)
        assert math.isclose(dual_sol.lp_objective, 675.0, abs_tol=1e-6)

        frac = summarize_lp_fractionality(dual_sol.x, rmp, sel_cols)
        assert frac.split_flights_5pct >= 6

        drift = compute_drift_prices_from_matrix(
            rmp,
            sel_cols,
            dual_sol.cap_duals,
            flight_duals=dual_sol.flight_duals,
            rmp_lp_objective=dual_sol.lp_objective,
            global_upper_bound=dual_sol.lp_objective,
        )
        vcg = compute_rmp_vcg_prices(
            rmp,
            sel_cols,
            drift_prices=drift,
            dual_solution=dual_sol,
            baseline_ip_optimal=True,
        )
        rec1 = vcg.records[1]
        assert math.isclose(rec1.vcg_price_lb, 10.0, abs_tol=1e-6)
        assert math.isclose(rec1.vcg_price_ub, 10.0, abs_tol=1e-6)
        assert math.isclose(rec1.drift_price, 5.0, abs_tol=1e-5)
        assert rec1.underpriced_strictly
        assert vcg.max_coalition_excess_lb <= (drift.lambda_ip or 0.0) + 1e-5

        # Verify exact 4-term decomposition: p_VCG - p_LP == Term A - Term D - Term B - Term C.
        assert rec1.term_a_f_integrality_gap is not None
        assert rec1.term_d_minus_f_integrality_gap is not None
        assert rec1.term_b_surplus_regret is not None
        assert rec1.term_c_dual_slack is not None
        rhs_decomp = (
            rec1.term_a_f_integrality_gap
            - rec1.term_d_minus_f_integrality_gap
            - rec1.term_b_surplus_regret
            - rec1.term_c_dual_slack
        )
        assert math.isclose(rec1.vcg_price_lb - rec1.drift_price, rhs_decomp, abs_tol=1e-5)

    # Separating the two rank-1 cell-triple odd-cycle cuts closes the LP-IP gap and lifts p_1^LP = 10.
    cut_res = tighten_rmp_lp_with_cuts(
        rmp,
        max_rounds=3,
        dual_rule="min_price",
        selected_col_indices=sel_cols,
    )
    assert cut_res.n_cell_triple_cuts >= 2
    assert math.isclose(cut_res.base_lp_objective, 675.0, abs_tol=1e-6)
    assert math.isclose(cut_res.tightened_lp_objective, 670.0, abs_tol=1e-6)
    assert cut_res.cell_plus_cut_pricing is not None
    assert math.isclose(
        cut_res.cell_plus_cut_pricing.records[1].drift_price,
        10.0,
        abs_tol=1e-5,
    )


def test_value_capping_unassigned_zero_price_and_denial_cliff_bound() -> None:
    """Verify value capping p_f = min(v_r, sum y_s), unassigned zero price,
    and M=10,000 denial-cliff VCG gap bounded by Lambda_IP.
    """
    # Part A: Route-value cap and unassigned flight zero price on simple 2-flight test.
    # F1 has col 0 {s0} val 5.0; F2 has col 1 {s0} val 50.0. F1 is unassigned, F2 takes s0.
    # Under crossover/min_price/max_assigned_price, y_{s0} can reach 5.0 (or cap test: make F2 col
    # also claim s1 with competing F3 val 48.0 -> y_{s0} >= 5, y_{s1} >= 48 -> sum y_s = 53 > 50!).
    rmp_cap = _make_rmp(
        (1, 2, 3),
        [
            (1, 5.0, (0,)),     # F1 unassigned in IP
            (2, 50.0, (0, 1)),  # F2 selected (50 > 5 + 48? No: 5+48=53! So make F1=5, F3=42 => 50 > 47)
            (3, 42.0, (1,)),    # F3 unassigned in IP
        ],
        [1.0, 1.0],
        benefit=100.0,
    )
    sel_cap = _optimal_ip_cols(rmp_cap)
    assert sel_cap == [1]  # Only F2 served (50 > 47)
    # Manually supply valid duals y = (6.0, 46.0) where sum y = 52.0 > v_2 = 50.0.
    drift_cap = compute_drift_prices_from_matrix(rmp_cap, sel_cap, np.array([6.0, 46.0]))
    assert drift_cap.records[1].assigned is False
    assert drift_cap.records[1].drift_price == 0.0
    assert drift_cap.records[1].recognized_surplus == 0.0
    assert drift_cap.records[2].capped_by_value is True
    assert math.isclose(drift_cap.records[2].raw_dual_cost, 52.0, abs_tol=1e-9)
    assert math.isclose(drift_cap.records[2].drift_price, 50.0, abs_tol=1e-9)
    assert math.isclose(drift_cap.records[2].recognized_surplus, 0.0, abs_tol=1e-9)

    # Part B: M=10,000 denial-cliff dual-triangle (3 flights, 2 routes each across two 3-cell triangles).
    # LP gives x = 0.5 on all 6 routes (total mass 3.0 -> ZERO LP denials, z_LP = 3*M - 15).
    # IP can serve at most 1 flight per triangle -> 2 served, 1 DENIED (w_hat = 2*M - 10).
    # Removing either served flight lets the denied flight enter, so p_f^VCG ~= M >> p_f^LP.
    m_val = 10_000.0
    rmp_cliff = _make_rmp(
        (1, 2, 3),
        [
            (1, m_val - 0.0, (0, 1)),
            (1, m_val - 10.0, (3, 4)),
            (2, m_val - 0.0, (1, 2)),
            (2, m_val - 10.0, (4, 5)),
            (3, m_val - 0.0, (0, 2)),
            (3, m_val - 10.0, (3, 5)),
        ],
        [1.0] * 6,
        benefit=m_val,
    )
    sel_cliff = _optimal_ip_cols(rmp_cliff)
    assert len(sel_cliff) == 2
    for cliff_rule in ("barrier", "min_price"):
        dual_sol = solve_rmp_lp_duals(rmp_cliff, rule=cliff_rule)
        assert dual_sol.lp_objective > 2.9 * m_val
        drift_cliff = compute_drift_prices_from_matrix(
            rmp_cliff,
            sel_cliff,
            dual_sol.cap_duals,
            flight_duals=dual_sol.flight_duals,
            rmp_lp_objective=dual_sol.lp_objective,
            global_upper_bound=dual_sol.lp_objective,
        )
        vcg_cliff = compute_rmp_vcg_prices(
            rmp_cliff,
            sel_cliff,
            drift_prices=drift_cliff,
            dual_solution=dual_sol,
            baseline_ip_optimal=True,
        )
        served_vcgs = [rec.vcg_price_lb for rec in vcg_cliff.records.values() if rec.assigned]
        served_drifts = [rec.drift_price for rec in vcg_cliff.records.values() if rec.assigned]
        assert max(served_vcgs) > 0.9 * m_val
        assert vcg_cliff.max_coalition_excess_lb <= (drift_cliff.lambda_ip or 0.0) + 1e-5
        if cliff_rule == "min_price":
            # Under buyer-optimal duals, y_s stays O(10) while p_f^VCG jumps to ~M = 10,000.
            assert max(served_drifts) <= 20.0
            assert vcg_cliff.max_coalition_excess_lb > 0.9 * m_val


def test_end_to_end_colgen_and_zeta_drift_pricing_consistency() -> None:
    """Verify DRIFT pricing, matrix extraction, and VCG consistency on real DP and Zeta solves."""
    cfg = SimConfig(
        planner="colgen",
        flight_levels_m=(100.0,),
        airspace_ceiling_m=125.0,
        region_size_m=(20_000.0, 20_000.0),
        max_ground_delay_s=8.0,
        cost_air_lateral_per_s=3.0,
    )

    def pt(cell: tuple[int, int]):
        x, y = hg.hex_center(*cell, hg.circumradius(cfg))
        return vec(x, y, cfg.ground_level_m)

    requests = [
        FlightRequest(idx + 1, pt(o), pt(d), 0.0, 0.0)
        for idx, (o, d) in enumerate((
            ((-3, 0), (3, 0)),
            ((0, -3), (0, 3)),
            ((3, 0), (-3, 0)),
        ))
    ]
    params = ColGenParams(
        solver="auto",
        max_air_overrun_hops=3,
        time_limit_s=30.0,
        n_pricing_workers=0,
        ip_gap=1e-6,
    )

    # 1. Production DP ColGenSolver path
    masters: list = []
    dp_res = ColGenSolver().solve(
        requests,
        cfg,
        (),
        params,
        on_iteration=lambda st: masters.append(st["master"]),
    )
    assert masters
    dp_master = masters[-1]
    dp_sel_cols = resolve_selection_indices(dp_master, dp_res.columns, add_missing=True)
    dp_rmp = extract_rmp_matrix(dp_master)
    dp_dual = solve_rmp_lp_duals(dp_rmp, rule="crossover")

    row_dual_map = {
        key: float(val) for key, val in zip(dp_rmp.cap_row_keys or (), dp_dual.cap_duals, strict=True)
    }
    drift_live = compute_drift_prices(
        dp_master.flight_ids,
        dp_res.columns,
        row_dual_map,
        benefit=dp_master.params.M,
        master=dp_master,
        rmp_lp_objective=dp_dual.lp_objective,
        global_upper_bound=dp_res.stats.get("upper_bound"),
    )
    drift_mat = compute_drift_prices_from_matrix(
        dp_rmp,
        dp_sel_cols,
        dp_dual.cap_duals,
        flight_duals=dp_dual.flight_duals,
        rmp_lp_objective=dp_dual.lp_objective,
        global_upper_bound=dp_res.stats.get("upper_bound"),
    )
    assert math.isclose(drift_live.total_drift_revenue, drift_mat.total_drift_revenue, abs_tol=1e-6)
    assert drift_live.individual_rationality_ok
    assert drift_live.assumption_u_bound_ok

    # Also exercise rmp_matrix_from_full_csr round-trip.
    n_f = len(dp_rmp.flight_ids)
    f_rows = np.arange(n_f)
    col_fids = [dp_rmp.flight_ids[i] for i in dp_rmp.col_flight_idx]
    f_mat = csr_matrix(
        (np.ones(len(col_fids)), (dp_rmp.col_flight_idx, np.arange(len(col_fids)))),
        shape=(n_f, len(col_fids)),
    )
    from scipy.sparse import vstack

    full_a = vstack([f_mat, dp_rmp.a_cap], format="csr")
    full_rhs = np.concatenate([np.ones(n_f), dp_rmp.cap_rhs])
    rebuilt = rmp_matrix_from_full_csr(
        full_a,
        full_rhs,
        f_rows,
        col_fids,
        dp_rmp.objectives,
        benefit=dp_rmp.benefit,
        flight_ids=dp_rmp.flight_ids,
    )
    assert rebuilt.a_cap.shape == dp_rmp.a_cap.shape

    # 2. Zeta solve_zeta path
    zeta_res = solve_zeta(
        requests,
        cfg,
        (),
        params,
        options=ZetaOptions(backend="compiled"),
    )
    zeta_rmp = extract_rmp_matrix(zeta_res.master)
    zeta_dual = solve_rmp_lp_duals(zeta_rmp, rule="barrier")
    zeta_sel_cols = [zeta_res.master._column_indices[col] for col in zeta_res.columns.values()]
    zeta_drift = compute_drift_prices_from_matrix(
        zeta_rmp,
        zeta_sel_cols,
        zeta_dual.cap_duals,
        flight_duals=zeta_dual.flight_duals,
        rmp_lp_objective=zeta_dual.lp_objective,
        global_upper_bound=float(zeta_res.stats["upper_bound"]),
    )
    zeta_vcg = compute_rmp_vcg_prices(
        zeta_rmp,
        zeta_sel_cols,
        drift_prices=zeta_drift,
        dual_solution=zeta_dual,
        baseline_ip_optimal=bool(zeta_res.stats.get("ip_optimal")),
    )
    assert zeta_drift.individual_rationality_ok
    assert zeta_drift.assumption_u_bound_ok
    assert zeta_vcg.max_coalition_excess_lb <= (zeta_drift.lambda_ip or 0.0) + 1e-5

    dp_vcg = compute_rmp_vcg_prices(dp_rmp, dp_sel_cols, baseline_ip_optimal=True)
    dp_dr = compute_day_raghavan_prices_from_master(
        dp_master,
        dp_res.columns,
        add_missing_columns=True,
        reference="vcg",
        vcg_prices={fid: rec.vcg_price_lb for fid, rec in dp_vcg.records.items()},
    )
    assert dp_dr.converged
    assert dp_dr.individual_rationality_ok
    assert dp_dr.certified_max_excess_ub <= dp_dr.epsilon + 1e-5
    for fid, rec in dp_vcg.records.items():
        assert dp_dr.records[fid].core_price + dp_dr.epsilon >= rec.vcg_price_lb - 1e-5

    zeta_vcg_map = {fid: rec.vcg_price_lb for fid, rec in zeta_vcg.records.items()}
    for ref_rule in ("vcg", "zero"):
        zeta_dr = compute_day_raghavan_prices_from_master(
            zeta_res.master,
            zeta_res.columns,
            reference=ref_rule,
            vcg_prices=zeta_vcg_map if ref_rule == "vcg" else None,
            baseline_ip_optimal=bool(zeta_res.stats.get("ip_optimal")),
        )
        assert zeta_dr.converged
        assert zeta_dr.individual_rationality_ok
        assert zeta_dr.certified_max_excess_ub <= zeta_dr.epsilon + 1e-5
        for fid, rec in zeta_vcg.records.items():
            assert zeta_dr.records[fid].core_price + zeta_dr.epsilon >= rec.vcg_price_lb - 1e-5


def _brute_force_max_coalition_excess(
    rmp: RmpMatrix,
    selected_col_indices: list[int],
    prices_by_fid: dict[int, float],
) -> tuple[float, float]:
    """Enumerate all 2^N coalitions on small RMPs and return (max_excess, max_coalition_welfare)."""
    from itertools import product

    n_flights = len(rmp.flight_ids)
    cols_by_fpos: list[list[int]] = [[] for _ in range(n_flights)]
    for c_idx, f_pos in enumerate(rmp.col_flight_idx.tolist()):
        if f_pos >= 0:
            cols_by_fpos[f_pos].append(c_idx)

    served_vals = np.zeros(n_flights, dtype=np.float64)
    for c_idx in selected_col_indices:
        served_vals[int(rmp.col_flight_idx[c_idx])] = float(rmp.objectives[c_idx])
    prices = np.asarray([prices_by_fid.get(fid, 0.0) for fid in rmp.flight_ids], dtype=np.float64)

    # Enumerate every valid packing x in {0, 1}^{cols} and evaluate coalition excess e(C).
    best_by_mask: dict[int, float] = {0: 0.0}
    choices_per_flight = [[None, *cols] for cols in cols_by_fpos]
    for combo in product(*choices_per_flight):
        chosen = [c for c in combo if c is not None]
        if chosen and rmp.a_cap.shape[0] > 0:
            x = np.zeros(rmp.objectives.size, dtype=np.float64)
            x[chosen] = 1.0
            if np.any((rmp.a_cap @ x) > rmp.cap_rhs + 1e-9):
                continue
        mask = 0
        welfare = 0.0
        for f_pos, col_idx in enumerate(combo):
            if col_idx is not None:
                mask |= 1 << f_pos
                welfare += float(rmp.objectives[col_idx])
        if welfare > best_by_mask.get(mask, -math.inf):
            best_by_mask[mask] = welfare

    max_excess = -math.inf
    max_welfare = 0.0
    for mask, w_c in best_by_mask.items():
        max_welfare = max(max_welfare, w_c)
        retained = 0.0
        excluded_p = 0.0
        for f_pos in range(n_flights):
            if mask & (1 << f_pos):
                retained += float(served_vals[f_pos])
            else:
                excluded_p += float(prices[f_pos])
        excess = w_c - retained - excluded_p
        max_excess = max(max_excess, excess)
    return max_excess, max_welfare


def _require_backend(backend: str) -> None:
    """Skip Gurobi-specific test variant when Gurobi license/wheel is unavailable."""
    if backend == "gurobi" and _import_gurobi() is None:
        pytest.skip("Gurobi backend unavailable")


@pytest.mark.parametrize("backend", ["gurobi", "scipy"])
def test_day_raghavan_integral_lp_equivalence_matches_vcg_and_min_price(backend: str) -> None:
    """On an integral packing LP, Day-Raghavan CCG terminates in 1 separation check with
    epsilon=0 and p^DR == p^VCG == p^{LP, min_price}; reference='zero' recovers the same point.
    """
    _require_backend(backend)
    flight_ids = (10, 20, 30, 40)
    cols = [
        (10, 90.0, (0,)),
        (10, 70.0, (1,)),
        (20, 85.0, (0,)),
        (20, 60.0, (2,)),
        (30, 80.0, (3,)),
        (30, 75.0, (4,)),
        (40, 72.0, (3,)),
        (40, 71.0, (4,)),
    ]
    rmp = _make_rmp(flight_ids, cols, [1.0, 1.0, 1.0, 1.0, 2.0])
    sel_cols = _optimal_ip_cols(rmp)
    expected_vcg = {10: 0.0, 20: 20.0, 30: 1.0, 40: 0.0}

    res_vcg = compute_day_raghavan_prices(
        rmp,
        sel_cols,
        reference="vcg",
        baseline_ip_optimal=True,
        backend=backend,
    )
    assert res_vcg.converged
    assert res_vcg.termination_reason == "optimal"
    assert res_vcg.rounds_run == 1
    assert len(res_vcg.cuts) == 0
    assert math.isclose(res_vcg.epsilon, 0.0, abs_tol=1e-7)
    assert res_vcg.certified_max_excess_ub <= 1e-6
    assert res_vcg.individual_rationality_ok
    assert math.isclose(res_vcg.total_core_revenue, 21.0, abs_tol=1e-6)
    for fid, exp in expected_vcg.items():
        assert math.isclose(res_vcg.records[fid].core_price, exp, abs_tol=1e-6)

    res_zero = compute_day_raghavan_prices(
        rmp,
        sel_cols,
        reference="zero",
        backend=backend,
    )
    assert res_zero.converged
    assert math.isclose(res_zero.epsilon, 0.0, abs_tol=1e-7)
    assert res_zero.certified_max_excess_ub <= 1e-6
    assert math.isclose(res_zero.total_core_revenue, 21.0, abs_tol=1e-5)
    for fid, exp in expected_vcg.items():
        assert math.isclose(res_zero.records[fid].core_price, exp, abs_tol=1e-4)


@pytest.mark.parametrize("backend", ["gurobi", "scipy"])
@pytest.mark.parametrize("reference", ["vcg", "zero"])
def test_day_raghavan_package_complement_and_odd_cycle_gadgets(
    backend: str,
    reference: str,
) -> None:
    """Verify multi-flight blockage resolution (p^VCG=0 -> $15/$15 split) and 7-flight
    fractional odd-cycle VCG enforcement with brute-force 2^N coalition stability.
    """
    _require_backend(backend)
    # 1. Package-complement corridor gadget (M = 10,000): VCG=0 everywhere, joint blockage = $30.
    m_val = 10_000.0
    rmp_pkg = _make_rmp(
        (1, 2, 3, 4),
        [
            (1, m_val, (0,)),         # A fast via s0 (selected)
            (1, m_val - 50.0, ()),    # A detour backup
            (2, m_val, (1,)),         # B fast via s1 (selected)
            (2, m_val - 50.0, ()),    # B detour backup
            (3, m_val, (0, 1)),       # C corridor via s0+s1 (blocked)
            (3, m_val - 30.0, ()),    # C detour backup (selected)
            (4, m_val, (2,)),         # D independent on s2 (selected)
        ],
        [1.0, 1.0, 1.0],
        benefit=m_val,
    )
    sel_pkg = _optimal_ip_cols(rmp_pkg)
    assert set(sel_pkg) == {0, 2, 5, 6}
    vcg_pkg = compute_rmp_vcg_prices(
        rmp_pkg,
        sel_pkg,
        baseline_ip_optimal=True,
        backend="highs" if backend == "scipy" else "gurobi",
    )
    for fid in (1, 2, 3, 4):
        assert math.isclose(vcg_pkg.records[fid].vcg_price_lb, 0.0, abs_tol=1e-6)

    dr_pkg = compute_day_raghavan_prices(
        rmp_pkg,
        sel_pkg,
        reference=reference,
        baseline_ip_optimal=True,
        backend=backend,
    )
    assert dr_pkg.converged
    assert dr_pkg.individual_rationality_ok
    assert math.isclose(dr_pkg.epsilon, 0.0, abs_tol=1e-7)
    assert math.isclose(dr_pkg.total_core_revenue, 30.0, abs_tol=1e-5)
    assert math.isclose(dr_pkg.records[1].core_price, 15.0, abs_tol=1e-4)
    assert math.isclose(dr_pkg.records[2].core_price, 15.0, abs_tol=1e-4)
    assert math.isclose(dr_pkg.records[3].core_price, 0.0, abs_tol=1e-4)
    assert math.isclose(dr_pkg.records[4].core_price, 0.0, abs_tol=1e-4)
    assert dr_pkg.certified_max_excess_ub <= 1e-6

    pkg_prices = {fid: rec.core_price for fid, rec in dr_pkg.records.items()}
    pkg_excess, _ = _brute_force_max_coalition_excess(rmp_pkg, sel_pkg, pkg_prices)
    assert pkg_excess <= 1e-7

    # 2. 7-flight symmetric two-triangle fractional gadget (LP dual underprices F1 at $5 < $10 VCG).
    rmp_tri = _make_rmp(
        (1, 2, 3, 4, 5, 6, 7),
        [
            (1, 100.0, (0,)),
            (1, 100.0, (1,)),
            (1, 80.0, ()),
            (2, 100.0, (2, 3)),
            (2, 100.0, (0, 3)),
            (2, 90.0, ()),
            (3, 100.0, (2, 4)),
            (3, 90.0, ()),
            (4, 100.0, (3, 4)),
            (4, 90.0, ()),
            (5, 100.0, (5, 6)),
            (5, 100.0, (1, 6)),
            (5, 90.0, ()),
            (6, 100.0, (5, 7)),
            (6, 90.0, ()),
            (7, 100.0, (6, 7)),
            (7, 90.0, ()),
        ],
        [1.0] * 8,
    )
    sel_tri = _optimal_ip_cols(rmp_tri)
    dr_tri = compute_day_raghavan_prices(
        rmp_tri,
        sel_tri,
        reference=reference,
        baseline_ip_optimal=True,
        backend=backend,
    )
    assert dr_tri.converged
    assert dr_tri.individual_rationality_ok
    assert math.isclose(dr_tri.epsilon, 0.0, abs_tol=1e-6)
    assert dr_tri.records[1].core_price >= 10.0 - 1e-5
    assert dr_tri.certified_max_excess_ub <= 1e-6

    tri_prices = {fid: rec.core_price for fid, rec in dr_tri.records.items()}
    tri_excess, _ = _brute_force_max_coalition_excess(rmp_tri, sel_tri, tri_prices)
    assert tri_excess <= 1e-6


@pytest.mark.parametrize("backend", ["gurobi", "scipy"])
@pytest.mark.parametrize("reference", ["vcg", "zero"])
def test_day_raghavan_suboptimal_baseline_least_core_guard(
    backend: str,
    reference: str,
) -> None:
    """When baseline x_hat is suboptimal by Delta > 0, Master stays feasible with
    epsilon* == Delta and brute-force excess <= epsilon* across all 2^N coalitions.
    """
    _require_backend(backend)

    # Case A: Route-suboptimal all-served schedule on the package-complement gadget (Delta = 70).
    m_val = 10_000.0
    rmp_pkg = _make_rmp(
        (1, 2, 3, 4),
        [
            (1, m_val, (0,)),
            (1, m_val - 50.0, ()),
            (2, m_val, (1,)),
            (2, m_val - 50.0, ()),
            (3, m_val, (0, 1)),
            (3, m_val - 30.0, ()),
            (4, m_val, (2,)),
        ],
        [1.0, 1.0, 1.0],
        benefit=m_val,
    )
    subopt_all = [1, 3, 4, 6]  # w_hat = 39900 vs w* = 39970 -> Delta = 70.0
    dr_a = compute_day_raghavan_prices(
        rmp_pkg,
        subopt_all,
        reference=reference,
        baseline_ip_optimal=False,
        backend=backend,
    )
    assert dr_a.converged
    assert dr_a.individual_rationality_ok
    assert math.isclose(dr_a.epsilon, 70.0, abs_tol=1e-4)
    assert dr_a.certified_max_excess_ub <= dr_a.epsilon + 1e-5
    prices_a = {fid: rec.core_price for fid, rec in dr_a.records.items()}
    excess_a, _ = _brute_force_max_coalition_excess(rmp_pkg, subopt_all, prices_a)
    assert excess_a <= dr_a.epsilon + 1e-5
    assert excess_a >= dr_a.epsilon - 1e-5

    # Case B: Suboptimal partial-denial schedule where unassigned flight has p_f^VCG > 0.
    rmp_deny = _make_rmp(
        (1, 2, 3),
        [
            (1, 100.0, (0,)),
            (2, 90.0, (0,)),
            (3, 95.0, (1,)),
        ],
        [1.0, 1.0],
        benefit=100.0,
    )
    subopt_deny = [1]  # Serves only F2 (90) vs w* = 195 (F1 + F3) -> Delta = 105.0
    dr_b = compute_day_raghavan_prices(
        rmp_deny,
        subopt_deny,
        reference=reference,
        baseline_ip_optimal=False,
        backend=backend,
    )
    assert dr_b.converged
    assert dr_b.individual_rationality_ok
    assert math.isclose(dr_b.records[1].core_price, 0.0, abs_tol=1e-9)
    assert math.isclose(dr_b.records[3].core_price, 0.0, abs_tol=1e-9)
    assert math.isclose(dr_b.epsilon, 105.0, abs_tol=1e-4)
    assert dr_b.certified_max_excess_ub <= dr_b.epsilon + 1e-5
    prices_b = {fid: rec.core_price for fid, rec in dr_b.records.items()}
    excess_b, _ = _brute_force_max_coalition_excess(rmp_deny, subopt_deny, prices_b)
    assert math.isclose(excess_b, dr_b.epsilon, abs_tol=1e-5)


def test_colgen_params_zeta_dr_validation_and_pickle_backcompat() -> None:
    """Validate new ColGenParams Day-Raghavan controls and pre-Phase-2 __setstate__ defaults."""
    import dataclasses

    default_p = ColGenParams()
    assert default_p.zeta_pricing_mode == "lp"
    assert default_p.zeta_dr_ip_time_limit_s == 5.0
    assert default_p.zeta_dr_time_limit_s == 10.0
    assert default_p.zeta_dr_max_iters == 25

    norm_p = ColGenParams(zeta_pricing_mode="DAY_RAGHAVAN", zeta_dr_ip_time_limit_s=2, zeta_dr_max_iters=10)
    assert norm_p.zeta_pricing_mode == "day_raghavan"
    assert isinstance(norm_p.zeta_dr_ip_time_limit_s, float) and norm_p.zeta_dr_ip_time_limit_s == 2.0
    assert norm_p.zeta_dr_max_iters == 10
    spatial_p = ColGenParams(zeta_pricing_mode="DR_SPATIAL")
    assert spatial_p.zeta_pricing_mode == "dr_spatial"

    with pytest.raises(TypeError, match="zeta_pricing_mode"):
        ColGenParams(zeta_pricing_mode=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="zeta_pricing_mode"):
        ColGenParams(zeta_pricing_mode="unknown")
    for name in ("zeta_dr_ip_time_limit_s", "zeta_dr_time_limit_s"):
        with pytest.raises(TypeError, match=name):
            ColGenParams(**{name: True})
        with pytest.raises(ValueError, match=name):
            ColGenParams(**{name: 0.0})
        with pytest.raises(ValueError, match=name):
            ColGenParams(**{name: math.inf})
    with pytest.raises(TypeError, match="zeta_dr_max_iters"):
        ColGenParams(zeta_dr_max_iters=True)
    with pytest.raises(ValueError, match="zeta_dr_max_iters"):
        ColGenParams(zeta_dr_max_iters=-1)

    # Positional slot unpickling from a snapshot lacking the 4 appended fields.
    all_fields = dataclasses.fields(ColGenParams)
    old_state = [getattr(default_p, f.name) for f in all_fields[:-4]]
    restored = object.__new__(ColGenParams)
    restored.__setstate__(old_state)
    assert restored.zeta_pricing_mode == "lp"
    assert restored.zeta_dr_ip_time_limit_s == 5.0
    assert restored.zeta_dr_time_limit_s == 10.0
    assert restored.zeta_dr_max_iters == 25


@pytest.mark.parametrize("backend", ["gurobi", "scipy"])
def test_day_raghavan_on_better_schedule_upgrade(backend: str) -> None:
    """Verify on_better_schedule='upgrade' promotes strictly better full-pool schedules,
    including local reference='zero' improvements where untouched flights are pruned.
    """
    _require_backend(backend)
    m_val = 10_000.0
    rmp_pkg = _make_rmp(
        (1, 2, 3, 4),
        [
            (1, m_val, (0,)),
            (1, m_val - 50.0, ()),
            (2, m_val, (1,)),
            (2, m_val - 50.0, ()),
            (3, m_val, (0, 1)),
            (3, m_val - 30.0, ()),
            (4, m_val, (2,)),
        ],
        [1.0, 1.0, 1.0],
        benefit=m_val,
    )
    subopt_all = [1, 3, 4, 6]  # w_hat = 39900 vs w* = 39970
    dr_pkg = compute_day_raghavan_prices(
        rmp_pkg,
        subopt_all,
        reference="zero",
        on_better_schedule="upgrade",
        backend=backend,
    )
    assert dr_pkg.converged
    assert dr_pkg.schedule_upgrades >= 1
    assert set(dr_pkg.selected_col_indices) == {0, 2, 5, 6}
    assert math.isclose(dr_pkg.baseline_welfare, 39_970.0, abs_tol=1e-5)
    assert math.isclose(dr_pkg.epsilon, 0.0, abs_tol=1e-6)
    assert math.isclose(dr_pkg.records[1].core_price, 15.0, abs_tol=1e-4)
    assert math.isclose(dr_pkg.records[2].core_price, 15.0, abs_tol=1e-4)
    assert math.isclose(dr_pkg.records[3].core_price, 0.0, abs_tol=1e-4)
    assert math.isclose(dr_pkg.records[4].core_price, 0.0, abs_tol=1e-4)
    pkg_prices = {fid: rec.core_price for fid, rec in dr_pkg.records.items()}
    pkg_excess, _ = _brute_force_max_coalition_excess(
        rmp_pkg, list(dr_pkg.selected_col_indices), pkg_prices
    )
    assert pkg_excess <= 1e-6

    # Local improvement where untouched Flight 3 has v_tilde == 0 at p=0 and is pruned.
    rmp_local = _make_rmp(
        (1, 2, 3),
        [
            (1, 100.0, (0,)),  # 0
            (1, 95.0, (1,)),   # 1 (suboptimal baseline)
            (2, 90.0, (1,)),   # 2
            (2, 60.0, (2,)),   # 3 (suboptimal baseline)
            (3, 100.0, (3,)),  # 4 (untouched, pruned at p=0)
        ],
        [1.0, 1.0, 1.0, 1.0],
        benefit=100.0,
    )
    dr_local = compute_day_raghavan_prices(
        rmp_local,
        [1, 3, 4],
        reference="zero",
        on_better_schedule="upgrade",
        backend=backend,
    )
    assert dr_local.converged
    assert dr_local.schedule_upgrades >= 1
    assert set(dr_local.selected_col_indices) == {0, 2, 4}
    assert math.isclose(dr_local.baseline_welfare, 290.0, abs_tol=1e-6)
    assert math.isclose(dr_local.epsilon, 0.0, abs_tol=1e-6)


@pytest.mark.parametrize("backend", ["gurobi", "scipy"])
def test_day_raghavan_separation_lp_duals_and_global_bound(backend: str) -> None:
    """Verify Separation-LP dual non-negativity, exact reduced-cost identity, Lagrangian
    bound validity (even under partial CCG), and contested obstacle weights.
    """
    from freespace_sim.planner.route_domain import RowKey

    _require_backend(backend)
    rmp_base = _make_rmp(
        (1, 2, 3, 4, 5, 6, 7, 8),
        [
            (1, 100.0, (0,)),
            (1, 100.0, (1,)),
            (1, 80.0, ()),
            (2, 100.0, (2, 3)),
            (2, 100.0, (0, 3)),
            (2, 90.0, ()),
            (3, 100.0, (2, 4)),
            (3, 90.0, ()),
            (4, 100.0, (3, 4)),
            (4, 90.0, ()),
            (5, 100.0, (5, 6)),
            (5, 100.0, (1, 6)),
            (5, 90.0, ()),
            (6, 100.0, (5, 7)),
            (6, 90.0, ()),
            (7, 100.0, (6, 7)),
            (7, 90.0, ()),
            (8, 100.0, (8,)),  # isolated uncontested flight
        ],
        [1.0] * 9,
    )
    row_keys = tuple(RowKey.cell(i, 0, 0, 0) for i in range(9))
    rmp_tri = RmpMatrix(
        a_cap=rmp_base.a_cap,
        cap_rhs=rmp_base.cap_rhs,
        cap_row_keys=row_keys,
        flight_ids=rmp_base.flight_ids,
        col_flight_idx=rmp_base.col_flight_idx,
        objectives=rmp_base.objectives,
        benefit=rmp_base.benefit,
    )
    sel_tri = _optimal_ip_cols(rmp_tri)
    opt_welfare = float(np.sum(rmp_tri.objectives[sel_tri]))

    for max_iters in (1, 100):
        dr_res = compute_day_raghavan_prices(
            rmp_tri,
            sel_tri,
            reference="zero",
            max_iters=max_iters,
            backend=backend,
        )
        sep = solve_day_raghavan_separation_lp(rmp_tri, dr_res, backend=backend)
        assert all(isinstance(k, RowKey) for k in sep.row_duals)
        assert all(v >= 0.0 for v in sep.row_duals.values())
        assert all(v >= 0.0 for v in sep.residual_flight_duals.values())
        assert math.isclose(
            sep.rmp_dual_objective,
            dr_res.baseline_welfare - dr_res.total_core_revenue + sep.dual_sep_objective,
            abs_tol=1e-7,
        )
        assert sep.rmp_dual_objective >= opt_welfare - 1e-7
        col_charge = np.asarray(rmp_tri.a_cap.T @ sep.cap_duals, dtype=np.float64).ravel()
        for j in range(int(rmp_tri.objectives.size)):
            fid = rmp_tri.flight_ids[int(rmp_tri.col_flight_idx[j])]
            rc = float(rmp_tri.objectives[j] - col_charge[j] - sep.flight_duals[fid])
            assert rc <= 1e-9
        assert sep.obstacle_weights.shape == (int(rmp_tri.objectives.size),)
        assert np.all(np.isfinite(sep.obstacle_weights)) and np.all(sep.obstacle_weights >= -1e-12)
        flight_sums = np.bincount(
            rmp_tri.col_flight_idx, weights=sep.obstacle_weights, minlength=len(rmp_tri.flight_ids)
        )
        assert np.all(flight_sums <= 1.0 + 1e-9)
        assert math.isclose(float(sep.obstacle_weights[-1]), 1.0, abs_tol=1e-9)

    # Package-complement at p=0 shifts F3's weight 0.55 onto the blocking route (col 4).
    m_val = 10_000.0
    rmp_pkg = _make_rmp(
        (1, 2, 3, 4),
        [
            (1, m_val, (0,)),
            (1, m_val - 50.0, ()),
            (2, m_val, (1,)),
            (2, m_val - 50.0, ()),
            (3, m_val, (0, 1)),
            (3, m_val - 30.0, ()),
            (4, m_val, (2,)),
        ],
        [1.0, 1.0, 1.0],
        benefit=m_val,
    )
    dr_zero0 = compute_day_raghavan_prices(
        rmp_pkg, [0, 2, 5, 6], reference="zero", max_iters=0, backend=backend
    )
    sep_pkg = solve_day_raghavan_separation_lp(rmp_pkg, dr_zero0, backend=backend)
    assert math.isclose(float(sep_pkg.obstacle_weights[4]), 0.55, abs_tol=1e-6)
    assert math.isclose(float(sep_pkg.obstacle_weights[5]), 0.45, abs_tol=1e-6)
    assert math.isclose(float(sep_pkg.obstacle_weights[6]), 1.0, abs_tol=1e-6)


@pytest.mark.parametrize("lp_solver", ["gurobi", "highs"])
@pytest.mark.parametrize("obstacle_mode", ["off", "br"])
def test_solve_zeta_day_raghavan_pricing_modes_and_backends(
    lp_solver: str,
    obstacle_mode: str,
) -> None:
    """End-to-end solve_zeta with zeta_pricing_mode='day_raghavan' across solvers and
    obstacle modes ('off' and 'br' with persistent worker pool), checking feasibility and bounds.
    """
    if lp_solver == "gurobi" and _import_gurobi() is None:
        pytest.skip("Gurobi backend unavailable")
    cfg = SimConfig(
        planner="colgen",
        flight_levels_m=(100.0,),
        airspace_ceiling_m=125.0,
        region_size_m=(20_000.0, 20_000.0),
        max_ground_delay_s=8.0,
        cost_air_lateral_per_s=3.0,
    )

    def pt(cell: tuple[int, int]):
        x, y = hg.hex_center(*cell, hg.circumradius(cfg))
        return vec(x, y, cfg.ground_level_m)

    requests = [
        FlightRequest(idx + 1, pt(o), pt(d), 0.0, 0.0)
        for idx, (o, d) in enumerate((
            ((-3, 0), (3, 0)),
            ((0, -3), (0, 3)),
            ((3, 0), (-3, 0)),
        ))
    ]
    params = ColGenParams(
        solver=lp_solver,
        max_air_overrun_hops=3,
        time_limit_s=45.0,
        n_pricing_workers=2 if obstacle_mode == "br" else 0,
        ip_gap=1e-6,
        lp_gap=0.0,
        zeta_pricing_mode="day_raghavan",
        zeta_obstacle_mode=obstacle_mode,
        zeta_dr_ip_time_limit_s=5.0,
        zeta_dr_time_limit_s=5.0,
        zeta_dr_max_iters=15,
    )
    res = solve_zeta(requests, cfg, (), params, options=ZetaOptions(backend="compiled"))
    assert res.master.is_claim_feasible(res.columns)
    assert res.stats["violated_rows"] == 0
    assert res.stats["collision_pair"] is None
    assert res.stats["lp_objective"] is None
    assert res.stats["zeta_pricing_mode"] == "day_raghavan"
    assert res.stats["zeta_obstacle_mode"] == obstacle_mode
    assert res.stats["pricing_bound_certified"] is True
    assert res.stats["global_cost_lower_bound"] <= res.stats["objective_cost"] + 1e-5
    assert res.stats["gap_metric"] == "cost"
    assert res.stats["ip_gap"] == res.stats["global_integer_gap"]
    assert res.stats["ip_gap"] == res.stats["global_integer_gap_cost"] == res.stats["ip_gap_cost"]
    assert math.isfinite(res.stats["ip_gap_revenue"])
    assert res.stats["ip_gap_met"] is (res.stats["ip_gap"] <= params.ip_gap)
    assert res.stats["restricted_ip_gap"] == res.stats["restricted_ip_gap_cost"]
    assert math.isinf(res.stats["lp_gap"]) and math.isinf(res.stats["lp_gap_cost"])
    assert res.stats["history"]
    for entry in res.stats["history"]:
        assert entry["pricing_mode"] == "day_raghavan"
        assert entry["lp_objective"] is None
        assert entry["lp_gap"] == entry["lp_gap_cost"]
        assert "dr_ip_cost" in entry
        assert "dr_core_revenue" in entry
        assert "dr_sep_lp_objective" in entry


def test_dr_spatial_taxed_winner_escape_and_zero_lp_solves() -> None:
    """Verify dr_spatial blocks contested cells on an undelayed taxed winner, discovers a
    strictly cheaper conflict-free detour, and executes zero RMP-LP / Separation-LP solves.
    """
    from freespace_sim.planner.colgen.day_raghavan import compute_day_raghavan_prices
    from freespace_sim.planner.colgen.drift_pricing import (
        extract_rmp_matrix,
        resolve_selection_indices,
    )
    from freespace_sim.planner.colgen.master import RestrictedMaster
    from freespace_sim.planner.colgen.network import (
        RowIndex,
        StaticTerminalCatalog,
        build_flight_graph,
    )
    from freespace_sim.planner.colgen.spatial_diversity import build_dr_spatial_filter_specs
    from freespace_sim.planner.colgen.zeta import ZetaGraph
    from freespace_sim.planner.colgen.zeta_pool import build_seed_columns

    cfg = SimConfig(
        planner="colgen",
        flight_levels_m=(100.0,),
        airspace_ceiling_m=125.0,
        region_size_m=(20_000.0, 20_000.0),
        max_ground_delay_s=20.0,
        cost_air_lateral_per_s=0.25,
    )

    def pt(cell: tuple[int, int]):
        x, y = hg.hex_center(*cell, hg.circumradius(cfg))
        return vec(x, y, cfg.ground_level_m)

    # F1 and F2 cross at (0, 0). F1 has a cheap spatial detour (0.25x air cost);
    # F2 must otherwise take ground delay (1.0x cost) or be denied.
    requests = [
        FlightRequest(1, pt((-3, 0)), pt((3, 0)), 0.0, 0.0),
        FlightRequest(2, pt((0, -3)), pt((0, 3)), 0.0, 0.0),
    ]
    params = ColGenParams(
        solver="highs",
        max_air_overrun_hops=2,
        time_limit_s=30.0,
        ip_gap=1e-6,
        lp_gap=0.0,
        zeta_pricing_mode="dr_spatial",
        zeta_parallel_init=False,
        zeta_detour_ladder_steps=0,
        zeta_dr_ip_time_limit_s=5.0,
        zeta_dr_time_limit_s=5.0,
        zeta_dr_max_iters=15,
    )
    opts = ZetaOptions(backend="compiled")

    # Directly verify Round-1 seed-pool classification catches F1 as taxed_only with contested cells.
    catalog = StaticTerminalCatalog((), cfg)
    row_index = RowIndex()
    graphs = {
        req.flight_id: ZetaGraph(build_flight_graph(req, cfg, catalog, params), cfg, row_index, opts)
        for req in requests
    }
    master = RestrictedMaster((1, 2), row_index, params)
    pool_by_flight: dict[int, list] = {}
    for fid, g in graphs.items():
        cols = list(build_seed_columns(g, params, (), frozenset(), None).columns)
        master.add_columns(cols)
        pool_by_flight[fid] = cols
    init_inc = master.solve_ip(master.complete_selection({}), budget_s=5.0, eager=True)
    seed_cost = len(requests) * params.M - master.objective_of(init_inc)
    rmp = extract_rmp_matrix(master, materialize_bindable=True)
    sel_cols = resolve_selection_indices(master, init_inc)
    dr_seed = compute_day_raghavan_prices(
        rmp, sel_cols, reference="zero", on_better_schedule="upgrade", backend="scipy"
    )
    plan = build_dr_spatial_filter_specs(
        master, rmp, dr_seed, graphs, row_index, {}, pool_by_flight, params
    )
    taxed_fids = [fid for fid, rec in dr_seed.records.items() if rec.assigned and rec.core_price > 1e-6]
    assert len(taxed_fids) == 1
    taxed_fid = taxed_fids[0]
    assert plan.n_taxed_only == 1
    assert taxed_fid in plan.specs
    assert plan.specs[taxed_fid][0].extra_forbidden & plan.base_cols[taxed_fid].claims

    # End-to-end solve_zeta in dr_spatial mode must find the escape detour and drop cost strictly.
    res = solve_zeta(requests, cfg, (), params, options=opts)
    assert res.master.is_claim_feasible(res.columns)
    assert res.stats["violated_rows"] == 0
    assert res.stats["collision_pair"] is None
    assert res.stats["zeta_pricing_mode"] == "dr_spatial"
    assert res.stats["lp_wall_s"] == 0.0
    assert res.stats["dr_sep_lp_wall_s"] == 0.0
    assert res.stats["lp_objective"] is None
    from freespace_sim.planner.colgen.gaps import certified_schedule_gap_stats

    assert res.stats["pricing_bound_certified"] is False
    assert math.isinf(res.stats["ip_gap"])
    assert math.isinf(res.stats["global_integer_gap"])
    assert math.isinf(res.stats["lp_gap"])
    assert res.stats["ip_gap_met"] is False
    ext_gap = certified_schedule_gap_stats(
        res.stats["objective_cost"], 0.0, n_flights=len(requests), benefit=params.M
    )
    assert ext_gap["ip_gap"] == pytest.approx(
        res.stats["objective_cost"] / max(1.0, abs(res.stats["objective_cost"]))
    )
    assert res.stats["termination_reason"] == "no_improving_columns"
    assert res.stats["objective_cost"] < seed_cost - 1e-3
    assert res.stats["history"][0]["dr_spatial_taxed_only"] == 1
    assert res.stats["history"][0]["dr_sep_lp_s"] == 0.0


@pytest.mark.parametrize("lp_solver", ["gurobi", "highs"])
def test_dr_spatial_worker_pool_parity_and_claim_feasibility(lp_solver: str) -> None:
    """Verify serial vs. 2-worker dr_spatial parity, claim feasibility, and zero LP solves."""
    if lp_solver == "gurobi" and _import_gurobi() is None:
        pytest.skip("Gurobi backend unavailable")
    cfg = SimConfig(
        planner="colgen",
        flight_levels_m=(100.0,),
        airspace_ceiling_m=125.0,
        region_size_m=(20_000.0, 20_000.0),
        max_ground_delay_s=8.0,
        cost_air_lateral_per_s=3.0,
    )

    def pt(cell: tuple[int, int]):
        x, y = hg.hex_center(*cell, hg.circumradius(cfg))
        return vec(x, y, cfg.ground_level_m)

    requests = [
        FlightRequest(idx + 1, pt(o), pt(d), 0.0, 0.0)
        for idx, (o, d) in enumerate((
            ((-3, 0), (3, 0)),
            ((0, -3), (0, 3)),
            ((3, 0), (-3, 0)),
        ))
    ]
    from dataclasses import replace

    base_params = ColGenParams(
        solver=lp_solver,
        max_air_overrun_hops=3,
        time_limit_s=45.0,
        ip_gap=1e-6,
        lp_gap=0.0,
        zeta_pricing_mode="dr_spatial",
        zeta_parallel_init=False,
        zeta_dr_ip_time_limit_s=5.0,
        zeta_dr_time_limit_s=5.0,
        zeta_dr_max_iters=15,
        n_pricing_workers=0,
    )
    res_serial = solve_zeta(
        requests, cfg, (), base_params,
        options=ZetaOptions(backend="compiled"),
    )
    res_pool = solve_zeta(
        requests, cfg, (), replace(base_params, n_pricing_workers=2),
        options=ZetaOptions(backend="compiled"),
    )
    for res in (res_serial, res_pool):
        assert res.master.is_claim_feasible(res.columns)
        assert res.stats["violated_rows"] == 0
        assert res.stats["collision_pair"] is None
        assert res.stats["lp_wall_s"] == 0.0
        assert res.stats["dr_sep_lp_wall_s"] == 0.0
        assert res.stats["lp_objective"] is None
        assert res.stats["pricing_bound_certified"] is False
    assert math.isclose(
        res_serial.stats["objective_cost"], res_pool.stats["objective_cost"], abs_tol=1e-6
    )


@pytest.mark.parametrize("backend", ["gurobi", "scipy"])
def test_vcg_zero_externality_prefilter_and_parallel_workers(backend: str) -> None:
    """Verify backward-vacating zero-externality VCG pre-filter catches 2-hop swap chains,
    skips unassigned and zero-externality flights, and matches serial unpruned VCG exactly.
    """
    _require_backend(backend)
    rmp = _make_rmp(
        (1, 2, 3, 4, 5, 6, 7),
        [
            # 2-hop swap chain: F3 gains +20 by taking cell 1, forcing F2 to take a 0-loss
            # detour onto cell 0 (vacating cell 1 and evicting F1).
            (1, 100.0, (0,)),   # 0 (baseline F1)
            (1, 80.0, ()),      # 1
            (2, 100.0, (1,)),   # 2 (baseline F2)
            (2, 100.0, (0,)),   # 3 (0-loss detour onto cell 0!)
            (3, 100.0, (1,)),   # 4 (F3 improving +20)
            (3, 80.0, ()),      # 5 (baseline F3)
            # F4 unassigned, blocked on cell 0 (value 15 < F1's loss 20, so baseline is optimal).
            (4, 15.0, (0,)),    # 6
            # F5 structurally uncontested
            (5, 100.0, (3,)),   # 7 (baseline F5)
            # F6 and F7 share bindable cell 4 (cap=1), but neither has a strictly improving route
            (6, 100.0, (4,)),   # 8 (baseline F6)
            (7, 100.0, (5,)),   # 9 (baseline F7)
            (7, 90.0, (4,)),    # 10 (worse alternative touching cell 4)
        ],
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        benefit=100.0,
    )
    sel = [0, 2, 5, 7, 8, 9]
    assert math.isclose(
        float(np.sum(rmp.objectives[sel])),
        float(np.sum(rmp.objectives[_optimal_ip_cols(rmp)])),
        abs_tol=1e-6,
    )
    res_base = compute_rmp_vcg_prices(
        rmp,
        sel,
        baseline_ip_optimal=True,
        backend=backend,
        vcg_workers=1,
        zero_externality_prefilter=False,
        threads=1,
    )
    res_acc = compute_rmp_vcg_prices(
        rmp,
        sel,
        baseline_ip_optimal=True,
        backend=backend,
        vcg_workers=4,
        zero_externality_prefilter=True,
        threads=4 if backend == "gurobi" else 1,
    )
    for fid in rmp.flight_ids:
        assert math.isclose(
            res_acc.records[fid].vcg_price_lb, res_base.records[fid].vcg_price_lb, abs_tol=1e-6
        )
    # 2-hop chain flights F1 and F2 must retain exact VCG price 20.0 (never falsely skipped).
    assert math.isclose(res_acc.records[1].vcg_price_lb, 20.0, abs_tol=1e-6)
    assert math.isclose(res_acc.records[2].vcg_price_lb, 20.0, abs_tol=1e-6)
    assert not res_acc.records[1].fast_exact_skip
    assert not res_acc.records[2].fast_exact_skip
    # F3 (no rival needs its row), unassigned F4, uncontested F5, and zero-gain F6/F7 skip.
    for skip_fid in (3, 4, 5, 6, 7):
        assert res_acc.records[skip_fid].vcg_price_lb == 0.0
        assert res_acc.records[skip_fid].fast_exact_skip


@pytest.mark.parametrize("backend", ["gurobi", "scipy"])
def test_lp_vcg_soft_reference_never_inflates_stage1(backend: str) -> None:
    """When fractional F \\ {f} yields lp_vcg > vcg, reference='lp_vcg' must keep epsilon=0
    and Stage-1 minimum core revenue equal to true core minimum rather than inflating to lp_vcg.
    """
    from freespace_sim.planner.colgen.drift_pricing import compute_rmp_lp_vcg_prices

    _require_backend(backend)
    rmp = _make_rmp(
        (1, 2, 3, 4),
        [
            (1, 100.0, (0, 1, 2)),  # 0 (baseline winner)
            (2, 40.0, (0, 1)),      # 1
            (3, 40.0, (1, 2)),      # 2
            (4, 40.0, (0, 2)),      # 3
        ],
        [1.0, 1.0, 1.0],
        benefit=100.0,
    )
    sel = [0]
    lp_vcg = compute_rmp_lp_vcg_prices(rmp, sel, backend=backend)
    assert math.isclose(lp_vcg[1], 60.0, abs_tol=1e-6)
    assert lp_vcg[2] == 0.0 and lp_vcg[3] == 0.0 and lp_vcg[4] == 0.0

    dr_zero = compute_day_raghavan_prices(rmp, sel, reference="zero", backend=backend)
    dr_lp_vcg = compute_day_raghavan_prices(rmp, sel, reference="lp_vcg", backend=backend)
    assert dr_lp_vcg.converged
    assert dr_lp_vcg.reference_rule == "lp_vcg"
    assert math.isclose(dr_lp_vcg.epsilon, 0.0, abs_tol=1e-6)
    assert math.isclose(dr_lp_vcg.total_core_revenue, 40.0, abs_tol=1e-5)
    assert math.isclose(dr_lp_vcg.total_core_revenue, dr_zero.total_core_revenue, abs_tol=1e-5)
    assert math.isclose(dr_lp_vcg.records[1].reference_price, 60.0, abs_tol=1e-6)
    assert math.isclose(dr_lp_vcg.records[1].core_price, 40.0, abs_tol=1e-5)


@pytest.mark.parametrize("backend", ["gurobi", "scipy"])
def test_cross_round_cut_persistence_and_relifting(backend: str) -> None:
    """Verify mover_col_indices enables O(|movers|) cut persistence across pool updates and
    that solve_zeta forwards persisted cuts in dr_spatial mode.
    """
    _require_backend(backend)
    m_val = 10_000.0
    rmp_r1 = _make_rmp(
        (1, 2, 3, 4),
        [
            (1, m_val, (0,)),
            (1, m_val - 50.0, ()),
            (2, m_val, (1,)),
            (2, m_val - 50.0, ()),
            (3, m_val, (0, 1)),
            (3, m_val - 30.0, ()),
            (4, m_val - 20.0, (2,)),
        ],
        [1.0, 1.0, 1.0],
        benefit=m_val,
    )
    dr_r1 = compute_day_raghavan_prices(rmp_r1, [0, 2, 5, 6], reference="zero", backend=backend)
    assert dr_r1.converged and dr_r1.cuts
    assert all(cut.mover_col_indices for cut in dr_r1.cuts)

    # Round 2 adds a faster route for unrelated Flight 4 and updates x_hat[4].
    rmp_r2 = _make_rmp(
        (1, 2, 3, 4),
        [
            (1, m_val, (0,)),
            (1, m_val - 50.0, ()),
            (2, m_val, (1,)),
            (2, m_val - 50.0, ()),
            (3, m_val, (0, 1)),
            (3, m_val - 30.0, ()),
            (4, m_val - 20.0, (2,)),
            (4, m_val, (2,)),  # new faster route for bystander F4
        ],
        [1.0, 1.0, 1.0],
        benefit=m_val,
    )
    dr_r2 = compute_day_raghavan_prices(
        rmp_r2,
        [0, 2, 5, 7],
        reference="zero",
        initial_cuts=dr_r1.cuts,
        backend=backend,
    )
    assert dr_r2.converged
    assert dr_r2.rounds_run == 1
    assert math.isclose(dr_r2.total_core_revenue, dr_r1.total_core_revenue, abs_tol=1e-5)

    if backend == "highs" or backend == "scipy":
        cfg = SimConfig(
            planner="colgen",
            flight_levels_m=(100.0,),
            airspace_ceiling_m=125.0,
            region_size_m=(20_000.0, 20_000.0),
            max_ground_delay_s=20.0,
            cost_air_lateral_per_s=0.25,
        )

        def pt(cell: tuple[int, int]):
            x, y = hg.hex_center(*cell, hg.circumradius(cfg))
            return vec(x, y, cfg.ground_level_m)

        requests = [
            FlightRequest(1, pt((-3, 0)), pt((3, 0)), 0.0, 0.0),
            FlightRequest(2, pt((0, -3)), pt((0, 3)), 0.0, 0.0),
        ]
        params = ColGenParams(
            solver="highs",
            max_air_overrun_hops=2,
            time_limit_s=30.0,
            ip_gap=1e-6,
            lp_gap=0.0,
            zeta_pricing_mode="dr_spatial",
            zeta_parallel_init=False,
            zeta_detour_ladder_steps=0,
            zeta_dr_persist_cuts=True,
        )
        res = solve_zeta(requests, cfg, (), params, options=ZetaOptions(backend="compiled"))
        assert res.master.is_claim_feasible(res.columns)
        assert res.stats["lp_wall_s"] == 0.0
        dr_hist = [h for h in res.stats["history"] if h.get("dr_rounds", 0) > 0]
        assert dr_hist[0]["dr_persisted_cuts_in"] == 0
        if len(dr_hist) >= 2:
            assert dr_hist[1]["dr_persisted_cuts_in"] > 0


@pytest.mark.parametrize("backend", ["gurobi", "scipy"])
def test_component_decomposition_persistent_master_and_least_core(backend: str) -> None:
    """Verify multi-component decomposition, SolutionPool, local cut lifting, and persistent
    master match baseline exact core payments and least-core slack epsilon*.
    """
    _require_backend(backend)
    m_val = 10_000.0
    cols: list[tuple[int, float, tuple[int, ...]]] = []
    fids: list[int] = []
    sel: list[int] = []
    n_corridors = 4
    for k in range(n_corridors):
        r0, r1 = 2 * k, 2 * k + 1
        f1, f2, f3 = 3 * k + 1, 3 * k + 2, 3 * k + 3
        fids.extend([f1, f2, f3])
        base = len(cols)
        cols.extend([
            (f1, m_val, (r0,)),
            (f1, m_val - 50.0, ()),
            (f2, m_val, (r1,)),
            (f2, m_val - 50.0, ()),
            (f3, m_val, (r0, r1)),
            (f3, m_val - 30.0, ()),
        ])
        sel.extend([base, base + 2, base + 5])
    # Isolated uncontested flight
    fids.append(99)
    sel.append(len(cols))
    cols.append((99, m_val, (2 * n_corridors,)))
    rmp = _make_rmp(tuple(fids), cols, [1.0] * (2 * n_corridors + 1), benefit=m_val)

    dr_base = compute_day_raghavan_prices(
        rmp,
        sel,
        reference="vcg",
        baseline_ip_optimal=True,
        backend=backend,
        decompose_components=False,
        solution_pool_size=1,
        persistent_master=False,
        vcg_workers=1,
    )
    dr_acc = compute_day_raghavan_prices(
        rmp,
        sel,
        reference="vcg",
        baseline_ip_optimal=True,
        backend=backend,
        decompose_components=True,
        solution_pool_size=15,
        persistent_master=True,
        vcg_workers=4,
        threads=4 if backend == "gurobi" else 1,
    )
    assert dr_base.converged and dr_acc.converged
    assert math.isclose(dr_acc.total_core_revenue, dr_base.total_core_revenue, abs_tol=1e-5)
    for fid in fids:
        assert math.isclose(
            dr_acc.records[fid].core_price, dr_base.records[fid].core_price, abs_tol=1e-4
        )
    assert dr_acc.trace[0].n_components >= n_corridors
    assert dr_acc.rounds_run <= 2
    assert dr_acc.rounds_run < dr_base.rounds_run

    # Suboptimal schedule across 2 independent corridors (+15 each -> exact least-core eps* = 30).
    rmp_sub = _make_rmp(
        (1, 2),
        [
            (1, 100.0, (0,)),  # 0 (+15 vs col 1)
            (1, 85.0, (0,)),   # 1 (suboptimal baseline)
            (2, 100.0, (1,)),  # 2 (+15 vs col 3)
            (2, 85.0, (1,)),   # 3 (suboptimal baseline)
        ],
        [1.0, 1.0],
        benefit=100.0,
    )
    sub_base = compute_day_raghavan_prices(
        rmp_sub,
        [1, 3],
        reference="zero",
        on_better_schedule="keep",
        backend=backend,
        decompose_components=False,
        solution_pool_size=1,
        persistent_master=False,
    )
    sub_acc = compute_day_raghavan_prices(
        rmp_sub,
        [1, 3],
        reference="zero",
        on_better_schedule="keep",
        backend=backend,
        decompose_components=True,
        solution_pool_size=15,
        persistent_master=True,
    )
    assert sub_base.converged and sub_acc.converged
    assert math.isclose(sub_base.epsilon, 30.0, abs_tol=1e-5)
    assert math.isclose(sub_acc.epsilon, 30.0, abs_tol=1e-5)


@pytest.mark.parametrize("solver", ["gurobi", "highs"])
def test_two_phase_lexicographic_mip_feasibility_and_model_restore(solver: str) -> None:
    """Two-phase lexicographic solve_ip maximizes positive-objective coverage, ignores
    negative-objective columns in Phase 1, reports a valid upper bound, and restores the
    persistent model for subsequent LP and standard IP solves.
    """
    from freespace_sim.planner.colgen.master import RestrictedMaster
    from freespace_sim.planner.colgen.network import RowIndex
    from freespace_sim.planner.colgen.translate import Column

    if solver == "gurobi":
        _require_backend("gurobi")

    def _col(fid: int, delay_s: float, dep: int, rows: tuple[object, ...]) -> Column:
        return Column(
            flight_id=fid,
            delay_s=delay_s,
            departure_step=dep,
            level=0,
            origin_lane_idx=0,
            dest_lane_idx=0,
            cell_path=((0, 0), (1, 0)),
            claims=frozenset(rows),
        )

    r0 = ("cell", 0, 0, 0, 0)
    r1 = ("cell", 1, 0, 0, 0)
    r2 = ("cell", 2, 0, 0, 0)
    row_index = RowIndex()
    params = ColGenParams(solver=solver, M=100.0, ip_gap=1e-6, time_limit_s=30.0)
    master = RestrictedMaster((1, 2, 3), row_index, params)
    c1_fast = _col(1, 5.0, 0, (r0,))
    c1_alt = _col(1, 15.0, 1, (r1,))
    c2_only = _col(2, 10.0, 0, (r0,))
    # Flight 3 has only a negative-objective column (delay_s > M); Phase 1 must exclude it.
    c3_neg = _col(3, 150.0, 0, (r2,))
    master.add_columns([c1_fast, c1_alt, c2_only, c3_neg])
    master.materialize_bindable_rows()

    # Suboptimal warm start (serves only Flight 1 on r0) forces Phase 1 rearrangement.
    sel_lex = master.solve_ip({1: c1_fast}, eager=True, lexicographic=True)
    assert master.is_claim_feasible(sel_lex)
    assert set(sel_lex) == {1, 2}
    assert sel_lex[1] == c1_alt and sel_lex[2] == c2_only
    assert master.last_ip_objective is not None and master.last_ip_bound is not None
    assert master.last_ip_bound >= master.last_ip_objective - 1e-6
    assert math.isclose(master.last_ip_objective, 175.0, abs_tol=1e-6)
    assert master.last_ip_optimal is True

    # Already-feasible full-coverage warm start exercises the Phase-1 fast skip.
    sel_skip = master.solve_ip({1: c1_alt, 2: c2_only}, eager=True, lexicographic=True)
    assert set(sel_skip) == {1, 2}
    assert math.isclose(master.last_ip_objective, 175.0, abs_tol=1e-6)
    assert master.last_ip_optimal is True

    # Subsequent LP and standard IP solves must see restored objectives/constraints/bounds.
    lp_obj, _duals, _x = master.solve_lp()
    assert math.isclose(lp_obj, 175.0, abs_tol=1e-5)
    sel_std = master.solve_ip(eager=True, lexicographic=False)
    assert set(sel_std) == {1, 2}
    assert math.isclose(master.objective_of(sel_std), 175.0, abs_tol=1e-6)

    # Partial-coverage case (0 < k_star < n_usable_flights) exercises lex_card_floor cleanup.
    master_partial = RestrictedMaster((1, 2, 3, 4), RowIndex(), params)
    c4_conflict = _col(4, 20.0, 0, (r0,))
    master_partial.add_columns([c1_fast, c1_alt, c2_only, c3_neg, c4_conflict])
    master_partial.materialize_bindable_rows()
    sel_partial = master_partial.solve_ip({1: c1_fast}, eager=True, lexicographic=True)
    assert master_partial.is_claim_feasible(sel_partial)
    assert len(sel_partial) == 2
    assert set(sel_partial) == {1, 2}
    assert math.isclose(master_partial.last_ip_objective, 175.0, abs_tol=1e-6)
    assert master_partial.last_ip_bound >= master_partial.last_ip_objective - 1e-6
    assert master_partial.last_ip_optimal is True
    lp_partial_obj, _p_duals, _px = master_partial.solve_lp()
    assert math.isclose(lp_partial_obj, 175.0, abs_tol=1e-5)
    sel_partial_std = master_partial.solve_ip(eager=True, lexicographic=False)
    assert set(sel_partial_std) == {1, 2}
    assert math.isclose(master_partial.objective_of(sel_partial_std), 175.0, abs_tol=1e-6)


@pytest.mark.parametrize("mode", ["mip", "bc", "bc_final_lex", "lex_mip", "bc_lex_mip"])
def test_solve_zeta_dr_ip_modes_and_pickle_compat(mode: str) -> None:
    """Validate zeta_dr_ip_mode normalization, legacy pickle defaults, and end-to-end
    solve_zeta execution in dr_spatial mode with zero LP solves and full feasibility.
    """
    import pickle

    cfg = SimConfig(
        planner="colgen",
        flight_levels_m=(100.0,),
        airspace_ceiling_m=125.0,
        region_size_m=(20_000.0, 20_000.0),
        max_ground_delay_s=20.0,
        cost_air_lateral_per_s=0.25,
    )

    def pt(cell: tuple[int, int]):
        x, y = hg.hex_center(*cell, hg.circumradius(cfg))
        return vec(x, y, cfg.ground_level_m)

    requests = [
        FlightRequest(1, pt((-3, 0)), pt((3, 0)), 0.0, 0.0),
        FlightRequest(2, pt((0, -3)), pt((0, 3)), 0.0, 0.0),
    ]
    params = ColGenParams(
        solver="highs",
        max_air_overrun_hops=2,
        time_limit_s=30.0,
        ip_gap=1e-6,
        lp_gap=0.0,
        zeta_pricing_mode="dr_spatial",
        zeta_parallel_init=False,
        zeta_detour_ladder_steps=0,
        zeta_dr_ip_mode=mode,
        zeta_dr_ip_time_limit_s=5.0,
        zeta_dr_time_limit_s=5.0,
        zeta_dr_max_iters=10,
        n_pricing_workers=0,
    )
    if mode == "mip":
        with pytest.raises(ValueError, match="zeta_dr_ip_mode"):
            ColGenParams(zeta_dr_ip_mode="invalid")
        with pytest.raises(TypeError, match="zeta_dr_ip_mode"):
            ColGenParams(zeta_dr_ip_mode=123)  # type: ignore[arg-type]
        raw_state = list(params.__getstate__())
        legacy_obj = object.__new__(ColGenParams)
        legacy_obj.__setstate__(raw_state[:-6])
        assert legacy_obj.zeta_dr_ip_mode == "mip"
        assert legacy_obj.zeta_final_mode == "ip"
        assert legacy_obj.zeta_local_search_time_limit_s == 60.0
        assert legacy_obj.zeta_post_dr_reference == "off"
        assert legacy_obj.zeta_post_dr_time_limit_s == 120.0
        assert legacy_obj.zeta_post_dr_on_better_schedule == "upgrade"
        roundtrip = pickle.loads(pickle.dumps(params))
        assert roundtrip.zeta_dr_ip_mode == "mip"
        assert roundtrip.zeta_final_mode == "ip"
        assert roundtrip.zeta_post_dr_reference == "off"

    res = solve_zeta(requests, cfg, (), params, options=ZetaOptions(backend="compiled"))
    assert res.master.is_claim_feasible(res.columns)
    assert res.stats["violated_rows"] == 0
    assert res.stats["collision_pair"] is None
    assert res.stats["lp_wall_s"] == 0.0
    assert res.stats["zeta_dr_ip_mode"] == mode
    dr_hist = [h for h in res.stats["history"] if h.get("dr_ip_mode") == mode]
    assert dr_hist
    assert all(h["dr_ip_fully_feasible"] for h in dr_hist)
    assert all(h["dr_ip_served"] == h["dr_ip_usable_flights"] for h in dr_hist)
    if mode in {"bc", "bc_final_lex"}:
        assert all(h["dr_bc_passes"] >= 1 for h in dr_hist)
    if mode != "mip":
        assert res.stats["bc_heuristic_cost"] is not None


@pytest.mark.parametrize("final_mode", ["boolean_ls", "boolean_lex_ip", "boolean_lex_lazy_ip"])
def test_solve_zeta_boolean_ls_with_post_dr_settlement(final_mode: str) -> None:
    """Validate boolean_ls, boolean_lex_ip, and boolean_lex_lazy_ip final execution plus
    post-solve Day-Raghavan VCG core settlement with IR feasibility and no collisions.
    """
    cfg = SimConfig(
        planner="colgen",
        flight_levels_m=(100.0,),
        airspace_ceiling_m=125.0,
        region_size_m=(20_000.0, 20_000.0),
        max_ground_delay_s=20.0,
        cost_air_lateral_per_s=0.25,
    )

    def pt(cell: tuple[int, int]):
        x, y = hg.hex_center(*cell, hg.circumradius(cfg))
        return vec(x, y, cfg.ground_level_m)

    requests = [
        FlightRequest(1, pt((-3, 0)), pt((3, 0)), 0.0, 0.0),
        FlightRequest(2, pt((0, -3)), pt((0, 3)), 0.0, 0.0),
    ]
    params = ColGenParams(
        solver="highs",
        max_air_overrun_hops=2,
        time_limit_s=30.0,
        ip_gap=1e-6,
        lp_gap=0.0,
        zeta_pricing_mode="dr_spatial",
        zeta_parallel_init=False,
        zeta_detour_ladder_steps=0,
        zeta_dr_ip_mode="boolean_ls",
        zeta_dr_ip_time_limit_s=3.0,
        zeta_dr_time_limit_s=5.0,
        zeta_dr_max_iters=10,
        zeta_final_mode=final_mode,
        zeta_local_search_time_limit_s=5.0,
        zeta_post_dr_reference="vcg",
        zeta_post_dr_time_limit_s=15.0,
        zeta_post_dr_on_better_schedule="upgrade",
        n_pricing_workers=0,
    )
    if final_mode == "boolean_ls":
        with pytest.raises(ValueError, match="zeta_final_mode"):
            ColGenParams(zeta_final_mode="invalid")
    else:
        import pickle

        assert pickle.loads(pickle.dumps(params)).zeta_final_mode == final_mode
    res = solve_zeta(requests, cfg, (), params, options=ZetaOptions(backend="compiled"))
    assert res.master.is_claim_feasible(res.columns)
    assert res.stats["violated_rows"] == 0
    assert res.stats["collision_pair"] is None
    assert res.stats["zeta_final_mode"] == final_mode
    assert res.stats["boolean_status"] is not None
    if final_mode == "boolean_ls":
        assert res.stats["final_ip_wall_s"] == 0.0
    else:
        assert res.stats["final_ip_wall_s"] > 0.0
        assert res.stats["local_search_served"] == 2
        assert res.stats["local_search_cost"] is not None
        assert res.stats["ip_optimal"] is True
        assert res.stats["restricted_ip_cost_lower_bound"] is not None
        assert res.stats["objective_cost"] <= res.stats["local_search_cost"] + 1e-6
    assert res.stats["post_dr_reference"] == "vcg"
    assert res.stats["post_dr_ir_ok"] is True
    assert res.stats["post_dr_core_revenue"] is not None
    assert res.stats["post_dr_reference_revenue"] is not None
    assert res.stats["post_dr_core_revenue"] >= res.stats["post_dr_reference_revenue"] - 1e-6
    assert res.stats["post_dr_converged"] is True
    assert res.stats["post_dr_epsilon"] <= 1e-6


def test_lazy_lexicographic_ip_and_unsynced_extract(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify sync_backend=False extraction matches materialized extraction and Gurobi
    solve_ip_lazy_lexicographic matches eager lexicographic MIP with zero violations while
    honoring COLGEN_FINAL_IP_THREADS.
    """
    from freespace_sim.planner.colgen.drift_pricing import extract_rmp_matrix
    from freespace_sim.planner.colgen.master import RestrictedMaster, gurobi_final_ip_threads
    from freespace_sim.planner.colgen.network import RowIndex
    from freespace_sim.planner.colgen.translate import Column

    monkeypatch.setenv("COLGEN_FINAL_IP_THREADS", "7")
    assert gurobi_final_ip_threads() == 7

    def _col(fid: int, delay_s: float, shift: int, rows: tuple[tuple[object, ...], ...]) -> Column:
        return Column(
            flight_id=fid,
            delay_s=delay_s,
            departure_step=shift,
            level=0,
            origin_lane_idx=0,
            dest_lane_idx=0,
            cell_path=((0, 0), (1, 0)),
            claims=frozenset(rows),
        )

    r0 = ("cell", 0, 0, 0, 0)
    r1 = ("cell", 1, 0, 0, 0)
    r2 = ("cell", 2, 0, 0, 0)
    r3 = ("cell", 3, 0, 0, 0)
    params = ColGenParams(solver="gurobi", M=100.0, ip_gap=1e-6, time_limit_s=30.0)
    try:
        master = RestrictedMaster((1, 2, 3), RowIndex(), params)
    except Exception:
        pytest.skip("Gurobi unavailable")
    # Build conflict pattern forcing improvement over warm start plus a negative-objective col.
    r4 = ("cell", 4, 0, 0, 0)
    c1_0 = _col(1, 5.0, 0, (r0,))
    c1_1 = _col(1, 10.0, 1, (r1, r3))
    c1_slow = _col(1, 20.0, 2, (r4,))
    c2_0 = _col(2, 6.0, 0, (r0, r3))
    c2_1 = _col(2, 12.0, 1, (r2,))
    c3_0 = _col(3, 8.0, 0, (r1,))
    c3_neg = _col(3, 150.0, 1, (r2,))
    master.add_columns([c1_0, c1_1, c1_slow, c2_0, c2_1, c3_0, c3_neg])

    rmp_unsynced = extract_rmp_matrix(master, materialize_bindable=True, sync_backend=False)
    assert len(master.materialized_rows) == 0

    sel_lazy = master.solve_ip_lazy_lexicographic(
        {1: c1_slow, 2: c2_1, 3: c3_0},
        active_col_indices=(),
        threads=2,
    )
    assert len(master.materialized_rows) == 0
    assert master.is_claim_feasible(sel_lazy)
    assert set(sel_lazy) == {1, 2, 3}
    lazy_obj = master.last_ip_objective
    assert lazy_obj is not None and math.isclose(lazy_obj, 275.0, abs_tol=1e-6)
    assert master.last_ip_optimal is True
    assert master.last_ip_bound is not None and master.last_ip_bound >= lazy_obj - 1e-6

    rmp_synced = extract_rmp_matrix(master, materialize_bindable=True, sync_backend=True)
    assert rmp_unsynced.cap_row_keys == rmp_synced.cap_row_keys
    assert np.array_equal(rmp_unsynced.cap_rhs, rmp_synced.cap_rhs)
    assert np.array_equal(rmp_unsynced.a_cap.toarray(), rmp_synced.a_cap.toarray())

    sel_eager = master.solve_ip({1: c1_slow, 2: c2_1, 3: c3_0}, eager=True, lexicographic=True)
    assert set(sel_eager) == {1, 2, 3}
    assert math.isclose(lazy_obj, master.last_ip_objective or 0.0, abs_tol=1e-6)


def test_upgrade_blind_spot_persisted_cut_and_local_swap_cluster(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify both on_better_schedule='upgrade' blind spots in compute_day_raghavan_prices:
    (1) persisted initial_cuts lifting to empty-LHS rhs > tol immediately upgrade x_hat to
        eps=0 instead of pinning eps=rhs;
    (2) a monolithic separation coalition whose union lowers raw welfare still upgrades
        x_hat when one of its partitioned local swap clusters strictly improves welfare.
    """
    from freespace_sim.planner.colgen import day_raghavan as dr_mod
    from freespace_sim.planner.colgen.day_raghavan import CoreConstraintCut, _SeparationOutcome

    # Blind Spot 1: persisted cut lifts to empty LHS with rhs=+15.0 on suboptimal baseline [1].
    rmp1 = _make_rmp(
        (1, 2),
        [
            (1, 100.0, (0,)),  # 0 (better for f1)
            (1, 85.0, (0,)),   # 1 (suboptimal baseline for f1)
            (2, 90.0, (1,)),   # 2 (unconflicting bystander)
        ],
        [1.0, 1.0],
        benefit=100.0,
    )
    persisted = (
        CoreConstraintCut(
            round_idx=1,
            coalition_flight_ids=(1, 2),
            excluded_served_flight_ids=(),
            coalition_welfare=190.0,
            retained_baseline_welfare=175.0,
            rhs=15.0,
            coalition_col_indices=(0, 2),
            mover_col_indices=(0,),
        ),
    )
    keep_res = compute_day_raghavan_prices(
        rmp1,
        [1, 2],
        reference="zero",
        on_better_schedule="keep",
        initial_cuts=persisted,
        max_iters=0,
        backend="scipy",
    )
    assert math.isclose(keep_res.epsilon, 15.0, abs_tol=1e-6)
    assert keep_res.schedule_upgrades == 0

    upg_res = compute_day_raghavan_prices(
        rmp1,
        [1, 2],
        reference="zero",
        on_better_schedule="upgrade",
        initial_cuts=persisted,
        max_iters=5,
        backend="scipy",
    )
    assert upg_res.schedule_upgrades >= 1
    assert math.isclose(upg_res.epsilon, 0.0, abs_tol=1e-6)
    assert math.isclose(upg_res.baseline_welfare, 190.0, abs_tol=1e-6)
    assert list(upg_res.selected_col_indices) == [0, 2]

    # Blind Spot 2: Component A (f1) improves +15; Component B (f2) detours -40 -> monolithic -25.
    rmp2 = _make_rmp(
        (1, 2),
        [
            (1, 100.0, (0,)),  # 0 (Cluster A improvement: +15)
            (1, 85.0, (0,)),   # 1 (baseline f1)
            (2, 100.0, (1,)),  # 2 (baseline f2)
            (2, 60.0, (2,)),   # 3 (Cluster B detour: -40)
        ],
        [1.0, 1.0, 1.0],
        benefit=100.0,
    )
    orig_solve_sep = dr_mod._solve_separation
    injected = {"done": False}

    def _fake_sep(*args, **kwargs):
        if not injected["done"]:
            injected["done"] = True
            return _SeparationOutcome(
                active_cols=np.array([0, 3], dtype=np.int64),
                bindable_rows=np.array([0, 1, 2], dtype=np.int64),
                chosen_global_cols=np.array([0, 3], dtype=np.int64),
                obj_val=200.0,
                obj_bound=200.0,
                timed_out=False,
                sep_s=0.0,
                pool_chosen_cols=(np.array([0, 3], dtype=np.int64),),
                n_components=2,
            )
        return orig_solve_sep(*args, **kwargs)

    monkeypatch.setattr(dr_mod, "_solve_separation", _fake_sep)
    upg2 = compute_day_raghavan_prices(
        rmp2,
        [1, 2],
        reference="zero",
        on_better_schedule="upgrade",
        decompose_components=True,
        max_iters=5,
        backend="scipy",
    )
    assert upg2.schedule_upgrades >= 1
    assert math.isclose(upg2.epsilon, 0.0, abs_tol=1e-6)
    assert math.isclose(upg2.baseline_welfare, 200.0, abs_tol=1e-6)
    assert list(upg2.selected_col_indices) == [0, 2]


def test_fast_integer_rmp_extract_and_boolean_local_no_materialize() -> None:
    """Vectorized include_row_keys=False extraction matches sorted RowKey extraction
    (including fixed_loads, empty-claim columns, and materialized non-bindable rows)
    without mutating master._backend, and solve_boolean_local never materializes rows.
    """
    from freespace_sim.planner.colgen.boolean_local import solve_boolean_local
    from freespace_sim.planner.colgen.drift_pricing import extract_rmp_matrix
    from freespace_sim.planner.colgen.master import RestrictedMaster
    from freespace_sim.planner.colgen.network import RowIndex, RowKey
    from freespace_sim.planner.colgen.translate import Column

    def _col(fid: int, delay_s: float, shift: int, rows: tuple[RowKey, ...]) -> Column:
        return Column(
            flight_id=fid,
            delay_s=delay_s,
            departure_step=shift,
            level=0,
            origin_lane_idx=0,
            dest_lane_idx=0,
            cell_path=((0, 0), (1, 0)),
            claims=frozenset(rows),
        )

    r_sat = RowKey.cell(0, 0, 0, 0)
    r_bind = RowKey.cell(1, 0, 0, 0)
    r_zero_col = RowKey.cell(2, 0, 0, 0)
    r_single_mat = RowKey.cell(3, 0, 0, 0)
    r_term = RowKey.term("hub", 0)
    row_index = RowIndex()
    row_index.register_terminal("hub", 2)
    params = ColGenParams(solver="highs", M=100.0, ip_gap=1e-6, time_limit_s=30.0)
    master = RestrictedMaster(
        (1, 2, 3),
        row_index,
        params,
        fixed_loads={r_sat: 1, r_zero_col: 1},
    )
    c1_bad = _col(1, 1.0, 0, (r_sat,))
    c1_ok = _col(1, 5.0, 1, (r_bind, r_term))
    c2_ok = _col(2, 10.0, 0, (r_bind, r_term))
    c2_empty = _col(2, 40.0, 1, ())
    c3_ok = _col(3, 8.0, 0, (r_single_mat, r_term))
    c3_neg = _col(3, 150.0, 1, (r_bind,))
    master.add_columns([c1_bad, c1_ok, c2_ok, c2_empty, c3_ok, c3_neg])
    master.materialize_rows([r_single_mat])
    mat_before = set(master.materialized_rows)

    bl_res = solve_boolean_local(
        master, {1: c1_ok, 3: c3_ok}, None, lp_cost=None, budget_s=1.0, run_local_search=False
    )
    assert set(master.materialized_rows) == mat_before
    assert 1 in bl_res.selection and bl_res.selection[1] == c1_ok
    assert 3 in bl_res.selection and bl_res.selection[3] == c3_ok

    rmp_fast = extract_rmp_matrix(
        master, materialize_bindable=True, sync_backend=False, include_row_keys=False
    )
    assert rmp_fast.cap_row_keys is None and rmp_fast.a_cap_csc is not None
    assert set(master.materialized_rows) == mat_before

    rmp_full = extract_rmp_matrix(
        master, materialize_bindable=True, sync_backend=False, include_row_keys=True
    )
    assert rmp_fast.a_cap.shape == rmp_full.a_cap.shape
    sig_fast = sorted(
        (float(rmp_fast.cap_rhs[i]), tuple(rmp_fast.a_cap.getrow(i).indices.tolist()))
        for i in range(rmp_fast.a_cap.shape[0])
    )
    sig_full = sorted(
        (float(rmp_full.cap_rhs[i]), tuple(rmp_full.a_cap.getrow(i).indices.tolist()))
        for i in range(rmp_full.a_cap.shape[0])
    )
    assert sig_fast == sig_full
    dr_fast = compute_day_raghavan_prices(rmp_fast, [1, 3, 4], reference="zero", backend="scipy")
    dr_full = compute_day_raghavan_prices(rmp_full, [1, 3, 4], reference="zero", backend="scipy")
    assert math.isclose(dr_fast.total_core_revenue, dr_full.total_core_revenue, abs_tol=1e-6)
    assert math.isclose(dr_fast.epsilon, dr_full.epsilon, abs_tol=1e-6)


def test_dr_spatial_fast_csr_parity_and_view_cache_soundness(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fast integer CSR contested-row scanning matches Python RowKey fallback (including
    cap-2 terminal holder exclusion), and _dr_view_cache skips repeated/dominated
    0-improvement views while re-searching when obstacles relax or pi_f decreases.
    """
    from types import SimpleNamespace
    from freespace_sim.planner.colgen import spatial_diversity as sd_mod
    from freespace_sim.planner.colgen.day_raghavan import CoreConstraintCut
    from freespace_sim.planner.colgen.drift_pricing import extract_rmp_matrix
    from freespace_sim.planner.colgen.master import RestrictedMaster
    from freespace_sim.planner.colgen.network import RowIndex, RowKey
    from freespace_sim.planner.colgen.translate import Column
    from freespace_sim.planner.colgen.zeta import ZetaPricingResult

    cfg = SimConfig(
        planner="colgen",
        flight_levels_m=(100.0,),
        airspace_ceiling_m=125.0,
        region_size_m=(20_000.0, 20_000.0),
        max_ground_delay_s=20.0,
    )

    def pt(cell: tuple[int, int]):
        x, y = hg.hex_center(*cell, hg.circumradius(cfg))
        return vec(x, y, cfg.ground_level_m)

    from freespace_sim.planner.colgen.network import StaticTerminalCatalog, build_flight_graph
    from freespace_sim.planner.colgen.zeta import ZetaGraph

    r_cell = RowKey.cell(0, 0, 0, 0)
    r_term = RowKey.term("hub", 0)
    row_index = RowIndex()
    row_index.register_terminal("hub", 2)
    params = ColGenParams(solver="highs", M=100.0, time_limit_s=30.0)
    catalog = StaticTerminalCatalog((), cfg)
    opts = ZetaOptions(backend="compiled")
    graphs = {
        1: ZetaGraph(
            build_flight_graph(FlightRequest(1, pt((-2, 0)), pt((2, 0)), 0.0, 0.0), cfg, catalog, params),
            cfg, row_index, opts,
        ),
        2: ZetaGraph(
            build_flight_graph(FlightRequest(2, pt((0, -2)), pt((0, 2)), 0.0, 0.0), cfg, catalog, params),
            cfg, row_index, opts,
        ),
    }

    def _col(fid: int, delay_s: float, shift: int, rows: tuple[RowKey, ...]) -> Column:
        return Column(
            flight_id=fid,
            delay_s=delay_s,
            departure_step=shift,
            level=0,
            origin_lane_idx=0,
            dest_lane_idx=0,
            cell_path=((0, 0), (1, 0)),
            claims=frozenset(rows),
        )

    master = RestrictedMaster((1, 2), row_index, params)
    c1_b = _col(1, 5.0, 0, (r_cell, r_term))
    c2_b = _col(2, 5.0, 0, (r_term,))
    c2_rival = _col(2, 2.0, 1, (r_cell, r_term))
    master.add_columns([c1_b, c2_b, c2_rival])
    rmp = extract_rmp_matrix(master, materialize_bindable=True, sync_backend=False, include_row_keys=False)
    dr_res = SimpleNamespace(
        selected_col_indices=(0, 1),
        records={
            1: SimpleNamespace(assigned=True, recognized_surplus=80.0, core_price=15.0, route_cost=5.0, route_value=95.0),
            2: SimpleNamespace(assigned=True, recognized_surplus=95.0, core_price=0.0, route_cost=5.0, route_value=95.0),
        },
        cuts=(
            CoreConstraintCut(
                round_idx=1,
                coalition_flight_ids=(2,),
                excluded_served_flight_ids=(1,),
                coalition_welfare=98.0,
                retained_baseline_welfare=95.0,
                rhs=3.0,
                coalition_col_indices=(2,),
                mover_col_indices=(2,),
            ),
        ),
    )
    fast_plan = sd_mod.build_dr_spatial_filter_specs(
        master, rmp, dr_res, graphs, row_index, {}, {1: [c1_b], 2: [c2_b, c2_rival]}, params
    )
    shim = SimpleNamespace(
        _columns=master._columns,
        _columns_by_row=master._columns_by_row,
        _column_indices=master._column_indices,
    )
    slow_plan = sd_mod.build_dr_spatial_filter_specs(
        shim, rmp, dr_res, graphs, row_index, {}, {1: [c1_b], 2: [c2_b, c2_rival]}, params
    )
    assert fast_plan == slow_plan
    assert r_cell in fast_plan.specs[1][0].extra_forbidden
    assert r_term in fast_plan.specs[1][0].extra_forbidden  # via Source A cut claim
    # Without Source A cuts, Source B must skip r_term because rival flight 2 already holds it.
    dr_no_cuts = SimpleNamespace(
        selected_col_indices=dr_res.selected_col_indices,
        records=dr_res.records,
        cuts=(),
    )
    fast_b = sd_mod.build_dr_spatial_filter_specs(
        master, rmp, dr_no_cuts, graphs, row_index, {}, {1: [c1_b], 2: [c2_b, c2_rival]}, params
    )
    slow_b = sd_mod.build_dr_spatial_filter_specs(
        shim, rmp, dr_no_cuts, graphs, row_index, {}, {1: [c1_b], 2: [c2_b, c2_rival]}, params
    )
    assert fast_b == slow_b
    assert r_cell in fast_b.specs[1][0].extra_forbidden
    assert r_term not in fast_b.specs[1][0].extra_forbidden

    # View cache soundness: skip identical/superset/higher-pi 0-improvement views, re-search relaxed/lower-pi.
    calls: list[tuple[frozenset[RowKey], float]] = []

    def _fake_price(graph, duals, pi_val, step_params, **kw):
        calls.append((kw["forbidden_rows"], float(pi_val)))
        return ZetaPricingResult(None, 0.0, 0.0, True, "no_improvement", 12, 20, 0.0)

    monkeypatch.setattr(sd_mod, "price_zeta", _fake_price)
    g1 = graphs[1]
    r_a = RowKey.cell(0, 0, 0, 0)
    r_b = RowKey.cell(0, 1, 0, 0)
    sd_mod.price_obstacle_views(g1, (sd_mod.ObstacleView(extra_forbidden=frozenset({r_a}), pi_f=50.0),), params)
    sd_mod.price_obstacle_views(g1, (sd_mod.ObstacleView(extra_forbidden=frozenset({r_a}), pi_f=50.0),), params)
    sd_mod.price_obstacle_views(g1, (sd_mod.ObstacleView(extra_forbidden=frozenset({r_a, r_b}), pi_f=55.0),), params)
    assert len(calls) == 1
    sd_mod.price_obstacle_views(g1, (sd_mod.ObstacleView(extra_forbidden=frozenset(), pi_f=55.0),), params)
    assert len(calls) == 2
    sd_mod.price_obstacle_views(g1, (sd_mod.ObstacleView(extra_forbidden=frozenset({r_a}), pi_f=40.0),), params)
    assert len(calls) == 3


def test_zeta_pool_obstacle_sweep_updates_cost_and_rebalances() -> None:
    """ZetaPricingPool.run_obstacle_sweep updates _cost, rebalances active flights weighted
    by view count without dropping idle flights, and matches serial price_obstacle_views.
    """
    pytest.importorskip("numba")
    from dataclasses import replace
    from freespace_sim.planner.colgen.network import RowIndex, RowKey, StaticTerminalCatalog, build_flight_graph
    from freespace_sim.planner.colgen.spatial_diversity import ObstacleView, price_obstacle_views
    from freespace_sim.planner.colgen.zeta import ZetaGraph
    from freespace_sim.planner.colgen.zeta_pool import ZetaPricingPool

    cfg = SimConfig(
        planner="colgen",
        flight_levels_m=(100.0,),
        airspace_ceiling_m=125.0,
        region_size_m=(20_000.0, 20_000.0),
        max_ground_delay_s=8.0,
        max_detour_factor=2.0,
    )
    params = ColGenParams(
        solver="highs",
        n_pricing_workers=2,
        max_air_overrun_hops=1,
        zeta_work_stealing=True,
        time_limit_s=60.0,
    )
    catalog = StaticTerminalCatalog((), cfg)
    row_index = RowIndex()
    opts = ZetaOptions(backend="compiled", lazy_successors=True, max_labels=50_000)

    def _req(fid: int, o: tuple[int, int], d: tuple[int, int]) -> FlightRequest:
        ox, oy = hg.hex_center(*o, hg.circumradius(cfg))
        dx, dy = hg.hex_center(*d, hg.circumradius(cfg))
        return FlightRequest(fid, vec(ox, oy, cfg.ground_level_m), vec(dx, dy, cfg.ground_level_m), 0.0, 0.0)

    graphs = {
        fid: ZetaGraph(
            replace(build_flight_graph(_req(fid, o, d), cfg, catalog, params),
                    corridor_cells=frozenset(cells), max_air_hops=3),
            cfg, row_index, opts,
        )
        for fid, o, d, cells in (
            (1, (0, 0), (2, 0), {(0, 0), (1, 0), (1, -1), (2, 0)}),
            (2, (0, 0), (0, 2), {(0, 0), (0, 1), (-1, 1), (0, 2)}),
            (3, (0, 0), (2, 0), {(0, 0), (1, 0), (1, -1), (2, 0)}),
        )
    }
    block = RowKey.cell(1, 0, 0, 2)
    specs = {
        1: (ObstacleView(extra_forbidden=frozenset({block}), pi_f=params.M - 1.0),),
        2: (
            ObstacleView(extra_forbidden=frozenset({block}), pi_f=params.M - 1.0),
            ObstacleView(pi_f=params.M),
        ),
    }
    known = {fid: tuple(g.seed_columns(params)) for fid, g in graphs.items()}
    serial = {
        fid: price_obstacle_views(graphs[fid], specs[fid], params, known_columns=known[fid])
        for fid in sorted(specs)
    }
    with ZetaPricingPool(graphs, params) as pool:
        pool.run_seed_sweep({})
        sweep = pool.run_obstacle_sweep(specs, frozenset(), frozenset(), known)
        assert sweep.complete and sweep.failure is None
        assert not pool._cost
        assert set(pool._obs_cost) == {1, 2}
        assert all(v >= 0.0 for v in pool._obs_cost.values())
        assert 3 not in pool._drops[0] and 3 not in pool._drops[1]
        for fid, res in sweep.results:
            assert res.complete == serial[fid].complete
            assert res.reason == serial[fid].reason
            assert len(res.primary_columns) == len(serial[fid].primary_columns)
        # Re-run with skewed obstacle cost on flight 1 and idle flight 3 -> 3 must stay un-dropped.
        pool._obs_cost = {1: 10.0, 2: 0.1}
        sweep2 = pool.run_obstacle_sweep(specs, frozenset(), frozenset(), known)
        assert sweep2.complete and sweep2.failure is None
        assert 3 not in pool._drops[0] and 3 not in pool._drops[1]
