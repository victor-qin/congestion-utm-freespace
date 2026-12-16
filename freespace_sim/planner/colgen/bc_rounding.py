"""Balakrishnan & Chandran alpha-quantile LP rounding and swap polish for colgen."""

from __future__ import annotations

import bisect
import math
import operator
import time
from collections import Counter
from typing import TYPE_CHECKING, Sequence

import numpy as np
from numba import njit
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from .master import _EMPTY_I32, _column_sort_key, _gurobi_model, _gurobi_module
from .translate import Column

if TYPE_CHECKING:
    from .master import RestrictedMaster


@njit(cache=True, nogil=True)
def _bc_column_metrics_csr(
    n_rows: int,
    csr_offsets: np.ndarray,
    csr_indices: np.ndarray,
    rem_cap: np.ndarray,
    col_obj: np.ndarray,
    x_vals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute column feasibility flags and quadratic congestion penalties over CSR rows.

    Parameters
    ------------
    - n_rows (int): number of tracked CSR capacity rows.
    - csr_offsets (np.ndarray): int32 CSR claim offsets per column.
    - csr_indices (np.ndarray): int32 CSR dense row IDs.
    - rem_cap (np.ndarray): int32 remaining row capacities after ``fixed_loads``.
    - col_obj (np.ndarray): float64 maximize objective ``M - delay_s`` per column.
    - x_vals (np.ndarray): float64 LP primal solution weights per column.

    Return
    --------
    - output (tuple[np.ndarray, np.ndarray]): ``(usable_u8, kappa_f64)`` aligned with columns.
    """
    n_cols = col_obj.shape[0]
    usable = np.zeros(n_cols, dtype=np.uint8)
    kappa = np.empty(n_cols, dtype=np.float64)
    frac_load = np.zeros(n_rows, dtype=np.float64)
    for c in range(n_cols):
        lo = int(csr_offsets[c])
        hi = int(csr_offsets[c + 1])
        ok = col_obj[c] > 0.0
        v = x_vals[c]
        has_v = v > 0.0
        for k in range(lo, hi):
            r = int(csr_indices[k])
            if rem_cap[r] < 1:
                ok = False
            if has_v:
                frac_load[r] += v
        if ok:
            usable[c] = 1
    rho = np.empty(n_rows, dtype=np.float64)
    for r in range(n_rows):
        cap = int(rem_cap[r])
        rho[r] = frac_load[r] / cap if cap > 0 else math.inf
    for c in range(n_cols):
        if usable[c] == 0:
            kappa[c] = math.inf
            continue
        lo = int(csr_offsets[c])
        hi = int(csr_offsets[c + 1])
        pen = 0.0
        for k in range(lo, hi):
            rv = rho[int(csr_indices[k])]
            if rv > 0.5:
                d = rv - 0.5
                pen += d * d
        kappa[c] = pen
    return usable, kappa


@njit(cache=True, nogil=True)
def _build_row_to_cols_csr(
    n_rows: int,
    csr_offsets: np.ndarray,
    csr_indices: np.ndarray,
    usable: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert column->row CSR into a row->usable-columns CSR lookup table.

    Parameters
    ------------
    - n_rows (int): number of tracked CSR capacity rows.
    - csr_offsets (np.ndarray): int32 CSR claim offsets per column.
    - csr_indices (np.ndarray): int32 CSR dense row IDs.
    - usable (np.ndarray): uint8 indicator array of usable columns.

    Return
    --------
    - output (tuple[np.ndarray, np.ndarray]): ``(row_offsets, row_cols)`` int32 CSR arrays.
    """
    n_cols = usable.shape[0]
    counts = np.zeros(n_rows, dtype=np.int32)
    for c in range(n_cols):
        if usable[c] == 0:
            continue
        lo = int(csr_offsets[c])
        hi = int(csr_offsets[c + 1])
        for k in range(lo, hi):
            counts[int(csr_indices[k])] += 1
    row_offsets = np.zeros(n_rows + 1, dtype=np.int32)
    for r in range(n_rows):
        row_offsets[r + 1] = row_offsets[r] + counts[r]
    row_cols = np.empty(int(row_offsets[n_rows]), dtype=np.int32)
    cursor = row_offsets[:-1].copy()
    for c in range(n_cols):
        if usable[c] == 0:
            continue
        lo = int(csr_offsets[c])
        hi = int(csr_offsets[c + 1])
        for k in range(lo, hi):
            r = int(csr_indices[k])
            pos = int(cursor[r])
            row_cols[pos] = c
            cursor[r] = pos + 1
    return row_offsets, row_cols


@njit(cache=True, nogil=True)
def _csr_col_fits(
    c: int,
    csr_offsets: np.ndarray,
    csr_indices: np.ndarray,
    loads: np.ndarray,
    rem_cap: np.ndarray,
) -> bool:
    """Return True iff adding column ``c`` keeps all claimed CSR rows within ``rem_cap``."""
    lo = int(csr_offsets[c])
    hi = int(csr_offsets[c + 1])
    for k in range(lo, hi):
        r = int(csr_indices[k])
        if loads[r] + 1 > rem_cap[r]:
            return False
    return True


@njit(cache=True, nogil=True)
def _csr_place(
    f_idx: int,
    c: int,
    sel: np.ndarray,
    loads: np.ndarray,
    csr_offsets: np.ndarray,
    csr_indices: np.ndarray,
) -> None:
    """Assign ``sel[f_idx] = c`` and increment claimed row loads."""
    sel[f_idx] = c
    lo = int(csr_offsets[c])
    hi = int(csr_offsets[c + 1])
    for k in range(lo, hi):
        loads[int(csr_indices[k])] += 1


@njit(cache=True, nogil=True)
def _csr_remove(
    f_idx: int,
    sel: np.ndarray,
    loads: np.ndarray,
    csr_offsets: np.ndarray,
    csr_indices: np.ndarray,
) -> int:
    """Unassign ``f_idx`` if currently assigned, returning its previous column index or ``-1``."""
    old_c = int(sel[f_idx])
    if old_c >= 0:
        lo = int(csr_offsets[old_c])
        hi = int(csr_offsets[old_c + 1])
        for k in range(lo, hi):
            loads[int(csr_indices[k])] -= 1
        sel[f_idx] = -1
    return old_c


@njit(cache=True, nogil=True)
def _sort_fallbacks_inplace(
    n: int,
    dt_buf: np.ndarray,
    cost_buf: np.ndarray,
    negx_buf: np.ndarray,
    col_buf: np.ndarray,
) -> None:
    """Sort fallback candidates in place lexicographically by ``(dt, cost, negx, col)``."""
    for i in range(1, n):
        k_dt = dt_buf[i]
        k_cost = cost_buf[i]
        k_negx = negx_buf[i]
        k_col = col_buf[i]
        j = i - 1
        while j >= 0:
            gt = False
            if dt_buf[j] != k_dt:
                gt = dt_buf[j] > k_dt
            elif cost_buf[j] != k_cost:
                gt = cost_buf[j] > k_cost
            elif negx_buf[j] != k_negx:
                gt = negx_buf[j] > k_negx
            elif col_buf[j] != k_col:
                gt = col_buf[j] > k_col
            if not gt:
                break
            dt_buf[j + 1] = dt_buf[j]
            cost_buf[j + 1] = cost_buf[j]
            negx_buf[j + 1] = negx_buf[j]
            col_buf[j + 1] = col_buf[j]
            j -= 1
        dt_buf[j + 1] = k_dt
        cost_buf[j + 1] = k_cost
        negx_buf[j + 1] = k_negx
        col_buf[j + 1] = k_col


@njit(cache=True, nogil=True)
def _bc_run_trial_csr(
    flight_order: np.ndarray,
    target_cols: np.ndarray,
    target_times: np.ndarray,
    col_time: np.ndarray,
    col_cost: np.ndarray,
    x_vals: np.ndarray,
    pool_offsets: np.ndarray,
    pool_cols: np.ndarray,
    supp_offsets: np.ndarray,
    supp_cols: np.ndarray,
    csr_offsets: np.ndarray,
    csr_indices: np.ndarray,
    rem_cap: np.ndarray,
    col_obj: np.ndarray,
    max_supp: int,
) -> tuple[float, np.ndarray]:
    """Execute one quantile-guided greedy assignment trial over CSR arrays.

    Parameters
    ------------
    - flight_order (np.ndarray): int32 active flight order for this trial.
    - target_cols (np.ndarray): int32 alpha-quantile target column per flight.
    - target_times (np.ndarray): int32 alpha-quantile target step per flight.
    - col_time (np.ndarray): int32 arrival or departure step per column.
    - col_cost (np.ndarray): float64 physical cost per column.
    - x_vals (np.ndarray): float64 LP weight per column.
    - pool_offsets (np.ndarray): int32 CSR offsets into ``pool_cols`` per flight.
    - pool_cols (np.ndarray): int32 sorted pool columns per flight.
    - supp_offsets (np.ndarray): int32 CSR offsets into ``supp_cols`` per flight.
    - supp_cols (np.ndarray): int32 LP-support columns per flight.
    - csr_offsets (np.ndarray): int32 CSR claim offsets per column.
    - csr_indices (np.ndarray): int32 CSR dense row IDs.
    - rem_cap (np.ndarray): int32 remaining row capacities after ``fixed_loads``.
    - col_obj (np.ndarray): float64 column maximize objectives.
    - max_supp (int): maximum support size across active flights for scratch sizing.

    Return
    --------
    - output (tuple[float, np.ndarray]): ``(total_objective, sel_int32)``.
    """
    n_flights = pool_offsets.shape[0] - 1
    n_rows = rem_cap.shape[0]
    loads = np.zeros(n_rows, dtype=np.int32)
    sel = np.full(n_flights, -1, dtype=np.int32)
    obj = 0.0
    buf_cap = max(1, max_supp)
    l_dt = np.empty(buf_cap, dtype=np.int32)
    l_cost = np.empty(buf_cap, dtype=np.float64)
    l_negx = np.empty(buf_cap, dtype=np.float64)
    l_col = np.empty(buf_cap, dtype=np.int32)
    e_dt = np.empty(buf_cap, dtype=np.int32)
    e_cost = np.empty(buf_cap, dtype=np.float64)
    e_negx = np.empty(buf_cap, dtype=np.float64)
    e_col = np.empty(buf_cap, dtype=np.int32)

    for ord_idx in range(flight_order.shape[0]):
        f_idx = int(flight_order[ord_idx])
        p_lo = int(pool_offsets[f_idx])
        p_hi = int(pool_offsets[f_idx + 1])
        if p_lo >= p_hi:
            continue
        target_col = int(target_cols[f_idx])
        target_t = int(target_times[f_idx])
        chosen = -1
        if _csr_col_fits(target_col, csr_offsets, csr_indices, loads, rem_cap):
            chosen = target_col
        else:
            s_lo = int(supp_offsets[f_idx])
            s_hi = int(supp_offsets[f_idx + 1])
            if s_hi - s_lo > 1:
                nl = 0
                ne = 0
                for si in range(s_lo, s_hi):
                    c = int(supp_cols[si])
                    if c == target_col:
                        continue
                    t_c = int(col_time[c])
                    if t_c >= target_t:
                        l_dt[nl] = t_c - target_t
                        l_cost[nl] = col_cost[c]
                        l_negx[nl] = -x_vals[c]
                        l_col[nl] = c
                        nl += 1
                    else:
                        e_dt[ne] = target_t - t_c
                        e_cost[ne] = col_cost[c]
                        e_negx[ne] = -x_vals[c]
                        e_col[ne] = c
                        ne += 1
                if nl > 1:
                    _sort_fallbacks_inplace(nl, l_dt, l_cost, l_negx, l_col)
                if ne > 1:
                    _sort_fallbacks_inplace(ne, e_dt, e_cost, e_negx, e_col)
                for k in range(nl):
                    c = int(l_col[k])
                    if _csr_col_fits(c, csr_offsets, csr_indices, loads, rem_cap):
                        chosen = c
                        break
                if chosen < 0:
                    for k in range(ne):
                        c = int(e_col[k])
                        if _csr_col_fits(c, csr_offsets, csr_indices, loads, rem_cap):
                            chosen = c
                            break
            if chosen < 0:
                for pi in range(p_lo, p_hi):
                    c = int(pool_cols[pi])
                    if _csr_col_fits(c, csr_offsets, csr_indices, loads, rem_cap):
                        chosen = c
                        break
        if chosen >= 0:
            sel[f_idx] = chosen
            obj += col_obj[chosen]
            c_lo = int(csr_offsets[chosen])
            c_hi = int(csr_offsets[chosen + 1])
            for k in range(c_lo, c_hi):
                loads[int(csr_indices[k])] += 1
    return obj, sel


@njit(cache=True, nogil=True)
def _sort_excess_flights_desc(
    n: int,
    ex_vals: np.ndarray,
    fid_vals: np.ndarray,
    fidx_vals: np.ndarray,
) -> None:
    """Shellsort ``(ex_vals, fid_vals, fidx_vals)`` descending in place."""
    gap = 1
    while gap < n // 3:
        gap = gap * 3 + 1
    while gap >= 1:
        for i in range(gap, n):
            ke = ex_vals[i]
            kf = fid_vals[i]
            ki = fidx_vals[i]
            j = i
            while j >= gap:
                lt = False
                if ex_vals[j - gap] != ke:
                    lt = ex_vals[j - gap] < ke
                elif fid_vals[j - gap] != kf:
                    lt = fid_vals[j - gap] < kf
                else:
                    lt = fidx_vals[j - gap] < ki
                if not lt:
                    break
                ex_vals[j] = ex_vals[j - gap]
                fid_vals[j] = fid_vals[j - gap]
                fidx_vals[j] = fidx_vals[j - gap]
                j -= gap
            ex_vals[j] = ke
            fid_vals[j] = kf
            fidx_vals[j] = ki
        gap //= 3


@njit(cache=True, nogil=True)
def _gather_excess_order(
    active_flights: np.ndarray,
    sel: np.ndarray,
    col_cost: np.ndarray,
    min_cost: np.ndarray,
    flight_ids_arr: np.ndarray,
    benefit: float,
    out_flights: np.ndarray,
    tmp_ex: np.ndarray,
    tmp_fid: np.ndarray,
) -> int:
    """Collect flights above ``min_cost`` and sort descending by regret above minimum."""
    n = 0
    for i in range(active_flights.shape[0]):
        f_idx = int(active_flights[i])
        cur = int(sel[f_idx])
        if cur < 0:
            ex = benefit
        else:
            ex = col_cost[cur] - min_cost[f_idx]
            if ex <= 1e-9:
                continue
        tmp_ex[n] = ex
        tmp_fid[n] = flight_ids_arr[f_idx]
        out_flights[n] = f_idx
        n += 1
    if n > 1:
        _sort_excess_flights_desc(n, tmp_ex, tmp_fid, out_flights)
    return n


@njit(cache=True, nogil=True)
def _csr_polish_1f(
    max_passes: int,
    active_flights: np.ndarray,
    flight_ids_arr: np.ndarray,
    min_cost: np.ndarray,
    benefit: float,
    col_cost: np.ndarray,
    pool_offsets: np.ndarray,
    pool_cols: np.ndarray,
    csr_offsets: np.ndarray,
    csr_indices: np.ndarray,
    loads: np.ndarray,
    rem_cap: np.ndarray,
    sel: np.ndarray,
    ord_flights: np.ndarray,
    tmp_ex: np.ndarray,
    tmp_fid: np.ndarray,
) -> int:
    """Greedily move flights onto cheaper feasible pooled columns in place.

    Parameters
    ------------
    - max_passes (int): maximum full-cohort sweep passes before stopping.
    - active_flights (np.ndarray): int32 flights with at least one usable column.
    - flight_ids_arr (np.ndarray): int64 external flight identifiers by dense index.
    - min_cost (np.ndarray): float64 cheapest usable column cost per flight.
    - benefit (float): per-flight service benefit ``M``.
    - col_cost (np.ndarray): float64 physical delay cost per column.
    - pool_offsets (np.ndarray): int32 CSR offsets into ``pool_cols`` per flight.
    - pool_cols (np.ndarray): int32 cost-sorted usable column indices per flight.
    - csr_offsets (np.ndarray): int32 CSR claim offsets per column.
    - csr_indices (np.ndarray): int32 CSR dense row IDs.
    - loads (np.ndarray): int32 mutable row claim counts updated in place.
    - rem_cap (np.ndarray): int32 remaining row capacities after ``fixed_loads``.
    - sel (np.ndarray): int32 mutable per-flight selected column indices.
    - ord_flights (np.ndarray): int32 scratch buffer for regret-ordered flights.
    - tmp_ex (np.ndarray): float64 scratch buffer for excess cost values.
    - tmp_fid (np.ndarray): int64 scratch buffer for tie-break flight IDs.

    Return
    --------
    - output (int): number of improving single-flight column moves applied.
    """
    swaps_1f = 0
    for _ in range(max_passes):
        improved = False
        n_ex = _gather_excess_order(
            active_flights, sel, col_cost, min_cost, flight_ids_arr, benefit,
            ord_flights, tmp_ex, tmp_fid,
        )
        for idx in range(n_ex):
            f_idx = int(ord_flights[idx])
            old_c = _csr_remove(f_idx, sel, loads, csr_offsets, csr_indices)
            old_cost = benefit if old_c < 0 else col_cost[old_c]
            picked = old_c
            p_lo = int(pool_offsets[f_idx])
            p_hi = int(pool_offsets[f_idx + 1])
            for pi in range(p_lo, p_hi):
                cand = int(pool_cols[pi])
                if col_cost[cand] >= old_cost - 1e-9:
                    break
                if _csr_col_fits(cand, csr_offsets, csr_indices, loads, rem_cap):
                    picked = cand
                    break
            if picked >= 0:
                _csr_place(f_idx, picked, sel, loads, csr_offsets, csr_indices)
            if picked != old_c:
                swaps_1f += 1
                improved = True
        if not improved:
            break
    return swaps_1f


@njit(cache=True, nogil=True)
def _gather_want_cands(
    f_idx: int,
    old_cost_f: float,
    col_cost: np.ndarray,
    supp_offsets: np.ndarray,
    supp_cols: np.ndarray,
    pool_offsets: np.ndarray,
    pool_cols: np.ndarray,
    out_cands: np.ndarray,
    max_cands: int,
    max_supp_take: int,
) -> int:
    """Collect up to ``max_cands`` cheaper columns prioritizing LP-supported ones.

    Parameters
    ------------
    - f_idx (int): dense flight index being improved.
    - old_cost_f (float): current physical cost of ``f_idx`` (or ``benefit`` if unserved).
    - col_cost (np.ndarray): float64 physical delay cost per column.
    - supp_offsets (np.ndarray): int32 CSR offsets into ``supp_cols`` per flight.
    - supp_cols (np.ndarray): int32 LP-support column indices per flight.
    - pool_offsets (np.ndarray): int32 CSR offsets into ``pool_cols`` per flight.
    - pool_cols (np.ndarray): int32 cost-sorted usable column indices per flight.
    - out_cands (np.ndarray): int32 output buffer receiving candidate column indices.
    - max_cands (int): maximum total candidates written to ``out_cands``.
    - max_supp_take (int): maximum LP-support candidates placed ahead of pool order.

    Return
    --------
    - output (int): number of candidate column indices written to ``out_cands``.
    """
    n = 0
    s_lo = int(supp_offsets[f_idx])
    s_hi = int(supp_offsets[f_idx + 1])
    # Collect up to max_supp_take cheapest cheaper support columns via small insertion sort.
    if s_hi > s_lo:
        k_take = min(max_supp_take, max_cands)
        best_cost = np.empty(k_take, dtype=np.float64)
        best_col = np.empty(k_take, dtype=np.int32)
        nb = 0
        for si in range(s_lo, s_hi):
            c = int(supp_cols[si])
            cc = col_cost[c]
            if cc >= old_cost_f - 1e-9:
                continue
            pos = nb
            while pos > 0 and (
                cc < best_cost[pos - 1]
                or (cc == best_cost[pos - 1] and c < best_col[pos - 1])
            ):
                if pos < k_take:
                    best_cost[pos] = best_cost[pos - 1]
                    best_col[pos] = best_col[pos - 1]
                pos -= 1
            if pos < k_take:
                best_cost[pos] = cc
                best_col[pos] = c
                if nb < k_take:
                    nb += 1
        for i in range(nb):
            out_cands[n] = best_col[i]
            n += 1
    p_lo = int(pool_offsets[f_idx])
    p_hi = int(pool_offsets[f_idx + 1])
    n_supp_added = n
    for pi in range(p_lo, p_hi):
        if n >= max_cands:
            break
        c = int(pool_cols[pi])
        if col_cost[c] >= old_cost_f - 1e-9:
            break
        dup = False
        for i in range(n_supp_added):
            if out_cands[i] == c:
                dup = True
                break
        if not dup:
            out_cands[n] = c
            n += 1
    return n


@njit(cache=True, nogil=True)
def _csr_polish_2f(
    active_flights: np.ndarray,
    flight_ids_arr: np.ndarray,
    min_cost: np.ndarray,
    benefit: float,
    col_cost: np.ndarray,
    col_flight: np.ndarray,
    pool_offsets: np.ndarray,
    pool_cols: np.ndarray,
    supp_offsets: np.ndarray,
    supp_cols: np.ndarray,
    csr_offsets: np.ndarray,
    csr_indices: np.ndarray,
    row_offsets: np.ndarray,
    row_cols: np.ndarray,
    loads: np.ndarray,
    rem_cap: np.ndarray,
    sel: np.ndarray,
    ord_flights: np.ndarray,
    tmp_ex: np.ndarray,
    tmp_fid: np.ndarray,
) -> int:
    """Resolve single-blocker conflicts via cost-improving 2-flight unblocking swaps.

    Parameters
    ------------
    - active_flights (np.ndarray): int32 flights with at least one usable column.
    - flight_ids_arr (np.ndarray): int64 external flight identifiers by dense index.
    - min_cost (np.ndarray): float64 cheapest usable column cost per flight.
    - benefit (float): per-flight service benefit ``M``.
    - col_cost (np.ndarray): float64 physical delay cost per column.
    - col_flight (np.ndarray): int32 dense flight index owning each column.
    - pool_offsets (np.ndarray): int32 CSR offsets into ``pool_cols`` per flight.
    - pool_cols (np.ndarray): int32 cost-sorted usable column indices per flight.
    - supp_offsets (np.ndarray): int32 CSR offsets into ``supp_cols`` per flight.
    - supp_cols (np.ndarray): int32 LP-support column indices per flight.
    - csr_offsets (np.ndarray): int32 CSR claim offsets per column.
    - csr_indices (np.ndarray): int32 CSR dense row IDs.
    - row_offsets (np.ndarray): int32 CSR offsets into ``row_cols`` per row.
    - row_cols (np.ndarray): int32 usable column indices claiming each row.
    - loads (np.ndarray): int32 mutable row claim counts updated in place.
    - rem_cap (np.ndarray): int32 remaining row capacities after ``fixed_loads``.
    - sel (np.ndarray): int32 mutable per-flight selected column indices.
    - ord_flights (np.ndarray): int32 scratch buffer for regret-ordered flights.
    - tmp_ex (np.ndarray): float64 scratch buffer for excess cost values.
    - tmp_fid (np.ndarray): int64 scratch buffer for tie-break flight IDs.

    Return
    --------
    - output (int): number of 2-flight unblocking swaps (or free placements) applied.
    """
    swaps_2f = 0
    n_ex = _gather_excess_order(
        active_flights, sel, col_cost, min_cost, flight_ids_arr, benefit,
        ord_flights, tmp_ex, tmp_fid,
    )
    max_pool = 8
    for i in range(pool_offsets.shape[0] - 1):
        span = int(pool_offsets[i + 1] - pool_offsets[i])
        if span > max_pool:
            max_pool = span
    want_cands = np.empty(max_pool, dtype=np.int32)
    sat_holders = np.empty(max(1, sel.shape[0]), dtype=np.int32)
    for idx in range(n_ex):
        f_idx = int(ord_flights[idx])
        old_f = _csr_remove(f_idx, sel, loads, csr_offsets, csr_indices)
        old_cost_f = benefit if old_f < 0 else col_cost[old_f]
        want_lim = max_pool if old_f < 0 else 8
        supp_lim = 12 if old_f < 0 else 6
        n_want = _gather_want_cands(
            f_idx, old_cost_f, col_cost, supp_offsets, supp_cols,
            pool_offsets, pool_cols, want_cands, want_lim, supp_lim,
        )
        swapped = False
        for wi in range(n_want):
            c_want = int(want_cands[wi])
            c_lo = int(csr_offsets[c_want])
            c_hi = int(csr_offsets[c_want + 1])
            first_sat = -1
            possible = True
            for k in range(c_lo, c_hi):
                r = int(csr_indices[k])
                if loads[r] >= rem_cap[r]:
                    if loads[r] > rem_cap[r]:
                        possible = False
                        break
                    if first_sat < 0:
                        first_sat = r
            if not possible:
                continue
            if first_sat < 0:
                _csr_place(f_idx, c_want, sel, loads, csr_offsets, csr_indices)
                swaps_2f += 1
                swapped = True
                break
            # Any single flight clearing all saturated rows of c_want must hold first_sat.
            nh = 0
            r_lo = int(row_offsets[first_sat])
            r_hi = int(row_offsets[first_sat + 1])
            for p in range(r_lo, r_hi):
                c_row = int(row_cols[p])
                g_idx = int(col_flight[c_row])
                if int(sel[g_idx]) == c_row:
                    if nh < sat_holders.shape[0]:
                        sat_holders[nh] = g_idx
                        nh += 1
            for i in range(1, nh):
                kg = sat_holders[i]
                j = i - 1
                while j >= 0 and sat_holders[j] > kg:
                    sat_holders[j + 1] = sat_holders[j]
                    j -= 1
                sat_holders[j + 1] = kg
            for hi in range(nh):
                g_idx = int(sat_holders[hi])
                old_g = _csr_remove(g_idx, sel, loads, csr_offsets, csr_indices)
                if old_g < 0:
                    continue
                if not _csr_col_fits(c_want, csr_offsets, csr_indices, loads, rem_cap):
                    _csr_place(g_idx, old_g, sel, loads, csr_offsets, csr_indices)
                    continue
                _csr_place(f_idx, c_want, sel, loads, csr_offsets, csr_indices)
                budget = old_cost_f + col_cost[old_g] - col_cost[c_want] - 1e-9
                rep_g = -1
                gp_lo = int(pool_offsets[g_idx])
                gp_hi = int(pool_offsets[g_idx + 1])
                for pi in range(gp_lo, gp_hi):
                    c_g = int(pool_cols[pi])
                    if col_cost[c_g] >= budget:
                        break
                    if _csr_col_fits(c_g, csr_offsets, csr_indices, loads, rem_cap):
                        rep_g = c_g
                        break
                if rep_g >= 0:
                    _csr_place(g_idx, rep_g, sel, loads, csr_offsets, csr_indices)
                    swaps_2f += 1
                    swapped = True
                    break
                _csr_remove(f_idx, sel, loads, csr_offsets, csr_indices)
                _csr_place(g_idx, old_g, sel, loads, csr_offsets, csr_indices)
            if swapped:
                break
        if not swapped and old_f >= 0:
            _csr_place(f_idx, old_f, sel, loads, csr_offsets, csr_indices)
    return swaps_2f


@njit(cache=True, nogil=True)
def _csr_polish_unserved_multi(
    active_flights: np.ndarray,
    flight_ids_arr: np.ndarray,
    benefit: float,
    col_cost: np.ndarray,
    col_flight: np.ndarray,
    pool_offsets: np.ndarray,
    pool_cols: np.ndarray,
    supp_offsets: np.ndarray,
    supp_cols: np.ndarray,
    csr_offsets: np.ndarray,
    csr_indices: np.ndarray,
    row_offsets: np.ndarray,
    row_cols: np.ndarray,
    loads: np.ndarray,
    rem_cap: np.ndarray,
    sel: np.ndarray,
) -> tuple[int, int]:
    """Repair unserved flights via multi-blocker displacements and 1-hop ejection chains.

    Parameters
    ------------
    - active_flights (np.ndarray): int32 flights with at least one usable column.
    - flight_ids_arr (np.ndarray): int64 external flight identifiers by dense index.
    - benefit (float): per-flight service benefit ``M``.
    - col_cost (np.ndarray): float64 physical delay cost per column.
    - col_flight (np.ndarray): int32 dense flight index owning each column.
    - pool_offsets (np.ndarray): int32 CSR offsets into ``pool_cols`` per flight.
    - pool_cols (np.ndarray): int32 cost-sorted usable column indices per flight.
    - supp_offsets (np.ndarray): int32 CSR offsets into ``supp_cols`` per flight.
    - supp_cols (np.ndarray): int32 LP-support column indices per flight.
    - csr_offsets (np.ndarray): int32 CSR claim offsets per column.
    - csr_indices (np.ndarray): int32 CSR dense row IDs.
    - row_offsets (np.ndarray): int32 CSR offsets into ``row_cols`` per row.
    - row_cols (np.ndarray): int32 usable column indices claiming each row.
    - loads (np.ndarray): int32 mutable row claim counts updated in place.
    - rem_cap (np.ndarray): int32 remaining row capacities after ``fixed_loads``.
    - sel (np.ndarray): int32 mutable per-flight selected column indices.

    Return
    --------
    - output (tuple[int, int]): ``(blocker_moves_applied, unserved_flights_repaired)``.
    """
    n_flights = sel.shape[0]
    swaps_2f = 0
    repaired = 0
    max_claims = 1
    for c in range(csr_offsets.shape[0] - 1):
        nn = int(csr_offsets[c + 1] - csr_offsets[c])
        if nn > max_claims:
            max_claims = nn
    max_pool = 24
    for i in range(pool_offsets.shape[0] - 1):
        span = int(pool_offsets[i + 1] - pool_offsets[i])
        if span > max_pool:
            max_pool = span
    unserved_buf = np.empty(active_flights.shape[0], dtype=np.int32)
    u_key1 = np.empty(active_flights.shape[0], dtype=np.int32)
    u_key2 = np.empty(active_flights.shape[0], dtype=np.int64)
    cand_cols = np.empty(max_pool, dtype=np.int32)
    cand_sat = np.empty(max_pool, dtype=np.int32)
    cand_cost = np.empty(max_pool, dtype=np.float64)
    sat_row_list = np.empty(max_claims, dtype=np.int32)
    blk_f = np.empty(8, dtype=np.int32)
    blk_old_c = np.empty(8, dtype=np.int32)
    blk_new_c = np.empty(8, dtype=np.int32)
    hop_victim = np.empty(8, dtype=np.int32)
    hop_old_c = np.empty(8, dtype=np.int32)
    hop_new_c = np.empty(8, dtype=np.int32)
    blk_order = np.empty(8, dtype=np.int32)
    g_cands = np.empty(24, dtype=np.int32)
    g_fsat = np.empty(24, dtype=np.int32)
    protected = np.zeros(n_flights, dtype=np.uint8)
    row_holders = np.empty(max(1, n_flights), dtype=np.int32)

    for _rnd in range(6):
        nu = 0
        for i in range(active_flights.shape[0]):
            u = int(active_flights[i])
            if int(sel[u]) < 0:
                unserved_buf[nu] = u
                u_key1[nu] = int(pool_offsets[u + 1] - pool_offsets[u])
                u_key2[nu] = int(flight_ids_arr[u])
                nu += 1
        if nu == 0:
            break
        # MRV order: fewest pooled routes first so tightly constrained flights claim slots first.
        for i in range(1, nu):
            ku = unserved_buf[i]
            k1 = u_key1[i]
            k2 = u_key2[i]
            j = i - 1
            while j >= 0 and (u_key1[j] > k1 or (u_key1[j] == k1 and u_key2[j] > k2)):
                unserved_buf[j + 1] = unserved_buf[j]
                u_key1[j + 1] = u_key1[j]
                u_key2[j + 1] = u_key2[j]
                j -= 1
            unserved_buf[j + 1] = ku
            u_key1[j + 1] = k1
            u_key2[j + 1] = k2

        rnd_repaired = False
        for ui in range(nu):
            u = int(unserved_buf[ui])
            if int(sel[u]) >= 0:
                continue
            p_lo = int(pool_offsets[u])
            p_hi = int(pool_offsets[u + 1])
            n_cands = 0
            for pi in range(p_lo, p_hi):
                c_u = int(pool_cols[pi])
                if col_cost[c_u] >= benefit - 1e-9:
                    break
                cand_cols[n_cands] = c_u
                cand_cost[n_cands] = col_cost[c_u]
                lo = int(csr_offsets[c_u])
                hi = int(csr_offsets[c_u + 1])
                ns = 0
                for k in range(lo, hi):
                    r = int(csr_indices[k])
                    if loads[r] >= rem_cap[r]:
                        ns += int(loads[r] + 1 - rem_cap[r])
                cand_sat[n_cands] = ns
                n_cands += 1
            for i in range(1, n_cands):
                kc = cand_cols[i]
                ks = cand_sat[i]
                kcost = cand_cost[i]
                j = i - 1
                while j >= 0 and (
                    cand_sat[j] > ks or (cand_sat[j] == ks and cand_cost[j] > kcost)
                ):
                    cand_cols[j + 1] = cand_cols[j]
                    cand_sat[j + 1] = cand_sat[j]
                    cand_cost[j + 1] = cand_cost[j]
                    j -= 1
                cand_cols[j + 1] = kc
                cand_sat[j + 1] = ks
                cand_cost[j + 1] = kcost

            n_try = n_cands if n_cands < 32 else 32
            for ci in range(n_try):
                c_u = int(cand_cols[ci])
                c_lo = int(csr_offsets[c_u])
                c_hi = int(csr_offsets[c_u + 1])
                n_sat_rows = 0
                over_blocked = False
                for k in range(c_lo, c_hi):
                    r = int(csr_indices[k])
                    if loads[r] >= rem_cap[r]:
                        if int(loads[r] + 1 - rem_cap[r]) > 8:
                            over_blocked = True
                            break
                        if n_sat_rows >= sat_row_list.shape[0]:
                            over_blocked = True
                            break
                        sat_row_list[n_sat_rows] = r
                        n_sat_rows += 1
                if over_blocked:
                    continue
                if n_sat_rows == 0:
                    _csr_place(u, c_u, sel, loads, csr_offsets, csr_indices)
                    repaired += 1
                    rnd_repaired = True
                    break

                # Collect unique blocking holders across all saturated rows (cap=1 rows first).
                n_blk = 0
                too_many = False
                for pass_cap in (1, 2):
                    if too_many:
                        break
                    for sr_i in range(n_sat_rows):
                        r = int(sat_row_list[sr_i])
                        is_unit = int(rem_cap[r]) == 1
                        if (pass_cap == 1) != is_unit:
                            continue
                        need = int(loads[r] + 1 - rem_cap[r])
                        if need <= 0:
                            continue
                        r_lo = int(row_offsets[r])
                        r_hi = int(row_offsets[r + 1])
                        covered = 0
                        n_cand_holders = 0
                        for p in range(r_lo, r_hi):
                            c_row = int(row_cols[p])
                            g = int(col_flight[c_row])
                            if int(sel[g]) == c_row and g != u:
                                already = False
                                for bi in range(n_blk):
                                    if blk_f[bi] == g:
                                        already = True
                                        break
                                if already:
                                    covered += 1
                                elif n_cand_holders < row_holders.shape[0]:
                                    row_holders[n_cand_holders] = g
                                    n_cand_holders += 1
                        still_need = need - covered
                        if still_need <= 0:
                            continue
                        if n_cand_holders < still_need or n_blk + still_need > 8:
                            too_many = True
                            break
                        # Prefer freeing blockers with more pool options on cap>1 rows.
                        if not is_unit and n_cand_holders > 1:
                            for a in range(1, n_cand_holders):
                                kh = row_holders[a]
                                kopts = int(pool_offsets[kh + 1] - pool_offsets[kh])
                                b = a - 1
                                while b >= 0 and int(pool_offsets[row_holders[b] + 1] - pool_offsets[row_holders[b]]) < kopts:
                                    row_holders[b + 1] = row_holders[b]
                                    b -= 1
                                row_holders[b + 1] = kh
                        for pick in range(still_need):
                            blk_f[n_blk] = row_holders[pick]
                            n_blk += 1
                if too_many or n_blk == 0:
                    continue

                for bi in range(n_blk):
                    g = int(blk_f[bi])
                    blk_old_c[bi] = _csr_remove(g, sel, loads, csr_offsets, csr_indices)
                    blk_new_c[bi] = -1
                    hop_victim[bi] = -1
                    hop_old_c[bi] = -1
                    hop_new_c[bi] = -1
                    blk_order[bi] = bi

                if not _csr_col_fits(c_u, csr_offsets, csr_indices, loads, rem_cap):
                    for bi in range(n_blk):
                        if blk_old_c[bi] >= 0:
                            _csr_place(int(blk_f[bi]), int(blk_old_c[bi]), sel, loads, csr_offsets, csr_indices)
                    continue

                _csr_place(u, c_u, sel, loads, csr_offsets, csr_indices)
                rem_budget = benefit - col_cost[c_u] - 1e-9

                # Order blockers by fewest alternatives so tightly constrained blockers move first.
                for a in range(1, n_blk):
                    idx_a = int(blk_order[a])
                    ga = int(blk_f[idx_a])
                    ka = int(pool_offsets[ga + 1] - pool_offsets[ga])
                    b = a - 1
                    while b >= 0:
                        gb = int(blk_f[int(blk_order[b])])
                        if int(pool_offsets[gb + 1] - pool_offsets[gb]) <= ka:
                            break
                        blk_order[b + 1] = blk_order[b]
                        b -= 1
                    blk_order[b + 1] = idx_a

                protected[u] = 1
                for bi in range(n_blk):
                    protected[int(blk_f[bi])] = 1

                all_ok = True
                for oi in range(n_blk):
                    bi = int(blk_order[oi])
                    g = int(blk_f[bi])
                    old_g = int(blk_old_c[bi])
                    placed_g = False
                    # 1. Try direct feasible alternative for displaced blocker g within rem_budget.
                    gp_lo = int(pool_offsets[g])
                    gp_hi = int(pool_offsets[g + 1])
                    for pi in range(gp_lo, gp_hi):
                        rep_g = int(pool_cols[pi])
                        delta_g = col_cost[rep_g] - col_cost[old_g]
                        if delta_g >= rem_budget:
                            break
                        if _csr_col_fits(rep_g, csr_offsets, csr_indices, loads, rem_cap):
                            _csr_place(g, rep_g, sel, loads, csr_offsets, csr_indices)
                            blk_new_c[bi] = rep_g
                            rem_budget -= delta_g
                            placed_g = True
                            break
                    if placed_g:
                        continue

                    # 2. Try a 1-hop displacement g -> c_g ejecting a single non-protected flight h -> rep_h.
                    gp_lo2 = int(pool_offsets[g])
                    gp_hi2 = int(pool_offsets[g + 1])
                    n_gc = 0
                    for pi in range(gp_lo2, gp_hi2):
                        c_g = int(pool_cols[pi])
                        if col_cost[c_g] - col_cost[old_g] >= rem_budget:
                            break
                        glo = int(csr_offsets[c_g])
                        ghi = int(csr_offsets[c_g + 1])
                        fsat = -1
                        ok1 = True
                        for k in range(glo, ghi):
                            r = int(csr_indices[k])
                            if loads[r] >= rem_cap[r]:
                                if loads[r] > rem_cap[r]:
                                    ok1 = False
                                    break
                                if fsat < 0:
                                    fsat = r
                        if ok1 and fsat >= 0:
                            g_cands[n_gc] = c_g
                            g_fsat[n_gc] = fsat
                            n_gc += 1
                            if n_gc >= 24:
                                break
                    for gi in range(n_gc):
                        c_g = int(g_cands[gi])
                        delta_g = col_cost[c_g] - col_cost[old_g]
                        fsat = int(g_fsat[gi])
                        nh = 0
                        r_lo = int(row_offsets[fsat])
                        r_hi = int(row_offsets[fsat + 1])
                        for p in range(r_lo, r_hi):
                            c_row = int(row_cols[p])
                            h = int(col_flight[c_row])
                            if int(sel[h]) == c_row and protected[h] == 0 and nh < row_holders.shape[0]:
                                row_holders[nh] = h
                                nh += 1
                        for hi in range(nh):
                            h = int(row_holders[hi])
                            old_h = _csr_remove(h, sel, loads, csr_offsets, csr_indices)
                            if old_h < 0:
                                continue
                            if not _csr_col_fits(c_g, csr_offsets, csr_indices, loads, rem_cap):
                                _csr_place(h, old_h, sel, loads, csr_offsets, csr_indices)
                                continue
                            _csr_place(g, c_g, sel, loads, csr_offsets, csr_indices)
                            h_budget = rem_budget - delta_g
                            rep_h = -1
                            hp_lo = int(pool_offsets[h])
                            hp_hi = int(pool_offsets[h + 1])
                            for hpi in range(hp_lo, hp_hi):
                                cand_h = int(pool_cols[hpi])
                                delta_h = col_cost[cand_h] - col_cost[old_h]
                                if delta_h >= h_budget:
                                    break
                                if _csr_col_fits(cand_h, csr_offsets, csr_indices, loads, rem_cap):
                                    rep_h = cand_h
                                    break
                            if rep_h >= 0:
                                _csr_place(h, rep_h, sel, loads, csr_offsets, csr_indices)
                                blk_new_c[bi] = c_g
                                hop_victim[bi] = h
                                hop_old_c[bi] = old_h
                                hop_new_c[bi] = rep_h
                                protected[h] = 1
                                rem_budget -= delta_g + (col_cost[rep_h] - col_cost[old_h])
                                placed_g = True
                                break
                            _csr_remove(g, sel, loads, csr_offsets, csr_indices)
                            _csr_place(h, old_h, sel, loads, csr_offsets, csr_indices)
                        if placed_g:
                            break
                    if not placed_g:
                        all_ok = False
                        break

                protected[u] = 0
                for bi in range(n_blk):
                    protected[int(blk_f[bi])] = 0
                    if hop_victim[bi] >= 0:
                        protected[int(hop_victim[bi])] = 0

                if all_ok:
                    swaps_2f += n_blk
                    repaired += 1
                    rnd_repaired = True
                    break

                # Two-phase atomic rollback: remove all placed replacements first, then restore originals.
                for bi in range(n_blk):
                    if hop_new_c[bi] >= 0:
                        _csr_remove(int(hop_victim[bi]), sel, loads, csr_offsets, csr_indices)
                    if blk_new_c[bi] >= 0:
                        _csr_remove(int(blk_f[bi]), sel, loads, csr_offsets, csr_indices)
                _csr_remove(u, sel, loads, csr_offsets, csr_indices)
                for bi in range(n_blk):
                    if hop_victim[bi] >= 0 and hop_old_c[bi] >= 0:
                        _csr_place(int(hop_victim[bi]), int(hop_old_c[bi]), sel, loads, csr_offsets, csr_indices)
                    if blk_old_c[bi] >= 0:
                        _csr_place(int(blk_f[bi]), int(blk_old_c[bi]), sel, loads, csr_offsets, csr_indices)
        if not rnd_repaired:
            break
    return swaps_2f, repaired


@njit(cache=True, nogil=True)
def _bc_polish_csr(
    initial_sel: np.ndarray,
    active_flights: np.ndarray,
    flight_ids_arr: np.ndarray,
    min_cost: np.ndarray,
    benefit: float,
    col_cost: np.ndarray,
    col_obj: np.ndarray,
    col_flight: np.ndarray,
    pool_offsets: np.ndarray,
    pool_cols: np.ndarray,
    supp_offsets: np.ndarray,
    supp_cols: np.ndarray,
    csr_offsets: np.ndarray,
    csr_indices: np.ndarray,
    row_offsets: np.ndarray,
    row_cols: np.ndarray,
    rem_cap: np.ndarray,
) -> tuple[float, np.ndarray, int, int, int]:
    """Run 1-flight, 2-flight, and multi-blocker/chain polish on one trial schedule.

    Parameters
    ------------
    - initial_sel (np.ndarray): int32 starting per-flight column assignments.
    - active_flights (np.ndarray): int32 flights having at least one usable column.
    - flight_ids_arr (np.ndarray): int64 external flight identifiers by dense index.
    - min_cost (np.ndarray): float64 cheapest usable column cost per flight.
    - benefit (float): per-flight service benefit ``M``.
    - col_cost (np.ndarray): float64 physical cost per column.
    - col_obj (np.ndarray): float64 maximize objective ``M - delay_s`` per column.
    - col_flight (np.ndarray): int32 dense flight index per column.
    - pool_offsets (np.ndarray): int32 CSR offsets into ``pool_cols`` per flight.
    - pool_cols (np.ndarray): int32 sorted pool columns per flight.
    - supp_offsets (np.ndarray): int32 CSR offsets into ``supp_cols`` per flight.
    - supp_cols (np.ndarray): int32 LP-support columns per flight.
    - csr_offsets (np.ndarray): int32 CSR claim offsets per column.
    - csr_indices (np.ndarray): int32 CSR dense row IDs.
    - row_offsets (np.ndarray): int32 CSR offsets into ``row_cols`` per row.
    - row_cols (np.ndarray): int32 usable columns claiming each row.
    - rem_cap (np.ndarray): int32 remaining row capacities after ``fixed_loads``.

    Return
    --------
    - output (tuple[float, np.ndarray, int, int, int]): ``(final_obj, sel, swaps_1f, swaps_2f, unserved_repaired)``.
    """
    n_flights = initial_sel.shape[0]
    n_rows = rem_cap.shape[0]
    sel = initial_sel.copy()
    loads = np.zeros(n_rows, dtype=np.int32)
    for f_idx in range(n_flights):
        c = int(sel[f_idx])
        if c >= 0:
            lo = int(csr_offsets[c])
            hi = int(csr_offsets[c + 1])
            for k in range(lo, hi):
                loads[int(csr_indices[k])] += 1

    ord_flights = np.empty(n_flights, dtype=np.int32)
    tmp_ex = np.empty(n_flights, dtype=np.float64)
    tmp_fid = np.empty(n_flights, dtype=np.int64)

    swaps_1f = _csr_polish_1f(
        5, active_flights, flight_ids_arr, min_cost, benefit, col_cost,
        pool_offsets, pool_cols, csr_offsets, csr_indices, loads, rem_cap, sel,
        ord_flights, tmp_ex, tmp_fid,
    )
    swaps_2f = _csr_polish_2f(
        active_flights, flight_ids_arr, min_cost, benefit, col_cost, col_flight,
        pool_offsets, pool_cols, supp_offsets, supp_cols, csr_offsets, csr_indices,
        row_offsets, row_cols, loads, rem_cap, sel, ord_flights, tmp_ex, tmp_fid,
    )
    multi_2f, unserved_repaired = _csr_polish_unserved_multi(
        active_flights, flight_ids_arr, benefit, col_cost, col_flight,
        pool_offsets, pool_cols, supp_offsets, supp_cols, csr_offsets, csr_indices,
        row_offsets, row_cols, loads, rem_cap, sel,
    )
    swaps_2f += multi_2f
    swaps_1f += _csr_polish_1f(
        3, active_flights, flight_ids_arr, min_cost, benefit, col_cost,
        pool_offsets, pool_cols, csr_offsets, csr_indices, loads, rem_cap, sel,
        ord_flights, tmp_ex, tmp_fid,
    )
    final_obj = 0.0
    for f_idx in range(n_flights):
        c = int(sel[f_idx])
        if c >= 0:
            final_obj += col_obj[c]
    return final_obj, sel, swaps_1f, swaps_2f, unserved_repaired


def _repair_unserved_submip(
    master: RestrictedMaster,
    sel: np.ndarray,
    active_flights: np.ndarray,
    columns: Sequence[Column],
    objectives: Sequence[float],
    best_cols: Sequence[Sequence[int]],
    supp_cols: Sequence[Sequence[int]],
    p_max: Sequence[float],
    regret: Sequence[float],
    flight_ids: Sequence[int],
    csr_offsets: np.ndarray,
    csr_indices: np.ndarray,
    col_flight: np.ndarray,
    row_offsets: np.ndarray,
    row_cols: np.ndarray,
    rem_cap: np.ndarray,
    *,
    deadline: float | None,
    max_neighborhood: int = 48,
) -> tuple[np.ndarray, int]:
    """Run iterative clustered local sub-MIPs over unserved flights and blockers.

    Parameters
    ------------
    - master (RestrictedMaster): restricted master owning backend, seed, and params.
    - sel (np.ndarray): int32 current schedule after CSR polish.
    - active_flights (np.ndarray): int32 flights with at least one usable column.
    - columns (Sequence[Column]): master column objects.
    - objectives (Sequence[float]): maximize-sense column objectives.
    - best_cols (Sequence[Sequence[int]]): sorted usable pool indices per flight.
    - supp_cols (Sequence[Sequence[int]]): LP-support column indices per flight.
    - p_max (Sequence[float]): peak fractional weight per flight.
    - regret (Sequence[float]): cost gap between best and second-best column per flight.
    - flight_ids (Sequence[int]): external flight identifiers.
    - csr_offsets (np.ndarray): int32 CSR column claim offsets.
    - csr_indices (np.ndarray): int32 CSR row IDs.
    - col_flight (np.ndarray): int32 dense flight index per column.
    - row_offsets (np.ndarray): int32 row->column CSR offsets.
    - row_cols (np.ndarray): int32 row->column usable indices.
    - rem_cap (np.ndarray): int32 remaining row capacities.
    - deadline (float | None): optional ``time.perf_counter()`` cutoff.
    - max_neighborhood (int): maximum flights admitted per clustered sub-MIP.

    Return
    --------
    - output (tuple[np.ndarray, int]): ``(updated_sel, unserved_repaired_count)``.
    """
    active_list = [int(f) for f in active_flights]
    unserved_init = [f for f in active_list if int(sel[f]) < 0]
    joint_limit_s = float(master.params.lns_joint_time_limit_s)
    if not unserved_init or joint_limit_s <= 0.0:
        return sel, 0
    now = time.perf_counter()
    if deadline is not None and now + 0.02 >= deadline:
        return sel, 0

    want_s = min(4.0, max(joint_limit_s, 0.40 + 0.12 * max(0, len(unserved_init) - 1)))
    sub_deadline = now + want_s if deadline is None else min(deadline, now + want_s)

    cur_sel = sel.copy()
    loads = np.zeros(rem_cap.shape[0], dtype=np.int32)
    for c_raw in cur_sel:
        c = int(c_raw)
        if c >= 0:
            loads[csr_indices[int(csr_offsets[c]) : int(csr_offsets[c + 1])]] += 1

    max_seed = min(4, max(1, max_neighborhood // 6))
    n_total_cols = max(0, int(csr_offsets.shape[0] - 1))
    nnz = int(csr_offsets[-1]) if n_total_cols > 0 else 0
    csum_buf = np.empty(nnz + 1, dtype=np.int64)
    csum_buf[0] = 0

    total_repaired = 0
    exhausted_seeds: set[int] = set()

    while time.perf_counter() + 0.03 < sub_deadline:
        pending = [u for u in active_list if int(cur_sel[u]) < 0 and u not in exhausted_seeds]
        if not pending:
            break

        sat_excess = np.maximum(loads - rem_cap + 1, 0)
        if nnz == 0:
            col_excess = [0] * n_total_cols
        else:
            np.cumsum(sat_excess[csr_indices[:nnz]], out=csum_buf[1:])
            col_excess = (csum_buf[csr_offsets[1:]] - csum_buf[csr_offsets[:-1]]).tolist()

        def _least_blocked_cols(f_idx: int, limit: int) -> list[int]:
            """Select up to ``limit`` columns for ``f_idx`` ordered by least saturation excess."""
            supp_scored = sorted(
                supp_cols[f_idx],
                key=lambda c: (col_excess[c], -objectives[c], c),
            )[:6]
            picked = list(supp_scored)
            seen_lb = set(picked)
            if len(picked) < limit:
                pool_scored = sorted(
                    ((col_excess[c], idx, c) for idx, c in enumerate(best_cols[f_idx]) if c not in seen_lb),
                    key=lambda item: (item[0], item[1]),
                )
                for _exc, _idx, c in pool_scored[: limit - len(picked)]:
                    picked.append(c)
            return picked

        u0_cands: dict[int, list[int]] = {}
        u0_min_sat: dict[int, int] = {}
        timed_out_setup = False
        for u_pos, u in enumerate(pending):
            if (u_pos & 15) == 15 and time.perf_counter() >= sub_deadline:
                timed_out_setup = True
                break
            best_sat = min((col_excess[c] for c in best_cols[u]), default=0)
            u0_min_sat[u] = best_sat
        if timed_out_setup:
            break
        pending.sort(key=lambda u: (u0_min_sat[u], len(best_cols[u]), -regret[u], flight_ids[u]))
        u0 = pending[0]

        def _direct_blockers(f_idx: int) -> set[int]:
            """Collect served flights currently occupying rows saturated against ``f_idx``'s top candidates."""
            cands = u0_cands.get(f_idx)
            if cands is None:
                cands = _least_blocked_cols(f_idx, 24)
                u0_cands[f_idx] = cands
            hits: set[int] = set()
            for c in cands:
                for r_raw in csr_indices[int(csr_offsets[c]) : int(csr_offsets[c + 1])]:
                    r = int(r_raw)
                    if loads[r] < rem_cap[r]:
                        continue
                    for c_row_raw in row_cols[int(row_offsets[r]) : int(row_offsets[r + 1])]:
                        c_row = int(c_row_raw)
                        g = int(col_flight[c_row])
                        if int(cur_sel[g]) == c_row:
                            hits.add(g)
            return hits

        u0_blockers = _direct_blockers(u0)
        co_scored: list[tuple[int, float, int, int]] = []
        if max_seed > 1 and u0_blockers:
            for v in pending[1:]:
                if time.perf_counter() >= sub_deadline:
                    timed_out_setup = True
                    break
                shared = len(u0_blockers & _direct_blockers(v))
                if shared > 0:
                    co_scored.append((-shared, -regret[v], flight_ids[v], v))
            if timed_out_setup:
                break
            co_scored.sort()
        seed_unserved = [u0, *(item[3] for item in co_scored[: max_seed - 1])]
        neighborhood: list[int] = list(seed_unserved)
        in_nb: set[int] = set(neighborhood)

        # 2-hop served blocker expansion up to max_neighborhood (reserving >=5/6 slots for blockers).
        frontier: list[int] = list(neighborhood)
        for _hop in range(2):
            if len(neighborhood) >= max_neighborhood or not frontier:
                break
            if time.perf_counter() >= sub_deadline:
                timed_out_setup = True
                break
            blocker_hits: Counter[int] = Counter()
            for f_idx in frontier:
                if time.perf_counter() >= sub_deadline:
                    timed_out_setup = True
                    break
                for c in _least_blocked_cols(f_idx, 16):
                    for r_raw in csr_indices[int(csr_offsets[c]) : int(csr_offsets[c + 1])]:
                        r = int(r_raw)
                        if loads[r] < rem_cap[r]:
                            continue
                        for c_row_raw in row_cols[int(row_offsets[r]) : int(row_offsets[r + 1])]:
                            c_row = int(c_row_raw)
                            g = int(col_flight[c_row])
                            if int(cur_sel[g]) == c_row and g not in in_nb:
                                blocker_hits[g] += 1
            if timed_out_setup or not blocker_hits:
                break
            slots = max_neighborhood - len(neighborhood)
            added = sorted(
                blocker_hits,
                key=lambda g: (-blocker_hits[g], p_max[g], flight_ids[g]),
            )[:slots]
            neighborhood.extend(added)
            in_nb.update(added)
            frontier = added
        if timed_out_setup:
            break

        res_cap = rem_cap.copy()
        for f_idx in range(len(flight_ids)):
            if f_idx in in_nb:
                continue
            c = int(cur_sel[f_idx])
            if c >= 0:
                res_cap[csr_indices[int(csr_offsets[c]) : int(csr_offsets[c + 1])]] -= 1

        # Gather up to 48 residual-feasible columns per flight (support + spatial diversity + cheap + tail).
        local_cols: list[int] = []
        by_flight: dict[int, list[int]] = {}
        by_row: dict[int, list[int]] = {}
        for f_idx in neighborhood:
            if time.perf_counter() >= sub_deadline:
                timed_out_setup = True
                break
            chosen_cols: list[int] = []
            seen_c: set[int] = set()
            cur = int(cur_sel[f_idx])
            if cur >= 0:
                chosen_cols.append(cur)
                seen_c.add(cur)
            supp_added = 0
            for c in supp_cols[f_idx]:
                if c in seen_c:
                    continue
                r_ids = csr_indices[int(csr_offsets[c]) : int(csr_offsets[c + 1])]
                if np.all(res_cap[r_ids] >= 1):
                    chosen_cols.append(c)
                    seen_c.add(c)
                    supp_added += 1
                    if supp_added >= 12 or len(chosen_cols) >= 48:
                        break
            by_path_count: Counter[tuple[tuple[int, int], ...]] = Counter()
            div_added = 0
            for c in best_cols[f_idx]:
                if c in seen_c or div_added >= 16 or len(chosen_cols) >= 48:
                    continue
                sp = columns[c].cell_path
                if by_path_count[sp] >= 3:
                    continue
                r_ids = csr_indices[int(csr_offsets[c]) : int(csr_offsets[c + 1])]
                if np.all(res_cap[r_ids] >= 1):
                    chosen_cols.append(c)
                    seen_c.add(c)
                    by_path_count[sp] += 1
                    div_added += 1
            feas_rem = [
                c
                for c in best_cols[f_idx]
                if c not in seen_c
                and np.all(res_cap[csr_indices[int(csr_offsets[c]) : int(csr_offsets[c + 1])]] >= 1)
            ]
            for c in feas_rem[:10]:
                if len(chosen_cols) >= 48:
                    break
                chosen_cols.append(c)
                seen_c.add(c)
            tail_rem = feas_rem[10:]
            if tail_rem and len(chosen_cols) < 48:
                slots = min(10, 48 - len(chosen_cols))
                if len(tail_rem) <= slots:
                    tail_picks = tail_rem
                elif slots == 1:
                    tail_picks = [tail_rem[-1]]
                else:
                    idxs = [round(i * (len(tail_rem) - 1) / (slots - 1)) for i in range(slots)]
                    tail_picks = [tail_rem[i] for i in idxs]
                for c in tail_picks:
                    if c not in seen_c:
                        chosen_cols.append(c)
                        seen_c.add(c)
            if not chosen_cols:
                continue
            flist: list[int] = []
            for c in chosen_cols:
                local = len(local_cols)
                local_cols.append(c)
                flist.append(local)
                for r in csr_indices[int(csr_offsets[c]) : int(csr_offsets[c + 1])]:
                    by_row.setdefault(int(r), []).append(local)
            by_flight[f_idx] = flist
        if timed_out_setup:
            break

        if not by_flight or len(local_cols) <= len(by_flight):
            exhausted_seeds.update(seed_unserved)
            continue

        patterns: dict[tuple[int, ...], int] = {}
        for r, indices in by_row.items():
            cap = int(res_cap[r])
            if len({int(col_flight[local_cols[i]]) for i in indices}) <= cap:
                continue
            pat = tuple(indices)
            prev = patterns.get(pat)
            patterns[pat] = cap if prev is None else min(cap, prev)

        rem_s = sub_deadline - time.perf_counter()
        if rem_s <= 0.01:
            break
        call_budget = min(joint_limit_s, rem_s)

        n_vars = len(local_cols)
        sub_obj = np.array([objectives[c] for c in local_cols], dtype=np.float64)
        warm = np.array(
            [1.0 if int(cur_sel[int(col_flight[c])]) == c else 0.0 for c in local_cols],
            dtype=np.float64,
        )
        x_sol: np.ndarray | None = None
        if master.backend.name == "gurobi":
            gp = _gurobi_module()

            with _gurobi_model(gp, "bc-unserved-repair") as model:
                model.Params.OutputFlag = 0
                model.Params.Threads = 1
                model.Params.Seed = master.seed
                model.Params.MIPGap = 0.0
                model.ModelSense = gp.GRB.MAXIMIZE
                variables = [model.addVar(vtype=gp.GRB.BINARY, obj=float(val)) for val in sub_obj]
                for indices in by_flight.values():
                    model.addConstr(
                        gp.LinExpr([1.0] * len(indices), [variables[i] for i in indices]) <= 1.0
                    )
                for pat, cap in patterns.items():
                    model.addConstr(
                        gp.LinExpr([1.0] * len(pat), [variables[i] for i in pat]) <= float(cap)
                    )
                for var, wval in zip(variables, warm):
                    var.Start = float(wval)
                rem_opt_s = sub_deadline - time.perf_counter()
                if rem_opt_s <= 0.0:
                    break
                model.Params.TimeLimit = max(1e-6, min(call_budget, rem_opt_s))
                model.optimize()
                if model.SolCount > 0:
                    x_sol = np.array([var.X for var in variables], dtype=np.float64)
        else:
            r_idx: list[int] = []
            c_idx: list[int] = []
            rhs_u: list[float] = []
            for indices in by_flight.values():
                row_id = len(rhs_u)
                r_idx.extend([row_id] * len(indices))
                c_idx.extend(indices)
                rhs_u.append(1.0)
            for pat, cap in patterns.items():
                row_id = len(rhs_u)
                r_idx.extend([row_id] * len(pat))
                c_idx.extend(pat)
                rhs_u.append(float(cap))
            mat = csc_matrix((np.ones(len(r_idx)), (r_idx, c_idx)), shape=(len(rhs_u), n_vars))
            lower = np.full(len(rhs_u), -math.inf, dtype=np.float64)
            rem_opt_s = sub_deadline - time.perf_counter()
            if rem_opt_s <= 0.0:
                break
            res = milp(
                -sub_obj,
                integrality=np.ones(n_vars, dtype=np.int32),
                bounds=Bounds(0.0, 1.0),
                constraints=LinearConstraint(mat, lower, np.asarray(rhs_u, dtype=np.float64)),
                options={"time_limit": max(1e-6, min(call_budget, rem_opt_s)), "mip_rel_gap": 0.0},
            )
            x_sol = res.x

        if x_sol is None or x_sol.shape != (n_vars,) or not np.all(np.isfinite(x_sol)):
            exhausted_seeds.update(seed_unserved)
            continue

        cand_sel = cur_sel.copy()
        old_nb_obj = 0.0
        new_nb_obj = 0.0
        old_served = 0
        new_served = 0
        invalid_pick = False
        for f_idx, indices in by_flight.items():
            if int(cur_sel[f_idx]) >= 0:
                old_nb_obj += objectives[int(cur_sel[f_idx])]
                old_served += 1
            picked = [local_cols[i] for i in indices if x_sol[i] > 0.5]
            if len(picked) > 1:
                invalid_pick = True
                break
            if picked:
                cand_sel[f_idx] = picked[0]
                new_nb_obj += objectives[picked[0]]
                new_served += 1
            else:
                cand_sel[f_idx] = -1

        if invalid_pick or new_nb_obj <= old_nb_obj + 1e-9:
            exhausted_seeds.update(seed_unserved)
            continue

        check_loads = np.zeros(rem_cap.shape[0], dtype=np.int32)
        for c_raw in cand_sel:
            c = int(c_raw)
            if c >= 0:
                check_loads[csr_indices[int(csr_offsets[c]) : int(csr_offsets[c + 1])]] += 1
        if np.any(check_loads > rem_cap):
            exhausted_seeds.update(seed_unserved)
            continue

        cur_sel = cand_sel
        loads = check_loads
        delta_served = new_served - old_served
        if delta_served > 0:
            total_repaired += delta_served
            exhausted_seeds.clear()
        else:
            exhausted_seeds.add(u0)

    return cur_sel, total_repaired


def warm_bc_rounding_kernels() -> None:
    """Pre-compile or load cached Numba CSR kernels used by :func:`bc_round_heuristic`."""
    x1 = np.array([1.0], dtype=np.float64)
    off = np.array([0, 1], dtype=np.int32)
    idx1 = np.zeros(1, dtype=np.int32)
    rem1 = np.ones(1, dtype=np.int32)
    obj1 = np.array([10.0], dtype=np.float64)
    usable, _ = _bc_column_metrics_csr(1, off, idx1, rem1, obj1, x1)
    r_off, r_cols = _build_row_to_cols_csr(1, off, idx1, usable)
    i64_1 = np.zeros(1, dtype=np.int64)
    f_cost = np.zeros(1, dtype=np.float64)
    sel_trial = np.full(1, -1, dtype=np.int32)
    _, sel_trial = _bc_run_trial_csr(
        idx1, idx1, idx1, idx1, f_cost, x1, off, idx1, off, idx1, off, idx1, rem1, obj1, 1,
    )
    _bc_polish_csr(
        sel_trial, idx1, i64_1, f_cost, 100.0, f_cost, obj1, idx1,
        off, idx1, off, idx1, off, idx1, r_off, r_cols, rem1,
    )


def _make_bc_stats(
    *,
    best_cost: float,
    best_objective: float,
    served: int,
    n_trials: int = 0,
    swaps_1f: int = 0,
    swaps_2f: int = 0,
    unserved_repaired: int = 0,
    submip_repaired: int = 0,
    started: float,
) -> dict[str, float | int | str]:
    """Assemble the standardized ``master.last_bc_round_stats`` diagnostic dictionary."""
    return {
        "mode": "bc",
        "best_cost": best_cost,
        "best_objective": best_objective,
        "served": served,
        "n_trials": n_trials,
        "swaps_1f": swaps_1f,
        "swaps_2f": swaps_2f,
        "unserved_repaired": unserved_repaired,
        "submip_repaired": submip_repaired,
        "wall_s": time.perf_counter() - started,
    }


def bc_round_heuristic(
    master: RestrictedMaster,
    x: Sequence[float],
    rng: np.random.Generator,
    n_tries: int | None = None,
    *,
    deadline: float | None = None,
) -> dict[int, Column]:
    """Round a fractional master LP solution using ATFM alpha-quantiles and 1/2-flight polish.

    Exploits the converged RMP primal vector ``x`` via cumulative-flow ``alpha``-quantile
    schedules, LP-expected departure/arrival statistics, bottleneck contention, and
    delay regret across a deterministic and randomized trial bank, then polishes top
    candidates with compiled CSR 1-flight moves, 2-flight swaps, multi-blocker / 1-hop
    unserved repairs, and a bounded joint sub-MIP fallback.

    Parameters
    ------------
    - master (RestrictedMaster): restricted master owning columns, flight IDs, and capacities.
    - x (Sequence[float]): finite LP primal solution vector aligned with ``master._columns``.
    - rng (np.random.Generator): pseudo-random generator for randomized ``alpha`` restarts.
    - n_tries (int | None): randomized restart budget (runs ``max(16, n_tries)`` randomized
      alpha trials; ``None`` uses ``master.params.n_heuristic_tries``).
    - deadline (float | None): optional ``time.perf_counter()`` cutoff across trials and polish.

    Return
    --------
    - output (dict[int, Column]): claim-feasible integer schedule maximizing master objective.
    """
    started = time.perf_counter()
    values = np.asarray(x, dtype=np.float64)
    if values.shape != (len(master._columns),):
        raise ValueError("x has the wrong number of columns")
    if not np.all(np.isfinite(values)):
        raise ValueError("x must contain finite values")
    tries = master.params.n_heuristic_tries if n_tries is None else operator.index(n_tries)
    if tries < 1:
        raise ValueError("n_tries must be positive")

    n_flights = len(master.flight_ids)
    n_cols = len(master._columns)
    benefit = float(master.params.M)
    if n_flights == 0 or n_cols == 0 or (deadline is not None and started >= deadline):
        master.last_bc_round_stats = _make_bc_stats(
            best_cost=n_flights * benefit,
            best_objective=0.0,
            served=0,
            started=started,
        )
        return {}

    csr_offsets, csr_indices, col_flight, col_obj, _ = master._csr_arrays()
    rem_cap = master._initial_rem_caps()
    n_rows = int(rem_cap.shape[0])
    if n_rows == 0:
        # Degenerate zero-row pool: pick each flight's highest-objective usable column.
        usable = np.asarray([col_obj[c] > 0.0 for c in range(n_cols)], dtype=np.uint8)
        kappa = np.where(usable != 0, 0.0, math.inf)
        row_offsets = _EMPTY_I32
        row_cols = _EMPTY_I32
    else:
        usable, kappa = _bc_column_metrics_csr(n_rows, csr_offsets, csr_indices, rem_cap, col_obj, values)
        row_offsets, row_cols = _build_row_to_cols_csr(n_rows, csr_offsets, csr_indices, usable)

    columns = master._columns
    objectives = master._objectives
    col_cost = [float(col.delay_s) for col in columns]
    col_dep = [int(col.departure_step) for col in columns]
    col_dep_arr = np.asarray(col_dep, dtype=np.int32)
    col_arr_arr = col_dep_arr.copy()
    col_cost_arr = np.asarray(col_cost, dtype=np.float64)
    kappa_list = kappa.tolist()

    best_cols: list[list[int]] = [[] for _ in range(n_flights)]
    supp_cols: list[list[int]] = [[] for _ in range(n_flights)]
    exp_dep = [0.0] * n_flights
    exp_arr = [0.0] * n_flights
    p_max = [0.0] * n_flights
    flight_contention = [0.0] * n_flights
    regret = [0.0] * n_flights
    min_cost = np.full(n_flights, benefit, dtype=np.float64)

    supp_by_arr: list[list[int]] = [[] for _ in range(n_flights)]
    cum_arr: list[list[float]] = [[] for _ in range(n_flights)]
    supp_by_dep: list[list[int]] = [[] for _ in range(n_flights)]
    cum_dep: list[list[float]] = [[] for _ in range(n_flights)]

    flight_ids = master.flight_ids
    flight_ids_arr = np.asarray(flight_ids, dtype=np.int64)
    for f_idx, fid in enumerate(flight_ids):
        if (f_idx & 31) == 31 and deadline is not None and time.perf_counter() >= deadline:
            master.last_bc_round_stats = _make_bc_stats(
                best_cost=n_flights * benefit,
                best_objective=0.0,
                served=0,
                started=started,
            )
            return {}
        pool = [c for c in master._columns_by_flight.get(fid, ()) if usable[c] != 0]
        if not pool:
            continue
        pool.sort(key=lambda c: (col_cost[c], kappa_list[c], _column_sort_key(columns[c])))
        best_cols[f_idx] = pool
        min_cost[f_idx] = col_cost[pool[0]]
        regret[f_idx] = (
            col_cost[pool[1]] - col_cost[pool[0]]
            if len(pool) >= 2
            else benefit - col_cost[pool[0]]
        )

        supp = [c for c in pool if float(values[c]) > 1e-7]
        if not supp:
            supp = [pool[0]]
            weights = [1.0]
            p_max[f_idx] = 0.0
        else:
            raw_w = [float(values[c]) for c in supp]
            mass = math.fsum(raw_w)
            weights = [w / mass for w in raw_w] if mass > 0.0 else [1.0 / len(supp)] * len(supp)
            p_max[f_idx] = max(raw_w)

        supp_cols[f_idx] = supp
        w_map = dict(zip(supp, weights))
        for c in supp:
            col_arr_arr[c] = max((row.step for row in columns[c].claims), default=col_dep[c])
        exp_dep[f_idx] = math.fsum(w * col_dep[c] for c, w in zip(supp, weights))
        exp_arr[f_idx] = math.fsum(w * int(col_arr_arr[c]) for c, w in zip(supp, weights))
        flight_contention[f_idx] = math.fsum(w * kappa_list[c] for c, w in zip(supp, weights))

        by_arr = sorted(
            supp, key=lambda c: (int(col_arr_arr[c]), col_dep[c], col_cost[c], -float(values[c]))
        )
        supp_by_arr[f_idx] = by_arr
        acc = 0.0
        c_arr: list[float] = []
        for c in by_arr:
            acc += w_map[c]
            c_arr.append(acc)
        c_arr[-1] = 1.0
        cum_arr[f_idx] = c_arr

        by_dep = sorted(
            supp, key=lambda c: (col_dep[c], int(col_arr_arr[c]), col_cost[c], -float(values[c]))
        )
        supp_by_dep[f_idx] = by_dep
        acc = 0.0
        c_dep: list[float] = []
        for c in by_dep:
            acc += w_map[c]
            c_dep.append(acc)
        c_dep[-1] = 1.0
        cum_dep[f_idx] = c_dep

    # Pack per-flight pool and support lists into flat CSR arrays for Numba trials & polish.
    pool_offsets = np.zeros(n_flights + 1, dtype=np.int32)
    supp_offsets = np.zeros(n_flights + 1, dtype=np.int32)
    flat_pool: list[int] = []
    flat_supp: list[int] = []
    max_supp = 1
    for f_idx in range(n_flights):
        p_list = best_cols[f_idx]
        s_list = supp_cols[f_idx]
        flat_pool.extend(p_list)
        flat_supp.extend(s_list)
        pool_offsets[f_idx + 1] = len(flat_pool)
        supp_offsets[f_idx + 1] = len(flat_supp)
        if len(s_list) > max_supp:
            max_supp = len(s_list)
    pool_cols = np.asarray(flat_pool, dtype=np.int32) if flat_pool else _EMPTY_I32
    supp_cols_arr = np.asarray(flat_supp, dtype=np.int32) if flat_supp else _EMPTY_I32

    active_list = [f for f in range(n_flights) if best_cols[f]]
    active_arr = np.asarray(active_list, dtype=np.int32) if active_list else _EMPTY_I32
    if not active_list or (deadline is not None and time.perf_counter() >= deadline):
        master.last_bc_round_stats = _make_bc_stats(
            best_cost=n_flights * benefit,
            best_objective=0.0,
            served=0,
            started=started,
        )
        return {}

    target_cols = np.zeros(n_flights, dtype=np.int32)
    target_times = np.zeros(n_flights, dtype=np.int32)

    def _fill_targets(alphas: Sequence[float], by_arrival: bool) -> None:
        """Populate ``target_cols`` and ``target_times`` from per-flight quantile ``alphas``."""
        s_lists = supp_by_arr if by_arrival else supp_by_dep
        c_lists = cum_arr if by_arrival else cum_dep
        t_arr = col_arr_arr if by_arrival else col_dep_arr
        for f_idx in active_list:
            cum = c_lists[f_idx]
            ordered = s_lists[f_idx]
            pos = bisect.bisect_left(cum, alphas[f_idx])
            if pos >= len(ordered):
                pos = len(ordered) - 1
            col_c = ordered[pos]
            target_cols[f_idx] = col_c
            target_times[f_idx] = t_arr[col_c]

    def _alpha_step(f_idx: int, alpha: float, by_arrival: bool) -> int:
        """Return ``f_idx``'s arrival or departure step at cumulative support quantile ``alpha``."""
        cum = cum_arr[f_idx] if by_arrival else cum_dep[f_idx]
        ordered = supp_by_arr[f_idx] if by_arrival else supp_by_dep[f_idx]
        pos = bisect.bisect_left(cum, alpha)
        if pos >= len(ordered):
            pos = len(ordered) - 1
        c = ordered[pos]
        return int(col_arr_arr[c]) if by_arrival else col_dep[c]

    candidates: dict[bytes, tuple[float, np.ndarray]] = {}
    n_trials = 0

    def _record_trial(order_list: list[int], alphas: Sequence[float], *, by_arrival: bool) -> None:
        """Run one compiled CSR quantile-guided greedy trial and deduplicate the resulting schedule."""
        nonlocal n_trials
        _fill_targets(alphas, by_arrival)
        order_arr = np.asarray(order_list, dtype=np.int32)
        obj, sel = _bc_run_trial_csr(
            order_arr,
            target_cols,
            target_times,
            col_arr_arr if by_arrival else col_dep_arr,
            col_cost_arr,
            values,
            pool_offsets,
            pool_cols,
            supp_offsets,
            supp_cols_arr,
            csr_offsets,
            csr_indices,
            rem_cap,
            col_obj,
            max_supp,
        )
        n_trials += 1
        key = sel.tobytes()
        if key not in candidates:
            candidates[key] = (obj, sel)

    # 1. Deterministic Balakrishnan & Chandran alpha-point & regret/contention bank.
    for alpha in (0.15, 0.30, 0.50, 0.65, 0.80, 0.92):
        if n_trials > 0 and deadline is not None and time.perf_counter() >= deadline:
            break
        alphas = [alpha] * n_flights
        arr_targets = {f: _alpha_step(f, alpha, True) for f in active_list}
        dep_targets = {f: _alpha_step(f, alpha, False) for f in active_list}
        order_chron = sorted(
            active_list,
            key=lambda f: (p_max[f] < 0.98, arr_targets[f], dep_targets[f], -regret[f], flight_ids[f]),
        )
        _record_trial(order_chron, alphas, by_arrival=True)
        if deadline is not None and time.perf_counter() >= deadline:
            break
        order_cont = sorted(
            active_list,
            key=lambda f: (p_max[f] < 0.98, -flight_contention[f], -regret[f], dep_targets[f], flight_ids[f]),
        )
        _record_trial(order_cont, alphas, by_arrival=False)

    half_alphas = [0.5] * n_flights
    for order_half, half_by_arr in (
        (sorted(active_list, key=lambda f: (p_max[f] < 0.98, exp_dep[f], -regret[f], flight_ids[f])), False),
        (sorted(active_list, key=lambda f: (p_max[f] < 0.98, exp_arr[f], -regret[f], flight_ids[f])), True),
        (sorted(active_list, key=lambda f: (-p_max[f], -regret[f], exp_dep[f], flight_ids[f])), False),
    ):
        if n_trials > 0 and deadline is not None and time.perf_counter() >= deadline:
            break
        _record_trial(order_half, half_alphas, by_arrival=half_by_arr)

    # 2. Randomized alpha-point restart bank.
    rand_tries = max(16, tries)
    for t_idx in range(rand_tries):
        if n_trials > 0 and deadline is not None and time.perf_counter() >= deadline:
            break
        if t_idx % 2 == 0:
            alpha0 = float(rng.uniform(0.10, 0.90))
            jitter = rng.uniform(-0.15, 0.15, size=n_flights)
            noise = rng.normal(0.0, 1.5, size=n_flights)
            alphas_r = [float(min(0.99, max(0.01, alpha0 + jitter[f]))) for f in range(n_flights)]
            order_r = sorted(
                active_list,
                key=lambda f: (
                    p_max[f] < 0.98,
                    _alpha_step(f, alphas_r[f], True) + float(noise[f]),
                    -regret[f],
                    flight_ids[f],
                ),
            )
            _record_trial(order_r, alphas_r, by_arrival=True)
        else:
            alphas_r = rng.uniform(0.0, 1.0, size=n_flights).tolist()
            m1 = rng.uniform(0.7, 1.3, size=n_flights)
            m2 = rng.uniform(0.7, 1.3, size=n_flights)
            order_r = sorted(
                active_list,
                key=lambda f: (
                    p_max[f] < 0.98,
                    -flight_contention[f] * float(m1[f]),
                    -regret[f] * float(m2[f]),
                    exp_dep[f],
                    flight_ids[f],
                ),
            )
            _record_trial(order_r, alphas_r, by_arrival=False)

    # 3. Polish top-3 distinct trial schedules in compiled CSR + repair any unserved remainder.
    top_trials = sorted(candidates.values(), key=lambda item: -item[0])[:3]
    best_obj = -math.inf
    best_sel = np.full(n_flights, -1, dtype=np.int32)
    best_sig: tuple[tuple[object, ...], ...] | None = None
    best_swaps_1f = 0
    best_swaps_2f = 0
    best_unserved_repaired = 0
    best_submip_repaired = 0

    for _trial_obj, trial_sel in top_trials:
        if deadline is not None and time.perf_counter() >= deadline:
            if best_sig is None:
                best_sel = trial_sel
                best_obj = math.fsum(
                    objectives[int(trial_sel[f])] for f in range(n_flights) if trial_sel[f] >= 0
                )
            break
        p_obj, p_sel, s1, s2, s_un = _bc_polish_csr(
            trial_sel,
            active_arr,
            flight_ids_arr,
            min_cost,
            benefit,
            col_cost_arr,
            col_obj,
            col_flight,
            pool_offsets,
            pool_cols,
            supp_offsets,
            supp_cols_arr,
            csr_offsets,
            csr_indices,
            row_offsets,
            row_cols,
            rem_cap,
        )
        p_exact_obj = math.fsum(objectives[int(p_sel[f])] for f in range(n_flights) if p_sel[f] >= 0)
        sig = tuple(
            master._sort_key_of(int(p_sel[f]))
            for f in range(n_flights)
            if p_sel[f] >= 0
        )
        if p_exact_obj > best_obj + 1e-9 or (
            abs(p_exact_obj - best_obj) <= 1e-9 and (best_sig is None or sig < best_sig)
        ):
            best_obj = p_exact_obj
            best_sel = p_sel
            best_sig = sig
            best_swaps_1f = int(s1)
            best_swaps_2f = int(s2)
            best_unserved_repaired = int(s_un)

    if any(int(best_sel[f]) < 0 for f in active_list) and (
        deadline is None or time.perf_counter() < deadline
    ):
        sub_sel, sub_repaired = _repair_unserved_submip(
            master,
            best_sel,
            active_arr,
            columns,
            objectives,
            best_cols,
            supp_cols,
            p_max,
            regret,
            flight_ids,
            csr_offsets,
            csr_indices,
            col_flight,
            row_offsets,
            row_cols,
            rem_cap,
            deadline=deadline,
        )
        sub_exact_obj = math.fsum(
            objectives[int(sub_sel[f])] for f in range(n_flights) if sub_sel[f] >= 0
        )
        if sub_exact_obj > best_obj + 1e-9:
            best_submip_repaired = sub_repaired
            if deadline is not None and time.perf_counter() >= deadline:
                best_sel = sub_sel
            else:
                _, best_sel, extra_1f, extra_2f, extra_un = _bc_polish_csr(
                    sub_sel,
                    active_arr,
                    flight_ids_arr,
                    min_cost,
                    benefit,
                    col_cost_arr,
                    col_obj,
                    col_flight,
                    pool_offsets,
                    pool_cols,
                    supp_offsets,
                    supp_cols_arr,
                    csr_offsets,
                    csr_indices,
                    row_offsets,
                    row_cols,
                    rem_cap,
                )
                best_swaps_1f += int(extra_1f)
                best_swaps_2f += int(extra_2f)
                best_unserved_repaired += int(extra_un)

    result = {
        flight_ids[f]: columns[int(best_sel[f])]
        for f in range(n_flights)
        if best_sel[f] >= 0
    }
    if not master.is_claim_feasible(result):
        raise RuntimeError("bc_round_heuristic produced a row-infeasible selection")
    served = len(result)
    best_cost = n_flights * benefit - master.objective_of(result)
    master.last_bc_round_stats = _make_bc_stats(
        best_cost=best_cost,
        best_objective=master.objective_of(result),
        served=served,
        n_trials=n_trials,
        swaps_1f=best_swaps_1f,
        swaps_2f=best_swaps_2f,
        unserved_repaired=best_unserved_repaired,
        submip_repaired=best_submip_repaired,
        started=started,
    )
    return result
