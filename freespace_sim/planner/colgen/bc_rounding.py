"""Balakrishnan & Chandran alpha-quantile LP rounding and swap polish for colgen."""

from __future__ import annotations

import bisect
import math
import operator
import time
from typing import TYPE_CHECKING, Sequence

import numpy as np

from .master import _column_sort_key
from .translate import Column

if TYPE_CHECKING:
    from .master import RestrictedMaster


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
    candidates with fast 1-flight greedy improvements and 2-flight unblocking exchanges.

    Parameters
    ------------
    - master (RestrictedMaster): restricted master owning columns, flight IDs, and capacities.
    - x (Sequence[float]): finite LP primal solution vector aligned with ``master._columns``.
    - rng (np.random.Generator): pseudo-random generator for randomized ``alpha`` restarts.
    - n_tries (int | None): randomized trial count; ``None`` uses ``master.params.n_heuristic_tries``.
    - deadline (float | None): optional ``time.perf_counter()`` cutoff across trials and polish.

    Return
    --------
    - output (dict[int, Column]): claim-feasible integer schedule maximizing master objective.
    """
    started = time.perf_counter()
    values = np.asarray(x, dtype=float)
    if values.shape != (len(master._columns),):
        raise ValueError("x has the wrong number of columns")
    if not np.all(np.isfinite(values)):
        raise ValueError("x must contain finite values")
    tries = master.params.n_heuristic_tries if n_tries is None else operator.index(n_tries)
    if tries < 1:
        raise ValueError("n_tries must be positive")

    n_flights = len(master.flight_ids)
    n_cols = len(master._columns)
    if n_flights == 0 or n_cols == 0:
        master.last_bc_round_stats = {
            "mode": "bc",
            "best_cost": n_flights * master.params.M,
            "best_objective": 0.0,
            "served": 0,
            "n_trials": 0,
            "swaps_1f": 0,
            "swaps_2f": 0,
            "wall_s": time.perf_counter() - started,
        }
        return {}

    use_bindable = (
        master._bindability_valid
        and master.fixed_loads == master._bindability_fixed_loads
    )
    relevant_rows = (
        tuple(master._bindable)
        if use_bindable
        else tuple(master._columns_by_row.keys() | master.fixed_loads.keys())
    )
    n_rows = len(relevant_rows)
    rem_cap = [0] * n_rows
    col_rows_list: list[list[int]] = [[] for _ in range(n_cols)]
    frac_load = [0.0] * n_rows
    columns_by_row = master._columns_by_row
    row_index = master.row_index
    fixed_loads = master.fixed_loads

    for r_id, row in enumerate(relevant_rows):
        rem = row_index.cap(row) - fixed_loads.get(row, 0)
        rem_cap[r_id] = rem
        bucket = columns_by_row.get(row)
        if not bucket:
            continue
        load = 0.0
        for c_idx in bucket:
            col_rows_list[c_idx].append(r_id)
            v = float(values[c_idx])
            if v > 0.0:
                load += v
        frac_load[r_id] = load

    col_rows: list[tuple[int, ...]] = [tuple(rows) for rows in col_rows_list]
    rho = [
        (frac_load[r] / rem_cap[r] if rem_cap[r] > 0 else math.inf)
        for r in range(n_rows)
    ]

    columns = master._columns
    objectives = master._objectives
    benefit = float(master.params.M)
    col_cost = [float(col.delay_s) for col in columns]
    col_dep = [int(col.departure_step) for col in columns]
    usable = [
        objectives[c] > 0.0 and all(rem_cap[r] >= 1 for r in col_rows[c])
        for c in range(n_cols)
    ]
    kappa = [
        math.fsum((rho[r] - 0.5) ** 2 for r in col_rows[c] if rho[r] > 0.5)
        if usable[c]
        else math.inf
        for c in range(n_cols)
    ]

    best_cols: list[list[int]] = [[] for _ in range(n_flights)]
    supp_cols: list[list[int]] = [[] for _ in range(n_flights)]
    supp_weights: list[list[float]] = [[] for _ in range(n_flights)]
    col_arr: dict[int, int] = {}
    exp_dep = [0.0] * n_flights
    exp_arr = [0.0] * n_flights
    p_max = [0.0] * n_flights
    flight_contention = [0.0] * n_flights
    regret = [0.0] * n_flights
    min_cost = [benefit] * n_flights

    supp_by_arr: list[list[int]] = [[] for _ in range(n_flights)]
    cum_arr: list[list[float]] = [[] for _ in range(n_flights)]
    supp_by_dep: list[list[int]] = [[] for _ in range(n_flights)]
    cum_dep: list[list[float]] = [[] for _ in range(n_flights)]

    for f_idx, fid in enumerate(master.flight_ids):
        pool = [c for c in master._columns_by_flight.get(fid, ()) if usable[c]]
        if not pool:
            continue
        pool.sort(key=lambda c: (col_cost[c], kappa[c], _column_sort_key(columns[c])))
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
        supp_weights[f_idx] = weights
        w_map = dict(zip(supp, weights))
        for c in supp:
            col_arr[c] = max((row.step for row in columns[c].claims), default=col_dep[c])
        exp_dep[f_idx] = math.fsum(w * col_dep[c] for c, w in zip(supp, weights))
        exp_arr[f_idx] = math.fsum(w * col_arr[c] for c, w in zip(supp, weights))
        flight_contention[f_idx] = math.fsum(w * kappa[c] for c, w in zip(supp, weights))

        by_arr = sorted(supp, key=lambda c: (col_arr[c], col_dep[c], col_cost[c], -float(values[c])))
        supp_by_arr[f_idx] = by_arr
        acc = 0.0
        c_arr: list[float] = []
        for c in by_arr:
            acc += w_map[c]
            c_arr.append(acc)
        c_arr[-1] = 1.0
        cum_arr[f_idx] = c_arr

        by_dep = sorted(supp, key=lambda c: (col_dep[c], col_arr[c], col_cost[c], -float(values[c])))
        supp_by_dep[f_idx] = by_dep
        acc = 0.0
        c_dep: list[float] = []
        for c in by_dep:
            acc += w_map[c]
            c_dep.append(acc)
        c_dep[-1] = 1.0
        cum_dep[f_idx] = c_dep

    def _alpha_target(f_idx: int, alpha: float, by_arrival: bool) -> tuple[int, int]:
        """Return ``(column_idx, target_step)`` at cumulative weight quantile ``alpha``."""
        ordered = supp_by_arr[f_idx] if by_arrival else supp_by_dep[f_idx]
        cum = cum_arr[f_idx] if by_arrival else cum_dep[f_idx]
        pos = bisect.bisect_left(cum, alpha)
        if pos >= len(ordered):
            pos = len(ordered) - 1
        c = ordered[pos]
        return c, (col_arr[c] if by_arrival else col_dep[c])

    def _run_trial(
        flight_order: Sequence[int],
        alphas: Sequence[float],
        *,
        by_arrival: bool,
    ) -> tuple[float, list[int]]:
        """Greedily assign flights in ``flight_order`` around ``alphas`` quantile targets.

        Parameters
        ------------
        - flight_order (Sequence[int]): active flight indices sorted by priority rule.
        - alphas (Sequence[float]): cumulative-flow quantile thresholds per flight index.
        - by_arrival (bool): rank support columns by arrival step when True, else departure step.

        Return
        --------
        - output (tuple[float, list[int]]): total objective and selected column index per flight.
        """
        loads = [0] * n_rows
        sel = [-1] * n_flights
        obj = 0.0
        for f_idx in flight_order:
            pool = best_cols[f_idx]
            if not pool:
                continue
            target_col, target_t = _alpha_target(f_idx, alphas[f_idx], by_arrival)
            chosen = -1
            if all(loads[r] + 1 <= rem_cap[r] for r in col_rows[target_col]):
                chosen = target_col
            else:
                supp = supp_cols[f_idx]
                if len(supp) > 1:
                    later = []
                    earlier = []
                    for c in supp:
                        if c == target_col:
                            continue
                        t_c = col_arr[c] if by_arrival else col_dep[c]
                        if t_c >= target_t:
                            later.append((t_c - target_t, col_cost[c], -float(values[c]), c))
                        else:
                            earlier.append((target_t - t_c, col_cost[c], -float(values[c]), c))
                    later.sort()
                    earlier.sort()
                    for _dt, _cost, _negv, c in (*later, *earlier):
                        if all(loads[r] + 1 <= rem_cap[r] for r in col_rows[c]):
                            chosen = c
                            break
                if chosen < 0:
                    for c in pool:
                        if all(loads[r] + 1 <= rem_cap[r] for r in col_rows[c]):
                            chosen = c
                            break
            if chosen >= 0:
                sel[f_idx] = chosen
                obj += objectives[chosen]
                for r in col_rows[chosen]:
                    loads[r] += 1
        return obj, sel

    flight_ids = master.flight_ids
    active_flights = [f for f in range(n_flights) if best_cols[f]]
    candidates: dict[tuple[int, ...], tuple[float, list[int]]] = {}
    n_trials = 0

    def _record_trial(obj: float, sel: list[int]) -> None:
        nonlocal n_trials
        n_trials += 1
        key = tuple(sel)
        if key not in candidates:
            candidates[key] = (obj, sel)

    # 1. Deterministic Balakrishnan & Chandran alpha-point & regret/contention bank.
    for alpha in (0.15, 0.30, 0.50, 0.65, 0.80, 0.92):
        if n_trials > 0 and deadline is not None and time.perf_counter() >= deadline:
            break
        alphas = [alpha] * n_flights
        # (a) Chronological alpha-arrival ordering (integral flights first).
        arr_targets = {f: _alpha_target(f, alpha, True)[1] for f in active_flights}
        dep_targets = {f: _alpha_target(f, alpha, False)[1] for f in active_flights}
        order_chron = sorted(
            active_flights,
            key=lambda f: (p_max[f] < 0.98, arr_targets[f], dep_targets[f], -regret[f], flight_ids[f]),
        )
        _record_trial(*_run_trial(order_chron, alphas, by_arrival=True))
        if deadline is not None and time.perf_counter() >= deadline:
            break
        # (b) Bottleneck contention & regret ordering.
        order_cont = sorted(
            active_flights,
            key=lambda f: (p_max[f] < 0.98, -flight_contention[f], -regret[f], dep_targets[f], flight_ids[f]),
        )
        _record_trial(*_run_trial(order_cont, alphas, by_arrival=False))

    half_alphas = [0.5] * n_flights
    for order_half, half_by_arr in (
        (sorted(active_flights, key=lambda f: (p_max[f] < 0.98, exp_dep[f], -regret[f], flight_ids[f])), False),
        (sorted(active_flights, key=lambda f: (p_max[f] < 0.98, exp_arr[f], -regret[f], flight_ids[f])), True),
        (sorted(active_flights, key=lambda f: (-p_max[f], -regret[f], exp_dep[f], flight_ids[f])), False),
    ):
        if n_trials > 0 and deadline is not None and time.perf_counter() >= deadline:
            break
        _record_trial(*_run_trial(order_half, half_alphas, by_arrival=half_by_arr))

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
                active_flights,
                key=lambda f: (
                    p_max[f] < 0.98,
                    _alpha_target(f, alphas_r[f], True)[1] + float(noise[f]),
                    -regret[f],
                    flight_ids[f],
                ),
            )
            _record_trial(*_run_trial(order_r, alphas_r, by_arrival=True))
        else:
            alphas_r = rng.uniform(0.0, 1.0, size=n_flights).tolist()
            m1 = rng.uniform(0.7, 1.3, size=n_flights)
            m2 = rng.uniform(0.7, 1.3, size=n_flights)
            order_r = sorted(
                active_flights,
                key=lambda f: (
                    p_max[f] < 0.98,
                    -flight_contention[f] * float(m1[f]),
                    -regret[f] * float(m2[f]),
                    exp_dep[f],
                    flight_ids[f],
                ),
            )
            _record_trial(*_run_trial(order_r, alphas_r, by_arrival=False))

    def _polish_schedule(initial_sel: list[int]) -> tuple[float, list[int], int, int]:
        """Apply 1-flight greedy improvements and 2-flight unblocking swaps.

        Parameters
        ------------
        - initial_sel (list[int]): starting per-flight column assignments from one trial.

        Return
        --------
        - output (tuple[float, list[int], int, int]): polished objective, assignments,
          1-flight move count, and 2-flight swap count.
        """
        sel = list(initial_sel)
        loads = [0] * n_rows
        holders: list[set[int]] = [set() for _ in range(n_rows)]
        for f_idx, c in enumerate(sel):
            if c >= 0:
                for r in col_rows[c]:
                    loads[r] += 1
                    holders[r].add(f_idx)

        swaps_1f = 0
        swaps_2f = 0

        def _place(f_idx: int, c: int) -> None:
            sel[f_idx] = c
            for r in col_rows[c]:
                loads[r] += 1
                holders[r].add(f_idx)

        def _remove(f_idx: int) -> int:
            old_c = sel[f_idx]
            if old_c >= 0:
                for r in col_rows[old_c]:
                    loads[r] -= 1
                    holders[r].discard(f_idx)
                sel[f_idx] = -1
            return old_c

        def _polish_1f(max_passes: int = 5) -> None:
            nonlocal swaps_1f
            for _ in range(max_passes):
                improved = False
                excess_order = sorted(
                    (
                        (benefit if sel[f] < 0 else col_cost[sel[f]] - min_cost[f], flight_ids[f], f)
                        for f in active_flights
                        if sel[f] < 0 or col_cost[sel[f]] - min_cost[f] > 1e-9
                    ),
                    reverse=True,
                )
                for _ex, _fid, f_idx in excess_order:
                    if deadline is not None and time.perf_counter() >= deadline:
                        return
                    old_c = _remove(f_idx)
                    old_cost = benefit if old_c < 0 else col_cost[old_c]
                    picked = old_c
                    for cand in best_cols[f_idx]:
                        if col_cost[cand] >= old_cost - 1e-9:
                            break
                        if all(loads[r] + 1 <= rem_cap[r] for r in col_rows[cand]):
                            picked = cand
                            break
                    if picked >= 0:
                        _place(f_idx, picked)
                    if picked != old_c:
                        swaps_1f += 1
                        improved = True
                if not improved:
                    break

        def _polish_2f() -> None:
            nonlocal swaps_2f
            excess_order = sorted(
                (
                    (benefit if sel[f] < 0 else col_cost[sel[f]] - min_cost[f], flight_ids[f], f)
                    for f in active_flights
                    if sel[f] < 0 or col_cost[sel[f]] - min_cost[f] > 1e-9
                ),
                reverse=True,
            )
            for _ex, _fid, f_idx in excess_order:
                if deadline is not None and time.perf_counter() >= deadline:
                    return
                old_f = _remove(f_idx)
                old_cost_f = benefit if old_f < 0 else col_cost[old_f]
                # Prefer LP-supported cheaper columns plus top overall pool columns.
                seen_c: set[int] = set()
                want_cands: list[int] = []
                for c in sorted(
                    (c for c in supp_cols[f_idx] if col_cost[c] < old_cost_f - 1e-9),
                    key=lambda c: col_cost[c],
                ):
                    seen_c.add(c)
                    want_cands.append(c)
                    if len(want_cands) >= 6:
                        break
                for c in best_cols[f_idx]:
                    if col_cost[c] >= old_cost_f - 1e-9:
                        break
                    if c not in seen_c:
                        seen_c.add(c)
                        want_cands.append(c)
                        if len(want_cands) >= 8:
                            break

                swapped = False
                for c_want in want_cands:
                    sat_rows = [r for r in col_rows[c_want] if loads[r] >= rem_cap[r]]
                    if not sat_rows:
                        _place(f_idx, c_want)
                        swaps_2f += 1
                        swapped = True
                        break
                    common = set(holders[sat_rows[0]])
                    for r in sat_rows[1:]:
                        common &= holders[r]
                        if not common:
                            break
                    if not common:
                        continue
                    for g_idx in sorted(common):
                        if deadline is not None and time.perf_counter() >= deadline:
                            break
                        old_g = _remove(g_idx)
                        if old_g < 0:
                            continue
                        if not all(loads[r] + 1 <= rem_cap[r] for r in col_rows[c_want]):
                            _place(g_idx, old_g)
                            continue
                        _place(f_idx, c_want)
                        budget = old_cost_f + col_cost[old_g] - col_cost[c_want] - 1e-9
                        rep_g = -1
                        for c_g in best_cols[g_idx]:
                            if col_cost[c_g] >= budget:
                                break
                            if all(loads[r] + 1 <= rem_cap[r] for r in col_rows[c_g]):
                                rep_g = c_g
                                break
                        if rep_g >= 0:
                            _place(g_idx, rep_g)
                            swaps_2f += 1
                            swapped = True
                            break
                        _remove(f_idx)
                        _place(g_idx, old_g)
                    if swapped:
                        break
                if not swapped and old_f >= 0:
                    _place(f_idx, old_f)

        _polish_1f(max_passes=5)
        _polish_2f()
        _polish_1f(max_passes=3)
        final_obj = math.fsum(objectives[c] for c in sel if c >= 0)
        return final_obj, sel, swaps_1f, swaps_2f

    # Polish the top-3 distinct trial schedules and keep the overall winner.
    top_trials = sorted(candidates.values(), key=lambda item: -item[0])[:3]
    best_obj = -math.inf
    best_sel: list[int] = [-1] * n_flights
    best_sig: tuple[tuple[object, ...], ...] | None = None
    best_swaps_1f = 0
    best_swaps_2f = 0
    for _trial_obj, trial_sel in top_trials:
        if best_sig is not None and deadline is not None and time.perf_counter() >= deadline:
            break
        p_obj, p_sel, s1, s2 = _polish_schedule(trial_sel)
        sig = tuple(
            _column_sort_key(columns[p_sel[f]])
            for f in range(n_flights)
            if p_sel[f] >= 0
        )
        if p_obj > best_obj + 1e-9 or (
            abs(p_obj - best_obj) <= 1e-9 and (best_sig is None or sig < best_sig)
        ):
            best_obj = p_obj
            best_sel = p_sel
            best_sig = sig
            best_swaps_1f = s1
            best_swaps_2f = s2

    result = {
        flight_ids[f]: columns[best_sel[f]]
        for f in range(n_flights)
        if best_sel[f] >= 0
    }
    if not master.is_claim_feasible(result):
        raise RuntimeError("bc_round_heuristic produced a row-infeasible selection")
    served = len(result)
    best_cost = n_flights * benefit - master.objective_of(result)
    master.last_bc_round_stats = {
        "mode": "bc",
        "best_cost": best_cost,
        "best_objective": master.objective_of(result),
        "served": served,
        "n_trials": n_trials,
        "swaps_1f": best_swaps_1f,
        "swaps_2f": best_swaps_2f,
        "wall_s": time.perf_counter() - started,
    }
    return result
