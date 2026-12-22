"""Standardized optimality-gap formulas for DRIFT column generation.

The canonical primary gap is the ``M``-invariant cost-normalized gap
(``gap_metric="cost"``). Balakrishnan & Chandran (2010) equations (10) and (11)
on the ``M``-included maximize objective are computed alongside it as secondary
``*_revenue`` diagnostics (and remain selectable via ``gap_metric="revenue"``).
"""

from __future__ import annotations

import math

VALID_GAP_METRICS = frozenset({"cost", "revenue"})


def relative_cost_gap(cost_upper_bound: float, cost_lower_bound: float) -> float:
    """Return the canonical ``M``-invariant relative gap in transformed cost units.

    For fully served schedules, ``N * M`` subtracts out of both arguments so the
    gap reflects the fraction of total delay cost that could still be saved.

    Parameters
    ------------
    - cost_upper_bound (float): feasible or LP transformed cost (``N * M - revenue``).
    - cost_lower_bound (float): certified lower bound on transformed cost.

    Return
    --------
    - gap (float): ``max(0, UB - LB) / max(1, |UB|)``, or ``math.inf`` if non-finite.
    """

    if not math.isfinite(cost_upper_bound) or not math.isfinite(cost_lower_bound):
        return math.inf
    return max(0.0, cost_upper_bound - cost_lower_bound) / max(1.0, abs(cost_upper_bound))


def relative_revenue_gap(upper_bound: float, rmp_value: float) -> float:
    """Return Balakrishnan & Chandran's equations (10)/(11) maximize-objective gap.

    Measured as ``(UB - RMP) / |RMP|`` on the maximize objective, whose scale
    includes ``N * M``. Testing numerator closure before dividing preserves ``0.0``
    when a tight bound coincides with a zero-revenue master objective.

    Parameters
    ------------
    - upper_bound (float): certified upper bound in maximize revenue sense.
    - rmp_value (float): primal LP or integer value in maximize revenue sense.

    Return
    --------
    - gap (float): relative revenue gap, or ``math.inf`` when uncertified/singular.
    """

    if not math.isfinite(upper_bound) or not math.isfinite(rmp_value):
        return math.inf
    absolute = max(0.0, upper_bound - rmp_value)
    if absolute <= 0.0:
        return 0.0
    denominator = abs(rmp_value)
    if denominator <= 0.0:
        return math.inf
    return absolute / denominator


def select_gap(cost_gap: float, revenue_gap: float, gap_metric: str = "cost") -> float:
    """Select the primary reported/gating gap from cost and revenue scales.

    Parameters
    ------------
    - cost_gap (float): cost-normalized gap (``gap_metric="cost"``).
    - revenue_gap (float): revenue-scale B&C gap (``gap_metric="revenue"``).
    - gap_metric (str): ``"cost"`` (default) or ``"revenue"``.

    Return
    --------
    - selected (float): the gap corresponding to ``gap_metric``.
    """

    if gap_metric == "cost":
        return cost_gap
    if gap_metric == "revenue":
        return revenue_gap
    raise ValueError(f"gap_metric must be 'cost' or 'revenue', got {gap_metric!r}")


def native_backend_ip_gap(
    ip_gap: float,
    incumbent_cost: float | None,
    total_benefit: float,
) -> float:
    """Convert a user-facing ``ip_gap`` tolerance to backend relative ``MIPGap``.

    Gurobi and HiGHS measure relative MIP gap against the maximize objective,
    whose magnitude is dominated by ``total_benefit = N * M``. When
    ``incumbent_cost`` is unknown (``None``), ``1.0`` provides a conservative
    absolute-revenue tolerance.

    Parameters
    ------------
    - ip_gap (float): user-facing relative tolerance.
    - incumbent_cost (float | None): current incumbent cost, or ``None`` at setup.
    - total_benefit (float): ``N * M`` maximize-revenue scale.

    Return
    --------
    - backend_gap (float): relative ``MIPGap`` for Gurobi / HiGHS.
    """

    scale = 1.0 if incumbent_cost is None else max(float(incumbent_cost), 1.0)
    return float(ip_gap) * scale / max(1.0, float(total_benefit))


def lp_gap_stats(
    upper_bound: float,
    lp_objective: float | None,
    total_benefit: float,
    *,
    gap_metric: str = "cost",
    certified: bool = True,
) -> dict[str, float]:
    """Compute standardized LP gap fields on both cost and revenue scales.

    Parameters
    ------------
    - upper_bound (float): certified global upper bound in maximize revenue sense.
    - lp_objective (float | None): primal LP objective in maximize revenue sense.
    - total_benefit (float): ``N * M`` benefit scale.
    - gap_metric (str): primary metric selector (``"cost"`` default or ``"revenue"``).
    - certified (bool): whether ``upper_bound`` is a certified pricing bound.

    Return
    --------
    - stats (dict[str, float]): ``lp_gap``, ``lp_gap_cost``, and ``lp_gap_revenue``.
    """

    if (
        not certified
        or lp_objective is None
        or not math.isfinite(lp_objective)
        or not math.isfinite(upper_bound)
    ):
        return {
            "lp_gap": math.inf,
            "lp_gap_cost": math.inf,
            "lp_gap_revenue": math.inf,
        }
    eff_ub = max(lp_objective, upper_bound)
    cost_ub = total_benefit - lp_objective
    cost_lb = total_benefit - eff_ub
    cost_gap = relative_cost_gap(cost_ub, cost_lb)
    revenue_gap = relative_revenue_gap(eff_ub, lp_objective)
    return {
        "lp_gap": select_gap(cost_gap, revenue_gap, gap_metric),
        "lp_gap_cost": cost_gap,
        "lp_gap_revenue": revenue_gap,
    }


def restricted_ip_gap_stats(
    ip_upper_bound: float | None,
    ip_objective: float | None,
    total_benefit: float,
    *,
    gap_metric: str = "cost",
) -> dict[str, float | None]:
    """Compute standardized restricted-pool MIP gap fields.

    Parameters
    ------------
    - ip_upper_bound (float | None): pool-restricted MIP upper bound (revenue sense).
    - ip_objective (float | None): pool-restricted integer objective (revenue sense).
    - total_benefit (float): ``N * M`` benefit scale.
    - gap_metric (str): primary metric selector (``"cost"`` default or ``"revenue"``).

    Return
    --------
    - stats (dict[str, float | None]): ``restricted_ip_gap`` and both scale variants.
    """

    if (
        ip_upper_bound is None
        or ip_objective is None
        or not math.isfinite(ip_upper_bound)
        or not math.isfinite(ip_objective)
    ):
        return {
            "restricted_ip_gap": None,
            "restricted_ip_gap_cost": None,
            "restricted_ip_gap_revenue": None,
        }
    eff_ub = max(ip_objective, ip_upper_bound)
    cost_gap = relative_cost_gap(total_benefit - ip_objective, total_benefit - eff_ub)
    revenue_gap = relative_revenue_gap(eff_ub, ip_objective)
    return {
        "restricted_ip_gap": select_gap(cost_gap, revenue_gap, gap_metric),
        "restricted_ip_gap_cost": cost_gap,
        "restricted_ip_gap_revenue": revenue_gap,
    }


def integer_gap_stats(
    upper_bound: float,
    objective: float,
    total_benefit: float,
    *,
    gap_metric: str = "cost",
    ip_gap_threshold: float = 1e-3,
    certified: bool = True,
) -> dict[str, float | bool]:
    """Compute global certificate gap fields for a returned integer schedule.

    Parameters
    ------------
    - upper_bound (float): certified global upper bound in maximize revenue sense.
    - objective (float): returned integer schedule objective in maximize revenue sense.
    - total_benefit (float): ``N * M`` benefit scale.
    - gap_metric (str): primary metric selector (``"cost"`` default or ``"revenue"``).
    - ip_gap_threshold (float): tolerance checked for ``ip_gap_met``.
    - certified (bool): whether ``upper_bound`` is a certified global bound.

    Return
    --------
    - stats (dict[str, float | bool]): global and ``ip_gap*`` fields plus ``ip_gap_met``.
    """

    if not certified:
        cost_gap = math.inf
        revenue_gap = math.inf
        gap = math.inf
    else:
        cost_gap = relative_cost_gap(total_benefit - objective, total_benefit - upper_bound)
        revenue_gap = relative_revenue_gap(upper_bound, objective)
        gap = select_gap(cost_gap, revenue_gap, gap_metric)
    return {
        "global_integer_gap": gap,
        "global_integer_gap_cost": cost_gap,
        "global_integer_gap_revenue": revenue_gap,
        "ip_gap": gap,
        "ip_gap_cost": cost_gap,
        "ip_gap_revenue": revenue_gap,
        "ip_gap_met": gap <= ip_gap_threshold,
    }


def certified_schedule_gap_stats(
    schedule_cost: float,
    global_cost_lower_bound: float,
    *,
    n_flights: int,
    benefit: float = 10_000.0,
    gap_metric: str = "cost",
    ip_gap_threshold: float = 1e-3,
) -> dict[str, float | bool]:
    """Evaluate a schedule cost against an external certified cost lower bound.

    Useful for comparing uncertified or dual-free runs (such as ``dr_spatial``)
    on the same standardized cost-normalized ruler as LP-certified runs.

    Parameters
    ------------
    - schedule_cost (float): feasible schedule cost (``N * M - revenue``).
    - global_cost_lower_bound (float): externally certified cost lower bound.
    - n_flights (int): number of flights in the cohort.
    - benefit (float): per-flight benefit constant ``M`` (default ``10_000.0``).
    - gap_metric (str): primary metric selector (``"cost"`` default or ``"revenue"``).
    - ip_gap_threshold (float): tolerance checked for ``ip_gap_met``.

    Return
    --------
    - stats (dict[str, float | bool]): global integer gap stats from :func:`integer_gap_stats`.
    """

    total_benefit = float(n_flights) * float(benefit)
    objective = total_benefit - float(schedule_cost)
    upper_bound = total_benefit - float(global_cost_lower_bound)
    return integer_gap_stats(
        upper_bound,
        objective,
        total_benefit,
        gap_metric=gap_metric,
        ip_gap_threshold=ip_gap_threshold,
        certified=math.isfinite(global_cost_lower_bound),
    )
