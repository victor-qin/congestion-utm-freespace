"""Restricted master problem and LP/MIP backend adapters.

The mathematical model is expressed in maximize sense throughout this module:
each trajectory has value ``M - delay_s`` and every flight/capacity constraint is
an upper-bound row.  SciPy/HiGHS minimizes, so only that adapter negates the
objective and returned inequality marginals.
"""

from __future__ import annotations

import math
import operator
import os
import sys
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numba import njit
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csc_matrix, csr_matrix, diags, vstack

from .gaps import native_backend_ip_gap
from .network import RowIndex, RowKey
from .params import ColGenParams
from .translate import Column


class BackendTimeout(TimeoutError):
    """Raised when an LP backend reaches the caller-provided solve budget."""


@dataclass(frozen=True, slots=True)
class BackendLpResult:
    """One backend-independent LP result, in maximize sense."""

    objective: float
    flight_duals: dict[int, float]
    row_duals: dict[RowKey, float]
    x: np.ndarray


# `GurobiBackend.select_min_norm_duals` reads the optimal dual face off the LP's own primal
# solution: a column with `x > tol` is in its support, a row with `slack > tol` is slack.
# Wide on purpose. Barrier leaves noise up to ~1e-6 on x and up to ~1e-4 on the slack of
# rows that are really tight (1e-6 made 2 of 7 captured masters infeasible), while real
# support values and slacks on the captured masters sit at >= 1e-2. A value it misreads as
# zero only drops a condition, widening the set the selection searches; see the next constant.
_SUPPORT_TOL = 1e-3
# A widened set can admit a non-optimal dual, so a min-norm selection whose `b^T y` exceeds
# `z*` by more than this, relative to `max(1, |z*|)`, is rejected. The captured masters land
# within 1e-6 absolute of the exact optimum.
_MIN_NORM_DUAL_REL_TOL = 1e-7


@dataclass(frozen=True, slots=True)
class BackendDualSelection:
    """Outcome of re-selecting the master's duals among its optimal ones by a rule.

    Attributes
    ------------
    - status (str): the second solve's Gurobi status name; the duals are set only when it is
      ``"OPTIMAL"``.
    - dual_objective (float): ``b^T y`` of the selected duals (``nan`` when not selected).
    - flight_duals (dict[int, float] | None): selected ``pi_f``, by flight.
    - row_duals (dict[RowKey, float] | None): selected ``mu_r``, by materialized row.
    """

    status: str
    dual_objective: float = math.nan
    flight_duals: dict[int, float] | None = None
    row_duals: dict[RowKey, float] | None = None


@dataclass(frozen=True, slots=True)
class BackendIpResult:
    """One backend-independent integer result, in maximize sense.

    ``upper_bound`` is the backend's bound on the current restricted master;
    positive infinity means that a limited solve supplied no usable bound.
    """

    objective: float
    x: np.ndarray
    upper_bound: float = math.inf
    status: str = "unknown"
    optimal: bool = False

@runtime_checkable
class LpBackend(Protocol):
    """Small incremental seam used by :class:`RestrictedMaster`.

    Backends own flight rows from construction time.  Capacity rows are added
    lazily, and ``column_rows`` contains only the already-materialized rows that
    a newly added column claims.
    """

    name: str
    flight_ids: tuple[int, ...]
    time_limit_s: float
    # Both are RE-SET by the caller between construction and the final IP, so they are part
    # of the contract, not constructor trivia. `ip_gap` must be re-settable because the
    # solver re-scales the MIP tolerance against the incumbent's cost, and `create_backend`
    # can only assume the worst case (cost -> 0), ~n*M times too tight once a real incumbent
    # exists. Declared here so a new backend satisfying only this Protocol cannot silently
    # lack the attribute.
    ip_gap: float

    def add_column(
        self,
        objective: float,
        flight_id: int,
        column_rows: Sequence[RowKey],
    ) -> None: ...

    def add_row(
        self,
        row: RowKey,
        rhs: float,
        column_indices: Sequence[int],
    ) -> None: ...

    def solve_lp(self) -> BackendLpResult: ...

    def solve_ip(
        self,
        warm_start: np.ndarray | None = None,
        *,
        lexicographic: bool = False,
    ) -> BackendIpResult: ...


def _env_int(name: str, default: int) -> int:
    """``int(os.environ[name])``, but failing with a message that names the variable.

    A bare ``int('')`` raises ``invalid literal for int() with base 10: ''``, which names
    neither the variable nor the fix.  These three knobs are set by analysis scripts and
    shell wrappers rather than by code, so a typo in an export is the expected way to reach
    this, and the traceback is the only place it can be diagnosed.
    """

    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(
            f"{name} must be an integer, got {raw!r} (unset it to use the default {default})"
        ) from exc


# Fastest master-LP thread counts measured (barrier replay of one run's LPs, rounds 2-21): 12 on
# the Mac (Apple silicon; 16 and 20 are ~1.2x slower), 32 on a 48-core SuperCloud node (24-48
# within 5%; 64 and 96, i.e. hyperthreads, 1.1-1.2x slower). 32 is also Gurobi's own ceiling.
_GUROBI_THREAD_CAP = 12 if sys.platform == "darwin" else 32
# Fewer cores than this run ONE thread: exactly 2 threads makes the IP reproducibly ~10% worse.
_MIN_THREADED_CORES = 4
_SYSFS_CPU = Path("/sys/devices/system/cpu")


def _available_cores() -> int:
    """Physical cores this process may run on: its affinity mask (a Slurm job's grant), not the node.

    Counts cores, not hyperthreads, because a second thread per core slowed the barrier on
    SuperCloud. ``os.cpu_count()`` would count the whole node, so a 4-core job on a 48-core
    node would oversubscribe its grant -- which is exactly what Gurobi's own ``Threads=0``
    does (32 threads on a 4-core job ran the largest LP 4.4x slower).
    """

    try:
        allowed = os.sched_getaffinity(0)
    except AttributeError:  # macOS: no affinity API, and Apple silicon has no hyperthreads
        return os.cpu_count() or 1
    cores = set()
    for cpu in allowed:
        topology = _SYSFS_CPU / f"cpu{cpu}" / "topology"
        try:
            cores.add(((topology / "physical_package_id").read_text().strip(),
                       (topology / "core_id").read_text().strip()))
        except OSError:  # no topology exposed (some containers): count logical CPUs
            return len(allowed)
    return len(cores) or 1


def gurobi_threads() -> int:
    """``Threads`` for the master's Gurobi model: this process's cores, capped at the fastest count.

    The cap is per platform (see ``_GUROBI_THREAD_CAP``); fewer than ``_MIN_THREADED_CORES``
    cores run one thread. ``COLGEN_GUROBI_THREADS`` overrides it (0 = Gurobi's own count,
    which ignores a Slurm grant). Pricing never runs during a Gurobi solve, so the threads
    do not compete with the pricing pool.

    Reported in ``stats`` because it is answer-affecting and comes from an environment
    variable or the machine, neither of which a run otherwise writes down, so an archived run
    that omits it cannot be compared with one that ran at a different count.
    """

    cores = _available_cores()
    default = min(cores, _GUROBI_THREAD_CAP) if cores >= _MIN_THREADED_CORES else 1
    return _env_int("COLGEN_GUROBI_THREADS", default)


def gurobi_final_ip_threads() -> int:
    """``Threads`` for the final integer MIP after pricing workers have closed.

    Reads ``COLGEN_FINAL_IP_THREADS`` when set, otherwise falls back to
    :func:`gurobi_threads` so local shared runs and default SuperCloud runs stay unchanged.
    """

    return _env_int("COLGEN_FINAL_IP_THREADS", gurobi_threads())


def gurobi_lp_method() -> tuple[int, int]:
    """``(Method, Crossover)`` for the master LP, barrier without crossover by default.

    The master is a cap-1 set-packing LP, so it is severely degenerate and its optimal DUAL
    set is a polyhedron rather than a point. Simplex stops at an arbitrary extreme vertex of
    that set -- sparse, most rows priced at zero -- so pricing chases whatever corner the
    pivot rule landed on and its target moves each iteration. Barrier without crossover stops
    near the analytic centre instead, which spreads price across the rows actually competing
    and varies CONTINUOUSLY with the column pool, so each round's columns stay relevant to the
    next. ``COLGEN_GUROBI_LP_METHOD=-1`` restores simplex; both values are reported in
    ``stats`` so archived runs on different dual regimes can be told apart.

    Correctness is untouched: the Lagrangian bound ``z + sum_f max(0, rc_f)`` is valid for
    ANY optimal dual vector, so this changes the convergence rate, not validity.

    One risk is untested rather than cleared: barrier without crossover returns a non-basic
    primal -- fractional almost everywhere -- and ``round_heuristic`` rounds exactly that. In
    every run measured so far the rounding heuristic never beat the A* incumbent under either
    regime, so the risk was never exercised. On an instance where it actually contributes,
    watch ``heuristic_objective``, not only the final number.
    """

    return (
        _env_int("COLGEN_GUROBI_LP_METHOD", 2),
        _env_int("COLGEN_GUROBI_CROSSOVER", 0),
    )


def _flight_tuple(flight_ids: Iterable[int]) -> tuple[int, ...]:
    """Normalize an iterable of flight ids to a unique int tuple, raising on non-int/dupes."""
    normalized: list[int] = []
    for flight_id in flight_ids:
        try:
            normalized.append(operator.index(flight_id))
        except TypeError as exc:
            raise TypeError("flight ids must be integers") from exc
    if len(normalized) != len(set(normalized)):
        raise ValueError("flight ids must be unique")
    return tuple(normalized)


def _validate_column_indices(indices: Sequence[int], n_columns: int) -> tuple[int, ...]:
    """Normalize column indices to a unique int tuple, raising if any is out of range."""
    normalized: list[int] = []
    for index in indices:
        try:
            value = operator.index(index)
        except TypeError as exc:
            raise TypeError("column indices must be integers") from exc
        if not 0 <= value < n_columns:
            raise IndexError(f"column index {value} is outside [0, {n_columns})")
        normalized.append(value)
    if len(normalized) != len(set(normalized)):
        raise AssertionError("capacity-row coefficients must be in {0, 1}")
    return tuple(normalized)


class HighsBackend:
    """Cold-rebuild SciPy/HiGHS LP and MIP backend.

    SciPy exposes HiGHS in minimization sense.  We pass ``-rho`` and negate
    ``ineqlin.marginals`` exactly once here, so callers see maximize objectives
    and non-negative duals for upper-bound rows.
    """

    name = "highs"

    def __init__(
        self,
        flight_ids: Iterable[int],
        *,
        ip_gap: float = 1e-3,
        time_limit_s: float = 120.0,
        seed: int = 0,
    ) -> None:
        """Build an empty HiGHS LP/MIP backend that owns the given flight rows.

        Parameters
        ------------
        - flight_ids (Iterable[int]): flights whose ``<= 1`` rows the backend owns from
          construction; must be unique.
        - ip_gap (float): relative MIP gap passed to HiGHS in :meth:`solve_ip`.
        - time_limit_s (float): per-solve wall budget handed to HiGHS.
        - seed (int): retained for the deterministic-backend contract; HiGHS exposes no seed.

        Return
        --------
        - output (None): initializes empty column and row stores.
        """
        self.flight_ids = _flight_tuple(flight_ids)
        self._flight_pos = {flight_id: i for i, flight_id in enumerate(self.flight_ids)}
        self._objectives: list[float] = []
        self._column_flights: list[int] = []
        self._rows: list[RowKey] = []
        self._row_rhs: dict[RowKey, float] = {}
        self._row_columns: dict[RowKey, set[int]] = {}
        self.ip_gap = float(ip_gap)
        self.time_limit_s = float(time_limit_s)
        # Retained as part of the common deterministic-backend contract.  The
        # scipy.optimize wrappers currently expose no HiGHS random-seed option.
        self.seed = operator.index(seed)
        # ALWAYS EMPTY here, and that is a property of the wrapper rather than a gap worth
        # filling: `scipy.optimize.milp` exposes no callback, so HiGHS's incumbent
        # trajectory is unreachable without dropping to `highspy`.  Declared so callers can
        # read the field unconditionally instead of branching on backend name.
        self.last_ip_trajectory: tuple[tuple[float, float, float], ...] = ()

    def add_column(
        self,
        objective: float,
        flight_id: int,
        column_rows: Sequence[RowKey],
    ) -> None:
        """Register one trajectory column claiming ``column_rows`` for ``flight_id``.

        Parameters
        ------------
        - objective (float): the column's maximize-sense value ``M - delay_s`` (finite).
        - flight_id (int): the owning flight; must be one of this backend's flights.
        - column_rows (Sequence[RowKey]): already-materialized capacity rows the column
          claims (coefficient 1; must be unique and previously added via :meth:`add_row`).

        Return
        --------
        - output (None): appends the column and records it against each claimed row.
        """
        if flight_id not in self._flight_pos:
            raise KeyError(f"unknown flight id {flight_id}")
        value = float(objective)
        if not math.isfinite(value):
            raise ValueError("column objective must be finite")
        if len(column_rows) != len(set(column_rows)):
            raise AssertionError("capacity-row coefficients must be in {0, 1}")
        unknown = [row for row in column_rows if row not in self._row_rhs]
        if unknown:
            raise KeyError(f"column references unmaterialized rows: {unknown[:3]!r}")
        self._add_column_trusted(value, flight_id, column_rows)

    def _add_column_trusted(
        self,
        objective: float,
        flight_id: int,
        column_rows: Sequence[RowKey],
    ) -> None:
        """Register one pre-validated column claiming materialized ``column_rows``."""
        index = len(self._objectives)
        self._objectives.append(float(objective))
        self._column_flights.append(flight_id)
        for row in column_rows:
            self._row_columns[row].add(index)

    def add_row(
        self,
        row: RowKey,
        rhs: float,
        column_indices: Sequence[int],
    ) -> None:
        """Materialize one capacity row ``row <= rhs`` claimed by ``column_indices``.

        Parameters
        ------------
        - row (RowKey): the capacity row's key; must not already be materialized.
        - rhs (float): the row's capacity (finite and non-negative).
        - column_indices (Sequence[int]): dense indices of the columns claiming this row
          (unique, each in ``[0, n_columns)``).

        Return
        --------
        - output (None): records the row and the columns that claim it.
        """
        if row in self._row_rhs:
            raise ValueError(f"capacity row {row!r} is already materialized")
        bound = float(rhs)
        if not math.isfinite(bound) or bound < 0.0:
            raise ValueError("capacity-row rhs must be finite and non-negative")
        indices = _validate_column_indices(column_indices, len(self._objectives))
        self._rows.append(row)
        self._row_rhs[row] = bound
        self._row_columns[row] = set(indices)

    def _matrix(self) -> tuple[csc_matrix, np.ndarray]:
        """Assemble the sparse constraint matrix and rhs (flight rows then capacity rows).

        Parameters
        ------------
        - none: reads ``flight_ids`` / ``_objectives`` / ``_column_flights`` / ``_rows`` /
          ``_row_columns`` / ``_row_rhs`` / ``_flight_pos``.

        Return
        --------
        - output (tuple[csc_matrix, np.ndarray]): the constraint matrix (flight rows then
          capacity rows) and the rhs vector.
        """
        n_flights = len(self.flight_ids)
        n_columns = len(self._objectives)
        row_indices: list[int] = []
        column_indices: list[int] = []

        for column, flight_id in enumerate(self._column_flights):
            row_indices.append(self._flight_pos[flight_id])
            column_indices.append(column)
        for offset, row in enumerate(self._rows, start=n_flights):
            for column in sorted(self._row_columns[row]):
                row_indices.append(offset)
                column_indices.append(column)

        data = np.ones(len(row_indices), dtype=float)
        matrix = csc_matrix(
            (data, (row_indices, column_indices)),
            shape=(n_flights + len(self._rows), n_columns),
        )
        rhs = np.array(
            [1.0] * n_flights + [self._row_rhs[row] for row in self._rows],
            dtype=float,
        )
        return matrix, rhs

    def solve_lp(self) -> BackendLpResult:
        """Solve the LP relaxation and return maximize-sense duals/values (empty pool -> zeros)."""
        if not self._objectives:
            return BackendLpResult(
                0.0,
                {flight_id: 0.0 for flight_id in self.flight_ids},
                {row: 0.0 for row in self._rows},
                np.empty(0, dtype=float),
            )
        matrix, rhs = self._matrix()
        result = linprog(
            c=-np.asarray(self._objectives, dtype=float),
            A_ub=matrix,
            b_ub=rhs,
            # The per-flight row already implies x <= 1.  Repeating that as a
            # variable bound lets its marginal absorb the flight-row dual and
            # corrupts pricing's pi_f.
            bounds=(0.0, None),
            method="highs",
            options={"presolve": True, "time_limit": self.time_limit_s},
        )
        if result.status == 1:
            raise BackendTimeout(f"HiGHS LP reached its limit: {result.message}")
        if not result.success or result.x is None or result.fun is None:
            raise RuntimeError(f"HiGHS LP failed (status {result.status}): {result.message}")

        # Marginals are d(min objective)/d(rhs), hence non-positive for the
        # min/<= formulation.  Negation restores the reference max-sense dual.
        maximize_duals = -np.asarray(result.ineqlin.marginals, dtype=float)
        n_flights = len(self.flight_ids)
        flight_duals = {
            flight_id: float(maximize_duals[index])
            for index, flight_id in enumerate(self.flight_ids)
        }
        row_duals = {
            row: float(maximize_duals[n_flights + index]) for index, row in enumerate(self._rows)
        }
        x = np.clip(np.asarray(result.x, dtype=float), 0.0, 1.0)
        return BackendLpResult(float(-result.fun), flight_duals, row_duals, x)

    def solve_ip(
        self,
        warm_start: np.ndarray | None = None,
        *,
        lexicographic: bool = False,
    ) -> BackendIpResult:
        """Solve the binary MIP cold (SciPy/HiGHS has no MIP start) and return the incumbent.

        Parameters
        ------------
        - warm_start (np.ndarray | None): validated for shape only in standard mode; in
          ``lexicographic=True`` mode, a feasible full-coverage warm start skips Phase 1.
        - lexicographic (bool): if True, first maximize served positive-objective flights,
          then maximize welfare subject to that cardinality floor.

        Return
        --------
        - output (BackendIpResult): the integer incumbent, bound, and status in maximize
          sense; the all-zero solution with an ``inf`` bound when a tight cap yields no
          incumbent.
        """
        # scipy.optimize.milp deliberately has no incumbent parameter.  Validate
        # shape for a common backend contract, then run cold.
        if warm_start is not None and np.asarray(warm_start).shape != (len(self._objectives),):
            raise ValueError("MIP warm start has the wrong number of columns")
        if not self._objectives:
            return BackendIpResult(0.0, np.empty(0, dtype=float), 0.0, "optimal", True)
        if lexicographic:
            return self._solve_ip_lexicographic(warm_start)

        matrix, rhs = self._matrix()
        constraint = LinearConstraint(matrix, -np.inf, rhs)
        result = milp(
            c=-np.asarray(self._objectives, dtype=float),
            integrality=np.ones(len(self._objectives), dtype=np.uint8),
            bounds=Bounds(0.0, 1.0),
            constraints=constraint,
            options={
                "disp": False,
                "presolve": True,
                "mip_rel_gap": self.ip_gap,
                "time_limit": self.time_limit_s,
            },
        )
        if result.x is None and result.status == 1:
            # The binary RMP always has the all-zero solution.  HiGHS may hit
            # an extremely tight time cap before publishing even that trivial
            # incumbent; return it explicitly so RestrictedMaster can retain
            # its independently validated rounding incumbent.
            return BackendIpResult(
                0.0,
                np.zeros(len(self._objectives), dtype=float),
                math.inf,
                "time_limit_no_incumbent",
                False,
            )
        if result.x is None or not np.all(np.isfinite(result.x)):
            raise RuntimeError(f"HiGHS MIP failed (status {result.status}): {result.message}")
        x = np.rint(np.clip(np.asarray(result.x, dtype=float), 0.0, 1.0))
        objective = float(np.dot(np.asarray(self._objectives, dtype=float), x))
        optimal = bool(result.success and result.status == 0)
        raw_bound = getattr(result, "mip_dual_bound", None)
        bound = -float(raw_bound) if raw_bound is not None else math.inf
        if not math.isfinite(bound):
            bound = objective if optimal else math.inf
        bound = max(objective, bound)
        status = "optimal" if optimal else f"status_{result.status}"
        return BackendIpResult(objective, x, bound, status, optimal)

    def _solve_ip_lexicographic(self, warm_start: np.ndarray | None) -> BackendIpResult:
        """Solve two-phase max-cardinality then max-welfare MIP using SciPy/HiGHS.

        Parameters
        ------------
        - warm_start (np.ndarray | None): optional binary vector checked for feasibility.

        Return
        --------
        - output (BackendIpResult): incumbent, globally valid upper bound, status, and optimality.
        """
        obj_arr = np.asarray(self._objectives, dtype=float)
        pos_mask = obj_arr > 0.0
        pos_indices = np.flatnonzero(pos_mask)
        if pos_indices.size == 0:
            return BackendIpResult(0.0, np.zeros(obj_arr.size, dtype=float), 0.0, "optimal", True)

        matrix, rhs = self._matrix()
        n_usable_flights = len({self._column_flights[int(i)] for i in pos_indices.tolist()})
        started = time.perf_counter()
        ws: np.ndarray | None = None
        k_warm = -1
        if warm_start is not None:
            cand_ws = np.rint(np.clip(np.asarray(warm_start, dtype=float), 0.0, 1.0))
            if np.all(matrix @ cand_ws <= rhs + 1e-6):
                ws = cand_ws
                k_warm = int(round(float(ws[pos_mask].sum())))

        if ws is not None and k_warm >= n_usable_flights:
            x1 = ws
            k_star = k_warm
            p1_opt = True
        else:
            p1_limit = max(1e-6, 0.5 * float(self.time_limit_s))
            res1 = milp(
                c=-pos_mask.astype(float),
                integrality=np.ones(obj_arr.size, dtype=np.uint8),
                bounds=Bounds(0.0, 1.0),
                constraints=LinearConstraint(matrix, -np.inf, rhs),
                options={
                    "disp": False,
                    "presolve": True,
                    "mip_rel_gap": 0.0,
                    "time_limit": p1_limit,
                },
            )
            x1_cand = (
                np.rint(np.clip(np.asarray(res1.x, dtype=float), 0.0, 1.0))
                if res1.x is not None and np.all(np.isfinite(res1.x))
                else None
            )
            k_p1 = int(round(float(x1_cand[pos_mask].sum()))) if x1_cand is not None else -1
            if x1_cand is None and ws is None:
                if res1.status == 1:
                    return BackendIpResult(
                        0.0,
                        np.zeros(obj_arr.size, dtype=float),
                        math.inf,
                        "time_limit_no_incumbent",
                        False,
                    )
                raise RuntimeError(f"HiGHS Phase-1 MIP failed (status {res1.status}): {res1.message}")
            if x1_cand is not None and (ws is None or k_p1 >= k_warm):
                x1 = x1_cand
                k_star = k_p1
            else:
                assert ws is not None
                x1 = ws
                k_star = k_warm
            p1_opt = bool((res1.success and res1.status == 0) or k_star >= n_usable_flights)

        rem_p2 = max(1e-6, float(self.time_limit_s) - (time.perf_counter() - started))
        if k_star > 0:
            floor_row = csc_matrix((-pos_mask.astype(float)).reshape(1, -1))
            mat2 = vstack([matrix, floor_row], format="csc")
            rhs2 = np.concatenate([rhs, np.array([-float(k_star)], dtype=float)])
        else:
            mat2 = matrix
            rhs2 = rhs
        res2 = milp(
            c=-obj_arr,
            integrality=np.ones(obj_arr.size, dtype=np.uint8),
            bounds=Bounds(0.0, 1.0),
            constraints=LinearConstraint(mat2, -np.inf, rhs2),
            options={
                "disp": False,
                "presolve": True,
                "mip_rel_gap": self.ip_gap,
                "time_limit": rem_p2,
            },
        )
        if res2.x is not None and np.all(np.isfinite(res2.x)):
            x2 = np.rint(np.clip(np.asarray(res2.x, dtype=float), 0.0, 1.0))
            if int(round(float(x2[pos_mask].sum()))) >= k_star:
                x_best = x2
                p2_opt = bool(res2.success and res2.status == 0)
                raw_b = getattr(res2, "mip_dual_bound", None)
                raw_p2_bound = -float(raw_b) if raw_b is not None else math.inf
                if not math.isfinite(raw_p2_bound):
                    raw_p2_bound = float(np.dot(obj_arr, x_best)) if p2_opt else math.inf
                raw_status = "optimal" if p2_opt else f"status_{res2.status}"
            else:
                x_best = x1
                p2_opt = False
                raw_p2_bound = math.inf
                raw_status = f"status_{res2.status}"
        else:
            x_best = x1
            p2_opt = False
            raw_p2_bound = math.inf
            raw_status = f"status_{res2.status}"

        objective = float(np.dot(obj_arr, x_best))
        max_pos_obj = float(np.max(obj_arr[pos_mask]))
        smaller_card_ub = float(max(0, k_star - 1)) * max_pos_obj
        global_bound = max(objective, raw_p2_bound, smaller_card_ub) if p1_opt else math.inf
        is_opt = bool(p1_opt and p2_opt and smaller_card_ub <= objective + 1e-6)
        status = "optimal" if is_opt else (raw_status if raw_status != "optimal" else "lex_optimal_card")
        return BackendIpResult(objective, x_best, global_bound, status, is_opt)


class _GurobiUnavailable(RuntimeError):
    """Raised only for import, environment, or license failures."""


def _gurobi_module() -> Any:
    """Import the optional solver at the point its first backend needs it."""
    import gurobipy

    return gurobipy


def _gurobi_model(gp: Any, name: str) -> Any:
    """Construct a model in the same default environment as every master solve."""
    return gp.Model(name)


class GurobiBackend:
    """Persistent native-maximize Gurobi backend with a real MIP start."""

    name = "gurobi"

    def __init__(
        self,
        flight_ids: Iterable[int],
        *,
        ip_gap: float = 1e-3,
        time_limit_s: float = 120.0,
        seed: int = 0,
    ) -> None:
        """Build a persistent native-maximize Gurobi model owning the given flight rows.

        Raises :class:`_GurobiUnavailable` if gurobipy is missing or the model/license
        cannot start.

        Parameters
        ------------
        - flight_ids (Iterable[int]): flights whose ``<= 1`` rows the model owns (unique).
        - ip_gap (float): relative MIP gap for :meth:`solve_ip`.
        - time_limit_s (float): per-solve wall budget.
        - seed (int): Gurobi ``Seed``; determinism is also governed by ``Threads`` (see
          :func:`gurobi_threads`).

        Return
        --------
        - output (None): creates the model, flight rows, and empty column/capacity stores.
        """
        self.flight_ids = _flight_tuple(flight_ids)
        self.ip_gap = float(ip_gap)
        self.time_limit_s = float(time_limit_s)
        self.seed = operator.index(seed)
        try:
            gp = _gurobi_module()
        except ImportError as exc:  # pragma: no cover - depends on local optional package
            raise _GurobiUnavailable("gurobipy is not installed") from exc

        self._gp = gp
        try:
            model = _gurobi_model(gp, "colgen-rmp")
        except gp.GurobiError as exc:  # pragma: no cover - depends on local license
            raise _GurobiUnavailable(f"Gurobi could not start: {exc}") from exc
        self._model = model
        # (elapsed_s, incumbent, bound) per MIPSOL, filled by `solve_ip`'s callback.
        self.last_ip_trajectory: tuple[tuple[float, float, float], ...] = ()
        model.Params.OutputFlag = 0
        # A run is reproducible at a fixed `Threads` and `Seed`, but the count itself changes
        # the answer (barrier's interior point and the MIP search both depend on it), so the
        # default depends on the machine and is reported in `stats` as `gurobi_threads`.
        # `COLGEN_GUROBI_THREADS` overrides it; 0 means every core Gurobi can see.
        model.Params.Threads = gurobi_threads()
        model.Params.Seed = self.seed
        model.ModelSense = gp.GRB.MAXIMIZE
        self._flight_rows = {
            flight_id: model.addConstr(gp.LinExpr() <= 1.0, name=f"flight[{flight_id}]")
            for flight_id in self.flight_ids
        }
        self._capacity_rows: dict[RowKey, object] = {}
        self._variables: list[object] = []
        self._objectives: list[float] = []
        self._variable_flights: list[int] = []
        model.update()

    def add_column(
        self,
        objective: float,
        flight_id: int,
        column_rows: Sequence[RowKey],
    ) -> None:
        """Add one trajectory variable claiming ``column_rows`` for ``flight_id``.

        Deliberately does NOT call ``model.update()`` (see :meth:`add_row`).

        Parameters
        ------------
        - objective (float): the column's maximize-sense value ``M - delay_s`` (finite).
        - flight_id (int): the owning flight; must be one of this backend's flights.
        - column_rows (Sequence[RowKey]): already-materialized capacity rows the variable
          claims (coefficient 1; must be unique).

        Return
        --------
        - output (None): appends the variable to the model and the objective store.
        """
        if flight_id not in self._flight_rows:
            raise KeyError(f"unknown flight id {flight_id}")
        value = float(objective)
        if not math.isfinite(value):
            raise ValueError("column objective must be finite")
        if len(column_rows) != len(set(column_rows)):
            raise AssertionError("capacity-row coefficients must be in {0, 1}")
        for row in column_rows:
            if row not in self._capacity_rows:
                raise KeyError(f"column references unmaterialized row {row!r}")
        self._add_column_trusted(value, flight_id, column_rows)

    def _add_column_trusted(
        self,
        objective: float,
        flight_id: int,
        column_rows: Sequence[RowKey],
    ) -> None:
        """Add one pre-validated trajectory variable claiming materialized ``column_rows``."""
        value = float(objective)
        constraints = [self._flight_rows[flight_id]] + [
            self._capacity_rows[row] for row in column_rows
        ]
        coefficients = [1.0] * len(constraints)
        gp_column = self._gp.Column(coefficients, constraints)
        variable = self._model.addVar(
            lb=0.0,
            ub=self._gp.GRB.INFINITY,
            obj=value,
            vtype=self._gp.GRB.CONTINUOUS,
            column=gp_column,
            name=f"route[{len(self._variables)}]",
        )
        self._variables.append(variable)
        self._objectives.append(value)
        self._variable_flights.append(flight_id)

    def add_row(
        self,
        row: RowKey,
        rhs: float,
        column_indices: Sequence[int],
    ) -> None:
        """Add one capacity constraint ``row <= rhs`` over ``column_indices``.

        Deliberately does NOT call ``model.update()``; see the inline note on why per-row
        updates would make materialization quadratic.

        Parameters
        ------------
        - row (RowKey): the row key; must not already be materialized.
        - rhs (float): the row's capacity (finite and non-negative).
        - column_indices (Sequence[int]): dense indices of the claiming variables (unique,
          each in range).

        Return
        --------
        - output (None): adds the constraint to the model.
        """
        if row in self._capacity_rows:
            raise ValueError(f"capacity row {row!r} is already materialized")
        bound = float(rhs)
        if not math.isfinite(bound) or bound < 0.0:
            raise ValueError("capacity-row rhs must be finite and non-negative")
        indices = _validate_column_indices(column_indices, len(self._variables))
        # NO `self._model.update()` here, in either position. `update()` flushes the whole
        # pending-modification queue, so calling it per row makes materialization quadratic
        # in the number of rows instead of flat -- prohibitive for the hundreds of thousands
        # of rows a large IP adds.
        #
        # Safe because Gurobi's lazy update mode (the default since v7) permits referencing
        # objects created since the last update inside EXPRESSIONS, which is all this does --
        # and `add_column` above already relies on exactly that, adding variables with no
        # update at all. Nothing reads a constraint ATTRIBUTE until after `optimize()`, and
        # both `solve_lp` and `solve_ip` call `update()` before optimizing.
        expression = self._gp.quicksum(self._variables[index] for index in indices)
        constraint = self._model.addConstr(
            expression <= bound,
            name=f"capacity[{len(self._capacity_rows)}]",
        )
        self._capacity_rows[row] = constraint

    def solve_lp(self) -> BackendLpResult:
        """Solve the LP relaxation (barrier without crossover by default) and return duals."""
        for variable in self._variables:
            variable.VType = self._gp.GRB.CONTINUOUS
            variable.UB = self._gp.GRB.INFINITY
        self._model.Params.TimeLimit = self.time_limit_s
        # WHICH optimal dual vector the LP returns is answer-affecting, because pricing
        # maximises `(M - d_c) - pi_f - sum_r a_rc mu_r` and the argmax depends on mu. On a
        # degenerate master -- and cap-1 rows plus one-column-per-flight make this one very
        # degenerate -- the optimal dual SET is a polyhedron with many extreme points, all
        # giving the same LP objective and different pricing targets. Simplex returns a
        # vertex, and a different vertex each iteration, so pricing chases a moving target.
        # `Method=2, Crossover=0` stops at the analytic centre instead, which moves
        # continuously with the pool. (HiGHS and Gurobi agree on the LP optimum yet return
        # different dual vertices, one far worse for the downstream schedule.)
        #
        # Correctness is untouched: the Lagrangian bound `z + sum_f max(0, rc_f)` holds for
        # ANY optimal dual, so this changes the convergence rate, not validity. The cost is
        # that an interior primal is fractional almost everywhere, which is what
        # `round_heuristic` rounds -- watch `heuristic_objective`, not just the final number.
        method, crossover = gurobi_lp_method()
        self._model.Params.Method = method
        self._model.Params.Crossover = crossover
        self._model.update()
        self._model.optimize()
        if self._model.Status == self._gp.GRB.TIME_LIMIT:
            raise BackendTimeout("Gurobi LP reached its time limit")
        if self._model.Status != self._gp.GRB.OPTIMAL:
            raise RuntimeError(f"Gurobi LP failed with status {self._model.Status}")
        flight_duals = {
            flight_id: float(constraint.Pi) for flight_id, constraint in self._flight_rows.items()
        }
        row_duals = {row: float(constraint.Pi) for row, constraint in self._capacity_rows.items()}
        x = np.asarray([variable.X for variable in self._variables], dtype=float)
        return BackendLpResult(float(self._model.ObjVal), flight_duals, row_duals, x)

    def _select_duals(self, name: str, configure) -> BackendDualSelection:
        """Re-solve the last LP's dual ``{A^T y >= c, y >= 0}`` under a caller's objective.

        Builds the dual of the live model from ``getA()`` (``y = (pi, mu)``, one variable per
        constraint), lets ``configure`` set its objective, extra rows and algorithm, and reads
        back the duals. Must run before any column or row is added after :meth:`solve_lp`.

        Parameters
        ------------
        - name (str): Gurobi model name of the dual.
        - configure (Callable): ``configure(dual, y, rhs, is_capacity, columns, objective)``
          with the dual model, its ``MVar``, the master's ``b``, a mask of capacity rows over
          ``y``, ``A^T`` (CSR, one row per column) and ``c``.

        Return
        --------
        - output (BackendDualSelection): the selected duals and their ``b^T y``, or only the
          status when the solve was not optimal or Gurobi raised (``"GurobiError <errno>"``).
        """
        gp = self._gp
        model = self._model
        dual = None
        try:
            model.update()
            constraints = model.getConstrs()
            # Rows and columns of `getA()` are constraint and variable `.index`, the same order
            # `getConstrs()` / `getVars()` return.
            matrix = model.getA()
            rhs = np.asarray(model.getAttr("RHS", constraints), dtype=float)
            objective = np.asarray(model.getAttr("Obj", model.getVars()), dtype=float)
            flight_index = np.array(
                [row.index for row in self._flight_rows.values()], dtype=np.int64
            )
            capacity_index = np.array(
                [row.index for row in self._capacity_rows.values()], dtype=np.int64
            )
            is_capacity = np.zeros(len(constraints), dtype=bool)
            is_capacity[capacity_index] = True

            dual = _gurobi_model(gp, name)
            dual.Params.OutputFlag = 0
            dual.Params.Threads = gurobi_threads()
            dual.Params.Seed = self.seed
            dual.Params.TimeLimit = self.time_limit_s
            y = dual.addMVar(len(constraints), lb=0.0)
            columns = matrix.T.tocsr()
            dual.addMConstr(columns, y, gp.GRB.GREATER_EQUAL, objective)
            configure(dual, y, rhs, is_capacity, columns, objective)
            dual.optimize()
            status = next(
                (label for label in dir(gp.GRB.Status)
                 if label.isupper() and getattr(gp.GRB.Status, label) == dual.Status),
                str(dual.Status),
            )
            if dual.Status != gp.GRB.OPTIMAL:
                return BackendDualSelection(status)
            # Barrier without crossover can leave components a hair below their bound.
            values = np.maximum(np.asarray(y.X, dtype=float), 0.0)
        except gp.GurobiError as exc:
            # E.g. out of memory: like a non-optimal status, the caller keeps the LP's duals.
            return BackendDualSelection(f"GurobiError {exc.errno}")
        finally:
            if dual is not None:
                dual.dispose()
        return BackendDualSelection(
            status,
            float(rhs @ values),
            dict(zip(self._flight_rows, values[flight_index].tolist())),
            dict(zip(self._capacity_rows, values[capacity_index].tolist())),
        )

    def select_min_price_duals(self, primal_objective: float) -> BackendDualSelection:
        """Re-select the last LP's duals as the optimal ones with the smallest capacity price.

        Solves ``min sum_r mu_r`` over the master's dual ``{A^T y >= c, y >= 0}``, ``y = (pi,
        mu)``, pinned to optimality by ``b^T y <= z* + 1e-9 max(1, |z*|)``. Capacity rows
        priced at zero in every optimal dual stay at zero; the price the LP can spread between
        a flight row and the rows its columns claim moves onto the flight row. A non-optimal
        status (e.g. a ``z*`` short of the optimum by more than the pin) means the caller
        keeps the LP's duals.

        Dual simplex, NOT the master's barrier: the pin leaves a feasible slab ~1e-9 relative
        thick, below barrier's convergence tolerance, and barrier without crossover returned
        NUMERIC on every round of a full 1,537-flight solve (homogeneous barrier too, on some
        rounds). Dual simplex solves the same captured masters exactly in about one master-LP
        time. It returns a vertex of the minimizers rather than their centre, but the set is
        small: on the round-7 master the minimum prices 371 rows against the LP's 9,976.

        Parameters
        ------------
        - primal_objective (float): ``z*``, the objective of the LP :meth:`solve_lp` just
          solved on this model (the pool and rows must not have changed since).

        Return
        --------
        - output (BackendDualSelection): the selected duals and their ``b^T y``, or only the
          status when the solve was not optimal.
        """
        gp = self._gp
        z = float(primal_objective)
        pin = z + 1e-9 * max(1.0, abs(z))

        def configure(dual, y, rhs, is_capacity, columns, objective):
            dual.Params.Method = 1
            dual.setMObjective(None, is_capacity.astype(float), 0.0, sense=gp.GRB.MINIMIZE)
            dual.addMConstr(rhs.reshape(1, -1), y, gp.GRB.LESS_EQUAL, np.array([pin]))

        return self._select_duals("colgen-min-price-duals", configure)

    def select_min_norm_duals(self, primal_objective: float) -> BackendDualSelection:
        """Re-select the last LP's duals as the optimal ones of smallest capacity-price norm.

        The minimum-norm multiplier (Su et al., Mathematics 14(6):931, 2026): among optimal
        duals, the capacity prices ``mu`` with least ``||mu||_2``; flight duals ``pi`` are
        free. Solves ``min 1/2 ||mu||^2`` over ``{A^T y >= c, y >= 0}`` restricted to the
        optimal face by complementary slackness with the LP's own primal ``x*``: ``(A^T y)_j
        = c_j`` on ``x*``'s support and ``y_i = 0`` on its slack rows. For any optimal ``x*``
        those conditions on a feasible ``y`` ARE dual optimality, so the face is pinned
        without :meth:`select_min_price_duals`' ``b^T y <= z*`` slab, which barrier cannot
        solve. They also fix most of ``y`` at zero: on captured 1,537-flight masters
        (237k-771k rows) barrier solves it in under a second, against 5-23 s per master LP.

        Support and slack are read with :data:`_SUPPORT_TOL`. A selection is rejected
        (status ``"OFF_OPTIMAL_FACE"``) when ``b^T y`` exceeds ``z*`` by more than
        :data:`_MIN_NORM_DUAL_REL_TOL` ``max(1, |z*|)``; like an infeasible restriction, the
        caller then keeps the LP's duals.

        Parameters
        ------------
        - primal_objective (float): ``z*``, the objective of the LP :meth:`solve_lp` just
          solved on this model (the pool and rows must not have changed since).

        Return
        --------
        - output (BackendDualSelection): the selected duals and their ``b^T y``, or only the
          status when the solve was not optimal or left the optimal face.
        """
        gp = self._gp
        model = self._model
        support = np.asarray(model.getAttr("X", model.getVars()), dtype=float) > _SUPPORT_TOL
        slack_rows = np.asarray(model.getAttr("Slack", model.getConstrs()), dtype=float)
        slack_rows = slack_rows > _SUPPORT_TOL

        def configure(dual, y, rhs, is_capacity, columns, objective):
            # Barrier without crossover, like the master LP: the minimizer is unique in mu
            # and need not be a vertex, so crossover would only cost time.
            dual.Params.Method = 2
            dual.Params.Crossover = 0
            y.UB = np.where(slack_rows, 0.0, gp.GRB.INFINITY)
            # With the `>=` rows already present, `<=` on the support makes them equalities.
            dual.addMConstr(columns[support], y, gp.GRB.LESS_EQUAL, objective[support])
            # `setMObjective` reads `x^T Q x`, so the diagonal carries 1/2.
            dual.setMObjective(diags(np.where(is_capacity, 0.5, 0.0)).tocsr(), None, 0.0,
                               sense=gp.GRB.MINIMIZE)

        selection = self._select_duals("colgen-min-norm-duals", configure)
        z = float(primal_objective)
        if (selection.row_duals is not None
                and selection.dual_objective > z + _MIN_NORM_DUAL_REL_TOL * max(1.0, abs(z))):
            return BackendDualSelection("OFF_OPTIMAL_FACE", selection.dual_objective)
        return selection

    def solve_ip(
        self,
        warm_start: np.ndarray | None = None,
        *,
        lexicographic: bool = False,
    ) -> BackendIpResult:
        """Solve the binary MIP with the recorded warm start and return the incumbent.

        Parameters
        ------------
        - warm_start (np.ndarray | None): per-column MIP start; ``None`` leaves starts
          undefined.
        - lexicographic (bool): if True, run two-phase max-cardinality then max-welfare
          optimization with adaptive ``NoRelHeurTime`` on large pools.

        Return
        --------
        - output (BackendIpResult): the integer incumbent, bound, and status in maximize
          sense; the all-zero solution with an ``inf`` bound when a tight cap yields no
          incumbent.
        """
        if warm_start is not None:
            warm_start = np.asarray(warm_start, dtype=float)
            if warm_start.shape != (len(self._variables),):
                raise ValueError("MIP warm start has the wrong number of columns")
        if lexicographic:
            return self._solve_ip_lexicographic(warm_start)
        for index, variable in enumerate(self._variables):
            variable.VType = self._gp.GRB.BINARY
            variable.UB = 1.0
            variable.Start = (
                self._gp.GRB.UNDEFINED if warm_start is None else float(warm_start[index])
            )
        self._model.Params.MIPGap = self.ip_gap
        self._model.Params.TimeLimit = self.time_limit_s
        # Restored to automatic: the LP phase may have pinned barrier-without-crossover to
        # get centred duals, and those settings would otherwise also govern the MILP's root
        # relaxation, which is a different question.
        self._model.Params.Method = -1
        self._model.Params.Crossover = -1
        self._model.update()
        # THE MILP IS THE ONE BLOCK NOTHING CAN SEE INSIDE.  `OutputFlag = 0` suppresses
        # console AND log-file output, and a bare `optimize()` records nothing, so a solve
        # that runs for 25 minutes is indistinguishable from one that hung -- and three
        # questions this repo actually asks cannot be answered at all: when would a looser
        # `ip_gap` have stopped it, did it ever improve on the warm start, and is the tail
        # spent searching or proving.  One callback answers all three for the cost of a
        # tuple per incumbent.
        #
        # MIPSOL only, deliberately: MIPNODE fires per node and would turn a long solve's
        # trajectory into hundreds of thousands of rows describing nothing new.
        trajectory: list[tuple[float, float, float]] = []
        best_seen = -math.inf
        started = time.perf_counter()
        grb = self._gp.GRB

        def _record(model, where):
            nonlocal best_seen
            if where == grb.Callback.MIPSOL:
                # OBJBST can still describe the previous incumbent at MIPSOL (including
                # -infinity for the warm start). OBJ is the candidate being reported.
                best_seen = max(best_seen, float(model.cbGet(grb.Callback.MIPSOL_OBJ)))
                trajectory.append((
                    time.perf_counter() - started,
                    best_seen,
                    float(model.cbGet(grb.Callback.MIPSOL_OBJBND)),
                ))

        self._model.optimize(_record)
        self.last_ip_trajectory = tuple(trajectory)
        if self._model.SolCount < 1 and self._model.Status == self._gp.GRB.TIME_LIMIT:
            # As with HiGHS, a sub-millisecond limit can expire before Gurobi
            # processes the supplied MIP start.  RestrictedMaster owns the
            # validated heuristic and will prefer it to this zero solution.
            return BackendIpResult(
                0.0,
                np.zeros(len(self._variables), dtype=float),
                math.inf,
                "time_limit_no_incumbent",
                False,
            )
        if self._model.SolCount < 1:
            raise RuntimeError(f"Gurobi MIP found no incumbent (status {self._model.Status})")
        x = np.rint(
            np.clip(np.asarray([variable.X for variable in self._variables], dtype=float), 0.0, 1.0)
        )
        objective = float(np.dot(np.asarray(self._objectives, dtype=float), x))
        bound = float(self._model.ObjBound)
        if not math.isfinite(bound) or abs(bound) >= 0.5 * float(self._gp.GRB.INFINITY):
            bound = math.inf
        optimal = self._model.Status == self._gp.GRB.OPTIMAL
        status = "optimal" if optimal else f"status_{self._model.Status}"
        return BackendIpResult(objective, x, max(objective, bound), status, optimal)

    def _solve_ip_lexicographic(self, warm_start: np.ndarray | None) -> BackendIpResult:
        """Solve two-phase max-cardinality then max-welfare MIP in place and restore model state.

        Parameters
        ------------
        - warm_start (np.ndarray | None): optional per-column binary MIP start.

        Return
        --------
        - output (BackendIpResult): incumbent, globally valid upper bound, status, and optimality.
        """
        if not self._variables:
            return BackendIpResult(0.0, np.empty(0, dtype=float), 0.0, "optimal", True)
        obj_arr = np.asarray(self._objectives, dtype=float)
        pos_mask = obj_arr > 0.0
        pos_indices = np.flatnonzero(pos_mask).tolist()
        if not pos_indices:
            return BackendIpResult(0.0, np.zeros(len(self._variables), dtype=float), 0.0, "optimal", True)

        grb = self._gp.GRB
        model = self._model
        usable_flights = {self._variable_flights[i] for i in pos_indices}
        n_usable_flights = len(usable_flights)
        warm_vec = (
            np.rint(np.clip(warm_start, 0.0, 1.0)) if warm_start is not None else None
        )
        warm_served = int(round(float(warm_vec[pos_mask].sum()))) if warm_vec is not None else 0
        total_budget = max(1e-6, float(self.time_limit_s))
        started = time.perf_counter()
        card_constr = None
        pinned_flight_ids: list[int] = []
        is_large_pool = len(self._capacity_rows) > 200_000 or n_usable_flights > 500
        self.last_ip_trajectory = ()

        try:
            for index, variable in enumerate(self._variables):
                variable.VType = grb.BINARY
                variable.UB = 1.0
                variable.Start = grb.UNDEFINED if warm_vec is None else float(warm_vec[index])

            skip_p1 = False
            if warm_vec is not None and warm_served >= n_usable_flights:
                model.update()
                constrs = model.getConstrs()
                rhs_all = np.asarray(model.getAttr("RHS", constrs), dtype=float)
                if np.all(model.getA() @ warm_vec <= rhs_all + 1e-6):
                    skip_p1 = True

            if skip_p1:
                assert warm_vec is not None
                x1 = warm_vec
                k_star = warm_served
                p1_optimal = True
            else:
                for index, variable in enumerate(self._variables):
                    variable.Obj = 1.0 if pos_mask[index] else 0.0
                p1_budget = max(1e-3, min(total_budget * 0.6, total_budget))
                model.Params.Method = -1
                model.Params.Crossover = -1
                model.Params.MIPFocus = 1
                model.Params.MIPGap = 0.0
                model.Params.BestObjStop = float(n_usable_flights) - 0.5
                model.Params.TimeLimit = p1_budget
                model.Params.NoRelHeurTime = (
                    0.8 * p1_budget if (is_large_pool and p1_budget >= 2.0) else 0.0
                )
                model.update()
                model.optimize()
                if model.SolCount < 1:
                    if model.Status == grb.TIME_LIMIT:
                        return BackendIpResult(
                            0.0,
                            np.zeros(len(self._variables), dtype=float),
                            math.inf,
                            "time_limit_no_incumbent",
                            False,
                        )
                    raise RuntimeError(
                        f"Gurobi Phase-1 MIP found no incumbent (status {model.Status})"
                    )
                x1 = np.rint(
                    np.clip(np.asarray([v.X for v in self._variables], dtype=float), 0.0, 1.0)
                )
                k_star = int(round(float(x1[pos_mask].sum())))
                p1_optimal = (model.Status == grb.OPTIMAL) or (k_star >= n_usable_flights)

            # Phase 2: optimize original welfare objective at fixed cardinality floor k_star.
            for index, variable in enumerate(self._variables):
                variable.Obj = float(self._objectives[index])
                variable.Start = float(x1[index])
            if k_star >= n_usable_flights and k_star > 0:
                for index, variable in enumerate(self._variables):
                    if not pos_mask[index]:
                        variable.UB = 0.0
                for fid in usable_flights:
                    self._flight_rows[fid].Sense = grb.EQUAL
                    pinned_flight_ids.append(fid)
            elif k_star > 0:
                card_constr = model.addConstr(
                    self._gp.LinExpr(
                        [1.0] * len(pos_indices),
                        [self._variables[i] for i in pos_indices],
                    )
                    >= float(k_star),
                    name="lex_card_floor",
                )
            rem_p2 = max(1e-3, total_budget - (time.perf_counter() - started))
            model.Params.Method = -1
            model.Params.Crossover = -1
            model.Params.MIPFocus = 0
            model.Params.BestObjStop = grb.INFINITY
            model.Params.MIPGap = self.ip_gap
            model.Params.TimeLimit = rem_p2
            if is_large_pool and rem_p2 >= 2.0:
                p2_norel = 0.7 * rem_p2 if rem_p2 < 45.0 else min(90.0, 0.2 * rem_p2)
            else:
                p2_norel = 0.0
            model.Params.NoRelHeurTime = p2_norel
            model.update()

            trajectory: list[tuple[float, float, float]] = []
            best_seen = -math.inf
            p2_started = time.perf_counter()

            def _record(cb_model, where):
                nonlocal best_seen
                if where == grb.Callback.MIPSOL:
                    best_seen = max(best_seen, float(cb_model.cbGet(grb.Callback.MIPSOL_OBJ)))
                    trajectory.append((
                        time.perf_counter() - p2_started,
                        best_seen,
                        float(cb_model.cbGet(grb.Callback.MIPSOL_OBJBND)),
                    ))

            model.optimize(_record)
            self.last_ip_trajectory = tuple(trajectory)
            if model.SolCount >= 1:
                x2 = np.rint(
                    np.clip(np.asarray([v.X for v in self._variables], dtype=float), 0.0, 1.0)
                )
                if int(round(float(x2[pos_mask].sum()))) >= k_star:
                    x_best = x2
                    raw_p2_bound = float(model.ObjBound)
                    if not math.isfinite(raw_p2_bound) or abs(raw_p2_bound) >= 0.5 * float(grb.INFINITY):
                        raw_p2_bound = math.inf
                    p2_opt = model.Status == grb.OPTIMAL
                    raw_status = "optimal" if p2_opt else f"status_{model.Status}"
                else:
                    x_best = x1
                    raw_p2_bound = math.inf
                    p2_opt = False
                    raw_status = f"status_{model.Status}"
            else:
                x_best = x1
                raw_p2_bound = math.inf
                p2_opt = False
                raw_status = f"status_{model.Status}"

            objective = float(np.dot(obj_arr, x_best))
            max_pos_obj = float(np.max(obj_arr[pos_mask]))
            smaller_card_ub = float(max(0, k_star - 1)) * max_pos_obj
            global_bound = max(objective, raw_p2_bound, smaller_card_ub) if p1_optimal else math.inf
            is_opt = bool(p1_optimal and p2_opt and smaller_card_ub <= objective + 1e-6)
            status = "optimal" if is_opt else (raw_status if raw_status != "optimal" else "lex_optimal_card")
            return BackendIpResult(objective, x_best, global_bound, status, is_opt)
        finally:
            for fid in pinned_flight_ids:
                self._flight_rows[fid].Sense = grb.LESS_EQUAL
            if card_constr is not None:
                model.remove(card_constr)
            for index, variable in enumerate(self._variables):
                variable.Obj = float(self._objectives[index])
                variable.UB = 1.0
            model.Params.MIPFocus = 0
            model.Params.BestObjStop = grb.INFINITY
            model.Params.NoRelHeurTime = 0.0
            model.Params.Method = -1
            model.Params.Crossover = -1
            model.Params.TimeLimit = self.time_limit_s
            model.Params.MIPGap = self.ip_gap
            model.update()


def create_backend(
    flight_ids: Iterable[int],
    params: ColGenParams,
    *,
    seed: int = 0,
) -> LpBackend:
    """Build the LP/MIP backend named by ``params.solver``.

    ``'gurobi'`` raises if Gurobi is unavailable; ``'highs'`` builds HiGHS directly; ``'auto'``
    tries Gurobi and silently falls back to HiGHS. The user-facing ``ip_gap`` is converted to
    a conservative absolute-revenue tolerance for the native relative-gap API.

    Parameters
    ------------
    - flight_ids (Iterable[int]): flights the backend will own (snapshotted once, so an
      ``auto`` retry cannot consume a spent generator).
    - params (ColGenParams): supplies ``solver``, ``ip_gap``, ``time_limit_s``, and ``M``.
    - seed (int): forwarded to the backend for reproducibility.

    Return
    --------
    - output (LpBackend): the constructed backend.
    """

    # Snapshot once: an auto attempt that consumes a generator must not leave
    # the HiGHS fallback with an empty flight catalogue.
    normalized_flight_ids = _flight_tuple(flight_ids)
    # Native solvers measure their relative gap on master revenue, whose
    # scale is dominated by N*M.  Convert the user-facing delay/cancellation
    # tolerance to a conservative absolute-revenue tolerance before handing
    # it to that relative-gap API.  Since an optimal RMP revenue lies in
    # [0, N*M], this makes a native stop imply a transformed-cost gap no
    # larger than ``params.ip_gap`` even when transformed cost is near zero.
    kwargs = {
        "ip_gap": native_backend_ip_gap(
            params.ip_gap, None, len(normalized_flight_ids) * params.M
        ),
        "time_limit_s": params.time_limit_s,
        "seed": seed,
    }
    if params.solver == "highs":
        return HighsBackend(normalized_flight_ids, **kwargs)
    try:
        return GurobiBackend(normalized_flight_ids, **kwargs)
    except _GurobiUnavailable as exc:
        if params.solver == "gurobi":
            raise RuntimeError(
                f"ColGenParams(solver='gurobi') requested Gurobi, but it is unavailable: {exc}"
            ) from exc
        return HighsBackend(normalized_flight_ids, **kwargs)


_INT_REPR: dict[int, str] = {i: repr(i) for i in range(-2048, 16384)}


def _row_sort_key(row: RowKey) -> tuple[str, ...]:
    """A deterministic sort key for a capacity row (the repr of each of its parts)."""
    n = len(row)
    if n == 5 and row[0] == "cell":
        q, r, lvl, step = row[1], row[2], row[3], row[4]
        if type(q) is int and type(r) is int and type(lvl) is int and type(step) is int:
            ir = _INT_REPR
            return (
                "'cell'",
                ir.get(q) or repr(q),
                ir.get(r) or repr(r),
                ir.get(lvl) or repr(lvl),
                ir.get(step) or repr(step),
            )
    elif n == 3 and row[0] == "term":
        tid, step = row[1], row[2]
        if type(step) is int:
            return ("'term'", repr(tid), _INT_REPR.get(step) or repr(step))
    return tuple(repr(part) for part in row)


def _column_sort_key(column: Column) -> tuple[object, ...]:
    """A deterministic tie-break key over a column's identifying fields."""
    base = (
        column.flight_id,
        column.delay_s,
        column.departure_step,
        column.level,
        -1 if column.origin_lane_idx is None else column.origin_lane_idx,
        -1 if column.dest_lane_idx is None else column.dest_lane_idx,
        column.cell_path,
    )
    if not column.is_round_trip:
        return base
    return (
        *base,
        column.return_departure_step,
        -1 if column.return_origin_lane_idx is None else column.return_origin_lane_idx,
        -1 if column.return_dest_lane_idx is None else column.return_dest_lane_idx,
        column.return_cell_path,
    )


_EMPTY_I32 = np.empty(0, dtype=np.int32)
_EMPTY_F64 = np.empty(0, dtype=np.float64)


class _RowBucket(list):
    """List of column indices claiming one row while recording its dense CSR row id.

    Attributes
    ------------
    - rid (int): dense CSR row index assigned when this row becomes bindable.
    """

    __slots__ = ("rid",)

    def __init__(self, first_index: int, rid: int) -> None:
        """Initialize a single-element bucket tracking column ``first_index`` and dense row ``rid``."""
        super().__init__((first_index,))
        self.rid = rid


@njit(cache=True, nogil=True)
def _greedy_fill_csr(
    greedy_order: np.ndarray,
    col_flight: np.ndarray,
    col_obj: np.ndarray,
    csr_offsets: np.ndarray,
    csr_indices: np.ndarray,
    rem_cap: np.ndarray,
    sel_by_flight: np.ndarray,
    accepted_out: np.ndarray,
    n_accepted: int,
) -> int:
    """
    Fill uncovered flights in deterministic greedy order subject to remaining row capacities.

    Parameters
    ------------
    - greedy_order (np.ndarray): int32 column indices ordered descending by objective then key.
    - col_flight (np.ndarray): int32 dense flight index per column.
    - col_obj (np.ndarray): float64 column objective ``M - delay_s``.
    - csr_offsets (np.ndarray): int32 CSR column claim offsets into ``csr_indices``.
    - csr_indices (np.ndarray): int32 dense row IDs claimed by each column.
    - rem_cap (np.ndarray): int32 remaining row capacities updated in place.
    - sel_by_flight (np.ndarray): int32 active column index per flight (-1 if uncovered).
    - accepted_out (np.ndarray): int32 buffer recording accepted columns in insertion order.
    - n_accepted (int): current count of entries already populated in ``accepted_out``.

    Return
    --------
    - output (int): updated number of accepted columns recorded in ``accepted_out``.
    """
    n_order = greedy_order.shape[0]
    for pos in range(n_order):
        idx = int(greedy_order[pos])
        if col_obj[idx] <= 0.0:
            continue
        f_idx = int(col_flight[idx])
        if sel_by_flight[f_idx] >= 0:
            continue
        lo = int(csr_offsets[idx])
        hi = int(csr_offsets[idx + 1])
        ok = True
        for k in range(lo, hi):
            if rem_cap[int(csr_indices[k])] < 1:
                ok = False
                break
        if ok:
            sel_by_flight[f_idx] = idx
            accepted_out[n_accepted] = idx
            n_accepted += 1
            for k in range(lo, hi):
                rem_cap[int(csr_indices[k])] -= 1
    return n_accepted


@njit(cache=True, nogil=True)
def _round_heuristic_try_csr(
    forced_arr: np.ndarray,
    is_forced: np.ndarray,
    perm: np.ndarray,
    probabilities: np.ndarray,
    greedy_order: np.ndarray,
    col_flight: np.ndarray,
    col_obj: np.ndarray,
    csr_offsets: np.ndarray,
    csr_indices: np.ndarray,
    init_rem_cap: np.ndarray,
    draws: np.ndarray,
    rem_cap_work: np.ndarray,
    sel_by_flight: np.ndarray,
    accepted_out: np.ndarray,
) -> tuple[int, int]:
    """
    Execute one randomized rounding restart followed by greedy completion using CSR rows.

    Parameters
    ------------
    - forced_arr (np.ndarray): int32 sorted column indices with clipped probability >= 1.
    - is_forced (np.ndarray): uint8 indicator array of forced column indices.
    - perm (np.ndarray): int64 random column permutation for this restart.
    - probabilities (np.ndarray): float64 clipped rounding probabilities per column.
    - greedy_order (np.ndarray): int32 canonical greedy fill order across all columns.
    - col_flight (np.ndarray): int32 dense flight index per column.
    - col_obj (np.ndarray): float64 objective value per column.
    - csr_offsets (np.ndarray): int32 CSR offsets per column.
    - csr_indices (np.ndarray): int32 CSR dense row IDs.
    - init_rem_cap (np.ndarray): int32 remaining row capacities after ``fixed_loads``.
    - draws (np.ndarray): float64 uniform draws consumed in scalar ``rng.random()`` order.
    - rem_cap_work (np.ndarray): int32 scratch buffer updated in place for this restart.
    - sel_by_flight (np.ndarray): int32 scratch selected column per flight (-1 if none).
    - accepted_out (np.ndarray): int32 scratch acceptance-order buffer.

    Return
    --------
    - output (tuple[int, int]): ``(n_accepted, draws_consumed)``.
    """
    for r in range(init_rem_cap.shape[0]):
        rem_cap_work[r] = init_rem_cap[r]
    for f in range(sel_by_flight.shape[0]):
        sel_by_flight[f] = -1
    n_accepted = 0
    for pos in range(forced_arr.shape[0]):
        idx = int(forced_arr[pos])
        f_idx = int(col_flight[idx])
        if sel_by_flight[f_idx] >= 0 or probabilities[idx] <= 0.0:
            continue
        lo = int(csr_offsets[idx])
        hi = int(csr_offsets[idx + 1])
        ok = True
        for k in range(lo, hi):
            if rem_cap_work[int(csr_indices[k])] < 1:
                ok = False
                break
        if ok:
            sel_by_flight[f_idx] = idx
            accepted_out[n_accepted] = idx
            n_accepted += 1
            for k in range(lo, hi):
                rem_cap_work[int(csr_indices[k])] -= 1
    draw_cursor = 0
    for pos in range(perm.shape[0]):
        idx = int(perm[pos])
        f_idx = int(col_flight[idx])
        if sel_by_flight[f_idx] >= 0 or probabilities[idx] <= 0.0:
            continue
        if is_forced[idx] == 0:
            u = draws[draw_cursor]
            draw_cursor += 1
            if u >= probabilities[idx]:
                continue
        lo = int(csr_offsets[idx])
        hi = int(csr_offsets[idx + 1])
        ok = True
        for k in range(lo, hi):
            if rem_cap_work[int(csr_indices[k])] < 1:
                ok = False
                break
        if ok:
            sel_by_flight[f_idx] = idx
            accepted_out[n_accepted] = idx
            n_accepted += 1
            for k in range(lo, hi):
                rem_cap_work[int(csr_indices[k])] -= 1
    n_accepted = _greedy_fill_csr(
        greedy_order, col_flight, col_obj, csr_offsets, csr_indices,
        rem_cap_work, sel_by_flight, accepted_out, n_accepted,
    )
    return n_accepted, draw_cursor


def warm_master_kernels() -> None:
    """Pre-compile or load cached Numba CSR kernels used by ``RestrictedMaster``."""
    off = np.array([0, 1], dtype=np.int32)
    idx1 = np.zeros(1, dtype=np.int32)
    u8_1 = np.zeros(1, dtype=np.uint8)
    i64_1 = np.zeros(1, dtype=np.int64)
    f1 = np.zeros(1, dtype=np.float64)
    cap1 = np.ones(1, dtype=np.int32)
    work1 = np.empty(1, dtype=np.int32)
    sel1 = np.full(1, -1, dtype=np.int32)
    acc1 = np.empty(1, dtype=np.int32)
    _round_heuristic_try_csr(
        idx1, u8_1, i64_1, f1, idx1, idx1, f1, off, idx1, cap1, _EMPTY_F64, work1, sel1, acc1,
    )
    _round_heuristic_try_csr(
        _EMPTY_I32, u8_1, i64_1, np.array([0.5], dtype=np.float64), idx1, idx1, f1,
        off, idx1, _EMPTY_I32, np.array([0.25], dtype=np.float64), _EMPTY_I32, sel1, acc1,
    )
    from .bc_rounding import warm_bc_rounding_kernels

    warm_bc_rounding_kernels()


class RestrictedMaster:
    """Restricted trajectory master with lazily materialized capacity rows."""

    def __init__(
        self,
        flight_ids: Iterable[int],
        row_index: RowIndex,
        params: ColGenParams,
        *,
        seed: int = 0,
        fixed_loads: Mapping[RowKey | tuple[object, ...], int] | None = None,
        backend: LpBackend | None = None,
    ) -> None:
        """Build the restricted master over ``flight_ids`` with lazily materialized rows.

        Parameters
        ------------
        - flight_ids (Iterable[int]): the flights this master schedules (unique).
        - row_index (RowIndex): capacity/metadata registry consulted for every row's ``cap``.
        - params (ColGenParams): objective (``M``), gaps, and solver selection.
        - seed (int): forwarded to :func:`create_backend` when no ``backend`` is injected.
        - fixed_loads (Mapping | None): committed integer loads per row; a row already at
          capacity is seeded bindable.
        - backend (LpBackend | None): an injected backend; ``None`` builds one via
          :func:`create_backend`.

        Return
        --------
        - output (None): initializes the backend, column pool, row trackers, and diagnostics.
        """
        self.flight_ids = _flight_tuple(flight_ids)
        self.row_index = row_index
        self.params = params
        self.seed = operator.index(seed)
        self.fixed_loads: dict[RowKey, int] = {}
        for raw_row, raw_load in (fixed_loads or {}).items():
            row = raw_row if isinstance(raw_row, RowKey) else RowKey(raw_row)
            try:
                load = operator.index(raw_load)
            except TypeError as exc:
                raise TypeError("fixed row loads must be integers") from exc
            if load < 0:
                raise ValueError("fixed row loads must be non-negative")
            cap = row_index.cap(row)
            if load > cap:
                raise ValueError(f"fixed load {load} exceeds capacity {cap} for row {row!r}")
            if load:
                self.fixed_loads[row] = load
        self._bindability_fixed_loads = self.fixed_loads.copy()
        self._bindability_valid = True
        self._claim_capacities = {row_index.cap(row) for row in self.fixed_loads}

        self._backend: LpBackend = backend or create_backend(
            self.flight_ids,
            params,
            seed=self.seed,
        )
        if tuple(self._backend.flight_ids) != self.flight_ids:
            raise ValueError("backend flight ids do not match the restricted master")
        self._backend_add_column = (
            self._backend._add_column_trusted
            if isinstance(self._backend, (HighsBackend, GurobiBackend))
            else self._backend.add_column
        )
        self._columns: list[Column] = []
        self._column_indices: dict[Column, int] = {}
        # Flight -> its column indices, append-only for the same reason `_columns` is.
        # The LNS repair needs "what else could this flight fly", which is otherwise a
        # scan of the whole pool per released flight.
        self._columns_by_flight: dict[int, list[int]] = {}
        self._objectives: list[float] = []
        self._materialized: dict[RowKey, float] = {}
        self._materialized_sort_keys: dict[RowKey, tuple[str, ...]] = {}
        # Transpose of the pool's claim sets: row -> dense indices of every column claiming
        # it, ascending. `materialize_rows` reads one row of this to hand the backend a
        # constraint, replacing an O(pool) rescan of `_columns` per materialization.
        #
        # NOT filtered by `_materialized`, unlike `materialized_claims` in `add_column` and
        # unlike the backend's own `_row_columns`. The query is "which columns claim this
        # row" at the instant the row is FIRST materialized -- exactly the row a
        # materialization-filtered map has never seen. Ignoring materialization is what lets
        # this answer without a back-fill, and is why the cheaper-looking variant that reuses
        # `materialized_claims` cannot work.
        #
        # Correctness requires `_columns` to stay APPEND-ONLY: an index recorded here must
        # never move. Trimming the pool would silently corrupt every entry.
        self._columns_by_row: dict[RowKey, list[int]] = {}
        # --- bindability ---------------------------------------------------------------
        # A row can only ever be violated if columns from MORE THAN `cap` DISTINCT flights
        # claim it, because the flight rows are `sum(x_c for c in flight) <= 1` and so at most
        # one column per flight is ever selected. Tracking that lets the final IP materialize
        # the bindable rows up front instead of discovering them one selection at a time.
        #
        # NOT `dict[RowKey, set[int]]`: a set per row is prohibitive at pool scale. A cap-1
        # row only needs the FIRST flight that claimed it -- a second distinct one promotes
        # it -- and both trackers drop their entry on promotion, so the memory is transient.
        self._row_first_flight: dict[RowKey, int] = {}
        self._row_flight_sets: dict[RowKey, set[int]] = {}   # cap > 1 rows only (terminals)
        self._bindable: set[RowKey] = set()
        # A row whose committed load already fills it binds on its first claimant, and no
        # column-driven update would ever see it, so seed those here.
        for row, load in self.fixed_loads.items():
            if load >= self.row_index.cap(row):
                self._bindable.add(row)
        self.last_flight_duals: dict[int, float] = {flight_id: 0.0 for flight_id in self.flight_ids}
        self.last_row_duals: dict[RowKey, float] = {}
        self.last_lp_objective = 0.0
        self.last_lp_x = np.empty(0, dtype=float)
        self.last_ip_objective: float | None = None
        self.last_ip_bound: float | None = None
        self.last_ip_status: str | None = None
        # The backend's incumbent trajectory for the last IP, empty on HiGHS.
        self.last_ip_trajectory: tuple[tuple[float, float, float], ...] = ()
        # Per-try outcomes of the last `round_heuristic` call; see there.
        self.last_round_stats: dict = {}
        self.last_bc_round_stats: dict = {}
        self.last_ip_optimal: bool | None = None
        # Diagnostics for the eager path: how many rows it pre-materialized, and how many
        # separation rounds were still needed.  Rounds > 0 after an eager solve means the
        # bindability filter missed something and is worth investigating, not ignoring.
        self.last_ip_eager_rows = 0
        self.last_ip_rounds = 0
        # Setup is reported, not absorbed: an IP "elapsed" that silently included
        # materialization would make a wall cap look spent long before the solver ran.
        self.last_ip_setup_s = 0.0
        self._warm_start: np.ndarray | None = None
        self._heuristic_selection: dict[int, Column] = {}
        self._flight_to_idx: dict[int, int] = {fid: idx for idx, fid in enumerate(self.flight_ids)}
        self._csr_row_caps: list[int] = []
        self._csr_row_keys: list[RowKey] = []
        self._bindable_rids: list[int] = []
        self._csr_offsets: list[int] = [0]
        self._csr_indices_buf = np.empty(4096, dtype=np.int32)
        self._csr_nnz = 0
        self._col_flight_idx: list[int] = []
        self._col_sort_keys: list[tuple[object, ...] | None] = []
        self._cached_csr_n_cols = -1
        self._cached_csr_offsets = _EMPTY_I32
        self._cached_csr_indices = _EMPTY_I32
        self._cached_col_flight = _EMPTY_I32
        self._cached_col_obj = _EMPTY_F64
        self._cached_greedy_order = _EMPTY_I32

    @property
    def backend(self) -> LpBackend:
        """The LP/MIP backend this master drives."""
        return self._backend

    @property
    def backend_name(self) -> str:
        """The backend's name (``"highs"`` or ``"gurobi"``)."""
        return self._backend.name

    @property
    def columns(self) -> tuple[Column, ...]:
        """The current column pool as a tuple, in insertion order."""
        return tuple(self._columns)

    @property
    def materialized_rows(self) -> frozenset[RowKey]:
        """The capacity rows materialized into the backend so far."""
        return frozenset(self._materialized)

    @property
    def flight_duals(self) -> dict[int, float]:
        """Per-flight duals from the most recent LP, in maximize sense."""

        return dict(self.last_flight_duals)

    def _insert_column(self, column: Column, *, pad_warm_start: bool) -> tuple[int, bool]:
        """Validate, register, and index one trajectory column in the restricted master.

        Parameters
        ------------
        - column (Column): trajectory candidate whose ``delay_s`` and ``claims`` are validated.
        - pad_warm_start (bool): append a trailing zero to ``self._warm_start`` immediately when
          True; False defers padding so :meth:`add_columns` can pad once for the whole batch.

        Return
        --------
        - output (tuple[int, bool]): ``(dense_index, inserted)`` where ``inserted`` is False
          when an identical canonical column was already present in the pool.
        """
        if column.flight_id not in self.flight_ids:
            raise KeyError(f"column belongs to unknown flight {column.flight_id}")
        claims = column.claims
        term_caps = (
            self.row_index._terminal_capacities
            if (type(self.row_index) is RowIndex and "cap" not in self.row_index.__dict__)
            else None
        )
        capacities: set[int] = set()
        normalized_claims: frozenset[RowKey] | None = None
        if type(claims) is frozenset and term_caps is not None:
            has_cell_cap = False
            for row in claims:
                if type(row) is not RowKey:
                    break
                if row[0] == "cell":
                    has_cell_cap = True
                elif row[0] == "term":
                    cap = term_caps.get(row[1])
                    if cap is None:
                        break
                    capacities.add(cap)
                else:
                    break
            else:
                normalized_claims = claims
                if has_cell_cap:
                    capacities.add(1)
        if normalized_claims is None:
            normalized_claims = frozenset(
                row if isinstance(row, RowKey) else RowKey(row) for row in claims
            )
            capacities = {self.row_index.cap(row) for row in normalized_claims}
        # Validate terminal metadata before committing any variable.
        try:
            delay_s = float(column.delay_s)
        except (TypeError, ValueError) as exc:
            raise TypeError("column delay must be a real number") from exc
        if not math.isfinite(delay_s) or delay_s < 0.0:
            raise ValueError("column delay must be finite and non-negative")
        if (
            type(column.delay_s) is not float
            or column.delay_s != delay_s
            or normalized_claims is not column.claims
        ):
            column = replace(column, delay_s=delay_s, claims=normalized_claims)
        existing = self._column_indices.get(column)
        if existing is not None:
            return existing, False
        objective = float(self.params.M - delay_s)
        if not math.isfinite(objective):
            raise ValueError("column objective must be finite")
        mat_keys = self._materialized_sort_keys
        if mat_keys:
            mat_list = [row for row in normalized_claims if row in mat_keys]
            if len(mat_list) > 1:
                mat_list.sort(key=mat_keys.__getitem__)
            materialized_claims = tuple(mat_list)
        else:
            materialized_claims = ()
        index = len(self._columns)
        self._backend_add_column(objective, column.flight_id, materialized_claims)
        self._columns.append(column)
        self._claim_capacities.update(capacities)
        if self.fixed_loads != self._bindability_fixed_loads:
            self._bindability_valid = False
        # THE ONLY SITE THAT MAINTAINS `_columns_by_row`, and it belongs here rather than in
        # the claim loop above.  Three preconditions first hold on this line: `index` is not
        # bound until two lines up; the `existing is not None` early return would otherwise
        # append a second entry for a column already in the pool, which the COO builder sums
        # into coefficient two instead of distinct unit claims; and the backend
        # call can raise, which would leave an index referring to a column never appended.
        #
        # `get`/`is None` rather than `setdefault([])`: the default is evaluated eagerly on
        # every call, and ~77% of these are hits on an existing row, so `setdefault` would
        # allocate and discard millions of empty lists.
        columns_by_row = self._columns_by_row
        bindable = self._bindable
        fixed_loads = self.fixed_loads
        has_fixed = bool(fixed_loads)
        row_first_flight = self._row_first_flight
        row_flight_sets = self._row_flight_sets
        csr_row_caps = self._csr_row_caps
        csr_row_keys = self._csr_row_keys
        bindable_rids = self._bindable_rids
        csr_nnz = self._csr_nnz
        claim_len = len(normalized_claims)
        csr_need = csr_nnz + claim_len
        csr_indices_buf = self._csr_indices_buf
        if csr_need > csr_indices_buf.shape[0]:
            new_cap = max(csr_need, csr_indices_buf.shape[0] * 2)
            grown = np.empty(new_cap, dtype=np.int32)
            grown[:csr_nnz] = csr_indices_buf[:csr_nnz]
            csr_indices_buf = grown
            self._csr_indices_buf = csr_indices_buf
        write_pos = csr_nnz
        fid = column.flight_id
        for row in normalized_claims:
            bucket = columns_by_row.get(row)
            if bucket is None:
                row_cap = (
                    (1 if row[0] == "cell" else term_caps[row[1]])
                    if term_caps is not None and row[0] in ("cell", "term") and (row[0] == "cell" or row[1] in term_caps)
                    else self.row_index.cap(row)
                )
                rid = len(csr_row_caps)
                csr_row_caps.append(row_cap)
                csr_row_keys.append(row)
                columns_by_row[row] = _RowBucket(index, rid)
                if row in bindable:
                    bindable_rids.append(rid)
            else:
                rid = bucket.rid  # type: ignore[attr-defined]
                row_cap = csr_row_caps[rid]
                bucket.append(index)
            csr_indices_buf[write_pos] = rid
            write_pos += 1
            # Bindability, maintained here for the same reason `_columns_by_row` is: this is
            # the one place a column is committed, and the checks above have already run.
            if row in bindable:
                continue
            headroom = row_cap - (fixed_loads.get(row, 0) if has_fixed else 0)
            if headroom <= 0:
                bindable.add(row)
                bindable_rids.append(rid)
            elif headroom == 1:
                first = row_first_flight.get(row)
                if first is None:
                    row_first_flight[row] = fid
                elif first != fid:
                    bindable.add(row)
                    bindable_rids.append(rid)
                    del row_first_flight[row]
            else:
                seen = row_flight_sets.get(row)
                if seen is None:
                    row_flight_sets[row] = {fid}
                else:
                    seen.add(fid)
                    if len(seen) > headroom:
                        bindable.add(row)
                        bindable_rids.append(rid)
                        del row_flight_sets[row]
        self._csr_nnz = write_pos
        self._csr_offsets.append(write_pos)
        self._col_flight_idx.append(self._flight_to_idx[fid])
        self._col_sort_keys.append(None)
        self._column_indices[column] = index
        self._columns_by_flight.setdefault(column.flight_id, []).append(index)
        self._objectives.append(objective)
        # Existing warm starts stay meaningful when pricing appends a column.
        if pad_warm_start and self._warm_start is not None:
            self._warm_start = np.pad(self._warm_start, (0, 1))
        return index, True

    def add_column(self, column: Column) -> int:
        """Add a trajectory variable, returning its stable dense column index.

        Idempotent: a column already in the pool returns its existing index without a second
        backend variable. Maintains the row->columns transpose and the bindability trackers.

        Parameters
        ------------
        - column (Column): the trajectory to add; its ``delay_s`` must be finite and
          non-negative, and its claims are canonicalized to ``RowKey`` coefficient-1 entries.

        Return
        --------
        - output (int): the column's stable dense index (its existing index if already
          present).
        """
        index, _ = self._insert_column(column, pad_warm_start=True)
        return index

    def add_columns(self, columns: Iterable[Column]) -> list[int]:
        """Add a batch of trajectory variables, returning their stable dense indices.

        Produces identical pool, backend, bindability, and warm-start state to calling
        :meth:`add_column` sequentially while avoiding repeated per-column warm-start array
        copies.

        Parameters
        ------------
        - columns (Iterable[Column]): trajectory columns to register in order.

        Return
        --------
        - output (list[int]): stable dense column indices aligned with ``columns``.
        """
        indices: list[int] = []
        added = 0
        try:
            for column in columns:
                index, inserted = self._insert_column(column, pad_warm_start=False)
                indices.append(index)
                if inserted:
                    added += 1
        finally:
            if added > 0 and self._warm_start is not None:
                self._warm_start = np.pad(self._warm_start, (0, added))
        return indices

    @property
    def bindable_rows(self) -> frozenset[RowKey]:
        """Rows more than ``cap`` distinct flights can claim — the only violable ones.

        Exact, not a heuristic, and it rests on one property: the flight rows are
        ``sum(x_c for c in flight) <= 1``, so a row only one flight can reach carries at most
        one selected column and cannot exceed a capacity of at least one.

        That property is MAINTAINED in :meth:`add_column` -- the one place a column is
        committed -- rather than asserted anywhere, because asserting it would mean
        re-deriving the per-row flight sets this class exists to avoid storing.  What checks
        it at runtime is `last_ip_rounds`: the separation loop is still live after an eager
        solve, so a row this set wrongly omitted comes back as a separation round, and a
        nonzero `ip_separation_rounds` in a run's stats is that failure being reported.
        """

        return frozenset(self._bindable)

    def materialize_bindable_rows(self, *, max_rows: int | None = None) -> int:
        """Materialize every row that could ever bind, returning how many were added.

        The alternative to discovering violations one IP solution at a time: with these rows
        present, the separation loop in :meth:`solve_ip` confirms feasibility in a single
        round instead of dozens. All-or-nothing under ``max_rows`` -- a partially materialized
        set looks eager but still needs separation, the worst of both -- so over the bound
        this adds nothing and the loop behaves exactly as before.

        Parameters
        ------------
        - max_rows (int | None): ceiling on rows to add; ``None`` for no ceiling. Over it,
          returns 0 and materializes nothing.

        Return
        --------
        - output (int): the number of rows materialized (0 if truncated by ``max_rows``).
        """

        pending = [row for row in self._bindable if row not in self._materialized]
        if max_rows is not None and len(pending) > max_rows:
            return 0
        return self.materialize_rows(pending)

    def materialize_rows(self, rows: Iterable[RowKey | tuple[object, ...]]) -> int:
        """Materialize previously implicit rows in deterministic key order.

        Parameters
        ------------
        - rows (Iterable[RowKey | tuple]): rows to materialize; already-materialized rows are
          skipped, and each is handed the snapshot of columns that currently claim it.

        Return
        --------
        - output (int): the number of newly materialized rows.
        """

        normalized: set[RowKey] = set()
        for raw_row in rows:
            row = raw_row if isinstance(raw_row, RowKey) else RowKey(raw_row)
            if row not in self._materialized:
                normalized.add(row)
        added = 0
        keyed = sorted(((_row_sort_key(row), row) for row in normalized), key=lambda pair: pair[0])
        for sort_key, row in keyed:
            cap = self.row_index.cap(row)
            rhs = float(cap - self.fixed_loads.get(row, 0))
            if rhs < 0.0:
                raise ValueError(f"fixed load exceeds capacity for row {row!r}")
            # A lookup, not a pool scan: ascending and unique, because `index` strictly
            # increases across commits and `add_column` commits each distinct column once.
            # The default covers a `fixed_loads` row that no column claims.
            #
            # SNAPSHOT, because the bucket is live and `add_column` keeps appending to it.
            # `LpBackend` is a public exported seam and `RestrictedMaster` takes an injected
            # backend, so a backend that retains the sequence it is handed would observe the
            # row gain coefficients afterwards -- duplicating any column it also processed
            # through its own `add_column`. Both shipped backends copy immediately and neither
            # needs this; the contract requires it regardless.
            indices = tuple(self._columns_by_row.get(row, ()))
            self._backend.add_row(row, rhs, indices)
            self.row_index.intern(row)
            self._materialized[row] = rhs
            self._materialized_sort_keys[row] = sort_key
            added += 1
        return added

    def solve_lp(self) -> tuple[float, dict[RowKey, float], np.ndarray]:
        """Solve the current LP and return maximize objective, row duals, and values."""

        result = self._backend.solve_lp()
        if result.x.shape != (len(self._columns),):
            raise RuntimeError("backend returned an LP vector with the wrong shape")
        self.last_flight_duals = dict(result.flight_duals)
        self.last_row_duals = dict(result.row_duals)
        self.last_lp_objective = float(result.objective)
        self.last_lp_x = np.asarray(result.x, dtype=float)
        return self.last_lp_objective, dict(self.last_row_duals), self.last_lp_x.copy()

    def select_duals(self, rule: str) -> BackendDualSelection:
        """Replace the last LP's duals with the optimal ones a selection rule prefers.

        On success ``last_row_duals`` and ``last_flight_duals`` (so :attr:`flight_duals`) hold
        the selected duals; otherwise they keep the LP's. Must run before any column or row is
        added after :meth:`solve_lp`, because the selection re-reads the backend's model.

        Parameters
        ------------
        - rule (str): ``"min_price"`` (least total capacity price, see
          :meth:`GurobiBackend.select_min_price_duals`) or ``"min_norm"`` (least Euclidean
          norm of the capacity prices, see :meth:`GurobiBackend.select_min_norm_duals`).

        Return
        --------
        - output (BackendDualSelection): the backend's outcome.
        """
        if rule not in ("min_price", "min_norm"):
            raise ValueError(f"unknown dual selection rule {rule!r}")
        select = getattr(self._backend, f"select_{rule}_duals", None)
        if select is None:
            raise TypeError(f"the {self.backend_name} backend cannot select {rule} duals")
        selection = select(self.last_lp_objective)
        if selection.row_duals is not None:
            self.last_flight_duals = dict(selection.flight_duals)
            self.last_row_duals = dict(selection.row_duals)
        return selection

    def fractional_loads(self, x: Sequence[float]) -> dict[RowKey, float]:
        """Return fixed plus fractional loads over every claim in the support.

        Parameters
        ------------
        - x (Sequence[float]): per-column LP values (length must match the pool; all finite).

        Return
        --------
        - output (dict[RowKey, float]): total load per claimed row -- fixed loads plus the
          fractional contribution of every column with a positive value.
        """

        values = np.asarray(x, dtype=float)
        if values.shape != (len(self._columns),):
            raise ValueError("x has the wrong number of columns")
        if not np.all(np.isfinite(values)):
            raise ValueError("x must contain finite values")
        loads: Counter[RowKey] = Counter(
            {row: float(load) for row, load in self.fixed_loads.items()}
        )
        for value, column in zip(values, self._columns):
            if value <= 0.0:
                continue
            for row in column.claims:
                loads[row] += float(value)
        return dict(loads)

    def add_violated_rows(self, x: Sequence[float], tol: float = 1e-7) -> int:
        """Materialize implicit capacity rows violated by one LP/IP solution.

        Parameters
        ------------
        - x (Sequence[float]): per-column values whose induced loads are tested against
          capacity.
        - tol (float): slack above capacity tolerated before a row counts as violated (finite
          and non-negative).

        Return
        --------
        - output (int): the number of previously implicit rows now materialized.
        """

        if tol < 0.0 or not math.isfinite(tol):
            raise ValueError("tol must be finite and non-negative")
        values = np.asarray(x, dtype=float)
        if values.shape != (len(self._columns),):
            raise ValueError("x has the wrong number of columns")
        if not np.all(np.isfinite(values)):
            raise ValueError("x must contain finite values")
        if self._flight_rows_cover_implicit_capacities(values, tol):
            candidates = self._bindable.difference(self._materialized)
        else:
            candidates = self._columns_by_row.keys() | self.fixed_loads.keys()
            candidates.difference_update(self._materialized)
        violated = []
        for row in candidates:
            load = float(self.fixed_loads.get(row, 0))
            # Preserve fractional_loads' positive-only, ascending-column arithmetic.
            for index in self._columns_by_row.get(row, ()):
                value = float(values[index])
                if value > 0.0:
                    load += value
            if load > self.row_index.cap(row) + tol:
                violated.append(row)
        return self.materialize_rows(violated)

    def _flight_rows_cover_implicit_capacities(self, values: np.ndarray, tol: float) -> bool:
        """Prove nonbindable rows safe, including floating-point summation error.

        Parameters
        ------------
        - values (np.ndarray): already validated finite per-column values.
        - tol (float): the capacity separator's non-negative tolerance.

        Return
        --------
        - output (bool): whether only bindable rows need explicit load evaluation.
        """

        if not self._bindability_valid or self.fixed_loads != self._bindability_fixed_loads:
            return False
        # A nonbindable row has at most cap - fixed distinct claiming flights. Bound
        # each flight's POSITIVE mass: arbitrary public inputs may violate flight rows
        # or include negative values, which fractional_loads deliberately ignores.
        try:
            mass = max(
                (math.fsum(float(values[i]) for i in indices if values[i] > 0.0)
                 for indices in self._columns_by_flight.values()),
                default=0.0,
            )
        except OverflowError:
            return False
        # Twice the unit roundoff, with more terms than either accumulation, gives
        # a conservative bound for both flight sums and the original row sums.
        error = (len(values) + 2) * np.finfo(float).eps
        if error >= 0.25:
            return False
        denominator = math.nextafter(1.0 - error, -math.inf)
        flight_bound = math.nextafter(mass / denominator, math.inf)
        factor = math.nextafter(max(1.0, flight_bound) / denominator, math.inf)
        if not math.isfinite(factor):
            return False
        for capacity in self._claim_capacities:
            # Keep fixed integer loads exactly representable in the proof.
            if capacity > 2**52:
                return False
            bound = math.nextafter(float(capacity) * factor, math.inf)
            if bound > capacity + tol:
                return False
        return True

    @staticmethod
    def upper_bound(objective: float, best_reduced_costs: Iterable[float]) -> float:
        """The Lagrangian upper bound ``objective + sum max(0, reduced_cost)`` (maximize sense)."""

        return float(objective) + sum(max(0.0, float(value)) for value in best_reduced_costs)

    def objective_of(self, selection: Mapping[int, Column] | Iterable[Column]) -> float:
        """Total maximize-sense value ``sum(M - delay_s)`` of a selection's columns.

        Parameters
        ------------
        - selection (Mapping[int, Column] | Iterable[Column]): the chosen columns (a mapping's
          values are used).

        Return
        --------
        - output (float): the summed column value.
        """
        columns = selection.values() if isinstance(selection, Mapping) else selection
        return float(sum(self.params.M - column.delay_s for column in columns))

    def claim_loads(
        self,
        selection: Mapping[int, Column] | Iterable[Column],
    ) -> dict[RowKey, int]:
        """Return fixed plus integral loads, including unmaterialized rows.

        Parameters
        ------------
        - selection (Mapping[int, Column] | Iterable[Column]): the chosen columns; naming one
          flight twice raises ``ValueError``.

        Return
        --------
        - output (dict[RowKey, int]): total integer load per claimed row -- fixed loads plus
          one per selecting column.
        """

        columns = selection.values() if isinstance(selection, Mapping) else selection
        loads: Counter[RowKey] = Counter(self.fixed_loads)
        seen_flights: set[int] = set()
        for column in columns:
            if column.flight_id in seen_flights:
                raise ValueError(f"selection contains flight {column.flight_id} more than once")
            seen_flights.add(column.flight_id)
            for row in column.claims:
                loads[row] += 1
        return dict(loads)

    def violated_claim_rows(
        self,
        selection: Mapping[int, Column] | Iterable[Column],
    ) -> frozenset[RowKey]:
        """The rows a selection loads beyond their capacity.

        Parameters
        ------------
        - selection (Mapping[int, Column] | Iterable[Column]): the chosen columns.

        Return
        --------
        - output (frozenset[RowKey]): every row whose integral load exceeds its ``cap``
          (empty when the selection is claim-feasible).
        """
        loads = self.claim_loads(selection)
        return frozenset(row for row, load in loads.items() if load > self.row_index.cap(row))

    def is_claim_feasible(
        self,
        selection: Mapping[int, Column] | Iterable[Column],
    ) -> bool:
        """Whether every row this selection claims stays within its capacity.

        Only ``ValueError`` is answered with ``False``: ``claim_loads`` raises it for a
        selection naming one flight twice, a malformed selection rather than an over-capacity
        one, and the caller wants a verdict either way. ``KeyError`` deliberately propagates --
        ``RowIndex.cap`` raises it for an unregistered terminal, a configuration error whose
        own message names the fix; swallowing it would report that as "violates a capacity
        claim", sending the reader to the schedule when the terminal registry is what is wrong.

        Parameters
        ------------
        - selection (Mapping[int, Column] | Iterable[Column]): the chosen columns.

        Return
        --------
        - output (bool): True iff no claimed row exceeds its capacity.
        """

        try:
            return not self.violated_claim_rows(selection)
        except ValueError:
            return False

    def _can_add(self, column: Column, loads: Mapping[RowKey, int]) -> bool:
        """True if adding ``column`` keeps every row it claims within capacity given ``loads``."""
        return all(loads.get(row, 0) + 1 <= self.row_index.cap(row) for row in column.claims)

    def _sort_key_of(self, index: int) -> tuple[object, ...]:
        """Return and cache the canonical tie-break sort key for column ``index``."""
        cached = self._col_sort_keys[index]
        if cached is None:
            cached = _column_sort_key(self._columns[index])
            self._col_sort_keys[index] = cached
        return cached

    def _csr_arrays(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return contiguous CSR and greedy-order arrays for the current append-only column pool."""
        n_cols = len(self._columns)
        if self._cached_csr_n_cols != n_cols:
            if n_cols == 0:
                self._cached_csr_offsets = np.zeros(1, dtype=np.int32)
                self._cached_csr_indices = _EMPTY_I32
                self._cached_col_flight = _EMPTY_I32
                self._cached_col_obj = _EMPTY_F64
                self._cached_greedy_order = _EMPTY_I32
            else:
                self._cached_csr_offsets = np.asarray(self._csr_offsets, dtype=np.int32)
                self._cached_csr_indices = self._csr_indices_buf[:self._csr_nnz]
                self._cached_col_flight = np.asarray(self._col_flight_idx, dtype=np.int32)
                self._cached_col_obj = np.asarray(self._objectives, dtype=np.float64)
                self._cached_greedy_order = np.asarray(
                    sorted(
                        range(n_cols),
                        key=lambda index: (-self._objectives[index], self._sort_key_of(index)),
                    ),
                    dtype=np.int32,
                )
            self._cached_csr_n_cols = n_cols
        return (
            self._cached_csr_offsets,
            self._cached_csr_indices,
            self._cached_col_flight,
            self._cached_col_obj,
            self._cached_greedy_order,
        )

    def _initial_rem_caps(self) -> np.ndarray:
        """Build remaining integer row capacities over tracked CSR rows after ``fixed_loads``."""
        if not self._csr_row_caps:
            return _EMPTY_I32
        rem = np.asarray(self._csr_row_caps, dtype=np.int32).copy()
        columns_by_row = self._columns_by_row
        for row, load in self.fixed_loads.items():
            bucket = columns_by_row.get(row)
            if bucket is not None:
                rem[bucket.rid] -= int(load)  # type: ignore[attr-defined]
        return rem

    def _greedy_order(self) -> list[int]:
        """Column indices, best objective first, ties broken canonically.

        Shared by `round_heuristic`'s fill and `complete_selection` so the two greedy
        passes cannot drift apart on the ordering that decides what each one picks.
        """
        _, _, _, _, greedy_order = self._csr_arrays()
        return greedy_order.tolist()

    def complete_selection(self, pinned: Mapping[int, Column]) -> dict[int, Column]:
        """Keep ``pinned`` exactly, and fill every flight it does not name around it.

        A caller's warm start need not cover the batch -- ``astar_warm_start`` drops routes
        the flight graph cannot express -- and the flights it leaves out must not simply keep
        whatever column some other heuristic gave them: a handful of such leftovers can clash
        with the seeded columns and fail ``is_claim_feasible``, discarding the whole warm
        start. Re-picking those leftovers AROUND the pins is what keeps it usable.

        Raises ``ValueError`` when ``pinned`` is not itself feasible: this completes a warm
        start, it does not repair one, and quietly dropping offending pins would report a
        caller's infeasible schedule as an adopted incumbent.

        Parameters
        ------------
        - pinned (Mapping[int, Column]): flights to keep exactly; each key must equal its
          column's ``flight_id`` and each column must belong to this master.

        Return
        --------
        - output (dict[int, Column]): the pinned columns plus a claim-feasible greedy fill for
          the remaining flights, keyed by flight id in this master's order.
        """

        pinned_columns: dict[int, Column] = {}
        for raw_flight_id, column in pinned.items():
            flight_id = operator.index(raw_flight_id)
            if flight_id != column.flight_id:
                raise ValueError("pinned mapping key does not match column flight_id")
            try:
                index = self._column_indices[column]
            except KeyError as exc:
                raise ValueError("pinned contains a column outside this master") from exc
            pinned_columns[flight_id] = self._columns[index]
        loads: Counter[RowKey] = Counter(self.claim_loads(pinned_columns))
        over = [row for row, load in loads.items() if load > self.row_index.cap(row)]
        if over:
            raise ValueError(f"pinned selection violates {len(over)} capacity claims")

        if not self._columns:
            return {
                flight_id: pinned_columns[flight_id]
                for flight_id in self.flight_ids
                if flight_id in pinned_columns
            }
        csr_offsets, csr_indices, col_flight, col_obj, greedy_order = self._csr_arrays()
        rem_cap = self._initial_rem_caps()
        sel_by_flight = np.full(len(self.flight_ids), -1, dtype=np.int32)
        accepted = np.empty(len(self.flight_ids), dtype=np.int32)
        n_acc = 0
        columns_by_row = self._columns_by_row
        flight_to_idx = self._flight_to_idx
        for flight_id, column in pinned_columns.items():
            col_idx = self._column_indices[column]
            sel_by_flight[flight_to_idx[flight_id]] = col_idx
            accepted[n_acc] = col_idx
            n_acc += 1
            for row in column.claims:
                bucket = columns_by_row.get(row)
                if bucket is not None:
                    rem_cap[bucket.rid] -= 1  # type: ignore[attr-defined]
        _greedy_fill_csr(
            greedy_order, col_flight, col_obj, csr_offsets, csr_indices,
            rem_cap, sel_by_flight, accepted, n_acc,
        )
        columns = self._columns
        return {
            flight_id: columns[int(col_idx)]
            for flight_id, col_idx in zip(self.flight_ids, sel_by_flight, strict=True)
            if col_idx >= 0
        }

    def round_heuristic(
        self,
        x: Sequence[float],
        rng: np.random.Generator,
        n_tries: int | None = None,
    ) -> dict[int, Column]:
        """Randomized rounding followed by a claim-aware greedy fill.

        Runs ``n_tries`` independent rounding restarts and keeps the best claim-feasible
        selection, breaking ties by objective then a canonical signature so the result is
        deterministic.

        Parameters
        ------------
        - x (Sequence[float]): per-column LP values used as rounding probabilities (finite;
          length matches the pool).
        - rng (np.random.Generator): source of randomness for the restarts.
        - n_tries (int | None): number of restarts; ``None`` uses ``params.n_heuristic_tries``.

        Return
        --------
        - output (dict[int, Column]): the best selection found, keyed by flight id.
        """

        n_cols = len(self._columns)
        values = np.asarray(x, dtype=float)
        if values.shape != (n_cols,):
            raise ValueError("x has the wrong number of columns")
        if not np.all(np.isfinite(values)):
            raise ValueError("x must contain finite values")
        tries = self.params.n_heuristic_tries if n_tries is None else operator.index(n_tries)
        if tries < 1:
            raise ValueError("n_tries must be positive")
        epsilon = self.params.epsilon
        probabilities = np.clip(values, 0.0, 1.0)
        probabilities[probabilities <= epsilon] = 0.0
        probabilities[probabilities >= 1.0 - epsilon] = 1.0

        csr_offsets, csr_indices, col_flight, col_obj, greedy_order = self._csr_arrays()
        init_rem_cap = self._initial_rem_caps()
        forced = sorted(
            (index for index, value in enumerate(probabilities) if value >= 1.0),
            key=lambda index: (-values[index], self._sort_key_of(index)),
        )
        forced_arr = np.asarray(forced, dtype=np.int32) if forced else _EMPTY_I32
        is_forced = np.zeros(n_cols, dtype=np.uint8)
        if forced_arr.shape[0]:
            is_forced[forced_arr] = 1
        m_frac = int(np.count_nonzero((probabilities > 0.0) & (probabilities < 1.0)))

        n_flights = len(self.flight_ids)
        rem_cap_work = np.empty_like(init_rem_cap)
        sel_by_flight = np.empty(n_flights, dtype=np.int32)
        accepted_out = np.empty(n_flights, dtype=np.int32)
        objectives_list = self._objectives

        best_sel: np.ndarray | None = None
        best_objective = -math.inf
        best_signature: tuple[tuple[object, ...], ...] | None = None
        # PER-TRY OUTCOMES.  The stage has produced exactly one observable -- "no
        # improvement" -- across 192 tries at 2,000 flights, which cannot say whether a try
        # loses by stranding a single flight (each one costs a full M in
        # `_selection_objective`, 83x the mean per-flight delay) or by accumulating delay
        # across all of them.  Those want opposite fixes, and the counters are two appends.
        try_objectives: list[float] = []
        try_covered: list[int] = []
        for _ in range(tries):
            perm = rng.permutation(n_cols)
            if m_frac > 0:
                bg_state = rng.bit_generator.state
                draws = rng.random(m_frac)
            else:
                bg_state = None
                draws = _EMPTY_F64
            n_accepted, draw_cursor = _round_heuristic_try_csr(
                forced_arr, is_forced, perm, probabilities, greedy_order,
                col_flight, col_obj, csr_offsets, csr_indices, init_rem_cap,
                draws, rem_cap_work, sel_by_flight, accepted_out,
            )
            if m_frac > 0 and draw_cursor != m_frac:
                rng.bit_generator.state = bg_state
                if draw_cursor > 0:
                    rng.random(draw_cursor)
            objective = float(sum(objectives_list[int(accepted_out[pos])] for pos in range(n_accepted)))
            try_objectives.append(objective)
            try_covered.append(n_accepted)
            if objective > best_objective + 1e-9:
                best_sel = sel_by_flight.copy()
                best_objective = objective
                best_signature = None
            elif abs(objective - best_objective) <= 1e-9:
                cand_signature = tuple(self._sort_key_of(int(c)) for c in sel_by_flight if c >= 0)
                if best_sel is not None and best_signature is None:
                    best_signature = tuple(self._sort_key_of(int(c)) for c in best_sel if c >= 0)
                if best_signature is None or cand_signature < best_signature:
                    best_sel = sel_by_flight.copy()
                    best_objective = objective
                    best_signature = cand_signature
        # `n_forced` is the other half of the diagnosis: it is how much of the LP's
        # solution was integral enough to commit outright, so `n_forced == 0` means the
        # rounding had no LP guidance at all and every try was a near-uniform draw.
        self.last_round_stats = {
            "n_forced": len(forced),
            "n_columns": n_cols,
            "n_flights": n_flights,
            "try_objectives": tuple(try_objectives),
            "try_covered": tuple(try_covered),
        }
        if best_sel is None:
            return {}
        columns = self._columns
        return {
            flight_id: columns[int(col_idx)]
            for flight_id, col_idx in zip(self.flight_ids, best_sel, strict=True)
            if col_idx >= 0
        }

    def bc_round_heuristic(
        self,
        x: Sequence[float],
        rng: np.random.Generator,
        n_tries: int | None = None,
        *,
        deadline: float | None = None,
    ) -> dict[int, Column]:
        """Run Balakrishnan & Chandran alpha-quantile LP rounding with 1/2-flight swap polish.

        Parameters
        ------------
        - x (Sequence[float]): per-column LP weights aligned with the current pool.
        - rng (np.random.Generator): generator used for randomized ``alpha`` restarts.
        - n_tries (int | None): randomized restart budget (runs ``max(16, n_tries)`` randomized
          alpha trials; ``None`` uses ``params.n_heuristic_tries``).
        - deadline (float | None): optional monotonic ``time.perf_counter()`` cutoff.

        Return
        --------
        - output (dict[int, Column]): best claim-feasible integer schedule found.
        """
        from .bc_rounding import bc_round_heuristic

        return bc_round_heuristic(self, x, rng, n_tries=n_tries, deadline=deadline)

    def lns_heuristic(
        self,
        x: Sequence[float],
        rng: np.random.Generator,
        incumbent: Mapping[int, Column],
        destroy: int,
        n_tries: int | None = None,
        *,
        deadline: float = math.inf,
        lp_objective: float | None = None,
    ) -> dict[int, Column]:
        """Improve a feasible incumbent using LP-guided neighborhood repair.

        Sample flights whose current columns disagree most with the LP. Release
        one flight's claims, choose its highest-LP-weight alternative that fits,
        and restore the original if none fits. A trial can temporarily increase
        cost; only a better complete trial (or a deterministic equal-cost tie)
        is retained. Coverage and capacity feasibility are preserved.

        LP weights stay fixed throughout this call, so candidate lists are sorted
        once. Trials edit one reservation map and roll back rejected swaps instead
        of copying the fleet's full claim map on every try. A bounded joint repair
        first permits reservation exchanges that sequential swaps cannot perform.
        Stop heuristic work when the incumbent meets the restricted LP bound to
        the requested cost tolerance; global pricing certification is unchanged.
        """
        values = np.asarray(x, dtype=float)
        if values.shape != (len(self._columns),):
            raise ValueError("x has the wrong number of columns")
        if not np.all(np.isfinite(values)):
            raise ValueError("x must contain finite values")
        tries = self.params.n_heuristic_tries if n_tries is None else operator.index(n_tries)
        if tries < 1:
            raise ValueError("n_tries must be positive")
        if isinstance(destroy, bool):
            raise TypeError("destroy must be an integer")
        destroy = operator.index(destroy)
        if destroy < 1:
            raise ValueError("destroy must be positive")
        base: dict[int, Column] = {}
        for flight_id, column in incumbent.items():
            if flight_id != column.flight_id:
                raise ValueError("incumbent mapping key does not match column flight_id")
            if column not in self._column_indices:
                raise ValueError("incumbent contains a column outside this master")
            base[flight_id] = self._columns[self._column_indices[column]]
        if not self.is_claim_feasible(base):
            raise ValueError("incumbent violates a capacity claim")

        loads: Counter[RowKey] = Counter(self.fixed_loads)
        for column in base.values():
            loads.update(column.claims)
        # Compute lists lazily: a small neighborhood need not touch every flight.
        candidates_by_flight: dict[int, list[int]] = {}
        ranked: list[int] | None = None
        best = dict(base)
        best_objective = self.objective_of(best)
        best_signature: tuple[tuple[object, ...], ...] | None = None
        best_swaps = 0
        try_swaps: list[int] = []
        try_objectives: list[float] = []
        window = min(len(base), 4 * destroy)
        trial_solutions: set[tuple[int, ...]] = set()
        interrupted = False
        exhausted_full_neighborhood = False

        def pool_satisfied():
            cost = len(self.flight_ids) * self.params.M - best_objective
            return (lp_objective is not None and math.isfinite(lp_objective)
                    and lp_objective - best_objective
                    <= self.params.ip_gap * max(1.0, abs(cost)) + self.params.epsilon)

        joint_stats = {}
        if (base and not pool_satisfied() and self.params.lns_joint_time_limit_s > 0
                and time.monotonic() < deadline):
            from .lns import repair_neighborhood

            joint_started = time.monotonic()
            best, joint_stats = repair_neighborhood(
                self, values, best, loads, destroy,
                min(deadline, joint_started + self.params.lns_joint_time_limit_s),
            )
            joint_stats["elapsed_s"] = time.monotonic() - joint_started
            best_objective = self.objective_of(best)
            if joint_stats["improved"]:
                loads = Counter(self.claim_loads(best))
        for _ in range(tries if base else 0):
            if pool_satisfied():
                break
            if time.monotonic() >= deadline:
                interrupted = True
                break
            if ranked is None:
                ranked = sorted(best, key=lambda flight_id: (
                    -(1.0 - float(values[self._column_indices[best[flight_id]]])), flight_id,
                ))
            selected = dict(best)
            swaps: list[tuple[Column, Column]] = []
            released = [ranked[i] for i in sorted(
                rng.choice(window, size=min(destroy, window), replace=False)
            )]
            for flight_id in released:
                if time.monotonic() >= deadline:
                    interrupted = True
                    break
                previous = selected[flight_id]
                if flight_id not in candidates_by_flight:
                    candidates_by_flight[flight_id] = sorted(
                        (i for i in self._columns_by_flight.get(flight_id, ())
                         if values[i] > self.params.epsilon),
                        key=lambda i: (-values[i], _column_sort_key(self._columns[i])),
                    )
                for row in previous.claims:
                    loads[row] -= 1
                replacement = previous
                for index in candidates_by_flight[flight_id]:
                    column = self._columns[index]
                    if column != previous and self._can_add(column, loads):
                        replacement = column
                        break
                loads.update(replacement.claims)
                if replacement != previous:
                    selected[flight_id] = replacement
                    swaps.append((previous, replacement))
            objective = self.objective_of(selected)
            signature = tuple(
                _column_sort_key(selected[flight_id])
                for flight_id in self.flight_ids if flight_id in selected
            )
            try_swaps.append(len(swaps))
            try_objectives.append(objective)
            # Stable column indices distinguish schedule diversity from merely different
            # objective values; geometry and departure novelty are measured separately.
            trial_solutions.add(tuple(self._column_indices[selected[fid]] for fid in sorted(selected)))
            if objective > best_objective + 1e-9 or (
                abs(objective - best_objective) <= 1e-9
                and best_signature is not None and signature < best_signature
            ):
                best = selected
                best_objective = objective
                best_signature = signature
                best_swaps += len(swaps)
                ranked = None
            else:
                for previous, replacement in reversed(swaps):
                    for row in replacement.claims:
                        loads[row] -= 1
                    loads.update(previous.claims)
                # With the entire window released, sampling and sorting always
                # produce the same flight order. A rejected trial cannot change
                # the next repair, so repeating it does no useful work.
                if destroy >= window:
                    exhausted_full_neighborhood = True
                    break
            if interrupted:
                break
        self.last_round_stats = {
            "mode": "lns", "n_released": destroy, "n_window": window,
            "n_swapped_best": best_swaps + joint_stats.get("n_swapped", 0),
            "n_swapped_sequential": best_swaps,
            "n_swapped_max": max(try_swaps, default=0),
            "n_columns": len(self._columns), "n_flights": len(self.flight_ids),
            "try_objectives": tuple(try_objectives),
            "try_covered": (len(best),) * len(try_objectives),
            "n_unique_trial_solutions": len(trial_solutions),
            "best_objective": best_objective, "deadline_reached": interrupted,
            "joint_repair": joint_stats, "pool_gap_satisfied": pool_satisfied(),
            "covered_flights": len(best),
            "exhausted_full_neighborhood": exhausted_full_neighborhood,
        }
        return {flight_id: best[flight_id] for flight_id in self.flight_ids if flight_id in best}

    def set_heuristic(self, selection: Mapping[int, Column]) -> None:
        """Record a globally claim-feasible incumbent and backend warm-start vector.

        Parameters
        ------------
        - selection (Mapping[int, Column]): the incumbent; each key must equal its column's
          ``flight_id``, each column must belong to this master, and the whole selection must
          be claim-feasible (else ``ValueError``).

        Return
        --------
        - output (None): stores the incumbent and its 0/1 warm-start vector.
        """

        canonical: dict[int, Column] = {}
        warm = np.zeros(len(self._columns), dtype=float)
        for raw_flight_id, column in selection.items():
            flight_id = operator.index(raw_flight_id)
            if flight_id != column.flight_id:
                raise ValueError("heuristic mapping key does not match column flight_id")
            try:
                index = self._column_indices[column]
            except KeyError as exc:
                raise ValueError("heuristic contains a column outside this master") from exc
            if flight_id in canonical:
                raise ValueError(f"heuristic contains flight {flight_id} more than once")
            canonical[flight_id] = self._columns[index]
            warm[index] = 1.0
        if not self.is_claim_feasible(canonical):
            raise ValueError("heuristic selection violates a capacity claim")
        self._heuristic_selection = {
            flight_id: canonical[flight_id]
            for flight_id in self.flight_ids
            if flight_id in canonical
        }
        self._warm_start = warm

    def _selection_from_x(self, x: Sequence[float]) -> dict[int, Column]:
        """Decode a backend IP vector into one column per flight (raises on a double pick)."""
        values = np.asarray(x, dtype=float)
        if values.shape != (len(self._columns),):
            raise RuntimeError("backend returned an IP vector with the wrong shape")
        selection: dict[int, Column] = {}
        for index in sorted(
            (i for i, value in enumerate(values) if value > 0.5),
            key=lambda i: (-values[i], _column_sort_key(self._columns[i])),
        ):
            column = self._columns[index]
            if column.flight_id in selection:
                raise RuntimeError("backend IP solution selects multiple columns for one flight")
            selection[column.flight_id] = column
        return {
            flight_id: selection[flight_id]
            for flight_id in self.flight_ids
            if flight_id in selection
        }

    def solve_ip(
        self,
        heuristic: Mapping[int, Column] | None = None,
        *,
        deadline: float | None = None,
        budget_s: float | None = None,
        eager: bool = True,
        max_eager_rows: int | None = None,
        search: bool = True,
        lexicographic: bool = False,
    ) -> dict[int, Column]:
        """Solve the current binary RMP, separating claim rows until it is clean.

        ``eager`` materializes every bindable row FIRST (see
        :meth:`materialize_bindable_rows`), which is what turns the separation loop from a
        search into a confirmation. Per-round IP now uses this eager preparation too:
        it pays the row setup once, then carries the rows through later LP solves.
        ``eager=False`` retains lazy separation for experiments; short IP calls may
        otherwise spend their budget discovering missing capacity constraints.

        Two different clocks, kept separate because materializing is setup, not search:
        ``deadline`` is a hard absolute wall (the whole solve's) that never moves, and
        ``budget_s`` counts seconds of SOLVING, started only after materialization. Eager
        materialization is not cheap at scale (hundreds of thousands of rows, hundreds of
        seconds) and scales WITH the pool, so charging it to the solver's budget both starves
        the MILP and confounds any experiment varying pool size; ``last_ip_setup_s`` reports
        it instead of hiding it in the caller's elapsed time.

        Parameters
        ------------
        - heuristic (Mapping[int, Column] | None): if given, recorded as the incumbent and
          warm start via :meth:`set_heuristic` before solving.
        - deadline (float | None): absolute monotonic wall clock the solve must not cross.
        - budget_s (float | None): seconds of solving allowed after materialization, further
          clipped by ``deadline``.
        - eager (bool): materialize all bindable rows up front (default); ``False`` for the
          per-iteration calls inside the column-generation loop.
        - max_eager_rows (int | None): ceiling forwarded to :meth:`materialize_bindable_rows`.
        - search (bool): run the solver (default). ``False`` stops after the row preparation
          and returns the recorded incumbent with status ``"rows_only"``.
        - lexicographic (bool): if True, solve two-phase max-cardinality then max-welfare MIP.

        Return
        --------
        - output (dict[int, Column]): the selected column per flight; the recorded heuristic
          incumbent when the deadline is hit during separation or ``search`` is ``False``.
        """

        if heuristic is not None:
            self.set_heuristic(heuristic)
        if deadline is not None:
            deadline = float(deadline)
            if not math.isfinite(deadline):
                raise ValueError("IP deadline must be finite")
        setup_started = time.monotonic()
        self.last_ip_eager_rows = (
            self.materialize_bindable_rows(max_rows=max_eager_rows) if eager else 0
        )
        self.last_ip_setup_s = time.monotonic() - setup_started
        self.last_ip_rounds = 0
        if budget_s is not None:
            budget_s = float(budget_s)
            if not math.isfinite(budget_s) or budget_s <= 0.0:
                raise ValueError("IP budget must be finite and positive")
            # Starts NOW, after setup.  Still clipped by `deadline`, so a solve that has
            # already overrun its whole-run wall cannot buy time back through this.
            from_here = time.monotonic() + budget_s
            deadline = from_here if deadline is None else min(deadline, from_here)
        self.last_ip_objective = None
        self.last_ip_bound = None
        self.last_ip_status = None
        self.last_ip_optimal = None
        self.last_ip_trajectory = ()
        if not search:
            # The rows above are the step's only change to later master LPs: the search adds
            # no columns and the LP never reads its incumbent. Pricing does read the
            # incumbent, which here stays as recorded.
            selection = dict(self._heuristic_selection)
            self.last_ip_objective = self.objective_of(selection)
            self.last_ip_bound = math.inf
            self.last_ip_status = "rows_only"
            self.last_ip_optimal = False
            return selection
        original_time_limit_s = self._backend.time_limit_s
        try:
            while True:
                if deadline is not None:
                    remaining_s = deadline - time.monotonic()
                    if remaining_s <= 0.0:
                        selection = dict(self._heuristic_selection)
                        self.last_ip_objective = self.objective_of(selection)
                        self.last_ip_bound = math.inf
                        self.last_ip_status = "time_limit_separation"
                        self.last_ip_optimal = False
                        return selection
                    self._backend.time_limit_s = max(
                        1e-6,
                        min(original_time_limit_s, remaining_s),
                    )
                result = (
                    self._backend.solve_ip(self._warm_start, lexicographic=True)
                    if lexicographic
                    else self._backend.solve_ip(self._warm_start)
                )
                selection = self._selection_from_x(result.x)
                violated = self.violated_claim_rows(selection)
                if violated:
                    self.last_ip_rounds += 1
                    added = self.materialize_rows(violated)
                    if not added:
                        raise RuntimeError(
                            "backend returned an IP solution violating an existing row"
                        )
                    continue

                # HiGHS has no MIP start and may stop on the time cap with a weaker
                # incumbent.  Preserve the already feasible rounding incumbent.
                if self._heuristic_selection:
                    h_obj = self.objective_of(self._heuristic_selection)
                    s_obj = self.objective_of(selection)
                    if lexicographic:
                        keep_heur = len(self._heuristic_selection) > len(selection) or (
                            len(self._heuristic_selection) == len(selection)
                            and h_obj > s_obj + 1e-9
                        )
                    else:
                        keep_heur = h_obj > s_obj + 1e-9
                    if keep_heur:
                        selection = dict(self._heuristic_selection)
                self.last_ip_objective = self.objective_of(selection)
                self.last_ip_bound = max(self.last_ip_objective, float(result.upper_bound))
                self.last_ip_status = result.status
                self.last_ip_optimal = result.optimal
                self.last_ip_trajectory = getattr(self._backend, "last_ip_trajectory", ())
                return selection
        finally:
            self._backend.time_limit_s = original_time_limit_s

    def solve_ip_lazy_lexicographic(
        self,
        heuristic: Mapping[int, Column] | None = None,
        *,
        deadline: float | None = None,
        budget_s: float | None = None,
        active_col_indices: Iterable[int] = (),
        threads: int | None = None,
    ) -> dict[int, Column]:
        """Solve full-coverage Phase-2 lexicographic MIP via active-row seeding and ``cbLazy``.

        Builds a fresh vectorized Gurobi model over positive-objective columns with sparse
        equality flight rows without materializing all bindable capacity rows onto
        ``self._backend``. Seeds rows touched by the warm start, any capacity row overloaded
        by the union of the warm start, ``active_col_indices``, and each flight's top-4
        cheapest columns, then separates any remaining violated rows inside one B&B tree
        via ``cbLazy``. Falls back to eager :meth:`solve_ip(..., lexicographic=True)` when
        the backend is not Gurobi, the pool has no usable columns, or the warm start is not
        already full-coverage claim-feasible.

        Parameters
        ------------
        - heuristic (Mapping[int, Column] | None): optional claim-feasible MIP start.
        - deadline (float | None): hard absolute monotonic wall-clock cutoff.
        - budget_s (float | None): solve seconds allowed after matrix extraction and seeding,
          further clipped by ``deadline``.
        - active_col_indices (Iterable[int]): optional global column indices (e.g. from
          persisted Day-Raghavan cuts) included in the initial active-row conflict seed.
        - threads (int | None): optional Gurobi ``Threads`` override; defaults to
          :func:`gurobi_final_ip_threads`.

        Return
        --------
        - output (dict[int, Column]): claim-feasible selected column per flight.
        """
        if heuristic is not None:
            self.set_heuristic(heuristic)
        if deadline is not None:
            deadline = float(deadline)
            if not math.isfinite(deadline):
                raise ValueError("IP deadline must be finite")
        if budget_s is not None:
            budget_s = float(budget_s)
            if not math.isfinite(budget_s) or budget_s <= 0.0:
                raise ValueError("IP budget must be finite and positive")

        def _fallback_eager() -> dict[int, Column]:
            if self.backend_name == "gurobi" and threads is not None:
                model_bg = getattr(self._backend, "_model", None)
                raw_t = getattr(getattr(model_bg, "Params", None), "Threads", None)
                if isinstance(raw_t, int) and not isinstance(raw_t, bool):
                    model_bg.Params.Threads = int(threads)  # type: ignore[union-attr]
                    try:
                        return self.solve_ip(
                            None,
                            deadline=deadline,
                            budget_s=budget_s,
                            eager=True,
                            lexicographic=True,
                        )
                    finally:
                        model_bg.Params.Threads = raw_t  # type: ignore[union-attr]
            return self.solve_ip(
                None,
                deadline=deadline,
                budget_s=budget_s,
                eager=True,
                lexicographic=True,
            )

        if self.backend_name != "gurobi" or len(self._columns) == 0:
            return _fallback_eager()

        from .drift_pricing import extract_rmp_matrix

        setup_started = time.monotonic()
        rmp = extract_rmp_matrix(
            self,
            materialize_bindable=True,
            sync_backend=False,
            include_row_keys=False,
        )
        n_cols = int(rmp.objectives.size)
        pos_mask = rmp.objectives > 0.0
        pos_indices = np.flatnonzero(pos_mask)
        if pos_indices.size == 0:
            return _fallback_eager()
        col_f_pos = rmp.col_flight_idx[pos_indices]
        valid_pos = col_f_pos >= 0
        if not np.all(valid_pos):
            pos_indices = pos_indices[valid_pos]
            col_f_pos = col_f_pos[valid_pos]
        if pos_indices.size == 0:
            return _fallback_eager()
        usable_flight_idx = np.unique(col_f_pos)
        n_usable = int(usable_flight_idx.size)
        warm_vec = (
            np.rint(np.clip(self._warm_start, 0.0, 1.0)).astype(np.float64)
            if self._warm_start is not None
            else np.zeros(n_cols, dtype=np.float64)
        )
        ws_pos = warm_vec[pos_indices]
        warm_served = int(round(float(ws_pos.sum())))
        m_bind = int(rmp.a_cap.shape[0])
        if warm_served < n_usable:
            return _fallback_eager()
        if m_bind > 0 and not bool(
            np.all(np.asarray(rmp.a_cap @ warm_vec).ravel() <= rmp.cap_rhs + 1e-6)
        ):
            return _fallback_eager()

        a_pos = rmp.a_cap[:, pos_indices].tocsr()
        a_pos.sort_indices()
        obj_pos = rmp.objectives[pos_indices]
        hot_pos = ws_pos.copy()
        global_to_pos = np.full(n_cols, -1, dtype=np.int64)
        global_to_pos[pos_indices] = np.arange(pos_indices.size, dtype=np.int64)
        for col_idx in active_col_indices:
            ci = int(col_idx)
            if 0 <= ci < n_cols:
                pi = int(global_to_pos[ci])
                if pi >= 0:
                    hot_pos[pi] = 1.0
        order = np.argsort(-obj_pos, kind="mergesort")
        counts = np.zeros(len(self.flight_ids), dtype=np.int32)
        for pos_i in order:
            fi = int(col_f_pos[pos_i])
            if counts[fi] < 4:
                hot_pos[pos_i] = 1.0
                counts[fi] += 1
        if m_bind > 0:
            ws_loads = np.asarray(a_pos @ ws_pos).ravel()
            hot_loads = np.asarray(a_pos @ hot_pos).ravel()
            seed_rows = np.flatnonzero((ws_loads >= 0.5) | (hot_loads > rmp.cap_rhs + 1e-6))
        else:
            seed_rows = np.empty(0, dtype=np.int64)

        self.last_ip_eager_rows = int(seed_rows.size)
        self.last_ip_setup_s = time.monotonic() - setup_started
        self.last_ip_rounds = 0
        if budget_s is not None:
            from_here = time.monotonic() + budget_s
            deadline = from_here if deadline is None else min(deadline, from_here)
        self.last_ip_objective = None
        self.last_ip_bound = None
        self.last_ip_status = None
        self.last_ip_optimal = None
        self.last_ip_trajectory = ()

        if deadline is not None and deadline - time.monotonic() <= 0.0:
            selection = dict(self._heuristic_selection)
            self.last_ip_objective = self.objective_of(selection)
            self.last_ip_bound = math.inf
            self.last_ip_status = "time_limit_separation"
            self.last_ip_optimal = False
            return selection

        flight_row_map = np.full(len(self.flight_ids), -1, dtype=np.int32)
        flight_row_map[usable_flight_idx] = np.arange(n_usable, dtype=np.int32)
        f_rows_pos = flight_row_map[col_f_pos]
        f_pos = csr_matrix(
            (np.ones(pos_indices.size, dtype=np.float64), (f_rows_pos, np.arange(pos_indices.size))),
            shape=(n_usable, pos_indices.size),
        )
        gp = self._backend._gp  # type: ignore[attr-defined]
        grb = gp.GRB
        ip_threads = int(threads) if threads is not None else gurobi_final_ip_threads()
        is_large_pool = (m_bind > 200_000) or (n_usable > 500)
        m = _gurobi_model(gp, "colgen-lex-lazy-p2")
        try:
            m.Params.OutputFlag = 0
            m.Params.Threads = ip_threads
            m.Params.Seed = self._backend.seed  # type: ignore[attr-defined]
            m.Params.MIPGap = self._backend.ip_gap  # type: ignore[attr-defined]
            m.Params.LazyConstraints = 1
            m.ModelSense = grb.MAXIMIZE
            x_var = m.addMVar(int(pos_indices.size), vtype=grb.BINARY, obj=obj_pos)
            m.addMConstr(f_pos, x_var, grb.EQUAL, np.ones(n_usable, dtype=np.float64))
            if seed_rows.size > 0:
                m.addMConstr(a_pos[seed_rows], x_var, grb.LESS_EQUAL, rmp.cap_rhs[seed_rows])
            x_var.Start = ws_pos
            m.update()
            x_vars = x_var.tolist()
            added_rows = set(int(r) for r in seed_rows.tolist())
            lazy_added = 0
            trajectory: list[tuple[float, float, float]] = []
            best_seen = -math.inf
            p2_started = time.perf_counter()

            def _cb(cb_model: Any, where: int) -> None:
                nonlocal best_seen, lazy_added
                if where != grb.Callback.MIPSOL:
                    return
                sol = np.asarray(cb_model.cbGetSolution(x_vars), dtype=np.float64)
                viol = (
                    np.flatnonzero((a_pos @ sol) > rmp.cap_rhs + 1e-6)
                    if m_bind > 0
                    else np.empty(0, dtype=np.int64)
                )
                if viol.size > 0:
                    for r_pos in viol.tolist():
                        r_int = int(r_pos)
                        if r_int in added_rows:
                            continue
                        added_rows.add(r_int)
                        s_i = int(a_pos.indptr[r_int])
                        e_i = int(a_pos.indptr[r_int + 1])
                        cols_r = a_pos.indices[s_i:e_i]
                        cb_model.cbLazy(
                            gp.LinExpr([1.0] * int(cols_r.size), [x_vars[int(c)] for c in cols_r])
                            <= float(rmp.cap_rhs[r_int])
                        )
                        lazy_added += 1
                    return
                best_seen = max(best_seen, float(cb_model.cbGet(grb.Callback.MIPSOL_OBJ)))
                trajectory.append((
                    time.perf_counter() - p2_started,
                    best_seen,
                    float(cb_model.cbGet(grb.Callback.MIPSOL_OBJBND)),
                ))

            x_best_pos = ws_pos
            raw_p2_bound = math.inf
            p2_opt = False
            raw_status = "time_limit_no_incumbent"
            first_pass = True
            while True:
                if deadline is not None:
                    rem_now = deadline - time.monotonic()
                    if rem_now <= 1e-6:
                        raw_status = "status_9"
                        break
                    rem_now = max(1e-6, min(self._backend.time_limit_s, rem_now))
                else:
                    rem_now = max(1e-6, self._backend.time_limit_s)
                m.Params.TimeLimit = rem_now
                if first_pass and is_large_pool and rem_now >= 2.0:
                    p2_norel = 0.7 * rem_now if rem_now < 45.0 else min(90.0, 0.2 * rem_now)
                else:
                    p2_norel = 0.0
                m.Params.NoRelHeurTime = p2_norel
                first_pass = False
                m.optimize(_cb)
                if m.SolCount < 1:
                    raw_status = (
                        "time_limit_no_incumbent"
                        if m.Status == grb.TIME_LIMIT
                        else f"status_{m.Status}"
                    )
                    break
                x_sol_pos = np.rint(np.clip(np.asarray(x_var.X, dtype=np.float64), 0.0, 1.0))
                viol = (
                    np.flatnonzero((a_pos @ x_sol_pos) > rmp.cap_rhs + 1e-6)
                    if m_bind > 0
                    else np.empty(0, dtype=np.int64)
                )
                if viol.size == 0:
                    if int(round(float(x_sol_pos.sum()))) >= n_usable:
                        x_best_pos = x_sol_pos
                        raw_p2_bound = float(m.ObjBound)
                        if not math.isfinite(raw_p2_bound) or abs(raw_p2_bound) >= 0.5 * float(grb.INFINITY):
                            raw_p2_bound = math.inf
                        p2_opt = m.Status == grb.OPTIMAL
                        raw_status = "optimal" if p2_opt else f"status_{m.Status}"
                    else:
                        raw_status = f"status_{m.Status}"
                    break
                rem_rows = [int(r) for r in viol.tolist() if int(r) not in added_rows]
                if not rem_rows:
                    raise RuntimeError("lazy lexicographic MIP violated an already added row")
                m.addMConstr(a_pos[rem_rows], x_var, grb.LESS_EQUAL, rmp.cap_rhs[rem_rows])
                added_rows.update(rem_rows)
                lazy_added += len(rem_rows)
        finally:
            m.dispose()

        x_full = np.zeros(n_cols, dtype=np.float64)
        x_full[pos_indices] = x_best_pos
        selection = self._selection_from_x(x_full)
        if self.violated_claim_rows(selection):
            raise RuntimeError("lazy lexicographic MIP returned a claim-infeasible schedule")
        if self._heuristic_selection:
            h_obj = self.objective_of(self._heuristic_selection)
            s_obj = self.objective_of(selection)
            if len(self._heuristic_selection) > len(selection) or (
                len(self._heuristic_selection) == len(selection) and h_obj > s_obj + 1e-9
            ):
                selection = dict(self._heuristic_selection)
        objective = self.objective_of(selection)
        smaller_card_ub = float(max(0, n_usable - 1)) * float(np.max(obj_pos))
        global_bound = max(objective, raw_p2_bound, smaller_card_ub)
        is_opt = bool(p2_opt and smaller_card_ub <= objective + 1e-6)
        status = "optimal" if is_opt else (raw_status if raw_status != "optimal" else "lex_optimal_card")
        self.last_ip_objective = objective
        self.last_ip_bound = global_bound
        self.last_ip_status = status
        self.last_ip_optimal = is_opt
        self.last_ip_trajectory = tuple(trajectory)
        self.last_ip_rounds = lazy_added
        return selection


__all__ = [
    "BackendIpResult",
    "BackendLpResult",
    "BackendTimeout",
    "GurobiBackend",
    "HighsBackend",
    "LpBackend",
    "RestrictedMaster",
    "create_backend",
    "gurobi_final_ip_threads",
]
