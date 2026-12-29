"""Reduced-cost pricing for the single-level column-generation network.

The master problem is written as a maximization problem.  A route therefore
has reduced cost ``M - delay_s - capacity_duals - flight_dual`` and is useful
only when that value is positive.  The dynamic program below uses the same
integer clock as :mod:`.network`; every returned path is subsequently passed
through :func:`.network.column_claims`, which is the authoritative geometry,
budget, and claim-membership gate.

This is the *reference* implementation: one exact, dominance-pruned label search
in plain Python, which is what makes it readable and what makes it the oracle a
compiled or parallel pricing path would have to agree with.  It is also the whole
cost of a solve -- pricing dominates the LP by orders of magnitude -- so expect
minutes per iteration at scenario scale.  See :func:`price_flight` for the entry
point and the module-level constants for the pruning envelopes.

The cutoff a pricing call could assemble for free is not merely weak, it is
**structurally 0.0** -- free to the LP.  Every column reachable for free is already in
the master's pool, LP optimality forces those reduced costs ``<= 0``, and complementary
slackness pins the basic one at exactly ``0``; the only route to a positive cutoff is to
SEARCH for one (see :func:`_bootstrap_incumbent`).
"""

from __future__ import annotations

import bisect
import contextlib
import enum
import math
import os
import sys
import threading
import time
import weakref
import heapq
import itertools
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Set as AbstractSet
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Hashable, NamedTuple

import numpy as np

from ...config import SimConfig
from ...conflict import volumes_conflict
from ...types import FlightRequest, IntentStatus, as_terminal
from ...volumes import (
    column_dwell_s,
    enroute_detour_m,
    enroute_flown_m,
    enroute_reference_m,
    hover_reservation,
    terminal_radius,
)
from .. import hexgrid as hg
from ..turn_rule import path_turns_valid, turn_allowed_at
from ..route_geometry import (
    _fold_leg_s as _fold_leg_s,
    _terminal_fold_leg_s as _terminal_fold_leg_s,
)
from . import dp_prepare
from .network import (
    _MAX_ENDPOINT_CLAIMS,
    _LazyForbiddenHops,
    Cell,
    FlightGraph,
    RowKey,
    _certificate_key,
    _dwell_claims,
    _single_leg_intent_cfg,
    column_claims,
    record_claim_certificate,
    shifted_claims_are_exact,
    single_leg_hold_claims,
)
from .objective import DELAY_MODEL, CostModel, cost_model, evaluate_cost, level_altitude_s
from .translate import Column, column_to_intent, lattice_centerline
from .windows import (
    derive_cell_window,
    endpoint_claim_cells,
    endpoint_claim_steps,
    terminal_claim_steps,
    visit_rows,
)

if TYPE_CHECKING:
    from .dp_kernel import DagResult

_SCORE_EPS = 1e-12
# A column has to beat zero reduced cost by this much to count as improving.  Mirrors
# ``solver._REDUCED_COST_TOL`` -- the same threshold read from opposite sides of the call,
# so the two must stay equal.
_IMPROVING_RC_TOL = 1e-9
_RECOMPUTE_EPS = 1e-8
_EMPTY_ROWS: frozenset[RowKey] = frozenset()
# Debug guard for the canonicalization shortcuts: when set, every canonicalization that
# reused pre-check work is re-run on the untouched reference path and the two must agree
# bit for bit.  Read once at import so pool workers inherit it through their environment.
_CHECK_CANONICAL = os.environ.get("COLGEN_CHECK_CANONICAL") == "1"

class PricingTimeout(TimeoutError):
    """Raised when an exact pricing call reaches its caller-owned deadline."""


def _check_deadline(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        raise PricingTimeout("column pricing reached its wall-clock deadline")


@dataclass(frozen=True, slots=True)
class _PrefixSeries:
    """Dense prefix sums for one sparse row-key time series."""

    first_step: int
    prefix: tuple[float, ...]

    def range_sum(self, start: int, stop: int) -> float:
        """Return the sum over the half-open integer interval ``[start, stop)``."""

        if stop <= start or len(self.prefix) <= 1:
            return 0.0
        series_stop = self.first_step + len(self.prefix) - 1
        lo = min(max(start, self.first_step), series_stop)
        hi = min(max(stop, self.first_step), series_stop)
        if hi <= lo:
            return 0.0
        return self.prefix[hi - self.first_step] - self.prefix[lo - self.first_step]


def _prefix_series(values: Mapping[int, float]) -> _PrefixSeries:
    first = min(values)
    last = max(values)
    prefix = [0.0]
    running = 0.0
    for step in range(first, last + 1):
        running += values.get(step, 0.0)
        prefix.append(running)
    return _PrefixSeries(first, tuple(prefix))


class DualView:
    """Indexed view of non-negative master-row dual prices.

    Cell and terminal row values are converted once to dense per-resource
    prefix sums.  A visit-window or terminal interval query is consequently
    O(1); a customer endpoint query is O(number of claimed cells and levels).
    ``claim_cost`` retains the normalized mapping for the final de-duplicated
    reduced-cost recomputation.
    """

    __slots__ = (
        "_cell",
        "_cell_steps",
        "_duals",
        "_gpu_visit_prices",
        "_gpu_summary",
        "_max_negative_credit",
        "_offsets",
        "_terminal",
        "_terminal_steps",
    )

    def __init__(
        self,
        duals: Mapping[RowKey | tuple[Any, ...], float],
        cfg: SimConfig,
    ) -> None:
        """Normalize duals to per-resource prefix sums for O(1) window queries.

        Parameters
        ------------
        - duals (Mapping[RowKey | tuple, float]): raw master-row dual prices; non-``RowKey``
          keys are coerced and duplicate keys summed.
        - cfg (SimConfig): supplies the geometry-derived visit-window offsets.

        Return
        --------
        - output (None): builds the indexed view; raises ``ValueError`` on a non-finite dual.
        """
        normalized: dict[RowKey, float] = {}
        cell_values: dict[tuple[Cell, int], dict[int, float]] = {}
        terminal_values: dict[Hashable, dict[int, float]] = {}
        for raw_key, raw_value in duals.items():
            key = raw_key if isinstance(raw_key, RowKey) else RowKey(raw_key)
            value = float(raw_value)
            if not math.isfinite(value):
                raise ValueError(f"dual for row {key!r} must be finite, got {value!r}")
            # LP tolerances can expose a signed zero or a minute negative value.
            # Preserve it: backend sign normalization, not pricing, owns the
            # mathematical sign convention.
            normalized[key] = normalized.get(key, 0.0) + value
            if key.kind == "cell":
                bucket = cell_values.setdefault((key.cell_coord, key.level), {})
            else:
                bucket = terminal_values.setdefault(key.terminal_id, {})
            bucket[key.step] = bucket.get(key.step, 0.0) + value

        self._duals = normalized
        # One snapshot owns the lazy GPU cache; replacing LP prices creates a new view.
        self._gpu_visit_prices = None
        self._gpu_summary = None
        self._max_negative_credit = -math.fsum(min(0.0, value) for value in normalized.values())
        self._offsets = derive_cell_window(cfg)
        self._cell = {resource: _prefix_series(values) for resource, values in cell_values.items()}
        self._terminal = {
            terminal_id: _prefix_series(values) for terminal_id, values in terminal_values.items()
        }
        # The same buckets, kept rather than discarded, so a per-flight consumer
        # (`dp_prepare.prepare_duals`) can enumerate the resources IT owns instead of scanning
        # every global row -- an O(flights x rows) cost that grows with the master while each
        # flight stays the same size.
        #
        # These are the accumulated values, not a recomputation: `prefix[k+1] - prefix[k]`
        # would recover a DIFFERENT float, which `prepare_duals`' docstring forbids.  Tuples
        # rather than dicts because they are smaller and immutable, and pricing reads one view
        # from several flights concurrently.
        self._cell_steps = {
            resource: tuple(sorted(values.items())) for resource, values in cell_values.items()
        }
        self._terminal_steps = {
            terminal_id: tuple(sorted(values.items()))
            for terminal_id, values in terminal_values.items()
        }

    @property
    def offsets(self) -> tuple[int, int]:
        """The geometry-derived inclusive visit-window offsets."""

        return self._offsets

    def row_cost(self, key: RowKey | tuple[Any, ...]) -> float:
        """Return one normalized row dual, or zero for an unmaterialized row."""

        normalized = key if isinstance(key, RowKey) else RowKey(key)
        return self._duals.get(normalized, 0.0)

    def claim_cost(self, claims: Iterable[RowKey]) -> float:
        """Sum a de-duplicated claim collection in the master's maximize sense."""

        return math.fsum(self._duals.get(key, 0.0) for key in claims)

    def active_claims(self, claims: Iterable[RowKey]) -> frozenset[RowKey]:
        """Return the claim keys whose dual can affect a later union cost."""

        return frozenset(key for key in claims if self._duals.get(key, 0.0) != 0.0)

    def shift_terms(
        self, claims: Iterable[RowKey]
    ) -> tuple[tuple[tuple[Any, ...], int], ...]:
        """Pre-resolve a claim set for repeated integer-clock translation.

        Returns ``(key_prefix, base_step)`` pairs, where ``key_prefix + (step,)`` is a lookup
        key for ``_duals``.  Two facts make this exact rather than merely close:

        * ``RowKey`` is a plain ``tuple`` subclass, so the bare tuple written here hashes and
          compares equal to it -- the dict lookup is identical, it just skips
          ``RowKey.__new__``'s validation and its four ``operator.index`` calls.
        * Rows whose resource carries no dual at any step are dropped: they would contribute
          exactly ``0.0`` at every translation, and adding exact zeros cannot change an
          ``fsum``.

        Translation is injective (every row's step moves by the same delta), so no two rows
        collide into one and summing the terms is exactly summing the translated set.

        Parameters
        ------------
        - claims (Iterable[RowKey]): the canonical claim set to pre-resolve.

        Return
        --------
        - output (tuple[tuple[tuple, int], ...]): ``(key_prefix, base_step)`` pairs consumed
          by :meth:`shifted_claim_cost`.
        """

        terms: list[tuple[tuple[Any, ...], int]] = []
        for row in claims:
            if row.kind == "cell":
                q, r = row.cell_coord
                if (row.cell_coord, row.level) not in self._cell:
                    continue
                terms.append((("cell", q, r, row.level), row.step))
            else:
                if row.terminal_id not in self._terminal:
                    continue
                terms.append((("term", row.terminal_id), row.step))
        return tuple(terms)

    def shifted_claim_cost(
        self, terms: tuple[tuple[tuple[Any, ...], int], ...], delta_steps: int
    ) -> float:
        """Cost of a pre-resolved claim set translated by ``delta_steps``.

        Bit-identical to ``claim_cost(_shift_claims(claims, delta_steps))``: same
        values, same exact ``fsum``.
        """

        duals = self._duals
        return math.fsum(
            duals.get(prefix + (step + delta_steps,), 0.0) for prefix, step in terms
        )

    @property
    def max_negative_credit(self) -> float:
        """Largest possible RC gain from tiny negative backend-tolerance duals."""

        return self._max_negative_credit

    def visit_cost(self, cell: Cell, level: int, visit_step: int) -> float:
        """Sum every cell-row dual charged by a centre visit at ``visit_step``, in O(1).

        Parameters
        ------------
        - cell (Cell): the visited cell.
        - level (int): the visit's flight level.
        - visit_step (int): integer clock step of the centre visit.

        Return
        --------
        - output (float): summed dual over the visit window, or 0.0 if the cell carries none.
        """

        series = self._cell.get((cell, level))
        if series is None:
            return 0.0
        lo, hi = self._offsets
        return series.range_sum(visit_step + lo, visit_step + hi + 1)

@dataclass(frozen=True, slots=True)
class _Label:
    """One compressed DAG label; ``path`` also supplies deterministic ties."""

    score: float
    departure_step: int
    origin_lane_idx: int | None
    path: tuple[Cell, ...]
    origin_paid_rows: frozenset[RowKey]

    @property
    def hops(self) -> int:
        return len(self.path) - 1

    @property
    def tie_key(self) -> tuple[Any, ...]:
        return (
            self.hops,
            self.departure_step,
            -1 if self.origin_lane_idx is None else self.origin_lane_idx,
            self.path,
        )


@dataclass(frozen=True, slots=True)
class _Candidate:
    """A sink-reaching label ranked by its de-duplicated provisional RC.

    ``claims`` and ``dual_cost`` are the pre-check's row union for exactly this label and its
    ``fsum`` dual, already gated against the same ``forbidden_rows`` the caller certifies with.
    They equal what canonicalization would rebuild (same window helpers, level 0, same timing
    steps), so :func:`_canonical_candidate` reuses them; ``None`` makes it rebuild both.
    """

    reduced_cost: float
    delay_s: float
    label: _Label
    dest_lane_idx: int | None
    claims: frozenset[RowKey] | None = None
    dual_cost: float | None = None

    @property
    def tie_key(self) -> tuple[Any, ...]:
        return (
            self.label.hops,
            self.label.departure_step,
            -1 if self.label.origin_lane_idx is None else self.label.origin_lane_idx,
            -1 if self.dest_lane_idx is None else self.dest_lane_idx,
            self.label.path,
        )


def _prefer(new: _Label, old: _Label | None) -> bool:
    if old is None or new.score > old.score + _SCORE_EPS:
        return True
    return abs(new.score - old.score) <= _SCORE_EPS and new.tie_key < old.tie_key


def _visit_claims(
    cell: Cell,
    level: int,
    visit_step: int,
    offsets: tuple[int, int],
) -> frozenset[RowKey]:
    """Return the cell-capacity rows one visit to ``cell`` at ``visit_step`` claims.

    Parameters
    ------------
    - cell (Cell): the axial ``(q, r)`` cell being visited.
    - level (int): the flight level of the visit.
    - visit_step (int): the step at which the cell centre is reached.
    - offsets (tuple[int, int]): inclusive ``(lo, hi)`` window from :func:`derive_cell_window`.

    Return
    --------
    - output (frozenset[RowKey]): the cell rows ``visit_step+lo .. visit_step+hi`` at that
      cell and level.
    """
    q, r = cell
    return frozenset(
        RowKey.cell(q, r, level, row_step) for row_step in visit_rows(visit_step, offsets)
    )


def _rows_hit_forbidden(
    claims: Iterable[RowKey],
    forbidden: AbstractSet[RowKey],
    *,
    delta_steps: int = 0,
) -> bool:
    """``not _shift_claims(claims, delta_steps).isdisjoint(forbidden)``, without the set.

    The translated claim set is built purely to be asked a membership question, and building
    it costs one ``RowKey.__new__`` per row -- four ``operator.index`` calls each -- plus a
    frozenset.  ``RowKey`` is ``tuple.__new__(cls, ("cell", q, r, level, step))``, so the plain
    tuple written here hashes and compares equal to the ``RowKey`` it mirrors and the lookup is
    identical; and the walk stops at the first hit instead of translating every remaining row.

    ``tuple.__getitem__`` rather than the ``.kind`` / ``.step`` / ``.level`` properties, because
    each of those re-reads ``.kind`` to choose its index -- several attribute lookups per row on
    the hottest path in the greedy heuristic.

    Parameters
    ------------
    - claims (Iterable[RowKey]): the untranslated canonical claim set to test.
    - forbidden (AbstractSet[RowKey]): rows that must stay clear.
    - delta_steps (int): integer clock shift applied to each claim before the membership test.

    Return
    --------
    - output (bool): ``True`` if any shifted claim falls in ``forbidden``; ``False`` when
      ``forbidden`` is empty.
    """
    if not forbidden:
        return False
    if delta_steps == 0:
        return any(row in forbidden for row in claims)
    for row in claims:
        if tuple.__getitem__(row, 0) == "cell":
            key: tuple[Any, ...] = (
                "cell",
                tuple.__getitem__(row, 1),
                tuple.__getitem__(row, 2),
                tuple.__getitem__(row, 3),
                tuple.__getitem__(row, 4) + delta_steps,
            )
        else:
            key = ("term", tuple.__getitem__(row, 1), tuple.__getitem__(row, 2) + delta_steps)
        if key in forbidden:
            return True
    return False


def _visit_hits_forbidden(
    cell: Cell,
    level: int,
    visit_step: int,
    offsets: tuple[int, int],
    forbidden: AbstractSet[RowKey],
) -> bool:
    """``not _visit_claims(...).isdisjoint(forbidden)`` without materializing the window.

    Same identity as :func:`_rows_hit_forbidden`, applied to the per-visit cell window: this
    is called once per relaxed arc, so the frozenset it replaces was the single largest source
    of ``RowKey`` construction in ``find_feasible_column``.

    Parameters
    ------------
    - cell (Cell): the axial ``(q, r)`` cell being visited.
    - level (int): the flight level of the visit.
    - visit_step (int): the step at which the cell centre is reached.
    - offsets (tuple[int, int]): inclusive ``(lo, hi)`` window from :func:`derive_cell_window`.
    - forbidden (AbstractSet[RowKey]): rows that must stay clear.

    Return
    --------
    - output (bool): ``True`` if any of the visit's cell rows is in ``forbidden``; ``False``
      when ``forbidden`` is empty.
    """
    if not forbidden:
        return False
    q, r = cell
    return any(
        ("cell", q, r, level, row_step) in forbidden
        for row_step in visit_rows(visit_step, offsets)
    )


def _endpoint_claims(
    fg: FlightGraph,
    cfg: SimConfig,
    *,
    origin: bool,
    step: int,
    timing_steps: int,
    level: int = 0,
) -> frozenset[RowKey]:
    """Dwell rows one endpoint occupies, memoized on the graph.

    A pure function of ``(fg, origin, step, timing_steps, level)``, which is what makes the
    cache answer-neutral rather than a heuristic: the body reads only the request's two
    endpoints, the two terminals, ``fg.levels`` and ``cfg`` scalars, all fixed for the
    graph's life -- and every caller reaches this through :func:`price_flight` or
    :func:`find_feasible_column`, which refuse a ``cfg`` that is not ``fg._cfg``.  The
    redundancy it exploits is extreme: one sink proposal per ``(arrival step, hop count)``
    pair, so the reachable key space is far smaller than the number of sinks reaching it.

    Parameters
    ------------
    - fg (FlightGraph): the flight graph, supplying the endpoints, terminals, levels, and cache.
    - cfg (SimConfig): must be ``fg._cfg``; supplies the clock and geometry.
    - origin (bool): ``True`` for the origin endpoint, ``False`` for the destination.
    - step (int): the step at which the endpoint is occupied.
    - timing_steps (int): rebuilt-step count sizing the float-drift pad.
    - level (int): discrete cruise level index setting the climb/descent dwell duration.

    Return
    --------
    - output (frozenset[RowKey]): the dwell rows that endpoint occupies, memoized on the graph.
    """

    lv = int(level)
    key = (origin, step, timing_steps) if lv == 0 else (origin, step, timing_steps, lv)
    cache = fg._search_cache
    with cache.lock:
        hit = cache.endpoint_claims.get(key)
        if hit is not None:
            cache.endpoint_claims.move_to_end(key)
            return hit
    # Built outside the lock: it is a pure function, so two threads racing to fill the same
    # key compute equal sets and either may win.
    value = _endpoint_claims_uncached(
        fg, cfg, origin=origin, step=step, timing_steps=timing_steps, level=lv
    )
    with cache.lock:
        cache.endpoint_claims[key] = value
        cache.endpoint_claims.move_to_end(key)
        while len(cache.endpoint_claims) > _MAX_ENDPOINT_CLAIMS:
            cache.endpoint_claims.popitem(last=False)
    return value


def _call_endpoint_claims(
    fg: FlightGraph,
    cfg: SimConfig,
    *,
    origin: bool,
    step: int,
    timing_steps: int,
    level: int = 0,
) -> frozenset[RowKey]:
    """Invoke ``_endpoint_claims``, omitting ``level`` at 0 for 5-arg spy compatibility."""
    lv = int(level)
    if lv == 0:
        return _endpoint_claims(fg, cfg, origin=origin, step=step, timing_steps=timing_steps)
    return _endpoint_claims(fg, cfg, origin=origin, step=step, timing_steps=timing_steps, level=lv)


def _endpoint_claims_uncached(
    fg: FlightGraph,
    cfg: SimConfig,
    *,
    origin: bool,
    step: int,
    timing_steps: int,
    level: int = 0,
) -> frozenset[RowKey]:
    """Compute one endpoint's dwell rows.  The oracle :func:`_endpoint_claims` memoizes.

    Kept separate rather than inlined so a test can assert the cache reproduces it exactly
    over the whole reachable key space, instead of trusting the purity argument above.

    Parameters
    ------------
    - fg (FlightGraph): the flight graph, supplying the endpoints, terminals, and levels.
    - cfg (SimConfig): must be ``fg._cfg``; supplies the clock and geometry.
    - origin (bool): ``True`` for the origin endpoint, ``False`` for the destination.
    - step (int): the step at which the endpoint is occupied.
    - timing_steps (int): rebuilt-step count sizing the float-drift pad.
    - level (int): discrete cruise level index setting the climb/descent dwell duration.

    Return
    --------
    - output (frozenset[RowKey]): terminal rows when the endpoint is a terminal, else the cell
      rows the endpoint cylinder touches across its dwell.
    """

    point = fg.request.origin if origin else fg.request.dest
    terminal = fg.origin_terminal if origin else fg.dest_terminal
    z = fg.levels[int(level)]
    t0 = step * cfg.dt_s
    t1 = t0 + cfg.hover_time_s + column_dwell_s(point, terminal, cfg, z)
    if terminal is not None:
        return frozenset(
            RowKey.term(terminal.id, row_step) for row_step in terminal_claim_steps(t0, t1, cfg)
        )
    cells = endpoint_claim_cells(point, cfg.effective_hover_radius_m, cfg)
    steps = endpoint_claim_steps(t0, t1, cfg, timing_steps=timing_steps)
    levels = (*range(len(fg.levels)), -1) if fg.ground_pad_rows else range(len(fg.levels))
    claims = {
        RowKey.cell(q, r, row_level, row_step)
        for q, r in cells
        for row_level in levels
        for row_step in steps
    }
    claims.update(
        single_leg_hold_claims(fg, cfg, origin=origin, step=step, level=int(level))
    )
    return frozenset(claims)


def _origin_options(fg: FlightGraph) -> tuple[tuple[int | None, Cell, int], ...]:
    if fg.origin_terminal is None:
        return ((None, fg.origin_cell, 0),)
    return tuple(
        (index, lane.cell, lane.steps)
        for index, lane in enumerate(fg.origin_lanes)
        if lane.cell in fg.corridor_cells
    )


def _destination_options(fg: FlightGraph) -> dict[Cell, tuple[int | None, ...]]:
    if fg.dest_terminal is None:
        return {fg.dest_cell: (None,)}
    result: dict[Cell, list[int | None]] = {}
    for index, lane in enumerate(fg.dest_lanes):
        if lane.cell in fg.corridor_cells:
            result.setdefault(lane.cell, []).append(index)
    return {cell: tuple(indices) for cell, indices in result.items()}


def _distance_lower_bound(cell: Cell, destination_cells: AbstractSet[Cell]) -> int:
    """Admissible spatial distance without forcing a reverse graph traversal."""

    return min(hg.hex_distance(cell, destination) for destination in destination_cells)


def _shortest_cell_path(
    fg: FlightGraph,
    start: Cell,
    destination: Cell,
    *,
    deadline: float | None = None,
) -> tuple[Cell, ...] | None:
    """Return one deterministic shortest path using lazy, cached A* expansion.

    Parameters
    ------------
    - fg (FlightGraph): supplies ``outgoing_neighbors`` for lattice expansion.
    - start (Cell): the start cell.
    - destination (Cell): the goal cell.
    - deadline (float | None): ``time.monotonic`` deadline; ``None`` disables the check.

    Return
    --------
    - output (tuple[Cell, ...] | None): the cell path from ``start`` to ``destination``
      inclusive, or ``None`` when ``start == destination`` or no path exists. Raises
      ``PricingTimeout`` if ``deadline`` passes.
    """

    if start == destination:
        return None  # A column must contain a real lateral hop.
    turn_rule = fg.turn_below_90
    start_path = (start,)

    def state(path: tuple[Cell, ...]) -> Hashable:
        """Key a waypoint by its incoming link only when the turn rule limits its future."""
        return path[-2:] if turn_rule else path[-1]

    # (f=g+h, h, path, cell): preferring smaller h on equal f follows one
    # promising geodesic instead of breadth-expanding every equal-f cell.
    frontier: list[tuple[int, int, tuple[Cell, ...], Cell]] = [
        (hg.hex_distance(start, destination), hg.hex_distance(start, destination), start_path, start)
    ]
    best: dict[Hashable, tuple[int, tuple[Cell, ...]]] = {state(start_path): (0, start_path)}
    while frontier:
        _check_deadline(deadline)
        _estimate, _remaining, path, cell = heapq.heappop(frontier)
        distance = len(path) - 1
        if best.get(state(path)) != (distance, path):
            continue
        if cell == destination:
            return path
        for neighbour in sorted(fg.outgoing_neighbors(cell)):
            if turn_rule and distance and not turn_allowed_at(path[-2], cell, neighbour):
                continue
            next_distance = distance + 1
            next_path = (*path, neighbour)
            previous = best.get(state(next_path))
            if previous is not None and (
                previous[0] < next_distance
                or (previous[0] == next_distance and previous[1] <= next_path)
            ):
                continue
            best[state(next_path)] = next_distance, next_path
            remaining = hg.hex_distance(neighbour, destination)
            heapq.heappush(
                frontier,
                (next_distance + remaining, remaining, next_path, neighbour),
            )
    return None


def _path_claims(
    fg: FlightGraph,
    cfg: SimConfig,
    label: _Label,
    dest_lane_idx: int | None,
    endpoint_cache: dict[tuple[bool, int, int], frozenset[RowKey]] | None = None,
    visit_cache: dict[tuple[Cell, int], frozenset[RowKey]] | None = None,
    *,
    level: int = 0,
) -> frozenset[RowKey]:
    """Build the intended row union cheaply before canonical certification.

    Both caches memoize pure functions across a batch of candidates, and both exist
    because that batch overlaps far more than it looks:

    * ``endpoint_cache`` -- the two endpoint row sets depend only on
      ``(origin, step, timing_steps)`` for a fixed level, of which a batch has very few
      distinct values.
    * ``visit_cache`` -- sink proposals share path prefixes and corridor start steps,
      so ``(cell, visit_step)`` repeats heavily.

    Parameters
    ------------
    - fg (FlightGraph): the flight graph, supplying lanes, takeoff steps, and endpoints.
    - cfg (SimConfig): supplies the clock and the derived cell window.
    - label (_Label): the search label carrying the path, departure step, and hop count.
    - dest_lane_idx (int | None): the selected destination lane; ignored here (it changes
      geometry, not dwell-row membership).
    - endpoint_cache (dict | None): optional memo for endpoint row sets across a batch.
    - visit_cache (dict | None): optional memo for per-visit cell row sets across a batch.
    - level (int): discrete cruise level index.

    Return
    --------
    - output (frozenset[RowKey]): the intended row union (both endpoints plus every per-visit
      cell window) before canonical certification.
    """

    del dest_lane_idx  # The selected destination lane changes geometry, not dwell row membership.
    lv = int(level)
    origin_lane_steps = (
        0 if label.origin_lane_idx is None else fg.origin_lanes[label.origin_lane_idx].steps
    )
    corridor_start = label.departure_step + fg.takeoff_steps[lv] + origin_lane_steps

    def endpoints(origin: bool, step: int, timing_steps: int) -> frozenset[RowKey]:
        if endpoint_cache is None:
            return _call_endpoint_claims(
                fg, cfg, origin=origin, step=step, timing_steps=timing_steps, level=lv
            )
        key = (origin, step, timing_steps)
        cached = endpoint_cache.get(key)
        if cached is None:
            cached = _call_endpoint_claims(
                fg, cfg, origin=origin, step=step, timing_steps=timing_steps, level=lv
            )
            endpoint_cache[key] = cached
        return cached

    claims = set(endpoints(True, label.departure_step, 0))
    offsets = derive_cell_window(cfg)
    for offset, cell in enumerate(label.path):
        visit_step = corridor_start + offset
        if visit_cache is None:
            claims.update(_visit_claims(cell, lv, visit_step, offsets))
        else:
            key = (cell, visit_step)
            cached = visit_cache.get(key)
            if cached is None:
                cached = _visit_claims(cell, lv, visit_step, offsets)
                visit_cache[key] = cached
            claims.update(cached)
    arrival_step = corridor_start + label.hops
    claims.update(endpoints(False, arrival_step, label.hops))
    return frozenset(claims)


def _path_delay_s(
    fg: FlightGraph,
    cfg: SimConfig,
    label: _Label,
    model: CostModel = DELAY_MODEL,
    *,
    level: int = 0,
) -> float:
    """Compute the exact v1 delay ruler without building reservation volumes.

    Parameters
    ------------
    - fg (FlightGraph): supplies the request endpoints, terminals, and levels.
    - cfg (SimConfig): supplies the lattice geometry, clock, and nominal speed.
    - label (_Label): the label carrying the cell path and departure step.
    - model (CostModel): cost weights applied to the ground and air terms; defaults to
      ``DELAY_MODEL``.
    - level (int): discrete cruise level index.

    Return
    --------
    - output (float): the evaluated delay in the cost model's currency (ground delay plus
      en-route detour and excess altitude above ``flight_levels_m[0]``).
    """

    lv = int(level)
    radius = hg.circumradius(cfg)
    z = fg.levels[lv]
    points = [np.array([*hg.hex_center(q, r, radius), z]) for q, r in label.path]
    reference = enroute_reference_m(
        fg.request.origin,
        fg.request.dest,
        fg.origin_terminal,
        fg.dest_terminal,
        cfg,
    )
    flown = enroute_flown_m(
        points,
        fg.request.origin,
        fg.request.dest,
        fg.origin_terminal,
        fg.dest_terminal,
        cfg,
    )
    detour = enroute_detour_m(flown, reference)
    return evaluate_cost(
        model,
        ground_s=(label.departure_step - fg.base_step) * cfg.dt_s,
        air_detour_s=detour / cfg.nominal_speed_mps,
        altitude_s=level_altitude_s(cfg, lv),
    )


def _air_detour_lb_s(
    origin_fold_s: float,
    total_hops: int,
    dt_s: float,
    destination_fold_s: float,
    reference_time_s: float,
) -> float:
    """Unweighted air-detour floor for a route of ``total_hops`` arcs with exact folds.

    The one copy of this arithmetic: :func:`_arc_delay_lower_bound_s` and the cached
    completion bound in ``dp_prepare`` both call it, so the pruning bound cannot drift
    between them (term order is part of the bit-for-bit parity they rely on).

    Parameters
    ------------
    - origin_fold_s (float): the origin fold leg time in seconds.
    - total_hops (int): arcs flown plus admissible arcs still to fly.
    - dt_s (float): the clock step in seconds.
    - destination_fold_s (float): the destination fold leg time in seconds.
    - reference_time_s (float): the reference (geodesic) flight time in seconds.

    Return
    --------
    - output (float): ``max(0, folds + total_hops * dt_s - reference)`` in seconds.
    """

    flown_time_lb = origin_fold_s + total_hops * dt_s + destination_fold_s
    return max(0.0, flown_time_lb - reference_time_s)


def _arc_delay_lower_bound_s(
    *,
    ground_delay_s: float,
    origin_fold_s: float,
    hops: int,
    remaining_hops: int,
    destination_fold_s: float,
    reference_time_s: float,
    dt_s: float,
    folding_exact: bool,
    model: CostModel = DELAY_MODEL,
    altitude_s: float = 0.0,
) -> float:
    """Lower-bound canonical delay for every completion of one prefix.

    When both terminal folds retain their selected boundary cells, the raw
    centreline consists of the origin fold, one equal-length lattice arc per
    hop, and the destination fold.  ``remaining_hops`` lower-bounds the unflown
    arcs, while independently minimizing the destination fold can only weaken
    that bound.  Customer snap legs have the same additive form.

    That remaining-hop count is plain hex distance (:func:`_distance_lower_bound`),
    NOT a reverse traversal of the corridor: it ignores walls and corridor shape,
    so it is a relaxation of the true remaining distance and the bound stays
    admissible.  A real reverse BFS would be tighter wherever the corridor is
    non-convex, at the cost of one traversal per graph.

    A terminal lane inside its fold radius invalidates that decomposition: a
    later hop can be dropped by folding without increasing canonical flown
    distance.  The safe fallback is then the irrevocable ground delay.  The
    same fallback is required for a zero reference because
    ``enroute_detour_m`` deliberately defines its detour as zero.

    Parameters
    ------------
    - ground_delay_s (float): the prefix's irrevocable ground delay in seconds.
    - origin_fold_s (float): the origin fold leg time in seconds.
    - hops (int): hops already flown in the prefix.
    - remaining_hops (int): admissible lower bound on the unflown hops (plain hex distance).
    - destination_fold_s (float): the destination fold leg time in seconds.
    - reference_time_s (float): the reference (geodesic) flight time in seconds.
    - dt_s (float): the clock step in seconds.
    - folding_exact (bool): whether both terminal folds retain their boundary cells.
    - model (CostModel): cost weights for the ground and air terms; defaults to ``DELAY_MODEL``.

    Return
    --------
    - output (float): a lower bound on canonical delay over every completion of the prefix;
      falls back to the ground-only cost when ``folding_exact`` is False or the reference is
      non-positive.
    """

    if not folding_exact or reference_time_s <= 0.0:
        return (
            model.evaluate(ground_s=ground_delay_s)
            if altitude_s == 0.0
            else model.evaluate(ground_s=ground_delay_s, altitude_s=altitude_s)
        )
    air_detour_s = _air_detour_lb_s(
        origin_fold_s, hops + remaining_hops, dt_s, destination_fold_s, reference_time_s)
    return (
        model.evaluate(ground_s=ground_delay_s, air_detour_s=air_detour_s)
        if altitude_s == 0.0
        else model.evaluate(ground_s=ground_delay_s, air_detour_s=air_detour_s, altitude_s=altitude_s)
    )


def _shift_claims(claims: Iterable[RowKey], delta_steps: int) -> frozenset[RowKey]:
    """Translate a canonical claim set by an integer number of clock steps."""

    if delta_steps == 0:
        return frozenset(claims)
    shifted: set[RowKey] = set()
    for row in claims:
        if row.kind == "cell":
            q, r = row.cell_coord
            shifted.add(RowKey.cell(q, r, row.level, row.step + delta_steps))
        else:
            shifted.add(RowKey.term(row.terminal_id, row.step + delta_steps))
    return frozenset(shifted)


def _remember_certified_column(
    column: Column, fg: FlightGraph, model: CostModel, air_detour_s: float
) -> Column:
    """Recognize live certified objects without extending their lifetime."""
    cache = fg._search_cache.certified_columns
    lock = fg._search_cache.lock
    key = id(column)

    def discard(reference):
        # The registry may already contain a newer reference at the same object ID.
        # Capture only the registry, lock and integer key, never the column or graph.
        with lock:
            entry = cache.get(key)
            if entry is not None and entry[0] is reference:
                cache.pop(key)

    with lock:
        cache[key] = (weakref.ref(column, discard), model, air_detour_s)
    return column


def is_certified_column(column: Column, fg: FlightGraph, model: CostModel) -> bool:
    """Recognize an exact internally certified object, never an equal replacement.

    Parameters
    ------------
    - column: Immutable column object to look up.
    - fg: Graph owning the weak identity certification registry.
    - model: Objective weights required for the cached cost.

    Return
    --------
    - certified (bool): Whether this exact object was certified in that context.
    """
    with fg._search_cache.lock:
        entry = fg._search_cache.certified_columns.get(id(column))
    return entry is not None and entry[0]() is column and entry[1] == model


def certify_column(column: Column, fg: FlightGraph, cfg: SimConfig, model: CostModel) -> Column:
    """Validate foreign claims and cost once before accepting a pricing cutoff.

    Parameters
    ------------
    - column: Internal or imported immutable route to validate.
    - fg: Graph supplying the immutable request, domain and static walls.
    - cfg: Configuration used to build the graph; mismatches raise ValueError.
    - model: Current objective weights for canonical trajectory cost.

    Return
    --------
    - canonical (Column): Original object or corrected claims/cost copy, certified
      in this graph and objective. Invalid routes raise ValueError.
    """
    if cfg != fg._cfg:
        raise ValueError("certification requires the SimConfig used to build the flight graph")
    if is_certified_column(column, fg, model):
        return column
    intent_cfg = cfg if column.is_round_trip else _single_leg_intent_cfg(fg, cfg)
    intent = column_to_intent(column, fg.request, intent_cfg)
    if intent.status is not IntentStatus.ACCEPTED:
        raise ValueError("column does not translate to an accepted intent")
    claims = column_claims(column, fg, cfg, _intent=intent)
    cost = model.intent_cost(intent, cfg)
    canonical = column if claims == column.claims and cost == column.delay_s else replace(
        column, claims=claims, delay_s=cost)
    return _remember_certified_column(canonical, fg, model, intent.air_detour_m / cfg.nominal_speed_mps)


def _shifted_seed_incumbent(
    seed: Column,
    fg: FlightGraph,
    duals: DualView,
    pi_f: float,
    cfg: SimConfig,
    benefit: float,
    forbidden_rows: AbstractSet[RowKey],
    incumbent: tuple[float, Column] | None,
    *,
    deadline: float | None = None,
    model: CostModel = DELAY_MODEL,
) -> tuple[float, Column] | None:
    """Strengthen an incumbent by scanning time-translations of its seed path.

    The spatial path, endpoint lanes, wall verdict, and detour are invariant
    under an integer clock translation. Endpoint rounding at the actual clock
    must agree before translating claims; otherwise the candidate is canonically
    rebuilt before scoring. Cost uses the canonical air term and the new absolute
    lattice ground delay, preserving floating-point evaluation order.
    These columns are used only as certified lower bounds for the exact DAG;
    the prepass never proves optimality or replaces pricing.

    With non-negative duals, the first feasible translation that pays no dual
    dominates every later seed translation, so the scan may stop there.  A
    negative backend-tolerance dual disables that stopping rule.

    Parameters
    ------------
    - seed (Column): the seed column whose integer time-translations are scanned.
    - fg (FlightGraph): the flight graph, supplying the departure bounds and lanes.
    - duals (DualView): the dual view scoring each translation's rows.
    - pi_f (float): the flight's dual (``pi_f``).
    - cfg (SimConfig): supplies ``dt_s`` for the ground-delay term.
    - benefit (float): the per-flight benefit ``M``.
    - forbidden_rows (AbstractSet[RowKey]): rows that must stay clear.
    - incumbent (tuple[float, Column] | None): the current best ``(reduced_cost, column)`` to
      beat.
    - deadline (float | None): ``time.monotonic`` deadline; ``None`` disables the check.
    - model (CostModel): cost weights for the added ground delay; defaults to ``DELAY_MODEL``.

    Return
    --------
    - output (tuple[float, Column] | None): the strengthened ``(reduced_cost, column)`` when a
      better translation is found, else ``incumbent`` unchanged (possibly ``None``).
    """

    origin_lane_steps = (
        0 if seed.origin_lane_idx is None else fg.origin_lanes[seed.origin_lane_idx].steps
    )
    path_latest_departure = (
        fg.max_step
        - fg.takeoff_steps[seed.level]
        - origin_lane_steps
        - (len(seed.cell_path) - 1)
    )
    latest_departure = min(fg.latest_departure_step, path_latest_departure)
    best = incumbent
    # The scan asks each translation only for its dual cost and a disjointness verdict, then
    # throws the row set away; every translation that is not the winner was materialized for
    # nothing.  ``shift_terms`` resolves the seed's rows once so each step is a handful of
    # dict lookups instead of rebuilding a frozenset of RowKey objects.
    seed = certify_column(seed, fg, cfg, model)
    terms = duals.shift_terms(seed.claims)
    with fg._search_cache.lock:
        air_detour_s = fg._search_cache.certified_columns[id(seed)][2]
    best_delta: int | None = None
    best_delay_s = 0.0
    for departure_step in range(seed.departure_step + 1, latest_departure + 1):
        _check_deadline(deadline)
        delta_steps = departure_step - seed.departure_step
        exact_shift = shifted_claims_are_exact(seed, fg, cfg, departure_step)
        shifted = None
        if exact_shift:
            if _rows_hit_forbidden(seed.claims, forbidden_rows, delta_steps=delta_steps):
                continue
            dual_cost = duals.shifted_claim_cost(terms, delta_steps)
            if seed.is_round_trip:
                assert seed.return_departure_step is not None
                arr_1 = fg.outbound_arrival_step(
                    departure_step, seed.origin_lane_idx, len(seed.cell_path) - 1, seed.level
                )
                ret_dep = seed.return_departure_step + delta_steps
                ret_base = fg.return_base_step(arr_1, seed.level)
                ground_steps = (departure_step - fg.base_step) + (ret_dep - ret_base)
            else:
                ground_steps = departure_step - fg.base_step
            delay_s = evaluate_cost(
                model,
                ground_s=ground_steps * cfg.dt_s,
                air_detour_s=air_detour_s,
                altitude_s=level_altitude_s(cfg, seed.level, legs=2 if seed.is_round_trip else 1),
            )
        else:
            try:
                shifted_raw = replace(
                    seed,
                    departure_step=departure_step,
                    return_departure_step=(
                        None
                        if seed.return_departure_step is None
                        else seed.return_departure_step + delta_steps
                    ),
                )
                shifted = certify_column(shifted_raw, fg, cfg, model)
            except ValueError:
                continue
            if not shifted.claims.isdisjoint(forbidden_rows):
                continue
            dual_cost = duals.claim_cost(shifted.claims)
            delay_s = shifted.delay_s
        reduced_cost = model.reduced_cost(
            benefit=benefit, cost=delay_s, dual_cost=dual_cost, pi_f=pi_f
        )
        if best is None or reduced_cost > best[0] + _SCORE_EPS:
            best = (reduced_cost, shifted)  # fast-path column built once after the scan
            best_delta = delta_steps
            best_delay_s = delay_s
        if dual_cost == 0.0 and duals.max_negative_credit == 0.0 and delay_s >= seed.delay_s:
            break
    if best_delta is not None and best[1] is None:
        best = (
            best[0],
            Column(
                flight_id=seed.flight_id,
                departure_step=seed.departure_step + best_delta,
                level=seed.level,
                origin_lane_idx=seed.origin_lane_idx,
                dest_lane_idx=seed.dest_lane_idx,
                cell_path=seed.cell_path,
                delay_s=best_delay_s,
                claims=_shift_claims(seed.claims, best_delta),
                return_departure_step=(
                    None
                    if seed.return_departure_step is None
                    else seed.return_departure_step + best_delta
                ),
                return_origin_lane_idx=seed.return_origin_lane_idx,
                return_dest_lane_idx=seed.return_dest_lane_idx,
                return_cell_path=seed.return_cell_path,
            ),
        )
    if best is not None and best_delta is not None:
        _remember_certified_column(best[1], fg, model, air_detour_s)
    return best


def _root_bounds(topology, variants, envelopes, benefit: float, pi_f: float, dual_view):
    """``completion_can_compete``'s ``hop_rc_bound`` per root, for ranking.

    The gate already evaluates this expression for every surviving root; this reads out the
    NUMBER where ``can_compete`` returns only the verdict.  Nothing here is a new bound and
    nothing prunes: the value orders the bootstrap's root allowlist and has no effect on what
    any search explores, so it cannot discard a column.

    ``-inf`` for a root the envelope's own LENGTH rejects, which sorts it last.

    Parameters
    ------------
    - topology (PreparedTopology): supplies ``hex_remaining`` per corridor cell.
    - variants (PreparedVariants): the candidate roots (departure step, lane, cell, dual cost).
    - envelopes (CompletionEnvelopes): supplies ``_delay_envelope`` and ``_destination_cost``.
    - benefit (float): the per-flight benefit ``M``.
    - pi_f (float): the flight's dual (``pi_f``).
    - dual_view (DualView): supplies ``max_negative_credit``.

    Return
    --------
    - output (np.ndarray): per-root ``hop_rc_bound`` (float64), ``-inf`` for a root the
      envelope length rejects (sorts last); used only for ranking, never to prune.
    """

    n = int(variants.departure_step.size)
    out = np.full(n, -math.inf, dtype=np.float64)
    for i in range(n):
        lane_raw = int(variants.lane_idx[i])
        first_hops = max(1, int(topology.hex_remaining[int(variants.cell[i])]))
        delay_lbs, corridor_start = envelopes._delay_envelope(
            int(variants.departure_step[i]), None if lane_raw < 0 else lane_raw
        )
        if first_hops >= len(delay_lbs):
            continue
        destination_positive = envelopes._destination_cost(
            corridor_start + first_hops, first_hops
        )
        if not math.isfinite(destination_positive):
            continue
        paid_positive = max(0.0, float(variants.start_dual_cost[i]))
        out[i] = (
            benefit - pi_f - delay_lbs[first_hops]
            - max(paid_positive, destination_positive)
            + dual_view.max_negative_credit
        )
    return out


def _bootstrap_incumbent(
    fg: FlightGraph,
    dual_view: DualView,
    pi_f: float,
    cfg: SimConfig,
    benefit: float,
    forbidden_rows: AbstractSet[RowKey],
    model: CostModel,
    *,
    incumbent: tuple[float, Column] | None,
    roots: int,
    search_single_root: bool = False,
    ranking: str = "score",
    method: str = "dp",
    max_labels: int = 20000,
    deadline: float | None = None,
    preparation: dp_prepare.PricingPreparation | None = None,
    level: int = 0,
    _diag: dict[str, Any] | None = None,
) -> tuple[float, Column] | None:
    """Find an achievable reduced-cost cutoff over a few ranked start options.

    Parameters
    ------------
    - fg, dual_view, pi_f, cfg, benefit, forbidden_rows, model: Pricing subproblem.
    - incumbent: Previously certified reduced cost and column, or None.
    - roots (int): Number of start options selected by the ranking.
    - method (str): Goal-directed warm start plus restricted DP (astar), or DP alone (dp).
    - max_labels (int): Expansion limit for the goal-directed heuristic.
    - deadline: Caller-owned monotonic deadline.
    - level (int): Discrete flight-level index for this bootstrap pass.
    - _diag (dict[str, Any] | None): Optional accumulator for aggregated kernel and fallback
      diagnostics across multi-search callers.

    Return
    --------
    - incumbent: Improved, canonically certified cutoff, or the original incumbent.

    The heuristic only supplies a feasible route. Restricted DP refines its cutoff:
    an exhausted heuristic or a weak first goal must not leave the full search with
    worse pruning than the DP-only bootstrap. The unrestricted DP retains every root
    and certifies the final optimum; heuristic labels never enter either exact search.
    """

    _LAST_SEARCH.update(n_labels=0, bootstrap_goal_labels=0, bootstrap_goal_s=0.0,
                        bootstrap_dp_labels=0,
                        bootstrap_goal_native=False, bootstrap_goal_decline_reason=None,
                        bootstrap_goal_sinks_skipped=0, bootstrap_goal_sinks_asked=0)

    # Rank ONCE, here, and hand the result to whichever search runs.  `prepare_variants` is
    # pure Python -- `dp_prepare` has no numba anywhere -- so this works identically on a
    # numba-less install, which is what keeps `--reference-baseline` a real gate rather than
    # a second code path.  `prepared_for` is memoized per graph, so the packing is not
    # rebuilt for this.
    lv = int(level)
    if preparation is not None:
        preparation.check(fg, cfg, dual_view, benefit, pi_f, model, forbidden_rows, level=lv)
    topology, rows = (dp_prepare.prepared_for(fg, cfg, level=lv) if preparation is None
                      else preparation.topology_rows)
    if not (topology.ok and rows.ok):
        # Both searches decline this graph too, so skipping here keeps them symmetric.
        return incumbent
    # WITH `envelopes`, which is not optional.  The ranking has to happen over the same gated
    # set the restricted search will see, or the top-scoring root can be one
    # `completion_can_compete` rejects -- the allowlist then names a root the search
    # immediately discards, `prepare_variants` returns EMPTY, and the bootstrap silently does
    # nothing while still costing its own setup.  The failure is invisible -- no crash, a
    # successful `(-inf, None)`, the incumbent handed straight back.
    envelopes = preparation.envelopes(incumbent, deadline) if preparation else dp_prepare.CompletionEnvelopes(
        fg,
        cfg,
        dual_view,
        benefit=benefit,
        pi_f=pi_f,
        model=model,
        forbidden_rows=forbidden_rows,
        incumbent=incumbent,
        deadline=deadline,
        level=lv,
    )
    variants = dp_prepare.prepare_variants(
        fg,
        cfg,
        dual_view,
        topology,
        rows,
        benefit=benefit,
        pi_f=pi_f,
        cost_cutoff=None if incumbent is None else incumbent[0],
        model=model,
        forbidden_rows=forbidden_rows,
        envelopes=envelopes,
        preparation=preparation,
        level=lv,
    )
    if variants.departure_step.size == 0 or (
        variants.departure_step.size == 1 and not search_single_root
    ):
        # Nothing to bootstrap FROM: with one root the bootstrap IS the search.
        return incumbent
    # Descending, STABLE, so ties resolve by `prepare_variants`' insertion order --
    # `(departure, lane)` ascending -- and the selection is a pure function of the graph,
    # the duals and the incumbent.  It has to be, or the two searches could be handed
    # different allowlists and the whole symmetry argument goes with it.
    #
    # `ranking` picks WHAT to sort on, and the two options are `g` versus `g + h`:
    #
    #   "score"  `variants.score` = -w_ground*ground_delay - w_air*origin_leg
    #                               - start_dual_cost.  Cost already incurred at the root, with
    #            no lookahead.
    #   "bound"  `_root_bounds` below: `completion_can_compete`'s own `hop_rc_bound` at the
    #            root's minimum feasible hop count -- an UPPER bound on what the root can
    #            ACHIEVE, already computed for every surviving root by the gate above.
    #
    # They rank identically whenever every root shares one lane geometry, because then the only
    # thing separating roots is departure time and both collapse to "depart earlier".  They
    # diverge on multi-lane flights: `score` charges `-w_air*origin_leg`, so it demotes long
    # lanes outright; `bound` charges `-delay_lbs[h0]` with `h0 = hex_remaining[root cell]`, so
    # it accounts for where the lane LEAVES you relative to the destination.
    if ranking == "bound":
        key = _root_bounds(topology, variants, envelopes, benefit, pi_f, dual_view)
    else:
        key = variants.score
    order = np.argsort(-key, kind="stable")[:roots]
    keep = frozenset(
        (int(variants.departure_step[i]), int(variants.lane_idx[i])) for i in order
    )
    goal_labels = 0
    goal_s = 0.0
    if _diag is None:
        _LAST_SEARCH.update(
            bootstrap_goal_labels=0,
            bootstrap_goal_s=0.0,
            bootstrap_dp_labels=0,
        )
    if method == "astar":
        if _diag is not None:
            _LAST_SEARCH.update(
                n_labels=0,
                bootstrap_goal_native=None,
                bootstrap_goal_decline_reason=None,
                bootstrap_goal_sinks_skipped=0,
                bootstrap_goal_sinks_asked=0,
                bootstrap_goal_fallback_s=0.0,
            )
        goal_started = time.perf_counter()
        try:
            incumbent = _goal_directed_bootstrap(
                fg, dual_view, pi_f, cfg, benefit, forbidden_rows, model,
                variants, order, topology, envelopes, incumbent=incumbent,
                max_labels=max_labels, deadline=deadline,
                preparation=preparation,
            )
        finally:
            goal_s = time.perf_counter() - goal_started
            if _diag is not None:
                if _LAST_SEARCH.get("bootstrap_goal_native") is not None:
                    goal_labels = _absorb_goal_search_fields(_diag, goal_s)
                else:
                    _diag["bootstrap_goal_s"] += goal_s
            else:
                goal_labels = int(_LAST_SEARCH.get("n_labels", 0))
                _LAST_SEARCH.update(bootstrap_goal_labels=goal_labels, bootstrap_goal_s=goal_s)
    _LAST_SEARCH["n_labels"] = 0
    if _diag is not None:
        _reset_last_search_kernel_fields()
    try:
        outcome = _best_column_compiled(
            fg,
            dual_view,
            pi_f,
            cfg,
            benefit,
            forbidden_rows,
            incumbent=incumbent,
            deadline=deadline,
            model=model,
            keep_roots=keep,
            record_budget=False,
            preparation=preparation,
            level=lv,
        )
    finally:
        if _diag is not None:
            _absorb_last_search_kernel_fields(_diag, is_bootstrap_dp=True)
        else:
            _LAST_SEARCH["bootstrap_dp_labels"] = int(_LAST_SEARCH.get("n_labels", 0))
    if isinstance(outcome, Declined):
        # `roots` roots rather than the whole window, so the reference is affordable here in
        # a way it is not for the main search.
        _fb_boot_started: float | None = None
        if _diag is not None:
            _KERNEL_STATS["fell_back"] += 1
            _KERNEL_STATS[f"declined_{outcome.value}"] += 1
            _diag["declined"] = True
            _diag["declined_reason"] = outcome.value
            if outcome == Declined.DEADLINE:
                _check_deadline(deadline)
            _fb_boot_started = time.perf_counter()
        try:
            outcome = _best_column(
                fg,
                dual_view,
                pi_f,
                cfg,
                benefit,
                forbidden_rows,
                seed=False,
                incumbent=incumbent,
                deadline=deadline,
                model=model,
                keep_roots=keep,
                level=lv,
            )
        finally:
            if _diag is not None and _fb_boot_started is not None:
                _diag["fallback_s"] += time.perf_counter() - _fb_boot_started
    if _diag is None:
        _LAST_SEARCH.update(bootstrap_goal_labels=goal_labels, bootstrap_goal_s=goal_s)
    score, column = outcome
    if column is None:
        return incumbent
    if incumbent is not None and score <= incumbent[0] + _SCORE_EPS:
        return incumbent
    return score, column


def _goal_directed_bootstrap(
    fg, duals, pi_f, cfg, benefit, forbidden_rows, model,
    variants, order, topology, envelopes, *, incumbent, max_labels, deadline,
    preparation=None,
):
    """Run the bounded native heuristic, retaining the Python oracle on explicit decline.

    Parameters
    ------------
    - fg, duals, pi_f, cfg, benefit, forbidden_rows, model: Fixed pricing subproblem.
    - variants, order, topology, envelopes: Ranked roots and this stage's pruning bounds.
    - incumbent, max_labels, deadline: Certified cutoff and heuristic work/time limits.
    - preparation: Optional invocation-local packed inputs shared with both DP stages.

    Return
    --------
    - incumbent: Canonically certified improvement or the original cutoff.
    """
    _check_deadline(deadline)
    native = None
    if _dp_kernel() is not None:
        try:
            from .bootstrap_kernel import goal_directed_bootstrap as native
        except ImportError:
            pass
    diagnostics = dict(native_used=False, decline_reason="numba unavailable")
    if native is not None:
        packed = {}
        if preparation is not None:
            preparation.check(fg, cfg, duals, benefit, pi_f, model, forbidden_rows)
            packed = dict(prepared_rows=preparation.topology_rows[1],
                          prepared_duals=preparation.duals,
                          prepared_forbidden=preparation.forbidden)
        try:
            result = native(
                fg, duals, pi_f, cfg, benefit, forbidden_rows, model,
                variants, order, topology, envelopes, incumbent=incumbent,
                max_labels=max_labels, deadline=deadline, diagnostics=diagnostics, **packed,
            )
        except PricingTimeout:
            if diagnostics.get("native_used"):
                _LAST_SEARCH.update(
                    n_labels=int(diagnostics.get("expanded", 0)),
                    bootstrap_goal_native=True,
                    bootstrap_goal_decline_reason=None,
                    bootstrap_goal_sinks_skipped=int(diagnostics.get("sinks_skipped", 0)),
                    bootstrap_goal_sinks_asked=int(diagnostics.get("sinks_asked", 0)),
                    bootstrap_goal_fallback_s=0.0,
                )
            raise
        if result is not None:
            incumbent, expanded = result
            _LAST_SEARCH.update(n_labels=expanded, bootstrap_goal_native=True,
                                bootstrap_goal_decline_reason=None,
                                bootstrap_goal_sinks_skipped=int(diagnostics.get("sinks_skipped", 0)),
                                bootstrap_goal_sinks_asked=int(diagnostics.get("sinks_asked", 0)),
                                bootstrap_goal_fallback_s=0.0)
            return incumbent
    _LAST_SEARCH.update(bootstrap_goal_native=False,
                        bootstrap_goal_decline_reason=diagnostics["decline_reason"],
                        bootstrap_goal_sinks_skipped=0,
                        bootstrap_goal_sinks_asked=0,
                        bootstrap_goal_fallback_s=0.0)
    _py_goal_started = time.perf_counter()
    try:
        return _goal_directed_bootstrap_python(
            fg, duals, pi_f, cfg, benefit, forbidden_rows, model,
            variants, order, topology, envelopes, incumbent=incumbent,
            max_labels=max_labels, deadline=deadline,
        )
    finally:
        _LAST_SEARCH["bootstrap_goal_fallback_s"] = time.perf_counter() - _py_goal_started


def _goal_directed_bootstrap_python(
    fg, duals, pi_f, cfg, benefit, forbidden_rows, model,
    variants, order, topology, envelopes, *, incumbent, max_labels, deadline,
):
    """Find a certified cutoff with bounded best-first search over ranked roots.

    Parameters
    ------------
    - variants, order: Prepared start options and their selected ranking.
    - max_labels (int): Maximum expanded labels across the heuristic search.
    - incumbent: Achievable reduced cost and column, or None.
    - deadline: Caller-owned monotonic deadline.

    Return
    --------
    - incumbent: Best certified route found, retaining the input on failure.

    Only a canonically checked route leaves this heuristic. Its queue order, label
    limit and early exit cannot certify optimality; the unrestricted DP still runs.
    """

    lv = int(topology.level)
    fg_level = fg.for_level(lv)
    destinations = _destination_options(fg_level)
    remaining_cache = {}
    offsets = duals.offsets
    recent_depth = max(2, offsets[1] - offsets[0])
    revisit_depth = offsets[1] - offsets[0]
    serial = itertools.count()
    expanded = 0
    certify = _sink_certifier(fg, duals, pi_f, cfg, benefit, forbidden_rows, model,
                             deadline=deadline, level=lv)

    def remaining(cell):
        """Memoize the distance used only for queue order and the hop ceiling."""
        if cell not in remaining_cache:
            remaining_cache[cell] = _distance_lower_bound(cell, destinations)
        return remaining_cache[cell]

    try:
        for root in order:
            _check_deadline(deadline)
            departure = int(variants.departure_step[root])
            lane_raw = int(variants.lane_idx[root])
            lane = None if lane_raw < 0 else lane_raw
            cell_index = int(variants.cell[root])
            cell = (int(topology.cell_q[cell_index]), int(topology.cell_r[cell_index]))
            start = int(variants.start_step[root])
            origin_rows = _call_endpoint_claims(
                fg, cfg, origin=True, step=departure, timing_steps=0, level=lv
            )
            paid_rows = origin_rows | _visit_claims(cell, lv, start, offsets)
            paid_lookup = {(r.cell_coord, r.step): duals.row_cost(r)
                           for r in paid_rows if r.kind == "cell" and r.level == lv}
            paid_cells = {c for c, _step in paid_lookup}
            delay_bounds, _corridor_start = envelopes._delay_envelope(departure, lane)

            def priority(hops, distance, paid):
                """Rank by a completion estimate; only certification supplies a cutoff."""
                total = max(1, hops + distance)
                if total >= len(delay_bounds):
                    return math.inf
                destination_cost = envelopes._destination_cost(start + total, total)
                return float(delay_bounds[total]) + max(paid, destination_cost)

            initial_paid = duals.claim_cost(paid_rows)
            frontier = [(priority(0, remaining(cell), initial_paid), remaining(cell),
                         next(serial), start, (cell,), initial_paid, False)]
            best_paid = {}
            while frontier and expanded < max_labels:
                _check_deadline(deadline)
                _bound, _distance, _serial, step, path, paid, finished = heapq.heappop(frontier)
                if finished:
                    for dest_lane in destinations[path[-1]]:
                        candidate = certify(incumbent, departure, lane, dest_lane, step, path)
                        if candidate is not None:
                            return candidate
                    continue
                expanded += 1
                hops = len(path) - 1
                if hops >= fg.max_air_hops or step >= fg.max_step:
                    continue
                recent = path[-recent_depth:]
                for neighbor in fg_level.outgoing_neighbors(path[-1]):
                    if revisit_depth and neighbor in path[-revisit_depth:]:
                        continue
                    if fg.turn_below_90 and hops and not turn_allowed_at(path[-2], path[-1], neighbor):
                        continue
                    distance = remaining(neighbor)
                    next_step = step + 1
                    if hops + 1 + distance > fg.max_air_hops or next_step + distance > fg.max_step:
                        continue
                    finish = neighbor in destinations and fg_level.hop_allowed_for_role(
                        path[-1], neighbor, first=hops == 0, last=True)
                    onward = fg_level.hop_allowed_for_role(path[-1], neighbor, first=hops == 0, last=False)
                    if not (finish or onward) or _visit_hits_forbidden(neighbor, lv, next_step, offsets, forbidden_rows):
                        continue
                    visit = duals.visit_cost(neighbor, lv, next_step)
                    if neighbor in paid_cells:
                        visit -= math.fsum(paid_lookup.get((neighbor, t), 0.0)
                                           for t in visit_rows(next_step, offsets))
                    new_paid = paid + visit
                    new_path = (*path, neighbor)
                    bound = priority(hops + 1, distance, new_paid)
                    if finish:
                        heapq.heappush(frontier, (bound, 0, next(serial), next_step, new_path, new_paid, True))
                    if onward:
                        first_hop = new_path[:2] if fg.static_walls and fg.origin_terminal is not None else ()
                        state = (neighbor, next_step, (*recent, neighbor)[-recent_depth:], first_hop)
                        if new_paid < best_paid.get(state, math.inf) - _SCORE_EPS:
                            best_paid[state] = new_paid
                            heapq.heappush(frontier, (bound, distance, next(serial), next_step, new_path, new_paid, False))
        return incumbent
    finally:
        _LAST_SEARCH["n_labels"] = expanded


def _benefit(params: Any) -> float:
    try:
        value = float(params.M)
    except AttributeError as exc:
        raise AttributeError("colgen pricing requires params.M") from exc
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("params.M must be finite and positive")
    return value


def _canonical_candidate(
    candidate: _Candidate,
    fg: FlightGraph,
    duals: DualView,
    pi_f: float,
    cfg: SimConfig,
    benefit: float,
    forbidden_rows: AbstractSet[RowKey],
    model: CostModel = DELAY_MODEL,
    *,
    validate: bool = True,
    level: int = 0,
) -> tuple[float, Column] | None:
    """Certify one search candidate's route and return its exact reduced cost, or ``None``.

    A candidate carrying its pre-check ``claims`` and ``dual_cost`` first tries
    :func:`_fast_canonical`, which accepts a route without building its reservation volumes;
    anything it cannot vouch for goes to the reference certification, which then reuses the
    claims and dual cost instead of rebuilding them.  Under ``COLGEN_CHECK_CANONICAL=1`` every
    such answer is compared with the reference run on the bare candidate, so neither shortcut
    is trusted unchecked.

    Parameters
    ------------
    - candidate (_Candidate): the search candidate carrying the label, destination lane,
      provisional delay and, optionally, its pre-check claims and dual cost.
    - fg (FlightGraph): the flight graph, supplying the request and geometry.
    - duals (DualView): the dual view scoring the certified claims.
    - pi_f (float): the flight's dual (``pi_f``).
    - cfg (SimConfig): supplies the geometry, clock, and nominal speed.
    - benefit (float): the per-flight benefit ``M``.
    - forbidden_rows (AbstractSet[RowKey]): rows that must stay clear.
    - model (CostModel): cost weights for the delay ruler; defaults to ``DELAY_MODEL``.
    - validate (bool): check feasibility and register the result as certified. False is
      diagnostic scoring only; it never publishes a route or claims certificate.

    Return
    --------
    - output (tuple[float, Column] | None): the certified ``(reduced_cost, column)``, or
      ``None`` when the route is not accepted, has illegal claims, or hits a forbidden row.
    """
    lv = int(level)
    reuse = validate and candidate.claims is not None and candidate.dual_cost is not None
    if not reuse:
        return _reference_canonical(candidate, fg, duals, pi_f, cfg, benefit, forbidden_rows,
                                    model, validate=validate, reuse=False, level=lv)
    result = _fast_canonical(candidate, fg, pi_f, cfg, benefit, forbidden_rows, model, level=lv)
    if result is _DEFER:
        result = _reference_canonical(candidate, fg, duals, pi_f, cfg, benefit, forbidden_rows,
                                      model, validate=True, reuse=True, level=lv)
    if _CHECK_CANONICAL:
        bare = replace(candidate, claims=None, dual_cost=None)
        with _without_claim_certificates(fg):
            expected = _reference_canonical(bare, fg, duals, pi_f, cfg, benefit, forbidden_rows,
                                            model, validate=True, reuse=False, level=lv)
        _assert_same_canonical(result, expected, fg)
    return result


@contextlib.contextmanager
def _without_claim_certificates(fg: FlightGraph) -> Iterator[None]:
    """Hide the graph's claim certificates so a check recomputes rather than reads them.

    ``column_claims`` stores whatever rows it returns, reused ones included; an oracle that
    read that store back would compare the reused rows with themselves.  The graph's lock is
    held throughout so no other thread sees the empty store.  Debug-only (check mode).  The
    check therefore always runs the full wall test, which a certificate hit skips; the two
    agree because shipped walls are time-invariant.

    Parameters
    ------------
    - fg (FlightGraph): the graph whose certificate cache is set aside.

    Return
    --------
    - output (Iterator[None]): a context with an empty certificate cache; the original cache
      object is restored on exit, whatever the check wrote is discarded.
    """
    cache = fg._search_cache
    with cache.lock:
        saved, cache.certified_claims = cache.certified_claims, OrderedDict()
        try:
            yield
        finally:
            cache.certified_claims = saved


# `_fast_canonical`'s "cannot vouch for this route": the reference certification decides.
_DEFER = object()


class _RouteMetrics(NamedTuple):
    """The two trajectory metrics canonical cost reads from an accepted intent.

    Attributes
    ------------
    - ground_s (float): the intent's reported ground delay, ``(departure - base) * dt``.
    - detour_m (float): the intent's ``air_detour_m``.

    """

    ground_s: float
    detour_m: float


class _RouteGeometry(NamedTuple):
    """Per-graph constants of canonical certification, built once by :func:`_route_geometry`.

    Attributes
    ------------
    - cfg (SimConfig): the config the constants were built with (the memo key).
    - reference_m (float): the request's ``enroute_reference_m``.
    - endpoints_clear (bool): both endpoint hover cylinders clear every static wall.  Built at
      ``t0 = 0``, so it is a spatial verdict only when ``hop_verdicts_exact`` also holds (every
      wall starts by 0).
    - hop_verdicts_exact (bool): the lazy per-hop oracle was built for this graph and every
      wall spans the oracle's relative clock, so its role verdicts are exact spatial verdicts.
    - endpoints_match_graph (bool): the translation's terminals, lanes and customer cells are
      the graph's.

    """

    cfg: SimConfig
    reference_m: float
    endpoints_clear: bool
    hop_verdicts_exact: bool
    endpoints_match_graph: bool


def _route_geometry(fg: FlightGraph, cfg: SimConfig, *, level: int = 0) -> _RouteGeometry:
    """Memoize the per-graph inputs of fast canonicalization on the level graph's search cache.

    * ``reference_m`` -- :func:`enroute_reference_m`, a function of the request alone.
    * ``endpoints_clear`` -- whether the two endpoint hover cylinders, built exactly as
      ``build_reservation_from_corners`` builds them, clear every static wall.  Their shape
      does not depend on time; they are built at ``t0 = 0`` so a wall starting at 0 overlaps
      them in time and the verdict is purely spatial, hence valid at every departure.
    * ``hop_verdicts_exact`` -- the graph's lazy per-hop oracle was built for this graph
      and level (``_LazyForbiddenHops.describes``) and every wall overlaps, in time, the
      relative clock its boxes are built on (``network._static_hop_allowed_roles``), so a hop
      verdict of "clear" means spatially clear.  Shipped walls span ``[0, 1e12)``.
    * ``endpoints_match_graph`` -- the request's terminals, lanes and customer cells equal the
      graph's, so checking a route against the graph is checking it against the translation.

    Parameters
    ------------
    - fg (FlightGraph): the flight graph whose cache holds the memo.
    - cfg (SimConfig): the config the graph was built with; part of the memo key.
    - level (int): discrete flight-level index.

    Return
    --------
    - output (_RouteGeometry): the memoized per-graph constants.
    """
    lv = int(level)
    fg_level = fg.for_level(lv)
    cache = fg_level._search_cache
    # Unlocked: dict lookup first, and a stale or racing value is only rebuilt.  Identity
    # first because pricing passes the graph's own config and `SimConfig.__eq__` is not cheap.
    geometry_map = cache.route_geometry
    geometry = geometry_map.get(lv)
    if geometry is not None and (geometry.cfg is cfg or geometry.cfg == cfg):
        return geometry
    request = fg_level.request
    origin_terminal = as_terminal(request.origin_terminal)
    dest_terminal = as_terminal(request.dest_terminal)
    z = cfg.flight_levels_m[lv]
    endpoints_clear = True
    for point, terminal in ((request.origin, origin_terminal), (request.dest, dest_terminal)):
        cylinder = hover_reservation(
            point, 0.0, cfg,
            terminal_id=terminal.id if terminal is not None else None,
            radius=terminal_radius(terminal, cfg) if terminal is not None else None,
            climb_time_s=column_dwell_s(point, terminal, cfg, z),
        )
        if cylinder.t_end <= 0.0 or any(
            volumes_conflict(cylinder, wall)
            for wall, _bound in fg_level._wall_index.candidates(cylinder.flat_aabb())
        ):
            endpoints_clear = False
    radius = hg.circumradius(cfg)

    def matches(point, terminal, graph_terminal, graph_lanes, graph_cell) -> bool:
        """Whether the translation's view of one endpoint is the graph's."""
        if terminal != graph_terminal:
            return False
        if terminal is not None:
            return tuple(hg.terminal_lanes(point, terminal, cfg)) == tuple(graph_lanes)
        return hg.enu_to_axial(float(point[0]), float(point[1]), radius) == graph_cell

    geometry = _RouteGeometry(
        cfg=cfg,
        reference_m=enroute_reference_m(
            request.origin, request.dest, origin_terminal, dest_terminal, cfg),
        endpoints_clear=endpoints_clear,
        hop_verdicts_exact=(
            isinstance(fg_level.forbidden_hops, _LazyForbiddenHops)
            and fg_level.forbidden_hops.describes(fg_level, level=lv)
            and all(wall.t_start <= 0.0 and wall.t_end >= cfg.dt_s for wall in fg_level.static_walls)
        ),
        endpoints_match_graph=(
            matches(request.origin, origin_terminal, fg_level.origin_terminal, fg_level.origin_lanes,
                    fg_level.origin_cell)
            and matches(request.dest, dest_terminal, fg_level.dest_terminal, fg_level.dest_lanes,
                        fg_level.dest_cell)
        ),
    )
    with cache.lock:
        cache.route_geometry[lv] = geometry
    return geometry


def _route_hops_clear(
    fg: FlightGraph, path: tuple[Cell, ...], geometry: _RouteGeometry
) -> bool:
    """Whether every hop is adjacent, inside the corridor and wall-safe for its position.

    One read of the lazy hop oracle's cached role mask per hop: the mask is 0 for a
    non-adjacent, out-of-corridor or not-yet-expanded pair, and otherwise carries the exact
    per-role wall verdict (first hop, last hop, both, neither) built on the builder's own
    sub-boxes and tags.  A route clears the walls iff each hop clears for its role and both
    endpoint cylinders clear.  Without an oracle built for this graph (an eager
    ``forbidden_hops`` set only knows the union over roles, and only hand-built graphs carry
    one) nothing is vouched for.

    Parameters
    ------------
    - fg (FlightGraph): the flight graph.
    - path (tuple[Cell, ...]): the route's cells, at least two.
    - geometry (_RouteGeometry): the graph's :func:`_route_geometry`.

    Return
    --------
    - output (bool): True only when the reference's corridor, adjacency, forbidden-hop and
      static-wall checks are all certain to pass.
    """
    if not geometry.hop_verdicts_exact:
        return False
    if fg.static_walls and not geometry.endpoints_clear:
        return False
    # Already-expanded verdicts only: a DP route's hops were all expanded when its search
    # was prepared, and an unexpanded one just defers.
    allows = fg.forbidden_hops.allows_known
    last = len(path) - 2
    return all(
        allows(source, target, first=index == 0, last=index == last)
        for index, (source, target) in enumerate(zip(path, path[1:]))
    )


def _canonical_route_metrics(
    fg: FlightGraph,
    cfg: SimConfig,
    label: _Label,
    dest_lane_idx: int | None,
    *,
    level: int = 0,
) -> _RouteMetrics | object:
    """Canonical ground delay and detour of an ACCEPTED route, or ``_DEFER``.

    Mirrors every check ``column_to_intent`` and ``column_claims`` make, but answers only
    "accepted, with these metrics": a budget overrun, a wall, a malformed path or anything
    unusual returns ``_DEFER`` so the reference rejects (or raises) exactly as before.  The
    flown distance is measured over :func:`lattice_centerline`, the intent's own points.

    Parameters
    ------------
    - fg (FlightGraph): the flight graph, supplying the request, lanes and limits.
    - cfg (SimConfig): must be the graph's config.
    - label (_Label): the route's departure step, origin lane and cells.
    - dest_lane_idx (int | None): the selected destination lane.
    - level (int): discrete flight-level index.

    Return
    --------
    - output (_RouteMetrics | object): ``(ground_s, detour_m)`` bit-identical to the
      intent's ``ground_delay_s`` and ``air_detour_m``, or ``_DEFER``.
    """
    if cfg is not fg._cfg and cfg != fg._cfg:
        return _DEFER
    lv = int(level)
    fg_level = fg.for_level(lv)
    request = fg.request
    path = label.path
    if len(path) < 2:
        return _DEFER
    # The reference validator rejects these; never certify them on the fast path.
    if fg.turn_below_90 and not path_turns_valid(path):
        return _DEFER
    origin_terminal = as_terminal(request.origin_terminal)
    dest_terminal = as_terminal(request.dest_terminal)
    if (origin_terminal is not None or dest_terminal is not None) and not (
        cfg.terminal_airspace_always_active and cfg.fixed_exit_lanes
    ):
        return _DEFER
    geometry = _route_geometry(fg_level, cfg, level=lv)
    if not geometry.endpoints_match_graph:
        return _DEFER
    dt = cfg.dt_s
    departure = label.departure_step
    base = int(math.ceil(request.t_departure / dt))
    if departure < base or not fg.base_step <= departure <= fg.latest_departure_step:
        return _DEFER
    lane_steps = 0
    origin_lane = label.origin_lane_idx
    if origin_terminal is not None:
        if (origin_lane is None or not 0 <= origin_lane < len(fg.origin_lanes)
                or fg.origin_lanes[origin_lane].cell != path[0]):
            return _DEFER
        lane_steps = fg.origin_lanes[origin_lane].steps
    elif origin_lane is not None or path[0] != fg.origin_cell:
        return _DEFER
    if dest_terminal is not None:
        if (dest_lane_idx is None or not 0 <= dest_lane_idx < len(fg.dest_lanes)
                or fg.dest_lanes[dest_lane_idx].cell != path[-1]):
            return _DEFER
    elif dest_lane_idx is not None or path[-1] != fg.dest_cell:
        return _DEFER
    if departure + fg.takeoff_steps[lv] + lane_steps + len(path) - 1 > fg.max_step:
        return _DEFER
    if not _route_hops_clear(fg_level, path, geometry):
        return _DEFER
    flown = enroute_flown_m(lattice_centerline(path, cfg.flight_levels_m[lv], cfg),
                            request.origin, request.dest, origin_terminal, dest_terminal, cfg)
    reference = geometry.reference_m
    if reference > 1e-9 and flown / reference > cfg.max_detour_factor:
        return _DEFER
    return _RouteMetrics((departure - base) * dt, enroute_detour_m(flown, reference))


def _fast_canonical(
    candidate: _Candidate,
    fg: FlightGraph,
    pi_f: float,
    cfg: SimConfig,
    benefit: float,
    forbidden_rows: AbstractSet[RowKey],
    model: CostModel,
    *,
    level: int = 0,
) -> tuple[float, Column] | object:
    """Certify a claims-carrying candidate without building its reservation, or ``_DEFER``.

    The reference spends nearly all its time building and re-timing reservation volumes, only
    to read two numbers off them and test them against the static walls.  Here the numbers come
    from the centreline alone and the walls from the graph's per-hop role verdicts, which test
    the very same boxes; the claims and their dual are the pre-check's.  Never rejects: every
    route it cannot accept is the reference's to judge.

    Parameters
    ------------
    - candidate (_Candidate): carries the label, destination lane, pre-check claims and dual.
    - fg (FlightGraph): the flight graph.
    - pi_f (float): the flight's dual (``pi_f``).
    - cfg (SimConfig): the graph's config.
    - benefit (float): the per-flight benefit ``M``.
    - forbidden_rows (AbstractSet[RowKey]): rows that must stay clear.
    - model (CostModel): cost weights; ``evaluate`` is called in ``intent_cost``'s term order.
    - level (int): discrete flight-level index.

    Return
    --------
    - output (tuple[float, Column] | object): the certified ``(reduced_cost, column)``,
      bit-identical to the reference's, or ``_DEFER``.
    """
    if not candidate.claims.isdisjoint(forbidden_rows):
        return _DEFER
    lv = int(level)
    label = candidate.label
    metrics = _canonical_route_metrics(fg, cfg, label, candidate.dest_lane_idx, level=lv)
    if metrics is _DEFER:
        return _DEFER
    air_detour_s = metrics.detour_m / cfg.nominal_speed_mps
    cost = evaluate_cost(
        model,
        ground_s=metrics.ground_s,
        air_hold_s=0.0,
        air_detour_s=air_detour_s,
        altitude_s=level_altitude_s(cfg, lv),
    )
    column = Column(
        flight_id=fg.request.flight_id,
        departure_step=label.departure_step,
        level=lv,
        origin_lane_idx=label.origin_lane_idx,
        dest_lane_idx=candidate.dest_lane_idx,
        cell_path=label.path,
        delay_s=cost,
        claims=candidate.claims,
    )
    # The reference certifies through `column_claims`, which caches a claim certificate;
    # leave that cache as it would, so later reference certifications run identically.
    record_claim_certificate(column, fg, cfg, candidate.claims)
    reduced_cost = model.reduced_cost(
        benefit=benefit, cost=cost, dual_cost=candidate.dual_cost, pi_f=pi_f
    )
    return reduced_cost, _remember_certified_column(column, fg, model, air_detour_s)


def _reference_canonical(
    candidate: _Candidate,
    fg: FlightGraph,
    duals: DualView,
    pi_f: float,
    cfg: SimConfig,
    benefit: float,
    forbidden_rows: AbstractSet[RowKey],
    model: CostModel,
    *,
    validate: bool,
    reuse: bool,
    level: int = 0,
) -> tuple[float, Column] | None:
    """Certify a candidate through the full intent translation and claim certification.

    Parameters
    ------------
    - candidate (_Candidate): the search candidate; with ``reuse`` its ``claims`` and
      ``dual_cost`` must be set.
    - fg (FlightGraph): the flight graph, supplying the request and geometry.
    - duals (DualView): the dual view scoring the certified claims.
    - pi_f (float): the flight's dual (``pi_f``).
    - cfg (SimConfig): supplies the geometry, clock, and nominal speed.
    - benefit (float): the per-flight benefit ``M``.
    - forbidden_rows (AbstractSet[RowKey]): rows that must stay clear.
    - model (CostModel): cost weights for the delay ruler.
    - validate (bool): check feasibility and register the result as certified.
    - reuse (bool): hand the pre-check claims to ``column_claims`` (which still validates the
      route) and reuse the pre-check dual cost, instead of rebuilding both.
    - level (int): discrete flight-level index.

    Return
    --------
    - output (tuple[float, Column] | None): the certified ``(reduced_cost, column)``, or
      ``None`` when the route is not accepted, has illegal claims, or hits a forbidden row.
    """
    label = candidate.label
    provisional = Column(
        flight_id=fg.request.flight_id,
        departure_step=label.departure_step,
        level=int(level),
        origin_lane_idx=label.origin_lane_idx,
        dest_lane_idx=candidate.dest_lane_idx,
        cell_path=label.path,
        delay_s=candidate.delay_s,
    )
    intent_cfg = _single_leg_intent_cfg(fg, cfg)
    intent = column_to_intent(provisional, fg.request, intent_cfg,
                              **({} if validate else {"_validate": False}))
    if intent.status is not IntentStatus.ACCEPTED:
        return None
    try:
        claims = column_claims(provisional, fg, cfg, _intent=intent,
                               **({} if validate else {"_validate": False}),
                               **({"_claims": candidate.claims} if reuse else {}))
    except (ValueError, NotImplementedError):
        return None
    if validate and not claims.isdisjoint(forbidden_rows):
        return None

    exact_delay = model.intent_cost(intent, cfg)
    column = Column(
        flight_id=provisional.flight_id,
        departure_step=provisional.departure_step,
        level=provisional.level,
        origin_lane_idx=provisional.origin_lane_idx,
        dest_lane_idx=provisional.dest_lane_idx,
        cell_path=provisional.cell_path,
        delay_s=exact_delay,
        claims=claims,
    )
    # `fsum` is exactly rounded, so the pre-check's dual of an equal row set is this one.
    dual_cost = candidate.dual_cost if reuse else duals.claim_cost(claims)
    reduced_cost = model.reduced_cost(
        benefit=benefit, cost=exact_delay, dual_cost=dual_cost, pi_f=pi_f
    )
    if not validate:
        return reduced_cost, column
    return reduced_cost, _remember_certified_column(
        column, fg, model, intent.air_detour_m / cfg.nominal_speed_mps)


def _assert_same_canonical(
    actual: tuple[float, Column] | None,
    expected: tuple[float, Column] | None,
    fg: FlightGraph,
) -> None:
    """Raise ``AssertionError`` unless two canonicalizations agree bit for bit.

    Compares the verdict, the reduced cost and delay by float hex, the column (claims as a
    set) and the air-detour seconds each registered as certified.

    Parameters
    ------------
    - actual (tuple[float, Column] | None): the answer pricing returns.
    - expected (tuple[float, Column] | None): the reference certification's answer.
    - fg (FlightGraph): the graph whose certified-column registry both answers are in.

    Return
    --------
    - output (None): returns quietly on agreement; raises ``AssertionError`` otherwise.
    """
    if actual is None or expected is None:
        if actual is not expected:
            raise AssertionError(f"canonical verdicts differ: {actual!r} vs {expected!r}")
        return
    (rc, column), (expected_rc, expected_column) = actual, expected
    with fg._search_cache.lock:
        registry = fg._search_cache.certified_columns
        detour = registry.get(id(column), (None, None, None))[2]
        expected_detour = registry.get(id(expected_column), (None, None, None))[2]
    if (
        rc.hex() != expected_rc.hex()
        or column != expected_column
        or column.delay_s.hex() != expected_column.delay_s.hex()
        or detour is None
        or expected_detour is None
        or detour.hex() != expected_detour.hex()
    ):
        raise AssertionError(
            f"canonical results differ for flight {column.flight_id}: "
            f"rc {rc!r} vs {expected_rc!r}, delay {column.delay_s!r} vs "
            f"{expected_column.delay_s!r}, detour {detour!r} vs {expected_detour!r}, "
            f"claims equal {column.claims == expected_column.claims}"
        )


def _sink_certifier(
    fg: FlightGraph,
    dual_view: DualView,
    pi_f: float,
    cfg: SimConfig,
    benefit: float,
    forbidden_rows: AbstractSet[RowKey],
    model: CostModel = DELAY_MODEL,
    *,
    deadline: float | None = None,
    level: int = 0,
):
    """``consider_sink``'s certification half, for a caller that found the sink elsewhere.

    Lifted out of :func:`_best_column` rather than reimplemented, because it is the thing
    that makes the reference's pruning *safe*: ``consider_sink`` assigns to a ``nonlocal
    incumbent``, so the cutoff improves mid-sweep and every later time layer prunes against
    a score that is **certified achievable** rather than merely proposed.  A cutoff taken
    from a provisional reduced cost can sit above the true optimum and discard it.

    The compiled search cannot do any of this in flight -- ``_path_delay_s`` reaches
    ``fold_corners_to_columns`` and ``column_to_intent`` reaches the whole geometry stack --
    so it pauses and calls this instead.  Returning the reference's own verdict is the
    point: the two forbidden-row gates, the provisional improvement test and the canonical
    improvement test are all here, in the same order, so the incumbent trajectory is the
    reference's whatever found the sink.

    ``label.score`` and ``label.origin_paid_rows`` are not read by anything downstream, so
    the reconstructed :class:`_Label` carries placeholders rather than pretending to a
    provenance it does not have.

    Returns the new ``(reduced_cost, Column)`` incumbent, or ``None`` when this sink does
    not improve on the one passed in.

    Parameters
    ------------
    - fg (FlightGraph): the flight graph, supplying the request and geometry.
    - dual_view (DualView): the dual view scoring certified claims.
    - pi_f (float): the flight's dual (``pi_f``).
    - cfg (SimConfig): supplies the geometry, clock, and nominal speed.
    - benefit (float): the per-flight benefit ``M``.
    - forbidden_rows (AbstractSet[RowKey]): rows that must stay clear.
    - model (CostModel): cost weights for the delay ruler; defaults to ``DELAY_MODEL``.
    - deadline (float | None): ``time.monotonic`` deadline; ``None`` disables the check.
    - level (int): discrete flight-level index.

    Return
    --------
    - output (Callable): a ``certify(incumbent, departure_step, origin_lane_idx, dest_lane_idx,
      arrival_step, path)`` closure returning the improved ``(reduced_cost, Column)`` incumbent,
      or ``None`` when the sink does not improve on the one passed in.
    """

    lv = int(level)
    visit_cache: dict[tuple[Cell, int], frozenset[RowKey]] = {}

    def certify(
        incumbent: tuple[float, Column] | None,
        departure_step: int,
        origin_lane_idx: int | None,
        dest_lane_idx: int | None,
        arrival_step: int,
        path: tuple[Cell, ...],
    ) -> tuple[float, Column] | None:
        _check_deadline(deadline)
        label = _Label(0.0, departure_step, origin_lane_idx, tuple(path), _EMPTY_ROWS)
        destination_claims = _call_endpoint_claims(
            fg, cfg, origin=False, step=arrival_step, timing_steps=label.hops, level=lv
        )
        if not destination_claims.isdisjoint(forbidden_rows):
            return None
        # Consecutive sinks share path prefixes, so keep the visit rows of THIS path for the
        # next one and drop the rest: the memo stays one path long however many sinks a
        # search certifies. Rows are a pure function of (cell, step); no price or exclusion
        # verdict is retained.
        claims = _path_claims(fg, cfg, label, dest_lane_idx, visit_cache=visit_cache, level=lv)
        lane_steps = 0 if origin_lane_idx is None else fg.origin_lanes[origin_lane_idx].steps
        start_step = departure_step + fg.takeoff_steps[lv] + lane_steps
        retained = {(cell, start_step + offset) for offset, cell in enumerate(label.path)}
        for key in tuple(visit_cache):
            if key not in retained:
                del visit_cache[key]
        if not claims.isdisjoint(forbidden_rows):
            return None
        delay_s = _path_delay_s(fg, cfg, label, model, level=lv)
        dual_cost = dual_view.claim_cost(claims)
        reduced_cost = model.reduced_cost(
            benefit=benefit,
            cost=delay_s,
            dual_cost=dual_cost,
            pi_f=pi_f,
        )
        if incumbent is not None and reduced_cost <= incumbent[0] + _SCORE_EPS:
            return None
        canonical = _canonical_candidate(
            _Candidate(reduced_cost, delay_s, label, dest_lane_idx, claims, dual_cost),
            fg,
            dual_view,
            pi_f,
            cfg,
            benefit,
            forbidden_rows,
            model,
            level=lv,
        )
        if canonical is not None and (
            incumbent is None or canonical[0] > incumbent[0] + _SCORE_EPS
        ):
            return canonical
        return None

    return certify


def _outbound_request(fg: FlightGraph) -> FlightRequest:
    """Return a validated single-leg request matching ``fg``'s outbound geometry."""
    return replace(
        fg.request,
        origin_terminal=fg.origin_terminal,
        dest_terminal=fg.dest_terminal,
        return_to_origin=False,
        turnaround_s=0.0,
        parked_since_s=None,
        pad_hold_after_s=0.0,
    )


def _eval_leg_metrics(
    fg: FlightGraph,
    cfg: SimConfig,
    label: _Label,
    dest_lane_idx: int | None,
    *,
    level: int = 0,
) -> tuple[float, float] | None:
    """Return ``(ground_delay_s, air_detour_m)`` if one leg clears walls and detour budgets."""
    lv = int(level)
    metrics = _canonical_route_metrics(fg, cfg, label, dest_lane_idx, level=lv)
    if metrics is not _DEFER:
        return metrics.ground_s, metrics.detour_m
    provisional = Column(
        flight_id=fg.request.flight_id,
        departure_step=label.departure_step,
        level=lv,
        origin_lane_idx=label.origin_lane_idx,
        dest_lane_idx=dest_lane_idx,
        cell_path=label.path,
        delay_s=0.0,
    )
    leg_req = _outbound_request(fg) if fg.return_graph is not None else fg.request
    intent = column_to_intent(provisional, leg_req, _single_leg_intent_cfg(fg, cfg))
    if intent.status is not IntentStatus.ACCEPTED or not intent.volumes:
        return None
    if fg.static_walls:
        for volume in intent.volumes:
            for wall, _wall_bound in fg._wall_index.candidates(volume.flat_aabb()):
                if volumes_conflict(volume, wall):
                    return None
    return float(intent.ground_delay_s), float(intent.air_detour_m)


def _leg_detour_m(fg: FlightGraph, cfg: SimConfig, column: Column) -> float | None:
    """Recover a leg's validated detour before combining both distances in metres."""
    label = _Label(0.0, column.departure_step, column.origin_lane_idx, column.cell_path, _EMPTY_ROWS)
    metrics = _eval_leg_metrics(fg, cfg, label, column.dest_lane_idx, level=column.level)
    return None if metrics is None else metrics[1]


def _certify_round_trip(
    col: Column, fg: FlightGraph, cfg: SimConfig, model: CostModel, air_detour_s: float
) -> Column | None:
    """Validate composed timing on a cache miss and record the full itinerary's claims."""
    cert_key = _certificate_key(col)
    with fg._search_cache.lock:
        has_cert = cert_key in fg._search_cache.certified_claims
    if not has_cert and column_to_intent(col, fg.request, cfg).status is not IntentStatus.ACCEPTED:
        return None
    record_claim_certificate(col, fg, cfg, col.claims)
    return _remember_certified_column(col, fg, model, air_detour_s)


def _compose_round_trip_column(
    fg: FlightGraph,
    cfg: SimConfig,
    out_col: Column,
    ret_col: Column,
    model: CostModel = DELAY_MODEL,
    *,
    dwell: frozenset[RowKey],
    out_detour_m: float | None = None,
    ret_detour_m: float | None = None,
) -> Column | None:
    """Compose certified outbound and return legs with customer-pad dwell into one column.

    Parameters
    ------------
    - fg (FlightGraph): parent round-trip graph.
    - cfg (SimConfig): geometry and clock configuration.
    - out_col (Column): certified outbound single-leg column on ``fg``.
    - ret_col (Column): certified return single-leg column on ``fg.return_graph``.
    - model (CostModel): cost weights for the delay objective.
    - dwell (frozenset[RowKey]): checked customer-pad claims for this pair.
    - out_detour_m, ret_detour_m (float | None): validated distances if already available.

    Return
    --------
    - output (Column | None): certified composed round-trip column, or ``None`` if return
      ground hold exceeds ``cfg.max_ground_delay_s`` or wall/detour gates fail.
    """
    ret_fg = fg.return_graph
    assert ret_fg is not None
    arr_1 = fg.outbound_arrival_step(
        out_col.departure_step, out_col.origin_lane_idx, len(out_col.cell_path) - 1, out_col.level
    )
    ret_base = fg.return_base_step(arr_1, out_col.level)
    if not ret_base <= ret_col.departure_step <= ret_base + fg.max_ground_steps:
        return None
    if out_detour_m is None:
        out_detour_m = _leg_detour_m(fg, cfg, out_col)
        if out_detour_m is None:
            return None
    if ret_detour_m is None:
        ret_detour_m = _leg_detour_m(ret_fg, cfg, ret_col)
        if ret_detour_m is None:
            return None
    claims = out_col.claims | dwell | ret_col.claims
    ground_s = (
        (out_col.departure_step - fg.base_step) + (ret_col.departure_step - ret_base)
    ) * cfg.dt_s
    air_detour_s = (out_detour_m + ret_detour_m) / cfg.nominal_speed_mps
    total_delay_s = evaluate_cost(
        model,
        ground_s=ground_s,
        air_hold_s=0.0,
        air_detour_s=air_detour_s,
        altitude_s=level_altitude_s(cfg, out_col.level, legs=2),
    )
    col = replace(
        out_col,
        delay_s=total_delay_s,
        claims=claims,
        return_departure_step=ret_col.departure_step,
        return_origin_lane_idx=ret_col.origin_lane_idx,
        return_dest_lane_idx=ret_col.dest_lane_idx,
        return_cell_path=ret_col.cell_path,
    )
    return _certify_round_trip(col, fg, cfg, model, air_detour_s)


def _shortest_single_leg_seed(
    fg: FlightGraph,
    cfg: SimConfig,
    forbidden: frozenset[RowKey],
    deadline: float | None,
    model: CostModel,
    *,
    departure_step: int | None = None,
    standalone: bool = False,
    levels: tuple[int, ...] | None = None,
) -> tuple[Column | None, bool, float]:
    """Search ``(level, lane pair)`` in lower-bound order, retaining ties deterministically.

    Parameters
    ------------
    - fg (FlightGraph): single leg or the outbound graph of a round trip.
    - cfg (SimConfig): geometry and clock configuration.
    - forbidden (frozenset[RowKey]): unavailable capacity rows.
    - deadline (float | None): monotonic cutoff.
    - model (CostModel): cost weights for ordering and scoring paths.
    - departure_step (int | None): fixed departure, defaulting to the graph's base step.
    - standalone (bool): certify a whole one-way column through the reference validator.
      Itinerary legs retain their detour in metres for joint costing and certification.
    - levels (tuple[int, ...] | None): allowed flight-level indices; ``None`` searches all.

    Return
    --------
    - output (tuple): best seed, whether its delay is proven minimal, and detour metres
      for itinerary legs (zero for standalone columns).
    """
    dep = fg.base_step if departure_step is None else departure_step
    if not fg.base_step <= dep <= fg.latest_departure_step:
        return None, False, 0.0
    req = fg.request
    reference_s = enroute_reference_m(
        req.origin, req.dest, fg.origin_terminal, fg.dest_terminal, cfg
    ) / cfg.nominal_speed_mps
    ground_s = (dep - fg.base_step) * cfg.dt_s
    destinations = sorted(_destination_options(fg).items())
    active_levels = tuple(range(len(fg.levels))) if levels is None else tuple(int(lv) for lv in levels)
    specs = []
    for lv in active_levels:
        alt_s = level_altitude_s(cfg, lv)
        for oi, start, _ in _origin_options(fg):
            if fg.origin_terminal is None:
                origin_s, origin_exact = _fold_leg_s(req.origin, None, None, cfg), True
            else:
                origin_s, origin_exact = _terminal_fold_leg_s(req.origin, fg.origin_terminal, start, cfg)
            for end, lanes in destinations:
                if fg.dest_terminal is None:
                    dest_s, dest_exact = _fold_leg_s(req.dest, None, None, cfg), True
                else:
                    dest_s, dest_exact = _terminal_fold_leg_s(req.dest, fg.dest_terminal, end, cfg)
                hops = hg.hex_distance(start, end)
                delay_lb = _arc_delay_lower_bound_s(
                    ground_delay_s=ground_s,
                    origin_fold_s=origin_s,
                    hops=0,
                    remaining_hops=hops,
                    destination_fold_s=dest_s,
                    reference_time_s=reference_s,
                    dt_s=cfg.dt_s,
                    folding_exact=reference_s > 0.0 and origin_exact and dest_exact,
                    model=model,
                    altitude_s=alt_s,
                )
                for di in lanes:
                    specs.append((delay_lb, hops, oi, di, lv, start, end))

    # Each endpoint either has integer lane indices throughout or only None.
    specs.sort(key=lambda spec: spec[:5])
    view = DualView({}, cfg) if standalone else None
    best: Column | None = None
    best_key: tuple[Any, ...] | None = None
    best_detour_m = 0.0
    unresolved = False
    for delay_lb, _, oi, di, lv, start, end in specs:
        _check_deadline(deadline)
        if best is not None and delay_lb > best.delay_s + _RECOMPUTE_EPS:
            break
        fg_lv = fg.for_level(lv)
        path = _shortest_cell_path(fg_lv, start, end, deadline=deadline)
        if path is None or fg.outbound_arrival_step(dep, oi, len(path) - 1, lv) > fg.max_step:
            continue
        label = _Label(0.0, dep, oi, path, _EMPTY_ROWS)
        # A rejected shortest path can have an equally short alternative that clears
        # role-specific walls. Keep any valid seed but withhold the delay certificate.
        if view is not None:
            delay = _path_delay_s(fg, cfg, label, model, level=lv)
            canonical = _canonical_candidate(
                _Candidate(-delay, delay, label, di), fg, view, 0.0, cfg, 0.0, forbidden, model,
                level=lv,
            )
            if canonical is None:
                unresolved = True
                continue
            col, detour_m = canonical[1], 0.0
        else:
            claims = _path_claims(fg, cfg, label, di, level=lv)
            if not claims.isdisjoint(forbidden):
                unresolved = True
                continue
            metrics = _eval_leg_metrics(fg, cfg, label, di, level=lv)
            if metrics is None:
                unresolved = True
                continue
            leg_ground_s, detour_m = metrics
            delay = evaluate_cost(
                model,
                ground_s=leg_ground_s,
                air_hold_s=0.0,
                air_detour_s=detour_m / cfg.nominal_speed_mps,
                altitude_s=level_altitude_s(cfg, lv),
            )
            col = Column(req.flight_id, dep, lv, oi, di, path, delay, claims)
        key = (col.delay_s, *_column_sort_key(col))
        if best_key is None or key < best_key:
            best, best_key, best_detour_m = col, key, detour_m
    return best, best is not None and not unresolved, best_detour_m


def _seed_columns_per_level(
    fg: FlightGraph,
    cfg: SimConfig,
    *,
    forbidden_rows: AbstractSet[RowKey] = _EMPTY_ROWS,
    deadline: float | None = None,
    model: CostModel = DELAY_MODEL,
) -> list[Column]:
    """Return up to one shortest feasible seed column per configured flight level."""
    forbidden_key = frozenset(forbidden_rows)
    if not forbidden_key:
        cache = fg._search_cache
        cache_key = ("all_levels", model)
        with cache.lock:
            cached = cache.per_level_seeds.get(cache_key)
        if cached is not None:
            return list(cached)
    seeds: list[Column] = []
    for lv in range(len(fg.levels)):
        if fg.return_graph is None:
            col, _ok, _det = (
                _shortest_single_leg_seed(
                    fg, cfg, forbidden_key, deadline, model, standalone=True, levels=(lv,)
                )
                if forbidden_key
                else _cached_single_leg_seed(fg, cfg, deadline, model, level=lv, standalone=True)
            )
        else:
            col, _ok = _shortest_round_trip_seed(
                fg, cfg, forbidden_key, deadline, model, levels=(lv,)
            )
        if col is not None:
            seeds.append(col)
    if not forbidden_key:
        cache = fg._search_cache
        with cache.lock:
            cache.per_level_seeds[("all_levels", model)] = tuple(seeds)
    return seeds


def _cached_single_leg_seed(
    fg: FlightGraph,
    cfg: SimConfig,
    deadline: float | None,
    model: CostModel,
    *,
    level: int = 0,
    standalone: bool = False,
) -> tuple[Column | None, bool, float]:
    """Return and cache the unblocked nominal single-leg seed on ``fg`` for ``level``."""
    lv = int(level)
    is_standalone = bool(standalone)
    cache = fg._search_cache
    key = ("single", model, lv, is_standalone)
    with cache.lock:
        if lv == 0 and not is_standalone and cache.out_leg_seed is not None:
            entry = cache.out_leg_seed
            if entry[0] == model:
                return entry[1], entry[2], entry[3]
        hit = cache.per_level_seeds.get(key)
        if hit is not None:
            return hit
    out_col, out_ok, out_det = _shortest_single_leg_seed(
        fg, cfg, _EMPTY_ROWS, deadline, model, standalone=is_standalone, levels=(lv,)
    )
    value = (out_col, out_ok, out_det)
    with cache.lock:
        cache.per_level_seeds[key] = value
        if lv == 0 and not is_standalone:
            cache.out_leg_seed = (model, out_col, out_ok, out_det)
    return value


def _cached_outbound_single_leg_seed(
    fg: FlightGraph,
    cfg: SimConfig,
    deadline: float | None,
    model: CostModel,
    *,
    level: int = 0,
) -> tuple[Column | None, bool, float]:
    """Return and cache the unblocked nominal outbound single-leg seed on ``fg``."""
    return _cached_single_leg_seed(fg, cfg, deadline, model, level=level, standalone=False)


def _store_cached_seed(
    cache: Any,
    model: CostModel,
    forbidden_key: frozenset[RowKey],
    columns: tuple[Column, ...],
    delay_certified: bool,
    *,
    search_complete: bool = False,
) -> tuple[Column, ...]:
    """Store seed lookup results without letting wall-filtered calls evict the nominal seed."""
    complete = bool(search_complete or delay_certified)
    if not forbidden_key:
        cache.seed_columns = columns
        cache.seed_model = model
        cache.seed_delay_certified = bool(delay_certified)
        cache.seed_search_complete = complete
    else:
        key = (model, forbidden_key)
        cache.seed_by_forbidden[key] = (columns, bool(delay_certified), complete)
        cache.seed_by_forbidden.move_to_end(key)
        while len(cache.seed_by_forbidden) > 4:
            cache.seed_by_forbidden.popitem(last=False)
    return columns


def _shortest_round_trip_seed(
    fg: FlightGraph,
    cfg: SimConfig,
    forbidden: frozenset[RowKey],
    deadline: float | None,
    model: CostModel,
    *,
    levels: tuple[int, ...] | None = None,
) -> tuple[Column | None, bool]:
    """Join shortest legs and, for blocked seeds, try later returns within the pad window.

    Parameters
    ------------
    - fg (FlightGraph): round-trip graph.
    - cfg (SimConfig): clock and reservation geometry.
    - forbidden (frozenset[RowKey]): unavailable rows for both legs and the pad.
    - deadline (float | None): monotonic cutoff.
    - model (CostModel): weights for the combined delay.
    - levels (tuple[int, ...] | None): allowed flight-level indices; ``None`` tries all.

    Return
    --------
    - output (tuple): feasible seed if found and whether its delay is proven minimal.
    """
    ret_fg = fg.return_graph
    assert ret_fg is not None
    active_levels = tuple(range(len(fg.levels))) if levels is None else tuple(int(lv) for lv in levels)
    best_col: Column | None = None
    best_certified = False
    unresolved = False
    nonneg_delay = model.ground_weight >= 0.0 and model.air_weight >= 0.0
    for lv in active_levels:
        if best_col is not None and nonneg_delay and (
            evaluate_cost(model, ground_s=0.0, altitude_s=level_altitude_s(cfg, lv, legs=2))
            > best_col.delay_s + _RECOMPUTE_EPS
        ):
            continue
        out_col, out_ok, out_detour_m = (
            _shortest_single_leg_seed(fg, cfg, forbidden, deadline, model, levels=(lv,))
            if forbidden
            else _cached_outbound_single_leg_seed(fg, cfg, deadline, model, level=lv)
        )
        if out_col is None:
            if forbidden or fg.static_walls:
                unresolved = True
            continue
        arrival = fg.outbound_arrival_step(
            out_col.departure_step, out_col.origin_lane_idx, len(out_col.cell_path) - 1, lv
        )
        base = fg.return_base_step(arrival, lv)
        ret_col, ret_ok, ret_detour_m = _shortest_single_leg_seed(
            ret_fg, cfg, forbidden, deadline, model, departure_step=base, levels=(lv,)
        )
        if ret_col is None and forbidden:
            # A blocked nominal path can become feasible after shifting its departure.
            ret_col, _, ret_detour_m = _shortest_single_leg_seed(
                ret_fg, cfg, _EMPTY_ROWS, deadline, model, departure_step=base, levels=(lv,)
            )
        if ret_col is None:
            if forbidden or ret_fg.static_walls:
                unresolved = True
            continue
        last = min(base + fg.max_ground_steps, ret_fg.latest_departure_step) if forbidden else base
        level_found = False
        level_certified = False
        for dep in range(base, last + 1):
            _check_deadline(deadline)
            dwell = _dwell_claims(fg, cfg, arrival, dep, lv)
            if not dwell.isdisjoint(forbidden):
                break
            delta = dep - base
            if delta == 0:
                if not ret_col.claims.isdisjoint(forbidden):
                    continue
                shifted = ret_col
            elif shifted_claims_are_exact(ret_col, ret_fg, cfg, dep):
                if _rows_hit_forbidden(ret_col.claims, forbidden, delta_steps=delta):
                    continue
                shifted = replace(
                    ret_col, departure_step=dep, claims=_shift_claims(ret_col.claims, delta)
                )
            else:
                label = _Label(0.0, dep, ret_col.origin_lane_idx, ret_col.cell_path, _EMPTY_ROWS)
                claims = _path_claims(ret_fg, cfg, label, ret_col.dest_lane_idx, level=lv)
                if not claims.isdisjoint(forbidden):
                    continue
                shifted = replace(ret_col, departure_step=dep, claims=claims)
            column = _compose_round_trip_column(
                fg, cfg, out_col, shifted, model,
                dwell=dwell, out_detour_m=out_detour_m, ret_detour_m=ret_detour_m,
            )
            if column is not None:
                level_found = True
                level_certified = delta == 0 and out_ok and ret_ok
                if best_col is None or (
                    column.delay_s < best_col.delay_s - _SCORE_EPS
                    or (
                        abs(column.delay_s - best_col.delay_s) <= _SCORE_EPS
                        and _column_sort_key(column) < _column_sort_key(best_col)
                    )
                ):
                    best_col, best_certified = column, level_certified
                break
        if not level_found or not level_certified:
            unresolved = True
    return best_col, best_col is not None and best_certified and not unresolved


def _shortest_seed_columns(
    fg: FlightGraph,
    cfg: SimConfig,
    *,
    forbidden_rows: AbstractSet[RowKey] = _EMPTY_ROWS,
    deadline: float | None = None,
    model: CostModel = DELAY_MODEL,
) -> tuple[Column, ...]:
    """Certify and cache one best deterministic shortest-delay seed column.

    Endpoint lane pairs are ordered by an admissible delay lower bound.  Once a
    canonical seed beats the remaining bounds, no further spatial path is
    generated.  Exact ties are still explored for deterministic tie-breaking.

    The result is cached on the graph, keyed on ``model`` and ``forbidden_rows`` -- not one
    seed per graph.  The key matters because comparing two objectives on one graph or reusing a
    graph across wall sets would otherwise silently get a mismatched seed, with no error.

    Parameters
    ------------
    - fg (FlightGraph): the flight graph, supplying endpoints, lanes, and the search cache.
    - cfg (SimConfig): supplies the geometry, clock, and nominal speed.
    - forbidden_rows (AbstractSet[RowKey]): rows the seed may not claim; empty by default.
    - deadline (float | None): ``time.monotonic`` deadline; ``None`` disables the check.
    - model (CostModel): cost weights and part of the cache key; defaults to ``DELAY_MODEL``.

    Return
    --------
    - output (tuple[Column, ...]): a one-element tuple with the best certified shortest-delay
      seed, or empty when none certifies; cached on the graph keyed by ``(model, forbidden_rows)``.
    """

    forbidden_key = frozenset(forbidden_rows)
    cache = fg._search_cache
    with cache.lock:
        if not forbidden_key:
            if cache.seed_columns is not None and cache.seed_model == model:
                return cache.seed_columns
        else:
            hit = cache.seed_by_forbidden.get((model, forbidden_key))
            if hit is not None:
                cache.seed_by_forbidden.move_to_end((model, forbidden_key))
                return hit[0]

        if fg.return_graph is None:
            best, certified, _ = _shortest_single_leg_seed(
                fg, cfg, forbidden_key, deadline, model, standalone=True
            )
        else:
            best, certified = _shortest_round_trip_seed(fg, cfg, forbidden_key, deadline, model)
        columns = () if best is None else (best,)
        return _store_cached_seed(cache, model, forbidden_key, columns, certified)


def _shortest_seed_with_certificate(
    fg: FlightGraph,
    cfg: SimConfig,
    *,
    forbidden_rows: AbstractSet[RowKey] = _EMPTY_ROWS,
    deadline: float | None = None,
    model: CostModel = DELAY_MODEL,
) -> tuple[Column | None, bool]:
    """Return the best BFS seed along with whether its minimum-delay certificate held."""
    forbidden_key = frozenset(forbidden_rows)
    columns = _shortest_seed_columns(
        fg, cfg, forbidden_rows=forbidden_key, deadline=deadline, model=model
    )
    cache = fg._search_cache
    with cache.lock:
        if not forbidden_key:
            certified = bool(cache.seed_delay_certified)
        else:
            hit = cache.seed_by_forbidden.get((model, forbidden_key))
            certified = bool(hit[1]) if hit is not None else False
    return (None if not columns else columns[0]), certified


def _shortest_seed(
    fg: FlightGraph,
    cfg: SimConfig,
    *,
    forbidden_rows: AbstractSet[RowKey] = _EMPTY_ROWS,
    deadline: float | None = None,
    model: CostModel = DELAY_MODEL,
) -> Column | None:
    """Certify the best deterministic BFS seed without expanding the time DAG.

    Parameters
    ------------
    - fg (FlightGraph): the flight graph, supplying endpoints, lanes, and the search cache.
    - cfg (SimConfig): supplies the geometry, clock, and nominal speed.
    - forbidden_rows (AbstractSet[RowKey]): rows the seed may not claim; empty by default.
    - deadline (float | None): ``time.monotonic`` deadline; ``None`` disables the check.
    - model (CostModel): cost weights and part of the cache key; defaults to ``DELAY_MODEL``.

    Return
    --------
    - output (Column | None): the best certified seed column, or ``None`` when none certifies.
    """

    columns = _shortest_seed_columns(
        fg, cfg, forbidden_rows=forbidden_rows, deadline=deadline, model=model
    )
    return None if not columns else columns[0]


def _column_sort_key(column: Column) -> tuple[Any, ...]:
    """The reference's canonical column ordering (pricing's final tie-break)."""

    base = (
        len(column.cell_path) - 1,
        column.departure_step,
        -1 if column.origin_lane_idx is None else column.origin_lane_idx,
        -1 if column.dest_lane_idx is None else column.dest_lane_idx,
        column.cell_path,
        column.level,
    )
    if not column.is_round_trip:
        return base
    return (
        *base,
        len(column.return_cell_path) - 1,
        column.return_departure_step,
        -1 if column.return_origin_lane_idx is None else column.return_origin_lane_idx,
        -1 if column.return_dest_lane_idx is None else column.return_dest_lane_idx,
        column.return_cell_path,
    )


def _certify_candidates(
    candidates: list[_Candidate],
    fg: FlightGraph,
    dual_view: DualView,
    pi_f: float,
    cfg: SimConfig,
    benefit: float,
    forbidden_rows: AbstractSet[RowKey],
    model: CostModel = DELAY_MODEL,
    *,
    incumbent: tuple[float, Column] | None = None,
    deadline: float | None = None,
    additional_columns: list[Column] | None = None,
    column_limit: int = 1,
    level: int = 0,
) -> tuple[float, Column] | None:
    """Tier 2: rank sink proposals and return the best certified column, or ``None``.

    This is ``_best_column``'s own post-loop block, and it lives here rather than inside it
    because the compiled Tier 1 produces the same proposals and must be ranked by the same
    rule. Two copies of a tie-break is how the two searches quietly start preferring
    different -- equally optimal -- columns, which is precisely what the parity gate
    measures and precisely the failure that does not raise.

    ``incumbent`` is the score already certified before ranking started: ``_best_column``
    passes the one ``consider_sink`` improved during its sweep, and the compiled host
    passes the one its pause-and-resume protocol arrived at. It is what the early
    ``_RECOMPUTE_EPS`` break is measured against, so passing ``None`` is not a neutral
    default -- it certifies far more candidates than the reference would.

    Parameters
    ------------
    - candidates (list[_Candidate]): the sink proposals to rank and certify (sorted in place).
    - fg (FlightGraph): the flight graph, supplying the request and geometry.
    - dual_view (DualView): the dual view scoring certified claims.
    - pi_f (float): the flight's dual (``pi_f``).
    - cfg (SimConfig): supplies the geometry, clock, and nominal speed.
    - benefit (float): the per-flight benefit ``M``.
    - forbidden_rows (AbstractSet[RowKey]): rows that must stay clear.
    - model (CostModel): cost weights for the delay ruler; defaults to ``DELAY_MODEL``.
    - incumbent (tuple[float, Column] | None): the score already certified before ranking; the
      early break is measured against it, so ``None`` certifies far more candidates.
    - deadline (float | None): ``time.monotonic`` deadline; ``None`` disables the check.

    Return
    --------
    - output (tuple[float, Column] | None): the best certified ``(reduced_cost, column)``, or
      ``incumbent`` when nothing beats it (possibly ``None``).
    """

    if not candidates:
        return incumbent
    candidates.sort(key=lambda candidate: (-candidate.reduced_cost, candidate.tie_key))

    best: tuple[float, Column] | None = incumbent
    for candidate_index, candidate in enumerate(candidates):
        if candidate_index % 128 == 0:
            _check_deadline(deadline)
        # Provisional and canonical RC differ only at floating resampling ulps.
        # Once below the best by a generous numerical envelope, no later label
        # can win; exact ties are still certified and broken deterministically.
        if best is not None and candidate.reduced_cost < best[0] - _RECOMPUTE_EPS:
            break
        canonical = _canonical_candidate(
            candidate,
            fg,
            dual_view,
            pi_f,
            cfg,
            benefit,
            forbidden_rows,
            model,
            level=level,
        )
        if canonical is None:
            continue
        if best is None:
            best = canonical
            continue
        rc, column = canonical
        best_rc, best_column = best
        column_key = _column_sort_key(column)
        best_key = _column_sort_key(best_column)
        if rc > best_rc + _SCORE_EPS or (abs(rc - best_rc) <= _SCORE_EPS and column_key < best_key):
            best = canonical

    if additional_columns is not None and column_limit > 1:
        seen = set() if best is None else {_column_sort_key(best[1])}
        for candidate in candidates:
            _check_deadline(deadline)
            if candidate.reduced_cost <= _IMPROVING_RC_TOL:
                continue
            # Reuse the completed DP's surviving sinks. This is a bounded selection
            # of useful alternatives, not an exhaustive k-best pricing certificate.
            canonical = _canonical_candidate(candidate, fg, dual_view, pi_f, cfg,
                                             benefit, forbidden_rows, model, level=level)
            if canonical is None or canonical[0] <= _IMPROVING_RC_TOL:
                continue
            key = _column_sort_key(canonical[1])
            if key in seen:
                continue
            seen.add(key)
            additional_columns.append(canonical[1])
            if len(additional_columns) >= column_limit - 1:
                break

    return best


def _best_column(
    fg: FlightGraph,
    dual_view: DualView,
    pi_f: float,
    cfg: SimConfig,
    benefit: float,
    forbidden_rows: AbstractSet[RowKey],
    *,
    seed: bool,
    incumbent: tuple[float, Column] | None = None,
    deadline: float | None = None,
    model: CostModel = DELAY_MODEL,
    keep_roots: frozenset[tuple[int, int]] | None = None,
    additional_columns: list[Column] | None = None,
    column_limit: int = 1,
    _arrival_cost_offset: Mapping[int, float] | None = None,
    _rt_sink_hook: Any = None,
    level: int = 0,
) -> tuple[float, Column | None]:
    """Return the most negative-reduced-cost column, or ``(-inf, None)`` when none exists.

    This is the reference dynamic program: an exact, dominance-pruned label search
    over the flight's space-time DAG.  It defines what a correct answer *is* -- every
    later acceleration is measured against it -- so it is written for legibility over
    speed, and every pruning rule below is an argument that the discarded label cannot
    lead to a strictly better column.  ``incumbent`` warm-starts that pruning with an
    already-certified ``(reduced_cost, column)`` pair.

    ``keep_roots`` restricts the search to an explicit allowlist of
    ``(departure_step, lane_idx)`` pairs, ``-1`` for a bare origin.  This is the axis
    ``seed=True`` already restricts in its most degenerate form -- one departure, every lane
    -- so it generalizes a bound this search has always had rather than adding one.  The
    compiled search takes the same argument straight through to ``prepare_variants``, and
    the allowlist is built ONCE by :func:`_bootstrap_incumbent`, so neither search ranks
    roots for itself and the two cannot disagree about which ones they kept.

    Parameters
    ------------
    - fg (FlightGraph): the flight graph whose space-time DAG is searched.
    - dual_view (DualView): the dual view scoring each candidate's rows.
    - pi_f (float): the flight's dual (``pi_f``); must be finite.
    - cfg (SimConfig): supplies the geometry, clock, and nominal speed.
    - benefit (float): the per-flight benefit ``M``.
    - forbidden_rows (AbstractSet[RowKey]): rows that must stay clear.
    - seed (bool): restrict the search to the seed's single departure (every lane).
    - incumbent (tuple[float, Column] | None): an already-certified cutoff that warm-starts
      pruning.
    - deadline (float | None): ``time.monotonic`` deadline; ``None`` disables the check.
    - model (CostModel): cost weights for the delay ruler; defaults to ``DELAY_MODEL``.
    - keep_roots (frozenset[tuple[int, int]] | None): allowlist of ``(departure_step,
      lane_idx)`` roots (``-1`` for a bare origin); ``None`` searches every root.

    Return
    --------
    - output (tuple[float, Column | None]): the winning column and its reduced-cost score, or
      ``(-math.inf, None)`` when no feasible column exists.
    """

    _check_deadline(deadline)
    lv = int(level)
    if not 0 <= lv < len(fg.levels):
        raise ValueError(f"level {lv} is outside [0, {len(fg.levels)})")
    fg_level = fg.for_level(lv)
    if not math.isfinite(pi_f):
        raise ValueError(f"flight-row dual must be finite, got {pi_f!r}")
    if fg.return_graph is not None and _rt_sink_hook is None:
        return _price_round_trip(
            fg,
            dual_view,
            float(pi_f),
            cfg,
            None,
            forbidden=forbidden_rows,
            require_improving=False,
            deadline=deadline,
            additional_columns=additional_columns,
            seed=seed,
            model=model,
            _use_seed=False,
            _benefit_override=float(benefit),
            _seed_incumbent=incumbent,
            _keep_roots=keep_roots,
            _columns_per_flight=column_limit,
        )

    # Hoisted: the objective's weights are constant for the whole search, and `air_dt_s` in
    # particular sits in the arc relaxation below -- the innermost loop of the innermost
    # loop, run tens of millions of times per sweep.  Computing the product once is the
    # same float, so this is bit-identical, not an approximation.
    ground_weight = model.ground_weight
    air_weight = model.air_weight
    air_dt_s = air_weight * cfg.dt_s

    destination_options = _destination_options(fg_level)
    if not destination_options:
        return -math.inf, None
    destination_cells = frozenset(destination_options)
    distance_cache: dict[Cell, int] = {}

    def remaining_distance(cell: Cell) -> int:
        cached = distance_cache.get(cell)
        if cached is None:
            cached = _distance_lower_bound(cell, destination_cells)
            distance_cache[cell] = cached
        return cached

    paid_cell_row_cache: dict[
        frozenset[RowKey], tuple[frozenset[Cell], dict[tuple[Cell, int], float]]
    ] = {}

    def _paid_cell_rows(
        paid: frozenset[RowKey],
    ) -> tuple[frozenset[Cell], dict[tuple[Cell, int], float]]:
        """Index one origin endpoint's already-paid rows for visit-window lookup.

        Only cell rows on ``lv`` can recur in a later visit window; terminal
        rows and other levels never can, so they are dropped rather than searched.
        Keyed by the frozenset itself because it is constant along a label's whole
        trajectory and shared by every label from the same start option.
        """

        entry = paid_cell_row_cache.get(paid)
        if entry is None:
            lookup: dict[tuple[Cell, int], float] = {}
            for row in paid:
                if row.kind == "cell" and row.level == lv:
                    lookup[(row.cell_coord, row.step)] = dual_view.row_cost(row)
            entry = frozenset(cell for cell, _step in lookup), lookup
            paid_cell_row_cache[paid] = entry
        return entry

    origin_options = _origin_options(fg_level)
    # max_air_hops is the route-length ceiling. The corridor lower bound uses actual
    # cruise endpoints; accumulated hops plus remaining distance is a stronger test.
    # See context/figures/colgen_lane_aware_corridor.png.
    air_hop_limit = fg.max_air_hops
    if air_hop_limit < 1:
        return -math.inf, None

    offsets = dual_view.offsets
    revisit_depth = offsets[1] - offsets[0]
    # Revisit exclusion and dominance need different histories.  With W=2
    # (time_buffer_s=0), no predecessor is forbidden, but two equal-score
    # labels arriving from different predecessors can differ in which visit
    # rows the destination endpoint later de-duplicates.  Preserve at least
    # the predecessor in the state while consulting only ``revisit_depth``
    # cells for the ban.
    state_history_depth = max(2, revisit_depth)
    track_first_hop = bool(fg.static_walls and fg.origin_terminal is not None)
    # The state keeps enough tail to distinguish sink unions; the revisit
    # check below reads only the prefix whose windows could overlap. Consumed hops
    # are a separate resource: a better-scoring prefix with less remaining allowance
    # cannot dominate a prefix that can still complete a longer suffix.
    layers: dict[
        int,
        dict[
            tuple[
                Cell,
                tuple[Cell, ...],
                frozenset[RowKey],
                tuple[Cell, Cell] | None,
                int,  # consumed hops: labels with different remaining budgets cannot merge
            ],
            _Label,
        ],
    ] = {}
    departure_steps: Iterable[int]
    if seed:
        departure_steps = (fg.base_step,)
    else:
        departure_steps = range(fg.base_step, fg.latest_departure_step + 1)

    origin_leg_by_lane: dict[int | None, float] = {}
    origin_fold_lb_by_lane: dict[int | None, tuple[float, bool]] = {}
    for lane_idx, cell, _lane_steps in origin_options:
        lane_dist = None if lane_idx is None else fg.origin_lanes[lane_idx].dist
        origin_leg_by_lane[lane_idx] = _fold_leg_s(
            fg.request.origin,
            fg.origin_terminal,
            lane_dist,
            cfg,
        )
        if fg.origin_terminal is None:
            origin_fold_lb_by_lane[lane_idx] = origin_leg_by_lane[lane_idx], True
        else:
            origin_fold_lb_by_lane[lane_idx] = _terminal_fold_leg_s(
                fg.request.origin,
                fg.origin_terminal,
                cell,
                cfg,
            )

    destination_fold_exact = True
    if fg.dest_terminal is None:
        destination_fold_lb = _fold_leg_s(fg.request.dest, None, None, cfg)
    else:
        destination_folds: list[float] = []
        for destination, lane_indices in destination_options.items():
            for lane_idx in lane_indices:
                assert lane_idx is not None
                fold_s, retained = _terminal_fold_leg_s(
                    fg.request.dest,
                    fg.dest_terminal,
                    destination,
                    cfg,
                )
                destination_folds.append(fold_s)
                destination_fold_exact &= retained
        destination_fold_lb = min(destination_folds)

    reference_m = enroute_reference_m(
        fg.request.origin,
        fg.request.dest,
        fg.origin_terminal,
        fg.dest_terminal,
        cfg,
    )
    reference_time_s = reference_m / cfg.nominal_speed_mps
    detour_defined = reference_m > 1e-9

    alt_s = level_altitude_s(cfg, lv)
    alt_cost = 0.0 if alt_s == 0.0 else model.altitude_per_s * alt_s

    def delay_lower_bound(
        departure_step: int,
        lane_idx: int | None,
        hops: int,
        remaining_hops: int,
    ) -> float:
        origin_fold_s, origin_fold_exact = origin_fold_lb_by_lane[lane_idx]
        return _arc_delay_lower_bound_s(
            ground_delay_s=(departure_step - fg.base_step) * cfg.dt_s,
            origin_fold_s=origin_fold_s,
            hops=hops,
            remaining_hops=remaining_hops,
            destination_fold_s=destination_fold_lb,
            reference_time_s=reference_time_s,
            dt_s=cfg.dt_s,
            folding_exact=detour_defined and origin_fold_exact and destination_fold_exact,
            model=model,
            altitude_s=alt_s,
        )

    # Every completion pays its destination endpoint union.  It may duplicate
    # an earlier visit row, so adding the two prices would be unsafe; the
    # positive price of their union is nevertheless at least the maximum of
    # (a) positive duals already paid and (b) positive destination-row duals.
    # Cache both parts over total hop count: arrival time, endpoint dwell rows,
    # and arc delay then depend only on that count.
    completion_envelopes: dict[
        tuple[int, int | None],
        tuple[tuple[float, ...], tuple[float, ...]],
    ] = {}
    destination_lane_tie = min(
        -1 if lane_idx is None else lane_idx
        for lane_indices in destination_options.values()
        for lane_idx in lane_indices
    )

    def completion_envelope(
        departure_step: int,
        lane_idx: int | None,
    ) -> tuple[tuple[float, ...], tuple[float, ...]]:
        key = departure_step, lane_idx
        cached = completion_envelopes.get(key)
        if cached is not None:
            return cached

        lane_steps = 0 if lane_idx is None else fg.origin_lanes[lane_idx].steps
        corridor_start = departure_step + fg.takeoff_steps[lv] + lane_steps
        # Per-hop delay/dual bound vs the incumbent; a label lives while ANY hop in range could
        # still win (see context/figures/completion_envelope.png).
        # Cap the envelope at `max_air_hops`: the horizon term can run to hundreds of hops
        # against a ceiling of tens, and every entry past the ceiling describes a completion
        # the search cannot make.  The length of the result is what matters (not the cost of
        # building it, which the `break` below already bounds to `max_air_hops + 1`): it bounds
        # `completion_can_compete`'s scan (`range(first_hops, len(delay_lbs))`), which keeps a
        # label alive as soon as SOME hop count in range could beat the incumbent.  Entries
        # past the ceiling would let a label survive on a completion the ceiling forbids.
        #
        # Exact, not a heuristic.  A completion above `max_air_hops` cannot occur, so a label
        # that only competes there could never have won; `completion_can_compete` reading a
        # short envelope as "cannot compete" is the right verdict.  And no caller is cut off
        # early: every label satisfies `hops + remaining_distance <= max_air_hops` by the guards
        # in the two loops below, so `first_hops` is always inside the capped range.
        #
        # The `break` also cannot be relied on to do this.  It needs `delay_lb` monotone in
        # hops, which holds in the arc form and NOT in the ground-only fallback, where
        # `delay_lb` is constant and the break fires at `total_hops == 1` or never -- "never"
        # meaning the full horizon range.
        #
        # Keep the `min()` rather than the ceiling alone: `max_step` accounts for
        # `max(takeoff_steps)` across configured levels, and the horizon remains a real
        # bound if `_graph_max_step` changes.
        max_total_hops = min(fg.max_step - corridor_start, fg.max_air_hops)
        has_arr_offsets = _arrival_cost_offset is not None
        min_arr_offset = min(_arrival_cost_offset.values()) if _arrival_cost_offset else 0.0
        delay_lbs = [math.inf]
        destination_positive_costs = [math.inf]
        for total_hops in range(1, max_total_hops + 1):
            _check_deadline(deadline)
            delay_lb = delay_lower_bound(departure_step, lane_idx, total_hops, 0)
            bound_delay = delay_lb + min_arr_offset if has_arr_offsets else delay_lb
            # Delay is monotone in total hops whenever the arc form is enabled,
            # and constant in the conservative ground-only fallback.  Once even
            # collecting every negative dual cannot match the incumbent, no
            # later hop count can matter to this exact search.
            if incumbent is not None and (
                benefit - pi_f - bound_delay + dual_view.max_negative_credit
                < incumbent[0] - _RECOMPUTE_EPS
            ):
                break

            arrival_step = corridor_start + total_hops
            endpoint_claims = _call_endpoint_claims(
                fg,
                cfg,
                origin=False,
                step=arrival_step,
                timing_steps=total_hops,
                level=lv,
            )
            destination_cost = math.inf
            for destination in destination_options:
                final_visit_claims = _visit_claims(destination, lv, arrival_step, offsets)
                unavoidable_claims = endpoint_claims | final_visit_claims
                if not unavoidable_claims.isdisjoint(forbidden_rows):
                    continue
                destination_cost = min(
                    destination_cost,
                    math.fsum(max(0.0, dual_view.row_cost(row)) for row in unavoidable_claims),
                )
            arr_offset = (
                0.0
                if _arrival_cost_offset is None
                else float(_arrival_cost_offset.get(arrival_step, math.inf))
            )
            if not math.isfinite(destination_cost) or not math.isfinite(arr_offset):
                delay_lbs.append(math.inf)
                destination_positive_costs.append(math.inf)
                continue
            delay_lbs.append(delay_lb + arr_offset if _arrival_cost_offset is not None else delay_lb)
            destination_positive_costs.append(destination_cost)

        result = tuple(delay_lbs), tuple(destination_positive_costs)
        completion_envelopes[key] = result
        return result

    def completion_can_compete(
        departure_step: int,
        lane_idx: int | None,
        minimum_total_hops: int,
        paid_duals: float,
        *,
        paid_duals_exact: bool,
    ) -> bool:
        """Whether the relaxed completion can improve or win an exact RC tie."""

        if incumbent is None:
            return True
        delay_lbs, destination_positive_costs = completion_envelope(
            departure_step,
            lane_idx,
        )
        first_hops = max(1, minimum_total_hops)
        if first_hops >= len(delay_lbs):
            return False

        incumbent_column = incumbent[1]
        incumbent_prefix = (
            len(incumbent_column.cell_path) - 1,
            incumbent_column.departure_step,
            -1 if incumbent_column.origin_lane_idx is None else incumbent_column.origin_lane_idx,
            -1 if incumbent_column.dest_lane_idx is None else incumbent_column.dest_lane_idx,
        )
        origin_lane_tie = -1 if lane_idx is None else lane_idx
        paid_positive_lb = max(
            0.0,
            paid_duals - (0.0 if paid_duals_exact else _RECOMPUTE_EPS),
        )
        for total_hops in range(first_hops, len(delay_lbs)):
            union_positive_lb = max(
                paid_positive_lb,
                destination_positive_costs[total_hops],
            )
            hop_rc_bound = (
                benefit
                - pi_f
                - delay_lbs[total_hops]
                - union_positive_lb
                + dual_view.max_negative_credit
            )
            if hop_rc_bound > incumbent[0] + _SCORE_EPS:
                return True
            if not paid_duals_exact and (hop_rc_bound >= incumbent[0] - _RECOMPUTE_EPS):
                # Label scores reconstruct paid duals by cancellation.  Keep
                # the wider numerical band competitive; lexicographic equality
                # pruning below is reserved for direct claim sums.
                return True
            if abs(hop_rc_bound - incumbent[0]) <= _SCORE_EPS:
                # The path itself is unknown in this relaxation.  Equality in
                # the first four fields may still hide a lexicographically
                # better path, so retain it; a strictly worse prefix cannot win
                # the pricing tie and is safe to discard.
                possible_prefix = (
                    total_hops,
                    departure_step,
                    origin_lane_tie,
                    destination_lane_tie,
                )
                if possible_prefix <= incumbent_prefix:
                    return True
        return False

    for departure_step in departure_steps:
        _check_deadline(deadline)
        # The label score is the search's ranking currency, and `_prefer` prunes on it, so
        # it has to be denominated in the OBJECTIVE -- not in raw seconds.  Within one time
        # layer `ground + flown` is invariant, so at unit weights the split between them
        # cannot change a comparison and the two currencies coincide exactly.  Under
        # `total_cost` it can: trading one step of ground for one hop of air is free in
        # seconds and worth 2*dt in cost, so an unweighted score calls two labels tied
        # where the objective strictly prefers one, and dominance then keeps whichever the
        # tie-break happened to reach first.
        ground_score = -ground_weight * (departure_step - fg.base_step) * cfg.dt_s
        if incumbent is not None:
            start_score = ground_score if alt_cost == 0.0 else ground_score - alt_cost
            start_upper_bound = benefit + start_score - pi_f + dual_view.max_negative_credit
            if start_upper_bound < incumbent[0] - _RECOMPUTE_EPS:
                continue
        origin_claims = _call_endpoint_claims(
            fg,
            cfg,
            origin=True,
            step=departure_step,
            timing_steps=0,
            level=lv,
        )
        if not origin_claims.isdisjoint(forbidden_rows):
            continue
        for lane_idx, cell, lane_steps in origin_options:
            if keep_roots is not None and (
                departure_step, -1 if lane_idx is None else int(lane_idx)
            ) not in keep_roots:
                continue
            distance_to_go = remaining_distance(cell)
            start_step = departure_step + fg.takeoff_steps[lv] + lane_steps
            if start_step >= fg.max_step:
                continue
            if start_step + distance_to_go > fg.max_step:
                continue
            if distance_to_go > air_hop_limit:
                continue
            visit_claims = _visit_claims(cell, lv, start_step, offsets)
            start_claims = origin_claims | visit_claims
            if not start_claims.isdisjoint(forbidden_rows):
                continue
            start_dual_cost = dual_view.claim_cost(start_claims)
            origin_paid_rows = dual_view.active_claims(start_claims)
            if not completion_can_compete(
                departure_step,
                lane_idx,
                distance_to_go,
                start_dual_cost,
                paid_duals_exact=True,
            ):
                continue
            score = (
                ground_score
                - air_weight * origin_leg_by_lane[lane_idx]
                - start_dual_cost
            )
            label = _Label(score, departure_step, lane_idx, (cell,), origin_paid_rows)
            recent = (cell,)
            key = (cell, recent, origin_paid_rows, None, 0)
            layer = layers.setdefault(start_step, {})
            if _prefer(label, layer.get(key)):
                layer[key] = label

    candidates: list[_Candidate] = []

    def consider_sink(label: _Label, step: int, cell: Cell) -> None:
        """Register one role-certified final arc before label dominance."""

        nonlocal incumbent
        hops = label.hops
        # Hoisted out of the lane loop below: the arrival dwell is a property of when the
        # flight lands, not of which lane it lands on, and `destination_options` groups
        # every lane sharing a cell -- so inside the loop this recomputed one answer per
        # lane.  Its `forbidden_rows` verdict is likewise lane-independent, hence `return`.
        destination_claims = _call_endpoint_claims(
            fg,
            cfg,
            origin=False,
            step=step,
            timing_steps=hops,
            level=lv,
        )
        if not destination_claims.isdisjoint(forbidden_rows):
            return
        if _rt_sink_hook is not None:
            for dest_lane_idx in destination_options[cell]:
                improved = _rt_sink_hook(
                    incumbent,
                    label.departure_step,
                    label.origin_lane_idx,
                    dest_lane_idx,
                    step,
                    label.path,
                    record_sink=True,
                )
                if improved is not None and (
                    incumbent is None or improved[0] > incumbent[0] + _SCORE_EPS
                ):
                    incumbent = improved
            return
        for dest_lane_idx in destination_options[cell]:
            # `_path_claims` is deliberately left uncached: this is the verbatim oracle any
            # later acceleration is measured and certified against, and a cache here would
            # be one more thing to keep honest.  (Its own `endpoint_cache`/`visit_cache`
            # parameters exist for callers that have made that argument; this one has not.)
            claims = _path_claims(fg, cfg, label, dest_lane_idx, level=lv)
            if not claims.isdisjoint(forbidden_rows):
                continue
            delay_s = _path_delay_s(fg, cfg, label, model, level=lv)
            reduced_cost = model.reduced_cost(
                benefit=benefit,
                cost=delay_s,
                dual_cost=dual_view.claim_cost(claims),
                pi_f=pi_f,
            )
            candidate = _Candidate(
                reduced_cost,
                delay_s,
                label,
                dest_lane_idx,
            )
            candidates.append(candidate)
            # A certified improving sink tightens the safe lower-bound pruning
            # for every later time layer.
            if incumbent is None or reduced_cost > incumbent[0] + _SCORE_EPS:
                canonical = _canonical_candidate(
                    candidate,
                    fg,
                    dual_view,
                    pi_f,
                    cfg,
                    benefit,
                    forbidden_rows,
                    model,
                    level=lv,
                )
                if canonical is not None and (
                    incumbent is None or canonical[0] > incumbent[0] + _SCORE_EPS
                ):
                    incumbent = canonical

    for step in range(fg.min_step, fg.max_step + 1):
        _check_deadline(deadline)
        layer = layers.pop(step, None)
        if not layer:
            continue
        for label_index, ((cell, recent, origin_paid_rows, first_hop, _hops), label) in enumerate(
            sorted(
                layer.items(),
                key=lambda item: (item[0][0], item[0][1], item[1].tie_key),
            )
        ):
            if label_index % 128 == 0:
                _check_deadline(deadline)
            hops = label.hops
            if hops >= air_hop_limit:
                continue
            if step + 1 > fg.max_step:
                continue
            paid_cells, paid_cell_rows = _paid_cell_rows(origin_paid_rows)
            if incumbent is not None:
                ground_delay = (label.departure_step - fg.base_step) * cfg.dt_s
                origin_leg = origin_leg_by_lane[label.origin_lane_idx]
                # ``label.score`` is the negative sum of the WEIGHTED ground delay and
                # flown time so far, plus the de-duplicated duals paid so far.  Duals are
                # already in reduced-cost currency and are never weighted, so inverting
                # the same decomposition recovers them exactly -- which is why the two
                # weights below must track the ones the score was built with.
                # Term by term, NOT `air_weight * (origin_leg + hops * dt)`: the grouped
                # form changes the association and so is not bit-identical to the unweighted
                # expression it replaced.  This function is the oracle any compiled pricing
                # path gets certified against, so its arithmetic has to be reproducible
                # exactly, not just to within a tolerance.
                paid_duals = (
                    -label.score
                    - ground_weight * ground_delay
                    - air_weight * origin_leg
                    - air_weight * (hops * cfg.dt_s)
                )
                distance_to_go = remaining_distance(cell)
                # The endpoint-aware envelope lower-bounds the positive price
                # of the eventual row union without double-counting overlaps.
                # It also handles exact RC ties in the same hops-first order as
                # candidates.
                if not completion_can_compete(
                    label.departure_step,
                    label.origin_lane_idx,
                    hops + distance_to_go,
                    paid_duals,
                    paid_duals_exact=False,
                ):
                    continue
            for neighbour in fg_level.outgoing_neighbors(cell):
                if neighbour in recent[:revisit_depth]:
                    continue
                # ``recent[1]`` (the predecessor) is part of this label's dominance key.
                if fg.turn_below_90 and hops and not turn_allowed_at(recent[1], cell, neighbour):
                    continue
                first_arc = hops == 0
                finish_allowed = (
                    neighbour in destination_options
                    and fg_level.hop_allowed_for_role(
                        cell,
                        neighbour,
                        first=first_arc,
                        last=True,
                    )
                )
                continuation_allowed = fg_level.hop_allowed_for_role(
                    cell,
                    neighbour,
                    first=first_arc,
                    last=False,
                )
                if not finish_allowed and not continuation_allowed:
                    continue
                distance_to_go = remaining_distance(neighbour)
                next_step = step + 1
                if next_step + distance_to_go > fg.max_step:
                    continue
                if hops + 1 + distance_to_go > air_hop_limit:
                    continue
                # Same per-arc guard as the feasible search: a set built only to be tested.
                if _visit_hits_forbidden(neighbour, lv, next_step, offsets, forbidden_rows):
                    continue
                # Price the visit window from ``DualView``'s prefix sums instead of
                # materializing its ``RowKey`` set, which cost one ``RowKey.__new__`` (four
                # ``operator.index`` calls) per row purely to sum them.  Rows the origin
                # endpoint already paid must not be charged twice; that overlap is confined to
                # the endpoint's own cells, so the guard below is a miss on essentially every
                # arc.
                visit_cost = dual_view.visit_cost(neighbour, lv, next_step)
                if neighbour in paid_cells:
                    visit_cost -= math.fsum(
                        price
                        for row_step in visit_rows(next_step, offsets)
                        if (price := paid_cell_rows.get((neighbour, row_step))) is not None
                    )
                next_recent = (neighbour, *recent[: state_history_depth - 1])
                next_label = _Label(
                    label.score - air_dt_s - visit_cost,
                    label.departure_step,
                    label.origin_lane_idx,
                    (*label.path, neighbour),
                    origin_paid_rows,
                )
                next_first_hop = (
                    ((cell, neighbour) if first_hop is None else first_hop)
                    if track_first_hop
                    else None
                )
                if finish_allowed:
                    consider_sink(next_label, next_step, neighbour)
                if not continuation_allowed:
                    continue
                key = (
                    neighbour,
                    next_recent,
                    origin_paid_rows,
                    next_first_hop,
                    next_label.hops,
                )
                next_layer = layers.setdefault(next_step, {})
                if _prefer(next_label, next_layer.get(key)):
                    next_layer[key] = next_label

    if _rt_sink_hook is not None:
        return (-math.inf, None) if incumbent is None else incumbent
    best = _certify_candidates(
        candidates,
        fg,
        dual_view,
        pi_f,
        cfg,
        benefit,
        forbidden_rows,
        model,
        incumbent=incumbent,
        deadline=deadline,
        additional_columns=additional_columns, column_limit=column_limit,
        level=lv,
    )
    return (-math.inf, None) if best is None else best


_kernel_fallback_warned = False
# Same warn-once-per-process discipline as `_kernel_fallback_warned`, and for the same
# reason: a budget the pool could not grow into is silent, and per-flight it would be a
# thousand identical lines rather than a signal.  Two flags rather than one because the two
# conditions want different responses -- see `_warn_budget_growth`.
_kernel_restart_warned = False
_kernel_budget_warned = False
# Flights already reported as near the label ceiling.  Per FLIGHT rather than once per
# process, because "which flights have no headroom left" is the diagnostic -- and per
# flight rather than per (flight, sweep), because a flight that is big in one sweep is big
# in all of them and repeating it every iteration would bury the next distinct one.
_kernel_high_water_warned: set = set()

# Per-process tally of exact-pricing calls and how many fell back out of the kernel.
#
# A fallback is slower but produces the RIGHT answer, so nothing downstream can notice it:
# the objective, the columns and the tests are all identical, only the clock moves.  Counting
# it is the only way a production run can report "the compiled path served 100% of pricing"
# rather than assume it.
#
# Per PROCESS, deliberately: under a worker pool each worker keeps its own tally and
# `pricing_pool` returns the delta per task, because a parent-side counter would report zero
# forever while every fallback happened somewhere else.
#
# `fell_back` alone cannot be acted on, because it conflates causes that call for opposite
# responses: numba missing (install it), a graph the packer refuses (a modelling limit), a
# deadline (raise the budget) and a label pool that could not grow far enough (a SCALE
# problem, and the only one that gets worse as the instance does).  The last two counters
# split that one out, and they are a pair on purpose -- `label_restarts` is the precursor
# and `budget_declined` is the failure, so a run whose restarts climb while declines stay 0
# is one that is paying for the pool it needs without losing the compiled path yet.
#
# A `Counter` rather than a fixed dict because `price_flight` also tallies one key per
# `Declined` member, and the reachable set of those depends on the instance.
_KERNEL_STATS: Counter[str] = Counter(
    {"priced": 0, "fell_back": 0, "label_restarts": 0, "budget_declined": 0}
)


def kernel_stats() -> dict[str, int]:
    """Snapshot this process's compiled-pricing tally."""

    return dict(_KERNEL_STATS)


#: The LAST compiled search's per-flight facts, for the caller that wants them PER FLIGHT
#: rather than summed.  `_KERNEL_STATS` is a running total and cannot answer "which flight
#: was the straggler" -- the question that decides whether skip-filtering the cheap flights
#: would help at all, since a pool's makespan is set by its slowest single task.
#:
#: A module global rather than a return value because `_best_column_compiled` has nine
#: return sites and every one of them is a `Declined` member or a column; widening that
#: contract to carry diagnostics would put a profiling concern in the type every caller
#: matches on.  It is written unconditionally and read by whoever cares.
_LAST_SEARCH: dict[str, Any] = {}


def last_search_record() -> dict[str, Any]:
    """The last compiled search's facts, or ``{}`` if none ran in this process.

    Returns a COPY: the caller in `pricing_pool` ships this across a process boundary, and
    handing out the live dict would let the next flight's search mutate a record already
    queued for pickling.
    """

    return dict(_LAST_SEARCH)


def clear_search_record() -> None:
    """Forget the last search, so a caller can tell "did not run" from "ran previously".

    Without this a flight that declines BEFORE reaching the kernel -- no numba, multi-level
    graph, refused topology -- would report the previous flight's labels as its own, which
    is the most misleading possible answer for a straggler hunt.
    """

    _LAST_SEARCH.clear()


class Declined(enum.Enum):
    """Why the compiled search did not run. Members are the reasons the reference is used.

    There is NO runtime cross-check that the kernel explored the same set as ``_best_column``:
    a completing kernel returns ``(reduced_cost, column)`` and the inference from "ran to
    completion" to "this is the reference's column" is carried entirely by the test suite at
    build time, by design. So the return value must distinguish "ran" from "declined, run the
    reference", and say WHY -- the reasons warrant opposite responses ("numba isn't installed"
    is a shrug; a saturated partial expansion means the numeric machinery the parity argument
    rests on hit a wall). Only the budget members vary at runtime with the instance and that
    iteration's duals, which is why this cannot be a startup check and the reason has to ride
    on the return value.

    An ``Enum`` because it pickles by name. A plain ``object()`` sentinel pickles happily but
    arrives in a pool worker as a *different instance*, so ``result is sentinel`` is always
    False across a process boundary -- a bug the sequential path (nothing pickled) could never
    catch, so it would surface first on a production timeout under a pool.
    """

    NO_NUMBA = "numba_unavailable"
    TOPOLOGY = "topology_refused"
    ROWS = "rows_refused"
    NO_DESTINATION = "no_reachable_destination"
    MISSING_CELL = "origin_cell_not_packed"
    #: A forbidden row landed outside the packed clock, so the bitmap does not carry it.
    #: The kernel would then explore a state the reference forbids and return a column the
    #: reference cannot -- a WRONG answer, not a slow one, and the one failure mode the
    #: parity harness cannot catch, because nothing raises. `prepare_forbidden` already
    #: counted these and said "the caller must refuse the compiled path"; this is the
    #: caller doing so.
    FORBIDDEN_UNMAPPED = "forbidden_row_outside_clock"
    LABEL_BUDGET = "label_pool_exhausted"
    STATE_BUDGET = "dominance_table_exhausted"
    HEAP_BUDGET = "heap_exhausted"
    FSUM_OVERFLOW = "fsum_partials_overflowed"
    DEADLINE = "cancelled"
    #: A kernel status with no member of its own.  Unreachable today; it exists so that
    #: adding a status to `dp_kernel` degrades to a fallback rather than to a `KeyError`
    #: raised from the function whose entire job is to decline gracefully.
    KERNEL_STATUS = "unmapped_kernel_status"


def _status_reason(kernel, status) -> Declined:
    """Map a kernel stop status onto its reason. Built per call: `kernel` is imported lazily."""

    return {
        kernel.STATUS_LABEL_LIMIT: Declined.LABEL_BUDGET,
        kernel.STATUS_STATE_LIMIT: Declined.STATE_BUDGET,
        # `feasible_dag`'s heap, which `price_dag` never raises: the two searches share the
        # status code, and only the feasible one grows a heap.
        kernel.STATUS_CANDIDATE_LIMIT: Declined.HEAP_BUDGET,
        kernel.STATUS_FSUM_OVERFLOW: Declined.FSUM_OVERFLOW,
    }.get(status, Declined.KERNEL_STATUS)


def _warn_budget_growth(kernel, fg: FlightGraph, result) -> None:
    """Record and announce what the compiled search's label budget cost this flight.

    Two conditions, warned once per process each, because they call for different responses
    and reporting them as one number would hide the cheaper one behind the louder one:

    * **Restarts.** ``result.attempts > 1`` means a budget filled and the search re-ran from
      its first layer, throwing away every sink certification the previous attempt had
      already paid for.  The answer is unchanged -- a budget bounds work, never the search --
      so this is invisible except as a slow flight (``DagResult.attempts`` is the number to
      read when a flight is unexpectedly expensive).
    * **Declines.** The search stopped without finishing, so this flight fell back to the
      Python reference -- same column, slower.  The advice is split by cause, because the two
      that land here are opposites: a budget status means the pool hit
      :data:`~.dp_kernel.MAX_LABEL_CAPACITY`, which is a knob and not a wall, while
      ``FSUM_OVERFLOW`` means a partial expansion saturated and a SCORE would have been
      wrong -- telling someone to raise a ceiling in that case would be worse than saying
      nothing.

    Per process, so under a worker pool each worker warns for itself.  The counters are
    per process too, which means a parallel sweep's totals live in the workers -- the
    aggregate a parent already sees is ``kernel_fell_back``, which every decline here also
    increments one level up in :func:`price_flight`.

    Parameters
    ------------
    - kernel (module): the compiled ``dp_kernel`` module, supplying the ``STATUS_*`` codes and
      label-capacity constants.
    - fg (FlightGraph): the flight being priced, read for its ``flight_id`` in the warnings.
    - result (DagResult): the compiled search's result -- ``status``, ``n_labels``,
      ``attempts``, and ``budget``.

    Return
    --------
    - output (None): increments the per-process ``_KERNEL_STATS`` counters and prints
      once-per-process warnings to stderr; mutates the module-global warn-once flags.
    """

    global _kernel_restart_warned, _kernel_budget_warned

    # A search that FILLED past `LABEL_HIGH_WATER_WARN` is one that would have declined to the
    # pure-Python reference under the previous, lower ceiling.  It succeeded, so nothing here
    # is wrong -- but its headroom is gone, and the decline warning below only fires once it is
    # too late.  This is the one that fires while there is still time to act (a bootstrap
    # cutoff, a narrower objective, fewer flights per batch).
    #
    # Gated on STATUS_OK, and not merely to be tidy: a search that DECLINED already gets a
    # more specific warning below, and saying "no headroom left" about a search that
    # already ran out of it is noise on top of the real message.  The status test also
    # short-circuits before `n_labels`, which is what lets a caller hand this function a
    # decline that never filled a pool.
    if result.status == kernel.STATUS_OK and result.n_labels >= kernel.LABEL_HIGH_WATER_WARN:
        flight_id = fg.request.flight_id
        if flight_id not in _kernel_high_water_warned:
            _kernel_high_water_warned.add(flight_id)
            print(
                f"WARNING: compiled colgen pricing filled {result.n_labels:,} labels on "
                f"flight {flight_id} -- at or past {kernel.LABEL_HIGH_WATER_WARN:,}, which "
                f"was the ceiling before it was raised to "
                f"{kernel.MAX_LABEL_CAPACITY:,} ({result.n_labels * 40 / 1e9:.2f} GB of "
                f"label arena, PER pricing worker). The answer is correct; the headroom is "
                f"not. This flight declines to the reference search if its demand grows",
                file=sys.stderr,
            )

    if result.attempts > 1:
        _KERNEL_STATS["label_restarts"] += result.attempts - 1
        if not _kernel_restart_warned:
            _kernel_restart_warned = True
            print(
                f"WARNING: compiled colgen pricing restarted its label pool "
                f"{result.attempts - 1}x on flight {fg.request.flight_id} (now "
                f"{result.budget[0]:,} labels) -- the answer is unchanged, the search is "
                f"not; a graph-cached budget means later iterations should not repeat this",
                file=sys.stderr,
            )
    if result.status in (kernel.STATUS_OK, kernel.STATUS_CANCELLED):
        return
    _KERNEL_STATS["budget_declined"] += 1
    if _kernel_budget_warned:
        return
    _kernel_budget_warned = True
    name = kernel.STATUS_NAMES.get(result.status, str(result.status))
    if result.status == kernel.STATUS_FSUM_OVERFLOW:
        remedy = (
            "this is a CORRECTNESS stop, not a budget one -- an exact-sum expansion "
            "saturated, so the kernel refused to report a score it could not stand behind"
        )
    else:
        remedy = (
            "raise dp_kernel.MAX_LABEL_CAPACITY / MAX_LOG2CAP if this instance is simply "
            "larger than they assume"
        )
    print(
        f"WARNING: compiled colgen pricing gave up on flight {fg.request.flight_id} with "
        f"{name} after {result.attempts} attempts ({result.budget[0]:,} labels, 2^"
        f"{result.budget[1]} states) -- falling back to the pure-Python reference search, "
        f"3-4.5x slower for the same column. {remedy}",
        file=sys.stderr,
    )


def _dp_kernel():
    """The compiled kernel module, or ``None`` when numba is unavailable.

    Warns once per process rather than per flight. The warning exists because the failure is
    silent and expensive: a sweep that quietly ran the reference everywhere looks exactly like
    a slow sweep.
    """

    global _kernel_fallback_warned
    try:
        from . import dp_kernel
    except ImportError:
        if not _kernel_fallback_warned:
            _kernel_fallback_warned = True
            print(
                "WARNING: compiled colgen pricing kernel unavailable (numba import "
                "failed) -- using the pure-Python reference search",
                file=sys.stderr,
            )
        return None
    return dp_kernel


def _dag_candidates(
    result,
    topology,
    fg: FlightGraph,
    cfg: SimConfig,
    dual_view: DualView,
    pi_f: float,
    benefit: float,
    forbidden_rows: AbstractSet[RowKey],
    model: CostModel,
    *,
    deadline: float | None = None,
    level: int = 0,
) -> list[_Candidate]:
    """Price the compiled search's sinks into the ``_Candidate`` list Tier 2 ranks.

    This is ``consider_sink``'s pricing half -- the part the kernel cannot do, because
    ``_path_delay_s`` reaches ``fold_corners_to_columns`` and a ``np.linalg.norm(...).sum()``
    whose pairwise summation numba does not reproduce.

    Two memos that the reference declines and this is entitled to, both answer-identical:

    * ``_path_claims``' own ``endpoint_cache``/``visit_cache`` parameters, which exist for
      exactly this caller. Sink proposals share path prefixes and corridor start steps, so
      ``(cell, visit_step)`` repeats heavily.
    * the provisional reduced cost itself, per LABEL rather than per lane. Neither
      ``_path_claims`` (which opens with ``del dest_lane_idx``) nor ``_path_delay_s`` takes
      the destination lane, so the reference recomputes an identical number once per lane
      on every multi-lane arrival.

    The two ``forbidden_rows`` gates are applied here rather than in the kernel, which is
    why the kernel is allowed to register a sink the reference rejects: reproducing the two
    endpoint span rules in numba to save work Tier 2 redoes anyway would be a second place
    for them to drift.

    Parameters
    ------------
    - result (DagResult): the compiled search result, supplying ``candidates`` and ``paths``.
    - topology (PreparedTopology): supplies ``cell_q``/``cell_r`` for cell reconstruction.
    - fg (FlightGraph): the flight graph, supplying the request and geometry.
    - cfg (SimConfig): supplies the geometry, clock, and nominal speed.
    - dual_view (DualView): the dual view scoring each sink's rows.
    - pi_f (float): the flight's dual (``pi_f``).
    - benefit (float): the per-flight benefit ``M``.
    - forbidden_rows (AbstractSet[RowKey]): rows that must stay clear.
    - model (CostModel): cost weights for the delay ruler.
    - deadline (float | None): ``time.monotonic`` deadline; ``None`` disables the check.

    Return
    --------
    - output (list[_Candidate]): one priced ``_Candidate`` per sink that clears both
      forbidden-row gates, for Tier 2 to rank.
    """

    lv = int(level)
    cells = list(zip(topology.cell_q.tolist(), topology.cell_r.tolist()))
    endpoint_cache: dict[tuple[bool, int, int], frozenset[RowKey]] = {}
    visit_cache: dict[tuple[Cell, int], frozenset[RowKey]] = {}
    priced: dict[int, tuple[frozenset[RowKey], float, float, float] | None] = {}
    labels: dict[int, _Label] = {}
    candidates: list[_Candidate] = []

    for index, entry in enumerate(result.candidates):
        if index % 128 == 0:
            _check_deadline(deadline)
        departure_step, origin_lane, dest_lane, arrival_step, label_index = entry
        label = labels.get(label_index)
        if label is None:
            label = _Label(
                0.0,
                departure_step,
                None if origin_lane < 0 else origin_lane,
                tuple(cells[cell] for cell in result.paths[label_index]),
                _EMPTY_ROWS,
            )
            labels[label_index] = label
        entry_priced = priced.get(label_index, ...)
        if entry_priced is ...:
            destination_claims = _call_endpoint_claims(
                fg, cfg, origin=False, step=arrival_step, timing_steps=label.hops, level=lv
            )
            claims = _path_claims(fg, cfg, label, None, endpoint_cache, visit_cache, level=lv)
            if not destination_claims.isdisjoint(forbidden_rows) or not claims.isdisjoint(
                forbidden_rows
            ):
                entry_priced = None
            else:
                delay_s = _path_delay_s(fg, cfg, label, model, level=lv)
                dual_cost = dual_view.claim_cost(claims)
                entry_priced = (
                    claims,
                    delay_s,
                    model.reduced_cost(
                        benefit=benefit,
                        cost=delay_s,
                        dual_cost=dual_cost,
                        pi_f=pi_f,
                    ),
                    dual_cost,
                )
            priced[label_index] = entry_priced
        if entry_priced is None:
            continue
        claims, delay_s, reduced_cost, dual_cost = entry_priced
        candidates.append(
            _Candidate(
                reduced_cost, delay_s, label, None if dest_lane < 0 else dest_lane,
                claims, dual_cost,
            )
        )
    return candidates


def _best_column_compiled(
    fg: FlightGraph,
    dual_view: DualView,
    pi_f: float,
    cfg: SimConfig,
    benefit: float,
    forbidden_rows: AbstractSet[RowKey],
    *,
    incumbent: tuple[float, Column] | None = None,
    deadline: float | None = None,
    model: CostModel = DELAY_MODEL,
    keep_roots: frozenset[tuple[int, int]] | None = None,
    record_budget: bool = True,
    additional_columns: list[Column] | None = None,
    column_limit: int = 1,
    preparation: dp_prepare.PricingPreparation | None = None,
    _departure_steps: Iterable[int] | None = None,
    level: int = 0,
) -> tuple[float, Column | None] | Declined:
    """``_best_column`` over the compiled search: ``(reduced_cost, column)``, or a reason.

    A 2-tuple means the compiled search ran to completion, and because it reproduces the
    reference's explored set exactly -- same roots, same completion gate, same mid-sweep
    incumbent, same dominance ties -- its sink set is the reference's, so ranking it gives
    the reference's column. A :class:`Declined` means the caller must run ``_best_column``,
    and says which of the eight reachable causes applied.

    Note what completing is NOT: a residual-bound argument over a superset search. This
    kernel reproduces the reference's explored set exactly rather than searching more and
    certifying separately, which is why there is no ``label_limit`` ladder here --
    ``price_dag`` grows its own budgets and either finishes or says it did not. (A
    *bootstrap* round is a different thing and does exist, in ``price_flight``, where both
    searches receive its result; see :func:`_bootstrap_incumbent`.)

    A deadline is enforced two ways, because neither alone is enough: ``_check_deadline``
    between the Python stages, and a watchdog that sets the kernel's ``cancel`` flag, which
    it polls per time layer. An ``@njit(nogil=True)`` function cannot read a clock, and
    with geometric budget growth one call can run for minutes.

    Parameters
    ------------
    - fg (FlightGraph): the flight graph whose space-time DAG is searched.
    - dual_view (DualView): the dual view scoring each candidate's rows.
    - pi_f (float): the flight's dual (``pi_f``).
    - cfg (SimConfig): supplies the geometry, clock, and nominal speed.
    - benefit (float): the per-flight benefit ``M``.
    - forbidden_rows (AbstractSet[RowKey]): rows that must stay clear.
    - incumbent (tuple[float, Column] | None): an already-certified cutoff that warm-starts
      pruning.
    - deadline (float | None): ``time.monotonic`` deadline; ``None`` disables the check.
    - model (CostModel): cost weights for the delay ruler; defaults to ``DELAY_MODEL``.
    - keep_roots (frozenset[tuple[int, int]] | None): allowlist of ``(departure_step,
      lane_idx)`` roots; ``None`` searches every root.
    - record_budget (bool): whether to record and warn about the label budget via
      :func:`_warn_budget_growth`; defaults to ``True``.

    Return
    --------
    - output (tuple[float, Column | None] | Declined): the winning ``(reduced_cost, column)``
      (or ``(-math.inf, None)``) when the compiled search completes, else a ``Declined`` reason
      telling the caller to run ``_best_column``.
    """

    kernel = _dp_kernel()
    if kernel is None:
        return Declined.NO_NUMBA
    lv = int(level)
    if not 0 <= lv < len(fg.levels):
        raise ValueError(f"level {lv} is outside [0, {len(fg.levels)})")

    _check_deadline(deadline)
    if preparation is not None:
        preparation.check(fg, cfg, dual_view, benefit, pi_f, model, forbidden_rows, level=lv)
    topology, rows = (dp_prepare.prepared_for(fg, cfg, level=lv) if preparation is None
                      else preparation.topology_rows)
    if not topology.ok:
        return Declined.TOPOLOGY
    if not rows.ok:
        return Declined.ROWS

    duals = (dp_prepare.prepare_duals(dual_view, fg, topology, rows) if preparation is None
             else preparation.duals)
    envelopes = preparation.envelopes(incumbent, deadline) if preparation else dp_prepare.CompletionEnvelopes(
        fg,
        cfg,
        dual_view,
        benefit=benefit,
        pi_f=pi_f,
        model=model,
        forbidden_rows=forbidden_rows,
        incumbent=incumbent,
        deadline=deadline,
        level=lv,
    )
    variants = dp_prepare.prepare_variants(
        fg,
        cfg,
        dual_view,
        topology,
        rows,
        benefit=benefit,
        pi_f=pi_f,
        cost_cutoff=None if incumbent is None else incumbent[0],
        model=model,
        forbidden_rows=forbidden_rows,
        envelopes=envelopes,
        keep_roots=keep_roots,
        preparation=preparation,
        departure_steps=_departure_steps,
        level=lv,
    )
    if not variants.ok:
        # Unreachable today, and kept anyway.  `prepare_variants` has exactly two returns and
        # the failing one only ever propagates `topology.unsupported_reason or
        # rows.unsupported_reason`, both of which the guard above already caught -- so this
        # cannot fire without one of those two first.  A root set that the gate pruned to
        # nothing is a different thing entirely: it comes back `ok` with empty arrays and
        # correctly PROVES that no improving column exists.
        return Declined.TOPOLOGY if not topology.ok else Declined.ROWS
    pack = (dp_prepare.prepare_forbidden(forbidden_rows, fg, rows, topology)
            if preparation is None else preparation.forbidden)
    if pack.n_unmapped:
        # Every other Declined here costs time; this one would cost correctness. A dropped
        # forbidden row does not narrow the search, it WIDENS it past what the reference
        # allows, so the kernel can return a column carrying a claim the master forbade.
        return Declined.FORBIDDEN_UNMAPPED

    # `record_budget=False` skips BOTH halves of the graph's budget memo, and it has to be
    # both.  A restricted search shares this cache with the unrestricted one that follows it,
    # and would corrupt it in each direction: reading, a 4-departure bootstrap would allocate
    # the FULL search's pool (up to `MAX_LABEL_CAPACITY`) for a search that needs a sliver of
    # it; writing, the memo would end up holding the bootstrap's tiny budget, and
    # since the write below sits past the `status != OK` guard, a declining flight -- the one
    # this is all for -- would keep that number and make every later iteration re-climb the
    # ladder from it.  Answer-neutral either way; the cost is entirely in wasted work.
    budget = None
    if record_budget:
        with fg._search_cache.lock:
            budget = fg._search_cache.dag_budget
    sizes = {}
    if budget is not None:
        # What the last completed search on this graph needed.  The duals move every
        # iteration but the geometry does not, so this is a good estimate and never more
        # than an estimate -- `price_dag` still grows from it if this iteration explores
        # further.  A budget bounds work, never the search, so it cannot move an answer.
        sizes = dict(
            label_capacity=budget[0], log2cap=budget[1], candidate_capacity=budget[2]
        )

    cancel = np.zeros(1, dtype=np.uint8)
    watchdog = None
    if deadline is not None:
        _check_deadline(deadline)
        watchdog = threading.Timer(
            max(0.0, deadline - time.monotonic()), _cancel_search, args=(cancel,)
        )
        watchdog.daemon = True
        watchdog.start()
    try:
        result = kernel.price_dag(
            topology,
            rows,
            duals,
            variants,
            pack,
            air_weight=model.air_weight,
            dt_s=cfg.dt_s,
            benefit=benefit,
            pi_f=pi_f,
            envelopes=envelopes,
            certify=_sink_certifier(
                fg, dual_view, pi_f, cfg, benefit, forbidden_rows, model, deadline=deadline,
                level=lv,
            ),
            cancel=cancel,
            **sizes,
        )
    except PricingTimeout as exc:
        partial = getattr(exc, "dag_result", None)
        if partial is not None:
            _warn_budget_growth(kernel, fg, partial)
            _LAST_SEARCH.update(
                flight_id=int(fg.request.flight_id),
                n_labels=int(partial.n_labels),
                attempts=int(partial.attempts),
                label_budget=int(partial.budget[0]),
                turn_rejected=int(partial.turn_rejected),
                status=kernel.STATUS_NAMES.get(partial.status, str(partial.status)),
            )
        raise
    finally:
        if watchdog is not None:
            watchdog.cancel()

    # Before the status checks, so a search that restarted and THEN ran out of clock is
    # still recorded as having restarted -- `_check_deadline` below raises out of here.
    _warn_budget_growth(kernel, fg, result)
    # Recorded at the same site and for the same reason: every path out of here below this
    # line is a decline, and a decline is exactly the case a straggler hunt needs the
    # numbers for.  Plain ints and a str so this pickles back from a pool worker without
    # dragging `DagResult` or the kernel module across the boundary.
    _LAST_SEARCH.update(
        flight_id=int(fg.request.flight_id),
        n_labels=int(result.n_labels),
        attempts=int(result.attempts),
        label_budget=int(result.budget[0]),
        turn_rejected=int(result.turn_rejected),
        status=kernel.STATUS_NAMES.get(result.status, str(result.status)),
    )

    if result.status == kernel.STATUS_CANCELLED:
        # The watchdog fired, so the deadline has passed.  Falling back to the reference
        # here would spend the caller's whole remaining budget re-running what was just
        # abandoned; `solver.py` turns this into `termination_reason = "time_limit"`.
        _check_deadline(deadline)
        return Declined.DEADLINE
    if result.status != kernel.STATUS_OK:
        return _status_reason(kernel, result.status)

    if record_budget:
        with fg._search_cache.lock:
            fg._search_cache.dag_budget = result.budget

    try:
        candidates = _dag_candidates(
            result,
            topology,
            fg,
            cfg,
            dual_view,
            pi_f,
            benefit,
            forbidden_rows,
            model,
            deadline=deadline,
            level=lv,
        )
        best = _certify_candidates(
            candidates,
            fg,
            dual_view,
            pi_f,
            cfg,
            benefit,
            forbidden_rows,
            model,
            incumbent=result.incumbent,
            deadline=deadline,
            additional_columns=additional_columns, column_limit=column_limit,
            level=lv,
        )
    except PricingTimeout:
        _LAST_SEARCH["status"] = kernel.STATUS_NAMES.get(kernel.STATUS_CANCELLED, "CANCELLED")
        raise
    return (-math.inf, None) if best is None else best


def _cancel_search(flag) -> None:
    """Watchdog body: ask the kernel to stop at its next time layer."""

    flag[0] = 1


def _feasible_compiled(
    fg: FlightGraph,
    cfg: SimConfig,
    *,
    forbidden: AbstractSet[RowKey],
    best_column: Column | None,
    improve_below_delay_s: float | None,
    origin_options,
    offsets,
    origin_fold_lb,
    destination_fold_lb: float,
    destination_fold_exact: bool,
    reference_time_s: float,
    reference_m: float,
    remaining_distance,
    delay_bound,
    column_key,
    view: DualView,
    deadline: float | None,
    model: CostModel,
    departure_steps: Iterable[int] | None = None,
    level: int = 0,
):
    """``find_feasible_column``'s search, compiled; a :class:`Declined` when it cannot run.

    The **start loop stays in Python** and the kernel gets its result. That is not laziness:
    the guards need ``_endpoint_claims`` sets and the reference's own ``break`` on the
    incumbent's delay, and the loop runs a few hundred times against the search's hundreds of
    thousands of arc relaxations.

    Every sink still goes back to Python, because ``_canonical_candidate`` is the exact gate
    that judges them and it reaches the whole geometry stack. There are a few hundred sinks
    against those same hundreds of thousands of arcs, which is what makes pausing per sink
    affordable.

    Parameters
    ------------
    - fg (FlightGraph): the flight's space-time graph; must have been built with ``cfg``.
    - cfg (SimConfig): the config used to build ``fg``; supplies geometry and the clock.
    - forbidden (AbstractSet[RowKey]): rows a feasible column may not claim.
    - best_column (Column | None): the incumbent to beat; bounds the start loop and ranking.
    - improve_below_delay_s (float | None): when set, stop at the first certified column whose
      delay is strictly below it.
    - origin_options (Iterable): the origin start options as ``(lane_idx, cell, steps)`` tuples.
    - offsets (tuple[int, int]): the inclusive derived cell window ``(lo, hi)``.
    - origin_fold_lb (Mapping): per-lane origin fold, lane index -> ``(fold_s, exact)``.
    - destination_fold_lb (float): the destination fold leg lower bound in seconds.
    - destination_fold_exact (bool): whether the destination fold retains its cell.
    - reference_time_s (float): the reference (geodesic) flight time in seconds.
    - reference_m (float): the reference distance in metres, gating exact folding.
    - remaining_distance (Callable): maps a cell to its admissible remaining hop count.
    - delay_bound (Callable): maps ``(departure_step, lane_idx, hops, remaining)`` to a delay
      lower bound.
    - column_key (Callable): maps a column to the canonical sort key used to break ties.
    - view (DualView): the (empty) dual view used when certifying candidates.
    - deadline (float | None): ``time.monotonic`` cutoff; reaching it raises ``PricingTimeout``.
    - model (CostModel): the objective the bounds and canonical gate use.

    Return
    --------
    - output (Column | None | Declined): the best (or first-improving) feasible column,
      ``best_column`` when no root survives, or a ``Declined`` reason when the compiled search
      cannot run.
    """

    kernel = _dp_kernel()
    if kernel is None:
        return Declined.NO_NUMBA
    lv = int(level)
    if not 0 <= lv < len(fg.levels):
        raise ValueError(f"level {lv} is outside [0, {len(fg.levels)})")
    alt_s = level_altitude_s(cfg, lv)
    alt_cost = 0.0 if alt_s == 0.0 else model.altitude_per_s * alt_s
    topology, rows = dp_prepare.prepared_for(fg, cfg, level=lv)
    if not topology.ok:
        return Declined.TOPOLOGY
    if not rows.ok:
        return Declined.ROWS
    if topology.dest_lane_idx.size == 0:
        return Declined.NO_DESTINATION
    cell_index = {
        (int(q), int(r)): i
        for i, (q, r) in enumerate(zip(topology.cell_q.tolist(), topology.cell_r.tolist()))
    }

    # Fold legs by lane, indexed `lane + 1` so the laneless origin (-1) lands at 0.
    n_lanes = 1 + max((idx for idx, _c, _s in origin_options if idx is not None), default=-1)
    lane_fold_s = [0.0] * (n_lanes + 1)
    lane_fold_exact = [0] * (n_lanes + 1)
    for lane_idx, _cell, _steps in origin_options:
        fold_s, exact = origin_fold_lb[lane_idx]
        slot = 0 if lane_idx is None else lane_idx + 1
        lane_fold_s[slot] = fold_s
        lane_fold_exact[slot] = 1 if (reference_m > 1e-9 and exact and destination_fold_exact) else 0

    # --- the reference's start loop, verbatim, emitting roots instead of heap entries ----
    roots: list[tuple[int, int, int, int, float, int]] = []
    dep_iter = (
        range(fg.base_step, fg.latest_departure_step + 1)
        if departure_steps is None
        else departure_steps
    )
    for departure_step in dep_iter:
        _check_deadline(deadline)
        ground_delay_s = (departure_step - fg.base_step) * cfg.dt_s
        min_step_cost = evaluate_cost(model, ground_s=ground_delay_s, altitude_s=alt_s)
        if best_column is not None and min_step_cost > best_column.delay_s + _RECOMPUTE_EPS:
            break
        origin_claims = _call_endpoint_claims(
            fg, cfg, origin=True, step=departure_step, timing_steps=0, level=lv
        )
        if not origin_claims.isdisjoint(forbidden):
            continue
        for lane_idx, cell, lane_steps in origin_options:
            index = cell_index.get(cell)
            if index is None:
                return Declined.MISSING_CELL
            start_step = departure_step + fg.takeoff_steps[lv] + lane_steps
            remaining = remaining_distance(cell)
            if start_step >= fg.max_step or start_step + remaining > fg.max_step:
                continue
            if remaining > fg.max_air_hops:
                continue
            if _visit_hits_forbidden(cell, lv, start_step, offsets, forbidden):
                continue
            bound = delay_bound(departure_step, lane_idx, 0, remaining)
            if best_column is not None and bound > best_column.delay_s + _RECOMPUTE_EPS:
                continue
            roots.append(
                (
                    index,
                    start_step,
                    departure_step,
                    -1 if lane_idx is None else lane_idx,
                    bound,
                    remaining,
                )
            )
    if not roots:
        return best_column

    pack = dp_prepare.prepare_forbidden(forbidden, fg, rows, topology)
    if pack.n_unmapped:
        # Same refusal as `_best_column_compiled`'s, and it matters here too: this arm feeds
        # the greedy's incumbent, and an incumbent carrying a forbidden claim is committed
        # to the schedule rather than merely priced.
        return Declined.FORBIDDEN_UNMAPPED
    state: dict[str, Any] = {"best": best_column}

    def certify(departure_step, origin_lane, dest_lane, step, hops, path):
        """``find_feasible_column``'s per-sink block, arm for arm."""

        _check_deadline(deadline)
        label = _Label(0.0, departure_step, origin_lane, path, _EMPTY_ROWS)
        destination_claims = _call_endpoint_claims(
            fg, cfg, origin=False, step=step, timing_steps=hops, level=lv
        )
        if not destination_claims.isdisjoint(forbidden):
            return None, False
        claims = _path_claims(fg, cfg, label, dest_lane, level=lv)
        if not claims.isdisjoint(forbidden):
            return None, False
        delay_s = _path_delay_s(fg, cfg, label, model, level=lv)
        canonical = _canonical_candidate(
            _Candidate(-delay_s, delay_s, label, dest_lane),
            fg,
            view,
            0.0,
            cfg,
            0.0,
            forbidden,
            model,
            level=lv,
        )
        if canonical is None:
            return None, False
        candidate = canonical[1]
        current = state["best"]
        if current is not None and not (column_key(candidate) < column_key(current)):
            return None, False
        state["best"] = candidate
        stop = (
            improve_below_delay_s is not None
            and candidate.delay_s < improve_below_delay_s - _SCORE_EPS
        )
        return candidate.delay_s, stop

    status, stopped_early = kernel.feasible_dag(
        topology,
        rows,
        pack,
        roots,
        lane_fold_s=lane_fold_s,
        lane_fold_exact=lane_fold_exact,
        destination_fold_lb=destination_fold_lb,
        reference_time_s=reference_time_s,
        dt_s=cfg.dt_s,
        ground_weight=model.ground_weight,
        air_weight=model.air_weight,
        base_step=fg.base_step,
        offsets=offsets,
        altitude_cost=alt_cost,
        incumbent_delay=None if best_column is None else best_column.delay_s,
        certify=certify,
    )
    del stopped_early  # the early exit already put its column in `state`
    if status != kernel.STATUS_OK:
        return _status_reason(kernel, status)
    return state["best"]


def find_feasible_column(
    fg: FlightGraph,
    cfg: SimConfig,
    *,
    forbidden_rows: AbstractSet[RowKey] = _EMPTY_ROWS,
    improve_below_delay_s: float | None = None,
    deadline: float | None = None,
    model: CostModel = DELAY_MODEL,
    _use_seed: bool = True,
    _departure_steps: Iterable[int] | None = None,
    _level: int | None = None,
) -> Column | None:
    """Best-first incumbent search over the lazy space-time topology.

    Deliberately an incumbent heuristic, not the reduced-cost oracle: it runs only after the
    first LP and therefore cannot contribute to a global pricing bound.  Static adjacency and
    the certified seed are reused, while row exclusions and labels remain call-local.  A
    raw-hex delay lower bound orders the frontier; the exact canonical gate judges every sink.
    The ``improve_below_delay_s`` early exit is useful for incumbent construction but is
    intentionally unavailable to formal pricing.

    Parameters
    ------------
    - fg (FlightGraph): the flight's space-time graph; must have been built with ``cfg``.
    - cfg (SimConfig): the config used to build ``fg``; a mismatch raises ``ValueError``.
    - forbidden_rows (AbstractSet[RowKey]): rows a feasible column may not claim (the repair
      seam's saturated set).
    - improve_below_delay_s (float | None): when set, return the first certified column whose
      delay is strictly below this; ``None`` searches for the best feasible column.
    - deadline (float | None): monotonic wall-clock cutoff; reaching it raises
      :class:`PricingTimeout`.
    - model (CostModel): objective the delay lower bound and canonical gate use.

    Return
    --------
    - output (Column | None): the best (or first-improving) feasible column, or ``None`` when
      the flight has none.
    """

    _check_deadline(deadline)
    if cfg != fg._cfg:
        raise ValueError("feasible search requires the SimConfig used to build the flight graph")
    if improve_below_delay_s is not None:
        improve_below_delay_s = float(improve_below_delay_s)
        if not math.isfinite(improve_below_delay_s):
            raise ValueError("improvement delay threshold must be finite")
    forbidden = forbidden_rows
    if fg.return_graph is not None:
        return _find_feasible_round_trip_column(
            fg,
            cfg,
            forbidden=forbidden,
            improve_below_delay_s=improve_below_delay_s,
            deadline=deadline,
            model=model,
            _use_seed=_use_seed,
        )
    if _level is None and len(fg.levels) > 1:
        best_multi: Column | None = None
        if _use_seed and _departure_steps is None:
            for seed in _seed_columns_per_level(
                fg, cfg, forbidden_rows=forbidden, deadline=deadline, model=model
            ):
                seed = certify_column(seed, fg, cfg, model)
                if best_multi is None or (
                    seed.delay_s < best_multi.delay_s - _SCORE_EPS
                    or (
                        abs(seed.delay_s - best_multi.delay_s) <= _SCORE_EPS
                        and _column_sort_key(seed) < _column_sort_key(best_multi)
                    )
                ):
                    best_multi = seed
                if (
                    improve_below_delay_s is not None
                    and best_multi.delay_s < improve_below_delay_s - _SCORE_EPS
                ):
                    return best_multi
        for lv in range(len(fg.levels)):
            alt_s = level_altitude_s(cfg, lv)
            if best_multi is not None and (
                evaluate_cost(model, ground_s=0.0, altitude_s=alt_s)
                > best_multi.delay_s + _RECOMPUTE_EPS
            ):
                continue
            cand = find_feasible_column(
                fg,
                cfg,
                forbidden_rows=forbidden,
                improve_below_delay_s=improve_below_delay_s,
                deadline=deadline,
                model=model,
                _use_seed=False,
                _departure_steps=_departure_steps,
                _level=lv,
            )
            if cand is not None and (
                best_multi is None
                or cand.delay_s < best_multi.delay_s - _SCORE_EPS
                or (
                    abs(cand.delay_s - best_multi.delay_s) <= _SCORE_EPS
                    and _column_sort_key(cand) < _column_sort_key(best_multi)
                )
            ):
                best_multi = cand
                if (
                    improve_below_delay_s is not None
                    and best_multi.delay_s < improve_below_delay_s - _SCORE_EPS
                ):
                    return best_multi
        return best_multi
    lv = 0 if _level is None else int(_level)
    if not 0 <= lv < len(fg.levels):
        raise ValueError(f"level {lv} is outside [0, {len(fg.levels)})")
    fg_level = fg.for_level(lv)
    alt_s = level_altitude_s(cfg, lv)
    destination_options = _destination_options(fg_level)
    if not destination_options:
        return None
    destination_cells = frozenset(destination_options)
    # Memoized like ``_best_column``'s: the value depends only on the cell and the fixed
    # destination set, and the corridor holds a few thousand cells against millions of arc
    # relaxations, so this is nearly all hits.
    distance_cache: dict[Cell, int] = {}

    def remaining_distance(cell: Cell) -> int:
        cached = distance_cache.get(cell)
        if cached is None:
            cached = _distance_lower_bound(cell, destination_cells)
            distance_cache[cell] = cached
        return cached

    origin_options = _origin_options(fg)
    offsets = derive_cell_window(cfg)
    revisit_depth = offsets[1] - offsets[0]
    state_history_depth = max(2, revisit_depth)
    track_first_hop = bool(fg.static_walls and fg.origin_terminal is not None)
    view = DualView({}, cfg)

    reference_m = enroute_reference_m(
        fg.request.origin,
        fg.request.dest,
        fg.origin_terminal,
        fg.dest_terminal,
        cfg,
    )
    reference_time_s = reference_m / cfg.nominal_speed_mps
    origin_fold_lb: dict[int | None, tuple[float, bool]] = {}
    for lane_idx, cell, _lane_steps in origin_options:
        if fg.origin_terminal is None:
            origin_fold_lb[lane_idx] = (
                _fold_leg_s(fg.request.origin, None, None, cfg),
                True,
            )
        else:
            origin_fold_lb[lane_idx] = _terminal_fold_leg_s(
                fg.request.origin,
                fg.origin_terminal,
                cell,
                cfg,
            )

    destination_fold_exact = True
    if fg.dest_terminal is None:
        destination_fold_lb = _fold_leg_s(fg.request.dest, None, None, cfg)
    else:
        destination_folds: list[float] = []
        for destination in destination_options:
            fold_s, retained = _terminal_fold_leg_s(
                fg.request.dest,
                fg.dest_terminal,
                destination,
                cfg,
            )
            destination_folds.append(fold_s)
            destination_fold_exact &= retained
        destination_fold_lb = min(destination_folds)

    def delay_bound(
        departure_step: int,
        lane_idx: int | None,
        hops: int,
        remaining_hops: int,
    ) -> float:
        origin_fold_s, origin_exact = origin_fold_lb[lane_idx]
        return _arc_delay_lower_bound_s(
            ground_delay_s=(departure_step - fg.base_step) * cfg.dt_s,
            origin_fold_s=origin_fold_s,
            hops=hops,
            remaining_hops=remaining_hops,
            destination_fold_s=destination_fold_lb,
            reference_time_s=reference_time_s,
            dt_s=cfg.dt_s,
            model=model,
            folding_exact=(
                reference_m > 1e-9 and origin_exact and destination_fold_exact
            ),
            altitude_s=alt_s,
        )

    best_column: Column | None = None
    seed: Column | None = None
    if _use_seed and _departure_steps is None:
        try:
            seed = seed_column(fg, cfg, deadline=deadline, model=model)
        except ValueError:
            seed = None
    if seed is not None:
        seed = certify_column(seed, fg, cfg, model)
        if seed.claims.isdisjoint(forbidden):
            best_column = seed
            if (
                improve_below_delay_s is not None
                and seed.delay_s < improve_below_delay_s - _SCORE_EPS
            ):
                return seed
        shifted = _shifted_seed_incumbent(
            seed,
            fg,
            view,
            0.0,
            cfg,
            0.0,
            forbidden,
            None if best_column is None else (-best_column.delay_s, best_column),
            deadline=deadline,
            model=model,
        )
        if shifted is not None and (
            best_column is None or shifted[1].delay_s < best_column.delay_s - _SCORE_EPS
        ):
            best_column = shifted[1]
            if (
                improve_below_delay_s is not None
                and best_column.delay_s < improve_below_delay_s - _SCORE_EPS
            ):
                return best_column

    def column_key(column: Column) -> tuple[Any, ...]:
        return (
            column.delay_s,
            len(column.cell_path) - 1,
            column.departure_step,
            -1 if column.origin_lane_idx is None else column.origin_lane_idx,
            -1 if column.dest_lane_idx is None else column.dest_lane_idx,
            column.cell_path,
            column.level,
        )

    # The compiled best-first search, when the graph has a packing and numba is present.
    # A `Declined` -- not `None` -- because `None` is a legitimate answer here: a flight with
    # no feasible column at all. Conflating the two would silently turn "the kernel declined"
    # into "this flight cannot fly".
    compiled = _feasible_compiled(
        fg,
        cfg,
        forbidden=forbidden,
        best_column=best_column,
        improve_below_delay_s=improve_below_delay_s,
        origin_options=origin_options,
        offsets=offsets,
        origin_fold_lb=origin_fold_lb,
        destination_fold_lb=destination_fold_lb,
        destination_fold_exact=destination_fold_exact,
        reference_time_s=reference_time_s,
        reference_m=reference_m,
        remaining_distance=remaining_distance,
        delay_bound=delay_bound,
        column_key=column_key,
        view=view,
        deadline=deadline,
        model=model,
        departure_steps=_departure_steps,
        level=lv,
    )
    if not isinstance(compiled, Declined):
        return compiled

    counter = itertools.count()
    frontier: list[
        tuple[
            float,
            int,
            int,
            int,
            tuple[Cell, ...],
            int,
            int,
            tuple[Cell, ...],
            tuple[Cell, Cell] | None,
            _Label,
        ]
    ] = []
    best_state_path: dict[tuple[Any, ...], tuple[Cell, ...]] = {}
    dep_iter = (
        range(fg.base_step, fg.latest_departure_step + 1)
        if _departure_steps is None
        else _departure_steps
    )
    for departure_step in dep_iter:
        _check_deadline(deadline)
        ground_delay_s = (departure_step - fg.base_step) * cfg.dt_s
        min_step_cost = evaluate_cost(model, ground_s=ground_delay_s, altitude_s=alt_s)
        if best_column is not None and min_step_cost > best_column.delay_s + _RECOMPUTE_EPS:
            break
        origin_claims = _call_endpoint_claims(
            fg,
            cfg,
            origin=True,
            step=departure_step,
            timing_steps=0,
            level=lv,
        )
        if not origin_claims.isdisjoint(forbidden):
            continue
        for lane_idx, cell, lane_steps in origin_options:
            start_step = departure_step + fg.takeoff_steps[lv] + lane_steps
            remaining = remaining_distance(cell)
            if start_step >= fg.max_step or start_step + remaining > fg.max_step:
                continue
            # Same air-time ceiling the reduced-cost search applies.  Without it this
            # incumbent heuristic could hand the master a column pricing is forbidden to
            # reproduce, so the two would disagree about what the flight's domain is.
            if remaining > fg.max_air_hops:
                continue
            # `origin_claims` was proven disjoint from `forbidden` immediately above and is
            # invariant across this loop, so the old `(origin_claims | visit_claims)` union
            # re-tested it once per lane and allocated two sets to do it.  The union is
            # equivalent to testing the visit window alone.
            if _visit_hits_forbidden(cell, lv, start_step, offsets, forbidden):
                continue
            path = (cell,)
            recent = path
            label = _Label(0.0, departure_step, lane_idx, path, frozenset())
            bound = delay_bound(departure_step, lane_idx, 0, remaining)
            if best_column is not None and bound > best_column.delay_s + _RECOMPUTE_EPS:
                continue
            state_key = (start_step, cell, recent, departure_step, lane_idx, None)
            best_state_path[state_key] = path
            heapq.heappush(
                frontier,
                (
                    bound,
                    remaining,
                    departure_step,
                    -1 if lane_idx is None else lane_idx,
                    path,
                    next(counter),
                    start_step,
                    recent,
                    None,
                    label,
                ),
            )

    while frontier:
        _check_deadline(deadline)
        (
            bound,
            _estimated_hops,
            departure_step,
            _lane_tie,
            path,
            _serial,
            step,
            recent,
            first_hop,
            label,
        ) = heapq.heappop(frontier)
        if best_column is not None and bound > best_column.delay_s + _RECOMPUTE_EPS:
            break
        state_key = (
            step,
            path[-1],
            recent,
            departure_step,
            label.origin_lane_idx,
            first_hop,
        )
        if best_state_path.get(state_key) != path:
            continue
        cell = path[-1]
        hops = len(path) - 1
        if hops >= 1 and cell in destination_options:
            for dest_lane_idx in destination_options[cell]:
                destination_claims = _call_endpoint_claims(
                    fg,
                    cfg,
                    origin=False,
                    step=step,
                    timing_steps=hops,
                    level=lv,
                )
                if not destination_claims.isdisjoint(forbidden):
                    continue
                claims = _path_claims(fg, cfg, label, dest_lane_idx, level=lv)
                if not claims.isdisjoint(forbidden):
                    continue
                delay_s = _path_delay_s(fg, cfg, label, model, level=lv)
                canonical = _canonical_candidate(
                    _Candidate(-delay_s, delay_s, label, dest_lane_idx),
                    fg,
                    view,
                    0.0,
                    cfg,
                    0.0,
                    forbidden,
                    model,
                    level=lv,
                )
                if canonical is None:
                    continue
                candidate = canonical[1]
                if best_column is None or column_key(candidate) < column_key(best_column):
                    best_column = candidate
                    if (
                        improve_below_delay_s is not None
                        and candidate.delay_s < improve_below_delay_s - _SCORE_EPS
                    ):
                        return candidate

        # A label at the ceiling cannot be extended, so stop before enumerating arcs at all.
        # The per-arc test below already implies this one -- `remaining` is a hex distance and
        # so non-negative, making `hops + 1 + remaining > max_air_hops` true for every
        # neighbour once `hops == max_air_hops` -- but only after six `remaining_distance`
        # calls that cannot change the outcome.  `_best_column` guards its extension loop the
        # same way; these two searches share a domain and should agree on how they bound it.
        if hops >= fg.max_air_hops:
            continue
        if step + 1 > fg.max_step:
            continue
        for neighbour in fg_level.outgoing_neighbors(cell):
            if neighbour in recent[:revisit_depth]:
                continue
            if fg.turn_below_90 and hops and not turn_allowed_at(recent[1], cell, neighbour):
                continue
            next_step = step + 1
            remaining = remaining_distance(neighbour)
            if next_step + remaining > fg.max_step:
                continue
            if hops + 1 + remaining > fg.max_air_hops:
                continue
            # Once per relaxed arc, and the set was built only to be tested.
            if _visit_hits_forbidden(neighbour, lv, next_step, offsets, forbidden):
                continue
            next_path = (*path, neighbour)
            next_recent = (neighbour, *recent[: state_history_depth - 1])
            next_first_hop = (
                ((cell, neighbour) if first_hop is None else first_hop)
                if track_first_hop
                else None
            )
            next_bound = delay_bound(
                departure_step,
                label.origin_lane_idx,
                hops + 1,
                remaining,
            )
            if best_column is not None and next_bound > best_column.delay_s + _RECOMPUTE_EPS:
                continue
            next_key = (
                next_step,
                neighbour,
                next_recent,
                departure_step,
                label.origin_lane_idx,
                next_first_hop,
            )
            previous_path = best_state_path.get(next_key)
            if previous_path is not None and previous_path <= next_path:
                continue
            best_state_path[next_key] = next_path
            next_label = _Label(
                0.0,
                departure_step,
                label.origin_lane_idx,
                next_path,
                frozenset(),
            )
            heapq.heappush(
                frontier,
                (
                    next_bound,
                    hops + 1 + remaining,
                    departure_step,
                    -1 if label.origin_lane_idx is None else label.origin_lane_idx,
                    next_path,
                    next(counter),
                    next_step,
                    next_recent,
                    next_first_hop,
                    next_label,
                ),
            )

    return best_column


def _outbound_flight_graph(fg: FlightGraph) -> FlightGraph:
    """Return a cached outbound-only view sharing geometry/preparation caches with ``fg``."""
    cache = fg._search_cache
    with cache.lock:
        cached = cache.outbound_graph
        if cached is not None:
            return cached
        out_fg = replace(fg, request=_outbound_request(fg), return_graph=None)
        out_cache = out_fg._search_cache
        out_cache.lock = cache.lock
        out_cache.pricing_context = cache.pricing_context
        out_cache.prepared = cache.prepared
        out_cache.cpu_completion = cache.cpu_completion
        cache.outbound_graph = out_fg
        return out_fg


def _find_feasible_round_trip_column(
    fg: FlightGraph,
    cfg: SimConfig,
    *,
    forbidden: AbstractSet[RowKey],
    improve_below_delay_s: float | None,
    deadline: float | None,
    model: CostModel,
    _use_seed: bool,
) -> Column | None:
    """Find a minimum-delay (or threshold-improving) feasible round-trip column.

    Searches sequentially by best-first outbound leg followed by per-``d_2`` best-first
    return leg to obtain a tight feasible incumbent in milliseconds, then refines via
    :func:`_price_round_trip` only when a lower delay remains algebraically possible.

    Parameters
    ------------
    - fg (FlightGraph): parent round-trip flight graph.
    - cfg (SimConfig): simulation configuration matching ``fg``.
    - forbidden (AbstractSet[RowKey]): capacity rows the returned column must avoid.
    - improve_below_delay_s (float | None): optional early-return delay threshold.
    - deadline (float | None): monotonic wall-clock cutoff, or ``None``.
    - model (CostModel): cost objective scoring ground and air detour delay.
    - _use_seed (bool): whether to consult cached nominal/shifted seeds before searching.

    Return
    --------
    - output (Column | None): certified wall-free round-trip column, or ``None``.
    """
    ret_fg = fg.return_graph
    assert ret_fg is not None
    best_col: Column | None = None
    view = DualView({}, cfg)
    if _use_seed:
        if len(fg.levels) == 1:
            try:
                seed_cols = [seed_column(fg, cfg, deadline=deadline, model=model)]
            except ValueError:
                seed_cols = []
        else:
            seed_cols = _seed_columns_per_level(
                fg, cfg, forbidden_rows=_EMPTY_ROWS, deadline=deadline, model=model
            )
        for seed_col in seed_cols:
            seed_col = certify_column(seed_col, fg, cfg, model)
            if seed_col.claims.isdisjoint(forbidden):
                if best_col is None or (
                    seed_col.delay_s < best_col.delay_s - _SCORE_EPS
                    or (
                        abs(seed_col.delay_s - best_col.delay_s) <= _SCORE_EPS
                        and _column_sort_key(seed_col) < _column_sort_key(best_col)
                    )
                ):
                    best_col = seed_col
                if len(fg.levels) == 1:
                    with fg._search_cache.lock:
                        seed_certified = fg._search_cache.seed_delay_certified
                    if seed_certified:
                        return best_col
                if (
                    improve_below_delay_s is not None
                    and best_col.delay_s < improve_below_delay_s - _SCORE_EPS
                ):
                    return best_col
            shifted = _shifted_seed_incumbent(
                seed_col,
                fg,
                view,
                0.0,
                cfg,
                0.0,
                forbidden,
                None if best_col is None else (-best_col.delay_s, best_col),
                deadline=deadline,
                model=model,
            )
            if shifted is not None and (
                best_col is None or shifted[1].delay_s < best_col.delay_s - _SCORE_EPS
            ):
                best_col = shifted[1]
                if (
                    improve_below_delay_s is not None
                    and best_col.delay_s < improve_below_delay_s - _SCORE_EPS
                ):
                    return best_col
        if forbidden and best_col is None:
            wall_seeds = _shortest_seed_columns(
                fg, cfg, forbidden_rows=forbidden, deadline=deadline, model=model
            )
            if wall_seeds:
                cand_seed = certify_column(wall_seeds[0], fg, cfg, model)
                if cand_seed.claims.isdisjoint(forbidden):
                    best_col = cand_seed
                    if (
                        improve_below_delay_s is not None
                        and best_col.delay_s < improve_below_delay_s - _SCORE_EPS
                    ):
                        return best_col

    out_fg = _outbound_flight_graph(fg)
    for lv in range(len(fg.levels)):
        alt_rt_s = level_altitude_s(cfg, lv, legs=2)
        if best_col is not None and (
            evaluate_cost(model, ground_s=0.0, altitude_s=alt_rt_s)
            > best_col.delay_s + _RECOMPUTE_EPS
        ):
            continue
        out_col = find_feasible_column(
            out_fg,
            cfg,
            forbidden_rows=forbidden,
            deadline=deadline,
            model=model,
            _use_seed=_use_seed if len(fg.levels) == 1 else False,
            _level=lv,
        )
        if out_col is not None:
            arr_1 = fg.outbound_arrival_step(
                out_col.departure_step, out_col.origin_lane_idx, len(out_col.cell_path) - 1, lv
            )
            rb = fg.return_base_step(arr_1, lv)
            last_d2 = min(rb + fg.max_ground_steps, ret_fg.latest_departure_step)
            g1_steps = out_col.departure_step - fg.base_step
            for d2 in range(rb, last_d2 + 1):
                _check_deadline(deadline)
                if best_col is not None:
                    min_ground_cost = model.ground_weight * (g1_steps + (d2 - rb)) * cfg.dt_s
                    if (
                        min_ground_cost
                        + out_col.delay_s
                        - model.ground_weight * g1_steps * cfg.dt_s
                        + evaluate_cost(model, ground_s=0.0, altitude_s=level_altitude_s(cfg, lv))
                        > best_col.delay_s + _RECOMPUTE_EPS
                    ):
                        break
                dwell = _dwell_claims(fg, cfg, arr_1, d2, lv)
                if not dwell.isdisjoint(forbidden):
                    break
                ret_col = find_feasible_column(
                    ret_fg,
                    cfg,
                    forbidden_rows=forbidden,
                    deadline=deadline,
                    model=model,
                    _use_seed=False,
                    _departure_steps=(d2,),
                    _level=lv,
                )
                if ret_col is None:
                    continue
                composed = _compose_round_trip_column(fg, cfg, out_col, ret_col, model, dwell=dwell)
                if composed is None or not composed.claims.isdisjoint(forbidden):
                    continue
                if best_col is None or (
                    composed.delay_s < best_col.delay_s - _SCORE_EPS
                    or (
                        abs(composed.delay_s - best_col.delay_s) <= _SCORE_EPS
                        and _column_sort_key(composed) < _column_sort_key(best_col)
                    )
                ):
                    best_col = composed
                    if (
                        improve_below_delay_s is not None
                        and best_col.delay_s < improve_below_delay_s - _SCORE_EPS
                    ):
                        return best_col

    _score, best_found = _price_round_trip(
        fg,
        view,
        0.0,
        cfg,
        None,
        forbidden=forbidden,
        require_improving=False,
        deadline=deadline,
        model=model,
        _use_seed=False,
        _benefit_override=0.0,
        _seed_incumbent=None if best_col is None else (-best_col.delay_s, best_col),
        _boot_roots_override=1,
    )
    return best_col if best_found is None else best_found


def _max_outbound_step(
    fg: FlightGraph, cfg: SimConfig, arrival_step: int, offsets: tuple[int, int],
    *, level: int = 0,
) -> int:
    """Return an upper bound on any clock step claimed by an outbound route arriving at ``arrival_step``."""
    arr_t = arrival_step * cfg.dt_s
    dest_end_t = (
        arr_t + cfg.hover_time_s + column_dwell_s(fg.request.dest, fg.dest_terminal, cfg, fg.levels[level])
    )
    if fg.dest_terminal is None:
        dest_steps = endpoint_claim_steps(arr_t, dest_end_t, cfg, timing_steps=fg.max_air_hops)
    else:
        dest_steps = terminal_claim_steps(arr_t, dest_end_t, cfg)
    return max(arrival_step + offsets[1], dest_steps.stop - 1)


def _outbound_pads_disjoint(fg: FlightGraph, cfg: SimConfig) -> bool:
    """Return whether outbound non-destination claims cannot touch customer-pad ``level = -1`` rows."""
    if fg.dest_terminal is not None:
        return False
    if fg.origin_terminal is not None:
        return True
    orig_cells = frozenset(
        endpoint_claim_cells(fg.request.origin, cfg.effective_hover_radius_m, cfg)
    )
    dest_cells = frozenset(
        endpoint_claim_cells(fg.request.dest, cfg.effective_hover_radius_m, cfg)
    )
    return orig_cells.isdisjoint(dest_cells)


def _max_outbound_non_pad_step(
    fg: FlightGraph,
    cfg: SimConfig,
    arrival_step: int,
    offsets: tuple[int, int],
    *,
    pads_disjoint: bool,
    level: int = 0,
) -> int:
    """Return an upper bound on any non-destination-pad clock step claimed by an outbound route."""
    if not pads_disjoint:
        return _max_outbound_step(fg, cfg, arrival_step, offsets, level=level)
    min_lane_steps = min((lane.steps for lane in fg.origin_lanes), default=0)
    max_dep = max(
        fg.base_step,
        arrival_step - fg.takeoff_steps[level] - min_lane_steps - max(1, fg.shortest_hops),
    )
    orig_t0 = max_dep * cfg.dt_s
    orig_t1 = (
        orig_t0
        + cfg.hover_time_s
        + column_dwell_s(fg.request.origin, fg.origin_terminal, cfg, fg.levels[level])
    )
    orig_steps = (
        terminal_claim_steps(orig_t0, orig_t1, cfg)
        if fg.origin_terminal is not None
        else endpoint_claim_steps(orig_t0, orig_t1, cfg, timing_steps=0)
    )
    return max(arrival_step + offsets[1], orig_steps.stop - 1)


def _boot_rc_gate_threshold(cfg: SimConfig, model: CostModel) -> float:
    """Return a 1-step objective-currency slack threshold gating optional bootstraps."""
    pos_weights = [w for w in (model.ground_weight, model.air_weight) if w > 0.0]
    unit = min(pos_weights) if pos_weights else 1.0
    return max(1e-6, unit * float(cfg.dt_s))


def _record_rt_early_exit(
    fg: FlightGraph,
    entry_rc: float,
    final_rc: float,
    *,
    heuristic_only: bool = False,
    count_flight: bool = True,
) -> None:
    """Update kernel counters and last-search diagnostics on an early round-trip exit."""
    _LAST_SEARCH.pop("unproved_overlap", None)
    if count_flight:
        _KERNEL_STATS["cheap_priced" if heuristic_only else "priced"] += 1
    if heuristic_only:
        _LAST_SEARCH["heuristic_only"] = True
    _LAST_SEARCH.update(
        flight_id=int(fg.request.flight_id),
        entry_rc=float(entry_rc),
        final_rc=float(final_rc),
        compiled_s=0.0,
        fallback_s=0.0,
        declined=False,
        declined_reason=None,
    )


def _ranked_root_indices(
    prep: dp_prepare.PricingPreparation,
    envelopes: dp_prepare.CompletionEnvelopes,
    variants: dp_prepare.PreparedVariants,
    ranking: str,
    roots: int,
) -> np.ndarray:
    """Keep departure and lane insertion order when root estimates tie."""
    key = variants.score
    if ranking == "bound":
        topology, _ = prep.topology_rows
        key = _root_bounds(topology, variants, envelopes, prep.benefit, prep.pi_f, prep.view)
    return np.argsort(-key, kind="stable")[:roots]


def _bootstrap_return(
    prep: dp_prepare.PricingPreparation,
    departure: int,
    incumbent: tuple[float, Column] | None,
    *,
    roots: int,
    ranking: str,
    max_labels: int | None,
    deadline: float | None,
    _diag: dict[str, Any] | None = None,
) -> tuple[tuple[float, Column] | None, frozenset[tuple[int, int]]]:
    """Rank one departure's return roots and optionally improve its cutoff with A*.

    Parameters
    ------------
    - prep (PricingPreparation): return-leg geometry, objective and prices.
    - departure (int): customer takeoff step.
    - incumbent (tuple | None): current cutoff and column.
    - roots (int): maximum number of roots to retain.
    - ranking (str): rank by completion bound or initial score.
    - max_labels (int | None): A* limit, or None for ranking alone.
    - deadline (float | None): monotonic cutoff.
    - _diag (dict[str, Any] | None): optional multi-search diagnostic accumulator.

    Return
    --------
    - output (tuple): candidate cutoff and ranked roots for a restricted DP search.
    """
    topology, rows = prep.topology_rows
    if not topology.ok or not rows.ok:
        return incumbent, frozenset()
    envelopes = prep.envelopes(incumbent, deadline)
    variants = dp_prepare.prepare_variants(
        prep.fg, prep.cfg, prep.view, topology, rows,
        benefit=prep.benefit, pi_f=prep.pi_f, model=prep.model,
        cost_cutoff=None if incumbent is None else incumbent[0],
        forbidden_rows=prep.forbidden_rows, envelopes=envelopes,
        preparation=prep, departure_steps=(departure,), level=prep.level,
    )
    if not variants.departure_step.size:
        return incumbent, frozenset()
    order = _ranked_root_indices(prep, envelopes, variants, ranking, roots)
    if max_labels is not None:
        if _diag is not None:
            _LAST_SEARCH.update(
                n_labels=0,
                bootstrap_goal_native=None,
                bootstrap_goal_decline_reason=None,
                bootstrap_goal_sinks_skipped=0,
                bootstrap_goal_sinks_asked=0,
                bootstrap_goal_fallback_s=0.0,
            )
        _goal_started = time.perf_counter()
        try:
            incumbent = _goal_directed_bootstrap(
                prep.fg, prep.view, prep.pi_f, prep.cfg, prep.benefit, prep.forbidden_rows,
                prep.model, variants, order, topology, envelopes,
                incumbent=incumbent, max_labels=max_labels, deadline=deadline, preparation=prep,
            )
        finally:
            _goal_elapsed = time.perf_counter() - _goal_started
            if _diag is not None:
                if _LAST_SEARCH.get("bootstrap_goal_native") is not None:
                    _absorb_goal_search_fields(_diag, _goal_elapsed)
                else:
                    _diag["bootstrap_goal_s"] += _goal_elapsed
    return incumbent, frozenset((departure, int(variants.lane_idx[i])) for i in order)


def _round_trip_bootstrap(
    fg: FlightGraph,
    ret_fg: FlightGraph,
    view: DualView,
    pi_value: float,
    cfg: SimConfig,
    benefit: float,
    forbidden: AbstractSet[RowKey],
    model: CostModel,
    *,
    incumbent: tuple[float, Column] | None,
    ret_min_air_lb: float,
    eff_roots: int,
    boot_ranking: str,
    boot_method: str,
    boot_max_labels: int,
    deadline: float | None,
    level: int = 0,
    _diag: dict[str, Any] | None = None,
) -> tuple[float, Column] | None:
    """Construct a fast 2-leg reduced-cost incumbent from ``eff_roots`` ranked starts.

    Parameters
    ------------
    - fg (FlightGraph): outbound round-trip flight graph.
    - ret_fg (FlightGraph): return-leg flight graph.
    - view (DualView): frozen capacity duals.
    - pi_value (float): flight convexity dual.
    - cfg (SimConfig): simulation configuration.
    - benefit (float): per-flight master benefit ``M``.
    - forbidden (AbstractSet[RowKey]): hard-excluded capacity rows.
    - model (CostModel): objective cost model.
    - incumbent (tuple[float, Column] | None): current certified ``(rc, column)`` cutoff.
    - ret_min_air_lb (float): admissible return-leg delay lower bound.
    - eff_roots (int): number of ranked roots explored per leg.
    - boot_ranking (str): root ranking mode (``"bound"`` or ``"score"``).
    - boot_method (str): bootstrap search mode (``"astar"`` or ``"dp"``).
    - boot_max_labels (int): A* label limit.
    - deadline (float | None): monotonic cutoff, or ``None``.
    - level (int): discrete flight-level index for both legs.
    - _diag (dict[str, Any] | None): optional accumulator for aggregated kernel, A*, and
      fallback diagnostics.

    Return
    --------
    - output (tuple[float, Column] | None): tightened ``(rc, column)`` incumbent, or ``incumbent``.
    """
    lv = int(level)
    dummy_out_b = Column(
        flight_id=fg.request.flight_id,
        departure_step=fg.latest_departure_step + 1,
        level=lv,
        origin_lane_idx=None,
        dest_lane_idx=None,
        cell_path=(fg.origin_cell,) * max(2, fg.max_air_hops + 2),
        delay_s=0.0,
    )
    out_boot_inc = (
        None
        if incumbent is None or view.max_negative_credit > 0.0
        else (incumbent[0] + ret_min_air_lb - _RECOMPUTE_EPS, dummy_out_b)
    )
    # Reuse a cached outbound-only view so a compiled decline falls back to single-leg
    # `_best_column` instead of re-entering `_price_round_trip` with `dummy_out_b`, while
    # keeping prepared topology, rows, and completion geometry warm across pricing calls.
    out_fg = _outbound_flight_graph(fg)
    boot_out_pair = _bootstrap_incumbent(
        out_fg,
        view,
        pi_value,
        cfg,
        benefit,
        forbidden,
        model,
        incumbent=out_boot_inc,
        roots=eff_roots,
        search_single_root=True,
        ranking=boot_ranking,
        method=boot_method,
        max_labels=boot_max_labels,
        deadline=deadline,
        level=lv,
        _diag=_diag,
    )
    if boot_out_pair is None or boot_out_pair[1] is None or boot_out_pair[1] == dummy_out_b:
        return incumbent
    out_b = boot_out_pair[1]
    arr_b = fg.outbound_arrival_step(
        out_b.departure_step, out_b.origin_lane_idx, len(out_b.cell_path) - 1, lv
    )
    rb_b = fg.return_base_step(arr_b, lv)
    last_d2_b = min(rb_b + fg.max_ground_steps, ret_fg.latest_departure_step)
    chosen_d2_b: int | None = None
    chosen_dwell_b: frozenset[RowKey] = _EMPTY_ROWS
    best_d2_est = math.inf
    for cand_d2 in range(rb_b, last_d2_b + 1):
        _check_deadline(deadline)
        dw_b = _dwell_claims(fg, cfg, arr_b, cand_d2, lv)
        if not dw_b.isdisjoint(forbidden):
            break
        orig_r_b = _call_endpoint_claims(
            ret_fg, cfg, origin=True, step=cand_d2, timing_steps=0, level=lv
        )
        if not orig_r_b.isdisjoint(forbidden):
            continue
        est_b = (
            model.ground_weight * (cand_d2 - rb_b) * cfg.dt_s
            + view.claim_cost(dw_b | orig_r_b)
        )
        if est_b < best_d2_est - _SCORE_EPS:
            best_d2_est = est_b
            chosen_d2_b = cand_d2
            chosen_dwell_b = dw_b
            if est_b <= 0.0:
                break
    if chosen_d2_b is None:
        return incumbent
    prep_rb = dp_prepare.PricingPreparation(
        ret_fg,
        cfg,
        view,
        benefit=benefit,
        pi_f=0.0,
        model=model,
        forbidden_rows=forbidden,
        level=lv,
    )
    ret_pair_b, keep_rb = _bootstrap_return(
        prep_rb, chosen_d2_b, None, roots=eff_roots, ranking=boot_ranking,
        max_labels=boot_max_labels if boot_method == "astar" else None,
        deadline=deadline,
        _diag=_diag,
    )
    if not keep_rb:
        return incumbent
    if _diag is not None:
        _reset_last_search_kernel_fields()
    try:
        comp_rb = _best_column_compiled(
            ret_fg, view, 0.0, cfg, benefit, forbidden,
            incumbent=ret_pair_b, deadline=deadline, model=model, keep_roots=keep_rb,
            record_budget=False, preparation=prep_rb, _departure_steps=(chosen_d2_b,),
            level=lv,
        )
    finally:
        if _diag is not None:
            _absorb_last_search_kernel_fields(_diag, is_bootstrap_dp=True)
    if isinstance(comp_rb, Declined):
        _fb_rb_started: float | None = None
        if _diag is not None:
            _KERNEL_STATS["fell_back"] += 1
            _KERNEL_STATS[f"declined_{comp_rb.value}"] += 1
            _diag["declined"] = True
            _diag["declined_reason"] = comp_rb.value
            if comp_rb == Declined.DEADLINE:
                _check_deadline(deadline)
            _fb_rb_started = time.perf_counter()
        try:
            comp_rb = _best_column(
                ret_fg, view, 0.0, cfg, benefit, forbidden, seed=False,
                incumbent=ret_pair_b, deadline=deadline, model=model, keep_roots=keep_rb,
                level=lv,
            )
        finally:
            if _diag is not None and _fb_rb_started is not None:
                _diag["fallback_s"] += time.perf_counter() - _fb_rb_started
    ret_b = comp_rb[1]
    if ret_b is None and ret_pair_b is not None:
        ret_b = ret_pair_b[1]
    if ret_b is None:
        return incumbent
    rt_b = _compose_round_trip_column(fg, cfg, out_b, ret_b, model, dwell=chosen_dwell_b)
    if rt_b is not None and rt_b.claims.isdisjoint(forbidden):
        rc_b = model.reduced_cost(
            benefit=benefit,
            cost=rt_b.delay_s,
            dual_cost=view.claim_cost(rt_b.claims),
            pi_f=pi_value,
        )
        if incumbent is None or rc_b > incumbent[0] + _SCORE_EPS:
            return (rc_b, rt_b)
    return incumbent


def _round_trip_stage0_arrival_floors(
    fg: FlightGraph,
    ret_fg: FlightGraph,
    view: DualView,
    pi_value: float,
    cfg: SimConfig,
    benefit: float,
    forbidden: AbstractSet[RowKey],
    model: CostModel,
    *,
    dep_list: list[int],
    origin_options: tuple[tuple[int | None, Cell, int], ...],
    min_hops_by_cell: Mapping[Cell, int],
    out_env: dp_prepare.CompletionEnvelopes,
    ret_min_air_lb: float,
    cutoff_pre: float | None,
    keep_roots: frozenset[tuple[int, int]] | None,
    deadline: float | None,
    level: int = 0,
) -> tuple[dict[int, float], dict[int, int], dict[int, float], dict[int, int]]:
    """Compute admissible outbound arrival delay floors and reachable return departures ``d_2``.

    Parameters
    ------------
    - fg (FlightGraph): outbound round-trip flight graph.
    - ret_fg (FlightGraph): return-leg flight graph.
    - view (DualView): frozen capacity duals.
    - pi_value (float): flight convexity dual.
    - cfg (SimConfig): simulation configuration.
    - benefit (float): per-flight master benefit ``M``.
    - forbidden (AbstractSet[RowKey]): hard-excluded capacity rows.
    - model (CostModel): objective cost model.
    - dep_list (list[int]): origin-feasible outbound departure steps.
    - origin_options (tuple): outbound origin ``(lane_idx, cell, steps)`` options.
    - min_hops_by_cell (Mapping[Cell, int]): admissible minimum hops per origin cell.
    - out_env (CompletionEnvelopes): outbound completion-bound helper.
    - ret_min_air_lb (float): admissible return-leg air delay floor.
    - cutoff_pre (float | None): reduced-cost pruning floor, or ``None``.
    - keep_roots (frozenset | None): optional outbound root allowlist.
    - deadline (float | None): monotonic cutoff, or ``None``.

    Return
    --------
    - output (tuple): ``(out_delay_floor, ret_base_by_arr, dep_offset, max_out_cruise_by_d2)``.
    """
    out_delay_floor: dict[int, float] = {}
    dest_cost_ok: dict[tuple[int, int], bool] = {}
    for dep_1 in dep_list:
        _check_deadline(deadline)
        ground_s_1 = (dep_1 - fg.base_step) * cfg.dt_s
        if cutoff_pre is not None and (
            benefit
            - model.ground_weight * ground_s_1
            - ret_min_air_lb
            - pi_value
            + view.max_negative_credit
            < cutoff_pre
        ):
            continue
        for lane_idx, origin_cell, lane_steps in origin_options:
            if keep_roots is not None and (
                dep_1,
                -1 if lane_idx is None else int(lane_idx),
            ) not in keep_roots:
                continue
            start_1 = dep_1 + fg.takeoff_steps[level] + lane_steps
            if start_1 >= fg.max_step:
                continue
            max_hops = min(fg.max_step - start_1, fg.max_air_hops)
            min_hops = min_hops_by_cell[origin_cell]
            for hops_1 in range(min_hops, max_hops + 1):
                arr_1 = start_1 + hops_1
                key_dh = (arr_1, hops_1)
                ok = dest_cost_ok.get(key_dh)
                if ok is None:
                    ok = math.isfinite(out_env._destination_cost(arr_1, hops_1))
                    dest_cost_ok[key_dh] = ok
                if not ok:
                    continue
                d_lb = out_env.delay_lower_bound(dep_1, lane_idx, hops_1, 0)
                if cutoff_pre is not None and (
                    benefit - pi_value - d_lb - ret_min_air_lb + view.max_negative_credit
                    < cutoff_pre
                ):
                    break
                prev = out_delay_floor.get(arr_1)
                if prev is None or d_lb < prev:
                    out_delay_floor[arr_1] = d_lb

    if not out_delay_floor:
        return {}, {}, {}, {}

    max_ground_steps = fg.max_ground_steps
    ret_base_by_arr = {arr_1: fg.return_base_step(arr_1, level) for arr_1 in out_delay_floor}
    bad_pad_steps: set[int] = set()
    if forbidden:
        dest_pad_cells = frozenset(
            endpoint_claim_cells(fg.request.dest, cfg.effective_hover_radius_m, cfg)
        )
        bad_pad_steps = {
            row.step
            for row in forbidden
            if row.kind == "cell" and row.level == -1 and row.cell_coord in dest_pad_cells
        }

    offsets = view.offsets
    pads_disjoint = _outbound_pads_disjoint(fg, cfg)
    dep_offset: dict[int, float] = {}
    max_out_cruise_by_d2: dict[int, int] = {}
    for arr_1, out_delay_lb in out_delay_floor.items():
        rb = ret_base_by_arr[arr_1]
        max_d2 = min(rb + max_ground_steps, ret_fg.latest_departure_step)
        if cutoff_pre is not None and model.ground_weight > 0.0:
            slack_s = (
                benefit
                - pi_value
                + view.max_negative_credit
                - cutoff_pre
                - out_delay_lb
                - ret_min_air_lb
            ) / model.ground_weight
            if slack_s < -1e-9:
                continue
            max_d2 = min(max_d2, rb + max(0, int(math.floor(slack_s / cfg.dt_s + 1e-9))))
        if max_d2 < rb:
            continue
        max_out_non_pad = _max_outbound_non_pad_step(
            fg, cfg, arr_1, offsets, pads_disjoint=pads_disjoint, level=level
        )
        landed_s = fg.outbound_release_s(arr_1, level) if bad_pad_steps else 0.0
        lb_contrib = out_delay_lb - model.ground_weight * (rb - ret_fg.base_step) * cfg.dt_s
        for d2 in range(rb, max_d2 + 1):
            if bad_pad_steps:
                dep2_t = d2 * cfg.dt_s
                if dep2_t > landed_s + 1e-9:
                    steps_d2 = endpoint_claim_steps(landed_s, dep2_t, cfg, timing_steps=0)
                    if not bad_pad_steps.isdisjoint(steps_d2):
                        break
            prev_off = dep_offset.get(d2)
            if prev_off is None or lb_contrib < prev_off:
                dep_offset[d2] = lb_contrib
            prev_cr = max_out_cruise_by_d2.get(d2)
            if prev_cr is None or max_out_non_pad > prev_cr:
                max_out_cruise_by_d2[d2] = max_out_non_pad
    return out_delay_floor, ret_base_by_arr, dep_offset, max_out_cruise_by_d2


def _new_search_diag() -> dict[str, Any]:
    """Allocate a fresh accumulator for multi-search DP, A*, and fallback diagnostics."""
    return {
        "n_labels": 0,
        "attempts": 0,
        "turn_rejected": 0,
        "label_budget": 0,
        "status": None,
        "declined": False,
        "declined_reason": None,
        "compiled_s": 0.0,
        "fallback_s": 0.0,
        "bootstrap_dp_labels": 0,
        "bootstrap_goal_labels": 0,
        "bootstrap_goal_s": 0.0,
        "bootstrap_goal_calls": 0,
        "bootstrap_goal_all_native": True,
        "bootstrap_goal_decline_reason": None,
        "bootstrap_goal_sinks_skipped": 0,
        "bootstrap_goal_sinks_asked": 0,
        "bootstrap_goal_fallback_s": 0.0,
    }


def _absorb_goal_search_fields(diag: dict[str, Any], goal_s: float) -> int:
    """Fold one ``_goal_directed_bootstrap`` invocation into ``diag`` and clear DP fields."""
    g_labels = int(_LAST_SEARCH.get("n_labels", 0) or 0)
    g_native = bool(_LAST_SEARCH.get("bootstrap_goal_native", False))
    g_reason = _LAST_SEARCH.get("bootstrap_goal_decline_reason")
    g_fb_s = float(_LAST_SEARCH.get("bootstrap_goal_fallback_s", 0.0) or 0.0)
    diag["n_labels"] += g_labels
    diag["bootstrap_goal_labels"] += g_labels
    diag["bootstrap_goal_s"] += float(goal_s)
    diag["bootstrap_goal_calls"] += 1
    diag["bootstrap_goal_sinks_skipped"] += int(_LAST_SEARCH.get("bootstrap_goal_sinks_skipped", 0) or 0)
    diag["bootstrap_goal_sinks_asked"] += int(_LAST_SEARCH.get("bootstrap_goal_sinks_asked", 0) or 0)
    if not g_native:
        diag["bootstrap_goal_all_native"] = False
        diag["bootstrap_goal_decline_reason"] = g_reason
        diag["declined"] = True
        if diag["declined_reason"] is None:
            diag["declined_reason"] = g_reason
        _KERNEL_STATS["fell_back"] += 1
        if g_reason:
            _KERNEL_STATS[f"declined_{g_reason}"] += 1
        diag["bootstrap_goal_fallback_s"] += g_fb_s
        diag["fallback_s"] += g_fb_s
    _reset_last_search_kernel_fields()
    return g_labels


def _goal_diag_fields(diag: dict[str, Any]) -> dict[str, Any]:
    """Extract standardized A* bootstrap fields from ``diag`` for ``_LAST_SEARCH``."""
    return {
        "bootstrap_goal_labels": diag["bootstrap_goal_labels"],
        "bootstrap_goal_s": diag["bootstrap_goal_s"],
        "bootstrap_goal_native": bool(
            diag["bootstrap_goal_calls"] > 0 and diag["bootstrap_goal_all_native"]
        ),
        "bootstrap_goal_decline_reason": diag["bootstrap_goal_decline_reason"],
        "bootstrap_goal_sinks_skipped": diag["bootstrap_goal_sinks_skipped"],
        "bootstrap_goal_sinks_asked": diag["bootstrap_goal_sinks_asked"],
        "bootstrap_goal_fallback_s": diag["bootstrap_goal_fallback_s"],
    }


def _reset_last_search_kernel_fields() -> None:
    """Clear per-sub-search kernel counters before invoking a DP or bootstrap pass."""
    _LAST_SEARCH.update(
        n_labels=0,
        attempts=0,
        turn_rejected=0,
        label_budget=0,
        status=None,
    )


def _absorb_last_search_kernel_fields(
    diag: dict[str, Any], *, is_bootstrap_dp: bool = False
) -> None:
    """Fold ``_LAST_SEARCH`` kernel counters from one sub-search into ``diag`` and reset."""
    n_labels = int(_LAST_SEARCH.get("n_labels", 0) or 0)
    diag["n_labels"] += n_labels
    if is_bootstrap_dp:
        diag["bootstrap_dp_labels"] += n_labels
    diag["attempts"] += int(_LAST_SEARCH.get("attempts", 0) or 0)
    diag["turn_rejected"] += int(_LAST_SEARCH.get("turn_rejected", 0) or 0)
    diag["label_budget"] = max(diag["label_budget"], int(_LAST_SEARCH.get("label_budget", 0) or 0))
    status = _LAST_SEARCH.get("status")
    if status is not None:
        diag["status"] = status
    _reset_last_search_kernel_fields()


def _round_trip_stage1_returns(
    ret_fg: FlightGraph,
    view: DualView,
    pi_value: float,
    cfg: SimConfig,
    benefit: float,
    forbidden: AbstractSet[RowKey],
    model: CostModel,
    *,
    dep_offset: Mapping[int, float],
    max_out_cruise_by_d2: Mapping[int, int],
    ret_origin_opts: tuple[tuple[int | None, Cell, int], ...],
    ret_env: dp_prepare.CompletionEnvelopes,
    ret_min_air_lb: float,
    ret_seed_0: Column | None,
    ret_seed_delay_certified: bool,
    ret_seed_air_detour_s: float,
    ret_seed_terms: Any,
    ret_seed_max_dep: int,
    base_cutoff_rc: float | None,
    boot_roots: int,
    boot_ranking: str,
    boot_method: str,
    boot_max_labels: int,
    boot_rc_threshold: float,
    deadline: float | None,
    level: int = 0,
    _diag: dict[str, Any] | None = None,
) -> tuple[dict[int, Column], bool]:
    """Price the best certified return-leg column for every surviving departure step ``d_2``.

    Parameters
    ------------
    - ret_fg (FlightGraph): return-leg flight graph.
    - view (DualView): frozen capacity duals.
    - pi_value (float): flight convexity dual.
    - cfg (SimConfig): simulation configuration.
    - benefit (float): per-flight master benefit ``M``.
    - forbidden (AbstractSet[RowKey]): hard-excluded capacity rows.
    - model (CostModel): objective cost model.
    - dep_offset (Mapping[int, float]): outbound delay floor contribution per ``d_2``.
    - max_out_cruise_by_d2 (Mapping[int, int]): maximum outbound cruise row step reaching ``d_2``.
    - ret_origin_opts (tuple): return origin ``(lane_idx, cell, steps)`` options.
    - ret_env (CompletionEnvelopes): return-leg completion-bound helper.
    - ret_min_air_lb (float): admissible return-leg air delay floor.
    - ret_seed_0 (Column | None): nominal return seed column at ``ret_fg.base_step``.
    - ret_seed_delay_certified (bool): whether ``ret_seed_0`` is globally minimum-delay.
    - ret_seed_air_detour_s (float): ``ret_seed_0`` air detour in seconds.
    - ret_seed_terms (Any): precomputed shift terms for ``ret_seed_0``.
    - ret_seed_max_dep (int): latest valid departure step for ``ret_seed_0``'s spatial path.
    - base_cutoff_rc (float | None): pruning floor from current round-trip incumbent.
    - boot_roots (int): bootstrap root count.
    - boot_ranking (str): bootstrap root ranking mode.
    - boot_method (str): bootstrap search mode.
    - boot_max_labels (int): A* bootstrap label limit.
    - boot_rc_threshold (float): objective-currency gap threshold gating per-``d_2`` bootstrap.
    - deadline (float | None): monotonic cutoff, or ``None``.

    Return
    --------
    - output (tuple[dict[int, Column], bool]): ``(best_ret_by_dep, unproved_overlap)``.
    """
    lv = int(level)
    alt_s = level_altitude_s(cfg, lv)
    offsets = view.offsets
    margin = (
        0.0
        if base_cutoff_rc is None
        else max(1e-6, abs(base_cutoff_rc) * 1e-11 + _RECOMPUTE_EPS)
    )
    dummy_ret = Column(
        flight_id=ret_fg.request.flight_id,
        departure_step=ret_fg.latest_departure_step + 1,
        level=lv,
        origin_lane_idx=None,
        dest_lane_idx=None,
        cell_path=(ret_fg.origin_cell,) * max(2, ret_fg.max_air_hops + 2),
        delay_s=0.0,
    )
    min_ret_lane_steps = min((s for _l, _c, s in ret_origin_opts), default=0)
    # Every return path departing from customer pad `ret_fg` (origin_terminal is None) shares
    # the identical origin pad claim and initial cell `(origin_cell, d2 + takeoff_steps[lv])`;
    # path-dependent return rows begin at hop 1 (`d2 + takeoff_steps[lv] + 1 + min(0, offsets[0])`).
    ret_first_path_dep_offset = (
        ret_fg.takeoff_steps[lv] + min_ret_lane_steps + 1 + min(0, offsets[0])
    )
    has_positive_duals = any(v > 0.0 for v in view._duals.values())
    prep_r = dp_prepare.PricingPreparation(
        ret_fg,
        cfg,
        view,
        benefit=benefit,
        pi_f=pi_value,
        model=model,
        forbidden_rows=forbidden,
        level=lv,
    )
    prep_r._completion = ret_env

    best_ret_by_dep: dict[int, Column] = {}
    unproved_overlap = False
    for d2 in sorted(dep_offset):
        _check_deadline(deadline)
        floor_rc_d2 = (
            None
            if base_cutoff_rc is None
            else (base_cutoff_rc + dep_offset[d2] - margin - view.max_negative_credit)
        )
        if floor_rc_d2 is not None:
            ground_r = (d2 - ret_fg.base_step) * cfg.dt_s
            if (
                benefit
                - model.ground_weight * ground_r
                - pi_value
                - ret_min_air_lb
                + view.max_negative_credit
                < floor_rc_d2 - _RECOMPUTE_EPS
            ):
                continue

        min_path_dep_step = d2 + ret_first_path_dep_offset
        if has_positive_duals and max_out_cruise_by_d2[d2] >= min_path_dep_step:
            unproved_overlap = True

        shifted_r: Column | None = None
        rc_r = -math.inf
        dual_r = math.inf
        if ret_seed_0 is not None:
            delta_r = d2 - ret_seed_0.departure_step
            if delta_r == 0:
                if ret_seed_0.claims.isdisjoint(forbidden):
                    shifted_r = ret_seed_0
                    dual_r = view.claim_cost(shifted_r.claims)
                    rc_r = model.reduced_cost(
                        benefit=benefit,
                        cost=shifted_r.delay_s,
                        dual_cost=dual_r,
                        pi_f=pi_value,
                    )
            elif (
                d2 >= ret_seed_0.departure_step
                and d2 <= ret_seed_max_dep
                and shifted_claims_are_exact(ret_seed_0, ret_fg, cfg, d2)
                and not _rows_hit_forbidden(ret_seed_0.claims, forbidden, delta_steps=delta_r)
            ):
                assert ret_seed_terms is not None
                dual_r = view.shifted_claim_cost(ret_seed_terms, delta_r)
                delay_r = evaluate_cost(
                    model,
                    ground_s=(d2 - ret_fg.base_step) * cfg.dt_s,
                    air_detour_s=ret_seed_air_detour_s,
                    altitude_s=alt_s,
                )
                shifted_r = Column(
                    flight_id=ret_seed_0.flight_id,
                    departure_step=d2,
                    level=ret_seed_0.level,
                    origin_lane_idx=ret_seed_0.origin_lane_idx,
                    dest_lane_idx=ret_seed_0.dest_lane_idx,
                    cell_path=ret_seed_0.cell_path,
                    delay_s=delay_r,
                    claims=_shift_claims(ret_seed_0.claims, delta_r),
                )
                shifted_r = _remember_certified_column(
                    shifted_r, ret_fg, model, ret_seed_air_detour_s
                )
                rc_r = model.reduced_cost(
                    benefit=benefit,
                    cost=delay_r,
                    dual_cost=dual_r,
                    pi_f=pi_value,
                )

        if (
            shifted_r is not None
            and ret_seed_delay_certified
            and dual_r == 0.0
            and view.max_negative_credit == 0.0
        ):
            if floor_rc_d2 is None or rc_r >= floor_rc_d2 - _RECOMPUTE_EPS:
                best_ret_by_dep[d2] = shifted_r
            continue

        inc_d2: tuple[float, Column] | None = (
            None if floor_rc_d2 is None else (floor_rc_d2, dummy_ret)
        )
        if shifted_r is not None and (
            inc_d2 is None or rc_r >= inc_d2[0] - _RECOMPUTE_EPS
        ):
            inc_d2 = (rc_r, shifted_r)

        ret_ub_d2 = (
            benefit
            - pi_value
            - model.ground_weight * (d2 - ret_fg.base_step) * cfg.dt_s
            - ret_min_air_lb
            + view.max_negative_credit
        )
        if (
            boot_roots > 0
            and boot_method == "astar"
            and (inc_d2 is None or (ret_ub_d2 - inc_d2[0] > boot_rc_threshold))
        ):
            goal_inc, _ = _bootstrap_return(
                prep_r, d2, inc_d2, roots=boot_roots, ranking=boot_ranking,
                max_labels=boot_max_labels, deadline=deadline, _diag=_diag,
            )
            if (
                goal_inc is not None
                and goal_inc[1] != dummy_ret
                and (inc_d2 is None or goal_inc[0] > inc_d2[0] + _SCORE_EPS)
            ):
                inc_d2 = goal_inc

        if _diag is not None:
            _reset_last_search_kernel_fields()
        try:
            compiled_d2 = _best_column_compiled(
                ret_fg,
                view,
                pi_value,
                cfg,
                benefit,
                forbidden,
                incumbent=inc_d2,
                deadline=deadline,
                model=model,
                record_budget=False,
                preparation=prep_r,
                _departure_steps=(d2,),
                level=lv,
            )
        finally:
            if _diag is not None:
                _absorb_last_search_kernel_fields(_diag)
        if isinstance(compiled_d2, Declined):
            _KERNEL_STATS["fell_back"] += 1
            _KERNEL_STATS[f"declined_{compiled_d2.value}"] += 1
            if _diag is not None:
                _diag["declined"] = True
                _diag["declined_reason"] = compiled_d2.value
            if compiled_d2 == Declined.DEADLINE:
                _check_deadline(deadline)
            roots_d2 = frozenset(
                (d2, -1 if lane_idx is None else int(lane_idx))
                for lane_idx, _c, _s in ret_origin_opts
            )
            _fb_d2_started = time.perf_counter()
            try:
                _rc_d2, col_d2 = _best_column(
                    ret_fg,
                    view,
                    pi_value,
                    cfg,
                    benefit,
                    forbidden,
                    seed=False,
                    incumbent=inc_d2,
                    deadline=deadline,
                    model=model,
                    keep_roots=roots_d2,
                    level=lv,
                )
            finally:
                if _diag is not None:
                    _diag["fallback_s"] += time.perf_counter() - _fb_d2_started
        else:
            _rc_d2, col_d2 = compiled_d2
        if (
            col_d2 is not None
            and col_d2 != dummy_ret
            and col_d2.claims.isdisjoint(forbidden)
        ):
            best_ret_by_dep[d2] = col_d2
        elif (
            shifted_r is not None
            and (floor_rc_d2 is None or rc_r >= floor_rc_d2 - _RECOMPUTE_EPS)
            and shifted_r.claims.isdisjoint(forbidden)
        ):
            best_ret_by_dep[d2] = shifted_r
    return best_ret_by_dep, unproved_overlap


def _round_trip_stage2_pad_join(
    fg: FlightGraph,
    ret_fg: FlightGraph,
    view: DualView,
    cfg: SimConfig,
    forbidden: AbstractSet[RowKey],
    model: CostModel,
    *,
    out_delay_floor: Mapping[int, float],
    ret_base_by_arr: Mapping[int, int],
    best_ret_by_dep: Mapping[int, Column],
    level: int = 0,
) -> tuple[dict[int, tuple[tuple[int, Column], ...]], dict[int, float]]:
    """Join reachable ``(arr_1, d_2)`` pairs using 1D pad prefix sums and zero set allocations.

    Parameters
    ------------
    - fg (FlightGraph): outbound round-trip flight graph.
    - ret_fg (FlightGraph): return-leg flight graph.
    - view (DualView): frozen capacity duals.
    - cfg (SimConfig): simulation configuration.
    - forbidden (AbstractSet[RowKey]): hard-excluded capacity rows.
    - model (CostModel): objective cost model.
    - out_delay_floor (Mapping[int, float]): surviving outbound arrival steps and delay floors.
    - ret_base_by_arr (Mapping[int, int]): earliest return departure step per ``arr_1``.
    - best_ret_by_dep (Mapping[int, Column]): Stage-1 optimal return column per ``d_2``.

    Return
    --------
    - output (tuple): ``(valid_partners, arr_offset)`` where ``valid_partners[arr_1]`` holds
      ``(d_2, ret_col)`` pairs and ``arr_offset[arr_1]`` is the admissible Stage-3 completion
      offset at ``arr_1``.
    """
    offsets = view.offsets
    max_ground_steps = fg.max_ground_steps
    pad_cells = tuple(endpoint_claim_cells(fg.request.dest, cfg.effective_hover_radius_m, cfg))
    pad_cells_set = frozenset(pad_cells)

    min_arr_1 = min(out_delay_floor)
    max_d2_all = max(best_ret_by_dep)
    min_dw = endpoint_claim_steps(
        fg.outbound_release_s(min_arr_1, level),
        max(fg.outbound_release_s(min_arr_1, level) + cfg.dt_s, max_d2_all * cfg.dt_s),
        cfg, timing_steps=0,
    )
    pad_min_step = max(0, min_dw.start - 2)
    pad_max_step = max(min_dw.stop + 2, ret_fg.max_step + abs(offsets[1]) + 4)
    n_pad_steps = pad_max_step - pad_min_step + 1

    bad_pad_pref = [0] * (n_pad_steps + 1)
    if forbidden:
        bad_steps_here = {
            row.step
            for row in forbidden
            if row.kind == "cell"
            and row.level == -1
            and row.cell_coord in pad_cells_set
            and pad_min_step <= row.step <= pad_max_step
        }
        running_bad = 0
        for idx in range(n_pad_steps):
            if (pad_min_step + idx) in bad_steps_here:
                running_bad += 1
            bad_pad_pref[idx + 1] = running_bad

    pad_step_costs = [0.0] * n_pad_steps
    for q, r in pad_cells:
        for step, val in view._cell_steps.get(((q, r), -1), ()):
            if val > 0.0 and pad_min_step <= step <= pad_max_step:
                pad_step_costs[step - pad_min_step] += val
    pad_cost_pref = [0.0] * (n_pad_steps + 1)
    running_cost = 0.0
    for idx, step_sum in enumerate(pad_step_costs):
        running_cost += step_sum
        pad_cost_pref[idx + 1] = running_cost

    ret_pos_summary: dict[
        int, tuple[tuple[int, ...], tuple[float, ...], tuple[tuple[int, float], ...]]
    ] = {}
    for d2, ret_col in best_ret_by_dep.items():
        non_pad_by_step: dict[int, float] = {}
        pad_rows_pos: list[tuple[int, float]] = []
        for row in ret_col.claims:
            cost = view.row_cost(row)
            if cost <= 0.0:
                continue
            if row.kind == "cell" and row.level == -1 and row.cell_coord in pad_cells_set:
                pad_rows_pos.append((row.step, cost))
            else:
                non_pad_by_step[row.step] = non_pad_by_step.get(row.step, 0.0) + cost
        if non_pad_by_step:
            sorted_steps = tuple(sorted(non_pad_by_step))
            suffix = [0.0] * (len(sorted_steps) + 1)
            acc = 0.0
            for idx in range(len(sorted_steps) - 1, -1, -1):
                acc += non_pad_by_step[sorted_steps[idx]]
                suffix[idx] = acc
            ret_pos_summary[d2] = (sorted_steps, tuple(suffix), tuple(pad_rows_pos))
        else:
            ret_pos_summary[d2] = ((), (0.0,), tuple(pad_rows_pos))

    pads_disjoint = _outbound_pads_disjoint(fg, cfg)
    valid_partners: dict[int, tuple[tuple[int, Column], ...]] = {}
    arr_offset: dict[int, float] = {}
    for arr_1 in out_delay_floor:
        rb = ret_base_by_arr[arr_1]
        max_d2 = min(rb + max_ground_steps, ret_fg.latest_departure_step)
        max_out_pad_step = _max_outbound_step(fg, cfg, arr_1, offsets, level=level)
        max_out_non_pad_step = _max_outbound_non_pad_step(
            fg, cfg, arr_1, offsets, pads_disjoint=pads_disjoint, level=level
        )
        landed_s = fg.outbound_release_s(arr_1, level)
        partners_here: list[tuple[int, Column]] = []
        min_partner_lb = math.inf
        rb_ground_credit = model.ground_weight * (rb - ret_fg.base_step) * cfg.dt_s
        for d2 in range(rb, max_d2 + 1):
            dep2_t = d2 * cfg.dt_s
            if dep2_t > landed_s + 1e-9:
                dw_steps = endpoint_claim_steps(landed_s, dep2_t, cfg, timing_steps=0)
                dw_a, dw_b = dw_steps.start, dw_steps.stop
                ca = max(0, min(n_pad_steps, dw_a - pad_min_step))
                cb = max(0, min(n_pad_steps, dw_b - pad_min_step))
                if bad_pad_pref[cb] - bad_pad_pref[ca] > 0:
                    break
            else:
                dw_a = dw_b = 0
            ret_col = best_ret_by_dep.get(d2)
            if ret_col is None:
                continue
            partners_here.append((d2, ret_col))
            ret_delay_adj = max(0.0, ret_col.delay_s - rb_ground_credit)
            sorted_steps, suffix, pad_rows_pos = ret_pos_summary[d2]
            non_pad_extra = (
                suffix[bisect.bisect_right(sorted_steps, max_out_non_pad_step)]
                if sorted_steps
                else 0.0
            )
            dwell_extra = 0.0
            if dw_b > dw_a:
                lo_s = max(dw_a, max_out_pad_step + 1)
                if lo_s < dw_b:
                    ia = max(0, min(n_pad_steps, lo_s - pad_min_step))
                    ib = max(0, min(n_pad_steps, dw_b - pad_min_step))
                    dwell_extra = max(0.0, pad_cost_pref[ib] - pad_cost_pref[ia])
            ret_pad_extra = 0.0
            for r_step, r_cost in pad_rows_pos:
                if r_step > max_out_pad_step and not (dw_a <= r_step < dw_b):
                    ret_pad_extra += r_cost
            extra_pos = max(0.0, non_pad_extra + dwell_extra + ret_pad_extra - _SCORE_EPS)
            partner_lb = ret_delay_adj + extra_pos
            if partner_lb < min_partner_lb:
                min_partner_lb = partner_lb
        if partners_here:
            valid_partners[arr_1] = tuple(partners_here)
            arr_offset[arr_1] = min_partner_lb
    return valid_partners, arr_offset


def _outbound_starts(
    prep: dp_prepare.PricingPreparation,
    arr_offset: Mapping[int, float],
    incumbent: tuple[float, Column] | None,
    deadline: float | None,
    keep_roots: frozenset[tuple[int, int]] | None = None,
) -> tuple[dp_prepare.CompletionEnvelopes, dp_prepare.PreparedVariants]:
    """Build fresh incumbent-dependent bounds and outbound starts for one round-trip pass."""
    envelopes = dp_prepare.CompletionEnvelopes(
        prep.fg, prep.cfg, prep.view,
        benefit=prep.benefit, pi_f=prep.pi_f, model=prep.model,
        forbidden_rows=prep.forbidden_rows, incumbent=incumbent, deadline=deadline,
        _persistent=True, arrival_cost_offset=arr_offset, level=prep.level,
    )
    variants = dp_prepare.prepare_variants(
        prep.fg, prep.cfg, prep.view, *prep.topology_rows,
        benefit=prep.benefit, pi_f=prep.pi_f, model=prep.model,
        cost_cutoff=None if incumbent is None else incumbent[0],
        forbidden_rows=prep.forbidden_rows, envelopes=envelopes, keep_roots=keep_roots,
        level=prep.level,
    )
    return envelopes, variants


def _outbound_dag(
    prep: dp_prepare.PricingPreparation,
    arr_offset: Mapping[int, float],
    incumbent: tuple[float, Column] | None,
    deadline: float | None,
    keep_roots: frozenset[tuple[int, int]] | None,
    certify: Callable[..., tuple[float, Column] | None],
    *,
    record_budget: bool,
) -> tuple[DagResult | None, str | None]:
    """Run the compiled outbound pass with round-trip sink certification.

    Parameters
    ------------
    - prep (PricingPreparation): geometry, prices and exclusions shared across passes.
    - arr_offset (Mapping[int, float]): lower bound on remaining cost per arrival.
    - incumbent (tuple | None): certified cutoff for this pass.
    - deadline (float | None): monotonic cutoff.
    - keep_roots (frozenset | None): permitted starts or None for all starts.
    - certify (Callable): compose a surviving outbound path with its return.
    - record_budget (bool): only the final pass reads and updates the graph budget.

    Return
    --------
    - output (tuple): completed result or a reason to use the Python search.
    """
    kernel = _dp_kernel()
    if kernel is None:
        return None, "fallback"
    topology, rows = prep.topology_rows
    if not topology.ok or not rows.ok:
        return None, "fallback"
    envelopes, variants = _outbound_starts(prep, arr_offset, incumbent, deadline, keep_roots)
    if not variants.ok or prep.forbidden.n_unmapped:
        return None, "fallback"
    sizes = {}
    if record_budget:
        with prep.fg._search_cache.lock:
            budget = prep.fg._search_cache.dag_budget
        if budget is not None:
            sizes = dict(label_capacity=budget[0], log2cap=budget[1], candidate_capacity=budget[2])
    duals = prep.duals
    cancel = np.zeros(1, dtype=np.uint8)
    watchdog = None
    if deadline is not None:
        _check_deadline(deadline)
        watchdog = threading.Timer(
            max(0.0, deadline - time.monotonic()), _cancel_search, args=(cancel,)
        )
        watchdog.daemon = True
        watchdog.start()
    try:
        result = kernel.price_dag(
            topology, rows, duals, variants, prep.forbidden,
            air_weight=prep.model.air_weight, dt_s=prep.cfg.dt_s,
            benefit=prep.benefit, pi_f=prep.pi_f, envelopes=envelopes,
            certify=certify, cancel=cancel, **sizes,
        )
    except PricingTimeout as exc:
        partial = getattr(exc, "dag_result", None)
        if partial is not None:
            if record_budget:
                _warn_budget_growth(kernel, prep.fg, partial)
            _LAST_SEARCH.update(
                flight_id=int(prep.fg.request.flight_id),
                n_labels=int(partial.n_labels),
                attempts=int(partial.attempts),
                label_budget=int(partial.budget[0]),
                turn_rejected=int(partial.turn_rejected),
                status=kernel.STATUS_NAMES.get(partial.status, str(partial.status)),
            )
        raise
    finally:
        if watchdog is not None:
            watchdog.cancel()
    if record_budget:
        _warn_budget_growth(kernel, prep.fg, result)
    _LAST_SEARCH.update(
        flight_id=int(prep.fg.request.flight_id),
        n_labels=int(result.n_labels),
        attempts=int(result.attempts),
        label_budget=int(result.budget[0]),
        turn_rejected=int(result.turn_rejected),
        status=kernel.STATUS_NAMES.get(result.status, str(result.status)),
    )
    if result.status == kernel.STATUS_CANCELLED:
        _check_deadline(deadline)
        return None, Declined.DEADLINE.value
    if result.status != kernel.STATUS_OK:
        return None, _status_reason(kernel, result.status).value
    if record_budget:
        with prep.fg._search_cache.lock:
            prep.fg._search_cache.dag_budget = result.budget
    return result, None


def _price_round_trip(
    fg: FlightGraph,
    view: DualView,
    pi_value: float,
    cfg: SimConfig,
    params: Any,
    *,
    forbidden: AbstractSet[RowKey] = _EMPTY_ROWS,
    require_improving: bool = True,
    heuristic_only: bool = False,
    known_column: Column | None = None,
    deadline: float | None = None,
    additional_columns: list[Column] | None = None,
    seed: bool = False,
    model: CostModel | None = None,
    _use_seed: bool = True,
    _benefit_override: float | None = None,
    _seed_incumbent: tuple[float, Column] | None = None,
    _keep_roots: frozenset[tuple[int, int]] | None = None,
    _columns_per_flight: int | None = None,
    _boot_roots_override: int | None = None,
) -> tuple[float, Column | None]:
    """Price a round-trip itinerary across all configured flight levels.

    Parameters
    ------------
    - fg (FlightGraph): parent round-trip flight graph.
    - view (DualView): frozen master-row dual view.
    - pi_value (float): flight convexity dual.
    - cfg (SimConfig): simulation configuration matching ``fg``.
    - params (Any): column-generation parameters or ``None`` for internal delay solves.
    - forbidden (AbstractSet[RowKey]): capacity rows excluded from returned itineraries.
    - require_improving (bool): suppress columns not clearing ``_IMPROVING_RC_TOL``.
    - heuristic_only (bool): stop after bounded bootstrap instead of proving optimality.
    - known_column (Column | None): caller's existing column used as a cutoff.
    - deadline (float | None): monotonic wall-clock cutoff.
    - additional_columns (list[Column] | None): optional extra improving columns sink.
    - seed (bool): restrict outbound roots to ``base_step`` for nominal seeding.
    - model (CostModel | None): resolved objective model, defaulting to ``cost_model``.

    Return
    --------
    - output (tuple[float, Column | None]): winning reduced cost and column, or ``None``.
    """
    if len(fg.levels) == 1:
        return _price_round_trip_level(
            fg,
            view,
            pi_value,
            cfg,
            params,
            forbidden=forbidden,
            require_improving=require_improving,
            heuristic_only=heuristic_only,
            known_column=known_column,
            deadline=deadline,
            additional_columns=additional_columns,
            seed=seed,
            model=model,
            _use_seed=_use_seed,
            _benefit_override=_benefit_override,
            _seed_incumbent=_seed_incumbent,
            _keep_roots=_keep_roots,
            _columns_per_flight=_columns_per_flight,
            _boot_roots_override=_boot_roots_override,
            level=0,
        )
    _check_deadline(deadline)
    _LAST_SEARCH.pop("unproved_overlap", None)
    benefit = _benefit(params) if _benefit_override is None else float(_benefit_override)
    if model is None:
        model = cost_model(cfg, params)
    col_limit = (
        int(_columns_per_flight)
        if _columns_per_flight is not None
        else int(getattr(params, "columns_per_flight", 1))
    )
    incumbent: tuple[float, Column] | None = _seed_incumbent
    if _use_seed and not seed:
        if not heuristic_only and view.max_negative_credit == 0.0:
            zero_seeds = _shortest_seed_columns(fg, cfg, deadline=deadline, model=model)
            with fg._search_cache.lock:
                certified = fg._search_cache.seed_delay_certified
            if zero_seeds and certified and zero_seeds[0].claims.isdisjoint(forbidden):
                opt_seed = zero_seeds[0]
                if view.claim_cost(opt_seed.claims) == 0.0:
                    opt_rc = model.reduced_cost(
                        benefit=benefit, cost=opt_seed.delay_s, dual_cost=0.0, pi_f=pi_value
                    )
                    _record_rt_early_exit(fg, opt_rc, opt_rc)
                    if additional_columns is not None:
                        additional_columns.clear()
                    if known_column is not None and opt_seed == certify_column(
                        known_column, fg, cfg, model
                    ):
                        return opt_rc, None
                    if require_improving and opt_rc <= _IMPROVING_RC_TOL:
                        return opt_rc, None
                    return opt_rc, opt_seed
        for seed_col in _seed_columns_per_level(
            fg, cfg, forbidden_rows=_EMPTY_ROWS, deadline=deadline, model=model
        ):
            if seed_col.claims.isdisjoint(forbidden):
                seed_dual_cost = view.claim_cost(seed_col.claims)
                seed_rc = model.reduced_cost(
                    benefit=benefit, cost=seed_col.delay_s, dual_cost=seed_dual_cost, pi_f=pi_value
                )
                if incumbent is None or (
                    seed_rc > incumbent[0] + _SCORE_EPS
                    or (
                        abs(seed_rc - incumbent[0]) <= _SCORE_EPS
                        and _column_sort_key(seed_col) < _column_sort_key(incumbent[1])
                    )
                ):
                    incumbent = (seed_rc, seed_col)
            incumbent = _shifted_seed_incumbent(
                seed_col, fg, view, pi_value, cfg, benefit, forbidden, incumbent,
                deadline=deadline, model=model,
            )
    if known_column is not None:
        known_column = certify_column(known_column, fg, cfg, model)
        if known_column.claims.isdisjoint(forbidden):
            known_rc = model.reduced_cost(
                benefit=benefit,
                cost=known_column.delay_s,
                dual_cost=view.claim_cost(known_column.claims),
                pi_f=pi_value,
            )
            if incumbent is None or known_rc > incumbent[0] + _SCORE_EPS:
                incumbent = (known_rc, known_column)
    entry_rc = -math.inf if incumbent is None else float(incumbent[0])
    extra_pool: list[tuple[float, Column]] = []
    unproved_any = False
    compiled_s = 0.0
    fallback_s = 0.0
    any_declined = False
    last_declined_reason: str | None = None
    total_labels = 0
    total_attempts = 0
    total_turn_rejected = 0
    max_label_budget = 0
    last_status: str | None = None
    goal_labels = 0
    goal_s = 0.0
    goal_fallback_s = 0.0
    goal_sinks_skipped = 0
    goal_sinks_asked = 0
    goal_calls = 0
    goal_all_native = True
    goal_decline_reason: str | None = None
    best: tuple[float, Column] | None = incumbent
    _rt_multi_published = False

    def _fold_level_record() -> None:
        """Accumulate per-level kernel and A* bootstrap diagnostics from ``_LAST_SEARCH``."""
        nonlocal unproved_any, compiled_s, fallback_s, any_declined, last_declined_reason
        nonlocal total_labels, total_attempts, total_turn_rejected, max_label_budget, last_status
        nonlocal goal_labels, goal_s, goal_fallback_s, goal_sinks_skipped, goal_sinks_asked
        nonlocal goal_calls, goal_all_native, goal_decline_reason
        unproved_any = unproved_any or bool(_LAST_SEARCH.get("unproved_overlap"))
        compiled_s += float(_LAST_SEARCH.get("compiled_s", 0.0) or 0.0)
        fallback_s += float(_LAST_SEARCH.get("fallback_s", 0.0) or 0.0)
        if _LAST_SEARCH.get("declined"):
            any_declined = True
            last_declined_reason = _LAST_SEARCH.get("declined_reason")
        total_labels += int(_LAST_SEARCH.get("n_labels", 0) or 0)
        total_attempts += int(_LAST_SEARCH.get("attempts", 0) or 0)
        total_turn_rejected += int(_LAST_SEARCH.get("turn_rejected", 0) or 0)
        max_label_budget = max(max_label_budget, int(_LAST_SEARCH.get("label_budget", 0) or 0))
        if _LAST_SEARCH.get("status") is not None:
            last_status = _LAST_SEARCH.get("status")
        lv_goal_labels = int(_LAST_SEARCH.get("bootstrap_goal_labels", 0) or 0)
        lv_goal_s = float(_LAST_SEARCH.get("bootstrap_goal_s", 0.0) or 0.0)
        lv_goal_fb_s = float(_LAST_SEARCH.get("bootstrap_goal_fallback_s", 0.0) or 0.0)
        lv_goal_skipped = int(_LAST_SEARCH.get("bootstrap_goal_sinks_skipped", 0) or 0)
        lv_goal_asked = int(_LAST_SEARCH.get("bootstrap_goal_sinks_asked", 0) or 0)
        lv_goal_reason = _LAST_SEARCH.get("bootstrap_goal_decline_reason")
        lv_goal_native = bool(_LAST_SEARCH.get("bootstrap_goal_native", False))
        if lv_goal_labels or lv_goal_s or lv_goal_native or lv_goal_reason is not None:
            goal_calls += 1
            goal_labels += lv_goal_labels
            goal_s += lv_goal_s
            goal_fallback_s += lv_goal_fb_s
            goal_sinks_skipped += lv_goal_skipped
            goal_sinks_asked += lv_goal_asked
            if not lv_goal_native:
                goal_all_native = False
                goal_decline_reason = lv_goal_reason

    def _publish_multi_rt(final_rc: float) -> None:
        """Write aggregated cross-level round-trip diagnostics to ``_LAST_SEARCH``."""
        nonlocal _rt_multi_published
        _rt_multi_published = True
        _LAST_SEARCH.update(
            flight_id=int(fg.request.flight_id),
            entry_rc=entry_rc,
            final_rc=float(final_rc),
            compiled_s=compiled_s,
            fallback_s=fallback_s,
            declined=any_declined,
            declined_reason=last_declined_reason,
            unproved_overlap=unproved_any,
            n_labels=total_labels,
            attempts=total_attempts,
            turn_rejected=total_turn_rejected,
            label_budget=max_label_budget,
            status=last_status,
            bootstrap_goal_labels=goal_labels,
            bootstrap_goal_s=goal_s,
            bootstrap_goal_fallback_s=goal_fallback_s,
            bootstrap_goal_native=bool(goal_calls > 0 and goal_all_native),
            bootstrap_goal_decline_reason=goal_decline_reason,
            bootstrap_goal_sinks_skipped=goal_sinks_skipped,
            bootstrap_goal_sinks_asked=goal_sinks_asked,
        )
        if heuristic_only:
            _LAST_SEARCH["heuristic_only"] = True

    try:
        for lv in range(len(fg.levels)):
            min_rt_cost = evaluate_cost(model, ground_s=0.0, altitude_s=level_altitude_s(cfg, lv, legs=2))
            if best is not None and (
                benefit - min_rt_cost - pi_value + view.max_negative_credit
                < best[0] - _RECOMPUTE_EPS
            ):
                continue
            _LAST_SEARCH.update(
                n_labels=0, attempts=0, turn_rejected=0, label_budget=0,
                status=None, declined=False, declined_reason=None,
                compiled_s=0.0, fallback_s=0.0, unproved_overlap=False,
                bootstrap_goal_labels=0, bootstrap_goal_s=0.0,
                bootstrap_goal_fallback_s=0.0,
                bootstrap_goal_native=False, bootstrap_goal_decline_reason=None,
                bootstrap_goal_sinks_skipped=0, bootstrap_goal_sinks_asked=0,
            )
            lv_extras: list[Column] | None = [] if (additional_columns is not None and col_limit > 1) else None
            _lv_folded = False
            try:
                rc_lv, col_lv = _price_round_trip_level(
                    fg,
                    view,
                    pi_value,
                    cfg,
                    params,
                    forbidden=forbidden,
                    require_improving=False,
                    heuristic_only=heuristic_only,
                    known_column=None,
                    deadline=deadline,
                    additional_columns=lv_extras,
                    seed=seed,
                    model=model,
                    _use_seed=_use_seed,
                    _benefit_override=benefit,
                    _seed_incumbent=best,
                    _keep_roots=_keep_roots,
                    _columns_per_flight=col_limit,
                    _boot_roots_override=_boot_roots_override,
                    level=lv,
                    _count_flight=False,
                )
            finally:
                if not _lv_folded:
                    _lv_folded = True
                    _fold_level_record()
            if col_lv is not None and (
                best is None
                or rc_lv > best[0] + _SCORE_EPS
                or (
                    abs(rc_lv - best[0]) <= _SCORE_EPS
                    and _column_sort_key(col_lv) < _column_sort_key(best[1])
                )
            ):
                if best is not None and lv_extras is not None and best[0] > _IMPROVING_RC_TOL:
                    extra_pool.append(best)
                best = (rc_lv, col_lv)
            if lv_extras:
                for extra in lv_extras:
                    extra_rc = model.reduced_cost(
                        benefit=benefit,
                        cost=extra.delay_s,
                        dual_cost=view.claim_cost(extra.claims),
                        pi_f=pi_value,
                    )
                    extra_pool.append((extra_rc, extra))
        _KERNEL_STATS["cheap_priced" if heuristic_only else "priced"] += 1
        reduced_cost, column = best if best is not None else (-math.inf, None)
        _publish_multi_rt(reduced_cost)
    finally:
        if not _rt_multi_published:
            _publish_multi_rt(-math.inf if best is None else float(best[0]))
    if additional_columns is not None:
        additional_columns.clear()
        if col_limit > 1 and extra_pool:
            extra_pool.sort(key=lambda item: (-item[0], _column_sort_key(item[1])))
            seen = set()
            if column is not None:
                seen.add(_column_sort_key(column))
            if known_column is not None:
                seen.add(_column_sort_key(known_column))
            for rc_e, col_e in extra_pool:
                if rc_e <= _IMPROVING_RC_TOL:
                    break
                key_e = _column_sort_key(col_e)
                if key_e in seen:
                    continue
                seen.add(key_e)
                additional_columns.append(col_e)
                if len(additional_columns) >= col_limit - 1:
                    break
    if column is None or (require_improving and reduced_cost <= _IMPROVING_RC_TOL):
        return reduced_cost, None
    if known_column is not None and column == known_column:
        return reduced_cost, None
    return reduced_cost, column


def _price_round_trip_level(
    fg: FlightGraph,
    view: DualView,
    pi_value: float,
    cfg: SimConfig,
    params: Any,
    *,
    forbidden: AbstractSet[RowKey] = _EMPTY_ROWS,
    require_improving: bool = True,
    heuristic_only: bool = False,
    known_column: Column | None = None,
    deadline: float | None = None,
    additional_columns: list[Column] | None = None,
    seed: bool = False,
    model: CostModel | None = None,
    _use_seed: bool = True,
    _benefit_override: float | None = None,
    _seed_incumbent: tuple[float, Column] | None = None,
    _keep_roots: frozenset[tuple[int, int]] | None = None,
    _columns_per_flight: int | None = None,
    _boot_roots_override: int | None = None,
    level: int = 0,
    _count_flight: bool = True,
) -> tuple[float, Column | None]:
    """Price a round-trip itinerary on one fixed cruise ``level``.

    Parameters
    ------------
    - fg (FlightGraph): parent round-trip flight graph.
    - view (DualView): frozen master-row dual view.
    - pi_value (float): flight convexity dual.
    - cfg (SimConfig): simulation configuration matching ``fg``.
    - params (Any): column-generation parameters or ``None`` for internal delay solves.
    - forbidden (AbstractSet[RowKey]): capacity rows excluded from returned itineraries.
    - require_improving (bool): suppress columns not clearing ``_IMPROVING_RC_TOL``.
    - heuristic_only (bool): stop after bounded bootstrap instead of proving optimality.
    - known_column (Column | None): caller's existing column used as a cutoff.
    - deadline (float | None): monotonic wall-clock cutoff.
    - additional_columns (list[Column] | None): optional extra improving columns sink.
    - seed (bool): restrict outbound roots to ``base_step`` for nominal seeding.
    - model (CostModel | None): resolved objective model, defaulting to ``cost_model``.
    - level (int): discrete flight-level index for both legs.
    - _count_flight (bool): increment per-flight pricing counters on exit when ``True``.

    Return
    --------
    - output (tuple[float, Column | None]): winning reduced cost and column, or ``None``.
    """
    ret_fg = fg.return_graph
    assert ret_fg is not None
    _check_deadline(deadline)
    _LAST_SEARCH.pop("unproved_overlap", None)
    lv = int(level)
    if not 0 <= lv < len(fg.levels):
        raise ValueError(f"level {lv} is outside [0, {len(fg.levels)})")
    alt_leg_s = level_altitude_s(cfg, lv)
    benefit = _benefit(params) if _benefit_override is None else float(_benefit_override)
    if model is None:
        model = cost_model(cfg, params)
    col_limit = (
        int(_columns_per_flight)
        if _columns_per_flight is not None
        else int(getattr(params, "columns_per_flight", 1))
    )
    boot_roots = (
        int(_boot_roots_override)
        if _boot_roots_override is not None
        else int(getattr(params, "bootstrap_roots", 0) or 0)
    )
    boot_ranking = str(getattr(params, "bootstrap_ranking", "bound") or "bound")
    boot_method = str(getattr(params, "bootstrap_method", "astar") or "astar")
    boot_max_labels = int(getattr(params, "bootstrap_max_labels", 20000) or 20000)
    boot_rc_threshold = _boot_rc_gate_threshold(cfg, model)

    incumbent: tuple[float, Column] | None = _seed_incumbent
    seed_col: Column | None = None
    seed_delay_certified = False
    if _use_seed and not seed and len(fg.levels) == 1:
        try:
            seed_col = seed_column(fg, cfg, deadline=deadline, model=model)
        except ValueError:
            seed_col = None
        if seed_col is not None:
            with fg._search_cache.lock:
                seed_delay_certified = fg._search_cache.seed_delay_certified
            if seed_col.claims.isdisjoint(forbidden):
                seed_dual_cost = view.claim_cost(seed_col.claims)
                seed_rc = model.reduced_cost(
                    benefit=benefit, cost=seed_col.delay_s, dual_cost=seed_dual_cost, pi_f=pi_value
                )
                if incumbent is None or seed_rc > incumbent[0] + _SCORE_EPS:
                    incumbent = seed_rc, seed_col
                if (
                    seed_delay_certified
                    and seed_dual_cost == 0.0
                    and view.max_negative_credit == 0.0
                    and not heuristic_only
                ):
                    _record_rt_early_exit(fg, seed_rc, seed_rc)
                    if known_column is not None and seed_col == certify_column(
                        known_column, fg, cfg, model
                    ):
                        return seed_rc, None
                    if require_improving and seed_rc <= _IMPROVING_RC_TOL:
                        return seed_rc, None
                    return seed_rc, seed_col
            incumbent = _shifted_seed_incumbent(
                seed_col,
                fg,
                view,
                pi_value,
                cfg,
                benefit,
                forbidden,
                incumbent,
                deadline=deadline,
                model=model,
            )

    if known_column is not None:
        known_column = certify_column(known_column, fg, cfg, model)
    if known_column is not None and known_column.claims.isdisjoint(forbidden):
        known_rc = model.reduced_cost(
            benefit=benefit,
            cost=known_column.delay_s,
            dual_cost=view.claim_cost(known_column.claims),
            pi_f=pi_value,
        )
        if incumbent is None or known_rc > incumbent[0] + _SCORE_EPS:
            incumbent = (known_rc, known_column)

    fg_level = fg.for_level(lv)
    ret_fg_level = ret_fg.for_level(lv)
    origin_options = _origin_options(fg_level)
    dest_cells_o = frozenset(_destination_options(fg_level))
    min_hops_by_cell = {
        cell: max(1, _distance_lower_bound(cell, dest_cells_o))
        for _lane_idx, cell, _lane_steps in origin_options
    }
    out_env = dp_prepare.CompletionEnvelopes(
        fg,
        cfg,
        view,
        benefit=benefit,
        pi_f=pi_value,
        model=model,
        forbidden_rows=forbidden,
        deadline=deadline,
        _persistent=True,
        level=lv,
    )
    out_min_air_lb = min(
        (
            out_env.delay_lower_bound(fg.base_step, lane_idx, min_hops_by_cell[cell], 0)
            for lane_idx, cell, _lane_steps in origin_options
        ),
        default=0.0,
    )

    ret_origin_opts = _origin_options(ret_fg_level)
    ret_dest_cells = frozenset(_destination_options(ret_fg_level))
    ret_env = dp_prepare.CompletionEnvelopes(
        ret_fg,
        cfg,
        view,
        benefit=benefit,
        pi_f=pi_value,
        model=model,
        forbidden_rows=forbidden,
        deadline=deadline,
        _persistent=True,
        level=lv,
    )
    ret_min_air_lb = min(
        (
            ret_env.delay_lower_bound(
                ret_fg.base_step,
                lane_idx,
                max(1, _distance_lower_bound(cell, ret_dest_cells)),
                0,
            )
            for lane_idx, cell, _lane_steps in ret_origin_opts
        ),
        default=0.0,
    )
    ret_seed_0: Column | None = None
    ret_seed_delay_certified = False
    ret_seed_air_detour_s = 0.0
    ret_seed_terms = None
    ret_seed_max_dep = ret_fg.latest_departure_step
    if _use_seed:
        if lv == 0 and len(fg.levels) == 1:
            ret_seeds = _shortest_seed_columns(ret_fg, cfg, deadline=deadline, model=model)
            with ret_fg._search_cache.lock:
                ret_seed_delay_certified = ret_fg._search_cache.seed_delay_certified
        else:
            r_col, r_ok, _r_det = _cached_single_leg_seed(
                ret_fg, cfg, deadline, model, level=lv, standalone=True
            )
            ret_seeds = () if r_col is None else (r_col,)
            ret_seed_delay_certified = r_ok
        if ret_seeds:
            ret_seed_0 = certify_column(ret_seeds[0], ret_fg, cfg, model)
            with ret_fg._search_cache.lock:
                ret_seed_air_detour_s = ret_fg._search_cache.certified_columns[id(ret_seed_0)][2]
            ret_seed_terms = view.shift_terms(ret_seed_0.claims)
            ret_seed_max_dep = ret_fg.leg_latest_departure(
                ret_seed_0.level, ret_seed_0.origin_lane_idx, len(ret_seed_0.cell_path) - 1
            )
            if ret_seed_delay_certified and ret_seed_0.departure_step == ret_fg.base_step:
                ret_min_air_lb = max(ret_min_air_lb, max(0.0, ret_seed_0.delay_s - _RECOMPUTE_EPS))

    min_total_delay_lb = out_min_air_lb + ret_min_air_lb
    if (
        seed_col is not None
        and seed_delay_certified
        and seed_col.departure_step == fg.base_step
    ):
        min_total_delay_lb = max(
            min_total_delay_lb, max(0.0, seed_col.delay_s - _RECOMPUTE_EPS)
        )
    optimistic_rc_ub = benefit - pi_value - min_total_delay_lb + view.max_negative_credit

    rt_diag = _new_search_diag()
    _compiled_started: float | None = None
    _fb_before_main = 0.0
    unproved_overlap = False
    pre_boot_rc = float("-inf") if incumbent is None else float(incumbent[0])
    entry_rc_active = pre_boot_rc
    best_final: tuple[float, Column] | None = incumbent
    _published = False

    def _publish_rt_diag(entry_val: float, final_val: float) -> None:
        """Write accumulated single-level round-trip diagnostics to ``_LAST_SEARCH``."""
        nonlocal _published
        _published = True
        elapsed_compiled = rt_diag["compiled_s"] + (
            max(
                0.0,
                (time.perf_counter() - _compiled_started)
                - (rt_diag["fallback_s"] - _fb_before_main),
            )
            if _compiled_started is not None
            else 0.0
        )
        _LAST_SEARCH.update(
            flight_id=int(fg.request.flight_id),
            entry_rc=float(entry_val),
            final_rc=float(final_val),
            compiled_s=elapsed_compiled,
            fallback_s=rt_diag["fallback_s"],
            declined=rt_diag["declined"],
            declined_reason=rt_diag["declined_reason"],
            unproved_overlap=unproved_overlap,
            n_labels=rt_diag["n_labels"],
            attempts=rt_diag["attempts"],
            turn_rejected=rt_diag["turn_rejected"],
            label_budget=rt_diag["label_budget"],
            status=rt_diag["status"],
            **_goal_diag_fields(rt_diag),
        )
        if heuristic_only:
            _LAST_SEARCH["heuristic_only"] = True

    try:
        if (
            (_use_seed or _boot_roots_override is not None)
            and not seed
            and (boot_roots > 0 or heuristic_only)
            and (
                heuristic_only
                or incumbent is None
                or (optimistic_rc_ub - incumbent[0] > boot_rc_threshold)
            )
        ):
            _boot_started = time.perf_counter()
            _fb_before_boot = rt_diag["fallback_s"]
            try:
                incumbent = _round_trip_bootstrap(
                    fg,
                    ret_fg,
                    view,
                    pi_value,
                    cfg,
                    benefit,
                    forbidden,
                    model,
                    incumbent=incumbent,
                    ret_min_air_lb=ret_min_air_lb,
                    eff_roots=max(1, boot_roots) if heuristic_only else boot_roots,
                    boot_ranking=boot_ranking,
                    boot_method=boot_method,
                    boot_max_labels=boot_max_labels,
                    deadline=deadline,
                    level=lv,
                    _diag=rt_diag,
                )
            finally:
                rt_diag["compiled_s"] += max(
                    0.0,
                    (time.perf_counter() - _boot_started)
                    - (rt_diag["fallback_s"] - _fb_before_boot),
                )
            best_final = incumbent

        if heuristic_only:
            reduced_cost, column = incumbent if incumbent is not None else (-math.inf, None)
            _record_rt_early_exit(
                fg, pre_boot_rc, reduced_cost, heuristic_only=True, count_flight=_count_flight
            )
            _publish_rt_diag(pre_boot_rc, reduced_cost)
            if (
                column is None
                or column == known_column
                or (require_improving and reduced_cost <= _IMPROVING_RC_TOL)
            ):
                return reduced_cost, None
            return reduced_cost, column

        entry_rc = float("-inf") if incumbent is None else float(incumbent[0])
        entry_rc_active = entry_rc
        best_final = incumbent

        def _finish_early() -> tuple[float, Column | None]:
            final_rc = -math.inf if incumbent is None else float(incumbent[0])
            _record_rt_early_exit(fg, entry_rc, final_rc, count_flight=_count_flight)
            _publish_rt_diag(entry_rc, final_rc)
            if incumbent is not None:
                rc, col = incumbent
                if (col == known_column) or (require_improving and rc <= _IMPROVING_RC_TOL):
                    return rc, None
                return rc, col
            return (-math.inf, None)

        dep_range = (
            (fg.base_step,)
            if seed
            else range(fg.base_step, fg.latest_departure_step + 1)
        )
        dep_list = [
            d
            for d in dep_range
            if _call_endpoint_claims(
                fg, cfg, origin=True, step=d, timing_steps=0, level=lv
            ).isdisjoint(forbidden)
        ]
        if not dep_list:
            return _finish_early()

        cutoff_pre = None if incumbent is None else incumbent[0] - _RECOMPUTE_EPS
        (
            out_delay_floor,
            ret_base_by_arr,
            dep_offset,
            max_out_cruise_by_d2,
        ) = _round_trip_stage0_arrival_floors(
            fg,
            ret_fg,
            view,
            pi_value,
            cfg,
            benefit,
            forbidden,
            model,
            dep_list=dep_list,
            origin_options=origin_options,
            min_hops_by_cell=min_hops_by_cell,
            out_env=out_env,
            ret_min_air_lb=ret_min_air_lb,
            cutoff_pre=cutoff_pre,
            keep_roots=_keep_roots,
            deadline=deadline,
            level=lv,
        )
        if not out_delay_floor or not dep_offset:
            return _finish_early()

        base_cutoff_rc = (
            incumbent[0]
            if incumbent is not None
            else (0.0 if require_improving else None)
        )
        _compiled_started = time.perf_counter()
        _fb_before_main = rt_diag["fallback_s"]
        best_ret_by_dep, unproved_overlap = _round_trip_stage1_returns(
            ret_fg,
            view,
            pi_value,
            cfg,
            benefit,
            forbidden,
            model,
            dep_offset=dep_offset,
            max_out_cruise_by_d2=max_out_cruise_by_d2,
            ret_origin_opts=ret_origin_opts,
            ret_env=ret_env,
            ret_min_air_lb=ret_min_air_lb,
            ret_seed_0=ret_seed_0,
            ret_seed_delay_certified=ret_seed_delay_certified,
            ret_seed_air_detour_s=ret_seed_air_detour_s,
            ret_seed_terms=ret_seed_terms,
            ret_seed_max_dep=ret_seed_max_dep,
            base_cutoff_rc=base_cutoff_rc,
            boot_roots=boot_roots,
            boot_ranking=boot_ranking,
            boot_method=boot_method,
            boot_max_labels=boot_max_labels,
            boot_rc_threshold=boot_rc_threshold,
            deadline=deadline,
            level=lv,
            _diag=rt_diag,
        )
        if not best_ret_by_dep:
            return _finish_early()

        # Stage 1 selects exactly one return per departure. Use that same key at every sink.
        return_metrics: dict[int, tuple[float, frozenset[RowKey], tuple[Any, ...]]] = {}
        for d2, ret_col in best_ret_by_dep.items():
            detour_m = _leg_detour_m(ret_fg, cfg, ret_col)
            if detour_m is None:
                raise RuntimeError(
                    f"flight {fg.request.flight_id}: certified return column failed metric evaluation"
                )
            return_metrics[d2] = detour_m, view.active_claims(ret_col.claims), _column_sort_key(ret_col)

        valid_partners, arr_offset = _round_trip_stage2_pad_join(
            fg,
            ret_fg,
            view,
            cfg,
            forbidden,
            model,
            out_delay_floor=out_delay_floor,
            ret_base_by_arr=ret_base_by_arr,
            best_ret_by_dep=best_ret_by_dep,
            level=lv,
        )
        if not valid_partners:
            return _finish_early()

        # --- Stage 3: outbound DP with lazy 2-leg certification ---
        stage3_visit_cache: dict[tuple[Cell, int], frozenset[RowKey]] = {}
        stage3_detour_cache: dict[
            tuple[int | None, int | None, tuple[Cell, ...]], float | None
        ] = {}
        stage3_out_cache: dict[
            tuple[int, int | None, int | None, tuple[Cell, ...]],
            tuple[frozenset[RowKey], frozenset[RowKey]] | None,
        ] = {}
        stage3_dwell_cache: dict[tuple[int, int], tuple[frozenset[RowKey], frozenset[RowKey]]] = {}
        recorded_rt_candidates: list[tuple[float, Column, float]] = []

        def _get_dwell(arr_1: int, d2: int) -> tuple[frozenset[RowKey], frozenset[RowKey]]:
            """Cache both the full pad reservation and its priced subset."""
            key_dw = (arr_1, d2)
            cached_dw = stage3_dwell_cache.get(key_dw)
            if cached_dw is None:
                dw = _dwell_claims(fg, cfg, arr_1, d2, lv)
                cached_dw = (dw, view.active_claims(dw))
                stage3_dwell_cache[key_dw] = cached_dw
            return cached_dw

        def _outbound_detour_m(
            orig_lane_1: int | None,
            dest_lane_1: int | None,
            out_path: tuple[Cell, ...],
        ) -> float | None:
            """Reuse the same detour across departures of this spatial path."""
            m_key = (orig_lane_1, dest_lane_1, out_path)
            cached_m = stage3_detour_cache.get(m_key)
            if cached_m is not None or m_key in stage3_detour_cache:
                return cached_m
            probe_label = _Label(0.0, fg.base_step, orig_lane_1, out_path, _EMPTY_ROWS)
            out_eval = _eval_leg_metrics(fg, cfg, probe_label, dest_lane_1, level=lv)
            det_m = None if out_eval is None else out_eval[1]
            stage3_detour_cache[m_key] = det_m
            return det_m

        def _outbound_claims(
            dep_1: int,
            orig_lane_1: int | None,
            dest_lane_1: int | None,
            arr_1: int,
            out_path: tuple[Cell, ...],
        ) -> tuple[frozenset[RowKey], frozenset[RowKey]] | None:
            """Cache full and priced outbound rows, rejecting forbidden paths."""
            key = (dep_1, orig_lane_1, dest_lane_1, out_path)
            cached = stage3_out_cache.get(key)
            if cached is not None or key in stage3_out_cache:
                return cached
            label = _Label(0.0, dep_1, orig_lane_1, out_path, _EMPTY_ROWS)
            destination_claims = _call_endpoint_claims(
                fg, cfg, origin=False, step=arr_1, timing_steps=label.hops, level=lv
            )
            if not destination_claims.isdisjoint(forbidden):
                stage3_out_cache[key] = None
                return None
            out_claims = _path_claims(
                fg, cfg, label, dest_lane_1, visit_cache=stage3_visit_cache, level=lv
            )
            lane_steps = 0 if orig_lane_1 is None else fg.origin_lanes[orig_lane_1].steps
            start_step = dep_1 + fg.takeoff_steps[lv] + lane_steps
            retained = {(cell, start_step + offset) for offset, cell in enumerate(out_path)}
            for k_v in tuple(stage3_visit_cache):
                if k_v not in retained:
                    del stage3_visit_cache[k_v]
            if not out_claims.isdisjoint(forbidden):
                stage3_out_cache[key] = None
                return None
            res = (out_claims, view.active_claims(out_claims))
            stage3_out_cache[key] = res
            return res

        def _compose_sink(
            cur_incumbent: tuple[float, Column] | None,
            dep_1: int,
            orig_lane_1: int | None,
            dest_lane_1: int | None,
            arr_1: int,
            out_path: tuple[Cell, ...],
            *,
            record_sink: bool = False,
        ) -> tuple[float, Column] | None:
            """Score legal returns for one outbound path and certify the winning itinerary.

            Parameters
            ------------
            - cur_incumbent (tuple | None): current reduced cost and certified itinerary.
            - dep_1, arr_1 (int): outbound departure and arrival steps.
            - orig_lane_1, dest_lane_1 (int | None): selected outbound lanes.
            - out_path (tuple[Cell, ...]): outbound corridor path.
            - record_sink (bool): retain candidates for final tie-breaking and extra columns.

            Return
            --------
            - output (tuple | None): certified score and column if the path clears the cutoff.
            """
            _check_deadline(deadline)
            partners = valid_partners.get(arr_1)
            if not partners:
                return None
            dest_pos_lb = out_env._destination_cost(arr_1, len(out_path) - 1)
            if not math.isfinite(dest_pos_lb):
                return None
            out_detour_m = _outbound_detour_m(orig_lane_1, dest_lane_1, out_path)
            if out_detour_m is None:
                return None
            # Match translation and seed composition: ground delay counts integer steps past base_step.
            g1_s = (dep_1 - fg.base_step) * cfg.dt_s
            if cur_incumbent is not None:
                out_delay_s = evaluate_cost(
                    model,
                    ground_s=g1_s,
                    air_hold_s=0.0,
                    air_detour_s=out_detour_m / cfg.nominal_speed_mps,
                    altitude_s=alt_leg_s,
                )
                fast_ub = model.reduced_cost(
                    benefit=benefit,
                    cost=out_delay_s + arr_offset[arr_1],
                    dual_cost=dest_pos_lb - view.max_negative_credit,
                    pi_f=pi_value,
                )
                if fast_ub < cur_incumbent[0] - _RECOMPUTE_EPS:
                    return None
            out_parsed = _outbound_claims(dep_1, orig_lane_1, dest_lane_1, arr_1, out_path)
            if out_parsed is None:
                return None
            out_claims, out_active = out_parsed
            if cur_incumbent is not None:
                out_dual_cost = view.claim_cost(out_active)
                opt_rc = model.reduced_cost(
                    benefit=benefit,
                    cost=out_delay_s + arr_offset[arr_1],
                    dual_cost=out_dual_cost - view.max_negative_credit,
                    pi_f=pi_value,
                )
                if opt_rc < cur_incumbent[0] - _RECOMPUTE_EPS:
                    return None

            def _itinerary(ret: Column, delay: float, dwell: frozenset[RowKey]) -> Column:
                """Materialize the full claim union only for candidates that will be retained."""
                return Column(
                    flight_id=fg.request.flight_id,
                    departure_step=dep_1,
                    level=lv,
                    origin_lane_idx=orig_lane_1,
                    dest_lane_idx=dest_lane_1,
                    cell_path=out_path,
                    delay_s=delay,
                    claims=out_claims | dwell | ret.claims,
                    return_departure_step=ret.departure_step,
                    return_origin_lane_idx=ret.origin_lane_idx,
                    return_dest_lane_idx=ret.dest_lane_idx,
                    return_cell_path=ret.cell_path,
                )

            rb = ret_base_by_arr[arr_1]
            # Every partner here has the same outbound prefix in the column ordering.
            best_rc = -math.inf
            best_spec: tuple[Column, float, float, frozenset[RowKey]] | None = None
            best_here_key: tuple[Any, ...] | None = None
            want_extras = record_sink and additional_columns is not None and col_limit > 1
            inc_floor = (
                -math.inf
                if cur_incumbent is None or want_extras
                else cur_incumbent[0] - _RECOMPUTE_EPS
            )
            for d2, ret_col in partners:
                dwell, dwell_active = _get_dwell(arr_1, d2)
                if forbidden and not dwell.isdisjoint(forbidden):
                    continue
                g2_s = (d2 - rb) * cfg.dt_s
                ret_detour_m, ret_active, key = return_metrics[d2]
                air_detour_s = (out_detour_m + ret_detour_m) / cfg.nominal_speed_mps
                total_delay_s = evaluate_cost(
                    model,
                    ground_s=g1_s + g2_s,
                    air_hold_s=0.0,
                    air_detour_s=air_detour_s,
                    altitude_s=level_altitude_s(cfg, lv, legs=2),
                )
                rc_ceiling = model.reduced_cost(
                    benefit=benefit,
                    cost=total_delay_s,
                    dual_cost=-view.max_negative_credit,
                    pi_f=pi_value,
                )
                if rc_ceiling < max(best_rc, inc_floor) - _RECOMPUTE_EPS:
                    continue
                dual_cost = view.claim_cost(out_active | dwell_active | ret_active)
                rc = model.reduced_cost(
                    benefit=benefit, cost=total_delay_s, dual_cost=dual_cost, pi_f=pi_value
                )
                if want_extras and rc > _IMPROVING_RC_TOL:
                    extra_col = _itinerary(ret_col, total_delay_s, dwell)
                    recorded_rt_candidates.append((rc, extra_col, air_detour_s))
                if (
                    best_spec is None
                    or rc > best_rc + _SCORE_EPS
                    or (abs(rc - best_rc) <= _SCORE_EPS and key < best_here_key)
                ):
                    best_rc = rc
                    best_spec = (ret_col, total_delay_s, air_detour_s, dwell)
                    best_here_key = key
            if best_spec is None:
                return None
            record_winner = record_sink and not want_extras
            if cur_incumbent is not None:
                if record_winner:
                    if best_rc < cur_incumbent[0] - _RECOMPUTE_EPS:
                        return None
                elif best_rc <= cur_incumbent[0] + _SCORE_EPS:
                    return None
            ret_col_w, delay_w, air_det_w, dwell_w = best_spec
            winner = _itinerary(ret_col_w, delay_w, dwell_w)
            certified = _certify_round_trip(winner, fg, cfg, model, air_det_w)
            if certified is None:
                return None
            if record_winner:
                recorded_rt_candidates.append((best_rc, certified, air_det_w))
            return best_rc, certified

        stage3_roots = (
            frozenset(
                (fg.base_step, -1 if lane_idx is None else int(lane_idx))
                for lane_idx, _cell, _steps in origin_options
            )
            if seed and _keep_roots is None
            else _keep_roots
        )

        if _use_seed and not seed:
            out_seed_col, _out_ok, _out_det = _cached_outbound_single_leg_seed(
                fg, cfg, deadline, model, level=lv
            )
            if out_seed_col is not None:
                out_lane_id = (
                    -1 if out_seed_col.origin_lane_idx is None else int(out_seed_col.origin_lane_idx)
                )
                max_out_dep = fg.leg_latest_departure(
                    lv, out_seed_col.origin_lane_idx, len(out_seed_col.cell_path) - 1
                )
                for dep_1 in dep_list:
                    if dep_1 > max_out_dep:
                        break
                    if stage3_roots is not None and (dep_1, out_lane_id) not in stage3_roots:
                        continue
                    if incumbent is not None:
                        ground_s_1 = (dep_1 - fg.base_step) * cfg.dt_s
                        if (
                            benefit
                            - evaluate_cost(model, ground_s=ground_s_1, altitude_s=alt_leg_s)
                            - pi_value
                            + view.max_negative_credit
                            < incumbent[0] - _RECOMPUTE_EPS
                        ):
                            break
                    arr_1 = fg.outbound_arrival_step(
                        dep_1, out_seed_col.origin_lane_idx, len(out_seed_col.cell_path) - 1, lv
                    )
                    if arr_1 not in valid_partners:
                        continue
                    cand = _compose_sink(
                        incumbent,
                        dep_1,
                        out_seed_col.origin_lane_idx,
                        out_seed_col.dest_lane_idx,
                        arr_1,
                        out_seed_col.cell_path,
                    )
                    if cand is not None:
                        incumbent = cand

        outbound = dp_prepare.PricingPreparation(
            fg, cfg, view, benefit=benefit, pi_f=pi_value, model=model, forbidden_rows=forbidden,
            level=lv,
        )
        if (
            (_use_seed or _boot_roots_override is not None)
            and not seed
            and boot_roots > 0
            and stage3_roots is None
            and (incumbent is None or optimistic_rc_ub - incumbent[0] > boot_rc_threshold)
        ):
            topology, rows = outbound.topology_rows
            if topology.ok and rows.ok:
                envelopes, variants = _outbound_starts(outbound, arr_offset, incumbent, deadline)
                if variants.departure_step.size > 1:
                    order = _ranked_root_indices(outbound, envelopes, variants, boot_ranking, boot_roots)
                    keep = frozenset(
                        (int(variants.departure_step[i]), int(variants.lane_idx[i])) for i in order
                    )
                    _reset_last_search_kernel_fields()
                    try:
                        boot, boot_status = _outbound_dag(
                            outbound, arr_offset, incumbent, deadline, keep, _compose_sink,
                            record_budget=False,
                        )
                    finally:
                        _absorb_last_search_kernel_fields(rt_diag)
                    if boot is None:
                        _KERNEL_STATS["fell_back"] += 1
                        _KERNEL_STATS[f"declined_{boot_status}"] += 1
                        rt_diag["declined"] = True
                        rt_diag["declined_reason"] = boot_status
                        _fb_s3_started = time.perf_counter()
                        try:
                            score, column = _best_column(
                                fg, view, pi_value, cfg, benefit, forbidden,
                                seed=False, incumbent=incumbent, deadline=deadline, model=model,
                                keep_roots=keep, _arrival_cost_offset=arr_offset, _rt_sink_hook=_compose_sink,
                                level=lv,
                            )
                        finally:
                            rt_diag["fallback_s"] += time.perf_counter() - _fb_s3_started
                        if column is not None and (incumbent is None or score > incumbent[0] + _SCORE_EPS):
                            incumbent = score, column
                    elif boot.incumbent is not None:
                        incumbent = boot.incumbent

        entry_rc = -math.inf if incumbent is None else float(incumbent[0])
        entry_rc_active = entry_rc
        best_final = incumbent
        _reset_last_search_kernel_fields()
        try:
            result, outcome_status = _outbound_dag(
                outbound, arr_offset, incumbent, deadline, stage3_roots, _compose_sink, record_budget=True
            )
        finally:
            _absorb_last_search_kernel_fields(rt_diag)
        if result is not None:
            topology, _ = outbound.topology_rows
            best_final = result.incumbent
            cells_o = list(zip(topology.cell_q.tolist(), topology.cell_r.tolist()))
            decoded_paths: dict[int, tuple[Cell, ...]] = {}
            want_extra_cols = additional_columns is not None and col_limit > 1
            replay_cutoff = (
                None
                if want_extra_cols or best_final is None
                else (best_final[0] - _RECOMPUTE_EPS, best_final[1])
            )
            try:
                for dep_1, orig_lane_1, dest_lane_1, arr_1, label_idx in result.candidates:
                    if arr_1 not in valid_partners:
                        continue
                    out_path = decoded_paths.get(label_idx)
                    if out_path is None:
                        out_path = tuple(cells_o[idx] for idx in result.paths[label_idx])
                        decoded_paths[label_idx] = out_path
                    replayed = _compose_sink(
                        replay_cutoff,
                        dep_1,
                        None if orig_lane_1 < 0 else orig_lane_1,
                        None if dest_lane_1 < 0 else dest_lane_1,
                        arr_1,
                        out_path,
                        record_sink=True,
                    )
                    if (
                        not want_extra_cols
                        and replayed is not None
                        and (
                            best_final is None
                            or replayed[0] > best_final[0] + _SCORE_EPS
                            or (
                                abs(replayed[0] - best_final[0]) <= _SCORE_EPS
                                and _column_sort_key(replayed[1]) < _column_sort_key(best_final[1])
                            )
                        )
                    ):
                        best_final = replayed
                        replay_cutoff = (best_final[0] - _RECOMPUTE_EPS, best_final[1])
            except PricingTimeout:
                rt_diag["status"] = "CANCELLED"
                raise

        rt_diag["compiled_s"] += max(
            0.0,
            (time.perf_counter() - _compiled_started)
            - (rt_diag["fallback_s"] - _fb_before_main),
        )
        _compiled_started = None
        if result is None:
            _KERNEL_STATS["fell_back"] += 1
            _KERNEL_STATS[f"declined_{outcome_status}"] += 1
            rt_diag["declined"] = True
            rt_diag["declined_reason"] = outcome_status
            _fb_started = time.perf_counter()
            try:
                _rc_fb, _col_fb = _best_column(
                    fg,
                    view,
                    pi_value,
                    cfg,
                    benefit,
                    forbidden,
                    seed=seed,
                    incumbent=incumbent,
                    deadline=deadline,
                    model=model,
                    keep_roots=stage3_roots,
                    additional_columns=additional_columns,
                    column_limit=col_limit,
                    _arrival_cost_offset=arr_offset,
                    _rt_sink_hook=_compose_sink,
                    level=lv,
                )
                if _col_fb is not None and (
                    best_final is None or _rc_fb > best_final[0] + _SCORE_EPS
                ):
                    best_final = (_rc_fb, _col_fb)
            finally:
                rt_diag["fallback_s"] += time.perf_counter() - _fb_started

        if recorded_rt_candidates:
            recorded_rt_candidates.sort(key=lambda item: (-item[0], _column_sort_key(item[1])))
            for rc, col, _ in recorded_rt_candidates:
                if best_final is None:
                    best_final = (rc, col)
                    continue
                b_rc, b_col = best_final
                if rc > b_rc + _SCORE_EPS or (
                    abs(rc - b_rc) <= _SCORE_EPS and _column_sort_key(col) < _column_sort_key(b_col)
                ):
                    best_final = (rc, col)
                elif rc < b_rc - _RECOMPUTE_EPS:
                    break
            if additional_columns is not None and col_limit > 1:
                seen = set() if best_final is None else {_column_sort_key(best_final[1])}
                for rc, col, air_det_s in recorded_rt_candidates:
                    if rc <= _IMPROVING_RC_TOL:
                        break
                    key = _column_sort_key(col)
                    if key in seen:
                        continue
                    seen.add(key)
                    cert_extra = _certify_round_trip(col, fg, cfg, model, air_det_s)
                    if cert_extra is None:
                        continue
                    additional_columns.append(cert_extra)
                    if len(additional_columns) >= col_limit - 1:
                        break

        if best_final is not None:
            rc_b, col_b = best_final
            if not is_certified_column(col_b, fg, model):
                col_b = certify_column(col_b, fg, cfg, model)
            else:
                record_claim_certificate(col_b, fg, cfg, col_b.claims)
            best_final = (rc_b, col_b)

        reduced_cost, column = best_final if best_final is not None else (-math.inf, None)
        if _count_flight:
            _KERNEL_STATS["priced"] += 1
        _publish_rt_diag(entry_rc, reduced_cost)
    finally:
        if not _published:
            _publish_rt_diag(
                entry_rc_active,
                -math.inf if best_final is None else float(best_final[0]),
            )
    if additional_columns is not None:
        additional_columns[:] = [
            c for c in additional_columns if c != column and c != known_column
        ]
    if column is None or (require_improving and reduced_cost <= _IMPROVING_RC_TOL):
        return reduced_cost, None
    if known_column is not None and column == known_column:
        return reduced_cost, None
    return reduced_cost, column


def price_flight(
    fg: FlightGraph,
    duals: Mapping[RowKey | tuple[Any, ...], float] | DualView,
    pi_f: float,
    cfg: SimConfig,
    params: Any,
    *,
    forbidden_rows: AbstractSet[RowKey] = _EMPTY_ROWS,
    require_improving: bool = True,
    heuristic_only: bool = False,
    known_column: Column | None = None,
    deadline: float | None = None,
    additional_columns: list[Column] | None = None,
) -> tuple[float, Column | None]:
    """Return the best positive-reduced-cost column for one flight.

    ``heuristic_only`` returns after the restricted bootstrap. Its score is a
    feasible reduced cost, NOT the subproblem optimum: it must never certify a
    global bound or absence of improving columns. The normal exact path and
    repair calls retain their existing behavior.

    ``known_column`` is a column the caller already holds -- the restricted master's current
    selection.  Its reduced cost under the current duals is a *proven achievable* score, so it
    is a valid pruning cutoff and a far better one than the shortest-path seed this function
    otherwise builds for itself.  Cutoff quality dominates every other lever in this search, so
    this is the argument to preserve when changing anything below.  Passing it never changes
    the answer, only the work: pruning against an attainable score cannot discard anything
    strictly better.  A column equal to the one supplied is reported as no column at all, so
    the caller cannot mistake what it already holds for pricing progress.

    ``forbidden_rows`` is the repair seam: touching one of those already-saturated rows makes
    an origin, visit, arrival, or final canonical column infeasible rather than merely
    expensive.  Repair also sets ``require_improving=False`` because it needs the best feasible
    trajectory even when a user-supplied benefit ``M`` is smaller than that trajectory's delay.
    The returned reduced cost is always recomputed from the canonical de-duplicated claim set.

    Parameters
    ------------
    - fg (FlightGraph): the flight's space-time graph; must have been built with ``cfg``.
    - duals (Mapping[RowKey | tuple, float] | DualView): current master-row duals.
    - pi_f (float): the flight-row dual; must be finite.
    - cfg (SimConfig): the config used to build ``fg``; a mismatch raises ``ValueError``.
    - params (Any): colgen params; supplies ``M`` (benefit), the objective, and the bootstrap.
    - forbidden_rows (AbstractSet[RowKey]): rows a returned column may not claim.
    - require_improving (bool): when True, return no column unless its reduced cost clears
      ``_IMPROVING_RC_TOL``.
    - known_column (Column | None): the caller's current column, used as a cutoff.
    - deadline (float | None): monotonic wall-clock cutoff; reaching it raises
      :class:`PricingTimeout`.

    Return
    --------
    - output (tuple[float, Column | None]): the reduced cost and the best improving column, or
      ``(reduced_cost, None)`` when none improves or the best equals ``known_column``.
    """

    if not isinstance(require_improving, bool):
        raise TypeError("require_improving must be a boolean")
    if cfg != fg._cfg:
        raise ValueError("pricing requires the SimConfig used to build the flight graph")
    if deadline is not None:
        deadline = float(deadline)
        if not math.isfinite(deadline):
            raise ValueError("pricing deadline must be finite")
    _check_deadline(deadline)
    pi_value = float(pi_f)
    if not math.isfinite(pi_value):
        raise ValueError(f"flight-row dual must be finite, got {pi_f!r}")
    view = duals if isinstance(duals, DualView) else DualView(duals, cfg)
    forbidden = forbidden_rows
    if fg.return_graph is not None:
        return _price_round_trip(
            fg,
            view,
            pi_value,
            cfg,
            params,
            forbidden=forbidden,
            require_improving=require_improving,
            heuristic_only=heuristic_only,
            known_column=known_column,
            deadline=deadline,
            additional_columns=additional_columns,
        )
    _LAST_SEARCH.pop("unproved_overlap", None)
    benefit = _benefit(params)
    # Resolved once per call and threaded down; every objective expression below
    # derives from it.  See colgen.objective.
    model = cost_model(cfg, params)
    if len(fg.levels) > 1:
        incumbent: tuple[float, Column] | None = None
        if not heuristic_only and view.max_negative_credit == 0.0:
            zero_seeds = _shortest_seed_columns(fg, cfg, deadline=deadline, model=model)
            with fg._search_cache.lock:
                seed_delay_certified = fg._search_cache.seed_delay_certified
            if zero_seeds and seed_delay_certified and zero_seeds[0].claims.isdisjoint(forbidden):
                opt_seed = zero_seeds[0]
                if view.claim_cost(opt_seed.claims) == 0.0:
                    opt_rc = model.reduced_cost(
                        benefit=benefit, cost=opt_seed.delay_s, dual_cost=0.0, pi_f=pi_value
                    )
                    if additional_columns is not None:
                        additional_columns.clear()
                    if known_column is not None and opt_seed == certify_column(
                        known_column, fg, cfg, model
                    ):
                        return opt_rc, None
                    if require_improving and opt_rc <= _IMPROVING_RC_TOL:
                        return opt_rc, None
                    return opt_rc, opt_seed
        for seed in _seed_columns_per_level(
            fg, cfg, forbidden_rows=_EMPTY_ROWS, deadline=deadline, model=model
        ):
            if seed.claims.isdisjoint(forbidden):
                seed_dual_cost = view.claim_cost(seed.claims)
                seed_rc = model.reduced_cost(
                    benefit=benefit, cost=seed.delay_s, dual_cost=seed_dual_cost, pi_f=pi_value
                )
                if incumbent is None or (
                    seed_rc > incumbent[0] + _SCORE_EPS
                    or (
                        abs(seed_rc - incumbent[0]) <= _SCORE_EPS
                        and _column_sort_key(seed) < _column_sort_key(incumbent[1])
                    )
                ):
                    incumbent = (seed_rc, seed)
            incumbent = _shifted_seed_incumbent(
                seed, fg, view, pi_value, cfg, benefit, forbidden, incumbent,
                deadline=deadline, model=model,
            )
        if known_column is not None:
            known_column = certify_column(known_column, fg, cfg, model)
        if known_column is not None and known_column.claims.isdisjoint(forbidden):
            known_rc = model.reduced_cost(
                benefit=benefit,
                cost=known_column.delay_s,
                dual_cost=view.claim_cost(known_column.claims),
                pi_f=pi_value,
            )
            if incumbent is None or known_rc > incumbent[0] + _SCORE_EPS:
                incumbent = (known_rc, known_column)
        pre_boot_rc = float("-inf") if incumbent is None else float(incumbent[0])
        _bootstrap_s = 0.0
        boot_diag = _new_search_diag()
        preparations: dict[int, dp_prepare.PricingPreparation] = {}

        def _prep_for(lv: int) -> dp_prepare.PricingPreparation:
            prep = preparations.get(lv)
            if prep is None:
                prep = dp_prepare.PricingPreparation(
                    fg, cfg, view, benefit=benefit, pi_f=pi_value, model=model,
                    forbidden_rows=forbidden, level=lv,
                )
                preparations[lv] = prep
            return prep

        def _ml_bootstrap_record() -> dict[str, Any]:
            return dict(
                bootstrap_s=_bootstrap_s,
                bootstrap_labels=boot_diag["bootstrap_goal_labels"] + boot_diag["bootstrap_dp_labels"],
                bootstrap_dp_labels=boot_diag["bootstrap_dp_labels"],
                **_goal_diag_fields(boot_diag),
            )

        def _publish_ml_bootstrap(final_val: float) -> None:
            _LAST_SEARCH.update(
                flight_id=int(fg.request.flight_id),
                entry_rc=pre_boot_rc,
                final_rc=float(final_val),
                compiled_s=boot_diag["compiled_s"],
                fallback_s=boot_diag["fallback_s"],
                declined=boot_diag["declined"],
                declined_reason=boot_diag["declined_reason"],
                n_labels=boot_diag["n_labels"],
                attempts=boot_diag["attempts"],
                turn_rejected=boot_diag["turn_rejected"],
                label_budget=boot_diag["label_budget"],
                status=boot_diag["status"],
                **_ml_bootstrap_record(),
            )
            if heuristic_only:
                _LAST_SEARCH["heuristic_only"] = True

        if params.bootstrap_roots or heuristic_only:
            _bootstrap_started = time.perf_counter()
            _boot_completed = False
            try:
                for lv in range(len(fg.levels)):
                    min_lv_cost = evaluate_cost(model, ground_s=0.0, altitude_s=level_altitude_s(cfg, lv))
                    if incumbent is not None and (
                        benefit - min_lv_cost - pi_value + view.max_negative_credit
                        < incumbent[0] - _RECOMPUTE_EPS
                    ):
                        continue
                    _lv_boot_started = time.perf_counter()
                    _fb_before_lv = boot_diag["fallback_s"]
                    try:
                        incumbent = _bootstrap_incumbent(
                            fg, view, pi_value, cfg, benefit, forbidden, model,
                            incumbent=incumbent,
                            roots=max(1, params.bootstrap_roots) if heuristic_only else params.bootstrap_roots,
                            search_single_root=heuristic_only,
                            ranking=getattr(params, "bootstrap_ranking", "score"),
                            method=params.bootstrap_method,
                            max_labels=params.bootstrap_max_labels,
                            deadline=deadline,
                            preparation=_prep_for(lv),
                            level=lv,
                            _diag=boot_diag,
                        )
                    finally:
                        boot_diag["compiled_s"] += max(
                            0.0,
                            (time.perf_counter() - _lv_boot_started)
                            - (boot_diag["fallback_s"] - _fb_before_lv),
                        )
                _boot_completed = True
            finally:
                _bootstrap_s = time.perf_counter() - _bootstrap_started
                if not _boot_completed:
                    _publish_ml_bootstrap(
                        float("-inf") if incumbent is None else float(incumbent[0])
                    )
        _bootstrap_record = _ml_bootstrap_record()
        if heuristic_only:
            _KERNEL_STATS["cheap_priced"] += 1
            reduced_cost, column = incumbent if incumbent is not None else (-math.inf, None)
            _publish_ml_bootstrap(reduced_cost)
            if (column is None or column == known_column
                    or (require_improving and reduced_cost <= _IMPROVING_RC_TOL)):
                return reduced_cost, None
            return reduced_cost, column
        entry_rc = float("-inf") if incumbent is None else float(incumbent[0])
        _compiled_s = 0.0
        _fallback_s = boot_diag["fallback_s"]
        any_declined = boot_diag["declined"]
        last_declined_reason: str | None = boot_diag["declined_reason"]
        total_labels = 0
        total_attempts = 0
        total_turn_rejected = 0
        max_label_budget = 0
        last_status: str | None = None
        extra_pool: list[tuple[float, Column]] = []
        best: tuple[float, Column] | None = incumbent
        _ml_main_published = False

        def _publish_ml_main(final_val: float) -> None:
            nonlocal _ml_main_published
            _ml_main_published = True
            _LAST_SEARCH.update(
                flight_id=int(fg.request.flight_id),
                compiled_s=_compiled_s,
                fallback_s=_fallback_s,
                declined=any_declined,
                declined_reason=last_declined_reason,
                n_labels=total_labels,
                attempts=total_attempts,
                turn_rejected=total_turn_rejected,
                label_budget=max_label_budget,
                status=last_status,
                entry_rc=entry_rc,
                final_rc=float(final_val),
                **_bootstrap_record,
            )

        try:
            for lv in range(len(fg.levels)):
                min_lv_cost = evaluate_cost(model, ground_s=0.0, altitude_s=level_altitude_s(cfg, lv))
                if best is not None and (
                    benefit - min_lv_cost - pi_value + view.max_negative_credit
                    < best[0] - _RECOMPUTE_EPS
                ):
                    continue
                lv_extras: list[Column] | None = (
                    [] if (additional_columns is not None and params.columns_per_flight > 1) else None
                )
                _LAST_SEARCH.update(
                    n_labels=0, attempts=0, turn_rejected=0, label_budget=0,
                    status=None, declined_reason=None,
                )
                _lv_compiled_started = time.perf_counter()
                try:
                    outcome = _best_column_compiled(
                        fg, view, pi_value, cfg, benefit, forbidden,
                        incumbent=best, deadline=deadline, model=model,
                        preparation=_prep_for(lv), level=lv,
                        **({"additional_columns": lv_extras, "column_limit": params.columns_per_flight}
                           if lv_extras is not None else {}),
                    )
                finally:
                    _compiled_s += time.perf_counter() - _lv_compiled_started
                    total_labels += int(_LAST_SEARCH.get("n_labels", 0))
                    total_attempts += int(_LAST_SEARCH.get("attempts", 0))
                    total_turn_rejected += int(_LAST_SEARCH.get("turn_rejected", 0))
                    max_label_budget = max(max_label_budget, int(_LAST_SEARCH.get("label_budget", 0)))
                    if _LAST_SEARCH.get("status") is not None:
                        last_status = _LAST_SEARCH.get("status")
                if isinstance(outcome, Declined):
                    any_declined = True
                    last_declined_reason = outcome.value
                    _KERNEL_STATS["fell_back"] += 1
                    _KERNEL_STATS[f"declined_{outcome.value}"] += 1
                    _fb_started = time.perf_counter()
                    try:
                        rc_lv, col_lv = _best_column(
                            fg, view, pi_value, cfg, benefit, forbidden,
                            seed=False, incumbent=best, deadline=deadline, model=model, level=lv,
                            **({"additional_columns": lv_extras, "column_limit": params.columns_per_flight}
                               if lv_extras is not None else {}),
                        )
                    finally:
                        _fallback_s += time.perf_counter() - _fb_started
                else:
                    rc_lv, col_lv = outcome
                if col_lv is not None and (
                    best is None
                    or rc_lv > best[0] + _SCORE_EPS
                    or (
                        abs(rc_lv - best[0]) <= _SCORE_EPS
                        and _column_sort_key(col_lv) < _column_sort_key(best[1])
                    )
                ):
                    if best is not None and lv_extras is not None and best[0] > _IMPROVING_RC_TOL:
                        extra_pool.append(best)
                    best = (rc_lv, col_lv)
                if lv_extras:
                    for extra in lv_extras:
                        extra_rc = model.reduced_cost(
                            benefit=benefit,
                            cost=extra.delay_s,
                            dual_cost=view.claim_cost(extra.claims),
                            pi_f=pi_value,
                        )
                        extra_pool.append((extra_rc, extra))
            _KERNEL_STATS["priced"] += 1
            reduced_cost, column = best if best is not None else (-math.inf, None)
            _publish_ml_main(reduced_cost)
        finally:
            if not _ml_main_published:
                _publish_ml_main(-math.inf if best is None else float(best[0]))
        if additional_columns is not None:
            additional_columns.clear()
            if params.columns_per_flight > 1 and extra_pool:
                extra_pool.sort(key=lambda item: (-item[0], _column_sort_key(item[1])))
                seen = set()
                if column is not None:
                    seen.add(_column_sort_key(column))
                if known_column is not None:
                    seen.add(_column_sort_key(known_column))
                for rc_e, col_e in extra_pool:
                    if rc_e <= _IMPROVING_RC_TOL:
                        break
                    key_e = _column_sort_key(col_e)
                    if key_e in seen:
                        continue
                    seen.add(key_e)
                    additional_columns.append(col_e)
                    if len(additional_columns) >= params.columns_per_flight - 1:
                        break
        if column is None or (require_improving and reduced_cost <= _IMPROVING_RC_TOL):
            return reduced_cost, None
        if known_column is not None and column == known_column:
            return reduced_cost, None
        return reduced_cost, column
    incumbent: tuple[float, Column] | None = None
    try:
        seed = seed_column(fg, cfg, deadline=deadline, model=model)
    except ValueError:
        # A deterministic shortest-path seed is an acceleration, not a
        # feasibility precondition.  The full DAG may still find a usable
        # path when the first geodesic fails a path-dependent wall check; a
        # truly disconnected graph simply falls through to ``None`` below.
        seed = None
    if seed is not None:
        if seed.claims.isdisjoint(forbidden):
            seed_dual_cost = view.claim_cost(seed.claims)
            seed_rc = model.reduced_cost(
                benefit=benefit, cost=seed.delay_s, dual_cost=seed_dual_cost, pi_f=pi_value
            )
            incumbent = seed_rc, seed
            # The seed is the globally minimum-delay column.  If it remains
            # feasible and pays no row price, non-negative duals and additional
            # exclusions can only make every alternative weakly worse.  This
            # locality check matters at batch scale: a dual or saturated row on the
            # other side of the region must not trigger this flight's full DAG.
            # Tiny negative backend-tolerance duals deliberately disable the
            # shortcut because another route could collect their credit.
            with fg._search_cache.lock:
                seed_delay_certified = fg._search_cache.seed_delay_certified
            if (
                seed_delay_certified
                and seed_dual_cost == 0.0
                and view.max_negative_credit == 0.0
            ):
                if require_improving and seed_rc <= _IMPROVING_RC_TOL:
                    return seed_rc, None
                return seed_rc, seed
        incumbent = _shifted_seed_incumbent(
            seed,
            fg,
            view,
            pi_value,
            cfg,
            benefit,
            forbidden,
            incumbent,
            deadline=deadline,
            model=model,
        )
    # Fold in the caller's existing column, after the seed work so it can only tighten.
    # Its claims are re-checked against the exclusion set because the repair path may have
    # saturated a row the column occupies since it was filed.
    if known_column is not None:
        known_column = certify_column(known_column, fg, cfg, model)
    if known_column is not None and known_column.claims.isdisjoint(forbidden):
        known_rc = model.reduced_cost(
            benefit=benefit,
            cost=known_column.delay_s,
            dual_cost=view.claim_cost(known_column.claims),
            pi_f=pi_value,
        )
        if incumbent is None or known_rc > incumbent[0] + _SCORE_EPS:
            incumbent = (known_rc, known_column)
    # Everything folded in above is a column the master already holds, so LP optimality caps
    # its reduced cost at 0 and the search would enter with no usable cutoff at all.  The
    # bootstrap is the only way to a positive one -- see `_bootstrap_incumbent`.
    #
    # HERE, in the shared caller, and deliberately not inside the two searches.  `incumbent`
    # is computed once and handed to `_best_column_compiled` and to the `_best_column`
    # fallback below as the same object, so a bootstrap at this seam reaches BOTH by
    # construction: whichever one runs explores the space the other would have.  Putting it
    # in two bodies is how they drift, and the `Declined` contract -- that the compiled
    # search explored exactly what the reference would -- is what would drift first.
    _bootstrap_s = 0.0
    _bootstrap_labels = 0
    _bootstrap_goal_labels = 0
    _bootstrap_goal_s = 0.0
    _bootstrap_dp_labels = 0
    preparation = dp_prepare.PricingPreparation(
        fg, cfg, view, benefit=benefit, pi_f=pi_value, model=model, forbidden_rows=forbidden
    )
    if params.bootstrap_roots or heuristic_only:
        _bootstrap_started = time.perf_counter()
        _boot_1l_ok = False
        try:
            incumbent = _bootstrap_incumbent(
                fg,
                view,
                pi_value,
                cfg,
                benefit,
                forbidden,
                model,
                incumbent=incumbent,
                roots=max(1, params.bootstrap_roots) if heuristic_only else params.bootstrap_roots,
                search_single_root=heuristic_only,
                ranking=getattr(params, "bootstrap_ranking", "score"),
                method=params.bootstrap_method,
                max_labels=params.bootstrap_max_labels,
                deadline=deadline,
                preparation=preparation,
            )
            _boot_1l_ok = True
        finally:
            _bootstrap_s = time.perf_counter() - _bootstrap_started
            # Snapshot NOW: `_bootstrap_incumbent` runs its own restricted
            # `_best_column_compiled`, which writes `_LAST_SEARCH`, and the main search below
            # overwrites it. Read late and this reports the main search's labels twice.
            _bootstrap_goal_labels = int(_LAST_SEARCH.get("bootstrap_goal_labels", 0))
            _bootstrap_goal_s = float(_LAST_SEARCH.get("bootstrap_goal_s", 0.0))
            _bootstrap_dp_labels = int(_LAST_SEARCH.get("bootstrap_dp_labels", 0))
            _bootstrap_labels = _bootstrap_goal_labels + _bootstrap_dp_labels
            if not _boot_1l_ok:
                _LAST_SEARCH.update(
                    bootstrap_s=_bootstrap_s,
                    bootstrap_labels=_bootstrap_labels,
                    bootstrap_goal_labels=_bootstrap_goal_labels,
                    bootstrap_goal_s=_bootstrap_goal_s,
                    bootstrap_dp_labels=_bootstrap_dp_labels,
                )
    _bootstrap_record = dict(
        bootstrap_s=_bootstrap_s, bootstrap_labels=_bootstrap_labels,
        bootstrap_goal_labels=_bootstrap_goal_labels, bootstrap_goal_s=_bootstrap_goal_s,
        bootstrap_dp_labels=_bootstrap_dp_labels,
    )
    if heuristic_only:
        _KERNEL_STATS["cheap_priced"] += 1
        reduced_cost, column = incumbent if incumbent is not None else (-math.inf, None)
        _LAST_SEARCH.update(heuristic_only=True, **_bootstrap_record, final_rc=float(reduced_cost))
        if (column is None or column == known_column
                or (require_improving and reduced_cost <= _IMPROVING_RC_TOL)):
            return reduced_cost, None
        return reduced_cost, column
    # The compiled search first, the reference when it cannot prove it ran to completion.
    # `forbidden_rows` deliberately does NOT force the fallback: repair is O(flights) inside
    # the greedy, so a Python round trip per repair would be a scaling cliff at thousands of
    # flights, and the exclusion set is a bitset over dense row ids inside the kernel.
    _reset_last_search_kernel_fields()
    _compiled_started = time.perf_counter()
    _LAST_SEARCH["fallback_s"] = 0.0
    _LAST_SEARCH["declined"] = False
    outcome = None
    try:
        outcome = _best_column_compiled(
            fg,
            view,
            pi_value,
            cfg,
            benefit,
            forbidden,
            incumbent=incumbent,
            deadline=deadline,
            model=model,
            preparation=preparation,
            **({"additional_columns": additional_columns, "column_limit": params.columns_per_flight}
                if additional_columns is not None else {}),
        )
    finally:
        # Split here rather than timing the whole call, because on a flight that DECLINES the
        # two halves want opposite fixes and a combined number cannot tell them apart: most of a
        # declining straggler's wall is the pure-Python fallback, not the compiled ladder that
        # triggered it, and raising the label ceiling attacks only the smaller half. Both are
        # written unconditionally so a flight that never fell back still reports `fallback_s = 0.0`
        # rather than a missing key.
        _LAST_SEARCH["compiled_s"] = time.perf_counter() - _compiled_started
        # The bootstrap is a SEPARATE `_best_column_compiled` call at the seam above, so it is not
        # inside `compiled_s`; timed on its own so a straggler's bootstrap wall is not lost between
        # the two fields.
        _LAST_SEARCH.update(_bootstrap_record)
        # What the main search actually ENTERS with, which is the number that separates the two
        # explanations for an expensive flight: a cutoff at or near the final reduced cost means
        # the cutoff was fine and the labels went somewhere else. `-inf` is no incumbent at all,
        # the worst case for pruning, and LP optimality pins this at 0 without a bootstrap.
        _LAST_SEARCH["entry_rc"] = (
            float("-inf") if incumbent is None else float(incumbent[0])
        )
    _LAST_SEARCH["declined"] = isinstance(outcome, Declined)
    _KERNEL_STATS["priced"] += 1
    if isinstance(outcome, Declined):
        _KERNEL_STATS["fell_back"] += 1
        _LAST_SEARCH["declined_reason"] = outcome.value
        # The reason, not just the count.  `fell_back` alone cannot be acted on -- "install
        # numba" and "a partial expansion saturated on real data" are opposite responses --
        # and this is the only place both are in scope.  `solver.py` sums these into
        # `planner_stats.json`, so an archived run can say WHICH.
        _KERNEL_STATS[f"declined_{outcome.value}"] += 1
        # The ORIGINAL incumbent, deliberately, not whatever the abandoned compiled attempt
        # managed to certify first.  Warm-starting the fallback would be optimality-safe --
        # pruning against an achievable score never discards anything strictly better -- but
        # it is not parity-safe: a stronger cutoff explores less than the reference did and
        # can return a different, equally optimal column.  The fallback exists to reproduce
        # the oracle, and it is rare enough that its speed is not the thing to optimize.
        _fallback_started = time.perf_counter()
        # `finally`, because `_best_column` RAISES `PricingTimeout` when it reaches the
        # deadline -- and `_price_one` deliberately still ships the record for a timed-out
        # flight, since that is the most interesting row in a straggler hunt. Recording only
        # on the success path leaves `fallback_s = 0.0` on exactly the flights where the
        # fallback consumed the rest of the task, which is the misattribution this split
        # exists to prevent.
        try:
            reduced_cost, column = _best_column(
                fg,
                view,
                pi_value,
                cfg,
                benefit,
                forbidden,
                seed=False,
                incumbent=incumbent,
                deadline=deadline,
                model=model,
                **({"additional_columns": additional_columns, "column_limit": params.columns_per_flight}
                    if additional_columns is not None else {}),
            )
        finally:
            _LAST_SEARCH["fallback_s"] = time.perf_counter() - _fallback_started
    else:
        reduced_cost, column = outcome
    # Paired with `entry_rc` above, and the pair is the point: `final_rc - entry_rc` is how
    # much of the answer the cutoff did NOT already know. Near zero means the bootstrap
    # handed the search a bound worth having and the labels went elsewhere; a large gap
    # means the search discovered the answer itself and the cutoff was doing nothing.
    _LAST_SEARCH["final_rc"] = float(reduced_cost)
    if additional_columns is not None:
        additional_columns[:] = [c for c in additional_columns
                                 if c != column and c != known_column]

    if column is None or (require_improving and reduced_cost <= _IMPROVING_RC_TOL):
        return reduced_cost, None
    if known_column is not None and column == known_column:
        # The best column IS the one the caller already holds.  Reporting it would let a
        # column the master already owns read as pricing progress and keep column
        # generation iterating on nothing.
        return reduced_cost, None
    return reduced_cost, column


def seed_column(
    fg: FlightGraph,
    cfg: SimConfig,
    *,
    forbidden_rows: AbstractSet[RowKey] = _EMPTY_ROWS,
    deadline: float | None = None,
    model: CostModel = DELAY_MODEL,
) -> Column:
    """Return a deterministic, dual-free shortest-delay feasible seed.

    Only the nominal departure is considered when unblocked; when ``forbidden_rows`` blocks the
    shortest nominal path or origin, the search widens to a wall-free detour or later departure.
    With zero row prices the DAG minimizes ground hold, lateral hops, and endpoint fold/snap legs;
    shortest paths never exercise the short-revisit restriction, so this is the plan's
    unconstrained shortest-path seed while retaining the canonical wall and detour gates.

    Parameters
    ------------
    - fg (FlightGraph): the flight's space-time graph; must have been built with ``cfg``.
    - cfg (SimConfig): the config used to build ``fg``; a mismatch raises ``ValueError``.
    - forbidden_rows (AbstractSet[RowKey]): rows the seed may not claim; empty by default.
    - deadline (float | None): monotonic wall-clock cutoff; reaching it raises
      :class:`PricingTimeout`.
    - model (CostModel): objective the seed's delay is scored under (the cache is keyed on it).

    Return
    --------
    - output (Column): the seed column; raises ``ValueError`` when the flight has no feasible
      seed.
    """

    if cfg != fg._cfg:
        raise ValueError("seeding requires the SimConfig used to build the flight graph")
    if deadline is not None:
        deadline = float(deadline)
        if not math.isfinite(deadline):
            raise ValueError("seed deadline must be finite")
    _check_deadline(deadline)
    forbidden_key = frozenset(forbidden_rows)
    with fg._search_cache.lock:
        if not forbidden_key:
            if (
                fg._search_cache.seed_search_complete
                and fg._search_cache.seed_model == model
            ):
                cached = fg._search_cache.seed_columns or ()
                if cached:
                    return cached[0]
                raise ValueError(f"flight {fg.request.flight_id} has no feasible seed column")
        else:
            hit = fg._search_cache.seed_by_forbidden.get((model, forbidden_key))
            if hit is not None and len(hit) >= 3 and hit[2]:
                fg._search_cache.seed_by_forbidden.move_to_end((model, forbidden_key))
                if hit[0]:
                    return hit[0][0]
                raise ValueError(f"flight {fg.request.flight_id} has no feasible seed column")

    direct, direct_certified = _shortest_seed_with_certificate(
        fg, cfg, forbidden_rows=forbidden_key, deadline=deadline, model=model
    )
    if direct is not None and direct_certified:
        if not forbidden_key:
            with fg._search_cache.lock:
                fg._search_cache.seed_search_complete = True
        return direct

    view = DualView({}, cfg)
    best_nom: tuple[float, Column] | None = (-direct.delay_s, direct) if direct is not None else None
    column: Column | None = direct
    if fg.return_graph is None:
        nonneg_delay = model.ground_weight >= 0.0 and model.air_weight >= 0.0
        for lv in range(len(fg.levels)):
            if best_nom is not None and nonneg_delay and (
                evaluate_cost(model, ground_s=0.0, altitude_s=level_altitude_s(cfg, lv))
                > -best_nom[0] + _RECOMPUTE_EPS
            ):
                continue
            score_lv, col_lv = _best_column(
                fg,
                view,
                0.0,
                cfg,
                benefit=0.0,
                forbidden_rows=forbidden_key,
                seed=True,
                incumbent=best_nom,
                deadline=deadline,
                model=model,
                level=lv,
            )
            if col_lv is not None and (
                best_nom is None
                or score_lv > best_nom[0] + _SCORE_EPS
                or (
                    abs(score_lv - best_nom[0]) <= _SCORE_EPS
                    and _column_sort_key(col_lv) < _column_sort_key(best_nom[1])
                )
            ):
                best_nom = (score_lv, col_lv)
        column = None if best_nom is None else best_nom[1]
    else:
        _score, col_rt = _price_round_trip(
            fg,
            view,
            0.0,
            cfg,
            None,
            forbidden=forbidden_key,
            require_improving=False,
            deadline=deadline,
            seed=True,
            model=model,
            _use_seed=False,
            _benefit_override=0.0,
            _seed_incumbent=best_nom,
        )
        if col_rt is not None:
            column = col_rt
    if column is None and forbidden_key:
        # Guard `_use_seed=False` so a nominal-blocked flight searches later departures without
        # calling back into `seed_column`.
        column = find_feasible_column(
            fg, cfg, forbidden_rows=forbidden_key, deadline=deadline, model=model, _use_seed=False
        )
    with fg._search_cache.lock:
        _store_cached_seed(
            fg._search_cache,
            model,
            forbidden_key,
            () if column is None else (column,),
            bool(direct_certified and column == direct),
            search_complete=True,
        )
    if column is None:
        raise ValueError(f"flight {fg.request.flight_id} has no feasible seed column")
    return column


__all__ = [
    "DualView",
    "PricingTimeout",
    "find_feasible_column",
    "price_flight",
    "seed_column",
]
