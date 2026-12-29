"""Spatial distinctness filtering for multi-route Zeta* pricing."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

from ..hexgrid import hex_distance
from .model import Cell, Route, SearchSettings
from .price_floor import PriceSnap


def corners_spatial_key(cell_path: Sequence[Cell]) -> tuple[Cell, ...]:
    """Reduce a cell waypoint sequence by dropping forward-collinear interior knots.

    Parameters
    ------------
    - cell_path (Sequence[Cell]): ordered 2D hex waypoint cells along a trajectory.

    Return
    --------
    - output (tuple[Cell, ...]): corner-only waypoint tuple invariant to collinear splits.
    """
    corners: list[Cell] = []
    for point in cell_path:
        while len(corners) >= 2:
            first, last = corners[-2], corners[-1]
            u0, u1 = last[0] - first[0], last[1] - first[1]
            v0, v1 = point[0] - last[0], point[1] - last[1]
            if u0 * v1 != u1 * v0 or u0 * v0 + u1 * v1 <= 0:
                break
            corners.pop()
        corners.append(point)
    return tuple(corners)


def route_spatial_key(route: Route) -> tuple[object, ...]:
    """Reduce a route's waypoint sequence by dropping forward-collinear interior knots.

    Parameters
    ------------
    - route (Route): candidate route whose flight level and waypoints define the trajectory.

    Return
    --------
    - output (tuple[object, ...]): ``(level, *corners)`` invariant to collinear splits.
    """
    return (route.level, *corners_spatial_key(route.cell_path))


def route_interior_cells(route: Route) -> frozenset[tuple[int, int, int]]:
    """Extract interior 3D hex cells claimed by a route, excluding endpoint neighborhoods.

    Parameters
    ------------
    - route (Route): canonical route whose ``claims`` and ``cell_path`` are populated.

    Return
    --------
    - output (frozenset[tuple[int, int, int]]): interior ``(q, r, level)`` cells for Jaccard overlap checks.
    """
    lv = int(route.level)
    all_qr = frozenset(
        (row[1], row[2]) for row in route.claims if row[0] == "cell" and row[3] == lv
    )
    if not all_qr:
        base = frozenset(route.cell_path[1:-1]) or frozenset(route.cell_path)
        return frozenset((q, r, lv) for q, r in base)
    o_cell = route.cell_path[0]
    d_cell = route.cell_path[-1]
    interior = frozenset(
        cell
        for cell in all_qr
        if hex_distance(cell, o_cell) > 1 and hex_distance(cell, d_cell) > 1
    )
    if interior:
        return frozenset((q, r, lv) for q, r in interior)
    if len(route.cell_path) > 2:
        return frozenset((q, r, lv) for q, r in route.cell_path[1:-1])
    stripped = all_qr - {o_cell, d_cell}
    chosen = stripped if stripped else all_qr
    return frozenset((q, r, lv) for q, r in chosen)


@dataclass(frozen=True, slots=True)
class _PoolEntry:
    """One spatially distinct improving route retained during Zeta* pricing.

    Attributes
    ------------
    - exact_cost (float): full-price priced route cost ``physical_cost + exact_dual_cost``.
    - snapped_cost (float): search-space priced route cost (equals ``exact_cost`` without snap).
    - route (Route): canonical route.
    - spatial_key (tuple[Cell, ...]): forward-collinear-reduced corner signature.
    - interior_cells (frozenset[Cell]): interior 2D cell set for overlap filtering.
    """

    exact_cost: float
    snapped_cost: float
    route: Route
    spatial_key: tuple[object, ...]
    interior_cells: frozenset[tuple[int, int, int]]


def _entry_sort_key(entry: _PoolEntry) -> tuple[object, ...]:
    """Order entries deterministically from lowest exact priced cost upward."""
    return (
        entry.exact_cost,
        entry.snapped_cost,
        entry.route.departure_step,
        -1 if entry.route.origin_lane_idx is None else entry.route.origin_lane_idx,
        -1 if entry.route.dest_lane_idx is None else entry.route.dest_lane_idx,
        entry.route.cell_path,
        entry.route.level,
    )


class SpatiallyDistinctPool:
    """Bounded set of up to ``max_routes`` spatially distinct improving routes.

    Attributes
    ------------
    - max_routes (int): maximum number of distinct routes retained.
    - max_overlap (float): maximum allowed interior-cell Jaccard similarity in ``(0, 1]``.
    """

    def __init__(self, max_routes: int, max_overlap: float) -> None:
        """Initialize an empty pool bounded by count and interior spatial overlap.

        Parameters
        ------------
        - max_routes (int): positive route limit.
        - max_overlap (float): maximum allowed interior Jaccard similarity in ``(0, 1]``.

        Return
        --------
        - output (None): initializes the entry list.
        """
        self.max_routes = int(max_routes)
        self.max_overlap = float(max_overlap)
        self._entries: list[_PoolEntry] = []

    def __len__(self) -> int:
        """Return the number of distinct corridors currently held in the pool."""
        return len(self._entries)

    @property
    def routes(self) -> tuple[Route, ...]:
        """Return retained routes sorted by ascending exact priced cost."""
        return tuple(entry.route for entry in self._entries)

    def kth_exact_cost(self) -> float:
        """Return the worst exact cost in the pool once ``max_routes`` entries are held."""
        if len(self._entries) < self.max_routes:
            return math.inf
        return max(entry.exact_cost for entry in self._entries)

    def _conflicts(self, skey: tuple[Cell, ...], icells: frozenset[Cell], entry: _PoolEntry) -> bool:
        """Return True when ``(skey, icells)`` shares corners or exceeds ``max_overlap`` with ``entry``."""
        if entry.spatial_key == skey:
            return True
        union_size = len(icells | entry.interior_cells)
        if union_size == 0:
            return True
        return len(icells & entry.interior_cells) / union_size > self.max_overlap

    def try_add(self, exact_cost: float, snapped_cost: float, route: Route) -> bool:
        """Attempt to insert or upgrade a distinct spatial corridor in the pool.

        Parameters
        ------------
        - exact_cost (float): full-price priced route cost.
        - snapped_cost (float): snapped search-space priced route cost.
        - route (Route): canonical improving route to consider.

        Return
        --------
        - output (bool): True if the pool accepted or upgraded an entry with ``route``.
        """
        skey = route_spatial_key(route)
        icells = route_interior_cells(route)
        candidate = _PoolEntry(exact_cost, snapped_cost, route, skey, icells)
        conflicts = [
            idx for idx, entry in enumerate(self._entries) if self._conflicts(skey, icells, entry)
        ]
        if conflicts:
            if any(self._entries[idx].route == route for idx in conflicts):
                return False
            if all(
                exact_cost < self._entries[idx].exact_cost - 1e-12
                or (
                    abs(exact_cost - self._entries[idx].exact_cost) <= 1e-12
                    and _entry_sort_key(candidate) < _entry_sort_key(self._entries[idx])
                )
                for idx in conflicts
            ):
                for idx in reversed(conflicts):
                    self._entries.pop(idx)
                self._entries.append(candidate)
                self._entries.sort(key=_entry_sort_key)
                if len(self._entries) > self.max_routes:
                    self._entries.pop()
                return True
            return False
        self._entries.append(candidate)
        self._entries.sort(key=_entry_sort_key)
        if len(self._entries) > self.max_routes:
            removed = self._entries.pop()
            return removed is not candidate
        return True

    def extras_excluding(self, primary: Route | None) -> tuple[Route, ...]:
        """Return up to ``max_routes - 1`` routes distinct from and non-overlapping with ``primary``."""
        if primary is None:
            return self.routes[: self.max_routes]
        p_skey = route_spatial_key(primary)
        p_icells = route_interior_cells(primary)
        limit = max(0, self.max_routes - 1)
        extras: list[Route] = []
        for entry in self._entries:
            if entry.route == primary or self._conflicts(p_skey, p_icells, entry):
                continue
            extras.append(entry.route)
            if len(extras) >= limit:
                break
        return tuple(extras)


def multi_route_pool_eligible(
    exact_value: float,
    physical_cost: float,
    exact_dual_cost: float,
    settings: SearchSettings,
    *,
    early_return: bool,
) -> bool:
    """Decide whether a candidate route may enter ``SpatiallyDistinctPool``.

    Parameters
    ------------
    - exact_value (float): full-price route total ``physical_cost + exact_dual_cost``.
    - physical_cost (float): canonical route physical delay cost.
    - exact_dual_cost (float): full-price reservation dual charge.
    - settings (SearchSettings): search target, epsilon, and optional improvement guard.
    - early_return (bool): whether target-driven early return is enabled.

    Return
    --------
    - output (bool): True when the route satisfies pool admission rules.
    """
    if early_return:
        return (
            (settings.target_cost or 0.0) - exact_value > settings.epsilon
            and settings.accepts(physical_cost, exact_dual_cost)
        )
    if settings.target_cost is not None:
        return settings.target_cost - exact_value > settings.epsilon
    return True


def multi_route_snapped_cutoff(
    pool: SpatiallyDistinctPool,
    best: float,
    snap: PriceSnap | None = None,
) -> float:
    """Compute an admissible search-space cutoff once ``pool`` holds ``max_routes`` routes.

    Parameters
    ------------
    - pool (SpatiallyDistinctPool): populated pool of distinct candidate corridors.
    - best (float): best snapped-space route cost discovered so far.
    - snap (PriceSnap | None): optional withheld-price summary for exact-to-snapped conversion.

    Return
    --------
    - output (float): search-space upper limit below which no better primary or pool route exists.
    """
    if len(pool) < pool.max_routes:
        return math.inf
    kth = pool.kth_exact_cost()
    if not math.isfinite(kth):
        return math.inf
    neg_mass = 0.0 if snap is None else snap.negative_mass
    scale = 0.0 if snap is None else snap.scale
    guard = max(1e-11, 16.0 * math.ulp(abs(kth) + scale + abs(neg_mass)))
    cutoff = kth + guard
    if neg_mass < 0.0:
        cutoff = math.nextafter(cutoff - neg_mass, math.inf)
    return max(best, cutoff)
