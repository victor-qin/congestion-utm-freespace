"""Spatial distinctness filtering for multi-route Zeta* pricing."""

from __future__ import annotations

from dataclasses import dataclass
import math

from .model import Cell, Route


def route_spatial_key(route: Route) -> tuple[Cell, ...]:
    """Reduce a route's waypoint sequence by dropping forward-collinear interior knots.

    Parameters
    ------------
    - route (Route): candidate route whose horizontal waypoints define the trajectory.

    Return
    --------
    - output (tuple[Cell, ...]): corner-only waypoint tuple invariant to collinear splits.
    """
    corners: list[Cell] = []
    for point in route.cell_path:
        while len(corners) >= 2:
            first, last = corners[-2], corners[-1]
            u0, u1 = last[0] - first[0], last[1] - first[1]
            v0, v1 = point[0] - last[0], point[1] - last[1]
            if u0 * v1 != u1 * v0 or u0 * v0 + u1 * v1 <= 0:
                break
            corners.pop()
        corners.append(point)
    return tuple(corners)


def route_interior_cells(route: Route) -> frozenset[Cell]:
    """Extract interior 2D hex cells claimed by a route, excluding endpoint neighborhoods.

    Parameters
    ------------
    - route (Route): canonical route whose ``claims`` and ``cell_path`` are populated.

    Return
    --------
    - output (frozenset[Cell]): interior 2D ``(q, r)`` cells for Jaccard overlap checks.
    """
    all_qr = frozenset((row[1], row[2]) for row in route.claims if row[0] == "cell")
    if not all_qr:
        return frozenset(route.cell_path[1:-1]) or frozenset(route.cell_path)
    o_cell = route.cell_path[0]
    d_cell = route.cell_path[-1]
    interior = frozenset(
        cell
        for cell in all_qr
        if max(abs(cell[0] - o_cell[0]), abs(cell[1] - o_cell[1])) > 1
        and max(abs(cell[0] - d_cell[0]), abs(cell[1] - d_cell[1])) > 1
    )
    if interior:
        return interior
    stripped = all_qr - {o_cell, d_cell}
    return stripped if stripped else all_qr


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
    spatial_key: tuple[Cell, ...]
    interior_cells: frozenset[Cell]


def _entry_sort_key(entry: _PoolEntry) -> tuple[object, ...]:
    """Order entries deterministically from lowest exact priced cost upward."""
    return (
        entry.exact_cost,
        entry.snapped_cost,
        entry.route.departure_step,
        -1 if entry.route.origin_lane_idx is None else entry.route.origin_lane_idx,
        -1 if entry.route.dest_lane_idx is None else entry.route.dest_lane_idx,
        entry.route.cell_path,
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
        return len(self._entries)

    @property
    def routes(self) -> tuple[Route, ...]:
        """Return retained routes sorted by ascending exact priced cost."""
        return tuple(entry.route for entry in self._entries)

    def kth_snapped_cost(self) -> float:
        """Return the tightest valid snapped cutoff once ``max_routes`` entries are held."""
        if len(self._entries) < self.max_routes:
            return math.inf
        return max(entry.snapped_cost for entry in self._entries)

    def _conflicts(self, skey: tuple[Cell, ...], icells: frozenset[Cell], entry: _PoolEntry) -> bool:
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
        if len(conflicts) > 1:
            return False
        if len(conflicts) == 1:
            idx = conflicts[0]
            existing = self._entries[idx]
            if existing.route == route:
                return False
            if exact_cost < existing.exact_cost - 1e-12 or (
                abs(exact_cost - existing.exact_cost) <= 1e-12
                and _entry_sort_key(candidate) < _entry_sort_key(existing)
            ):
                self._entries[idx] = candidate
                self._entries.sort(key=_entry_sort_key)
                return True
            return False
        self._entries.append(candidate)
        self._entries.sort(key=_entry_sort_key)
        if len(self._entries) > self.max_routes:
            removed = self._entries.pop()
            return removed is not candidate
        return True

    def extras_excluding(self, primary: Route | None) -> tuple[Route, ...]:
        """Return retained routes distinct from ``primary`` in ascending cost order."""
        if primary is None:
            return self.routes
        return tuple(entry.route for entry in self._entries if entry.route != primary)
