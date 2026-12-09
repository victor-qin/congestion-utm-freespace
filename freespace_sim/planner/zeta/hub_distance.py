"""Compute price-independent remaining distances on the flight's static waypoint graph."""

from __future__ import annotations

import heapq
import math
import time
from typing import TYPE_CHECKING

from .lattice_bound import LatticeDistanceBound

if TYPE_CHECKING:
    from .search import Cell, ZetaGraph

UNITS = 1_000_000


def reverse_distances(
    graph: ZetaGraph, goal: Cell, deadline: float | None
) -> dict[Cell, int] | None:
    """
    Minimize the sum of downward-rounded leg lengths over a superset of legal continuations.

    Parameters
    ------------
    - graph (ZetaGraph): finite allowed cells, pitch and directed translation offsets.
    - goal (Cell): destination waypoint for this endpoint context.
    - deadline (float | None): monotonic pricing deadline.

    Return
    --------
    - distances (dict | None): completed reachable-cell distances in micrometres, or None on timeout.
    """
    if goal not in graph.cells:
        return {}
    numerator, denominator = graph.pitch.as_integer_ratio()
    square_scale = (numerator * UNITS) ** 2
    offsets = [
        (q, r, math.isqrt((q * q + q * r + r * r) * square_scale) // denominator)
        for q, r in graph._offsets
    ]
    distances = {goal: 0}
    queue = [(0, goal)]
    popped = 0
    while queue:
        if deadline is not None and popped % 256 == 0 and time.perf_counter() >= deadline:
            return None
        length, cell = heapq.heappop(queue)
        popped += 1
        if length != distances[cell]:
            continue
        for q, r, step in offsets:
            earlier = (cell[0] - q, cell[1] - r)
            if earlier not in graph.cells:
                continue
            candidate = length + step
            if candidate < distances.get(earlier, math.inf):
                distances[earlier] = candidate
                heapq.heappush(queue, (candidate, earlier))
    return distances


def prepare_dijkstra(graph: ZetaGraph, deadline: float | None = None) -> bool:
    """
    Materialize the flight corridor and precompute reverse-Dijkstra tables for its goals.

    Parameters
    ------------
    - graph (ZetaGraph): flight graph whose corridor and optional goal tables are warmed.
    - deadline (float | None): monotonic pricing deadline; partial tables are never stored.

    Return
    --------
    - complete (bool): True when the corridor and all requested goal tables are ready.
    """
    if deadline is not None and time.perf_counter() >= deadline:
        return False
    _ = graph.cells
    if not graph.options.hub_distance:
        return True
    if not math.isfinite(graph.pitch) or graph.pitch <= 0.0:
        return False
    tables = getattr(graph, "_hub_distance_tables", None)
    if tables is None:
        tables = {}
    for goal in sorted({goal for _, goal in graph.destinations}):
        if goal in tables:
            continue
        table = reverse_distances(graph, goal, deadline)
        if table is None:
            if tables and not hasattr(graph, "_hub_distance_tables"):
                graph._hub_distance_tables = tables
            return False
        tables[goal] = table
    graph._hub_distance_tables = tables
    return True


class HubDistanceBound(LatticeDistanceBound):
    """
    Combine the existing guarded lattice estimate with a static distance-to-goal table.

    Attributes
    ------------
    - tables (dict): raw distances cached on this graph across calls with changing LP prices.
    - deadline (float | None): deadline of this pricing call.
    """

    def __init__(self, graph: ZetaGraph, correction_m: float, deadline: float | None) -> None:
        """Bind shared static distances to this call's deadline and numerical guard."""
        super().__init__(graph, correction_m)
        if not hasattr(graph, "_hub_distance_tables"):
            graph._hub_distance_tables = {}
        self.tables = graph._hub_distance_tables
        self.deadline = deadline
        self.interrupted = False

    def remaining(self, source: Cell, goal: Cell) -> float:
        """
        Return the larger guarded estimate, falling back on absent cells or interrupted builds.

        Parameters
        ------------
        - source (Cell): current prefix endpoint cell.
        - goal (Cell): destination lane cell for this endpoint context.

        Return
        --------
        - remaining_m (float): guarded lower bound on remaining cruise metres.
        """
        old = super().remaining(source, goal)
        if self.interrupted:
            return old
        if goal not in self.tables:
            table = reverse_distances(self.graph, goal, self.deadline)
            if table is None:
                self.interrupted = True
                return old
            self.tables[goal] = table
        length = self.tables[goal].get(source)
        if length is None:
            return old
        raw = math.nextafter(length / UNITS, -math.inf)
        return max(old, math.nextafter(raw - self.correction_m, -math.inf))
