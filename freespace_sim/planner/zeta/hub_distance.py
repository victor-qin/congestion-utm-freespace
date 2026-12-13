"""Compute price-independent remaining distances on the flight's static waypoint graph."""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING

import numpy as np
from numba import njit

from .lattice_bound import LatticeDistanceBound, hub_distance_supported

if TYPE_CHECKING:
    from .search import Cell, ZetaGraph

UNITS = 1_000_000


@njit(cache=True, nogil=True)
def _reverse_dijkstra_njit(
    goal_idx: int,
    incoming: np.ndarray,
    step_um: np.ndarray,
) -> np.ndarray:
    """
    Compute exact reverse shortest-path micrometre distances using an indexed binary min-heap.

    Parameters
    ------------
    - goal_idx (int): destination node index in ``0..n_cells-1``.
    - incoming (np.ndarray): int32 array of shape (n_cells, n_offsets) giving predecessor node indices or -1.
    - step_um (np.ndarray): int64 array of non-negative offset lengths in micrometres.

    Return
    --------
    - dist (np.ndarray): int64 shortest-path micrometre distances per cell, or -1 if unreachable.
    """
    n_cells = incoming.shape[0]
    n_edges = incoming.shape[1]
    dist = np.full(n_cells, -1, dtype=np.int64)
    pos = np.full(n_cells, -1, dtype=np.int32)
    heap = np.empty(n_cells, dtype=np.int32)

    dist[goal_idx] = 0
    heap[0] = np.int32(goal_idx)
    pos[goal_idx] = 0
    heap_size = 1

    while heap_size > 0:
        u = int(heap[0])
        heap_size -= 1
        pos[u] = -2
        if heap_size > 0:
            last = int(heap[heap_size])
            d_last = dist[last]
            idx = 0
            while True:
                left = 2 * idx + 1
                if left >= heap_size:
                    break
                right = left + 1
                best_child = left
                if right < heap_size and dist[int(heap[right])] < dist[int(heap[left])]:
                    best_child = right
                c_node = int(heap[best_child])
                if d_last <= dist[c_node]:
                    break
                heap[idx] = np.int32(c_node)
                pos[c_node] = np.int32(idx)
                idx = best_child
            heap[idx] = np.int32(last)
            pos[last] = np.int32(idx)

        d_u = dist[u]
        for k in range(n_edges):
            v = int(incoming[u, k])
            if v < 0 or pos[v] == -2:
                continue
            cand = d_u + step_um[k]
            p = int(pos[v])
            if p == -1:
                dist[v] = cand
                idx = heap_size
                heap_size += 1
                while idx > 0:
                    parent = (idx - 1) >> 1
                    p_node = int(heap[parent])
                    if dist[p_node] <= cand:
                        break
                    heap[idx] = np.int32(p_node)
                    pos[p_node] = np.int32(idx)
                    idx = parent
                heap[idx] = np.int32(v)
                pos[v] = np.int32(idx)
            elif cand < dist[v]:
                dist[v] = cand
                idx = p
                while idx > 0:
                    parent = (idx - 1) >> 1
                    p_node = int(heap[parent])
                    if dist[p_node] <= cand:
                        break
                    heap[idx] = np.int32(p_node)
                    pos[p_node] = np.int32(idx)
                    idx = parent
                heap[idx] = np.int32(v)
                pos[v] = np.int32(idx)
    return dist


_HUB_DISTANCE_WARMED: bool = False


def warm_hub_distance() -> None:
    """Trigger Numba compilation or cache load of the reverse Dijkstra kernel on a 1-cell graph."""
    global _HUB_DISTANCE_WARMED
    if _HUB_DISTANCE_WARMED:
        return
    incoming = np.full((1, 1), -1, dtype=np.int32)
    step_um = np.ones(1, dtype=np.int64)
    _reverse_dijkstra_njit(0, incoming, step_um)
    _HUB_DISTANCE_WARMED = True


def _get_reverse_graph(
    graph: ZetaGraph,
) -> tuple[tuple[Cell, ...], dict[Cell, int], np.ndarray, np.ndarray]:
    """
    Build or reuse an indexed int32 predecessor table and int64 step lengths for reverse Dijkstra.

    Parameters
    ------------
    - graph (ZetaGraph): flight graph owning finite corridor cells, pitch, and allowed offsets.

    Return
    --------
    - output (tuple): cached ``(cells_tuple, cell_to_idx, incoming, step_um)``.
    """
    cells_set = graph.cells
    cached = getattr(graph, "_hub_reverse_graph", None)
    if (
        cached is not None
        and cached[0] is cells_set
        and cached[5] == graph._offsets
        and cached[6] == graph.pitch
    ):
        return cached[1:5]

    cells_tuple = tuple(cells_set)
    n_cells = len(cells_tuple)
    cell_to_idx = {cell: idx for idx, cell in enumerate(cells_tuple)}
    numerator, denominator = graph.pitch.as_integer_ratio()
    square_scale = (numerator * UNITS) ** 2
    offsets = graph._offsets
    n_offsets = len(offsets)
    step_um = np.fromiter(
        (math.isqrt((q * q + q * r + r * r) * square_scale) // denominator for q, r in offsets),
        dtype=np.int64,
        count=n_offsets,
    )
    incoming = np.full((n_cells, n_offsets), -1, dtype=np.int32)
    if n_cells > 0 and n_offsets > 0:
        q_vals = np.fromiter((c[0] for c in cells_tuple), dtype=np.int64, count=n_cells)
        r_vals = np.fromiter((c[1] for c in cells_tuple), dtype=np.int64, count=n_cells)
        max_dq = max(abs(dq) for dq, _ in offsets)
        max_dr = max(abs(dr) for _, dr in offsets)
        q_min = int(q_vals.min()) - max_dq
        q_max = int(q_vals.max()) + max_dq
        r_min = int(r_vals.min()) - max_dr
        r_max = int(r_vals.max()) + max_dr
        q_span = q_max - q_min + 1
        r_span = r_max - r_min + 1
        if q_span * r_span <= 1_000_000:
            q_base = q_vals - q_min
            r_base = r_vals - r_min
            grid = np.full((q_span, r_span), -1, dtype=np.int32)
            grid[q_base, r_base] = np.arange(n_cells, dtype=np.int32)
            for k, (dq, dr) in enumerate(offsets):
                incoming[:, k] = grid[q_base - dq, r_base - dr]
        else:
            for idx, (cq, cr) in enumerate(cells_tuple):
                for k, (dq, dr) in enumerate(offsets):
                    nb_idx = cell_to_idx.get((cq - dq, cr - dr), -1)
                    if nb_idx >= 0:
                        incoming[idx, k] = nb_idx

    graph._hub_reverse_graph = (  # type: ignore[attr-defined]
        cells_set,
        cells_tuple,
        cell_to_idx,
        incoming,
        step_um,
        offsets,
        graph.pitch,
    )
    return cells_tuple, cell_to_idx, incoming, step_um


def reverse_distances(
    graph: ZetaGraph, goal: Cell, deadline: float | None
) -> dict[Cell, int] | None:
    """
    Minimize the sum of downward-rounded leg lengths over a superset of legal continuations.

    Checks ``deadline`` both before and after reverse-graph construction prior to launching
    the compiled Dijkstra kernel so a slow table build does not overrun the call deadline.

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
    if deadline is not None and time.perf_counter() >= deadline:
        return None
    cells_tuple, cell_to_idx, incoming, step_um = _get_reverse_graph(graph)
    if deadline is not None and time.perf_counter() >= deadline:
        return None
    goal_idx = cell_to_idx[goal]
    dist = _reverse_dijkstra_njit(goal_idx, incoming, step_um)
    reachable = np.flatnonzero(dist >= 0)
    return dict(zip((cells_tuple[i] for i in reachable.tolist()), dist[reachable].tolist()))


def prepare_dijkstra(graph: ZetaGraph, deadline: float | None = None) -> bool:
    """
    Materialize the flight corridor and precompute reverse-Dijkstra tables when supported.

    Parameters
    ------------
    - graph (ZetaGraph): flight graph whose corridor and supported goal tables are warmed.
    - deadline (float | None): monotonic pricing deadline; partial tables are never stored.

    Return
    --------
    - complete (bool): True when the corridor and all supported goal tables are ready.
    """
    if deadline is not None and time.perf_counter() >= deadline:
        return False
    _ = graph.cells
    if not graph.options.hub_distance or not hub_distance_supported(graph):
        return True
    tables = graph._hub_distance_tables
    for goal in sorted({goal for _, goal in graph.destinations}):
        if goal in tables:
            continue
        table = reverse_distances(graph, goal, deadline)
        if table is None:
            return False
        tables[goal] = table
    return True


class HubDistanceBound(LatticeDistanceBound):
    """
    Combine the guarded lattice or Euclidean baseline with a static distance-to-goal table.

    Attributes
    ------------
    - tables (dict[Cell, dict[Cell, int]]): raw distances cached on this graph across LP rounds.
    - deadline (float | None): deadline of this pricing call.
    - interrupted (bool): whether an on-demand table build hit the call deadline.
    - _remaining_cache (dict[tuple[Cell, Cell], float]): per-call guarded remaining-distance memo.
    """

    def __init__(self, graph: ZetaGraph, correction_m: float, deadline: float | None) -> None:
        """Bind shared static distances to this call's deadline and numerical guard."""
        super().__init__(graph, correction_m)
        self.tables = graph._hub_distance_tables
        self.deadline = deadline
        self.interrupted = False
        self._remaining_cache: dict[tuple[Cell, Cell], float] = {}

    def remaining(self, source: Cell, goal: Cell) -> float:
        """
        Return the larger guarded estimate, or infinity when a complete table proves unreachability.

        Parameters
        ------------
        - source (Cell): current prefix endpoint cell.
        - goal (Cell): destination lane cell for this endpoint context.

        Return
        --------
        - remaining_m (float): guarded lower bound on remaining cruise metres, or math.inf.
        """
        key = (source, goal)
        cached = self._remaining_cache.get(key)
        if cached is not None:
            return cached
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
            self._remaining_cache[key] = math.inf
            return math.inf
        raw = math.nextafter(length / UNITS, -math.inf)
        val = max(old, math.nextafter(raw - self.correction_m, -math.inf))
        self._remaining_cache[key] = val
        return val
