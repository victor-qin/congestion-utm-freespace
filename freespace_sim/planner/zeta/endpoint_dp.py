"""Reverse integer-clock Endpoint DP check and SuffixTableBound handoff for Zeta* pricing."""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence, Set as AbstractSet
from contextlib import closing
from dataclasses import dataclass, field
from fractions import Fraction
import heapq
import itertools
import math
import time
from typing import TYPE_CHECKING

import numpy as np
from numba import njit
from shapely.geometry import MultiPoint

from ...geometry import BoxSpec, CylinderSpec
from ...volumes import column_dwell_s, corridor_segment_volume, exit_radius, fold_corners_to_columns
from ..hexgrid import SQRT3, circumradius
from ..reservation_windows import terminal_claim_steps
from ..route_cost import CostModel
from ..route_domain import RowKey
from .completion_geometry import distance_error, geometry
from .geometry import _hex_polygon, volume_spatial_cells
from .leg_cache import get_footprint, get_timing
from .model import Cell, Route, SearchSettings
from .multi_route import SpatiallyDistinctPool, corners_spatial_key, multi_route_pool_eligible
from .timing import edge_end_times

if TYPE_CHECKING:
    from .search import ZetaGraph

INF: int = 1 << 60
_INF_TICKS: int = 1 << 29
DEFAULT_MAX_TABLE_STATES: int = 64_000_000
_EMPTY_FROZENSET: frozenset[RowKey] = frozenset()
_EMPTY_INT_FROZENSET: frozenset[int] = frozenset()
_EMPTY_I32: np.ndarray = np.empty(0, dtype=np.int32)
_EMPTY_I64: np.ndarray = np.empty(0, dtype=np.int64)
_EMPTY_U8: np.ndarray = np.empty(0, dtype=np.uint8)
_EMPTY_CSR: tuple[np.ndarray, np.ndarray] = (_EMPTY_I32, _EMPTY_I32)


class _DeclineEndpointDP(Exception):
    """Signal that a flight or dual vector falls outside the proved Endpoint DP envelope."""


def _require(condition: bool, reason: str) -> None:
    """Decline the optional Endpoint DP check cleanly even when Python runs with -O."""
    if not condition:
        raise _DeclineEndpointDP(reason)


def _check_deadline(deadline: float | None) -> None:
    """Stop preparation before publishing an incomplete certificate past the pricing cutoff."""
    if deadline is not None and time.perf_counter() >= deadline:
        raise TimeoutError("Endpoint DP preparation exceeded the pricing deadline")


@njit(cache=True, nogil=True)
def propagate(
    table: np.ndarray,
    active: np.ndarray,
    min_ticks_to_goal: np.ndarray,
    targets: np.ndarray,
    durations: np.ndarray,
    cost: np.ndarray,
    headings: np.ndarray,
    allowed: np.ndarray,
) -> None:
    """
    Minimize integer-clock suffix cost backward over every turn-legal outgoing link.

    Parameters
    ------------
    - table (np.ndarray): mutable int64 DP array of shape (ticks, n_cells, n_headings).
    - active (np.ndarray): mutable uint8 reachability bitmap of shape (ticks, n_cells).
    - min_ticks_to_goal (np.ndarray): int32 static reverse tick lower bound per cell.
    - targets (np.ndarray): int32 target cell index per (cell, direction), or -1 if absent.
    - durations (np.ndarray): int32 1-second tick duration per (cell, direction).
    - cost (np.ndarray): int64 quantized physical air cost per (cell, direction).
    - headings (np.ndarray): int64 incoming heading class produced by each direction.
    - allowed (np.ndarray): bool turn-legality matrix of shape (n_headings, n_directions).

    Return
    --------
    - output (None): updates table and active in place in descending tick order.
    """
    n_ticks = table.shape[0]
    n_nodes = table.shape[1]
    n_headings = table.shape[2]
    n_edges = targets.shape[1]
    for tick in range(n_ticks - 1, -1, -1):
        rem_budget = n_ticks - 1 - tick
        for node in range(n_nodes):
            if min_ticks_to_goal[node] > rem_budget:
                continue
            best = table[tick, node]
            reached = active[tick, node] != 0
            for edge in range(n_edges):
                neighbor = targets[node, edge]
                if neighbor < 0:
                    continue
                destination_tick = tick + durations[node, edge]
                if destination_tick >= n_ticks or active[destination_tick, neighbor] == 0:
                    continue
                dest_val = table[destination_tick, neighbor, headings[edge]]
                if dest_val >= INF:
                    continue
                value = dest_val + cost[node, edge]
                for heading in range(n_headings):
                    if allowed[heading, edge] and value < best[heading]:
                        best[heading] = value
                        reached = True
            if reached:
                active[tick, node] = 1


@njit(cache=True, nogil=True)
def _propagate_blocked(
    table: np.ndarray,
    active: np.ndarray,
    min_ticks_to_goal: np.ndarray,
    targets: np.ndarray,
    durations: np.ndarray,
    cost: np.ndarray,
    headings: np.ndarray,
    allowed_idx: np.ndarray,
    allowed_cnt: np.ndarray,
    blocked_idx: np.ndarray,
    blocked_ticks: np.ndarray,
) -> None:
    """
    Minimize integer-clock suffix cost backward while enforcing sparse interior forbidden ticks.

    Parameters
    ------------
    - table (np.ndarray): mutable int64 DP array of shape (ticks, n_cells, n_headings).
    - active (np.ndarray): mutable uint8 reachability bitmap of shape (ticks, n_cells).
    - min_ticks_to_goal (np.ndarray): int32 static reverse tick lower bound per cell.
    - targets (np.ndarray): int32 target cell index per (cell, direction), or -1 if absent.
    - durations (np.ndarray): int32 1-second tick duration per (cell, direction).
    - cost (np.ndarray): int64 quantized physical air cost per (cell, direction).
    - headings (np.ndarray): int64 incoming heading class produced by each direction.
    - allowed_idx (np.ndarray): int32 legal predecessor heading indices per direction.
    - allowed_cnt (np.ndarray): int32 legal predecessor heading counts per direction.
    - blocked_idx (np.ndarray): int32 row index into ``blocked_ticks`` per (cell, direction), or -1.
    - blocked_ticks (np.ndarray): uint8 matrix of shape (n_blocked_edges, ticks); nonzero blocks that tick.

    Return
    --------
    - output (None): updates table and active in place in descending tick order.
    """
    n_ticks = table.shape[0]
    n_nodes = table.shape[1]
    n_edges = targets.shape[1]
    for tick in range(n_ticks - 1, -1, -1):
        rem_budget = n_ticks - 1 - tick
        for node in range(n_nodes):
            if min_ticks_to_goal[node] > rem_budget:
                continue
            best = table[tick, node]
            reached = active[tick, node] != 0
            for edge in range(n_edges):
                neighbor = targets[node, edge]
                if neighbor < 0:
                    continue
                destination_tick = tick + durations[node, edge]
                if destination_tick >= n_ticks or active[destination_tick, neighbor] == 0:
                    continue
                b_idx = blocked_idx[node, edge]
                if b_idx >= 0 and blocked_ticks[b_idx, tick] != 0:
                    continue
                dest_val = table[destination_tick, neighbor, headings[edge]]
                if dest_val >= INF:
                    continue
                value = dest_val + cost[node, edge]
                cnt = allowed_cnt[edge]
                for k in range(cnt):
                    h = allowed_idx[edge, k]
                    if value < best[h]:
                        best[h] = value
                        reached = True
            if reached:
                active[tick, node] = 1


@njit(cache=True, nogil=True)
def _find_cell(qs: np.ndarray, rs: np.ndarray, q: int, r: int) -> int:
    """
    Binary-search lexicographically sorted axial coordinate arrays for (q, r).

    Parameters
    ------------
    - qs (np.ndarray): sorted int32 axial q coordinates.
    - rs (np.ndarray): matching int32 axial r coordinates sorted within equal q.
    - q (int): target axial q coordinate.
    - r (int): target axial r coordinate.

    Return
    --------
    - output (int): matching cell index in [0, qs.shape[0]), or -1 if absent.
    """
    lo = 0
    hi = qs.shape[0] - 1
    while lo <= hi:
        mid = (lo + hi) >> 1
        mq = int(qs[mid])
        if mq < q:
            lo = mid + 1
        elif mq > q:
            hi = mid - 1
        else:
            mr = int(rs[mid])
            if mr < r:
                lo = mid + 1
            elif mr > r:
                hi = mid - 1
            else:
                return mid
    return -1


@njit(cache=True, nogil=True)
def _prepare_dp_topology_kernel(
    qs: np.ndarray,
    rs: np.ndarray,
    in_corridor: np.ndarray,
    off_q: np.ndarray,
    off_r: np.ndarray,
    circum_r: float,
    sqrt3: float,
    corridor_segment_len_m: float,
    nominal_speed_mps: float,
    speed_hi: float,
    speed_lo: float,
    init_max_coord: float,
) -> tuple[
    int,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int,
    float,
    int,
    float,
    int,
]:
    """
    Build Endpoint DP graph arrays, canonical geometry checks, metrics, and distance-error stats in one pass.

    Parameters
    ------------
    - qs (np.ndarray): int32 axial q coordinates of sorted candidate cells.
    - rs (np.ndarray): int32 axial r coordinates of sorted candidate cells.
    - in_corridor (np.ndarray): uint8 indicator whether each cell lies inside graph.cells.
    - off_q (np.ndarray): int32 axial dq offsets indexed by offset id.
    - off_r (np.ndarray): int32 axial dr offsets indexed by offset id.
    - circum_r (float): hex circumradius in metres.
    - sqrt3 (float): math.sqrt(3.0) constant matching hexgrid.hex_center.
    - corridor_segment_len_m (float): subdivision pitch in metres.
    - nominal_speed_mps (float): nominal cruise speed in m/s.
    - speed_hi (float): upper speed factor (1.0 + speed_fraction).
    - speed_lo (float): lower speed factor (1.0 - speed_fraction).
    - init_max_coord (float): initial maximum coordinate across request endpoints and z level.

    Return
    --------
    - output (tuple): validation error code, coordinates, edge arrays, deduplicated metrics,
      discrepancy pairs, total edge count, minimum edge length, maximum subpart count,
      coordinate bound, and non-standard timing edge count.
    """
    n_cells = qs.shape[0]
    n_offsets = off_q.shape[0]
    xs = np.empty(n_cells, dtype=np.float64)
    ys = np.empty(n_cells, dtype=np.float64)
    r_sqrt3 = circum_r * sqrt3
    r_1p5 = circum_r * 1.5
    coordinate = init_max_coord
    for i in range(n_cells):
        x = r_sqrt3 * (float(qs[i]) + float(rs[i]) / 2.0)
        y = r_1p5 * float(rs[i])
        xs[i] = x
        ys[i] = y
        ax_val = abs(x)
        ay_val = abs(y)
        if ax_val > coordinate:
            coordinate = ax_val
        if ay_val > coordinate:
            coordinate = ay_val

    targets = np.full((n_cells, n_offsets), -1, dtype=np.int32)
    preds = np.full((n_cells, n_offsets), -1, dtype=np.int32)
    durations = np.zeros((n_cells, n_offsets), dtype=np.int32)
    edge_nsub = np.zeros((n_cells, n_offsets), dtype=np.int8)
    edge_tkind = np.full((n_cells, n_offsets), -1, dtype=np.int8)
    edge_len0 = np.zeros((n_cells, n_offsets), dtype=np.float64)
    edge_len1 = np.zeros((n_cells, n_offsets), dtype=np.float64)
    edge_dur0 = np.zeros((n_cells, n_offsets), dtype=np.float64)
    edge_dur1 = np.zeros((n_cells, n_offsets), dtype=np.float64)
    metric_id = np.full((n_cells, n_offsets), -1, dtype=np.int32)

    m_cap = 32
    m_cnt = 0
    m_nsub = np.empty(m_cap, dtype=np.int32)
    m_ticks = np.empty(m_cap, dtype=np.int32)
    m_len0 = np.empty(m_cap, dtype=np.float64)
    m_len1 = np.empty(m_cap, dtype=np.float64)

    d_cap = 16
    d_cnt = 0
    d_arr = np.empty((d_cap, 4), dtype=np.float64)

    first_err = 0
    total_edges = 0
    min_len_sum = 1e300
    max_nsub = 0
    n_nonstandard_timing = 0

    for source in range(n_cells):
        sx = xs[source]
        sy = ys[source]
        sq = int(qs[source])
        sr = int(rs[source])
        for j in range(n_offsets):
            end = _find_cell(qs, rs, sq + int(off_q[j]), sr + int(off_r[j]))
            if end < 0 or in_corridor[end] == 0:
                continue
            ex = xs[end]
            ey = ys[end]
            dx = ex - sx
            dy = ey - sy
            total = math.sqrt(dx * dx + dy * dy)
            nsub = int(math.ceil(total / corridor_segment_len_m))
            if nsub < 1:
                nsub = 1
            elen0 = 0.0
            elen1 = 0.0
            edur0 = 0.0
            edur1 = 0.0
            len_sum = 0.0
            sbx = sx
            sby = sy
            for k in range(1, nsub + 1):
                f0 = (k - 1) / nsub
                f1 = k / nsub
                sax = sx + f0 * dx
                say = sy + f0 * dy
                sbx = sx + f1 * dx
                sby = sy + f1 * dy
                if abs(sbx) > coordinate:
                    coordinate = abs(sbx)
                if abs(sby) > coordinate:
                    coordinate = abs(sby)
                hx = sbx - sax
                hy = sby - say
                elen = math.sqrt(hx * hx + hy * hy)
                edur = elen / nominal_speed_mps
                if edur < 1e-3:
                    edur = 1e-3
                len_sum += elen
                if k == 1:
                    elen0 = elen
                    edur0 = edur
                elif k == 2:
                    elen1 = elen
                    edur1 = edur
            if not (sbx == ex and sby == ey and math.isfinite(sbx) and math.isfinite(sby)):
                if d_cnt == d_cap:
                    new_cap = d_cap * 2
                    nd = np.empty((new_cap, 4), dtype=np.float64)
                    nd[:d_cnt, :] = d_arr
                    d_arr = nd
                    d_cap = new_cap
                d_arr[d_cnt, 0] = sbx
                d_arr[d_cnt, 1] = ex
                d_arr[d_cnt, 2] = sby
                d_arr[d_cnt, 3] = ey
                d_cnt += 1

            total_edges += 1
            if len_sum < min_len_sum:
                min_len_sum = len_sum
            if nsub > max_nsub:
                max_nsub = nsub

            if nsub < 1 or nsub > 2:
                if first_err == 0:
                    first_err = 1
                continue

            nominal = edur0 if nsub == 1 else edur0 + edur1
            step_ticks = int(math.floor(nominal + 0.5))
            if not (abs(nominal - step_ticks) < 0.1 and (step_ticks == 4 or step_ticks == 7)):
                if first_err == 0:
                    first_err = 2
                continue
            if not (nominal / speed_hi < step_ticks - 1e-3):
                if first_err == 0:
                    first_err = 3
                continue
            if not (nominal / speed_lo > step_ticks + 1e-3):
                if first_err == 0:
                    first_err = 4
                continue

            if nsub == 1:
                if not (total == elen0):
                    if first_err == 0:
                        first_err = 5
                    continue
                tkind = 0
            else:
                if not (
                    sx + 0.0 * dx == sx
                    and sy + 0.0 * dy == sy
                    and sx + 1.0 * dx == ex
                    and sy + 1.0 * dy == ey
                ):
                    if first_err == 0:
                        first_err = 6
                    continue
                mx = sx + 0.5 * dx
                my = sy + 0.5 * dy
                h0x = mx - sx
                h0y = my - sy
                h1x = ex - mx
                h1y = ey - my
                if not (math.sqrt(h0x * h0x + h0y * h0y) == elen0 and math.sqrt(h1x * h1x + h1y * h1y) == elen1):
                    if first_err == 0:
                        first_err = 5
                    continue
                if step_ticks == 4 and edur0 == edur1:
                    tkind = 1
                elif step_ticks == 7 and 3.01 < 7.0 * (edur0 / (edur0 + edur1)) < 3.99:
                    tkind = 2
                else:
                    tkind = -1
                    n_nonstandard_timing += 1

            len1_key = 0.0 if nsub == 1 else elen1
            found_m = -1
            for m_i in range(m_cnt):
                if (
                    m_nsub[m_i] == nsub
                    and m_ticks[m_i] == step_ticks
                    and m_len0[m_i] == elen0
                    and m_len1[m_i] == len1_key
                ):
                    found_m = m_i
                    break
            if found_m < 0:
                if m_cnt == m_cap:
                    new_cap = m_cap * 2
                    nm_nsub = np.empty(new_cap, dtype=np.int32)
                    nm_ticks = np.empty(new_cap, dtype=np.int32)
                    nm_len0 = np.empty(new_cap, dtype=np.float64)
                    nm_len1 = np.empty(new_cap, dtype=np.float64)
                    nm_nsub[:m_cnt] = m_nsub
                    nm_ticks[:m_cnt] = m_ticks
                    nm_len0[:m_cnt] = m_len0
                    nm_len1[:m_cnt] = m_len1
                    m_nsub = nm_nsub
                    m_ticks = nm_ticks
                    m_len0 = nm_len0
                    m_len1 = nm_len1
                    m_cap = new_cap
                found_m = m_cnt
                m_nsub[found_m] = nsub
                m_ticks[found_m] = step_ticks
                m_len0[found_m] = elen0
                m_len1[found_m] = len1_key
                m_cnt += 1

            targets[source, j] = end
            preds[end, j] = source
            durations[source, j] = step_ticks
            edge_nsub[source, j] = nsub
            edge_tkind[source, j] = tkind
            edge_len0[source, j] = elen0
            edge_len1[source, j] = elen1
            edge_dur0[source, j] = edur0
            edge_dur1[source, j] = edur1
            metric_id[source, j] = found_m

    return (
        first_err,
        xs,
        ys,
        targets,
        preds,
        durations,
        edge_nsub,
        edge_tkind,
        edge_len0,
        edge_len1,
        edge_dur0,
        edge_dur1,
        metric_id,
        m_nsub[:m_cnt],
        m_ticks[:m_cnt],
        m_len0[:m_cnt],
        m_len1[:m_cnt],
        d_arr[:d_cnt, :],
        total_edges,
        min_len_sum,
        max_nsub,
        coordinate,
        n_nonstandard_timing,
    )


@njit(cache=True, nogil=True)
def _reverse_dp_min_ticks_kernel(
    preds: np.ndarray,
    durations: np.ndarray,
    dest_nodes: np.ndarray,
) -> np.ndarray:
    """
    Compute reverse-Dijkstra minimum integer ticks to any destination node in compiled code.

    Parameters
    ------------
    - preds (np.ndarray): int32 predecessor node table of shape (n_cells, n_offsets), or -1.
    - durations (np.ndarray): int32 1-second tick durations of shape (n_cells, n_offsets).
    - dest_nodes (np.ndarray): int32 destination cell indices.

    Return
    --------
    - output (np.ndarray): int32 minimum ticks to goal per cell, or ``_INF_TICKS``.
    """
    n_cells = preds.shape[0]
    n_offsets = preds.shape[1]
    min_to_dest = np.full(n_cells, _INF_TICKS, dtype=np.int32)
    cap = 1024 if 1024 > 4 * n_cells else 4 * n_cells
    h_dist = np.empty(cap, dtype=np.int32)
    h_node = np.empty(cap, dtype=np.int32)
    size = 0
    for i in range(dest_nodes.shape[0]):
        v = int(dest_nodes[i])
        if 0 <= v < n_cells and 0 < int(min_to_dest[v]):
            min_to_dest[v] = 0
            if size == cap:
                new_cap = cap * 2
                nhd = np.empty(new_cap, dtype=np.int32)
                nhn = np.empty(new_cap, dtype=np.int32)
                nhd[:size] = h_dist
                nhn[:size] = h_node
                h_dist = nhd
                h_node = nhn
                cap = new_cap
            pos = size
            size += 1
            while pos > 0:
                p = (pos - 1) >> 1
                if 0 < h_dist[p]:
                    h_dist[pos] = h_dist[p]
                    h_node[pos] = h_node[p]
                    pos = p
                else:
                    break
            h_dist[pos] = 0
            h_node[pos] = v

    while size > 0:
        d = int(h_dist[0])
        v = int(h_node[0])
        size -= 1
        if size > 0:
            ld = int(h_dist[size])
            lu = int(h_node[size])
            pos = 0
            while True:
                left = 2 * pos + 1
                if left >= size:
                    break
                right = left + 1
                smallest = right if (right < size and h_dist[right] < h_dist[left]) else left
                if h_dist[smallest] < ld:
                    h_dist[pos] = h_dist[smallest]
                    h_node[pos] = h_node[smallest]
                    pos = smallest
                else:
                    break
            h_dist[pos] = ld
            h_node[pos] = lu
        if d > int(min_to_dest[v]):
            continue
        for j in range(n_offsets):
            u = int(preds[v, j])
            if u < 0:
                continue
            cand = d + int(durations[u, j])
            if cand < int(min_to_dest[u]):
                min_to_dest[u] = cand
                if size == cap:
                    new_cap = cap * 2
                    nhd = np.empty(new_cap, dtype=np.int32)
                    nhn = np.empty(new_cap, dtype=np.int32)
                    nhd[:size] = h_dist
                    nhn[:size] = h_node
                    h_dist = nhd
                    h_node = nhn
                    cap = new_cap
                pos = size
                size += 1
                while pos > 0:
                    p = (pos - 1) >> 1
                    if cand < h_dist[p]:
                        h_dist[pos] = h_dist[p]
                        h_node[pos] = h_node[p]
                        pos = p
                    else:
                        break
                h_dist[pos] = cand
                h_node[pos] = u
    return min_to_dest


@njit(cache=True, nogil=True)
def _build_blocked_ticks_kernel(
    qs: np.ndarray,
    rs: np.ndarray,
    targets: np.ndarray,
    durations: np.ndarray,
    edge_nsub: np.ndarray,
    edge_tkind: np.ndarray,
    tmpl_safe: np.ndarray,
    tmpl_j: np.ndarray,
    tmpl_nsub: np.ndarray,
    tmpl_part: np.ndarray,
    tmpl_rq: np.ndarray,
    tmpl_rr: np.ndarray,
    forb_q: np.ndarray,
    forb_r: np.ndarray,
    forb_step: np.ndarray,
    base_tick: int,
    ticks: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Populate interior blocked_idx and blocked_ticks rows by inverting verified footprint templates.

    Parameters
    ------------
    - qs (np.ndarray): sorted int32 cell q coordinates.
    - rs (np.ndarray): matching int32 cell r coordinates.
    - targets (np.ndarray): int32 target cell matrix of shape (n_cells, n_offsets).
    - durations (np.ndarray): int32 step-tick durations of shape (n_cells, n_offsets).
    - edge_nsub (np.ndarray): int8 subpart count (1 or 2) per edge.
    - edge_tkind (np.ndarray): int8 closed-form timing class per edge (-1 for fallback).
    - tmpl_safe (np.ndarray): uint8 validity mask of shape (n_offsets, 3) keyed by (j, nsub).
    - tmpl_j (np.ndarray): int32 offset index per template entry.
    - tmpl_nsub (np.ndarray): int32 subpart count per template entry.
    - tmpl_part (np.ndarray): int32 subpart index (0 or 1) per template entry.
    - tmpl_rq (np.ndarray): int32 relative axial dq from source cell per template entry.
    - tmpl_rr (np.ndarray): int32 relative axial dr from source cell per template entry.
    - forb_q (np.ndarray): int32 q coordinates of horizon-filtered active-level forbidden cells.
    - forb_r (np.ndarray): int32 r coordinates sorted together with forb_q and forb_step.
    - forb_step (np.ndarray): int32 time step indices of horizon-filtered forbidden cells.
    - base_tick (int): earliest 1-second DP clock represented at tick 0.
    - ticks (int): number of 1-second ticks in the DP table.

    Return
    --------
    - output (tuple[np.ndarray, np.ndarray]): (blocked_idx, blocked_ticks) arrays matching exact volume checks.
    """
    n_cells = qs.shape[0]
    n_offsets = targets.shape[1]
    blocked_idx = np.full((n_cells, n_offsets), -1, dtype=np.int32)
    row_cap = 64
    row_cnt = 0
    blocked_buf = np.zeros((row_cap, ticks), dtype=np.uint8)
    n_forb = forb_q.shape[0]
    n_tmpl = tmpl_j.shape[0]

    run_start = 0
    while run_start < n_forb:
        cq = int(forb_q[run_start])
        cr = int(forb_r[run_start])
        run_end = run_start + 1
        while run_end < n_forb and int(forb_q[run_end]) == cq and int(forb_r[run_end]) == cr:
            run_end += 1
        for t_idx in range(n_tmpl):
            j = int(tmpl_j[t_idx])
            nsub = int(tmpl_nsub[t_idx])
            if tmpl_safe[j, nsub] == 0:
                continue
            source = _find_cell(qs, rs, cq - int(tmpl_rq[t_idx]), cr - int(tmpl_rr[t_idx]))
            if source < 0 or targets[source, j] < 0:
                continue
            if int(edge_nsub[source, j]) != nsub:
                continue
            tkind = int(edge_tkind[source, j])
            if tkind < 0:
                continue
            part = int(tmpl_part[t_idx])
            step_ticks = int(durations[source, j])
            b_idx = int(blocked_idx[source, j])
            for idx in range(run_start, run_end):
                s = int(forb_step[idx])
                if tkind == 0:
                    lo = 4 * s - step_ticks - 3 - base_tick
                    hi = 4 * s + 8 - base_tick
                elif tkind == 1:
                    if part == 0:
                        lo = 4 * s - 5 - base_tick
                        hi = 4 * s + 8 - base_tick
                    else:
                        lo = 4 * s - 7 - base_tick
                        hi = 4 * s + 6 - base_tick
                else:
                    if part == 0:
                        lo = 4 * s - 7 - base_tick
                        hi = 4 * s + 8 - base_tick
                    else:
                        lo = 4 * s - 10 - base_tick
                        hi = 4 * s + 5 - base_tick
                if lo < 0:
                    lo = 0
                if hi > ticks:
                    hi = ticks
                if lo < hi:
                    if b_idx < 0:
                        if row_cnt == row_cap:
                            new_cap = row_cap * 2
                            nbuf = np.zeros((new_cap, ticks), dtype=np.uint8)
                            nbuf[:row_cnt, :] = blocked_buf[:row_cnt, :]
                            blocked_buf = nbuf
                            row_cap = new_cap
                        b_idx = row_cnt
                        blocked_idx[source, j] = b_idx
                        row_cnt += 1
                    for tt in range(lo, hi):
                        blocked_buf[b_idx, tt] = 1
        run_start = run_end
    return blocked_idx, blocked_buf[:row_cnt, :]


_ENDPOINT_DP_WARMED: bool = False


def warm_endpoint_dp() -> None:
    """Trigger Numba compilation or cache load of Endpoint DP and SuffixTableBound kernels."""
    global _ENDPOINT_DP_WARMED
    if _ENDPOINT_DP_WARMED:
        return
    table = np.full((1, 1, 1), INF, dtype=np.int64)
    active = np.zeros((1, 1), dtype=np.uint8)
    min_ticks = np.zeros(1, dtype=np.int32)
    targets = np.full((1, 1), -1, dtype=np.int32)
    durations = np.zeros((1, 1), dtype=np.int32)
    cost = np.zeros((1, 1), dtype=np.int64)
    headings = np.zeros(1, dtype=np.int64)
    allowed = np.ones((1, 1), dtype=np.bool_)
    propagate(table, active, min_ticks, targets, durations, cost, headings, allowed)
    _ulp(1.0)
    prices = np.zeros(1, dtype=np.float64)
    paid = np.zeros(1, dtype=np.int64)
    _numpy_exact_indexed_sum(prices, paid, 0, 1)
    _numpy_exact_indexed_sum(np.zeros(200, dtype=np.float64), np.arange(200, dtype=np.int64), 0, 200)
    first_slot = np.zeros(1, dtype=np.int32)
    first_matrix = np.zeros((1, 1), dtype=np.int64)
    first_empty = np.empty((0, 1), dtype=np.int64)
    sink_units = np.zeros(1, dtype=np.int64)
    node_to_dp = np.zeros(1, dtype=np.int32)
    ctx_valid = np.ones(1, dtype=np.uint8)
    ctx_goal = np.zeros(1, dtype=np.int32)
    ctx_f = np.zeros(1, dtype=np.float64)
    for fm in (first_matrix, first_empty):
        _suffix_floor_eval_kernel(
            table, first_slot, fm, sink_units, prices, prices, paid,
            0, True, False, True, 0, 1.0, 0.0, 0.0, 0.0, 0.0,
            1, 1, 1, 0, 0, 2.0**-34, 1.0, 1.0, 1.0, 100.0, 0.0, 0.0, False,
        )
        _suffix_floor_indexed_kernel(
            0, 0, 1.0, 0.0, 0.0, paid, False, True, 0,
            node_to_dp, ctx_valid, ctx_goal, ctx_f, ctx_f, ctx_f,
            table, first_slot, fm, sink_units, prices, prices,
            1, 1, 1, 0, 0, 2.0**-34, 1.0, 1.0, 1.0, 100.0, 0.0, 0.0, False,
        )
    off2 = np.array([0, 1], dtype=np.int32)
    i32_1 = np.zeros(1, dtype=np.int32)
    win_1 = np.zeros((1, 1), dtype=np.int32)
    win_1_1 = np.ones((1, 1), dtype=np.int32)
    u8_1 = np.zeros(1, dtype=np.uint8)
    u8_1b = np.zeros(1, dtype=np.uint8)
    seen_1 = np.zeros(1, dtype=np.int32)
    _lower_bound_i32(i32_1, 0, 1, 0)
    _any_priced_space_kernel(i32_1, off2)
    _build_edge_claim_csr_kernel(
        win_1, win_1_1, off2, i32_1, i32_1, off2, i32_1, i32_1, u8_1, seen_1, 0,
    )
    _build_endpoint_space_csr_kernel(
        i32_1, np.ones(1, dtype=np.int32), i32_1, off2, i32_1, i32_1,
        sink_units, u8_1, u8_1b, seen_1, 0,
    )
    _build_endpoint_term_csr_kernel(
        i32_1, np.ones(1, dtype=np.int32), i32_1, i32_1, sink_units, u8_1, u8_1b,
    )
    h1 = np.zeros(1, dtype=np.int64)
    _edge_tick_blocked_kernel(win_1, win_1_1, 0, off2, i32_1, off2, i32_1)
    _scan_edge_blocked_windows_kernel(win_1, win_1_1, off2, i32_1, off2, i32_1, 1)
    _scan_endpoint_blocked_windows_kernel(
        i32_1, np.ones(1, dtype=np.int32), i32_1, off2, i32_1, True, i32_1,
    )
    _scan_endpoint_blocked_windows_kernel(
        i32_1, np.ones(1, dtype=np.int32), i32_1, off2, i32_1, False, _EMPTY_I32,
    )
    _seed_suffix_sequence_kernel(
        table, active, 0, h1, 1, 0, sink_units, True, off2, i32_1, sink_units,
        0, 1, 0, off2, i32_1, 0, _EMPTY_I32, _EMPTY_I32,
        0, _EMPTY_I32, _EMPTY_I32, 0, _EMPTY_I32, _EMPTY_I32, seen_1, 0,
        False, _EMPTY_U8,
    )
    _collect_non_suffix_edge_rids_kernel(
        i32_1, np.ones(1, dtype=np.int32), off2, i32_1, off2, i32_1, i32_1, u8_1, seen_1, 0,
    )
    qs = np.zeros(1, dtype=np.int32)
    rs = np.zeros(1, dtype=np.int32)
    in_corridor = np.ones(1, dtype=np.uint8)
    off_q = np.zeros(1, dtype=np.int32)
    off_r = np.zeros(1, dtype=np.int32)
    preds = np.full((1, 1), -1, dtype=np.int32)
    _find_cell(qs, rs, 0, 0)
    _prepare_dp_topology_kernel(
        qs, rs, in_corridor, off_q, off_r, 60.0, SQRT3, 120.0, 30.0, 1.05, 0.95, 0.0,
    )
    _reverse_dp_min_ticks_kernel(preds, durations, np.zeros(1, dtype=np.int32))
    edge_nsub = np.zeros((1, 1), dtype=np.int8)
    edge_tkind = np.full((1, 1), -1, dtype=np.int8)
    tmpl_safe = np.zeros((1, 3), dtype=np.uint8)
    empty_i32 = np.zeros(0, dtype=np.int32)
    _build_blocked_ticks_kernel(
        qs, rs, targets, durations, edge_nsub, edge_tkind, tmpl_safe,
        empty_i32, empty_i32, empty_i32, empty_i32, empty_i32,
        empty_i32, empty_i32, empty_i32, 0, 1,
    )
    allowed_idx = np.zeros((1, 1), dtype=np.int32)
    allowed_cnt = np.ones(1, dtype=np.int32)
    blocked_idx = np.full((1, 1), -1, dtype=np.int32)
    blocked_ticks = np.zeros((0, 1), dtype=np.uint8)
    _propagate_blocked(
        table, active, min_ticks, targets, durations, cost, headings,
        allowed_idx, allowed_cnt, blocked_idx, blocked_ticks,
    )
    _ENDPOINT_DP_WARMED = True


@njit(cache=True, nogil=True)
def _ulp(value: float) -> float:
    """
    Compute IEEE-754 ULP magnitude matching Python ``math.ulp`` for finite values.

    Parameters
    ------------
    - value (float): finite floating-point scalar.

    Return
    --------
    - output (float): positive ULP spacing at ``value``.
    """
    magnitude = abs(value)
    if magnitude == 0.0:
        return 5e-324
    _mantissa, exponent = math.frexp(magnitude)
    return math.ldexp(1.0, max(exponent - 53, -1074))


@njit(cache=True, nogil=True)
def _numpy_exact_indexed_leaf_sum(
    prices: np.ndarray,
    paid: np.ndarray,
    start: int,
    n: int,
) -> float:
    """Evaluate NumPy's base <=128 8-lane pairwise sum over ``prices[paid[start:start+n]]``."""
    if n == 0:
        return 0.0
    if n < 8:
        res = -0.0
        for i in range(n):
            res += prices[paid[start + i]]
        return res
    r0 = prices[paid[start + 0]]
    r1 = prices[paid[start + 1]]
    r2 = prices[paid[start + 2]]
    r3 = prices[paid[start + 3]]
    r4 = prices[paid[start + 4]]
    r5 = prices[paid[start + 5]]
    r6 = prices[paid[start + 6]]
    r7 = prices[paid[start + 7]]
    end8 = n - (n % 8)
    for i in range(8, end8, 8):
        idx = start + i
        r0 += prices[paid[idx + 0]]
        r1 += prices[paid[idx + 1]]
        r2 += prices[paid[idx + 2]]
        r3 += prices[paid[idx + 3]]
        r4 += prices[paid[idx + 4]]
        r5 += prices[paid[idx + 5]]
        r6 += prices[paid[idx + 6]]
        r7 += prices[paid[idx + 7]]
    res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
    for i in range(end8, n):
        res += prices[paid[start + i]]
    return res


@njit(cache=True, nogil=True)
def _numpy_exact_indexed_sum(
    prices: np.ndarray,
    paid: np.ndarray,
    start: int,
    n: int,
) -> float:
    """
    Replicate NumPy's 1D block-128 8-lane pairwise sum on ``prices[paid]`` bit-for-bit.

    Uses zero heap allocation for ``n <= 128`` and fixed-size explicit post-order stacks
    of 4 small arrays when ``n > 128``.

    Parameters
    ------------
    - prices (np.ndarray): float64 dense price table indexed by row ID.
    - paid (np.ndarray): int64 row IDs to gather and sum.
    - start (int): starting offset within ``paid``.
    - n (int): number of elements to sum.

    Return
    --------
    - output (float): exact IEEE-754 sum matching ``float(prices[paid[start:start+n]].sum())``.
    """
    if n <= 128:
        return _numpy_exact_indexed_leaf_sum(prices, paid, start, n)
    # Explicit post-order stack avoids @njit(cache=True) recursive disk-cache crashes while
    # preserving the exact left + right binary tree reduction order of NumPy pairwise_sum.
    op_stack = np.empty(256, dtype=np.int8)
    s_stack = np.empty(256, dtype=np.int64)
    n_stack = np.empty(256, dtype=np.int64)
    vals = np.empty(128, dtype=np.float64)
    wp = 1
    op_stack[0] = 0
    s_stack[0] = start
    n_stack[0] = n
    vp = 0
    while wp > 0:
        wp -= 1
        op = op_stack[wp]
        if op == 1:
            vp -= 1
            vals[vp - 1] = vals[vp - 1] + vals[vp]
        else:
            cur_s = s_stack[wp]
            cur_n = n_stack[wp]
            if cur_n <= 128:
                vals[vp] = _numpy_exact_indexed_leaf_sum(prices, paid, cur_s, cur_n)
                vp += 1
            else:
                half = cur_n // 2
                half -= half % 8
                op_stack[wp] = 1
                wp += 1
                op_stack[wp] = 0
                s_stack[wp] = cur_s + half
                n_stack[wp] = cur_n - half
                wp += 1
                op_stack[wp] = 0
                s_stack[wp] = cur_s
                n_stack[wp] = half
                wp += 1
    return vals[0]


@njit(cache=True, nogil=True)
def _suffix_floor_eval_kernel(
    table: np.ndarray,
    first_slot_of_dp: np.ndarray,
    first_matrix: np.ndarray,
    sink_units: np.ndarray,
    suffix_row_prices: np.ndarray,
    sink_row_prices: np.ndarray,
    paid: np.ndarray,
    dp_node: int,
    at_goal: bool,
    terminal: bool,
    first: bool,
    heading: int,
    stamp: float,
    length: float,
    positive_paid: float,
    ground: float,
    active_fold: float,
    base_tick: int,
    ticks: int,
    n_headings: int,
    withheld_suffix: int,
    withheld_sink: int,
    quantum: float,
    coeff_pos: float,
    coeff_neg: float,
    reference: float,
    max_length: float,
    negative: float,
    combined_guard: float,
    unconstrained_turns: bool,
) -> float:
    """
    Evaluate ``SuffixTableBound`` lower bound numerically in compiled code.

    Parameters
    ------------
    - table (np.ndarray): int64 3D suffix table ``(ticks, n_dp_nodes, n_headings)``.
    - first_slot_of_dp (np.ndarray): int32 slot index per DP node into ``first_matrix``, or -1.
    - first_matrix (np.ndarray): int64 2D array of ``first_step_table`` rows.
    - sink_units (np.ndarray): int64 1D customer-hover reservation charges per tick.
    - suffix_row_prices (np.ndarray): float64 non-negative overlap prices for non-terminal states.
    - sink_row_prices (np.ndarray): float64 non-negative overlap prices for terminal states.
    - paid (np.ndarray): int64 live prefix row IDs.
    - dp_node (int): Endpoint DP node index for current cell, or -1 if absent.
    - at_goal (bool): True iff current cell equals the context's goal cell.
    - terminal (bool): True when the final link to goal has been traversed.
    - first (bool): True at a takeoff root before the first cruise link.
    - heading (int): incoming TurnClasses index (0 at roots and terminal sinks).
    - stamp (float): exact arrival timestamp at current cell.
    - length (float): sequentially accumulated horizontal path length.
    - positive_paid (float): accumulated positive search-price subtotal.
    - ground (float): departure ground delay cost.
    - active_fold (float): downward-rounded endpoint fold distance for this role.
    - base_tick (int): earliest discrete clock index represented at tick 0.
    - ticks (int): number of ticks covered by table.
    - n_headings (int): heading dimension of table.
    - withheld_suffix (int): quantized suffix price_snap deduction.
    - withheld_sink (int): quantized sink price_snap deduction.
    - quantum (float): dyadic quantum ``2**-34``.
    - coeff_pos (float): downward-rounded air cost multiplier for nonnegative delta_m.
    - coeff_neg (float): upward-rounded air cost multiplier for negative delta_m.
    - reference (float): reference trajectory distance.
    - max_length (float): maximum admissible horizontal air path length.
    - negative (float): total negative search-price credit.
    - combined_guard (float): outward whole-route numerical guard.
    - unconstrained_turns (bool): True when ``graph.turns is None`` and ``heading == 0`` maps to slot 0.

    Return
    --------
    - output (float): bit-exact completion floor matching ``SuffixTableBound.floor_ids``.
    """
    if not (math.isfinite(stamp) and math.isfinite(length) and math.isfinite(positive_paid)):
        return -math.inf
    if stamp < float(base_tick) - 1.0 or stamp > float(base_tick + ticks) + 1.0:
        return -math.inf
    rounded_stamp = np.rint(stamp)
    if abs(stamp - rounded_stamp) > 1e-9:
        return -math.inf
    tick = int(rounded_stamp) - base_tick
    if tick < 0 or tick >= ticks:
        return -math.inf

    if terminal:
        if not at_goal:
            return -math.inf
        raw_units = int(sink_units[tick])
        withheld = withheld_sink
        row_prices = sink_row_prices
    else:
        if dp_node < 0 or n_headings <= 0:
            return -math.inf
        if first:
            slot = int(first_slot_of_dp[dp_node])
            if slot >= 0:
                raw_units = int(first_matrix[slot, tick])
            else:
                raw_units = int(table[tick, dp_node, 0])
                for h in range(1, n_headings):
                    v = int(table[tick, dp_node, h])
                    if v < raw_units:
                        raw_units = v
        else:
            if unconstrained_turns:
                if heading != 0:
                    return -math.inf
                dp_heading = 0
            else:
                dp_heading = heading - 1
                if dp_heading < 0 or dp_heading >= n_headings:
                    return -math.inf
            raw_units = int(table[tick, dp_node, dp_heading])
        withheld = withheld_suffix
        row_prices = suffix_row_prices

    if raw_units >= INF:
        return math.inf if length <= max_length + 1e-7 else -math.inf

    eff_units = raw_units - withheld if raw_units > withheld else 0
    n_paid = int(paid.shape[0])
    if n_paid == 0:
        interior_positive = positive_paid if positive_paid > 0.0 else 0.0
    else:
        ov = _numpy_exact_indexed_sum(row_prices, paid, 0, n_paid)
        if ov <= 0.0:
            interior_positive = positive_paid if positive_paid > 0.0 else 0.0
        else:
            ov_up = ov + (n_paid + 2) * _ulp(ov)
            if positive_paid > ov_up:
                diff = np.nextafter(positive_paid - ov_up, -np.inf)
                interior_positive = diff if diff > 0.0 else 0.0
            else:
                interior_positive = 0.0

    s1 = np.nextafter(length + active_fold, -np.inf)
    delta_m = np.nextafter(s1 - reference, -np.inf)
    coeff = coeff_pos if delta_m >= 0.0 else coeff_neg
    air_offset = np.nextafter(coeff * delta_m, -np.inf)
    rem_value = np.nextafter(float(eff_units) * quantum, -np.inf)

    total = np.nextafter(ground + air_offset, -np.inf)
    total = np.nextafter(total + rem_value, -np.inf)
    total = np.nextafter(total + interior_positive, -np.inf)
    total = np.nextafter(total + negative, -np.inf)
    total = np.nextafter(total - combined_guard, -np.inf)
    return total if math.isfinite(total) else -math.inf


@njit(cache=True, nogil=True)
def _suffix_floor_indexed_kernel(
    node: int,
    context: int,
    stamp: float,
    length: float,
    positive_paid: float,
    paid: np.ndarray,
    terminal: bool,
    first: bool,
    heading: int,
    node_to_dp: np.ndarray,
    ctx_valid: np.ndarray,
    ctx_goal_node: np.ndarray,
    ctx_ground: np.ndarray,
    ctx_lane_fold: np.ndarray,
    ctx_exact_fold: np.ndarray,
    table: np.ndarray,
    first_slot_of_dp: np.ndarray,
    first_matrix: np.ndarray,
    sink_units: np.ndarray,
    suffix_row_prices: np.ndarray,
    sink_row_prices: np.ndarray,
    base_tick: int,
    ticks: int,
    n_headings: int,
    withheld_suffix: int,
    withheld_sink: int,
    quantum: float,
    coeff_pos: float,
    coeff_neg: float,
    reference: float,
    max_length: float,
    negative: float,
    combined_guard: float,
    unconstrained_turns: bool,
) -> float:
    """
    Evaluate ``SuffixTableBound`` directly from search ``node`` and ``context`` indices.

    Parameters
    ------------
    - node (int): current search cell index into ``node_to_dp``.
    - context (int): current search context index into packed context arrays.
    - stamp, length, positive_paid, paid, terminal, first, heading: prefix state fields.
    - node_to_dp, ctx_valid, ctx_goal_node, ctx_ground, ctx_lane_fold, ctx_exact_fold: packed tables.
    - remaining parameters: forwarded directly to ``_suffix_floor_eval_kernel``.

    Return
    --------
    - output (float): bit-exact completion floor matching ``SuffixTableBound.floor_ids``.
    """
    if context < 0 or context >= ctx_valid.shape[0] or ctx_valid[context] == 0:
        return -math.inf
    if node < 0 or node >= node_to_dp.shape[0]:
        return -math.inf
    dp_node = int(node_to_dp[node])
    at_goal = node == int(ctx_goal_node[context])
    active_fold = ctx_exact_fold[context] if terminal else ctx_lane_fold[context]
    ground = ctx_ground[context]
    return _suffix_floor_eval_kernel(
        table, first_slot_of_dp, first_matrix, sink_units,
        suffix_row_prices, sink_row_prices, paid,
        dp_node, at_goal, terminal, first, heading,
        stamp, length, positive_paid, ground, active_fold,
        base_tick, ticks, n_headings, withheld_suffix, withheld_sink,
        quantum, coeff_pos, coeff_neg, reference, max_length,
        negative, combined_guard, unconstrained_turns,
    )


@njit(cache=True, nogil=True)
def _lower_bound_i32(arr: np.ndarray, lo: int, hi: int, target: int) -> int:
    """Return the first index in ``[lo, hi)`` with ``arr[idx] >= target``."""
    left = lo
    right = hi
    while left < right:
        mid = (left + right) // 2
        if int(arr[mid]) < target:
            left = mid + 1
        else:
            right = mid
    return left


@njit(cache=True, nogil=True)
def _any_priced_space_kernel(
    part_space_ids: np.ndarray,
    space_row_offsets: np.ndarray,
) -> bool:
    """
    Check whether any interned spatial cell ID carries positive dual rows in the current round.

    Parameters
    ------------
    - part_space_ids (np.ndarray): int32 spatial cell IDs touched by an edge or endpoint.
    - space_row_offsets (np.ndarray): int32 CSR offsets indexing positive rows per spatial ID.

    Return
    --------
    - output (bool): True iff at least one referenced spatial cell has positive rows.
    """
    n_spaces = space_row_offsets.shape[0] - 1
    if n_spaces <= 0:
        return False
    for idx in range(part_space_ids.shape[0]):
        sid = int(part_space_ids[idx])
        if 0 <= sid < n_spaces and space_row_offsets[sid + 1] > space_row_offsets[sid]:
            return True
    return False


@njit(cache=True, nogil=True)
def _build_edge_claim_csr_kernel(
    win_starts: np.ndarray,
    win_stops: np.ndarray,
    part_offsets: np.ndarray,
    part_space_ids: np.ndarray,
    active_parts: np.ndarray,
    space_row_offsets: np.ndarray,
    space_row_steps: np.ndarray,
    space_row_rids: np.ndarray,
    suffix_mask: np.ndarray,
    seen_stamp: np.ndarray,
    stamp_base: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Build per-tick deduplicated positive row ID CSR arrays for one suffix corridor edge.

    Parameters
    ------------
    - win_starts (np.ndarray): int32 (ticks, n_parts) inclusive first period indices.
    - win_stops (np.ndarray): int32 (ticks, n_parts) exclusive stop period indices.
    - part_offsets (np.ndarray): int32 part-to-spatial-cell CSR offsets.
    - part_space_ids (np.ndarray): int32 flattened spatial cell IDs per edge part.
    - active_parts (np.ndarray): int32 part indices touching at least one priced cell.
    - space_row_offsets (np.ndarray): int32 per-spatial-cell CSR offsets into sorted step/rid arrays.
    - space_row_steps (np.ndarray): int32 sorted period indices of positive spatial rows.
    - space_row_rids (np.ndarray): int32 compact positive row IDs matching ``space_row_steps``.
    - suffix_mask (np.ndarray): uint8 flags marked to 1 for every positive row touched by this edge.
    - seen_stamp (np.ndarray): int32 per-row deduplication scratch buffer.
    - stamp_base (int): running stamp counter across ticks.

    Return
    --------
    - output (tuple[np.ndarray, np.ndarray, int]): ``(offsets, rids, updated_stamp)``.
    """
    n_ticks = win_starts.shape[0]
    n_spaces = space_row_offsets.shape[0] - 1
    offsets = np.empty(n_ticks + 1, dtype=np.int32)
    offsets[0] = 0
    cap = max(64, n_ticks * 2)
    rids_buf = np.empty(cap, dtype=np.int32)
    count = 0
    stamp = stamp_base
    n_active = active_parts.shape[0]
    for tick in range(n_ticks):
        if stamp >= 2_000_000_000:
            seen_stamp.fill(0)
            stamp = 0
        stamp += 1
        for ap_idx in range(n_active):
            part_idx = int(active_parts[ap_idx])
            first_step = int(win_starts[tick, part_idx])
            stop_step = int(win_stops[tick, part_idx])
            if first_step >= stop_step:
                continue
            p_lo = int(part_offsets[part_idx])
            p_hi = int(part_offsets[part_idx + 1])
            for p_pos in range(p_lo, p_hi):
                sid = int(part_space_ids[p_pos])
                if sid < 0 or sid >= n_spaces:
                    continue
                s_lo = int(space_row_offsets[sid])
                s_hi = int(space_row_offsets[sid + 1])
                if s_lo >= s_hi:
                    continue
                pos = _lower_bound_i32(space_row_steps, s_lo, s_hi, first_step)
                while pos < s_hi and int(space_row_steps[pos]) < stop_step:
                    rid = int(space_row_rids[pos])
                    if int(seen_stamp[rid]) != stamp:
                        seen_stamp[rid] = stamp
                        suffix_mask[rid] = 1
                        if count == cap:
                            new_cap = cap * 2
                            grown = np.empty(new_cap, dtype=np.int32)
                            grown[:cap] = rids_buf
                            rids_buf = grown
                            cap = new_cap
                        rids_buf[count] = rid
                        count += 1
                    pos += 1
        offsets[tick + 1] = count
    return offsets, rids_buf[:count].copy(), stamp


@njit(cache=True, nogil=True)
def _build_endpoint_space_csr_kernel(
    p_starts: np.ndarray,
    p_stops: np.ndarray,
    ep_space_ids: np.ndarray,
    space_row_offsets: np.ndarray,
    space_row_steps: np.ndarray,
    space_row_rids: np.ndarray,
    pos_units: np.ndarray,
    out_mask_1: np.ndarray,
    out_mask_2: np.ndarray,
    seen_stamp: np.ndarray,
    stamp_base: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Build per-tick deduplicated CSR claims and integer unit sums for a non-terminal endpoint.

    Parameters
    ------------
    - p_starts (np.ndarray): int32 inclusive period starts per tick/departure.
    - p_stops (np.ndarray): int32 exclusive period stops per tick/departure.
    - ep_space_ids (np.ndarray): int32 static spatial cell IDs of the endpoint footprint.
    - space_row_offsets (np.ndarray): int32 per-spatial-cell CSR offsets.
    - space_row_steps (np.ndarray): int32 sorted period indices of positive rows.
    - space_row_rids (np.ndarray): int32 compact positive row IDs.
    - pos_units (np.ndarray): int64 quantized weight ``floor(price / 2^-34)`` per row ID.
    - out_mask_1 (np.ndarray): uint8 primary row-membership mask to set for hit rows.
    - out_mask_2 (np.ndarray): uint8 secondary row-membership mask to set for hit rows.
    - seen_stamp (np.ndarray): int32 per-row deduplication scratch buffer.
    - stamp_base (int): running stamp counter.

    Return
    --------
    - output (tuple[np.ndarray, np.ndarray, np.ndarray, int]):
      ``(offsets, rids, tick_units, updated_stamp)``.
    """
    n_ticks = p_starts.shape[0]
    n_spaces = space_row_offsets.shape[0] - 1
    offsets = np.empty(n_ticks + 1, dtype=np.int32)
    offsets[0] = 0
    tick_units = np.empty(n_ticks, dtype=np.int64)
    cap = max(64, n_ticks * 2)
    rids_buf = np.empty(cap, dtype=np.int32)
    count = 0
    stamp = stamp_base
    has_m1 = out_mask_1.shape[0] > 0
    has_m2 = out_mask_2.shape[0] > 0
    for tick in range(n_ticks):
        if stamp >= 2_000_000_000:
            seen_stamp.fill(0)
            stamp = 0
        stamp += 1
        first_step = int(p_starts[tick])
        stop_step = int(p_stops[tick])
        acc = 0
        if first_step < stop_step:
            for e_idx in range(ep_space_ids.shape[0]):
                sid = int(ep_space_ids[e_idx])
                if sid < 0 or sid >= n_spaces:
                    continue
                s_lo = int(space_row_offsets[sid])
                s_hi = int(space_row_offsets[sid + 1])
                if s_lo >= s_hi:
                    continue
                pos = _lower_bound_i32(space_row_steps, s_lo, s_hi, first_step)
                while pos < s_hi and int(space_row_steps[pos]) < stop_step:
                    rid = int(space_row_rids[pos])
                    if int(seen_stamp[rid]) != stamp:
                        seen_stamp[rid] = stamp
                        if has_m1:
                            out_mask_1[rid] = 1
                        if has_m2:
                            out_mask_2[rid] = 1
                        acc += int(pos_units[rid])
                        if count == cap:
                            new_cap = cap * 2
                            grown = np.empty(new_cap, dtype=np.int32)
                            grown[:cap] = rids_buf
                            rids_buf = grown
                            cap = new_cap
                        rids_buf[count] = rid
                        count += 1
                    pos += 1
        tick_units[tick] = acc
        offsets[tick + 1] = count
    return offsets, rids_buf[:count].copy(), tick_units, stamp


@njit(cache=True, nogil=True)
def _build_endpoint_term_csr_kernel(
    p_starts: np.ndarray,
    p_stops: np.ndarray,
    term_steps: np.ndarray,
    term_rids: np.ndarray,
    pos_units: np.ndarray,
    out_mask_1: np.ndarray,
    out_mask_2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build per-tick CSR claims and integer unit sums for a protected-terminal endpoint.

    Parameters
    ------------
    - p_starts (np.ndarray): int32 inclusive period starts per tick/departure.
    - p_stops (np.ndarray): int32 exclusive period stops per tick/departure.
    - term_steps (np.ndarray): int32 sorted period indices of positive rows at this terminal.
    - term_rids (np.ndarray): int32 compact positive row IDs matching ``term_steps``.
    - pos_units (np.ndarray): int64 quantized weights per positive row ID.
    - out_mask_1 (np.ndarray): uint8 primary row-membership mask to mark.
    - out_mask_2 (np.ndarray): uint8 secondary row-membership mask to mark.

    Return
    --------
    - output (tuple[np.ndarray, np.ndarray, np.ndarray]): ``(offsets, rids, tick_units)``.
    """
    n_ticks = p_starts.shape[0]
    n_rows = term_steps.shape[0]
    offsets = np.empty(n_ticks + 1, dtype=np.int32)
    offsets[0] = 0
    tick_units = np.empty(n_ticks, dtype=np.int64)
    cap = max(64, n_ticks * 2)
    rids_buf = np.empty(cap, dtype=np.int32)
    count = 0
    has_m1 = out_mask_1.shape[0] > 0
    has_m2 = out_mask_2.shape[0] > 0
    for tick in range(n_ticks):
        first_step = int(p_starts[tick])
        stop_step = int(p_stops[tick])
        acc = 0
        if first_step < stop_step:
            pos = _lower_bound_i32(term_steps, 0, n_rows, first_step)
            while pos < n_rows and int(term_steps[pos]) < stop_step:
                rid = int(term_rids[pos])
                if has_m1:
                    out_mask_1[rid] = 1
                if has_m2:
                    out_mask_2[rid] = 1
                acc += int(pos_units[rid])
                if count == cap:
                    new_cap = cap * 2
                    grown = np.empty(new_cap, dtype=np.int32)
                    grown[:cap] = rids_buf
                    rids_buf = grown
                    cap = new_cap
                rids_buf[count] = rid
                count += 1
                pos += 1
        tick_units[tick] = acc
        offsets[tick + 1] = count
    return offsets, rids_buf[:count].copy(), tick_units


@njit(cache=True, nogil=True)
def _edge_tick_blocked_kernel(
    win_starts: np.ndarray,
    win_stops: np.ndarray,
    tick: int,
    part_offsets: np.ndarray,
    part_space_ids: np.ndarray,
    forb_space_offsets: np.ndarray,
    forb_space_steps: np.ndarray,
) -> bool:
    """
    Return whether any subpart period window at ``tick`` hits a forbidden cell step.

    Parameters
    ------------
    - win_starts (np.ndarray): int32 (ticks, n_parts) inclusive subpart period starts.
    - win_stops (np.ndarray): int32 (ticks, n_parts) exclusive subpart period stops.
    - tick (int): 0-based clock offset row to inspect.
    - part_offsets (np.ndarray): int32 part-to-spatial-cell CSR offsets.
    - part_space_ids (np.ndarray): int32 flattened spatial cell IDs per edge part.
    - forb_space_offsets (np.ndarray): int32 CSR offsets indexing forbidden steps per space ID.
    - forb_space_steps (np.ndarray): int32 sorted forbidden step indices matching ``forb_space_offsets``.

    Return
    --------
    - output (bool): True iff the edge at ``tick`` overlaps at least one forbidden spatial cell step.
    """
    n_parts = part_offsets.shape[0] - 1
    n_spaces = forb_space_offsets.shape[0] - 1
    if n_spaces <= 0:
        return False
    for p_idx in range(n_parts):
        first_step = int(win_starts[tick, p_idx])
        stop_step = int(win_stops[tick, p_idx])
        if first_step >= stop_step:
            continue
        p_lo = int(part_offsets[p_idx])
        p_hi = int(part_offsets[p_idx + 1])
        for k in range(p_lo, p_hi):
            sid = int(part_space_ids[k])
            if 0 <= sid < n_spaces:
                s_lo = int(forb_space_offsets[sid])
                s_hi = int(forb_space_offsets[sid + 1])
                if s_lo < s_hi:
                    pos = _lower_bound_i32(forb_space_steps, s_lo, s_hi, first_step)
                    if pos < s_hi and int(forb_space_steps[pos]) < stop_step:
                        return True
    return False


@njit(cache=True, nogil=True)
def _scan_edge_blocked_windows_kernel(
    win_starts: np.ndarray,
    win_stops: np.ndarray,
    part_offsets: np.ndarray,
    part_space_ids: np.ndarray,
    forb_space_offsets: np.ndarray,
    forb_space_steps: np.ndarray,
    count_ticks: int,
) -> tuple[np.ndarray, bool]:
    """
    Scan ``count_ticks`` edge departures for intersections with forbidden spatial cell steps.

    Parameters
    ------------
    - win_starts (np.ndarray): int32 (ticks, n_parts) inclusive subpart period starts.
    - win_stops (np.ndarray): int32 (ticks, n_parts) exclusive subpart period stops.
    - part_offsets (np.ndarray): int32 part-to-spatial-cell CSR offsets.
    - part_space_ids (np.ndarray): int32 flattened spatial cell IDs per edge part.
    - forb_space_offsets (np.ndarray): int32 CSR offsets indexing forbidden steps per space ID.
    - forb_space_steps (np.ndarray): int32 sorted forbidden step indices matching ``forb_space_offsets``.
    - count_ticks (int): number of leading clock rows to scan.

    Return
    --------
    - output (tuple[np.ndarray, bool]): uint8 per-tick blocked bitmap and whether any tick is blocked.
    """
    blk_buf = np.zeros(count_ticks, dtype=np.uint8)
    any_blk = False
    for t_idx in range(count_ticks):
        if _edge_tick_blocked_kernel(
            win_starts, win_stops, t_idx, part_offsets, part_space_ids,
            forb_space_offsets, forb_space_steps,
        ):
            blk_buf[t_idx] = 1
            any_blk = True
    return blk_buf, any_blk


@njit(cache=True, nogil=True)
def _scan_endpoint_blocked_windows_kernel(
    p_starts: np.ndarray,
    p_stops: np.ndarray,
    ep_space_ids: np.ndarray,
    forb_space_offsets: np.ndarray,
    forb_space_steps: np.ndarray,
    has_term: bool,
    term_steps: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """
    Scan origin or sink dwell period windows for intersections with forbidden rows.

    Parameters
    ------------
    - p_starts (np.ndarray): int32 inclusive period starts per tick or departure.
    - p_stops (np.ndarray): int32 exclusive period stops per tick or departure.
    - ep_space_ids (np.ndarray): int32 endpoint spatial cell IDs (used when ``has_term`` is False).
    - forb_space_offsets (np.ndarray): int32 CSR offsets indexing forbidden spatial cell steps.
    - forb_space_steps (np.ndarray): int32 sorted forbidden spatial cell steps.
    - has_term (bool): True when the endpoint claims capacity via ``term_steps``.
    - term_steps (np.ndarray): int32 sorted forbidden terminal steps when ``has_term`` is True.

    Return
    --------
    - output (tuple[np.ndarray, bool]): uint8 blocked bitmap and whether any entry is blocked.
    """
    n = p_starts.shape[0]
    blk_buf = np.zeros(n, dtype=np.uint8)
    any_blk = False
    if has_term:
        n_term = term_steps.shape[0]
        if n_term == 0:
            return blk_buf, False
        for idx in range(n):
            s_lo = int(p_starts[idx])
            s_hi = int(p_stops[idx])
            if s_lo >= s_hi:
                continue
            pos = _lower_bound_i32(term_steps, 0, n_term, s_lo)
            if pos < n_term and int(term_steps[pos]) < s_hi:
                blk_buf[idx] = 1
                any_blk = True
        return blk_buf, any_blk
    n_spaces = forb_space_offsets.shape[0] - 1
    if n_spaces <= 0:
        return blk_buf, False
    n_ep = ep_space_ids.shape[0]
    for idx in range(n):
        first_step = int(p_starts[idx])
        stop_step = int(p_stops[idx])
        if first_step >= stop_step:
            continue
        for e_idx in range(n_ep):
            sid = int(ep_space_ids[e_idx])
            if 0 <= sid < n_spaces:
                s_lo = int(forb_space_offsets[sid])
                s_hi = int(forb_space_offsets[sid + 1])
                if s_lo < s_hi:
                    pos = _lower_bound_i32(forb_space_steps, s_lo, s_hi, first_step)
                    if pos < s_hi and int(forb_space_steps[pos]) < stop_step:
                        blk_buf[idx] = 1
                        any_blk = True
                        break
    return blk_buf, any_blk


@njit(cache=True, nogil=True)
def _seed_suffix_sequence_kernel(
    table: np.ndarray,
    active: np.ndarray,
    src: int,
    seed_headings: np.ndarray,
    count_ticks: int,
    suffix_cost: int,
    pos_units: np.ndarray,
    has_sink: bool,
    sink_offsets: np.ndarray,
    sink_rids: np.ndarray,
    sink_units: np.ndarray,
    elapsed: int,
    n_series: int,
    e0: int,
    s0_off: np.ndarray,
    s0_rid: np.ndarray,
    e1: int,
    s1_off: np.ndarray,
    s1_rid: np.ndarray,
    e2: int,
    s2_off: np.ndarray,
    s2_rid: np.ndarray,
    e3: int,
    s3_off: np.ndarray,
    s3_rid: np.ndarray,
    seen_stamp: np.ndarray,
    stamp_base: int,
    has_blk: bool,
    blk_mask: np.ndarray,
) -> int:
    """
    Compute unioned suffix+sink quantized claim costs and relax the DP seed frontier.

    Parameters
    ------------
    - table (np.ndarray): int64 3D DP cost-to-go array updated in place.
    - active (np.ndarray): uint8 2D DP frontier bitmap updated in place.
    - src (int): seed source cell index.
    - seed_headings (np.ndarray): int64 legal incoming turn-class indices at ``src``.
    - count_ticks (int): valid departure ticks ``ticks - elapsed``.
    - suffix_cost (int): base quantized air+fold integer cost for this suffix sequence.
    - pos_units (np.ndarray): int64 quantized weight per positive row ID.
    - has_sink (bool): True when destination hover has positive dual rows.
    - sink_offsets (np.ndarray): int32 per-tick sink CSR offsets.
    - sink_rids (np.ndarray): int32 per-tick sink row IDs.
    - sink_units (np.ndarray): int64 precomputed sink unit sums per tick.
    - elapsed (int): total suffix duration in integer ticks.
    - n_series (int): number of non-empty suffix-edge claim series attached (0..4).
    - e0, s0_off, s0_rid .. e3, s3_off, s3_rid: non-empty edge CSR series and tick offsets.
    - seen_stamp (np.ndarray): int32 deduplication scratch buffer.
    - stamp_base (int): running stamp counter.
    - has_blk (bool): True when ``blk_mask`` disables blocked suffix/sink departures.
    - blk_mask (np.ndarray): uint8 combined per-tick blocked bitmap of length ``count_ticks``.

    Return
    --------
    - output (int): updated stamp counter for subsequent kernel calls.
    """
    n_h = seed_headings.shape[0]
    stamp = stamp_base
    if n_series == 0 and not has_sink:
        for tick in range(count_ticks):
            if has_blk and blk_mask[tick] != 0:
                continue
            for h_i in range(n_h):
                h = int(seed_headings[h_i])
                if suffix_cost < table[tick, src, h]:
                    table[tick, src, h] = suffix_cost
            active[tick, src] = 1
        return stamp
    if n_series == 0:
        for tick in range(count_ticks):
            if has_blk and blk_mask[tick] != 0:
                continue
            val = suffix_cost + int(sink_units[tick + elapsed])
            for h_i in range(n_h):
                h = int(seed_headings[h_i])
                if val < table[tick, src, h]:
                    table[tick, src, h] = val
            active[tick, src] = 1
        return stamp
    if n_series == 1 and not has_sink:
        for tick in range(count_ticks):
            if has_blk and blk_mask[tick] != 0:
                continue
            t0 = tick + e0
            acc = suffix_cost
            for pos in range(int(s0_off[t0]), int(s0_off[t0 + 1])):
                acc += int(pos_units[int(s0_rid[pos])])
            for h_i in range(n_h):
                h = int(seed_headings[h_i])
                if acc < table[tick, src, h]:
                    table[tick, src, h] = acc
            active[tick, src] = 1
        return stamp

    for tick in range(count_ticks):
        if has_blk and blk_mask[tick] != 0:
            continue
        if stamp >= 2_000_000_000:
            seen_stamp.fill(0)
            stamp = 0
        stamp += 1
        acc = suffix_cost
        if has_sink:
            ts = tick + elapsed
            for pos in range(int(sink_offsets[ts]), int(sink_offsets[ts + 1])):
                rid = int(sink_rids[pos])
                if int(seen_stamp[rid]) != stamp:
                    seen_stamp[rid] = stamp
                    acc += int(pos_units[rid])
        t0 = tick + e0
        for pos in range(int(s0_off[t0]), int(s0_off[t0 + 1])):
            rid = int(s0_rid[pos])
            if int(seen_stamp[rid]) != stamp:
                seen_stamp[rid] = stamp
                acc += int(pos_units[rid])
        if n_series >= 2:
            t1 = tick + e1
            for pos in range(int(s1_off[t1]), int(s1_off[t1 + 1])):
                rid = int(s1_rid[pos])
                if int(seen_stamp[rid]) != stamp:
                    seen_stamp[rid] = stamp
                    acc += int(pos_units[rid])
        if n_series >= 3:
            t2 = tick + e2
            for pos in range(int(s2_off[t2]), int(s2_off[t2 + 1])):
                rid = int(s2_rid[pos])
                if int(seen_stamp[rid]) != stamp:
                    seen_stamp[rid] = stamp
                    acc += int(pos_units[rid])
        if n_series >= 4:
            t3 = tick + e3
            for pos in range(int(s3_off[t3]), int(s3_off[t3 + 1])):
                rid = int(s3_rid[pos])
                if int(seen_stamp[rid]) != stamp:
                    seen_stamp[rid] = stamp
                    acc += int(pos_units[rid])
        for h_i in range(n_h):
            h = int(seed_headings[h_i])
            if acc < table[tick, src, h]:
                table[tick, src, h] = acc
        active[tick, src] = 1
    return stamp


@njit(cache=True, nogil=True)
def _collect_non_suffix_edge_rids_kernel(
    win_starts_row: np.ndarray,
    win_stops_row: np.ndarray,
    part_offsets: np.ndarray,
    part_space_ids: np.ndarray,
    space_row_offsets: np.ndarray,
    space_row_steps: np.ndarray,
    space_row_rids: np.ndarray,
    stage_suffix_mask: np.ndarray,
    seen_stamp: np.ndarray,
    stamp_base: int,
) -> tuple[np.ndarray, int]:
    """
    Collect deduplicated positive row IDs outside ``stage_suffix_mask`` for one prefix edge/tick.

    Parameters
    ------------
    - win_starts_row (np.ndarray): int32 1D inclusive part start periods at the queried tick.
    - win_stops_row (np.ndarray): int32 1D exclusive part stop periods at the queried tick.
    - part_offsets (np.ndarray): int32 part-to-spatial-cell CSR offsets.
    - part_space_ids (np.ndarray): int32 flattened spatial cell IDs per edge part.
    - space_row_offsets (np.ndarray): int32 per-spatial-cell CSR offsets.
    - space_row_steps (np.ndarray): int32 sorted period indices of positive rows.
    - space_row_rids (np.ndarray): int32 compact positive row IDs.
    - stage_suffix_mask (np.ndarray): uint8 flags (1 if discounted by active stage's suffix/sink).
    - seen_stamp (np.ndarray): int32 deduplication scratch buffer.
    - stamp_base (int): running stamp counter.

    Return
    --------
    - output (tuple[np.ndarray, int]): ``(rids, updated_stamp)``.
    """
    if stamp_base >= 2_000_000_000:
        seen_stamp.fill(0)
        stamp_base = 0
    stamp = stamp_base + 1
    n_spaces = space_row_offsets.shape[0] - 1
    n_parts = win_starts_row.shape[0]
    cap = 32
    rids_buf = np.empty(cap, dtype=np.int32)
    count = 0
    for part_idx in range(n_parts):
        first_step = int(win_starts_row[part_idx])
        stop_step = int(win_stops_row[part_idx])
        if first_step >= stop_step:
            continue
        p_lo = int(part_offsets[part_idx])
        p_hi = int(part_offsets[part_idx + 1])
        for p_pos in range(p_lo, p_hi):
            sid = int(part_space_ids[p_pos])
            if sid < 0 or sid >= n_spaces:
                continue
            s_lo = int(space_row_offsets[sid])
            s_hi = int(space_row_offsets[sid + 1])
            if s_lo >= s_hi:
                continue
            pos = _lower_bound_i32(space_row_steps, s_lo, s_hi, first_step)
            while pos < s_hi and int(space_row_steps[pos]) < stop_step:
                rid = int(space_row_rids[pos])
                if stage_suffix_mask[rid] == 0 and int(seen_stamp[rid]) != stamp:
                    seen_stamp[rid] = stamp
                    if count == cap:
                        new_cap = cap * 2
                        grown = np.empty(new_cap, dtype=np.int32)
                        grown[:cap] = rids_buf
                        rids_buf = grown
                        cap = new_cap
                    rids_buf[count] = rid
                    count += 1
                pos += 1
    return rids_buf[:count].copy(), stamp


def _intern_space_ids(
    space_to_id: dict[tuple[int, int, int], int],
    spatial_cells: Iterable[tuple[int, int, int]],
) -> np.ndarray:
    """Intern ``(q, r, z)`` spatial cells into a dense int32 table on ``_EndpointDPStatic``."""
    out: list[int] = []
    for sp in spatial_cells:
        sid = space_to_id.get(sp)
        if sid is None:
            sid = len(space_to_id)
            space_to_id[sp] = sid
        out.append(sid)
    return np.asarray(out, dtype=np.int32) if out else _EMPTY_I32


@dataclass(slots=True)
class _EndpointSpec:
    """
    Static spatial footprint or shared terminal specification for an endpoint cylinder.

    Attributes
    ------------
    - term_id (Hashable): shared terminal identifier, or None for a customer hover pad.
    - spatial_cells (frozenset[tuple[int, int, int]]): hex/level cells for non-terminal endpoints.
    - hover_s (float): hovering dwell duration in seconds.
    - dwell_s (float): vertical climb/descent dwell duration in seconds.
    """

    term_id: Hashable
    spatial_cells: frozenset[tuple[int, int, int]]
    hover_s: float
    dwell_s: float


@dataclass(slots=True)
class _EndpointDPStatic:
    """
    Price-independent static topology and cached spatial footprints for Endpoint DP on one ZetaGraph.

    Attributes
    ------------
    - cells (tuple[Cell, ...]): ordered corridor cells indexed by DP node id.
    - outgoing (tuple[tuple[object, ...], ...]): static forward topology links per node.
    - cell_ids (dict[Cell, int]): mapping from axial cell to DP node index.
    - dest_entries (tuple[tuple[int | None, Cell, int], ...]): allowed destination lanes and nodes.
    - allowed (np.ndarray): boolean turn-legality matrix of shape (n_headings, n_dirs).
    - headings (np.ndarray): incoming turn-class index produced per direction.
    - targets (np.ndarray): target DP node index per (node, dir), or -1.
    - durations (np.ndarray): integer 1s step ticks per (node, dir).
    - unique_metres (tuple[Fraction, ...]): deduplicated exact edge lengths across corridor directions.
    - edge_sources (np.ndarray): int32 source node indices per active corridor edge.
    - edge_js (np.ndarray): int32 offset direction indices per active corridor edge.
    - edge_metre_ids (np.ndarray): int32 indices into ``unique_metres`` per active corridor edge.
    - reverse (dict[int, list[tuple[int, int, object]]]): incoming edges keyed by destination node.
    - min_ticks_to_goal (np.ndarray): reverse-Dijkstra minimum ticks to any destination node.
    - distance_guard (float): whole-route geometric arithmetic guard from distance_error.
    - edge_limit (int): maximum link count bound from distance_error.
    - subpart_limit (int): upper bound on corridor subpart count per route.
    - ratio_max (Fraction): maximum ticks-per-metre ratio across all corridor links.
    - minimum_root_dist (float): smallest Euclidean origin-to-destination endpoint distance.
    - base_tick (int): earliest discrete cruise start clock index across origin lanes.
    - orig_fold_frac (dict[int | None, Fraction]): exact origin fold distance per origin lane.
    - dest_fold_frac (tuple[Fraction, ...]): exact dest fold distance per destination entry.
    - origin_endpoint (_EndpointSpec): static spatial footprint/terminal spec at origin.
    - sink_endpoint (_EndpointSpec): static spatial footprint/terminal spec at destination.
    - unconstrained_turns (bool): True when ``graph.turns is None`` and table uses one heading slot.
    - costs_by_contrib (dict[Fraction, np.ndarray]): quantized air cost matrix keyed by cost contribution.
    - fold_by_contrib (dict[Fraction, tuple[dict, dict, dict, list[int]]]): folded endpoint cache per contrib.
    - edge_footprints (dict[tuple[int, int, bool, bool], tuple | None]): lazy cached spatial subpart footprints.
    - space_to_id (dict[tuple[int, int, int], int]): dense spatial cell interning map for CSR pricing.
    - origin_space_ids (np.ndarray): interned int32 spatial cell IDs of origin endpoint.
    - sink_space_ids (np.ndarray): interned int32 spatial cell IDs of sink endpoint.
    - edge_footprint_ids (dict): lazy cached `(part_offsets, part_space_ids)` int32 CSR per edge.
    - ds_windows_cache (dict): incremental per-clock `(starts, stops)` int32 window arrays keyed by `ds`.
    - sink_period_cache (tuple[np.ndarray, np.ndarray] | None): cached sink reservation windows per tick.
    - orig_period_cache (tuple[np.ndarray, np.ndarray] | None): cached origin reservation windows per step.
    - in_corridor (np.ndarray): uint8 corridor-membership bitmap per DP cell on fast-standard topology.
    - wall_xy_boxes (np.ndarray | None): float64[M, 4] corridor-local static wall and exit-disk XY boxes.
    """

    cells: tuple[Cell, ...]
    outgoing: tuple[tuple[object, ...], ...]
    cell_ids: dict[Cell, int]
    dest_entries: tuple[tuple[int | None, Cell, int], ...]
    allowed: np.ndarray
    headings: np.ndarray
    targets: np.ndarray
    durations: np.ndarray
    unique_metres: tuple[Fraction, ...]
    edge_sources: np.ndarray
    edge_js: np.ndarray
    edge_metre_ids: np.ndarray
    reverse: dict[int, list[tuple[int, int, object]]]
    min_ticks_to_goal: np.ndarray
    distance_guard: float
    edge_limit: int
    subpart_limit: int
    ratio_max: Fraction
    minimum_root_dist: float
    base_tick: int
    orig_fold_frac: dict[int | None, Fraction]
    dest_fold_frac: tuple[Fraction, ...]
    origin_endpoint: _EndpointSpec
    sink_endpoint: _EndpointSpec
    unconstrained_turns: bool = False
    costs_by_contrib: dict[Fraction, np.ndarray] = field(default_factory=dict)
    fold_by_contrib: dict[Fraction, tuple[dict[int | None, Fraction], dict[int | None, float], dict[tuple[int | None, int | None, Cell], float], list[int]]] = field(default_factory=dict)
    edge_footprints: dict[
        tuple[int, int, bool, bool],
        tuple[tuple[float, ...], int, tuple[frozenset[tuple[int, int, int]], ...]] | None,
    ] = field(default_factory=dict)
    space_to_id: dict[tuple[int, int, int], int] = field(default_factory=dict)
    origin_space_ids: np.ndarray = field(default_factory=lambda: _EMPTY_I32)
    sink_space_ids: np.ndarray = field(default_factory=lambda: _EMPTY_I32)
    edge_footprint_ids: dict[
        tuple[int, int, bool, bool],
        tuple[np.ndarray, np.ndarray] | None,
    ] = field(default_factory=dict)
    ds_windows_cache: dict[tuple[float, ...], tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    sink_period_cache: tuple[np.ndarray, np.ndarray] | None = None
    orig_period_cache: tuple[np.ndarray, np.ndarray] | None = None
    allowed_idx: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=np.int32))
    allowed_cnt: np.ndarray = field(default_factory=lambda: _EMPTY_I32)
    allowed_seed_idx: tuple[np.ndarray, ...] = ()
    fast_standard_edges: bool = False
    qs: np.ndarray = field(default_factory=lambda: _EMPTY_I32)
    rs: np.ndarray = field(default_factory=lambda: _EMPTY_I32)
    xs: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    ys: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    preds: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=np.int32))
    edge_nsub: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=np.int8))
    edge_tkind: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=np.int8))
    edge_len0: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=np.float64))
    edge_len1: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=np.float64))
    edge_dur0: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=np.float64))
    edge_dur1: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=np.float64))
    n_nonstandard_timing: int = 0
    fast_edge_metres: np.ndarray | None = None
    fast_edge_ratios: np.ndarray | None = None
    fast_metric_id: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=np.int32))
    fast_m_nsub: np.ndarray = field(default_factory=lambda: _EMPTY_I32)
    fast_m_ticks: np.ndarray = field(default_factory=lambda: _EMPTY_I32)
    fast_m_len0: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    fast_m_len1: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    in_corridor: np.ndarray = field(default_factory=lambda: _EMPTY_U8)
    wall_xy_boxes: np.ndarray | None = None


_FOOTPRINT_TEMPLATE_CACHE: OrderedDict[
    tuple[object, ...],
    tuple[frozenset[int], np.ndarray, bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
] = OrderedDict()
_FOOTPRINT_TEMPLATE_CACHE_LIMIT = 64


def _distance_error_from_stats(
    max_length: float,
    total_edges: int,
    min_len_sum: float,
    max_nsub: int,
    coordinate: float,
    discrepancies: np.ndarray,
) -> tuple[float, int, float] | None:
    """
    Compute the exact conservative distance-rounding bound matching bound._distance_error.

    Parameters
    ------------
    - max_length (float): graph maximum admissible horizontal path length in metres.
    - total_edges (int): count of static corridor edges in the topology.
    - min_len_sum (float): minimum nominal edge length sum across all static corridor edges.
    - max_nsub (int): maximum number of subparts on any static corridor edge.
    - coordinate (float): maximum absolute spatial coordinate over endpoints, cells, and subparts.
    - discrepancies (np.ndarray): float64[:, 4] array of (sbx, ex, sby, ey) endpoint rounding deltas.

    Return
    --------
    - output (tuple[float, int, float] | None): (distance_error, edge_limit, sum_scale), or None if unsafe.
    """
    if total_edges <= 0:
        return None
    budget = float(max_length + 1e-7)
    unit = math.ulp(budget)
    if not math.isfinite(budget) or min_len_sum <= unit:
        return None
    quotient = Fraction(budget) / (Fraction(min_len_sum) - Fraction(unit))
    edge_limit = (quotient.numerator + quotient.denominator - 1) // quotient.denominator
    count = edge_limit * max_nsub
    if (count + 2) * 2.0**-53 >= 0.5:
        return None
    discrepancy = Fraction(0)
    for idx in range(discrepancies.shape[0]):
        sbx = float(discrepancies[idx, 0])
        ex = float(discrepancies[idx, 1])
        sby = float(discrepancies[idx, 2])
        ey = float(discrepancies[idx, 3])
        discrepancy = max(
            discrepancy,
            abs(Fraction(sbx) - Fraction(ex)) + abs(Fraction(sby) - Fraction(ey)),
        )

    def _up(value: float) -> float:
        """Round an already rounded scalar outward by one representable value."""
        return math.nextafter(value, math.inf)

    diameter = _up(2.0 * coordinate)
    square = _up(diameter * diameter)
    squared_norm = _up(2.0 * square)
    norm = _up(math.sqrt(squared_norm))
    if not math.isfinite(norm):
        return None
    norm_error = _up(
        math.fsum((
            _up(2.0 * math.ulp(diameter)),
            _up(math.sqrt(_up(math.fsum((_up(2.0 * math.ulp(square)), math.ulp(squared_norm)))))),
            math.ulp(norm),
        ))
    )
    sum_scale = _up(2 * (count + 2) * norm)
    error = _up(
        math.fsum((
            _up(count * unit),
            _up(2 * (count + 2) * norm_error),
            _up((count + 1) * _up(float(discrepancy))),
            _up((count + 1) * math.ulp(sum_scale)),
        ))
    )
    return (error, edge_limit, sum_scale) if math.isfinite(error) and error < budget else None


def _verified_footprint_template(
    cfg: object,
    level_z: float,
    offsets_tuple: tuple[Cell, ...],
    ground_pad_rows: bool = False,
) -> tuple[frozenset[int], np.ndarray, bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Precompute and verify translation-invariant relative cell footprints per (offset, nsub, subpart).

    Parameters
    ------------
    - cfg (SimConfig): simulator pitch, corridor dimensions, speed, and flight levels.
    - level_z (float): corridor cruise altitude in metres.
    - offsets_tuple (tuple[Cell, ...]): directed axial connection offsets for this flight graph.
    - ground_pad_rows (bool): when True, include ``level = -1`` if cruise overlaps ground band.

    Return
    --------
    - output (tuple): active_levels, uint8 template_safe[n_offsets, 3], all_templates_safe flag,
      and packed int32 template arrays (tmpl_j, tmpl_nsub, tmpl_part, tmpl_rq, tmpl_rr).
    """
    base_key: tuple[object, ...] = (
        float(cfg.nominal_speed_mps),  # type: ignore[attr-defined]
        float(cfg.dt_s),  # type: ignore[attr-defined]
        float(cfg.corridor_segment_len_m),  # type: ignore[attr-defined]
        float(cfg.corridor_width_m),  # type: ignore[attr-defined]
        float(cfg.corridor_height_m),  # type: ignore[attr-defined]
        tuple(float(h) for h in cfg.flight_levels_m),  # type: ignore[attr-defined]
        float(level_z),
        offsets_tuple,
    )
    key = (
        (*base_key, float(cfg.ground_level_m), float(cfg.ground_box_height_m))  # type: ignore[attr-defined]
        if ground_pad_rows
        else base_key
    )
    cached = _FOOTPRINT_TEMPLATE_CACHE.get(key)
    if cached is not None:
        _FOOTPRINT_TEMPLATE_CACHE.move_to_end(key)
        return cached

    pitch = float(cfg.corridor_segment_len_m)  # type: ignore[attr-defined]
    speed = float(cfg.nominal_speed_mps)  # type: ignore[attr-defined]
    radius = pitch / math.sqrt(3.0)
    row_height = pitch * math.sqrt(3.0) / 2.0
    circum_r = circumradius(cfg)  # type: ignore[arg-type]
    r_sqrt3 = circum_r * SQRT3
    r_1p5 = circum_r * 1.5

    tmpl_safe = np.zeros((len(offsets_tuple), 3), dtype=np.uint8)
    all_safe = True
    entries: list[tuple[int, int, int, int, int]] = []
    active_levels_set: set[int] = set()

    for j, (oq, or_) in enumerate(offsets_tuple):
        bx = r_sqrt3 * (float(oq) + float(or_) / 2.0)
        by = r_1p5 * float(or_)
        for nsub in (1, 2):
            safe = True
            pair_entries: list[tuple[int, int, int, int, int]] = []
            for k in range(1, nsub + 1):
                f0, f1 = (k - 1) / nsub, k / nsub
                sa = (f0 * bx, f0 * by, float(level_z))
                sb = (f1 * bx, f1 * by, float(level_z))
                hx, hy = sb[0] - sa[0], sb[1] - sa[1]
                dur = max(math.sqrt(hx * hx + hy * hy) / speed, 1e-3)
                shape = corridor_segment_volume(sa, 0.0, sb, dur, cfg).shape  # type: ignore[arg-type]
                xmin, ymin, zmin, xmax, ymax, zmax = shape.flat_aabb()
                if (
                    ground_pad_rows
                    and zmin <= cfg.ground_level_m + cfg.ground_box_height_m + 1e-8  # type: ignore[attr-defined]
                    and zmax >= cfg.ground_level_m - 1e-8  # type: ignore[attr-defined]
                ):
                    active_levels_set.add(-1)
                for level, height in enumerate(cfg.flight_levels_m):  # type: ignore[attr-defined]
                    if (
                        height + cfg.corridor_height_m / 2.0 >= zmin - 1e-8  # type: ignore[attr-defined]
                        and height - cfg.corridor_height_m / 2.0 <= zmax + 1e-8  # type: ignore[attr-defined]
                    ):
                        active_levels_set.add(level)
                vertices = [
                    tuple(
                        shape.center[i]
                        + sum(shape.rot[3 * i + c] * (signs[c] * shape.extents[c] / 2.0) for c in range(3))
                        for i in range(2)
                    )
                    for signs in itertools.product((-1, 1), repeat=3)
                ]
                poly = MultiPoint(vertices).convex_hull
                r_lo = math.floor((ymin - radius) / row_height) - 2
                r_hi = math.ceil((ymax + radius) / row_height) + 3
                for rr in range(r_lo, r_hi):
                    q_lo = math.floor((xmin - radius) / pitch - rr / 2.0) - 2
                    q_hi = math.ceil((xmax + radius) / pitch - rr / 2.0) + 3
                    for rq in range(q_lo, q_hi):
                        hex_poly = _hex_polygon(rq, rr, pitch)
                        dist = hex_poly.distance(poly)
                        if dist > 1e-8 + 1e-4:
                            continue
                        if hex_poly.buffer(-1e-4).intersects(poly):
                            pair_entries.append((j, nsub, k - 1, rq, rr))
                        else:
                            safe = False
                            break
                    if not safe:
                        break
                if not safe:
                    break
            if safe:
                tmpl_safe[j, nsub] = 1
                entries.extend(pair_entries)
            else:
                all_safe = False

    if entries:
        arr = np.asarray(entries, dtype=np.int32)
        tmpl_j = np.ascontiguousarray(arr[:, 0])
        tmpl_nsub = np.ascontiguousarray(arr[:, 1])
        tmpl_part = np.ascontiguousarray(arr[:, 2])
        tmpl_rq = np.ascontiguousarray(arr[:, 3])
        tmpl_rr = np.ascontiguousarray(arr[:, 4])
    else:
        empty_i32 = np.zeros(0, dtype=np.int32)
        tmpl_j = empty_i32
        tmpl_nsub = empty_i32
        tmpl_part = empty_i32
        tmpl_rq = empty_i32
        tmpl_rr = empty_i32

    result = (
        frozenset(active_levels_set),
        tmpl_safe,
        all_safe,
        tmpl_j,
        tmpl_nsub,
        tmpl_part,
        tmpl_rq,
        tmpl_rr,
    )
    _FOOTPRINT_TEMPLATE_CACHE[key] = result
    if len(_FOOTPRINT_TEMPLATE_CACHE) > _FOOTPRINT_TEMPLATE_CACHE_LIMIT:
        _FOOTPRINT_TEMPLATE_CACHE.popitem(last=False)
    return result


def _endpoint_spec(graph: ZetaGraph, origin: bool) -> _EndpointSpec:
    """
    Validate and extract static spatial footprint or terminal metadata for one endpoint.

    Parameters
    ------------
    - graph (ZetaGraph): flight graph owning endpoint geometry and protected terminals.
    - origin (bool): True to extract the origin endpoint, False for the destination endpoint.

    Return
    --------
    - output (_EndpointSpec): static spatial footprint and dwell durations for the endpoint.
    """
    fg, cfg = graph.fg, graph.cfg
    point, term = (
        (fg.request.origin, fg.origin_terminal)
        if origin
        else (fg.request.dest, fg.dest_terminal)
    )
    dwell_s = float(column_dwell_s(point, term, cfg, fg.levels[0]))
    hover_s = float(cfg.hover_time_s)
    if term is not None:
        _require(term.id in graph.protected, "unprotected_terminal")
        graph.row_index.cap(RowKey.term(term.id, 0))
        return _EndpointSpec(term.id, frozenset(), hover_s, dwell_s)
    radius = cfg.effective_hover_radius_m
    shape = CylinderSpec(
        cx=float(point[0]),
        cy=float(point[1]),
        radius=radius,
        z_lo=cfg.ground_level_m,
        z_hi=cfg.airspace_ceiling_m,
    )
    spatial = (
        get_footprint(shape, cfg, ground_pad_rows=graph.fg.ground_pad_rows)
        if graph.options.leg_cache
        else volume_spatial_cells(shape, cfg, ground_pad_rows=graph.fg.ground_pad_rows)
    )
    return _EndpointSpec(None, spatial, hover_s, dwell_s)


def _has_base_topology_methods(graph: ZetaGraph) -> bool:
    """
    Return whether ``graph`` inherits unoverridden ``point`` and ``neighbors`` methods.

    Parameters
    ------------
    - graph (ZetaGraph): flight graph inspected for fast static DP topology building.

    Return
    --------
    - output (bool): True when ``graph`` is a ``ZetaGraph`` using base ``point`` and ``neighbors``.
    """
    from .search import ZetaGraph as _ZetaGraph

    if not isinstance(graph, _ZetaGraph):
        return False
    cls = type(graph)
    gdict = graph.__dict__
    return (
        cls.point is _ZetaGraph.point
        and cls.neighbors is _ZetaGraph.neighbors
        and "point" not in gdict
        and "neighbors" not in gdict
    )


def _has_base_wall_methods(graph: ZetaGraph) -> bool:
    """
    Return whether ``graph`` inherits unoverridden geometry, wall, and exit-disk checks.

    Parameters
    ------------
    - graph (ZetaGraph): flight graph inspected for wall-AABB blocked-edge prefiltering.

    Return
    --------
    - output (bool): True when ``parts``, ``_hits_static_wall``, and ``_cuts_own_disk`` are base.
    """
    from .search import ZetaGraph as _ZetaGraph

    if not _has_base_topology_methods(graph):
        return False
    cls = type(graph)
    gdict = graph.__dict__
    return (
        cls.parts is _ZetaGraph.parts
        and cls._hits_static_wall is _ZetaGraph._hits_static_wall
        and cls._cuts_own_disk is _ZetaGraph._cuts_own_disk
        and "parts" not in gdict
        and "_hits_static_wall" not in gdict
        and "_cuts_own_disk" not in gdict
    )


def _has_custom_endpoint_rows(graph: ZetaGraph) -> bool:
    """Return whether ``graph`` overrides base ``endpoint`` or ``rows`` claim construction."""
    from .search import ZetaGraph as _ZetaGraph

    cls = type(graph)
    gdict = graph.__dict__
    return (
        cls.endpoint is not _ZetaGraph.endpoint
        or cls.rows is not _ZetaGraph.rows
        or "endpoint" in gdict
        or "rows" in gdict
    )


def _dp_options_key(graph: ZetaGraph) -> tuple[object, ...]:
    """
    Build a cache key covering every ZetaOptions and validator knob affecting DP topology.

    Parameters
    ------------
    - graph (ZetaGraph): flight graph whose search options and validator determine DP structure.

    Return
    --------
    - output (tuple[object, ...]): hashable key invalidating ``_EndpointDPStatic`` on option changes.
    """
    opt = graph.options
    gdict = graph.__dict__
    return (
        opt.connection_mode,
        opt.connection_radius_m,
        opt.forward_cruise,
        opt.turn_below_90,
        opt.arrival_snap_s,
        opt.speed_fraction,
        opt.leg_cache,
        float(graph.cfg.dt_s),
        float(graph.cfg.time_buffer_s),
        bool(graph.fg.ground_pad_rows),
        _has_base_topology_methods(graph),
        _has_base_wall_methods(graph),
        id(gdict["point"]) if "point" in gdict else None,
        id(gdict["neighbors"]) if "neighbors" in gdict else None,
        id(gdict["parts"]) if "parts" in gdict else None,
        id(gdict["_hits_static_wall"]) if "_hits_static_wall" in gdict else None,
        id(gdict["_cuts_own_disk"]) if "_cuts_own_disk" in gdict else None,
    )


def _cached_static_dp(graph: ZetaGraph) -> _EndpointDPStatic | None:
    """
    Return cached static DP topology for ``graph`` or re-raise a cached static decline reason.

    Parameters
    ------------
    - graph (ZetaGraph): flight graph owning ``_endpoint_dp_static``.

    Return
    --------
    - output (_EndpointDPStatic | None): cached static DP object on hit, or None on miss.
    """
    key = _dp_options_key(graph)
    cached_entry = getattr(graph, "_endpoint_dp_static", None)
    if isinstance(cached_entry, tuple) and len(cached_entry) == 2 and cached_entry[0] == key:
        payload = cached_entry[1]
        if isinstance(payload, str):
            raise _DeclineEndpointDP(payload)
        if isinstance(payload, _EndpointDPStatic):
            return payload
    return None


def _validate_static_dp_header(graph: ZetaGraph) -> None:
    """
    Validate graph-level Endpoint DP eligibility checks prior to building corridor topology.

    Parameters
    ------------
    - graph (ZetaGraph): flight graph owning endpoints, options, and turn classes.

    Return
    --------
    - output (None): raises ``_DeclineEndpointDP`` if any static prerequisite fails.
    """
    fg, cfg, options = graph.fg, graph.cfg, graph.options
    _require(len(fg.levels) == 1, "unsupported_levels")
    _require(
        not (
            fg.origin_terminal is not None
            and fg.dest_terminal is not None
            and fg.origin_terminal.id == fg.dest_terminal.id
        ),
        "shared_origin_dest_terminal",
    )
    _require(bool(graph.origins) and bool(graph.destinations), "unsupported_endpoints")
    if fg.origin_terminal is None:
        _require(len(graph.origins) == 1 and graph.origins[0][0] is None, "unsupported_endpoints")
    if fg.dest_terminal is None:
        _require(len(graph.destinations) == 1 and graph.destinations[0][0] is None, "unsupported_endpoints")
    _require((cfg.dt_s, cfg.time_buffer_s) == (4, 4), "unsupported_dt_or_buffer")
    _require((options.arrival_snap_s, options.speed_fraction) == (1.0, 0.05), "unsupported_arrival_snap")
    _require(math.isfinite(graph.reference) and graph.reference > 0.0, "nonpositive_reference")
    _require(math.isfinite(graph.max_length) and 0.0 < graph.max_length < 2**16, "max_length_out_of_range")

    if fg.origin_terminal is not None:
        roots = [graph.point(cell) for _, cell, _ in graph.origins]
        min_exit = exit_radius(fg.origin_terminal, cfg)
        _require(
            all(math.dist(root[:2], fg.request.origin[:2]) >= min_exit for root in roots),
            "origin_inside_exit_radius",
        )
    if fg.dest_terminal is not None:
        dest_pts = [graph.point(cell) for _, cell in graph.destinations]
        min_dest_exit = exit_radius(fg.dest_terminal, cfg)
        _require(
            all(math.dist(pt[:2], fg.request.dest[:2]) >= min_dest_exit for pt in dest_pts),
            "dest_inside_exit_radius",
        )
    _require(
        all(graph.fold_length(oi, di) is not None for oi, _, _ in graph.origins for di, _ in graph.destinations),
        "fold_not_retained",
    )


def _get_static_dp(
    graph: ZetaGraph, deadline: float | None, *, header_validated: bool = False,
) -> _EndpointDPStatic:
    """
    Validate graph eligibility and reuse price-independent DP topology across LP rounds.

    Parameters
    ------------
    - graph (ZetaGraph): flight graph and exact reservation/timing authority.
    - deadline (float | None): monotonic cutoff shared with pricing.
    - header_validated (bool): True when caller already ran ``_validate_static_dp_header``.

    Return
    --------
    - output (_EndpointDPStatic): validated static DP topology, edge durations/lengths, and caches.
    """
    cached = _cached_static_dp(graph)
    if cached is not None:
        return cached
    key = _dp_options_key(graph)
    try:
        return _build_static_dp(graph, key, deadline, header_validated=header_validated)
    except _DeclineEndpointDP as exc:
        graph._endpoint_dp_static = (key, str(exc))  # type: ignore[attr-defined]
        raise


def _build_static_dp(
    graph: ZetaGraph,
    key: tuple[object, ...],
    deadline: float | None,
    *,
    header_validated: bool = False,
) -> _EndpointDPStatic:
    """Build and cache validated price-independent Endpoint DP topology for ``graph``."""
    fg, cfg, options = graph.fg, graph.cfg, graph.options
    if not header_validated:
        _validate_static_dp_header(graph)

    offsets_tuple = graph._offsets
    offsets = {offset: k for k, offset in enumerate(offsets_tuple)}
    unconstrained_turns = graph.turns is None
    if unconstrained_turns:
        allowed = np.ones((1, len(offsets)), dtype=np.bool_)
        headings = np.zeros(len(offsets), dtype=np.int64)
    else:
        assert graph.turns is not None
        # Class 0 is unconstrained (roots/sinks); every cruise link produces a positive TurnClasses index 1..count-1.
        allowed = np.asarray(
            [[offset in choices for offset in offsets] for choices in graph.turns.allowed[1:]],
            dtype=np.bool_,
        )
        headings = np.asarray([graph.turns.classes[offset] - 1 for offset in offsets], dtype=np.int64)
        _require(allowed.shape[0] > 0 and bool(np.all(headings >= 0)), "invalid_turn_classes")
    n_offsets_cnt = len(offsets_tuple)
    n_headings_cnt = int(allowed.shape[0])
    allowed_idx = np.full((n_offsets_cnt, n_headings_cnt), -1, dtype=np.int32)
    allowed_cnt = np.zeros(n_offsets_cnt, dtype=np.int32)
    allowed_seed_idx_list: list[np.ndarray] = []
    for j_idx in range(n_offsets_cnt):
        valid_h = np.flatnonzero(allowed[:, j_idx]).astype(np.int32)
        allowed_seed_idx_list.append(valid_h)
        allowed_cnt[j_idx] = len(valid_h)
        if len(valid_h) > 0:
            allowed_idx[j_idx, : len(valid_h)] = valid_h
    allowed_seed_idx = tuple(allowed_seed_idx_list)

    use_fast_static = _has_base_topology_methods(graph)
    fast_standard_edges = False
    outgoing: tuple[tuple[object, ...], ...] = ()
    reverse: defaultdict[int, list[tuple[int, int, object]]] = defaultdict(list)
    unique_metres: list[Fraction] = []
    edge_sources_arr = _EMPTY_I32
    edge_js_arr = _EMPTY_I32
    edge_metre_ids_arr = _EMPTY_I32
    qs_arr = _EMPTY_I32
    rs_arr = _EMPTY_I32
    xs_arr = np.empty(0, dtype=np.float64)
    ys_arr = np.empty(0, dtype=np.float64)
    preds_arr = np.empty((0, 0), dtype=np.int32)
    edge_nsub_arr = np.empty((0, 0), dtype=np.int8)
    edge_tkind_arr = np.empty((0, 0), dtype=np.int8)
    edge_len0_arr = np.empty((0, 0), dtype=np.float64)
    edge_len1_arr = np.empty((0, 0), dtype=np.float64)
    edge_dur0_arr = np.empty((0, 0), dtype=np.float64)
    edge_dur1_arr = np.empty((0, 0), dtype=np.float64)
    n_nonstandard_timing = 0
    fast_metric_id = np.empty((0, 0), dtype=np.int32)
    fast_m_nsub = _EMPTY_I32
    fast_m_ticks = _EMPTY_I32
    fast_m_len0 = np.empty(0, dtype=np.float64)
    fast_m_len1 = np.empty(0, dtype=np.float64)
    in_corridor_arr = _EMPTY_U8
    wall_xy_boxes: np.ndarray | None = None

    if use_fast_static:
        _check_deadline(deadline)
        corridor_set = graph.cells
        fast_cells = tuple(
            sorted(
                corridor_set
                | {cell for _, cell, _ in graph.origins}
                | {cell for _, cell in graph.destinations}
            )
        )
        fast_cell_ids = {cell: k for k, cell in enumerate(fast_cells)}
        qs_arr = np.asarray([c[0] for c in fast_cells], dtype=np.int32)
        rs_arr = np.asarray([c[1] for c in fast_cells], dtype=np.int32)
        in_corridor = np.asarray([1 if c in corridor_set else 0 for c in fast_cells], dtype=np.uint8)
        off_q = np.asarray([dq for dq, _ in offsets_tuple], dtype=np.int32)
        off_r = np.asarray([dr for _, dr in offsets_tuple], dtype=np.int32)
        level_z = float(fg.levels[0])
        circum_r = float(circumradius(cfg))
        init_max_coord = max(
            [abs(float(v)) for pt in (fg.request.origin, fg.request.dest) for v in pt]
            + ([abs(level_z)] if fast_cells else [0.0])
        )
        (
            first_err,
            xs_arr,
            ys_arr,
            targets,
            preds_arr,
            durations,
            edge_nsub_arr,
            edge_tkind_arr,
            edge_len0_arr,
            edge_len1_arr,
            edge_dur0_arr,
            edge_dur1_arr,
            fast_metric_id,
            fast_m_nsub,
            fast_m_ticks,
            fast_m_len0,
            fast_m_len1,
            discrepancies,
            total_edges,
            min_len_sum,
            max_nsub,
            coordinate,
            n_nonstandard_timing,
        ) = _prepare_dp_topology_kernel(
            qs_arr,
            rs_arr,
            in_corridor,
            off_q,
            off_r,
            circum_r,
            SQRT3,
            float(cfg.corridor_segment_len_m),
            float(cfg.nominal_speed_mps),
            1.0 + options.speed_fraction,
            1.0 - options.speed_fraction,
            init_max_coord,
        )
        if first_err in (0, 3, 4, 5, 6):
            dist_err_info = _distance_error_from_stats(
                graph.max_length, total_edges, min_len_sum, max_nsub, coordinate, discrepancies,
            )
            _require(dist_err_info is not None, "unsupported_distance_guard")
            assert dist_err_info is not None
            distance_guard, edge_limit, _ = dist_err_info
            _require(edge_limit < 256, "edge_limit_exceeded")
            if first_err != 0:
                err_reasons = {
                    3: "speed_upper_margin",
                    4: "speed_lower_margin",
                    5: "noncanonical_edge_lengths",
                    6: "noncanonical_edge_endpoints",
                }
                _require(False, err_reasons[first_err])
            cells = fast_cells
            cell_ids = fast_cell_ids
            dest_entries_list: list[tuple[int | None, Cell, int]] = []
            for di, d_cell in graph.destinations:
                _require(d_cell in cell_ids, "unreachable_target_cell")
                dest_entries_list.append((di, d_cell, cell_ids[d_cell]))
            dest_entries = tuple(dest_entries_list)
            ratio_max = Fraction(0)
            min_subpart = math.inf
            for m_i in range(int(fast_m_nsub.shape[0])):
                nsub_i = int(fast_m_nsub[m_i])
                ticks_i = int(fast_m_ticks[m_i])
                l0 = float(fast_m_len0[m_i])
                l1 = float(fast_m_len1[m_i])
                if l0 < min_subpart:
                    min_subpart = l0
                if nsub_i == 2 and l1 < min_subpart:
                    min_subpart = l1
                metres = Fraction(l0) if nsub_i == 1 else Fraction(l0) + Fraction(l1)
                _require(metres > 0, "empty_corridor_edges")
                edge_ratio = ticks_i / metres
                if edge_ratio > ratio_max:
                    ratio_max = edge_ratio
            _require(math.isfinite(min_subpart) and min_subpart > 0.0, "empty_corridor_edges")
            _require(ratio_max > 0, "empty_corridor_edges")
            _require(distance_guard > 2 * edge_limit * math.ulp(graph.max_length + 1e-7), "insufficient_distance_guard")
            subpart_limit = max(2 * edge_limit, math.ceil((graph.max_length + 1e-7) / min_subpart))
            dest_nodes_arr = np.asarray([dest_node for _, _, dest_node in dest_entries], dtype=np.int32)
            min_ticks_to_goal = _reverse_dp_min_ticks_kernel(preds_arr, durations, dest_nodes_arr)
            in_corridor_arr = in_corridor
            max_xy = max(
                float(np.max(np.abs(xs_arr))) if xs_arr.size else 0.0,
                float(np.max(np.abs(ys_arr))) if ys_arr.size else 0.0,
                abs(level_z),
                1.0,
            )
            coord_ulp = 16.0 * math.ulp(max_xy)
            wall_pad = abs(float(cfg.corridor_width_m)) + 1.0 + coord_ulp
            z_pad = 0.5 * abs(float(cfg.corridor_height_m)) + 1.0 + coord_ulp
            wall_bounds = getattr(fg._wall_index, "all_bounds", None)
            if wall_bounds is not None and xs_arr.size > 0:
                cx_min = float(xs_arr.min()) - wall_pad
                cx_max = float(xs_arr.max()) + wall_pad
                cy_min = float(ys_arr.min()) - wall_pad
                cy_max = float(ys_arr.max()) + wall_pad
                z_lo_c = level_z - z_pad
                z_hi_c = level_z + z_pad
                obs_list: list[tuple[float, float, float, float]] = []
                for _w_vol, bnd in wall_bounds:
                    wx0, wy0, wz0, wx1, wy1, wz1 = (
                        float(bnd[0]), float(bnd[1]), float(bnd[2]),
                        float(bnd[3]), float(bnd[4]), float(bnd[5]),
                    )
                    if (
                        wz1 >= z_lo_c and wz0 <= z_hi_c
                        and wx1 >= cx_min and wx0 <= cx_max
                        and wy1 >= cy_min and wy0 <= cy_max
                    ):
                        obs_list.append((wx0, wy0, wx1, wy1))
                for center, term in (
                    (fg.request.origin, fg.origin_terminal),
                    (fg.request.dest, fg.dest_terminal),
                ):
                    if term is not None:
                        r_ex = float(exit_radius(term, cfg)) + coord_ulp
                        ox0 = float(center[0]) - r_ex
                        oy0 = float(center[1]) - r_ex
                        ox1 = float(center[0]) + r_ex
                        oy1 = float(center[1]) + r_ex
                        if ox1 >= cx_min and ox0 <= cx_max and oy1 >= cy_min and oy0 <= cy_max:
                            obs_list.append((ox0, oy0, ox1, oy1))
                wall_xy_boxes = (
                    np.asarray(obs_list, dtype=np.float64)
                    if obs_list
                    else np.empty((0, 4), dtype=np.float64)
                )
            elif wall_bounds is not None:
                wall_xy_boxes = np.empty((0, 4), dtype=np.float64)
            fast_standard_edges = True

    if not fast_standard_edges:
        static = geometry(graph, None, deadline)
        if static is None:
            raise TimeoutError("Endpoint DP topology preparation exceeded the pricing deadline")
        cells, outgoing = static
        dist_err_info = distance_error(graph, cells, outgoing)
        _require(dist_err_info is not None, "unsupported_distance_guard")
        assert dist_err_info is not None
        distance_guard, edge_limit, _ = dist_err_info
        _require(edge_limit < 256, "edge_limit_exceeded")

        cell_ids = {cell: k for k, cell in enumerate(cells)}
        dest_entries_list = []
        for di, d_cell in graph.destinations:
            _require(d_cell in cell_ids, "unreachable_target_cell")
            dest_entries_list.append((di, d_cell, cell_ids[d_cell]))
        dest_entries = tuple(dest_entries_list)
        targets = np.full((len(cells), len(offsets)), -1, dtype=np.int32)
        durations = np.zeros_like(targets)
        step_ticks_by_durs: dict[tuple[float, ...], int] = {}
        metre_id_by_lengths: dict[tuple[float, ...], int] = {}
        ratio_by_pair: dict[tuple[int, int], Fraction] = {}
        edge_sources_list: list[int] = []
        edge_js_list: list[int] = []
        edge_metre_id_list: list[int] = []
        edges_by_subcount: dict[int, tuple[list[int], list[int], list[tuple[float, ...]]]] = {}
        ratio_max = Fraction(0)
        min_subpart = math.inf
        saw_edge = False
        for source, edges in enumerate(outgoing):
            _check_deadline(deadline)
            x, y = cells[source]
            for edge in edges:
                saw_edge = True
                end = edge.target
                offset = (cells[end][0] - x, cells[end][1] - y)
                j = offsets[offset]
                durs = edge.durations
                step_ticks = step_ticks_by_durs.get(durs)
                if step_ticks is None:
                    _require(len(durs) >= 1, "unexpected_edge_subparts")
                    nominal = math.fsum(durs)
                    step_ticks = round(nominal)
                    _require(
                        step_ticks >= 1 and abs(nominal - step_ticks) < 0.5 - 1e-3,
                        "non_integer_edge_ticks",
                    )
                    _require(
                        nominal / (1.0 + options.speed_fraction) < step_ticks - 1e-3,
                        "speed_upper_margin",
                    )
                    _require(
                        nominal / (1.0 - options.speed_fraction) > step_ticks + 1e-3,
                        "speed_lower_margin",
                    )
                    step_ticks_by_durs[durs] = step_ticks
                lens = edge.lengths
                count = len(lens)
                m_id = metre_id_by_lengths.get(lens)
                if m_id is None:
                    _require(count >= 1, "unexpected_edge_subparts")
                    for l_val in lens:
                        if l_val < min_subpart:
                            min_subpart = l_val
                    metres = sum(map(Fraction, lens))
                    _require(metres > 0, "empty_corridor_edges")
                    m_id = len(unique_metres)
                    unique_metres.append(metres)
                    metre_id_by_lengths[lens] = m_id
                pair_key = (step_ticks, m_id)
                ratio = ratio_by_pair.get(pair_key)
                if ratio is None:
                    ratio = step_ticks / unique_metres[m_id]
                    ratio_by_pair[pair_key] = ratio
                if ratio > ratio_max:
                    ratio_max = ratio
                targets[source, j] = end
                durations[source, j] = step_ticks
                edge_sources_list.append(source)
                edge_js_list.append(j)
                edge_metre_id_list.append(m_id)
                reverse[end].append((source, j, edge))
                bucket = edges_by_subcount.get(count)
                if bucket is None:
                    bucket = ([], [], [])
                    edges_by_subcount[count] = bucket
                bucket[0].append(source)
                bucket[1].append(end)
                bucket[2].append(lens)

        if not saw_edge:
            min_subpart = 0.0
        _require(math.isfinite(min_subpart) and min_subpart > 0.0, "empty_corridor_edges")
        subpart_limit = max(2 * edge_limit, math.ceil((graph.max_length + 1e-7) / min_subpart))
        if edges_by_subcount:
            cell_xy = np.asarray([graph.point(c)[:2] for c in cells], dtype=np.float64)
            for count, (src_list, dst_list, len_list) in edges_by_subcount.items():
                _check_deadline(deadline)
                src_arr = np.asarray(src_list, dtype=np.int32)
                dst_arr = np.asarray(dst_list, dtype=np.int32)
                starts = cell_xy[src_arr]
                ends = cell_xy[dst_arr]
                deltas = ends - starts
                fracs = (np.arange(count + 1, dtype=np.float64) / float(count))[None, :, None]
                canonical_pts = starts[:, None, :] + fracs * deltas[:, None, :]
                _require(
                    bool(
                        np.array_equal(canonical_pts[:, 0, :], starts)
                        and np.array_equal(canonical_pts[:, -1, :], ends)
                    ),
                    "noncanonical_edge_endpoints",
                )
                canonical_parts = np.linalg.norm(np.diff(canonical_pts, axis=1), axis=2)
                expected_lens = np.asarray(len_list, dtype=np.float64)
                _require(bool(np.array_equal(canonical_parts, expected_lens)), "noncanonical_edge_lengths")

        _require(ratio_max > 0, "empty_corridor_edges")
        _require(distance_guard > 2 * edge_limit * math.ulp(graph.max_length + 1e-7), "insufficient_distance_guard")
        edge_sources_arr = np.asarray(edge_sources_list, dtype=np.int32)
        edge_js_arr = np.asarray(edge_js_list, dtype=np.int32)
        edge_metre_ids_arr = np.asarray(edge_metre_id_list, dtype=np.int32)

        # Compute exact static reverse minimum ticks to any destination node for goal-cone skipping.
        min_ticks_to_goal = np.full(len(cells), _INF_TICKS, dtype=np.int32)
        pq: list[tuple[int, int]] = []
        for _, _, dest_node in dest_entries:
            if min_ticks_to_goal[dest_node] > 0:
                min_ticks_to_goal[dest_node] = 0
                heapq.heappush(pq, (0, dest_node))
        while pq:
            d_cur, node = heapq.heappop(pq)
            if d_cur > int(min_ticks_to_goal[node]):
                continue
            for source, j, _ in reverse.get(node, ()):
                cand_t = d_cur + int(durations[source, j])
                if cand_t < int(min_ticks_to_goal[source]):
                    min_ticks_to_goal[source] = cand_t
                    heapq.heappush(pq, (cand_t, source))

    base_tick = (fg.base_step + fg.takeoff_steps[0] + min(steps for _, _, steps in graph.origins)) * 4
    minimum_root_dist = min(
        math.dist(graph.point(o_cell), graph.point(d_cell))
        for _, o_cell, _ in graph.origins
        for _, d_cell in graph.destinations
    )

    orig_fold_frac: dict[int | None, Fraction] = {}
    dest_fold_frac_list: list[Fraction] = []
    orig_xy = np.asarray(fg.request.origin, float)[:2]
    dest_xy = np.asarray(fg.request.dest, float)[:2]
    ref_dest_pt = np.asarray(graph.point(dest_entries[0][1]))
    ref_start_pt = np.asarray(graph.point(graph.origins[0][1]))
    for oi, start, _ in graph.origins:
        start_pt = np.asarray(graph.point(start))
        if fg.origin_terminal is None:
            o_dist = float(np.linalg.norm(np.asarray([start_pt[:2] - orig_xy]), axis=1)[0])
        else:
            folded_o = fold_corners_to_columns(
                [start_pt, ref_dest_pt], fg.request.origin, fg.request.dest,
                fg.origin_terminal, None, cfg,
            )
            _require(
                len(folded_o) == 3 and np.array_equal(folded_o[1], start_pt),
                "unexpected_endpoint_fold",
            )
            o_dist = float(np.linalg.norm(np.asarray([folded_o[0][:2] - start_pt[:2]]), axis=1)[0])
        orig_fold_frac[oi] = Fraction(o_dist)
    for _d_idx, (_di, goal_cell, _) in enumerate(dest_entries):
        goal_pt = np.asarray(graph.point(goal_cell))
        if fg.dest_terminal is None:
            d_dist = float(np.linalg.norm(np.asarray([dest_xy - goal_pt[:2]]), axis=1)[0])
        else:
            folded_d = fold_corners_to_columns(
                [ref_start_pt, goal_pt], fg.request.origin, fg.request.dest,
                None, fg.dest_terminal, cfg,
            )
            _require(
                len(folded_d) == 3 and np.array_equal(folded_d[1], goal_pt),
                "unexpected_endpoint_fold",
            )
            d_dist = float(np.linalg.norm(np.asarray([folded_d[2][:2] - goal_pt[:2]]), axis=1)[0])
        dest_fold_frac_list.append(Fraction(d_dist))
    if fg.origin_terminal is not None and fg.dest_terminal is not None:
        for _oi, start, _ in graph.origins:
            start_pt = np.asarray(graph.point(start))
            for _di, goal_cell, _ in dest_entries:
                goal_pt = np.asarray(graph.point(goal_cell))
                folded_both = fold_corners_to_columns(
                    [start_pt, goal_pt], fg.request.origin, fg.request.dest,
                    fg.origin_terminal, fg.dest_terminal, cfg,
                )
                expected_len = 4
                s_idx = 1
                _require(
                    len(folded_both) == expected_len
                    and np.array_equal(folded_both[s_idx], start_pt)
                    and np.array_equal(folded_both[s_idx + 1], goal_pt),
                    "unexpected_endpoint_fold",
                )

    origin_endpoint = _endpoint_spec(graph, origin=True)
    sink_endpoint = _endpoint_spec(graph, origin=False)
    space_to_id: dict[tuple[int, int, int], int] = {}
    origin_space_ids = (
        _EMPTY_I32
        if origin_endpoint.term_id is not None
        else _intern_space_ids(space_to_id, origin_endpoint.spatial_cells)
    )
    sink_space_ids = (
        _EMPTY_I32
        if sink_endpoint.term_id is not None
        else _intern_space_ids(space_to_id, sink_endpoint.spatial_cells)
    )
    _check_deadline(deadline)

    result = _EndpointDPStatic(
        cells=cells,
        outgoing=outgoing,
        cell_ids=cell_ids,
        dest_entries=dest_entries,
        allowed=allowed,
        headings=headings,
        targets=targets,
        durations=durations,
        unique_metres=tuple(unique_metres),
        edge_sources=edge_sources_arr,
        edge_js=edge_js_arr,
        edge_metre_ids=edge_metre_ids_arr,
        reverse=dict(reverse),
        min_ticks_to_goal=min_ticks_to_goal,
        distance_guard=distance_guard,
        edge_limit=edge_limit,
        subpart_limit=subpart_limit,
        ratio_max=ratio_max,
        minimum_root_dist=minimum_root_dist,
        base_tick=base_tick,
        orig_fold_frac=orig_fold_frac,
        dest_fold_frac=tuple(dest_fold_frac_list),
        origin_endpoint=origin_endpoint,
        sink_endpoint=sink_endpoint,
        unconstrained_turns=unconstrained_turns,
        space_to_id=space_to_id,
        origin_space_ids=origin_space_ids,
        sink_space_ids=sink_space_ids,
        allowed_idx=allowed_idx,
        allowed_cnt=allowed_cnt,
        allowed_seed_idx=allowed_seed_idx,
        fast_standard_edges=fast_standard_edges,
        qs=qs_arr,
        rs=rs_arr,
        xs=xs_arr,
        ys=ys_arr,
        preds=preds_arr,
        edge_nsub=edge_nsub_arr,
        edge_tkind=edge_tkind_arr,
        edge_len0=edge_len0_arr,
        edge_len1=edge_len1_arr,
        edge_dur0=edge_dur0_arr,
        edge_dur1=edge_dur1_arr,
        n_nonstandard_timing=n_nonstandard_timing,
        fast_metric_id=fast_metric_id,
        fast_m_nsub=fast_m_nsub,
        fast_m_ticks=fast_m_ticks,
        fast_m_len0=fast_m_len0,
        fast_m_len1=fast_m_len1,
        in_corridor=in_corridor_arr,
        wall_xy_boxes=wall_xy_boxes,
    )
    graph._endpoint_dp_static = (key, result)  # type: ignore[attr-defined]
    return result


def _static_edge_footprints(
    graph: ZetaGraph,
    dp_static: _EndpointDPStatic,
    source: int,
    end: int,
    is_first: bool,
    is_last: bool,
) -> tuple[tuple[float, ...], int, tuple[frozenset[tuple[int, int, int]], ...]] | None:
    """
    Return cached durations, step ticks, and subpart spatial footprints for one DP directed link.

    Parameters
    ------------
    - graph (ZetaGraph): flight graph owning corridor geometry and wall checks.
    - dp_static (_EndpointDPStatic): static topology and persistent edge-footprint cache.
    - source (int): source DP node index.
    - end (int): target DP node index.
    - is_first (bool): whether this link starts a route at an origin lane.
    - is_last (bool): whether this link terminates a route at a destination lane.

    Return
    --------
    - output (tuple | None): ``(durations, step_ticks, footprints)`` or None if edge is forbidden.
    """
    key = (source, end, is_first, is_last)
    if key in dp_static.edge_footprints:
        return dp_static.edge_footprints[key]
    parts = graph.parts(dp_static.cells[source], dp_static.cells[end], is_first, is_last)
    if parts is None:
        dp_static.edge_footprints[key] = None
        dp_static.edge_footprint_ids[key] = None
        return None
    ds = tuple(part.duration for part in parts)
    if dp_static.fast_standard_edges:
        dx, dy = dp_static.cells[end][0] - dp_static.cells[source][0], dp_static.cells[end][1] - dp_static.cells[source][1]
        edge_j = graph._offsets.index((dx, dy))
        if int(dp_static.edge_nsub[source, edge_j]) == 1:
            exp_ds: tuple[float, ...] = (float(dp_static.edge_dur0[source, edge_j]),)
            exp_lens: tuple[float, ...] = (float(dp_static.edge_len0[source, edge_j]),)
        else:
            exp_ds = (float(dp_static.edge_dur0[source, edge_j]), float(dp_static.edge_dur1[source, edge_j]))
            exp_lens = (float(dp_static.edge_len0[source, edge_j]), float(dp_static.edge_len1[source, edge_j]))
        _require(
            ds == exp_ds and tuple(part.length for part in parts) == exp_lens,
            "suffix_part_geometry_mismatch",
        )
    else:
        theoretical = next(edge for edge in dp_static.outgoing[source] if edge.target == end)
        _require(
            ds == theoretical.durations and tuple(part.length for part in parts) == theoretical.lengths,  # type: ignore[attr-defined]
            "suffix_part_geometry_mismatch",
        )
    use_leg_cache = graph.options.leg_cache
    cfg = graph.cfg
    footprints = []
    for part in parts:
        _require(isinstance(part.shape, BoxSpec), "unexpected_corridor_shape")
        footprints.append(
            get_footprint(part.shape, cfg, ground_pad_rows=graph.fg.ground_pad_rows)
            if use_leg_cache
            else volume_spatial_cells(part.shape, cfg, ground_pad_rows=graph.fg.ground_pad_rows)
        )
    step_ticks = round(math.fsum(ds))
    fp_tuple = tuple(footprints)
    entry = (ds, step_ticks, fp_tuple)
    dp_static.edge_footprints[key] = entry
    dp_static.edge_footprint_ids[key] = _pack_edge_footprint_ids(dp_static.space_to_id, fp_tuple)
    return entry


def _pack_edge_footprint_ids(
    space_to_id: dict[tuple[int, int, int], int],
    footprints: tuple[frozenset[tuple[int, int, int]], ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Flatten one edge's subpart spatial footprints into ``(part_offsets, part_space_ids)``."""
    part_offsets = np.empty(len(footprints) + 1, dtype=np.int32)
    part_offsets[0] = 0
    flat: list[int] = []
    for idx, fp in enumerate(footprints):
        for sp in fp:
            sid = space_to_id.get(sp)
            if sid is None:
                sid = len(space_to_id)
                space_to_id[sp] = sid
            flat.append(sid)
        part_offsets[idx + 1] = len(flat)
    return part_offsets, (np.asarray(flat, dtype=np.int32) if flat else _EMPTY_I32)


def _edge_footprint_ids(
    dp_static: _EndpointDPStatic,
    key: tuple[int, int, bool, bool],
    footprints: tuple[frozenset[tuple[int, int, int]], ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Return cached CSR spatial IDs for an already-loaded edge footprint entry."""
    cached = dp_static.edge_footprint_ids.get(key)
    if cached is not None:
        return cached
    packed = _pack_edge_footprint_ids(dp_static.space_to_id, footprints)
    dp_static.edge_footprint_ids[key] = packed
    return packed


@dataclass(slots=True)
class SuffixTableBound:
    """
    Admissible completion-cost bound backed by the 1-leg Endpoint DP table over [tick, hex, heading].

    Subtracting live prefix row charges against ``suffix_keys`` on non-terminal states and against
    ``sink_keys`` on terminal destination states prevents double-counting shared 4D buffered rows
    across Link L-1, final Link L, and customer hover while retaining all non-overlapping charges.

    Attributes
    ------------
    - table (np.ndarray): int64 cost-to-go units of shape (ticks, n_cells, n_headings) for >=1 remaining link.
    - first_step_table (dict[int, np.ndarray]): int64 cost-to-go units per origin cell index for first=True roots.
    - sink_units (np.ndarray): int64 customer-hover reservation units of shape (ticks,) for terminal=True states.
    - suffix_keys (frozenset[RowKey]): positive rows charged anywhere in a final link or customer hover.
    - sink_keys (frozenset[RowKey]): positive rows charged anywhere in customer hover alone.
    - units (dict[RowKey, int]): exact-price downward-quantized integer weights at scale 2**-34.
    - lane_fold_m (dict[int | None, float]): downward-rounded folded base endpoint distances per origin lane.
    - cell_ids (dict[Cell, int]): mapping from waypoint cell (q, r) to DP node index.
    - base_tick (int): earliest 1-second integer clock index represented at tick 0.
    - ticks (int): number of 1-second ticks covered by table and sink_units.
    - last_departure (int): latest departure step covered by the DP horizon.
    - n_headings (int): number of turn-legality heading classes in table.
    - quantum (float): dyadic unit value 2**-34.
    - coeff_pos (float): downward-rounded air_weight / nominal_speed_mps multiplier for nonnegative delta_m.
    - coeff_neg (float): upward-rounded air_weight / nominal_speed_mps multiplier for negative delta_m.
    - reference (float): reference trajectory distance subtracted by the detour objective.
    - max_length (float): maximum admissible horizontal air path length for this flight.
    - rounding_guard (float): outward whole-route floating-point rounding allowance.
    - table_states (int): total entries in table (ticks * n_cells * n_headings).
    - pair_fold_m (dict[tuple[int | None, int | None, Cell], float]): exact downward-rounded
      endpoint fold distance per (origin_lane, dest_lane, goal_cell) context.
    - unconstrained_turns (bool): True when ``graph.turns is None`` and ``heading == 0`` maps to slot 0.
    """

    table: np.ndarray
    first_step_table: dict[int, np.ndarray]
    sink_units: np.ndarray
    suffix_keys: frozenset[RowKey]
    sink_keys: frozenset[RowKey]
    units: dict[RowKey, int]
    lane_fold_m: dict[int | None, float]
    cell_ids: dict[Cell, int]
    base_tick: int
    ticks: int
    last_departure: int
    n_headings: int
    quantum: float
    coeff_pos: float
    coeff_neg: float
    reference: float
    max_length: float
    rounding_guard: float
    table_states: int
    pair_fold_m: dict[tuple[int | None, int | None, Cell], float]
    unconstrained_turns: bool = False
    _bound_ready: bool = False
    _suffix_row_prices: np.ndarray | None = None
    _sink_row_prices: np.ndarray | None = None
    _withheld_suffix_units: int = 0
    _withheld_sink_units: int = 0
    _negative: float = 0.0
    _combined_guard: float = 0.0
    _first_slot_of_dp: np.ndarray | None = None
    _first_matrix: np.ndarray | None = None
    _node_to_dp: np.ndarray | None = None
    _ctx_valid: np.ndarray | None = None
    _ctx_goal_node: np.ndarray | None = None
    _ctx_ground: np.ndarray | None = None
    _ctx_lane_fold: np.ndarray | None = None
    _ctx_exact_fold: np.ndarray | None = None

    def bind(
        self,
        rows: tuple[RowKey, ...],
        search_prices: Mapping[RowKey, float],
        negative: float,
        price_error: float,
        tol: float,
    ) -> None:
        """
        Pack search-vector row overlap arrays and price_snap withholding allowances for one search call.

        Parameters
        ------------
        - rows (tuple[RowKey, ...]): Zeta* _RowTable.rows ordering used by integer paid arrays.
        - search_prices (Mapping[RowKey, float]): active search prices (after price_snap if enabled).
        - negative (float): total negative search-price credit from prepare_price_floor.
        - price_error (float): floating-point summation guard from prepare_price_floor.
        - tol (float): Zeta* numerical tolerance subtracted from price floors.

        Return
        --------
        - output (None): populates packed lookup arrays on self in place.
        """
        scale = Fraction(self.quantum)
        self._suffix_row_prices = np.array(
            [max(0.0, float(search_prices.get(r, 0.0))) if r in self.suffix_keys else 0.0 for r in rows],
            dtype=np.float64,
        )
        self._sink_row_prices = np.array(
            [max(0.0, float(search_prices.get(r, 0.0))) if r in self.sink_keys else 0.0 for r in rows],
            dtype=np.float64,
        )
        # Deduct any sub-epsilon exact units withheld from search_prices by price_snap so floors
        # remain admissible in Zeta*'s snapped search space as well as at full prices.
        self._withheld_suffix_units = sum(
            max(0, self.units.get(r, 0) - int(Fraction(max(0.0, float(search_prices.get(r, 0.0)))) // scale))
            for r in self.suffix_keys
        )
        self._withheld_sink_units = sum(
            max(0, self.units.get(r, 0) - int(Fraction(max(0.0, float(search_prices.get(r, 0.0)))) // scale))
            for r in self.sink_keys
        )
        self._negative = float(negative)
        self._combined_guard = math.nextafter(
            math.nextafter(self.rounding_guard + float(price_error), math.inf) + float(tol),
            math.inf,
        )
        n_dp_nodes = int(self.table.shape[1])
        first_slot = np.full(n_dp_nodes, -1, dtype=np.int32)
        if self.first_step_table:
            first_rows = []
            for slot_idx, (dp_node, arr) in enumerate(self.first_step_table.items()):
                first_slot[dp_node] = slot_idx
                first_rows.append(np.asarray(arr, dtype=np.int64))
            first_matrix = np.ascontiguousarray(np.vstack(first_rows), dtype=np.int64)
        else:
            first_matrix = np.empty((0, self.ticks), dtype=np.int64)
        self._first_slot_of_dp = first_slot
        self._first_matrix = first_matrix
        self._node_to_dp = None
        self._ctx_valid = None
        self._ctx_goal_node = None
        self._ctx_ground = None
        self._ctx_lane_fold = None
        self._ctx_exact_fold = None
        self._bound_ready = True

    def bind_search_tables(
        self,
        cells: tuple[Cell, ...],
        contexts: Sequence[tuple[int, int | None, int | None, Cell, float, float | None]],
    ) -> None:
        """
        Pack search-local node and context indices once per bound handoff for zero-dict lookups.

        Parameters
        ------------
        - cells (tuple[Cell, ...]): search-wide ordered waypoint cell tuple.
        - contexts (Sequence[tuple]): Zeta* departure/lane/goal context tuples.

        Return
        --------
        - output (None): populates packed int32/uint8/float64 context and cell tables in place.
        """
        if not self._bound_ready:
            raise RuntimeError("SuffixTableBound.bind() must be called before bind_search_tables()")
        self._node_to_dp = np.fromiter(
            (self.cell_ids.get(cell, -1) for cell in cells),
            dtype=np.int32,
            count=len(cells),
        )
        cell_to_node = {cell: idx for idx, cell in enumerate(cells)}
        n_ctx = len(contexts)
        ctx_valid = np.zeros(n_ctx, dtype=np.uint8)
        ctx_goal_node = np.full(n_ctx, -2, dtype=np.int32)
        ctx_ground = np.zeros(n_ctx, dtype=np.float64)
        ctx_lane_fold = np.zeros(n_ctx, dtype=np.float64)
        ctx_exact_fold = np.zeros(n_ctx, dtype=np.float64)
        for idx, (dep, oi, di, goal, ground, fold_m) in enumerate(contexts):
            lane_fold = self.lane_fold_m.get(oi)
            exact_fold = self.pair_fold_m.get((oi, di, goal))
            if (
                exact_fold is not None
                and lane_fold is not None
                and fold_m is not None
                and dep <= self.last_departure
            ):
                ctx_valid[idx] = 1
                ctx_goal_node[idx] = cell_to_node.get(goal, -2)
                ctx_ground[idx] = float(ground)
                ctx_lane_fold[idx] = float(lane_fold)
                ctx_exact_fold[idx] = float(exact_fold)
        self._ctx_valid = ctx_valid
        self._ctx_goal_node = ctx_goal_node
        self._ctx_ground = ctx_ground
        self._ctx_lane_fold = ctx_lane_fold
        self._ctx_exact_fold = ctx_exact_fold

    def floor_indexed(
        self,
        node: int,
        context: int,
        stamp: float,
        length: float,
        positive_paid: float,
        paid: np.ndarray,
        terminal: bool,
        first: bool,
        heading: int,
    ) -> float:
        """
        Evaluate a conservative completion-cost lower bound using pre-indexed node and context IDs.

        Parameters
        ------------
        - node (int): current waypoint index in the search's ``cells`` tuple.
        - context (int): current context index in the search's ``contexts`` list.
        - stamp (float): exact arrival timestamp at ``node`` in seconds.
        - length (float): sequentially accumulated horizontal path length in metres.
        - positive_paid (float): accumulated positive search-price subtotal.
        - paid (np.ndarray): sorted unique integer row IDs currently live on this prefix.
        - terminal (bool): True when the final link to goal has already been traversed.
        - first (bool): True at an unexpanded root before the first cruise link.
        - heading (int): incoming TurnClasses index (0 at roots and terminal sinks).

        Return
        --------
        - output (float): bit-exact completion floor matching ``floor_ids``.
        """
        if not self._bound_ready or self._node_to_dp is None or self._ctx_valid is None:
            raise RuntimeError("SuffixTableBound.bind() and bind_search_tables() must run first")
        if (
            self._suffix_row_prices is None
            or self._sink_row_prices is None
            or self._first_slot_of_dp is None
            or self._first_matrix is None
            or self._ctx_goal_node is None
            or self._ctx_ground is None
            or self._ctx_lane_fold is None
            or self._ctx_exact_fold is None
        ):
            return -math.inf
        if paid.dtype != np.int64:
            paid = np.asarray(paid, dtype=np.int64)
        return float(
            _suffix_floor_indexed_kernel(
                node,
                context,
                stamp,
                length,
                positive_paid,
                paid,
                terminal,
                first,
                heading,
                self._node_to_dp,
                self._ctx_valid,
                self._ctx_goal_node,
                self._ctx_ground,
                self._ctx_lane_fold,
                self._ctx_exact_fold,
                self.table,
                self._first_slot_of_dp,
                self._first_matrix,
                self.sink_units,
                self._suffix_row_prices,
                self._sink_row_prices,
                self.base_tick,
                self.ticks,
                self.n_headings,
                self._withheld_suffix_units,
                self._withheld_sink_units,
                self.quantum,
                self.coeff_pos,
                self.coeff_neg,
                self.reference,
                self.max_length,
                self._negative,
                self._combined_guard,
                self.unconstrained_turns,
            )
        )

    def floor_ids(
        self,
        cell: Cell,
        context_tuple: tuple[int, int | None, int | None, Cell, float, float | None],
        stamp: float,
        length: float,
        positive_paid: float,
        paid: np.ndarray,
        terminal: bool,
        first: bool,
        heading: int,
    ) -> float:
        """
        Evaluate a conservative completion-cost lower bound for one Zeta* prefix state.

        Parameters
        ------------
        - cell (Cell): current waypoint hex coordinates.
        - context_tuple (tuple): Zeta* context (departure_step, oi, di, goal, ground_cost, fold_m).
        - stamp (float): exact arrival timestamp at cell in seconds.
        - length (float): sequentially accumulated horizontal path length in metres.
        - positive_paid (float): accumulated positive search-price subtotal across all seen prefix rows.
        - paid (np.ndarray): sorted unique integer row IDs currently live (unexpired) on this prefix.
        - terminal (bool): True when the final link to goal has already been traversed.
        - first (bool): True at an unexpanded root before the first cruise link.
        - heading (int): incoming TurnClasses index (0 at roots and terminal sinks).

        Return
        --------
        - output (float): admissible completion floor in search-price objective units, or -inf if outside scope.
        """
        if not self._bound_ready:
            raise RuntimeError("SuffixTableBound.bind() must be called before floor_ids()")
        dep, oi, di, goal, ground, fold_m = context_tuple
        lane_fold = self.lane_fold_m.get(oi)
        exact_fold = self.pair_fold_m.get((oi, di, goal))
        if exact_fold is None or lane_fold is None or fold_m is None or dep > self.last_departure:
            return -math.inf
        if (
            self._suffix_row_prices is None
            or self._sink_row_prices is None
            or self._first_slot_of_dp is None
            or self._first_matrix is None
        ):
            return -math.inf
        dp_node = self.cell_ids.get(cell, -1) if not terminal else 0
        at_goal = cell == goal
        active_fold = exact_fold if terminal else lane_fold
        if paid.dtype != np.int64:
            paid = np.asarray(paid, dtype=np.int64)
        return float(
            _suffix_floor_eval_kernel(
                self.table,
                self._first_slot_of_dp,
                self._first_matrix,
                self.sink_units,
                self._suffix_row_prices,
                self._sink_row_prices,
                paid,
                dp_node,
                at_goal,
                terminal,
                first,
                heading,
                stamp,
                length,
                positive_paid,
                ground,
                active_fold,
                self.base_tick,
                self.ticks,
                self.n_headings,
                self._withheld_suffix_units,
                self._withheld_sink_units,
                self.quantum,
                self.coeff_pos,
                self.coeff_neg,
                self.reference,
                self.max_length,
                self._negative,
                self._combined_guard,
                self.unconstrained_turns,
            )
        )


@dataclass(frozen=True, slots=True)
class EndpointDPOutcome:
    """
    Whole-domain exact-price certificate, witness route, and 1-leg table from the Endpoint DP check.

    Attributes
    ------------
    - route (Route | None): canonical full-volume witness route reconstructed from the best DP stage.
    - cost_floor (float): outward-rounded exact-price cost lower bound across all feasible routes, or -inf.
    - upper_gain (float): outward-rounded reduced-cost upper bound (target_cost - cost_floor), or inf.
    - suffix_bound (SuffixTableBound | None): 1-leg suffix table for re-ordering Zeta* on fallback.
    - table_states (int): total [tick, hex, heading] entries allocated across executed DP stages.
    - elapsed_s (float): wall seconds spent inside the Endpoint DP check.
    - two_end_used (bool): whether adaptive 2-end refinement (first 2 + last 2 links) was executed.
    - declined_reason (str | None): eligibility guard or deadline reason if the DP check declined.
    - build_suffix_bound (Callable[[], SuffixTableBound | None] | None): deferred 1-leg table builder when skipped eagerly.
    - extra_routes (tuple[Route, ...]): additional spatially distinct improving witness routes
      extracted from the DP table when ``settings.max_routes > 1``.
    """

    route: Route | None
    cost_floor: float
    upper_gain: float
    suffix_bound: SuffixTableBound | None
    table_states: int
    elapsed_s: float
    two_end_used: bool = False
    declined_reason: str | None = None
    build_suffix_bound: Callable[[], SuffixTableBound | None] | None = None
    extra_routes: tuple[Route, ...] = ()


def _endpoint_row_union(graph: ZetaGraph, route: Route) -> set[RowKey]:
    """Collect all reservation rows covered by takeoff, first two links, and last two links plus destination dwell."""
    intent = graph.intent(route)
    if not intent.accepted or not intent.volumes:
        return set()
    path = route.cell_path
    n_links = len(path) - 1
    if n_links <= 0:
        return set()
    first_end = min(2, n_links)
    last_start = max(first_end, n_links - 2)
    first_parts = [
        graph.parts(path[k], path[k + 1], k == 0, k + 1 == n_links)
        for k in range(first_end)
    ]
    last_parts = [
        graph.parts(path[k], path[k + 1], k == 0, k + 1 == n_links)
        for k in range(last_start, n_links)
    ]
    if any(parts is None for parts in (*first_parts, *last_parts)):
        return set()
    if n_links <= 4:
        endpoint_volumes = tuple(intent.volumes)
    else:
        n_first = sum(len(parts) for parts in first_parts if parts is not None)
        n_last = sum(len(parts) for parts in last_parts if parts is not None)
        endpoint_volumes = (*intent.volumes[: 1 + n_first], *intent.volumes[-(n_last + 1) :])
    rows = set().union(*(graph.rows(vol) for vol in endpoint_volumes))
    if _has_custom_endpoint_rows(graph):
        rows.update(graph.rows(graph.endpoint(True, route.departure_step * float(graph.cfg.dt_s))))
        rows.update(graph.rows(graph.endpoint(False, float(intent.volumes[-1].t_start))))
    return rows


def _certificates_with_handoff(
    graph: ZetaGraph,
    prices: Mapping[RowKey, float],
    model: CostModel,
    margin: float,
    forbidden_rows: AbstractSet[RowKey],
    suffix_depths: tuple[int, ...],
    *,
    deadline: float | None = None,
    max_table_states: int | None = None,
    prefix_schedule: tuple[int, ...] | None = None,
    retain_bound: bool = True,
    defer_bound: bool = False,
    collect_extra_limit: int = 0,
    collect_extra_target: int = 0,
    extra_margin: float | None = None,
) -> Iterator[tuple[dict[str, object], Route | None, SuffixTableBound | None]]:
    """
    Run the 1-leg (and optional 2-end) Endpoint DP while optionally capturing the 1-leg SuffixTableBound.

    Parameters
    ------------
    - graph (ZetaGraph): flight graph and exact reservation/timing authority.
    - prices (Mapping[RowKey, float]): full frozen dual vector.
    - model (CostModel): physical cost weights.
    - margin (float): target or incumbent cost cutoff, or math.inf when unbounded.
    - forbidden_rows (AbstractSet[RowKey]): hard-excluded capacity rows.
    - suffix_depths (tuple[int, ...]): sequence of suffix link counts, starting with 1.
    - deadline (float | None): monotonic cutoff shared with pricing.
    - max_table_states (int | None): dense table state ceiling per stage.
    - prefix_schedule (tuple[int, ...] | None): matching prefix link counts per stage.
    - retain_bound (bool): whether to materialize and retain the 1-leg SuffixTableBound.
    - defer_bound (bool): whether to defer SuffixTableBound construction to a lazy builder callback.
    - collect_extra_limit (int): maximum candidate branches inspected when > 0.
    - collect_extra_target (int): early stop cap on spatially distinct extra witnesses when > 0.
    - extra_margin (float | None): cost ceiling used to pre-filter extra candidate branches;
      defaults to ``margin`` when ``None``.

    Return
    --------
    - output (Iterator[tuple[dict[str, object], Route | None, SuffixTableBound | None]]): setup metadata
      followed by per-stage certificates, canonical witness routes, and the 1-leg SuffixTableBound.
    """
    started = time.perf_counter()
    fg, cfg, options = graph.fg, graph.cfg, graph.options
    flight = fg.request.flight_id
    forbidden_rows = frozenset(forbidden_rows)
    _check_deadline(deadline)

    _require(math.isfinite(model.ground_weight) and model.ground_weight > 0.0, "nonpositive_ground_weight")
    _require(math.isfinite(model.air_weight) and model.air_weight > 0.0, "nonpositive_air_weight")
    _require(math.isfinite(cfg.nominal_speed_mps) and cfg.nominal_speed_mps > 0.0, "invalid_nominal_speed")
    _require(all(math.isfinite(p) and p >= 0.0 for p in prices.values()), "negative_or_nonfinite_prices")
    _require(
        margin == math.inf or (math.isfinite(margin) and 0.0 <= margin < 2**16),
        "margin_out_of_range",
    )
    _require(
        bool(suffix_depths) and suffix_depths[0] == 1 and all(1 <= d <= 4 for d in suffix_depths),
        "invalid_suffix_depths",
    )

    # Any departure past last_departure incurs a ground-delay cost exceeding margin on its own.
    ground_step_cost = 4.0 * float(model.ground_weight)
    if math.isfinite(margin) and ground_step_cost > 0.0:
        max_shift = max(0, fg.latest_departure_step - fg.base_step)
        quotient = (margin + 1.0) / ground_step_cost
        shift = (
            max_shift
            if not math.isfinite(quotient) or quotient >= max_shift
            else max(0, math.floor(quotient))
        )
        last_departure = fg.base_step + shift
        while (
            last_departure < fg.latest_departure_step
            and ground_step_cost * (last_departure + 1 - fg.base_step) <= margin
        ):
            last_departure += 1
    else:
        last_departure = fg.latest_departure_step

    header_validated = False
    if max_table_states is not None and graph._cells is not None and _cached_static_dp(graph) is None:
        key = _dp_options_key(graph)
        try:
            _validate_static_dp_header(graph)
        except _DeclineEndpointDP as exc:
            graph._endpoint_dp_static = (key, str(exc))  # type: ignore[attr-defined]
            raise
        header_validated = True
        min_orig_steps = min(steps for _, _, steps in graph.origins)
        max_orig_steps = max(steps for _, _, steps in graph.origins)
        min_base_span = (max_orig_steps - min_orig_steps) * 4
        # Soundness relies on speed_upper_margin: every surviving edge satisfies
        # step_ticks > nominal / (1 + speed_fraction) >= metres / ((1 + speed_fraction) * v).
        min_cruise_ticks = math.ceil(
            (graph.max_length + 1e-7) / ((1.0 + options.speed_fraction) * cfg.nominal_speed_mps)
        )
        min_ticks_est = min_base_span + min_cruise_ticks + 1
        n_headings_est = 1 if graph.turns is None else (len(graph.turns.allowed) - 1)
        if min_ticks_est * len(graph._cells) * n_headings_est > max_table_states:
            _require(False, "table_states_exceeded")

    dp_static = _get_static_dp(graph, deadline, header_validated=header_validated)

    contribution = Fraction(model.air_weight) / Fraction(cfg.nominal_speed_mps)
    coeff_f = float(contribution)
    coeff_pos = math.nextafter(coeff_f, -math.inf) if Fraction(coeff_f) > contribution else coeff_f
    coeff_neg = math.nextafter(coeff_f, math.inf) if Fraction(coeff_f) < contribution else coeff_f

    quantum = 2.0**-34
    scale = Fraction(quantum)
    units = {
        row: (int(math.ldexp(price, 34)) if price < 1e200 else int(Fraction(price) // scale))
        for row, price in prices.items()
        if price > 0.0
    }
    def _max_single_path_dual_sum(val_map: Mapping[RowKey, int | float]) -> float:
        """Upper-bound any single path's positive dual sum (at most one ``__zeta_rt_rb__`` row)."""
        other = 0.0
        max_rt_rb = 0.0
        for r, v in val_map.items():
            fv = float(v)
            if r[0] == "term" and r[1] == "__zeta_rt_rb__":
                if fv > max_rt_rb:
                    max_rt_rb = fv
            else:
                other += fv
        return other + max_rt_rb

    _require(
        _max_single_path_dual_sum(units) * quantum + 20_000.0 < (2**52) * quantum,
        "unit_sum_overflow",
    )

    # Index active positive rows into dense int32 IDs once per DP check for CSR evaluation.
    pos_rows: list[RowKey] = []
    pos_units_list: list[int] = []
    priced_space_entries: dict[int, list[tuple[int, int]]] = defaultdict(list)
    priced_term_entries: dict[Hashable, list[tuple[int, int]]] = defaultdict(list)
    space_to_id = dp_static.space_to_id
    max_priced_sid = -1
    for row, value in units.items():
        if not value:
            continue
        rid = len(pos_rows)
        pos_rows.append(row)
        pos_units_list.append(value)
        if row[0] == "cell":
            sp = (row[1], row[2], row[3])
            sid = space_to_id.get(sp)
            if sid is None:
                sid = len(space_to_id)
                space_to_id[sp] = sid
            if sid > max_priced_sid:
                max_priced_sid = sid
            priced_space_entries[sid].append((row[4], rid))
        elif row[0] == "term":
            priced_term_entries[row[1]].append((row[2], rid))
        else:
            _require(False, "unsupported_row_kind")
    n_pos = len(pos_rows)
    pos_units = np.asarray(pos_units_list, dtype=np.int64) if pos_rows else _EMPTY_I64
    n_priced_sids = max_priced_sid + 1
    space_row_offsets = np.zeros(n_priced_sids + 1, dtype=np.int32)
    if priced_space_entries:
        total_cell_rows = 0
        for sid, entries in priced_space_entries.items():
            space_row_offsets[sid + 1] = len(entries)
            total_cell_rows += len(entries)
        np.cumsum(space_row_offsets, out=space_row_offsets)
        space_row_steps = np.empty(total_cell_rows, dtype=np.int32)
        space_row_rids = np.empty(total_cell_rows, dtype=np.int32)
        for sid, entries in priced_space_entries.items():
            if len(entries) > 1:
                entries.sort()
            pos = int(space_row_offsets[sid])
            for step_v, rid_v in entries:
                space_row_steps[pos] = step_v
                space_row_rids[pos] = rid_v
                pos += 1
    else:
        space_row_steps = _EMPTY_I32
        space_row_rids = _EMPTY_I32
    priced_term_arrays: dict[Hashable, tuple[np.ndarray, np.ndarray]] = {}
    for term_id, entries in priced_term_entries.items():
        entries.sort()
        priced_term_arrays[term_id] = (
            np.asarray([e[0] for e in entries], dtype=np.int32),
            np.asarray([e[1] for e in entries], dtype=np.int32),
        )
    forb_space_entries: dict[int, list[int]] = defaultdict(list)
    forb_term_entries: dict[Hashable, list[int]] = defaultdict(list)
    max_forb_sid = -1
    for row in forbidden_rows:
        if row[0] == "cell":
            sp = (row[1], row[2], row[3])
            sid = space_to_id.get(sp)
            if sid is None:
                sid = len(space_to_id)
                space_to_id[sp] = sid
            if sid > max_forb_sid:
                max_forb_sid = sid
            forb_space_entries[sid].append(row[4])
        elif row[0] == "term":
            forb_term_entries[row[1]].append(row[2])
        else:
            _require(False, "unsupported_row_kind")
    n_forb_sids = max_forb_sid + 1
    forb_space_offsets = np.zeros(n_forb_sids + 1, dtype=np.int32)
    if forb_space_entries:
        total_forb_steps = 0
        for sid, f_steps in forb_space_entries.items():
            forb_space_offsets[sid + 1] = len(f_steps)
            total_forb_steps += len(f_steps)
        np.cumsum(forb_space_offsets, out=forb_space_offsets)
        forb_space_steps = np.empty(total_forb_steps, dtype=np.int32)
        for sid, f_steps in forb_space_entries.items():
            if len(f_steps) > 1:
                f_steps.sort()
            pos = int(forb_space_offsets[sid])
            for step_v in f_steps:
                forb_space_steps[pos] = step_v
                pos += 1
    else:
        forb_space_steps = _EMPTY_I32
    has_forb_spaces = bool(forb_space_entries)
    forb_term_arrays: dict[Hashable, np.ndarray] = {
        term_id: np.asarray(sorted(steps), dtype=np.int32)
        for term_id, steps in forb_term_entries.items()
    }
    seen_stamp = np.zeros(max(1, n_pos), dtype=np.int32)
    stamp_cursor = 0
    suffix_mask = np.zeros(n_pos, dtype=np.uint8) if n_pos else _EMPTY_U8
    sink_mask = np.zeros(n_pos, dtype=np.uint8) if n_pos else _EMPTY_U8

    base_tick = dp_static.base_tick
    max_orig_steps = max(steps for _, _, steps in graph.origins)
    cells = dp_static.cells
    cell_ids = dp_static.cell_ids
    dest_entries = dp_static.dest_entries
    allowed = dp_static.allowed
    headings = dp_static.headings
    targets = dp_static.targets
    durations = dp_static.durations
    reverse = dp_static.reverse
    min_ticks_to_goal = dp_static.min_ticks_to_goal
    distance_guard = dp_static.distance_guard
    edge_limit = dp_static.edge_limit
    subpart_limit = dp_static.subpart_limit
    ratio_max = dp_static.ratio_max
    minimum_root_dist = dp_static.minimum_root_dist

    arithmetic_scale = 2.0**18
    rounding_guard = math.nextafter(
        float(contribution) * (subpart_limit + 2) * math.ulp(arithmetic_scale)
        + 64 * math.ulp(arithmetic_scale),
        math.inf,
    )
    _require(
        max(1.0, float(contribution)) * (graph.max_length + 2.0 * options.connection_radius_m)
        < arithmetic_scale / 4.0,
        "air_scale_overflow",
    )
    costs = dp_static.costs_by_contrib.get(contribution)
    if costs is None:
        if dp_static.fast_standard_edges:
            n_m = int(dp_static.fast_m_nsub.shape[0])
            metric_costs = np.zeros(max(1, n_m), dtype=np.int64)
            for m_i in range(n_m):
                l0 = float(dp_static.fast_m_len0[m_i])
                l1 = float(dp_static.fast_m_len1[m_i])
                metres = Fraction(l0) if int(dp_static.fast_m_nsub[m_i]) == 1 else Fraction(l0) + Fraction(l1)
                metric_costs[m_i] = int(contribution * metres // scale)
            costs = np.where(
                dp_static.fast_metric_id >= 0,
                metric_costs[np.maximum(dp_static.fast_metric_id, 0)],
                0,
            ).astype(np.int64, copy=False)
        else:
            costs = np.zeros(targets.shape, dtype=np.int64)
            if dp_static.edge_sources.size:
                unit_vals = np.fromiter(
                    (int(contribution * m // scale) for m in dp_static.unique_metres),
                    dtype=np.int64,
                    count=len(dp_static.unique_metres),
                )
                costs[dp_static.edge_sources, dp_static.edge_js] = unit_vals[dp_static.edge_metre_ids]
        dp_static.costs_by_contrib[contribution] = costs

    budget = Fraction(graph.max_length + 1e-7) + Fraction(distance_guard)
    cruise_ticks = math.ceil(budget * ratio_max)
    max_horizon = (2**13) - 1
    if max_table_states is not None:
        max_ticks = max_table_states // (len(cells) * int(allowed.shape[0]))
        max_horizon = min(max_horizon, base_tick + max_ticks - 1)
    max_dep_from_horizon = (max_horizon - cruise_ticks) // 4 - fg.takeoff_steps[0] - max_orig_steps
    if max_dep_from_horizon >= fg.base_step:
        last_departure = min(last_departure, max_dep_from_horizon)
    late_floor = (
        math.nextafter(ground_step_cost * (last_departure + 1 - fg.base_step), -math.inf)
        if last_departure < fg.latest_departure_step
        else math.inf
    )
    max_ground_cost = ground_step_cost * max(0, last_departure - fg.base_step)
    finite_margin = margin if math.isfinite(margin) else 0.0
    _require(
        _max_single_path_dual_sum(prices) + finite_margin + max_ground_cost + graph.max_length
        < arithmetic_scale / 2.0,
        "total_scale_overflow",
    )

    last_root = (last_departure + fg.takeoff_steps[0] + max_orig_steps) * 4
    horizon = last_root + cruise_ticks
    _require(0 < base_tick <= horizon < 2**13, "clock_horizon_out_of_range")
    ticks = horizon - base_tick + 1
    table_states = ticks * len(cells) * int(allowed.shape[0])
    _require(max_table_states is None or table_states <= max_table_states, "table_states_exceeded")

    yield (
        dict(
            flight=flight,
            nodes=len(cells),
            ticks=ticks,
            root_first=fg.base_step,
            root_last=last_departure,
            late_floor=late_floor,
            rounding_guard=rounding_guard,
            edge_limit=edge_limit,
            horizon=horizon,
            quantum=quantum,
            margin=margin,
            table_states=table_states,
            setup_s=time.perf_counter() - started,
        ),
        None,
        None,
    )

    prefixes = (0,) * len(suffix_depths) if prefix_schedule is None else prefix_schedule
    _require(
        len(prefixes) == len(suffix_depths) and all(p in (0, 1, 2, 3) for p in prefixes),
        "invalid_prefix_schedule",
    )
    # Match ZetaGraph's +1e-8/+1e-7 edge-connection slack so no legal 1-link (or <=k-link) route slips inside the DP's >=2-link envelope.
    edge_radius = options.connection_radius_m + 1e-7
    _require(minimum_root_dist > suffix_depths[0] * edge_radius, "route_too_short")

    cached_fold = dp_static.fold_by_contrib.get(contribution)
    if cached_fold is None:
        endpoint_lengths: dict[int | None, Fraction] = {}
        lane_fold_m: dict[int | None, float] = {}
        pair_fold_m: dict[tuple[int | None, int | None, Cell], float] = {}
        dest_fold_delta_units: list[int] = []
        min_dest_fold_frac = min(dp_static.dest_fold_frac)
        for oi, _, _ in graph.origins:
            base_frac = dp_static.orig_fold_frac[oi] + min_dest_fold_frac
            endpoint_lengths[oi] = base_frac
            base_f = float(base_frac)
            lane_fold_m[oi] = math.nextafter(base_f, -math.inf) if Fraction(base_f) > base_frac else base_f
        for d_idx, (di, goal_cell, _) in enumerate(dest_entries):
            dest_frac = dp_static.dest_fold_frac[d_idx]
            dest_fold_delta_units.append(
                int((contribution * (dest_frac - min_dest_fold_frac)) // scale)
            )
            for oi, _, _ in graph.origins:
                pair_frac = dp_static.orig_fold_frac[oi] + dest_frac
                pf = float(pair_frac)
                pair_fold_m[(oi, di, goal_cell)] = (
                    math.nextafter(pf, -math.inf) if Fraction(pf) > pair_frac else pf
                )
        cached_fold = (endpoint_lengths, lane_fold_m, pair_fold_m, dest_fold_delta_units)
        dp_static.fold_by_contrib[contribution] = cached_fold
    endpoint_lengths, lane_fold_m, pair_fold_m, dest_fold_delta_units = cached_fold

    claim_series_cache: dict[tuple[int, int, bool], tuple[np.ndarray, np.ndarray]] = {}
    claim_series_blocked: set[tuple[int, int, bool]] = set()
    claim_blocked_cache: dict[tuple[int, int, bool], np.ndarray | None] = {}
    ds_windows_cache = dp_static.ds_windows_cache
    persistent_timing = options.persistent_timing_cache
    snap_s = options.arrival_snap_s
    speed_frac = options.speed_fraction
    dt_f = float(cfg.dt_s)
    buf_f = float(cfg.time_buffer_s)

    def ds_windows_arrays(ds: tuple[float, ...], step_ticks: int) -> tuple[np.ndarray, np.ndarray]:
        """Compute, validate, and incrementally extend subpart reservation period arrays per clock."""
        cached_w = ds_windows_cache.get(ds)
        n_parts = len(ds)
        cached_ticks = 0 if cached_w is None else int(cached_w[0].shape[0])
        if cached_ticks >= ticks:
            _check_deadline(deadline)
            assert cached_w is not None
            return cached_w[0][:ticks], cached_w[1][:ticks]
        new_starts = np.empty((ticks, n_parts), dtype=np.int32)
        new_stops = np.empty((ticks, n_parts), dtype=np.int32)
        if cached_ticks > 0 and cached_w is not None:
            new_starts[:cached_ticks] = cached_w[0]
            new_stops[:cached_ticks] = cached_w[1]
        for clock in range(base_tick + cached_ticks, horizon + 1):
            _check_deadline(deadline)
            t_idx = clock - base_tick
            if persistent_timing:
                ends, firsts, stops = get_timing(float(clock), ds, snap_s, speed_frac, dt_f, buf_f)
                _require(float(ends[-1]) == clock + step_ticks, "suffix_clock_drift")
                new_starts[t_idx] = firsts
                new_stops[t_idx] = stops
            else:
                stamp = float(clock)
                for p_idx, arrival in enumerate(edge_end_times(stamp, ds, snap_s, speed_frac)):
                    periods = terminal_claim_steps(stamp - buf_f, arrival + buf_f, cfg)
                    new_starts[t_idx, p_idx] = periods.start
                    new_stops[t_idx, p_idx] = periods.stop
                    stamp = arrival
                _require(stamp == clock + step_ticks, "suffix_clock_drift")
        ds_windows_cache[ds] = (new_starts, new_stops)
        return new_starts, new_stops

    def claim_series(source: int, end: int, is_last: bool) -> tuple[np.ndarray, np.ndarray] | None:
        """Return per-tick CSR positive row IDs claimed by one suffix edge, or None if statically blocked."""
        nonlocal stamp_cursor
        key = (source, end, is_last)
        cached = claim_series_cache.get(key)
        if cached is not None:
            return cached
        if key in claim_series_blocked:
            return None
        _check_deadline(deadline)
        static_edge = _static_edge_footprints(graph, dp_static, source, end, False, is_last)
        if static_edge is None:
            claim_series_blocked.add(key)
            return None
        ds, step_ticks, footprints = static_edge
        part_offsets, part_space_ids = _edge_footprint_ids(
            dp_static, (source, end, False, is_last), footprints,
        )
        has_forb = has_forb_spaces and _any_priced_space_kernel(part_space_ids, forb_space_offsets)
        has_prices = n_priced_sids > 0 and _any_priced_space_kernel(part_space_ids, space_row_offsets)
        if not has_forb and not has_prices:
            claim_series_cache[key] = _EMPTY_CSR
            claim_blocked_cache[key] = None
            return _EMPTY_CSR
        win_starts, win_stops = ds_windows_arrays(ds, step_ticks)
        blocked_arr: np.ndarray | None = None
        if has_forb:
            blk_buf, any_blk = _scan_edge_blocked_windows_kernel(
                win_starts, win_stops, part_offsets, part_space_ids,
                forb_space_offsets, forb_space_steps, ticks,
            )
            if any_blk:
                blocked_arr = blk_buf
        if not has_prices:
            csr_entry = _EMPTY_CSR
        else:
            active_list = [
                p_idx
                for p_idx in range(len(footprints))
                if _any_priced_space_kernel(
                    part_space_ids[int(part_offsets[p_idx]):int(part_offsets[p_idx + 1])],
                    space_row_offsets,
                )
            ]
            active_parts = np.asarray(active_list, dtype=np.int32)
            # Collapse blocked tick windows to [start, start) so forbidden ticks leave suffix_mask untouched.
            masked_stops = win_stops if blocked_arr is None else np.where(blocked_arr[:, None] != 0, win_starts, win_stops)
            offsets, rids, stamp_cursor = _build_edge_claim_csr_kernel(
                win_starts, masked_stops, part_offsets, part_space_ids, active_parts,
                space_row_offsets, space_row_steps, space_row_rids,
                suffix_mask, seen_stamp, stamp_cursor,
            )
            csr_entry = (offsets, rids) if rids.shape[0] else _EMPTY_CSR
        claim_series_cache[key] = csr_entry
        claim_blocked_cache[key] = blocked_arr
        return csr_entry

    custom_endpoint_rows = _has_custom_endpoint_rows(graph)
    pos_row_to_id: dict[RowKey, int] = (
        {row: rid for rid, row in enumerate(pos_rows)} if custom_endpoint_rows else {}
    )
    sink_spec = dp_static.sink_endpoint
    sink_blocked: np.ndarray | None = None
    if custom_endpoint_rows:
        s_offs = [0]
        s_rids_flat: list[int] = []
        sink_units = np.zeros(ticks, dtype=np.int64)
        s_blk = np.zeros(ticks, dtype=np.uint8)
        any_s_blk = False
        for clock in range(base_tick, horizon + 1):
            _check_deadline(deadline)
            t_idx = clock - base_tick
            s_rows = graph.rows(graph.endpoint(False, float(clock)))
            if forbidden_rows and not s_rows.isdisjoint(forbidden_rows):
                s_blk[t_idx] = 1
                any_s_blk = True
                sink_units[t_idx] = INF
            elif pos_row_to_id:
                t_rids = sorted(pos_row_to_id[r] for r in s_rows if r in pos_row_to_id)
                if t_rids:
                    u_sum = 0
                    for rid_v in t_rids:
                        sink_mask[rid_v] = 1
                        suffix_mask[rid_v] = 1
                        u_sum += pos_units_list[rid_v]
                    sink_units[t_idx] = u_sum
                    s_rids_flat.extend(t_rids)
            s_offs.append(len(s_rids_flat))
        if any_s_blk:
            sink_blocked = s_blk
        if s_rids_flat:
            sink_offsets = np.asarray(s_offs, dtype=np.int32)
            sink_rids = np.asarray(s_rids_flat, dtype=np.int32)
            has_sink = True
        else:
            sink_offsets = _EMPTY_I32
            sink_rids = _EMPTY_I32
            has_sink = False
    else:
        if sink_spec.term_id is not None:
            sink_term_forb_arr = forb_term_arrays.get(sink_spec.term_id)
            sink_term_arr = priced_term_arrays.get(sink_spec.term_id)
            sink_has_forb = sink_term_forb_arr is not None
            sink_has_prices = sink_term_arr is not None
        else:
            sink_term_forb_arr = None
            sink_term_arr = None
            sink_has_forb = has_forb_spaces and _any_priced_space_kernel(
                dp_static.sink_space_ids, forb_space_offsets,
            )
            sink_has_prices = n_priced_sids > 0 and _any_priced_space_kernel(
                dp_static.sink_space_ids, space_row_offsets,
            )
        if not sink_has_prices and not sink_has_forb:
            sink_offsets = _EMPTY_I32
            sink_rids = _EMPTY_I32
            sink_units = np.zeros(ticks, dtype=np.int64)
            has_sink = False
        else:
            cached_sp = dp_static.sink_period_cache
            cached_n = 0 if cached_sp is None else int(cached_sp[0].shape[0])
            if cached_n >= ticks:
                _check_deadline(deadline)
                assert cached_sp is not None
                sink_p_starts = cached_sp[0][:ticks]
                sink_p_stops = cached_sp[1][:ticks]
            else:
                sink_p_starts = np.empty(ticks, dtype=np.int32)
                sink_p_stops = np.empty(ticks, dtype=np.int32)
                if cached_n > 0 and cached_sp is not None:
                    sink_p_starts[:cached_n] = cached_sp[0]
                    sink_p_stops[:cached_n] = cached_sp[1]
                sink_dur = sink_spec.hover_s + sink_spec.dwell_s
                for clock in range(base_tick + cached_n, horizon + 1):
                    _check_deadline(deadline)
                    t_idx = clock - base_tick
                    t0 = float(clock)
                    periods = terminal_claim_steps(t0, t0 + sink_dur, cfg)
                    sink_p_starts[t_idx] = periods.start
                    sink_p_stops[t_idx] = periods.stop
                dp_static.sink_period_cache = (sink_p_starts, sink_p_stops)
            if sink_has_forb:
                blk_buf, any_blk = _scan_endpoint_blocked_windows_kernel(
                    sink_p_starts,
                    sink_p_stops,
                    dp_static.sink_space_ids,
                    forb_space_offsets,
                    forb_space_steps,
                    sink_term_forb_arr is not None,
                    sink_term_forb_arr if sink_term_forb_arr is not None else _EMPTY_I32,
                )
                if any_blk:
                    sink_blocked = blk_buf
            if not sink_has_prices:
                sink_offsets = _EMPTY_I32
                sink_rids = _EMPTY_I32
                sink_units = (
                    np.where(sink_blocked != 0, INF, 0)
                    if sink_blocked is not None
                    else np.zeros(ticks, dtype=np.int64)
                )
                has_sink = False
            else:
                masked_sink_stops = (
                    sink_p_stops
                    if sink_blocked is None
                    else np.where(sink_blocked != 0, sink_p_starts, sink_p_stops)
                )
                if sink_term_arr is not None:
                    sink_offsets, sink_rids, sink_units = _build_endpoint_term_csr_kernel(
                        sink_p_starts, masked_sink_stops, sink_term_arr[0], sink_term_arr[1],
                        pos_units, sink_mask, suffix_mask,
                    )
                else:
                    sink_offsets, sink_rids, sink_units, stamp_cursor = _build_endpoint_space_csr_kernel(
                        sink_p_starts, masked_sink_stops, dp_static.sink_space_ids,
                        space_row_offsets, space_row_steps, space_row_rids,
                        pos_units, sink_mask, suffix_mask, seen_stamp, stamp_cursor,
                    )
                if sink_blocked is not None:
                    sink_units[sink_blocked != 0] = INF
                has_sink = bool(sink_rids.shape[0])

    offsets_tuple = graph._offsets
    n_offsets_cnt = len(offsets_tuple)
    level_z = float(fg.levels[0])
    n_cells_cnt = len(cells)
    if has_forb_spaces:
        blocked_idx = np.full(targets.shape, -1, dtype=np.int32)
        blocked_ticks = np.zeros((0, ticks), dtype=np.uint8)
        need_general_scan = not dp_static.fast_standard_edges
        tmpl_safe = np.zeros((n_offsets_cnt, 3), dtype=np.uint8)
        if dp_static.fast_standard_edges:
            (
                active_levels,
                tmpl_safe,
                all_templates_safe,
                tmpl_j,
                tmpl_nsub,
                tmpl_part,
                tmpl_rq,
                tmpl_rr,
            ) = _verified_footprint_template(
                cfg, level_z, offsets_tuple, ground_pad_rows=fg.ground_pad_rows,
            )
            min_dp_step = (base_tick - 4) // 4
            max_dp_step = (horizon + 11) // 4
            in_hor_forb = [
                (int(row[1]), int(row[2]), int(row[4]))
                for row in forbidden_rows
                if row[0] == "cell" and min_dp_step <= row[4] <= max_dp_step and row[3] in active_levels
            ]
            if in_hor_forb:
                in_hor_forb.sort()
                forb_arr = np.asarray(in_hor_forb, dtype=np.int32)
                forb_q = np.ascontiguousarray(forb_arr[:, 0])
                forb_r = np.ascontiguousarray(forb_arr[:, 1])
                forb_step = np.ascontiguousarray(forb_arr[:, 2])
                blocked_idx, blocked_ticks = _build_blocked_ticks_kernel(
                    dp_static.qs,
                    dp_static.rs,
                    targets,
                    durations,
                    dp_static.edge_nsub,
                    dp_static.edge_tkind,
                    tmpl_safe,
                    tmpl_j,
                    tmpl_nsub,
                    tmpl_part,
                    tmpl_rq,
                    tmpl_rr,
                    forb_q,
                    forb_r,
                    forb_step,
                    base_tick,
                    ticks,
                )
                flagged = np.argwhere(blocked_idx >= 0)
                if flagged.shape[0] > 0:
                    can_prefilter_walls = (
                        _has_base_wall_methods(graph)
                        and dp_static.wall_xy_boxes is not None
                        and dp_static.in_corridor.shape[0] == n_cells_cnt
                    )
                    if can_prefilter_walls:
                        u_arr = flagged[:, 0]
                        j_arr = flagged[:, 1]
                        v_arr = targets[u_arr, j_arr]
                        outside_corr = dp_static.in_corridor[u_arr] == 0
                        if np.any(outside_corr):
                            blocked_idx[u_arr[outside_corr], j_arr[outside_corr]] = -1
                        in_corr_pos = np.flatnonzero(~outside_corr)
                        w_boxes = dp_static.wall_xy_boxes
                        assert w_boxes is not None
                        if w_boxes.shape[0] > 0 and in_corr_pos.shape[0] > 0:
                            uc = u_arr[in_corr_pos]
                            jc = j_arr[in_corr_pos]
                            vc = v_arr[in_corr_pos]
                            xs_all = dp_static.xs
                            ys_all = dp_static.ys
                            max_xy = max(
                                float(np.max(np.abs(xs_all))) if xs_all.size else 0.0,
                                float(np.max(np.abs(ys_all))) if ys_all.size else 0.0,
                                abs(level_z),
                                1.0,
                            )
                            wall_pad = abs(float(cfg.corridor_width_m)) + 1.0 + 16.0 * math.ulp(max_xy)
                            ax_c = xs_all[uc]
                            ay_c = ys_all[uc]
                            bx_c = xs_all[vc]
                            by_c = ys_all[vc]
                            ex0 = np.minimum(ax_c, bx_c) - wall_pad
                            ex1 = np.maximum(ax_c, bx_c) + wall_pad
                            ey0 = np.minimum(ay_c, by_c) - wall_pad
                            ey1 = np.maximum(ay_c, by_c) + wall_pad
                            wx0 = w_boxes[:, 0]
                            wy0 = w_boxes[:, 1]
                            wx1 = w_boxes[:, 2]
                            wy1 = w_boxes[:, 3]
                            chunk = max(256, 500_000 // int(w_boxes.shape[0]))
                            n_cand = int(uc.shape[0])
                            for start_c in range(0, n_cand, chunk):
                                end_c = min(n_cand, start_c + chunk)
                                hit = np.any(
                                    (ex1[start_c:end_c, None] >= wx0[None, :])
                                    & (ex0[start_c:end_c, None] <= wx1[None, :])
                                    & (ey1[start_c:end_c, None] >= wy0[None, :])
                                    & (ey0[start_c:end_c, None] <= wy1[None, :]),
                                    axis=1,
                                )
                                for rel_i in np.flatnonzero(hit):
                                    sub_i = start_c + int(rel_i)
                                    u_int = int(uc[sub_i])
                                    j_int = int(jc[sub_i])
                                    if (
                                        _static_edge_footprints(
                                            graph, dp_static, u_int, int(vc[sub_i]), False, False,
                                        )
                                        is None
                                    ):
                                        blocked_idx[u_int, j_int] = -1
                    else:
                        for u_i, j_i in flagged:
                            u_int = int(u_i)
                            j_int = int(j_i)
                            if (
                                _static_edge_footprints(
                                    graph, dp_static, u_int, int(targets[u_int, j_int]), False, False,
                                )
                                is None
                            ):
                                blocked_idx[u_int, j_int] = -1
                if not np.any(blocked_idx >= 0):
                    blocked_ticks = np.zeros((0, ticks), dtype=np.uint8)
            need_general_scan = (not all_templates_safe) or (dp_static.n_nonstandard_timing > 0)
        if need_general_scan:
            pitch = float(cfg.corridor_segment_len_m)
            b_margin = cfg.corridor_width_m + pitch / math.sqrt(3.0) + 1e-7
            b_size = max(pitch, b_margin)
            r_height = pitch * math.sqrt(3.0) / 2.0
            forb_buckets = {
                (
                    math.floor(pitch * (int(row[1]) + 0.5 * int(row[2])) / b_size),
                    math.floor(r_height * int(row[2]) / b_size),
                )
                for row in forbidden_rows
                if row[0] == "cell"
            }
            extra_rows_list: list[np.ndarray] = []
            base_blocked_cnt = int(blocked_ticks.shape[0])
            pts_2d = (
                [(float(dp_static.xs[i]), float(dp_static.ys[i])) for i in range(n_cells_cnt)]
                if dp_static.fast_standard_edges
                else [graph.point(c)[:2] for c in cells]
            )
            for source in range(n_cells_cnt):
                _check_deadline(deadline)
                ax, ay = pts_2d[source]
                for j_idx in range(n_offsets_cnt):
                    tgt = int(targets[source, j_idx])
                    if tgt < 0:
                        continue
                    if (
                        dp_static.fast_standard_edges
                        and tmpl_safe[j_idx, int(dp_static.edge_nsub[source, j_idx])] != 0
                        and int(dp_static.edge_tkind[source, j_idx]) >= 0
                    ):
                        continue
                    bx, by = pts_2d[tgt]
                    x0 = math.floor((min(ax, bx) - b_margin) / b_size)
                    x1 = math.floor((max(ax, bx) + b_margin) / b_size)
                    y0 = math.floor((min(ay, by) - b_margin) / b_size)
                    y1 = math.floor((max(ay, by) + b_margin) / b_size)
                    if not any(
                        (bx_i, by_i) in forb_buckets
                        for bx_i in range(x0, x1 + 1)
                        for by_i in range(y0, y1 + 1)
                    ):
                        continue
                    static_e = _static_edge_footprints(graph, dp_static, source, tgt, False, False)
                    if static_e is None:
                        continue
                    e_ds, e_step_ticks, e_fps = static_e
                    e_offsets, e_space_ids = _edge_footprint_ids(dp_static, (source, tgt, False, False), e_fps)
                    if not _any_priced_space_kernel(e_space_ids, forb_space_offsets):
                        continue
                    ws, we = ds_windows_arrays(e_ds, e_step_ticks)
                    mask, any_mask = _scan_edge_blocked_windows_kernel(
                        ws, we, e_offsets, e_space_ids, forb_space_offsets, forb_space_steps, ticks,
                    )
                    if any_mask:
                        blocked_idx[source, j_idx] = base_blocked_cnt + len(extra_rows_list)
                        extra_rows_list.append(mask)
            if extra_rows_list:
                extra_stack = np.stack(extra_rows_list, axis=0)
                blocked_ticks = (
                    np.concatenate((blocked_ticks, extra_stack), axis=0)
                    if base_blocked_cnt > 0
                    else extra_stack
                )
    else:
        blocked_idx = np.full(targets.shape, -1, dtype=np.int32)
        blocked_ticks = np.zeros((0, ticks), dtype=np.uint8)
    has_blocked = bool(blocked_ticks.shape[0] > 0)

    def sequences(
        length: int, end: int, next_offset: int | None = None,
    ) -> Iterator[tuple[tuple[int, int, int, bool], ...]]:
        """Enumerate legal final edge sequences backward, enforcing interior turn classes."""
        if length == 0:
            yield ()
            return
        is_last = next_offset is None
        if dp_static.fast_standard_edges:
            preds = dp_static.preds
            incoming = [(int(preds[end, j]), j) for j in range(n_offsets_cnt) if preds[end, j] >= 0]
            if len(incoming) > 1:
                incoming.sort(key=lambda pair: pair[0])
            for source, j in incoming:
                if next_offset is not None and not allowed[headings[j], next_offset]:
                    continue
                if claim_series(source, end, is_last) is None:
                    continue
                for tail in sequences(length - 1, source, j):
                    yield (*tail, (source, end, j, is_last))
        else:
            for source, j, _edge in reverse.get(end, ()):
                if next_offset is not None and not allowed[headings[j], next_offset]:
                    continue
                if claim_series(source, end, is_last) is None:
                    continue
                for tail in sequences(length - 1, source, j):
                    yield (*tail, (source, end, j, is_last))

    ref_frac = Fraction(graph.reference)
    air_base_frac: dict[int | None, Fraction] = {
        lane: contribution * (endpoint_lengths[lane] - ref_frac) for lane, _, _ in graph.origins
    }
    valid_durs = durations[targets >= 0]
    min_step_ticks = int(valid_durs.min()) if valid_durs.size else 4
    max_route_edges = min(edge_limit, (ticks // max(1, min_step_ticks)) + 1)
    min_phys_units: dict[int | None, int] = {}
    for lane, o_cell, _ in graph.origins:
        o_pt = graph.point(o_cell)
        min_euclid = min(math.dist(o_pt, graph.point(d_cell)) for _, d_cell in graph.destinations)
        safe_dist = max(0.0, min_euclid - 1.0)
        min_phys_units[lane] = max(0, int((contribution * Fraction(safe_dist)) // scale) - max_route_edges)

    captured_bound: SuffixTableBound | None = None
    stage1_table_captured = False
    table: np.ndarray | None = None
    active: np.ndarray | None = None
    ground_weight_frac = Fraction(model.ground_weight)

    orig_spec = dp_static.origin_endpoint
    orig_offsets = _EMPTY_I32
    orig_rids = _EMPTY_I32
    orig_dep_blocked: np.ndarray | None = None
    if custom_endpoint_rows:
        n_deps = max(0, last_departure - fg.base_step + 1)
        o_offs = [0]
        o_rids_flat: list[int] = []
        o_blk = np.zeros(n_deps, dtype=np.uint8)
        any_o_blk = False
        for d_idx in range(n_deps):
            _check_deadline(deadline)
            dep_step = fg.base_step + d_idx
            o_rows = graph.rows(graph.endpoint(True, dep_step * float(cfg.dt_s)))
            if forbidden_rows and not o_rows.isdisjoint(forbidden_rows):
                o_blk[d_idx] = 1
                any_o_blk = True
            elif pos_row_to_id:
                d_rids = sorted(pos_row_to_id[r] for r in o_rows if r in pos_row_to_id)
                if d_rids:
                    o_rids_flat.extend(d_rids)
            o_offs.append(len(o_rids_flat))
        if any_o_blk:
            orig_dep_blocked = o_blk
        if o_rids_flat:
            orig_offsets = np.asarray(o_offs, dtype=np.int32)
            orig_rids = np.asarray(o_rids_flat, dtype=np.int32)
            orig_has_prices = True
        else:
            orig_has_prices = False
    else:
        if orig_spec.term_id is not None:
            orig_term_forb_arr = forb_term_arrays.get(orig_spec.term_id)
            orig_term_arr = priced_term_arrays.get(orig_spec.term_id)
            orig_has_forb = orig_term_forb_arr is not None
            orig_has_prices = orig_term_arr is not None
        else:
            orig_term_forb_arr = None
            orig_term_arr = None
            orig_has_forb = has_forb_spaces and _any_priced_space_kernel(
                dp_static.origin_space_ids, forb_space_offsets,
            )
            orig_has_prices = n_priced_sids > 0 and _any_priced_space_kernel(
                dp_static.origin_space_ids, space_row_offsets,
            )
        orig_hover_s = orig_spec.hover_s
        orig_dwell_s = orig_spec.dwell_s
        if orig_has_prices or orig_has_forb:
            n_deps = max(0, last_departure - fg.base_step + 1)
            cached_op = dp_static.orig_period_cache
            cached_nd = 0 if cached_op is None else int(cached_op[0].shape[0])
            if cached_nd >= n_deps:
                _check_deadline(deadline)
                assert cached_op is not None
                orig_p_starts = cached_op[0][:n_deps]
                orig_p_stops = cached_op[1][:n_deps]
            else:
                orig_p_starts = np.empty(n_deps, dtype=np.int32)
                orig_p_stops = np.empty(n_deps, dtype=np.int32)
                if cached_nd > 0 and cached_op is not None:
                    orig_p_starts[:cached_nd] = cached_op[0]
                    orig_p_stops[:cached_nd] = cached_op[1]
                orig_dur = orig_hover_s + orig_dwell_s
                for d_idx in range(cached_nd, n_deps):
                    _check_deadline(deadline)
                    t0_orig = (fg.base_step + d_idx) * 4.0
                    periods = terminal_claim_steps(t0_orig, t0_orig + orig_dur, cfg)
                    orig_p_starts[d_idx] = periods.start
                    orig_p_stops[d_idx] = periods.stop
                dp_static.orig_period_cache = (orig_p_starts, orig_p_stops)
            if orig_has_forb:
                dep_blk, any_dep_blk = _scan_endpoint_blocked_windows_kernel(
                    orig_p_starts,
                    orig_p_stops,
                    dp_static.origin_space_ids,
                    forb_space_offsets,
                    forb_space_steps,
                    orig_term_forb_arr is not None,
                    orig_term_forb_arr if orig_term_forb_arr is not None else _EMPTY_I32,
                )
                if any_dep_blk:
                    orig_dep_blocked = dep_blk
            if orig_has_prices:
                if orig_term_arr is not None:
                    orig_offsets, orig_rids, _ = _build_endpoint_term_csr_kernel(
                        orig_p_starts, orig_p_stops, orig_term_arr[0], orig_term_arr[1],
                        pos_units, _EMPTY_U8, _EMPTY_U8,
                    )
                else:
                    orig_offsets, orig_rids, _, stamp_cursor = _build_endpoint_space_csr_kernel(
                        orig_p_starts, orig_p_stops, dp_static.origin_space_ids,
                        space_row_offsets, space_row_steps, space_row_rids,
                        pos_units, _EMPTY_U8, _EMPTY_U8, seen_stamp, stamp_cursor,
                    )

    seq_blk_buf = np.empty(ticks, dtype=np.uint8) if (sink_blocked is not None or has_forb_spaces) else _EMPTY_U8

    for stage_index, (suffix_links, prefix_links) in enumerate(zip(suffix_depths, prefixes, strict=True)):
        _check_deadline(deadline)
        if suffix_links > 1 or prefix_links > 0:
            _require(
                minimum_root_dist > (suffix_links + max(1, prefix_links)) * edge_radius,
                "route_too_short_for_refinement",
            )
        begin = time.perf_counter()
        if table is None or stage1_table_captured:
            table = np.full((ticks, len(cells), allowed.shape[0]), INF, dtype=np.int64)
            active = np.zeros((ticks, len(cells)), dtype=np.uint8)
        else:
            table.fill(INF)
            assert active is not None
            active.fill(0)
        count = 0
        suffix_catalog: defaultdict[
            int, list[tuple[int, tuple[tuple[int, int, int, object, bool], ...]]]
        ] = defaultdict(list)
        for d_idx, (_di, _goal_cell, dest_node) in enumerate(dest_entries):
            dest_delta = dest_fold_delta_units[d_idx]
            for sequence in sequences(suffix_links, dest_node):
                count += 1
                src, _, j, _ = sequence[0]
                seed_headings = dp_static.allowed_seed_idx[j]
                suffix_catalog[src].append((d_idx, sequence))
                elapsed = 0
                suffix_cost = dest_delta
                e0 = e1 = e2 = e3 = 0
                s0_off = s0_rid = s1_off = s1_rid = s2_off = s2_rid = s3_off = s3_rid = _EMPTY_I32
                n_series = 0
                edge_blks: list[tuple[int, np.ndarray]] = []
                for source, end, edge_j, is_last in sequence:
                    series = claim_series(source, end, is_last)
                    _require(series is not None, "missing_suffix_series")
                    assert series is not None
                    if series is not _EMPTY_CSR:
                        off_arr, rid_arr = series
                        if n_series == 0:
                            e0, s0_off, s0_rid = elapsed, off_arr, rid_arr
                        elif n_series == 1:
                            e1, s1_off, s1_rid = elapsed, off_arr, rid_arr
                        elif n_series == 2:
                            e2, s2_off, s2_rid = elapsed, off_arr, rid_arr
                        else:
                            e3, s3_off, s3_rid = elapsed, off_arr, rid_arr
                        n_series += 1
                    blk = claim_blocked_cache.get((source, end, is_last))
                    if blk is not None:
                        edge_blks.append((elapsed, blk))
                    elapsed += int(durations[source, edge_j])
                    suffix_cost += int(costs[source, edge_j])
                if elapsed >= ticks or seed_headings.size == 0:
                    continue
                count_ticks = ticks - elapsed
                if sink_blocked is None and not edge_blks:
                    has_seq_blk = False
                    seq_blk_mask = _EMPTY_U8
                elif sink_blocked is not None and not edge_blks:
                    has_seq_blk = True
                    seq_blk_mask = sink_blocked[elapsed:ticks]
                elif sink_blocked is None and len(edge_blks) == 1:
                    b_off, b_arr = edge_blks[0]
                    has_seq_blk = True
                    seq_blk_mask = b_arr[b_off : b_off + count_ticks]
                else:
                    blk_view = seq_blk_buf[:count_ticks]
                    if sink_blocked is not None:
                        np.copyto(blk_view, sink_blocked[elapsed:ticks])
                    else:
                        blk_view.fill(0)
                    for b_off, b_arr in edge_blks:
                        blk_view |= b_arr[b_off : b_off + count_ticks]
                    has_seq_blk = True
                    seq_blk_mask = blk_view
                stamp_cursor = _seed_suffix_sequence_kernel(
                    table, active, src, seed_headings, count_ticks, suffix_cost, pos_units,
                    has_sink, sink_offsets, sink_rids, sink_units, elapsed, n_series,
                    e0, s0_off, s0_rid, e1, s1_off, s1_rid,
                    e2, s2_off, s2_rid, e3, s3_off, s3_rid,
                    seen_stamp, stamp_cursor, has_seq_blk, seq_blk_mask,
                )
        if has_blocked:
            _propagate_blocked(
                table, active, min_ticks_to_goal, targets, durations, costs, headings,
                dp_static.allowed_idx, dp_static.allowed_cnt, blocked_idx, blocked_ticks,
            )
        else:
            propagate(table, active, min_ticks_to_goal, targets, durations, costs, headings, allowed)

        bound_builder: Callable[[], SuffixTableBound] | None = None
        if retain_bound and suffix_links == 1 and not stage1_table_captured:
            stage1_table_captured = True
            stage1_table = table
            stage1_suffix_keys = (
                frozenset(pos_rows[int(i)] for i in np.flatnonzero(suffix_mask))
                if n_pos
                else _EMPTY_FROZENSET
            )
            stage1_sink_keys = (
                frozenset(pos_rows[int(i)] for i in np.flatnonzero(sink_mask))
                if n_pos
                else _EMPTY_FROZENSET
            )

            def _build_captured_bound() -> SuffixTableBound:
                """Materialize first-step root tables and the 1-leg SuffixTableBound on demand."""
                first_step_table: dict[int, np.ndarray] = {}
                for _, origin_cell, _ in graph.origins:
                    src_idx = cell_ids[origin_cell]
                    if src_idx in first_step_table:
                        continue
                    arr = np.full(ticks, INF, dtype=np.int64)
                    for j_idx, tgt in enumerate(targets[src_idx]):
                        if tgt < 0:
                            continue
                        static_first = _static_edge_footprints(graph, dp_static, src_idx, int(tgt), True, False)
                        if static_first is None:
                            continue
                        dur = int(durations[src_idx, j_idx])
                        if dur >= ticks:
                            continue
                        dest_vals = stage1_table[dur:, int(tgt), int(headings[j_idx])]
                        cand = np.where(dest_vals >= INF, INF, int(costs[src_idx, j_idx]) + dest_vals)
                        if has_forb_spaces:
                            f_offsets, f_space_ids = _edge_footprint_ids(
                                dp_static, (src_idx, int(tgt), True, False), static_first[2],
                            )
                            if _any_priced_space_kernel(f_space_ids, forb_space_offsets):
                                f_ds, f_step_ticks, _f_fps = static_first
                                _require(f_step_ticks == dur, "first_step_clock_drift")
                                f_ws, f_we = ds_windows_arrays(f_ds, f_step_ticks)
                                f_blk, any_f_blk = _scan_edge_blocked_windows_kernel(
                                    f_ws, f_we, f_offsets, f_space_ids,
                                    forb_space_offsets, forb_space_steps, ticks - dur,
                                )
                                if any_f_blk:
                                    cand[f_blk != 0] = INF
                        np.minimum(arr[: ticks - dur], cand, out=arr[: ticks - dur])
                    first_step_table[src_idx] = arr
                return SuffixTableBound(
                    table=stage1_table,
                    first_step_table=first_step_table,
                    sink_units=sink_units,
                    suffix_keys=stage1_suffix_keys,
                    sink_keys=stage1_sink_keys,
                    units=units,
                    lane_fold_m=lane_fold_m,
                    cell_ids=cell_ids,
                    base_tick=base_tick,
                    ticks=ticks,
                    last_departure=last_departure,
                    n_headings=int(allowed.shape[0]),
                    quantum=quantum,
                    coeff_pos=coeff_pos,
                    coeff_neg=coeff_neg,
                    reference=float(graph.reference),
                    max_length=float(graph.max_length),
                    rounding_guard=rounding_guard,
                    table_states=table_states,
                    pair_fold_m=pair_fold_m,
                    unconstrained_turns=dp_static.unconstrained_turns,
                )

            if defer_bound:
                bound_builder = _build_captured_bound
            else:
                captured_bound = _build_captured_bound()

        stage_suffix_mask = suffix_mask.copy() if n_pos else _EMPTY_U8
        prefix_rows_cache: dict[tuple[int, int, int, int, bool], frozenset[int] | None] = {}
        prefix_blocked: set[tuple[int, int, bool]] = set()

        def prefix_rows(source: int, edge: int, target: int, tick: int, first: bool) -> frozenset[int] | None:
            """Price exact non-suffix positive row IDs for one prefix corridor link, or None if forbidden."""
            nonlocal stamp_cursor
            p_key = (source, edge, target, tick, first)
            if p_key in prefix_rows_cache:
                return prefix_rows_cache[p_key]
            ef_key = (source, target, first, False)
            if ef_key in prefix_blocked:
                prefix_rows_cache[p_key] = None
                return None
            static_edge = _static_edge_footprints(graph, dp_static, source, target, first, False)
            if static_edge is None:
                prefix_blocked.add(ef_key)
                prefix_rows_cache[p_key] = None
                return None
            ds, step_ticks, footprints = static_edge
            _require(step_ticks == int(durations[source, edge]), "prefix_clock_drift")
            win_starts, win_stops = ds_windows_arrays(ds, step_ticks)
            part_offsets, part_space_ids = _edge_footprint_ids(dp_static, ef_key, footprints)
            if (
                has_forb_spaces
                and _any_priced_space_kernel(part_space_ids, forb_space_offsets)
                and _edge_tick_blocked_kernel(
                    win_starts, win_stops, tick, part_offsets, part_space_ids,
                    forb_space_offsets, forb_space_steps,
                )
            ):
                prefix_rows_cache[p_key] = None
                return None
            if n_priced_sids == 0 or not _any_priced_space_kernel(part_space_ids, space_row_offsets):
                prefix_rows_cache[p_key] = _EMPTY_INT_FROZENSET
                return _EMPTY_INT_FROZENSET
            rids_arr, stamp_cursor = _collect_non_suffix_edge_rids_kernel(
                win_starts[tick], win_stops[tick], part_offsets, part_space_ids,
                space_row_offsets, space_row_steps, space_row_rids,
                stage_suffix_mask, seen_stamp, stamp_cursor,
            )
            res = frozenset(rids_arr.tolist()) if rids_arr.shape[0] else _EMPTY_INT_FROZENSET
            prefix_rows_cache[p_key] = res
            return res

        def best_prefix(
            source: int,
            tick: int,
            heading: int | None,
            remaining: int,
            charged: frozenset[int],
            charged_sum: int,
            physical: int,
            best: int,
            path: tuple[int, ...],
        ) -> tuple[int, tuple[tuple[int, ...], int, int, frozenset[int]] | None]:
            """
            Search initial cruise links with branch-and-bound against the reverse suffix table.

            Parameters
            ------------
            - source (int): current DP cell index.
            - tick (int): 0-based clock offset from base_tick at source.
            - heading (int | None): incoming 0-based turn-class index, or None at takeoff root.
            - remaining (int): remaining prefix links to expand (>= 1).
            - charged (frozenset[int]): non-suffix positive row IDs accumulated along this prefix.
            - charged_sum (int): cached quantized unit sum of ``charged``.
            - physical (int): quantized physical air cost accumulated along this prefix.
            - best (int): active branch-and-bound upper cutoff in integer units.
            - path (tuple[int, ...]): DP cell indices visited from the takeoff root through source.

            Return
            --------
            - output (tuple[int, tuple | None]): tightest quantized root cost and winning prefix tuple.
            """
            selected = None
            for j, target in enumerate(targets[source]):
                if target < 0 or (heading is not None and not allowed[heading, j]):
                    continue
                nt = int(tick + durations[source, j])
                if nt >= ticks:
                    continue
                if heading is not None and has_blocked:
                    b_idx = int(blocked_idx[source, j])
                    if b_idx >= 0 and blocked_ticks[b_idx, tick] != 0:
                        continue
                rem_cost = int(table[nt, target, headings[j]])
                if rem_cost >= INF:
                    continue
                spent = int(costs[source, j]) + physical
                lower = spent + rem_cost
                if lower >= best:
                    continue
                if _static_edge_footprints(graph, dp_static, source, int(target), heading is None, False) is None:
                    continue
                paid = charged
                paid_sum = charged_sum
                if prefix_links:
                    p_rows = prefix_rows(source, j, target, tick, heading is None)
                    if p_rows is None:
                        continue
                    if p_rows:
                        paid = charged.union(p_rows)
                        paid_sum = sum(pos_units_list[r] for r in paid)
                optimistic = lower + paid_sum
                if optimistic >= best:
                    continue
                next_path = (*path, int(target))
                if remaining == 1:
                    selected = (next_path, nt, int(headings[j]), paid)
                    best = optimistic
                else:
                    value, found = best_prefix(
                        int(target), nt, int(headings[j]), remaining - 1, paid, paid_sum, spent, best, next_path,
                    )
                    if found is not None:
                        best, selected = value, found
            return best, selected

        best_total = INF
        root_floor = math.inf
        root: tuple[int, int | None] | None = None
        legal_roots = 0
        winning_first: tuple[tuple[int, ...], int, int, frozenset[int]] | None = None
        extra_cut = margin if extra_margin is None else extra_margin
        extra_branches: dict[tuple[int | None, int], tuple[float, int, int | None, tuple[tuple[int, ...], int, int, frozenset[int]]]] = {}
        for dep_idx, departure in enumerate(range(fg.base_step, last_departure + 1)):
            _check_deadline(deadline)
            ground_steps = (departure - fg.base_step) * 4
            if orig_dep_blocked is not None and orig_dep_blocked[dep_idx] != 0:
                continue
            if not orig_has_prices or orig_rids.shape[0] == 0:
                origin_pos = _EMPTY_INT_FROZENSET
                origin_pos_sum = 0
            else:
                o_lo = int(orig_offsets[dep_idx])
                o_hi = int(orig_offsets[dep_idx + 1])
                if o_lo >= o_hi:
                    origin_pos = _EMPTY_INT_FROZENSET
                    origin_pos_sum = 0
                else:
                    o_filtered = [
                        int(orig_rids[idx])
                        for idx in range(o_lo, o_hi)
                        if not stage_suffix_mask[int(orig_rids[idx])]
                    ]
                    if o_filtered:
                        origin_pos = frozenset(o_filtered)
                        origin_pos_sum = sum(pos_units_list[r] for r in origin_pos)
                    else:
                        origin_pos = _EMPTY_INT_FROZENSET
                        origin_pos_sum = 0
            origin_phys = 0
            ground_term = ground_weight_frac * ground_steps
            any_lane_can_beat = False
            for lane, cell, lane_steps in graph.origins:
                correction = int((ground_term + air_base_frac[lane]) // scale)
                if best_total < INF and correction + min_phys_units[lane] >= best_total:
                    continue
                any_lane_can_beat = True
                start_clock = (departure + fg.takeoff_steps[0] + lane_steps) * 4
                source = cell_ids[cell]
                tick0 = start_clock - base_tick
                best, first_sel = best_prefix(
                    source,
                    tick0,
                    None,
                    max(1, prefix_links),
                    origin_pos,
                    origin_pos_sum,
                    origin_phys,
                    best_total - correction,
                    (source,),
                )
                if collect_extra_limit > 0 and prefix_links == 0 and 0 <= tick0 < ticks:
                    for j_b, tgt_b in enumerate(targets[source]):
                        if tgt_b < 0:
                            continue
                        if has_blocked:
                            b_idx0 = int(blocked_idx[source, j_b])
                            if b_idx0 >= 0 and blocked_ticks[b_idx0, tick0] != 0:
                                continue
                        nt_b = int(tick0 + durations[source, j_b])
                        if nt_b >= ticks:
                            continue
                        tval = int(table[nt_b, tgt_b, headings[j_b]])
                        if tval >= INF:
                            continue
                        if _static_edge_footprints(graph, dp_static, source, int(tgt_b), True, False) is None:
                            continue
                        cand_lat = int(costs[source, j_b]) + tval + origin_pos_sum + correction
                        if cand_lat >= 2**52:
                            continue
                        cand_fl = math.nextafter(cand_lat * quantum - rounding_guard, -math.inf)
                        if cand_fl < extra_cut:
                            bkey = (lane, int(tgt_b))
                            prev_b = extra_branches.get(bkey)
                            if prev_b is None or cand_fl < prev_b[0]:
                                extra_branches[bkey] = (
                                    cand_fl,
                                    departure,
                                    lane,
                                    ((source, int(tgt_b)), nt_b, int(headings[j_b]), origin_pos),
                                )
                if first_sel is None:
                    continue
                legal_roots += 1
                lattice_floor = int(best) + correction
                _require(abs(lattice_floor) < 2**52, "lattice_floor_overflow")
                floor = math.nextafter(lattice_floor * quantum - rounding_guard, -math.inf)
                if floor < root_floor:
                    root_floor, root = floor, (departure, lane)
                    winning_first = first_sel
                    best_total = lattice_floor
            if best_total < INF and not any_lane_can_beat:
                break

        total_floor = min(late_floor, root_floor)
        _require(math.isfinite(total_floor) or total_floor == math.inf, "nonfinite_total_floor")
        if total_floor == math.inf:
            upper = -math.inf
        elif math.isfinite(margin):
            upper = math.nextafter(margin - total_floor, math.inf)
        else:
            upper = math.inf
        record: dict[str, object] = dict(
            flight=flight,
            suffix_links=suffix_links,
            prefix_links=prefix_links,
            suffixes=count,
            priced_cost_floor=total_floor,
            root_floor=root_floor,
            best_relaxed_root=root,
            root_incumbents=legal_roots,
            margin_slack=upper,
            elapsed_s=time.perf_counter() - begin,
        )
        if bound_builder is not None:
            record["_bound_builder"] = bound_builder
        if winning_first is None or root is None:
            _check_deadline(deadline)
            yield record, None, captured_bound
            continue

        def _reconstruct_witness(
            cand_root: tuple[int, int | None],
            cand_first: tuple[tuple[int, ...], int, int, frozenset[int]],
            *,
            strict: bool,
            cand_floor: float = -math.inf,
            best_skey_costs: Mapping[tuple[Cell, ...], float] | None = None,
        ) -> tuple[Route | None, int, set[RowKey], list[tuple[float, RowKey]], float, float, float] | None:
            """Reconstruct and canonicalize one witness route from an Endpoint DP prefix.

            Parameters
            ------------
            - cand_root (tuple[int, int | None]): ``(departure_step, origin_lane_idx)`` root.
            - cand_first (tuple[tuple[int, ...], int, int, frozenset[int]]): starting prefix nodes,
              tick offset, heading index, and paid positive row IDs.
            - strict (bool): enforce internal witness invariants and escalate diagnostics when True.
            - cand_floor (float): lower bound on the branch's canonical cost for spatial deduplication.
            - best_skey_costs (Mapping[tuple[Cell, ...], float] | None): best canonical cost seen so
              far per corner spatial key to skip dominated canonical rebuilds on extra branches.

            Return
            --------
            - output (tuple[Route | None, int, set[RowKey], list[tuple[float, RowKey]], float, float, float] | None):
              reconstructed route bundle, or ``None`` when non-strict branch filtering rejects it.
            """
            prefix_nodes, tick, heading, prefix_paid_ids = cand_first
            prefix_paid = (
                frozenset(pos_rows[r] for r in prefix_paid_ids) if prefix_paid_ids else _EMPTY_FROZENSET
            )
            node = prefix_nodes[-1]
            path = [cells[i] for i in prefix_nodes]
            witness_charged: set[RowKey] = set()
            winning_di: int | None = None
            while True:
                _check_deadline(deadline)
                value = int(table[tick, node, heading])
                ties = []
                for j, target in enumerate(targets[node]):
                    next_tick = int(tick + durations[node, j])
                    if target < 0 or not allowed[heading, j] or next_tick >= ticks:
                        continue
                    if has_blocked:
                        b_idx = int(blocked_idx[node, j])
                        if b_idx >= 0 and blocked_ticks[b_idx, tick] != 0:
                            continue
                    if int(table[next_tick, target, headings[j]]) + int(costs[node, j]) == value:
                        static_tie = _static_edge_footprints(graph, dp_static, node, int(target), False, False)
                        open_wall = static_tie is not None
                        hits_forbidden = False
                        if open_wall and has_forb_spaces:
                            assert static_tie is not None
                            t_offsets, t_space_ids = _edge_footprint_ids(
                                dp_static, (node, int(target), False, False), static_tie[2],
                            )
                            if _any_priced_space_kernel(t_space_ids, forb_space_offsets):
                                t_ds, t_step_ticks, _t_fps = static_tie
                                t_ws, t_we = ds_windows_arrays(t_ds, t_step_ticks)
                                hits_forbidden = _edge_tick_blocked_kernel(
                                    t_ws, t_we, tick, t_offsets, t_space_ids,
                                    forb_space_offsets, forb_space_steps,
                                )
                        ties.append((not open_wall, hits_forbidden, int(target), next_tick, int(headings[j])))
                if ties:
                    _blocked, _forb, node, tick, heading = min(ties)
                    path.append(cells[node])
                    continue
                found = False
                for d_idx, sequence in suffix_catalog[node]:
                    if not allowed[heading, sequence[0][2]]:
                        continue
                    total_ticks = sum(int(durations[source, j]) for source, _, j, _ in sequence)
                    if tick + total_ticks >= ticks:
                        continue
                    if sink_blocked is not None and sink_blocked[tick + total_ticks] != 0:
                        continue
                    elapsed = 0
                    charged_ids: set[int] = set()
                    air_cost = dest_fold_delta_units[d_idx]
                    blocked_seq = False
                    for source, end, j, is_last in sequence:
                        series = claim_series(source, end, is_last)
                        if strict:
                            _require(series is not None, "missing_witness_series")
                        elif series is None:
                            blocked_seq = True
                            break
                        assert series is not None
                        blk = claim_blocked_cache.get((source, end, is_last))
                        if blk is not None and blk[tick + elapsed] != 0:
                            blocked_seq = True
                            break
                        if series is not _EMPTY_CSR:
                            s_off, s_rid = series
                            t_idx = tick + elapsed
                            charged_ids.update(s_rid[int(s_off[t_idx]):int(s_off[t_idx + 1])].tolist())
                        elapsed += int(durations[source, j])
                        air_cost += int(costs[source, j])
                    if blocked_seq or tick + elapsed >= ticks:
                        continue
                    if has_sink:
                        t_idx = tick + elapsed
                        charged_ids.update(
                            sink_rids[int(sink_offsets[t_idx]):int(sink_offsets[t_idx + 1])].tolist()
                        )
                    if air_cost + sum(pos_units_list[r] for r in charged_ids) == value:
                        path.extend(cells[end] for _, end, _, _ in sequence)
                        tick += elapsed
                        witness_charged = {pos_rows[r] for r in charged_ids}
                        winning_di = dest_entries[d_idx][0]
                        found = True
                        break
                if strict:
                    _require(found, "witness_reconstruction_failed")
                elif not found:
                    return None
                break

            path_tuple = tuple(path)
            if not strict and best_skey_costs is not None:
                prev_best_cost = best_skey_costs.get(corners_spatial_key(path_tuple))
                if prev_best_cost is not None and cand_floor >= prev_best_cost - 1e-8:
                    return None
            candidate = Route(flight, cand_root[0], 0, cand_root[1], winning_di, path_tuple, 0.0)
            route_out = graph.canonical_route(candidate, model)
            if strict:
                need_escalation_probe = bool(forbidden_rows) and stage_index + 1 < len(suffix_depths)
                endpoint_forbidden_hit = False
                if route_out is not None:
                    if not route_out.claims.isdisjoint(forbidden_rows):
                        if need_escalation_probe:
                            endpoint_forbidden_hit = not _endpoint_row_union(graph, candidate).isdisjoint(forbidden_rows)
                        route_out = None
                elif need_escalation_probe:
                    endpoint_forbidden_hit = not _endpoint_row_union(graph, candidate).isdisjoint(forbidden_rows)
                record["endpoint_forbidden_hit"] = endpoint_forbidden_hit
            elif route_out is not None and not route_out.claims.isdisjoint(forbidden_rows):
                return None
            if route_out is None:
                return None, tick, witness_charged, [], math.inf, -math.inf, math.inf
            retained = set(witness_charged)
            if strict:
                _require(retained.isdisjoint(prefix_paid), "prefix_suffix_row_overlap")
            elif not retained.isdisjoint(prefix_paid):
                return None
            retained.update(prefix_paid)
            if strict:
                _require(retained.issubset(route_out.claims), "retained_rows_outside_canonical_claims")
            elif not retained.issubset(route_out.claims):
                return None
            omitted_rows = (
                sorted(
                    ((prices.get(row, 0.0), row) for row in route_out.claims - retained if prices.get(row, 0.0) > 0.0),
                    reverse=True,
                )
                if strict
                else []
            )
            claims_cost = math.fsum(prices.get(row, 0.0) for row in route_out.claims)
            route_cost = route_out.physical_cost + claims_cost
            if strict:
                _require(total_floor <= route_cost + 1e-8, "canonical_cost_below_floor")
            elif total_floor > route_cost + 1e-8:
                return None
            gain = margin - route_cost if math.isfinite(margin) else math.inf
            if strict:
                if math.isfinite(margin):
                    _require(gain <= upper + 1e-8, "canonical_gain_exceeds_bound")
                _require(graph.intent(route_out).volumes[-1].t_start == tick + base_tick, "arrival_clock_mismatch")
            elif math.isfinite(margin) and gain > upper + 1e-8:
                return None
            return route_out, tick, witness_charged, omitted_rows, route_cost, gain, claims_cost

        primary_recon = _reconstruct_witness(root, winning_first, strict=True)
        assert primary_recon is not None
        route, _tick, _witness_charged, omitted, route_cost, gain, claims_cost = primary_recon
        if route is not None:
            record.update(
                omitted_rows=omitted,
                canonical_cost=route_cost,
                canonical_gain=gain,
                canonical_physical=route.physical_cost,
                canonical_claim_cost=claims_cost,
            )
        _check_deadline(deadline)
        if collect_extra_limit > 0 and prefix_links == 0:
            # Also gather 2-hop outgoing branches from the best root so routes diverging after
            # a shared first edge are represented alongside distinct first-edge exits.
            w_prefix, w_nt, w_hdg, w_pos_ids = winning_first
            w_dep, w_lane = root
            w_node = w_prefix[-1]
            w_edge_cost = int(costs[w_prefix[0], targets[w_prefix[0]].tolist().index(w_node)]) if len(w_prefix) >= 2 else 0
            w_corr = int(
                (ground_weight_frac * ((w_dep - fg.base_step) * 4) + air_base_frac[w_lane])
                // scale
            )
            w_pos_units = sum(pos_units_list[r] for r in w_pos_ids) if w_pos_ids else 0
            two_hop: list[tuple[float, int, int | None, tuple[tuple[int, ...], int, int, frozenset[int]]]] = []
            for j2, tgt2 in enumerate(targets[w_node]):
                if tgt2 < 0 or not allowed[w_hdg, j2]:
                    continue
                if has_blocked:
                    b_idx2 = int(blocked_idx[w_node, j2])
                    if b_idx2 >= 0 and blocked_ticks[b_idx2, w_nt] != 0:
                        continue
                nt2 = int(w_nt + durations[w_node, j2])
                if nt2 >= ticks:
                    continue
                tval2 = int(table[nt2, tgt2, headings[j2]])
                if tval2 >= INF:
                    continue
                if _static_edge_footprints(graph, dp_static, w_node, int(tgt2), False, False) is None:
                    continue
                lat2 = w_edge_cost + int(costs[w_node, j2]) + tval2 + w_pos_units + w_corr
                if lat2 >= 2**52:
                    continue
                fl2 = math.nextafter(lat2 * quantum - rounding_guard, -math.inf)
                if fl2 < extra_cut:
                    two_hop.append((
                        fl2, w_dep, w_lane,
                        ((*w_prefix, int(tgt2)), nt2, int(headings[j2]), w_pos_ids),
                    ))
            branch_candidates = sorted(extra_branches.values(), key=lambda item: item[0])
            branch_candidates.extend(sorted(two_hop, key=lambda item: item[0])[:8])
            branch_candidates.sort(key=lambda item: item[0])
            extra_witnesses: list[Route] = []
            best_skey_costs: dict[tuple[Cell, ...], float] = {}
            if route is not None:
                best_skey_costs[corners_spatial_key(route.cell_path)] = route_cost
            seen_paths: set[tuple[int, int | None, tuple[Cell, ...]]] = (
                {(route.departure_step, route.origin_lane_idx, route.cell_path)}
                if route is not None
                else set()
            )
            extra_target = collect_extra_target if collect_extra_target > 0 else collect_extra_limit
            for b_fl, b_dep, b_lane, b_first in branch_candidates[:collect_extra_limit]:
                if len(extra_witnesses) >= extra_target:
                    break
                if (b_dep, b_lane) == root and b_first[0] == winning_first[0]:
                    continue
                if deadline is not None and time.perf_counter() >= deadline:
                    break
                try:
                    recon = _reconstruct_witness(
                        (b_dep, b_lane),
                        b_first,
                        strict=False,
                        cand_floor=b_fl,
                        best_skey_costs=best_skey_costs,
                    )
                except TimeoutError:
                    break
                if recon is None or recon[0] is None:
                    continue
                extra_r = recon[0]
                extra_cost = recon[4]
                skey = corners_spatial_key(extra_r.cell_path)
                prev_skey_cost = best_skey_costs.get(skey)
                if prev_skey_cost is None or extra_cost < prev_skey_cost - 1e-12:
                    best_skey_costs[skey] = extra_cost
                sig = (extra_r.departure_step, extra_r.origin_lane_idx, extra_r.cell_path)
                if sig in seen_paths:
                    continue
                seen_paths.add(sig)
                extra_witnesses.append(extra_r)
            record["extra_routes"] = tuple(extra_witnesses)
        yield record, route, captured_bound


def build_suffix_table_bound(
    graph: ZetaGraph,
    prices: Mapping[RowKey, float],
    model: CostModel,
    margin: float,
    forbidden_rows: AbstractSet[RowKey] = frozenset(),
    *,
    deadline: float | None = None,
    max_table_states: int = DEFAULT_MAX_TABLE_STATES,
) -> SuffixTableBound | None:
    """
    Build the 1-leg Endpoint DP SuffixTableBound standalone for direct unit-test and diagnostic use.

    Parameters
    ------------
    - graph (ZetaGraph): flight graph and exact reservation/timing authority.
    - prices (Mapping[RowKey, float]): full frozen dual vector.
    - model (CostModel): physical cost weights.
    - margin (float): target or incumbent cost cutoff, or math.inf when unbounded.
    - forbidden_rows (AbstractSet[RowKey]): hard-excluded capacity rows.
    - deadline (float | None): optional monotonic cutoff.
    - max_table_states (int): dense table state ceiling.

    Return
    --------
    - output (SuffixTableBound | None): prepared suffix bound, or None if an eligibility guard declines.
    """
    gen = _certificates_with_handoff(
        graph,
        prices,
        model,
        margin,
        forbidden_rows,
        (1,),
        deadline=deadline,
        max_table_states=max_table_states,
        prefix_schedule=(0,),
    )
    try:
        with closing(gen):
            next(gen)
            _record, _route, bound = next(gen)
            return bound
    except (_DeclineEndpointDP, TimeoutError):
        return None


def run_endpoint_dp_check(
    graph: ZetaGraph,
    exact_prices: Mapping[RowKey, float],
    settings: SearchSettings,
    forbidden_rows: AbstractSet[RowKey] = frozenset(),
    known_routes: AbstractSet[Route] = frozenset(),
    *,
    incumbent_cost: float = math.inf,
    deadline: float | None = None,
    skip_bound_on_stop: bool = False,
) -> EndpointDPOutcome:
    """
    Execute the 1-leg (and adaptive 2-end) Endpoint DP check and return its route, bound, and 1-leg table.

    Parameters
    ------------
    - graph (ZetaGraph): active flight graph suspended at the expansion checkpoint.
    - exact_prices (Mapping[RowKey, float]): full un-snapped frozen dual vector.
    - settings (SearchSettings): physical cost weights, target_cost, epsilon, and gain_stop.
    - forbidden_rows (AbstractSet[RowKey]): hard-excluded reservations.
    - known_routes (AbstractSet[Route]): canonical routes already in the master pool.
    - incumbent_cost (float): best full-price feasible route cost found so far, or math.inf.
    - deadline (float | None): monotonic cutoff shared with Zeta*.
    - skip_bound_on_stop (bool): omit SuffixTableBound construction when caller stops immediately.

    Return
    --------
    - output (EndpointDPOutcome): witness route, exact-price cost floor, and 1-leg SuffixTableBound.
    """
    started = time.perf_counter()
    if deadline is not None and (not math.isfinite(deadline) or started >= deadline):
        return EndpointDPOutcome(
            None, -math.inf, math.inf, None, 0, time.perf_counter() - started, declined_reason="deadline",
        )

    opt = graph.options
    early_return = opt.early_return and settings.target_cost is not None
    margin = float(settings.target_cost) if early_return else float(incumbent_cost)
    tol = min(1e-7, settings.epsilon * 0.1)
    model = settings.model
    total_states = 0
    two_end_used = False
    captured_bound: SuffixTableBound | None = None
    deferred_bound: Callable[[], SuffixTableBound | None] | None = None
    best_route: Route | None = None
    best_floor = -math.inf
    best_upper = math.inf
    distinct_pool = (
        SpatiallyDistinctPool(settings.max_routes, settings.max_spatial_overlap)
        if settings.max_routes > 1
        else None
    )

    def _consider_candidate(cand: Route | None) -> None:
        """Admit a non-known, non-forbidden route into ``distinct_pool`` when eligible."""
        if distinct_pool is None or cand is None or cand in known_routes:
            return
        if forbidden_rows and not cand.claims.isdisjoint(forbidden_rows):
            return
        c_cost = math.fsum(exact_prices.get(row, 0.0) for row in cand.claims)
        total_c = cand.physical_cost + c_cost
        if multi_route_pool_eligible(
            total_c, cand.physical_cost, c_cost, settings, early_return=early_return
        ):
            distinct_pool.try_add(total_c, total_c, cand)

    def _upper_from_floor(floor_val: float) -> float:
        """Compute reduced-cost upper bound relative to target_cost when present."""
        if floor_val == math.inf:
            return -math.inf
        if settings.target_cost is not None and math.isfinite(floor_val):
            return math.nextafter(float(settings.target_cost) - floor_val, math.inf)
        return math.inf

    try:
        edge_radius = opt.connection_radius_m + 1e-7
        deep_supported = (
            bool(graph.origins)
            and bool(graph.destinations)
            and min(
                math.dist(graph.point(o_cell), graph.point(d_cell))
                for _, o_cell, _ in graph.origins
                for _, d_cell in graph.destinations
            )
            > 4.0 * edge_radius
        )
        depths = (1, 2) if deep_supported else (1,)
        prefixes = (0, 2) if deep_supported else (0,)
        extra_limit = 16 if settings.max_routes > 1 else 0
        extra_target = max(4, 2 * (settings.max_routes - 1)) if settings.max_routes > 1 else 0
        extra_margin = (
            float(settings.target_cost) - settings.epsilon
            if (early_return or settings.target_cost is not None)
            else math.inf
        )

        gen = _certificates_with_handoff(
            graph,
            exact_prices,
            model,
            margin,
            forbidden_rows,
            depths,
            deadline=deadline,
            max_table_states=opt.endpoint_dp_max_states,
            prefix_schedule=prefixes,
            retain_bound=opt.endpoint_dp_table_handoff,
            defer_bound=skip_bound_on_stop,
            collect_extra_limit=extra_limit,
            collect_extra_target=extra_target,
            extra_margin=extra_margin,
        )
        with closing(gen) as series:
            setup, _, _ = next(series)
            stage_states = int(setup["table_states"])  # type: ignore[arg-type]
            first, first_route, captured_bound = next(series)
            bound_builder = first.pop("_bound_builder", None)
            total_states += stage_states
            best_route = first_route
            best_floor = float(first["priced_cost_floor"])  # type: ignore[arg-type]
            best_upper = _upper_from_floor(best_floor)
            _consider_candidate(first_route)
            for extra_r in first.get("extra_routes", ()):  # type: ignore[union-attr]
                _consider_candidate(extra_r)

            first_cost = float(first.get("canonical_cost", math.inf))  # type: ignore[arg-type]
            first_gain = (
                float(settings.target_cost) - first_cost
                if settings.target_cost is not None and math.isfinite(first_cost)
                else -math.inf
            )
            first_claim_cost = float(first.get("canonical_claim_cost", math.inf))  # type: ignore[arg-type]
            first_improves = (
                early_return
                and first_route is not None
                and first_route not in known_routes
                and first_gain > settings.epsilon
                and settings.accepts(first_route.physical_cost, first_claim_cost)
            )
            best_route_cost = first_cost
            best_route_improves = first_improves
            effective_stop = max(settings.epsilon, settings.gain_stop)
            endpoint_forbidden_hit = bool(first.get("endpoint_forbidden_hit", False))
            should_escalate = False
            if deep_supported and best_floor < math.inf:
                gap_needed: float | None = None
                if early_return:
                    if not first_improves and best_upper >= effective_stop:
                        gap_needed = best_upper - effective_stop
                else:
                    active_best = min(float(incumbent_cost), first_cost)
                    if not (math.isfinite(active_best) and best_floor >= active_best - tol):
                        gap_needed = (active_best - best_floor) - tol
                if gap_needed is not None:
                    if endpoint_forbidden_hit:
                        should_escalate = True
                    elif math.isfinite(gap_needed) and first_route is not None:
                        omitted = first.get("omitted_rows", ())
                        recoverable = (
                            math.fsum(
                                p for p, row in omitted  # type: ignore[misc]
                                if row in _endpoint_row_union(graph, first_route)
                            )
                            if omitted
                            else 0.0
                        )
                        should_escalate = recoverable >= gap_needed

            if should_escalate:
                try:
                    second, refined_route, _ = next(series)
                    two_end_used = True
                    total_states += stage_states
                    second_floor = float(second["priced_cost_floor"])  # type: ignore[arg-type]
                    if second_floor >= best_floor:
                        best_floor = second_floor
                        best_upper = _upper_from_floor(best_floor)
                    _consider_candidate(refined_route)
                    if refined_route is not None:
                        refined_cost = float(second.get("canonical_cost", math.inf))  # type: ignore[arg-type]
                        if early_return:
                            refined_gain = float(settings.target_cost) - refined_cost
                            refined_claim_cost = float(second.get("canonical_claim_cost", math.inf))  # type: ignore[arg-type]
                            refined_improves = (
                                refined_route not in known_routes
                                and refined_gain > settings.epsilon
                                and settings.accepts(refined_route.physical_cost, refined_claim_cost)
                            )
                            if (
                                best_route is None
                                or (refined_improves and not first_improves)
                                or (refined_improves == first_improves and refined_gain > first_gain)
                            ):
                                best_route = refined_route
                                best_route_cost = refined_cost
                                best_route_improves = refined_improves
                        elif best_route is None or refined_cost < first_cost:
                            best_route = refined_route
                            best_route_cost = refined_cost
                except (_DeclineEndpointDP, TimeoutError):
                    pass

            if opt.endpoint_dp_table_handoff and captured_bound is None and bound_builder is not None:
                caller_will_stop = False
                if skip_bound_on_stop:
                    if early_return:
                        active_best_er = min(float(incumbent_cost), best_route_cost)
                        eff_floor = min(best_floor, active_best_er) if math.isfinite(active_best_er) else best_floor
                        if math.isfinite(eff_floor) or eff_floor == math.inf:
                            dp_upper = _upper_from_floor(eff_floor)
                            if dp_upper <= settings.epsilon or dp_upper < effective_stop:
                                caller_will_stop = True
                        if (
                            best_route_improves
                            and best_route is not None
                            and not opt.price_snap
                            and best_route_cost < float(incumbent_cost)
                        ):
                            caller_will_stop = True
                    else:
                        active_best_non_er = min(float(incumbent_cost), best_route_cost)
                        if (
                            distinct_pool is None
                            or len(distinct_pool) >= settings.max_routes
                            or settings.extra_route_expansions == 0
                            or (
                                settings.target_cost is not None
                                and best_floor >= float(settings.target_cost) - settings.epsilon
                            )
                        ) and (
                            (math.isfinite(active_best_non_er) and best_floor >= active_best_non_er - tol)
                            or (not math.isfinite(active_best_non_er) and best_floor == math.inf)
                        ):
                            caller_will_stop = True
                if caller_will_stop:
                    def _deferred_bound() -> SuffixTableBound | None:
                        try:
                            return bound_builder()  # type: ignore[operator]
                        except (_DeclineEndpointDP, TimeoutError):
                            return None

                    deferred_bound = _deferred_bound
                else:
                    captured_bound = bound_builder()  # type: ignore[operator]
    except (_DeclineEndpointDP, TimeoutError) as exc:
        return EndpointDPOutcome(
            best_route,
            best_floor,
            best_upper,
            captured_bound,
            total_states,
            time.perf_counter() - started,
            two_end_used=two_end_used,
            declined_reason=str(exc) or type(exc).__name__,
            extra_routes=distinct_pool.extras_excluding(best_route) if distinct_pool is not None else (),
        )

    return EndpointDPOutcome(
        best_route,
        best_floor,
        best_upper,
        captured_bound,
        total_states,
        time.perf_counter() - started,
        two_end_used=two_end_used,
        build_suffix_bound=deferred_bound,
        extra_routes=distinct_pool.extras_excluding(best_route) if distinct_pool is not None else (),
    )
