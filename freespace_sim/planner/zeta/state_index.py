"""Exact numeric continuation keys shared by every compact Zeta search domain."""

from __future__ import annotations

import math
import struct

import cython
import numpy as np

from .priority import TIE_BAND


if not cython.compiled:
    def _zeta_state_bits(value: float) -> int:
        """Match the native hash while identifying both representations of zero."""
        return 0 if value == 0.0 else struct.unpack("=Q", struct.pack("=d", value))[0]

    def _zeta_state_mix(first: int, second: int) -> int:
        """Match the native unsigned mixing; equality is always checked separately."""
        mask = (1 << 64) - 1
        second = (second + 0x9E3779B97F4A7C15) & mask
        second = ((second ^ (second >> 30)) * 0xBF58476D1CE4E5B9) & mask
        second = ((second ^ (second >> 27)) * 0x94D049BB133111EB) & mask
        return ((first ^ second ^ (second >> 31)) * 0x9E3779B97F4A7C15) & mask

    def _zeta_nextafter_down(x: float) -> float:
        """Step one ULP toward negative infinity."""
        return math.nextafter(x, -math.inf)

    def _zeta_rint(x: float) -> float:
        """Round to nearest integer using round-half-to-even, matching C rint()."""
        return float(round(x))

    def _zeta_price_floor(
        cost: float, positive: float, negative: float, error: float, tolerance: float,
    ) -> float:
        """Match native downward reservation-price floor arithmetic."""
        if (not math.isfinite(cost) or not math.isfinite(positive)
                or not math.isfinite(negative) or not math.isfinite(error)):
            return -math.inf
        credit = math.nextafter(positive + negative, -math.inf)
        credit = math.nextafter(credit - error, -math.inf)
        value = math.nextafter(cost + credit, -math.inf)
        return math.nextafter(value - tolerance, -math.inf)

    def _zeta_suffix_combine(
        ground: float, length: float, fold_val: float, reference: float,
        coeff_pos: float, coeff_neg: float, eff_units: int, quantum: float,
        positive_paid: float, ov: float, n_paid: int,
        negative: float, combined_guard: float,
    ) -> float:
        """Combine Endpoint DP suffix units and signed overlaps using downward arithmetic."""
        if n_paid == 0 or ov <= 0.0:
            interior_positive = positive_paid if positive_paid > 0.0 else 0.0
        else:
            ov_up = ov + (n_paid + 2) * math.ulp(ov)
            interior_positive = (
                max(0.0, math.nextafter(positive_paid - ov_up, -math.inf))
                if positive_paid > ov_up
                else 0.0
            )
        s1 = math.nextafter(length + fold_val, -math.inf)
        delta_m = math.nextafter(s1 - reference, -math.inf)
        coeff = coeff_pos if delta_m >= 0.0 else coeff_neg
        air_offset = math.nextafter(coeff * delta_m, -math.inf)
        rem_value = math.nextafter(eff_units * quantum, -math.inf)
        total = math.nextafter(ground + air_offset, -math.inf)
        total = math.nextafter(total + rem_value, -math.inf)
        total = math.nextafter(total + interior_positive, -math.inf)
        total = math.nextafter(total + negative, -math.inf)
        total = math.nextafter(total - combined_guard, -math.inf)
        return total if math.isfinite(total) else -math.inf


class _StateIndex:
    """Intern exact, broad and length-independent continuations without tuple keys.

    Attributes
    ------------
    - size (int): stable IDs issued; entries are never retired or recycled.
    - slots (memoryview): open-addressed hash slots, each holding an entry ID or -1.
    - integers, clocks (memoryview): exact key fields, with no time or length rounding.
    - hashes (memoryview): cached hashes used only for lookup and resizing.
    """

    def __init__(self) -> None:
        """Allocate small geometric-growth tables owned by one pricing call."""
        self.size = 0
        self.slots = memoryview(np.full(1024, -1, dtype=np.int64))
        self.integers = memoryview(np.empty((5, 512), dtype=np.int64))
        self.clocks = memoryview(np.empty((3, 512), dtype=np.float64))
        self.hashes = memoryview(np.empty(512, dtype=np.uint64))

    def _grow(self) -> None:
        """Grow storage and rehash existing IDs without changing their identity or order."""
        capacity: cython.Py_ssize_t = self.integers.shape[1] * 2
        integers = np.empty((5, capacity), dtype=np.int64)
        clocks = np.empty((3, capacity), dtype=np.float64)
        hashes = np.empty(capacity, dtype=np.uint64)
        integers[:, :self.size] = self.integers
        clocks[:, :self.size] = self.clocks
        hashes[:self.size] = self.hashes
        self.integers, self.clocks, self.hashes = memoryview(integers), memoryview(clocks), memoryview(hashes)
        self.slots = memoryview(np.full(capacity * 2, -1, dtype=np.int64))
        mask: cython.ulonglong = self.slots.shape[0] - 1
        slot: cython.ulonglong
        index: cython.Py_ssize_t
        for index in range(self.size):
            slot = self.hashes[index] & mask
            while self.slots[slot] >= 0:
                slot = (slot + 1) & mask
            self.slots[slot] = index

    def _intern(
        self, kind: cython.longlong, node: cython.longlong, context: cython.longlong,
        stamp: cython.double, length: cython.double, canonical: cython.double,
        roles: cython.longlong, sequence: cython.longlong, hashed: cython.ulonglong,
    ) -> cython.Py_ssize_t:
        """Resolve collisions by all original fields before returning a stable group ID.

        Parameters
        ------------
        - kind (int): exact, broad or length-independent projection discriminator.
        - node, context, roles, sequence (int): original discrete fields of the projection.
        - stamp, length, canonical (float): original unrounded continuous fields.
        - hashed (int): unsigned lookup hash; equality still checks every field above.

        Return
        --------
        - output (int): existing or newly allocated stable group ID.
        """
        if self.size == self.integers.shape[1]:
            self._grow()
        mask: cython.ulonglong = self.slots.shape[0] - 1
        slot: cython.ulonglong = hashed & mask
        index: cython.Py_ssize_t = self.slots[slot]
        while index >= 0:
            if (self.hashes[index] == hashed and self.integers[0, index] == kind
                    and self.integers[1, index] == node and self.integers[2, index] == context
                    and self.integers[3, index] == roles and self.integers[4, index] == sequence
                    and self.clocks[0, index] == stamp and self.clocks[1, index] == length
                    and self.clocks[2, index] == canonical):
                return index
            slot = (slot + 1) & mask
            index = self.slots[slot]
        index = self.size
        self.integers[0, index] = kind
        self.integers[1, index] = node
        self.integers[2, index] = context
        self.integers[3, index] = roles
        self.integers[4, index] = sequence
        self.clocks[0, index] = stamp
        self.clocks[1, index] = length
        self.clocks[2, index] = canonical
        self.hashes[index] = hashed
        self.slots[slot] = index
        self.size += 1
        return index

    def keys(
        self, node: cython.longlong, context: cython.longlong, stamp: cython.double,
        length: cython.double, canonical: cython.double, terminal: cython.bint,
        first: cython.bint, sequence: cython.longlong, broad: cython.bint, shorter: cython.bint,
    ) -> tuple:
        """Return IDs for precisely the key projections allowed by the caller's guards.

        Parameters
        ------------
        - node, context, sequence (int): unchanged interned waypoint, context and sequence IDs.
        - stamp, length, canonical (float): exact arrival and both accumulated lengths.
        - terminal, first (bool): endpoint and first-segment roles.
        - broad, shorter (bool): whether the caller has certified these comparisons.

        Return
        --------
        - output (tuple): exact ID, optional sequence-independent ID, optional length-independent ID.
          Hash collisions never establish equivalence; all retained fields must compare equal.
        """
        if not (math.isfinite(stamp) and math.isfinite(length) and math.isfinite(canonical)):
            raise ValueError("native state keys require finite clocks and lengths")
        if node < 0 or context < 0 or sequence < 0:
            raise ValueError("native state keys require nonnegative interned IDs")
        roles: cython.longlong = 2 * terminal + first
        common: cython.ulonglong = _zeta_state_mix(node, context)
        common = _zeta_state_mix(_zeta_state_mix(common, roles), _zeta_state_bits(stamp))
        distances: cython.ulonglong = _zeta_state_mix(
            _zeta_state_mix(common, _zeta_state_bits(length)), _zeta_state_bits(canonical))
        exact = self._intern(0, node, context, stamp, length, canonical, roles, sequence,
                             _zeta_state_mix(distances, sequence))
        broad_id = self._intern(1, node, context, stamp, length, canonical, roles, 0,
                                _zeta_state_mix(distances, 1)) if broad else None
        length_id = self._intern(2, node, context, stamp, 0.0, 0.0, roles, 0,
                                 _zeta_state_mix(common, 2)) if broad and shorter else None
        return exact, broad_id, length_id


class _NativeClosestFirstQueue:
    """Native typed-buffer ClosestFirstQueue preserving exact tie and cutoff semantics.

    Attributes
    ------------
    - last_kind, last_wlabel, last_index (int): unpacked work tuple from the most recent pop_step.
    - entry_count, next_serial, live_count (int): allocated entry high-water mark, monotonic serial, and live label count.
    - cutoff, tie_band (float): active closest-first eligibility upper bound and relative floor tie band.
    """

    def __init__(self) -> None:
        """Allocate initial typed arenas and min-heaps for one flight search."""
        cap = 1024
        self.last_kind = 0
        self.last_wlabel = 0
        self.last_index = 0
        self.entry_count = 0
        self.next_serial = 0
        self.raw_size = 0
        self.out_size = 0
        self.elig_size = 0
        self.live_count = 0
        self.cutoff = -math.inf
        self.tie_band = float(TIE_BAND)
        self.e_floor = memoryview(np.empty(cap, dtype=np.float64))
        self.e_dist = memoryview(np.empty(cap, dtype=np.float64))
        self.e_serial = memoryview(np.empty(cap, dtype=np.int64))
        self.e_label = memoryview(np.empty(cap, dtype=np.int64))
        self.e_kind = memoryview(np.empty(cap, dtype=np.int64))
        self.e_wlabel = memoryview(np.empty(cap, dtype=np.int64))
        self.e_index = memoryview(np.empty(cap, dtype=np.int64))
        self.live_serial = memoryview(np.full(cap, -1, dtype=np.int64))
        self.raw_heap = memoryview(np.empty(cap, dtype=np.int64))
        self.out_heap = memoryview(np.empty(cap, dtype=np.int64))
        self.elig_heap = memoryview(np.empty(cap, dtype=np.int64))

    def __bool__(self) -> bool:
        """Return whether any pending work is live."""
        return self.live_count > 0

    def _grow_live(self, label: cython.Py_ssize_t) -> None:
        """Double the per-label active-serial map to cover label."""
        old_cap: cython.Py_ssize_t = self.live_serial.shape[0]
        new_cap: cython.Py_ssize_t = old_cap
        while new_cap <= label:
            new_cap *= 2
        grown = np.full(new_cap, -1, dtype=np.int64)
        grown[:old_cap] = self.live_serial
        self.live_serial = memoryview(grown)

    def _grow_entries(self) -> None:
        """Double the entry payload arena."""
        old_cap: cython.Py_ssize_t = self.e_floor.shape[0]
        new_cap: cython.Py_ssize_t = old_cap * 2
        n_floor = np.empty(new_cap, dtype=np.float64)
        n_dist = np.empty(new_cap, dtype=np.float64)
        n_serial = np.empty(new_cap, dtype=np.int64)
        n_label = np.empty(new_cap, dtype=np.int64)
        n_kind = np.empty(new_cap, dtype=np.int64)
        n_wlabel = np.empty(new_cap, dtype=np.int64)
        n_index = np.empty(new_cap, dtype=np.int64)
        n_floor[:self.entry_count] = self.e_floor[:self.entry_count]
        n_dist[:self.entry_count] = self.e_dist[:self.entry_count]
        n_serial[:self.entry_count] = self.e_serial[:self.entry_count]
        n_label[:self.entry_count] = self.e_label[:self.entry_count]
        n_kind[:self.entry_count] = self.e_kind[:self.entry_count]
        n_wlabel[:self.entry_count] = self.e_wlabel[:self.entry_count]
        n_index[:self.entry_count] = self.e_index[:self.entry_count]
        self.e_floor = memoryview(n_floor)
        self.e_dist = memoryview(n_dist)
        self.e_serial = memoryview(n_serial)
        self.e_label = memoryview(n_label)
        self.e_kind = memoryview(n_kind)
        self.e_wlabel = memoryview(n_wlabel)
        self.e_index = memoryview(n_index)

    def _grow_heap(self, which: cython.int) -> None:
        """Double capacity of one heap buffer (0=raw, 1=outside, 2=eligible)."""
        if which == 0:
            grown = np.empty(self.raw_heap.shape[0] * 2, dtype=np.int64)
            grown[:self.raw_size] = self.raw_heap[:self.raw_size]
            self.raw_heap = memoryview(grown)
        elif which == 1:
            grown = np.empty(self.out_heap.shape[0] * 2, dtype=np.int64)
            grown[:self.out_size] = self.out_heap[:self.out_size]
            self.out_heap = memoryview(grown)
        else:
            grown = np.empty(self.elig_heap.shape[0] * 2, dtype=np.int64)
            grown[:self.elig_size] = self.elig_heap[:self.elig_size]
            self.elig_heap = memoryview(grown)

    def _less(self, a: cython.longlong, b: cython.longlong, by_dist: cython.bint) -> cython.bint:
        """Compare two entry IDs by distance or floor, breaking ties by FIFO serial."""
        if by_dist:
            da: cython.double = self.e_dist[a]
            db: cython.double = self.e_dist[b]
            if da != db:
                return da < db
        else:
            fa: cython.double = self.e_floor[a]
            fb: cython.double = self.e_floor[b]
            if fa != fb:
                return fa < fb
        return self.e_serial[a] < self.e_serial[b]

    def _sift_up(self, heap, pos: cython.Py_ssize_t, by_dist: cython.bint) -> None:
        """Restore min-heap order upward from pos."""
        item: cython.longlong = heap[pos]
        parentpos: cython.Py_ssize_t
        parent: cython.longlong
        while pos > 0:
            parentpos = (pos - 1) >> 1
            parent = heap[parentpos]
            if self._less(item, parent, by_dist):
                heap[pos] = parent
                pos = parentpos
            else:
                break
        heap[pos] = item

    def _sift_down(
        self, heap, size: cython.Py_ssize_t, pos: cython.Py_ssize_t, by_dist: cython.bint,
    ) -> None:
        """Restore min-heap order downward from pos."""
        item: cython.longlong = heap[pos]
        childpos: cython.Py_ssize_t = 2 * pos + 1
        rightpos: cython.Py_ssize_t
        child: cython.longlong
        while childpos < size:
            rightpos = childpos + 1
            if rightpos < size and self._less(heap[rightpos], heap[childpos], by_dist):
                childpos = rightpos
            child = heap[childpos]
            if self._less(child, item, by_dist):
                heap[pos] = child
                pos = childpos
                childpos = 2 * pos + 1
            else:
                break
        heap[pos] = item

    def _push_heap(self, which: cython.int, eid: cython.longlong) -> None:
        """Insert eid into the selected min-heap."""
        pos: cython.Py_ssize_t
        if which == 0:
            pos = self.raw_size
            if pos == self.raw_heap.shape[0]:
                self._grow_heap(0)
            self.raw_heap[pos] = eid
            self.raw_size = pos + 1
            self._sift_up(self.raw_heap, pos, False)
        elif which == 1:
            pos = self.out_size
            if pos == self.out_heap.shape[0]:
                self._grow_heap(1)
            self.out_heap[pos] = eid
            self.out_size = pos + 1
            self._sift_up(self.out_heap, pos, False)
        else:
            pos = self.elig_size
            if pos == self.elig_heap.shape[0]:
                self._grow_heap(2)
            self.elig_heap[pos] = eid
            self.elig_size = pos + 1
            self._sift_up(self.elig_heap, pos, True)

    def _pop_heap(self, which: cython.int) -> cython.longlong:
        """Remove and return the minimum entry ID from the selected heap."""
        top: cython.longlong
        n: cython.Py_ssize_t
        if which == 0:
            top = self.raw_heap[0]
            n = self.raw_size - 1
            self.raw_size = n
            if n > 0:
                self.raw_heap[0] = self.raw_heap[n]
                self._sift_down(self.raw_heap, n, 0, False)
            return top
        elif which == 1:
            top = self.out_heap[0]
            n = self.out_size - 1
            self.out_size = n
            if n > 0:
                self.out_heap[0] = self.out_heap[n]
                self._sift_down(self.out_heap, n, 0, False)
            return top
        else:
            top = self.elig_heap[0]
            n = self.elig_size - 1
            self.elig_size = n
            if n > 0:
                self.elig_heap[0] = self.elig_heap[n]
                self._sift_down(self.elig_heap, n, 0, True)
            return top

    def _compact_one_heap(
        self, heap, size: cython.Py_ssize_t, remap, by_dist: cython.bint,
    ) -> cython.Py_ssize_t:
        """Filter obsolete entries via remap and re-heapify in linear time."""
        write: cython.Py_ssize_t = 0
        k: cython.Py_ssize_t
        mapped: cython.longlong
        for k in range(size):
            mapped = remap[heap[k]]
            if mapped >= 0:
                heap[write] = mapped
                write += 1
        pos: cython.Py_ssize_t
        for pos in range(write // 2 - 1, -1, -1):
            self._sift_down(heap, write, pos, by_dist)
        return write

    def _compact(self) -> None:
        """Reclaim consumed or discarded entry slots and re-heapify live heaps."""
        if self.entry_count == 0:
            self.raw_size = 0
            self.out_size = 0
            self.elig_size = 0
            return
        remap_arr = np.full(self.entry_count, -1, dtype=np.int64)
        remap: cython.longlong[::1] = memoryview(remap_arr)
        new_count: cython.Py_ssize_t = 0
        old: cython.Py_ssize_t
        lbl: cython.longlong
        for old in range(self.entry_count):
            lbl = self.e_label[old]
            if self.live_serial[lbl] == self.e_serial[old]:
                if old != new_count:
                    self.e_floor[new_count] = self.e_floor[old]
                    self.e_dist[new_count] = self.e_dist[old]
                    self.e_serial[new_count] = self.e_serial[old]
                    self.e_label[new_count] = lbl
                    self.e_kind[new_count] = self.e_kind[old]
                    self.e_wlabel[new_count] = self.e_wlabel[old]
                    self.e_index[new_count] = self.e_index[old]
                remap[old] = new_count
                new_count += 1
        self.entry_count = new_count
        self.raw_size = self._compact_one_heap(self.raw_heap, self.raw_size, remap, False)
        self.out_size = self._compact_one_heap(self.out_heap, self.out_size, remap, False)
        self.elig_size = self._compact_one_heap(self.elig_heap, self.elig_size, remap, True)

    def discard(self, label: cython.Py_ssize_t) -> None:
        """Remove any pending work for a dominated label."""
        if 0 <= label < self.live_serial.shape[0] and self.live_serial[label] >= 0:
            self.live_serial[label] = -1
            self.live_count -= 1

    def push_work(
        self, floor: cython.double, distance: cython.double, label: cython.Py_ssize_t,
        kind: cython.longlong, wlabel: cython.longlong, index: cython.longlong,
    ) -> None:
        """Queue unpacked label/scan work without allocating a Python work tuple."""
        if label < 0:
            raise ValueError("native queue label must be nonnegative")
        if label >= self.live_serial.shape[0]:
            self._grow_live(label)
        if self.entry_count == self.e_floor.shape[0]:
            if self.live_count * 2 < self.entry_count:
                self._compact()
            if self.entry_count == self.e_floor.shape[0]:
                self._grow_entries()
        eid: cython.longlong = self.entry_count
        self.entry_count = eid + 1
        serial: cython.longlong = self.next_serial
        self.next_serial = serial + 1
        if self.live_serial[label] < 0:
            self.live_count += 1
        self.live_serial[label] = serial
        self.e_floor[eid] = floor
        self.e_dist[eid] = distance
        self.e_serial[eid] = serial
        self.e_label[eid] = label
        self.e_kind[eid] = kind
        self.e_wlabel[eid] = wlabel
        self.e_index[eid] = index
        self._push_heap(0, eid)
        if floor <= self.cutoff:
            self._push_heap(2, eid)
        else:
            self._push_heap(1, eid)

    def push(self, floor: cython.double, distance: cython.double, label: cython.Py_ssize_t, work: object) -> None:
        """Queue a label or deferred scan entry compatible with ClosestFirstQueue."""
        self.push_work(floor, distance, label, work[0], work[1], work[2])

    def floor(self) -> cython.double:
        """Return the smallest live bound independently of distance ordering."""
        if self.raw_size + self.out_size + self.elig_size > 5 * self.live_count + 512:
            self._compact()
        eid: cython.longlong
        while self.raw_size > 0:
            eid = self.raw_heap[0]
            if self.live_serial[self.e_label[eid]] == self.e_serial[eid]:
                return self.e_floor[eid]
            self._pop_heap(0)
        return math.inf

    def pop_step(self, floor: cython.double, limit: cython.double) -> None:
        """Select the closest eligible entry and store its unpacked work fields on self."""
        lim_down: cython.double = _zeta_nextafter_down(limit)
        band: cython.double = floor + self.tie_band
        self.cutoff = band if band < lim_down else lim_down
        eid: cython.longlong
        lbl: cython.longlong
        while self.out_size > 0 and self.e_floor[self.out_heap[0]] <= self.cutoff:
            eid = self._pop_heap(1)
            if self.live_serial[self.e_label[eid]] == self.e_serial[eid]:
                self._push_heap(2, eid)
        while True:
            if self.elig_size == 0:
                raise IndexError("pop from empty queue")
            eid = self._pop_heap(2)
            lbl = self.e_label[eid]
            if self.live_serial[lbl] != self.e_serial[eid]:
                continue
            if self.e_floor[eid] <= self.cutoff:
                self.live_serial[lbl] = -1
                self.live_count -= 1
                self.last_kind = self.e_kind[eid]
                self.last_wlabel = self.e_wlabel[eid]
                self.last_index = self.e_index[eid]
                return
            self._push_heap(1, eid)

    def pop(self, floor: cython.double, limit: cython.double) -> tuple:
        """Select the closest eligible work tuple, matching ClosestFirstQueue.pop."""
        self.pop_step(floor, limit)
        return (int(self.last_kind), int(self.last_wlabel), int(self.last_index))

    def live_entries(self) -> list:
        """Return active (floor, label, work) entries ordered by insertion serial."""
        items = []
        i: cython.Py_ssize_t
        lbl: cython.longlong
        for i in range(self.entry_count):
            lbl = self.e_label[i]
            if self.live_serial[lbl] == self.e_serial[i]:
                items.append((
                    int(self.e_serial[i]),
                    float(self.e_floor[i]),
                    int(lbl),
                    (int(self.e_kind[i]), int(self.e_wlabel[i]), int(self.e_index[i])),
                ))
        items.sort()
        return [(fl, lbl, wrk) for _ser, fl, lbl, wrk in items]

    def _export_state(self) -> tuple:
        """Export exact queue state for PruningQueue.from_pending migration."""
        items = []
        i: cython.Py_ssize_t
        lbl: cython.longlong
        for i in range(self.entry_count):
            lbl = self.e_label[i]
            if self.live_serial[lbl] == self.e_serial[i]:
                items.append((
                    int(self.e_serial[i]),
                    float(self.e_floor[i]),
                    int(lbl),
                    (int(self.e_kind[i]), int(self.e_wlabel[i]), int(self.e_index[i])),
                    float(self.e_dist[i]),
                ))
        items.sort()
        return (int(self.next_serial), float(self.cutoff), items)


class _NativeSuffixBound:
    """Typed-memoryview evaluator matching SuffixTableBound.floor_ids bit-for-bit.

    Attributes
    ------------
    - base_tick, ticks, n_headings, inf_units (int): unpacked DP clock and table bounds.
    - withheld_suffix, withheld_sink (int): price_snap withheld penalty units.
    - reference, coeff_pos, coeff_neg, quantum, max_length, negative, combined_guard (float):
      shared SuffixTableBound cost-conversion constants.
    - unconstrained_turns (bool): True when ``graph.turns is None`` and ``heading == 0`` maps to slot 0.
    """

    def __init__(self, bound: object, contexts: list, cells: tuple) -> None:
        """Pack SuffixTableBound lookup tables and search contexts into contiguous typed buffers."""
        if not bound._bound_ready:
            raise RuntimeError("SuffixTableBound.bind() must be called before floor_ids()")
        if bound._suffix_row_prices is None or bound._sink_row_prices is None:
            raise RuntimeError("SuffixTableBound row price arrays are not bound")
        self.unconstrained_turns = bool(bound.unconstrained_turns)
        self.base_tick = int(bound.base_tick)
        self.ticks = int(bound.ticks)
        self.n_headings = int(bound.n_headings)
        self.inf_units = 1 << 60
        self.withheld_suffix = int(bound._withheld_suffix_units)
        self.withheld_sink = int(bound._withheld_sink_units)
        self.reference = float(bound.reference)
        self.coeff_pos = float(bound.coeff_pos)
        self.coeff_neg = float(bound.coeff_neg)
        self.quantum = float(bound.quantum)
        self.max_length = float(bound.max_length)
        self.negative = float(bound._negative)
        self.combined_guard = float(bound._combined_guard)

        cell_to_node = {cell: idx for idx, cell in enumerate(cells)}
        n_nodes = len(cells)
        self.n_nodes = n_nodes
        node_to_dp = np.full(max(1, n_nodes), -1, dtype=np.int64)
        for cell, idx in cell_to_node.items():
            dp_idx = bound.cell_ids.get(cell)
            if dp_idx is not None:
                node_to_dp[idx] = int(dp_idx)
        self.node_to_dp = memoryview(node_to_dp)

        n_ctx = len(contexts)
        self.n_ctx = n_ctx
        cap_ctx = max(1, n_ctx)
        has_nonterm = np.zeros(cap_ctx, dtype=np.int64)
        has_term = np.zeros(cap_ctx, dtype=np.int64)
        goal_node = np.full(cap_ctx, -1, dtype=np.int64)
        c_ground = np.zeros(cap_ctx, dtype=np.float64)
        c_fold_nonterm = np.zeros(cap_ctx, dtype=np.float64)
        c_fold_term = np.zeros(cap_ctx, dtype=np.float64)
        last_dep = int(bound.last_departure)
        lane_fold = bound.lane_fold_m
        pair_fold = bound.pair_fold_m
        for c_idx, ctx in enumerate(contexts):
            dep, oi, di, goal, ground, fold_m = ctx
            goal_node[c_idx] = cell_to_node.get(goal, -2)
            c_ground[c_idx] = float(ground)
            fn = lane_fold.get(oi)
            ft = pair_fold.get((oi, di, goal))
            if fn is None or ft is None or fold_m is None or dep > last_dep:
                continue
            has_nonterm[c_idx] = 1
            has_term[c_idx] = 1
            c_fold_nonterm[c_idx] = float(fn)
            c_fold_term[c_idx] = float(ft)
        self.ctx_has_nonterm = memoryview(has_nonterm)
        self.ctx_has_term = memoryview(has_term)
        self.ctx_goal_node = memoryview(goal_node)
        self.ctx_ground = memoryview(c_ground)
        self.ctx_fold_nonterm = memoryview(c_fold_nonterm)
        self.ctx_fold_term = memoryview(c_fold_term)

        table_arr = np.ascontiguousarray(bound.table, dtype=np.int64)
        self.table = memoryview(table_arr)
        n_dp = int(table_arr.shape[1])
        first_arr = np.full((max(1, n_dp), max(1, self.ticks)), self.inf_units, dtype=np.int64)
        if n_dp > 0 and self.ticks > 0:
            if self.n_headings > 0:
                first_arr[:n_dp, :self.ticks] = table_arr.min(axis=2).T
            for dp_node, arr in bound.first_step_table.items():
                first_arr[int(dp_node), :self.ticks] = np.asarray(arr, dtype=np.int64)
        self.first_table = memoryview(first_arr)
        self.sink_units = memoryview(np.ascontiguousarray(bound.sink_units, dtype=np.int64))
        self.suffix_prices = memoryview(np.ascontiguousarray(bound._suffix_row_prices, dtype=np.float64))
        self.sink_prices = memoryview(np.ascontiguousarray(bound._sink_row_prices, dtype=np.float64))

    def floor_at(
        self, node: cython.Py_ssize_t, context: cython.Py_ssize_t, stamp: cython.double,
        length: cython.double, positive_paid: cython.double, paid: object,
        terminal: cython.bint, first: cython.bint, heading: cython.longlong,
    ) -> cython.double:
        """
        Evaluate a conservative completion-cost lower bound using integer waypoint/context indices.

        Parameters
        ------------
        - node (Py_ssize_t): compact waypoint index.
        - context (Py_ssize_t): search context index.
        - stamp (double): exact arrival timestamp in seconds.
        - length (double): sequentially accumulated prefix length in metres.
        - positive_paid (double): accumulated positive search-price subtotal.
        - paid (np.ndarray): sorted unique integer row IDs currently unexpired.
        - terminal (bool): True when the final link to goal has been traversed.
        - first (bool): True at an unexpanded root before the first cruise link.
        - heading (int): incoming TurnClasses heading index.

        Return
        --------
        - output (double): conservative completion floor or -inf if outside table scope.
        """
        if context < 0 or context >= self.n_ctx:
            return -math.inf
        fold_val: cython.double
        if terminal:
            if (node < 0 or node >= self.n_nodes
                    or self.ctx_has_term[context] == 0 or node != self.ctx_goal_node[context]):
                return -math.inf
            fold_val = self.ctx_fold_term[context]
        else:
            if self.ctx_has_nonterm[context] == 0:
                return -math.inf
            fold_val = self.ctx_fold_nonterm[context]
        if not (math.isfinite(stamp) and math.isfinite(length) and math.isfinite(positive_paid)):
            return -math.inf
        if stamp < cython.cast(cython.double, self.base_tick) - 1.0 or stamp > cython.cast(cython.double, self.base_tick + self.ticks) + 1.0:
            return -math.inf
        rounded_stamp: cython.double = _zeta_rint(stamp)
        if abs(stamp - rounded_stamp) > 1e-9:
            return -math.inf
        tick: cython.Py_ssize_t = cython.cast(cython.longlong, rounded_stamp) - self.base_tick
        if tick < 0 or tick >= self.ticks:
            return -math.inf

        raw_units: cython.longlong
        withheld: cython.longlong
        row_prices: cython.double[::1]
        if terminal:
            raw_units = self.sink_units[tick]
            withheld = self.withheld_sink
            row_prices = self.sink_prices
        else:
            if node < 0 or node >= self.n_nodes or self.n_headings <= 0:
                return -math.inf
            dp_node: cython.longlong = self.node_to_dp[node]
            if dp_node < 0:
                return -math.inf
            if first:
                raw_units = self.first_table[dp_node, tick]
            else:
                dp_heading: cython.longlong
                if self.unconstrained_turns:
                    if heading != 0:
                        return -math.inf
                    dp_heading = 0
                else:
                    dp_heading = heading - 1
                    if dp_heading < 0 or dp_heading >= self.n_headings:
                        return -math.inf
                raw_units = self.table[tick, dp_node, dp_heading]
            withheld = self.withheld_suffix
            row_prices = self.suffix_prices

        if raw_units >= self.inf_units:
            return math.inf if length <= self.max_length + 1e-7 else -math.inf

        eff_units: cython.longlong = raw_units - withheld if raw_units > withheld else 0
        n_paid: cython.Py_ssize_t = 0
        ov: cython.double = 0.0
        if positive_paid > 0.0 and row_prices.shape[0] > 0:
            paid_view: cython.longlong[::1] = paid
            n_paid = paid_view.shape[0]
            if n_paid > 0:
                if cython.compiled:
                    ov = _zeta_numpy_exact_indexed_sum(  # noqa: F821
                        cython.address(row_prices[0]),
                        cython.address(paid_view[0]),
                        n_paid,
                    )
                else:
                    ov = float(np.asarray(row_prices)[np.asarray(paid_view)].sum())
        return _zeta_suffix_combine(
            self.ctx_ground[context], length, fold_val, self.reference,
            self.coeff_pos, self.coeff_neg, eff_units, self.quantum,
            positive_paid, ov, n_paid, self.negative, self.combined_guard,
        )


def _native_successor_scan(
    distances, remainings, length: cython.double, positive: cython.double,
    inherited_floor: cython.double, ground: cython.double, fold: cython.double,
    reference: cython.double, air_weight: cython.double, nominal_speed: cython.double,
    negative: cython.double, tolerance: cython.double, max_length: cython.double,
    best: cython.double, price_error: cython.double = 0.0,
) -> tuple:
    """
    Filter and stably order deferred successors inside the compiled search module.

    Parameters
    ------------
    - distances, remainings (double[::1]): edge lengths and goal distances per candidate neighbor.
    - length, positive, inherited_floor, ground, fold, reference, air_weight,
      nominal_speed, negative, tolerance, max_length, best, price_error (float):
      suffix bound parameters matching build_successor_scan.

    Return
    --------
    - output (tuple): surviving neighbor index array and sorted floor array.
    """
    n: cython.Py_ssize_t = distances.shape[0]
    out_idx = np.empty(n, dtype=np.int64)
    out_fl = np.empty(n, dtype=np.float64)
    iv: cython.longlong[::1] = memoryview(out_idx)
    fv: cython.double[::1] = memoryview(out_fl)
    count: cython.Py_ssize_t = 0
    has_fold: cython.bint = (not math.isnan(fold)) and reference > 1e-9
    index: cython.Py_ssize_t
    pos: cython.Py_ssize_t
    lower: cython.double
    remaining: cython.double
    cost: cython.double
    detour: cython.double
    fl: cython.double
    for index in range(n):
        lower = length + distances[index]
        remaining = remainings[index]
        if lower + remaining <= max_length + 1e-7:
            cost = ground
            if has_fold:
                detour = lower + remaining + fold - reference
                if detour > 0.0:
                    cost += air_weight * detour / nominal_speed
            fl = _zeta_price_floor(cost, positive, negative, price_error, tolerance)
            if inherited_floor > fl:
                fl = inherited_floor
            if fl < best:
                pos = count
                while pos > 0 and fl < fv[pos - 1]:
                    fv[pos] = fv[pos - 1]
                    iv[pos] = iv[pos - 1]
                    pos -= 1
                fv[pos] = fl
                iv[pos] = index
                count += 1
    return out_idx[:count], out_fl[:count]
