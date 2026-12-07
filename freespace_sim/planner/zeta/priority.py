"""Best-first pricing order for partial routes and deferred successor scans."""
from __future__ import annotations

import heapq
import itertools
import math
from typing import Generic, TypeVar

Work = TypeVar("Work")
# Objective points. The raw minimum remains the certificate for all pending work.
TIE_BAND = 0.00032


class ClosestFirstQueue(Generic[Work]):
    """Prefer the nearest destination within an additive band of the best bound.

    Attributes
    ------------
    - _raw: entries ordered by unmodified completion bound for stopping and certificates.
    - _outside, _eligible: the same live work partitioned by the current band.
    - _live: serial of the pending label or scan for each label ID. Entries left
      behind by a pop or by history dominance are discarded from the heaps lazily.
    """

    def __init__(self) -> None:
        """Allocate empty indexes for one flight's search."""
        self._serial = itertools.count()
        self._live: dict[int, int] = {}
        self._raw: list[tuple[float, int, int, Work]] = []
        self._outside: list[tuple[tuple[float, int, int, Work], float]] = []
        self._eligible: list[tuple[float, int, tuple[float, int, int, Work]]] = []
        self._cutoff = -math.inf

    def __bool__(self) -> bool:
        """Return whether any pending work is live."""
        return bool(self._live)

    def discard(self, label: int) -> None:
        """Remove any pending work for a dominated history."""
        self._live.pop(label, None)

    def push(self, floor: float, distance: float, label: int, work: Work) -> None:
        """Queue a label or its next deferred leg with a stable insertion order."""
        serial = next(self._serial)
        entry = floor, serial, label, work
        self._live[label] = serial
        heapq.heappush(self._raw, entry)
        if floor <= self._cutoff:
            heapq.heappush(self._eligible, (distance, serial, entry))
        else:
            heapq.heappush(self._outside, (entry, distance))

    def floor(self) -> float:
        """Return the smallest live bound independently of the distance ordering."""
        live = self._live
        if len(self._raw) + len(self._outside) + len(self._eligible) > 5 * len(live) + 512:
            self._raw = [e for e in self._raw if live.get(e[2]) == e[1]]
            self._outside = [(e, d) for e, d in self._outside if live.get(e[2]) == e[1]]
            self._eligible = [(d, s, e) for d, s, e in self._eligible if live.get(e[2]) == s]
            for heap in (self._raw, self._outside, self._eligible):
                heapq.heapify(heap)
        while self._raw and live.get(self._raw[0][2]) != self._raw[0][1]:
            heapq.heappop(self._raw)
        return self._raw[0][0] if self._raw else math.inf

    def pop(self, floor: float, limit: float) -> Work:
        """Select the closest eligible item, breaking distance ties by insertion order."""
        self._cutoff = min(floor + TIE_BAND, math.nextafter(limit, -math.inf))
        while self._outside and self._outside[0][0][0] <= self._cutoff:
            entry, distance = heapq.heappop(self._outside)
            if self._live.get(entry[2]) == entry[1]:
                heapq.heappush(self._eligible, (distance, entry[1], entry))
        while True:
            distance, serial, entry = heapq.heappop(self._eligible)
            if self._live.get(entry[2]) != serial:
                continue
            if entry[0] <= self._cutoff:
                del self._live[entry[2]]
                return entry[3]
            # A newly inserted lower bound or tighter incumbent can shrink the band.
            heapq.heappush(self._outside, (entry, distance))
