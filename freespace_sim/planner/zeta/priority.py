"""Best-first pricing order for partial routes and deferred successor scans."""
from __future__ import annotations

import heapq
import itertools
import math
from typing import Generic, TypeVar

Work = TypeVar("Work")
# Objective points. The raw minimum remains the certificate for all pending work.
TIE_BAND = 1e-3


class ClosestFirstQueue(Generic[Work]):
    """
    Prefer the nearest destination within an additive band of the best bound.

    Attributes
    ------------
    - _serial (itertools.count): monotonic counter for deterministic tie-breaking.
    - _live (dict[int, int]): active serial for each pending label or scan ID; obsolete
      entries left by pops or history dominance are discarded from the heaps lazily.
    - _raw (list[tuple[float, int, int, Work]]): entries ordered by unmodified completion
      bound for stopping and certificates.
    - _outside (list[tuple[tuple[float, int, int, Work], float]]): live work above the band.
    - _eligible (list[tuple[float, int, tuple[float, int, int, Work]]]): distance-ordered
      live work inside the current band.
    - _cutoff (float): upper bound of the active closest-first eligibility band.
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

    def live_entries(self) -> list[tuple[float, int, Work]]:
        """Return active (floor, label, work) entries ordered by insertion serial."""
        live = self._live
        return [
            (entry[0], entry[2], entry[3])
            for entry in sorted((e for e in self._raw if live.get(e[2]) == e[1]), key=lambda e: e[1])
        ]

    def pop(self, floor: float, limit: float) -> Work:
        """
        Select the closest eligible item, breaking distance ties by insertion order.

        Parameters
        ------------
        - floor (float): current minimum live raw bound (`floor < limit`).
        - limit (float): strict upper bound on admissible completion costs.

        Return
        --------
        - work (Work): closest live entry within the eligibility band.
        """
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


class PruningQueue(ClosestFirstQueue[Work]):
    """
    Order work by distance and certify the same entries with arrival floors.

    Attributes
    ------------
    - _label_bounds (list[float]): certified floor for each label and its continuations.
    - _proof (list[tuple[float, int, int]]): certified floor, insertion serial and label
      for pending entries.
    """

    def __init__(self, label_bounds: list[float]) -> None:
        """Track certified floors alongside the distance-ordered work."""
        super().__init__()
        self._label_bounds = label_bounds
        self._proof: list[tuple[float, int, int]] = []

    @classmethod
    def from_pending(
        cls, pending: ClosestFirstQueue[Work], label_bounds: list[float],
    ) -> PruningQueue[Work]:
        """Adopt all pending work when the arrival proof becomes available.

        Parameters
        ------------
        - pending (ClosestFirstQueue): current distance order including deferred scans.
        - label_bounds (list[float]): strongest inherited floor for each surviving prefix.

        Return
        --------
        - queue (PruningQueue): same live entries and insertion order with a proof heap.
        """
        queue = cls(label_bounds)
        if hasattr(pending, "_export_state"):
            next_serial, cutoff, items = pending._export_state()  # type: ignore[attr-defined]
            queue._serial = itertools.count(next_serial)
            queue._cutoff = cutoff
            for serial, floor, label, work, dist in items:
                entry = floor, serial, label, work
                queue._live[label] = serial
                queue._raw.append(entry)
                if floor <= cutoff:
                    queue._eligible.append((dist, serial, entry))
                else:
                    queue._outside.append((entry, dist))
                queue._proof.append((max(floor, label_bounds[label]), serial, label))
            heapq.heapify(queue._raw)
            heapq.heapify(queue._eligible)
            heapq.heapify(queue._outside)
            heapq.heapify(queue._proof)
            return queue
        queue._serial, queue._live = pending._serial, pending._live
        queue._raw, queue._outside, queue._eligible = pending._raw, pending._outside, pending._eligible
        queue._cutoff = pending._cutoff
        queue._proof = [
            (max(floor, label_bounds[label]), serial, label)
            for floor, serial, label, _ in queue._raw if queue._live.get(label) == serial
        ]
        heapq.heapify(queue._proof)
        return queue

    def push(self, floor: float, distance: float, label: int, work: Work) -> None:
        """Use the parent's arrival floor for every remaining leg of a deferred scan."""
        super().push(floor, distance, label, work)
        proof = max(floor, self._label_bounds[label])
        heapq.heappush(self._proof, (proof, self._live[label], label))

    def floor(self) -> float:
        """Bound every live item, ignoring obsolete entries after replacement or dominance."""
        if len(self._proof) > 2 * len(self._live) + 512:
            self._proof = [e for e in self._proof if self._live.get(e[2]) == e[1]]
            heapq.heapify(self._proof)
        while self._proof and self._live.get(self._proof[0][2]) != self._proof[0][1]:
            heapq.heappop(self._proof)
        return self._proof[0][0] if self._proof else math.inf

    def pop(self, floor: float, limit: float) -> Work:
        """Apply the usual closest-first band to the unmodified distance ordering."""
        return super().pop(super().floor(), limit)
