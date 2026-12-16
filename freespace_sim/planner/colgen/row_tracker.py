"""Fast flight-indexed RowKey reservation tracker for multi-round obstacle replanning."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from itertools import combinations
import operator

from ..route_domain import RowIndex, RowKey
from .translate import Column

_EMPTY_CLAIMS: frozenset[RowKey] = frozenset()


class FlightRowTracker:
    """Lightweight flight-indexed RowKey capacity and conflict tracker without Shapely geometry.

    Attributes
    ------------
    - row_index (RowIndex): capacity authority for cell and terminal rows.
    - fixed_loads (dict[RowKey, int]): positive static fixed occupancy counts outside replanning.
    """

    def __init__(
        self,
        row_index: RowIndex,
        *,
        fixed_loads: Mapping[RowKey, int] | None = None,
    ) -> None:
        """Initialize an empty reservation tracker seeded only with optional fixed row loads.

        Parameters
        ------------
        - row_index (RowIndex): authority providing cell (1) and registered terminal capacities.
        - fixed_loads (Mapping[RowKey, int] | None): optional non-negative fixed row occupancies.

        Return
        --------
        - output (None): initializes per-flight and reverse row-to-flight indices.
        """
        self.row_index = row_index
        self._term_caps = (
            row_index._terminal_capacities
            if (type(row_index) is RowIndex and "cap" not in row_index.__dict__)
            else None
        )
        normalized_fixed: dict[RowKey, int] = {}
        self._flight_column: dict[int, Column] = {}
        self._flight_claims: dict[int, frozenset[RowKey]] = {}
        self._row_flights: dict[RowKey, set[int]] = {}
        self._row_load: dict[RowKey, int] = {}
        self._row_cap: dict[RowKey, int] = {}
        self._saturated_rows: set[RowKey] = set()
        self._overloaded_rows: set[RowKey] = set()

        for raw_row, raw_load in (fixed_loads or {}).items():
            row = raw_row if type(raw_row) is RowKey else RowKey(raw_row)
            load = operator.index(raw_load)
            if load < 0:
                raise ValueError(f"fixed load for row {row!r} must be non-negative, got {load}")
            if load == 0:
                continue
            cap = self._cap_of(row)
            normalized_fixed[row] = load
            self._row_load[row] = load
            if load >= cap:
                self._saturated_rows.add(row)
            if load > cap:
                self._overloaded_rows.add(row)
        self.fixed_loads: dict[RowKey, int] = normalized_fixed

    def _cap_of(self, row: RowKey) -> int:
        """Look up and cache a row's integer capacity from ``row_index``."""
        cached = self._row_cap.get(row)
        if cached is not None:
            return cached
        term_caps = self._term_caps
        if term_caps is not None and type(row) is RowKey:
            kind = row[0]
            if kind == "cell":
                cap = 1
                self._row_cap[row] = cap
                return cap
            if kind == "term":
                tcap = term_caps.get(row[1])
                if tcap is not None:
                    self._row_cap[row] = tcap
                    return tcap
        cap = self.row_index.cap(row)
        self._row_cap[row] = cap
        return cap

    def __len__(self) -> int:
        """Return the number of currently tracked flights."""
        return len(self._flight_column)

    def __contains__(self, flight_id: object) -> bool:
        """Return True iff ``flight_id`` currently holds a tracked column."""
        return flight_id in self._flight_column

    def row_load(self, row: RowKey) -> int:
        """Return total active occupancy (fixed plus claiming flights) on ``row``."""
        return self._row_load.get(row, 0)

    def _release_rows(self, fid: int, rows: Iterable[RowKey]) -> None:
        """Decrement occupancy and remove ``fid`` from ``rows`` in O(|rows|) time."""
        row_flights = self._row_flights
        row_load = self._row_load
        row_cap = self._row_cap
        saturated = self._saturated_rows
        overloaded = self._overloaded_rows
        fixed = self.fixed_loads

        for row in rows:
            holders = row_flights[row]
            holders.remove(fid)
            if not holders:
                del row_flights[row]
            new_load = row_load[row] - 1
            if new_load == 0:
                del row_load[row]
                if row not in fixed:
                    del row_cap[row]
                saturated.discard(row)
                overloaded.discard(row)
            else:
                row_load[row] = new_load
                cap = row_cap[row]
                if new_load < cap:
                    saturated.discard(row)
                if new_load <= cap:
                    overloaded.discard(row)

    def set_flight(self, flight_id: int, column: Column) -> None:
        """Insert or replace ``flight_id``'s active column in O(|claims|) time.

        Parameters
        ------------
        - flight_id (int): flight identifier whose route claims are set or updated.
        - column (Column): canonical route whose ``flight_id`` matches ``flight_id``.

        Return
        --------
        - output (None): updates per-flight claims, reverse row indices, and conflict sets.
        """
        fid = operator.index(flight_id)
        if column.flight_id != fid:
            raise ValueError(f"flight_id {fid} does not match column.flight_id {column.flight_id}")
        new_claims = column.claims
        old_claims = self._flight_claims.get(fid)
        if old_claims is None:
            added = new_claims
            removed = _EMPTY_CLAIMS
        elif old_claims == new_claims:
            self._flight_column[fid] = column
            return
        else:
            removed = old_claims - new_claims
            added = new_claims - old_claims

        # Resolve capacities for newly touched rows before mutating tracker state.
        for row in added:
            if row not in self._row_cap:
                self._cap_of(row)

        if removed:
            self._release_rows(fid, removed)

        row_flights = self._row_flights
        row_load = self._row_load
        row_cap = self._row_cap
        saturated = self._saturated_rows
        overloaded = self._overloaded_rows

        for row in added:
            holders = row_flights.get(row)
            if holders is None:
                row_flights[row] = {fid}
            else:
                holders.add(fid)
            new_load = row_load.get(row, 0) + 1
            row_load[row] = new_load
            cap = row_cap[row]
            if new_load >= cap:
                saturated.add(row)
            if new_load > cap:
                overloaded.add(row)

        self._flight_column[fid] = column
        self._flight_claims[fid] = new_claims

    def remove_flight(self, flight_id: int) -> Column | None:
        """Remove ``flight_id`` and its claims in O(|claims|) time, returning its prior column.

        Parameters
        ------------
        - flight_id (int): flight identifier to remove if present.

        Return
        --------
        - output (Column | None): previously stored column, or ``None`` if absent.
        """
        fid = operator.index(flight_id)
        previous = self._flight_column.pop(fid, None)
        if previous is None:
            return None
        old_claims = self._flight_claims.pop(fid)
        self._release_rows(fid, old_claims)
        return previous

    def can_accept(self, column: Column, *, ignore_flight: int | None = None) -> bool:
        """Return True iff adding ``column`` violates no row capacity (optionally ignoring one flight).

        Parameters
        ------------
        - column (Column): candidate trajectory column to test against current row loads.
        - ignore_flight (int | None): optional flight whose existing claims are excluded first.

        Return
        --------
        - output (bool): True if every row claimed by ``column`` stays within capacity.
        """
        ignored_claims = (
            self._flight_claims.get(operator.index(ignore_flight), _EMPTY_CLAIMS)
            if ignore_flight is not None
            else _EMPTY_CLAIMS
        )
        row_load = self._row_load
        for row in column.claims:
            load = row_load.get(row, 0) - (1 if row in ignored_claims else 0)
            if load + 1 > self._cap_of(row):
                return False
        return True

    def saturated_rows(self) -> frozenset[RowKey]:
        """Return all rows currently at or above capacity."""
        return frozenset(self._saturated_rows)

    def overloaded_rows(self) -> frozenset[RowKey]:
        """Return all rows currently strictly exceeding capacity."""
        return frozenset(self._overloaded_rows)

    def exempt_rows_for(self, flight_id: int) -> frozenset[RowKey]:
        """Return saturated rows that cease to be saturated if ``flight_id`` is removed.

        Parameters
        ------------
        - flight_id (int): flight identifier being replanned against all other committed routes.

        Return
        --------
        - output (frozenset[RowKey]): exact subset of ``saturated_rows()`` to subtract for ``flight_id``.
        """
        claims = self._flight_claims.get(operator.index(flight_id))
        if not claims:
            return _EMPTY_CLAIMS
        row_load = self._row_load
        row_cap = self._row_cap
        return frozenset(row for row in claims if row_load[row] == row_cap[row])

    def forbidden_rows_excluding(self, flight_id: int) -> frozenset[RowKey]:
        """Return saturated obstacle rows excluding ``flight_id``'s own active contribution."""
        exempt = self.exempt_rows_for(flight_id)
        return (
            frozenset(self._saturated_rows)
            if not exempt
            else frozenset(self._saturated_rows - exempt)
        )

    def conflicted_flights(self) -> frozenset[int]:
        """Return all flight IDs participating in at least one overloaded capacity row."""
        if not self._overloaded_rows:
            return frozenset()
        out: set[int] = set()
        row_flights = self._row_flights
        for row in self._overloaded_rows:
            holders = row_flights.get(row)
            if holders:
                out.update(holders)
        return frozenset(out)

    def flight_conflict_counts(self) -> dict[int, int]:
        """Map each conflicted flight ID to its count of overloaded capacity rows."""
        if not self._overloaded_rows:
            return {}
        counts: Counter[int] = Counter()
        row_flights = self._row_flights
        for row in self._overloaded_rows:
            holders = row_flights.get(row)
            if holders:
                for fid in holders:
                    counts[fid] += 1
        return dict(counts)

    def conflict_pairs(self) -> dict[tuple[int, int], int]:
        """Map ``(min_fid, max_fid)`` flight pairs to their count of shared overloaded rows."""
        if not self._overloaded_rows:
            return {}
        pairs: Counter[tuple[int, int]] = Counter()
        row_flights = self._row_flights
        for row in self._overloaded_rows:
            holders = row_flights.get(row)
            if holders and len(holders) >= 2:
                for a, b in combinations(sorted(holders), 2):
                    pairs[(a, b)] += 1
        return dict(pairs)

    def columns(self) -> dict[int, Column]:
        """Return a shallow copy of the tracked ``flight_id -> Column`` mapping."""
        return dict(self._flight_column)
