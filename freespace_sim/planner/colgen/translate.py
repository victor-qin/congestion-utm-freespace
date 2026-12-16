"""Column-generation route type and adapters to shared simulator geometry."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from ...config import SimConfig
from ...types import (
    DenialReason,
    FlightRequest,
    OperationalIntent,
    Terminal,
    Vec,
    as_terminal,
)
from ...volumes import Volume4D, ground_dwell_reservation
from ..route_geometry import (
    _index_field as _index_field,
    _selected_lane as _selected_lane,
    _retime_lattice_reservation as _retime_lattice_reservation,
    lattice_centerline as lattice_centerline,
    route_to_corners,
    route_to_intent,
)

if TYPE_CHECKING:
    from .network import RowKey

Cell = tuple[int, int]


@dataclass(frozen=True)
class Column:
    """One timed route offered to the restricted master problem.

    ``departure_step`` is the takeoff step, before the quantised climb and optional terminal-lane
    traverse. ``cell_path`` begins at the origin lane/customer cell and ends at the destination
    lane/customer cell. For a round trip, ``return_*`` carries the customer -> hub leg after the
    customer pad dwell. Claims are populated only by ``network.column_claims``, the single owner
    of capacity-row membership.

    Attributes
    ------------
    - flight_id (int): request identifier.
    - departure_step (int): outbound takeoff clock step.
    - level (int): cruise flight-level index.
    - origin_lane_idx (int | None): outbound origin terminal lane index, or ``None``.
    - dest_lane_idx (int | None): outbound destination terminal lane index, or ``None``.
    - cell_path (tuple[Cell, ...]): outbound lateral cell sequence.
    - delay_s (float): total itinerary delay in the planner's delay unit.
    - claims (frozenset[RowKey]): master capacity rows claimed by this column.
    - return_departure_step (int | None): return-leg takeoff step, or ``None`` for one-way.
    - return_origin_lane_idx (int | None): return-leg origin terminal lane index, or ``None``.
    - return_dest_lane_idx (int | None): return-leg destination terminal lane index, or ``None``.
    - return_cell_path (tuple[Cell, ...]): return-leg lateral cell sequence, or ``()`` for one-way.
    """

    flight_id: int
    departure_step: int
    level: int
    origin_lane_idx: int | None
    dest_lane_idx: int | None
    cell_path: tuple[Cell, ...]
    delay_s: float
    claims: frozenset[RowKey] = field(default_factory=frozenset)
    return_departure_step: int | None = None
    return_origin_lane_idx: int | None = None
    return_dest_lane_idx: int | None = None
    return_cell_path: tuple[Cell, ...] = ()

    @property
    def is_round_trip(self) -> bool:
        """Whether this column carries both an outbound leg and a return leg."""
        return self.return_departure_step is not None

    def __post_init__(self) -> None:
        """Coerce every field to its canonical immutable form, raising on bad input.

        Pricing reconstructs paths as lists; freezing the cells to a tuple and the claims to a
        frozenset makes a column a safe dict key and stops a claim coefficient from carrying a
        duplicate.

        Parameters
        ------------
        - none: reads and rewrites the frozen dataclass fields in place.

        Return
        --------
        - output (None): rewrites fields via ``object.__setattr__``; raises ``TypeError`` on a
          non-integer field or cell, ``ValueError`` on a path shorter than two cells or mismatched
          return fields.
        """
        object.__setattr__(self, "flight_id", _index_field(self.flight_id, "flight_id"))
        object.__setattr__(
            self,
            "departure_step",
            _index_field(self.departure_step, "departure_step"),
        )
        object.__setattr__(self, "level", _index_field(self.level, "level"))
        if self.origin_lane_idx is not None:
            object.__setattr__(
                self,
                "origin_lane_idx",
                _index_field(self.origin_lane_idx, "origin_lane_idx"),
            )
        if self.dest_lane_idx is not None:
            object.__setattr__(
                self,
                "dest_lane_idx",
                _index_field(self.dest_lane_idx, "dest_lane_idx"),
            )
        try:
            path = tuple(
                (_index_field(q, "cell q coordinate"), _index_field(r, "cell r coordinate"))
                for q, r in self.cell_path
            )
        except (TypeError, ValueError) as exc:
            raise TypeError("column cells must be integer (q, r) pairs") from exc
        object.__setattr__(self, "cell_path", path)
        object.__setattr__(self, "claims", frozenset(self.claims))
        if len(self.cell_path) < 2:
            raise ValueError("a column path must contain at least two cells")

        if self.return_departure_step is None:
            if (
                self.return_origin_lane_idx is not None
                or self.return_dest_lane_idx is not None
                or self.return_cell_path
            ):
                raise ValueError(
                    "one-way column cannot set return lane indices or return_cell_path "
                    "without return_departure_step"
                )
            object.__setattr__(self, "return_cell_path", ())
            return

        object.__setattr__(
            self,
            "return_departure_step",
            _index_field(self.return_departure_step, "return_departure_step"),
        )
        if self.return_origin_lane_idx is not None:
            object.__setattr__(
                self,
                "return_origin_lane_idx",
                _index_field(self.return_origin_lane_idx, "return_origin_lane_idx"),
            )
        if self.return_dest_lane_idx is not None:
            object.__setattr__(
                self,
                "return_dest_lane_idx",
                _index_field(self.return_dest_lane_idx, "return_dest_lane_idx"),
            )
        try:
            ret_path = tuple(
                (_index_field(q, "return cell q coordinate"), _index_field(r, "return cell r coordinate"))
                for q, r in self.return_cell_path
            )
        except (TypeError, ValueError) as exc:
            raise TypeError("return column cells must be integer (q, r) pairs") from exc
        object.__setattr__(self, "return_cell_path", ret_path)
        if len(self.return_cell_path) < 2:
            raise ValueError("a return column path must contain at least two cells")



def column_to_corners(
    col: Column,
    req: FlightRequest,
    cfg: SimConfig,
    *,
    _validate: bool = True,
    _any_angle: bool = False,
) -> tuple[list[Vec], float, float, float, Terminal | None, Terminal | None]:
    """Convert a discrete column to hex-centre corners and A*-equivalent timing metadata.

    The returned delays deliberately differ when ``req.t_departure`` is not on the integer clock:
    ``build_g_delay`` anchors the takeoff cylinder at ``departure_step * dt``; the reported delay
    counts only ground-hold steps after ``ceil(t_departure / dt)``.  ``corridor_t0`` includes the
    quantised climb and, for a hub origin, the chosen lane's quantised traverse.

    Parameters
    ------------
    - col (Column): the discrete route to expand; its cells, level, and departure step are read.
    - req (FlightRequest): the flight this column serves, checked to match ``col.flight_id``.
    - cfg (SimConfig): supplies the clock, flight levels, and lattice/terminal geometry.
    - _validate (bool): enforce route feasibility; False is internal diagnostic construction.
      Required types, indices and supported terminal configuration are still checked.
    - _any_angle (bool): internal prototype mode permitting nonadjacent candidate waypoints;
      endpoint and lane validation are unchanged.

    Return
    --------
    - output (tuple[list[Vec], float, float, float, Terminal | None, Terminal | None]): the
      hex-centre corner polyline, build-anchor ground delay (s), reported ground delay (s),
      corridor start stamp (s), and the origin/destination terminals (``None`` for a customer
      endpoint).  Raises ``ValueError`` when the column does not match the request or lattice,
      and ``NotImplementedError`` for terminal endpoints without the required colgen-v1 flags.
    """

    if col.is_round_trip:
        raise ValueError("column_to_corners handles single-leg columns; use column_to_intent for round trips")
    return route_to_corners(col, req, cfg, _validate=_validate, _any_angle=_any_angle)


def column_to_intent(
    col: Column,
    req: FlightRequest,
    cfg: SimConfig,
    solve_share_s: float = 0.0,
    *,
    _validate: bool = True,
    _any_angle: bool = False,
) -> OperationalIntent:
    """Build the exact reservation and reported metrics represented by ``col``.

    Parameters
    ------------
    - col (Column): the route to realise.
    - req (FlightRequest): the flight this column serves.
    - cfg (SimConfig): supplies geometry, clock, and cost weights.
    - solve_share_s (float): this column's share of solve wall time, recorded on the intent.
    - _validate (bool): enforce route and budget checks; False is internal diagnostic
      construction, with identical geometry, timing and cost calculations.
    - _any_angle (bool): internal prototype mode using nominal-speed arbitrary segments,
      retaining the existing departure, climb, terminal-lane and objective rules.

    Return
    --------
    - output (OperationalIntent): an ACCEPTED intent carrying the reservation volumes, timed
      centreline, delays, and cost; or a REJECTED intent (``BUDGET_EXCEEDED``) when the ground
      hold exceeds ``max_ground_delay_s`` or the detour exceeds ``max_detour_factor``.
    """

    if _validate and bool(req.return_to_origin) != col.is_round_trip:
        raise ValueError(
            f"flight {req.flight_id}: request return_to_origin={req.return_to_origin} "
            f"does not match Column is_round_trip={col.is_round_trip}"
        )

    if not col.is_round_trip:
        intent = route_to_intent(
            col, req, cfg, solve_share_s, _validate=_validate, _any_angle=_any_angle,
            planner="colgen",
        )
        if not intent.accepted or not intent.volumes:
            return intent
        if req.parked_since_s is None and req.pad_hold_after_s <= 0.0:
            return intent
        pre_holds = []
        post_holds = []
        if req.parked_since_s is not None and as_terminal(req.origin_terminal) is None:
            takeoff = float(intent.volumes[0].t_start)
            if takeoff > req.parked_since_s + 1e-9:
                pre_holds.append(
                    ground_dwell_reservation(req.origin, req.parked_since_s, takeoff - req.parked_since_s, cfg)
                )
        if req.pad_hold_after_s > 0.0 and as_terminal(req.dest_terminal) is None:
            release = float(max(v.t_end for v in intent.volumes))
            post_holds.append(ground_dwell_reservation(req.dest, release, req.pad_hold_after_s, cfg))
        if not pre_holds and not post_holds:
            return intent
        return replace(intent, volumes=[*pre_holds, *intent.volumes, *post_holds])

    if as_terminal(req.dest_terminal) is not None:
        raise NotImplementedError(
            f"flight {req.flight_id}: colgen round-trip itineraries require a non-terminal "
            "customer destination (dest_terminal is None)"
        )
    turnaround = cfg.turnaround_s if req.turnaround_s is None else req.turnaround_s
    out_req = _outbound_request(req)
    out_col = Column(
        flight_id=col.flight_id,
        departure_step=col.departure_step,
        level=col.level,
        origin_lane_idx=col.origin_lane_idx,
        dest_lane_idx=col.dest_lane_idx,
        cell_path=col.cell_path,
        delay_s=0.0,
    )
    out_intent = route_to_intent(
        out_col, out_req, cfg, 0.0, _validate=_validate, _any_angle=_any_angle,
        planner="colgen",
    )
    if not out_intent.accepted or not out_intent.volumes:
        return replace(out_intent, request=req, solve_time_s=solve_share_s)

    landed = float(max(v.t_end for v in out_intent.volumes))
    assert col.return_departure_step is not None
    back_req = _return_request(req, landed, landed + turnaround)
    back_col = Column(
        flight_id=col.flight_id,
        departure_step=col.return_departure_step,
        level=col.level,
        origin_lane_idx=col.return_origin_lane_idx,
        dest_lane_idx=col.return_dest_lane_idx,
        cell_path=col.return_cell_path,
        delay_s=0.0,
    )
    back_intent = route_to_intent(
        back_col, back_req, cfg, 0.0, _validate=_validate, _any_angle=_any_angle,
        planner="colgen",
    )
    if not back_intent.accepted or not back_intent.volumes:
        return replace(back_intent, request=req, solve_time_s=solve_share_s)

    joined = _join_round_trip(req, cfg, out_intent, back_intent, landed, solve_share_s)
    if joined is None:
        leaves = float(back_intent.volumes[0].t_start)
        raise ValueError(
            f"flight {req.flight_id}: return leg takeoff ({leaves:.1f}s) precedes outbound "
            f"landing release ({landed:.1f}s)"
        )
    return joined[0]


def _outbound_request(req: FlightRequest) -> FlightRequest:
    """Strip itinerary holds when translating the outbound leg alone."""
    return replace(
        req,
        return_to_origin=False,
        turnaround_s=0.0,
        parked_since_s=None,
        pad_hold_after_s=0.0,
    )


def _return_request(req: FlightRequest, landed: float, departure_s: float) -> FlightRequest:
    """Reverse endpoints and anchor the return request to the actual landing release."""
    return replace(
        req,
        origin=req.dest,
        dest=req.origin,
        origin_terminal=req.dest_terminal,
        dest_terminal=req.origin_terminal,
        t_departure=departure_s,
        return_to_origin=False,
        turnaround_s=0.0,
        parked_since_s=landed,
        pad_hold_after_s=0.0,
    )


def _join_round_trip(
    req: FlightRequest,
    cfg: SimConfig,
    out_intent: OperationalIntent,
    back_intent: OperationalIntent,
    landed: float,
    solve_share_s: float = 0.0,
) -> tuple[OperationalIntent, list[Volume4D]] | None:
    """Compose two accepted legs and reserve the pad until physical takeoff.

    Parameters
    ------------
    - req (FlightRequest): original round-trip request.
    - cfg (SimConfig): pad geometry.
    - out_intent, back_intent (OperationalIntent): accepted outbound and return legs.
    - landed (float): release time of the final outbound volume.
    - solve_share_s (float): solver time attributed to this itinerary.

    Return
    --------
    - output (tuple | None): full intent and added pad volumes, or None for overlapping legs.
    """
    assert back_intent.volumes
    # Buffered cruise boxes can start before takeoff. The first cylinder owns this boundary.
    parked_s = float(back_intent.volumes[0].t_start) - landed
    if parked_s < -1e-9:
        return None
    dwell = []
    if parked_s > 1e-9:
        dwell = [ground_dwell_reservation(req.dest, landed, parked_s, cfg)]

    composed = OperationalIntent(
        request=req,
        status=out_intent.status,
        volumes=[*(out_intent.volumes or []), *dwell, *(back_intent.volumes or [])],
        centerline=[*(out_intent.centerline or []), *(back_intent.centerline or [])],
        leg_starts=(len(out_intent.centerline or []),),
        ground_delay_s=out_intent.ground_delay_s + back_intent.ground_delay_s,
        air_hold_s=out_intent.air_hold_s + back_intent.air_hold_s,
        air_detour_m=out_intent.air_detour_m + back_intent.air_detour_m,
        lattice_overhead_m=out_intent.lattice_overhead_m + back_intent.lattice_overhead_m,
        altitude_change_m=out_intent.altitude_change_m + back_intent.altitude_change_m,
        cost=out_intent.cost + back_intent.cost,
        denial_reason=DenialReason.NONE,
        planner="colgen",
        solve_time_s=solve_share_s,
    )
    return composed, dwell
