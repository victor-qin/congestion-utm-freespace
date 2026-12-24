"""Turn another planner's schedule into a column-generation warm start.

Colgen's own opening move is one geodesic per flight in ``seed_ladder_steps + 1``
departure-shifted copies, and the incumbent it rounds out of that is weak; since a run at
scale ends on a truncated MILP, that incumbent is also the floor the answer falls back to.
Seeding from an accepted A* schedule gives the master a stronger start.

By default, this module converts an accepted schedule into master columns that are **mutually
row-feasible**, which is what `solve` needs before it will take them as an incumbent
rather than as pool contents.  Two things have to happen for that:

The unrepaired option instead keeps every individually valid source column, even if
the centers conflict under CG rows. They remain pool alternatives; the solver only
adopts their center selection as an incumbent after checking joint feasibility.

**Translation.**  A*'s corridor centreline is continuous; a column is a lattice path plus a
departure step.  `intent_to_column` rasterises the centreline onto the axial lattice and
snaps the departure onto ``dt``.  Routes that cannot be expressed are rejected with a
reason rather than approximated -- notably a mid-flight AIR HOLD, which a column has no
way to represent at all, and a route that bows outside the flight graph's O-D ellipse.

**Repair.**  Snapping to ``dt`` is what makes translation insufficient on its own: two
flights the ledger cleared at 98.6 s and 101.4 s both round to step 25 and collide on a
cap-1 row that never existed in the original schedule.  `build` walks flights in
request-time/flight-id order, matching FCFS, and holds a conflicting column later
until its claims fit, so an earlier flight keeps its slot and a later one yields.

``max_shift`` bounds that hold, and it is a SEARCH DEPTH rather than a delay limit: the
loop offers each flight ``max_shift + 1`` candidate departures (its own, then that many
successive ``dt`` steps later) and takes the first that fits under the running claim
counter.  One step is ``cfg.dt_s``, so the default 8 is 32 s of ground hold at the shipped
4 s timestep.  The PHYSICAL cap is a different and much looser bound -- the flight graph's
``latest_departure_step``, derived from ``cfg.max_ground_delay_s`` and checked separately
inside `_column_at` -- so raising ``max_shift`` buys more search, not more legal delay.
Exhausting it drops the flight from the warm start entirely (counted as
``dropped (no feasible shift)``, and logged by `batch._build_warm_start`), which costs
warm-start quality rather than correctness. With nominal seeding enabled, the master
can complete the schedule from that pool; provided-only initialization leaves missing
flights for pricing and the IP to recover. Setting max_shift=0 disables hold repair.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
import time
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from freespace_sim.planner import hexgrid as hg
from freespace_sim.planner.turn_rule import path_turns_valid
from freespace_sim.planner.colgen.network import column_claims
from freespace_sim.planner.colgen.translate import Column, column_to_intent

if TYPE_CHECKING:  # pragma: no cover - typing only
    from freespace_sim.config import SimConfig
    from freespace_sim.types import FlightRequest, OperationalIntent
    from .network import FlightGraph
    from .objective import CostModel


def astar_initial_routes(
    requests: Sequence[FlightRequest],
    cfg: SimConfig,
    static_terms: Sequence[Any],
    graphs: Mapping[int, FlightGraph],
    model: CostModel,
    deadline: float,
    *,
    stats: dict[str, Any] | None = None,
) -> tuple[dict[int, Column], dict[str, Any]]:
    """Run serial no-hold A* and import individually valid bases for the solver to repair.

    Parameters
    ------------
    - requests (Sequence[FlightRequest]): original requests; sim preserves FCFS priority.
    - cfg (SimConfig): physical settings, copied so other planners retain their hold policy.
    - static_terms (Sequence[Any]): the solver's complete static terminal catalog.
    - graphs (Mapping[int, FlightGraph]): already-built authoritative DP route domains.
    - model (CostModel): common ground/air weights for both planning and imported columns.
    - deadline (float): absolute solver pricing cutoff, including this preparation.
    - stats (dict[str, Any] | None): optional live diagnostics, retained on timeout.

    Return
    --------
    - output (tuple[dict[int, Column], dict[str, Any]]): imported bases and diagnostics.
      Missing imports need nominal fallback. Bases need joint row-capacity repair before
      becoming an incumbent. Raises PricingTimeout on cutoff; never certifies pricing.
    """
    # Local import avoids sim -> batch -> solver -> warm_start -> sim at module load.
    from freespace_sim import sim
    from .pricing import PricingTimeout

    started = time.monotonic()
    stats = {} if stats is None else stats
    rejected: Counter[str] = Counter()
    stats.update(astar_initialization_s=0.0, astar_accepted_routes=0,
                 astar_imported_routes=0, astar_rejected_routes=rejected,
                 astar_initialization_complete=False)

    def check() -> None:
        """Check between atomic flight searches/imports; one flight may overrun the cutoff."""
        stats["astar_initialization_s"] = time.monotonic() - started
        if time.monotonic() >= deadline:
            raise PricingTimeout

    def progress(done: int, total: int, intent: OperationalIntent) -> None:
        """Stop FCFS between flights without changing its planning or filing semantics."""
        if intent.accepted:
            stats["astar_accepted_routes"] += 1
        else:
            rejected["not accepted by A*"] += 1
        check()

    check()
    seed_cfg = replace(
        cfg, astar_allow_airborne_holds=False,
        cost_ground_delay_per_s=model.ground_weight,
        cost_air_lateral_per_s=model.air_weight,
        cost_air_hold_per_s=model.hover_per_s,
        cost_altitude_change_per_s=model.altitude_per_s,
    )
    result = sim.run(seed_cfg, requests=list(requests), planner_name="astar",
                     static_terminals=list(static_terms), progress=progress)
    # The private ledger/services form subscription cycles. Break them before the solver
    # freezes its heap, which would otherwise retain the entire FCFS workspace during CG.
    result.ledger.detach_subscribers()
    check()
    if not result.verified:
        raise RuntimeError("A* initialization failed its physical audit")
    bases: dict[int, Column] = {}
    for intent in result.intents:
        check()
        if not intent.accepted:
            continue
        fid = intent.request.flight_id
        graph = graphs.get(fid)
        if graph is None:
            rejected["no DP graph"] += 1
            continue
        column, why = _column_at(intent, graph, cfg, model, 0)
        if column is None:
            rejected[why or "unconvertible"] += 1
        else:
            bases[fid] = column
            stats["astar_imported_routes"] = len(bases)
    check()
    stats["astar_rejected_routes"] = dict(rejected)
    stats["astar_initialization_complete"] = True
    return bases, stats


def intent_to_column(intent, graph, cfg: "SimConfig", model=None):
    """Rebuild the canonical column carrying an intent's route at its departure time.

    Rejection is deliberate: a route that does not land on the lattice is not approximated,
    because a column that claims cells the aircraft does not fly is worse than no column.

    ``model`` fills ``Column.delay_s``, the master's objective coefficient; leaving it at 0.0
    makes the LP take every seeded column for free, drives the master's cost to 0 and closes
    the gap at iteration 1.  Pass the solve's cost model whenever the column is headed for a
    warm start.

    Parameters
    ------------
    - intent (OperationalIntent): the accepted schedule entry whose centreline and ground
      delay are rasterised onto the lattice.
    - graph (FlightGraph): the flight's pricing graph, supplying the lattice cells, lane
      cells, and legal departure window.
    - cfg (SimConfig): supplies the clock and lattice geometry.
    - model (CostModel | None): cost weights used to fill ``delay_s``; ``None`` leaves it 0.0.

    Return
    --------
    - output (tuple[Column | None, str | None]): ``(column, None)`` on success, or
      ``(None, reason)`` naming why the route could not be expressed as a column.
    """

    # Consecutive-cell deduplication below would silently erase a hover and
    # advance all later arrivals. CG cannot represent that source schedule.
    if float(getattr(intent, "air_hold_s", 0.0)) > 1e-9:
        return None, "air hold is not representable"
    radius = hg.circumradius(cfg)

    def lane_idx(lanes, cell):
        for index, lane in enumerate(lanes):
            if lane.cell == cell:
                return index
        return None

    def _rasterize_leg(leg_points, leg_graph, expected_level=None):
        if len(leg_points) < 2:
            return None, "degenerate path"
        first_z = float(leg_points[0][0][2])
        level = cfg.nearest_level(first_z)
        target_z = float(cfg.flight_levels_m[level])
        if abs(first_z - target_z) > 1e-6:
            return None, "mid-route altitude change is not representable"
        if expected_level is not None and level != expected_level:
            return None, "mid-route altitude change is not representable"
        cells: list[tuple[int, int]] = []
        for point, _t in leg_points:
            if abs(float(point[2]) - target_z) > 1e-6:
                return None, "mid-route altitude change is not representable"
            cell = hg.enu_to_axial(float(point[0]), float(point[1]), radius)
            if not cells or cells[-1] != cell:
                cells.append(cell)
        if len(cells) < 2:
            return None, "degenerate path"
        if len(cells) - 1 > leg_graph.max_air_hops:
            return None, "path exceeds pricing hop budget"
        origin_idx = lane_idx(leg_graph.origin_lanes, cells[0]) if leg_graph.origin_terminal else None
        dest_idx = lane_idx(leg_graph.dest_lanes, cells[-1]) if leg_graph.dest_terminal else None
        if leg_graph.origin_terminal is not None and origin_idx is None:
            return None, "origin cell is not a lane cell"
        if leg_graph.dest_terminal is not None and dest_idx is None:
            return None, "dest cell is not a lane cell"
        if leg_graph.origin_terminal is None and cells[0] != leg_graph.origin_cell:
            return None, "origin cell mismatch"
        if leg_graph.dest_terminal is None and cells[-1] != leg_graph.dest_cell:
            return None, "dest cell mismatch"
        for before, after in zip(cells, cells[1:]):
            if hg.hex_distance(before, after) != 1:
                # Every cruise transition must be one adjacent-cell hop.
                return None, "path contains a non-neighbour hop"
        if leg_graph.turn_below_90 and not path_turns_valid(cells):
            return None, "path turns by 90 degrees or more"
        return (level, origin_idx, dest_idx, tuple(cells)), None

    ret_graph = getattr(graph, "return_graph", None)
    if ret_graph is not None:
        leg_starts = tuple(getattr(intent, "leg_starts", ()) or ())
        if not leg_starts or not 0 < leg_starts[0] < len(intent.centerline):
            return None, "missing return leg split"
        split = leg_starts[0]
        out_parsed, out_why = _rasterize_leg(intent.centerline[:split], graph)
        if out_parsed is None:
            return None, out_why
        level, out_orig_idx, out_dest_idx, out_cells = out_parsed
        ret_parsed, ret_why = _rasterize_leg(
            intent.centerline[split:], ret_graph, expected_level=level
        )
        if ret_parsed is None:
            return None, ret_why
        _ret_level, ret_orig_idx, ret_dest_idx, ret_cells = ret_parsed
        from ...verify import realized_takeoff_s

        takeoff_1 = realized_takeoff_s(intent)
        if takeoff_1 is None:
            return None, "missing outbound takeoff time"
        departure_step = int(round(takeoff_1 / cfg.dt_s))
        if not graph.base_step <= departure_step <= graph.latest_departure_step:
            return None, "departure outside graph window"
        arr_1 = graph.outbound_arrival_step(
            departure_step, out_orig_idx, len(out_cells) - 1, level
        )
        ret_first_t = float(intent.centerline[split][1])
        ret_climb_plus_lane = (
            ret_graph.takeoff_steps[level]
            + (0 if ret_orig_idx is None else ret_graph.origin_lanes[ret_orig_idx].steps)
        ) * cfg.dt_s
        ret_departure_step = int(round((ret_first_t - ret_climb_plus_lane) / cfg.dt_s))
        ret_base = graph.return_base_step(arr_1, level)
        if ret_departure_step < ret_base:
            ret_departure_step = ret_base
        if not ret_base <= ret_departure_step <= ret_base + graph.max_ground_steps:
            return None, "return departure outside graph window"
        if not ret_graph.base_step <= ret_departure_step <= ret_graph.latest_departure_step:
            return None, "return departure outside return graph window"
        column = Column(
            flight_id=intent.request.flight_id,
            departure_step=departure_step,
            level=level,
            origin_lane_idx=out_orig_idx,
            dest_lane_idx=out_dest_idx,
            cell_path=out_cells,
            delay_s=0.0,
            return_departure_step=ret_departure_step,
            return_origin_lane_idx=ret_orig_idx,
            return_dest_lane_idx=ret_dest_idx,
            return_cell_path=ret_cells,
        )
    else:
        parsed, why = _rasterize_leg(intent.centerline, graph)
        if parsed is None:
            return None, why
        level, origin_idx, dest_idx, cells = parsed
        departure_step = graph.base_step + int(round(intent.ground_delay_s / cfg.dt_s))
        if not graph.base_step <= departure_step <= graph.latest_departure_step:
            return None, "departure outside graph window"
        column = Column(
            flight_id=intent.request.flight_id,
            departure_step=departure_step,
            level=level,
            origin_lane_idx=origin_idx,
            dest_lane_idx=dest_idx,
            cell_path=cells,
            delay_s=0.0,
        )
    if model is None:
        return column, None
    # Costed from the column's OWN translated geometry, not from the source intent: the
    # rebuilt route is lattice-snapped, so its ground hold and en-route detour are its own
    # and generally differ from what the original planner flew.
    try:
        translated = column_to_intent(column, graph.request, cfg)
    except ValueError as exc:
        return None, f"translation rejected: {str(exc)[:50]}"
    if not translated.accepted:
        return None, f"translation rejected: {translated.denial_reason}"
    return replace(
        column,
        delay_s=model.intent_cost(translated, cfg),
    ), None


def _column_at(intent, graph, cfg: "SimConfig", model, delta: int, base=None):
    """The intent's column held ``delta`` steps later, claims computed, or a reason.

    ``base`` is the UNSHIFTED column, which does not depend on ``delta``.  `build` builds it
    once per flight and hands it to every shift, because the repair loop asks for up to
    ``max_shift + 1`` of them and the ladder several more, and recomputing it per delta would
    re-run the centreline rasterisation, `column_to_intent` and `model.evaluate` for a
    byte-identical result.  Passing ``None`` rebuilds it, which is what a caller outside that
    loop wants; reusing it keeps the loop's cost from scaling with ``max_shift``.

    Parameters
    ------------
    - intent (OperationalIntent): source schedule entry, used only to rebuild ``base`` when
      it is not supplied.
    - graph (FlightGraph): the flight's pricing graph; supplies ``latest_departure_step`` and
      the cells ``column_claims`` reads.
    - cfg (SimConfig): supplies the clock and lattice geometry.
    - model (CostModel): cost weights used to refill ``delay_s`` after a shift.
    - delta (int): departure hold in ``dt`` steps; ``0`` returns ``base`` unshifted.
    - base (Column | None): the unshifted column to reuse; ``None`` rebuilds it via
      :func:`intent_to_column`.

    Return
    --------
    - output (tuple[Column | None, str | None]): ``(column, None)`` with ``claims`` filled on
      success, or ``(None, reason)`` naming why the shift or translation was rejected.
    """

    if base is None:
        base, why = intent_to_column(intent, graph, cfg, model)
        if base is None:
            return None, why
    column = base
    if delta:
        step = column.departure_step + delta
        if step > graph.latest_departure_step:
            return None, "shift leaves the departure window"
        ret_step = (
            None
            if column.return_departure_step is None
            else column.return_departure_step + delta
        )
        if ret_step is not None and graph.return_graph is not None and ret_step > graph.return_graph.latest_departure_step:
            return None, "shift leaves the return departure window"
        column = replace(column, departure_step=step, return_departure_step=ret_step)
        # Recomputed, never carried: `delay_s` is the objective coefficient and a held
        # column is strictly more expensive than the one it was shifted from.
        #
        # The window check above cannot currently fire -- `latest_departure_step` equals the
        # ground-delay cap `column_to_intent` re-derives -- but it is guarded anyway: the two
        # bounds live in different modules with no shared constant, and an uncaught ValueError
        # here would abort the whole solve from inside the repair loop, not just drop a flight.
        try:
            translated = column_to_intent(column, graph.request, cfg)
        except ValueError as exc:
            return None, f"shifted translation rejected: {str(exc)[:50]}"
        if not translated.accepted:
            return None, f"shifted translation rejected: {translated.denial_reason}"
        column = replace(
            column,
            delay_s=model.intent_cost(translated, cfg),
        )
    try:
        return replace(column, claims=column_claims(column, graph, cfg)), None
    except ValueError as exc:
        return None, f"rejected: {str(exc)[:60]}"


def build(
    accepted: Mapping[int, Any],
    graphs: Mapping[int, Any],
    cfg: "SimConfig",
    model,
    row_index,
    *,
    max_shift: int = 8,
    ladder: int = 0,
    require_joint_feasibility: bool = True,
) -> tuple[dict[int, list[Column]], Counter]:
    """Return canonical imports and conversion statistics.

    By default their first columns form a mutually row-feasible warm start.
    With require_joint_feasibility=False and max_shift=0, retain every individually
    valid source route unchanged: no greedy conflict filtering or hold repair.
    Their centers may conflict under CG rows, so the solver must check feasibility
    before adopting them as an incumbent. They remain useful pool alternatives.

    Flights are repaired in request-time/flight-id order, so the pass mirrors the
    priority the source planner itself used: an earlier flight keeps its slot and a later
    one holds.
    ``max_shift`` is how DEEP that hold may search, not how long a flight may legally
    be held -- each flight is offered ``max_shift + 1`` departures (its translated one, then
    that many successive ``cfg.dt_s`` steps later) and takes the first whose claims fit under
    the running counter.  The legal bound is the graph's ``latest_departure_step`` (from
    ``cfg.max_ground_delay_s``), enforced separately and far more loosely.

    The pattern is corridor overlap: a column's claims span roughly twenty steps, so the
    default 8 clears a crossing pair (in contact only near the intersection, ~4 steps) but not
    two flights sharing an origin (in contact until one clears most of the span, ~13 steps).
    Hub-and-spoke demand is made of shared origins, so the default is expected to drop flights
    exactly where the warm start matters most
    (`test_warm_start_max_shift_is_below_the_shared_origin_threshold` pins it).  A dropped
    flight costs warm-start QUALITY, not correctness: the master's `complete_selection`
    re-picks it around the survivors when nominal seeding is enabled. Provided-only mode
    leaves missing flights for pricing and the IP to recover.

    Parameters
    ------------
    - accepted (Mapping[int, OperationalIntent]): flight id -> accepted schedule entry.
    - graphs (Mapping[int, FlightGraph]): flight id -> pricing graph.
    - cfg (SimConfig): supplies the clock and geometry.
    - model (CostModel): cost weights for each column's ``delay_s``.
    - row_index (RowIndex): supplies each capacity row's ``cap`` during repair.
    - max_shift (int): search depth for the hold, in ``dt`` steps (NOT a delay limit).
    - require_joint_feasibility (bool): repair/filter imports to fit together; disabling
      this requires ``max_shift=0`` and keeps individually valid pool alternatives.
    - ladder (int): extra departure-shifted copies of each placed column added to the pool.
      Deliberately NOT checked against the claim counter -- they are LP alternatives, not
      members of the feasible set, so counting them would reserve capacity twice.

    Return
    --------
    - output (tuple[dict[int, list[Column]], Counter]): the seed columns per placed flight,
      and a stats counter (placed, holds, drops, ladder columns, rows over cap, cost).
    """

    if max_shift < 0:
        raise ValueError("max_shift must be non-negative")
    if ladder < 0:
        raise ValueError("ladder must be non-negative")
    if not require_joint_feasibility and max_shift:
        raise ValueError("unrepaired imports require max_shift=0")

    loads: Counter = Counter()
    seed_columns: dict[int, list[Column]] = {}
    stats: Counter = Counter()
    shifts: list[int] = []

    for flight_id in sorted(
        accepted, key=lambda fid: accepted[fid].request.sort_key()
    ):
        graph = graphs.get(flight_id)
        if graph is None:
            stats["no graph"] += 1
            continue
        # Rasterised ONCE per flight and reused by every shift below.  It does not depend on
        # `delta`, and this loop asks for up to `max_shift + 1` of them plus `ladder` more.
        base, base_why = intent_to_column(accepted[flight_id], graph, cfg, model)
        placed = None
        if base is None:
            stats[f"unconvertible: {base_why}"] += 1
        else:
            for delta in range(max_shift + 1):
                column, why = _column_at(accepted[flight_id], graph, cfg, model, delta, base)
                if column is None:
                    if delta == 0:
                        # Only the unshifted failure names a real inexpressibility; a later
                        # delta failing usually just means the window ran out.
                        stats[f"unconvertible: {why}"] += 1
                        break
                    continue
                if require_joint_feasibility and any(
                    loads[row] + 1 > row_index.cap(row) for row in column.claims
                ):
                    continue
                placed = (delta, column)
                break
        if placed is None:
            stats["dropped (no feasible shift)"] += 1
            continue
        delta, column = placed
        shifts.append(delta)
        stats["placed"] += 1
        if delta:
            stats["placed after a hold"] += 1
        for row in column.claims:
            loads[row] += 1
        columns = [column]
        for extra in range(1, ladder + 1):
            more, _why = _column_at(
                accepted[flight_id], graph, cfg, model, delta + extra, base
            )
            if more is not None:
                columns.append(more)
                stats["ladder columns"] += 1
        seed_columns[flight_id] = columns

    stats["total held steps"] = sum(shifts)
    stats["rows over cap"] = sum(1 for row, n in loads.items() if n > row_index.cap(row))
    stats["cost"] = sum(columns[0].delay_s for columns in seed_columns.values())
    return seed_columns, stats
