"""A round trip is ONE flight, so its return leg cannot precede its own arrival.

The two legs are planned as one itinerary (`planner.itinerary.ItineraryPlanner`): the return departs
from the arrival the outbound actually achieved, so there is no filed time left to be wrong. This
replaced a scheme that filed the return separately, on a straight-line estimate of that arrival.
"""
from __future__ import annotations

from dataclasses import replace

import pytest

from freespace_sim.config import SimConfig
from freespace_sim.types import FlightRequest, IntentStatus, OperationalIntent, Terminal, vec

HUB, CUST = vec(0, 0, 0), vec(3000, 0, 0)


def _itinerary_world(dwell_s=180.0, lam=900.0):
    """A congested hub world whose deliveries are round-trip itineraries."""
    from freespace_sim.demand import HubRadiusDemand

    cfg = SimConfig(planner="astar", lam_per_hour=lam, horizon_s=900.0,
                    region_size_m=(4000.0, 4000.0), seed=3, flight_levels_m=(75.0,),
                    airspace_ceiling_m=125.0, max_ground_delay_s=600.0)
    return cfg, HubRadiusDemand(n_hubs_per_uss={"a": 2}, return_flights=True,
                                turnaround_s=dwell_s)


def test_an_itinerarys_return_leg_never_precedes_its_own_arrival():
    """The property the whole model exists for, under congestion that used to break it.

    A two-request round trip filed its return on a straight-line estimate of the outbound's arrival,
    so any ground hold or detour put the return in the air before its aircraft was down. An itinerary
    reads the arrival that actually happened, so the second leg cannot start before the first ends —
    there is no filed time left to be wrong.
    """
    from freespace_sim.sim import run

    cfg, model = _itinerary_world()
    res = run(cfg, demand=model)
    trips = [i for i in res.intents if i.accepted and i.request.return_to_origin]
    assert trips, "the fixture must actually fly round trips"
    assert res.verified
    # The fixture has to be in the regime that broke the two-request scheme, or this passes for the
    # wrong reason: a return only departed early because its outbound ran over the estimate.
    assert all(_parked_s(i, cfg) > (cfg.turnaround_s if i.request.turnaround_s is None else i.request.turnaround_s) + 1e-6 for i in trips), (
        "every return should be held past its service here; an uncongested fixture proves nothing")

    for it in trips:
        legs = _split_legs(it, cfg)
        assert len(legs) == 2
        out_land = max(v.t_end for v in legs[0])
        back_off = min(v.t_start for v in legs[1])
        assert back_off >= out_land - 1e-6, (
            f"flight {it.request.flight_id} leaves {out_land - back_off:.1f}s before it arrives")


def _ground_boxes(intent, cfg):
    """The parked-aircraft boxes: the ones only `ground_box_height_m` tall, not full columns."""
    top = cfg.ground_level_m + cfg.ground_box_height_m
    return [v for v in intent.volumes
            if hasattr(v.shape, "z_hi") and v.shape.z_hi <= top + 1e-9]


def _parked_s(intent, cfg):
    """How long the aircraft sat on the customer pad, service plus any hold on the return."""
    box = _ground_boxes(intent, cfg)
    return (box[0].t_end - box[0].t_start) if box else 0.0


def _split_legs(intent, cfg):
    """Volumes grouped by leg, split at the parked-aircraft ground box."""
    boxes = set(id(v) for v in _ground_boxes(intent, cfg))
    ground = [k for k, v in enumerate(intent.volumes) if id(v) in boxes]
    if not ground:
        return [intent.volumes]
    k = ground[0]
    return [intent.volumes[:k], intent.volumes[k + 1:]]


def test_the_pad_is_held_continuously_while_the_aircraft_is_parked():
    """No gap between arriving and leaving: a held return is still on the pad, so the ground box
    spans arrival-column end -> departure-column start, not merely `turnaround_s`."""
    from freespace_sim.sim import run

    cfg, model = _itinerary_world(dwell_s=180.0)
    res = run(cfg, demand=model)
    trips = [i for i in res.intents if i.accepted and i.request.return_to_origin]
    assert trips

    held = 0
    for it in trips:
        box = _ground_boxes(it, cfg)
        if not box:
            continue
        held += 1
        (box,) = box
        assert box.shape.z_hi == pytest.approx(cfg.ground_level_m + cfg.ground_box_height_m)
        legs = _split_legs(it, cfg)
        assert box.t_start == pytest.approx(max(v.t_end for v in legs[0]))
        assert box.t_end == pytest.approx(min(v.t_start for v in legs[1]))
        assert box.t_end - box.t_start >= 180.0 - 1e-6      # service, plus any hold on top
    assert held == len(trips)


def test_an_itinerary_is_denied_whole_when_its_return_cannot_be_planned(monkeypatch):
    """A delivery whose aircraft cannot get home is not a half success, so `accepted` keeps meaning
    'this aircraft flew the trip' and nothing downstream has to handle a stranded leg."""
    from freespace_sim.ledger import ReservationLedger
    from freespace_sim.planner.astar import AStarPlanner
    from freespace_sim.planner.itinerary import ItineraryPlanner
    from freespace_sim.types import DenialReason

    cfg = SimConfig(flight_levels_m=(75.0,), airspace_ceiling_m=125.0)
    inner = AStarPlanner()
    real = inner.plan
    calls = {"n": 0}

    def deny_the_second(req, ledger, c):
        calls["n"] += 1
        if calls["n"] == 2:
            return OperationalIntent(request=req, status=IntentStatus.REJECTED, volumes=[],
                                     denial_reason=DenialReason.BUDGET_EXCEEDED)
        return real(req, ledger, c)

    monkeypatch.setattr(inner, "plan", deny_the_second)
    req = FlightRequest(1, HUB, CUST, 0.0, return_to_origin=True, turnaround_s=60.0)
    out = ItineraryPlanner(inner).plan(req, ReservationLedger(cfg), cfg)
    assert calls["n"] == 2                                  # it really did try the return
    assert not out.accepted and out.volumes == []
    assert out.request is req                               # the itinerary, not the leg it split off


def test_colgen_plans_a_round_trip_itinerary_with_pad_dwell():
    """Colgen plans round-trip requests as one itinerary with customer pad dwell and return leg."""
    from freespace_sim import verify
    from freespace_sim.dss import DSS
    from freespace_sim.geometry import CylinderSpec
    from freespace_sim.ledger import ReservationLedger
    from freespace_sim.mechanism import FCFSMechanism
    from freespace_sim.planner.colgen.batch import run_batch
    from freespace_sim.planner.colgen.params import ColGenParams
    from freespace_sim.scenario import scenario_from_requests

    cfg = SimConfig(flight_levels_m=(100.0,), airspace_ceiling_m=125.0)
    ledger = ReservationLedger(cfg)
    dss = DSS(ledger, FCFSMechanism())
    scen = scenario_from_requests([
        FlightRequest(1, HUB, CUST, 0.0, return_to_origin=True, turnaround_s=30.0)])
    intents, _stats = run_batch(
        scen, cfg, ledger, dss, (), lambda *_a: None, None, None,
        params=ColGenParams(solver="highs"),
    )
    assert len(intents) == 1 and intents[0].accepted
    assert intents[0].leg_starts
    assert any(
        isinstance(v.shape, CylinderSpec)
        and v.shape.z_hi <= cfg.ground_level_m + cfg.ground_box_height_m + 1e-6
        for v in intents[0].volumes or ()
    )
    assert verify.find_interflight_conflict(intents, cfg) is None


def test_the_pad_hold_is_deconflicted_by_the_search():
    """The parked aircraft holds its pad from landing until the return's takeoff column clears, so
    both legs' searches must see that hold: a blocker inside the turnaround is planned AROUND (the
    trip still flies, later) instead of surfacing only after both legs exist, as a denial."""
    from freespace_sim.geometry import CylinderSpec
    from freespace_sim.ledger import ReservationLedger
    from freespace_sim.planner import get_planner
    from freespace_sim.volumes import Volume4D

    cfg = SimConfig(flight_levels_m=(75.0,), airspace_ceiling_m=125.0)
    req = FlightRequest(1, HUB, CUST, 0.0, return_to_origin=True, turnaround_s=60.0)
    planner = get_planner("astar")

    clean = planner.plan(req, ReservationLedger(cfg), cfg)
    assert clean.accepted
    top = cfg.ground_level_m + cfg.ground_box_height_m
    hold = next(v for v in clean.volumes
                if isinstance(v.shape, CylinderSpec) and v.shape.z_hi <= top + 1e-9)
    assert hold.t_end - hold.t_start > 10.0          # room for a blocker that clears both columns

    # Strictly inside the turnaround gap: both columns stay clear, so only the hold conflicts.
    mid = 0.5 * (hold.t_start + hold.t_end)
    led = ReservationLedger(cfg)
    led.commit(2, [Volume4D(CylinderSpec(cx=hold.shape.cx, cy=hold.shape.cy,
                                         radius=hold.shape.radius, z_lo=cfg.ground_level_m,
                                         z_hi=cfg.airspace_ceiling_m), mid - 5.0, mid + 5.0)])
    out = planner.plan(req, led, cfg)
    assert out.accepted
    assert not led.any_conflict(out.volumes)
    assert out.cost > clean.cost


@pytest.mark.parametrize("neighbour_dx, expect_capped", [(15.0, True), (40.0, False)])
def test_a_parked_return_holds_on_the_ground_only_until_its_pad_is_needed(neighbour_dx, expect_capped):
    """A return leg's ground hold keeps its aircraft parked, so it must end before the first committed
    volume reaches the parked box — a neighbour landing whose pad overlaps it (15 m away), but not one
    whose pad does not (40 m), nor anything that merely overflies."""
    import math

    from freespace_sim.ledger import ReservationLedger
    from freespace_sim.planner.pad_hold import parked_ground_max_step
    from freespace_sim.volumes import corridor_segment_volume, hover_reservation

    cfg = SimConfig(flight_levels_m=(75.0,), airspace_ceiling_m=125.0)
    led = ReservationLedger(cfg)
    led.commit(2, [hover_reservation(CUST + vec(neighbour_dx, 0, 0), 200.0, cfg)])
    led.commit(3, [corridor_segment_volume(CUST + vec(-200, 0, 75), 120.0, CUST + vec(200, 0, 75), 135.0, cfg)])
    leg = FlightRequest(1, CUST, HUB, 0.0, t_departure=100.0, parked_since_s=80.0)
    base, bound = 25, 25 + 900
    got = parked_ground_max_step(leg, led, cfg, base, bound)
    assert got == (math.floor(200.0 / cfg.dt_s) if expect_capped else bound)
    assert parked_ground_max_step(replace(leg, parked_since_s=None), led, cfg, base, bound) == bound


@pytest.mark.parametrize("retimes", [0, 3])
def test_a_return_stuck_on_its_pad_re_times_the_outbound(monkeypatch, retimes):
    """A parked return that can neither leave (traffic crosses over its pad until after T) nor stay (a
    neighbour lands beside it at T) cannot be fixed by the return alone; the itinerary re-times the
    outbound to keep the pad clear as long as the return needs, instead of denying the trip."""
    from freespace_sim.geometry import CylinderSpec
    from freespace_sim.ledger import ReservationLedger
    from freespace_sim.planner import get_planner
    from freespace_sim.planner import itinerary
    from freespace_sim.volumes import corridor_segment_volume, hover_reservation

    monkeypatch.setattr(itinerary, "_MAX_RETIMES", retimes)
    cfg = SimConfig(flight_levels_m=(75.0,), airspace_ceiling_m=125.0)
    req = FlightRequest(1, HUB, CUST, 0.0, return_to_origin=True, turnaround_s=60.0)
    planner = get_planner("astar")
    clean = planner.plan(req, ReservationLedger(cfg), cfg)
    top = cfg.ground_level_m + cfg.ground_box_height_m
    hold = next(v for v in clean.volumes
                if isinstance(v.shape, CylinderSpec) and v.shape.z_hi <= top + 1e-9)

    T = hold.t_end + 20.0
    led = ReservationLedger(cfg)
    led.commit(2, [hover_reservation(CUST + vec(15, 0, 0), T, cfg)])
    led.commit(3, [corridor_segment_volume(CUST + vec(-300, 0, 75), hold.t_end - 10.0,
                                           CUST + vec(300, 0, 75), T + 60.0, cfg)])
    out = planner.plan(req, led, cfg)
    assert out.accepted is (retimes > 0)                   # without re-timing the trip is denied
    if out.accepted:
        assert not led.any_conflict(out.volumes)


def test_the_pad_hold_is_not_denied_by_its_own_terminals_permanent_wall():
    """A permanent terminal wall is not another flight, and the aircraft is a member of that
    terminal: its own tagged columns fly straight through the wall by the shared-terminal exemption.
    The hold cannot be tagged (a tagged cylinder is transparent to same-hub columns, which is what
    would let another flight land on the parked aircraft), so it is opaque to the wall as well —
    and checking it against the wall would refuse the trip for its own hub's airspace."""
    from freespace_sim.geometry import CylinderSpec
    from freespace_sim.ledger import ReservationLedger
    from freespace_sim.planner import get_planner

    cfg = SimConfig(flight_levels_m=(75.0,), airspace_ceiling_m=125.0,
                    terminal_airspace_always_active=True)
    term = Terminal(id="cust-hub", capacity=4, radius=90.0)
    req = FlightRequest(1, HUB, CUST, 0.0, return_to_origin=True, turnaround_s=60.0,
                        dest_terminal=term)
    led = ReservationLedger(cfg)
    led.register_static_terminal(CUST, term)

    out = get_planner("astar").plan(req, led, cfg)
    assert out.accepted, f"denied {out.denial_reason} — the wall is its own terminal's"
    top = cfg.ground_level_m + cfg.ground_box_height_m
    hold = next(v for v in out.volumes
                if isinstance(v.shape, CylinderSpec) and v.shape.z_hi <= top + 1e-9)
    # The check only proves something if the wall really does overlap the hold: `any_conflict` sees
    # it (untagged), while the flight-only test `_compose` runs does not.
    assert led.any_conflict([hold])
    assert not led.conflicting_flights([hold])


def test_an_outbound_accepted_without_volumes_raises_rather_than_stranding_the_return():
    """`realized_release_s` is None for an accepted intent holding no volumes, and returning the
    outbound there would be the silent half-trip `reject_itinerary` exists to prevent: a round trip
    at roughly half the cost, which a cost-comparing caller reads as an improvement."""
    from freespace_sim.ledger import ReservationLedger
    from freespace_sim.planner.itinerary import ItineraryPlanner

    class _AcceptsWithNothing:
        def plan(self, req, ledger, cfg):
            return OperationalIntent(request=req, status=IntentStatus.ACCEPTED, volumes=[],
                                     centerline=[])

    cfg = SimConfig(flight_levels_m=(75.0,), airspace_ceiling_m=125.0)
    req = FlightRequest(1, HUB, CUST, 0.0, return_to_origin=True, turnaround_s=60.0)
    with pytest.raises(ValueError, match="no volumes"):
        ItineraryPlanner(_AcceptsWithNothing()).plan(req, ReservationLedger(cfg), cfg)


def test_the_itinerary_wrapper_neither_reorders_the_chain_nor_blocks_copying():
    """`iter_planner_chain` order is load-bearing — `_terminal_capacity_for` takes the FIRST match —
    and a wrapper that answers `warm_planner` on its child's behalf yields a grandchild at its own
    depth. The same missing guard let `__getattr__` recurse forever on the empty-dict instance that
    `copy`/`pickle` build before restoring state."""
    import copy
    import pickle

    from freespace_sim.planner import _get_planner, get_planner, iter_planner_chain

    for name in ("astar_shortcut", "sipp_shortcut", "straight"):
        bare = [type(p).__name__ for p in iter_planner_chain(_get_planner(name))]
        wrapped = [type(p).__name__ for p in iter_planner_chain(get_planner(name))]
        assert wrapped[0] == "ItineraryPlanner"
        assert wrapped[1:] == bare               # the wrapper prepends itself; it must not reorder

    planner = get_planner("astar")
    assert type(copy.deepcopy(planner)) is type(planner)
    # Round-trips a planner this test just built — no external data is deserialised.
    assert type(pickle.loads(pickle.dumps(planner))) is type(planner)


@pytest.mark.parametrize("name", ["astar", "sipp", "straight", "decoupled"])
def test_every_leaf_planner_refuses_an_unwrapped_itinerary(name):
    """`get_planner` wraps them all, so this guard exists for the sites that BYPASS it — and one
    such site (`lns/unimpeded._new_ruler`) was already found by it. A leaf that plans the outbound
    and drops the return costs about half a round trip, which a cost-comparing caller reads as an
    improvement, so every leaf has to fail loudly rather than only the two searched ones."""
    from freespace_sim.ledger import ReservationLedger
    from freespace_sim.planner import _get_planner

    cfg = SimConfig(flight_levels_m=(75.0,), airspace_ceiling_m=125.0)
    req = FlightRequest(1, HUB, CUST, 0.0, return_to_origin=True, turnaround_s=60.0)
    with pytest.raises(NotImplementedError, match="round-trip itinerary"):
        _get_planner(name).plan(req, ReservationLedger(cfg), cfg)


def test_a_return_that_starts_before_its_own_arrival_raises(monkeypatch):
    """`_compose` files the pad hold only when the return leaves AFTER the outbound is down, so a
    leg 2 that starts earlier would be composed with no hold and no ledger check — and `verify`
    cannot see it, because both legs are one flight now and it checks INTERflight overlap. A planner
    may only delay a departure, so this is a contract violation, not congestion."""
    from freespace_sim.ledger import ReservationLedger
    from freespace_sim.planner.astar import AStarPlanner
    from freespace_sim.planner.itinerary import ItineraryPlanner

    cfg = SimConfig(flight_levels_m=(75.0,), airspace_ceiling_m=125.0)
    inner = AStarPlanner()
    real = inner.plan
    calls = {"n": 0}

    def leave_early(req, ledger, c):
        calls["n"] += 1
        it = real(req, ledger, c)
        if calls["n"] != 2:
            return it
        # Same plan, shifted 1000 s earlier: an accepted return whose first volume predates the
        # outbound's landing column.
        return replace(it, volumes=[replace(v, t_start=v.t_start - 1000.0, t_end=v.t_end - 1000.0)
                                    for v in it.volumes])

    monkeypatch.setattr(inner, "plan", leave_early)
    req = FlightRequest(1, HUB, CUST, 0.0, return_to_origin=True, turnaround_s=60.0)
    with pytest.raises(ValueError, match="before the outbound's landing column clears"):
        ItineraryPlanner(inner).plan(req, ReservationLedger(cfg), cfg)


@pytest.mark.slow
def test_lns_repair_keeps_both_legs_of_an_itinerary():
    """LNS must repair a round trip as a round trip.

    An unwrapped repair planner plans the outbound alone and drops the return; because that costs
    about half the trip, `try_repair`'s strict-improvement test then ADOPTS it. Measured before the
    fix: 36 of 36 round trips stranded, reported as a 66.93% improvement with verified=True.
    """
    from freespace_sim.planner.lns import LNSConfig, run_lns
    from freespace_sim.sim import run

    cfg, model = _itinerary_world(lam=300.0)      # the ruler replans every flight; keep it small
    res = run(cfg, demand=model)
    before = {i.request.flight_id: i for i in res.intents
              if i.accepted and i.request.return_to_origin and i.leg_starts}
    assert before, "the fixture must fly round trips with both legs"

    out = run_lns(cfg, res.ledger, res.intents,
                  LNSConfig(seed=7, max_iterations=60, neighborhood_size=2,
                            operators=("agent",), log_every=0, unimpeded_workers=1),
                  static_terms=res.ledger.static_terminals())
    after = {i.request.flight_id: i for i in out.intents}
    stranded = [f for f in before if not after[f].leg_starts]
    assert not stranded, f"{len(stranded)}/{len(before)} round trips lost their return leg"
    assert out.n_accepted > 0, "an LNS pass that accepted nothing cannot show the return survived"


def test_the_arrival_and_departure_clocks_are_the_columns_not_the_waypoints():
    """`ItineraryPlanner` derives the return's entire departure clock from `realized_release_s` and
    ends the pad hold at `realized_takeoff_s`. Both are extremes over the volume list, which is the
    landing/takeoff column only while nothing else reaches further — and the corridor stops at the
    column EDGE at cruise altitude, so the first and last waypoints sit INSIDE the columns by the
    climb. Pin both, or the first planner to file a volume past the landing column shifts every
    return late and over-reserves every customer pad with nothing to catch it."""
    from freespace_sim.geometry import CylinderSpec
    from freespace_sim.ledger import ReservationLedger
    from freespace_sim.planner import get_planner
    from freespace_sim.sim import realized_release_s
    from freespace_sim.verify import realized_takeoff_s

    cfg = SimConfig(flight_levels_m=(75.0,), airspace_ceiling_m=125.0)
    leg = get_planner("astar").plan(FlightRequest(1, HUB, CUST, 0.0), ReservationLedger(cfg), cfg)
    assert leg.accepted

    columns = [v for v in leg.volumes if isinstance(v.shape, CylinderSpec)]
    assert len(columns) == 2            # a leg is [takeoff column, corridor boxes..., landing column]
    assert realized_takeoff_s(leg) == pytest.approx(columns[0].t_start)
    assert realized_release_s(leg) == pytest.approx(columns[-1].t_end)
    assert realized_takeoff_s(leg) < leg.centerline[0][1] - 1e-9
    assert realized_release_s(leg) > leg.centerline[-1][1] + 1e-9
