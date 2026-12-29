"""Zeta search prices exactly the physical reservation unions of the routes it can file."""

import math
import time
from dataclasses import fields, replace
from fractions import Fraction

import numpy as np
import pytest

from freespace_sim.config import SimConfig
from freespace_sim.conflict import volumes_conflict
from freespace_sim.planner import hexgrid as hg
from freespace_sim.planner.colgen import network as network_mod
from freespace_sim.planner.colgen.network import RowKey, build_flight_graph
from freespace_sim.planner.colgen.objective import CostModel, cost_model
from freespace_sim.planner.colgen.params import ColGenParams
from freespace_sim.planner.colgen.translate import Column
from freespace_sim.planner.colgen.zeta import ZetaGraph, ZetaOptions, ZetaPricingResult, price_zeta
from freespace_sim.planner.zeta.geometry import anyangle_to_intent, reservation_claims
from freespace_sim.planner.zeta.history import PriceHistory
from freespace_sim.planner.zeta.history_guard import HistoryGuard
from freespace_sim.planner.turn_rule import axial_dot, path_turns_valid
from freespace_sim.types import FlightRequest, Terminal, vec
from freespace_sim.volumes import enroute_flown_m, exit_radius


def test_near_best_queue_prefers_closest_and_preserves_the_global_bound() -> None:
    """New lower bounds, tighter cutoffs and discarded work must preserve eligibility."""
    from freespace_sim.planner.zeta.priority import ClosestFirstQueue

    queue = ClosestFirstQueue()
    band_edge = 1.0 + 1e-3
    queue.push(math.nextafter(band_edge, math.inf), 0.0, 0, "outside band")
    queue.push(1.0, 50.0, 1, "best raw bound")
    queue.push(band_edge, 10.0, 2, "first near goal")
    queue.push(band_edge, 10.0, 3, "second near goal")
    assert queue.floor() == 1.0
    assert queue.pop(queue.floor(), math.inf) == "first near goal"
    queue.push(0.0, 80.0, 4, "new best raw bound")
    assert queue.pop(queue.floor(), math.inf) == "new best raw bound"
    assert queue.floor() == 1.0
    assert queue.pop(queue.floor(), band_edge) == "best raw bound"
    queue.discard(0)
    assert queue.pop(queue.floor(), math.inf) == "second near goal"
    assert not queue

    import importlib.util
    if importlib.util.find_spec("Cython") is not None:
        import sys
        from freespace_sim.planner.zeta.native import prepare_compiled_loop

        name, _ = prepare_compiled_loop()
        native_q = sys.modules[name]._NativeClosestFirstQueue()
        native_q.push(math.nextafter(band_edge, math.inf), 0.0, 0, (0, 0, 10))
        native_q.push(1.0, 50.0, 1, (0, 1, 11))
        native_q.push(band_edge, 10.0, 2, (0, 2, 12))
        native_q.push(band_edge, 10.0, 3, (0, 3, 13))
        assert native_q.floor() == 1.0
        assert native_q.pop(native_q.floor(), math.inf) == (0, 2, 12)
        native_q.push(0.0, 80.0, 4, (0, 4, 14))
        assert native_q.pop(native_q.floor(), math.inf) == (0, 4, 14)
        assert native_q.floor() == 1.0
        assert native_q.pop(native_q.floor(), band_edge) == (0, 1, 11)
        native_q.discard(0)
        assert native_q.pop(native_q.floor(), math.inf) == (0, 3, 13)
        assert not native_q


def test_lazy_activation_preserves_pending_scans_ready_labels_and_serials():
    """Activating after a pop must conserve the remaining work, eligibility and FIFO ties."""
    from freespace_sim.planner.zeta.priority import ClosestFirstQueue, PruningQueue

    order = ClosestFirstQueue()
    for label in range(6):
        order.push(1.0 if label != 5 else 1.01, 3., label, ("ready", label))
    assert order.pop(order.floor(), 100.) == ("ready", 0)
    order.push(1.0, 3., 0, ("scan", 0))
    order.push(1.0, 3., 2, ("scan", 2))
    order.discard(3)
    proof = PruningQueue.from_pending(order, [3., 3., 3., 0., 3., 1.01])
    assert proof.floor() == 1.01
    assert proof.pop(proof.floor(), 100.) == ("ready", 1)
    proof.push(1.0, 3., 1, ("scan", 1))
    assert [proof.pop(proof.floor(), 100.) for _ in range(4)] == [
        ("ready", 4), ("scan", 0), ("scan", 2), ("scan", 1),
    ]
    assert proof.pop(proof.floor(), 100.) == ("ready", 5)
    assert not proof

    import importlib.util
    if importlib.util.find_spec("Cython") is not None:
        import sys
        from freespace_sim.planner.zeta.native import prepare_compiled_loop

        name, _ = prepare_compiled_loop()
        n_order = sys.modules[name]._NativeClosestFirstQueue()
        for label in range(6):
            n_order.push(1.0 if label != 5 else 1.01, 3., label, (0, label, 0))
        assert n_order.pop(n_order.floor(), 100.) == (0, 0, 0)
        n_order.push(1.0, 3., 0, (1, 0, 0))
        n_order.push(1.0, 3., 2, (1, 2, 0))
        n_order.discard(3)
        n_proof = PruningQueue.from_pending(n_order, [3., 3., 3., 0., 3., 1.01])
        assert n_proof.floor() == 1.01
        assert n_proof.pop(n_proof.floor(), 100.) == (0, 1, 0)
        n_proof.push(1.0, 3., 1, (1, 1, 0))
        assert [n_proof.pop(n_proof.floor(), 100.) for _ in range(4)] == [
            (0, 4, 0), (1, 0, 0), (1, 2, 0), (1, 1, 0),
        ]
        assert n_proof.pop(n_proof.floor(), 100.) == (0, 5, 0)
        assert not n_proof


def test_lazy_activation_shared_cap_and_build_deadline(monkeypatch):
    """A cutoff skips setup when capped; a deadline during setup retains the original frontier."""
    from freespace_sim.planner.zeta.completion import CompletionBounds

    cfg = _cfg(max_ground_delay_s=8., max_detour_factor=2.)
    fg, params = _graph(cfg, dest=(2, 0), overrun=1)
    rows = network_mod.RowIndex()
    opts = ZetaOptions(backend="compiled", compiled_loop=True, arrival_pruning="lazy",
                       arrival_pruning_after=1,
                       max_expansions=1, lazy_successors=True, turn_below_90=True)
    columns = _exhaustive_anyangle_columns(fg, cfg, params, rows, 480., opts)
    universe = sorted({r for c in columns for r in c.claims})
    prices = {r:(-0.25 if i % 19 == 0 else 1.25 if i % 5 == 0 else .5)
              for i,r in enumerate(universe)}
    optimum = max(params.M - c.delay_s - math.fsum(prices[r] for r in c.claims) for c in columns)
    clock = time.perf_counter
    expired = False
    deadline = clock() + 30.
    monkeypatch.setattr(time, "perf_counter", lambda: deadline + 1 if expired else clock())
    prepare = CompletionBounds.build
    attempts = []

    def prepare_once(*args):
        """Advance the controlled clock just after an actual priced table becomes available."""
        nonlocal expired
        attempts.append(True)
        table = prepare(*args)
        assert table.table_states > 0
        expired = True
        return table

    monkeypatch.setattr(CompletionBounds, "build", staticmethod(prepare_once))
    before = price_zeta(ZetaGraph(fg, cfg, rows, opts), prices, 0., params, deadline=deadline)
    assert before.reason == "search_cap" and not before.complete
    assert before.expanded == 1 and not attempts and before.upper_bound >= optimum - 1e-8
    after = price_zeta(ZetaGraph(fg, cfg, rows, replace(opts,max_expansions=None)),
                       prices, 0., params, deadline=deadline)
    assert after.reason == "deadline" and not after.complete
    assert attempts == [True] and after.expanded == before.expanded and after.generated == before.generated
    assert after.upper_bound == before.upper_bound and after.upper_bound >= optimum - 1e-8


def _cfg(**overrides) -> SimConfig:
    values = {
        "planner": "colgen",
        "flight_levels_m": (100.0,),
        "airspace_ceiling_m": 125.0,
        "region_size_m": (20_000.0, 20_000.0),
        "terminal_airspace_always_active": True,
        "max_ground_delay_s": 48.0,
        "max_detour_factor": 10.0,
    }
    values.update(overrides)
    return SimConfig(**values)


def _point(cell, cfg):
    x, y = hg.hex_center(*cell, hg.circumradius(cfg))
    return vec(x, y, cfg.ground_level_m)


@pytest.mark.parametrize("backend,native,traversal", [
    ("reference", False, "best_first"), ("compiled", False, "best_first"),
    ("compiled", True, "best_first"), ("compiled", True, "forward_dp"),
])
@pytest.mark.parametrize("snap", [False, True])
def test_gain_stop_keeps_full_price_bound_and_exact_search(
    backend: str, native: bool, traversal: str, snap: bool,
) -> None:
    """A strict gain threshold may leave work open, including withheld signed prices."""
    if backend == "compiled":
        pytest.importorskip("numba")
    if native:
        pytest.importorskip("Cython")
    cfg = _cfg(max_ground_delay_s=0.0)
    fg, params = _graph(cfg, dest=(2, 0), overrun=1)
    rows = network_mod.RowIndex()
    opts = ZetaOptions(backend=backend, compiled_loop=native, traversal=traversal,
                       forward_cruise=True, connection_mode="hex12", early_return=True,
                       price_snap=snap)
    graph = ZetaGraph(fg, cfg, rows, opts)
    seed = graph.seed_columns(params)[0]
    prices = {row: 1.0 for row in seed.claims if row[1:3] == fg.dest_cell}
    assert prices
    credit = min(seed.claims - prices.keys())
    prices[credit] = -5e-5
    pi_f = params.M - 0.0005
    routes = _exhaustive_anyangle_columns(fg, cfg, params, rows, opts.connection_radius_m, opts)
    optimum = max(params.M - pi_f - c.delay_s - math.fsum(prices.get(r, 0) for r in c.claims)
                  for c in routes)

    bounded = price_zeta(graph, prices, pi_f, params, known_columns=(seed,))
    assert bounded.reason == "gain_bound" and not bounded.complete
    assert params.epsilon < bounded.upper_bound < params.zeta_pricing_gain_stop
    assert bounded.upper_bound >= optimum
    assert bounded.expanded == 0
    assert bounded.snapped_negative_mass == (-5e-5 if snap else 0.0)

    # Equality must explore the next prefix. Switching off the rule must keep the
    # stricter pricing verdict, and asking for the exact optimum must bypass the rule.
    equal = price_zeta(graph, prices, pi_f, replace(params, zeta_pricing_gain_stop=bounded.upper_bound),
                       known_columns=(seed,))
    assert equal.expanded > bounded.expanded
    exact = price_zeta(ZetaGraph(fg, cfg, rows, replace(opts, early_return=False)), prices, pi_f,
                       params, known_columns=(seed,))
    assert exact.reduced_cost == pytest.approx(optimum, abs=1e-8)
    strict = price_zeta(graph, prices, pi_f, replace(params, zeta_pricing_gain_stop=0.0),
                        known_columns=(seed,))
    assert strict.complete and strict.upper_bound <= params.epsilon

    # An already discovered new route above the master's epsilon is still offered.
    offer = price_zeta(graph, {}, pi_f, params)
    assert offer.column is not None and params.epsilon < offer.reduced_cost < params.zeta_pricing_gain_stop
    assert offer.reason in ("optimal", "improving_column")


def _graph(cfg, origin=(0, 0), dest=(4, -1), overrun=4, flight_id=1, **kw):
    params = ColGenParams(solver="highs", max_air_overrun_hops=overrun, **kw)
    request = FlightRequest(flight_id, _point(origin, cfg), _point(dest, cfg), 0.0, 0.0)
    return build_flight_graph(request, cfg, (), params), params


@pytest.fixture
def queued_landing_case() -> tuple[ZetaGraph, ColGenParams, list[Column], dict[RowKey, float]]:
    """Enumerate a small graph where waiting four seconds at departure earns more."""
    pytest.importorskip("numba")
    pytest.importorskip("Cython")
    cfg = _cfg(max_ground_delay_s=8.0, max_detour_factor=2.0)
    fg, params = _graph(cfg, dest=(2, 0), overrun=1)
    rows = network_mod.RowIndex()
    options = ZetaOptions(
        backend="compiled", compiled_loop=True, native_state_index=True, hub_distance=True,
        forward_cruise=True, connection_mode="hex12", lazy_successors=True, early_return=True,
        price_snap=True,
    )
    routes = _exhaustive_anyangle_columns(fg, cfg, params, rows, options.connection_radius_m, options)
    nominal = min(routes, key=lambda c: c.delay_s)
    landing = min(row for row in nominal.claims if row[1:3] == fg.dest_cell)
    return ZetaGraph(fg, cfg, rows, options), params, routes, {landing: 9.0, min(nominal.claims): -1e-5}


@pytest.mark.parametrize("lazy", [False, True], ids=["immediate-legs", "deferred-legs"])
def test_queued_destination_offers_a_legal_full_price_column_before_the_cap(queued_landing_case, lazy):
    """Price the first generated landing while other departures can still earn more."""
    graph, params, routes, prices = queued_landing_case
    graph.options = options = replace(graph.options, lazy_successors=lazy)
    nominal = min(routes, key=lambda c: c.delay_s)
    known = max(routes, key=lambda c: c.delay_s)
    pi_f = params.M - known.delay_s

    def gain(column: Column) -> float:
        """Reprice the independent enumeration's canonical reservations."""
        return params.M - pi_f - column.delay_s - math.fsum(prices.get(r, 0.0) for r in column.claims)

    optimum = max(map(gain, routes))
    ordinary = price_zeta(graph, prices, pi_f, params, known_columns=(known,))
    assert ordinary.reduced_cost == pytest.approx(optimum)
    assert ordinary.queued_destination_checks == ordinary.queued_destination_check_s == 0

    graph.options = replace(options, queue_destination_check=True, max_expansions=ordinary.expanded - 1)
    offer = price_zeta(graph, prices, pi_f, params, known_columns=(known,))
    assert offer.column == nominal and offer.reason == "improving_column" and not offer.complete
    assert offer.expanded < ordinary.expanded and (offer.successor_pops > 0) == lazy
    assert offer.queued_destination_checks == 1 and 0 < offer.queued_destination_check_s <= offer.wall_s
    assert offer.reduced_cost == pytest.approx(gain(offer.column), abs=1e-10)
    assert params.epsilon < offer.reduced_cost < optimum <= offer.upper_bound
    assert offer.snapped_negative_mass == -1e-5

    graph.options = replace(graph.options, queue_destination_check=False)
    capped = price_zeta(graph, prices, pi_f, params, known_columns=(known,))
    assert capped.reason == "search_cap" and not capped.complete and capped.upper_bound >= optimum

    # A supplied column can improve on the master but cannot qualify as a new discovery.
    graph.options = replace(options, queue_destination_check=True)
    duplicate = replace(nominal, delay_s=-100.0, claims=frozenset())
    fresh = price_zeta(graph, prices, pi_f, params, known_columns=(duplicate, known, duplicate))
    assert fresh.column in routes and fresh.column != nominal and fresh.reduced_cost > offer.reduced_cost

    # This endpoint reservation belongs to every legal landing, including the preloaded routes.
    blocked = max(row for row in nominal.claims if row[1:3] == graph.fg.dest_cell)
    assert all(blocked in c.claims for c in routes)
    blocked_result = price_zeta(graph, prices, pi_f, params, known_columns=(known,),
                                forbidden_rows=frozenset({blocked}))
    assert blocked_result.column is None and blocked_result.queued_destination_checks > 0
    graph.options = options
    control = price_zeta(graph, prices, pi_f, params, known_columns=(known,),
                         forbidden_rows=frozenset({blocked}))
    assert (blocked_result.complete, blocked_result.reason, blocked_result.expanded,
            blocked_result.generated, blocked_result.upper_bound) == (
                control.complete, control.reason, control.expanded, control.generated, control.upper_bound)

    graph.options = replace(options, queue_destination_check=True, early_return=False)
    exact = price_zeta(graph, prices, pi_f, params, known_columns=(known,))
    assert exact.complete and exact.reduced_cost == pytest.approx(optimum)
    assert exact.queued_destination_checks == 0


def test_queued_destination_worker_keeps_landing_pruning_out_of_queue_order(queued_landing_case) -> None:
    """The worker must certify with landing prices while keeping the distance discovery order."""
    from freespace_sim.planner.colgen.zeta_pool import ZetaPricingPool

    graph, params, routes, prices = queued_landing_case
    nominal = min(routes, key=lambda c: c.delay_s)
    landing_rows = sorted(row for row in nominal.claims if row[1:3] == graph.fg.dest_cell)
    prices[landing_rows[2]] = prices.pop(landing_rows[0])
    known = max(routes, key=lambda c: c.delay_s)
    pi_f = params.M - known.delay_s
    fid = graph.fg.request.flight_id
    graph.options = replace(graph.options, queue_destination_check=True, completion_bounds=("arrival",))
    reordered = price_zeta(graph, prices, pi_f, params, known_columns=(known,))
    assert reordered.column.departure_step > nominal.departure_step
    graph.options = replace(graph.options, arrival_pruning="eager")
    serial = price_zeta(graph, prices, pi_f, params, known_columns=(known,))
    assert serial.column == nominal and serial.bound_lookups > 0
    with ZetaPricingPool({fid: graph}, replace(params, n_pricing_workers=1)) as pool:
        sweep = pool.run_sweep(prices, {fid: pi_f}, {fid: (known,)})
    assert sweep.complete and sweep.failure is None
    ((returned_fid, worker),) = sweep.results
    assert returned_fid == fid and worker.queued_destination_checks > 0
    assert (worker.column, worker.reduced_cost, worker.upper_bound, worker.expanded, worker.generated,
            worker.reason, worker.queued_destination_checks, worker.bound_lookups) == (
                serial.column, serial.reduced_cost, serial.upper_bound, serial.expanded, serial.generated,
                serial.reason, serial.queued_destination_checks, serial.bound_lookups)
    assert sweep.flight_records[0]["queued_destination_check_s"] == worker.queued_destination_check_s > 0


@pytest.mark.parametrize("lazy", [False, True], ids=["immediate-legs", "deferred-legs"])
def test_queued_destination_honors_guard_and_deadline(queued_landing_case, monkeypatch, lazy) -> None:
    """A qualifying route still needs the driver's numerical guard and a live deadline."""
    from freespace_sim.planner.colgen.zeta import _route
    from freespace_sim.planner.zeta import SearchSettings, search

    graph, params, routes, prices = queued_landing_case
    graph.options = replace(graph.options, queue_destination_check=True, lazy_successors=lazy)
    known = max(routes, key=lambda c: c.delay_s)
    clock = time.perf_counter
    deadline = clock() + 60.0
    expired = False
    monkeypatch.setattr(time, "perf_counter", lambda: deadline + 1.0 if expired else clock())

    def guard(physical: float, _reservation: float) -> bool:
        """Reject the first improvement, then expire during the next acceptable check."""
        nonlocal expired
        expired = physical > 0.0
        return expired

    result = search(graph, prices, SearchSettings(cost_model(graph.cfg, params), params.epsilon,
                    known.delay_s, guard), known_routes=(_route(known),), deadline=deadline)
    assert expired and result.reason == "deadline" and not result.complete
    assert result.queued_destination_checks >= 2
    cheapest = min(c.delay_s + math.fsum(prices.get(r, 0) for r in c.claims) for c in routes)
    assert result.lower_bound <= cheapest


def _exhaustive_anyangle_columns(
    graph: network_mod.FlightGraph,
    cfg: SimConfig,
    params: ColGenParams,
    row_index: network_mod.RowIndex,
    radius: float,
    options: ZetaOptions = ZetaOptions(),
) -> list[Column]:
    """Enumerate every feasible walk independently of pricing's labels and bounds.

    Parameters
    ------------
    - graph (FlightGraph): declared waypoint, departure and terminal choices.
    - cfg (SimConfig): simulator rules used to rebuild every complete reservation.
    - params (ColGenParams): unchanged physical objective weights.
    - row_index (RowIndex): terminal capacity authority.
    - radius (float): maximum permitted waypoint connection length.
    - options (ZetaOptions): declared arrival timing, speed variation and connection domain.

    Return
    --------
    - output (list[Column]): all accepted complete walks with canonical costs and claims.
    """
    cells = tuple(graph.corridor_cells)
    points = {c: _point(c, cfg) for c in cells}
    model = cost_model(cfg, params)
    columns = []
    limit = graph.max_air_hops * cfg.nominal_speed_mps * cfg.dt_s
    restricted = {(1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1),
                  (2, -1), (1, -2), (-1, -1), (-2, 1), (-1, 2), (1, 1)}
    if options.connection_mode == "hex12_long":
        restricted |= {(-3, 1), (-3, 2), (-2, -1), (-2, 3), (-1, -2), (-1, 3),
                       (1, -3), (1, 2), (2, -3), (2, 1), (3, -2), (3, -1)}
    forward_graph = (ZetaGraph(graph, cfg, row_index, replace(options, connection_radius_m=radius))
                     if options.forward_cruise else None)

    protected = frozenset(w.terminal_id for w in graph.static_walls)
    origins = [(i, lane.cell) for i, lane in enumerate(graph.origin_lanes)
               if lane.cell in cells] if graph.origin_terminal else [(None, graph.origin_cell)]
    destinations = [(i, lane.cell) for i, lane in enumerate(graph.dest_lanes)
                    if lane.cell in cells] if graph.dest_terminal else [(None, graph.dest_cell)]

    def walk(path, length, origin_lane, dest_lane, goal):
        if path[-1] == goal and len(path) > 1:
            for dep in range(graph.base_step, graph.latest_departure_step + 1):
                column = Column(graph.request.flight_id, dep, 0, origin_lane, dest_lane, path, 0.0)
                intent = anyangle_to_intent(
                    column, graph.request, cfg, arrival_snap_s=options.arrival_snap_s,
                    speed_fraction=options.speed_fraction,
                )
                if intent.accepted and not any(volumes_conflict(v, w)
                                               for v in intent.volumes for w in graph.static_walls):
                    columns.append(replace(
                        column, delay_s=model.intent_cost(intent, cfg),
                        claims=reservation_claims(intent.volumes, cfg, row_index=row_index,
                                                  protected_terminal_ids=protected),
                    ))
        for target in (forward_graph.neighbors(path[-1]) if forward_graph is not None else cells):
            offset = target[0] - path[-1][0], target[1] - path[-1][1]
            if options.connection_mode != "full" and offset not in restricted:
                continue
            if options.turn_below_90 and len(path) > 1:
                # Independent physical check: a relative tolerance far above round-off
                # rejects exactly perpendicular continuations without trusting axial_dot.
                incoming = np.subtract(points[path[-1]], points[path[-2]])[:2]
                outgoing = np.subtract(points[target], points[path[-1]])[:2]
                if float(np.dot(incoming, outgoing)) <= 1e-9 * float(
                        np.linalg.norm(incoming) * np.linalg.norm(outgoing)):
                    continue
            distance = math.dist(points[path[-1]], points[target])
            remaining = math.dist(points[target], points[goal])
            if 0 < distance <= radius + 1e-8 and length + distance + remaining <= limit + 1e-7:
                walk(path + (target,), length + distance, origin_lane, dest_lane, goal)

    for origin_lane, start in origins:
        for dest_lane, goal in destinations:
            walk((start,), 0.0, origin_lane, dest_lane, goal)
    return columns


def _check_price_snap(
    fg: network_mod.FlightGraph,
    cfg: SimConfig,
    row_index: network_mod.RowIndex,
    params: ColGenParams,
    options: ZetaOptions,
    columns: list[Column],
    prices: dict[RowKey, float],
    forbidden: frozenset[RowKey] = frozenset(),
    pi_f: float = 0.0,
) -> None:
    """Withheld noise and negative prices keep full-price costs exact and certificates sound.

    Parameters
    ------------
    - fg (FlightGraph): declared flight domain.
    - cfg (SimConfig): simulator rules.
    - row_index (RowIndex): terminal capacity authority.
    - params (ColGenParams): objective and improvement epsilon.
    - options (ZetaOptions): search configuration; price_snap is switched on here.
    - columns (list[Column]): exhaustive canonical routes of the domain.
    - prices (dict[RowKey, float]): real signed prices; zero rows receive LP-like noise.
    - forbidden (frozenset[RowKey]): saturated rows.
    - pi_f (float): flight dual.

    Return
    --------
    - output (None): asserts exact reporting, sound and decided certificates.
    """
    # Isolate the uncertainty due to withheld prices from approximate pricing exits.
    params = replace(params, zeta_pricing_gain_stop=0)
    model = cost_model(cfg, params)
    eps = params.epsilon
    legal = [c for c in columns if c.claims.isdisjoint(forbidden)]
    assert legal
    universe = sorted({row for column in columns for row in column.claims})

    def exact_rc(column: Column, current: dict[RowKey, float], dual: float) -> float:
        """Reprice one route exactly as the column-generation driver does."""
        return model.reduced_cost(benefit=params.M, cost=column.delay_s, pi_f=dual,
                                  dual_cost=math.fsum(current.get(r, 0.0) for r in column.claims))

    def run(current: dict[RowKey, float], dual: float, **change) -> ZetaPricingResult:
        """Price with the snapped search, any option change and the frozen inputs."""
        graph = ZetaGraph(fg, cfg, row_index, replace(options, price_snap=True, **change))
        return price_zeta(graph, current, dual, params, forbidden_rows=forbidden)

    # Barrier-like noise (1e-10..3e-9) on every unpriced row and one tiny negative credit.
    noisy = {row: prices.get(row) or (index % 7 + 1) * 4e-10 for index, row in enumerate(universe)}
    noisy[universe[len(universe) // 2]] = -3e-10
    withheld = [value for value in noisy.values() if value < eps]
    expected = max(exact_rc(c, noisy, pi_f) for c in legal)
    for early in (False, True):
        result = run(noisy, pi_f, early_return=early)
        assert result.snapped_rows == len(withheld)
        assert result.snapped_negative_mass == math.fsum(v for v in withheld if v < 0.0)
        assert result.column is None or result.column in legal
        if result.column is not None:
            assert result.reduced_cost == pytest.approx(exact_rc(result.column, noisy, pi_f), abs=1e-9)
        assert result.upper_bound >= expected - 1e-9
        if result.complete and not early:
            # A finished search is loose by at most the withheld price mass.
            assert result.upper_bound <= expected + math.fsum(abs(v) for v in withheld) + 1e-6
        if result.reason == "improving_column":
            assert result.reduced_cost > eps
        if result.complete:
            assert (result.upper_bound <= eps or result.reduced_cost > eps
                    or result.upper_bound - result.reduced_cost <= 1e-7)
        for cap in (1, 3):
            limited = run(noisy, pi_f, early_return=early, max_expansions=cap)
            assert limited.upper_bound >= expected - 1e-9
            assert limited.expanded <= cap
    graph = ZetaGraph(fg, cfg, row_index, replace(options, price_snap=True))
    expired = price_zeta(graph, noisy, pi_f, params, forbidden_rows=forbidden,
                         deadline=time.perf_counter() - 1.0)
    assert not expired.complete and expired.reason == "deadline"
    assert expired.upper_bound >= expected - 1e-9
    # Without withheld rows the opt-in changes nothing.
    exact_only = {row: value for row, value in prices.items() if value >= eps}
    control = price_zeta(ZetaGraph(fg, cfg, row_index, options), exact_only, pi_f, params,
                         forbidden_rows=forbidden)
    same = run(exact_only, pi_f)
    assert same.snapped_rows == 0
    assert ((same.column, same.reduced_cost, same.upper_bound, same.reason, same.expanded)
            == (control.column, control.reduced_cost, control.upper_bound, control.reason,
                control.expanded))
    # Band case: every route's full reduced cost is at most epsilon, but withholding the
    # sub-epsilon prices lifts the best one above it; the search cannot decide either way.
    noise = 0.5 * eps
    band_prices = {row: noise for row in universe}
    lowest = min(c.delay_s + math.fsum(band_prices.get(r, 0.0) for r in c.claims) for c in legal)
    for margin, improving in ((-noise / 4, False), (noise / 4, True)):
        dual = params.M - lowest - (eps + margin)
        best = max(exact_rc(c, band_prices, dual) for c in legal)
        assert (best > eps) == improving
        for early in (False, True):
            band = run(band_prices, dual, early_return=early)
            assert band.upper_bound >= best - 1e-9
            if band.column is not None:
                assert band.reduced_cost == pytest.approx(exact_rc(band.column, band_prices, dual),
                                                          abs=1e-9)
            if band.reason == "improving_column" or (band.complete and band.upper_bound > eps):
                assert band.reduced_cost > eps
            if not improving:
                assert band.reduced_cost <= eps
                # Without the adapter's exact guard, the shared search alone must still
                # judge an early exit under the full prices.
                from freespace_sim.planner.zeta import SearchSettings, search

                direct = search(ZetaGraph(fg, cfg, row_index, replace(
                    options, price_snap=True, early_return=early)), band_prices,
                    SearchSettings(model=model, epsilon=eps, target_cost=params.M - dual),
                    forbidden_rows=forbidden)
                assert direct.reason != "improving_column" and not direct.complete
                assert params.M - dual - direct.priced_cost <= eps
                # A guarded history merge may already have declined the certificate.
                assert not band.complete
                assert band.reason in ("snap_uncertainty", "merge_uncertainty")


def _check_target_cutoff(
    fg: network_mod.FlightGraph,
    cfg: SimConfig,
    row_index: network_mod.RowIndex,
    params: ColGenParams,
    options: ZetaOptions,
    columns: list[Column],
    prices: dict[RowKey, float],
    forbidden: frozenset[RowKey] = frozenset(),
    pi_f: float = 0.0,
) -> None:
    """Pruning at the pricing target keeps the improvement verdict and never adds work.

    The flight dual is moved so the exhaustive optimum is clearly improving, inside the
    epsilon band, or clearly not improving. The price_snap arm uses LP-like noise and small
    negative prices (withheld, above epsilon in total): its snapped-space target must allow
    for that credit, or exhausting below it cannot certify ``no_improvement``.

    Parameters
    ------------
    - fg (FlightGraph): declared flight domain.
    - cfg (SimConfig): simulator rules.
    - row_index (RowIndex): terminal capacity authority.
    - params (ColGenParams): objective and improvement epsilon.
    - options (ZetaOptions): search configuration; early return and the cut are set here.
    - columns (list[Column]): exhaustive canonical routes of the domain.
    - prices (dict[RowKey, float]): signed reservation prices.
    - forbidden (frozenset[RowKey]): saturated rows.
    - pi_f (float): reference flight dual.

    Return
    --------
    - output (None): asserts decided verdicts, sound bounds and no extra expansions.
    """
    # Both arms must decide improvement at the master's epsilon.
    params = replace(params, zeta_pricing_gain_stop=0)
    model = cost_model(cfg, params)
    eps = params.epsilon
    legal = [c for c in columns if c.claims.isdisjoint(forbidden)]
    assert legal
    universe = sorted({row for column in columns for row in column.claims})
    noisy = {row: (-2e-6 if prices.get(row, 0.0) < 0.0 else prices.get(row) or (i % 7 + 1) * 4e-10)
             for i, row in enumerate(universe)}

    for snap, current in ((False, prices), (True, noisy)):
        def exact_rc(column: Column, dual: float) -> float:
            """Reprice one route exactly as the column-generation driver does."""
            return model.reduced_cost(
                benefit=params.M, cost=column.delay_s, pi_f=dual,
                dual_cost=math.fsum(current.get(r, 0.0) for r in column.claims))

        optimum = max(exact_rc(c, pi_f) for c in legal)
        for shift in (-1.0, -0.5 * eps, 1e-3):
            # The optimum's reduced cost becomes -shift.
            dual = pi_f + optimum + shift
            best = max(exact_rc(c, dual) for c in legal)
            plain, cut = (
                price_zeta(ZetaGraph(fg, cfg, row_index, replace(
                    options, early_return=True, price_snap=snap, target_cutoff=flag)),
                    current, dual, params, forbidden_rows=forbidden)
                for flag in (False, True)
            )
            assert cut.expanded <= plain.expanded
            assert cut.upper_bound >= best - 1e-9
            if cut.column is not None:
                assert cut.column in legal
                assert cut.reduced_cost == pytest.approx(exact_rc(cut.column, dual), abs=1e-9)
            if best > eps:
                # An improving incumbent may already be proven optimal when it is found.
                assert cut.reason in ("improving_column", "optimal") and cut.reduced_cost > eps
                continue
            assert cut.reason != "improving_column"
            assert not cut.complete or cut.upper_bound <= eps
            if shift > 0:
                assert cut.complete and cut.reason == "no_improvement"


def _check_anyangle_completion_bounds(
    graph: ZetaGraph, columns: list[Column], prices: dict[RowKey, float], params: ColGenParams,
) -> dict[str, float]:
    """Check every component's floor against actual complete routes at every prefix.

    Parameters
    ------------
    - graph (ZetaGraph): finite route universe and enabled completion relaxations.
    - columns (list[Column]): independently enumerated canonical feasible routes.
    - prices (dict[RowKey, float]): current signed prices, including overlapping rows.
    - params (ColGenParams): unchanged objective and pricing tolerance.

    Return
    --------
    - output (dict[str, float]): strongest additional component floor beyond sunk prices.
    """
    from freespace_sim.planner.zeta.completion import CompletionBounds
    from freespace_sim.planner.zeta.completion_geometry import geometry
    from freespace_sim.planner.zeta.geometry import volume_spatial_cells
    from freespace_sim.planner.zeta.timing import edge_end_times
    from freespace_sim.volumes import Volume4D

    cfg, model = graph.cfg, cost_model(graph.cfg, params)
    from freespace_sim.planner.zeta.lattice_bound import LatticeDistanceBound
    lattice = (LatticeDistanceBound.build(graph, model, prices)
               if graph.options.lattice_distance_bound else None)
    bounds = CompletionBounds.build(graph, prices, model)
    assert set(bounds.names) == set(graph.options.completion_bounds)
    # The compiled id path must reproduce every interpreted floor bit for bit.
    table_rows = tuple(sorted(prices, key=repr))
    table_ids = {row: index for index, row in enumerate(table_rows)}
    bounds.bind(table_rows)
    relaxed_cells, outgoing = geometry(graph, prices)
    relaxed_ids = {cell: index for index, cell in enumerate(relaxed_cells)}
    relaxed_edges = {(source, edge.target): edge for source, group in enumerate(outgoing)
                     for edge in group}
    negative = math.fsum(price for price in prices.values() if price < 0.0)
    strongest = dict.fromkeys(bounds.names, -math.inf)
    for column in columns:
        lane = next(steps for index, _cell, steps in graph.origins
                    if index == column.origin_lane_idx)
        stamp = (column.departure_step + graph.fg.takeoff_steps[0] + lane) * cfg.dt_s
        ground = model.ground_weight * ((column.departure_step - graph.fg.base_step) * cfg.dt_s)
        paid = {row for row in graph.rows(graph.endpoint(True, column.departure_step * cfg.dt_s))
                if row in prices}
        positive = math.fsum(prices[row] for row in paid if prices[row] > 0.0)
        length = 0.0
        goal = column.cell_path[-1]
        fold = graph.fold_length(column.origin_lane_idx, column.dest_lane_idx)
        actual = column.delay_s + math.fsum(prices.get(row, 0.0) for row in column.claims)
        cruise = math.fsum(part.length
                          for i, (first, last) in enumerate(zip(column.cell_path, column.cell_path[1:]))
                          for part in graph.parts(first, last, i == 0, i + 2 == len(column.cell_path)))
        for index, cell in enumerate(column.cell_path):
            if index:
                parts = graph.parts(column.cell_path[index - 1], cell, index == 1,
                                    index == len(column.cell_path) - 1)
                assert parts is not None
                relaxed = relaxed_edges[relaxed_ids[column.cell_path[index - 1]], relaxed_ids[cell]]
                assert relaxed.lengths == tuple(part.length for part in parts)
                assert relaxed.durations == tuple(part.duration for part in parts)
                assert all(covered <= volume_spatial_cells(part.shape, cfg)
                           for covered, part in zip(relaxed.covered, parts, strict=True))
                ends = edge_end_times(stamp, tuple(part.duration for part in parts),
                                      graph.options.arrival_snap_s, graph.options.speed_fraction)
                rows = set()
                for part, end in zip(parts, ends, strict=True):
                    rows.update(graph.rows(Volume4D(part.shape, stamp - cfg.time_buffer_s,
                                                    end + cfg.time_buffer_s, part.terminal_id)))
                    stamp = end
                    length += part.length
                fresh = {row for row in rows if row in prices} - paid
                positive += math.fsum(prices[row] for row in fresh if prices[row] > 0.0)
                paid |= fresh
            live = {row for row in paid
                    if (row.step + 1) * cfg.dt_s > stamp - max(0.0, cfg.time_buffer_s)}
            if lattice is not None:
                remaining = lattice.remaining(cell, goal)
                assert length + remaining <= cruise + 1e-7
                physical = ground
                if fold is not None and graph.reference > 1e-9:
                    physical += model.air_weight * max(0.0, length + remaining + fold
                                                       - graph.reference) / cfg.nominal_speed_mps
                assert physical <= column.delay_s + 1e-9
                assert physical + positive + negative <= actual + 1e-9
            for retained in (paid, live):
                ids = np.asarray(sorted(table_ids[row] for row in retained), dtype=np.int64)
                terminal = index == len(column.cell_path) - 1
                for name, bound in zip(bounds.names, bounds.components, strict=True):
                    value = bound.floor(cell, goal, stamp, length, positive, ground,
                                        negative, fold, retained, terminal=terminal)
                    assert value <= actual + 1e-9, (name, column, index, value, actual)
                    strongest[name] = max(strongest[name], value - ground - positive - negative)
                    if hasattr(bound, "floor_ids"):
                        compiled = bound.floor_ids(cell, goal, stamp, length, positive, ground,
                                                   negative, fold, ids, terminal)
                        assert compiled == value, (name, compiled, value)
                assert bounds.floor_ids(cell, goal, stamp, length, positive, ground, negative,
                                        fold, ids, terminal) == bounds.floor(
                    cell, goal, stamp, length, positive, ground, negative, fold, retained,
                    terminal)
            # Paid destination rows exercise the compiled discount (a prefix rarely holds one).
            for bound in bounds.components:
                destination = getattr(bound, "_slices", {})
                if destination and index + 1 < len(column.cell_path):
                    extra = set(paid) | set(destination)
                    extra_ids = np.asarray(sorted(table_ids[row] for row in extra), dtype=np.int64)
                    assert bound.floor_ids(cell, goal, stamp, length, positive, ground, negative,
                                           fold, extra_ids) == bound.floor(
                        cell, goal, stamp, length, positive, ground, negative, fold, extra)
    # Random partial paid sets and clocks one ulp either side of a bin edge stress the
    # compiled discount clipping and binning beyond the states real prefixes reach.
    from freespace_sim.planner.zeta.arrival_bound import _ulp

    rng = np.random.default_rng(7)
    for bound in bounds.components:
        if not hasattr(bound, "floor_ids"):
            continue
        static, destination = bound._geometry, sorted(bound._slices, key=repr)
        for _ in range(200):
            column = columns[int(rng.integers(len(columns)))]
            cell = column.cell_path[int(rng.integers(max(1, len(column.cell_path) - 1)))]
            edge = (static.first_bin + int(rng.integers(len(static.starts)))) * static.delta
            stamp = float(np.nextafter(edge, -np.inf if rng.random() < 0.5 else np.inf))
            subset = ({row for row in table_rows if rng.random() < 0.2}
                      | {row for row in destination if rng.random() < 0.5})
            ids = np.asarray(sorted(table_ids[row] for row in subset), dtype=np.int64)
            state = (cell, column.cell_path[-1], stamp, float(rng.uniform(0.0, graph.max_length)),
                     float(rng.uniform(0.0, 5.0)), float(rng.uniform(0.0, 3.0)), negative,
                     graph.fold_length(column.origin_lane_idx, column.dest_lane_idx))
            assert bound.floor_ids(*state, ids) == bound.floor(*state, subset), state
    for value in (0.0, 5e-324, 2.2250738585072014e-308, 1.0, float(np.finfo(np.float64).max)):
        assert _ulp(value) == math.ulp(value)
    with pytest.raises(RuntimeError, match="bind"):
        CompletionBounds.build(graph, prices, model).floor_ids(
            graph.origins[0][1], columns[0].cell_path[-1], 0.0, 0.0, 0.0, 0.0, negative, None,
            np.zeros(0, dtype=np.int64))
    expired = CompletionBounds.build(graph, prices, model, deadline=time.perf_counter() - 1.0)
    assert not expired.components
    return strongest


def _without_anyangle_cache_metrics(result: ZetaPricingResult) -> ZetaPricingResult:
    """Compare answers and search work while allowing reuse and elapsed-time counters to differ."""
    counters = {field.name: 0 for field in fields(result)
                if field.name in {"wall_s", "bound_build_s", "incumbent_setup_s", "topology_setup_s"}
                or field.name.startswith(("shared_leg_cache_", "shared_footprint_cache_",
                                          "persistent_timing_cache_"))}
    return replace(result, **counters)


def _anyangle_history_type(compiled_history: bool) -> type:
    """Select the real helper used by interpreted or native history comparisons."""
    if not compiled_history:
        return PriceHistory
    pytest.importorskip("Cython")
    import sys

    from freespace_sim.planner.zeta.native import prepare_compiled_loop

    name, _binary = prepare_compiled_loop()
    return sys.modules[name].PriceHistory


@pytest.mark.parametrize("values", [
    [1e17, 10.0, -1e17], [1e200, 10.0, -1e200],
    [1e17, *([1.0] * 64), -1e17],
    [math.ulp(0.0), -math.ulp(0.0), math.ulp(0.0)],
    [1e308, 1e308, -1e308, -1e308, 10.0], [],
])
def test_anyangle_price_floor_covers_partial_signed_unions(values: list[float]) -> None:
    """Prefix bounds cover complete unions across cancellation, subnormals and overflow."""
    from freespace_sim.planner.zeta.price_floor import prepare_price_floor, price_floor

    negative, error = prepare_price_floor(values)
    for ordered in (values, list(reversed(values)), sorted(values, key=abs)):
        for batch_size in (1, 3, len(values) or 1):
            positive = 0.0
            for end in range(0, len(ordered) + batch_size, batch_size):
                if end:
                    try:
                        positive += math.fsum(max(value, 0.0)
                                              for value in ordered[end - batch_size:end])
                    except OverflowError:
                        positive = math.inf
                prefix = ordered[:end]
                suffix = ordered[end:]
                for future in ([], suffix, [value for value in suffix if value < 0.0]):
                    exact = sum(map(Fraction, prefix + future), Fraction(0))
                    try:
                        canonical_price = float(exact)
                    except OverflowError:
                        continue
                    for physical in (0.0, 0.25, 1e17):
                        assert price_floor(physical, positive, negative, error, 0.0) <= (
                            physical + canonical_price)


@pytest.mark.parametrize("backend,traversal,lazy,native,forward,mode", [
    ("reference", "best_first", False, False, True, "hex12"),
    ("reference", "best_first", True, False, True, "hex12"),
    ("compiled", "best_first", True, False, True, "hex12"),
    ("compiled", "forward_dp", False, False, True, "hex12"),
    ("compiled", "forward_dp", False, True, True, "hex12"),
    ("reference", "best_first", True, False, False, "full"),
    ("compiled", "best_first", True, True, False, "full"),
])
@pytest.mark.parametrize("magnitude", [1e17, 1e200])
def test_anyangle_cancelling_prices_preserve_improvements_and_certificates(
    backend: str, traversal: str, lazy: bool, native: bool,
    forward: bool, mode: str, magnitude: float,
) -> None:
    """A rounded positive subtotal must never hide a cheaper signed union or bless a cutoff."""
    if backend == "compiled":
        pytest.importorskip("numba")
    if native:
        pytest.importorskip("Cython")
    cfg = _cfg(max_ground_delay_s=0.0, max_detour_factor=4.0,
               corridor_width_m=10.0, hover_radius_m=5.0)
    fg, params = _graph(cfg, dest=(3, -1), overrun=2)
    fg = replace(fg, corridor_cells=frozenset({(0, 0), (1, 0), (1, -1), (2, -1), (3, -1)}))
    rows = network_mod.RowIndex()
    options = ZetaOptions(
        backend=backend, traversal=traversal, lazy_successors=lazy, compiled_loop=native,
        native_state_index=native, forward_cruise=forward, connection_mode=mode,
        expire_history=True, history_dominance=True, max_expansions=None, max_labels=None,
    )
    graph = ZetaGraph(fg, cfg, rows, options)
    columns = _exhaustive_anyangle_columns(fg, cfg, params, rows, 480.0, options)
    known = graph.canonical_column(
        Column(fg.request.flight_id, 0, 0, None, None, ((0, 0), (1, -1), (2, -1), (3, -1)), 0),
        cost_model(cfg, params),
    )
    assert known in columns
    prices = {RowKey.cell(0, 0, 0, 0): magnitude,
              RowKey.cell(0, 0, 0, 1): -magnitude, RowKey.cell(0, 0, 0, 2): 10.0}
    assert all(prices.keys() <= column.claims for column in columns)
    # Reuse the graph under changed prices, retaining canonical physical claims.
    for current in (prices, {row: 0.5 * value for row, value in prices.items()}):
        optimum = min(c.delay_s + math.fsum(current.get(r, 0.0) for r in c.claims)
                      for c in columns)
        pi_f = params.M - 12.0
        expected = params.M - pi_f - optimum
        exact = price_zeta(graph, current, pi_f, params, known_columns=[known])
        assert exact.complete and exact.reason == "optimal"
        assert exact.reduced_cost == pytest.approx(expected, abs=1e-9)
        assert exact.upper_bound >= expected - 1e-9
        assert exact.column in columns and exact.expanded > 0
        early_options = replace(options, early_return=True)
        early = price_zeta(ZetaGraph(fg, cfg, rows, early_options), current, pi_f, params,
                           known_columns=[known])
        assert early.column != known and early.reduced_cost > params.epsilon
        assert early.upper_bound >= expected - 1e-9
        proof = price_zeta(ZetaGraph(fg, cfg, rows, early_options), current,
                           params.M - optimum + 1.0, params, known_columns=[known])
        assert proof.complete and proof.upper_bound <= params.epsilon
        limited = price_zeta(ZetaGraph(fg, cfg, rows, replace(options, max_labels=1)),
                             current, pi_f, params, known_columns=[known])
        assert not limited.complete and limited.reason == "search_cap"
        assert limited.upper_bound >= expected - 1e-9
        expired = price_zeta(graph, current, pi_f, params, known_columns=[known],
                             deadline=time.perf_counter() - 1.0)
        assert not expired.complete and expired.reason == "deadline"
        assert expired.upper_bound >= expected - 1e-9


@pytest.mark.parametrize("objective", ["total_delay", "total_cost"])
@pytest.mark.parametrize("forbid", [False, True])
@pytest.mark.parametrize("merge", [False, True])
@pytest.mark.parametrize("terminal", ["customer", "origin", "both"])
@pytest.mark.parametrize("backend,lazy,prune_snap,compiled_loop,completion_bounds", [
    ("reference", False, False, False, ()), ("reference", True, False, False, ()),
    ("compiled", False, False, False, ()), ("compiled", True, False, False, ()),
    ("reference", True, True, False, ()), ("compiled", True, True, False, ()),
    ("compiled", False, False, True, ()), ("compiled", True, True, True, ()),
    ("reference", True, True, False, ("arrival",)),
    ("reference", True, True, False, ("resource",)),
    ("reference", True, True, False, ("selected",)),
    ("reference", True, True, False, ("crossing",)),
    ("reference", True, True, False, ("arrival", "resource", "selected", "crossing")),
    ("compiled", True, True, False, ("arrival", "resource", "selected", "crossing")),
    ("compiled-shared", True, True, True, ("arrival", "resource", "selected", "crossing")),
    ("reference-shared", True, True, False, ()),
    ("compiled-shared", True, True, True, ()),
    ("reference-strong", True, True, False, ()),
    ("compiled-strong", True, True, False, ()),
    ("compiled-strong", True, True, True, ()),
    ("compiled-strong-native-history", True, True, True, ()),
    ("reference-hex12", True, True, False, ()),
    ("compiled-strong-native-history-hex12_long", True, True, True, ()),
    ("reference-hex12-forward", True, True, False, ()),
    ("compiled-hex12-forward", True, True, False, ()),
    ("compiled-strong-native-history-hex12_long-forward", True, True, True, ()),
    ("reference-hex12-lattice", True, False, False, ()),
    ("compiled-radius240-lattice", True, True, False, ()),
    ("compiled-strong-native-history-hex12-forward-lattice", True, True, True, ()),
    ("reference-turn", False, False, False, ()),
    ("compiled-turn", True, False, False, ()),
    ("compiled-strong-native-history-turn", True, True, True, ()),
    ("reference-hex12-turn", True, True, False, ()),
    ("compiled-radius240-lattice-turn", True, True, False, ()),
    ("compiled-strong-native-history-hex12-forward-lattice-turn", True, True, True, ()),
    ("compiled-turn", True, True, False, ("arrival", "resource", "selected", "crossing")),
    ("reference-turn", True, True, False, ("arrival",)),
    ("compiled-turn", True, True, True, ("arrival",)),
    ("compiled-hex12-turn-prune-eager", True, True, False, ()),
    ("compiled-hex12-turn-prune-lazy", True, True, True, ()),
], ids=["reference-eager", "reference-lazy", "compiled-eager", "compiled-lazy",
        "reference-pruned-snapped", "compiled-pruned-snapped",
        "compiled-loop-eager", "compiled-loop-pruned-snapped", "arrival-bound",
        "resource-bound", "selected-bound", "crossing-bound", "all-bounds-reference",
        "all-bounds-compact", "all-bounds-native-shared", "reference-shared",
        "compiled-loop-shared", "reference-strong-history", "compact-strong-history",
        "native-strong-history", "compiled-history-helper", "hex12-reference",
        "hex12-long-native-history", "forward-hex12-reference", "forward-hex12-compact",
        "forward-hex12-long-native-history", "lattice-hex12-reference",
        "lattice-radius240-compact", "lattice-forward-hex12-native", "turn-reference-eager",
        "turn-compact-lazy", "turn-native-strong-history", "turn-hex12-reference",
        "turn-lattice-radius240-compact", "turn-lattice-forward-hex12-native",
        "turn-all-bounds-compact", "turn-arrival-reference", "turn-arrival-native",
        "arrival-prune-eager", "arrival-prune-lazy"])
def test_anyangle_exact_pricing_matches_exhaustive_physical_walks(
    objective, forbid, merge, terminal, backend, lazy, prune_snap, compiled_loop, completion_bounds,
):
    """Finite-domain certification must match full physical union pricing, including credits.

    Turn variants compare against an independent exhaustive walk over the restricted domain:
    every interior cruise waypoint deflects strictly below 90 degrees.
    """
    backend, _, arrival_pruning = backend.partition("-prune-")
    turn = backend.endswith("-turn")
    backend = backend.removesuffix("-turn")
    lattice_distance_bound = backend.endswith("-lattice")
    backend = backend.removesuffix("-lattice")
    radius = 240.0 if backend.endswith("-radius240") else 480.0
    backend = backend.removesuffix("-radius240")
    forward_cruise = backend.endswith("-forward")
    backend = backend.removesuffix("-forward")
    connection_mode = next((mode for mode in ("hex12", "hex12_long")
                            if backend.endswith("-" + mode)), "full")
    if connection_mode != "full":
        backend = backend.removesuffix("-" + connection_mode)
    compiled_history = backend.endswith("-native-history")
    backend = backend.removesuffix("-native-history")
    strong = backend.endswith("-strong")
    backend = backend.removesuffix("-strong")
    shared = backend.endswith("-shared")
    backend = backend.removesuffix("-shared")
    if backend == "compiled":
        pytest.importorskip("numba")
    if compiled_loop:
        pytest.importorskip("Cython")
    cfg = _cfg(max_ground_delay_s=8.0, max_detour_factor=2.0)
    fg, params = _graph(cfg, dest=(2, 0), overrun=1, objective=objective)
    row_index = network_mod.RowIndex()
    if terminal != "customer":
        hub_radius = 80.0 if strong or lattice_distance_bound else 90.0
        hub = Terminal("oracle-hub", capacity=2, radius=hub_radius)
        dest_hub = (Terminal("oracle-destination", capacity=1, radius=hub_radius)
                    if terminal == "both" else None)
        request = FlightRequest(1, _point((0, 0), cfg), _point((5 if dest_hub else 4, 0), cfg),
                                0.3, 0.3, origin_terminal=hub, dest_terminal=dest_hub)
        terms = [(request.origin, hub)] + ([(request.dest, dest_hub)] if dest_hub else [])
        fg = build_flight_graph(request, cfg, terms, params)
        # A declared tiny waypoint domain makes exhaustive comparison practical.
        fg = replace(fg, corridor_cells=frozenset({(1, 0), (2, 0), (3, 0), (3, -1), (4, 0)}),
                     max_air_hops=4)
        row_index.register_terminal(hub)
        if dest_hub:
            row_index.register_terminal(dest_hub)
    options = ZetaOptions(connection_radius_m=radius, merge_identical_states=merge,
                          backend=backend, lazy_successors=lazy, expire_history=prune_snap,
                          history_dominance=prune_snap, arrival_snap_s=float(prune_snap),
                          strong_history_dominance=strong,
                          compiled_loop=compiled_loop, compiled_history=compiled_history,
                          completion_bounds=completion_bounds,
                          leg_cache=shared, persistent_timing_cache=shared,
                          connection_mode=connection_mode, forward_cruise=forward_cruise,
                          hub_distance=bool(arrival_pruning),
                          arrival_pruning=arrival_pruning or "off", arrival_pruning_after=2,
                          lattice_distance_bound=lattice_distance_bound, turn_below_90=turn)
    graph = ZetaGraph(fg, cfg, row_index, options)
    columns = _exhaustive_anyangle_columns(fg, cfg, params, row_index, radius, options)
    if turn:
        free = _exhaustive_anyangle_columns(fg, cfg, params, row_index, radius,
                                            replace(options, turn_below_90=False))
        # The rule must bind here, including at least one exactly perpendicular turn.
        assert set(columns) < set(free)
        assert all(path_turns_valid(c.cell_path) for c in columns)
        assert any(axial_dot((b[0] - a[0], b[1] - a[1]), (c[0] - b[0], c[1] - b[1])) == 0
                   for column in free
                   for a, b, c in zip(column.cell_path, column.cell_path[1:], column.cell_path[2:]))
        assert all(graph.canonical_column(c, cost_model(cfg, params)) is None
                   for c in set(free) - set(columns))
    rows = sorted({r for c in columns for r in c.claims})
    rng = np.random.default_rng(54)
    prices = {r: float(rng.choice([-0.25, 0.0, 0.5, 3.0, 8.0])) for r in rows}
    if strong and backend == "reference" and merge and not forbid:
        model = cost_model(cfg, params)
        guard = HistoryGuard(graph, model, prices)
        guarded = 0
        for column in columns:
            margin = guard.margin(column.origin_lane_idx, column.dest_lane_idx)
            if margin is None:
                continue
            guarded += 1
            intent = graph.intent(column)
            flown = enroute_flown_m([point for point, _stamp in intent.centerline],
                                   fg.request.origin, fg.request.dest,
                                   fg.origin_terminal, fg.dest_terminal, cfg)
            accumulated = 0.0
            for index, (source, target) in enumerate(zip(column.cell_path, column.cell_path[1:])):
                for part in graph.parts(source, target, index == 0,
                                        index == len(column.cell_path) - 2):
                    accumulated += part.length
            estimate = accumulated + graph.fold_length(column.origin_lane_idx, column.dest_lane_idx)
            assert len(intent.centerline) - 1 <= guard.max_parts
            assert abs(flown - estimate) <= guard.length_error
            estimated_cost = model.evaluate(
                ground_s=intent.ground_delay_s,
                air_detour_s=max(0.0, estimate - graph.reference) / cfg.nominal_speed_mps,
            )
            assert abs(column.delay_s - estimated_cost) <= margin
        assert guarded > 0
    if (completion_bounds or lattice_distance_bound) and merge and not forbid and backend == "reference":
        _check_anyangle_completion_bounds(graph, columns, prices, params)
    seed = graph.seed_columns(params)[0]
    blockable = sorted(r for r in seed.claims if terminal == "customer" or r.kind == "term")
    forbidden = frozenset([blockable[0]]) if forbid else frozenset()
    legal = [c for c in columns if c.claims.isdisjoint(forbidden)]
    pi_f = 17.5
    scores = [params.M - pi_f - c.delay_s - math.fsum(prices[r] for r in c.claims)
              for c in legal]
    expected = max(scores, default=-math.inf)
    result = price_zeta(graph, prices, pi_f, params, forbidden_rows=forbidden)
    if lattice_distance_bound and terminal == "customer":
        assert result.lattice_bound_calls == 1
    assert result.complete
    assert result.reduced_cost == pytest.approx(expected, abs=1e-6)
    assert result.upper_bound >= expected - 1e-6
    assert result.upper_bound <= expected + 1e-6
    assert result.column is not None and result.column in legal
    if merge and objective == "total_cost":
        _check_price_snap(fg, cfg, row_index, params, options, columns, prices, forbidden, pi_f)
        _check_target_cutoff(fg, cfg, row_index, params, options, columns, prices, forbidden, pi_f)
    if terminal == "customer" and merge and not forbid and not lazy and not prune_snap:
        from freespace_sim.planner.zeta import SearchSettings, ZetaGraph as SharedGraph, search

        shared_graph = SharedGraph(fg, cfg, row_index, replace(options, early_return=True))
        for current in (prices, {row: -value for row, value in prices.items()}):
            direct = search(shared_graph, current, SearchSettings(model=cost_model(cfg, params)))
            optimum = min(c.delay_s + math.fsum(current.get(row, 0.0) for row in c.claims)
                          for c in legal)
            assert direct.complete and direct.reason == "optimal"
            assert direct.route is not None
            assert direct.priced_cost == pytest.approx(optimum, abs=1e-6)
            assert direct.lower_bound == pytest.approx(optimum, abs=1e-6)
            assert direct.priced_cost == pytest.approx(
                direct.route.physical_cost + math.fsum(current.get(row, 0.0)
                                                       for row in direct.route.claims))
    assert len(columns) > 3
    # With the turn rule, a twelve-link customer domain can legitimately lose every long
    # link (each diagonal detour to (2, 0) needs a 90-degree turn); the declared universe
    # must still contain them.
    assert any(hg.hex_distance(a, b) > 1 for c in (free if turn else columns)
               for a, b in zip(c.cell_path, c.cell_path[1:]))
    if (forward_cruise or lattice_distance_bound) and terminal == "customer" and merge and not forbid:
        changed_prices = {row: -price for row, price in prices.items()}
        changed_expected = max(params.M - pi_f - c.delay_s
                               - math.fsum(changed_prices[row] for row in c.claims) for c in legal)
        changed = price_zeta(graph, changed_prices, pi_f, params)
        assert changed.complete and changed.column in legal
        assert changed.reduced_cost == pytest.approx(changed_expected, abs=1e-6)
        assert changed.upper_bound == pytest.approx(changed_expected, abs=1e-6)

    early_options = replace(options, early_return=True)
    early_graph = ZetaGraph(fg, cfg, row_index, early_options)
    early = price_zeta(early_graph, prices, pi_f, params, forbidden_rows=forbidden)
    assert early.column in legal
    assert early.upper_bound >= expected - 1e-6
    assert early.reduced_cost <= expected + 1e-6
    if early.complete:
        assert early.reduced_cost == pytest.approx(expected, abs=1e-6)
    else:
        assert early.reason == "improving_column"
        assert early.reduced_cost > params.epsilon

    # Raw pool entries must be canonicalized before checking whether a route is new.
    raw_known = replace(result.column, delay_s=result.column.delay_s + 123.0,
                        claims=frozenset())
    duplicate = price_zeta(early_graph, prices, pi_f, params, known_columns=(raw_known,),
                           forbidden_rows=forbidden)
    assert duplicate.complete and duplicate.reason == "optimal"
    assert duplicate.reduced_cost == pytest.approx(expected, abs=1e-6)

    # A threshold certificate may stop before identifying the exact best route.
    priced_best = result.column.delay_s + math.fsum(prices[r] for r in result.column.claims)
    boundary_pi = params.M - priced_best - 0.25
    threshold = params.M - boundary_pi - priced_best
    assert 0.0 < threshold < 0.5
    boundary = price_zeta(early_graph, prices, boundary_pi, replace(params, epsilon=threshold),
                          forbidden_rows=forbidden)
    assert boundary.complete and boundary.reason in {"optimal", "no_improvement"}
    assert boundary.reduced_cost <= threshold + 1e-6
    assert boundary.upper_bound >= threshold - 1e-6
    if boundary.reason == "no_improvement":
        assert boundary.upper_bound <= threshold
    else:
        assert boundary.reduced_cost == pytest.approx(threshold, abs=1e-6)
    no_improvement = price_zeta(early_graph, prices, boundary_pi + 1.0, params,
                                forbidden_rows=forbidden)
    assert no_improvement.complete and no_improvement.reason in {"optimal", "no_improvement"}
    assert no_improvement.column in legal
    assert no_improvement.reduced_cost <= params.epsilon
    assert no_improvement.upper_bound >= threshold - 1.0 - 1e-6
    assert no_improvement.upper_bound <= params.epsilon
    if no_improvement.reason == "optimal":
        assert no_improvement.upper_bound == pytest.approx(threshold - 1.0, abs=1e-6)

    if objective == "total_delay" and terminal == "customer" and merge and not forbid:
        worst = max(legal, key=lambda column: column.delay_s
                    + math.fsum(prices[row] for row in column.claims))
        worst_value = worst.delay_s + math.fsum(prices[row] for row in worst.claims)
        assert worst_value > priced_best + 1e-6
        far_pi = params.M + 1_000_000.0
        proof_graph = ZetaGraph(fg, cfg, row_index, replace(early_options, max_expansions=1))
        proof = price_zeta(proof_graph, prices, far_pi, params, known_columns=(worst,))
        far_optimum = max(params.M - far_pi - column.delay_s
                          - math.fsum(prices[row] for row in column.claims) for column in legal)
        assert proof.complete and proof.reason == "no_improvement"
        assert proof.column == worst
        assert proof.reduced_cost < far_optimum - 1e-6
        assert far_optimum - 1e-6 <= proof.upper_bound <= params.epsilon
        assert proof.upper_bound < 0.0  # Preserve the actual certificate, not a zero placeholder.
        exact_capped = price_zeta(
            ZetaGraph(fg, cfg, row_index, replace(options, max_expansions=1)),
            prices, far_pi, params, known_columns=(worst,),
        )
        assert not exact_capped.complete and exact_capped.reason == "search_cap"

        for multiple in (0.5, 4.0):
            near_pi = params.M - priced_best - multiple * params.epsilon
            near_optimum = max(params.M - near_pi - column.delay_s
                               - math.fsum(prices[row] for row in column.claims) for column in legal)
            near = price_zeta(early_graph, prices, near_pi, replace(params, zeta_pricing_gain_stop=0),
                              known_columns=(worst,))
            assert near.column in legal
            assert near.upper_bound >= near_optimum - 1e-9
            if multiple < 1.0:
                assert 0.0 < near_optimum < params.epsilon
                assert near.complete and near.reason in {"optimal", "no_improvement"}
                assert near.upper_bound <= params.epsilon
            else:
                assert near_optimum > params.epsilon
                assert near.reason in {"optimal", "improving_column"}
                assert near.reduced_cost > params.epsilon

        one_departure = replace(fg, latest_departure_step=fg.base_step)
        threshold_graph = ZetaGraph(one_departure, cfg, row_index, early_options)
        threshold_seed = threshold_graph.seed_columns(params)[0]
        assert threshold_seed.delay_s == 0.0
        origin_rows = threshold_graph.rows(threshold_graph.endpoint(True, fg.base_step * cfg.dt_s))
        required_row = min(origin_rows)
        threshold_prices = {required_row: 9899.699999}
        threshold_pi = 100.3
        search_score = params.M - threshold_pi - threshold_prices[required_row]
        accepted_score = cost_model(cfg, params).reduced_cost(
            benefit=params.M, cost=0.0, dual_cost=threshold_prices[required_row], pi_f=threshold_pi,
        )
        assert accepted_score <= params.epsilon < search_score
        borderline = price_zeta(threshold_graph, threshold_prices, threshold_pi,
                                replace(params, zeta_pricing_gain_stop=0))
        assert borderline.complete and borderline.reason == "optimal"
        assert borderline.reduced_cost == search_score
        bounded = price_zeta(threshold_graph, threshold_prices, threshold_pi, params)
        assert bounded.reason in ("optimal", "gain_bound")
        assert bounded.complete == (bounded.reason == "optimal")
        assert search_score <= bounded.upper_bound < params.zeta_pricing_gain_stop

    # Limits within a sweep must include all unexamined continuations in the certificate.
    capped_runs = [(replace(options, max_expansions=cap), None) for cap in (1, 4, 16)]
    capped_runs += [(replace(options, max_labels=cap), None) for cap in (1, 4, 16)]
    capped_runs.append((options, time.perf_counter() - 1.0))
    for capped, deadline in capped_runs:
        limited = price_zeta(ZetaGraph(fg, cfg, row_index, capped), prices, pi_f, params,
                             forbidden_rows=forbidden, deadline=deadline)
        assert limited.upper_bound >= expected - 1e-6
        assert limited.reduced_cost <= expected + 1e-6
        if limited.complete:
            assert limited.reduced_cost == pytest.approx(expected, abs=1e-6)
            assert limited.upper_bound <= expected + 1e-6
        if capped.max_labels == 1 or deadline is not None:
            assert not limited.complete
        if limited.column is not None:
            assert limited.column in legal


def test_anyangle_shared_leg_cache_preserves_geometry_clocks_and_bounded_reuse(monkeypatch):
    """Shared entries preserve exact physical claims, request-specific walls and bounded retention."""
    from freespace_sim.planner.zeta import leg_cache as cache
    from freespace_sim.planner.colgen.windows import terminal_claim_steps
    from freespace_sim.planner.zeta.geometry import volume_spatial_cells
    from freespace_sim.planner.zeta.timing import edge_end_times

    cache.clear_caches()
    cfg = _cfg(corridor_width_m=10.0, hover_radius_m=5.0, max_ground_delay_s=0.0)
    fg, params = _graph(cfg, dest=(4, 0), overrun=2)
    graph = ZetaGraph(fg, cfg, network_mod.RowIndex(), ZetaOptions())
    source, target = (0, 0), (2, 1)
    a, b = graph.point(source), graph.point(target)
    expected = graph.parts(source, target, False, False)
    assert expected is not None
    saved = cache.get_leg(a, b, cfg)
    assert [(part.shape, part.duration, part.length) for part in saved] == [
        (part.shape, part.duration, part.length) for part in expected
    ]
    for part in saved:
        assert cache.get_footprint(part.shape, cfg) == volume_spatial_cells.__wrapped__(part.shape, cfg)
    assert cache.get_leg(a, b, cfg) == saved
    assert cache.stats()["leg_hits"] > 0
    wider = replace(cfg, corridor_width_m=cfg.corridor_width_m + 13.0)
    wider_fg, _ = _graph(wider, dest=(4, 0), overrun=2)
    wider_graph = ZetaGraph(wider_fg, wider, network_mod.RowIndex(), ZetaOptions())
    wider_expected = wider_graph.parts(source, target, False, False)
    wider_saved = cache.get_leg(a, b, wider)
    assert [part.shape for part in wider_saved] == [part.shape for part in wider_expected]
    assert wider_saved[0].shape != saved[0].shape
    slower = replace(cfg, nominal_speed_mps=cfg.nominal_speed_mps * .75)
    slow_parts = cache.get_leg(a, b, slower)
    assert all(part.duration == max(part.length / slower.nominal_speed_mps, 1e-3)
               for part in slow_parts)
    assert math.fsum(part.duration for part in slow_parts) > math.fsum(part.duration for part in saved)

    # Wall decisions belong to a flight even when the exact physical leg is shared.
    options = ZetaOptions(leg_cache=True)
    open_graph = ZetaGraph(fg, cfg, network_mod.RowIndex(), options)
    assert open_graph.parts((0, 0), (4, 0), False, False) is not None
    wall = Terminal("shared-cache-foreign-wall", capacity=1, radius=20.0)
    closed_fg = build_flight_graph(fg.request, cfg, ((_point((2, 0), cfg), wall),), params)
    closed_graph = ZetaGraph(closed_fg, cfg, network_mod.RowIndex(), options)
    assert closed_graph.parts((0, 0), (4, 0), False, False) is None
    assert ZetaGraph(fg, cfg, network_mod.RowIndex(), options).parts(
        (0, 0), (3, 0), False, False,
    ) is not None

    durations = tuple(part.duration for part in saved)
    for dt in (4.0, .7):
        for buffer in (0.0, math.nextafter(dt, math.inf)):
            clock_cfg = replace(cfg, dt_s=dt, time_buffer_s=buffer)
            for snap in (0.0, 1.0):
                for start in (0.0, math.nextafter(dt, -math.inf), dt,
                              math.nextafter(dt, math.inf), 10000.3):
                    ends, firsts, stops = cache.get_timing(start, durations, snap, .05, dt, buffer)
                    assert tuple(ends) == edge_end_times(start, durations, snap, .05)
                    stamp = start
                    for end, first, stop in zip(ends, firsts, stops, strict=True):
                        periods = terminal_claim_steps(stamp - buffer, float(end) + buffer, clock_cfg)
                        assert (first, stop) == (periods.start, periods.stop)
                        stamp = float(end)
                    assert all(not array.flags.writeable for array in (ends, firsts, stops))
                    repeated = cache.get_timing(start, durations, snap, .05, dt, buffer)
                    assert all(np.array_equal(first, second) for first, second in zip(
                        (ends, firsts, stops), repeated, strict=True,
                    ))
    assert cache.stats()["timing_hits"] > 0

    try:
        with monkeypatch.context() as small:
            small.setattr(cache, "GEOMETRY_CACHE_BYTES", 16384)
            small.setattr(cache, "TIMING_CACHE_BYTES", 16384)
            cache.clear_caches()
            first_leg = cache.get_leg(a, b, cfg)
            first_times = cache.get_timing(0.0, durations, 1.0, .05, cfg.dt_s, cfg.time_buffer_s)
            assert 0 < cache.stats()["geometry_bytes"] <= 16384
            assert 0 < cache.stats()["timing_bytes"] <= 16384
            for index in range(1, 65):
                shift = index * 1000.0
                shifted_a = (a[0] + shift, a[1], a[2])
                shifted_b = (b[0] + shift, b[1], b[2])
                cache.get_leg(shifted_a, shifted_b, cfg)
                cache.get_timing(float(index), durations, 1.0, .05, cfg.dt_s, cfg.time_buffer_s)
                assert cache.stats()["geometry_bytes"] <= 16384
                assert cache.stats()["timing_bytes"] <= 16384
            before = cache.stats()
            assert cache.get_leg(a, b, cfg) == first_leg
            rebuilt = cache.get_timing(0.0, durations, 1.0, .05, cfg.dt_s, cfg.time_buffer_s)
            assert all(np.array_equal(first, second) for first, second in zip(first_times, rebuilt, strict=True))
            assert cache.stats()["leg_misses"] == before["leg_misses"] + 1
            assert cache.stats()["timing_misses"] == before["timing_misses"] + 1
            small.setattr(cache, "GEOMETRY_CACHE_BYTES", 1)
            small.setattr(cache, "TIMING_CACHE_BYTES", 1)
            cache.clear_caches()
            assert cache.get_leg(a, b, cfg) == first_leg
            bypassed = cache.get_timing(0.0, durations, 1.0, .05, cfg.dt_s, cfg.time_buffer_s)
            assert all(np.array_equal(first, second) for first, second in zip(first_times, bypassed, strict=True))
            assert cache.stats()["geometry_bytes"] == cache.stats()["timing_bytes"] == 0
    finally:
        cache.clear_caches()


@pytest.mark.parametrize("backend,compiled_search,cache_bytes,compiled_loop", [
    ("reference", False, 0, False), ("compiled", False, 0, False),
    ("compiled", True, 0, False), ("compiled", True, 1, False),
    ("compiled", True, 2048, False), ("compiled", False, 16 * 1024 * 1024, False),
    ("compiled", True, 16 * 1024 * 1024, False),
    ("compiled", True, 16 * 1024 * 1024, True),
    ("compiled", True, 0, True),
    ("compiled", False, 16 * 1024 * 1024, True),
    ("reference-shared", False, 0, False),
    ("compiled-shared", True, 0, False),
    ("compiled-shared", True, 16 * 1024 * 1024, True),
    ("compiled-coverage", True, 16 * 1024 * 1024, True),
], ids=["reference", "legacy-compiled", "compiled-no-cache", "cache-bypass",
        "small-cache", "cache-without-compiled-search", "cached", "compiled-loop-cached",
        "compiled-loop-no-cache", "compiled-loop-python-scans", "reference-shared",
        "shared-without-local-cache", "compiled-loop-shared", "compiled-loop-coverage"])
@pytest.mark.parametrize("buffer", [0.0, math.nextafter(0.7, math.inf)])
@pytest.mark.parametrize("expire,dominance,snap,uncapped,completion_bounds", [
    (False, False, 0.0, False, ()), (True, False, 0.0, False, ()),
    (True, True, 1.0, False, ()), (True, True, 1.0, True, ()),
    (True, True, 0.0, True, ("arrival", "resource", "selected", "crossing")),
    (True, True, 1.0, True, ("arrival", "resource", "selected", "crossing")),
], ids=["full-history", "expiry", "expiry-dominance-snapped", "uncapped-pruned-snapped",
        "all-bounds-nominal", "all-bounds-snapped"])
def test_anyangle_pricing_reuses_geometry_with_new_prices_and_exact_clock_windows(
    backend, compiled_search, cache_bytes, compiled_loop, buffer, expire, dominance, snap, uncapped,
    completion_bounds, monkeypatch,
):
    """Search compilation and bounded caches must preserve new duals, blocks and exact clocks."""
    compiled_route_coverage = backend.endswith("-coverage")
    backend = backend.removesuffix("-coverage")
    shared = backend.endswith("-shared")
    backend = backend.removesuffix("-shared")
    if backend == "compiled":
        pytest.importorskip("numba")
    if compiled_loop:
        pytest.importorskip("Cython")
    cfg = _cfg(dt_s=0.7, time_buffer_s=buffer, corridor_width_m=10.0,
               hover_radius_m=5.0, max_ground_delay_s=2.1, max_detour_factor=2.0)
    fg, params = _graph(cfg, dest=(2, 0), overrun=1)
    row_index = network_mod.RowIndex()
    options = ZetaOptions(
        backend=backend, lazy_successors=True, connection_radius_m=4 * cfg.corridor_segment_len_m,
        expire_history=expire, history_dominance=dominance, arrival_snap_s=snap,
        compiled_search=compiled_search,
        timed_cache_bytes=cache_bytes, compiled_loop=compiled_loop, completion_bounds=completion_bounds,
        leg_cache=shared, persistent_timing_cache=shared,
        route_coverage_cache=compiled_route_coverage,
        compiled_route_coverage=compiled_route_coverage,
    )
    if uncapped:
        options = replace(options, max_expansions=None, max_labels=None)
    graph = ZetaGraph(fg, cfg, row_index, options)
    columns = _exhaustive_anyangle_columns(
        fg, cfg, params, row_index, graph.options.connection_radius_m, graph.options,
    )
    rows = sorted({row for column in columns for row in column.claims})
    varied = [row for row in rows if 0 < sum(row in c.claims for c in columns) < len(columns)]
    assert varied
    priced = varied[len(varied) // 2]
    newly_priced = next(row for row in varied if row != priced)
    previous = ()
    for prices, forbidden in [
        ({}, frozenset()),
        ({priced: 25.0}, frozenset()),
        ({priced: 25.0, newly_priced: -7.0}, frozenset()),
        ({priced: -25.0}, frozenset()),
        ({priced: 0.0}, frozenset({priced})),
        ({priced: -25.0}, frozenset(rows)),
        ({priced: -25.0}, frozenset()),
    ]:
        legal = [c for c in columns if c.claims.isdisjoint(forbidden)]
        expected = max((params.M - c.delay_s - math.fsum(prices.get(r, 0.0) for r in c.claims)
                        for c in legal), default=-math.inf)
        known_before = previous
        result = price_zeta(graph, prices, 0.0, params, known_columns=previous,
                            forbidden_rows=forbidden)
        assert 0 <= result.timed_cache_peak_bytes <= cache_bytes
        assert result.complete
        assert result.reduced_cost == pytest.approx(expected, abs=1e-6)
        assert result.upper_bound == pytest.approx(expected, abs=1e-6)
        if legal:
            assert result.column in legal
            assert result.column.claims == next(c.claims for c in legal if c == result.column)
            previous = (result.column,)
        else:
            assert result.column is None
        if shared:
            control = price_zeta(
                ZetaGraph(fg, cfg, row_index, replace(options, leg_cache=False,
                                                     persistent_timing_cache=False)),
                prices, 0.0, params, known_columns=known_before,
                forbidden_rows=forbidden,
            )
            assert _without_anyangle_cache_metrics(control) == _without_anyangle_cache_metrics(result)
            if control.column is not None:
                assert control.column.claims == result.column.claims
            other_id = fg.request.flight_id + 1000
            other_fg = replace(fg, request=replace(fg.request, flight_id=other_id))
            other = price_zeta(ZetaGraph(other_fg, cfg, row_index, options), prices, 0.0, params,
                               known_columns=tuple(replace(column, flight_id=other_id)
                                                   for column in known_before),
                               forbidden_rows=forbidden)
            if other.column is not None:
                other = replace(
                    other,
                    column=replace(other.column, flight_id=fg.request.flight_id),
                    extra_columns=tuple(
                        replace(c, flight_id=fg.request.flight_id) for c in other.extra_columns
                    ),
                    shifted_columns=tuple(
                        replace(c, flight_id=fg.request.flight_id) for c in other.shifted_columns
                    ),
                )
            assert _without_anyangle_cache_metrics(other) == _without_anyangle_cache_metrics(result)
            if other.column is not None:
                assert other.column in legal and other.column.claims == result.column.claims

    prices = {row: float(index % 5) + 0.25 for index, row in enumerate(rows)}
    expected = max(params.M - c.delay_s - math.fsum(prices[r] for r in c.claims)
                   for c in columns)
    if compiled_loop:
        from freespace_sim.planner.zeta import native as zeta_native

        def unexpected_build(*args, **kwargs):
            """An expired pricing call must not start or wait for a native build."""
            raise AssertionError("expired pricing attempted compilation")

        with monkeypatch.context() as cold:
            cold.setattr(zeta_native, "_LOADED", None)
            cold.setattr(zeta_native, "_run", unexpected_build)
            expired = price_zeta(graph, prices, 0.0, params, deadline=time.perf_counter() - 1.0)
        assert not expired.complete and expired.reason == "deadline"
        assert expired.upper_bound >= expected - 1e-6
    interrupted_after_work = False
    budgets = (2, 8, 32, *range(128, 1025, 16)) if completion_bounds else (2, 8, 32, 128)
    for budget in budgets:
        ticks = iter(range(100, 10000))
        with monkeypatch.context() as clock:
            clock.setattr(time, "perf_counter", lambda: float(next(ticks)))
            result = price_zeta(graph, prices, 0.0, params, deadline=100.0 + budget)
        assert 0 <= result.timed_cache_peak_bytes <= cache_bytes
        assert result.upper_bound >= expected - 1e-6
        assert result.reduced_cost <= expected + 1e-6
        if result.complete:
            assert result.reduced_cost == pytest.approx(expected, abs=1e-6)
        else:
            assert result.reason == "deadline"
            interrupted_after_work |= result.expanded > 0
        if result.column is not None:
            assert result.column in columns
        if interrupted_after_work and result.complete:
            break
    assert interrupted_after_work

    if compiled_loop and buffer == 0.0 and not any((expire, dominance, snap, uncapped)):
        import gc
        import weakref

        enabled = gc.isenabled()
        gc.disable()
        try:
            transient = ZetaGraph(fg, cfg, row_index, options)
            reference = weakref.ref(transient)
            price_zeta(transient, prices, 0.0, params)
            del transient
            # Completed calls must release their graph and search arenas between LP rounds.
            assert reference() is None
        finally:
            if enabled:
                gc.enable()


@pytest.mark.parametrize("backend,compiled_loop,compiled_history", [
    ("reference", False, False), ("compiled", False, False),
    ("compiled", True, False), ("compiled", True, True),
    ("compiled-lattice", True, True), ("compiled-indexed", True, True),
    ("compiled-indexed", True, False),
], ids=["reference", "compiled", "compiled-loop", "compiled-history-helper", "lattice-native",
        "native-state-index", "native-index-python-history"])
@pytest.mark.parametrize("snap", [0.0, 1.0], ids=["nominal", "snapped"])
@pytest.mark.parametrize("history_mode", ["exact", "strong", "strong-skips", "merge"])
def test_anyangle_history_pruning_preserves_signed_union_optimum_and_frontier(
    backend: str, compiled_loop: bool, compiled_history: bool, snap: float, history_mode: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Discarding distinct paid histories must preserve exact answers and interrupted bounds."""
    native_state_index = backend.endswith("-indexed")
    lattice_distance_bound = backend.endswith("-lattice")
    backend = backend.removesuffix("-lattice").removesuffix("-indexed")
    strong = history_mode != "exact"
    group_skips = history_mode in {"strong-skips", "merge"}
    merge_equivalent = history_mode == "merge"
    if backend == "compiled":
        pytest.importorskip("numba")
    if compiled_loop:
        pytest.importorskip("Cython")
    cfg = _cfg(max_ground_delay_s=0.0, max_detour_factor=4.0,
               corridor_width_m=10.0, hover_radius_m=5.0)
    fg, params = _graph(cfg, dest=(2, 0), overrun=3)
    fg = replace(fg, corridor_cells=frozenset({(0, 0), (0, 1), (1, -1), (1, 0), (2, 0)}),
                 max_air_hops=5)
    row_index = network_mod.RowIndex()
    options = ZetaOptions(connection_radius_m=240.0, backend=backend, lazy_successors=True,
                          arrival_snap_s=snap, compiled_loop=compiled_loop,
                          compiled_history=compiled_history,
                          lattice_distance_bound=lattice_distance_bound,
                          native_state_index=native_state_index)
    columns = _exhaustive_anyangle_columns(fg, cfg, params, row_index, 240.0, options)
    assert any(len(set(c.cell_path)) < len(c.cell_path) for c in columns)
    assert any(hg.hex_distance(a, b) > 1 for c in columns
               for a, b in zip(c.cell_path, c.cell_path[1:]))
    rows = sorted({row for column in columns for row in column.claims})
    rng = np.random.default_rng(3)
    prices = {row: float(rng.choice([-20.0, -2.5, 5.0, 30.0])) for row in rows}
    history_type = _anyangle_history_type(compiled_history)
    large_retired_charges = []
    if compiled_loop:
        # An unreachable tiny price expands the exact common scale without changing any route.
        unused_row = RowKey.cell(10_000, 10_000, 0, 0)
        assert unused_row not in rows
        prices[unused_row] = 1e-200
        accept_with_exact_charge = history_type.accept

        def observe_exact_charge(history, key, paid, retired, identifier, **kwargs):
            """Check that compiled enqueue passes arbitrary-size signed charges unchanged."""
            if abs(retired).bit_length() > 64:
                large_retired_charges.append(retired)
            return accept_with_exact_charge(history, key, paid, retired, identifier, **kwargs)

        monkeypatch.setattr(history_type, "accept", observe_exact_charge)
    expected = max(params.M - c.delay_s - math.fsum(prices[r] for r in c.claims)
                   for c in columns)
    early = price_zeta(
        ZetaGraph(fg, cfg, row_index, replace(options, early_return=True)), prices, 0.0, params,
    )
    assert early.reason == "improving_column" and not early.complete
    assert early.column in columns
    assert params.epsilon < early.reduced_cost < expected - 1e-6
    assert early.upper_bound >= expected - 1e-6

    # These prefixes share a continuation clock but have different charged histories.
    for join in (2, 4):
        retired, live = [], []
        for middle in ((0, 1), (1, -1)):
            path = ((0, 0), middle, (1, 0), (2, 0), (1, 0), (2, 0))
            column = next(c for c in columns if c.cell_path == path)
            intent = anyangle_to_intent(column, fg.request, cfg, arrival_snap_s=snap)
            prefix = reservation_claims(intent.volumes[:join + 1], cfg, row_index=row_index)
            cutoff = intent.centerline[join][1] - cfg.time_buffer_s
            retired.append(frozenset(r for r in prefix if (r.step + 1) * cfg.dt_s <= cutoff))
            live.append(prefix - retired[-1])
        assert (live[0] == live[1]) is (join == 4)
        assert math.fsum(prices[r] for r in retired[0]) != math.fsum(prices[r] for r in retired[1])

    results = {}
    for expire, dominance in ((False, False), (True, False), (False, True), (True, True)):
        selected = replace(options, expire_history=expire, history_dominance=dominance,
                           strong_history_dominance=strong and dominance,
                           history_group_skips=group_skips and dominance,
                           merge_equivalent_histories=merge_equivalent and dominance)
        result = price_zeta(ZetaGraph(fg, cfg, row_index, selected), prices, 0.0, params)
        allowance = result.merge_error_bound
        assert expected - allowance - 1e-6 <= result.reduced_cost <= expected + 1e-6
        assert expected - 1e-6 <= result.upper_bound <= expected + allowance + 1e-6
        if allowance:
            assert not result.complete or result.upper_bound <= params.epsilon
        else:
            assert result.complete
        assert result.column in columns
        assert result.column.claims == next(c.claims for c in columns if c == result.column)
        assert len(set(result.column.cell_path)) < len(result.column.cell_path)
        if native_state_index:
            control = price_zeta(
                ZetaGraph(fg, cfg, row_index, replace(selected, native_state_index=False)),
                prices, 0.0, params,
            )
            ignored = dict(wall_s=0.0, bound_build_s=0.0, incumbent_setup_s=0.0,
                           topology_setup_s=0.0)
            assert replace(result, **ignored) == replace(control, **ignored)
        if backend == "compiled":
            uncached = replace(selected, compiled_search=False, timed_cache_bytes=0,
                               compiled_loop=False, compiled_history=False,
                               native_state_index=False)
            control = price_zeta(ZetaGraph(fg, cfg, row_index, uncached), prices, 0.0, params)
            assert (result.column, result.reduced_cost, result.upper_bound,
                    result.complete, result.reason) == (
                        control.column, control.reduced_cost, control.upper_bound,
                        control.complete, control.reason,
                    )
            assert result.column.claims == control.column.claims
        if selected.history_group_skips:
            control = price_zeta(
                ZetaGraph(fg, cfg, row_index, replace(selected, history_group_skips=False)),
                prices, 0.0, params,
            )
            ignored = dict(wall_s=0.0, bound_build_s=0.0, incumbent_setup_s=0.0,
                           topology_setup_s=0.0, history_comparisons=0,
                           history_group_reject_skips=0, history_group_replace_skips=0)
            assert replace(result, **ignored) == replace(control, **ignored)
            assert result.column.claims == control.column.claims
        results[expire, dominance] = result
    assert results[True, False].history_expired_rows > 0
    assert results[True, True].history_expired_rows > 0
    assert results[True, True].history_pruned > 0
    assert results[True, True].history_comparisons > 0
    assert results[True, True].generated < results[False, False].generated
    if strong:
        margin = HistoryGuard(ZetaGraph(fg, cfg, row_index, selected),
                              cost_model(cfg, params), prices).margin(None, None)
        assert margin is not None and math.isfinite(margin) and margin > 0.0
    if compiled_loop:
        assert large_retired_charges
        assert any(charge < 0 for charge in large_retired_charges)

    if merge_equivalent:
        # A new dual vector must rebuild equivalence and exact retired charges.
        reused = ZetaGraph(fg, cfg, row_index, selected)
        for current_prices in (prices, {row: -price for row, price in prices.items()}):
            current_optimum = max(
                params.M - column.delay_s
                - math.fsum(current_prices[row] for row in column.claims)
                for column in columns
            )
            current = price_zeta(reused, current_prices, 0.0, params)
            assert current.upper_bound >= current_optimum - 1e-6
            assert current.reduced_cost >= current_optimum - current.merge_error_bound - 1e-6
            assert current.column in columns

        # A valid but deliberately wide rounding envelope must prevent a false proof
        # at zero reduced cost, while still allowing a proof with sufficient slack.
        tie_fg, tie_params = _graph(cfg, dest=(3, 1), overrun=3)
        tie_fg = replace(tie_fg, max_air_hops=6,
                         corridor_cells=frozenset({(0, 0), (1, 0), (1, 1), (2, 1), (3, 1)}))
        tie_columns = _exhaustive_anyangle_columns(tie_fg, cfg, tie_params, row_index, 240.0, selected)
        tie_prices = {row: 100.0 for column in tie_columns for row in column.claims
                      if row.kind == "cell" and row[1:3] == (3, 1)}
        tie_optimum = max(tie_params.M - column.delay_s
                          - math.fsum(tie_prices.get(row, 0.0) for row in column.claims)
                          for column in tie_columns)
        guard = HistoryGuard(ZetaGraph(tie_fg, cfg, row_index, selected),
                             cost_model(cfg, tie_params), tie_prices)
        assert 0.0 < guard.margin(None, None) < 1.0
        with monkeypatch.context() as wide_guard:
            wide_guard.setattr(HistoryGuard, "margin", lambda _self, _oi, _di: 1.0)
            for slack in (0.0, 2.0):
                checked = price_zeta(
                    ZetaGraph(tie_fg, cfg, row_index,
                              replace(selected, early_return=True,
                                      max_expansions=None, max_labels=None)),
                    tie_prices, tie_optimum + slack, tie_params, known_columns=tie_columns,
                )
                assert checked.equivalent_histories_merged > 0
                assert checked.merge_error_bound == 1.0
                assert checked.upper_bound >= -slack - 1e-6
                assert checked.complete is (slack == 2.0)
                if checked.complete:
                    assert checked.upper_bound <= params.epsilon

    real_accept = history_type.accept
    replaced_existing = []

    def observe_replacements(history, *args, **kwargs):
        """Record that bounded searches actually invalidate previously retained work."""
        accepted = real_accept(history, *args, **kwargs)
        if history.dead:
            replaced_existing.append(True)
        return accepted

    monkeypatch.setattr(history_type, "accept", observe_replacements)
    pruned_before_stop = False
    for cap in (16, 32, 64):
        for capped in (replace(selected, max_expansions=cap), replace(selected, max_labels=cap)):
            replaced_existing.clear()
            limited = price_zeta(ZetaGraph(fg, cfg, row_index, capped), prices, 0.0, params)
            assert limited.upper_bound >= expected - 1e-6
            assert limited.reduced_cost <= expected + 1e-6
            if limited.complete:
                assert (limited.merge_error_bound == 0.0
                        or limited.upper_bound <= params.epsilon)
                assert limited.reduced_cost >= expected - limited.merge_error_bound - 1e-6
            elif limited.history_pruned and replaced_existing:
                pruned_before_stop = True
            if limited.column is not None:
                assert limited.column in columns
            if capped.history_group_skips:
                control = price_zeta(
                    ZetaGraph(fg, cfg, row_index, replace(capped, history_group_skips=False)),
                    prices, 0.0, params,
                )
                assert replace(limited, **ignored) == replace(control, **ignored)
    assert pruned_before_stop


@pytest.mark.parametrize("backend,compiled_history", [
    ("reference", False), ("compiled", False), ("compiled", True),
], ids=["reference", "compact", "native-history"])
def test_anyangle_shorter_histories_preserve_full_and_interrupted_pricing(
    backend: str, compiled_history: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Price real unequal-length joins against exhaustive walks across search exits.

    Parameters
    ------------
    - backend (str): reference or compact pricing loop.
    - compiled_history (bool): compile the compact loop and its history helper.
    - monkeypatch (pytest.MonkeyPatch): interrupt the clock after a guarded merge.

    Return
    --------
    - output (None): checks feasible columns and conservative reduced-cost bounds.
    """
    if backend == "compiled":
        pytest.importorskip("numba")
    history_type = _anyangle_history_type(compiled_history)
    cfg = _cfg(max_ground_delay_s=0.0, max_detour_factor=4.0,
               corridor_width_m=10.0, hover_radius_m=5.0)
    fg, params = _graph(cfg, dest=(2, 0), overrun=3)
    fg = replace(fg, corridor_cells=frozenset({(0, 0), (0, 1), (1, 0), (2, 0)}),
                 max_air_hops=5)
    rows = network_mod.RowIndex()
    options = ZetaOptions(connection_radius_m=240.0, backend=backend, lazy_successors=True,
                          history_dominance=True, expire_history=True,
                          strong_history_dominance=True, history_group_skips=True,
                          compiled_loop=compiled_history, compiled_history=compiled_history,
                          arrival_snap_s=8.0, speed_fraction=0.75)
    columns = _exhaustive_anyangle_columns(fg, cfg, params, rows, 240.0, options)
    control_graph = ZetaGraph(fg, cfg, rows, options)
    short, long = [next(c for c in columns if c.cell_path == ((0, 0), middle, (2, 0)))
                   for middle in ((1, 0), (0, 1))]
    assert short.delay_s < long.delay_s
    assert control_graph.intent(short).centerline[-1][1] == control_graph.intent(long).centerline[-1][1]

    # An unreachable credit keeps the detours in the frontier without changing any route price.
    unreachable = RowKey.cell(10_000, 10_000, 0, 0)
    assert all(unreachable not in c.claims for c in columns)
    prices = {unreachable: -100.0}
    options = replace(options, merge_shorter_histories=True)
    graph = ZetaGraph(fg, cfg, rows, options)
    optimum = max(params.M - c.delay_s for c in columns)
    control = price_zeta(control_graph, prices, 0.0, params)
    result = price_zeta(graph, prices, 0.0, params)
    assert control.complete and control.shorter_histories_merged == 0
    assert 0 < result.shorter_histories_merged == result.equivalent_histories_merged
    assert result.merge_error_bound > 0.0
    assert result.reduced_cost == pytest.approx(optimum, abs=1e-6)
    assert result.column in columns
    assert optimum <= result.upper_bound <= optimum + result.merge_error_bound + 1e-6
    if backend == "reference":
        from freespace_sim.planner.colgen import zeta

        negative_air = CostModel(air_weight=-1.0)
        assert HistoryGuard(graph, negative_air, prices).margin(None, None) is not None
        with monkeypatch.context() as reversed_objective:
            reversed_objective.setattr(zeta, "cost_model", lambda _cfg, _params: negative_air)
            with pytest.raises(ValueError, match="finite and positive"):
                price_zeta(graph, prices, 0.0, params)
    for capped in (replace(options, max_labels=result.generated - 1),
                   replace(options, max_expansions=result.expanded - 1)):
        limited = price_zeta(ZetaGraph(fg, cfg, rows, capped), prices, 0.0, params)
        assert limited.reason == "search_cap" and not limited.complete
        assert limited.shorter_histories_merged > 0
        assert limited.upper_bound >= optimum - 1e-6
        assert limited.column in columns

    real_accept = history_type.accept
    now = 100.0

    def expire_after_merge(history, *args, **kwargs) -> bool:
        """Advance the mock deadline only after replacing or rejecting a history."""
        nonlocal now
        accepted = real_accept(history, *args, **kwargs)
        if history.shorter_merged:
            now = 102.0
        return accepted

    with monkeypatch.context() as clock:
        clock.setattr(history_type, "accept", expire_after_merge)
        clock.setattr(time, "perf_counter", lambda: now)
        interrupted = price_zeta(graph, prices, 0.0, params, deadline=101.0)
    assert interrupted.reason == "deadline" and not interrupted.complete
    assert interrupted.shorter_histories_merged > 0
    assert interrupted.upper_bound >= optimum - 1e-6
    assert interrupted.column in columns

    route_rows = sorted(set().union(*(c.claims for c in columns)))
    changed = {row: (-20.0, 2.0, 8.0)[idx % 3] for idx, row in enumerate(route_rows)}
    for current_prices in (changed, {row: -value for row, value in changed.items()}, prices):
        current_optimum = max(params.M - c.delay_s
                              - math.fsum(current_prices.get(row, 0.0) for row in c.claims)
                              for c in columns)
        current = price_zeta(graph, current_prices, 0.0, params)
        assert current.column in columns
        assert current.upper_bound >= current_optimum - 1e-6
        assert current.reduced_cost >= current_optimum - current.merge_error_bound - 1e-6
        if current_prices is prices:
            assert _without_anyangle_cache_metrics(current) == _without_anyangle_cache_metrics(result)

    early_graph = ZetaGraph(fg, cfg, rows, replace(options, early_return=True))
    early = price_zeta(early_graph, prices, 0.0, params)
    assert early.reason == "improving_column" and not early.complete
    assert early.column in columns and early.reduced_cost > params.epsilon
    assert early.upper_bound >= optimum - 1e-6
    with monkeypatch.context() as wide_guard:
        wide_guard.setattr(HistoryGuard, "margin", lambda _self, _oi, _di: 1.0)
        for slack in (0.0, 2.0):
            checked = price_zeta(early_graph, prices, optimum + slack, params,
                                 known_columns=columns)
            assert checked.shorter_histories_merged > 0
            assert checked.merge_error_bound == 1.0
            assert checked.upper_bound >= -slack - 1e-6
            assert checked.complete is (slack == 2.0)
            assert checked.reason == ("no_improvement" if checked.complete else "merge_uncertainty")


@pytest.mark.parametrize("backend,compiled_loop", [
    ("reference", False), ("compiled", False), ("compiled", True), ("forward_dp", True),
    ("compiled-indexed", True), ("forward_dp-indexed", True),
], ids=["reference", "compact", "native-history", "forward-dp", "indexed", "forward-indexed"])
def test_anyangle_shorter_histories_preserve_canonical_length_budget(
    backend: str, compiled_loop: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep a feasible route when the sequential comparison ties at a graph budget.

    Parameters
    ------------
    - backend (str): reference or compact pricing loop.
    - compiled_loop (bool): compile the compact loop and its history helper.
    - monkeypatch (pytest.MonkeyPatch): arrange rounding at the graph length threshold.

    Return
    --------
    - output (None): verifies that the feasible terminal label survives the join.
    """
    native_state_index = backend.endswith("-indexed")
    backend = backend.removesuffix("-indexed")
    forward_dp = backend == "forward_dp"
    backend = "compiled" if forward_dp else backend
    if backend == "compiled":
        pytest.importorskip("numba")
    if compiled_loop:
        pytest.importorskip("Cython")
    from freespace_sim.planner.zeta.search import _Part

    cfg = _cfg(max_ground_delay_s=0.0, max_detour_factor=4.0)
    fg, params = _graph(cfg, dest=(2, 0), overrun=3)
    origin, goal = fg.origin_cell, fg.dest_cell
    over_budget, feasible = (0, 1), (1, -1)
    fg = replace(fg, corridor_cells=frozenset({origin, goal, over_budget, feasible}))
    options = ZetaOptions(connection_radius_m=240.0, backend=backend,
                          history_dominance=True, strong_history_dominance=True,
                          merge_shorter_histories=True, compiled_loop=compiled_loop,
                          compiled_history=compiled_loop, native_state_index=native_state_index,
                          traversal="forward_dp" if forward_dp else "best_first",
                          forward_cruise=forward_dp,
                          connection_mode="hex12" if forward_dp else "full")
    graph = ZetaGraph(fg, cfg, network_mod.RowIndex(), options)
    # Perturb only the reported lengths of two mirrored paths, by less than 3e-13 m.
    # Their same clock and sequential length mask a difference in the edge-by-edge sum.
    tail_lengths = {over_budget: (103.92304845413265, 103.9230484541329),
                    feasible: (103.92304845413264, 103.92304845413284)}
    canonical_limit = 120.0 + sum(tail_lengths[feasible])
    graph.max_length = canonical_limit - 1e-7
    assert graph.max_length + 1e-7 == canonical_limit
    for first, second in tail_lengths.values():
        assert 120.0 + first + second == canonical_limit
    assert 120.0 + sum(tail_lengths[over_budget]) > canonical_limit
    real_parts = graph.parts

    def budget_parts(
        source: tuple[int, int], target: tuple[int, int], first: bool, last: bool,
    ) -> tuple[_Part, ...] | None:
        """Preserve resolved geometry and timing while isolating the two rounding paths."""
        if first and source == origin and target in tail_lengths:
            parts = real_parts(source, target, first, last)
            assert parts and len(parts) in (1, 2)
            lengths = (120.0 / len(parts),) * len(parts)
        elif last and source in tail_lengths and target == goal:
            parts = real_parts(source, target, first, last)
            lengths = tail_lengths[source]
        else:
            return None
        assert parts and len(parts) == len(lengths)
        assert all(abs(part.length - length) < 3e-13 for part, length in zip(parts, lengths))
        return tuple(replace(part, length=length) for part, length in zip(parts, lengths))

    monkeypatch.setattr(graph, "parts", budget_parts)
    monkeypatch.setattr(graph, "seed_routes", lambda *_args: ())
    model = cost_model(cfg, params)
    assert HistoryGuard(graph, model, {}).margin(None, None) is not None
    bad = Column(fg.request.flight_id, fg.base_step, 0, None, None, (origin, over_budget, goal), 0.0)
    good = replace(bad, cell_path=(origin, feasible, goal))
    assert graph.intent(bad).centerline[-1][1] == graph.intent(good).centerline[-1][1]
    assert graph.canonical_column(bad, model) is None
    expected = graph.canonical_column(good, model)
    assert expected is not None
    result = price_zeta(graph, {}, 0.0, params)
    assert result.shorter_histories_merged > 0
    assert result.column == expected
    assert result.reduced_cost == params.M - expected.delay_s <= result.upper_bound


@pytest.mark.parametrize("shift,off_center", [(0, False), (0, True), (1 << 24, True)],
                         ids=["centered", "customer-attachments", "large-coordinates"])
def test_anyangle_strong_history_guard_preserves_ruler_and_budget_boundaries(
    shift: int, off_center: bool,
) -> None:
    """The broader comparison must cover measured ruler error and fall back at tight gates."""
    with pytest.raises(ValueError, match="merge_shorter_histories requires strong_history_dominance"):
        ZetaOptions(merge_shorter_histories=True)
    cfg = _cfg(max_ground_delay_s=0.0, max_detour_factor=100.0,
               corridor_width_m=10.0, hover_radius_m=5.0)
    fg, params = _graph(cfg, origin=(shift, -shift), dest=(shift + 3, 1 - shift), overrun=2)
    if off_center:
        request = replace(fg.request, origin=fg.request.origin + vec(29.0, 11.0),
                          dest=fg.request.dest + vec(-27.0, 18.0))
        fg = build_flight_graph(request, cfg, (), params)
    fg = replace(fg, corridor_cells=frozenset((q + shift, r - shift)
                                             for q, r in {(0, 0), (1, 0), (1, 1), (2, 1), (3, 1)}),
                 max_air_hops=5)
    row_index = network_mod.RowIndex()
    options = ZetaOptions(connection_radius_m=240.0, history_dominance=True,
                          strong_history_dominance=True)
    graph = ZetaGraph(fg, cfg, row_index, options)
    prices = {RowKey.cell(1, -1, 0, 9): -2.0, RowKey.cell(1, 0, 0, 8): 0.5}
    guard = HistoryGuard(graph, cost_model(cfg, params), prices)
    assert guard.margin(None, None) is not None
    from freespace_sim.planner.zeta.lattice_bound import LatticeDistanceBound

    enabled = replace(options, lattice_distance_bound=True)
    lattice_graph = ZetaGraph(fg, cfg, row_index, enabled)
    lattice = LatticeDistanceBound.build(lattice_graph, cost_model(cfg, params), prices)
    assert lattice is not None
    assert lattice.remaining(fg.origin_cell, fg.dest_cell) > math.dist(
        lattice_graph.point(fg.origin_cell), lattice_graph.point(fg.dest_cell)) + 1.0
    if off_center:
        assert lattice_graph.fold_length(None, None) > 50.0
    columns = _exhaustive_anyangle_columns(fg, cfg, params, row_index, 240.0, options)
    assert columns
    _check_anyangle_completion_bounds(lattice_graph, columns, prices, params)
    for column in columns:
        intent = graph.intent(column)
        flown = enroute_flown_m([point for point, _stamp in intent.centerline],
                               fg.request.origin, fg.request.dest, None, None, cfg)
        accumulated = 0.0
        for index, (source, target) in enumerate(zip(column.cell_path, column.cell_path[1:])):
            for part in graph.parts(source, target, index == 0,
                                    index == len(column.cell_path) - 2):
                accumulated += part.length
        assert len(intent.centerline) - 1 <= guard.max_parts
        assert abs(flown - (accumulated + graph.fold_length(None, None))) <= guard.length_error

    tight_cfg = replace(cfg, max_detour_factor=1.0)
    tight_fg = replace(fg, _cfg=tight_cfg)
    tight_graph = ZetaGraph(tight_fg, tight_cfg, row_index, options)
    assert HistoryGuard(tight_graph, cost_model(tight_cfg, params), prices).margin(None, None) is None
    assert LatticeDistanceBound.build(tight_graph, cost_model(tight_cfg, params), prices) is None
    control = price_zeta(ZetaGraph(tight_fg, tight_cfg, row_index,
                                   replace(options, strong_history_dominance=False)),
                         prices, 0.0, params)
    candidate = price_zeta(tight_graph, prices, 0.0, params)
    assert candidate.complete and candidate.strong_history_pruned == 0
    assert _without_anyangle_cache_metrics(candidate) == _without_anyangle_cache_metrics(control)
    merged = price_zeta(
        ZetaGraph(tight_fg, tight_cfg, row_index,
                  replace(options, merge_equivalent_histories=True, merge_shorter_histories=True)),
        prices, 0.0, params,
    )
    assert merged.equivalent_histories_merged == merged.shorter_histories_merged == 0
    assert merged.merge_error_bound == 0.0
    assert _without_anyangle_cache_metrics(merged) == _without_anyangle_cache_metrics(control)

    # A boundary lane can change the final fold after endpoint interpolation rounds inward.
    terminal = Terminal("boundary-destination", capacity=1,
                        radius=cfg.corridor_segment_len_m - cfg.corridor_width_m / 2.0)
    request = FlightRequest(2, _point((0, 0), cfg), _point((6, 0), cfg), 0.0, 0.0,
                            dest_terminal=terminal)
    terminal_fg = build_flight_graph(request, cfg, [(request.dest, terminal)], params)
    terminal_rows = network_mod.RowIndex()
    terminal_rows.register_terminal(terminal)
    terminal_graph = ZetaGraph(terminal_fg, cfg, terminal_rows, options)
    lane_index = next(index for index, lane in enumerate(terminal_fg.dest_lanes)
                      if lane.cell == (5, 0))
    lane_point = terminal_graph.point((5, 0))
    distance = math.hypot(lane_point[0] - request.dest[0], lane_point[1] - request.dest[1])
    assert abs(distance - exit_radius(terminal, cfg)) < 1e-9
    assert HistoryGuard(terminal_graph, cost_model(cfg, params), {}).margin(None, lane_index) is None
    assert LatticeDistanceBound.build(terminal_graph, cost_model(cfg, params), {}) is None
    for unsupported in (replace(options, connection_radius_m=480.0, hub_distance=False),
                        replace(options, connection_mode="hex12_long", hub_distance=False)):
        control = price_zeta(ZetaGraph(fg, cfg, row_index, unsupported), prices, 0.0, params)
        candidate = price_zeta(ZetaGraph(fg, cfg, row_index,
                                       replace(unsupported, lattice_distance_bound=True)),
                               prices, 0.0, params)
        assert candidate.lattice_bound_calls == 0
        assert _without_anyangle_cache_metrics(candidate) == _without_anyangle_cache_metrics(control)


@pytest.mark.parametrize("dt,snap,off_center", [
    (4.0, 0.0, False), (4.0, 1.0, False), (0.7, 1.0, False),
    (4.0, 0.0, True), (0.7, 1.0, True),
], ids=["nominal", "snapped", "nonbinary-fallback", "attachments-nominal",
        "attachments-snapped"])
@pytest.mark.parametrize("backend", ["reference", "compiled"])
@pytest.mark.parametrize("completion_bounds", [("arrival",), ("resource",),
                                               ("selected",), ("crossing",),
                                               ("arrival", "resource", "selected", "crossing")])
def test_anyangle_completion_bounds_are_positive_and_respect_physical_suffix_unions(
    dt, snap, off_center, backend, completion_bounds,
):
    """Mandatory future reservations yield a positive bound without double-charging paid rows."""
    cfg = _cfg(dt_s=dt, time_buffer_s=math.nextafter(dt, math.inf),
               corridor_width_m=5.0, hover_radius_m=2.0,
               max_ground_delay_s=0.0, max_detour_factor=4.0,
               cost_ground_delay_per_s=1.3, cost_air_lateral_per_s=2.7, cost_air_hold_per_s=2.7)
    fg, params = _graph(cfg, dest=(3, 0), overrun=2)
    if off_center:
        pitch = cfg.corridor_segment_len_m
        request = replace(fg.request, origin=fg.request.origin + vec(0.29 * pitch, 0.11 * pitch),
                          dest=fg.request.dest + vec(-0.27 * pitch, 0.18 * pitch))
        fg = build_flight_graph(request, cfg, (), params)
    fg = replace(fg, corridor_cells=frozenset((q, 0) for q in range(4)), max_air_hops=5)
    row_index = network_mod.RowIndex()
    options = ZetaOptions(connection_radius_m=3 * cfg.corridor_segment_len_m,
                          arrival_snap_s=snap, completion_bounds=completion_bounds)
    graph = ZetaGraph(fg, cfg, row_index, options)
    if off_center:
        assert graph.fold_length(None, None) > 0.5 * cfg.corridor_segment_len_m
    columns = _exhaustive_anyangle_columns(
        fg, cfg, params, row_index, options.connection_radius_m, options,
    )
    rows = sorted({row for column in columns for row in column.claims})
    prices = {row: 1.0 + index % 5 for index, row in enumerate(rows)
              if row.cell_coord != fg.origin_cell}
    gains = _check_anyangle_completion_bounds(graph, columns, prices, params)
    assert all(value > 1e-6 for value in gains.values())
    expected = max(params.M - column.delay_s
                   - math.fsum(prices.get(row, 0.0) for row in column.claims)
                   for column in columns)
    enabled = replace(options, backend=backend, lazy_successors=True,
                      expire_history=True, history_dominance=True)
    for capped in (enabled, replace(enabled, max_expansions=1), replace(enabled, max_labels=2)):
        result = price_zeta(ZetaGraph(fg, cfg, row_index, capped), prices, 0.0, params)
        assert result.bound_table_states > 0
        assert result.bound_lookups > 0
        assert result.upper_bound >= expected - 1e-6
        assert result.reduced_cost <= expected + 1e-6
        if result.complete:
            assert result.reduced_cost == pytest.approx(expected, abs=1e-6)
            assert result.upper_bound == pytest.approx(expected, abs=1e-6)
        if capped is enabled:
            assert result.complete
        if result.column is not None:
            assert result.column in columns


@pytest.mark.parametrize("retired_parts", [
    ("retired_large", "retired_unit", "retired_credit"),
    ("retired_large", "retired_tiny", "retired_credit"),
], ids=["cancellation", "separated-exponents"])
@pytest.mark.parametrize("margin", [None, 0.0, 0.1, 1.0, math.nextafter(1.0, math.inf), 1e-200],
                         ids=["exact-key", "strict-zero", "fraction", "equality", "above", "tiny"])
@pytest.mark.parametrize("compiled_history", [False, True], ids=["python-helper", "compiled-helper"])
@pytest.mark.parametrize("group_skips", [False, True], ids=["all-groups", "skip-groups"])
@pytest.mark.parametrize("merge_equivalent", [False, True], ids=["retain-ties", "merge-ties"])
def test_anyangle_signed_history_dominance_preserves_every_future_union(
    retired_parts, margin, compiled_history, group_skips, merge_equivalent,
):
    """Exact comparisons must retain a cheaper future even when float addition loses its cost."""
    prices = {0: 1e16, 1: -1e16, 2: 0.1,
              "retired_large": 1e16, "retired_credit": -1e16,
              "retired_unit": 1.0, "retired_tiny": 1e-200}
    exact = {row: Fraction.from_float(price) for row, price in prices.items()}
    retired_cost = sum(exact[row] for row in retired_parts)
    history_type = _anyangle_history_type(compiled_history)
    tails = [frozenset(row for row in range(3) if mask & (1 << row)) for mask in range(8)]
    for first in tails:
        for second in tails:
            first_costs = [retired_cost + sum(exact[row] for row in first | future)
                           for future in tails]
            second_costs = [sum(exact[row] for row in second | future) for future in tails]
            if margin is None:
                first_dominates = all(a <= b for a, b in zip(first_costs, second_costs))
                second_dominates = all(b <= a for a, b in zip(first_costs, second_costs))
                keys, kwargs = ((), ()), {}
            else:
                allowance = Fraction.from_float(margin)
                first_dominates = all(a + allowance < b for a, b in zip(first_costs, second_costs))
                second_dominates = all(b + allowance < a for a, b in zip(first_costs, second_costs))
                keys, kwargs = (("first-sequence",), ("second-sequence",)), {"broad_key": (), "margin": margin}
            history = history_type(prices, group_skips=group_skips,
                                   merge_equivalent=merge_equivalent)
            assert history.accept(keys[0], first, history.charge(retired_parts), 0, **kwargs)
            accepted = history.accept(keys[1], second, 0, 1, **kwargs)
            equivalent = (merge_equivalent and margin is not None
                          and first == second and retired_cost == 0)
            assert accepted is not (first_dominates or equivalent)
            if accepted:
                assert (0 in history.dead) is second_dominates

    if margin == 0.1:
        # Merged or separately retained ties must keep a representative until replacement.
        history = history_type({"charge": 1.0}, group_skips=group_skips,
                               merge_equivalent=merge_equivalent)
        kwargs = {"broad_key": (), "margin": margin}
        assert history.accept((0,), (), history.charge(("charge",)), 0, **kwargs)
        assert history.accept((1,), (), history.charge(("charge",)), 1, **kwargs) is not merge_equivalent
        assert history.merged == int(merge_equivalent)
        assert history.merge_error_bound == (margin if merge_equivalent else 0.0)
        assert history.accept((2,), (), 0, 2, **kwargs)
        assert ({0} if merge_equivalent else {0, 1}).issubset(history.dead)
        assert not history.accept((3,), (), history.charge(("charge",)), 3, **kwargs)
        assert history.accept((4,), (), -history.charge(("charge",)), 3, **kwargs)
        assert 2 in history.dead
        if group_skips:
            assert history.group_reject_skips > 0
            if not merge_equivalent:
                assert history.group_replace_skips > 0

        if merge_equivalent:
            # Different live reservations can reverse their ranking after a suffix.
            distinct = history_type({"X": 5.0, "Y": 4.0}, merge_equivalent=True)
            assert distinct.accept((0,), ("X",), 0, 0, **kwargs)
            assert distinct.accept((1,), ("Y",), 0, 1, **kwargs)
            assert distinct.merged == 0 and distinct.merge_error_bound == 0.0
            assert distinct.accept((2,), ("X",), 0, 2,
                                   broad_key=("other-context",), margin=margin)
            assert distinct.merged == 0
            assert not distinct.accept((3,), ("X",), 0, 3, **kwargs)
            assert distinct.merged == 1 and distinct.merge_error_bound == margin

            # No finite numerical guard means retaining sequence-sensitive comparisons.
            unguarded = history_type({"X": 5.0}, merge_equivalent=True)
            assert unguarded.accept((0,), ("X",), 0, 0)
            assert unguarded.accept((1,), ("X",), 0, 1)
            assert unguarded.merged == 0 and unguarded.merge_error_bound == 0.0
            assert not unguarded.accept((1,), ("X",), 0, 2)
            assert unguarded.merged == 0 and unguarded.merge_error_bound == 0.0

            # Numerically equal float totals are not equal exact retired charges.
            exact_charges = history_type({"large": 1e16, "unit": 1.0}, merge_equivalent=True)
            first = exact_charges.charge(("large",))
            second = exact_charges.charge(("large", "unit"))
            assert first != second and math.fsum((1e16, 1.0)) == 1e16
            assert exact_charges.accept((0,), (), first, 0, broad_key=(), margin=2.0)
            assert exact_charges.accept((1,), (), second, 1, broad_key=(), margin=2.0)
            assert exact_charges.merged == 0 and exact_charges.merge_error_bound == 0.0

    if margin == 1.0:
        # A live-set bucket may contain close charges that must remain queued separately.
        history = history_type({"quarter": 0.25}, group_skips=group_skips,
                               merge_equivalent=merge_equivalent)
        unit = history.charge(("quarter",))
        kwargs = {"broad_key": (), "margin": margin}
        for identifier in range(3):
            assert history.accept((identifier,), (), identifier * unit, identifier, **kwargs)
        assert history.accept((3,), (), -3 * unit, 3, **kwargs)
        assert history.dead == {2}
        assert history.accept((4,), (), -5 * unit, 4, **kwargs)
        assert history.dead == {0, 1, 2}

        # Interleave live sets and reused exact keys so removing an extreme bucket
        # cannot change subsequent rejection or replacement decisions.
        varied = {"positive": 2.0, "negative": -3.0, "tiny": 1e-200, "quarter": 0.25}
        baseline = history_type(varied, merge_equivalent=merge_equivalent)
        candidate = history_type(varied, group_skips=group_skips,
                                 merge_equivalent=merge_equivalent)
        unit = baseline.charge(("quarter",))
        rng = np.random.default_rng(11)
        next_identifier = 0
        for step in range(120):
            tail = tuple(row for row in varied if rng.integers(2))
            charge = int(rng.integers(-20, 21)) * unit
            key = (step % 7,)
            kwargs = {"broad_key": (), "margin": margin}
            accepted = baseline.accept(key, tail, charge, next_identifier, **kwargs)
            assert candidate.accept(key, tail, charge, next_identifier, **kwargs) is accepted
            assert candidate.dead == baseline.dead
            assert candidate.pruned == baseline.pruned
            assert candidate.strong_pruned == baseline.strong_pruned
            assert candidate.merged == baseline.merged
            assert candidate.merge_error_bound == baseline.merge_error_bound
            next_identifier += accepted


@pytest.mark.parametrize("compiled_history", [False, True], ids=["python-helper", "compiled-helper"])
def test_anyangle_shorter_histories_preserve_distinct_future_states(compiled_history: bool) -> None:
    """Keep every incomparable length pair and carry one allowance through replacements."""
    history_type = _anyangle_history_type(compiled_history)
    prices = {"X": 5.0, "Y": -2.0, "large": 1e16, "unit": 1.0, "tiny": 1e-200}
    margin = 2.0
    for lengths in ((9.0, 10.0), (10.0, 11.0)):
        history = history_type(prices, merge_shorter=True)
        other = (10.0, 11.0) if lengths == (9.0, 10.0) else (9.0, 10.0)
        assert history.accept((*lengths, 0), ("X",), 0, 0, broad_key=lengths,
                              margin=margin, length_key=(), lengths=lengths)
        assert history.accept((*other, 1), ("X",), 0, 1, broad_key=other,
                              margin=margin, length_key=(), lengths=other) is (other < lengths)
        assert history.dead == ({0} if other < lengths else set())
        assert history.merged == history.shorter_merged == 1
        assert history.merge_error_bound == margin

    history = history_type(prices, merge_equivalent=True, merge_shorter=True, group_skips=True)
    retired = history.charge(("large",))

    def offer(
        identifier: int, lengths: tuple[float, float], *, paid: tuple[str, ...] = ("X",),
        charge: int = retired, context: str = "join", guarded: bool = True,
    ) -> bool:
        """Offer a prefix with distinct segment order to the shared continuation."""
        broad_key = (context, *lengths) if guarded else None
        return history.accept((context, *lengths, identifier), paid, charge, identifier,
                              broad_key=broad_key, margin=margin, length_key=(context,),
                              lengths=lengths)

    assert offer(0, (9.0, 11.0)) and offer(1, (10.0, 10.0))
    rounded_tie = history.charge(("large", "unit"))
    assert retired != rounded_tie and math.fsum((1e16, 1.0)) == 1e16
    assert offer(2, (8.0, 9.0), charge=rounded_tie)
    assert offer(3, (8.0, 9.0), paid=("Y",))
    assert offer(4, (8.0, 9.0), context="other-join")
    assert offer(5, (7.0, 8.0), guarded=False)
    assert not history.dead and history.merged == 0
    assert offer(6, (8.0, 9.0))
    assert history.dead == {0, 1}
    assert not offer(7, (8.0, 9.0))
    cheaper = retired - 4 * history.charge(("unit",))
    assert offer(7, (8.0, 9.0), charge=cheaper)
    assert history.dead == {0, 1, 2, 6}
    assert offer(8, (7.0, 8.0), charge=cheaper)
    assert history.dead == {0, 1, 2, 6, 7}
    assert history.strong_pruned == 2
    assert history.merged == 4 and history.shorter_merged == 3
    assert history.merge_error_bound == margin


def test_anyangle_numeric_state_groups_preserve_exact_continuations() -> None:
    """Native group IDs must preserve every key field, signed zero, and identity on growth."""
    with pytest.raises(ValueError, match="native_state_index requires compiled_loop"):
        ZetaOptions(native_state_index=True)
    pytest.importorskip("Cython")
    import sys

    from freespace_sim.planner.zeta.native import prepare_compiled_loop

    name, _binary = prepare_compiled_loop()
    index = sys.modules[name]._StateIndex()
    expected = ({}, {}, {})
    rng = np.random.default_rng(78)
    states = []
    for i in range(3000):
        stamp = float(rng.integers(8)) if i % 3 else math.nextafter(4.0, math.inf)
        state = (int(rng.integers(20)), int(rng.integers(4)), stamp,
                 float(rng.integers(12)), float(rng.integers(12)), bool(i % 2),
                 bool(i % 3), int(rng.integers(8)))
        states.append(state)
    states.extend([(0, 0, zero, zero, zero, False, False, 0)
                   for zero in (0.0, -0.0)])
    for state in states + states[::-1]:
        keys = (state, state[:-1], state[:3] + state[5:7])
        actual = index.keys(*state, True, True)
        for mapping, key, identifier in zip(expected, keys, actual):
            if key in mapping:
                assert identifier == mapping[key]
            else:
                assert identifier not in mapping.values()
                mapping[key] = identifier
    assert index.keys(*states[0], False, False)[1:] == (None, None)
    for invalid in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="finite"):
            index.keys(0, 0, invalid, 1.0, 1.0, False, False, 0, True, True)

    # Repeated offers reuse paid IDs, but a new signed price vector owns fresh partitions.
    history_type = sys.modules[name].PriceHistory
    for sign in (1.0, -1.0):
        prices = {0: sign*1e16, 1: -sign*1e16, 2: sign*0.1, 3: sign*1e-200}
        control = history_type(prices, group_skips=True, merge_equivalent=True, merge_shorter=True)
        indexed = history_type(prices, group_skips=True, merge_equivalent=True, merge_shorter=True)
        paid_ids = {}
        identifier = 0
        for step in range(500):
            state = (step % 4, step % 2, float(step % 3), 10.0+step % 2,
                     11.0-step % 2, bool(step % 2), False, step % 7)
            exact_key, broad_key, length_key = index.keys(*state, True, True)
            paid = tuple(row for row in prices if rng.integers(2))
            paid_id = paid_ids.setdefault(paid, len(paid_ids))
            retired = int(rng.integers(-4, 5)) * control.weights[2]
            kwargs = dict(margin=0.25, lengths=state[3:5])
            accepted = control.accept(state, paid, retired, identifier, broad_key=state[:-1],
                                      length_key=state[:3]+state[5:7], **kwargs)
            assert indexed.accept(exact_key, np.array(paid, dtype=np.int64), retired, identifier,
                                  broad_key=broad_key, length_key=length_key,
                                  paid_id=paid_id, **kwargs) is accepted
            for field in ("dead", "pruned", "comparisons", "strong_pruned", "merged",
                          "shorter_merged", "merge_error_bound", "group_reject_skips",
                          "group_replace_skips"):
                assert getattr(indexed, field) == getattr(control, field)
            identifier += accepted


@pytest.mark.parametrize("max_routes", [0, 1, 4], ids=["disabled", "eviction", "reuse"])
@pytest.mark.parametrize("compiled_route_coverage", [False, True], ids=["python-cache", "compiled-cache"])
def test_anyangle_route_coverage_cache_reprices_complete_unions(
    max_routes: int, compiled_route_coverage: bool,
) -> None:
    """Cached coverage must preserve union prices across clock, altitude and dual changes."""
    from freespace_sim.planner.zeta.route_cache import RouteCoverageCache

    cache_type = RouteCoverageCache
    if compiled_route_coverage:
        pytest.importorskip("Cython")
        import sys

        from freespace_sim.planner.zeta.native import prepare_compiled_loop

        name, _binary = prepare_compiled_loop()
        cache_type = sys.modules[name].RouteCoverageCache
        if max_routes == 0:
            with pytest.raises(ValueError, match="compiled_route_coverage"):
                ZetaOptions(backend="compiled", route_coverage_cache=True,
                            compiled_route_coverage=True)
            with pytest.raises(ValueError, match="compiled_route_coverage"):
                ZetaOptions(backend="compiled", compiled_loop=True,
                            compiled_route_coverage=True)

    first = RowKey.cell(0, 0, 0, 1)
    later = RowKey.cell(0, 0, 0, 2)
    higher = RowKey.cell(0, 0, 1, 1)
    terminal = RowKey.term("hub", 1)
    formerly_free = RowKey.cell(1, 0, 0, 2)
    unrelated = RowKey.term("other", 1)
    leg_one = frozenset((first, later, terminal))
    leg_two = frozenset((later, higher, terminal, formerly_free))
    claims = leg_one | leg_two
    prices = {first: 1e16, later: -1e16, higher: 0.25, terminal: 0.1,
              formerly_free: 0.0, unrelated: 123.0}
    expected = math.fsum(prices.get(row, 0.0) for row in claims)
    cache = cache_type(max_routes=max_routes)
    original = cache.bind(prices)
    assert original.price(claims) == expected
    assert original.price(claims) == expected
    assert (original.hits > 0) is bool(max_routes)
    assert expected != math.fsum(prices.get(row, 0.0) for row in leg_one) + math.fsum(
        prices.get(row, 0.0) for row in leg_two
    )

    changed_prices = {row: -2.0 * price for row, price in prices.items()}
    changed = cache.bind(changed_prices)
    assert changed.price(claims) == math.fsum(changed_prices.get(row, 0.0) for row in claims)
    assert (changed.hits > 0) is bool(max_routes)
    assert original.price(claims) == expected

    changed_support = {first: -3.0, higher: 0.0, terminal: 1.25, formerly_free: 7.0}
    new_rows = cache.bind(changed_support)
    assert new_rows.price(claims) == math.fsum(changed_support.get(row, 0.0) for row in claims)
    assert (new_rows.hits > 0) is bool(max_routes)
    assert original.price(claims) == expected
    assert changed.price(claims) == math.fsum(changed_prices.get(row, 0.0) for row in claims)
    assert cache.bind({}).price(claims) == 0.0

    fresh = cache_type(max_routes=max_routes).bind(prices)
    other_claims = frozenset((first, unrelated))
    assert fresh.price(claims) == expected
    assert fresh.price(other_claims) == math.fsum(prices[row] for row in other_claims)
    misses = fresh.misses
    assert fresh.price(claims) == expected
    assert (fresh.misses > misses) is (max_routes < 2)

    # Price insertion order differs from claims order. Preserve fsum's finite-input
    # overflow behavior as well as its ordinary rounded result on a cached route.
    ordered_claims = tuple(claims)
    for values in (
        (1e308, -1e308, -1e308, 1e308, 1e308),
        (1e308, 1e308, -1e308, -1e308, 1e308),
        (1e308, -1e308, 0.0, 1e-200, 0.0),
    ):
        extreme_prices = dict(zip(reversed(ordered_claims), reversed(values)))
        view = cache.bind(extreme_prices)
        try:
            expected_extreme = math.fsum(extreme_prices.get(row, 0.0) for row in claims)
        except OverflowError:
            with pytest.raises(OverflowError):
                view.price(claims)
        else:
            assert view.price(claims) == expected_extreme


@pytest.mark.parametrize(
    "backend,domain",
    [
        ("reference", "adjacent"),
        ("reference", "hex12"),
        ("compact", "adjacent"),
        ("compact", "hex12"),
        ("native-indexed", "adjacent"),
        ("native-indexed", "hex12"),
        # Forward DP is defined only on the twelve-link graph.
        ("forward12-native", "hex12"),
    ],
)
@pytest.mark.parametrize("history", [False, True])
def test_turn_rule_keeps_heading_distinct_arrivals_under_sparse_prices(backend, domain, history):
    """Equal prefixes arriving from different headings must not merge or dominate.

    Mostly zero prices make such prefixes tie on time, lengths and paid rows, as in real
    pricing. Their legal continuations differ, so merging them by waypoint alone loses the
    restricted optimum (dropping the heading from the keys fails here); the search must
    still match an independent exhaustive walk with signed prices and both endpoint roles.
    """
    if backend != "reference":
        pytest.importorskip("numba")
    native = backend.endswith("native") or backend == "native-indexed"
    if native:
        pytest.importorskip("Cython")
    cfg = _cfg(max_ground_delay_s=4.0, max_detour_factor=3.0)
    dest, radius, mode = ((3, 0), 120.0, "full") if domain == "adjacent" else ((3, -1), 480.0, "hex12")
    fg, params = _graph(cfg, dest=dest, overrun=2)
    rows = network_mod.RowIndex()
    strong = history and native
    options = ZetaOptions(
        connection_radius_m=radius, connection_mode=mode, backend="reference" if backend == "reference"
        else "compiled", compiled_loop=native, compiled_history=strong,
        native_state_index=backend in {"native-indexed", "forward12-native"},
        expire_history=history or backend == "forward12-native",
        history_dominance=history or backend == "forward12-native",
        strong_history_dominance=strong or backend == "forward12-native",
        merge_equivalent_histories=strong or backend == "forward12-native",
        merge_shorter_histories=strong or backend == "forward12-native",
        forward_cruise=backend == "forward12-native",
        traversal="forward_dp" if backend == "forward12-native" else "best_first",
        lazy_successors=backend == "compact", max_expansions=None, max_labels=None,
        turn_below_90=True,
    )
    columns = _exhaustive_anyangle_columns(fg, cfg, params, rows, radius, options)
    claims = sorted({row for column in columns for row in column.claims})
    graph = ZetaGraph(fg, cfg, rows, options)
    split = False
    for seed in range(24):
        rng = np.random.default_rng(seed)
        prices = {row: float(rng.choice([-3.0, -1.0, 2.0, 6.0, 100.0]))
                  for row in claims if rng.random() < 0.08}
        expected = max(params.M - c.delay_s - math.fsum(prices.get(r, 0.0) for r in c.claims)
                       for c in columns)
        result = price_zeta(graph, prices, 0.0, params)
        # Guarded equivalent-history merges keep their explicit numerical allowance.
        assert result.complete or (result.reason == "merge_uncertainty"
                                   and 0.0 < result.merge_error_bound < 1e-8)
        assert result.column in columns
        assert result.reduced_cost == pytest.approx(expected, abs=1e-6), seed
        assert expected - 1e-6 <= result.upper_bound <= expected + 1e-5
        split |= result.heading_states > result.waypoint_states
    assert split


@pytest.mark.parametrize("native", [False, True, "indexed"])
@pytest.mark.parametrize("snap", [0.0, 1.0])
@pytest.mark.parametrize("turn", [False, True])
def test_forward_dp_matches_exhaustive_union_prices_and_interrupted_bounds(
    native, snap, turn, monkeypatch,
):
    """A waypoint sweep retains asynchronous histories, signed unions and all pending bounds.

    With the turn rule, labels also carry incoming headings; certificates, caps, deadlines
    and early returns refer to the restricted domain's exhaustive optimum.
    """
    pytest.importorskip("numba")
    if native:
        pytest.importorskip("Cython")
    cfg = _cfg(max_ground_delay_s=4.0, max_detour_factor=2.0)
    fg, params = _graph(cfg, dest=(3, -1), overrun=1)
    rows = network_mod.RowIndex()
    options = ZetaOptions(
        backend="compiled", compiled_loop=bool(native), traversal="forward_dp",
        connection_mode="hex12", forward_cruise=True, arrival_snap_s=snap,
        expire_history=True, history_dominance=True, strong_history_dominance=True,
        compiled_history=bool(native), native_state_index=native == "indexed",
        merge_equivalent_histories=True, merge_shorter_histories=True,
        lattice_distance_bound=True, max_expansions=None, max_labels=None,
        leg_cache=True, persistent_timing_cache=True, turn_below_90=turn,
    )
    columns = _exhaustive_anyangle_columns(fg, cfg, params, rows, 480.0, options)
    assert len(columns) > 2
    if turn:
        free = _exhaustive_anyangle_columns(fg, cfg, params, rows, 480.0,
                                            replace(options, turn_below_90=False))
        assert set(columns) < set(free)
    all_rows = sorted({row for column in columns for row in column.claims})
    prices = {row: (-2.0 if i % 3 else 8.0) for i, row in enumerate(all_rows)}
    graph = ZetaGraph(fg, cfg, rows, options)
    for current, forbidden in ((prices, frozenset()),
                               ({r: -p for r, p in prices.items()}, frozenset()),
                               (prices, frozenset({all_rows[len(all_rows)//2]}))):
        legal = [c for c in columns if c.claims.isdisjoint(forbidden)]
        optimum = max((params.M - c.delay_s - math.fsum(current.get(r, 0.0) for r in c.claims)
                       for c in legal), default=-math.inf)
        result = price_zeta(graph, current, 0.0, params, forbidden_rows=forbidden)
        control = price_zeta(ZetaGraph(fg, cfg, rows, replace(options, traversal="best_first")),
                             current, 0.0, params, forbidden_rows=forbidden)
        assert result.reduced_cost == pytest.approx(optimum, abs=1e-6)
        assert control.reduced_cost == pytest.approx(optimum, abs=1e-6)
        assert optimum - 1e-6 <= result.upper_bound <= optimum + 1e-5
        assert result.column is None or result.column in legal
        for cap in (1, 3, 12):
            capped = ZetaGraph(fg, cfg, rows, replace(options, max_expansions=cap))
            limited = price_zeta(capped, current, 0.0, params, forbidden_rows=forbidden)
            assert limited.upper_bound >= optimum - 1e-6
            assert limited.expanded <= cap
            assert limited.complete or limited.reason == "search_cap"
            capped = ZetaGraph(fg, cfg, rows, replace(options, max_labels=cap))
            limited = price_zeta(capped, current, 0.0, params, forbidden_rows=forbidden)
            assert limited.upper_bound >= optimum - 1e-6
            assert limited.generated <= cap
        _check_price_snap(fg, cfg, rows, params, options, columns, current, forbidden)
        _check_target_cutoff(fg, cfg, rows, params, options, columns, current, forbidden)
    early = ZetaGraph(fg, cfg, rows, replace(options, early_return=True))
    found = price_zeta(early, {}, 0.0, params)
    assert found.column is not None and found.reduced_cost > params.epsilon
    assert found.reason == "improving_column" and not found.complete
    discovered = ZetaGraph(fg, cfg, rows, replace(options, early_return=True))
    discovered.prepare()
    monkeypatch.setattr(discovered, "seed_routes", lambda *_args: ())
    import heapq
    with monkeypatch.context() as no_queue:
        def reject_heap(*_args):
            """The primary forward sweep must never use a priority queue."""
            raise AssertionError("priority queue used by forward DP")
        no_queue.setattr(heapq, "heappush", reject_heap)
        searched = price_zeta(discovered, {}, 0.0, params)
    assert searched.expanded > 0 and searched.reason == "improving_column"
    assert searched.reduced_cost > params.epsilon and searched.column in columns
    proof = price_zeta(early, {}, params.M + 1, params, known_columns=columns)
    assert proof.complete and proof.upper_bound <= params.epsilon
    duplicate = price_zeta(early, prices, 0.0, params, known_columns=columns)
    assert duplicate.reason != "improving_column"
    expired = price_zeta(early, prices, 0.0, params, deadline=time.perf_counter()-1)
    assert not expired.complete and expired.reason == "deadline"
    interrupted_graph = ZetaGraph(fg, cfg, rows, options)
    monkeypatch.setattr(interrupted_graph, "seed_routes", lambda *_args: ())
    real_parts = interrupted_graph.parts
    clock = [0.0]
    def expire_after_edge(*args):
        """Expire the call while a parent still has ungenerated successors."""
        result = real_parts(*args)
        clock[0] = 2.0
        return result
    monkeypatch.setattr(interrupted_graph, "parts", expire_after_edge)
    with monkeypatch.context() as during_batch:
        during_batch.setattr(time, "perf_counter", lambda: clock[0])
        interrupted = price_zeta(interrupted_graph, prices, 0.0, params, deadline=1.0)
    optimum = max(params.M - c.delay_s - math.fsum(prices.get(r, 0.0) for r in c.claims)
                  for c in columns)
    assert interrupted.reason == "deadline" and not interrupted.complete
    assert interrupted.expanded > 0 and interrupted.upper_bound >= optimum - 1e-6


def _check_forward_distances(graph: ZetaGraph, tables: dict) -> None:
    """Check reachable cells and remaining metres by relaxing edges in the flight direction."""
    from freespace_sim.planner.zeta.hub_distance import UNITS

    cells = graph.cells
    for start in cells:
        lengths = {start: 0.0}
        for _ in range(len(cells) - 1):
            for node, length in list(lengths.items()):
                for target in graph.neighbors(node):
                    step = math.dist(graph.point(node), graph.point(target))
                    lengths[target] = min(lengths.get(target, math.inf), length + step)
        for goal, table in tables.items():
            if goal not in lengths:
                assert start not in table
            else:
                assert -1e-10 <= lengths[goal] - table[start] / UNITS <= len(cells) / UNITS


@pytest.mark.parametrize("forward", [False, True])
def test_reverse_distances_on_directed_corridor(forward: bool) -> None:
    """Independent forward relaxations check every goal, hole, isolated cell, and terminal lane."""
    from freespace_sim.planner.zeta.hub_distance import (
        HubDistanceBound,
        prepare_dijkstra,
        reverse_distances,
    )

    cfg = _cfg()
    fg, params = _graph(cfg, dest=(3, 0))
    cells = frozenset({(0, 0), (0, 1), (1, 1), (2, 1), (2, 0), (3, 0), (7, 0)})
    options = ZetaOptions(connection_mode="hex12", forward_cruise=forward, hub_distance=True)
    graph = ZetaGraph(replace(fg, corridor_cells=cells), cfg, network_mod.RowIndex(), options)
    assert not prepare_dijkstra(graph, deadline=0.0)
    assert not graph._hub_distance_tables
    _check_forward_distances(graph, {goal: reverse_distances(graph, goal, None) for goal in cells})
    bound = HubDistanceBound(graph, 0.001, 0.0)
    assert bound.remaining((0, 0), (3, 0)) > 0 and not bound.tables
    live = HubDistanceBound(graph, 0.001, None)
    first = live.remaining((0, 0), (3, 0))
    later = HubDistanceBound(graph, 0.003, None)
    assert first - later.remaining((0, 0), (3, 0)) == pytest.approx(0.002)
    assert live.remaining((7, 0), (3, 0)) == math.inf

    wider_cells = cells | {(12, 0)}
    for wider_opts in (
        replace(options, connection_mode="hex12_long"),
        replace(options, connection_mode="full", connection_radius_m=480.0),
    ):
        wider = ZetaGraph(
            replace(fg, corridor_cells=wider_cells), cfg, network_mod.RowIndex(), wider_opts
        )
        assert wider.prepare()
        assert wider._cells == wider_cells and wider._hub_distance_tables
        _check_forward_distances(wider, wider._hub_distance_tables)
        wider_bound = HubDistanceBound(wider, 0.001, None)
        assert wider_bound.remaining((12, 0), (3, 0)) == math.inf
        if not forward and wider_opts.connection_mode == "full":
            assert wider_bound.remaining((7, 0), (3, 0)) == pytest.approx(480.0)
        else:
            assert wider_bound.remaining((7, 0), (3, 0)) == math.inf
        assert wider_bound.remaining((0, 0), (3, 0)) >= math.dist(wider.point((0, 0)), wider.point((3, 0)))

    disabled = ZetaGraph(
        replace(fg, corridor_cells=cells), cfg, network_mod.RowIndex(), replace(options, hub_distance=False),
    )
    assert disabled.prepare()
    assert disabled._cells == cells and not disabled._hub_distance_tables

    fg_isolated, params_isolated = _graph(cfg, dest=(7, 0))
    isolated_fg = replace(fg_isolated, corridor_cells=cells)
    for backend, native in (("reference", False), ("compiled", False), ("compiled", True)):
        if backend == "compiled":
            pytest.importorskip("numba")
        if native:
            pytest.importorskip("Cython")
        for cap in (None, 1):
            iso_opts = replace(
                options, backend=backend, compiled_loop=native, max_labels=cap
            )
            res = price_zeta(
                ZetaGraph(isolated_fg, cfg, network_mod.RowIndex(), iso_opts),
                {},
                0.0,
                params_isolated,
            )
            assert res.generated == 0 and res.expanded == 0
            assert res.complete and res.reason == "infeasible" and res.upper_bound == -math.inf

    fg_hub, params_hub = _graph(cfg, dest=(6, 0), overrun=1)
    terminal = Terminal("hub", radius=80.0)
    request = replace(fg_hub.request, dest_terminal=terminal)
    flight = build_flight_graph(request, cfg, [(request.dest, terminal)], params_hub)
    hub_rows = network_mod.RowIndex({terminal.id: terminal.capacity})
    hub_graph = ZetaGraph(
        replace(flight, dest_lanes=flight.dest_lanes[::-1]),
        cfg,
        hub_rows,
        options,
    )
    assert prepare_dijkstra(hub_graph)
    goals = {goal for _, goal in hub_graph.destinations}
    assert len(goals) > 1
    tables = HubDistanceBound(hub_graph, 0.0, None).tables
    assert tables.keys() == goals
    _check_forward_distances(hub_graph, tables)

    blocked_goal = flight.dest_lanes[0].cell
    partial_cells = frozenset(flight.corridor_cells) - {blocked_goal}
    assert any(lane.cell in partial_cells for lane in flight.dest_lanes[1:])
    partial_flight = replace(flight, corridor_cells=partial_cells)
    partial_hub = ZetaGraph(partial_flight, cfg, hub_rows, options)
    partial_bound = HubDistanceBound(partial_hub, 0.0, None)
    assert partial_bound.remaining(flight.origin_cell, blocked_goal) == math.inf
    assert any(
        math.isfinite(partial_bound.remaining(flight.origin_cell, lane.cell))
        for lane in flight.dest_lanes[1:]
        if lane.cell != blocked_goal
    )
    for backend, native in (("reference", False), ("compiled", True)):
        if backend == "compiled":
            pytest.importorskip("numba")
        if native:
            pytest.importorskip("Cython")
        on_opts = replace(
            options, backend=backend, compiled_loop=native, lattice_distance_bound=True
        )
        off_opts = replace(on_opts, hub_distance=False)
        hub_on = price_zeta(ZetaGraph(partial_flight, cfg, hub_rows, on_opts), {}, 0.0, params_hub)
        hub_off = price_zeta(
            ZetaGraph(partial_flight, cfg, hub_rows, off_opts), {}, 0.0, params_hub
        )
        assert hub_on.complete and hub_on.column is not None
        assert hub_on.column.cell_path[-1] != blocked_goal
        assert hub_on.reduced_cost == pytest.approx(hub_off.reduced_cost, abs=1e-9)
        assert hub_on.upper_bound == pytest.approx(hub_off.upper_bound, abs=1e-9)


def _endpoint_dp_corridor_graph(
    *,
    dest_q: int = 18,
    dest_r: int = 0,
    max_ground_delay_s: float = 36.0,
    overrun_hops: int = 6,
    price_snap: bool = True,
    endpoint_dp_after: int = 6,
    table_handoff: bool = True,
    connection_mode: str = "hex12",
    connection_radius_m: float = 480.0,
    forward_cruise: bool = False,
    direction: str = "outbound",
    customer_offset: tuple[float, float] = (0.0, 0.0),
    require_cython: bool = True,
) -> tuple[ZetaGraph, ColGenParams]:
    """Build an outbound or inbound ZetaGraph exercising Endpoint DP and SuffixTableBound."""
    pytest.importorskip("numba")
    if require_cython:
        pytest.importorskip("Cython")
    cfg = SimConfig(
        planner="colgen",
        flight_levels_m=(100.0,),
        airspace_ceiling_m=125.0,
        region_size_m=(30_000.0, 30_000.0),
        terminal_airspace_always_active=True,
        max_ground_delay_s=max_ground_delay_s,
        max_detour_factor=4.0,
    )

    def pt(cell: tuple[int, int]):
        """Map axial hex coordinates into the test region on the ground plane."""
        x, y = hg.hex_center(*cell, hg.circumradius(cfg))
        return vec(x + 6_000.0, y + 6_000.0, cfg.ground_level_m)

    hub = Terminal("endpoint_dp_hub#0", capacity=40, radius=180.0)
    customer_pt = pt((dest_q, dest_r)) + vec(*customer_offset, 0.0)
    if direction == "outbound":
        req = FlightRequest(101, pt((0, 0)), customer_pt, 200.0, 200.0, origin_terminal=hub, dest_terminal=None)
        terms = [(req.origin, hub)]
    else:
        req = FlightRequest(202, customer_pt, pt((0, 0)), 200.0, 200.0, origin_terminal=None, dest_terminal=hub)
        terms = [(req.dest, hub)]
    params = ColGenParams(
        solver="highs",
        turn_below_90=True,
        zeta_pricing_gain_stop=0.001,
        max_air_overrun_hops=overrun_hops,
    )
    fg = build_flight_graph(req, cfg, terms, params)
    row_index = network_mod.RowIndex()
    row_index.register_terminal(hub)
    opts = ZetaOptions(
        connection_mode=connection_mode,
        connection_radius_m=connection_radius_m,
        forward_cruise=forward_cruise,
        traversal="best_first",
        lattice_distance_bound=True,
        hub_distance=True,
        lazy_successors=True,
        expire_history=True,
        history_dominance=True,
        strong_history_dominance=True,
        history_group_skips=True,
        merge_equivalent_histories=True,
        merge_shorter_histories=True,
        backend="compiled",
        compiled_loop=True,
        compiled_history=True,
        route_coverage_cache=True,
        compiled_route_coverage=True,
        native_state_index=True,
        leg_cache=True,
        persistent_timing_cache=True,
        arrival_snap_s=1.0,
        speed_fraction=0.05,
        early_return=True,
        turn_below_90=True,
        price_snap=price_snap,
        queue_destination_check=True,
        endpoint_dp_check=True,
        endpoint_dp_after=endpoint_dp_after,
        endpoint_dp_table_handoff=table_handoff,
    )
    return ZetaGraph(fg, cfg, row_index, opts), params


def _replay_prefix_states(
    graph: ZetaGraph,
    col: Column,
    search_prices: dict[RowKey, float],
    row_table: object,
) -> list[dict[str, object]]:
    """Replay Zeta*'s exact prefix timestamps, lengths, positive subtotals, and live paid arrays along col."""
    from freespace_sim.planner.zeta.timing import edge_end_times
    from freespace_sim.volumes import Volume4D

    cfg, fg = graph.cfg, graph.fg
    lane_steps = 0 if col.origin_lane_idx is None else dict((oi, steps) for oi, _, steps in graph.origins)[col.origin_lane_idx]
    ground = float((col.departure_step - fg.base_step) * cfg.dt_s)
    fold_m = graph.fold_length(col.origin_lane_idx, col.dest_lane_idx)
    goal = col.cell_path[-1]
    context_tuple = (col.departure_step, col.origin_lane_idx, col.dest_lane_idx, goal, ground, fold_m)

    row_ends = np.asarray([(r.step + 1) * cfg.dt_s for r in row_table.rows], dtype=np.float64)
    origin_rows = graph.rows(graph.endpoint(True, col.departure_step * cfg.dt_s))
    live_ids = sorted(row_table.ids[r] for r in origin_rows if r in search_prices)
    positive = math.fsum(search_prices[r] for r in origin_rows if search_prices.get(r, 0.0) > 0.0)
    stamp = float((col.departure_step + fg.takeoff_steps[0] + lane_steps) * cfg.dt_s)
    length = 0.0

    states: list[dict[str, object]] = [dict(
        step_idx=0, cell=col.cell_path[0], context=context_tuple, stamp=stamp, length=length,
        positive=positive, paid=np.asarray(live_ids, dtype=np.int64), terminal=False, first=True, heading=0,
    )]
    seen_ever = set(live_ids)
    n_links = len(col.cell_path) - 1
    for k in range(n_links):
        u, v = col.cell_path[k], col.cell_path[k + 1]
        is_first = k == 0
        is_terminal = k == n_links - 1
        parts = graph.parts(u, v, is_first, is_terminal)
        assert parts is not None
        ds = tuple(p.duration for p in parts)
        cur = stamp
        edge_ids: set[int] = set()
        for part, end_t in zip(
            parts, edge_end_times(stamp, ds, graph.options.arrival_snap_s, graph.options.speed_fraction), strict=True,
        ):
            vol = Volume4D(part.shape, cur - cfg.time_buffer_s, end_t + cfg.time_buffer_s, terminal_id=part.terminal_id)
            for r in graph.rows(vol):
                if r in search_prices:
                    edge_ids.add(row_table.ids[r])
            length += part.length
            cur = end_t
        stamp = cur
        new_ids = edge_ids - set(live_ids)
        assert new_ids.isdisjoint(seen_ever)
        positive += math.fsum(row_table.positive[i] for i in sorted(new_ids))
        seen_ever.update(new_ids)
        merged = sorted(set(live_ids) | new_ids)
        cutoff = stamp - max(0.0, cfg.time_buffer_s)
        live_ids = [i for i in merged if row_ends[i] > cutoff]
        heading = 0 if is_terminal or graph.turns is None else graph.turns.heading(u, v)
        states.append(dict(
            step_idx=k + 1, cell=v, context=context_tuple, stamp=stamp, length=length,
            positive=positive, paid=np.asarray(live_ids, dtype=np.int64),
            terminal=is_terminal, first=False, heading=heading,
        ))
    return states


@pytest.mark.parametrize("use_snap", [False, True])
def test_endpoint_dp_suffix_table_no_double_counting_and_price_snap_admissibility(use_snap: bool) -> None:
    """Shared (Link L-1, Link L) and (Link L, hover) rows must be charged once across expired and snapped prefixes."""
    from freespace_sim.planner.zeta.compact import _RowTable
    from freespace_sim.planner.zeta.endpoint_dp import build_suffix_table_bound
    from freespace_sim.planner.zeta.price_floor import prepare_price_floor, snap_prices

    graph, params = _endpoint_dp_corridor_graph(price_snap=use_snap)
    model = cost_model(graph.cfg, params)
    seed = graph.seed_columns(params)[0]
    intent = graph.intent(seed)
    assert len(intent.volumes) >= 10

    early_rows = sorted(r for r in graph.rows(intent.volumes[2]) if r.kind == "cell")
    interior_rows = {r for r in graph.rows(intent.volumes[5]) if r.kind == "cell"}
    pre_final_rows = {r for r in graph.rows(intent.volumes[-3]) if r.kind == "cell"}
    final_link_rows = {r for r in graph.rows(intent.volumes[-2]) if r.kind == "cell"}
    hover_rows = {r for r in graph.rows(intent.volumes[-1]) if r.kind == "cell"}

    shared_pre_and_final = sorted(pre_final_rows & final_link_rows)
    shared_final_and_hover = sorted((final_link_rows & hover_rows) - set(shared_pre_and_final))
    hover_only = sorted(hover_rows - final_link_rows - pre_final_rows)
    interior_only = sorted(interior_rows - pre_final_rows - final_link_rows - hover_rows - set(early_rows))
    assert early_rows and shared_pre_and_final and shared_final_and_hover and len(hover_only) >= 2 and interior_only

    r_early = early_rows[0]
    r_interior = interior_only[0]
    r_pre_final = shared_pre_and_final[0]
    r_final_hover = shared_final_and_hover[0]
    r_hover_only = hover_only[0]
    r_hover_sub_eps = hover_only[1]

    exact_prices: dict[RowKey, float] = {
        r_early: 9.5,
        r_interior: 15.0,
        r_pre_final: 25.0,
        r_final_hover: 30.0,
        r_hover_only: 12.0,
    }
    if use_snap:
        exact_prices[r_hover_sub_eps] = 4e-7
    for dt_step in range(1, 25):
        cand_fh = RowKey(("cell", r_final_hover[1], r_final_hover[2], r_final_hover[3], r_final_hover.step + dt_step))
        if cand_fh not in seed.claims:
            exact_prices[cand_fh] = 30.0
        cand_ho = RowKey(("cell", r_hover_only[1], r_hover_only[2], r_hover_only[3], r_hover_only.step + dt_step))
        if cand_ho not in seed.claims:
            exact_prices[cand_ho] = 12.0

    search_prices = dict(exact_prices)
    if use_snap:
        search_prices, snap = snap_prices(exact_prices, params.epsilon)
        assert snap.rows >= 1 and snap.positive_mass > 0.0

    bound = build_suffix_table_bound(graph, exact_prices, model, margin=220.0)
    assert bound is not None
    assert r_pre_final in bound.suffix_keys and r_pre_final not in bound.sink_keys
    assert r_final_hover in bound.suffix_keys and r_final_hover in bound.sink_keys
    assert r_hover_only in bound.suffix_keys and r_hover_only in bound.sink_keys
    assert r_interior not in bound.suffix_keys and r_early not in bound.suffix_keys

    row_table = _RowTable(search_prices, frozenset())
    neg, err = prepare_price_floor(search_prices.values())
    bound.bind(row_table.rows, search_prices, neg, err, tol=1e-7)

    # Verify _numpy_exact_indexed_sum against float(prices[paid].sum()) across block-128 / 8-lane edges.
    from freespace_sim.planner.zeta.endpoint_dp import INF, _numpy_exact_indexed_sum

    rng_sum = np.random.default_rng(17)
    base_prices = np.empty(600, dtype=np.float64)
    for i in range(600):
        base_prices[i] = (-0.0 if i % 2 else 0.0) if i % 5 == 0 else float(rng_sum.uniform(1e-12, 1e6))
    for n_items in (0, 1, 7, 8, 9, 15, 16, 127, 128, 129, 255, 256, 257, 513):
        perm_ids = np.asarray(rng_sum.choice(600, size=n_items, replace=False), dtype=np.int64)
        got_s = float(_numpy_exact_indexed_sum(base_prices, perm_ids, 0, n_items))
        exp_s = float(base_prices[perm_ids].sum())
        assert got_s == exp_s and math.copysign(1.0, got_s) == math.copysign(1.0, exp_s), n_items

    def _ref_py_floor_ids(cell, ctx_t, stamp, length, pos_paid, paid, terminal, first, heading):
        """Independent pure-Python reference matching main's pre-Stage-4 SuffixTableBound.floor_ids."""
        dep, oi, di, goal, ground, fold_m = ctx_t
        lane_fold = bound.lane_fold_m.get(oi)
        exact_fold = bound.pair_fold_m.get((oi, di, goal))
        if exact_fold is None or lane_fold is None or fold_m is None or dep > bound.last_departure:
            return -math.inf
        if not (math.isfinite(stamp) and math.isfinite(length) and math.isfinite(pos_paid)):
            return -math.inf
        r_stamp = round(stamp)
        if abs(stamp - r_stamp) > 1e-9:
            return -math.inf
        tick = int(r_stamp) - bound.base_tick
        if tick < 0 or tick >= bound.ticks:
            return -math.inf
        if terminal:
            if cell != goal:
                return -math.inf
            raw_units = int(bound.sink_units[tick])
            withheld = bound._withheld_sink_units
            row_prices = bound._sink_row_prices
            active_fold = exact_fold
        else:
            dp_node = bound.cell_ids.get(cell)
            if dp_node is None:
                return -math.inf
            if first:
                first_arr = bound.first_step_table.get(dp_node)
                raw_units = (
                    int(first_arr[tick]) if first_arr is not None else int(bound.table[tick, dp_node].min())
                )
            else:
                dp_h = heading - 1
                if dp_h < 0 or dp_h >= bound.n_headings:
                    return -math.inf
                raw_units = int(bound.table[tick, dp_node, dp_h])
            withheld = bound._withheld_suffix_units
            row_prices = bound._suffix_row_prices
            active_fold = lane_fold
        if raw_units >= INF:
            return math.inf if length <= bound.max_length + 1e-7 else -math.inf
        eff_units = raw_units - withheld if raw_units > withheld else 0
        if len(paid) == 0:
            interior_pos = pos_paid if pos_paid > 0.0 else 0.0
        else:
            ov = float(row_prices[paid].sum())
            if ov <= 0.0:
                interior_pos = pos_paid if pos_paid > 0.0 else 0.0
            else:
                ov_up = ov + (len(paid) + 2) * math.ulp(ov)
                interior_pos = (
                    max(0.0, math.nextafter(pos_paid - ov_up, -math.inf)) if pos_paid > ov_up else 0.0
                )
        s1 = math.nextafter(length + active_fold, -math.inf)
        delta_m = math.nextafter(s1 - bound.reference, -math.inf)
        coeff = bound.coeff_pos if delta_m >= 0.0 else bound.coeff_neg
        air_off = math.nextafter(coeff * delta_m, -math.inf)
        rem_val = math.nextafter(eff_units * bound.quantum, -math.inf)
        total = math.nextafter(ground + air_off, -math.inf)
        total = math.nextafter(total + rem_val, -math.inf)
        total = math.nextafter(total + interior_pos, -math.inf)
        total = math.nextafter(total + bound._negative, -math.inf)
        total = math.nextafter(total - bound._combined_guard, -math.inf)
        return total if math.isfinite(total) else -math.inf

    snapped_cost = seed.delay_s + math.fsum(search_prices.get(r, 0.0) for r in seed.claims)
    exact_cost = seed.delay_s + math.fsum(exact_prices.get(r, 0.0) for r in seed.claims)
    states = _replay_prefix_states(graph, seed, search_prices, row_table)
    assert row_table.ids[r_early] not in set(states[-2]["paid"].tolist())  # type: ignore[union-attr]
    assert row_table.ids[r_pre_final] in set(states[-2]["paid"].tolist())  # type: ignore[union-attr]
    assert row_table.ids[r_final_hover] in set(states[-1]["paid"].tolist())  # type: ignore[union-attr]

    extra_cells = tuple(dict.fromkeys(
        [*(s["cell"] for s in states), states[0]["context"][3], (999, 999)]  # type: ignore[index]
    ))
    extra_contexts = [states[0]["context"]]  # type: ignore[list-item]
    bound.bind_search_tables(extra_cells, extra_contexts)  # type: ignore[arg-type]
    cell_idx = {c: i for i, c in enumerate(extra_cells)}

    import importlib.util
    native_sb = None
    if importlib.util.find_spec("Cython") is not None:
        import sys
        from freespace_sim.planner.zeta.native import prepare_compiled_loop

        native_mod_name, _ = prepare_compiled_loop()
        native_sb = sys.modules[native_mod_name]._NativeSuffixBound(bound, extra_contexts, extra_cells)

    floors = [
        bound.floor_ids(
            s["cell"], s["context"], s["stamp"], s["length"], s["positive"],  # type: ignore[arg-type]
            s["paid"], s["terminal"], s["first"], s["heading"],  # type: ignore[arg-type]
        )
        for s in states
    ]
    for s, fl in zip(states, floors, strict=True):
        ref = _ref_py_floor_ids(
            s["cell"], s["context"], s["stamp"], s["length"], s["positive"],
            s["paid"], s["terminal"], s["first"], s["heading"],
        )
        flt = bound.floor_indexed(
            cell_idx[s["cell"]], 0, s["stamp"], s["length"], s["positive"],  # type: ignore[arg-type,index]
            s["paid"], s["terminal"], s["first"], s["heading"],  # type: ignore[arg-type]
        )
        assert fl == ref and flt == ref
        if native_sb is not None:
            assert native_sb.floor_at(
                cell_idx[s["cell"]], 0, s["stamp"], s["length"], s["positive"],  # type: ignore[arg-type,index]
                s["paid"], s["terminal"], s["first"], s["heading"],  # type: ignore[arg-type]
            ) == ref
    # Exercise out-of-scope, off-goal terminal, bad heading, and non-integer stamp parity.
    s0 = states[0]
    for bad_cell, bad_stamp, bad_term, bad_first, bad_hdg in (
        ((999, 999), s0["stamp"], False, False, s0["heading"]),
        (s0["cell"], float(bound.base_tick - 5), False, True, 0),
        (s0["cell"], float(s0["stamp"]) + 0.25, False, True, 0),  # type: ignore[operator]
        (s0["cell"], s0["stamp"], True, False, 0),
        (s0["cell"], s0["stamp"], False, False, -1),
    ):
        fl_bad = bound.floor_ids(
            bad_cell, s0["context"], bad_stamp, s0["length"], s0["positive"],  # type: ignore[arg-type]
            s0["paid"], bad_term, bad_first, bad_hdg,  # type: ignore[arg-type]
        )
        assert fl_bad == _ref_py_floor_ids(
            bad_cell, s0["context"], bad_stamp, s0["length"], s0["positive"],
            s0["paid"], bad_term, bad_first, bad_hdg,
        ) == bound.floor_indexed(
            cell_idx.get(bad_cell, -1), 0, bad_stamp, s0["length"], s0["positive"],  # type: ignore[arg-type]
            s0["paid"], bad_term, bad_first, bad_hdg,  # type: ignore[arg-type]
        )
        if native_sb is not None:
            assert native_sb.floor_at(
                cell_idx.get(bad_cell, -1), 0, bad_stamp, s0["length"], s0["positive"],  # type: ignore[arg-type]
                s0["paid"], bad_term, bad_first, bad_hdg,  # type: ignore[arg-type]
            ) == fl_bad
    for idx, fl in enumerate(floors):
        assert fl <= snapped_cost, f"Overshot snapped_cost at step {idx}: {fl} > {snapped_cost}"
        assert fl <= exact_cost
    if not use_snap:
        assert floors[-2] == pytest.approx(exact_cost, abs=1e-4)
        assert floors[-1] == pytest.approx(exact_cost, abs=1e-4)


def test_endpoint_dp_checkpoint_settles_one_leg_two_end_and_declines_outside_envelope() -> None:
    """Endpoint DP must settle 1-leg/2-end cases at the checkpoint and fall back cleanly when unsupported."""
    from freespace_sim.planner.zeta.endpoint_dp import run_endpoint_dp_check
    from freespace_sim.planner.zeta.model import SearchSettings

    graph, params = _endpoint_dp_corridor_graph(dest_q=22, max_ground_delay_s=16.0, endpoint_dp_after=4)
    model = cost_model(graph.cfg, params)
    seeds = graph.seed_columns(params)
    seed0 = seeds[0]
    base_dep = seed0.departure_step
    departures = [
        c for d in range(base_dep, base_dep + 5)
        if (c := graph.canonical_column(replace(seed0, departure_step=d), model)) is not None
    ]
    assert len(departures) == 5

    # Case 1: 1-leg improving_column when early departures hit landing congestion and dep+4 is clear.
    hover_last = graph.intent(departures[-1]).volumes[-1]
    h_cell = next(r for r in sorted(graph.rows(hover_last)) if r.kind == "cell")
    min_last_step = min(r.step for r in departures[-1].claims if r.kind == "cell" and r[1:4] == h_cell[1:4])
    landing_duals = {
        RowKey(("cell", h_cell[1], h_cell[2], h_cell[3], step_idx)): 50.0
        for step_idx in range(max(0, min_last_step - 25), min_last_step)
    }
    pi_improve = params.M - (departures[-1].delay_s + 5.0)
    res_improve = price_zeta(graph, landing_duals, pi_improve, params, known_columns=(departures[0],))
    assert res_improve.reason == "improving_column" and res_improve.column is not None
    assert res_improve.expanded == 4 and res_improve.endpoint_dp_checks == 1 and res_improve.endpoint_dp_stops == 1
    assert res_improve.reduced_cost >= 5.0 - 1e-6

    # Case 2: 2-end adaptive escalation certifies no_improvement when early departures hit landing
    # congestion and the late departure hits first-two-link takeoff congestion across all exit lanes.
    two_end_duals = dict(landing_duals)
    takeoff_rows: list[RowKey] = []
    for s in seeds:
        s_late = graph.canonical_column(replace(s, departure_step=base_dep + 4), model)
        if s_late is None:
            continue
        for vol in graph.intent(s_late).volumes[1:3]:
            for row in sorted(graph.rows(vol)):
                if row.kind == "cell" and row not in landing_duals:
                    takeoff_rows.append(row)
                    for dt_step in range(-4, 6):
                        two_end_duals[RowKey(("cell", row[1], row[2], row[3], max(0, row.step + dt_step)))] = 40.0
    assert takeoff_rows
    margin_two_end = departures[-1].delay_s + 1.2
    outcome_two_end = run_endpoint_dp_check(
        graph,
        two_end_duals,
        SearchSettings(model, params.epsilon, margin_two_end, gain_stop=params.zeta_pricing_gain_stop),
    )
    assert outcome_two_end.two_end_used is True and outcome_two_end.upper_gain <= params.epsilon
    pi_two_end = params.M - margin_two_end
    res_two_end = price_zeta(graph, two_end_duals, pi_two_end, params, known_columns=tuple(departures))
    assert res_two_end.complete and res_two_end.reason == "no_improvement"
    assert res_two_end.upper_bound <= params.epsilon
    assert res_two_end.expanded == 4 and res_two_end.endpoint_dp_checks == 1 and res_two_end.endpoint_dp_stops == 1

    # Case 3: negative dual price declines Endpoint DP cleanly without altering ordinary Zeta* output.
    neg_duals = {**landing_duals, takeoff_rows[0]: -0.25}
    res_declined = price_zeta(graph, neg_duals, pi_improve, params, known_columns=(departures[0],))
    graph_off = ZetaGraph(graph.fg, graph.cfg, graph.row_index, replace(graph.options, endpoint_dp_check=False))
    res_control = price_zeta(graph_off, neg_duals, pi_improve, params, known_columns=(departures[0],))
    assert res_declined.endpoint_dp_checks == 1 and res_declined.endpoint_dp_stops == 0
    assert res_declined.endpoint_dp_handoffs == 0
    assert (res_declined.column, res_declined.reason, res_declined.expanded) == (
        res_control.column, res_control.reason, res_control.expanded,
    )


def test_endpoint_dp_table_handoff_reorders_queue_and_matches_worker_pool() -> None:
    """Table handoff must prune congested early holds, find a mid-route detour with shared suffix rows, and match in workers."""
    from freespace_sim.planner.colgen.zeta_pool import ZetaPricingPool

    graph, params = _endpoint_dp_corridor_graph(dest_q=22, max_ground_delay_s=24.0, overrun_hops=6, endpoint_dp_after=6)
    model = cost_model(graph.cfg, params)
    seed0 = graph.seed_columns(params)[0]
    base_dep = seed0.departure_step
    straight_cells = seed0.cell_path
    mid_q, mid_r = straight_cells[10]

    winning_col = None
    bypass_row = mid_r - 1
    cells_set = set(graph.cells)
    for cand_mid, row_choice in (
        ([(mid_q - 2, mid_r), (mid_q, mid_r - 1), (mid_q + 1, mid_r - 1), (mid_q + 2, mid_r)], mid_r - 1),
        ([(mid_q - 2, mid_r), (mid_q - 1, mid_r + 1), (mid_q, mid_r + 1), (mid_q + 2, mid_r)], mid_r + 1),
    ):
        p = (
            straight_cells[: straight_cells.index((mid_q - 2, mid_r))]
            + tuple(cand_mid)
            + straight_cells[straight_cells.index((mid_q + 2, mid_r)) + 1 :]
        )
        if all(c in cells_set for c in p):
            c_try = graph.canonical_column(Column(101, base_dep + 5, 0, seed0.origin_lane_idx, None, p, 0.0), model)
            if c_try is not None:
                winning_col = c_try
                bypass_row = row_choice
                break
    assert winning_col is not None

    duals: dict[RowKey, float] = {}
    win_intent = graph.intent(winning_col)
    shared_fh = sorted(
        {r for r in graph.rows(win_intent.volumes[-2]) if r.kind == "cell"}
        & {r for r in graph.rows(win_intent.volumes[-1]) if r.kind == "cell"}
    )
    assert shared_fh
    rfh = shared_fh[0]
    min_win_step = min(r.step for r in winning_col.claims if r.kind == "cell" and r[1:4] == rfh[1:4])
    # Shared (final Link L ∩ customer hover) charge across all late arrivals: double-counting this
    # 13-bin hover overlap would add >= +26.0 and falsely prune winning_col.
    for step_idx in range(min_win_step, min_win_step + 45):
        duals[RowKey(("cell", rfh[1], rfh[2], rfh[3], step_idx))] = 2.0
    # Heavy early landing congestion so departures < base_dep + 5 are pruned upon table handoff.
    for step_idx in range(max(0, min_win_step - 35), min_win_step):
        duals[RowKey(("cell", rfh[1], rfh[2], rfh[3], step_idx))] = 60.0
    # Mid-route interior congestion across q == mid_q outside the bypass row so Endpoint DP's
    # straight 1-leg witness fails to improve and hands off its table to Zeta*.
    for r_off in range(-5, 6):
        if mid_r + r_off == bypass_row:
            continue
        for step_idx in range(base_dep, min_win_step + 25):
            cand = RowKey(("cell", mid_q, mid_r + r_off, rfh[3], step_idx))
            if cand not in winning_col.claims:
                duals[cand] = 25.0

    win_total = winning_col.delay_s + math.fsum(duals.get(r, 0.0) for r in winning_col.claims)
    pi_f = params.M - (win_total + 1.0)
    known = tuple(
        c for d in range(base_dep, base_dep + 6)
        if (c := graph.canonical_column(replace(seed0, departure_step=d), model)) is not None
    )

    serial = price_zeta(graph, duals, pi_f, params, known_columns=known)
    assert serial.reason == "improving_column" and serial.column is not None
    assert serial.endpoint_dp_checks == 1 and serial.endpoint_dp_stops == 0 and serial.endpoint_dp_handoffs == 1
    assert serial.reduced_cost >= 1.0 - 1e-6
    assert serial.bound_pruned > 0

    no_handoff_graph = ZetaGraph(
        graph.fg, graph.cfg, graph.row_index, replace(graph.options, endpoint_dp_table_handoff=False),
    )
    no_handoff = price_zeta(no_handoff_graph, duals, pi_f, params, known_columns=known)
    assert no_handoff.endpoint_dp_checks == 1 and no_handoff.endpoint_dp_handoffs == 0
    assert serial.expanded < no_handoff.expanded

    uncompiled_graph = ZetaGraph(
        graph.fg,
        graph.cfg,
        graph.row_index,
        replace(
            graph.options,
            compiled_search=False,
            compiled_loop=False,
            compiled_history=False,
            compiled_route_coverage=False,
            native_state_index=False,
        ),
    )
    uncompiled = price_zeta(uncompiled_graph, duals, pi_f, params, known_columns=known)
    assert uncompiled.endpoint_dp_handoffs == 1 and uncompiled.reason == "improving_column"
    assert uncompiled.reduced_cost == pytest.approx(serial.reduced_cost, abs=1e-6)

    fid = graph.fg.request.flight_id
    with ZetaPricingPool({fid: graph}, replace(params, n_pricing_workers=1)) as pool:
        sweep = pool.run_sweep(duals, {fid: pi_f}, {fid: known})
    assert sweep.complete and sweep.failure is None
    ((returned_fid, worker),) = sweep.results
    assert returned_fid == fid
    assert (
        worker.column, worker.reduced_cost, worker.upper_bound,
        worker.expanded, worker.generated, worker.reason,
        worker.endpoint_dp_checks, worker.endpoint_dp_handoffs,
    ) == (
        serial.column, serial.reduced_cost, serial.upper_bound,
        serial.expanded, serial.generated, serial.reason,
        serial.endpoint_dp_checks, serial.endpoint_dp_handoffs,
    )
    assert sweep.flight_records[0]["endpoint_dp_handoffs"] == 1
    assert sweep.flight_records[0]["endpoint_dp_s"] == worker.endpoint_dp_s > 0.0


@pytest.mark.parametrize(
    "connection_mode,connection_radius_m,forward_cruise",
    [
        ("hex12", 480.0, True),
        ("full", 240.0, True),
        ("hex12_long", 320.0, True),
        ("primitive", 435.0, True),
        ("full", 480.0, True),
    ],
    ids=["forward12", "forward240", "forward_long", "prim433", "forward480"],
)
def test_endpoint_dp_and_hub_distance_support_forward_wider_walks(
    connection_mode: str, connection_radius_m: float, forward_cruise: bool,
) -> None:
    """Endpoint DP, SuffixTableBound, and hub_distance remain sound and active on forward240/480."""
    from freespace_sim.planner.zeta.compact import _RowTable
    from freespace_sim.planner.zeta.endpoint_dp import build_suffix_table_bound, run_endpoint_dp_check
    from freespace_sim.planner.zeta.model import SearchSettings
    from freespace_sim.planner.zeta.price_floor import prepare_price_floor

    graph, params = _endpoint_dp_corridor_graph(
        dest_q=24,
        max_ground_delay_s=16.0,
        overrun_hops=4,
        price_snap=False,
        endpoint_dp_after=4,
        connection_mode=connection_mode,
        connection_radius_m=connection_radius_m,
        forward_cruise=forward_cruise,
    )
    assert graph.prepare() and graph._hub_distance_tables
    if connection_mode == "primitive":
        assert all(math.gcd(abs(q), abs(r)) == 1 for q, r in graph._offsets)
        assert {q * q + q * r + r * r for q, r in graph._offsets} <= {1, 3, 7, 13}
    model = cost_model(graph.cfg, params)
    seeds = graph.seed_columns(params)
    seed0 = seeds[0]
    base_dep = seed0.departure_step
    departures = [
        c for d in range(base_dep, base_dep + 5)
        if (c := graph.canonical_column(replace(seed0, departure_step=d), model)) is not None
    ]
    assert len(departures) == 5

    hover_last = graph.intent(departures[-1]).volumes[-1]
    h_cell = next(r for r in sorted(graph.rows(hover_last)) if r.kind == "cell")
    min_last_step = min(r.step for r in departures[-1].claims if r.kind == "cell" and r[1:4] == h_cell[1:4])
    landing_duals = {
        RowKey(("cell", h_cell[1], h_cell[2], h_cell[3], step_idx)): 50.0
        for step_idx in range(max(0, min_last_step - 25), min_last_step)
    }

    # 1. SuffixTableBound is admissible along every prefix state of the seed column.
    margin = departures[-1].delay_s + 5.0
    bound = build_suffix_table_bound(graph, landing_duals, model, margin=margin)
    assert bound is not None
    row_table = _RowTable(landing_duals, frozenset())
    neg, err = prepare_price_floor(landing_duals.values())
    bound.bind(row_table.rows, landing_duals, neg, err, tol=1e-7)
    exact_cost = departures[-1].delay_s + math.fsum(landing_duals.get(r, 0.0) for r in departures[-1].claims)
    for st in _replay_prefix_states(graph, departures[-1], landing_duals, row_table):
        fl = bound.floor_ids(
            st["cell"], st["context"], st["stamp"], st["length"], st["positive"],  # type: ignore[arg-type]
            st["paid"], st["terminal"], st["first"], st["heading"],  # type: ignore[arg-type]
        )
        assert fl <= exact_cost + 1e-9

    # 2. Endpoint DP settles a 1-leg improving column and matches an exact control solve.
    outcome = run_endpoint_dp_check(
        graph,
        landing_duals,
        SearchSettings(model, params.epsilon, margin, gain_stop=params.zeta_pricing_gain_stop),
    )
    assert outcome.declined_reason is None and outcome.route is not None
    pi_improve = params.M - margin
    res_dp = price_zeta(graph, landing_duals, pi_improve, params, known_columns=(departures[0],))
    assert res_dp.reason == "improving_column" and res_dp.column is not None
    assert res_dp.endpoint_dp_checks == 1 and res_dp.endpoint_dp_stops == 1
    assert res_dp.reduced_cost >= 5.0 - 1e-6

    # 3. 2-end escalation certifies no_improvement when both endpoints are congested.
    two_end_duals = dict(landing_duals)
    for s in seeds:
        s_late = graph.canonical_column(replace(s, departure_step=base_dep + 4), model)
        if s_late is None:
            continue
        for vol in graph.intent(s_late).volumes[1:3]:
            for row in sorted(graph.rows(vol)):
                if row.kind == "cell" and row not in landing_duals:
                    for dt_step in range(-4, 6):
                        two_end_duals[RowKey(("cell", row[1], row[2], row[3], max(0, row.step + dt_step)))] = 40.0
    margin_tight = departures[-1].delay_s + 1.2
    out_2end = run_endpoint_dp_check(
        graph,
        two_end_duals,
        SearchSettings(model, params.epsilon, margin_tight, gain_stop=params.zeta_pricing_gain_stop),
    )
    assert out_2end.declined_reason is None and out_2end.two_end_used is True
    assert out_2end.upper_gain <= params.epsilon
    res_tight = price_zeta(graph, two_end_duals, params.M - margin_tight, params, known_columns=tuple(departures))
    assert res_tight.complete and res_tight.reason == "no_improvement"
    assert res_tight.endpoint_dp_stops == 1


def test_min_iterations_validation_and_enforcement(monkeypatch) -> None:
    """ColGenParams.min_iterations validates bounds and defers lp_gap early exit until reached."""
    from freespace_sim.planner.colgen import zeta_solver

    with pytest.raises(ValueError, match="min_iterations"):
        ColGenParams(min_iterations=0)
    with pytest.raises(ValueError, match="min_iterations"):
        ColGenParams(min_iterations=5, max_iterations=4)
    with pytest.raises(TypeError, match="zeta_work_stealing"):
        ColGenParams(zeta_work_stealing="yes")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="zeta_async_settle"):
        ColGenParams(zeta_async_settle=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="zeta_columns_per_flight"):
        ColGenParams(zeta_columns_per_flight=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="zeta_columns_per_flight"):
        ColGenParams(zeta_columns_per_flight=0)
    p = ColGenParams(min_iterations=2, max_iterations=4)
    assert p.min_iterations == 2 and p.max_iterations == 4

    # Backward-compatible unpickling of older ColGenParams state lacking trailing options.
    from dataclasses import fields
    legacy = ColGenParams()
    state = [getattr(legacy, f.name) for f in fields(ColGenParams)[:-11]]
    restored = object.__new__(ColGenParams)
    restored.__setstate__(state)
    assert restored.min_iterations == 1
    assert restored.zeta_work_stealing is None
    assert restored.zeta_async_settle is None
    assert restored.zeta_detour_ladder_steps == 3
    assert restored.zeta_multi_route_expansions == 256
    assert restored.zeta_rounding_mode == "bc"
    assert restored.zeta_pricing_gain_stop_init == 1.0
    assert restored.zeta_pricing_gain_stop_decay == 0.25
    assert restored.zeta_columns_per_flight is None

    # Solver enforcement: when R1 already satisfies a loose lp_gap while finding improving columns,
    # min_iterations=1 stops in round 1 with lp_gap whereas min_iterations=2 runs a second round;
    # uncontested convergence (0 proposals) still terminates in round 1 even with min_iterations=2.
    cfg = SimConfig(
        planner="colgen",
        flight_levels_m=(100.0,),
        airspace_ceiling_m=125.0,
        max_ground_delay_s=8.0,
    )

    def pt(cell: tuple[int, int]):
        """Map axial coordinates into the minimal test airspace."""
        x, y = hg.hex_center(*cell, hg.circumradius(cfg))
        return vec(x + 2_000.0, y + 2_000.0, cfg.ground_level_m)

    req1 = FlightRequest(1, pt((0, 0)), pt((2, 0)), 0.0, 0.0)
    solve_params = ColGenParams(
        solver="highs",
        max_air_overrun_hops=0,
        seed_ladder_steps=0,
        time_limit_s=10.0,
        ip_time_limit_s=1.0,
        ip_reserve_s=2.0,
        iteration_ip_time_limit_s=0.0,
        max_iterations=4,
        lp_gap=0.01,
        gap_metric="revenue",
    )
    opts = ZetaOptions(backend="reference", early_return=True)
    free = zeta_solver.solve_zeta([req1], cfg, (), solve_params, options=opts)
    delayed = replace(free.columns[1], departure_step=2)
    seeded_params = replace(solve_params, seed_nominal_routes=False)
    res_min1 = zeta_solver.solve_zeta(
        [req1], cfg, (), replace(seeded_params, min_iterations=1), options=opts, seed_columns={1: [delayed]},
    )
    assert res_min1.stats["termination_reason"] == "lp_gap"
    assert res_min1.stats["iterations"] == 1
    assert res_min1.stats["history"][0]["new_columns"] >= 1
    res_min2 = zeta_solver.solve_zeta(
        [req1], cfg, (), replace(seeded_params, min_iterations=2), options=opts, seed_columns={1: [delayed]},
    )
    assert res_min2.stats["iterations"] == 2
    assert res_min2.stats["termination_reason"] == "converged"
    res_conv = zeta_solver.solve_zeta(
        [req1], cfg, (), replace(solve_params, min_iterations=2), options=opts,
    )
    assert res_conv.stats["termination_reason"] == "converged"
    assert res_conv.stats["iterations"] == 1

    # Incomplete zero-proposal sweep whose dual bound already meets lp_gap terminates as lp_gap
    # even when min_iterations has not been reached.
    real_price = zeta_solver.price_zeta

    def capped_zero_proposals(*args, **kwargs):
        """Return an incomplete empty-proposal result whose upper bound satisfies lp_gap."""
        res = real_price(*args, **kwargs)
        return replace(res, column=None, complete=False, reason="test_cap", upper_bound=1.0)

    monkeypatch.setattr(zeta_solver, "price_zeta", capped_zero_proposals)
    res_inc = zeta_solver.solve_zeta(
        [req1], cfg, (), replace(solve_params, min_iterations=2), options=opts,
    )
    assert res_inc.stats["termination_reason"] == "lp_gap"
    assert res_inc.stats["iterations"] == 1


def test_endpoint_dp_p1_soundness_bugs(monkeypatch) -> None:
    """Guard 1-link float slack, tight max_detour_factor/downward fold rounding, and inadmissible DP floors."""
    from freespace_sim.planner.zeta import endpoint_dp as ep_mod
    from freespace_sim.planner.zeta.compact import _RowTable
    from freespace_sim.planner.zeta.endpoint_dp import EndpointDPOutcome, build_suffix_table_bound, run_endpoint_dp_check
    from freespace_sim.planner.zeta.model import SearchSettings
    from freespace_sim.planner.zeta.price_floor import prepare_price_floor

    base_graph, base_params = _endpoint_dp_corridor_graph()

    # P1 #1: 1-link boundary flight where Euclidean dist exceeds connection_radius_m by +2.27e-13 m
    # while Zeta* connects origin to destination in a single cruise link (<= connection_radius_m + 1e-8).
    cfg_short = replace(base_graph.cfg, max_ground_delay_s=8.0, max_detour_factor=10.0)
    circum_r = hg.circumradius(cfg_short)
    knight_rad = 3.0 * circum_r

    def short_pt(cell: tuple[int, int]):
        """Map axial hex coordinates into the test region for the 1-link boundary check."""
        x, y = hg.hex_center(*cell, circum_r)
        return vec(x + 6_000.0, y + 6_000.0, cfg_short.ground_level_m)

    hub = Terminal("p1_short_hub#0", capacity=40, radius=180.0)
    req_short = FlightRequest(201, short_pt((0, 40)), short_pt((-4, 40)), 200.0, 200.0, origin_terminal=hub)
    fg_short = build_flight_graph(req_short, cfg_short, [(req_short.origin, hub)], base_params)
    ri_short = network_mod.RowIndex()
    ri_short.register_terminal(hub)
    short_graph = ZetaGraph(fg_short, cfg_short, ri_short, replace(base_graph.options, connection_radius_m=knight_rad))
    min_root_dist = min(
        math.dist(short_graph.point(cell), short_graph.point(short_graph.destinations[0][1]))
        for _, cell, _ in short_graph.origins
    )
    assert 0.0 < min_root_dist - knight_rad < 1e-7
    assert any(len(s.cell_path) == 2 for s in short_graph.seed_columns(base_params))
    short_model = cost_model(cfg_short, base_params)
    assert build_suffix_table_bound(short_graph, {}, short_model, margin=100.0) is None
    short_outcome = run_endpoint_dp_check(
        short_graph, {}, SearchSettings(short_model, base_params.epsilon, 100.0),
    )
    assert short_outcome.declined_reason == "route_too_short"

    # P1 #2: Tight max_detour_factor=1.3 makes HistoryGuard.margin None, yet Endpoint DP does not use
    # HistoryGuard and must still settle the flight; SuffixTableBound must use downward-rounded lane_fold_m.
    cfg_tight = replace(base_graph.cfg, max_ground_delay_s=8.0, max_detour_factor=1.3)
    fg_tight = build_flight_graph(base_graph.fg.request, cfg_tight, [(base_graph.fg.request.origin, base_graph.fg.request.origin_terminal)], base_params)
    tight_graph = ZetaGraph(fg_tight, cfg_tight, base_graph.row_index, replace(base_graph.options, endpoint_dp_after=2))
    tight_model = cost_model(cfg_tight, base_params)
    assert HistoryGuard(tight_graph, tight_model, {}).margin(tight_graph.origins[0][0], None) is None
    tight_seed = tight_graph.seed_columns(base_params)[0]
    tight_outcome = run_endpoint_dp_check(
        tight_graph,
        {},
        SearchSettings(tight_model, base_params.epsilon, tight_seed.delay_s - 0.5, gain_stop=0.001),
    )
    assert tight_outcome.declined_reason is None and tight_outcome.suffix_bound is not None
    from freespace_sim.volumes import fold_corners_to_columns
    target_pt = np.asarray(tight_graph.point(tight_graph.destinations[0][1]))
    for lane_id, start_cell, _ in tight_graph.origins:
        start_pt = np.asarray(tight_graph.point(start_cell))
        folded = fold_corners_to_columns(
            [start_pt, target_pt],
            tight_graph.fg.request.origin,
            tight_graph.fg.request.dest,
            tight_graph.fg.origin_terminal,
            tight_graph.fg.dest_terminal,
            tight_graph.cfg,
        )
        exact_fold = sum(
            Fraction(float(v))
            for v in np.linalg.norm(np.asarray([folded[0][:2] - start_pt[:2], tight_graph.fg.request.dest[:2] - target_pt[:2]]), axis=1)
        )
        assert Fraction(tight_outcome.suffix_bound.lane_fold_m[lane_id]) <= exact_fold
    rt = _RowTable({}, frozenset())
    neg, err = prepare_price_floor(())
    tight_outcome.suffix_bound.bind(rt.rows, {}, neg, err, tol=1e-7)
    st0 = _replay_prefix_states(tight_graph, tight_seed, {}, rt)[0]
    ctx = st0["context"]
    inflated_ctx = (*ctx[:5], ctx[5] + 500.0)  # type: ignore[index]
    assert tight_outcome.suffix_bound.floor_ids(
        st0["cell"], inflated_ctx, st0["stamp"], st0["length"], st0["positive"],  # type: ignore[arg-type]
        st0["paid"], st0["terminal"], st0["first"], st0["heading"],  # type: ignore[arg-type]
    ) == tight_outcome.suffix_bound.floor_ids(
        st0["cell"], ctx, st0["stamp"], st0["length"], st0["positive"],  # type: ignore[arg-type]
        st0["paid"], st0["terminal"], st0["first"], st0["heading"],  # type: ignore[arg-type]
    )
    tight_hover_row = next(
        r for r in sorted(tight_graph.rows(tight_graph.intent(tight_seed).volumes[-1])) if r.kind == "cell"
    )
    tight_duals = {
        RowKey(("cell", tight_hover_row[1], tight_hover_row[2], tight_hover_row[3], tight_hover_row.step + k)): 40.0
        for k in range(-10, 20)
    }
    tight_res = price_zeta(
        tight_graph, tight_duals, base_params.M - (tight_seed.delay_s + 2.0), base_params, known_columns=(tight_seed,),
    )
    assert tight_res.complete and tight_res.reason == "no_improvement" and tight_res.endpoint_dp_stops == 1

    # P1 #3: An inadmissible dp_outcome.cost_floor > active_cost + 1e-8 must raise AssertionError
    # rather than silently ignoring cost_floor and installing suffix_bound.
    real_bound = build_suffix_table_bound(base_graph, {}, cost_model(base_graph.cfg, base_params), margin=200.0)
    assert real_bound is not None
    base_seed = base_graph.seed_columns(base_params)[0]
    hover_row = next(r for r in sorted(base_graph.rows(base_graph.intent(base_seed).volumes[-1])) if r.kind == "cell")
    stall_duals = {
        RowKey(("cell", hover_row[1], hover_row[2], hover_row[3], hover_row.step + k)): 40.0
        for k in range(-10, 20)
    }
    bad_floor = base_seed.delay_s + math.fsum(stall_duals.get(r, 0.0) for r in base_seed.claims) + 5.0
    monkeypatch.setattr(
        ep_mod,
        "run_endpoint_dp_check",
        lambda *_a, **_kw: EndpointDPOutcome(None, bad_floor, -5.0, real_bound, 100, 0.01),
    )
    with pytest.raises(AssertionError, match="cost floor"):
        price_zeta(base_graph, stall_duals, base_params.M - (bad_floor - 4.0), base_params, known_columns=(base_seed,))


def test_endpoint_dp_p2_and_terminal_label_fixes(queued_landing_case, monkeypatch) -> None:
    """Verify non-improving queued terminal updates/dedup, option gate, memory caps, 2-end witness, 64-bit threshold, and finish() override."""
    from freespace_sim.planner.colgen import zeta_solver
    from freespace_sim.planner.colgen.zeta_pool import SEARCH_BYTES_PER_LABEL
    from freespace_sim.planner.zeta import SearchSettings, endpoint_dp as ep_mod, search
    from freespace_sim.planner.zeta.endpoint_dp import EndpointDPOutcome, run_endpoint_dp_check

    # 1. Terminal label fix: non-improving queued destination updates incumbent immediately on cap
    # and never triggers a second canonical_route check when that terminal label later pops.
    q_graph, q_params, q_routes, q_prices = queued_landing_case
    q_model = cost_model(q_graph.cfg, q_params)
    nominal = min(q_routes, key=lambda c: c.delay_s)
    nom_cost = nominal.delay_s + math.fsum(q_prices.get(r, 0.0) for r in nominal.claims)
    # Set target_cost strictly below EVERY route's full cost so every generated destination is non-improving,
    # while pre-hover cruise floor (0.0) is < target_cost so search queues the terminal label and keeps exploring.
    min_full_cost = min(c.delay_s + math.fsum(q_prices.get(r, 0.0) for r in c.claims) for c in q_routes)
    low_target = min_full_cost - 0.5
    assert low_target > 1.0

    # Record non-improving queued destination immediately before the terminal label pops
    # (both when queue floor certifies no_improvement and when max_expansions caps the search).
    no_seed_graph = ZetaGraph(
        q_graph.fg,
        q_graph.cfg,
        q_graph.row_index,
        replace(q_graph.options, queue_destination_check=True, lazy_successors=False),
    )
    no_seed_graph.prepare()
    monkeypatch.setattr(no_seed_graph, "seed_routes", lambda *_a, **_kw: ())
    probe_full = search(no_seed_graph, q_prices, SearchSettings(q_model, q_params.epsilon, low_target))
    assert probe_full.queued_destination_checks >= 1
    assert probe_full.route is not None and probe_full.priced_cost == pytest.approx(nom_cost)

    # Also test capping at high target (where queue does not immediately close on no_improvement,
    # yet every route's full cost exceeds target so queued destination is non-improving).
    shared_landing = max(row for row in nominal.claims if row[1:3] == q_graph.fg.dest_cell)
    assert all(shared_landing in c.claims for c in q_routes)
    high_landing_prices = {shared_landing: 25.0, min(nominal.claims): -1e-5}
    high_nom_cost = nominal.delay_s + math.fsum(high_landing_prices.get(r, 0.0) for r in nominal.claims)
    mid_target = 10.0  # > delayed cruise roots (4.0, 8.0), < every route's full landing cost (>= 25.0)
    no_seed_graph.options = replace(no_seed_graph.options, max_expansions=2)
    cap_res = search(no_seed_graph, high_landing_prices, SearchSettings(q_model, q_params.epsilon, mid_target))
    assert cap_res.reason == "search_cap" and cap_res.queued_destination_checks >= 1
    assert cap_res.route is not None and cap_res.priced_cost <= high_nom_cost + 1e-9

    # Running to exhaustion must canonicalize each terminal path once (at insertion), never again at pop.
    no_seed_graph.options = replace(no_seed_graph.options, max_expansions=None)
    real_canonical = no_seed_graph.canonical_route
    canonical_calls: list[tuple[int, tuple[tuple[int, int], ...]]] = []

    def count_canonical(route, mdl):
        """Record each canonical_route invocation by (departure_step, cell_path)."""
        res_c = real_canonical(route, mdl)
        if res_c is not None:
            canonical_calls.append((route.departure_step, route.cell_path))
        return res_c

    monkeypatch.setattr(no_seed_graph, "canonical_route", count_canonical)
    exhausted = search(no_seed_graph, high_landing_prices, SearchSettings(q_model, q_params.epsilon, mid_target))
    assert exhausted.complete and exhausted.reason == "no_improvement"
    from collections import Counter
    counts = Counter(canonical_calls)
    assert counts and max(counts.values()) == 1

    # 2. Option gate: arrival_pruning != 'off' cannot be combined with endpoint_dp_check + endpoint_dp_table_handoff.
    base_graph, base_params = _endpoint_dp_corridor_graph(dest_q=22, max_ground_delay_s=12.0, overrun_hops=6, endpoint_dp_after=4)
    for mode in ("eager", "lazy"):
        with pytest.raises(ValueError, match="arrival_pruning"):
            replace(base_graph.options, arrival_pruning=mode, endpoint_dp_check=True, endpoint_dp_table_handoff=True)
    # Allowed when handoff is off or arrival_pruning is off.
    assert replace(base_graph.options, arrival_pruning="eager", endpoint_dp_check=True, endpoint_dp_table_handoff=False).arrival_pruning == "eager"

    # 3. Memory retention & solve_zeta memory budgeting:
    # (a) endpoint_dp_table_handoff=False must not construct/retain SuffixTableBound.
    no_hb_graph = ZetaGraph(
        base_graph.fg, base_graph.cfg, base_graph.row_index, replace(base_graph.options, endpoint_dp_table_handoff=False),
    )
    base_model = cost_model(base_graph.cfg, base_params)
    s0 = base_graph.seed_columns(base_params)[0]
    out_no_hb = run_endpoint_dp_check(
        no_hb_graph, {}, SearchSettings(base_model, base_params.epsilon, s0.delay_s + 5.0, gain_stop=0.001),
    )
    assert out_no_hb.declined_reason is None and out_no_hb.suffix_bound is None

    # (b) solve_zeta with tight zeta_search_memory_bytes must tighten endpoint_dp_max_states and max_labels.
    tight_budget = 64 * 2**20
    solve_res = zeta_solver.solve_zeta(
        [base_graph.fg.request],
        base_graph.cfg,
        [(base_graph.fg.request.origin, base_graph.fg.request.origin_terminal)],
        replace(base_params, n_pricing_workers=0, max_iterations=1, zeta_search_memory_bytes=tight_budget, ip_time_limit_s=1.0),
        options=replace(base_graph.options, max_labels=None, endpoint_dp_after=100),
    )
    eff_states = solve_res.stats["endpoint_dp_max_states"]
    eff_labels = solve_res.stats["search_label_cap"]
    assert 2 * eff_states * 8 + 100 * SEARCH_BYTES_PER_LABEL <= tight_budget
    assert eff_states * 8 + eff_labels * SEARCH_BYTES_PER_LABEL <= tight_budget

    # 4. 2-end witness selection: prefer an improving Stage-2 route over a higher-gain rejected Stage-1 route.
    seeds = base_graph.seed_columns(base_params)
    base_dep = s0.departure_step
    s3 = base_graph.canonical_column(replace(s0, departure_step=base_dep + 3), base_model)
    assert s3 is not None
    s3_all = {
        r for s in seeds
        if (sl := base_graph.canonical_column(replace(s, departure_step=base_dep + 3), base_model)) is not None
        for r in sl.claims
    }
    w_duals: dict[RowKey, float] = {
        r: 5.0
        for d in (base_dep, base_dep + 1, base_dep + 2)
        for s in seeds
        if (sd := base_graph.canonical_column(replace(s, departure_step=d), base_model)) is not None
        for r in sorted(base_graph.rows(base_graph.intent(sd).volumes[1]))
        if r.kind == "cell" and r not in s3_all
    }
    probe_w = run_endpoint_dp_check(base_graph, w_duals, SearchSettings(base_model, 1e-6, s0.delay_s + 50.0, gain_stop=0.001))
    assert probe_w.route is not None
    c50 = sum(w_duals.get(r, 0.0) for r in probe_w.route.claims)
    w_duals = {r: v * (12.0003 / c50) for r, v in w_duals.items()}
    target_q = s3.cell_path[5][0]
    late_mid_step = max(r.step for r in base_graph.rows(base_graph.intent(s3).volumes[5]) if r.kind == "cell" and r[1] == target_q)
    for cq, cr in base_graph.cells:
        if cq == target_q:
            w_duals[RowKey(("cell", cq, cr, 0, late_mid_step))] = 0.0006
    w_margin = s0.delay_s + 12.0008

    def w_guard(phys: float, _claim: float) -> bool:
        """Reject early departure witnesses so Stage 2's late departure is the first acceptable improvement."""
        return phys > s0.delay_s + 10.0

    out_w = run_endpoint_dp_check(
        base_graph, w_duals, SearchSettings(base_model, 1e-6, w_margin, w_guard, gain_stop=0.001),
    )
    assert out_w.two_end_used is True and out_w.route is not None
    assert out_w.route.departure_step == base_dep + 3

    # 5. 64-bit threshold: endpoint_dp_after >= 2**31 must not overflow Cython int32.
    huge_after_graph = ZetaGraph(
        base_graph.fg, base_graph.cfg, base_graph.row_index, replace(base_graph.options, endpoint_dp_after=2**31, max_expansions=5),
    )
    huge_res = price_zeta(huge_after_graph, {}, base_params.M - (s0.delay_s + 5.0), base_params, known_columns=(s0,))
    assert huge_res.endpoint_dp_checks == 0

    # 6. Post-checkpoint finish() override: if search hits search_cap after Endpoint DP certified a tighter floor
    # (e.g. gain_stop == 0 forced continuation or tight cap), finish() upgrades lower_bound and status.
    cap_override_graph = ZetaGraph(
        base_graph.fg, base_graph.cfg, base_graph.row_index, replace(base_graph.options, endpoint_dp_after=2, max_expansions=3),
    )
    hover_r = next(r for r in sorted(base_graph.rows(base_graph.intent(s0).volumes[-1])) if r.kind == "cell")
    ov_duals = {RowKey(("cell", hover_r[1], hover_r[2], hover_r[3], hover_r.step + k)): 40.0 for k in range(-10, 20)}
    s0_cost = s0.delay_s + math.fsum(ov_duals.get(r, 0.0) for r in s0.claims)
    # Return a certified floor within 5e-4 (< gain_stop=0.001 if gain_stop=0.0, > epsilon=1e-6) and test search_cap upgrade when <= epsilon:
    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(
            ep_mod,
            "run_endpoint_dp_check",
            lambda *_a, **_kw: EndpointDPOutcome(None, s0_cost - 5e-4, 5e-4, None, 50, 0.01),
        )
        # With gain_stop=0.0, checkpoint does not stop on gain_bound, hits max_expansions=3, and finish() reports DP floor!
        ov_res = price_zeta(
            cap_override_graph, ov_duals, base_params.M - s0_cost, replace(base_params, zeta_pricing_gain_stop=0.0), known_columns=(s0,),
        )
        assert ov_res.reason == "search_cap" and ov_res.upper_bound == pytest.approx(5e-4, abs=1e-9)

    # 7. Unconstrained turns (turn_below_90=False) + positive origin terminal pad duals + sink pre-pruning.
    from freespace_sim.planner.zeta.compact import _RowTable
    from freespace_sim.planner.zeta.model import Route
    from freespace_sim.planner.zeta.price_floor import prepare_price_floor

    free_params = replace(base_params, turn_below_90=False)
    free_opts = replace(
        base_graph.options,
        turn_below_90=False,
        endpoint_dp_check=True,
        endpoint_dp_after=2,
        endpoint_dp_table_handoff=True,
        queue_destination_check=True,
    )
    free_fg = build_flight_graph(
        base_graph.fg.request,
        base_graph.cfg,
        [(base_graph.fg.request.origin, base_graph.fg.request.origin_terminal)],
        free_params,
    )
    free_graph = ZetaGraph(free_fg, base_graph.cfg, base_graph.row_index, free_opts)
    free_seed = free_graph.seed_columns(free_params)[0]
    orig_term_row = next(r for r in sorted(free_seed.claims) if r.kind == "term")
    sink_hover_row = next(
        r for r in sorted(free_graph.rows(free_graph.intent(free_seed).volumes[-1])) if r.kind == "cell"
    )
    free_duals = {
        orig_term_row: 0.25,
        **{
            RowKey(("cell", sink_hover_row[1], sink_hover_row[2], sink_hover_row[3], sink_hover_row.step + k)): 25.0
            for k in range(-6, 12)
        },
    }
    free_dp = run_endpoint_dp_check(
        free_graph,
        free_duals,
        SearchSettings(base_model, free_params.epsilon, free_seed.delay_s + 1.0, gain_stop=0.001),
        known_routes=(Route(
            free_seed.flight_id, free_seed.departure_step, free_seed.level,
            free_seed.origin_lane_idx, free_seed.dest_lane_idx, free_seed.cell_path,
            free_seed.delay_s, free_seed.claims,
        ),),
    )
    assert free_dp.declined_reason is None
    assert free_dp.suffix_bound is not None and free_dp.suffix_bound.n_headings == 1
    assert free_dp.suffix_bound.unconstrained_turns is True
    free_bound = free_dp.suffix_bound
    free_table = _RowTable(free_duals, frozenset())
    free_neg, free_err = prepare_price_floor(free_duals.values())
    free_bound.bind(free_table.rows, free_duals, free_neg, free_err, tol=1e-7)
    free_states = _replay_prefix_states(free_graph, free_seed, free_duals, free_table)
    free_cells = tuple(dict.fromkeys(
        [*(s["cell"] for s in free_states), free_states[0]["context"][3]]  # type: ignore[index]
    ))
    free_bound.bind_search_tables(free_cells, [free_states[0]["context"]])  # type: ignore[arg-type,list-item]
    free_cell_idx = {c: i for i, c in enumerate(free_cells)}
    free_true_cost = free_seed.delay_s + math.fsum(free_duals.get(r, 0.0) for r in free_seed.claims)
    non_first_checked = 0
    for st in free_states:
        hdg = 0
        fl_id = free_bound.floor_ids(
            st["cell"], st["context"], st["stamp"], st["length"], st["positive"],  # type: ignore[arg-type]
            st["paid"], st["terminal"], st["first"], hdg,  # type: ignore[arg-type]
        )
        fl_ix = free_bound.floor_indexed(
            free_cell_idx[st["cell"]], 0, st["stamp"], st["length"], st["positive"],  # type: ignore[arg-type,index]
            st["paid"], st["terminal"], st["first"], hdg,  # type: ignore[arg-type]
        )
        assert math.isfinite(fl_id) and fl_id == fl_ix and fl_id <= free_true_cost
        if not st["first"] and not st["terminal"]:
            non_first_checked += 1
            assert free_bound.floor_ids(
                st["cell"], st["context"], st["stamp"], st["length"], st["positive"],  # type: ignore[arg-type]
                st["paid"], False, False, 1,  # type: ignore[arg-type]
            ) == -math.inf
            assert free_bound.floor_indexed(
                free_cell_idx[st["cell"]], 0, st["stamp"], st["length"], st["positive"],  # type: ignore[arg-type,index]
                st["paid"], False, False, 1,  # type: ignore[arg-type]
            ) == -math.inf
    assert non_first_checked >= 1

    import importlib.util
    if importlib.util.find_spec("Cython") is not None:
        import sys
        from freespace_sim.planner.zeta.native import prepare_compiled_loop

        free_mod_name, _ = prepare_compiled_loop()
        native_free_sb = sys.modules[free_mod_name]._NativeSuffixBound(
            free_bound, [free_states[0]["context"]], free_cells,  # type: ignore[arg-type,list-item]
        )
        for st in free_states:
            fl_ix = free_bound.floor_indexed(
                free_cell_idx[st["cell"]], 0, st["stamp"], st["length"], st["positive"],  # type: ignore[arg-type,index]
                st["paid"], st["terminal"], st["first"], 0,  # type: ignore[arg-type]
            )
            assert native_free_sb.floor_at(
                free_cell_idx[st["cell"]], 0, st["stamp"], st["length"], st["positive"],  # type: ignore[arg-type,index]
                st["paid"], st["terminal"], st["first"], 0,  # type: ignore[arg-type]
            ) == fl_ix
            if not st["first"] and not st["terminal"]:
                assert native_free_sb.floor_at(
                    free_cell_idx[st["cell"]], 0, st["stamp"], st["length"], st["positive"],  # type: ignore[arg-type,index]
                    st["paid"], False, False, 1,  # type: ignore[arg-type]
                ) == -math.inf

    free_no_dp_graph = ZetaGraph(
        free_fg, base_graph.cfg, base_graph.row_index, replace(free_opts, endpoint_dp_check=False),
    )
    free_with_dp = price_zeta(
        free_graph, free_duals, free_params.M - (free_seed.delay_s + 1.0), free_params,
        known_columns=(free_seed,),
    )
    free_without_dp = price_zeta(
        free_no_dp_graph, free_duals, free_params.M - (free_seed.delay_s + 1.0), free_params,
        known_columns=(free_seed,),
    )
    assert free_with_dp.complete and free_with_dp.reason == "no_improvement"
    assert free_with_dp.endpoint_dp_stops == 1
    assert free_without_dp.complete and free_without_dp.reason == "no_improvement"

    # Answer equivalence on an improving unconstrained-turn search where early arrivals are priced out.
    free_late = free_graph.canonical_column(
        replace(free_seed, departure_step=free_seed.departure_step + 3), base_model,
    )
    assert free_late is not None
    hover_late = free_graph.intent(free_late).volumes[-1]
    h_cell = next(r for r in sorted(free_graph.rows(hover_late)) if r.kind == "cell")
    min_late_step = min(
        r.step for r in free_late.claims if r.kind == "cell" and r[1:4] == h_cell[1:4]
    )
    improve_duals = {
        orig_term_row: 0.25,
        **{
            RowKey(("cell", h_cell[1], h_cell[2], h_cell[3], step_idx)): 50.0
            for step_idx in range(max(0, min_late_step - 25), min_late_step)
        },
    }
    pi_free_improve = free_params.M - (free_late.delay_s + 5.0)
    free_imp_dp = price_zeta(
        free_graph, improve_duals, pi_free_improve, free_params, known_columns=(free_seed,),
    )
    free_imp_nodp = price_zeta(
        free_no_dp_graph, improve_duals, pi_free_improve, free_params, known_columns=(free_seed,),
    )
    assert free_imp_dp.endpoint_dp_checks == 1 and free_imp_dp.reason == "improving_column"
    assert free_imp_nodp.reason == "improving_column"
    assert free_imp_dp.column is not None and free_imp_nodp.column is not None
    assert free_imp_dp.reduced_cost >= 5.0 - 1e-6
    assert free_imp_nodp.reduced_cost >= 5.0 - 1e-6
    assert free_imp_dp.reduced_cost == pytest.approx(free_imp_nodp.reduced_cost, abs=1e-2)

    # Interior congestion forces an in-search 1-heading SuffixTableBound handoff (endpoint_dp_handoffs == 1)
    # across both Python and compiled search loops, plus exact-optimum parity under early_return=False.
    from freespace_sim.planner.zeta.endpoint_dp import _endpoint_row_union

    free_seed_route = Route(
        free_seed.flight_id, free_seed.departure_step, free_seed.level,
        free_seed.origin_lane_idx, free_seed.dest_lane_idx, free_seed.cell_path,
        free_seed.delay_s, free_seed.claims,
    )
    free_interior = sorted(free_seed.claims - _endpoint_row_union(free_graph, free_seed_route))
    assert free_interior
    handoff_duals = {r: 80.0 for r in free_interior}
    pi_handoff = free_params.M - (free_seed.delay_s + 20.0)
    handoff_ref = price_zeta(
        ZetaGraph(free_fg, base_graph.cfg, base_graph.row_index, replace(free_opts, endpoint_dp_check=False)),
        handoff_duals, pi_handoff, free_params, known_columns=(free_seed,),
    )
    exact_ref = price_zeta(
        ZetaGraph(
            free_fg, base_graph.cfg, base_graph.row_index,
            replace(
                free_opts,
                endpoint_dp_check=False,
                early_return=False,
                merge_equivalent_histories=False,
                merge_shorter_histories=False,
            ),
        ),
        handoff_duals, pi_handoff, free_params, known_columns=(free_seed,),
    )
    assert exact_ref.complete and exact_ref.column is not None
    opt_handoff_cost = (free_params.M - pi_handoff) - exact_ref.reduced_cost
    handoff_rcs: list[float] = []
    for compiled in (False, True):
        c_opts = replace(
            free_opts,
            compiled_loop=compiled,
            compiled_history=compiled,
            route_coverage_cache=compiled,
            compiled_route_coverage=compiled,
            native_state_index=compiled,
        )
        h_graph = ZetaGraph(free_fg, base_graph.cfg, base_graph.row_index, c_opts)
        h_res = price_zeta(
            h_graph, handoff_duals, pi_handoff, free_params, known_columns=(free_seed,),
        )
        assert h_res.endpoint_dp_checks == 1 and h_res.endpoint_dp_handoffs == 1
        assert h_res.bound_lookups > 0 and h_res.reason == "improving_column"
        assert h_res.column is not None and handoff_ref.column is not None
        handoff_rcs.append(h_res.reduced_cost)

        ex_graph = ZetaGraph(
            free_fg, base_graph.cfg, base_graph.row_index,
            replace(
                c_opts,
                early_return=False,
                merge_equivalent_histories=False,
                merge_shorter_histories=False,
            ),
        )
        ex_res = price_zeta(
            ex_graph, handoff_duals, pi_handoff, free_params, known_columns=(free_seed,),
        )
        assert ex_res.complete and ex_res.endpoint_dp_handoffs == 1
        assert ex_res.reduced_cost == pytest.approx(exact_ref.reduced_cost, abs=1e-6)
        assert ex_res.upper_bound == pytest.approx(exact_ref.upper_bound, abs=1e-6)
        ex_merged = price_zeta(
            ZetaGraph(free_fg, base_graph.cfg, base_graph.row_index, replace(c_opts, early_return=False)),
            handoff_duals, pi_handoff, free_params, known_columns=(free_seed,),
        )
        assert ex_merged.reduced_cost == pytest.approx(exact_ref.reduced_cost, abs=1e-6)
        assert ex_merged.upper_bound >= exact_ref.reduced_cost - 1e-9

        tight_hit = price_zeta(
            h_graph, handoff_duals, free_params.M - (opt_handoff_cost + 0.25), free_params,
            known_columns=(free_seed,),
        )
        assert tight_hit.endpoint_dp_handoffs == 1
        assert tight_hit.reason == "improving_column"
        assert tight_hit.reduced_cost == pytest.approx(0.25, abs=1e-6)

        tight_miss = price_zeta(
            h_graph, handoff_duals, free_params.M - (opt_handoff_cost - 0.25), free_params,
            known_columns=(free_seed,),
        )
        assert tight_miss.endpoint_dp_handoffs == 1
        assert tight_miss.complete and tight_miss.reason == "no_improvement"
    assert handoff_rcs[0] == pytest.approx(handoff_rcs[1], abs=1e-9)

    # On a congested destination, queued sink pre-pruning matches unpruned answers across backends.
    late_clear = max(q_routes, key=lambda c: c.departure_step)
    early_sink_rows = (
        q_graph.rows(q_graph.intent(nominal).volumes[-1])
        - q_graph.rows(q_graph.intent(late_clear).volumes[-1])
    )
    assert early_sink_rows
    sink_only_prices = {row: 25.0 for row in early_sink_rows}
    ref_sink_graph = ZetaGraph(
        q_graph.fg, q_graph.cfg, q_graph.row_index,
        replace(q_graph.options, queue_destination_check=False, early_return=False),
    )
    ref_sink_opt = price_zeta(ref_sink_graph, sink_only_prices, q_params.M, q_params)
    assert ref_sink_opt.complete and ref_sink_opt.column is not None
    for compiled in (False, True):
        sink_opts = replace(
            q_graph.options,
            queue_destination_check=True,
            lazy_successors=False,
            compiled_loop=compiled,
            compiled_history=compiled,
            route_coverage_cache=compiled,
            compiled_route_coverage=compiled,
            native_state_index=compiled,
        )
        sink_graph = ZetaGraph(q_graph.fg, q_graph.cfg, q_graph.row_index, sink_opts)
        sink_pruned_res = price_zeta(
            sink_graph, sink_only_prices, q_params.M - late_clear.delay_s, q_params,
            known_columns=(late_clear,),
        )
        assert sink_pruned_res.complete and sink_pruned_res.reason == "no_improvement"
        assert sink_pruned_res.queued_destination_checks >= 2

        sink_opt_graph = ZetaGraph(
            q_graph.fg, q_graph.cfg, q_graph.row_index, replace(sink_opts, early_return=False),
        )
        sink_opt_res = price_zeta(sink_opt_graph, sink_only_prices, q_params.M, q_params)
        assert sink_opt_res.complete and sink_opt_res.column == ref_sink_opt.column
        assert sink_opt_res.reduced_cost == pytest.approx(ref_sink_opt.reduced_cost, abs=1e-6)
        assert sink_opt_res.upper_bound == pytest.approx(ref_sink_opt.upper_bound, abs=1e-6)


@pytest.mark.parametrize(
    "connection_mode,connection_radius_m",
    [
        ("hex12", 480.0),
        ("hex12_long", 320.0),
        ("primitive", 435.0),
        ("primitive", 525.0),
    ],
    ids=["forward12", "forward_long", "prim433", "prim520"],
)
def test_endpoint_dp_supports_inbound_customer_to_hub_across_walks(
    connection_mode: str, connection_radius_m: float,
) -> None:
    """Inbound customer-to-hub multi-destination flights get exact Endpoint DP certificates and SuffixTableBound."""
    from freespace_sim.planner.zeta.compact import _RowTable
    from freespace_sim.planner.zeta.endpoint_dp import build_suffix_table_bound, run_endpoint_dp_check
    from freespace_sim.planner.zeta.model import SearchSettings
    from freespace_sim.planner.zeta.price_floor import prepare_price_floor, snap_prices
    from freespace_sim.planner.zeta.timing import edge_end_times
    from freespace_sim.volumes import Volume4D

    graph, params = _endpoint_dp_corridor_graph(
        dest_q=24,
        dest_r=2,
        max_ground_delay_s=16.0,
        overrun_hops=6,
        endpoint_dp_after=4,
        connection_mode=connection_mode,
        connection_radius_m=connection_radius_m,
        forward_cruise=True,
        direction="inbound",
        customer_offset=(15.0, -10.0),
    )
    fg, cfg, row_index, opts = graph.fg, graph.cfg, graph.row_index, graph.options
    hub = fg.dest_terminal
    assert fg.origin_terminal is None and hub is not None
    assert len(graph.origins) == 1 and len(graph.destinations) >= 10
    model = cost_model(cfg, params)
    seeds = graph.seed_columns(params)
    assert len(seeds) >= 2
    base_dep = seeds[0].departure_step
    departures = [
        c for s in seeds for d in range(base_dep, base_dep + 5)
        if (c := graph.canonical_column(replace(s, departure_step=d), model)) is not None
    ]
    assert len(departures) >= 4

    # Congest last approach segment across seed landing lanes + customer origin hover + terminal pad.
    duals: dict[RowKey, float] = {}
    for col in departures:
        for vol in graph.intent(col).volumes[-3:-1]:
            for r in graph.rows(vol):
                if r.kind == "cell":
                    duals[r] = 12.5
    origin_hover = next(r for r in sorted(graph.rows(graph.intent(seeds[0]).volumes[0])) if r.kind == "cell")
    duals[origin_hover] = 1.25
    term_rows = sorted(r for r in seeds[0].claims if r.kind == "term")
    assert term_rows
    duals[term_rows[0]] = 2.5
    # Add sub-epsilon price_snap dust.
    duals[RowKey.cell(origin_hover[1] + 1, origin_hover[2], 0, origin_hover.step)] = 5e-8

    best_seed_cost = min(c.delay_s + math.fsum(duals.get(r, 0.0) for r in c.claims) for c in departures)
    margin = best_seed_cost + 2.0

    # 1. SuffixTableBound is built for multi-destination inbound and stays admissible across all lanes.
    bound = build_suffix_table_bound(graph, duals, model, margin=margin)
    assert bound is not None and len(bound.pair_fold_m) == len(graph.destinations)
    search_prices, snap = snap_prices(duals, params.epsilon)
    if not snap.rows:
        search_prices = duals
    rt = _RowTable(search_prices, frozenset())
    neg, err = prepare_price_floor(search_prices.values())
    bound.bind(rt.rows, search_prices, neg, err, tol=1e-7)

    row_ends = np.asarray([(r.step + 1) * cfg.dt_s for r in rt.rows], dtype=np.float64)
    for col in seeds[:3]:
        goal = col.cell_path[-1]
        ground = float((col.departure_step - fg.base_step) * cfg.dt_s)
        fold_m = graph.fold_length(col.origin_lane_idx, col.dest_lane_idx)
        ctx = (col.departure_step, col.origin_lane_idx, col.dest_lane_idx, goal, ground, fold_m)
        col_search_cost = col.delay_s + math.fsum(search_prices.get(r, 0.0) for r in col.claims)
        origin_rows = graph.rows(graph.endpoint(True, col.departure_step * cfg.dt_s))
        live_ids = sorted(rt.ids[r] for r in origin_rows if r in search_prices)
        pos = math.fsum(search_prices[r] for r in origin_rows if search_prices.get(r, 0.0) > 0.0)
        stamp = float((col.departure_step + fg.takeoff_steps[0]) * cfg.dt_s)
        length = 0.0
        # Root state (first=True)
        fl0 = bound.floor_ids(
            col.cell_path[0], ctx, stamp, length, pos,
            np.asarray(live_ids, dtype=np.int64), False, True, 0,
        )
        assert fl0 <= col_search_cost + 1e-8
        n_links = len(col.cell_path) - 1
        for k in range(n_links):
            u, v = col.cell_path[k], col.cell_path[k + 1]
            is_term = k == n_links - 1
            parts = graph.parts(u, v, k == 0, is_term)
            assert parts is not None
            ds = tuple(p.duration for p in parts)
            cur = stamp
            new_ids: set[int] = set()
            for part, end_t in zip(parts, edge_end_times(stamp, ds, opts.arrival_snap_s, opts.speed_fraction), strict=True):
                vol = Volume4D(part.shape, cur - cfg.time_buffer_s, end_t + cfg.time_buffer_s, terminal_id=part.terminal_id)
                for r in graph.rows(vol):
                    if r in search_prices and rt.ids[r] not in set(live_ids):
                        new_ids.add(rt.ids[r])
                length += part.length
                cur = end_t
            stamp = cur
            pos += math.fsum(rt.positive[i] for i in sorted(new_ids))
            merged = sorted(set(live_ids) | new_ids)
            cutoff = stamp - max(0.0, cfg.time_buffer_s)
            live_ids = [i for i in merged if row_ends[i] > cutoff]
            hdg = 0 if is_term or graph.turns is None else graph.turns.heading(u, v)
            fl = bound.floor_ids(
                v, ctx, stamp, length, pos,
                np.asarray(live_ids, dtype=np.int64), is_term, False, hdg,
            )
            assert fl <= col_search_cost + 1e-8

    # 2. run_endpoint_dp_check succeeds on inbound with valid dest_lane_idx witness and sound floor.
    outcome = run_endpoint_dp_check(
        graph,
        duals,
        SearchSettings(model, params.epsilon, margin, gain_stop=params.zeta_pricing_gain_stop),
    )
    assert outcome.declined_reason is None
    assert outcome.route is not None
    assert outcome.route.origin_lane_idx is None
    assert outcome.route.dest_lane_idx is not None
    assert outcome.route.cell_path[-1] == fg.dest_lanes[outcome.route.dest_lane_idx].cell

    # 3. Full Zeta* pricing agrees on certificate with endpoint_dp_check enabled vs disabled.
    stall_duals = {RowKey.term(hub.id, step): 40.0 for step in range(0, 200)}
    pi_stall = params.M - (seeds[0].delay_s + 3.0)
    no_dp_graph = ZetaGraph(fg, cfg, row_index, replace(opts, endpoint_dp_check=False))
    res_with_dp = price_zeta(graph, stall_duals, pi_stall, params, known_columns=tuple(departures))
    res_no_dp = price_zeta(no_dp_graph, stall_duals, pi_stall, params, known_columns=tuple(departures))
    assert res_with_dp.endpoint_dp_checks == 1
    assert res_with_dp.endpoint_dp_stops == 1
    assert res_with_dp.complete and res_with_dp.reason == "no_improvement"
    assert res_no_dp.complete and res_no_dp.reason == "no_improvement"
    assert res_with_dp.expanded < res_no_dp.expanded

    pi_improve = params.M - (best_seed_cost + 5.0)
    res_imp = price_zeta(graph, duals, pi_improve, params, known_columns=(departures[-1],))
    assert res_imp.reason == "improving_column" and res_imp.column is not None
    assert res_imp.column.dest_lane_idx is not None


@pytest.mark.parametrize("direction", ["outbound", "inbound"])
@pytest.mark.parametrize(
    "connection_mode,connection_radius_m",
    [
        ("hex12", 480.0),
        ("hex12_long", 320.0),
        ("primitive", 435.0),
        ("primitive", 525.0),
    ],
    ids=["forward12", "forward_long", "prim433", "prim520"],
)
def test_endpoint_dp_p2_static_cache_and_active_propagate_bit_exact(
    direction: str, connection_mode: str, connection_radius_m: float,
) -> None:
    """Cached _EndpointDPStatic, footprint filtering, and active propagate match fresh unpruned builds across rounds."""
    from freespace_sim.planner.zeta import endpoint_dp as ep_mod
    from freespace_sim.planner.zeta.endpoint_dp import (
        INF,
        _certificates_with_handoff,
        run_endpoint_dp_check,
    )
    from freespace_sim.planner.zeta.model import SearchSettings

    warm_graph, params = _endpoint_dp_corridor_graph(
        dest_q=24,
        dest_r=2,
        max_ground_delay_s=16.0,
        overrun_hops=6,
        endpoint_dp_after=4,
        connection_mode=connection_mode,
        connection_radius_m=connection_radius_m,
        forward_cruise=True,
        direction=direction,
        customer_offset=(12.0, -9.0) if direction == "inbound" else (0.0, 0.0),
        require_cython=False,
    )
    fg, cfg, row_index, opts = warm_graph.fg, warm_graph.cfg, warm_graph.row_index, warm_graph.options
    model = cost_model(cfg, params)
    seeds = warm_graph.seed_columns(params)
    assert seeds
    seed0 = seeds[0]
    vols = warm_graph.intent(seed0).volumes
    assert vols is not None

    round_duals = [
        {},
        {r: 15.0 for r in sorted(warm_graph.rows(vols[-2])) if r.kind == "cell"},
        {
            **{r: 22.0 for v in (vols[1], vols[-2], vols[-1]) for r in warm_graph.rows(v) if r.kind in ("cell", "term")},
            RowKey.cell(999, 999, 0, 10): 1.5,
        },
    ]

    for rnd_idx, duals in enumerate(round_duals):
        margin = seed0.delay_s + 20.0 + 3.0 * rnd_idx
        settings = SearchSettings(model, params.epsilon, margin, gain_stop=params.zeta_pricing_gain_stop)
        out_cached = run_endpoint_dp_check(warm_graph, duals, settings)
        assert warm_graph._endpoint_dp_static is not None

        # Compare against a brand-new cold graph with persistent caches disabled.
        cold_opts = replace(opts, leg_cache=False, persistent_timing_cache=False)
        cold_graph = ZetaGraph(fg, cfg, row_index, cold_opts)
        out_cold = run_endpoint_dp_check(cold_graph, duals, settings)

        assert out_cached.declined_reason is None and out_cold.declined_reason is None
        assert out_cached.cost_floor == out_cold.cost_floor
        assert out_cached.upper_gain == out_cold.upper_gain
        assert out_cached.route == out_cold.route
        assert out_cached.two_end_used == out_cold.two_end_used
        b_cached = out_cached.suffix_bound
        b_cold = out_cold.suffix_bound
        assert b_cached is not None and b_cold is not None
        assert b_cached.suffix_keys == b_cold.suffix_keys
        assert b_cached.sink_keys == b_cold.sink_keys
        assert b_cached.units == b_cold.units
        assert b_cached.pair_fold_m == b_cold.pair_fold_m
        assert b_cached.lane_fold_m == b_cold.lane_fold_m
        assert np.array_equal(b_cached.sink_units, b_cold.sink_units)
        assert np.array_equal(b_cached.table, b_cold.table)
        assert set(b_cached.first_step_table) == set(b_cold.first_step_table)
        for k in b_cached.first_step_table:
            assert np.array_equal(b_cached.first_step_table[k], b_cold.first_step_table[k])

    # Verify active/min_ticks propagate matches unpruned full-table relaxation on suffix_links=(1, 2).
    dp_st = warm_graph._endpoint_dp_static[1]
    assert b_cached is not None
    with ep_mod.closing(
        _certificates_with_handoff(
            warm_graph, round_duals[-1], model, seed0.delay_s + 25.0, frozenset(), (1, 2),
            prefix_schedule=(0, 2), retain_bound=True,
        )
    ) as gen:
        next(gen)
        _r1, _rt1, b_active = next(gen)
        assert b_active is not None
        ref_table = b_active.table.copy()
        n_ticks, n_nodes, n_headings = ref_table.shape
        costs = dp_st.costs_by_contrib[next(iter(dp_st.costs_by_contrib))]
        for t in range(n_ticks - 1, -1, -1):
            for u in range(n_nodes):
                for e in range(dp_st.targets.shape[1]):
                    v = int(dp_st.targets[u, e])
                    nt = t + int(dp_st.durations[u, e])
                    if v < 0 or nt >= n_ticks:
                        continue
                    dv = int(ref_table[nt, v, int(dp_st.headings[e])])
                    if dv >= INF:
                        continue
                    val = dv + int(costs[u, e])
                    for h in range(n_headings):
                        if dp_st.allowed[h, e] and val < ref_table[t, u, h]:
                            ref_table[t, u, h] = val
        assert np.array_equal(b_active.table, ref_table)

    # Static eligibility declines are cached by options key, whereas deadlines never cache.
    bad_snap_graph = ZetaGraph(fg, cfg, row_index, replace(opts, arrival_snap_s=0.5))
    declined = run_endpoint_dp_check(
        bad_snap_graph, {}, SearchSettings(model, params.epsilon, seed0.delay_s + 20.0, gain_stop=0.001),
    )
    assert declined.declined_reason == "unsupported_arrival_snap"
    assert isinstance(getattr(bad_snap_graph, "_endpoint_dp_static", None), tuple)
    assert bad_snap_graph._endpoint_dp_static[1] == "unsupported_arrival_snap"  # type: ignore[index]
    declined_cached = run_endpoint_dp_check(
        bad_snap_graph, {}, SearchSettings(model, params.epsilon, seed0.delay_s + 20.0, gain_stop=0.001),
    )
    assert declined_cached.declined_reason == "unsupported_arrival_snap"
    timed_out_graph = ZetaGraph(fg, cfg, row_index, opts)
    with pytest.raises(TimeoutError):
        ep_mod._get_static_dp(timed_out_graph, time.perf_counter() - 1.0)
    assert getattr(timed_out_graph, "_endpoint_dp_static", None) is None

    # Pre-guard on min_ticks_est declines before building static DP topology when _cells is warm.
    preguard_graph = ZetaGraph(
        fg, cfg, row_index, replace(opts, endpoint_dp_max_states=1),
    )
    _ = preguard_graph.cells
    preguard_out = run_endpoint_dp_check(
        preguard_graph, {}, SearchSettings(model, params.epsilon, seed0.delay_s + 20.0, gain_stop=0.001),
    )
    assert preguard_out.declined_reason == "table_states_exceeded"
    assert getattr(preguard_graph, "_endpoint_dp_static", None) is None
    assert preguard_graph.turns is not None
    exact_cap_graph = ZetaGraph(
        fg, cfg, row_index, replace(opts, endpoint_dp_max_states=out_cached.suffix_bound.table_states),  # type: ignore[union-attr]
    )
    exact_cap_out = run_endpoint_dp_check(
        exact_cap_graph, {}, SearchSettings(model, params.epsilon, seed0.delay_s + 20.0, gain_stop=0.001),
    )
    assert exact_cap_out.declined_reason is None


@pytest.mark.parametrize(
    "connection_mode,connection_radius_m,forward_cruise",
    [
        ("hex12", 480.0, False),
        ("hex12", 480.0, True),
        ("hex12_long", 320.0, True),
        ("primitive", 435.0, True),
        ("primitive", 525.0, True),
    ],
    ids=["hex12", "forward12", "forward_long", "prim433", "prim520"],
)
def test_stage3_compiled_reverse_dijkstra_and_wall_fast_parts_bit_exact(
    connection_mode: str, connection_radius_m: float, forward_cruise: bool,
) -> None:
    """Compiled Numba reverse_distances, flat_aabb wall checks, and seed_routes match reference."""
    import heapq
    import math
    from freespace_sim.planner.zeta.hub_distance import reverse_distances

    cfg = SimConfig(
        planner="colgen",
        flight_levels_m=(100.0,),
        airspace_ceiling_m=125.0,
        region_size_m=(20_000.0, 20_000.0),
        terminal_airspace_always_active=True,
        max_ground_delay_s=8.0,
        max_detour_factor=2.5,
    )

    def pt(cell: tuple[int, int]):
        """Map axial cell into the center of the test region."""
        x, y = hg.hex_center(*cell, hg.circumradius(cfg))
        return vec(x + 6_000.0, y + 6_000.0, cfg.ground_level_m)

    dest_hub = Terminal("s3_dest_hub", capacity=20, radius=180.0)
    foreign_hub = Terminal("s3_blocker", capacity=10, radius=180.0)
    req = FlightRequest(401, pt((16, 1)), pt((0, 0)), 100.0, 100.0, origin_terminal=None, dest_terminal=dest_hub)
    blocker_pt = pt((8, 0))
    terms = [(req.dest, dest_hub), (blocker_pt, foreign_hub)]
    params = ColGenParams(solver="highs", turn_below_90=True, max_air_overrun_hops=6)
    fg = build_flight_graph(req, cfg, terms, params)
    # Add an isolated unreachable pocket inside corridor_cells for both the dense 2D grid
    # (q_span * r_span <= 1_000_000) and the sparse dict fallback (q_span * r_span > 1_000_000).
    corridor_dense = set(fg.corridor_cells) | {(60, 60)}
    corridor_sparse = set(fg.corridor_cells) | {(20_000, 100)}
    fg_dense = replace(fg, corridor_cells=frozenset(corridor_dense))
    fg_sparse = replace(fg, corridor_cells=frozenset(corridor_sparse))
    row_index = network_mod.RowIndex()
    row_index.register_terminal(dest_hub)
    row_index.register_terminal(foreign_hub)

    opts_cached = ZetaOptions(
        connection_mode=connection_mode,
        connection_radius_m=connection_radius_m,
        forward_cruise=forward_cruise,
        turn_below_90=True,
        hub_distance=True,
        leg_cache=True,
        persistent_timing_cache=True,
    )
    opts_uncached = replace(opts_cached, leg_cache=False, persistent_timing_cache=False)
    g_cached = ZetaGraph(fg_dense, cfg, row_index, opts_cached)
    g_sparse = ZetaGraph(fg_sparse, cfg, row_index, opts_cached)
    g_uncached = ZetaGraph(fg_dense, cfg, row_index, opts_uncached)

    # Verify compiled reverse_distances matches pure-Python reference on both grid and sparse fallback.
    num, den = g_cached.pitch.as_integer_ratio()
    sq = (num * 1_000_000) ** 2
    step_offsets = [(q, r, math.isqrt((q * q + q * r + r * r) * sq) // den) for q, r in g_cached._offsets]
    for _di, goal in g_cached.destinations[:4]:
        got_dense = reverse_distances(g_cached, goal, None)
        got_sparse = reverse_distances(g_sparse, goal, None)
        assert got_dense is not None and got_sparse is not None
        assert (60, 60) not in got_dense and (20_000, 100) not in got_sparse
        assert got_dense == got_sparse
        ref = {goal: 0}
        pq = [(0, goal)]
        while pq:
            d, c = heapq.heappop(pq)
            if d != ref[c]:
                continue
            for dq, dr, st in step_offsets:
                prev_c = (c[0] - dq, c[1] - dr)
                if prev_c in g_cached.cells:
                    cand = d + st
                    if cand < ref.get(prev_c, math.inf):
                        ref[prev_c] = cand
                        heapq.heappush(pq, (cand, prev_c))
        assert got_dense == ref

    # Verify wall-filtered parts and parent-chain seed_routes match leg_cache=False bit-for-bit.
    model = cost_model(cfg, params)
    seeds_cached = g_cached.seed_routes(model)
    seeds_uncached = g_uncached.seed_routes(model)
    assert seeds_cached and seeds_cached == seeds_uncached
    for cell in list(g_cached.neighbors(g_cached.origins[0][1]))[:6]:
        assert g_cached.parts(g_cached.origins[0][1], cell, True, False) == g_uncached.parts(
            g_uncached.origins[0][1], cell, True, False
        )


def test_stage3_master_add_column_fast_path_preserves_validation_and_bindability() -> None:
    """Fast-path RowKey claim registration matches normalized lists, error guards, and materialized rows."""
    from freespace_sim.planner.colgen.master import RestrictedMaster

    params = ColGenParams(solver="highs", M=10_000.0)
    row_index = network_mod.RowIndex()
    hub = Terminal("m_hub#0", capacity=2, radius=180.0)
    row_index.register_terminal(hub)

    master_fast = RestrictedMaster((1, 2), row_index, params)
    master_slow = RestrictedMaster((1, 2), row_index, params)
    c1 = RowKey.cell(0, 0, 0, 5)
    t1 = RowKey.term("m_hub#0", 5)

    idx_f1 = master_fast.add_column(Column(1, 0, 0, 0, None, ((0, 0), (1, 0)), 1.5, frozenset({c1, t1})))
    idx_s1 = master_slow.add_column(Column(1, 0, 0, 0, None, ((0, 0), (1, 0)), 1.5, [tuple(c1), tuple(t1)]))
    assert idx_f1 == idx_s1 == 0
    # Idempotency on duplicate frozenset column and numeric delay conversion.
    assert master_fast.add_column(Column(1, 0, 0, 0, None, ((0, 0), (1, 0)), 1.5, frozenset({c1, t1}))) == 0

    master_fast.materialize_rows([c1, t1])
    master_slow.materialize_rows([c1, t1])
    idx_f2 = master_fast.add_column(Column(2, 0, 0, 0, None, ((0, 0), (1, 0)), 2, frozenset({c1, t1})))
    idx_s2 = master_slow.add_column(Column(2, 0, 0, 0, None, ((0, 0), (1, 0)), 2, [tuple(c1), tuple(t1)]))
    assert idx_f2 == idx_s2 == 1
    assert master_fast.bindable_rows == master_slow.bindable_rows == frozenset({c1})
    assert master_fast._claim_capacities == master_slow._claim_capacities == {1, 2}

    # Unknown terminal still raises KeyError even via frozenset[RowKey] fast path,
    # leaving pool state unchanged, while mixed invalid claims deterministically normalize first.
    bad_term = RowKey.term("missing_hub", 1)
    with pytest.raises(KeyError, match="missing_hub"):
        master_fast.add_column(Column(1, 1, 0, 0, None, ((0, 0), (1, 0)), 0.0, frozenset({bad_term})))
    assert len(master_fast.columns) == 2
    with pytest.raises(ValueError, match="unknown capacity-row kind"):
        master_fast.add_column(
            Column(1, 1, 0, 0, None, ((0, 0), (1, 0)), 0.0, frozenset({bad_term, ("bogus",)})),  # type: ignore[arg-type]
        )
    assert len(master_fast.columns) == 2


def _fcfs_endpoint_dp_fixture() -> tuple[
    ZetaGraph, ZetaGraph, CostModel, object, object, object, tuple[object, ...], int, int, set[RowKey],
]:
    """Build shared corridor graphs, settings, late feasible route, and boundary forbidden rows."""
    from freespace_sim.planner.zeta import SearchSettings

    base_graph, base_params = _endpoint_dp_corridor_graph(
        dest_q=22, max_ground_delay_s=32.0, overrun_hops=6, price_snap=False, endpoint_dp_after=4,
    )
    fcfs_opts = replace(
        base_graph.options,
        early_return=False,
        queue_destination_check=False,
        price_snap=False,
        endpoint_dp_check=True,
        endpoint_dp_table_handoff=True,
        endpoint_dp_after=4,
    )
    graph = ZetaGraph(base_graph.fg, base_graph.cfg, base_graph.row_index, fcfs_opts)
    graph_off = ZetaGraph(graph.fg, graph.cfg, graph.row_index, replace(fcfs_opts, endpoint_dp_check=False))
    model = cost_model(graph.cfg, base_params)
    settings = SearchSettings(model=model)
    seeds = graph.seed_routes(model)
    assert seeds
    seed0 = seeds[0]
    base_dep = seed0.departure_step
    late_route = graph.canonical_route(replace(seed0, departure_step=base_dep + 6), model)
    assert late_route is not None

    # Build forbidden_rows exercising origin_rows (term), first_step_table, claim_series, and sink_rows,
    # while leaving late_route (base_dep + 6) completely feasible.
    forbidden: set[RowKey] = set()
    for r in graph.rows(graph.endpoint(True, base_dep * graph.cfg.dt_s)):
        if r not in late_route.claims:
            forbidden.add(r)
    s1 = graph.canonical_route(replace(seed0, departure_step=base_dep + 1), model)
    assert s1 is not None
    for r in graph.rows(graph.intent(s1).volumes[1]):
        if r.kind == "cell" and r not in late_route.claims:
            forbidden.add(r)
    late_intent = graph.intent(late_route)
    final_cell = next(
        r for r in sorted(graph.rows(late_intent.volumes[-2]) - graph.rows(late_intent.volumes[-1]))
        if r.kind == "cell"
    )
    hover_cell = next(r for r in sorted(graph.rows(late_intent.volumes[-1])) if r.kind == "cell")
    min_final_step = min(r.step for r in late_route.claims if r.kind == "cell" and r[1:4] == final_cell[1:4])
    min_hover_step = min(r.step for r in late_route.claims if r.kind == "cell" and r[1:4] == hover_cell[1:4])
    for step_idx in range(max(0, min_final_step - 30), min_final_step):
        forbidden.add(RowKey(("cell", final_cell[1], final_cell[2], final_cell[3], step_idx)))
    for step_idx in range(max(0, min_hover_step - 30), min_hover_step):
        forbidden.add(RowKey(("cell", hover_cell[1], hover_cell[2], hover_cell[3], step_idx)))
    assert late_route.claims.isdisjoint(forbidden)
    return graph, graph_off, model, settings, seed0, s1, late_route, final_cell, hover_cell, forbidden


def test_fcfs_endpoint_dp_suffix_bound_and_horizon_clamp() -> None:
    """Verify FCFS SuffixTableBound admissibility, horizon clamping, optimal/infeasible stops, and 2-end escalation."""
    from freespace_sim.planner.zeta import search
    from freespace_sim.planner.zeta.compact import _RowTable
    from freespace_sim.planner.zeta.endpoint_dp import INF, build_suffix_table_bound, run_endpoint_dp_check
    from freespace_sim.planner.zeta.price_floor import prepare_price_floor

    graph, graph_off, model, settings, seed0, s1, late_route, _final_cell, hover_cell, forbidden = (
        _fcfs_endpoint_dp_fixture()
    )
    fcfs_opts = graph.options
    base_dep = seed0.departure_step
    seeds = graph.seed_routes(model)
    min_hover_step = min(r.step for r in late_route.claims if r.kind == "cell" and r[1:4] == hover_cell[1:4])

    # Infinite-incumbent SuffixTableBound admissibility + max_table_states horizon cap.
    bound = build_suffix_table_bound(graph, {}, model, margin=math.inf, forbidden_rows=forbidden)
    assert bound is not None
    assert int((bound.sink_units >= INF).sum()) > 0
    origin_dp_node = bound.cell_ids[seed0.cell_path[0]]
    assert int((bound.first_step_table[origin_dp_node] >= INF).sum()) > 0

    rt = _RowTable({}, forbidden)
    neg, err = prepare_price_floor(())
    bound.bind(rt.rows, {}, neg, err, tol=1e-7)
    late_col = graph.canonical_column(
        Column(101, late_route.departure_step, 0, late_route.origin_lane_idx, None, late_route.cell_path, 0.0), model,
    )
    assert late_col is not None
    states = _replay_prefix_states(graph, late_col, {}, rt)
    for idx, st in enumerate(states):
        fl = bound.floor_ids(
            st["cell"], st["context"], st["stamp"], st["length"], st["positive"],  # type: ignore[arg-type]
            st["paid"], st["terminal"], st["first"], st["heading"],  # type: ignore[arg-type]
        )
        assert fl <= late_route.physical_cost + 1e-9, f"Inadmissible FCFS floor at step {idx}: {fl}"
    assert bound.floor_ids(
        states[-1]["cell"], states[-1]["context"], states[-1]["stamp"], states[-1]["length"],  # type: ignore[arg-type]
        states[-1]["positive"], states[-1]["paid"], True, False, 0,  # type: ignore[arg-type]
    ) == pytest.approx(late_route.physical_cost, abs=1e-4)

    # Blocked early terminal hover tick returns +inf.
    s1_col = graph.canonical_column(Column(101, s1.departure_step, 0, s1.origin_lane_idx, None, s1.cell_path, 0.0), model)
    assert s1_col is not None
    s1_term = _replay_prefix_states(graph, s1_col, {}, rt)[-1]
    assert bound.floor_ids(
        s1_term["cell"], s1_term["context"], s1_term["stamp"], s1_term["length"],  # type: ignore[arg-type]
        s1_term["positive"], s1_term["paid"], True, False, 0,  # type: ignore[arg-type]
    ) == math.inf

    # Capping max_table_states under infinite/finite incumbent clamps last_departure (< latest_departure_step).
    states_per_tick = len(bound.cell_ids) * bound.n_headings
    tight_max_states = (bound.ticks - 12) * states_per_tick
    capped_graph = ZetaGraph(
        graph.fg, graph.cfg, graph.row_index, replace(fcfs_opts, endpoint_dp_max_states=tight_max_states),
    )
    capped_out = run_endpoint_dp_check(capped_graph, {}, settings, forbidden, incumbent_cost=math.inf)
    assert capped_out.declined_reason is None and capped_out.suffix_bound is not None
    assert capped_out.suffix_bound.table_states <= tight_max_states
    assert graph.fg.base_step <= capped_out.suffix_bound.last_departure < graph.fg.latest_departure_step
    assert capped_out.cost_floor <= late_route.physical_cost + 1e-8
    capped_finite_out = run_endpoint_dp_check(capped_graph, {}, settings, forbidden, incumbent_cost=120.0)
    assert capped_finite_out.declined_reason is None and capped_finite_out.suffix_bound is not None
    assert capped_finite_out.suffix_bound.table_states <= tight_max_states
    assert graph.fg.base_step <= capped_finite_out.suffix_bound.last_departure < graph.fg.latest_departure_step
    capped_out.suffix_bound.bind(rt.rows, {}, neg, err, tol=1e-7)
    beyond_ctx = (
        capped_out.suffix_bound.last_departure + 1,
        states[0]["context"][1],  # type: ignore[index]
        None,
        states[0]["context"][3],  # type: ignore[index]
        float((capped_out.suffix_bound.last_departure + 1 - base_dep) * graph.cfg.dt_s),
        states[0]["context"][5],  # type: ignore[index]
    )
    assert capped_out.suffix_bound.floor_ids(
        states[0]["cell"], beyond_ctx, states[0]["stamp"], 0.0, 0.0,  # type: ignore[arg-type]
        states[0]["paid"], False, True, 0,  # type: ignore[arg-type]
    ) == -math.inf

    # Immediate checkpoint "optimal" stop in FCFS search (1-leg witness clear at late_route).
    res_opt = search(graph, {}, settings, forbidden_rows=forbidden)
    res_opt_off = search(graph_off, {}, settings, forbidden_rows=forbidden)
    assert res_opt.complete and res_opt.reason == "optimal" and res_opt.route is not None
    assert res_opt.route.claims.isdisjoint(forbidden)
    assert res_opt.priced_cost == pytest.approx(res_opt_off.priced_cost, abs=1e-7)
    assert res_opt.expanded == 4 and res_opt.endpoint_dp_checks == 1 and res_opt.endpoint_dp_stops == 1
    assert res_opt.merge_error_bound == 0.0

    # Blocked first-two takeoff links: Stage 1 solves takeoff_block directly without escalating,
    # while adding positive Link-2 prices exercises Stage-2 prefix_rows treating blocked takeoff edges
    # as infeasible branches (never declining) and returning a clean disjoint route.
    takeoff_block: set[RowKey] = set()
    for d in range(base_dep, base_dep + 4):
        for s in seeds:
            sr = graph.canonical_route(replace(s, departure_step=d), model)
            if sr is None:
                continue
            for vol in graph.intent(sr).volumes[1:3]:
                for r in graph.rows(vol):
                    if r.kind == "cell" and r not in late_route.claims:
                        takeoff_block.add(r)
    out_two_end = run_endpoint_dp_check(graph, {}, settings, takeoff_block, incumbent_cost=math.inf)
    assert out_two_end.declined_reason is None
    assert out_two_end.route is not None and out_two_end.route.claims.isdisjoint(takeoff_block)
    res_two_end = search(graph, {}, settings, forbidden_rows=takeoff_block)
    res_two_end_off = search(graph_off, {}, settings, forbidden_rows=takeoff_block)
    assert res_two_end.complete and res_two_end.reason == "optimal" and res_two_end.route is not None
    assert res_two_end.route.claims.isdisjoint(takeoff_block)
    assert res_two_end.priced_cost == pytest.approx(res_two_end_off.priced_cost, abs=1e-7)
    assert res_two_end.expanded == 4 and res_two_end.endpoint_dp_stops == 1
    takeoff_link2_prices = {
        r: 20.0 for r in graph.rows(graph.intent(late_route).volumes[2])
        if r.kind == "cell" and r not in takeoff_block
    }
    out_two_end_priced = run_endpoint_dp_check(
        graph, takeoff_link2_prices, settings, takeoff_block, incumbent_cost=math.inf,
    )
    assert out_two_end_priced.declined_reason is None and out_two_end_priced.two_end_used is True
    assert out_two_end_priced.route is not None and out_two_end_priced.route.claims.isdisjoint(takeoff_block)

    # Immediate checkpoint "infeasible" stop when all departures across horizon are blocked.
    all_hover_blocked = {
        RowKey(("cell", hover_cell[1], hover_cell[2], hover_cell[3], step_idx))
        for step_idx in range(0, min_hover_step + 80)
    }
    res_inf = search(graph, {}, settings, forbidden_rows=all_hover_blocked)
    res_inf_off = search(graph_off, {}, settings, forbidden_rows=all_hover_blocked)
    assert res_inf.route is None and res_inf_off.route is None
    assert res_inf.complete and res_inf.reason == "infeasible" and res_inf.lower_bound == math.inf
    assert res_inf.expanded == 4 and res_inf.endpoint_dp_checks == 1 and res_inf.endpoint_dp_stops == 1


def test_fcfs_endpoint_dp_handoff_validator_and_queued_destination() -> None:
    """Verify SuffixTableBound handoff under endpoint_validator and queued-destination search caps."""
    from freespace_sim.planner.zeta import search
    from freespace_sim.planner.zeta.model import Route

    graph, _graph_off, model, settings, seed0, _s1, late_route, _final_cell, hover_cell, forbidden = (
        _fcfs_endpoint_dp_fixture()
    )
    fcfs_opts = graph.options
    base_dep = seed0.departure_step
    min_hover_step = min(r.step for r in late_route.claims if r.kind == "cell" and r[1:4] == hover_cell[1:4])

    # Mid-route forbidden_rows obstacle + endpoint_validator: SuffixTableBound handoff preserves exact cost.
    straight = late_route.cell_path
    mid_q, mid_r = straight[10]
    bypass_route = None
    bypass_row = mid_r - 1
    cells_set = set(graph.cells)
    for cand_mid, row_choice in (
        ([(mid_q - 2, mid_r), (mid_q, mid_r - 1), (mid_q + 1, mid_r - 1), (mid_q + 2, mid_r)], mid_r - 1),
        ([(mid_q - 2, mid_r), (mid_q - 1, mid_r + 1), (mid_q, mid_r + 1), (mid_q + 2, mid_r)], mid_r + 1),
    ):
        p = (
            straight[: straight.index((mid_q - 2, mid_r))]
            + tuple(cand_mid)
            + straight[straight.index((mid_q + 2, mid_r)) + 1 :]
        )
        if all(c in cells_set for c in p):
            r_try = graph.canonical_route(
                Route(101, base_dep + 7, 0, seed0.origin_lane_idx, None, p, 0.0), model,
            )
            if r_try is not None:
                bypass_route = r_try
                bypass_row = row_choice
                break
    assert bypass_route is not None
    mid_forbidden = set(forbidden)
    for r_off in range(-6, 7):
        if mid_r + r_off == bypass_row:
            continue
        for step_idx in range(base_dep, min_hover_step + 40):
            cand = RowKey(("cell", mid_q, mid_r + r_off, hover_cell[3], step_idx))
            if cand not in bypass_route.claims:
                mid_forbidden.add(cand)
    rejected_t0 = (base_dep + 6) * graph.cfg.dt_s
    validator = lambda intent: abs(intent.volumes[0].t_start - rejected_t0) > 1e-6  # noqa: E731
    val_graph_on = ZetaGraph(
        graph.fg, graph.cfg, graph.row_index, fcfs_opts, endpoint_validator=validator,
    )
    val_graph_off = ZetaGraph(
        graph.fg, graph.cfg, graph.row_index, replace(fcfs_opts, endpoint_dp_check=False),
        endpoint_validator=validator,
    )
    res_mid_on = search(val_graph_on, {}, settings, forbidden_rows=mid_forbidden)
    res_mid_off = search(val_graph_off, {}, settings, forbidden_rows=mid_forbidden)
    assert res_mid_on.route is not None and res_mid_off.route is not None
    assert res_mid_on.route.claims.isdisjoint(mid_forbidden)
    assert validator(val_graph_on.intent(res_mid_on.route))
    assert res_mid_on.priced_cost == pytest.approx(res_mid_off.priced_cost, abs=1e-7)
    assert res_mid_on.endpoint_dp_checks == 1 and res_mid_on.endpoint_dp_handoffs == 1
    assert res_mid_on.bound_pruned > 0
    assert res_mid_on.expanded < res_mid_off.expanded

    # FCFS queue_destination_check under early_return=False, target_cost=None:
    unseeded_no_q = ZetaGraph(
        graph.fg, graph.cfg, graph.row_index,
        replace(fcfs_opts, endpoint_dp_check=False, queue_destination_check=False, seed_ladder_steps=0),
    )
    res_full_no_q = search(unseeded_no_q, {}, settings, forbidden_rows=forbidden)
    assert res_full_no_q.route is not None and res_full_no_q.queued_destination_checks == 0
    unseeded_with_q = ZetaGraph(
        graph.fg, graph.cfg, graph.row_index,
        replace(fcfs_opts, endpoint_dp_check=False, queue_destination_check=True, seed_ladder_steps=0),
    )
    res_full_with_q = search(unseeded_with_q, {}, settings, forbidden_rows=forbidden)
    assert res_full_with_q.queued_destination_checks >= 1
    assert res_full_with_q.priced_cost == pytest.approx(res_full_no_q.priced_cost, abs=1e-7)

    # Label cap triggered after the first terminal label is queued before pop:
    unseeded_no_q.options = replace(unseeded_no_q.options, max_labels=res_full_no_q.generated - 1)
    unseeded_with_q.options = replace(unseeded_with_q.options, max_labels=res_full_no_q.generated - 1)
    res_lcap_no_q = search(unseeded_no_q, {}, settings, forbidden_rows=forbidden)
    res_lcap_with_q = search(unseeded_with_q, {}, settings, forbidden_rows=forbidden)
    assert res_lcap_no_q.route is None and res_lcap_no_q.reason == "search_cap"
    assert res_lcap_no_q.queued_destination_checks == 0
    assert res_lcap_with_q.route is not None and res_lcap_with_q.reason == "search_cap"
    assert res_lcap_with_q.queued_destination_checks >= 1
    assert res_lcap_with_q.route.claims.isdisjoint(forbidden)

    # Expansion cap triggered after a hover-priced terminal label is queued at a higher floor:
    hover_only_prices = {RowKey(("cell", hover_cell[1], hover_cell[2], hover_cell[3], min_hover_step)): 12.0}
    unseeded_no_q.options = replace(unseeded_no_q.options, max_labels=250_000, max_expansions=21)
    unseeded_with_q.options = replace(unseeded_with_q.options, max_labels=250_000, max_expansions=21)
    res_ecap_no_q = search(unseeded_no_q, hover_only_prices, settings, forbidden_rows=forbidden)
    res_ecap_with_q = search(unseeded_with_q, hover_only_prices, settings, forbidden_rows=forbidden)
    assert res_ecap_no_q.route is None and res_ecap_no_q.queued_destination_checks == 0
    assert res_ecap_with_q.route is not None and res_ecap_with_q.queued_destination_checks >= 1
    unseeded_no_q.options = replace(unseeded_no_q.options, max_expansions=250_000)
    unseeded_with_q.options = replace(unseeded_with_q.options, max_expansions=250_000)
    assert search(unseeded_with_q, hover_only_prices, settings, forbidden_rows=forbidden).priced_cost == pytest.approx(
        search(unseeded_no_q, hover_only_prices, settings, forbidden_rows=forbidden).priced_cost,
        abs=1e-7,
    )


def test_fcfs_seed_ladder_and_denied_leg_setup_bound() -> None:
    """Verify departure seed ladder fallback, static-wall skipping, O(1) denied-leg pre-filter, and snapped routes."""
    from freespace_sim.planner.zeta import search
    from freespace_sim.planner.zeta.model import Route

    graph, _graph_off, model, settings, seed0, _s1, late_route, _final_cell, hover_cell, forbidden = (
        _fcfs_endpoint_dp_fixture()
    )
    fcfs_opts = graph.options
    base_dep = seed0.departure_step
    min_hover_step = min(r.step for r in late_route.claims if r.kind == "cell" and r[1:4] == hover_cell[1:4])
    mid_q, mid_r = late_route.cell_path[10]
    rejected_t0 = (base_dep + 6) * graph.cfg.dt_s
    validator = lambda intent: abs(intent.volumes[0].t_start - rejected_t0) > 1e-6  # noqa: E731

    mid_straight_block = set(forbidden)
    late_straight = graph.canonical_route(replace(seed0, departure_step=base_dep + 8), model)
    assert late_straight is not None
    for step_idx in range(base_dep, min_hover_step + 40):
        for r_off in range(-6, 7):
            cand = RowKey(("cell", mid_q, mid_r + r_off, hover_cell[3], step_idx))
            if cand not in late_straight.claims:
                mid_straight_block.add(cand)
    tight_no_ladder = ZetaGraph(
        graph.fg, graph.cfg, graph.row_index,
        replace(fcfs_opts, endpoint_dp_check=False, seed_ladder_steps=0, max_expansions=5),
        endpoint_validator=validator,
    )
    tight_with_ladder = ZetaGraph(
        graph.fg, graph.cfg, graph.row_index,
        replace(fcfs_opts, endpoint_dp_check=False, seed_ladder_steps=20, max_expansions=5),
        endpoint_validator=validator,
    )
    res_tight_no_ladder = search(tight_no_ladder, {}, settings, forbidden_rows=mid_straight_block)
    res_tight_with_ladder = search(tight_with_ladder, {}, settings, forbidden_rows=mid_straight_block)
    assert res_tight_no_ladder.route is None and res_tight_no_ladder.reason == "search_cap"
    assert res_tight_with_ladder.route is not None and res_tight_with_ladder.reason == "search_cap"
    assert res_tight_with_ladder.route.claims.isdisjoint(mid_straight_block)
    assert validator(tight_with_ladder.intent(res_tight_with_ladder.route))
    assert res_tight_with_ladder.route.departure_step >= base_dep + 7

    full_no_ladder = ZetaGraph(
        graph.fg, graph.cfg, graph.row_index, replace(fcfs_opts, seed_ladder_steps=0),
        endpoint_validator=validator,
    )
    full_with_ladder = ZetaGraph(
        graph.fg, graph.cfg, graph.row_index, replace(fcfs_opts, seed_ladder_steps=20),
        endpoint_validator=validator,
    )
    res_full_no_ladder = search(full_no_ladder, {}, settings, forbidden_rows=mid_straight_block)
    res_full_with_ladder = search(full_with_ladder, {}, settings, forbidden_rows=mid_straight_block)
    assert res_full_with_ladder.route is not None and res_full_no_ladder.route is not None
    assert res_full_with_ladder.priced_cost == pytest.approx(res_full_no_ladder.priced_cost, abs=1e-7)
    assert res_full_with_ladder.expanded <= res_full_no_ladder.expanded

    # Shifts > 30 scan all ranked lanes when top-2 lanes are blocked.
    wide_graph, wide_params = _endpoint_dp_corridor_graph(
        dest_q=22, max_ground_delay_s=200.0, overrun_hops=6, price_snap=False,
    )
    wide_model = cost_model(wide_graph.cfg, wide_params)
    wide_graph = ZetaGraph(
        wide_graph.fg, wide_graph.cfg, wide_graph.row_index,
        replace(wide_graph.options, early_return=False, seed_ladder_steps=50),
    )
    wide_seeds = sorted(wide_graph.seed_routes(wide_model), key=lambda c: (c.physical_cost, c.cell_path))
    assert len(wide_seeds) >= 4
    wide_base = wide_graph.fg.base_step
    lane2_open = wide_seeds[2]
    wide_forbidden: set[RowKey] = set()
    for shift in range(0, 32):
        wide_forbidden.update(wide_graph.rows(wide_graph.endpoint(True, (wide_base + shift) * wide_graph.cfg.dt_s)))
    for blocked_seed in wide_seeds[:2]:
        for shift in range(32, 51):
            shifted = wide_graph.canonical_route(replace(blocked_seed, departure_step=wide_base + shift), wide_model)
            if shifted is None:
                continue
            for row in wide_graph.rows(wide_graph.intent(shifted).volumes[1]):
                if row.kind == "cell" and row not in lane2_open.claims:
                    wide_forbidden.add(row)
    wide_res = wide_graph.seed_routes(wide_model, forbidden_rows=wide_forbidden)
    wide_feasible = [c for c in wide_res if c.claims.isdisjoint(wide_forbidden)]
    assert wide_feasible and any(c.departure_step - wide_base > 30 for c in wide_feasible)

    # Static-wall exclusion on ranked ladder candidates:
    wall_graph = ZetaGraph(
        graph.fg, graph.cfg, graph.row_index,
        replace(fcfs_opts, endpoint_dp_check=False, seed_ladder_steps=10),
        endpoint_validator=lambda _intent: True,
    )
    _ = wall_graph.seed_routes(model)
    wall_graph._canonical.clear()
    wall_shape = wall_graph.intent(seed0).volumes[1].shape
    orig_wall_check = wall_graph._hits_static_wall
    wall_graph._hits_static_wall = lambda v: v.shape == wall_shape or orig_wall_check(v)
    called_deps: list[int] = []
    orig_canonical = wall_graph.canonical_route

    def _spied_canonical(col: Route, m: CostModel) -> Route | None:
        called_deps.append(col.departure_step - base_dep)
        return orig_canonical(col, m)

    wall_graph.canonical_route = _spied_canonical  # type: ignore[method-assign]
    wall_seeds = wall_graph.seed_routes(model, forbidden_rows=frozenset())
    assert wall_seeds and all(c.origin_lane_idx != seed0.origin_lane_idx for c in wall_seeds)
    assert all(shift == 0 for shift in called_deps)

    # Denied-leg 900-shift seed_routes pre-filter (outbound cell block + inbound RowKey.term block):
    # delayed canonical_route must never be called for horizon-blocked candidates.
    out_graph, out_params = _endpoint_dp_corridor_graph(
        dest_q=22, max_ground_delay_s=3600.0, overrun_hops=6, price_snap=False,
    )
    out_model = cost_model(out_graph.cfg, out_params)
    out_denied_graph = ZetaGraph(
        out_graph.fg, out_graph.cfg, out_graph.row_index,
        replace(out_graph.options, early_return=False, seed_ladder_steps=900),
    )
    assert out_denied_graph.fg.latest_departure_step - out_denied_graph.fg.base_step >= 900
    out_calls: list[int] = []
    orig_out_canon = out_denied_graph.canonical_route

    def _spied_out_canon(col: Route, m: CostModel) -> Route | None:
        out_calls.append(col.departure_step - out_denied_graph.fg.base_step)
        return orig_out_canon(col, m)

    out_denied_graph.canonical_route = _spied_out_canon  # type: ignore[method-assign]
    out_dest_forb = {
        RowKey(("cell", hover_cell[1], hover_cell[2], hover_cell[3], step_idx))
        for step_idx in range(out_denied_graph.fg.base_step, out_denied_graph.fg.latest_departure_step + 150)
    }
    t0 = time.perf_counter()
    out_denied_seeds = out_denied_graph.seed_routes(out_model, forbidden_rows=out_dest_forb)
    elapsed_out = time.perf_counter() - t0
    assert [c for c in out_denied_seeds if c.claims.isdisjoint(out_dest_forb)] == []
    assert all(c.departure_step == out_denied_graph.fg.base_step for c in out_denied_seeds)
    assert elapsed_out < 0.5
    assert out_calls and all(shift == 0 for shift in out_calls)

    in_graph, in_params = _endpoint_dp_corridor_graph(
        dest_q=22, max_ground_delay_s=3600.0, overrun_hops=6, price_snap=False, direction="inbound",
    )
    in_model = cost_model(in_graph.cfg, in_params)
    assert in_graph.fg.dest_terminal is not None
    in_denied_graph = ZetaGraph(
        in_graph.fg, in_graph.cfg, in_graph.row_index,
        replace(in_graph.options, early_return=False, seed_ladder_steps=900),
    )
    in_calls: list[int] = []
    orig_in_canon = in_denied_graph.canonical_route

    def _spied_in_canon(col: Route, m: CostModel) -> Route | None:
        in_calls.append(col.departure_step - in_denied_graph.fg.base_step)
        return orig_in_canon(col, m)

    in_denied_graph.canonical_route = _spied_in_canon  # type: ignore[method-assign]
    in_term_forb = {
        RowKey.term(in_denied_graph.fg.dest_terminal.id, step_idx)
        for step_idx in range(in_denied_graph.fg.base_step, in_denied_graph.fg.latest_departure_step + 150)
    }
    t0_in = time.perf_counter()
    in_denied_seeds = in_denied_graph.seed_routes(in_model, forbidden_rows=in_term_forb)
    elapsed_in = time.perf_counter() - t0_in
    assert [c for c in in_denied_seeds if c.claims.isdisjoint(in_term_forb)] == []
    assert all(c.departure_step == in_denied_graph.fg.base_step for c in in_denied_seeds)
    assert elapsed_in < 0.5
    assert in_calls and all(shift == 0 for shift in in_calls)

    # Dyadic arrival_snap_s=1.0 pre-filter retains valid delayed snapped routes at shift 12:
    out_base = out_graph.fg.base_step
    snap_graph = ZetaGraph(
        out_graph.fg, out_graph.cfg, out_graph.row_index,
        replace(out_graph.options, early_return=False, endpoint_dp_check=False, arrival_snap_s=1.0, seed_ladder_steps=40),
    )
    snap_seeds = snap_graph.seed_routes(out_model)
    assert snap_seeds
    snap_seed0 = snap_seeds[0]
    snap_shift12 = snap_graph.canonical_route(replace(snap_seed0, departure_step=out_base + 12), out_model)
    assert snap_shift12 is not None
    snap_forb: set[RowKey] = set()
    for s in snap_seeds:
        for shift in range(0, 12):
            shifted_r = snap_graph.canonical_route(replace(s, departure_step=out_base + shift), out_model)
            if shifted_r is None:
                continue
            for row in snap_graph.rows(snap_graph.intent(shifted_r).volumes[1]):
                if row.kind == "cell" and row not in snap_shift12.claims:
                    snap_forb.add(row)
    snap_ladder = snap_graph.seed_routes(out_model, forbidden_rows=snap_forb)
    assert any(
        c.claims.isdisjoint(snap_forb) and c.departure_step == out_base + 12
        for c in snap_ladder
    )


def test_endpoint_dp_exact_mode_colgen_and_blocked_priced_seeding() -> None:
    """Verify price_snap exact stops, targeted early_return=False Endpoint DP, and combined blocked+priced seeding."""
    from freespace_sim.planner.zeta import SearchSettings, search
    from freespace_sim.planner.zeta.compact import _RowTable
    from freespace_sim.planner.zeta.endpoint_dp import build_suffix_table_bound, run_endpoint_dp_check
    from freespace_sim.planner.zeta.price_floor import prepare_price_floor

    graph, graph_off, model, settings, seed0, _s1, late_route, final_cell, hover_cell, forbidden = (
        _fcfs_endpoint_dp_fixture()
    )
    fcfs_opts = graph.options
    min_final_step = min(r.step for r in late_route.claims if r.kind == "cell" and r[1:4] == final_cell[1:4])
    min_hover_step = min(r.step for r in late_route.claims if r.kind == "cell" and r[1:4] == hover_cell[1:4])

    # early_return=False + price_snap=True stops immediately with complete=True, reason="optimal", uncertainty=0.
    sub_eps_prices = {
        RowKey(("cell", hover_cell[1], hover_cell[2], hover_cell[3], step_idx)): 5e-7
        for step_idx in range(min_hover_step, min_hover_step + 4)
    }
    snap_fcfs_graph = ZetaGraph(
        graph.fg, graph.cfg, graph.row_index, replace(fcfs_opts, price_snap=True),
    )
    for snap_settings in (
        SearchSettings(model, 1e-6),
        SearchSettings(model, 1e-6, 100.0, lambda _c, _d: True),
    ):
        res_snap = search(snap_fcfs_graph, sub_eps_prices, snap_settings, forbidden_rows=forbidden)
        assert res_snap.complete and res_snap.reason == "optimal"
        assert res_snap.expanded == 4 and res_snap.endpoint_dp_checks == 1 and res_snap.endpoint_dp_stops == 1
        assert res_snap.merge_error_bound == 0.0

    # ColGen targeted exact-pricing (early_return=False, target_cost != None, endpoint_dp_check=True)
    # stops with optimal without invoking accepts(), and tight max_states clamps under early_return=True too.
    accepts_search_calls = 0

    def _forbid_accepts_search(_phys: float, _claim: float) -> bool:
        nonlocal accepts_search_calls
        accepts_search_calls += 1
        return True

    exact_colgen_settings = SearchSettings(model, 1e-6, late_route.physical_cost + 50.0, _forbid_accepts_search)
    res_exact_cg = search(graph, {}, exact_colgen_settings, forbidden_rows=forbidden)
    res_exact_cg_off = search(graph_off, {}, exact_colgen_settings, forbidden_rows=forbidden)
    assert res_exact_cg.complete and res_exact_cg.reason == "optimal"
    assert res_exact_cg.endpoint_dp_checks == 1 and res_exact_cg.endpoint_dp_stops == 1
    assert accepts_search_calls == 0
    assert res_exact_cg.priced_cost == pytest.approx(res_exact_cg_off.priced_cost, abs=1e-7)

    bound_ref = build_suffix_table_bound(graph, {}, model, margin=math.inf, forbidden_rows=forbidden)
    assert bound_ref is not None
    tight_max_states = (bound_ref.ticks - 12) * len(bound_ref.cell_ids) * bound_ref.n_headings
    er_capped_graph = ZetaGraph(
        graph.fg, graph.cfg, graph.row_index,
        replace(fcfs_opts, early_return=True, endpoint_dp_max_states=tight_max_states),
    )
    er_capped_out = run_endpoint_dp_check(
        er_capped_graph, {}, SearchSettings(model, 1e-6, seed0.physical_cost + 50.0, lambda _c, _d: True),
        forbidden, incumbent_cost=math.inf,
    )
    assert er_capped_out.declined_reason is None and er_capped_out.suffix_bound is not None
    assert er_capped_out.suffix_bound.table_states <= tight_max_states
    assert graph.fg.base_step <= er_capped_out.suffix_bound.last_departure < graph.fg.latest_departure_step

    # Simultaneous positive dual prices on final link + destination hover combined with forbidden_rows
    # blocking early destination/final-link ticks (exercises _seed_suffix_sequence_kernel with has_blk=True):
    both_prices = {
        **{
            RowKey(("cell", final_cell[1], final_cell[2], final_cell[3], step_idx)): 18.0
            for step_idx in range(min_final_step, min_final_step + 4)
        },
        **{
            RowKey(("cell", hover_cell[1], hover_cell[2], hover_cell[3], step_idx)): 12.0
            for step_idx in range(min_hover_step, min_hover_step + 4)
        },
    }
    b_both = build_suffix_table_bound(graph, both_prices, model, margin=math.inf, forbidden_rows=forbidden)
    assert b_both is not None
    out_both = run_endpoint_dp_check(graph, both_prices, settings, forbidden, incumbent_cost=math.inf)
    assert out_both.declined_reason is None and out_both.route is not None
    res_both = search(graph, both_prices, settings, forbidden_rows=forbidden)
    res_both_off = search(graph_off, both_prices, settings, forbidden_rows=forbidden)
    assert res_both.route is not None and res_both.route.claims.isdisjoint(forbidden)
    assert res_both.priced_cost == pytest.approx(res_both_off.priced_cost, abs=1e-7)
    rt_both = _RowTable(both_prices, forbidden)
    neg_b, err_b = prepare_price_floor(both_prices.values())
    b_both.bind(rt_both.rows, both_prices, neg_b, err_b, tol=1e-7)
    opt_both_col = graph.canonical_column(
        Column(101, res_both.route.departure_step, 0, res_both.route.origin_lane_idx, None, res_both.route.cell_path, 0.0),
        model,
    )
    assert opt_both_col is not None
    for st in _replay_prefix_states(graph, opt_both_col, both_prices, rt_both):
        fl_b = b_both.floor_ids(
            st["cell"], st["context"], st["stamp"], st["length"], st["positive"],  # type: ignore[arg-type]
            st["paid"], st["terminal"], st["first"], st["heading"],  # type: ignore[arg-type]
        )
        assert fl_b <= res_both.priced_cost + 1e-7

    # Targeted early_return=False check escalates to 2-end when target_cost >> active_best
    # and never invokes accepts() when early_return=False.
    link2_prices = {r: 20.0 for r in graph.rows(graph.intent(seed0).volumes[2]) if r.kind == "cell"}
    targeted_exact = SearchSettings(model, 1e-6, 200.0, lambda _c, _d: True)
    out_targeted = run_endpoint_dp_check(graph, link2_prices, targeted_exact, incumbent_cost=math.inf)
    assert out_targeted.two_end_used is True and out_targeted.route is not None
    out_targeted_known = run_endpoint_dp_check(
        graph, link2_prices, targeted_exact, known_routes={out_targeted.route}, incumbent_cost=math.inf,
    )
    assert out_targeted_known.route == out_targeted.route
    tiny_out = run_endpoint_dp_check(
        graph, {}, SearchSettings(CostModel(ground_weight=1e-310, air_weight=1.5)), incumbent_cost=50.0,
    )
    assert tiny_out.declined_reason is None
    accepts_calls = 0

    def _forbid_accepts(_phys: float, _claim: float) -> bool:
        nonlocal accepts_calls
        accepts_calls += 1
        return True

    _ = run_endpoint_dp_check(
        graph, link2_prices, SearchSettings(model, 1e-6, 200.0, _forbid_accepts), incumbent_cost=math.inf,
    )
    assert accepts_calls == 0

def test_fcfs_endpoint_dp_whole_corridor_inbound_and_template_parity() -> None:
    """Verify whole-corridor forbidden DP propagation, inbound/hub-to-hub bounds, NativeSuffixBound, and template parity."""
    import importlib.util
    from freespace_sim.planner.zeta import SearchSettings, search
    from freespace_sim.planner.zeta.compact import _RowTable
    from freespace_sim.planner.zeta.endpoint_dp import (
        _has_base_wall_methods,
        _verified_footprint_template,
        run_endpoint_dp_check,
    )
    from freespace_sim.planner.zeta.search import ZetaGraph as BaseZetaGraph
    from freespace_sim.planner.zeta.price_floor import prepare_price_floor
    from freespace_sim.planner.zeta.priority import TIE_BAND

    graph, graph_off, model, settings, seed0, _s1, late_route, _final_cell, hover_cell, forbidden = (
        _fcfs_endpoint_dp_fixture()
    )
    fcfs_opts = graph.options
    base_params = ColGenParams(
        solver="highs",
        turn_below_90=True,
        zeta_pricing_gain_stop=0.001,
        max_air_overrun_hops=6,
    )
    neg, err = prepare_price_floor(())
    res_opt = search(graph, {}, settings, forbidden_rows=forbidden)
    assert res_opt.complete and res_opt.reason == "optimal"

    # Whole-corridor interior forbidden_rows inside Endpoint DP (propagate): blocks interior mid-corridor
    # cells across early departures (forcing ground delay or spatial detour), settles immediately in FCFS,
    # and matches general CSR scan parity ("neighbors" override) bit-for-bit.
    mid_q_only, mid_r_only = seed0.cell_path[10]
    mid_only_forbidden: set[RowKey] = set()
    mid_vol = graph.intent(seed0).volumes[10]
    mid_steps = sorted(r.step for r in graph.rows(mid_vol) if r.kind == "cell" and r[1] == mid_q_only)
    mid_step_hi = max(mid_steps) + 4
    mid_step_lo = min(mid_steps)
    for r_off in range(-6, 7):
        for s_idx in range(mid_step_lo, mid_step_hi + 1):
            mid_only_forbidden.add(RowKey(("cell", mid_q_only, mid_r_only + r_off, hover_cell[3], s_idx)))
    out_mid_forb = run_endpoint_dp_check(graph, {}, settings, mid_only_forbidden, incumbent_cost=math.inf)
    assert out_mid_forb.declined_reason is None and out_mid_forb.suffix_bound is not None
    assert out_mid_forb.cost_floor > seed0.physical_cost + 1.0
    assert out_mid_forb.route is not None and out_mid_forb.route.claims.isdisjoint(mid_only_forbidden)
    res_mid_only_on = search(graph, {}, settings, forbidden_rows=mid_only_forbidden)
    res_mid_only_off = search(graph_off, {}, settings, forbidden_rows=mid_only_forbidden)
    assert res_mid_only_on.complete and res_mid_only_on.reason == "optimal"
    assert res_mid_only_on.expanded == 4 and res_mid_only_on.endpoint_dp_stops == 1
    assert res_mid_only_on.priced_cost == pytest.approx(res_mid_only_off.priced_cost, abs=1e-7)
    general_mid_graph = ZetaGraph(graph.fg, graph.cfg, graph.row_index, fcfs_opts)
    orig_mid_neighbors = general_mid_graph.neighbors
    general_mid_graph.neighbors = lambda cell: orig_mid_neighbors(cell)
    general_mid_out = run_endpoint_dp_check(
        general_mid_graph, {}, settings, mid_only_forbidden, incumbent_cost=math.inf,
    )
    assert general_mid_out.suffix_bound is not None
    assert np.array_equal(out_mid_forb.suffix_bound.table, general_mid_out.suffix_bound.table)
    assert out_mid_forb.cost_floor == general_mid_out.cost_floor
    assert out_mid_forb.route == general_mid_out.route

    # Spatial detour around narrow mid-corridor block (no ground delay needed).
    narrow_mid_forb = {
        RowKey(("cell", mid_q_only, mid_r_only, hover_cell[3], s_idx))
        for s_idx in range(mid_step_lo, mid_step_hi + 20)
    }
    out_narrow = run_endpoint_dp_check(graph, {}, settings, narrow_mid_forb, incumbent_cost=math.inf)
    assert out_narrow.declined_reason is None and out_narrow.route is not None
    assert out_narrow.route.claims.isdisjoint(narrow_mid_forb)
    assert out_narrow.cost_floor <= out_narrow.route.physical_cost + 1e-8

    # 13. Inbound return-to-hub (origin_terminal=None, dest_terminal=hub) and hub-to-hub Endpoint DP + SuffixTableBound:
    # respects protected terminal cylinder exemptions, blocks/prices RowKey.term rows, and matches uncompiled search.
    circum_r = hg.circumradius(graph.cfg)
    ret_dest = graph.fg.request.origin
    ret_origin = vec(
        float(ret_dest[0]) + 2_200.0,
        float(ret_dest[1]) + 400.0,
        graph.cfg.ground_level_m,
    )
    ret_hub = graph.fg.origin_terminal
    assert ret_hub is not None
    ret_req = FlightRequest(202, ret_origin, ret_dest, 200.0, 200.0, origin_terminal=None, dest_terminal=ret_hub)
    ret_cfg = replace(graph.cfg, max_ground_delay_s=24.0)
    ret_fg = build_flight_graph(ret_req, ret_cfg, [(ret_dest, ret_hub)], base_params)
    ret_graph = ZetaGraph(ret_fg, ret_cfg, graph.row_index, fcfs_opts)
    ret_model = cost_model(ret_cfg, base_params)
    ret_settings = SearchSettings(model=ret_model)
    ret_seeds = ret_graph.seed_routes(ret_model)
    assert ret_seeds
    ret_seed0 = ret_seeds[0]
    assert ret_seed0.dest_lane_idx is not None

    # Adding cell rows inside protected dest hub center must NOT block inbound Endpoint DP routes.
    hub_cell = hg.enu_to_axial(float(ret_dest[0]), float(ret_dest[1]), circum_r)
    hub_cell_rows = {
        RowKey(("cell", hub_cell[0], hub_cell[1], 0, s_idx))
        for s_idx in range(ret_fg.base_step, ret_fg.latest_departure_step + 120)
    }
    out_ret_cell_ok = run_endpoint_dp_check(ret_graph, {}, ret_settings, hub_cell_rows, incumbent_cost=math.inf)
    assert out_ret_cell_ok.declined_reason is None and out_ret_cell_ok.route is not None
    assert out_ret_cell_ok.suffix_bound is not None

    # Blocking early dest RowKey.term steps forces delayed landing via Endpoint DP witness & SuffixTableBound.
    ret_term_steps = sorted(
        r.step for r in ret_seed0.claims if r.kind == "term" and r[1] == ret_hub.id
    )
    assert ret_term_steps
    ret_term_forb = {
        RowKey.term(ret_hub.id, s_idx)
        for s_idx in range(min(ret_term_steps), min(ret_term_steps) + 3)
    }
    out_ret_term = run_endpoint_dp_check(ret_graph, {}, ret_settings, ret_term_forb, incumbent_cost=math.inf)
    assert out_ret_term.declined_reason is None and out_ret_term.suffix_bound is not None
    assert out_ret_term.cost_floor > ret_seed0.physical_cost + 1.0
    assert out_ret_term.route is not None and out_ret_term.route.claims.isdisjoint(ret_term_forb)
    assert out_ret_term.route.dest_lane_idx is not None

    ret_graph_off = ZetaGraph(ret_fg, ret_cfg, graph.row_index, replace(fcfs_opts, endpoint_dp_check=False))
    res_ret_on = search(ret_graph, {}, ret_settings, forbidden_rows=ret_term_forb)
    res_ret_off = search(ret_graph_off, {}, ret_settings, forbidden_rows=ret_term_forb)
    assert res_ret_on.complete and res_ret_on.reason == "optimal"
    assert res_ret_on.expanded == 4 and res_ret_on.endpoint_dp_stops == 1
    assert res_ret_on.priced_cost == pytest.approx(res_ret_off.priced_cost, abs=1e-7)

    # Positive RowKey.term pricing on dest hub is supported and matches uncompiled control.
    ret_term_prices = {r: 20.0 for r in ret_term_forb}
    out_ret_priced = run_endpoint_dp_check(ret_graph, ret_term_prices, ret_settings, incumbent_cost=math.inf)
    assert out_ret_priced.declined_reason is None and out_ret_priced.route is not None
    res_ret_priced = search(ret_graph, ret_term_prices, ret_settings)
    res_ret_priced_off = search(ret_graph_off, ret_term_prices, ret_settings)
    assert res_ret_priced.priced_cost == pytest.approx(res_ret_priced_off.priced_cost, abs=1e-7)

    # Prefix-by-prefix SuffixTableBound.floor_ids admissibility across destination lanes + handoff parity vs reference.
    ret_rt = _RowTable({}, ret_term_forb)
    out_ret_term.suffix_bound.bind(ret_rt.rows, {}, neg, err, tol=1e-7)
    opt_col = Column(
        202, res_ret_on.route.departure_step, 0, None, res_ret_on.route.dest_lane_idx,
        res_ret_on.route.cell_path, 0.0,
    )
    ret_states = _replay_prefix_states(ret_graph, opt_col, {}, ret_rt)
    for st in ret_states:
        fl = out_ret_term.suffix_bound.floor_ids(
            st["cell"], st["context"], st["stamp"], st["length"], st["positive"],  # type: ignore[arg-type]
            st["paid"], st["terminal"], st["first"], st["heading"],  # type: ignore[arg-type]
        )
        assert fl <= res_ret_on.route.physical_cost + 1e-9
    assert out_ret_term.suffix_bound.floor_ids(
        ret_states[-1]["cell"], ret_states[-1]["context"], ret_states[-1]["stamp"],  # type: ignore[arg-type]
        ret_states[-1]["length"], ret_states[-1]["positive"], ret_states[-1]["paid"],  # type: ignore[arg-type]
        True, False, 0,
    ) == pytest.approx(res_ret_on.route.physical_cost, abs=1e-4)

    ret_mid_idx = len(ret_seed0.cell_path) // 2
    ret_mid_q, ret_mid_r = ret_seed0.cell_path[ret_mid_idx]
    ret_mid_step = max(
        r.step for r in ret_graph.rows(ret_graph.intent(ret_seed0).volumes[ret_mid_idx]) if r.kind == "cell"
    )
    ret_val_forb = set(ret_term_forb)
    for r_off in range(-4, 5):
        if r_off != 1:
            for s_idx in range(ret_fg.base_step, ret_mid_step + 40):
                ret_val_forb.add(RowKey(("cell", ret_mid_q, ret_mid_r + r_off, 0, s_idx)))
    ret_bad_t0 = res_ret_on.route.departure_step * ret_cfg.dt_s
    ret_validator = lambda intent: abs(intent.volumes[0].t_start - ret_bad_t0) > 1e-6  # noqa: E731
    ret_val_on = ZetaGraph(ret_fg, ret_cfg, graph.row_index, fcfs_opts, endpoint_validator=ret_validator)
    ret_val_uncompiled = ZetaGraph(
        ret_fg, ret_cfg, graph.row_index,
        replace(fcfs_opts, endpoint_dp_check=False, compiled_loop=False, compiled_history=False,
                compiled_route_coverage=False, native_state_index=False, compiled_search=False),
        endpoint_validator=ret_validator,
    )
    res_ret_val_on = search(ret_val_on, {}, ret_settings, forbidden_rows=ret_val_forb)
    res_ret_val_ref = search(ret_val_uncompiled, {}, ret_settings, forbidden_rows=ret_val_forb)
    assert res_ret_val_on.endpoint_dp_handoffs == 1 and res_ret_val_on.bound_pruned > 0
    assert res_ret_val_on.priced_cost == pytest.approx(res_ret_val_ref.priced_cost, abs=1e-7)

    # Hub-to-hub Endpoint DP & search parity:
    dest_hub2 = Terminal("endpoint_dp_dest_hub#1", capacity=40, radius=180.0)
    tt_rows = network_mod.RowIndex()
    tt_rows.register_terminal(ret_hub)
    tt_rows.register_terminal(dest_hub2)
    tt_req = FlightRequest(203, ret_dest, ret_origin, 200.0, 200.0, origin_terminal=ret_hub, dest_terminal=dest_hub2)
    tt_fg = build_flight_graph(tt_req, ret_cfg, [(ret_dest, ret_hub), (ret_origin, dest_hub2)], base_params)
    tt_graph_on = ZetaGraph(tt_fg, ret_cfg, tt_rows, fcfs_opts)
    tt_graph_off = ZetaGraph(tt_fg, ret_cfg, tt_rows, replace(fcfs_opts, endpoint_dp_check=False))
    out_tt = run_endpoint_dp_check(tt_graph_on, {}, ret_settings, incumbent_cost=math.inf)
    assert out_tt.declined_reason is None and out_tt.route is not None
    assert out_tt.route.origin_lane_idx is not None and out_tt.route.dest_lane_idx is not None
    res_tt_on = search(tt_graph_on, {}, ret_settings)
    res_tt_off = search(tt_graph_off, {}, ret_settings)
    assert res_tt_on.complete and res_tt_on.reason == "optimal"
    assert res_tt_on.priced_cost == pytest.approx(res_tt_off.priced_cost, abs=1e-7)

    # Pre-origin-cone query admissibility + NativeSuffixBound/floor_indexed parity under full backward
    # relaxation, out-of-horizon + multi-subpart (nsub=1 and nsub=2) forbidden_rows parity, and skip_bound_on_stop.

    ret_cells = tuple(
        sorted(ret_graph.cells | {c for _, c, _ in ret_graph.origins} | {c for _, c in ret_graph.destinations})
    )
    ret_cell_idx = {c: idx for idx, c in enumerate(ret_cells)}
    ret_contexts = [ret_states[0]["context"]]  # type: ignore[list-item]
    out_ret_term.suffix_bound.bind_search_tables(ret_cells, ret_contexts)  # type: ignore[arg-type]
    pre_cone_st = ret_states[len(ret_states) // 2]
    fl_pre = out_ret_term.suffix_bound.floor_ids(
        pre_cone_st["cell"], ret_states[0]["context"], ret_states[0]["stamp"],  # type: ignore[arg-type]
        pre_cone_st["length"], pre_cone_st["positive"], pre_cone_st["paid"],  # type: ignore[arg-type]
        False, False, pre_cone_st["heading"],  # type: ignore[arg-type]
    )
    assert math.isfinite(fl_pre)
    assert fl_pre == out_ret_term.suffix_bound.floor_indexed(
        ret_cell_idx[pre_cone_st["cell"]], 0, ret_states[0]["stamp"],  # type: ignore[arg-type,index]
        pre_cone_st["length"], pre_cone_st["positive"], pre_cone_st["paid"],  # type: ignore[arg-type]
        False, False, pre_cone_st["heading"],  # type: ignore[arg-type]
    )
    if importlib.util.find_spec("Cython") is not None:
        import sys
        from freespace_sim.planner.zeta.native import prepare_compiled_loop

        native_mod_name, _ = prepare_compiled_loop()
        native_ret_sb = sys.modules[native_mod_name]._NativeSuffixBound(
            out_ret_term.suffix_bound, ret_contexts, ret_cells,
        )
        assert native_ret_sb.floor_at(
            ret_cell_idx[pre_cone_st["cell"]], 0, ret_states[0]["stamp"],  # type: ignore[arg-type,index]
            pre_cone_st["length"], pre_cone_st["positive"], pre_cone_st["paid"],  # type: ignore[arg-type]
            False, False, pre_cone_st["heading"],  # type: ignore[arg-type]
        ) == fl_pre
        for st in ret_states:
            expected_fl = out_ret_term.suffix_bound.floor_indexed(
                ret_cell_idx[st["cell"]], 0, st["stamp"], st["length"], st["positive"],  # type: ignore[arg-type,index]
                st["paid"], st["terminal"], st["first"], st["heading"],  # type: ignore[arg-type]
            )
            assert native_ret_sb.floor_at(
                ret_cell_idx[st["cell"]], 0, st["stamp"], st["length"], st["positive"],  # type: ignore[arg-type,index]
                st["paid"], st["terminal"], st["first"], st["heading"],  # type: ignore[arg-type]
            ) == expected_fl

    # Exercise both nsub=1 and nsub=2 (~208m hex12 diagonal) edges + far out-of-horizon forbidden rows.
    diag_target = (mid_q_only + 2, mid_r_only - 1)
    assert diag_target in graph.cells
    diag_steps = sorted(
        r.step for r in graph.rows(graph.intent(late_route).volumes[10]) if r.kind == "cell"
    )
    hybrid_forb = {
        RowKey(("cell", mid_q_only, mid_r_only, hover_cell[3], s_idx))
        for s_idx in range(min(diag_steps), max(diag_steps) + 6)
    } | {
        RowKey(("cell", diag_target[0], diag_target[1], hover_cell[3], s_idx))
        for s_idx in range(min(diag_steps), max(diag_steps) + 6)
    } | {
        RowKey(("cell", mid_q_only, mid_r_only, hover_cell[3], graph.fg.latest_departure_step + 400))
    }
    assert _verified_footprint_template(graph.cfg, float(graph.fg.levels[0]), graph._offsets)[2] is True
    hybrid_out = run_endpoint_dp_check(graph, {}, settings, hybrid_forb, incumbent_cost=math.inf)
    general_hybrid_graph = ZetaGraph(graph.fg, graph.cfg, graph.row_index, fcfs_opts)
    orig_h_neighbors = general_hybrid_graph.neighbors
    general_hybrid_graph.neighbors = lambda cell: orig_h_neighbors(cell)
    general_hybrid_out = run_endpoint_dp_check(
        general_hybrid_graph, {}, settings, hybrid_forb, incumbent_cost=math.inf,
    )
    assert hybrid_out.suffix_bound is not None and general_hybrid_out.suffix_bound is not None
    assert np.array_equal(hybrid_out.suffix_bound.table, general_hybrid_out.suffix_bound.table)
    assert hybrid_out.cost_floor == general_hybrid_out.cost_floor
    assert hybrid_out.route == general_hybrid_out.route

    out_skip = run_endpoint_dp_check(
        graph, {}, settings, forbidden, incumbent_cost=math.inf, skip_bound_on_stop=True,
    )
    assert out_skip.declined_reason is None and out_skip.route is not None
    assert out_skip.suffix_bound is None
    assert out_skip.build_suffix_bound is not None
    deferred_sb = out_skip.build_suffix_bound()
    out_skip_eager = run_endpoint_dp_check(
        graph, {}, settings, forbidden, incumbent_cost=math.inf, skip_bound_on_stop=False,
    )
    assert deferred_sb is not None and out_skip_eager.suffix_bound is not None
    assert np.array_equal(deferred_sb.table, out_skip_eager.suffix_bound.table)
    assert out_skip.cost_floor == pytest.approx(res_opt.priced_cost, abs=1e-7)

    # Finding 1 regression: 2-end escalation + non-stopping handoff must keep Stage-1 SuffixTableBound
    # intact when defer_bound=True (`skip_bound_on_stop=True`, used by `search()`).
    esc_base_dep = seed0.departure_step
    esc_forb: set[RowKey] = set()
    for d in range(esc_base_dep, esc_base_dep + 4):
        for s in graph.seed_routes(model):
            sr = graph.canonical_route(replace(s, departure_step=d), model)
            if sr is None:
                continue
            for vol in graph.intent(sr).volumes[1:3]:
                for r in graph.rows(vol):
                    if r.kind == "cell" and r not in late_route.claims:
                        esc_forb.add(r)
    esc_prices = {
        RowKey(("cell", mid_q_only, mid_r_only + r_off, hover_cell[3], s_idx)): 6.0
        for r_off in range(-6, 7)
        for s_idx in range(mid_step_lo, mid_step_hi + 40)
    }
    out_esc_defer = run_endpoint_dp_check(
        graph, esc_prices, settings, esc_forb, incumbent_cost=math.inf, skip_bound_on_stop=True,
    )
    out_esc_eager = run_endpoint_dp_check(
        graph, esc_prices, settings, esc_forb, incumbent_cost=math.inf, skip_bound_on_stop=False,
    )
    assert out_esc_defer.declined_reason is None and out_esc_defer.two_end_used is True
    assert out_esc_defer.suffix_bound is not None and out_esc_eager.suffix_bound is not None
    assert np.array_equal(out_esc_defer.suffix_bound.table, out_esc_eager.suffix_bound.table)
    res_esc_on = search(graph, esc_prices, settings, forbidden_rows=esc_forb)
    res_esc_off = search(graph_off, esc_prices, settings, forbidden_rows=esc_forb)
    assert res_esc_on.route is not None and res_esc_on.reason == res_esc_off.reason
    assert res_esc_on.endpoint_dp_handoffs == 1
    assert res_esc_on.lower_bound <= res_esc_off.priced_cost + 1e-7
    assert res_esc_on.priced_cost == pytest.approx(res_esc_off.priced_cost, abs=1e-7)
    esc_rt = _RowTable(esc_prices, esc_forb)
    esc_neg, esc_err = prepare_price_floor(esc_prices.values())
    out_esc_defer.suffix_bound.bind(esc_rt.rows, esc_prices, esc_neg, esc_err, tol=1e-7)
    opt_esc_col = graph.canonical_column(
        Column(101, res_esc_on.route.departure_step, 0, res_esc_on.route.origin_lane_idx, None, res_esc_on.route.cell_path, 0.0),  # type: ignore[union-attr]
        model,
    )
    assert opt_esc_col is not None
    for st in _replay_prefix_states(graph, opt_esc_col, esc_prices, esc_rt):
        assert out_esc_defer.suffix_bound.floor_ids(
            st["cell"], st["context"], st["stamp"], st["length"], st["positive"],  # type: ignore[arg-type]
            st["paid"], st["terminal"], st["first"], st["heading"],  # type: ignore[arg-type]
        ) <= res_esc_off.priced_cost + 1e-7

    # Finding 2 regression: fast template vs general CSR scan parity when forbidden_rows touches
    # cells near the origin terminal where interior links (`is_first=False`) hit terminal walls.
    assert any(
        graph.parts(u, v, False, False) is None
        for u in graph.cells
        if math.dist(graph.point(u)[:2], graph.fg.request.origin[:2]) <= 2.5 * graph.options.connection_radius_m
        for v in graph.neighbors(u)
    )
    wall_forb = {
        RowKey(("cell", cq, cr, hover_cell[3], s_idx))
        for cq, cr in graph.cells
        if math.dist(graph.point((cq, cr))[:2], graph.fg.request.origin[:2]) <= 2.5 * graph.options.connection_radius_m
        for s_idx in range(graph.fg.base_step, graph.fg.base_step + 12)
    }
    wall_fast = run_endpoint_dp_check(graph, {}, settings, wall_forb, incumbent_cost=math.inf)
    wall_gen = run_endpoint_dp_check(general_hybrid_graph, {}, settings, wall_forb, incumbent_cost=math.inf)
    assert wall_fast.suffix_bound is not None and wall_gen.suffix_bound is not None
    assert np.array_equal(wall_fast.suffix_bound.table, wall_gen.suffix_bound.table)
    assert wall_fast.cost_floor == wall_gen.cost_floor

    # Combined near-terminal walled cells + open mid-corridor blocked cells on fresh graphs
    # exercises the XY obstacle AABB prefilter on both base ZetaGraph and colgen subclass
    # alongside the unprefiltered fallback loop for subclasses or method overrides.
    class _FallbackWallGraph(BaseZetaGraph):
        def _cuts_own_disk(self, a: tuple[float, float, float], b: tuple[float, float, float]) -> bool:
            return super()._cuts_own_disk(a, b)

    wall_mid_forb = wall_forb | mid_only_forbidden
    base_fast = BaseZetaGraph(graph.fg, graph.cfg, graph.row_index, fcfs_opts)
    cg_fast = ZetaGraph(graph.fg, graph.cfg, graph.row_index, fcfs_opts)
    sub_fallback = _FallbackWallGraph(graph.fg, graph.cfg, graph.row_index, fcfs_opts)
    fresh_gen = BaseZetaGraph(graph.fg, graph.cfg, graph.row_index, fcfs_opts)
    orig_fresh_neighbors = fresh_gen.neighbors
    fresh_gen.neighbors = lambda cell: orig_fresh_neighbors(cell)  # type: ignore[method-assign]
    assert _has_base_wall_methods(base_fast) is True
    assert _has_base_wall_methods(cg_fast) is True
    assert _has_base_wall_methods(sub_fallback) is False
    assert _has_base_wall_methods(fresh_gen) is False

    wm_base = run_endpoint_dp_check(base_fast, {}, settings, wall_mid_forb, incumbent_cost=math.inf)
    wm_cg = run_endpoint_dp_check(cg_fast, {}, settings, wall_mid_forb, incumbent_cost=math.inf)
    wm_sub = run_endpoint_dp_check(sub_fallback, {}, settings, wall_mid_forb, incumbent_cost=math.inf)
    wm_gen = run_endpoint_dp_check(fresh_gen, {}, settings, wall_mid_forb, incumbent_cost=math.inf)
    skipped_open = {k for k in sub_fallback._edges if not k[2] and not k[3]} - set(base_fast._edges)
    assert skipped_open
    assert skipped_open.isdisjoint(cg_fast._edges)
    for wm_out in (wm_base, wm_cg, wm_sub):
        assert wm_out.suffix_bound is not None and wm_gen.suffix_bound is not None
        assert np.array_equal(wm_out.suffix_bound.table, wm_gen.suffix_bound.table)
        assert wm_out.cost_floor == wm_gen.cost_floor
        assert wm_out.route == wm_gen.route

    # Monkeypatching `parts` on a fresh uncached ZetaGraph instance (and post-cache on `base_fast`)
    # must invalidate `_endpoint_dp_static`, disable the prefilter, and match general fallback parity.
    block_u, block_v = seed0.cell_path[10], seed0.cell_path[11]
    ov_fast_g = BaseZetaGraph(graph.fg, graph.cfg, graph.row_index, fcfs_opts)
    ov_gen_g = BaseZetaGraph(graph.fg, graph.cfg, graph.row_index, fcfs_opts)
    orig_ov_gen_neighbors = ov_gen_g.neighbors
    ov_gen_g.neighbors = lambda cell: orig_ov_gen_neighbors(cell)  # type: ignore[method-assign]
    assert ov_fast_g.parts(block_u, block_v, False, False) is not None
    orig_fast_parts = ov_fast_g.parts
    orig_gen_parts = ov_gen_g.parts
    ov_fast_g.parts = (  # type: ignore[method-assign]
        lambda src, dst, first, last: (
            None if (src == block_u and dst == block_v and not first and not last) else orig_fast_parts(src, dst, first, last)
        )
    )
    ov_gen_g.parts = (  # type: ignore[method-assign]
        lambda src, dst, first, last: (
            None if (src == block_u and dst == block_v and not first and not last) else orig_gen_parts(src, dst, first, last)
        )
    )
    assert not _has_base_wall_methods(ov_fast_g)
    ov_fast = run_endpoint_dp_check(ov_fast_g, {}, settings, mid_only_forbidden, incumbent_cost=math.inf)
    ov_gen = run_endpoint_dp_check(ov_gen_g, {}, settings, mid_only_forbidden, incumbent_cost=math.inf)
    assert ov_fast.suffix_bound is not None and ov_gen.suffix_bound is not None
    assert np.array_equal(ov_fast.suffix_bound.table, ov_gen.suffix_bound.table)
    assert ov_fast.cost_floor == ov_gen.cost_floor
    assert out_mid_forb.suffix_bound is not None
    assert not np.array_equal(ov_fast.suffix_bound.table, out_mid_forb.suffix_bound.table)

    orig_base_parts = base_fast.parts
    base_fast.parts = (  # type: ignore[method-assign]
        lambda src, dst, first, last: (
            None if (src == block_u and dst == block_v and not first and not last) else orig_base_parts(src, dst, first, last)
        )
    )
    ov_post = run_endpoint_dp_check(base_fast, {}, settings, mid_only_forbidden, incumbent_cost=math.inf)
    assert ov_post.suffix_bound is not None
    assert np.array_equal(ov_post.suffix_bound.table, ov_gen.suffix_bound.table)
    assert ov_post.cost_floor == ov_gen.cost_floor

    # Findings 3 & 4 regression: pure-Python `state_index._NativeSuffixBound.floor_at` handles
    # positive `paid` overlaps cleanly and `_NativeClosestFirstQueue` honors `priority.TIE_BAND`.
    from freespace_sim.planner.zeta import state_index as py_state_index

    ret_pq, ret_pr = ret_seed0.cell_path[-2]
    rp_prices = {
        **ret_term_prices,
        **{
            RowKey(("cell", ret_pq + dq, ret_pr + dr, 0, s_idx)): 3.0
            for dq in range(-1, 2)
            for dr in range(-2, 3)
            for s_idx in range(ret_fg.base_step, ret_fg.latest_departure_step + 150)
        },
    }
    out_rp = run_endpoint_dp_check(ret_graph, rp_prices, ret_settings, incumbent_cost=math.inf)
    assert out_rp.declined_reason is None and out_rp.suffix_bound is not None
    ret_p_rt = _RowTable(rp_prices, frozenset())
    ret_p_neg, ret_p_err = prepare_price_floor(rp_prices.values())
    out_rp.suffix_bound.bind(ret_p_rt.rows, rp_prices, ret_p_neg, ret_p_err, tol=1e-7)
    opt_rp_col = Column(
        202, ret_seed0.departure_step, 0, None, ret_seed0.dest_lane_idx,
        ret_seed0.cell_path, 0.0,
    )
    ret_p_states = _replay_prefix_states(ret_graph, opt_rp_col, rp_prices, ret_p_rt)
    assert any(
        float(st["positive"]) > 0.0
        and len(st["paid"]) > 0
        and float(out_rp.suffix_bound._suffix_row_prices[st["paid"]].sum()) > 0.0  # type: ignore[index]
        for st in ret_p_states
    )
    ret_p_contexts = [ret_p_states[0]["context"]]  # type: ignore[list-item]
    out_rp.suffix_bound.bind_search_tables(ret_cells, ret_p_contexts)  # type: ignore[arg-type]
    py_sb = py_state_index._NativeSuffixBound(out_rp.suffix_bound, ret_p_contexts, ret_cells)
    for st in ret_p_states:
        expected_fl = out_rp.suffix_bound.floor_indexed(
            ret_cell_idx[st["cell"]], 0, st["stamp"], st["length"], st["positive"],  # type: ignore[arg-type,index]
            st["paid"], st["terminal"], st["first"], st["heading"],  # type: ignore[arg-type]
        )
        assert py_sb.floor_at(
            ret_cell_idx[st["cell"]], 0, st["stamp"], st["length"], st["positive"],  # type: ignore[arg-type,index]
            st["paid"], st["terminal"], st["first"], st["heading"],  # type: ignore[arg-type]
        ) == expected_fl
    queue_impls = [py_state_index._NativeClosestFirstQueue]
    if importlib.util.find_spec("Cython") is not None:
        import sys
        from freespace_sim.planner.zeta.native import prepare_compiled_loop

        native_mod_name, _ = prepare_compiled_loop()
        queue_impls.append(sys.modules[native_mod_name]._NativeClosestFirstQueue)
    for q_cls in queue_impls:
        q = q_cls()
        assert q.tie_band == TIE_BAND
        q.push(10.0, 500.0, 0, (0, 0, 0))
        q.push(10.0 + 0.5 * TIE_BAND, 100.0, 1, (0, 1, 0))
        q.push(10.0 + 1.5 * TIE_BAND, 10.0, 2, (0, 2, 0))
        assert q.pop(10.0, 100.0) == (0, 1, 0)

    # Finding 5 regression: decline when origin and dest share a terminal ID, while supporting
    # customer-to-customer (`origin_terminal=None, dest_terminal=None`) flights end-to-end.
    shared_hub_rows = network_mod.RowIndex()
    shared_hub_rows.register_terminal(ret_hub)
    shared_req = FlightRequest(204, ret_origin, ret_dest, 200.0, 200.0, origin_terminal=ret_hub, dest_terminal=ret_hub)
    shared_fg = build_flight_graph(shared_req, ret_cfg, [(ret_origin, ret_hub), (ret_dest, ret_hub)], base_params)
    shared_graph = ZetaGraph(shared_fg, ret_cfg, shared_hub_rows, fcfs_opts)
    out_shared = run_endpoint_dp_check(shared_graph, {}, ret_settings, incumbent_cost=math.inf)
    assert out_shared.declined_reason == "shared_origin_dest_terminal"

    cc_rows = network_mod.RowIndex()
    cc_req = FlightRequest(205, ret_origin, ret_dest, 200.0, 200.0, origin_terminal=None, dest_terminal=None)
    cc_fg = build_flight_graph(cc_req, ret_cfg, [], base_params)
    cc_graph = ZetaGraph(cc_fg, ret_cfg, cc_rows, fcfs_opts)
    cc_graph_off = ZetaGraph(cc_fg, ret_cfg, cc_rows, replace(fcfs_opts, endpoint_dp_check=False))
    cc_seed0 = cc_graph.seed_routes(ret_model)[0]
    cc_mid_idx = len(cc_seed0.cell_path) // 2
    cc_mid_q, cc_mid_r = cc_seed0.cell_path[cc_mid_idx]
    cc_mid_steps = sorted(r.step for r in cc_graph.rows(cc_graph.intent(cc_seed0).volumes[cc_mid_idx]) if r.kind == "cell")
    cc_forb = {
        RowKey(("cell", cc_mid_q, cc_mid_r + r_off, 0, s_idx))
        for r_off in range(-4, 5)
        if r_off != 1
        for s_idx in range(min(cc_mid_steps), max(cc_mid_steps) + 20)
    }
    cc_prices = {
        RowKey(("cell", cc_mid_q, cc_mid_r + 1, 0, s_idx)): 4.0
        for s_idx in range(min(cc_mid_steps), max(cc_mid_steps) + 20)
    }
    out_cc = run_endpoint_dp_check(cc_graph, cc_prices, ret_settings, cc_forb, incumbent_cost=math.inf)
    assert out_cc.declined_reason is None and out_cc.suffix_bound is not None
    res_cc_on = search(cc_graph, cc_prices, ret_settings, forbidden_rows=cc_forb)
    res_cc_off = search(cc_graph_off, cc_prices, ret_settings, forbidden_rows=cc_forb)
    assert res_cc_on.route is not None and res_cc_on.reason == res_cc_off.reason
    assert res_cc_on.lower_bound <= res_cc_off.priced_cost + 1e-7
    assert res_cc_on.priced_cost == pytest.approx(res_cc_off.priced_cost, abs=1e-7)
    cc_rt = _RowTable(cc_prices, cc_forb)
    cc_neg, cc_err = prepare_price_floor(cc_prices.values())
    out_cc.suffix_bound.bind(cc_rt.rows, cc_prices, cc_neg, cc_err, tol=1e-7)
    opt_cc_col = Column(205, res_cc_on.route.departure_step, 0, None, None, res_cc_on.route.cell_path, 0.0)  # type: ignore[union-attr]
    for st in _replay_prefix_states(cc_graph, opt_cc_col, cc_prices, cc_rt):
        assert out_cc.suffix_bound.floor_ids(
            st["cell"], st["context"], st["stamp"], st["length"], st["positive"],  # type: ignore[arg-type]
            st["paid"], st["terminal"], st["first"], st["heading"],  # type: ignore[arg-type]
        ) <= res_cc_off.priced_cost + 1e-7


def test_detour_micro_ladder_shift_parity_and_filtering() -> None:
    """Shifted micro-ladders match canonical_column bit-for-bit and respect bounds/duals."""
    from freespace_sim.planner.colgen.zeta import (
        can_shift_column_steps,
        synthesize_shifted_columns,
    )

    cfg = _cfg(dt_s=2.0, max_ground_delay_s=16.0, max_detour_factor=2.5, corridor_width_m=10.0, hover_radius_m=5.0)
    fg, params = _graph(cfg, dest=(5, 0), overrun=2)
    rows = network_mod.RowIndex()
    opts = ZetaOptions(backend="reference", connection_mode="hex12", arrival_snap_s=1.0, speed_fraction=0.05)
    graph = ZetaGraph(fg, cfg, rows, opts)
    model = cost_model(cfg, params)

    detour_raw = Column(1, 2, 0, None, None, ((0, 0), (1, 0), (2, 1), (4, 0), (5, 0)), 0.0)
    anchor = graph.canonical_column(detour_raw, model)
    assert anchor is not None
    anchor_intent = graph.intent(anchor)
    assert can_shift_column_steps(graph, anchor, anchor_intent, -2, 2)

    # All ±1, ±2 shifts match full recanonicalization bit-for-bit on claims and cost.
    shifted = synthesize_shifted_columns(graph, anchor, model, steps=2)
    assert [c.departure_step - anchor.departure_step for c in shifted] == [-1, 1, -2, 2]
    for col in shifted:
        rebuilt = graph.canonical_column(replace(anchor, departure_step=col.departure_step), model)
        assert col == rebuilt

    # Respect base/latest departure bounds, forbidden rows, and improving_only reduced-cost filter.
    base_col = graph.canonical_column(replace(anchor, departure_step=fg.base_step), model)
    assert base_col is not None
    assert [c.departure_step for c in synthesize_shifted_columns(graph, base_col, model, 2)] == [
        fg.base_step + 1,
        fg.base_step + 2,
    ]
    blocked_row = min(shifted[0].claims - anchor.claims)
    unblocked = synthesize_shifted_columns(graph, anchor, model, steps=2, forbidden_rows={blocked_row})
    assert unblocked == tuple(c for c in shifted if blocked_row not in c.claims)
    assert shifted[0] not in unblocked and shifted[1] in unblocked

    expensive_row = min(shifted[1].claims - anchor.claims - shifted[0].claims)
    filtered = synthesize_shifted_columns(
        graph,
        anchor,
        model,
        steps=2,
        duals={expensive_row: 500.0},
        pi_f=params.M - anchor.delay_s - 50.0,
        benefit=params.M,
        epsilon=params.epsilon,
        improving_only=True,
    )
    assert shifted[1] not in filtered
    assert shifted[0] in filtered

    # price_zeta synthesizes shifted micro-ladder columns when an improving primary route is found.
    straight = graph.seed_columns(params)[0]
    mid_straight = next(
        row for row in straight.claims if row[0] == "cell" and row[1:3] not in ((0, 0), (5, 0))
    )
    priced = price_zeta(
        graph,
        {mid_straight: 120.0},
        params.M - straight.delay_s - 50.0,
        replace(params, zeta_detour_ladder_steps=2, zeta_pricing_gain_stop=0.0),
        known_columns=graph.seed_columns(params),
    )
    assert priced.column is not None and priced.reduced_cost > params.epsilon
    assert priced.shifted_columns
    for col in priced.shifted_columns:
        assert abs(col.departure_step - priced.column.departure_step) <= 2

    # Already-known shifted detour rungs are omitted cleanly by price_zeta.
    known_rung = priced.shifted_columns[0]
    priced_skip = price_zeta(
        graph,
        {mid_straight: 120.0},
        params.M - straight.delay_s - 50.0,
        replace(params, zeta_detour_ladder_steps=2, zeta_pricing_gain_stop=0.0),
        known_columns=(straight, known_rung),
    )
    assert known_rung not in priced_skip.shifted_columns

    # Non-dyadic dt_s cleanly falls back to graph.canonical_column and still matches exact claims.
    cfg_nd = _cfg(dt_s=0.7, max_ground_delay_s=7.0, max_detour_factor=2.5, corridor_width_m=10.0, hover_radius_m=5.0)
    fg_nd, params_nd = _graph(cfg_nd, dest=(4, 0), overrun=1)
    g_nd = ZetaGraph(fg_nd, cfg_nd, rows, replace(opts, arrival_snap_s=0.0))
    m_nd = cost_model(cfg_nd, params_nd)
    anch_nd = g_nd.canonical_column(Column(1, 2, 0, None, None, ((0, 0), (1, 0), (2, 1), (4, 0)), 0.0), m_nd)
    assert anch_nd is not None
    assert not can_shift_column_steps(g_nd, anch_nd, g_nd.intent(anch_nd), -1, 1)
    sh_nd = synthesize_shifted_columns(g_nd, anch_nd, m_nd, steps=1)
    assert len(sh_nd) == 2
    for col in sh_nd:
        assert col == g_nd.canonical_column(replace(anch_nd, departure_step=col.departure_step), m_nd)

    # Sub-ULP terminal-dwell rounding differs across negative shifts when climb_rate is non-dyadic:
    # can_shift_column_steps must reject fast shifting and fall back cleanly to canonical_column.
    hub0 = Terminal("hub0", capacity=2, radius=180.0)
    cfg_ulp = _cfg(
        dt_s=4.0,
        max_ground_delay_s=64.0,
        max_detour_factor=2.5,
        flight_levels_m=(128.0,),
        airspace_ceiling_m=160.0,
        hover_time_s=4.0,
        climb_rate_mps=15.999999999999995,
        corridor_width_m=10.0,
        hover_radius_m=5.0,
        fixed_exit_lanes=True,
    )
    def pt_ulp(cell: tuple[int, int]):
        return _point(cell, cfg_ulp) + vec(5_000.0, 5_000.0, 0.0)
    req_ulp = FlightRequest(1, pt_ulp((0, 0)), pt_ulp((5, 0)), 0.0, 0.0, origin_terminal=hub0)
    params_ulp = ColGenParams(seed_ladder_steps=0, max_air_overrun_hops=2, turn_below_90=False)
    fg_ulp = build_flight_graph(req_ulp, cfg_ulp, ((req_ulp.origin, hub0),), params_ulp)
    rows_ulp = network_mod.RowIndex()
    rows_ulp.register_terminal(hub0)
    g_ulp = ZetaGraph(fg_ulp, cfg_ulp, rows_ulp, replace(opts, arrival_snap_s=1.0))
    m_ulp = cost_model(cfg_ulp, params_ulp)
    seed_ulp = g_ulp.seed_columns(params_ulp)[0]
    anch_ulp = g_ulp.canonical_column(replace(seed_ulp, departure_step=16), m_ulp)
    assert anch_ulp is not None
    assert not can_shift_column_steps(g_ulp, anch_ulp, g_ulp.intent(anch_ulp), -15, 15)
    sh_ulp = synthesize_shifted_columns(g_ulp, anch_ulp, m_ulp, steps=15)
    assert any(c.departure_step == 1 for c in sh_ulp)
    for col in sh_ulp:
        assert col == g_ulp.canonical_column(replace(anch_ulp, departure_step=col.departure_step), m_ulp)

    # Seeded fuzz across terminals, fixed exit lanes, fractional departures, and non-dyadic climb rates:
    # every fast-shifted column must match fresh-graph canonical_column bit-for-bit.
    import random

    rng = random.Random(20261215)
    fast_checked = 0
    for _trial in range(24):
        dt_f = rng.choice((0.5, 1.0, 2.0, 4.0))
        snap_f = rng.choice((0.25, 0.5, 1.0, 2.0))
        if dt_f / snap_f != int(dt_f / snap_f):
            snap_f = dt_f
        use_hub = rng.random() < 0.6
        cfg_f = _cfg(
            dt_s=dt_f,
            max_ground_delay_s=12.0 * dt_f,
            max_detour_factor=2.5,
            time_buffer_s=rng.choice((0.0, 1.0, 1.5, 2.0)),
            hover_time_s=rng.choice((0.0, 2.0, 3.0, 4.0)),
            corridor_width_m=10.0,
            hover_radius_m=5.0,
            climb_rate_mps=rng.choice((2.5, 3.0, 8.0, 15.999999999999995)),
            fixed_exit_lanes=True if use_hub else rng.choice((False, True)),
        )
        dest_f = rng.choice(((4, 0), (5, -1), (3, 2)))
        tdep_f = rng.choice((0.0, 1.3, 3.0))
        orig_pt = _point((0, 0), cfg_f) + vec(5_000.0, 5_000.0, 0.0)
        dest_pt = _point(dest_f, cfg_f) + vec(5_000.0, 5_000.0, 0.0)
        req_f = FlightRequest(
            1, orig_pt, dest_pt, 0.0, tdep_f, origin_terminal=hub0 if use_hub else None,
        )
        params_f = ColGenParams(seed_ladder_steps=0, max_air_overrun_hops=2, turn_below_90=False)
        rows_f = network_mod.RowIndex()
        if use_hub:
            rows_f.register_terminal(hub0)
        try:
            fg_f = build_flight_graph(
                req_f, cfg_f, ((orig_pt, hub0),) if use_hub else (), params_f,
            )
        except network_mod.FlightGraphInfeasible:
            continue
        opts_f = ZetaOptions(
            backend="reference",
            connection_mode="hex12",
            arrival_snap_s=snap_f,
            speed_fraction=rng.choice((0.05, 0.1, 0.2)),
            turn_below_90=False,
        )
        g_fast = ZetaGraph(fg_f, cfg_f, rows_f, opts_f)
        m_f = cost_model(cfg_f, params_f)
        seeds_f = g_fast.seed_columns(params_f)
        if not seeds_f:
            continue
        base_f = seeds_f[0]
        for variant in range(2):
            path_f = list(base_f.cell_path)
            if variant == 1 and len(path_f) >= 2:
                mid_f = (rng.randint(0, dest_f[0]), rng.randint(-1, 2))
                path_f = [path_f[0], mid_f, path_f[-1]]
            dep_f = fg_f.base_step + rng.randint(0, 6)
            col_f = g_fast.canonical_column(
                replace(base_f, departure_step=dep_f, cell_path=tuple(path_f)), m_f,
            )
            if col_f is None:
                continue
            if can_shift_column_steps(g_fast, col_f, g_fast.intent(col_f), -6, 6):
                fast_checked += 1
            sh_f = synthesize_shifted_columns(g_fast, col_f, m_f, steps=6)
            g_ref = ZetaGraph(fg_f, cfg_f, rows_f, opts_f)
            for c_sh in sh_f:
                ref_col = g_ref.canonical_column(
                    replace(col_f, departure_step=c_sh.departure_step, claims=frozenset(), delay_s=0.0),
                    m_f,
                )
                assert ref_col == c_sh
    assert fast_checked >= 5


@pytest.mark.parametrize(
    "backend,compiled_loop",
    [("reference", False), ("compiled", False), ("compiled", True)],
)
def test_multi_column_spatially_distinct_pricing(backend: str, compiled_loop: bool) -> None:
    """Extract up to K spatially distinct improving routes while preserving valid upper bounds."""
    from freespace_sim.planner.zeta import SearchSettings, search
    from freespace_sim.planner.zeta.multi_route import route_interior_cells, route_spatial_key

    if backend == "compiled":
        pytest.importorskip("numba")
    if compiled_loop:
        pytest.importorskip("Cython")
    cfg = _cfg(max_ground_delay_s=0.0, max_detour_factor=2.5)
    fg, params = _graph(cfg, dest=(4, 0), overrun=2)
    rows = network_mod.RowIndex()
    opts = ZetaOptions(
        backend=backend,
        compiled_loop=compiled_loop,
        connection_mode="hex12",
        arrival_snap_s=1.0,
        speed_fraction=0.05,
        early_return=True,
        forward_cruise=True,
        price_snap=True,
    )
    graph = ZetaGraph(fg, cfg, rows, opts)
    all_routes = _exhaustive_anyangle_columns(fg, cfg, params, rows, opts.connection_radius_m, opts)
    known = graph.seed_columns(params)[0]
    duals = {
        row: 120.0
        for row in known.claims
        if row[0] == "cell" and row[1:3] not in (fg.origin_cell, fg.dest_cell)
    }
    pi_f = params.M - known.delay_s - 20.0
    multi_params = replace(
        params,
        columns_per_flight=3,
        zeta_spatial_overlap_max=0.65,
        zeta_multi_route_expansions=1024,
        zeta_pricing_gain_stop=0.0,
    )
    res = price_zeta(graph, duals, pi_f, multi_params, known_columns=(known,))
    assert res.column is not None
    assert len(res.extra_columns) >= 1
    returned = (res.column, *res.extra_columns)
    assert len(returned) <= 3
    skeys = [route_spatial_key(col) for col in returned]
    assert len(set(skeys)) == len(returned)
    for idx, left in enumerate(returned):
        rc_left = params.M - left.delay_s - math.fsum(duals.get(r, 0.0) for r in left.claims) - pi_f
        assert rc_left > params.epsilon
        ic_left = route_interior_cells(left)
        for right in returned[idx + 1:]:
            ic_right = route_interior_cells(right)
            union = len(ic_left | ic_right)
            assert union > 0 and (len(ic_left & ic_right) / union) <= 0.65 + 1e-9
    optimum_rc = max(
        params.M - c.delay_s - math.fsum(duals.get(r, 0.0) for r in c.claims) - pi_f
        for c in all_routes
    )
    assert res.upper_bound >= optimum_rc - 1e-7

    # early_return=False with max_routes > 1 must complete, match columns_per_flight=1 on
    # complete/reduced_cost/upper_bound across price_snap settings, obey overlap/count caps,
    # and never call accepts().
    for snap_on in (False, True):
        for extra_exp in (0, 64):
            g_single = ZetaGraph(fg, cfg, rows, replace(opts, early_return=False, price_snap=snap_on))
            g_multi = ZetaGraph(fg, cfg, rows, replace(opts, early_return=False, price_snap=snap_on))
            single_res = price_zeta(
                g_single,
                duals,
                pi_f,
                replace(multi_params, columns_per_flight=1),
                known_columns=(known,),
            )
            exact_res = price_zeta(
                g_multi,
                duals,
                pi_f,
                replace(multi_params, zeta_multi_route_expansions=extra_exp),
                known_columns=(known,),
            )
            assert exact_res.complete == single_res.complete and exact_res.complete
            assert exact_res.column is not None
            assert exact_res.reduced_cost == pytest.approx(single_res.reduced_cost, abs=1e-7)
            assert exact_res.upper_bound == pytest.approx(single_res.upper_bound, abs=1e-6)
            exact_returned = (exact_res.column, *exact_res.extra_columns)
            assert len(exact_returned) <= 3
            assert len({route_spatial_key(c) for c in exact_returned}) == len(exact_returned)
            for idx, left in enumerate(exact_returned):
                ic_left = route_interior_cells(left)
                for right in exact_returned[idx + 1:]:
                    ic_right = route_interior_cells(right)
                    union = len(ic_left | ic_right)
                    assert union > 0 and (len(ic_left & ic_right) / union) <= 0.65 + 1e-9

    exact_graph = ZetaGraph(fg, cfg, rows, replace(opts, early_return=False))

    def _forbid_accepts(_phys: float, _dual: float) -> bool:
        raise AssertionError("accepts() must not be called when early_return=False")

    direct_exact = search(
        exact_graph,
        duals,
        SearchSettings(
            model=cost_model(cfg, params),
            epsilon=params.epsilon,
            max_routes=3,
            max_spatial_overlap=0.65,
            extra_route_expansions=32,
            improvement_guard=_forbid_accepts,
        ),
    )
    assert direct_exact.complete and direct_exact.route is not None

    if compiled_loop:
        # Also verify Endpoint DP witness extraction populates spatially distinct extra routes
        # and stops immediately without forcing SuffixTableBound handoff + 256 A* expansions.
        ep_graph, ep_params = _endpoint_dp_corridor_graph(
            dest_q=16, max_ground_delay_s=8.0, overrun_hops=4, endpoint_dp_after=1,
        )
        ep_seed = ep_graph.seed_columns(ep_params)[0]
        ep_duals = {
            row: 120.0
            for row in ep_seed.claims
            if row[0] == "cell" and row[1:3] not in (ep_graph.fg.origin_cell, ep_graph.fg.dest_cell)
        }
        ep_res = price_zeta(
            ep_graph,
            ep_duals,
            ep_params.M - ep_seed.delay_s - 40.0,
            replace(ep_params, columns_per_flight=3, zeta_spatial_overlap_max=0.75, zeta_multi_route_expansions=256),
            known_columns=(ep_seed,),
        )
        assert ep_res.endpoint_dp_checks == 1
        assert ep_res.endpoint_dp_stops == 1
        assert ep_res.endpoint_dp_handoffs == 0
        assert ep_res.column is not None
        assert len(ep_res.extra_columns) >= 1
        ep_returned = (ep_res.column, *ep_res.extra_columns)
        assert len({route_spatial_key(c) for c in ep_returned}) == len(ep_returned)


def test_zeta_multi_level_backend_parity_and_distinct_level_pool() -> None:
    """Multi-level Zeta matches reference/compact/native backends and separates levels in the pool."""
    pytest.importorskip("numba")
    pytest.importorskip("Cython")
    from freespace_sim.planner.zeta.multi_route import route_spatial_key

    cfg = _cfg(
        flight_levels_m=(30.0, 70.0, 110.0),
        airspace_ceiling_m=125.0,
        cost_altitude_change_per_s=0.1,
        max_ground_delay_s=16.0,
    )
    fg, params = _graph(cfg, dest=(3, 0), overrun=1)
    params = replace(params, objective="total_cost")
    rows = network_mod.RowIndex()
    seed_graph = ZetaGraph(fg, cfg, rows, ZetaOptions(connection_mode="hex12", forward_cruise=True))
    seeds = seed_graph.seed_columns(params)
    assert {c.level for c in seeds} == {0, 1, 2}
    lv0_seed = next(c for c in seeds if c.level == 0)
    # Heavily penalize level-0 cruise interior so a higher cruise plane must win.
    duals = {
        row: 80.0
        for row in lv0_seed.claims
        if row.kind == "cell"
        and row.level == 0
        and row.cell_coord not in (fg.origin_cell, fg.dest_cell)
    }
    assert duals
    results = []
    for backend, native in (("reference", False), ("compiled", False), ("compiled", True)):
        opts = ZetaOptions(
            backend=backend,
            compiled_loop=native,
            connection_mode="hex12",
            forward_cruise=True,
            early_return=False,
        )
        res = price_zeta(ZetaGraph(fg, cfg, rows, opts), duals, 0.0, params)
        assert res.complete and res.column is not None
        assert res.column.level > 0
        results.append(res)
    ref = results[0]
    for other in results[1:]:
        assert other.column is not None and other.column.level == ref.column.level
        assert other.reduced_cost == pytest.approx(ref.reduced_cost, abs=1e-7)
        assert other.upper_bound == pytest.approx(ref.upper_bound, abs=1e-6)

    # Multi-route pool keeps the same XY path on distinct cruise levels.
    pool_opts = ZetaOptions(
        backend="compiled",
        compiled_loop=True,
        connection_mode="hex12",
        forward_cruise=True,
        early_return=False,
    )
    pool_res = price_zeta(
        ZetaGraph(fg, cfg, rows, pool_opts),
        {},
        0.0,
        replace(params, columns_per_flight=3, zeta_spatial_overlap_max=0.01, zeta_multi_route_expansions=64),
    )
    assert pool_res.column is not None
    pool_cols = (pool_res.column, *pool_res.extra_columns)
    assert len({route_spatial_key(c) for c in pool_cols}) == len(pool_cols)
    assert len({c.level for c in pool_cols}) >= 2
