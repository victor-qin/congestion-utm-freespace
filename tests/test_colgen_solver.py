"""Contracts for pricing, the restricted master, and the column-generation loop.

The end-to-end fixtures use customer endpoints on exact hex centres.  That removes
lane and snap constants from the arithmetic, so every asserted delay is simply an
integer number of four-second lattice/ground steps.  The continuous ledger remains
the independent referee for selected columns.
"""

from __future__ import annotations

import gc
import math
import time
import weakref
from collections import Counter
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

import freespace_sim.planner.colgen.master as master_module
import freespace_sim.planner.colgen.pricing_pool as pricing_pool_module
import freespace_sim.planner.colgen.solver as solver_module
from freespace_sim.config import SimConfig
from freespace_sim.ledger import ReservationLedger
from freespace_sim.metrics import total_delay_s
from freespace_sim.planner import hexgrid as hg
from freespace_sim.planner.astar import AStarPlanner
from freespace_sim.planner.colgen.master import (
    BackendIpResult,
    HighsBackend,
    RestrictedMaster,
    create_backend,
)
from freespace_sim.planner.colgen.network import RowIndex, RowKey, build_flight_graph, column_claims
from freespace_sim.planner.colgen.params import ColGenParams
from freespace_sim.planner.colgen.pricing import (
    DualView,
    PricingTimeout,
    _visit_claims,
    price_flight,
    seed_column,
)
from freespace_sim.planner.colgen.objective import DELAY_MODEL, cost_model
from freespace_sim.planner.colgen.solver import (
    ColGenSolver,
    _add_departure_ladder,
    _emptiest_airspace_duals,
    _fixed_loads,
    _greedy_feasible_selection,
    _initial_feasible_selection,
    _shift_claims,
    _shift_column,
)
from freespace_sim.planner.colgen.translate import Column, column_to_intent
from freespace_sim.planner.colgen.windows import (
    derive_cell_window,
    endpoint_claim_cells,
    visit_rows,
)
from freespace_sim.planner.turn_rule import path_turns_valid
from freespace_sim.types import FlightRequest, IntentStatus, Terminal, vec
from tests._colgen_support import with_air_hops


def _cfg(**overrides) -> SimConfig:
    values = {
        "planner": "colgen",
        "flight_levels_m": (100.0,),
        "airspace_ceiling_m": 125.0,
        "region_size_m": (20_000.0, 20_000.0),
        "terminal_airspace_always_active": True,
        "max_ground_delay_s": 48.0,
        # Pinned like the other geometry knobs above: the expectations below are hand-derived step
        # counts, and the column window (hover + climb) sets the step grid they were computed on.
        "hover_time_s": 30.0,
        # Pinned, not inherited: these worlds are built from 60 m endpoint discs — the fallback
        # before a delivery pad got its own default (#134). At 10 m the constructed congestion
        # simply is not there, and the hand-derived expectations below stop meaning anything.
        "hover_radius_m": 60.0,
    }
    values.update(overrides)
    return SimConfig(**values)


def _point(cell: tuple[int, int], cfg: SimConfig):
    x, y = hg.hex_center(*cell, hg.circumradius(cfg))
    return vec(x, y, cfg.ground_level_m)


def _request(
    flight_id: int,
    origin: tuple[int, int],
    destination: tuple[int, int],
    cfg: SimConfig,
    *,
    departure: float = 0.0,
) -> FlightRequest:
    return FlightRequest(
        flight_id,
        _point(origin, cfg),
        _point(destination, cfg),
        departure,
        departure,
    )


def _params(**overrides) -> ColGenParams:
    values = {
        "solver": "highs",
        "iteration_ip_time_limit_s": 0.0,
        "lp_gap": 1e-4,
        "max_air_overrun_hops": 0,
        "max_iterations": 30,
        "time_limit_s": 30.0,
        "n_heuristic_tries": 16,
        # SEQUENTIAL, deliberately not the shipped default of 4 -- and this is a
        # correctness pin, not a speed one.  Most tests in this file stub a pricing seam
        # with `monkeypatch.setattr(pricing_pool, "price_flight", ...)`, and the pool uses
        # the `spawn` context: a worker re-imports the module and gets the REAL function,
        # so the stub reaches only the parent, which prices nothing.  Two tests caught this
        # by failing outright when the default moved; the rest would have gone on passing
        # against unstubbed pricing, which is worse.  The same spawn-boundary rule is why
        # `prof_colgen_stages` refuses `--max-label-log2` under `--workers`.
        #
        # The SHIPPED default is pinned in `test_experiment_run.py`, and the pool's own
        # behaviour in `test_colgen_pricing_pool.py`, which asks for workers by name.
        "n_pricing_workers": 0,
    }
    values.update(overrides)
    return ColGenParams(**values)


def _synthetic_column(
    flight_id: int,
    delay_s: float,
    claims: frozenset[RowKey],
    *,
    departure_step: int = 0,
) -> Column:
    return Column(
        flight_id,
        departure_step,
        0,
        None,
        None,
        ((0, 0), (1, 0)),
        delay_s,
        claims,
    )


def _assert_claim_feasible(columns: dict[int, Column], rows: RowIndex | None = None) -> None:
    rows = RowIndex() if rows is None else rows
    loads = Counter(row for column in columns.values() for row in column.claims)
    assert all(load <= rows.cap(row) for row, load in loads.items())


# The SHIPPED default, spelled out.  `cost_model(cfg, None)` returns `DELAY_MODEL` -- a
# caller with no params object has no config opinion to read -- so `None` is the wrong
# default for a helper whose callers DID solve with real params.
_SHIPPED_PARAMS = ColGenParams()


def _assert_files_cleanly(
    requests: list[FlightRequest],
    columns: dict[int, Column],
    cfg: SimConfig,
    params: Any = _SHIPPED_PARAMS,
) -> None:
    """Every column files as an accepted, conflict-free intent priced in the right currency.

    ``params`` selects the currency and defaults to the shipped one.  It has to be a
    parameter at all because ``Column.delay_s`` is the OBJECTIVE's verdict, not a duration:
    under the config's 1:3 weighting it is `w_ground*ground + w_air*air`, which equals
    ``total_delay_s`` only when the two weights are 1 -- or when the column happens to fly
    the geodesic, so the air term is zero.  Asserting the unweighted metric here used to
    hold by accident and would now silently pass for every ground-only column while failing
    on exactly the detour columns these tests exist to construct.
    """

    model = cost_model(cfg, params)
    by_id = {request.flight_id: request for request in requests}
    ledger = ReservationLedger(cfg)
    for flight_id, column in sorted(columns.items()):
        intent = column_to_intent(column, by_id[flight_id], cfg)
        assert intent.status is IntentStatus.ACCEPTED
        ground_s = intent.ground_delay_s
        expected_cost = model.evaluate(
            ground_s=ground_s, air_detour_s=total_delay_s(intent, cfg) - ground_s
        )
        assert column.delay_s == pytest.approx(expected_cost, abs=1e-9)
        assert not ledger.any_conflict(intent.volumes)
        ledger.commit(flight_id, intent.volumes)


def _assert_endpoint_cells_pairwise_disjoint(requests: list[FlightRequest], cfg: SimConfig) -> None:
    endpoint_sets = [
        set(endpoint_claim_cells(point, cfg.effective_hover_radius_m, cfg))
        for request in requests
        for point in (request.origin, request.dest)
    ]
    assert all(
        first.isdisjoint(second)
        for index, first in enumerate(endpoint_sets)
        for second in endpoint_sets[index + 1 :]
    )


def _geodesics(
    start: tuple[int, int], destination: tuple[int, int]
) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Enumerate shortest paths for the tiny hand-checked fixtures."""

    if start == destination:
        return ((start,),)
    remaining = hg.hex_distance(start, destination)
    paths = []
    for dq, dr in hg.AXIAL_NEIGHBORS:
        neighbour = start[0] + dq, start[1] + dr
        if hg.hex_distance(neighbour, destination) != remaining - 1:
            continue
        paths.extend((start, *tail) for tail in _geodesics(neighbour, destination))
    return tuple(paths)


def test_solver_params_validate_phase2_controls():
    params = ColGenParams(solver="HiGhS", max_iterations=np.int64(4))
    assert params.solver == "highs"
    assert params.max_iterations == 4

    with pytest.raises(ValueError, match="solver"):
        ColGenParams(solver="cbc")
    with pytest.raises(ValueError, match="max_iterations"):
        ColGenParams(max_iterations=0)
    with pytest.raises(TypeError, match="max_iterations"):
        ColGenParams(max_iterations=True)
    with pytest.raises(ValueError, match="lp_gap"):
        ColGenParams(lp_gap=1.0)
    with pytest.raises(ValueError, match="epsilon"):
        ColGenParams(epsilon=0.5)
    for invalid_stop in (-1e-3, math.nan, math.inf):
        with pytest.raises(ValueError, match="zeta_pricing_gain_stop"):
            ColGenParams(zeta_pricing_gain_stop=invalid_stop)


def test_seed_and_zero_dual_pricing_match_exact_delay_contract():
    cfg = _cfg()
    request = _request(1, (-4, 0), (4, 0), cfg, departure=101.3)
    graph = build_flight_graph(request, cfg, (), _params())

    seed = seed_column(graph, cfg)
    reduced_cost, priced = price_flight(graph, {}, 0.0, cfg, _params())

    assert priced is not None
    assert seed.departure_step == graph.base_step
    assert len(seed.cell_path) == graph.shortest_hops + 1
    assert seed.delay_s == pytest.approx(0.0, abs=1e-9)
    assert priced.delay_s == pytest.approx(seed.delay_s, abs=1e-9)
    assert reduced_cost == pytest.approx(_params().M - priced.delay_s, abs=1e-7)
    assert priced.claims


def test_hub_fold_legs_and_terminal_rows_are_priced_exactly():
    cfg = _cfg(max_ground_delay_s=16.0)
    origin = _point((-8, 0), cfg)
    destination = _point((8, 0), cfg)
    origin_terminal = Terminal("A", 2, radius=90.0)
    destination_terminal = Terminal("B", 2, radius=90.0)
    request = FlightRequest(
        30,
        origin,
        destination,
        0.0,
        0.0,
        origin_terminal=origin_terminal,
        dest_terminal=destination_terminal,
    )
    params = _params(max_air_overrun_hops=4)
    graph = build_flight_graph(
        request,
        cfg,
        ((origin, origin_terminal), (destination, destination_terminal)),
        params,
    )

    reduced_cost, column = price_flight(graph, {}, 0.0, cfg, params)

    assert column is not None
    assert column.origin_lane_idx is not None and column.dest_lane_idx is not None
    assert {row.terminal_id for row in column.claims if row.kind == "term"} == {"A", "B"}
    intent = column_to_intent(column, request, cfg)
    assert column.delay_s == pytest.approx(total_delay_s(intent, cfg), abs=1e-9)
    assert reduced_cost == pytest.approx(params.M - column.delay_s, abs=1e-7)


def test_hub_pruning_does_not_treat_fold_replacement_as_unavoidable_delay():
    """An extra hop may replace terminal folding distance without adding delay."""

    cfg = _cfg(max_ground_delay_s=0.0, max_detour_factor=10.0)
    origin = _point((1, 39), cfg)
    destination = _point((-2, 42), cfg)
    origin_terminal = Terminal("A", 1, radius=90.0)
    destination_terminal = Terminal("B", 1, radius=90.0)
    request = FlightRequest(
        31,
        origin,
        destination,
        0.0,
        0.0,
        origin_terminal=origin_terminal,
        dest_terminal=destination_terminal,
    )
    # Lift the ceiling enough to exercise fold replacement on this three-hop flight.
    # A six-hop allowance contains the five-hop regression route without enumerating
    # arbitrary long loops, which are unrelated to its delay-accounting assertion.
    # Replacing terminal fold distance with an extra hop is
    # itself an air-time overrun, and this test is about the delay accounting rather than
    # the ceiling -- otherwise the ceiling would pick the lane, not the arithmetic. Lifted at
    # the graph so the corridor stays where the fixture put it (one knob sizes both).
    #
    # `objective` is pinned to `total_delay` rather than left at the shipped `total_cost`,
    # and this is the one test in the file where that is the right call rather than a dodge.
    # The property under test is in the name: fold replacement is not "unavoidable delay".
    # It is a claim about the DELAY ACCOUNTING -- that an extra hop which buys back terminal
    # folding distance is correctly credited -- and the fixture is hand-built so the two
    # exactly cancel, which is a statement in unit seconds. Under 1:3 the hop is repriced at
    # 3x while the fold it replaces is a continuous distance, so they no longer cancel and
    # the optimum moves to a shorter path on a different lane (observed: lane 4, one hop).
    # That is the objective working correctly; it is simply no longer this test's question.
    params = _params(max_air_overrun_hops=2, objective="total_delay")
    graph = build_flight_graph(
        request,
        cfg,
        ((origin, origin_terminal), (destination, destination_terminal)),
        params,
    )
    graph = with_air_hops(graph, graph.shortest_hops + 6)
    duals = {
        RowKey.cell((1, 38), 0, 9): 1.0,
        RowKey.cell((1, 40), 0, 10): 1.0,
        RowKey.term("B", 10): 10.0,
        RowKey.cell((-1, 41), 0, 9): 30.0,
    }

    reduced_cost, column = price_flight(graph, duals, 0.0, cfg, params)

    assert column is not None
    assert column.origin_lane_idx == 2
    assert column.dest_lane_idx == 4
    assert column.cell_path == (
        (2, 39),
        (1, 40),
        (0, 41),
        (-1, 42),
        (-2, 43),
        (-3, 43),
    )
    assert column.delay_s == pytest.approx(8.0)
    assert column.claims.isdisjoint(duals)
    assert reduced_cost == pytest.approx(params.M - 8.0)


def test_pricing_recomputes_reduced_cost_from_deduplicated_claims():
    cfg = _cfg()
    request = _request(2, (-3, 0), (3, 0), cfg)
    graph = build_flight_graph(request, cfg, (), _params())
    seed = seed_column(graph, cfg)
    # Penalise all rows equally.  Endpoint and visit construction overlap on
    # several keys, so summing arc-local lists instead of the canonical set
    # would make this equality fail.
    duals = {row: 0.25 for row in seed.claims}
    reduced_cost, priced = price_flight(graph, duals, 7.0, cfg, _params())

    assert priced is not None
    expected = (
        _params().M - priced.delay_s - 7.0 - sum(duals.get(row, 0.0) for row in priced.claims)
    )
    assert reduced_cost == pytest.approx(expected, abs=1e-7)
    assert len(priced.claims) == len(set(priced.claims))


@pytest.mark.parametrize("time_buffer_s", [4.0, 0.0])
def test_visit_cost_prefix_sums_equal_the_explicit_claim_sum(time_buffer_s):
    """``DualView`` exposes two ways to price one cell visit; pin them together.

    ``visit_cost`` answers from per-resource prefix sums in O(1); ``claim_cost``
    builds the explicit ``RowKey`` window and sums it.  Pricing has only ever used
    the second, so the first had no caller and no coverage — yet it is the cheap
    form any bulk pricing path wants.  Both offset regimes are exercised because
    ``derive_cell_window`` is asymmetric: ``(-2, 1)`` by default, ``(-1, 0)`` at
    ``time_buffer_s=0``.
    """

    cfg = _cfg(time_buffer_s=time_buffer_s)
    offsets = derive_cell_window(cfg)
    assert offsets == ((-2, 1) if time_buffer_s else (-1, 0))
    rng = np.random.default_rng(20260803)

    for _trial in range(60):
        # A sparse, duplicated, mixed-sign dual map: duplicates exercise the
        # normalizing accumulation, negatives the signed prefix arithmetic.
        duals: dict[RowKey, float] = {}
        for _entry in range(int(rng.integers(1, 14))):
            cell = (int(rng.integers(-3, 4)), int(rng.integers(-3, 4)))
            step = int(rng.integers(-4, 12))
            key = RowKey.cell(cell, 0, step)
            duals[key] = duals.get(key, 0.0) + float(rng.normal(0.0, 5.0))
        view = DualView(duals, cfg)

        for _probe in range(12):
            cell = (int(rng.integers(-4, 5)), int(rng.integers(-4, 5)))
            visit_step = int(rng.integers(-6, 14))
            claims = _visit_claims(cell, 0, visit_step, offsets)
            assert len(claims) == offsets[1] - offsets[0] + 1

            assert view.visit_cost(cell, 0, visit_step) == pytest.approx(
                view.claim_cost(claims), abs=1e-12
            )

            # The DP charges a visit net of rows an endpoint already paid, so the
            # prefix form must also support subtracting an arbitrary paid subset.
            paid = frozenset(
                row for row in claims if rng.random() < 0.5
            ) | _visit_claims((9, 9), 0, visit_step, offsets)
            expected = view.claim_cost(claims - paid)
            corrected = view.visit_cost(cell, 0, visit_step) - math.fsum(
                view.row_cost(row) for row in claims & paid
            )
            assert corrected == pytest.approx(expected, abs=1e-12)


def test_zero_buffer_pricing_keeps_predecessor_dependent_endpoint_duals():
    """W=2 labels at one cell cannot merge after paying different endpoint rows."""

    cfg = _cfg(time_buffer_s=0.0, max_ground_delay_s=0.0)
    params = _params()
    request = _request(6, (0, 0), (2, 1), cfg)
    graph = build_flight_graph(request, cfg, (), params)
    duals = {
        RowKey.cell((2, 0), 0, 7): 10.0,
        RowKey.cell((1, 1), 0, 6): 5.0,
    }

    reduced_cost, column = price_flight(graph, duals, 0.0, cfg, params)

    assert column is not None
    assert column.cell_path == ((0, 0), (1, 0), (2, 0), (2, 1))
    assert sum(duals.get(row, 0.0) for row in column.claims) == pytest.approx(10.0)
    assert reduced_cost == pytest.approx(params.M - column.delay_s - 10.0)


def test_pricing_allows_wide_loops_but_no_tight_revisits():
    """The corridor bounds WHERE a route goes, not how long it takes; a loop may revisit at W.

    That contract is about the ELLIPSE and the revisit window, so the air-time ceiling is
    lifted out of the way with `with_air_hops`: the loop below is 6 hops for a 2-hop flight,
    so a small hop budget -- not the geometry under test -- would decide the answer. One knob
    sizes both, so lifting the ceiling through `ColGenParams` would widen the corridor with it
    and change the instance; the graph-level override holds the corridor at 2 and moves only
    the budget.
    `test_the_air_time_ceiling_forbids_the_loop_the_ellipse_allows` pins that side.
    """

    corridor = 2
    cfg = _cfg(max_ground_delay_s=16.0)
    params = _params(max_air_overrun_hops=corridor)
    request = _request(3, (0, 0), (2, 0), cfg)
    corridor_graph = build_flight_graph(request, cfg, (), params)
    assert corridor_graph.shortest_hops == 2
    graph = with_air_hops(corridor_graph, corridor_graph.shortest_hops + 64)
    duals = {
        RowKey.cell((3, 0), 0, 9): 100.0,
        RowKey.cell((-1, 0), 0, 12): 100.0,
    }

    reduced_cost, column = price_flight(graph, duals, 0.0, cfg, params)

    assert column is not None
    assert column.cell_path == (
        (0, 0),
        (-1, 0),
        (-1, 1),
        (0, 1),
        (0, 0),
        (1, 0),
        (2, 0),
    )
    assert len(column.cell_path) - 1 > graph.shortest_hops + corridor
    # 4 excess hops x dt_s x cost_air_lateral_per_s.
    expected_delay = 4 * cfg.dt_s * cfg.cost_air_lateral_per_s
    assert column.delay_s == pytest.approx(expected_delay)
    assert reduced_cost == pytest.approx(params.M - expected_delay)
    assert column.claims.isdisjoint(duals)

    _lo, hi = derive_cell_window(cfg)
    min_repeat = hi - _lo + 1
    positions: dict[tuple[int, int], int] = {}
    for index, cell in enumerate(column.cell_path):
        if cell in positions:
            assert index - positions[cell] >= min_repeat
        positions[cell] = index


def test_turn_rule_replaces_the_sharp_loop_and_rejects_it_everywhere():
    """The same instance under the opt-in strict-turn domain: no turn of 90 degrees or more.

    The free optimum above makes 120-degree turns. With the rule, pricing, seeding and the
    canonical claim gate share one domain: the loop is rejected on import, the priced and
    seed columns have only straight or 60-degree interior turns, and the restricted optimum
    cannot beat the free one.
    """

    corridor = 2
    cfg = _cfg(max_ground_delay_s=16.0)
    params = _params(max_air_overrun_hops=corridor)
    request = _request(3, (0, 0), (2, 0), cfg)
    free_graph = with_air_hops(build_flight_graph(request, cfg, (), params), 2 + 64)
    graph = replace(free_graph, turn_below_90=True)
    duals = {
        RowKey.cell((3, 0), 0, 9): 100.0,
        RowKey.cell((-1, 0), 0, 12): 100.0,
    }
    free_rc, free_column = price_flight(free_graph, duals, 0.0, cfg, params)
    reduced_cost, column = price_flight(graph, duals, 0.0, cfg, params)

    assert not path_turns_valid(free_column.cell_path)
    assert column is not None and path_turns_valid(column.cell_path)
    assert column.cell_path[0] == (0, 0) and column.cell_path[-1] == (2, 0)
    assert reduced_cost <= free_rc + 1e-9
    assert path_turns_valid(seed_column(graph, cfg).cell_path)
    with pytest.raises(ValueError, match="90 degrees"):
        column_claims(free_column, graph, cfg)
    assert column_claims(free_column, free_graph, cfg) == free_column.claims
    # An exactly reversed hop is a 180-degree turn even where the revisit window would
    # otherwise be narrower; a straight continuation and a 60-degree turn stay legal.
    assert not path_turns_valid(((0, 0), (1, 0), (0, 0)))
    assert path_turns_valid(((0, 0), (1, 0), (2, 0), (2, 1)))
    assert not path_turns_valid(((0, 0), (1, 0), (1, 1), (0, 1)))


def test_master_lazy_lp_and_ip_rows_are_claim_feasible():
    params = _params(M=1000.0)
    row = RowKey.cell((4, -2), 0, 9)
    rows = RowIndex()
    master = RestrictedMaster((1, 2), rows, params, seed=3)
    shared_one = _synthetic_column(1, 0.0, frozenset({row}))
    private_one = _synthetic_column(
        1, 4.0, frozenset({RowKey.cell((10, 0), 0, 9)}), departure_step=1
    )
    shared_two = _synthetic_column(2, 0.0, frozenset({row}))
    private_two = _synthetic_column(
        2, 4.0, frozenset({RowKey.cell((-10, 0), 0, 9)}), departure_step=1
    )
    for column in (shared_one, private_one, shared_two, private_two):
        master.add_column(column)

    objective, _duals, x = master.solve_lp()
    assert objective == pytest.approx(2 * params.M)
    assert master.add_violated_rows(x, 1e-8) == 1

    objective, duals, x = master.solve_lp()
    assert master.add_violated_rows(x, 1e-8) == 0
    assert objective == pytest.approx(2 * params.M - 4.0)
    assert duals[row] >= -1e-9
    assert all(value >= -1e-9 for value in master.flight_duals.values())

    rounded = master.round_heuristic(x, np.random.default_rng(3), 12)
    _assert_claim_feasible(rounded, rows)
    selected = master.solve_ip()
    _assert_claim_feasible(selected, rows)
    assert sum(column.delay_s for column in selected.values()) == pytest.approx(4.0)
    assert master.last_ip_objective == pytest.approx(2 * params.M - 4.0)
    assert master.last_ip_bound == pytest.approx(master.last_ip_objective)
    assert master.last_ip_status == "optimal"
    assert master.last_ip_optimal is True


def test_columns_by_row_is_the_enumerate_scan_it_replaced():
    """The transpose `materialize_rows` reads must equal the pool scan it replaced.

    Nothing else pins this list.  `materialize_rows` hands it straight to the backend as a
    constraint's column membership, so a wrong entry is a wrong LP rather than a crash, and
    the end-to-end parity run is the only other thing that would notice.
    """

    params = _params(M=1000.0)
    shared = RowKey.cell((4, -2), 0, 9)
    master = RestrictedMaster((1, 2), RowIndex(), params, seed=3)
    columns = [
        _synthetic_column(1, 0.0, frozenset({shared})),
        _synthetic_column(
            1, 4.0, frozenset({shared, RowKey.cell((10, 0), 0, 9)}), departure_step=1
        ),
        _synthetic_column(2, 0.0, frozenset({shared})),
        _synthetic_column(2, 4.0, frozenset({RowKey.cell((-10, 0), 0, 9)}), departure_step=1),
    ]
    for column in columns:
        master.add_column(column)
    # Re-adding is idempotent and must NOT append a second index.  This is the case that
    # maintaining the map in the pre-dedupe claim loop would have silently corrupted, into
    # the coefficient two `add_column`'s own assertion exists to prevent.
    for column in columns:
        master.add_column(column)

    assert len(master.columns) == len(columns)
    for row in {claim for column in master.columns for claim in column.claims}:
        expected = [index for index, c in enumerate(master.columns) if row in c.claims]
        assert master._columns_by_row[row] == expected  # contents AND ascending order
    assert master._columns_by_row[shared] == [0, 1, 2]

    # The map is a property of the POOL, not of materialization state, so materializing a
    # row must not disturb it -- that independence is what lets it answer without a
    # back-fill at the moment a row first becomes explicit.
    before = {row: list(indices) for row, indices in master._columns_by_row.items()}
    assert master.materialize_rows([shared]) == 1
    assert master._columns_by_row == before

    # A column added AFTER a row is materialized still lands in the map.
    late = _synthetic_column(1, 8.0, frozenset({shared}), departure_step=2)
    assert master.add_column(late) == len(columns)
    assert master._columns_by_row[shared] == [0, 1, 2, len(columns)]


class _RetainingBackend:
    """Minimal `LpBackend` that KEEPS the sequence it is handed, to catch aliasing.

    Both shipped backends copy `column_indices` immediately, so neither would notice the
    master handing out a live list. `LpBackend` is exported and `RestrictedMaster` accepts an
    injected backend, so "copies immediately" is a coincidence of the two in-tree
    implementations rather than something the seam promises.
    """

    name = "retaining"

    def __init__(self, flight_ids):
        self.flight_ids = tuple(flight_ids)
        self.time_limit_s = 1.0
        self.rows: dict[RowKey, object] = {}

    def add_column(self, objective, flight_id, column_rows):
        return None

    def add_row(self, row, rhs, column_indices):
        self.rows[row] = column_indices  # deliberately NOT copied

    def solve_lp(self):  # pragma: no cover - not exercised by this test
        raise NotImplementedError

    def solve_ip(self, warm_start=None):  # pragma: no cover - not exercised by this test
        raise NotImplementedError


@pytest.mark.parametrize("tol", [0.0, 1e-15, 1e-7])
@pytest.mark.parametrize("mode", ["feasible", "arbitrary", "overflow"])
def test_capacity_separation_matches_full_loads_after_pool_growth(tol, mode):
    """Skipping implied rows must preserve separation for every public input vector."""

    rng = np.random.default_rng(47)
    rows = RowIndex({"hub": 3})
    resources = [RowKey.cell((i, 0), 0, 0) for i in range(8)]
    resources.append(RowKey.term("hub", 0))
    fixed_only = RowKey.term("hub", 1)
    master = RestrictedMaster(
        range(4), rows, _params(), backend=_RetainingBackend(range(4)),
        fixed_loads={resources[0]: 1, resources[-1]: 1, fixed_only: 2},
    )
    for batch in range(3):
        for fid in range(4):
            for step in range(batch * 8, (batch + 1) * 8):
                claims = {row for row in resources if rng.random() < 0.35}
                master.add_column(_synthetic_column(fid, float(step), frozenset(claims),
                                                    departure_step=step))
        values = rng.random(len(master.columns))
        if mode == "feasible":
            for fid in range(4):
                indices = [i for i, c in enumerate(master.columns) if c.flight_id == fid]
                values[indices] /= sum(values[indices])
        elif mode == "arbitrary":
            values -= 0.3
        else:
            values[:] = 1e308
        expected = {
            row for row, load in master.fractional_loads(values).items()
            if load > rows.cap(row) + tol and row not in master.materialized_rows
        }
        before = master.materialized_rows
        assert master.add_violated_rows(values, tol) == len(expected)
        assert master.materialized_rows - before == expected
        # Eager IP materialization followed by another LP must not add rows again.
        master.materialize_bindable_rows()
        assert master.add_violated_rows(values, tol) == 0


@pytest.mark.parametrize("tol", [0.0, 1e-15, 1e-7])
def test_capacity_separation_retains_small_flight_mass_violations(tol):
    """A tolerance shortcut must not hide either rounding or positive-only overloads."""

    shared = RowKey.cell((0, 0), 0, 0)
    master = RestrictedMaster((1,), RowIndex(), _params(), backend=_RetainingBackend((1,)))
    for step in range(50):
        master.add_column(_synthetic_column(1, float(step), frozenset({shared}),
                                            departure_step=step))
    for values in (np.full(50, 0.02), np.full(50, 0.02 + 1e-9),
                   np.array([1.0, 0.5, -0.5] + [0.0] * 47)):
        load = master.fractional_loads(values)[shared]
        expected = int(load > 1 + tol and shared not in master.materialized_rows)
        assert master.add_violated_rows(values, tol) == expected


def test_capacity_separation_handles_fixed_load_changes_during_pool_growth():
    """A changed fixed-load dictionary must invalidate the original implication proof."""

    row = RowKey.term("hub", 0)
    fixed_only = RowKey.term("hub", 1)
    rows = RowIndex({"hub": 3})
    master = RestrictedMaster((1, 2), rows, _params(), fixed_loads={row: 2},
                              backend=_RetainingBackend((1, 2)))
    master.fixed_loads.clear()
    for fid in (1, 2):
        master.add_column(_synthetic_column(fid, 0.0, frozenset({row})))
    master.fixed_loads[row] = 2
    assert master.add_violated_rows([1.0, 1.0]) == 1
    master.fixed_loads[fixed_only] = 4
    with pytest.raises(ValueError, match="fixed load exceeds capacity"):
        master.add_violated_rows([0.0, 0.0])


@pytest.mark.parametrize("capacity", [3, 2**53 + 1])
def test_capacity_separation_respects_accumulated_tolerance_and_large_capacities(capacity):
    """Small flight residuals may accumulate past tolerance on a multi-capacity row."""

    row = RowKey.term("hub", 0)
    rows = RowIndex({"hub": capacity})
    master = RestrictedMaster((1, 2, 3), rows, _params(),
                              fixed_loads={row: capacity - 3},
                              backend=_RetainingBackend((1, 2, 3)))
    for fid in (1, 2, 3):
        master.add_column(_synthetic_column(fid, 0.0, frozenset({row})))
    values = [1.0 + 4e-8] * 3
    expected = int(master.fractional_loads(values)[row] > rows.cap(row) + 1e-7)
    assert master.add_violated_rows(values) == expected


def test_materialize_rows_hands_the_backend_an_isolated_sequence():
    """Columns added later must not mutate a row the backend already received.

    `materialize_rows` reads its indices out of the master's live `_columns_by_row` bucket,
    which `add_column` keeps appending to. Handing that bucket over directly would let a
    retaining backend see the row silently gain coefficients -- duplicating any column it also
    processed through its own `add_column`. The scan this replaced built a fresh list per call,
    so isolation is a property callers already had.
    """

    shared = RowKey.cell((4, -2), 0, 9)
    backend = _RetainingBackend((1, 2))
    master = RestrictedMaster((1, 2), RowIndex(), _params(M=1000.0), backend=backend)
    master.add_column(_synthetic_column(1, 0.0, frozenset({shared})))

    assert master.materialize_rows([shared]) == 1
    retained = backend.rows[shared]
    assert list(retained) == [0]

    master.add_column(_synthetic_column(2, 0.0, frozenset({shared})))
    assert master._columns_by_row[shared] == [0, 1]  # the master's own bucket does grow
    assert list(retained) == [0]  # what the backend holds must not


def test_highs_flight_row_owns_its_maximize_dual():
    """A redundant variable upper bound must not absorb the pricing dual pi_f."""

    params = _params(M=123.0)
    master = RestrictedMaster((9,), RowIndex(), params)
    master.add_column(_synthetic_column(9, 0.0, frozenset()))

    objective, row_duals, x = master.solve_lp()

    assert objective == pytest.approx(123.0)
    assert x == pytest.approx([1.0])
    assert row_duals == {}
    assert master.flight_duals[9] == pytest.approx(123.0)


@pytest.mark.parametrize("rule", ["min_price", "min_norm"])
def test_selected_duals_are_optimal_and_price_rows_by_their_rule(rule, monkeypatch):
    """The selected duals are optimal, dual-feasible, and price rows as their rule prefers.

    Row ``s`` is claimed only by flight 1's column, so its flight row and ``s`` bind together
    and any split of the column's value between ``pi_1`` and ``mu_s`` is optimal; both rules
    move it onto ``pi_1``. Flight 2's direct column claims rows ``a`` and ``b``; flights 3
    and 4 claim one each, and detouring costs 10 s, 10 s and 4 s. Flight 2 detours, so every
    optimal dual has ``mu_a + mu_b >= 10`` with ``mu_a <= 10``, ``mu_b <= 4``: min-price takes
    any split summing to 10, min-norm the one closest to even, ``(6, 4)``. Presolve is off so
    the master's barrier returns the centre of that set, as it does at scale, not a vertex.
    """

    pytest.importorskip("gurobipy")
    M = 1000.0
    s, a, b = (RowKey.cell((q, 0), 0, 1) for q in (5, 0, 2))
    master = RestrictedMaster((1, 2, 3, 4), RowIndex(), _params(solver="gurobi", M=M))
    columns = [_synthetic_column(1, 0.0, frozenset({s}))]
    for flight_id, claims, detour_s in ((2, {a, b}, 10.0), (3, {a}, 10.0), (4, {b}, 4.0)):
        columns.append(_synthetic_column(flight_id, 0.0, frozenset(claims)))
        columns.append(_synthetic_column(flight_id, detour_s, frozenset(), departure_step=1))
    for column in columns:
        master.add_column(column)
    master.materialize_rows([s, a, b])
    master.backend._model.Params.Presolve = 0
    z, lp_rows, _ = master.solve_lp()
    lp_flights = master.flight_duals
    assert z == pytest.approx(4 * M - 10.0)
    # The master really did split the free price and over-price the contested pair.
    assert lp_rows[s] > 1.0 and lp_rows[a] + lp_rows[b] > 10.0 + 1e-3

    selection = master.select_duals(rule)

    assert selection.status == "OPTIMAL"
    pi, mu = selection.flight_duals, selection.row_duals
    assert (master.flight_duals, master.last_row_duals) == (pi, mu)
    for column in columns:
        claimed = sum(mu.get(row, 0.0) for row in column.claims)
        assert pi[column.flight_id] + claimed >= M - column.delay_s - 1e-6
    assert selection.dual_objective == pytest.approx(
        sum(pi.values()) + sum(mu.values()), abs=1e-9
    )
    # Both rules stay within their optimality allowance (min-norm's is the wider, 1e-6).
    assert z - 1e-6 <= selection.dual_objective <= z + 1e-6 * max(1.0, abs(z)) + 1e-6
    assert mu[s] == pytest.approx(0.0, abs=1e-6)
    assert pi[1] == pytest.approx(lp_flights[1] + lp_rows[s], abs=1e-4) == pytest.approx(M)
    assert mu[a] + mu[b] == pytest.approx(10.0, abs=1e-4)
    if rule == "min_norm":
        assert (mu[a], mu[b]) == pytest.approx((6.0, 4.0), abs=1e-3)
    # The selection never touches the master's model, so the next LP returns its own duals.
    assert master.solve_lp()[1] == pytest.approx(lp_rows)

    # A Gurobi error while selecting (e.g. out of memory) keeps the LP's duals, as a
    # non-optimal status does, instead of ending the solve.
    gp = master.backend._gp

    def out_of_memory(*_args, **_kwargs):
        raise gp.GurobiError(10001, "Out of memory")

    monkeypatch.setattr(gp, "Model", out_of_memory)
    failed = master.select_duals(rule)
    assert failed.row_duals is None and "10001" in failed.status
    assert master.last_row_duals == pytest.approx(lp_rows)


def test_emptiest_airspace_duals_nudge_loaded_rows_and_keep_the_bound():
    """Pricing's prices gain ``delta * load / capacity`` on every row the LP loads.

    Row ``a`` carries 0.5 + 0.25 of two columns and ``b`` 0.5 on top of a real price of 3;
    ``c`` is claimed only by a column at zero, so it stays unpriced; ``d`` holds a fixed load
    and no column. ``b^T y`` grows by each nudge times the row's right-hand side
    ``capacity - fixed load``, which is 0 for ``d``, so the Lagrangian bound stays valid.
    """

    a, b, c, d = (RowKey.cell((q, 0), 0, 1) for q in (0, 1, 2, 3))
    master = RestrictedMaster((1, 2, 3), RowIndex(), _params(), fixed_loads={d: 1})
    for flight_id, claims in ((1, {a, b}), (2, {a}), (3, {c})):
        master.add_column(_synthetic_column(flight_id, 0.0, frozenset(claims)))

    nudged, increase, rows = _emptiest_airspace_duals({b: 3.0}, master, [0.5, 0.25, 0.0], 0.1)

    assert nudged == pytest.approx({a: 0.075, b: 3.05, d: 0.1})
    assert increase == pytest.approx(0.075 + 0.05)
    assert rows == 3


def test_backend_native_mip_gap_is_scaled_out_of_big_m_revenue():
    params = _params(M=1000.0, ip_gap=0.1)
    backend = create_backend((1, 2), params)

    assert isinstance(backend, HighsBackend)
    assert backend.ip_gap == pytest.approx(params.ip_gap / (2 * params.M))


def test_ip_materializes_a_row_never_added_by_the_caller():
    """An integer winner is rechecked against all claims, not only LP rows."""

    params = _params(M=1000.0)
    shared = RowKey.cell((0, 0), 0, 5)
    rows = RowIndex()
    master = RestrictedMaster((1, 2), rows, params, seed=0)
    for flight_id in (1, 2):
        master.add_column(_synthetic_column(flight_id, 0.0, frozenset({shared})))
        master.add_column(
            _synthetic_column(
                flight_id,
                8.0,
                frozenset({RowKey.cell((flight_id, 9), 0, 5)}),
                departure_step=2,
            )
        )

    assert not master.materialized_rows
    selected = master.solve_ip()
    assert shared in master.materialized_rows
    _assert_claim_feasible(selected, rows)
    assert sum(column.delay_s for column in selected.values()) == pytest.approx(8.0)


def test_head_on_path_rows_require_an_eight_step_hold():
    """Path-row arithmetic for five opposing visits gives min |D|=8 (32 s).

    The production customer-cylinder fixture cannot isolate these rows: on a
    collinear overlap each flight necessarily traverses the other's inner
    destination, whose dwell remains active much longer than W.  This master
    fixture pins the paper/path calculation without deleting canonical endpoint
    claims from full solver tests.
    """

    params = _params(M=1000.0)
    offsets = (-2, 1)
    cells = tuple((index, 0) for index in range(5))

    def path_rows(reverse: bool, shift: int) -> frozenset[RowKey]:
        ordered = tuple(reversed(cells)) if reverse else cells
        return frozenset(
            RowKey.cell(cell, 0, row_step)
            for visit_step, cell in enumerate(ordered, start=shift)
            for row_step in visit_rows(visit_step, offsets)
        )

    rows = RowIndex()
    master = RestrictedMaster((1, 2), rows, params, seed=0)
    for shift in range(9):
        master.add_column(
            _synthetic_column(1, shift * 4.0, path_rows(False, shift), departure_step=shift)
        )
        master.add_column(
            _synthetic_column(2, shift * 4.0, path_rows(True, shift), departure_step=shift)
        )
    selected = master.solve_ip()

    _assert_claim_feasible(selected, rows)
    assert sorted(column.delay_s for column in selected.values()) == [0.0, 32.0]


def test_rounding_honours_fixed_and_unmaterialized_claims():
    params = _params(M=1000.0)
    saturated = RowKey.cell((0, 0), 0, 0)
    rows = RowIndex()
    master = RestrictedMaster(
        (1, 2),
        rows,
        params,
        seed=11,
        fixed_loads={saturated: 1},
    )
    for flight_id in (1, 2):
        master.add_column(_synthetic_column(flight_id, 0.0, frozenset({saturated})))
        master.add_column(
            _synthetic_column(
                flight_id,
                4.0,
                frozenset({RowKey.cell((flight_id, 3), 0, 0)}),
                departure_step=1,
            )
        )
    rounded = master.round_heuristic(np.full(4, 0.5), np.random.default_rng(11), 32)

    assert rounded
    assert all(saturated not in column.claims for column in rounded.values())
    _assert_claim_feasible(rounded, rows)


def test_csr_round_heuristic_and_complete_selection_bit_exact_with_rng_state():
    """Verify CSR-compiled round_heuristic and complete_selection match exact Python RNG/tie-breaks."""
    from collections import Counter
    from freespace_sim.planner.colgen.master import _column_sort_key

    params = _params(M=500.0)
    term_row = RowKey.term("T1", 0)
    rows = RowIndex(terminal_capacities={"T1": 2})
    fixed = {term_row: 1, RowKey.cell((9, 9), 0, 0): 1}
    master = RestrictedMaster((10, 20, 30, 40), rows, params, seed=7, fixed_loads=fixed)
    shared = RowKey.cell((0, 0), 0, 0)
    columns = [
        _synthetic_column(10, 0.0, frozenset({shared, term_row}), departure_step=0),
        _synthetic_column(10, 0.0, frozenset({RowKey.cell((1, 0), 0, 0)}), departure_step=1),
        _synthetic_column(20, 2.0, frozenset({shared}), departure_step=0),
        _synthetic_column(20, 4.0, frozenset({term_row}), departure_step=1),
        _synthetic_column(30, 1.0, frozenset({RowKey.cell((2, 0), 0, 0), term_row}), departure_step=0),
        _synthetic_column(30, 1.0, frozenset({RowKey.cell((2, 1), 0, 0)}), departure_step=2),
        _synthetic_column(40, 0.0, frozenset({RowKey.cell((9, 9), 0, 0)}), departure_step=0),
    ]
    for col in columns:
        master.add_column(col)

    greedy_order = sorted(
        range(len(columns)),
        key=lambda i: (-(params.M - columns[i].delay_s), _column_sort_key(columns[i])),
    )
    for x in (
        np.array([1.0, 0.35, 0.72, 1.0, 0.5, 0.5, 0.8]),
        # Integral/clamped vector exercises the m_frac == 0 path without rng.random() draws.
        np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
    ):
        probabilities = np.clip(x, 0.0, 1.0)
        probabilities[probabilities <= params.epsilon] = 0.0
        probabilities[probabilities >= 1.0 - params.epsilon] = 1.0
        ref_rng = np.random.default_rng(12345)
        best_ref: dict[int, Column] = {}
        best_obj = -math.inf
        best_sig = None
        ref_objs = []
        ref_cov = []
        for _ in range(25):
            sel: dict[int, Column] = {}
            loads: Counter[RowKey] = Counter(fixed)
            forced = sorted(
                (i for i, v in enumerate(probabilities) if v >= 1.0),
                key=lambda i: (-x[i], _column_sort_key(columns[i])),
            )
            rand_order = ref_rng.permutation(len(columns)).tolist()
            for i in forced + rand_order:
                c = columns[i]
                if c.flight_id in sel or probabilities[i] <= 0.0:
                    continue
                if i not in forced and ref_rng.random() >= probabilities[i]:
                    continue
                if all(loads.get(r, 0) + 1 <= rows.cap(r) for r in c.claims):
                    sel[c.flight_id] = c
                    loads.update(c.claims)
            for i in greedy_order:
                c = columns[i]
                if (params.M - c.delay_s) <= 0.0 or c.flight_id in sel:
                    continue
                if all(loads.get(r, 0) + 1 <= rows.cap(r) for r in c.claims):
                    sel[c.flight_id] = c
                    loads.update(c.claims)
            obj = float(sum(params.M - col.delay_s for col in sel.values()))
            ref_objs.append(obj)
            ref_cov.append(len(sel))
            sig = tuple(_column_sort_key(sel[fid]) for fid in master.flight_ids if fid in sel)
            if obj > best_obj + 1e-9 or (abs(obj - best_obj) <= 1e-9 and (best_sig is None or sig < best_sig)):
                best_ref, best_obj, best_sig = sel, obj, sig
        expected_ref = {fid: best_ref[fid] for fid in master.flight_ids if fid in best_ref}

        csr_rng = np.random.default_rng(12345)
        actual = master.round_heuristic(x, csr_rng, 25)

        assert actual == expected_ref
        assert csr_rng.bit_generator.state == ref_rng.bit_generator.state
        assert master.last_round_stats["try_objectives"] == tuple(ref_objs)
        assert master.last_round_stats["try_covered"] == tuple(ref_cov)
    completed = master.complete_selection({10: columns[0]})
    assert completed == {10: columns[0], 30: columns[5]}


def _assert_60deg_initial_heuristic(result):
    # The 2-flight crossing: the seeding heuristic already lands the optimum, so it reports
    # both flights placed and the full 16 s of ground delay the final schedule keeps.
    assert result.stats["initial_heuristic_flights"] == 2
    assert result.stats["initial_heuristic_delay_s"] == pytest.approx(16.0, abs=1e-8)


@pytest.mark.parametrize(
    (
        "make_requests", "max_ground_delay_s", "expected_objective",
        "delay_ladder", "expected_hop_distance", "extra_checks",
    ),
    [
        (
            lambda cfg: [
                _request(1, (-4, 0), (4, 0), cfg),
                _request(2, (0, -4), (0, 4), cfg),
            ],
            32.0,
            16.0,
            [0.0, 16.0],
            8,
            _assert_60deg_initial_heuristic,
        ),
        (
            lambda cfg: [
                _request(1, (-4, 0), (4, 0), cfg),
                _request(2, (0, -4), (0, 4), cfg),
                _request(3, (-4, 4), (4, -4), cfg),
            ],
            48.0,
            48.0,
            [0.0, 16.0, 32.0],
            None,
            lambda result: None,
        ),
    ],
    ids=["60deg_crossing", "merge_three_flights"],
)
def test_hand_checked_shared_cell_hold_ladder(
    make_requests, max_ground_delay_s, expected_objective, delay_ladder,
    expected_hop_distance, extra_checks,
):
    """Unique geodesics sharing one cell force a ground-hold ladder whose total is the
    objective: two flights hold 0/4 steps (16 s), three hold 0/4/8 steps (48 s). Only the
    2-flight case's geodesics are all 8 hops long, so the hop-distance check is per case. The
    continuous ledger is the independent referee that the selected columns file cleanly.
    """

    cfg = _cfg(max_ground_delay_s=max_ground_delay_s)
    requests = make_requests(cfg)
    _assert_endpoint_cells_pairwise_disjoint(requests, cfg)
    for request in requests:
        start = hg.enu_to_axial(*request.origin[:2], hg.circumradius(cfg))
        destination = hg.enu_to_axial(*request.dest[:2], hg.circumradius(cfg))
        if expected_hop_distance is not None:
            assert hg.hex_distance(start, destination) == expected_hop_distance
        assert len(_geodesics(start, destination)) == 1

    result = ColGenSolver().solve(requests, cfg, (), _params())

    assert len(result.columns) == len(requests)
    assert result.stats["objective"] == pytest.approx(expected_objective, abs=1e-8)
    extra_checks(result)
    assert sorted(column.delay_s for column in result.columns.values()) == pytest.approx(
        delay_ladder, abs=1e-8
    )
    _assert_claim_feasible(result.columns)
    _assert_files_cleanly(requests, result.columns, cfg)


def test_two_crossing_flights_bruteforce_optimal():
    """Production objective equals exhaustive delay-pair enumeration on unique routes."""

    cfg = _cfg(max_ground_delay_s=32.0)
    params = _params()
    requests = [
        _request(1, (-4, 0), (4, 0), cfg),
        _request(2, (0, -4), (0, 4), cfg),
    ]
    candidate_sets: list[list[Column]] = []
    for request in requests:
        graph = build_flight_graph(request, cfg, (), params)
        path = seed_column(graph, cfg).cell_path
        candidates = []
        for departure_step in range(graph.base_step, graph.latest_departure_step + 1):
            raw = Column(
                request.flight_id,
                departure_step,
                0,
                None,
                None,
                path,
                (departure_step - graph.base_step) * cfg.dt_s,
            )
            candidates.append(replace(raw, claims=column_claims(raw, graph, cfg)))
        candidate_sets.append(candidates)

    brute = min(
        first.delay_s + second.delay_s
        for first in candidate_sets[0]
        for second in candidate_sets[1]
        if first.claims.isdisjoint(second.claims)
    )
    result = ColGenSolver().solve(requests, cfg, (), params)

    assert brute == pytest.approx(16.0)
    assert result.stats["objective"] == pytest.approx(brute, abs=1e-8)


def test_hand_checked_detour_beats_hold():
    """One extra hop (4 s) resolves a crossing that otherwise needs a W-step hold."""

    cfg = _cfg(flight_levels_m=(30.0,), max_ground_delay_s=20.0)
    requests = [
        _request(1, (-2, -5), (-2, -11), cfg),
        _request(2, (-8, -4), (0, -4), cfg),
    ]
    _assert_endpoint_cells_pairwise_disjoint(requests, cfg)

    # Pinned to the cost-scale gap because the bound assertions below are cost-scale
    # claims: that the LP itself *proves* 4.0, not merely that the IP happens to find it.
    # Under the default revenue metric this instance stops after one iteration -- with
    # M=1e6 and two flights the denominator is ~2e6, so the 12-unit slack reads as 6e-6
    # and clears the 1e-4 threshold before the LP is re-solved with the detour column.
    # The returned solution is optimal either way; only `cost_upper_bound` stays loose.
    no_detour = ColGenSolver().solve(
        requests,
        cfg,
        (),
        _params(max_air_overrun_hops=0, gap_metric="cost"),
    )
    # Plain duals: the default emptiest-airspace nudge is a valid but looser dual (here the
    # proven bound reads 2e-5 under 12), and the bound assertions below are exact.
    with_detour = ColGenSolver().solve(
        requests,
        cfg,
        (),
        _params(max_air_overrun_hops=1, gap_metric="cost", emptiest_airspace_tiebreak=False),
    )
    # The greedy stage grows the pool between the first LP and its pricing; the default
    # tie-break prices that round from the LP's loads and must still find the detour.
    greedy = ColGenSolver().solve(
        requests,
        cfg,
        (),
        _params(max_air_overrun_hops=1, gap_metric="cost", greedy_budget_s_per_flight=1.0),
    )

    # The claim is the name of the test: a one-hop detour still beats a four-step hold.
    # The 4-step hold costs `16 * w_ground` and the 1-hop detour costs `dt_s * w_air`, so any
    # air:ground ratio below 4:1 prefers the detour.
    hold_cost = 16.0 * cfg.cost_ground_delay_per_s
    detour_cost = cfg.dt_s * cfg.cost_air_lateral_per_s
    assert detour_cost < hold_cost
    assert no_detour.stats["objective"] == pytest.approx(hold_cost, abs=1e-8)
    assert with_detour.stats["objective"] == pytest.approx(detour_cost, abs=1e-8)
    assert greedy.stats["objective"] == pytest.approx(detour_cost, abs=1e-8)
    assert with_detour.stats["objective"] < no_detour.stats["objective"]
    assert with_detour.stats["cost_lower_bound"] == pytest.approx(detour_cost, abs=1e-7)
    assert with_detour.stats["cost_upper_bound"] == pytest.approx(detour_cost, abs=1e-7)
    assert sorted(column.delay_s for column in with_detour.columns.values()) == [0.0, detour_cost]
    assert any(
        len(column.cell_path) - 1 == hg.hex_distance(column.cell_path[0], column.cell_path[-1]) + 1
        for column in with_detour.columns.values()
    )
    _assert_files_cleanly(requests, with_detour.columns, cfg)


def test_revenue_gap_stops_early_but_still_returns_the_optimum():
    """The paper's revenue-scale gap is loose here because ``M`` is an artificial big-M.

    Equation (10) normalizes by the maximize objective, which the paper can do because
    its ``M`` is real per-flight revenue.  Ours is a constant chosen only to make
    cancellation unattractive, so the denominator is ~``n * M`` whatever the delays are
    and the ratio mostly measures how large ``M`` was set.  On this two-flight instance
    that means "converged" fires an iteration before the cost-scale gap has moved at all.

    Pinned deliberately: the solution is still optimal, because pricing's columns are
    banked in the master before the loop breaks and the final IP sees them.  What the
    early stop costs is bound *tightness* in the reported stats, not solution quality --
    and that distinction is the thing worth not rediscovering.
    """

    cfg = _cfg(flight_levels_m=(30.0,), max_ground_delay_s=20.0)
    requests = [
        _request(1, (-2, -5), (-2, -11), cfg),
        _request(2, (-8, -4), (0, -4), cfg),
    ]

    revenue = ColGenSolver().solve(
        requests,
        cfg,
        (),
        # M pinned, because this test IS the demonstration that the revenue scale goes
        # degenerate when M dwarfs cost -- so it cannot ride on whatever M ships.  At the
        # shipped default the same absolute gap no longer closes: the denominator is
        # `n*M - cost`, so shrinking M grows the ratio in proportion.  Pinning 1e6 here keeps
        # the pathology on the record rather than deleting the evidence.
        # Plain duals, so the exact bound below is not loosened by the tie-break's nudge.
        _params(max_air_overrun_hops=1, gap_metric="revenue", M=1_000_000.0,
                emptiest_airspace_tiebreak=False),
    )

    detour_cost = cfg.dt_s * cfg.cost_air_lateral_per_s
    assert revenue.stats["termination_reason"] == "lp_gap"
    assert revenue.stats["iterations"] == 1
    assert revenue.stats["objective"] == pytest.approx(detour_cost, abs=1e-8)
    assert revenue.stats["cost_lower_bound"] == pytest.approx(detour_cost, abs=1e-7)
    # ... reached while the two scales disagree by orders of magnitude.  Asserted as the
    # RATIO between them rather than as a floor on the cost gap: `lp_gap_cost` normalises the
    # absolute gap by total cost, so the floor would depend on the currency.  The ratio is
    # the claim -- the revenue scale closes while the cost scale is nowhere near closing.
    assert revenue.stats["lp_gap_revenue"] < 1e-4
    assert revenue.stats["lp_gap_cost"] > 0.2
    assert revenue.stats["lp_gap_cost"] > 1e3 * revenue.stats["lp_gap_revenue"]


def test_lns_heuristic_never_returns_worse_than_the_incumbent_it_started_from():
    """Monotonicity is the whole point, and it is structural rather than lucky.

    `round_heuristic` rebuilds from nothing and, measured at 2,000 flights, stranded 330 of
    them at a full ``M`` each -- 94% of its cost -- because its fill can only pick columns
    already in the pool.  LNS releases one flight at a time and puts the original column
    straight back when nothing fits, so coverage cannot fall and the returned selection is
    the incumbent unless a try strictly beat it.
    """

    cfg = _cfg(max_ground_delay_s=120.0, seed=29)
    requests = [_request(i, (-4, 0), (4, 0), cfg) for i in range(1, 7)]
    params = _params(max_iterations=3)

    seen: list[dict] = []
    ColGenSolver().solve(requests, cfg, (), params, on_iteration=seen.append)
    baseline_cost = seen[-1]["heuristic_cost"]

    lns: list[dict] = []
    result = ColGenSolver().solve(
        requests, cfg, (), _params(max_iterations=3, lns_destroy_flights=2),
        on_iteration=lns.append,
    )

    assert lns, "at least one iteration must report"
    # Never worse than the greedy seed it starts from, at every iteration.
    assert all(p["heuristic_cost"] <= baseline_cost + 1e-6 for p in lns)
    # Monotone across iterations -- the incumbent can only improve.
    costs = [p["heuristic_cost"] for p in lns]
    assert costs == sorted(costs, reverse=True)
    # Coverage is invariant: LNS swaps, it never drops a flight.
    assert all(p["round_stats"]["mode"] == "lns" for p in lns)
    assert all(
        p["round_stats"]["covered_flights"] == lns[0]["round_stats"]["covered_flights"]
        for p in lns
    )
    # And the schedule it returns is genuinely claim-feasible, not merely scored well.
    assert result.columns


def test_ladder_stride_trades_resolution_for_span_at_a_fixed_column_count():
    """``steps`` stays a column COUNT under any stride; the span is ``steps * stride``.

    The calibrated depth of 20 was measured on a consecutive ladder, so it describes 80 s
    of departure delay at ``dt_s=4`` -- against a mean of ~120 cost units per flight at
    2,000 density flights.  Keeping the two knobs independent is what lets span be widened
    without re-deriving that calibration or paying for more columns.
    """

    cfg = _cfg(max_ground_delay_s=600.0)
    request = _request(1, (-4, 0), (4, 0), cfg)
    graph = build_flight_graph(request, cfg, (), _params())
    seed = solver_module._canonical_column(seed_column(graph, cfg), graph, cfg)

    def ladder_steps(stride: int, steps: int = 4) -> list[int]:
        master = RestrictedMaster((1,), RowIndex(), _params())
        master.add_column(seed)
        added = _add_departure_ladder(master, seed, graph, cfg, DELAY_MODEL, steps, stride)
        assert added == steps, "the fixture must not be truncated by the horizon"
        return [c.departure_step - seed.departure_step for c in master.columns[1:]]

    assert ladder_steps(1) == [1, 2, 3, 4]
    assert ladder_steps(3) == [3, 6, 9, 12]
    # Same column count, 3x the span -- which is the whole trade.
    assert len(ladder_steps(3)) == len(ladder_steps(1))
    assert max(ladder_steps(3)) == 3 * max(ladder_steps(1))
    with pytest.raises(ValueError):
        ladder_steps(0)


def test_colgen_beats_fcfs_on_constructed_congestion():
    """One global hold clears two crossings that FCFS handles independently."""

    cfg = _cfg(max_ground_delay_s=64.0)
    requests = [
        _request(1, (-6, 0), (6, 0), cfg),
        _request(2, (-2, -4), (-2, 4), cfg),
        _request(3, (2, -4), (2, 4), cfg, departure=16.0),
    ]
    _assert_endpoint_cells_pairwise_disjoint(requests, cfg)
    for request in requests:
        start = hg.enu_to_axial(*request.origin[:2], hg.circumradius(cfg))
        destination = hg.enu_to_axial(*request.dest[:2], hg.circumradius(cfg))
        assert len(_geodesics(start, destination)) == 1

    colgen = ColGenSolver().solve(requests, cfg, (), _params())

    astar_cfg = replace(cfg, planner="astar")
    ledger = ReservationLedger(astar_cfg)
    astar = AStarPlanner()
    fcfs_delays = []
    for request in requests:
        intent = astar.plan(request, ledger, astar_cfg)
        assert intent.status is IntentStatus.ACCEPTED
        assert not ledger.any_conflict(intent.volumes)
        ledger.commit(request.flight_id, intent.volumes)
        fcfs_delays.append(total_delay_s(intent, astar_cfg))

    assert sorted(column.delay_s for column in colgen.columns.values()) == [0.0, 0.0, 16.0]
    # 20 s, not 24: a lattice hop claims the two cells it flies through rather than a 99.3 m disc
    # around them (#38), so FCFS clears each crossing one step sooner. Colgen still wins — the
    # comparison below is the property; these are the witnesses.
    assert fcfs_delays == pytest.approx([0.0, 20.0, 20.0])
    # `objective` is in the cost model's currency, which is now the config's 1:3 weighting
    # and NOT seconds in general.  It is comparable to the A* delays here for a reason
    # specific to this instance: colgen resolves the congestion entirely with GROUND delay
    # (the columns above are 0/0/16 s of hold and no detour), and `cost_ground_delay_per_s`
    # is the numeraire at 1.0, so ground seconds and cost coincide exactly.  An instance
    # that resolved it with a detour would scale that term by 3 and the comparison below
    # would be between two different units.
    assert colgen.stats["objective_name"] == "total_cost"
    assert colgen.stats["objective"] == pytest.approx(16.0)
    # The premise of that paragraph, asserted rather than assumed: every column flies the
    # geodesic, so the air term is zero and only the ground term is left.
    assert all(
        len(column.cell_path) - 1
        == hg.hex_distance(column.cell_path[0], column.cell_path[-1])
        for column in colgen.columns.values()
    )
    assert colgen.stats["objective"] < sum(fcfs_delays)
    _assert_files_cleanly(requests, colgen.columns, cfg)


@pytest.mark.parametrize("departure", [100.0, 101.3])
def test_single_flight_empty_world_matches_astar_cost(departure: float):
    cfg = _cfg(max_ground_delay_s=16.0)
    request = _request(20, (-4, 0), (4, 0), cfg, departure=departure)

    result = ColGenSolver().solve([request], cfg, (), _params())
    column = result.columns[request.flight_id]
    intent = column_to_intent(column, request, cfg)
    astar = AStarPlanner().plan(request, ReservationLedger(cfg), replace(cfg, planner="astar"))

    assert intent.ground_delay_s == pytest.approx(astar.ground_delay_s, abs=1e-9)
    assert intent.cost == pytest.approx(astar.cost, abs=1e-9)
    assert len(intent.centerline) > 1


def test_fixed_claim_displaces_a_flight_by_the_measured_window():
    cfg = _cfg(max_ground_delay_s=32.0)
    request = _request(7, (-4, 0), (4, 0), cfg)
    params = _params()
    graph = build_flight_graph(request, cfg, (), params)
    centre_step = graph.base_step + graph.takeoff_steps[0] + 4
    fixed = frozenset({RowKey.cell((0, 0), 0, centre_step + 1)})

    result = ColGenSolver().solve([request], cfg, (), params, fixed_claims=(fixed,))

    assert len(result.columns) == 1
    selected = result.columns[request.flight_id]
    assert selected.delay_s == pytest.approx(16.0, abs=1e-8)
    assert selected.claims.isdisjoint(fixed)


def test_budget_limited_crossing_denies_exactly_one_in_repair():
    cfg = _cfg(max_ground_delay_s=12.0)
    requests = [
        _request(1, (-4, 0), (4, 0), cfg),
        _request(2, (0, -4), (0, 4), cfg),
    ]

    result = ColGenSolver().solve(requests, cfg, (), _params())

    assert len(result.columns) == 1
    assert len(result.stats["denied_flight_ids"]) == 1
    _assert_claim_feasible(result.columns)


@pytest.mark.parametrize("min_norm", [False, True])
def test_repair_covers_all_feasible_flights(monkeypatch, min_norm):
    """Force an empty RMP incumbent; sequential pricing must rebuild a full schedule.

    With min-norm duals, the final pool's LP is re-solved for its own duals as a diagnostic.
    That LP failing, and using up the clock, must not cost repair a flight.
    """

    params = _params()
    if min_norm:
        gp = pytest.importorskip("gurobipy")
        params = _params(solver="gurobi", min_norm_duals=True)

        class _Clock:
            """The solver's ``time`` module, with a monotonic clock the test pushes forward."""

            offset = 0.0

            def __getattr__(self, name):
                return getattr(time, name)

            def monotonic(self):
                return time.monotonic() + self.offset

        clock = _Clock()
        monkeypatch.setattr(solver_module, "time", clock)
        real_dual_lp = solver_module._real_dual_lp

        def failing_real_dual_lp(master, deadline):
            def out_of_memory():
                raise gp.GurobiError(10001, "Out of memory")

            monkeypatch.setattr(master, "solve_lp", out_of_memory)
            outcome = real_dual_lp(master, deadline)
            clock.offset = params.time_limit_s + 1.0
            return outcome

        monkeypatch.setattr(solver_module, "_real_dual_lp", failing_real_dual_lp)

    cfg = _cfg(max_ground_delay_s=32.0)
    requests = [
        _request(1, (-4, 0), (4, 0), cfg),
        _request(2, (0, -4), (0, 4), cfg),
    ]
    monkeypatch.setattr(
        "freespace_sim.planner.colgen.solver._initial_feasible_selection",
        lambda *args, **kwargs: {},
    )
    monkeypatch.setattr(
        "freespace_sim.planner.colgen.solver._greedy_feasible_selection",
        lambda *args, **kwargs: ({}, True),
    )
    monkeypatch.setattr(RestrictedMaster, "round_heuristic", lambda *args, **kwargs: {})
    monkeypatch.setattr(RestrictedMaster, "solve_ip", lambda *args, **kwargs: {})

    result = ColGenSolver().solve(requests, cfg, (), params)

    assert len(result.columns) == len(requests)
    assert result.stats["repair_added"] == len(requests)
    assert result.stats["denied_flight_ids"] == ()
    if min_norm:
        assert result.stats["real_dual_lp_status"] == "failed"
        assert result.real_dual_lp is None
    _assert_claim_feasible(result.columns)
    _assert_files_cleanly(requests, result.columns, cfg)


def test_first_master_has_only_bounded_shortest_path_initialization(monkeypatch):
    """Route alternatives are generated after, never before, the first LP."""

    cfg = _cfg(max_ground_delay_s=32.0)
    requests = [
        _request(1, (-4, 0), (4, 0), cfg),
        _request(2, (0, -4), (0, 4), cfg),
    ]
    events: list[str] = []
    first_lp_counts: Counter[int] = Counter()
    first_lp_routes: dict[int, set] = {}
    original_solve_lp = RestrictedMaster.solve_lp

    def capture_first_lp(master):
        events.append("lp")
        if not first_lp_counts:
            first_lp_counts.update(column.flight_id for column in master.columns)
            for column in master.columns:
                first_lp_routes.setdefault(column.flight_id, set()).add(
                    tuple(column.cell_path)
                )
        return original_solve_lp(master)

    def capture_greedy(*_args, **kwargs):
        events.append("greedy")
        return dict(kwargs["initial"]), True

    monkeypatch.setattr(RestrictedMaster, "solve_lp", capture_first_lp)
    monkeypatch.setattr(solver_module, "_greedy_feasible_selection", capture_greedy)

    result = ColGenSolver().solve(requests, cfg, (), _params())

    assert result.columns
    assert first_lp_counts
    assert set(first_lp_counts) == {1, 2}
    # The contract is "no ROUTE alternatives before the first LP", and a departure
    # ladder is not one: every pre-LP column for a flight is the same cell path at a
    # different clock.  Asserting route uniqueness directly is stronger than a column-count
    # proxy, which the ladder (seed_ladder_steps) would invalidate without touching the
    # invariant.
    assert max(first_lp_counts.values()) <= 1 + _params().seed_ladder_steps
    assert all(len(routes) == 1 for routes in first_lp_routes.values()), (
        f"pre-LP pool holds route alternatives: {first_lp_routes}"
    )
    assert events.index("lp") < events.index("greedy")


def test_greedy_timeout_is_local_to_one_flight(monkeypatch):
    cfg = _cfg(max_ground_delay_s=32.0)
    params = _params()
    requests = [
        _request(1, (-4, -8), (4, -8), cfg),
        _request(2, (-4, 8), (4, 8), cfg),
    ]
    graphs = {
        request.flight_id: build_flight_graph(request, cfg, (), params)
        for request in requests
    }
    initial = {
        flight_id: solver_module._shift_column(
            seed_column(graph, cfg),
            graph.base_step + 1,
            cfg,
        )
        for flight_id, graph in graphs.items()
    }
    calls: list[int] = []

    def fake_search(graph, *_args, **_kwargs):
        calls.append(graph.request.flight_id)
        if graph.request.flight_id == 1:
            raise PricingTimeout
        return None

    monkeypatch.setattr(solver_module, "find_feasible_column", fake_search)

    selected, completed = _greedy_feasible_selection(
        graphs,
        {},
        RowIndex(),
        cfg,
        params,
        deadline=time.monotonic() + 10.0,
        initial=initial,
    )

    assert calls == [1, 2]
    assert selected == initial
    assert completed is False


def test_initial_seed_shifts_stop_at_the_path_specific_arrival_horizon():
    """A detoured seed can be longer than the graph's nominal hop allowance.

    Longer than `max_air_hops`, in fact: `seed_column` walks the corridor and is not bounded by
    the ceiling the exact search enforces, so the incumbent it hands `price_flight` can be a
    column pricing is forbidden to reproduce. Safe -- an incumbent only tightens pruning -- and
    pre-existing, but it is what this assertion now says out loud.
    """

    cfg = _cfg(max_ground_delay_s=48.0)
    request = _request(1, (-10, 0), (10, 0), cfg)
    static_terms = tuple(
        (_point(cell, cfg), Terminal(f"X{index}", 1, radius=0.0))
        for index, cell in enumerate(((3, 1), (1, -1)))
    )
    params = _params(max_air_overrun_hops=1)
    graph = build_flight_graph(request, cfg, static_terms, params)
    seed = seed_column(graph, cfg)
    assert len(seed.cell_path) - 1 > graph.max_air_hops

    invalid_latest_claims = _shift_claims(
        seed.claims,
        graph.latest_departure_step - seed.departure_step,
    )
    fixed_claims: list[frozenset[RowKey]] = []
    used: set[RowKey] = set()
    for departure_step in range(seed.departure_step, graph.latest_departure_step):
        shifted = _shift_claims(seed.claims, departure_step - seed.departure_step)
        row = sorted(shifted - invalid_latest_claims - used)[0]
        fixed_claims.append(frozenset({row}))
        used.add(row)

    selected = _initial_feasible_selection(
        {request.flight_id: seed},
        {request.flight_id: graph},
        _fixed_loads(fixed_claims),
        RowIndex(),
        cfg,
    )

    assert selected == {}
    forbidden_rows = frozenset().union(*fixed_claims)
    _reduced_cost, priced = price_flight(
        graph,
        {},
        0.0,
        cfg,
        params,
        forbidden_rows=forbidden_rows,
        require_improving=False,
    )
    if priced is not None:
        assert column_claims(priced, graph, cfg) == priced.claims


class _ColumnRecorder:
    """Everything `_add_departure_ladder` needs from a master, and nothing else."""

    def __init__(self) -> None:
        self.columns: list[Column] = []

    def add_column(self, column: Column) -> None:
        self.columns.append(column)


def test_the_departure_ladder_offers_clock_translations_up_to_the_ground_budget():
    """Every rung is the same route later, and the ground budget bounds how many there are.

    `max_ground_delay_s=48` at `dt_s=4` is twelve steps, so a seed departing at `base_step`
    has exactly twelve legal retimes however many are asked for.  The delay assertion is
    what makes these *translations* rather than columns: `_shift_column` may only move the
    ground term, so the air term has to survive `_canonical_column` untouched.
    """

    cfg = _cfg(max_ground_delay_s=48.0)
    request = _request(1, (-4, 0), (4, 0), cfg)
    graph = build_flight_graph(request, cfg, (), _params())
    seed = seed_column(graph, cfg)
    assert seed.departure_step == graph.base_step

    master = _ColumnRecorder()
    added = _add_departure_ladder(master, seed, graph, cfg, DELAY_MODEL, 20)

    assert added == len(master.columns) == 12
    assert [c.departure_step for c in master.columns] == list(range(1, 13))
    for column in master.columns:
        delta = column.departure_step - seed.departure_step
        assert column.cell_path == seed.cell_path
        assert column.delay_s == pytest.approx(seed.delay_s + delta * cfg.dt_s, abs=1e-9)
        # The ladder feeds `master.add_column` directly, so an illegal rung is not caught
        # anywhere downstream -- it is simply in the LP.
        assert column_claims(column, graph, cfg) == column.claims

    assert _add_departure_ladder(_ColumnRecorder(), seed, graph, cfg, DELAY_MODEL, 0) == 0


def test_the_departure_ladder_stops_at_the_arrival_horizon_not_the_ground_budget():
    """The second bound is load-bearing, and only a longer-than-nominal seed shows it.

    `seed_column` walks the corridor and is not bounded by `max_air_hops`, so a detoured
    seed arrives later than the graph sized itself for -- the same fixture as
    `test_initial_seed_shifts_stop_at_the_path_specific_arrival_horizon`, where the seed is
    22 hops against a 21-hop ceiling.  That pulls the last legal departure to 11 while the
    ground budget still says 12, and a ladder that trusted `latest_departure_step` alone
    would hand the master a column whose `_canonical_column` raises `ValueError: column
    arrives at step 39, beyond graph maximum 38` -- during seeding, so the solve dies before
    its first LP.
    """

    cfg = _cfg(max_ground_delay_s=48.0)
    request = _request(1, (-10, 0), (10, 0), cfg)
    static_terms = tuple(
        (_point(cell, cfg), Terminal(f"X{index}", 1, radius=0.0))
        for index, cell in enumerate(((3, 1), (1, -1)))
    )
    graph = build_flight_graph(request, cfg, static_terms, _params(max_air_overrun_hops=1))
    seed = seed_column(graph, cfg)
    assert len(seed.cell_path) - 1 > graph.max_air_hops

    master = _ColumnRecorder()
    added = _add_departure_ladder(master, seed, graph, cfg, DELAY_MODEL, 20)

    assert added == 11 < graph.latest_departure_step
    assert [c.departure_step for c in master.columns] == list(range(1, 12))
    for column in master.columns:
        assert column_claims(column, graph, cfg) == column.claims
    # The step the ground budget would have allowed, and the arrival horizon does not.
    with pytest.raises(ValueError, match="beyond graph maximum"):
        column_claims(_shift_column(seed, graph.latest_departure_step, cfg), graph, cfg)


def test_repair_finds_feasible_column_even_when_delay_exceeds_m():
    """Repair is a feasibility pass, so reduced-cost sign cannot suppress coverage."""

    cfg = _cfg(max_ground_delay_s=32.0)
    request = _request(7, (-4, 0), (4, 0), cfg)
    fixed = frozenset({RowKey.cell((0, 0), 0, 10)})

    result = ColGenSolver().solve([request], cfg, (), _params(M=1.0), fixed_claims=(fixed,))

    assert result.stats["denied_flight_ids"] == ()
    assert result.stats["ip_objective"] == pytest.approx(0.0)
    assert result.stats["ip_upper_bound"] == pytest.approx(0.0)
    assert result.stats["restricted_ip_gap"] == pytest.approx(0.0)
    # Repair accepts a cost-16 flight despite benefit 1. The returned schedule
    # therefore has a global cost gap of (16 - 1) / 16, even though its IP was exact.
    assert result.stats["ip_gap"] == pytest.approx(15.0 / 16.0)
    assert result.stats["ip_gap_met"] is False
    assert result.columns[7].delay_s == pytest.approx(16.0)
    assert result.columns[7].claims.isdisjoint(fixed)


def test_disconnected_static_wall_denies_only_that_flight():
    cfg = _cfg(max_ground_delay_s=32.0)
    request = _request(8, (-4, 0), (4, 0), cfg)
    wall_center = _point((0, 0), cfg)
    static_terms = ((wall_center, Terminal("X", 1, radius=90.0)),)

    result = ColGenSolver().solve([request], cfg, static_terms, _params())

    assert result.columns == {}
    assert result.stats["denied_flight_ids"] == (8,)
    assert result.stats["seedless_flight_ids"] == (8,)


def test_swap_never_selected_and_head_on_files_cleanly():
    """Canonical endpoint claims make this full-ledger head-on optimum 64 s, not 32 s."""

    cfg = _cfg(flight_levels_m=(30.0,), max_ground_delay_s=80.0)
    params = _params()
    requests = [
        _request(1, (-10, 0), (2, 0), cfg),
        _request(2, (10, 0), (-2, 0), cfg),
    ]
    result = ColGenSolver().solve(requests, cfg, (), params)
    assert result.stats["objective"] == pytest.approx(64.0, abs=1e-8)

    graph_by_id = {
        request.flight_id: build_flight_graph(request, cfg, (), params) for request in requests
    }
    edge_times: dict[int, list[tuple[tuple[int, int], tuple[int, int], int]]] = {}
    for flight_id, column in result.columns.items():
        graph = graph_by_id[flight_id]
        start = column.departure_step + graph.takeoff_steps[column.level]
        edge_times[flight_id] = [
            (first, second, start + index)
            for index, (first, second) in enumerate(zip(column.cell_path, column.cell_path[1:]))
        ]

    window = derive_cell_window(cfg)
    width = window[1] - window[0] + 1
    for first, second, first_step in edge_times[1]:
        for other_first, other_second, second_step in edge_times[2]:
            if first == other_second and second == other_first:
                assert abs(first_step - second_step) >= width
    _assert_files_cleanly(requests, result.columns, cfg)


def test_seed_columns_warm_start_the_pool_without_changing_the_answer():
    """Seeding is a knob on the PATH to the optimum, not on the optimum.

    solver.py keeps initialization deliberately small on the bet that route alternatives
    are cheaper to discover by reduced-cost pricing than to enumerate up front.  This
    parameter exists so that bet can be measured instead of assumed -- most early additions
    are time shifts of a route already in the pool, which `_shift_column` produces
    arithmetically while a pricing sweep is far more expensive.

    Whatever seeding does to iteration count, it must not move the objective: every
    seeded column goes through the same canonical claim gate, so it cannot introduce a
    trajectory pricing could not have produced.
    """

    cfg = _cfg(max_ground_delay_s=32.0)
    requests = [
        _request(1, (-4, 0), (4, 0), cfg),
        _request(2, (0, -4), (0, 4), cfg),
    ]
    params = _params()

    plain = ColGenSolver().solve(requests, cfg, (), params)

    # Time translations of each flight's own shortest seed -- the cheapest possible
    # alternatives, and exactly what pricing spends its early iterations rediscovering.
    graphs = {r.flight_id: build_flight_graph(r, cfg, (), params) for r in requests}
    seeds = {}
    for flight_id, graph in graphs.items():
        seed = seed_column(graph, cfg)
        seeds[flight_id] = [
            solver_module._shift_column(seed, seed.departure_step + step, cfg)
            for step in (1, 2)
            if seed.departure_step + step <= graph.latest_departure_step
        ]

    seeded = ColGenSolver().solve(requests, cfg, (), params, seed_columns=seeds)

    n_seeded = sum(len(v) for v in seeds.values())
    assert n_seeded > 0, "the fixture must actually seed something"
    assert seeded.stats["seeded_columns"] == n_seeded
    assert seeded.stats["n_columns"] >= plain.stats["n_columns"]
    # The answer is the contract; the route there is not.
    assert seeded.stats["objective"] == pytest.approx(plain.stats["objective"], abs=1e-7)
    _assert_claim_feasible(seeded.columns)
    _assert_files_cleanly(requests, seeded.columns, cfg)

    with pytest.raises(KeyError, match="not in this batch"):
        ColGenSolver().solve(requests, cfg, (), params, seed_columns={999: []})


def test_ip_solve_is_timed_separately_from_the_rest_of_the_solve():
    """The final IP was the last unattributed block in the solve.

    It matters because the intuition is wrong by orders of magnitude: the IP is a tiny part
    of the solve and pricing dominates.  Without a number, "the IP is slow" is an
    unfalsifiable explanation for any slow run.
    """

    cfg = _cfg(max_ground_delay_s=32.0)
    requests = [
        _request(1, (-4, 0), (4, 0), cfg),
        _request(2, (0, -4), (0, 4), cfg),
    ]

    # `max_iterations=1` and the ladder off are what keep this fixture reaching the IP:
    # otherwise the loop converges, the heuristic reaches the optimum, and the solver
    # correctly SKIPS the MILP.  A test about IP mechanics has to stop the loop short of that.
    result = ColGenSolver().solve(
        requests, cfg, (), _params(seed_ladder_steps=0, max_iterations=1)
    )

    assert result.stats["ip_status"] != "skipped", "this fixture must reach the IP"
    elapsed = result.stats["ip_elapsed_s"]
    assert isinstance(elapsed, float)
    assert 0.0 <= elapsed <= result.stats["elapsed_s"] + 1e-6, (
        "the IP is one block inside the solve, so its time cannot exceed the whole"
    )


def test_a_row_only_one_flight_can_claim_is_never_bindable():
    """The filter's whole premise: one flight cannot overfill a capacity-one row.

    The flight rows are ``sum(x_c for c in flight) <= 1``, so however many columns a single
    flight has on a row, at most one of them is ever selected.  Most touched rows are in this
    class and need never be materialized at all.
    """

    shared = RowKey.cell((0, 0), 0, 0)
    master = RestrictedMaster((1, 2), RowIndex(), _params())

    # Four columns of ONE flight, all claiming the same row.
    for step in range(4):
        master.add_column(
            _synthetic_column(1, float(step), frozenset({shared}), departure_step=step)
        )
    assert shared not in master.bindable_rows, "one flight can never overfill a cap-1 row"
    assert master.materialize_bindable_rows() == 0

    # A second flight on the same row makes it violable, and only then.
    master.add_column(_synthetic_column(2, 0.0, frozenset({shared})))
    assert shared in master.bindable_rows
    assert master.materialize_bindable_rows() == 1
    assert shared in master.materialized_rows


def test_bindability_respects_terminal_pad_capacity():
    """A pad row with N pads needs N+1 distinct flights, not two.

    Using capacity one for every row would materialize terminal rows far too eagerly --
    hubs are exactly where many flights share a row legitimately.
    """

    rows = RowIndex({"hub": 3})
    pad = RowKey.term("hub", 7)
    master = RestrictedMaster((1, 2, 3, 4), rows, _params())

    for flight_id in (1, 2, 3):
        master.add_column(_synthetic_column(flight_id, 0.0, frozenset({pad})))
        assert pad not in master.bindable_rows, f"{flight_id} flights cannot overfill 3 pads"
    master.add_column(_synthetic_column(4, 0.0, frozenset({pad})))
    assert pad in master.bindable_rows


def test_a_row_already_full_of_committed_load_binds_on_its_first_claimant():
    """``fixed_loads`` consumes capacity, so headroom — not cap — is what counts.

    No column-driven update would ever promote such a row (one claimant is enough to break
    it), so the constructor has to seed it.
    """

    row = RowKey.cell((5, 5), 0, 2)
    master = RestrictedMaster((1, 2), RowIndex(), _params(), fixed_loads={row: 1})
    assert row in master.bindable_rows, "a row with no headroom binds immediately"


def test_eager_materialization_removes_the_separation_rounds():
    """The payoff: the loop should confirm feasibility, not search for it.

    The lazy loop could time out running separation rounds and still return
    ``time_limit_separation`` without materializing every bindable row.
    """

    cfg = _cfg(max_ground_delay_s=32.0)
    requests = [
        _request(1, (-4, 0), (4, 0), cfg),
        _request(2, (0, -4), (0, 4), cfg),
    ]
    # `max_iterations=1` and the ladder off keep this fixture reaching the IP: otherwise the
    # loop converges to the optimum and the solver SKIPS the MILP, leaving nothing to assert.
    result = ColGenSolver().solve(
        requests, cfg, (), _params(seed_ladder_steps=0, max_iterations=1)
    )

    assert result.stats["ip_status"] != "skipped", "this fixture must reach the IP"
    assert result.stats["ip_separation_rounds"] == 0, (
        "every violable row should already be materialized, so separation has nothing to add"
    )
    # `>= 0` would have passed on an eager pass that did nothing at all, which is the one
    # outcome this test exists to rule out: zero rounds is only evidence of eagerness if
    # eagerness happened.  These two flights cross, so at least one row two flights can
    # claim must exist and must have been pre-materialized.
    assert result.stats["ip_eager_rows"] > 0, (
        "the crossing fixture has bindable rows; an eager pass that added none proves nothing"
    )


def test_max_eager_ip_rows_reaches_the_final_ip():
    """The ceiling is a real knob, not an unused argument on ``solve_ip``.

    ``RestrictedMaster.solve_ip`` has taken ``max_eager_rows`` since the eager pass landed,
    but nothing passed it, so the documented brake on a pool denser than any measured here
    could not be applied to an actual run.  ``0`` is the sharpest probe: the pass is
    all-or-nothing, so a ceiling below the pending count means it adds NOTHING and the lazy
    separation loop runs exactly as it did before -- which is also how to pin the old
    behaviour for an A/B.
    """

    cfg = _cfg(max_ground_delay_s=32.0)
    requests = [
        _request(1, (-4, 0), (4, 0), cfg),
        _request(2, (0, -4), (0, 4), cfg),
    ]
    controls = {"seed_ladder_steps": 0, "max_iterations": 1}

    eager = ColGenSolver().solve(requests, cfg, (), _params(**controls))
    capped = ColGenSolver().solve(
        requests, cfg, (), _params(max_eager_ip_rows=0, **controls)
    )

    assert eager.stats["ip_status"] != "skipped"
    assert capped.stats["ip_status"] != "skipped"
    assert eager.stats["ip_eager_rows"] > 0
    assert capped.stats["ip_eager_rows"] == 0, "a ceiling of 0 must disable the eager pass"
    # Same answer either way: this bounds SETUP, not the feasible set.  The separation loop
    # is still live, so the capped arm reaches the same schedule by searching for the rows
    # the eager arm pre-materialized.
    assert capped.stats["objective"] == pytest.approx(eager.stats["objective"], abs=1e-9)


def test_max_eager_rows_is_all_or_nothing():
    """Over the bound, do nothing — a half-materialized set is the worst of both.

    It would look eager while still needing separation, and the run's stats would say rows
    were pre-materialized when the loop had to search anyway.
    """

    shared = RowKey.cell((0, 0), 0, 0)
    other = RowKey.cell((1, 1), 0, 0)
    master = RestrictedMaster((1, 2), RowIndex(), _params())
    for flight_id in (1, 2):
        master.add_column(
            _synthetic_column(flight_id, 0.0, frozenset({shared, other}))
        )
    assert len(master.bindable_rows) == 2
    assert master.materialize_bindable_rows(max_rows=1) == 0
    assert not master.materialized_rows, "nothing may be materialized when over the bound"
    assert master.materialize_bindable_rows(max_rows=2) == 2


def test_a_better_seed_schedule_becomes_the_incumbent_not_just_pool_contents():
    """A supplied schedule must be reachable when the IP is truncated, not only through it.

    Pool-only seeding leaves the caller's schedule behind a final MILP that may never finish,
    so a better seed selection can sit unused in the pool.  Taking a feasible, better seed
    selection as the INCUMBENT makes the fallback the better of the two.
    """

    cfg = _cfg(max_ground_delay_s=32.0)
    requests = [_request(1, (-4, 0), (4, 0), cfg), _request(2, (0, -4), (0, 4), cfg)]
    params = _params(seed_ladder_steps=0)

    plain = ColGenSolver().solve(requests, cfg, (), params)
    assert plain.stats["initial_heuristic_strategy"] == "shifted_seeds"

    # Re-offer the solve's own answer as a seed: feasible by construction, so it is a
    # legitimate incumbent whenever it is also better.
    seeds = {fid: [column] for fid, column in plain.columns.items()}
    seeded = ColGenSolver().solve(requests, cfg, (), params, seed_columns=seeds)
    assert seeded.stats["seeded_columns"] == len(seeds)
    # Either it was adopted, or it was not better -- never adopted while worse.
    if seeded.stats["initial_heuristic_strategy"] == "seed_columns":
        assert seeded.stats["objective"] <= plain.stats["objective"] + 1e-9


def test_an_infeasible_seed_selection_is_never_taken_as_the_incumbent():
    """A caller's schedule need not be jointly feasible, and must not smuggle one in."""

    shared = RowKey.cell((0, 0), 0, 0)
    master = RestrictedMaster((1, 2), RowIndex(), _params())
    clashing = {
        flight_id: _synthetic_column(flight_id, 0.0, frozenset({shared}))
        for flight_id in (1, 2)
    }
    for column in clashing.values():
        master.add_column(column)
    # Both claim one cap-1 row, so as a SELECTION they are infeasible even though each
    # column is individually valid -- exactly the case the guard exists for.
    assert not master.is_claim_feasible(clashing)


def test_completion_repicks_the_flights_the_pins_leave_out():
    """A flight the warm start misses takes its best COMPATIBLE column, not its cheapest.

    Overlaying seeds onto another heuristic keeps that heuristic's column for every uncovered
    flight, and one clash there discards the whole warm start -- a few leftovers can sink many
    good columns.
    """

    pinned_row = RowKey.cell((0, 0), 0, 0)
    free_row = RowKey.cell((1, 0), 0, 0)
    master = RestrictedMaster((1, 2), RowIndex(), _params())

    pin = _synthetic_column(1, 0.0, frozenset({pinned_row}))
    clashing = _synthetic_column(2, 0.0, frozenset({pinned_row}))
    alternative = _synthetic_column(2, 30.0, frozenset({free_row}), departure_step=1)
    for column in (pin, clashing, alternative):
        master.add_column(column)

    completed = master.complete_selection({1: pin})
    assert completed[1] == pin
    # `clashing` is free and `alternative` costs 30 s, so cost order prefers the clash;
    # it is rejected on the row, not on the price.
    assert completed[2] == alternative
    assert master.is_claim_feasible(completed)


def test_completion_refuses_pins_that_already_clash():
    """Completion fills around a warm start; it does not silently repair one."""

    shared = RowKey.cell((0, 0), 0, 0)
    master = RestrictedMaster((1, 2), RowIndex(), _params())
    clashing = {
        flight_id: _synthetic_column(flight_id, 0.0, frozenset({shared}))
        for flight_id in (1, 2)
    }
    for column in clashing.values():
        master.add_column(column)

    with pytest.raises(ValueError, match="violates 1 capacity claims"):
        master.complete_selection(clashing)


def test_completion_refuses_a_column_the_master_does_not_hold():
    """Pins are looked up, not trusted: an outside column has no index to pin."""

    master = RestrictedMaster((1,), RowIndex(), _params())
    stranger = _synthetic_column(1, 0.0, frozenset({RowKey.cell((0, 0), 0, 0)}))

    with pytest.raises(ValueError, match="outside this master"):
        master.complete_selection({1: stranger})


def test_a_partial_seed_still_produces_a_complete_feasible_incumbent():
    """Seeding a subset must not strand the rest -- they are re-picked, not left as-is."""

    cfg = _cfg(max_ground_delay_s=32.0)
    requests = [_request(1, (-4, 0), (4, 0), cfg), _request(2, (0, -4), (0, 4), cfg)]
    params = _params(seed_ladder_steps=0)

    plain = ColGenSolver().solve(requests, cfg, (), params)
    # Cover ONE flight.  `set_heuristic` validates whatever the incumbent path builds, so
    # an incumbent that stranded flight 2 on a clashing column would raise inside solve.
    seeded = ColGenSolver().solve(
        requests, cfg, (), params, seed_columns={1: [plain.columns[1]]}
    )
    assert seeded.stats["seeded_columns"] == 1
    assert set(seeded.columns) == {1, 2}


def test_an_adopted_warm_start_reports_its_own_flight_count_and_delay(monkeypatch):
    """``initial_heuristic_strategy`` and ``initial_heuristic_*`` must describe ONE selection.

    Adoption replaces the incumbent, so a run that reports ``strategy == "seed_columns"``
    beside the flight count and delay of the shifted-seed selection it just discarded is a
    sentence about two different schedules -- and it reads as a warm start that changed
    nothing, which is exactly the diagnosis the field exists to prevent.

    The heuristic is handicapped on purpose.  On every fixture small enough to run here the
    shipped shifted-seed pass is already optimal, so the completed candidate ties it, the
    strictly-better guard correctly declines, and adoption never fires -- a test that seeded
    a real solve and asserted on the outcome would pass without ever entering the branch.
    Dropping one flight from the heuristic makes the two-flight warm start better by ``M``,
    which is the only term large enough to be unambiguous.
    """

    cfg = _cfg(max_ground_delay_s=32.0)
    requests = [_request(1, (-4, 0), (4, 0), cfg), _request(2, (0, -4), (0, 4), cfg)]
    params = _params(seed_ladder_steps=0)

    plain = ColGenSolver().solve(requests, cfg, (), params)
    seeds = {flight_id: [column] for flight_id, column in plain.columns.items()}
    assert set(seeds) == {1, 2}, "the fixture must place both flights to be seedable"

    real_selection = solver_module._initial_feasible_selection

    def covering_only_flight_one(*args, **kwargs):
        full = real_selection(*args, **kwargs)
        return {flight_id: column for flight_id, column in full.items() if flight_id == 1}

    monkeypatch.setattr(
        solver_module, "_initial_feasible_selection", covering_only_flight_one
    )

    seeded = ColGenSolver().solve(requests, cfg, (), params, seed_columns=seeds)

    assert seeded.stats["initial_heuristic_strategy"] == "seed_columns"
    assert seeded.stats["initial_heuristic_flights"] == 2, (
        "the adopted incumbent covers both flights; 1 is the discarded heuristic's count"
    )
    assert seeded.stats["initial_heuristic_delay_s"] == pytest.approx(
        sum(column.delay_s for column in plain.columns.values())
    )


def test_the_dual_regime_stats_follow_the_backend_that_actually_ran():
    """``lp_method`` describes the backend that ran, NOT the one that was requested.

    ``solver="auto"`` resolves to HiGHS whenever gurobipy is missing, so keying these off
    ``params.solver`` reported ``lp_method=2`` -- barrier without crossover -- for a run
    HiGHS priced with a completely different dual vertex.  These fields exist to make
    archived runs comparable, and that is the one way they could lie.

    The mapping is asserted directly because the interesting case is unreachable on a
    machine that HAS Gurobi: the invariant below then covers both environments.
    """

    assert solver_module._dual_regime_stats("highs") == {
        "lp_method": None,
        "lp_crossover": None,
        "gurobi_threads": None,
    }
    # The auto fall-back and the exits that never build a master both land here.
    assert solver_module._dual_regime_stats("none")["lp_method"] is None
    gurobi = solver_module._dual_regime_stats("gurobi")
    assert (gurobi["lp_method"], gurobi["lp_crossover"]) == master_module.gurobi_lp_method()
    assert gurobi["gurobi_threads"] == master_module.gurobi_threads()

    cfg = _cfg(max_ground_delay_s=32.0)
    requests = [_request(1, (-4, 0), (4, 0), cfg)]
    for solver in ("highs", "auto"):
        stats = ColGenSolver().solve(requests, cfg, (), _params(solver=solver)).stats
        assert (stats["lp_method"] is not None) is (stats["backend"] == "gurobi"), (
            f"solver={solver!r} ran on {stats['backend']!r} but reported "
            f"lp_method={stats['lp_method']!r}"
        )


def test_a_malformed_gurobi_env_var_names_itself(monkeypatch):
    """These are set by shell wrappers, so a typo in an export is how this is reached.

    A bare ``int('')`` raises ``invalid literal for int() with base 10: ''``, which names
    neither the variable nor the fix, and the traceback is the only place it can be read.
    """

    monkeypatch.setenv("COLGEN_GUROBI_THREADS", "all")
    with pytest.raises(ValueError, match="COLGEN_GUROBI_THREADS must be an integer"):
        master_module.gurobi_threads()

    monkeypatch.setenv("COLGEN_GUROBI_LP_METHOD", "barrier")
    with pytest.raises(ValueError, match="COLGEN_GUROBI_LP_METHOD must be an integer"):
        master_module.gurobi_lp_method()


@pytest.mark.parametrize(
    ("cores", "cap", "env", "expected"),
    [
        (48, 32, None, 32),  # a whole SuperCloud node: capped at the fastest count
        (24, 32, None, 24),  # a partial grant: every core it was given
        (20, 12, None, 12),  # the Mac: its own, lower cap
        (4, 32, None, 4),
        (3, 32, None, 1),  # never 2 or 3: exactly 2 threads is the pathological IP count
        (4, 32, "1", 1),  # an explicit count wins in both directions
        (8, 32, "48", 48),
        (48, 32, "0", 0),  # Gurobi's own count
    ],
)
def test_gurobi_threads_default_to_the_granted_cores_up_to_the_platform_cap(
    monkeypatch, cores, cap, env, expected
):
    """The master's Gurobi runs one thread per granted core, capped at the platform's fastest.

    ``COLGEN_GUROBI_THREADS`` overrides the default either way.
    """

    monkeypatch.setattr(master_module, "_available_cores", lambda: cores)
    monkeypatch.setattr(master_module, "_GUROBI_THREAD_CAP", cap)
    if env is None:
        monkeypatch.delenv("COLGEN_GUROBI_THREADS", raising=False)
    else:
        monkeypatch.setenv("COLGEN_GUROBI_THREADS", env)
    assert master_module.gurobi_threads() == expected


def test_available_cores_counts_the_grant_in_physical_cores(monkeypatch, tmp_path):
    """A Slurm grant is counted in cores, not hyperthreads, and not the whole node.

    CPUs 0 and 2 are hyperthreads of one core and 1 and 3 of another, so four granted CPUs
    are two cores; CPU 4 is on the node but outside the grant. Without topology files the
    count falls back to the granted logical CPUs.
    """

    for cpu, (package, core) in enumerate([(0, 0), (0, 1), (0, 0), (0, 1), (1, 0)]):
        topology = tmp_path / f"cpu{cpu}" / "topology"
        topology.mkdir(parents=True)
        (topology / "physical_package_id").write_text(f"{package}\n")
        (topology / "core_id").write_text(f"{core}\n")
    monkeypatch.setattr(master_module, "_SYSFS_CPU", tmp_path)
    monkeypatch.setattr(master_module.os, "sched_getaffinity", lambda pid: {0, 1, 2, 3},
                        raising=False)
    assert master_module._available_cores() == 2

    monkeypatch.setattr(master_module, "_SYSFS_CPU", tmp_path / "missing")
    assert master_module._available_cores() == 4


@pytest.mark.parametrize("columns_per_flight", [1, 3])
def test_solver_revalidates_replaced_pricing_results(monkeypatch, columns_per_flight):
    """Changed sweep payloads must recover canonical claims and costs before entering the LP."""

    cfg = _cfg(max_ground_delay_s=32.0)
    requests = [_request(1, (-4, 0), (4, 0), cfg), _request(2, (0, -4), (0, 4), cfg)]
    params = _params(seed_ladder_steps=0, max_iterations=3, columns_per_flight=columns_per_flight)
    # Start without a complete incumbent so pricing must supply a positive column.
    monkeypatch.setattr(solver_module, "_initial_feasible_selection", lambda *args, **kwargs: {})
    expected = ColGenSolver().solve(requests, cfg, (), params)
    original_sweep = solver_module.price_sweep

    def replaced_sweep(*args, **kwargs):
        result = original_sweep(*args, **kwargs)

        def foreign(column):
            return None if column is None else replace(
                column, claims=frozenset(), delay_s=column.delay_s + 123.0,
            )

        return replace(result, columns=tuple(map(foreign, result.columns)),
                       extra_columns=tuple(map(foreign, result.extra_columns)))

    monkeypatch.setattr(solver_module, "price_sweep", replaced_sweep)
    actual = ColGenSolver().solve(requests, cfg, (), params)
    assert actual.stats["pricing_certified_columns"] == 0
    assert actual.stats["pricing_revalidated_columns"] > 0
    assert expected.stats["pricing_certified_columns"] > 0
    assert actual.columns == expected.columns
    assert actual.stats["objective"] == expected.stats["objective"]
    _assert_claim_feasible(actual.columns)


@pytest.mark.parametrize("reserve,expected", [(None, 2.75), (660.0, 600.0)])
def test_final_ip_reserve_survives_pricing_exhaustion_and_setup(monkeypatch, reserve, expected):
    cfg = _cfg(max_ground_delay_s=32.0)
    requests = [_request(1, (-4, 0), (4, 0), cfg), _request(2, (0, -4), (0, 4), cfg)]
    now = [0.0]
    monkeypatch.setattr(solver_module.time, "monotonic", lambda: now[0])
    original_sweep = solver_module.price_sweep
    original_setup = RestrictedMaster.materialize_bindable_rows
    original_ip = master_module.HighsBackend.solve_ip
    seen = []

    def exhaust_pricing(*args, **kwargs):
        result = original_sweep(*args, **kwargs)
        now[0] = kwargs["deadline"] + 0.25
        return result

    def setup(self, *args, **kwargs):
        result = original_setup(self, *args, **kwargs)
        now[0] += 2.0
        return result

    def ip(self, warm_start=None):
        seen.append(self.time_limit_s)
        return original_ip(self, warm_start)

    monkeypatch.setattr(solver_module, "price_sweep", exhaust_pricing)
    monkeypatch.setattr(RestrictedMaster, "materialize_bindable_rows", setup)
    monkeypatch.setattr(master_module.HighsBackend, "solve_ip", ip)
    result = ColGenSolver().solve(requests, cfg, (), _params(
        seed_ladder_steps=0, max_iterations=1, time_limit_s=1560.0,
        ip_time_limit_s=600.0, ip_reserve_s=reserve,
    ))
    assert seen and seen[0] == pytest.approx(expected)
    assert result.stats["ip_reserve_s"] == (5.0 if reserve is None else reserve)
    assert result.stats["ip_setup_s"] == pytest.approx(2.0)
    _assert_claim_feasible(result.columns)


@pytest.mark.parametrize("reserve", [-1, 30, 31, float("inf"), float("nan")])
def test_ip_reserve_rejects_invalid_or_all_consuming_budgets(reserve):
    with pytest.raises(ValueError, match="ip_reserve_s"):
        _params(time_limit_s=30, ip_reserve_s=reserve)


def test_ip_gets_its_own_budget_not_the_whole_solve_remainder(monkeypatch):
    """The IP is capped by ``ip_time_limit_s``, however much of the solve is left.

    Without this the IP inherits ``deadline - now``, which is unbounded from the IP's
    point of view exactly when the loop went WELL — a solve that converges early hands
    the MILP every remaining second.

    Asserted on the budget the backend is actually given rather than on wall time, so
    the test pins the arithmetic instead of racing a real MILP.
    """

    cfg = _cfg(max_ground_delay_s=32.0)
    requests = [
        _request(1, (-4, 0), (4, 0), cfg),
        _request(2, (0, -4), (0, 4), cfg),
    ]

    seen: list[float] = []
    original = master_module.RestrictedMaster.solve_ip

    def record(self, heuristic=None, **kwargs):
        # Observed on the BACKEND at the moment it is asked to solve, not on entry to
        # `solve_ip`.  `ip_time_limit_s` now reaches the master as a budget rather than a
        # pre-shrunk deadline -- eager materialization is setup and must not be charged to
        # the solver -- so the clipping against the whole-solve deadline happens inside the
        # separation loop.  Sampling on entry would read the raw budget and prove nothing.
        real_backend_ip = self._backend.solve_ip

        def spy(warm_start=None):
            seen.append(self._backend.time_limit_s)
            return real_backend_ip(warm_start)

        self._backend.solve_ip = spy
        return original(self, heuristic, **kwargs)

    monkeypatch.setattr(master_module.RestrictedMaster, "solve_ip", record)

    # A huge whole-solve budget the loop cannot possibly consume: under the old rule the
    # IP would be handed essentially all of it.
    result = ColGenSolver().solve(
            requests, cfg, (), _params(seed_ladder_steps=0, max_iterations=1,
                                       time_limit_s=9000.0, ip_time_limit_s=7.0)
    )

    assert result.stats["ip_status"] != "skipped", "this fixture must reach the IP"
    assert seen, "solve_ip was never called"
    assert seen[0] <= 7.0 + 1e-6, (
        f"the IP was given {seen[0]}s of a 9000s solve budget; ip_time_limit_s must cap it"
    )
    assert result.stats["ip_time_limit_s"] == 7.0

    # And the whole-solve deadline still binds when it is the smaller of the two.
    seen.clear()
    ColGenSolver().solve(
        requests, cfg, (), _params(seed_ladder_steps=0, max_iterations=1,
                                   time_limit_s=30.0, ip_time_limit_s=9000.0)
    )
    assert seen and seen[0] <= 30.0 + 1e-6, (
        f"the IP was given {seen[0]}s from a 30s solve budget; the deadline must still bind"
    )


def test_iteration_payload_carries_both_gap_scales_and_the_master():
    """Per-iteration telemetry has to answer questions the final stats cannot.

    Both scales, because with an artificial big-M the revenue gap reads as converged
    while the cost gap is still enormous.  The master itself, because the rounding
    heuristic and the restricted IP over the same columns are different numbers, so only
    holding the master lets an analysis run ask what the IP would have said at that iteration.
    """

    cfg = _cfg(max_ground_delay_s=32.0)
    requests = [
        _request(1, (-4, 0), (4, 0), cfg),
        _request(2, (0, -4), (0, 4), cfg),
    ]
    seen: list[dict] = []

    ColGenSolver().solve(
        requests, cfg, (), _params(), on_iteration=seen.append
    )

    assert seen, "at least one iteration must report"
    payload = seen[0]
    for key in (
        "lp_gap_cost", "lp_gap_revenue",
        "heuristic_gap_cost", "heuristic_gap_revenue",
        "cost_upper_bound", "cost_lower_bound", "rc_sum", "dual_l2",
    ):
        assert key in payload, key
    assert payload["master"] is not None
    assert hasattr(payload["master"], "solve_ip"), "analysis needs the live master"
    # The two scales share a numerator and differ only by denominator, so neither is
    # derivable from the other without also knowing M and the flight count.
    assert payload["lp_gap_cost"] >= payload["lp_gap_revenue"]


def test_bounds_are_monotone_and_solver_is_deterministic():
    cfg = _cfg(max_ground_delay_s=48.0, seed=29)
    requests = [
        _request(1, (-4, 0), (4, 0), cfg),
        _request(2, (0, -4), (0, 4), cfg),
        _request(3, (-4, 4), (4, -4), cfg),
    ]
    params = _params()

    first = ColGenSolver().solve(requests, cfg, (), params)
    second = ColGenSolver().solve(requests, cfg, (), params)

    bounds = first.stats["upper_bounds"]
    assert bounds
    assert all(next_ <= current + 1e-7 for current, next_ in zip(bounds, bounds[1:]))
    assert first.stats["lp_gap"] <= params.lp_gap + 1e-8
    assert first.columns == second.columns
    # Runtime is intentionally excluded from the reproducibility contract.
    runtime_stats = {
        "elapsed_s",
        "graph_build_elapsed_s",
        "initial_greedy_elapsed_s",
        "ip_elapsed_s",
        "pricing_wall_s",
        # A wall measurement like the rest.  `kernel_priced` / `kernel_fell_back` are
        # deliberately NOT excluded: they are counts, and a run that falls back a different
        # number of times took a different path through the code, which is exactly the kind
        # of difference this contract exists to catch.
        "pricing_task_total_s",
        "cheap_pricing_wall_s",
        "exact_pricing_wall_s",
        "seed_elapsed_s",
        "time_to_master_s",
    }
    for key in set(first.stats) - runtime_stats:
        assert first.stats[key] == second.stats[key]


def test_dual_selection_refuses_a_highs_master_and_a_second_rule():
    """The selection re-solves the dual through Gurobi's matrix API; HiGHS has no such step.

    The two rules pick different duals, so asking for both is an error, not a precedence.
    """

    cfg = _cfg()
    request = _request(1, (-2, 0), (2, 0), cfg)
    for rule in ("min_price", "min_norm"):
        with pytest.raises(ValueError, match=f"{rule}_duals needs the Gurobi backend"):
            ColGenSolver().solve([request], cfg, (), _params(**{f"{rule}_duals": True}))
    with pytest.raises(ValueError, match="turn one of them off"):
        _params(min_price_duals=True, min_norm_duals=True)


@pytest.mark.parametrize(
    "levels,corridor_height_m",
    [
        ((30.0, 70.0, 110.0), 10.0),
        ((70.0, 85.0, 100.0, 115.0), 14.0),
    ],
)
def test_multi_level_separates_crossing_flights_and_enforces_pad_contention(
    levels: tuple[float, ...],
    corridor_height_m: float,
):
    """Crossing flows separate vertically with zero ledger conflicts; customer pads still serialize."""
    cfg = replace(
        _cfg(),
        flight_levels_m=levels,
        corridor_height_m=corridor_height_m,
        airspace_ceiling_m=125.0,
        cost_altitude_change_per_s=0.05,
        max_ground_delay_s=96.0,
    )
    params = _params(objective="total_cost")
    model = cost_model(cfg, params)
    crossing = [
        _request(1, (-4, 0), (4, 0), cfg),
        _request(2, (0, -4), (0, 4), cfg),
    ]
    res = ColGenSolver().solve(crossing, cfg, (), params)
    assert len(res.columns) == 2
    assert len({col.level for col in res.columns.values()}) == 2
    crossing_ledger = ReservationLedger(cfg)
    for req in crossing:
        col = res.columns[req.flight_id]
        intent = column_to_intent(col, req, cfg)
        assert intent.accepted
        assert intent.ground_delay_s == 0.0
        assert col.delay_s == pytest.approx(model.intent_cost(intent, cfg), abs=1e-7)
        assert not crossing_ledger.any_conflict(intent.volumes)
        crossing_ledger.commit(req.flight_id, intent.volumes)
    _assert_claim_feasible(res.columns)

    # Customer hover cylinders span [ground, ceiling] and block across distinct cruise levels.
    same_pad = [
        _request(1, (-3, 0), (2, 0), cfg),
        _request(2, (2, -5), (2, 0), cfg),
    ]
    pad_res = ColGenSolver().solve(same_pad, cfg, (), params)
    assert len(pad_res.columns) == 2
    _assert_claim_feasible(pad_res.columns)
    pad_ledger = ReservationLedger(cfg)
    pad_delays = []
    for req in same_pad:
        col = pad_res.columns[req.flight_id]
        intent = column_to_intent(col, req, cfg)
        assert intent.accepted
        assert col.delay_s == pytest.approx(model.intent_cost(intent, cfg), abs=1e-7)
        assert not pad_ledger.any_conflict(intent.volumes)
        pad_ledger.commit(req.flight_id, intent.volumes)
        pad_delays.append(intent.ground_delay_s)
    assert max(pad_delays) > 0.0

    # Simultaneous 8-flight crossing star separates across all configured levels with zero conflicts.
    star_cfg = replace(cfg, hover_radius_m=10.0)
    star_params = _params(objective="total_cost", lp_gap=1e-3, max_air_overrun_hops=3)
    star_model = cost_model(star_cfg, star_params)
    radius_m = 720.0
    star_requests = [
        FlightRequest(
            k + 1,
            vec(-radius_m * math.cos(k * math.pi / 8.0), -radius_m * math.sin(k * math.pi / 8.0), 0.0),
            vec(radius_m * math.cos(k * math.pi / 8.0), radius_m * math.sin(k * math.pi / 8.0), 0.0),
            0.0,
            0.0,
        )
        for k in range(8)
    ]
    star_res = ColGenSolver().solve(star_requests, star_cfg, (), star_params)
    assert len(star_res.columns) == 8
    assert star_res.stats["initial_seed_columns"] == 8
    assert len({col.level for col in star_res.columns.values()}) >= min(3, len(levels))
    star_ledger = ReservationLedger(star_cfg)
    star_ground_delays = []
    for req in star_requests:
        col = star_res.columns[req.flight_id]
        intent = column_to_intent(col, req, star_cfg)
        assert intent.accepted
        assert col.delay_s == pytest.approx(star_model.intent_cost(intent, star_cfg), abs=1e-7)
        assert not star_ledger.any_conflict(intent.volumes)
        star_ledger.commit(req.flight_id, intent.volumes)
        star_ground_delays.append(intent.ground_delay_s)
    if len(levels) >= 4:
        assert sum(star_ground_delays) == 0.0
    _assert_claim_feasible(star_res.columns)

    with pytest.raises(NotImplementedError, match="flight_levels_m|GPU"):
        ColGenSolver().solve(
            crossing[:1], cfg, (), _params(pricing_device="gpu", pricing_gpu_backend="metal"),
        )


def test_backend_parity():
    pytest.importorskip("gurobipy")
    cfg = _cfg(max_ground_delay_s=32.0)
    requests = [
        _request(1, (-4, 0), (4, 0), cfg),
        _request(2, (0, -4), (0, 4), cfg),
    ]

    highs = ColGenSolver().solve(requests, cfg, (), _params(solver="highs"))
    gurobi = ColGenSolver().solve(requests, cfg, (), _params(solver="gurobi"))

    assert highs.stats["objective"] == pytest.approx(gurobi.stats["objective"], abs=1e-6)
    assert highs.stats["backend"] == "highs"
    assert gurobi.stats["backend"] == "gurobi"
    assert sorted(column.delay_s for column in highs.columns.values()) == pytest.approx(
        sorted(column.delay_s for column in gurobi.columns.values())
    )
    _assert_claim_feasible(highs.columns)
    _assert_claim_feasible(gurobi.columns)
    _assert_files_cleanly(requests, highs.columns, cfg)
    _assert_files_cleanly(requests, gurobi.columns, cfg)


def test_backend_parity_when_final_integer_master_runs():
    """HiGHS and Gurobi return the same answer when the final IP cannot be skipped.

    So does Gurobi pricing on min-price or min-norm duals, plain or nudged toward empty
    airspace, whose bound must still hold: it adds the reduced costs to ``b^T y`` of the
    duals it priced against, not to the LP objective. With a rule on, the final IP comes with the final pool's LP and its own duals.
    """

    pytest.importorskip("gurobipy")
    cfg = _cfg(max_ground_delay_s=48.0)
    requests = [
        _request(1, (-4, 0), (4, 0), cfg),
        _request(2, (0, -4), (0, 4), cfg),
        _request(3, (-4, 4), (4, -4), cfg),
    ]
    controls = {
        "max_iterations": 1,
        "lp_gap": 0.0,
        "ip_gap": 0.0,
    }

    # See note on the ladder below: this test must reach the final integer master.
    controls = {**controls, "seed_ladder_steps": 0}
    highs = ColGenSolver().solve(requests, cfg, (), _params(solver="highs", **controls))
    priced_rounds: list[dict] = []
    gurobi = ColGenSolver().solve(
        requests, cfg, (), _params(solver="gurobi", **controls), on_iteration=priced_rounds.append
    )

    assert highs.stats["ip_skipped"] is False
    assert gurobi.stats["ip_skipped"] is False
    assert highs.stats["objective"] == pytest.approx(gurobi.stats["objective"], abs=1e-6)
    assert gurobi.stats["dual_selection_fallbacks"] == 0
    assert gurobi.real_dual_lp is None and gurobi.stats["real_dual_lp_status"] == "not_run"
    # Both change the answer, so a run's stats must say which ran (CPU default: nudge on).
    assert (gurobi.stats["dual_rule"], gurobi.stats["emptiest_airspace_tiebreak"]) == (None, True)
    first_round: dict[tuple[str, bool], dict] = {}
    for rule, emptiest in (("min_price", False), ("min_norm", False), ("min_norm", True)):
        rounds: list[dict] = []
        selected = ColGenSolver().solve(
            requests, cfg, (),
            _params(solver="gurobi", **{f"{rule}_duals": True},
                    emptiest_airspace_tiebreak=emptiest, **controls),
            on_iteration=rounds.append,
        )
        first_round[rule, emptiest] = rounds[0]
        priced_rounds += rounds
        assert {r["emptiest_airspace_rows"] > 0 for r in rounds} == {emptiest}
        stats = selected.stats
        assert (stats["dual_rule"], stats["emptiest_airspace_tiebreak"]) == (rule, emptiest)
        assert stats["objective"] == pytest.approx(gurobi.stats["objective"], abs=1e-6)
        assert rounds and {r["dual_selection"] for r in rounds} <= {rule, "fallback"}
        assert stats["dual_selection_fallbacks"] == sum(
            r["dual_selection"] == "fallback" for r in rounds
        )
        assert max(stats["cost_lower_bounds"]) <= stats["objective"] + 1e-6
        # The final pool contains the last loop LP's columns, whose solution stays feasible.
        assert stats["real_dual_lp_status"] == "solved"
        assert selected.real_dual_lp.objective == stats["real_dual_lp_objective"]
        assert stats["real_dual_lp_objective"] >= stats["final_lp_objective"] - 1e-6
    # Same first LP and selected duals with or without the nudge, so the nudge alone moves
    # the round's ``b^T y``: by delta * load on each loaded row (``capacity - fixed load``
    # times delta * load / capacity, with no fixed load here). The bound adds reduced costs
    # to that value, so it must carry the increase exactly.
    plain, nudged = first_round["min_norm", False], first_round["min_norm", True]
    nudged_load = math.fsum(
        value * len(column.claims) for column, value in zip(nudged["lp_columns"], nudged["lp_x"])
    )
    assert nudged_load > 0.0
    assert nudged["dual_objective"] - plain["dual_objective"] == pytest.approx(
        solver_module._EMPTIEST_AIRSPACE_DELTA * nudged_load, abs=1e-9
    )
    # And the bound is built on that value: an exact, complete sweep's bound is the priced-on
    # duals' ``b^T y`` plus every positive reduced cost (own duals, both rules, nudged or not).
    exact = [r for r in priced_rounds if r["pricing_exact"] and r["pricing_search_complete"]]
    assert {r["dual_selection"] for r in exact} == {"lp", "min_price", "min_norm"}
    for r in exact:
        assert r["raw_upper_bound"] == pytest.approx(r["dual_objective"] + r["rc_sum"], abs=1e-9)
    assert sorted(column.delay_s for column in highs.columns.values()) == pytest.approx(
        sorted(column.delay_s for column in gurobi.columns.values())
    )
    assert highs.stats["denied_flight_ids"] == gurobi.stats["denied_flight_ids"] == ()
    _assert_claim_feasible(highs.columns)
    _assert_claim_feasible(gurobi.columns)
    _assert_files_cleanly(requests, highs.columns, cfg)
    _assert_files_cleanly(requests, gurobi.columns, cfg)


def test_final_ip_time_limit_without_native_incumbent_keeps_heuristic(monkeypatch):
    """A native timeout cannot discard the RMP's feasible incumbent."""

    master = RestrictedMaster((1, 2), RowIndex(), _params())
    heuristic = {
        flight_id: _synthetic_column(
            flight_id,
            float(flight_id),
            frozenset({RowKey.cell((flight_id, 0), 0, 0)}),
        )
        for flight_id in (1, 2)
    }
    for column in heuristic.values():
        master.add_column(column)
    master.set_heuristic(heuristic)
    monkeypatch.setattr(
        master.backend,
        "solve_ip",
        lambda warm_start: BackendIpResult(
            0.0,
            np.zeros(len(master.columns), dtype=float),
            math.inf,
            "time_limit_no_incumbent",
            False,
        ),
    )

    selected = master.solve_ip()

    assert selected == heuristic
    assert master.last_ip_status == "time_limit_no_incumbent"
    assert master.last_ip_objective == pytest.approx(master.objective_of(heuristic))
    assert master.last_ip_bound == math.inf


def test_incomplete_pricing_sweep_never_publishes_a_global_bound(monkeypatch):
    """A mid-sweep deadline may add columns, but cannot certify missing RCs."""

    cfg = _cfg(max_ground_delay_s=32.0)
    requests = [
        _request(1, (-4, 0), (4, 0), cfg),
        _request(2, (0, -4), (0, 4), cfg),
    ]
    calls: list[int] = []

    def timeout_on_second(graph, duals, pi_f, solve_cfg, params, **kwargs):
        del duals, pi_f, kwargs
        calls.append(graph.request.flight_id)
        if len(calls) == 2:
            raise PricingTimeout("test deadline")
        column = seed_column(graph, solve_cfg)
        return params.M - column.delay_s, column

    # The sweep moved into `pricing_pool`, so that is where the seam is now.  Patching
    # `solver_module.price_flight` would silently do nothing -- the solve would run to
    # completion and the test would assert against a sweep that never timed out.  The
    # contract under test is unchanged: an incomplete sweep publishes no global bound.
    monkeypatch.setattr(pricing_pool_module, "price_flight", timeout_on_second)
    monkeypatch.setattr(
        solver_module,
        "_greedy_feasible_selection",
        lambda *args, **kwargs: ({}, True),
    )

    result = ColGenSolver().solve(
        requests,
        cfg,
        (),
        _params(max_iterations=3, lp_gap=0.0, ip_gap=0.0),
    )

    assert result.stats["termination_reason"] == "time_limit"
    assert result.stats["pricing_flights_completed"] == 1
    assert result.stats["pricing_sweeps_completed"] == 0
    assert result.stats["pricing_timeout_flight_id"] == calls[-1]
    assert result.stats["upper_bounds"] == ()
    assert math.isinf(result.stats["upper_bound"])
    assert result.stats["denied_flight_ids"] == ()
    _assert_claim_feasible(result.columns)


def test_ip_deadline_stops_lazy_separation_and_keeps_heuristic(monkeypatch):
    shared = RowKey.cell((0, 0), 0, 0)
    master = RestrictedMaster((1, 2), RowIndex(), _params())
    shared_columns = {
        flight_id: _synthetic_column(flight_id, 0.0, frozenset({shared}))
        for flight_id in (1, 2)
    }
    heuristic = {
        flight_id: _synthetic_column(
            flight_id,
            4.0,
            frozenset({RowKey.cell((flight_id, 1), 0, 0)}),
            departure_step=1,
        )
        for flight_id in (1, 2)
    }
    for flight_id in (1, 2):
        master.add_column(shared_columns[flight_id])
        master.add_column(heuristic[flight_id])
    master.set_heuristic(heuristic)
    calls = []

    def overloaded_ip(_warm_start):
        calls.append(master.backend.time_limit_s)
        return BackendIpResult(
            2 * master.params.M,
            np.array([1.0, 0.0, 1.0, 0.0]),
            2 * master.params.M,
            "optimal",
            True,
        )

    monkeypatch.setattr(master.backend, "solve_ip", overloaded_ip)
    # Four ticks, and the first two are the setup timer: `solve_ip` now brackets eager
    # materialization to report `last_ip_setup_s` separately from the solve.  Both read 0.0
    # here (nothing is materialized under `eager=False`), so setup is 0 s and the two the
    # separation loop consumes are unchanged -- 0.0 leaves the full 1.0 s deadline for the
    # backend call, 2.0 is past it and returns the heuristic.
    clock = iter((0.0, 0.0, 0.0, 2.0))
    monkeypatch.setattr(master_module.time, "monotonic", lambda: next(clock))

    # `eager=False` on purpose: this fixture is about the LAZY separation path, and the
    # shared row is bindable (two flights claim it), so the eager pass would materialize it
    # up front and the mock's violating solution would then be a backend contract breach
    # rather than a separation round.
    selected = master.solve_ip(deadline=1.0, eager=False)

    assert selected == heuristic
    assert calls == [pytest.approx(1.0)]
    assert master.backend.time_limit_s == master.params.time_limit_s
    assert shared in master.materialized_rows
    assert master.last_ip_status == "time_limit_separation"
    assert master.last_ip_bound == math.inf


def test_preprocessing_deadline_returns_search_exhausted_without_building_graphs(monkeypatch):
    cfg = _cfg()
    request = _request(1, (-2, 0), (2, 0), cfg)
    clock = iter((0.0, 2.0, 2.0, 2.0, 2.0))
    monkeypatch.setattr(solver_module.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(
        solver_module,
        "build_flight_graph",
        lambda *_args, **_kwargs: pytest.fail("expired solve must not build another graph"),
    )

    result = ColGenSolver().solve(
        [request],
        cfg,
        (),
        _params(time_limit_s=1.0),
    )

    assert result.columns == {}
    assert result.stats["termination_reason"] == "time_limit"
    assert result.stats["search_exhausted_flight_ids"] == (request.flight_id,)
    assert result.stats["budget_denied_flight_ids"] == ()


def test_seeding_timeout_reports_partial_master_progress(monkeypatch):
    cfg = _cfg()
    requests = [
        _request(1, (-4, -4), (4, -4), cfg),
        _request(2, (-4, 4), (4, 4), cfg),
    ]
    original_seed = solver_module.seed_column
    calls = 0

    def timeout_on_second(graph, solve_cfg, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise PricingTimeout("test seeding timeout")
        return original_seed(graph, solve_cfg, **kwargs)

    monkeypatch.setattr(solver_module, "seed_column", timeout_on_second)

    # ladder off: this test counts the partial seed prefix a timeout leaves behind,
    # and the ladder would add seed_ladder_steps columns per seeded flight on top.
    result = ColGenSolver().solve(requests, cfg, (), _params(seed_ladder_steps=0))

    assert result.columns == {}
    assert result.stats["backend"] == "highs"
    assert result.stats["preprocessing_stage"] == "seeding"
    assert result.stats["graphs_built"] == 2
    assert result.stats["seed_flights_processed"] == 1
    assert result.stats["seeds_completed"] == 1
    assert result.stats["initial_seed_columns"] == 1
    assert result.stats["n_columns"] == 1
    assert result.stats["time_to_master_s"] > 0.0


def test_nonoptimal_final_ip_cannot_certify_a_budget_denial(monkeypatch):
    cfg = _cfg(max_ground_delay_s=32.0)
    requests = [
        _request(1, (-4, 0), (4, 0), cfg),
        _request(2, (0, -4), (0, 4), cfg),
    ]
    monkeypatch.setattr(
        solver_module,
        "_initial_feasible_selection",
        lambda *args, **kwargs: {},
    )
    monkeypatch.setattr(
        solver_module,
        "_greedy_feasible_selection",
        lambda *args, **kwargs: ({}, True),
    )
    # BOTH seams, because there are now two.  The sweep calls
    # `pricing_pool.price_flight`; the final repair pass still calls the solver's own
    # binding (solver.py:1293).  This test needs pricing to yield no column ANYWHERE --
    # stub only the sweep and repair quietly recovers the flight, erasing the denial the
    # assertions are about.
    for module in (pricing_pool_module, solver_module):
        monkeypatch.setattr(module, "price_flight", lambda *args, **kwargs: (1.0, None))

    def partial_ip(master, *args, **kwargs):
        del args, kwargs
        column = next(column for column in master.columns if column.flight_id == 1)
        master.last_ip_objective = master.objective_of((column,))
        master.last_ip_bound = math.inf
        master.last_ip_status = "status_1"
        master.last_ip_optimal = False
        return {1: column}

    monkeypatch.setattr(RestrictedMaster, "solve_ip", partial_ip)

    result = ColGenSolver().solve(
        requests,
        cfg,
        (),
        # ladder off: this test needs the final MILP to actually run.
        _params(lp_gap=0.0, ip_gap=0.0, seed_ladder_steps=0),
    )

    # The partition is the contract: an unproven IP cannot certify that a missing flight
    # is physically impossible, so every denial here is a compute-cap artifact.
    assert result.stats["ip_status"] == "status_1"
    assert len(result.stats["denied_flight_ids"]) == 1
    assert result.stats["budget_denied_flight_ids"] == ()
    assert result.stats["search_exhausted_flight_ids"] == result.stats["denied_flight_ids"]
    # ...but the REASON is its own fact. This run did not exhaust its wall clock, and
    # reporting "time_limit" sent a reader to --colgen-time-limit, which cannot fix it.
    assert result.stats["termination_reason"] == "ip_not_proven"


def test_every_exit_reports_the_same_stats_keys():
    """A caller reads stats by name, so an exit that omits a key logs "unknown" instead.

    ``run_batch`` reads five gap/timing keys for its summary lines, and the exits that
    lack them are exactly the ones worth reading -- a pre-master timeout is where you most
    want ``pricing_wall_s``. Pinning the key SET (not the values, which legitimately
    differ) is what stops the three dicts drifting apart again.
    """

    cfg = _cfg(max_ground_delay_s=32.0)
    params = _params()

    full = ColGenSolver().solve([_request(1, (-4, 0), (4, 0), cfg)], cfg, (), params)
    empty = ColGenSolver().solve([], cfg, (), params)
    # time_limit_s below the first stage boundary returns through _pre_master_timeout_result
    timed_out = ColGenSolver().solve(
        [_request(1, (-4, 0), (4, 0), cfg)], cfg, (), _params(time_limit_s=1e-6)
    )

    assert timed_out.stats["termination_reason"] == "time_limit"
    assert set(empty.stats) == set(full.stats)
    assert set(timed_out.stats) == set(full.stats)


@pytest.mark.parametrize("collecting", [True, False])
@pytest.mark.parametrize("initial_routes", ["nominal", "astar"])
def test_solve_freezes_its_heap_for_the_loop_and_restores_gc_on_every_exit(
    collecting, initial_routes, monkeypatch
):
    """The collector is process state that ``solve`` borrows; one process calls it many times.

    Setup (graph building) runs with collection off; inside the loop setup's heap is frozen
    and collection follows the caller's setting, and garbage from before the solve is not
    frozen with it (a process that solves repeatedly would otherwise carry every earlier
    solve's cycles). Every exit -- a return, a raise out of the loop, a pre-master timeout,
    no requests -- leaves nothing frozen and the setting as it was.
    """

    class Stop(Exception):
        pass

    def stop(_state):
        raise Stop

    build = solver_module.build_flight_graph
    in_setup: list[bool] = []

    def spy_build(*args, **kwargs):
        in_setup.append(gc.isenabled())
        return build(*args, **kwargs)

    monkeypatch.setattr(solver_module, "build_flight_graph", spy_build)
    from freespace_sim import sim
    original_run = sim.run
    source_ledgers = []

    def observe_source(*args, **kwargs):
        result = original_run(*args, **kwargs)
        source_ledgers.append(weakref.ref(result.ledger))
        return result

    monkeypatch.setattr(sim, "run", observe_source)
    cfg = _cfg(max_ground_delay_s=32.0)
    requests = [_request(1, (-4, 0), (4, 0), cfg)]
    params = _params(initial_routes=initial_routes)
    in_loop: list[tuple[bool, bool, bool]] = []
    was_collecting = gc.isenabled()
    (gc.enable if collecting else gc.disable)()
    # Nonzero on CPython 3.12 before anything runs, so "frozen" means "more than this".
    frozen_on_entry = gc.get_freeze_count()

    class Cycle:
        pass

    garbage = Cycle()
    garbage.self = garbage
    garbage_alive = weakref.ref(garbage)
    del garbage

    def restored() -> bool:
        return gc.get_freeze_count() <= frozen_on_entry and gc.isenabled() == collecting

    try:
        ColGenSolver().solve(
            requests, cfg, (), params,
            on_iteration=lambda _s: in_loop.append(
                (gc.get_freeze_count() > frozen_on_entry, gc.isenabled(),
                 garbage_alive() is None and all(ref() is None for ref in source_ledgers))
            ),
        )
        assert len(source_ledgers) == (1 if initial_routes == "astar" else 0)
        assert in_setup == [False]
        assert in_loop and set(in_loop) == {(True, collecting, True)}
        assert restored()
        with pytest.raises(Stop):
            ColGenSolver().solve(requests, cfg, (), params, on_iteration=stop)
        assert restored()
        ColGenSolver().solve(requests, cfg, (), replace(params, time_limit_s=1e-6))
        assert restored()
        ColGenSolver().solve([], cfg, (), params)
        assert restored()

        if initial_routes == "nominal":
            from freespace_sim.planner.colgen import zeta_solver
            from freespace_sim.planner.colgen.zeta import ZetaOptions

            z_build = zeta_solver.build_flight_graph
            z_select = zeta_solver._select_pricing_duals
            z_setup: list[bool] = []
            z_loop: list[tuple[bool, bool, bool]] = []
            z_garbage = Cycle()
            z_garbage.self = z_garbage
            z_garbage_alive = weakref.ref(z_garbage)
            del z_garbage

            def z_spy_build(*args, **kwargs):
                z_setup.append(gc.isenabled())
                return z_build(*args, **kwargs)

            raise_in_z_loop = [False]

            def z_spy_select(*args, **kwargs):
                z_loop.append((
                    gc.get_freeze_count() > frozen_on_entry,
                    gc.isenabled(),
                    z_garbage_alive() is None,
                ))
                if raise_in_z_loop[0]:
                    raise Stop
                return z_select(*args, **kwargs)

            monkeypatch.setattr(zeta_solver, "build_flight_graph", z_spy_build)
            monkeypatch.setattr(zeta_solver, "_select_pricing_duals", z_spy_select)
            z_params = replace(params, n_pricing_workers=1, seed_ladder_steps=1)
            z_opts = ZetaOptions(leg_cache=False, persistent_timing_cache=False)
            zeta_solver.solve_zeta(requests, cfg, (), z_params, options=z_opts)
            assert z_setup == [False]
            assert z_loop and set(z_loop) == {(True, collecting, True)}
            assert restored()
            raise_in_z_loop[0] = True
            with pytest.raises(Stop):
                zeta_solver.solve_zeta(requests, cfg, (), z_params, options=z_opts)
            assert restored()
            raise_in_z_loop[0] = False
            zeta_solver.solve_zeta(requests, cfg, (), replace(z_params, time_limit_s=1e-6), options=z_opts)
            assert restored()
            zeta_solver.solve_zeta([], cfg, (), z_params, options=z_opts)
            assert restored()
    finally:
        (gc.enable if was_collecting else gc.disable)()


def test_the_objective_stat_says_which_currency_it_is_in():
    """``objective`` is NOT seconds under every objective, so it has to name itself.

    ``Column.delay_s`` carries whatever the cost model priced in, so at
    ``objective="total_cost"`` the reported value is weighted cost units. A sweep that
    compared the two objectives on one un-named number would be comparing seconds against
    3x-weighted cost and calling the difference a result.

    The fixture is the detour instance, because it is the one whose optimum spends its
    delay in the AIR -- and air is the term the two objectives disagree about (ground is
    the numeraire at 1.0 in both).
    """

    cfg = _cfg(flight_levels_m=(30.0,), max_ground_delay_s=20.0)
    requests = [
        _request(1, (-2, -5), (-2, -11), cfg),
        _request(2, (-8, -4), (0, -4), cfg),
    ]
    shared = {"max_air_overrun_hops": 1, "gap_metric": "cost"}

    delay = ColGenSolver().solve(requests, cfg, (), _params(objective="total_delay", **shared))
    cost = ColGenSolver().solve(requests, cfg, (), _params(objective="total_cost", **shared))

    assert delay.stats["objective_name"] == "total_delay"
    assert cost.stats["objective_name"] == "total_cost"
    # Both objectives select one extra horizontal hop on this instance.
    assert delay.stats["objective"] == pytest.approx(cfg.dt_s, abs=1e-8)
    assert cost.stats["objective"] == pytest.approx(cfg.cost_air_lateral_per_s * cfg.dt_s, abs=1e-8)


def test_the_air_time_ceiling_forbids_the_loop_the_ellipse_allows():
    """The cap's whole purpose: bound circling inside an ellipse that permits it.

    Same instance as `test_pricing_allows_wide_loops_but_no_tight_revisits`, which lifts the
    ceiling and gets a 6-hop loop for a 2-hop flight. Given one hop of room the loop is
    unreachable and pricing returns the direct route -- paying the duals it would otherwise
    have detoured around. Suboptimal by construction.

    Both arms share ONE graph, so the corridor is identical by reference and only the budget
    moves. That is stronger than a two-graph form: with one knob sizing both, two
    `build_flight_graph` calls at different budgets would differ in corridor too, and the
    comparison would no longer isolate the ceiling.
    """

    cfg = _cfg(max_ground_delay_s=16.0)
    duals = {RowKey.cell((3, 0), 0, 9): 100.0, RowKey.cell((-1, 0), 0, 12): 100.0}
    request = _request(3, (0, 0), (2, 0), cfg)

    params = _params(max_air_overrun_hops=2)
    base_graph = build_flight_graph(request, cfg, (), params)
    assert base_graph.shortest_hops == 2

    capped_graph = with_air_hops(base_graph, 3)
    assert capped_graph.max_air_hops == 3
    capped_rc, capped = price_flight(capped_graph, duals, 0.0, cfg, params)

    free_graph = with_air_hops(base_graph, base_graph.shortest_hops + 64)
    assert free_graph.corridor_cells is capped_graph.corridor_cells
    free_rc, free = price_flight(free_graph, duals, 0.0, cfg, params)

    assert capped is not None and free is not None
    assert len(capped.cell_path) - 1 <= capped_graph.max_air_hops
    assert len(free.cell_path) - 1 > capped_graph.max_air_hops, "the fixture must need a loop"
    # The ceiling costs reduced cost -- it rules out the column the duals made best.
    assert capped_rc < free_rc


def test_the_air_time_ceiling_is_a_flat_budget_not_a_fraction_of_the_flight():
    """Every flight gets the same room, and the search honours it at every length.

    This is the point of an absolute budget over a fractional one. A fraction gives a short
    flight almost nothing -- 10% of 2 hops is one -- while a long flight gets several, so it
    is tightest exactly where the absolute room is smallest. A flat budget gives a 2-hop and
    a 16-hop flight the same six hops to route around a busy cell.

    The arithmetic half of that is `build_flight_graph`'s to get right, and asserting it alone
    would pass against a build that computes `max_air_hops` and never enforces it. So the
    second half prices both a short and a longer flight against duals expensive enough to buy
    a detour, and checks the budget is both SPENDABLE (the generous ceiling reaches routes the
    tight one forbids, or the tight one proves nothing) and RESPECTED at either length.
    """

    cfg = _cfg()
    for origin, dest, shortest in (((0, 0), (2, 0), 2), ((-8, 0), (8, 0), 16)):
        for overrun in (0, 3, 6, 9):
            graph = build_flight_graph(
                _request(1, origin, dest, cfg), cfg, (),
                _params(max_air_overrun_hops=overrun),
            )
            assert graph.shortest_hops == shortest
            # The room is this integer for both flights; a fraction would have scaled it.
            assert graph.max_air_hops - graph.shortest_hops == overrun

    with pytest.raises(ValueError, match="max_air_overrun_hops"):
        ColGenParams(max_air_overrun_hops=-1)
    with pytest.raises(TypeError, match="max_air_overrun_hops"):
        ColGenParams(max_air_overrun_hops=1.5)

    # The ceiling implies the ellipse -- this is the proof the single knob rests on, and the
    # reason `params.py` can say the corridor follows from the budget. A path through `c` costs
    # at least d(o,c) + d(c,d) hops, so a route within `shortest + budget` can only touch cells
    # inside the ellipse of radius `budget`, however wide the corridor is.
    #
    # The corridor is deliberately held at 3 while the budget moves to 1, so the containment is
    # strictly TIGHTER than anything `build_flight_graph` enforces: it is a claim about the
    # SEARCH, not the graph. Sizing both from one knob would make it vacuous -- the graph would
    # already forbid every cell the assertion checks for -- so the budget is overridden at the
    # graph level, which is the only place the two are still separate.
    priced_cfg = _cfg(max_ground_delay_s=16.0)
    corridor = 3
    rng = np.random.default_rng(5)
    eccentric = False
    for origin, dest in (((0, 0), (2, 0)), ((-2, 0), (3, 0))):
        request = _request(2, origin, dest, priced_cfg)
        params = _params(max_air_overrun_hops=corridor)
        wide = build_flight_graph(request, priced_cfg, (), params)
        for overrun in (1, 6):
            graph = with_air_hops(wide, wide.shortest_hops + overrun)
            assert graph.shortest_hops == hg.hex_distance(origin, dest)
            assert graph.corridor_cells is wide.corridor_cells, "the corridor must stay wide"
            cells = sorted(graph.corridor_cells)
            lo = graph.min_step
            for _ in range(6):
                # Duals only bite over the steps a route actually occupies, and the horizon is
                # far wider than that (it has to cover the latest legal departure), so sampling
                # across all of `max_step` would mostly wall cells no route ever meets.
                duals = {
                    RowKey.cell(
                        cells[int(rng.integers(len(cells)))],
                        0,
                        int(rng.integers(lo, lo + 2 * graph.shortest_hops + 8)),
                    ): float(rng.uniform(40.0, 150.0))
                    for _ in range(6)
                }
                _, column = price_flight(graph, duals, 0.0, priced_cfg, params)
                assert column is not None
                assert len(column.cell_path) - 1 <= graph.max_air_hops
                for cell in column.cell_path:
                    off_line = (
                        hg.hex_distance(origin, cell)
                        + hg.hex_distance(cell, dest)
                        - graph.shortest_hops
                    )
                    assert off_line <= overrun, (
                        f"{cell} is outside the ellipse the hop budget implies"
                    )
                    eccentric |= off_line > 0
    # Containment is trivially true of a geodesic, so a fixture that stopped producing detours
    # would leave the loop above asserting nothing. At the seed above the `overrun=1` arm of
    # the 5-hop flight binds exactly -- eccentricity 1 against a budget of 1, at the hop cap.
    assert eccentric, "no priced column left the geodesic; the containment check is vacuous"


def test_warm_start_planner_defaults_off_and_validates_its_name():
    """An unknown name must fail loudly, not degrade into an unseeded run.

    A silent no-op warm start is invisible in the output: the run looks like an ordinary
    unseeded solve, so the seeded and unseeded arms of an experiment become impossible to
    tell apart afterwards.  Off by default because turning it on changes what "colgen" means.
    """

    assert ColGenParams().max_eager_ip_rows is None
    assert ColGenParams(max_eager_ip_rows=0).max_eager_ip_rows == 0
    with pytest.raises(ValueError, match="max_eager_ip_rows must be non-negative"):
        ColGenParams(max_eager_ip_rows=-1)
    with pytest.raises(TypeError, match="max_eager_ip_rows must be an integer or None"):
        ColGenParams(max_eager_ip_rows=1.5)

    assert ColGenParams().warm_start_planner is None
    assert ColGenParams(warm_start_planner="astar").warm_start_planner == "astar"
    with pytest.raises(ValueError, match="warm_start_planner must be None or one of"):
        ColGenParams(warm_start_planner="milp")
    with pytest.raises(TypeError, match="warm_start_planner must be a string or None"):
        ColGenParams(warm_start_planner=5)


def test_an_unseeded_batch_builds_no_warm_start():
    """The default path must not run a second planner behind the caller's back."""

    from freespace_sim.planner.colgen import batch as batch_module

    cfg = _cfg(max_ground_delay_s=32.0)
    requests = [_request(1, (-4, 0), (4, 0), cfg)]
    assert batch_module._build_warm_start(requests, cfg, (), _params()) is None


def test_the_warm_start_plans_against_the_batch_s_walls_not_its_own(monkeypatch):
    """The seeding planner must fly the airspace colgen is solving, wall for wall.

    ``sim.run`` derives the walled-hub set two ways and they are NOT the same set: from a
    demand model it is every PLACED hub, from a bare request list only the hubs some flight
    touches.  `_build_warm_start` re-runs the batch's flights as a bare request list, so a
    hub drawing no flight this horizon is SOLID for the colgen solve and OPEN for the A*
    pass seeding it -- A* then routes through walls colgen enforces, and the columns carrying
    them are rejected in translation and booked as drops.

    Asserted on what reaches ``sim.run`` rather than on a routing outcome, because the
    divergence needs a zero-flight hub to be observable and building one here would test
    the fixture instead of the plumbing.
    """

    from freespace_sim.planner.colgen import batch as batch_module

    cfg = _cfg(max_ground_delay_s=32.0)
    requests = [_request(1, (-4, 0), (4, 0), cfg)]
    # A hub NO request touches -- exactly the case the two derivations disagree about.
    unused_hub = (_point((6, 6), cfg), Terminal("unused-hub", 1, radius=90.0))

    import freespace_sim.sim as sim_module

    class _StopAfterCapture(Exception):
        """Ends the sub-run once its arguments are captured; planning them proves nothing."""

    seen: dict = {}

    def spy(_cfg, **kwargs):
        seen.update(kwargs)
        raise _StopAfterCapture

    monkeypatch.setattr(sim_module, "run", spy)
    with pytest.raises(_StopAfterCapture):
        batch_module._build_warm_start(
            requests, cfg, (unused_hub,), _params(warm_start_planner="astar")
        )

    assert "static_terminals" in seen, (
        "the warm start must hand its walls over, not let sim.run re-derive them"
    )
    assert [term.id for _center, term in seen["static_terminals"]] == ["unused-hub"], (
        "a hub no request touches is still a wall the batch is solved against"
    )


def test_warm_start_translation_rejects_a_route_it_cannot_express():
    """Inexpressible routes are refused with a reason, never approximated.

    A column claiming cells the aircraft does not fly is worse than no column at all, so
    `intent_to_column` returns a reason rather than a best effort.  The air hold is the
    load-bearing case: a centreline that dwells produces a non-neighbour hop between
    sampled points, and nothing in the column model represents it.
    """

    from freespace_sim.planner.colgen.warm_start import intent_to_column

    cfg = _cfg(max_ground_delay_s=32.0)
    request = _request(1, (-4, 0), (4, 0), cfg)

    class _Stub:
        def __init__(self, centerline):
            self.centerline = centerline
            self.request = request
            self.ground_delay_s = 0.0

    graph = object()
    column, why = intent_to_column(_Stub(((np.array([0.0, 0.0, 0.0]), 0.0),)), graph, cfg)
    assert column is None and why == "degenerate path"


def test_warm_start_round_trips_a_column_through_an_intent():
    """`intent_to_column` must recover the route a column already describes.

    The translation is the load-bearing half of the warm start and it had no positive test:
    every existing case asserts a REJECTION.  Round-tripping a real seed column through
    `column_to_intent` and back pins the rasterisation, the departure-step recovery and the
    endpoint lane indices against the very geometry the master will re-canonicalise.
    """

    from freespace_sim.planner.colgen.pricing import seed_column
    from freespace_sim.planner.colgen.warm_start import intent_to_column

    cfg = _cfg(max_ground_delay_s=64.0)
    params = _params()
    model = cost_model(cfg, params)
    request = _request(1, (-3, 0), (3, 0), cfg)
    graph = build_flight_graph(request, cfg, (), params)

    original = seed_column(graph, cfg, model=model)
    rebuilt, why = intent_to_column(
        column_to_intent(original, request, cfg), graph, cfg, model
    )

    assert rebuilt is not None, f"a seed column must round-trip, got {why!r}"
    assert rebuilt.cell_path == original.cell_path
    assert rebuilt.departure_step == original.departure_step
    # `delay_s` is the master's objective coefficient, and a warm-start column that carried
    # 0.0 would be free to the LP -- the failure the module docstring calls out by name.
    assert rebuilt.delay_s == pytest.approx(original.delay_s)


def test_warm_start_repair_holds_the_later_flight_rather_than_dropping_it():
    """Two CROSSING flights: FCFS keeps the first, the second is held, both survive.

    Crossing, not co-located -- the distinction is the whole subject of
    `test_warm_start_max_shift_is_below_the_shared_origin_threshold` and the two cases fall
    on opposite sides of the shipped ``max_shift``.  A crossing pair contends only around
    the intersection and separates in 4 steps; a shared origin needs 13 and is dropped.

    Snapping continuous departures onto ``dt`` is what makes translation insufficient on its
    own -- two flights the ledger cleared a couple of seconds apart round to the same step
    and collide on a cap-1 cell row that never existed in the source schedule.  `build`
    walks flight-id order (the priority the source planner itself used) and shifts the loser
    later until its claims fit, so a collision costs a hold rather than a flight.
    """

    from freespace_sim.planner.colgen import warm_start as warm_start_module
    from freespace_sim.planner.colgen.pricing import seed_column

    cfg = _cfg(max_ground_delay_s=64.0)
    params = _params()
    model = cost_model(cfg, params)
    # Crossing paths departing together: they contend only around the centre cell, so 4
    # steps of hold separate them and that is the shape the default `max_shift=8` repairs.
    # A shared ORIGIN needs 13 and an identical path 15, both outside the default — see
    # `test_warm_start_max_shift_is_below_the_shared_origin_threshold`.
    requests = [
        _request(1, (-3, 0), (3, 0), cfg),
        _request(2, (0, -3), (0, 3), cfg),
    ]
    graphs = {r.flight_id: build_flight_graph(r, cfg, (), params) for r in requests}
    accepted = {
        r.flight_id: column_to_intent(seed_column(graphs[r.flight_id], cfg, model=model), r, cfg)
        for r in requests
    }

    seed_columns, stats = warm_start_module.build(accepted, graphs, cfg, model, RowIndex())

    assert set(seed_columns) == {1, 2}, "a collision must cost a hold, not a flight"
    assert stats["placed"] == 2
    assert stats["rows over cap"] == 0, "the repaired set is what makes it an incumbent"
    # FCFS: the lower flight id keeps its slot and the later one yields.
    assert seed_columns[1][0].departure_step < seed_columns[2][0].departure_step
    # EXACTLY 4, not merely "some hold".  `>= 1` would let this drift toward the shipped
    # `max_shift` of 8 unnoticed, and how much headroom the default has over the conflict it
    # is meant to repair is the number the threshold test is about.
    assert stats["total held steps"] == 4
    assert stats["placed after a hold"] == 1

    # And the repaired set is jointly feasible in the master's own terms, which is the
    # property `solve` checks before adopting it as an incumbent.
    master = RestrictedMaster((1, 2), RowIndex(), params)
    for columns in seed_columns.values():
        for column in columns:
            master.add_column(column)
    assert master.is_claim_feasible({fid: cols[0] for fid, cols in seed_columns.items()})


def test_warm_start_drops_a_flight_it_cannot_place_within_max_shift():
    """An unplaceable flight is dropped and counted, never forced into a violation.

    `max_shift=0` offers each flight exactly ONE departure -- its own translated one -- so
    the repair loop has nothing to search and the second flight has nowhere to go.  It must
    fall out of the seed set with `dropped (no feasible shift)` recorded;
    `complete_selection` then re-picks it around the survivors, which is only correct if it
    was genuinely omitted rather than silently overlaid.

    Note the flight is NOT out of legal ground delay here -- `max_ground_delay_s=64.0`
    leaves the graph's departure window wide open.  `max_shift` bounds the SEARCH, and this
    is the case that separates the two bounds.
    """

    from freespace_sim.planner.colgen import warm_start as warm_start_module
    from freespace_sim.planner.colgen.pricing import seed_column

    cfg = _cfg(max_ground_delay_s=64.0)
    params = _params()
    model = cost_model(cfg, params)
    requests = [_request(flight_id, (-3, 0), (3, 0), cfg) for flight_id in (1, 2)]
    graphs = {r.flight_id: build_flight_graph(r, cfg, (), params) for r in requests}
    accepted = {
        r.flight_id: column_to_intent(seed_column(graphs[r.flight_id], cfg, model=model), r, cfg)
        for r in requests
    }

    seed_columns, stats = warm_start_module.build(
        accepted, graphs, cfg, model, RowIndex(), max_shift=0
    )

    assert set(seed_columns) == {1}, "flight 2 has no shift available and must be dropped"
    assert stats["placed"] == 1
    assert stats["dropped (no feasible shift)"] == 1
    assert stats["rows over cap"] == 0


def test_warm_start_max_shift_is_below_the_shared_origin_threshold():
    """``max_shift=8`` cannot separate two flights that share an origin.  The threshold is 13.

    Both numbers are SEARCH DEPTHS in ``cfg.dt_s`` steps -- not seconds, and not a delay
    cap.  ``max_shift=8`` means the loop offers NINE departures (the translated one plus
    eight successive steps), which at the 4 s timestep here is 32 s of hold to choose from,
    and the pair needs 52.  16 is asserted below rather than 13 only because it is a round
    number safely past the threshold; 13 is where it actually flips.

    The legal ground-delay bound is deliberately not what binds: ``max_ground_delay_s=600.0``
    leaves the departure window far wider than any shift tried, so this measures the search
    and nothing else.  That separation is the whole point -- raising ``max_shift`` buys more
    SEARCH, not more legal delay, and the two are easy to conflate.

    A column's claims span roughly twenty steps of corridor, so two flights leaving the SAME
    cell stay in contact until one clears most of that span, whereas a crossing pair shares
    only the cells near the intersection.  Hub-and-spoke scenarios are made of shared
    origins, so the shipped 8 is expected to drop flights exactly where the warm start
    matters most.

    Pinned because the constant is hardcoded in `build`'s signature, is never overridden by
    `batch._build_warm_start`, and is not reachable from `ColGenParams` or the CLI -- so the
    only record of what it buys is here.  A dropped flight is not lost --
    `complete_selection` re-picks it around the survivors -- so this is a warm-start QUALITY
    bound, not a correctness bug.  Raise the number here if a run's warm-start log line
    starts reporting a large `dropped (no feasible shift)` count.
    """

    from freespace_sim.planner.colgen import warm_start as warm_start_module
    from freespace_sim.planner.colgen.pricing import seed_column

    # A departure window far wider than any shift tried, so `max_shift` is the only bound.
    cfg = _cfg(max_ground_delay_s=600.0)
    params = _params()
    model = cost_model(cfg, params)
    requests = [
        _request(1, (-3, 0), (3, 0), cfg),
        _request(2, (-3, 0), (0, 3), cfg),      # same origin, different destination
    ]
    graphs = {r.flight_id: build_flight_graph(r, cfg, (), params) for r in requests}
    accepted = {
        r.flight_id: column_to_intent(seed_column(graphs[r.flight_id], cfg, model=model), r, cfg)
        for r in requests
    }

    at_default, stats = warm_start_module.build(
        accepted, graphs, cfg, model, RowIndex(), max_shift=8
    )
    assert set(at_default) == {1}, "the shipped max_shift is expected to drop the second"
    assert stats["dropped (no feasible shift)"] == 1

    at_sixteen, stats = warm_start_module.build(
        accepted, graphs, cfg, model, RowIndex(), max_shift=16
    )
    assert set(at_sixteen) == {1, 2}, "sixteen steps is enough to clear a shared origin"
    assert stats["rows over cap"] == 0


def test_restricted_master_add_columns_matches_sequential_add_column() -> None:
    """Batch add_columns matches sequential add_column on indices, rows, warm starts, LP, and IP."""
    r1 = RowKey.cell(0, 1, 0, 1)
    r2 = RowKey.cell(0, 2, 0, 1)
    r_term = RowKey.term("hub", 3)
    rows_seq = RowIndex({"hub": 1})
    rows_bat = RowIndex({"hub": 1})
    params = _params(solver="highs", M=1000.0)
    m_seq = RestrictedMaster((1, 2), rows_seq, params)
    m_bat = RestrictedMaster((1, 2), rows_bat, params)

    s1 = _synthetic_column(1, 1.0, frozenset({r1}))
    c1_alt = _synthetic_column(1, 5.0, frozenset({r_term}), departure_step=1)
    c2_blk = _synthetic_column(2, 1.0, frozenset({r1, r2}))
    c2_alt = _synthetic_column(2, 4.0, frozenset({r2}), departure_step=2)

    assert [m_seq.add_column(s1)] == m_bat.add_columns((s1,))
    m_seq.materialize_rows((r1, r2))
    m_bat.materialize_rows((r1, r2))
    m_seq.set_heuristic({1: s1})
    m_bat.set_heuristic({1: s1})

    batch = (c2_blk, c1_alt, s1, c2_alt)
    idx_seq = [m_seq.add_column(c) for c in batch]
    idx_bat = m_bat.add_columns(batch)
    assert idx_bat == idx_seq
    assert m_bat.columns == m_seq.columns
    assert m_bat.bindable_rows == m_seq.bindable_rows
    assert m_bat.materialized_rows == m_seq.materialized_rows
    assert np.array_equal(m_bat._warm_start, m_seq._warm_start)

    lp_seq, duals_seq, x_seq = m_seq.solve_lp()
    lp_bat, duals_bat, x_bat = m_bat.solve_lp()
    assert lp_bat == pytest.approx(lp_seq)
    assert duals_bat == duals_seq
    assert np.allclose(x_bat, x_seq)
    assert m_bat.solve_ip() == m_seq.solve_ip()


@pytest.mark.parametrize("solver_name", ["highs", "gurobi"])
def test_restricted_master_multi_capacity_cell_rows_and_bindability(solver_name: str) -> None:
    """Multi-capacity cell rows preserve cap=3 through fast-path, bindability, LP, IP, and rounding."""
    if solver_name == "gurobi":
        pytest.importorskip("gurobipy")
    rows = RowIndex({"hub": 4}, cell_capacity=3, ground_pad_capacity=1)
    shared_cell = RowKey.cell(0, 0, 0, 5)
    fixed_cell = RowKey.cell(1, 0, 0, 5)
    pad_row = RowKey.cell(0, 0, -1, 5)
    master = RestrictedMaster(
        (1, 2, 3, 4),
        rows,
        _params(solver=solver_name, M=1000.0),
        seed=3,
        fixed_loads={fixed_cell: 2},
    )

    # First distinct flight stays in _row_first_flight without allocating a set.
    c1 = _synthetic_column(1, 0.0, frozenset({shared_cell, pad_row}))
    master.add_column(c1)
    assert 3 in master._claim_capacities and 1 in master._claim_capacities
    assert master._csr_row_caps[master._columns_by_row[shared_cell].rid] == 3
    assert master._csr_row_caps[master._columns_by_row[pad_row].rid] == 1
    assert shared_cell not in master.bindable_rows
    assert pad_row not in master.bindable_rows
    assert shared_cell in master._row_first_flight
    assert shared_cell not in master._row_flight_sets

    # Flights 2 and 3 keep headroom=3 cell unbindable while promoting cap=1 ground pad.
    c2 = _synthetic_column(2, 0.0, frozenset({shared_cell, pad_row}))
    master.add_column(c2)
    assert pad_row in master.bindable_rows
    assert shared_cell not in master.bindable_rows
    c3 = _synthetic_column(3, 0.0, frozenset({shared_cell, fixed_cell}))
    master.add_column(c3)
    assert shared_cell not in master.bindable_rows
    assert fixed_cell not in master.bindable_rows  # headroom=1, 1 distinct flight so far

    # Flight 4 promotes both shared_cell (4 > 3) and fixed_cell (2 > 1).
    c4 = _synthetic_column(4, 0.0, frozenset({shared_cell, fixed_cell}))
    master.add_column(c4)
    assert shared_cell in master.bindable_rows
    assert fixed_cell in master.bindable_rows
    assert shared_cell not in master._row_flight_sets

    # Delayed conflict-free alternatives for all 4 flights.
    for fid in (1, 2, 3, 4):
        master.add_column(
            _synthetic_column(fid, 4.0, frozenset({RowKey.cell(10 + fid, 0, 0, 6)}), departure_step=1)
        )
    # Solve the mixed fixed-load + ground-pad master to verify headroom=1 enforcement.
    assert master.materialize_bindable_rows() >= 2
    sel_mixed = master.solve_ip(eager=True)
    assert master.is_claim_feasible(sel_mixed)
    assert master.claim_loads(sel_mixed)[pad_row] == 1
    assert master.claim_loads(sel_mixed)[fixed_cell] == 3  # 2 fixed + 1 selected

    # Verify LP/IP/rounding allow 3 flights on shared_cell when no fixed/pad conflict applies.
    m_cell = RestrictedMaster((1, 2, 3, 4), rows, _params(solver=solver_name, M=1000.0), seed=3)
    for fid in (1, 2, 3, 4):
        m_cell.add_column(_synthetic_column(fid, 0.0, frozenset({shared_cell})))
        m_cell.add_column(
            _synthetic_column(fid, 4.0, frozenset({RowKey.cell(20 + fid, 0, 0, 6)}), departure_step=1)
        )
    assert m_cell.materialize_bindable_rows() == 1
    assert m_cell._materialized[shared_cell] == pytest.approx(3.0)
    lp_obj, _duals, lp_x = m_cell.solve_lp()
    assert lp_obj == pytest.approx(4 * 1000.0 - 4.0)

    sel_ip = m_cell.solve_ip(eager=True)
    assert m_cell.last_ip_rounds == 0
    assert m_cell.is_claim_feasible(sel_ip)
    assert sum(c.delay_s for c in sel_ip.values()) == pytest.approx(4.0)
    assert m_cell.claim_loads(sel_ip)[shared_cell] == 3

    rng = np.random.default_rng(3)
    sel_round = m_cell.round_heuristic(lp_x, rng)
    assert m_cell.is_claim_feasible(sel_round)
    assert sum(c.delay_s for c in sel_round.values()) == pytest.approx(4.0)
    sel_complete = m_cell.complete_selection({1: m_cell.columns[0], 2: m_cell.columns[2]})
    assert m_cell.is_claim_feasible(sel_complete)
    assert sum(c.delay_s for c in sel_complete.values()) == pytest.approx(4.0)
    sel_bc = m_cell.bc_round_heuristic(lp_x, np.random.default_rng(3))
    assert m_cell.is_claim_feasible(sel_bc)
    assert sum(c.delay_s for c in sel_bc.values()) == pytest.approx(4.0)
    bad_incumbent = {
        1: m_cell.columns[0],
        2: m_cell.columns[2],
        3: m_cell.columns[5],  # delayed
        4: m_cell.columns[7],  # delayed
    }
    sel_lns = m_cell.lns_heuristic(lp_x, np.random.default_rng(3), bad_incumbent, destroy=2)
    assert m_cell.is_claim_feasible(sel_lns)
    assert sum(c.delay_s for c in sel_lns.values()) == pytest.approx(4.0)


def test_colgen_solver_unified_2d_cap3_and_k4_coloring_diagnostic() -> None:
    """ColGenSolver flies 3 crossing flights at 0 delay under cap=3; K4 core flags uncolorable."""
    cfg = _cfg(
        flight_levels_m=(80.0,),
        airspace_ceiling_m=125.0,
        corridor_height_m=14.0,
        max_ground_delay_s=32.0,
    )
    requests = [
        _request(1, (-3, 0), (3, 0), cfg),
        _request(2, (0, -3), (0, 3), cfg),
        _request(3, (-3, 3), (3, -3), cfg),
    ]
    res = ColGenSolver().solve(
        requests,
        cfg,
        (),
        _params(solver="highs", cell_capacity=3, ground_pad_capacity=1, max_air_overrun_hops=2),
    )
    assert res.stats["selected_flights"] == 3
    assert res.stats["objective"] == pytest.approx(0.0)
    assert res.stats["collision_audit_mode"] == "row_capacity_2d"
    assert res.stats["cell_capacity"] == 3
    assert res.stats["ground_pad_capacity"] == 1
    assert res.stats["cell_row_peak_occupancy"] == 3
    assert res.stats["cell_row_occupancy_histogram"][3] >= 1
    coloring = res.stats["static_level_coloring"]
    assert coloring["k_levels"] == 3
    assert coloring["colorable"] is True
    assert coloring["static_level_flights"] == 3
    assert coloring["dynamic_level_change_flights"] == 0

    # Pairwise-overlapping K4 where every individual (q, r, step) row has load == 2 <= 3.
    edges = [
        (1, 2, RowKey.cell(0, 0, 0, 1)),
        (1, 3, RowKey.cell(1, 0, 0, 2)),
        (1, 4, RowKey.cell(2, 0, 0, 3)),
        (2, 3, RowKey.cell(3, 0, 0, 4)),
        (2, 4, RowKey.cell(4, 0, 0, 5)),
        (3, 4, RowKey.cell(5, 0, 0, 6)),
    ]
    claims_by_fid: dict[int, set[RowKey]] = {fid: set() for fid in (1, 2, 3, 4)}
    for u, v, row in edges:
        claims_by_fid[u].add(row)
        claims_by_fid[v].add(row)
    k4_sel = {
        fid: _synthetic_column(fid, 0.0, frozenset(claims_by_fid[fid]))
        for fid in (1, 2, 3, 4)
    }
    diag = solver_module._sector_capacity_diagnostics(
        k4_sel, {}, _params(cell_capacity=3, ground_pad_capacity=1)
    )
    assert diag["cell_row_peak_occupancy"] == 2
    k4_col = diag["static_level_coloring"]
    assert k4_col["colorable"] is False
    assert k4_col["max_clique_lower_bound"] == 4
    assert k4_col["static_level_flights"] == 3
    assert k4_col["dynamic_level_change_flights"] == 1

    # Multiple flight levels with cell_capacity > 1 must be rejected.
    multi_cfg = _cfg(flight_levels_m=(80.0, 95.0), airspace_ceiling_m=125.0, corridor_height_m=14.0)
    with pytest.raises(ValueError, match="single nominal flight level"):
        ColGenSolver().solve(requests, multi_cfg, (), _params(solver="highs", cell_capacity=3))

    # Empty exit with fixed_claims preserves occupancy diagnostics.
    fixed_air = RowKey.cell(0, 0, 0, 2)
    empty_res = ColGenSolver().solve(
        [], cfg, (), _params(solver="highs", cell_capacity=3), fixed_claims=[frozenset({fixed_air})],
    )
    assert empty_res.stats["cell_row_peak_occupancy"] == 1

    # Sharing an airspace cell row with fixed_loads returns colorable=None and clique lb >= peak.
    fixed_diag = solver_module._sector_capacity_diagnostics(
        {1: _synthetic_column(1, 0.0, frozenset({fixed_air}))},
        {fixed_air: 2},
        _params(cell_capacity=3, ground_pad_capacity=1),
    )
    assert fixed_diag["cell_row_peak_occupancy"] == 3
    assert fixed_diag["static_level_coloring"]["max_clique_lower_bound"] == 3
    assert fixed_diag["static_level_coloring"]["colorable"] is None

    # Customer hover cylinder sharing (q, r, step) with an overflight flags colorable=False.
    cyl_diag = solver_module._sector_capacity_diagnostics(
        {
            1: _synthetic_column(1, 0.0, frozenset({RowKey.cell(0, 0, 0, 5), RowKey.cell(0, 0, -1, 5)})),
            2: _synthetic_column(2, 0.0, frozenset({RowKey.cell(0, 0, 0, 5)})),
        },
        {},
        _params(cell_capacity=3, ground_pad_capacity=1),
    )
    assert cyl_diag["static_level_coloring"]["cell_claim_graph_colorable"] is True
    assert cyl_diag["static_level_coloring"]["customer_cylinder_overflight_pairs"] == 1
    assert cyl_diag["static_level_coloring"]["colorable"] is False

    # One-way identical customer origin flights with cell_capacity=3, ground_pad_capacity=1
    # must serialize on level=-1, and partial fixed pad load must match between serial and pool.
    same_ow = [_request(1, (0, 0), (4, 0), cfg), _request(2, (0, 0), (4, 0), cfg)]
    ow_pad_res = ColGenSolver().solve(
        same_ow,
        replace(cfg, max_ground_delay_s=120.0),
        (),
        _params(solver="highs", cell_capacity=3, ground_pad_capacity=1, max_air_overrun_hops=2),
    )
    assert ow_pad_res.stats["selected_flights"] == 2
    assert ow_pad_res.stats["ground_pad_peak_occupancy"] == 1
    assert ow_pad_res.stats["objective"] > 0.0

    zero_g_cfg = replace(cfg, max_ground_delay_s=0.0)
    fixed_pad = frozenset({RowKey.cell(0, 0, -1, 0)})
    ser_part = ColGenSolver().solve(
        same_ow, zero_g_cfg, (),
        _params(solver="highs", cell_capacity=3, ground_pad_capacity=2, max_air_overrun_hops=0, n_pricing_workers=0),
        fixed_claims=[fixed_pad],
    )
    par_part = ColGenSolver().solve(
        same_ow, zero_g_cfg, (),
        _params(solver="highs", cell_capacity=3, ground_pad_capacity=2, max_air_overrun_hops=0, n_pricing_workers=1),
        fixed_claims=[fixed_pad],
    )
    assert ser_part.stats["selected_flights"] == 1
    assert par_part.stats["selected_flights"] == 1
    assert ser_part.stats["ground_pad_peak_occupancy"] == 2
    assert par_part.stats["ground_pad_peak_occupancy"] == 2

    # Request-only terminal wall conflict under cell_capacity=3 must be enforced by DP.
    req_wall_a = Terminal("req_wall_A", 2, 180.0)
    ox, oy = _point((0, 0), cfg)[:2]
    dx, dy = _point((4, 0), cfg)[:2]
    wall_reqs = [
        FlightRequest(1, (ox, oy, 0.0), (dx, dy, 0.0), 0.0, origin_terminal=req_wall_a),
        FlightRequest(2, (ox, oy, 0.0), (dx, dy, 0.0), 0.0),
    ]
    wall_res = ColGenSolver().solve(
        wall_reqs,
        replace(cfg, max_ground_delay_s=0.0),
        (),
        _params(solver="highs", cell_capacity=3, ground_pad_capacity=1, max_air_overrun_hops=0),
    )
    assert wall_res.stats["selected_flights"] == 1
    assert set(wall_res.columns) == {1}

    # Multi-level physical solve (cell_capacity=1) reports static coloring inapplicable.
    ml_phys_reqs = [
        _request(1, (-3, 0), (3, 0), multi_cfg),
        _request(2, (0, -3), (0, 3), multi_cfg),
    ]
    ml_phys_res = ColGenSolver().solve(
        ml_phys_reqs,
        replace(multi_cfg, max_ground_delay_s=0.0),
        (),
        _params(solver="highs", cell_capacity=1, ground_pad_capacity=1, max_air_overrun_hops=0),
    )
    ml_col = ml_phys_res.stats["static_level_coloring"]
    assert ml_phys_res.stats["selected_flights"] == 2
    assert ml_col["applicable"] is False
    assert ml_col["colorable"] is None
    assert ml_col["k_levels"] == 2
    assert ml_col["level_assignment_counts"] == {0: 1, 1: 1}

    # Fixed-only empty diagnostics report max_clique_lower_bound >= cell_peak; overcapacity raises.
    empty_two = ColGenSolver().solve(
        [],
        cfg,
        (),
        _params(solver="highs", cell_capacity=3),
        fixed_claims=[frozenset({fixed_air}), frozenset({fixed_air})],
    )
    assert empty_two.stats["static_level_coloring"]["max_clique_lower_bound"] == 2
    from freespace_sim.planner.colgen.network import StaticTerminalCatalog

    prebuilt_cat = StaticTerminalCatalog([((ox, oy, 0.0), req_wall_a)], cfg)
    term_row = RowKey.term("req_wall_A", 0)
    empty_cat_ok = ColGenSolver().solve(
        [],
        cfg,
        prebuilt_cat,
        _params(solver="highs", cell_capacity=3),
        fixed_claims=[frozenset({term_row})] * 2,
    )
    assert empty_cat_ok.stats["selected_flights"] == 0
    with pytest.raises(ValueError, match="fixed claims already exceed capacity"):
        ColGenSolver().solve(
            [],
            cfg,
            prebuilt_cat,
            _params(solver="highs", cell_capacity=3),
            fixed_claims=[frozenset({term_row})] * 3,
        )
    over_pad = RowKey.cell(0, 0, -1, 0)
    with pytest.raises(ValueError, match="fixed claims already exceed capacity"):
        ColGenSolver().solve(
            [],
            cfg,
            (),
            _params(solver="highs", cell_capacity=3, ground_pad_capacity=2),
            fixed_claims=[frozenset({over_pad})] * 3,
        )
    with pytest.raises(ValueError, match="fixed claims already exceed capacity"):
        ColGenSolver().solve(
            same_ow,
            cfg,
            (),
            _params(solver="highs", cell_capacity=3, ground_pad_capacity=2, time_limit_s=1e-6),
            fixed_claims=[frozenset({over_pad})] * 3,
        )

    # Extended single-leg pad_hold_after_s must be priced/excluded identically to column_claims.
    hold_ow = [
        FlightRequest(1, (ox, oy, 0.0), (dx, dy, 0.0), 0.0, pad_hold_after_s=80.0),
        FlightRequest(2, (ox, oy, 0.0), (dx, dy, 0.0), 0.0, pad_hold_after_s=80.0),
    ]
    hold_res = ColGenSolver().solve(
        hold_ow,
        replace(cfg, max_ground_delay_s=0.0),
        (),
        _params(solver="highs", cell_capacity=3, ground_pad_capacity=2, max_air_overrun_hops=0),
        fixed_claims=[frozenset({RowKey.cell(4, 0, -1, 25)})],
    )
    assert hold_res.stats["selected_flights"] == 1
    assert hold_res.stats["ground_pad_peak_occupancy"] == 2


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_unified_2d_lifted_3d_and_k_coloring_diagnostics(k: int) -> None:
    """Unified 2D cap=k lifts cleanly to k-level 3D intents; k=2 uses exact BFS/OCT diagnostics."""
    from freespace_sim.geometry import CylinderSpec
    from freespace_sim.verify import find_interflight_conflict

    if k == 2:
        # Bipartite C4 is 2-colorable (0 spill); odd C5 with row peak 2 needs exact 1-flight OCT spill.
        c4_rows = [(1, 2, 1), (2, 3, 2), (3, 4, 3), (4, 1, 4)]
        c4_claims: dict[int, set[RowKey]] = {i: set() for i in range(1, 5)}
        for u, v, st in c4_rows:
            rk = RowKey.cell(0, 0, 0, st)
            c4_claims[u].add(rk)
            c4_claims[v].add(rk)
        c4_diag = solver_module._sector_capacity_diagnostics(
            {i: _synthetic_column(i, 0.0, frozenset(c4_claims[i])) for i in range(1, 5)},
            {},
            _params(cell_capacity=2),
        )
        assert c4_diag["static_level_coloring"]["cell_claim_graph_colorable"] is True
        assert c4_diag["static_level_coloring"]["dynamic_level_change_flights"] == 0

        c5_rows = [(1, 2, 1), (2, 3, 2), (3, 4, 3), (4, 5, 4), (5, 1, 5)]
        c5_claims: dict[int, set[RowKey]] = {i: set() for i in range(1, 6)}
        for u, v, st in c5_rows:
            rk = RowKey.cell(0, 0, 0, st)
            c5_claims[u].add(rk)
            c5_claims[v].add(rk)
        c5_diag = solver_module._sector_capacity_diagnostics(
            {i: _synthetic_column(i, 0.0, frozenset(c5_claims[i])) for i in range(1, 6)},
            {},
            _params(cell_capacity=2),
        )
        assert c5_diag["cell_row_peak_occupancy"] == 2
        assert c5_diag["static_level_coloring"]["cell_claim_graph_colorable"] is False
        assert c5_diag["static_level_coloring"]["static_level_flights"] == 4
        assert c5_diag["static_level_coloring"]["dynamic_level_change_flights"] == 1

    # K_{k+1} clique diagnostic where every row has peak load 2 <= k.
    clique_claims: dict[int, set[RowKey]] = {i: set() for i in range(1, k + 2)}
    step = 1
    for i in range(1, k + 2):
        for j in range(i + 1, k + 2):
            rk = RowKey.cell(0, 0, 0, step)
            clique_claims[i].add(rk)
            clique_claims[j].add(rk)
            step += 1
    k_diag = solver_module._sector_capacity_diagnostics(
        {i: _synthetic_column(i, 0.0, frozenset(clique_claims[i])) for i in range(1, k + 2)},
        {},
        _params(cell_capacity=k),
    )
    sc = k_diag["static_level_coloring"]
    assert sc["k_levels"] == k
    assert sc["cell_claim_graph_colorable"] is False
    assert sc["max_clique_lower_bound"] == k + 1
    assert sc["dynamic_level_change_flights"] == 1

    # Unified 2D cap=k + post-hoc k-level 3D lift on crossing flights + customer pad overflight.
    levels = tuple(80.0 + 15.0 * j for j in range(k))
    cfg = _cfg(
        flight_levels_m=levels,
        airspace_ceiling_m=max(125.0, levels[-1] + 20.0),
        corridor_height_m=14.0,
        max_ground_delay_s=32.0,
        cost_altitude_change_per_s=2.0,
        hover_radius_m=10.0,
        hover_time_s=16.0,
    )
    cross_paths = [
        ((-3, 0), (3, 0)),
        ((0, -3), (0, 3)),
        ((-3, 3), (3, -3)),
        ((3, 0), (-3, 0)),
        ((0, 3), (0, -3)),
    ]
    reqs = [_request(i + 1, o, d, cfg) for i, (o, d) in enumerate(cross_paths[:k])]
    res = ColGenSolver().solve(
        reqs,
        cfg,
        (),
        _params(solver="highs", cell_capacity=k, ground_pad_capacity=1, max_air_overrun_hops=2),
    )
    assert res.stats["selected_flights"] == k
    assert res.stats["collision_audit_mode"] == "unified_2d_lifted_3d"
    assert res.stats["lift_3d"] is not None
    assert res.stats["lift_3d"]["k_levels"] == k
    assert res.stats["lift_3d"]["customer_hover_capped"] is True
    assert res.intents is not None and len(res.intents) == k
    assert find_interflight_conflict(list(res.intents.values()), cfg, ()) is None
    # Every untagged customer takeoff cylinder must be capped at z_endpoint + corridor_height_m / 2.
    for intent in res.intents.values():
        assert intent.volumes and isinstance(intent.volumes[0].shape, CylinderSpec)
        z0 = float(intent.centerline[0][0][2])
        assert intent.volumes[0].shape.z_hi == pytest.approx(z0 + cfg.corridor_height_m / 2.0)

    # ground_pad_capacity > 1 must be rejected for unified 3D lift.
    with pytest.raises(ValueError, match="ground_pad_capacity=1"):
        ColGenSolver().solve(
            reqs,
            cfg,
            (),
            _params(solver="highs", cell_capacity=k, ground_pad_capacity=2),
        )


def test_unified_2d_lifted_3d_handles_customer_overflight_and_fixed_level_claims() -> None:
    """Overflights climb above capped customer pads, and fixed 3D claims keep multiplicity."""
    from freespace_sim.planner.colgen.lift_3d import project_fixed_claims_to_2d
    from freespace_sim.verify import find_interflight_conflict

    cfg = _cfg(
        flight_levels_m=(80.0, 95.0),
        airspace_ceiling_m=125.0,
        corridor_height_m=14.0,
        max_ground_delay_s=0.0,
        cost_altitude_change_per_s=2.0,
        hover_radius_m=10.0,
        hover_time_s=16.0,
    )
    # Flight 1 departs customer pad (0, 0); Flight 2 crosses directly overhead at t=0.
    reqs = [
        _request(1, (0, 0), (4, 0), cfg),
        _request(2, (-2, 0), (2, 0), cfg),
    ]
    res = ColGenSolver().solve(
        reqs,
        cfg,
        (),
        _params(solver="highs", cell_capacity=2, ground_pad_capacity=1, max_air_overrun_hops=0),
    )
    assert res.stats["selected_flights"] == 2
    assert res.intents is not None
    assert find_interflight_conflict(list(res.intents.values()), cfg, ()) is None
    assert res.columns[1].level == 0
    assert res.columns[2].level == 1

    # Projecting two distinct levels at the same (q, r, step) preserves multiplicity 2.
    proj = project_fixed_claims_to_2d(
        [frozenset({RowKey.cell(0, 0, 0, 5), RowKey.cell(0, 0, 1, 5)})], n_levels=2
    )
    assert sum(1 for s in proj for r in s if r == RowKey.cell(0, 0, 0, 5)) == 2
    with pytest.raises(ValueError, match="outside"):
        project_fixed_claims_to_2d([frozenset({RowKey.cell(0, 0, 2, 5)})], n_levels=2)
