"""Structural performance regressions for column-generation pricing.

These tests avoid wall-clock thresholds.  They pin the branch that prevents a
geographically unrelated master row from expanding a flight's full time DAG,
while retaining the exact signed-dual fallback needed for pricing correctness.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from freespace_sim.config import SimConfig
from freespace_sim.metrics import total_delay_s
from freespace_sim.planner import hexgrid as hg
from freespace_sim.planner.colgen import pricing
from freespace_sim.planner.colgen.network import RowKey, build_flight_graph, column_claims
from freespace_sim.planner.colgen.params import ColGenParams
from freespace_sim.planner.colgen.objective import CostModel, cost_model
from freespace_sim.planner.colgen.pricing import DualView, price_flight, seed_column
from freespace_sim.planner.colgen.translate import Column, column_to_intent
from freespace_sim.planner.colgen.windows import derive_cell_window, endpoint_claim_cells
from freespace_sim.planner.turn_rule import path_turns_valid
from freespace_sim.types import FlightRequest, IntentStatus, Terminal, vec
from freespace_sim.volumes import exit_radius
from tests._colgen_support import with_air_hops


def _cfg() -> SimConfig:
    return SimConfig(
        planner="colgen",
        flight_levels_m=(100.0,),
        airspace_ceiling_m=125.0,
        region_size_m=(20_000.0, 20_000.0),
        terminal_airspace_always_active=True,
        max_ground_delay_s=48.0,
        max_detour_factor=10.0,
        # Pinned, not inherited: this world is built from 60 m endpoint discs — the fallback before
        # a delivery pad got its own default (#134), and what the oracle below enumerates against.
        hover_radius_m=60.0,
    )


def _point(cell: tuple[int, int], cfg: SimConfig):
    x, y = hg.hex_center(*cell, hg.circumradius(cfg))
    return vec(x, y, cfg.ground_level_m)


def _graph(cfg: SimConfig, *, overrun: int = 4, **overrides):
    request = FlightRequest(1, _point((0, 0), cfg), _point((2, 0), cfg), 0.0, 0.0)
    values = {
        "solver": "highs",
        "max_air_overrun_hops": overrun,
        "max_iterations": 3,
        "time_limit_s": 30.0,
        "n_heuristic_tries": 2,
    }
    values.update(overrides)
    params = ColGenParams(**values)
    return build_flight_graph(request, cfg, (), params), params


def test_seed_astar_expands_only_a_small_lazy_subset():
    """A long seed follows a promising geodesic without materializing its ellipse."""

    cfg = _cfg()
    request = FlightRequest(101, _point((0, 0), cfg), _point((80, 0), cfg), 0.0, 0.0)
    params = ColGenParams(solver="highs", max_air_overrun_hops=12)
    graph = build_flight_graph(request, cfg, (), params)

    assert not graph.corridor_cells.is_materialized
    seed = seed_column(graph, cfg)
    stats = dict(graph.arc_cache_stats)

    assert len(seed.cell_path) - 1 == 80
    assert stats["expanded_nodes"] <= 80
    assert not graph.corridor_cells.is_materialized
    assert stats["expanded_nodes"] < len(graph.corridor_cells) // 10


def test_repeated_pricing_stops_touching_the_arc_oracle_entirely():
    """A second pricing call must not re-derive any arc geometry -- nor re-read it.

    ``arc_checks``/``expanded_nodes`` holding still was always the invariant: no wall
    geometry recomputed, no new source cell expanded.  What changed with the compiled
    pricing path is the third counter.  The reference search walks the lazy oracle again on
    every call, so ``cache_hits`` used to GROW, and that growth was the evidence the reuse
    was real rather than the second call quietly skipping work.

    ``dp_prepare.prepared_for`` drains the oracle once and keeps the result on the graph, so
    the second call now asks it **nothing at all** and every counter holds still. The
    evidence moves accordingly: the answer is identical and the packing is the same object,
    which is a stronger statement than "it hit the cache more times" and the reason the
    compiled path is not a regression on the cheap flights that dominate a real sweep.
    """

    cfg = _cfg()
    graph, params = _graph(cfg, overrun=2)
    credited = RowKey.cell((-2, 0), 0, 5)

    first = price_flight(graph, {credited: -100.0}, 0.0, cfg, params)
    first_stats = dict(graph.arc_cache_stats)
    prepared_lv0 = graph._search_cache.prepared[0]
    second = price_flight(graph, {credited: -100.0}, 0.0, cfg, params)
    second_stats = dict(graph.arc_cache_stats)

    assert second == first
    assert second_stats == first_stats
    assert first_stats["cache_hits"] > 0, "the first call never consulted the oracle"
    assert graph._search_cache.prepared[0] is prepared_lv0

    # Round-trip bootstrap must reuse its cached outbound-only graph across pricing calls.
    from freespace_sim.planner.colgen import dp_prepare as _dp_prepare
    from freespace_sim.types import FlightRequest as _FlightRequest, Terminal as _Terminal

    rt_cfg = replace(
        cfg,
        flight_levels_m=(30.0, 70.0, 110.0),
        airspace_ceiling_m=125.0,
        cost_altitude_change_per_s=0.1,
    )
    hub = _Terminal("perf_hub", 4, 180.0)
    rt_req = _FlightRequest(
        99, (0.0, 0.0, 0.0), (480.0, 0.0, 0.0), 0.0, origin_terminal=hub, return_to_origin=True
    )
    rt_params = replace(params, objective="total_cost", bootstrap_roots=1, bootstrap_method="dp")
    rt_fg = build_flight_graph(rt_req, rt_cfg, [((0.0, 0.0, 0.0), hub)], rt_params)
    rt_duals = {
        RowKey.cell(c[0], c[1], lv_d, s): 50.0
        for c in rt_fg.corridor_cells
        if c not in (rt_fg.origin_cell, rt_fg.dest_cell)
        for lv_d in (0, 1)
        for s in range(rt_fg.base_step, rt_fg.max_step + 12)
    }
    orig_prepare_topology = _dp_prepare.prepare_topology
    topo_calls: list[int] = []

    def spy_prepare_topology(fg_arg, cfg_arg, *, level=0):
        if fg_arg is not rt_fg.return_graph:
            topo_calls.append(int(level))
        return orig_prepare_topology(fg_arg, cfg_arg, level=level)

    _dp_prepare.prepare_topology = spy_prepare_topology
    try:
        r1 = price_flight(rt_fg, rt_duals, 0.0, rt_cfg, rt_params, require_improving=False)
        first_builds = len(topo_calls)
        topo_calls.clear()
        r2 = price_flight(rt_fg, rt_duals, 0.0, rt_cfg, rt_params, require_improving=False)
        second_builds = len(topo_calls)
    finally:
        _dp_prepare.prepare_topology = orig_prepare_topology
    assert r2 == r1
    assert first_builds == 3
    assert second_builds == 0


def test_canonical_claim_cache_is_strictly_bounded():
    """Time shifts share one certificate; distinct spatial paths still evict at two."""
    cfg = _cfg()
    graph, _params = _graph(cfg, overrun=2)
    seed = seed_column(graph, cfg)

    for delta in range(6):
        shifted = replace(
            seed,
            departure_step=seed.departure_step + delta,
            claims=frozenset(),
        )
        column_claims(shifted, graph, cfg)

    cache = graph._search_cache.certified_claims
    assert len(cache) == 1
    original_key = next(iter(cache))
    for path in (
        ((0, 0), (0, 1), (1, 1), (2, 0)),
        ((0, 0), (1, -1), (2, -1), (2, 0)),
    ):
        column_claims(replace(seed, cell_path=path, claims=frozenset()), graph, cfg)
        assert len(cache) == 2
    assert original_key not in cache


def _count_exact_pricing(monkeypatch) -> dict[str, int]:
    """Count entries into the exact DAG search, whichever implementation serves one.

    ``price_flight`` enters exact pricing through ``_best_column_compiled`` and reaches
    ``_best_column`` only when that cannot prove it ran to completion. Counting just one of
    the two would make these tests assert "the compiled path was taken" rather than the
    seeding property they exist for -- and would go quiet, rather than fail, the next time
    the entry point moves.
    """

    counts = {"entered": 0, "fallback": 0}
    compiled, reference = pricing._best_column_compiled, pricing._best_column

    def entry(*args, **kwargs):
        counts["entered"] += 1
        return compiled(*args, **kwargs)

    def fallback(*args, **kwargs):
        counts["fallback"] += 1
        return reference(*args, **kwargs)

    monkeypatch.setattr(pricing, "_best_column_compiled", entry)
    monkeypatch.setattr(pricing, "_best_column", fallback)
    return counts


def test_uncertified_wall_seed_cannot_skip_exact_pricing(monkeypatch):
    """A valid fallback seed is an incumbent, not a global zero-dual proof."""

    cfg = _cfg()
    graph, params = _graph(cfg, overrun=1)
    # WITH THE MODEL `price_flight` WILL RESOLVE, not the default one. `seed_column` is
    # keyed on the model (`_search_cache.seed_model`), so warming the cache under
    # `DELAY_MODEL` and then pricing under the config's 1:3 weighting is a cache MISS --
    # the seed is recomputed and `seed_delay_certified` is reset to True underneath the
    # line below, re-arming the very shortcut this test exists to disarm.  It then passes
    # vacuously, asserting nothing.
    seed_column(graph, cfg, model=cost_model(cfg, params))
    graph._search_cache.seed_delay_certified = False
    counts = _count_exact_pricing(monkeypatch)

    _reduced_cost, column = price_flight(graph, {}, 0.0, cfg, params)

    assert counts["entered"] == 1
    assert column is not None


def test_role_specific_wall_arcs_survive_pricing_dominance():
    """A wall-invalid prefix cannot dominate the only valid final-role path."""

    cfg = SimConfig(
        planner="colgen",
        flight_levels_m=(100.0,),
        airspace_ceiling_m=125.0,
        region_size_m=(20_000.0, 20_000.0),
        terminal_airspace_always_active=True,
        max_ground_delay_s=0.0,
        max_detour_factor=10.0,
    )
    params = ColGenParams(
        solver="highs",
        max_air_overrun_hops=6,
        M=1_000_000.0,
    )
    origin = vec(34.27069337311164, -48.529334145873435, 0.0)
    destination = vec(6.242554805910697, -463.9202302821416, 0.0)
    origin_terminal = Terminal("A", 1, radius=120.0)
    destination_terminal = Terminal("B", 1, radius=120.0)
    request = FlightRequest(
        1,
        origin,
        destination,
        0.0,
        0.0,
        origin_terminal=origin_terminal,
        dest_terminal=destination_terminal,
    )
    graph = build_flight_graph(
        request,
        cfg,
        ((origin, origin_terminal), (destination, destination_terminal)),
        params,
    )
    duals = {
        RowKey.cell((-1, -1), 0, 7): -1000.0,
        RowKey.cell((0, -2), 0, 8): -1000.0,
        RowKey.cell((2, -3), 0, 10): -1000.0,
        RowKey.cell((3, -3), 0, 11): -1000.0,
        RowKey.cell((4, -4), 0, 12): -1000.0,
        RowKey.cell((1, -3), 0, 9): 1.0,
    }
    expected = Column(
        request.flight_id,
        graph.base_step,
        0,
        0,
        5,
        (
            (-1, -1),
            (0, -2),
            (1, -3),
            (2, -3),
            (3, -3),
            (4, -4),
        ),
        0.0,
    )
    # `_weighted_cost`, not `total_delay_s`: `Column.delay_s` is the OBJECTIVE's verdict,
    # and under the config's shipped 1:3 weighting that is not the unweighted duration.
    # `column == expected` below compares `delay_s` field-for-field, so building it in the
    # wrong currency fails there as well as in the reduced cost.
    expected = replace(
        expected,
        delay_s=_weighted_cost(expected, graph, cfg, cost_model(cfg, params)),
        claims=column_claims(expected, graph, cfg),
    )

    invalid = replace(
        expected,
        cell_path=(
            (-1, -1),
            (0, -2),
            (1, -2),
            (2, -3),
            (3, -3),
            (4, -4),
        ),
        delay_s=0.0,
        claims=frozenset(),
    )
    with pytest.raises(ValueError, match="permanent static terminal"):
        column_claims(invalid, graph, cfg)

    reduced_cost, column = price_flight(
        graph,
        duals,
        0.0,
        cfg,
        params,
        require_improving=False,
    )
    expected_reduced_cost = params.M - expected.delay_s - sum(
        duals.get(row, 0.0) for row in expected.claims
    )

    # `max_ground_delay_s=0.0` puts all delay in the air, so `cost_air_lateral_per_s` scales
    # the unweighted 21.45534857624976 s air detour directly.
    unweighted_air_delay_s = 21.45534857624976
    assert expected.delay_s == pytest.approx(cfg.cost_air_lateral_per_s * unweighted_air_delay_s)
    assert expected_reduced_cost == pytest.approx(params.M - expected.delay_s + 4999.0)
    assert reduced_cost == pytest.approx(expected_reduced_cost)
    assert column == expected


def test_unrelated_rows_keep_the_canonical_seed_fast_path(monkeypatch):
    """Positive prices and exclusions elsewhere cannot make another route better."""

    cfg = _cfg()
    graph, params = _graph(cfg)
    seed = seed_column(graph, cfg)
    unrelated = RowKey.cell((999, 999), 0, 10)

    def fail_if_expanded(*_args, **_kwargs):
        pytest.fail("an unrelated row expanded the full pricing DAG")

    monkeypatch.setattr(pricing, "_best_column", fail_if_expanded)
    reduced_cost, column = price_flight(
        graph,
        {unrelated: 7.0},
        3.0,
        cfg,
        params,
        forbidden_rows=frozenset({unrelated}),
        require_improving=False,
    )

    assert column == seed
    assert reduced_cost == pytest.approx(params.M - seed.delay_s - 3.0)


def test_negative_dual_disables_the_seed_locality_shortcut():
    """Even an off-seed negative row can make a longer route price best.

    The air-time ceiling is lifted because this is precisely the lever it bounds: a
    negative dual is the master paying a flight to use an under-used row, and collecting
    that credit costs hops. With a small hop budget the credited cell is out of reach, so
    this contract is about what pricing does when the ceiling is not the binding
    constraint. Lifted at the graph so the corridor stays at the fixture's 4 -- one knob sizes
    both, and widening the corridor to 64 would change the instance.
    """

    cfg = _cfg()
    graph, params = _graph(cfg)
    graph = with_air_hops(graph, graph.shortest_hops + 64)
    credited = RowKey.cell((-2, 0), 0, 5)
    assert credited not in seed_column(graph, cfg, model=cost_model(cfg, params)).claims

    reduced_cost, column = price_flight(
        graph,
        {credited: -100.0},
        0.0,
        cfg,
        params,
    )

    assert column is not None
    assert credited in column.claims
    # 5 excess hops x dt_s x cost_air_lateral_per_s; `credited in column.claims` above is the
    # core locality-shortcut contract.
    assert column.delay_s == pytest.approx(5 * cfg.dt_s * cfg.cost_air_lateral_per_s)
    assert reduced_cost == pytest.approx(
        params.M - column.delay_s + 100.0,
        abs=1e-7,
    )


def test_completion_envelope_never_costs_a_hop_count_the_ceiling_forbids(monkeypatch):
    """The envelope builds no entry for a hop count the ceiling makes unreachable.

    `completion_envelope` sizes its range from the HORIZON (`max_step - corridor_start`, far
    larger than the ceiling), and every entry costs an `_endpoint_claims` call plus a sweep
    over destination options. Its `break` contains that, but only conditionally: the break
    needs `delay_lb` monotone in hops, which holds in the arc form and NOT in the conservative
    ground-only fallback, where `delay_lb` is constant and the break fires at `total_hops == 1`
    or never.

    `timing_steps` on a destination-endpoint claim IS the hop count, so watching that argument
    states the invariant directly and without reaching into a closure.

    Do not read the small number of over-ceiling calls this catches as the size of what the cap
    buys. Construction is the cheap half; the envelope's LENGTH is the expensive half, because
    it bounds `completion_can_compete`'s scan and an entry past the ceiling keeps a label alive
    on a completion the ceiling forbids. This test guards the invariant those savings rest on,
    not the savings.
    """

    # A wide ground-delay budget is what opens the gap this guards: `max_step` has to cover the
    # latest legal departure, so the horizon runs far past any one route's length.
    cfg = replace(_cfg(), max_ground_delay_s=400.0)
    graph, params = _graph(cfg, overrun=1)
    # Duals ON the seed's own claims: with none, `price_flight` takes the zero-dual locality
    # shortcut and `_best_column` -- so `completion_envelope` -- never runs at all.
    seed = seed_column(graph, cfg)
    duals = {row: 50.0 for row in sorted(seed.claims)[:6]}

    original = pricing._endpoint_claims
    arrival_hops: list[int] = []

    def spy(fg, cfg_, *, origin, step, timing_steps):
        if not origin:
            arrival_hops.append(timing_steps)
        return original(fg, cfg_, origin=origin, step=step, timing_steps=timing_steps)

    monkeypatch.setattr(pricing, "_endpoint_claims", spy)
    price_flight(graph, duals, 0.0, cfg, params)

    assert arrival_hops, "the fixture must reach the exact search, not the seed shortcut"
    assert max(arrival_hops) <= graph.max_air_hops, (
        f"asked about {max(arrival_hops)} hops against a ceiling of {graph.max_air_hops}"
    )
    # The horizon is what the range used to be denominated in; keep the gap visible so a
    # regression that reinstates it is obviously a regression.
    assert graph.max_step - graph.min_step > 10 * graph.max_air_hops


@pytest.mark.parametrize("terminal_origin", [False, True])
def test_shifted_seed_claims_are_canonical_time_translations(terminal_origin):
    """Every canonical row moves by exactly the integer departure shift."""

    cfg = _cfg()
    params = ColGenParams(solver="highs", max_air_overrun_hops=4)
    origin = _point((0, 0), cfg)
    destination = _point((4, 0), cfg)
    terminal = Terminal("hub", 2, radius=180.0) if terminal_origin else None
    request = FlightRequest(
        2,
        origin,
        destination,
        0.0,
        0.0,
        origin_terminal=terminal,
    )
    static_terms = () if terminal is None else ((origin, terminal),)
    graph = build_flight_graph(request, cfg, static_terms, params)
    seed = seed_column(graph, cfg)

    for delta in (0, 1, 4, 12):
        shifted = replace(
            seed,
            departure_step=seed.departure_step + delta,
            delay_s=seed.delay_s + delta * cfg.dt_s,
            claims=frozenset(),
        )
        assert pricing._shift_claims(seed.claims, delta) == column_claims(shifted, graph, cfg)


def test_shifted_seed_is_only_an_incumbent_for_exact_pricing(monkeypatch):
    """A cheap held seed tightens pruning but never bypasses the exact DAG."""

    cfg = _cfg()
    graph, params = _graph(cfg)
    seed = seed_column(graph, cfg)
    priced_at_nominal = min(seed.claims, key=lambda row: row.step)
    captured = {}

    def capture_exact_search(*args, **kwargs):
        captured["incumbent"] = kwargs["incumbent"]
        # Stand in for the search by returning the incumbent unchanged.  A plain 2-tuple
        # rather than a `Declined`, so `price_flight` does not then fall through to the
        # reference and undo the stub.
        return kwargs["incumbent"]

    monkeypatch.setattr(pricing, "_best_column_compiled", capture_exact_search)
    reduced_cost, column = price_flight(
        graph,
        {priced_at_nominal: 100.0},
        0.0,
        cfg,
        params,
        require_improving=False,
    )

    assert captured["incumbent"] is not None
    assert column is not None
    assert column.departure_step == seed.departure_step + 1
    assert column.delay_s == pytest.approx(seed.delay_s + cfg.dt_s)
    assert column.claims == pricing._shift_claims(seed.claims, 1)
    assert reduced_cost == pytest.approx(params.M - column.delay_s)


def test_arc_bound_matches_ground_only_pricing_sweep(monkeypatch):
    """The guarded arc lower bound preserves the exact DP optimum across row signs."""

    cfg = _cfg()
    graph, params = _graph(cfg, overrun=2)
    seed = seed_column(graph, cfg)
    dual_sweep = (
        {min(seed.claims, key=lambda row: row.step): 100.0},
        {RowKey.cell((-1, 1), 0, 6): 40.0},
        {RowKey.cell((-2, 0), 0, 5): -100.0},
        {
            min(seed.claims, key=lambda row: row.step): 20.0,
            RowKey.cell((-1, 1), 0, 6): -15.0,
        },
    )
    guarded = [price_flight(graph, duals, 3.0, cfg, params) for duals in dual_sweep]

    monkeypatch.setattr(
        pricing,
        "_arc_delay_lower_bound_s",
        lambda *, ground_delay_s, **_kwargs: ground_delay_s,
    )
    ground_only = [price_flight(graph, duals, 3.0, cfg, params) for duals in dual_sweep]

    for (guarded_rc, guarded_column), (baseline_rc, baseline_column) in zip(guarded, ground_only):
        assert guarded_rc == pytest.approx(baseline_rc, abs=1e-8)
        assert guarded_column == baseline_column


def test_terminal_fold_retention_uses_the_canonical_sqrt_rounding():
    """``hypot`` differs by one ulp here and would unsafely retain the lane."""

    cfg = _cfg()
    dx = 105.50984759064562
    dy = -97.97238970423132
    hub = vec(-dx, -dy, 0.0)
    edge = math.hypot(dx, dy)
    terminal = Terminal(
        "rounding",
        1,
        radius=edge - cfg.corridor_width_m / 2.0,
    )

    assert (0, 0) in {lane.cell for lane in hg.terminal_lanes(hub, terminal, cfg)}
    assert math.sqrt(dx * dx + dy * dy) == 143.98234990080914
    assert exit_radius(terminal, cfg) == 143.98234990080917
    assert pricing._terminal_fold_leg_s(hub, terminal, (0, 0), cfg) == (0.0, False)


def _exhaustive_columns(graph, cfg):
    """Enumerate the complete W-valid column universe of one tiny customer graph."""

    _lo, hi = derive_cell_window(cfg)
    revisit_depth = hi - _lo
    columns = []
    for departure_step in range(graph.base_step, graph.latest_departure_step + 1):
        start_step = departure_step + graph.takeoff_steps[0]
        max_hops = graph.max_step - start_step

        def visit(path):
            hops = len(path) - 1
            if hops >= 1 and path[-1] == graph.dest_cell:
                raw = Column(
                    graph.request.flight_id,
                    departure_step,
                    0,
                    None,
                    None,
                    tuple(path),
                    0.0,
                )
                try:
                    claims = column_claims(raw, graph, cfg)
                except (ValueError, NotImplementedError):
                    pass
                else:
                    intent = column_to_intent(raw, graph.request, cfg)
                    if intent.status is IntentStatus.ACCEPTED:
                        columns.append(
                            replace(
                                raw,
                                delay_s=total_delay_s(intent, cfg),
                                claims=claims,
                            )
                        )
            if hops >= max_hops:
                return
            for neighbour in sorted(hg.hex_neighbors(*path[-1])):
                if neighbour not in graph.corridor_cells:
                    continue
                if neighbour in path[-revisit_depth:]:
                    continue
                if graph.turn_below_90 and hops >= 1:
                    # Independent physical test of the strict turn rule on hex centres.
                    radius = hg.circumradius(cfg)
                    a, b, c = (hg.hex_center(*cell, radius) for cell in (path[-2], path[-1], neighbour))
                    if float(np.dot(b - a, c - b)) <= 1e-9 * float(np.dot(b - a, b - a)):
                        continue
                if (path[-1], neighbour) in graph.forbidden_hops:
                    continue
                visit((*path, neighbour))

        visit((graph.origin_cell,))
    return tuple(columns)


@pytest.mark.parametrize("backend", ["cpu", "metal"])
@pytest.mark.parametrize("exclude_early", [False, True])
def test_endpoint_union_bound_matches_exhaustive_pricing_oracle(backend, exclude_early):
    """Positive, negative, and exact-tie endpoint prices preserve the global optimum."""

    cfg = replace(_cfg(), max_ground_delay_s=8.0)
    # `max_step` is denominated in `max_air_hops`, so the shipped 3-hop budget would deepen the
    # graph past the knob this fixture names and grow the enumerated universe below from 10
    # columns to 16.
    params = ColGenParams(solver="highs", max_air_overrun_hops=0)
    request = FlightRequest(7, _point((0, 0), cfg), _point((1, 1), cfg), 0.0, 0.0)
    graph = build_flight_graph(request, cfg, (), params)
    columns = _exhaustive_columns(graph, cfg)
    assert len(columns) == 10

    endpoint_only_cell = (0, 2)
    assert endpoint_only_cell not in graph.corridor_cells
    assert endpoint_only_cell in endpoint_claim_cells(
        request.dest,
        cfg.effective_hover_radius_m,
        cfg,
    )
    early = RowKey.cell(endpoint_only_cell, 0, 6)
    common = RowKey.cell(endpoint_only_cell, 0, 18)
    late = RowKey.cell(endpoint_only_cell, 0, 20)
    forbidden = frozenset((early,)) if exclude_early else frozenset()
    if backend == "metal":
        from tests.test_colgen_pricing_platform import _platform
        from freespace_sim.planner.colgen.pricing_platform import PricingProblem

        platform = _platform("metal")
    dual_sweep = (
        {common: 5.0},
        {common: 5.0, late: 20.0},
        {common: 5.0, early: 4.0},
        {common: 5.0, early: 9.0},
        {common: 5.0, late: -12.0},
    )

    def tie_key(column):
        return (
            len(column.cell_path) - 1,
            column.departure_step,
            -1,
            -1,
            column.cell_path,
        )

    for duals in dual_sweep:
        ranked = sorted(
            (
                (
                    params.M - weighted - sum(duals.get(row, 0.0) for row in column.claims),
                    # Repriced, so the oracle's column carries the same currency as the one
                    # pricing returns -- `Column.__eq__` compares `delay_s` field-for-field,
                    # and `_exhaustive_columns` builds them with the unweighted duration.
                    replace(column, delay_s=weighted),
                )
                for column in columns
                if column.claims.isdisjoint(forbidden)
                for weighted in (_weighted_cost(column, graph, cfg, cost_model(cfg, params)),)
            ),
            key=lambda item: (-item[0], tie_key(item[1])),
        )
        oracle_rc, oracle_column = ranked[0]
        if backend == "metal":
            result, = platform.price_batch([
                PricingProblem(graph, cfg, params, duals, 0.0, forbidden_rows=forbidden)
            ])
            assert result.certified and result.search_complete
            reduced_cost, column = result.reduced_cost, result.column
        else:
            reduced_cost, column = price_flight(
                graph, duals, 0.0, cfg, params, forbidden_rows=forbidden
            )

        assert reduced_cost == pytest.approx(oracle_rc, abs=1e-8)
        # Identity exactly, magnitude to tolerance.  `_weighted_cost` deliberately reaches
        # the cost through `metrics.total_delay_s` -- sharing nothing with pricing but the
        # geometry -- so it sums (ground, hold+detour) where pricing sums (ground, hold,
        # detour).  Same value, different association, and under a non-unit `w_air` that is
        # a 1-ULP disagreement rather than the exact tie it used to be.  The column IDENTITY
        # is what this oracle is for, so that stays exact.
        if backend == "cpu":
            assert replace(column, delay_s=0.0) == replace(oracle_column, delay_s=0.0)
            assert column.delay_s == pytest.approx(oracle_column.delay_s, rel=1e-12)
        assert column.claims.isdisjoint(forbidden)


def _weighted_cost(column, graph, cfg, model: CostModel) -> float:
    """Cost one enumerated column WITHOUT reusing pricing's own arithmetic.

    Built from the filed intent's ground/detour split, so the oracle and the thing it
    checks share nothing but the geometry.
    """

    intent = column_to_intent(column, graph.request, cfg)
    ground_s = intent.ground_delay_s
    return model.evaluate(
        ground_s=ground_s, air_detour_s=total_delay_s(intent, cfg) - ground_s
    )


@pytest.mark.parametrize(
    "ground_weight,air_weight", [(1.0, 1.0), (1.0, 3.0), (3.0, 1.0)]
)
@pytest.mark.parametrize("turn", [False, True])
def test_pricing_returns_the_exhaustive_optimum_under_any_weighting(
    ground_weight, air_weight, turn
):
    """The search's answer must be the objective's argmin, whichever way it leans.

    The label score is the dominance currency: score two labels in the wrong units and
    the survivor is whichever the tie-break reached first, not the one the objective
    prefers. This fixture has the substitution in it -- 567 columns over 2..9 hops and 7
    departure steps, so ground and air genuinely trade -- and the oracle re-costs every
    one of them from its filed intent, sharing nothing with pricing but the geometry.

    The third case is the discriminating one, and the duals are the seed that exposes it:
    scoring in raw seconds returns a column 8.0 short of the optimum here. With ground
    dearer than air the objective wants an early departure and a longer route, which is
    the opposite of what the ``(hops, departure_step)`` tie-break picks on a raw-seconds
    tie -- so the two only agree while air is the expensive one.
    """

    cfg = replace(
        _cfg(),
        max_ground_delay_s=24.0,
        cost_ground_delay_per_s=ground_weight,
        cost_air_lateral_per_s=air_weight,
        cost_air_hold_per_s=air_weight,
    )
    params = ColGenParams(
        solver="highs",
        max_air_overrun_hops=1,
        objective="total_cost",
        time_limit_s=60.0,
        turn_below_90=turn,
    )
    request = FlightRequest(7, _point((0, 0), cfg), _point((2, 0), cfg), 0.0, 0.0)
    graph = build_flight_graph(request, cfg, (), params)
    assert graph.turn_below_90 is turn
    # The oracle enumerates every W-valid column; the search is bounded by
    # `max_air_hops`, so compare over the domain the search is actually allowed to reach.
    # Enumerating first and filtering second keeps the count assertion honest about what
    # the cap removes: 567 columns exist, and the search may choose among those within it.
    all_columns = _exhaustive_columns(graph, cfg)
    if turn:
        # The strict turn rule must bind: a proper, nonempty subset of the free universe.
        free = _exhaustive_columns(replace(graph, turn_below_90=False), cfg)
        assert len(free) == 567 and 0 < len(all_columns) < len(free)
        assert {c.cell_path for c in all_columns} < {c.cell_path for c in free}
        assert all(path_turns_valid(c.cell_path) for c in all_columns)
        assert path_turns_valid(pricing.seed_column(graph, cfg).cell_path)
    else:
        assert len(all_columns) == 567, "a shrunken universe would hide a miss rather than fail"
    columns = [c for c in all_columns if len(c.cell_path) - 1 <= graph.max_air_hops]
    assert columns, "the air-time ceiling cannot rule out every column"

    cells = sorted(graph.corridor_cells)
    rng = np.random.default_rng(17)
    duals: dict[RowKey, float] = {}
    for _ in range(int(rng.integers(3, 12))):
        cell = cells[int(rng.integers(0, len(cells)))]
        step = int(rng.integers(graph.min_step, graph.max_step + 1))
        duals[RowKey.cell(cell, 0, step)] = float(rng.uniform(-15.0, 70.0))
    view = DualView(duals, cfg)
    pi_f = float(rng.uniform(0.0, 30.0))

    model = CostModel(ground_weight, air_weight)
    best = max(
        model.reduced_cost(
            benefit=params.M,
            cost=_weighted_cost(column, graph, cfg, model),
            dual_cost=view.claim_cost(column.claims),
            pi_f=pi_f,
        )
        for column in columns
    )

    reduced_cost, priced = price_flight(
        graph, view, pi_f, cfg, params, require_improving=False
    )

    assert priced is not None
    assert reduced_cost == pytest.approx(best, abs=1e-9)
    if turn:
        assert path_turns_valid(priced.cell_path)
        ref_rc, ref_column = pricing._best_column(
            graph, view, pi_f, cfg, params.M, frozenset(), seed=False, incumbent=None,
            model=model,
        )
        assert ref_rc == pytest.approx(best, abs=1e-9)
        assert path_turns_valid(ref_column.cell_path)
