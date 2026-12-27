"""End-to-end contracts for batch column generation and continuous filing."""

from __future__ import annotations

import logging
import time
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from freespace_sim import verify
from freespace_sim.config import SimConfig
from freespace_sim.dss import DSS
from freespace_sim.geometry import CylinderSpec
from freespace_sim.ledger import ReservationLedger
from freespace_sim.mechanism import FCFSMechanism
from freespace_sim.metrics import total_delay_s
from freespace_sim.planner import get_planner, hexgrid as hg
from freespace_sim.planner.colgen.batch import run_batch
from freespace_sim.planner.colgen.params import ColGenParams
from freespace_sim.scenario import scenario_from_requests
from freespace_sim.scenarios import get_scenario, with_overrides
from freespace_sim.scenarios.colgen import COLGEN_USS
from freespace_sim.sim import _wall_aware, run
from freespace_sim.planner.turn_rule import path_turns_valid
from freespace_sim.types import DenialReason, FlightRequest, Terminal, vec


def _point(cell: tuple[int, int], cfg: SimConfig):
    x, y = hg.hex_center(*cell, hg.circumradius(cfg))
    return vec(x, y, cfg.ground_level_m)


def _run_direct_batch(
    requests: list[FlightRequest],
    cfg: SimConfig,
    params: ColGenParams,
    static_terms=(),
):
    ledger = ReservationLedger(cfg)
    terms = tuple(static_terms)
    for center, terminal in terms:
        ledger.register_static_terminal(center, terminal)
    dss = DSS(ledger, FCFSMechanism())
    intents, _stats = run_batch(
        scenario_from_requests(requests),
        cfg,
        ledger,
        dss,
        terms,
        lambda *_args: None,
        None,
        None,
        params=params,
    )
    return intents, ledger


def _max_concurrent(intervals: list[tuple[float, float]]) -> int:
    events = sorted([(start, 1) for start, _end in intervals] + [(end, -1) for _start, end in intervals])
    current = maximum = 0
    for _time, delta in events:
        current += delta
        maximum = max(maximum, current)
    return maximum


def _radial_deliveries(
    hub: tuple[float, float],
    terminal: Terminal,
    count: int,
) -> list[FlightRequest]:
    requests = []
    for flight_id in range(count):
        angle = 2.0 * np.pi * flight_id / count
        destination = vec(
            hub[0] + 2_000.0 * np.cos(angle),
            hub[1] + 2_000.0 * np.sin(angle),
            0.0,
        )
        requests.append(
            FlightRequest(
                flight_id,
                vec(*hub, 0.0),
                destination,
                0.0,
                0.0,
                origin_terminal=terminal,
            )
        )
    return requests


def test_real_crossing_batch_files_every_selected_column():
    cfg = SimConfig(
        planner="colgen",
        flight_levels_m=(100.0,),
        airspace_ceiling_m=125.0,
        region_size_m=(20_000.0, 20_000.0),
        max_ground_delay_s=32.0,
    )
    requests = [
        FlightRequest(1, _point((-4, 0), cfg), _point((4, 0), cfg), 0.0, 0.0),
        FlightRequest(2, _point((0, -4), cfg), _point((0, 4), cfg), 0.0, 0.0),
    ]
    params = ColGenParams(solver="highs", max_air_overrun_hops=0, time_limit_s=30.0)

    intents, _ledger = _run_direct_batch(requests, cfg, params)

    assert len(intents) == len(requests)
    assert all(intent.accepted for intent in intents)
    assert all(intent.denial_reason is DenialReason.NONE for intent in intents)
    assert sorted(total_delay_s(intent, cfg) for intent in intents) == pytest.approx([0.0, 16.0])
    assert verify.find_interflight_conflict(intents, cfg) is None


def test_dp_turn_rule_batch_is_safe_and_worker_count_independent():
    """Production DP with the opt-in strict-turn domain: every pooled column obeys it.

    On this instance the free solve pools and selects a route turning 90 degrees or more,
    so the rule binds. With it, serial and two-worker solves return the same schedule and
    pool, and the schedule remains accepted and collision-free.
    """
    from freespace_sim.planner.colgen.solver import ColGenSolver
    from freespace_sim.planner.colgen.translate import column_to_intent

    # Pin 3.0x air weight so a 1-hop gentle detour (12.0) exceeds the 8.0 s ground-delay cap
    # and the unrestricted round-1 pool includes a >=90-degree turn for turn_below_90 to bind.
    cfg = SimConfig(
        planner="colgen",
        flight_levels_m=(100.0,),
        airspace_ceiling_m=125.0,
        region_size_m=(20_000.0, 20_000.0),
        max_ground_delay_s=8.0,
        cost_air_lateral_per_s=3.0,
    )
    requests = [
        FlightRequest(index + 1, _point(origin, cfg), _point(dest, cfg), 0.0, 0.0)
        for index, (origin, dest) in enumerate((((-3, 0), (3, 0)), ((0, -3), (0, 3)),
                                                ((-3, 3), (3, -3)), ((3, 0), (-3, 0))))
    ]
    params = ColGenParams(solver="highs", max_air_overrun_hops=3, time_limit_s=30.0)
    pools = []
    free = ColGenSolver().solve(
        requests, cfg, (), params,
        on_iteration=lambda state: pools.append(state["master"]) if not pools else None,
    )
    assert any(not path_turns_valid(c.cell_path) for c in pools[0].columns)
    outcomes = []
    for workers in (0, 2):
        masters = []
        result = ColGenSolver().solve(
            requests, cfg, (), replace(params, turn_below_90=True, n_pricing_workers=workers),
            on_iteration=lambda state: masters.append(state["master"]) if not masters else None,
        )
        assert masters and all(path_turns_valid(c.cell_path) for c in masters[0].columns)
        assert result.columns
        by_id = {request.flight_id: request for request in requests}
        intents = [column_to_intent(column, by_id[fid], cfg)
                   for fid, column in result.columns.items()]
        assert all(intent.accepted for intent in intents)
        assert verify.find_interflight_conflict(intents, cfg) is None
        outcomes.append((result.columns, tuple(masters[0].columns)))
    assert outcomes[0] == outcomes[1]
    assert free.columns


def test_colgen_terminal_rows_enforce_pad_capacity():
    cfg = SimConfig(
        planner="colgen",
        region_size_m=(6_000.0, 6_000.0),
        flight_levels_m=(100.0,),
        airspace_ceiling_m=125.0,
        terminal_airspace_always_active=True,
        max_ground_delay_s=64.0,
    )
    hub = (3_000.0, 3_000.0)
    terminal = Terminal("H", capacity=2, radius=180.0)
    requests = _radial_deliveries(hub, terminal, 3)
    params = ColGenParams(solver="highs", max_air_overrun_hops=0, time_limit_s=30.0)

    intents, _ledger = _run_direct_batch(
        requests,
        cfg,
        params,
        ((vec(*hub, 0.0), terminal),),
    )

    assert len(intents) == len(requests)
    assert all(intent.accepted for intent in intents)
    assert sum(intent.ground_delay_s == 0.0 for intent in intents) == terminal.capacity
    dwells = [
        (volume.t_start, volume.t_end)
        for intent in intents
        for volume in intent.volumes or ()
        if volume.terminal_id == terminal.id and isinstance(volume.shape, CylinderSpec)
    ]
    assert dwells
    assert _max_concurrent(dwells) <= terminal.capacity
    assert verify.find_interflight_conflict(
        intents,
        cfg,
        static_terminals=((vec(*hub, 0.0), terminal),),
    ) is None


@pytest.mark.parametrize("shared_hub", [False, True], ids=["crossing", "terminal-pads"])
@pytest.mark.parametrize("backend,lazy,workers,prune_snap,early_return,completion_bounds", [
    ("reference", False, 0, False, False, ()), ("reference", True, 0, False, False, ()),
    ("compiled", False, 0, False, False, ()), ("compiled", True, 0, False, False, ()),
    ("compiled", True, 2, False, False, ()), ("compiled", True, 2, True, False, ()),
    ("reference", True, 0, False, True, ()), ("compiled", True, 0, False, True, ()),
    ("compiled", True, 2, True, True, ()),
    ("compiled", True, 2, True, True, ("arrival", "resource", "selected", "crossing")),
    ("reference", True, 0, True, True, ("arrival", "resource", "selected", "crossing")),
    ("compiled-long24", True, 2, True, True, ()),
    ("compiled-merge12", True, 2, True, True, ()),
    ("compiled-merge240", True, 2, True, True, ()),
    ("compiled-merge12-forward", True, 2, True, True, ()),
    ("compiled-merge12-forward-dp", True, 2, True, True, ()),
    ("compiled-merge240-forward", True, 2, True, True, ()),
    ("compiled-forward", True, 2, True, True, ()),
    ("compiled-merge12-lattice", True, 2, True, True, ()),
    ("compiled-merge240-lattice", True, 2, True, True, ()),
    ("compiled-indexed", True, 2, True, True, ()),
    ("compiled-merge240-indexed", True, 2, True, True, ()),
    ("compiled-merge12-forward-dp-indexed", True, 2, True, True, ()),
    ("compiled-merge12-forward-dp-indexed-turn", True, 2, True, True, ()),
    ("compiled-merge240-indexed-turn", True, 2, True, True, ()),
    ("reference-turn", True, 0, True, True, ()),
], ids=["reference-eager", "reference-lazy", "compiled-eager", "compiled-lazy", "parallel",
        "parallel-pruned-snapped", "early-reference", "early-compiled", "early-parallel", "all-bounds-parallel", "all-bounds-reference",
        "long24-parallel", "merged-12-parallel", "merged-240-parallel",
        "forward-12-parallel", "forward-dp-parallel", "forward-240-parallel", "forward-full-parallel",
        "lattice-12-parallel", "lattice-240-parallel", "indexed-full-parallel",
        "indexed-radius-parallel", "indexed-forward-dp-parallel",
        "turn-indexed-forward-dp-parallel", "turn-indexed-radius-parallel", "turn-reference"])
def test_zeta_prototype_files_full_volume_claims_and_respects_terminal_capacity(
    shared_hub, backend, lazy, workers, prune_snap, early_return, completion_bounds,
):
    """Any-angle selected routes preserve physical safety, objective and terminal capacity."""
    from freespace_sim.planner.colgen.objective import cost_model
    from freespace_sim.planner.colgen.zeta import ZetaOptions
    from freespace_sim.planner.zeta.geometry import reservation_claims
    from freespace_sim.planner.colgen.zeta_solver import solve_zeta

    turn = backend.endswith("-turn")
    backend = backend.removesuffix("-turn")
    native_state_index = backend.endswith("-indexed")
    backend = backend.removesuffix("-indexed")
    forward_dp = backend.endswith("-dp")
    backend = backend.removesuffix("-dp")
    lattice = backend.endswith("-lattice")
    backend = backend.removesuffix("-lattice")
    forward = backend.endswith("-forward")
    backend = backend.removesuffix("-forward")
    restricted = backend.endswith("-long24")
    merge_equivalent = backend in {"compiled-merge12", "compiled-merge240"}
    merged12 = backend.endswith("-merge12")
    radius = 240.0 if backend.endswith("-merge240") else 480.0
    if merge_equivalent:
        backend = "compiled"
    backend = backend.removesuffix("-long24")
    if backend == "compiled":
        pytest.importorskip("numba")
    if native_state_index:
        pytest.importorskip("Cython")
    cfg = SimConfig(
        planner="colgen", flight_levels_m=(100.0,), airspace_ceiling_m=125.0,
        region_size_m=(6000.0, 6000.0), max_ground_delay_s=64.0,
        terminal_airspace_always_active=True, fixed_exit_lanes=True,
    )
    terms = ()
    if shared_hub:
        hub = (3000.0, 3000.0)
        terminal = Terminal("zeta-H", capacity=2, radius=180.0)
        requests = [
            replace(request, dest=vec(
                hub[0] + 720.0 * np.cos(2.0 * np.pi * index / 3),
                hub[1] + 720.0 * np.sin(2.0 * np.pi * index / 3), 0.0,
            ))
            for index, request in enumerate(_radial_deliveries(hub, terminal, 3))
        ]
        terms = ((vec(*hub, 0.0), terminal),)
    else:
        requests = [
            FlightRequest(1, _point((-2, 0), cfg), _point((2, 0), cfg), 0.0, 0.0),
            FlightRequest(2, _point((0, -2), cfg), _point((0, 2), cfg), 0.0, 0.0),
        ]
    params = ColGenParams(
        solver="highs", max_air_overrun_hops=0, time_limit_s=25.0,
        ip_time_limit_s=3.0, ip_reserve_s=4.0, iteration_ip_time_limit_s=0.0,
        n_heuristic_tries=4, n_pricing_workers=workers, turn_below_90=turn,
        # This oracle requires completed pricing in every backend.
        zeta_pricing_gain_stop=0.0,
    )
    options = ZetaOptions(connection_radius_m=radius, max_expansions=1000, max_labels=10000,
                          backend=backend, lazy_successors=lazy, expire_history=prune_snap,
                          history_dominance=prune_snap, arrival_snap_s=float(prune_snap),
                          early_return=early_return, completion_bounds=completion_bounds,
                          connection_mode="hex12" if merged12 else "hex12_long" if restricted else "full",
                          strong_history_dominance=merge_equivalent,
                          merge_equivalent_histories=merge_equivalent,
                          forward_cruise=forward,
                          traversal="forward_dp" if forward_dp else "best_first",
                          lattice_distance_bound=lattice,
                          compiled_loop=merge_equivalent or native_state_index,
                          compiled_history=merge_equivalent,
                          native_state_index=native_state_index, turn_below_90=turn)
    result = solve_zeta(
        requests, cfg, terms, params, options=options,
    )
    assert result.stats["turn_below_90"] is turn
    with pytest.raises(ValueError, match="must agree"):
        solve_zeta(requests, cfg, terms, replace(params, turn_below_90=not turn), options=options)
    if turn:
        assert "turns strictly below 90 degrees" in result.stats["certificate_scope"]
        assert all(path_turns_valid(column.cell_path) for column in result.master.columns)
    if forward:
        assert result.stats["forward_cruise"]
        assert result.stats["certificate_scope"].startswith("forward-only cruise;")
        by_id = {request.flight_id: request for request in requests}
        for fid, column in result.columns.items():
            direction = by_id[fid].dest[:2] - by_id[fid].origin[:2]
            direction = direction / np.linalg.norm(direction)
            for first, last in zip(column.cell_path, column.cell_path[1:]):
                assert np.dot((_point(last, cfg) - _point(first, cfg))[:2], direction) > 1e-8
    if workers:
        sequential = solve_zeta(
            requests, cfg, terms, replace(params, n_pricing_workers=0),
            options=replace(options, native_state_index=False),
        )
        assert result.master.columns == sequential.master.columns
        assert result.columns == sequential.columns
        for key in ("objective_cost", "global_cost_lower_bound", "termination_reason",
                    "pricing_search_complete", "pricing_bound_certified"):
            assert result.stats[key] == sequential.stats[key]
        assert result.stats["pricing_search_complete"]
    if prune_snap:
        unpruned = solve_zeta(
            requests, cfg, terms, replace(params, n_pricing_workers=0),
            options=replace(options, expire_history=False, history_dominance=False,
                            strong_history_dominance=False, merge_equivalent_histories=False),
        )
        for key in ("objective_cost", "global_cost_lower_bound"):
            assert result.stats[key] == pytest.approx(unpruned.stats[key], abs=1e-6)
        assert unpruned.stats["pricing_search_complete"]
        assert result.stats["pricing_bound_certified"] == unpruned.stats["pricing_bound_certified"]
    assert len(result.columns) == len(requests)
    if early_return:
        assert result.stats["pricing_search_complete"]
        assert result.stats["history"][-1]["pricing_complete"]
        assert result.stats["history"][-1]["new_columns"] == 0
    assert result.stats["violated_rows"] == 0
    assert verify.find_interflight_conflict(list(result.intents.values()), cfg, terms) is None
    ledger = ReservationLedger(cfg)
    for center, terminal in terms:
        ledger.register_static_terminal(center, terminal)
    dss = DSS(ledger, FCFSMechanism())
    for intent in result.intents.values():
        assert dss.commit(intent)
    protected = frozenset(terminal.id for _point_, terminal in terms)
    for flight_id, column in result.columns.items():
        intent = result.intents[flight_id]
        assert intent.accepted
        assert column.claims == reservation_claims(
            intent.volumes, cfg, row_index=result.master.row_index,
            protected_terminal_ids=protected,
        )
        assert column.delay_s == pytest.approx(cost_model(cfg, params).intent_cost(intent, cfg))
        for (start, before), (end, after) in zip(intent.centerline, intent.centerline[1:]):
            horizontal = float(np.linalg.norm(end[:2] - start[:2]))
            if horizontal > 1e-8 and abs(float(end[2] - start[2])) < 1e-8:
                speed = horizontal / (after - before)
                assert speed >= cfg.nominal_speed_mps * (1.0 - options.speed_fraction) - 1e-8
                assert speed <= cfg.nominal_speed_mps * (1.0 + options.speed_fraction) + 1e-8
    assert result.stats["global_cost_lower_bound"] <= result.stats["objective_cost"] + 1e-6
    if shared_hub:
        dwells = [
            (volume.t_start, volume.t_end)
            for intent in result.intents.values()
            for volume in intent.volumes
            if volume.terminal_id == terminal.id and isinstance(volume.shape, CylinderSpec)
        ]
        assert _max_concurrent(dwells) <= terminal.capacity


@pytest.mark.parametrize("stop,excess", [
    (reason, bound) for reason in ("cap", "merge", "merge-snap") for bound in (1.0, 1e-6)
] + [("gain_bound", 5e-4)])
@pytest.mark.parametrize("gap_metric", ["cost", "revenue"])
@pytest.mark.parametrize("continue_after_improvement", [False, True])
@pytest.mark.parametrize("early_return", [False, True])
@pytest.mark.parametrize("backend,lazy", [
    ("reference", False), ("reference", True), ("compiled", False), ("compiled", True),
], ids=["reference-eager", "reference-lazy", "compiled-eager", "compiled-lazy"])
def test_zeta_prototype_keeps_incumbent_without_claiming_capped_convergence(
    monkeypatch, continue_after_improvement, early_return, backend, lazy, excess, stop, gap_metric,
):
    """A capped pricing sweep may improve the pool but cannot claim exhaustive convergence.

    A capped sweep whose certified bounds already put the LP within ``lp_gap`` of the
    Lagrangian bound stops on that gap, still without claiming exhaustive convergence.
    A search left open only by its merge allowance (``stop="merge"``) is settled: the
    solve converges, and the widened bound still enters the global lower bound.
    Separate price-rounding uncertainty cannot be absorbed into that merge allowance.
    """
    from freespace_sim.planner.colgen import zeta_solver
    from freespace_sim.planner.colgen.zeta import ZetaOptions
    from freespace_sim.planner.colgen.translate import Column

    if backend == "compiled":
        pytest.importorskip("numba")
    cfg = SimConfig(
        planner="colgen", flight_levels_m=(100.0,), airspace_ceiling_m=125.0,
        max_ground_delay_s=8.0,
    )
    requests = [FlightRequest(1, _point((0, 0), cfg), _point((2, 0), cfg), 0.0, 0.0)]
    params = ColGenParams(
        solver="highs", max_air_overrun_hops=0, time_limit_s=10.0,
        ip_time_limit_s=1.0, ip_reserve_s=2.0, iteration_ip_time_limit_s=0.0,
        gap_metric=gap_metric, lp_gap=0.0 if stop == "gain_bound" else 2e-4,
        zeta_pricing_gain_stop_init=None,
    )
    options = ZetaOptions(backend=backend, lazy_successors=lazy, early_return=early_return)
    fixed: tuple[frozenset, ...] = ()
    if not continue_after_improvement:
        # Hold the middle cell while the zero-delay route needs it, so the optimum departs
        # later and pays ground delay; otherwise the trivial cost >= 0 bound alone puts the LP
        # within lp_gap whatever the pricing bounds say.
        cfg = replace(cfg, max_ground_delay_s=16.0)
        free = zeta_solver.solve_zeta(requests, cfg, (), params, options=options)
        fixed = (frozenset(row for row in free.columns[1].claims if row[1:3] == (1, 0)),)
    real_price = zeta_solver.price_zeta
    calls = 0
    unwidened_bounds = []

    def capped(*args, **kwargs):
        nonlocal calls
        calls += 1
        result = real_price(*args, **kwargs)
        unwidened_bounds.append(result.upper_bound)
        if continue_after_improvement and calls > 1:
            return result
        if stop.startswith("merge"):
            # A merged snapped search can keep this reason even when rounding leaves a
            # separate full-price gap. Only the explicit merge allowance may be settled.
            extra = 1.0 if stop == "merge-snap" else 0.0
            return replace(result, complete=False, reason="merge_uncertainty",
                           upper_bound=result.upper_bound + excess + extra, merge_error_bound=excess)
        return replace(result, complete=False, reason="gain_bound" if stop == "gain_bound" else "test_work_cap",
                       upper_bound=result.upper_bound + excess)

    monkeypatch.setattr(zeta_solver, "price_zeta", capped)
    supplied = None
    if continue_after_improvement:
        params = replace(params, seed_nominal_routes=False, seed_ladder_steps=0)
        supplied = {1: [Column(1, 1, 0, None, None, ((0, 0), (2, 0)), 4.0)]}
    result = zeta_solver.solve_zeta(
        requests, cfg, (), params, options=options, fixed_claims=fixed, seed_columns=supplied,
    )
    assert len(result.columns) == 1
    assert continue_after_improvement or result.stats["objective_cost"] > 0.0
    settled = continue_after_improvement or stop == "merge"
    within_gap = excess < 1e-3 or gap_metric == "revenue"
    if stop == "gain_bound":
        within_gap = False
    if stop == "merge-snap":
        # The extra full-price gap leaves 1 or 2 seconds unproven. The 2-second case
        # exceeds this fixture's revenue-gap threshold as well as its cost threshold.
        within_gap = gap_metric == "revenue" and excess < 1e-3
    expected_stop = "converged" if settled else "lp_gap" if within_gap else "pricing_limit"
    assert result.stats["termination_reason"] == expected_stop
    assert all(row["lp_gap"] == row[f"lp_gap_{gap_metric}"] for row in result.stats["history"])
    assert result.stats["pricing_search_complete"] is settled
    assert result.stats["pricing_bound_certified"] is True
    assert result.stats["capped_searches"] == (stop not in {"merge", "gain_bound"})
    assert result.stats["gain_bound_searches"] == (stop == "gain_bound")
    assert result.stats["merge_allowance_searches"] == stop.startswith("merge")
    assert result.stats["global_cost_lower_bound"] <= result.stats["objective_cost"] + 1e-6
    if stop in {"merge", "gain_bound"} and not continue_after_improvement:
        assert result.stats["global_cost_lower_bound"] == pytest.approx(
            max(0.0, result.stats["history"][0]["lp_cost"] - max(0.0, unwidened_bounds[0] + excess)),
            abs=1e-8,
        )
    if continue_after_improvement:
        assert calls >= 2 and result.columns[1].departure_step == 0


@pytest.mark.parametrize("workers", [0, 2], ids=["serial", "pool"])
@pytest.mark.parametrize("caller_labels", [None, 1], ids=["memory-cap", "tighter-caller-cap"])
def test_zeta_memory_cap_limits_real_searches_and_stops_honestly(workers, caller_labels):
    """The per-search memory cap tightens every search's label limit and never loosens one.

    A budget worth one label caps every real search, in the parent and in pool workers: each
    returns an incomplete but valid bound, so the solve stops on its pricing limit without
    claiming convergence, the global bound stays below the selected cost, and each sweep
    reports its capped searches. A caller's tighter label limit survives a larger budget.
    """
    pytest.importorskip("numba")
    from freespace_sim.planner.colgen import zeta_solver
    from freespace_sim.planner.colgen.zeta import ZetaOptions
    from freespace_sim.planner.colgen.zeta_pool import SEARCH_BYTES_PER_LABEL

    cfg = SimConfig(planner="colgen", flight_levels_m=(100.0,), airspace_ceiling_m=125.0,
                    max_ground_delay_s=16.0)
    requests = [FlightRequest(1, _point((0, 0), cfg), _point((2, 0), cfg), 0.0, 0.0)]
    params = ColGenParams(solver="highs", max_air_overrun_hops=0, time_limit_s=20.0,
                          ip_time_limit_s=1.0, ip_reserve_s=2.0, iteration_ip_time_limit_s=0.0)
    options = ZetaOptions(backend="compiled", lazy_successors=True)
    free = zeta_solver.solve_zeta(requests, cfg, (), params, options=options)
    # Block the free optimum's middle cell so every search has a route left to look for.
    fixed = (frozenset(row for row in free.columns[1].claims if row[1:3] == (1, 0)),)
    budget = SEARCH_BYTES_PER_LABEL * (1 if caller_labels is None else 1_000)
    result = zeta_solver.solve_zeta(
        requests, cfg, (),
        replace(params, n_pricing_workers=workers, zeta_search_memory_bytes=budget),
        options=replace(options, max_labels=caller_labels), fixed_claims=fixed,
    )
    stats = result.stats
    assert stats["search_label_cap"] == 1
    assert stats["termination_reason"] == "pricing_limit"
    assert not stats["pricing_search_complete"] and stats["pricing_bound_certified"]
    assert all(set(row["search_statuses"].values()) == {"search_cap"} for row in stats["history"])
    assert stats["capped_searches"] == sum(row["capped_searches"] for row in stats["history"]) > 0
    assert stats["global_cost_lower_bound"] <= stats["objective_cost"] + 1e-6
    assert len(result.columns) == 1


@pytest.mark.parametrize("phase,failure", [
    ("seed", "worker_lost"), ("seed", "deadline"),
    ("price", "worker_lost"), ("price", "deadline"), ("serial-price", "deadline"),
])
def test_zeta_solver_does_not_certify_a_partial_parallel_sweep(monkeypatch, failure, phase):
    """Partial sweeps keep feasible routes; a last serial deadline also wins over the gap stop."""
    from freespace_sim.planner.colgen import zeta_solver
    from freespace_sim.planner.colgen.zeta import ZetaPricingResult
    from freespace_sim.planner.colgen.zeta_pool import (
        ZetaSeedSweepResult, ZetaSweepResult, build_seed_columns,
    )

    cfg = SimConfig(planner="colgen", flight_levels_m=(100.0,), airspace_ceiling_m=125.0,
                    max_ground_delay_s=8.0)
    requests = [
        FlightRequest(1, _point((0, 0), cfg), _point((2, 0), cfg), 0.0, 0.0),
        FlightRequest(2, _point((5, 0), cfg), _point((7, 0), cfg), 0.0, 0.0),
    ]
    params = ColGenParams(solver="highs", n_pricing_workers=2, max_air_overrun_hops=0,
                          time_limit_s=10.0, ip_time_limit_s=1.0, ip_reserve_s=2.0,
                          iteration_ip_time_limit_s=0.0)
    received = ZetaPricingResult(None, 0.0, 0.0, True, "optimal", 0, 0, 0.0)
    sweep = ZetaSweepResult(((1, received),), False, failure, 0.0, 0.0, 0.0)
    closed = []

    def make_pool(graphs, worker_params):
        """Return one seed or pricing prefix without relying on clock-sensitive scheduling."""
        seeds = tuple((fid, build_seed_columns(graph, worker_params))
                      for fid, graph in sorted(graphs.items()))
        seed_sweep = ZetaSeedSweepResult(
            seeds[:1] if phase == "seed" else seeds,
            phase != "seed", failure if phase == "seed" else None, 0.0, 0.0, 0.0,
        )
        return SimpleNamespace(
            run_seed_sweep=lambda *_args, **_kwargs: seed_sweep,
            run_sweep=lambda *_args, **_kwargs: sweep,
            close=lambda: closed.append(True), setup_s=0.0, close_s=0.0,
            worker_peak_rss_bytes={}, graphs_released=0,
        )

    monkeypatch.setattr(zeta_solver, "ZetaPricingPool", make_pool)
    if phase == "serial-price":
        params = replace(params, n_pricing_workers=0)
        requests = requests[:1]
        monkeypatch.setattr(zeta_solver, "price_zeta", lambda *args, **kwargs: replace(
            received, complete=False, reason="deadline",
        ))
    result = zeta_solver.solve_zeta(requests, cfg, (), params)
    assert bool(closed) is (phase != "serial-price")
    assert len(result.columns) == (1 if phase == "seed" else len(requests))
    assert result.stats["termination_reason"] == ("seed_" if phase == "seed" else "pricing_") + failure
    assert not result.stats["pricing_search_complete"]
    assert result.stats["pricing_bound_certified"] is (phase == "serial-price")
    assert result.stats["global_cost_lower_bound"] == 0.0
    if phase == "seed":
        assert result.stats["history"] == []
    else:
        assert result.stats["history"][0]["search_statuses"] == {
            1: "deadline" if phase == "serial-price" else "optimal",
        }


@pytest.mark.parametrize("workers,status,rounds,post_ip_budget", [
    (0, "OPTIMAL", 1, None), (1, "OPTIMAL", 2, None), (1, "OFF_OPTIMAL_FACE", 1, None),
    (0, None, 1, None), (0, "pricing_deadline", 1, None),
    (0, "OPTIMAL", 1, 0.0), (0, "OPTIMAL", 1, 1.0),
])
def test_zeta_pricing_uses_one_dual_vector_and_its_objective(
    monkeypatch, workers, status, rounds, post_ip_budget,
):
    """Exercise the pricing loop with scripted LPs and offers, including a changed final pool."""
    from freespace_sim.planner.colgen import solver, zeta_solver
    from freespace_sim.planner.colgen.master import (
        BackendDualSelection, BackendLpResult, RestrictedMaster,
    )
    from freespace_sim.planner.colgen.network import RowIndex, RowKey
    from freespace_sim.planner.colgen.translate import Column
    from freespace_sim.planner.colgen.zeta import ZetaPricingResult
    from freespace_sim.planner.colgen.zeta_pool import (
        ZetaSeedResult, ZetaSeedSweepResult, ZetaSweepResult,
    )

    params = ColGenParams(M=100.0, max_iterations=rounds, n_pricing_workers=workers,
                          time_limit_s=10.0, ip_reserve_s=2.0, lp_gap=0.0)
    assert params.min_norm_duals is None
    if status is None:
        params = replace(params, min_norm_duals=False)
    row = RowKey.cell((0, 0), 0, 0)
    seed = Column(1, 1, 0, None, None, ((0, 0), (1, 0)), 30.0, frozenset({row}))
    offer = replace(seed, departure_step=0, delay_s=20.0)
    backend = Mock(flight_ids=(1,))
    backend.name = "gurobi"
    master = RestrictedMaster((1,), RowIndex(), params, backend=backend)
    master.materialize_rows([row])
    clock = Mock(return_value=100.0)
    monkeypatch.setattr(zeta_solver, "time", SimpleNamespace(monotonic=clock))
    monkeypatch.setattr(solver, "time", zeta_solver.time)

    def ordinary_lp():
        """Return the ordinary optimum on the current pool and consume some LP budget."""
        clock.return_value = 108.0 if status == "pricing_deadline" else clock.return_value + 1
        x = np.array([1.0]) if len(master.columns) == 1 else np.array([0.0, 1.0])
        objective = 100.0 - master.columns[-1].delay_s
        return BackendLpResult(objective, {1: objective - 40.0}, {row: 40.0}, x)

    def select(objective):
        """Reallocate price from the capacity row to the flight with a small duality gap."""
        assert backend.time_limit_s == 108.0 - clock()
        if status != "OPTIMAL":
            return BackendDualSelection(status)
        return BackendDualSelection(status, objective + 5e-6, {1: objective + 5e-6}, {row: 0.0})

    def price(duals, pi, known, deadline):
        """Check the dispatched dual pair and return a known reduced-cost bound."""
        objective = 100.0 - known[-1].delay_s
        selected = status == "OPTIMAL"
        assert duals == {row: 0.0 if selected else 40.0}
        assert pi == (objective + 5e-6 if selected else objective - 40.0)
        assert deadline == 108.0
        if offer in known:
            return ZetaPricingResult(None, 0.0, 0.0, True, "no_improvement", 0, 0, 0.0)
        if post_ip_budget is not None:
            clock.return_value = deadline
        rc = 100.0 - offer.delay_s - pi - duals[row]
        return ZetaPricingResult(offer, rc, 12.0, False, "improving_column", 0, 0, 0.0)

    def final_ip(incumbent, *, deadline, **kwargs):
        """Use the IP reserve before a missed final-pool LP can be retried."""
        if post_ip_budget is not None:
            assert backend.solve_lp.call_count == 1 and master.columns == (seed, offer)
            clock.return_value = deadline - post_ip_budget
        return incumbent

    backend.solve_lp.side_effect = ordinary_lp
    backend.select_min_norm_duals.side_effect = select
    monkeypatch.setattr(zeta_solver, "RestrictedMaster", lambda *a, **kw: master)
    monkeypatch.setattr(master, "solve_ip", final_ip)
    graph = Mock()
    graph.canonical_column.side_effect = lambda column, model: column
    graph.intent.return_value = SimpleNamespace(accepted=True)
    monkeypatch.setattr(zeta_solver, "build_flight_graph", lambda *a: None)
    monkeypatch.setattr(zeta_solver, "ZetaGraph", lambda *a: graph)
    monkeypatch.setattr(zeta_solver, "find_interflight_conflict", lambda *a: None)
    seeded = ZetaSeedResult((seed,), None, True, "complete")
    if workers:
        pool = Mock(graphs_released=0, setup_s=0.0, close_s=0.0, worker_peak_rss_bytes={})
        pool.run_seed_sweep.return_value = ZetaSeedSweepResult(((1, seeded),), True, None, 0, 0, 0)
        pool.run_sweep.side_effect = lambda duals, pis, known, forbidden, deadline, **_kw: ZetaSweepResult(
            ((1, price(duals, pis[1], known[1], deadline)),), True, None, 0, 0, 0,
        )
        monkeypatch.setattr(zeta_solver, "ZetaPricingPool", lambda *a: pool)
    else:
        monkeypatch.setattr(zeta_solver, "build_seed_columns", lambda *a: seeded)
        monkeypatch.setattr(zeta_solver, "price_zeta", lambda graph, duals, pi, params, **kw:
                            price(duals, pi, kw["known_columns"], kw["deadline"]))

    cfg = SimConfig()
    request = FlightRequest(1, _point((0, 0), cfg), _point((1, 0), cfg), 0.0, 0.0)
    result = zeta_solver.solve_zeta([request], cfg, (), params)
    stats = result.stats
    first, *rest = stats["history"]
    assert stats["dual_rule"] == ("min_norm" if status else None)
    assert stats["dual_selection_fallbacks"] == int(status == "OFF_OPTIMAL_FACE")
    assert first["dual_selection_status"] == status
    expected_selection = {"OPTIMAL": "min_norm", "OFF_OPTIMAL_FACE": "fallback"}.get(status, "lp")
    assert first["dual_selection"] == expected_selection
    assert first["lp_objective"] == 70.0
    assert first["dual_objective"] == (70.0 + 5e-6 if status == "OPTIMAL" else 70.0)
    if status == "pricing_deadline":
        backend.select_min_norm_duals.assert_not_called()
        assert stats["termination_reason"] == "pricing_deadline"
        assert first["raw_upper_bound"] is None and not stats["pricing_bound_certified"]
        assert result.real_dual_lp.objective == 70.0 and master.columns == (seed,)
        return
    assert backend.select_min_norm_duals.call_count == (rounds if status else 0)
    assert master.columns == (seed, offer)
    assert first["raw_upper_bound"] == first["upper_bound"] == first["dual_objective"] + 12.0
    assert stats["upper_bound"] == (rest[0]["dual_objective"] if rest else first["upper_bound"])
    if post_ip_budget == 0.0:
        assert backend.solve_lp.call_count == 1
        assert result.real_dual_lp is None and stats["real_dual_lp_status"] == "time_limit"
        assert stats["real_dual_lp_objective"] is None and stats["lp_objective"] == 70.0
        return
    assert backend.solve_lp.call_count == 2
    assert stats["lp_objective"] == 80.0
    if status is None:
        assert result.real_dual_lp is None and stats["real_dual_lp_status"] == "not_run"
    else:
        assert stats["real_dual_lp_status"] == "solved"
        assert stats["real_dual_lp_objective"] == result.real_dual_lp.objective == 80.0
        assert result.real_dual_lp.flight_duals == master.flight_duals == {1: 40.0}
        assert result.real_dual_lp.row_duals == master.last_row_duals == {row: 40.0}


class _MissedImprovingDeparture(AssertionError):
    """The master declared convergence while an audited, more valuable departure existed."""


@pytest.mark.xfail(strict=True, raises=_MissedImprovingDeparture,
                   reason="min-norm pricing can stop on the selected dual's residual gap")
def test_zeta_min_norm_convergence_covers_a_better_departure(monkeypatch: pytest.MonkeyPatch) -> None:
    """An accepted dual objective residual can hide a genuine improving route at a zero gap target."""
    pytest.importorskip("gurobipy")
    from freespace_sim.planner.colgen.master import BackendDualSelection, GurobiBackend
    from freespace_sim.planner.colgen.translate import Column
    from freespace_sim.planner.colgen.zeta import ZetaOptions
    from freespace_sim.planner.colgen.zeta_solver import ZetaSolveResult, solve_zeta

    cfg = SimConfig(
        planner="colgen", flight_levels_m=(100.0,), airspace_ceiling_m=125.0,
        max_ground_delay_s=4.0, dt_s=4.0, cost_ground_delay_per_s=1e-6,
    )
    req = FlightRequest(1, _point((0, 0), cfg), _point((1, 0), cfg), 0.0, 0.0)
    delayed = Column(1, 1, 0, None, None, ((0, 0), (1, 0)), 0.0)
    params = ColGenParams(
        solver="gurobi", objective="total_cost", M=100.0, epsilon=1e-6, lp_gap=0.0,
        gap_metric="revenue", ip_gap=0.0, n_pricing_workers=0, seed_nominal_routes=False,
        zeta_pricing_gain_stop=0.0, max_air_overrun_hops=0, min_norm_duals=False,
    )
    options = ZetaOptions(connection_mode="hex12", early_return=True)

    def solve(params: ColGenParams) -> ZetaSolveResult:
        """Start both solves with only the delayed departure in their route pool."""
        return solve_zeta([req], cfg, (), params, options=options, seed_columns={1: [delayed]})

    ordinary = solve(params)
    early = ordinary.columns[1]
    assert early.departure_step == 0 and ordinary.intents[1].accepted
    assert ordinary.stats["lp_objective"] == pytest.approx(params.M, abs=1e-9, rel=0)
    restriction = ordinary.stats["history"][0]["lp_objective"]
    assert params.M - restriction == pytest.approx(4e-6, abs=1e-9)

    def residual(self: GurobiBackend, objective: float) -> BackendDualSelection:
        """Return a feasible pricing vector inside the selector's acceptance tolerance."""
        # Pin just the selector output so a change of Gurobi version cannot mask the case.
        # The backend accepts this 5e-6 residual at an objective near 100 (limit 1e-5).
        pi = objective + 5e-6
        return BackendDualSelection("OPTIMAL", pi, {1: pi}, {})

    monkeypatch.setattr(GurobiBackend, "select_min_norm_duals", residual)
    selected = solve(replace(params, min_norm_duals=True))
    first = selected.stats["history"][0]
    assert first["dual_selection"] == "min_norm" and first["lp_objective"] == restriction
    assert params.M - early.delay_s - first["dual_objective"] < 0
    if (selected.stats["termination_reason"] == "converged"
            and selected.stats["lp_objective"] < params.M - params.epsilon):
        raise _MissedImprovingDeparture(
            f"Declared convergence at {selected.stats['lp_objective']:.9f} "
            f"with upper bound {selected.stats['upper_bound']:.9f}. "
            f"The accepted on-time departure earns {params.M - early.delay_s:.9f}."
        )


class _MissedPricedRoute(AssertionError):
    """The solver certified a route pool whose LP revenue can still increase."""


@pytest.mark.xfail(strict=True, raises=_MissedPricedRoute,
                   reason="a complete pricing sweep can mask the minimum-norm dual objective residual")
def test_zeta_min_norm_convergence_covers_fractional_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    """An exhaustive catalogue isolates the stopping decision with a real Gurobi LP and QP."""
    pytest.importorskip("gurobipy")
    from freespace_sim.planner.colgen import zeta_solver
    from freespace_sim.planner.colgen.network import RowKey
    from freespace_sim.planner.colgen.translate import Column
    from freespace_sim.planner.colgen.zeta import ZetaPricingResult
    from freespace_sim.planner.colgen.zeta_pool import ZetaSeedResult

    params = ColGenParams(solver="gurobi", min_norm_duals=True, gap_metric="revenue",
                          lp_gap=0.0, ip_gap=0.0, zeta_pricing_gain_stop=0.0)
    cfg = SimConfig()
    last = 19
    requests = [FlightRequest(i, _point((0, 0), cfg), _point((1, 0), cfg), 0.0, 0.0)
                for i in range(last + 1)]
    claims = {(i, k): set() for i in range(last + 1) for k in (0, 1)}

    def share_cell(cell: int, routes: list[tuple[int, int]]) -> None:
        """Give exactly these routes the same unit-capacity cell-time reservation."""
        for route in routes:
            claims[route].add(RowKey.cell((cell, 0), 0, 0))

    # If x_i is the fraction using option 1, these conflicts impose x_0 <= x_1
    # and x_i + x_(i+1) <= x_(i+2). Hence at optimum x_0 = 1/4181 < 0.001.
    share_cell(0, [(0, 1), (1, 0)])
    for i in range(last - 2):
        share_cell(i + 1, [(i, 1), (i + 1, 1), (i + 2, 0)])
    share_cell(last - 1, [(0, 1), (last, 1)])
    penalties = {(0, 0): 10.0, (last, 0): 8.0}
    seeds = {i: tuple(Column(i, k, 0, None, None, ((0, 0), (1, 0)),
                             penalties.get((i, k), 0.0), frozenset(claims[i, k]))
                      for k in (0, 1)) for i in range(last + 1)}
    # The last flight can replace its 8-point fallback at 7.6, saving 0.4/4181 overall.
    extra = replace(seeds[last][0], departure_step=2, delay_s=7.6)

    def price(graph: SimpleNamespace, rows: dict[RowKey, float], pi: float,
              params: ColGenParams, **_kwargs) -> ZetaPricingResult:
        """Compute the exact best reduced cost over every route in this catalogue."""
        routes = seeds[graph.flight_id] + ((extra,) if graph.flight_id == last else ())
        scored = [(params.M - c.delay_s - pi - sum(rows.get(r, 0.0) for r in c.claims), c)
                  for c in routes]
        gain, best = max(scored, key=lambda item: item[0])
        return ZetaPricingResult(best if gain > params.epsilon else None, gain, gain,
                                 True, "optimal", 0, 0, 0.0)

    monkeypatch.setattr(zeta_solver, "build_flight_graph", lambda request, *_: request)
    monkeypatch.setattr(zeta_solver, "ZetaGraph", lambda request, *_: SimpleNamespace(
        flight_id=request.flight_id, canonical_column=lambda c, _: c,
        intent=lambda _: SimpleNamespace(accepted=True)))
    monkeypatch.setattr(zeta_solver, "build_seed_columns", lambda g, *_: ZetaSeedResult(
        seeds[g.flight_id], None, True, "complete"))
    monkeypatch.setattr(zeta_solver, "price_zeta", price)
    monkeypatch.setattr(zeta_solver, "find_interflight_conflict", lambda *_: None)
    result = zeta_solver.solve_zeta(requests, cfg, (), params)
    claimed = result.stats["lp_objective"]
    result.master.add_column(extra)
    best, _, _ = result.master.solve_lp()
    if result.stats["termination_reason"] == "converged" and best > claimed + params.epsilon:
        raise _MissedPricedRoute(f"Reported convergence at {claimed:.9f}. "
                                 f"One available column raises the LP to {best:.9f}.")


def test_zeta_min_norm_requires_a_gurobi_master():
    """Reject an explicit non-Gurobi request while keeping non-Gurobi defaults unblocked."""
    from freespace_sim.planner.colgen.zeta_solver import solve_zeta

    fallback = solve_zeta([], SimConfig(), (), ColGenParams(solver="highs"))
    assert fallback.stats["dual_rule"] is None
    with pytest.raises(ValueError, match="min_norm_duals needs the Gurobi backend"):
        solve_zeta([], SimConfig(), (), ColGenParams(solver="highs", min_norm_duals=True))


def test_budget_denial_is_not_logged_as_a_covering_bug(caplog):
    cfg = SimConfig(
        planner="colgen",
        region_size_m=(6_000.0, 6_000.0),
        flight_levels_m=(100.0,),
        airspace_ceiling_m=125.0,
        terminal_airspace_always_active=True,
        max_ground_delay_s=0.0,
    )
    hub = (3_000.0, 3_000.0)
    terminal = Terminal("H", capacity=1, radius=180.0)
    requests = _radial_deliveries(hub, terminal, 2)
    params = ColGenParams(solver="highs", max_air_overrun_hops=0, time_limit_s=30.0)
    caplog.set_level(logging.ERROR, logger="freespace_sim.planner.colgen.batch")

    intents, _ledger = _run_direct_batch(
        requests,
        cfg,
        params,
        ((vec(*hub, 0.0), terminal),),
    )

    reasons = Counter(intent.denial_reason for intent in intents)
    assert reasons == Counter({DenialReason.NONE: 1, DenialReason.BUDGET_EXCEEDED: 1})
    assert "covering bug" not in caplog.text


def test_colgen_is_wall_aware_and_customer_batch_needs_no_terminal_walls():
    assert _wall_aware(get_planner("colgen"))
    cfg = SimConfig(
        planner="colgen",
        flight_levels_m=(100.0,),
        airspace_ceiling_m=125.0,
        region_size_m=(4_000.0, 4_000.0),
        terminal_airspace_always_active=False,
        max_ground_delay_s=0.0,
    )
    request = FlightRequest(1, vec(500.0, 500.0, 0.0), vec(2_500.0, 500.0, 0.0), 0.0, 0.0)

    intents, _ledger = _run_direct_batch(
        [request],
        cfg,
        ColGenParams(solver="highs", max_air_overrun_hops=0),
    )

    assert len(intents) == 1 and intents[0].accepted


def test_colgen_test_fast_real_batch_smoke():
    spec = with_overrides(
        get_scenario("colgen_test"),
        planner="colgen",
        horizon_s=600.0,
        demand_duration_s=4.0,
    )
    cfg = replace(spec.config(), max_ground_delay_s=64.0)
    demand = spec.demand_model()
    requests = demand.generate(cfg, np.random.default_rng(cfg.seed))
    assert 0 < len(requests) <= 20
    params = ColGenParams(
        solver="highs",
        max_air_overrun_hops=0,
        max_iterations=10,
        time_limit_s=30.0,
    )

    result = run(cfg, requests=requests, demand=demand, progress=False, planner_params=params)

    assert result.verified
    assert len(result.intents) == len(requests)
    assert all(intent.accepted for intent in result.intents)
    # No ground-delay assertion: colgen_test is one-way now, halving the load its lam_per_uss was
    # calibrated for, so at the old λ nothing is held. Restoring it needs the scenario re-tuned.
    assert not {
        DenialReason.CONFLICT_FILED,
        DenialReason.CONFLICT_AT_COMMIT,
    }.intersection(intent.denial_reason for intent in result.intents)


@pytest.mark.slow
def test_colgen_not_worse_than_astar_on_full_colgen_test():
    spec = with_overrides(get_scenario("colgen_test"), planner="colgen")
    cfg = spec.config()
    demand = spec.demand_model()
    requests = demand.generate(cfg, np.random.default_rng(cfg.seed))

    # `solver="highs"` rather than the "auto" default: the two backends return different
    # optimal dual vertices of a degenerate master, and on this world Gurobi's close the
    # revenue gap at iteration 1 where HiGHS's run to the budget. HiGHS is always available
    # (SciPy), so pinning it makes the assertions below mean the same thing everywhere;
    # `test_backend_parity` exercises Gurobi.
    solver_time_limit_s = 100.0
    colgen = run(
        cfg,
        requests=requests,
        demand=demand,
        progress=False,
        planner_params=ColGenParams(solver="highs", time_limit_s=solver_time_limit_s),
    )
    astar = run(replace(cfg, planner="astar"), requests=requests, demand=demand, progress=False)

    assert colgen.verified
    assert len(colgen.accepted) == len(requests)
    assert not colgen.denied
    stats = colgen.planner_stats
    assert stats["termination_reason"] in {
        "time_limit",
        "lp_gap",
        "heuristic_gap",
        "no_improving_columns",
        "no_new_columns",
        "iteration_limit",
        "ip_not_proven",
    }
    assert stats["time_limit_overrun_s"] < 0.25 * solver_time_limit_s, (
        f"solve ran {stats['elapsed_s']:.1f}s against a {solver_time_limit_s:.1f}s cap; "
        "a single synchronous geometry/backend call cannot be preempted, so a small "
        "overrun is expected and a large one means a stage stopped checking its deadline"
    )

    terminal_capacity = spec.demand.pads_per_hub[COLGEN_USS]
    by_terminal: dict[object, list[tuple[float, float]]] = {}
    for intent in colgen.accepted:
        for volume in intent.volumes or ():
            if volume.terminal_id is not None and isinstance(volume.shape, CylinderSpec):
                by_terminal.setdefault(volume.terminal_id, []).append(
                    (volume.t_start, volume.t_end)
                )
    assert len(by_terminal) >= 2
    assert all(
        _max_concurrent(intervals) <= terminal_capacity for intervals in by_terminal.values()
    )

    assert astar.verified
    assert len(astar.accepted) == len(requests)
    astar_delay = sum(total_delay_s(intent, astar.config) for intent in astar.accepted)
    colgen_delay = sum(total_delay_s(intent, colgen.config) for intent in colgen.accepted)

    assert astar_delay > 0.0
    assert colgen_delay <= astar_delay * 1.05


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(5))
def test_colgen_small_hub_seed_sweep_has_no_filing_denials(seed):
    spec = with_overrides(
        get_scenario("colgen_test"),
        planner="colgen",
        seed=seed,
        horizon_s=600.0,
        demand_duration_s=12.0,
        demand_overrides={"radius_m": {COLGEN_USS: 600.0}},
    )
    cfg = replace(spec.config(), max_ground_delay_s=64.0)
    demand = spec.demand_model()
    requests = demand.generate(cfg, np.random.default_rng(seed))
    assert requests
    params = ColGenParams(
        solver="highs",
        max_air_overrun_hops=0,
        max_iterations=10,
        time_limit_s=30.0,
    )

    result = run(cfg, requests=requests, demand=demand, progress=False, planner_params=params)

    assert result.verified
    assert len(result.accepted) == len(requests)
    assert not result.denied


def test_solve_zeta_detour_micro_ladder_serial_pool_parity() -> None:
    """Detour micro-ladders synthesize conflict-free adjacent departure shifts identically across serial/pool."""
    from freespace_sim.planner.colgen.zeta import ZetaOptions
    from freespace_sim.planner.colgen.zeta_solver import solve_zeta

    cfg = SimConfig(
        planner="colgen",
        flight_levels_m=(100.0,),
        airspace_ceiling_m=125.0,
        region_size_m=(10_000.0, 10_000.0),
        dt_s=4.0,
        max_ground_delay_s=64.0,
        max_detour_factor=2.5,
        terminal_airspace_always_active=True,
        fixed_exit_lanes=True,
    )

    def pt(cell: tuple[int, int]):
        """Center test coordinates safely inside the 10 km x 10 km box."""
        p = _point(cell, cfg)
        return vec(p[0] + 5_000.0, p[1] + 5_000.0, p[2])

    requests = [
        FlightRequest(1, pt((0, 0)), pt((6, 0)), 0.0, 0.0),
        FlightRequest(2, pt((3, -3)), pt((3, 3)), 0.0, 0.0),
        FlightRequest(3, pt((3, -4)), pt((3, 4)), 0.0, 0.0),
    ]
    base_params = ColGenParams(
        solver="highs",
        seed_ladder_steps=0,
        max_air_overrun_hops=2,
        max_iterations=4,
        time_limit_s=30.0,
        zeta_pricing_gain_stop=0.0,
        turn_below_90=False,
    )
    opts = ZetaOptions(backend="reference", connection_mode="hex12", arrival_snap_s=1.0, turn_below_90=False)

    no_ladder = solve_zeta(requests, cfg, (), replace(base_params, zeta_detour_ladder_steps=0, n_pricing_workers=0), options=opts)
    serial = solve_zeta(requests, cfg, (), replace(base_params, zeta_detour_ladder_steps=3, n_pricing_workers=0), options=opts)
    pooled = solve_zeta(requests, cfg, (), replace(base_params, zeta_detour_ladder_steps=3, n_pricing_workers=2), options=opts)

    assert serial.stats["served"] == 3 and pooled.stats["served"] == 3
    assert serial.stats["collision_pair"] is None and pooled.stats["collision_pair"] is None
    assert serial.stats["detour_ladder_columns"] > 0
    assert serial.stats["global_bound_valid"] and pooled.stats["global_bound_valid"]
    assert serial.columns == pooled.columns
    assert serial.master.columns == pooled.master.columns
    assert serial.stats["objective_cost"] < no_ladder.stats["objective_cost"]


@pytest.mark.parametrize("submip_solver", ["highs", "gurobi"])
def test_bc_round_heuristic_swaps_chains_and_submip_public_api(submip_solver: str) -> None:
    """BC rounding resolves 2-flight traps, multi-blocker chains, and >8-blocker/high-density sub-MIPs."""
    from collections.abc import Mapping
    from freespace_sim.planner.colgen.master import RestrictedMaster, _GurobiUnavailable
    from freespace_sim.planner.colgen.network import RowIndex, RowKey
    from freespace_sim.planner.colgen.translate import Column

    if submip_solver == "gurobi":
        pytest.importorskip("gurobipy")

    def _make_master(
        fids: tuple[int, ...],
        row_idx: RowIndex,
        *,
        solver: str = "highs",
        joint_limit_s: float = 0.5,
        fixed_loads: Mapping[RowKey, int] | None = None,
    ) -> RestrictedMaster:
        """Construct a RestrictedMaster, skipping cleanly if a local Gurobi license is absent."""
        p = ColGenParams(
            solver=solver,
            M=1000.0,
            zeta_rounding_mode="bc",
            n_heuristic_tries=4,
            lns_joint_time_limit_s=joint_limit_s,
        )
        try:
            return RestrictedMaster(fids, row_idx, p, fixed_loads=fixed_loads)
        except _GurobiUnavailable as exc:
            pytest.skip(str(exc))

    # 9-blocker conflict (>8 blockers triggers Stage-2 sub-MIP fallback on both HiGHS and Gurobi):
    # Flight 0 needs 9 rows held by Flights 1..9, each having a costlier detour row.
    sub_fids = tuple(range(10))
    sub_rows = tuple(RowKey.cell(10 + i, 0, 0, 1) for i in range(9))
    sub_alts = tuple(RowKey.cell(20 + i, 0, 0, 2) for i in range(9))
    sub_cols = [Column(0, 0, 0, None, None, ((0, 0), (9, 0)), 2.0, frozenset(sub_rows))]
    for i in range(9):
        sub_cols.append(Column(i + 1, 0, 0, None, None, ((i, 0), (i + 1, 0)), 1.0, frozenset({sub_rows[i]})))
        sub_cols.append(Column(i + 1, 2, 0, None, None, ((i, 0), (i + 2, 0)), 6.0, frozenset({sub_alts[i]})))
    x_sub = np.array([0.0] + [1.0, 0.0] * 9)

    m_sub = _make_master(sub_fids, RowIndex(), solver=submip_solver)
    m_sub.add_columns(sub_cols)
    m_sub.materialize_rows((*sub_rows, *sub_alts))
    bc_sub = m_sub.bc_round_heuristic(x_sub, np.random.default_rng(0), n_tries=2)
    assert m_sub.is_claim_feasible(bc_sub)
    assert len(bc_sub) == 10 and 0 in bc_sub
    assert m_sub.last_bc_round_stats["submip_repaired"] == 1

    if submip_solver != "highs":
        return

    # Following DP's lns_joint_time_limit_s=0.0 precedent disables the Stage-2 joint sub-MIP.
    m_no_joint = _make_master(sub_fids, RowIndex(), joint_limit_s=0.0)
    m_no_joint.add_columns(sub_cols)
    m_no_joint.materialize_rows((*sub_rows, *sub_alts))
    bc_no_joint = m_no_joint.bc_round_heuristic(x_sub, np.random.default_rng(0), n_tries=2)
    assert m_no_joint.is_claim_feasible(bc_no_joint)
    assert m_no_joint.last_bc_round_stats["submip_repaired"] == 0

    # 2-flight greedy trap resolved by alpha-quantile + 2-flight unblocking polish.
    hub = Terminal("bc_hub", capacity=1, radius=180.0)
    row_index = RowIndex()
    row_index.register_terminal(hub)
    master = _make_master((1, 2), row_index)
    r_contended = RowKey.cell(0, 1, 0, 1)
    r_alt_a = RowKey.cell(0, 1, 1, 2)
    r_high_delay_b = RowKey.cell(0, 2, 0, 6)
    c_a_trap = Column(1, 0, 0, None, None, ((0, 0), (1, 0)), 1.0, frozenset({r_contended}))
    c_a_alt = Column(1, 1, 0, None, None, ((0, 0), (1, 1), (1, 0)), 3.0, frozenset({r_alt_a}))
    c_b_best = Column(2, 0, 0, None, None, ((1, -1), (1, 0)), 1.0, frozenset({r_contended}))
    c_b_worst = Column(2, 5, 0, None, None, ((1, -1), (2, 0)), 25.0, frozenset({r_high_delay_b}))
    master.add_columns((c_a_trap, c_a_alt, c_b_best, c_b_worst))
    master.materialize_rows((r_contended, r_alt_a, r_high_delay_b))
    shipped = ColGenParams()
    assert shipped.zeta_rounding_mode == "bc"
    assert shipped.zeta_detour_ladder_steps == 3
    assert shipped.zeta_pricing_gain_stop_init == 1.0
    assert shipped.zeta_columns_per_flight is None and shipped.columns_per_flight == 1
    bc_sel = master.bc_round_heuristic(
        np.array([0.55, 0.45, 0.50, 0.50]),
        np.random.default_rng(0),
        n_tries=4,
        deadline=time.perf_counter() + 5.0,
    )
    assert master.is_claim_feasible(bc_sel)
    assert bc_sel == {1: c_a_alt, 2: c_b_best}
    assert master.last_bc_round_stats["served"] == 2
    assert master.last_bc_round_stats["best_cost"] == pytest.approx(4.0)

    # Multi-blocker + 1-hop ejection chain (4 flights, including a zero-claim alternate column).
    m_chain = _make_master((1, 2, 3, 4), RowIndex())
    r1 = RowKey.cell(0, 1, 0, 1)
    r2 = RowKey.cell(0, 2, 0, 1)
    r3 = RowKey.cell(0, 3, 0, 1)
    r_free = RowKey.cell(0, 9, 0, 5)
    c1_blk = Column(1, 0, 0, None, None, ((0, 0), (1, 0)), 1.0, frozenset({r1}))
    c1_hop = Column(1, 1, 0, None, None, ((0, 0), (3, 0)), 5.0, frozenset({r3}))
    c2_blk = Column(2, 0, 0, None, None, ((1, 0), (2, 0)), 1.0, frozenset({r2}))
    c2_alt = Column(2, 2, 0, None, None, ((1, 0), (9, 0)), 8.0, frozenset({r_free}))
    c3_only = Column(3, 0, 0, None, None, ((0, 0), (2, 0)), 2.0, frozenset({r1, r2}))
    c4_blk = Column(4, 0, 0, None, None, ((3, 0), (4, 0)), 1.0, frozenset({r3}))
    c4_alt = Column(4, 2, 0, None, None, ((3, 0), (9, 0)), 7.0, frozenset())
    m_chain.add_columns((c1_blk, c1_hop, c2_blk, c2_alt, c3_only, c4_blk, c4_alt))
    m_chain.materialize_rows((r1, r2, r3, r_free))
    x_chain = np.array([1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0])
    assert len(m_chain.round_heuristic(x_chain, np.random.default_rng(0), n_tries=4)) == 3
    bc_chain = m_chain.bc_round_heuristic(x_chain, np.random.default_rng(0), n_tries=4)
    assert m_chain.is_claim_feasible(bc_chain)
    assert len(bc_chain) == 4 and bc_chain[3] == c3_only

    # High-density public-API regressions:
    # (a) 50 unserved flights (> max_neighborhood=48): 49 dead-end 9-blocker unserved flights
    #     ordered ahead of Flight 49 must not starve Flight 49 or its 9 movable blockers (100..108),
    #     whose only residual-feasible escape sits at tail column index #35 (>32).
    r_locked = tuple(RowKey.cell(200 + i, 0, 0, 1) for i in range(9))
    r_freeable = tuple(RowKey.cell(300 + i, 0, 0, 1) for i in range(9))
    r_escape = tuple(RowKey.cell(400 + i, 0, 0, 2) for i in range(9))
    r_fixed_occ = tuple(RowKey.cell(500 + j, 0, 0, 3) for j in range(34))
    hd_fids = (*range(50), *range(100, 109), *range(200, 209))
    m_hd = _make_master(hd_fids, RowIndex(), fixed_loads=Counter(r_fixed_occ))
    hd_x: list[float] = []
    for u in range(49):
        m_hd.add_column(Column(u, 0, 0, None, None, ((u, 0), (u + 1, 0)), 2.0, frozenset(r_locked)))
        hd_x.append(0.0)
    m_hd.add_column(Column(49, 0, 0, None, None, ((49, 0), (50, 0)), 2.0, frozenset(r_freeable)))
    hd_x.append(0.0)
    for k in range(9):
        b_fid = 100 + k
        m_hd.add_column(Column(b_fid, 0, 0, None, None, ((b_fid, 0), (b_fid + 1, 0)), 1.0, frozenset({r_freeable[k]})))
        hd_x.append(1.0)
        for j in range(34):
            m_hd.add_column(
                Column(b_fid, 1 + j, 0, None, None, ((b_fid, 0), (b_fid + 2, j)), 5.0 + 0.1 * j, frozenset({r_fixed_occ[j]}))
            )
            hd_x.append(0.0)
        m_hd.add_column(Column(b_fid, 40, 0, None, None, ((b_fid, 0), (b_fid + 3, 0)), 15.0, frozenset({r_escape[k]})))
        hd_x.append(0.0)
    for k in range(9):
        l_fid = 200 + k
        m_hd.add_column(Column(l_fid, 0, 0, None, None, ((l_fid, 0), (l_fid + 1, 0)), 0.0, frozenset({r_locked[k]})))
        hd_x.append(1.0)
    m_hd.materialize_rows((*r_locked, *r_freeable, *r_escape, *r_fixed_occ))
    bc_hd = m_hd.bc_round_heuristic(np.asarray(hd_x), np.random.default_rng(0), n_tries=2)
    assert m_hd.is_claim_feasible(bc_hd)
    assert 49 in bc_hd and len(bc_hd) == 19
    assert m_hd.last_bc_round_stats["submip_repaired"] == 1

    # (b) Flight 9 has both a 9-blocker route (rows held by Flights 0..8) and a free tail column
    #     at index #35 past 34 blocked columns: CSR polish finds Flight 9's tail escape or sub-MIP
    #     jointly displaces Flights 0..8 so all 10 flights are served.
    big_fids = tuple(range(10))
    m_big = _make_master(big_fids, RowIndex())
    r_blk9 = tuple(RowKey.cell(600 + i, 0, 0, 1) for i in range(9))
    r_det9 = tuple(RowKey.cell(700 + i, 0, 0, 2) for i in range(9))
    r_tail_free = RowKey.cell(750, 0, 0, 4)
    m_big.add_column(Column(9, 0, 0, None, None, ((9, 0), (9, 9)), 2.0, frozenset(r_blk9)))
    for j in range(1, 35):
        m_big.add_column(Column(9, j, 0, None, None, ((9, 0), (9, 10 + j)), 3.0 + 0.1 * j, frozenset({r_blk9[0], r_blk9[1]})))
    m_big.add_column(Column(9, 36, 0, None, None, ((9, 0), (9, 99)), 20.0, frozenset({r_tail_free})))
    for i in range(9):
        m_big.add_column(Column(i, 0, 0, None, None, ((i, 0), (i + 1, 0)), 1.0, frozenset({r_blk9[i]})))
        m_big.add_column(Column(i, 1, 0, None, None, ((i, 0), (i + 2, 0)), 6.0, frozenset({r_det9[i]})))
    m_big.materialize_rows((*r_blk9, *r_det9, r_tail_free))
    bc_big = m_big.bc_round_heuristic(
        np.array([0.0] * 36 + [1.0, 0.0] * 9), np.random.default_rng(0), n_tries=2,
    )
    assert m_big.is_claim_feasible(bc_big)
    assert len(bc_big) == 10 and 9 in bc_big


@pytest.mark.parametrize("n_workers", [0, 2])
def test_solve_zeta_bc_rounding_stats_workers_and_ip_budget(
    n_workers: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """solve_zeta in bc mode records stats across serial/pool workers and preserves final IP budget."""
    from freespace_sim.planner.colgen import zeta_solver
    from freespace_sim.planner.colgen.master import RestrictedMaster
    from freespace_sim.planner.colgen.zeta import ZetaOptions
    from freespace_sim.planner.colgen.zeta_solver import solve_zeta

    cfg = SimConfig(
        planner="colgen",
        flight_levels_m=(100.0,),
        airspace_ceiling_m=125.0,
        region_size_m=(8_000.0, 8_000.0),
        max_ground_delay_s=16.0,
        terminal_airspace_always_active=True,
    )

    def pt(cell: tuple[int, int]):
        """Place test flights well inside the 8 km x 8 km region."""
        p = _point(cell, cfg)
        return vec(p[0] + 4_000.0, p[1] + 4_000.0, p[2])

    requests = [
        FlightRequest(1, pt((0, 0)), pt((3, 0)), 0.0, 0.0),
        FlightRequest(2, pt((0, 0)), pt((3, 0)), 0.0, 0.0),
    ]
    base_params = ColGenParams(
        solver="highs",
        max_air_overrun_hops=0,
        max_iterations=2,
        time_limit_s=20.0,
        n_pricing_workers=n_workers,
        turn_below_90=False,
    )
    opts = ZetaOptions(backend="reference", connection_mode="hex12", turn_below_90=False)
    zres = solve_zeta(requests, cfg, (), base_params, options=opts)
    assert zres.stats["zeta_rounding_mode"] == "bc"
    assert zres.stats["zeta_detour_ladder_steps"] == 3
    assert zres.stats["columns_per_flight"] == 3
    assert zres.stats["zeta_columns_per_flight"] is None
    assert zres.stats["zeta_pricing_gain_stop_init"] == 1.0
    assert zres.stats["bc_heuristic_cost"] is not None
    assert zres.stats["legacy_round_heuristic_cost"] is not None
    assert zres.stats["legacy_best_incumbent_cost"] is not None
    assert zres.stats["pre_ip_incumbent_cost"] <= zres.stats["legacy_best_incumbent_cost"] + 1e-9
    assert zres.stats["collision_pair"] is None and zres.stats["violated_rows"] == 0

    if n_workers == 0:
        single_col_res = solve_zeta(
            requests,
            cfg,
            (),
            replace(base_params, zeta_columns_per_flight=1),
            options=opts,
        )
        assert single_col_res.stats["columns_per_flight"] == 1
        assert single_col_res.stats["zeta_columns_per_flight"] == 1
        assert single_col_res.stats["extra_columns"] == 0
        # M1 regression: even when bc_budget_s is tiny (~1 ms, e.g. large ip_reserve_s leaving
        # almost nothing between pricing completion and the reserved IP floor), bc_round_heuristic
        # respects its deadline and master.solve_ip still runs with positive remaining budget.
        ip_calls: list[float] = []
        orig_solve_ip = RestrictedMaster.solve_ip

        def _spy_solve_ip(self: RestrictedMaster, *args: object, **kwargs: object):
            rem = float(kwargs["deadline"]) - time.monotonic()  # type: ignore[arg-type]
            ip_calls.append(rem)
            return orig_solve_ip(self, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(RestrictedMaster, "solve_ip", _spy_solve_ip)
        orig_bc = RestrictedMaster.bc_round_heuristic

        def _tight_bc(self: RestrictedMaster, x_vec, rng_obj, *a, **kw):
            # Clamp BC's own deadline to +0.5 ms to exercise strict deadline adherence.
            kw["deadline"] = time.perf_counter() + 0.0005
            return orig_bc(self, x_vec, rng_obj, *a, **kw)

        monkeypatch.setattr(RestrictedMaster, "bc_round_heuristic", _tight_bc)
        warm_calls = [0]
        import freespace_sim.planner.colgen.bc_rounding as bc_mod

        orig_warm = bc_mod.warm_bc_rounding_kernels

        def _count_warm() -> None:
            warm_calls[0] += 1
            orig_warm()

        monkeypatch.setattr(bc_mod, "warm_bc_rounding_kernels", _count_warm)
        tight_res = zeta_solver.solve_zeta(
            requests,
            cfg,
            (),
            replace(base_params, time_limit_s=5.0, ip_reserve_s=2.0),
            options=opts,
        )
        assert warm_calls[0] == 1
        assert len(ip_calls) == 1 and ip_calls[0] >= 1.5
        assert tight_res.stats["ip_status"] != "not_run"


def test_solve_zeta_adaptive_gain_stop_decay_to_floor_and_dp_ip_gap() -> None:
    """Adaptive gain_stop decays across >=3 rounds, reaches floor before pricing_limit, and matches DP ip_gap."""
    from freespace_sim.planner.colgen.zeta import ZetaOptions
    from freespace_sim.planner.colgen.zeta_solver import solve_zeta

    cfg = SimConfig(
        planner="colgen",
        flight_levels_m=(100.0,),
        airspace_ceiling_m=125.0,
        region_size_m=(10_000.0, 10_000.0),
        max_ground_delay_s=16.0,
        terminal_airspace_always_active=True,
    )

    def pt(cell: tuple[int, int]):
        """Center test coordinates inside the 10 km x 10 km region."""
        p = _point(cell, cfg)
        return vec(p[0] + 5_000.0, p[1] + 5_000.0, p[2])

    # 3 crossing flights with seed_ladder_steps=0 force multiple improving CG rounds AND also
    # trigger M3 in round 1 when zeta_pricing_gain_stop_init (500.0) exceeds every route's gain:
    # round 1 gets 0 proposals due to gain_bound, round 2 decays without LP re-solve, and round 3
    # reaches the floor instead of aborting early with "pricing_limit".
    requests = [
        FlightRequest(1, pt((0, 0)), pt((5, 0)), 0.0, 0.0),
        FlightRequest(2, pt((0, 0)), pt((5, 0)), 0.0, 0.0),
        FlightRequest(3, pt((2, -2)), pt((2, 2)), 0.0, 0.0),
    ]
    params = ColGenParams(
        solver="highs",
        gap_metric="cost",
        seed_ladder_steps=0,
        lp_gap=0.0,
        ip_gap=0.02,
        min_iterations=3,
        max_iterations=5,
        max_air_overrun_hops=1,
        time_limit_s=30.0,
        n_pricing_workers=0,
        turn_below_90=False,
        zeta_pricing_gain_stop=0.05,
        zeta_pricing_gain_stop_init=500.0,
        zeta_pricing_gain_stop_decay=0.01,
    )
    opts = ZetaOptions(backend="reference", connection_mode="hex12", turn_below_90=False)
    result = solve_zeta(requests, cfg, (), params, options=opts)

    history = result.stats["history"]
    gains = [row["gain_stop"] for row in history]
    assert len(gains) >= 3
    assert gains[0] == pytest.approx(500.0)
    assert gains[1] == pytest.approx(5.0)
    assert gains[2] == pytest.approx(0.05)
    # Round 1 had gain_stop=500.0 > max possible gain (~M or delay savings? Wait: check M=10000 vs seed),
    # and solve_zeta did NOT exit prematurely with "pricing_limit" while above floor 0.05.
    assert result.stats["termination_reason"] != "pricing_limit"

    # Explicit M3 regression with connection_radius_m=150.0 (multi-hop edges on (0, 0) -> (5, 0)),
    # endpoint_dp_check=False, and M=50.0 so round-1 gain_stop=200.0 exceeds every label's
    # certified_upper (<= 50.0), guaranteeing 0 proposals and gain_bound_searches > 0 in round 1:
    # solve_zeta must decay to floor 0.05 without redundant LP re-solves and find the improving
    # columns rather than stopping at round 1 with "pricing_limit".
    m3_opts = replace(opts, connection_mode="full", connection_radius_m=150.0, early_return=True, endpoint_dp_check=False)
    m3_params = replace(
        params,
        M=50.0,
        max_iterations=6,
        zeta_pricing_gain_stop=0.05,
        zeta_pricing_gain_stop_init=200.0,
        zeta_pricing_gain_stop_decay=0.10,
    )
    m3_res = solve_zeta(requests, cfg, (), m3_params, options=m3_opts)
    m3_hist = m3_res.stats["history"]
    assert m3_hist[0]["gain_stop"] == pytest.approx(200.0)
    assert m3_hist[0]["new_columns"] == 0 and m3_hist[0]["gain_bound_searches"] > 0
    assert len(m3_hist) >= 3
    assert any(row["new_columns"] > 0 for row in m3_hist[1:])
    assert m3_res.stats["termination_reason"] != "pricing_limit"

    # And when even the floor (200.0) exceeds every gain under M=50.0, decay reaches the floor (200.0)
    # after decaying from init=400.0 before declaring "pricing_limit".
    m3_floor_res = solve_zeta(
        requests,
        cfg,
        (),
        replace(
            m3_params,
            zeta_pricing_gain_stop=200.0,
            zeta_pricing_gain_stop_init=400.0,
            zeta_pricing_gain_stop_decay=0.25,
        ),
        options=m3_opts,
    )
    floor_gains = [row["gain_stop"] for row in m3_floor_res.stats["history"]]
    assert floor_gains == [pytest.approx(400.0), pytest.approx(200.0)]
    assert m3_floor_res.stats["termination_reason"] == "pricing_limit"

    # M2 alignment with DP solver (solver.py:2393-2395): both cost and revenue gap_metric scale
    # master.backend.ip_gap by max(pre_ip_incumbent_cost, 1.0) / max(1.0, N * M).
    total_benefit = len(requests) * params.M
    expected_cost_ip_gap = (
        params.ip_gap * max(result.stats["pre_ip_incumbent_cost"], 1.0) / total_benefit
    )
    assert result.stats["gap_metric"] == "cost"
    assert result.stats["global_bound_valid"]
    assert result.master.backend.ip_gap == pytest.approx(expected_cost_ip_gap, rel=1e-9)

    res_rev = solve_zeta(requests, cfg, (), replace(params, gap_metric="revenue"), options=opts)
    expected_rev_ip_gap = (
        params.ip_gap * max(res_rev.stats["pre_ip_incumbent_cost"], 1.0) / total_benefit
    )
    assert res_rev.stats["gap_metric"] == "revenue"
    assert res_rev.master.backend.ip_gap == pytest.approx(expected_rev_ip_gap, rel=1e-9)


@pytest.mark.parametrize("workers", [0, 2])
def test_colgen_fixed_claims_walls_respected_and_no_claims_unchanged(monkeypatch, workers: int):
    """Full fixed-claim rows become DP walls; partially full terminals remain priceable."""
    from freespace_sim.planner.colgen.master import RestrictedMaster
    from freespace_sim.planner.colgen.network import RowIndex, RowKey, build_flight_graph
    from freespace_sim.planner.colgen.pricing import seed_column
    from freespace_sim.planner.colgen.solver import ColGenSolver

    cfg = SimConfig(
        planner="colgen",
        flight_levels_m=(100.0,),
        airspace_ceiling_m=125.0,
        max_ground_delay_s=64.0,
        terminal_airspace_always_active=True,
        fixed_exit_lanes=True,
    )
    hub_pt = _point((0, 0), cfg)
    hub = Terminal("hub", capacity=2, radius=180.0)
    terms = ((hub_pt, hub),)
    requests = [
        FlightRequest(1, hub_pt, _point((4, 0), cfg), 0.0, origin_terminal=hub),
        FlightRequest(2, hub_pt, _point((4, 1), cfg), 0.0, origin_terminal=hub, return_to_origin=True, turnaround_s=16.0),
    ]
    params = ColGenParams(
        solver="highs",
        n_pricing_workers=workers,
        max_air_overrun_hops=2,
        seed_ladder_steps=4,
    )

    entered_pool_claims: list[frozenset[RowKey]] = []
    real_add_column = RestrictedMaster.add_column

    def recorded_add_column(self, column):
        entered_pool_claims.append(column.claims)
        return real_add_column(self, column)

    monkeypatch.setattr(RestrictedMaster, "add_column", recorded_add_column)

    # Pure one-way runs with no fixed claims materialize zero level=-1 rows and reuse worker certificates (M3).
    pure_1w = ColGenSolver().solve(requests[:1], cfg, terms, params, fixed_claims=())
    assert pure_1w.stats["pricing_revalidated_columns"] == 0
    assert entered_pool_claims
    assert all(
        row.kind != "cell" or row.level != -1
        for claims in entered_pool_claims
        for row in claims
    )

    # Empty fixed claims preserve baseline identically across repeated runs and worker certificate reuse (M3).
    base_a = ColGenSolver().solve(requests, cfg, terms, params)
    base_b = ColGenSolver().solve(requests, cfg, terms, params, fixed_claims=())
    assert dict(base_a.columns) == dict(base_b.columns)
    assert base_a.stats["pricing_revalidated_columns"] == 0

    # Build fixed claims that fill:
    # 1. Flight 1's nominal interior cruise cell row (cap 1 -> wall),
    # 2. Only 1 of 2 pads at hub departure step 0 (load 1 < cap 2 -> NOT a wall),
    # 3. Flight 2's nominal customer-pad ground dwell level=-1 row (cap 1 -> wall).
    fg1 = build_flight_graph(requests[0], cfg, terms, params).with_ground_pad_rows()
    fg2 = build_flight_graph(requests[1], cfg, terms, params)
    seed1 = seed_column(fg1, cfg)
    seed2 = seed_column(fg2, cfg)

    row_index = RowIndex()
    row_index.register_terminal(hub)
    mid_cell_row = min(
        (
            row
            for row in seed1.claims
            if row.kind == "cell" and row.level == 0 and row.cell_coord not in {fg1.dest_cell}
        ),
        key=lambda r: (r.step, r.cell_coord),
    )
    # Wall-filtered seed_column finds a wall-free route without evicting the unblocked nominal seed cache (M4).
    wall_free_seed1 = seed_column(fg1, cfg, forbidden_rows={mid_cell_row})
    assert mid_cell_row not in wall_free_seed1.claims
    assert fg1._search_cache.seed_columns == (seed1,)
    assert fg1._search_cache.seed_delay_certified is True
    partial_term_row = min(
        (row for row in seed1.claims if row.kind == "term"),
        key=lambda r: r.step,
    )
    dwell_wall_row = min(
        (
            row
            for row in seed2.claims
            if row.kind == "cell" and row.level == -1 and row.cell_coord == fg2.dest_cell
        ),
        key=lambda r: r.step,
    )
    fixed_rows = (frozenset({mid_cell_row}), frozenset({partial_term_row}), frozenset({dwell_wall_row}))
    forbidden_expected = {mid_cell_row, dwell_wall_row}

    entered_pool_claims.clear()
    result = ColGenSolver().solve(requests, cfg, terms, params, fixed_claims=fixed_rows)
    assert set(result.columns) == {1, 2}
    assert entered_pool_claims, "columns should enter master"
    assert all(
        claims.isdisjoint(forbidden_expected) for claims in entered_pool_claims
    ), "no priced, seeded, or shifted column may claim a full fixed row"

    # Multi-capacity terminal row with load=1 < cap=2 must stay usable (not blocked as a wall).
    assert any(partial_term_row in col.claims for col in result.columns.values())

    from freespace_sim.planner.colgen.translate import column_to_intent

    intents = [column_to_intent(result.columns[r.flight_id], r, cfg) for r in requests]
    assert all(i.accepted for i in intents)
    assert verify.find_interflight_conflict(intents, cfg, terms) is None


def test_colgen_round_trip_compiled_matches_python_and_allows_overflight(monkeypatch):
    """Compiled 2-leg DP matches pure Python reference with duals, and Option B overflights work in colgen & A*."""
    from freespace_sim.planner.colgen import pricing
    from freespace_sim.planner.colgen.network import RowKey, build_flight_graph
    from freespace_sim.planner.colgen.pricing import price_flight, seed_column

    cfg = SimConfig(
        planner="colgen",
        flight_levels_m=(100.0,),
        airspace_ceiling_m=125.0,
        max_ground_delay_s=80.0,
        terminal_airspace_always_active=True,
        fixed_exit_lanes=True,
    )
    params = ColGenParams(solver="highs", max_air_overrun_hops=2)
    rt_req = FlightRequest(
        1, _point((0, 0), cfg), _point((4, 0), cfg), 0.0, return_to_origin=True, turnaround_s=16.0
    )
    fg = build_flight_graph(rt_req, cfg, (), params)
    base_seed = seed_column(fg, cfg)
    duals: dict[RowKey, float] = {}
    for row in base_seed.claims:
        if row.kind == "cell" and row.cell_coord in {(2, 0), (4, 0)} and row.level in (0, -1):
            duals[row] = 15.0
    assert base_seed.return_departure_step is not None
    # Give a small negative credit on another return step to exercise non-zero max_negative_credit too.
    duals[RowKey.cell((2, 0), 0, base_seed.return_departure_step + 4)] = -0.25

    compiled_rc, compiled_col = price_flight(fg, duals, 0.0, cfg, params)
    assert compiled_col is not None and compiled_col.is_round_trip
    feasible_unseeded = pricing.find_feasible_column(fg, cfg, _use_seed=False)
    assert feasible_unseeded is not None and feasible_unseeded.is_round_trip

    # Independent brute-force enumeration oracle on a compact round-trip graph with positive
    # and negative duals (including level=-1 customer-pad dwell duals) and a forbidden wall.
    from freespace_sim.planner.colgen.network import column_claims
    from freespace_sim.planner.colgen.objective import cost_model
    from freespace_sim.planner.colgen.translate import Column, column_to_intent

    tiny_cfg = replace(cfg, max_ground_delay_s=8.0, dt_s=4.0)
    tiny_params = ColGenParams(solver="highs", max_air_overrun_hops=1, M=1000.0)
    tiny_req = FlightRequest(
        9, _point((0, 0), tiny_cfg), _point((2, 0), tiny_cfg), 0.0, return_to_origin=True, turnaround_s=8.0
    )
    tiny_fg = build_flight_graph(tiny_req, tiny_cfg, (), tiny_params)
    assert tiny_fg.return_graph is not None
    tiny_ret_fg = tiny_fg.return_graph
    tiny_seed = seed_column(tiny_fg, tiny_cfg)
    assert tiny_seed.return_departure_step is not None
    tiny_wall = next(
        r for r in tiny_seed.claims if r.kind == "cell" and r.level == 0 and r.cell_coord == (1, 0)
    )
    tiny_duals: dict[RowKey, float] = {
        RowKey.cell((2, 0), -1, tiny_seed.return_departure_step - 1): 7.5,
        RowKey.cell((2, 0), -1, tiny_seed.return_departure_step): 11.0,
        RowKey.cell((1, -1), 0, tiny_seed.departure_step + tiny_fg.takeoff_steps[0] + 1): 4.25,
        RowKey.cell((1, 1), 0, tiny_seed.return_departure_step + tiny_ret_fg.takeoff_steps[0] + 1): -0.5,
    }
    tiny_model = cost_model(tiny_cfg, tiny_params)

    def _all_simple_paths(leg_fg):
        found: list[tuple[tuple[int, int], ...]] = []

        def _dfs(path):
            cell = path[-1]
            hops = len(path) - 1
            if hops >= 1 and cell == leg_fg.dest_cell:
                found.append(path)
            if hops >= leg_fg.max_air_hops:
                return
            for nxt in leg_fg.outgoing_neighbors(cell):
                if nxt not in path:
                    _dfs((*path, nxt))

        _dfs((leg_fg.origin_cell,))
        return found

    out_paths = _all_simple_paths(tiny_fg)
    ret_paths = _all_simple_paths(tiny_ret_fg)
    brute_best_rc = -float("inf")
    for dep_1 in range(tiny_fg.base_step, tiny_fg.latest_departure_step + 1):
        for o_path in out_paths:
            arr_1 = tiny_fg.outbound_arrival_step(dep_1, None, len(o_path) - 1)
            if arr_1 > tiny_fg.max_step:
                continue
            rb = tiny_fg.return_base_step(arr_1, 0)
            for d_2 in range(rb, min(rb + tiny_fg.max_ground_steps, tiny_ret_fg.latest_departure_step) + 1):
                for r_path in ret_paths:
                    if tiny_ret_fg.outbound_arrival_step(d_2, None, len(r_path) - 1) > tiny_ret_fg.max_step:
                        continue
                    probe = Column(
                        flight_id=tiny_req.flight_id,
                        departure_step=dep_1,
                        level=0,
                        origin_lane_idx=None,
                        dest_lane_idx=None,
                        cell_path=o_path,
                        delay_s=0.0,
                        return_departure_step=d_2,
                        return_cell_path=r_path,
                    )
                    intent = column_to_intent(probe, tiny_req, tiny_cfg)
                    if not intent.accepted:
                        continue
                    claims = column_claims(probe, tiny_fg, tiny_cfg)
                    if tiny_wall in claims:
                        continue
                    delay_val = tiny_model.evaluate(
                        ground_s=intent.ground_delay_s,
                        air_hold_s=intent.air_hold_s,
                        air_detour_s=intent.air_detour_m / tiny_cfg.nominal_speed_mps,
                    )
                    dual_sum = sum(tiny_duals.get(r, 0.0) for r in claims)
                    rc_val = tiny_model.reduced_cost(
                        benefit=tiny_params.M, cost=delay_val, dual_cost=dual_sum, pi_f=12.0
                    )
                    if rc_val > brute_best_rc:
                        brute_best_rc = rc_val

    tiny_comp_rc, tiny_comp_col = price_flight(
        tiny_fg, tiny_duals, 12.0, tiny_cfg, tiny_params, forbidden_rows={tiny_wall}
    )
    assert tiny_comp_col is not None and tiny_wall not in tiny_comp_col.claims
    assert tiny_comp_rc == pytest.approx(brute_best_rc, abs=1e-9)

    monkeypatch.setattr(pricing, "_dp_kernel", lambda: None)
    py_rc, py_col = price_flight(fg, duals, 0.0, cfg, params)
    assert py_col is not None and py_col.is_round_trip
    assert compiled_rc == pytest.approx(py_rc, abs=1e-9)
    assert compiled_col == py_col
    tiny_py_rc, tiny_py_col = price_flight(
        tiny_fg, tiny_duals, 12.0, tiny_cfg, tiny_params, forbidden_rows={tiny_wall}
    )
    assert tiny_py_col == tiny_comp_col
    assert tiny_py_rc == pytest.approx(brute_best_rc, abs=1e-9)

    # End-to-end Option B comparison between Colgen and A* FCFS: overflight over parked pad succeeds at zero wait,
    # while another flight landing on that customer pad separates cleanly.
    pad = _point((4, 0), cfg)
    batch_reqs = [
        FlightRequest(1, _point((0, 0), cfg), pad, 0.0, return_to_origin=True, turnaround_s=32.0),
        FlightRequest(2, _point((4, -4), cfg), _point((4, 4), cfg), 24.0),
        FlightRequest(3, _point((8, 0), cfg), pad, 20.0),
    ]
    for planner_name in ("colgen", "astar"):
        run_cfg = replace(cfg, planner=planner_name)
        kwargs = {"planner_params": params} if planner_name == "colgen" else {}
        res = run(run_cfg, requests=batch_reqs, progress=False, **kwargs)
        assert res.verified
        assert verify.find_interflight_conflict(res.intents, run_cfg) is None
        by_id = {i.request.flight_id: i for i in res.intents}
        assert by_id[1].accepted and by_id[2].accepted and by_id[3].accepted
        assert by_id[2].ground_delay_s == 0.0
        assert max(by_id[1].ground_delay_s, by_id[3].ground_delay_s) > 0.0
        if planner_name == "astar":
            assert by_id[3].ground_delay_s > 0.0


@pytest.mark.slow
@pytest.mark.parametrize(
    "scenario_name,overrides",
    [
        ("colgen_test", {"demand_overrides": {"return_flights": True, "turnaround_s": 16.0}}),
        (
            "density_faa_wing_zipline",
            {
                "horizon_s": 900.0,
                "demand_duration_s": 24.0,
                "flight_levels_m": (100.0,),
                "demand_overrides": {"return_flights": True, "turnaround_s": 16.0},
            },
        ),
    ],
)
def test_colgen_round_trip_scenarios_plan_verify_and_compare_to_astar(scenario_name: str, overrides: dict):
    """Round-trip ``colgen_test`` and truncated ``density_faa_wing_zipline`` plan and verify with 0 conflicts."""
    spec = with_overrides(get_scenario(scenario_name), planner="colgen", **overrides)
    cfg = spec.config()
    if scenario_name.startswith("density_"):
        cfg = replace(cfg, airspace_ceiling_m=max(cfg.airspace_ceiling_m, 125.0))
    demand = spec.demand_model()
    requests = demand.generate(cfg, np.random.default_rng(cfg.seed))
    assert requests and all(r.return_to_origin for r in requests)

    colgen = run(
        cfg,
        requests=requests,
        demand=demand,
        progress=False,
        planner_params=ColGenParams(solver="highs", time_limit_s=100.0),
    )
    astar = run(replace(cfg, planner="astar"), requests=requests, demand=demand, progress=False)

    assert colgen.verified and astar.verified
    assert not colgen.denied
    assert len(colgen.accepted) == len(requests)
    assert all(intent.leg_starts for intent in colgen.accepted)
    static_terms = list(demand.terminals(cfg)) if cfg.terminal_airspace_always_active else []
    assert verify.find_interflight_conflict(colgen.intents, cfg, static_terms) is None
    cg_cost = sum(intent.cost for intent in colgen.accepted)
    as_cost = sum(intent.cost for intent in astar.accepted)
    assert cg_cost > 0.0 and as_cost > 0.0


def test_zeta_colgen_round_trip_modes_overflight_walls_and_guards():
    """Zeta* CG solves round trips across forward12/hex12, respects walls, allows 100 m overflight, and enforces H1/H2."""
    from freespace_sim.planner.colgen.network import RowKey
    from freespace_sim.planner.colgen.zeta import ZetaOptions
    from freespace_sim.planner.colgen.zeta_solver import solve_zeta

    hub = Terminal("zeta_rt_hub", capacity=2, radius=180.0)
    cfg = SimConfig(
        planner="colgen",
        dt_s=4.0,
        nominal_speed_mps=30.0,
        flight_levels_m=(100.0,),
        airspace_ceiling_m=125.0,
        terminal_airspace_always_active=True,
        fixed_exit_lanes=True,
        turnaround_s=16.0,
        max_ground_delay_s=100.0,
        max_detour_factor=2.5,
    )
    statics = [((0.0, 0.0, 0.0), hub)]
    pad = (960.0, 0.0, 0.0)
    reqs = [
        FlightRequest(1, (0.0, 0.0, 0.0), pad, 0.0, origin_terminal=hub, return_to_origin=True),
        FlightRequest(2, (0.0, 0.0, 0.0), pad, 0.0, origin_terminal=hub, return_to_origin=True),
        # 100 m cruise overflight directly across the parked customer pad at (960, 0) (Option B).
        FlightRequest(3, (960.0, -360.0, 0.0), (960.0, 360.0, 0.0), 48.0, return_to_origin=False),
    ]
    common = dict(
        connection_mode="hex12",
        lattice_distance_bound=True,
        hub_distance=True,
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
    )
    f12_opts = ZetaOptions(
        **common,
        forward_cruise=True,
        traversal="best_first",
        lazy_successors=True,
        queue_destination_check=True,
        endpoint_dp_check=True,
    )
    hex12_opts = ZetaOptions(
        **common,
        forward_cruise=False,
        traversal="best_first",
        lazy_successors=True,
        queue_destination_check=True,
        endpoint_dp_check=True,
    )
    params = ColGenParams(solver="highs", n_pricing_workers=0, max_iterations=50, time_limit_s=60.0)

    for opts in (f12_opts, hex12_opts):
        res = solve_zeta(reqs, cfg, statics, params, options=opts)
        assert res.stats["served"] == 3
        assert res.stats["termination_reason"] in ("converged", "lp_gap")
        assert verify.find_interflight_conflict(list(res.intents.values()), cfg, statics) is None
        assert res.intents[3].ground_delay_s == 0.0
        assert max(res.intents[1].ground_delay_s, res.intents[2].ground_delay_s) > 0.0
        for fid in (1, 2):
            assert res.columns[fid].is_round_trip
            assert res.intents[fid].leg_starts
            assert any(r.kind == "cell" and r.level == -1 for r in res.columns[fid].claims)

    # Compact forward_dp check + fixed_claims walls (level=-1 pad dwell, level=0 cruise, partial vs full term).
    dp_opts = ZetaOptions(
        **common,
        forward_cruise=True,
        traversal="forward_dp",
        lazy_successors=False,
        queue_destination_check=False,
        endpoint_dp_check=False,
    )
    compact_cfg = replace(cfg, max_ground_delay_s=24.0)
    compact_reqs = [
        FlightRequest(1, (0.0, 0.0, 0.0), (480.0, 0.0, 0.0), 0.0, origin_terminal=hub, return_to_origin=True),
        FlightRequest(2, (0.0, 0.0, 0.0), (480.0, 0.0, 0.0), 112.0, origin_terminal=hub, return_to_origin=True),
    ]
    res_dp = solve_zeta(compact_reqs, compact_cfg, statics, params, options=dp_opts)
    assert res_dp.stats["served"] == 2
    assert verify.find_interflight_conflict(list(res_dp.intents.values()), compact_cfg, statics) is None

    c1 = res_dp.columns[1]
    pad_m1_wall = min(
        (r for r in c1.claims if r.kind == "cell" and r.level == -1),
        key=lambda r: r.step,
    )
    partial_term = RowKey.term(hub.id, 0)
    saturated_term = RowKey.term(hub.id, 1)
    fixed_claims = (
        frozenset({pad_m1_wall, partial_term, saturated_term}),
        frozenset({saturated_term}),
    )
    res_walls = solve_zeta(
        compact_reqs, compact_cfg, statics, params, options=f12_opts, fixed_claims=fixed_claims,
    )
    assert res_walls.stats["served"] == 2
    assert all(
        col.claims.isdisjoint({pad_m1_wall, saturated_term}) for col in res_walls.master.columns
    )
    assert verify.find_interflight_conflict(list(res_walls.intents.values()), compact_cfg, statics) is None

    # Pure one-way solve_zeta emits zero level = -1 rows.
    one_way_res = solve_zeta([reqs[2]], cfg, statics, params, options=f12_opts)
    assert one_way_res.stats["served"] == 1
    assert all(
        not (r.kind == "cell" and r.level == -1)
        for col in one_way_res.master.columns
        for r in col.claims
    )

    # H2: time_buffer_s > hover_time_s + column_dwell_s translates and verifies cleanly.
    cfg_h2 = replace(cfg, time_buffer_s=40.0, max_ground_delay_s=48.0)
    reqs_h2 = [
        FlightRequest(1, (0.0, 0.0, 0.0), (480.0, 0.0, 0.0), 0.0, return_to_origin=True),
        FlightRequest(2, (0.0, 0.0, 0.0), (480.0, 0.0, 0.0), 140.0, return_to_origin=True),
    ]
    res_h2 = solve_zeta(reqs_h2, cfg_h2, (), replace(params, max_iterations=15), options=f12_opts)
    assert res_h2.stats["served"] == 2
    assert verify.find_interflight_conflict(list(res_h2.intents.values()), cfg_h2) is None

    # H1: hub-destination round trip is refused cleanly.
    hub_dest = Terminal("zeta_rt_dest_hub", capacity=2, radius=180.0)
    with pytest.raises(NotImplementedError, match="non-terminal customer destination"):
        solve_zeta(
            [
                FlightRequest(
                    9, (0.0, 0.0, 0.0), (960.0, 0.0, 0.0), 0.0,
                    origin_terminal=hub, dest_terminal=hub_dest, return_to_origin=True,
                )
            ],
            cfg,
            [*statics, ((960.0, 0.0, 0.0), hub_dest)],
            params,
            options=f12_opts,
        )

    # M-B: single-leg parked_since_s and pad_hold_after_s holds are refused cleanly in Zeta CG.
    for hold_req in (
        FlightRequest(10, (0.0, 0.0, 0.0), pad, 16.0, parked_since_s=0.0),
        FlightRequest(11, (0.0, 0.0, 0.0), pad, 0.0, pad_hold_after_s=60.0),
    ):
        with pytest.raises(NotImplementedError, match="parked_since_s or pad_hold_after_s"):
            solve_zeta([hold_req], cfg, (), params, options=f12_opts)

    # L1: colgen_full_cohort refuses --zeta-seed zeta_fcfs on round trips while accepting astar_fcfs.
    from experiments.colgen_full_cohort import prepare_zeta_seeds

    with pytest.raises(ValueError, match="zeta_fcfs only supports one-way"):
        prepare_zeta_seeds("zeta_fcfs", reqs[:2], cfg, statics, params, f12_opts)
    _, astar_seeds, astar_info = prepare_zeta_seeds(
        "astar_fcfs", reqs[:2], cfg, statics, params, f12_opts,
    )
    assert astar_seeds and astar_info["seeded_flights"] >= 1
    assert all(c.is_round_trip for cols in astar_seeds.values() for c in cols)

    # M-A & M-C: dual-independent hold subgraphs stay bounded under hub congestion,
    # time_buffer_s=24 settles strictly, and time_buffer_s=40 turnaround_s=0 reports
    # decomposition_gap rather than merge_uncertainty when merge_error_bound == 0.
    from freespace_sim.planner.colgen.network import RowIndex, build_flight_graph
    from freespace_sim.planner.colgen.zeta import ZetaGraph, price_zeta
    from freespace_sim.planner.colgen.zeta_solver import _settled

    congested_pads = [
        (960.0, 0.0, 0.0),
        (600.0, 700.0, 0.0),
        (-500.0, 800.0, 0.0),
        (900.0, -600.0, 0.0),
    ]
    congested_reqs = [
        FlightRequest(
            i, (0.0, 0.0, 0.0), congested_pads[i % 4],
            8.0 * i, origin_terminal=hub, return_to_origin=True,
        )
        for i in range(1, 7)
    ]
    congested_res = solve_zeta(
        congested_reqs, replace(cfg, max_ground_delay_s=80.0), statics,
        replace(params, max_iterations=15), options=replace(hex12_opts, max_expansions=25_000),
    )
    assert congested_res.stats["served"] >= 5
    assert verify.find_interflight_conflict(
        list(congested_res.intents.values()), cfg, statics,
    ) is None

    ri = RowIndex()
    # A NumPy clock value must also work when the endpoint check is ineligible.
    cfg_tb24 = replace(cfg, time_buffer_s=np.float64(24.0), max_ground_delay_s=16.0)
    fg_tb24 = build_flight_graph(
        FlightRequest(1, (0.0, 0.0, 0.0), (480.0, 0.0, 0.0), 0.0, return_to_origin=True),
        cfg_tb24, (), params,
    )
    zg_tb24 = ZetaGraph(fg_tb24, cfg_tb24, ri, f12_opts)
    assert zg_tb24._round_trip is not None and zg_tb24._round_trip.strict_step_split
    pr_tb24 = price_zeta(
        zg_tb24, {RowKey.cell((1, 0), 0, 8): 25.0}, params.M, params,
    )
    assert _settled(pr_tb24, params.epsilon)
    assert len(zg_tb24._round_trip._ret_hold_subgraphs) <= (
        zg_tb24._round_trip.max_rb - zg_tb24._round_trip.min_rb + 1
    )

    # Detour micro-ladders (PR 181) on round trips: shifted columns re-derive the return step
    # through full canonicalization and survive pool IPC packing intact.
    from freespace_sim.planner.colgen.objective import cost_model
    from freespace_sim.planner.colgen.zeta import can_shift_column_steps
    from freespace_sim.planner.colgen.zeta_pool import _pack_wire_pricing_result

    ladder_params = replace(params, zeta_detour_ladder_steps=2)
    pr_ladder = price_zeta(zg_tb24, {}, 0.0, ladder_params)
    rt_anchor = pr_ladder.column
    assert rt_anchor is not None and rt_anchor.is_round_trip
    assert not can_shift_column_steps(zg_tb24, rt_anchor, zg_tb24.intent(rt_anchor), 0, 1)
    assert pr_ladder.shifted_columns
    ladder_model = cost_model(cfg_tb24, ladder_params)
    for sh_col in pr_ladder.shifted_columns:
        assert sh_col.is_round_trip and sh_col.cell_path == rt_anchor.cell_path
        assert zg_tb24.canonical_column(sh_col, ladder_model) == sh_col
    packed = _pack_wire_pricing_result(pr_ladder)
    unpacked = packed.unpack() if hasattr(packed, "unpack") else packed
    assert unpacked.shifted_columns == pr_ladder.shifted_columns

    # Hub-origin round trips: tagged exit-lane corridor boxes share (terminal, times) but claim
    # different cells, so the outbound turnaround graph must return each box's own rows; the
    # default reference backend prices through rows() and must certify a sound bound.
    import math
    import random

    from freespace_sim.volumes import Volume4D

    ri_hub = RowIndex()
    ri_hub.register_terminal(hub)
    fg_hub = build_flight_graph(reqs[0], cfg, statics, params)
    zg_hub = ZetaGraph(fg_hub, cfg, ri_hub, ZetaOptions(connection_mode="hex12", arrival_snap_s=1.0))
    rt_hub = zg_hub._round_trip
    og_hub = rt_hub.out_graph
    lane_boxes = [
        parts[0]
        for _oi, cell, _steps in og_hub.origins
        for nxt in og_hub.neighbors(cell)
        if (parts := og_hub.parts(cell, nxt, True, False)) and parts[0].terminal_id is not None
    ]
    box_rows = [
        og_hub.rows(Volume4D(box.shape, 10.0, 22.0, box.terminal_id)) for box in lane_boxes
    ]
    assert len(set(box_rows)) >= 2
    for box, true_rows in zip(lane_boxes, box_rows, strict=True):
        assert rt_hub.out_turn_graph.rows(Volume4D(box.shape, 10.0, 22.0, box.terminal_id)) == true_rows
    hub_model = cost_model(cfg, params)
    hub_seeds = zg_hub.seed_columns(params)
    hub_rows = sorted(
        {r for c in hub_seeds for r in c.claims if r.kind == "cell" and r.level == 0 and r.step < rt_hub.min_rb - 3}
    )
    rng = random.Random(0)
    for _ in range(4):
        hub_duals = {r: rng.uniform(0.0, 30.0) for r in rng.sample(hub_rows, min(40, len(hub_rows)))}
        best_seed_rc = max(
            hub_model.reduced_cost(
                benefit=params.M, cost=c.delay_s,
                dual_cost=math.fsum(hub_duals.get(r, 0.0) for r in c.claims), pi_f=0.0,
            )
            for c in hub_seeds
        )
        hub_pi = best_seed_rc - 1.0
        pr_hub = price_zeta(zg_hub, hub_duals, hub_pi, replace(params, zeta_detour_ladder_steps=0))
        assert pr_hub.upper_bound >= 1.0 - 1e-6
        assert not (pr_hub.complete and pr_hub.reason == "no_improvement")

    cfg_tb40_t0 = replace(cfg, time_buffer_s=40.0, turnaround_s=0.0, max_ground_delay_s=16.0)
    fg_tb40_t0 = build_flight_graph(
        FlightRequest(
            1, (0.0, 0.0, 0.0), (240.0, 0.0, 0.0), 0.0,
            return_to_origin=True, turnaround_s=0.0,
        ),
        cfg_tb40_t0, (), replace(params, max_air_overrun_hops=1),
    )
    zg_tb40_t0 = ZetaGraph(fg_tb40_t0, cfg_tb40_t0, ri, f12_opts)
    rt_t0 = zg_tb40_t0._round_trip
    assert rt_t0 is not None and not rt_t0.strict_step_split
    seed_t0 = zg_tb40_t0.seed_columns(params)[0]
    overlap_duals = {
        r: 40.0
        for r in seed_t0.claims
        if r.kind == "cell" and r.level == 0 and rt_t0.min_ret_step <= r.step <= rt_t0.max_out_step
    }
    pr_t0 = price_zeta(
        zg_tb40_t0, overlap_duals, params.M - (seed_t0.delay_s + 5.0), params,
        known_columns=[seed_t0],
    )
    if not pr_t0.complete and pr_t0.merge_error_bound == 0.0 and pr_t0.reason != "improving_column":
        assert pr_t0.reason != "merge_uncertainty"


def test_multi_level_dp_and_zeta_parity_and_e2e_solves():
    """Multi-level compiled/reference DP parity and DP/Zeta CG solves (single-leg and round-trip)."""
    import math

    pytest.importorskip("numba")
    pytest.importorskip("Cython")
    from freespace_sim.planner.colgen.network import RowKey, build_flight_graph
    from freespace_sim.planner.colgen.objective import cost_model
    from freespace_sim.planner.colgen.pricing import DualView, _best_column, _best_column_compiled, price_flight
    from freespace_sim.planner.colgen.solver import ColGenSolver
    from freespace_sim.planner.colgen.translate import column_to_intent
    from freespace_sim.planner.colgen.zeta import ZetaOptions
    from freespace_sim.planner.colgen.zeta_solver import solve_zeta

    hub_a = Terminal("ml_hub_a", capacity=2, radius=180.0)
    hub_b = Terminal("ml_hub_b", capacity=2, radius=180.0)
    cfg = SimConfig(
        planner="colgen",
        dt_s=4.0,
        nominal_speed_mps=30.0,
        flight_levels_m=(30.0, 70.0, 110.0),
        airspace_ceiling_m=125.0,
        terminal_airspace_always_active=True,
        fixed_exit_lanes=True,
        turnaround_s=16.0,
        max_ground_delay_s=32.0,
        max_detour_factor=2.5,
        cost_altitude_change_per_s=0.1,
    )
    params = ColGenParams(
        solver="highs",
        objective="total_cost",
        max_air_overrun_hops=2,
        n_pricing_workers=0,
        max_iterations=40,
        time_limit_s=60.0,
    )
    statics = [((0.0, 0.0, 0.0), hub_a), ((960.0, 0.0, 0.0), hub_b)]
    cases = [
        ("cust_cust", FlightRequest(1, (0.0, 0.0, 0.0), (480.0, 0.0, 0.0), 0.0), ()),
        ("hub_cust", FlightRequest(2, (0.0, 0.0, 0.0), (480.0, 0.0, 0.0), 0.0, origin_terminal=hub_a), statics[:1]),
        ("hub_hub", FlightRequest(3, (0.0, 0.0, 0.0), (960.0, 0.0, 0.0), 0.0, origin_terminal=hub_a, dest_terminal=hub_b), statics),
        ("round_trip", FlightRequest(4, (0.0, 0.0, 0.0), (480.0, 0.0, 0.0), 0.0, origin_terminal=hub_a, return_to_origin=True), statics[:1]),
    ]
    for label, req, terms in cases:
        fg = build_flight_graph(req, cfg, terms, params)
        # Penalize level 0 heavily on early cruise steps so higher levels participate.
        duals_map = {
            (cell[0], cell[1], 0, step): 50.0
            for cell in fg.corridor_cells
            if cell not in (fg.origin_cell, fg.dest_cell)
            for step in range(fg.base_step, fg.base_step + 12)
        }
        dv = DualView({RowKey.cell(q, r, lv, s): v for (q, r, lv, s), v in duals_map.items()}, cfg)
        model = cost_model(cfg, params)
        if label != "round_trip":
            for lv in range(cfg.n_levels):
                ref_rc, ref_col = _best_column(
                    fg, dv, 0.0, cfg, params.M, frozenset(), seed=False, model=model, level=lv,
                )
                cmp_out = _best_column_compiled(
                    fg, dv, 0.0, cfg, params.M, frozenset(), model=model, level=lv,
                )
                assert isinstance(cmp_out, tuple), (label, lv, cmp_out)
                cmp_rc, cmp_col = cmp_out
                assert ref_col is not None and cmp_col is not None, (label, lv)
                assert cmp_rc == pytest.approx(ref_rc, abs=1e-7), (label, lv)
                assert cmp_col.level == ref_col.level == lv, (label, lv)
        full_rc, full_col = price_flight(fg, dv, 0.0, cfg, params, require_improving=False)
        assert full_col is not None and full_col.level > 0 and math.isfinite(full_rc), label

    # End-to-end single-leg DP and Zeta (including n_pricing_workers=2) + round-trip Zeta.
    sl_reqs = [
        FlightRequest(1, (-480.0, 0.0, 0.0), (480.0, 0.0, 0.0), 0.0),
        FlightRequest(2, (0.0, -480.0, 0.0), (0.0, 480.0, 0.0), 0.0),
    ]
    sl_dp = ColGenSolver().solve(sl_reqs, cfg, (), params)
    assert len(sl_dp.columns) == 2
    assert len({c.level for c in sl_dp.columns.values()}) == 2
    assert verify.find_interflight_conflict(
        [column_to_intent(sl_dp.columns[r.flight_id], r, cfg) for r in sl_reqs], cfg, (),
    ) is None

    z_opts = ZetaOptions(
        connection_mode="hex12",
        forward_cruise=True,
        backend="compiled",
        compiled_loop=True,
        early_return=True,
        arrival_snap_s=1.0,
        speed_fraction=0.05,
    )
    sl_zeta = solve_zeta(sl_reqs, cfg, (), replace(params, n_pricing_workers=2), options=z_opts)
    assert sl_zeta.stats["served"] == 2
    assert len({c.level for c in sl_zeta.columns.values()}) == 2
    assert verify.find_interflight_conflict(list(sl_zeta.intents.values()), cfg, ()) is None

    rt_reqs = [
        FlightRequest(1, (0.0, 0.0, 0.0), (480.0, 0.0, 0.0), 0.0, origin_terminal=hub_a, return_to_origin=True),
        FlightRequest(2, (480.0, -360.0, 0.0), (480.0, 360.0, 0.0), 12.0),
    ]
    rt_zeta = solve_zeta(rt_reqs, cfg, statics[:1], params, options=z_opts)
    assert rt_zeta.stats["served"] == 2
    assert verify.find_interflight_conflict(list(rt_zeta.intents.values()), cfg, statics[:1]) is None

    # Audit edge cases: zero-dual level-0 certified shortcut must still suppress duplicate
    # known_column in price_flight, and early_return multi-level round-trip Zeta* must not
    # stop on a known improving level-0 column before checking level 1 for a new column.
    from freespace_sim.planner.colgen.network import RowIndex
    from freespace_sim.planner.colgen.pricing import seed_column
    from freespace_sim.planner.colgen.zeta import ZetaGraph, price_zeta

    fg_ow = build_flight_graph(cases[0][1], cfg, (), params)
    lv0_seed = seed_column(fg_ow, cfg, model=cost_model(cfg, params))
    dup_rc, dup_col = price_flight(
        fg_ow, {}, 0.0, cfg, params, known_column=lv0_seed, require_improving=True,
    )
    assert dup_col is None and math.isfinite(dup_rc)

    fg_rt = build_flight_graph(cases[3][1], cfg, statics[:1], params)
    ri_rt = RowIndex()
    ri_rt.register_terminal(hub_a)
    zg_rt = ZetaGraph(fg_rt, cfg, ri_rt, z_opts)
    lv0_rt_seed = next(c for c in zg_rt.seed_columns(params) if c.level == 0)
    lv0_rt_duals = {
        r: 40.0
        for r in lv0_rt_seed.claims
        if r.kind == "cell" and r.level == 0 and r.cell_coord not in (fg_rt.origin_cell, fg_rt.dest_cell)
    }
    assert lv0_rt_duals
    # Loose pi_f keeps lv0_rt_seed improving (rc > epsilon); early_return must still return a
    # genuinely new column, and exact pricing must pick a higher cruise level.
    res_rt_new = price_zeta(
        zg_rt,
        lv0_rt_duals,
        0.0,
        params,
        known_columns=(lv0_rt_seed,),
    )
    assert res_rt_new.column is not None
    assert res_rt_new.column != lv0_rt_seed
    zg_rt_exact = ZetaGraph(fg_rt, cfg, ri_rt, replace(z_opts, early_return=False))
    all_lv0_duals = {
        RowKey.cell(c[0], c[1], 0, s): 40.0
        for c in fg_rt.corridor_cells
        if c not in (fg_rt.origin_cell, fg_rt.dest_cell)
        for s in range(fg_rt.base_step, fg_rt.max_step + 40)
    }
    res_rt_exact = price_zeta(zg_rt_exact, all_lv0_duals, 0.0, params, known_columns=(lv0_rt_seed,))
    assert res_rt_exact.complete and res_rt_exact.column is not None
    assert res_rt_exact.column.level > 0

    # Round-trip early_return with unsearched higher levels must return a valid upper_bound
    # dominating exhaustive pricing under identical duals.
    res_rt_bound = price_zeta(zg_rt, all_lv0_duals, 0.0, params, known_columns=(lv0_rt_seed,))
    assert res_rt_bound.upper_bound >= res_rt_exact.reduced_cost - 1e-7

    # Round-trip DP with a static wall only on level 0 must not falsely certify level 0's seed.
    from freespace_sim.geometry import BoxSpec
    from freespace_sim.volumes import Volume4D
    from freespace_sim.planner.route_domain import (
        FlightGraph as _FG,
        _LazyForbiddenHops,
        _WallSpatialIndex,
    )

    lv0_wall = Volume4D(
        shape=BoxSpec(
            center=(240.0, 0.0, cfg.flight_levels_m[0]),
            extents=(120.0, 120.0, 10.0),
            rot=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        ),
        t_start=0.0,
        t_end=1e9,
    )
    fg_rt_wall = build_flight_graph(cases[3][1], cfg, statics[:1], params)

    def _with_wall(g: _FG, wall: Volume4D) -> _FG:
        wi = _WallSpatialIndex((wall,), max(256.0, 4.0 * cfg.corridor_width_m))
        fh = _LazyForbiddenHops(
            g.corridor_cells, (wall,), g.request, g.origin_terminal, g.dest_terminal,
            g.origin_lanes, g.dest_lanes, cfg, wi,
        )
        return replace(g, static_walls=(wall,), _wall_index=wi, forbidden_hops=fh)

    fg_rt_walled = replace(
        _with_wall(fg_rt_wall, lv0_wall),
        return_graph=_with_wall(fg_rt_wall.return_graph, lv0_wall),
    )
    rc_walled, col_walled = price_flight(fg_rt_walled, {}, 0.0, cfg, params, require_improving=False)
    assert col_walled is not None and col_walled.level == 1 and math.isfinite(rc_walled)

    # Round-trip bootstrap with compiled kernel unavailable must not crash on single-leg dummy.
    from freespace_sim.planner.colgen import pricing as _pricing_mod

    orig_dp_kernel = _pricing_mod._dp_kernel
    _pricing_mod._dp_kernel = lambda: None
    try:
        rt_boot_params = replace(params, bootstrap_roots=1, bootstrap_method="dp")
        rc_boot, col_boot = price_flight(fg_rt, lv0_rt_duals, 0.0, cfg, rt_boot_params, require_improving=False)
        assert col_boot is not None and math.isfinite(rc_boot)
    finally:
        _pricing_mod._dp_kernel = orig_dp_kernel

    # Off-grid round-trip departure must match translated intent cost.
    off_grid_req = FlightRequest(
        5, (0.0, 0.0, 0.0), (480.0, 0.0, 0.0), 1.0, origin_terminal=hub_a, return_to_origin=True
    )
    fg_off = build_flight_graph(off_grid_req, cfg, statics[:1], params)
    off_duals = {
        RowKey.cell(c[0], c[1], 0, s): 50.0
        for c in fg_off.corridor_cells
        if c not in (fg_off.origin_cell, fg_off.dest_cell)
        for s in range(fg_off.base_step, fg_off.base_step + 15)
    }
    _off_rc, off_col = price_flight(
        fg_off, off_duals, 0.0, cfg, replace(params, bootstrap_roots=0), require_improving=False
    )
    assert off_col is not None
    off_intent = column_to_intent(off_col, off_grid_req, cfg)
    assert off_col.delay_s == pytest.approx(cost_model(cfg, params).intent_cost(off_intent, cfg), abs=1e-7)

    # One-way seed_column nominal-departure fallback must compare all levels, not stop on level 0.
    ow_mid_cfg = replace(cfg, max_detour_factor=2.5)
    ow_mid_params = replace(params, max_air_overrun_hops=2)
    ow_mid_req = FlightRequest(6, (0.0, 0.0, 0.0), (720.0, 0.0, 0.0), 0.0)
    fg_ow_mid = build_flight_graph(ow_mid_req, ow_mid_cfg, (), ow_mid_params)
    forb_ow = frozenset(
        RowKey.cell(q, r, 0, s)
        for (q, r) in ((3, -1), (3, 0), (3, 1))
        for s in range(fg_ow_mid.base_step, fg_ow_mid.max_step + 2)
    ) | frozenset(
        RowKey.cell(3, 0, lv, s)
        for lv in (1, 2)
        for s in range(fg_ow_mid.base_step, fg_ow_mid.max_step + 2)
    )
    seed_fb = seed_column(
        fg_ow_mid, ow_mid_cfg, forbidden_rows=forb_ow, model=cost_model(ow_mid_cfg, ow_mid_params)
    )
    assert seed_fb.level == 1

    # Uncertified higher-level direct seed must not suppress a cheaper lower-level nominal detour
    # (for both one-way and round-trip, even after `_shortest_seed` populates `seed_by_forbidden`).
    det_cfg = SimConfig(
        planner="colgen",
        flight_levels_m=(30.0, 70.0),
        airspace_ceiling_m=125.0,
        corridor_height_m=14.0,
        dt_s=4.0,
        nominal_speed_mps=30.0,
        max_ground_delay_s=64.0,
        max_detour_factor=2.5,
        cost_altitude_change_per_s=2.0,
        terminal_airspace_always_active=True,
        fixed_exit_lanes=True,
    )
    det_params = ColGenParams(solver="highs", objective="total_cost", max_air_overrun_hops=1)
    det_model = cost_model(det_cfg, det_params)
    ow_det_req = FlightRequest(7, (0.0, 0.0, 0.0), (480.0, 0.0, 0.0), 0.0)
    fg_ow_det = build_flight_graph(ow_det_req, det_cfg, (), det_params)
    forb_lv0 = frozenset(
        RowKey.cell(2, 0, 0, s) for s in range(fg_ow_det.base_step, fg_ow_det.max_step + 4)
    )
    assert _pricing_mod._shortest_seed(
        fg_ow_det, det_cfg, forbidden_rows=forb_lv0, model=det_model
    ).level == 1
    ow_det_seed = seed_column(fg_ow_det, det_cfg, forbidden_rows=forb_lv0, model=det_model)
    assert ow_det_seed.level == 0

    rt_det_req = FlightRequest(8, (0.0, 0.0, 0.0), (480.0, 0.0, 0.0), 0.0, return_to_origin=True)
    fg_rt_det = build_flight_graph(rt_det_req, det_cfg, (), det_params)
    forb_rt_lv0 = frozenset(
        RowKey.cell(2, 0, 0, s) for s in range(fg_rt_det.base_step, fg_rt_det.return_graph.max_step + 4)
    )
    assert _pricing_mod._shortest_seed(
        fg_rt_det, det_cfg, forbidden_rows=forb_rt_lv0, model=det_model
    ).level == 1
    rt_det_seed = seed_column(fg_rt_det, det_cfg, forbidden_rows=forb_rt_lv0, model=det_model)
    assert rt_det_seed.level == 0

    # Round-trip compiled pricing must publish non-zero kernel diagnostics in `_LAST_SEARCH`.
    _pricing_mod.clear_search_record()
    rc_diag, col_diag = price_flight(
        fg_rt, lv0_rt_duals, 0.0, cfg, replace(params, bootstrap_roots=0), require_improving=False
    )
    assert col_diag is not None and math.isfinite(rc_diag)
    rec = _pricing_mod.last_search_record()
    if _pricing_mod._dp_kernel() is not None:
        assert rec["n_labels"] > 0
        assert rec["attempts"] >= 1
        assert rec["status"] == "OK"

    # Single-leg endpoint pricing must include extended pad_hold_after_s rows matching column_claims.
    hold_cfg = SimConfig(
        planner="colgen",
        flight_levels_m=(80.0,),
        airspace_ceiling_m=125.0,
        corridor_height_m=14.0,
        max_ground_delay_s=0.0,
        terminal_airspace_always_active=True,
        fixed_exit_lanes=True,
    )
    hold_req = FlightRequest(9, (0.0, 0.0, 0.0), (480.0, 0.0, 0.0), 0.0, pad_hold_after_s=80.0)
    fg_hold = build_flight_graph(hold_req, hold_cfg, (), ColGenParams(solver="highs", max_air_overrun_hops=0))
    hold_seed = seed_column(fg_hold, hold_cfg)
    arr_step = fg_hold.outbound_arrival_step(
        hold_seed.departure_step, hold_seed.origin_lane_idx, len(hold_seed.cell_path) - 1, 0
    )
    hold_ep = _pricing_mod._endpoint_claims_uncached(
        fg_hold, hold_cfg, origin=False, step=arr_step, timing_steps=0, level=0
    )
    hold_rows_col = {
        r for r in hold_seed.claims
        if r.kind == "cell" and r.level == -1 and r.cell_coord == fg_hold.dest_cell
    }
    assert hold_rows_col and hold_rows_col.issubset(hold_ep)

    # Non-dyadic dt_s round-trip synthetic return release must not round above its integer base step.
    nd_cfg = SimConfig(
        planner="colgen",
        flight_levels_m=(30.0, 70.0),
        airspace_ceiling_m=125.0,
        corridor_height_m=14.0,
        dt_s=3.7,
        nominal_speed_mps=30.0,
        max_ground_delay_s=0.0,
        terminal_airspace_always_active=True,
        fixed_exit_lanes=True,
    )
    nd_params = ColGenParams(solver="highs", objective="total_cost", max_air_overrun_hops=0)
    nd_req = FlightRequest(10, (0.0, 0.0, 0.0), (480.0, 0.0, 0.0), 12.0, return_to_origin=True)
    fg_nd = build_flight_graph(nd_req, nd_cfg, (), nd_params)
    zg_nd = ZetaGraph(fg_nd, nd_cfg, RowIndex(), replace(z_opts, early_return=False))
    nd_seeds = zg_nd.seed_columns(nd_params)
    assert {c.level for c in nd_seeds} == {0, 1}
    nd_res = price_zeta(zg_nd, {}, 0.0, nd_params)
    assert nd_res.column is not None and nd_res.complete

    # Switching CostModel on an uncertified nominal seed must not inherit prior seed_search_complete.
    model_a = cost_model(det_cfg, det_params)
    model_b = cost_model(det_cfg, replace(det_params, objective="total_delay"))
    fg_sw = build_flight_graph(ow_det_req, det_cfg, (), det_params)
    col_a = seed_column(fg_sw, det_cfg, model=model_a)
    assert fg_sw._search_cache.seed_search_complete is True
    orig_single_leg = _pricing_mod._shortest_single_leg_seed
    try:
        _pricing_mod._shortest_single_leg_seed = lambda *_a, **_kw: (col_a, False, 0.0)
        _pricing_mod._shortest_seed_columns(fg_sw, det_cfg, model=model_b)
        assert fg_sw._search_cache.seed_search_complete is False
    finally:
        _pricing_mod._shortest_single_leg_seed = orig_single_leg
    col_b = seed_column(fg_sw, det_cfg, model=model_b)
    assert col_b.level == 0 and fg_sw._search_cache.seed_search_complete is True

    # Round-trip bootstrap diagnostics must aggregate outbound + return sub-searches and timing.
    _pricing_mod.clear_search_record()
    rc_hb, col_hb = price_flight(
        fg_rt,
        lv0_rt_duals,
        0.0,
        cfg,
        replace(params, bootstrap_roots=1, bootstrap_method="dp"),
        heuristic_only=True,
        require_improving=False,
    )
    assert col_hb is not None and math.isfinite(rc_hb)
    rec_hb = _pricing_mod.last_search_record()
    if _pricing_mod._dp_kernel() is not None:
        assert rec_hb["attempts"] >= 2
        assert rec_hb["n_labels"] > 50
        assert rec_hb["compiled_s"] > 0.0

    orig_dp_kernel_diag = _pricing_mod._dp_kernel
    _pricing_mod._dp_kernel = lambda: None
    try:
        _pricing_mod.clear_search_record()
        rc_hbf, col_hbf = price_flight(
            fg_rt,
            lv0_rt_duals,
            0.0,
            cfg,
            replace(params, bootstrap_roots=1, bootstrap_method="dp"),
            heuristic_only=True,
            require_improving=False,
        )
        assert col_hbf is not None and math.isfinite(rc_hbf)
        rec_hbf = _pricing_mod.last_search_record()
        assert rec_hbf["declined"] is True
        assert rec_hbf["fallback_s"] > 0.0
    finally:
        _pricing_mod._dp_kernel = orig_dp_kernel_diag

    # Round-trip A* bootstrap aggregates goal labels across both legs and tracks native A* decline.
    from freespace_sim.planner.colgen import bootstrap_kernel as _boot_kernel

    _pricing_mod.clear_search_record()
    rc_ast, col_ast = price_flight(
        fg_rt,
        lv0_rt_duals,
        0.0,
        cfg,
        replace(params, bootstrap_roots=1, bootstrap_method="astar"),
        heuristic_only=True,
        require_improving=False,
    )
    assert col_ast is not None and math.isfinite(rc_ast)
    rec_ast = _pricing_mod.last_search_record()
    if _pricing_mod._dp_kernel() is not None:
        assert rec_ast["bootstrap_goal_labels"] >= 4

    orig_goal_native = _boot_kernel.goal_directed_bootstrap
    def _decline_goal(*_a, diagnostics, **_kw):
        diagnostics.update(native_used=False, decline_reason="forced_decline")
        return None
    _boot_kernel.goal_directed_bootstrap = _decline_goal
    try:
        _pricing_mod.clear_search_record()
        rc_agd, col_agd = price_flight(
            fg_rt,
            lv0_rt_duals,
            0.0,
            cfg,
            replace(params, bootstrap_roots=1, bootstrap_method="astar"),
            heuristic_only=True,
            require_improving=False,
        )
        assert col_agd is not None and math.isfinite(rc_agd)
        rec_agd = _pricing_mod.last_search_record()
        if _pricing_mod._dp_kernel() is not None:
            assert rec_agd["declined"] is True
            assert rec_agd["bootstrap_goal_native"] is False
            assert rec_agd["fallback_s"] > 0.0
    finally:
        _boot_kernel.goal_directed_bootstrap = orig_goal_native

    # Round-trip PricingTimeout during fallback must still publish accumulated diagnostics.
    orig_best_col = _pricing_mod._best_column
    orig_dp_to = _pricing_mod._dp_kernel
    calls = {"n": 0}
    def _timeout_second(*_a, **_kw):
        calls["n"] += 1
        if calls["n"] >= 2:
            raise _pricing_mod.PricingTimeout("injected timeout")
        return orig_best_col(*_a, **_kw)
    _pricing_mod._dp_kernel = lambda: None
    _pricing_mod._best_column = _timeout_second
    try:
        _pricing_mod.clear_search_record()
        with pytest.raises(_pricing_mod.PricingTimeout):
            price_flight(
                fg_rt,
                lv0_rt_duals,
                0.0,
                cfg,
                replace(params, bootstrap_roots=1, bootstrap_method="dp"),
                heuristic_only=True,
                require_improving=False,
            )
        rec_to = _pricing_mod.last_search_record()
        assert rec_to["declined"] is True
        assert rec_to["fallback_s"] > 0.0
    finally:
        _pricing_mod._best_column = orig_best_col
        _pricing_mod._dp_kernel = orig_dp_to

    # Multi-level one-way heuristic_only aggregates all restricted searches and fallback counts.
    fg_ow_ml = build_flight_graph(cases[0][1], cfg, (), params)
    ow_ml_duals = {
        RowKey.cell(c[0], c[1], 0, s): 50.0
        for c in fg_ow_ml.corridor_cells
        if c not in (fg_ow_ml.origin_cell, fg_ow_ml.dest_cell)
        for s in range(fg_ow_ml.base_step, fg_ow_ml.base_step + 12)
    }
    _pricing_mod.clear_search_record()
    rc_owh, col_owh = price_flight(
        fg_ow_ml,
        ow_ml_duals,
        0.0,
        cfg,
        replace(params, bootstrap_roots=1, bootstrap_method="dp"),
        heuristic_only=True,
        require_improving=False,
    )
    assert col_owh is not None and math.isfinite(rc_owh)
    rec_owh = _pricing_mod.last_search_record()
    if _pricing_mod._dp_kernel() is not None:
        assert rec_owh["n_labels"] == rec_owh["bootstrap_labels"]
        assert rec_owh["attempts"] >= 2

    fb_before = int(_pricing_mod.kernel_stats().get("fell_back", 0))
    orig_dp_ow = _pricing_mod._dp_kernel
    _pricing_mod._dp_kernel = lambda: None
    try:
        _pricing_mod.clear_search_record()
        price_flight(
            fg_ow_ml,
            ow_ml_duals,
            0.0,
            cfg,
            replace(params, bootstrap_roots=1, bootstrap_method="dp"),
            heuristic_only=True,
            require_improving=False,
        )
        rec_owf = _pricing_mod.last_search_record()
        assert int(_pricing_mod.kernel_stats().get("fell_back", 0)) - fb_before >= 2
        assert rec_owf["declined"] is True
        assert rec_owf["fallback_s"] > 0.0
    finally:
        _pricing_mod._dp_kernel = orig_dp_ow

    # Exact (heuristic_only=False) multi-level one-way bootstrap timeout must publish diagnostics.
    ow_ml_all_duals = {
        RowKey.cell(c[0], c[1], lv, s): 500.0 if lv == 0 else 50.0
        for lv in (0, 1, 2)
        for c in fg_ow_ml.corridor_cells
        if c not in (fg_ow_ml.origin_cell, fg_ow_ml.dest_cell)
        for s in range(fg_ow_ml.base_step, fg_ow_ml.base_step + 12)
    }
    orig_best_ex = _pricing_mod._best_column
    orig_dp_ex = _pricing_mod._dp_kernel
    ex_calls = {"n": 0}
    def _timeout_exact_boot(*_a, **_kw):
        ex_calls["n"] += 1
        if ex_calls["n"] >= 2:
            raise _pricing_mod.PricingTimeout("exact bootstrap timeout")
        return orig_best_ex(*_a, **_kw)
    _pricing_mod._dp_kernel = lambda: None
    _pricing_mod._best_column = _timeout_exact_boot
    try:
        _pricing_mod.clear_search_record()
        with pytest.raises(_pricing_mod.PricingTimeout):
            price_flight(
                fg_ow_ml,
                ow_ml_all_duals,
                0.0,
                cfg,
                replace(params, bootstrap_roots=1, bootstrap_method="dp"),
                heuristic_only=False,
                require_improving=False,
            )
        rec_ex_to = _pricing_mod.last_search_record()
        assert rec_ex_to["declined"] is True
        assert rec_ex_to["fallback_s"] > 0.0
        assert rec_ex_to["bootstrap_s"] > 0.0
        assert "heuristic_only" not in rec_ex_to
    finally:
        _pricing_mod._best_column = orig_best_ex
        _pricing_mod._dp_kernel = orig_dp_ex

    # Compiled kernel STATUS_CANCELLED must preserve partial counters across single/multi-level paths.
    dp_mod = _pricing_mod._dp_kernel()
    if dp_mod is not None:
        cfg_1l = replace(cfg, flight_levels_m=(80.0,))
        fg_1l_rt = build_flight_graph(cases[3][1], cfg_1l, statics[:1], params)
        fg_1l_ow = build_flight_graph(cases[0][1], cfg_1l, (), params)
        rt_1l_duals = {
            RowKey.cell(c[0], c[1], 0, s): 50.0
            for c in fg_1l_rt.corridor_cells
            if c not in (fg_1l_rt.origin_cell, fg_1l_rt.dest_cell)
            for s in range(fg_1l_rt.base_step, fg_1l_rt.return_graph.max_step + 1)
        }
        ow_1l_duals = {
            RowKey.cell(c[0], c[1], 0, s): 50.0
            for c in fg_1l_ow.corridor_cells
            if c not in (fg_1l_ow.origin_cell, fg_1l_ow.dest_cell)
            for s in range(fg_1l_ow.base_step, fg_1l_ow.base_step + 12)
        }
        orig_price_dag = dp_mod.price_dag
        orig_check_dl = _pricing_mod._check_deadline

        def _run_cancel_case(graph, dmap, p_obj, *, heur: bool, cancel_on_call: int):
            state = {"calls": 0, "armed": False, "prior_labels": 0}
            def _stub_dag(*_a, **_kw):
                state["calls"] += 1
                if state["calls"] == cancel_on_call:
                    state["armed"] = True
                    return dp_mod.DagResult(
                        dp_mod.STATUS_CANCELLED, 1357, [], {}, None, 2, (2048, 10, 4096), 5
                    )
                res = orig_price_dag(*_a, **_kw)
                state["prior_labels"] += int(res.n_labels)
                return res
            def _stub_dl(deadline):
                if state["armed"]:
                    raise _pricing_mod.PricingTimeout("simulated kernel cancel")
                return orig_check_dl(deadline)
            dp_mod.price_dag = _stub_dag
            _pricing_mod._check_deadline = _stub_dl
            try:
                _pricing_mod.clear_search_record()
                with pytest.raises(_pricing_mod.PricingTimeout):
                    price_flight(
                        graph, dmap, 0.0, cfg_1l if len(graph.levels) == 1 else cfg, p_obj,
                        heuristic_only=heur, require_improving=False,
                    )
                return _pricing_mod.last_search_record(), state["prior_labels"]
            finally:
                dp_mod.price_dag = orig_price_dag
                _pricing_mod._check_deadline = orig_check_dl

        cancel_cases = (
            (fg_1l_ow, ow_1l_duals, replace(params, bootstrap_roots=0), False, 1),
            (fg_1l_rt, rt_1l_duals, replace(params, bootstrap_roots=0), False, 1),
            (fg_rt, lv0_rt_duals, replace(params, bootstrap_roots=1, bootstrap_method="dp"), True, 1),
            (fg_rt, lv0_rt_duals, replace(params, bootstrap_roots=1, bootstrap_method="dp"), False, 1),
            (fg_ow_ml, ow_ml_all_duals, replace(params, bootstrap_roots=1, bootstrap_method="dp"), True, 1),
            (fg_ow_ml, ow_ml_all_duals, replace(params, bootstrap_roots=0), False, 1),
            (fg_ow_ml, ow_ml_all_duals, replace(params, bootstrap_roots=0), False, 2),
        )
        for g_c, d_c, p_c, h_c, call_k in cancel_cases:
            rec_c, prior_lbl = _run_cancel_case(g_c, d_c, p_c, heur=h_c, cancel_on_call=call_k)
            assert rec_c["n_labels"] == prior_lbl + 1357
            assert rec_c["attempts"] >= 2
            assert rec_c["label_budget"] >= 2048
            assert rec_c["turn_rejected"] >= 5
            assert rec_c["status"] == "CANCELLED"
            if g_c is fg_1l_ow:
                assert rec_c["declined"] is False
                assert rec_c["fallback_s"] == 0.0
                assert "entry_rc" in rec_c

        # Interrupted Python A* preserves partial expansion count and fallback timing.
        orig_goal_py_nat = _boot_kernel.goal_directed_bootstrap
        orig_goal_py_fn = _pricing_mod._goal_directed_bootstrap_python
        orig_dl_py = _pricing_mod._check_deadline
        py_state = {"active": False, "ticks": 0}
        def _wrap_py(*_a, **_kw):
            py_state["active"] = True
            try:
                return orig_goal_py_fn(*_a, **_kw)
            finally:
                py_state["active"] = False
        def _dl_py(deadline):
            if py_state["active"]:
                py_state["ticks"] += 1
                if py_state["ticks"] >= 5:
                    raise _pricing_mod.PricingTimeout("python astar timeout")
            return orig_dl_py(deadline)
        _boot_kernel.goal_directed_bootstrap = _decline_goal
        _pricing_mod._goal_directed_bootstrap_python = _wrap_py
        _pricing_mod._check_deadline = _dl_py
        try:
            _pricing_mod.clear_search_record()
            with pytest.raises(_pricing_mod.PricingTimeout):
                price_flight(
                    fg_ow_ml,
                    ow_ml_all_duals,
                    0.0,
                    cfg,
                    replace(params, bootstrap_roots=1, bootstrap_method="astar"),
                    heuristic_only=True,
                    require_improving=False,
                )
            rec_py_to = _pricing_mod.last_search_record()
            assert rec_py_to["bootstrap_goal_labels"] == 3
            assert rec_py_to["n_labels"] == 3
            assert rec_py_to["bootstrap_goal_fallback_s"] > 0.0
        finally:
            _boot_kernel.goal_directed_bootstrap = orig_goal_py_nat
            _pricing_mod._goal_directed_bootstrap_python = orig_goal_py_fn
            _pricing_mod._check_deadline = orig_dl_py

        # Interrupted native A* preserves partial expansion count and elapsed goal time.
        orig_adv_nat = _boot_kernel._advance
        orig_dl_nat = _pricing_mod._check_deadline
        nat_state = {"trip": False}
        def _wrap_adv(*args, **kwargs):
            res = orig_adv_nat(*args, **kwargs)
            if int(args[2][0]) >= 1:
                nat_state["trip"] = True
            return res
        def _dl_nat(deadline):
            if nat_state["trip"]:
                raise _pricing_mod.PricingTimeout("native astar timeout")
            return orig_dl_nat(deadline)
        _boot_kernel._advance = _wrap_adv
        _pricing_mod._check_deadline = _dl_nat
        try:
            _pricing_mod.clear_search_record()
            with pytest.raises(_pricing_mod.PricingTimeout):
                price_flight(
                    fg_ow_ml,
                    ow_ml_all_duals,
                    0.0,
                    cfg,
                    replace(params, bootstrap_roots=1, bootstrap_method="astar"),
                    heuristic_only=True,
                    require_improving=False,
                )
            rec_nat_to = _pricing_mod.last_search_record()
            assert rec_nat_to["bootstrap_goal_native"] is True
            assert rec_nat_to["bootstrap_goal_labels"] >= 1
            assert rec_nat_to["n_labels"] >= 1
            assert rec_nat_to["bootstrap_goal_s"] > 0.0
        finally:
            _boot_kernel._advance = orig_adv_nat
            _pricing_mod._check_deadline = orig_dl_nat

        # Multi-level A* aggregates bootstrap_goal_fallback_s even when later levels run natively.
        orig_goal_mix = _boot_kernel.goal_directed_bootstrap
        mix_calls = {"n": 0}
        def _decline_first_goal(*_a, diagnostics, **_kw):
            mix_calls["n"] += 1
            if mix_calls["n"] == 1:
                diagnostics.update(native_used=False, decline_reason="forced_decline")
                return None
            return orig_goal_mix(*_a, diagnostics=diagnostics, **_kw)
        _boot_kernel.goal_directed_bootstrap = _decline_first_goal
        try:
            _pricing_mod.clear_search_record()
            rc_mix, col_mix = price_flight(
                fg_ow_ml,
                ow_ml_all_duals,
                0.0,
                cfg,
                replace(params, bootstrap_roots=1, bootstrap_method="astar"),
                heuristic_only=True,
                require_improving=False,
            )
            assert col_mix is not None and math.isfinite(rc_mix)
            rec_mix = _pricing_mod.last_search_record()
            assert mix_calls["n"] >= 2
            assert rec_mix["bootstrap_goal_native"] is False
            assert rec_mix["bootstrap_goal_fallback_s"] > 0.0
        finally:
            _boot_kernel.goal_directed_bootstrap = orig_goal_mix

        # Timeout raised inside compiled sink certification preserves interrupted kernel counters.
        cert_duals_3l = {
            RowKey.cell(1, 0, lv, s): 50.0 for lv in (0, 1, 2) for s in range(40)
        }
        cert_duals_1l = {RowKey.cell(1, 0, 0, s): 50.0 for s in range(40)}
        orig_sink_factory = _pricing_mod._sink_certifier
        orig_outbound_dag = _pricing_mod._outbound_dag
        orig_price_dag_sc = dp_mod.price_dag
        orig_check_dl_sc = _pricing_mod._check_deadline

        def _run_cert_timeout(graph, dmap, *, is_rt: bool):
            state = {"armed": False, "prior_labels": 0}
            def _dl_sc(deadline):
                if state["armed"]:
                    raise _pricing_mod.PricingTimeout("sink cert timeout")
                return orig_check_dl_sc(deadline)
            def _wrap_dag(*a, **kw):
                res = orig_price_dag_sc(*a, **kw)
                state["prior_labels"] += int(res.n_labels)
                return res
            def _wrap_sink_factory(*a, **kw):
                real = orig_sink_factory(*a, **kw)
                def _armed_cert(*ca, **ckw):
                    state["armed"] = True
                    return real(*ca, **ckw)
                return _armed_cert
            def _wrap_outbound(prep, arr_off, inc, dl, keep, certify, *, record_budget):
                def _armed_rt_cert(*ca, **ckw):
                    state["armed"] = True
                    return certify(*ca, **ckw)
                return orig_outbound_dag(
                    prep, arr_off, inc, dl, keep, _armed_rt_cert, record_budget=record_budget
                )
            _pricing_mod._check_deadline = _dl_sc
            dp_mod.price_dag = _wrap_dag
            if is_rt:
                _pricing_mod._outbound_dag = _wrap_outbound
            else:
                _pricing_mod._sink_certifier = _wrap_sink_factory
            try:
                _pricing_mod.clear_search_record()
                with pytest.raises(_pricing_mod.PricingTimeout):
                    price_flight(
                        graph,
                        dmap,
                        0.0,
                        cfg_1l if len(graph.levels) == 1 else cfg,
                        replace(params, bootstrap_roots=0),
                        require_improving=False,
                    )
                return _pricing_mod.last_search_record(), state["prior_labels"]
            finally:
                _pricing_mod._check_deadline = orig_check_dl_sc
                dp_mod.price_dag = orig_price_dag_sc
                _pricing_mod._sink_certifier = orig_sink_factory
                _pricing_mod._outbound_dag = orig_outbound_dag

        for g_sc, d_sc, rt_flag in (
            (fg_ow_ml, cert_duals_3l, False),
            (fg_1l_ow, cert_duals_1l, False),
            (fg_rt, lv0_rt_duals, True),
        ):
            rec_sc, prior_sc = _run_cert_timeout(g_sc, d_sc, is_rt=rt_flag)
            assert rec_sc["n_labels"] > prior_sc
            assert rec_sc["attempts"] >= 1
            assert rec_sc["status"] == "CANCELLED"

        # Single-level main-search timeout after DP bootstrap keeps bootstrap labels separate.
        orig_bcc = _pricing_mod._best_column_compiled
        bcc_calls = {"n": 0}
        def _timeout_second_bcc(*a, **kw):
            bcc_calls["n"] += 1
            if bcc_calls["n"] == 2:
                raise _pricing_mod.PricingTimeout("main entry timeout")
            return orig_bcc(*a, **kw)
        _pricing_mod._best_column_compiled = _timeout_second_bcc
        try:
            _pricing_mod.clear_search_record()
            with pytest.raises(_pricing_mod.PricingTimeout):
                price_flight(
                    fg_1l_ow,
                    ow_1l_duals,
                    0.0,
                    cfg_1l,
                    replace(params, bootstrap_roots=1, bootstrap_method="dp"),
                    heuristic_only=False,
                    require_improving=False,
                )
            rec_1l_sep = _pricing_mod.last_search_record()
            assert rec_1l_sep["bootstrap_dp_labels"] > 0
            assert rec_1l_sep["bootstrap_labels"] == rec_1l_sep["bootstrap_dp_labels"]
            assert rec_1l_sep["n_labels"] == 0
            assert rec_1l_sep["attempts"] == 0
            assert rec_1l_sep["status"] is None
        finally:
            _pricing_mod._best_column_compiled = orig_bcc

        # Back-to-back early bootstrap exit without clear_search_record must reset bootstrap_dp_labels.
        from freespace_sim.planner.colgen import dp_prepare as _dp_prep

        orig_prep_for = _dp_prep.prepared_for
        _dp_prep.prepared_for = lambda *_a, **_kw: (
            _dp_prep.PreparedTopology(unsupported_reason="forced_skip"),
            _dp_prep.PreparedRows(),
        )
        try:
            price_flight(
                fg_1l_ow,
                ow_1l_duals,
                0.0,
                cfg_1l,
                replace(params, bootstrap_roots=1, bootstrap_method="dp"),
                heuristic_only=True,
                require_improving=False,
            )
            assert _pricing_mod.last_search_record()["bootstrap_dp_labels"] == 0
        finally:
            _dp_prep.prepared_for = orig_prep_for


def test_solve_zeta_unified_2d_cap3_one_way_and_round_trip_ground_pad():
    """Unified 2D cap=3 lets 3 crossing flights share 80 m while keeping customer ground pads cap=1."""
    from freespace_sim.planner.colgen.solver import _static_wall_conflict
    from freespace_sim.planner.colgen.zeta import ZetaOptions
    from freespace_sim.planner.colgen.zeta_solver import solve_zeta

    cfg = SimConfig(
        planner="colgen",
        flight_levels_m=(80.0,),
        airspace_ceiling_m=125.0,
        corridor_height_m=14.0,
        max_ground_delay_s=240.0,
        max_detour_factor=2.5,
        terminal_airspace_always_active=True,
        fixed_exit_lanes=True,
        region_size_m=(12_000.0, 12_000.0),
    )
    opts = ZetaOptions(
        connection_mode="hex12",
        forward_cruise=True,
        compiled_loop=False,
        compiled_history=False,
        compiled_route_coverage=False,
        native_state_index=False,
    )
    params = ColGenParams(
        solver="highs",
        max_air_overrun_hops=4,
        seed_ladder_steps=10,
        time_limit_s=30.0,
        ip_time_limit_s=5.0,
        ip_reserve_s=3.0,
        cell_capacity=3,
        ground_pad_capacity=1,
    )

    # 1. Three crossing one-way flights share cell (0, 0, 0, step) at zero delay.
    ow_reqs = [
        FlightRequest(1, _point((-3, 0), cfg), _point((3, 0), cfg), 0.0),
        FlightRequest(2, _point((0, -3), cfg), _point((0, 3), cfg), 0.0),
        FlightRequest(3, _point((-3, 3), cfg), _point((3, -3), cfg), 0.0),
    ]
    ow_res = solve_zeta(ow_reqs, cfg, (), params, options=opts)
    assert ow_res.stats["served"] == 3 and ow_res.stats["denied"] == 0
    assert ow_res.stats["objective_cost"] == pytest.approx(0.0)
    assert ow_res.stats["violated_rows"] == 0
    assert ow_res.stats["collision_audit_mode"] == "row_capacity_2d"
    assert ow_res.stats["cell_row_peak_occupancy"] == 3
    assert ow_res.stats["static_level_coloring"]["colorable"] is True
    assert ow_res.stats["static_level_coloring"]["static_level_flights"] == 3
    assert "2D sector row capacity" in ow_res.stats["certificate_scope"]
    assert ow_res.stats["collision_pair"] is None
    # Static-wall audit still rejects an intent entering a permanent terminal wall.
    wall_term = Terminal("wall", 1, 180.0)
    assert _static_wall_conflict(
        list(ow_res.intents.values()), cfg, [(_point((0, 0), cfg), wall_term)]
    ) == (1, -1)

    # sim.run batch filing rejects cell_capacity > 1 explicitly.
    with pytest.raises(NotImplementedError, match="requires cell_capacity=1"):
        _run_direct_batch(ow_reqs, cfg, params)

    # 2. Two round-trip flights sharing one customer ground pad must serialize level=-1 dwell.
    hub = Terminal("hub", 4, 180.0)
    statics = ((_point((0, 0), cfg), hub),)
    rt_reqs = [
        FlightRequest(
            1, _point((0, 0), cfg), _point((4, 0), cfg), 0.0,
            origin_terminal=hub, return_to_origin=True, turnaround_s=20.0,
        ),
        FlightRequest(
            2, _point((0, 0), cfg), _point((4, 0), cfg), 0.0,
            origin_terminal=hub, return_to_origin=True, turnaround_s=20.0,
        ),
    ]
    rt_res = solve_zeta(rt_reqs, cfg, statics, params, options=opts)
    assert rt_res.stats["served"] == 2 and rt_res.stats["denied"] == 0
    assert rt_res.stats["violated_rows"] == 0
    assert rt_res.stats["ground_pad_peak_occupancy"] == 1
    assert rt_res.master.is_claim_feasible(rt_res.columns)
    pad_sets = [
        {r for r in col.claims if r.kind == "cell" and r.level == -1}
        for col in rt_res.columns.values()
    ]
    assert all(pad_sets)
    assert pad_sets[0].isdisjoint(pad_sets[1])
    assert rt_res.master.row_index.cap(next(iter(pad_sets[0]))) == 1
    air_row = next(r for r in rt_res.columns[1].claims if r.kind == "cell" and r.level == 0)
    assert rt_res.master.row_index.cap(air_row) == 3

    # 3. Identical one-way customer flights must serialize on level=-1 even under cell_capacity=3.
    same_ow = [
        FlightRequest(1, _point((0, 0), cfg), _point((4, 0), cfg), 0.0),
        FlightRequest(2, _point((0, 0), cfg), _point((4, 0), cfg), 0.0),
    ]
    same_res = solve_zeta(same_ow, cfg, (), params, options=opts)
    assert same_res.stats["served"] == 2 and same_res.stats["denied"] == 0
    assert same_res.stats["ground_pad_peak_occupancy"] == 1
    assert same_res.stats["objective_cost"] > 0.0

    # 4. Multiple flight levels with cell_capacity > 1 must be rejected.
    with pytest.raises(ValueError, match="single nominal flight level"):
        solve_zeta(
            same_ow,
            replace(cfg, flight_levels_m=(80.0, 95.0)),
            (),
            params,
            options=opts,
        )


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_solve_zeta_unified_2d_lifted_3d_across_2_to_5_levels(k: int):
    """solve_zeta unified 2D cap=k lifts crossing and round-trip flights cleanly across k=2..5."""
    from freespace_sim.planner.colgen.zeta import ZetaOptions
    from freespace_sim.planner.colgen.zeta_solver import solve_zeta
    from freespace_sim.verify import find_interflight_conflict

    levels = tuple(80.0 + 15.0 * j for j in range(k))
    cfg = SimConfig(
        planner="zeta",
        flight_levels_m=levels,
        airspace_ceiling_m=max(125.0, levels[-1] + 20.0),
        corridor_height_m=14.0,
        max_ground_delay_s=240.0,
        max_detour_factor=2.5,
        cost_altitude_change_per_s=2.0,
        terminal_airspace_always_active=True,
        fixed_exit_lanes=True,
        region_size_m=(12_000.0, 12_000.0),
    )
    opts = ZetaOptions(
        connection_mode="hex12",
        forward_cruise=True,
        compiled_loop=False,
        compiled_history=False,
        compiled_route_coverage=False,
        native_state_index=False,
    )
    params = ColGenParams(
        solver="highs",
        max_air_overrun_hops=4,
        seed_ladder_steps=10,
        time_limit_s=30.0,
        ip_time_limit_s=5.0,
        ip_reserve_s=3.0,
        cell_capacity=k,
        ground_pad_capacity=1,
    )
    cross_paths = [
        ((-3, 0), (3, 0)),
        ((0, -3), (0, 3)),
        ((-3, 3), (3, -3)),
        ((3, 0), (-3, 0)),
        ((0, 3), (0, -3)),
    ]
    ow_reqs = [
        FlightRequest(i + 1, _point(o, cfg), _point(d, cfg), 0.0)
        for i, (o, d) in enumerate(cross_paths[:k])
    ]
    ow_res = solve_zeta(ow_reqs, cfg, (), params, options=opts)
    assert ow_res.stats["served"] == k and ow_res.stats["denied"] == 0
    assert ow_res.stats["collision_audit_mode"] == "unified_2d_lifted_3d"
    assert ow_res.stats["lift_3d"]["k_levels"] == k
    assert ow_res.stats["collision_pair"] is None
    assert find_interflight_conflict(list(ow_res.intents.values()), cfg, ()) is None

    if k in (2, 3):
        # Round-trip unified 3D lift preserves customer ground-pad cap=1 and full 3D feasibility.
        hub = Terminal("hub", 4, 180.0)
        statics = ((_point((0, 0), cfg), hub),)
        rt_reqs = [
            FlightRequest(
                1, _point((0, 0), cfg), _point((4, 0), cfg), 0.0,
                origin_terminal=hub, return_to_origin=True, turnaround_s=20.0,
            ),
            FlightRequest(
                2, _point((0, 0), cfg), _point((4, 0), cfg), 0.0,
                origin_terminal=hub, return_to_origin=True, turnaround_s=20.0,
            ),
        ]
        rt_res = solve_zeta(rt_reqs, cfg, statics, params, options=opts)
        assert rt_res.stats["served"] == 2
        assert rt_res.stats["ground_pad_peak_occupancy"] == 1
        assert rt_res.stats["collision_audit_mode"] == "unified_2d_lifted_3d"
        assert find_interflight_conflict(list(rt_res.intents.values()), cfg, statics) is None


def test_lift_3d_k2_triangle_mid_switch_and_zeta_downward_nudge():
    """At k=2, a 3-flight odd cycle uses a mid-flight switch at 0 delay and nudges down with headroom."""
    from freespace_sim.planner.colgen.lift_3d import lift_2d_schedule_to_3d
    from freespace_sim.planner.colgen.network import terminal_catalog
    from freespace_sim.planner.colgen.translate import Column
    from freespace_sim.planner.colgen.zeta import ZetaOptions
    from freespace_sim.verify import find_interflight_conflict

    cfg = SimConfig(
        planner="zeta",
        flight_levels_m=(80.0, 95.0),
        airspace_ceiling_m=125.0,
        corridor_height_m=14.0,
        max_ground_delay_s=64.0,
        max_detour_factor=2.5,
        cost_altitude_change_per_s=2.0,
        terminal_airspace_always_active=True,
        fixed_exit_lanes=True,
        region_size_m=(12_000.0, 12_000.0),
    )
    opts = ZetaOptions(
        connection_mode="hex12",
        forward_cruise=True,
        compiled_loop=False,
        compiled_history=False,
        compiled_route_coverage=False,
        native_state_index=False,
    )
    # Geodesic hex-parallelogram K3 triangle with 6 distinct endpoints and max cell-step load 2:
    # A=(0, 0) at hover_end+12s (F1 vs F2), B=(0, 4) at hover_end+28s (F2 vs F3),
    # C=(4, 4) at hover_end+44s (F1 vs F3). F3 has t_request=16s (base_step=4) so delay=0.
    reqs = [
        FlightRequest(1, _point((-3, 0), cfg), _point((4, 7), cfg), 0.0),
        FlightRequest(2, _point((0, -3), cfg), _point((0, 7), cfg), 0.0),
        FlightRequest(3, _point((-3, 4), cfg), _point((7, 4), cfg), 16.0),
    ]
    sel = {
        1: Column(
            1, 0, 0, None, None,
            tuple((q, 0) for q in range(-3, 5)) + tuple((4, r) for r in range(1, 8)),
            0.0,
        ),
        2: Column(2, 0, 0, None, None, tuple((0, r) for r in range(-3, 8)), 0.0),
        3: Column(3, 4, 0, None, None, tuple((q, 4) for q in range(-3, 8)), 0.0),
    }
    catalog = terminal_catalog(reqs, (), cfg)
    cfg_2d = replace(cfg, flight_levels_m=(80.0,))
    cat_2d = terminal_catalog(reqs, (), cfg_2d)
    claim_params = ColGenParams(cell_capacity=2, ground_pad_capacity=1, max_air_overrun_hops=4)
    from freespace_sim.planner.colgen.network import build_flight_graph, column_claims

    sel = {
        fid: replace(
            col,
            claims=column_claims(
                col,
                build_flight_graph(reqs[fid - 1], cfg_2d, cat_2d, claim_params, _ground_pad_rows=True),
                cfg_2d,
            ),
        )
        for fid, col in sel.items()
    }
    # At max_ground_delay_s=0, Stage 0 must resolve the triangle via mid-flight switch with 0 conflicts.
    cfg_tight = replace(cfg, max_ground_delay_s=0.0)
    params_tight = ColGenParams(solver="highs", cell_capacity=2, ground_pad_capacity=1, max_air_overrun_hops=0)
    res_tight = lift_2d_schedule_to_3d(
        sel, list(sel.values()), reqs, cfg_tight, catalog, params_tight,
        pricing_mode="zeta", zeta_options=opts,
    )
    assert len(res_tight.intents) == 3
    assert find_interflight_conflict(list(res_tight.intents.values()), cfg_tight, ()) is None
    assert res_tight.diagnostics["coloring_methods"].get("milp_oct", 0) >= 1
    assert res_tight.diagnostics["stage0"]["level_counts"].get("mid", 0) >= 1

    # With ground-delay headroom, Stage 2 Zeta* downward nudge cuts total 3D cost strictly below Stage 0.
    params_flex = ColGenParams(solver="highs", cell_capacity=2, ground_pad_capacity=1, max_air_overrun_hops=4)
    res_flex = lift_2d_schedule_to_3d(
        sel, list(sel.values()), reqs, cfg, catalog, params_flex,
        pricing_mode="zeta", zeta_options=opts,
    )
    assert len(res_flex.intents) == 3
    assert find_interflight_conflict(list(res_flex.intents.values()), cfg, ()) is None
    assert res_flex.diagnostics["final"]["total_3d_cost"] < res_flex.diagnostics["stage0"]["total_3d_cost"]
