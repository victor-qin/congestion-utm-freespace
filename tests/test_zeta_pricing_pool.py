"""Zeta's persistent pricing workers change work, never answers."""
from __future__ import annotations

import os
import signal
import time
from dataclasses import fields, replace

import pytest

from freespace_sim.config import SimConfig
from freespace_sim.planner import hexgrid as hg
from freespace_sim.planner.colgen.network import RowIndex, RowKey, StaticTerminalCatalog, build_flight_graph
from freespace_sim.planner.colgen.params import ColGenParams
from freespace_sim.planner.colgen.translate import Column
from freespace_sim.planner.colgen.zeta import ZetaGraph, ZetaOptions, price_zeta
from freespace_sim.types import FlightRequest, vec


def _cfg(**overrides) -> SimConfig:
    values = {
        "planner": "colgen",
        "flight_levels_m": (100.0,),
        "airspace_ceiling_m": 125.0,
        "region_size_m": (20_000.0, 20_000.0),
        "terminal_airspace_always_active": True,
        "max_ground_delay_s": 48.0,
    }
    values.update(overrides)
    return SimConfig(**values)


def _request(flight_id: int, origin, destination, cfg: SimConfig) -> FlightRequest:
    def point(cell):
        x, y = hg.hex_center(*cell, hg.circumradius(cfg))
        return vec(x, y, cfg.ground_level_m)

    return FlightRequest(flight_id, point(origin), point(destination), 0.0, 0.0)


def _params(**overrides) -> ColGenParams:
    values = {
        "solver": "highs",
        "iteration_ip_time_limit_s": 0.0,
        "lp_gap": 1e-4,
        "max_air_overrun_hops": 0,
        "max_iterations": 3,
        "time_limit_s": 120.0,
        "n_heuristic_tries": 16,
        # PINNED to the sequential loop, deliberately not the shipped default of 4.  These
        # are unit tests on five-flight problems: a pool would spawn four processes that
        # each re-import numba and rebuild every graph, which costs seconds per test and
        # buys nothing.  The tests that mean to exercise the pool ask for it by name.  The
        # SHIPPED default is pinned separately, in `test_experiment_run.py`.
        "n_pricing_workers": 0,
    }
    values.update(overrides)
    return ColGenParams(**values)


def test_zeta_native_preparation_deadline_releases_waiters_and_compilers(monkeypatch):
    """Native preparation must bound lock waits and reap its compiler on timeout."""
    import subprocess
    import sys
    from freespace_sim.planner.zeta import native as zeta_native

    started = time.perf_counter()
    zeta_native._LOAD_LOCK.acquire()
    try:
        with pytest.raises(TimeoutError):
            zeta_native.prepare_compiled_loop(started + 0.03)
    finally:
        zeta_native._LOAD_LOCK.release()
    assert time.perf_counter() - started < 2.0

    children = []
    popen = subprocess.Popen

    def record_child(*args, **kwargs):
        """Retain the process handle so the timeout test can verify child cleanup."""
        child = popen(*args, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(subprocess, "Popen", record_child)
    with pytest.raises(TimeoutError):
        zeta_native._run([sys.executable, "-c", "import time; time.sleep(30)"],
                         time.perf_counter() + 0.05)
    assert children and all(child.poll() is not None for child in children)


def _zeta_pool_case(
    *, capped: bool = False, early_return: bool = False, compiled_loop: bool = False,
    completion_bounds: tuple[str, ...] = (), shared_cache: bool = False,
    strong_history: bool = False, compiled_history: bool = False,
    history_group_skips: bool = False, route_coverage_cache: bool = False,
    compiled_route_coverage: bool = False, merge_shorter: bool = False,
) -> tuple[dict[int, ZetaGraph], ColGenParams]:
    """Build a finite any-angle domain small enough for repeated exact pool comparisons.

    Parameters
    ------------
    - capped (bool): stop each search at one label to exercise incomplete certificates.
    - early_return (bool): stop on a useful column or a proof that none can improve the master.
    - compiled_loop (bool): run the same search through its compiled orchestration.
    - completion_bounds (tuple[str, ...]): optional certified completion relaxations.
    - shared_cache (bool): share price-independent physical legs and exact timing windows.
    - strong_history (bool): compare differing length sequences with a certified price margin.
    - compiled_history (bool): use the compiled exact comparison helper inside the native loop.
    - history_group_skips (bool): skip broad groups that cannot satisfy strict dominance.
    - route_coverage_cache (bool): reuse complete route coverage with fresh prices.
    - compiled_route_coverage (bool): compile the persistent coverage index methods.
    - merge_shorter (bool): align unequal-length arrivals for guarded comparisons.

    Return
    --------
    - output (tuple): two independent flight graphs and their shared pricing parameters.
    """
    cfg = _cfg(max_ground_delay_s=8.0, max_detour_factor=2.0)
    params = _params(n_pricing_workers=2, max_air_overrun_hops=1)
    catalog = StaticTerminalCatalog((), cfg)
    row_index = RowIndex()
    options = ZetaOptions(backend="compiled", lazy_successors=True,
                          max_labels=1 if capped else 250_000, early_return=early_return,
                          compiled_loop=compiled_loop, completion_bounds=completion_bounds,
                          leg_cache=shared_cache, persistent_timing_cache=shared_cache,
                          history_dominance=strong_history, expire_history=strong_history,
                          strong_history_dominance=strong_history, compiled_history=compiled_history,
                          history_group_skips=history_group_skips,
                          route_coverage_cache=route_coverage_cache,
                          compiled_route_coverage=compiled_route_coverage,
                          merge_shorter_histories=merge_shorter,
                          arrival_snap_s=8.0 if merge_shorter else 0.0,
                          speed_fraction=0.75 if merge_shorter else 0.05)
    cases = [
        (_request(9, (0, 0), (2, 0), cfg), {(0, 0), (1, 0), (1, -1), (2, 0)}),
        (_request(3, (0, 0), (0, 2), cfg), {(0, 0), (0, 1), (-1, 1), (0, 2)}),
    ]
    return {
        request.flight_id: ZetaGraph(
            replace(build_flight_graph(request, cfg, catalog, params),
                    corridor_cells=frozenset(cells), max_air_hops=3),
            cfg, row_index, options,
        )
        for request, cells in cases
    }, params


@pytest.mark.parametrize('capped,early_return,compiled_loop,shared_cache,strong_history,compiled_history,history_group_skips,route_coverage_cache,compiled_route_coverage', [
    (False, False, False, False, False, False, False, False, False),
    (True, False, False, False, False, False, False, False, False),
    (False, True, False, False, False, False, False, False, False),
    (True, True, False, False, False, False, False, False, False),
    (False, True, True, False, False, False, False, False, False),
    (True, False, True, False, False, False, False, False, False),
    (False, False, True, True, False, False, False, False, False),
    (False, True, False, True, False, False, False, False, False),
    (True, False, True, True, False, False, False, False, False),
    (False, False, True, False, True, False, False, False, False),
    (False, True, False, False, True, False, False, False, False),
    (True, False, True, False, True, False, False, False, False),
    (False, False, True, False, True, True, False, False, False),
    (False, True, True, False, True, True, False, False, False),
    (True, False, True, False, True, True, False, False, False),
    (False, False, True, False, True, True, True, False, False),
    (False, True, False, False, True, False, True, False, False),
    (True, False, True, False, True, True, True, False, False),
    (False, False, True, False, True, True, True, True, False),
    (False, True, False, False, False, False, False, True, False),
    (True, False, True, False, False, False, False, True, False),
    (False, False, True, False, True, True, True, True, True),
    (False, True, True, False, False, False, False, True, True),
    (True, False, True, False, False, False, False, True, True),
    (False, True, True, True, True, True, True, True, True),
    (True, True, True, True, True, True, True, True, True),
    (False, False, True, True, "merge", True, True, True, True),
    (True, True, True, True, "merge", True, True, True, True),
    (False, True, False, True, "merge", False, True, True, False),
    (False, False, True, True, "lattice", True, True, True, True),
    (True, True, True, True, "lattice", True, True, True, True),
    (False, False, True, True, "shorter", True, True, True, True),
    (False, False, True, True, "forward_dp", True, True, True, True),
    (True, True, True, True, "forward_dp", True, True, True, True),
    (True, True, False, True, "shorter", False, True, True, False),
    (False, False, True, True, "shorter-indexed", True, True, True, True),
    (False, False, True, True, "lattice-indexed", True, True, True, True),
    (False, False, True, True, "forward_dp-indexed", True, True, True, True),
    (True, True, True, True, "forward_dp-indexed", True, True, True, True),
    (False, False, True, True, "merge-snap", True, True, True, True),
    (False, True, False, True, "merge-snap", False, True, True, False),
    (True, True, True, True, "forward_dp-snap", True, True, True, True),
    (False, False, True, True, "hub", True, True, True, True),
], ids=['exact-best-column', 'work-cap-best-column', 'exact-early-column', 'work-cap-early-column', 'compiled-loop-early-column', 'compiled-loop-work-cap', 'shared-native-exact', 'shared-compact-early', 'shared-native-cap', 'strong-native-exact', 'strong-compact-early', 'strong-native-cap', 'compiled-history-exact', 'compiled-history-early', 'compiled-history-cap', 'skip-groups-native-exact', 'skip-groups-compact-early', 'skip-groups-native-cap', 'route-coverage-native-exact', 'route-coverage-compact-early', 'route-coverage-native-cap', 'compiled-coverage-exact', 'compiled-coverage-early', 'compiled-coverage-cap', 'all-native-early', 'all-native-cap', 'merged-native-exact', 'merged-native-cap', 'merged-compact-early', 'lattice-native-exact', 'lattice-native-cap', 'shorter-native-exact', 'forward-dp-exact', 'forward-dp-cap', 'shorter-compact-cap', 'indexed-full-exact', 'indexed-radius-exact', 'indexed-forward-dp-exact', 'indexed-forward-dp-cap', 'snap-merged-native-exact', 'snap-merged-compact-early', 'snap-forward-dp-cap', 'hub-dijkstra-native-exact'])
@pytest.mark.parametrize("completion_bounds", [(), ("arrival", "resource", "selected", "crossing")])
def test_zeta_persistent_workers_match_serial_with_changed_prices_and_claims(
    capped, early_return, compiled_loop, shared_cache, strong_history, compiled_history,
    history_group_skips, route_coverage_cache, compiled_route_coverage, completion_bounds,
):
    """Parallel seeds and later prices retain serial columns while reusing the same workers."""
    pytest.importorskip("numba")
    if compiled_loop:
        pytest.importorskip("Cython")
    from freespace_sim.planner.colgen.zeta_pool import ZetaPricingPool, build_seed_columns

    price_snap = isinstance(strong_history, str) and strong_history.endswith("-snap")
    if price_snap:
        strong_history = strong_history.removesuffix("-snap")
    native_state_index = isinstance(strong_history, str) and strong_history.endswith("-indexed")
    if native_state_index:
        strong_history = strong_history.removesuffix("-indexed")
    forward_dp = strong_history == "forward_dp"
    merge_equivalent = strong_history == "merge"
    merge_shorter = strong_history == "shorter"
    lattice = strong_history == "lattice"
    hub = strong_history == "hub"
    strong_history = bool(strong_history)
    graphs, params = _zeta_pool_case(capped=capped, early_return=early_return,
                                     compiled_loop=compiled_loop, completion_bounds=completion_bounds,
                                     shared_cache=shared_cache, strong_history=strong_history,
                                     compiled_history=compiled_history,
                                     history_group_skips=history_group_skips,
                                     route_coverage_cache=route_coverage_cache,
                                     compiled_route_coverage=compiled_route_coverage,
                                     merge_shorter=merge_shorter)
    if forward_dp:
        graphs = {fid: type(graph)(graph.fg, graph.cfg, graph.row_index,
                                  replace(graph.options, traversal="forward_dp", forward_cruise=True,
                                          connection_mode="hex12", lattice_distance_bound=True,
                                          merge_equivalent_histories=True, merge_shorter_histories=True))
                  for fid, graph in graphs.items()}
    if merge_equivalent:
        for graph in graphs.values():
            graph.options = replace(graph.options, merge_equivalent_histories=True)
    if lattice:
        graphs = {fid: type(graph)(graph.fg, graph.cfg, graph.row_index,
                                  replace(graph.options, lattice_distance_bound=True,
                                          connection_radius_m=2.0*graph.pitch))
                  for fid, graph in graphs.items()}
    if hub:
        graphs = {fid: type(graph)(graph.fg, graph.cfg, graph.row_index,
                                  replace(graph.options, connection_mode="hex12",
                                          lattice_distance_bound=True, hub_distance=True))
                  for fid, graph in graphs.items()}
    assert all(
        graph._cells is None and not getattr(graph.fg.corridor_cells, "is_materialized", False)
        for graph in graphs.values()
    )
    if native_state_index:
        for graph in graphs.values():
            graph.options = replace(graph.options, native_state_index=True)
    if price_snap:
        for graph in graphs.values():
            graph.options = replace(graph.options, price_snap=True)
    serial_graphs = {
        fid: type(graph)(graph.fg, graph.cfg, graph.row_index,
                         replace(graph.options, native_state_index=False) if native_state_index
                         else graph.options)
        for fid, graph in graphs.items()
    }
    nominal = {fid: graph.seed_columns(params) for fid, graph in serial_graphs.items()}
    supplied = {
        fid: (replace(columns[0], departure_step=1, delay_s=-100.0, claims=frozenset()),) * 2
        for fid, columns in nominal.items()
    }
    expected_seeds = tuple(
        (fid, build_seed_columns(serial_graphs[fid], params, supplied[fid])) for fid in sorted(graphs)
    )
    known = {fid: result.columns for fid, result in expected_seeds}
    rows = sorted({row for columns in known.values() for column in columns for row in column.claims})
    prices = {row: (-0.25, 0.5, 3.0)[index % 3] for index, row in enumerate(rows)}
    if price_snap:
        # LP-like noise on every fourth row; workers must withhold exactly what serial does.
        prices = {row: (2e-9 if index % 4 == 0 else value)
                  for index, (row, value) in enumerate(prices.items())}
    block = max(known[3][0].claims)
    flights = {3: 7.25, 9: 19.5}
    if early_return:
        known = {fid: () for fid in graphs}
    sweeps = []
    returned_early = False
    proved_no_improvement = False
    inputs = [
        (prices, frozenset(), flights),
        ({row: -2.0 * value for row, value in prices.items()}, frozenset({block}), flights),
        (prices, frozenset(), {fid: params.M + 1_000_000.0 for fid in graphs}),
    ]
    shorter_prices = {RowKey.cell(10_000, 10_000, 0, 0): -100.0}
    if merge_shorter and not capped:
        inputs.append((shorter_prices, frozenset(), flights))
    with ZetaPricingPool(graphs, params) as pool:
        seeded = pool.run_seed_sweep(supplied)
        assert seeded.complete and seeded.failure is None
        assert seeded.results == expected_seeds
        assert all(result.complete and result.provided_primary in result.columns
                   for _fid, result in seeded.results)
        seed_identity = {(r["flight_id"], r["worker"], r["pid"])
                         for r in seeded.flight_records}
        blocked_seeds = pool.run_seed_sweep(supplied, frozenset({block}))
        assert blocked_seeds.complete and blocked_seeds.failure is None
        assert blocked_seeds.results == tuple(
            (fid, build_seed_columns(serial_graphs[fid], params, supplied[fid], frozenset({block})))
            for fid in sorted(graphs)
        )
        assert all(column.claims.isdisjoint({block}) for _fid, result in blocked_seeds.results
                   for column in result.columns)
        for duals, forbidden, flight_duals in inputs:
            expected = tuple(
                (fid, price_zeta(serial_graphs[fid], duals, flight_duals[fid], params,
                                 known_columns=known[fid], forbidden_rows=forbidden))
                for fid in sorted(graphs)
            )
            sweep = pool.run_sweep(duals, flight_duals, known, forbidden)
            sweeps.append(sweep)
            assert sweep.complete and sweep.failure is None
            assert tuple(fid for fid, _result in sweep.results) == tuple(sorted(graphs))
            counters = {field.name: 0 for field in fields(expected[0][1])
                        if field.name in {"wall_s", "bound_build_s",
                                          "topology_setup_s", "incumbent_setup_s"}
                        or field.name.startswith(("shared_leg_cache_", "shared_footprint_cache_",
                                                  "persistent_timing_cache_"))}
            assert tuple((fid, replace(result, **counters)) for fid, result in sweep.results) == tuple(
                (fid, replace(result, **counters)) for fid, result in expected
            )
            if capped or not early_return or flight_duals is not flights:
                assert all(result.complete is not capped
                           or ((merge_equivalent or merge_shorter) and result.reason == "merge_uncertainty"
                               and result.merge_error_bound > 0.0 and not result.complete)
                           for _fid, result in sweep.results)
            if price_snap and duals is not shorter_prices:
                assert all(result.snapped_rows > 0 for _fid, result in sweep.results)
            if duals is shorter_prices and not completion_bounds:
                assert any(result.shorter_histories_merged > 0 for _fid, result in sweep.results)
            for fid, result in sweep.results:
                if result.reason == "improving_column":
                    returned_early = True
                    assert early_return and not result.complete
                    assert result.column not in known[fid]
                    assert result.reduced_cost > params.epsilon
                if result.reason == "no_improvement":
                    proved_no_improvement = True
                    assert early_return and result.complete
                    assert result.reduced_cost <= result.upper_bound <= params.epsilon
                if result.column is not None:
                    assert result.column.claims.isdisjoint(forbidden)
                    known[fid] = (result.column,)
            assert sweep.task_s == pytest.approx(sum(r["task_s"] for r in sweep.flight_records))
        processes = [channel.proc for channel in pool._channels or ()]
        assert seeded.setup_s > 0.0
        assert blocked_seeds.setup_s == 0.0 and all(s.setup_s == 0.0 for s in sweeps)
        identities = [{(r["flight_id"], r["worker"], r["pid"]) for r in sweep.flight_records}
                      for sweep in sweeps]
        assert all(identity == seed_identity for identity in identities)
        assert len({pid for _fid, _worker, pid in identities[0]}) == 2
        assert os.getpid() not in {pid for _fid, _worker, pid in identities[0]}
    assert all(not process.is_alive() for process in processes)
    assert returned_early is early_return
    assert proved_no_improvement is (early_return and not capped)


@pytest.mark.parametrize("cache_bytes", [None, 0], ids=["keep-graphs", "release-graphs"])
def test_zeta_rebalanced_owners_and_column_deltas_keep_serial_results(cache_bytes, monkeypatch):
    """Moving a flight between workers and shipping only new columns never changes results.

    After shipping columns to the real initial owners, flights 3 and 12 are assigned high
    measured costs. One moves from worker 0 to worker 1. A later sweep appends a column
    (delta shipping) and then replaces the known list outright (full resend). Every sweep
    must match serial pricing exactly. With a zero graph budget every worker releases each
    graph once priced and rebuilds it cold from a resent definition the next sweep, which
    must not change results either.
    """
    pytest.importorskip("numba")
    from freespace_sim.planner.colgen.zeta_pool import ZetaPricingPool

    graphs, params = _zeta_pool_case()
    original = graphs[3]
    third = replace(original.fg, request=replace(original.fg.request, flight_id=12))
    graphs[12] = ZetaGraph(third, original.cfg, original.row_index, original.options)
    params = replace(params, zeta_worker_cache_bytes=cache_bytes)
    seeds = {fid: tuple(graph.seed_columns(params)) for fid, graph in graphs.items()}
    rows = sorted({row for columns in seeds.values() for column in columns for row in column.claims})
    prices = {row: (0.5, 3.0, -0.25)[index % 3] for index, row in enumerate(rows)}
    flight_duals = {3: 7.25, 9: 19.5, 12: 11.0}
    timers = {
        "wall_s",
        "bound_build_s",
        "topology_setup_s",
        "incumbent_setup_s",
        "queued_destination_check_s",
        "endpoint_dp_s",
    }

    def untimed(results):
        """Zero elapsed-time and cache-traffic fields, which legitimately differ by process."""
        return tuple((fid, replace(result, **{
            field.name: 0 for field in fields(result)
            if field.name in timers or field.name.startswith(
                ("shared_leg_cache_", "shared_footprint_cache_", "persistent_timing_cache_"))
        })) for fid, result in results)

    known = {fid: list(columns[:1]) for fid, columns in seeds.items()}

    def strip(col):
        """Return a wire-equivalent copy of ``col`` without reservation claims."""
        return replace(col, claims=frozenset())

    with ZetaPricingPool(graphs, params) as pool:
        seeded = pool.run_seed_sweep({})
        assert pool.worker_of == {3: 0, 9: 1, 12: 0}
        assert pool._cost == {}
        sent_tasks = {}
        for channel in pool._channels:
            original_send = channel.conn.send

            def record_send(message, *, send=original_send):
                """Observe actual task payloads without changing pipe delivery."""
                if message[0] == "sweep":
                    sent_tasks.update({task[0]: task[2:] for task in message[3]})
                return send(message)

            monkeypatch.setattr(channel.conn, "send", record_send)
        # Round 1 with the exact seeded columns ships zero duplicate columns over IPC.
        seeded_known = {fid: list(res.columns) for fid, res in seeded.results}
        r1_sweep = pool.run_sweep(prices, flight_duals, seeded_known)
        assert r1_sweep.complete and r1_sweep.failure is None
        assert all(payload == ((), True) for payload in sent_tasks.values())
        for step in range(5):
            # Both expensive flights really lived on worker 0 in the first sweep.
            pool._cost = ({3: 1.0, 9: 2.0, 12: 1.0} if step == 0
                          else {3: 10.0, 9: 1.0, 12: 10.0})
            if step == 4:
                pool._cost = {3: 1.0, 9: 10.0, 12: 10.0}
            if step == 1:
                for fid in known:
                    known[fid].append(seeds[fid][-1])
            if step == 3:
                known = {fid: list(columns[:1]) for fid, columns in known.items()}
            expected = tuple(
                (fid, price_zeta(graphs[fid], prices, flight_duals[fid], params,
                                 known_columns=known[fid]))
                for fid in sorted(graphs)
            )
            sweep = pool.run_sweep(prices, flight_duals, known)
            assert sweep.complete and sweep.failure is None
            assert untimed(sweep.results) == untimed(expected)
            expected_owners = {3: 0, 9: 1, 12: 0 if step in (0, 4) else 1}
            if step == 1:
                assert sent_tasks[3] == ((strip(known[3][-1]),), True)
                assert sent_tasks[12] == (tuple(strip(c) for c in known[12]), False)
            if step == 2:
                assert all(payload == ((), True) for payload in sent_tasks.values())
            if step == 3:
                assert all(not extend for _, extend in sent_tasks.values())
            if step == 4:
                assert sent_tasks[12] == (tuple(strip(c) for c in known[12]), False)
            assert all(
                not col.claims for cols, _ in sent_tasks.values() for col in cols
            )
            assert all(
                0.0 <= pool._cost[r["flight_id"]] <= r["task_s"] + 1e-6
                for r in sweep.flight_records
            )
            assert pool.worker_of == expected_owners
            assert {r["flight_id"]: r["worker"] for r in sweep.flight_records} == expected_owners
            assert pool._shipped[expected_owners[12]][12] == tuple(known[12])
        assert pool.graphs_released == (0 if cache_bytes is None else 21)


def test_search_memory_share_pays_worker_footprint_and_refuses_starved_shares():
    """Each search gets an even worker share of the memory limit after fixed costs.

    More workers or a larger parent reserve shrink every search's budget; all shares plus the
    reserve fit within the limit; a share too small for a useful search is refused rather
    than silently capping every search.
    """
    from freespace_sim.planner.colgen.zeta_pool import (
        SEARCH_BYTES_PER_LABEL, search_label_cap, search_memory_bytes,
    )

    gib = 2**30
    base = search_memory_bytes(128 * gib, 12, 400, parent_reserve_bytes=8 * gib)
    assert search_memory_bytes(128 * gib, 24, 400, parent_reserve_bytes=8 * gib) < base
    assert search_memory_bytes(128 * gib, 12, 400, parent_reserve_bytes=16 * gib) < base
    assert 12 * base + 8 * gib < 128 * gib
    assert 0 < search_label_cap(base) * SEARCH_BYTES_PER_LABEL <= base
    with pytest.raises(ValueError, match="fewer workers"):
        search_memory_bytes(8 * gib, 64, 400, parent_reserve_bytes=4 * gib)


def test_graph_budget_preserves_queued_graphs_and_releases_oldest_first():
    """A positive cache budget protects pending work and evicts cold graphs first."""
    from freespace_sim.planner.colgen.zeta_pool import _GraphBudget

    budget = _GraphBudget(100)
    budget.charge(3, 60)
    budget.charge(9, 60)
    assert budget.victims({3, 9}) == ()
    assert budget.victims({3}) == (9,)
    budget.charge(12, 60)
    budget.charge(3, -10)  # A falling RSS never subtracts an existing charge.
    assert budget.victims(set()) == (12,)
    budget.forget(3)
    budget.charge(9, 100)
    assert budget.victims(set()) == ()


def _stop_during_heap_cleanup(*args):
    """Simulate a worker stuck in cleanup after returning all its flight results."""
    from freespace_sim.planner.colgen import zeta_pool

    settle = zeta_pool._settle_worker_heap
    calls = 0

    def stop_after_startup(full):
        """Let startup finish, then wait for the parent's deadline teardown."""
        nonlocal calls
        calls += 1
        if calls > 1:
            os.kill(os.getpid(), signal.SIGSTOP)
        settle(full)

    zeta_pool._settle_worker_heap = stop_after_startup
    zeta_pool._worker_main(*args)


@pytest.mark.parametrize("started", ["before-start", "during-work", "after-results"])
@pytest.mark.parametrize("compiled_loop", [False, True], ids=["interpreted-loop", "compiled-loop"])
@pytest.mark.parametrize("phase", ["seed", "price"])
def test_zeta_expired_sweep_cannot_certify_or_leave_workers_running(
    started, compiled_loop, phase, monkeypatch,
):
    """Deadlines preserve received results without certifying or abandoning missing work."""
    from freespace_sim.planner.colgen.zeta_pool import ZetaPricingPool, build_seed_columns

    if compiled_loop:
        pytest.importorskip("Cython")
    graphs, params = _zeta_pool_case(compiled_loop=compiled_loop)
    if started == "after-results":
        monkeypatch.setattr("freespace_sim.planner.colgen.zeta_pool._worker_main",
                            _stop_during_heap_cleanup)
    with ZetaPricingPool(graphs, params) as pool:
        if started != "before-start":
            pool.start()
        processes = [channel.proc for channel in pool._channels or ()]
        expected = ()
        if started == "during-work":
            # Stop one live worker so the other returns before the in-flight deadline.
            # Process teardown must also reap a child that cannot read its stop message.
            os.kill(processes[0].pid, signal.SIGSTOP)
            fid = next(fid for fid, owner in pool.worker_of.items() if owner == 1)
            expected = ((fid, build_seed_columns(graphs[fid], params) if phase == "seed"
                         else price_zeta(graphs[fid], {}, 0.0, params)),)
        if started == "after-results":
            expected = tuple((fid, build_seed_columns(graphs[fid], params) if phase == "seed"
                              else price_zeta(graphs[fid], {}, 0.0, params)) for fid in sorted(graphs))
        deadline = time.monotonic() + (-1.0 if started == "before-start" else 3.0)
        expired = (pool.run_seed_sweep({}, deadline=deadline) if phase == "seed" else
                   pool.run_sweep({}, {3: 0.0, 9: 0.0}, {}, deadline=deadline))
        assert expired.complete is (started == "after-results")
        assert expired.failure == "deadline"
        if phase == "seed":
            assert expired.results == expected
        else:
            # Parent and worker elapsed times differ; every result and work counter must match.
            timers = dict(wall_s=0.0, bound_build_s=0.0,
                          topology_setup_s=0.0, incumbent_setup_s=0.0)
            assert tuple((fid, replace(result, **timers)) for fid, result in expired.results) == tuple(
                (fid, replace(result, **timers)) for fid, result in expected
            )
        assert all(not process.is_alive() for process in processes)
        with pytest.raises(RuntimeError):
            pool.run_sweep({}, {3: 0.0, 9: 0.0}, {})
    pool.close()


@pytest.mark.parametrize("phase", ["seed", "price"])
def test_zeta_worker_death_returns_incomplete_and_cleans_up_without_waiting_for_deadline(phase):
    """A missing worker must never become a complete pricing certificate or hang a solve."""
    from freespace_sim.planner.colgen.zeta_pool import ZetaPricingPool

    graphs, params = _zeta_pool_case()
    with ZetaPricingPool(graphs, params) as pool:
        pool.start()
        processes = [channel.proc for channel in pool._channels]
        processes[0].kill()
        processes[0].join(timeout=5.0)
        started = time.monotonic()
        result = (pool.run_seed_sweep({}, deadline=started + 30.0) if phase == "seed" else
                  pool.run_sweep({}, {3: 0.0, 9: 0.0}, {}, deadline=started + 30.0))
        assert time.monotonic() - started < 10.0
        assert not result.complete and result.failure is not None
        assert all(not process.is_alive() for process in processes)
        with pytest.raises(RuntimeError):
            pool.run_sweep({}, {3: 0.0, 9: 0.0}, {})


@pytest.mark.parametrize("connection_mode,radius", [
    ("hex12", 480.0), ("hex12_long", 480.0), ("full", 240.0),
])
def test_zeta_supplied_full_seeds_require_explicit_authority_without_widening_pricing(
    connection_mode, radius,
):
    """A shared fixed seed keeps its full claims but never expands restricted search scope."""
    from freespace_sim.planner.colgen.objective import cost_model
    from freespace_sim.planner.zeta.geometry import reservation_claims
    from freespace_sim.planner.colgen.zeta_pool import build_seed_columns

    cfg = _cfg(max_ground_delay_s=0.0, dt_s=4.0, nominal_speed_mps=30.0)
    params = _params(seed_nominal_routes=False)
    request = _request(13, (0, 0), (4, 0), cfg)
    fg = replace(build_flight_graph(request, cfg, [], params),
                 corridor_cells=frozenset({(0, 0), (4, 0)}), max_air_hops=4)
    row_index = RowIndex()
    options = ZetaOptions(connection_mode=connection_mode, connection_radius_m=radius,
                          arrival_snap_s=1.0)
    graph = ZetaGraph(fg, cfg, row_index, options)
    full = ZetaGraph(fg, cfg, row_index, replace(options, connection_mode="full",
                                              connection_radius_m=480.0))
    raw = Column(request.flight_id, 0, 0, None, None, ((0, 0), (4, 0)), -100.0)
    expected = full.canonical_column(raw, cost_model(cfg, params))
    assert expected is not None
    assert expected.claims == reservation_claims(full.intent(expected).volumes, cfg,
                                                row_index=row_index)
    assert build_seed_columns(graph, params, (raw,)).columns == ()
    enabled = ZetaGraph(fg, cfg, row_index, replace(options, seed_validation_radius_m=480.0))
    seeds = build_seed_columns(enabled, params, (raw, raw))
    assert seeds.complete and seeds.columns == (expected,) and seeds.provided_primary == expected
    assert build_seed_columns(enabled, params, (raw,), frozenset({next(iter(expected.claims))})).columns == ()
    assert enabled.canonical_column(raw, cost_model(cfg, params)) is None
    assert build_seed_columns(enabled, replace(params, seed_nominal_routes=True)).columns == ()
    priced = price_zeta(enabled, {}, 0.0, params, known_columns=seeds.columns)
    assert priced.complete and priced.column is None and priced.reason == "infeasible"
    for invalid in (options.connection_radius_m - 1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="seed_validation_radius_m"):
            replace(options, seed_validation_radius_m=invalid)


def test_zeta_startup_dijkstra_guides_seeding_and_keeps_parent_corridors_lazy(monkeypatch):
    """Worker startup precomputes reverse-Dijkstra once for seeding and pricing while parent stays lazy."""
    from freespace_sim.planner.colgen.zeta_solver import solve_zeta
    from freespace_sim.planner.zeta import hub_distance
    from freespace_sim.types import Terminal

    cfg = _cfg(max_ground_delay_s=64.0, max_detour_factor=2.5)
    blocker = (_request(99, (5, 0), (6, 0), cfg).origin, Terminal("blocker", radius=180.0, capacity=2))
    req_a = _request(1, (0, 0), (10, 0), cfg)
    req_b = _request(2, (0, 1), (10, 1), cfg)
    params = _params(max_air_overrun_hops=6, turn_below_90=True)
    row_index = RowIndex()
    row_index.register_terminal(blocker[1])
    fg_a = build_flight_graph(req_a, cfg, [blocker], params)
    base_opts = ZetaOptions(
        connection_mode="hex12", turn_below_90=True, lattice_distance_bound=True,
        arrival_snap_s=1.0, early_return=True,
    )
    assert base_opts.hub_distance is True and base_opts.arrival_pruning == "off"
    euclid_graph = ZetaGraph(fg_a, cfg, row_index, replace(base_opts, hub_distance=False))
    dijkstra_graph = ZetaGraph(build_flight_graph(req_a, cfg, [blocker], params), cfg, row_index,
                               base_opts)
    assert dijkstra_graph._cells is None and not dijkstra_graph.fg.corridor_cells.is_materialized
    euclid_seeds = euclid_graph.seed_columns(params)
    dijkstra_seeds = dijkstra_graph.seed_columns(params)
    assert euclid_seeds and dijkstra_seeds
    assert dijkstra_seeds[0].delay_s == pytest.approx(euclid_seeds[0].delay_s, abs=1e-9)
    assert len(dijkstra_graph._edges) < len(euclid_graph._edges)

    with monkeypatch.context() as patch:
        def unexpected_rebuild(*_args):
            pytest.fail("pricing rebuilt reverse_distances already computed during seeding")

        patch.setattr(hub_distance, "reverse_distances", unexpected_rebuild)
        priced = price_zeta(dijkstra_graph, {}, 0.0, params, known_columns=dijkstra_seeds)
    assert priced.complete or priced.reason == "improving_column"

    created: list[ZetaGraph] = []
    real_init = ZetaGraph.__init__

    def track_parent_graphs(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        created.append(self)

    with monkeypatch.context() as patch:
        patch.setattr(ZetaGraph, "__init__", track_parent_graphs)
        parallel = solve_zeta(
            (req_a, req_b), cfg, [blocker], replace(params, n_pricing_workers=2),
            options=replace(base_opts, hub_distance=True),
        )
    assert len(created) == 2
    assert all(g._cells is None and not g.fg.corridor_cells.is_materialized for g in created)
    serial = solve_zeta(
        (req_a, req_b), cfg, [blocker], replace(params, n_pricing_workers=0),
        options=replace(base_opts, hub_distance=True),
    )
    assert parallel.stats["served"] == serial.stats["served"] == 2
    assert parallel.stats["objective_cost"] == pytest.approx(serial.stats["objective_cost"], abs=1e-6)
    assert parallel.stats["collision_pair"] is None


@pytest.mark.parametrize(
    "connection_mode,connection_radius_m",
    [("hex12", 480.0), ("primitive", 435.0), ("primitive", 525.0)],
    ids=["forward12", "prim433", "prim520"],
)
def test_seed_ladder_shift_bit_exact_and_pool_skips_r1_reship_and_seed_rebalance(
    connection_mode: str, connection_radius_m: float, monkeypatch,
) -> None:
    """Shifted 20-step seed ladders match canonical rebuilds and skip R1 column reshipment/rebalance."""
    from freespace_sim.planner.colgen.objective import cost_model
    from freespace_sim.planner.colgen.zeta_pool import ZetaPricingPool, build_seed_columns
    from freespace_sim.types import Terminal

    cfg = _cfg(max_ground_delay_s=96.0, max_detour_factor=2.5)
    params = _params(
        n_pricing_workers=2,
        turn_below_90=True,
        max_air_overrun_hops=6,
        seed_ladder_steps=20,
        seed_ladder_stride=1,
    )
    hub = Terminal("seed_hub#0", capacity=40, radius=180.0)
    req_out = FlightRequest(
        10, _request(10, (0, 0), (14, 2), cfg).origin,
        _request(10, (0, 0), (14, 2), cfg).dest,
        0.0, 0.0, origin_terminal=hub, dest_terminal=None,
    )
    req_in = FlightRequest(
        11, _request(11, (14, 2), (0, 0), cfg).origin,
        _request(11, (14, 2), (0, 0), cfg).dest,
        0.0, 0.0, origin_terminal=None, dest_terminal=hub,
    )
    row_index = RowIndex()
    row_index.register_terminal(hub)
    opts = ZetaOptions(
        connection_mode=connection_mode,
        connection_radius_m=connection_radius_m,
        forward_cruise=True,
        turn_below_90=True,
        arrival_snap_s=1.0,
        lattice_distance_bound=True,
        hub_distance=True,
        early_return=True,
        backend="compiled",
        compiled_loop=True,
        leg_cache=True,
        persistent_timing_cache=True,
        native_state_index=True,
    )
    static_terms = [(req_out.origin, hub)]
    graphs = {
        req.flight_id: ZetaGraph(build_flight_graph(req, cfg, static_terms, params), cfg, row_index, opts)
        for req in (req_out, req_in)
    }
    model = cost_model(cfg, params)

    # 1. Serial build_seed_columns matches fresh-graph canonical_column bit-for-bit across all 20 shifts.
    serial_seeds = {}
    for fid, graph in graphs.items():
        res = build_seed_columns(graph, params)
        assert res.complete and len(res.columns) >= 21
        serial_seeds[fid] = res
        # Use a brand-new ZetaGraph with an empty _canonical cache so assertions cannot read injected entries.
        fresh_graph = ZetaGraph(graph.fg, cfg, row_index, opts)
        for col in res.columns:
            rebuilt = fresh_graph.canonical_column(
                Column(col.flight_id, col.departure_step, col.level, col.origin_lane_idx,
                       col.dest_lane_idx, col.cell_path, -1.0, frozenset()),
                model,
            )
            assert rebuilt == col

    # Guarded fallback preserves bit-exactness for both outbound & inbound with endpoint_validator,
    # unsnapped arrival_snap_s=0.0, or non-dyadic dt_s.
    for fid, graph in graphs.items():
        val_graph = ZetaGraph(
            graph.fg, cfg, row_index, opts, endpoint_validator=lambda _intent: True,
        )
        assert build_seed_columns(val_graph, params).columns == serial_seeds[fid].columns
        nosnap_opts = replace(opts, arrival_snap_s=0.0)
        nosnap_res = build_seed_columns(ZetaGraph(graph.fg, cfg, row_index, nosnap_opts), params)
        fresh_nosnap = ZetaGraph(graph.fg, cfg, row_index, nosnap_opts)
        for col in nosnap_res.columns:
            assert fresh_nosnap.canonical_column(replace(col, delay_s=-1.0, claims=frozenset()), model) == col
    cfg_nondyadic = _cfg(
        dt_s=0.7, max_ground_delay_s=14.0, max_detour_factor=2.5,
        corridor_width_m=10.0, hover_radius_m=5.0,
    )
    req_nd = _request(12, (0, 0), (5, 0), cfg_nondyadic)
    nd_opts = replace(opts, connection_mode="hex12", connection_radius_m=60.0, arrival_snap_s=0.0)
    nd_fg = build_flight_graph(req_nd, cfg_nondyadic, [], params)
    nd_graph = ZetaGraph(nd_fg, cfg_nondyadic, RowIndex(), nd_opts)
    nd_res = build_seed_columns(nd_graph, replace(params, seed_ladder_steps=3))
    assert len(nd_res.columns) == 4
    fresh_nd = ZetaGraph(nd_fg, cfg_nondyadic, RowIndex(), nd_opts)
    for col in nd_res.columns:
        assert fresh_nd.canonical_column(replace(col, delay_s=-1.0, claims=frozenset()), model) == col

    # 2. Pool caches seeds on workers + parent so R1 skips column reshipment and seed-time rebalance.
    known = {fid: list(res.columns) for fid, res in serial_seeds.items()}
    duals = {next(iter(known[10][0].claims)): 3.0}
    flight_duals = {10: 5.0, 11: 6.0}
    with ZetaPricingPool(graphs, params) as pool:
        seeded = pool.run_seed_sweep({})
        assert seeded.complete and seeded.failure is None
        assert pool._cost == {}
        owners_after_seed = pool.worker_of
        assert tuple((fid, seeded_res) for fid, seeded_res in seeded.results) == tuple(
            (fid, serial_seeds[fid]) for fid in sorted(graphs)
        )
        known_from_pool = {fid: list(res.columns) for fid, res in seeded.results}
        sent_payloads: dict[int, tuple[tuple[Column, ...], bool]] = {}
        for channel in pool._channels or ():
            orig_send = channel.conn.send

            def _capture(msg, *, _send=orig_send):
                """Capture per-flight column deltas dispatched during pricing sweeps."""
                if msg[0] == "sweep":
                    for task in msg[3]:
                        sent_payloads[task[0]] = task[2:]
                return _send(msg)

            monkeypatch.setattr(channel.conn, "send", _capture)

        r1 = pool.run_sweep(duals, flight_duals, known_from_pool)
        assert r1.complete and r1.failure is None
        assert pool.worker_of == owners_after_seed
        assert all(payload == ((), True) for payload in sent_payloads.values())
        expected_r1 = tuple(
            (fid, price_zeta(graphs[fid], duals, flight_duals[fid], params, known_columns=known_from_pool[fid]))
            for fid in sorted(graphs)
        )
        timers = {"wall_s", "bound_build_s", "topology_setup_s", "incumbent_setup_s", "endpoint_dp_s"}
        def _strip(res_tuple):
            """Zero non-deterministic timing and cache-traffic fields for exact comparison."""
            return tuple((fid, replace(res, **{
                f.name: 0.0 if f.name in timers else 0
                for f in fields(res)
                if f.name in timers or f.name.startswith(
                    ("shared_leg_cache_", "shared_footprint_cache_", "persistent_timing_cache_")
                )
            })) for fid, res in res_tuple)

        assert _strip(r1.results) == _strip(expected_r1)
        assert set(pool._cost) == set(graphs)

        # R2 still rebalances from real R1 pricing sweep costs and keeps serial equivalence.
        pool._cost = {10: 50.0, 11: 1.0}
        sent_payloads.clear()
        r2 = pool.run_sweep({}, flight_duals, known_from_pool)
        assert r2.complete and r2.failure is None
        expected_r2 = tuple(
            (fid, price_zeta(graphs[fid], {}, flight_duals[fid], params, known_columns=known_from_pool[fid]))
            for fid in sorted(graphs)
        )
        assert _strip(r2.results) == _strip(expected_r2)


def test_zeta_pool_work_stealing_async_settle_and_streamed_seeds(monkeypatch):
    """Verify streamed seed unpacking, real tail work-stealing, keep_fids, and async settle."""
    from freespace_sim.planner.colgen.zeta_pool import ZetaPricingPool, _WireKnownColumns, build_seed_columns
    from freespace_sim.planner.colgen.zeta_solver import solve_zeta

    cfg = _cfg()
    catalog = StaticTerminalCatalog((), cfg)
    params = _params(
        n_pricing_workers=2,
        pricing_work_stealing=True,
        seed_ladder_steps=4,
        zeta_worker_cache_bytes=1024,
    )
    options = ZetaOptions(
        backend="compiled",
        connection_mode="hex12",
        connection_radius_m=180.0,
        leg_cache=False,
        persistent_timing_cache=False,
    )
    requests = [
        _request(1, (-2, 0), (2, 0), cfg),
        _request(2, (0, -2), (0, 2), cfg),
        _request(3, (-1, 1), (2, -1), cfg),
        _request(4, (-2, 1), (2, -1), cfg),
        _request(5, (-1, -1), (2, 1), cfg),
    ]
    graphs = {
        req.flight_id: ZetaGraph(
            build_flight_graph(req, cfg, catalog, params),
            cfg,
            RowIndex(),
            options,
        )
        for req in requests
    }
    expected_seeds = {fid: build_seed_columns(graphs[fid], params) for fid in sorted(graphs)}
    streamed: list[tuple[int, object]] = []
    with ZetaPricingPool(graphs, params, work_stealing=True, async_settle=True) as pool:
        seeded = pool.run_seed_sweep({}, on_ordered_seed=lambda fid, res: streamed.append((fid, res)))
        assert seeded.complete and seeded.failure is None
        assert [fid for fid, _ in streamed] == sorted(graphs)
        assert tuple(streamed) == tuple((fid, expected_seeds[fid]) for fid in sorted(graphs))
        assert seeded.results == tuple(streamed)
        owners_after_seed = {r["flight_id"]: r["worker"] for r in seeded.flight_records}

        known = {fid: list(res.columns) for fid, res in seeded.results}
        sample_row = next(iter(known[1][0].claims))
        duals = {sample_row: 4.0}
        flight_duals = {fid: 10.0 for fid in graphs}

        wire_sent: dict[int, list[tuple[int, object]]] = {0: [], 1: []}
        keep_fids_sent: dict[int, list[object]] = {0: [], 1: []}
        stops_sent: list[int] = []
        saved_procs = [ch.proc for ch in (pool._channels or ())]
        for channel in pool._channels or ():
            orig_send = channel.conn.send
            w_idx = channel.index

            def _record(msg, *, _send=orig_send, _w=w_idx):
                if msg == ("stop",):
                    stops_sent.append(_w)
                elif msg[0] in ("ws_start", "ws_more"):
                    item = msg[4] if msg[0] == "ws_start" else msg[2]
                    if item is not None:
                        wire_sent[_w].append((item[0], item[2]))
                        keep_fids_sent[_w].append(item[5])
                return _send(msg)

            monkeypatch.setattr(channel.conn, "send", _record)

        # Hold worker 0's first sweep reply until worker 1 finishes its own queue and steals from
        # worker 0, exercising a genuine cross-worker steal, _WireKnownColumns, and deferred_drops.
        orig_collect = pool._collect
        r1_steal_active = [True]
        w1_owned_count = sum(1 for w in owners_after_seed.values() if w == 1)

        def _delay_w0(deadline, workers):
            if (
                r1_steal_active[0]
                and 0 in workers
                and 1 in workers
                and len(wire_sent[1]) <= w1_owned_count
            ):
                return orig_collect(deadline, {w for w in workers if w != 0})
            return orig_collect(deadline, workers)

        monkeypatch.setattr(pool, "_collect", _delay_w0)
        r1 = pool.run_sweep(duals, flight_duals, known)
        r1_steal_active[0] = False
        assert r1.complete and r1.failure is None
        assert pool._pending_settle is not None

        owners_after_r1 = {r["flight_id"]: r["worker"] for r in r1.flight_records}
        stolen_fids = [
            fid for fid in sorted(graphs)
            if owners_after_seed[fid] == 0 and owners_after_r1[fid] == 1
        ]
        assert stolen_fids, "expected worker 1 to genuinely steal at least one flight from worker 0"
        stolen_wire = {fid: payload for fid, payload in wire_sent[1] if fid in stolen_fids}
        assert stolen_wire and all(isinstance(p, _WireKnownColumns) for p in stolen_wire.values())
        assert any(isinstance(k, frozenset) and len(k) > 0 for k in keep_fids_sent[0])
        r1_rec_by_fid = {r["flight_id"]: r for r in r1.flight_records}
        for sfid in stolen_fids:
            assert pool._move_cost[sfid] > 0.0
            assert 0.0 <= pool._cost[sfid] < r1_rec_by_fid[sfid]["task_s"]

        # Stolen flights retain tampered known column handling safely via worker-canonical tracking,
        # while worker-certified columns preserve their non-empty claims under non-zero R2 duals.
        expected_r1 = tuple(
            (fid, price_zeta(graphs[fid], duals, flight_duals[fid], params, known_columns=known[fid]))
            for fid in sorted(graphs)
        )
        r1_by_fid = dict(r1.results)
        for fid, res in r1.results:
            if res.column is not None:
                pool._worker_canonical_columns.add(res.column)
        target_sfid = stolen_fids[0]
        cert_extra = r1_by_fid[target_sfid].column
        if cert_extra is None:
            cert_extra = known[target_sfid][-1]
            pool._worker_canonical_columns.add(cert_extra)
        assert cert_extra in pool._worker_canonical_columns and cert_extra.claims
        known[target_sfid].append(cert_extra)
        tampered = replace(known[target_sfid][0], delay_s=0.0, claims=frozenset({sample_row}))
        assert tampered not in pool._worker_canonical_columns
        known[target_sfid].append(tampered)
        cert_row = next(iter(cert_extra.claims))
        r2_duals = {cert_row: 6.0}
        wire_sent[0].clear()
        wire_sent[1].clear()
        r2 = pool.run_sweep(r2_duals, flight_duals, known)
        assert r2.complete and r2.failure is None
        r2_target_payloads = [
            p for w_items in wire_sent.values() for fid, p in w_items
            if fid == target_sfid and isinstance(p, _WireKnownColumns)
        ]
        assert r2_target_payloads
        for p in r2_target_payloads:
            for col, is_cert in zip(p.extra_columns, p.extra_certified, strict=True):
                if is_cert:
                    assert col.claims
                else:
                    assert not col.claims

        timers = {"wall_s", "bound_build_s", "topology_setup_s", "incumbent_setup_s", "endpoint_dp_s"}

        def _strip(res_tuple):
            return tuple((fid, replace(res, **{
                f.name: 0.0 if f.name in timers else 0
                for f in fields(res)
                if f.name in timers or f.name.startswith(
                    ("shared_leg_cache_", "shared_footprint_cache_", "persistent_timing_cache_")
                )
            })) for fid, res in res_tuple)

        expected_r2 = tuple(
            (fid, price_zeta(graphs[fid], r2_duals, flight_duals[fid], params, known_columns=known[fid]))
            for fid in sorted(graphs)
        )
        assert _strip(r1.results) == _strip(expected_r1)
        assert _strip(r2.results) == _strip(expected_r2)
        for fid, res in r2.results:
            if res.column is not None:
                assert res.column in pool._worker_canonical_columns
        assert pool._pending_settle is not None

    # Exiting the context manager drains _pending_settle and closes gracefully; repeated close is idempotent.
    assert pool._pending_settle is None
    assert sorted(stops_sent) == [0, 1]
    assert all(p.exitcode == 0 for p in saved_procs)
    close_s_once = pool.close_s
    assert close_s_once > 0.0
    pool.close()
    assert pool.close_s == close_s_once

    # solve_zeta honors zeta_work_stealing / zeta_async_settle overrides with identical solver output.
    base_solve_params = _params(n_pricing_workers=2, seed_ladder_steps=2)
    res_default = solve_zeta(requests[:2], cfg, (), base_solve_params, options=options)
    res_sync = solve_zeta(
        requests[:2], cfg, (),
        replace(base_solve_params, zeta_work_stealing=False, zeta_async_settle=False),
        options=options,
    )
    assert res_default.columns == res_sync.columns
    assert res_default.stats["lp_objective"] == res_sync.stats["lp_objective"]
    assert res_default.stats["lp_cost"] == res_sync.stats["lp_cost"]
    assert res_default.stats["objective_cost"] == res_sync.stats["objective_cost"]


def test_pool_gain_stop_override_and_wire_shifted_columns() -> None:
    """Per-sweep gain_stop overrides worker settings and unpacks compact wire shifted columns."""
    from freespace_sim.planner.colgen.zeta_pool import ZetaPricingPool

    cfg = _cfg(max_ground_delay_s=8.0, max_detour_factor=2.0)
    params = _params(n_pricing_workers=2, seed_ladder_steps=1, zeta_detour_ladder_steps=1)
    opts = ZetaOptions(backend="reference", connection_mode="hex12", arrival_snap_s=1.0, early_return=True)
    row_index = RowIndex()
    graphs = {
        fid: ZetaGraph(
            build_flight_graph(_request(fid, (0, 0), (3, 0), cfg), cfg, (), params),
            cfg,
            row_index,
            opts,
        )
        for fid in (1, 2, 3)
    }
    known = {fid: list(g.seed_columns(params)) for fid, g in graphs.items()}
    duals = {next(iter(known[1][0].claims)): 3.0}
    flight_duals = {fid: params.M - known[fid][0].delay_s for fid in graphs}

    for ws, asettle in ((False, False), (True, True)):
        with ZetaPricingPool(graphs, params, work_stealing=ws, async_settle=asettle) as pool:
            seeded = pool.run_seed_sweep({})
            assert seeded.complete and seeded.failure is None
            sweep = pool.run_sweep(duals, flight_duals, known, gain_stop=5.0)
            assert sweep.complete and sweep.failure is None
            assert [fid for fid, _ in sweep.results] == [1, 2, 3]
            for fid, res in sweep.results:
                expected = price_zeta(
                    graphs[fid],
                    duals,
                    flight_duals[fid],
                    replace(params, zeta_pricing_gain_stop=5.0),
                    known_columns=known[fid],
                )
                assert res.reason == expected.reason and res.upper_bound == expected.upper_bound
                assert res.shifted_columns == expected.shifted_columns
                for col in res.shifted_columns:
                    assert col in pool._worker_canonical_columns


def test_zeta_multi_host_pool_rebalances_skews_clocks_and_detects_remote_death(monkeypatch):
    """Multi-host Zeta workers share answers, survive monotonic clock skew, and fail fast on SIGKILL."""
    import multiprocessing.connection as mp_connection
    import socket
    import subprocess
    from types import SimpleNamespace
    from freespace_sim.planner.colgen import worker_hosts, zeta_pool
    from freespace_sim.planner.colgen.worker_hosts import (
        RemoteHostGroup,
        WorkerHostError,
        WorkerHostTimeout,
        allocated_worker_hosts,
        expand_slurm_nodelist,
        split_workers_across_hosts,
    )
    from freespace_sim.planner.colgen.zeta_pool import ZetaPricingPool

    assert expand_slurm_nodelist("d-3-1-[3-4],d-3-2-[01,03-04]") == (
        "d-3-1-3", "d-3-1-4", "d-3-2-01", "d-3-2-03", "d-3-2-04",
    )
    with monkeypatch.context() as sc_patch:
        def _missing_scontrol(*_a, **_kw):
            raise FileNotFoundError("scontrol not installed")

        sc_patch.setattr(subprocess, "run", _missing_scontrol)
        with pytest.raises(ValueError, match="cannot parse Slurm nodelist"):
            expand_slurm_nodelist("d-3-1-[unclosed")

    with monkeypatch.context() as slurm_patch:
        slurm_patch.setenv("SLURM_JOB_NUM_NODES", "3")
        slurm_patch.setenv("SLURM_JOB_NODELIST", "d-3-1-[3-4],d-3-2-1")
        slurm_patch.setenv("SLURMD_NODENAME", "d-3-2-1.supercloud")
        assert allocated_worker_hosts() == ("d-3-2-1", "d-3-1-3", "d-3-1-4")

        seen_cmds: list[list[str]] = []

        class _FailedSrunProc:
            pid = 999999

            def poll(self):
                return 1

            def wait(self, timeout=None):
                return 1

            def kill(self):
                pass

        def _fake_popen(cmd, **_kwargs):
            seen_cmds.append(list(cmd))
            return _FailedSrunProc()

        slurm_patch.setattr(worker_hosts.subprocess, "Popen", _fake_popen)
        srun_group = RemoteHostGroup([("d-3-1-3", (1,)), ("d-3-1-4", (2,))], launcher="srun")
        with pytest.raises(WorkerHostError, match="peer launcher exited with status 1"):
            srun_group.start_daemons(
                {0: {"kind": "dp"}, 1: {"kind": "dp"}}, head_host="127.0.0.1",
            )
        assert len(seen_cmds) == 1
        assert seen_cmds[0][:3] == ["srun", "--overlap", "--kill-on-bad-exit=1"]
        assert "--nodelist" in seen_cmds[0]
        assert seen_cmds[0][seen_cmds[0].index("--nodelist") + 1] == "d-3-1-3,d-3-1-4"

        # Daemons reporting swapped SLURM_PROCID values still match their planned host specs.
        reorder_group = RemoteHostGroup([("d-3-1-3", (1,)), ("d-3-1-4", (2,))], launcher="srun")
        received_specs: dict[str, dict] = {}
        peer_threads = []

        class _LiveSrunProc:
            pid = 999998

            def poll(self):
                return None

            def wait(self, timeout=None):
                return 0

            def kill(self):
                pass

        def _spawn_swapped_daemons(_cmd, *, env, **_kw):
            import threading

            b_host = env["_COLGEN_BRIDGE_HOST"]
            b_port = int(env["_COLGEN_BRIDGE_PORT"])
            b_key = bytes.fromhex(env["_COLGEN_BRIDGE_AUTHKEY"])
            for fake_procid, fqdn in ((1, "d-3-1-3.supercloud"), (0, "d-3-1-4.supercloud")):
                def _run_peer(proc_id=fake_procid, host_name=fqdn):
                    c = mp_connection.Client((b_host, b_port), family="AF_INET", authkey=b_key)
                    try:
                        c.send(("daemon_hello", proc_id, host_name, 1000 + proc_id))
                        tag, spec = c.recv()
                        assert tag == "spawn_spec"
                        received_specs[host_name] = spec
                    finally:
                        c.close()

                th = threading.Thread(target=_run_peer, daemon=True)
                th.start()
                peer_threads.append(th)
            return _LiveSrunProc()

        slurm_patch.setattr(worker_hosts.subprocess, "Popen", _spawn_swapped_daemons)
        slurm_patch.setattr(worker_hosts.socket, "gethostbyname", lambda _h: "127.0.0.1")
        try:
            reorder_group.start_daemons(
                {0: {"kind": "dp", "slot": "for-1-3"}, 1: {"kind": "dp", "slot": "for-1-4"}},
                head_host="127.0.0.1", deadline=time.monotonic() + 5.0,
            )
            for th in peer_threads:
                th.join(2.0)
            assert received_specs["d-3-1-3.supercloud"]["slot"] == "for-1-3"
            assert received_specs["d-3-1-4.supercloud"]["slot"] == "for-1-4"
        finally:
            reorder_group.close(graceful=False)

    # Bad HMAC authkey converts cleanly to WorkerHostError; stalled raw sockets obey deadlines.
    handshake_group = RemoteHostGroup([("peer1", (1,))], launcher="local")
    try:
        bind_host, bind_port = handshake_group._open_listener("127.0.0.1")
        import threading

        bad_client_err: list[BaseException] = []

        def _bad_client():
            try:
                mp_connection.Client((bind_host, bind_port), family="AF_INET", authkey=b"wrong")
            except BaseException as exc:
                bad_client_err.append(exc)

        t = threading.Thread(target=_bad_client, daemon=True)
        t.start()
        with pytest.raises(WorkerHostError, match="authentication failed"):
            handshake_group._accept_with_deadline(time.monotonic() + 3.0, time.monotonic)
        t.join(2.0)

        stalled = socket.create_connection((bind_host, bind_port))
        try:
            t0 = time.monotonic()
            with pytest.raises(WorkerHostTimeout):
                handshake_group._accept_with_deadline(t0 + 0.3, time.monotonic)
            assert time.monotonic() - t0 < 2.0
        finally:
            stalled.close()
    finally:
        handshake_group.close(graceful=False)

    plan_132 = split_workers_across_hosts(132, ("n0", "n1", "n2"))
    assert [(h, len(w)) for h, w in plan_132] == [("n0", 44), ("n1", 44), ("n2", 44)]
    plan_89 = split_workers_across_hosts(89, ("n0", "n1"))
    assert [(h, len(w)) for h, w in plan_89] == [("n0", 44), ("n1", 45)]

    graphs, params = _zeta_pool_case()
    empty_pool = ZetaPricingPool({}, params)
    assert empty_pool.n_workers == 0 and empty_pool.host_worker_counts == {}

    third = replace(graphs[3].fg, request=replace(graphs[3].fg.request, flight_id=12))
    fourth = replace(graphs[9].fg, request=replace(graphs[9].fg.request, flight_id=15))
    graphs_4 = {
        **graphs,
        12: ZetaGraph(third, graphs[3].cfg, graphs[3].row_index, graphs[3].options),
        15: ZetaGraph(fourth, graphs[9].cfg, graphs[9].row_index, graphs[9].options),
    }
    reb_pool = ZetaPricingPool(graphs_4, replace(params, n_pricing_workers=2))
    reb_pool._worker_of = {3: 0, 9: 1, 12: 0, 15: 0}
    reb_pool._cost = {3: 1.40, 9: 2.05, 12: 0.90, 15: 0.02}
    reb_pool._move_cost = {3: 0.35, 9: 0.35, 12: 0.35, 15: 0.35}
    reb_pool._rebalance()
    # Cheap 0.02s tail flight 15 stays on worker 0 because 2.05 + 0.02 + 0.35 >= 2.32.
    assert reb_pool.worker_of == {3: 0, 9: 1, 12: 0, 15: 0}
    # When worker 1 is genuinely idle (0.40s), heavy flight 12 (0.90s + 0.35s < 2.30s) moves,
    # leaving worker 0 within slack so cheap tail flight 15 still avoids a cold rebuild.
    reb_pool._cost = {3: 1.40, 9: 0.40, 12: 0.90, 15: 0.02}
    reb_pool._rebalance()
    assert reb_pool.worker_of == {3: 0, 9: 1, 12: 1, 15: 0}

    monkeypatch.setenv("COLGEN_WORKER_HOSTS", "host0,host1,host2")
    monkeypatch.setenv("COLGEN_WORKER_LAUNCHER", "local")
    graphs[12] = graphs_4[12]
    params = replace(params, n_pricing_workers=3)
    seeds = {fid: tuple(graph.seed_columns(params)) for fid, graph in graphs.items()}
    known = {fid: list(columns[:1]) for fid, columns in seeds.items()}
    timers = {"wall_s", "bound_build_s", "topology_setup_s", "incumbent_setup_s", "endpoint_dp_s"}

    def untimed(results):
        """Strip timing and cache traffic fields that vary legitimately across worker runs."""
        return tuple((fid, replace(result, **{
            field.name: 0 for field in fields(result)
            if field.name in timers or field.name.startswith(
                ("shared_leg_cache_", "shared_footprint_cache_", "persistent_timing_cache_"))
        })) for fid, result in results)

    with ZetaPricingPool(graphs, params) as pool:
        assert pool.host_worker_counts == {"host0": 1, "host1": 1, "host2": 1}
        assert pool.worker_host == {0: "host0", 1: "host1", 2: "host2"}
        seeded = pool.run_seed_sweep({})
        assert seeded.complete and seeded.failure is None
        pids = [ch.pid for ch in pool._channels]
        assert len(set(pids)) == 3 and os.getpid() not in pids

        for round_idx in range(2):
            if round_idx == 1:
                pool._cost = {3: 10.0, 9: 1.0, 12: 10.0}
                for fid in known:
                    known[fid].append(seeds[fid][-1])
            expected = tuple(
                (fid, price_zeta(graphs[fid], {}, 0.0, params, known_columns=known[fid]))
                for fid in sorted(graphs)
            )
            with monkeypatch.context() as skew_patch:
                real_perf = time.perf_counter
                skew_patch.setattr(
                    zeta_pool, "time",
                    SimpleNamespace(
                        perf_counter=lambda: real_perf() - 864_000.0,
                        monotonic=time.monotonic,
                        sleep=time.sleep,
                    ),
                )
                sweep = pool.run_sweep({}, {3: 0.0, 9: 0.0, 12: 0.0}, known,
                                       deadline=zeta_pool.time.perf_counter() + 30.0)
            assert sweep.complete and sweep.failure is None
            assert untimed(sweep.results) == untimed(expected)

        remote_worker_idx = next(w for w, host in pool.worker_host.items() if host != "host0")
        remote_pid = pids[remote_worker_idx]
        os.kill(remote_pid, signal.SIGKILL)
        started = time.monotonic()
        failed = pool.run_sweep({}, {3: 0.0, 9: 0.0, 12: 0.0}, known, deadline=started + 30.0)
        assert time.monotonic() - started < 10.0
        assert not failed.complete and failed.failure is not None

    for pid in pids:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)

    # Multi-host work-stealing + async-settle: cross-host steal over TCP, skewed clocks,
    # cold-steal build_s separation, certified claim retention, graceful close, and remote death.
    from freespace_sim.planner.colgen.zeta_pool import _WireKnownColumns

    monkeypatch.setenv("COLGEN_WORKER_HOSTS", "host0,host1")
    ws_params = replace(params, n_pricing_workers=2)
    seeds_4 = {fid: tuple(graph.seed_columns(ws_params)) for fid, graph in graphs_4.items()}
    ws_fduals = {fid: 5.0 for fid in graphs_4}
    with ZetaPricingPool(graphs_4, ws_params, work_stealing=True, async_settle=True) as ws_pool:
        assert ws_pool.worker_host == {0: "host0", 1: "host1"}
        ws_seeded = ws_pool.run_seed_sweep({})
        assert ws_seeded.complete and ws_seeded.failure is None
        ws_pids = [ch.pid for ch in ws_pool._channels]
        local_ws_proc = ws_pool._channels[0].proc
        ws_known = {fid: list(res.columns) for fid, res in ws_seeded.results}
        ws_owners_seed = {r["flight_id"]: r["worker"] for r in ws_seeded.flight_records}
        ws_wire: dict[int, list[tuple[int, object]]] = {0: [], 1: []}
        ws_stops: list[int] = []
        for ch in ws_pool._channels:
            orig_s = ch.conn.send
            w_i = ch.index

            def _rec_ws(msg, *, _s=orig_s, _w=w_i):
                if msg == ("stop",):
                    ws_stops.append(_w)
                elif msg[0] in ("ws_start", "ws_more"):
                    item = msg[4] if msg[0] == "ws_start" else msg[2]
                    if item is not None:
                        ws_wire[_w].append((item[0], item[2]))
                return _s(msg)

            monkeypatch.setattr(ch.conn, "send", _rec_ws)

        orig_ws_collect = ws_pool._collect
        steal_gate = [True]

        def _hold_local_w0(deadline, workers):
            if steal_gate[0] and 0 in workers and 1 in workers and len(ws_wire[1]) < 3:
                return orig_ws_collect(deadline, {w for w in workers if w != 0})
            return orig_ws_collect(deadline, workers)

        monkeypatch.setattr(ws_pool, "_collect", _hold_local_w0)
        ws_row = next(iter(ws_known[3][0].claims))
        ws_duals = {ws_row: 4.0}
        with monkeypatch.context() as skew_patch:
            real_perf = time.perf_counter
            skew_patch.setattr(
                zeta_pool, "time",
                SimpleNamespace(
                    perf_counter=lambda: real_perf() - 864_000.0,
                    monotonic=time.monotonic,
                    sleep=time.sleep,
                ),
            )
            ws_r1 = ws_pool.run_sweep(
                ws_duals, ws_fduals, ws_known,
                deadline=zeta_pool.time.perf_counter() + 30.0,
            )
        steal_gate[0] = False
        assert ws_r1.complete and ws_r1.failure is None
        assert ws_pool._pending_settle is not None
        ws_owners_r1 = {r["flight_id"]: r["worker"] for r in ws_r1.flight_records}
        remote_stolen = [
            fid for fid in sorted(graphs_4)
            if ws_owners_seed[fid] == 0 and ws_owners_r1[fid] == 1
        ]
        assert remote_stolen, "expected remote host1 worker to steal from host0 over TCP"
        r1_recs = {r["flight_id"]: r for r in ws_r1.flight_records}
        for sfid in remote_stolen:
            assert ws_pool._move_cost[sfid] > 0.0
            assert 0.0 <= ws_pool._cost[sfid] < r1_recs[sfid]["task_s"]
        assert any(
            isinstance(payload, _WireKnownColumns)
            for fid, payload in ws_wire[1] if fid in remote_stolen
        )
        expected_ws_r1 = tuple(
            (fid, price_zeta(graphs_4[fid], ws_duals, ws_fduals[fid], ws_params, known_columns=ws_known[fid]))
            for fid in sorted(graphs_4)
        )
        assert untimed(ws_r1.results) == untimed(expected_ws_r1)

        # Round 2 with non-zero duals on a certified column + uncertified column over TCP.
        sfid0 = remote_stolen[0]
        cert_col = dict(ws_r1.results)[sfid0].column or ws_known[sfid0][-1]
        ws_pool._worker_canonical_columns.add(cert_col)
        ws_known[sfid0].append(cert_col)
        uncert_col = replace(seeds_4[sfid0][-1], delay_s=123.0)
        assert uncert_col.claims and uncert_col not in ws_pool._worker_canonical_columns
        ws_known[sfid0].append(uncert_col)
        r2_ws_duals = {next(iter(cert_col.claims)): 5.0}
        ws_r2 = ws_pool.run_sweep(r2_ws_duals, ws_fduals, ws_known)
        assert ws_r2.complete and ws_r2.failure is None
        expected_ws_r2 = tuple(
            (fid, price_zeta(graphs_4[fid], r2_ws_duals, ws_fduals[fid], ws_params, known_columns=ws_known[fid]))
            for fid in sorted(graphs_4)
        )
        assert untimed(ws_r2.results) == untimed(expected_ws_r2)
        assert ws_pool._pending_settle is not None

    assert ws_pool._pending_settle is None
    assert sorted(ws_stops) == [0, 1]
    assert local_ws_proc.exitcode == 0
    for pid in ws_pids:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)

    # Remote worker death while async_settle is pending fails fast on the next work-stealing call.
    ws_kill_known = {fid: list(cols[:1]) for fid, cols in seeds_4.items()}
    with ZetaPricingPool(graphs_4, ws_params, work_stealing=True, async_settle=True) as ws_kill_pool:
        ok_sweep = ws_kill_pool.run_sweep({}, ws_fduals, ws_kill_known)
        assert ok_sweep.complete and ok_sweep.failure is None
        kill_pids = [ch.pid for ch in ws_kill_pool._channels]
        os.kill(kill_pids[1], signal.SIGKILL)
        t_kill = time.monotonic()
        failed_ws = ws_kill_pool.run_sweep({}, ws_fduals, ws_kill_known, deadline=time.perf_counter() + 30.0)
        assert time.monotonic() - t_kill < 10.0
        assert not failed_ws.complete and failed_ws.failure == "worker_lost"
    for pid in kill_pids:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


@pytest.mark.parametrize("work_stealing", [False, True], ids=["static-pool", "work-stealing"])
def test_zeta_round_trip_pool_matches_serial_with_stealing_and_walls(work_stealing: bool) -> None:
    """Round-trip ZetaPricingPool seeding, shifting, and 2-leg pricing match serial bit-for-bit."""
    pytest.importorskip("numba")
    pytest.importorskip("Cython")
    from freespace_sim.planner.colgen.zeta_pool import ZetaPricingPool, build_seed_columns

    cfg = _cfg(max_ground_delay_s=24.0, max_detour_factor=2.5, turnaround_s=16.0)
    params = _params(
        n_pricing_workers=2,
        max_air_overrun_hops=2,
        seed_ladder_steps=4,
        seed_ladder_stride=1,
    )
    catalog = StaticTerminalCatalog((), cfg)
    row_index = RowIndex()
    opts = ZetaOptions(
        connection_mode="hex12",
        forward_cruise=True,
        traversal="best_first",
        lattice_distance_bound=True,
        hub_distance=True,
        lazy_successors=True,
        expire_history=True,
        history_dominance=True,
        strong_history_dominance=True,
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
        queue_destination_check=True,
    )
    reqs = [
        replace(_request(1, (0, 0), (3, 0), cfg), return_to_origin=True, turnaround_s=16.0),
        replace(_request(2, (0, 0), (0, 3), cfg), return_to_origin=True, turnaround_s=16.0),
        replace(_request(3, (1, -1), (4, -1), cfg), return_to_origin=True, turnaround_s=16.0),
    ]
    graphs = {
        r.flight_id: ZetaGraph(
            build_flight_graph(r, cfg, catalog, params, _ground_pad_rows=True),
            cfg,
            row_index,
            opts,
        )
        for r in reqs
    }
    serial_graphs = {
        r.flight_id: ZetaGraph(
            build_flight_graph(r, cfg, catalog, params, _ground_pad_rows=True),
            cfg,
            row_index,
            opts,
        )
        for r in reqs
    }

    expected_seeds = tuple(
        (fid, build_seed_columns(serial_graphs[fid], params)) for fid in sorted(graphs)
    )
    for _fid, s_res in expected_seeds:
        assert s_res.complete and len(s_res.columns) >= 5
        assert all(c.is_round_trip and c.return_departure_step is not None for c in s_res.columns)
        assert all(any(r.kind == "cell" and r.level == -1 for r in c.claims) for c in s_res.columns)

    pad_wall = next(
        r for r in expected_seeds[0][1].columns[0].claims if r.kind == "cell" and r.level == -1
    )
    timers = {
        "wall_s",
        "bound_build_s",
        "topology_setup_s",
        "incumbent_setup_s",
        "queued_destination_check_s",
        "endpoint_dp_s",
    }

    def untimed(results):
        return tuple(
            (
                fid,
                replace(
                    res,
                    **{
                        f.name: 0
                        for f in fields(res)
                        if f.name in timers
                        or f.name.startswith(
                            (
                                "shared_leg_cache_",
                                "shared_footprint_cache_",
                                "persistent_timing_cache_",
                                "route_coverage_",
                            )
                        )
                    },
                ),
            )
            for fid, res in results
        )

    with ZetaPricingPool(graphs, params, work_stealing=work_stealing) as pool:
        seeded = pool.run_seed_sweep({})
        assert seeded.complete and seeded.failure is None
        assert seeded.results == expected_seeds

        blocked_seeds = pool.run_seed_sweep({}, frozenset({pad_wall}))
        assert blocked_seeds.complete and blocked_seeds.failure is None
        assert blocked_seeds.results == tuple(
            (fid, build_seed_columns(serial_graphs[fid], params, (), frozenset({pad_wall})))
            for fid in sorted(graphs)
        )
        assert all(
            pad_wall not in col.claims
            for _fid, res in blocked_seeds.results
            for col in res.columns
        )

        known = {fid: list(res.columns[:2]) for fid, res in seeded.results}
        all_rows = sorted({r for cols in known.values() for c in cols for r in c.claims})
        duals = {r: (4.5 if r.level == -1 else (1.25, -0.2, 2.5)[idx % 3]) for idx, r in enumerate(all_rows)}
        fduals = {1: 12.0, 2: 8.5, 3: 5.0}

        for round_duals, forb in ((duals, frozenset()), (duals, frozenset({pad_wall}))):
            expected = tuple(
                (
                    fid,
                    price_zeta(
                        serial_graphs[fid],
                        round_duals,
                        fduals[fid],
                        params,
                        known_columns=known[fid],
                        forbidden_rows=forb,
                    ),
                )
                for fid in sorted(graphs)
            )
            sweep = pool.run_sweep(round_duals, fduals, known, forb)
            assert sweep.complete and sweep.failure is None
            assert untimed(sweep.results) == untimed(expected)
            for fid, res in sweep.results:
                if res.column is not None:
                    assert res.column.is_round_trip
                    assert res.column.claims.isdisjoint(forb)
                    known[fid].append(res.column)


def test_best_responses_distinguish_overload_from_fractional_route_choice() -> None:
    """A fractional preferred route needs a strict response only if it overloads a row."""
    import numpy as np
    from freespace_sim.planner.colgen.master import RestrictedMaster
    from freespace_sim.planner.colgen.spatial_diversity import build_cg_obstacle_specs

    graphs, params = _zeta_pool_case()
    params = replace(params, zeta_obstacle_mode="br", zeta_br_conflicts_only=True)
    rows = RowIndex()
    master = RestrictedMaster(graphs, rows, params)
    cols = {fid: [graph.seed_columns(params)[0]] for fid, graph in graphs.items()}
    master.add_columns(cols[fid][0] for fid in graphs)
    fractional = np.array([0.5, 0.5])
    shared = build_cg_obstacle_specs(master, fractional, graphs, rows, {}, cols, params)
    assert set(shared.specs) == set(graphs)

    # Moving the second departure out of the way leaves both routes fractional.
    later = replace(cols[3][0], departure_step=100,
                    claims=frozenset(RowKey.cell(*r[1:4], r[4] + 100) for r in cols[3][0].claims))
    master.add_column(later)
    cols[3].append(later)
    x = np.array([0.5, 0.0, 0.5])
    assert not build_cg_obstacle_specs(master, x, graphs, rows, {}, cols, params).specs
    broad = replace(params, zeta_br_conflicts_only=False)
    assert set(build_cg_obstacle_specs(master, x, graphs, rows, {}, cols, broad).specs) == set(graphs)


@pytest.mark.parametrize("work_stealing", [False, True])
@pytest.mark.parametrize("compact", [False, True])
def test_graph_claimable_scope_and_obstacle_sweep_parity(work_stealing: bool, compact: bool) -> None:
    """Scoped obstacle sweeps match full-set search and preserve pool prefix invariants."""
    from freespace_sim.planner.colgen.spatial_diversity import (
        ObstacleView,
        SweepObstacleIndex,
        graph_claimable_scope,
        price_obstacle_views,
    )
    from freespace_sim.planner.colgen.zeta import synthesize_shifted_columns
    from freespace_sim.planner.colgen.zeta_pool import ZetaPricingPool
    from freespace_sim.planner.colgen.objective import cost_model
    from freespace_sim.planner.zeta.search import search
    from freespace_sim.planner.zeta.model import SearchSettings
    from freespace_sim.types import Terminal

    cfg = _cfg(
        max_ground_delay_s=24.0,
        max_detour_factor=2.5,
        fixed_exit_lanes=True,
    )
    hub = Terminal("scope_hub", capacity=2, radius=180.0)
    hub_pt = hg.hex_center(0, 0, hg.circumradius(cfg))
    hub_vec = vec(hub_pt[0], hub_pt[1], cfg.ground_level_m)
    cust_a = vec(*hg.hex_center(5, 0, hg.circumradius(cfg)), cfg.ground_level_m)
    cust_b = vec(*hg.hex_center(0, 5, hg.circumradius(cfg)), cfg.ground_level_m)
    cust_c = vec(*hg.hex_center(-5, 3, hg.circumradius(cfg)), cfg.ground_level_m)
    requests = [
        FlightRequest(1, hub_vec, cust_a, 0.0, 0.0, origin_terminal=hub),
        FlightRequest(2, cust_b, hub_vec, 0.0, 0.0, dest_terminal=hub),
        FlightRequest(3, cust_c, cust_a, 0.0, 0.0),
    ]
    params = _params(
        n_pricing_workers=2,
        max_air_overrun_hops=3,
        columns_per_flight=2,
        zeta_detour_ladder_steps=2,
    )
    opts = ZetaOptions(
        backend="reference",
        connection_mode="primitive",
        connection_radius_m=525.0,
        arrival_snap_s=1.0,
        turn_below_90=True,
        seed_ladder_steps=2,
    )
    params = replace(params, turn_below_90=True)
    catalog = StaticTerminalCatalog(((hub_vec, hub),), cfg)
    row_index = RowIndex()
    row_index.register_terminal(hub)
    model = cost_model(cfg, params)
    graphs = {
        req.flight_id: ZetaGraph(
            build_flight_graph(req, cfg, catalog, params),
            cfg,
            row_index,
            opts,
        )
        for req in requests
    }

    known: dict[int, list[Column]] = {}
    for fid, graph in graphs.items():
        scope = graph_claimable_scope(graph)
        seeds = graph.seed_columns(params)
        assert seeds
        known[fid] = list(seeds)
        for col in seeds:
            assert all(scope.contains(row) for row in col.claims)
            for shifted in synthesize_shifted_columns(graph, col, model, 2):
                assert all(scope.contains(row) for row in shifted.claims)

    # Block interior cells of flight 1 and 3 seeds plus distant out-of-scope rows.
    mid_cell_1 = known[1][0].cell_path[len(known[1][0].cell_path) // 2]
    mid_cell_3 = known[3][0].cell_path[len(known[3][0].cell_path) // 2]
    base_forbidden = frozenset({
        *(RowKey.cell(mid_cell_1[0], mid_cell_1[1], 0, s) for s in range(0, 20)),
        *(RowKey.cell(mid_cell_3[0], mid_cell_3[1], 0, s) for s in range(0, 20)),
        RowKey.cell(999, 999, 0, 500),
    })
    fixed_forbidden = frozenset({RowKey.term("scope_hub", 1)})
    exempt_1 = frozenset({RowKey.cell(mid_cell_1[0], mid_cell_1[1], 0, 0)})
    extra_1 = frozenset({RowKey.cell(mid_cell_1[0], mid_cell_1[1], 0, 2)})

    # Verify SweepObstacleIndex filtering matches full-set search exactly.
    obs_idx = SweepObstacleIndex(base_forbidden, fixed_forbidden)
    local_1 = obs_idx.local_forbidden_for(graphs[1], exempt_1, extra_1)
    full_1 = (base_forbidden - exempt_1) | fixed_forbidden | extra_1
    prev_opts = graphs[1].options
    graphs[1].options = replace(
        prev_opts,
        early_return=True,
        endpoint_dp_check=False,
        endpoint_dp_table_handoff=False,
        max_expansions=8_000,
    )
    try:
        settings = SearchSettings(
            model,
            params.epsilon,
            target_cost=params.M,
            max_routes=1,
            max_spatial_overlap=params.zeta_spatial_overlap_max,
            extra_route_expansions=0,
        )
        res_local = search(graphs[1], {}, settings, forbidden_rows=local_1)
        res_full = search(graphs[1], {}, settings, forbidden_rows=full_1)
    finally:
        graphs[1].options = prev_opts
    assert res_local.route == res_full.route
    assert res_local.extra_routes == res_full.extra_routes
    if res_local.route is not None:
        assert all(graph_claimable_scope(graphs[1]).contains(r) for r in res_local.route.claims)

    specs = {
        1: (ObstacleView(exempt_rows=exempt_1, extra_forbidden=extra_1),),
        3: (ObstacleView(),),
    }
    serial_obs = {
        fid: price_obstacle_views(
            graphs[fid],
            views,
            params,
            known_columns=known[fid],
            base_forbidden=base_forbidden,
            fixed_forbidden=fixed_forbidden,
            obs_index=obs_idx,
        )
        for fid, views in specs.items()
    }
    with ZetaPricingPool(graphs, replace(params, zeta_compact_obstacles=compact),
                         work_stealing=work_stealing) as pool:
        seed_sweep = pool.run_seed_sweep({}, fixed_forbidden)
        assert seed_sweep.complete and seed_sweep.failure is None
        pool_known = {fid: list(seed.columns) for fid, seed in seed_sweep.results}
        if work_stealing:
            # A single task moves to the idle first worker. The next sweep must still
            # dispatch both flights exactly once, even before pricing has timing data.
            owners = pool.worker_of
            first, second = (next(fid for fid, w in owners.items() if w == i) for i in (0, 1))
            for subset in ((second,), (first, second)):
                partial = pool.run_obstacle_sweep(
                    {fid: (ObstacleView(),) for fid in subset},
                    base_forbidden, fixed_forbidden, pool_known,
                )
                assert partial.complete and partial.failure is None
                assert sorted(fid for fid, _ in partial.results) == sorted(subset)
        obs_sweep = pool.run_obstacle_sweep(specs, base_forbidden, fixed_forbidden, pool_known)
        assert obs_sweep.complete and obs_sweep.failure is None
        obs_by_fid = dict(obs_sweep.results)
        assert set(obs_by_fid) == {1, 3}
        assert not pool._cost  # Obstacle sweeps must not pollute dual-pricing rebalance costs.
        prices = dict.fromkeys(graphs, 0.0)
        ordinary = pool.run_sweep({}, prices, pool_known, fixed_forbidden)
        joined = pool.run_sweep({}, prices, pool_known, fixed_forbidden,
                                obstacle_specs=specs, obstacle_base=base_forbidden)
        assert ordinary.complete and joined.complete and joined.failure is None
        assert [fid for fid, _ in joined.results] == sorted(graphs)
        assert [(p.column, p.upper_bound, p.reason) for _, p in joined.results] == [
            (p.column, p.upper_bound, p.reason) for _, p in ordinary.results
        ]
        assert [fid for fid, _ in joined.obstacle_results] == [1, 3]
        for fid, response in joined.obstacle_results:
            assert response.primary_columns == serial_obs[fid].primary_columns
            assert response.columns == serial_obs[fid].columns
        for fid in (1, 3):
            assert obs_by_fid[fid].primary_columns == serial_obs[fid].primary_columns
            assert obs_by_fid[fid].columns == serial_obs[fid].columns
            pool_known[fid].extend(obs_by_fid[fid].columns)
        detour_3 = obs_by_fid[3].primary_columns[0]
        assert detour_3 is not None and detour_3.claims
        claimless_obs = pool.run_obstacle_sweep(
            {3: (ObstacleView(),)},
            base_forbidden,
            fixed_forbidden,
            {3: [replace(detour_3, claims=frozenset())]},
        )
        assert claimless_obs.complete and claimless_obs.failure is None
        assert claimless_obs.results[0][1].primary_columns == (detour_3,)
        # Subsequent dual-priced sweep remains clean and consistent with updated pool_known.
        follow_sweep = pool.run_sweep({}, {fid: 0.0 for fid in graphs}, pool_known, fixed_forbidden)
        assert follow_sweep.complete and follow_sweep.failure is None
