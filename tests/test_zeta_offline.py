"""Prepared unpriced flight data must reproduce live pricing on the runtime clock."""

import json
import math
import os
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest

from experiments.colgen_full_cohort import json_safe
from experiments.prepare_offline_flights import ensure_prepared, prepare
from freespace_sim.planner.colgen.network import RowIndex, build_flight_graph
from freespace_sim.planner.colgen.zeta import ZetaGraph, ZetaOptions, price_zeta
from freespace_sim.planner.colgen.zeta_pool import ZetaPricingPool, build_seed_columns
from freespace_sim.planner.zeta.geometry import volume_spatial_cells
from freespace_sim.planner.zeta.hub_distance import HubDistanceBound, UNITS, reverse_distances
from freespace_sim.planner.zeta.offline_flight import attach_flight
from freespace_sim.planner.zeta.offline_keys import arrival_key, distance_key
from freespace_sim.planner.zeta.offline_legs import LegBuilder, attach_legs
from freespace_sim.types import FlightRequest, Terminal
from .test_zeta_search import _cfg, _graph, _point, _without_anyangle_cache_metrics


def test_prepare_worker_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Replay a large-host capture on eight cores and honor explicit parameter overrides."""
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    source, output = tmp_path / "input.json", tmp_path / "cache"
    capture = dict(
        config=_cfg(max_detour_factor=math.inf),
        requests=[],
        static_terminals=[],
        params={"n_pricing_workers": 44},
    )
    source.write_text(json.dumps(json_safe(capture)))
    prepare(source, output, None, workers=4, param_overrides={}, zeta_overrides={})
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    assert manifest["workers"] == 4 and manifest["schema"] == 2
    # Prewarming an older archive can add independently versioned records alongside it.
    old_manifest = b'{"schema":1,"flights":{},"source_signature":"previous"}'
    manifest_path.write_bytes(old_manifest)
    prepare(source, output, None, workers=1, param_overrides={}, zeta_overrides={})
    assert manifest_path.read_bytes() == old_manifest
    with pytest.raises(ValueError, match="n_pricing_workers=44 exceeds 32"):
        prepare(
            source,
            tmp_path / "invalid",
            None,
            workers=4,
            param_overrides={"n_pricing_workers": 44},
            zeta_overrides={},
        )


def _check_forward_distances(graph: ZetaGraph, tables: dict) -> None:
    """Check reachable cells and remaining metres by relaxing edges in the flight direction."""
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
    """Independent forward relaxations check every goal, a hole, and an isolated cell."""
    cfg = _cfg()
    fg, _ = _graph(cfg, dest=(3, 0))
    cells = frozenset({(0, 0), (0, 1), (1, 1), (2, 1), (2, 0), (3, 0), (7, 0)})
    graph = ZetaGraph(
        replace(fg, corridor_cells=cells),
        cfg,
        RowIndex(),
        ZetaOptions(connection_mode="hex12", forward_cruise=forward),
    )
    _check_forward_distances(graph, {goal: reverse_distances(graph, goal, None) for goal in cells})
    bound = HubDistanceBound(graph, 0.001, 0.0)
    assert bound.remaining((0, 0), (3, 0)) > 0 and not bound.tables
    live = HubDistanceBound(graph, 0.001, None)
    first = live.remaining((0, 0), (3, 0))
    later = HubDistanceBound(graph, 0.003, None)
    assert first - later.remaining((0, 0), (3, 0)) == pytest.approx(0.002)


def test_published_distances_match_each_terminal_lane(tmp_path: Path) -> None:
    """A reopened cache must give the correct distance to each lane after lanes are reordered."""
    cfg = _cfg()
    fg, params = _graph(cfg, dest=(6, 0), overrun=1)
    terminal = Terminal("hub", radius=80.0)
    request = replace(fg.request, dest_terminal=terminal)
    options = ZetaOptions(connection_mode="hex12", forward_cruise=True, hub_distance=True)
    view, _ = ensure_prepared(tmp_path, [request], cfg, (), params, options, workers=1)

    later = replace(request, t_request=800.0, t_departure=804.0)
    flight = build_flight_graph(later, cfg, [(later.dest, terminal)], params)
    graph = ZetaGraph(
        replace(flight, dest_lanes=flight.dest_lanes[::-1]),
        cfg,
        RowIndex({terminal.id: terminal.capacity}),
        options,
    )
    attach_flight(graph, view)
    goals = {goal for _, goal in graph.destinations}
    assert len(goals) > 1
    tables = HubDistanceBound(graph, 0.0, None).tables
    assert tables.keys() == goals
    _check_forward_distances(graph, tables)


@pytest.mark.parametrize(
    "dt,hover,step,can_shift",
    [
        (4.0, 30.0, 2**30, True),
        (5.5, 30.0, 333, False),
        (4.0, math.nextafter(31.0, math.inf), 777, False),
    ],
)
def test_arrival_template_matches_absolute_windows(dt, hover, step, can_shift, monkeypatch):
    """Compare every bound field at a new clock, including unsafe shifts and changed window width."""
    pytest.importorskip("numba")
    from freespace_sim.planner.zeta import arrival_bound, offline_arrival

    cfg = _cfg(dt_s=dt, hover_time_s=hover, climb_rate_mps=5.0)
    fg, _ = _graph(cfg, dest=(2, 0), overrun=1)
    options = ZetaOptions(arrival_snap_s=1.0)
    template = offline_arrival.build_template(ZetaGraph(fg, cfg, RowIndex(), options))
    fg = replace(fg, base_step=step, latest_departure_step=step + 7)
    graph = ZetaGraph(fg, cfg, RowIndex(), options)
    expected = arrival_bound._arrival_geometry(ZetaGraph(fg, cfg, RowIndex(), options), None)
    offline_arrival.bind_template(graph, template, deadline=0.0)
    assert not hasattr(graph, "_arrival_bound_geometry")
    absolute = offline_arrival._window_rows
    calls = []

    def windows(*args):
        """Record when the absolute-clock fallback is required."""
        calls.append(True)
        return absolute(*args)

    monkeypatch.setattr(offline_arrival, "_window_rows", windows)
    offline_arrival.bind_template(graph, template)
    assert bool(calls) == (not can_shift)
    actual = graph._arrival_bound_geometry
    for field in fields(expected):
        a, b = getattr(expected, field.name), getattr(actual, field.name)
        if isinstance(a, np.ndarray):
            assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
        else:
            assert a == b


def test_directed_legs_retain_roles_walls_and_footprints(tmp_path: Path) -> None:
    """Previously seeded and fresh edges get the same authoritative geometry in either direction."""
    cfg = _cfg(corridor_width_m=10.0, hover_radius_m=5.0, max_ground_delay_s=0.0)
    fg, params = _graph(cfg, dest=(4, 0), overrun=2)
    options = ZetaOptions(leg_cache=True)
    control, cached = (ZetaGraph(fg, cfg, RowIndex(), options) for _ in range(2))
    source, target = (0, 0), (4, 0)
    assert cached.parts(source, target, False, False)
    builder = LegBuilder(tmp_path)
    builder.add_graph(control)
    builder.add_graph(cached)
    metrics = builder.finish()
    assert metrics["edge_references"] == 2 * metrics["directed_legs"]
    # A misindexed record can have an intact payload for a different direction.
    offsets = metrics["offsets"]
    first, second = offsets.index((1, 0)), offsets.index((2, 0))
    offsets[first], offsets[second] = offsets[second], offsets[first]
    (tmp_path / "legs" / "manifest.json").write_text(json.dumps(metrics))
    attach_legs(cached, tmp_path)
    recovered = cached.parts(source, (1, 0), False, False)
    assert recovered == control.parts(source, (1, 0), False, False)
    assert recovered and recovered[0].offline_cells is None
    for start, end in ((source, target), (target, source), ((0, 0), (2, 1))):
        for first, last in ((False, False), (True, True), (False, True), (True, False)):
            old, new = control.parts(start, end, first, last), cached.parts(start, end, first, last)
            assert new == old and new
            for part in new:
                assert part.offline_cells == tuple(volume_spatial_cells(part.shape, cfg))
    wall = Terminal("foreign", capacity=1, radius=20.0)
    blocked = build_flight_graph(fg.request, cfg, ((_point((2, 0), cfg), wall),), params)
    graph = ZetaGraph(blocked, cfg, RowIndex(), options)
    attach_legs(graph, tmp_path)
    assert graph.parts(source, target, False, False) is None


def test_offline_pricing_reprices_and_falls_back(tmp_path: Path, monkeypatch) -> None:
    """Build at zero, price later through serial and spawned workers, then damage a record."""
    pytest.importorskip("numba")
    from freespace_sim.planner.zeta import arrival_bound

    cfg = _cfg(max_ground_delay_s=8.0, max_detour_factor=2.0)
    original = FlightRequest(1, _point((0, 0), cfg), _point((2, 0), cfg), 333.0, 333.0)
    _, params = _graph(cfg, overrun=1, n_pricing_workers=1)
    inputs = dict(config=cfg, requests=[original], static_terminals=[], params=params)
    source, directory = tmp_path / "input.json", tmp_path / "cache"
    source.write_text(json.dumps(json_safe(inputs)))
    prepare(source, directory, 1, 1, param_overrides={}, zeta_overrides={})
    opts = ZetaOptions(
        backend="compiled",
        connection_mode="hex12",
        hub_distance=True,
        arrival_pruning="eager",
        arrival_snap_s=1.0,
        leg_cache=True,
    )
    # Flight ID and absolute departure time may both differ from those used for preparation.
    request = replace(original, flight_id=77, t_departure=4000.0)
    fg = build_flight_graph(request, cfg, (), params)
    graph = ZetaGraph(fg, cfg, RowIndex(), replace(opts, offline_cache_dir=str(directory)))
    control = ZetaGraph(fg, cfg, RowIndex(), opts)
    manifest = json.loads((directory / "manifest.json").read_bytes())
    key = distance_key(graph)
    assert key in manifest["distance"] and arrival_key(graph) in manifest["arrival"]
    different = ZetaGraph(fg, cfg, RowIndex(), replace(opts, forward_cruise=True))
    attach_flight(different, directory)
    assert distance_key(different) != key and different._offline_leg_reader
    assert not hasattr(different, "_hub_distance_tables")
    assert not hasattr(different, "_offline_arrival_record")
    expected_seeds = build_seed_columns(control, params)
    with monkeypatch.context() as cached:

        def unexpected_leg(*args):
            pytest.fail("seed construction rebuilt an offline directed leg")

        cached.setattr("freespace_sim.planner.zeta.leg_cache.get_leg", unexpected_leg)
        assert build_seed_columns(graph, params) == expected_seeds
    rows = sorted(expected_seeds.columns[0].claims)
    fid = request.flight_id
    with ZetaPricingPool({fid: graph}, params) as pool:
        for weight in (1.25, 0.25):
            prices = {row: weight if i % 3 else -0.125 for i, row in enumerate(rows)}
            expected = price_zeta(control, prices, 0.0, params)
            with monkeypatch.context() as cached:

                def unexpected_build(*args):
                    """Fail if pricing silently bypasses an intact prepared record."""
                    pytest.fail("pricing rebuilt matching prepared flight data")

                cached.setattr(arrival_bound, "_arrival_spatial", unexpected_build)
                cached.setattr(
                    "freespace_sim.planner.zeta.hub_distance.reverse_distances", unexpected_build
                )
                actual = price_zeta(graph, prices, 0.0, params)
            assert graph._offline_leg_reader and graph._hub_distance_tables
            assert graph._arrival_bound_geometry and actual.bound_lookups > 0
            sweep = pool.run_sweep(prices, {fid: 0.0}, {fid: ()}, frozenset())
            assert sweep.complete and sweep.failure is None
            assert sweep.flight_records[0]["pid"] != os.getpid()
            for result in (actual, sweep.results[0][1]):
                assert _without_anyangle_cache_metrics(result) == _without_anyangle_cache_metrics(
                    expected
                )

    (directory / manifest["records_dir"] / manifest["distance"][key]["file"]).write_bytes(
        b"truncated"
    )
    broken = ZetaGraph(fg, cfg, RowIndex(), graph.options)
    actual = price_zeta(broken, prices, 0.0, params)
    assert broken._offline_leg_reader and broken._arrival_bound_geometry
    assert _without_anyangle_cache_metrics(actual) == _without_anyangle_cache_metrics(expected)
