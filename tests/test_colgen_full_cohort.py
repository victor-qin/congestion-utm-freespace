"""The full-cohort entry point resolves field overrides before any solve work."""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments import colgen_full_cohort as cohort
from freespace_sim.config import SimConfig
from freespace_sim.planner import hexgrid as hg
from freespace_sim.planner.colgen.params import ColGenParams
from freespace_sim.planner.colgen.zeta import ZetaOptions


def _resolve(tmp_path, content, params=(), zeta=()):
    """Resolve one options file (raw text or JSON-able object) plus command-line pairs."""
    path = tmp_path / "options.json"
    path.write_text(content if isinstance(content, str) else json.dumps(content))
    args = argparse.Namespace(options_file=path, param=list(params), zeta_option=list(zeta))
    return path, cohort.resolve_overrides(args)


def test_options_file_merges_under_command_line_and_builds_both_dataclasses(tmp_path):
    """File fields reach ColGenParams and ZetaOptions; command-line pairs win; the file is recorded.

    Command-line words are typed by the field: ``false`` is a bool and an int widens to float.
    """
    content = {"params": {"lp_gap": 0.01, "turn_below_90": True},
               "zeta_options": {"completion_bounds": ["arrival"], "traversal": "best_first",
                                "max_labels": 1000}}
    path, (params, zeta, record) = _resolve(tmp_path, content,
                                            params=["lp_gap=0.002", "time_limit_s=1200"],
                                            zeta=["max_labels=5", "max_expansions=None",
                                                  "forward_cruise=false"])
    assert params == {"lp_gap": 0.002, "turn_below_90": True, "time_limit_s": 1200.0}
    assert isinstance(params["time_limit_s"], float)
    assert zeta == {"completion_bounds": ("arrival",), "traversal": "best_first", "max_labels": 5,
                    "max_expansions": None, "forward_cruise": False}
    assert record == {"path": str(path), "content": content,
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    assert ColGenParams(**params).turn_below_90 is True
    options = ZetaOptions(**{**cohort.ZETA_DEFAULTS, **zeta, "turn_below_90": True})
    assert options.completion_bounds == ("arrival",) and options.max_labels == 5
    assert options.max_expansions is None


@pytest.mark.parametrize("content,zeta,message", [
    ({"params": {"lp_gapp": 0.01}}, (), r"\['lp_gapp'\] are not ColGenParams fields"),
    ({"zeta_options": {"price_snapp": True}}, (), r"\['price_snapp'\] are not ZetaOptions fields"),
    ({"zeta": {}}, (), "only 'params' and 'zeta_options'"),
    ({"params": [1]}, (), "must be a JSON object"),
    ({"zeta_options": {"turn_below_90": True}}, (), "params field turn_below_90"),
    ("{not json", (), "invalid JSON"),
    ({"zeta_options": {"forward_cruise": "false"}}, (), "forward_cruise='false': expected bool"),
    ({}, ("max_labels=True",), "max_labels=True: expected int"),
    ({"params": {"lp_gap": None}}, (), "lp_gap: None is not allowed"),
    ({"zeta_options": {"completion_bounds": "arrival"}}, (), "expected tuple"),
], ids=["unknown-param", "unknown-zeta-option", "unknown-section", "non-object", "turn-in-zeta",
        "bad-json", "string-for-bool", "bool-for-int", "none-for-float", "string-for-tuple"])
def test_options_reject_unknown_names_and_wrong_types_before_any_work(tmp_path, content, zeta, message):
    """A typo, misplaced field or wrongly typed value stops the run with a message naming it."""
    with pytest.raises(SystemExit, match=message):
        _resolve(tmp_path, content, zeta=zeta)


def test_reports_are_written_once_and_never_partially(tmp_path):
    """A second writer to the same report fails and leaves the first report and no temp file."""
    out = tmp_path / "run" / "zeta.json"
    cohort.write_new(out, b"first")
    with pytest.raises(SystemExit, match="never overwrite"):
        cohort.write_new(out, b"second")
    assert out.read_bytes() == b"first"
    assert [path.name for path in out.parent.iterdir()] == ["zeta.json"]


@pytest.mark.parametrize("group,limits,env,expected", [
    ("0::/job/step", {"/sys/fs/cgroup/memory.max": "max",
                      "/sys/fs/cgroup/job/memory.max": str(16 * 2**30)}, {}, 16),
    ("0::/job", {"/sys/fs/cgroup/job/memory.max": str(32 * 2**30)},
     {"SLURM_MEM_PER_NODE": "8192"}, 8),
    ("5:cpu,memory:/job", {"/sys/fs/cgroup/memory/job/memory.limit_in_bytes": str(4 * 2**30)},
     {}, 4),
    ("0::/../../job", {"/sys/fs/cgroup/memory.max": str(12 * 2**30)}, {}, 12),
    ("", {}, {"SLURM_MEM_PER_CPU": "2048", "SLURM_CPUS_ON_NODE": "3"}, 6),
    ("0::/job", {"/sys/fs/cgroup/job/memory.max": "max"}, {}, 64),
], ids=["parent-cgroup", "slurm-tighter", "v1", "namespace", "per-cpu", "physical"])
def test_memory_limit_respects_job_and_ancestor_limits(monkeypatch, group, limits, env, expected):
    """A search budget uses the smallest actual allocation, including an enclosing cgroup."""
    for name in ("SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU", "SLURM_CPUS_ON_NODE"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(cohort.os, "sysconf", lambda key: {
        "SC_PAGE_SIZE": 4096, "SC_PHYS_PAGES": 64 * 2**30 // 4096,
    }[key])

    def read(path):
        """Expose the simulated process's allocation files, with other files absent."""
        if str(path) == "/proc/self/cgroup":
            return group
        if str(path) in limits:
            return limits[str(path)]
        raise FileNotFoundError(path)

    monkeypatch.setattr(Path, "read_text", read)
    assert cohort.memory_limit()[0] == expected * 2**30


@pytest.mark.parametrize("requested", [None, 4096, 100 * 2**30])
def test_search_sizing_cannot_bypass_allocation_or_tighter_budget(monkeypatch, requested):
    """Explicit settings may tighten the cap; None, huge budgets and cache eviction cannot lift it."""
    monkeypatch.setattr(cohort, "memory_limit", lambda: (64 * 2**30, "job"))
    params = ColGenParams(n_pricing_workers=44)
    baseline, record = cohort.size_search_memory(params, 2, None, None)
    assert record["effective_workers"] == 2
    assert record["search_memory_bytes"] == baseline.zeta_search_memory_bytes
    configured = replace(params, zeta_search_memory_bytes=requested, zeta_worker_cache_bytes=0)
    sized, details = cohort.size_search_memory(configured, 2, 128.0, None)
    assert sized.zeta_search_memory_bytes == min(
        baseline.zeta_search_memory_bytes,
        requested if requested is not None else baseline.zeta_search_memory_bytes,
    )
    assert details["memory_limit_bytes"] == 64 * 2**30
    lower, _ = cohort.size_search_memory(params, 2, 32.0, None)
    assert lower.zeta_search_memory_bytes < baseline.zeta_search_memory_bytes
    larger_parent, _ = cohort.size_search_memory(params, 2, None, 16.0)
    assert larger_parent.zeta_search_memory_bytes < baseline.zeta_search_memory_bytes
    with pytest.raises(ValueError, match="fewer workers"):
        cohort.size_search_memory(params, 2, 4.0, None)

    monkeypatch.setattr("freespace_sim.planner.colgen.params.os.cpu_count", lambda: 48)
    monkeypatch.setenv("COLGEN_WORKER_HOSTS", "n0")
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "3")
    monkeypatch.setenv("SLURM_JOB_NODELIST", "n[0-2]")
    one_node_44, one_record = cohort.size_search_memory(
        replace(params, n_pricing_workers=44), 400, 48.0, 8.0,
    )
    assert one_record["worker_nodes"] == 1 and one_record["workers_per_node"] == [44]
    with pytest.raises(ValueError, match="fewer workers"):
        cohort.size_search_memory(replace(params, n_pricing_workers=132), 400, 48.0, 8.0)
    monkeypatch.setenv("COLGEN_WORKER_HOSTS", "n0,n1,n2")
    three_node_132, three_record = cohort.size_search_memory(
        replace(params, n_pricing_workers=132), 400, 48.0, 8.0,
    )
    assert three_record["worker_nodes"] == 3
    assert three_record["workers_per_node"] == [44, 44, 44]
    assert three_node_132.zeta_search_memory_bytes > one_node_44.zeta_search_memory_bytes


@pytest.mark.parametrize("limit,reserve", [(0.0, None), (float("inf"), None),
                                           (None, -1.0), (None, float("nan"))])
def test_search_sizing_rejects_invalid_memory_settings(limit, reserve):
    """Malformed limits fail before starting workers or allocating search state."""
    with pytest.raises(ValueError, match="finite and positive"):
        cohort.size_search_memory(ColGenParams(), 400, limit, reserve)


@pytest.mark.parametrize("stop_after", [None, "prepare", "warmup"])
def test_sequence_preserves_memory_settings_and_frozen_input(tmp_path, monkeypatch, stop_after):
    """Both child arms receive the same memory settings and the same frozen input bytes."""
    source = tmp_path / "input.json"
    source.write_bytes(b"{}")
    args = argparse.Namespace(out=tmp_path / "result.json", input=source, workers=44,
                              gurobi_threads=None, options_file=None, memory_limit_gib=32.0,
                              parent_reserve_gib=8.0, count=400, param=[], zeta_option=[],
                              flight_records=False, stop_after=stop_after)
    commands = []
    monkeypatch.setattr(cohort.subprocess, "run", lambda command, **kw: commands.append(command))
    cohort.run_sequence(args, ["dp", "zeta"])
    assert len(commands) == 2
    for command in commands:
        assert command[command.index("--memory-limit-gib") + 1] == "32.0"
        assert command[command.index("--parent-reserve-gib") + 1] == "8.0"
        assert Path(command[command.index("--input") + 1]).read_bytes() == b"{}"
        if stop_after is None:
            assert "--stop-after" not in command
        else:
            assert command[command.index("--stop-after") + 1] == stop_after


@pytest.mark.parametrize("pricing,cython", [("dp", False), ("zeta", True), ("zeta", False)])
def test_preparation_warmup_and_solve_have_separate_boundaries(tmp_path, monkeypatch, pricing, cython):
    """Early stops avoid cohort work; input, native setup and the tiny solve never enter solve_s."""
    from freespace_sim.planner.colgen import solver, zeta_solver
    from freespace_sim.planner.zeta import native

    now = 0
    calls = []
    original_load = cohort.load_input

    def load(*args):
        nonlocal now
        now += 11
        return original_load(*args)

    def prepare():
        nonlocal now
        now += 13
        return "module", "binary"

    def solve(requests, *args, **kwargs):
        nonlocal now
        calls.append(len(requests))
        if pricing == "zeta":
            assert kwargs["options"].max_expansions == 250_000
            assert kwargs["options"].max_labels is None
            assert kwargs["options"].queue_destination_check is True
            assert kwargs["options"].endpoint_dp_check is True
            assert kwargs["options"].endpoint_dp_table_handoff is True
            assert kwargs["options"].arrival_pruning == "off"
        now += 7 if len(requests) == 2 else 3
        if "on_iteration" in kwargs:
            kwargs["on_iteration"]({"flights": len(requests)})
        return SimpleNamespace(stats={}, intents={}, columns={})

    monkeypatch.setattr(cohort, "load_input", load)
    monkeypatch.setattr(cohort, "time", SimpleNamespace(monotonic=lambda: now,
                                                        monotonic_ns=lambda: now * 10**9))
    monkeypatch.setattr(native, "prepare_compiled_loop", prepare)
    monkeypatch.setattr(solver.ColGenSolver, "solve", staticmethod(solve))
    monkeypatch.setattr(zeta_solver, "solve_zeta", solve)
    source = Path(cohort.__file__).with_name("worker_seed_full_input.json")
    args = ["--pricing", pricing, "--input", str(source), "--count", "3", "--memory-limit-gib", "48"]
    if pricing == "zeta" and not cython:
        for name in ("compiled_loop", "compiled_history", "compiled_route_coverage", "native_state_index"):
            args += ["--zeta-option", name + "=False"]
    for stop, expected in [("prepare", []), ("warmup", [2]), (None, [2, 3])]:
        calls.clear()
        monkeypatch.setattr(cohort, "_events", [])
        out = tmp_path / f"{stop}.json"
        cohort.main([*args, "--out", str(out), *(["--stop-after", stop] if stop else [])])
        report = json.loads(out.read_text())
        trace = json.loads(out.with_suffix(".trace.json").read_text())
        assert calls == expected
        assert report["input_s"] == 11 and report["native_prepare_s"] == (13 if cython else 0)
        assert report["warmup_s"] == (None if stop == "prepare" else 7)
        if stop:
            assert report["stopped_after"] == stop and report["solve_s"] is None
            assert all(e["name"] != "solve_end" for e in trace)
        else:
            solve_event = next(e for e in trace if e["name"] == "solve_end")
            warm_end = next(e["ns"] for e in trace if e["name"] == "warmup_end")
            assert warm_end <= solve_event["start_ns"]
            assert (solve_event["ns"] - solve_event["start_ns"]) / 1e9 == report["solve_s"] == 3
            assert report["entry_to_audit_s"] == 21 + report["native_prepare_s"]
            if pricing == "dp":
                assert report["history"] == [{"flights": 3}]


def test_zeta_seed_cli_validation_and_sequence_forwarding(tmp_path, monkeypatch):
    """Invalid --zeta-seed combinations fail fast and run_sequence forwards flags to zeta only."""
    source = Path(cohort.__file__).with_name("worker_seed_full_input.json")
    with pytest.raises(SystemExit, match="applies only to --pricing zeta"):
        cohort.main(["--pricing", "dp", "--input", str(source), "--out", str(tmp_path / "dp.json"),
                     "--zeta-seed", "single_straight"])
    with pytest.raises(SystemExit, match="--zeta-fcfs-leg-seconds applies only"):
        cohort.main(["--pricing", "zeta", "--input", str(source), "--out", str(tmp_path / "z1.json"),
                     "--zeta-seed", "single_straight", "--zeta-fcfs-leg-seconds", "5.0"])
    with pytest.raises(SystemExit, match="finite and positive"):
        cohort.main(["--pricing", "zeta", "--input", str(source), "--out", str(tmp_path / "z2.json"),
                     "--zeta-seed", "zeta_fcfs", "--zeta-fcfs-leg-seconds", "0"])

    commands = []
    monkeypatch.setattr(cohort.subprocess, "run", lambda command, **kw: commands.append(command))
    cohort.main(["--pricing", "dp,zeta", "--input", str(source), "--out", str(tmp_path / "seq.json"),
                 "--zeta-seed", "zeta_fcfs", "--zeta-fcfs-leg-seconds", "7.5"])
    assert len(commands) == 2
    assert "--zeta-seed" not in commands[0]
    assert commands[1][commands[1].index("--zeta-seed") + 1] == "zeta_fcfs"
    assert commands[1][commands[1].index("--zeta-fcfs-leg-seconds") + 1] == "7.5"


@pytest.mark.parametrize(
    "mode",
    ["unshifted_lanes", "single_straight", "straight_fcfs", "astar_fcfs", "zeta_fcfs"],
)
def test_zeta_seed_modes_solve_and_audit_cleanly(tmp_path, monkeypatch, mode):
    """Each Zeta initial-seeding mode configures its expected seed pool and produces an audited solve."""
    cfg = SimConfig(
        planner="colgen",
        flight_levels_m=(100.0,),
        airspace_ceiling_m=125.0,
        max_ground_delay_s=64.0,
        terminal_airspace_always_active=True,
        fixed_exit_lanes=True,
    )
    radius = hg.circumradius(cfg)

    def pt(q: int, r: int) -> list[float]:
        x, y = hg.hex_center(q, r, radius)
        return [x, y, 0.0]

    term = ["hub", 2, 180.0, None]
    payload = {
        "config": {
            "planner": "colgen",
            "flight_levels_m": [100.0],
            "airspace_ceiling_m": 125.0,
            "region_center_latlon": [32.9, -97.04],
            "region_size_m": [12000.0, 12000.0],
            "max_ground_delay_s": 64.0,
            "terminal_airspace_always_active": True,
            "fixed_exit_lanes": True,
        },
        "static_terminals": [[pt(10, 10), term]],
        "params": {
            "solver": "highs",
            "time_limit_s": 20.0,
            "ip_time_limit_s": 2.0,
            "ip_reserve_s": 2.0,
        },
        "requests": [
            {
                "flight_id": 1,
                "origin": pt(10, 10),
                "dest": pt(16, 10),
                "t_request": 0.0,
                "t_departure": 0.0,
                "origin_terminal": term,
                "dest_terminal": None,
                "uss_id": "u0",
            },
            {
                "flight_id": 2,
                "origin": pt(14, 7),
                "dest": pt(14, 13),
                "t_request": 0.0,
                "t_departure": 0.0,
                "origin_terminal": None,
                "dest_terminal": None,
                "uss_id": "u0",
            },
        ],
    }
    inp = tmp_path / "crossing.json"
    inp.write_text(json.dumps(payload))
    out = tmp_path / f"{mode}.json"
    args = [
        "--input", str(inp),
        "--out", str(out),
        "--pricing", "zeta",
        "--workers", "0",
        "--memory-limit-gib", "16",
        "--param", "solver=highs",
        "--param", "max_air_overrun_hops=6",
        "--zeta-option", "compiled_loop=False",
        "--zeta-option", "compiled_history=False",
        "--zeta-option", "compiled_route_coverage=False",
        "--zeta-option", "native_state_index=False",
        "--zeta-seed", mode,
    ]
    if mode == "zeta_fcfs":
        args += ["--zeta-fcfs-leg-seconds", "5.0"]
    cohort.main(args)
    report = json.loads(out.read_text())
    assert report["zeta_seed"] == mode
    assert report["audit"]["collision_pair"] is None
    assert report["audit"]["all_intents_accepted"] is True
    assert report["audit"]["served"] == 2
    prep = report["zeta_seed_prep"]
    assert prep["mode"] == mode
    if mode == "unshifted_lanes":
        assert report["params"]["seed_ladder_steps"] == 0
        assert 2 < report["stats"]["seed_columns"] < 20
    elif mode == "single_straight":
        assert report["params"]["seed_ladder_steps"] == 0
        assert report["params"]["seed_nominal_routes"] is False
        assert prep["seeded_flights"] == 2
        assert prep["jointly_claim_feasible"] is False
        assert report["stats"]["seed_columns"] == 2
    else:
        assert prep["seeded_flights"] == 2
        assert prep["jointly_claim_feasible"] is True
        assert report["stats"]["seed_columns"] == 2
        if mode == "straight_fcfs":
            assert prep["shifted_flights"] >= 1
        if mode == "zeta_fcfs":
            assert prep["fcfs_leg_seconds"] == 5.0
            # Verify prepare_zeta_seeds forwards the overall solve time budget into run_fcfs.
            from freespace_sim.planner.colgen.params import ColGenParams
            from freespace_sim.planner.colgen.zeta import ZetaOptions
            from freespace_sim.planner.zeta import fcfs as zeta_fcfs_mod

            cfg_in, reqs_in, terms_in, captured_in = cohort.load_input(inp.read_bytes(), None)
            seen_deadlines: list[float | None] = []
            orig_run_fcfs = zeta_fcfs_mod.run_fcfs

            def _spy_run_fcfs(*a, **kw):
                seen_deadlines.append(kw.get("deadline"))
                return orig_run_fcfs(*a, **kw)

            monkeypatch.setattr(zeta_fcfs_mod, "run_fcfs", _spy_run_fcfs)
            cohort.prepare_zeta_seeds(
                "zeta_fcfs",
                reqs_in,
                cfg_in,
                terms_in,
                ColGenParams(**{**captured_in, "solver": "highs", "time_limit_s": 12.0}),
                ZetaOptions(
                    compiled_loop=False,
                    compiled_history=False,
                    compiled_route_coverage=False,
                    native_state_index=False,
                ),
                fcfs_leg_seconds=30.0,
            )
            assert len(seen_deadlines) == 1 and seen_deadlines[0] is not None

            # Direct run_fcfs deadline checks: expired deadline files 0 legs; tight deadline clamps per-leg time_limit_s.
            import time
            from freespace_sim.planner.zeta.planner import ZetaPlanner, ZetaPlannerParams

            fcfs_opts = ZetaOptions(
                compiled_loop=False,
                compiled_history=False,
                compiled_route_coverage=False,
                native_state_index=False,
            )
            routes_exp, _, stats_exp = orig_run_fcfs(
                cfg_in,
                list(reqs_in),
                tuple(terms_in),
                ZetaPlannerParams(options=fcfs_opts, time_limit_s=30.0),
                deadline=time.monotonic() - 0.01,
            )
            assert routes_exp == {} and stats_exp["search_records"] == []

            seen_leg_limits: list[float | None] = []
            orig_plan = ZetaPlanner.plan

            def _spy_plan(self_planner, *a, **kw):
                seen_leg_limits.append(self_planner.params.time_limit_s)
                return orig_plan(self_planner, *a, **kw)

            monkeypatch.setattr(ZetaPlanner, "plan", _spy_plan)
            orig_run_fcfs(
                cfg_in,
                list(reqs_in[:1]),
                tuple(terms_in),
                ZetaPlannerParams(options=fcfs_opts, time_limit_s=30.0),
                deadline=time.monotonic() + 0.4,
            )
            assert len(seen_leg_limits) == 1
            assert seen_leg_limits[0] is not None and 0.0 < seen_leg_limits[0] <= 0.45


def test_config_overrides_forward_and_audit_multi_level_lp_vertex(tmp_path, monkeypatch):
    """--config overrides validate, forward across run_sequence, and produce LP vertex CDFs."""
    ns = argparse.Namespace(
        config=["flight_levels_m=80,95,110", "corridor_height_m=14.0", "cost_altitude_change_per_s=2.0"],
    )
    assert cohort.resolve_config_overrides(ns) == {
        "flight_levels_m": (80.0, 95.0, 110.0),
        "corridor_height_m": 14.0,
        "cost_altitude_change_per_s": 2.0,
    }
    with pytest.raises(SystemExit, match="expected NAME=VALUE with NAME a SimConfig field"):
        cohort.resolve_config_overrides(argparse.Namespace(config=["not_a_field=1"]))

    source = Path(cohort.__file__).with_name("worker_seed_full_input.json")
    commands = []
    with monkeypatch.context() as mp:
        mp.setattr(cohort.subprocess, "run", lambda command, **kw: commands.append(command))
        cohort.main([
            "--pricing", "dp,zeta",
            "--input", str(source),
            "--out", str(tmp_path / "seq.json"),
            "--config", "flight_levels_m=80.0,95.0,110.0",
            "--config", "corridor_height_m=14.0",
        ])
    assert len(commands) == 2
    for command in commands:
        assert "flight_levels_m=80.0,95.0,110.0" in command
        assert "corridor_height_m=14.0" in command

    cfg = SimConfig(
        planner="colgen",
        flight_levels_m=(100.0,),
        airspace_ceiling_m=125.0,
        max_ground_delay_s=64.0,
        terminal_airspace_always_active=True,
        fixed_exit_lanes=True,
    )
    radius = hg.circumradius(cfg)

    def pt(q: int, r: int) -> list[float]:
        x, y = hg.hex_center(q, r, radius)
        return [x, y, 0.0]

    term = ["hub", 2, 180.0, None]
    payload = {
        "config": {
            "planner": "colgen",
            "flight_levels_m": [100.0],
            "airspace_ceiling_m": 125.0,
            "region_center_latlon": [32.9, -97.04],
            "region_size_m": [12000.0, 12000.0],
            "max_ground_delay_s": 64.0,
            "terminal_airspace_always_active": True,
            "fixed_exit_lanes": True,
        },
        "static_terminals": [[pt(10, 10), term]],
        "params": {
            "solver": "highs",
            "time_limit_s": 20.0,
            "ip_time_limit_s": 2.0,
            "ip_reserve_s": 2.0,
        },
        "requests": [
            {
                "flight_id": 1,
                "origin": pt(10, 10),
                "dest": pt(16, 10),
                "t_request": 0.0,
                "t_departure": 0.0,
                "origin_terminal": term,
                "dest_terminal": None,
                "uss_id": "u0",
            },
            {
                "flight_id": 2,
                "origin": pt(14, 7),
                "dest": pt(14, 13),
                "t_request": 0.0,
                "t_departure": 0.0,
                "origin_terminal": None,
                "dest_terminal": None,
                "uss_id": "u0",
            },
        ],
    }
    inp = tmp_path / "crossing_3lvl.json"
    inp.write_text(json.dumps(payload))
    out = tmp_path / "crossing_3lvl_out.json"
    cohort.main([
        "--input", str(inp),
        "--out", str(out),
        "--pricing", "zeta",
        "--workers", "0",
        "--memory-limit-gib", "16",
        "--config", "flight_levels_m=80.0,95.0,110.0",
        "--config", "corridor_height_m=14.0",
        "--config", "cost_altitude_change_per_s=2.0",
        "--param", "solver=highs",
        "--param", "max_air_overrun_hops=6",
        "--zeta-option", "compiled_loop=False",
        "--zeta-option", "compiled_history=False",
        "--zeta-option", "compiled_route_coverage=False",
        "--zeta-option", "native_state_index=False",
    ])
    report = json.loads(out.read_text())
    assert report["config_overrides"] == {
        "flight_levels_m": [80.0, 95.0, 110.0],
        "corridor_height_m": 14.0,
        "cost_altitude_change_per_s": 2.0,
    }
    assert report["audit"]["flight_levels_m"] == [80.0, 95.0, 110.0]
    assert report["audit"]["collision_pair"] is None
    assert report["audit"]["all_intents_accepted"] is True
    lp_vertex = report["audit"]["lp_vertex_integrality"]
    assert lp_vertex is not None
    assert lp_vertex["n_flights"] == 2
    sorted_max = lp_vertex["sorted_flight_max_x"]
    assert len(sorted_max) == 2
    assert all(0.0 <= v <= 1.0 for v in sorted_max)
    assert sorted_max == sorted(sorted_max)
    assert "altitude_s" in report["audit"]["cost_components"]
    assert "altitude_cost" in report["audit"]["cost_components"]

    # Round-trip audit must charge legs=2 altitude, and _audit_lp_vertex_cdf must capture timeouts.
    from freespace_sim.planner.colgen.objective import level_altitude_s

    class _TimeoutMaster:
        backend_name = "stub"
        columns = (object(),)
        backend = SimpleNamespace(time_limit_s=10.0)

        def materialize_bindable_rows(self):
            return 0

        def solve_lp(self):
            raise TimeoutError("forced crossover timeout")

    err_payload = cohort._audit_lp_vertex_cdf(_TimeoutMaster(), timeout_s=5.0)
    assert err_payload is not None and "TimeoutError" in err_payload["error"]

    from experiments import colgen_four_round as four_round
    from freespace_sim.planner.colgen import pricing_pool as _pp

    orig_one = _pp._price_one
    orig_load = _pp._load_sweep_state
    try:
        stub_graph = SimpleNamespace(_search_cache=SimpleNamespace(cpu_completion={}))
        _pp._WORKER["graphs"] = {99: stub_graph}
        _pp._price_one = lambda *a, **kw: (None, None, None, None, None, None, {})
        four_round.instrument(timing=False)
        rec_empty = _pp._price_one("e", 99)[6]
        assert rec_empty["experiment_cache"] == {"keys": 0, "scalars": 0}
        stub_graph._search_cache.cpu_completion = {
            (0, "c", "m"): SimpleNamespace(air_values={None: [1.0, 2.0], 0: [3.0]}),
            (1, "c", "m"): SimpleNamespace(air_values={None: [4.0]}),
        }
        rec_pop = _pp._price_one("e", 99)[6]
        assert rec_pop["experiment_cache"] == {"keys": 3, "scalars": 4}
    finally:
        _pp._price_one = orig_one
        _pp._load_sweep_state = orig_load
        _pp._WORKER.pop("graphs", None)

    rt_cfg = SimConfig(
        flight_levels_m=(80.0, 95.0),
        airspace_ceiling_m=125.0,
        corridor_height_m=14.0,
        cost_altitude_change_per_s=2.0,
        max_ground_delay_s=0.0,
        terminal_airspace_always_active=True,
        fixed_exit_lanes=True,
    )
    rt_payload = {
        "config": {
            "planner": "colgen",
            "flight_levels_m": [80.0, 95.0],
            "airspace_ceiling_m": 125.0,
            "corridor_height_m": 14.0,
            "cost_altitude_change_per_s": 2.0,
            "region_center_latlon": [32.9, -97.04],
            "region_size_m": [12000.0, 12000.0],
            "max_ground_delay_s": 0.0,
            "terminal_airspace_always_active": True,
            "fixed_exit_lanes": True,
        },
        "static_terminals": [[pt(10, 10), term]],
        "params": {
            "solver": "highs",
            "max_air_overrun_hops": 0,
            "time_limit_s": 20.0,
            "ip_time_limit_s": 2.0,
            "ip_reserve_s": 2.0,
        },
        "requests": [
            {
                "flight_id": 1,
                "origin": pt(10, 10),
                "dest": pt(16, 10),
                "t_request": 0.0,
                "t_departure": 0.0,
                "origin_terminal": term,
                "dest_terminal": None,
                "uss_id": "u0",
                "return_to_origin": True,
                "turnaround_s": 8.0,
            },
            {
                "flight_id": 2,
                "origin": pt(14, 7),
                "dest": pt(14, 13),
                "t_request": 0.0,
                "t_departure": 0.0,
                "origin_terminal": None,
                "dest_terminal": None,
                "uss_id": "u0",
                "return_to_origin": True,
                "turnaround_s": 8.0,
            },
        ],
    }
    rt_inp = tmp_path / "rt_2lvl.json"
    rt_inp.write_text(json.dumps(rt_payload))
    rt_out = tmp_path / "rt_2lvl_out.json"
    cohort.main([
        "--input", str(rt_inp),
        "--out", str(rt_out),
        "--pricing", "dp",
        "--workers", "0",
        "--param", "solver=highs",
    ])
    rt_report = json.loads(rt_out.read_text())
    rt_audit = rt_report["audit"]
    assert rt_audit["served"] == 2 and rt_audit["denied"] == 0
    assert rt_audit["level_counts"].get("95.0", 0) == 1
    assert rt_audit["cost_components"]["altitude_s"] == pytest.approx(
        level_altitude_s(rt_cfg, 1, legs=2)
    )
    assert sum(
        rt_audit["cost_components"][k]
        for k in ("ground_cost", "hold_cost", "detour_cost", "altitude_cost", "denial_cost")
    ) == pytest.approx(rt_audit["objective_cost_recomputed"])

    # _audit_lp_vertex_cdf must fail cleanly without calling solve_lp when materialize exhausts timeout_s.
    import time

    solve_calls = []

    class _ExhaustedMaster:
        columns = (object(),)
        backend_name = "stub"
        backend = type("_B", (), {"time_limit_s": 60.0})()

        def materialize_bindable_rows(self):
            time.sleep(0.05)

        def solve_lp(self):
            solve_calls.append(1)
            raise AssertionError("solve_lp should not be called after timeout")

    cdf_err = cohort._audit_lp_vertex_cdf(_ExhaustedMaster(), timeout_s=0.01)
    assert cdf_err is not None and cdf_err["error"].startswith("TimeoutError:")
    assert not solve_calls


def test_colgen_full_cohort_cell_capacity_3_audit_and_sequence_forwarding(tmp_path, monkeypatch):
    """--cell-capacity validates, forwards in run_sequence, and audits unified 2D cap=3 solves."""
    source = Path(cohort.__file__).with_name("worker_seed_full_input.json")
    commands = []
    with monkeypatch.context() as mp:
        mp.setattr(cohort.subprocess, "run", lambda command, **kw: commands.append(command))
        cohort.main([
            "--pricing", "dp,zeta",
            "--input", str(source),
            "--out", str(tmp_path / "seq_cap3.json"),
            "--cell-capacity", "3",
            "--ground-pad-capacity", "2",
        ])
    assert len(commands) == 2
    for command in commands:
        assert "--cell-capacity" in command and "3" in command
        assert "--ground-pad-capacity" in command and "2" in command

    with pytest.raises(SystemExit, match=r"--cell-capacity must be in \[1, 2147483647\]"):
        cohort.main([
            "--pricing", "zeta",
            "--input", str(source),
            "--out", str(tmp_path / "bad_cap.json"),
            "--cell-capacity", "0",
        ])
    with pytest.raises(SystemExit, match=r"--ground-pad-capacity must be in \[1, 2147483647\]"):
        cohort.main([
            "--pricing", "zeta",
            "--input", str(source),
            "--out", str(tmp_path / "bad_pad_cap.json"),
            "--ground-pad-capacity", str(2**31),
        ])
    with pytest.raises(SystemExit, match="conflicting cell_capacity overrides"):
        cohort.main([
            "--pricing", "zeta",
            "--input", str(source),
            "--out", str(tmp_path / "conflict_cap.json"),
            "--cell-capacity", "3",
            "--param", "cell_capacity=2",
        ])
    # Early rejection before run_sequence launches DP.
    with pytest.raises(SystemExit, match="requires cell_capacity=1 and ground_pad_capacity=1"):
        cohort.main([
            "--pricing", "dp,zeta",
            "--input", str(source),
            "--out", str(tmp_path / "early_fcfs_cap3.json"),
            "--cell-capacity", "3",
            "--zeta-seed", "zeta_fcfs",
        ])
    with pytest.raises(SystemExit, match="requires cell_capacity=1 and ground_pad_capacity=1"):
        cohort.main([
            "--pricing", "dp,zeta",
            "--input", str(source),
            "--out", str(tmp_path / "early_fcfs_pad2.json"),
            "--ground-pad-capacity", "2",
            "--zeta-seed", "zeta_fcfs",
        ])
    with pytest.raises(SystemExit, match="single nominal flight level"):
        cohort.main([
            "--pricing", "dp,zeta",
            "--input", str(source),
            "--out", str(tmp_path / "early_mlvl_cap3.json"),
            "--cell-capacity", "3",
            "--config", "flight_levels_m=80.0,95.0",
        ])

    cfg = SimConfig(
        planner="colgen",
        flight_levels_m=(80.0,),
        airspace_ceiling_m=125.0,
        corridor_height_m=14.0,
        max_ground_delay_s=64.0,
        terminal_airspace_always_active=True,
        fixed_exit_lanes=True,
    )
    radius = hg.circumradius(cfg)

    def pt(q: int, r: int) -> list[float]:
        x, y = hg.hex_center(q, r, radius)
        return [x, y, 0.0]

    payload = {
        "config": {
            "planner": "colgen",
            "flight_levels_m": [80.0],
            "airspace_ceiling_m": 125.0,
            "corridor_height_m": 14.0,
            "region_center_latlon": [32.9, -97.04],
            "region_size_m": [12000.0, 12000.0],
            "max_ground_delay_s": 64.0,
            "terminal_airspace_always_active": True,
            "fixed_exit_lanes": True,
        },
        "static_terminals": [],
        "params": {
            "solver": "highs",
            "time_limit_s": 20.0,
            "ip_time_limit_s": 3.0,
            "ip_reserve_s": 2.0,
        },
        "requests": [
            {"flight_id": 1, "origin": pt(-3, 0), "dest": pt(3, 0), "t_request": 0.0, "t_departure": 0.0, "origin_terminal": None, "dest_terminal": None, "uss_id": "u0"},
            {"flight_id": 2, "origin": pt(0, -3), "dest": pt(0, 3), "t_request": 0.0, "t_departure": 0.0, "origin_terminal": None, "dest_terminal": None, "uss_id": "u0"},
            {"flight_id": 3, "origin": pt(-3, 3), "dest": pt(3, -3), "t_request": 0.0, "t_departure": 0.0, "origin_terminal": None, "dest_terminal": None, "uss_id": "u0"},
        ],
    }
    inp = tmp_path / "cross3_cap3.json"
    inp.write_text(json.dumps(payload))
    out = tmp_path / "cross3_cap3_out.json"
    cohort.main([
        "--input", str(inp),
        "--out", str(out),
        "--pricing", "zeta",
        "--workers", "0",
        "--memory-limit-gib", "16",
        "--cell-capacity", "3",
        "--config", "flight_levels_m=[80.0]",
        "--param", "solver=highs",
        "--param", "max_air_overrun_hops=4",
        "--zeta-option", "compiled_loop=False",
        "--zeta-option", "compiled_history=False",
        "--zeta-option", "compiled_route_coverage=False",
        "--zeta-option", "native_state_index=False",
    ])
    report = json.loads(out.read_text())
    assert report["params"]["cell_capacity"] == 3
    audit = report["audit"]
    assert audit["served"] == 3 and audit["denied"] == 0
    assert audit["objective_cost_recomputed"] == pytest.approx(0.0)
    assert audit["collision_audit_mode"] == "row_capacity_2d"
    assert audit["violated_rows"] == 0
    assert audit["collision_pair"] is None
    assert audit["all_intents_accepted"] is True
    sec = audit["sector_2d_diagnostics"]
    assert sec["cell_row_peak_occupancy"] == 3
    assert sec["static_level_coloring"]["colorable"] is True
    lpv = audit["lp_vertex_integrality"]
    assert "fractional_binding_rows" in lpv
    assert "flights_max_near_third" in lpv
    assert "flights_max_near_two_thirds" in lpv
    assert set(lpv["fractional_binding_rows"]) == {
        "terminal",
        "ground_pad",
        "customer_endpoint_cell",
        "enroute_cell",
    }

    with pytest.raises(ValueError, match="zeta_fcfs.*requires cell_capacity=1"):
        cohort.prepare_zeta_seeds(
            "zeta_fcfs",
            cohort.load_input(inp.read_bytes(), None)[1],
            cfg,
            (),
            ColGenParams(solver="highs", cell_capacity=3),
            ZetaOptions(),
        )

    # Fallback RowIndex audit on early DP timeout must register request-only terminals.
    from freespace_sim.planner.colgen.network import RowKey
    from freespace_sim.planner.colgen.solver import ColGenResult, ColGenSolver
    from freespace_sim.planner.colgen.translate import Column
    from freespace_sim.types import FlightRequest

    req_term_payload = {
        **payload,
        "static_terminals": [],
        "requests": [
            {
                "flight_id": 1,
                "origin": pt(10, 10),
                "dest": pt(14, 10),
                "t_request": 0.0,
                "t_departure": 0.0,
                "origin_terminal": ["req_only_hub", 2, 180.0, None],
                "dest_terminal": None,
                "uss_id": "u0",
            },
        ],
    }
    req_inp = tmp_path / "req_only_term.json"
    req_inp.write_text(json.dumps(req_term_payload))
    req_out = tmp_path / "req_only_term_out.json"
    from freespace_sim.planner.colgen.network import build_flight_graph
    from freespace_sim.planner.colgen.pricing import seed_column

    req_cfg, req_list, req_terms, _ = cohort.load_input(req_inp.read_bytes(), None)
    hub_col = seed_column(
        build_flight_graph(req_list[0], req_cfg, req_terms, ColGenParams(solver="highs")),
        req_cfg,
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            ColGenSolver, "solve",
            lambda self, reqs, c, t, p, on_iteration=None: ColGenResult(
                columns={1: hub_col},
                stats={"termination_reason": "time_limit", "selected_flights": 1},
            ),
        )
        cohort.main([
            "--input", str(req_inp),
            "--out", str(req_out),
            "--pricing", "dp",
            "--workers", "0",
        ])
    assert json.loads(req_out.read_text())["audit"]["violated_rows"] == 0

    # Fractional binding attribution must ignore unbindable rows and match endpoint time steps.
    from freespace_sim.planner.colgen.network import RowIndex

    ri_attr = RowIndex(cell_capacity=1, ground_pad_capacity=1)
    unbindable = RowKey.cell(0, 0, 0, 10)
    transit_over_cust = RowKey.cell(0, 0, 0, 1999)
    c1a = Column(1, 0, 0, None, None, ((0, 0), (1, 0)), 0.0, frozenset({unbindable, transit_over_cust}))
    c1b = Column(1, 1, 0, None, None, ((0, 0), (1, 0)), 0.0, frozenset({unbindable}))
    c2a = Column(2, 0, 0, None, None, ((2, 0), (3, 0)), 0.0, frozenset({transit_over_cust}))
    c2b = Column(2, 1, 0, None, None, ((2, 0), (3, 0)), 0.0, frozenset())

    class _AttrMaster:
        backend_name = "stub"
        flight_ids = (1, 2)
        params = ColGenParams(solver="highs")
        row_index = ri_attr
        columns = (c1a, c1b, c2a, c2b)
        bindable_rows = frozenset({transit_over_cust})
        backend = SimpleNamespace(time_limit_s=10.0)

        def materialize_bindable_rows(self):
            return 1

        def solve_lp(self):
            return 19999.0, {}, [0.5, 0.5, 0.5, 0.5]

        def add_violated_rows(self, _x):
            return 0

        def fractional_loads(self, _x):
            return {unbindable: 1.0, transit_over_cust: 1.0}

    attr_req = FlightRequest(1, tuple(pt(0, 0)), tuple(pt(1, 0)), 0.0)
    attr_lp = cohort._audit_lp_vertex_cdf(_AttrMaster(), requests=[attr_req], cfg=cfg)
    assert attr_lp is not None
    assert attr_lp["fractional_binding_rows"] == {
        "terminal": 0,
        "ground_pad": 0,
        "customer_endpoint_cell": 0,
        "enroute_cell": 1,
    }

    # Request-only terminal wall conflict must fail cohort.main's audit under --cell-capacity 3.
    wall_payload = {
        **payload,
        "static_terminals": [],
        "requests": [
            {
                "flight_id": 1,
                "origin": pt(0, 0),
                "dest": pt(4, 0),
                "t_request": 0.0,
                "t_departure": 0.0,
                "origin_terminal": ["req_wall_A", 2, 180.0, None],
                "dest_terminal": None,
                "uss_id": "u0",
            },
            {
                "flight_id": 2,
                "origin": pt(0, 0),
                "dest": pt(4, 0),
                "t_request": 0.0,
                "t_departure": 0.0,
                "origin_terminal": None,
                "dest_terminal": None,
                "uss_id": "u0",
            },
        ],
    }
    wall_inp = tmp_path / "req_wall_cap3.json"
    wall_inp.write_text(json.dumps(wall_payload))
    wall_out = tmp_path / "req_wall_cap3_out.json"
    wall_cfg, wall_reqs, wall_terms, _ = cohort.load_input(wall_inp.read_bytes(), None)
    colliding_col = seed_column(
        build_flight_graph(wall_reqs[1], wall_cfg, wall_terms, ColGenParams(solver="highs")),
        wall_cfg,
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            ColGenSolver, "solve",
            lambda self, reqs, c, t, p, on_iteration=None: ColGenResult(
                columns={2: colliding_col},
                stats={"termination_reason": "optimal", "selected_flights": 1},
            ),
        )
        with pytest.raises(SystemExit, match="audit failed"):
            cohort.main([
                "--input", str(wall_inp),
                "--out", str(wall_out),
                "--pricing", "dp",
                "--workers", "0",
                "--cell-capacity", "3",
            ])

    # Zeta LP binding attribution must use filed-volume arrival times (diagonal hex12 route).
    from freespace_sim.geometry import CylinderSpec
    from freespace_sim.planner.colgen.network import RowIndex
    from freespace_sim.planner.colgen.zeta import ZetaGraph
    from freespace_sim.planner.zeta.geometry import anyangle_to_intent, volume_claims

    diag_opts = ZetaOptions(
        connection_mode="hex12",
        forward_cruise=True,
        arrival_snap_s=1.0,
        speed_fraction=0.05,
        compiled_loop=False,
        compiled_history=False,
        compiled_route_coverage=False,
        native_state_index=False,
    )
    diag_params = ColGenParams(solver="highs", max_air_overrun_hops=4, cell_capacity=1)
    diag_req = FlightRequest(10, tuple(pt(0, 0)), tuple(pt(8, 8)), 0.0)
    diag_ri = RowIndex(cell_capacity=1, ground_pad_capacity=1)
    diag_fg = build_flight_graph(diag_req, cfg, (), diag_params)
    diag_zg = ZetaGraph(diag_fg, cfg, diag_ri, diag_opts)
    diag_col = diag_zg.seed_columns(diag_params)[0]
    diag_intent = anyangle_to_intent(
        diag_col, diag_req, cfg, arrival_snap_s=diag_opts.arrival_snap_s, speed_fraction=diag_opts.speed_fraction
    )
    dest_cyl = next(
        v for v in reversed(diag_intent.volumes)
        if isinstance(v.shape, CylinderSpec) and v.terminal_id is None
    )
    dest_rows = sorted(
        r for r in volume_claims(dest_cyl, cfg, row_index=diag_ri, ground_pad_rows=False)
        if r.kind == "cell" and r.level >= 0
    )
    late_dest_row = dest_rows[-1]
    assert late_dest_row in diag_col.claims

    class _ZetaAttrMaster:
        flight_ids = (10,)
        columns = (diag_col, diag_col)
        bindable_rows = frozenset({late_dest_row})
        row_index = diag_ri
        backend_name = "stub"
        params = diag_params
        backend = SimpleNamespace(time_limit_s=10.0)

        def materialize_bindable_rows(self):
            return 1

        def solve_lp(self):
            return 19999.0, {}, [0.5, 0.5]

        def add_violated_rows(self, _x):
            return 0

        def fractional_loads(self, _x):
            return {late_dest_row: 1.0}

    zeta_attr = cohort._audit_lp_vertex_cdf(
        _ZetaAttrMaster(),
        requests=[diag_req],
        cfg=cfg,
        pricing="zeta",
        zeta_options=diag_opts,
    )
    assert zeta_attr is not None
    assert zeta_attr["fractional_binding_rows"] == {
        "terminal": 0,
        "ground_pad": 0,
        "customer_endpoint_cell": 1,
        "enroute_cell": 0,
    }


def test_full_cohort_unified_2d_lifted_3d_dp_and_zeta(tmp_path: Path) -> None:
    """colgen_full_cohort runs unified 2D cap=3 + 3-level 3D lift on dp and zeta with full 3D audit."""
    from freespace_sim.planner import hexgrid as hg

    cfg = SimConfig(
        planner="colgen",
        flight_levels_m=(80.0, 95.0, 110.0),
        airspace_ceiling_m=125.0,
        corridor_height_m=14.0,
        max_ground_delay_s=64.0,
        terminal_airspace_always_active=True,
        fixed_exit_lanes=True,
    )
    radius = hg.circumradius(cfg)

    def pt(q: int, r: int) -> list[float]:
        x, y = hg.hex_center(q, r, radius)
        return [x, y, 0.0]

    payload = {
        "config": {
            "planner": "colgen",
            "flight_levels_m": [80.0, 95.0, 110.0],
            "airspace_ceiling_m": 125.0,
            "corridor_height_m": 14.0,
            "cost_altitude_change_per_s": 2.0,
            "region_center_latlon": [32.9, -97.04],
            "region_size_m": [12000.0, 12000.0],
            "max_ground_delay_s": 64.0,
            "terminal_airspace_always_active": True,
            "fixed_exit_lanes": True,
        },
        "static_terminals": [],
        "params": {
            "solver": "highs",
            "time_limit_s": 20.0,
            "ip_time_limit_s": 3.0,
            "ip_reserve_s": 2.0,
        },
        "requests": [
            {"flight_id": 1, "origin": pt(-3, 0), "dest": pt(3, 0), "t_request": 0.0, "t_departure": 0.0, "origin_terminal": None, "dest_terminal": None, "uss_id": "u0"},
            {"flight_id": 2, "origin": pt(0, -3), "dest": pt(0, 3), "t_request": 0.0, "t_departure": 0.0, "origin_terminal": None, "dest_terminal": None, "uss_id": "u0"},
            {"flight_id": 3, "origin": pt(-3, 3), "dest": pt(3, -3), "t_request": 0.0, "t_departure": 0.0, "origin_terminal": None, "dest_terminal": None, "uss_id": "u0"},
        ],
    }
    inp = tmp_path / "cross3_lift.json"
    inp.write_text(json.dumps(payload))
    for arm in ("dp", "zeta"):
        out = tmp_path / f"cross3_lift_{arm}.json"
        argv = [
            "--input", str(inp),
            "--out", str(out),
            "--pricing", arm,
            "--workers", "0",
            "--memory-limit-gib", "16",
            "--cell-capacity", "3",
            "--config", "flight_levels_m=[80.0,95.0,110.0]",
            "--param", "solver=highs",
            "--param", "max_air_overrun_hops=4",
        ]
        if arm == "zeta":
            argv.extend([
                "--zeta-option", "compiled_loop=False",
                "--zeta-option", "compiled_history=False",
                "--zeta-option", "compiled_route_coverage=False",
                "--zeta-option", "native_state_index=False",
            ])
        cohort.main(argv)
        report = json.loads(out.read_text())
        audit = report["audit"]
        assert audit["served"] == 3 and audit["denied"] == 0
        assert audit["collision_audit_mode"] == "unified_2d_lifted_3d"
        assert audit["violated_rows"] == 0
        assert audit["collision_pair"] is None
        assert audit["sector_2d_diagnostics"]["lift_3d"]["k_levels"] == 3
        cc = audit["cost_components"]
        recomp = cc["ground_cost"] + cc["hold_cost"] + cc["detour_cost"] + cc["altitude_cost"] + cc["denial_cost"]
        assert audit["objective_cost_recomputed"] == pytest.approx(recomp, abs=1e-6)
