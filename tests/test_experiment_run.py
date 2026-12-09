"""CLI-to-ScenarioSpec override tests for the execute entry point, plus its stderr capture."""

import builtins
import json
import multiprocessing as mp
import os
import sys
import time

import pytest

import experiments.run as run_module
from experiments.run import colgen_params_from_args, parse_args, spec_from_args
from freespace_sim.scenarios import SCENARIOS, with_overrides


def _shout(message: str) -> None:
    """Module level, because a `spawn` child has to import the target rather than inherit it."""

    print(message, file=sys.stderr)


def _args(scenario: str, *extra: str):
    """Parse a real argv through the real parser — never hand-mirror the flag set.

    A ``SimpleNamespace`` fixture has to list every attribute ``spec_from_args`` reads, so adding
    a flag breaks these tests with an ``AttributeError`` that says nothing about the actual change.
    """
    return parse_args(["--scenario", scenario, *extra])


@pytest.mark.parametrize(
    "numba_error",
    [
        ImportError("Numba needs NumPy 2.4 or less. Got NumPy 2.5."),
        ModuleNotFoundError("No module named 'llvmlite'", name="llvmlite"),
    ],
    ids=("plain-compatibility-error", "missing-transitive-dependency"),
)
@pytest.mark.parametrize("planner_name", ("astar", "sipp"))
def test_kernel_status_falls_back_for_every_numba_import_error(
    monkeypatch, numba_error, planner_name
):
    """Numba failures are not reliably named ``numba`` on the exception.

    Its version guard raises a plain ``ImportError`` with ``name=None`` and a broken installation
    can name the missing transitive module (usually ``llvmlite``). Both mean the optional kernel is
    unavailable, so the experiment must keep the reference fallback that ``AStarPlanner`` itself
    provides instead of dying in the startup INFO block.
    """
    real_import = builtins.__import__

    def fail_numba(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "numba":
            raise numba_error
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fail_numba)
    status = run_module._kernel_status(planner_name)
    assert status.startswith("REFERENCE FALLBACK")
    assert ("A*" if planner_name == "astar" else "SIPP") in status


def test_kernel_status_does_not_mask_astar_graph_import_errors(monkeypatch):
    """A mandatory A* dependency failure is not evidence that the optional JIT is unavailable."""
    real_import = builtins.__import__
    broken = ModuleNotFoundError("No module named 'freespace_sim.cost'", name="freespace_sim.cost")

    def fail_astar(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "freespace_sim.planner.astar":
            raise broken
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fail_astar)
    with pytest.raises(ModuleNotFoundError, match="freespace_sim.cost"):
        run_module._kernel_status("astar")


def test_kernel_status_reports_sipp_execution_path():
    assert "SIPP" in run_module._kernel_status("sipp")
    assert "SIPP" in run_module._kernel_status("sipp_shortcut")
    assert run_module._kernel_status("sipp_ref") == (
        "pure-Python SIPP reference (explicitly requested via sipp_ref)"
    )
    assert run_module._kernel_status("straight") == "n/a (planner has no compiled kernel)"


@pytest.mark.parametrize("planner_args", [(), ("--planner", "astar"), ("--planner", "straight")])
def test_execution_mode_defaults_to_sequential_for_every_planner(planner_args):
    args = _args("metro_uniform", *planner_args)
    assert args.mode == "sequential"
    assert args.phase_timing is (spec_from_args(args).config().planner == "astar")


@pytest.mark.parametrize(
    "parallel_args",
    [
        ("--workers", "2"),
        ("--parallel-window", "8"),
        ("--workers", "2", "--parallel-window", "8"),
    ],
)
def test_sequential_mode_rejects_parallel_tuning_flags(parallel_args):
    for mode_args in ((), ("--mode", "sequential")):
        with pytest.raises(SystemExit) as exc:
            _args("metro_uniform", *mode_args, *parallel_args)
        assert exc.value.code == 2


@pytest.mark.parametrize("mode", ["exact", "relaxed"])
def test_parallel_modes_are_explicit_opt_ins(mode):
    args = _args(
        "metro_uniform", "--mode", mode, "--workers", "2", "--parallel-window", "8"
    )
    assert (args.mode, args.workers, args.parallel_window) == (mode, 2, 8)


def test_lam_override_scales_explicit_per_uss_rates():
    spec = spec_from_args(
        _args("density_faa_wing_zipline_amazon", "--lam", "1000")
    )
    assert spec.lam_per_hour == 1000.0
    assert sum(spec.demand.lam_per_uss.values()) == pytest.approx(1000.0)


def test_lam_override_preserves_per_uss_proportions():
    base = SCENARIOS["density_future_wing_zipline_amazon"]
    scaled = spec_from_args(_args(base.name, "--lam", "5000"))
    factors = {
        uss_id: scaled.demand.lam_per_uss[uss_id] / rate
        for uss_id, rate in base.demand.lam_per_uss.items()
    }
    first = next(iter(factors.values()))
    assert all(factor == pytest.approx(first) for factor in factors.values())


def test_lam_override_keeps_legacy_global_lambda_behavior():
    spec = spec_from_args(_args("metro_2uss", "--lam", "321"))
    assert spec.lam_per_hour == 321.0
    assert spec.demand.lam_per_uss is None


def test_horizon_alone_cannot_shrink_a_density_scenario():
    """The demand window is NOT clamped to a shrunken horizon — that failure must stay loud.

    Clamping would make ``--horizon 600`` appear to work while the (unclamped) departure lead put
    every departure past the horizon, silently demoting the run to the box-guard fallback path.
    """
    spec = spec_from_args(_args("density_faa_wing_zipline", "--horizon", "600"))
    with pytest.raises(ValueError, match="exceeds horizon_s"):
        spec.config()


def test_demand_duration_flag_shrinks_a_density_scenario_for_a_smoke_run():
    """Both knobs together are the supported way to get a short density run from the CLI."""
    cfg = spec_from_args(
        _args("density_faa_wing_zipline", "--horizon", "900", "--demand-duration", "60")
    ).config()
    assert (cfg.horizon_s, cfg.effective_demand_duration_s) == (900.0, 60.0)


def test_colgen_flags_reach_the_planner_params():
    """The solver budget has to survive the CLI, or a sweep silently runs at the default."""

    args = _args(
        "colgen_test", "--planner", "colgen",
        "--colgen-time-limit", "900", "--colgen-max-iterations", "50",
        "--colgen-objective", "total_cost", "--colgen-solver", "highs",
        "--colgen-gap-metric", "cost",
        "--colgen-max-air-overrun", "3",
        "--colgen-workers", "4",
        "--colgen-work-stealing",
        "--colgen-min-price-duals",
        "--colgen-seed-ladder", "30",
        "--colgen-greedy-budget-rate", "1.5",
        "--colgen-ip-time-limit", "300",
        "--colgen-ip-reserve", "350",
        "--colgen-max-eager-rows", "1000",
        "--colgen-warm-start", "astar",
    )
    params = colgen_params_from_args(args, "colgen")

    assert params.ip_time_limit_s == 300.0
    assert params.ip_reserve_s == 350.0
    assert params.max_eager_ip_rows == 1000
    assert params.warm_start_planner == "astar"
    assert params.time_limit_s == 900.0
    assert params.max_iterations == 50
    assert params.objective == "total_cost"
    assert params.solver == "highs"
    assert params.gap_metric == "cost"
    assert params.max_air_overrun_hops == 3
    assert params.n_pricing_workers == 4
    assert params.pricing_work_stealing is True
    assert params.min_price_duals is True
    # Exclusive with --colgen-min-price-duals, so it gets its own parse.
    norm = colgen_params_from_args(
        _args("colgen_test", "--planner", "colgen", "--colgen-min-norm-duals"), "colgen"
    )
    assert (norm.min_norm_duals, norm.min_price_duals) == (True, False)
    norm_off = colgen_params_from_args(
        _args("colgen_test", "--planner", "colgen", "--no-colgen-min-norm-duals"), "colgen"
    )
    assert norm_off.min_norm_duals is False
    off = colgen_params_from_args(
        _args("colgen_test", "--planner", "colgen", "--no-colgen-emptiest-airspace"), "colgen"
    )
    assert off.effective_emptiest_airspace_tiebreak is False
    assert params.seed_ladder_steps == 30
    assert params.greedy_budget_s_per_flight == 1.5


def test_colgen_params_are_none_for_every_other_planner():
    """``None`` keeps non-colgen planners on ``get_planner``'s no-params path."""

    assert colgen_params_from_args(_args("metro_uniform", "--planner", "astar"), "astar") is None


def test_unset_colgen_flags_leave_the_defaults_alone():
    """An unset flag must not be forwarded as ``None`` and overwrite a real default."""

    defaults = colgen_params_from_args(_args("colgen_test", "--planner", "colgen"), "colgen")

    assert defaults.time_limit_s == 1200.0
    assert defaults.objective == "total_cost"
    assert defaults.max_air_overrun_hops == 6
    # Pricing-path knobs, pinned so a change to a shipped default has to be deliberate.
    # `n_pricing_workers` stays 0 (pool off by default); `greedy_budget_s_per_flight=0.0`
    # DISABLES the stage; `seed_ladder_steps` defaults ON, so a `None` leaking through would
    # silently disable the ladder rather than merely resetting a budget.
    assert defaults.n_pricing_workers == 0
    assert defaults.pricing_work_stealing is False
    assert defaults.min_price_duals is False
    # Unset stays off for DP (`_dual_rule(defaults) is None`) and on for Zeta with Gurobi.
    assert defaults.min_norm_duals is None
    # Unset follows the pricing device: on for the CPU default.
    assert defaults.emptiest_airspace_tiebreak is None
    assert defaults.effective_emptiest_airspace_tiebreak is True
    assert defaults.seed_ladder_steps == 20
    assert defaults.greedy_budget_s_per_flight == 0.0
    # Bootstrap is ON at K=1, and the two fields move together: `bootstrap_roots=1` works
    # only because `bootstrap_ranking="bound"` orders roots by `g+h`. Both are ANSWER-AFFECTING
    # (they change which equally-optimal column returns), so a change needs an
    # `ab_colgen_parity.py` re-baseline, not just a green suite.
    assert defaults.bootstrap_roots == 1
    assert defaults.bootstrap_ranking == "bound"
    # `solver` "gurobi" is not a speed knob: the two backends return different optimal dual
    # vertices on a degenerate master, so "auto" quietly falling back to HiGHS changes the answer.
    # `M` and `gap_metric` ship as a PAIR: the revenue gate reduces to `tau*M` (n cancels), so
    # moving M alone retunes the stopping rule. `ip_time_limit_s` bounds the final MILP, which
    # otherwise inherits whatever the CG loop did not spend.
    assert defaults.solver == "gurobi"
    assert defaults.M == 10_000.0
    assert defaults.gap_metric == "cost"
    assert defaults.ip_time_limit_s == 120.0
    # None is "no ceiling".
    assert defaults.max_eager_ip_rows is None
    assert defaults.warm_start_planner is None


def test_zero_disables_the_ladder_and_the_greedy_rather_than_erroring():
    """``0`` is the documented disable path for both, so it must not be rejected.

    Neither is a plain budget: ``seed_ladder_steps=0`` means seed no retimes at all and
    ``greedy_budget_s_per_flight=0`` means skip the stage.  A validator that treated them
    like ``n_pricing_workers`` and demanded positivity would make the documented way to
    turn either off an argparse error instead.
    """

    off = colgen_params_from_args(
        _args("colgen_test", "--planner", "colgen",
              "--colgen-seed-ladder", "0", "--colgen-greedy-budget-rate", "0"),
        "colgen",
    )
    assert (off.seed_ladder_steps, off.greedy_budget_s_per_flight) == (0, 0.0)


@pytest.mark.parametrize(
    "colgen_flag",
    [
        ("--colgen-time-limit", "900"),
        ("--colgen-max-iterations", "50"),
        ("--colgen-objective", "total_cost"),
        ("--colgen-solver", "highs"),
        ("--colgen-gap-metric", "cost"),
        ("--colgen-max-air-overrun", "3"),
        ("--colgen-workers", "4"),
        ("--colgen-work-stealing",),
        ("--colgen-min-price-duals",),
        ("--colgen-seed-ladder", "30"),
        ("--colgen-greedy-budget-rate", "1.5"),
        ("--colgen-ip-time-limit", "300"),
        ("--colgen-ip-reserve", "350"),
        ("--colgen-max-eager-rows", "1000"),
        ("--colgen-warm-start", "astar"),
    ],
)
def test_colgen_flags_require_the_colgen_planner(colgen_flag):
    """Accepting them for another planner would drop the budget without saying so."""

    with pytest.raises(SystemExit) as exc:
        _args("metro_uniform", "--planner", "astar", *colgen_flag)
    assert exc.value.code == 2


def test_colgen_flags_follow_the_scenario_when_it_selects_the_planner(monkeypatch):
    """``--planner`` is an override, not the question "which planner runs".

    A ``ScenarioSpec`` carries its own planner. Gating the colgen flags on the override
    alone meant such a scenario could not be given a solver budget at all -- and, worse,
    that a run of it silently used ``ColGenParams()`` defaults, which buys one iteration
    on a real world. ``colgen_test`` does not set ``planner`` today, so this pins the
    behaviour against a spec that does, which is one scenario edit away.
    """

    colgen_spec = with_overrides(SCENARIOS["colgen_test"], planner="colgen")
    monkeypatch.setattr(run_module, "get_scenario", lambda _name: colgen_spec)

    # `spec_from_args(...).config().planner` is verbatim what `main` passes, so this
    # exercises the real derivation rather than re-deriving the answer the test wants.
    def _params_as_main_would(argv):
        parsed = parse_args(argv)
        return colgen_params_from_args(parsed, spec_from_args(parsed).config().planner)

    # No --planner anywhere: the budget must be accepted, not rejected...
    assert _params_as_main_would(
        ["--scenario", "colgen_test", "--colgen-time-limit", "600"]
    ).time_limit_s == 600.0

    # ...and a run with no colgen flags at all must still be recognised as a colgen run,
    # rather than falling through to the shipped defaults by accident.
    assert _params_as_main_would(["--scenario", "colgen_test"]) is not None


def test_colgen_flags_are_still_refused_when_the_scenario_picks_another_planner(monkeypatch):
    """The guard has to survive the fix, or it stops catching the typo it exists for."""

    astar_spec = with_overrides(SCENARIOS["metro_uniform"], planner="astar")
    monkeypatch.setattr(run_module, "get_scenario", lambda _name: astar_spec)

    with pytest.raises(SystemExit) as exc:
        parse_args(["--scenario", "metro_uniform", "--colgen-time-limit", "600"])
    assert exc.value.code == 2


# --------------------------------------------------------------------------- run.log capture


def test_the_stderr_tee_copies_to_both_the_terminal_and_the_file(tmp_path, capfd):
    """Copies, not moves: losing the terminal would break every interactive run.

    Writes to the DESCRIPTOR rather than through ``sys.stderr``, because pytest replaces the
    latter with an object of its own and the message would then never reach fd 2 — which
    would test pytest's capture instead of this one. Under the real entry point the two are
    the same file.
    """

    tee = run_module._StderrTee(tmp_path / "run.log")
    try:
        os.write(2, b"visible and captured\n")
    finally:
        tee.close()

    assert "visible and captured" in (tmp_path / "run.log").read_text()
    assert "visible and captured" in capfd.readouterr().err


def test_the_stderr_tee_captures_a_spawned_child(tmp_path):
    """The half that matters: pricing warnings come from SPAWNED workers, not the parent.

    A `sys.stderr` swap would pass the parent test above and fail this one, which is why the
    capture is at the descriptor level.
    """

    tee = run_module._StderrTee(tmp_path / "run.log")
    try:
        ctx = mp.get_context("spawn")
        process = ctx.Process(target=_shout, args=("from a spawned child",))
        process.start()
        process.join(timeout=60)
    finally:
        tee.close()

    assert "from a spawned child" in (tmp_path / "run.log").read_text()


def test_the_stderr_tee_closes_after_a_spawn_pool_has_run(tmp_path):
    """`close()` must not wait for EOF on the pipe, because EOF never comes.

    `multiprocessing` launches its resource tracker with `sys.stderr.fileno()` in
    `fds_to_pass`, and that child outlives the parent — so from the first pool onward,
    something we do not control holds a duplicate of the tee's write end for the rest of the
    run. A pump that drained until `read()` returned `b''` would block here forever, *after*
    the solve finished, on exactly the `--colgen-workers N` runs the capture exists for.
    Verified directly: after this teardown a `select` on the read end still reports nothing
    ready and no EOF.

    A plain child-process test cannot reach this — an ordinary child exits and releases the
    descriptor — which is why it is a separate case from the one above.

    No external timeout marker: ``close()`` joins with a 5 s cap and the pump is a daemon, so
    the regression is a five-second stall rather than a hang. The elapsed assertion below is
    what distinguishes "stopped because it was told to" from "stopped because it gave up".
    """

    tee = run_module._StderrTee(tmp_path / "run.log")
    try:
        ctx = mp.get_context("spawn")
        with ctx.Pool(1) as pool:
            assert pool.map(int, ["7"]) == [7]
    finally:
        started = time.monotonic()
        tee.close()
        elapsed = time.monotonic() - started

    # The pump polls at 0.2 s and `close()` joins with a 5 s timeout, so anything near the
    # timeout means it stopped because it gave up rather than because it was told to.
    assert elapsed < 3.0, f"close() took {elapsed:.1f}s — the pump is waiting on EOF"


@pytest.mark.parametrize("stage,mode,rate", [
    ("prepare", "sequential", "300"), ("warmup", "sequential", "300"), ("warmup", "exact", "0"),
])
def test_astar_stops_before_flights(stage, mode, rate, monkeypatch, capsys):
    """Both preparation stops realize the input and exit without planning or saving a run."""
    from freespace_sim.sim import USS

    def unexpected(*args, **kwargs):
        pytest.fail("preparation-only mode entered the flight loop or saved a simulated run")

    monkeypatch.setattr(USS, "handle_request", unexpected)
    monkeypatch.setattr(run_module.runs, "save_run", unexpected)
    args = _args("metro_uniform", "--planner", "astar_ref", "--stop-after", stage,
                 "--mode", mode, "--lam", rate, "--demand-duration", "60", "--horizon", "600")
    assert run_module._execute(args) is None
    report = json.loads(capsys.readouterr().out)
    assert (report["requests"] > 0) == (rate != "0")
    assert report["stopped_after"] == stage
    expected = {"prepare_s"} if stage == "prepare" else {"prepare_s", "warmup_s"}
    assert set(report["phase_timing"]) == expected


@pytest.mark.parametrize("flags", [(), ("--phase-timing",), ("--no-phase-timing",)])
def test_astar_search_time_excludes_warmup(tmp_path, monkeypatch, flags):
    """The default reports real flight time and the opt-out skips the benchmark warm-up."""
    from types import SimpleNamespace

    from freespace_sim.planner import hexgrid
    from freespace_sim.sim import USS

    elapsed = 0.0

    def warm(_cfg):
        nonlocal elapsed
        elapsed += 100.0

    handle_request = USS.handle_request

    def handle(self, req):
        nonlocal elapsed
        elapsed += 1.0
        return handle_request(self, req)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_module, "time", SimpleNamespace(perf_counter=lambda: elapsed))
    monkeypatch.setattr(hexgrid, "warm_rasterizer", warm)
    monkeypatch.setattr(USS, "handle_request", handle)
    args = _args("metro_uniform", "--planner", "astar_ref", *flags, "--no-progress",
                 "--region", "450", "450", "--lam", "300", "--demand-duration", "60", "--horizon", "600")
    folder = run_module._execute(args)
    summary = json.loads((folder / "summary.json").read_text())
    experiment = json.loads((folder / "experiment.json").read_text())
    flights = summary["n_requests"]
    assert flights > 0
    if flags == ("--no-phase-timing",):
        assert "search_s" not in summary and experiment["search_s"] is None
        assert experiment["wall_seconds"] == flights
        return
    phases = json.loads((folder / "planner_stats.json").read_text())["phase_timing"]
    index = run_module.runs.load_index(folder.parent)
    assert phases["warmup_s"] == 100.0
    assert phases["search_s"] == summary["search_s"] == experiment["search_s"] == index.iloc[0]["search_s"] == flights
    assert experiment["wall_seconds"] == index.iloc[0]["wall_seconds"] == 100.0 + flights


@pytest.mark.parametrize("planner", ("zeta", "colgen"))
def test_scenario_phase_timing_excludes_disposable_warm_solve(planner, tmp_path, monkeypatch):
    """The two synthetic legs stay outside both the real request count and search clock."""
    from types import SimpleNamespace

    from freespace_sim.planner import colgen
    from freespace_sim.sim import USS

    pytest.importorskip("numba")
    if planner == "zeta":
        pytest.importorskip("Cython")
    elapsed = 0.0
    actual_run = run_module.run
    handle_request = USS.handle_request
    actual_batch = colgen.run_batch

    def simulate(cfg, **kwargs):
        nonlocal elapsed
        if "requests" in kwargs:
            assert len(kwargs["requests"]) == 2
            elapsed += 100.0
        return actual_run(cfg, **kwargs)

    def handle(self, req):
        nonlocal elapsed
        elapsed += 1.0
        return handle_request(self, req)

    def batch(scenario, *args, **kwargs):
        nonlocal elapsed
        elapsed += len(scenario.events)
        return actual_batch(scenario, *args, **kwargs)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_module, "time", SimpleNamespace(perf_counter=lambda: elapsed))
    monkeypatch.setattr(run_module, "run", simulate)
    monkeypatch.setattr(USS, "handle_request", handle)
    monkeypatch.setattr(colgen, "run_batch", batch)
    opts = ("--colgen-solver", "highs") if planner == "colgen" else ()
    args = _args("colgen_test", "--planner", planner, "--no-progress",
                 "--lam", "300", "--hubs", "1", "--radius", "360", "--horizon", "900",
                 "--demand-duration", "60", *opts)
    folder = run_module._execute(args)
    summary = json.loads((folder / "summary.json").read_text())
    timings = json.loads((folder / "planner_stats.json").read_text())["phase_timing"]
    assert summary["verified"] and summary["n_requests"] == summary["n_accepted"] > 0
    assert timings["warmup_s"] == 102.0
    assert timings["search_s"] == summary["search_s"] == summary["n_requests"]
