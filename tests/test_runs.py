import math

import pandas as pd
import pytest

from freespace_sim import metrics, runs
from freespace_sim.config import SimConfig
from freespace_sim.geometry import BoxSpec
from freespace_sim.ledger import ReservationLedger
from freespace_sim.planner import get_planner
from freespace_sim.sim import run
from freespace_sim.types import FlightRequest, vec
from freespace_sim.volumes import Volume4D, box_from_segment


def _small():
    # one accepted + one forced to yield, so the capture exercises delay + a denied-eligible path
    reqs = [
        FlightRequest(1, vec(0, 0, 0), vec(2000, 0, 0), 0.0),
        FlightRequest(2, vec(0, 0, 0), vec(2000, 0, 0), 0.0),
        FlightRequest(3, vec(1000, -800, 0), vec(1000, 1200, 0), 0.0),
    ]
    return run(SimConfig(planner="straight", horizon_s=600.0, region_size_m=(2200.0, 2200.0)),
               requests=reqs)


def test_save_run_writes_full_bundle(tmp_path):
    folder = runs.save_run(_small(), root=tmp_path, label="t", experiment="unit",
                           experiment_args={"k": 1}, wall_seconds=0.5)
    for name in ("config.json", "env.json", "git.json", "experiment.json", "summary.json",
                 "scenario.parquet", "trajectories.parquet", "reservations.parquet",
                 "flights.parquet", "replay.html"):
        assert (folder / name).stat().st_size > 0, name
    import json
    meta = json.loads((folder / "experiment.json").read_text())
    assert meta["experiment"] == "unit" and meta["args"] == {"k": 1}


def test_scenario_spec_round_trips_through_the_run_folder(tmp_path):
    """A run folder must be able to rebuild the recipe it was launched from.

    ``dataclasses.asdict`` + JSON does not survive the trip: every tuple returns as a list and the
    nested ``demand`` returns a plain dict, so ``ScenarioSpec(**json.load(...)).demand_model()``
    raised ``AttributeError: 'dict' object has no attribute 'build'``. The file existed but nothing
    could read it, while the README advertised the folder as self-contained.
    """
    import json

    from freespace_sim.scenarios import SCENARIOS
    from freespace_sim.scenarios.spec import ScenarioSpec

    # a lead arm: tuples + a nested per-USS pair dict + the pinned request clock, which an arm
    # comparison silently loses its per-flight pairing without
    spec = SCENARIOS["density_faa_wing_zipline_amazon_azlead08m"]
    folder = runs.save_run(_small(), root=tmp_path, label="t", experiment="unit",
                           scenario_spec=spec.to_json_dict(), wall_seconds=0.5)

    back = runs.load_scenario_spec(folder)
    assert back == spec
    assert isinstance(back.region_m, tuple) and isinstance(back.flight_levels_m, tuple)
    assert isinstance(back.demand.uss, tuple) and isinstance(back.demand.hubs, tuple)
    assert all(isinstance(v, tuple) for v in back.demand.departure_offset_s.values())
    assert back.demand.request_clock_offset_s == spec.demand.request_clock_offset_s
    back.demand_model()          # must not raise
    back.config()

    # and the floating-preroll base world still round-trips its absent offset as None
    base = SCENARIOS["density_faa_wing_zipline_amazon"]
    base_folder = runs.save_run(_small(), root=tmp_path, label="t2", experiment="unit",
                                scenario_spec=base.to_json_dict(), wall_seconds=0.5)
    assert runs.load_scenario_spec(base_folder).demand.request_clock_offset_s is None

    # every registry scenario must survive the trip, not just the richest one — a scenario-specific
    # tuple field the reconstructor forgets would come back a list and fail equality here.
    for name, s in SCENARIOS.items():
        assert ScenarioSpec.from_json_dict(json.loads(json.dumps(s.to_json_dict()))) == s, name

    # a folder without the file is a normal outcome, not an error
    bare = runs.save_run(_small(), root=tmp_path, label="bare", experiment="unit", wall_seconds=0.5)
    assert runs.load_scenario_spec(bare) is None

    # a newer (or non-numeric) schema must refuse rather than silently reinterpret an unknown layout
    future = json.loads(json.dumps(spec.to_json_dict()))
    future["schema_version"] = 99
    with pytest.raises(ValueError, match="schema_version"):
        ScenarioSpec.from_json_dict(future)

    # v1 filed a delivery's return as a SECOND request; v2 files one itinerary. The switch is
    # `return_flights` — BOTH of v1's filing schemes doubled the request count, so keying the refusal
    # on the retired `paired_return_request` would wave the legacy half of them through and replay
    # half the flights under renumbered ids.
    for legacy in ({"paired_return_request": True}, {"paired_return_request": False}, {}):
        v1 = json.loads(json.dumps(spec.to_json_dict()))
        v1["schema_version"] = 1
        v1["demand"] = {**v1["demand"], "pattern": "hub_radius", "return_flights": True, **legacy}
        with pytest.raises(ValueError, match="return_flights"):
            ScenarioSpec.from_json_dict(v1)
    # a one-way v1 recipe never doubled anything, so it still loads
    v1_oneway = json.loads(json.dumps(spec.to_json_dict()))
    v1_oneway["schema_version"] = 1
    v1_oneway["demand"] = {**v1_oneway["demand"], "pattern": "hub_radius", "return_flights": False}
    assert ScenarioSpec.from_json_dict(v1_oneway).demand.return_flights is False

    # v2 predates `hover_radius_m`, when a delivery pad fell back to the 60 m corridor width: a v2 recipe
    # replays on 60 m pads, including a round-trip one (the itinerary refusal is v1-only), and a
    # current recipe on the 10 m default.
    v2 = json.loads(json.dumps(spec.to_json_dict()))
    v2["schema_version"] = 2
    v2.pop("hover_radius_m", None)
    assert ScenarioSpec.from_json_dict(v2).config().effective_hover_radius_m == 60.0
    current = ScenarioSpec.from_json_dict(json.loads(json.dumps(spec.to_json_dict())))
    assert current.config().effective_hover_radius_m == 10.0


def test_scenario_frame_includes_every_request():
    res = _small()
    sdf = runs.scenario_frame(res)
    assert len(sdf) == len(res.intents)               # denied flights captured too, not just flown
    assert set(sdf["flight_id"]) == {1, 2, 3}


def test_reservation_frame_rebuilds_exact_volumes():
    res = _small()
    rdf = runs.reservation_frame(res)
    assert set(rdf["kind"]) <= {"box", "cyl"}
    # a rebuilt box/cyl reproduces the same FCL-relevant geometry it was serialized from
    box_row = rdf[rdf["kind"] == "box"].iloc[0]
    v = runs._volume_from_row(box_row)
    assert isinstance(v.shape, BoxSpec)
    assert math.isclose(v.t_start, box_row["t_start"]) and v.shape.center[0] == box_row["cx"]


def test_load_run_roundtrip_is_faithful(tmp_path):
    res = _small()
    folder = runs.save_run(res, root=tmp_path, label="rt")
    loaded = runs.load_run(folder)
    a0, a1 = metrics.aggregate(res), metrics.aggregate(loaded)
    assert a1["n_accepted"] == a0["n_accepted"] and a1["n_denied"] == a0["n_denied"]
    # geometry rebuilt exactly → identical reserved volume-seconds
    assert math.isclose(a1["reserved_vol_m3_s"], a0["reserved_vol_m3_s"], rel_tol=1e-9)
    # centerlines restored → stretch matches
    assert math.isclose(a1["mean_stretch"], a0["mean_stretch"], rel_tol=1e-9)


def test_load_run_tolerates_dropped_legacy_altitude_keys(tmp_path):
    # runs archived before cruise_level_m/z_min_m/z_max_m became derived @properties carry those keys in
    # config.json; load_run must whitelist-filter them (not TypeError) and re-derive off flight_levels_m.
    import json
    folder = runs.save_run(_small(), root=tmp_path, label="legacy")
    cfg_path = folder / "config.json"
    payload = json.loads(cfg_path.read_text())
    payload.update(cruise_level_m=75.0, z_min_m=42.0, z_max_m=99.0)   # legacy stored fields, now removed
    payload["flight_levels_m"] = list(payload["flight_levels_m"])     # JSON round-trips the tuple as a list
    cfg_path.write_text(json.dumps(payload))
    cfg = runs.load_run(folder).config                               # must NOT raise TypeError
    assert cfg.z_min_m == cfg.flight_levels_m[0]                      # re-derived off the ladder; 42 dropped
    assert cfg.z_max_m == cfg.flight_levels_m[-1]                     # ... 99 dropped too


def test_load_run_back_converts_legacy_per_metre_cost_weights(tmp_path):
    """Runs archived before the per-second normalization stored cost_air_lateral_per_m /
    cost_altitude_change_per_m, which are derived @properties now. Whitelist-filtering alone would
    DROP them and silently replay the run under today's defaults — a different cost model than it was
    planned with (0.1 vs 3.0 per lateral metre, a 30x change). They must be back-converted instead."""
    import json

    folder = runs.save_run(_small(), root=tmp_path, label="legacy_costs")
    cfg_path = folder / "config.json"
    payload = json.loads(cfg_path.read_text())
    for k in ("cost_air_lateral_per_s", "cost_altitude_change_per_s"):
        payload.pop(k, None)                                          # the old schema had neither
    payload.update(cost_air_lateral_per_m=3.0, cost_altitude_change_per_m=4.0)
    payload["flight_levels_m"] = list(payload["flight_levels_m"])
    payload["region_size_m"] = list(payload["region_size_m"])
    cfg_path.write_text(json.dumps(payload))

    cfg = runs.load_run(folder).config
    assert cfg.cost_air_lateral_per_m == 3.0                          # the archived weight, preserved
    assert cfg.cost_altitude_change_per_m == 4.0
    # ... which means the per-second knobs were reconstructed, not defaulted
    assert cfg.cost_air_lateral_per_s == 3.0 * cfg.nominal_speed_mps
    assert cfg.cost_altitude_change_per_s == 4.0 * cfg.climb_rate_mps


def test_load_run_replay_payload_matches(tmp_path):
    from freespace_sim import viz_html

    res = _small()
    folder = runs.save_run(res, root=tmp_path, label="rt")
    loaded = runs.load_run(folder)
    p0, p1 = viz_html._payload(res), viz_html._payload(loaded)
    # the replay encodes quantised ints, so a save/load round-trip must reproduce the scene EXACTLY —
    # a stronger claim than the old count-only check, and it also pins the box-rebuild decision
    assert p0 == p1


def test_index_parquet_appends(tmp_path):
    runs.save_run(_small(), root=tmp_path, label="a")
    runs.save_run(_small(), root=tmp_path, label="b")
    idx = pd.read_parquet(tmp_path / "index.parquet")
    assert len(idx) == 2
    assert {"path", "planner", "verified", "mean_total_delay_s"} <= set(idx.columns)
    # every row is stamped with the metric definition it was written under, so an appended index can
    # never silently average rows whose airspace_utilization/steady_* meanings differ (see compare.py)
    assert (idx["metrics_version"] == metrics.METRICS_VERSION).all()


def test_index_records_scenario_tag_demand_for_cross_run_filter(tmp_path):
    runs.save_run(_small(), root=tmp_path, label="sweepX", scenario="metro_2uss", demand="uniform")
    runs.save_run(_small(), root=tmp_path, label="sweepX", scenario="metro_2uss", demand="uniform")
    runs.save_run(_small(), root=tmp_path, label="other", scenario="metro_uniform", demand="uniform")
    idx = runs.load_index(tmp_path)
    assert {"scenario", "tag", "demand", "n_uss", "horizon_s", "region_w", "region_h"} <= set(idx.columns)
    # the tag is the join key a cross-run readout filters on
    assert len(idx[idx["tag"] == "sweepX"]) == 2
    assert set(idx[idx["tag"] == "sweepX"]["scenario"]) == {"metro_2uss"}


def test_load_index_empty_when_missing(tmp_path):
    assert runs.load_index(tmp_path).empty


def test_compare_keeps_historical_wall_times_out_of_search_average(tmp_path, monkeypatch):
    """Rows saved before search timing contribute only to the inclusive wall-time average."""
    import sys

    from experiments.readouts import compare

    path = tmp_path / "index.parquet"
    pd.DataFrame([{"planner": "astar", "wall_seconds": 90.0}]).to_parquet(path, index=False)
    row = pd.DataFrame([{"planner": "astar", "wall_seconds": 10.0, "search_s": 3.0}])
    runs._append_index(row, tmp_path)
    csv = tmp_path / "compare.csv"
    monkeypatch.setattr(sys, "argv", ["compare", "--root", str(tmp_path), "--csv", str(csv)])
    compare.main()
    result = pd.read_csv(csv).iloc[0]
    assert result["n_runs"] == 2 and result["n_search_timed"] == 1
    assert result["search_s"] == 3.0 and result["wall_seconds"] == 50.0


def test_denied_flight_captured_without_volumes(tmp_path):
    # a fully-walled straight flight is denied; the capture must record it (no volumes) and reload it
    led = ReservationLedger(SimConfig())
    led.commit(99, [Volume4D(box_from_segment(vec(1000, -300, 150), vec(1000, 300, 150), 40, 400),
                             0.0, 1e6)])
    denied = get_planner("straight").plan(
        FlightRequest(7, vec(0, 0, 0), vec(2000, 0, 0), 0.0), led, SimConfig())
    assert not denied.accepted
    # hand-assemble a result with the denied intent and round-trip it
    from freespace_sim.sim import SimResult

    res = SimResult(config=SimConfig(region_size_m=(2200.0, 2200.0)),
                    intents=[denied], ledger=led, verified=True)
    folder = runs.save_run(res, root=tmp_path, label="den")
    loaded = runs.load_run(folder)
    assert len(loaded.denied) == 1 and loaded.denied[0].volumes is None


def test_solver_diagnostics_reach_the_run_folder_and_the_index(tmp_path):
    """A truncated whole-schedule solve is indistinguishable from a converged one on disk.

    Both file a complete, feasible accepted set, so `intents` cannot tell them apart and
    neither can any metric derived from them. `planner_stats.json` is the only record of
    which one happened, and the two index columns are what let a sweep ask the question
    without opening every folder.
    """

    import json

    from freespace_sim.sim import SimResult

    led = ReservationLedger(SimConfig())
    accepted = get_planner("straight").plan(
        FlightRequest(1, vec(0, 0, 0), vec(2000, 0, 0), 0.0), led, SimConfig())
    stats = {
        "termination_reason": "time_limit", "iterations": 1,
        "lp_gap_cost": 0.965, "search_exhausted_flight_ids": (7, 9),
        # A solve that never reached the master reports infinite bounds, and json.dumps
        # would write a bare `Infinity` -- which jq reads back as 1.8e308, i.e. a
        # plausible finite bound where there was none.
        "lp_gap": float("inf"), "cost_lower_bound": float("-inf"),
    }
    res = SimResult(config=SimConfig(region_size_m=(2200.0, 2200.0)), intents=[accepted],
                    ledger=led, verified=True, planner_stats=stats)

    folder = runs.save_run(res, root=tmp_path, label="cg", write_replay=False)

    persisted = json.loads((folder / "planner_stats.json").read_text())
    assert persisted["termination_reason"] == "time_limit"
    assert persisted["iterations"] == 1
    assert persisted["lp_gap_cost"] == 0.965
    assert persisted["lp_gap"] is None and persisted["cost_lower_bound"] is None
    assert "Infinity" not in (folder / "planner_stats.json").read_text()

    index = pd.read_parquet(tmp_path / "index.parquet")
    assert index["planner_termination"].tolist() == ["time_limit"]
    assert index["planner_iterations"].tolist() == [1]


def test_a_per_flight_run_writes_no_planner_stats(tmp_path):
    """Per-flight planners have no solve to describe; the file must simply be absent."""

    from freespace_sim.sim import SimResult

    led = ReservationLedger(SimConfig())
    accepted = get_planner("straight").plan(
        FlightRequest(1, vec(0, 0, 0), vec(2000, 0, 0), 0.0), led, SimConfig())
    res = SimResult(config=SimConfig(region_size_m=(2200.0, 2200.0)), intents=[accepted],
                    ledger=led, verified=True)

    folder = runs.save_run(res, root=tmp_path, label="astar", write_replay=False)

    assert not (folder / "planner_stats.json").exists()
    index = pd.read_parquet(tmp_path / "index.parquet")
    assert index["planner_termination"].isna().all()

def test_scenario_parquet_round_trips_the_itinerary(tmp_path):
    """A round trip is a property of one request, not a link between two rows. Unpersisted, a
    reloaded run is a one-way delivery whose return vanished — invisibly, since `dest` is the
    customer either way."""
    from freespace_sim.demand import HubRadiusDemand
    from freespace_sim.sim import run as sim_run

    cfg = SimConfig(region_size_m=(9000.0, 9000.0), horizon_s=1800.0, demand_duration_s=120.0,
                    planner="astar_shortcut")
    model = HubRadiusDemand(n_hubs_per_uss={"a": 3}, lam_per_uss={"a": 600.0}, radius_m=2000.0,
                            pads_per_hub=2, terminal_radius_m=120.0, return_flights=True,
                            turnaround_s=90.0)
    res = sim_run(cfg, demand=model)
    folder = runs.save_run(res, root=tmp_path, label="itinerary", experiment="unit", wall_seconds=0.1)

    sdf = pd.read_parquet(folder / "scenario.parquet")
    assert {"return_to_origin", "turnaround_s"} <= set(sdf.columns)
    original = {i.request.flight_id: (i.request.return_to_origin, i.request.turnaround_s)
                for i in res.intents}
    assert any(rt for rt, _ in original.values())              # the fixture really flies round trips

    back = {i.request.flight_id: (i.request.return_to_origin, i.request.turnaround_s)
            for i in runs.load_run(folder).intents}
    assert back == original
    assert all(isinstance(rt, bool) for rt, _ in back.values())   # not numpy.bool_ out of parquet

    # A run archived before the columns existed loads as one-way, which is what it was: its return
    # was a separate flight with its own row.
    legacy = sdf.drop(columns=["return_to_origin", "turnaround_s"])
    legacy.to_parquet(folder / "scenario.parquet")
    assert all(not i.request.return_to_origin for i in runs.load_run(folder).intents)


def test_run_folders_of_different_lead_arms_do_not_collide(tmp_path):
    """Arms share a byte-identical SimConfig and differ only in DemandSpec, so hashing the config
    alone would collide. Under one --tag their folders would then differ only by a
    second-granularity timestamp, and same-second finishers would merge into one."""
    from freespace_sim.scenarios import SCENARIOS

    base = "density_faa_wing_zipline_amazon"
    arms = ["azlead08m", "azlead15m", "azlead30m", "wzlead15m", "wzlead30m"]
    hashes = {a: runs._config_hash(SCENARIOS[f"{base}_{a}"].config(),
                                   SCENARIOS[f"{base}_{a}"].to_json_dict()) for a in arms}
    assert len(set(hashes.values())) == len(arms), hashes

    # the same recipe under a different registry NAME still separates — two folders, not one merged
    pivot = [f"{base}_azlead30m", f"{base}_wzlead08m"]
    assert SCENARIOS[pivot[0]].demand == SCENARIOS[pivot[1]].demand      # genuinely the same world
    assert (runs._config_hash(SCENARIOS[pivot[0]].config(), SCENARIOS[pivot[0]].to_json_dict())
            != runs._config_hash(SCENARIOS[pivot[1]].config(), SCENARIOS[pivot[1]].to_json_dict()))


def test_run_folder_name_carries_the_seed(tmp_path):
    for seed in (0, 1, 2):
        res = run(SimConfig(planner="straight", horizon_s=600.0, region_size_m=(2200.0, 2200.0),
                            seed=seed),
                  requests=[FlightRequest(1, vec(0, 0, 0), vec(2000, 0, 0), 0.0)])
        folder = runs.save_run(res, root=tmp_path, label="sweep", wall_seconds=0.1)
        assert f"_s{seed}_" in folder.name, folder.name


def test_colliding_run_folders_are_suffixed_not_merged(tmp_path, caplog):
    # Identical config + label + second ⇒ the same base name. Merging would interleave two runs'
    # parquet into one directory; losing a finished run to a raise would be worse. Suffix instead.
    a = runs.save_run(_small(), root=tmp_path, label="dup", wall_seconds=0.1)
    with caplog.at_level("WARNING"):
        b = runs.save_run(_small(), root=tmp_path, label="dup", wall_seconds=0.1)
    if a.name == b.name.rsplit("__", 1)[0]:            # same second ⇒ the collision path ran
        assert b.name.endswith("__2")
        assert any("already exists" in r.message for r in caplog.records)
    assert a != b
    for f in (a, b):                                   # both runs are complete and independent
        assert (f / "summary.json").stat().st_size > 0
        assert len(pd.read_parquet(f / "flights.parquet")) == len(_small().intents)


# --- index durability: the append is a read-modify-write, so a row can be lost ------------------

def test_every_run_keeps_its_own_copy_of_its_index_row(tmp_path):
    folder = runs.save_run(_small(), root=tmp_path, label="solo", scenario="metro_2uss")
    row = pd.read_parquet(folder / runs.INDEX_ROW_FILENAME)
    idx = runs.load_index(tmp_path)
    assert len(row) == 1
    # identical to what landed in the shared index — this is what makes a rebuild lossless
    pd.testing.assert_frame_equal(row, idx.reset_index(drop=True))


def test_rebuild_index_restores_a_row_a_concurrent_writer_dropped(tmp_path):
    """The lost update exactly: two array tasks read the same base and the second rewrite wins.
    Nothing raises and no artifact is missing — the sweep is just silently one run short in every
    readout, which is why this has to be recoverable rather than merely detected."""
    a = runs.save_run(_small(), root=tmp_path, label="arm_a", scenario="s")
    stale = pd.read_parquet(tmp_path / "index.parquet")          # a's row, as a racing task saw it
    b = runs.save_run(_small(), root=tmp_path, label="arm_b", scenario="s")
    lost = pd.concat([stale.iloc[0:0], pd.read_parquet(b / runs.INDEX_ROW_FILENAME)], ignore_index=True)
    lost.to_parquet(tmp_path / "index.parquet", index=False)     # ...b's rewrite clobbers a's row
    assert len(runs.load_index(tmp_path)) == 1

    out = runs.rebuild_index(tmp_path)
    assert set(out["path"]) == {str(a), str(b)}
    assert len(runs.load_index(tmp_path)) == 2
    assert runs.rebuild_index(tmp_path).equals(out)              # idempotent


def test_rebuild_index_keeps_rows_it_cannot_find_a_folder_for(tmp_path):
    # Runs archived before index_row.parquet existed (or whose folder has since been moved away) are
    # only in the shared file. A rebuild must not quietly delete them to "restore" the index.
    runs.save_run(_small(), root=tmp_path, label="current", scenario="s")
    idx = runs.load_index(tmp_path)
    legacy = idx.copy()
    legacy["path"] = str(tmp_path / "2020-01-01T00-00-00_archived_s0_deadbeef")
    pd.concat([legacy, idx], ignore_index=True).to_parquet(tmp_path / "index.parquet", index=False)

    out = runs.rebuild_index(tmp_path)
    assert len(out) == 2
    assert any("archived" in p for p in out["path"])


def test_save_run_survives_a_corrupt_index_and_rebuilds_it(tmp_path, caplog):
    """A truncated index.parquet (torn write from a killed job) used to fail every LATER run at its
    final step, reporting hours of finished solve as a failed run. The append must instead sideline
    the corrupt file, rebuild from the per-run rows, and let the run exit clean."""
    a = runs.save_run(_small(), root=tmp_path, label="before", scenario="s")
    (tmp_path / "index.parquet").write_bytes(b"PAR1\x00truncated")
    with caplog.at_level("WARNING"):
        b = runs.save_run(_small(), root=tmp_path, label="after", scenario="s")

    assert (b / "summary.json").stat().st_size > 0               # the run itself completed
    idx = runs.load_index(tmp_path)                              # the index reads again...
    assert set(idx["path"]) == {str(a), str(b)}                  # ...with BOTH rows restored
    assert list(tmp_path.glob("index.parquet.corrupt-*"))        # bytes kept for manual salvage
    assert any("unreadable" in r.message for r in caplog.records)


def test_rebuild_index_sidelines_a_corrupt_index_instead_of_dying_on_it(tmp_path):
    # The repair tool is what the corrupt-index warning tells people to run, so it cannot itself
    # require the index it is repairing to be readable.
    a = runs.save_run(_small(), root=tmp_path, label="x", scenario="s")
    (tmp_path / "index.parquet").write_bytes(b"\x00garbage")

    out = runs.rebuild_index(tmp_path)
    assert set(out["path"]) == {str(a)}
    assert set(runs.load_index(tmp_path)["path"]) == {str(a)}
    assert list(tmp_path.glob("index.parquet.corrupt-*"))


def test_a_failed_own_index_row_write_still_raises(tmp_path, monkeypatch, caplog):
    """The guard above covers the SHARED index only. The folder's own row is what `rebuild_index`
    rebuilds from, so swallowing its failure would drop the run from every readout with a warning
    claiming the opposite — and a folder refusing a write this late impugns the artifacts above it."""
    real = pd.DataFrame.to_parquet

    def refuse_the_row(self, path, *a, **kw):              # a disk that fills mid-run
        if str(path).endswith(runs.INDEX_ROW_FILENAME):
            raise OSError(28, "No space left on device")
        return real(self, path, *a, **kw)

    monkeypatch.setattr(pd.DataFrame, "to_parquet", refuse_the_row)
    with caplog.at_level("WARNING"), pytest.raises(OSError):
        runs.save_run(_small(), root=tmp_path, label="doomed", scenario="s")
    assert not any("keeps its own index_row.parquet" in r.message for r in caplog.records)


def test_a_second_sideline_in_the_same_second_keeps_the_first_quarantine(tmp_path):
    # Sidelining is a rename, which replaces its target silently. Two corruptions inside one second
    # (the Slurm-array case the run-folder claim loop exists for) must not erase the earlier bytes:
    # rows of runs archived before index_row.parquet existed live ONLY there.
    runs.save_run(_small(), root=tmp_path, label="x", scenario="s")
    for bytes_ in (b"PAR1\x00first", b"PAR1\x00second"):
        (tmp_path / "index.parquet").write_bytes(bytes_)
        runs.rebuild_index(tmp_path)

    quarantined = sorted(p.read_bytes() for p in tmp_path.glob("index.parquet.corrupt-*"))
    assert quarantined == [b"PAR1\x00first", b"PAR1\x00second"]
