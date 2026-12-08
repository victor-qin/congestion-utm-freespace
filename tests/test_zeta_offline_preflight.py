"""Exercise selective publication and reuse through the pre-solve preparation entry point."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path

import pytest

from experiments import prepare_offline_flights as offline
from freespace_sim.planner.colgen.zeta import ZetaOptions
from freespace_sim.types import Terminal
from .test_zeta_search import _cfg, _graph, _point


def test_concurrent_preparation_and_changed_cohort(tmp_path: Path) -> None:
    """Share cold work across runs and reuse only matching geometry after demand changes."""
    cfg = _cfg()
    fg, params = _graph(cfg, dest=(2, 0), overrun=1)
    store = tmp_path / "cache"
    opts = ZetaOptions(hub_distance=True, connection_mode="hex12")

    def run(requests: list, store_or_view: Path = store, workers: int = 1) -> tuple[Path, dict]:
        """Build distance records for the supplied cohort."""
        return offline.ensure_prepared(
            store_or_view, requests, cfg, (), params, opts, workers=workers
        )

    first = fg.request
    later = replace(first, flight_id=99, t_request=100.0, t_departure=200.0)
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(run, [[first, first], [later]]))
    (view, a), (other, b) = results
    assert view == other
    assert sorted((a["distance"]["misses"], b["distance"]["misses"])) == [0, 1]
    assert sorted((a["distance"]["hits"], b["distance"]["hits"])) == [0, 1]
    assert a["legs"] == a["arrival"] == {"hits": 0, "misses": 0}

    changed = replace(first, flight_id=71, dest=_point((0, 3), cfg))
    expanded_view, summary = run([later, changed], view, workers=2)
    assert expanded_view.parent == view.parent and expanded_view != view
    assert summary["distance"] == {"hits": 1, "misses": 1}
    assert len(json.loads((view / "manifest.json").read_bytes())["distance"]) == 1
    assert run([first], expanded_view)[0] == view


def test_interrupted_preparation_and_corrupt_record(tmp_path: Path, monkeypatch) -> None:
    """Resume completed work after interruption, then selectively repair a damaged payload."""
    cfg = _cfg()
    fg, params = _graph(cfg, dest=(2, 0), overrun=1)
    opts = ZetaOptions(hub_distance=True, completion_bounds=("arrival",), arrival_snap_s=1.0)

    def run(options: ZetaOptions = opts) -> tuple[Path, dict]:
        """Use the same store and selected request through every invocation."""
        return offline.ensure_prepared(tmp_path, [fg.request], cfg, (), params, options, workers=1)

    def interrupted(*args):
        """Interrupt the attempt after its independently reusable distance table is complete."""
        raise RuntimeError("interrupted")

    arrival_builder = "freespace_sim.planner.zeta.offline_arrival.build_template"
    with monkeypatch.context() as patch:
        patch.setattr(arrival_builder, interrupted)
        with pytest.raises(RuntimeError, match="interrupted"):
            run()
    with monkeypatch.context() as patch:
        patch.setattr(offline, "reverse_distances", interrupted)
        view, resumed = run()
        assert resumed["distance"] == {"hits": 1, "misses": 0}
        assert resumed["arrival"] == {"hits": 0, "misses": 1}
        changed_view, changed = run(replace(opts, speed_fraction=0.15))
        assert changed_view != view
        assert changed["distance"] == resumed["distance"]
        assert changed["arrival"] == {"hits": 0, "misses": 1}

    manifest = json.loads((view / "manifest.json").read_bytes())
    record = next(iter(manifest["distance"].values()))
    path = view / manifest["records_dir"] / record["file"]
    original = path.read_bytes()
    path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with monkeypatch.context() as patch:
        patch.setattr(arrival_builder, interrupted)
        repaired_view, repaired = run()
        assert repaired_view == view and path.read_bytes() == original
        assert repaired["distance"] == {"hits": 0, "misses": 1}
        assert repaired["arrival"] == {"hits": 1, "misses": 0}


def test_opaque_terminal_skips_only_arrival(tmp_path: Path) -> None:
    """Prepare usable distances even if the terminal's row identity cannot be persisted."""
    cfg = _cfg()
    fg, params = _graph(cfg, dest=(6, 0), overrun=1)
    request = replace(fg.request, dest_terminal=Terminal(object(), radius=80.0))
    options = ZetaOptions(hub_distance=True, completion_bounds=("arrival",))
    view, metrics = offline.ensure_prepared(
        tmp_path, [request], cfg, (), params, options, workers=1
    )
    manifest = json.loads((view / "manifest.json").read_bytes())
    assert metrics["unsupported_arrival_key_flights"] == [request.flight_id]
    assert not manifest["arrival"] and len(manifest["distance"]) == 1
