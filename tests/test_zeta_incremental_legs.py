"""Persistent leg storage must reuse physical directions across independent preparations."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path
import shutil
import sqlite3

import pytest

from freespace_sim.planner.colgen.network import RowIndex
from freespace_sim.planner.colgen.zeta import ZetaGraph, ZetaOptions
from freespace_sim.planner.zeta import offline_legs
from freespace_sim.planner.zeta.leg_cache import get_footprint, get_leg
from .test_zeta_search import _cfg, _graph


def _line(stop: int, forward: bool, altitude: float = 100.0) -> ZetaGraph:
    """Create a small collinear corridor with one-way or two-way adjacent hops."""
    cfg = _cfg(flight_levels_m=(altitude,))
    fg, _ = _graph(cfg, dest=(stop, 0))
    fg = replace(fg, corridor_cells=frozenset((q, 0) for q in range(stop + 1)))
    return ZetaGraph(
        fg, cfg, RowIndex(), ZetaOptions(connection_mode="hex12", forward_cruise=forward)
    )


def _fill(graph: ZetaGraph, store: Path) -> tuple[Path, dict[str, int]]:
    """Start each preparation with only the current graph's offset ordering and cohort."""
    builder = offline_legs.LegBuilder(store)
    builder.add_graph(graph)
    return builder.ensure(store)


def test_incremental_legs_across_cohorts_and_directions(tmp_path: Path, monkeypatch) -> None:
    """Overlapping cohorts build only their missing directions and leave open readers usable."""
    first, second = _line(2, True), _line(3, False)
    root, counts = _fill(first, tmp_path)
    assert root.is_absolute() and counts == {"hits": 0, "misses": 2}
    assert _fill(_line(2, True, altitude=100), tmp_path) == (root, {"hits": 2, "misses": 0})
    previous = offline_legs.attach_legs(first, root)
    assert previous.get((0, 0), (1, 0)) is not None

    calls = []

    def record(start, end, cfg):
        """Fail fast if a previously prepared forward leg is recomputed."""
        assert (start, end) not in [(first.point((q, 0)), first.point((q + 1, 0))) for q in (0, 1)]
        calls.append((start, end))
        return get_leg(start, end, cfg)

    monkeypatch.setattr(offline_legs, "get_leg", record)
    new_root, counts = _fill(second, tmp_path)
    assert root == new_root and counts == {"hits": 2, "misses": 4}
    assert len(calls) == 4
    assert _fill(second, tmp_path) == (root, {"hits": 6, "misses": 0}) and len(calls) == 4

    current = offline_legs.attach_legs(second, root)
    edges = [(s, t) for s in sorted(second.cells) for t in second.neighbors(s)]
    # Populate each read connection on this thread before asking another thread to use it.
    assert current.get(*edges[0]) is not None
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert pool.submit(previous.get, (1, 0), (2, 0)).result() is not None
        payloads = list(pool.map(current.get, *zip(*edges)))
    for (s, t), payload in zip(edges, payloads, strict=True):
        parts = get_leg(second.point(s), second.point(t), second.cfg)
        assert payload == (parts, tuple(tuple(get_footprint(p.shape, second.cfg)) for p in parts))

    higher = _line(2, True, altitude=110.0)
    other_root, counts = _fill(higher, tmp_path)
    assert root != other_root and counts == {"hits": 0, "misses": 2}
    with pytest.raises(ValueError, match="geometry settings"):
        offline_legs.attach_legs(higher, root)


def test_incremental_legs_repair_and_retry(tmp_path: Path, monkeypatch) -> None:
    """A misplaced record fails its physical checksum and an interrupted repair can be retried."""
    graph = _line(2, False)
    root, counts = _fill(graph, tmp_path)
    assert counts == {"hits": 0, "misses": 4}
    (shard,) = (root / "legs").glob("*.sqlite")
    copy = tmp_path / "damaged.sqlite"
    shutil.copyfile(shard, copy)
    with closing(sqlite3.connect(copy)) as db:
        db.execute(
            "UPDATE edges SET data=(SELECT data FROM edges WHERE q=1 AND dq=-1) WHERE q=0 AND dq=1"
        )
        db.commit()
    copy.replace(shard)
    reader = offline_legs.attach_legs(graph, root)
    assert reader.get((0, 0), (1, 0)) is None and reader.get((1, 0), (0, 0)) is not None

    def interrupt(*args):
        """Simulate a failed preparation after the checksum mismatch is discovered."""
        raise RuntimeError("interrupted")

    with monkeypatch.context() as paused:
        paused.setattr(offline_legs, "get_leg", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            _fill(graph, tmp_path)
    assert _fill(graph, tmp_path) == (root, {"hits": 3, "misses": 1})
    assert offline_legs.attach_legs(graph, root).get((0, 0), (1, 0)) is not None
