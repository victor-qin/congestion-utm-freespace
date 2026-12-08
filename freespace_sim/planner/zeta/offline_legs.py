"""Immutable, cohort-shared storage of exact directed legs and their unpriced footprints."""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import multiprocessing
from pathlib import Path
import shutil
import sqlite3
from struct import Struct, error as StructError
import tempfile
import time
from typing import TYPE_CHECKING
from zlib import crc32

from ...config import SimConfig
from ...geometry import BoxSpec
from .. import hexgrid
from .leg_cache import LegPart, get_footprint, get_leg

if TYPE_CHECKING:
    from .search import ZetaGraph

Cell = tuple[int, int]
Spaces = tuple[tuple[int, int, int], ...]
Payload = tuple[tuple[LegPart, ...], tuple[Spaces, ...]]
_PART = Struct("<23dI")
_CELL = Struct("<iii")
_DIRECTED_LEG = Struct("<4q")
_CHECKSUM = Struct("<I")
_SHARDS = 24


def _identity(cfg: SimConfig, altitude: float) -> list:
    """Identify the lattice, cruise band, box geometry and spatial row conversion."""
    return [
        cfg.dt_s,
        cfg.nominal_speed_mps,
        cfg.corridor_segment_len_m,
        cfg.corridor_width_m,
        cfg.corridor_height_m,
        list(cfg.flight_levels_m),
        altitude,
    ]


def _shard(q: int, r: int) -> int:
    """Keep spatially adjacent sources together for footprint and disk locality."""
    return ((q // 16) * 7 + r // 32) % _SHARDS


def _encode(parts: tuple[LegPart, ...], cfg: SimConfig, key_crc: int) -> bytes:
    """Write original binary64 values and authoritative footprint iteration order."""
    raw = bytearray()
    for p in parts:
        cells = get_footprint(p.shape, cfg)
        raw.extend(
            _PART.pack(
                *p.start,
                *p.end,
                *p.shape.center,
                *p.shape.rot,
                *p.shape.extents,
                p.duration,
                p.length,
                len(cells),
            )
        )
        for cell in cells:
            raw.extend(_CELL.pack(*cell))
    return _CHECKSUM.pack(crc32(raw, key_crc)) + raw


def _decode(raw: bytes, key_crc: int) -> Payload:
    """Restore leg fields and the exact ordered sequence of capacity cell keys."""
    parts, footprints = [], []
    if _CHECKSUM.unpack_from(raw)[0] != crc32(memoryview(raw)[_CHECKSUM.size :], key_crc):
        raise ValueError("corrupt offline leg")
    offset = _CHECKSUM.size
    while offset < len(raw):
        fields = _PART.unpack_from(raw, offset)
        offset += _PART.size
        stop = offset + fields[-1] * _CELL.size
        if stop > len(raw):
            raise ValueError("incomplete offline footprint")
        footprints.append(tuple(_CELL.iter_unpack(memoryview(raw)[offset:stop])))
        parts.append(
            LegPart(
                fields[:3],
                fields[3:6],
                BoxSpec(fields[6:9], fields[9:18], fields[18:21]),
                fields[21],
                fields[22],
            )
        )
        offset = stop
    if not parts:
        raise ValueError("empty offline leg")
    return tuple(parts), tuple(footprints)


def _build_shard(job: tuple) -> dict[str, int]:
    """Construct an independent SQLite shard using the simulator's exact geometry."""
    directory, number, sources, offsets, cfg, altitude = job
    radius = hexgrid.circumradius(cfg)
    grid_crc = crc32(json.dumps(_identity(cfg, altitude)).encode())

    @lru_cache(maxsize=8192)
    def point(q: int, r: int) -> tuple[float, float, float]:
        """Return the same spatial point as ZetaGraph.point."""
        x, y = hexgrid.hex_center(q, r, radius)
        return float(x), float(y), altitude

    path = Path(directory) / f"edges-{number:02}.sqlite"
    db = sqlite3.connect(path)
    counts = Counter()
    try:
        # The entire staging directory is unpublished until every shard finishes.
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("PRAGMA synchronous=OFF")
        db.execute(
            "CREATE TABLE edges(q INTEGER,r INTEGER,dir INTEGER,data BLOB,"
            "PRIMARY KEY(q,r,dir)) WITHOUT ROWID"
        )
        for q, r, mask in sorted(sources):
            rows = []
            while mask:
                bit = mask & -mask
                mask -= bit
                idx = bit.bit_length() - 1
                dq, dr = offsets[idx]
                parts = get_leg(point(q, r), point(q + dq, r + dr), cfg)
                key_crc = crc32(_DIRECTED_LEG.pack(q, r, dq, dr), grid_crc)
                rows.append((q, r, idx, _encode(parts, cfg, key_crc)))
                counts["directed_legs"] += 1
                counts["subparts"] += len(parts)
            db.executemany("INSERT INTO edges VALUES (?,?,?,?)", rows)
        db.commit()
    finally:
        db.close()
    counts["disk_bytes"] = path.stat().st_size
    return dict(counts)


class LegBuilder:
    """Collect the exact union of per-flight directed graph edges.

    Attributes
    ------------
    - masks (dict): compact direction mask per absolute axial source cell.
    - unique_edges (int): number of physical legs seen across collected graphs.
    """

    def __init__(self, cache_root: Path) -> None:
        """Prepare an empty builder; finish publishes one complete legs directory."""
        self.root = Path(cache_root)
        self.masks: dict[Cell, int] = {}
        self.index: dict[Cell, int] = {}
        self.cfg = None
        self.identity: list | None = None
        self.unique_edges = 0
        self.edge_references = 0
        self.graphs = 0

    def add_graph(self, graph: ZetaGraph) -> None:
        """Collect admitted cells/offsets without retaining a reference to the graph."""
        signature = _identity(graph.cfg, graph.fg.levels[0])
        if self.identity is None:
            self.cfg, self.identity = graph.cfg, signature
        elif self.identity != signature:
            raise ValueError(
                "one geometry cache requires a common grid, altitude and configuration"
            )
        offsets = [
            (dq, dr, 1 << self.index.setdefault((dq, dr), len(self.index)))
            for dq, dr in graph._offsets
        ]
        cells = graph.cells
        for q, r in cells:
            mask = 0
            for dq, dr, bit in offsets:
                if (q + dq, r + dr) in cells:
                    mask |= bit
            previous = self.masks.get((q, r), 0)
            self.masks[q, r] = previous | mask
            self.unique_edges += (mask & ~previous).bit_count()
            self.edge_references += mask.bit_count()
        self.graphs += 1

    def finish(self, workers: int = 1) -> dict:
        """Build and publish all shared leg shards.

        Parameters
        ------------
        - workers (int): maximum parallel processes within the caller's compute allocation.

        Return
        --------
        - output (dict): counts of edges, subparts, bytes and elapsed construction time.
        """
        if not self.graphs or workers < 1:
            raise ValueError("need graphs and at least one worker")
        started = time.perf_counter()
        self.root.mkdir(parents=True, exist_ok=True)
        destination = self.root / "legs"
        if destination.exists():
            raise FileExistsError(destination)
        staging = Path(tempfile.mkdtemp(prefix=".legs-", dir=self.root))
        offsets = sorted(self.index, key=self.index.get)
        groups = defaultdict(list)
        for (q, r), mask in self.masks.items():
            if mask:
                groups[_shard(q, r)].append((q, r, mask))
        jobs = [
            (staging, number, sources, offsets, self.cfg, self.identity[-1])
            for number, sources in sorted(groups.items(), key=lambda item: -len(item[1]))
        ]
        try:
            if workers == 1:
                results = list(map(_build_shard, jobs))
            else:
                with ProcessPoolExecutor(
                    workers, mp_context=multiprocessing.get_context("spawn")
                ) as pool:
                    results = list(pool.map(_build_shard, jobs))
            totals = sum(map(Counter, results), Counter())
            if totals["directed_legs"] != self.unique_edges:
                raise RuntimeError("offline leg build lost edges")
            manifest = dict(
                version=1,
                identity=self.identity,
                offsets=offsets,
                shards=sorted(groups),
                graphs=self.graphs,
                edge_references=self.edge_references,
                build_s=time.perf_counter() - started,
                **totals,
            )
            (staging / "manifest.json").write_text(json.dumps(manifest, separators=(",", ":")))
            staging.rename(destination)
            return manifest
        finally:
            if staging.exists():
                shutil.rmtree(staging)


class LegReader:
    """Read complete, exact leg records through bounded local memoization.

    Attributes
    ------------
    - index (dict): maps directed offsets to their stored identifiers.
    - connections (dict): read-only SQLite connections for opened shards.
    """

    def __init__(self, directory: Path) -> None:
        """Open the manifest; SQLite connections are acquired per shard on first use."""
        self.directory = directory
        manifest = json.loads((directory / "manifest.json").read_bytes())
        if manifest["version"] != 1:
            raise ValueError("unsupported offline leg format")
        self.identity = manifest["identity"]
        self.grid_crc = crc32(json.dumps(self.identity).encode())
        self.index = {tuple(offset): idx for idx, offset in enumerate(manifest["offsets"])}
        self.shards = set(manifest["shards"])
        self.connections: dict[int, sqlite3.Connection] = {}
        self.decoded = lru_cache(maxsize=4096)(self._read)

    def _read(self, source: Cell, target: Cell) -> Payload | None:
        """Read one exact directed leg on a miss in the bounded decoded-value cache."""
        q, r = source
        dq, dr = target[0] - q, target[1] - r
        idx = self.index.get((dq, dr))
        number = _shard(q, r)
        if idx is None or number not in self.shards:
            return None
        if number not in self.connections:
            path = self.directory / f"edges-{number:02}.sqlite"
            self.connections[number] = sqlite3.connect(
                path.as_uri() + "?mode=ro&immutable=1", uri=True
            )
        record = (
            self.connections[number]
            .execute("SELECT data FROM edges WHERE q=? AND r=? AND dir=?", (q, r, idx))
            .fetchone()
        )
        if record is None:
            return None
        key_crc = crc32(_DIRECTED_LEG.pack(q, r, dq, dr), self.grid_crc)
        return _decode(record[0], key_crc)

    def get(self, source: Cell, target: Cell) -> Payload | None:
        """Return geometry for an intact record, allowing ordinary fallback on a miss."""
        try:
            return self.decoded(source, target)
        except (OSError, TypeError, sqlite3.Error, ValueError, StructError):
            return None


@lru_cache(maxsize=2)
def _reader(directory: Path) -> LegReader:
    """Share one reader per immutable generation between flights in a process."""
    return LegReader(directory)


def attach_legs(graph: ZetaGraph, cache_root: Path) -> LegReader:
    """Attach reusable spatial records to the flight while preserving its feasibility tests.

    Parameters
    ------------
    - graph (ZetaGraph): authoritative flight graph, lanes and wall constraints.
    - cache_root (Path): root containing the immutable legs directory.

    Return
    --------
    - output (LegReader): process-local bounded reader.
    """
    reader = _reader((Path(cache_root) / "legs").resolve())
    if reader.identity != _identity(graph.cfg, graph.fg.levels[0]):
        raise ValueError("offline leg geometry settings do not match the search graph")
    graph._offline_leg_reader = reader
    return reader
