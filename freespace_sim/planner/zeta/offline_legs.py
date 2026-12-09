"""Immutable, cohort-shared storage of exact directed legs and their unpriced footprints."""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from functools import lru_cache
import hashlib
import json
import multiprocessing
from pathlib import Path
import shutil
import sqlite3
from struct import Struct, error as StructError
import tempfile
from threading import Lock
import time
from typing import TYPE_CHECKING
from uuid import uuid4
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


def leg_identity(cfg: SimConfig, altitude: float) -> list:
    """Identify the lattice, cruise band, box geometry and spatial row conversion."""
    return [
        float(cfg.dt_s),
        float(cfg.nominal_speed_mps),
        float(cfg.corridor_segment_len_m),
        float(cfg.corridor_width_m),
        float(cfg.corridor_height_m),
        list(map(float, cfg.flight_levels_m)),
        float(altitude),
    ]


def _shard(q: int, r: int) -> int:
    """Keep spatially adjacent sources together for footprint and disk locality."""
    return ((q // 16) * 7 + r // 32) % _SHARDS


def leg_store_path(namespace: Path, identity: list) -> Path:
    """Locate the shared directed-leg shards for one grid and cruise altitude."""
    return namespace / hashlib.sha256(json.dumps(identity).encode()).hexdigest()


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


def _intact(raw: bytes, key_crc: int) -> bool:
    """Check that the nonempty record still belongs to this grid and physical direction."""
    return (
        isinstance(raw, bytes)
        and len(raw) >= _CHECKSUM.size + _PART.size
        and _CHECKSUM.unpack_from(raw)[0] == crc32(memoryview(raw)[_CHECKSUM.size :], key_crc)
    )


def _decode(raw: bytes, key_crc: int) -> Payload:
    """Restore leg fields and the exact ordered sequence of capacity cell keys."""
    parts, footprints = [], []
    if not _intact(raw, key_crc):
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


def _missing_sources(
    previous: Path, sources: list[tuple[int, int, int]], offsets: list[Cell], grid_crc: int
) -> list[tuple[int, int, int]]:
    """Find the requested edges absent from the previous immutable shard.

    Parameters
    ------------
    - previous (Path): published SQLite shard for the same grid and altitude.
    - sources (list): axial sources and requested direction masks for this build.
    - offsets (list): physical offsets in this build's mask order.
    - grid_crc (int): checksum seed for the exact spatial settings.

    Return
    --------
    - output (list): sources with at least one missing or damaged requested edge.
    """
    bits = {direction: 1 << i for i, direction in enumerate(offsets)}
    missing = []
    with closing(sqlite3.connect(previous.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        for q, r, mask in sources:
            for dq, dr, raw in db.execute("SELECT dq,dr,data FROM edges WHERE q=? AND r=?", (q, r)):
                bit = bits.get((dq, dr), 0)
                if mask & bit and _intact(raw, crc32(_DIRECTED_LEG.pack(q, r, dq, dr), grid_crc)):
                    mask ^= bit
            if mask:
                missing.append((q, r, mask))
    return missing


def _build_shard(job: tuple) -> dict[str, int]:
    """Build a standalone shard or extend a private copy of a published shared shard.

    Parameters
    ------------
    - job (tuple): staging directory, shard number, source masks, physical offsets,
      simulator configuration, cruise altitude and optional shared directory.

    Return
    --------
    - output (dict): intact edges reused, new edges and subparts built, staged file size.
    """
    directory, number, sources, offsets, cfg, altitude, shared = job
    radius = hexgrid.circumradius(cfg)
    grid_crc = crc32(json.dumps(leg_identity(cfg, altitude)).encode())

    @lru_cache(maxsize=8192)
    def point(q: int, r: int) -> tuple[float, float, float]:
        """Return the same spatial point as ZetaGraph.point."""
        x, y = hexgrid.hex_center(q, r, radius)
        return float(x), float(y), altitude

    path = Path(directory) / f"edges-{number:02}.sqlite"
    counts = Counter()
    if shared is not None and (previous := shared / path.name).exists():
        try:
            missing = _missing_sources(previous, sources, offsets, grid_crc)
        except sqlite3.DatabaseError as error:
            if (
                getattr(error, "sqlite_errorcode", None)
                not in (
                    sqlite3.SQLITE_CORRUPT,
                    sqlite3.SQLITE_NOTADB,
                )
                and str(error) != "no such table: edges"
            ):
                raise
            # Rebuild the requested records in staging. Existing readers keep their old inode.
        else:
            counts["hits"] = sum(mask.bit_count() for _, _, mask in sources) - sum(
                mask.bit_count() for _, _, mask in missing
            )
            if not missing:
                return dict(counts)
            shutil.copyfile(previous, path)
            sources = missing
    db = sqlite3.connect(path)
    try:
        # The entire staging directory is unpublished until every shard finishes.
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("PRAGMA synchronous=OFF")
        if shared is None:
            db.execute(
                "CREATE TABLE edges(q INTEGER,r INTEGER,dir INTEGER,data BLOB,"
                "PRIMARY KEY(q,r,dir)) WITHOUT ROWID"
            )
            insert = "INSERT INTO edges VALUES (?,?,?,?)"
        else:
            db.execute(
                "CREATE TABLE IF NOT EXISTS edges(q INTEGER,r INTEGER,dq INTEGER,dr INTEGER,"
                "data BLOB,PRIMARY KEY(q,r,dq,dr)) WITHOUT ROWID"
            )
            insert = "INSERT OR REPLACE INTO edges VALUES (?,?,?,?,?)"
        for q, r, mask in sorted(sources):
            rows = []
            while mask:
                bit = mask & -mask
                mask -= bit
                idx = bit.bit_length() - 1
                dq, dr = offsets[idx]
                parts = get_leg(point(q, r), point(q + dq, r + dr), cfg)
                key_crc = crc32(_DIRECTED_LEG.pack(q, r, dq, dr), grid_crc)
                key = (q, r, idx) if shared is None else (q, r, dq, dr)
                rows.append((*key, _encode(parts, cfg, key_crc)))
                counts["directed_legs"] += 1
                counts["subparts"] += len(parts)
            db.executemany(insert, rows)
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
        signature = leg_identity(graph.cfg, graph.fg.levels[0])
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

    def _build(
        self, staging: Path, workers: int, shared: Path | None = None
    ) -> tuple[Counter, list[Cell], list[int]]:
        """Build disjoint spatial shards within the caller's worker budget.

        Parameters
        ------------
        - staging (Path): private directory for completed shard files.
        - workers (int): maximum number of simultaneous builder processes.
        - shared (Path | None): previous shards to extend, or None for standalone format.

        Return
        --------
        - output (tuple): reuse/build counts, ordered directions, and requested shard IDs.
        """
        if not self.graphs or workers < 1:
            raise ValueError("need graphs and at least one worker")
        offsets = sorted(self.index, key=self.index.get)
        groups = defaultdict(list)
        for (q, r), mask in self.masks.items():
            if mask:
                groups[_shard(q, r)].append((q, r, mask))
        jobs = [
            (staging, number, sources, offsets, self.cfg, self.identity[-1], shared)
            for number, sources in sorted(groups.items(), key=lambda item: -len(item[1]))
        ]
        if workers == 1:
            results = map(_build_shard, jobs)
            totals = sum(map(Counter, results), Counter())
        else:
            with ProcessPoolExecutor(
                workers, mp_context=multiprocessing.get_context("spawn")
            ) as pool:
                totals = sum(map(Counter, pool.map(_build_shard, jobs)), Counter())
        if totals["directed_legs"] + totals["hits"] != self.unique_edges:
            raise RuntimeError("offline leg build lost edges")
        return totals, offsets, sorted(groups)

    def ensure(self, store: Path, workers: int = 1) -> tuple[Path, dict[str, int]]:
        """Fill missing directed edges under a source-versioned store held by one writer.

        Parameters
        ------------
        - store (Path): source/runtime namespace under the caller's exclusive writer lock.
        - workers (int): maximum parallel processes within the caller's compute allocation.

        Return
        --------
        - output (tuple): absolute root for attach_legs and requested edge hit/miss counts.
        """
        root = leg_store_path(store, self.identity).resolve()
        destination = root / "legs"
        destination.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".legs-", dir=root) as directory:
            staging = Path(directory)
            totals, _, _ = self._build(staging, workers, destination)
            # Every replacement is a complete shard with physical direction keys. Readers
            # opening across this loop or after an interrupted fill always resolve those keys.
            for path in staging.glob("edges-*.sqlite"):
                path.replace(destination / path.name)
            manifest = {"version": 2, "identity": self.identity, "revision": uuid4().hex}
            marker = staging / "manifest.json"
            marker.write_text(json.dumps(manifest))
            marker.replace(destination / marker.name)
        return root, {"hits": totals["hits"], "misses": totals["directed_legs"]}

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
        try:
            totals, offsets, shards = self._build(staging, workers)
            manifest = dict(
                version=1,
                identity=self.identity,
                offsets=offsets,
                shards=shards,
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

    def __init__(self, directory: Path, manifest_bytes: bytes | None = None) -> None:
        """Open the published revision and acquire SQLite connections per shard on first use."""
        self.directory = directory
        manifest = json.loads(
            (directory / "manifest.json").read_bytes() if manifest_bytes is None else manifest_bytes
        )
        self.version = manifest["version"]
        if self.version not in (1, 2):
            raise ValueError("unsupported offline leg format")
        self.identity = manifest["identity"]
        self.grid_crc = crc32(json.dumps(self.identity).encode())
        self.index = {}
        self.shards = set()
        if self.version == 1:
            self.index = {tuple(offset): idx for idx, offset in enumerate(manifest["offsets"])}
            self.shards = set(manifest["shards"])
        self.connections: dict[int, sqlite3.Connection] = {}
        self.lock = Lock()
        self.decoded = lru_cache(maxsize=4096)(self._read)

    def _read(self, source: Cell, target: Cell) -> Payload | None:
        """Read one exact directed leg on a miss in the bounded decoded-value cache."""
        q, r = source
        dq, dr = target[0] - q, target[1] - r
        number = _shard(q, r)
        if self.version == 1:
            idx = self.index.get((dq, dr))
            if idx is None or number not in self.shards:
                return None
            query, key = "SELECT data FROM edges WHERE q=? AND r=? AND dir=?", (q, r, idx)
        else:
            query = "SELECT data FROM edges WHERE q=? AND r=? AND dq=? AND dr=?"
            key = (q, r, dq, dr)
        with self.lock:
            if number not in self.connections:
                path = self.directory / f"edges-{number:02}.sqlite"
                self.connections[number] = sqlite3.connect(
                    path.as_uri() + "?mode=ro&immutable=1", uri=True, check_same_thread=False
                )
            record = self.connections[number].execute(query, key).fetchone()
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
def _reader(directory: Path, manifest: bytes) -> LegReader:
    """Share connections between flights attached to the same published revision."""
    return LegReader(directory, manifest)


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
    directory = (Path(cache_root) / "legs").resolve()
    reader = _reader(directory, (directory / "manifest.json").read_bytes())
    if reader.identity != leg_identity(graph.cfg, graph.fg.levels[0]):
        raise ValueError("offline leg geometry settings do not match the search graph")
    graph._offline_leg_reader = reader
    return reader
