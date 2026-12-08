"""Prepare and load immutable, unpriced flight data from a local trusted cache."""

from __future__ import annotations

import hashlib
import json
import pickle
import platform
import tempfile
import time
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import shapely

if TYPE_CHECKING:
    from .search import ZetaGraph


@lru_cache(maxsize=1)
def source_signature() -> str:
    """Invalidate stored numerical values when their implementation or runtime changes."""
    sim = Path(__file__).resolve().parents[2]
    digest = hashlib.sha256()
    for path in sorted(p for p in sim.rglob("*") if p.suffix in {".py", ".pyx"}):
        digest.update(str(path.relative_to(sim)).encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    runtime = (
        platform.python_version(),
        platform.platform(),
        platform.machine(),
        platform.libc_ver(),
        np.__version__,
        shapely.__version__,
        shapely.geos_version_string,
    )
    digest.update(repr(runtime).encode())
    return digest.hexdigest()


def graph_signature(graph: ZetaGraph) -> str:
    """Identify every graph input used by the cached geometry, independently of the clock.

    Parameters
    ------------
    - graph (ZetaGraph): finite route graph and verified simulator configuration.

    Return
    --------
    - output (str): reusable key; flight id, absolute departure and LP prices are excluded.
    """
    fg = graph.fg
    # The wall verdict is still checked live. Only its resulting corridor and the
    # endpoint's protection and geometry enter the unpriced tables.
    metadata = (
        asdict(graph.cfg),
        tuple(map(float, fg.request.origin)),
        tuple(map(float, fg.request.dest)),
        fg.origin_terminal,
        fg.dest_terminal,
        graph.origins,
        graph.destinations,
        fg.levels,
        fg.takeoff_steps,
        graph.max_length,
        graph.reference,
        graph.pitch,
        graph._offsets,
        graph.options.turn_below_90,
        graph.options.arrival_snap_s,
        graph.options.speed_fraction,
    )
    digest = hashlib.sha256(
        json.dumps(metadata, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
    )
    digest.update(np.asarray(sorted(graph.cells), dtype="<i8").tobytes())
    return digest.hexdigest()


def save_record(folder: Path, name: str, payload: object) -> dict:
    """Write one trusted, generation-local record with its content digest."""
    raw = pickle.dumps(payload, protocol=5)
    digest = hashlib.sha256(raw).hexdigest()
    filename = f"{digest[:16]}-{name}"
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as stream:
        stream.write(raw)
        staged = Path(stream.name)
    staged.replace(folder / filename)
    return {"file": filename, "bytes": len(raw), "sha256": digest}


def _read_record(directory: Path, record: dict, name: str) -> object:
    """Verify the recorded checksum before publishing a prepared object on a graph."""
    filename = record["file"]
    if filename != f"{record['sha256'][:16]}-{name}":
        raise ValueError("offline record does not belong to this flight graph")
    raw = (directory / filename).read_bytes()
    if len(raw) != record["bytes"] or hashlib.sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError("offline flight record checksum mismatch")
    return pickle.loads(raw)


@lru_cache(maxsize=8)
def _read_manifest(path: Path, identity: tuple[int, int, int]) -> dict:
    """Read once per published file, including when a cache root is updated atomically."""
    data = json.loads(path.read_bytes())
    if data["schema"] not in (1, 2) or data["source_signature"] != source_signature():
        raise ValueError("incompatible offline cache")
    indexes = ("flights",) if data["schema"] == 1 else ("distance", "arrival")
    if any(not isinstance(data[name], dict) for name in indexes):
        raise ValueError("invalid offline cache index")
    return data


def _manifest(directory: Path) -> dict:
    """Cache a parsed manifest only while the same publication is still in place."""
    path = directory / "manifest.json"
    stat = path.stat()
    return _read_manifest(path, (stat.st_ino, stat.st_mtime_ns, stat.st_size))


_CACHE_ERRORS = (OSError, TypeError, ValueError, KeyError, EOFError, pickle.UnpicklingError)


def _read_distances(graph: ZetaGraph, directory: Path, record: dict, key: str) -> dict:
    """Check the stored distances cover every goal before exposing them to the search."""
    tables = _read_record(directory, record, f"{key}.distance.pkl")
    if not isinstance(tables, dict) or not all(
        isinstance(tables.get(goal), dict) for _, goal in graph.destinations
    ):
        raise ValueError("missing offline distance table")
    return tables


def load_arrival(graph: ZetaGraph, deadline: float | None = None) -> None:
    """Bind the relative template to the runtime clock on the first priced landing lookup."""
    from .offline_arrival import ArrivalTemplate, bind_template

    if deadline is not None and time.perf_counter() >= deadline:
        return
    pending = getattr(graph, "_offline_arrival_record", None)
    if pending is None:
        return
    directory, record, name = pending
    try:
        template = _read_record(directory, record, name)
        if isinstance(template, ArrivalTemplate):
            bind_template(graph, template, deadline=deadline)
    except _CACHE_ERRORS:
        pass
    if deadline is None or time.perf_counter() < deadline:
        graph.__dict__.pop("_offline_arrival_record", None)


def _attach_view(graph: ZetaGraph, directory: Path, manifest: dict, deadline: float | None) -> None:
    """Attach independently keyed records from the prepared cohort.

    Parameters
    ------------
    - graph (ZetaGraph): resolved geometry and the options enabled for this search.
    - directory (Path): directory containing the selected view's manifest.
    - manifest (dict): verified index of directed legs, distances, and landing templates.
    - deadline (float | None): absolute pricing cutoff, including reads.

    Return
    --------
    - output (None): install available records independently on this graph.
    """
    from .offline_keys import UnsupportedArrivalKey, arrival_key, distance_key
    from .offline_legs import attach_legs

    records_dir = directory / manifest["records_dir"]
    if manifest["legs"] is not None:
        try:
            attach_legs(graph, directory / manifest["legs"])
        except _CACHE_ERRORS:
            pass
    if deadline is not None and time.perf_counter() >= deadline:
        return
    if graph.options.hub_distance:
        key = distance_key(graph)
        if record := manifest["distance"].get(key):
            try:
                tables = _read_distances(graph, records_dir, record, key)
                if deadline is None or time.perf_counter() < deadline:
                    graph._hub_distance_tables = tables
            except _CACHE_ERRORS:
                pass
    if "arrival" in graph.options.requested_bounds:
        if deadline is not None and time.perf_counter() >= deadline:
            return
        try:
            key = arrival_key(graph)
        except UnsupportedArrivalKey:
            return  # An opaque terminal identity can only be resolved on the live graph.
        if key in manifest["arrival"]:
            record = manifest["arrival"][key]
            if record is None:
                graph._offline_arrival_unsupported = True
            else:
                graph._offline_arrival_record = records_dir, record, f"{key}.arrival.pkl"


def attach_flight(graph: ZetaGraph, directory: Path, *, deadline: float | None = None) -> None:
    """Attach matching geometry at pricing time, leaving all prices and search state live.

    Parameters
    ------------
    - graph (ZetaGraph): current flight and unchanged worker configuration.
    - directory (Path): trusted local cache generated by the matching simulator.
    - deadline (float | None): monotonic pricing cutoff including file reads.

    Return
    --------
    - output (None): uses original on-demand builders when the requested data is absent.
    """
    from .offline_legs import attach_legs

    directory = directory.absolute()

    if getattr(graph, "_offline_checked", None) == directory or (
        deadline is not None and time.perf_counter() >= deadline
    ):
        return
    try:
        manifest = _manifest(directory)
        if manifest["schema"] == 2:
            _attach_view(graph, directory, manifest, deadline)
            if deadline is None or time.perf_counter() < deadline:
                graph._offline_checked = directory
            return
        key = graph_signature(graph)
        records = manifest["flights"].get(key)
        if records is not None:
            if deadline is not None and time.perf_counter() >= deadline:
                return
            if graph.options.hub_distance:
                tables = _read_distances(graph, directory, records["distance"], key)
                if deadline is not None and time.perf_counter() >= deadline:
                    return
                graph._hub_distance_tables = tables
            if "arrival" in graph.options.requested_bounds and records["arrival"]:
                graph._offline_arrival_record = directory, records["arrival"], f"{key}.arrival.pkl"
            attach_legs(graph, directory)
    except _CACHE_ERRORS:
        return  # A later call can see a newly published generation.
    graph._offline_checked = directory
