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


@lru_cache(maxsize=4)
def _manifest(directory: Path) -> dict:
    """Open a completely published generation produced by this build."""
    data = json.loads((directory / "manifest.json").read_bytes())
    if (
        data["schema"] != 1
        or data["source_signature"] != source_signature()
        or not isinstance(data["flights"], dict)
    ):
        raise ValueError("incompatible offline cache")
    return data


def load_arrival(graph: ZetaGraph, deadline: float | None = None) -> None:
    """Bind the relative template to the runtime clock on the first priced landing lookup."""
    from .offline_arrival import ArrivalTemplate, bind_template

    if deadline is not None and time.perf_counter() >= deadline:
        return
    directory, record, name = graph._offline_arrival_record
    try:
        template = _read_record(directory, record, name)
        if isinstance(template, ArrivalTemplate):
            bind_template(graph, template, deadline=deadline)
    except (OSError, TypeError, ValueError, KeyError, EOFError, pickle.UnpicklingError):
        pass
    if deadline is None or time.perf_counter() < deadline:
        del graph._offline_arrival_record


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
        key = graph_signature(graph)
        records = manifest["flights"].get(key)
        if records is not None:
            if deadline is not None and time.perf_counter() >= deadline:
                return
            if graph.options.hub_distance:
                tables = _read_record(directory, records["distance"], f"{key}.distance.pkl")
                if not isinstance(tables, dict) or not all(
                    isinstance(tables.get(goal), dict) for _, goal in graph.destinations
                ):
                    raise ValueError("missing offline distance table")
                if deadline is not None and time.perf_counter() >= deadline:
                    return
                graph._hub_distance_tables = tables
            if "arrival" in graph.options.requested_bounds and records["arrival"]:
                graph._offline_arrival_record = directory, records["arrival"], f"{key}.arrival.pkl"
            attach_legs(graph, directory)
    except (OSError, TypeError, ValueError, KeyError, EOFError, pickle.UnpicklingError):
        pass  # Optional data may be missing, corrupt, or from a different simulator build.
    graph._offline_checked = directory
