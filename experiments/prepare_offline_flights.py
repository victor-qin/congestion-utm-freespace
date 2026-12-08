"""Build the offline flight cache from the same demand and settings as a pricing run."""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
import fcntl
import hashlib
from itertools import batched
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import time

from freespace_sim.config import SimConfig
from freespace_sim.planner.colgen.network import FlightGraphInfeasible, RowIndex, build_flight_graph
from freespace_sim.planner.colgen.params import ColGenParams
from freespace_sim.planner.colgen.zeta import ZetaGraph, ZetaOptions
from freespace_sim.planner.colgen.zeta_solver import _terminal_catalog
from freespace_sim.planner.zeta.hub_distance import reverse_distances
from freespace_sim.planner.zeta.offline_flight import save_record, source_signature
from freespace_sim.planner.zeta.offline_keys import UnsupportedArrivalKey, arrival_key, distance_key
from freespace_sim.planner.zeta.offline_legs import LegBuilder
from freespace_sim.types import FlightRequest, Terminal


def _write_json(path: Path, value: object) -> None:
    """Atomically publish an index entry only after its payload is available."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as stream:
        staged = Path(stream.name)
        try:
            json.dump(value, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
            stream.close()
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)


def _index_path(records: Path, kind: str, key: str) -> Path:
    """Find a key's persistent index independently of the cohorts that use it."""
    return records / "index" / key[:2] / f"{key}.{kind}.json"


def _cached_record(records: Path, kind: str, key: str) -> tuple[bool, dict | None]:
    """Check the complete payload before counting a reusable record or unsupported arrival."""
    try:
        entry = json.loads(_index_path(records, kind, key).read_bytes())
        if entry is None and kind == "arrival":
            return True, None
        digest = entry["sha256"]
        name = f"{digest[:16]}-{key}.{kind}.pkl"
        path = records / name
        if entry["file"] == name and path.stat().st_size == entry["bytes"]:
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() == digest:
                    return True, entry
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return False, None


_Work = tuple[Path, ZetaGraph, dict[str, str]]


def _prepare_flight(task: _Work) -> dict[str, tuple[str, dict | None]]:
    """Persist completed records individually so a later invocation can resume after failure.

    Parameters
    ------------
    - task (tuple): record directory, graph and missing component keys.

    Return
    --------
    - entries (dict): manifest records or None for an unsupported arrival template.
    """
    records, graph, missing = task
    entries = {}
    for kind, key in missing.items():
        if kind == "distance":
            goals = sorted({goal for _, goal in graph.destinations})
            payload = {goal: reverse_distances(graph, goal, None) for goal in goals}
            if any(table is None for table in payload.values()):
                raise RuntimeError("offline reverse search unexpectedly interrupted")
        else:
            from freespace_sim.planner.zeta.offline_arrival import build_template

            payload = build_template(graph)
        entry = save_record(records, f"{key}.{kind}.pkl", payload) if payload is not None else None
        _write_json(_index_path(records, kind, key), entry)
        entries[kind] = key, entry
    return entries


def _store_root(directory: Path) -> Path:
    """Resolve a previously returned immutable view back to the store that owns it."""
    directory = directory.resolve()
    namespace = directory.parent.parent
    if directory.parent.name == "views" and namespace.parent.name == "v2":
        if (directory / "manifest.json").is_file():
            return namespace.parent.parent
    return directory


def ensure_prepared(
    store: Path,
    requests: Sequence[FlightRequest],
    cfg: SimConfig,
    static: Iterable[tuple[Sequence[float], Terminal]],
    params: ColGenParams,
    options: ZetaOptions,
    *,
    workers: int,
) -> tuple[Path, dict]:
    """Prepare the selected cohort's missing unpriced records before solver timing starts.

    Parameters
    ------------
    - store (Path): persistent local cache root or immutable view from an earlier call.
    - requests (Sequence[FlightRequest]): selected cohort with authoritative endpoint metadata.
    - cfg (SimConfig): simulator configuration used to build the live graphs.
    - static (Iterable): frozen permanent terminals for this run.
    - params (ColGenParams): route domain and departure-window settings.
    - options (ZetaOptions): route geometry and the enabled offline consumers.
    - workers (int): maximum concurrent preparation workers.

    Return
    --------
    - output (tuple[Path, dict]): immutable view path and per-kind hit/miss counts.
      Counts are unique directed legs or unique table keys. Wall time includes lock waits.
    """
    if workers < 1:
        raise ValueError("workers must be positive")
    started = time.perf_counter()
    store = _store_root(store)
    signature = source_signature()
    namespace = store / "v2" / signature
    records = namespace / "records"
    records.mkdir(parents=True, exist_ok=True)
    report = {kind: {"hits": 0, "misses": 0} for kind in ("distance", "arrival", "legs")}
    report["infeasible_flights"] = []
    report["unsupported_arrival_key_flights"] = []
    manifest = dict(
        schema=2,
        source_signature=signature,
        records_dir="../../records",
        distance={},
        arrival={},
        legs=None,
    )
    key_functions = {}
    if options.hub_distance:
        key_functions["distance"] = distance_key
    if "arrival" in options.requested_bounds:
        key_functions["arrival"] = arrival_key
    legs = LegBuilder(namespace) if options.leg_cache else None

    def tasks() -> Iterator[_Work]:
        """Stream missing keys, retaining only one record reference per distinct key."""
        if not key_functions and legs is None:
            return
        catalog = _terminal_catalog(sorted(requests, key=lambda req: req.flight_id), static, cfg)
        index = RowIndex()
        for _, terminal in catalog.entries:
            index.register_terminal(terminal)
        for request in requests:
            try:
                fg = build_flight_graph(request, cfg, catalog, params)
            except FlightGraphInfeasible:
                report["infeasible_flights"].append(request.flight_id)
                continue
            graph = ZetaGraph(fg, cfg, index, options)
            if legs is not None:
                legs.add_graph(graph)
            missing = {}
            for kind, key_fn in key_functions.items():
                try:
                    key = key_fn(graph)
                except UnsupportedArrivalKey:
                    report["unsupported_arrival_key_flights"].append(request.flight_id)
                    continue
                if key in manifest[kind]:
                    continue
                found, entry = _cached_record(records, kind, key)
                manifest[kind][key] = entry
                report[kind]["hits" if found else "misses"] += 1
                if not found:
                    missing[kind] = key
            if missing:
                yield records, graph, missing

    # Hold one lock per simulator version so competing runs never construct the same miss.
    with (namespace / ".prepare.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with ExitStack() as stack:
            pool = None
            for batch in batched(tasks(), 2 * workers):
                if workers > 1 and pool is None:
                    pool = stack.enter_context(
                        ProcessPoolExecutor(
                            workers, mp_context=multiprocessing.get_context("spawn")
                        )
                    )
                results = pool.map(_prepare_flight, batch) if pool else map(_prepare_flight, batch)
                for entries in results:
                    for kind, (key, entry) in entries.items():
                        manifest[kind][key] = entry
        views = namespace / "views"
        if legs is not None and legs.graphs:
            leg_root, report["legs"] = legs.ensure(namespace, workers=workers)
            # All views are siblings. The relative path is independent of the final view hash.
            manifest["legs"] = os.path.relpath(leg_root, views / "_")
        raw = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
        view = views / hashlib.sha256(raw).hexdigest()
        published = view / "manifest.json"
        if not published.is_file() or published.read_bytes() != raw:
            _write_json(published, manifest)
    report["wall_s"] = time.perf_counter() - started
    return view, report


def prepare(
    source: Path,
    output: Path,
    count: int | None,
    workers: int,
    *,
    param_overrides: dict,
    zeta_overrides: dict,
) -> None:
    """Prewarm all supported data for a capture and publish a directly usable cache.

    Parameters
    ------------
    - source (Path): frozen simulator demand JSON.
    - output (Path): persistent cache store, possibly containing a previous generation.
    - count (int | None): number of requests from the FCFS-ordered prefix or all requests.
    - workers (int): compute budget for each nonoverlapping preparation phase.
    - param_overrides, zeta_overrides (dict): same overrides accepted by colgen_full_cohort.

    Return
    --------
    - output (None): publishes prepared records and prints their immutable view path.
    """
    from .colgen_full_cohort import ZETA_DEFAULTS, load_input

    if workers < 1 or (count is not None and count < 1):
        raise ValueError("workers and count must be positive")
    data = source.read_bytes()
    cfg, requests, static, captured = load_input(data, count)
    params = ColGenParams(**{**captured, "n_pricing_workers": workers, **param_overrides})
    options = ZetaOptions(
        **{**ZETA_DEFAULTS, **zeta_overrides, "turn_below_90": params.turn_below_90}
    )
    # Standalone prewarming has always prepared all three kinds for subsequent option changes.
    options = replace(options, leg_cache=True, hub_distance=True, completion_bounds=("arrival",))
    output = _store_root(output)
    view, report = ensure_prepared(output, requests, cfg, static, params, options, workers=workers)
    alias = output / "manifest.json"
    if not alias.exists() or json.loads(alias.read_bytes()).get("schema") == 2:
        manifest = json.loads((view / "manifest.json").read_bytes())
        for field in ("records_dir", "legs"):
            if manifest[field] is not None:
                manifest[field] = os.path.relpath(view / manifest[field], output)
        manifest.update(
            workers=workers, input_sha256=hashlib.sha256(data).hexdigest(), preparation=report
        )
        _write_json(alias, manifest)
    print(f"Prepared {view} in {report['wall_s']:.2f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, help="Prepare the first N requests in FCFS order.")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--options-file", type=Path, help="Same overrides JSON as colgen_full_cohort."
    )
    parser.add_argument("--param", action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--zeta-option", action="append", default=[], metavar="NAME=VALUE")
    from .colgen_full_cohort import resolve_overrides

    args = parser.parse_args()
    params, options, _ = resolve_overrides(args)
    prepare(
        args.input,
        args.output,
        args.count,
        args.workers,
        param_overrides=params,
        zeta_overrides=options,
    )
