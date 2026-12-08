"""Build the offline flight cache from the same demand and settings as a pricing run."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json
from itertools import batched
import multiprocessing
from pathlib import Path
import shutil
import tempfile
import time

from .colgen_full_cohort import ZETA_DEFAULTS, load_input, resolve_overrides
from freespace_sim.planner.colgen.network import (
    FlightGraph,
    FlightGraphInfeasible,
    RowIndex,
    build_flight_graph,
)
from freespace_sim.planner.colgen.params import ColGenParams
from freespace_sim.planner.colgen.zeta import ZetaGraph, ZetaOptions
from freespace_sim.planner.colgen.zeta_solver import _terminal_catalog
from freespace_sim.planner.zeta.hub_distance import reverse_distances
from freespace_sim.planner.zeta.offline_flight import graph_signature, save_record, source_signature


def _prepare_flight(task: tuple[Path, FlightGraph, RowIndex, ZetaOptions]) -> tuple[str, dict]:
    """Compute independent unpriced tables in the offline worker and persist them by key."""
    from freespace_sim.planner.zeta.offline_arrival import build_template

    directory, fg, index, options = task
    graph = ZetaGraph(fg, fg._cfg, index, options)
    key = graph_signature(graph)
    tables = {goal: reverse_distances(graph, goal, None) for _, goal in graph.destinations}
    if any(table is None for table in tables.values()):
        raise RuntimeError("offline reverse search unexpectedly interrupted")
    distance = save_record(directory, f"{key}.distance.pkl", tables)
    arrival = build_template(graph)
    record = save_record(directory, f"{key}.arrival.pkl", arrival) if arrival is not None else None
    return key, dict(distance=distance, arrival=record)


def prepare(
    source: Path,
    output: Path,
    count: int | None,
    workers: int,
    *,
    param_overrides: dict,
    zeta_overrides: dict,
) -> None:
    """Publish a complete generation after all graph, arrival and directed-leg data exist.

    Parameters
    ------------
    - source (Path): frozen simulator demand JSON.
    - output (Path): new previously unused cache directory.
    - count (int | None): number of requests from the FCFS-ordered prefix or all requests.
    - workers (int): compute budget for each nonoverlapping preparation phase.
    - param_overrides, zeta_overrides (dict): same overrides accepted by colgen_full_cohort.

    Return
    --------
    - output (None): publish unpriced records, configuration fingerprints and timings.
    """
    from freespace_sim.planner.zeta.offline_legs import LegBuilder

    if output.exists():
        raise FileExistsError(output)
    started = time.perf_counter()
    if workers < 1 or (count is not None and count < 1):
        raise ValueError("workers and count must be positive")
    data = source.read_bytes()
    cfg, requests, static, captured = load_input(data, count)
    requests = [replace(req, t_request=0.0, t_departure=0.0) for req in requests]
    catalog = _terminal_catalog(sorted(requests, key=lambda req: req.flight_id), static, cfg)
    index = RowIndex()
    for _, terminal in catalog.entries:
        index.register_terminal(terminal)
    params = ColGenParams(**{**captured, "n_pricing_workers": workers, **param_overrides})
    options = ZetaOptions(
        **{**ZETA_DEFAULTS, **zeta_overrides, "turn_below_90": params.turn_below_90}
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="." + output.name + "-", dir=output.parent))
    legs = LegBuilder(directory)
    manifest = dict(
        schema=1,
        source_signature=source_signature(),
        input_sha256=hashlib.sha256(data).hexdigest(),
        flights={},
        infeasible_flights=[],
        workers=workers,
    )
    try:

        def tasks() -> Iterator[tuple[Path, FlightGraph, RowIndex, ZetaOptions]]:
            """Stream graph work and capture the directed-leg union in the same traversal."""
            for request in requests:
                try:
                    fg = build_flight_graph(request, cfg, catalog, params)
                except FlightGraphInfeasible:
                    manifest["infeasible_flights"].append(request.flight_id)
                    continue
                legs.add_graph(ZetaGraph(fg, cfg, index, options))
                yield directory, fg, index, options

        # Bounded submission avoids retaining all flight graphs/worker payloads at once.
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            for batch in batched(tasks(), 2 * workers):
                manifest["flights"].update(pool.map(_prepare_flight, batch))
        manifest["legs"] = legs.finish(workers=workers) if legs.graphs else None
        manifest["build_wall_s"] = time.perf_counter() - started
        manifest["payload_bytes"] = sum(
            p.stat().st_size for p in directory.rglob("*") if p.is_file()
        )
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        directory.rename(output)
        print(
            f"Published {output}, {manifest['build_wall_s']:.2f} s, "
            f"{manifest['payload_bytes']} payload bytes",
            flush=True,
        )
    finally:
        if directory.exists():
            shutil.rmtree(directory)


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
