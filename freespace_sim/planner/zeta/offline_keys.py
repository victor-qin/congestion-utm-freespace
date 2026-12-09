"""Identify reusable Zeta distance tables and unpriced arrival templates."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

from ...volumes import column_dwell_s

if TYPE_CHECKING:
    from .search import ZetaGraph


def record_index_path(records: Path, kind: str, key: str) -> Path:
    """Locate a published distance or arrival record independently of the cohort view."""
    return records / "index" / key[:2] / f"{key}.{kind}.json"


class UnsupportedArrivalKey(TypeError):
    """The destination uses an identifier that cannot be shared across processes by value."""


def _json(value: object) -> str:
    """Serialize a normalized value unambiguously, preserving binary64 round trips."""
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def _digest(fields: tuple) -> str:
    """Hash the complete, ordered record of resolved inputs."""
    return hashlib.sha256(_json(fields).encode("ascii")).hexdigest()


def _row_value(value: object) -> object:
    """Encode persistent row identifiers by value, rejecting opaque or non-reflexive IDs."""
    if value is None or type(value) in (str, int, bool):
        return value
    if type(value) is float:
        if math.isnan(value):
            raise UnsupportedArrivalKey(
                "NaN terminal identifiers cannot identify an offline arrival template"
            )
        return {"float": value.hex()}
    if type(value) is bytes:
        return {"bytes": value.hex()}
    if type(value) is tuple:
        return [_row_value(item) for item in value]
    if type(value) is frozenset:
        return {"frozenset": sorted((_row_value(item) for item in value), key=_json)}
    raise UnsupportedArrivalKey(
        f"unsupported offline arrival terminal identifier type {type(value).__name__}"
    )


def distance_key(graph: ZetaGraph) -> str:
    """Identify all reverse-Dijkstra tables for a flight's distinct goal cells.

    Parameters
    ------------
    - graph (ZetaGraph): resolved cells, directed offsets, pitch and destination waypoints.

    Return
    --------
    - key (str): stable SHA-256 digest independent of endpoint names and lane order.
    """
    return _digest(
        (
            sorted(graph.cells),
            sorted(graph._offsets),
            float(graph.pitch),
            sorted({goal for _, goal in graph.destinations}),
        )
    )


def arrival_key(graph: ZetaGraph) -> str:
    """Identify the static inputs to build_template, including the destination row footprint.

    Parameters
    ------------
    - graph (ZetaGraph): resolved single-level flight graph and timing configuration.

    Return
    --------
    - key (str): stable SHA-256 digest. The store versions numerical code separately.
      Unsupported destination row identifiers raise TypeError.
    """
    cfg, fg = graph.cfg, graph.fg
    level = fg.levels[0]
    climb = column_dwell_s(fg.request.dest, fg.dest_terminal, cfg, level)
    prefixes = {row[:-1] for row in graph.rows(graph.endpoint(False, 0.0))}
    # The endpoint routine adds hover and climb separately at each clock magnitude.
    # Store both operands; their rounded sum at zero cannot identify the other phases.
    return _digest(
        (
            distance_key(graph),
            sorted({cell for _, cell, _ in graph.origins}),
            tuple(map(float, fg.request.origin)),
            tuple(map(float, fg.request.dest)),
            fg.origin_terminal is not None,
            fg.dest_terminal is not None,
            float(level),
            float(graph.max_length).hex(),
            float(cfg.nominal_speed_mps),
            float(graph.options.speed_fraction) if graph.options.arrival_snap_s > 0.0 else 0.0,
            math.isfinite(cfg.time_buffer_s) and cfg.time_buffer_s >= 0.0,
            float(cfg.dt_s),
            float(cfg.hover_time_s),
            float(climb),
            sorted((_row_value(prefix) for prefix in prefixes), key=_json),
        )
    )
