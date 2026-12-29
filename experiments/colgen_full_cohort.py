"""Solve one fixed full-cohort input with DP or Zeta pricing, timed and audited the same way.

Both arms load the same JSON capture (config, requests, static terminals and ColGenParams by
field name), run the same untimed two-flight warm-up, apply the same parameter overrides and
are timed around the solve call alone. Only the pricing differs: ``--pricing dp`` runs
``ColGenSolver`` and ``--pricing zeta`` runs ``solve_zeta`` with the Zeta options below.

    python -m experiments.colgen_full_cohort --input experiments/worker_seed_full_input.json \
        --out results/full_cohort/zeta.json --pricing zeta --workers 44 --gurobi-threads 32 \
        [--options-file opts.json] [--param turn_below_90=True ...] \
        [--zeta-option forward_cruise=False ...] [--count N]

``--pricing dp,zeta`` runs each arm in turn, each in a fresh interpreter, writing
``<out stem>-<arm>.json``, so a single job measures both arms on the same node.

``--stop-after prepare`` loads the input and selected solver and prepares the Cython
extension when required. ``--stop-after warmup`` additionally runs the two-flight case.
Both modes write a preparation report without starting the cohort solve. In a normal run,
``solve_s`` spans the real cohort call, including its workers and any first use there.

``--options-file`` takes JSON ``{"params": {...}, "zeta_options": {...}}`` keyed by
ColGenParams and ZetaOptions field names of the checkout that runs (so a branch's own fields,
such as ``price_snap``, pass through); lists become tuples for tuple fields. Precedence, low to
high: captured params, ``--workers``/gurobi, the file, ``--param``; ``ZETA_DEFAULTS``, the
file, ``--zeta-option``. Unknown names and values of the wrong type (checked against each
field's annotation) stop the run before any work. ``zeta_options`` apply to the Zeta arm only;
``turn_below_90`` is a ``params`` field that the Zeta options follow.

Both arms apply ``lp_gap`` to their certified bounds. The Zeta arm also limits each search's
stored labels from its share of the job's memory. A capped search keeps its valid bound and
cannot claim exhaustive convergence. ``--memory-limit-gib`` can lower the detected allocation;
``--parent-reserve-gib`` overrides the parent reserve (default max(8 GiB, 20 MiB per flight)).
An explicit ``zeta_search_memory_bytes`` can tighten the automatically sized cap.

Input and options files are read once: a multi-arm run freezes copies next to its outputs and
every arm solves exactly the bytes whose sha256 it reports.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict, fields, is_dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import socket
import subprocess
import sys
import time
from typing import Any

if __package__:
    from .search_warmup import warm_case
else:  # Direct script invocation puts the experiments directory on sys.path.
    from search_warmup import warm_case

_events: list[dict[str, Any]] | None = (
    [] if __name__ == "__main__" and os.environ.get("COHORT_PHASE_TRACE") == "1" else None
)


def _mark(name: str, *, ns: int | None = None, **fields: Any) -> None:
    """Buffer parent-process milestones on the clock shared with the study launcher."""
    if _events is not None:
        _events.append({"name": name, "ns": time.monotonic_ns() if ns is None else ns, **fields})


def _finish_trace(out: Path) -> None:
    """Write the buffered timeline after the last requested phase."""
    if _events is not None:
        _mark("trace_finishing")
        write_new(out.with_suffix(".trace.json"), json.dumps(_events).encode())


_mark("module_loaded")

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

# The measured Zeta configuration: twelve directions, best-first, both history merges and the
# native index. Use the standard expansion cap and size the label cap from worker memory.
ZETA_DEFAULTS: dict[str, Any] = dict(
    connection_mode="hex12", forward_cruise=False, traversal="best_first",
    lattice_distance_bound=True, hub_distance=True, max_labels=None,
    lazy_successors=True, expire_history=True, history_dominance=True,
    strong_history_dominance=True, history_group_skips=True,
    merge_equivalent_histories=True, merge_shorter_histories=True,
    backend="compiled", compiled_loop=True, compiled_history=True,
    route_coverage_cache=True, compiled_route_coverage=True, native_state_index=True,
    leg_cache=True, persistent_timing_cache=True,
    arrival_snap_s=1.0, speed_fraction=0.05, early_return=True,
    queue_destination_check=True, endpoint_dp_check=True,
)
ZETA_SEED_MODES: tuple[str, ...] = (
    "default",
    "unshifted_lanes",
    "single_straight",
    "straight_fcfs",
    "astar_fcfs",
    "zeta_fcfs",
)


def json_safe(value: Any) -> Any:
    """Convert evidence to strict JSON, keeping nonfinite floats as explicit strings."""
    if is_dataclass(value) and not isinstance(value, type):
        return json_safe(asdict(value))
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [json_safe(item) for item in value]
    if hasattr(value, "tolist"):
        return json_safe(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _field_types(target: type) -> dict[str, str]:
    """Map each init field of a dataclass to its annotation text (``int | None``, ...)."""
    return {field.name: (field.type if isinstance(field.type, str)
                         else getattr(field.type, "__name__", str(field.type)))
            for field in fields(target) if field.init}


def typed_value(name: str, value: Any, annotation: str, label: str) -> Any:
    """Check one override against its field annotation, converting only lossless cases.

    Parameters
    ------------
    - name (str): field name, for error messages.
    - value (Any): parsed CLI literal or JSON value.
    - annotation (str): the field's annotation text, e.g. ``bool``, ``int | None``.
    - label (str): option name used in error messages.

    Return
    --------
    - output (Any): the value, with ints widened for float fields and lists made tuples;
      a mismatch (``forward_cruise="false"``, ``max_labels=True``) stops the run.
    """
    kinds = [part.strip() for part in annotation.replace("Optional[", "").rstrip("]").split("|")]
    if value is None:
        if "None" in kinds or annotation.startswith("Optional["):
            return None
        raise SystemExit(f"{label} {name}: None is not allowed for {annotation}")
    kinds = [kind for kind in kinds if kind != "None"]
    for kind in kinds:
        base = kind.split("[", 1)[0]
        if base == "bool" and isinstance(value, bool):
            return value
        if base == "int" and isinstance(value, int) and not isinstance(value, bool):
            return value
        if base == "float" and isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        if base == "str" and isinstance(value, str):
            return value
        if base == "tuple" and isinstance(value, (list, tuple)):
            if "float" in kind and all(
                isinstance(item, (int, float)) and not isinstance(item, bool) for item in value
            ):
                return tuple(float(item) for item in value)
            return tuple(value)
    if any(kind.split("[", 1)[0] not in ("bool", "int", "float", "str", "tuple") for kind in kinds):
        return value  # An annotation this check does not model; the dataclass validates it.
    raise SystemExit(f"{label} {name}={value!r}: expected {annotation}")


def parse_overrides(pairs: list[str], target: type, label: str) -> dict[str, Any]:
    """Parse repeated ``NAME=VALUE`` options into type-checked dataclass field overrides.

    Parameters
    ------------
    - pairs (list[str]): raw ``NAME=VALUE`` strings; values are Python literals, ``true``/
      ``false``/``none``/``null`` in any case, bare strings, or (tuple fields) comma lists.
    - target (type): dataclass whose init fields the names must match.
    - label (str): option name used in error messages.

    Return
    --------
    - output (dict[str, Any]): field name to parsed value.
    """
    types = _field_types(target)
    words = {"true": True, "false": False, "none": None, "null": None}
    parsed: dict[str, Any] = {}
    for pair in pairs:
        name, sep, raw = pair.partition("=")
        if not sep or name not in types:
            raise SystemExit(f"{label} {pair!r}: expected NAME=VALUE with NAME a {target.__name__} field")
        if raw.lower() in words:
            value = words[raw.lower()]
        else:
            try:
                value = ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                # Tuple fields take bare comma lists (arrival,resource), which need no shell quoting.
                value = (tuple(part for part in raw.split(",") if part)
                         if "tuple" in types[name] else raw)
        parsed[name] = typed_value(name, value, types[name], label)
    return parsed


def file_overrides(raw: Any, target: type, label: str) -> dict[str, Any]:
    """Validate one options-file section against a dataclass's init fields and their types.

    Parameters
    ------------
    - raw (Any): the section's JSON object (field name to JSON value).
    - target (type): dataclass whose init fields the names must match.
    - label (str): section name used in error messages.

    Return
    --------
    - output (dict[str, Any]): field name to type-checked value; JSON lists become tuples.
    """
    if not isinstance(raw, dict):
        raise SystemExit(f"--options-file {label!r} must be a JSON object of field names")
    types = _field_types(target)
    unknown = sorted(set(raw) - set(types))
    if unknown:
        raise SystemExit(f"--options-file {label!r}: {unknown} are not {target.__name__} fields "
                         "in this checkout")
    return {name: typed_value(name, value, types[name], f"--options-file {label}")
            for name, value in raw.items()}


def resolve_overrides(args: argparse.Namespace) -> tuple[dict, dict, dict | None]:
    """Merge options-file and command-line overrides, rejecting unknown names before any work.

    Parameters
    ------------
    - args (argparse.Namespace): parsed ``--options-file``, ``--param`` and ``--zeta-option``.

    Return
    --------
    - output (tuple): ColGenParams overrides, ZetaOptions overrides, and the options-file
      record (path, sha256, parsed content) or None.
    """
    from freespace_sim.planner.colgen.params import ColGenParams
    from freespace_sim.planner.colgen.zeta import ZetaOptions

    sections: dict[str, Any] = {}
    record = None
    if args.options_file is not None:
        text = args.options_file.read_text()
        try:
            sections = json.loads(text)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"--options-file {args.options_file}: invalid JSON ({exc})") from exc
        if not isinstance(sections, dict) or set(sections) - {"params", "zeta_options"}:
            raise SystemExit("--options-file must be a JSON object with only 'params' and "
                             "'zeta_options' keys")
        record = {"path": str(args.options_file), "content": sections,
                  "sha256": hashlib.sha256(text.encode()).hexdigest()}
    params = {**file_overrides(sections.get("params", {}), ColGenParams, "params"),
              **parse_overrides(args.param, ColGenParams, "--param")}
    zeta = {**file_overrides(sections.get("zeta_options", {}), ZetaOptions, "zeta_options"),
            **parse_overrides(args.zeta_option, ZetaOptions, "--zeta-option")}
    if "turn_below_90" in zeta:
        raise SystemExit("set the turn limit once, as the params field turn_below_90")
    return params, zeta, record


def resolve_config_overrides(args: argparse.Namespace) -> dict[str, Any]:
    """Validate repeated ``--config NAME=VALUE`` overrides against ``SimConfig`` fields.

    Parameters
    ------------
    - args (argparse.Namespace): parsed CLI namespace carrying optional ``config`` list.

    Return
    --------
    - output (dict[str, Any]): validated ``SimConfig`` field overrides.
    """
    pairs = list(getattr(args, "config", ()))
    if not pairs:
        return {}
    from freespace_sim.config import SimConfig

    return parse_overrides(pairs, SimConfig, "--config")


def _audit_lp_vertex_cdf(
    master_obj: Any,
    *,
    requests: Any = None,
    cfg: Any = None,
    pricing: str = "dp",
    zeta_options: Any = None,
    timeout_s: float = 180.0,
) -> dict[str, Any] | None:
    """Re-solve the final restricted master LP to a basic vertex and summarize max x per flight.

    Forces Gurobi barrier with crossover (``Method=2, Crossover=1``) post-solve without affecting
    the timed column-generation trajectory or dual regime, matching simplex extreme-point outputs
    such as Balakrishnan & Chandran (2014).  Failures or timeouts are captured into an ``"error"``
    payload so a post-solve diagnostic never discards a completed experiment report.

    Parameters
    ------------
    - master_obj (Any): final ``RestrictedMaster`` instance, or ``None`` if unavailable.
    - requests (Sequence[FlightRequest] | None): optional requests used to tag bindable tight
      customer-endpoint cell rows separately from en-route cell rows.
    - cfg (SimConfig | None): optional simulation config matching ``requests``.
    - pricing (str): ``"dp"`` or ``"zeta"``; selects lattice-clock vs filed-volume endpoint rows.
    - zeta_options (ZetaOptions | None): snapping/speed options used when ``pricing == "zeta"``.
    - timeout_s (float): total wall-clock budget in seconds across the vertex LP and lazy rows.

    Return
    --------
    - output (dict[str, Any] | None): summary integrality metrics plus ``sorted_flight_max_x``,
      or ``{"error": ..., "lp_vertex_solve_s": ...}`` if the diagnostic LP solve fails.
    """
    columns = tuple(getattr(master_obj, "columns", ()) or ()) if master_obj is not None else ()
    if not columns:
        return None
    import numpy as np

    lp_started = time.monotonic()
    budget_s = float(timeout_s)
    deadline = lp_started + budget_s
    prev_method = os.environ.get("COLGEN_GUROBI_LP_METHOD")
    prev_crossover = os.environ.get("COLGEN_GUROBI_CROSSOVER")
    prev_limit = getattr(master_obj.backend, "time_limit_s", None)
    has_limit_attr = hasattr(master_obj.backend, "time_limit_s")
    try:
        if budget_s <= 0.0:
            raise TimeoutError(
                f"lp_vertex_integrality exceeded {timeout_s:.1f}s crossover budget"
            )
        master_obj.materialize_bindable_rows()
        remaining_s = deadline - time.monotonic()
        if remaining_s <= 0.0:
            raise TimeoutError(
                f"lp_vertex_integrality exceeded {timeout_s:.1f}s crossover budget before LP solve"
            )
        os.environ["COLGEN_GUROBI_LP_METHOD"] = "2"
        os.environ["COLGEN_GUROBI_CROSSOVER"] = "1"
        if has_limit_attr:
            master_obj.backend.time_limit_s = remaining_s
        lp_obj, _, x_vertex = master_obj.solve_lp()
        while master_obj.add_violated_rows(x_vertex) > 0:
            remaining_s = deadline - time.monotonic()
            if remaining_s <= 0.0:
                raise TimeoutError(
                    f"lp_vertex_integrality exceeded {timeout_s:.1f}s lazy-row crossover budget"
                )
            if has_limit_attr:
                master_obj.backend.time_limit_s = remaining_s
            lp_obj, _, x_vertex = master_obj.solve_lp()
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"lp_vertex_integrality exceeded {timeout_s:.1f}s crossover budget"
            )
    except Exception as exc:
        return {
            "backend": getattr(master_obj, "backend_name", "unknown"),
            "lp_vertex_solve_s": time.monotonic() - lp_started,
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        if prev_method is None:
            os.environ.pop("COLGEN_GUROBI_LP_METHOD", None)
        else:
            os.environ["COLGEN_GUROBI_LP_METHOD"] = prev_method
        if prev_crossover is None:
            os.environ.pop("COLGEN_GUROBI_CROSSOVER", None)
        else:
            os.environ["COLGEN_GUROBI_CROSSOVER"] = prev_crossover
        if has_limit_attr:
            master_obj.backend.time_limit_s = prev_limit

    flight_ids = master_obj.flight_ids
    n_flights = len(flight_ids)
    eps = 1e-6
    fid_to_idx = {fid: idx for idx, fid in enumerate(flight_ids)}
    col_group = np.fromiter(
        (fid_to_idx[col.flight_id] for col in columns),
        dtype=np.int64,
        count=len(columns),
    )
    x_clean = np.clip(np.asarray(x_vertex, dtype=float), 0.0, 1.0)
    flight_sum = np.bincount(col_group, weights=x_clean, minlength=n_flights)
    peak = np.zeros(n_flights, dtype=float)
    np.maximum.at(peak, col_group, x_clean)
    peak_snapped = np.where(peak >= 1.0 - eps, 1.0, np.where(peak <= eps, 0.0, peak))
    split_5pct = np.bincount(col_group[x_clean > 0.05], minlength=n_flights)
    frac_mask = (x_clean > eps) & (x_clean < 1.0 - eps)
    frac_cols = x_clean[frac_mask]
    frac_binding_rows: dict[str, int] = {
        "terminal": 0,
        "ground_pad": 0,
        "customer_endpoint_cell": 0,
        "enroute_cell": 0,
    }
    frac_flight_kinds: dict[str, set[int]] = {key: set() for key in frac_binding_rows}
    frac_indices = np.flatnonzero(frac_mask)
    if frac_indices.size > 0:
        from freespace_sim.planner import hexgrid as hg
        from freespace_sim.planner.colgen.network import RowKey
        from freespace_sim.planner.colgen.windows import (
            endpoint_claim_cells,
            endpoint_claim_steps,
        )
        from freespace_sim.types import as_terminal
        from freespace_sim.volumes import column_dwell_s

        customer_endpoint_rows: set[Any] = set()
        if requests is not None and cfg is not None:
            req_by_id = {req.flight_id: req for req in requests}
            if pricing == "zeta":
                from freespace_sim.geometry import CylinderSpec
                from freespace_sim.planner.colgen.translate import (
                    _outbound_request,
                    _return_request,
                )
                from freespace_sim.planner.colgen.zeta import ZetaOptions
                from freespace_sim.planner.colgen.zeta_round_trip import (
                    _out_route_from_column,
                    _ret_route_from_column,
                )
                from freespace_sim.planner.zeta.geometry import (
                    anyangle_to_intent,
                    volume_claims,
                )

                z_opts = ZetaOptions() if zeta_options is None else zeta_options
                snap_s = float(z_opts.arrival_snap_s)
                sf = float(z_opts.speed_fraction)
                ri = master_obj.row_index
                for ci in np.flatnonzero(x_clean > eps).tolist():
                    col = columns[ci]
                    req = req_by_id.get(col.flight_id)
                    if req is None or not hasattr(col, "departure_step"):
                        continue
                    if (
                        as_terminal(req.origin_terminal) is not None
                        and as_terminal(req.dest_terminal) is not None
                    ):
                        continue
                    is_rt = bool(getattr(col, "is_round_trip", False))
                    out_req = _outbound_request(req) if is_rt else req
                    out_intent = anyangle_to_intent(
                        _out_route_from_column(col),
                        out_req,
                        cfg,
                        arrival_snap_s=snap_s,
                        speed_fraction=sf,
                    )
                    for vol in out_intent.volumes or ():
                        if isinstance(vol.shape, CylinderSpec) and vol.terminal_id is None:
                            customer_endpoint_rows.update(
                                volume_claims(vol, cfg, row_index=ri, ground_pad_rows=False)
                            )
                    if (
                        is_rt
                        and col.return_departure_step is not None
                        and out_intent.accepted
                        and out_intent.volumes
                    ):
                        landed_s = float(max(v.t_end for v in out_intent.volumes))
                        turnaround_s = float(
                            cfg.turnaround_s if req.turnaround_s is None else req.turnaround_s
                        )
                        back_intent = anyangle_to_intent(
                            _ret_route_from_column(col),
                            _return_request(req, landed_s, landed_s + turnaround_s),
                            cfg,
                            arrival_snap_s=snap_s,
                            speed_fraction=sf,
                        )
                        for vol in back_intent.volumes or ():
                            if isinstance(vol.shape, CylinderSpec) and vol.terminal_id is None:
                                customer_endpoint_rows.update(
                                    volume_claims(vol, cfg, row_index=ri, ground_pad_rows=False)
                                )
            else:
                radius_m = cfg.effective_hover_radius_m
                dt_s = float(cfg.dt_s)
                levels = cfg.flight_levels_m
                cells_cache: dict[tuple[float, float], tuple[tuple[int, int], ...]] = {}

                def _cust_cells(pt: Any) -> tuple[tuple[int, int], ...]:
                    key = (float(pt[0]), float(pt[1]))
                    cached = cells_cache.get(key)
                    if cached is None:
                        cached = tuple(endpoint_claim_cells(pt, radius_m, cfg))
                        cells_cache[key] = cached
                    return cached

                def _add_cust_window(
                    pt: Any, start_s: float, level: int, timing_steps: int
                ) -> None:
                    dwell_s = column_dwell_s(pt, None, cfg, float(levels[level]))
                    steps = endpoint_claim_steps(
                        start_s, start_s + cfg.hover_time_s + dwell_s, cfg, timing_steps=timing_steps
                    )
                    cells = _cust_cells(pt)
                    for q, r in cells:
                        for lv in range(len(levels)):
                            for step in steps:
                                customer_endpoint_rows.add(RowKey.cell(q, r, lv, step))

                for ci in np.flatnonzero(x_clean > eps).tolist():
                    col = columns[ci]
                    req = req_by_id.get(col.flight_id)
                    if req is None or not hasattr(col, "departure_step"):
                        continue
                    orig_term = as_terminal(req.origin_terminal)
                    dest_term = as_terminal(req.dest_terminal)
                    lv = int(col.level)
                    dep_step = int(col.departure_step)
                    hops = len(col.cell_path) - 1
                    orig_lane_steps = 0
                    if orig_term is not None and col.origin_lane_idx is not None:
                        lanes = hg.terminal_lanes(req.origin, orig_term, cfg)
                        orig_lane_steps = lanes[col.origin_lane_idx].steps
                    arr_step = dep_step + cfg.climb_steps_to(levels[lv]) + orig_lane_steps + hops
                    if orig_term is None:
                        _add_cust_window(req.origin, dep_step * dt_s, lv, 0)
                    if dest_term is None:
                        _add_cust_window(req.dest, arr_step * dt_s, lv, hops)
                    if getattr(col, "is_round_trip", False) and col.return_departure_step is not None:
                        ret_dep = int(col.return_departure_step)
                        ret_hops = len(col.return_cell_path) - 1
                        ret_lane_steps = 0
                        if dest_term is not None and col.return_origin_lane_idx is not None:
                            lanes = hg.terminal_lanes(req.dest, dest_term, cfg)
                            ret_lane_steps = lanes[col.return_origin_lane_idx].steps
                        ret_arr = ret_dep + cfg.climb_steps_to(levels[lv]) + ret_lane_steps + ret_hops
                        if dest_term is None:
                            _add_cust_window(req.dest, ret_dep * dt_s, lv, 0)
                        if orig_term is None:
                            _add_cust_window(req.origin, ret_arr * dt_s, lv, ret_hops)

        loads = master_obj.fractional_loads(x_clean)
        bindable_rows = master_obj.bindable_rows
        seen_binding: dict[Any, str | None] = {}
        row_index = master_obj.row_index
        for ci in frac_indices.tolist():
            col = columns[ci]
            g_idx = int(col_group[ci])
            is_frac_flight = bool(peak_snapped[g_idx] < 0.99)
            for row in col.claims:
                if row in seen_binding:
                    kind = seen_binding[row]
                else:
                    if row in bindable_rows and loads.get(row, 0.0) >= row_index.cap(row) - 1e-5:
                        if row[0] == "term":
                            kind = "terminal"
                        elif row[3] < 0:
                            kind = "ground_pad"
                        elif row in customer_endpoint_rows:
                            kind = "customer_endpoint_cell"
                        else:
                            kind = "enroute_cell"
                        frac_binding_rows[kind] += 1
                    else:
                        kind = None
                    seen_binding[row] = kind
                if kind is not None and is_frac_flight:
                    frac_flight_kinds[kind].add(g_idx)
    return {
        "backend": master_obj.backend_name,
        "lp_vertex_solve_s": time.monotonic() - lp_started,
        "lp_vertex_objective": float(lp_obj),
        "lp_vertex_cost": float(n_flights * master_obj.params.M - lp_obj),
        "n_flights": n_flights,
        "n_columns": int(len(x_clean)),
        "near_zero_columns": int(np.sum(x_clean <= eps)),
        "fractional_columns": int(len(frac_cols)),
        "near_one_columns": int(np.sum(x_clean >= 1.0 - eps)),
        "min_flight_sum_x": float(np.min(flight_sum)) if n_flights else 0.0,
        "max_flight_sum_x": float(np.max(flight_sum)) if n_flights else 0.0,
        "unassigned_lp_mass": float(n_flights - np.sum(x_clean)),
        "median_flight_max_x": float(np.median(peak_snapped)) if n_flights else 0.0,
        "mean_flight_max_x": float(np.mean(peak_snapped)) if n_flights else 0.0,
        "flights_max_ge_99pct": int(np.sum(peak_snapped >= 0.99)),
        "flights_max_eq_1": int(np.sum(peak_snapped >= 1.0 - eps)),
        "flights_max_near_half": int(np.sum(np.abs(peak_snapped - 0.5) <= 1e-4)),
        "flights_max_near_third": int(np.sum(np.abs(peak_snapped - (1.0 / 3.0)) <= 1e-3)),
        "flights_max_near_two_thirds": int(np.sum(np.abs(peak_snapped - (2.0 / 3.0)) <= 1e-3)),
        "flights_split_above_5pct": int(np.sum(split_5pct >= 2)),
        "fractional_binding_rows": frac_binding_rows,
        "fractional_flights_by_binding_kind": {
            key: len(val) for key, val in frac_flight_kinds.items()
        },
        "sorted_flight_max_x": [round(float(v), 6) for v in np.sort(peak_snapped)],
    }


def load_input(raw_bytes: bytes, count: int | None) -> tuple[Any, list[Any], tuple[Any, ...], dict[str, Any]]:
    """Rebuild the captured config, FCFS-ordered requests and terminals by field name.

    Parameters
    ------------
    - raw_bytes (bytes): JSON capture with ``config``, ``requests``, ``static_terminals`` and
      ``params``, read once so the reported sha256 covers exactly what is solved.
    - count (int | None): keep the first ``count`` requests in FCFS order; None keeps all.

    Return
    --------
    - output (tuple): SimConfig, requests, static terminals and the captured params dict.
    """
    import numpy as np
    from freespace_sim.config import SimConfig
    from freespace_sim.types import FlightRequest, Terminal, vec

    data = json.loads(raw_bytes)
    config = dict(data["config"])
    for name in ("flight_levels_m", "region_center_latlon", "region_size_m"):
        config[name] = tuple(config[name])
    if config.get("max_detour_factor") == "inf":
        config["max_detour_factor"] = math.inf  # json_safe's spelling of unlimited detour.
    cfg = SimConfig(**config)
    known = {field.name for field in fields(FlightRequest)}
    requests = []
    for raw in data["requests"]:
        raw = dict(raw)
        # Older captures carry paired-leg metadata; this cohort is outbound-only.
        if raw.pop("paired_outbound_id", None) is not None:
            raise SystemExit("capture contains a paired return leg, which this harness does not rebuild")
        unknown = set(raw) - known
        if unknown:
            raise SystemExit(f"capture request fields unknown to this checkout: {sorted(unknown)}")
        raw["origin"], raw["dest"] = vec(*raw["origin"]), vec(*raw["dest"])
        for name in ("origin_terminal", "dest_terminal"):
            if raw[name] is not None:
                raw[name] = Terminal(*raw[name])
        requests.append(FlightRequest(**raw))
    ordered = sorted(requests, key=lambda request: request.sort_key())
    terms = tuple((np.asarray(point, dtype=float), Terminal(*terminal))
                  for point, terminal in data["static_terminals"])
    return cfg, ordered[:count] if count else ordered, terms, data["params"]


def memory_limit() -> tuple[int, str]:
    """Find the smallest memory allocation visible to this process.

    Return
    --------
    - output (tuple[int, str]): bytes and source among physical RAM, Slurm allocation and
      cgroup v1/v2 limits (including parent groups); unlimited groups are ignored.
    """
    found: list[tuple[int, str]] = []
    try:
        physical = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        if physical > 0:
            found.append((physical, "physical"))
    except (ValueError, OSError, AttributeError):
        pass
    try:
        lines = Path("/proc/self/cgroup").read_text().splitlines()
    except OSError:
        lines = []
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        _, controllers, path = parts
        if controllers == "":
            root, name = Path("/sys/fs/cgroup"), "memory.max"
        elif "memory" in controllers.split(","):
            root, name = Path("/sys/fs/cgroup/memory"), "memory.limit_in_bytes"
        else:
            continue
        # In a cgroup namespace the visible mount itself may be the constrained group.
        relative = Path(path.lstrip("/"))
        group = root if ".." in relative.parts else root / relative
        while True:
            limit_file = group / name
            try:
                raw = limit_file.read_text().strip()
            except OSError:
                raw = ""
            if raw.isdigit() and int(raw) < 2**60:
                found.append((int(raw), str(limit_file)))
            if group == root:
                break
            group = group.parent
    per_node = os.environ.get("SLURM_MEM_PER_NODE", "")
    per_cpu = os.environ.get("SLURM_MEM_PER_CPU", "")
    cpus = os.environ.get("SLURM_CPUS_ON_NODE", "")
    if per_node.isdigit() and int(per_node) > 0:
        found.append((int(per_node) * 2**20, "SLURM_MEM_PER_NODE"))
    elif per_cpu.isdigit() and cpus.isdigit() and int(per_cpu) > 0 and int(cpus) > 0:
        found.append((int(per_cpu) * int(cpus) * 2**20, "SLURM_MEM_PER_CPU*SLURM_CPUS_ON_NODE"))
    if not found:
        raise ValueError("cannot determine a memory limit; pass --memory-limit-gib")
    return min(found)


def size_search_memory(
    params: Any, n_flights: int, memory_limit_gib: float | None,
    parent_reserve_gib: float | None,
) -> tuple[Any, dict[str, Any]]:
    """Apply the job-sized Zeta label budget, respecting any tighter caller budget.

    Parameters
    ------------
    - params (ColGenParams): resolved runtime settings.
    - n_flights (int): cohort size, which caps the useful worker count.
    - memory_limit_gib (float | None): optional lower memory limit for this run.
    - parent_reserve_gib (float | None): optional parent-process memory reserve.

    Return
    --------
    - output (tuple): updated parameters and the sizing evidence written to the report.
    """
    from freespace_sim.planner.colgen.worker_hosts import (
        allocated_worker_hosts,
        workers_per_host_counts,
    )
    from freespace_sim.planner.colgen.zeta_pool import search_label_cap, search_memory_bytes

    for name, value in (("memory-limit-gib", memory_limit_gib),
                        ("parent-reserve-gib", parent_reserve_gib)):
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError(f"--{name} must be finite and positive")
    try:
        limit, source = memory_limit()
    except ValueError:
        if memory_limit_gib is None:
            raise
        limit, source = int(memory_limit_gib * 2**30), "--memory-limit-gib"
    if memory_limit_gib is not None and int(memory_limit_gib * 2**30) < limit:
        limit, source = int(memory_limit_gib * 2**30), "--memory-limit-gib"
    reserve = int(parent_reserve_gib * 2**30 if parent_reserve_gib is not None
                  else max(8 * 2**30, n_flights * 20 * 2**20))
    workers = max(1, min(params.n_pricing_workers, n_flights))
    hosts = allocated_worker_hosts()
    n_nodes = max(1, min(len(hosts), workers))
    budget = search_memory_bytes(
        limit, workers, n_flights, parent_reserve_bytes=reserve, n_nodes=n_nodes,
    )
    requested = params.zeta_search_memory_bytes
    if requested is not None:
        budget = min(budget, requested)
    return replace(params, zeta_search_memory_bytes=budget), {
        "memory_limit_bytes": limit, "memory_limit_source": source,
        "parent_reserve_bytes": reserve, "effective_workers": workers,
        "worker_nodes": n_nodes,
        "workers_per_node": list(workers_per_host_counts(workers, n_nodes)),
        "requested_search_memory_bytes": requested,
        "search_memory_bytes": budget, "search_label_cap": search_label_cap(budget),
    }


def peak_rss_bytes() -> dict[str, int]:
    """Peak RSS of this process and of its largest finished child (Linux reports KiB)."""
    scale = 1 if sys.platform == "darwin" else 1024
    return {"self": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale,
            "largest_child": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * scale}


def write_new(path: Path, data: bytes) -> None:
    """Write ``path`` atomically and only if it does not exist yet.

    The bytes go to a private temporary file that is then hard-linked into place, so a
    concurrent writer or an interruption can never leave a partial or overwritten file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_bytes(data)
    try:
        os.link(temporary, path)
    except FileExistsError:
        raise SystemExit(f"{path} exists; measurements never overwrite a report") from None
    finally:
        temporary.unlink()


def _first_free_shift(
    base_col: Any,
    zg: Any,
    model: Any,
    loads: Any,
    row_index: Any,
    is_expired: Any,
) -> tuple[Any | None, int, bool]:
    """
    Find the earliest departure step at or after ``base_col.departure_step`` fitting ``loads``.

    Parameters
    ------------
    - base_col (Column): candidate trajectory at its base departure step.
    - zg (ZetaGraph): flight graph owning ``latest_departure_step`` and canonicalization.
    - model (CostModel): objective cost model.
    - loads (Counter): running row occupancy across already-accepted FCFS flights.
    - row_index (RowIndex): capacity lookup per row.
    - is_expired (Callable[[], bool]): deadline predicate checked before each step.

    Return
    --------
    - output (tuple[Column | None, int, bool]): ``(chosen_column, shift_steps, base_rejected)``.
    """
    for step in range(base_col.departure_step, zg.fg.latest_departure_step + 1):
        if is_expired():
            break
        delta = step - base_col.departure_step
        cand = (
            zg.canonical_column(base_col, model)
            if delta == 0
            else zg.shift_seed_column(base_col, delta, model)
        )
        if cand is None:
            return None, 0, step == base_col.departure_step
        if all(loads[row] < row_index.cap(row) for row in cand.claims):
            return cand, delta, False
    return None, 0, False


def prepare_zeta_seeds(
    mode: str,
    reqs: Any,
    config: Any,
    statics: Any,
    solve_params: Any,
    options: Any,
    *,
    fcfs_leg_seconds: float | None = None,
) -> tuple[Any, dict[int, tuple[Any, ...]] | None, dict[str, Any]]:
    """
    Build requested initial seed columns and adjusted parameters for a Zeta CG solve.

    Parameters
    ------------
    - mode (str): one of ``ZETA_SEED_MODES``.
    - reqs (Sequence[FlightRequest]): cohort flight requests in any order.
    - config (SimConfig): simulator configuration shared by seeding and solve.
    - statics (Iterable): permanent terminal walls.
    - solve_params (ColGenParams): baseline solver parameters.
    - options (ZetaOptions): Zeta search domain options.
    - fcfs_leg_seconds (float | None): per-flight timeout when ``mode == 'zeta_fcfs'``.

    Return
    --------
    - output (tuple[ColGenParams, dict[int, tuple[Column, ...]] | None, dict[str, Any]]):
      updated solver parameters, optional explicit ``seed_columns`` mapping, and preparation stats.
    """
    if mode not in ZETA_SEED_MODES:
        raise ValueError(f"unsupported zeta seed mode: {mode!r}")
    if mode == "default":
        return solve_params, None, {"mode": "default", "prep_s": 0.0}
    if mode == "unshifted_lanes":
        return (
            replace(solve_params, seed_nominal_routes=True, seed_ladder_steps=0),
            None,
            {"mode": "unshifted_lanes", "prep_s": 0.0},
        )

    from collections import Counter
    from freespace_sim.planner.colgen.network import FlightGraphInfeasible, RowIndex, build_flight_graph
    from freespace_sim.planner.colgen.objective import cost_model
    from freespace_sim.planner.colgen.zeta import ZetaGraph, _column
    from freespace_sim.planner.colgen.zeta_pool import ZetaPricingPool
    from freespace_sim.planner.colgen.zeta_solver import _terminal_catalog, tighten_zeta_options

    prep_started = time.monotonic()
    budget_s = max(1.0, solve_params.time_limit_s - solve_params.effective_ip_reserve_s)
    mono_deadline = prep_started + budget_s
    perf_deadline = time.perf_counter() + budget_s
    fcfs_ordered = sorted(reqs, key=lambda request: request.sort_key())
    model = cost_model(config, solve_params)
    catalog = _terminal_catalog(fcfs_ordered, statics, config)
    if mode == "zeta_fcfs" and (
        solve_params.cell_capacity > 1 or solve_params.ground_pad_capacity > 1
    ):
        raise ValueError(
            "--zeta-seed zeta_fcfs uses the 3D single-occupancy ledger and requires "
            "cell_capacity=1 and ground_pad_capacity=1"
        )
    row_index = RowIndex(
        cell_capacity=solve_params.cell_capacity,
        ground_pad_capacity=solve_params.ground_pad_capacity,
    )
    for _point, terminal in catalog.entries:
        row_index.register_terminal(terminal)
    for req in fcfs_ordered:
        if req.parked_since_s is not None or req.pad_hold_after_s > 0.0:
            raise NotImplementedError(
                f"flight {req.flight_id}: Zeta column generation does not support "
                "single-leg parked_since_s or pad_hold_after_s holds"
            )
    if mode == "zeta_fcfs" and any(req.return_to_origin for req in fcfs_ordered):
        raise ValueError(
            "--zeta-seed zeta_fcfs only supports one-way requests; "
            "use default, straight_fcfs, or astar_fcfs for round trips"
        )
    use_ground_pad_rows = any(req.return_to_origin for req in fcfs_ordered)
    fgs: dict[int, Any] = {}
    zgs: dict[int, Any] = {}
    for request in fcfs_ordered:
        try:
            fg = (
                build_flight_graph(request, config, catalog, solve_params, _ground_pad_rows=True)
                if use_ground_pad_rows
                else build_flight_graph(request, config, catalog, solve_params)
            )
            fgs[request.flight_id] = fg
            zgs[request.flight_id] = ZetaGraph(fg, config, row_index, options)
        except FlightGraphInfeasible:
            continue

    if not zgs:
        return (
            replace(solve_params, seed_nominal_routes=True, seed_ladder_steps=0),
            None,
            {
                "mode": mode,
                "prep_s": time.monotonic() - prep_started,
                "seeded_flights": 0,
                "jointly_claim_feasible": True,
            },
        )

    supplied: dict[int, tuple[Any, ...]] = {}
    shifted_flights = 0
    total_shift_steps = 0
    jointly_feasible = True
    extra: dict[str, Any] = {}

    if mode in ("single_straight", "straight_fcfs"):
        base_seed_params = replace(solve_params, seed_nominal_routes=True, seed_ladder_steps=0)
        if solve_params.n_pricing_workers > 0 and len(zgs) > 1:
            with ZetaPricingPool(zgs, base_seed_params) as seed_pool:
                sweep = seed_pool.run_seed_sweep({}, frozenset(), perf_deadline)
            if sweep.failure is not None:
                raise RuntimeError(f"seed pool failed: {sweep.failure} ({sweep.failure_detail})")
            primaries = {fid: seed.columns[0] for fid, seed in sweep.results if seed.columns}
        else:
            primaries = {}
            for fid, zg in zgs.items():
                cols = zg.seed_columns(base_seed_params, deadline=perf_deadline)
                if cols:
                    primaries[fid] = cols[0]
        if mode == "single_straight":
            supplied = {fid: (col,) for fid, col in primaries.items()}
            loads = Counter(row for cols in supplied.values() for row in cols[0].claims)
            jointly_feasible = all(load <= row_index.cap(row) for row, load in loads.items())
        else:
            loads = Counter()
            for request in fcfs_ordered:
                fid = request.flight_id
                zg = zgs.get(fid)
                primary = primaries.get(fid)
                if zg is None or primary is None:
                    continue
                chosen, shift_steps, _ = _first_free_shift(
                    primary, zg, model, loads, row_index, lambda: time.perf_counter() >= perf_deadline,
                )
                if chosen is not None:
                    if shift_steps > 0:
                        shifted_flights += 1
                        total_shift_steps += shift_steps
                    loads.update(chosen.claims)
                    supplied[fid] = (chosen,)
    elif mode == "astar_fcfs":
        from freespace_sim.planner.colgen.warm_start import astar_initial_routes

        astar_bases, astar_stats = astar_initial_routes(
            fcfs_ordered, config, list(catalog.entries), fgs, model, mono_deadline,
        )
        loads = Counter()
        zeta_rejected = 0
        for request in fcfs_ordered:
            fid = request.flight_id
            base_col = astar_bases.get(fid)
            zg = zgs.get(fid)
            if base_col is None or zg is None:
                continue
            chosen, shift_steps, rejected = _first_free_shift(
                base_col, zg, model, loads, row_index, lambda: time.monotonic() >= mono_deadline,
            )
            if rejected:
                zeta_rejected += 1
            if chosen is not None:
                if shift_steps > 0:
                    shifted_flights += 1
                    total_shift_steps += shift_steps
                loads.update(chosen.claims)
                supplied[fid] = (chosen,)
        extra = {"astar_stats": astar_stats, "zeta_domain_rejected": zeta_rejected}
    elif mode == "zeta_fcfs":
        from freespace_sim.planner.zeta.fcfs import run_fcfs
        from freespace_sim.planner.zeta.planner import ZetaPlannerParams

        fcfs_options = tighten_zeta_options(options, solve_params.zeta_search_memory_bytes)
        leg_s = 10.0 if fcfs_leg_seconds is None else fcfs_leg_seconds
        routes, _fcfs_intents, fcfs_stats = run_fcfs(
            config,
            list(fcfs_ordered),
            tuple(catalog.entries),
            ZetaPlannerParams(
                options=fcfs_options,
                objective=solve_params.objective,
                max_air_overrun_hops=solve_params.max_air_overrun_hops,
                time_limit_s=leg_s,
            ),
            deadline=mono_deadline,
        )
        jointly_feasible = fcfs_stats["violated_rows"] == 0
        for route in routes.values():
            col = _column(route)
            if col is not None:
                supplied[col.flight_id] = (col,)
                if col.flight_id in zgs and col.departure_step > zgs[col.flight_id].fg.base_step:
                    shifted_flights += 1
                    total_shift_steps += col.departure_step - zgs[col.flight_id].fg.base_step
        extra = {
            "fcfs_leg_seconds": leg_s,
            "fcfs_elapsed_s": fcfs_stats["elapsed_s"],
            "fcfs_pricing_wall_s": fcfs_stats["pricing_wall_s"],
            "fcfs_searches_complete": fcfs_stats["searches_complete"],
        }

    if not supplied:
        raise RuntimeError(f"--zeta-seed {mode} produced no valid seed columns")

    prep_s = time.monotonic() - prep_started
    physical_cost = math.fsum(cols[0].delay_s for cols in supplied.values())
    seed_info = {
        "mode": mode,
        "prep_s": prep_s,
        "flights": len(reqs),
        "seeded_flights": len(supplied),
        "unseeded_flights": len(reqs) - len(supplied),
        "shifted_flights": shifted_flights,
        "total_shift_steps": total_shift_steps,
        "jointly_claim_feasible": jointly_feasible,
        "seeded_physical_cost": physical_cost,
        "seeded_objective_cost": physical_cost + (len(reqs) - len(supplied)) * solve_params.M,
        **extra,
    }
    remaining_s = max(1.0, solve_params.time_limit_s - prep_s)
    effective_reserve = (
        None if solve_params.ip_reserve_s is None else min(solve_params.ip_reserve_s, 0.5 * remaining_s)
    )
    next_params = replace(
        solve_params,
        seed_nominal_routes=False,
        seed_ladder_steps=0,
        time_limit_s=remaining_s,
        ip_reserve_s=effective_reserve,
    )
    return next_params, supplied, seed_info


def run_sequence(args: argparse.Namespace, arms: list[str]) -> None:
    """Run each arm in its own interpreter so no cache or allocator state carries over.

    Parameters
    ------------
    - args (argparse.Namespace): parsed options shared by every arm.
    - arms (list[str]): pricing kinds in run order.

    Return
    --------
    - output (None): each arm writes ``<out stem>-<arm>.json``; a failed arm stops the rest.
      The input and options files are frozen once beside the outputs, so every arm solves
      the same bytes even if the originals change mid-run.
    """
    outputs = [args.out.with_name(f"{args.out.stem}-{arm}.json") for arm in arms]
    existing = [str(path) for path in outputs if path.exists()]
    if existing:
        raise SystemExit(f"refusing to overwrite {existing}")
    frozen_input = args.out.with_name(f"{args.out.stem}-input.json")
    write_new(frozen_input, args.input.read_bytes())
    shared = ["--input", str(frozen_input), "--workers", str(args.workers)]
    if args.stop_after:
        shared += ["--stop-after", args.stop_after]
    if args.gurobi_threads is not None:
        shared += ["--gurobi-threads", str(args.gurobi_threads)]
    if args.options_file is not None:
        frozen_options = args.out.with_name(f"{args.out.stem}-options.json")
        write_new(frozen_options, args.options_file.read_bytes())
        shared += ["--options-file", str(frozen_options)]
    for flag, value in (("--memory-limit-gib", args.memory_limit_gib),
                        ("--parent-reserve-gib", args.parent_reserve_gib)):
        if value is not None:
            shared += [flag, str(value)]
    if args.count:
        shared += ["--count", str(args.count)]
    if getattr(args, "cell_capacity", None) is not None:
        shared += ["--cell-capacity", str(args.cell_capacity)]
    if getattr(args, "ground_pad_capacity", None) is not None:
        shared += ["--ground-pad-capacity", str(args.ground_pad_capacity)]
    for pair in getattr(args, "config", ()):
        shared += ["--config", pair]
    for pair in args.param:
        shared += ["--param", pair]
    if args.flight_records:
        shared.append("--flight-records")
    zeta_seed = getattr(args, "zeta_seed", "default")
    fcfs_leg_seconds = getattr(args, "zeta_fcfs_leg_seconds", None)
    for arm, out in zip(arms, outputs):
        command = [sys.executable, "-m", "experiments.colgen_full_cohort", *shared,
                   "--pricing", arm, "--out", str(out)]
        if arm == "zeta":
            for pair in args.zeta_option:
                command += ["--zeta-option", pair]
            if zeta_seed != "default":
                command += ["--zeta-seed", zeta_seed]
            if fcfs_leg_seconds is not None:
                command += ["--zeta-fcfs-leg-seconds", str(fcfs_leg_seconds)]
        subprocess.run(command, check=True)


def main(argv: list[str] | None = None, *, report_imports: Callable[[Path, int], None] | None = None) -> None:
    """Run one fixed cohort through the requested timing boundary.

    Parameters
    ------------
    - argv (list[str] | None): CLI arguments, defaulting to the current command line.
    - report_imports (Callable | None): import-study callback receiving the output path
      and flight count. When provided, finish immediately after loading the solver.

    Return
    --------
    - output (None): writes a preparation, solve or import-study report.
    """
    entry_started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pricing", required=True,
                        help="dp, zeta, or a comma-separated sequence such as dp,zeta")
    parser.add_argument("--stop-after", choices=("prepare", "warmup"),
                        help="write a setup report after loading the input and required native "
                             "code, or after the additional two-flight warm-up")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--gurobi-threads", type=int, default=None,
                        help="master LP/IP threads; default keeps COLGEN_GUROBI_THREADS or the solver default")
    parser.add_argument("--count", type=int, default=None,
                        help="solve only the first N requests in FCFS order")
    parser.add_argument("--cell-capacity", type=int, default=None,
                        help="2D airspace cell sector capacity (overrides ColGenParams.cell_capacity)")
    parser.add_argument("--ground-pad-capacity", type=int, default=None,
                        help="customer ground-pad capacity (overrides ColGenParams.ground_pad_capacity)")
    parser.add_argument("--config", action="append", default=[],
                        help="SimConfig override NAME=VALUE (repeatable; applies to both arms)")
    parser.add_argument("--param", action="append", default=[],
                        help="ColGenParams override NAME=VALUE (repeatable; applies to both arms)")
    parser.add_argument("--zeta-option", action="append", default=[],
                        help="ZetaOptions override NAME=VALUE (repeatable; zeta arm only)")
    parser.add_argument("--zeta-seed", choices=ZETA_SEED_MODES, default="default",
                        help="Zeta initial-column seeding strategy (zeta arm only)")
    parser.add_argument("--zeta-fcfs-leg-seconds", type=float, default=None,
                        help="per-leg timeout for --zeta-seed zeta_fcfs (default 10.0)")
    parser.add_argument("--flight-records", action="store_true",
                        help="keep per-flight pricing records in each round's history")
    parser.add_argument("--options-file", type=Path, default=None,
                        help='JSON {"params": {...}, "zeta_options": {...}} field overrides')
    parser.add_argument("--memory-limit-gib", type=float, default=None,
                        help="lower the detected memory allocation used to size the Zeta cap")
    parser.add_argument("--parent-reserve-gib", type=float, default=None,
                        help="parent peak set aside before splitting memory over workers")
    args = parser.parse_args(argv)
    _mark("arguments_parsed")
    arms = args.pricing.split(",")
    if not arms or any(arm not in ("dp", "zeta") for arm in arms):
        raise SystemExit("--pricing takes dp, zeta, or a comma-separated sequence of them")
    if (args.zeta_seed != "default" or args.zeta_fcfs_leg_seconds is not None) and "zeta" not in arms:
        raise SystemExit("--zeta-seed applies only to --pricing zeta")
    if args.zeta_fcfs_leg_seconds is not None:
        if args.zeta_seed != "zeta_fcfs":
            raise SystemExit("--zeta-fcfs-leg-seconds applies only with --zeta-seed zeta_fcfs")
        if not (math.isfinite(args.zeta_fcfs_leg_seconds) and args.zeta_fcfs_leg_seconds > 0):
            raise SystemExit("--zeta-fcfs-leg-seconds must be finite and positive")
    param_overrides, zeta_overrides, options_record = resolve_overrides(args)
    for flag_name, field_name in (
        ("--cell-capacity", "cell_capacity"),
        ("--ground-pad-capacity", "ground_pad_capacity"),
    ):
        raw_cap = getattr(args, field_name)
        if raw_cap is not None:
            cap_val = typed_value(field_name, raw_cap, "int", flag_name)
            if cap_val < 1 or cap_val > 2_147_483_647:
                raise SystemExit(f"{flag_name} must be in [1, 2147483647], got {cap_val}")
            if field_name in param_overrides and param_overrides[field_name] != cap_val:
                raise SystemExit(
                    f"conflicting {field_name} overrides: {flag_name}={cap_val} vs "
                    f"--param {field_name}={param_overrides[field_name]}"
                )
            param_overrides[field_name] = cap_val
    config_overrides = resolve_config_overrides(args)
    if args.zeta_seed == "zeta_fcfs" and (
        param_overrides.get("cell_capacity", 1) > 1
        or param_overrides.get("ground_pad_capacity", 1) > 1
    ):
        raise SystemExit(
            "--zeta-seed zeta_fcfs requires cell_capacity=1 and ground_pad_capacity=1"
        )
    if (
        param_overrides.get("cell_capacity", 1) > 1
        and "flight_levels_m" in config_overrides
        and len(config_overrides["flight_levels_m"]) not in (1, param_overrides["cell_capacity"])
    ):
        raise SystemExit(
            "cell_capacity > 1 requires a single nominal flight level "
            "(len(cfg.flight_levels_m) == 1) or len(cfg.flight_levels_m) == cell_capacity"
        )
    if (
        param_overrides.get("cell_capacity", 1) > 1
        and "flight_levels_m" in config_overrides
        and len(config_overrides["flight_levels_m"]) == param_overrides["cell_capacity"]
        and param_overrides.get("ground_pad_capacity", 1) != 1
    ):
        raise SystemExit(
            "unified 2D + 3D lift (len(cfg.flight_levels_m) == cell_capacity) "
            "requires ground_pad_capacity=1"
        )
    _mark("option_imports_resolved")
    if len(arms) > 1:
        run_sequence(args, arms)
        return
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; measurements never overwrite a report")
    if args.zeta_option and args.pricing != "zeta":
        raise SystemExit("--zeta-option applies only to --pricing zeta")
    if args.gurobi_threads is not None:
        os.environ["COLGEN_GUROBI_THREADS"] = str(args.gurobi_threads)
    input_bytes = args.input.read_bytes()
    _mark("input_read")

    from freespace_sim.planner.colgen.network import terminal_catalog
    from freespace_sim.planner.colgen.objective import cost_model, level_altitude_s
    from freespace_sim.planner.colgen.params import ColGenParams
    from freespace_sim.planner.colgen.solver import (
        _sector_capacity_diagnostics,
        _static_wall_conflict,
    )
    from freespace_sim.planner.colgen.translate import column_to_intent
    from freespace_sim.planner.colgen.zeta import ZetaOptions
    from freespace_sim.verify import find_interflight_conflict

    _mark("audit_imports_loaded")
    started = time.monotonic()
    cfg, requests, terms, captured = load_input(input_bytes, args.count)
    if config_overrides:
        cfg = replace(cfg, **config_overrides)
    names = {field.name for field in fields(ColGenParams) if field.init}
    unknown = sorted(set(captured) - names)
    if unknown:
        raise SystemExit(f"captured params unknown to this checkout: {unknown}")
    overrides = {"n_pricing_workers": args.workers, "solver": "gurobi", **param_overrides}
    params = ColGenParams(**{**captured, **overrides})
    if args.zeta_seed == "zeta_fcfs" and (
        params.cell_capacity > 1 or params.ground_pad_capacity > 1
    ):
        raise SystemExit(
            "--zeta-seed zeta_fcfs requires cell_capacity=1 and ground_pad_capacity=1"
        )
    if params.cell_capacity > 1 and cfg.n_levels not in (1, params.cell_capacity):
        raise SystemExit(
            "cell_capacity > 1 requires a single nominal flight level "
            "(len(cfg.flight_levels_m) == 1) or len(cfg.flight_levels_m) == cell_capacity"
        )
    if (
        params.cell_capacity > 1
        and cfg.n_levels == params.cell_capacity
        and params.ground_pad_capacity != 1
    ):
        raise SystemExit(
            "unified 2D + 3D lift (len(cfg.flight_levels_m) == cell_capacity) "
            "requires ground_pad_capacity=1"
        )
    # The Zeta solver requires both flags to agree; the ColGenParams one is the single knob.
    options = (ZetaOptions(**{**ZETA_DEFAULTS, **zeta_overrides,
                              "turn_below_90": params.turn_below_90})
               if args.pricing == "zeta" else None)
    sizing = None
    if args.pricing == "zeta":
        try:
            params, sizing = size_search_memory(
                params, len(requests), args.memory_limit_gib, args.parent_reserve_gib,
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    input_s = time.monotonic() - started
    _mark("input_rebuilt")

    zeta_seed_prep: dict[str, Any] | None = None
    effective_params: Any = params
    if args.pricing == "zeta":
        from freespace_sim.planner.colgen.zeta_solver import solve_zeta
        from freespace_sim.planner.zeta.native import prepare_compiled_loop

        def solve(reqs: Any, config: Any, statics: Any, solve_params: Any) -> Any:
            """Run the Zeta pricing solve."""
            nonlocal zeta_seed_prep, effective_params
            if args.zeta_seed == "default" or reqs is not requests:
                return solve_zeta(reqs, config, statics, solve_params, options=options)
            next_params, supplied, prep_info = prepare_zeta_seeds(
                args.zeta_seed,
                reqs,
                config,
                statics,
                solve_params,
                options,
                fcfs_leg_seconds=args.zeta_fcfs_leg_seconds,
            )
            zeta_seed_prep = prep_info
            effective_params = next_params
            if supplied is None:
                return solve_zeta(reqs, config, statics, next_params, options=options)
            return solve_zeta(
                reqs,
                config,
                statics,
                next_params,
                options=options,
                seed_columns=supplied,
            )
    else:
        from freespace_sim.planner.colgen.solver import ColGenSolver

        dp_rounds: list[dict[str, Any]] = []
        dp_last_master: Any = None
        # Model objects and per-column arrays stay out of the report; per-flight lists only
        # with --flight-records, matching the Zeta history.
        skipped = {"master", "lp_x", "lp_columns", "capacity_duals"}

        def record_round(state: dict[str, Any]) -> None:
            """Keep DP's per-round evidence, which it exposes only through this callback."""
            nonlocal dp_last_master
            dp_last_master = state.get("master")
            dp_rounds.append({key: value for key, value in state.items() if key not in skipped
                              and (args.flight_records or not isinstance(value, (list, tuple, dict)))})

        def solve(reqs: Any, config: Any, statics: Any, solve_params: Any) -> Any:
            """Run the production DP pricing solve, recording each round."""
            nonlocal dp_last_master
            dp_rounds.clear()
            dp_last_master = None
            return ColGenSolver().solve(reqs, config, statics, solve_params, on_iteration=record_round)

    _mark("solver_imported")
    if report_imports is not None:
        report_imports(args.out, len(requests))
        return

    native_prepare_s = 0.0
    artifact = None
    warmup_s = None
    with ExitStack() as probes:
        if _events is not None:
            from analysis.colgen.cohort_phase_probe import install
            probes.callback(install(_mark))
        _mark("probe_ready")
        if options is not None and options.compiled_loop:
            started = time.monotonic()
            artifact = prepare_compiled_loop()
            native_prepare_s = time.monotonic() - started
        _mark("native_prepared")

        if args.stop_after != "prepare":
            warm_cfg, warm_requests, warm_params = warm_case(cfg, params)
            _mark("warmup_start")
            warm_started = time.monotonic()
            if options is not None and options.endpoint_dp_check:
                from freespace_sim.planner.zeta.endpoint_dp import warm_endpoint_dp
                warm_endpoint_dp()
            if options is not None and args.zeta_seed == "astar_fcfs":
                from freespace_sim import sim
                sim.run(
                    replace(warm_cfg, planner="astar"),
                    requests=list(warm_requests[:1]),
                    planner_name="astar",
                )
            warm_result = solve(warm_requests, warm_cfg, (), warm_params)
            if _events is not None:
                _mark("warm_result", stats={k: v for k, v in warm_result.stats.items()
                                            if k.endswith("_s") or k == "termination_reason"})
            del warm_result
            warmup_s = time.monotonic() - warm_started
            _mark("warmup_end")

        if args.stop_after is None:
            print(json.dumps({"event": "solve_start", "pricing": args.pricing,
                              "flights": len(requests)}), flush=True)
            solve_started_ns = time.monotonic_ns()
            result = solve(requests, cfg, terms, params)
            solve_ended_ns = time.monotonic_ns()
            solve_s = (solve_ended_ns - solve_started_ns) / 1e9
            _mark("solve_end", start_ns=solve_started_ns, ns=solve_ended_ns)

    if args.stop_after:
        setup = {"stopped_after": args.stop_after, "pricing": args.pricing, "flights": len(requests),
                 "zeta_seed": args.zeta_seed if args.pricing == "zeta" else None,
                 "input_sha256": hashlib.sha256(input_bytes).hexdigest(),
                 "config_overrides": config_overrides, "params": asdict(params),
                 "zeta_options": asdict(options) if options is not None else None,
                 "entry_to_setup_end_s": time.monotonic() - entry_started,
                 "input_s": input_s, "native_prepare_s": native_prepare_s, "native_artifact": artifact,
                 "warmup_s": warmup_s, "solve_s": None}
        write_new(args.out, (json.dumps(json_safe(setup), indent=2) + "\n").encode())
        _finish_trace(args.out)
        return

    audit_started = time.monotonic()
    by_id = {request.flight_id: request for request in requests}
    result_intents = getattr(result, "intents", None)
    intents = (dict(result_intents) if result_intents is not None else
               {fid: column_to_intent(column, by_id[fid], cfg)
                for fid, column in result.columns.items()})
    selected_cols = getattr(result, "columns", {}) or {}
    audit_catalog = terminal_catalog(requests, terms, cfg)
    audit_terms = audit_catalog.entries
    use_lifted_3d = (
        effective_params.cell_capacity > 1 and cfg.n_levels == effective_params.cell_capacity
    )
    use_2d_audit = (not use_lifted_3d) and (
        effective_params.cell_capacity > 1 or effective_params.ground_pad_capacity > 1
    )
    conflict = (
        _static_wall_conflict(list(intents.values()), cfg, audit_terms)
        if use_2d_audit
        else find_interflight_conflict(list(intents.values()), cfg, audit_terms)
    )
    model = cost_model(cfg, params)
    physical = math.fsum(model.intent_cost(intent, cfg) for intent in intents.values())
    ground_s = math.fsum(intent.ground_delay_s for intent in intents.values())
    hold_s = math.fsum(intent.air_hold_s for intent in intents.values())
    detour_s = math.fsum(intent.air_detour_m / cfg.nominal_speed_mps for intent in intents.values())
    from freespace_sim.planner.route_cost import evaluate_cost

    if use_lifted_3d:
        from freespace_sim.planner.colgen.lift_3d import _intent_excess_alt_s, _intent_level_info

        altitude_s = math.fsum(_intent_excess_alt_s(intent, cfg) for intent in intents.values())
        lbl_counts = Counter(_intent_level_info(intent, cfg)[0] for intent in intents.values())
        ordered_lbls = [f"{lz:g}m" for lz in cfg.flight_levels_m] + ["mid"]
        level_counts = {lbl: int(lbl_counts[lbl]) for lbl in ordered_lbls if lbl_counts[lbl]}
    else:
        altitude_s = math.fsum(
            level_altitude_s(cfg, col.level, legs=2 if col.is_round_trip else 1)
            for col in selected_cols.values()
        )
        level_counts = {
            str(cfg.flight_levels_m[lvl]): int(cnt)
            for lvl, cnt in sorted(Counter(col.level for col in selected_cols.values()).items())
        }
    master_obj = getattr(result, "master", None) if args.pricing == "zeta" else dp_last_master
    if master_obj is not None:
        violated_rows = len(master_obj.violated_claim_rows(selected_cols))
    else:
        from freespace_sim.planner.colgen.network import RowIndex

        audit_ri = RowIndex(
            cell_capacity=effective_params.cell_capacity,
            ground_pad_capacity=effective_params.ground_pad_capacity,
        )
        for _pt, term in audit_terms:
            audit_ri.register_terminal(term)
        loads = Counter(row for col in selected_cols.values() for row in col.claims)
        violated_rows = sum(1 for row, load in loads.items() if load > audit_ri.cap(row))
    stats_src = result.stats
    if "collision_audit_mode" in stats_src and "static_level_coloring" in stats_src:
        sector_2d = {
            "cell_capacity": stats_src["cell_capacity"],
            "ground_pad_capacity": stats_src["ground_pad_capacity"],
            "collision_audit_mode": stats_src["collision_audit_mode"],
            "cell_row_peak_occupancy": stats_src["cell_row_peak_occupancy"],
            "cell_row_occupancy_histogram": stats_src["cell_row_occupancy_histogram"],
            "ground_pad_peak_occupancy": stats_src["ground_pad_peak_occupancy"],
            "static_level_coloring": stats_src["static_level_coloring"],
            "lift_3d": stats_src.get("lift_3d"),
        }
    else:
        sector_2d = _sector_capacity_diagnostics(
            selected_cols,
            getattr(master_obj, "fixed_loads", {}) if master_obj is not None else {},
            effective_params,
            n_levels=cfg.n_levels,
        )
    primary_audit_s = time.monotonic() - audit_started
    primary_entry_to_audit_s = time.monotonic() - entry_started
    primary_peak_rss = peak_rss_bytes()
    cfg_lp_audit = replace(cfg, flight_levels_m=(cfg.flight_levels_m[0],)) if use_lifted_3d else cfg
    lp_vertex_integrality = _audit_lp_vertex_cdf(
        master_obj,
        requests=requests,
        cfg=cfg_lp_audit,
        pricing=args.pricing,
        zeta_options=options,
    )
    audit = {"served": len(intents), "denied": len(requests) - len(intents),
             "objective_cost_recomputed": physical + (len(requests) - len(intents)) * params.M,
             "cost_components": {
                 "ground_delay_s": ground_s, "air_hold_s": hold_s, "air_detour_s": detour_s,
                 "altitude_s": altitude_s,
                 "ground_cost": model.evaluate(ground_s=ground_s),
                 "hold_cost": model.evaluate(ground_s=0.0, air_hold_s=hold_s),
                 "detour_cost": model.evaluate(ground_s=0.0, air_detour_s=detour_s),
                 "altitude_cost": evaluate_cost(model, ground_s=0.0, altitude_s=altitude_s),
                 "denial_cost": (len(requests) - len(intents)) * params.M,
             },
             "flight_levels_m": cfg.flight_levels_m,
             "level_counts": level_counts,
             "lp_vertex_integrality": lp_vertex_integrality,
             "collision_audit_mode": sector_2d["collision_audit_mode"],
             "violated_rows": violated_rows,
             "sector_2d_diagnostics": sector_2d,
             "collision_pair": conflict,
             "all_intents_accepted": all(intent.accepted for intent in intents.values()),
             "audit_s": primary_audit_s}
    _mark("external_audit_end")
    entry_to_audit_s = primary_entry_to_audit_s
    stats = dict(result.stats)
    history = stats.pop("history", []) if args.pricing == "zeta" else list(dp_rounds)
    # DP rounds always carry their LP gap; a Zeta solver applies lp_gap only if its rounds do.
    lp_gap_applied = any(isinstance(row, dict) and "lp_gap" in row for row in history)
    report = {
        "pricing": args.pricing, "flights": len(requests),
        "input": str(args.input), "input_sha256": hashlib.sha256(input_bytes).hexdigest(),
        "workers": args.workers, "gurobi_threads": os.environ.get("COLGEN_GUROBI_THREADS"),
        "lp_gap_applied": lp_gap_applied,
        "params": asdict(effective_params), "param_overrides": overrides,
        "config_overrides": config_overrides,
        "zeta_options": None if options is None else asdict(options),
        "zeta_option_overrides": zeta_overrides if options is not None else None,
        "zeta_seed": args.zeta_seed if args.pricing == "zeta" else None,
        "zeta_seed_prep": zeta_seed_prep,
        "options_file": options_record,
        "memory_sizing": sizing,
        "entry_to_audit_s": entry_to_audit_s,
        "input_s": input_s, "native_prepare_s": native_prepare_s, "warmup_s": warmup_s, "solve_s": solve_s,
        "termination_reason": stats.get("termination_reason"),
        "peak_rss_bytes": primary_peak_rss, "audit": audit,
        "history": [{key: value for key, value in row.items()
                     if args.flight_records or key not in ("search_statuses", "flight_pricing")}
                    for row in history if isinstance(row, dict)],
        "stats": {key: value for key, value in stats.items()
                  if not key.endswith("_flight_records")},
        "hostname": socket.gethostname(), "python": sys.version, "platform": platform.platform(),
    }
    _mark("report_assembled")
    data = (json.dumps(json_safe(report), indent=2) + "\n").encode()
    _mark("report_encoded")
    write_new(args.out, data)
    _mark("report_written", size=len(data))
    print(json.dumps({"event": "done", "solve_s": solve_s, "served": audit["served"],
                      "termination": report["termination_reason"],
                      "collision": conflict is not None,
                      "violated_rows": violated_rows}), flush=True)
    if conflict is not None or violated_rows > 0 or not audit["all_intents_accepted"]:
        raise SystemExit(
            "audit failed: selected schedule collides, violates row capacity, "
            "or a route was not accepted"
        )
    _finish_trace(args.out)


if __name__ == "__main__":
    if not __package__:  # Direct-file invocations must also load tools from this checkout.
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    if os.environ.get("COHORT_IMPORT_STUDY") == "1":
        from analysis.colgen.cohort_import_study import run_study
        run_study(sys.argv[1:])
    elif os.environ.get("COHORT_PHASE_STUDY") == "1":
        from analysis.colgen.cohort_phase_study import run_study
        run_study(sys.argv[1:])
    elif os.environ.get("COHORT_IMPORT_CHILD") == "1":
        from analysis.colgen.cohort_import_study import begin_child, finish_child
        begin_child()
        main(report_imports=finish_child)
    else:
        main()
