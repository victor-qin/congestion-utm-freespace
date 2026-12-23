"""Persistent process workers for Zeta initial columns and frozen-dual pricing.

Each flight has one owner at a time, so its seed geometry and canonical-column caches survive
successive pricing sweeps. Before each pricing sweep, owners are rebalanced from the previous
measured task times (sticky longest-first packing): a few capped searches otherwise pile onto
one round-robin worker and set the sweep's wall time. Only columns a worker has not yet
received are shipped. Results are restored to flight order before master insertion.
The transport follows the production DP pool's raw spawn/pipe design: no queue-handler
threads, no worker respawn, explicit sweep epochs, and bounded process teardown.
"""

from __future__ import annotations

import gc
import itertools
from collections import OrderedDict, deque
import math
import multiprocessing as mp
import multiprocessing.connection as mp_connection
import os
import pickle
import resource
import sys
import time
import traceback
import uuid
import zlib
from collections.abc import Callable, Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass, field, replace
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from types import TracebackType
from typing import Any

from .network import RowKey
from .objective import cost_model
from .params import ColGenParams
from .pricing_pool import _worker_assignment
from .translate import Column
from .worker_hosts import (
    REMOTE_DRAIN_WAIT_S,
    RemoteHostGroup,
    WorkerHostError,
    WorkerHostTimeout,
    allocated_worker_hosts,
    ensure_nofile_limit,
    mark_process_dead,
    split_workers_across_hosts,
    workers_per_host_counts,
)
from .spatial_diversity import (
    ObstacleView,
    SweepObstacleIndex,
    ZetaObstacleResult,
    _col_identity_key,
    price_obstacle_views,
)
from .zeta import (
    ZetaGraph,
    ZetaPricingResult,
    _route,
    can_shift_column_steps,
    price_zeta,
    shift_claims_fast,
)

_GRACEFUL_STOP_S = 0.5
_KILL_JOIN_S = 5.0
# A flight leaves its current owner only when keeping it would exceed the balanced load by
# this factor and moving it beats paying the destination worker's cold graph rebuild.
_REBALANCE_SLACK = 1.05
_DEFAULT_MOVE_COST_S = 0.25
# Measured worker memory (.agent/zeta-runtime-main-20261120/README.md, "Safety cap"), all
# rounded up: peak resident growth of one best-first search per stored label (2.9-3.9 KB,
# linear from 100k to 4M labels), an idle worker (118 MB) and one priced flight graph kept
# between sweeps (38 MB). Re-measure whenever label storage changes (e.g. a numba loop).
SEARCH_BYTES_PER_LABEL = 4096
WORKER_BASE_BYTES = 128 * 2**20
GRAPH_RESIDENT_BYTES = 40 * 2**20
# Fraction of the memory limit the solve may plan to use; the rest absorbs allocator
# fragmentation, the operating system and measurement spread.
_MEMORY_HEADROOM = 0.8


@dataclass(frozen=True, slots=True)
class ZetaSeedResult:
    """Canonical initial columns from one flight, including a valid partial prefix.

    Attributes
    ------------
    - columns (tuple[Column, ...]): supplied, nominal and departure-ladder columns in order.
    - provided_primary (Column | None): first accepted supplied column, if any.
    - complete (bool): all seed candidates were examined before the deadline.
    - reason (str): ``complete`` or ``deadline``; neither certifies pricing.
    """

    columns: tuple[Column, ...]
    provided_primary: Column | None
    complete: bool
    reason: str


def _strip_column_claims(column: Column) -> Column:
    """Drop heavy reservation claims when shipping column keys to pricing workers."""
    return replace(column, claims=frozenset()) if column.claims else column


@dataclass(frozen=True, slots=True)
class _WireSeedResult:
    """Compact IPC wire form of ``ZetaSeedResult`` avoiding repeated seed-ladder RowKeys.

    Attributes
    ------------
    - base_columns (tuple[Column, ...]): full canonical columns constructed natively.
    - manifest (tuple[int | tuple[int, int, float, int], ...]): sequence of either indices
      into ``base_columns`` or ``(base_idx, departure_step, delay_s, delta_steps)`` tuples.
    - provided_primary_idx (int | None): index in reconstructed columns for ``provided_primary``.
    - complete (bool): all seed candidates were examined before the deadline.
    - reason (str): ``complete`` or ``deadline``.
    """

    base_columns: tuple[Column, ...]
    manifest: tuple[int | tuple[int, int, float, int], ...]
    provided_primary_idx: int | None
    complete: bool
    reason: str
    base_graph_certified: tuple[bool, ...] = ()

    def unpack_with_certified(self) -> tuple[ZetaSeedResult, tuple[bool, ...]]:
        """Reconstruct ``ZetaSeedResult`` paired with per-column ``graph`` authority flags.

        Parameters
        ------------
        - none: reads immutable wire fields on self.

        Return
        --------
        - output (tuple[ZetaSeedResult, tuple[bool, ...]]): reconstructed seed result and
          per-column booleans indicating whether the worker canonicalized each entry under
          the flight's primary search ``ZetaGraph`` (vs wider-radius ``supplied_graph``).
        """
        columns: list[Column] = []
        certified: list[bool] = []
        shifted_claims_cache: dict[tuple[int, int], frozenset[RowKey]] = {}
        cert_table = self.base_graph_certified
        has_cert = len(cert_table) == len(self.base_columns)
        for item in self.manifest:
            if isinstance(item, int):
                columns.append(self.base_columns[item])
                certified.append(cert_table[item] if has_cert else True)
                continue
            base_idx, departure_step, delay_s, delta_steps = item
            columns.append(
                _rebuild_shifted_column(
                    self.base_columns,
                    base_idx,
                    departure_step,
                    delay_s,
                    delta_steps,
                    shifted_claims_cache,
                )
            )
            certified.append(cert_table[base_idx] if has_cert else True)
        provided_primary = (
            None if self.provided_primary_idx is None else columns[self.provided_primary_idx]
        )
        return (
            ZetaSeedResult(tuple(columns), provided_primary, self.complete, self.reason),
            tuple(certified),
        )

    def unpack(self) -> ZetaSeedResult:
        """Reconstruct the exact ``ZetaSeedResult`` on the parent side."""
        return self.unpack_with_certified()[0]


@dataclass(frozen=True, slots=True)
class _WireKnownColumns:
    """Compact IPC payload for certified known columns avoiding thief recanonicalization.

    Attributes
    ------------
    - seed_wire (_WireSeedResult | None): compact seed-ladder wire representation when the
      receiving worker starts from the flight's cached seed prefix.
    - extra_columns (tuple[Column, ...]): non-seed or unsent delta columns shipped directly.
    - extra_certified (tuple[bool, ...]): per-entry flag indicating whether the column was
      previously canonicalized by a worker on the same search ``ZetaGraph``.
    """

    seed_wire: _WireSeedResult | None
    extra_columns: tuple[Column, ...]
    extra_certified: tuple[bool, ...]


@dataclass(frozen=True, slots=True)
class _WirePricingResult:
    """Compact IPC wire form of ``ZetaPricingResult`` avoiding repeated shifted RowKeys.

    Attributes
    ------------
    - base_result (ZetaPricingResult): pricing outcome carrying primary and ``extra_columns``
      with ``shifted_columns`` cleared for compact transport.
    - shifted_manifest (tuple[tuple[int, int, float, int] | Column, ...]): compact shift
      descriptors ``(anchor_idx, departure_step, delay_s, delta_steps)`` relative to
      ``(base_result.column, *base_result.extra_columns)``, or literal ``Column`` fallbacks.
    """

    base_result: ZetaPricingResult
    shifted_manifest: tuple[tuple[int, int, float, int] | Column, ...]

    def unpack(self) -> ZetaPricingResult:
        """Reconstruct ``ZetaPricingResult`` with full shifted ``Column`` objects on parent."""
        anchors: tuple[Column, ...] = (
            ((self.base_result.column,) if self.base_result.column is not None else ())
            + self.base_result.extra_columns
        )
        shifted_claims_cache: dict[tuple[int, int], frozenset[RowKey]] = {}
        shifted: list[Column] = []
        for item in self.shifted_manifest:
            if isinstance(item, Column):
                shifted.append(item)
                continue
            anchor_idx, departure_step, delay_s, delta_steps = item
            shifted.append(
                _rebuild_shifted_column(
                    anchors,
                    anchor_idx,
                    departure_step,
                    delay_s,
                    delta_steps,
                    shifted_claims_cache,
                )
            )
        return replace(self.base_result, shifted_columns=tuple(shifted))


def _rebuild_shifted_column(
    anchors: Sequence[Column],
    anchor_idx: int,
    departure_step: int,
    delay_s: float,
    delta_steps: int,
    claims_cache: dict[tuple[int, int], frozenset[RowKey]],
) -> Column:
    """Reconstruct one shifted Column from its anchor and cached fast-shifted RowKeys."""
    anchor = anchors[anchor_idx]
    if anchor.is_round_trip:
        raise RuntimeError("round-trip columns cannot be rebuilt from a shift manifest")
    cache_key = (anchor_idx, delta_steps)
    claims = claims_cache.get(cache_key)
    if claims is None:
        claims = shift_claims_fast(anchor.claims, delta_steps)
        claims_cache[cache_key] = claims
    return Column(
        anchor.flight_id,
        departure_step,
        anchor.level,
        anchor.origin_lane_idx,
        anchor.dest_lane_idx,
        anchor.cell_path,
        delay_s,
        claims,
    )


def _unpack_column_manifest(
    base_columns: Sequence[Column],
    manifest: Sequence[int | tuple[int, int, float, int]],
) -> list[Column]:
    """Reconstruct shifted ``Column`` instances from compact ``(base_idx, dep, delay, delta)`` tuples."""
    columns: list[Column] = []
    shifted_claims_cache: dict[tuple[int, int], frozenset[RowKey]] = {}
    for item in manifest:
        if isinstance(item, int):
            columns.append(base_columns[item])
            continue
        base_idx, departure_step, delay_s, delta_steps = item
        columns.append(
            _rebuild_shifted_column(
                base_columns, base_idx, departure_step, delay_s, delta_steps, shifted_claims_cache,
            )
        )
    return columns


@dataclass(frozen=True, slots=True)
class _WireObstacleResult:
    """Compact IPC wire form of ``ZetaObstacleResult`` avoiding repeated shifted RowKeys.

    Attributes
    ------------
    - primary_refs (tuple[tuple[str, int] | Column | None, ...]): references into
      newly unpacked columns ``("new", idx)``, caller ``known_columns`` ``("known", idx)``,
      or literal ``Column``/``None`` fallbacks.
    - base_columns (tuple[Column, ...]): unshifted base columns constructed on worker.
    - manifest (tuple[int | tuple[int, int, float, int], ...]): packed column manifest.
    - complete (bool): whether all views completed without cap or deadline exit.
    - reason (str): completion status code.
    - expanded (int): summed search expansions.
    - generated (int): summed generated labels.
    - wall_s (float): elapsed search seconds.
    """

    primary_refs: tuple[tuple[str, int] | Column | None, ...]
    base_columns: tuple[Column, ...]
    manifest: tuple[int | tuple[int, int, float, int], ...]
    complete: bool
    reason: str
    expanded: int
    generated: int
    wall_s: float

    def unpack(self, known_columns: Sequence[Column]) -> ZetaObstacleResult:
        """Reconstruct ``ZetaObstacleResult`` with full ``Column`` claims on parent."""
        unpacked = tuple(_unpack_column_manifest(self.base_columns, self.manifest))
        primaries: list[Column | None] = []
        for ref in self.primary_refs:
            if ref is None or isinstance(ref, Column):
                primaries.append(ref)
            else:
                kind, idx = ref
                primaries.append(unpacked[idx] if kind == "new" else known_columns[idx])
        return ZetaObstacleResult(
            primary_columns=tuple(primaries),
            columns=unpacked,
            complete=self.complete,
            reason=self.reason,
            expanded=self.expanded,
            generated=self.generated,
            wall_s=self.wall_s,
        )


def _pack_wire_obstacle_result(
    result: ZetaObstacleResult,
    known_columns: Sequence[Column],
) -> ZetaObstacleResult | _WireObstacleResult:
    """Compress newly discovered shifted columns and known primary references for IPC.

    Parameters
    ------------
    - result (ZetaObstacleResult): worker obstacle search result with new and primary columns.
    - known_columns (Sequence[Column]): flight's frozen known columns shared by worker and parent.

    Return
    --------
    - output (ZetaObstacleResult | _WireObstacleResult): compact wire wrapper referencing known or
      manifest-shifted columns, or ``result`` unchanged when empty.
    """
    if not result.columns and not result.primary_columns:
        return result
    known_lookup: dict[tuple[object, ...], int] = {}
    for idx, col in enumerate(known_columns):
        known_lookup.setdefault(_col_identity_key(col), idx)

    base_columns: list[Column] = []
    anchor_lookup: dict[tuple[int, int | None, int | None, tuple[tuple[int, int], ...]], int] = {}
    shifted_claims_cache: dict[tuple[int, int], frozenset[RowKey]] = {}
    manifest: list[int | tuple[int, int, float, int]] = []
    new_pos: dict[tuple[object, ...], int] = {}

    for col_idx, col in enumerate(result.columns):
        new_pos[_col_identity_key(col)] = col_idx
        if not col.is_round_trip:
            geom_key = (col.level, col.origin_lane_idx, col.dest_lane_idx, col.cell_path)
            anchor_idx = anchor_lookup.get(geom_key)
            if anchor_idx is not None:
                anchor = base_columns[anchor_idx]
                delta_steps = col.departure_step - anchor.departure_step
                cache_key = (anchor_idx, delta_steps)
                expected_claims = shifted_claims_cache.get(cache_key)
                if expected_claims is None:
                    expected_claims = shift_claims_fast(anchor.claims, delta_steps)
                    shifted_claims_cache[cache_key] = expected_claims
                if expected_claims == col.claims:
                    manifest.append((anchor_idx, col.departure_step, col.delay_s, delta_steps))
                    continue
            base_idx = len(base_columns)
            base_columns.append(col)
            anchor_lookup.setdefault(geom_key, base_idx)
            manifest.append(base_idx)
            continue
        base_idx = len(base_columns)
        base_columns.append(col)
        manifest.append(base_idx)

    primary_refs: list[tuple[str, int] | Column | None] = []
    for pcol in result.primary_columns:
        if pcol is None:
            primary_refs.append(None)
            continue
        pkey = _col_identity_key(pcol)
        if pkey in new_pos:
            primary_refs.append(("new", new_pos[pkey]))
            continue
        k_idx = known_lookup.get(pkey)
        if (
            k_idx is not None
            and known_columns[k_idx].claims == pcol.claims
            and known_columns[k_idx].delay_s == pcol.delay_s
        ):
            primary_refs.append(("known", k_idx))
            continue
        primary_refs.append(pcol)

    return _WireObstacleResult(
        primary_refs=tuple(primary_refs),
        base_columns=tuple(base_columns),
        manifest=tuple(manifest),
        complete=result.complete,
        reason=result.reason,
        expanded=result.expanded,
        generated=result.generated,
        wall_s=result.wall_s,
    )


def _pack_wire_pricing_result(result: ZetaPricingResult) -> ZetaPricingResult | _WirePricingResult:
    """Compress exact shifted micro-ladder columns for IPC transport when present.

    Parameters
    ------------
    - result (ZetaPricingResult): completed worker pricing outcome with optional shifted columns.

    Return
    --------
    - output (ZetaPricingResult | _WirePricingResult): compact wire wrapper when shifted columns
      match anchor claims, or ``result`` unchanged when no shifted columns exist.
    """
    if not result.shifted_columns:
        return result
    anchors: tuple[Column, ...] = (
        ((result.column,) if result.column is not None else ())
        + result.extra_columns
    )
    anchor_lookup: dict[tuple[int, int | None, int | None, tuple[tuple[int, int], ...]], int] = {}
    for idx, anchor in enumerate(anchors):
        key = (anchor.level, anchor.origin_lane_idx, anchor.dest_lane_idx, anchor.cell_path)
        anchor_lookup.setdefault(key, idx)
    shifted_claims_cache: dict[tuple[int, int], frozenset[RowKey]] = {}
    manifest: list[tuple[int, int, float, int] | Column] = []
    for col in result.shifted_columns:
        key = (col.level, col.origin_lane_idx, col.dest_lane_idx, col.cell_path)
        anchor_idx = anchor_lookup.get(key)
        # Round-trip shifts re-derive the return step, so they never travel as a manifest.
        if anchor_idx is not None and not col.is_round_trip:
            anchor = anchors[anchor_idx]
            delta_steps = col.departure_step - anchor.departure_step
            cache_key = (anchor_idx, delta_steps)
            expected_claims = shifted_claims_cache.get(cache_key)
            if expected_claims is None:
                expected_claims = shift_claims_fast(anchor.claims, delta_steps)
                shifted_claims_cache[cache_key] = expected_claims
            if expected_claims == col.claims:
                manifest.append((anchor_idx, col.departure_step, col.delay_s, delta_steps))
                continue
        manifest.append(col)
    return _WirePricingResult(replace(result, shifted_columns=()), tuple(manifest))


def _build_seed_columns_internal(
    graph: ZetaGraph, params: ColGenParams, supplied: Sequence[Column] = (),
    forbidden_rows: AbstractSet[RowKey] = frozenset(), deadline: float | None = None,
) -> tuple[ZetaSeedResult, _WireSeedResult]:
    """
    Construct canonical seed columns alongside their compact shifted wire representation.

    Parameters
    ------------
    - graph (ZetaGraph): flight graph owning seed path computation and canonicalization.
    - params (ColGenParams): column generation settings including seed ladder steps and stride.
    - supplied (Sequence[Column]): optional caller-supplied warm-start columns.
    - forbidden_rows (AbstractSet[RowKey]): hard-excluded capacity rows.
    - deadline (float | None): monotonic cutoff for seed construction.

    Return
    --------
    - output (tuple[ZetaSeedResult, _WireSeedResult]): full parent-ready seed result paired
      with the compact IPC wire representation for fast worker-to-parent transfer.
    """
    if deadline is not None and not math.isfinite(deadline):
        raise ValueError("deadline must be finite")
    if deadline is not None and time.perf_counter() >= deadline:
        empty_wire = _WireSeedResult((), (), None, False, "deadline")
        return ZetaSeedResult((), None, False, "deadline"), empty_wire
    graph.prepare(deadline)
    candidates = list(supplied)
    supplied_count = len(candidates)
    supplied_graph = graph
    if (supplied_count and graph.options.seed_validation_radius_m is not None
            and (graph.options.connection_mode != "full"
                 or graph.options.seed_validation_radius_m != graph.options.connection_radius_m)):
        supplied_graph = ZetaGraph(
            graph.fg, graph.cfg, graph.row_index,
            replace(graph.options, connection_mode="full", traversal="best_first",
                    connection_radius_m=graph.options.seed_validation_radius_m,
                    seed_validation_radius_m=None),
        )
    nominal = graph.seed_columns(params, deadline=deadline) if params.seed_nominal_routes else ()
    candidates.extend(nominal)
    model = cost_model(graph.cfg, params)
    columns: list[Column] = []
    seen: set[Column] = set()
    base_columns: list[Column] = []
    base_cert: list[bool] = []
    base_idx_by_col: dict[Column, int] = {}
    manifest: list[int | tuple[int, int, float, int]] = []
    provided_primary: Column | None = None
    provided_primary_idx: int | None = None

    def _intern_base(col: Column, is_graph_certified: bool) -> int:
        """Assign or reuse a compact base-column table index for wire serialization."""
        idx = base_idx_by_col.get(col)
        if idx is None:
            idx = len(base_columns)
            base_columns.append(col)
            base_cert.append(is_graph_certified)
            base_idx_by_col[col] = idx
        return idx

    for index, raw in enumerate(candidates):
        if deadline is not None and time.perf_counter() >= deadline:
            break
        authority = supplied_graph if index < supplied_count else graph
        column = authority.canonical_column(raw, model)
        if column is None or column in seen or not column.claims.isdisjoint(forbidden_rows):
            continue
        base_idx = _intern_base(column, authority is graph)
        manifest.append(base_idx)
        columns.append(column)
        seen.add(column)
        if index < supplied_count and provided_primary is None:
            provided_primary = column
            provided_primary_idx = len(columns) - 1

    if nominal and params.seed_ladder_steps > 0 and (deadline is None or time.perf_counter() < deadline):
        primary_raw = nominal[0]
        primary_col = graph.canonical_column(primary_raw, model)
        max_delta_steps = params.seed_ladder_steps * params.seed_ladder_stride
        dt = float(graph.cfg.dt_s)
        base_step = graph.fg.base_step
        latest_step = graph.fg.latest_departure_step
        primary_intent = graph.intent(primary_col) if primary_col is not None else None
        if (
            primary_col is not None
            and primary_intent is not None
            and max_delta_steps > 0
            and can_shift_column_steps(graph, primary_col, primary_intent, 0, max_delta_steps)
        ):
            primary_base_idx = _intern_base(primary_col, True)
            air_hold_s = float(primary_intent.air_hold_s)
            air_detour_s = float(primary_intent.air_detour_m) / float(graph.cfg.nominal_speed_mps)
            for shift in range(1, params.seed_ladder_steps + 1):
                if deadline is not None and time.perf_counter() >= deadline:
                    break
                delta_steps = shift * params.seed_ladder_stride
                departure = primary_col.departure_step + delta_steps
                if departure < base_step or departure > latest_step:
                    continue
                shifted_claims = shift_claims_fast(primary_col.claims, delta_steps)
                delay_s = model.evaluate(
                    ground_s=(departure - base_step) * dt,
                    air_hold_s=air_hold_s,
                    air_detour_s=air_detour_s,
                )
                column = Column(
                    primary_col.flight_id,
                    departure,
                    primary_col.level,
                    primary_col.origin_lane_idx,
                    primary_col.dest_lane_idx,
                    primary_col.cell_path,
                    delay_s,
                    shifted_claims,
                )
                graph._canonical[
                    (
                        column.flight_id,
                        departure,
                        column.level,
                        column.origin_lane_idx,
                        column.dest_lane_idx,
                        column.cell_path,
                        model,
                    )
                ] = _route(column)
                if column in seen or not shifted_claims.isdisjoint(forbidden_rows):
                    continue
                columns.append(column)
                seen.add(column)
                manifest.append((primary_base_idx, departure, delay_s, delta_steps))
        else:
            for shift in range(1, params.seed_ladder_steps + 1):
                if deadline is not None and time.perf_counter() >= deadline:
                    break
                delta_steps = shift * params.seed_ladder_stride
                departure = primary_raw.departure_step + delta_steps
                if departure < base_step or departure > latest_step:
                    continue
                column = graph.shift_seed_column(primary_raw, delta_steps, model)
                if column is None or column in seen or not column.claims.isdisjoint(forbidden_rows):
                    continue
                base_idx = _intern_base(column, True)
                manifest.append(base_idx)
                columns.append(column)
                seen.add(column)

    complete = deadline is None or time.perf_counter() < deadline
    reason = "complete" if complete else "deadline"
    seed_result = ZetaSeedResult(tuple(columns), provided_primary, complete, reason)
    wire_result = _WireSeedResult(
        tuple(base_columns), tuple(manifest), provided_primary_idx, complete, reason, tuple(base_cert),
    )
    return seed_result, wire_result


def build_seed_columns(
    graph: ZetaGraph, params: ColGenParams, supplied: Sequence[Column] = (),
    forbidden_rows: AbstractSet[RowKey] = frozenset(), deadline: float | None = None,
) -> ZetaSeedResult:
    """Construct and validate the same ordered initial pool in serial or in its owner.

    Parameters
    ------------
    - graph (ZetaGraph): persistent graph whose geometry remains available to pricing.
    - params (ColGenParams): objective and nominal/departure-ladder settings.
    - supplied (Sequence[Column]): optional columns to recanonicalize first. An explicit
      ``seed_validation_radius_m`` admits full-graph seeds at that radius into the fixed
      initial pool; later pricing still searches only the graph's connection domain.
    - forbidden_rows (AbstractSet[RowKey]): reservations unavailable to this solve.
    - deadline (float | None): absolute monotonic cutoff shared with pricing.

    Return
    --------
    - output (ZetaSeedResult): canonical, unique, allowed columns and completion status.
    """
    return _build_seed_columns_internal(graph, params, supplied, forbidden_rows, deadline)[0]


@dataclass(frozen=True, slots=True)
class ZetaSweepResult:
    """Collected task results, distinct from individual search certificates.

    Attributes
    ------------
    - results (tuple[tuple[int, ZetaPricingResult], ...]): received results in flight order.
    - complete (bool): every flight returned a result; capped searches still count.
    - failure (str | None): deadline, worker, or protocol failure; caps are not failures.
    - setup_s (float): startup time paid by this sweep, included in ``wall_s``.
    - wall_s (float): elapsed sweep time, including transport and cleanup on failure.
    - task_s (float): summed received task times, including first-touch graph construction.
    - flight_records (tuple[dict[str, Any], ...]): per-flight time, worker and search evidence.
    - worker_peak_rss_bytes (dict[int, int]): process lifetime high-water RSS by worker.
    - failure_detail (str | None): diagnostic text accompanying a failure.
    - obstacle_results (tuple): optional best responses, separate from pricing certificates.
    """

    results: tuple[tuple[int, ZetaPricingResult], ...]
    complete: bool
    failure: str | None
    setup_s: float
    wall_s: float
    task_s: float
    flight_records: tuple[dict[str, Any], ...] = ()
    worker_peak_rss_bytes: dict[int, int] = field(default_factory=dict)
    failure_detail: str | None = None
    obstacle_results: tuple[tuple[int, ZetaObstacleResult], ...] = ()

    @property
    def termination_reason(self) -> str | None:
        """Expose transport termination separately from individual search cap reasons."""
        return self.failure


@dataclass(frozen=True, slots=True)
class ZetaSeedSweepResult(ZetaSweepResult):
    """Collected initial columns and transport diagnostics, never a pricing certificate.

    Attributes
    ------------
    - results (tuple[tuple[int, ZetaSeedResult], ...]): received seeds in flight order.
    """

    results: tuple[tuple[int, ZetaSeedResult], ...]


@dataclass(frozen=True, slots=True)
class ZetaObstacleSweepResult(ZetaSweepResult):
    """Collected obstacle-avoiding route discoveries and transport diagnostics.

    Attributes
    ------------
    - results (tuple[tuple[int, ZetaObstacleResult], ...]): received obstacle results in flight order.
    """

    results: tuple[tuple[int, ZetaObstacleResult], ...]


@dataclass(slots=True)
class _WorkerChannel:
    """A process and its parent's pipe endpoint.

    Attributes
    ------------
    - index (int): stable worker index.
    - proc (BaseProcess): spawned worker, retained until bounded cleanup.
    - conn (Connection): parent's endpoint; the child endpoint is closed after spawn.
    - pid (int | None): PID received in the startup handshake.
    """

    index: int
    proc: BaseProcess
    conn: Connection
    pid: int | None = None


class _PoolFailure(RuntimeError):
    """An explicit transport failure that cannot certify unreturned flight searches."""

    def __init__(self, code: str, detail: str) -> None:
        """Keep the stable failure code separate from diagnostic text."""
        super().__init__(detail)
        self.code = code


def _peak_rss_bytes() -> int:
    """Normalize Unix process high-water RSS to bytes on macOS and Linux."""
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return rss if sys.platform == "darwin" else rss * 1024


def _current_rss_bytes() -> int:
    """Return resident memory now on Linux; elsewhere the high-water mark, an overestimate."""
    try:
        with open("/proc/self/statm") as handle:
            return int(handle.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return _peak_rss_bytes()


class _GraphBudget:
    """Release least recently priced flight graphs once their charged memory exceeds a limit.

    Resident-memory growth measured around each task is charged to the flight it priced.
    Freed Python memory is reused rather than returned to the system, so a release lowers the
    charge without waiting for RSS to fall. A released graph is rebuilt cold from its
    definition on next use, exactly as when a flight moves to another worker, so results
    never change; only time is spent rebuilding.

    Attributes
    ------------
    - limit (int | None): charged-byte budget; None never releases, 0 keeps no graph beyond
      the flights still queued in the current sweep.
    """

    def __init__(self, limit: int | None) -> None:
        """Start with no charges; the order is least recently priced first."""
        self.limit = limit
        self._charge: OrderedDict[int, int] = OrderedDict()

    def charge(self, flight_id: int, grown_bytes: int) -> None:
        """Add one task's non-negative memory growth and mark the flight most recent."""
        self._charge[flight_id] = self._charge.get(flight_id, 0) + max(0, int(grown_bytes))
        self._charge.move_to_end(flight_id)

    def forget(self, flight_id: int) -> None:
        """Drop the charge of a graph released for another reason (ownership moved)."""
        self._charge.pop(flight_id, None)

    def victims(self, queued: AbstractSet[int]) -> tuple[int, ...]:
        """Return graphs to release, oldest first, never one still queued in this sweep.

        Parameters
        ------------
        - queued (AbstractSet[int]): flights this sweep has yet to price; their definitions
          were not resent, so their graphs must survive until priced.

        Return
        --------
        - output (tuple[int, ...]): released flight IDs, whose charges are removed.
        """
        if self.limit is None:
            return ()
        total = sum(self._charge.values())
        chosen = []
        for flight_id in list(self._charge):
            if self.limit > 0 and total <= self.limit:
                break
            if flight_id in queued:
                continue
            total -= self._charge.pop(flight_id)
            chosen.append(flight_id)
        return tuple(chosen)


def search_label_cap(memory_bytes: int) -> int:
    """Size the label threshold from measured bytes; best-first may finish one successor batch."""
    return max(1, int(memory_bytes) // SEARCH_BYTES_PER_LABEL)


def search_memory_bytes(
    memory_limit_bytes: int, n_workers: int, n_flights: int, *,
    parent_reserve_bytes: int, n_nodes: int = 1,
) -> int:
    """Size one pricing search's memory from a worker's share of its node.

    Every worker may run one search at a time, so the plannable memory (``_MEMORY_HEADROOM``
    of one node's limit) minus that node's reserve (``parent_reserve_bytes`` on node 0,
    ``WORKER_BASE_BYTES`` for the peer supervisor on peer nodes) is split evenly over the
    workers on that node; each share first pays for the worker's idle footprint and an equal
    share of all flight graphs, and the remainder is the search's. Ownership can be uneven
    after rebalancing; this reserves graph memory across the whole pool. Cache eviction never
    increases this budget: RSS-delta charges are a retention heuristic, not a bound on live
    objects or active-search geometry.

    Parameters
    ------------
    - memory_limit_bytes (int): memory limit of one node (job allocation or machine RAM).
    - n_workers (int): total pricing worker processes across all nodes; 0 counts as one.
    - n_flights (int): flights in the solve, spread evenly over all workers.
    - parent_reserve_bytes (int): the parent's own peak on node 0 (master LP, graphs, IP solver).
    - n_nodes (int): number of allocated worker nodes (default 1).

    Return
    --------
    - output (int): positive byte budget for ``ColGenParams.zeta_search_memory_bytes``.
    """
    nodes = int(n_nodes)
    if nodes < 1:
        raise ValueError("n_nodes must be >= 1")
    workers = max(1, int(n_workers))
    counts = workers_per_host_counts(workers, nodes)
    owned = math.ceil(max(0, int(n_flights)) / workers)
    graphs = owned * GRAPH_RESIDENT_BYTES
    share = (_MEMORY_HEADROOM * memory_limit_bytes - parent_reserve_bytes) / counts[0]
    if len(counts) > 1:
        peer_share = min(
            (_MEMORY_HEADROOM * memory_limit_bytes - WORKER_BASE_BYTES) / count
            for count in counts[1:]
        )
        share = min(share, peer_share)
    search = int(share - WORKER_BASE_BYTES - graphs)
    if search < SEARCH_BYTES_PER_LABEL * 10_000:
        raise ValueError(
            f"a {workers}-worker share of {memory_limit_bytes / 2**30:.1f} GiB leaves "
            f"{max(0, search) / 2**20:.0f} MiB per search; use fewer workers or more memory")
    return search


def _settle_worker_heap(full: bool) -> None:
    """Collect cyclic garbage while the worker is idle, then exempt survivors from later passes.

    Workers never collect automatically: a search allocates millions of short-lived acyclic
    objects, and the passes they trigger rescan every cached graph yet free nothing that
    reference counting does not (~8% of per-expansion time in saved-call profiles). The one
    collection runs after a sweep's last result is sent, before the worker acknowledges
    readiness for another sweep. Freezing keeps the next collection to what the next sweep leaves alive.

    Parameters
    ------------
    - full (bool): also rescan frozen objects, needed after graphs were released or moved:
      a frozen reference cycle is otherwise never reclaimed.

    Return
    --------
    - output (None): the heap is collected and frozen; results never depend on it.
    """
    if full:
        gc.unfreeze()
    gc.collect()
    gc.freeze()


def _limit_worker_threads() -> Any:
    """Limit numerical runtimes inside this worker without changing parent settings."""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"
    try:
        from numba import set_num_threads
    except ImportError:
        pass
    else:
        set_num_threads(1)
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return None
    return threadpool_limits(limits=1)


def _load_known_columns(
    graph: ZetaGraph,
    columns: Any,
    extend: bool,
    model: Any,
    existing: list[Column] | None,
) -> list[Column]:
    """Unpack compact ``_WireKnownColumns`` payloads and pre-populate verified ``_canonical`` hits.

    Parameters
    ------------
    - graph (ZetaGraph): target flight graph whose ``_canonical`` cache is warmed for certified hits.
    - columns (Any): raw ``Column`` sequence or ``_WireKnownColumns`` IPC delta/replace payload.
    - extend (bool): True when ``columns`` appends to ``existing``; False replaces the list.
    - model (Any): active ``CostModel`` keying ``graph._canonical`` entries.
    - existing (list[Column] | None): caller's previously loaded known-column buffer.

    Return
    --------
    - output (list[Column]): complete known-column list ready for ``price_zeta``.
    """
    if isinstance(columns, _WireKnownColumns):
        unpacked: list[Column] = []
        if columns.seed_wire is not None:
            seed_res, seed_certs = columns.seed_wire.unpack_with_certified()
            for col, is_cert in zip(seed_res.columns, seed_certs, strict=True):
                if is_cert:
                    graph.cache_certified_column(col, model)
                unpacked.append(col)
        for col, is_cert in zip(columns.extra_columns, columns.extra_certified, strict=True):
            if is_cert:
                graph.cache_certified_column(col, model)
            unpacked.append(col)
        if extend and existing is not None:
            existing.extend(unpacked)
            return existing
        return unpacked
    if extend and existing is not None:
        existing.extend(columns)
        return existing
    return list(columns)


def _pack_obstacles(rows: AbstractSet[RowKey]) -> bytes:
    """Compress repeated cell coordinates once and avoid revalidating every row per worker.

    Parameters
    ------------
    - rows (AbstractSet[RowKey]): validated, temporary reservations for this round.

    Return
    --------
    - output (bytes): compressed cell and terminal buckets with tuple-compatible keys.
    """
    index = SweepObstacleIndex(rows)
    # Only membership and equality matter for temporary obstacles. Plain tuples preserve
    # both, and unpickling them avoids running RowKey.__new__ for every reservation.
    payload = tuple(
        {key: [tuple(row) for row in bucket] for key, bucket in buckets.items()}
        for buckets in (index.base_by_cell, index.base_by_term)
    )
    return zlib.compress(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL), level=1)


def _unpack_sweep(
    blob: bytes, fixed: AbstractSet[RowKey],
) -> tuple[dict[RowKey, float], SweepObstacleIndex | None]:
    """Decode the shared prices and optional obstacle index once per worker per sweep."""
    duals, base = pickle.loads(blob)
    if base is None:
        return duals, None
    if isinstance(base, bytes):
        index = SweepObstacleIndex(frozenset(), fixed)
        index.base_by_cell, index.base_by_term = pickle.loads(zlib.decompress(base))
    else:
        index = SweepObstacleIndex(base, fixed)
    return duals, index


def _view_multiplier(views: Sequence[ObstacleView]) -> float:
    """Estimate relative obstacle search cost from view count and fallback retries."""
    if not views:
        return 1.0
    return math.fsum(1.5 if v.fallback_extra_forbidden else 1.0 for v in views)


def _static_flight_weight(graph: ZetaGraph) -> float:
    """Compute a non-lazy static complexity weight without reading ``fg.corridor_cells``."""
    fg = graph.fg
    max_hops = max(1, int(getattr(fg, "max_air_hops", 1)))
    dep_span = max(
        1,
        int(getattr(fg, "latest_departure_step", 0)) - int(getattr(fg, "base_step", 0)) + 1,
    )
    rt_mult = 2.0 if getattr(fg, "return_graph", None) is not None else 1.0
    return float(max_hops * dep_span) * rt_mult


def _worker_main(
    conn: Connection, worker: int, params: ColGenParams,
    native_artifact: tuple[str, str] | None = None,
    warm_ep_dp: bool = False,
    warm_hub: bool = False,
) -> None:
    """Keep owned graphs alive and stream each flight result to the parent.

    Parameters
    ------------
    - conn (Connection): child endpoint of one duplex pipe.
    - worker (int): stable worker index reported with every message.
    - params (ColGenParams): immutable objective and search controls.
    - native_artifact (tuple | None): parent-prepared compiled loop; workers never build it.
    - warm_ep_dp (bool): pre-load Endpoint DP Numba cache during worker startup.
    - warm_hub (bool): pre-load reverse-Dijkstra Numba cache during worker startup.

    Return
    --------
    - output (None): exits on stop, pipe closure, or a reported worker exception.
    """
    epoch: tuple[str, int] | None = None
    try:
        # This process owns its collector; `_settle_worker_heap` is the only collection.
        gc.disable()
        # Retain the optional controller for the lifetime of this process.
        _thread_limits = _limit_worker_threads()
        if native_artifact is not None:
            from ..zeta.native import install_compiled_loop
            install_compiled_loop(native_artifact)
        if warm_hub:
            from ..zeta.hub_distance import warm_hub_distance
            warm_hub_distance()
        if warm_ep_dp:
            from ..zeta.endpoint_dp import warm_endpoint_dp
            warm_endpoint_dp()
        graphs: dict[int, ZetaGraph] = {}
        budget = _GraphBudget(params.zeta_worker_cache_bytes)
        # Pricing columns accumulate here; the parent ships only the unsent suffix.
        known_by_flight: dict[int, list[Column]] = {}
        cached_model: Any = None
        _settle_worker_heap(full=False)
        conn.send(("ready", worker, os.getpid(), _peak_rss_bytes()))
        previous_epoch: tuple[str, int] | None = None

        def _execute_task(
            op: str,
            cur_epoch: tuple[str, int],
            flight_id: int,
            task_arg: Any,
            columns: Any,
            extend: bool,
            definition: Any,
            duals: Mapping[RowKey, float],
            forbidden: AbstractSet[RowKey],
            deadline: float | None,
            keep_fids: AbstractSet[int],
            full_settle: bool,
            step_params: ColGenParams,
            obs_index: SweepObstacleIndex | None = None,
        ) -> tuple[bool, bool]:
            """Run one seed, pricing, or obstacle task, apply LRU cache eviction, and reply over IPC."""
            nonlocal cached_model
            measure_cache = budget.limit is not None and budget.limit > 0
            rss_before = _current_rss_bytes() if measure_cache else 0
            started = time.perf_counter()
            if deadline is not None and started >= deadline:
                conn.send(("deadline", cur_epoch, worker, _peak_rss_bytes()))
                return True, full_settle
            was_cold = flight_id not in graphs
            build_s = 0.0
            if was_cold:
                if definition is None:
                    raise RuntimeError(f"worker missing graph definition for flight {flight_id}")
                build_started = time.perf_counter()
                graphs[flight_id] = ZetaGraph(*definition)
                if op != "seed":
                    graphs[flight_id].prepare(deadline)
                build_s = time.perf_counter() - build_started
            graph_obj = graphs[flight_id]
            if cached_model is None:
                cached_model = cost_model(graph_obj.cfg, params)
            if op == "seed":
                seed_result, wire_result = _build_seed_columns_internal(
                    graph_obj, step_params, columns, forbidden, deadline,
                )
                known_by_flight[flight_id] = list(seed_result.columns)
                wire_or_result: Any = wire_result
                hit_deadline = seed_result.reason == "deadline"
            elif op == "obstacle":
                had_topology = hasattr(graph_obj, "_forward_topology") or bool(
                    getattr(graph_obj, "_rt_topology_built", False)
                )
                load_started = time.perf_counter()
                known_by_flight[flight_id] = _load_known_columns(
                    graph_obj, columns, extend, cached_model, known_by_flight.get(flight_id),
                )
                if was_cold:
                    build_s += time.perf_counter() - load_started
                obs_res = price_obstacle_views(
                    graph_obj,
                    task_arg,
                    step_params,
                    known_columns=known_by_flight[flight_id],
                    base_forbidden=frozenset(),
                    fixed_forbidden=forbidden,
                    obs_index=obs_index,
                    deadline=deadline,
                )
                if was_cold:
                    has_topology = hasattr(graph_obj, "_forward_topology") or bool(
                        getattr(graph_obj, "_rt_topology_built", False)
                    )
                    if not had_topology and has_topology:
                        build_s += max(0.0, float(obs_res.wall_s))
                hit_deadline = obs_res.reason == "deadline"
                wire_or_result = _pack_wire_obstacle_result(obs_res, known_by_flight[flight_id])
            else:
                had_topology = hasattr(graph_obj, "_forward_topology") or bool(
                    getattr(graph_obj, "_rt_topology_built", False)
                )
                load_started = time.perf_counter()
                known_by_flight[flight_id] = _load_known_columns(
                    graph_obj, columns, extend, cached_model, known_by_flight.get(flight_id),
                )
                if was_cold:
                    build_s += time.perf_counter() - load_started
                flight_dual, views = task_arg if isinstance(task_arg, tuple) else (task_arg, ())
                priced = price_zeta(
                    graph_obj, duals, flight_dual, step_params,
                    known_columns=known_by_flight[flight_id], forbidden_rows=forbidden,
                    deadline=deadline,
                )
                if was_cold:
                    has_topology = hasattr(graph_obj, "_forward_topology") or bool(
                        getattr(graph_obj, "_rt_topology_built", False)
                    )
                    if not had_topology and has_topology:
                        build_s += float(priced.topology_setup_s)
                    if not isinstance(columns, _WireKnownColumns):
                        build_s += float(priced.incumbent_setup_s)
                hit_deadline = priced.reason == "deadline"
                wire_or_result = _pack_wire_pricing_result(priced)
                if views and not hit_deadline:
                    assert obs_index is not None
                    obs_res = price_obstacle_views(
                        graph_obj, views, step_params, known_columns=known_by_flight[flight_id],
                        base_forbidden=frozenset(), fixed_forbidden=forbidden,
                        obs_index=obs_index, deadline=deadline,
                    )
                    wire_or_result = (
                        wire_or_result, _pack_wire_obstacle_result(obs_res, known_by_flight[flight_id]),
                    )
                    hit_deadline = obs_res.reason == "deadline"
            task_s = time.perf_counter() - started
            build_s = min(max(0.0, build_s), task_s)
            released: tuple[int, ...] = ()
            if budget.limit is not None:
                budget.charge(flight_id, _current_rss_bytes() - rss_before if measure_cache else 0)
                released = budget.victims(keep_fids)
            for victim in released:
                graphs.pop(victim, None)
            full_settle = full_settle or bool(released)
            conn.send(("result", cur_epoch, worker, flight_id, wire_or_result,
                       task_s, build_s, _peak_rss_bytes(), released))
            if hit_deadline:
                return True, full_settle
            return False, full_settle

        while True:
            message = conn.recv()
            if message == ("stop",):
                return
            msg_tag = message[0]
            if msg_tag == "ws_start":
                if len(message) != 9:
                    raise RuntimeError("worker received invalid ws_start message")
                _, epoch, op, duals_blob, first_item, forbidden, remaining_s, drops, gain_stop = message
                deadline = (
                    None if remaining_s is None else time.perf_counter() + float(remaining_s)
                )
                if op not in ("sweep", "seed", "obstacle"):
                    raise RuntimeError("worker received invalid ws_start operation")
                if previous_epoch is not None and (
                    epoch[0] != previous_epoch[0] or epoch[1] <= previous_epoch[1]
                ):
                    raise RuntimeError("worker received a stale sweep epoch")
                previous_epoch = epoch
                full_settle = bool(drops)
                for flight_id in drops:
                    graphs.pop(flight_id, None)
                    known_by_flight.pop(flight_id, None)
                    budget.forget(flight_id)
                duals, obs_index = _unpack_sweep(duals_blob, forbidden)
                step_params = (
                    params if gain_stop is None else replace(params, zeta_pricing_gain_stop=gain_stop)
                )
                extra_drops: tuple[int, ...] = ()
                if first_item is not None:
                    fid, f_arg, cols, ext, defn, keep_fids = first_item
                    stop_now, full_settle = _execute_task(
                        op, epoch, fid, f_arg, cols, ext, defn, duals,
                        forbidden, deadline, keep_fids, full_settle, step_params,
                        obs_index,
                    )
                    if stop_now:
                        return
                    while True:
                        next_msg = conn.recv()
                        if next_msg == ("stop",):
                            return
                        ntag = next_msg[0]
                        if ntag == "ws_more":
                            if len(next_msg) != 3 or next_msg[1] != epoch:
                                raise RuntimeError("worker received invalid ws_more message")
                            fid, f_arg, cols, ext, defn, keep_fids = next_msg[2]
                            stop_now, full_settle = _execute_task(
                                op, epoch, fid, f_arg, cols, ext, defn, duals,
                                forbidden, deadline, keep_fids, full_settle, step_params,
                                obs_index,
                            )
                            if stop_now:
                                return
                        elif ntag == "ws_end":
                            if len(next_msg) != 3 or next_msg[1] != epoch:
                                raise RuntimeError("worker received invalid ws_end message")
                            extra_drops = next_msg[2]
                            break
                        else:
                            raise RuntimeError("worker received unexpected message during stream")
                else:
                    next_msg = conn.recv()
                    if next_msg == ("stop",):
                        return
                    if len(next_msg) != 3 or next_msg[0] != "ws_end" or next_msg[1] != epoch:
                        raise RuntimeError("worker expected ws_end after idle ws_start")
                    extra_drops = next_msg[2]
                if extra_drops:
                    full_settle = True
                    for flight_id in extra_drops:
                        graphs.pop(flight_id, None)
                        known_by_flight.pop(flight_id, None)
                        budget.forget(flight_id)
                _settle_worker_heap(full_settle)
                conn.send(("settled", epoch, worker))
                continue

            if len(message) != 9:
                raise RuntimeError("worker received an invalid message tuple")
            tag, epoch, duals_blob, tasks, definitions, forbidden, remaining_s, drops, gain_stop = message
            deadline = None if remaining_s is None else time.perf_counter() + float(remaining_s)
            if tag not in ("sweep", "seed", "obstacle") or any(
                task[0] not in graphs and task[0] not in definitions for task in tasks
            ):
                raise RuntimeError("worker received an invalid sweep assignment")
            if previous_epoch is not None and (
                epoch[0] != previous_epoch[0] or epoch[1] <= previous_epoch[1]
            ):
                raise RuntimeError("worker received a stale sweep epoch")
            previous_epoch = epoch
            full_settle = bool(drops)
            for flight_id in drops:
                graphs.pop(flight_id, None)
                known_by_flight.pop(flight_id, None)
                budget.forget(flight_id)
            duals, obs_index = _unpack_sweep(duals_blob, forbidden)
            step_params = (
                params if gain_stop is None else replace(params, zeta_pricing_gain_stop=gain_stop)
            )
            for position, (flight_id, f_arg, columns, extend) in enumerate(tasks):
                stop_now, full_settle = _execute_task(
                    tag, epoch, flight_id, f_arg, columns, extend,
                    definitions.get(flight_id), duals, forbidden, deadline,
                    {task[0] for task in tasks[position + 1:]}, full_settle, step_params,
                    obs_index,
                )
                if stop_now:
                    return
            # Cleanup must finish before another potentially large send can reach this pipe
            # in synchronous mode; in async_settle mode, parent drains "settled" via await_settle.
            _settle_worker_heap(full_settle)
            conn.send(("settled", epoch, worker))
    except (EOFError, BrokenPipeError, ConnectionResetError, KeyboardInterrupt):
        return
    except BaseException:
        try:
            conn.send(("error", epoch, worker, traceback.format_exc()))
        except (OSError, ValueError):
            pass
    finally:
        conn.close()


class ZetaPricingPool:
    """Solve-scoped, cost-rebalanced ownership of persistent Zeta pricing processes.

    Attributes
    ------------
    - worker_of (dict[int, int]): a copy of the current flight-to-worker assignment.
    - n_workers (int): requested worker count capped to the number of flights.
    - graphs_released (int): flight graphs workers released under
      ``ColGenParams.zeta_worker_cache_bytes``; each is rebuilt on its next sweep.
    - setup_s (float): cumulative worker startup seconds, retained after close.
    - close_s (float): cumulative teardown seconds, retained after close.
    - worker_peak_rss_bytes (dict[int, int]): observed worker lifetime RSS peaks by worker.
    """

    def __init__(
        self,
        graphs: Mapping[int, ZetaGraph],
        params: ColGenParams,
        *,
        work_stealing: bool | None = None,
        async_settle: bool | None = None,
    ) -> None:
        """Prepare ownership and cold graph definitions without starting workers.

        Parameters
        ------------
        - graphs (Mapping[int, ZetaGraph]): fixed route domains indexed by flight ID.
        - params (ColGenParams): includes a positive ``n_pricing_workers`` setting.
        - work_stealing (bool | None): enable affinity-first tail work-stealing; ``None``
          inherits ``params.zeta_work_stealing`` (or ``params.pricing_work_stealing``).
        - async_settle (bool | None): return results before worker GC settlement completes;
          ``None`` inherits ``params.zeta_async_settle`` (default ``False``).

        Return
        --------
        - output (None): creates a lazy pool; parent graph caches never cross the pipe.
        """
        if params.n_pricing_workers <= 0:
            raise ValueError("ZetaPricingPool needs at least one requested worker")
        default_ws = (
            params.pricing_work_stealing
            if params.zeta_work_stealing is None
            else params.zeta_work_stealing
        )
        self._work_stealing = bool(default_ws) if work_stealing is None else bool(work_stealing)
        default_async = False if params.zeta_async_settle is None else params.zeta_async_settle
        self._async_settle = bool(default_async) if async_settle is None else bool(async_settle)
        self._flight_ids = tuple(sorted(graphs))
        if any(fid != graphs[fid].fg.request.flight_id for fid in self._flight_ids):
            raise ValueError("graph keys must match their request flight IDs")
        self._definitions = {
            fid: (graph.fg, graph.cfg, graph.row_index, graph.options)
            for fid, graph in graphs.items()
        }
        self._params = params
        self._n_workers = min(params.n_pricing_workers, len(graphs))
        self._host_plan = (
            split_workers_across_hosts(self._n_workers, allocated_worker_hosts())
            if self._n_workers > 0
            else ()
        )
        self._worker_host = {
            worker: host for host, indices in self._host_plan for worker in indices
        }
        self._host_group: RemoteHostGroup | None = None
        self._initial_weights: dict[int, float] = {}
        if (
            self._work_stealing
            and self._n_workers > 1
            and all(isinstance(graphs[fid], ZetaGraph) for fid in self._flight_ids)
        ):
            self._initial_weights = {
                fid: _static_flight_weight(graphs[fid]) for fid in self._flight_ids
            }
            init_loads = [0.0] * self._n_workers
            self._worker_of = {}
            by_w: list[list[int]] = [[] for _ in range(self._n_workers)]
            for fid in sorted(
                self._flight_ids, key=lambda f: (-self._initial_weights[f], f)
            ):
                worker = min(range(self._n_workers), key=lambda w: (init_loads[w], w))
                self._worker_of[fid] = worker
                init_loads[worker] += self._initial_weights[fid]
                by_w[worker].append(fid)
            self._owned = tuple(tuple(fids) for fids in by_w)
        else:
            self._worker_of = _worker_assignment(self._flight_ids, self._n_workers)
            self._owned = tuple(
                tuple(fid for fid in self._flight_ids if self._worker_of[fid] == worker)
                for worker in range(self._n_workers)
            )
        self._channels: list[_WorkerChannel] | None = None
        # Per worker: flights whose graph it holds, columns it already holds per flight
        # (by identity, to detect non-append-only callers), and graphs it must release.
        self._loaded: list[set[int]] = [set() for _ in range(self._n_workers)]
        self._shipped: list[dict[int, tuple[Column, ...]]] = [{} for _ in range(self._n_workers)]
        self._drops: list[set[int]] = [set() for _ in range(self._n_workers)]
        self._seed_wires: dict[int, _WireSeedResult] = {}
        self._seed_unpacked: dict[int, tuple[Column, ...]] = {}
        self._worker_canonical_columns: set[Column] = set()
        self._pending_settle: tuple[tuple[str, int], set[int]] | None = None
        # Latest warm pricing search seconds, obstacle search seconds, and measured cold-rebuild
        # overhead per flight (seed times excluded so R1 reuses seeded graphs and columns).
        self._cost: dict[int, float] = {}
        self._obs_cost: dict[int, float] = {}
        self._move_cost: dict[int, float] = {}
        self.graphs_released = 0
        self._rss: dict[int, int] = {}
        self._uid = uuid.uuid4().hex
        self._epochs = itertools.count(1)
        self._poisoned: str | None = None
        self._busy = False
        self._setup_s = 0.0
        self._close_s = 0.0

    @property
    def worker_of(self) -> dict[int, int]:
        """Return a copy so callers cannot mutate worker ownership."""
        return dict(self._worker_of)

    def _rebalance(
        self,
        *,
        active_fids: AbstractSet[int] | None = None,
        obstacle_specs: Mapping[int, tuple[ObstacleView, ...]] | None = None,
    ) -> None:
        """Repack owners longest-first from warm search times, accounting for cold-rebuild cost.

        Flights are visited heaviest first. Each stays with its current owner unless keeping it
        would push the owner past the balanced load (the larger of mean load and heaviest task)
        times ``_REBALANCE_SLACK`` and moving it to the least-loaded worker—including that
        destination worker's cold graph-rebuild penalty—reduces the resulting load. Moved
        flights are released by their old owner and rebuilt cold by the new one, so results are
        unchanged: only which process prices a flight changes. On partial ``"obstacle"`` sweeps,
        only active flights are weighted (by view count and fallback retries) and rebalanced,
        leaving inactive flights pinned on their current owners with zero unnecessary drops.
        """
        if self._n_workers <= 1:
            return
        is_obstacle = active_fids is not None and obstacle_specs is not None
        if not is_obstacle:
            if not self._cost:
                return
            default = math.fsum(self._cost.values()) / len(self._cost)
            default_move = (
                math.fsum(self._move_cost.values()) / len(self._move_cost)
                if self._move_cost
                else _DEFAULT_MOVE_COST_S
            )
            cost = {fid: self._cost.get(fid, default) for fid in self._flight_ids}
            target = max(math.fsum(cost.values()) / self._n_workers, max(cost.values()))
            loads = [0.0] * self._n_workers
            assignment: dict[int, int] = {}
            order = sorted(self._flight_ids, key=lambda fid: (-cost[fid], fid))
            for fid in order:
                worker = self._worker_of[fid]
                stay_load = loads[worker] + cost[fid]
                if stay_load > target * _REBALANCE_SLACK:
                    move_penalty = self._move_cost.get(fid, default_move)
                    candidate = min(range(self._n_workers), key=lambda index: (loads[index], index))
                    if (
                        candidate != worker
                        and loads[candidate] + cost[fid] + move_penalty < stay_load
                    ):
                        worker = candidate
                        loads[worker] += cost[fid] + move_penalty
                        assignment[fid] = worker
                        continue
                loads[worker] += cost[fid]
                assignment[fid] = worker
            for fid, worker in assignment.items():
                previous = self._worker_of[fid]
                if worker != previous:
                    self._drops[previous].add(fid)
                    self._drops[worker].discard(fid)
                    self._loaded[previous].discard(fid)
                    self._shipped[previous].pop(fid, None)
            self._worker_of = assignment
            # Heaviest first within a worker, so a deadline leaves the cheap tail unpriced.
            self._owned = tuple(
                tuple(fid for fid in order if assignment[fid] == worker)
                for worker in range(self._n_workers)
            )
            return

        if not active_fids:
            return
        active_list = sorted(active_fids)
        view_mult = {fid: _view_multiplier(obstacle_specs.get(fid, ())) for fid in active_list}
        obs_cost_src = self._obs_cost or self._cost
        if not obs_cost_src:
            # No measured obstacle/sweep cost yet: order active flights heaviest-first using
            # static weights * view_mult without triggering cold graph drops.
            weight_src = self._initial_weights
            by_w: list[list[int]] = []
            for worker in range(self._n_workers):
                owned_active = [fid for fid in self._owned[worker] if fid in active_fids]
                owned_idle = [fid for fid in self._owned[worker] if fid not in active_fids]
                owned_active.sort(
                    key=lambda fid: (-weight_src.get(fid, 1.0) * view_mult[fid], fid)
                )
                by_w.append(owned_active + owned_idle)
            self._owned = tuple(tuple(fids) for fids in by_w)
            return

        default = math.fsum(obs_cost_src.values()) / len(obs_cost_src)
        default_move = (
            math.fsum(self._move_cost.values()) / len(self._move_cost)
            if self._move_cost
            else _DEFAULT_MOVE_COST_S
        )
        est_cost = {
            fid: obs_cost_src.get(fid, self._cost.get(fid, default)) * view_mult[fid]
            for fid in active_list
        }
        target = max(math.fsum(est_cost.values()) / self._n_workers, max(est_cost.values()))
        loads = [0.0] * self._n_workers
        assignment = dict(self._worker_of)
        order = sorted(active_list, key=lambda fid: (-est_cost[fid], fid))
        for fid in order:
            worker = self._worker_of[fid]
            stay_load = loads[worker] + est_cost[fid]
            if stay_load > target * _REBALANCE_SLACK:
                move_penalty = self._move_cost.get(fid, default_move)
                candidate = min(range(self._n_workers), key=lambda index: (loads[index], index))
                if (
                    candidate != worker
                    and loads[candidate] + est_cost[fid] + move_penalty < stay_load
                ):
                    worker = candidate
                    loads[worker] += est_cost[fid] + move_penalty
                    assignment[fid] = worker
                    continue
            loads[worker] += est_cost[fid]
            assignment[fid] = worker
        for fid in active_list:
            worker = assignment[fid]
            previous = self._worker_of[fid]
            if worker != previous:
                self._drops[previous].add(fid)
                self._drops[worker].discard(fid)
                self._loaded[previous].discard(fid)
                self._shipped[previous].pop(fid, None)
        self._worker_of = assignment
        active_by_w: list[list[int]] = [[] for _ in range(self._n_workers)]
        for fid in order:
            active_by_w[assignment[fid]].append(fid)
        idle_by_w: list[list[int]] = [[] for _ in range(self._n_workers)]
        for fid in self._flight_ids:
            if fid not in active_fids:
                idle_by_w[assignment[fid]].append(fid)
        self._owned = tuple(
            tuple(active_by_w[w] + idle_by_w[w]) for w in range(self._n_workers)
        )

    def _column_payload(
        self, worker: int, fid: int, columns: Sequence[Column],
    ) -> tuple[tuple[Column, ...], bool]:
        """Return the columns ``worker`` lacks for ``fid`` and whether they extend its list.

        Parameters
        ------------
        - worker (int): worker index that will price ``fid``.
        - fid (int): flight whose known columns are being shipped.
        - columns (Sequence[Column]): the caller's complete current known columns.

        Return
        --------
        - output (tuple[tuple[Column, ...], bool]): an unsent suffix with ``True`` when the
          worker's list is an identity prefix of ``columns``; otherwise all columns and
          ``False`` so the worker replaces its list.
        """
        current = tuple(columns)
        sent = self._shipped[worker].get(fid)
        self._shipped[worker][fid] = current
        if sent is not None and len(sent) <= len(current) and all(
            old is new for old, new in zip(sent, current)
        ):
            return tuple(_strip_column_claims(col) for col in current[len(sent):]), True
        return tuple(_strip_column_claims(col) for col in current), False

    def _ws_column_payload(
        self, worker: int, fid: int, columns: Sequence[Column],
    ) -> tuple[Any, bool]:
        """Build compact extend/replace payload reusing wired seed metadata and canonical columns.

        Parameters
        ------------
        - worker (int): destination worker index about to price ``fid``.
        - fid (int): flight ID whose known columns are prepared.
        - columns (Sequence[Column]): caller's complete current known-column list for ``fid``.

        Return
        --------
        - output (tuple[Any, bool]): ``(payload, extend)`` where ``payload`` may be a plain tuple
          or ``_WireKnownColumns`` carrying worker-canonical certificates when beneficial.
        """
        current = tuple(columns)
        sent = self._shipped[worker].get(fid)
        self._shipped[worker][fid] = current
        worker_canonical = self._worker_canonical_columns
        if sent is not None and len(sent) <= len(current) and all(
            old is new for old, new in zip(sent, current)
        ):
            extra = current[len(sent):]
            if not extra:
                return (), True
            if worker_canonical:
                return (
                    _WireKnownColumns(
                        None,
                        tuple(
                            c if c in worker_canonical else _strip_column_claims(c)
                            for c in extra
                        ),
                        tuple(c in worker_canonical for c in extra),
                    ),
                    True,
                )
            return tuple(_strip_column_claims(c) for c in extra), True
        seed_cols = self._seed_unpacked.get(fid)
        if seed_cols is not None and len(current) >= len(seed_cols) and all(
            old is new for old, new in zip(seed_cols, current)
        ):
            extra = current[len(seed_cols):]
            return (
                _WireKnownColumns(
                    self._seed_wires[fid],
                    tuple(
                        c if c in worker_canonical else _strip_column_claims(c)
                        for c in extra
                    ),
                    tuple(c in worker_canonical for c in extra),
                ),
                False,
            )
        if worker_canonical and any(c in worker_canonical for c in current):
            return (
                _WireKnownColumns(
                    None,
                    tuple(
                        c if c in worker_canonical else _strip_column_claims(c)
                        for c in current
                    ),
                    tuple(c in worker_canonical for c in current),
                ),
                False,
            )
        return tuple(_strip_column_claims(c) for c in current), False

    def _drain_pending_settle(self, deadline: float | None = None) -> None:
        """Drain active worker ``settled`` replies without closing the pool on failure."""
        pending = self._pending_settle
        if pending is None:
            return
        epoch, waiting = pending
        while waiting:
            messages, dead = self._collect(deadline, waiting)
            for worker, message in messages:
                if len(message) < 3 or message[1:3] != (epoch, worker):
                    raise _PoolFailure("protocol_error", "stale or misrouted worker settle message")
                tag = message[0]
                if tag == "settled" and len(message) == 3 and worker in waiting:
                    waiting.remove(worker)
                elif tag == "error":
                    raise _PoolFailure("worker_error", str(message[-1]))
                elif tag == "deadline":
                    self._rss[worker] = max(self._rss.get(worker, 0), int(message[3]))
                    raise _PoolFailure("deadline", "worker reached the pricing deadline")
                else:
                    raise _PoolFailure("protocol_error", "unexpected worker message during settle")
            if dead:
                raise _PoolFailure("worker_lost", f"workers exited during settle: {sorted(dead)}")
            if waiting and deadline is not None and time.perf_counter() >= deadline:
                raise _PoolFailure("deadline", "deadline expired waiting for worker cleanup")
        self._pending_settle = None

    def await_settle(self, deadline: float | None = None) -> None:
        """Drain background ``_settle_worker_heap`` acknowledgements from the previous epoch.

        Parameters
        ------------
        - deadline (float | None): optional absolute ``time.perf_counter()`` cutoff.

        Return
        --------
        - output (None): poisons and closes the pool before re-raising on error/timeout.
        """
        if self._pending_settle is None:
            return
        try:
            self._drain_pending_settle(deadline)
        except _PoolFailure as exc:
            self._pending_settle = None
            self._poisoned = f"{exc.code}: {exc}"
            self.close()
            raise
        except BaseException as exc:
            self._pending_settle = None
            self._poisoned = f"settle raised {type(exc).__name__}: {exc}"
            self.close()
            raise

    @property
    def n_workers(self) -> int:
        """Return the number of useful worker processes for this flight set."""
        return self._n_workers

    @property
    def setup_s(self) -> float:
        """Return aggregate worker startup seconds, retained after close."""
        return self._setup_s

    @property
    def close_s(self) -> float:
        """Return aggregate teardown seconds, retained after close."""
        return self._close_s

    @property
    def worker_host(self) -> dict[int, str]:
        """Return a copy mapping each worker index to its assigned hostname."""
        return dict(self._worker_host)

    @property
    def host_worker_counts(self) -> dict[str, int]:
        """Return assigned worker counts keyed by host in allocation order."""
        return {host: len(indices) for host, indices in self._host_plan}

    @property
    def worker_peak_rss_bytes(self) -> dict[int, int]:
        """Return observed worker lifetime RSS peaks, retained after close."""
        return dict(self._rss)

    def start(self, deadline: float | None = None) -> float:
        """Spawn workers once, watching process death as well as readiness pipes.

        Parameters
        ------------
        - deadline (float | None): absolute monotonic cutoff shared with pricing.

        Return
        --------
        - output (float): setup seconds, zero if started; failure closes all workers.
        """
        if self._poisoned is not None:
            raise RuntimeError(f"Zeta pricing pool is unavailable: {self._poisoned}")
        if deadline is not None and not math.isfinite(deadline):
            raise ValueError("deadline must be finite")
        if self._channels is not None:
            return 0.0
        ensure_nofile_limit()
        started = time.perf_counter()
        self._channels = []
        ctx = mp.get_context("spawn")

        def _check_startup_deadline() -> None:
            if deadline is not None and time.perf_counter() >= deadline:
                raise _PoolFailure("deadline", "deadline expired during worker startup")

        try:
            native_artifact = None
            if any(getattr(definition[3], "compiled_loop", False)
                   for definition in self._definitions.values()):
                from ..zeta.native import prepare_compiled_loop
                try:
                    native_artifact = prepare_compiled_loop(deadline)
                except TimeoutError as error:
                    raise _PoolFailure("deadline", str(error)) from error
            warm_hub = any(
                getattr(definition[3], "hub_distance", False)
                for definition in self._definitions.values()
            )
            if warm_hub:
                _check_startup_deadline()
                from ..zeta.hub_distance import warm_hub_distance
                warm_hub_distance()
            warm_ep_dp = any(
                getattr(definition[3], "endpoint_dp_check", False)
                for definition in self._definitions.values()
            )
            if warm_ep_dp:
                _check_startup_deadline()
                from ..zeta.endpoint_dp import warm_endpoint_dp
                warm_endpoint_dp()
            def _spawn_local_workers(indices: Sequence[int]) -> None:
                """Spawn local ``_worker_main`` processes on Node 0 for ``indices``."""
                for worker in indices:
                    _check_startup_deadline()
                    parent_conn, child_conn = ctx.Pipe()
                    worker_args: tuple[Any, ...] = (
                        child_conn, worker, self._params, native_artifact, warm_ep_dp, warm_hub,
                    )
                    proc = ctx.Process(
                        target=_worker_main, args=worker_args,
                        daemon=True,
                    )
                    channel = _WorkerChannel(worker, proc, parent_conn)
                    self._channels.append(channel)
                    try:
                        proc.start()
                    finally:
                        child_conn.close()

            if len(self._host_plan) <= 1:
                _spawn_local_workers(range(self._n_workers))
            else:
                spec_by_peer = {
                    rank: {
                        "kind": "zeta",
                        "target": _worker_main,
                        "params": self._params,
                        "native_artifact": native_artifact,
                        "warm_endpoint_dp": warm_ep_dp,
                        "warm_hub": warm_hub,
                        "worker_indices": indices,
                    }
                    for rank, (_host, indices) in enumerate(self._host_plan[1:])
                }
                host_group = RemoteHostGroup(self._host_plan[1:])
                self._host_group = host_group
                try:
                    host_group.start_daemons(
                        spec_by_peer, head_host=self._host_plan[0][0],
                        deadline=deadline, clock=lambda: time.perf_counter(),
                    )
                    _spawn_local_workers(self._host_plan[0][1])
                    remote_channels = host_group.accept_workers(
                        deadline=deadline, clock=lambda: time.perf_counter(),
                    )
                except WorkerHostTimeout as exc:
                    raise _PoolFailure("deadline", str(exc)) from exc
                except WorkerHostError as exc:
                    raise _PoolFailure("worker_lost", str(exc)) from exc
                for worker, (conn, remote_proc) in remote_channels.items():
                    self._channels.append(
                        _WorkerChannel(worker, remote_proc, conn, pid=remote_proc.pid)
                    )
                self._channels.sort(key=lambda ch: ch.index)
            pending = set(range(self._n_workers))
            while pending:
                messages, dead = self._collect(deadline, pending)
                for worker, message in messages:
                    if message[0] == "error":
                        raise _PoolFailure("worker_error", str(message[-1]))
                    if len(message) != 4 or message[:2] != ("ready", worker):
                        raise _PoolFailure("protocol_error", "invalid worker readiness message")
                    if worker not in pending:
                        raise _PoolFailure("protocol_error", "duplicate worker readiness message")
                    self._channels[worker].pid = int(message[2])
                    self._rss[worker] = int(message[3])
                    pending.remove(worker)
                if dead:
                    raise _PoolFailure("worker_lost", f"workers died during startup: {sorted(dead)}")
                if pending and deadline is not None and time.perf_counter() >= deadline:
                    raise _PoolFailure("deadline", "deadline expired waiting for worker readiness")
        except BaseException as exc:
            self._setup_s += time.perf_counter() - started
            self._poisoned = str(exc)
            self.close()
            raise
        elapsed = time.perf_counter() - started
        self._setup_s += elapsed
        return elapsed

    def _collect(
        self, deadline: float | None, workers: AbstractSet[int],
    ) -> tuple[list[tuple[int, tuple[Any, ...]]], set[int]]:
        """Drain ready pipes and process sentinels in one bounded wait.

        Parameters
        ------------
        - deadline (float | None): absolute cutoff; expired waits still drain ready data.
        - workers (AbstractSet[int]): worker indices whose messages are expected.

        Return
        --------
        - output (tuple): received worker/message pairs and observed dead worker indices.
        """
        channels = self._channels or []
        ctrl_dead: set[int] = set()
        if self._host_group is not None:
            ctrl_dead = self._host_group.poll_events() & set(workers)
        waitables: dict[Any, tuple[_WorkerChannel | None, bool]] = {}
        for worker in workers:
            channel = channels[worker]
            waitables[channel.conn] = (channel, True)
            if channel.proc.sentinel is not None:
                waitables[channel.proc.sentinel] = (channel, False)
        ctrl_conns = (
            set(self._host_group.control_connections())
            if self._host_group is not None else set()
        )
        for ctrl_conn in ctrl_conns:
            waitables[ctrl_conn] = (None, False)
        remaining = None if deadline is None else max(0.0, deadline - time.perf_counter())
        if ctrl_dead:
            remaining = 0.0
        ready = mp_connection.wait(list(waitables), remaining)
        if self._host_group is not None and any(conn in ready for conn in ctrl_conns):
            ctrl_dead |= (self._host_group.poll_events() & set(workers))
        messages: list[tuple[int, tuple[Any, ...]]] = []
        dead: set[int] = set(ctrl_dead)
        drain_until: float | None = None
        if ctrl_dead:
            drain_until = time.perf_counter() + REMOTE_DRAIN_WAIT_S
            if deadline is not None:
                drain_until = min(drain_until, deadline)
        # Drain pipes before handling sentinels: a dying worker may have returned a result.
        for worker in sorted(workers):
            channel = channels[worker]
            sentinel_fired = (
                channel.proc.sentinel is not None and channel.proc.sentinel in ready
            )
            if channel.conn not in ready and not sentinel_fired and worker not in ctrl_dead:
                continue
            try:
                while channel.conn.poll(
                    max(0.0, drain_until - time.perf_counter())
                    if (worker in ctrl_dead and drain_until is not None)
                    else 0.0
                ):
                    messages.append((worker, channel.conn.recv()))
            except (EOFError, OSError):
                mark_process_dead(channel.proc)
                dead.add(worker)
            if sentinel_fired or worker in ctrl_dead:
                mark_process_dead(channel.proc)
                dead.add(worker)
        return messages, dead

    def run_sweep(
        self, duals: Mapping[RowKey, float], flight_duals: Mapping[int, float],
        known_columns: Mapping[int, Sequence[Column]],
        forbidden_rows: AbstractSet[RowKey] = frozenset(), deadline: float | None = None,
        *, gain_stop: float | None = None,
        obstacle_specs: Mapping[int, tuple[ObstacleView, ...]] | None = None,
        obstacle_base: AbstractSet[RowKey] = frozenset(),
    ) -> ZetaSweepResult:
        """Price every flight once in its persistent worker using one frozen dual snapshot.

        Parameters
        ------------
        - duals (Mapping[RowKey, float]): frozen row prices, including negative prices.
        - flight_duals (Mapping[int, float]): the current dual for every flight.
        - known_columns (Mapping[int, Sequence[Column]]): incumbents revalidated each call.
        - forbidden_rows (AbstractSet[RowKey]): all saturated rows, even at zero price.
        - deadline (float | None): absolute monotonic cutoff including startup and transport.
        - gain_stop (float | None): optional per-sweep ``zeta_pricing_gain_stop`` override.
        - obstacle_specs (Mapping | None): views to search after pricing the same flight.
        - obstacle_base (AbstractSet[RowKey]): temporary reservations for those views only.

        Return
        --------
        - output (ZetaSweepResult): all received results in flight order. Missing tasks forbid
          a complete sweep certificate. Deadline or worker failure closes the pool; ordinary
          search caps leave it reusable. Invalid caller inputs raise after cleanup.
        """
        return self._run_tasks(
            "sweep", duals, flight_duals, known_columns, forbidden_rows, deadline,
            gain_stop=gain_stop, obstacle_specs=obstacle_specs, obstacle_base=obstacle_base,
        )

    def run_seed_sweep(
        self, seed_columns: Mapping[int, Sequence[Column]],
        forbidden_rows: AbstractSet[RowKey] = frozenset(), deadline: float | None = None,
        *,
        on_ordered_seed: Callable[[int, ZetaSeedResult], None] | None = None,
    ) -> ZetaSeedSweepResult:
        """Build initial columns in the persistent processes that will later price them.

        Parameters
        ------------
        - seed_columns (Mapping[int, Sequence[Column]]): supplied routes by flight ID.
        - forbidden_rows (AbstractSet[RowKey]): unavailable rows, including unpriced ones.
        - deadline (float | None): absolute cutoff for setup, construction and transport.
        - on_ordered_seed (Callable | None): optional streaming callback fired in canonical
          ``flight_id`` order as each flight's unpacked ``ZetaSeedResult`` completes.

        Return
        --------
        - output (ZetaSeedSweepResult): canonical columns in deterministic flight order.
          Failure preserves received partial results but closes this pool.
        """
        return self._run_tasks("seed", {}, dict.fromkeys(self._flight_ids, 0.0),
                               seed_columns, forbidden_rows, deadline,
                               on_ordered_seed=on_ordered_seed)

    def run_obstacle_sweep(
        self,
        specs: Mapping[int, Sequence[ObstacleView]],
        base_forbidden: AbstractSet[RowKey],
        fixed_forbidden: AbstractSet[RowKey],
        known_columns: Mapping[int, Sequence[Column]],
        deadline: float | None = None,
        *,
        gain_stop: float | None = None,
    ) -> ZetaObstacleSweepResult:
        """Run parallel obstacle-avoiding searches on requested flights using cached graphs.

        Parameters
        ------------
        - specs (Mapping[int, Sequence[ObstacleView]]): flight IDs mapped to obstacle views.
        - base_forbidden (AbstractSet[RowKey]): sweep-wide committed obstacle rows.
        - fixed_forbidden (AbstractSet[RowKey]): permanently saturated fixed-load rows.
        - known_columns (Mapping[int, Sequence[Column]]): append-only known columns per flight.
        - deadline (float | None): absolute ``time.perf_counter()`` cutoff.
        - gain_stop (float | None): optional override for ``zeta_pricing_gain_stop``.

        Return
        --------
        - output (ZetaObstacleSweepResult): discovered columns and per-view primary routes.
        """
        normalized_specs: dict[int, tuple[ObstacleView, ...]] = {}
        for fid, views in specs.items():
            if fid not in self._definitions:
                raise KeyError(f"unknown flight id {fid}")
            vtuple = tuple(views)
            if vtuple:
                normalized_specs[fid] = vtuple
        if not normalized_specs:
            if self._poisoned is not None:
                raise RuntimeError(f"Zeta pricing pool is unavailable: {self._poisoned}")
            return ZetaObstacleSweepResult(
                (), True, None, 0.0, 0.0, 0.0, (), dict(self._rss), None,
            )
        return self._run_tasks(
            "obstacle",
            {},
            {},
            known_columns,
            fixed_forbidden,
            deadline,
            gain_stop=gain_stop,
            obstacle_specs=normalized_specs,
            obstacle_base=base_forbidden,
        )

    def _run_tasks(
        self, operation: str, duals: Mapping[RowKey, float],
        flight_duals: Mapping[int, float], columns: Mapping[int, Sequence[Column]],
        forbidden_rows: AbstractSet[RowKey], deadline: float | None,
        *,
        on_ordered_seed: Callable[[int, ZetaSeedResult], None] | None = None,
        gain_stop: float | None = None,
        obstacle_specs: Mapping[int, tuple[ObstacleView, ...]] | None = None,
        obstacle_base: AbstractSet[RowKey] = frozenset(),
    ) -> ZetaSweepResult | ZetaSeedSweepResult | ZetaObstacleSweepResult:
        """Share bounded transport and ownership checks between seed, obstacle, and pricing work.

        Parameters
        ------------
        - operation (str): ``seed``, ``obstacle``, or ``sweep`` selects the worker operation.
        - duals (Mapping[RowKey, float]): frozen row prices for a pricing sweep.
        - flight_duals (Mapping[int, float]): one flight dual per dispatched task.
        - columns (Mapping[int, Sequence[Column]]): supplied seeds or known pool columns.
        - forbidden_rows (AbstractSet[RowKey]): non-exemptible reservations for all searches.
        - deadline (float | None): absolute cutoff including worker startup and transport.
        - on_ordered_seed (Callable | None): optional streaming seed callback in flight order.
        - gain_stop (float | None): optional override for ``zeta_pricing_gain_stop``.
        - obstacle_specs (Mapping | None): standalone or overlapping obstacle tasks.
        - obstacle_base (AbstractSet[RowKey]): sweep-wide temporary reservations.

        Return
        --------
        - output (ZetaSweepResult | ZetaSeedSweepResult | ZetaObstacleSweepResult): received
          results and failure evidence.
        """
        if self._poisoned is not None:
            raise RuntimeError(f"Zeta pricing pool is unavailable: {self._poisoned}")
        started = time.perf_counter()
        setup_s = 0.0
        results: dict[int, ZetaPricingResult | ZetaSeedResult | ZetaObstacleResult] = {}
        responses: dict[int, ZetaObstacleResult] = {}
        records: dict[int, dict[str, Any]] = {}
        failure: str | None = None
        detail: str | None = None
        gc_was_enabled = gc.isenabled()
        active_fids = (
            self._flight_ids
            if operation != "obstacle" or obstacle_specs is None
            else tuple(sorted(obstacle_specs))
        )
        active_set = set(active_fids)
        known_snapshots: dict[int, tuple[Column, ...]] = {}
        try:
            if deadline is not None and not math.isfinite(deadline):
                raise ValueError("deadline must be finite")
            if deadline is not None and started >= deadline:
                raise _PoolFailure("deadline", "deadline expired before pricing startup")
            setup_before = self._setup_s
            try:
                setup_s = self.start(deadline)
            except BaseException:
                setup_s = self._setup_s - setup_before
                raise
            try:
                self.await_settle(deadline)
            except _PoolFailure as exc:
                failure, detail = exc.code, str(exc)
                result_type = (
                    ZetaSeedSweepResult
                    if operation == "seed"
                    else (ZetaObstacleSweepResult if operation == "obstacle" else ZetaSweepResult)
                )
                return result_type(
                    (), False, failure, setup_s, time.perf_counter() - started,
                    0.0, (), dict(self._rss), detail,
                )
            if operation == "sweep":
                self._rebalance()
            elif operation == "obstacle":
                self._rebalance(active_fids=active_set, obstacle_specs=obstacle_specs)
            if gc_was_enabled:
                gc.disable()
            base = None
            if obstacle_specs:
                if not obstacle_specs.keys() <= self._definitions.keys():
                    raise ValueError("unknown obstacle flight")
                base = (_pack_obstacles(obstacle_base) if self._params.zeta_compact_obstacles
                        else frozenset(obstacle_base))
            duals_blob = pickle.dumps((dict(duals), base), protocol=pickle.HIGHEST_PROTOCOL)
            forbidden = frozenset(forbidden_rows)
            epoch = (self._uid, next(self._epochs))
            pending = set(active_fids)
            unsettled = set(range(self._n_workers))
            cold_dispatched: set[int] = set()
            self._busy = True
            ordered_idx = 0
            ordered_fids = active_fids
            deferred_drops: list[set[int]] = [set() for _ in range(self._n_workers)]
            worker_ended: set[int] = set()

            def _task_arg(fid: int) -> Any:
                """Keep optional views attached to their flight even when stolen."""
                if obstacle_specs and fid in obstacle_specs:
                    if operation == "obstacle":
                        return obstacle_specs[fid]
                    return flight_duals[fid], obstacle_specs[fid]
                return flight_duals[fid]

            if self._work_stealing:
                queues: list[deque[int]] = [
                    deque(fid for fid in self._owned[w] if fid in active_set)
                    for w in range(self._n_workers)
                ]
                cost_src = (
                    (self._obs_cost or self._cost)
                    if operation == "obstacle"
                    else self._cost
                )
                default_cost = (
                    (math.fsum(cost_src.values()) / len(cost_src))
                    if cost_src
                    else 1.0
                )
                ws_cost = {
                    fid: cost_src.get(fid, default_cost)
                    * (
                        _view_multiplier(obstacle_specs.get(fid, ()))
                        if (operation == "obstacle" and obstacle_specs is not None)
                        else 1.0
                    )
                    for fid in active_fids
                }
                queue_loads = [
                    math.fsum(ws_cost[fid] for fid in queues[w])
                    for w in range(self._n_workers)
                ]

                def _pop_next_flight(worker_idx: int) -> int | None:
                    """Pop ``worker_idx``'s next local flight or steal from the busiest queue."""
                    if queues[worker_idx]:
                        next_fid = queues[worker_idx].popleft()
                        queue_loads[worker_idx] -= ws_cost[next_fid]
                        return next_fid
                    non_empty = [v for v in range(self._n_workers) if queues[v]]
                    if not non_empty:
                        return None
                    if operation in ("sweep", "obstacle") and cost_src:
                        victim = max(non_empty, key=lambda v: (queue_loads[v], len(queues[v]), -v))
                        next_fid = queues[victim].popleft()
                    else:
                        victim = max(non_empty, key=lambda v: (len(queues[v]), -v))
                        next_fid = queues[victim].pop()
                    queue_loads[victim] -= ws_cost[next_fid]
                    prev = self._worker_of[next_fid]
                    if prev != worker_idx:
                        self._worker_of[next_fid] = worker_idx
                        if next_fid in self._loaded[prev] or next_fid in self._shipped[prev]:
                            deferred_drops[prev].add(next_fid)
                            self._loaded[prev].discard(next_fid)
                            self._shipped[prev].pop(next_fid, None)
                        self._drops[worker_idx].discard(next_fid)
                    return next_fid

                def _make_item(worker_idx: int, fid_val: int) -> tuple[Any, ...]:
                    """Pack one work-stealing flight task including local queue eviction hints."""
                    if operation in ("sweep", "obstacle"):
                        cur_cols = tuple(columns.get(fid_val, ()))
                        if operation == "obstacle" or (obstacle_specs and fid_val in obstacle_specs):
                            known_snapshots[fid_val] = cur_cols
                        col_payload, extend = self._ws_column_payload(
                            worker_idx, fid_val, cur_cols,
                        )
                    else:
                        col_payload, extend = (
                            tuple(_strip_column_claims(col) for col in columns.get(fid_val, ())),
                            False,
                        )
                    defn = None if fid_val in self._loaded[worker_idx] else self._definitions[fid_val]
                    if defn is not None:
                        cold_dispatched.add(fid_val)
                    self._loaded[worker_idx].add(fid_val)
                    keep_fids = (
                        frozenset(queues[worker_idx])
                        if self._params.zeta_worker_cache_bytes is not None
                        else ()
                    )
                    return (fid_val, _task_arg(fid_val), col_payload, extend, defn, keep_fids)

                for channel in self._channels or ():
                    if deadline is not None and time.perf_counter() >= deadline:
                        raise _PoolFailure("deadline", "deadline expired dispatching pricing tasks")
                    worker = channel.index
                    first_fid = _pop_next_flight(worker)
                    first_item = None if first_fid is None else _make_item(worker, first_fid)
                    drops = tuple(sorted(self._drops[worker]))
                    try:
                        # Send remaining seconds rather than raw monotonic clocks across hosts.
                        remaining_s = (
                            None if deadline is None else max(0.0, deadline - time.perf_counter())
                        )
                        channel.conn.send((
                            "ws_start", epoch, operation, duals_blob, first_item,
                            forbidden, remaining_s, drops, gain_stop,
                        ))
                        if first_item is None:
                            extra = tuple(sorted(deferred_drops[worker]))
                            channel.conn.send(("ws_end", epoch, extra))
                            worker_ended.add(worker)
                    except (OSError, EOFError) as exc:
                        raise _PoolFailure("worker_lost", f"worker {worker}: {exc}") from exc
                    self._drops[worker].clear()
            else:
                for channel in self._channels or ():
                    if deadline is not None and time.perf_counter() >= deadline:
                        raise _PoolFailure("deadline", "deadline expired dispatching pricing tasks")
                    worker = channel.index
                    owned = tuple(fid for fid in self._owned[worker] if fid in active_set)
                    if operation == "sweep":
                        task_list = []
                        for fid in owned:
                            cur_cols = tuple(columns.get(fid, ()))
                            if obstacle_specs and fid in obstacle_specs:
                                known_snapshots[fid] = cur_cols
                            task_list.append(
                                (fid, _task_arg(fid), *self._column_payload(worker, fid, cur_cols))
                            )
                        tasks = tuple(task_list)
                    elif operation == "obstacle" and obstacle_specs is not None:
                        task_list = []
                        for fid in owned:
                            cur_cols = tuple(columns.get(fid, ()))
                            known_snapshots[fid] = cur_cols
                            task_list.append(
                                (fid, obstacle_specs[fid], *self._column_payload(worker, fid, cur_cols))
                            )
                        tasks = tuple(task_list)
                    else:
                        tasks = tuple(
                            (
                                fid,
                                flight_duals[fid],
                                tuple(_strip_column_claims(col) for col in columns.get(fid, ())),
                                False,
                            )
                            for fid in owned
                        )
                    definitions = {fid: self._definitions[fid] for fid in owned
                                   if fid not in self._loaded[worker]}
                    cold_dispatched.update(definitions)
                    drops = tuple(sorted(self._drops[worker]))
                    try:
                        # Every worker is idle in recv at this point; never enqueue to a busy
                        # worker whose result pipe may be full while the parent is sending.
                        # Send remaining seconds rather than raw monotonic clocks across hosts.
                        remaining_s = (
                            None if deadline is None else max(0.0, deadline - time.perf_counter())
                        )
                        channel.conn.send((
                            operation, epoch, duals_blob, tasks, definitions,
                            forbidden, remaining_s, drops, gain_stop,
                        ))
                    except (OSError, EOFError) as exc:
                        raise _PoolFailure("worker_lost", f"worker {worker}: {exc}") from exc
                    self._loaded[worker].update(owned)
                    self._drops[worker].clear()

            while pending if self._async_settle else unsettled:
                messages, dead = self._collect(deadline, unsettled)
                for worker, message in messages:
                    if len(message) < 3 or message[1:3] != (epoch, worker):
                        raise _PoolFailure("protocol_error", "stale or misrouted worker message")
                    tag = message[0]
                    if tag == "settled":
                        if self._work_stealing:
                            valid_settle = (
                                len(message) == 3
                                and worker in unsettled
                                and worker in worker_ended
                            )
                        else:
                            valid_settle = (
                                len(message) == 3
                                and worker in unsettled
                                and not any(self._worker_of[fid] == worker for fid in pending)
                            )
                        if not valid_settle:
                            raise _PoolFailure("protocol_error", "premature worker settlement")
                        unsettled.remove(worker)
                        continue
                    if tag == "error":
                        failure, detail = "worker_error", str(message[-1])
                        continue
                    if tag == "deadline":
                        self._rss[worker] = max(self._rss.get(worker, 0), int(message[3]))
                        failure, detail = "deadline", "worker reached the pricing deadline"
                        continue
                    if tag != "result" or len(message) != 9:
                        raise _PoolFailure("protocol_error", "invalid pricing result message")
                    _, _, _, fid, raw_result, task_s, build_s, rss, released = message
                    response = None
                    if operation == "sweep" and isinstance(raw_result, tuple):
                        raw_result, response = raw_result
                        if isinstance(response, _WireObstacleResult):
                            response = response.unpack(known_snapshots.get(fid, ()))
                        if (not isinstance(response, ZetaObstacleResult)
                                or not obstacle_specs or fid not in obstacle_specs
                                or any(col.flight_id != fid for col in response.columns)):
                            raise _PoolFailure("protocol_error", "misrouted obstacle response")
                    if self._work_stealing:
                        if any(
                            victim not in self._loaded[worker]
                            and victim not in deferred_drops[worker]
                            for victim in released
                        ):
                            raise _PoolFailure("protocol_error", "worker released an unowned graph")
                    else:
                        if any(self._worker_of.get(victim) != worker for victim in released):
                            raise _PoolFailure("protocol_error", "worker released a graph it does not own")
                    # Released graphs get their definitions resent on their next sweep.
                    self._loaded[worker].difference_update(released)
                    self.graphs_released += len(released)
                    hit_deadline_res = (response is not None and response.reason == "deadline") or (
                        getattr(raw_result.base_result, "reason", None) == "deadline"
                        if isinstance(raw_result, _WirePricingResult)
                        else getattr(raw_result, "reason", None) == "deadline"
                    )
                    if (operation == "sweep" and obstacle_specs and obstacle_specs.get(fid)
                            and response is None and not hit_deadline_res):
                        raise _PoolFailure("protocol_error", "missing obstacle response")
                    if (
                        self._work_stealing
                        and worker not in worker_ended
                        and not hit_deadline_res
                        and failure is None
                    ):
                        next_fid = _pop_next_flight(worker)
                        assert self._channels is not None
                        try:
                            if next_fid is not None:
                                self._channels[worker].conn.send(
                                    ("ws_more", epoch, _make_item(worker, next_fid))
                                )
                            else:
                                extra = tuple(sorted(deferred_drops[worker]))
                                self._channels[worker].conn.send(("ws_end", epoch, extra))
                                worker_ended.add(worker)
                        except (OSError, EOFError) as exc:
                            raise _PoolFailure("worker_lost", f"worker {worker}: {exc}") from exc
                    if operation == "seed" and isinstance(raw_result, _WireSeedResult):
                        self._seed_wires[fid] = raw_result
                        result, cert_flags = raw_result.unpack_with_certified()
                        self._seed_unpacked[fid] = result.columns
                        for col, is_cert in zip(result.columns, cert_flags, strict=True):
                            if is_cert:
                                self._worker_canonical_columns.add(col)
                    elif operation == "sweep" and isinstance(raw_result, _WirePricingResult):
                        result = raw_result.unpack()
                    elif operation == "obstacle" and isinstance(raw_result, _WireObstacleResult):
                        result = raw_result.unpack(known_snapshots.get(fid, ()))
                    else:
                        result = raw_result
                    expected_type = (
                        ZetaSeedResult
                        if operation == "seed"
                        else (ZetaObstacleResult if operation == "obstacle" else ZetaPricingResult)
                    )
                    if (fid not in pending or self._worker_of[fid] != worker
                            or not isinstance(result, expected_type)):
                        raise _PoolFailure("protocol_error", "duplicate or misrouted flight result")
                    if isinstance(result, ZetaSeedResult) and (
                        any(column.flight_id != fid for column in result.columns)
                        or (result.provided_primary is not None
                            and result.provided_primary not in result.columns)
                    ):
                        raise _PoolFailure("protocol_error", "misrouted seed column")
                    pending.remove(fid)
                    results[fid] = result
                    if operation == "seed":
                        self._shipped[worker][fid] = result.columns
                        if on_ordered_seed is not None:
                            while (
                                ordered_idx < len(ordered_fids)
                                and ordered_fids[ordered_idx] in results
                            ):
                                ready_fid = ordered_fids[ordered_idx]
                                on_ordered_seed(ready_fid, results[ready_fid])  # type: ignore[arg-type]
                                ordered_idx += 1
                    elif operation == "obstacle":
                        cold_s = float(build_s)
                        if fid in cold_dispatched and cold_s > 0.0:
                            self._move_cost[fid] = cold_s
                        warm_s = (
                            max(0.0, float(task_s) - cold_s)
                            if fid in cold_dispatched
                            else float(task_s)
                        )
                        mult = (
                            _view_multiplier(obstacle_specs.get(fid, ()))
                            if obstacle_specs is not None
                            else 1.0
                        )
                        if result.expanded > 0 or fid not in self._obs_cost:
                            self._obs_cost[fid] = warm_s / max(1.0, mult)
                        if result.columns:
                            self._worker_canonical_columns.update(result.columns)
                        for pcol in result.primary_columns:
                            if pcol is not None and pcol.claims:
                                self._worker_canonical_columns.add(pcol)
                    elif operation == "sweep":
                        measured_s = float(task_s)
                        if response is not None:
                            responses[fid] = response
                            self._worker_canonical_columns.update(response.columns)
                            for pcol in response.primary_columns:
                                if pcol is not None and pcol.claims:
                                    self._worker_canonical_columns.add(pcol)
                            measured_s = max(0.0, measured_s - response.wall_s)
                        cold_s = float(build_s)
                        if fid in cold_dispatched and cold_s > 0.0:
                            self._move_cost[fid] = cold_s
                        self._cost[fid] = (
                            max(0.0, measured_s - cold_s) if fid in cold_dispatched else measured_s
                        )
                        if result.column is not None:
                            self._worker_canonical_columns.add(result.column)
                        if result.extra_columns:
                            self._worker_canonical_columns.update(result.extra_columns)
                        if result.shifted_columns:
                            self._worker_canonical_columns.update(result.shifted_columns)
                    records[fid] = {
                        "flight_id": fid, "worker": worker,
                        "pid": self._channels[worker].pid, "task_s": float(task_s),
                        "complete": result.complete,
                        "reason": result.reason,
                        "graphs_released": len(released),
                        "worker_peak_rss_bytes": int(rss),
                    }
                    if isinstance(result, ZetaSeedResult):
                        records[fid]["columns"] = len(result.columns)
                    elif isinstance(result, ZetaObstacleResult):
                        records[fid].update({
                            "expanded": result.expanded,
                            "generated": result.generated,
                            "new_columns": len(result.columns),
                            "views": len(result.primary_columns),
                        })
                    else:
                        records[fid].update({
                            name: getattr(result, name) for name in (
                                "expanded", "generated", "history_pruned", "history_expired_rows",
                                "history_comparisons", "bound_build_s", "bound_table_states",
                                "bound_lookups", "bound_pruned",
                                "queued_destination_checks", "queued_destination_check_s",
                                "endpoint_dp_checks", "endpoint_dp_stops",
                                "endpoint_dp_handoffs", "endpoint_dp_s",
                            )
                        })
                    self._rss[worker] = max(self._rss.get(worker, 0), int(rss))
                    if hit_deadline_res:
                        failure, detail = "deadline", "pricing search reached its deadline"
                if dead and failure is None:
                    failure, detail = "worker_lost", f"workers exited: {sorted(dead)}"
                if failure is not None:
                    raise _PoolFailure(failure, detail or failure)
                if (pending if self._async_settle else unsettled) and (
                    deadline is not None and time.perf_counter() >= deadline
                ):
                    raise _PoolFailure("deadline", "deadline expired waiting for pricing or cleanup")
            if self._work_stealing:
                assert len(worker_ended) == self._n_workers
                # A partial obstacle sweep can follow any operation without a rebalance.
                # Include idle flights while refreshing the queues after steals.
                by_worker: list[list[int]] = [[] for _ in range(self._n_workers)]
                for fid in self._flight_ids:
                    by_worker[self._worker_of[fid]].append(fid)
                self._owned = tuple(tuple(fids) for fids in by_worker)
            if self._async_settle and unsettled:
                self._pending_settle = (epoch, unsettled)
            self._busy = False
        except _PoolFailure as exc:
            failure, detail = exc.code, str(exc)
            self._poisoned = f"{failure}: {detail}"
            self.close()
        except BaseException as exc:
            self._poisoned = f"sweep raised {type(exc).__name__}: {exc}"
            self.close()
            raise
        finally:
            if gc_was_enabled:
                gc.enable()
        ordered = tuple(sorted(results))
        if operation == "seed":
            return ZetaSeedSweepResult(
                tuple((fid, results[fid]) for fid in ordered),  # type: ignore[misc]
                len(results) == len(active_fids), failure, setup_s,
                time.perf_counter() - started,
                math.fsum(records[fid]["task_s"] for fid in ordered),
                tuple(records[fid] for fid in ordered), dict(self._rss), detail,
            )
        if operation == "obstacle":
            return ZetaObstacleSweepResult(
                tuple((fid, results[fid]) for fid in ordered),  # type: ignore[misc]
                len(results) == len(active_fids), failure, setup_s,
                time.perf_counter() - started,
                math.fsum(records[fid]["task_s"] for fid in ordered),
                tuple(records[fid] for fid in ordered), dict(self._rss), detail,
            )
        return ZetaSweepResult(
            tuple((fid, results[fid]) for fid in ordered),  # type: ignore[misc]
            len(results) == len(active_fids), failure, setup_s,
            time.perf_counter() - started,
            math.fsum(records[fid]["task_s"] for fid in ordered),
            tuple(records[fid] for fid in ordered), dict(self._rss), detail,
            obstacle_results=tuple(sorted(responses.items())),
        )

    def close(self) -> None:
        """Stop idle workers, then kill and reap within two shared grace windows."""
        if self._channels is None and self._pending_settle is None and self._host_group is None:
            self._poisoned = self._poisoned or "closed"
            return
        started = time.perf_counter()
        graceful = self._poisoned is None and not self._busy
        self._poisoned = self._poisoned or "closed"
        try:
            if graceful and self._pending_settle is not None:
                try:
                    self._drain_pending_settle(time.perf_counter() + _GRACEFUL_STOP_S)
                except Exception:
                    graceful = False
                except BaseException:
                    graceful = False
                    raise
                finally:
                    self._pending_settle = None
            self._pending_settle = None
        finally:
            channels = self._channels or ()
            self._channels = None
            host_group = self._host_group
            self._host_group = None
            try:
                # A failed/interrupted send may have filled a worker's input pipe. Only a fully
                # returned healthy sweep proves that stop can be sent without blocking teardown.
                if graceful:
                    for channel in channels:
                        try:
                            channel.conn.send(("stop",))
                        except (OSError, ValueError):
                            pass
                    graceful_until = time.monotonic() + _GRACEFUL_STOP_S
                    for channel in channels:
                        try:
                            if channel.proc.pid is not None:
                                channel.proc.join(max(0.0, graceful_until - time.monotonic()))
                        except Exception:
                            pass
                for channel in channels:
                    try:
                        if channel.proc.pid is not None and channel.proc.is_alive():
                            channel.proc.kill()
                    except Exception:
                        pass
                kill_until = time.monotonic() + _KILL_JOIN_S
                for channel in channels:
                    try:
                        if channel.proc.pid is not None:
                            channel.proc.join(max(0.0, kill_until - time.monotonic()))
                    except Exception:
                        pass
                    finally:
                        try:
                            channel.conn.close()
                        except Exception:
                            pass
            finally:
                if host_group is not None:
                    host_group.close(graceful=graceful, grace_s=_GRACEFUL_STOP_S, kill_s=_KILL_JOIN_S)
                self._close_s += time.perf_counter() - started

    def __enter__(self) -> ZetaPricingPool:
        """Return this lazy pool; the first sweep owns startup timing."""
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool:
        """Close every worker while preserving any exception from the caller."""
        self.close()
        return False
