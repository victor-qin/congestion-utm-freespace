"""Column claim construction over the shared physical route domain.

The aliases preserve archived graph and row pickles while the domain implementation
remains usable without importing the column-generation package.
"""

from __future__ import annotations

import operator
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from ...config import SimConfig
from ...types import IntentStatus
from ...conflict import volumes_conflict
from ...volumes import column_dwell_s
from .. import hexgrid as hg
from ..turn_rule import path_turns_valid
from ..route_domain import (
    RouteBudget as RouteBudget,
    Cell as Cell,
    FlatAabb as FlatAabb,
    WallBound as WallBound,
    _ARC_INTERNAL as _ARC_INTERNAL,
    _ARC_FIRST as _ARC_FIRST,
    _ARC_LAST as _ARC_LAST,
    _ARC_FIRST_LAST as _ARC_FIRST_LAST,
    _ALL_ARC_ROLES as _ALL_ARC_ROLES,
    _MAX_CERTIFIED_COLUMNS as _MAX_CERTIFIED_COLUMNS,
    _MAX_ENDPOINT_CLAIMS as _MAX_ENDPOINT_CLAIMS,
    _aabbs_overlap as _aabbs_overlap,
    _WallSpatialIndex as _WallSpatialIndex,
    StaticTerminalCatalog as StaticTerminalCatalog,
    terminal_catalog as terminal_catalog,
    _ForeignTerminalCells as _ForeignTerminalCells,
    _CombinedCellSet as _CombinedCellSet,
    _ImmutableFlightRequest as _ImmutableFlightRequest,
    _snapshot_request as _snapshot_request,
    RowKey as RowKey,
    RowIndex as RowIndex,
    _LazyCorridorCells as _LazyCorridorCells,
    _FlightSearchCache as _FlightSearchCache,
    FlightGraph as FlightGraph,
    _ellipse_cells as _ellipse_cells,
    _graph_max_step as _graph_max_step,
    _segment_terminal_id as _segment_terminal_id,
    _forbidden_static_hops as _forbidden_static_hops,
    _static_hop_allowed_roles as _static_hop_allowed_roles,
    _arc_role as _arc_role,
    _LazyForbiddenHops as _LazyForbiddenHops,
    FlightGraphInfeasible as FlightGraphInfeasible,
    build_flight_graph as build_flight_graph,
)
from .windows import (
    derive_cell_window, endpoint_claim_cells, endpoint_claim_steps,
    terminal_claim_steps, visit_rows,
)

if TYPE_CHECKING:
    from .translate import Column


def _selected_lane(lanes: tuple[hg.Lane, ...], index: int | None, endpoint: str) -> hg.Lane:
    """Return ``lanes[index]``, raising ``ValueError`` if ``index`` is missing or out of range.

    Parameters
    ------------
    - lanes (tuple[hg.Lane, ...]): the terminal's exit lanes to index into.
    - index (int | None): the chosen lane index; ``None`` or a negative/out-of-range value raises.
    - endpoint (str): endpoint label ("origin"/"dest") used in error messages.

    Return
    --------
    - output (hg.Lane): ``lanes[index]``. Raises ``ValueError`` when ``index`` is ``None``,
      negative, or beyond the lane tuple.
    """
    if index is None:
        raise ValueError(f"{endpoint}_lane_idx is required for a terminal endpoint")
    try:
        lane = lanes[operator.index(index)]
    except (TypeError, IndexError) as exc:
        raise ValueError(f"invalid {endpoint} terminal lane index {index!r}") from exc
    if index < 0:
        raise ValueError(f"invalid {endpoint} terminal lane index {index!r}")
    return lane


def _column_endpoint_steps(column, fg, cfg, arrival_step, *, departure_step=None):
    """Compute endpoint windows at the actual clock, including float boundary rules."""

    departure = column.departure_step if departure_step is None else departure_step
    windows = []
    for point, terminal, step, hops in (
        (fg.request.origin, fg.origin_terminal, departure, 0),
        (fg.request.dest, fg.dest_terminal, arrival_step, len(column.cell_path) - 1),
    ):
        t0 = step * cfg.dt_s
        t1 = t0 + cfg.hover_time_s + column_dwell_s(point, terminal, cfg, fg.levels[column.level])
        windows.append(
            terminal_claim_steps(t0, t1, cfg) if terminal is not None else
            endpoint_claim_steps(t0, t1, cfg, timing_steps=hops)
        )
    return tuple(windows)


def _return_sub_column(column: Column) -> Column:
    """Return a single-leg ``Column`` representing ``column``'s return path and lanes."""
    from .translate import Column

    assert column.return_departure_step is not None
    return Column(
        flight_id=column.flight_id,
        departure_step=column.return_departure_step,
        level=column.level,
        origin_lane_idx=column.return_origin_lane_idx,
        dest_lane_idx=column.return_dest_lane_idx,
        cell_path=column.return_cell_path,
        delay_s=0.0,
    )


def _dwell_claims(
    fg: FlightGraph,
    cfg: SimConfig,
    arrival_step: int,
    return_departure_step: int,
    level: int = 0,
) -> frozenset[RowKey]:
    """Return customer-pad ``level = -1`` ground-hold rows between outbound release and return takeoff.

    Parameters
    ------------
    - fg (FlightGraph): parent flight graph holding the customer destination endpoint.
    - cfg (SimConfig): geometry and clock configuration.
    - arrival_step (int): outbound destination arrival step.
    - return_departure_step (int): return-leg takeoff step.
    - level (int): cruise flight-level index.

    Return
    --------
    - output (frozenset[RowKey]): deduplicated ground-level (``level = -1``) cell rows claimed
      by the parked aircraft between ``outbound_release_s(arrival_step)`` and
      ``return_departure_step * cfg.dt_s``.
    """
    landed_s = fg.outbound_release_s(arrival_step, level)
    dep2_t = return_departure_step * cfg.dt_s
    if dep2_t <= landed_s + 1e-9:
        return frozenset()
    steps = endpoint_claim_steps(landed_s, dep2_t, cfg, timing_steps=0)
    cells = endpoint_claim_cells(fg.request.dest, cfg.effective_hover_radius_m, cfg)
    return frozenset(RowKey.cell(q, r, -1, row_step) for q, r in cells for row_step in steps)


def _certificate_key(column: Column) -> tuple[Any, ...]:
    """Build the certified-claims LRU key preserving legacy 5-tuples for one-way columns."""
    path = tuple(tuple(cell) for cell in column.cell_path)
    if not column.is_round_trip:
        return (
            column.flight_id,
            column.level,
            column.origin_lane_idx,
            column.dest_lane_idx,
            path,
        )
    assert column.return_departure_step is not None
    ret_path = tuple(tuple(cell) for cell in column.return_cell_path)
    return (
        column.flight_id,
        column.level,
        column.origin_lane_idx,
        column.dest_lane_idx,
        path,
        column.return_origin_lane_idx,
        column.return_dest_lane_idx,
        ret_path,
        column.return_departure_step - column.departure_step,
    )


def _relative_windows(
    column: Column,
    fg: FlightGraph,
    cfg: SimConfig,
    arrival_step: int,
    *,
    departure_step: int | None = None,
) -> tuple[tuple[int, int] | None, ...]:
    """Return endpoint (and round-trip dwell) claim step bounds relative to ``departure_step``."""
    dep = column.departure_step if departure_step is None else departure_step
    windows = _column_endpoint_steps(column, fg, cfg, arrival_step, departure_step=dep)
    out_rel: list[tuple[int, int] | None] = [(w.start - dep, w.stop - dep) for w in windows]
    if not column.is_round_trip:
        if fg.request.pad_hold_after_s > 0.0 and fg.dest_terminal is None:
            release_s = fg.outbound_release_s(arrival_step, column.level)
            hold_steps = endpoint_claim_steps(
                release_s, release_s + float(fg.request.pad_hold_after_s), cfg, timing_steps=0
            )
            out_rel.append((hold_steps.start - dep, hold_steps.stop - dep))
        return tuple(out_rel)
    ret_fg = fg.return_graph
    assert ret_fg is not None and column.return_departure_step is not None
    ret_dep = column.return_departure_step + (dep - column.departure_step)
    ret_col = _return_sub_column(column)
    ret_arr = ret_fg.outbound_arrival_step(
        ret_dep, ret_col.origin_lane_idx, len(ret_col.cell_path) - 1, column.level
    )
    ret_windows = _column_endpoint_steps(ret_col, ret_fg, cfg, ret_arr, departure_step=ret_dep)
    landed_s = fg.outbound_release_s(arrival_step, column.level)
    dep2_t = ret_dep * cfg.dt_s
    dwell = (
        endpoint_claim_steps(landed_s, dep2_t, cfg, timing_steps=0)
        if dep2_t > landed_s + 1e-9
        else None
    )
    out_rel.append(None if dwell is None else (dwell.start - dep, dwell.stop - dep))
    out_rel.extend((w.start - dep, w.stop - dep) for w in ret_windows)
    return tuple(out_rel)


def shifted_claims_are_exact(column: Column, fg: FlightGraph, cfg: SimConfig, departure: int) -> bool:
    """Whether an already-certified row union translates at this endpoint clock.

    The caller must certify the source column first. Computing its endpoint windows
    directly avoids relying on the separate two-path claim cache surviving a DP call.
    """
    lane_steps = 0 if column.origin_lane_idx is None else fg.origin_lanes[column.origin_lane_idx].steps
    arrival = departure + fg.takeoff_steps[column.level] + lane_steps + len(column.cell_path) - 1
    if not fg.base_step <= departure <= fg.latest_departure_step or arrival > fg.max_step:
        return False
    delta = departure - column.departure_step
    if not column.is_round_trip and fg.request.parked_since_s is not None and delta != 0:
        return False
    old_arrival = column.departure_step + fg.takeoff_steps[column.level] + lane_steps + len(column.cell_path) - 1
    if column.is_round_trip:
        ret_fg = fg.return_graph
        if ret_fg is None or column.return_departure_step is None:
            return False
        new_ret_dep = column.return_departure_step + delta
        ret_base = fg.return_base_step(arrival, column.level)
        max_ground_steps = fg.max_ground_steps
        old_ret_base = fg.return_base_step(old_arrival, column.level)
        if (
            not ret_base <= new_ret_dep <= ret_base + max_ground_steps
            or (ret_base - old_ret_base) != delta
        ):
            return False
        ret_arr = ret_fg.outbound_arrival_step(
            new_ret_dep, column.return_origin_lane_idx, len(column.return_cell_path) - 1, column.level
        )
        if not ret_fg.base_step <= new_ret_dep <= ret_fg.latest_departure_step or ret_arr > ret_fg.max_step:
            return False
    return _relative_windows(column, fg, cfg, arrival, departure_step=departure) == _relative_windows(
        column, fg, cfg, old_arrival
    )


def single_leg_hold_claims(
    fg: FlightGraph,
    cfg: SimConfig,
    *,
    origin: bool,
    step: int,
    level: int = 0,
) -> frozenset[RowKey]:
    """Return single-leg customer pad-hold rows on ``level == -1`` for one endpoint.

    Shared between canonical claim collection and pricing endpoint claims so both
    exclude and price extended ground-pad occupancy identically.

    Parameters
    ------------
    - fg (FlightGraph): flight graph owning the request and endpoint terminals.
    - cfg (SimConfig): simulation config supplying clock step and hover radius.
    - origin (bool): ``True`` for pre-departure ``parked_since_s`` hold, ``False`` for
      post-landing ``pad_hold_after_s`` hold.
    - step (int): origin departure step (when ``origin=True``) or destination arrival step.
    - level (int): discrete flight-level index setting landing release time.

    Return
    --------
    - output (frozenset[RowKey]): ``level == -1`` customer ground-pad hold rows, or empty.
    """
    if fg.return_graph is not None:
        return frozenset()
    if origin:
        if fg.origin_terminal is not None or fg.request.parked_since_s is None:
            return frozenset()
        dep_t = step * cfg.dt_s
        parked_s = float(fg.request.parked_since_s)
        if dep_t <= parked_s + 1e-9:
            return frozenset()
        cells = endpoint_claim_cells(fg.request.origin, cfg.effective_hover_radius_m, cfg)
        steps = endpoint_claim_steps(parked_s, dep_t, cfg, timing_steps=0)
    else:
        if fg.dest_terminal is not None or fg.request.pad_hold_after_s <= 0.0:
            return frozenset()
        release_s = fg.outbound_release_s(step, int(level))
        cells = endpoint_claim_cells(fg.request.dest, cfg.effective_hover_radius_m, cfg)
        steps = endpoint_claim_steps(
            release_s, release_s + float(fg.request.pad_hold_after_s), cfg, timing_steps=0
        )
    return frozenset(
        RowKey.cell(q, r, -1, row_step)
        for q, r in cells
        for row_step in steps
    )


def _collect_single_leg_claims(
    column: Column,
    fg: FlightGraph,
    cfg: SimConfig,
    offsets: tuple[int, int],
    corridor_start_step: int,
    windows: tuple[range, ...],
    *,
    include_leg_holds: bool = True,
) -> set[RowKey]:
    """Collect cell-visit and endpoint claims for one leg without side effects.

    Hub endpoints claim ``RowKey.term(terminal.id, step)`` at ``terminal.capacity``.
    Customer untagged hover/climb/descent cylinders claim ``RowKey.cell(q, r, level, step)``
    across ``range(len(fg.levels))`` with unit coefficient per column (deduplicated via
    ``frozenset``); under unified 2D mode (``flight_levels_m = (80.0,)``, ``cell_capacity = 3``),
    a customer hover/climb cylinder consumes 1 of the 3 sector slots on ``("cell", q, r, 0, step)``
    while ``fg.ground_pad_rows`` separately emits ``("cell", q, r, -1, step)`` governed by
    ``ground_pad_capacity`` (default 1) so physical customer ground pads stay single-occupancy.
    """
    claims: set[RowKey] = set()
    for visit_step, (q, r) in enumerate(column.cell_path, start=corridor_start_step):
        claims.update(
            RowKey.cell(q, r, column.level, row_step)
            for row_step in visit_rows(visit_step, offsets)
        )

    endpoints = (
        (fg.request.origin, fg.origin_terminal),
        (fg.request.dest, fg.dest_terminal),
    )
    for (point, terminal), endpoint_steps in zip(endpoints, windows, strict=True):
        if terminal is not None:
            claims.update(
                RowKey.term(terminal.id, row_step)
                for row_step in endpoint_steps
            )
            continue

        # Customer cylinders are untagged ledger geometry.  They span the regulated tube, hence
        # claim every flight level in every nearby cell and time row that could meet a transit.
        endpoint_cells = endpoint_claim_cells(point, cfg.effective_hover_radius_m, cfg)
        claims.update(
            RowKey.cell(q, r, level, row_step)
            for q, r in endpoint_cells
            for level in range(len(fg.levels))
            for row_step in endpoint_steps
        )
        if fg.ground_pad_rows:
            claims.update(
                RowKey.cell(q, r, -1, row_step)
                for q, r in endpoint_cells
                for row_step in endpoint_steps
            )

    if include_leg_holds:
        claims.update(
            single_leg_hold_claims(
                fg, cfg, origin=True, step=column.departure_step, level=column.level
            )
        )
        arrival_step = corridor_start_step + len(column.cell_path) - 1
        claims.update(
            single_leg_hold_claims(
                fg, cfg, origin=False, step=arrival_step, level=column.level
            )
        )
    return claims


def _collect_column_claims(
    column: Column,
    fg: FlightGraph,
    cfg: SimConfig,
    offsets: tuple[int, int],
    corridor_start_step: int,
    windows: tuple[range, ...],
) -> frozenset[RowKey]:
    """Construct the complete signed-price-independent claim union without certifying it.

    Parameters
    ------------
    - column (Column): route whose cell visits and endpoint dwell rows are collected.
    - fg (FlightGraph): endpoint geometry and terminals.
    - cfg (SimConfig): resource windows and flight levels.
    - offsets (tuple[int, int]): exact derived cell window offsets.
    - corridor_start_step (int): first enroute visit on the original lattice clock.
    - windows (tuple[range, ...]): exact origin and destination occupancy windows.

    Return
    --------
    - output (frozenset[RowKey]): deduplicated union; no validation cache is read or written.
    """
    claims = _collect_single_leg_claims(
        column,
        fg,
        cfg,
        offsets,
        corridor_start_step,
        windows,
        include_leg_holds=not column.is_round_trip,
    )
    if column.is_round_trip:
        ret_fg = fg.return_graph
        assert ret_fg is not None and column.return_departure_step is not None
        ret_col = _return_sub_column(column)
        ret_arr = ret_fg.outbound_arrival_step(
            ret_col.departure_step, ret_col.origin_lane_idx, len(ret_col.cell_path) - 1, column.level
        )
        ret_start = ret_arr - (len(ret_col.cell_path) - 1)
        ret_windows = _column_endpoint_steps(ret_col, ret_fg, cfg, ret_arr)
        claims.update(
            _collect_single_leg_claims(
                ret_col,
                ret_fg,
                cfg,
                offsets,
                ret_start,
                ret_windows,
                include_leg_holds=False,
            )
        )
        out_arr = corridor_start_step + len(column.cell_path) - 1
        claims.update(_dwell_claims(fg, cfg, out_arr, column.return_departure_step, column.level))
    return frozenset(claims)


def _single_leg_intent_cfg(fg: FlightGraph, cfg: SimConfig) -> SimConfig:
    """Widen single-leg ``max_ground_delay_s`` when validating a delayed-departure return graph.

    Parameters
    ------------
    - fg (FlightGraph): flight graph whose ``base_step`` and ``latest_departure_step`` set the
      legal single-leg departure window.
    - cfg (SimConfig): simulation config supplying nominal ``dt_s`` and ``max_ground_delay_s``.

    Return
    --------
    - output (SimConfig): ``cfg`` unchanged unless ``fg.latest_departure_step`` exceeds
      ``fg.base_step + max_ground_steps``, in which case a copy widened to ``fg.latest_departure_step``.
    """
    if fg.latest_departure_step > fg.base_step + fg.max_ground_steps:
        return replace(
            cfg,
            max_ground_delay_s=(fg.latest_departure_step - fg.base_step) * cfg.dt_s,
        )
    return cfg


def column_claims(
    column: Column,
    fg: FlightGraph,
    cfg: SimConfig,
    W: int | tuple[int, int] | None = None,
    *,
    _intent=None,
    _validate: bool = True,
    _claims: frozenset[RowKey] | None = None,
) -> frozenset[RowKey]:
    """Return the de-duplicated capacity rows claimed by ``column``.

    Validates the column against the graph, certifies it against the exact permanent-wall
    geometry, then collects its cell-visit and terminal/endpoint dwell rows.  The result is
    memoized on the graph's search cache.

    ``W`` is retained as a compatibility/checking argument for the formulation's window-width
    notation.  The actual offsets always come from :func:`derive_cell_window`; a scalar width alone
    cannot describe the shifted ``(-1, 0)`` footprint used when ``time_buffer_s == 0``.

    Parameters
    ------------
    - column (Column): the candidate schedule (cell path, departure step, level, lane indices).
    - fg (FlightGraph): the graph the column was priced over; supplies geometry and caches.
    - cfg (SimConfig): must equal the config the graph was built with.
    - W (int | tuple[int, int] | None): optional cell-window width or ``(lo, hi)`` offsets, checked
      against :func:`derive_cell_window`; ``None`` skips the check.
    - _intent: optional pre-built intent to reuse instead of re-translating the column.
    - _validate (bool): check route feasibility and use certified-claim caching. False
      constructs diagnostic claims only and neither reads nor writes that cache.
    - _claims (frozenset[RowKey] | None): the row union the caller already built for this exact
      column with the same window helpers (pricing's pre-check); every validation still runs,
      only the collection is skipped.  ``None`` collects the rows here.

    Return
    --------
    - output (frozenset[RowKey]): the capacity rows the column claims; raises ``ValueError`` if the
      column is invalid, out of budget, or overlaps permanent static terminal airspace.
    """
    if not _validate:
        lane_steps = (0 if fg.origin_terminal is None else
                      fg.origin_lanes[column.origin_lane_idx].steps)
        start = column.departure_step + fg.takeoff_steps[column.level] + lane_steps
        windows = _column_endpoint_steps(column, fg, cfg, start + len(column.cell_path) - 1)
        return _collect_column_claims(column, fg, cfg, derive_cell_window(cfg), start, windows)
    if cfg != fg._cfg:
        raise ValueError("column claims require the SimConfig used to build the flight graph")
    if column.flight_id != fg.request.flight_id:
        raise ValueError(
            f"column flight_id {column.flight_id} does not match graph flight "
            f"{fg.request.flight_id}"
        )
    if bool(column.is_round_trip) != (fg.return_graph is not None):
        raise ValueError(
            f"column round-trip mode ({column.is_round_trip}) does not match flight graph "
            f"({fg.return_graph is not None})"
        )
    if not 0 <= column.level < len(fg.levels):
        raise ValueError(
            f"column level {column.level} is outside graph levels [0, {len(fg.levels)})"
        )
    if not fg.base_step <= column.departure_step <= fg.latest_departure_step:
        raise ValueError(
            f"column departure step {column.departure_step} is outside legal range "
            f"[{fg.base_step}, {fg.latest_departure_step}]"
        )

    offsets = derive_cell_window(cfg)
    width = offsets[1] - offsets[0] + 1
    if W is not None:
        if isinstance(W, tuple):
            if W != offsets:
                raise ValueError(f"supplied cell-window offsets {W} != derived offsets {offsets}")
        else:
            try:
                supplied_width = operator.index(W)
            except TypeError as exc:
                raise TypeError("W must be an integer width or an (lo, hi) offset tuple") from exc
            if supplied_width != width:
                raise ValueError(
                    f"supplied cell-window width {supplied_width} != derived width {width}"
                )

    path = tuple(tuple(cell) for cell in column.cell_path)
    certificate_key = _certificate_key(column)
    with fg._search_cache.lock:
        certificate = fg._search_cache.certified_claims.get(certificate_key)
        if certificate is not None:
            fg._search_cache.certified_claims.move_to_end(certificate_key)
    if certificate is not None:
        old_departure, cached_claims, old_windows = certificate
        lane_steps = (0 if column.origin_lane_idx is None else
                      fg.origin_lanes[column.origin_lane_idx].steps)
        arrival = column.departure_step + fg.takeoff_steps[column.level] + lane_steps + len(path) - 1
        if arrival > fg.max_step:
            raise ValueError(f"column arrives at step {arrival}, beyond graph maximum {fg.max_step}")
        delta = column.departure_step - old_departure
        if delta == 0:
            return cached_claims
        if column.is_round_trip:
            assert fg.return_graph is not None and column.return_departure_step is not None
            ret_base = fg.return_base_step(arrival, column.level)
            max_ground_steps = fg.max_ground_steps
            if not ret_base <= column.return_departure_step <= ret_base + max_ground_steps:
                raise ValueError(
                    f"return departure step {column.return_departure_step} is outside "
                    f"[{ret_base}, {ret_base + max_ground_steps}]"
                )
            ret_fg = fg.return_graph
            ret_arr = ret_fg.outbound_arrival_step(
                column.return_departure_step,
                column.return_origin_lane_idx,
                len(column.return_cell_path) - 1,
                column.level,
            )
            if (
                not ret_fg.base_step <= column.return_departure_step <= ret_fg.latest_departure_step
                or ret_arr > ret_fg.max_step
            ):
                raise ValueError(
                    f"return column arrives at step {ret_arr}, beyond graph maximum {ret_fg.max_step}"
                )
        if column.is_round_trip or fg.request.parked_since_s is None:
            relative_windows = _relative_windows(column, fg, cfg, arrival)
            # Endpoint rounding depends on absolute floating-point timestamps. Only translate
            # the full union when its windows translate exactly; otherwise rebuild rows below.
            if relative_windows == old_windows:
                return frozenset(
                    RowKey.cell(*row.cell_coord, row.level, row.step + delta)
                    if row.kind == "cell" else RowKey.term(row.terminal_id, row.step + delta)
                    for row in cached_claims
                )

    def _validate_leg(leg_col: Column, leg_fg: FlightGraph, label: str) -> tuple[int, int]:
        leg_path = tuple(tuple(cell) for cell in leg_col.cell_path)
        if len(leg_path) < 2:
            raise ValueError(f"a {label} path must contain at least two cells and one lateral hop")
        if certificate is None and any(cell not in leg_fg.corridor_cells for cell in leg_path):
            invalid = next(cell for cell in leg_path if cell not in leg_fg.corridor_cells)
            raise ValueError(f"{label} cell {invalid} is outside the flight graph corridor")
        leg_fg_level = leg_fg.for_level(leg_col.level)
        for a, b in (() if certificate is not None else zip(leg_path, leg_path[1:])):
            if hg.hex_distance(a, b) != 1:
                raise ValueError(f"{label} contains a non-neighbour lateral hop {a} -> {b}")
            if (a, b) in leg_fg_level.forbidden_hops:
                raise ValueError(f"{label} hop {a} -> {b} overlaps permanent static terminal airspace")
        if certificate is None and leg_fg.turn_below_90 and not path_turns_valid(leg_path):
            raise ValueError(f"{label} turns by 90 degrees or more at an interior cruise cell")

        origin_lane_steps = 0
        if leg_fg.origin_terminal is not None:
            origin_lane = _selected_lane(leg_fg.origin_lanes, leg_col.origin_lane_idx, "origin")
            if leg_path[0] != origin_lane.cell:
                raise ValueError(
                    f"{label} origin cell {leg_path[0]} does not match selected lane {origin_lane.cell}"
                )
            origin_lane_steps = origin_lane.steps
        else:
            if leg_col.origin_lane_idx is not None:
                raise ValueError("origin_lane_idx must be None for a customer origin")
            if leg_path[0] != leg_fg.origin_cell:
                raise ValueError(
                    f"{label} origin cell {leg_path[0]} does not match request cell {leg_fg.origin_cell}"
                )

        if leg_fg.dest_terminal is not None:
            dest_lane = _selected_lane(leg_fg.dest_lanes, leg_col.dest_lane_idx, "dest")
            if leg_path[-1] != dest_lane.cell:
                raise ValueError(
                    f"{label} destination cell {leg_path[-1]} does not match selected lane {dest_lane.cell}"
                )
        else:
            if leg_col.dest_lane_idx is not None:
                raise ValueError("dest_lane_idx must be None for a customer destination")
            if leg_path[-1] != leg_fg.dest_cell:
                raise ValueError(
                    f"{label} destination cell {leg_path[-1]} does not match request cell {leg_fg.dest_cell}"
                )

        start = leg_col.departure_step + leg_fg.takeoff_steps[leg_col.level] + origin_lane_steps
        arr = start + len(leg_path) - 1
        if arr > leg_fg.max_step:
            raise ValueError(
                f"{label} arrives at step {arr}, beyond graph maximum {leg_fg.max_step}"
            )
        return start, arr

    corridor_start_step, arrival_step = _validate_leg(column, fg, "column")
    if column.is_round_trip:
        assert fg.return_graph is not None and column.return_departure_step is not None
        ret_fg = fg.return_graph
        ret_base = fg.return_base_step(arrival_step, column.level)
        max_ground_steps = fg.max_ground_steps
        if not ret_base <= column.return_departure_step <= ret_base + max_ground_steps:
            raise ValueError(
                f"return departure step {column.return_departure_step} is outside "
                f"[{ret_base}, {ret_base + max_ground_steps}]"
            )
        if not ret_fg.base_step <= column.return_departure_step <= ret_fg.latest_departure_step:
            raise ValueError(
                f"return departure step {column.return_departure_step} is outside legal range "
                f"[{ret_fg.base_step}, {ret_fg.latest_departure_step}]"
            )
        _validate_leg(_return_sub_column(column), ret_fg, "return column")

    # The graph's additive hop slack is an enumeration bound, not permission
    # to violate the simulation's independent budgets.  Translation is the
    # canonical gate: using its actual resampled centerline here prevents even
    # an ulp-level difference from making a claimed column fail at filing.
    from .translate import column_to_intent

    intent_cfg = cfg if column.is_round_trip else _single_leg_intent_cfg(fg, cfg)
    intent = (_intent if _intent is not None else column_to_intent(column, fg.request, intent_cfg)) if certificate is None else None
    if intent is not None and intent.status is not IntentStatus.ACCEPTED:
        raise ValueError(
            f"column violates max_detour_factor or another translation budget "
            f"({intent.denial_reason})"
        )

    # Static walls are deliberately not master rows.  The discrete
    # ``terminal_cells`` pruning is useful for pricing, but it is not an exact
    # representation of the permanent cylinders (and a single box can touch
    # both endpoint hubs while carrying only one tag).  Certify every canonical
    # column against the exact ledger geometry before exposing its row claims.
    # Reusing ``volumes_conflict`` is essential: its same-terminal cylinder
    # exemption is precisely the one applied again when the intent is filed.
    if fg.static_walls and intent is not None:
        for volume in intent.volumes:
            for wall, _wall_bound in fg._wall_index.candidates(volume.flat_aabb()):
                if volumes_conflict(volume, wall):
                    raise ValueError(
                        f"column for flight {column.flight_id} overlaps permanent static "
                        f"terminal {wall.terminal_id!r}"
                    )

    windows = _column_endpoint_steps(column, fg, cfg, arrival_step)
    result = (
        _collect_column_claims(column, fg, cfg, offsets, corridor_start_step, windows)
        if _claims is None else _claims
    )
    _store_claim_certificate(
        fg, certificate_key, column.departure_step, result,
        _relative_windows(column, fg, cfg, arrival_step),
    )
    return result


def _store_claim_certificate(
    fg: FlightGraph,
    key: tuple[Any, ...],
    departure_step: int,
    claims: frozenset[RowKey],
    relative_windows: tuple[tuple[int, int], ...],
) -> None:
    """Insert one claim certificate as most recent, evicting beyond ``_MAX_CERTIFIED_COLUMNS``."""
    cache = fg._search_cache
    with cache.lock:
        cache.certified_claims[key] = (departure_step, claims, relative_windows)
        cache.certified_claims.move_to_end(key)
        while len(cache.certified_claims) > _MAX_CERTIFIED_COLUMNS:
            cache.certified_claims.popitem(last=False)


def record_claim_certificate(
    column: Column, fg: FlightGraph, cfg: SimConfig, claims: frozenset[RowKey]
) -> None:
    """Leave the claim-certificate cache as ``column_claims`` would after certifying ``column``.

    For a caller that certified ``column`` by other means (pricing's volume-free path).  Later
    ``column_claims`` calls then find the same certificates, in the same LRU order, as if the
    route had gone through it: a same-departure or exactly translatable certificate is only
    refreshed, anything else is replaced.

    Parameters
    ------------
    - column (Column): the certified route; it must arrive by ``fg.max_step``.
    - fg (FlightGraph): the graph whose cache holds the certificates.
    - cfg (SimConfig): the graph's config, for the endpoint windows.
    - claims (frozenset[RowKey]): the route's exact claim rows.

    Return
    --------
    - output (None): updates ``fg._search_cache.certified_claims``.
    """
    key = _certificate_key(column)
    cache = fg._search_cache
    with cache.lock:
        certificate = cache.certified_claims.get(key)
        if certificate is not None:
            cache.certified_claims.move_to_end(key)
    if certificate is not None and certificate[0] == column.departure_step:
        return
    lane_steps = (0 if column.origin_lane_idx is None else
                  fg.origin_lanes[column.origin_lane_idx].steps)
    arrival = column.departure_step + fg.takeoff_steps[column.level] + lane_steps + len(column.cell_path) - 1
    windows = _relative_windows(column, fg, cfg, arrival)
    if certificate is not None and certificate[2] == windows:
        return
    _store_claim_certificate(fg, key, column.departure_step, claims, windows)


__all__ = [
    "Cell",
    "FlightGraph",
    "FlightGraphInfeasible",
    "RowIndex",
    "RowKey",
    "StaticTerminalCatalog",
    "build_flight_graph",
    "column_claims",
]
