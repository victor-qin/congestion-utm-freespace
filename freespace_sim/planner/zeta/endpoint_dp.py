"""Reverse integer-clock Endpoint DP check and SuffixTableBound handoff for Zeta* pricing."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence, Set as AbstractSet
from contextlib import closing
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import math
import time
from typing import TYPE_CHECKING

import numpy as np
from numba import njit

from ...volumes import Volume4D, exit_radius, fold_corners_to_columns
from ..reservation_windows import terminal_claim_steps
from ..route_cost import CostModel
from ..route_domain import RowKey
from .completion_geometry import distance_error, geometry
from .geometry import volume_spatial_cells
from .model import Cell, Route, SearchSettings
from .timing import edge_end_times

if TYPE_CHECKING:
    from .search import ZetaGraph

INF: int = 1 << 60
DEFAULT_MAX_TABLE_STATES: int = 64_000_000


class _DeclineEndpointDP(Exception):
    """Signal that a flight or dual vector falls outside the proved Endpoint DP envelope."""


def _require(condition: bool, reason: str) -> None:
    """Decline the optional Endpoint DP check cleanly even when Python runs with -O."""
    if not condition:
        raise _DeclineEndpointDP(reason)


def _check_deadline(deadline: float | None) -> None:
    """Stop preparation before publishing an incomplete certificate past the pricing cutoff."""
    if deadline is not None and time.perf_counter() >= deadline:
        raise TimeoutError("Endpoint DP preparation exceeded the pricing deadline")


@njit(cache=True, nogil=True)
def propagate(
    table: np.ndarray,
    targets: np.ndarray,
    durations: np.ndarray,
    cost: np.ndarray,
    headings: np.ndarray,
    allowed: np.ndarray,
) -> None:
    """
    Minimize integer-clock suffix cost backward over every turn-legal outgoing link.

    Parameters
    ------------
    - table (np.ndarray): mutable int64 DP array of shape (ticks, n_cells, n_headings).
    - targets (np.ndarray): int32 target cell index per (cell, direction), or -1 if absent.
    - durations (np.ndarray): int32 1-second tick duration per (cell, direction).
    - cost (np.ndarray): int64 quantized physical air cost per (cell, direction).
    - headings (np.ndarray): int64 incoming heading class produced by each direction.
    - allowed (np.ndarray): bool turn-legality matrix of shape (n_headings, n_directions).

    Return
    --------
    - output (None): updates table in place in descending tick order.
    """
    for tick in range(table.shape[0] - 1, -1, -1):
        for node in range(table.shape[1]):
            best = table[tick, node]
            for edge in range(targets.shape[1]):
                neighbor = targets[node, edge]
                destination_tick = tick + durations[node, edge]
                if neighbor < 0 or destination_tick >= table.shape[0]:
                    continue
                dest_val = table[destination_tick, neighbor, headings[edge]]
                if dest_val >= INF:
                    continue
                value = dest_val + cost[node, edge]
                for heading in range(best.size):
                    if allowed[heading, edge] and value < best[heading]:
                        best[heading] = value


_ENDPOINT_DP_WARMED: bool = False


def warm_endpoint_dp() -> None:
    """Trigger Numba compilation or cache load of propagate on a minimal 1-state table."""
    global _ENDPOINT_DP_WARMED
    if _ENDPOINT_DP_WARMED:
        return
    table = np.full((1, 1, 1), INF, dtype=np.int64)
    targets = np.full((1, 1), -1, dtype=np.int32)
    durations = np.zeros((1, 1), dtype=np.int32)
    cost = np.zeros((1, 1), dtype=np.int64)
    headings = np.zeros(1, dtype=np.int64)
    allowed = np.ones((1, 1), dtype=np.bool_)
    propagate(table, targets, durations, cost, headings, allowed)
    _ENDPOINT_DP_WARMED = True


@dataclass(slots=True)
class SuffixTableBound:
    """
    Admissible completion-cost bound backed by the 1-leg Endpoint DP table over [tick, hex, heading].

    Subtracting live prefix row charges against ``suffix_keys`` on non-terminal states and against
    ``sink_keys`` on terminal destination states prevents double-counting shared 4D buffered rows
    across Link L-1, final Link L, and customer hover while retaining all non-overlapping charges.

    Attributes
    ------------
    - table (np.ndarray): int64 cost-to-go units of shape (ticks, n_cells, n_headings) for >=1 remaining link.
    - first_step_table (dict[int, np.ndarray]): int64 cost-to-go units per origin cell index for first=True roots.
    - sink_units (np.ndarray): int64 customer-hover reservation units of shape (ticks,) for terminal=True states.
    - suffix_keys (frozenset[RowKey]): positive rows charged anywhere in a final link or customer hover.
    - sink_keys (frozenset[RowKey]): positive rows charged anywhere in customer hover alone.
    - units (dict[RowKey, int]): exact-price downward-quantized integer weights at scale 2**-34.
    - lane_fold_m (dict[int | None, float]): downward-rounded folded endpoint distances per origin lane.
    - cell_ids (dict[Cell, int]): mapping from waypoint cell (q, r) to DP node index.
    - target_cell (Cell): destination attachment cell for this single-destination graph.
    - base_tick (int): earliest 1-second integer clock index represented at tick 0.
    - ticks (int): number of 1-second ticks covered by table and sink_units.
    - last_departure (int): latest departure step covered by the DP horizon.
    - n_headings (int): number of turn-legality heading classes in table.
    - quantum (float): dyadic unit value 2**-34.
    - coeff_pos (float): downward-rounded air_weight / nominal_speed_mps multiplier for nonnegative delta_m.
    - coeff_neg (float): upward-rounded air_weight / nominal_speed_mps multiplier for negative delta_m.
    - reference (float): reference trajectory distance subtracted by the detour objective.
    - max_length (float): maximum admissible horizontal air path length for this flight.
    - rounding_guard (float): outward whole-route floating-point rounding allowance.
    - table_states (int): total entries in table (ticks * n_cells * n_headings).
    """

    table: np.ndarray
    first_step_table: dict[int, np.ndarray]
    sink_units: np.ndarray
    suffix_keys: frozenset[RowKey]
    sink_keys: frozenset[RowKey]
    units: dict[RowKey, int]
    lane_fold_m: dict[int | None, float]
    cell_ids: dict[Cell, int]
    target_cell: Cell
    base_tick: int
    ticks: int
    last_departure: int
    n_headings: int
    quantum: float
    coeff_pos: float
    coeff_neg: float
    reference: float
    max_length: float
    rounding_guard: float
    table_states: int
    _bound_ready: bool = False
    _suffix_row_prices: np.ndarray | None = None
    _sink_row_prices: np.ndarray | None = None
    _withheld_suffix_units: int = 0
    _withheld_sink_units: int = 0
    _negative: float = 0.0
    _combined_guard: float = 0.0

    def bind(
        self,
        rows: tuple[RowKey, ...],
        search_prices: Mapping[RowKey, float],
        negative: float,
        price_error: float,
        tol: float,
    ) -> None:
        """
        Pack search-vector row overlap arrays and price_snap withholding allowances for one search call.

        Parameters
        ------------
        - rows (tuple[RowKey, ...]): Zeta* _RowTable.rows ordering used by integer paid arrays.
        - search_prices (Mapping[RowKey, float]): active search prices (after price_snap if enabled).
        - negative (float): total negative search-price credit from prepare_price_floor.
        - price_error (float): floating-point summation guard from prepare_price_floor.
        - tol (float): Zeta* numerical tolerance subtracted from price floors.

        Return
        --------
        - output (None): populates packed lookup arrays on self in place.
        """
        scale = Fraction(self.quantum)
        self._suffix_row_prices = np.array(
            [max(0.0, float(search_prices.get(r, 0.0))) if r in self.suffix_keys else 0.0 for r in rows],
            dtype=np.float64,
        )
        self._sink_row_prices = np.array(
            [max(0.0, float(search_prices.get(r, 0.0))) if r in self.sink_keys else 0.0 for r in rows],
            dtype=np.float64,
        )
        # Deduct any sub-epsilon exact units withheld from search_prices by price_snap so floors
        # remain admissible in Zeta*'s snapped search space as well as at full prices.
        self._withheld_suffix_units = sum(
            max(0, self.units.get(r, 0) - int(Fraction(max(0.0, float(search_prices.get(r, 0.0)))) // scale))
            for r in self.suffix_keys
        )
        self._withheld_sink_units = sum(
            max(0, self.units.get(r, 0) - int(Fraction(max(0.0, float(search_prices.get(r, 0.0)))) // scale))
            for r in self.sink_keys
        )
        self._negative = float(negative)
        self._combined_guard = math.nextafter(
            math.nextafter(self.rounding_guard + float(price_error), math.inf) + float(tol),
            math.inf,
        )
        self._bound_ready = True

    def floor_ids(
        self,
        cell: Cell,
        context_tuple: tuple[int, int | None, int | None, Cell, float, float | None],
        stamp: float,
        length: float,
        positive_paid: float,
        paid: np.ndarray,
        terminal: bool,
        first: bool,
        heading: int,
    ) -> float:
        """
        Evaluate a conservative completion-cost lower bound for one Zeta* prefix state.

        Parameters
        ------------
        - cell (Cell): current waypoint hex coordinates.
        - context_tuple (tuple): Zeta* context (departure_step, oi, di, goal, ground_cost, fold_m).
        - stamp (float): exact arrival timestamp at cell in seconds.
        - length (float): sequentially accumulated horizontal path length in metres.
        - positive_paid (float): accumulated positive search-price subtotal across all seen prefix rows.
        - paid (np.ndarray): sorted unique integer row IDs currently live (unexpired) on this prefix.
        - terminal (bool): True when the final link to goal has already been traversed.
        - first (bool): True at an unexpanded root before the first cruise link.
        - heading (int): incoming TurnClasses index (0 at roots and terminal sinks).

        Return
        --------
        - output (float): admissible completion floor in search-price objective units, or -inf if outside scope.
        """
        if not self._bound_ready:
            raise RuntimeError("SuffixTableBound.bind() must be called before floor_ids()")
        dep, oi, _di, goal, ground, fold_m = context_tuple
        lane_fold = self.lane_fold_m.get(oi)
        if goal != self.target_cell or fold_m is None or lane_fold is None or dep > self.last_departure:
            return -math.inf
        if not (math.isfinite(stamp) and math.isfinite(length) and math.isfinite(positive_paid)):
            return -math.inf
        rounded_stamp = round(stamp)
        if abs(stamp - rounded_stamp) > 1e-9:
            return -math.inf
        tick = int(rounded_stamp) - self.base_tick
        if tick < 0 or tick >= self.ticks:
            return -math.inf

        if terminal:
            if cell != self.target_cell:
                return -math.inf
            raw_units = int(self.sink_units[tick])
            withheld = self._withheld_sink_units
            row_prices = self._sink_row_prices
        else:
            dp_node = self.cell_ids.get(cell)
            if dp_node is None:
                return -math.inf
            if first:
                first_arr = self.first_step_table.get(dp_node)
                raw_units = int(first_arr[tick]) if first_arr is not None else int(self.table[tick, dp_node].min())
            else:
                dp_heading = heading - 1
                if dp_heading < 0 or dp_heading >= self.n_headings:
                    return -math.inf
                raw_units = int(self.table[tick, dp_node, dp_heading])
            withheld = self._withheld_suffix_units
            row_prices = self._suffix_row_prices

        if raw_units >= INF:
            return math.inf if length <= self.max_length + 1e-7 else -math.inf

        eff_units = raw_units - withheld if raw_units > withheld else 0
        if row_prices is None:
            return -math.inf
        n_paid = int(paid.shape[0])
        if n_paid == 0:
            interior_positive = positive_paid if positive_paid > 0.0 else 0.0
        else:
            ov = float(row_prices[paid].sum())
            if ov <= 0.0:
                interior_positive = positive_paid if positive_paid > 0.0 else 0.0
            else:
                # Upper-bound floating-point sum of live suffix-overlapping rows so subtraction rounds down.
                ov_up = ov + (n_paid + 2) * math.ulp(ov)
                interior_positive = (
                    max(0.0, math.nextafter(positive_paid - ov_up, -math.inf))
                    if positive_paid > ov_up
                    else 0.0
                )

        s1 = math.nextafter(length + lane_fold, -math.inf)
        delta_m = math.nextafter(s1 - self.reference, -math.inf)
        coeff = self.coeff_pos if delta_m >= 0.0 else self.coeff_neg
        air_offset = math.nextafter(coeff * delta_m, -math.inf)
        rem_value = math.nextafter(eff_units * self.quantum, -math.inf)

        total = math.nextafter(ground + air_offset, -math.inf)
        total = math.nextafter(total + rem_value, -math.inf)
        total = math.nextafter(total + interior_positive, -math.inf)
        total = math.nextafter(total + self._negative, -math.inf)
        total = math.nextafter(total - self._combined_guard, -math.inf)
        return total if math.isfinite(total) else -math.inf


@dataclass(frozen=True, slots=True)
class EndpointDPOutcome:
    """
    Whole-domain exact-price certificate, witness route, and 1-leg table from the Endpoint DP check.

    Attributes
    ------------
    - route (Route | None): canonical full-volume witness route reconstructed from the best DP stage.
    - cost_floor (float): outward-rounded exact-price cost lower bound across all feasible routes, or -inf.
    - upper_gain (float): outward-rounded reduced-cost upper bound (target_cost - cost_floor), or inf.
    - suffix_bound (SuffixTableBound | None): 1-leg suffix table for re-ordering Zeta* on fallback.
    - table_states (int): total [tick, hex, heading] entries allocated across executed DP stages.
    - elapsed_s (float): wall seconds spent inside the Endpoint DP check.
    - two_end_used (bool): whether adaptive 2-end refinement (first 2 + last 2 links) was executed.
    - declined_reason (str | None): eligibility guard or deadline reason if the DP check declined.
    """

    route: Route | None
    cost_floor: float
    upper_gain: float
    suffix_bound: SuffixTableBound | None
    table_states: int
    elapsed_s: float
    two_end_used: bool = False
    declined_reason: str | None = None


def _endpoint_row_union(graph: ZetaGraph, route: Route) -> set[RowKey]:
    """Collect all reservation rows covered by takeoff, first two links, and last two links plus customer hover."""
    intent = graph.intent(route)
    if not intent.accepted or not intent.volumes:
        return set()
    path = route.cell_path
    first_two_parts = [graph.parts(a, b, i == 0, False) for i, (a, b) in enumerate(zip(path[:2], path[1:3]))]
    last_two_parts = [graph.parts(a, b, False, i == 1) for i, (a, b) in enumerate(zip(path[-3:-1], path[-2:]))]
    if any(parts is None for parts in (*first_two_parts, *last_two_parts)):
        return set()
    first_two = sum(len(parts) for parts in first_two_parts if parts is not None)
    last_two = sum(len(parts) for parts in last_two_parts if parts is not None)
    endpoint_volumes = (*intent.volumes[: 1 + first_two], *intent.volumes[-(last_two + 1) :])
    return set().union(*(graph.rows(vol) for vol in endpoint_volumes))


def _certificates_with_handoff(
    graph: ZetaGraph,
    prices: Mapping[RowKey, float],
    model: CostModel,
    margin: float,
    forbidden_rows: AbstractSet[RowKey],
    suffix_depths: tuple[int, ...],
    *,
    deadline: float | None = None,
    max_table_states: int | None = None,
    prefix_schedule: tuple[int, ...] | None = None,
    retain_bound: bool = True,
) -> Iterator[tuple[dict[str, object], Route | None, SuffixTableBound | None]]:
    """
    Run the 1-leg (and optional 2-end) Endpoint DP while optionally capturing the 1-leg SuffixTableBound.

    Parameters
    ------------
    - graph (ZetaGraph): flight graph and exact reservation/timing authority.
    - prices (Mapping[RowKey, float]): full frozen dual vector.
    - model (CostModel): physical cost weights.
    - margin (float): target or incumbent cost cutoff, or math.inf when unbounded.
    - forbidden_rows (AbstractSet[RowKey]): hard-excluded capacity rows.
    - suffix_depths (tuple[int, ...]): sequence of suffix link counts, starting with 1.
    - deadline (float | None): monotonic cutoff shared with pricing.
    - max_table_states (int | None): dense table state ceiling per stage.
    - prefix_schedule (tuple[int, ...] | None): matching prefix link counts per stage.
    - retain_bound (bool): whether to materialize and retain the 1-leg SuffixTableBound.

    Return
    --------
    - output (Iterator[tuple[dict[str, object], Route | None, SuffixTableBound | None]]): setup metadata
      followed by per-stage certificates, canonical witness routes, and the 1-leg SuffixTableBound.
    """
    started = time.perf_counter()
    fg, cfg, options = graph.fg, graph.cfg, graph.options
    flight = fg.request.flight_id
    forbidden_rows = frozenset(forbidden_rows)
    _check_deadline(deadline)

    _require(math.isfinite(model.ground_weight) and model.ground_weight > 0.0, "nonpositive_ground_weight")
    _require(math.isfinite(model.air_weight) and model.air_weight > 0.0, "nonpositive_air_weight")
    _require(math.isfinite(cfg.nominal_speed_mps) and cfg.nominal_speed_mps > 0.0, "invalid_nominal_speed")
    _require(
        graph.turns is not None and not options.forward_cruise,
        "unsupported_graph_mode",
    )
    _require(
        len(fg.levels) == 1 and fg.origin_terminal is not None and fg.dest_terminal is None,
        "unsupported_terminals",
    )
    _require(
        len(graph.destinations) == 1 and graph.destinations[0][0] is None and bool(graph.origins),
        "unsupported_endpoints",
    )
    _require((cfg.dt_s, cfg.time_buffer_s) == (4, 4), "unsupported_dt_or_buffer")
    _require((options.arrival_snap_s, options.speed_fraction) == (1.0, 0.05), "unsupported_arrival_snap")
    _require(math.isfinite(graph.reference) and graph.reference > 0.0, "nonpositive_reference")
    _require(math.isfinite(graph.max_length) and 0.0 < graph.max_length < 2**16, "max_length_out_of_range")
    _require(all(math.isfinite(p) and p >= 0.0 for p in prices.values()), "negative_or_nonfinite_prices")
    _require(all(p == 0.0 or row.kind == "cell" for row, p in prices.items()), "nonzero_terminal_price")
    _require(
        margin == math.inf or (math.isfinite(margin) and 0.0 <= margin < 2**16),
        "margin_out_of_range",
    )
    _require(
        bool(suffix_depths) and suffix_depths[0] == 1 and all(1 <= d <= 4 for d in suffix_depths),
        "invalid_suffix_depths",
    )

    roots = [graph.point(cell) for _, cell, _ in graph.origins]
    min_exit = exit_radius(fg.origin_terminal, cfg)
    _require(
        all(math.dist(root[:2], fg.request.origin[:2]) >= min_exit for root in roots)
        and all(graph.fold_length(lane, None) is not None for lane, _, _ in graph.origins),
        "origin_inside_exit_radius",
    )

    contribution = Fraction(model.air_weight) / Fraction(cfg.nominal_speed_mps)
    coeff_f = float(contribution)
    coeff_pos = math.nextafter(coeff_f, -math.inf) if Fraction(coeff_f) > contribution else coeff_f
    coeff_neg = math.nextafter(coeff_f, math.inf) if Fraction(coeff_f) < contribution else coeff_f

    quantum = 2.0**-34
    scale = Fraction(quantum)
    units = {row: int(Fraction(price) // scale) for row, price in prices.items() if price > 0.0}
    positive_keys = frozenset(row for row, value in units.items() if value)
    _require(sum(units.values()) * quantum + 20_000.0 < (2**52) * quantum, "unit_sum_overflow")

    static = geometry(graph, None, deadline)
    if static is None:
        raise TimeoutError("Endpoint DP topology preparation exceeded the pricing deadline")
    cells, outgoing = static
    dist_err_info = distance_error(graph, cells, outgoing)
    _require(dist_err_info is not None, "unsupported_distance_guard")
    assert dist_err_info is not None
    distance_guard, edge_limit, _ = dist_err_info
    _require(edge_limit < 256, "edge_limit_exceeded")

    arithmetic_scale = 2.0**18
    rounding_guard = math.nextafter(
        float(contribution) * (2 * edge_limit + 2) * math.ulp(arithmetic_scale)
        + 64 * math.ulp(arithmetic_scale),
        math.inf,
    )
    _require(
        max(1.0, float(contribution)) * (graph.max_length + 2.0 * options.connection_radius_m)
        < arithmetic_scale / 4.0,
        "air_scale_overflow",
    )

    offsets = {offset: k for k, offset in enumerate(graph._offsets)}
    cell_ids = {cell: k for k, cell in enumerate(cells)}
    target_cell = graph.destinations[0][1]
    _require(target_cell in cell_ids, "unreachable_target_cell")
    destination = cell_ids[target_cell]
    assert graph.turns is not None
    # Class 0 is unconstrained (roots/sinks); every cruise link produces a positive TurnClasses index 1..count-1.
    allowed = np.asarray(
        [[offset in choices for offset in offsets] for choices in graph.turns.allowed[1:]],
        dtype=np.bool_,
    )
    headings = np.asarray([graph.turns.classes[offset] - 1 for offset in offsets], dtype=np.int64)
    _require(allowed.shape[0] > 0 and bool(np.all(headings >= 0)), "invalid_turn_classes")

    static_key = (contribution, scale)
    cached_tables = getattr(graph, "_endpoint_dp_tables", None)
    if cached_tables is not None and cached_tables[0] == static_key:
        _, targets, durations, costs, reverse, ratio_max = cached_tables
    else:
        targets = np.full((len(cells), len(offsets)), -1, dtype=np.int32)
        durations = np.zeros_like(targets)
        costs = np.zeros(targets.shape, dtype=np.int64)
        reverse = defaultdict(list)
        ratio_max = Fraction(0)
        speed_hi = 1.0 + options.speed_fraction
        speed_lo = 1.0 - options.speed_fraction
        metric_cache: dict[tuple[tuple[float, ...], int], tuple[Fraction, int]] = {}
        points_xy = [graph.point(c)[:2] for c in cells]
        for source, edges in enumerate(outgoing):
            _check_deadline(deadline)
            x, y = cells[source]
            sx, sy = points_xy[source]
            for edge in edges:
                end = edge.target
                offset = (cells[end][0] - x, cells[end][1] - y)
                j = offsets[offset]
                edurs = edge.durations
                elens = edge.lengths
                count = len(elens)
                _require(1 <= len(edurs) <= 2, "unexpected_edge_subparts")
                nominal = edurs[0] if count == 1 else edurs[0] + edurs[1]
                step_ticks = round(nominal)
                _require(abs(nominal - step_ticks) < 0.1 and step_ticks in (4, 7), "non_integer_edge_ticks")
                _require(nominal / speed_hi < step_ticks - 1e-3, "speed_upper_margin")
                _require(nominal / speed_lo > step_ticks + 1e-3, "speed_lower_margin")
                ex, ey = points_xy[end]
                dx, dy = ex - sx, ey - sy
                if count == 1:
                    _require(math.sqrt(dx * dx + dy * dy) == elens[0], "noncanonical_edge_lengths")
                else:
                    mx, my = sx + 0.5 * dx, sy + 0.5 * dy
                    _require(
                        (sx + 0.0 * dx, sy + 0.0 * dy) == (sx, sy)
                        and (sx + 1.0 * dx, sy + 1.0 * dy) == (ex, ey),
                        "noncanonical_edge_endpoints",
                    )
                    h0x, h0y = mx - sx, my - sy
                    h1x, h1y = ex - mx, ey - my
                    _require(
                        (math.sqrt(h0x * h0x + h0y * h0y), math.sqrt(h1x * h1x + h1y * h1y)) == elens,
                        "noncanonical_edge_lengths",
                    )
                m_key = (elens, step_ticks)
                cached_metric = metric_cache.get(m_key)
                if cached_metric is None:
                    metres = Fraction(elens[0]) if count == 1 else Fraction(elens[0]) + Fraction(elens[1])
                    cached_metric = (step_ticks / metres, int(contribution * metres // scale))
                    metric_cache[m_key] = cached_metric
                edge_ratio, edge_cost = cached_metric
                if edge_ratio > ratio_max:
                    ratio_max = edge_ratio
                targets[source, j] = end
                costs[source, j] = edge_cost
                durations[source, j] = step_ticks
                reverse[end].append((source, j, edge))
        graph._endpoint_dp_tables = (static_key, targets, durations, costs, reverse, ratio_max)

    _require(ratio_max > 0, "empty_corridor_edges")
    _require(distance_guard > 2 * edge_limit * math.ulp(graph.max_length + 1e-7), "insufficient_distance_guard")
    budget = Fraction(graph.max_length + 1e-7) + Fraction(distance_guard)
    cruise_ticks = math.ceil(budget * ratio_max)

    # Any departure past last_departure incurs a ground-delay cost exceeding margin on its own;
    # when margin is infinite, cap last_departure so dense table states fit within max_table_states.
    ground_step_cost = 4.0 * float(model.ground_weight)
    min_lane_steps = min(steps for _, _, steps in graph.origins)
    max_lane_steps = max(steps for _, _, steps in graph.origins)
    base_tick = (fg.base_step + fg.takeoff_steps[0] + min_lane_steps) * 4
    if math.isfinite(margin):
        last_departure = min(
            fg.latest_departure_step,
            fg.base_step + math.floor((margin + 1.0) / ground_step_cost),
        )
        while (
            last_departure < fg.latest_departure_step
            and ground_step_cost * (last_departure + 1 - fg.base_step) <= margin
        ):
            last_departure += 1
    else:
        last_departure = fg.latest_departure_step
        max_horizon = (2**13) - 1
        if max_table_states is not None:
            max_ticks = max_table_states // (len(cells) * int(allowed.shape[0]))
            max_horizon = min(max_horizon, base_tick + max_ticks - 1)
        max_dep_from_horizon = (max_horizon - cruise_ticks) // 4 - fg.takeoff_steps[0] - max_lane_steps
        if max_dep_from_horizon >= fg.base_step:
            last_departure = min(last_departure, max_dep_from_horizon)
    late_floor = (
        math.nextafter(ground_step_cost * (last_departure + 1 - fg.base_step), -math.inf)
        if last_departure < fg.latest_departure_step
        else math.inf
    )
    max_ground_cost = ground_step_cost * max(0, last_departure - fg.base_step)
    finite_margin = margin if math.isfinite(margin) else 0.0
    _require(
        math.fsum(prices.values()) + finite_margin + max_ground_cost + graph.max_length < arithmetic_scale / 2.0,
        "total_scale_overflow",
    )

    last_root = (last_departure + fg.takeoff_steps[0] + max_lane_steps) * 4
    horizon = last_root + cruise_ticks
    _require(0 < base_tick <= horizon < 2**13, "clock_horizon_out_of_range")
    ticks = horizon - base_tick + 1
    table_states = ticks * len(cells) * int(allowed.shape[0])
    _require(max_table_states is None or table_states <= max_table_states, "table_states_exceeded")

    yield (
        dict(
            flight=flight,
            nodes=len(cells),
            ticks=ticks,
            root_first=fg.base_step,
            root_last=last_departure,
            late_floor=late_floor,
            rounding_guard=rounding_guard,
            edge_limit=edge_limit,
            horizon=horizon,
            quantum=quantum,
            margin=margin,
            table_states=table_states,
            setup_s=time.perf_counter() - started,
        ),
        None,
        None,
    )

    minimum_root_dist = min(math.dist(graph.point(cell), graph.point(target_cell)) for _, cell, _ in graph.origins)
    prefixes = (0,) * len(suffix_depths) if prefix_schedule is None else prefix_schedule
    _require(
        len(prefixes) == len(suffix_depths) and all(p in (0, 1, 2, 3) for p in prefixes),
        "invalid_prefix_schedule",
    )
    # Match ZetaGraph's +1e-8/+1e-7 edge-connection slack so no legal 1-link (or <=k-link) route slips inside the DP's >=2-link envelope.
    edge_radius = options.connection_radius_m + 1e-7
    _require(minimum_root_dist > suffix_depths[0] * edge_radius, "route_too_short")

    endpoint_lengths: dict[int | None, Fraction] = {}
    lane_fold_m: dict[int | None, float] = {}
    target_point = np.asarray(graph.point(target_cell))
    for lane, start, _ in graph.origins:
        start_point = np.asarray(graph.point(start))
        folded = fold_corners_to_columns(
            [start_point, target_point],
            fg.request.origin,
            fg.request.dest,
            fg.origin_terminal,
            fg.dest_terminal,
            cfg,
        )
        _require(len(folded) == 3 and np.array_equal(folded[1], start_point), "unexpected_endpoint_fold")
        endpoint_segments = np.asarray([folded[0][:2] - start_point[:2], fg.request.dest[:2] - target_point[:2]])
        parts = np.linalg.norm(endpoint_segments, axis=1)
        fold_frac = sum(Fraction(float(value)) for value in parts)
        endpoint_lengths[lane] = fold_frac
        fold_f = float(fold_frac)
        lane_fold_m[lane] = math.nextafter(fold_f, -math.inf) if Fraction(fold_f) > fold_frac else fold_f

    if options.leg_cache:
        from .leg_cache import get_footprint

    custom_rows = "rows" in graph.__dict__
    forbidden_by_cell: defaultdict[tuple[int, int, int], set[int]] = defaultdict(set)
    for row in forbidden_rows:
        if row.kind == "cell":
            forbidden_by_cell[row[1:4]].add(row.step)
    positive_by_cell: defaultdict[tuple[int, int, int], dict[int, RowKey]] = defaultdict(dict)
    for row in positive_keys:
        if row.kind == "cell":
            positive_by_cell[row[1:4]][row.step] = row

    @lru_cache(None)
    def shape_watch(shape: object) -> tuple[tuple[set[int], ...], tuple[dict[int, RowKey], ...]]:
        """Pre-filter forbidden and positive step tables to the spatial cells covered by shape."""
        covered = (
            get_footprint(shape, cfg)  # type: ignore[arg-type]
            if options.leg_cache
            else volume_spatial_cells(shape, cfg)  # type: ignore[arg-type]
        )
        forb = tuple(forbidden_by_cell[c] for c in covered if c in forbidden_by_cell)
        pos = tuple(positive_by_cell[c] for c in covered if c in positive_by_cell)
        return forb, pos

    suffix_keys_acc: set[RowKey] = set()
    sink_keys_acc: set[RowKey] = set()

    def timed_edge_rows(
        parts: Sequence[object], ds: tuple[float, ...], clock: int,
    ) -> tuple[frozenset[RowKey] | None, float]:
        """Collect positive buffered 4D reservation rows across one link, or None if forbidden."""
        rows: set[RowKey] = set()
        stamp = float(clock)
        blocked = False
        for part, arrival in zip(
            parts,
            edge_end_times(stamp, ds, options.arrival_snap_s, options.speed_fraction),
            strict=True,
        ):
            if not blocked:
                if custom_rows:
                    volume = Volume4D(
                        part.shape,  # type: ignore[attr-defined]
                        stamp - cfg.time_buffer_s,
                        arrival + cfg.time_buffer_s,
                        terminal_id=part.terminal_id,  # type: ignore[attr-defined]
                    )
                    vol_rows = graph.rows(volume)
                    if forbidden_rows and not vol_rows.isdisjoint(forbidden_rows):
                        blocked = True
                    elif positive_keys:
                        rows.update(vol_rows & positive_keys)
                else:
                    forb_sets, pos_maps = shape_watch(part.shape)  # type: ignore[attr-defined]
                    if forb_sets or pos_maps:
                        periods = terminal_claim_steps(
                            stamp - cfg.time_buffer_s, arrival + cfg.time_buffer_s, cfg,
                        )
                        if any(step in s_set for s_set in forb_sets for step in periods):
                            blocked = True
                        elif pos_maps:
                            for p_map in pos_maps:
                                for step in periods:
                                    hit = p_map.get(step)
                                    if hit is not None:
                                        rows.add(hit)
            stamp = arrival
        return (None if blocked else frozenset(rows)), stamp

    @lru_cache(None)
    def claim_series(source: int, end: int) -> list[frozenset[RowKey] | None] | None:
        """Return positive rows claimed by one suffix edge at each integer tick, or None entries when blocked."""
        parts = graph.parts(cells[source], cells[end], False, end == destination)
        if end == destination:
            _require(parts == graph.parts(cells[source], cells[end], False, False), "terminal_part_mismatch")
        if parts is None:
            return None
        ds = tuple(part.duration for part in parts)
        theoretical = next(edge for edge in outgoing[source] if edge.target == end)
        _require(
            ds == theoretical.durations and tuple(part.length for part in parts) == theoretical.lengths,
            "suffix_part_geometry_mismatch",
        )
        step_ticks = round(math.fsum(ds))
        result: list[frozenset[RowKey] | None] = []
        for clock in range(base_tick, horizon + 1):
            _check_deadline(deadline)
            frozen, end_stamp = timed_edge_rows(parts, ds, clock)
            _require(end_stamp == clock + step_ticks, "suffix_clock_drift")
            result.append(frozen)
            if frozen is not None:
                suffix_keys_acc.update(frozen)
        return result

    sink_rows: list[frozenset[RowKey] | None] = []
    sink_proto = graph.endpoint(False, 0.0)
    sink_forb, sink_pos = ((), ()) if custom_rows else shape_watch(sink_proto.shape)
    for clock in range(base_tick, horizon + 1):
        _check_deadline(deadline)
        if custom_rows:
            raw_sink = graph.rows(graph.endpoint(False, float(clock)))
            if forbidden_rows and not raw_sink.isdisjoint(forbidden_rows):
                sink_rows.append(None)
                continue
            s_rows = frozenset(raw_sink & positive_keys)
        elif not (sink_forb or sink_pos):
            s_rows = frozenset()
        else:
            sink_vol = graph.endpoint(False, float(clock))
            periods = terminal_claim_steps(sink_vol.t_start, sink_vol.t_end, cfg)
            if any(step in s_set for s_set in sink_forb for step in periods):
                sink_rows.append(None)
                continue
            s_rows = frozenset(
                hit
                for p_map in sink_pos
                for step in periods
                if (hit := p_map.get(step)) is not None
            )
        sink_rows.append(s_rows)
        sink_keys_acc.update(s_rows)
        suffix_keys_acc.update(s_rows)
    sink_units = np.asarray(
        [INF if rows is None else sum(units[r] for r in rows) for rows in sink_rows],
        dtype=np.int64,
    )

    def sequences(
        length: int, end: int, next_offset: int | None = None,
    ) -> Iterator[tuple[tuple[int, int, int, object], ...]]:
        """Enumerate legal final edge sequences backward, enforcing interior turn classes."""
        if length == 0:
            yield ()
            return
        for source, j, edge in reverse[end]:
            if next_offset is not None and not allowed[headings[j], next_offset]:
                continue
            if claim_series(source, end) is None:
                continue
            for tail in sequences(length - 1, source, j):
                yield (*tail, (source, end, j, edge))

    captured_bound: SuffixTableBound | None = None
    table: np.ndarray | None = None
    ground_weight_frac = Fraction(model.ground_weight)

    for suffix_links, prefix_links in zip(suffix_depths, prefixes, strict=True):
        _check_deadline(deadline)
        if suffix_links > 1 or prefix_links > 0:
            _require(
                minimum_root_dist > (suffix_links + max(1, prefix_links)) * edge_radius,
                "route_too_short_for_refinement",
            )
        begin = time.perf_counter()
        if table is None or captured_bound is not None:
            table = np.full((ticks, len(cells), allowed.shape[0]), INF, dtype=np.int64)
        else:
            table.fill(INF)
        count = 0
        suffix_catalog: defaultdict[int, list[tuple[tuple[int, int, int, object], ...]]] = defaultdict(list)
        for sequence in sequences(suffix_links, destination):
            count += 1
            src, _, j, _ = sequence[0]
            seed_headings = np.flatnonzero(allowed[:, j])
            suffix_catalog[src].append(sequence)
            elapsed = 0
            arrays: list[tuple[int, list[frozenset[RowKey] | None]]] = []
            suffix_cost = 0
            for source, end, edge_j, _edge in sequence:
                series = claim_series(source, end)
                _require(series is not None, "missing_suffix_series")
                assert series is not None
                arrays.append((elapsed, series))
                elapsed += int(durations[source, edge_j])
                suffix_cost += int(costs[source, edge_j])
            if elapsed >= ticks:
                continue
            values = np.empty(ticks - elapsed, dtype=np.int64)
            for tick in range(ticks - elapsed):
                s_hover = sink_rows[tick + elapsed]
                if s_hover is None:
                    values[tick] = INF
                    continue
                row_union: set[RowKey] = set(s_hover)
                blocked_tick = False
                for offset, series in arrays:
                    edge_rows = series[tick + offset]
                    if edge_rows is None:
                        blocked_tick = True
                        break
                    row_union.update(edge_rows)
                values[tick] = INF if blocked_tick else suffix_cost + sum(units[r] for r in row_union)
            for heading in seed_headings:
                current = table[: len(values), src, heading]
                np.minimum(current, values, out=current)
        propagate(table, targets, durations, costs, headings, allowed)

        if retain_bound and suffix_links == 1 and captured_bound is None:
            first_step_table: dict[int, np.ndarray] = {}
            for _, origin_cell, _ in graph.origins:
                src_idx = cell_ids[origin_cell]
                if src_idx in first_step_table:
                    continue
                arr = np.full(ticks, INF, dtype=np.int64)
                for j_idx, tgt in enumerate(targets[src_idx]):
                    if tgt < 0:
                        continue
                    first_parts = graph.parts(origin_cell, cells[int(tgt)], True, False)
                    if first_parts is None:
                        continue
                    first_ds = tuple(p.duration for p in first_parts)
                    first_ref = next(ref for ref in outgoing[src_idx] if ref.target == int(tgt))
                    _require(
                        first_ds == first_ref.durations
                        and tuple(p.length for p in first_parts) == first_ref.lengths,
                        "first_step_part_geometry_mismatch",
                    )
                    dur = int(durations[src_idx, j_idx])
                    if dur >= ticks:
                        continue
                    dest_vals = table[dur:, int(tgt), int(headings[j_idx])]
                    cand = np.where(dest_vals >= INF, INF, int(costs[src_idx, j_idx]) + dest_vals)
                    if forbidden_rows and (
                        custom_rows or any(shape_watch(p.shape)[0] for p in first_parts)
                    ):
                        for tick in range(ticks - dur):
                            if cand[tick] >= INF:
                                continue
                            if tick % 256 == 0:
                                _check_deadline(deadline)
                            rows_t, end_stamp = timed_edge_rows(first_parts, first_ds, base_tick + tick)
                            _require(end_stamp == base_tick + tick + dur, "first_step_clock_drift")
                            if rows_t is None:
                                cand[tick] = INF
                    np.minimum(arr[: ticks - dur], cand, out=arr[: ticks - dur])
                first_step_table[src_idx] = arr
            captured_bound = SuffixTableBound(
                table=table,
                first_step_table=first_step_table,
                sink_units=sink_units,
                suffix_keys=frozenset(suffix_keys_acc),
                sink_keys=frozenset(sink_keys_acc),
                units=units,
                lane_fold_m=lane_fold_m,
                cell_ids=cell_ids,
                target_cell=target_cell,
                base_tick=base_tick,
                ticks=ticks,
                last_departure=last_departure,
                n_headings=int(allowed.shape[0]),
                quantum=quantum,
                coeff_pos=coeff_pos,
                coeff_neg=coeff_neg,
                reference=float(graph.reference),
                max_length=float(graph.max_length),
                rounding_guard=rounding_guard,
                table_states=table_states,
            )

        stage_suffix_keys = frozenset(suffix_keys_acc)

        @lru_cache(None)
        def prefix_rows(source: int, edge: int, target: int, tick: int, first: bool) -> frozenset[RowKey] | None:
            """Price exact source-role volumes outside every row the active stage's suffix could charge, or None if forbidden."""
            parts = graph.parts(cells[source], cells[target], first, False)
            if parts is None:
                return None
            ds = tuple(p.duration for p in parts)
            reference = next(ref for ref in outgoing[source] if ref.target == target)
            _require(
                ds == reference.durations and tuple(p.length for p in parts) == reference.lengths,
                "prefix_part_geometry_mismatch",
            )
            clock = base_tick + tick
            rows, end_stamp = timed_edge_rows(parts, ds, clock)
            _require(end_stamp == clock + int(durations[source, edge]), "prefix_clock_drift")
            if rows is None:
                return None
            return frozenset(rows - stage_suffix_keys)

        def best_prefix(
            source: int,
            tick: int,
            heading: int | None,
            remaining: int,
            charged: frozenset[RowKey],
            physical: int,
            best: int,
            path: tuple[int, ...],
        ) -> tuple[int, tuple[tuple[int, ...], int, int, frozenset[RowKey]] | None]:
            """
            Search initial cruise links with branch-and-bound against the reverse suffix table.

            Parameters
            ------------
            - source (int): current DP cell index.
            - tick (int): 0-based clock offset from base_tick at source.
            - heading (int | None): incoming 0-based turn-class index, or None at takeoff root.
            - remaining (int): remaining prefix links to expand (>= 1).
            - charged (frozenset[RowKey]): non-suffix positive rows accumulated along this prefix.
            - physical (int): quantized physical air cost accumulated along this prefix.
            - best (int): active branch-and-bound upper cutoff in integer units.
            - path (tuple[int, ...]): DP cell indices visited from the takeoff root through source.

            Return
            --------
            - output (tuple[int, tuple | None]): tightest quantized root cost and winning prefix tuple.
            """
            selected = None
            for j, target in enumerate(targets[source]):
                if target < 0 or (heading is not None and not allowed[heading, j]):
                    continue
                nt = int(tick + durations[source, j])
                if nt >= ticks:
                    continue
                rem_cost = int(table[nt, target, headings[j]])
                if rem_cost >= INF:
                    continue
                spent = int(costs[source, j]) + physical
                lower = spent + rem_cost
                if lower >= best:
                    continue
                parts = graph.parts(cells[source], cells[target], heading is None, False)
                if parts is None:
                    continue
                paid = charged
                if prefix_links:
                    p_rows = prefix_rows(source, j, target, tick, heading is None)
                    if p_rows is None:
                        continue
                    paid = charged.union(p_rows)
                optimistic = lower + sum(units[r] for r in paid)
                if optimistic >= best:
                    continue
                next_path = (*path, int(target))
                if remaining == 1:
                    selected = (next_path, nt, int(headings[j]), paid)
                    best = optimistic
                else:
                    value, found = best_prefix(
                        int(target), nt, int(headings[j]), remaining - 1, paid, spent, best, next_path,
                    )
                    if found is not None:
                        best, selected = value, found
            return best, selected

        best_total = INF
        root_floor = math.inf
        root: tuple[int, int | None] | None = None
        legal_roots = 0
        winning_first: tuple[tuple[int, ...], int, int, frozenset[RowKey]] | None = None
        for departure in range(fg.base_step, last_departure + 1):
            _check_deadline(deadline)
            ground_steps = (departure - fg.base_step) * 4
            origin_rows = graph.rows(graph.endpoint(True, departure * 4.0))
            _require(
                all(row.kind == "term" for row in origin_rows) and origin_rows.isdisjoint(positive_keys),
                "priced_origin_terminal_row",
            )
            if not origin_rows.isdisjoint(forbidden_rows):
                continue
            for lane, cell, lane_steps in graph.origins:
                start_clock = (departure + fg.takeoff_steps[0] + lane_steps) * 4
                correction = int(
                    (
                        ground_weight_frac * ground_steps
                        + contribution * (endpoint_lengths[lane] - Fraction(graph.reference))
                    )
                    // scale
                )
                source = cell_ids[cell]
                best, first_sel = best_prefix(
                    source,
                    start_clock - base_tick,
                    None,
                    max(1, prefix_links),
                    frozenset(),
                    0,
                    best_total - correction,
                    (source,),
                )
                if first_sel is None:
                    continue
                legal_roots += 1
                lattice_floor = int(best) + correction
                _require(abs(lattice_floor) < 2**52, "lattice_floor_overflow")
                floor = math.nextafter(lattice_floor * quantum - rounding_guard, -math.inf)
                if floor < root_floor:
                    root_floor, root = floor, (departure, lane)
                    winning_first = first_sel
                    best_total = lattice_floor

        total_floor = min(late_floor, root_floor)
        _require(math.isfinite(total_floor) or total_floor == math.inf, "nonfinite_total_floor")
        if total_floor == math.inf:
            upper = -math.inf
        elif math.isfinite(margin):
            upper = math.nextafter(margin - total_floor, math.inf)
        else:
            upper = math.inf
        record: dict[str, object] = dict(
            flight=flight,
            suffix_links=suffix_links,
            prefix_links=prefix_links,
            suffixes=count,
            priced_cost_floor=total_floor,
            root_floor=root_floor,
            best_relaxed_root=root,
            root_incumbents=legal_roots,
            upper_gain=upper,
            elapsed_s=time.perf_counter() - begin,
        )
        if winning_first is None or root is None:
            _check_deadline(deadline)
            yield record, None, captured_bound
            continue

        prefix_nodes, tick, heading, prefix_paid = winning_first
        node = prefix_nodes[-1]
        path = [cells[i] for i in prefix_nodes]
        witness_charged: set[RowKey] = set()
        while True:
            _check_deadline(deadline)
            value = int(table[tick, node, heading])
            ties = []
            for j, target in enumerate(targets[node]):
                next_tick = int(tick + durations[node, j])
                if target < 0 or not allowed[heading, j] or next_tick >= ticks:
                    continue
                if int(table[next_tick, target, headings[j]]) + int(costs[node, j]) == value:
                    tie_parts = graph.parts(cells[node], cells[int(target)], False, target == destination)
                    open_wall = tie_parts is not None
                    hits_forbidden = False
                    if open_wall and forbidden_rows:
                        assert tie_parts is not None
                        tie_rows, _ = timed_edge_rows(
                            tie_parts, tuple(p.duration for p in tie_parts), base_tick + tick,
                        )
                        hits_forbidden = tie_rows is None
                    ties.append((not open_wall, hits_forbidden, int(target), next_tick, int(headings[j])))
            if ties:
                _blocked, _forb, node, tick, heading = min(ties)
                path.append(cells[node])
                continue
            found = False
            for sequence in suffix_catalog[node]:
                if not allowed[heading, sequence[0][2]]:
                    continue
                total_ticks = sum(int(durations[source, j]) for source, _, j, _ in sequence)
                if tick + total_ticks >= ticks:
                    continue
                s_hover = sink_rows[tick + total_ticks]
                if s_hover is None:
                    continue
                elapsed = 0
                charged: set[RowKey] = set(s_hover)
                air_cost = 0
                blocked_seq = False
                for source, end, j, _edge in sequence:
                    series = claim_series(source, end)
                    _require(series is not None, "missing_witness_series")
                    assert series is not None
                    edge_rows = series[tick + elapsed]
                    if edge_rows is None:
                        blocked_seq = True
                        break
                    charged.update(edge_rows)
                    elapsed += int(durations[source, j])
                    air_cost += int(costs[source, j])
                if blocked_seq or tick + elapsed >= ticks:
                    continue
                if air_cost + sum(units[r] for r in charged) == value:
                    path.extend(cells[end] for _, end, _, _ in sequence)
                    tick += elapsed
                    witness_charged = charged
                    found = True
                    break
            _require(found, "witness_reconstruction_failed")
            break

        candidate = Route(flight, root[0], 0, root[1], None, tuple(path), 0.0)
        route = graph.canonical_route(candidate, model)
        endpoint_forbidden_hit = False
        if route is not None:
            if not route.claims.isdisjoint(forbidden_rows):
                endpoint_forbidden_hit = not _endpoint_row_union(graph, candidate).isdisjoint(forbidden_rows)
                route = None
        elif forbidden_rows:
            endpoint_forbidden_hit = not _endpoint_row_union(graph, candidate).isdisjoint(forbidden_rows)
        record["endpoint_forbidden_hit"] = endpoint_forbidden_hit
        if route is not None:
            retained = set(witness_charged)
            _require(retained.isdisjoint(prefix_paid), "prefix_suffix_row_overlap")
            retained.update(prefix_paid)
            _require(retained.issubset(route.claims), "retained_rows_outside_canonical_claims")
            omitted = sorted(
                ((prices.get(row, 0.0), row) for row in route.claims - retained if prices.get(row, 0.0) > 0.0),
                reverse=True,
            )
            claims_cost = math.fsum(prices.get(row, 0.0) for row in route.claims)
            route_cost = route.physical_cost + claims_cost
            _require(total_floor <= route_cost + 1e-8, "canonical_cost_below_floor")
            gain = margin - route_cost if math.isfinite(margin) else math.inf
            if math.isfinite(margin):
                _require(gain <= upper + 1e-8, "canonical_gain_exceeds_bound")
            _require(graph.intent(route).volumes[-1].t_start == tick + base_tick, "arrival_clock_mismatch")
            record.update(
                omitted_rows=omitted,
                canonical_cost=route_cost,
                canonical_gain=gain,
                canonical_physical=route.physical_cost,
                canonical_claim_cost=claims_cost,
            )
        _check_deadline(deadline)
        yield record, route, captured_bound


def build_suffix_table_bound(
    graph: ZetaGraph,
    prices: Mapping[RowKey, float],
    model: CostModel,
    margin: float,
    forbidden_rows: AbstractSet[RowKey] = frozenset(),
    *,
    deadline: float | None = None,
    max_table_states: int = DEFAULT_MAX_TABLE_STATES,
) -> SuffixTableBound | None:
    """
    Build the 1-leg Endpoint DP SuffixTableBound standalone for direct unit-test and diagnostic use.

    Parameters
    ------------
    - graph (ZetaGraph): flight graph and exact reservation/timing authority.
    - prices (Mapping[RowKey, float]): full frozen dual vector.
    - model (CostModel): physical cost weights.
    - margin (float): target or incumbent cost cutoff, or math.inf when unbounded.
    - forbidden_rows (AbstractSet[RowKey]): hard-excluded capacity rows.
    - deadline (float | None): optional monotonic cutoff.
    - max_table_states (int): dense table state ceiling.

    Return
    --------
    - output (SuffixTableBound | None): prepared suffix bound, or None if an eligibility guard declines.
    """
    gen = _certificates_with_handoff(
        graph,
        prices,
        model,
        margin,
        forbidden_rows,
        (1,),
        deadline=deadline,
        max_table_states=max_table_states,
        prefix_schedule=(0,),
    )
    try:
        with closing(gen):
            next(gen)
            _record, _route, bound = next(gen)
            return bound
    except (_DeclineEndpointDP, TimeoutError):
        return None


def run_endpoint_dp_check(
    graph: ZetaGraph,
    exact_prices: Mapping[RowKey, float],
    settings: SearchSettings,
    forbidden_rows: AbstractSet[RowKey] = frozenset(),
    known_routes: AbstractSet[Route] = frozenset(),
    *,
    incumbent_cost: float = math.inf,
    deadline: float | None = None,
) -> EndpointDPOutcome:
    """
    Execute the 1-leg (and adaptive 2-end) Endpoint DP check and return its route, bound, and 1-leg table.

    Parameters
    ------------
    - graph (ZetaGraph): active flight graph suspended at the expansion checkpoint.
    - exact_prices (Mapping[RowKey, float]): full un-snapped frozen dual vector.
    - settings (SearchSettings): physical cost weights, target_cost, epsilon, and gain_stop.
    - forbidden_rows (AbstractSet[RowKey]): hard-excluded reservations.
    - known_routes (AbstractSet[Route]): canonical routes already in the master pool.
    - incumbent_cost (float): best full-price feasible route cost found so far, or math.inf.
    - deadline (float | None): monotonic cutoff shared with Zeta*.

    Return
    --------
    - output (EndpointDPOutcome): witness route, exact-price cost floor, and 1-leg SuffixTableBound.
    """
    started = time.perf_counter()
    if deadline is not None and (not math.isfinite(deadline) or started >= deadline):
        return EndpointDPOutcome(
            None, -math.inf, math.inf, None, 0, time.perf_counter() - started, declined_reason="deadline",
        )

    opt = graph.options
    early_return = opt.early_return and settings.target_cost is not None
    margin = float(settings.target_cost) if early_return else float(incumbent_cost)
    tol = min(1e-7, settings.epsilon * 0.1)
    model = settings.model
    total_states = 0
    two_end_used = False
    captured_bound: SuffixTableBound | None = None
    best_route: Route | None = None
    best_floor = -math.inf
    best_upper = math.inf

    def _upper_from_floor(floor_val: float) -> float:
        """Compute reduced-cost upper bound relative to target_cost when present."""
        if floor_val == math.inf:
            return -math.inf
        if settings.target_cost is not None and math.isfinite(floor_val):
            return math.nextafter(float(settings.target_cost) - floor_val, math.inf)
        return math.inf

    try:
        edge_radius = opt.connection_radius_m + 1e-7
        deep_supported = (
            bool(graph.origins)
            and len(graph.destinations) == 1
            and min(
                math.dist(graph.point(cell), graph.point(graph.destinations[0][1]))
                for _, cell, _ in graph.origins
            )
            > 4.0 * edge_radius
        )
        depths = (1, 2) if deep_supported else (1,)
        prefixes = (0, 2) if deep_supported else (0,)

        gen = _certificates_with_handoff(
            graph,
            exact_prices,
            model,
            margin,
            forbidden_rows,
            depths,
            deadline=deadline,
            max_table_states=opt.endpoint_dp_max_states,
            prefix_schedule=prefixes,
            retain_bound=opt.endpoint_dp_table_handoff,
        )
        with closing(gen) as series:
            setup, _, _ = next(series)
            stage_states = int(setup["table_states"])  # type: ignore[arg-type]
            first, first_route, captured_bound = next(series)
            total_states += stage_states
            best_route = first_route
            best_floor = float(first["priced_cost_floor"])  # type: ignore[arg-type]
            best_upper = _upper_from_floor(best_floor)

            first_cost = float(first.get("canonical_cost", math.inf))  # type: ignore[arg-type]
            first_gain = (
                float(settings.target_cost) - first_cost
                if settings.target_cost is not None and math.isfinite(first_cost)
                else -math.inf
            )
            first_claim_cost = float(first.get("canonical_claim_cost", math.inf))  # type: ignore[arg-type]
            first_improves = (
                settings.target_cost is not None
                and first_route is not None
                and first_route not in known_routes
                and first_gain > settings.epsilon
                and settings.accepts(first_route.physical_cost, first_claim_cost)
            )
            effective_stop = max(settings.epsilon, settings.gain_stop)
            endpoint_forbidden_hit = bool(first.get("endpoint_forbidden_hit", False))
            should_escalate = False
            if deep_supported and best_floor < math.inf:
                if early_return or settings.target_cost is not None:
                    if not first_improves and best_upper >= effective_stop:
                        if endpoint_forbidden_hit:
                            should_escalate = True
                        elif first_route is not None:
                            supporting = _endpoint_row_union(graph, first_route)
                            omitted = first.get("omitted_rows", ())
                            recoverable = math.fsum(
                                p for p, row in omitted  # type: ignore[misc]
                                if row in supporting
                            )
                            should_escalate = recoverable >= best_upper - effective_stop
                else:
                    active_best = min(float(incumbent_cost), first_cost)
                    if not (math.isfinite(active_best) and best_floor >= active_best - tol):
                        if endpoint_forbidden_hit:
                            should_escalate = True
                        elif first_route is not None and exact_prices:
                            supporting = _endpoint_row_union(graph, first_route)
                            omitted = first.get("omitted_rows", ())
                            recoverable = math.fsum(
                                p for p, row in omitted  # type: ignore[misc]
                                if row in supporting
                            )
                            should_escalate = recoverable >= (active_best - best_floor) - tol

            if should_escalate:
                try:
                    second, refined_route, _ = next(series)
                    two_end_used = True
                    total_states += stage_states
                    second_floor = float(second["priced_cost_floor"])  # type: ignore[arg-type]
                    if second_floor >= best_floor:
                        best_floor = second_floor
                        best_upper = _upper_from_floor(best_floor)
                    if refined_route is not None:
                        refined_cost = float(second.get("canonical_cost", math.inf))  # type: ignore[arg-type]
                        if settings.target_cost is not None:
                            refined_gain = float(settings.target_cost) - refined_cost
                            refined_claim_cost = float(second.get("canonical_claim_cost", math.inf))  # type: ignore[arg-type]
                            refined_improves = (
                                refined_route not in known_routes
                                and refined_gain > settings.epsilon
                                and settings.accepts(refined_route.physical_cost, refined_claim_cost)
                            )
                            if (
                                best_route is None
                                or (refined_improves and not first_improves)
                                or (refined_improves == first_improves and refined_gain > first_gain)
                            ):
                                best_route = refined_route
                        elif best_route is None or refined_cost < first_cost:
                            best_route = refined_route
                except (_DeclineEndpointDP, TimeoutError):
                    pass
    except (_DeclineEndpointDP, TimeoutError) as exc:
        return EndpointDPOutcome(
            best_route,
            best_floor,
            best_upper,
            captured_bound,
            total_states,
            time.perf_counter() - started,
            two_end_used=two_end_used,
            declined_reason=str(exc) or type(exc).__name__,
        )

    return EndpointDPOutcome(
        best_route,
        best_floor,
        best_upper,
        captured_bound,
        total_states,
        time.perf_counter() - started,
        two_end_used=two_end_used,
    )
