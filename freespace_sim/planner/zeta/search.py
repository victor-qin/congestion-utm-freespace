"""Experimental exact any-angle pricing over a declared finite waypoint graph.

The master still receives ordinary coefficient-one hex/time and terminal claims.
Optional exact history pruning and speed-feasible arrival snapping retain certificates
over the configured finite route and timing choices.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
import heapq
import itertools
import math
import operator
import time
from typing import AbstractSet

from ...config import SimConfig
from ...conflict import volumes_conflict
from ...geometry import BoxSpec, CylinderSpec
from ...types import OperationalIntent
from ...volumes import (
    Volume4D, column_dwell_s, corridor_segment_volume, enroute_reference_m,
    exit_radius, hover_reservation, segment_overlaps_column, terminal_radius,
)
from .. import hexgrid as hg
from ..reservation_windows import terminal_claim_steps
from ..route_domain import FlightGraph, RowIndex, RowKey
from ..route_cost import CostModel, evaluate_cost, level_altitude_s
from .model import SearchSettings
from ..route_geometry import _fold_leg_s, _terminal_fold_leg_s
from .model import Route
from .geometry import anyangle_to_intent, reservation_claims, volume_claims
from .history import PriceHistory
from .priority import ClosestFirstQueue
from .history_guard import HistoryGuard
from .price_floor import (
    prepare_price_floor, price_floor, snap_certificate, snap_prices, snapped_lower_bound,
)
from .multi_route import (
    SpatiallyDistinctPool, multi_route_pool_eligible, multi_route_snapped_cutoff,
)
from .timing import edge_end_times
from ..turn_rule import path_turns_valid
from .turns import TurnClasses

Cell = tuple[int, int]
Point = tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class ZetaOptions:
    """Finite connection choices and explicit, non-certifying compute caps.

    Attributes
    ------------
    - connection_mode (str): ``full`` radius graph, ``hex12`` nearest twelve links,
      ``hex12_long`` with twelve additional links of length sqrt(7) pitches, or
      ``primitive`` retaining only coprime axial offsets ``gcd(|q|, |r|) == 1`` within
      ``connection_radius_m`` (unique angles without collinear multiples).
    - connection_radius_m (float): Euclidean limit applied to every connection mode.
    - seed_validation_radius_m (float | None): optional full-graph radius used only
      to validate explicitly supplied initial columns; does not widen search or its certificate.
    - merge_equivalent_histories (bool): merge guarded equal-price future states across
      segment-length orders, including their numerical uncertainty in pricing bounds.
    - forward_cruise (bool): require more than 1e-8 m progress along the fixed
      origin-to-destination XY direction on every cruise waypoint link.
    - lattice_distance_bound (bool): strengthen remaining distance on supported
      twelve-direction step sets, with conservative numerical and endpoint guards.
    - hub_distance (bool): use guarded reverse-Dijkstra distances on the flight corridor
      wherever the lattice-distance proof applies (default True).
    - arrival_pruning (str): "off", "eager", or "lazy". Eager and lazy use arrival
      prices only to prune and certify the compact best-first search, preserving its
      distance order. Lazy activates after arrival_pruning_after expansions.
    - arrival_pruning_after (int): expansion threshold for in-place lazy activation.
    - queue_destination_check (bool): in compact best-first search, check a newly queued
      destination upon insertion (returning the first acceptable new route in early-return
      pricing, or recording/tightening the incumbent cutoff when target_cost is None).
    - seed_ladder_steps (int): maximum delayed-departure steps scanned along cached static
      lane-pair shortest paths during seed setup when base-departure seeds are blocked or
      suboptimal (0 disables delayed seed scanning).
    - endpoint_dp_check (bool): in compact best-first search, run the reverse
      integer-clock Endpoint DP check (1-leg with adaptive 2-end escalation) after
      endpoint_dp_after expansions.
    - endpoint_dp_after (int): expansion threshold before running the Endpoint DP check.
    - endpoint_dp_table_handoff (bool): retain the 1-leg Endpoint DP suffix table to prune
      and re-order Zeta*'s remaining live queue and deferred scans upon fallback.
    - endpoint_dp_max_states (int): maximum [tick, hex, heading] states per Endpoint DP stage.
    - merge_shorter_histories (bool): retain guarded equal-price prefixes no longer
      in either accumulated length, with the same whole-route numerical allowance.
    - traversal (str): ``best_first`` (default, recommended for column-generation pricing)
      expands the closest destination among labels and deferred legs within 0.001 objective
      points of the best completion bound. Opt-in ``forward_dp``
      uses a waypoint sweep requiring the compiled backend and forward-only twelve-link graph.
    - native_state_index (bool): intern exact continuation keys in native numeric tables;
      available to every connection mode and traversal using the compiled loop.
    - turn_below_90 (bool): require every interior cruise waypoint to deflect strictly less
      than 90 degrees (exact positive axial dot product). The first cruise link, climb,
      descent and endpoint lanes are unconstrained; labels carry an incoming heading class.
    - price_snap (bool): search with positive prices below the improvement epsilon and all
      negative prices withheld; reported routes, reduced costs and certificates use the full
      prices, and a completed search the full prices cannot decide reports ``snap_uncertainty``.
    - target_cutoff (bool): in early-return pricing, also discard prefixes whose floor
      reaches the pricing target, not only the incumbent. Such prefixes cannot yield an
      improving column; exhausting the rest certifies ``no_improvement`` at the target
      rather than proving the incumbent optimal.
    """

    connection_radius_m: float = 480.0
    max_expansions: int | None = 250_000
    max_labels: int | None = 250_000
    merge_identical_states: bool = True
    backend: str = "reference"
    lazy_successors: bool = False
    expire_history: bool = False
    history_dominance: bool = False
    arrival_snap_s: float = 0.0
    speed_fraction: float = 0.05
    compiled_search: bool = True
    timed_cache_bytes: int = 16 * 1024 * 1024
    early_return: bool = False
    compiled_loop: bool = False
    completion_bounds: tuple[str, ...] = ()
    leg_cache: bool = False
    persistent_timing_cache: bool = False
    strong_history_dominance: bool = False
    compiled_history: bool = False
    history_group_skips: bool = False
    route_coverage_cache: bool = False
    compiled_route_coverage: bool = False
    connection_mode: str = "full"
    seed_validation_radius_m: float | None = None
    merge_equivalent_histories: bool = False
    forward_cruise: bool = False
    lattice_distance_bound: bool = False
    merge_shorter_histories: bool = False
    traversal: str = "best_first"
    native_state_index: bool = False
    turn_below_90: bool = False
    price_snap: bool = False
    target_cutoff: bool = False
    hub_distance: bool = True
    arrival_pruning: str = "off"
    arrival_pruning_after: int = 128
    queue_destination_check: bool = False
    seed_ladder_steps: int = 0
    endpoint_dp_check: bool = False
    endpoint_dp_after: int = 2_000
    endpoint_dp_table_handoff: bool = True
    endpoint_dp_max_states: int = 64_000_000

    @property
    def requested_bounds(self) -> tuple[str, ...]:
        """Include the arrival proof when requested solely for pruning."""
        return ("arrival",) if self.arrival_pruning != "off" else self.completion_bounds

    def __post_init__(self) -> None:
        """Reject nonfinite geometry and invalid enabled compute limits."""
        if not math.isfinite(self.connection_radius_m) or self.connection_radius_m <= 0:
            raise ValueError("connection radius must be finite and positive")
        if self.seed_validation_radius_m is not None and (
            not math.isfinite(self.seed_validation_radius_m)
            or self.seed_validation_radius_m < self.connection_radius_m
        ):
            raise ValueError("seed_validation_radius_m must be finite and at least connection_radius_m")
        if self.connection_mode not in ("full", "hex12", "hex12_long", "primitive"):
            raise ValueError("connection_mode must be 'full', 'hex12', 'hex12_long' or 'primitive'")
        for name in ("max_expansions", "max_labels"):
            value = getattr(self, name)
            if value is not None and operator.index(value) <= 0:
                raise ValueError(f"{name} must be a positive integer or None")
        if not math.isfinite(self.arrival_snap_s) or self.arrival_snap_s < 0:
            raise ValueError("arrival_snap_s must be finite and nonnegative")
        if not math.isfinite(self.speed_fraction) or not 0 <= self.speed_fraction < 1:
            raise ValueError("speed_fraction must be finite and in [0, 1)")
        if self.backend not in ("reference", "compiled"):
            raise ValueError("backend must be 'reference' or 'compiled'")
        if self.traversal not in ("best_first", "forward_dp"):
            raise ValueError("traversal must be 'best_first' or 'forward_dp'")
        if self.traversal == "forward_dp" and (
            self.backend != "compiled" or not self.forward_cruise
            or self.connection_mode != "hex12"
        ):
            raise ValueError("forward_dp requires compiled backend, forward_cruise and hex12")
        if self.compiled_loop and self.backend != "compiled":
            raise ValueError("compiled_loop requires backend='compiled'")
        if self.strong_history_dominance and not self.history_dominance:
            raise ValueError("strong_history_dominance requires history_dominance=True")
        if self.history_group_skips and not self.strong_history_dominance:
            raise ValueError("history_group_skips requires strong_history_dominance=True")
        if self.merge_equivalent_histories and not self.strong_history_dominance:
            raise ValueError("merge_equivalent_histories requires strong_history_dominance=True")
        if self.merge_shorter_histories and not self.strong_history_dominance:
            raise ValueError("merge_shorter_histories requires strong_history_dominance=True")
        if self.compiled_history and not self.compiled_loop:
            raise ValueError("compiled_history requires compiled_loop=True")
        if self.native_state_index and not self.compiled_loop:
            raise ValueError("native_state_index requires compiled_loop=True")
        if self.compiled_route_coverage and not (self.compiled_loop and self.route_coverage_cache):
            raise ValueError("compiled_route_coverage requires compiled_loop=True and route_coverage_cache=True")
        if operator.index(self.timed_cache_bytes) < 0:
            raise ValueError("timed_cache_bytes must be a nonnegative integer")
        choices = tuple(self.completion_bounds)
        if (len(set(choices)) != len(choices)
                or any(name not in {"arrival", "resource", "selected", "crossing"} for name in choices)):
            raise ValueError("completion_bounds must contain distinct supported bound names")
        if self.arrival_pruning not in ("off", "eager", "lazy"):
            raise ValueError("arrival_pruning must be 'off', 'eager' or 'lazy'")
        if self.arrival_pruning != "off" and (
            self.backend != "compiled" or self.traversal != "best_first"
            or choices not in ((), ("arrival",))
        ):
            raise ValueError("arrival_pruning requires compiled best_first with only the arrival bound")
        if operator.index(self.arrival_pruning_after) < 0:
            raise ValueError("arrival_pruning_after must be nonnegative")
        for flag_name in ("queue_destination_check", "endpoint_dp_check", "endpoint_dp_table_handoff"):
            if not isinstance(getattr(self, flag_name), bool):
                raise TypeError(f"{flag_name} must be a boolean")
        if self.queue_destination_check and (self.backend != "compiled" or self.traversal != "best_first"):
            raise ValueError("queue_destination_check requires compiled best_first")
        if self.endpoint_dp_check and (self.backend != "compiled" or self.traversal != "best_first"):
            raise ValueError("endpoint_dp_check requires compiled best_first")
        if self.arrival_pruning != "off" and self.endpoint_dp_check and self.endpoint_dp_table_handoff:
            raise ValueError(
                "arrival_pruning cannot be combined with endpoint_dp_table_handoff; "
                "use arrival_pruning='off' or completion_bounds=('arrival',)"
            )
        if isinstance(self.seed_ladder_steps, bool) or operator.index(self.seed_ladder_steps) < 0:
            raise ValueError("seed_ladder_steps must be a nonnegative integer")
        if isinstance(self.endpoint_dp_after, bool) or operator.index(self.endpoint_dp_after) < 0:
            raise ValueError("endpoint_dp_after must be a nonnegative integer")
        if isinstance(self.endpoint_dp_max_states, bool) or operator.index(self.endpoint_dp_max_states) <= 0:
            raise ValueError("endpoint_dp_max_states must be a positive integer")
        object.__setattr__(self, "completion_bounds", choices)


@dataclass(frozen=True, slots=True)
class SearchResult:
    """A feasible route, its priced cost and a conservative minimization lower bound.

    With a target cost, ``complete`` can mean ``no_improvement`` at that target;
    without a target, only exhaustion or a valid optimality bound completes search.

    Attributes
    ------------
    - route (Route | None): canonical feasible route, if one was found.
    - priced_cost (float): physical cost plus signed prices over the union of claims.
    - lower_bound (float): conservative bound over all unprocessed states and seeds.
    - raw_lower_bound (float): pre-merge-error floor for numerical adapter diagnostics.
    - equivalent_histories_merged (int): guarded equal-price histories represented by another prefix.
    - merge_error_bound (float): whole-route numerical allowance included in lower_bound.
    - shorter_histories_merged (int): subset of guarded merges comparing both lengths.
    - turn_rejected (int): declared successors skipped by the turn rule before any geometry.
    - waypoint_states, heading_states (int): distinct waypoints and waypoint/heading pairs
      among enqueued labels; equal without the turn rule.
    - snapped_rows (int): rows withheld by price_snap; zero leaves the search unchanged.
    - snapped_positive_mass, snapped_negative_mass (float): withheld positive and negative
      price totals; the negative total is already subtracted from the lower bounds.
    - queued_destination_checks (int): full destination validations during insertion.
    - queued_destination_check_s (float): elapsed seconds in those validations.
    - endpoint_dp_checks (int): Endpoint DP checkpoints invoked during search.
    - endpoint_dp_stops (int): searches settled immediately by the Endpoint DP certificate.
    - endpoint_dp_handoffs (int): 1-leg SuffixTableBound handoffs wired into Zeta* on fallback.
    - endpoint_dp_s (float): elapsed seconds spent inside the Endpoint DP check (also included
      in cumulative ``bound_build_s``, just as ``bound_table_states`` includes Endpoint DP states).
    - extra_routes (tuple[Route, ...]): additional spatially distinct improving routes when
      ``settings.max_routes > 1``.
    """

    route: Route | None
    priced_cost: float
    lower_bound: float
    complete: bool
    reason: str
    expanded: int
    generated: int
    wall_s: float
    edge_evaluations: int = 0
    successor_pops: int = 0
    history_pruned: int = 0
    history_expired_rows: int = 0
    history_comparisons: int = 0
    bound_build_s: float = 0.0
    bound_table_states: int = 0
    bound_lookups: int = 0
    bound_pruned: int = 0
    timed_cache_hits: int = 0
    timed_cache_misses: int = 0
    timed_cache_peak_bytes: int = 0
    shared_leg_cache_hits: int = 0
    shared_leg_cache_misses: int = 0
    shared_footprint_cache_hits: int = 0
    shared_footprint_cache_misses: int = 0
    persistent_timing_cache_hits: int = 0
    persistent_timing_cache_misses: int = 0
    strong_history_pruned: int = 0
    history_group_reject_skips: int = 0
    history_group_replace_skips: int = 0
    route_coverage_hits: int = 0
    route_coverage_misses: int = 0
    equivalent_histories_merged: int = 0
    merge_error_bound: float = 0.0
    lattice_bound_calls: int = 0
    shorter_histories_merged: int = 0
    topology_setup_s: float = 0.0
    incumbent_setup_s: float = 0.0
    dp_waypoints: int = 0
    dp_peak_pending: int = 0
    raw_lower_bound: float = -math.inf
    turn_rejected: int = 0
    waypoint_states: int = 0
    heading_states: int = 0
    snapped_rows: int = 0
    snapped_positive_mass: float = 0.0
    snapped_negative_mass: float = 0.0
    queued_destination_checks: int = 0
    queued_destination_check_s: float = 0.0
    endpoint_dp_checks: int = 0
    endpoint_dp_stops: int = 0
    endpoint_dp_handoffs: int = 0
    endpoint_dp_s: float = 0.0
    extra_routes: tuple[Route, ...] = ()


@dataclass(frozen=True, slots=True)
class _Part:
    """One builder-identical static sub-box and its exact duration increment."""

    shape: BoxSpec
    duration: float
    length: float
    terminal_id: object


@dataclass(frozen=True, slots=True)
class _Label:
    """A physical prefix, live priced reservations and an exact retired charge."""

    path: tuple[Cell, ...]
    departure: int
    origin_lane: int | None
    dest_lane: int | None
    goal: Cell
    stamp: float
    length: float
    paid: frozenset[RowKey]
    positive_paid: float
    ground_cost: float
    fold_m: float | None
    terminal: bool = False
    segment_lengths: tuple[float, ...] = ()
    canonical_length: float = 0.0
    retired_charge: int = 0
    history_id: int = -1
    priced_floor: float = -math.inf
    level: int = 0


@dataclass(frozen=True, slots=True)
class _Scan:
    """Unexamined successors whose smallest completion bound remains on the heap."""

    label: _Label
    targets: tuple[tuple[float, Cell], ...]
    index: int = 0


class ZetaGraph:
    """A flight's finite candidate waypoints, geometry caches and shared claim authority.

    Waypoints are the existing flight corridor's hex centres. Connections may join
    any two in the configured connection set and radius. New long connections cannot cut through
    an own-terminal exit disk; adjacent connections retain their existing choices.
    Walks are bounded by the existing lateral distance budget; forward-only cruise
    additionally excludes waypoint revisits and nonpositive projected progress.
    """

    def __init__(
        self, fg: FlightGraph, cfg: SimConfig, row_index: RowIndex,
        options: ZetaOptions = ZetaOptions(),
        *, endpoint_validator: Callable[[OperationalIntent], bool] | None = None,
        active_levels: tuple[int, ...] | None = None,
    ) -> None:
        """Freeze the declared route universe and validate terminal protection.

        Parameters
        ------------
        - fg (FlightGraph): existing departure, terminal and corridor choices.
        - cfg (SimConfig): unchanged simulator geometry and physical speed.
        - row_index (RowIndex): registered terminal capacities used by the master.
        - options (ZetaOptions): maximum connection length and compute caps.
        - endpoint_validator (Callable | None): frozen endpoint feasibility check. It must
          depend only on departure/context and final arrival, or reject routes already
          ruled out by reservation rows; arbitrary path predicates invalidate dominance.
        - active_levels (tuple[int, ...] | None): cruise level indices searched by this graph;
          defaults to all configured levels ``range(len(fg.levels))``.

        Return
        --------
        - output (None): initializes lazy static geometry and seed caches.
        """
        if cfg != fg._cfg:
            raise ValueError("graph configuration mismatch")
        if active_levels is None:
            resolved_levels = tuple(range(len(fg.levels)))
        else:
            resolved_levels = tuple(int(lv) for lv in active_levels)
            if not resolved_levels or any(lv < 0 or lv >= len(fg.levels) for lv in resolved_levels):
                raise ValueError(f"active_levels {active_levels!r} out of range for {len(fg.levels)} levels")
        self.active_levels: tuple[int, ...] = resolved_levels
        self.fg, self.cfg, self.row_index, self.options = fg, cfg, row_index, options
        self.endpoint_validator = endpoint_validator
        self.pitch = cfg.nominal_speed_mps * cfg.dt_s
        self.max_length = fg.max_air_hops * self.pitch
        self._cells: frozenset[Cell] | None = None
        self.protected = frozenset(w.terminal_id for w in fg.static_walls)
        for point, terminal in ((fg.request.origin, fg.origin_terminal),
                                (fg.request.dest, fg.dest_terminal)):
            if terminal is None:
                continue
            matching = [w for w in fg.static_walls if w.terminal_id == terminal.id]
            if not matching or not any(
                abs(w.shape.cx - float(point[0])) < 1e-9
                and abs(w.shape.cy - float(point[1])) < 1e-9
                and abs(w.shape.radius - terminal_radius(terminal, cfg)) < 1e-9
                for w in matching
            ):
                raise ValueError("each endpoint terminal needs its matching permanent wall")
            if row_index.cap(RowKey.term(terminal.id, 0)) != terminal.capacity:
                raise ValueError("terminal wall and master capacities disagree")
        self.origins = tuple((i, lane.cell, lane.steps) for i, lane in enumerate(fg.origin_lanes)) if fg.origin_terminal else ((None, fg.origin_cell, 0),)
        self.destinations = tuple((i, lane.cell) for i, lane in enumerate(fg.dest_lanes)) if fg.dest_terminal else ((None, fg.dest_cell),)
        self.reference = enroute_reference_m(fg.request.origin, fg.request.dest,
                                            fg.origin_terminal, fg.dest_terminal, cfg)
        self._points: dict[Cell, Point] = {}
        self._points_by_level: dict[tuple[Cell, int], Point] = {}
        self._goal_distances: dict[tuple[Cell, Cell], float] = {}
        self._edges: dict[tuple, tuple[_Part, ...] | None] = {}
        self._edge_lengths: dict[tuple, float] = {}
        self._neighbors: dict[Cell, tuple[Cell, ...]] = {}
        self._hub_distance_tables: dict[Cell, dict[Cell, int]] = {}
        self._seeds: tuple[tuple[int | None, int | None, tuple[Cell, ...]], ...] | None = None
        self._seeds_by_level: dict[int, tuple[tuple[int | None, int | None, tuple[Cell, ...]], ...]] = {}
        self._canonical: dict[tuple[object, ...], Route | None] = {}
        self._endpoint_dp_static: object | None = None
        from .route_cache import RouteCoverageCache
        self.route_coverage = RouteCoverageCache()
        radius = hg.circumradius(cfg)
        extent = math.ceil(2 * options.connection_radius_m / self.pitch) + 1
        allowed_norms = ({1, 3} if options.connection_mode == "hex12"
                         else {1, 3, 7} if options.connection_mode == "hex12_long" else None)
        primitive_only = options.connection_mode == "primitive"
        dx = float(fg.request.dest[0] - fg.request.origin[0])
        dy = float(fg.request.dest[1] - fg.request.origin[1])
        magnitude = math.hypot(dx, dy)
        forward = (dx / magnitude, dy / magnitude) if magnitude else (0.0, 0.0)
        self._offsets = tuple((q, r) for q in range(-extent, extent + 1)
                              for r in range(-extent, extent + 1)
                              if (q or r)
                              and (allowed_norms is None or q*q + q*r + r*r in allowed_norms)
                              and (not primitive_only or math.gcd(abs(q), abs(r)) == 1)
                              and math.hypot(*hg.hex_center(q, r, radius)) <= options.connection_radius_m + 1e-8)
        if options.forward_cruise:
            self._offsets = tuple((q, r) for q, r in self._offsets
                                  if math.fsum(a*b for a, b in zip(
                                      hg.hex_center(q, r, radius), forward,
                                  )) > 1e-8)
        self._offset_set = frozenset(self._offsets)
        # Classes are built over the final offsets, so forward filtering can only merge them.
        self.turns = TurnClasses(self._offsets) if options.turn_below_90 else None
        self._turn_neighbors: dict[tuple[Cell, int], tuple[Cell, ...]] = {}

    @property
    def cells(self) -> frozenset[Cell]:
        """Materialize the flight's allowed corridor cells once on first full-graph read."""
        if self._cells is None:
            self._cells = frozenset(self.fg.corridor_cells)
        return self._cells

    def prepare(self, deadline: float | None = None) -> bool:
        """Materialize this flight's corridor and supported reverse-Dijkstra goal tables."""
        from .hub_distance import prepare_dijkstra

        return prepare_dijkstra(self, deadline)

    def _level_seeds(self, level: int = 0) -> tuple[tuple[int | None, int | None, tuple[Cell, ...]], ...] | None:
        """Return cached static seed paths for ``level`` (level 0 stays in ``_seeds``)."""
        return self._seeds if level == 0 else self._seeds_by_level.get(level)

    def _set_level_seeds(
        self, level: int, seeds: tuple[tuple[int | None, int | None, tuple[Cell, ...]], ...],
    ) -> None:
        """Store cached static seed paths for ``level`` (level 0 stays in ``_seeds``)."""
        if level == 0:
            self._seeds = seeds
        else:
            self._seeds_by_level[level] = seeds

    def point(self, cell: Cell, level: int = 0) -> Point:
        """Return one stable physical waypoint without allocating NumPy arrays."""
        if level == 0:
            if cell not in self._points:
                x, y = hg.hex_center(*cell, hg.circumradius(self.cfg))
                self._points[cell] = (float(x), float(y), self.fg.levels[0])
            return self._points[cell]
        key = (cell, level)
        pt = self._points_by_level.get(key)
        if pt is None:
            x, y = hg.hex_center(*cell, hg.circumradius(self.cfg))
            pt = (float(x), float(y), self.fg.levels[level])
            self._points_by_level[key] = pt
        return pt

    def goal_distance(self, cell: Cell, goal: Cell) -> float:
        """Return the direct physical distance to this departure context's destination cell."""
        key = cell, goal
        distance = self._goal_distances.get(key)
        if distance is None:
            distance = math.dist(self.point(cell), self.point(goal))
            self._goal_distances[key] = distance
        return distance

    def neighbors(self, cell: Cell) -> tuple[Cell, ...]:
        """Return every endpoint in the declared connection set, radius and corridor."""
        if cell not in self._neighbors:
            q, r = cell
            self._neighbors[cell] = tuple((q + dq, r + dr) for dq, dr in self._offsets
                                          if (q + dq, r + dr) in self.cells)
        return self._neighbors[cell]

    def heading(self, path: Sequence[Cell], terminal: bool = False) -> int:
        """Return a prefix's incoming heading class; 0 when no turn constrains its future.

        Parameters
        ------------
        - path (Sequence[Cell]): prefix waypoints ending at the current waypoint.
        - terminal (bool): whether the prefix already used its destination role.

        Return
        --------
        - output (int): class 0 without the rule, at a root, or for a sink label.
        """
        if self.turns is None or terminal or len(path) < 2:
            return 0
        return self.turns.heading(path[-2], path[-1])

    def turn_neighbors(self, cell: Cell, heading: int) -> tuple[Cell, ...]:
        """Return the declared neighbors that remain legal after one heading class."""
        if self.turns is None or heading == 0:
            return self.neighbors(cell)
        key = cell, heading
        if key not in self._turn_neighbors:
            allowed = self.turns.allowed[heading]
            self._turn_neighbors[key] = tuple(
                target for target in self.neighbors(cell)
                if (target[0] - cell[0], target[1] - cell[1]) in allowed)
        return self._turn_neighbors[key]

    def _hits_static_wall(
        self,
        volume: Volume4D,
        candidates: Sequence[tuple[Volume4D, object]] | None = None,
    ) -> bool:
        """Use the graph's conservative wall index before the exact conflict predicate."""
        # The index preserves touching AABBs and wall order; terminal exemptions remain
        # the simulator predicate's responsibility, including tagged corridor boxes.
        wall_candidates = (
            self.fg._wall_index.candidates(volume.flat_aabb())
            if candidates is None
            else candidates
        )
        return any(
            volume.time_overlaps(wall) and volumes_conflict(volume, wall)
            for wall, _bound in wall_candidates
        )

    def _cuts_own_disk(self, a: Point, b: Point) -> bool:
        """Exclude only new long chords through an own terminal's exit disk."""
        if math.dist(a, b) <= self.pitch + 1e-8:
            return False
        dx, dy = b[0] - a[0], b[1] - a[1]
        for center, term in ((self.fg.request.origin, self.fg.origin_terminal),
                             (self.fg.request.dest, self.fg.dest_terminal)):
            if term is None:
                continue
            t = max(0.0, min(1.0, ((float(center[0]) - a[0]) * dx +
                                  (float(center[1]) - a[1]) * dy) / (dx * dx + dy * dy)))
            if math.hypot(a[0] + t * dx - float(center[0]),
                          a[1] + t * dy - float(center[1])) < exit_radius(term, self.cfg) - 1e-8:
                return True
        return False

    def parts(
        self, source: Cell, target: Cell, first: bool, last: bool, level: int = 0,
    ) -> tuple[_Part, ...] | None:
        """Cache exact sub-box geometry, duration increments and static feasibility.

        Parameters
        ------------
        - source (Cell): segment source waypoint.
        - target (Cell): segment destination waypoint.
        - first (bool): whether this is the route's first segment.
        - last (bool): whether this is the route's final segment.
        - level (int): fixed cruise level index.

        Return
        --------
        - output (tuple[_Part, ...] | None): builder-equivalent subsegments, or forbidden edge.
        """
        # Keep 4-tuple cache keys at level 0 for existing callers and tests.
        key = (source, target, first, last) if level == 0 else (source, target, first, last, level)
        if key in self._edges:
            return self._edges[key]
        corridor = self.fg.corridor_cells if self._cells is None else self._cells
        if (
            source not in corridor
            or target not in corridor
            or (target[0] - source[0], target[1] - source[1]) not in self._offset_set
        ):
            return None
        a, b = self.point(source, level), self.point(target, level)
        if self._cuts_own_disk(a, b):
            self._edges[key] = None
            return None
        cfg, fg = self.cfg, self.fg
        dx, dy = b[0] - a[0], b[1] - a[1]
        total = math.sqrt(dx * dx + dy * dy)
        nsub = max(1, math.ceil(total / cfg.corridor_segment_len_m))
        shared = None
        if self.options.leg_cache:
            from .leg_cache import get_leg
            shared = get_leg(a, b, cfg)
        parts = []
        for k in range(1, nsub + 1):
            if shared is None:
                f0, f1 = (k - 1) / nsub, k / nsub
                sa = a[0] + f0 * dx, a[1] + f0 * dy, a[2]
                sb = a[0] + f1 * dx, a[1] + f1 * dy, a[2]
                hx, hy = sb[0] - sa[0], sb[1] - sa[1]
                length = math.sqrt(hx * hx + hy * hy)
                duration = max(length / cfg.nominal_speed_mps, 1e-3)
            else:
                part = shared[k - 1]
                sa, sb, length, duration = part.start, part.end, part.length, part.duration
            tag = None
            for center, term in ((fg.request.origin, fg.origin_terminal),
                                 (fg.request.dest, fg.dest_terminal)):
                if term is not None and segment_overlaps_column(sa, sb, center, terminal_radius(term, cfg), cfg):
                    tag = term.id
                    break
            if cfg.fixed_exit_lanes:
                if first and k == 1 and fg.origin_terminal is not None:
                    tag = fg.origin_terminal.id
                if last and k == nsub and fg.dest_terminal is not None and not (first and nsub == 1 and fg.origin_terminal is not None):
                    tag = fg.dest_terminal.id
            if shared is None:
                volume = corridor_segment_volume(sa, 0.0, sb, duration, cfg, terminal_id=tag)
                if self._hits_static_wall(volume):
                    self._edges[key] = None
                    return None
                parts.append(_Part(volume.shape, duration, length, tag))
            else:
                candidates = self.fg._wall_index.candidates(part.aabb)
                if candidates and self._hits_static_wall(
                    Volume4D(
                        part.shape,
                        -cfg.time_buffer_s,
                        duration + cfg.time_buffer_s,
                        terminal_id=tag,
                    ),
                    candidates,
                ):
                    self._edges[key] = None
                    return None
                parts.append(_Part(part.shape, duration, length, tag))
        result_parts = tuple(parts)
        self._edges[key] = result_parts
        self._edge_lengths[key] = sum(p.length for p in result_parts)
        return result_parts

    def endpoint(self, origin: bool, stamp: float, level: int = 0) -> Volume4D:
        """Build the unchanged customer or terminal hover reservation at its true stamp."""
        fg, cfg = self.fg, self.cfg
        point, term = (fg.request.origin, fg.origin_terminal) if origin else (fg.request.dest, fg.dest_terminal)
        return hover_reservation(point, stamp, cfg, terminal_id=term.id if term else None,
                                 radius=terminal_radius(term, cfg) if term else None,
                                 climb_time_s=column_dwell_s(point, term, cfg, fg.levels[level]))

    def rows(self, volume: Volume4D) -> frozenset[RowKey]:
        """Use the same full-volume claim conversion as canonical returned columns."""
        return volume_claims(
            volume,
            self.cfg,
            row_index=self.row_index,
            protected_terminal_ids=self.protected,
            ground_pad_rows=self.fg.ground_pad_rows,
        )

    def intent(self, column: Route) -> OperationalIntent:
        """Rebuild an any-angle column through the simulator's reservation authority."""
        return anyangle_to_intent(
            column, self.fg.request, self.cfg, arrival_snap_s=self.options.arrival_snap_s,
            speed_fraction=self.options.speed_fraction,
        )

    def canonical_route(self, column: Route, model: CostModel) -> Route | None:
        """Validate a route against this universe and rebuild all cost/claim coefficients.

        Parameters
        ------------
        - column (Route): route whose supplied coefficients are not trusted.
        - model (CostModel): objective weights owned by the current solve.

        Return
        --------
        - output (Route | None): complete physical column, or an infeasible route.
        """
        if column.level not in self.active_levels:
            return None
        key = (column.flight_id, column.departure_step, column.level,
               column.origin_lane_idx, column.dest_lane_idx, column.cell_path, model)
        if key in self._canonical:
            return self._canonical[key]
        path = column.cell_path
        # Supplied, seeded and imported routes obey the same restricted domain as search.
        if self.options.turn_below_90 and not path_turns_valid(path):
            self._canonical[key] = None
            return None
        length = 0.0
        for i, (a, b) in enumerate(zip(path, path[1:])):
            parts = (
                self.parts(a, b, i == 0, i + 2 == len(path))
                if column.level == 0
                else self.parts(a, b, i == 0, i + 2 == len(path), column.level)
            )
            if parts is None:
                self._canonical[key] = None
                return None
            length += sum(p.length for p in parts)
        if length > self.max_length + 1e-7:
            self._canonical[key] = None
            return None
        intent = self.intent(column)
        if (not intent.accepted or any(self._hits_static_wall(v) for v in intent.volumes)
                or (self.endpoint_validator is not None and not self.endpoint_validator(intent))):
            self._canonical[key] = None
            return None
        claims = reservation_claims(
            intent.volumes,
            self.cfg,
            row_index=self.row_index,
            protected_terminal_ids=self.protected,
            ground_pad_rows=self.fg.ground_pad_rows,
        )
        result = replace(column, physical_cost=model.intent_cost(intent, self.cfg), claims=claims)
        self._canonical[key] = result
        return result

    def _shortest_path(
        self,
        start: Cell,
        goal: Cell,
        deadline: float | None,
        *,
        distance_bound: object | None = None,
        level: int = 0,
    ) -> tuple[Cell, ...] | None:
        """
        Find a static shortest seed; failure never certifies dynamic infeasibility.

        With the turn rule, a free shortest path that already obeys it is also a shortest
        restricted path, so both domains keep the same seed; the heading-aware search, which
        visits many more states and edge geometries, runs only when that path turns 90 degrees
        or more.

        Parameters
        ------------
        - start (Cell): origin waypoint for this seed pair.
        - goal (Cell): destination waypoint for this seed pair.
        - deadline (float | None): monotonic cutoff for seed construction.
        - distance_bound (object | None): optional remaining-distance heuristic.
        - level (int): fixed cruise level index.

        Return
        --------
        - path (tuple[Cell, ...] | None): feasible static shortest cell sequence, if found.
        """
        extra = {} if distance_bound is None else {"distance_bound": distance_bound}
        if level != 0:
            extra["level"] = level
        path = self._static_shortest(start, goal, deadline, headings=False, **extra)
        if self.turns is None or path is None or path_turns_valid(path):
            return path
        return self._static_shortest(start, goal, deadline, headings=True, **extra)

    def _static_shortest(
        self,
        start: Cell,
        goal: Cell,
        deadline: float | None,
        *,
        headings: bool,
        distance_bound: object | None = None,
        level: int = 0,
    ) -> tuple[Cell, ...] | None:
        """
        Run the static A* over waypoints, or over waypoint/heading states when requested.

        Parameters
        ------------
        - start (Cell): origin waypoint for this seed pair.
        - goal (Cell): destination waypoint for this seed pair.
        - deadline (float | None): monotonic cutoff for seed construction.
        - headings (bool): whether states track incoming heading classes for the turn rule.
        - distance_bound (object | None): optional remaining-distance heuristic.
        - level (int): fixed cruise level index.

        Return
        --------
        - path (tuple[Cell, ...] | None): feasible static shortest cell sequence, if found.
        """
        table = self._hub_distance_tables.get(goal) if self.options.hub_distance else None
        if table is not None and start not in table:
            return None
        use_headings = headings and self.turns is not None
        initial_remaining = (
            self.goal_distance(start, goal)
            if distance_bound is None
            else distance_bound.remaining(start, goal)
        )
        if not math.isfinite(initial_remaining):
            return None
        serial = itertools.count()
        heap: list[tuple[float, int, float, Cell, int, object]] = [
            (initial_remaining, next(serial), 0.0, start, 0, (start, None))
        ]
        best = {(start, 0): 0.0}
        while heap:
            if deadline is not None and time.perf_counter() >= deadline:
                return None
            _, _, length, node, depth, chain = heapq.heappop(heap)
            # Root depth is 0; chains of depth >= 1 have parent = chain[1][0].
            if use_headings and depth > 0:
                prev_node = chain[1][0]
                assert self.turns is not None
                heading = self.turns.heading(prev_node, node)
            else:
                heading = 0
            if length > best.get((node, heading), math.inf) + 1e-8:
                continue
            if node == goal and depth > 0:
                rev: list[Cell] = []
                cur = chain
                while cur is not None:
                    c_node, cur = cur
                    rev.append(c_node)
                rev.reverse()
                return tuple(rev)
            is_first = depth == 0
            pt_node = self.point(node, level)
            for target in (self.turn_neighbors(node, heading) if use_headings else self.neighbors(node)):
                if table is not None and target not in table:
                    continue
                lower = length + math.dist(pt_node, self.point(target, level))
                remaining = (
                    self.goal_distance(target, goal)
                    if distance_bound is None
                    else distance_bound.remaining(target, goal)
                )
                if use_headings:
                    assert self.turns is not None
                    next_heading = self.turns.heading(node, target)
                else:
                    next_heading = 0
                state = target, next_heading
                if lower + remaining > self.max_length + 1e-7 or lower >= best.get(state, math.inf) - 1e-8:
                    continue
                is_goal = target == goal
                parts = (
                    self.parts(node, target, is_first, is_goal)
                    if level == 0
                    else self.parts(node, target, is_first, is_goal, level)
                )
                if parts is None:
                    continue
                edge_key = (
                    (node, target, is_first, is_goal)
                    if level == 0
                    else (node, target, is_first, is_goal, level)
                )
                edge_len = self._edge_lengths[edge_key]
                new_length = length + edge_len
                best[state] = new_length
                heapq.heappush(
                    heap,
                    (new_length + remaining, next(serial), new_length, target, depth + 1, (target, chain)),
                )
        return None

    def _walls_span_active_levels(self) -> bool:
        """Return True when every static wall is a cylinder spanning all active cruise bands."""
        if "_static_shortest" in self.__dict__ or "parts" in self.__dict__:
            return False
        half_h = 0.5 * float(self.cfg.corridor_height_m)
        min_z = min(float(self.fg.levels[lv]) for lv in self.active_levels) - half_h
        max_z = max(float(self.fg.levels[lv]) for lv in self.active_levels) + half_h
        return all(
            isinstance(w.shape, CylinderSpec)
            and float(w.shape.z_lo) <= min_z
            and float(w.shape.z_hi) >= max_z
            for w in self.fg.static_walls
        )

    def seed_routes(
        self,
        model: CostModel,
        deadline: float | None = None,
        forbidden_rows: AbstractSet[RowKey] = frozenset(),
    ) -> tuple[Route, ...]:
        """Construct base-departure (and optional delayed-ladder) spatial seeds for permitted lane pairs.

        Parameters
        ------------
        - model (CostModel): physical route objective weights.
        - deadline (float | None): monotonic cutoff; incomplete seeds are not cached.
        - forbidden_rows (AbstractSet[RowKey]): saturated rows used to guide optional delayed seed scanning.

        Return
        --------
        - output (tuple[Route, ...]): valid seeds sorted by cost and cell path.
        """
        distance_bound = None
        level_entries: list[tuple[int, int | None, int | None, tuple[Cell, ...]]] = []
        share_uniform = len(self.active_levels) > 1 and self._walls_span_active_levels()
        shared_uniform_paths: tuple[tuple[int | None, int | None, tuple[Cell, ...]], ...] | None = None
        if share_uniform:
            for lv_cached in self.active_levels:
                hit = self._level_seeds(lv_cached)
                if hit is not None:
                    shared_uniform_paths = hit
                    break
        for lv in self.active_levels:
            cached_paths = self._level_seeds(lv)
            if cached_paths is None:
                if share_uniform and shared_uniform_paths is not None:
                    self._set_level_seeds(lv, shared_uniform_paths)
                    cached_paths = shared_uniform_paths
                else:
                    if distance_bound is None and self.options.hub_distance:
                        from .lattice_bound import LatticeDistanceBound

                        self.prepare(deadline)
                        distance_bound = LatticeDistanceBound.build(self, model, {}, deadline=deadline)
                    lv_paths: list[tuple[int | None, int | None, tuple[Cell, ...]]] = []
                    complete = True
                    for oi, start, _steps in self.origins:
                        for di, goal in self.destinations:
                            path = self._shortest_path(
                                start, goal, deadline, distance_bound=distance_bound, level=lv,
                            )
                            if path is not None:
                                lv_paths.append((oi, di, path))
                            if deadline is not None and time.perf_counter() >= deadline:
                                complete = False
                                break
                        if not complete:
                            break
                    cached_paths = tuple(lv_paths)
                    if complete:
                        self._set_level_seeds(lv, cached_paths)
                        if share_uniform:
                            shared_uniform_paths = cached_paths
            for oi, di, path in cached_paths:
                level_entries.append((lv, oi, di, path))
        fid = self.fg.request.flight_id
        base_step = self.fg.base_step
        result: list[Route] = []
        candidates: list[
            tuple[float, int, int | None, int | None, tuple[Cell, ...], Route | None, OperationalIntent | None]
        ] = []
        all_base_valid = True
        for lv, oi, di, path in level_entries:
            if deadline is not None and time.perf_counter() >= deadline:
                all_base_valid = False
                break
            base_route = Route(fid, base_step, lv, oi, di, path, 0.0)
            col = self.canonical_route(base_route, model)
            if col is not None:
                result.append(col)
                candidates.append((col.physical_cost, lv, oi, di, path, col, None))
            else:
                all_base_valid = False
                if self.endpoint_validator is not None:
                    intent = self.intent(base_route)
                    if intent.accepted and not any(self._hits_static_wall(v) for v in intent.volumes):
                        candidates.append((model.intent_cost(intent, self.cfg), lv, oi, di, path, None, intent))
        ladder_limit = min(
            self.options.seed_ladder_steps,
            max(0, self.fg.latest_departure_step - base_step),
        )
        if ladder_limit > 0 and candidates:
            best_feasible = min(
                (c.physical_cost for c in result if c.claims.isdisjoint(forbidden_rows)),
                default=math.inf,
            )
            if not (all_base_valid and best_feasible <= min(c[0] for c in candidates)):
                ranked = sorted(candidates, key=lambda item: (item[0], item[1], item[4]))
                dt_s = self.cfg.dt_s
                g_weight = max(0.0, float(model.ground_weight))
                forb_by_key: dict[tuple[object, ...], set[int]] = defaultdict(set)
                if forbidden_rows:
                    for row in forbidden_rows:
                        forb_by_key[row[:-1]].add(row.step)
                core_cache: list[tuple[tuple[set[int], int], ...] | None] = [None] * len(ranked)
                snap = float(self.options.arrival_snap_s)
                snap_sf = float(self.options.speed_fraction)
                pow2_dt = math.isfinite(dt_s) and dt_s > 0.0 and math.frexp(dt_s)[0] == 0.5
                snap_grid_ok = (
                    pow2_dt
                    and snap > 0.0
                    and math.frexp(snap)[0] == 0.5
                    and (dt_s / snap).is_integer()
                )

                def _core_checks_for(c_idx: int) -> tuple[tuple[set[int], int], ...]:
                    """Precompute shift-invariant core step checks against forbidden_rows for ranked[c_idx]."""
                    cached = core_cache[c_idx]
                    if cached is not None:
                        return cached
                    _base_c, lv, oi, di, path, base_col, base_intent = ranked[c_idx]
                    if base_col is not None and not any(r[:-1] in forb_by_key for r in base_col.claims):
                        core_cache[c_idx] = ()
                        return ()
                    if base_intent is None:
                        base_intent = self.intent(Route(fid, base_step, lv, oi, di, path, 0.0))
                    max_t = max((float(v.t_end) for v in base_intent.volumes), default=0.0)
                    shift_all = pow2_dt and abs(max_t) + ladder_limit * dt_s < 2**48
                    if shift_all and snap != 0.0:
                        if not snap_grid_ok:
                            shift_all = False
                        else:
                            n_edges = len(path) - 1
                            for e_idx in range(n_edges):
                                parts = (
                                    self.parts(path[e_idx], path[e_idx + 1], e_idx == 0, e_idx + 1 == n_edges)
                                    if lv == 0
                                    else self.parts(path[e_idx], path[e_idx + 1], e_idx == 0, e_idx + 1 == n_edges, lv)
                                )
                                if parts is None:
                                    shift_all = False
                                    break
                                nominal = math.fsum(p.duration for p in parts)
                                grid_pos = nominal / snap
                                rounded_grid = round(grid_pos)
                                nearest = rounded_grid * snap
                                if (
                                    abs(abs(grid_pos - rounded_grid) - 0.5) <= 1e-5
                                    or nominal / (1.0 + snap_sf) >= nearest - 1e-5
                                    or nominal / (1.0 - snap_sf) <= nearest + 1e-5
                                ):
                                    shift_all = False
                                    break
                    seen_pairs: set[tuple[int, int]] = set()
                    checks_list: list[tuple[set[int], int]] = []
                    vols = base_intent.volumes if shift_all else base_intent.volumes[:1]
                    for vol in vols:
                        t_lo = float(vol.t_start) + 1e-5
                        t_hi = float(vol.t_end) - 1e-5
                        if t_hi <= t_lo:
                            continue
                        steps_0 = terminal_claim_steps(t_lo, t_hi, self.cfg)
                        if not steps_0:
                            continue
                        matched_keys = {k for k in (r[:-1] for r in self.rows(vol)) if k in forb_by_key}
                        if not matched_keys:
                            continue
                        for k in matched_keys:
                            f_set = forb_by_key[k]
                            f_id = id(f_set)
                            for s0 in steps_0:
                                pair_key = (f_id, s0)
                                if pair_key not in seen_pairs:
                                    seen_pairs.add(pair_key)
                                    checks_list.append((f_set, s0))
                    checks_list.sort(key=lambda item: -len(item[0]))
                    res_checks = tuple(checks_list)
                    core_cache[c_idx] = res_checks
                    return res_checks

                for shift in range(1, ladder_limit + 1):
                    if deadline is not None and time.perf_counter() >= deadline:
                        break
                    g_inc = max(0.0, shift * dt_s * g_weight - 1e-7)
                    if ranked[0][0] + g_inc >= best_feasible:
                        break
                    dep = base_step + shift
                    for c_idx, (base_c, lv, oi, di, path, _bcol, _bint) in enumerate(ranked):
                        if deadline is not None and time.perf_counter() >= deadline:
                            break
                        if base_c + g_inc >= best_feasible:
                            break
                        if forb_by_key:
                            checks = _core_checks_for(c_idx)
                            if checks and any((s0 + shift) in f_set for f_set, s0 in checks):
                                continue
                        col = self.canonical_route(Route(fid, dep, lv, oi, di, path, 0.0), model)
                        if col is not None and col.claims.isdisjoint(forbidden_rows):
                            result.append(col)
                            if col.physical_cost < best_feasible:
                                best_feasible = col.physical_cost
        return tuple(sorted(set(result), key=lambda c: (c.physical_cost, c.level, c.cell_path)))

    def fold_length(self, oi: int | None, di: int | None) -> float | None:
        """Return additive endpoint length only when exact endpoint folding retains both."""
        total = 0.0
        for point, terminal, lanes, index in (
            (self.fg.request.origin, self.fg.origin_terminal, self.fg.origin_lanes, oi),
            (self.fg.request.dest, self.fg.dest_terminal, self.fg.dest_lanes, di),
        ):
            if terminal is None:
                total += _fold_leg_s(point, None, None, self.cfg) * self.cfg.nominal_speed_mps
            else:
                seconds, retained = _terminal_fold_leg_s(point, terminal, lanes[index].cell, self.cfg)
                if not retained:
                    return None
                total += seconds * self.cfg.nominal_speed_mps
        return total


def search(
    graph: ZetaGraph, prices: Mapping[RowKey, float], settings: SearchSettings = SearchSettings(),
    *, known_routes: Sequence[Route] = (), forbidden_rows: AbstractSet[RowKey] = frozenset(),
    deadline: float | None = None,
) -> SearchResult:
    """Search the declared route universe with an optional priced-cost target.

    Parameters
    ------------
    - graph (ZetaGraph): physical candidate graph and canonical reservation authority.
    - prices (Mapping[RowKey, float]): frozen finite row prices; negative prices are retained.
    - settings (SearchSettings): objective, tolerance and optional target cost.
    - known_routes (Sequence[Route]): feasible incumbent routes, revalidated before pruning.
    - forbidden_rows (AbstractSet[RowKey]): saturated rows that every returned route must avoid.
    - deadline (float | None): monotonic cutoff; a cap returns a frontier bound, never convergence.

    Return
    --------
    - output (SearchResult): feasible route, priced cost, conservative lower bound and search status.
      A threshold discovery can return incomplete. ``no_improvement`` certifies the
      supplied target only; setting target_cost=None seeks the best route.
    """
    if not graph.options.leg_cache and not graph.options.persistent_timing_cache:
        return _search(graph, prices, settings, known_routes=known_routes,
                           forbidden_rows=forbidden_rows, deadline=deadline)
    from .leg_cache import stats
    started = time.perf_counter()
    before = stats()
    result = _search(graph, prices, settings, known_routes=known_routes,
                         forbidden_rows=forbidden_rows, deadline=deadline)
    after = stats()
    return replace(
        result, wall_s=time.perf_counter() - started,
        shared_leg_cache_hits=after["leg_hits"] - before["leg_hits"],
        shared_leg_cache_misses=after["leg_misses"] - before["leg_misses"],
        shared_footprint_cache_hits=after["footprint_hits"] - before["footprint_hits"],
        shared_footprint_cache_misses=after["footprint_misses"] - before["footprint_misses"],
        persistent_timing_cache_hits=after["timing_hits"] - before["timing_hits"],
        persistent_timing_cache_misses=after["timing_misses"] - before["timing_misses"],
    )


def _search(
    graph: ZetaGraph, duals: Mapping[RowKey, float], settings: SearchSettings = SearchSettings(),
    *, known_routes: Sequence[Route] = (), forbidden_rows: AbstractSet[RowKey] = frozenset(),
    deadline: float | None = None,
) -> SearchResult:
    """Run the selected pricing backend without cache-statistics bookkeeping.

    Parameters
    ------------
    - graph (ZetaGraph): fixed finite route and timing universe.
    - duals (Mapping[RowKey, float]): frozen signed reservation prices.
    - settings (SearchSettings): objective, tolerance and optional target cost.
    - known_routes (Sequence[Route]): previously supplied canonical routes.
    - forbidden_rows (AbstractSet[RowKey]): current unavailable reservations.
    - deadline (float | None): monotonic cutoff covering setup and search.

    Return
    --------
    - output (SearchResult): feasible route and a valid bound for unexamined work.
    """
    if graph.options.backend == "compiled":
        if getattr(graph.options, "compiled_loop", False):
            from .native import load_compiled_loop
            started = time.perf_counter()
            try:
                price_loop = load_compiled_loop(deadline)
            except TimeoutError:
                # Reuse the ordinary interrupted-setup bound; no search may run after this cutoff.
                from .compact import search_compact
                price_loop = search_compact
                deadline = time.perf_counter()
            result = price_loop(
                graph, duals, settings, known_routes=known_routes,
                forbidden_rows=forbidden_rows, deadline=deadline,
            )
            # First-use compilation and cached loading belong to the caller's elapsed time.
            return replace(result, wall_s=time.perf_counter() - started)
        from .compact import search_compact
        return search_compact(
            graph, duals, settings, known_routes=known_routes,
            forbidden_rows=forbidden_rows, deadline=deadline,
        )
    started = time.perf_counter()
    if (deadline is not None and not math.isfinite(deadline)):
        raise ValueError("deadline must be finite")
    prices = {RowKey(r): float(p) for r, p in duals.items() if p != 0.0}
    if any(not math.isfinite(p) for p in prices.values()):
        raise ValueError("row prices must be finite")
    # Labels, floors and histories see only the search vector; incumbents use both.
    exact_prices, snap = prices, None
    if graph.options.price_snap:
        prices, snap = snap_prices(exact_prices, settings.epsilon)
        if not snap.rows:
            prices, snap = exact_prices, None
    negative, price_error = prepare_price_floor(prices.values())
    cfg, fg = graph.cfg, graph.fg
    model = settings.model
    best, incumbent = math.inf, None
    reported, reported_cost, reported_improves = None, math.inf, False
    exact_claim_prices: dict[frozenset[RowKey], float] = {}
    pricing_margin = (settings.target_cost or 0.0)
    improvement_tolerance = settings.epsilon
    gain_stop = settings.gain_stop
    early_return = graph.options.early_return and settings.target_cost is not None
    # Prefixes at or above ``limit`` are discarded: the incumbent, or also the pricing target
    # under target_cutoff. Withheld negative prices can lower a route by at most their total,
    # so the snapped-space target is raised by it; finish() re-derives the full-price bound.
    cut = (pricing_margin - (0.0 if snap is None else snap.negative_mass)
           if early_return and graph.options.target_cutoff else math.inf)
    limit = cut
    known_canonical: set[Route] = set()
    distinct_pool = (
        SpatiallyDistinctPool(settings.max_routes, settings.max_spatial_overlap)
        if settings.max_routes > 1
        else None
    )
    first_hit_expanded = -1
    opt_expanded = -1
    proven_optimal = False
    claim_prices: dict[frozenset[RowKey], float] = {}
    route_prices = graph.route_coverage.bind(prices) if graph.options.route_coverage_cache else None
    early_candidate_ready = False
    expanded = generated = 0
    edge_evaluations = successor_pops = 0
    queue: ClosestFirstQueue[_Label | _Scan] = ClosestFirstQueue()
    seen_states: set[tuple[object, ...]] = set()
    turn_rejected = 0
    waypoint_states: set[Cell] = set()
    heading_states: set[tuple[Cell, int]] = set()
    history = (PriceHistory(prices, group_skips=graph.options.history_group_skips,
                            merge_equivalent=graph.options.merge_equivalent_histories,
                            merge_shorter=graph.options.merge_shorter_histories)
               if graph.options.expire_history or graph.options.history_dominance else None)
    history_guard = HistoryGuard(graph, model, prices) if graph.options.strong_history_dominance else None
    # A guarded merge leaves at most its endpoint margin unproven. Keeping that band above
    # the cut lets exhausting below it certify whenever the uncut search would.
    if math.isfinite(cut) and history_guard is not None and graph.options.history_dominance:
        cut += max((m for oi, *_ in graph.origins for di, _ in graph.destinations
                    if (m := history_guard.margin(oi, di)) is not None), default=0.0)
        limit = cut
    merge_shorter = (graph.options.merge_shorter_histories
                     and math.isfinite(model.air_weight) and model.air_weight >= 0.0)
    expired_rows = 0
    completion_bounds = None
    lattice_bound = None
    bound_build_s = 0.0
    bound_lookups = bound_pruned = 0
    tol = min(1e-7, settings.epsilon * 0.1)
    global_floor = price_floor(0.0, 0.0, negative, price_error, tol)

    def finish(complete: bool, reason: str, floor: float) -> SearchResult:
        """Report all pending costs, including the numerical history-merge allowance."""
        route, cost = (incumbent, best) if snap is None else (reported, reported_cost)
        raw = snapped_lower_bound(min(best, floor), snap)
        rc = pricing_margin - cost
        upper = pricing_margin - raw
        uncertainty = 0.0 if history is None else history.merge_error_bound
        if uncertainty > 0.0:
            upper = math.nextafter(max(rc, upper) + uncertainty, math.inf)
            # A bound, not an incumbent: target_cutoff can finish with no route found.
            if complete and math.isfinite(raw):
                complete = early_return and upper <= improvement_tolerance
                reason = "no_improvement" if complete else "merge_uncertainty"
        if snap is not None:
            complete, reason = snap_certificate(
                complete, reason, raw, cost, upper, settings.target_cost,
                improvement_tolerance, tol, reported_improves)
        extra_routes = distinct_pool.extras_excluding(route) if distinct_pool is not None else ()
        return SearchResult(route, cost,
                                 (math.nextafter(raw - uncertainty, -math.inf)
                                  if uncertainty > 0 else raw), complete, reason,
                                 expanded, generated, time.perf_counter() - started,
                                 edge_evaluations, successor_pops,
                                 0 if history is None else history.pruned, expired_rows,
                                 0 if history is None else history.comparisons,
                                 bound_build_s,
                                 0 if completion_bounds is None else completion_bounds.table_states,
                                 bound_lookups, bound_pruned,
                                 strong_history_pruned=0 if history is None else history.strong_pruned,
                                 history_group_reject_skips=0 if history is None else history.group_reject_skips,
                                 history_group_replace_skips=0 if history is None else history.group_replace_skips,
                                 route_coverage_hits=0 if route_prices is None else route_prices.hits,
                                 route_coverage_misses=0 if route_prices is None else route_prices.misses,
                                 equivalent_histories_merged=0 if history is None else history.merged,
                                 merge_error_bound=uncertainty,
                                 lattice_bound_calls=int(lattice_bound is not None),
                                 shorter_histories_merged=0 if history is None else history.shorter_merged, raw_lower_bound=raw,
                                 turn_rejected=turn_rejected, waypoint_states=len(waypoint_states),
                                 heading_states=len(heading_states),
                                 snapped_rows=0 if snap is None else snap.rows,
                                 snapped_positive_mass=0.0 if snap is None else snap.positive_mass,
                                 snapped_negative_mass=0.0 if snap is None else snap.negative_mass,
                                 extra_routes=extra_routes)

    def accept(column: Route, *, known: bool = False, seed_fallback: bool = False) -> None:
        """Validate supplied or discovered incumbents before using their cutoff."""
        nonlocal best, incumbent, early_candidate_ready, limit, first_hit_expanded
        nonlocal reported, reported_cost, reported_improves
        canonical = graph.canonical_route(column, model)
        if canonical is None or not canonical.claims.isdisjoint(forbidden_rows):
            return
        if (early_return or distinct_pool is not None) and known:
            known_canonical.add(canonical)
        # Equal reservation unions have the same price only within this frozen-dual call.
        dual_cost = claim_prices.get(canonical.claims)
        if dual_cost is None:
            dual_cost = (route_prices.price(canonical.claims) if route_prices is not None
                         else math.fsum(prices.get(row, 0.0) for row in canonical.claims))
            claim_prices[canonical.claims] = dual_cost
        value = canonical.physical_cost + dual_cost
        if snap is not None:
            # The search cutoff stays snapped; reporting and early exits use full prices.
            exact_cost = exact_claim_prices.get(canonical.claims)
            if exact_cost is None:
                exact_cost = math.fsum(exact_prices.get(row, 0.0) for row in canonical.claims)
                exact_claim_prices[canonical.claims] = exact_cost
            exact_value = canonical.physical_cost + exact_cost
            improves = (pricing_margin - exact_value > settings.epsilon
                        and settings.accepts(canonical.physical_cost, exact_cost))
            if distinct_pool is not None and not known and canonical not in known_canonical:
                if multi_route_pool_eligible(
                    exact_value, canonical.physical_cost, exact_cost,
                    settings, early_return=early_return,
                ):
                    if first_hit_expanded < 0 and not seed_fallback:
                        first_hit_expanded = expanded
                    distinct_pool.try_add(exact_value, value, canonical)
            if exact_value < reported_cost:
                reported, reported_cost = canonical, exact_value
                reported_improves = improves
                if distinct_pool is None:
                    early_candidate_ready = (early_return and reported_improves
                                             and canonical not in known_canonical)
            if distinct_pool is None:
                if value < best:
                    best, incumbent = value, canonical
                    limit = min(best, cut)
            else:
                if value < best:
                    best, incumbent = value, canonical
                if len(distinct_pool) >= settings.max_routes:
                    limit = min(limit, multi_route_snapped_cutoff(distinct_pool, best, snap))
                if (early_return and not known and not seed_fallback
                        and reported_improves and reported not in known_canonical
                        and (len(distinct_pool) >= settings.max_routes
                             or settings.extra_route_expansions == 0)):
                    early_candidate_ready = True
            return
        if distinct_pool is None:
            if value < best:
                best, incumbent = value, canonical
                limit = min(best, cut)
                # Both associations must pass epsilon, or the driver could reject an early exit.
                early_candidate_ready = (early_return
                                         and canonical not in known_canonical
                                         and (settings.target_cost or 0.0) - best > settings.epsilon
                                         and settings.accepts(canonical.physical_cost, dual_cost))
            return
        if not known and canonical not in known_canonical:
            if multi_route_pool_eligible(
                value, canonical.physical_cost, dual_cost, settings, early_return=early_return,
            ):
                if first_hit_expanded < 0 and not seed_fallback:
                    first_hit_expanded = expanded
                distinct_pool.try_add(value, value, canonical)
        if value < best:
            best, incumbent = value, canonical
        if len(distinct_pool) >= settings.max_routes:
            limit = min(limit, multi_route_snapped_cutoff(distinct_pool, best, None))
        if (early_return and not known and not seed_fallback
                and incumbent is not None and incumbent not in known_canonical
                and (len(distinct_pool) >= settings.max_routes or settings.extra_route_expansions == 0)
                and (settings.target_cost or 0.0) - best > settings.epsilon
                and settings.accepts(incumbent.physical_cost, claim_prices[incumbent.claims])):
            early_candidate_ready = True

    def bound(label: _Label, node: Cell | None = None, length: float | None = None) -> float:
        """Lower-bound every completion, including all possible unpaid negative credit."""
        cost = label.ground_cost
        if label.fold_m is not None and graph.reference > 1e-9:
            source = label.path[-1] if node is None else node
            remaining = (math.dist(graph.point(source), graph.point(label.goal))
                         if lattice_bound is None else lattice_bound.remaining(source, label.goal))
            detour = max(0.0, (label.length if length is None else length) + remaining
                         + label.fold_m - graph.reference)
            cost += model.air_weight * detour / cfg.nominal_speed_mps
        return max(label.priced_floor,
                   price_floor(cost, label.positive_paid, negative, price_error, tol))

    def enqueue(label: _Label, floor: float) -> None:
        """Expire unreachable paid rows, then compare only future-equivalent prefixes."""
        nonlocal generated, expired_rows, bound_lookups, bound_pruned
        if graph.options.expire_history:
            cutoff = label.stamp - max(0.0, cfg.time_buffer_s)
            expired = frozenset(row for row in label.paid if (row.step + 1) * cfg.dt_s <= cutoff)
            expired_rows += len(expired)
            label = replace(label, paid=label.paid - expired,
                            retired_charge=label.retired_charge + history.charge(expired))
        if completion_bounds is not None:
            bound_lookups += 1
            floor = max(floor, completion_bounds.floor(
                label.path[-1], label.goal, label.stamp, label.length,
                label.positive_paid, label.ground_cost, negative, label.fold_m,
                label.paid, label.terminal,
            ))
            if floor >= limit:
                bound_pruned += 1
                return
            # A child's completions are a subset of its parent's, including deferred scans.
            label = replace(label, priced_floor=floor)
        heading = graph.heading(label.path, label.terminal)
        if label.fold_m is not None or graph.reference <= 1e-9:
            # Both reduction orders must match the canonical cost and length-budget checks.
            # Only labels with identical legal continuations may compare: the heading
            # class joins the waypoint, and is 0 (absent) without the turn rule.
            key = ((label.path[-1], heading) if graph.turns is not None else label.path[-1],
                   label.level, label.departure, label.origin_lane, label.dest_lane,
                   label.stamp, label.length, label.canonical_length, label.terminal,
                   len(label.path) == 1, label.segment_lengths)
            if graph.options.history_dominance:
                margin = None if history_guard is None else history_guard.margin(
                    label.origin_lane, label.dest_lane,
                )
                if margin is None:
                    accepted = history.accept(key, label.paid, label.retired_charge, generated)
                else:
                    accepted = history.accept(key, label.paid, label.retired_charge, generated,
                                              broad_key=key[:-1], margin=margin,
                                              length_key=key[:6] + key[8:10] if merge_shorter else None,
                                              lengths=(label.length, label.canonical_length) if merge_shorter else None)
                for discarded in history.recently_dead:
                    queue.discard(discarded)
                history.recently_dead.clear()
                if not accepted:
                    return
            elif graph.options.merge_identical_states:
                exact = key + (label.paid, label.retired_charge)
                if exact in seen_states:
                    return
                seen_states.add(exact)
        label = replace(label, history_id=generated)
        queue.push(floor, graph.goal_distance(label.path[-1], label.goal), generated, label)
        generated += 1
        waypoint_states.add(label.path[-1])
        heading_states.add((label.path[-1], heading))

    def extend(label: _Label, target: Cell) -> None:
        """Build one candidate connection, preserving both destination endpoint roles."""
        nonlocal edge_evaluations
        node = label.path[-1]
        remaining = (math.dist(graph.point(target), graph.point(label.goal))
                     if lattice_bound is None else lattice_bound.remaining(target, label.goal))
        lower_length = label.length + math.dist(graph.point(node), graph.point(target))
        if lower_length + remaining > graph.max_length + 1e-7:
            return
        trial = replace(label, path=label.path + (target,), length=lower_length)
        if bound(trial) >= limit:
            return
        for terminal in ((True, False) if target == label.goal else (False,)):
            edge_evaluations += 1
            parts = (
                graph.parts(node, target, len(label.path) == 1, terminal)
                if label.level == 0
                else graph.parts(node, target, len(label.path) == 1, terminal, label.level)
            )
            if parts is None:
                continue
            stamp, length = label.stamp, label.length
            rows: set[RowKey] = set()
            end_times = edge_end_times(stamp, tuple(part.duration for part in parts),
                                       graph.options.arrival_snap_s, graph.options.speed_fraction)
            for part, end in zip(parts, end_times, strict=True):
                volume = Volume4D(part.shape, stamp - cfg.time_buffer_s,
                                  end + cfg.time_buffer_s, part.terminal_id)
                rows.update(graph.rows(volume))
                stamp, length = end, length + part.length
            if not rows.isdisjoint(forbidden_rows):
                continue
            if length + remaining > graph.max_length + 1e-7:
                continue
            new_paid = frozenset(r for r in rows if r in prices) - label.paid
            positive = label.positive_paid + math.fsum(prices[r] for r in new_paid if prices[r] > 0.0)
            child = replace(trial, stamp=stamp, length=length, paid=label.paid | new_paid,
                            positive_paid=positive, terminal=terminal,
                            segment_lengths=label.segment_lengths + tuple(p.length for p in parts),
                            canonical_length=label.canonical_length + sum(p.length for p in parts))
            floor = bound(child)
            if floor < limit:
                enqueue(child, floor)

    for column in known_routes:
        if deadline is not None and time.perf_counter() >= deadline:
            return finish(False, "deadline", global_floor)
        accept(column, known=True)
    if incumbent is None:
        for column in graph.seed_routes(model, deadline, forbidden_rows):
            accept(column, seed_fallback=True)

    if early_candidate_ready:
        # Roots are not built yet; retain the same global floor used on interrupted setup.
        return finish(False, "improving_column", global_floor)

    if graph.options.lattice_distance_bound or graph.options.hub_distance:
        from .lattice_bound import LatticeDistanceBound
        bound_started = time.perf_counter()
        lattice_bound = LatticeDistanceBound.build(graph, model, prices, history_guard,
                                                   deadline=deadline)
        bound_build_s += time.perf_counter() - bound_started
    if graph.options.completion_bounds:
        from .completion import CompletionBounds
        completion_bounds = CompletionBounds.build(graph, prices, model, deadline)
        bound_build_s += completion_bounds.build_s
        if not completion_bounds.components:
            completion_bounds = None

    # All departures remain in the certificate, including roots not yet built at a cap.
    for dep in range(fg.base_step, fg.latest_departure_step + 1):
        if deadline is not None and time.perf_counter() >= deadline:
            return finish(False, "deadline", global_floor)
        ground_s = (dep - fg.base_step) * cfg.dt_s
        ground_only = model.evaluate(ground_s=ground_s)
        # Even granting every negative row price cannot rescue this or a later departure.
        if price_floor(ground_only, 0.0, negative, price_error, tol) >= limit:
            break
        for lv in graph.active_levels:
            base_cost = evaluate_cost(model, ground_s=ground_s, altitude_s=level_altitude_s(cfg, lv))
            if price_floor(base_cost, 0.0, negative, price_error, tol) >= limit:
                continue
            endpoint = graph.endpoint(True, dep * cfg.dt_s, lv)
            origin_rows = graph.rows(endpoint)
            if not origin_rows.isdisjoint(forbidden_rows):
                continue
            paid = frozenset(r for r in origin_rows if r in prices)
            positive = math.fsum(prices[r] for r in paid if prices[r] > 0.0)
            for oi, start, lane_steps in graph.origins:
                for di, goal in graph.destinations:
                    remaining = (math.dist(graph.point(start), graph.point(goal))
                                 if lattice_bound is None else lattice_bound.remaining(start, goal))
                    if remaining > graph.max_length + 1e-7:
                        continue
                    label = _Label((start,), dep, oi, di, goal,
                                   (dep + fg.takeoff_steps[lv] + lane_steps) * cfg.dt_s,
                                   0.0, paid, positive,
                                   base_cost,
                                   graph.fold_length(oi, di),
                                   level=lv)
                    floor = bound(label)
                    if floor < limit:
                        enqueue(label, floor)
                        if graph.options.max_labels is not None and generated >= graph.options.max_labels:
                            return finish(False, "search_cap", global_floor)

    break_floor = math.inf
    while queue:
        floor = queue.floor()
        if floor >= best - tol:
            if not proven_optimal:
                proven_optimal = True
                opt_expanded = expanded
            target_exhausted = (
                settings.target_cost is not None
                and snapped_lower_bound(floor, snap) >= pricing_margin - settings.epsilon
            )
            if (distinct_pool is None or len(distinct_pool) >= settings.max_routes
                    or floor >= limit - tol or target_exhausted
                    or (early_return and first_hit_expanded >= 0
                        and expanded - first_hit_expanded >= settings.extra_route_expansions)
                    or (not early_return and opt_expanded >= 0
                        and expanded - opt_expanded >= settings.extra_route_expansions)):
                return finish(True, "optimal", min(best, floor))
        if floor >= limit:
            # Every remaining prefix reaches the pricing target (target_cutoff).
            break_floor = floor
            break
        # All departure roots and deferred continuations are represented in this bound.
        uncertainty = 0.0 if history is None else history.merge_error_bound
        certified_upper = pricing_margin - snapped_lower_bound(min(best, floor), snap)
        if snap is not None:
            certified_upper = max(certified_upper, pricing_margin - reported_cost)
        if uncertainty > 0.0:
            certified_upper = math.nextafter(certified_upper + uncertainty, math.inf)
        if early_return and certified_upper <= improvement_tolerance:
            return finish(True, "no_improvement", floor)
        if early_candidate_ready:
            return finish(proven_optimal, "optimal" if proven_optimal else "improving_column",
                          min(best, floor))
        if (distinct_pool is not None
                and ((early_return and first_hit_expanded >= 0
                      and expanded - first_hit_expanded >= settings.extra_route_expansions)
                     or (not early_return and proven_optimal and opt_expanded >= 0
                         and expanded - opt_expanded >= settings.extra_route_expansions))):
            return finish(proven_optimal, "optimal" if proven_optimal else "improving_column",
                          min(best, floor))
        if early_return and certified_upper < gain_stop:
            return finish(proven_optimal, "optimal" if proven_optimal else "gain_bound",
                          min(best, floor))
        if deadline is not None and time.perf_counter() >= deadline:
            return finish(proven_optimal, "optimal" if proven_optimal else "deadline",
                          min(best, floor))
        if ((graph.options.max_expansions is not None
             and expanded >= graph.options.max_expansions)
                or (graph.options.max_labels is not None
                    and generated >= graph.options.max_labels)):
            return finish(proven_optimal, "optimal" if proven_optimal else "search_cap",
                          min(best, floor))
        entry = queue.pop(floor, limit)
        if isinstance(entry, _Scan):
            successor_pops += 1
            # Keep all unexamined targets represented before any deadline/cap return.
            next_index = entry.index + 1
            if next_index < len(entry.targets):
                next_floor = entry.targets[next_index][0]
                if next_floor < limit:
                    target = entry.targets[next_index][1]
                    queue.push(next_floor, graph.goal_distance(target, entry.label.goal),
                               entry.label.history_id, replace(entry, index=next_index))
            extend(entry.label, entry.targets[entry.index][1])
            continue
        label = entry
        expanded += 1
        node = label.path[-1]
        if label.terminal:
            column = Route(fg.request.flight_id, label.departure, label.level,
                            label.origin_lane, label.dest_lane, label.path, 0.0)
            canonical = graph.canonical_route(column, model)
            if canonical is not None:
                sink_rows = graph.rows(graph.endpoint(False, label.stamp, label.level))
                paid = label.paid | frozenset(r for r in sink_rows if r in prices)
                canonical_paid = frozenset(r for r in canonical.claims if r in prices)
                if history is None:
                    matches = paid == canonical_paid
                else:
                    cutoff = label.stamp - max(0.0, cfg.time_buffer_s)
                    canonical_live = (frozenset(row for row in canonical_paid
                                               if (row.step + 1) * cfg.dt_s > cutoff)
                                      if graph.options.expire_history else canonical_paid)
                    matches = (paid == canonical_live and label.retired_charge
                               + history.charge(paid) == history.charge(canonical_paid))
                if not matches:
                    raise AssertionError("incremental and canonical reservation prices disagree")
                accept(canonical)
            continue
        declared = graph.neighbors(node)
        legal = graph.turn_neighbors(node, graph.heading(label.path))
        turn_rejected += len(declared) - len(legal)
        if graph.options.lazy_successors:
            targets = []
            for target in legal:
                length = label.length + math.dist(graph.point(node), graph.point(target))
                remaining = (math.dist(graph.point(target), graph.point(label.goal))
                             if lattice_bound is None else lattice_bound.remaining(target, label.goal))
                if length + remaining > graph.max_length + 1e-7:
                    continue
                child_floor = bound(label, target, length)
                if child_floor < limit:
                    targets.append((child_floor, target))
            if targets:
                targets.sort(key=lambda candidate: candidate[0])
                floor, target = targets[0]
                queue.push(floor, graph.goal_distance(target, label.goal),
                           label.history_id, _Scan(label, tuple(targets)))
            continue
        # Complete each expansion before honoring a cap: every remaining child stays in the heap.
        for target in legal:
            extend(label, target)
    if proven_optimal:
        return finish(True, "optimal", min(best, break_floor))
    if best > limit:
        # Exhausted below the target: nothing improves, but the incumbent is not proven optimal.
        return finish(True, "no_improvement", limit)
    return finish(True, "optimal" if incumbent else "infeasible", best)
