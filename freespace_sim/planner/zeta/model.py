"""Optimizer-independent route and stopping contracts for Zeta search."""
from __future__ import annotations
from collections.abc import Callable
from dataclasses import dataclass, field
import math
import operator
from ..route_domain import RowKey
from ..route_cost import CostModel

Cell = tuple[int, int]

def _index_field(value: object, name: str) -> int:
    """Require integral route coordinates and choices."""
    try:
        return operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be an integer") from exc

@dataclass(frozen=True)
class Route:
    """One timed route with physical cost and coefficient-one reservation claims.

    Attributes
    ------------
    - flight_id (int): request identity.
    - departure_step (int): takeoff step before climb and terminal-lane traversal.
    - level (int): configured cruise-level index.
    - origin_lane_idx (int | None): origin terminal lane, or None for a customer.
    - dest_lane_idx (int | None): destination terminal lane, or None for a customer.
    - cell_path (tuple[Cell, ...]): origin-to-destination candidate waypoints.
    - physical_cost (float): canonical cost of ground delay and excess flight.
    - claims (frozenset[RowKey]): coefficient-one union of filed reservation rows.
    """

    flight_id: int
    departure_step: int
    level: int
    origin_lane_idx: int | None
    dest_lane_idx: int | None
    cell_path: tuple[Cell, ...]
    physical_cost: float
    claims: frozenset[RowKey] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        """Coerce every field to its canonical immutable form, raising on bad input.

        Pricing reconstructs paths as lists; freezing the cells to a tuple and the claims to a
        frozenset makes a column a safe dict key and stops a claim coefficient from carrying a
        duplicate.

        Parameters
        ------------
        - none: reads and rewrites the frozen dataclass fields in place.

        Return
        --------
        - output (None): rewrites fields via ``object.__setattr__``; raises ``TypeError`` on a
          non-integer field or cell, ``ValueError`` on a path shorter than two cells.
        """
        object.__setattr__(self, "flight_id", _index_field(self.flight_id, "flight_id"))
        object.__setattr__(
            self,
            "departure_step",
            _index_field(self.departure_step, "departure_step"),
        )
        object.__setattr__(self, "level", _index_field(self.level, "level"))
        if self.origin_lane_idx is not None:
            object.__setattr__(
                self,
                "origin_lane_idx",
                _index_field(self.origin_lane_idx, "origin_lane_idx"),
            )
        if self.dest_lane_idx is not None:
            object.__setattr__(
                self,
                "dest_lane_idx",
                _index_field(self.dest_lane_idx, "dest_lane_idx"),
            )
        try:
            path = tuple(
                (_index_field(q, "cell q coordinate"), _index_field(r, "cell r coordinate"))
                for q, r in self.cell_path
            )
        except (TypeError, ValueError) as exc:
            raise TypeError("column cells must be integer (q, r) pairs") from exc
        object.__setattr__(self, "cell_path", path)
        object.__setattr__(self, "claims", frozenset(self.claims))
        if len(self.cell_path) < 2:
            raise ValueError("a column path must contain at least two cells")


@dataclass(frozen=True, slots=True)
class SearchSettings:
    """Objective and optional threshold for bounded route discovery.

    Attributes
    ------------
    - model (CostModel): physical ground/air objective weights.
    - epsilon (float): finite positive comparison tolerance.
    - target_cost (float | None): optional cost threshold; None seeks the best route.
    - improvement_guard (Callable | None): optional extra numerical check on physical
      and reservation costs before an early return, supplied by an optimizer adapter.
    - gain_stop (float): optional early-return threshold on the full-price gain upper
      bound, in objective points. Zero disables this incomplete pricing exit.
    - max_routes (int): maximum number of spatially distinct improving routes to collect.
    - max_spatial_overlap (float): maximum interior-cell Jaccard overlap in ``(0, 1]`` for
      extra spatially distinct routes.
    - extra_route_expansions (int): additional A* expansions after the first eligible route
      when ``max_routes > 1`` (under both early-return and full-search modes).
    """

    model: CostModel = CostModel()
    epsilon: float = 1e-6
    target_cost: float | None = None
    improvement_guard: Callable[[float, float], bool] | None = field(default=None, compare=False)
    gain_stop: float = 0.0
    max_routes: int = 1
    max_spatial_overlap: float = 0.65
    extra_route_expansions: int = 256

    def __post_init__(self) -> None:
        """Reject invalid numerical stopping controls before entering native code."""
        if any(not math.isfinite(weight) or weight <= 0.0
               for weight in (self.model.ground_weight, self.model.air_weight)):
            raise ValueError("physical cost weights must be finite and positive")
        if not math.isfinite(self.model.altitude_per_s) or self.model.altitude_per_s < 0.0:
            raise ValueError("altitude cost weight must be finite and nonnegative")
        if not math.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")
        if self.target_cost is not None and not math.isfinite(self.target_cost):
            raise ValueError("target_cost must be finite or None")
        if not math.isfinite(self.gain_stop) or self.gain_stop < 0.0:
            raise ValueError("gain_stop must be finite and nonnegative")
        if isinstance(self.max_routes, bool) or operator.index(self.max_routes) < 1:
            raise ValueError("max_routes must be a positive integer")
        object.__setattr__(self, "max_routes", operator.index(self.max_routes))
        if isinstance(self.extra_route_expansions, bool) or operator.index(self.extra_route_expansions) < 0:
            raise ValueError("extra_route_expansions must be a nonnegative integer")
        object.__setattr__(self, "extra_route_expansions", operator.index(self.extra_route_expansions))
        if (isinstance(self.max_spatial_overlap, bool)
                or not math.isfinite(self.max_spatial_overlap)
                or not (0.0 < float(self.max_spatial_overlap) <= 1.0)):
            raise ValueError("max_spatial_overlap must be finite and in (0, 1]")
        object.__setattr__(self, "max_spatial_overlap", float(self.max_spatial_overlap))

    def accepts(self, physical_cost: float, reservation_cost: float) -> bool:
        """Apply an adapter's optional extra check without changing route ranking."""
        return self.improvement_guard is None or self.improvement_guard(physical_cost, reservation_cost)
