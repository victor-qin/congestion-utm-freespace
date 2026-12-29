"""Shared route objective, in one place.

Every reduced cost, every admissible bound, and every master coefficient in column
generation is built from the same quantities: seconds of ground waiting, airborne holding, and
excess horizontal travel beyond the reference trajectory (the en-route detour ruler; see
context/figures/enroute_rulers.png).  Because a pricing bound IS the objective as far as
dominance is concerned, a weight that goes stale at even one call site fails silently: it
discards the true optimum while the search still reports it proved optimality.

:class:`CostModel` is therefore the single source of truth, and every site calls
:meth:`evaluate` rather than restating the sum.  Any future accelerated pricing path
inherits the same rule -- it may hold objective-agnostic arithmetic over pre-weighted
inputs, but never a second copy of the weights.

Term order is a byte-exact contract, not a preference.  ``evaluate`` sums ground, then
hold, then detour, left to right, matching the association the longhand expressions it
replaced used; at unit weights the multiplications are exact and the sum is bit-identical
to the prior code, which is what makes the (1.0, 1.0) default verifiable rather than merely
plausible.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

__all__ = ["CostModel", "DELAY_MODEL", "cost_model", "evaluate_cost", "level_altitude_s"]

_OMIT = object()


def _leg_climb_descent_m(z_m: float, ground_m: float) -> float:
    """Return mandatory climb-plus-descent vertical distance in metres for one leg at ``z_m``."""
    return 2.0 * max(0.0, z_m - ground_m)


def level_altitude_s(cfg: Any, level: int, *, legs: int = 1) -> float:
    """Return excess climb/descent seconds for cruising at ``level`` vs ``flight_levels_m[0]``.

    The mandatory climb and descent to ``cfg.flight_levels_m[0]`` is subtracted per leg
    (``legs * 2 * max(0, z0 - ground)``) and excluded from congestion cost, matching
    ``CostModel.intent_cost`` (whereas legacy itinerary-level helpers in ``metrics.py``
    subtract one leg's baseline per itinerary).

    Parameters
    ------------
    - cfg (Any): simulation config supplying ``flight_levels_m``, ``ground_level_m``, and
      ``climb_rate_mps``.
    - level (int): discrete flight-level index in ``[0, len(cfg.flight_levels_m))``.
    - legs (int): number of legs sharing this cruise level (1 one-way, 2 round-trip).

    Return
    --------
    - output (float): excess altitude-change seconds (``0.0`` when ``level == 0``).
    """

    levels = cfg.flight_levels_m
    if not 0 <= level < len(levels):
        raise ValueError(f"level {level} is outside [0, {len(levels)})")
    if legs < 1:
        raise ValueError(f"legs must be >= 1, got {legs}")
    if level == 0:
        return 0.0
    ground = float(cfg.ground_level_m)
    base_leg_m = _leg_climb_descent_m(float(levels[0]), ground)
    leg_m = _leg_climb_descent_m(float(levels[level]), ground)
    excess_m = max(0.0, legs * leg_m - legs * base_leg_m)
    return 0.0 if excess_m <= 0.0 else excess_m / float(cfg.climb_rate_mps)


@dataclass(frozen=True, slots=True)
class CostModel:
    """Weights turning (ground seconds, air seconds) into the quantity colgen minimises.

    ``ground_weight`` prices time held on the pad; ``air_weight`` prices time flown beyond
    the reference trajectory. Generated columns have no hover arcs. Translated intents
    may include airborne holds, which use the configured hover price.

    Attributes
    ------------
    - ground_weight (float): cost per second of ground delay.
    - air_weight (float): cost per second of excess horizontal travel.
    - hold_weight (float | None): cost per second of hovering; defaults to air_weight.
    - altitude_weight (float | None): cost per second of excess climb/descent above
      ``flight_levels_m[0]``; defaults to air_weight (1.0 on ``DELAY_MODEL``).
    """

    ground_weight: float = 1.0
    air_weight: float = 1.0
    hold_weight: float | None = None
    altitude_weight: float | None = None

    def __setstate__(self, state: Any) -> None:
        """Restore pickled state, defaulting pre-multi-level archives to ``altitude_weight=None``."""
        dict_state: dict[str, Any] | None = None
        slot_state: Any = state
        if (
            isinstance(state, tuple)
            and len(state) == 2
            and (state[0] is None or isinstance(state[0], dict))
            and (state[1] is None or isinstance(state[1], dict))
        ):
            dict_state, slot_state = state
        if dict_state:
            for key, value in dict_state.items():
                object.__setattr__(self, key, value)
        field_defaults = (
            ("ground_weight", 1.0),
            ("air_weight", 1.0),
            ("hold_weight", None),
            ("altitude_weight", None),
        )
        if isinstance(slot_state, dict):
            for key, value in slot_state.items():
                object.__setattr__(self, key, value)
        elif isinstance(slot_state, (list, tuple)):
            if len(slot_state) > len(field_defaults):
                raise ValueError("CostModel pickle state has too many positional fields")
            for (field_name, _default), value in zip(field_defaults, slot_state):
                object.__setattr__(self, field_name, value)
        for field_name, default in field_defaults:
            if not hasattr(self, field_name):
                object.__setattr__(self, field_name, default)

    @property
    def hover_per_s(self) -> float:
        """Preserve the common air price for callers supplying only two weights."""
        return self.air_weight if self.hold_weight is None else self.hold_weight

    @property
    def altitude_per_s(self) -> float:
        """Price excess climb/descent seconds above ``flight_levels_m[0]``."""
        return self.air_weight if self.altitude_weight is None else self.altitude_weight

    def evaluate(
        self,
        *,
        ground_s: float,
        air_hold_s: float = 0.0,
        air_detour_s: float = 0.0,
        altitude_s: float = 0.0,
    ) -> float:
        """The objective value of one trajectory, in the master's currency.

        Summed in the order (ground, hold, detour[, altitude]) so that at unit weights
        and ``altitude_s == 0.0`` the result is bit-identical to the prior longhand sum.
        """

        base = (
            self.ground_weight * ground_s
            + self.hover_per_s * air_hold_s
            + self.air_weight * air_detour_s
        )
        if altitude_s == 0.0:
            return base
        return base + self.altitude_per_s * altitude_s

    def intent_cost(self, intent: Any, cfg: Any) -> float:
        """Price translated trajectory metrics in this solve's objective units."""

        n_legs = 1 + len(getattr(intent, "leg_starts", ()) or ())
        base_leg_alt_m = _leg_climb_descent_m(
            float(cfg.flight_levels_m[0]), float(cfg.ground_level_m)
        )
        excess_alt_m = max(
            0.0, float(getattr(intent, "altitude_change_m", 0.0)) - n_legs * base_leg_alt_m
        )
        altitude_s = 0.0 if excess_alt_m <= 0.0 else excess_alt_m / float(cfg.climb_rate_mps)
        return evaluate_cost(
            self,
            ground_s=intent.ground_delay_s,
            air_hold_s=intent.air_hold_s,
            air_detour_s=intent.air_detour_m / cfg.nominal_speed_mps,
            altitude_s=altitude_s,
        )

    def reduced_cost(
        self, *, benefit: float, cost: float, dual_cost: float, pi_f: float
    ) -> float:
        """Pricing's objective: what one column is worth against the current duals."""

        return benefit - cost - dual_cost - pi_f


def evaluate_cost(
    model: CostModel,
    *,
    ground_s: float,
    air_hold_s: Any = _OMIT,
    air_detour_s: Any = _OMIT,
    altitude_s: float = 0.0,
) -> float:
    """Evaluate ``model.evaluate`` while omitting ``altitude_s`` when zero.

    Preserves omitted versus explicit ``air_hold_s`` and ``air_detour_s`` arguments and
    keeps single-level runs compatible with three-parameter ``CostModel.evaluate`` subclasses.

    Parameters
    ------------
    - model (CostModel): cost objective instance or subclass.
    - ground_s (float): ground delay seconds.
    - air_hold_s (float | object): optional airborne hover seconds.
    - air_detour_s (float | object): optional horizontal detour seconds.
    - altitude_s (float): excess climb/descent seconds above ``flight_levels_m[0]``.

    Return
    --------
    - output (float): objective cost returned by ``model.evaluate``.
    """

    if altitude_s == 0.0:
        if air_hold_s is _OMIT and air_detour_s is _OMIT:
            return model.evaluate(ground_s=ground_s)
        if air_hold_s is _OMIT:
            return model.evaluate(ground_s=ground_s, air_detour_s=air_detour_s)
        if air_detour_s is _OMIT:
            return model.evaluate(ground_s=ground_s, air_hold_s=air_hold_s)
        return model.evaluate(
            ground_s=ground_s, air_hold_s=air_hold_s, air_detour_s=air_detour_s
        )
    if air_hold_s is _OMIT and air_detour_s is _OMIT:
        return model.evaluate(ground_s=ground_s, altitude_s=altitude_s)
    if air_hold_s is _OMIT:
        return model.evaluate(
            ground_s=ground_s, air_detour_s=air_detour_s, altitude_s=altitude_s
        )
    if air_detour_s is _OMIT:
        return model.evaluate(
            ground_s=ground_s, air_hold_s=air_hold_s, altitude_s=altitude_s
        )
    return model.evaluate(
        ground_s=ground_s,
        air_hold_s=air_hold_s,
        air_detour_s=air_detour_s,
        altitude_s=altitude_s,
    )


#: The equal-weight objective: one second of ground delay costs the same as one second of
#: excess flight.  This is NOT the cost model the A* planner uses (config's
#: per-second weights), nor is it the colgen default -- ``ColGenParams.objective`` ships
#: ``"total_cost"``.  It stays the module default so every function taking
#: ``model: CostModel = DELAY_MODEL`` keeps its historical behaviour when called without
#: one, which is what the kernel-parity tests rely on.
#:
#: Reach for it deliberately, not by omission.  Equal weights make ``ground + flown``
#: invariant under a ground-for-air swap, so large sets of columns tie EXACTLY -- see
#: ``ColGenParams.objective`` for what that costs the pricing search.
DELAY_MODEL = CostModel(ground_weight=1.0, air_weight=1.0)


def cost_model(cfg: Any, params: Any = None) -> CostModel:
    """Resolve the objective for one solve.

    ``params.objective`` selects it; anything other than ``"total_cost"`` keeps the
    unweighted delay objective, so existing callers and every stored scenario behave
    exactly as before.

    Parameters
    ------------
    - cfg (Any): the sim config; read for ``cost_ground_delay_per_s`` /
      ``cost_air_lateral_per_s`` / ``cost_air_hold_per_s`` when ``"total_cost"`` is selected.
    - params (Any): the colgen params; ``params.objective`` picks the model, defaulting to the
      unweighted delay objective when ``params`` is ``None`` or the attribute is absent.

    Return
    --------
    - output (CostModel): :data:`DELAY_MODEL` for the delay objective, else a model carrying
      the config's ground, lateral, and hold weights. Raises ``ValueError`` for nonpositive weights.
    """

    objective = getattr(params, "objective", "total_delay")
    if objective != "total_cost":
        return DELAY_MODEL

    ground = float(cfg.cost_ground_delay_per_s)
    lateral = float(cfg.cost_air_lateral_per_s)
    hold = float(cfg.cost_air_hold_per_s)
    altitude = float(cfg.cost_altitude_change_per_s)
    if not (
        math.isfinite(ground)
        and math.isfinite(lateral)
        and math.isfinite(hold)
        and math.isfinite(altitude)
    ):
        raise ValueError("cost weights must be finite")
    if not (ground > 0.0 and lateral > 0.0 and hold > 0.0):
        raise ValueError("cost weights must be positive")
    if altitude < 0.0:
        raise ValueError("total_cost objective needs nonnegative cost_altitude_change_per_s")
    return CostModel(
        ground_weight=ground,
        air_weight=lateral,
        hold_weight=hold,
        altitude_weight=altitude,
    )
