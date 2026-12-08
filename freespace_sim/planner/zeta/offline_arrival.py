"""Persist the unpriced arrival bound as spatial data and one clock-relative period."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np

from ...volumes import column_dwell_s
from .arrival_bound import (
    _ArrivalClock,
    _ArrivalSpatial,
    _arrival_clock,
    _arrival_spatial,
    _finish_geometry,
    _window_rows,
)
from .bound import _fraction_down

if TYPE_CHECKING:
    from .search import ZetaGraph


@dataclass(slots=True)
class ArrivalTemplate:
    """Unpriced distance bounds and period offsets for a fixed spatial flight definition.

    Attributes
    ------------
    - spatial (_ArrivalSpatial): graph-specific distance/speed data and operation counts.
    - footprints (frozenset): exact destination row prefixes for a nonempty hover.
    - dt, delta (float): reservation period and bound-bin width, in seconds.
    - firsts, stops (np.ndarray): guaranteed row ranges at each bin phase in period zero;
      empty when a whole-period shift cannot represent the grid.
    - grid_den, full_den (int): denominators for exact grid and dwell arithmetic.
    - clearance (float): smallest distance to a period boundary over all end phases.
    - hover, climb (float): the two additions used by the canonical endpoint clock.
    """

    spatial: _ArrivalSpatial
    footprints: frozenset[tuple[object, ...]]
    dt: float
    delta: float
    firsts: np.ndarray
    stops: np.ndarray
    grid_den: int
    full_den: int
    clearance: float
    hover: float
    climb: float


def build_template(graph: ZetaGraph) -> ArrivalTemplate | None:
    """Prepare one period of destination-occupancy offsets without reading departure time.

    Parameters
    ------------
    - graph (ZetaGraph): static spatial graph with the caller's checked configuration.

    Return
    --------
    - output (ArrivalTemplate | None): serializable static state or None for an
      unsupported spatial graph. It contains no request clock, prices or search state.
    """
    spatial = _arrival_spatial(graph, None)
    if spatial is None:
        return None
    cfg, fg = graph.cfg, graph.fg
    dt, delta = cfg.dt_s, min(1.0, cfg.dt_s / 4.0)
    hover = cfg.hover_time_s
    climb = column_dwell_s(fg.request.dest, fg.dest_terminal, cfg, fg.levels[0])
    if not all(math.isfinite(v) and v >= 0.0 for v in (hover, climb)) or delta <= 0.0:
        return None
    period, bin_width, hover_time, climb_time = map(Fraction, (dt, delta, hover, climb))
    phases = period / bin_width
    firsts = stops = np.empty(0, dtype=np.int64)
    clearance = 0.0
    if phases.denominator == 1 and phases <= 4096:
        count = int(phases)
        windows = _window_rows(graph, 0, delta, count, None)
        assert windows is not None
        _, firsts, stops = windows
        dwell = hover_time + climb_time
        distances = [dwell]
        for i in range(count):
            remainder = (i * bin_width + dwell) % period
            distances.append(min(remainder, period - remainder))
        clearance = _fraction_down(min(distances))
    grid_den = max(period.denominator, bin_width.denominator)
    full_den = max(grid_den, hover_time.denominator, climb_time.denominator)
    footprints = frozenset(row[:-1] for row in graph.rows(graph.endpoint(False, 0.0)))
    return ArrivalTemplate(
        spatial, footprints, dt, delta, firsts, stops, grid_den, full_den, clearance, hover, climb
    )


def _shift_is_exact(template: ArrivalTemplate, clock: _ArrivalClock) -> bool:
    """Check that all boundary decisions match the canonical two floating additions."""
    if not template.firsts.size:
        return False
    largest = max(abs(clock.first_bin), abs(clock.first_bin + clock.bins), len(template.firsts))
    # Bound all intermediate bin/row boundaries and endpoint additions, including
    # adjacent candidates compared by _periods_overlapping. A common binary
    # denominator then establishes exact representability below 2**53 units.
    scale = (
        largest * Fraction(clock.delta)
        + Fraction(template.hover)
        + Fraction(template.climb)
        + 2 * Fraction(template.dt)
        + 1
    )
    if scale * template.grid_den >= 2**53:
        return False
    if scale * template.full_den < 2**53:
        return True
    # The grid arithmetic is exact. Unless both additions are also exact,
    # a strict separation from all grid boundaries must cover both roundoffs.
    return 4 * math.ulp(float(scale)) < template.clearance


def bind_template(
    graph: ZetaGraph, template: ArrivalTemplate | None, *, deadline: float | None = None
) -> None:
    """Bind an identified spatial template to this request's actual departure window.

    Parameters
    ------------
    - graph (ZetaGraph): flight with the same spatial identity, grid and speed settings;
      the cache reader verifies identity before calling. Its clock may differ.
    - template (ArrivalTemplate | None): a record returned by build_template.
    - deadline (float | None): cutoff for loading a usable bound during pricing.

    Return
    --------
    - output (None): publishes a complete arrival table on success.
    """
    if template is None or (deadline is not None and time.perf_counter() >= deadline):
        return
    clock = _arrival_clock(graph, template.spatial)
    if clock is None:
        return
    if graph.cfg.dt_s != template.dt or clock.delta != template.delta:
        raise ValueError("offline arrival template clock geometry mismatch")
    footprints = None
    if _shift_is_exact(template, clock):
        bins = np.arange(clock.first_bin, clock.first_bin + clock.bins, dtype=np.int64)
        # A row anchored at departure is translated by the departure's integer
        # period. Dividing absolute bin indices by phases performs both translations.
        cycles, phases = np.divmod(bins, len(template.firsts))
        arrays = (
            bins * clock.delta,
            cycles + template.firsts[phases],
            cycles + template.stops[phases],
        )
        if template.footprints and (template.hover > 0.0 or template.climb > 0.0):
            # The shift proof includes separation from zero dwell at runtime.
            # Spatial prefixes depend only on the shape and terminal identity.
            footprints = template.footprints
    else:
        arrays = _window_rows(graph, clock.first_bin, clock.delta, clock.bins, deadline)
        if arrays is None:
            return
    _finish_geometry(graph, template.spatial, clock, arrays, deadline, footprints)
