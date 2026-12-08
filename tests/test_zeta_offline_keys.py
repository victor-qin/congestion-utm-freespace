"""Offline components share exactly the inputs needed by their numerical builders."""

import math
from dataclasses import fields, replace

import numpy as np
import pytest

from freespace_sim.planner.colgen.network import RowIndex, build_flight_graph
from freespace_sim.planner.colgen.zeta import ZetaGraph, ZetaOptions
from freespace_sim.planner.zeta.hub_distance import reverse_distances
from freespace_sim.planner.zeta.offline_keys import arrival_key, distance_key
from freespace_sim.types import Terminal
from .test_zeta_search import _cfg, _graph


def _template_values(graph: ZetaGraph) -> tuple:
    """Compare all static template fields, including the exact bin offsets."""
    pytest.importorskip("numba")
    from freespace_sim.planner.zeta.offline_arrival import build_template

    template = build_template(graph)
    assert template is not None
    values = (getattr(template, field.name) for field in fields(template))
    return tuple(v.tobytes() if isinstance(v, np.ndarray) else v for v in values)


@pytest.mark.parametrize(
    "config,options,dist_hit,arrival_hit",
    [
        pytest.param(
            {
                "seed": 42,
                "max_ground_delay_s": 16.0,
                "max_detour_factor": math.inf,
                "cost_air_lateral_per_s": 0.8,
            },
            {
                "turn_below_90": True,
                "max_labels": 700,
                "max_expansions": 500,
                "speed_fraction": 0.12,
            },
            True,
            True,
            id="demand-clock-price-and-search-settings",
        ),
        pytest.param({}, {"connection_radius_m": 481.0}, True, True, id="same-directed-offsets"),
        pytest.param({}, {"arrival_snap_s": 1.0}, True, False, id="effective-speed-range"),
        pytest.param({"dt_s": 8.0, "nominal_speed_mps": 15.0}, {}, True, False, id="same-pitch"),
        pytest.param(
            {"hover_time_s": 26.0, "climb_rate_mps": 10.0},
            {},
            True,
            False,
            id="same-total-dwell-different-clock-additions",
        ),
        pytest.param({"hover_radius_m": 90.0}, {}, True, False, id="customer-row-footprint"),
        pytest.param({"dt_s": 8.0}, {}, False, False, id="pitch"),
        pytest.param({}, {"forward_cruise": True}, False, False, id="directed-offsets"),
    ],
)
def test_keys_follow_resolved_flight_settings(config, options, dist_hit, arrival_hit) -> None:
    """Change demand and physical settings, and verify independently rebuilt records on hits."""
    cfg = _cfg(climb_rate_mps=5.0)
    opts = ZetaOptions(connection_mode="hex12")
    fg, _ = _graph(cfg, dest=(3, 0), overrun=1)
    original = ZetaGraph(fg, cfg, RowIndex(), opts)
    changed_cfg = replace(cfg, **config)
    changed_fg, params = _graph(changed_cfg, dest=(3, 0), overrun=1)
    request = replace(changed_fg.request, flight_id=95, t_request=78.0, t_departure=101.0)
    changed_fg = build_flight_graph(request, changed_cfg, (), params)
    changed = ZetaGraph(changed_fg, changed_cfg, RowIndex(), replace(opts, **options))

    assert (distance_key(original) == distance_key(changed)) == dist_hit
    assert (arrival_key(original) == arrival_key(changed)) == arrival_hit
    if dist_hit:
        for _, goal in original.destinations:
            assert reverse_distances(original, goal, None) == reverse_distances(changed, goal, None)
    if arrival_hit:
        assert _template_values(original) == _template_values(changed)


@pytest.mark.parametrize(
    "change,dist_hit",
    [
        ("allowed-cells", False),
        ("goal", False),
        ("length-budget", True),
        ("attachment", True),
    ],
)
def test_keys_follow_resolved_geometry(change: str, dist_hit: bool) -> None:
    """Distinguish a changed corridor or goal from arrival-only endpoint and length changes."""
    cfg = _cfg()
    fg, _ = _graph(cfg, dest=(3, 0), overrun=2)
    original = ZetaGraph(fg, cfg, RowIndex())
    if change == "allowed-cells":
        fg = replace(fg, corridor_cells=original.cells - {(1, 0)})
    elif change == "goal":
        fg = replace(fg, dest_cell=(2, 0))
    elif change == "length-budget":
        fg = replace(fg, max_air_hops=fg.max_air_hops + 1)
    elif change == "attachment":
        origin = fg.request.origin.copy()
        origin[0] += 0.5
        fg = replace(fg, request=replace(fg.request, origin=origin))
    changed = ZetaGraph(fg, cfg, RowIndex())
    assert (distance_key(original) == distance_key(changed)) == dist_hit
    assert arrival_key(original) != arrival_key(changed)
    assert _template_values(original) != _template_values(changed)


def test_terminal_rows_and_lane_order() -> None:
    """A renamed landing row splits the template while capacity and lane order can share it."""
    cfg = _cfg()
    fg, params = _graph(cfg, dest=(6, 0), overrun=1)

    def terminal_graph(terminal: Terminal, reverse: bool = False) -> ZetaGraph:
        """Build the same protected terminal under the requested identifier and lane order."""
        request = replace(fg.request, dest_terminal=terminal)
        flight = build_flight_graph(request, cfg, [(request.dest, terminal)], params)
        if reverse:
            flight = replace(flight, dest_lanes=flight.dest_lanes[::-1])
        return ZetaGraph(flight, cfg, RowIndex({terminal.id: terminal.capacity}))

    terminal = Terminal(("east", b"pad"), radius=80.0)
    original = terminal_graph(terminal)
    upgraded = terminal_graph(terminal._replace(capacity=2), reverse=True)
    renamed = terminal_graph(terminal._replace(id=("east", "pad")))
    assert distance_key(original) == distance_key(upgraded) == distance_key(renamed)
    assert arrival_key(original) == arrival_key(upgraded) != arrival_key(renamed)
    assert _template_values(original) == _template_values(upgraded) != _template_values(renamed)
    opaque = terminal_graph(terminal._replace(id=object()))
    assert distance_key(opaque) == distance_key(original)
    with pytest.raises(TypeError, match="unsupported offline arrival terminal identifier"):
        arrival_key(opaque)
