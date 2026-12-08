"""Small, independent inputs for warming the selected search method."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from freespace_sim.config import SimConfig
    from freespace_sim.planner.colgen.params import ColGenParams
    from freespace_sim.planner.zeta.planner import ZetaPlannerParams
    from freespace_sim.types import FlightRequest, Vec


def warm_case(
    cfg: SimConfig, params: ColGenParams | ZetaPlannerParams,
) -> tuple[SimConfig, list[FlightRequest], ColGenParams | ZetaPlannerParams]:
    """Build two crossing flights on the selected lattice with a bounded warm-up budget.

    Parameters
    ------------
    - cfg (SimConfig): configuration used for the real input.
    - params (ColGenParams | ZetaPlannerParams): selected solver settings.

    Return
    --------
    - output (tuple): warm-up configuration, two synthetic requests, and warm-up parameters.
    """
    from freespace_sim.planner import hexgrid as hg
    from freespace_sim.planner.colgen.params import ColGenParams
    from freespace_sim.types import FlightRequest, vec

    warm_cfg = replace(cfg, max_ground_delay_s=32.0, max_detour_factor=3.0)

    def point(q: int, r: int) -> Vec:
        """Place an endpoint at the center of a lattice cell."""
        return vec(*hg.hex_center(q, r, hg.circumradius(warm_cfg)), warm_cfg.ground_level_m)

    requests = [FlightRequest(0, point(-2, 0), point(2, 0), 0.0, 0.0),
                FlightRequest(1, point(0, -2), point(0, 2), 0.0, 0.0)]
    if isinstance(params, ColGenParams):
        warm_params = replace(params, n_pricing_workers=0, max_air_overrun_hops=1,
                              time_limit_s=60.0, ip_time_limit_s=5.0, ip_reserve_s=6.0)
    else:
        warm_params = replace(params, max_air_overrun_hops=1, time_limit_s=60.0)
    return warm_cfg, requests, warm_params
