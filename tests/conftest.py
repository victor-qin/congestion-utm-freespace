"""Shared pytest hooks for controller cache pre-warming and xdist worker isolation."""

from __future__ import annotations

import os

_WORKER_THREAD_DEFAULTS: tuple[tuple[str, str], ...] = (
    ("COLGEN_GUROBI_THREADS", "1"),
    ("OMP_NUM_THREADS", "1"),
    ("OPENBLAS_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("VECLIB_MAXIMUM_THREADS", "1"),
    ("NUMBA_NUM_THREADS", "1"),
)


def _apply_worker_thread_defaults() -> None:
    """Cap implicit solver, BLAS, and Numba thread pools to 1 inside xdist workers."""
    for name, value in _WORKER_THREAD_DEFAULTS:
        os.environ.setdefault(name, value)


# Must run before numpy, scipy, or numba are imported in the worker process so C/LLVM
# thread pools observe the 1-thread cap at library initialization time.
if "PYTEST_XDIST_WORKER" in os.environ:
    _apply_worker_thread_defaults()

from dataclasses import replace  # noqa: E402
import importlib.util  # noqa: E402
import sys  # noqa: E402
from typing import Any  # noqa: E402
import warnings  # noqa: E402

import pytest  # noqa: E402


@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node: Any) -> None:
    """Forward the controller's active ``--dist`` mode into each spawned xdist worker."""
    node.workerinput["dist"] = node.config.option.dist


def _warm_zeta_numba_kernels() -> None:
    """
    Compile every ``@njit(cache=True)`` helper in ``freespace_sim.planner.zeta`` to disk.

    Parameters
    ------------
    - None: Uses a tiny four-cell synthetic flight graph across cached and uncached modes.

    Return
    --------
    - output (None): Populates on-disk Numba cache artifacts before workers spawn.
    """
    import numpy as np

    from freespace_sim.config import SimConfig
    from freespace_sim.planner import hexgrid as hg
    from freespace_sim.planner.colgen.network import (
        RowIndex,
        StaticTerminalCatalog,
        build_flight_graph,
    )
    from freespace_sim.planner.colgen.params import ColGenParams
    from freespace_sim.planner.colgen.zeta import ZetaGraph, ZetaOptions, price_zeta
    from freespace_sim.planner.zeta import arrival_bound, bound, endpoint_dp, hub_distance
    from freespace_sim.types import FlightRequest, vec

    cfg = SimConfig(
        planner="colgen",
        flight_levels_m=(100.0,),
        airspace_ceiling_m=125.0,
        region_size_m=(20_000.0, 20_000.0),
        terminal_airspace_always_active=True,
        max_ground_delay_s=8.0,
        max_detour_factor=2.0,
    )
    radius = hg.circumradius(cfg)
    origin = vec(*hg.hex_center(0, 0, radius), cfg.ground_level_m)
    destination = vec(*hg.hex_center(2, 0, radius), cfg.ground_level_m)
    request = FlightRequest(9, origin, destination, 0.0, 0.0)
    params = ColGenParams(solver="highs", n_pricing_workers=0, max_air_overrun_hops=1)
    catalog = StaticTerminalCatalog((), cfg)
    fg = replace(
        build_flight_graph(request, cfg, catalog, params),
        corridor_cells=frozenset({(0, 0), (1, 0), (1, -1), (2, 0)}),
        max_air_hops=3,
    )
    bounds = ("arrival", "resource", "selected", "crossing")
    for cache_on, persistent in ((False, False), (True, False), (True, True)):
        options = ZetaOptions(
            backend="compiled",
            lazy_successors=True,
            compiled_loop=False,
            completion_bounds=bounds,
            timed_cache_bytes=4_194_304 if cache_on else 0,
            leg_cache=persistent,
            persistent_timing_cache=persistent,
            history_dominance=True,
            expire_history=True,
        )
        zg = ZetaGraph(fg, cfg, RowIndex(), options)
        seed = price_zeta(zg, {}, 0.0, params)
        duals = {row: 2.0 for row in seed.column.claims}
        price_zeta(zg, duals, 0.0, params)
        if persistent:
            price_zeta(zg, duals, 0.0, params)
    arrival_bound._bin_index_kernel(0.0, 1.0)
    arrival_bound._ulp(1.0)
    bound.future_paid_units(
        np.zeros(1, np.int64),
        np.zeros(1, np.int64),
        np.zeros(1, np.float64),
        0.0,
    )
    endpoint_dp.warm_endpoint_dp()
    hub_distance.warm_hub_distance()


def _prewarm_compiled_caches() -> None:
    """
    Pre-warm Cython and Numba caches once on the controller before tests or workers start.

    Parameters
    ------------
    - None: Checks optional ``Cython`` and ``numba`` availability in the current environment.

    Return
    --------
    - output (None): Ensures ``.so``, ``.nbi``, and ``.nbc`` artifacts exist outside deadlines.
    """
    if sys.platform in ("darwin", "linux") and importlib.util.find_spec("Cython") is not None:
        from freespace_sim.planner.zeta.native import prepare_compiled_loop

        prepare_compiled_loop()

    try:
        import numba  # noqa: F401
    except ImportError:
        return

    from freespace_sim.config import SimConfig
    from freespace_sim.planner import get_planner
    from freespace_sim.planner.colgen import bootstrap_kernel, dp_kernel
    from freespace_sim.planner.colgen.master import warm_master_kernels
    from freespace_sim.planner.hexgrid import warm_rasterizer

    warm_rasterizer(SimConfig())
    get_planner("sipp")
    dp_kernel.warm_kernel()
    bootstrap_kernel.warm_kernel()
    warm_master_kernels()
    _warm_zeta_numba_kernels()


@pytest.hookimpl(tryfirst=True)
def pytest_cmdline_main(config: pytest.Config) -> None:
    """
    Default ``pytest -n <N>`` to item-level ``loadgroup`` scheduling unless ``--dist`` was set.

    Parameters
    ------------
    - config (pytest.Config): Active pytest configuration prior to xdist's CLI normalization.

    Return
    --------
    - output (None): Mutates ``config.option.dist`` in place only for parallel runs with no
      explicit ``--dist`` or ``-d`` flag.
    """
    if hasattr(config, "workerinput"):
        return
    numprocesses = getattr(config.option, "numprocesses", None)
    if numprocesses and not config.getoption("usepdb", False):
        if getattr(config.option, "dist", "no") == "no" and not getattr(
            config.option, "distload", False
        ):
            config.option.dist = "loadgroup"
        # pytest-xdist 3.8 LoadScopeScheduling/LoadGroupScheduling hangs when replacing a crashed
        # worker after the initial workqueue has drained; fail fast unless explicitly overridden.
        if getattr(config.option, "maxworkerrestart", None) is None:
            config.option.maxworkerrestart = "0"


def pytest_configure(config: pytest.Config) -> None:
    """
    Enable ``loadgroup`` item suffixing on xdist workers when the controller defaulted ``--dist``.

    Parameters
    ------------
    - config (pytest.Config): Controller or worker pytest configuration.

    Return
    --------
    - output (None): Sets ``config.option.loadgroup`` on workers receiving ``dist="loadgroup"``.
    """
    if hasattr(config, "workerinput") and config.workerinput.get("dist") == "loadgroup":
        config.option.loadgroup = True


@pytest.hookimpl(tryfirst=True)
def pytest_sessionstart(session: pytest.Session) -> None:
    """
    Warm compiled artifacts on the controller before ``DSession`` spawns worker processes.

    Parameters
    ------------
    - session (pytest.Session): Active controller or worker pytest session.

    Return
    --------
    - output (None): Skips worker processes and ``--collect-only`` invocations; degrades to a
      warning if an optional compiler toolchain fails so unrelated tests can still run.
    """
    if hasattr(session.config, "workerinput") or session.config.getoption("collectonly", False):
        return
    try:
        _prewarm_compiled_caches()
    except Exception as exc:  # pragma: no cover - defensive fallback for partial toolchains
        warnings.warn(
            f"Controller compiled-cache pre-warm skipped after error: {exc!r}",
            RuntimeWarning,
            stacklevel=1,
        )


_ISOLATED_WORKER_HOST_ENV: tuple[str, ...] = (
    "COLGEN_WORKER_HOSTS",
    "COLGEN_WORKER_LAUNCHER",
    "SLURM_JOB_NUM_NODES",
    "SLURM_NNODES",
    "SLURM_JOB_NODELIST",
    "SLURM_NODELIST",
    "SLURMD_NODENAME",
    "SLURM_JOB_ID",
    "SLURM_PROCID",
)


@pytest.fixture(autouse=True)
def _isolate_worker_host_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate tests from outer Slurm or multi-host worker overrides unless explicitly set."""
    for name in _ISOLATED_WORKER_HOST_ENV:
        monkeypatch.delenv(name, raising=False)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """
    Schedule ``@pytest.mark.slow`` items first inside xdist workers to prevent tail stragglers.

    Parameters
    ------------
    - config (pytest.Config): Active controller or worker pytest configuration.
    - items (list[pytest.Item]): Collected test items mutated identically across all workers.

    Return
    --------
    - output (None): Reorders ``items`` in place only inside xdist workers, leaving plain
      serial ``pytest`` execution order unchanged.
    """
    if hasattr(config, "workerinput"):
        items.sort(key=lambda item: 0 if item.get_closest_marker("slow") is not None else 1)
