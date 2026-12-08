"""Optional parent-process timings for the fixed-input cohort diagnostic."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from functools import wraps
import sys
import time
from typing import Any


def install(emit: Callable[..., None]) -> Callable[[], None]:
    """Time actual cache, solver, and pool operations of an already imported cohort arm.

    Parameters
    ------------
    - emit (Callable): append a timestamped event with JSON-compatible keyword fields.

    Return
    --------
    - cleanup (Callable): restore the original functions. Spawned workers import unpatched
      modules. Durations are inclusive, so nested measurements can overlap.
    """
    cleanup = ExitStack()

    @contextmanager
    def span(phase: str, **fields: Any) -> Iterator[dict]:
        """Attach elapsed time and failure type to a completed call."""
        started = time.monotonic()
        try:
            yield fields
        except BaseException as error:
            fields["error"] = type(error).__name__
            raise
        finally:
            emit(phase, wall_s=time.monotonic() - started, **fields)

    def patch(owner: Any, name: str, replacement: Callable) -> None:
        """Restore inherited and directly assigned attributes to their original state."""
        if name in vars(owner):
            cleanup.callback(setattr, owner, name, getattr(owner, name))
        else:
            cleanup.callback(delattr, owner, name)
        setattr(owner, name, replacement)

    def time_calls(owner: Any, name: str, phase: str) -> None:
        """Record one interval per invocation without inspecting large solver arguments."""
        original = getattr(owner, name)

        @wraps(original)
        def measured(*args: Any, **kwargs: Any) -> Any:
            """Time the original operation and preserve its return value."""
            with span(phase):
                return original(*args, **kwargs)

        patch(owner, name, measured)

    native = sys.modules.get("freespace_sim.planner.zeta.native")
    if native is not None:
        run = native._run
        load = native._load
        built = False

        def run_command(command: list[str], deadline: float | None) -> str:
            """Distinguish compiler discovery, Cython translation, and binary compilation."""
            nonlocal built
            if command[-1] == "--version":
                phase = "native_compiler_version"
            elif command[1:3] == ["-m", "cython"]:
                phase = "native_cython"
            else:
                phase = "native_c_compiler"
                built = True
            with span(phase):
                return run(command, deadline)

        def load_binary(deadline: float | None) -> Any:
            """Classify a successful load from the actual compile command history."""
            nonlocal built
            built = False
            with span("native_load") as fields:
                result = load(deadline)
                fields.update(cache="built" if built else "hit", artifact=result[1][1])
                return result

        patch(native, "_run", run_command)
        patch(native, "_load", load_binary)
        time_calls(native, "_open_cache_lock", "native_cache_lock_open_and_wait")
        time_calls(native, "_import_artifact", "native_artifact_import")

    caching = sys.modules.get("numba.core.caching")
    dispatcher = sys.modules.get("numba.core.dispatcher")
    if caching is not None and dispatcher is not None:
        cache_load = caching.FunctionCache.load_overload
        compile_core = dispatcher._FunctionCompiler._compile_core

        def load_overload(cache: Any, sig: Any, target_context: Any) -> Any:
            """Measure disk-cache lookup and reconstruction when Numba requests a function."""
            func = cache._py_func
            with span("numba_cache_lookup", function=f"{func.__module__}.{func.__qualname__}",
                      signature=str(sig)) as fields:
                result = cache_load(cache, sig, target_context)
                fields["cache"] = "hit" if result is not None else "miss"
                return result

        def compile_function(compiler: Any, args: Any, return_type: Any) -> Any:
            """Measure actual compilation, including recursively compiled dependencies."""
            func = compiler.py_func
            with span("numba_compile", function=f"{func.__module__}.{func.__qualname__}",
                      signature=str(args)):
                return compile_core(compiler, args, return_type)

        patch(caching.FunctionCache, "load_overload", load_overload)
        patch(dispatcher._FunctionCompiler, "_compile_core", compile_function)

    master = sys.modules.get("freespace_sim.planner.colgen.master")
    if master is not None:
        create = master._gurobi_model
        model_count = 0

        def model(gp: Any, name: str) -> Any:
            """Time real master models, including default environment startup on first use."""
            nonlocal model_count
            model_count += 1
            with span("gurobi_model", model=name, ordinal=model_count):
                return create(gp, name)

        patch(master, "_gurobi_model", model)
        time_calls(master, "_gurobi_module", "gurobipy_import")
        for name in ("materialize_bindable_rows", "solve_lp", "select_duals", "solve_ip",
                     "round_heuristic"):
            time_calls(master.RestrictedMaster, name, "master_" + name)

    pool = sys.modules.get("freespace_sim.planner.colgen.zeta_pool")
    if pool is not None:
        for name in ("run_seed_sweep", "run_sweep"):
            time_calls(pool.ZetaPricingPool, name, "pool_" + name)
    return cleanup.close
