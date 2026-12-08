"""Isolate bytecode writes during real cohort startup, stopping before native preparation."""

from __future__ import annotations

import _thread
import importlib._bootstrap_external as loaders
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

_state: dict[str, Any] = {}


def begin_child() -> None:
    """Start the private bytecode policy and optional main-thread import measurements."""
    start = time.monotonic_ns()
    cpu = time.process_time_ns()
    root = os.path.realpath(os.getcwd()) + os.sep
    repo = (root + "experiments" + os.sep, root + "freespace_sim" + os.sep)
    cache = os.environ["COHORT_IMPORT_CACHE"] + os.sep
    project_cache = cache + "project" + os.sep
    observed = os.environ["COHORT_IMPORT_OBSERVE"] == "1"
    write = os.environ["COHORT_IMPORT_WRITE"] == "1"
    # The launcher sets -B to protect earlier imports before this private policy is active.
    sys.dont_write_bytecode = not write
    original_path = loaders.cache_from_source
    original_set = loaders.SourceFileLoader.set_data
    main_thread = _thread.get_ident()
    counts: dict[tuple[str, str], list[int]] = {}
    stack: list[list[int]] = []
    writes: dict[str, list[int]] = {}
    write_depth = 0

    def group(path: str) -> str:
        """Group source and cache operations by their path, including private redirects."""
        if path.startswith(repo) or path.startswith(project_cache):
            return "project"
        if "site-packages/" in path or "dist-packages/" in path:
            return "installed"
        return "stdlib_or_other"

    def private_path(path: str, *args: Any, **kwargs: Any) -> str:
        """Keep normal installed-cache reads and redirect project cache reads and writes."""
        if path.startswith(repo):
            path = project_cache + path[len(root):]
        return original_path(path, *args, **kwargs)

    def private_write(loader: Any, path: str, data: bytes, **kwargs: Any) -> None:
        """Preserve existing installed caches if a dependency needs a fresh bytecode file."""
        if not path.startswith(project_cache):
            path = cache + "external-writes/" + path.lstrip(os.sep)
        return original_set(loader, path, data, **kwargs)

    loaders.cache_from_source = private_path
    loaders.SourceFileLoader.set_data = private_write

    def watch(owner: Any, attr: str, label: str, path_of: Callable) -> None:
        """Partition nested loader wall time by subtracting complete child calls once."""
        original = getattr(owner, attr)

        def measured(*args: Any, **kwargs: Any) -> Any:
            """Measure the main import thread and pass through other threads untouched."""
            nonlocal write_depth
            if _thread.get_ident() != main_thread:
                return original(*args, **kwargs)
            before = time.monotonic_ns()
            cpu_before = time.thread_time_ns()
            path = path_of(args)
            phase = label
            if label == "read":
                phase = ("bytecode_read" if path.endswith(".pyc") else
                         "source_read" if path.endswith(".py") else "other_read")
            key = group(path), phase
            is_write = label in ("bytecode_write_setup", "bytecode_atomic_write")
            if is_write:
                write_depth += 1
            frame = [0, 0]
            stack.append(frame)
            failed = 0
            try:
                return original(*args, **kwargs)
            except BaseException:
                failed = 1
                raise
            finally:
                total = time.monotonic_ns() - before
                cpu_total = time.thread_time_ns() - cpu_before
                stack.pop()
                if stack:
                    stack[-1][0] += total
                    stack[-1][1] += cpu_total
                if is_write:
                    write_depth -= 1
                    if write_depth == 0:
                        row = writes.setdefault(key[0], [0, 0])
                        row[0] += 1
                        row[1] += total
                row = counts.setdefault(key, [0, 0, 0, 0])
                row[0] += 1
                row[1] += failed
                row[2] += total - frame[0]
                row[3] += cpu_total - frame[1]

        setattr(owner, attr, measured)

    if observed:
        watch(loaders, "_path_stat", "stat", lambda a: a[0])
        watch(loaders, "_write_atomic", "bytecode_atomic_write", lambda a: a[0])
        watch(loaders.FileLoader, "get_data", "read", lambda a: a[1])
        watch(loaders.SourceFileLoader, "set_data", "bytecode_write_setup", lambda a: a[1])
        watch(loaders.SourceLoader, "source_to_code", "source_compile", lambda a: a[2])
        watch(loaders.SourceLoader, "get_code", "get_code_other", lambda a: a[0].path)
        watch(loaders._LoaderBasics, "exec_module", "module_exec_other", lambda a: a[0].path)
        for attr in ("create_module", "exec_module"):
            watch(loaders.ExtensionFileLoader, attr, "extension_" + attr, lambda a: a[0].path)

    _state.update(start=start, cpu=cpu, counts=counts, writes=writes, observed=observed, write=write,
                  prefix=sys.pycache_prefix, module_count=len(sys.modules))


def finish_child(out: Path, flights: int) -> None:
    """Capture the pre-native boundary before writing a compact breakdown.

    Parameters
    ------------
    - out (Path): new child output file.
    - flights (int): number of requests actually rebuilt by the cohort runner.

    Return
    --------
    - output (None): writes one startup report, then the caller returns without solving.
    """
    end = time.monotonic_ns()
    cpu = time.process_time_ns()
    data = _state
    rows = [{"group": group, "operation": op, "calls": count, "errors": fails,
             "exclusive_wall_s": ns * 1e-9, "exclusive_thread_cpu_s": cpu_ns * 1e-9}
            for (group, op), (count, fails, ns, cpu_ns) in sorted(data["counts"].items())]
    wall = (end - data["start"]) * 1e-9
    report = {
        "start_ns": data["start"], "end_ns": end, "wall_s": wall,
        "cpu_s": (cpu - data["cpu"]) * 1e-9, "cpu_before_begin_s": data["cpu"] * 1e-9,
        "flights": flights, "observed": data["observed"], "write_enabled": data["write"],
        "modules_at_begin": data["module_count"], "modules_at_stop": len(sys.modules),
        "pycache_prefix": data["prefix"], "operations": rows,
        "write_union": {group: {"calls": n, "wall_s": ns * 1e-9}
                        for group, (n, ns) in data["writes"].items()},
        "outside_observed_operations_s": wall - sum(r["exclusive_wall_s"] for r in rows),
    }
    with out.open("x") as stream:
        json.dump(report, stream, indent=2)


def run_study(argv: list[str]) -> None:
    """Run fresh cohort interpreters with isolated project bytecode on the checkout filesystem.

    Parameters
    ------------
    - argv (list[str]): the standard single-Zeta cohort invocation and aggregate output path.

    Return
    --------
    - output (None): write per-child and aggregate timings, then remove private bytecode.
    """
    import argparse
    import socket
    import subprocess
    import tempfile

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     epilog="Other arguments are passed to experiments.colgen_full_cohort.")
    parser.add_argument("--pricing", required=True, choices=("zeta",))
    parser.add_argument("--out", type=Path, required=True)
    args, shared = parser.parse_known_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    directory = args.out.parent / args.out.stem
    directory.mkdir(parents=True, exist_ok=False)
    root = Path.cwd()
    if not (root / "experiments/colgen_full_cohort.py").is_file() or sys.pycache_prefix:
        raise RuntimeError("import study requires the checkout root and default pycache layout")
    env = os.environ.copy()
    env.pop("COHORT_IMPORT_STUDY", None)
    env.update(COHORT_IMPORT_CHILD="1", COHORT_PHASE_TRACE="0", COHORT_PHASE_STUDY="0")
    record = {"host": socket.gethostname(), "python": sys.version, "argv": argv,
              "checkout": str(root), "slurm_job": env.get("SLURM_JOB_ID"), "runs": []}
    arms = (("fresh-no-write-1", False, True), ("fresh-write", True, True),
            ("warm-unobserved", True, False), ("warm-observed", True, True),
            ("fresh-no-write-2", False, True))
    if env.get("COHORT_IMPORT_WRITE_FIRST") == "1":
        arms = (arms[1], arms[0], *arms[2:])
    numba_base = env.get("NUMBA_CACHE_DIR") or tempfile.gettempdir()
    with tempfile.TemporaryDirectory(prefix=".cohort-import-", dir=root) as temporary, \
            tempfile.TemporaryDirectory(prefix="cohort-import-", dir=numba_base) as numba:
        env["NUMBA_CACHE_DIR"] = numba
        record["numba_cache_base"] = numba_base
        for label, write, observe in arms:
            child_out = directory / (label + ".json")
            cache = Path(temporary) / ("written" if write else "never-written")
            env.update(COHORT_IMPORT_CACHE=str(cache), COHORT_IMPORT_WRITE=str(int(write)),
                       COHORT_IMPORT_OBSERVE=str(int(observe)))
            command = [sys.executable, "-B", "-m", "experiments.colgen_full_cohort",
                       *shared, "--pricing", args.pricing, "--out", str(child_out)]
            print(json.dumps({"import_arm": label, "start_epoch": time.time()}), flush=True)
            start = time.monotonic_ns()
            completed = subprocess.run(command, env=env)
            end = time.monotonic_ns()
            completed.check_returncode()
            report = json.loads(child_out.read_bytes())
            record["runs"].append({"arm": label, "launch_to_stop_s": (report["end_ns"] - start) * 1e-9,
                                   "launch_to_begin_s": (report["start_ns"] - start) * 1e-9,
                                   "stop_to_exit_s": (end - report["end_ns"]) * 1e-9, **report})
            args.out.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    run_study(sys.argv[1:])
