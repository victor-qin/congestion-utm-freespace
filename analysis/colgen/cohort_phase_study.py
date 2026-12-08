"""Measure a fixed cohort with private cold caches and four warm, fresh processes."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import tempfile
import time


def run_study(argv: list[str]) -> None:
    """Run the same cohort once cold, then in off/on/on/off timing-probe order.

    Parameters
    ------------
    - argv (list[str]): normal full-cohort arguments, including a fresh output path.

    Return
    --------
    - output (None): write the launcher timings, individual reports and probe events.
    """
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     epilog="Other arguments are passed to experiments.colgen_full_cohort.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pricing", required=True, choices=("dp", "zeta"))
    args, shared = parser.parse_known_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    directory = args.out.parent / args.out.stem
    directory.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.pop("COHORT_PHASE_STUDY", None)
    native_base = Path(env.get("ZETA_LOOP_CACHE_DIR", Path.home() / ".cache/freespace-sim/zeta-loop"))
    numba_base = Path(env.get("NUMBA_CACHE_DIR", tempfile.gettempdir()))
    native_base.mkdir(parents=True, exist_ok=True)
    numba_base.mkdir(parents=True, exist_ok=True)
    record = {
        "host": socket.gethostname(), "machine": platform.machine(), "python": sys.version,
        "cpu_count": os.cpu_count(), "allocation": env.get("SLURM_CPUS_ON_NODE"),
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "arguments": shared, "native_base": str(native_base), "numba_base": str(numba_base),
        "runs": [],
    }
    with tempfile.TemporaryDirectory(dir=native_base, prefix="phase-") as native, \
            tempfile.TemporaryDirectory(dir=numba_base, prefix="phase-") as numba:
        env.update(ZETA_LOOP_CACHE_DIR=native, NUMBA_CACHE_DIR=numba)
        for name in ("cold-on", "warm-off-1", "warm-on-1", "warm-on-2", "warm-off-2"):
            env["COHORT_PHASE_TRACE"] = "1" if "-on" in name else "0"
            command = [sys.executable, "-m", "experiments.colgen_full_cohort", *shared,
                       "--pricing", args.pricing, "--out", str(directory / f"{name}.json")]
            print(json.dumps({"arm": name, "start_epoch": time.time()}), flush=True)
            start = time.monotonic_ns()
            result = subprocess.run(command, env=env)
            end = time.monotonic_ns()
            record["runs"].append({"arm": name, "start_ns": start, "end_ns": end,
                                   "wall_s": (end - start) * 1e-9, "returncode": result.returncode})
            record["native_metadata"] = {
                file.name: json.loads(file.read_bytes()) for file in Path(native).glob("*.json")
            }
            record["numba_artifacts"] = sum(1 for _ in Path(numba).rglob("*.nbc"))
            args.out.write_text(json.dumps(record, indent=2) + "\n")
            result.check_returncode()
    print(json.dumps({"study_finished_epoch": time.time()}), flush=True)


if __name__ == "__main__":
    run_study(sys.argv[1:])
