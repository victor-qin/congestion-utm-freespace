"""READ OUT (cross-run) — a comparison table over a filtered run set, from the shared index.

Reads ``results/index.parquet``, filters to a run set (``--tag`` is the batch join key), and prints a
table grouped by a chosen key (``--by``, default ``planner``) averaged across seeds: acceptance,
denial, delay, detour, utilization, search time after warm-up (``search_s``), per-flight solve time,
inclusive simulation time (``wall_seconds``), and verification. The free-space analog of the old
``compare_planners`` print loop — but it reads persisted runs, so it never re-simulates.

    bash experiments/batch/compare_planners.sh mycmp     # executes the runs (tag=cmp_mycmp)
    uv run python -m experiments.readouts.compare --tag cmp_mycmp
    uv run python -m experiments.readouts.compare --tag cmp_mycmp --csv results/cmp.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from freespace_sim import runs

_AGG = {
    "n_accepted": "mean", "n_denied": "mean", "denial_rate": "mean",
    "mean_total_delay_s": "mean", "mean_air_detour_m": "mean", "mean_cost": "mean",
    "airspace_utilization": "mean", "search_s": "mean", "mean_solve_time_s": "mean", "wall_seconds": "mean",
    "verified": "all",
    # steady-state twin — present on runs saved after the window feature landed; the
    # `if k in df.columns` filter below silently drops them for older index rows.
    "steady_mean_total_delay_s": "mean", "steady_p95_total_delay_s": "mean",
    "steady_throughput_per_h": "mean", "steady_denial_rate": "mean",
}


def main() -> None:
    """Load the run index, filter to the ``--tag``/``--scenario`` set, and print (and CSV-write) a
    table of per-run metrics grouped by ``--by`` and averaged across seeds."""
    p = argparse.ArgumentParser(description="Comparison table over a filtered run set (cross-run).")
    p.add_argument("--tag", default=None, help="filter to a batch's runs (the join key)")
    p.add_argument("--scenario", default=None)
    p.add_argument("--by", default="planner", help="grouping key (default: planner)")
    p.add_argument("--csv", default=None, help="also write the table to this CSV path")
    p.add_argument("--root", default="results")
    args = p.parse_args()

    idx = runs.load_index(args.root)
    if idx.empty:
        raise SystemExit(f"no index at {args.root}/index.parquet — run some scenarios first")
    df = idx
    if args.tag is not None:
        df = df[df["tag"] == args.tag]
    if args.scenario is not None:
        df = df[df["scenario"] == args.scenario]
    if df.empty:
        raise SystemExit("no runs match the given --tag/--scenario filter")

    # index.parquet is appended to over time, so one file can hold rows written under different metric
    # definitions. Averaging across them yields a number describing no run — airspace_utilization
    # changed denominator for EVERY scenario at version 2. Say so rather than quietly blending.
    if "metrics_version" in df.columns:
        seen = sorted(df["metrics_version"].dropna().unique())
        unversioned = int(df["metrics_version"].isna().sum())
        if len(seen) + (1 if unversioned else 0) > 1:
            print(f"WARNING mixing metrics_version {seen}"
                  f"{f' + {unversioned} unversioned (pre-v2) rows' if unversioned else ''} — "
                  "airspace_utilization and the steady_* columns are NOT comparable across versions; "
                  "filter to one version or re-run the older points.")

    cols = {k: v for k, v in _AGG.items() if k in df.columns}
    groups = df.groupby(args.by)
    table = groups.agg(cols)
    table.insert(0, "n_runs", groups.size())
    if "search_s" in cols and df["search_s"].isna().any():
        table.insert(1, "n_search_timed", groups["search_s"].count())
    with pd.option_context("display.float_format", lambda x: f"{x:.3f}"):
        print(table.to_string())
    # persist alongside the set's other cross-run artifacts (sweeps/<label>/), plus optional --csv
    label = args.tag or args.scenario or "all"
    csv_path = Path(args.csv) if args.csv else runs.sweep_dir(label, args.root) / "compare.csv"
    table.to_csv(csv_path)
    print(f"\nwrote {csv_path}")


if __name__ == "__main__":
    main()
