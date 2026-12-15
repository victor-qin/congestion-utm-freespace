"""Submit, track and fetch agent runs on MIT SuperCloud.

    uv run python -m experiments.supercloud doctor [--gpu]
    uv run python -m experiments.supercloud capacity [--nodes K] [--cores N] [--gpus G] [--json]
    uv run python -m experiments.supercloud submit --name NAME [--nodes K] --cores N --hours H [--gpus G]
        [--gurobi] [--env NAME=VALUE ...] -- experiments.run --scenario ... --no-progress
    uv run python -m experiments.supercloud status [RUN_ID ...]
    uv run python -m experiments.supercloud fetch RUN_ID
    uv run python -m experiments.supercloud cancel RUN_ID
    uv run python -m experiments.supercloud list

``submit`` ships the caller's worktree exactly as it is on disk, uncommitted edits included, as
a snapshot commit kept locally under ``refs/supercloud/<run_id>``. Nothing is committed to any
branch. The snapshot is extracted and rsynced to ``<remote_root>/runs/<run_id>``, so the cluster
needs no git. The runs ledger lives in the MAIN checkout's ``results/supercloud/``, which every
worktree shares; the submit lock lives next to the config, so it covers every clone on the
machine.

Settings and caps live outside the repo in ``~/.config/congestion-utm/supercloud.toml``, and
the caps belong to the user. Template:

    host = "supercloud"                            # ssh alias in ~/.ssh/config
    remote_root = "/home/gridsan/<user>/agent-runs"
    conda_env = "congestion-utm"                   # job runs ~/.conda/envs/<env>/bin/python
    allow_gurobi = true
    # SuperCloud's token-server licence (full academic); --gurobi jobs export it as GRB_LICENSE_FILE
    gurobi_license_file = "/state/partition1/llgrid/pkg/gurobi/gurobi1201/gurobi.lic"

    [caps]
    max_nodes_per_job = 4
    max_cores_per_job = 192
    max_gpus_per_job = 2
    max_hours_per_job = 48
    max_jobs = 8               # agent jobs running + pending (8 xeon-p8 nodes)
    max_cores_total = 384      # full 8-node xeon-p8 GrpTRES allocation; yield via `capacity`
    max_gpus_total = 4
"""

from __future__ import annotations

import argparse
import fcntl
import io
import json
import math
import os
import re
import secrets
import shlex
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import tomllib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from pathlib import Path

CONFIG_PATH = Path("~/.config/congestion-utm/supercloud.toml").expanduser()
# Beside the config rather than in a repo, so agents in different clones also serialize.
LOCK_PATH = CONFIG_PATH.with_name("supercloud.lock")
JOB_PREFIX = "agent-"
# experiments.colgen_four_round replays a fixed captured cohort for per-round colgen timing;
# experiments.colgen_full_cohort solves a fixed cohort to the end with DP or Zeta pricing.
ALLOWED_MODULES = ("experiments.run", "pytest", "experiments.colgen_four_round",
                   "experiments.colgen_full_cohort")
# Options that would make an allowed module load code other than the shipped snapshot, after
# the job's import check has already passed.
FORBIDDEN_OPTIONS = {"experiments.colgen_four_round": ("--source",)}
CPU_PARTITION = "xeon-p8"
GPU_PARTITION = "xeon-g6-volta"
PARTITION_CORES_PER_NODE = {CPU_PARTITION: 48, GPU_PARTITION: 40}
PARTITION_GPUS_PER_NODE = {CPU_PARTITION: 0, GPU_PARTITION: 2}
MAX_SNAPSHOT_FILE_BYTES = 20_000_000  # "20 MB" in the docs and error messages
REQUIRED_IMPORTS = ("numpy", "numba", "fcl", "pulp", "scipy", "pandas", "pyarrow", "trimesh")
OPTIONAL_IMPORTS = ("gurobipy", "cupy")

# No dots: every accepted name is then also a valid git ref component (no "..", ".lock", "x.").
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,40}$")
_ENV_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
# --env may override the job's thread-count and numba-cache defaults, but not the settings the
# tool relies on for correctness (GRB_LICENSE_FILE comes only from --gurobi, PYTHONPATH points at
# the snapshot) or what redirects which interpreter, packages, shared libraries or compiler
# load: the Zeta native loop runs the compiler named by CC and links with LDSHARED/LDFLAGS.
# Other PYTHON* variables, e.g. PYTHONHASHSEED, stay allowed.
_RESERVED_ENV = {"PATH", "HOME", "PYTHONHOME", "PYTHONPATH", "PYTHONSAFEPATH", "PYTHONUSERBASE",
                 "PYTHONNOUSERSITE", "PYTHONPLATLIBDIR", "PYTHONEXECUTABLE", "PYTHONSTARTUP",
                 "CC", "CXX", "CPP", "CFLAGS", "CXXFLAGS", "CPPFLAGS", "LDFLAGS", "LDSHARED"}
_RESERVED_ENV_PREFIXES = ("GRB_", "LD_", "DYLD_", "SLURM_")
# Slurm states in which a job still holds or waits for resources; sacct may briefly not know a
# job it has just accepted, hence "" and UNKNOWN.
_ACTIVE_STATES = {"", "UNKNOWN", "PENDING", "CONFIGURING", "RUNNING", "COMPLETING",
                  "REQUEUED", "RESIZING", "SUSPENDED"}
_PENDING_STATES = {"PENDING", "REQUEUED"}
_SQUEUE_CMD = "squeue -r -h -u \"$USER\" -o '%i|%j|%C:%D:%P|%b|%T'"
_NO_ROW = {"state": "UNKNOWN", "elapsed": "", "max_rss_gb": 0.0}
# Matches gpu:volta:2, gres:gpu:volta:2, gres/gpu:volta=2 and gpu:2 across Slurm versions.
_GPU_RE = re.compile(r"gpu(?::[A-Za-z0-9_-]+)?[:=](\d+)")
# Login-shell profiles may print to stdout, so remote output is read after this marker only.
_MARK = "__SUPERCLOUD_OUTPUT__"
# Module loads can leak these into the env's interpreter (see supercloud_array.sh); doctor
# clears them exactly as the job script does, so it tests the environment jobs get.
_CLEAN_PY = "unset PYTHONHOME PYTHONPATH; "
_REMOTE_TIMEOUT_S = 600
# Uploads create one file per shipped path; under runs/ the Lustre metadata server has taken
# ~2 s per create (2026-11-19), so a full worktree needs far more than 600 s. Only rsync gets
# this limit: ssh calls made while holding the submit lock keep the shorter one.
_UPLOAD_TIMEOUT_S = 3600
# sbatch answers in about a second; a short limit keeps the SIGTERM-held window short.
_SBATCH_TIMEOUT_S = 60
_LOCK_TIMEOUT_S = 300
_GPU_PROBE_WAIT_S = 600
_TOML_TYPES = {
    "str": (str,),
    "bool": (bool,),
    "int": (int,),
    "float": (int, float),
    "int | None": (int, type(None)),
}


class SuperCloudError(RuntimeError):
    """A SuperCloud operation was refused or failed; the message says why."""


class SubmitStateUnknown(SuperCloudError):
    """sbatch failed and Slurm could not be asked whether the job was queued anyway, so nothing
    the submit created is cleaned up."""


@dataclass(frozen=True)
class Caps:
    """
    Hard limits on agent jobs, set by the user in the config file.

    Per-job limits bound one submission. The totals bound all agent jobs (running plus pending)
    together, counted from the cluster queue at submit time; the user's own jobs are not counted.

    Attributes
    ------------
    - max_cores_per_job (int): maximum total CPU cores (`nodes * cores`) requested by a single job.
    - max_gpus_per_job (int): maximum GPUs requested by a single job.
    - max_hours_per_job (float): maximum wall-clock hours requested by a single job.
    - max_jobs (int): maximum concurrent running plus pending agent jobs.
    - max_cores_total (int): maximum total cores across all queued agent jobs.
    - max_gpus_total (int): maximum total GPUs across all queued agent jobs.
    - max_nodes_per_job (int | None): optional per-job node cap (>= 1) bounding ``--nodes``.
    """

    max_cores_per_job: int
    max_gpus_per_job: int
    max_hours_per_job: float
    max_jobs: int
    max_cores_total: int
    max_gpus_total: int
    max_nodes_per_job: int | None = None


@dataclass(frozen=True)
class SuperCloudConfig:
    """Connection settings and caps, read from ``CONFIG_PATH``."""

    host: str
    remote_root: str
    conda_env: str
    allow_gurobi: bool
    gurobi_license_file: str
    caps: Caps


@dataclass(frozen=True)
class JobRequest:
    """
    One job an agent asks for: a module from ``ALLOWED_MODULES``, its arguments, its resources,
    and extra environment variables (e.g. ``COLGEN_GUROBI_THREADS``) exported before it starts.
    """

    name: str
    module: str
    args: tuple[str, ...]
    cores: int
    gpus: int
    hours: float
    gurobi: bool = False
    env: tuple[tuple[str, str], ...] = ()
    nodes: int = 1

    @property
    def partition(self) -> str:
        """GPU jobs need the V100 nodes; every other job goes to the CPU nodes."""
        return GPU_PARTITION if self.gpus > 0 else CPU_PARTITION

    @property
    def total_cores(self) -> int:
        """Total CPU cores requested across all allocated nodes."""
        return self.nodes * self.cores


@dataclass(frozen=True)
class LiveJob:
    """
    A job for this user currently in the cluster queue, running or pending.

    Attributes
    ------------
    - job_id (str): Slurm job identifier (one element per line when ``squeue -r`` expands arrays).
    - name (str): Slurm job name (prefixed with ``JOB_PREFIX`` for jobs submitted by this tool).
    - cores (int): total allocated or requested CPU cores (``%C``).
    - gpus (int): total allocated or requested GPUs across ``nodes`` (``%b * %D``).
    - state (str): Slurm job state (e.g. ``RUNNING``, ``PENDING``, ``COMPLETING``).
    - nodes (int): allocated or minimum requested compute nodes (``%D``; defaults to 1).
    - partition (str): Slurm partition name (``%P``; empty when omitted in legacy 5-field lines).

    """

    job_id: str
    name: str
    cores: int
    gpus: int
    state: str
    nodes: int = 1
    partition: str = ""

    @property
    def is_agent(self) -> bool:
        """True when this job was submitted by ``experiments.supercloud``."""
        return self.name.startswith(JOB_PREFIX)

    @property
    def effective_partition(self) -> str:
        """Partition name, inferring ``xeon-g6-volta`` vs ``xeon-p8`` when ``partition`` is unset."""
        if self.partition:
            return self.partition
        return GPU_PARTITION if self.gpus > 0 else CPU_PARTITION

    def targets_partition(self, target: str) -> bool:
        """
        Check whether this job runs on or may schedule onto ``target`` (including ``-p p1,p2``).

        Parameters
        ------------
        - target (str): Slurm partition name to test against.

        Return
        --------
        - matches (bool): True when ``target`` matches ``partition`` or the inferred fallback.
        """
        if not self.partition:
            return (GPU_PARTITION if self.gpus > 0 else CPU_PARTITION) == target
        return target in {p.rstrip("*") for p in self.partition.split(",") if p}


@dataclass(frozen=True)
class QueueCapacity:
    """
    Live SuperCloud queue usage and remaining headroom for one user.

    Separates jobs submitted by ``experiments.supercloud`` from manual non-agent jobs under the
    same Slurm account so study drivers can fill ``[caps]`` (e.g. 8 concurrent 48-core jobs across
    the 8-node ``xeon-p8`` ``GrpTRES`` allocation) when uncontended and yield cores/GPUs
    automatically when manual user jobs are active on the target partition.

    Attributes
    ------------
    - caps (Caps): configured ``[caps]`` limits from ``supercloud.toml``.
    - agent_jobs (tuple[LiveJob, ...]): active (running or pending) agent jobs.
    - user_jobs (tuple[LiveJob, ...]): active (running or pending) non-agent user jobs.
    - slot_nodes (int): nodes per candidate job used to compute slot counts.
    - slot_cores_per_node (int): CPU cores per node used to compute slot counts.
    - slot_gpus (int): GPUs per candidate job used to compute slot counts.
    - cap_free_jobs (int): remaining agent job count under ``caps.max_jobs``.
    - cap_free_cores (int): remaining agent CPU cores under ``caps.max_cores_total``.
    - cap_free_gpus (int): remaining agent GPUs under ``caps.max_gpus_total``.
    - cap_slots (int): candidate jobs fitting strictly within ``[caps]`` (ignoring ``user_jobs``).
    - available_jobs (int): remaining yield-adjusted job count (clamped to available cores/GPUs).
    - available_cores (int): remaining cores on ``slot_partition`` bounded by ``cap_free_cores``.
    - available_gpus (int): remaining ``xeon-g6-volta`` GPUs bounded by ``cap_free_gpus``.
    - available_slots (int): candidate jobs fitting within ``[caps]`` and node-packed
      ``slot_partition`` capacity after yielding to active non-agent user jobs.

    """

    caps: Caps
    agent_jobs: tuple[LiveJob, ...]
    user_jobs: tuple[LiveJob, ...]
    slot_nodes: int
    slot_cores_per_node: int
    slot_gpus: int
    cap_free_jobs: int
    cap_free_cores: int
    cap_free_gpus: int
    cap_slots: int
    available_cores: int
    available_gpus: int
    available_slots: int
    available_jobs: int | None = None

    def __post_init__(self) -> None:
        """Derive ``available_jobs`` when omitted by direct dataclass callers."""
        if self.available_jobs is None:
            limit = min(self.cap_free_jobs, self.available_cores)
            if self.slot_gpus > 0:
                limit = min(limit, self.available_gpus)
            object.__setattr__(self, "available_jobs", limit)

    @property
    def slot_partition(self) -> str:
        """Target Slurm partition for the candidate slot."""
        return GPU_PARTITION if self.slot_gpus > 0 else CPU_PARTITION

    @property
    def agent_cores(self) -> int:
        """Total CPU cores held or requested by active agent jobs."""
        return sum(j.cores for j in self.agent_jobs)

    @property
    def agent_gpus(self) -> int:
        """Total GPUs held or requested by active agent jobs."""
        return sum(j.gpus for j in self.agent_jobs)

    @property
    def user_cores(self) -> int:
        """Total CPU cores held or requested across all active non-agent user jobs."""
        return sum(j.cores for j in self.user_jobs)

    @property
    def user_gpus(self) -> int:
        """Total GPUs held or requested across all active non-agent user jobs."""
        return sum(j.gpus for j in self.user_jobs)

    @property
    def partition_user_cores(self) -> int:
        """CPU cores held or requested by non-agent user jobs on ``slot_partition``."""
        target = self.slot_partition
        return sum(j.cores for j in self.user_jobs if j.targets_partition(target))

    @property
    def partition_user_gpus(self) -> int:
        """GPUs held or requested by non-agent user jobs on ``slot_partition``."""
        target = self.slot_partition
        return sum(j.gpus for j in self.user_jobs if j.targets_partition(target))

    @property
    def slot_total_cores(self) -> int:
        """Total CPU cores requested by one candidate slot across ``slot_nodes``."""
        return self.slot_nodes * self.slot_cores_per_node

    def to_dict(self) -> dict[str, object]:
        """
        Serialize queue usage, configured caps, and remaining headroom to a JSON-ready dictionary.

        Parameters
        ------------
        - None

        Return
        --------
        - payload (dict[str, object]): structured ``agent``, ``user``, ``caps``, ``slot``,
          ``cap_headroom`` and ``available`` fields.
        """
        return {
            "agent": {
                "jobs": len(self.agent_jobs),
                "running_jobs": sum(j.state == "RUNNING" for j in self.agent_jobs),
                "pending_jobs": sum(j.state in _PENDING_STATES for j in self.agent_jobs),
                "cores": self.agent_cores,
                "gpus": self.agent_gpus,
            },
            "user": {
                "jobs": len(self.user_jobs),
                "running_jobs": sum(j.state == "RUNNING" for j in self.user_jobs),
                "pending_jobs": sum(j.state in _PENDING_STATES for j in self.user_jobs),
                "cores": self.user_cores,
                "gpus": self.user_gpus,
                "partition_cores": self.partition_user_cores,
                "partition_gpus": self.partition_user_gpus,
            },
            "caps": {
                "max_nodes_per_job": self.caps.max_nodes_per_job,
                "max_cores_per_job": self.caps.max_cores_per_job,
                "max_gpus_per_job": self.caps.max_gpus_per_job,
                "max_hours_per_job": self.caps.max_hours_per_job,
                "max_jobs": self.caps.max_jobs,
                "max_cores_total": self.caps.max_cores_total,
                "max_gpus_total": self.caps.max_gpus_total,
            },
            "slot": {
                "partition": self.slot_partition,
                "nodes": self.slot_nodes,
                "cores_per_node": self.slot_cores_per_node,
                "total_cores": self.slot_total_cores,
                "gpus": self.slot_gpus,
            },
            "cap_headroom": {
                "jobs": self.cap_free_jobs,
                "cores": self.cap_free_cores,
                "gpus": self.cap_free_gpus,
                "slots": self.cap_slots,
            },
            "available": {
                "jobs": self.available_jobs,
                "cores": self.available_cores,
                "gpus": self.available_gpus,
                "slots": self.available_slots,
            },
        }

    def format_summary(self) -> str:
        """
        Format a concise human-readable readout of active jobs, caps, and available slots.

        Parameters
        ------------
        - None

        Return
        --------
        - summary (str): multi-line text summary for terminal output.
        """
        def _counts(group: tuple[LiveJob, ...]) -> str:
            """Format running/pending/other breakdown for a job tuple."""
            run = sum(j.state == "RUNNING" for j in group)
            pend = sum(j.state in _PENDING_STATES for j in group)
            other = len(group) - run - pend
            extra = f", {other} other" if other else ""
            return f"{len(group)} jobs ({run} running, {pend} pending{extra})"

        nodes_cap = (f"<={self.caps.max_nodes_per_job} nodes, "
                     if self.caps.max_nodes_per_job is not None else "")
        slot_shape = f"{self.slot_nodes}x{self.slot_cores_per_node} cores"
        if self.slot_gpus:
            slot_shape += f", {self.slot_gpus} GPUs"
        return "\n".join([
            f"agent active: {_counts(self.agent_jobs)}, "
            f"{self.agent_cores} cores, {self.agent_gpus} GPUs",
            f"user active:  {_counts(self.user_jobs)}, "
            f"{self.user_cores} cores, {self.user_gpus} GPUs",
            f"caps total:   {self.caps.max_jobs} jobs, {self.caps.max_cores_total} cores, "
            f"{self.caps.max_gpus_total} GPUs (per job: {nodes_cap}"
            f"<={self.caps.max_cores_per_job} cores, <={self.caps.max_gpus_per_job} GPUs)",
            f"cap headroom: {self.cap_free_jobs} jobs, {self.cap_free_cores} cores, "
            f"{self.cap_free_gpus} GPUs ({self.cap_slots} slots @ {slot_shape})",
            f"available:    {self.available_jobs} jobs, {self.available_cores} cores, "
            f"{self.available_gpus} GPUs "
            f"({self.available_slots} slots @ {slot_shape} on {self.slot_partition}, "
            f"yielding to user jobs)",
        ])


def _check_types(obj: object, path: Path) -> None:
    """Raise if a config field has the wrong TOML type, e.g. ``allow_gurobi = "false"``."""
    for field in fields(obj):
        value, allowed = getattr(obj, field.name), _TOML_TYPES.get(field.type)
        # bool is an int subclass, so `max_jobs = true` would otherwise pass as 1.
        if allowed and (not isinstance(value, allowed)
                        or (isinstance(value, bool) and bool not in allowed)):
            raise SuperCloudError(f"{path}: {field.name} = {value!r} must be a {field.type}")


def load_config(path: Path) -> SuperCloudConfig:
    """
    Read and validate the user's SuperCloud settings and caps.

    Parameters
    ------------
    - path (Path): TOML file in the format shown in this module's docstring.

    Return
    --------
    - config (SuperCloudConfig): parsed settings; raises SuperCloudError if missing or malformed.
    """
    if not path.exists():
        raise SuperCloudError(f"no config at {path}; ask the user (template: experiments/supercloud.py)")
    try:
        raw = tomllib.loads(path.read_text())
        cfg = SuperCloudConfig(caps=Caps(**raw.pop("caps")), **raw)
    except (tomllib.TOMLDecodeError, KeyError, TypeError) as exc:
        raise SuperCloudError(f"{path} is malformed: {exc!r}") from exc
    _check_types(cfg, path)
    _check_types(cfg.caps, path)
    if cfg.caps.max_nodes_per_job is not None and cfg.caps.max_nodes_per_job < 1:
        raise SuperCloudError(
            f"{path}: max_nodes_per_job = {cfg.caps.max_nodes_per_job!r} must be >= 1"
        )
    if not cfg.remote_root.startswith("/"):
        raise SuperCloudError(f"{path}: remote_root must be absolute, got {cfg.remote_root!r}")
    return cfg


def parse_squeue(text: str, *, include_user: bool = False) -> list[LiveJob]:
    """
    Parse ``squeue -r -h -o '%i|%j|%C:%D:%P|%b|%T'`` (or legacy ``%C``) output into ``LiveJob``s.

    Parameters
    ------------
    - text (str): squeue output, one job (or expanded array element) per line.
    - include_user (bool): when False (default), keep only jobs prefixed with ``JOB_PREFIX``;
      when True, return both agent and non-agent user jobs.

    Return
    --------
    - jobs (list[LiveJob]): parsed queue entries; an unparseable line raises SuperCloudError
      rather than being skipped, so caps and capacity checks never undercount.
    """
    jobs = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            # Split from both ends so a '|' inside some other job's name cannot shift the fields.
            job_id, rest = line.split("|", 1)
            name, cpu_spec, gres, state = rest.rsplit("|", 3)
            if not (include_user or name.startswith(JOB_PREFIX)):
                continue
            if ":" in cpu_spec:
                cores_s, nodes_s, partition = cpu_spec.split(":", 2)
                cores, nodes = int(cores_s), int(nodes_s)
                partition = ",".join(p.rstrip("*") for p in partition.split(","))
            else:
                cores, nodes, partition = int(cpu_spec), (0 if int(cpu_spec) == 0 else 1), ""
            # Slurm decrements `%C` and `%D` to `0:0` as nodes release during `COMPLETING`; only
            # negative values or positive cores across zero nodes are malformed.
            if cores < 0 or nodes < 0 or (nodes == 0 and cores > 0):
                raise ValueError("negative counts or positive cores on zero nodes")
            # Slurm `%b` reports per-node GRES (`tres-per-node`), so scale by allocated nodes.
            gpus = sum(int(n) for n in _GPU_RE.findall(gres)) * nodes
            jobs.append(LiveJob(job_id, name, cores, gpus, state, nodes=nodes, partition=partition))
        except ValueError as exc:
            raise SuperCloudError(f"unexpected squeue line {line!r}") from exc
    return jobs


def _partition_core_budget(caps: Caps, partition: str) -> int:
    """
    Effective CPU core ceiling on ``partition`` when yielding to non-agent user jobs.

    ``xeon-g6-volta`` provides 40 cores and 2 V100 GPUs per node (standard MIT SuperCloud
    ``GrpTRES``: ``node=4``, 160 cores); scale up automatically when ``caps.max_gpus_total > 8``
    while never exceeding ``caps.max_cores_total``.

    Parameters
    ------------
    - caps (Caps): configured ``[caps]`` limits.
    - partition (str): target Slurm partition name.

    Return
    --------
    - budget_cores (int): CPU core ceiling for ``partition``.
    """
    if partition == GPU_PARTITION:
        gpu_nodes = max(4, math.ceil(caps.max_gpus_total / PARTITION_GPUS_PER_NODE[GPU_PARTITION]))
        return min(caps.max_cores_total, gpu_nodes * PARTITION_CORES_PER_NODE[GPU_PARTITION])
    return caps.max_cores_total


def _node_packed_slots(
    budget_cores: int,
    node_cores: int,
    partition_jobs: list[LiveJob],
    slot_nodes: int,
    slot_cores_per_node: int,
) -> int:
    """
    Bound schedulable ``slot_nodes x slot_cores_per_node`` jobs under per-node core packing.

    Slurm cannot split one node's ``slot_cores_per_node`` request across leftover fragments on
    separate nodes (e.g. eight 30-core tasks across eight 48-core ``xeon-p8`` nodes leave 144
    aggregate cores but zero 48-core nodes). Pack active per-node demands via First-Fit Decreasing
    into ``budget_cores`` worth of ``node_cores`` bins, then count multi-node slots greedily across
    distinct bins.

    Parameters
    ------------
    - budget_cores (int): total CPU core budget on the target partition.
    - node_cores (int): physical CPU cores per node on the target partition.
    - partition_jobs (list[LiveJob]): active jobs running on or targeting the partition.
    - slot_nodes (int): nodes required by each candidate job (>= 1).
    - slot_cores_per_node (int): CPU cores per node required by each candidate job (>= 1).

    Return
    --------
    - slots (int): maximum candidate jobs that fit without cross-node core fragmentation.
    """
    full_nodes, rem_cores = divmod(max(0, budget_cores), node_cores)
    bins = [node_cores] * full_nodes + ([rem_cores] if rem_cores > 0 else [])
    demands: list[int] = []
    for job in partition_jobs:
        if job.cores <= 0:
            continue
        used_nodes = max(1, job.nodes)
        base, extra = divmod(job.cores, used_nodes)
        for idx in range(used_nodes):
            per_node = base + (1 if idx < extra else 0)
            while per_node > node_cores:
                demands.append(node_cores)
                per_node -= node_cores
            if per_node > 0:
                demands.append(per_node)

    for demand in sorted(demands, reverse=True):
        for i, free in enumerate(bins):
            if free >= demand:
                bins[i] -= demand
                break
        else:
            overflow = demand
            bins.sort(reverse=True)
            for i in range(len(bins)):
                take = min(bins[i], overflow)
                bins[i] -= take
                overflow -= take
                if overflow == 0:
                    break

    per_bin = [free // slot_cores_per_node for free in bins if free >= slot_cores_per_node]
    if slot_nodes == 1:
        return sum(per_bin)
    slots = 0
    while len(per_bin) >= slot_nodes:
        per_bin.sort(reverse=True)
        if per_bin[slot_nodes - 1] < 1:
            break
        for i in range(slot_nodes):
            per_bin[i] -= 1
        slots += 1
    return slots


def compute_capacity(
    caps: Caps,
    jobs: list[LiveJob],
    *,
    nodes: int = 1,
    cores: int | None = None,
    gpus: int = 0,
) -> QueueCapacity:
    """
    Compute remaining ``[caps]`` and yield-adjusted slot headroom from parsed ``squeue`` jobs.

    Parameters
    ------------
    - caps (Caps): configured ``[caps]`` limits from ``supercloud.toml``.
    - jobs (list[LiveJob]): active jobs for the user (both agent and non-agent entries).
    - nodes (int): nodes per candidate slot (>= 1).
    - cores (int | None): CPU cores per node for one candidate slot; defaults to a full
      ``xeon-p8`` node (48) for CPU slots or 20 cores per GPU (up to 40) for GPU slots.
    - gpus (int): GPUs per candidate slot (>= 0).

    Return
    --------
    - capacity (QueueCapacity): breakdown of active jobs, ``[caps]`` headroom and yield-adjusted
      available slots.
    """
    if nodes < 1 or gpus < 0:
        raise SuperCloudError("nodes must be >= 1, cores >= 1 and gpus >= 0")
    if any(
        j.cores < 0 or j.gpus < 0 or j.nodes < 0 or (j.nodes == 0 and (j.cores > 0 or j.gpus > 0))
        for j in jobs
    ):
        raise SuperCloudError(
            "LiveJob entries must have cores, gpus, nodes >= 0 (and nodes >= 1 when resources > 0)"
        )
    if nodes > 1 and gpus > 0:
        raise SuperCloudError("multi-node GPU jobs are not supported (--nodes > 1 requires --gpus 0)")
    partition = GPU_PARTITION if gpus > 0 else CPU_PARTITION
    max_node_gpus = PARTITION_GPUS_PER_NODE[partition]
    if gpus > max_node_gpus:
        raise SuperCloudError(
            f"{partition} has at most {max_node_gpus} GPUs per node (got --gpus {gpus})"
        )
    max_node_cores = PARTITION_CORES_PER_NODE[partition]
    resolved_cores = (
        (min(20 * gpus, max_node_cores) if gpus > 0 else max_node_cores)
        if cores is None else cores
    )
    if resolved_cores < 1:
        raise SuperCloudError("nodes must be >= 1, cores >= 1 and gpus >= 0")
    if resolved_cores > max_node_cores:
        multi_hint = (
            f"; use --nodes N --cores {max_node_cores} for multi-node jobs" if gpus == 0 else ""
        )
        raise SuperCloudError(
            f"{partition} has at most {max_node_cores} cores per node "
            f"(got --cores {resolved_cores}){multi_hint}"
        )

    agent_jobs = tuple(j for j in jobs if j.is_agent)
    user_jobs = tuple(j for j in jobs if not j.is_agent)
    agent_cores = sum(j.cores for j in agent_jobs)
    agent_gpus = sum(j.gpus for j in agent_jobs)
    # SuperCloud enforces separate GrpTRES limits per partition (`xeon-p8`, `xeon-g6-volta`,
    # `jupyter-cpu`, ...), so bound available headroom by both global agent `[caps]` and
    # combined (agent + manual user) occupancy on the target partition.
    partition_jobs = [j for j in jobs if j.targets_partition(partition)]
    partition_cores = sum(j.cores for j in partition_jobs)
    partition_budget = _partition_core_budget(caps, partition)
    gpu_partition_gpus = sum(j.gpus for j in jobs if j.targets_partition(GPU_PARTITION))

    cap_free_jobs = max(0, caps.max_jobs - len(agent_jobs))
    cap_free_cores = max(0, caps.max_cores_total - agent_cores)
    cap_free_gpus = max(0, caps.max_gpus_total - agent_gpus)
    available_cores = min(cap_free_cores, max(0, partition_budget - partition_cores))
    available_gpus = min(cap_free_gpus, max(0, caps.max_gpus_total - gpu_partition_gpus))
    available_jobs = min(cap_free_jobs, available_cores)
    if gpus > 0:
        available_jobs = min(available_jobs, available_gpus)

    slot_total_cores = nodes * resolved_cores
    fits_per_job = (
        (caps.max_nodes_per_job is None or nodes <= caps.max_nodes_per_job)
        and slot_total_cores <= caps.max_cores_per_job
        and gpus <= caps.max_gpus_per_job
    )
    if not fits_per_job:
        cap_slots = 0
        available_slots = 0
    else:
        cap_slots = min(cap_free_jobs, cap_free_cores // slot_total_cores)
        packed_slots = _node_packed_slots(
            partition_budget, max_node_cores, partition_jobs, nodes, resolved_cores
        )
        available_slots = min(cap_slots, available_cores // slot_total_cores, packed_slots)
        if gpus > 0:
            cap_slots = min(cap_slots, cap_free_gpus // gpus)
            available_slots = min(available_slots, available_gpus // gpus)

    return QueueCapacity(
        caps=caps,
        agent_jobs=agent_jobs,
        user_jobs=user_jobs,
        slot_nodes=nodes,
        slot_cores_per_node=resolved_cores,
        slot_gpus=gpus,
        cap_free_jobs=cap_free_jobs,
        cap_free_cores=cap_free_cores,
        cap_free_gpus=cap_free_gpus,
        cap_slots=cap_slots,
        available_cores=available_cores,
        available_gpus=available_gpus,
        available_slots=available_slots,
        available_jobs=available_jobs,
    )


def cap_problems(req: JobRequest, caps: Caps, live: list[LiveJob]) -> list[str]:
    """
    List the caps a request's resources would break, per job and in total with ``live``.

    Parameters
    ------------
    - req (JobRequest): ``nodes``, ``cores``, ``total_cores``, ``gpus`` and ``hours`` are read.
    - caps (Caps): the user's limits.
    - live (list[LiveJob]): agent jobs already running or pending.

    Return
    --------
    - problems (list[str]): one message per broken cap.
    """
    problems = []
    if (req.nodes < 1 or req.cores < 1 or req.gpus < 0
            or not (math.isfinite(req.hours) and req.hours > 0)):
        problems.append("nodes must be >= 1, cores >= 1, gpus >= 0 and hours a finite number > 0")
    if caps.max_nodes_per_job is not None and req.nodes > caps.max_nodes_per_job:
        problems.append(f"{req.nodes} nodes exceeds {caps.max_nodes_per_job} nodes per job")
    if req.total_cores > caps.max_cores_per_job:
        problems.append(
            f"{req.total_cores} cores ({req.nodes}x{req.cores}) exceeds "
            f"{caps.max_cores_per_job} cores per job"
        )
    if req.gpus > caps.max_gpus_per_job:
        problems.append(f"{req.gpus} GPUs exceeds {caps.max_gpus_per_job} GPUs per job")
    if req.hours > caps.max_hours_per_job:
        problems.append(f"{req.hours} hours exceeds {caps.max_hours_per_job} hours per job")
    if len(live) + 1 > caps.max_jobs:
        problems.append(f"{len(live)} agent jobs already queued; cap is {caps.max_jobs} in total")
    used_cores = sum(j.cores for j in live)
    if used_cores + req.total_cores > caps.max_cores_total:
        problems.append(
            f"{used_cores} + {req.total_cores} cores exceeds {caps.max_cores_total} total cores"
        )
    used_gpus = sum(j.gpus for j in live)
    if used_gpus + req.gpus > caps.max_gpus_total:
        problems.append(f"{used_gpus} + {req.gpus} GPUs exceeds {caps.max_gpus_total} total GPUs")
    return problems


def check_request(req: JobRequest, cfg: SuperCloudConfig, live: list[LiveJob]) -> list[str]:
    """
    List every rule a job request breaks: allowed commands and options, env names, Gurobi, caps.

    Parameters
    ------------
    - req (JobRequest): the job being submitted.
    - cfg (SuperCloudConfig): settings holding the caps and whether Gurobi jobs are allowed.
    - live (list[LiveJob]): agent jobs already running or pending.

    Return
    --------
    - problems (list[str]): one message per broken rule; empty means the job may be submitted.
    """
    problems = []
    if not _NAME_RE.match(req.name):
        problems.append(f"name {req.name!r} must be 1-41 letters, digits, '_' or '-'")
    if req.module not in ALLOWED_MODULES:
        problems.append(f"module {req.module!r} is not allowed; use one of {ALLOWED_MODULES}")
    for option in FORBIDDEN_OPTIONS.get(req.module, ()):
        # argparse also accepts unambiguous prefixes (`--sour`) and `--option=value`.
        used = [a for a in req.args
                if len(flag := a.split("=", 1)[0]) > 2 and flag.startswith("--")
                and option.startswith(flag)]
        if used:
            problems.append(f"{req.module} may not get {option} ({used}): the job must run the "
                            "shipped snapshot")
    if req.nodes > 1 and req.gpus > 0:
        problems.append("multi-node GPU jobs are not supported (--nodes > 1 requires --gpus 0)")
    max_node_gpus = PARTITION_GPUS_PER_NODE.get(req.partition)
    if max_node_gpus is not None and req.gpus > max_node_gpus:
        problems.append(
            f"{req.partition} has at most {max_node_gpus} GPUs per node (got --gpus {req.gpus})"
        )
    max_node_cores = PARTITION_CORES_PER_NODE.get(req.partition)
    if max_node_cores is not None and req.cores >= 1 and req.cores > max_node_cores:
        multi_hint = (
            f"; use --nodes N --cores {max_node_cores} for multi-node jobs"
            if req.gpus == 0 else ""
        )
        problems.append(
            f"{req.partition} has at most {max_node_cores} cores per node "
            f"(got --cores {req.cores}){multi_hint}"
        )
    if req.gurobi and not cfg.allow_gurobi:
        problems.append("Gurobi jobs are disabled (allow_gurobi = false in the config)")
    bad_env = [name for name, _ in req.env if not _ENV_NAME_RE.match(name)]
    if bad_env:
        problems.append(f"env names {bad_env} must be UPPER_SNAKE_CASE")
    reserved = [name for name, _ in req.env
                if name in _RESERVED_ENV or name.startswith(_RESERVED_ENV_PREFIXES)]
    if reserved:
        problems.append(f"env names {reserved} are reserved: the tool sets them or they change "
                        "which code runs (use --gurobi for the Gurobi licence)")
    return problems + cap_problems(req, cfg.caps, live)


def _refused(problems: list[str]) -> SuperCloudError:
    """The error raised when a request breaks rules or caps."""
    return SuperCloudError("submit refused:\n  " + "\n  ".join(problems))


def _git(repo: Path, *args: str, env: dict[str, str] | None = None) -> str:
    """Run git in ``repo`` and return its stripped stdout; raise with git's stderr on failure."""
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        raise SuperCloudError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout.strip()


def snapshot_commit(worktree: Path, run_id: str,
                    max_file_bytes: int = MAX_SNAPSHOT_FILE_BYTES) -> str:
    """
    Commit the worktree as it is on disk without touching HEAD, any branch, the index or files.

    Staged, unstaged and untracked files are included, and gitignored files are not. A temporary
    index keeps the real one untouched. The commit's parent is HEAD and it is kept alive by the
    local ref ``refs/supercloud/<run_id>``, so the exact code a job ran stays recoverable.

    Parameters
    ------------
    - worktree (Path): top level of the checkout to snapshot.
    - run_id (str): names the ref; must not already exist.
    - max_file_bytes (int): refuse the snapshot if any file is larger, to keep data out of it.

    Return
    --------
    - sha (str): the snapshot commit.
    """
    with tempfile.TemporaryDirectory() as tmp:
        env = {**os.environ, "GIT_INDEX_FILE": str(Path(tmp) / "index")}
        _git(worktree, "read-tree", "HEAD", env=env)
        _git(worktree, "add", "-A", env=env)
        tree = _git(worktree, "write-tree", env=env)
    too_big = []
    for entry in _git(worktree, "ls-tree", "-r", "-l", "-z", tree).split("\0"):
        if not entry:
            continue
        meta, path = entry.split("\t", 1)
        size = meta.split()[3]
        if size != "-" and int(size) > max_file_bytes:
            too_big.append(f"{path} ({int(size) / 1e6:.1f} MB)")
    if too_big:
        raise SuperCloudError(f"files over {max_file_bytes / 1e6:.0f} MB would be shipped; "
                              f"gitignore or move them: {', '.join(too_big)}")
    head = _git(worktree, "rev-parse", "HEAD")
    sha = _git(worktree, "commit-tree", "--no-gpg-sign", tree, "-p", head,
               "-m", f"supercloud snapshot {run_id}")
    # Empty old-value: fail rather than overwrite if this run_id was already used.
    _git(worktree, "update-ref", f"refs/supercloud/{run_id}", sha, "")
    return sha


def stage_snapshot(worktree: Path, sha: str, dest: Path) -> None:
    """
    Extract a snapshot commit's files into ``dest``. Shipping this copy, rather than the live
    worktree, means edits made during the upload cannot leak into the run.

    Parameters
    ------------
    - worktree (Path): checkout whose object store holds ``sha``.
    - sha (str): snapshot commit from ``snapshot_commit``.
    - dest (Path): directory to fill; created if missing.

    Return
    --------
    - None
    """
    proc = subprocess.run(["git", "-C", str(worktree), "archive", "--format=tar", sha],
                          capture_output=True)
    if proc.returncode != 0:
        raise SuperCloudError(f"git archive {sha} failed: {proc.stderr.decode().strip()}")
    dest.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:") as tar:
            tar.extractall(dest, filter="data")
    except tarfile.FilterError as exc:
        # e.g. a symlink to an absolute path: it would dangle on the cluster anyway.
        raise SuperCloudError(f"cannot ship {exc.tarinfo.name!r} ({exc}); "
                              "gitignore or remove it") from exc
    except tarfile.TarError as exc:
        raise SuperCloudError(f"cannot extract snapshot {sha}: {exc}") from exc


def render_job_script(cfg: SuperCloudConfig, req: JobRequest, run_id: str, run_dir: str) -> str:
    """
    Write the batch script that runs one request from its snapshot directory.

    The script has no directive lines; every Slurm option is passed on the sbatch command line
    (``sbatch_args``). It does not activate conda or load modules: in a batch shell `module` is
    undefined and activation does not reliably fix PATH (see experiments/batch/supercloud_array.sh),
    so it calls the env's python by absolute path. sbatch copies the submitting shell's
    environment into the job, so inherited ``GRB_*`` variables are cleared and the licence is
    set only for ``--gurobi``. The interpreter is held in a lowercase variable that ``--env``
    (UPPER_SNAKE_CASE only) cannot name, and the tool's import settings come after the ``--env``
    exports. PYTHONPATH then outranks the env's editable install of the home checkout, and the
    import check turns a wrong-copy import into a hard failure.

    Parameters
    ------------
    - cfg (SuperCloudConfig): supplies the conda env and the Gurobi licence file.
    - req (JobRequest): module, arguments, extra env vars and whether to point at the licence.
    - run_id (str): printed in the log header.
    - run_dir (str): absolute cluster path holding the snapshot.

    Return
    --------
    - script (str): bash source for the job.
    """
    exports = list(req.env)
    if req.gurobi:
        exports.append(("GRB_LICENSE_FILE", cfg.gurobi_license_file))
    extra = "".join(f"export {name}={shlex.quote(value)}\n" for name, value in exports)
    command = shlex.join(["-m", req.module, *req.args])
    study = any(key in ("COHORT_PHASE_STUDY", "COHORT_IMPORT_STUDY") and value == "1"
                for key, value in req.env)
    shell_start = ('phase_stamp() { echo "phase=$1 epoch=$(date -u +%s.%N)"; }\n'
                   'phase_stamp shell_start\n') if study else ''
    before_check = 'phase_stamp env_ready\n' if study else ''
    launch = (f'phase_stamp python_launch\n"$py" {command}\nphase_stamp python_exit'
              if study else f'exec "$py" {command}')
    return f"""#!/bin/bash
# Generated by experiments/supercloud.py for run {run_id}.
set -euo pipefail
{shell_start}export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
# Node-local and outside $TMPDIR, which SuperCloud deletes when the job ends.
export NUMBA_CACHE_DIR="/state/partition1/user/${{USER:-$(id -un)}}/numba_cache"
mkdir -p "$NUMBA_CACHE_DIR" 2>/dev/null || unset NUMBA_CACHE_DIR
for name in $(compgen -v GRB_ || true); do unset "$name"; done
{extra}unset PYTHONHOME
py="$HOME/.conda/envs/{cfg.conda_env}/bin/python"
cd {shlex.quote(run_dir)}
export PYTHONPATH="$PWD"
{before_check}"$py" - "$PWD" <<'PYCHECK'
import os, sys
assert sys.version_info >= (3, 12), sys.version
import freespace_sim
where = os.path.realpath(freespace_sim.__file__)
root = os.path.realpath(sys.argv[1]) + os.sep
if not where.startswith(root):
    sys.exit(f"FATAL: freespace_sim imported from {{where}}, not this run's snapshot {{root}}")
PYCHECK
echo "run={run_id} job=${{SLURM_JOB_ID:-none}} nodes=${{SLURM_JOB_NUM_NODES:-1}} host=$(hostname) start=$(date -u +%FT%TZ)"
{launch}
"""


def sbatch_args(req: JobRequest, run_id: str, run_dir: str) -> list[str]:
    """
    Slurm options for one request.

    Parameters
    ------------
    - req (JobRequest): supplies nodes, cores, GPUs, hours and therefore the partition.
    - run_id (str): the job is named ``JOB_PREFIX + run_id`` so caps and cancel can find it.
    - run_dir (str): working directory; the log goes to ``run_dir/.supercloud/slurm-<job>.log``.

    Return
    --------
    - args (list[str]): arguments for ``sbatch``, before the script.
    """
    args = ["-J", JOB_PREFIX + run_id, "-p", req.partition]
    if req.nodes > 1:
        args += ["-N", str(req.nodes), "--ntasks-per-node=1"]
    args += ["-c", str(req.cores), "-t", str(math.ceil(req.hours * 60)), "-D", run_dir,
             "-o", f"{run_dir}/.supercloud/slurm-%j.log"]
    if req.gpus:
        args += ["--gres", f"gpu:volta:{req.gpus}"]
    return args


def _ssh(cfg: SuperCloudConfig, command: str, timeout_s: float = _REMOTE_TIMEOUT_S) -> str:
    """
    Run ``command`` in a login bash on the cluster's login node, never prompting.

    Parameters
    ------------
    - cfg (SuperCloudConfig): supplies the ssh host alias.
    - command (str): bash source; callers quote any untrusted parts.
    - timeout_s (float): give up after this many seconds.

    Return
    --------
    - stdout (str): output printed by ``command`` itself; raises SuperCloudError on failure.
    """
    remote = f"echo {_MARK}; {command}"
    try:
        proc = subprocess.run(["ssh", "-n", "-o", "BatchMode=yes", cfg.host,
                               "bash -lc " + shlex.quote(remote)],
                              capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired as exc:
        raise SuperCloudError(f"ssh {cfg.host} timed out after {timeout_s:.0f}s") from exc
    except OSError as exc:
        raise SuperCloudError(f"cannot run ssh: {exc}") from exc
    if proc.returncode != 0:
        raise SuperCloudError(f"ssh {cfg.host} exited {proc.returncode} running {command!r}: "
                              f"{proc.stderr.strip()}")
    return proc.stdout.split(_MARK + "\n", 1)[-1]


def _rsync(src: str, dest: str) -> None:
    """Copy ``src`` to ``dest`` with rsync over ssh; raise with rsync's stderr on failure."""
    try:
        proc = subprocess.run(["rsync", "-a", "-e", "ssh -o BatchMode=yes", src, dest],
                              capture_output=True, text=True, timeout=_UPLOAD_TIMEOUT_S)
    except subprocess.TimeoutExpired as exc:
        raise SuperCloudError(f"rsync {src} -> {dest} timed out after {_UPLOAD_TIMEOUT_S}s") from exc
    except OSError as exc:
        raise SuperCloudError(f"cannot run rsync: {exc}") from exc
    if proc.returncode != 0:
        raise SuperCloudError(f"rsync {src} -> {dest} failed: {proc.stderr.strip()}")


def live_agent_jobs(cfg: SuperCloudConfig) -> list[LiveJob]:
    """Agent jobs the cluster currently has running or pending for this user."""
    return parse_squeue(_ssh(cfg, _SQUEUE_CMD))


def live_user_jobs(cfg: SuperCloudConfig) -> list[LiveJob]:
    """All jobs (agent and non-agent) currently running or pending for this user."""
    return parse_squeue(_ssh(cfg, _SQUEUE_CMD), include_user=True)


def queue_capacity(
    cfg: SuperCloudConfig,
    *,
    nodes: int = 1,
    cores: int | None = None,
    gpus: int = 0,
) -> QueueCapacity:
    """
    Query ``squeue`` on SuperCloud and compute live ``[caps]`` and yield-adjusted slot headroom.

    Parameters
    ------------
    - cfg (SuperCloudConfig): connection settings and ``[caps]``.
    - nodes (int): nodes per candidate slot (>= 1).
    - cores (int | None): CPU cores per node for one candidate slot (default: 48 CPU / 20 per GPU).
    - gpus (int): GPUs per candidate slot (>= 0).

    Return
    --------
    - capacity (QueueCapacity): live queue breakdown and remaining slot counts.
    """
    return compute_capacity(cfg.caps, live_user_jobs(cfg), nodes=nodes, cores=cores, gpus=gpus)


def toplevel(path: Path) -> Path:
    """Top level of the checkout containing ``path``."""
    return Path(_git(path, "rev-parse", "--show-toplevel"))


def ledger_dir(worktree: Path) -> Path:
    """
    The main checkout's ``results/supercloud``, created if missing. It is resolved through git's
    common dir, so every worktree of the repo shares one ledger and one fetch destination.

    Parameters
    ------------
    - worktree (Path): any checkout of the repo, main or linked worktree.

    Return
    --------
    - path (Path): the shared directory.
    """
    common = Path(_git(worktree, "rev-parse", "--path-format=absolute", "--git-common-dir"))
    path = common.parent / "results" / "supercloud"
    path.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def _locked(timeout_s: float = _LOCK_TIMEOUT_S) -> Iterator[None]:
    """Hold the machine-wide submit lock so cap checks and sbatch calls serialize; give up after
    waiting ``timeout_s`` rather than block an agent indefinitely."""
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK_PATH, "w") as fh:
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() > deadline:
                    raise SuperCloudError(f"waited {timeout_s:.0f}s for another submit to release "
                                          f"{LOCK_PATH}") from None
                time.sleep(0.2)
        yield


@contextmanager
def _sigterm_held() -> Iterator[None]:
    """Hold SIGTERM until the block ends, so the steps inside finish together; a SIGTERM that
    arrived meanwhile is delivered on exit."""
    old = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, old)


def _locked_sbatch(cfg: SuperCloudConfig, req: JobRequest, run_id: str, run_dir: str,
                   script: list[str], on_submitted: Callable[[str], None]) -> str:
    """
    Re-check the caps against the live queue and submit, under the machine-wide lock.

    Parameters
    ------------
    - cfg (SuperCloudConfig): connection settings and caps.
    - req (JobRequest): resources to check and request.
    - run_id (str): names the job.
    - run_dir (str): the job's working and log directory, which must already exist.
    - script (list[str]): what sbatch runs: a script path, or ``["--wrap", command]``.
    - on_submitted (Callable[[str], None]): records the job id. It runs with sbatch while
      SIGTERM is held, so a tool timeout cannot leave a queued job that nothing knows about.

    Return
    --------
    - job_id (str): the Slurm job id.
    """
    with _locked():
        problems = cap_problems(req, cfg.caps, live_agent_jobs(cfg))
        if problems:
            raise _refused(problems)
        with _sigterm_held():
            try:
                out = _ssh(cfg, shlex.join(["sbatch", "--parsable",
                                            *sbatch_args(req, run_id, run_dir), *script]),
                           timeout_s=_SBATCH_TIMEOUT_S)
                job_id = out.strip().splitlines()[-1].split(";")[0]
            except BaseException as exc:
                # The call can fail after Slurm queued the job (dropped connection, timeout,
                # Ctrl-C). The job name is unique to this run, so ask Slurm before giving up.
                job_id = _queued_job_id(cfg, run_id)
                if job_id is None:
                    raise
                if not isinstance(exc, Exception):  # interrupted: record, then honour it
                    on_submitted(job_id)
                    raise
            on_submitted(job_id)
    return job_id


def _queued_job_id(cfg: SuperCloudConfig, run_id: str) -> str | None:
    """
    Find this run's job in Slurm by its name, which is unique to the run.

    Parameters
    ------------
    - cfg (SuperCloudConfig): connection settings.
    - run_id (str): the run whose job is named ``JOB_PREFIX + run_id``.

    Return
    --------
    - job_id (str | None): the job's id, or None if Slurm has no such job; raises
      SubmitStateUnknown if Slurm cannot be asked.
    """
    name = shlex.quote(JOB_PREFIX + run_id)
    try:
        # squeue sees pending/running jobs at once; sacct also sees one that already ended.
        out = _ssh(cfg, f"{{ squeue -h -u \"$USER\" --name={name} -o %i; "
                        f"sacct -n -X -P --name={name} -o JobID; }} | sort -u",
                   timeout_s=_SBATCH_TIMEOUT_S)
    except SuperCloudError as exc:
        raise SubmitStateUnknown(
            f"sbatch failed and Slurm could not be asked whether {JOB_PREFIX}{run_id} was "
            f"queued ({exc}). Check `squeue -u $USER --name {JOB_PREFIX}{run_id}` on the "
            "cluster before resubmitting; the snapshot ref and run directory were kept.") from exc
    ids = out.split()
    return ids[-1] if ids else None


def read_ledger(worktree: Path) -> list[dict]:
    """Every run recorded in the shared ledger, oldest first."""
    path = ledger_dir(worktree) / "runs.jsonl"
    if not path.exists():
        return []
    records = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SuperCloudError(f"{path}:{number} is not valid JSON: {exc}") from exc
    return records


def find_run(worktree: Path, run_id: str) -> dict:
    """The ledger record for ``run_id``; raises SuperCloudError if there is none."""
    for record in read_ledger(worktree):
        if record["run_id"] == run_id:
            return record
    raise SuperCloudError(f"no run {run_id!r} in {ledger_dir(worktree) / 'runs.jsonl'}")


def submit(cfg: SuperCloudConfig, req: JobRequest, worktree: Path) -> dict:
    """
    Check the rules and caps, ship a snapshot of ``worktree`` to the cluster and submit it.

    The snapshot is taken right after a cap pre-check and uploaded before the lock, so a slow
    upload never blocks other agents. The machine-wide lock covers only the binding cap
    re-check, sbatch and the ledger write, so agents in any clone on this machine cannot both
    pass the check and then exceed the caps together. Once Slurm accepts the job, a
    ``submitted run ... as job ...`` line is printed and the run is recorded, with SIGTERM held
    across both. Any failure or interruption (including SIGTERM via ``main``) before that
    deletes the snapshot ref and the run directory this submit claimed, unless it is unknown
    whether sbatch queued the job (SubmitStateUnknown), in which case both are kept. Only
    SIGKILL can leave a ref without a run.

    Parameters
    ------------
    - cfg (SuperCloudConfig): connection settings and caps.
    - req (JobRequest): what to run and with which resources.
    - worktree (Path): top level of the checkout whose files the job should run.

    Return
    --------
    - record (dict): the ledger entry, including ``run_id``, ``job_id`` and ``sha``.
    """
    ledger = ledger_dir(worktree)
    # Fail fast before snapshotting and uploading; the binding check repeats under the lock.
    problems = check_request(req, cfg, live_agent_jobs(cfg))
    if problems:
        raise _refused(problems)
    # The random suffix keeps run ids unique across clones submitting the same name at once.
    run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{req.name}-{secrets.token_hex(3)}"
    run_dir = f"{cfg.remote_root}/runs/{run_id}"
    sha = None
    accepted = claimed = False
    try:
        # Held so an interruption cannot land between creating the ref and knowing it exists.
        with _sigterm_held():
            sha = snapshot_commit(worktree, run_id)
        record = {
            "run_id": run_id, "sha": sha, "base_sha": _git(worktree, "rev-parse", f"{sha}^"),
            "branch": _git(worktree, "rev-parse", "--abbrev-ref", "HEAD"),
            "worktree": str(worktree), "module": req.module, "args": list(req.args),
            "nodes": req.nodes, "cores": req.cores, "total_cores": req.total_cores,
            "gpus": req.gpus, "hours": req.hours, "gurobi": req.gurobi,
            "env": dict(req.env), "partition": req.partition, "run_dir": run_dir,
            "submitted_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp) / run_id
            stage_snapshot(worktree, sha, stage)
            meta = stage / ".supercloud"
            meta.mkdir()
            (meta / "job.sh").write_text(render_job_script(cfg, req, run_id, run_dir))
            (meta / "snapshot.json").write_text(json.dumps(record, indent=2) + "\n")
            # Plain mkdir claims the run directory atomically; cleanup removes only a claimed one.
            _ssh(cfg, f"mkdir -p {shlex.quote(cfg.remote_root + '/runs')} && "
                      f"mkdir {shlex.quote(run_dir)}")
            claimed = True
            _rsync(f"{stage}/", f"{cfg.host}:{run_dir}/")

        def record_job(job_id: str) -> None:
            """Mark the run accepted, report it, and append it to the ledger."""
            nonlocal accepted
            record["job_id"], accepted = job_id, True
            print(f"submitted run {run_id} as job {job_id} (snapshot {sha[:12]}, "
                  f"{req.partition}, {req.nodes}x{req.cores} cores)", flush=True)
            try:
                with open(ledger / "runs.jsonl", "a") as fh:
                    fh.write(json.dumps(record) + "\n")
            except OSError as exc:
                raise SuperCloudError(
                    f"job {job_id} (run {run_id}) is queued but writing {ledger / 'runs.jsonl'} "
                    f"failed ({exc}); record it there by hand or `scancel {job_id}`") from exc

        _locked_sbatch(cfg, req, run_id, run_dir, [f"{run_dir}/.supercloud/job.sh"], record_job)
    except BaseException as exc:
        if not accepted and not isinstance(exc, SubmitStateUnknown):
            if sha is not None:
                subprocess.run(["git", "-C", str(worktree), "update-ref", "-d",
                                f"refs/supercloud/{run_id}"], capture_output=True)
            if claimed:
                try:
                    _ssh(cfg, f"rm -rf {shlex.quote(run_dir)}")
                except SuperCloudError:
                    pass  # an orphan directory on the cluster is harmless; the error below is not
        raise
    return record


def parse_sacct(text: str) -> dict[str, dict]:
    """
    Parse ``sacct -n -P --units=G -o JobID,State,Elapsed,MaxRSS`` output into one row per job.

    Parameters
    ------------
    - text (str): sacct output with allocation lines (``123``) and step lines (``123.batch``).

    Return
    --------
    - rows (dict[str, dict]): job id -> ``state``, ``elapsed`` and ``max_rss_gb``.
    """
    rows: dict[str, dict] = {}
    for line in text.splitlines():
        if line.count("|") != 3:
            continue
        job, state, elapsed, max_rss = line.split("|")
        row = rows.setdefault(job.split(".")[0], dict(_NO_ROW))
        if "." not in job:
            row["state"], row["elapsed"] = state, elapsed
        # Peak memory is reported on the job's steps (e.g. 123.batch), not the allocation line.
        try:
            row["max_rss_gb"] = max(row["max_rss_gb"], float(max_rss.rstrip("G")))
        except ValueError:
            pass
    return rows


def status(cfg: SuperCloudConfig, records: list[dict]) -> list[dict]:
    """
    Slurm state, elapsed time and peak memory for recorded runs.

    Parameters
    ------------
    - cfg (SuperCloudConfig): connection settings.
    - records (list[dict]): ledger entries (or any dicts with ``run_id`` and ``job_id``).

    Return
    --------
    - rows (list[dict]): ``run_id``, ``job_id``, ``state``, ``elapsed`` and ``max_rss_gb`` per run.
    """
    if not records:
        return []
    ids = ",".join(r["job_id"] for r in records)
    found = parse_sacct(_ssh(cfg, f"sacct -n -P --units=G -j {shlex.quote(ids)} "
                                  "-o JobID,State,Elapsed,MaxRSS"))
    return [{"run_id": r["run_id"], "job_id": r["job_id"], **found.get(r["job_id"], _NO_ROW)}
            for r in records]


def fetch(cfg: SuperCloudConfig, record: dict, dest_root: Path) -> Path:
    """
    Copy a run's ``results/`` and its job files and Slurm log back to this machine.

    Parameters
    ------------
    - cfg (SuperCloudConfig): connection settings.
    - record (dict): ledger entry of the run.
    - dest_root (Path): local parent directory; the run lands in ``dest_root/<run_id>``.

    Return
    --------
    - dest (Path): local directory holding the copied files.
    """
    run_dir = record["run_dir"]
    present = _ssh(cfg, f"cd {shlex.quote(run_dir)} && for d in .supercloud results; "
                        "do if [ -d \"$d\" ]; then echo \"$d\"; fi; done").split()
    if not present:
        raise SuperCloudError(f"nothing to fetch in {run_dir}")
    dest = dest_root / record["run_id"]
    for sub in present:
        (dest / sub).mkdir(parents=True, exist_ok=True)
        _rsync(f"{cfg.host}:{run_dir}/{sub}/", f"{dest / sub}/")
    return dest


def cancel(cfg: SuperCloudConfig, record: dict) -> None:
    """Cancel a recorded run; ``--name`` makes Slurm refuse any job that is not this agent job."""
    _ssh(cfg, shlex.join(["scancel", f"--name={JOB_PREFIX}{record['run_id']}", record["job_id"]]))


def doctor(cfg: SuperCloudConfig, gpu: bool = False) -> bool:
    """
    Check every piece a submit depends on and print one line per check.

    Parameters
    ------------
    - cfg (SuperCloudConfig): connection settings.
    - gpu (bool): also run a short job on a V100 node, under the caps (waits for the GPU queue).

    Return
    --------
    - ok (bool): True when every check passed; the optional imports only inform.
    """
    py = f'{_CLEAN_PY}"$HOME/.conda/envs/{cfg.conda_env}/bin/python"'
    probe = ("import importlib, json, sys\n"
             "out = {'python': sys.version.split()[0]}\n"
             f"for m in {REQUIRED_IMPORTS + OPTIONAL_IMPORTS!r}:\n"
             "    try:\n"
             "        out[m] = getattr(importlib.import_module(m), '__version__', 'ok')\n"
             "    except Exception as exc:\n"
             "        out[m] = 'MISSING: ' + type(exc).__name__ + ': ' + str(exc)[:80]\n"
             "print(json.dumps(out))\n")

    def runs_dir_check() -> str:
        """The remote runs directory exists (created if missing) and is writable."""
        root = shlex.quote(cfg.remote_root + "/runs")
        return _ssh(cfg, f"mkdir -p {root} && test -w {root} && echo writable")

    def partitions_check() -> str:
        """Both partitions the tool submits to exist."""
        names = {p.rstrip("*") for p in _ssh(cfg, "sinfo -h -o %P").split()}
        missing = {CPU_PARTITION, GPU_PARTITION} - names
        if missing:
            raise SuperCloudError(f"missing {sorted(missing)}; cluster has {sorted(names)}")
        return f"{CPU_PARTITION}, {GPU_PARTITION} present"

    def env_check() -> str:
        """The conda env is Python >= 3.12 and imports every required package."""
        found = json.loads(_ssh(cfg, f"{py} -c {shlex.quote(probe)}").strip().splitlines()[-1])
        broken = [m for m in REQUIRED_IMPORTS if str(found[m]).startswith("MISSING")]
        if tuple(int(x) for x in found["python"].split(".")[:2]) < (3, 12) or broken:
            raise SuperCloudError(json.dumps(found))
        return json.dumps(found)

    def rsync_check() -> str:
        """A file survives a round trip to the cluster and back."""
        with tempfile.TemporaryDirectory() as tmp:
            probe_dir = Path(tmp) / "out"
            probe_dir.mkdir()
            (probe_dir / "probe.txt").write_text("supercloud doctor\n")
            remote = f"{cfg.host}:{cfg.remote_root}/.doctor/rsync/"
            _rsync(f"{probe_dir}/", remote)
            _rsync(remote, f"{Path(tmp) / 'back'}/")
            if (Path(tmp) / "back" / "probe.txt").read_text() != "supercloud doctor\n":
                raise SuperCloudError("round trip changed the file")
        return "round trip ok"

    def gurobi_check() -> str:
        """The licence file gives the env's gurobipy a full licence (checked on the login node)."""
        # Above the pip wheel's 2000-variable trial limit, which fails only at optimize().
        solve = ("import gurobipy as gp\n"
                 "m = gp.Model(); m.Params.OutputFlag = 0; m.Params.Threads = 1\n"
                 "x = m.addVars(3000, ub=1.0)\n"
                 "m.addConstrs(x[i] + x[i + 1] <= 1 for i in range(2999))\n"
                 "m.setObjective(x.sum(), gp.GRB.MAXIMIZE); m.optimize()\n"
                 "print('solved 3000 vars, status', m.Status, 'gurobipy', gp.gurobi.version())\n")
        lic = shlex.quote(cfg.gurobi_license_file)
        out = _ssh(cfg, f"export GRB_LICENSE_FILE={lic}; {py} -c {shlex.quote(solve)}")
        return out.strip().splitlines()[-1]

    def gpu_check() -> str:
        """A CUDA kernel compiles and runs on a V100, submitted like any job: capped and locked.
        The probe job is cancelled if anything interrupts the wait before it finishes."""
        # Same NVRTC option as the pricing kernels (gpu_runtime.py), compiled for the node's GPU.
        kernel = ("import cupy as cp\n"
                  "k = cp.RawKernel(r'extern \"C\" __global__ void inc(float* x) "
                  "{ x[threadIdx.x] += 1.0f; }', 'inc', options=('--fmad=false',))\n"
                  "x = cp.zeros(32, dtype=cp.float32); k((1,), (32,), (x,))\n"
                  "props = cp.cuda.runtime.getDeviceProperties(0)\n"
                  "print(props['name'].decode(), 'sm', cp.cuda.Device().compute_capability,\n"
                  "      'cuda', cp.cuda.runtime.runtimeGetVersion(),\n"
                  "      'driver', cp.cuda.runtime.driverGetVersion(), 'sum', float(x.sum()))\n")
        req = JobRequest("doctor-gpu", "", (), cores=20, gpus=1, hours=0.25)
        run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-doctor-gpu"
        run_dir = f"{cfg.remote_root}/.doctor/{run_id}"
        _ssh(cfg, f"mkdir -p {shlex.quote(run_dir + '/.supercloud')}")
        job = {"run_id": run_id}
        state = "UNKNOWN"
        try:
            _locked_sbatch(cfg, req, run_id, run_dir, ["--wrap", f"{py} -c {shlex.quote(kernel)}"],
                           lambda job_id: job.update(job_id=job_id))
            deadline = time.monotonic() + _GPU_PROBE_WAIT_S
            while (state := status(cfg, [job])[0]["state"]) in _ACTIVE_STATES:
                if time.monotonic() > deadline:
                    raise SuperCloudError(f"GPU probe job {job['job_id']} still {state} after "
                                          f"{_GPU_PROBE_WAIT_S}s; cancelled it")
                time.sleep(15)
        except BaseException:
            if "job_id" in job and state in _ACTIVE_STATES:
                try:
                    cancel(cfg, job)
                except SuperCloudError as exc:
                    print(f"WARN  GPU probe job {job['job_id']} may still be queued; cancelling it "
                          f"failed: {exc}", file=sys.stderr)
            raise
        log = _ssh(cfg, f"cat {shlex.quote(run_dir)}/.supercloud/slurm-{job['job_id']}.log")
        if state != "COMPLETED" or "sum 32.0" not in log:
            raise SuperCloudError(f"job {job['job_id']} {state}: {log.strip()[-500:]}")
        return log.strip().splitlines()[-1]

    checks = [("ssh login", lambda: _ssh(cfg, "hostname")),
              ("runs directory", runs_dir_check),
              ("partitions", partitions_check),
              ("python env", env_check),
              ("rsync", rsync_check)]
    if cfg.allow_gurobi:
        checks.append(("gurobi licence (login node)", gurobi_check))
    if gpu:
        checks.append(("gpu kernel", gpu_check))
    ok = True
    for label, check in checks:
        try:
            print(f"OK    {label}: {str(check()).strip()}")
        except Exception as exc:  # a diagnostic reports any failure; interrupts still propagate
            ok = False
            detail = str(exc) if isinstance(exc, SuperCloudError) else f"{type(exc).__name__}: {exc}"
            print(f"FAIL  {label}: {detail}")
    return ok


def _parse_command(command: list[str]) -> tuple[str, tuple[str, ...]]:
    """Split ``-- [python -m] MODULE ARGS...`` into the module and its arguments."""
    if command[:1] == ["--"]:
        command = command[1:]
    if command[:2] == ["python", "-m"]:
        command = command[2:]
    if not command:
        raise SuperCloudError("nothing to run: end with `-- experiments.run ...` or `-- pytest ...`")
    return command[0], tuple(command[1:])


def _interrupt_on_sigterm(signum: int, frame: object) -> None:
    """Turn SIGTERM (what agent harnesses send on a tool timeout) into KeyboardInterrupt, so
    submit's and doctor's cleanup runs instead of the process dying mid-way."""
    raise KeyboardInterrupt(f"signal {signum}")


def main(argv: list[str] | None = None) -> int:
    """
    Command-line entry point.

    Parameters
    ------------
    - argv (list[str] | None): arguments after the program name; None reads ``sys.argv``.

    Return
    --------
    - code (int): 0 on success, 1 when a doctor check fails, 2 when a command is refused or
      fails, 130 when interrupted.
    """
    parser = argparse.ArgumentParser(prog="python -m experiments.supercloud",
                                     description="Submit, track and fetch agent runs on SuperCloud.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_doc = sub.add_parser("doctor", help="check ssh, cluster paths, python env, rsync, licence")
    p_doc.add_argument("--gpu", action="store_true",
                       help="also compile and run a CUDA kernel on a V100 node (queues a job)")
    p_cap = sub.add_parser(
        "capacity",
        help="live agent + user queue usage and available slots against [caps]",
    )
    p_cap.add_argument("--nodes", type=int, default=1,
                       help="nodes per candidate slot (default: 1)")
    p_cap.add_argument("--cores", type=int, default=None,
                       help="CPU cores per node per slot (default: 48 CPU, or 20 per GPU)")
    p_cap.add_argument("--gpus", type=int, default=0,
                       help="V100 GPUs per candidate slot (default: 0)")
    p_cap.add_argument("--json", action="store_true",
                       help="print structured JSON for study drivers")
    p_sub = sub.add_parser("submit", help="snapshot this worktree and submit one job")
    p_sub.add_argument("--name", required=True, help="short label, part of the run id")
    p_sub.add_argument("--nodes", type=int, default=1,
                       help="compute nodes (CPU jobs only; total cores = nodes * cores)")
    p_sub.add_argument("--cores", type=int, required=True,
                       help="CPU cores per node (xeon-p8: up to 48, 4 GB per core)")
    p_sub.add_argument("--gpus", type=int, default=0, help="V100 GPUs (about 20 cores each)")
    p_sub.add_argument("--hours", type=float, required=True, help="wall-time limit")
    p_sub.add_argument("--gurobi", action="store_true",
                       help="use SuperCloud's full Gurobi licence (sets GRB_LICENSE_FILE)")
    p_sub.add_argument("--env", action="append", default=[], metavar="NAME=VALUE",
                       help="export a variable for the job, e.g. COLGEN_GUROBI_THREADS=8")
    p_sub.add_argument("command", nargs=argparse.REMAINDER,
                       help="-- experiments.run ARGS... | -- pytest ARGS...")
    p_st = sub.add_parser("status", help="Slurm state of recorded runs (default: last 10)")
    p_st.add_argument("run_ids", nargs="*")
    for name, text in (("fetch", "copy results and logs back"), ("cancel", "cancel a run")):
        sub.add_parser(name, help=text).add_argument("run_id")
    sub.add_parser("list", help="every run in the ledger")
    args = parser.parse_args(argv)
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, _interrupt_on_sigterm)

    try:
        if args.cmd == "list":
            worktree = toplevel(Path.cwd())
            for r in read_ledger(worktree):
                print(f"{r['run_id']}  job {r['job_id']}  {r['branch']}  "
                      f"{r['module']} {shlex.join(r['args'])}")
            return 0
        cfg = load_config(CONFIG_PATH)
        if args.cmd == "doctor":
            return 0 if doctor(cfg, args.gpu) else 1
        if args.cmd == "capacity":
            cap = queue_capacity(cfg, nodes=args.nodes, cores=args.cores, gpus=args.gpus)
            print(json.dumps(cap.to_dict(), indent=2) if args.json else cap.format_summary())
            return 0
        worktree = toplevel(Path.cwd())
        if args.cmd == "submit":
            module, mod_args = _parse_command(args.command)
            env = tuple(tuple(item.split("=", 1)) for item in args.env)
            if any(len(pair) != 2 for pair in env):
                raise SuperCloudError(f"--env takes NAME=VALUE, got {args.env}")
            req = JobRequest(args.name, module, mod_args, args.cores, args.gpus, args.hours,
                             args.gurobi, env, nodes=args.nodes)
            submit(cfg, req, worktree)  # prints the "submitted run ... as job ..." line itself
            return 0
        if args.cmd == "status":
            records = ([find_run(worktree, rid) for rid in args.run_ids] if args.run_ids
                       else read_ledger(worktree)[-10:])
            for row in status(cfg, records):
                print(f"{row['run_id']}  job {row['job_id']}  {row['state']}  "
                      f"elapsed {row['elapsed'] or '-'}  peak {row['max_rss_gb']:.1f} GB")
            return 0
        record = find_run(worktree, args.run_id)
        if args.cmd == "fetch":
            print(fetch(cfg, record, ledger_dir(worktree)))
        else:
            cancel(cfg, record)
            print(f"cancelled {record['run_id']} (job {record['job_id']})")
        return 0
    except (SuperCloudError, OSError) as exc:
        print(f"supercloud: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("supercloud: interrupted. A job was queued only if a 'submitted run' line was "
              "printed above; anything else this command started was cleaned up.",
              file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
