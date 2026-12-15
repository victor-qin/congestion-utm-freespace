"""SuperCloud agent runs without a network: caps, shipped code, the generated job and the lock."""

import json
import math
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

from experiments import supercloud as sc

LICENCE = "/state/partition1/llgrid/pkg/gurobi/gurobi1201/gurobi.lic"
CAPS = sc.Caps(max_cores_per_job=48, max_gpus_per_job=2, max_hours_per_job=48, max_jobs=3,
               max_cores_total=64, max_gpus_total=2)
CFG = sc.SuperCloudConfig(host="supercloud", remote_root="/home/gridsan/u/agent-runs",
                          conda_env="congestion-utm", allow_gurobi=False,
                          gurobi_license_file=LICENCE, caps=CAPS)
RUN_DIR = "/home/gridsan/u/agent-runs/runs/r1"
# Two agent jobs holding 40 cores and 1 GPU, plus the user's own job, which caps must ignore:
# counting it (48 cores, 2 GPUs) would refuse even the default request below.
SQUEUE = "\n".join([
    "101|agent-20261111T000000Z-a|20|gres/gpu:volta:1|RUNNING",
    "102|agent-20261111T000001Z-b|20|N/A|PENDING",
    "103|my|own|job|48|gpu:volta:2|RUNNING",
])


@pytest.fixture(autouse=True)
def _private_lock(tmp_path, monkeypatch):
    """Keep tests off the real machine-wide submit lock next to the user's config."""
    monkeypatch.setattr(sc, "LOCK_PATH", tmp_path / "supercloud.lock")


def _req(**changes) -> sc.JobRequest:
    """A request within every cap; tests override one field at a time."""
    base = sc.JobRequest(name="t", module="experiments.run", args=(), cores=8, gpus=0, hours=2.0)
    return replace(base, **changes)


MULTI_CAPS = sc.Caps(
    max_cores_per_job=144, max_gpus_per_job=2, max_hours_per_job=48, max_jobs=3,
    max_cores_total=192, max_gpus_total=2, max_nodes_per_job=3,
)
MULTI_CFG = replace(CFG, caps=MULTI_CAPS)


@pytest.mark.parametrize("req, cfg, refusal", [
    (_req(), CFG, None),
    (_req(module="pytest", gpus=1, cores=20), CFG, None),
    (_req(nodes=2, cores=48), MULTI_CFG, None),
    (_req(nodes=3, cores=48), MULTI_CFG, None),
    (_req(nodes=4, cores=48), MULTI_CFG, "nodes per job"),
    (_req(nodes=3, cores=48),
     replace(CFG, caps=replace(MULTI_CAPS, max_nodes_per_job=4, max_cores_per_job=100)),
     "cores per job"),
    (_req(nodes=1, cores=49), MULTI_CFG, "at most 48 cores per node"),
    (_req(nodes=2, gpus=1, cores=20), MULTI_CFG, "multi-node GPU"),
    (_req(nodes=0, cores=8), MULTI_CFG, "nodes must be >= 1"),
    (_req(module="os"), CFG, "not allowed"),
    (_req(name="../x"), CFG, "name"),
    (_req(name="a..b"), CFG, "name"),
    (_req(name="x.lock"), CFG, "name"),
    (_req(cores=49), CFG, "cores per job"),
    (_req(gpus=3), CFG, "GPUs per job"),
    (_req(hours=48.5), CFG, "hours per job"),
    (_req(hours=math.nan), CFG, "finite"),
    (_req(gurobi=True), CFG, "Gurobi"),
    (_req(gurobi=True), replace(CFG, allow_gurobi=True), None),
    (_req(env=(("COLGEN_GUROBI_THREADS", "8"),)), CFG, None),
    (_req(env=(("PYTHONHASHSEED", "0"),)), CFG, None),  # reproducibility, not a code redirect
    (_req(env=(("lower", "1"),)), CFG, "UPPER_SNAKE_CASE"),
    (_req(env=(("GRB_LICENSE_FILE", LICENCE),)), CFG, "reserved"),
    (_req(env=(("SLURM_JOB_NUM_NODES", "4"),)), CFG, "reserved"),
    (_req(env=(("PYTHONHOME", "/x"),)), CFG, "reserved"),
    (_req(env=(("CC", "/shared/cc-wrapper"),)), CFG, "reserved"),
    (_req(module="experiments.colgen_four_round", args=("--capture", "c.pkl")), CFG, None),
    (_req(module="experiments.colgen_four_round", args=("--source", "/x")), CFG, "--source"),
    (_req(module="experiments.colgen_four_round", args=("--sour=/x",)), CFG, "--source"),
    (_req(module="experiments.colgen_full_cohort", args=("--pricing", "zeta")), CFG, None),
    (_req(cores=25), CFG, "total cores"),
    (_req(gpus=2), CFG, "total GPUs"),
    (_req(), replace(CFG, caps=replace(CAPS, max_jobs=2)), "agent jobs already queued"),
])
def test_check_request_enforces_caps(req, cfg, refusal):
    live = sc.parse_squeue(SQUEUE)
    assert [(j.cores, j.gpus) for j in live] == [(20, 1), (20, 0)]
    problems = sc.check_request(req, cfg, live)
    if refusal is None:
        assert problems == []
    else:
        assert any(refusal in p for p in problems), problems


@pytest.mark.parametrize("key, value", [
    ("allow_gurobi", '"false"'),        # a string would read as truthy and enable Gurobi
    ("max_jobs", "true"),               # bool is an int subclass
    ("max_nodes_per_job", "true"),      # bool is an int subclass
    ("max_nodes_per_job", "0"),         # optional node cap must be >= 1 when set
    ("max_nodes_per_job", '"3"'),       # string node cap must fail int | None validation
    ("remote_root", '"~/agent-runs"'),  # shell quoting would keep the "~" literal
    ("max_jobs", ""),                   # TOML syntax error
])
def test_load_config_rejects_malformed_settings(tmp_path, key, value):
    top = {"host": '"supercloud"', "remote_root": '"/home/gridsan/u/agent-runs"',
           "conda_env": '"congestion-utm"', "allow_gurobi": "false",
           "gurobi_license_file": f'"{LICENCE}"'}
    caps = {"max_cores_per_job": "48", "max_gpus_per_job": "2", "max_hours_per_job": "48",
            "max_jobs": "6", "max_cores_total": "192", "max_gpus_total": "4"}
    path = tmp_path / "supercloud.toml"

    def write(top: dict, caps: dict) -> None:
        path.write_text("".join(f"{k} = {v}\n" for k, v in top.items()) + "[caps]\n"
                        + "".join(f"{k} = {v}\n" for k, v in caps.items()))

    write(top, caps)
    loaded_default = sc.load_config(path)
    assert loaded_default.caps.max_jobs == 6 and loaded_default.caps.max_nodes_per_job is None
    write(top, {**caps, "max_nodes_per_job": "4"})
    assert sc.load_config(path).caps.max_nodes_per_job == 4
    write({**top, key: value} if key in top else top,
          {**caps, key: value} if key in (*caps, "max_nodes_per_job") else caps)
    with pytest.raises(sc.SuperCloudError):
        sc.load_config(path)


def test_parse_command_accepts_python_dash_m():
    assert sc._parse_command(["--", "python", "-m", "pytest", "-q"]) == ("pytest", ("-q",))
    assert sc._parse_command(["experiments.run", "--seed", "1"]) == ("experiments.run",
                                                                     ("--seed", "1"))


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True).stdout


def _init_repo(path: Path) -> Path:
    path.mkdir()
    _git(path, "init", "-q", "-b", "main")
    _git(path, "config", "user.email", "t@example.com")
    _git(path, "config", "user.name", "t")
    return path


def test_snapshot_ships_working_tree_without_touching_it(tmp_path):
    repo = _init_repo(tmp_path / "repo")
    (repo / ".gitignore").write_text("ignored.txt\n")
    for name, text in (("tracked.py", "v1\n"), ("staged.py", "s1\n"), ("gone.py", "g\n")):
        (repo / name).write_text(text)
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")
    (repo / "tracked.py").write_text("v2\n")
    (repo / "staged.py").write_text("s2\n")
    _git(repo, "add", "staged.py")
    (repo / "new.py").write_text("n\n")
    (repo / "ignored.txt").write_text("x\n")
    (repo / "gone.py").unlink()

    def state():
        return (_git(repo, "rev-parse", "HEAD"), _git(repo, "symbolic-ref", "HEAD"),
                _git(repo, "status", "--porcelain"), _git(repo, "diff", "--cached"))

    before = state()
    sha = sc.snapshot_commit(repo, "r1")
    assert state() == before
    assert _git(repo, "rev-parse", "refs/supercloud/r1").strip() == sha
    assert _git(repo, "rev-parse", f"{sha}^") == before[0]

    stage = tmp_path / "stage"
    sc.stage_snapshot(repo, sha, stage)
    shipped = {p.relative_to(stage).as_posix(): p.read_text()
               for p in stage.rglob("*") if p.is_file()}
    assert shipped == {".gitignore": "ignored.txt\n", "tracked.py": "v2\n",
                       "staged.py": "s2\n", "new.py": "n\n"}

    with pytest.raises(sc.SuperCloudError):
        sc.snapshot_commit(repo, "r1")  # a reused run id must not overwrite the recorded code
    (repo / "big.bin").write_bytes(b"0" * 2048)
    with pytest.raises(sc.SuperCloudError, match="big.bin"):
        sc.snapshot_commit(repo, "r2", max_file_bytes=1024)
    (repo / "big.bin").unlink()
    # A link out of the tree would dangle on the cluster: refused with a message, not a traceback.
    (repo / "link").symlink_to("/etc/hosts")
    with pytest.raises(sc.SuperCloudError, match="link"):
        sc.stage_snapshot(repo, sc.snapshot_commit(repo, "r3"), tmp_path / "stage3")


@pytest.mark.parametrize("gurobi, gpus", [(False, 0), (True, 1)])
def test_job_runs_the_snapshot(tmp_path, gurobi, gpus):
    # The decoy package plays the cluster env's editable install of ~/congestion-utm-freespace,
    # which is on the env python's path behind PYTHONPATH.
    decoy = tmp_path / "decoy"
    (decoy / "freespace_sim").mkdir(parents=True)
    (decoy / "freespace_sim" / "__init__.py").write_text("")
    home = tmp_path / "home"
    env_python = home / ".conda" / "envs" / CFG.conda_env / "bin" / "python"
    env_python.parent.mkdir(parents=True)
    env_python.write_text("#!/bin/bash\n"
                          f'export PYTHONPATH="${{PYTHONPATH:+$PYTHONPATH:}}{decoy}"\n'
                          f'exec {shlex.quote(sys.executable)} "$@"\n')
    env_python.chmod(0o755)
    run_dir = tmp_path / "run dir"
    (run_dir / "freespace_sim").mkdir(parents=True)
    (run_dir / "freespace_sim" / "__init__.py").write_text("")
    (run_dir / "probe.py").write_text(
        "import json, os, sys, freespace_sim\n"
        "print(json.dumps({'pkg': os.path.realpath(freespace_sim.__file__), 'argv': sys.argv[1:],"
        " 'threads': os.environ.get('COLGEN_GUROBI_THREADS'),"
        " 'licence': os.environ.get('GRB_LICENSE_FILE')}))\n")
    # PY is a legal --env name; it must not be able to replace the job's interpreter.
    req = _req(module="probe", args=("--scenario", "a b; rm -rf ~"), gurobi=gurobi, gpus=gpus,
               cores=20, env=(("COLGEN_GUROBI_THREADS", "8"), ("PY", "/bin/false")))
    script = sc.render_job_script(CFG, req, "r1", str(run_dir))
    assert "#SBATCH" not in script  # LLsub drops command-line options when any is present
    # sbatch copies the login shell's environment into the job; an inherited licence must not
    # reach a job that did not ask for --gurobi.
    env = {"HOME": str(home), "PATH": os.environ["PATH"], "USER": "u",
           "GRB_LICENSE_FILE": "/inherited/gurobi.lic"}

    done = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env,
                          timeout=60)
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out == {"pkg": os.path.realpath(run_dir / "freespace_sim" / "__init__.py"),
                   "argv": ["--scenario", "a b; rm -rf ~"], "threads": "8",
                   "licence": LICENCE if gurobi else None}

    shutil.rmtree(run_dir / "freespace_sim")  # now only the decoy is importable
    done = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env,
                          timeout=60)
    assert done.returncode != 0 and "FATAL" in done.stderr

    args = sc.sbatch_args(req, "r1", RUN_DIR)
    assert args[args.index("-p") + 1] == ("xeon-g6-volta" if gpus else "xeon-p8")
    assert ("gpu:volta:1" in args) is bool(gpus)
    assert args[args.index("-t") + 1] == "120"
    assert "-N" not in args
    if not gpus:
        multi_args = sc.sbatch_args(replace(req, nodes=3, cores=48), "r1", RUN_DIR)
        assert multi_args[multi_args.index("-N") + 1] == "3"
        assert "--ntasks-per-node=1" in multi_args
        assert multi_args[multi_args.index("-c") + 1] == "48"


def test_parse_sacct_takes_state_from_the_job_and_memory_from_its_steps():
    rows = sc.parse_sacct("\n".join([
        "6219869|COMPLETED|00:01:50|", "6219869.batch|COMPLETED|00:01:50|1.25G",
        "6219869.extern|COMPLETED|00:01:50|0.01G", "7|PENDING|00:00:00|"]))
    assert rows == {"6219869": {"state": "COMPLETED", "elapsed": "00:01:50", "max_rss_gb": 1.25},
                    "7": {"state": "PENDING", "elapsed": "00:00:00", "max_rss_gb": 0.0}}


def test_concurrent_submits_from_two_clones_cannot_exceed_caps(tmp_path, monkeypatch):
    main = _init_repo(tmp_path / "main")
    (main / "a.py").write_text("committed\n")
    _git(main, "add", ".")
    _git(main, "commit", "-q", "-m", "base")
    # A worktree shares the main checkout's ledger. A separate clone has its own ledger and refs,
    # so only the machine-wide lock can keep the two submits below apart.
    worktree = tmp_path / "worktree"
    _git(main, "worktree", "add", "-q", str(worktree), "-b", "side")
    assert sc.ledger_dir(worktree) == sc.ledger_dir(main) == main / "results" / "supercloud"
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", str(main), str(clone)], check=True)
    _git(clone, "config", "user.email", "t@example.com")
    _git(clone, "config", "user.name", "t")
    (clone / "a.py").write_text("uncommitted in clone\n")
    trees = {"one": main, "two": clone}
    expected = {"one": "committed\n", "two": "uncommitted in clone\n"}

    queue = ["101|agent-old|8|N/A|RUNNING"]  # one live agent job; max_jobs=2 leaves one slot
    removed = []
    guard = threading.Lock()
    both_uploading = threading.Barrier(2)

    def fake_ssh(cfg, command, **_):
        words = command.split()
        if words[0] == "squeue":
            snapshot = "\n".join(queue)
            time.sleep(0.2)  # a slow queue query: without the lock both submits read one slot
            return snapshot
        with guard:
            if words[:2] == ["rm", "-rf"]:
                removed.append(shlex.split(command)[2])
            if words[0] == "sbatch":
                queue.append(f"{200 + len(queue)}|{words[words.index('-J') + 1]}|8|N/A|PENDING")
                return queue[-1].split("|")[0] + "\n"
        return ""

    def fake_rsync(src, dest):
        both_uploading.wait(timeout=30)  # both have passed the pre-check before either locks

    monkeypatch.setattr(sc, "_ssh", fake_ssh)
    monkeypatch.setattr(sc, "_rsync", fake_rsync)
    cfg = replace(CFG, caps=replace(CAPS, max_jobs=2))
    outcomes = {}

    def run(name):
        try:
            outcomes[name] = sc.submit(cfg, _req(name=name), trees[name])
        except sc.SuperCloudError as exc:
            outcomes[name] = exc

    threads = [threading.Thread(target=run, args=(name,)) for name in trees]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)

    accepted = {n: r for n, r in outcomes.items() if isinstance(r, dict)}
    refused = [r for r in outcomes.values() if isinstance(r, sc.SuperCloudError)]
    assert len(accepted) == 1 and len(refused) == 1, outcomes
    assert "agent jobs already queued" in str(refused[0])
    (name, record), = accepted.items()
    ledger = (trees[name] / "results" / "supercloud" / "runs.jsonl").read_text().splitlines()
    assert [json.loads(line)["run_id"] for line in ledger] == [record["run_id"]]
    # The refused snapshot's ref and upload are gone; the accepted one holds its tree's on-disk
    # files.
    for n, tree in trees.items():
        assert _git(tree, "for-each-ref", "--format=%(refname)", "refs/supercloud").split() == (
            [f"refs/supercloud/{record['run_id']}"] if n == name else [])
    assert _git(trees[name], "show", f"{record['sha']}:a.py") == expected[name]
    other = next(n for n in trees if n != name)
    assert len(removed) == 1 and removed[0].startswith(f"{CFG.remote_root}/runs/")
    assert f"-{other}-" in removed[0]


@pytest.mark.parametrize("queued, outcome", [("555\n", "recorded"), ("", "cleaned"),
                                             (None, "kept")])
def test_failed_sbatch_never_orphans_a_queued_job(tmp_path, monkeypatch, queued, outcome):
    # sbatch can fail locally (dropped connection, timeout) after Slurm queued the job. Only a
    # job Slurm confirms is absent may have its directory deleted.
    repo = _init_repo(tmp_path / "repo")
    (repo / "a.py").write_text("a\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")
    commands = []

    def fake_ssh(cfg, command, **_):
        commands.append(command)
        if command.startswith("sbatch"):
            raise sc.SuperCloudError("connection dropped")
        if command.startswith("{ squeue"):  # the lookup of this run's job by name
            if queued is None:
                raise sc.SuperCloudError("cluster still unreachable")
            return queued
        return ""

    monkeypatch.setattr(sc, "_ssh", fake_ssh)
    monkeypatch.setattr(sc, "_rsync", lambda src, dest: None)
    ledger = repo / "results" / "supercloud" / "runs.jsonl"
    if outcome == "recorded":
        assert sc.submit(CFG, _req(), repo)["job_id"] == "555"
        assert json.loads(ledger.read_text())["job_id"] == "555"
    else:
        with pytest.raises(sc.SubmitStateUnknown if outcome == "kept" else sc.SuperCloudError):
            sc.submit(CFG, _req(), repo)
        assert not ledger.exists()
    cleaned = outcome == "cleaned"
    assert (_git(repo, "for-each-ref", "refs/supercloud") == "") is cleaned
    assert any(c.startswith("rm -rf") for c in commands) is cleaned


def test_gpu_probe_respects_caps_and_is_cancelled_when_interrupted(monkeypatch, capsys):
    commands = []
    queue = "101|agent-a|20|gpu:volta:2|RUNNING"  # every GPU the caps allow is in use

    def fake_ssh(cfg, command, **_):
        commands.append(command)
        if command.startswith("squeue"):
            return queue
        if command.startswith("sbatch"):
            return "555\n"
        if command.startswith("sacct"):
            raise KeyboardInterrupt  # the agent's tool timed out while doctor waited
        return ""

    monkeypatch.setattr(sc, "_ssh", fake_ssh)
    monkeypatch.setattr(sc, "_rsync", lambda src, dest: None)
    sc.doctor(CFG, gpu=True)
    assert "FAIL  gpu kernel: submit refused" in capsys.readouterr().out
    assert not any(c.startswith("sbatch") for c in commands)

    queue = ""
    with pytest.raises(KeyboardInterrupt):
        sc.doctor(CFG, gpu=True)
    assert any(c.startswith("scancel") and c.endswith(" 555") for c in commands)


@pytest.mark.parametrize("moment", ["upload", "sbatch"])
def test_sigterm_during_submit_leaves_nothing_half_recorded(tmp_path, moment):
    # Agent harnesses send SIGTERM when a tool call times out. During the upload, the submit
    # must clean up; once sbatch is in flight, the job must still be recorded and reported.
    repo = _init_repo(tmp_path / "repo")
    (repo / "a.py").write_text("a\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")
    config = tmp_path / "supercloud.toml"
    config.write_text('host = "supercloud"\nremote_root = "/r"\nconda_env = "e"\n'
                      f'allow_gurobi = false\ngurobi_license_file = "{LICENCE}"\n[caps]\n'
                      "max_cores_per_job = 4\nmax_gpus_per_job = 0\nmax_hours_per_job = 1\n"
                      "max_jobs = 1\nmax_cores_total = 4\nmax_gpus_total = 0\n")
    uploading, log = tmp_path / "uploading", tmp_path / "ssh.log"
    driver = (
        "import os, signal, sys, time\nfrom pathlib import Path\n"
        "from experiments import supercloud as sc\n"
        f"sc.CONFIG_PATH = Path({str(config)!r})\n"
        f"sc.LOCK_PATH = Path({str(tmp_path / 'lock')!r})\n"
        f"MOMENT, UPLOADING, LOG = {moment!r}, Path({str(uploading)!r}), Path({str(log)!r})\n"
        "def fake_ssh(cfg, command, **_):\n"
        "    with LOG.open('a') as fh:\n"
        "        fh.write(command + '\\n')\n"
        "    if command.startswith('sbatch'):\n"
        "        if MOMENT == 'sbatch':\n"
        "            os.kill(os.getpid(), signal.SIGTERM)\n"
        "        return '555\\n'\n"
        "    return ''\n"
        "def fake_rsync(src, dest):\n"
        "    if MOMENT == 'upload':\n"
        "        UPLOADING.touch()\n"
        "        time.sleep(60)\n"
        "sc._ssh, sc._rsync = fake_ssh, fake_rsync\n"
        "sys.exit(sc.main(['submit', '--name', 'x', '--cores', '1', '--hours', '1', '--',"
        " 'pytest']))\n")
    root = Path(sc.__file__).resolve().parents[1]
    proc = subprocess.Popen([sys.executable, "-c", driver], cwd=repo, text=True,
                            env={**os.environ, "PYTHONPATH": str(root)},
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        if moment == "upload":
            deadline = time.monotonic() + 30
            while not uploading.exists() and proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            assert uploading.exists(), proc.communicate()
            proc.send_signal(signal.SIGTERM)
        out, err = proc.communicate(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == 130, err
    refs = _git(repo, "for-each-ref", "refs/supercloud")
    ledger = repo / "results" / "supercloud" / "runs.jsonl"
    removed = "rm -rf" in log.read_text()
    if moment == "upload":
        assert refs == "" and removed and not ledger.exists()
    else:
        assert "submitted run" in out and "job 555" in out
        assert refs and not removed and json.loads(ledger.read_text())["job_id"] == "555"


FULL_ALLOC_CAPS = sc.Caps(
    max_nodes_per_job=4, max_cores_per_job=192, max_gpus_per_job=2, max_hours_per_job=48,
    max_jobs=8, max_cores_total=384, max_gpus_total=4,
)


@pytest.mark.parametrize("squeue_text, slot_kw, expected_cap_slots, expected_avail_slots", [
    # Uncontended 8-node xeon-p8 allocation: full 8 single-node 48-core slots or 4 2-node slots.
    ("", {}, 8, 8),
    ("", {"nodes": 2, "cores": 48}, 4, 4),
    ("", {"gpus": 1}, 4, 4),
    # Active agent + manual user jobs: [caps] headroom counts only agent jobs, while available
    # slots yield cores/GPUs to manual non-agent user jobs on the target partition.
    (
        "\n".join([
            "101|agent-20261215T000000Z-a|48:1:xeon-p8|N/A|RUNNING",
            "102|agent-20261215T000001Z-b|48:1:xeon-p8|N/A|PENDING",
            "103|manual-sweep-1|48:1:xeon-p8|N/A|RUNNING",
            "104|manual|pipe|name|96:2:xeon-p8|N/A|RUNNING",
        ]),
        {"cores": 48},
        6,  # (384 - 96 agent cores) // 48 = 6, cap_free_jobs = 8 - 2 = 6
        3,  # (384 - 96 agent - 144 xeon-p8 user cores) // 48 = 144 // 48 = 3
    ),
    # Manual xeon-p8 CPU saturation (8 x 48 = 384 cores) does NOT block idle xeon-g6-volta GPUs.
    (
        "\n".join(f"15{i}|manual_cpu_{i}|48:1:xeon-p8|N/A|RUNNING" for i in range(8)),
        {"gpus": 1},
        4,
        4,
    ),
    # Manual xeon-g6-volta GPU and jupyter-cpu jobs do NOT steal idle xeon-p8 CPU slots, and an
    # active agent GPU job on xeon-g6-volta does not double-count against manual xeon-p8 jobs.
    (
        "\n".join([
            "160|agent-gpu|20:1:xeon-g6-volta|gres/gpu:volta:1|RUNNING",
            *(f"16{i}|manual_cpu|48:1:xeon-p8|N/A|RUNNING" for i in range(1, 8)),
            "169|sys/jupyter|4:1:jupyter-cpu|N/A|RUNNING",
        ]),
        {"cores": 48},
        7,  # cap_free_cores = 384 - 20 = 364 -> 7 slots
        1,  # 7 of 8 xeon-p8 nodes held by manual CPU jobs -> 1 full 48-core xeon-p8 slot left
    ),
    # Small packed manual array tasks (4 x 10 = 40 cores on <1 node) leave 7 full 48-core nodes.
    (
        "\n".join(f"200_{i}|manual_arr|10:1:xeon-p8|N/A|PENDING" for i in range(4)),
        {"cores": 48},
        8,
        7,  # (384 - 40) // 48 = 7
    ),
    # Node fragmentation (`supercloud_array.sh -c 30`): eight 30-core tasks occupy all 8 xeon-p8
    # nodes (leaving 18 cores per node = 144 aggregate cores, but 0 whole 48-core nodes).
    (
        "\n".join(f"250_{i}|future_arr|30:1:xeon-p8|N/A|RUNNING" for i in range(8)),
        {"cores": 48},
        8,
        0,
    ),
    # Multi-partition pending manual job (`-p debug-cpu,xeon-p8`) yields on xeon-p8, and a
    # `COMPLETING` teardown row that has already released its nodes (`0:0`) does not crash.
    (
        "\n".join([
            "260|manual_multi_p|48:1:debug-cpu,xeon-p8|N/A|PENDING",
            "261|manual_teardown|0:0:xeon-g6-volta|gpu:volta:1|COMPLETING",
        ]),
        {"cores": 48},
        8,
        7,
    ),
    # Four 40-core 0-GPU manual jobs saturate xeon-g6-volta's 4-node (160-core) GrpTRES pool.
    (
        "\n".join(f"270_{i}|volta_cpu|40:1:xeon-g6-volta|N/A|RUNNING" for i in range(4)),
        {"gpus": 1},
        4,
        0,
    ),
    # Multi-node manual GPU job (`%b` is per-node `gpu:volta:1`, scaled by `%D=2` -> 2 GPUs)
    # plus a single-node 1-GPU manual job: leaves 1 GPU when 2-node + 1-node hold 3 GPUs.
    (
        "\n".join([
            "301|manual_ddp|80:2:xeon-g6-volta|gres/gpu:volta:1|RUNNING",
            "302|manual_eval|20:1:xeon-g6-volta|gpu:volta:1|RUNNING",
        ]),
        {"gpus": 1},
        4,
        1,  # 4 - (2*1 + 1*1) manual GPUs = 1 GPU available
    ),
    # Candidate slot exceeding per-job caps reports 0 slots rather than over-promising.
    ("", {"nodes": 5, "cores": 48}, 0, 0),
])
def test_compute_capacity_tracks_agent_and_user_headroom(
    squeue_text, slot_kw, expected_cap_slots, expected_avail_slots
):
    jobs = sc.parse_squeue(squeue_text, include_user=True)
    cap = sc.compute_capacity(FULL_ALLOC_CAPS, jobs, **slot_kw)
    assert cap.cap_slots == expected_cap_slots
    assert cap.available_slots == expected_avail_slots
    assert cap.available_slots <= cap.cap_slots
    payload = cap.to_dict()
    assert payload["cap_headroom"]["slots"] == expected_cap_slots
    assert payload["available"]["slots"] == expected_avail_slots


def test_parse_squeue_default_ignores_non_agent_rows_and_handles_completing_zero_nodes():
    text = "\n".join([
        "101|agent-done|0:0:xeon-p8|N/A|COMPLETING",
        "102|manual-weird|notanint|N/A|RUNNING",
    ])
    # Default `include_user=False` (used by `submit` and `doctor`) never parses non-agent rows.
    agent_only = sc.parse_squeue(text)
    assert len(agent_only) == 1 and agent_only[0].cores == 0 and agent_only[0].nodes == 0


@pytest.mark.parametrize("bad_line", [
    "101|agent-x|-48:1:xeon-p8|N/A|RUNNING",
    "101|agent-x|48:0:xeon-p8|N/A|RUNNING",
    "101|agent-x|0:-1:xeon-p8|N/A|COMPLETING",
    "101|agent-x|notanint|N/A|RUNNING",
])
def test_parse_squeue_rejects_malformed_or_negative_counts(bad_line):
    with pytest.raises(sc.SuperCloudError, match="unexpected squeue line"):
        sc.parse_squeue(bad_line, include_user=True)


@pytest.mark.parametrize("bad_kw, match", [
    ({"nodes": 0}, "nodes must be >= 1"),
    ({"cores": 0}, "cores >= 1"),
    ({"gpus": -1}, "gpus >= 0"),
    ({"gpus": 3}, "at most 2 GPUs per node"),
    ({"nodes": 2, "gpus": 4}, "multi-node GPU"),
    ({"cores": 49}, r"at most 48 cores per node \(got --cores 49\); use --nodes N"),
    ({"gpus": 1, "cores": 41}, r"at most 40 cores per node \(got --cores 41\)$"),
])
def test_compute_capacity_rejects_invalid_slot_geometry(bad_kw, match):
    with pytest.raises(sc.SuperCloudError, match=match):
        sc.compute_capacity(FULL_ALLOC_CAPS, [], **bad_kw)
    with pytest.raises(sc.SuperCloudError, match="LiveJob entries"):
        sc.compute_capacity(FULL_ALLOC_CAPS, [sc.LiveJob("1", "u", -1, 0, "RUNNING")])


def test_capacity_cli_json_and_summary(tmp_path, monkeypatch, capsys):
    config = tmp_path / "supercloud.toml"
    config.write_text(
        'host = "supercloud"\nremote_root = "/r"\nconda_env = "e"\n'
        f'allow_gurobi = true\ngurobi_license_file = "{LICENCE}"\n[caps]\n'
        "max_nodes_per_job = 4\nmax_cores_per_job = 192\nmax_gpus_per_job = 2\n"
        "max_hours_per_job = 48\nmax_jobs = 8\nmax_cores_total = 384\nmax_gpus_total = 4\n"
    )
    squeue_out = "\n".join([
        "101|agent-20261215T000000Z-a|48:1:xeon-p8|N/A|RUNNING",
        "102_0|manual-arr|48:1:xeon-p8|N/A|PENDING",
        "102_1|manual-arr|48:1:xeon-p8|N/A|COMPLETING",
        "103|sys/jupyter|4:1:jupyter-cpu|N/A|RUNNING",
        "104|manual-gpu|40:1:xeon-g6-volta|gres/gpu:volta:2|RUNNING",
    ])
    seen_cmds = []

    def fake_ssh(cfg, command, **_):
        seen_cmds.append(command)
        return squeue_out

    monkeypatch.setattr(sc, "CONFIG_PATH", config)
    monkeypatch.setattr(sc, "_ssh", fake_ssh)

    assert sc.main(["capacity", "--json"]) == 0
    assert any("squeue -r " in c and "%C:%D:%P" in c for c in seen_cmds)
    data = json.loads(capsys.readouterr().out)
    assert data["agent"] == {
        "jobs": 1, "running_jobs": 1, "pending_jobs": 0, "cores": 48, "gpus": 0,
    }
    # 102_1 is COMPLETING (still holds node allocation, not pending), 103 is on jupyter-cpu,
    # and 104 holds 2 V100s on xeon-g6-volta (reflected in available.gpus even for --gpus 0).
    assert data["user"] == {
        "jobs": 4, "running_jobs": 2, "pending_jobs": 1,
        "cores": 140, "gpus": 2, "partition_cores": 96, "partition_gpus": 0,
    }
    assert data["cap_headroom"] == {"jobs": 7, "cores": 336, "gpus": 4, "slots": 7}
    assert data["available"] == {"jobs": 7, "cores": 240, "gpus": 2, "slots": 5}

    assert sc.main(["capacity"]) == 0
    summary = capsys.readouterr().out
    assert "4 jobs (2 running, 1 pending, 1 other)" in summary
    assert "7 slots @ 1x48 cores" in summary
    assert "5 slots @ 1x48 cores on xeon-p8, yielding to user jobs" in summary
