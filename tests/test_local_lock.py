"""Functional contracts for local shared/exclusive lock coordination and xdist hooks."""

from __future__ import annotations

from collections.abc import Callable
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import textwrap
import time

import pytest

from experiments import local_lock


def _wait_until(predicate: Callable[[], bool], *, timeout_s: float = 10.0) -> None:
    """Poll ``predicate`` briefly until true, failing with a timeout if never satisfied."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError(f"condition not met within {timeout_s:.1f}s")


def test_shared_locks_overlap_while_exclusive_serializes_and_prunes_stale_holders(
    tmp_path: Path,
) -> None:
    """
    Multiple ``--shared`` runs overlap concurrently and appear in ``--status``, whereas
    ``--exclusive`` waits on active ``--shared`` holders and blocks new ``--shared`` callers.
    """
    lock_path = tmp_path / "local-compute.lock"
    state_dir = local_lock.state_dir_for(lock_path)
    state_dir.mkdir(parents=True)
    stale_file = state_dir / "99999999-stale.json"
    stale_file.write_text(
        json.dumps(
            {
                "pid": 99999999,
                "child_pid": None,
                "mode": "exclusive",
                "reason": "crashed run",
                "cwd": str(tmp_path),
                "worktree": str(tmp_path),
                "started_at": "2026-01-01T00:00:00Z",
                "max_rss_gib": 48.0,
                "command": ["true"],
                "ps_lstart": "",
            }
        ),
        encoding="utf-8",
    )

    ready_a = tmp_path / "ready_a"
    ready_b = tmp_path / "ready_b"
    release_shared = tmp_path / "release_shared"
    hold_script = (
        "from pathlib import Path; import sys, time; "
        "Path(sys.argv[1]).write_text('ok'); "
        "release = Path(sys.argv[2]); "
        "exec('while not release.exists(): time.sleep(0.02)')"
    )
    base = [sys.executable, "-m", "experiments.local_lock", "--lock-path", str(lock_path)]

    shared_a = subprocess.Popen(
        [*base, "--shared", "--reason", "pytest-a", "--", sys.executable, "-c", hold_script,
         str(ready_a), str(release_shared)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    shared_b = subprocess.Popen(
        [*base, "--shared", "--reason", "pytest-b", "--", sys.executable, "-c", hold_script,
         str(ready_b), str(release_shared)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        # Both LOCK_SH holders must reach their body concurrently without waiting on each other.
        _wait_until(lambda: ready_a.exists() and ready_b.exists())
        status = local_lock.format_status(lock_path, None)
        assert not stale_file.exists(), "dead-PID sidecar record must be unlinked automatically"
        assert "state: shared" in status
        assert "pytest-a" in status and "pytest-b" in status

        # An exclusive caller cannot enter while shared holders are active.
        blocked_ex = subprocess.run(
            [*base, "--exclusive", "--reason", "bench", "--timeout-s", "0.3", "--",
             sys.executable, "-c", "pass"],
            capture_output=True,
            text=True,
        )
        assert blocked_ex.returncode == 2
        assert "timed out" in blocked_ex.stderr
        assert "pytest-a" in blocked_ex.stderr

        # Once an exclusive benchmark queues at the gate lock, newly arriving shared callers
        # must yield behind it rather than starving it.
        order_file = tmp_path / "order.txt"
        append_script = (
            "from pathlib import Path; import sys; "
            "p = Path(sys.argv[1]); "
            "p.open('a', encoding='utf-8').write(sys.argv[2] + '\\n')"
        )
        queued_ex = subprocess.Popen(
            [*base, "--exclusive", "--reason", "queued-bench", "--",
             sys.executable, "-c", append_script, str(order_file), "exclusive"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        late_shared: subprocess.Popen[str] | None = None
        try:
            _wait_until(lambda: local_lock.probe_gate_locked(local_lock.gate_path_for(lock_path)))
            assert "exclusive waiter queued" in local_lock.format_status(lock_path, None)

            yielded_sh = subprocess.run(
                [*base, "--shared", "--reason", "late-probe", "--timeout-s", "0.3", "--",
                 sys.executable, "-c", "pass"],
                capture_output=True,
                text=True,
            )
            assert yielded_sh.returncode == 2
            assert "exclusive waiter queued" in yielded_sh.stderr

            late_shared = subprocess.Popen(
                [*base, "--shared", "--reason", "late-suite", "--",
                 sys.executable, "-c", append_script, str(order_file), "late_shared"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            time.sleep(0.35)
            assert late_shared.poll() is None, "late --shared caller must wait behind queued --exclusive"

            release_shared.write_text("go")
            assert shared_a.wait(timeout=10.0) == 0
            assert shared_b.wait(timeout=10.0) == 0
            assert queued_ex.wait(timeout=10.0) == 0
            assert late_shared.wait(timeout=10.0) == 0
            assert order_file.read_text(encoding="utf-8").splitlines() == [
                "exclusive",
                "late_shared",
            ]
        finally:
            for waiter in (queued_ex, late_shared):
                if waiter is not None and waiter.poll() is None:
                    waiter.kill()
                    waiter.wait()
    finally:
        release_shared.write_text("go")
        for proc in (shared_a, shared_b):
            if proc.poll() is None:
                proc.kill()
                proc.wait()

    # Now hold LOCK_EX and confirm LOCK_SH is blocked until LOCK_EX releases.
    ready_ex = tmp_path / "ready_ex"
    release_ex = tmp_path / "release_ex"
    ex_proc = subprocess.Popen(
        [*base, "--exclusive", "--reason", "timing-ab", "--", sys.executable, "-c", hold_script,
         str(ready_ex), str(release_ex)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_until(ready_ex.exists)
        assert "state: exclusive" in local_lock.format_status(lock_path, None)
        blocked_sh = subprocess.run(
            [*base, "--shared", "--reason", "suite", "--timeout-s", "0.3", "--",
             sys.executable, "-c", "pass"],
            capture_output=True,
            text=True,
        )
        assert blocked_sh.returncode == 2
        assert "timing-ab" in blocked_sh.stderr
        release_ex.write_text("go")
        assert ex_proc.wait(timeout=10.0) == 0
    finally:
        release_ex.write_text("go")
        if ex_proc.poll() is None:
            ex_proc.kill()
            ex_proc.wait()

    assert "state: free" in local_lock.format_status(lock_path, None)


def test_legacy_lock_file_coordinates_while_busy_then_migrates_to_unified_symlink(
    tmp_path: Path,
) -> None:
    """
    A live legacy ``metal-benchmark.lock`` inode is respected without splitting, and atomically
    migrated to a symlink pointing at ``lock_path`` once idle.
    """
    lock_path = tmp_path / "config" / "local-compute.lock"
    legacy_path = tmp_path / ".agent" / "gpu-followups-20261106" / "metal-benchmark.lock"
    legacy_path.parent.mkdir(parents=True)
    legacy_path.touch()

    with open(legacy_path, "a+") as legacy_fh:
        fcntl.flock(legacy_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            active = local_lock.reconcile_lock_path(lock_path, legacy_path)
            assert active == legacy_path
            assert not legacy_path.is_symlink(), "must not replace an actively held legacy inode"
            status = local_lock.format_status(lock_path, legacy_path)
            assert "state: exclusive" in status
            assert "unregistered external flock" in status

            with pytest.raises(local_lock.LocalLockError, match="timed out"):
                local_lock.run_locked_command(
                    mode="shared",
                    reason="wait-on-legacy",
                    command=[sys.executable, "-c", "pass"],
                    max_rss_gib=4.0,
                    lock_path=lock_path,
                    legacy_path=legacy_path,
                    timeout_s=0.25,
                )
        finally:
            fcntl.flock(legacy_fh, fcntl.LOCK_UN)

    # Once unlocked, reconciliation replaces legacy_path with a symlink to lock_path.
    migrated = local_lock.reconcile_lock_path(lock_path, legacy_path)
    assert migrated == lock_path
    assert legacy_path.is_symlink()
    assert os.path.samefile(legacy_path, lock_path)

    # Locking legacy_path directly now contends on the exact same inode as lock_path.
    with open(legacy_path, "a+") as unified_fh:
        fcntl.flock(unified_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            assert local_lock.probe_lock_state(lock_path) == "exclusive"
        finally:
            fcntl.flock(unified_fh, fcntl.LOCK_UN)


def test_rss_guard_and_sigterm_reap_descendants_and_release_lock(tmp_path: Path) -> None:
    """
    Process-tree RSS breaches return 137 and SIGTERM returns 130; both reap grandchildren and
    leave no stale holder metadata or held lock behind.
    """
    lock_path = tmp_path / "rss.lock"
    grandchild_pid_file = tmp_path / "grandchild.pid"
    hog_script = textwrap.dedent(
        f"""
        from pathlib import Path
        import subprocess, sys, time
        child = subprocess.Popen(
            [sys.executable, "-c",
             "import time; buf = bytearray(96 * 1024 * 1024); time.sleep(30)"],
            start_new_session=True,
        )
        Path({str(grandchild_pid_file)!r}).write_text(str(child.pid))
        child.wait()
        """
    )
    orig_sigterm = signal.getsignal(signal.SIGTERM)
    rc = local_lock.main(
        [
            "--lock-path", str(lock_path),
            "--shared",
            "--reason", "rss-breach-test",
            "--max-rss-gib", "0.03",
            "--poll-interval-s", "0.05",
            "--",
            sys.executable, "-c", hog_script,
        ]
    )
    assert rc == 137
    assert signal.getsignal(signal.SIGTERM) == orig_sigterm
    grandchild_pid = int(grandchild_pid_file.read_text())
    _wait_until(lambda: not local_lock._pid_is_alive(grandchild_pid))
    assert local_lock.probe_lock_state(lock_path) == "free"
    assert local_lock.load_live_holders(local_lock.state_dir_for(lock_path)) == []

    # Guarded children must not inherit a blocked SIGTERM mask from wrapper metadata updates
    # (otherwise multiprocessing.Process.terminate() inside pool tests becomes a no-op).
    mask_check = local_lock.main(
        [
            "--lock-path", str(lock_path),
            "--shared",
            "--reason", "sigmask-inheritance-check",
            "--",
            sys.executable, "-c",
            "import signal, sys; "
            "sys.exit(0 if signal.SIGTERM not in signal.pthread_sigmask(signal.SIG_BLOCK, set()) else 1)",
        ]
    )
    assert mask_check == 0

    # Real subprocess SIGTERM delivery (cf. HISTORY.md PR #149): must reap descendants and unlock.
    ready_file = tmp_path / "sigterm.ready"
    sleeper_pid_file = tmp_path / "sleeper.pid"
    tree_script = textwrap.dedent(
        f"""
        from pathlib import Path
        import subprocess, sys, time
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        Path({str(sleeper_pid_file)!r}).write_text(str(child.pid))
        Path({str(ready_file)!r}).write_text("ready")
        child.wait()
        """
    )
    wrapper = subprocess.Popen(
        [
            sys.executable, "-m", "experiments.local_lock",
            "--lock-path", str(lock_path),
            "--exclusive",
            "--reason", "sigterm-cleanup-test",
            "--",
            sys.executable, "-c", tree_script,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_until(ready_file.exists)
        sleeper_pid = int(sleeper_pid_file.read_text())
        wrapper.send_signal(signal.SIGTERM)
        assert wrapper.wait(timeout=10.0) == 130
        _wait_until(lambda: not local_lock._pid_is_alive(sleeper_pid))
        assert local_lock.probe_lock_state(lock_path) == "free"
        assert local_lock.load_live_holders(local_lock.state_dir_for(lock_path)) == []
    finally:
        if wrapper.poll() is None:
            wrapper.kill()
            wrapper.wait()


def test_xdist_conftest_caps_worker_threads_groups_fixtures_and_tolerates_no_xdist(
    tmp_path: Path,
) -> None:
    """
    ``tests/conftest.py`` caps solver/BLAS/Numba threads to 1 in xdist workers (unless explicitly
    set), keeps ``xdist_group`` items on one worker under ``-n 2`` without an explicit ``--dist``,
    leaves serial ``pytest`` env untouched, and runs cleanly under ``-p no:xdist``.
    """
    repo_root = Path(__file__).resolve().parents[1]
    conftest_src = (repo_root / "tests" / "conftest.py").read_text(encoding="utf-8")
    suite_dir = tmp_path / "suite"
    suite_dir.mkdir()
    (tmp_path / "pyproject.toml").write_text(
        textwrap.dedent(
            """
            [tool.pytest.ini_options]
            markers = [
                "xdist_group: group tests on one xdist worker so shared fixtures run once",
            ]
            """
        ),
        encoding="utf-8",
    )
    (suite_dir / "conftest.py").write_text(conftest_src, encoding="utf-8")
    out_dir = tmp_path / "records"
    out_dir.mkdir()
    (suite_dir / "test_sample.py").write_text(
        textwrap.dedent(
            f"""
            import json, os
            from pathlib import Path
            import pytest

            OUT = Path({str(out_dir)!r})

            @pytest.fixture(scope="module")
            def shared_world():
                (OUT / f"fixture-{{os.getpid()}}").write_text("built")
                return os.getpid()

            @pytest.mark.xdist_group("shared_world")
            def test_grouped_one(shared_world):
                (OUT / "g1.json").write_text(json.dumps({{
                    "pid": os.getpid(),
                    "fixture_pid": shared_world,
                    "gurobi": os.environ.get("COLGEN_GUROBI_THREADS"),
                    "omp": os.environ.get("OMP_NUM_THREADS"),
                    "openblas": os.environ.get("OPENBLAS_NUM_THREADS"),
                    "mkl": os.environ.get("MKL_NUM_THREADS"),
                    "veclib": os.environ.get("VECLIB_MAXIMUM_THREADS"),
                    "numba": os.environ.get("NUMBA_NUM_THREADS"),
                }}))

            @pytest.mark.xdist_group("shared_world")
            def test_grouped_two(shared_world):
                (OUT / "g2.json").write_text(json.dumps({{"pid": os.getpid(), "fixture_pid": shared_world}}))

            @pytest.mark.parametrize("idx", range(6))
            def test_ungrouped(idx):
                (OUT / f"u-{{idx}}.json").write_text(json.dumps({{
                    "pid": os.getpid(),
                    "gurobi": os.environ.get("COLGEN_GUROBI_THREADS"),
                }}))
            """
        ),
        encoding="utf-8",
    )

    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in {
            "COLGEN_GUROBI_THREADS",
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "NUMBA_NUM_THREADS",
            "PYTEST_XDIST_WORKER",
        }
    }

    # 1. Parallel `-n 2` without explicit `--dist`: defaults to loadgroup + 1-thread worker env.
    parallel = subprocess.run(
        [sys.executable, "-m", "pytest", "-n", "2", "-q", str(suite_dir)],
        cwd=tmp_path,
        env=clean_env,
        capture_output=True,
        text=True,
    )
    assert parallel.returncode == 0, parallel.stdout + parallel.stderr
    g1 = json.loads((out_dir / "g1.json").read_text())
    g2 = json.loads((out_dir / "g2.json").read_text())
    assert g1["pid"] == g2["pid"] == g1["fixture_pid"]
    assert len(list(out_dir.glob("fixture-*"))) == 1, "grouped module fixture must build once"
    assert (g1["gurobi"], g1["omp"], g1["openblas"], g1["mkl"], g1["veclib"], g1["numba"]) == (
        "1", "1", "1", "1", "1", "1",
    )

    # 2. Explicit caller override (COLGEN_GUROBI_THREADS=3) is preserved in xdist workers.
    override_env = {**clean_env, "COLGEN_GUROBI_THREADS": "3"}
    override = subprocess.run(
        [sys.executable, "-m", "pytest", "-n", "2", "-q", str(suite_dir)],
        cwd=tmp_path,
        env=override_env,
        capture_output=True,
        text=True,
    )
    assert override.returncode == 0, override.stdout + override.stderr
    assert json.loads((out_dir / "g1.json").read_text())["gurobi"] == "3"

    # 3. Serial pytest without xdist (`-p no:xdist --strict-markers`) works and leaves env unset.
    serial = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:xdist", "--strict-markers", "-q", str(suite_dir)],
        cwd=tmp_path,
        env=clean_env,
        capture_output=True,
        text=True,
    )
    assert serial.returncode == 0, serial.stdout + serial.stderr
    assert json.loads((out_dir / "g1.json").read_text())["gurobi"] is None
