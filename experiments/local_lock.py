"""Coordinate local shared/exclusive compute locks with holder metadata and RSS guards.

    uv run python -m experiments.local_lock --status
    uv run python -m experiments.local_lock --shared --reason "pre-merge pytest" -- pytest -n 4 -q tests
    uv run python -m experiments.local_lock --exclusive --reason "FAA400 pricing A/B" -- python ...

``--shared`` acquires ``fcntl.LOCK_SH`` for multi-worker non-timing workloads (such as parallel
``pytest-xdist`` suites, deterministic replays, and compilation bursts) so multiple worktrees may
run concurrently while still yielding to timing benchmarks. ``--exclusive`` acquires
``fcntl.LOCK_EX`` for wall-clock or Metal GPU throughput measurements that need the machine free of
cache/bandwidth contention.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
import fcntl
import json
import math
import os
from pathlib import Path
import secrets
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import IO, Any, Literal

LockMode = Literal["shared", "exclusive"]

LOCK_PATH = Path("~/.config/congestion-utm/local-compute.lock").expanduser()
LEGACY_REL_LOCK_PATH = Path(".agent/gpu-followups-20261106/metal-benchmark.lock")
DEFAULT_SHARED_MAX_RSS_GIB = 32.0
DEFAULT_EXCLUSIVE_MAX_RSS_GIB = 48.0
DEFAULT_POLL_INTERVAL_S = 0.5
_WAIT_LOG_INTERVAL_S = 30.0
_GIB = float(1024**3)


class LocalLockError(RuntimeError):
    """Raised when lock arguments, acquisition, or command startup fail."""


@dataclass(frozen=True)
class HolderRecord:
    """
    Metadata describing one active ``local_lock`` holder process.

    Attributes
    ------------
    - pid (int): Wrapper process ID holding ``fcntl.flock``.
    - child_pid (int | None): Root child PID (and process-group ID) of the guarded command.
    - mode (LockMode): ``"shared"`` (``LOCK_SH``) or ``"exclusive"`` (``LOCK_EX``).
    - reason (str): Caller-supplied explanation of why the lock is held.
    - cwd (str): Working directory from which the command was launched.
    - worktree (str): Enclosing git worktree root, or ``cwd`` outside git.
    - started_at (str): UTC ISO-8601 timestamp when the lock was acquired.
    - max_rss_gib (float): Process-tree RSS cap enforced by the wrapper.
    - command (tuple[str, ...]): Guarded command argv tokens.
    - ps_lstart (str): ``ps -o lstart=`` fingerprint used to detect PID recycling.

    """

    pid: int
    child_pid: int | None
    mode: LockMode
    reason: str
    cwd: str
    worktree: str
    started_at: str
    max_rss_gib: float
    command: tuple[str, ...]
    ps_lstart: str = ""


def _interrupt_on_sigterm(_signum: int, _frame: object) -> None:
    """Turn SIGTERM into KeyboardInterrupt so finally blocks reap children and clear metadata."""
    raise KeyboardInterrupt


@contextmanager
def _sigterm_held() -> Iterator[None]:
    """Defer SIGTERM across multi-step state mutations so metadata never half-writes."""
    old = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, old)


def state_dir_for(lock_path: Path) -> Path:
    """Return the sidecar holder-metadata directory paired with ``lock_path``."""
    return lock_path.with_name(f"{lock_path.stem}-holders")


def gate_path_for(lock_path: Path) -> Path:
    """Return the turnstile gate-lock path giving waiting ``--exclusive`` callers priority."""
    return lock_path.with_name(f"{lock_path.name}.gate")


def _inode_matches(fh: IO[str], path: Path) -> bool:
    """Return True when open file ``fh`` still refers to the current inode at ``path``."""
    try:
        fd_stat = os.fstat(fh.fileno())
        path_stat = os.stat(path)
    except OSError:
        return False
    return (fd_stat.st_dev, fd_stat.st_ino) == (path_stat.st_dev, path_stat.st_ino)


def _git_output(cwd: Path, *args: str) -> str | None:
    """Run a read-only git query in ``cwd`` and return stripped stdout, or ``None`` outside git."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(cwd), *args],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


def detect_worktree(cwd: Path) -> Path:
    """Return the enclosing git worktree root for ``cwd``, falling back to ``cwd``."""
    top = _git_output(cwd, "rev-parse", "--show-toplevel")
    return Path(top) if top else cwd


def default_legacy_lock_path(cwd: Path) -> Path | None:
    """Locate the main checkout's legacy ``metal-benchmark.lock`` path from any worktree."""
    common = _git_output(cwd, "rev-parse", "--path-format=absolute", "--git-common-dir")
    if common is None:
        return None
    return Path(common).parent / LEGACY_REL_LOCK_PATH


def reconcile_lock_path(lock_path: Path, legacy_path: Path | None) -> Path:
    """
    Unify ``lock_path`` and ``legacy_path`` onto a single inode without breaking live holders.

    If ``legacy_path`` is currently held by an older caller on a separate regular-file inode,
    returns ``legacy_path`` so this invocation coordinates on that live inode. Once both files
    are idle, atomically replaces ``legacy_path`` with a symlink to ``lock_path`` so all future
    legacy and new callers lock the exact same inode.

    Parameters
    ------------
    - lock_path (Path): Canonical host-wide lock file path.
    - legacy_path (Path | None): Historical lock file path in the main checkout, if applicable.

    Return
    --------
    - active_path (Path): Path whose underlying inode must be locked for this operation.
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.touch(exist_ok=True)
    if legacy_path is None:
        return lock_path

    if legacy_path.is_symlink():
        try:
            if legacy_path.exists() and os.path.samefile(legacy_path, lock_path):
                return lock_path
        except OSError:
            pass

    if not legacy_path.exists() and not legacy_path.is_symlink():
        if legacy_path.parent.is_dir():
            _atomic_symlink(lock_path, legacy_path)
        return lock_path

    try:
        with open(legacy_path, "a+") as legacy_fh:
            try:
                fcntl.flock(legacy_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                # A legacy caller currently holds a lock on the old inode; coordinate with it
                # directly now and migrate to the symlink once it finishes.
                return legacy_path
            try:
                with open(lock_path, "a+") as canonical_fh:
                    try:
                        fcntl.flock(canonical_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        return lock_path
                    try:
                        _atomic_symlink(lock_path, legacy_path)
                    finally:
                        fcntl.flock(canonical_fh, fcntl.LOCK_UN)
            finally:
                fcntl.flock(legacy_fh, fcntl.LOCK_UN)
    except OSError:
        return lock_path
    return lock_path


def _atomic_symlink(target: Path, link_path: Path) -> None:
    """Atomically replace ``link_path`` with a symlink pointing to ``target``."""
    tmp = link_path.with_name(f".{link_path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        os.symlink(target, tmp)
        os.replace(tmp, link_path)
    except OSError:
        try:
            tmp.unlink()
        except OSError:
            pass


def _ps_lstart(pid: int) -> str:
    """Query ``ps`` for ``pid``'s exact start string to guard against PID reuse."""
    try:
        proc = subprocess.run(
            ["ps", "-p", str(pid), "-o", "lstart="],
            capture_output=True,
            text=True,
            timeout=3.0,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return proc.stdout.strip() if proc.returncode == 0 else ""


def _pid_is_alive(pid: int, expected_lstart: str = "") -> bool:
    """Return True when ``pid`` exists and still matches ``expected_lstart`` if recorded."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    if expected_lstart:
        current = _ps_lstart(pid)
        if current and current != expected_lstart:
            return False
    return True


def _write_holder(path: Path, record: HolderRecord) -> None:
    """Atomically write ``record`` to ``path`` inside the holder metadata directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".holder-", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(asdict(record), fh, indent=2)
            fh.write("\n")
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def load_live_holders(state_dir: Path) -> list[HolderRecord]:
    """
    Read active holder records from ``state_dir``, unlinking stale dead-PID entries.

    Parameters
    ------------
    - state_dir (Path): Sidecar directory holding per-process JSON records.

    Return
    --------
    - holders (list[HolderRecord]): Live holder metadata sorted by acquisition timestamp.
    """
    if not state_dir.is_dir():
        return []
    holders: list[HolderRecord] = []
    for entry in sorted(state_dir.glob("*.json")):
        try:
            raw = json.loads(entry.read_text(encoding="utf-8"))
            raw_mode = str(raw["mode"])
            if raw_mode not in ("shared", "exclusive"):
                raise ValueError(f"unexpected lock mode {raw_mode!r}")
            mode_val: LockMode = "shared" if raw_mode == "shared" else "exclusive"
            record = HolderRecord(
                pid=int(raw["pid"]),
                child_pid=int(raw["child_pid"]) if raw.get("child_pid") is not None else None,
                mode=mode_val,
                reason=str(raw["reason"]),
                cwd=str(raw["cwd"]),
                worktree=str(raw.get("worktree") or raw["cwd"]),
                started_at=str(raw["started_at"]),
                max_rss_gib=float(raw["max_rss_gib"]),
                command=tuple(str(part) for part in raw.get("command", ())),
                ps_lstart=str(raw.get("ps_lstart", "")),
            )
        except (OSError, ValueError, KeyError, TypeError):
            entry.unlink(missing_ok=True)
            continue
        if not _pid_is_alive(record.pid, record.ps_lstart):
            entry.unlink(missing_ok=True)
            continue
        holders.append(record)
    holders.sort(key=lambda item: (item.started_at, item.pid))
    return holders


def probe_lock_state(target_path: Path) -> str:
    """
    Non-blockingly inspect the kernel ``flock`` state on ``target_path``.

    Parameters
    ------------
    - target_path (Path): Lock file path to probe.

    Return
    --------
    - state (str): ``"free"``, ``"shared"``, or ``"exclusive"``.
    """
    if not target_path.exists():
        return "free"
    with open(target_path, "a+") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            try:
                fcntl.flock(fh, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return "exclusive"
            fcntl.flock(fh, fcntl.LOCK_UN)
            return "shared"
        fcntl.flock(fh, fcntl.LOCK_UN)
        return "free"


def probe_gate_locked(gate_path: Path) -> bool:
    """Return True when an ``--exclusive`` waiter is holding the turnstile gate lock."""
    if not gate_path.exists():
        return False
    with open(gate_path, "a+") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(fh, fcntl.LOCK_UN)
        return False


def _elapsed_str(started_at: str) -> str:
    """Format elapsed seconds since an ISO-8601 UTC timestamp for status output."""
    try:
        dt = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
        seconds = max(0.0, (datetime.now(UTC) - dt).total_seconds())
        return f"{seconds:.1f}s"
    except ValueError:
        return "?"


def _summarize_holders(state_dir: Path, kernel_state: str) -> str:
    """Build a compact one-line summary of active holders for wait diagnostics."""
    holders = load_live_holders(state_dir)
    if not holders:
        if kernel_state == "free":
            return "no active holders"
        return "held by unregistered external flock process"
    parts = [
        f"pid={h.pid} {h.mode} ({_elapsed_str(h.started_at)}, {Path(h.worktree).name}: {h.reason!r})"
        for h in holders
    ]
    return "; ".join(parts)


def format_status(lock_path: Path, legacy_path: Path | None) -> str:
    """
    Render human-readable lock status, active holders, and legacy symlink alignment.

    Parameters
    ------------
    - lock_path (Path): Canonical lock file path.
    - legacy_path (Path | None): Main checkout's legacy lock path, if inside the repo.

    Return
    --------
    - report (str): Multi-line status report suitable for stdout.
    """
    active_path = reconcile_lock_path(lock_path, legacy_path)
    state_dir = state_dir_for(lock_path)
    gate_locked = probe_gate_locked(gate_path_for(lock_path))
    holders = load_live_holders(state_dir)
    kernel_state = probe_lock_state(active_path)
    # Reconcile between probe and sidecar read: if the only holder exited right before probe,
    # re-prune once so a free lock never lists a just-exited holder.
    if kernel_state == "free" and holders:
        holders = load_live_holders(state_dir)

    gate_note = " (exclusive waiter queued)" if gate_locked else ""
    lines = [f"lock: {active_path}  state: {kernel_state}{gate_note}"]
    if legacy_path is not None:
        if legacy_path.is_symlink() and legacy_path.exists() and os.path.samefile(
            legacy_path, lock_path
        ):
            lines.append(f"legacy: {legacy_path} -> {lock_path} (unified inode)")
        elif active_path == legacy_path:
            lines.append(f"legacy: {legacy_path} (active legacy regular file; will symlink when idle)")
    if not holders:
        if kernel_state == "free":
            lines.append("holders: none")
        else:
            lines.append("holders: 1+ unregistered external flock process(es)")
        return "\n".join(lines)

    lines.append(f"holders ({len(holders)}):")
    for h in holders:
        cmd_preview = shlex.join(h.command)
        if len(cmd_preview) > 80:
            cmd_preview = cmd_preview[:77] + "..."
        lines.append(
            f"  - pid={h.pid} child={h.child_pid or '-'} mode={h.mode} "
            f"elapsed={_elapsed_str(h.started_at)} max_rss={h.max_rss_gib:.1f}GiB "
            f"worktree={h.worktree} reason={h.reason!r} cmd={cmd_preview}"
        )
    return "\n".join(lines)


def sample_process_tree_rss(
    root_pid: int,
    *,
    include_root: bool = True,
) -> tuple[set[int], int]:
    """
    Collect every PID in ``root_pid``'s process tree/group and their summed RSS in bytes.

    Includes both ``ppid`` descendants (covering grandchildren that called ``setsid``) and
    members of process group ``root_pid`` (covering grandchildren reparented to PID 1). When
    ``include_root`` is False (after ``root_pid`` has been reaped and its PID could be recycled
    by an unrelated process), seeds membership strictly from process group ``root_pid``.

    Parameters
    ------------
    - root_pid (int): Root child PID (also its session/process-group leader ID).
    - include_root (bool): Whether ``root_pid`` itself is un-reaped and safe to match by PID.

    Return
    --------
    - tree_and_rss (tuple[set[int], int]): Set of live member PIDs and summed RSS in bytes.
    """
    try:
        proc = subprocess.run(
            ["ps", "-axo", "pid=,ppid=,pgid=,rss="],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
    except (OSError, subprocess.SubprocessError):
        return set(), 0
    if proc.returncode != 0:
        return set(), 0

    rows: list[tuple[int, int, int, int]] = []
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) != 4:
            continue
        try:
            rows.append((int(parts[0]), int(parts[1]), int(parts[2]), max(0, int(parts[3]))))
        except ValueError:
            continue

    members: set[int] = {
        pid
        for pid, _ppid, pgid, _rss in rows
        if pgid == root_pid or (include_root and pid == root_pid)
    }
    changed = True
    while changed:
        changed = False
        for pid, ppid, _pgid, _rss in rows:
            if ppid in members and pid not in members:
                members.add(pid)
                changed = True

    rss_kib = sum(rss for pid, _ppid, _pgid, rss in rows if pid in members)
    return members, rss_kib * 1024


def reap_process_tree(
    proc: subprocess.Popen[bytes] | subprocess.Popen[str],
    *,
    grace_s: float = 1.5,
) -> None:
    """
    Terminate and reap ``proc`` together with every descendant and process-group member.

    Parameters
    ------------
    - proc (subprocess.Popen): Root child started with ``start_new_session=True``.
    - grace_s (float): Seconds to wait after ``SIGTERM`` before escalating to ``SIGKILL``.

    Return
    --------
    - output (None): Guarantees ``proc`` and any discovered descendants are terminated.
    """
    root_pid = proc.pid
    root_alive = proc.poll() is None
    members, _ = sample_process_tree_rss(root_pid, include_root=root_alive)
    if root_alive:
        members.add(root_pid)
    if not members:
        return

    try:
        os.killpg(root_pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass
    for pid in members:
        try:
            os.kill(pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass

    deadline = time.monotonic() + max(0.0, grace_s)
    while time.monotonic() < deadline:
        still_alive = proc.poll() is None
        remaining, _ = sample_process_tree_rss(root_pid, include_root=still_alive)
        if still_alive:
            remaining.add(root_pid)
        if not remaining:
            break
        time.sleep(min(0.05, max(0.005, deadline - time.monotonic())))
    else:
        still_alive = proc.poll() is None
        survivors, _ = sample_process_tree_rss(root_pid, include_root=still_alive)
        if still_alive:
            survivors.add(root_pid)
        try:
            os.killpg(root_pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        for pid in survivors:
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass

    if proc.poll() is None:
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass


def run_locked_command(
    *,
    mode: LockMode,
    reason: str,
    command: Sequence[str],
    max_rss_gib: float,
    lock_path: Path = LOCK_PATH,
    legacy_path: Path | None = None,
    timeout_s: float | None = None,
    poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
) -> int:
    """
    Acquire the local compute lock, register holder metadata, and guard ``command``'s RSS.

    Uses a turnstile gate lock (``<lock_path>.gate``) in front of the main lock so waiting
    ``--exclusive`` benchmarks drain active ``--shared`` holders without being starved by newly
    arriving ``--shared`` runs.

    Parameters
    ------------
    - mode (LockMode): ``"shared"`` (``LOCK_SH``) or ``"exclusive"`` (``LOCK_EX``).
    - reason (str): Non-empty human-readable description of the workload.
    - command (Sequence[str]): Executable and arguments to run in a dedicated session.
    - max_rss_gib (float): Maximum allowed process-tree RSS in GiB before termination.
    - lock_path (Path): Canonical host-wide lock file path.
    - legacy_path (Path | None): Optional legacy lock path to unify with ``lock_path``.
    - timeout_s (float | None): Optional max seconds to wait for lock acquisition.
    - poll_interval_s (float): Seconds between process-tree RSS checks.

    Return
    --------
    - exit_code (int): Child return code, ``137`` if killed for exceeding ``max_rss_gib``,
      or ``130`` if interrupted.
    """
    if mode not in ("shared", "exclusive"):
        raise LocalLockError(f"mode must be 'shared' or 'exclusive', got {mode!r}")
    if not reason.strip():
        raise LocalLockError("--reason must be non-empty")
    if not command:
        raise LocalLockError("missing command to run after '--'")
    if not math.isfinite(max_rss_gib) or max_rss_gib <= 0.0:
        raise LocalLockError(f"--max-rss-gib must be finite and positive, got {max_rss_gib!r}")
    if timeout_s is not None and (not math.isfinite(timeout_s) or timeout_s < 0.0):
        raise LocalLockError(f"--timeout-s must be finite and nonnegative, got {timeout_s!r}")
    if not math.isfinite(poll_interval_s) or poll_interval_s <= 0.0:
        raise LocalLockError(f"--poll-interval-s must be finite and positive, got {poll_interval_s!r}")

    active_path = reconcile_lock_path(lock_path, legacy_path)
    gate_path = gate_path_for(lock_path)
    gate_path.parent.mkdir(parents=True, exist_ok=True)
    gate_path.touch(exist_ok=True)
    state_dir = state_dir_for(lock_path)
    flock_op = fcntl.LOCK_SH if mode == "shared" else fcntl.LOCK_EX
    max_rss_bytes = int(max_rss_gib * _GIB)

    lock_fh = open(active_path, "a+")
    lock_held = False
    try:
        wait_started = time.monotonic()
        next_wait_log = wait_started
        waited = False
        with open(gate_path, "a+") as gate_fh:
            gate_held = False
            try:
                while True:
                    try:
                        if mode == "shared":
                            fcntl.flock(gate_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            try:
                                fcntl.flock(lock_fh, flock_op | fcntl.LOCK_NB)
                            finally:
                                fcntl.flock(gate_fh, fcntl.LOCK_UN)
                        else:
                            if not gate_held:
                                fcntl.flock(gate_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                                gate_held = True
                            fcntl.flock(lock_fh, flock_op | fcntl.LOCK_NB)

                        # Re-check that active_path was not concurrently replaced by legacy->symlink
                        # migration while we waited on an unlocked descriptor.
                        if not _inode_matches(lock_fh, active_path):
                            fcntl.flock(lock_fh, fcntl.LOCK_UN)
                            lock_fh.close()
                            active_path = reconcile_lock_path(lock_path, legacy_path)
                            lock_fh = open(active_path, "a+")
                            continue
                        lock_held = True
                        break
                    except BlockingIOError:
                        now = time.monotonic()
                        gate_note = (
                            " [exclusive waiter queued]"
                            if mode == "shared" and probe_gate_locked(gate_path)
                            else ""
                        )
                        if timeout_s is not None and (now - wait_started) >= timeout_s:
                            kernel_state = probe_lock_state(active_path)
                            summary = _summarize_holders(state_dir, kernel_state)
                            raise LocalLockError(
                                f"timed out after {timeout_s:.1f}s waiting for {mode} lock on "
                                f"{active_path} ({kernel_state}{gate_note}: {summary})"
                            ) from None
                        if now >= next_wait_log:
                            kernel_state = probe_lock_state(active_path)
                            summary = _summarize_holders(state_dir, kernel_state)
                            print(
                                f"local_lock: waiting for {mode} lock on {active_path} "
                                f"(currently {kernel_state}{gate_note}: {summary})",
                                file=sys.stderr,
                                flush=True,
                            )
                            next_wait_log = now + _WAIT_LOG_INTERVAL_S
                        waited = True
                        time.sleep(0.2)
            finally:
                if gate_held:
                    try:
                        fcntl.flock(gate_fh, fcntl.LOCK_UN)
                    except OSError:
                        pass

        if waited:
            print(
                f"local_lock: acquired {mode} lock after {time.monotonic() - wait_started:.1f}s",
                file=sys.stderr,
                flush=True,
            )

        cwd = Path.cwd()
        holder_path = state_dir / f"{os.getpid()}-{secrets.token_hex(4)}.json"
        proc: subprocess.Popen[bytes] | None = None
        reaped = False
        try:
            load_live_holders(state_dir)
            record = HolderRecord(
                pid=os.getpid(),
                child_pid=None,
                mode=mode,
                reason=reason.strip(),
                cwd=str(cwd),
                worktree=str(detect_worktree(cwd)),
                started_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                max_rss_gib=max_rss_gib,
                command=tuple(command),
                ps_lstart=_ps_lstart(os.getpid()),
            )
            _write_holder(holder_path, record)
            try:
                # Spawn outside _sigterm_held(): POSIX signal masks are inherited across
                # fork/exec, so blocking SIGTERM during Popen would mask SIGTERM in every
                # descendant (breaking multiprocessing.Process.terminate() in pool tests).
                proc = subprocess.Popen(list(command), start_new_session=True)
            except OSError as exc:
                raise LocalLockError(f"cannot start {command[0]!r}: {exc}") from exc
            with _sigterm_held():
                _write_holder(
                    holder_path,
                    HolderRecord(
                        pid=record.pid,
                        child_pid=proc.pid,
                        mode=record.mode,
                        reason=record.reason,
                        cwd=record.cwd,
                        worktree=record.worktree,
                        started_at=record.started_at,
                        max_rss_gib=record.max_rss_gib,
                        command=record.command,
                        ps_lstart=record.ps_lstart,
                    ),
                )

            run_started = time.monotonic()
            _, peak_rss_bytes = sample_process_tree_rss(
                proc.pid,
                include_root=proc.poll() is None,
            )
            if peak_rss_bytes > max_rss_bytes:
                with _sigterm_held():
                    reap_process_tree(proc, grace_s=0.5)
                    reaped = True
                print(
                    f"local_lock: killed process tree (RSS {peak_rss_bytes / _GIB:.2f} GiB "
                    f"exceeded --max-rss-gib {max_rss_gib:.2f} GiB)",
                    file=sys.stderr,
                    flush=True,
                )
                return 137

            while True:
                try:
                    proc.wait(timeout=poll_interval_s)
                    break
                except subprocess.TimeoutExpired:
                    _, rss_bytes = sample_process_tree_rss(
                        proc.pid,
                        include_root=proc.poll() is None,
                    )
                    peak_rss_bytes = max(peak_rss_bytes, rss_bytes)
                    if rss_bytes > max_rss_bytes:
                        with _sigterm_held():
                            reap_process_tree(proc, grace_s=0.5)
                            reaped = True
                        print(
                            f"local_lock: killed process tree (RSS {rss_bytes / _GIB:.2f} GiB "
                            f"exceeded --max-rss-gib {max_rss_gib:.2f} GiB)",
                            file=sys.stderr,
                            flush=True,
                        )
                        return 137

            # Reap any orphan background subprocesses remaining in proc's process group (proc
            # itself is already reaped, so include_root is False inside reap_process_tree).
            with _sigterm_held():
                reap_process_tree(proc, grace_s=0.5)
                reaped = True
            wall_s = time.monotonic() - run_started
            raw_code = proc.returncode if proc.returncode is not None else 1
            exit_code = (128 - raw_code) if raw_code < 0 else raw_code
            print(
                f"local_lock: finished ({mode}, exit={exit_code}, "
                f"wall={wall_s:.2f}s, peak_rss={peak_rss_bytes / _GIB:.2f} GiB)",
                file=sys.stderr,
                flush=True,
            )
            return exit_code
        finally:
            with _sigterm_held():
                if proc is not None and not reaped:
                    reap_process_tree(proc, grace_s=1.5)
                holder_path.unlink(missing_ok=True)
    finally:
        with _sigterm_held():
            if lock_held:
                try:
                    fcntl.flock(lock_fh, fcntl.LOCK_UN)
                except OSError:
                    pass
            lock_fh.close()


def _parse_command(remainder: Sequence[str]) -> list[str]:
    """Strip an optional leading ``--`` separator and validate that a command follows."""
    tokens = list(remainder)
    if tokens and tokens[0] == "--":
        tokens = tokens[1:]
    if not tokens:
        raise LocalLockError("nothing to run: pass '-- <command> [args...]'")
    return tokens


def main(argv: Sequence[str] | None = None) -> int:
    """
    CLI entry point for ``python -m experiments.local_lock``.

    Parameters
    ------------
    - argv (Sequence[str] | None): Command-line tokens; defaults to ``sys.argv[1:]``.

    Return
    --------
    - code (int): ``0`` for ``--status`` or successful child execution, child exit code on
      command failure, ``137`` on RSS cap breach, ``2`` on lock/argument error, ``130`` on
      interrupt.
    """
    parser = argparse.ArgumentParser(
        prog="python -m experiments.local_lock",
        description="Run local heavy or benchmark commands under LOCK_SH / LOCK_EX with RSS guard.",
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--shared",
        action="store_true",
        help="acquire LOCK_SH for heavy non-timing work (default RSS cap: 32 GiB)",
    )
    mode_group.add_argument(
        "--exclusive",
        action="store_true",
        help="acquire LOCK_EX for wall-clock or Metal benchmarks (default RSS cap: 48 GiB)",
    )
    mode_group.add_argument(
        "--status",
        action="store_true",
        help="print current lock state and live holders, cleaning up stale dead-PID records",
    )
    parser.add_argument(
        "--reason",
        default="",
        help="short explanation shown in --status and wait logs (required with --shared/--exclusive)",
    )
    parser.add_argument(
        "--max-rss-gib",
        type=float,
        default=None,
        help="process-tree RSS ceiling in GiB (default: 32 for --shared, 48 for --exclusive)",
    )
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=None,
        help="give up waiting for the lock after this many seconds (default: wait until free)",
    )
    parser.add_argument(
        "--poll-interval-s",
        type=float,
        default=DEFAULT_POLL_INTERVAL_S,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--lock-path",
        type=Path,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="-- <command> [args...]",
    )
    args = parser.parse_args(argv)

    prev_sigterm: Any = None
    installed_sigterm = threading.current_thread() is threading.main_thread()
    if installed_sigterm:
        prev_sigterm = signal.signal(signal.SIGTERM, _interrupt_on_sigterm)

    lock_path = args.lock_path.expanduser() if args.lock_path is not None else LOCK_PATH
    legacy_path = default_legacy_lock_path(Path.cwd()) if args.lock_path is None else None

    try:
        if args.status:
            if args.command:
                raise LocalLockError("--status does not take a command")
            print(format_status(lock_path, legacy_path))
            return 0
        mode: LockMode = "shared" if args.shared else "exclusive"
        default_rss = (
            DEFAULT_SHARED_MAX_RSS_GIB if mode == "shared" else DEFAULT_EXCLUSIVE_MAX_RSS_GIB
        )
        max_rss_gib = default_rss if args.max_rss_gib is None else args.max_rss_gib
        command = _parse_command(args.command)
        return run_locked_command(
            mode=mode,
            reason=args.reason,
            command=command,
            max_rss_gib=max_rss_gib,
            lock_path=lock_path,
            legacy_path=legacy_path,
            timeout_s=args.timeout_s,
            poll_interval_s=args.poll_interval_s,
        )
    except (LocalLockError, OSError) as exc:
        print(f"local_lock: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("local_lock: interrupted; child processes reaped and lock released.", file=sys.stderr)
        return 130
    finally:
        if installed_sigterm:
            signal.signal(signal.SIGTERM, prev_sigterm)


if __name__ == "__main__":
    sys.exit(main())
