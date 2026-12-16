"""Multi-machine worker discovery, peer daemon launching, and TCP channels.

Uses only the Python standard library and Slurm's ``srun`` (plus a local-subprocess mode
for deterministic multi-host tests) so a single column-generation solve can spread
persistent pricing workers across multiple compute nodes on MIT SuperCloud without extra
cluster dependencies.
"""

from __future__ import annotations

import errno
import multiprocessing as mp
import multiprocessing.connection as mp_connection
import os
import pickle
import re
import resource
import secrets
import selectors
import signal
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

_NOFILE_TARGET = 65536
_POLL_SLICE_S = 0.2
_ACCEPT_TIMEOUT_S = 5.0
_DEFAULT_GRACE_S = 0.5
_DEFAULT_KILL_S = 5.0
REMOTE_DRAIN_WAIT_S = 0.25
_RANGE_RE = re.compile(r"^(\d+)-(\d+)$")
_ENV_HOST_OVERRIDE = "COLGEN_WORKER_HOSTS"
_ENV_LAUNCHER_OVERRIDE = "COLGEN_WORKER_LAUNCHER"


class WorkerHostError(RuntimeError):
    """Raised when a remote worker host or peer daemon fails unexpectedly."""


class WorkerHostTimeout(TimeoutError):
    """Raised when starting or accepting remote worker hosts exceeds the deadline."""


def ensure_nofile_limit(target: int = _NOFILE_TARGET) -> None:
    """
    Raise the process open-file soft limit up to ``target`` when the hard limit allows.

    Parameters
    ------------
    - target (int): desired minimum soft ``RLIMIT_NOFILE`` descriptor count.

    Return
    --------
    - output (None): updates the current process limit in place if permitted.
    """
    if target < 1:
        return
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    except (OSError, ValueError):
        return
    desired = target if hard == resource.RLIM_INFINITY else min(int(hard), int(target))
    if desired <= soft:
        return
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (desired, hard))
    except (OSError, ValueError):
        return


def _split_top_level_commas(text: str) -> list[str]:
    """Split a Slurm hostlist on commas outside bracket expressions."""
    parts: list[str] = []
    depth = 0
    start = 0
    for index, ch in enumerate(text):
        if ch == "[":
            depth += 1
        elif ch == "]":
            if depth <= 0:
                raise ValueError(f"unmatched ']' in Slurm nodelist {text!r}")
            depth -= 1
        elif ch == "," and depth == 0:
            item = text[start:index].strip()
            if item:
                parts.append(item)
            start = index + 1
    if depth != 0:
        raise ValueError(f"unclosed '[' in Slurm nodelist {text!r}")
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _expand_bracket_token(token: str) -> list[str]:
    """Expand Slurm bracketed numeric ranges within one hostlist token."""
    open_idx = token.find("[")
    if open_idx == -1:
        if "]" in token:
            raise ValueError(f"unmatched ']' in Slurm token {token!r}")
        return [token]
    close_idx = token.find("]", open_idx + 1)
    if close_idx == -1:
        raise ValueError(f"unclosed '[' in Slurm token {token!r}")
    prefix = token[:open_idx]
    body = token[open_idx + 1:close_idx]
    suffix_items = _expand_bracket_token(token[close_idx + 1:])
    if not body:
        raise ValueError(f"empty bracket expression in Slurm token {token!r}")
    expanded: list[str] = []
    for item in body.split(","):
        item = item.strip()
        if not item:
            raise ValueError(f"empty item in Slurm token {token!r}")
        match = _RANGE_RE.match(item)
        if match:
            low_s, high_s = match.groups()
            low, high = int(low_s), int(high_s)
            if low > high:
                raise ValueError(f"descending range {item!r} in Slurm token {token!r}")
            width = len(low_s) if low_s.startswith("0") else 0
            choices = [f"{num:0{width}d}" if width else str(num) for num in range(low, high + 1)]
        else:
            choices = [item]
        for choice in choices:
            for suffix in suffix_items:
                expanded.append(f"{prefix}{choice}{suffix}")
    return expanded


def expand_slurm_nodelist(nodelist: str) -> tuple[str, ...]:
    """
    Expand a Slurm compact nodelist expression into ordered unique hostnames.

    Parameters
    ------------
    - nodelist (str): Slurm expression such as ``d-3-1-[3-4],d-3-2-1``.

    Return
    --------
    - output (tuple[str, ...]): deduplicated hostnames in allocation order.
    """
    raw = nodelist.strip()
    if not raw:
        return ()
    try:
        hosts: list[str] = []
        for token in _split_top_level_commas(raw):
            hosts.extend(_expand_bracket_token(token))
        return tuple(dict.fromkeys(h for h in hosts if h))
    except ValueError:
        try:
            proc = subprocess.run(
                ["scontrol", "show", "hostnames", raw],
                capture_output=True, text=True, check=False,
            )
        except OSError as exc:
            raise ValueError(f"cannot parse Slurm nodelist {nodelist!r}: {exc}") from exc
        if proc.returncode != 0:
            raise ValueError(f"cannot parse Slurm nodelist {nodelist!r}: {proc.stderr.strip()}")
        return tuple(dict.fromkeys(line.strip() for line in proc.stdout.splitlines() if line.strip()))


def _env_positive_int(name: str) -> int:
    """Return a positive integer environment value or 0 when unset or unparseable."""
    raw = os.environ.get(name, "").strip()
    try:
        value = int(raw)
    except ValueError:
        return 0
    return value if value > 0 else 0


def allocated_worker_hosts() -> tuple[str, ...]:
    """
    Return the ordered hostnames available to pricing workers, with the head node first.

    Reads ``COLGEN_WORKER_HOSTS`` when set (used by multi-host local tests), otherwise
    inspects ``SLURM_JOB_NUM_NODES`` / ``SLURM_NNODES`` and ``SLURM_JOB_NODELIST`` /
    ``SLURM_NODELIST``, and falls back to the current local host name.

    Parameters
    ------------
    - None

    Return
    --------
    - output (tuple[str, ...]): one or more unique hostnames with the coordinator host at index 0.
    """
    override = os.environ.get(_ENV_HOST_OVERRIDE, "").strip()
    if override:
        hosts = tuple(dict.fromkeys(part.strip() for part in override.split(",") if part.strip()))
        if hosts:
            return hosts
    n_nodes = _env_positive_int("SLURM_JOB_NUM_NODES") or _env_positive_int("SLURM_NNODES")
    nodelist = (
        os.environ.get("SLURM_JOB_NODELIST", "").strip()
        or os.environ.get("SLURM_NODELIST", "").strip()
    )
    if n_nodes >= 2 and nodelist:
        hosts = expand_slurm_nodelist(nodelist)
        if hosts:
            head_raw = (os.environ.get("SLURMD_NODENAME", "").strip() or socket.gethostname()).strip()
            head_short = head_raw.split(".", 1)[0]
            matched = next(
                (host for host in hosts if host == head_raw or host.split(".", 1)[0] == head_short),
                None,
            )
            if matched is not None and matched != hosts[0]:
                return (matched, *(host for host in hosts if host != matched))
            return hosts
    local = socket.gethostname().split(".", 1)[0] or "localhost"
    return (local,)


def allocated_node_count() -> int:
    """
    Return the number of worker hosts allocated to the current process.

    Parameters
    ------------
    - None

    Return
    --------
    - output (int): at least 1, reflecting ``COLGEN_WORKER_HOSTS`` or Slurm node allocation.
    """
    return max(1, len(allocated_worker_hosts()))


def workers_per_host_counts(n_workers: int, n_nodes: int) -> tuple[int, ...]:
    """
    Split ``n_workers`` across ``min(n_nodes, n_workers)`` hosts, biasing remainders to peers.

    Host 0 also runs the coordinator and master solver, so any indivisible remainder workers
    are placed on trailing peer hosts first.

    Parameters
    ------------
    - n_workers (int): total worker processes (must be >= 1).
    - n_nodes (int): available hosts (must be >= 1).

    Return
    --------
    - output (tuple[int, ...]): worker count per active host, summing to ``n_workers``.
    """
    total = int(n_workers)
    nodes = int(n_nodes)
    if total < 1:
        raise ValueError("n_workers must be >= 1")
    if nodes < 1:
        raise ValueError("n_nodes must be >= 1")
    active = min(nodes, total)
    base, rem = divmod(total, active)
    return tuple(base + (1 if idx >= active - rem else 0) for idx in range(active))


def split_workers_across_hosts(
    n_workers: int, hosts: Sequence[str],
) -> tuple[tuple[str, tuple[int, ...]], ...]:
    """
    Partition global worker indices ``0 .. n_workers - 1`` across the given host list.

    Parameters
    ------------
    - n_workers (int): total worker processes across all hosts (must be >= 1).
    - hosts (Sequence[str]): ordered hostnames with the head node at index 0.

    Return
    --------
    - output (tuple[tuple[str, tuple[int, ...]], ...]): ``(host, worker_indices)`` pairs.
    """
    unique_hosts = tuple(dict.fromkeys(h.strip() for h in hosts if h.strip())) or ("localhost",)
    counts = workers_per_host_counts(n_workers, len(unique_hosts))
    assignments: list[tuple[str, tuple[int, ...]]] = []
    offset = 0
    for host, count in zip(unique_hosts, counts, strict=False):
        assignments.append((host, tuple(range(offset, offset + count))))
        offset += count
    return tuple(assignments)


def _configure_connection_socket(conn: Connection) -> None:
    """Enable low-latency TCP options on a socket-backed ``Connection`` without owning its fd."""
    try:
        fd = conn.fileno()
    except (AttributeError, OSError, ValueError):
        return
    try:
        sock = socket.socket(fileno=fd)
    except OSError:
        return
    try:
        if sock.family not in (socket.AF_INET, socket.AF_INET6):
            return
        for level, opt in ((socket.IPPROTO_TCP, socket.TCP_NODELAY),
                           (socket.SOL_SOCKET, socket.SO_KEEPALIVE)):
            try:
                sock.setsockopt(level, opt, 1)
            except OSError:
                pass
    finally:
        # Detaching prevents temporary wrapper GC from closing the Connection's underlying fd.
        sock.detach()


class _TimedHandshakeConn:
    """Guard ``deliver_challenge`` / ``answer_challenge`` reads with ``conn.poll(timeout)``.

    ``multiprocessing.connection.Connection`` uses raw ``os.read``/``os.write`` on a blocking
    descriptor, so ``socket.settimeout`` (which flips ``O_NONBLOCK``) must never be used on it.
    """

    def __init__(self, conn: Connection, timeout: float) -> None:
        """Wrap ``conn`` so each handshake read waits at most ``timeout`` seconds."""
        self._conn = conn
        self._timeout = timeout

    def send_bytes(self, buf: bytes) -> None:
        """Forward challenge or welcome bytes directly to ``conn``."""
        self._conn.send_bytes(buf)

    def recv_bytes(self, maxlength: int | None = None) -> bytes:
        """Wait up to ``self._timeout`` for incoming challenge bytes before reading."""
        if not self._conn.poll(self._timeout):
            raise TimeoutError("timed out waiting for authentication challenge bytes")
        return self._conn.recv_bytes(maxlength)


def mark_process_dead(proc: Any) -> None:
    """Mark a remote worker handle locally dead when ``proc`` supports ``mark_dead()``."""
    fn = getattr(proc, "mark_dead", None)
    if callable(fn):
        fn()


def pool_host_counts(pool: Any) -> dict[str, int]:
    """Return a pricing pool's ``host_worker_counts`` mapping, or ``{}`` for None or stubs."""
    counts = getattr(pool, "host_worker_counts", None)
    return counts if isinstance(counts, dict) else {}


def _launcher_mode() -> str:
    """Return ``'local'`` for local multi-host test runs or ``'srun'`` on Slurm."""
    explicit = os.environ.get(_ENV_LAUNCHER_OVERRIDE, "").strip().lower()
    if explicit in ("local", "srun"):
        return explicit
    if os.environ.get(_ENV_HOST_OVERRIDE, "").strip() and not os.environ.get("SLURM_JOB_ID", "").strip():
        return "local"
    return "srun"


def _repo_root() -> Path:
    """Return the workspace or shipped-snapshot root containing ``freespace_sim``."""
    return Path(__file__).resolve().parents[3]


def _bridge_env(base_env: Mapping[str, str], host: str, port: int, authkey: bytes, root: Path) -> dict[str, str]:
    """Build the environment handed to peer daemon subprocesses."""
    env = {
        key: value for key, value in base_env.items()
        if not key.startswith("_COLGEN_BRIDGE_") and not key.startswith("_COLGEN_PEER_")
    }
    env["_COLGEN_BRIDGE_HOST"] = host
    env["_COLGEN_BRIDGE_PORT"] = str(port)
    env["_COLGEN_BRIDGE_AUTHKEY"] = authkey.hex()
    env["_COLGEN_BRIDGE_ROOT"] = str(root)
    existing_pp = env.get("PYTHONPATH", "")
    root_str = str(root)
    entries = [p for p in existing_pp.split(os.pathsep) if p] if existing_pp else []
    if not entries or entries[0] != root_str:
        env["PYTHONPATH"] = os.pathsep.join([root_str, *entries])
    return env


def _read_proc_output(output_file: Any) -> str:
    """Read captured stdout/stderr from a launcher temporary file."""
    if output_file is None:
        return ""
    try:
        output_file.flush()
        output_file.seek(0)
        return output_file.read().strip()
    except OSError:
        return ""


def _remote_worker_bootstrap(
    host: str, port: int, authkey: bytes, worker_index: int,
    target: Callable[..., Any], worker_args: tuple[Any, ...],
) -> None:
    """
    Connect a newly spawned remote worker directly to Node 0 and run its pool entry point.

    Opening the TCP ``Client`` inside the child process ensures no parent or daemon process
    retains a duplicate descriptor, so an OOM kill closes the socket immediately.

    Parameters
    ------------
    - host (str): Node 0 listener address.
    - port (int): Node 0 listener TCP port.
    - authkey (bytes): shared HMAC authentication key.
    - worker_index (int): global worker index assigned to this worker.
    - target (Callable): worker main loop accepting ``(conn, *worker_args)``.
    - worker_args (tuple): trailing arguments forwarded to ``target``.

    Return
    --------
    - output (None): runs until ``target`` returns or exits on connection failure.
    """
    ensure_nofile_limit()
    conn = mp_connection.Client((host, int(port)), family="AF_INET", authkey=authkey)
    _configure_connection_socket(conn)
    try:
        conn.send(("worker_hello", int(worker_index), os.getpid()))
        target(conn, *worker_args)
    finally:
        try:
            conn.close()
        except OSError:
            pass


class _RemoteWorkerProcess:
    """Process-like handle exposing the ``BaseProcess`` interface for a remote TCP worker.

    Attributes
    ------------
    - worker_index (int): global worker index in the pool.
    - host (str): hostname running this worker.
    - pid (int | None): OS PID reported by the remote worker process.
    - sentinel (None): always ``None``; callers omit ``None`` sentinels from
      ``mp_connection.wait`` and detect death via data-socket EOF or control events.

    """

    sentinel = None

    def __init__(
        self, worker_index: int, host: str, host_group: "RemoteHostGroup", pid: int | None = None,
    ) -> None:
        """Bind a handle to ``worker_index`` managed by ``host_group``."""
        self.worker_index = int(worker_index)
        self.host = host
        self._host_group = host_group
        self.pid = pid
        self._dead = False

    def mark_dead(self) -> None:
        """Record locally that the worker's socket or process has exited."""
        self._dead = True

    def is_alive(self) -> bool:
        """
        Report whether this remote worker is still alive.

        Parameters
        ------------
        - None

        Return
        --------
        - output (bool): False once EOF, worker exit, or host-group shutdown has been observed.
        """
        if self._dead:
            return False
        self._host_group.poll_events()
        if self._host_group.is_worker_dead(self.worker_index) or self._host_group.is_closed:
            self._dead = True
            return False
        return True

    def kill(self) -> None:
        """Request the owning peer daemon to ``SIGKILL`` this remote worker."""
        self._dead = True
        self._host_group.kill_worker(self.worker_index)

    def join(self, timeout: float | None = None) -> None:
        """
        Wait up to ``timeout`` seconds for the peer daemon to confirm this worker exited.

        Parameters
        ------------
        - timeout (float | None): maximum seconds to wait; ``None`` waits until exit or close.

        Return
        --------
        - output (None)
        """
        if self._host_group.wait_worker_exit(self.worker_index, timeout):
            self._dead = True


class RemoteHostGroup:
    """Coordinator-side lifecycle and peer-daemon control plane for multi-node pricing pools.

    Attributes
    ------------
    - launcher (str): ``'srun'`` on Slurm or ``'local'`` for local subprocess tests.
    - is_closed (bool): True once :meth:`close` has torn down daemons and listeners.

    """

    def __init__(
        self, peer_assignments: Sequence[tuple[str, Sequence[int]]], *,
        launcher: str | None = None,
    ) -> None:
        """
        Prepare peer assignments and authentication secret without spawning processes yet.

        Parameters
        ------------
        - peer_assignments (Sequence[tuple[str, Sequence[int]]]): ``(host, worker_indices)``
          for each peer machine (excluding head node 0).
        - launcher (str | None): optional override (``'srun'`` or ``'local'``).

        Return
        --------
        - output (None)
        """
        self._peers: tuple[tuple[int, str, tuple[int, ...]], ...] = tuple(
            (rank, host, tuple(int(w) for w in indices))
            for rank, (host, indices) in enumerate(peer_assignments)
        )
        if not self._peers:
            raise ValueError("RemoteHostGroup requires at least one peer host")
        self._host_to_rank: dict[str, int] = {}
        self._worker_to_peer: dict[int, int] = {}
        self._worker_to_host: dict[int, str] = {}
        for rank, host, indices in self._peers:
            short_host = host.strip().split(".", 1)[0]
            if not short_host or short_host in self._host_to_rank:
                raise ValueError(f"duplicate or empty peer host {host!r}")
            self._host_to_rank[short_host] = rank
            for w in indices:
                self._worker_to_peer[w] = rank
                self._worker_to_host[w] = host
        self.launcher = launcher or _launcher_mode()
        self._authkey = secrets.token_bytes(32)
        self._listener: mp_connection.Listener | None = None
        self._connect_host = "127.0.0.1"
        self._launch_procs: list[tuple[subprocess.Popen[str], Any]] = []
        self._control_conns: dict[int, Connection] = {}
        self._dead_workers: set[int] = set()
        self._daemon_errors: list[str] = []
        self._worker_handles: dict[int, _RemoteWorkerProcess] = {}
        self._closed = False

    @property
    def is_closed(self) -> bool:
        """Return True after :meth:`close` has finished or started."""
        return self._closed

    def is_worker_dead(self, worker_index: int) -> bool:
        """Return True if peer control events or socket failure marked ``worker_index`` dead."""
        return worker_index in self._dead_workers

    def control_connections(self) -> tuple[Connection, ...]:
        """Return currently open peer-daemon control connections."""
        return tuple(self._control_conns.values())

    def _open_listener(self, head_host: str) -> tuple[str, int]:
        """Bind an authenticated AF_INET listener with backlog sized for all remote connections."""
        backlog = max(128, 2 * (len(self._worker_to_peer) + len(self._peers)))
        if self.launcher == "local":
            bind_host = connect_host = "127.0.0.1"
        else:
            effective_head = head_host
            if not effective_head or effective_head == "localhost":
                effective_head = (
                    os.environ.get("SLURMD_NODENAME", "").strip()
                    or socket.gethostname().split(".", 1)[0]
                )
            connect_host = socket.gethostbyname(effective_head)
            bind_host = connect_host
        try:
            self._listener = mp_connection.Listener(
                (bind_host, 0), family="AF_INET", backlog=backlog, authkey=self._authkey,
            )
        except OSError as exc:
            if exc.errno != errno.EADDRNOTAVAIL or bind_host == "0.0.0.0":
                raise
            self._listener = mp_connection.Listener(
                ("0.0.0.0", 0), family="AF_INET", backlog=backlog, authkey=self._authkey,
            )
        self._connect_host = connect_host
        return connect_host, int(self._listener.address[1])

    def _check_launchers(self) -> None:
        """Raise ``WorkerHostError`` if a peer daemon reported an error or launcher exited."""
        if self._daemon_errors:
            raise WorkerHostError(f"peer daemon failed:\n{self._daemon_errors[0]}")
        for proc, output_file in self._launch_procs:
            code = proc.poll()
            if code is not None:
                output = _read_proc_output(output_file)
                suffix = f": {output[-1000:]}" if output else ""
                raise WorkerHostError(f"peer launcher exited with status {code}{suffix}")

    def _accept_with_deadline(
        self, deadline: float | None, clock: Callable[[], float], *, watch_controls: bool = False,
    ) -> Connection:
        """Accept one authenticated TCP connection without blocking past deadlines or daemon errors."""
        assert self._listener is not None
        listener_sock = self._listener._listener._socket
        while True:
            if watch_controls:
                self.poll_events()
                if self._dead_workers:
                    dead_str = sorted(self._dead_workers)
                    raise WorkerHostError(f"remote workers exited during startup: {dead_str}")
            self._check_launchers()
            if deadline is not None and clock() >= deadline:
                raise WorkerHostTimeout("timed out waiting for peer worker connection")
            wait_s = _POLL_SLICE_S if deadline is None else min(_POLL_SLICE_S, max(0.0, deadline - clock()))
            sel = selectors.DefaultSelector()
            try:
                sel.register(listener_sock, selectors.EVENT_READ, data="listener")
                if watch_controls:
                    for conn in self._control_conns.values():
                        try:
                            sel.register(conn.fileno(), selectors.EVENT_READ, data="control")
                        except (OSError, ValueError):
                            pass
                events = sel.select(wait_s)
            finally:
                sel.close()
            if watch_controls and any(key.data == "control" for key, _ in events):
                self.poll_events()
                if self._dead_workers:
                    dead_str = sorted(self._dead_workers)
                    raise WorkerHostError(f"remote workers exited during startup: {dead_str}")
            if not any(key.data == "listener" for key, _ in events):
                continue
            rem = _ACCEPT_TIMEOUT_S if deadline is None else min(_ACCEPT_TIMEOUT_S, max(0.1, deadline - clock()))
            listener_sock.settimeout(rem)
            try:
                conn = self._listener._listener.accept()
            except TimeoutError:
                continue
            except OSError as exc:
                raise WorkerHostError(f"accepting remote worker connection failed: {exc}") from exc
            finally:
                try:
                    listener_sock.settimeout(None)
                except OSError:
                    pass
            try:
                if self._authkey:
                    timed = _TimedHandshakeConn(conn, rem)
                    mp_connection.deliver_challenge(timed, self._authkey)  # type: ignore[arg-type]
                    mp_connection.answer_challenge(timed, self._authkey)  # type: ignore[arg-type]
            except TimeoutError:
                try:
                    conn.close()
                except OSError:
                    pass
                continue
            except (mp.AuthenticationError, EOFError, OSError) as exc:
                try:
                    conn.close()
                except OSError:
                    pass
                raise WorkerHostError(f"remote worker authentication failed: {exc}") from exc
            _configure_connection_socket(conn)
            return conn

    def _recv_handshake(
        self, conn: Connection, deadline: float | None, clock: Callable[[], float], label: str,
    ) -> Any:
        """Receive one initial handshake tuple from ``conn`` within ``deadline``."""
        while True:
            self._check_launchers()
            if deadline is not None and clock() >= deadline:
                conn.close()
                raise WorkerHostTimeout(f"timed out waiting for {label} handshake")
            rem = (
                _POLL_SLICE_S if deadline is None else min(_POLL_SLICE_S, max(0.05, deadline - clock()))
            )
            try:
                if not conn.poll(rem):
                    continue
                return conn.recv()
            except (EOFError, OSError, pickle.UnpicklingError) as exc:
                conn.close()
                raise WorkerHostError(f"{label} closed before handshake: {exc}") from exc

    def start_daemons(
        self, spec_by_peer: Mapping[int, dict[str, Any]], *,
        head_host: str = "localhost", deadline: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """
        Launch peer daemons across allocated peer machines and send each its worker spawn spec.

        Parameters
        ------------
        - spec_by_peer (Mapping[int, dict[str, Any]]): payload keyed by peer rank ``0 .. P - 1``.
        - head_host (str): hostname of Node 0 visible to peer hosts (ignored in local mode).
        - deadline (float | None): optional absolute monotonic cutoff using ``clock``.
        - clock (Callable[[], float]): monotonic clock matching ``deadline``.

        Return
        --------
        - output (None): returns once every peer daemon has connected and received its spec.
        """
        if self._closed:
            raise WorkerHostError("RemoteHostGroup is closed")
        if set(spec_by_peer) != {rank for rank, _, _ in self._peers}:
            raise ValueError("spec_by_peer keys must match peer ranks")
        try:
            ensure_nofile_limit()
            root = _repo_root()
            connect_host, port = self._open_listener(head_host)
            base_env = _bridge_env(os.environ, connect_host, port, self._authkey, root)
            if self.launcher == "local":
                for rank, host, _ in self._peers:
                    env = dict(base_env)
                    env["_COLGEN_PEER_RANK"] = str(rank)
                    env["_COLGEN_PEER_HOST"] = host
                    out_file = tempfile.TemporaryFile(mode="w+")
                    proc = subprocess.Popen(
                        [sys.executable, "-m", "freespace_sim.planner.colgen.worker_hosts"],
                        cwd=str(root), env=env, stdin=subprocess.DEVNULL,
                        stdout=out_file, stderr=subprocess.STDOUT, text=True,
                        start_new_session=True,
                    )
                    self._launch_procs.append((proc, out_file))
            else:
                cpus = (
                    _env_positive_int("SLURM_CPUS_PER_TASK")
                    or _env_positive_int("SLURM_CPUS_ON_NODE")
                    or (os.cpu_count() or 1)
                )
                peer_hosts = [host for _, host, _ in self._peers]
                cmd = [
                    "srun", "--overlap", "--kill-on-bad-exit=1",
                    "--nodes", str(len(peer_hosts)),
                    "--ntasks", str(len(peer_hosts)),
                    "--ntasks-per-node=1",
                    "--cpus-per-task", str(cpus),
                    "--nodelist", ",".join(peer_hosts),
                    sys.executable, "-m", "freespace_sim.planner.colgen.worker_hosts",
                ]
                out_file = tempfile.TemporaryFile(mode="w+")
                proc = subprocess.Popen(
                    cmd, cwd=str(root), env=base_env, stdin=subprocess.DEVNULL,
                    stdout=out_file, stderr=subprocess.STDOUT, text=True,
                    start_new_session=True,
                )
                self._launch_procs.append((proc, out_file))

            while len(self._control_conns) < len(self._peers):
                conn = self._accept_with_deadline(deadline, clock, watch_controls=False)
                hello = self._recv_handshake(conn, deadline, clock, "peer daemon")
                tag = hello[0] if isinstance(hello, tuple) and hello else None
                if tag == "daemon_hello" and len(hello) == 4:
                    reported_host = str(hello[2]).strip()
                    rank = self._host_to_rank.get(reported_host.split(".", 1)[0])
                    if rank is None or rank in self._control_conns:
                        conn.close()
                        raise WorkerHostError(
                            f"unexpected or duplicate peer daemon host {reported_host!r}"
                        )
                    self._control_conns[rank] = conn
                else:
                    conn.close()
                    raise WorkerHostError(f"unexpected handshake message {hello!r}")

            for rank, conn in sorted(self._control_conns.items()):
                try:
                    conn.send(("spawn_spec", spec_by_peer[rank]))
                except (EOFError, OSError) as exc:
                    raise WorkerHostError(f"failed sending spawn spec to peer {rank}: {exc}") from exc
        except BaseException:
            self.close(graceful=False)
            raise

    def accept_workers(
        self, *, deadline: float | None = None, clock: Callable[[], float] = time.monotonic,
    ) -> dict[int, tuple[Connection, _RemoteWorkerProcess]]:
        """
        Accept direct TCP connections from every remote worker spawned by the peer daemons.

        Parameters
        ------------
        - deadline (float | None): optional absolute monotonic cutoff using ``clock``.
        - clock (Callable[[], float]): monotonic clock matching ``deadline``.

        Return
        --------
        - output (dict[int, tuple[Connection, _RemoteWorkerProcess]]): per-worker channel parts.
        """
        if self._closed:
            raise WorkerHostError("RemoteHostGroup is closed")
        accepted: dict[int, tuple[Connection, int]] = {}
        try:
            while len(accepted) < len(self._worker_to_peer):
                conn = self._accept_with_deadline(deadline, clock, watch_controls=True)
                hello = self._recv_handshake(conn, deadline, clock, "remote worker")
                if not (isinstance(hello, tuple) and len(hello) == 3 and hello[0] == "worker_hello"):
                    conn.close()
                    raise WorkerHostError(f"expected worker_hello, got {hello!r}")
                worker_index, worker_pid = int(hello[1]), int(hello[2])
                if worker_index not in self._worker_to_peer or worker_index in accepted:
                    conn.close()
                    raise WorkerHostError(f"unexpected or duplicate remote worker {worker_index!r}")
                accepted[worker_index] = (conn, worker_pid)
            if self._listener is not None:
                self._listener.close()
                self._listener = None
            result: dict[int, tuple[Connection, _RemoteWorkerProcess]] = {}
            for worker_index, (conn, worker_pid) in sorted(accepted.items()):
                handle = _RemoteWorkerProcess(
                    worker_index, self._worker_to_host[worker_index], self, pid=worker_pid,
                )
                self._worker_handles[worker_index] = handle
                result[worker_index] = (conn, handle)
            return result
        except BaseException:
            for conn, _ in accepted.values():
                try:
                    conn.close()
                except OSError:
                    pass
            self.close(graceful=False)
            raise

    def _mark_peer_dead(self, rank: int) -> None:
        """Mark all workers hosted by peer ``rank`` dead and drop its control connection."""
        for w, owner_rank in self._worker_to_peer.items():
            if owner_rank == rank:
                self._dead_workers.add(w)
                handle = self._worker_handles.get(w)
                if handle is not None:
                    handle.mark_dead()
        conn = self._control_conns.pop(rank, None)
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass

    def poll_events(self) -> set[int]:
        """
        Drain pending daemon control messages without blocking and return dead worker indices.

        Parameters
        ------------
        - None

        Return
        --------
        - output (set[int]): worker indices known to have exited or lost their peer daemon.
        """
        for rank, conn in list(self._control_conns.items()):
            try:
                while conn.poll(0.0):
                    msg = conn.recv()
                    tag = msg[0] if isinstance(msg, tuple) and msg else None
                    if tag == "worker_exit" and len(msg) >= 2:
                        worker_index = int(msg[1])
                        self._dead_workers.add(worker_index)
                        handle = self._worker_handles.get(worker_index)
                        if handle is not None:
                            handle.mark_dead()
                    elif tag == "daemon_error":
                        detail = str(msg[1]) if len(msg) > 1 else "peer daemon failed"
                        self._daemon_errors.append(detail)
                        self._mark_peer_dead(rank)
            except (EOFError, OSError):
                self._mark_peer_dead(rank)
        return set(self._dead_workers)

    def wait_worker_exit(self, worker_index: int, timeout: float | None = None) -> bool:
        """
        Wait up to ``timeout`` seconds for ``worker_index`` exit confirmation from its daemon.

        Parameters
        ------------
        - worker_index (int): global worker index to check.
        - timeout (float | None): maximum wait seconds; ``None`` waits until exit or close.

        Return
        --------
        - output (bool): True once the worker is known dead.
        """
        self.poll_events()
        if worker_index in self._dead_workers or self._closed:
            return True
        rank = self._worker_to_peer.get(worker_index)
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        while worker_index not in self._dead_workers and not self._closed:
            conn = self._control_conns.get(rank) if rank is not None else None
            if conn is None:
                self._dead_workers.add(worker_index)
                return True
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            if remaining == 0.0:
                self.poll_events()
                break
            wait_s = _POLL_SLICE_S if remaining is None else min(_POLL_SLICE_S, remaining)
            try:
                mp_connection.wait([conn], wait_s)
            except (OSError, ValueError):
                self._mark_peer_dead(rank)
                return True
            self.poll_events()
            if deadline is not None and time.monotonic() >= deadline:
                break
        return worker_index in self._dead_workers

    def kill_worker(self, worker_index: int) -> None:
        """
        Ask the owning peer daemon to ``SIGKILL`` ``worker_index``.

        Parameters
        ------------
        - worker_index (int): global worker index to terminate.

        Return
        --------
        - output (None)
        """
        rank = self._worker_to_peer.get(worker_index)
        if rank is None:
            return
        conn = self._control_conns.get(rank)
        if conn is None:
            return
        try:
            conn.send(("kill_worker", int(worker_index)))
        except (OSError, ValueError):
            pass

    def close(
        self, *, graceful: bool = False, grace_s: float = _DEFAULT_GRACE_S,
        kill_s: float = _DEFAULT_KILL_S,
    ) -> None:
        """
        Shut down peer daemons and launcher subprocesses within bounded grace windows.

        Parameters
        ------------
        - graceful (bool): allow peer daemons a brief grace window to reap exiting workers.
        - grace_s (float): graceful worker exit wait seconds forwarded to daemons.
        - kill_s (float): bounded wait seconds when reaping killed launcher processes.

        Return
        --------
        - output (None)
        """
        self._closed = True
        if self._listener is not None:
            try:
                self._listener.close()
            except OSError:
                pass
            self._listener = None
        for conn in self._control_conns.values():
            try:
                conn.send(("shutdown", bool(graceful)))
            except (OSError, ValueError):
                pass
        wait_limit = (grace_s + 1.0) if graceful else 1.0
        wait_until = time.monotonic() + max(0.2, wait_limit)
        for proc, _ in self._launch_procs:
            try:
                proc.wait(timeout=max(0.0, wait_until - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
        for conn in list(self._control_conns.values()):
            try:
                conn.close()
            except OSError:
                pass
        self._control_conns.clear()
        for proc, _ in self._launch_procs:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except OSError:
                    proc.kill()
        reap_until = time.monotonic() + max(0.5, kill_s)
        for proc, output_file in self._launch_procs:
            try:
                proc.wait(timeout=max(0.0, reap_until - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
            finally:
                try:
                    output_file.close()
                except OSError:
                    pass
        self._launch_procs.clear()


def _warm_peer_node(spec: Mapping[str, Any]) -> None:
    """Pre-warm node-local JIT caches once per peer node before spawning local workers."""
    kind = spec.get("kind")
    if kind == "dp":
        from . import bootstrap_kernel, dp_kernel

        dp_kernel.warm_kernel()
        bootstrap_kernel.warm_kernel()
    elif kind == "zeta":
        if spec.get("warm_hub"):
            from ..zeta.hub_distance import warm_hub_distance

            warm_hub_distance()
        if spec.get("warm_endpoint_dp"):
            from ..zeta.endpoint_dp import warm_endpoint_dp

            warm_endpoint_dp()


def _spawn_peer_workers(
    spec: Mapping[str, Any], host: str, port: int, authkey: bytes,
) -> dict[int, mp.process.BaseProcess]:
    """Spawn all local worker processes belonging to one peer daemon."""
    ctx = mp.get_context("spawn")
    target = spec["target"]
    kind = spec["kind"]
    procs: dict[int, mp.process.BaseProcess] = {}
    if kind == "zeta":
        params = spec["params"]
        native_artifact = spec.get("native_artifact")
        warm_ep_dp = bool(spec.get("warm_endpoint_dp", False))
        warm_hub = bool(spec.get("warm_hub", False))
        for worker_index in spec["worker_indices"]:
            worker_args: tuple[Any, ...] = (
                int(worker_index), params, native_artifact, warm_ep_dp, warm_hub,
            )
            proc = ctx.Process(
                target=_remote_worker_bootstrap,
                args=(host, port, authkey, int(worker_index), target, worker_args),
                daemon=True,
            )
            proc.start()
            procs[int(worker_index)] = proc
    elif kind == "dp":
        cfg = spec["cfg"]
        params = spec["params"]
        catalog = spec["catalog"]
        forbidden_rows = spec.get("forbidden_rows", frozenset())
        ground_pad_rows = bool(spec.get("ground_pad_rows", False))
        for worker_index, worker_requests in spec["workers"]:
            worker_args = (
                (int(worker_index), worker_requests, cfg, params, catalog, forbidden_rows, True)
                if ground_pad_rows
                else (int(worker_index), worker_requests, cfg, params, catalog, forbidden_rows)
            )
            proc = ctx.Process(
                target=_remote_worker_bootstrap,
                args=(host, port, authkey, int(worker_index), target, worker_args),
                daemon=True,
            )
            proc.start()
            procs[int(worker_index)] = proc
    else:
        raise ValueError(f"unknown peer spawn spec kind {kind!r}")
    return procs


def _cleanup_peer_workers(procs: Mapping[int, mp.process.BaseProcess], graceful: bool) -> None:
    """Wait briefly when shutting down cleanly, then SIGKILL and reap surviving peer workers."""
    if graceful:
        grace_until = time.monotonic() + _DEFAULT_GRACE_S
        for proc in procs.values():
            try:
                proc.join(max(0.0, grace_until - time.monotonic()))
            except Exception:
                pass
    for proc in procs.values():
        try:
            if proc.is_alive():
                proc.kill()
        except Exception:
            pass
    kill_until = time.monotonic() + _DEFAULT_KILL_S
    for proc in procs.values():
        try:
            proc.join(max(0.0, kill_until - time.monotonic()))
        except Exception:
            pass


def _daemon_main() -> int:
    """
    Peer-node supervisor entry point launched via ``srun`` or local subprocess.

    Connects to Node 0's control listener, verifies snapshot code paths, prepares node-local
    Numba cache directories, warms JIT kernels once per node, spawns this node's workers,
    and relays worker exits and kill requests until shutdown.

    Parameters
    ------------
    - None

    Return
    --------
    - code (int): 0 on clean exit, nonzero on startup or supervision error.
    """
    ensure_nofile_limit()
    host = os.environ["_COLGEN_BRIDGE_HOST"]
    port = int(os.environ["_COLGEN_BRIDGE_PORT"])
    authkey = bytes.fromhex(os.environ["_COLGEN_BRIDGE_AUTHKEY"])
    bridge_root = os.path.realpath(os.environ["_COLGEN_BRIDGE_ROOT"])
    if "_COLGEN_PEER_RANK" in os.environ:
        peer_rank = int(os.environ["_COLGEN_PEER_RANK"])
    else:
        peer_rank = int(os.environ.get("SLURM_PROCID", "0"))
    reported_host = (
        os.environ.get("_COLGEN_PEER_HOST", "").strip()
        or os.environ.get("SLURMD_NODENAME", "").strip()
        or socket.gethostname()
    ).split(".", 1)[0]

    numba_dir = os.environ.get("NUMBA_CACHE_DIR", "").strip()
    if numba_dir:
        try:
            Path(numba_dir).mkdir(parents=True, exist_ok=True)
        except OSError:
            os.environ.pop("NUMBA_CACHE_DIR", None)

    control_conn = mp_connection.Client((host, port), family="AF_INET", authkey=authkey)
    _configure_connection_socket(control_conn)
    procs: dict[int, mp.process.BaseProcess] = {}
    graceful = False
    try:
        import freespace_sim

        pkg_path = os.path.realpath(freespace_sim.__file__)
        if not pkg_path.startswith(bridge_root + os.sep):
            raise RuntimeError(
                f"peer host imported freespace_sim from {pkg_path}, expected under {bridge_root}"
            )
        control_conn.send(("daemon_hello", peer_rank, reported_host, os.getpid()))
        msg = control_conn.recv()
        if not (isinstance(msg, tuple) and len(msg) == 2 and msg[0] == "spawn_spec"):
            raise RuntimeError(f"peer daemon expected spawn_spec, got {msg!r}")
        spec = msg[1]
        native_artifact = spec.get("native_artifact")
        if (
            isinstance(native_artifact, tuple)
            and len(native_artifact) >= 2
            and not os.path.isfile(native_artifact[1])
        ):
            raise RuntimeError(
                f"compiled Zeta loop {native_artifact[1]!r} is not accessible on peer host "
                f"{reported_host}; ZETA_LOOP_CACHE_DIR must reside on shared storage"
            )
        _warm_peer_node(spec)
        procs = _spawn_peer_workers(spec, host, port, authkey)
        sentinel_to_worker = {proc.sentinel: w for w, proc in procs.items()}
        while True:
            waitables = [control_conn, *sentinel_to_worker]
            ready = mp_connection.wait(waitables, _POLL_SLICE_S)
            for sentinel, worker_index in list(sentinel_to_worker.items()):
                if sentinel in ready:
                    sentinel_to_worker.pop(sentinel, None)
                    proc = procs[worker_index]
                    proc.join(0.1)
                    try:
                        control_conn.send(("worker_exit", worker_index, proc.exitcode))
                    except (OSError, ValueError):
                        return 0
            if control_conn in ready:
                try:
                    while control_conn.poll(0.0):
                        ctrl_msg = control_conn.recv()
                        if not isinstance(ctrl_msg, tuple) or not ctrl_msg:
                            continue
                        if ctrl_msg[0] == "kill_worker" and len(ctrl_msg) >= 2:
                            target_proc = procs.get(int(ctrl_msg[1]))
                            if target_proc is not None and target_proc.is_alive():
                                target_proc.kill()
                        elif ctrl_msg[0] == "shutdown":
                            graceful = bool(ctrl_msg[1]) if len(ctrl_msg) > 1 else False
                            return 0
                except (EOFError, OSError):
                    return 0
    except BaseException:
        try:
            control_conn.send(("daemon_error", traceback.format_exc()))
        except (OSError, ValueError):
            pass
        return 1
    finally:
        _cleanup_peer_workers(procs, graceful=graceful)
        try:
            control_conn.close()
        except OSError:
            pass


if __name__ == "__main__":
    sys.exit(_daemon_main())
