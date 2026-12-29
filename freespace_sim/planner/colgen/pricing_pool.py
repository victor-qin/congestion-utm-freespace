"""Fan one iteration's pricing sweep across worker processes.

The sweep's subproblems are independent given the iteration's duals -- each one searches a
different flight's DAG and touches nothing shared -- so the only thing parallelism can
change is *when* results arrive. This module exists to make sure that is all it changes.

**Determinism, two rules, both load-bearing.**

1. *Longest completed prefix* (see context/figures/pricing_pool_schedule.png). The
   sequential sweep ``break``s at the first :class:`PricingTimeout`, so flights after it are
   never priced. A pool has no such ordering: a worker can finish flight 40 while flight 5
   times out. Results are collected by ``pricing_order`` index and everything at or past the
   first timeout is DISCARDED, so the accepted set has the same SHAPE the sequential loop
   would have produced -- a prefix of ``pricing_order``, never a set with holes in it.

   Same shape, not the same prefix. ``PricingTimeout`` fires off a wall clock, and
   ``solver`` fixes one absolute ``pricing_deadline`` per iteration, so a pool -- running
   flights concurrently -- finishes more of them before that instant and generally keeps a
   LONGER prefix. That is more pricing done inside the budget, not a defect, but it is a
   different column set, so a pool is answer-identical to the sequential loop ONLY on a
   sweep that never times out. Parity runs accordingly pin ``n_workers=0``.
2. *Index order, not completion order.* ``master.upper_bound`` sums the reduced costs with
   plain ``sum`` (master.py), not ``math.fsum``, and float addition is not associative --
   so appending them as workers finish perturbs the global bound at ulp level and the
   solve can terminate an iteration earlier or later. They are appended by index.

``n_workers=0`` runs the sequential loop in-process and is byte-identical to no pool at
all; it is both the default and the parity baseline. The pool is OPT-IN because its memory
is linear in workers (a few times the in-process peak by 4 workers) and an OOM-killed
worker hangs this sweep rather than failing it (see the deadlock note below). Speed is not
the constraint; memory is.

**The pool is SOLVE-scoped, and the worker assignment is why that is worth anything.**
:class:`PricingPool` holds W long-lived processes, one duplex ``Pipe`` each, and gives every
flight one owning worker at a time (:func:`_worker_assignment`) -- so a worker keeps the state
it derived for its own flights instead of deriving it again every iteration. Ownership is
fixed for the solve unless ``pricing_work_stealing`` lets an idle worker take over another's
unsent flights (:class:`_Dispatch`); a flight's result never depends on its worker.
Per-sweep duals arrive as a message rather than through an initializer, stamped with an
epoch :func:`_price_one` refuses to price against if it does not match.

**Two costs this removes, and the second is the one that was invisible.**

* A flight's compiled packing (``dp_prepare.prepared_for``) is a pure function of its graph
  and config, built lazily on first pricing touch and kept on ``_search_cache``. A worker
  that dies at end of sweep takes it with it, so a per-sweep pool rebuilds every one from
  scratch each iteration (~184 ms a flight) to reconstruct something already computed.
* Worker launch is parent-SERIAL: ``_repopulate_pool_static`` starts workers in a plain
  loop and ``spawn`` re-pickles the initargs for each, so idle worker-seconds grow as
  ``W(W-1)/2`` rather than with W (see context/figures/pricing_pool_schedule.png) -- which is
  why the second half of a large machine bought almost nothing. A solve-scoped pool pays it once.

**Processes, not threads.** Pricing is ~90% Python outside the numba kernel, so threads
would contend on the GIL for the part that is not compiled. Workers are handed the flight
*requests* and build their own graphs, which is cheaper than pickling one: a ``FlightGraph``
rebuilds in a fraction of the time it takes to pickle. Its compiled packing -- the ~184 ms
cache above -- is not on the graph at transport time anyway (it is built lazily, on first
pricing touch), so keeping the WORKER is what keeps that cache; shipping the graph never
could.

**Raw processes and pipes, not ``mp.Pool`` and not ``ProcessPoolExecutor``.** The executor
deadlocks on CPython 3.14.2 when ``max_tasks_per_child`` fires. ``mp.Pool`` was used here
first and had a worse problem for a SOLVE-scoped pool: its handler threads sit between the
parent and the worker, and the task handler blocks forever writing to the input queue of a
worker that was SIGKILLed while holding that queue's lock. ``terminate()`` takes no timeout,
so teardown could only be bounded from outside -- leaving the blocked thread behind. A pipe
has no intermediary, so ``close`` is bounded by construction. ``freespace_sim.parallel``
runs the same shape for the A* speculative runner.

**macOS spawn hazard, deliberately accepted.** Under the ``spawn`` start method a caller
script that does work at module level rather than under ``if __name__ == "__main__":`` dies
in ``_check_not_importing_main``. Every shipped entry point already guards its main.

**A worker KILLED mid-sweep is an event, not a timeout.** The parent waits on every
worker's pipe AND its process sentinel, so an OOM kill -- reachable rather than
hypothetical, since memory is linear in workers -- wakes the wait immediately and is
reported as ``pool_worker_lost``. Under ``mp.Pool`` the same failure produced a task whose
result was simply never sent, so it could only be inferred after the entire pricing
deadline had elapsed, and even then only by comparing pids against a silently spawned
replacement.

:func:`_sweep_results` still bounds its wait by the caller's own ``pricing_deadline``, so a
worker that is merely SLOW degrades to a short prefix rather than blocking, and the two
outcomes are reported differently: a death says use fewer workers, an expiry says raise the
budget. It also merges the per-worker result streams back into ``pricing_order`` order,
which rule 2 requires and which a queue per worker does not give for free.

A worker that fails in its *initializer* is a different failure with the same symptom:
:func:`_init_worker` records the traceback rather than raising, :func:`_worker_main` sends
it with the readiness message, and :meth:`PricingPool.start` fails the whole pool with the
cause attached.
"""
from __future__ import annotations

import collections
import gc
import itertools
import logging
import multiprocessing as mp
import multiprocessing.connection as mp_connection
import os
import pickle
import time
import traceback
import uuid
import warnings
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence, Set as AbstractSet
from dataclasses import dataclass, field, replace
from typing import Any, Mapping

from ...config import SimConfig
from ...progress import RollingRate
from ...types import FlightRequest, as_terminal
from .network import FlightGraph, RowKey, StaticTerminalCatalog, build_flight_graph
from .params import ColGenParams
from .objective import cost_model
from .pricing import (
    DualView,
    PricingTimeout,
    clear_search_record,
    kernel_stats,
    last_search_record,
    is_certified_column,
    price_flight,
    seed_column,
    _seed_columns_per_level,
)
from .translate import Column
from .pricing_platform import PricingOptions, PricingPlatform, PricingProblem
from .worker_hosts import (
    REMOTE_DRAIN_WAIT_S,
    RemoteHostGroup,
    WorkerHostError,
    WorkerHostTimeout,
    allocated_worker_hosts,
    ensure_nofile_limit,
    mark_process_dead,
    split_workers_across_hosts,
)

log = logging.getLogger(__name__)
_PRODUCTION_PRICE_FLIGHT = price_flight


__all__ = [
    "PricingPool",
    "StalePricingWorker",
    "SweepResult",
    "make_pricing_platform",
    "price_sweep",
]


# How long `PricingPool.close` waits on a worker it has already SIGKILLed. Short on
# purpose: the process has been killed, so this is reaping a zombie rather than waiting for
# work, and the only way it expires is a process stuck in uninterruptible I/O -- which
# waiting longer would not fix either.
_CLOSE_JOIN_TIMEOUT_S = 5.0

# How long `close` waits for workers to stop POLITELY before killing them. An idle
# worker exits in milliseconds; anything slower is one that cannot see the message at
# all, so waiting longer only delays a teardown that is already going to be a kill.
_GRACEFUL_STOP_S = 0.5


# How long the result merge blocks before re-checking whether a worker is still alive.
# Not a deadline of its own: the sweep still stops at the caller's, this only decides
# how promptly a death inside it is NOTICED. Short enough that a worker lost early does
# not burn a long budget, long enough that the check is free against real task times
# (a density flight prices in seconds).
_WORKER_POLL_S = 2.0


class _SweepProgress:
    """Log a pricing sweep's advance while it is still running.

    A sweep is the longest single block in a colgen solve -- minutes on a full density
    scenario -- and without this it prints nothing between "started" and "finished". A run
    that is merely slow is then indistinguishable from one that has wedged, which matters
    most exactly when it is worst.

    **Two tracks, because one does not cover both ends of the scale**, the same shape as
    ``sim._MilestoneLog``: every ``every_n`` flights, which stays informative on a long
    sweep, and every 10%, which still says something when the whole batch is smaller than
    ``every_n``. The percentage track is suppressed below ``_MIN_FOR_PERCENT`` flights,
    where ten lines to describe fifty flights is noise rather than progress.

    The ETA rides the ROLLING rate rather than the cumulative one, so it re-forecasts
    through a slowdown instead of trusting an average that lags it -- and the two are
    printed together, because them diverging is the actual signal that the sweep is
    degrading (a straggler, or a worker that has stopped returning).
    """

    _MIN_FOR_PERCENT = 100

    def __init__(self, total: int, n_workers: int, every_n: int = 1000, window: int = 100):
        """Set up the flight-count and percentage tracks and start the rolling-rate clock."""
        self.total = int(total)
        self.n_workers = int(n_workers)
        self.every_n = max(1, int(every_n))
        self.rate = RollingRate(min(window, max(1, self.total // 4)))
        self.started = time.monotonic()
        self._prev = self.started
        self._marks = (
            [(pct, max(1, self.total * pct // 100)) for pct in range(10, 100, 10)]
            if self.total >= self._MIN_FOR_PERCENT else []
        )
        self._next_mark = 0

    def begin(self) -> None:
        """Log the one-line sweep header (flight count and worker width)."""
        log.info(
            "pricing sweep: %d flights across %s",
            self.total,
            f"{self.n_workers} workers" if self.n_workers else "1 process (sequential)",
        )

    def advance(self, done: int) -> None:
        """Record one more completed flight and log a progress line when one is due."""
        now = time.monotonic()
        self.rate.add(now - self._prev)
        self._prev = now
        due = done % self.every_n == 0
        while self._next_mark < len(self._marks) and done >= self._marks[self._next_mark][1]:
            due = True
            self._next_mark += 1
        if due and done < self.total:
            log.info("  priced %s", self._line(done, now))

    def finish(self, done: int, complete: bool) -> None:
        """Log the terminal sweep line, marked done or STOPPED EARLY per ``complete``."""
        log.info(
            "pricing sweep %s: %s",
            "done" if complete else "STOPPED EARLY",
            self._line(done, time.monotonic()),
        )

    def _line(self, done: int, now: float) -> str:
        """Format the shared progress string: count, elapsed, avg/rolling ms, and ETA."""
        elapsed = now - self.started
        pct = 100.0 * done / max(self.total, 1)
        rolling, eta = self.rate.roll_ms(), self.rate.eta_s(done, self.total)
        return (
            f"{done}/{self.total} ({pct:.0f}%)  elapsed={elapsed:.0f}s  "
            f"wall/flight avg={self.rate.avg_ms(done):.0f}ms "
            f"roll[{self.rate.window}]={'n/a' if rolling is None else f'{rolling:.0f}ms'}  "
            f"ETA {'n/a' if eta is None else f'{eta:.0f}s'}"
        )


class _WorkerStartTimeout(RuntimeError):
    """Startup did not finish inside the caller's deadline.

    Internal: :meth:`PricingPool.run_sweep` turns it into an ordinary timed-out sweep,
    because "the clock ran out before any flight could be priced" is what it means and
    the caller already has a shape for that -- an empty accepted prefix. Raising out of
    `run_sweep` instead would make an expired deadline an ERROR on the parallel path and
    a short prefix on the sequential one, for the same input.
    """


class _WorkerChannel:
    """One worker process and the pipe to it."""

    __slots__ = ("index", "proc", "conn", "pid", "dead")

    def __init__(self, index: int, proc, conn):
        self.index = index
        self.proc = proc
        self.conn = conn
        self.pid: int | None = None
        self.dead = False

    def send(self, message) -> None:
        self.conn.send(message)

    def close(self) -> None:
        for shut in (self.conn.close,):
            try:
                shut()
            except Exception:
                pass


class _PipeCollector:
    """Drain whatever the workers have produced, and notice the ones that have died.

    Waits on every live worker's pipe AND its process sentinel in one
    ``multiprocessing.connection.wait``. The sentinel is what makes death immediate: it
    becomes readable the moment the process exits, so an OOM kill is observed as an event
    rather than inferred from a result that never comes.

    Drains EVERY ready pipe, not only the one the merge is currently blocked on. That is
    required, not tidy: a column is ~13.7 KB against a ~64 KB pipe buffer, so a worker whose
    results nobody reads blocks after a handful of them and stops making progress on flights
    the merge will need later.
    """

    def __init__(self, channels, host_group: RemoteHostGroup | None = None):
        self._channels = list(channels)
        self._host_group = host_group
        self._reported_dead: set[int] = set()

    def _drain_channel(
        self, channel: _WorkerChannel, collected: dict[int, list], *,
        drain_until: float | None = None,
    ) -> bool:
        """Drain any pending result messages from ``channel``, returning False if it hit EOF."""
        try:
            while channel.conn.poll(
                0.0 if drain_until is None else max(0.0, drain_until - time.monotonic())
            ):
                message = channel.conn.recv()
                if message[0] == "results":
                    collected.setdefault(channel.index, []).extend(message[1])
                elif message[0] == "error":
                    raise RuntimeError(
                        f"pricing worker {channel.index} raised:\n{message[1]}"
                    )
        except (EOFError, OSError):
            return False
        return True

    def _sync_remote_deaths(self, collected: dict[int, list]) -> None:
        """Drain up to TCP EOF and mark newly exited remote workers observed by peer daemons."""
        if self._host_group is None:
            return
        exited = self._host_group.poll_events()
        if not exited:
            return
        drain_until = time.monotonic() + REMOTE_DRAIN_WAIT_S
        for worker in sorted(exited):
            ch = self._channels[worker]
            if not ch.dead:
                self._drain_channel(ch, collected, drain_until=drain_until)
                ch.dead = True
            mark_process_dead(ch.proc)

    def __call__(self, timeout: float | None):
        """Return results and deaths not yet reported to this phase's collector.

        Death remains observable across phases, even if the prior phase received the
        worker's last result and completed before noticing its exit. Report each death
        once per collector so later waits can still block on earlier, live flights.
        """
        collected: dict[int, list] = {}
        self._sync_remote_deaths(collected)
        unreported_dead = {ch.index for ch in self._channels if ch.dead} - self._reported_dead
        live = [ch for ch in self._channels if not ch.dead]
        if not live:
            self._reported_dead.update(unreported_dead)
            return collected, unreported_dead
        waitables: dict[Any, tuple[_WorkerChannel, bool]] = {}
        for ch in live:
            waitables[ch.conn] = (ch, True)
            if ch.proc.sentinel is not None:
                waitables[ch.proc.sentinel] = (ch, False)
        ctrl_conns = (
            set(self._host_group.control_connections())
            if self._host_group is not None else set()
        )
        ready = mp_connection.wait([*waitables, *ctrl_conns], 0.0 if unreported_dead else timeout)

        for handle in ready:
            if handle in ctrl_conns:
                continue
            channel, is_pipe = waitables[handle]
            if not is_pipe:
                # The sentinel fired. Its pipe may still hold results the worker sent
                # before exiting, and those are perfectly good -- drain them below rather
                # than discarding work that was already done.
                self._drain_channel(channel, collected)
                channel.dead = True
                continue
            if not self._drain_channel(channel, collected):
                channel.dead = True
                mark_process_dead(channel.proc)
        self._sync_remote_deaths(collected)
        # A worker that exited cleanly at the end of its assignment is not a failure, but
        # the merge cannot tell the difference and does not have to: it only consults
        # `died` when it is still WAITING on that worker for a flight.
        died = {ch.index for ch in self._channels if ch.dead} - self._reported_dead
        self._reported_dead.update(died)
        return collected, died


class StalePricingWorker(RuntimeError):
    """A worker was handed a task from a sweep whose state it does not hold.

    Carries a single string so it survives the trip back down the pipe intact.

    Defence in depth: it converts a dispatch against state a worker does not hold into an
    exception rather than a silent wrong number that ``master.upper_bound`` would accept as a
    valid bound. The reachable cause is a parent bug dispatching to the wrong worker; a stale-dual
    respawn cannot arise, since raw processes are never respawned.
    """


def _worker_assignment(flight_ids, n_workers: int) -> dict[int, int]:
    """Each flight's initial worker: ``{flight_id -> worker}``.

    Fixed for the whole solve unless ``pricing_work_stealing`` lets an idle worker take a
    flight over (:class:`_Dispatch`); either way a flight has one owner at a time.

    Keyed on the FLIGHT, not on its position in ``pricing_order`` -- that order is re-sorted
    every sweep (``solver`` ranks by the heuristic's delay), so a positional rule would send
    a flight to a different worker each iteration and the retained packing would never be
    hit.  That is not a small effect: over ``I`` iterations a flight visits
    ``W(1 - (1 - 1/W)^I)`` distinct workers -- most of them at realistic W -- so a
    positionally-keyed solve-scoped pool would recapture only a fraction of what it retains.

    Round-robin over SORTED ids rather than ``flight_id % n_workers`` so sparse or
    non-contiguous ids still split evenly; the modulus balances only when ids happen to be
    dense.  Cost is not modelled -- see ``PricingPool`` for why that is deliberate, and for
    the counter that will say whether it needs to be.
    """

    return {flight_id: i % n_workers for i, flight_id in enumerate(sorted(flight_ids))}


class _Dispatch:
    """One sweep's answer to "which flights does this worker get next".

    Every worker's own flights are queued in ``pricing_order`` order. Its first send carries
    the head of that queue in one message -- all of it with stealing off, which is the
    static split exactly, and the first half with it on -- and the rest follows in chunks
    as results come back. With ``steal`` on, a worker that has run out -- nothing of its
    own left and nothing outstanding -- is sent the LAST unsent flight of the worker with
    the most stealable flights (ties to the lower index), and that flight becomes its own
    for later sweeps (see context/figures/pricing_pool_tail_stealing.png).

    Why a head sent up front: a worker fed one flight at a time idles whenever the parent
    does. A 7 s parent stall mid-sweep idled all 44 workers at once on a captured run; a
    worker holding half its queue rides that out. Simulation on the same sweep shows
    stealing at 12 and 44 workers needs no more than the second half.

    Why the tail, and why pricing order rather than longest first: the accepted set is the
    longest completed prefix of ``pricing_order``, so a worker must reach its early flights
    early. Stealing only from the far end leaves every prefix the static split would
    complete by a deadline intact. Longest-first queues were simulated on a captured
    1,537-flight sweep and cut the prefix completed by mid-sweep to almost nothing.

    Why whole-flight ownership moves: the thief pays the flight's cold graph preparation
    once, inside time it would otherwise sit idle, and keeps it warm afterwards, while
    the old owner releases its copy -- so the pool still holds one graph per flight.
    Per-round flight times predict the next round poorly, which is why this balances at
    run time instead of re-planning the split from measured times.

    A pure function of the order in which workers come back for more, so a scripted
    sequence of requests always yields the same sends.

    Attributes
    ------------
    - queues (list[collections.deque[int]]): per worker, its own unsent flights in
      ``pricing_order`` order.
    - owner (dict[int, int]): flight -> its worker at the start of this sweep.
    - holder (dict[int, int]): flight -> the worker it was actually sent to.
    - moves (list[tuple[int, int, int]]): ``(flight, from_worker, to_worker)`` per steal.
    - steal (bool): whether an idle worker may take another worker's unsent flights.
    """

    def __init__(
        self, pricing_order: Sequence[int], worker_of: Mapping[int, int], n_workers: int,
        steal: bool,
    ) -> None:
        """Queue every flight under its current owner, in ``pricing_order`` order.

        Parameters
        ------------
        - pricing_order (list[int]): this sweep's flights, in the order results are merged.
        - worker_of (Mapping[int, int]): flight -> owning worker; copied, never mutated.
        - n_workers (int): number of workers.
        - steal (bool): whether idle workers may take other workers' unsent flights.

        Return
        --------
        - output (None)
        """

        self.owner = {flight_id: worker_of[flight_id] for flight_id in pricing_order}
        self.queues = [collections.deque() for _ in range(n_workers)]
        for flight_id in pricing_order:
            self.queues[self.owner[flight_id]].append(flight_id)
        self.holder: dict[int, int] = {}
        self.moves: list[tuple[int, int, int]] = []
        self.steal = bool(steal)
        # Flights each worker's first send carries; never stolen, so it can always be sent.
        self._upfront = [len(queue) - (len(queue) // 2 if self.steal else 0)
                         for queue in self.queues]

    def take(
        self, worker: int, limit: int, *, idle: bool, dead: Collection[int] = frozenset(),
    ) -> list[int]:
        """The next flights to send ``worker``: its own, else one stolen, else none.

        Parameters
        ------------
        - worker (int): the worker asking for more work.
        - limit (int): most own flights to hand out at once after the first send (the
          chunk size); the first send carries the worker's whole up-front head.
        - idle (bool): whether ``worker`` has nothing outstanding; only then may it steal,
          so a stolen flight is never queued behind other work.
        - dead (Collection[int]): workers known dead; never robbed, their flights are lost.

        Return
        --------
        - output (list[int]): flights to send, in order; empty when nothing is left for it.
        """

        own = self.queues[worker]
        upfront, self._upfront[worker] = self._upfront[worker], 0
        if upfront:
            batch = [own.popleft() for _ in range(upfront)]
        elif own:
            batch = [own.popleft() for _ in range(min(limit, len(own)))]
        elif self.steal and idle:
            victim = max(
                (other for other in range(len(self.queues))
                 if other != worker and other not in dead and self._stealable(other)),
                key=lambda other: (self._stealable(other), -other),
                default=None,
            )
            if victim is None:
                return []
            flight_id = self.queues[victim].pop()
            self.moves.append((flight_id, victim, worker))
            batch = [flight_id]
        else:
            return []
        for flight_id in batch:
            self.holder[flight_id] = worker
        return batch

    def _stealable(self, worker: int) -> int:
        """How many of ``worker``'s unsent flights another worker may take."""

        return len(self.queues[worker]) - self._upfront[worker]

    def holder_of(self, flight_id: int) -> int:
        """The worker that has, or will be asked for, ``flight_id``'s result."""

        return self.holder.get(flight_id, self.owner[flight_id])


# HOW WIDE TO FAN THE SWEEP LIVES ON `ColGenParams`, as `n_pricing_workers` (0 is the
# sequential loop) and `pricing_chunksize` -- NOT a separate `parallel=` config object.
# `price_sweep` already receives the params, so a second one carries no new information and
# invites a two-defaults-disagree bug: an explicit 0 mapping to `None` and then resolving to
# the dataclass default rather than "sequential" would silently turn `--colgen-workers 0`
# into a pool.  The worker ceiling and chunksize validation live in
# `ColGenParams.__post_init__` for the same single-source reason.


@dataclass(frozen=True, slots=True)
class SweepResult:
    """One sweep's returned flight results, in ``pricing_order`` index order.

    ``reduced_costs`` and ``columns`` are the same length and cover only the accepted
    prefix. GPU batches also retain validated incumbents from an unresolved batch;
    ``complete`` and ``certified`` must both hold before upper bounds are used.
    ``upper_bounds`` separates certified GPU bounds from incumbent reduced costs;
    its default ``None`` uses the exact CPU scores as bounds.
    ``timeout_flight_id`` identifies an actual deadline expiry; label limits and
    unsupported GPU domains are reported through ``status`` instead.
    """

    flight_ids: tuple[int, ...]
    reduced_costs: tuple[float, ...]
    columns: tuple[Column | None, ...]
    timeout_flight_id: int | None
    # Seconds of WORK the accepted tasks actually did, against the wall the caller waited.
    # The two separate the only losses a pool can suffer: `wall * n_workers - task_total`
    # is idle worker time, which is scheduling loss (a straggler nobody can fill in behind),
    # while the gap between `task_total` and the sequential sweep's total is dispatch
    # overhead.  Only the second is what `chunksize` can attack, and telling them apart
    # from wall clock alone is impossible.
    task_total_s: float = 0.0
    # Wall the caller waited for the sweep, measured inside `price_sweep` so it covers pool
    # construction and teardown -- the costs a per-sweep pool actually pays.
    wall_s: float = 0.0
    # `pricing.kernel_stats()` summed ACROSS workers, since each keeps its own per-process
    # tally: exact-pricing calls, how many fell back, the label-pool restarts and declines,
    # and one `declined_<reason>` key per `pricing.Declined` member that fired.  A fallback
    # is invisible downstream -- same column, same objective, several times the time -- so
    # these are the only signal a production run gets.
    #
    # ONE DICT rather than a field per counter, deliberately: the reachable key set is
    # instance-dependent (a `declined_<reason>` histogram), so it cannot be positional fields
    # in a dataclass built positionally at four sites and hand-built in the tests.
    kernel_counters: Counter[str] = field(default_factory=Counter)
    #: One record per ACCEPTED flight, in the same index order as `flight_ids`, plus the
    #: timed-out flight when there is one.  Diagnostics only -- nothing in the solve reads
    #: these, and an empty tuple is a valid sweep.
    #:
    #: They exist because `task_total_s` is a SUM, and a sum cannot answer the question a
    #: pool actually poses: a sweep can never finish faster than its slowest single task,
    #: so "which flight is the straggler, and was it one of the flights that improved"
    #: decides whether skip-filtering the cheap flights would buy any wall time at all. Task
    #: times are heavily skewed (the largest measured tens of times the mean), so this is the
    #: difference between attacking the binding term and a non-binding one.
    flight_records: tuple[dict[str, Any], ...] = ()
    #: Seconds THIS sweep spent starting worker processes.  Nonzero on the sweep that
    #: brought the pool up and 0.0 on every later one, which is the whole point of a
    #: solve-scoped pool (worker launch is parent-SERIAL; see the module docstring). Kept as
    #: its own field rather than folded into `wall_s` so a run can still SEE that cost after
    #: it stops recurring.
    pool_setup_s: float = 0.0
    #: Additional valid positive columns from accepted tasks; never additional bound terms.
    extra_columns: tuple[Column, ...] = ()
    _certificate: tuple | None = field(default=None, repr=False, compare=False)
    _certificate_owner: object = field(default_factory=object, init=False, repr=False, compare=False)
    # Feasible route receipts above and search optimality are separate guarantees.
    certified: bool = True
    status: str = "complete"
    # None preserves the CPU contract: each returned reduced cost is its exact optimum.
    # GPU bounds may exceed incumbent scores and must never select columns for insertion.
    upper_bounds: tuple[float, ...] | None = None

    @property
    def kernel_priced(self) -> int:
        """Count of exact-pricing kernel calls across all workers this sweep."""
        return self.kernel_counters.get("priced", 0)

    @property
    def kernel_fell_back(self) -> int:
        """Count of pricing calls that fell back off the compiled kernel this sweep."""
        return self.kernel_counters.get("fell_back", 0)

    @property
    def complete(self) -> bool:
        """True when every search finished, including explicitly approximate GPU searches."""
        return self.timeout_flight_id is None and self.status in {"complete", "approximate"}

    def efficiency(self, n_workers: int) -> float:
        """Fraction of the pool's worker-seconds that did real work.

        UNDERSTATES after a timeout, and unavoidably so: the sweep stops reading results at
        the first gap, so tasks that completed but land past it are never observed, while
        the wall clock already includes the time spent producing them.  On a sweep that
        completed (``timeout_flight_id is None``) the figure is exact.

        Parameters
        ------------
        - n_workers (int): the pool width this sweep ran at; ``<= 0`` yields ``1.0``.

        Return
        --------
        - output (float): ``task_total_s / (wall_s * n_workers)``, or ``1.0`` when there is
          no pool or no measured wall.
        """

        if n_workers <= 0 or self.wall_s <= 0.0:
            return 1.0
        return self.task_total_s / (self.wall_s * n_workers)


# --------------------------------------------------------------------------- worker side

# Populated once per worker per SOLVE by `_init_worker`, and once per sweep by
# `_load_sweep_state`. A plain module global because that is the only state a spawned worker
# can carry between tasks without re-pickling it.
#
# The split is the point.  Everything `_init_worker` stores is fixed for the solve, so a
# worker that outlives the sweep keeps it -- including, transitively, each graph's
# `_search_cache.prepared`, the compiled packing (~184 ms a flight) a per-sweep pool would
# rebuild from scratch every iteration.  Everything that moves per iteration lives under
# "sweep", as ONE tuple, so there is no reachable state where new duals sit beside old
# flight duals.
_WORKER: dict[str, Any] = {}


def _init_worker(
    worker: int,
    worker_requests: list[FlightRequest],
    cfg: SimConfig,
    params: ColGenParams,
    catalog: StaticTerminalCatalog,
    forbidden_rows: AbstractSet[RowKey] = frozenset(),
    ground_pad_rows: bool = False,
) -> None:
    """Build this worker's view of ITS OWN flights. Runs once per worker per solve.

    Takes only the flights this worker owns, not the batch's: building the rest would be
    ~W-fold waste -- that many more graphs than any worker could use, in every worker. A
    flight it takes over later arrives with its request (:func:`_adopt_flights`).

    The catalog is shipped rather than rebuilt from raw terminals: every graph in a solve
    must see the identical wall catalogue, and re-deriving it here would be a second source
    of truth for something the parent already snapshotted.

    A failure here is RECORDED, never raised, and :func:`_worker_main` ships it with the
    readiness message so the parent fails the pool with the cause attached. Rebuilding
    every graph is the largest allocation a worker makes, so ``MemoryError`` -- the failure
    the ``n_workers`` ceiling is about -- lands exactly here, and a worker that merely
    exited would otherwise be indistinguishable from one that was killed.

    Parameters
    ------------
    - worker (int): this worker's index, stored for diagnostics.
    - worker_requests (list[FlightRequest]): only the flights assigned to this worker.
    - cfg (SimConfig): simulation config, stored and used to build each graph.
    - params (ColGenParams): solver controls, stored and used to build each graph.
    - catalog (StaticTerminalCatalog): the shared wall catalogue every graph must see.
    - forbidden_rows (AbstractSet[RowKey]): fixed-claim walls saturated for this whole solve.

    Return
    --------
    - output (None): populates the module-global ``_WORKER`` state; a build failure is
      recorded under ``_WORKER["init_error"]`` as a traceback string, never raised.
    """

    _WORKER.clear()
    _WORKER["sweep"] = None
    try:
        _WORKER["worker_index"] = int(worker)
        worker_ground_pad_rows = bool(
            ground_pad_rows
            or any(row.kind == "cell" and row.level == -1 for row in forbidden_rows)
            or any(
                request.return_to_origin
                or request.parked_since_s is not None
                or request.pad_hold_after_s > 0.0
                for request in worker_requests
            )
        )
        _WORKER["ground_pad_rows"] = worker_ground_pad_rows
        _WORKER["graphs"] = {
            request.flight_id: build_flight_graph(
                request, cfg, catalog, params, _ground_pad_rows=worker_ground_pad_rows
            )
            for request in worker_requests
        }
        # A set, not a frozenset: work stealing adds and releases flights mid-solve.
        _WORKER["worker_flights"] = set(_WORKER["graphs"])
        _WORKER["cfg"] = cfg
        _WORKER["params"] = params
        _WORKER["catalog"] = catalog
        _WORKER["forbidden_rows"] = frozenset(forbidden_rows)
    except Exception:
        # The traceback as TEXT, because the exception object itself may not survive the
        # trip back: it is re-raised below as a `RuntimeError`, which always pickles.
        _WORKER["init_error"] = traceback.format_exc()


def _load_sweep_state(
    epoch: tuple,
    duals_blob: bytes,
    flight_duals: dict[int, float],
    known_columns: dict[int, Column],
    deadline: float | None,
    heuristic_only: bool = False,
) -> None:
    """Install one sweep's duals in this worker. Runs once per worker per sweep.

    ``duals_blob`` is BYTES, already pickled: the mapping is global to the iteration and
    cannot be sliced per worker (``DualView._max_negative_credit`` is an ``fsum`` over EVERY
    row and is consumed as a pricing bound, so a restricted view would move answers), but
    the parent can serialize it ONCE and hand every worker the same buffer.  The outer pickle
    is then a memcpy instead of W traversals of a mapping whose keys are ``RowKey`` -- a
    tuple subclass with a validating ``__new__``, so each key costs its own function call in
    each direction.  ``parallel.py`` ships its committed reservations the same way.

    ``flight_duals`` and ``known_columns`` ARE sliced to the worker: broadcasting all of them
    would cost every worker ~W-fold the memory for the ~1/W of it each could use.

    ``_WORKER["sweep"] = None`` happens BEFORE the try, and that ordering is the whole
    safety argument: if building the ``DualView`` raises -- ``MemoryError`` is the realistic
    one -- the worker must be left holding NOTHING, so the next task raises. Leaving the
    previous sweep's tuple in place would let it price iteration k against iteration k-1's
    duals and return a plausible wrong number.

    Parameters
    ------------
    - epoch (tuple): names the sweep these duals belong to; checked by ``_price_one``.
    - duals_blob (bytes): the iteration's row-dual mapping, pre-pickled once by the parent.
    - flight_duals (dict[int, float]): per-flight dual (``pi_f``), sliced to this worker.
    - known_columns (dict[int, Column]): incumbent column per flight, sliced to this worker.
    - deadline (float | None): absolute ``time.monotonic`` pricing deadline, or ``None``.

    Return
    --------
    - output (None): installs the sweep tuple in ``_WORKER["sweep"]``; a build failure is
      recorded under ``_WORKER["sweep_error"]`` (never raised), and a prior init error is a
      no-op.
    """

    if _WORKER.get("init_error") is not None:
        # `_price_one` re-raises the initializer's traceback, which is the more useful
        # error; overwriting it with a failure caused BY it would bury the cause.
        return
    _WORKER["sweep"] = None
    _WORKER.pop("sweep_error", None)
    try:
        # Not untrusted input: this buffer was produced by `PricingPool.run_sweep` in the
        # parent of this very process and handed down a pipe that pickles every message
        # anyway. Pre-pickling changes WHEN the mapping is serialized (once, not once per
        # worker), not whether.
        duals = pickle.loads(duals_blob)
        # `DualView` is rebuilt here rather than pickled so the worker owns its own caches.
        # Callers convert cross-host remaining seconds to this worker's local monotonic
        # clock before calling `_load_sweep_state`.
        _WORKER["sweep"] = (
            epoch, DualView(duals, _WORKER["cfg"]), flight_duals, known_columns, deadline,
            heuristic_only,
        )
    except Exception:
        _WORKER["sweep_error"] = traceback.format_exc()


def _adopt_flights(
    epoch: tuple, adopted: Iterable[tuple[FlightRequest, float | None, Column | None]],
) -> None:
    """Take over flights another worker owned, just before pricing them.

    A stolen flight arrives with everything its old owner got from the ``"sweep"``
    message: its request (to build the graph, which then stays here for later sweeps), its
    flight dual and its known column. The graph starts with a cold ``_search_cache``; every
    entry in it is answer-neutral, so the cold build costs time and never moves a result.

    Installs nothing when this worker holds no state for ``epoch``, so ``_price_one`` then
    refuses the flight exactly as it refuses any stale dispatch. An initializer failure is
    likewise left for ``_price_one`` to report, since it is the more useful error.

    Parameters
    ------------
    - epoch (tuple): the sweep the flights are being priced for.
    - adopted (Iterable[tuple[FlightRequest, float | None, Column | None]]): per stolen
      flight, its request, flight dual (``pi_f``, ``None`` if the caller supplied none, which
      ``_price_one`` then reports) and known column.

    Return
    --------
    - output (None): extends ``_WORKER["graphs"]``/``"worker_flights"`` and the current
      sweep's flight duals and known columns in place.
    """

    if not adopted or _WORKER.get("init_error") is not None:
        return
    graphs = _WORKER["graphs"]
    state = _WORKER.get("sweep")
    for request, flight_dual, known_column in adopted:
        flight_id = request.flight_id
        if flight_id not in graphs:
            graphs[flight_id] = build_flight_graph(
                request,
                _WORKER["cfg"],
                _WORKER["catalog"],
                _WORKER["params"],
                _ground_pad_rows=bool(_WORKER.get("ground_pad_rows", False)),
            )
        _WORKER["worker_flights"].add(flight_id)
        if state is not None and state[0] == epoch:
            if flight_dual is not None:
                state[2][flight_id] = flight_dual
            if known_column is not None:
                state[3][flight_id] = known_column


def _release_flights(flight_ids: Iterable[int]) -> None:
    """Drop flights another worker took over, so the pool keeps one graph per flight."""

    for flight_id in flight_ids:
        _WORKER.get("graphs", {}).pop(flight_id, None)
        _WORKER.get("worker_flights", set()).discard(flight_id)


def _worker_main(
    conn, worker_index, requests, cfg, params, catalog,
    forbidden_rows: AbstractSet[RowKey] = frozenset(),
    ground_pad_rows: bool = False,
) -> None:
    """One pricing worker: build this worker's flights, then serve the parent's pipe.

    Replaces ``mp.Pool``'s task queue, and the reason is teardown. A pool's handler THREADS
    sit between the parent and the worker, and the task handler can block forever writing to
    the input queue of a worker that was SIGKILLed while holding that queue's lock -- so
    ``terminate()`` had no bound, and bounding it from outside could only ever leave the
    blocked thread behind. A pipe has no such intermediary: the parent holds the only other
    end, the process either exits or is killed, and both are observable and bounded.

    Two more things fall out, neither of which ``mp.Pool`` could give:

    * **Death is a sentinel, not a timeout.** The parent waits on this pipe AND on the
      process sentinel, so a worker that dies is known immediately instead of after the
      pricing deadline expires -- which is how a worker lost in the first second of a
      1,200 s budget used to consume all 1,200.
    * **No silent respawn.** ``_repopulate_pool_static`` restarted a dead worker with the
      ORIGINAL initargs, which carry no duals, so the replacement would have priced against
      nothing. Here a dead worker stays dead and is reported.

    Messages, FIFO per pipe (the ordering `_load_sweep_state` relies on -- a sweep's duals
    are always drained before the tasks that read them):

      ("sweep", epoch, duals_blob, flight_duals, known_columns, deadline, heuristic_only)
                                                        -> install duals and search mode
      ("seed", epoch, flight_ids, chunksize, adopted) -> generate initial routes
      ("price", epoch, flight_ids, chunksize, adopted)
                                    -> adopt stolen flights, stream ("results", [...]) per chunk
      ("release", flight_ids)       -> drop flights another worker took over
      ("stop",)                     -> exit

    Results are streamed per CHUNK rather than per message-batch so the parent can drain
    them as they are produced. That is flow control, not cosmetics: a column is ~13.7 KB and
    a pipe buffer is ~64 KB, so a worker that produced everything before sending would block
    on a full pipe while the parent waited for a different one.

    Parameters
    ------------
    - conn (Connection): this worker's end of the pipe to the parent.
    - worker_index (int): this worker's index, forwarded to :func:`_init_worker`.
    - requests (list[FlightRequest]): the flights assigned to this worker.
    - cfg (SimConfig): simulation config, forwarded to graph construction.
    - params (ColGenParams): solver controls, forwarded to graph construction.
    - catalog (StaticTerminalCatalog): the shared wall catalogue every graph must see.

    Return
    --------
    - output (None): serves the parent's pipe until a ``"stop"`` message or the pipe closes,
      sending ``ready``/``results``/``error`` messages back over ``conn``.
    """

    try:
        _init_worker(
            worker_index, requests, cfg, params, catalog, forbidden_rows,
            ground_pad_rows=ground_pad_rows,
        )
        # The initializer RECORDS rather than raises (see `_init_worker`), so the error --
        # if any -- rides the readiness message. The parent then fails the whole pool with
        # the cause, instead of discovering it on some later flight.
        conn.send(("ready", os.getpid(), _WORKER.get("init_error")))
    except BaseException:  # noqa: BLE001 - the parent must learn about ANY startup failure
        try:
            conn.send(("ready", os.getpid(), traceback.format_exc()))
        except Exception:
            pass
        return

    while True:
        try:
            message = conn.recv()
        except (EOFError, KeyboardInterrupt):
            return
        tag = message[0]
        if tag == "stop":
            return
        if tag == "sweep":
            _, epoch, duals_blob, flight_duals, known_columns, remaining_s, heuristic_only = message
            deadline = None if remaining_s is None else time.monotonic() + float(remaining_s)
            _load_sweep_state(epoch, duals_blob, flight_duals, known_columns, deadline,
                              heuristic_only)
            continue
        if tag == "release":
            _release_flights(message[1])
            continue
        if tag in {"price", "seed"}:
            _, epoch, flight_ids, chunksize, adopted = message
            try:
                # Inside the try: a graph that fails to build is reported, not fatal.
                _adopt_flights(epoch, adopted)
                for start in range(0, len(flight_ids), chunksize):
                    chunk = flight_ids[start:start + chunksize]
                    results = ([_seed_one(epoch, flight_id) for flight_id in chunk]
                               if tag == "seed" else _price_batch((epoch, chunk)))
                    conn.send(("results", results))
                    # NOT polled for `stop` between chunks, which was tried and does not
                    # work: when the parent abandons a sweep it stops draining, the pipe
                    # fills, and the worker blocks inside `send` -- so it never reaches a
                    # poll no matter where one is put. Teardown handles it by killing,
                    # which is why `close` keeps its grace window short.
            except BaseException:  # noqa: BLE001 - reported, never allowed to kill the pipe
                try:
                    conn.send(("error", traceback.format_exc()))
                except Exception:
                    pass
            continue


def _worker_state(epoch: tuple, flight_id: int) -> tuple[FlightGraph, tuple]:
    """Return a flight's retained graph and matching state, or reject stale work.

    Parameters
    ------------
    - epoch (tuple): the dispatch identity required by the caller.
    - flight_id (int): the flight this worker must own.

    Return
    --------
    - output (tuple[FlightGraph, tuple]): the retained graph and current phase state;
      initialization, state-load and ownership failures raise before any search.
    """

    init_error = _WORKER.get("init_error")
    if init_error is not None:
        # This worker never built its batch view.  Raising from here rather than from the
        # initializer is the whole point -- see `_init_worker`.
        raise RuntimeError(f"pricing worker failed to initialise:\n{init_error}")
    sweep_error = _WORKER.get("sweep_error")
    if sweep_error is not None:
        raise RuntimeError(f"pricing worker failed to load sweep state:\n{sweep_error}")
    state = _WORKER.get("sweep")
    if state is None or state[0] != epoch:
        held = None if state is None else state[0]
        raise StalePricingWorker(
            f"worker {_WORKER.get('worker_index')!r} (pid {os.getpid()}) holds sweep state {held!r} "
            f"but was asked to price flight {flight_id} for sweep {epoch!r}; it was almost "
            f"certainly a dispatch against state it was never sent"
        )
    if flight_id not in _WORKER["worker_flights"]:
        # A named error rather than a bare KeyError three frames down, and a real
        # possibility: the worker split and the result merge are two expressions of one
        # assignment, and this is the cheap place to catch them disagreeing.
        raise StalePricingWorker(
            f"flight {flight_id} is not in worker {_WORKER.get('worker_index')!r}"
        )
    return _WORKER["graphs"][flight_id], state


def _seed_one(epoch: tuple, flight_id: int) -> tuple:
    """Build an initial route on the graph retained for subsequent pricing.

    Parameters
    ------------
    - epoch (tuple): the seed dispatch's state identity, verified before using its deadline.
    - flight_id (int): the flight owned by this worker.

    Return
    --------
    - output (tuple): the ordered-merge result shape, with a placeholder zero score;
      infeasible seeds complete with None, while a timeout terminates the accepted prefix.
      Multi-level configs with additional nominal level seeds append them as an eighth
      tuple field so single-level callers retain the 7-tuple shape.
    """

    graph, state = _worker_state(epoch, flight_id)
    cfg = _WORKER["cfg"]
    forbidden = _WORKER.get("forbidden_rows", frozenset())
    deadline = state[4]
    model = cost_model(cfg, _WORKER["params"])
    started = time.perf_counter()
    try:
        column = seed_column(
            graph,
            cfg,
            forbidden_rows=forbidden,
            deadline=deadline,
            model=model,
        )
    except PricingTimeout:
        return flight_id, False, 0.0, None, time.perf_counter() - started, {}, {}
    except ValueError:
        column = None
    if column is not None and cfg.n_levels > 1:
        try:
            extras = tuple(
                extra
                for extra in _seed_columns_per_level(
                    graph,
                    cfg,
                    forbidden_rows=forbidden,
                    deadline=deadline,
                    model=model,
                )
                if extra != column
            )
        except PricingTimeout:
            return flight_id, False, 0.0, None, time.perf_counter() - started, {}, {}
        except ValueError:
            extras = ()
        if extras:
            return flight_id, True, 0.0, column, time.perf_counter() - started, {}, {}, extras
    return flight_id, True, 0.0, column, time.perf_counter() - started, {}, {}


def _price_one(epoch: tuple, flight_id: int) -> tuple:
    """Price one flight in a worker.

    Returns ``(flight_id, priced, rc, column, task_s, counter_deltas, search_record)``.
    Multi-column pricing appends an eighth field containing certified extra columns;
    :func:`_accepted_prefix` accepts both shapes and keeps one bound term per flight.

    ``epoch`` names the sweep whose duals the caller believes this worker holds, and is
    checked rather than trusted; see :class:`StalePricingWorker` for the failure it is
    there to convert from a wrong number into an exception.

    The counters travel as ONE dict rather than a trailing int each, because the reachable
    key set is instance-dependent (a `declined_<reason>` key per cause).

    ``priced`` is an explicit BOOLEAN and not an identity sentinel, which is a correctness
    requirement rather than a style choice: a module-level ``object()`` pickles happily and
    arrives in the parent as a DIFFERENT instance, so ``result is _SENTINEL`` is always
    False across a process boundary.  The sequential path would never have caught it --
    nothing is pickled there -- so the bug would surface only on the first production
    timeout under a pool.

    A timeout is reported rather than raised for a related reason: propagating it would
    make the parent re-raise it, and a timeout here is an ordinary outcome, not a
    failure.

    Parameters
    ------------
    - epoch (tuple): the sweep whose duals this worker is believed to hold; verified, not
      trusted.
    - flight_id (int): the flight to price; must belong to this worker.

    Return
    --------
    - output (tuple): a 7-field result --
      ``flight_id`` (int), ``priced`` (bool, ``False`` on timeout), ``reduced_cost`` (float,
      ``0.0`` on timeout), ``column`` (Column | None, ``None`` on timeout), ``task_s`` (float,
      seconds spent), ``counter_deltas`` (dict[str, int] kernel-stat deltas, ``{}`` on
      timeout), and ``search_record`` (dict from ``last_search_record()``). Raises
      ``RuntimeError``/``StalePricingWorker`` if the worker is uninitialised or holds the
      wrong sweep epoch.
    """

    graph, state = _worker_state(epoch, flight_id)
    _, dual_view, flight_duals, known_columns, deadline, heuristic_only = state
    # Deltas, not absolutes: the worker's tally is cumulative across every task it has run,
    # so shipping the absolute would double-count on the second task and beyond.
    before = kernel_stats()
    # Cleared, not merely read after: a flight that declines BEFORE reaching the kernel
    # leaves the PREVIOUS flight's record in place, and attributing one flight's 67M labels
    # to another is worse than reporting nothing.
    clear_search_record()
    started = time.perf_counter()
    extras = []
    extra_kwargs = ({"additional_columns": extras}
                    if _WORKER["params"].columns_per_flight > 1 else {})
    try:
        reduced_cost, column = price_flight(
            graph,
            dual_view,
            flight_duals[flight_id],
            _WORKER["cfg"],
            _WORKER["params"],
            forbidden_rows=_WORKER.get("forbidden_rows", frozenset()),
            **extra_kwargs,
            heuristic_only=heuristic_only,
            known_column=known_columns.get(flight_id),
            deadline=deadline,
        )
    except PricingTimeout:
        # The record still ships: a flight that timed out mid-search is the most
        # interesting row in a straggler hunt, and it is exactly the one the sequential
        # loop never produces a number for.
        return (
            flight_id, False, 0.0, None, time.perf_counter() - started, {},
            last_search_record(),
        )
    after = kernel_stats()
    search = last_search_record()
    search["_canonical_pricing_result"] = _certified_result(
        column, extras, _WORKER["graphs"][flight_id], _WORKER["params"], _WORKER["cfg"])
    # Subtraction over the UNION of keys, not over `before`'s: a `declined_<reason>` key
    # appears the first time that cause fires, so it exists in `after` and not in `before`.
    return (
        flight_id,
        True,
        float(reduced_cost),
        column,
        time.perf_counter() - started,
        {key: value - before.get(key, 0) for key, value in after.items()},
        search,
    ) + ((tuple(extras),) if extra_kwargs else ())


def _request_definition(request):
    """Detach caller-owned arrays when identifying a worker's immutable input."""
    return (request.flight_id, tuple(request.origin), tuple(request.dest), request.t_request,
            request.t_departure, request.uss_id, as_terminal(request.origin_terminal),
            as_terminal(request.dest_terminal), request.return_to_origin, request.turnaround_s,
            request.parked_since_s, request.pad_hold_after_s)


def _certified_result(column, extras, graph, params, cfg):
    """Only graph/objective-certified immutable objects qualify for transport trust."""
    if price_flight is not _PRODUCTION_PRICE_FLIGHT:
        return False
    model = cost_model(cfg, params)
    return all(is_certified_column(c, graph, model)
               for c in (column, *extras) if c is not None)


def certified_sweep_columns(
    sweep: SweepResult, graphs: Mapping[int, FlightGraph], cfg: SimConfig,
    params: ColGenParams, catalog: StaticTerminalCatalog,
) -> tuple[Column, ...]:
    """Return exact internal result objects whose graph and solve context still match.

    Parameters
    ------------
    - sweep: A production SweepResult; manually constructed results have no receipt.
    - graphs, cfg, params, catalog: The parent solve context used by price_sweep.

    Return
    --------
    - columns: Receipt-backed primary and extra objects, or an empty tuple on mismatch.
    """
    receipt = getattr(sweep, '_certificate', None)
    if receipt is None:
        return ()
    owner, primary, extra, context, graph_objects, certified = receipt
    if owner is not sweep._certificate_owner or primary is not sweep.columns or extra is not sweep.extra_columns:
        return ()
    if context != (cfg, params, catalog.entries):
        return ()
    if any(graphs.get(fid) is not graph for fid, graph in graph_objects):
        return ()
    return certified


def _receipt(sweep, requests, graphs, cfg, params, catalog):
    """Bind worker-validated objects to matching parent graph snapshots once per sweep."""
    if not isinstance(catalog, StaticTerminalCatalog):
        return sweep
    if not (
        len(sweep.flight_ids) == len(sweep.reduced_costs) == len(sweep.columns)
        and all(
            column is None or column.flight_id == flight_id
            for flight_id, column in zip(sweep.flight_ids, sweep.columns, strict=True)
        )
    ):
        object.__setattr__(sweep, "_certificate", None)
        return sweep
    records = {r['flight_id']: r for r in sweep.flight_records if r.get('priced')}
    request_defs = {r.flight_id: _request_definition(r) for r in requests}
    context = (cfg, params, catalog.entries)
    graph_objects = []
    for fid in sweep.flight_ids:
        if not records.get(fid, {}).get("_canonical_pricing_result"):
            continue
        graph = graphs.get(fid)
        if (graph is None or graph._search_cache.pricing_context != context
                or _request_definition(graph.request) != request_defs.get(fid)):
            continue
        graph_objects.append((fid, graph))
    certified_ids = {fid for fid, _graph in graph_objects}
    certified = tuple(c for c in (*sweep.columns, *sweep.extra_columns)
                      if c is not None and c.flight_id in certified_ids)
    object.__setattr__(sweep, '_certificate', (sweep._certificate_owner, sweep.columns, sweep.extra_columns,
                                             context, tuple(graph_objects), certified))
    return sweep


# --------------------------------------------------------------------------- parent side


def price_sweep(
    pricing_order: list[int],
    requests: list[FlightRequest],
    graphs: dict,
    cfg: SimConfig,
    params: ColGenParams,
    catalog: StaticTerminalCatalog,
    duals: dict,
    dual_view: DualView,
    flight_duals: dict[int, float],
    known_columns: dict[int, Column],
    *,
    forbidden_rows: AbstractSet[RowKey] = frozenset(),
    deadline: float | None = None,
    pool: "PricingPool | None" = None,
    heuristic_only: bool = False,
    platform: PricingPlatform | None = None,
) -> SweepResult:
    """Price ordered flights using the selected CPU workers or a reusable GPU platform.

    With ``heuristic_only=True``, returned reduced costs are achievable scores,
    not certified subproblem optima. ``complete`` only means every task finished;
    these scores must not be used to tighten a global pricing bound.

    CPU width comes from ``params.n_pricing_workers``; 0 is the sequential loop and is
    byte-identical to no pool at all. The sequential and GPU paths use ``graphs``;
    CPU workers build their own from ``requests`` (cheaper than pickling, see the module
    docstring). Passing ``pool`` is what makes each flight's compiled packing survive to the
    next iteration; omitting it builds and tears one down here, so a caller that prices a
    single sweep needs to know nothing about lifetimes.

    Parameters
    ------------
    - pricing_order (list[int]): flight ids to price; the accepted prefix is defined over
      this order.
    - requests (list[FlightRequest]): flight requests workers rebuild their own graphs from.
    - graphs (dict): prebuilt flight graphs for sequential CPU or GPU pricing.
    - cfg (SimConfig): simulation config.
    - params (ColGenParams): selects CPU workers or GPU batching and numerical mode.
    - catalog (StaticTerminalCatalog): the shared wall catalogue every worker graph must see.
    - duals (dict): the iteration's row duals, pickled once and shipped to every worker.
    - dual_view (DualView): the parent's dual view for sequential CPU or GPU pricing.
    - flight_duals (dict[int, float]): per-flight dual (``pi_f``) by flight id.
    - known_columns (dict[int, Column]): the incumbent column per flight, priced against as a
      cutoff.
    - deadline (float | None): absolute ``time.monotonic`` pricing deadline, or ``None``.
    - pool (PricingPool | None): caller-owned pool that outlives the sweep; ``None`` builds
      and tears one down here.
    - heuristic_only (bool): request the existing CPU candidate-only search.
    - platform (PricingPlatform | None): solve-scoped GPU runtime; None creates one here.

    Return
    --------
    - output (SweepResult): ordered results with independent completion and proof status.
    """

    forbidden_key = frozenset(forbidden_rows)
    if isinstance(pool, PricingPool) and (
        pool._cfg != cfg or pool._params != params or pool._catalog != catalog
        or pool._forbidden_rows != forbidden_key
        or pool._request_definitions != tuple(_request_definition(r) for r in requests)
    ):
        raise ValueError("pricing pool does not match the current request/config/catalog snapshot")
    if params.pricing_device == "gpu":
        if cfg.n_levels != 1:
            raise NotImplementedError(
                "GPU colgen pricing currently supports a single flight level; "
                "use pricing_device='cpu'"
            )
        if any(getattr(graph, "return_graph", None) is not None for graph in graphs.values()):
            raise NotImplementedError(
                "GPU colgen pricing does not yet support round-trip itineraries; use pricing_device='cpu'"
            )
        if pool is not None:
            raise ValueError("GPU pricing cannot use a CPU pricing pool")
        if heuristic_only:
            raise ValueError("GPU pricing does not implement the CPU cheap-pricing stage")
        result = _sweep_gpu(
            pricing_order, graphs, cfg, params, dual_view, flight_duals,
            known_columns, deadline, platform, forbidden_rows=forbidden_key,
        )
    elif params.n_pricing_workers == 0:
        if platform is not None:
            raise ValueError("A GPU platform cannot be supplied to CPU pricing")
        result = _sweep_sequential(
            pricing_order, graphs, cfg, params, dual_view, flight_duals,
            known_columns, deadline, heuristic_only, forbidden_rows=forbidden_key,
        )
    else:
        if platform is not None:
            raise ValueError("A GPU platform cannot be supplied to CPU pricing")
        result = _sweep_parallel(
            pricing_order, requests, cfg, params, catalog, duals, flight_duals,
            known_columns, deadline, pool, heuristic_only, forbidden_rows=forbidden_key,
        )
    unproved = any(r.get("unproved_overlap") for r in result.flight_records)
    if params.pricing_device == "cpu" and (heuristic_only or not result.complete or unproved):
        result = replace(result, certified=False,
                         status="deadline" if not result.complete else "approximate")
    return _receipt(result, requests, graphs, cfg, params, catalog)


def _gpu_options(params: ColGenParams) -> PricingOptions:
    """Resolve the GPU platform options shared by factory creation and reuse validation."""
    return PricingOptions(
        device="gpu", gpu_backend=params.pricing_gpu_backend,
        cpu_recompute=params.pricing_cpu_recompute, max_labels=params.pricing_gpu_max_labels,
        validate_routes=params.pricing_gpu_validate_routes,
        chunk_size=params.pricing_gpu_chunk_size,
        gpu_integer_bounds=params.pricing_gpu_integer_bounds,
        gpu_integer_audit=params.pricing_gpu_integer_audit,
        gpu_approach_bounds=params.pricing_gpu_approach_bounds,
        endpoint_bounds=params.pricing_gpu_endpoint_bounds,
        endpoint_max_rows=params.pricing_gpu_endpoint_max_rows,
        endpoint_cache_bytes=params.pricing_gpu_endpoint_cache_bytes,
        endpoint_cache_work=params.pricing_gpu_endpoint_cache_work,
        prepare_workers=params.pricing_gpu_prepare_workers,
        prepare_batch_size=params.pricing_gpu_prepare_batch_size,
        prepare_max_bytes=params.pricing_gpu_prepare_max_bytes,
        prepare_cache_bytes=params.pricing_gpu_prepare_cache_bytes,
    )


def make_pricing_platform(params: ColGenParams) -> PricingPlatform:
    """Create a lazy GPU platform using the full solver's backend and resource settings.

    Parameters
    ------------
    - params (ColGenParams): solver configuration selecting GPU pricing.

    Return
    --------
    - output (PricingPlatform): reusable runtime; physical device creation occurs on first use.
    """
    if params.pricing_device != "gpu":
        raise ValueError("make_pricing_platform requires GPU pricing parameters")
    return PricingPlatform(_gpu_options(params))


def _sweep_gpu(
    pricing_order: list[int], graphs: Mapping[int, FlightGraph], cfg: SimConfig,
    params: ColGenParams, dual_view: DualView, flight_duals: Mapping[int, float],
    known_columns: Mapping[int, Column], deadline: float | None,
    platform: PricingPlatform | None,
    *, forbidden_rows: AbstractSet[RowKey] = frozenset(),
) -> SweepResult:
    """Run bounded GPU batches and retain feasible incumbents without inventing a bound.

    Parameters
    ------------
    - pricing_order (list[int]): flight IDs in the master's required summation order.
    - graphs (Mapping[int, FlightGraph]): parent-owned graphs and canonical column registries.
    - cfg (SimConfig): shared geometry and occupancy-window configuration.
    - params (ColGenParams): device, precision, batch and label limits.
    - dual_view (DualView): complete fixed-price snapshot for this sweep.
    - flight_duals (Mapping[int, float]): assignment prices by flight ID.
    - known_columns (Mapping[int, Column]): feasible incumbent per flight when available.
    - deadline (float | None): shared monotonic pricing deadline.
    - platform (PricingPlatform | None): reusable physical GPU interface, or None.

    Return
    --------
    - output (SweepResult): processed results in order, with independent completion and
      optimality status. Unresolved batches retain valid columns but cannot certify.
    """
    own_platform = platform is None
    if platform is None:
        platform = make_pricing_platform(params)
    elif platform.options != _gpu_options(params):
        raise ValueError("pricing platform options do not match the current solver parameters")
    model = cost_model(cfg, params)
    ids: list[int] = []
    scores: list[float] = []
    bounds: list[float] = []
    columns: list[Column | None] = []
    records: list[dict[str, Any]] = []
    counters: Counter[str] = Counter()
    certified = platform.options.certify_search
    status = "complete" if certified else "approximate"
    timeout_id = None
    task_total_s = 0.0
    started = time.perf_counter()
    log.info("pricing sweep: %d flights on %s GPU, %s arithmetic",
             len(pricing_order), params.pricing_gpu_backend,
             "CPU-verified" if params.pricing_cpu_recompute else "unchecked FP32")
    forbidden_key = frozenset(forbidden_rows)
    prepared_batches = None
    if params.pricing_gpu_prepare_workers:
        prepared_batches = platform.price_batches([
            PricingProblem(graphs[fid], cfg, params, dual_view, flight_duals[fid],
                           known_column=known_columns.get(fid),
                           forbidden_rows=forbidden_key) for fid in pricing_order
        ], params.pricing_gpu_batch_size, deadline)
    try:
        for start in range(0, len(pricing_order), params.pricing_gpu_batch_size):
            if deadline is not None and time.monotonic() >= deadline:
                status, certified, timeout_id = "deadline", False, pricing_order[start]
                break
            batch_ids = pricing_order[start:start + params.pricing_gpu_batch_size]
            problems = [PricingProblem(graphs[fid], cfg, params, dual_view, flight_duals[fid],
                                       known_column=known_columns.get(fid),
                                       forbidden_rows=forbidden_key) for fid in batch_ids]
            batch_started = time.perf_counter()
            results = (platform.price_batch(problems, deadline=deadline) if prepared_batches is None
                       else next(prepared_batches))
            batch_s = time.perf_counter() - batch_started
            task_total_s += batch_s
            if len(results) != len(batch_ids):
                raise ValueError("GPU pricing returned an incomplete result vector")
            counters["gpu_batches"] += 1
            # The runtime repeats its shared work counts in each result. Sum each batch once.
            for key in ("gpu_dispatches", "labels", "candidates", "cpu_recomputations",
                        "verified_prunes", "gpu_prune_proposals", "canonical_validations",
                        "canonical_validation_skips", "canonical_rejections",
                        "grouped_labels"):
                counter = key if key.startswith("gpu_") else f"gpu_{key}"
                counters[counter] += int(results[0].stats.get(key, 0))
            batch_complete = True
            for position, (fid, result) in enumerate(zip(batch_ids, results, strict=True)):
                if result.flight_id != fid or (
                    result.column is not None and result.column.flight_id != fid
                ):
                    raise ValueError("GPU pricing returned a result for the wrong flight")
                if result.certified and (
                    not result.search_complete or result.upper_bound is None
                    or not result.upper_bound >= result.reduced_cost
                ):
                    raise ValueError("GPU pricing certificate does not bound its reduced cost")
                if not result.certified:
                    certified = False
                    if status == "complete":
                        status = "approximate"
                if not result.search_complete:
                    if batch_complete:
                        status = result.status
                        if status in {"complete", "approximate"}:
                            status = "incomplete"
                    batch_complete, certified = False, False
                    if result.status == "deadline" and timeout_id is None:
                        timeout_id = fid
                ids.append(fid)
                scores.append(float(result.reduced_cost))
                bounds.append(float(result.upper_bound) if result.certified else float("inf"))
                columns.append(result.column)
                record = _flight_record(fid, batch_s / len(batch_ids), priced=True, search={
                    "pricing_backend": result.backend,
                    "pricing_certified": result.certified,
                    "search_complete": result.search_complete,
                    "pricing_status": result.status,
                    "cpu_recompute": result.cpu_recompute,
                    "route_validation": platform.options.validate_routes,
                    "upper_bound": result.upper_bound,
                    "device_name": result.stats.get("device_name"),
                    "gpu_batch_index": counters["gpu_batches"] - 1,
                    "gpu_batch_size": len(batch_ids),
                    "timing_scope": "batch_share",
                    "_canonical_pricing_result": (
                        result.column is None or is_certified_column(result.column, graphs[fid], model)
                    ),
                })
                if position == 0:
                    record["gpu_batch_stats"] = dict(result.stats, wall_s=batch_s)
                records.append(record)
            log.info("  GPU priced %d/%d flights (%s)", len(ids), len(pricing_order), status)
            if not batch_complete:
                break
    finally:
        if prepared_batches is not None:
            if len(ids) == len(pricing_order) and status in {"complete", "approximate"}:
                next(prepared_batches, None)
            prepared_batches.close()
        if own_platform:
            platform.close()
    return SweepResult(
        tuple(ids), tuple(scores), tuple(columns), timeout_id,
        task_total_s=task_total_s, wall_s=time.perf_counter() - started,
        kernel_counters=counters, flight_records=tuple(records),
        certified=certified, status=status, upper_bounds=tuple(bounds),
    )


def _sweep_sequential(
    pricing_order, graphs, cfg, params, dual_view, flight_duals, known_columns, deadline,
    heuristic_only=False, *, forbidden_rows: AbstractSet[RowKey] = frozenset(),
) -> SweepResult:
    """The original in-process loop, kept verbatim as the parity baseline.

    Parameters
    ------------
    - pricing_order (list[int]): flight ids to price, in order; defines the accepted prefix.
    - graphs (dict): prebuilt flight graphs keyed by flight id.
    - cfg (SimConfig): simulation config.
    - params (ColGenParams): solver controls forwarded to ``price_flight``.
    - dual_view (DualView): the parent's dual view priced against.
    - flight_duals (dict[int, float]): per-flight dual (``pi_f``) by flight id.
    - known_columns (dict[int, Column]): incumbent column per flight, priced against as a cutoff.
    - deadline (float | None): absolute ``time.monotonic`` pricing deadline, or ``None``.

    Return
    --------
    - output (SweepResult): the accepted prefix in ``pricing_order`` order, ending at the
      first flight to time out.
    """

    flight_ids: list[int] = []
    reduced_costs: list[float] = []
    columns: list[Column | None] = []
    extra_columns: list[Column] = []
    task_total_s = 0.0
    before = Counter(kernel_stats())
    # Built here too, and not only in the pool: the two arms must report the same SHAPE or
    # a diagnostic that only exists under `--colgen-workers N` cannot be sanity-checked
    # against the loop it is supposed to reproduce.
    records: list[dict[str, Any]] = []
    # The sequential arm reports too, and has to: it is the arm a long production run uses
    # by default (`n_pricing_workers` ships at 0), so progress that existed only under a
    # pool would be missing exactly where a sweep takes longest.
    progress = _SweepProgress(len(pricing_order), 0)
    progress.begin()
    sweep_started = time.perf_counter()
    for flight_id in pricing_order:
        task_started = time.perf_counter()
        clear_search_record()
        extras = []
        extra_kwargs = {"additional_columns": extras} if params.columns_per_flight > 1 else {}
        try:
            reduced_cost, column = price_flight(
                graphs[flight_id],
                dual_view,
                flight_duals[flight_id],
                cfg,
                params,
                forbidden_rows=forbidden_rows,
                **extra_kwargs,
                heuristic_only=heuristic_only,
                known_column=known_columns.get(flight_id),
                deadline=deadline,
            )
        except PricingTimeout:
            records.append(_flight_record(
                flight_id, time.perf_counter() - task_started, priced=False
            ))
            progress.finish(len(flight_ids), complete=False)
            return SweepResult(
                tuple(flight_ids), tuple(reduced_costs), tuple(columns), flight_id,
                task_total_s, time.perf_counter() - sweep_started,
                Counter(kernel_stats()) - before, tuple(records),
                extra_columns=tuple(extra_columns),
            )
        task_s = time.perf_counter() - task_started
        record = _flight_record(flight_id, task_s, priced=True)
        record["_canonical_pricing_result"] = _certified_result(
            column, extras, graphs[flight_id], params, cfg)
        records.append(record)
        task_total_s += task_s
        flight_ids.append(flight_id)
        reduced_costs.append(float(reduced_cost))
        columns.append(column)
        extra_columns.extend(extras)
        progress.advance(len(flight_ids))
    progress.finish(len(flight_ids), complete=True)
    # One worker's worth of work, by definition -- which is what makes it the denominator
    # the parallel arm is compared against.
    return SweepResult(
        tuple(flight_ids), tuple(reduced_costs), tuple(columns), None,
        task_total_s, time.perf_counter() - sweep_started,
        Counter(kernel_stats()) - before, tuple(records),
        extra_columns=tuple(extra_columns),
    )


def _flight_record(flight_id: int, task_s: float, *, priced: bool, search=None) -> dict:
    """One flight's diagnostic row: its clock, plus whatever the kernel recorded.

    `search` is `pricing.last_search_record()` -- passed in by the pool arm, which read it
    inside the worker, and read here directly by the sequential arm. Empty when the flight
    never reached the compiled search at all, which is itself the answer to "why was this
    one cheap".

    Parameters
    ------------
    - flight_id (int): the flight this row is about; also overwrites any stale id in ``search``.
    - task_s (float): wall seconds spent on this flight.
    - priced (bool): whether the flight was priced (``False`` if it timed out).
    - search (dict | None): the kernel search record; ``None`` reads ``last_search_record()``
      here (the sequential arm), otherwise the pool passes the worker's own.

    Return
    --------
    - output (dict): the flight's row -- ``flight_id``, ``task_s``, ``priced``, ``worker``,
      ``pid``, merged with the kernel search record.
    """

    # `worker`/`pid` describe the SEQUENTIAL arm as written -- one worker, this process. The
    # pool overwrites both in `PricingPool._annotate`, where the true values are known.
    # Setting them here rather than only there is what keeps the two arms' rows the same
    # SHAPE, which is the property `test_both_arms_report_the_same_per_flight_rows` pins.
    record = {
        "flight_id": int(flight_id), "task_s": float(task_s), "priced": bool(priced),
        "worker": 0, "pid": os.getpid(),
    }
    record.update(last_search_record() if search is None else search)
    # After the update, so a stale `flight_id` in the search record can never rename the
    # flight this row is about.
    record["flight_id"] = int(flight_id)
    return record


class PricingPool:
    """Worker processes that outlive the sweep, one worker each.

    **Why a pipe per worker rather than a shared task queue.** A queue can express neither
    "keep this worker" nor "send this flight to THAT worker", and the second is what makes
    the first worth having (see :func:`_worker_assignment`). A pipe per process gives both,
    and gives two things a queue cannot: the parent can wait on a worker's PROCESS SENTINEL
    beside its results, so death is an event rather than a result that never comes; and
    teardown has no handler thread to get stuck behind, so :meth:`close` is bounded by
    construction rather than by a timeout wrapped around something unbounded.

    Sending never blocks on a busy peer, which is the hazard ``parallel.py`` had to invent
    an idle-only outbox flush to avoid. The large sends -- duals at sweep start, a stolen
    flight's inputs, releases after the merge -- go only to a worker idle in ``recv``; a busy
    worker is sent at most two chunks of flight ids. The only large payload flows the other
    way, and the parent drains every ready pipe on each wait rather than only the one it needs.

    **What this actually buys.** Two things, and the second was the larger one when measured:

    1. Each flight's compiled packing (``dp_prepare.prepared_for``, ~184 ms) is built once
       per SOLVE instead of once per sweep. It lives on the graph's ``_search_cache``, which
       a spawned worker starts cold, so a per-sweep pool threw every one away.
    2. Worker launch is parent-SERIAL: ``_repopulate_pool_static`` starts workers in a plain
       loop and ``spawn`` re-pickles the initargs for each one, so idle worker-seconds scale
       as ``W(W-1)/2`` rather than with W -- which is why the back half of a wide machine
       barely paid. A solve-scoped pool pays it once.

    **Memory.** Retained packings do NOT raise the peak: a worker already held its whole
    sweep's worth at end-of-sweep, so pinning converts "the same peak, discarded and rebuilt"
    into "the same peak, kept". Dispatch that ignored ownership would regress -- every worker
    would converge toward holding all n flights' packings and drained hop tables -- which is
    why a stolen flight changes OWNER and its old worker releases its graph: the pool still
    holds one graph per flight.
    """

    def __init__(
        self, requests, cfg: SimConfig, params: ColGenParams, catalog,
        *, forbidden_rows: AbstractSet[RowKey] = frozenset(),
        ground_pad_rows: bool = False,
    ) -> None:
        """Assign every request its initial worker and prepare an unstarted pool.

        Builds the flight->worker map (:func:`_worker_assignment`); the processes themselves
        are not spawned until :meth:`start`.

        Parameters
        ------------
        - requests (Iterable[FlightRequest]): every flight the solve will price.
        - cfg (SimConfig): simulation config, forwarded to each worker.
        - params (ColGenParams): supplies ``n_pricing_workers`` (must be >= 1) and chunksize.
        - catalog (StaticTerminalCatalog): the shared wall catalogue, forwarded to workers.
        - forbidden_rows (AbstractSet[RowKey]): fixed-claim walls saturated for the solve.
        - ground_pad_rows (bool): force ``level = -1`` customer ground-pad rows on every worker
          (needed when fixed claims leave a pad partially occupied or capacities differ).

        Return
        --------
        - output (None): raises ``ValueError`` when ``n_pricing_workers`` is not positive.
        """
        self._requests = pickle.loads(pickle.dumps(list(requests), protocol=pickle.HIGHEST_PROTOCOL))
        self._request_definitions = tuple(_request_definition(r) for r in self._requests)
        self._cfg = cfg
        self._params = params
        self._catalog = catalog
        self._forbidden_rows = frozenset(forbidden_rows)
        self._ground_pad_rows = bool(
            ground_pad_rows
            or params.cell_capacity > 1
            or params.ground_pad_capacity > 1
            or any(row.kind == "cell" and row.level == -1 for row in self._forbidden_rows)
            or any(
                request.return_to_origin
                or request.parked_since_s is not None
                or request.pad_hold_after_s > 0.0
                for request in self._requests
            )
        )
        self._n_workers = int(params.n_pricing_workers)
        if self._n_workers <= 0:
            raise ValueError("PricingPool needs at least one worker")
        self._host_plan = split_workers_across_hosts(self._n_workers, allocated_worker_hosts())
        self._worker_host = {
            worker: host for host, indices in self._host_plan for worker in indices
        }
        self._host_group: RemoteHostGroup | None = None
        self._worker_of = _worker_assignment(
            [request.flight_id for request in self._requests], self._n_workers
        )
        # A stolen flight's request travels with it, so its new owner can build the graph.
        self._request_of = {request.flight_id: request for request in self._requests}
        self._steal = bool(params.pricing_work_stealing)
        self._channels: list | None = None
        self._worker_pid: dict[int, int] = {}
        # A pool instance's own id, so an epoch from a DIFFERENT pool can never compare
        # equal to one of ours -- belt and braces against a future caller that builds two.
        self._uid = uuid.uuid4().hex
        self._counter = itertools.count(1)
        self._poisoned: str | None = None

    @property
    def worker_of(self) -> dict[int, int]:
        """A copy of the current ``{flight_id -> worker index}`` ownership."""
        return dict(self._worker_of)

    @property
    def worker_host(self) -> dict[int, str]:
        """Return a copy mapping each worker index to its assigned hostname."""
        return dict(self._worker_host)

    @property
    def host_worker_counts(self) -> dict[str, int]:
        """Return assigned worker counts keyed by host in allocation order."""
        return {host: len(indices) for host, indices in self._host_plan}

    def start(self, deadline: float | None = None) -> float:
        """Bring the workers up. Idempotent; returns seconds spent, 0.0 if already running.

        ``deadline`` bounds the readiness wait, and bounding it matters: a worker killed
        during its initializer produces no exception and no result, so an unbounded wait
        would sit outside every clock the solver owns. Bounded by the caller's OWN deadline,
        for the same reason :func:`_sweep_results` is.

        Parameters
        ------------
        - deadline (float | None): absolute ``time.monotonic`` deadline bounding the spawn
          ramp and readiness wait; ``None`` waits unbounded.

        Return
        --------
        - output (float): seconds spent starting workers, or 0.0 if already up; raises
          ``_WorkerStartTimeout`` if the deadline passes before every worker reports ready.
        """

        if self._channels is not None:
            return 0.0
        ensure_nofile_limit()
        started = time.perf_counter()
        # `spawn` explicitly rather than by platform default: `fork` would inherit the
        # parent's numba runtime and thread state, which is exactly the combination that is
        # unsafe.
        ctx = mp.get_context("spawn")
        # Bound to the list BEFORE the loop, so a failure partway through leaves the
        # processes that were created reachable by `close()` rather than orphaned.
        self._channels = []
        try:
            # From the CURRENT owners, which stealing moves, so a started worker holds
            # exactly the flights the parent will route to it.
            worker_requests: list[list[FlightRequest]] = [[] for _ in range(self._n_workers)]
            for request in self._requests:
                worker_requests[self._worker_of[request.flight_id]].append(request)
            def _spawn_local_workers(indices: Sequence[int]) -> None:
                """Spawn local ``_worker_main`` processes on Node 0 for ``indices``."""
                for worker in indices:
                    # CHECKED BEFORE EACH SPAWN, not only before the readiness wait. Starting a
                    # process is synchronous and `spawn` re-pickles the arguments each time, so
                    # a deadline consulted only afterwards still pays the whole serial spawn ramp
                    # -- tens of seconds at high worker counts, for a solve already out of time.
                    if deadline is not None and time.monotonic() >= deadline:
                        raise _WorkerStartTimeout(
                            f"the pricing deadline passed while starting worker {worker} of "
                            f"{self._n_workers}"
                        )
                    parent_conn, child_conn = ctx.Pipe()
                    args = (
                        child_conn, worker, worker_requests[worker], self._cfg,
                        self._params, self._catalog,
                    )
                    if self._ground_pad_rows:
                        args = (*args, self._forbidden_rows, True)
                    elif self._forbidden_rows:
                        args = (*args, self._forbidden_rows)
                    proc = ctx.Process(
                        target=_worker_main,
                        args=args,
                        daemon=True,
                    )
                    proc.start()
                    # The parent's copy of the CHILD end is closed immediately, and that is what
                    # makes EOF meaningful: while any copy stays open in this process, a dead
                    # worker's pipe never reports end-of-file and death would be invisible.
                    child_conn.close()
                    self._channels.append(_WorkerChannel(worker, proc, parent_conn))

            if len(self._host_plan) <= 1:
                _spawn_local_workers(range(self._n_workers))
            else:
                if deadline is not None and time.monotonic() >= deadline:
                    raise _WorkerStartTimeout(
                        f"the pricing deadline passed while starting worker 0 of "
                        f"{self._n_workers}"
                    )
                spec_by_peer = {
                    rank: {
                        "kind": "dp",
                        "target": _worker_main,
                        "cfg": self._cfg,
                        "params": self._params,
                        "catalog": self._catalog,
                        **({"forbidden_rows": self._forbidden_rows} if self._forbidden_rows else {}),
                        **({"ground_pad_rows": True} if self._ground_pad_rows else {}),
                        "workers": tuple((w, worker_requests[w]) for w in indices),
                    }
                    for rank, (_host, indices) in enumerate(self._host_plan[1:])
                }
                host_group = RemoteHostGroup(self._host_plan[1:])
                self._host_group = host_group
                try:
                    host_group.start_daemons(
                        spec_by_peer, head_host=self._host_plan[0][0],
                        deadline=deadline, clock=lambda: time.monotonic(),
                    )
                    _spawn_local_workers(self._host_plan[0][1])
                    remote_channels = host_group.accept_workers(
                        deadline=deadline, clock=lambda: time.monotonic(),
                    )
                except WorkerHostTimeout as exc:
                    raise _WorkerStartTimeout(str(exc)) from exc
                except WorkerHostError as exc:
                    raise RuntimeError(str(exc)) from exc
                for worker, (conn, remote_proc) in remote_channels.items():
                    self._channels.append(_WorkerChannel(worker, remote_proc, conn))
                self._channels.sort(key=lambda ch: ch.index)

            # Wait for every worker to report. Blocking here rather than on the first flight
            # keeps `pool_setup_s` honest and surfaces an initializer failure named, at
            # startup, instead of on some later flight.
            for channel in self._channels:
                remaining = (
                    None if deadline is None else max(0.0, deadline - time.monotonic())
                )
                if not channel.conn.poll(remaining):
                    raise _WorkerStartTimeout(
                        f"pricing worker {channel.index} did not report ready before the "
                        f"pricing deadline"
                    )
                try:
                    tag, pid, init_error = channel.conn.recv()
                except (EOFError, OSError) as exc:
                    raise _WorkerStartTimeout(
                        f"pricing worker {channel.index} died before reporting ready"
                    ) from exc
                if tag != "ready":
                    raise RuntimeError(f"unexpected startup message: {tag!r}")
                if init_error is not None:
                    raise RuntimeError(
                        f"pricing worker {channel.index} failed to "
                        f"initialise:\n{init_error}"
                    )
                channel.pid = pid
                self._worker_pid[channel.index] = pid
        except BaseException:
            self.close()
            raise
        return time.perf_counter() - started

    def run_sweep(
        self, pricing_order: Sequence[int], duals: Mapping, flight_duals: Mapping[int, float],
        known_columns: Mapping[int, Column], deadline: float | None,
        heuristic_only: bool = False,
    ) -> SweepResult:
        """Price one sweep across the workers, in ``pricing_order`` order.

        Poisons the pool (refusing further sweeps) if startup times out, the sweep stops
        early, or it raises: the workers are then mid-assignment with unread results in their
        pipes, and an incomplete sweep always ends the solve anyway.

        Parameters
        ------------
        - pricing_order (list[int]): flight ids to price; defines the accepted prefix.
        - duals (dict): the iteration's row duals, pickled once and shipped to every worker.
        - flight_duals (dict[int, float]): per-flight dual (``pi_f``) by id, sliced per worker.
        - known_columns (dict[int, Column]): incumbent column per flight, sliced per worker
          and priced against as a cutoff.
        - deadline (float | None): absolute ``time.monotonic`` deadline for the whole sweep.

        Return
        --------
        - output (SweepResult): the accepted prefix in ``pricing_order`` index order, with
          ``wall_s``, ``pool_setup_s`` and annotated ``flight_records`` filled in.
        """

        return self._run(pricing_order, duals, flight_duals, known_columns, deadline,
                         heuristic_only=heuristic_only)

    def seed_routes(self, flight_ids: Sequence[int], deadline: float | None) -> SweepResult:
        """Seed flights on their persistent CPU workers, preserving completed-prefix order.

        Startup is included in this call. Completed seeds are identical to serial seeds;
        wall deadlines can retain a different prefix. The parent still canonicalizes and
        inserts routes and departure ladders. Work stealing uses the same ownership rules
        as pricing, retaining the graph on the worker that actually built the seed.

        Parameters
        ------------
        - flight_ids (Sequence[int]): seed order, also defining the accepted prefix.
        - deadline (float | None): absolute monotonic cutoff, including worker startup.

        Return
        --------
        - output (SweepResult): seed columns (None for infeasible flights), timings and
          worker diagnostics. Scores are placeholders, never certified pricing bounds.
        """

        return replace(self._run(flight_ids, {}, {}, {}, deadline, seed=True), certified=False)

    def _run(
        self, pricing_order: Sequence[int], duals: Mapping, flight_duals: Mapping[int, float],
        known_columns: Mapping[int, Column], deadline: float | None,
        heuristic_only: bool = False, *, seed: bool = False,
    ) -> SweepResult:
        """Run one ordered phase using the existing bounded transport and ownership policy.

        Parameters
        ------------
        - pricing_order (Sequence[int]): ordered flights for the phase.
        - duals (Mapping): capacity prices; empty for seeds.
        - flight_duals (Mapping[int, float]): flight prices; empty for seeds.
        - known_columns (Mapping[int, Column]): incumbent routes; empty for seeds.
        - deadline (float | None): absolute monotonic cutoff including startup.
        - heuristic_only (bool): use cheap pricing when requested.
        - seed (bool): dispatch initial-route generation instead of pricing.

        Return
        --------
        - output (SweepResult): accepted prefix with timings and worker diagnostics.
        """

        if self._poisoned is not None:
            raise RuntimeError(f"pricing pool is no longer usable: {self._poisoned}")
        # Distinct from the `sweep_started` below, which starts after `start()` so that
        # `wall_s` measures the sweep and `pool_setup_s` measures the launch. This one
        # only ever reports the failed-startup path.
        attempt_started = time.perf_counter()
        try:
            setup_s = self.start(deadline)
        except _WorkerStartTimeout as exc:
            # An empty accepted prefix, which is what "the clock ran out before anything
            # could be priced" already means everywhere else in this module -- and what the
            # sequential arm returns for the same input. Raising instead would make an
            # already-expired deadline an ERROR on the parallel path and a short prefix on
            # the sequential one.
            self._poisoned = f"workers never started: {exc}"
            return SweepResult(
                (), (), (), pricing_order[0] if pricing_order else None,
                0.0, time.perf_counter() - attempt_started, Counter(), (), 0.0,
            )

        epoch = (self._uid, next(self._counter))
        # No cyclic collection from here until the merge ends, while workers depend on this
        # process for their duals and their next flight: a full collection of a
        # 1,537-flight solve's heap took 8.5 s mid-sweep and idled all 44 workers through
        # it. Results are acyclic, so deferring the collection to after the merge holds back
        # no memory worth having; the caller's setting returns.
        collecting = gc.isenabled()
        gc.disable()
        # Old owner -> flights stolen from it. Released only once the merge is over: the old
        # owner is mid-batch until then, so a release per steal would pile up unread in its
        # pipe (~234 fit on macOS) and block the parent. Until then the thief's new copy and
        # the old owner's warm one coexist, one extra graph per steal.
        released: dict[int, list[int]] = collections.defaultdict(list)
        try:
            # Pickled ONCE for all workers -- see `_load_sweep_state` for why the mapping
            # cannot be sliced and why one buffer beats W traversals.
            duals_blob = pickle.dumps(duals, protocol=pickle.HIGHEST_PROTOCOL)

            own_flights: list[list[int]] = [[] for _ in range(self._n_workers)]
            for flight_id in pricing_order:
                own_flights[self._worker_of[flight_id]].append(flight_id)

            sweep_started = time.perf_counter()
            for channel in self._channels:
                own = set(own_flights[channel.index])
                # FIFO on this worker's pipe, so the duals are installed before the tasks
                # that read them. That ordering is the whole delivery mechanism, and it
                # works because the worker is idle in `recv` at this moment -- so the send
                # cannot block on a busy peer.
                try:
                    # Send remaining seconds so deadlines never depend on cross-host clocks.
                    remaining_s = None if deadline is None else max(0.0, deadline - time.monotonic())
                    channel.send((
                        "sweep",
                        epoch,
                        duals_blob,
                        {f: flight_duals[f] for f in own if f in flight_duals},
                        {f: c for f, c in known_columns.items() if f in own},
                        remaining_s,
                        heuristic_only,
                    ))
                except (BrokenPipeError, ConnectionError, OSError):
                    # The ordered collector reports the dead owner's first missing flight.
                    pass
            dispatch = _Dispatch(pricing_order, self._worker_of, self._n_workers, self._steal)
            chunksize = max(1, int(self._params.pricing_chunksize))

            def send(worker: int, flight_ids: list[int]) -> None:
                """Send one batch; a stolen flight carries its inputs and changes owner."""
                adopted = []
                for flight_id in flight_ids:
                    previous = self._worker_of[flight_id]
                    if previous == worker:
                        continue
                    # `.get`: a missing flight dual then fails in the worker, exactly as it
                    # does for a flight its owner prices.
                    adopted.append((self._request_of[flight_id], flight_duals.get(flight_id),
                                    known_columns.get(flight_id)))
                    self._worker_of[flight_id] = worker
                    released[previous].append(flight_id)
                # Own flights go to a worker at most two chunks ahead, and a stolen flight's
                # inputs only to a worker with nothing outstanding (idle in `recv`), so this
                # cannot fill a pipe. A failed send means the worker died; its sentinel
                # reports that as a lost flight.
                try:
                    self._channels[worker].send(
                        ("seed" if seed else "price", epoch, list(flight_ids),
                         chunksize, tuple(adopted)))
                except (BrokenPipeError, ConnectionError, OSError):
                    pass

            progress = _SweepProgress(len(pricing_order), self._n_workers)
            try:
                accepted = _accepted_prefix(
                    _sweep_results(
                        _PipeCollector(self._channels, self._host_group), self._n_workers,
                        pricing_order, dispatch, deadline, progress, send=send,
                        chunksize=chunksize,
                    )
                )
            except BaseException as exc:
                # The workers are mid-assignment and their pipes hold results nobody will
                # read, so this pool cannot be trusted for another sweep.
                self._poisoned = f"sweep raised {type(exc).__name__}: {exc}"
                raise
        finally:
            if collecting:
                gc.enable()
        accepted = replace(
            accepted,
            wall_s=time.perf_counter() - sweep_started,
            pool_setup_s=setup_s,
            flight_records=self._annotate(accepted.flight_records, dispatch),
        )
        if not accepted.complete:
            # The prefix stopped early, so the workers are still working and their pipes
            # still hold results. Rather than reason about how those interleave with a next
            # sweep, refuse one: an incomplete sweep ALWAYS ends the solve (`solver` sets
            # `pricing_complete = False` and breaks), so no reachable caller wants another.
            self._poisoned = (
                f"sweep ended early at flight {accepted.timeout_flight_id}; "
                f"outstanding work was abandoned"
            )
            return accepted
        # Every result is in, so every worker is idle in `recv`: one release each.
        for previous, flight_ids in released.items():
            try:
                self._channels[previous].send(("release", tuple(flight_ids)))
            except (BrokenPipeError, ConnectionError, OSError):
                pass
        return accepted

    def _annotate(self, records, dispatch):
        """Add ``worker`` and ``pid`` to each diagnostic row.

        Done in the PARENT rather than returned by the worker: the parent chose the worker
        for every flight (``dispatch.holder_of``), and the pid follows from the worker. That
        keeps `_price_one`'s result tuple, `_accepted_prefix` and `_flight_record` untouched
        -- the reduction rule this module exists to enforce reads as unchanged in the diff.

        These two keys are what make worker skew observable: `max` over `mean` of
        per-worker `task_s` says how unbalanced the split was, and a flight whose `worker`
        differs from the previous sweep's was stolen.

        Observable is not the same as recorded: these rows reach a caller only through
        `solve`'s per-iteration callback, are never returned in `stats`, and are skipped
        when a sweep ends early. Anything wanting the skew afterwards has to aggregate them
        as they go, which is what `analysis/run_colgen_timed.py:_worker_skew` does.
        """

        annotated = []
        for record in records:
            worker = dispatch.holder_of(record["flight_id"])
            annotated.append({
                **record, "worker": worker, "pid": self._worker_pid.get(worker, -1),
            })
        return tuple(annotated)

    def close(self) -> None:
        """Stop the workers. Idempotent, bounded, and it leaks nothing.

        Three escalating steps, none of which can block indefinitely: ask each worker to
        stop, wait a bounded time for it to exit, then SIGKILL whatever is still alive and
        reap it. There are no handler threads between the parent and the worker, which is
        what makes this statement possible at all -- the previous ``mp.Pool`` transport
        could only ever bound ``terminate()`` from outside and leave its blocked thread
        behind, because that thread was waiting on the input-queue lock of a worker that
        had died holding it.
        """

        self._poisoned = self._poisoned or "closed"
        channels = self._channels or ()
        host_group = self._host_group
        self._host_group = None
        for channel in channels:
            try:
                channel.send(("stop",))
            except (BrokenPipeError, OSError, ValueError):
                pass
        # ONE short grace window shared by all of them, not `_CLOSE_JOIN_TIMEOUT_S` each.
        # An idle worker sees `stop` and exits in milliseconds, so the polite path costs
        # nothing; a worker mid-assignment is blocked writing into a pipe the parent has
        # stopped draining and will NEVER see `stop`, so waiting on it is pure delay. That is
        # not hypothetical -- per-worker joins turned teardown after a lost worker into many
        # seconds of pure delay, on a solve that had already failed.
        graceful_until = time.monotonic() + _GRACEFUL_STOP_S
        for channel in channels:
            try:
                channel.proc.join(max(0.0, graceful_until - time.monotonic()))
            except Exception:
                pass
        for channel in channels:
            try:
                if channel.proc.is_alive():
                    channel.proc.kill()
            except Exception:
                pass
        # Share one bounded reap window across all local and remote handles so a partitioned
        # peer host cannot multiply _CLOSE_JOIN_TIMEOUT_S by the per-node worker count.
        kill_until = time.monotonic() + _CLOSE_JOIN_TIMEOUT_S
        for channel in channels:
            try:
                channel.proc.join(max(0.0, kill_until - time.monotonic()))
            except Exception:
                pass
            channel.close()
        self._channels = None
        if host_group is not None:
            host_group.close(graceful=True, grace_s=_GRACEFUL_STOP_S, kill_s=_CLOSE_JOIN_TIMEOUT_S)

    def __enter__(self) -> "PricingPool":
        return self

    def __exit__(self, *_exc) -> bool:
        self.close()
        return False


def _sweep_parallel(
    pricing_order, requests, cfg, params, catalog, duals, flight_duals,
    known_columns, deadline, pool: "PricingPool | None" = None, heuristic_only=False,
    *, forbidden_rows: AbstractSet[RowKey] = frozenset(),
) -> SweepResult:
    """Fan the sweep across the workers, on a caller-owned pool when there is one.

    With no pool the sweep builds one for itself and tears it down, which is what
    `price_sweep` does when called outside a solve. That path is now a special case of the
    solve-scoped one rather than a second implementation, so there is exactly one route
    through the workers and the tests that drive `price_sweep` directly still exercise it.

    Parameters
    ------------
    - pricing_order (list[int]): flight ids to price, in order; defines the accepted prefix.
    - requests (list[FlightRequest]): flight requests workers rebuild their own graphs from.
    - cfg (SimConfig): simulation config.
    - params (ColGenParams): supplies ``n_pricing_workers`` and ``pricing_chunksize``.
    - catalog (StaticTerminalCatalog): the shared wall catalogue every worker graph must see.
    - duals (dict): the iteration's row duals, pickled once and shipped to every worker.
    - flight_duals (dict[int, float]): per-flight dual (``pi_f``) by flight id.
    - known_columns (dict[int, Column]): incumbent column per flight, priced against as a cutoff.
    - deadline (float | None): absolute ``time.monotonic`` pricing deadline, or ``None``.
    - pool (PricingPool | None): caller-owned pool that outlives the sweep; ``None`` builds and
      tears one down here.

    Return
    --------
    - output (SweepResult): the accepted prefix in ``pricing_order`` index order.
    """

    if pool is not None:
        return pool.run_sweep(pricing_order, duals, flight_duals, known_columns, deadline,
                              heuristic_only)
    with PricingPool(requests, cfg, params, catalog, forbidden_rows=forbidden_rows) as own:
        return own.run_sweep(pricing_order, duals, flight_duals, known_columns, deadline,
                             heuristic_only)


def _price_batch(task):
    """Price one chunk of flights in a worker, in order.

    Module level because `spawn` pickles by qualified name. Kept as its own function, taking
    one packed argument, because the in-process tests drive it directly to exercise a
    worker's pricing path without spawning anything.
    """

    epoch, flight_ids = task
    return [_price_one(epoch, flight_id) for flight_id in flight_ids]


def _sweep_results(
    collect: Callable[[float | None], tuple[dict[int, list[tuple]], set[int]]],
    n_workers: int,
    pricing_order: Sequence[int],
    dispatch: _Dispatch,
    deadline: float | None,
    progress: _SweepProgress | None = None,
    *,
    send: Callable[[int, list[int]], None],
    chunksize: int = 1,
) -> Iterator[tuple]:
    """Dispatch the sweep and merge the per-worker results into ``pricing_order`` order.

    ``collect(timeout) -> (results_by_worker, died)`` and ``send(worker, flight_ids)`` are
    the only things this needs from the transport, which is what lets it be tested
    without processes at all. ``dispatch`` (:class:`_Dispatch`) decides what each send
    carries: every worker gets its up-front head, is then kept up to two chunks ahead on
    its own flights, and a worker that runs dry asks again only when its last result is in
    -- which is when it may steal.

    **Death is an event now, not an inference.** ``collect`` waits on process sentinels
    alongside the pipes, so a worker that dies is reported in ``died`` immediately. The
    predecessor could only notice by waiting out the entire remaining budget and then asking
    whether the process had changed -- so a worker lost in the first second of a 1,200 s
    solve consumed all 1,200 before anyone said so, and even then it was a race.

    The deadline still bounds the wait, and the bound is the caller's OWN absolute deadline
    rather than a grace period invented here: past it the sweep was going to stop regardless,
    so nothing is abandoned that would otherwise have been kept.

    Both give-ups are reported as **that flight timing out**, which re-enters the discard
    rule the sequential loop already defines: the caller gets a short prefix with
    ``timeout_flight_id`` set and ``complete`` False. A truncated prefix that merely *looked*
    complete would be far worse than a hang -- ``master.upper_bound`` would take a bound over
    flights that were never priced.

    **Why a reorder buffer.** A worker's own flights still come back in ``pricing_order``
    order, but a stolen flight arrives after the thief's own flights, wherever it sits in
    the order. Results are therefore held by flight id until ``pricing_order`` reaches
    them, which rule 2 requires. A result for a flight that worker was never sent -- or
    sent once and answered twice -- is a merge bug and raises rather than becoming a
    reduced cost under the wrong flight.

    Parameters
    ------------
    - collect (Callable): ``collect(timeout) -> (results_by_worker, died)``.
    - n_workers (int): number of worker pipes to merge.
    - pricing_order (list[int]): flight ids in the order results are yielded.
    - dispatch (_Dispatch): this sweep's queues; decides every send.
    - deadline (float | None): absolute ``time.monotonic`` cutoff bounding each wait, or ``None``.
    - progress (_SweepProgress | None): progress reporter; ``None`` builds a default one.
    - send (Callable): ``send(worker, flight_ids)`` delivers one batch to one worker.
    - chunksize (int): most own flights per send.

    Return
    --------
    - output (Iterator[tuple]): yields each flight's result tuple (the ``_price_one`` shape) in
      ``pricing_order`` order; a give-up yields that flight as a timeout and stops. Raises
      ``RuntimeError`` if a worker returns a flight it was not sent.
    """

    chunksize = max(1, int(chunksize))
    depth = 2 * chunksize
    # Per worker, the flights sent and not yet answered; its size is the worker's backlog.
    sent: list[set[int]] = [set() for _ in range(n_workers)]
    pending: dict[int, tuple] = {}
    dead: set[int] = set()

    def refill(worker: int) -> None:
        """Top ``worker`` up to ``depth`` outstanding flights, if it is alive."""
        while worker not in dead and len(sent[worker]) < depth:
            batch = dispatch.take(worker, chunksize, idle=not sent[worker], dead=dead)
            if not batch:
                return
            send(worker, batch)
            sent[worker].update(batch)

    if progress is None:
        progress = _SweepProgress(len(pricing_order), n_workers)
    done = 0
    progress.begin()
    for worker in range(n_workers):
        refill(worker)
    for flight_id in pricing_order:
        while flight_id not in pending:
            holder = dispatch.holder_of(flight_id)
            if holder in dead:
                warnings.warn(
                    f"pricing worker {holder} died mid-sweep; its result for flight "
                    f"{flight_id} will never arrive (OOM killer?)",
                    RuntimeWarning, stacklevel=2,
                )
                progress.finish(done, complete=False)
                yield flight_id, False, 0.0, None, 0.0, {"pool_worker_lost": 1}, {}
                return
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            # COLLECT FIRST, then check the clock. Testing the deadline before draining
            # would discard results that had already arrived merely because the clock
            # passed while they sat in the pipe -- work that was done, paid for, and is
            # part of the prefix the sequential loop would have kept.
            #
            # Sliced rather than waiting the whole remaining budget in one call, so a
            # worker that dies is noticed within a poll interval even if its sentinel
            # somehow does not wake the wait.
            slice_s = (
                _WORKER_POLL_S if remaining is None else min(remaining, _WORKER_POLL_S)
            )
            collected, died = collect(slice_s)
            dead |= died
            for worker, results in collected.items():
                for result in results:
                    if result[0] not in sent[worker]:
                        # One set lookup per flight, and it turns a merge bug from a WRONG
                        # NUMBER -- a reduced cost filed under another flight -- into a crash.
                        raise RuntimeError(
                            f"pricing worker {worker} returned flight {result[0]}, which "
                            f"it was not sent"
                        )
                    sent[worker].remove(result[0])
                    pending[result[0]] = result
                refill(worker)
            if flight_id in pending or dispatch.holder_of(flight_id) in dead:
                continue
            if remaining is not None and time.monotonic() >= deadline:
                progress.finish(done, complete=False)
                yield flight_id, False, 0.0, None, 0.0, {}, {}
                return
        done += 1
        progress.advance(done)
        yield pending.pop(flight_id)
    progress.finish(done, complete=True)


def _accepted_prefix(results) -> SweepResult:
    """Reduce worker results, IN THE ORDER GIVEN, to the prefix the sequential loop keeps.

    Split out from :func:`_sweep_parallel` because this, and not the pool, is the rule the
    module exists to enforce -- and a live pool cannot demonstrate it.  ``deadline`` is a
    wall clock, so a sweep is either past it (every flight times out and the prefix is
    empty for reasons that would survive the rule being deleted) or comfortably inside it
    (nothing times out at all).  The shape the rule is FOR -- a flight that timed out with
    COMPLETED flights on both sides of it, which is what a pool produces and a sequential
    loop never sees -- has no reproducible wall-clock recipe, but as a sequence of results
    it is three lines of test.

    ``wall_s`` is left at zero: the caller owns the clock, because it has to start before
    the pool exists.

    Parameters
    ------------
    - results (Iterable[tuple]): per-flight result tuples in ``pricing_order`` order, each the
      ``_price_one`` shape.

    Return
    --------
    - output (SweepResult): the accepted prefix, ending at the first unpriced (timed-out)
      result; ``wall_s`` is left ``0.0`` because the caller owns the clock.
    """

    flight_ids: list[int] = []
    reduced_costs: list[float] = []
    columns: list[Column | None] = []
    extra_columns: list[Column] = []
    task_total_s = 0.0
    # `Counter.update` ADDS where `dict.update` would REPLACE, which is the whole reason
    # this is a Counter: a plain dict here would silently report only the last task's tally.
    counters: Counter[str] = Counter()
    records: list[dict[str, Any]] = []
    for result in results:
        flight_id, priced, reduced_cost, column, task_s, deltas, search = result[:7]
        extras = result[7] if len(result) > 7 else ()
        if not priced:
            # Past the first gap nothing is accepted, so returning here stops consuming --
            # which abandons the outstanding tasks, and leaving the caller's `with` block
            # terminates the pool.  The timed-out task's own seconds are deliberately not
            # added: they are not work the sweep kept.
            # The timed-out flight's row IS kept even though its seconds are not: it is
            # the one the sweep stopped for, so a straggler hunt needs it most.
            records.append(_flight_record(flight_id, task_s, priced=False, search=search))
            # And its COUNTERS are kept, which the seconds argument above does not extend
            # to.  The only counter an unpriced result ever carries is the synthetic
            # `pool_worker_lost` marker `_sweep_results` attaches when it finds the worker
            # gone -- an ordinary `PricingTimeout` returns `{}` -- so dropping them here
            # discarded the one signal that distinguishes "a worker died" from "the clock
            # ran out", and made `solver`'s `pricing_worker_lost` branch unreachable.
            counters.update(deltas)
            return SweepResult(
                tuple(flight_ids), tuple(reduced_costs), tuple(columns), flight_id,
                task_total_s, 0.0, counters, tuple(records),
                extra_columns=tuple(extra_columns),
            )
        records.append(_flight_record(flight_id, task_s, priced=True, search=search))
        task_total_s += task_s
        counters.update(deltas)
        flight_ids.append(flight_id)
        reduced_costs.append(float(reduced_cost))
        columns.append(column)
        extra_columns.extend(extras)
    return SweepResult(
        tuple(flight_ids), tuple(reduced_costs), tuple(columns), None,
        task_total_s, 0.0, counters, tuple(records),
        extra_columns=tuple(extra_columns),
    )
