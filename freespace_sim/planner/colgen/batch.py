"""Whole-schedule integration for the column-generation planner."""

from __future__ import annotations

from dataclasses import replace
import logging
import time

from ...config import SimConfig
from ...dss import DSS
from ...ledger import ReservationLedger
from ...scenario import Scenario
from ...types import (
    DenialReason,
    FlightRequest,
    IntentStatus,
    OperationalIntent,
    as_terminal,
)
from ...uss import _warn_if_terminal_dropped
from .params import ColGenParams
from .solver import ColGenSolver
from .translate import column_to_intent

log = logging.getLogger(__name__)


class ColumnGenerationPlanner:
    """Factory-facing marker for a planner that solves the whole schedule at once."""

    plans_terminal_airspace = True
    plans_whole_schedule = True

    def __init__(self, params: ColGenParams | None = None) -> None:
        """Store the run's :class:`ColGenParams`, defaulting to the shipped configuration."""
        self.params = params if params is not None else ColGenParams()

    def plan(
        self,
        req: FlightRequest,
        ledger: ReservationLedger,
        cfg: SimConfig,
    ) -> OperationalIntent:
        """Refuse the per-flight protocol; :func:`run_batch` is the execution path."""
        raise RuntimeError("colgen is a whole-schedule planner; run it through sim.run batch mode")


def _log_iteration(state: dict) -> None:
    """One INFO line per column-generation iteration.

    Both gap scales, because which one is the gate is a parameter and the other is the
    honest magnitude; `columns_added` because a sweep that stops adding columns is the
    signal that the pool has converged, whatever the bound says.
    """

    log.info(
        "colgen iter %s: lp=%.6g gap_revenue=%.3g gap_cost=%.3g columns=%s (+%s) "
        "rc_sum=%.6g rc_n+=%s sweep_s=%.1f",
        state.get("iteration", "?"),
        state.get("lp_objective", float("nan")),
        state.get("lp_gap_revenue", float("nan")),
        state.get("lp_gap_cost", float("nan")),
        state.get("columns", "?"),
        state.get("columns_added", "?"),
        state.get("rc_sum", float("nan")),
        state.get("rc_n_positive", "?"),
        state.get("sweep_s", float("nan")),
    )


# The keys `warm_start.build` writes that describe the PLACED columns rather than a reason a
# flight was left out.  Everything else in its stats counter is an unplaced-flight reason and
# is logged as one -- see `_build_warm_start`.  Kept beside the reader rather than exported
# from `warm_start`, because the coupling is one-way: adding a reason there needs no edit
# here, while adding a summary key does, and a summary key leaking into the log is visible.
_BUILD_SUMMARY_KEYS = frozenset(
    {"placed", "placed after a hold", "ladder columns", "total held steps", "rows over cap", "cost"}
)


def _build_warm_start(requests, cfg: SimConfig, static_terms, params: ColGenParams):
    """Run ``params.warm_start_planner`` and translate its schedule into seed columns.

    Returns ``None`` when no warm-start planner is configured, which is the shipped
    default -- see `ColGenParams.warm_start_planner` for why this is opt-in.

    Failures here are LOUD.  A warm start that silently produces nothing is invisible in
    the output: the run simply looks like an ordinary unseeded solve, and the seeded and
    unseeded arms of an experiment become indistinguishable after the fact.  The one thing
    that is tolerated quietly is individual flights the column model cannot express (an
    air hold, a route outside the O-D ellipse); those are counted and logged, and
    the master can complete them from nominal seeds when enabled. Provided-only mode
    leaves missing flights for pricing to recover.

    Parameters
    ------------
    - requests (list[FlightRequest]): the flights to seed; re-planned by the warm-start
      planner and, for those it accepts, rebuilt into columns.
    - cfg (SimConfig): sim config, forwarded to the warm-start ``sim.run`` and graph build.
    - static_terms (Iterable): the static terminal catalog (permanent walls), handed to both
      ``sim.run`` and the graph build so the seed pass sees the same walls as the solve.
    - params (ColGenParams): solver controls; reads ``warm_start_planner`` and is forwarded
      to ``build_flight_graph``.

    Return
    --------
    - output (dict[int, list[Column]] | None): seed columns per placed flight, or ``None``
      when no warm-start planner is configured. Raises ``RuntimeError`` when the planner
      accepts no flights or yields no usable columns (seeding would be a silent no-op).
    """

    planner = params.warm_start_planner
    if planner is None:
        return None

    # Imported here, not at module scope: `sim` imports this module to reach
    # `ColumnGenerationPlanner`, so a top-level import would be circular.
    from freespace_sim import sim
    from freespace_sim.planner.colgen import warm_start as warm_start_module
    from freespace_sim.planner.colgen.network import (
        FlightGraphInfeasible,
        RowIndex,
        build_flight_graph,
        terminal_catalog,
    )
    from freespace_sim.planner.colgen.objective import cost_model

    started = time.monotonic()
    cfg_ws = (
        replace(cfg, flight_levels_m=(cfg.flight_levels_m[0],))
        if params.cell_capacity > 1 and cfg.n_levels == params.cell_capacity
        else cfg
    )
    # Merge request-only terminals with `static_terms` the same way `ColGenSolver.solve` does,
    # so A* sees every permanent wall enforced during translation and pricing.
    catalog = terminal_catalog(requests, static_terms, cfg_ws)
    # `static_terminals` is handed over rather than left to `sim.run` to re-derive, and this
    # is a correctness requirement.  That derivation is not a function of the requests: from
    # a demand model it is every PLACED hub, from a bare request list only the hubs a flight
    # touches.  This call passes a bare request list, so without the override a hub that
    # draws no flight in the horizon would be SOLID for the colgen solve but OPEN for the A*
    # pass seeding it -- A* then routes through walls colgen enforces, and the columns
    # carrying those routes are rejected in translation and counted as drops.
    seeded = sim.run(
        cfg_ws,
        requests=list(requests),
        planner_name=planner,
        progress=False,
        static_terminals=list(catalog.entries),
    )
    accepted = {
        intent.request.flight_id: intent for intent in seeded.intents if intent.accepted
    }
    if not accepted:
        raise RuntimeError(
            f"warm_start_planner={planner!r} accepted no flights; there is nothing to seed"
        )
    graphs = {}
    for request in requests:
        if request.flight_id not in accepted:
            continue
        try:
            graphs[request.flight_id] = build_flight_graph(request, cfg_ws, catalog, params)
        except FlightGraphInfeasible:
            # The main solve reports this request's denial; other seeds remain useful.
            continue
    if not graphs:
        log.info("warm start has no graph-compatible flights; continuing without seeds")
        return None

    # Built the SAME WAY `ColGenSolver.solve` builds its own, and that is a correctness
    # requirement rather than tidiness: `warm_start.build` calls `row_index.cap(row)` on
    # every claim of every candidate column, and `RowIndex.cap` raises `KeyError` for an
    # unregistered terminal rather than assuming capacity one.  The static catalog alone
    # covers today's scenarios only because `run_batch` refuses terminal endpoints unless
    # `terminal_airspace_always_active`, which puts every terminal in `static_terms` -- an
    # invariant enforced three frames away.  Registering the graphs' own terminals too costs
    # nothing and removes the dependency on it.
    row_index = RowIndex(
        {terminal.id: terminal.capacity for _c, terminal in catalog.entries},
        cell_capacity=params.cell_capacity,
        ground_pad_capacity=params.ground_pad_capacity,
    )
    for graph in graphs.values():
        for terminal_id, capacity in graph.terminal_capacities.items():
            row_index.register_terminal(terminal_id, capacity)
    seed_columns, stats = warm_start_module.build(
        accepted, graphs, cfg_ws, cost_model(cfg_ws, params), row_index,
        max_shift=params.warm_start_max_shift_steps,
        require_joint_feasibility=(params.seed_nominal_routes
                                   or params.warm_start_max_shift_steps > 0),
    )
    # Every flight that did NOT place, logged by reason.  Without this the only number a
    # reader gets is `accepted - placed`, which cannot tell an inexpressible route (an air
    # hold) from one the repair loop could not fit inside `max_shift` -- and those point at
    # completely different fixes.
    #
    # Selected by EXCLUDING the summary keys rather than by matching a reason prefix, and
    # the direction matters: `build` interpolates its reasons (`f"unconvertible: {why}"`),
    # so a prefix filter silently loses any reason phrased differently later, which is the
    # failure this logging exists to prevent.  Excluding instead means a new key shows up
    # uninvited -- noise in one log line, not a missing diagnosis.
    unplaced = sorted(
        (reason, count) for reason, count in stats.items() if reason not in _BUILD_SUMMARY_KEYS
    )
    log.info(
        "warm start from %s: %d/%d flights accepted, %d placed as columns, "
        "%d held, %d rows over cap, %.1fs%s",
        planner,
        len(accepted),
        len(requests),
        stats["placed"],
        stats["total held steps"],
        stats["rows over cap"],
        time.monotonic() - started,
        (
            "; unplaced: " + ", ".join(f"{reason} x{count}" for reason, count in unplaced)
            if unplaced
            else ""
        ),
    )
    if not seed_columns:
        raise RuntimeError(
            f"warm_start_planner={planner!r} produced no usable columns from "
            f"{len(accepted)} accepted flights; seeding would be a silent no-op"
        )
    return seed_columns


def run_batch(
    scenario: Scenario,
    cfg: SimConfig,
    ledger: ReservationLedger,
    dss: DSS,
    static_terms,
    status,
    report,
    collector,
    *,
    params: ColGenParams | None = None,
    on_iteration=None,
) -> tuple[list[OperationalIntent], dict]:
    """Solve once, then file every result through the normal DSS in FCFS order.

    The stats are returned alongside the intents rather than only logged because the
    intents alone cannot answer "did this solve converge" -- a run that stopped at
    iteration 1 files a complete, feasible, ordinary-looking accepted set.  ``sim.run``
    carries them onto :class:`~freespace_sim.sim.SimResult` so they reach the run folder.

    ``collector`` is accepted for parity with the parallel runner.  Column generation has
    no A* telemetry hooks, so its conflict/filed streams intentionally remain empty.

    Pricing fans across worker processes when ``params.n_pricing_workers`` is nonzero, and
    runs in this process otherwise (the default -- the pool is opt-in because its memory is
    linear in workers).  :func:`pricing_pool.price_sweep` reproduces the sequential loop's
    prefix RULE and hands the reduced costs back in index order, so on any sweep that
    finishes the columns and the objective do not move.  It is NOT answer-identical on a
    sweep that hits the deadline: ``PricingTimeout`` fires off a wall clock, not a work
    budget, so a pool -- running flights concurrently -- finishes more of them before the
    SAME absolute deadline and keeps a longer accepted prefix.  Longer is strictly more
    pricing done inside the budget, not worse, but it is a different column set, so a parity
    run must leave ``n_pricing_workers`` at 0.  ``sim.run``'s own ``parallel`` argument is a
    different mechanism -- the A* speculative runner -- and rejects whole-schedule planners,
    so the two never interact.

    Parameters
    ------------
    - scenario (Scenario): the batch to solve; each ``scenario.events`` entry carries one
      :class:`FlightRequest`, and the event order is the FCFS filing order.
    - cfg (SimConfig): sim config; multiple ``flight_levels_m`` are supported on CPU pricing.
    - ledger (ReservationLedger): the shared commit ledger; must be the one ``dss`` holds
      and must be empty (pre-existing reservations must be fixed row claims, not dynamic).
    - dss (DSS): files each intent via ``dss.commit`` in FCFS order.
    - static_terms: the static terminal catalog (permanent walls), forwarded to the warm
      start and the solver.
    - status: per-flight callback ``status(done, request, intent)`` invoked as each files.
    - report: optional progress callback ``report(done, total, intent)``; falsy to skip.
    - collector: accepted for parallel-runner parity and otherwise unused (see above).
    - params (ColGenParams | None): solver controls; defaults to ``ColGenParams()``.
    - on_iteration: per-iteration callback forwarded to the solver; defaults to
      :func:`_log_iteration`, because a silent multi-minute sweep is worse than a banner.

    Return
    --------
    - output (tuple[list[OperationalIntent], dict]): the filed intents (one per event, in
      order) and the solver ``stats`` dict, which alone records whether the solve converged.
    """
    if getattr(dss, "ledger", ledger) is not ledger:
        raise ValueError("colgen batch requires dss and run_batch to share one ledger")
    if ledger.n_volumes:
        raise ValueError(
            "colgen batch requires an empty dynamic ledger; pre-existing reservations "
            "must first be represented as fixed row claims"
        )
    del collector

    events = tuple(scenario.events)
    requests = [event.request for event in events]
    if not cfg.terminal_airspace_always_active and any(
        as_terminal(request.origin_terminal) is not None
        or as_terminal(request.dest_terminal) is not None
        for request in requests
    ):
        raise NotImplementedError(
            "colgen terminal endpoints require terminal_airspace_always_active=True; "
            "without permanent walls, transient foreign terminal geometry is not represented "
            "by the batch capacity rows"
        )
    for request in requests:
        dest_term = as_terminal(request.dest_terminal)
        if request.return_to_origin and dest_term is not None:
            raise NotImplementedError(
                f"flight {request.flight_id}: colgen round-trip itineraries require a non-terminal "
                "customer destination (dest_terminal is None); an untagged ground dwell inside "
                f"terminal {dest_term.id!r} conflicts with permanent terminal airspace"
            )

    batch_params = params if params is not None else ColGenParams()
    if batch_params.ground_pad_capacity > 1 or (
        batch_params.cell_capacity > 1 and cfg.n_levels != batch_params.cell_capacity
    ):
        raise NotImplementedError(
            "sim.run colgen batch filing commits 3D volumes to DSS and requires "
            "cell_capacity=1 and ground_pad_capacity=1 (or unified 2D + 3D lift with "
            "len(cfg.flight_levels_m) == cell_capacity and ground_pad_capacity=1); call "
            "ColGenSolver.solve, solve_zeta, or experiments.colgen_full_cohort for pure 2D "
            "multi-capacity sectors"
        )
    if batch_params.pricing_device == "gpu" and cfg.n_levels != 1:
        raise NotImplementedError(
            "GPU colgen pricing currently supports a single flight level; "
            "use pricing_device='cpu'"
        )
    if batch_params.pricing_device == "gpu" and any(request.return_to_origin for request in requests):
        raise NotImplementedError(
            "GPU colgen pricing does not yet support round-trip itineraries; use pricing_device='cpu'"
        )
    # BEFORE the solve, because both existing colgen banners fire after it returns and the
    # thing most likely to end a run badly is decided here.  The only pre-solve line that
    # mentions parallelism is `sim.run`'s "mode=sequential", which describes the A*
    # speculative runner and reads "sequential" whatever this is set to -- so without this a
    # run fanning across many processes would announce itself as serial and then, if it is
    # OOM-killed, HANG rather than fail (`pricing_pool`).  The memory figure rides on the
    # line because it is linear in worker count, and that is the whole hazard.
    workers = batch_params.n_pricing_workers
    log.info(
        "colgen pricing: %s | %d flights | objective=%s greedy=%s ladder=%s",
        (f"{workers} worker processes, memory LINEAR in that count "
         f"(~2.1 GB each above a 3.9 GB in-process baseline at 50 flights); "
         f"an OOM-killed worker hangs the sweep"
         if workers else "in-process (sequential sweep)"),
        len(requests),
        batch_params.objective,
        (f"{batch_params.greedy_budget_s_per_flight} s/flight"
         if batch_params.greedy_budget_s_per_flight else "off"),
        batch_params.seed_ladder_steps or "off",
    )
    # Optional warm start from another planner.  Built HERE rather than inside the solver
    # because it needs `sim.run`, and the sim imports colgen -- doing it in `solver` would
    # close an import cycle.  This is the layer that already owns the scenario.
    seed_columns = _build_warm_start(requests, cfg, static_terms, batch_params)
    solve_started = time.monotonic()
    result = ColGenSolver().solve(
        requests, cfg, static_terms, batch_params,
        seed_columns=seed_columns,
        on_iteration=on_iteration if on_iteration is not None else _log_iteration,
        # Worker count is NOT plumbed here: it rides on `batch_params.n_pricing_workers`,
        # which `price_sweep` reads directly.  Do NOT reintroduce a `parallel=` config that
        # maps an explicit 0 to `None`: `price_sweep` reads `None` as "the dataclass default"
        # rather than "sequential", which would turn `--colgen-workers 0` into a pool.
    )
    solve_elapsed = time.monotonic() - solve_started
    solve_share = solve_elapsed / len(events) if events else 0.0
    stats = result.stats
    log.info(
        "colgen solver: backend=%s termination=%s iterations=%s objective=%s:%s "
        "lp_gap=%s ip_gap=%s selected=%s/%d search_exhausted=%s columns=%s rows=%s "
        "stage=%s graphs=%s seeds=%s graph_s=%s seed_s=%s master_s=%s "
        "arc_nodes=%s arc_checks=%s cache_hits=%s wall_queries=%s wall_candidates=%s "
        "elapsed_s=%.3f",
        stats.get("backend", "unknown"),
        stats.get("termination_reason", "unknown"),
        stats.get("iterations", "unknown"),
        # Named, because `objective` is in the cost model's currency: at
        # objective="total_cost" it is weighted cost units, not seconds.
        stats.get("objective_name", "unknown"),
        stats.get("objective", "unknown"),
        stats.get("lp_gap", "unknown"),
        stats.get("ip_gap", "unknown"),
        stats.get("selected_flights", len(result.columns)),
        len(requests),
        len(stats.get("search_exhausted_flight_ids", ())),
        stats.get("n_columns", "unknown"),
        stats.get("n_materialized_rows", "unknown"),
        stats.get("preprocessing_stage", "unknown"),
        stats.get("graphs_built", "unknown"),
        stats.get("seeds_completed", "unknown"),
        stats.get("graph_build_elapsed_s", "unknown"),
        stats.get("seed_elapsed_s", "unknown"),
        stats.get("time_to_master_s", "unknown"),
        stats.get("arc_expanded_nodes", "unknown"),
        stats.get("arc_checks", "unknown"),
        stats.get("arc_cache_hits", "unknown"),
        stats.get("wall_index_queries", "unknown"),
        stats.get("wall_index_candidates", "unknown"),
        solve_elapsed,
    )
    # A second line rather than a longer first one: the line above is a stable format that
    # callers grep, so answers to a different question -- "how converged is this really, and
    # where did the wall go" -- go here instead of destabilising it.
    log.info(
        "colgen detail: gap_metric=%s lp_gap_revenue=%s lp_gap_cost=%s ip_gap_revenue=%s "
        "greedy_s=%s pricing_wall_s=%s",
        stats.get("gap_metric", "unknown"),
        stats.get("lp_gap_revenue", "unknown"),
        # The cost-scale gap is logged beside the revenue one deliberately: with M an
        # artificial big-M the revenue gap can read as converged while this one is still
        # enormous, and only printing the first hides that entirely.
        stats.get("lp_gap_cost", "unknown"),
        stats.get("ip_gap_revenue", "unknown"),
        stats.get("initial_greedy_elapsed_s", "unknown"),
        stats.get("pricing_wall_s", "unknown"),
    )
    # A budget-terminated solve still returns a full, feasible schedule -- so it looks
    # exactly like a converged one in the results, and nothing downstream can tell them
    # apart.  Say it once, loudly, at the point the run can still be re-launched with a
    # bigger budget.  Pricing is the whole cost, so on the reference DP this is the
    # ordinary outcome at scenario scale rather than an exotic failure.
    if stats.get("termination_reason") == "time_limit":
        log.warning(
            "colgen stopped on its time limit (%.0fs) after %s iteration(s) -- this is the "
            "best schedule found within the budget, NOT a converged column-generation "
            "solution. Raise --colgen-time-limit to converge.",
            batch_params.time_limit_s,
            stats.get("iterations", "?"),
        )
    # The third truncated exit.  `solver` treats it exactly like the branch above -- every
    # denial becomes SEARCH_EXHAUSTED and the schedule is uncertified -- and the shipped cap
    # of 30 makes it reachable, so leaving it unannounced is the same failure that branch
    # exists to prevent.
    elif stats.get("termination_reason") == "iteration_limit":
        log.warning(
            "colgen stopped at its iteration cap (%s) -- this is the best schedule found "
            "within that many column-generation rounds, NOT a converged solution. Raise "
            "--colgen-max-iterations to continue.",
            batch_params.max_iterations,
        )
    # The one truncated exit that is a FAULT rather than a budget, and it needs its own
    # remedy for exactly that reason: raising the time limit does nothing, and the run will
    # keep dying in the same place.  A pricing worker was replaced mid-sweep, which in
    # practice means the OOM killer took it -- memory is linear in `--colgen-workers`, so
    # the fix is fewer of them, not more patience.
    elif stats.get("termination_reason") == "pricing_worker_lost":
        log.warning(
            "colgen lost a pricing worker mid-sweep after %s iteration(s) and stopped -- "
            "this is the best schedule found before that, NOT a converged solution. A "
            "worker that disappears without an exception is almost always the OOM killer, "
            "and pricing memory is linear in worker count: RE-RUN WITH FEWER "
            "--colgen-workers (currently %s), not with a bigger time limit.",
            stats.get("iterations", "?"),
            stats.get("n_pricing_workers", "?"),
        )
    # A different fact with a different remedy, which is why it is not folded into either
    # message above: the generation loop finished, and only the final integer master failed
    # to PROVE its selection optimal over the pool it was handed.  The schedule is feasible
    # and may well be optimal; it is simply uncertified, so no absent flight can be reported
    # as a physical denial. The native IP has its own search cap, separate from the
    # whole-solve deadline. The solver converts the configured gap to the backend's
    # revenue scale; report the user's configured tolerance here.
    elif stats.get("termination_reason") == "ip_not_proven":
        log.warning(
            "colgen's generation loop converged (%s iterations) but the final integer "
            "master returned status=%s without proving optimality over its %s columns. "
            "The schedule is feasible; its optimality is NOT certified, and every denial "
            "is reported as search-exhausted rather than infeasible. The IP search cap "
            "is %gs. Increase --colgen-ip-time-limit for more search; ensure "
            "--colgen-ip-reserve and --colgen-time-limit leave enough time for setup "
            "and search. Loosening ip_gap (currently %g) asks it to prove less.",
            stats.get("iterations", "?"),
            stats.get("ip_status", "unknown"),
            stats.get("n_columns", "?"),
            batch_params.ip_time_limit_s,
            batch_params.ip_gap,
        )
    # The two gap scales can disagree by orders of magnitude, and only one of them is the
    # gate.  Under `gap_metric="revenue"` the denominator carries n*M, so with M an
    # artificial big-M the gate can close on a pool barely past the greedy start.  Both
    # bounds stay valid -- they are different optimal dual vertices of a degenerate master,
    # and the gate keys on how tight the one the backend happened to return is (Gurobi and
    # HiGHS routinely differ here).  A converged LP also says nothing about the integrality
    # gap over the pool it converged on.  So when the two scales disagree, say so rather
    # than let "lp_gap" read as "solved".
    # Report the criterion that actually stopped the solve.  `lp_gap` and `heuristic_gap`
    # are different quantities against different thresholds -- the LP bound against
    # `lp_gap`, the incumbent against `ip_gap` -- and quoting the LP's numbers at a run
    # that stopped on the heuristic's describes something that did not happen.
    reason = stats.get("termination_reason")
    cost_gap, threshold = (
        (stats.get("heuristic_gap_cost"), batch_params.ip_gap)
        if reason == "heuristic_gap"
        else (stats.get("lp_gap_cost"), batch_params.lp_gap)
    )
    if (
        reason in {"lp_gap", "heuristic_gap"}
        and batch_params.gap_metric == "revenue"
        and isinstance(cost_gap, float)
        and cost_gap > threshold
    ):
        log.warning(
            "colgen stopped on the revenue-scale %s at iteration %s, but the same gap on "
            "the cost scale is still %.3g (threshold %g) -- the revenue scale is "
            "normalised by an objective containing n*M (M=%g), so it closes early on a "
            "degenerate master. Re-run with --colgen-gap-metric cost to price against "
            "total cost instead.",
            reason,
            stats.get("iterations", "?"),
            cost_gap,
            threshold,
            batch_params.M,
        )

    intents: list[OperationalIntent] = []
    search_exhausted = frozenset(result.stats.get("search_exhausted_flight_ids", ()))
    total = len(events)
    for done, event in enumerate(events, 1):
        request = event.request
        filing_started = time.monotonic()
        column = result.columns.get(request.flight_id)
        if column is None:
            intent = OperationalIntent(
                request=request,
                status=IntentStatus.REJECTED,
                denial_reason=(
                    DenialReason.SEARCH_EXHAUSTED
                    if request.flight_id in search_exhausted
                    else DenialReason.BUDGET_EXCEEDED
                ),
                planner="colgen",
                solve_time_s=solve_share,
            )
        else:
            lifted = result.intents.get(request.flight_id) if result.intents is not None else None
            intent = (
                replace(lifted, solve_time_s=solve_share)
                if lifted is not None
                else column_to_intent(column, request, cfg, solve_share_s=solve_share)
            )

        _warn_if_terminal_dropped(request, intent)
        was_accepted = intent.accepted
        committed = dss.commit(intent)
        intent.solve_time_s += time.monotonic() - filing_started
        if was_accepted and not committed:
            log.error(
                "colgen filing denial -- covering bug: flight_id=%s",
                request.flight_id,
            )

        intents.append(intent)
        status(done, request, intent)
        if report:
            report(done, total, intent)

    return intents, stats
