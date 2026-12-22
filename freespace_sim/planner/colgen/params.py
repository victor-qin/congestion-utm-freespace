"""Configuration for the column-generation planner."""

from __future__ import annotations

import math
import operator
import os
from dataclasses import dataclass, fields

from .worker_hosts import allocated_node_count


# Planners whose schedule colgen can translate into a warm start. A module constant so
# `params` can validate a name without importing the planner registry: colgen is imported BY
# the sim, so reaching back for it here would be circular.
WARM_START_PLANNERS = frozenset({"astar"})


@dataclass(frozen=True, slots=True)
class ColGenParams:
    """Network and solver controls for one column-generation run.

    The gaps use relative objective units (``1e-4`` means 0.01%).  ``M`` is the
    per-flight benefit in the maximize master objective ``M - delay_s``; it is
    deliberately much larger than the shipped ground-delay budget so a usable
    trajectory dominates cancellation.  ``time_limit_s`` is a best-effort
    whole-solve wall budget: pricing and native LP/IP calls receive the remaining
    time, with checks between graph, seed, and lazy-separation rounds.  A single
    synchronous geometry/backend call cannot be preempted and may overrun slightly.
    """

    # THE knob that sizes the pricing search, and it is one degree of freedom doing two jobs:
    # how far over the LATTICE geodesic a priced route may fly (in hops; one hop = `dt_s` of air
    # time), and the spatial corridor derived from that budget. Terminal-lane corridors
    # account for their fixed prefixes/suffixes and envelope the remaining endpoint paths;
    # the corridor is derived, not an independent choice.
    #
    # ABSOLUTE, not a fraction of the flight length: every flight gets the same room to route
    # around a busy cell regardless of distance, where a fractional cap is harshest exactly
    # where the absolute room is smallest. Measured against the lattice geodesic, not
    # `enroute_reference_m`, because hex quantization alone already puts most flights well over
    # the Euclidean straight line.
    #
    # 0 pins the geodesic; a large value effectively disables the bound. Deliberately
    # suboptimal -- a route needing more than this is unreachable even if optimal -- so this is
    # the first knob to widen (`--colgen-max-air-overrun`) if a congested scenario denies
    # flights pricing ought to place, and the dominant term in how much search a sweep does.
    max_air_overrun_hops: int = 6
    # Gurobi by default, NOT "auto": "auto" falls back to HiGHS silently when gurobipy is
    # missing, and the backend is answer-affecting (Gurobi's duals can close the revenue gap at
    # iteration 1 where HiGHS runs many more). "gurobi" raises instead, naming the missing
    # extra. Gurobi also scales -- HiGHS reaches the master through `scipy.optimize.milp`, which
    # takes no incumbent, so its final IP runs cold and single-threaded. Colgen therefore needs
    # `uv sync --extra gurobi` and a real licence; set "highs" to opt out, or "auto" for the old
    # silent fall-back.
    solver: str = "gurobi"
    max_iterations: int = 30
    # Flights released per LNS try; zero retains the rounding heuristic.
    lns_destroy_flights: int = 0
    # Before sequential swaps, jointly repair the most LP-disagreed neighborhood.
    # Budget includes construction; 0 retains the original sequential-only heuristic.
    lns_joint_time_limit_s: float = 0.5
    # Default: replace rounding/LNS with a full-pool IP after each completed pricing round.
    # Zero disables it. Each call is bounded by the pricing deadline so the final
    # IP reserve remains available; feasible improvements seed the next round.
    iteration_ip_time_limit_s: float = 30.0
    iteration_ip_eager: bool = True
    # Best-effort whole-solve wall budget (20 min). The old 120 s default could not finish a
    # single pricing sweep on a real instance and reported `time_limit` with a heuristic-only
    # schedule. `ip_reserve_s = min(5, 0.05 * t)` is already at its cap here, so the tail left
    # for the final IP does not move with this; an enabled greedy's rate is still clamped by
    # `pricing_deadline`, so raising this lifts that stage's ceiling on a large enough batch.
    time_limit_s: float = 1200.0
    # Caps the FINAL restricted-master IP on its own, NOT as a share of `time_limit_s`. Without
    # it a loop that converges early (on `lp_gap` or `max_iterations`) hands the MILP every
    # remaining second -- unbounded from the IP's point of view precisely when the loop went
    # well. Exceeding it is not a failure: `solve_ip` falls back to the independently validated
    # rounding incumbent and reports a non-optimal `ip_status`, so the run still produces a
    # claim-feasible (just uncertified) schedule. Composes with `ip_reserve_s`: that is how much
    # pricing holds back, this is how long the IP may then run.
    ip_time_limit_s: float = 120.0
    # Whole-solve seconds held back from preprocessing, LPs and pricing for the final IP
    # stage. None preserves the legacy min(5, 5% of time_limit_s) reserve. This includes
    # IP setup and separation, so reserve more than ip_time_limit_s when the full native
    # search allowance is required. The whole-solve deadline remains authoritative.
    ip_reserve_s: float | None = None
    # Ceiling on rows the final IP may pre-materialize, or None for no ceiling (the shipped
    # default, and the behaviour measured throughout this PR).
    # `RestrictedMaster.materialize_bindable_rows` is all-or-nothing: over the bound it
    # materializes NOTHING and the separation loop runs as before, because a partial set is the
    # worst of both. Worth having reachable because eager materialization scales WITH the pool,
    # so a denser pool than any measured here would otherwise have no brake.
    max_eager_ip_rows: int | None = None
    lp_gap: float = 1e-3
    ip_gap: float = 1e-3
    # Revenue per served flight in the set-packing objective `sum (M - delay_s) x`. Its only
    # requirement is that serving beats denying (`M > max delay_s`); everything above that is
    # numerical harm, because the coefficients `M - delay_s` then carry the optimized quantity
    # in their last few digits. The delay bound is ~4,600 s (ground capped by
    # `max_ground_delay_s`, air by `max_air_overrun_hops`), so 1e4 clears it ~2.2x. Reported
    # cost is `n*M - ip_objective` and `Column.delay_s` has no M in it, so archived numbers stay
    # on one ruler -- but M conditions the search, so it is answer-affecting even though the
    # metric is not.
    M: float = 10_000.0
    epsilon: float = 1e-6
    # Two consumers that scale differently. `master.round_heuristic` runs this many randomized
    # rounding restarts per iteration (cheap; 16/32/64 returned the identical incumbent on 98
    # flights, so the low default is honest). `_greedy_feasible_selection` ALSO derives its
    # candidate cap from this (x16), unrelated to rounding -- worth knowing before changing it,
    # since that stage walks flights in order and the cap truncates how many it reaches.
    n_heuristic_tries: int = 16
    # total_cost prices ground delay and excess cruise time at the configured rates.
    # total_delay assigns equal weight, so exchanging equal amounts of ground and air
    # delay creates a tie and can reduce pruning during pricing.
    objective: str = "total_cost"
    # Which scale the lp_gap / ip_gap thresholds use.
    #   "revenue" -- the paper's eqs (10)/(11): (UB - RMP)/RMP on the maximize objective, whose
    #                scale includes n*M.
    #   "cost"    -- the same absolute gap normalized by total cost; stricter when M >> cost.
    # Pinned to "cost" because "revenue" is not scale-free in M: it reduces to `tau*M` (n
    # cancels), so it reads "stop unless the average flight can still save `tau*M` seconds" --
    # 100 s at M=1e6 but 1 s at M=1e4. "cost" measures the gap against the quantity being
    # optimized and does not move with M, which is the property a default needs.
    gap_metric: str = "cost"
    # Optionally run another planner first and hand colgen its schedule -- as pool columns AND
    # the starting incumbent. None (default) opens from colgen's own geodesic seeds; "astar"
    # seeds from FCFS A*. OFF BY DEFAULT for reporting honesty, not cost (A* is cheap against a
    # colgen solve): enabling it silently would make "colgen" in every future result mean "A*
    # plus colgen refinement" -- a different, weaker claim -- with no way to tell archived runs
    # apart. Reported in `stats` for the same reason.
    warm_start_planner: str | None = None
    # False starts from supplied columns only: no nominal-route construction,
    # departure ladder, or greedy nominal-route scheduling pass. Pricing may
    # still generate nominal routes later. The solve requires supplied columns.
    seed_nominal_routes: bool = True
    # For each supplied flight's first column, add up to this many departure
    # steps on EACH side, clipped to the graph's legal departure window.
    # Zero leaves provided columns unchanged; 10 offers up to 20 alternatives.
    provided_seed_ladder_steps: int = 0
    # Extra departure steps allowed when fitting translated warm-start routes.
    # Zero preserves translated departures; provided-only mode leaves joint
    # conflicts to the IP instead of filtering or repairing the imports.
    warm_start_max_shift_steps: int = 8
    # Pure clock translations of each flight's seed, offered to the master before the first LP.
    # A shift is arithmetic, not a search, and pricing otherwise spends its early iterations
    # rediscovering exactly these. See :func:`solver._add_departure_ladder`; 0 disables.
    seed_ladder_steps: int = 20
    # Spacing between departure alternatives in lattice steps.
    seed_ladder_stride: int = 1
    # Wall clock for the post-first-LP greedy, PER FLIGHT. NOW 0, WHICH DISABLES THE STAGE. The
    # stage's cutoff is measurably worthless: it produces `best_heuristic`, handed to pricing as
    # the `known_column` each subproblem prunes against, whose reduced cost `entry_rc` is exactly
    # 0.0 on every flight of every sweep measured -- LP duality forces it (pool columns have
    # rc <= 0 by optimality, complementary slackness pins the basic one at 0). Removing it leaves
    # pricing's time unchanged and moves the objective by ~0.1% with no consistent sign. Turning
    # it off does NOT remove the fallback schedule: `best_heuristic` is set from `round_heuristic`
    # BEFORE this stage, which only replaces it on a measured improvement. Most likely wrong where
    # `time_limit_s` genuinely binds and a better heuristic is the answer rather than a head start
    # -- an untested regime, so raise it there if it matters.
    greedy_budget_s_per_flight: float = 0.0
    # Worker processes for the per-iteration pricing sweep; 0 keeps it in-process. A pure
    # performance knob (`pricing_pool.price_sweep` reproduces the sequential loop's accepted
    # prefix and order) but NOT free: each worker rebuilds every graph and holds its own label
    # pool, so memory is linear in this count (~12.5 GB at 4 workers on 50 density flights),
    # which is what forecloses a 4 GB/core cluster node and keeps the default at 0. An
    # OOM-killed worker HANGS the sweep rather than raising (see `pricing_pool`), so the failure
    # mode is silence. Answer-identical to the sequential loop ONLY on a sweep that FINISHES:
    # `pricing_deadline` is a wall clock, so a pool keeps a longer accepted prefix within the
    # same budget -- a parity A/B must pin this to 0 on both arms. This is the single home for
    # the setting.
    n_pricing_workers: int = 0
    # `mp.Pool.imap`'s chunksize. 1 is right and raising it is a trap: a pricing task ships one
    # int in and ~14 KB out against tens of seconds of compute, so there is nothing to amortize,
    # while chunking costs load balance (pre-partitioned chunks leave nothing to rebalance a
    # straggler against). Kept configurable so the claim stays measurable.
    pricing_chunksize: int = 1
    # Experimental restricted pricing: search only bootstrap_roots promising starts.
    # Its reduced costs are achievable scores, never global bounds. Full pricing
    # runs every N rounds, on cheap stagnation, and on the last allowed round.
    cheap_pricing: bool = False
    exact_pricing_interval: int = 5
    # How many ROOTS the pricing BOOTSTRAP searches before the real search, in descending order
    # of `PreparedVariants.score`; 0 disables. A root is one `(departure_step, origin lane)`
    # pair. Ranked rather than truncated to a departure prefix, which would miss an optimum that
    # departs late. It exists because the cutoff pricing enters with is structurally ZERO, not
    # merely weak: every column pricing can reach for free is already in the master's pool, LP
    # optimality forces those rc <= 0, and complementary slackness pins the basic one at 0, so
    # the only route to a positive cutoff is to SEARCH for one. The bootstrap and the greedy are
    # SUBSTITUTES (both supply a `known_column`); with the greedy off this is the only cutoff
    # source. Optimality-safe -- pruning against a certified achievable score discards nothing
    # strictly better -- but under dominance a tighter cutoff can return a different
    # equally-optimal column, so treat it as answer-affecting and re-baseline parity.
    bootstrap_roots: int = 1
    # WHAT the bootstrap sorts roots on. "score" is `PreparedVariants.score` (cost-so-far, g);
    # "bound" is `completion_can_compete`'s `hop_rc_bound` at the root's minimum feasible hop
    # count (g + h, already computed by the root gate, so free to read). "bound" is what makes
    # `bootstrap_roots=1` viable: `score` carries one live bit ("depart earlier") and cannot
    # tell a short remaining route from a long one, where g + h can. Inert on single-lane
    # flights (identical ordering), decisive on multi-lane ones. Ordering only -- it cannot
    # prune, because the bootstrap returns an incumbent and the main search still fans over
    # every root.
    bootstrap_ranking: str = "bound"
    # A* supplies a quick candidate; restricted DP still refines it before full pricing.
    bootstrap_method: str = "astar"
    bootstrap_max_labels: int = 20000
    # Additional certified surviving sinks, not an exhaustive k-best route search.
    columns_per_flight: int = 1

    # Append fields: frozen-slot captures pickle values in field order.
    # GPU pricing runs in the solver process; worker settings remain CPU-only.
    pricing_device: str = "cpu"
    pricing_gpu_backend: str | None = None
    pricing_cpu_recompute: bool = True
    pricing_gpu_batch_size: int = 1
    pricing_gpu_max_labels: int = 250_000
    pricing_gpu_chunk_size: int = 2048
    pricing_gpu_endpoint_bounds: bool = True
    pricing_gpu_endpoint_max_rows: int = 64
    pricing_gpu_endpoint_cache_bytes: int = 1_048_576
    pricing_gpu_endpoint_cache_work: int = 1_000_000
    pricing_gpu_integer_bounds: bool = False
    pricing_gpu_integer_audit: bool = False
    pricing_gpu_approach_bounds: bool = False
    pricing_gpu_prepare_workers: int = 0
    pricing_gpu_prepare_batch_size: int = 8
    pricing_gpu_prepare_max_bytes: int = 128 * 1024 * 1024
    pricing_gpu_prepare_cache_bytes: int = 128 * 1024 * 1024
    # Diagnostic GPU mode: retain construction/scoring, but no pricing certificate.
    pricing_gpu_validate_routes: bool = True
    # False keeps only the per-round IP step's eager row materialization and skips the
    # search. The rows are the step's only change to later master LPs (the search adds no
    # columns), but the search's better incumbent also steers pricing (flight order and the
    # known-route check), so the trajectory can differ. Trades per-round incumbent
    # improvement (none until the final IP) for the search time.
    # `iteration_ip_time_limit_s > 0` then only switches the step on.
    iteration_ip_search: bool = True
    # CPU worker pool only: a worker that runs out of its own flights takes the last
    # unsent flight of the busiest worker, which then belongs to it for the rest of the
    # solve (see `pricing_pool._Dispatch`). Answer-neutral -- results never depend on
    # which worker prices a flight -- but ownership then depends on timing.
    pricing_work_stealing: bool = False
    # Gurobi only. After each complete master LP, re-solve its dual for the optimal duals
    # with the smallest total capacity price (flight duals absorb the rest) and price
    # against those; a round whose re-solve fails keeps the LP's own duals (see
    # `GurobiBackend.select_min_price_duals`). Answer-affecting: it changes which columns
    # pricing finds, never the validity of the bound. Off by default: on the 1,537-flight
    # cohort it cut pricing 33% but its sparser pool's final IP cost 4% more (HISTORY.md).
    min_price_duals: bool = False
    # Gurobi only; excludes `min_price_duals`. After each complete master LP, price against
    # the optimal duals whose capacity prices have the smallest Euclidean norm (the
    # minimum-norm multiplier of Su et al., Mathematics 14(6):931, 2026; see
    # `GurobiBackend.select_min_norm_duals`). Same fallback, answer-affecting and bound rules
    # as `min_price_duals`. DP supports both rules. Zeta supports minimum-norm selection.
    # None (default) = on for Zeta when the resolved master backend is Gurobi (unless
    # `min_price_duals` is set), off for DP and non-Gurobi backends.
    # When available, result.real_dual_lp holds the final pool's LP with its own duals.
    min_norm_duals: bool | None = None
    # Price against the round's duals plus a tiny nudge on every row the master LP uses,
    # proportional to its load / capacity (`solver._emptiest_airspace_duals`). Rows below
    # capacity are always unpriced, so real prices cannot tell an empty cell from a 90%-used
    # one; the nudge makes pricing return, among routes whose real prices tie, the one
    # through the least LP traffic. The nudged duals are still a valid dual, so the bound
    # holds. Answer-affecting. None (default) = on for CPU pricing, off for GPU pricing,
    # where it is unmeasured: on the 1,537-flight cohort it cut a solve from 14 to 5
    # rounds and 595 s to 465 s for a final IP 0.02% costlier (HISTORY.md).
    emptiest_airspace_tiebreak: bool | None = None

    # Opt-in CPU initialization on the persistent pricing owners. Serial/GPU unchanged.
    worker_seed_routes: bool = False
    # Base routes for initialization only; pricing retains its full original domain.
    # A* is serial, forbids airborne holds, and uses nominal fallback for missing imports.
    initial_routes: str = "nominal"

    # Opt-in route-domain restriction: every interior cruise waypoint must deflect strictly
    # less than 90 degrees (exact positive axial dot product; on the six-neighbour lattice,
    # straight or +-60 degrees). The first cruise hop, climb/descent and terminal lanes stay
    # free. CPU DP only; it changes the priced route set, so certificates cover this domain.
    turn_below_90: bool = False

    # Zeta pricing pool only: resident bytes each worker may charge to cached flight graphs
    # before it releases the least recently priced ones (rebuilt cold on next use, which
    # prices identically). None keeps every graph; 0 keeps none beyond the current sweep.
    zeta_worker_cache_bytes: int | None = None
    # Zeta pricing only: bytes one search may spend on stored labels. The solve caps every
    # search's ZetaOptions.max_labels at this budget divided by the measured per-label peak
    # (zeta_pool.SEARCH_BYTES_PER_LABEL); a capped search returns a valid but incomplete
    # bound. None leaves the caller's caps; size it with zeta_pool.search_memory_bytes.
    zeta_search_memory_bytes: int | None = None
    # Early-return Zeta pricing may stop with this much potential reduced-cost gain.
    # The outstanding bound is reported in full; zero requests the original epsilon.
    zeta_pricing_gain_stop: float = 1e-3
    # Minimum pricing rounds executed before `lp_gap` early stopping takes effect
    # (exact convergence with zero improving columns still terminates immediately).
    min_iterations: int = 1
    # Zeta pricing pool work-stealing override. None (default) enables affinity-first
    # tail work-stealing in solve_zeta while inheriting pricing_work_stealing when
    # ZetaPricingPool is constructed directly.
    zeta_work_stealing: bool | None = None
    # Zeta pricing pool async heap-settle override. None (default) overlaps worker
    # GC settlement with parent LP solving in solve_zeta while staying synchronous
    # when ZetaPricingPool is constructed directly.
    zeta_async_settle: bool | None = None
    # Half-width H >= 0 of departure-step micro-ladder shifts synthesized around
    # each newly priced improving spatial route (0 disables).
    zeta_detour_ladder_steps: int = 3
    # Retain only shifted rungs whose reduced cost exceeds epsilon under current duals.
    zeta_detour_ladder_improving_only: bool = False
    # Maximum interior 2D hex-cell Jaccard overlap between distinct spatial routes
    # returned in one flight's pricing call when `columns_per_flight > 1`.
    zeta_spatial_overlap_max: float = 0.65
    # Maximum extra search expansions after the first improving route when extracting
    # multiple spatially distinct routes under `early_return=True` (or after optimality
    # under `early_return=False`).
    zeta_multi_route_expansions: int = 256
    # Pre-IP LP rounding algorithm ("legacy" or "bc").
    zeta_rounding_mode: str = "bc"
    # Optional Round-1 gain_stop threshold decaying by `zeta_pricing_gain_stop_decay`
    # per round down to `zeta_pricing_gain_stop` when `zeta_pricing_gain_stop > 0`.
    # None keeps constant `zeta_pricing_gain_stop`.
    zeta_pricing_gain_stop_init: float | None = 1.0
    # Per-round multiplicative decay factor in (0, 1] for `zeta_pricing_gain_stop_init`.
    zeta_pricing_gain_stop_decay: float = 0.25
    # Zeta multi-route pricing override: spatially distinct improving columns collected
    # per flight. None (default) enables 3 columns per flight in solve_zeta (unless
    # `columns_per_flight != 1` was explicitly set) while leaving `columns_per_flight = 1`
    # untouched for DP/GPU solvers and direct `price_zeta` unit calls.
    zeta_columns_per_flight: int | None = None
    # Replan conflicting seed routes in parallel before column generation.
    zeta_parallel_init: bool = True
    # Supplement dual pricing with best responses ("br"), hotspot detours ("hs"), or "off".
    zeta_obstacle_mode: str = "br"
    # Restrict best responses to holders of overloaded tentative rows; False keeps broad selection.
    zeta_br_conflicts_only: bool = False
    # Pipeline per-flight best responses onto the dual-pricing worker visit.
    zeta_br_overlap: bool = True
    # Send one compressed, pre-indexed reservation snapshot per worker sweep.
    zeta_compact_obstacles: bool = True
    # Zeta dual pricing policy: "lp" (default RMP-LP duals), "day_raghavan"
    # (per-round warm-started RMP MIP + reference="zero" Day-Raghavan CCG + Separation-LP duals),
    # or "dr_spatial" (dual-free Day-Raghavan dissatisfied-flight obstacle filter).
    zeta_pricing_mode: str = "lp"
    # Per-round warm-started RMP MIP solve budget (seconds) in Day-Raghavan pricing modes.
    zeta_dr_ip_time_limit_s: float = 5.0
    # Per-round Day-Raghavan CCG wall-clock budget (seconds) in Day-Raghavan pricing modes.
    zeta_dr_time_limit_s: float = 10.0
    # Per-round Day-Raghavan CCG iteration cap in Day-Raghavan pricing modes.
    zeta_dr_max_iters: int = 25
    # Persist separated Day-Raghavan coalition cuts across CG rounds (O(|movers|) re-lifting).
    zeta_dr_persist_cuts: bool = True
    # Inner-loop Day-Raghavan reference rule ("zero", "lp_vcg", or "vcg").
    zeta_dr_reference: str = "zero"
    # Per-round integer schedule solver in Day-Raghavan pricing modes:
    # "mip" (default single-objective warm-started MIP), "bc" (dual-free bc_round_heuristic),
    # "bc_final_lex" (bc_round_heuristic per CG round + two-phase lexicographic final IP),
    # "lex_mip" (two-phase lexicographic max-served then min-cost MIP),
    # "bc_lex_mip" (bc_round_heuristic warm-start followed by two-phase lexicographic MIP), or
    # "boolean_ls" (cardinality-CDCL Boolean search + CSR tabu local search).
    zeta_dr_ip_mode: str = "mip"
    # Final integer optimization mode on the restricted column pool:
    # "ip" runs the MIP solver, "boolean_ls" runs CDCL Boolean search + CSR tabu LS
    # without invoking the IP solver, "boolean_ip" seeds IP with CDCL full-service start,
    # "boolean_lex_ip" runs CDCL + CSR tabu LS then eager sparse-pinned lexicographic MIP,
    # and "boolean_lex_lazy_ip" runs CDCL + CSR tabu LS then active-row seeded cbLazy
    # sparse-pinned lexicographic MIP without materializing all bindable rows on master.
    zeta_final_mode: str = "ip"
    # Total time budget (s) for CDCL + tabu local search when zeta_final_mode != "ip".
    zeta_local_search_time_limit_s: float = 60.0
    # Optional post-solve Day-Raghavan core settlement pass on the final schedule:
    # "off" (default), "zero", "lp_vcg", or "vcg".
    zeta_post_dr_reference: str = "off"
    # Wall-clock budget (s) for post-solve Day-Raghavan core settlement when enabled.
    zeta_post_dr_time_limit_s: float = 120.0
    # Schedule policy during post-solve Day-Raghavan settlement ("keep" or "upgrade").
    zeta_post_dr_on_better_schedule: str = "upgrade"

    def __setstate__(self, state: list[object]) -> None:
        """Restore positional slot state; fields appended after archiving take defaults.

        Slotted dataclasses pickle values by position, so a parameter object archived
        before an appended field (for example ``turn_below_90``) would otherwise leave
        that slot unset rather than at its backward-compatible default.
        """
        names = fields(self)
        if len(state) > len(names):
            raise ValueError("ColGenParams pickle state has more values than fields")
        for item, value in zip(names, state):
            object.__setattr__(self, item.name, value)
        for item in names[len(state):]:
            object.__setattr__(self, item.name, item.default)

    @property
    def effective_emptiest_airspace_tiebreak(self) -> bool:
        """Whether pricing nudges prices toward empty airspace; None follows the device."""
        if self.emptiest_airspace_tiebreak is None:
            return self.pricing_device == "cpu"
        return self.emptiest_airspace_tiebreak

    @property
    def effective_ip_reserve_s(self) -> float:
        return (min(5.0, 0.05 * self.time_limit_s) if self.ip_reserve_s is None
                else self.ip_reserve_s)

    def __post_init__(self) -> None:
        """Normalize and validate every field after construction, raising on bad input.

        Parameters
        ------------
        - none: reads the frozen dataclass fields and rewrites them in place.

        Return
        --------
        - output (None): coerces fields via ``object.__setattr__``; raises ``TypeError`` on a
          wrong-typed field or ``ValueError`` on an out-of-range one.
        """
        if not isinstance(self.initial_routes, str):
            raise TypeError("initial_routes must be a string")
        if self.initial_routes not in {"nominal", "astar"}:
            raise ValueError("initial_routes must be 'nominal' or 'astar'")
        if self.initial_routes == "astar" and (
            self.warm_start_planner is not None or not self.seed_nominal_routes
            or self.provided_seed_ladder_steps != 0
        ):
            raise ValueError(
                "initial_routes='astar' supplies its own bases, nominal fallbacks and later "
                "ladder; cannot combine with warm_start_planner, seed_nominal_routes=False "
                "or provided_seed_ladder_steps"
            )
        if self.bootstrap_method not in {"astar", "dp"}:
            raise ValueError("bootstrap_method must be 'astar' or 'dp'")
        for name in ("bootstrap_max_labels", "columns_per_flight"):
            value = getattr(self, name)
            if isinstance(value, bool):
                raise TypeError(f"{name} must be an integer")
            value = operator.index(value)
            if value < 1:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, value)
        if not isinstance(self.pricing_device, str):
            raise TypeError("pricing_device must be a string")
        if self.pricing_device not in {"cpu", "gpu"}:
            raise ValueError("pricing_device must be 'cpu' or 'gpu'")
        if self.pricing_gpu_backend is not None and not isinstance(self.pricing_gpu_backend, str):
            raise TypeError("pricing_gpu_backend must be a string or None")
        if ((self.pricing_device == "cpu" and self.pricing_gpu_backend is not None)
                or (self.pricing_device == "gpu" and self.pricing_gpu_backend not in {"metal", "cuda"})):
            raise ValueError("Select pricing_gpu_backend='metal' or 'cuda' exactly for GPU pricing")
        for name, lower, upper in (
            ("pricing_gpu_prepare_workers", 0, 64), ("pricing_gpu_prepare_batch_size", 1, 1024),
            ("pricing_gpu_prepare_max_bytes", 4096, 2**31 - 1),
            ("pricing_gpu_prepare_cache_bytes", 0, 2**31 - 1),
        ):
            if type(getattr(self, name)) is not int or not lower <= getattr(self, name) <= upper:
                raise ValueError(f"{name} must be an integer between {lower} and {upper}")
        if self.pricing_gpu_prepare_workers and (
            self.pricing_device != "gpu"
            or self.pricing_gpu_prepare_batch_size < self.pricing_gpu_batch_size
        ):
            raise ValueError("GPU preparation workers require GPU pricing and a group >= GPU batch")
        if not isinstance(self.pricing_cpu_recompute, bool):
            raise TypeError("pricing_cpu_recompute must be a boolean")
        if not isinstance(self.pricing_gpu_validate_routes, bool):
            raise TypeError("pricing_gpu_validate_routes must be a boolean")
        if not self.pricing_gpu_validate_routes and self.pricing_device != "gpu":
            raise ValueError("Disabling route validation requires GPU pricing")
        if (not isinstance(self.pricing_gpu_integer_bounds, bool)
                or not isinstance(self.pricing_gpu_integer_audit, bool)):
            raise TypeError("pricing_gpu_integer_bounds/audit must be boolean")
        if self.pricing_gpu_integer_bounds and (self.pricing_device != "gpu" or not self.pricing_cpu_recompute):
            raise ValueError("Integer bounds require GPU pricing with canonical checks")
        if self.pricing_gpu_integer_audit and not self.pricing_gpu_integer_bounds:
            raise ValueError("Integer audit requires integer bounds")
        if not isinstance(self.pricing_gpu_approach_bounds, bool):
            raise TypeError("pricing_gpu_approach_bounds must be boolean")
        if self.pricing_gpu_approach_bounds and (self.pricing_device != "gpu" or not self.pricing_cpu_recompute):
            raise ValueError("Approach bounds require GPU pricing with canonical checks")
        if not isinstance(self.pricing_gpu_endpoint_bounds, bool):
            raise TypeError("pricing_gpu_endpoint_bounds must be a boolean")
        for name in ("pricing_gpu_endpoint_max_rows", "pricing_gpu_endpoint_cache_bytes",
                     "pricing_gpu_endpoint_cache_work"):
            value = getattr(self, name)
            if type(value) is not int or not 0 <= value < 2**31:
                raise ValueError(f"{name} must be a nonnegative integer below 2**31")
        if self.pricing_gpu_endpoint_max_rows > 64:
            raise ValueError("pricing_gpu_endpoint_max_rows must be at most 64")
        for name in ("pricing_gpu_batch_size", "pricing_gpu_max_labels", "pricing_gpu_chunk_size"):
            value = getattr(self, name)
            if isinstance(value, bool):
                raise TypeError(f"{name} must be an integer")
            try:
                value = operator.index(value)
            except TypeError as exc:
                raise TypeError(f"{name} must be an integer") from exc
            if value < 1:
                raise ValueError(f"{name} must be positive")
            if name != "pricing_gpu_batch_size" and value >= 2**27:
                raise ValueError(f"{name} must be below 2**27")
            object.__setattr__(self, name, value)
        if self.pricing_device == "gpu":
            if self.columns_per_flight != 1:
                raise ValueError("GPU pricing currently requires columns_per_flight=1")
            if self.cheap_pricing:
                raise ValueError("GPU pricing does not support cheap_pricing")
            if self.turn_below_90:
                raise ValueError("GPU pricing does not support turn_below_90")
        if isinstance(self.max_air_overrun_hops, bool):
            raise TypeError("max_air_overrun_hops must be an integer")
        try:
            overrun = operator.index(self.max_air_overrun_hops)
        except TypeError as exc:
            raise TypeError("max_air_overrun_hops must be an integer") from exc
        if overrun < 0:
            raise ValueError("max_air_overrun_hops must be non-negative")
        object.__setattr__(self, "max_air_overrun_hops", overrun)

        # Zero would make every IP a no-op that silently returns the rounding incumbent -- a
        # legitimate thing to want, but not one to reach by accident, so it must be a positive
        # number asked for explicitly.
        try:
            ip_limit = float(self.ip_time_limit_s)
        except (TypeError, ValueError) as exc:
            raise TypeError("ip_time_limit_s must be a number") from exc
        if not math.isfinite(ip_limit) or ip_limit <= 0.0:
            raise ValueError(
                f"ip_time_limit_s must be finite and positive, got {self.ip_time_limit_s!r}"
            )
        object.__setattr__(self, "ip_time_limit_s", ip_limit)

        for name in ("iteration_ip_eager", "iteration_ip_search", "cheap_pricing",
                     "seed_nominal_routes", "pricing_work_stealing", "min_price_duals",
                     "worker_seed_routes", "turn_below_90"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean")
        if self.min_norm_duals is not None and not isinstance(self.min_norm_duals, bool):
            raise TypeError("min_norm_duals must be a boolean or None")
        for opt_bool in ("zeta_work_stealing", "zeta_async_settle"):
            val = getattr(self, opt_bool)
            if val is not None and not isinstance(val, bool):
                raise TypeError(f"{opt_bool} must be a boolean or None")
        budget = self.zeta_worker_cache_bytes
        if budget is not None and (isinstance(budget, bool) or not isinstance(budget, int)
                                   or budget < 0):
            raise ValueError("zeta_worker_cache_bytes must be None or a non-negative integer")
        budget = self.zeta_search_memory_bytes
        if budget is not None and (isinstance(budget, bool) or not isinstance(budget, int)
                                   or budget <= 0):
            raise ValueError("zeta_search_memory_bytes must be None or a positive integer")
        if self.emptiest_airspace_tiebreak is not None and not isinstance(
                self.emptiest_airspace_tiebreak, bool):
            raise TypeError("emptiest_airspace_tiebreak must be a boolean or None")
        if self.min_price_duals and self.min_norm_duals:
            raise ValueError("min_price_duals and min_norm_duals select duals differently; "
                             "turn one of them off")
        if not self.iteration_ip_search and not self.iteration_ip_eager:
            raise ValueError(
                "iteration_ip_search=False requires iteration_ip_eager=True; "
                "otherwise the per-round step does nothing"
            )
        if isinstance(self.warm_start_max_shift_steps, bool):
            raise TypeError("warm_start_max_shift_steps must be an integer")
        try:
            warm_shift = operator.index(self.warm_start_max_shift_steps)
        except TypeError as exc:
            raise TypeError("warm_start_max_shift_steps must be an integer") from exc
        if warm_shift < 0:
            raise ValueError("warm_start_max_shift_steps must be non-negative")
        object.__setattr__(self, "warm_start_max_shift_steps", warm_shift)
        if isinstance(self.provided_seed_ladder_steps, bool):
            raise TypeError("provided_seed_ladder_steps must be an integer")
        try:
            provided_steps = operator.index(self.provided_seed_ladder_steps)
        except TypeError as exc:
            raise TypeError("provided_seed_ladder_steps must be an integer") from exc
        if provided_steps < 0:
            raise ValueError("provided_seed_ladder_steps must be non-negative")
        object.__setattr__(self, "provided_seed_ladder_steps", provided_steps)
        interval = self.exact_pricing_interval
        if isinstance(interval, bool):
            raise TypeError("exact_pricing_interval must be an integer")
        interval = operator.index(interval)
        if interval < 1:
            raise ValueError("exact_pricing_interval must be positive")
        object.__setattr__(self, "exact_pricing_interval", interval)

        iteration_ip_limit = float(self.iteration_ip_time_limit_s)
        if not math.isfinite(iteration_ip_limit) or iteration_ip_limit < 0.0:
            raise ValueError("iteration_ip_time_limit_s must be finite and non-negative")
        object.__setattr__(self, "iteration_ip_time_limit_s", iteration_ip_limit)

        # None is "no ceiling", distinct from 0 ("never materialize eagerly", a way to pin the
        # old lazy separation loop for an A/B). Both are reachable, so reject only negatives and
        # non-integers.
        if self.max_eager_ip_rows is not None:
            if isinstance(self.max_eager_ip_rows, bool):
                raise TypeError("max_eager_ip_rows must be an integer or None")
            try:
                max_eager = operator.index(self.max_eager_ip_rows)
            except TypeError as exc:
                raise TypeError("max_eager_ip_rows must be an integer or None") from exc
            if max_eager < 0:
                raise ValueError(
                    f"max_eager_ip_rows must be non-negative, got {self.max_eager_ip_rows!r}"
                )
            object.__setattr__(self, "max_eager_ip_rows", max_eager)

        if not isinstance(self.solver, str):
            raise TypeError("solver must be a string")
        solver = self.solver.lower()
        if solver not in {"auto", "gurobi", "highs"}:
            raise ValueError("solver must be one of 'auto', 'gurobi', or 'highs'")
        object.__setattr__(self, "solver", solver)

        if not isinstance(self.objective, str):
            raise TypeError("objective must be a string")
        if self.objective not in {"total_delay", "total_cost"}:
            raise ValueError("objective must be 'total_delay' or 'total_cost'")
        if not isinstance(self.gap_metric, str):
            raise TypeError("gap_metric must be a string")
        if self.gap_metric not in {"revenue", "cost"}:
            raise ValueError("gap_metric must be 'revenue' or 'cost'")
        # Validated against a whitelist rather than resolved lazily: an unknown name would
        # otherwise surface as a silent no-op warm start, and "colgen ran unseeded" is
        # indistinguishable in the output from "colgen was seeded and it did not help".
        if self.warm_start_planner is not None:
            if not isinstance(self.warm_start_planner, str):
                raise TypeError("warm_start_planner must be a string or None")
            if self.warm_start_planner not in WARM_START_PLANNERS:
                raise ValueError(
                    f"warm_start_planner must be None or one of "
                    f"{sorted(WARM_START_PLANNERS)}, got {self.warm_start_planner!r}"
                )

        if isinstance(self.seed_ladder_steps, bool):
            raise TypeError("seed_ladder_steps must be an integer")
        try:
            ladder = operator.index(self.seed_ladder_steps)
        except TypeError as exc:
            raise TypeError("seed_ladder_steps must be an integer") from exc
        if ladder < 0:
            raise ValueError("seed_ladder_steps must be non-negative")
        object.__setattr__(self, "seed_ladder_steps", ladder)

        if isinstance(self.n_pricing_workers, bool):
            raise TypeError("n_pricing_workers must be an integer")
        try:
            workers = operator.index(self.n_pricing_workers)
        except TypeError as exc:
            raise TypeError("n_pricing_workers must be an integer") from exc
        if workers < 0:
            raise ValueError("n_pricing_workers must be non-negative")
        # An upper bound, because the failure past it is not an error message: each worker
        # rebuilds every graph and carries its own label pool (~1.5 GB on density), so an
        # over-large count from a config file OOMs the host rather than running slowly. Scales
        # with allocated Slurm / worker nodes when running multi-node pricing.
        nodes = allocated_node_count() if workers > 0 else 1
        cores = os.cpu_count() or 1
        ceiling = 4 * cores * nodes
        if workers > ceiling:
            scope = f"this host's {cores}" if nodes == 1 else f"{nodes} hosts' {cores}"
            raise ValueError(
                f"n_pricing_workers={workers} exceeds {ceiling} (4x {scope} "
                "cores); each worker holds its own label pool"
            )
        object.__setattr__(self, "n_pricing_workers", workers)

        if isinstance(self.pricing_chunksize, bool):
            raise TypeError("pricing_chunksize must be an integer")
        try:
            chunksize = operator.index(self.pricing_chunksize)
        except TypeError as exc:
            raise TypeError("pricing_chunksize must be an integer") from exc
        if chunksize < 1:
            raise ValueError("pricing_chunksize must be positive")
        object.__setattr__(self, "pricing_chunksize", chunksize)

        if isinstance(self.lns_destroy_flights, bool):
            raise TypeError("lns_destroy_flights must be an integer")
        try:
            destroy = operator.index(self.lns_destroy_flights)
        except TypeError as exc:
            raise TypeError("lns_destroy_flights must be an integer") from exc
        if destroy < 0:
            raise ValueError("lns_destroy_flights must be non-negative")
        object.__setattr__(self, "lns_destroy_flights", destroy)
        joint_budget = float(self.lns_joint_time_limit_s)
        if not math.isfinite(joint_budget) or joint_budget < 0:
            raise ValueError("lns_joint_time_limit_s must be finite and non-negative")
        object.__setattr__(self, "lns_joint_time_limit_s", joint_budget)

        if isinstance(self.bootstrap_roots, bool):
            raise TypeError("bootstrap_roots must be an integer")
        try:
            bootstrap = operator.index(self.bootstrap_roots)
        except TypeError as exc:
            raise TypeError("bootstrap_roots must be an integer") from exc
        if not isinstance(self.bootstrap_ranking, str):
            raise TypeError("bootstrap_ranking must be a string")
        _ranking = self.bootstrap_ranking.lower()
        if _ranking not in {"score", "bound"}:
            raise ValueError("bootstrap_ranking must be 'score' or 'bound'")
        object.__setattr__(self, "bootstrap_ranking", _ranking)

        if bootstrap < 0:
            raise ValueError("bootstrap_roots must be non-negative")
        object.__setattr__(self, "bootstrap_roots", bootstrap)

        if isinstance(self.greedy_budget_s_per_flight, bool):
            raise TypeError("greedy_budget_s_per_flight must be a real number")
        try:
            per_flight = float(self.greedy_budget_s_per_flight)
        except (TypeError, ValueError) as exc:
            raise TypeError("greedy_budget_s_per_flight must be a real number") from exc
        if not math.isfinite(per_flight) or per_flight < 0.0:
            raise ValueError("greedy_budget_s_per_flight must be finite and non-negative")
        object.__setattr__(self, "greedy_budget_s_per_flight", per_flight)

        for name in ("min_iterations", "max_iterations", "n_heuristic_tries"):
            value = getattr(self, name)
            if isinstance(value, bool):
                raise TypeError(f"{name} must be an integer")
            try:
                normalized = operator.index(value)
            except TypeError as exc:
                raise TypeError(f"{name} must be an integer") from exc
            if normalized < 1:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, normalized)
        if self.min_iterations > self.max_iterations:
            raise ValueError("min_iterations cannot exceed max_iterations")

        for name in ("time_limit_s", "lp_gap", "ip_gap", "M", "epsilon", "zeta_pricing_gain_stop"):
            value = getattr(self, name)
            if isinstance(value, bool):
                raise TypeError(f"{name} must be a real number")
            try:
                normalized = float(value)
            except (TypeError, ValueError) as exc:
                raise TypeError(f"{name} must be a real number") from exc
            if not math.isfinite(normalized):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, normalized)

        if self.time_limit_s <= 0.0:
            raise ValueError("time_limit_s must be positive")
        if self.ip_reserve_s is not None:
            if isinstance(self.ip_reserve_s, bool):
                raise TypeError("ip_reserve_s must be a real number or None")
            try:
                reserve = float(self.ip_reserve_s)
            except (TypeError, ValueError) as exc:
                raise TypeError("ip_reserve_s must be a real number or None") from exc
            if not math.isfinite(reserve) or not 0 <= reserve < self.time_limit_s:
                raise ValueError("ip_reserve_s must be finite and in [0, time_limit_s)")
            object.__setattr__(self, "ip_reserve_s", reserve)
        if not 0.0 <= self.lp_gap < 1.0:
            raise ValueError("lp_gap must be in [0, 1)")
        if not 0.0 <= self.ip_gap < 1.0:
            raise ValueError("ip_gap must be in [0, 1)")
        if self.M <= 0.0:
            raise ValueError("M must be positive")
        if self.zeta_pricing_gain_stop < 0.0:
            raise ValueError("zeta_pricing_gain_stop must be nonnegative")
        if not 0.0 <= self.epsilon < 0.5:
            raise ValueError("epsilon must be in [0, 0.5)")
        if not isinstance(self.zeta_detour_ladder_improving_only, bool):
            raise TypeError("zeta_detour_ladder_improving_only must be a boolean")
        for name in ("zeta_detour_ladder_steps", "zeta_multi_route_expansions"):
            value = getattr(self, name)
            if isinstance(value, bool):
                raise TypeError(f"{name} must be an integer")
            try:
                normalized_int = operator.index(value)
            except TypeError as exc:
                raise TypeError(f"{name} must be an integer") from exc
            if normalized_int < 0:
                raise ValueError(f"{name} must be non-negative")
            object.__setattr__(self, name, normalized_int)
        for name in ("zeta_spatial_overlap_max", "zeta_pricing_gain_stop_decay"):
            value = getattr(self, name)
            if isinstance(value, bool):
                raise TypeError(f"{name} must be a real number")
            try:
                normalized_flt = float(value)
            except (TypeError, ValueError) as exc:
                raise TypeError(f"{name} must be a real number") from exc
            if not math.isfinite(normalized_flt) or not (0.0 < normalized_flt <= 1.0):
                raise ValueError(f"{name} must be finite and in (0, 1]")
            object.__setattr__(self, name, normalized_flt)
        if not isinstance(self.zeta_rounding_mode, str):
            raise TypeError("zeta_rounding_mode must be a string")
        rounding_mode = self.zeta_rounding_mode.lower()
        if rounding_mode not in {"legacy", "bc"}:
            raise ValueError("zeta_rounding_mode must be 'legacy' or 'bc'")
        object.__setattr__(self, "zeta_rounding_mode", rounding_mode)
        if self.zeta_pricing_gain_stop_init is not None:
            if isinstance(self.zeta_pricing_gain_stop_init, bool):
                raise TypeError("zeta_pricing_gain_stop_init must be a real number or None")
            try:
                gain_init = float(self.zeta_pricing_gain_stop_init)
            except (TypeError, ValueError) as exc:
                raise TypeError("zeta_pricing_gain_stop_init must be a real number or None") from exc
            if not math.isfinite(gain_init) or gain_init < 0.0:
                raise ValueError("zeta_pricing_gain_stop_init must be finite and non-negative")
            object.__setattr__(self, "zeta_pricing_gain_stop_init", gain_init)
        if self.zeta_columns_per_flight is not None:
            if isinstance(self.zeta_columns_per_flight, bool):
                raise TypeError("zeta_columns_per_flight must be an integer or None")
            try:
                z_cols = operator.index(self.zeta_columns_per_flight)
            except TypeError as exc:
                raise TypeError("zeta_columns_per_flight must be an integer or None") from exc
            if z_cols < 1:
                raise ValueError("zeta_columns_per_flight must be positive")
            object.__setattr__(self, "zeta_columns_per_flight", z_cols)
        if not isinstance(self.zeta_parallel_init, bool):
            raise TypeError("zeta_parallel_init must be a boolean")
        if not isinstance(self.zeta_obstacle_mode, str):
            raise TypeError("zeta_obstacle_mode must be a string")
        obstacle_mode = self.zeta_obstacle_mode.lower()
        if obstacle_mode not in {"off", "br", "hs"}:
            raise ValueError("zeta_obstacle_mode must be 'off', 'br', or 'hs'")
        object.__setattr__(self, "zeta_obstacle_mode", obstacle_mode)
        for name in ("zeta_br_conflicts_only", "zeta_br_overlap", "zeta_compact_obstacles"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean")
        if not isinstance(self.zeta_pricing_mode, str):
            raise TypeError("zeta_pricing_mode must be a string")
        pricing_mode = self.zeta_pricing_mode.lower()
        if pricing_mode not in {"lp", "day_raghavan", "dr_spatial"}:
            raise ValueError("zeta_pricing_mode must be 'lp', 'day_raghavan', or 'dr_spatial'")
        object.__setattr__(self, "zeta_pricing_mode", pricing_mode)
        for name in ("zeta_dr_ip_time_limit_s", "zeta_dr_time_limit_s"):
            value = getattr(self, name)
            if isinstance(value, bool):
                raise TypeError(f"{name} must be a real number")
            try:
                normalized_dr = float(value)
            except (TypeError, ValueError) as exc:
                raise TypeError(f"{name} must be a real number") from exc
            if not math.isfinite(normalized_dr) or normalized_dr <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, normalized_dr)
        if isinstance(self.zeta_dr_max_iters, bool):
            raise TypeError("zeta_dr_max_iters must be an integer")
        try:
            dr_iters = operator.index(self.zeta_dr_max_iters)
        except TypeError as exc:
            raise TypeError("zeta_dr_max_iters must be an integer") from exc
        if dr_iters < 0:
            raise ValueError("zeta_dr_max_iters must be non-negative")
        object.__setattr__(self, "zeta_dr_max_iters", dr_iters)
        if not isinstance(self.zeta_dr_persist_cuts, bool):
            raise TypeError("zeta_dr_persist_cuts must be a boolean")
        if not isinstance(self.zeta_dr_reference, str):
            raise TypeError("zeta_dr_reference must be a string")
        dr_ref = self.zeta_dr_reference.lower()
        if dr_ref not in {"zero", "lp_vcg", "vcg"}:
            raise ValueError("zeta_dr_reference must be 'zero', 'lp_vcg', or 'vcg'")
        object.__setattr__(self, "zeta_dr_reference", dr_ref)
        if not isinstance(self.zeta_dr_ip_mode, str):
            raise TypeError("zeta_dr_ip_mode must be a string")
        dr_ip_mode = self.zeta_dr_ip_mode.lower()
        if dr_ip_mode not in {"mip", "bc", "bc_final_lex", "lex_mip", "bc_lex_mip", "boolean_ls"}:
            raise ValueError(
                "zeta_dr_ip_mode must be 'mip', 'bc', 'bc_final_lex', 'lex_mip', "
                "'bc_lex_mip', or 'boolean_ls'"
            )
        object.__setattr__(self, "zeta_dr_ip_mode", dr_ip_mode)
        if not isinstance(self.zeta_final_mode, str):
            raise TypeError("zeta_final_mode must be a string")
        final_mode = self.zeta_final_mode.strip().lower()
        if final_mode not in {
            "ip",
            "boolean_ls",
            "boolean_ip",
            "boolean_lex_ip",
            "boolean_lex_lazy_ip",
        }:
            raise ValueError(
                "zeta_final_mode must be 'ip', 'boolean_ls', 'boolean_ip', "
                "'boolean_lex_ip', or 'boolean_lex_lazy_ip'"
            )
        object.__setattr__(self, "zeta_final_mode", final_mode)
        if isinstance(self.zeta_local_search_time_limit_s, bool) or not isinstance(
            self.zeta_local_search_time_limit_s, int | float
        ):
            raise TypeError("zeta_local_search_time_limit_s must be a number")
        if (
            not math.isfinite(self.zeta_local_search_time_limit_s)
            or self.zeta_local_search_time_limit_s < 0.0
        ):
            raise ValueError("zeta_local_search_time_limit_s must be finite and non-negative")
        if not isinstance(self.zeta_post_dr_reference, str):
            raise TypeError("zeta_post_dr_reference must be a string")
        post_dr_ref = self.zeta_post_dr_reference.strip().lower()
        if post_dr_ref not in {"off", "zero", "lp_vcg", "vcg"}:
            raise ValueError("zeta_post_dr_reference must be 'off', 'zero', 'lp_vcg', or 'vcg'")
        object.__setattr__(self, "zeta_post_dr_reference", post_dr_ref)
        if isinstance(self.zeta_post_dr_time_limit_s, bool) or not isinstance(
            self.zeta_post_dr_time_limit_s, int | float
        ):
            raise TypeError("zeta_post_dr_time_limit_s must be a real number")
        post_dr_tl = float(self.zeta_post_dr_time_limit_s)
        if not math.isfinite(post_dr_tl) or post_dr_tl <= 0.0:
            raise ValueError("zeta_post_dr_time_limit_s must be finite and positive")
        object.__setattr__(self, "zeta_post_dr_time_limit_s", post_dr_tl)
        if not isinstance(self.zeta_post_dr_on_better_schedule, str):
            raise TypeError("zeta_post_dr_on_better_schedule must be a string")
        post_dr_obs = self.zeta_post_dr_on_better_schedule.strip().lower()
        if post_dr_obs not in {"keep", "upgrade"}:
            raise ValueError("zeta_post_dr_on_better_schedule must be 'keep' or 'upgrade'")
        object.__setattr__(self, "zeta_post_dr_on_better_schedule", post_dr_obs)
