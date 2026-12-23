# HISTORY

Durable record of mistakes likely to recur between PRs. Format follows the `CONTINUITY.md` rules in `AGENTS.md`.

- 2026-12-22T23:50Z [CODE/TOOL] Two `dr_spatial` pool and warm-up pitfalls:
  (1) `ZetaPricingPool` must track `"obstacle"` sweep durations in a separate `self._obs_cost` map
  (including cold `build_s` measurement on `op == "obstacle"`) and invoke
  `self._rebalance(active_fids=..., obstacle_specs=...)` before obstacle sweeps while leaving
  `self._cost` untouched for dual-pricing `run_sweep`; omitting obstacle rebalancing dropped
  44-worker `dr_spatial` utilization to `18.8%` (`365.7 s -> 99.9 s`, `72.1%` util).
  (2) `experiments/search_warmup.py:warm_case` must clamp
  `min_iterations=min(params.min_iterations, warm_max_iters)` alongside
  `max_iterations=warm_max_iters`, or CLI runs with `--param min_iterations=2` fail in
  `ColGenParams.__post_init__`.
  Files: `freespace_sim/planner/colgen/zeta_pool.py`, `experiments/search_warmup.py`,
  `tests/{test_drift_pricing,test_colgen_full_cohort}.py`.

- 2026-12-22T20:00Z [CODE/TOOL] Two Phase-2 lexicographic / Day-Raghavan settlement pitfalls:
  (1) Lazy-row Phase-2 `NoRel` MIPs must use single-tree `cbLazy` (`LazyConstraints=1`) seeded
  with warm-start rows plus active-column conflict rows (`RestrictedMaster.solve_ip_lazy_lexicographic`),
  not outer separation (`LazyConstraints=0`), because capacity-violating `NoRel` incumbents raise
  Gurobi's internal cutoff and trigger expensive outer presolve restarts.
  (2) On a suboptimal baseline `x_hat` with deficit `Delta_subopt`, raw VCG prices inflate by
  `(|W| - 1) * Delta_subopt` across served flights; keep `on_better_schedule="keep"` so Stage 1a/1b
  sets `eps* = Delta_subopt` and cancels the inflation, or polish first (`boolean_lex_ip` /
  `on_better_schedule="upgrade"`) to settle at `eps* = 0`.
  Files: `freespace_sim/planner/colgen/{master,day_raghavan,boolean_local,zeta_solver}.py`,
  `tests/test_drift_pricing.py`.

- 2026-12-22T02:45Z [CODE/TOOL] Two Day-Raghavan and gap-reporting pitfalls to preserve across PRs:
  (1) `ColGenSolver` must keep its `ip_skipped` gate pinned to `heuristic_gap_cost` even when
  `gap_metric="revenue"`, because revenue-normalized gaps scale as `O(1/(|F|*M))` and prematurely
  skip the final MIP at large `M`; meanwhile, uncertified `solve_zeta` runs
  (`pricing_bound_certified=False`, e.g., `dr_spatial`) must keep `global_cost_lower_bound == 0.0`
  while reporting `math.inf` / `ip_gap_met=False` on relative gap fields.
  (2) Dual-free `dr_spatial` obstacle views must re-forbid baseline route rows contested by
  Day-Raghavan blocking coalitions or active rival columns (`v_tilde > 0`) for taxed winners
  (`p_f^DR > 0`) rather than exempting all of `base_cols[fid].claims` (which immediately returns
  `r_hat_f` unchanged), and must classify taxed flights above `_DR_SPATIAL_PRICE_TOL = 1e-3` so
  barrier-QP zero residuals do not dispatch uncontested flights.
  Files: `freespace_sim/planner/colgen/{gaps,solver,zeta_solver,spatial_diversity}.py`,
  `tests/{test_colgen_review_fixes,test_drift_pricing}.py`.

- 2026-12-14T01:32Z [CODE/TOOL] Round-trip colgen itineraries (`FlightGraph.return_graph`) carry
  four invariants that any receding-horizon, GPU, or Zeta round-trip extension must preserve:
  (1) `return_graph` widens `latest_departure_step` to accommodate delayed outbound arrivals while
  keeping `return_graph.request.t_departure` anchored at the earliest return release, so single-leg
  validation of `return_graph` must raise `max_ground_delay_s` to cover `latest_departure_step`
  (`_single_leg_intent_cfg`) while composed round-trip validation enforces per-leg
  `(d_2 - return_base_step(arr_1)) <= max_ground_steps`; (2) shifting a round-trip column by
  `delta` steps shifts `outbound_release_s(arr_1)` by `delta * dt_s`, where 1-ulp floating-point
  or fractional-`dt_s` `ceil` boundaries can jump `return_base_step` by `delta +- 1` unless
  `shifted_claims_are_exact` checks `(new_ret_base - old_ret_base) == delta` and `_retime_column`
  reconciles `delay_s` with `model`; (3) 2-leg DP bootstraps must be gated on
  `optimistic_rc_ub - incumbent > boot_rc_threshold` so `emptiest_airspace_tiebreak` `~1e-6` dual
  nudges do not scan 5,400 roots on uncongested flights while still preventing 67M-label overflows
  on 16 km multi-lane corridors; and (4) `FlightGraph.outbound_release_s` must take
  `max(arr_t + hover + dwell, arr_t + time_buffer_s)` and return-dwell end must anchor on the
  physical takeoff cylinder `back_intent.volumes[0].t_start` (not `min(v.t_start)` across
  pre-buffered cruise boxes), while refusing hub-destination round trips (`dest_terminal is not None`)
  whose untagged ground box would collide with permanent terminal walls. Files:
  `freespace_sim/planner/colgen/{network,pricing,dp_prepare,solver,translate}.py`,
  `freespace_sim/planner/route_domain.py`.

- 2026-12-13T16:52Z [CODE/TOOL] Self-recursive `@njit(cache=True)` functions compile and pass
  in-process on first call, but raise SIGSEGV (exit 139) when reloaded from `__pycache__/*.nbc`
  disk cache in fresh Python subprocesses or `ZetaPricingPool` workers (Numba 0.66 / Python 3.14).
  Replace recursion inside cached `@njit` kernels with an explicit fixed-size iterative stack and
  always verify `warm_*()` across two consecutive fresh subprocesses (compile + `.nbc` cache hit).
  Files: `freespace_sim/planner/zeta/endpoint_dp.py`.

- 2026-12-13T16:48Z [CODE/TOOL] In Zeta*'s Cython extension (`compact.{py,pxd}`, `state_index.py`,
  `native.py`), never convert `PriceHistory` into a `cdef class` because tests monkeypatch
  `PriceHistory.accept` directly; when adding `cdef class` / `cdef extern` declarations in
  `compact.pxd`, bump `package_layout` in `native.py`, verify `__dictoffset__ == 0`, and avoid
  unequal-length conditional tuples such as `(True, False) if cond else (False,)` under Cython.
  Separately, `endpoint_dp.py` must distinguish spatial `RowKey.cell` rows inside protected hub
  cylinders (exempted by `protected_terminal_ids`) from terminal-capacity `RowKey.term` rows
  when enforcing `forbidden_rows` and pricing inbound/hub-to-hub endpoints. Files:
  `freespace_sim/planner/zeta/{compact.pxd,compact.py,state_index.py,native.py,endpoint_dp.py}`.

- 2026-12-13T16:25Z [CODE/TOOL] Multi-node Slurm pricing pools (`sbatch -N K --ntasks-per-node=1 -c C`
  launching one peer daemon per remote node via `srun --overlap`) have independent kernel boot clocks,
  per-node RAM cgroups, and a `1024` default soft `RLIMIT_NOFILE` on MIT SuperCloud: transmit relative
  `remaining_s` deadlines rather than raw `time.monotonic()`/`time.perf_counter()` timestamps, divide one
  node's RAM by its per-node worker count (`n_nodes`) rather than total cross-node workers, raise
  `RLIMIT_NOFILE`, and strip `Column.claims` only from uncertified/non-cached Parent->Worker tasks
  (never from certified `_WireKnownColumns` entries that pre-populate `ZetaGraph._canonical`). In
  owner-rebalanced persistent pools (`ZetaPricingPool._rebalance`), time cold `ZetaGraph`/prepare/setup
  directly on the worker as `build_s` (recording `self._move_cost[fid] = build_s` and
  `self._cost[fid] = task_s - build_s` rather than letting cold graph rebuilds inflate `self._cost[fid]`),
  and charge that destination cold-rebuild penalty before moving a flight; otherwise moved flights bounce
  and every `0.02 s` tail flight past `_REBALANCE_SLACK` is evicted en masse into 150+ cold graph
  rebuilds per round. Files: `freespace_sim/planner/colgen/{worker_hosts,zeta_pool,pricing_pool}.py`,
  `experiments/{supercloud,colgen_full_cohort}.py`.

- 2026-12-12T20:16Z [CODE/TOOL] `@njit(cache=True)` kernels invoked inside `ZetaPricingPool`
  workers (`endpoint_dp.warm_endpoint_dp`, `hub_distance.warm_hub_distance`) must be compiled once
  in the parent `ZetaPricingPool.start` (and `tests/conftest.py:_warm_zeta_numba_kernels`) before
  spawning workers. Otherwise fresh checkouts or SuperCloud snapshots spawn 44 processes that
  concurrently LLVM-compile and race on `__pycache__/*.nbc` inside the solve clock. Files:
  `freespace_sim/planner/colgen/zeta_pool.py`,
  `freespace_sim/planner/zeta/{endpoint_dp,hub_distance}.py`, `tests/conftest.py`.

- 2026-12-12T16:35Z [CODE/TOOL] Extending Endpoint DP and `SuffixTableBound` to multi-destination
  inbound terminal hubs (`dest_terminal is not None`) requires three invariants or bounds silently
  corrupt and legal hub arrivals are dropped: (1) apply arrival-role `is_last=True` edge geometry
  only on the final link (`next_offset is None`), never on intermediate links of a `>=2`-link suffix;
  (2) bake per-destination fold deltas `dest_fold[di] - min_dest_fold` into destination seed ticks
  while `SuffixTableBound` uses `min_dest_fold` on `terminal=False` prefixes and exact
  `pair_fold_m[(oi, di, goal)]` on `terminal=True` arrivals; and (3) initialize `best_prefix` with
  `origin_pos = (origin_rows & positive_keys) - stage_suffix_keys` and admit `"term"` capacity duals
  alongside `"cell"` duals. Files: `freespace_sim/planner/zeta/endpoint_dp.py`,
  `tests/test_zeta_search.py`.

- 2026-12-10T21:31Z [CODE/TOOL] In untargeted (`early_return=False`, `settings.target_cost is None`)
  FCFS Zeta*, keeping `ZetaGraph.seed_routes` limited to `base_step` leaves `incumbent=None, limit=math.inf`
  whenever earlier filings block all `base_step` seeds; `search_compact` then enqueues all departure
  roots with no finite cutoff so `SuffixTableBound` cannot prune finite-floor states and searches deny
  on `search_cap` even at `1,000,000` labels (resolved by branch-and-bound delayed static seed scanning
  via `seed_ladder_steps > 0`). Delayed ladder shifts must also pre-filter against shift-invariant
  core `forbidden_rows` claims before invoking `canonical_route`, so genuinely denied legs reject
  saturated shifts in O(1) lookups instead of calling `ledger.any_conflict` across `seed_ladder_steps * K`
  candidates. Separately, `queue_destination_check` gates on `early_return or settings.target_cost is None`
  so untargeted FCFS tightens `limit` on destination insertion while targeted `early_return=False` CG
  exact-pricing sweeps (`target_cost is not None`) keep `queued_destination_checks == 0`; meanwhile,
  lifting the `early_return` guard on `endpoint_dp_check` and clamping large horizons to `endpoint_dp_max_states`
  means explicit `endpoint_dp_check=True` configs now run Endpoint DP (and clamp rather than decline
  oversized horizons) even when `early_return=False`. Files:
  `freespace_sim/planner/zeta/{compact,search,planner,endpoint_dp}.py`, `tests/test_zeta_search.py`.

- 2026-12-09T21:45Z [CODE/TOOL] Combining a reverse suffix DP table (such as the 1-leg Endpoint DP
  `SuffixTableBound`, which charges final Link `L` union customer hover) with Zeta*'s accumulated
  prefix `positive_paid` double-counts 4D buffered cell/time rows shared across `(Link L-1, Link L)`
  and `(Link L, hover)` unless live `paid` rows are discounted by role: subtract live `paid ∩ suffix_keys`
  when `terminal=False`, subtract only live `paid ∩ sink_keys` when `terminal=True` (so `Link L-1 \ hover`
  charges are not falsely refunded at the destination), deduct sub-`epsilon` exact units withheld by
  `price_snap`, and include Zeta*'s `+1e-7` edge-connection slack on minimum root-to-goal distance
  gates so boundary 1-link hops cannot slip inside a `>=2`-link table. Files:
  `freespace_sim/planner/zeta/{endpoint_dp,compact}.py`, `tests/test_zeta_search.py`.

- 2026-12-09T21:35Z [CODE] `signal.pthread_sigmask(SIG_BLOCK, ...)` is inherited across `fork`
  and `exec` by `subprocess.Popen` children. Spawning `pytest` while `SIGTERM` is blocked masks
  `SIGTERM` in every descendant worker, turning `multiprocessing.Process.terminate()` into a silent
  no-op in pool teardown and crash-handling tests. Spawn children outside any `pthread_sigmask`
  critical section (or explicitly restore the child mask in `preexec_fn`).
  Files: `experiments/local_lock.py`, `tests/test_local_lock.py`.

- 2026-12-09T19:10Z [CODE/TOOL] `price_floor(cost, ...)` returns `-math.inf` whenever `cost` is
  non-finite, which is the conservative fallback for numerical overflow. Any remaining-distance
  bound that returns `math.inf` on unreachable waypoints (such as `HubDistanceBound.remaining`)
  must therefore be filtered by `length + remaining <= max_length + 1e-7` at every caller—including
  root creation before calling `bound(...)`—or unreachable roots are enqueued with `floor = -inf`
  and spoil incomplete-search frontier bounds. Files:
  `freespace_sim/planner/zeta/{hub_distance,price_floor,compact,search}.py`,
  `tests/test_zeta_search.py`.

- 2026-12-08T01:54Z [TOOL] Historical scenario `wall_seconds` includes startup and verification.
  Averaging it into `search_s` would make comparisons depend on the mix of old and new runs.
  Count only measured search intervals. Batch DP/Zeta pricing workers start inside the solve,
  while parallel A* waits for worker readiness before timing its first dispatch.
  Files: `experiments/run.py`, `experiments/readouts/compare.py`, `tests/test_runs.py`.

- 2026-11-21T18:19Z [CODE/TOOL] A worker's final result is not permission to send the next batch if
  cleanup still runs afterward: a large blocking pipe send can wait beyond the next deadline.
  Keep a separate cleanup/readiness acknowledgement under the parent's deadline. Tests stop
  spawned workers after all results and verify deadline teardown preserves those results.
  Files: `freespace_sim/planner/colgen/zeta_pool.py`, `tests/test_zeta_pricing_pool.py`.

- 2026-11-21T18:19Z [CODE/TOOL] The reason `merge_uncertainty` does not imply that history merging
  is the only remaining pricing uncertainty: price snapping can widen the same bound. Only
  settle when subtracting the explicit merge allowance closes the remaining gap; always keep
  the full allowance in the global bound. Files: `freespace_sim/planner/colgen/zeta_solver.py`,
  `tests/test_colgen_e2e.py`, `freespace_sim/planner/zeta/price_floor.py`.

- 2026-11-20T23:00Z [TOOL] Rounding production-DP pricing prices is a net loss at scale. The CPU
  default emptiest-airspace tie-break prices ~52k rows below epsilon; rounding the LP duals alone
  changes nothing, and rounding the pricing vector strips the tie-break. That cut DP labels 75–90%
  per round and won at 100 flights (pricing 13.2 → 7.9 s), but at 1,537 flights (SuperCloud,
  turn limit on) it took 11 rounds instead of 5, solved 2.9× slower, hit the final IP time limit
  and cost 1.9% more. Measure pricing-price changes at full scale with the nudged duals; raising
  the tie-break above epsilon only restores the default. Zeta rounding (`ZetaOptions.price_snap`)
  is unaffected: Zeta has no tie-break. Files: `freespace_sim/planner/colgen/solver.py`
  (`_emptiest_airspace_duals`), `freespace_sim/planner/zeta/price_floor.py`.

- 2026-11-20T20:30Z [TOOL] Supplements the 2026-11-18 pickle entry below: an old capture's
  `ZetaOptions` still LOADS on current code without any error, but with fields shifted
  (`capture-fixed.pkl` read back `connection_mode=True`, `completion_bounds=True`). A harness
  that reuses such a capture must rebuild `ZetaOptions` by name and never read the pickled one.
  Files: `freespace_sim/planner/zeta/search.py` (`ZetaOptions`).

- 2026-11-19T14:30Z [CODE/TOOL] A one-time build must not run inside a per-leg deadline. With the
  native Zeta loop as the default, a cold Cython build (~8 s) under a shorter `time_limit_s` was
  killed on every leg and cached nothing, so EVERY leg was denied as `deadline` (reproduced: 4/4
  denied at 2 s with an empty `ZETA_LOOP_CACHE_DIR`). `ZetaPlanner.plan` now prepares the loop
  before starting the leg clock. The converse also bit: `ColGenSolver.solve` ran its entry
  `gc.collect()` before starting its clock, so the time limit excluded it and the round-IP deadline
  test failed in the full suite on a busy machine; the clock now starts first. Files:
  `freespace_sim/planner/zeta/{planner,native}.py`, `freespace_sim/planner/colgen/solver.py`,
  `tests/test_zeta_planner.py`, `tests/test_colgen_iteration_ip.py`.

- 2026-11-18T22:30Z [CODE/TOOL] Frozen `slots=True` dataclasses pickle field values by
  position. Appending a field to `FlightGraph` or `ColGenParams` silently shifted or left unset
  values in archived captures (an old `capture-fixed.pkl` FlightGraph put its search cache into
  the new field). Append new fields last and keep their `__setstate__` default adapters. Zeta
  types are exempt: they read only captures made by current code (`context/zeta.md`). Files:
  `freespace_sim/planner/route_domain.py`, `freespace_sim/planner/colgen/params.py`.

- 2026-11-18T22:30Z [TOOL] Exhaustive Zeta tests with dense random prices never exercise
  dominance ties: a mutation dropping the turn heading from every history key passed all
  of them. Realistic sparse or zero prices tie equal-length prefixes on time, lengths and paid
  rows, and the mutation then lost the restricted optimum in 50/2,400 cases. State-key changes
  need a sparse-price test (`test_turn_rule_keeps_heading_distinct_arrivals_under_sparse_prices`).
  Files: `freespace_sim/planner/zeta/{search,compact}.py`, `tests/test_zeta_search.py`.

- 2026-11-18T02:10Z [CODE/TOOL] Zeta's variable-duration links cannot reuse production DP's
  hop-derived clock/length or fixed recent-hop history. Preserve exact arrival times, both length
  accumulations, endpoint/context roles and the union of buffered reservation rows. Native group
  IDs do not permit collapsing different paid histories; signed paid-set partitions are local
  to one frozen dual vector. A spatial forward sweep interrupted inside an expansion must retain
  the active parent's lower floor as well as every pending waypoint, or it can falsely certify
  omitted successors. Files: `freespace_sim/planner/zeta/{compact,forward,history,state_index}.py`,
  `tests/test_zeta_search.py`.

- 2026-11-12T02:10Z [TOOL] `terminal_airspace_always_active` is not only a wall switch: hub placement
  reject-samples on the wall extent and the demand drops customers inside foreign walls, both keyed on
  the flag. Flipping it on density_faa moved 119/182 hubs and left 0 of 2,318 requests in common, so an
  on/off A/B compared two worlds. Pin the layout (`DemandSpec.walled_layout`, density recipes set True)
  before reading a wall-policy difference. Files: `freespace_sim/demand.py`,
  `freespace_sim/scenarios/{density,spec}.py`.

- 2026-11-12T02:10Z [TOOL] The A* occupancy raster must never drop a volume the ledger still conflicts,
  or A* plans through it and the commit denies `conflict_filed`. Two drops did: corridor cells inside the
  committing flight's own hub column (premise "only raster inflation lies there" fails at 180 m columns,
  and A* re-enters its own column), and ground-only volumes below every corridor band (an itinerary's
  parked box). 84/136 future walls-off denials. Any new skip must say what else walls the cells off, and
  the skip lives in four copies. Files: `freespace_sim/planner/astar/{occupancy,compiled_hex_occupancy}.py`,
  `freespace_sim/planner/sipp/planner.py`, `freespace_sim/planner/lns/state.py`.

- 2026-11-12T02:10Z [TOOL] A ground hold on a round trip's return keeps the aircraft PARKED, extending a
  reservation neither leg's search saw; it must be capped where ground traffic first reaches the pad. Do
  not gate a parked interval with `pad_clear`: it is a full-tube test that counts overflight, which a
  parked ground box allows (a toy fixture gained a denial and LNS stopped improving). Files:
  `freespace_sim/planner/{itinerary,pad_hold}.py`.

- 2026-11-12T19:30Z [TOOL] Ablating the PR #153 fixes (each switched off on the final code; the
  interior-fix-only level reproduced its saved runs flight-for-flight): capping a return's ground hold
  alone denies the same trips, only as `budget_exceeded` instead of `conflict_filed`; re-timing the
  outbound is what accepts them. Ground holds, not hub spacing, caused 9 of the 10 denials in the
  unpaired walls-off FAA world. Files: `freespace_sim/planner/{itinerary,pad_hold}.py`.

- 2026-11-07T20:40Z [TOOL] Packed arrays underestimate CPU preparation-cache memory. Hard88's
  retained worker graphs accounted for about 1500 MiB, despite much smaller packed tables;
  a 128 MiB worker budget rebuilt all 88 graphs on a warm sweep. Count lazy graph, role and claim
  objects when admitting caches, measure process RSS separately, and inspect evictions before
  claiming warm reuse. Files: `freespace_sim/planner/colgen/{gpu_prepare_pool,network}.py`,
  `analysis/colgen/GPU_PARALLEL_PREPARATION.md`.

- 2026-11-08T05:07Z [TOOL] PR #147: bounded LRU storage can still yield zero reuse across a sequential cohort when every overlapping cumulative cost/endpoint generation is retained. The first hard88 cache trial had zero warm hits and 1,081 evictions per pass; retaining individual costs while keeping cumulative endpoints still caused 2,426 evictions. Retain independently reusable operands and keep changing aggregate uploads invocation-local. Size retention from measured concurrent cache bytes and warm hit/eviction counts, never summed per-flight peaks. Files: `freespace_sim/planner/colgen/gpu_operand_cache.py`, `gpu_integer_search.py`, `analysis/colgen/GPU_INTEGER_CACHE.md`, `integer_cache_results.json`.

- 2026-11-07T07:20Z [CODE] A clean textual merge does not update hand-copied request schemas.
  Integrating PR133 with the round-trip model left `paired_outbound_id` in graph snapshots,
  positional pickle reconstruction and worker identity checks, breaking graph construction and
  transport. Update all three together when `FlightRequest` changes, and test reconstruction plus
  rejection of mutated inputs. Files: `freespace_sim/types.py`,
  `freespace_sim/planner/colgen/{network,pricing_pool}.py`,
  `tests/test_colgen_{network,pricing_certification}.py`.

- 2026-09-08T20:40Z `[CODE]` `verified` means INTERflight separation only: `find_interflight_conflict`
  replays intents in order and checks each against the flights committed BEFORE it, never against
  itself. A round-trip itinerary files both legs and its pad hold as ONE flight, so anything wrong
  within a trip is invisible to it and the schedule still reports `verified=True`. Do not read
  `verified` as "flyable". Files: `freespace_sim/verify.py`, `freespace_sim/sim.py`,
  `freespace_sim/planner/itinerary.py`.

- 2026-09-08T20:45Z `[CODE]` A checker gated on a knob that defaults to off never runs. LNS's
  mid-search `assert_incumbent_ok` fires only under `verify_every`, which defaults to 0
  (`lns/solver.py:713`), so an invariant checked only there goes unexercised on every real run. Put
  one that must hold in the unconditional closing pass (`_finalize_lns_result`). Files:
  `freespace_sim/planner/lns/solver.py`.

- 2026-09-08T22:55Z `[TOOL]` Changing how many requests a demand model emits RENUMBERS every flight
  and breaks fixtures that pin ids. Verify it is a pure renumbering (match old ids on t_request /
  origin / dest) before remapping, and check whether the deleted code consumed RNG draws. Files:
  `tests/test_hub_conflict_filed.py`, `freespace_sim/demand.py`.

- 2026-09-09T00:35Z `[TOOL]` A test that cannot fail pins nothing. A fixture that made two
  definitions identical (`centerline[0][1] == volumes[0].t_start`) passed `x < x + 1e-9` for any
  implementation. The same trap reappeared in a review fix: the `PlanEnvelope.union` assertion passed
  with its fix reverted, because a real itinerary's legs span the same (q, r) box and cannot produce
  the case. Build the fixture so the two sides CAN differ, and revert each fix to confirm its test
  fails. Files: `tests/test_paired_precedence.py`
  (`test_the_arrival_and_departure_clocks_are_the_columns_not_the_waypoints`),
  `tests/test_parallel_envelope.py`.

- 2026-09-09T01:35Z `[USER]` A replacement that keeps the thing it replaces is not a replacement.
  The itinerary model landed +634/-203 because the two-request path was kept "so archived runs load"
  — but archived runs load fine without it, as the two independent flights they always were, and
  nothing outside the deleted code read the link. Check what actually depends on a legacy path before
  paying to keep it. Files: `freespace_sim/sim.py`, `freespace_sim/verify.py`,
  `freespace_sim/planner/lns/{state,solver,parallel}.py`, `freespace_sim/types.py`.

- 2026-09-09T03:10Z `[TOOL]` A failing assertion's MESSAGE is a hypothesis, not evidence.
  `test_lns_parallel` blamed a sparse world ("pick a denser world"), but a denser one still failed:
  the fixture picked victims by flight id, which caught lightly delayed flights while the most delayed
  went untouched. Measure what the fixture actually selected before believing what it says about the
  world. Files: `tests/test_lns_parallel.py`.

- 2026-09-09T03:15Z `[TOOL]` A test fixture that pins some config but inherits the rest breaks on any
  default change. `tests/test_colgen_solver._cfg` pinned flight levels, region and ground-delay cap
  but inherited `hover_time_s`, and its hand-derived step counts are computed on the column window
  that sets. Pin every knob an expectation was derived against. Files: `tests/test_colgen_solver.py`.

- 2026-09-09T03:20Z `[CODE]` `planner/colgen/__init__.py` keeps `run_batch` / `ColGenSolver` lazy, and
  its docstring says why; what it does not say is that importing them eagerly defeats
  `monkeypatch.setattr(batch, "run_batch", ...)`, so `test_colgen_batch` runs the real Gurobi path and
  fails on a missing `gurobipy`. Files: `freespace_sim/planner/colgen/__init__.py`,
  `tests/test_colgen_batch.py`.

- 2026-09-10T01:25Z `[TOOL]` A request type that needs a wrapper is only safe where the wrapper is
  applied, so ask "who builds a planner WITHOUT `get_planner`?" LNS's repair planner did, and repaired
  every round trip as its outbound alone — which a cost-comparing search ADOPTS, because the dropped
  return costs about half and reads as a 66.93% improvement with `verified=True`. A dropped-work bug
  inside an optimiser presents as a win, not a failure. A guard in the leaf planners beats a
  hand-audit: `reject_itinerary` found a third bypassing site (`lns/unimpeded.py:_new_ruler`) on its
  first run, and now covers every leaf planner. Files: `freespace_sim/planner/itinerary.py`,
  `freespace_sim/planner/lns/{state,unimpeded}.py`.

- 2026-09-10T01:32Z `[CODE]` A metric pair must measure the same thing: `_flown_horizontal_m` summed
  a two-leg centerline while `_straight_horizontal_m` used one origin->dest pair, reporting 4,332 m
  of detour where 387 m existed. Both now split at `leg_starts`. Files: `freespace_sim/metrics.py`.

- 2026-09-10T04:10Z `[TOOL]` A regex/sed-style deletion of one field left scars in six files that no
  linter catches, and one of them silently removed test coverage: deleting a test took its body but
  left its `@pytest.mark.slow`, which re-bound to the NEXT function — a fast test on `main` became
  slow on the branch and dropped out of `-m "not slow"`, the mode this repo iterates with. Others
  were a docstring truncated mid-sentence (the one stating `WorkerSpec`'s invariant), two welded
  argument lists, and two runs of stray blank lines. After a mechanical delete, diff the marker →
  function bindings, not just the removed lines. Files: `freespace_sim/planner/lns/{parallel,solver}.py`,
  `freespace_sim/sim.py`, `tests/test_lns.py`, `tests/test_lns_parallel.py`.

- 2026-09-10T04:12Z `[CODE]` A wrapper whose `__getattr__` forwards EVERYTHING breaks two invariants
  at once. Forwarding `warm_planner` made `iter_planner_chain` yield the inner planner's warm planner
  at the wrapper's own depth, reordering a chain whose order is load-bearing (`astar_milp` went
  `[MILP, AStar]` -> `[Itinerary, AStar, MILP]`; `_terminal_capacity_for` takes the FIRST match).
  Forwarding `inner` made `copy`/`pickle` recurse to a stack overflow, because both build an instance
  with an empty `__dict__` before restoring state. A forwarding wrapper must refuse its own
  structural attribute names. Files: `freespace_sim/planner/itinerary.py`.

- 2026-09-10T04:14Z `[CODE]` A volume synthesized AFTER the searches that produced it is invisible to
  the thing that would have routed around it, and must be conflict-checked before its intent is
  returned ACCEPTED. The round-trip pad hold is built in `_compose` from both legs' results; at
  `z=[0,5]` it sits under the lowest corridor band (15 m on the default ladder: level 30 minus
  `corridor_height_m/2`), so `_levels_overlapped` returns `[]` and no planner's hex occupancy sees it.
  FCFS caught it at commit as a lost race; the LNS commit path, which re-checks nothing, committed a
  real conflict. Then pick the ledger query that matches what the check is FOR: the hold is untagged
  so a same-hub flight cannot land on the parked aircraft, which also makes it opaque to permanent
  terminal walls its own columns fly through, so it uses `conflicting_flights` (excludes
  `STATIC_WALL_FID`) rather than `any_conflict`. Files: `freespace_sim/planner/itinerary.py`,
  `freespace_sim/ledger.py`, `freespace_sim/conflict.py`, `freespace_sim/mechanism.py`,
  `freespace_sim/planner/lns/state.py`.

- 2026-09-10T15:45Z `[USER]` `.gitignore` line 8 is `*.png` and stays that way — figures are not
  committed, so a figure citation names a path the reader REGENERATES. That makes the citation honest
  only if `context/figures/make_figures.py` holds a `fig_*` whose `_save` name matches the cited file
  AND is registered in `FIGURES`. Three citations added here pointed at a PNG rendered by a throwaway
  script, so nobody but its author could produce it; the fix is to move the generator into
  `make_figures.py`, never to un-ignore the image. Files: `context/figures/make_figures.py`, `.gitignore`.

- 2026-09-10T18:10Z `[CODE]` A schema-version bump that ENUMERATES the keys it knows changed will
  miss the ones it does not. `_SPEC_SCHEMA_VERSION` 1->2 refused v1 payloads carrying
  `paired_return_request`, but that flag only chose which of v1's two filing schemes ran — BOTH
  emitted two requests per delivery, so the switch was `return_flights`, which also defaults to True
  (an absent key is a round-trip recipe). A second key, `turnaround_s`, stayed a live dataclass field
  while changing meaning (v1: when the return was FILED; v2: the pad dwell), so every archived spec's
  stored `0.0` would have replayed as a zero-second dwell. Refuse on the VERSION plus the field that
  changes the flight SET, and check what an absent key defaults to. Files:
  `freespace_sim/scenarios/spec.py`.

- 2026-09-16T17:00Z `[CODE]` An invariant that lives only in a test's precondition is not enforced.
  `_sweep_kept` sized its candidate rectangle by `infl_pad` and took the corridor set as a subset,
  which holds only while the pad footprint is the WIDER of the two; nothing in the code said so, and
  the one place it was written down was `assert infl_p >= infl_b` at the top of a test. Changing a
  config default (a 10 m delivery pad, 79.3 m vs 99.3 m) inverted it and silently dropped the outer
  ring of every committed corridor — 20 hex cells became 16 — so every planner deconflicted against
  less than the corridor sweeps. Sweep the union and carry both memberships instead of assuming an
  order. When a footprint is derived from a knob, the ordering of two derived quantities is a knob
  too. Files: `freespace_sim/planner/hexgrid.py`, `freespace_sim/planner/astar/occupancy.py`.

- 2026-09-16T17:05Z `[CODE]` A journal that encodes a boolean cannot record a third state. The
  reference occupancy wrote `-1` pad-only / `-2` pad+blocked per released row, which assumed every
  corridor cell was also a pad cell — true only under the nesting above. Once a cell could be
  blocked-only, `on_release` decremented a `pad` refcount that was never incremented, corrupting the
  map under LNS destroy with no test failing at the point of damage. Any encoding that mirrors a
  membership pair has to change with it; grep the release path whenever the add path grows a case.
  Files: `freespace_sim/planner/astar/occupancy.py`.

- 2026-09-16T23:40Z `[CODE]` Check whether the other planner already owns the geometry predicate you
  are about to write. `claim_inflation` guarded its exact-claim branch with "pitch exceeds corridor
  width", which is too weak — two hops on neighbouring lattice rows are 103.9 m apart, so a 110 m
  corridor on a 120 m pitch would have claimed exactly while overlapping. colgen had carried the
  correct predicate for a year (`hop_box_stays_in_its_cells`: `width <= circumradius` AND the
  overhang corner within the inradius), because its capacity rows rest on the same containment. It
  now lives in `hexgrid` and both call it. Files: `freespace_sim/planner/hexgrid.py`,
  `freespace_sim/planner/colgen/windows.py`.

- 2026-09-22T16:00Z `[CODE]` Eighteen tests pinned the literal default ladder / box / ceiling and rotted
  the moment the defaults moved (30/70/110 m -> 70/85/100/115 m, 30 -> 10 m box, 125 -> 120 m
  ceiling). Tests about ladder MECHANICS now derive their expectation from the SimConfig they run on
  (`set(range(cfg.n_levels))`, `cfg.nearest_level(cfg.cruise_level_m)`, the validator's own headroom
  formula) or pin an explicit ladder when the default is too tight for the fixture's premise (a 15 m
  rung is a 1-step check that cannot tell ceil from max(1, .); a planner has no vertical escape above a
  100 m warm plane under a 120 m ceiling). Exactly ONE test pins the literal defaults
  (`test_default_config_is_multilevel`), so a default change fails in one place. Files:
  `tests/test_config.py`, `tests/test_astar.py`, `tests/test_planner_milp.py`.

- 2026-09-22T15:35Z `[CODE]` The MILP planner family (`milp`, `astar_milp`, `astar_milp_shortcut`;
  `planner/milp.py`, the `pulp` dependency) was REMOVED: superseded by colgen as the bound and by the
  shortcut refiner as the geometric polish, and the largest source of default-sensitive fixture rot
  (its climb-over-wall test has no vertical escape on a 70-115 m band). Pitfalls that outlive it: an
  archived run whose config names a `milp*` planner no longer resolves in `get_planner`, and
  `plans_terminal_airspace` is now declared only by colgen, so `sim._wall_aware` admits A*-reaching
  chains and colgen and nothing else. Files: `freespace_sim/planner/__init__.py`, `freespace_sim/sim.py`,
  `freespace_sim/metrics.py`.

- 2026-11-07T00:48Z [CODE/TOOL] GPU preparation: a bounded persistent membership cache must preserve the existing invocation-local root-union retention. Replacing that retention made oversized flights rebuild the same unions during both preparation and bound construction; the initial follow-up profile regressed despite fewer price transfers. Keep both lifetimes in `freespace_sim/planner/colgen/gpu_prepare.py` and test an intentionally tiny persistent budget in `tests/test_colgen_dp_prepare.py`. Profile matched completion/certification as well as copied bytes; resident predecessor readback can outweigh transfer savings (`analysis/colgen/GPU_EXECUTION_FOLLOWUP.md`).
- 2026-11-06T19:04Z [CODE/TOOL] GPU pricing: an absent/unbuilt bound is not a proved unreachable state. Infinity was initially allowed to propose false deletions when the optional future table was missing; FP64 checking caught this in certified mode but unchecked FP32 needed the same presence guard. Keep explicit availability checks in `freespace_sim/planner/colgen/pricing_gpu.h`, `gpu_pricing.py` and `gpu_future.py`. A cap or incomplete table must return no certificate. Canonical validation of returned routes cannot detect alternatives already discarded incorrectly; cover the upper bound with exhaustive tiny-route tests in `tests/test_colgen_pricing_platform.py` and `test_colgen_gpu_future.py`.
- 2026-09-11T01:30Z [CODE/TOOL] PR #133: certify shifted-column claims and model cost **before** using their reduced cost as a pruning cutoff. At fractional time steps and large absolute clocks, shifting integer claim timestamps can differ from rebuilding endpoint windows; later parent validation cannot repair search branches already pruned by the wrong cutoff. Keep the exact-shift guard and canonical fallback in `freespace_sim/planner/colgen/network.py` and `pricing.py`; regression in `tests/test_colgen_pricing_certification.py`.
- 2026-09-11T01:30Z [CODE/TOOL] PR #133: pricing parity includes processing order and incumbent updates, not just transition costs. Epsilon-based dominance is non-transitive, and completion-envelope lengths depend on the incumbent at first use. Reordering, sharing incumbent-dependent envelopes, or delaying sink certification can change retained labels. Preserve these contracts when changing `freespace_sim/planner/colgen/dp_kernel.py`, `dp_prepare.py`, and `pricing.py`; test against the reference as well as independently checking final claims/costs.
- 2026-09-11T01:30Z [CODE/TOOL] PR #133: a cheaper bootstrap is not necessarily cheaper pricing. The first-goal-only experiment left a weak cutoff and exhausted 67M main-DP labels on flight 1640. Measure bootstrap plus main time and difficult-flight tails before removing restricted refinement in `freespace_sim/planner/colgen/pricing.py`. See `context/colgen.md` and the historical evidence indexed by `analysis/colgen/results.json`.
- 2026-09-11T03:25Z [CODE/TOOL] PR #133: construct earlier-departure costs from absolute ground delay and preserved air terms, not subtraction from a weighted total. With a 0.7-second step, ground weight 0.3, and seven delayed steps, subtraction gives a negative nominal cost and aborts initialization. The centered-ladder regression in `tests/test_colgen_seed_initialization.py` requires exact canonical cost through the supplied departure; ordinary forward ladders remain unchanged.

- 2026-11-07T21:19Z [CODE/TOOL] PR #146: allocate continuation-specific numeric tables only after their roots survive certified closure. Eager hop tables for 13,515 roots hit a 64 MiB cap on hard88 solver flight 1920 before useful search, despite few retained roots. Append stable offsets for retained roots, budget old/new buffer generations, and clear them when a retry restarts the complete domain. A cheaper elapsed time from that earlier cap was invalid performance evidence. Files: `freespace_sim/planner/colgen/gpu_integer_search.py`, `pricing_integer_search.h`, `tests/test_colgen_gpu_integer.py`, `analysis/colgen/GPU_INTEGER_PRUNING.md`.

- 2026-11-08T07:27Z [CODE/TOOL] Cold-builder benchmarks: per-flight audit output in `analysis/colgen/gpu_validation.py` rewrites growing pricing JSON and added about nine seconds to the hard88 solve. Use direct production wall for speedup claims and separate audited runs for canonical evidence; compare equal costs, bounds and completion. Reproduction/evidence: `analysis/colgen/CPU_PREPARATION_BUILDERS.md`, `builder_solve.py`.

- 2026-11-11T03:10Z [TOOL] Toggling `iteration_ip_time_limit_s` changes TWO things at once:
  the per-round eager row materialization and the IP search. The rows are the step's only
  change to later master LPs (the search adds no columns), but the search's incumbent still
  steers pricing (flight order, known-route check). A rows-only seed-0 run matched the
  IP-every-round run's lower bound and rows added for rounds 1–6 exactly, then diverged
  (14 vs 11 rounds); the run without the step took 18. Attribute per-round-IP effects with
  `iteration_ip_search=False`, not by disabling the step, and treat it as its own trajectory.
  Files:
  `freespace_sim/planner/colgen/{master,solver,params}.py`, `analysis/colgen/benchmark.py`.

- 2026-11-11T19:40Z [TOOL] SuperCloud Gurobi needs no WLS licence or copied `.lic`: the site token server is `GRB_LICENSE_FILE=/state/partition1/llgrid/pkg/gurobi/gurobi1201/gurobi.lic` (`flexlm.supercloud.mit.edu`). It licensed the env's gurobipy 13.0.2 on compute nodes despite the file's `VERSION=12`/2025 expiry, and WLS would fail there because compute nodes have no internet. Without it, the pip wheel's 2000-variable licence fails only at `optimize()`. `--gurobi` jobs export it. `doctor` checks it on the login node with a 3000-variable solve; compute nodes were verified by colgen job 6219869. Files: `experiments/supercloud.py`; the pattern came from the user's uncommitted cluster-side edit of `experiments/batch/supercloud_runner.sh`, which is not in the repo.

- 2026-11-11T22:00Z [TOOL] PR #150: a new `ColGenParams` field inserted mid-class broke loading an
  archived pricing capture (`bootstrap_method` read back as `20000`): the frozen-slot dataclass
  pickles values by position. Append new fields at the end (see the "Append fields" comment) and
  load captures through `hasattr`-filtered construction. Files:
  `freespace_sim/planner/colgen/params.py`, `experiments/colgen_four_round.py`.

- 2026-11-11T21:21Z [TOOL] PR #149: agent harnesses end a timed-out tool call with SIGTERM. Its default action kills Python without running `except`/`finally` cleanup, so a submit killed mid-upload left a snapshot ref with no job. CLI code that agents run must turn SIGTERM into KeyboardInterrupt in `main`, and hold it (`signal.pthread_sigmask`) across steps that must finish together (sbatch + ledger write). Test it with a real subprocess and `send_signal`. Separately, a race test whose fake I/O returned instantly passed 30/30 with its lock removed; put a delay inside the critical section. Files: `experiments/supercloud.py`, `tests/test_supercloud.py`.

- 2026-11-11T22:40Z [TOOL] PR (follow-up to #150): a pricing pool that feeds workers from the parent
  idles whenever the parent pauses. With per-flight `time.monotonic` intervals, all 44 workers of a
  1,537-flight solve stopped together mid-sweep for ~8 s: a generation-2 garbage collection of the
  parent heap (8.54 s; 19 collections, 27 s over four rounds). The static split hid most of it
  behind pipe buffers. `run_sweep` now holds the collector off while it dispatches and merges, and
  each worker's first send is the head of its queue. Before attributing a sweep's wall-minus-work
  gap, time flights and parent GC (`experiments/colgen_four_round.py --resources` records both).
  Files: `freespace_sim/planner/colgen/pricing_pool.py`, `experiments/colgen_four_round.py`.

- 2026-11-11T22:40Z [TOOL] Same PR: per-flight pricing time predicts the next round poorly
  (Pearson 0.47–0.80 on a captured run), so re-planning ownership from measured times gained ≤4%
  at 44 workers in replay, against ~16% for run-time tail stealing. Steal only the far end of
  pricing-order queues: longest-first queues collapsed the prefix completed by a mid-sweep
  deadline to almost nothing. Allocation wins are platform-specific: label `np.empty` cut macOS
  pricing 15.8% and worker memory 3x but Linux job peak memory not at all (lazy calloc). On Linux each
  spawned worker reported `ru_maxrss` ~4.7 GB (about the parent's size) while the whole 45-process
  job peaked at 28 GB, so summed worker peaks are meaningless there; use Slurm MaxRSS. Files:
  `freespace_sim/planner/colgen/{pricing_pool,dp_kernel}.py`.

- 2026-11-12T00:10Z [CODE/TOOL] PR #151 review: a parent send to a BUSY pool worker can block. A
  worker reads its pipe only between messages, and a macOS socketpair held just 234 small
  `("release", …)` messages before `send()` blocked; the first stealing version sent one per steal
  to an owner still inside its up-front batch, which deadlocks the parent against that worker on
  large cohorts with few workers. Send only small, bounded messages to a busy worker (≤2 chunks of
  ids); anything that scales with a sweep goes to idle workers or after the merge. Files:
  `freespace_sim/planner/colgen/pricing_pool.py`, `tests/test_colgen_pricing_pool.py`.

- 2026-11-12T00:30Z [TOOL] Parent GC policy (`gc.freeze`): CPython 3.12 (SuperCloud) starts every
  interpreter with `gc.get_freeze_count() == 375` (immortal tuples, even under `-I -S`); 3.14 (Mac)
  starts at 0. A "leave GC alone if anything is already frozen" guard therefore passed every Mac
  test and silently never engaged on SuperCloud, wasting two A/B runs. Assert "frozen beyond the
  entry count", run GC tests on 3.12 too, and check `parent_gc_pauses` before trusting an arm.
  Also: xeon-p8 nodes differ ~20% in single-thread speed (identical setup 116 vs 144 s), so compare
  A/B arms within a node class (bucket by `solve_lp`) or by GC seconds, never by raw wall sums.
  CPython 3.14 (incremental collector) reacts differently: with the heap frozen, allocation-heavy
  parent code outside a GC-off window paid 774 collections of ~15 ms (11.9 s vs ~0 unfrozen) until
  #151's review fix moved the per-sweep message build under `gc.disable()`. Measure any parent GC
  change on BOTH interpreters, counting every collection, not just pauses of 50 ms or more.
  `gc.freeze()` also pins any garbage alive at that moment: GPU pricing's per-solve cycles were
  carried through every later solve (6→42 flight graphs alive) until `solve` collected first.
  Files: `freespace_sim/planner/colgen/{solver,pricing_pool}.py`, `tests/test_colgen_solver.py`.

- 2026-11-12T11:45Z [TOOL] PR (cut colgen route checking): two traps when shortcutting pricing's
  canonicalization. (1) The pre-check delay (hex-centre polyline) and the canonical delay (the
  builder's resampled centreline) differ in their last bits on ~50% of routes (Nov 8 replay,
  round 2). Reduced costs are ~1e4, so one ulp exceeds `_SCORE_EPS` (1e-12) and tie-breaks read
  the canonical bits: a shortcut must reproduce the canonical number, never reuse the provisional
  one. (2) `column_claims` stores whatever rows it returns in the graph's certificate cache,
  reused rows included, so a checker that calls it again reads its own input back and always
  agrees. An oracle must hide answer-neutral caches that store returned values
  (`pricing._without_claim_certificates`). Files: `freespace_sim/planner/colgen/pricing.py`,
  `freespace_sim/planner/colgen/network.py`.

- 2026-11-13T19:30Z [CODE/TOOL] The master's Gurobi `Threads` default is machine-dependent: the
  process's granted physical cores, capped at 32 (12 on macOS), and 1 below 4 cores
  (`COLGEN_GUROBI_THREADS` overrides). The count changes the duals and the IP (exactly 2 threads
  is ~10% worse), so colgen runs are comparable only at equal `stats["gurobi_threads"]`. Do not
  "simplify" to Gurobi's `Threads=0`: it counts the whole node, not the Slurm grant, and ran 32
  threads in a 4-core job (largest LP 80.3 s vs 18.3 s on a whole node). Files:
  `freespace_sim/planner/colgen/master.py`.

- 2026-11-12T03:30Z [TOOL] Min-price dual selection (`min_price_duals`): barrier without crossover
  cannot solve an LP pinned to its own optimum at 1e-9 relative. The feasible slab is thinner than
  barrier's convergence tolerance, so it returned NUMERIC on 28/28 rounds of two full 1,537-flight
  solves (homogeneous barrier failed on some rounds too) although the pin was feasible (exact
  optimum within 5e-7 of the master's barrier z*). Use dual simplex for any second-stage LP pinned
  to optimality. Separately, faster LP convergence did not mean a better answer: min-price duals
  cut pricing 33% and lifted the lower bound every round, but the sparser pool's final IP cost
  162,924 vs 156,616 (+4.0%; unproven at 600 s, its bound ≥161,934 is already +3.4%). Judge any dual-selection
  change by the final IP cost, not rounds or bound. Runs 20261112T024339Z-mpd44-spx-on1-dd1941,
  20261112T024408Z-mpd44-off2-433fee. Files: `freespace_sim/planner/colgen/{master,solver}.py`.

- 2026-11-17T23:50Z [TOOL] Zero prices cannot break pricing's ties. Every row below capacity has
  mu = 0 under any optimal duals (complementary slackness), and 92-96% of FULL rows are unpriced
  too because only violated rows are materialized, so pricing's geometric tie-break (hops,
  departure, lane, cell order) sends tied flights through cells the LP already uses. Min-norm duals
  made it worse: 8 rounds instead of 14, but the pool lost the same-delay alternatives the final IP
  needs (+7.9%, IP unproven at 600 s, bound >= 161,381 vs 156,584). Breaking ties by LP load
  (`emptiest_airspace_tiebreak`) fixed both: own duals 14 -> 5 rounds, 595 s -> 465 s, IP +0.02%.
  Judge any pricing/dual change by the final IP cost or its proven bound; time-limited re-solves of
  one pool differ by ~3%. Files: `freespace_sim/planner/colgen/{solver,params,master}.py`.

- 2026-11-17T23:50Z [TOOL] A different optimal vertex of the final LP (crossover instead of
  barrier) is not row-clean: it looked 91% integral but overloaded 35,482 lazy rows the barrier
  solution never touched. Re-run `add_violated_rows` until clean before reading integrality or
  rounding off any re-solved master LP. Files: `freespace_sim/planner/colgen/master.py`.
- 2026-11-18T00:48Z [TOOL] Persistent-worker collectors must report deaths already marked on shared
  channels to each new phase. Otherwise a known death becomes a full deadline wait when the prior
  collector has already consumed the sentinel. Report once per collector to avoid busy polling while
  earlier live flights finish. Reproduced by killing a worker, observing its exit, then starting a seed
  phase (PR #158). Files: `freespace_sim/planner/colgen/pricing_pool.py`,
  `tests/test_colgen_pricing_pool.py`.
