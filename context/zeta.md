# Shared Zeta search and standalone planning

`freespace_sim.planner.zeta` owns the route search shared by column generation
and the simulator's per-request planner. Full-radius, twelve-direction,
forward-only DP, Python, compact and native execution all use this package.
The production planner selection remains unchanged.

## Interfaces and ownership

| Component | Responsibility |
| --- | --- |
| `planner/zeta` | Connections, exact arrival clocks, union-priced histories, dominance, bounds, native indexing, geometry/timing caches and route search. |
| `planner/route_domain.py` | Shared physical corridor, endpoint lanes, walls and reservation-row identities/capacities. |
| `planner/route_geometry.py`, `route_cost.py`, `reservation_windows.py`, `route_numeric.py` | Single implementations of route translation, physical objective, reservation periods and exact summation. Both planners import them. |
| `planner/colgen/zeta.py` | Converts master columns to routes and route cost bounds to reduced-cost bounds, retaining the master's numerical improvement guard. |
| `planner/colgen/zeta_pool.py`, `zeta_solver.py` | Persistent pricing ownership, seed scheduling, LP/IP master and column-generation iterations. |
| `planner/zeta/planner.py` | One flight against the current ledger; normal simulator FCFS filing commits the result. |
| `planner/zeta/fcfs.py` | `run_fcfs` files one-way requests in FCFS order and audits row loads and claims. |

The core does not import `colgen`, construct `ColGenParams`, or start an LP solver.
`Route` carries waypoint/endpoint/departure choices, physical cost and immutable
reservation claims. `SearchSettings` supplies physical weights, tolerance and an
optional target cost. `search` returns a `SearchResult` with a feasible route,
physical-plus-reservation cost, a conservative lower bound and completion/work
information. Signed reservation prices are optional; every row is paid once.
Positive finite physical weights are required by the distance bounds.

Without a target, search seeks the best route. With a target and early return
enabled, finding a qualifying route can return incomplete; a no-improvement
proof refers only to that target. Caps and deadlines retain conservative bounds.
Numerical history-merge uncertainty remains explicit. The unadjusted floor is
retained separately so the CG adapter preserves its previous floating-point
bound arithmetic exactly.

Early-return column generation uses `ColGenParams.zeta_pricing_gain_stop`
(default `0.001` maximization-objective points per flight). If the full-price
upper bound on any route's reduced cost falls strictly below this value, pricing
can return `gain_bound`. An available improving column or an exact proof takes
precedence. A gain-bound exit is incomplete and its actual upper bound enters
the master's LP certificate. Use zero to continue to the master improvement
tolerance. The closest-first queue window controls search order separately.

Ordinary price bounds use one shared summation-error allowance for accumulated
positive charges, global negative credit and the canonical signed union. Prices
cancel before physical cost is added, with downward rounding at each operation.
If a finite allowance cannot be established, that bound becomes negative infinity;
caps and deadlines then remain incomplete with a conservative certificate.

`colgen` retains only `zeta.py` (CG objective/column adapter), `zeta_pool.py`
(persistent pricing workers), and `zeta_solver.py` (LP/IP and column-generation
scheduling). Search, geometry, bounds, caches and native compilation live in
`planner.zeta`; current callers import those modules directly.

CG callers use `colgen.zeta.price_zeta`; direct search callers use `zeta.search`
with `SearchSettings`, `Route` and `SearchResult`. The public CG adapter retains
its CG arguments and result type.

### CG runtime

`solve_zeta` stops on convergence within the history-merge allowance, then on the DP's LP gap
(`ColGenParams.lp_gap`, current LP against the certified Lagrangian bound), then on a
capped sweep that proposed nothing (`pricing_limit`), or on its time limit. A search left
open only by its history-merge allowance (`merge_uncertainty`) counts as settled; its
widened bound still enters the Lagrangian bound. Any remaining price-rounding uncertainty
stays incomplete even when the result also reports a merge allowance. Both cost and revenue gaps are recorded;
`gap_metric` selects the same threshold scale as DP.

With Gurobi, `--param min_norm_duals=true` selects optimal duals with the
smallest Euclidean norm of capacity prices. Both serial and pool pricing use
the selected flight and capacity duals. The round upper bound starts from the
objective of that same dual vector and adds the positive flight gain bounds.
Selection failure uses the ordinary LP duals. The round history records the
selection status and objective, and `result.real_dual_lp` exposes the ordinary
final-pool LP when the time budget permits it.

Pricing workers keep flight graphs between sweeps, rebalance owners longest-first from the
previous sweep's task times, receive only columns they lack, and may release least recently
priced graphs past `zeta_worker_cache_bytes`. Workers never collect garbage automatically:
they collect and freeze their heap once after setup and once after each sweep. The parent
waits for cleanup under the sweep deadline before sending another batch. None of this
changes pricing results.

`zeta_search_memory_bytes` sizes a per-search label threshold:
`bytes // zeta_pool.SEARCH_BYTES_PER_LABEL` labels (a tighter `ZetaOptions.max_labels`
stands). `zeta_pool.search_memory_bytes` sizes it from a worker's share of the memory limit:
`(0.8 * limit - parent_reserve) / workers - WORKER_BASE_BYTES - graphs`, where graphs is
`ceil(flights / workers) * GRAPH_RESIDENT_BYTES`. Cache eviction does not increase the search
budget because RSS changes cannot bound live object sizes. The
constants are measured (`.agent/zeta-runtime-main-20261120/README.md`) and must be
re-measured when label storage changes. `experiments.colgen_full_cohort` always applies it.
Best-first search checks its threshold between successor batches and may exceed it by one
batch (at most 12 labels for hex12 eager expansion, one for lazy expansion). This is an
estimated memory budget with headroom, not an operating-system RSS limit.
A capped search returns a valid incomplete bound and is counted per sweep
(`capped_searches`, `max_search_generated`).

Current code reads only captures made with current code. Graph pickles from the
prototype branch are not migrated; scripts that select frozen source keep running
against that source, and anything reused against current code is recaptured.

## Traversal for column generation

The default `traversal="best_first"` selects the partial route or deferred leg
nearest its destination among entries within 0.001 objective points of the
smallest pending floor, below the current cutoff. Equal distances use insertion
order. Stopping and certification use the smallest live bound across all entries.

The opt-in `forward_dp` traversal processes waypoints in forward topological order.
It can spend its expansion budget on partial routes before reaching a destination.
Keep it available for explicit comparisons; the CG measurements below do not
establish which traversal is faster for standalone planning.

### 100-flight forward-graph comparison (2026-11-20)

The comparison used main `c28a30aa` plus the then-unmerged price-rounding and compiled
arrival-bound patches. All arms used price snapping, arrival bounds, the same
forward hex12 graph and seed pool, turns strictly below 90 degrees, 12 workers,
50,000 expansions / 250,000 labels per call and a 300-second solve budget.
`target_cutoff` is the dependency patch's option to prune at the pricing target.

| Traversal | Target cutoff | Pricing seconds | Rounds | Expanded partial routes | Final capped calls | Reported gap |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Forward sweep | Off | 192.1 | 17 | 7,070,749 | 7 | 11.23% |
| Forward sweep | On | 144.3–164.4 | 16 | 3,294,881 | 3 | 9.70% |
| Best-first | On | 57.9–59.6 | 6 | 894,852 | 2 | 4.77% |

The cutoff and best-first arms each ran twice in mirrored order and reproduced
their work counts and outcomes exactly. Unrelated VM CPU load varied, so the
timings are indicative; expansion counts provide the more reproducible comparison.
All five solves served all 100 flights with no detected collision, capacity or turn
violations. Gaps cover the restricted graph and supplied seed pool.

On identical final-round inputs, best-first found an improving route for flight
2278 in 5,398 expansions; both traversals still capped on flights 2386 and 3098.
The sweep capped on all three. Thus best-first reduces capping but does not remove
it. These capped calls had feasible routes available, but neither found an improving
route nor proved that no improvement existed before the cap. A cap is not a denial
of service for that flight.

## Standalone FCFS

Use `get_planner("zeta", ZetaPlannerParams(...))`, or `sim.run` with
`cfg.planner="zeta"` and the same parameter object. `get_planner` applies the
normal itinerary wrapper; a directly constructed `ZetaPlanner` accepts one leg
and explicitly refuses round trips.

```python
from freespace_sim.planner import get_planner
from freespace_sim.planner.zeta import ZetaOptions, ZetaPlannerParams

planner = get_planner("zeta", ZetaPlannerParams(
    options=ZetaOptions(
        connection_mode="hex12", forward_cruise=True, traversal="best_first",
        backend="compiled", compiled_loop=True, native_state_index=True,
        expire_history=True, history_dominance=True, strong_history_dominance=True,
        compiled_history=True, arrival_snap_s=1.0, speed_fraction=0.05,
    ),
    max_air_overrun_hops=6,
    time_limit_s=10.0,  # per leg, including graph preparation; not the one-time native build
))
intent = planner.plan(request, ledger, cfg)
# The simulator/USS owns validation and commit; plan itself never mutates the ledger.
```

The default standalone options are `tuned_options()`: full pruning on the Cython native
loop, which needs the `zeta-native` extra (`uv sync --extra zeta-native`) and a C compiler.
`tuned_options(native=False)` keeps the same pruning on the pure-Python reference backend.
Native options are identical to those used by CG and require the compiled and
`zeta-native` extras plus a C compiler. Current domain support remains one cruise
level and, for hub endpoints, fixed terminal exit lanes with registered permanent
terminal walls. `ZetaPlanner.plan` refuses anything else before any work, naming the
zeta planner and the setting (`flight_levels_m`, `terminal_airspace_always_active`,
`fixed_exit_lanes`); `experiments.run` applies the same check once per run.

Before each search, the planner unions the live volumes **per flight ID**, then
counts how many flights use each row. It reads only volumes that can share a row
with the leg: the ledger's time/space buckets around the corridor waypoints and
endpoint footprints, over the departure-to-latest-landing window. On every row the
leg can claim, the result equals a whole-ledger count, so preparation follows local
traffic rather than ledger size. Cell capacity remains one; pad capacity
comes from the terminal registry. Only saturated rows are forbidden. Permanent
walls are geometry constraints, not dynamic occupants. Zero prices never stand
in for these occupancy constraints. Exact endpoint and ground-hold checks cover
itinerary parking/turnaround times; those checks depend only on the continuation
state, preserving history dominance. The ledger stays fixed throughout one call.

`last_result` exposes incomplete/deadline status even if a feasible route is
returned. A preparation timeout does not search against a partial reservation
map. Preparation checks the deadline between stages and volume conversions;
individual geometry operations are cooperative rather than preemptible.

## Optional cruise turn limit

`ZetaOptions(turn_below_90=True)` and production DP
`ColGenParams(turn_below_90=True)` (CLI `--colgen-turn-below-90`) restrict the
route domain. At every interior cruise waypoint, the incoming and outgoing
waypoint links must have a strictly positive dot product. The test uses exact
integer axial arithmetic (`planner/turn_rule.py`), so exactly 90 degrees and
reversals are rejected and straight continuations are kept. The first cruise
link, climb/descent and terminal lanes or customer stubs are not checked.
Forward-only cruise remains a separate option. Inside one `solve_zeta`, both
flags must agree.

Zeta labels carry an exact heading class. Classes group incoming links with
identical legal next links, and every history and dominance key includes the
class. Successor caches are keyed by heading, while geometry caches stay
shared. Supplied, imported and seeded routes are validated against the same
domain. A free shortest seed that already obeys the rule is reused before the
heading-aware seed search. Production DP needs no new state because its
dominance key already contains the predecessor cell. Certificates cover only
the restricted domain. GPU pricing refuses the option.

## Optional price rounding and target pruning

`ZetaOptions(price_snap=True)` searches on rounded prices: every positive price
below the column-generation epsilon (1e-6) and every negative price is withheld
from the search vector. Labels, floors, histories and the pruning cutoff all
live in that rounded space, so solver noise no longer splits paid-row sets.
Candidate routes are re-priced on the full prices; the reported column and any
early return use full-price reduced costs. The certified bound adds back the
withheld negative mass, rounded down; withheld positives need no correction. A
complete search that cannot decide the target under the full prices reports
`snap_uncertainty` (incomplete), as `merge_uncertainty` does. With nothing
withheld the search is unchanged.

`ZetaOptions(target_cutoff=True)` applies to early-return calls only. It prunes
at `min(incumbent, cut)` with `cut = target - withheld negative mass + largest
endpoint merge margin`, and exhausting below the cut finishes `no_improvement`.
Soundness never depends on the cut, because the bound is re-derived when the
search finishes; the two allowances only let that exhaustion certify. Without
the merge-margin term, merge-guarded proofs became `merge_uncertainty`. Only
`traversal="forward_dp"` changes; best-first already expands in floor order.

Measured on actual100 with the turn limit on (2026-11-20): best-first radius240
with rounding narrowed the certified gap from 11.6% to 8.5% with 44% fewer
expansions; the forward sweep ran 17 rounds instead of 5, because Zeta stops
only when a sweep finds nothing, and the cut halved its expansions. Production
DP does not use price rounding (`context/HISTORY.md`).

## Optional completion bounds

`ZetaOptions.completion_bounds` adds certified lower bounds on the cost a label
still has to pay; all are off by default. Of the four, `"arrival"` is the one
that has earned its cost: `"resource"`, `"selected"` and `"crossing"` rebuild
price tables every LP round and changed no search outcome on the saved calls.

Every completion reserves its destination endpoint at some landing time. From a
label's clock, its remaining distance and its remaining length budget, the
arrival bound derives the possible landing window. For each landing-time slice
it takes the destination prices that landing must pay, minus rows the label has
already paid, and adds the least air cost of landing that late: a cruising
aircraft cannot hover, so a later landing needs a longer flight. The cheapest
slice is added to the label's sunk cost (`context/figures/zeta_arrival_bound.png`).
The price-independent window geometry is cached on the graph; a new price
vector only re-sums the destination rows.

The compact and native loops evaluate non-terminal labels with a numba kernel
over table-row ids (`ArrivalBound.floor_ids`, after `CompletionBounds.bind`
packs each row's slice once per search). It rounds every operation exactly as
`ArrivalBound.floor` does, so both return bit-identical values; the tests
compare them at every prefix of every enumerated route. Terminal labels and the
reference search use `floor`.

Measured 2026-11-20 on 10 saved hard calls (turn rule on, no price rounding,
50k-expansion cap): the compiled floor took the arrival arm from 36.2 to 24.4 s
(forward12) and from 41.2 to 28.2 s (radius240) with identical search outcomes
(1.35M floor calls compared bit for bit). The bound itself still costs 29-32 %
more wall than no bound on these mostly capped calls, and turns one capped call
per mode into a proof. In full column generation on 100 actual flights (turn
limit and price rounding on, 700k-label cap) the bound halved pricing work:
813 s instead of 1724 s, with the same LP trajectory, final cost and bound.

### Reverse distances and arrival pruning

Set `hub_distance=true` to use reverse Dijkstra on the flight's directed corridor
for each destination waypoint. Distances use downward-rounded micrometres.
The bound applies the current call's arithmetic allowance and falls back to the
ordinary distance estimate for unsupported geometry or an interrupted build.
It supports hex12 and compatible full-radius graphs up to two pitches.

With the compiled best-first backend, `arrival_pruning=eager` prepares the
arrival bound before search. It strengthens pruning and the reported bound while
preserving distance-based queue order. Pair it with `hub_distance=true` for
Dijkstra order. `arrival_pruning=lazy` starts the same search and attempts setup
after `arrival_pruning_after` expansions (default 128). Pending labels, deferred
legs, histories, work caps and the original deadline carry through activation.
The default `arrival_pruning=off` retains the existing behavior of
`completion_bounds`, including arrival in the queue order when explicitly selected.

### Prepare and reuse geometry

The FAA cohort runner checks the persistent cache before starting a Zeta solve.
It prepares missing records for enabled features and pins the resulting
selection of records for the run. The default store is
`$XDG_CACHE_HOME/congestion-utm/zeta`, or `~/.cache/congestion-utm/zeta`.
Set `offline_cache_dir` to share a particular store between runs.

| Data | What identifies a record | When it is used |
|---|---|---|
| Directed cruise leg and footprint | Source and target hex, grid dimensions, cruise altitude, altitude bands, box dimensions and nominal speed | Constructing or checking an edge during seeding and pricing |
| Reverse-Dijkstra distances | Allowed cells, directed offsets, pitch and destination hexes | Looking up shortest remaining metres when ranking a partial route |
| Unpriced landing template | Spatial graph, endpoint geometry and destination row identities, route length budget, speed range, time grid and landing dwell | Binding the actual departure window and pricing its possible landing periods |

A later departure or a different demand seed can reuse all three when these
inputs match. A wider permitted speed range can rebuild just the landing
template. A new cohort can reuse individual directed legs from earlier flights.
Records are versioned by simulator source and numerical runtime. The store must
be trusted because the flight records use Python pickle.

```sh
uv run python -m experiments.prepare_offline_flights \
  --input experiments/worker_seed_full_input.json --count 100 \
  --workers 4 --output results/zeta-cache-100

uv run python -m experiments.colgen_full_cohort \
  --input experiments/worker_seed_full_input.json --count 100 \
  --pricing zeta --workers 4 --out results/zeta-100.json \
  --param gap_metric=revenue --zeta-option hub_distance=true \
  --zeta-option arrival_pruning=eager \
  --zeta-option offline_cache_dir=results/zeta-cache-100
```

The standalone preparation command can prewarm all three kinds in advance.
Both commands accept the same parameter and geometry overrides. For an on-demand
control, use `--no-offline-precompute` without specifying a cache directory.
With an explicit store directory, that flag reads matching records from any
cohort already prepared there. Supply the view directory from a preparation
report to restrict reuse to that selection. Both paths are read-only during
pricing, and missing records use the existing on-demand builders.

`offline_prepare_s` measures the entire offline check and fill, including
any wait for another writer. `offline_cache` reports hits and misses per
kind. Both `solve_s` and pricing wall time start after this phase. The
full solve includes worker startup, loading records, live route checks, binding
the actual clock and applying current LP prices. When shifting a landing
template would change a numerical boundary, the worker computes that window
on the actual clock. `entry_to_audit_s` records elapsed time from entry to
completion of the external schedule audit, including offline preparation.

In the December 8 fixed-price study with 12 fresh workers per observation,
on-demand and prepared storage agreed on routes, claims, bounds and search work
in all 5,600 calls. For 400 flights, first-round pricing with eager arrival
pruning took 51.92 s on demand and 42.68 s prepared. Building the 400-flight
cache took 56.56 s and 783 MB. In the round-23 replay, prepared Dijkstra alone
took 66.38 s with 68 expansion caps. Adding eager arrival pruning took 71.82 s
with 50 caps and reduced the gap between the entering LP objective and the
round upper bound from 0.033481% to 0.027691%. These timings cover the tested
prototype and exclude offline preparation from pricing time.

### FAA400 full solves on a second demand seed

On the first 400 outbound requests in FCFS order from FAA Wing/Zipline demand seed 1, PR #171
used **96.6% less wall time in pricing** and **94.0% less wall time for the full solve**
relative to its base. Both runs started with the same 13,989 seed columns. The base used its
existing Zeta search and ordinary LP duals. The PR used closest-first ordering and the
0.001-point gain stop, reverse Dijkstra, eager arrival pruning, minimum-norm LP duals and
prepared geometry. The comparison measures their combined effect.

| Seed 1, 400 flights | Base `a94f1486` | PR `c0ad9724` |
|---|---:|---:|
| Pricing wall time (s) | 1,593.16 | 53.73 |
| Full solve wall time (s) | 1,729.21 | 103.34 |
| Full command including startup, warm-up and external audit (s) | 1,734.38 | 108.26 |
| Pricing rounds | 30 | 2 |
| Stopping reason | `max_iterations` | `lp_gap` |
| First-round pricing wall time (s) | 60.21 | 29.39 |
| First-round expansions | 3,554,139 | 506,221 |
| Expansions across rounds | 247,731,359 | 1,365,849 |
| Pricing calls stopped by a search cap | 1,647 | 5 |
| Flights served | 400 | 400 |
| Final LP objective (higher is better) | 3,988,940.81 | 3,988,871.98 |
| Certified maximization upper bound | 4,000,000.00 | 3,990,108.09 |
| Final integer objective (higher is better) | 3,988,237.73 | 3,988,093.51 |
| Final LP gap to the certified upper bound | 0.27725% | 0.03099% |
| Integer gap to the same bound | 0.29492% | 0.05051% |

Over the first two rounds, pricing took 101.76 s on the base and 53.73 s on the PR (47.2%
less). The full-solve difference also includes the 28 additional rounds on the base. With the
stronger upper bound the PR met the target at round two. The base returned a feasible integer
objective 144.22 points higher after 30 rounds. All cap exits were at 100,000 expansions.
Neither run exhausted all flight searches. Both PR rounds used the selected minimum-norm duals.

Building the seed-1 cache took 66.70 s from command start to exit and wrote 845 MB. The first
PR run therefore took **174.97 s** with preparation, startup and audit, versus **1,734.38 s**
on the base (89.9% less elapsed time). Later runs can reuse the prepared files.

Each configuration ran once in a fresh process on an Apple M1 Ultra with 12 pricing workers and
12 Gurobi 13.0.2 threads. The base ran first. Native binaries were compiled before timing. Full
solve time includes graph creation, seeding, all master and pricing rounds, final IP and the
internal audit. Both arms used the same 12-direction graph, turn limit, nominal seeds, price
snapping, 100,000-expansion and 250,000-label limits, and 0.1% maximization LP-gap target. All
400 selected intents were accepted in both runs, with zero collisions and capacity violations.
Timing uncertainty across repetitions and seeds is unmeasured.

The demand generator at `40c25e9e` used the `density_faa_wing_zipline` scenario and 1,200
seconds of demand. Regenerating seed 0 reproduced the original input byte for byte. Seed 1
preserved the 182 terminals and changed all 400 selected requests. The full seed-1 input
SHA-256 was `9fe03cd8f3b84ad7540b262d93762fb8a4841b235c8b0b924732021e44f7950b`.

[Per-round measurements](../analysis/colgen/zeta_faa400_seed1_rounds.csv) include the entering
LP objective, best upper bound, pricing time and work counts.

## Comparing fleet policies

```sh
uv run python -m analysis.colgen.zeta_prototype --arm zeta_fcfs \
  --case crossing --flights 2 --distance-cells 2 --workers 0 \
  --radius 480 --fcfs-leg-seconds 10 --out results/zeta-fcfs.json
```

Use the existing `--arm zeta` for column generation. Every connection, history,
cache and native option also applies to `zeta_fcfs`, which calls
`freespace_sim.planner.zeta.fcfs.run_fcfs`. FCFS processes requests in
`FlightRequest.sort_key()` order. Requests cannot be priced in parallel against
stale copies of the ledger; the CG arm retains its persistent pricing pool.

FCFS certificates are **per leg with earlier filings fixed**, not fleet LP lower
bounds. `--fcfs-leg-seconds` is a per-leg budget; the CG `--seconds` budget covers
its whole solve. The harness reports this distinction and independently audits
physical conflicts and full-volume row capacities. Compare matching domains:
full480+FCFS with full480+CG, or forward12+FCFS with forward12+CG. If fixed seeds
contain longer links, disclose them in the certificate scope for each arm.

### Captured 100-request radius240 FCFS trial (2026-11-18)

The original captured first 100 requests were filed with all connections within
240 m (18 offsets at 120 m pitch), no forward restriction, and no CG seed pool.
The process refused all CG imports. Native state/history/coverage helpers and
both guarded history merges were enabled; 50k expansions / 250k labels and a
5 s per-leg deadline, with the unchanged 1 s snap/5% speed allowance and 4 s
buffered reservation rows. Captured physical cost weights remained ground 1 / air 3.

- 98 accepted; flights 330 and 1454 timed out without a route. All collision,
  capacities, reconstructed claims and radius audits passed. No selected route
  revisited a waypoint; the search domain itself permits backward links.
- Search 277.932 s; FCFS with claim audit 282.882 s; complete guarded process 294.891 s,
  including 8.297 s cold native compilation and 2.025 s separate kernel warmup.
  Peak process-tree RSS 0.708 GiB.
- Accepted-route cost 2725.748287; including two 10,000 denial penalties,
  objective 22725.748287. Certificates: 2 optimal, 59 numerical allowances,
  39 deadlines (37 retain feasible routes). Maximum merge allowance 0.000102 cost
  units; no small-gap guarantee for deadline results and no fleet lower bound.
- 1,771,720 expanded / 2,446,913 generated histories / 7,072,008 edge evaluations.

The earlier full480 trial also accepted 98, at cost 1002.364407. It is a historical
reference from before the signed-price fix, not a fresh matched timing control.
This radius240 trial does not establish a runtime or cost benefit.

Frozen source, input checks, progress and audits are in the local, untracked
`.agent/zeta-fcfs240-20261118/` folder. The figure can be regenerated with
`fig_zeta_fcfs240("context/figures/zeta_fcfs240_20261118.json")` from
`context/figures/make_figures.py`.
