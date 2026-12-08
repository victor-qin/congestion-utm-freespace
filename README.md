# freespace-sim

A **strategic-layer UTM (drone traffic management) simulator** that demonstrates the
[ASTM F3548-21](context/F3548-21.pdf) strategic-deconfliction policy under **first-come-first-serve
(FCFS)** allocation, in **continuous free space** — no grid. It is the free-space sibling of the
hex-grid `congestion-demo-real` project: same research question (how does FCFS airspace reservation
congest as demand grows?), but trajectories are planned in continuous 3D + time and previously
committed reservations are treated as space-time obstacles.

Scope is **strategic pre-flight coordination only**. Tactical simulation (wind, position
uncertainty, conformance) is deferred to a future BlueSky integration.

## How ASTM F3548-21 maps onto the code

| ASTM concept | Code artifact |
|---|---|
| 4D volume (3D shape + `[t_start, t_end)`) | `Volume4D` ([volumes.py](freespace_sim/volumes.py)) |
| Trajectory-based operational intent (overlapping corridor boxes) | `build_corridor` → `list[Volume4D]` |
| Area-based operational intent (hover cylinder) | `hover_reservation` |
| Conflict = spatial ∩ temporal (§3.2.8) | `volumes_conflict` ([conflict.py](freespace_sim/conflict.py)) |
| Strategic conflict detection (method not prescribed) | pluggable `Planner` ([planner/](freespace_sim/planner)) |
| FCFS within a priority level (§4.2.5) | `FCFSMechanism` ([mechanism.py](freespace_sim/mechanism.py)) |
| Operational-intent states (§4.4) | `IntentStatus` ([types.py](freespace_sim/types.py)) |

The core invariant: **committed volumes of different flights never overlap in 4D**. `verify.py`
re-checks it after every run, and `sim.run()` asserts it, so every experiment self-validates.

## Quickstart

Experiments are a three-stage pipeline joined through saved run folders on disk — **define** a scenario,
**execute** it, **read out** artifacts — composed with plain shell (see [Experiments](#experiments)).

```bash
uv sync                                 # installs numba too (default-group), so A* gets the compiled kernel
uv sync --extra gurobi                  # ONLY for `--planner colgen`, which now defaults to the Gurobi backend
uv run --extra dev pytest -q -m "not slow"   # full suite; pytest lives in the `dev` EXTRA, which uv sync does not install

# EXECUTE one named scenario → a complete, reloadable run folder (the folder path is the last stdout line):
FOLDER=$(uv run python -m experiments.run --scenario dallas_hub_2uss --planner astar_shortcut | tail -1)

# READ OUT artifacts from that saved run (no re-simulation):
uv run python -m experiments.readouts.replay        "$FOLDER" --open   # scrub the timeline, colored by USS
uv run python -m experiments.readouts.figures       "$FOLDER"          # snapshot / heatmap / 3D-GLB
uv run python -m experiments.readouts.uss_breakdown "$FOLDER"          # per-operator table + bars

# Compose sweeps / comparisons as pure shell (loop the run box, then a cross-run readout):
bash experiments/batch/lambda_sweep.sh demo            # λ×seed sweep → congestion curve
bash experiments/batch/compare_planners.sh demo        # several planners → comparison table
```

> **Planner speed:** the default planner is `astar` (A\* on the hex lattice) — fast and 0-denial on the
> metro scenarios. Pass `--planner astar_shortcut` for tighter berths (solver-free),
> `astar_heading_shortcut` for its exact-heading fast-path A/B arm (byte-equivalent
> `OperationalIntent` values after excluding runtime `solve_time_s`), or
> `astar_batched_shortcut` for the route-changing turn-batched A/B arm. Use
> `astar_milp_shortcut` for headline-quality MILP refinement (~1–5 s/flight).

## Architecture

```
freespace_sim/
  types.py        FlightRequest, OperationalIntent, IntentStatus, DenialReason
  config.py       SimConfig — every knob (geometry, kinematics, cost weights, budgets) as defaults
  scenarios.py    ScenarioSpec + DemandSpec + SCENARIOS registry — named worlds → (SimConfig, demand)
  demand.py       DemandModel: UniformPoissonDemand (1+ USS) · HubVoronoiDemand (geographic hubs)
  geometry.py     FCL-backed BoxSpec / CylinderSpec (oriented 3D box, vertical cylinder)
  volumes.py      Volume4D + the corridor / hover builders (the build-then-check contract)
  conflict.py     volumes_conflict() — temporal prune then exact FCL 3D collision
  ledger.py       ReservationLedger — time-bucketed FCL broadphase (commit / query)
  planner/        pluggable planners (see below), sharing one cost model
  mechanism.py    FCFSMechanism (commit the first conflict-free plan; later flights yield)
  sim.py          run() — the FCFS event loop (+ optional live progress reporter)
  metrics.py      per-flight rows + aggregate rollups (delay / detour / utilization / solve time)
  runs.py         save_run / load_run — full self-contained, replayable run folders
  verify.py       the post-run no-inter-flight-conflict invariant
  viz.py          top-down snapshot, congestion heatmap, 3D trimesh scene, delay histograms
  viz_html.py     standalone HTML replay (scrub / step / hex-grid toggle / dashed origin→dest)
```

Configuration is **override, not edit**: `SimConfig` is a frozen dataclass of defaults; an
experiment customizes a run by constructing `SimConfig(region_size_m=..., lam_per_hour=..., ...)`.
You never edit `config.py` to run a different scenario.

## Planners

All implement one `Planner` protocol and minimize the same cost model (distinct weights for ground
delay vs air detour vs air hold vs altitude change), so they are directly comparable. All but the
last plan one flight at a time, in FCFS order, against whatever the earlier flights already
reserved; `colgen` instead solves the whole schedule at once.

| name | strategy |
|---|---|
| `straight` | direct path + departure time-shift into a free slot (deny if space is blocked) |
| **`astar`** (default) | A\* on a fixed hex lattice (pitch = speed·dt); ground delay + reroute + hover |
| `milp` | MILP trajectory optimization (Richards & How big-M); continuous multi-altitude band, shared-terminal + pad-capacity aware |
| `astar_milp` | A\* picks the homotopy + delay; a homotopy-locked MILP refines the geometry as a fast LP |
| `astar_shortcut` | A\* + a deterministic greedy shortcut pass — solver-free berth tightening |
| `astar_heading_shortcut` | `OperationalIntent`-equivalent legacy ordering; skips same-heading probes only when reservation sampling is exactly unchanged (the run config retains the distinct public planner name) |
| `astar_batched_shortcut` | experimental A\* shortcut: seed at 3D turns, then batch maximal straight runs for A/B evaluation |
| `astar_milp_shortcut` | the sandwich: A\* → shortcut → MILP → shortcut. Pre-shortcut speeds MILP gap-certification; post-shortcut crosses residual lock slack + halves the knots |
| `zeta` | opt-in [finite-waypoint Zeta search](context/zeta.md), shared with experimental CG; full-volume reservation claims, FCFS, one cruise level |
| `colgen` | **whole-schedule** column generation (Balakrishnan–Chandran): a route is a column, the master is a set-packing LP over them, pricing is an exact label DP per flight. Single flight level; needs `terminal_airspace_always_active` for hub endpoints |

`colgen` is not FCFS — it optimizes every flight jointly, so it answers a different question from the
rest of the table ("what is the best schedule" rather than "what can this flight get, given the
others"). **It needs Gurobi**: `--colgen-solver` defaults to `gurobi`, so `uv sync --extra gurobi`
and a real licence are prerequisites and a run without them fails at startup naming the missing
extra. That is deliberate rather than incidental — the two backends return different optimal dual
vertices on a master this degenerate, so the old silent fall-back to HiGHS changed the answer, and
HiGHS additionally runs the final IP cold because `scipy.optimize.milp` takes no incumbent. Pass
`--colgen-solver highs` to opt out, or `auto` for the old fall-back. Note the PyPI `gurobipy` wheel
ships a size-limited trial that imports fine and only fails at `optimize()`, so verify by solving a
model rather than by importing the module.

Column generation now runs an eager restricted-master IP after every pricing round, with a
30-second native search budget and the previous feasible schedule as its MIP start. The LP
stopping tolerance is 0.1% (`--colgen-lp-gap 0.001`). Set
`--colgen-iteration-ip-time-limit 0` to use rounding/LNS instead. The final IP has its own budget.
Experimental `--colgen-cheap-pricing` searches the best-ranked departure/lane root first;
full pricing runs every five rounds, on stagnation, and on the last round. Only full sweeps
can update the global bound or certify convergence. This option changes the generated pool.

`--colgen-max-air-overrun` controls the route allowance (six extra lattice hops by default),
`--colgen-workers` controls pricing processes, and `--colgen-seed-ladder` controls the initial
later-departure alternatives. `--colgen-warm-start astar` imports an FCFS schedule;
`--colgen-no-nominal-seeds` can use those imports in place of nominal initialization.
`--colgen-time-limit`, `--colgen-ip-time-limit`, and `--colgen-ip-reserve` control the
whole solve, final IP search allowance, and time reserved for the final IP stage.

Initialization defaults to nominal routes. `--colgen-worker-seeds --colgen-workers N`
builds them on persistent CPU pricing workers. Alternatively, `--colgen-initial-routes astar`
runs serial FCFS A* with airborne holds disabled, imports valid routes, and builds nominal
fallbacks only for missing imports. It uses the solve's cost weights, normal later-departure
alternatives and ground-delay capacity repair; pricing keeps its full original route domain.
This option runs inside the solver budget and reuses its graphs. Cutoffs are checked between
FCFS flights and imports, so one atomic flight search can overrun the cutoff. Initialization
timeouts are reported without a pricing certificate. The worker-seeding flag applies only
to nominal initialization; pricing can use workers with either choice. The separate legacy
`--colgen-warm-start`, `--colgen-no-nominal-seeds`, and provided-ladder controls cannot be
combined with A* initialization. No cost weights or planner defaults change.

An optimal final IP certifies the generated pool; global quality bounds also require pricing.
Read `planner_stats.json` for termination, gaps, and per-stage times. Whole-schedule solve time
is amortized across flights in `index.parquet`, unlike the actual per-flight timings of FCFS.
The [column-generation guide](context/colgen.md) explains the model, certificate reuse, defaults,
and measured results. [Reusable benchmark tools](analysis/colgen/README.md) capture and replay
pricing work; dated local experiment history belongs under ignored `.context/`.

## Experiments

Three composable stages, joined through saved run folders on disk — so analysis never re-runs the sim,
and the demand pattern / USS count is a property of the **scenario** (reused by every stage for free):

**1. DEFINE** — a `ScenarioSpec` is a named *world* (region, horizon, λ, planner, demand pattern). The
registry in [`scenarios/`](freespace_sim/scenarios) ships `metro_uniform` (1 USS), `metro_2uss`
(2 USS, uniform), `dallas_hub_2uss` (2 USS, geographic hub-and-spoke), `colgen_test` (a small
congested eight-hub world sized for whole-schedule optimization), and the four explicit density
worlds below. Any field is overridable.

**2. EXECUTE** — `experiments.run` runs **one** scenario and persists it (no plots). Sweeps and
comparisons are pure-shell loops over it, joined by a shared `--tag`:

```bash
uv run python -m experiments.run --scenario dallas_hub_2uss --planner astar_shortcut --tag demo
uv run python -m experiments.run --scenario metro_2uss --demand hub --uss a b --hubs 5 15 --lam 240
```

A*, Zeta* and column generation report `search_s` by default in `summary.json` and the
comparison table. It starts after input preparation and warm-up. Parallel A* also waits for
its workers before timing search. Column generation counts its production pricing pool inside
the solve. `wall_seconds` records inclusive simulation time. Use `--no-phase-timing` to skip
the benchmark warm-up on a scenario run. The fixed-input FAA runner reports the corresponding
solve interval as `solve_s`.

The density matrix has four canonical recipes:

| scenario | operator mix |
|---|---|
| `density_faa_wing_zipline` | FAA-filing Wing/Zipline-type traffic |
| `density_future_wing_zipline` | far-future Wing/Zipline-type traffic |
| `density_faa_wing_zipline_amazon` | FAA-filing Wing/Zipline plus Amazon traffic |
| `density_future_wing_zipline_amazon` | far-future Wing/Zipline plus Amazon traffic |

In these scenarios λ counts outbound delivery missions. Each outbound is paired with a return, so the
expected number of flight legs is twice the outbound count. Mixed scenarios use two distinct USS
instances (`wing_zipline_uss` and `amazon_uss`), with independent demand streams and operator-specific
service radii and scheduling leads. The canonical density runs generate outbound demand over 30 minutes
inside a two-hour planner envelope used to size the scheduling machinery. That envelope is not a cutoff:
every generated request is processed, and the realized simulation runs from the first flight activity
through the final landing without diluting the reported hourly demand rate. Run the complete matrix with:

```bash
bash experiments/batch/density_matrix.sh paper 0 1 2
```

**Scheduling-lead arms.** FCFS order is `(t_request, flight_id)` and the density scenarios derive
`t_request = t_departure − lead`, so filing further ahead moves a flight earlier in the queue at the
same desired departure. Ground delay is measured against `t_departure`, so the lead is never itself
charged as delay — the whole effect is queue position. Each arm re-cuts a mixed world with **one**
operator's lead replaced while the other holds at its default, so the arm isolates that operator's
queue position against an unchanged competitor. The ladder is operator-agnostic — 8 minutes is
Wing/Zipline's own lead and 30 minutes is Amazon's — so the same three rungs mean "file like
Wing/Zipline", an intermediate, and "file like Amazon" for either side:

| scenario suffix | varied operator | lead |
|---|---|---|
| `_azlead08m` / `_azlead15m` / `_azlead30m` | Amazon | `N(480, 90)` / `N(900, 150)` / `N(1800, 300)` s |
| `_wzlead08m` / `_wzlead15m` / `_wzlead30m` | Wing/Zipline | `N(480, 90)` / `N(900, 150)` / `N(1800, 300)` s |

on each of `density_faa_wing_zipline_amazon` and `density_future_wing_zipline_amazon` — twelve arms.
The two sweeps share a pivot: **`azlead30m` and `wzlead08m` are both operators at their defaults, so
they are the same recipe under two names** — run one, not both. Together the arms trace a path from
`azlead08m` (both at 8 min, Amazon's advantage removed) through that pivot (the status quo) to
`wzlead30m` (both at 30 min, Wing/Zipline caught up).

Unlike the base worlds, the arms pin the request clock to a fixed 3600 s preroll
(`request_clock_offset_s`) instead of shifting by the realized preroll. That matters: the realized
shift is a max-order statistic over the lead draws, so without pinning it, changing a lead translates
*every* flight in absolute time. With it pinned, all twelve arms of a world share a byte-identical
flight set and byte-identical desired departures, and only the varied operator's filing times move —
so arms can be differenced flight-by-flight, not just in aggregate. Consequently `azlead30m` is *not*
byte-identical to `density_*_wing_zipline_amazon` (it is that world rigidly translated); run it fresh
as the reference arm rather than reusing archived base-world runs. Compare arms under
`--mode sequential` or `--mode exact`; `relaxed` is result-affecting and would confound them.

`_density_scenario` takes `wing_lead_s` and `amazon_lead_s` directly, so ad-hoc combinations (both
leads at once, or a lead on a single-operator world) are one call away. Note that shifting the mean
lead of the *only* operator present just translates every filing equally and leaves FCFS order
untouched — the contrast is only meaningful when a second operator holds still.

**Round trips are ONE flight.** A delivery that returns to its hub is a single `FlightRequest` with
`return_to_origin=True`, planned by `planner.itinerary.ItineraryPlanner`: it plans the outbound, reads
the arrival that actually happened, and departs the return from there. A return can therefore never be
scheduled before its own aircraft is back — the property is structural, not checked.

It replaced a scheme that filed the return as a *separate* request whose departure was a straight-line
estimate of the outbound's arrival, ignoring its ground delay, air hold and detour. Under congestion
that estimate is wrong in one direction: on `density_faa_wing_zipline_amazon`, **80%** of returns were
filed to depart before their outbound had touched down, and **every one** of the 2551 before its pad
cleared (median 57 s early, worst 471 s), with the slip correlating 0.999 with the outbound's total
delay — so it failed hardest exactly where congestion was worst.

The arrival is the moment the **landing column clears** (`touchdown + pad dwell`), not the last
centerline waypoint: the corridor stops at the column's *edge* at cruise altitude and the descent
inside is flown but unreserved, so anchoring on the waypoint launches the return `climb_time_to(z_land)`
before its own aircraft is down (16.7 s at the density scenarios' 100 m level). The aircraft then holds
its pad for the whole turnaround — `cfg.turnaround_s`, or longer if the return is held — as a low
ground box, so no one may land on top of a parked drone while another flight may still overfly it. See
`context/figures/itinerary_reservation.png`.

The two legs are **chained, not searched jointly**: leg 2 is planned against leg 1's outcome. A joint
search would need a leg dimension in the A* state that the compiled kernel, the fixed-lane gates and
the heuristic's admissibility corrections all key off. Leg 2 is not deconflicted against leg 1 — they
are the same aircraft.

**Per-flight planners only.** A whole-schedule planner (`colgen`) prices one path per flight, so an
itinerary would be solved as its outbound alone and be indistinguishable in the output from a one-way
delivery; `run_batch` refuses it rather than dropping the return silently. `get_planner` wraps every
per-flight planner, and `AStarPlanner.plan` / `SIPPPlanner.plan` raise if a round-trip request reaches
them unwrapped.

**3. READ OUT** — standalone consumers that load saved data (never re-simulate):

| readout | scope | from | produces |
|---|---|---|---|
| `readouts.replay` | per-run | a run folder | `replay.html` (scrub, colored by USS) |
| `readouts.figures` | per-run | a run folder | snapshot / heatmap / 3D-GLB (`--uss` slices) |
| `readouts.uss_breakdown` | per-run | `per_uss.parquet` | per-operator table + bar chart |
| `readouts.histograms` | per-run | `flights.parquet` | delay / delay-% / delay-source distributions |
| `readouts.curve` | cross-run | `index.parquet` | congestion curve vs λ (filter by `--tag`/`--scenario`) |
| `readouts.compare` | cross-run | `index.parquet` | comparison table (group by `--by`, default planner) |

Distributions are a *single-run* property, so `histograms` is per-run; the **shell** owns multiplicity
— `lambda_sweep.sh` loops `run`, feeds each folder to `histograms`, and collects them under the sweep
folder. The only genuinely cross-run readout is `curve` (a *trend* needs many points), which reads the
index the loop populated.

**Orchestration** lives in [`experiments/batch/`](experiments/batch) (`lambda_sweep.sh`,
`compare_planners.sh`, `density_matrix.sh`, `replay_demo.sh`) — plain shell composing the run box + readouts.
(`compare_optimizers.py` stays standalone: it's a planner micro-benchmark on hand-built obstacles, not
the demand pipeline.)

Every run folder is self-contained (`config.json`, `experiment.json`, `scenario.parquet`,
`trajectories.parquet`, `reservations.parquet`, `flights.parquet`, `per_uss.parquet`); runs launched
through `experiments.run` also carry `scenario_spec.json`, the resolved post-override recipe, so the
world is reproducible from the folder alone. A row is
appended to `results/index.parquet` (with `scenario`/`tag`/`demand`/`n_uss` columns) for cross-run
readouts. **Per-run** readouts (`replay`/`figures`/`uss_breakdown`/`histograms`) write *into* the run
folder (or a collecting `--out-dir`); the **cross-run** `curve`/`compare` describe a run *set*, so they
write into `results/sweeps/<tag-or-scenario>/` (stable per label — re-running refreshes in place).

## The replay viewer (`replay.html`)

A standalone webpage (no server) that plays the reservations back like a video:

- **Play / pause** and a **scrub slider**; **⏮ / ⏭** step one timestep (`dt`); **← / →** keys too.
- **Altitude readout** (multi-level runs only) — a fixed 13 px screen-space label, never scaled by the
  view (`LABEL_PX` in `viz_html` is the knob; the declutter grid derives from it, so the two cannot
  drift apart). A drone is labelled only when its label footprint does not overlap another drone's,
  including across neighboring grid cells; dense regions therefore stay clean and zooming in annotates
  everything (1% of drones labelled at fit on a 28k-flight run, 93% by 8×, 100% by 16×).
- **Terminal columns and their exit lanes** — a permanent (always-active) terminal airspace draws as
  an amber no-fly disc at its column radius, with a fine ring at `volumes.exit_radius`, where the hub's
  *reserved* lanes begin. The ring may sit inside or outside the column according to the terminal's
  configured corridor overlap. With the default flush geometry its separation is `corridor_width/2`
  (0.4 px at fit on a 60 km region), so it is drawn only once zoom makes it distinct from the column.
- **Zoom / pan** — scroll to zoom at the cursor, drag to pan, double-click to zoom in, `0` to fit
  (also `+` / `−` and the on-screen buttons). 1–64×, clamped so the region can't slide off-screen.
- **Hex-grid toggle** — overlays the exact lattice A\* searched on (only shown when an A\*-based
  planner ran). The lattice is culled to the viewport and hidden below ~6 px per cell (it reads
  `— zoom in`): on a 60 km region the full grid is ~292k hexagons, which is both illegible at fit
  and far too slow to draw.
- **Dashed origin→dest** reference line per active flight — the gap to its solid corridor *is* the
  detour the FCFS newcomer paid.
- **The clock is the realized run**, not `[0, horizon_s]`: it opens on the first reservation and ends
  on the last to clear, so the slider is all traffic and no empty sky.

**It stays small.** A dense run reserves hundreds of thousands of corridor boxes, and dumping them
verbatim reached 78 MB at 4.7k flights (~400 MB at 26k) — too big to archive or open comfortably.
Three encodings stack to **~140x smaller** (78 MB → 0.55 MB) with no loss of visual fidelity:
corridor boxes are **not stored at all** but rebuilt in the browser from the path (they are exactly
the swept centerline, which `viz_html._rebuildable` verifies per flight — a planner that reserves
anything else keeps explicit polygons); coordinates are quantised to decimetres or finer and delta-encoded;
and the result is gzipped into one base64 string, inflated on load via `DecompressionStream`
(Chrome 80+ / Safari 16.4+ / Firefox 113+). Loading got ~14x faster as a side effect, since the
browser no longer parses tens of MB of JavaScript source.

## Metrics

Per flight: ground delay, air hold, air detour, altitude change, cost, **stretch** (flown ÷
straight), **total delay** (hold + loiter + detour-time, excluding the mandatory climb), reserved
**volume-seconds**, and **planner solve time**. Aggregates roll these up plus denial rate (with
budget-vs-search-artifact split), throughput, and **airspace utilization** (reserved volume-seconds
÷ region × realized simulation duration — the free-space analog of the hex repo's occupancy).

**Steady-state window.** A run's airborne density is a trapezoid — it ramps up from an empty sky,
plateaus, then ramps down as the last flights (and post-horizon returns) land. Metrics over the whole
run are diluted by the low-density ramps, so `metrics.steady_state_window(result)` finds the plateau
(the widest interval where density ≥ `frac`×peak, `frac=0.9` default) and every surface reports both
the whole-run number **and** its steady-state twin measured over that window: `summary.json` carries a
nested `steady_state` block, `index.parquet` gains `steady_*` / `window_*` columns, and the `curve` /
`compare` / `histograms` readouts overlay the two. `--window-frac` tunes the plateau threshold; the
replay spans the **realized operation** — first reservation through last to clear — so post-horizon
return traffic stays visible *and* an early-finishing run no longer scrubs out to `horizon_s`. This
matters because `horizon_s` is a planner envelope, not a schedule: on the density scenarios flights
are filed from t=0 but the first departs ~768 s in and the last lands ~3300 s before the envelope
closes, so anchoring on it left **57% of the slider empty**. This **supersedes** the removed
`clip_returns_to_horizon` demand hack (issue #25): run and preserve the natural demand and its full tail,
while the separate steady-state view measures only the representative plateau.

## Status

- **Done:** 3D geometry + FCL conflict engine, all planners, FCFS sim, metrics, run capture,
  visualization, congestion experiments. Tests green (ASTM invariant enforced).
- **Not yet:** real-geography (lat/lon) projection; per-operator async clocks; the BlueSky tactical
  layer (designed-for behind an execution seam, not built).
