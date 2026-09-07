# Production Line Bottleneck & Maintenance Simulation
![CI](https://github.com/saijignas/Production-Line-Bottleneck-Simulation/actions/workflows/ci.yml/badge.svg)

A discrete-event simulation (SimPy) of a 4-stage production line --
stochastic processing times, wear-out machine failures, finite buffers --
used to answer three real industrial-engineering questions with actual
simulated data, statistically validated, not intuition:

1. Which machine is the true bottleneck (validated three independent
   ways, not asserted from one metric), and what happens if you add
   capacity to it versus somewhere else?
2. When does proactive (preventive/risk-informed) maintenance actually
   pay for itself, versus just running machines to failure?
3. How sensitive is throughput to reliability, variability, demand, and
   buffer sizing -- and which of those effects are real signal versus
   noise at the replication counts used?

**Stack:** Python, SimPy, NumPy, SciPy, Matplotlib. 45 tests.

## The line

```
Raw Material -> M1 -> Buffer -> M2 -> Buffer -> Inspection -> Buffer -> M3 -> Finished Goods
```

Each stage has its own stochastic processing time (lognormal), a
Weibull **wear-out** failure distribution (shape=2: failure risk
increases with accumulated operating time -- not memoryless), a repair
time, an operating cost, and a finite inter-stage buffer. M2 is
deliberately both the slowest stage and the least reliable (lowest
MTBF) -- a common real pattern where the highest-throughput machine is
also the most heavily worked -- and is expected to emerge as the
bottleneck from the simulation, not asserted upfront.

```mermaid
flowchart LR
    RM[Raw Material] --> M1
    M1 --> B1[Buffer] --> M2
    M2 --> B2[Buffer] --> INS[Inspection]
    INS --> B3[Buffer] --> M3
    M3 --> FG[Finished Goods]

    M1 -.wear-out failure.-> R1[Repair]
    M2 -.wear-out failure.-> R2[Repair]
    M3 -.wear-out failure.-> R3[Repair]
    R1 -.-> M1
    R2 -.-> M2
    R3 -.-> M3
```

Why Weibull, not exponential: with a memoryless (exponential) failure
process, scheduled maintenance provides **zero** expected benefit over
run-to-failure -- a real result from reliability theory, not a
simulation quirk. A wear-out distribution is required for the
maintenance-policy comparison below to mean anything at all.

## Why this matters

A production line's throughput isn't determined by its average machine
-- it's determined by whichever single stage can't keep up, and by
whether unplanned downtime at that stage is absorbed or amplified by the
buffers around it. This project builds that dynamic from scratch and
measures it directly: which stage is actually the constraint, whether a
maintenance program is worth its cost, and where added capacity does (or
doesn't) pay off -- all as outputs of a running simulation, statistically
validated rather than eyeballed from a single run.

## Statistical methodology

Every number below is the mean of 15-25 independent replications
(different seeds), reported as **mean ± 95% CI margin**, e.g. `0.604 ±
0.002` (equivalently, the interval `[0.602, 0.606]`) -- a single
replication's throughput is a random variable, not a fixed truth about
the scenario, and the margin tells you whether a difference between two
numbers is real signal or could just be noise.

- **t-distribution intervals, not the normal approximation.** The
  t-distribution has fatter tails at the replication counts used here
  (15-25); using the normal approximation's fixed 1.96 critical value
  instead would understate uncertainty. `simulation/experiment.py`'s
  `summarize()` computes the critical value from `scipy.stats.t` at the
  correct degrees of freedom every time.
- **Calibration and evaluation use disjoint random seed ranges.**
  `PreventiveMaintenance`'s interval (45h) and `RiskThresholdMaintenance`'s
  hazard target (0.03) were each chosen by sweeping candidates and
  picking the best-performing one (`calibrate_maintenance_policies.py`,
  seeds 0-14). Reporting that same policy's performance on the *same*
  replications used to pick it would be a real form of overfitting -- the
  chosen value looks better on the seeds that selected it than it does in
  general, the same leakage a train/test split guards against in ML.
  Every other script in this project defaults to a disjoint evaluation
  seed range (100,000+) that the calibration step never saw. The
  evaluation-range numbers below came out consistent with what
  calibration found (e.g. corrective throughput 0.604 in both ranges) --
  the effect is robust, not a lucky-seed artifact, but that's a finding
  to check, not an assumption to make.

## Four findings

**1. M2 is the bottleneck -- validated three independent ways, not
asserted from one metric.** `run_bottleneck_validation.py` runs three
methods blind (utilization ranking, adding a server to each stage
independently, and degrading each stage's reliability independently) and
checks whether they agree:

| Method | M1 | M2 | Inspection | M3 |
|---|---|---|---|---|
| Utilization | 0.605 ± 0.004 | **0.905 ± 0.004** | 0.301 ± 0.002 | 0.603 ± 0.003 |
| Throughput gain, +1 server | +0.1% | **+11.1%** | +0.5% | +0.2% |
| Throughput change, MTTF halved | +0.3% | **-8.0%** | -0.0% | +0.0% |

All three independently point to M2, with a gap between M2 and every
other stage far wider than any CI margin involved -- this isn't a close
call decided by picking a favorable metric.

![Bottleneck validation](results/bottleneck_validation.png)

**2. Adding capacity to the bottleneck works; adding it elsewhere is
statistically indistinguishable from doing nothing.** Going from 1 to 2
servers at M2 improved throughput by **+10.6%** (0.604 ± 0.002 -> 0.668 ±
0.004 units/hr) and cut average WIP by **~98.5%** (308 ± 20 -> 4.6 ± 0.1
units) -- the line goes from severely congested to essentially
unconstrained. A 3rd M2 server adds nothing further (0.666 ± 0.003): at
that point M2 utilization drops to 33% and the constraint has moved to
the arrival rate itself. The same capacity added to M1 moved throughput
from 0.604 ± 0.002 to 0.604 ± 0.002 -- **the CIs fully overlap**, meaning
the change isn't just small, it's not statistically distinguishable from
zero at all.

![Capacity sensitivity](results/capacity_sensitivity.png)

**3. A risk-informed maintenance interval beats a naive fixed one -- at
lower cost, not just better performance.** At high demand (arrivals
close to M2's raw processing ceiling), both proactive policies improve
throughput over corrective (run-to-failure):

| Policy | Throughput | Total cost |
|---|---|---|
| Corrective | 0.604 ± 0.002 | $229,344 ± 3,472 |
| Preventive (naive, uniform 45h interval) | 0.611 ± 0.001 (+1.2%) | $277,624 ± 2,235 (+21.1%) |
| Risk-Threshold (hazard-derived interval) | 0.610 ± 0.002 (+1.1%) | $223,348 ± 2,754 (**-2.6%**) |

The naive fixed-interval policy and the risk-derived one deliver
statistically indistinguishable throughput gains (their CIs overlap),
but the risk-informed one does it for **less than doing nothing extra at
all** -- because it substitutes some expensive unplanned repairs (2x a
scheduled service's cost, per real MRO economics) for cheaper planned
ones, without over-servicing stages that barely ever fail (Inspection's
MTTF is 300h; a uniform 45h interval services it 6-7x more than it
needs).

![Maintenance comparison](results/maintenance_comparison.png)

**4. Proactive maintenance only pays off once the bottleneck is actually
capacity-constrained.** At **normal demand** (mean interarrival 1.8h), M2
runs at ~83% utilization even under pure corrective maintenance -- there's
enough slack that improving uptime can't increase throughput, because
arrivals aren't coming in fast enough to use the freed-up capacity. All
three policies overlap heavily on throughput there:

| Demand | Corrective | Preventive | Risk-Threshold |
|---|---|---|---|
| Normal (1.8h interarrival) | 0.553 ± 0.003 | 0.557 ± 0.002 | 0.556 ± 0.003 |
| High (1.5h interarrival) | 0.604 ± 0.002 | 0.611 ± 0.001 | 0.610 ± 0.002 |

**The threshold**: proactive maintenance only pays off once demand
pushes the bottleneck close enough to its *reliability-constrained*
capacity ceiling that uptime, not raw processing speed, becomes the
binding constraint. Below that point, spend the money elsewhere -- and
this isn't a subtle statistical read: at normal demand the three
policies' CIs overlap almost entirely, while at high demand Corrective's
interval doesn't overlap either proactive policy's at all.

## Parameter sensitivity

One-factor-at-a-time sweep around the high-demand, single-server,
corrective-maintenance baseline. With CIs attached, it's possible to say
plainly which of these are real effects and which aren't distinguishable
from noise at this replication count:

![Parameter sensitivity](results/parameter_sensitivity.png)

**Real, clearly-separated effects:**
- **MTBF** (M2, 40h -> 120h): 0.578 ± 0.003 -> 0.634 ± 0.002 (+9.7%) --
  more reliable is straightforwardly better, and every step's CI is
  distinct from its neighbors.
- **Repair time** (M2, 3h -> 12h): 0.632 ± 0.002 -> 0.553 ± 0.002
  (**-12.5%**) -- the single largest lever tested, and the clearest
  monotonic trend in the sweep. How long a repair takes matters more
  than how often failures happen, at this configuration.
- **Demand rate** (interarrival 1.3h -> 2.0h): throughput plateaus
  around 0.60-0.61 while demand exceeds M2's raw capacity, then drops
  sharply once below it (0.585 ± 0.004 at 1.7h -> 0.501 ± 0.005 at 2.0h)
  -- classic throughput = min(demand, capacity) behavior, reproduced
  directly by the simulation, not assumed.

**Small effects, at or inside the noise floor:**
- **Processing-time variability** (CV 0.1 -> 0.6): 0.604 ± 0.003 ->
  0.602 ± 0.004 -- the four points don't move monotonically and their
  CIs overlap throughout. Correctly directioned per queueing theory (more
  variance should mean more queueing) but not a distinguishable effect
  at this replication count -- reported as inconclusive, not as a
  precise percentage, because claiming otherwise would overstate what
  15 replications can actually resolve.
- **Buffer capacity** (2 -> 20 units): 0.599 ± 0.002 -> 0.605 ± 0.003 --
  a real early gain from 2 to 5 units, but 5, 10, and 20 units' CIs all
  overlap each other. Past a buffer of ~5, M2's own reliability and
  speed dominate; more buffer space isn't buying anything further.

## Methodology notes

- **Both the failure clock and the maintenance clock are driven by
  accumulated *operating* time, not wall-clock time** (consistent with
  usage-based wear models, e.g. aircraft engine flight-hours) -- an idle
  machine doesn't accrue wear. This also sidesteps a real SimPy
  correctness hazard: interrupting a process suspended on a `Store.get()`
  can leave an orphaned request registered with the store. Because
  failure/maintenance can only trigger while a server is inside its
  processing timeout, this simulation never needs to interrupt a
  `get()` wait -- the race between "job finishes," "failure occurs," and
  "maintenance is due" is resolved with plain arithmetic.
- **Scheduled maintenance has its own (shorter) duration distribution**,
  separate from an unplanned repair's -- a real service has parts on
  hand and no diagnosis time. Using the same distribution for both was
  an early bug here that made *more frequent* preventive maintenance
  look strictly *worse* (more, equally-long outages) -- worth calling
  out because it's an easy mistake that silently invalidates the whole
  maintenance comparison.
- **A part's wait-time clock resets at every stage handoff.** An earlier
  version never updated a part's recorded arrival time after its first
  stage, so every downstream stage's "average wait" silently included
  every upstream stage's processing and blocking time too -- caught by
  a queue that looked empty (avg length 0.01) reporting a suspiciously
  large average wait (14h), which Little's Law (L ≈ λW) says can't both
  be true. Fixed by stamping the part's arrival time the moment it lands
  in the next buffer; the two metrics are now mutually consistent.
- **Unplanned repairs cost ~2x a scheduled service** (real MRO
  economics: rush parts, overtime, risk of secondary damage) --
  otherwise `CorrectiveMaintenance` (cost_per_event=0.0) would look
  artificially free in a cost comparison, when its real cost is lost
  throughput and larger repair bills, not zero dollars.
- **Bottleneck identification is triangulated, not single-metric.**
  Utilization ranking is the standard heuristic (busiest stage relative
  to its own capacity, in steady state), but `run_bottleneck_validation.py`
  additionally confirms it two more ways -- see Finding 1.
- **Lost production at the bottleneck** is estimated as its downtime
  hours converted to units at its own demonstrated rate (completed
  units / its own operating hours) -- "how many more units the
  constraint would have made in that downtime, at the rate it actually
  proved it can run."
- **A server tracks four distinct states** -- idle, processing, blocked
  (finished but the downstream buffer is full), down (failed/under
  maintenance) -- rather than a simple busy/idle flag. An earlier
  version marked a server "not busy" the instant it finished a part,
  even while still physically holding it waiting to hand off to a full
  buffer, which would have undercounted WIP during blocking.

## Known limitations

- **Weibull shape (=2) and all reliability/cost parameters are assumed,
  not fit to real failure data** -- this is a simulation methodology
  demonstration, not a calibrated model of an actual factory.
- **The risk-threshold policy assumes the "true" Weibull hazard function
  is known** -- a best-case stand-in for "a facility with a genuinely
  good reliability model" (condition monitoring, run-to-failure
  history), not a claim that real facilities have this for free.
- **Congestion/blocking is inter-stage-buffer-based only** -- there's no
  separate transport/material-handling delay modeled between stages.
- **The full experiment suite takes a few minutes end to end**
  (`run_parameter_sensitivity.py` alone is ~70s; `make_plots.py`
  regenerates all four charts from live runs and takes longer) -- fine
  for this project's scale, but not instant.

## Running it

```bash
pip install -r requirements.txt
python -m pytest tests/ -v                              # 45 tests

python experiments/calibrate_maintenance_policies.py     # tunes Preventive/RiskThreshold on the CALIBRATION seed range
python experiments/run_baseline.py                       # single scenario, all core outputs, with CIs
python experiments/run_maintenance_comparison.py          # the 3-policy x 2-demand-regime table above
python experiments/run_capacity_sensitivity.py             # bottleneck vs. non-bottleneck capacity
python experiments/run_parameter_sensitivity.py            # the 5-factor sweep above
python experiments/run_bottleneck_validation.py             # the 3-method triangulation above
python experiments/make_plots.py                             # regenerates all 4 PNGs in results/
```
