# Warehouse Slotting & Order-Picking Optimization
![CI](https://github.com/saijignas/Warehouse-Slotting-and-Order-Picking-Optimization/actions/workflows/ci.yml/badge.svg)

A from-scratch simulation comparing three warehouse SKU-placement
strategies -- **Random**, **ABC (velocity-based)**, and **Optimized
(velocity + product affinity)** -- on identical synthetic data, measuring
picker travel distance, picking time, throughput, congestion, and storage
utilization for each.

An industrial-engineering / operations-research side project, not a web
service -- built to work through a real logistics optimization problem
end to end rather than to ship an API.

## Why this matters

Warehouse slotting is often treated as a travel-distance problem. This
project examines whether a placement policy that improves individual
picking efficiency can introduce system-level congestion. The comparison
therefore evaluates both picker-level and fleet-level performance --
and, in the multi-objective layer below, lets a warehouse actually choose
where to sit on that trade-off rather than just observing it after the
fact.

## The problem

Warehouse slotting is deciding which storage location each SKU lives in.
Placed well, fast-moving items sit close to the dock and picking is
quick; placed randomly, pickers walk far more than necessary on every
order. The classic first-order fix is **ABC classification**: rank SKUs
by demand frequency and put the top ~20% (by cumulative pick share) in
the closest locations. A further refinement is **product affinity**:
SKUs that are frequently ordered together (e.g. a phone case and a
charger) benefit from being stored near each other, since a picker
collecting both in one order saves an entire cross-aisle trip.

This project builds a synthetic warehouse and demand history with all of
that structure present -- Pareto-skewed demand, real affinity clusters,
capacity-constrained storage, and a mix of high/low-access locations --
then implements all three placement strategies and measures the actual
effect of each on the same order stream.

## Inputs modeled

- **SKU demand frequency** -- Pareto-skewed pick counts derived from order history (`classification.py`)
- **Product affinity** -- market-basket co-occurrence, normalized by the rarer SKU's demand so affinity reflects real pairing strength, not just that both items are individually popular (`affinity.py`)
- **Storage locations** -- a grid warehouse (aisles x bays) with per-location distance-from-dock (`data_generator.py`)
- **Picker travel distance** -- a simplified S-shape/return-trip routing heuristic per order, not a naive sum of individual item distances (`routing.py`)
- **ABC classification** -- standard 80/15/5 cumulative-share thresholds (`classification.py`)
- **Capacity constraints** -- every location has a finite volume capacity; every policy is a real first-fit bin-packing, not a 1:1 SKU-to-slot assignment (`models.py`, `policies.py`)
- **High/low-access locations** -- bays near the aisle mouth are "high access" (golden zone); deeper bays are "low access" (`data_generator.py`)
- **Alternative slotting policies** -- Random, ABC, and Optimized, all implemented as pluggable strategies over the same interface (`policies.py`)
- **Multi-objective trade-off** -- a weighted travel/time/congestion objective, searchable via simulated annealing rather than only observed after the fact (`optimizer.py`)

## Architecture

```mermaid
flowchart TD
    A[Order history] --> B[Demand frequency]
    B --> C[ABC classification]
    A --> D[Co-occurrence]
    D --> E[Affinity scores]

    C --> F[RandomPolicy]
    C --> G[ABCPolicy]
    C --> H[OptimizedPolicy]
    E --> H

    F --> I[Assignment]
    G --> I
    H --> I

    I --> J[Simulate: travel distance, picking time]
    J --> K[Throughput]
    J --> L[Congestion: concurrent pickers]
    I --> M[Storage utilization]

    H --> N["Multi-objective search\n(simulated annealing over swaps)"]
    N --> O["Z = w1*travel + w2*time + w3*congestion"]
    O --> N
```

## Comparison methodology

`compare.py` runs the same 300 SKUs, 300 locations, and 2,000-order
demand stream through all three policies and simulates 5 concurrent
pickers processing the full order stream (round-robin queue assignment)
to measure throughput and congestion.

```bash
pip install -r requirements.txt
python scripts/run_comparison.py
```

| Metric | Random | ABC | Optimized |
|---|---|---|---|
| Avg travel distance/order | 373.6 | 135.5 | 132.2 |
| Avg picking time/order (s) | 281.8 | 111.6 | 109.3 |
| Throughput (orders/hr) | 62.3 | 158.7 | 162.3 |
| Congestion rate | 0.962 | 2.277 | 2.281 |
| Storage utilization | 35.3% | 35.3% | 35.3% |
| Unassigned SKUs | 0 | 0 | 0 |

## Findings worth calling out

- **ABC alone captures most of the travel-distance win.** Random → ABC
  drops average travel distance by ~64%; ABC → Optimized adds a further
  ~3% from affinity clustering. This matches operations-research
  literature: velocity-based slotting is the dominant lever, and
  affinity/family grouping is a secondary refinement on top of it, not
  an equal partner. `test_compare.py` proves the ordering holds
  (`random > abc > optimized`) rather than just asserting it.
- **Congestion gets *worse*, not better, as placement improves.**
  Concentrating fast movers into the golden zone means more pickers
  converge on the same few aisles -- congestion roughly doubles from
  Random to ABC. This is a real, documented trade-off in warehouse
  operations (hot-aisle contention), not a flaw in the simulation: a
  slotting strategy optimized purely for individual travel distance can
  create a different bottleneck at the fleet level.
- **Storage utilization is identical across all three policies.**
  Utilization = total volume assigned / total capacity. Since every
  policy places every SKU somewhere (0 unassigned at this scale),
  utilization is a property of the SKU set and warehouse size, not of
  *where* things are placed. It would only differ if a policy's greedy
  bin-packing left some SKUs unassigned due to fragmentation.

## Multi-objective optimization: trading efficiency for congestion

The three fixed policies above only let us *observe* the efficiency/
congestion trade-off after the fact. `optimizer.py` makes the trade-off
explicit and searchable: define

```
Z(w) = w_travel * (avg_travel / baseline_travel)
     + w_time * (avg_picking_time / baseline_picking_time)
     + w_congestion * (congestion_rate / baseline_congestion_rate)
```

(each term normalized against `RandomPolicy`'s metrics so the three
weights are comparable despite travel/time/congestion living on
completely different raw scales), then search for an assignment that
minimizes it, via simulated annealing over SKU-location swaps starting
from `OptimizedPolicy`'s placement. Sweeping the congestion weight from 0
(pure picking efficiency) to 1 (pure congestion-averse) traces out the
actual empirical trade-off frontier, instead of a single fixed point on
it:

```bash
python scripts/run_multiobjective_sweep.py
```

| w_travel | w_time | w_congestion | Avg travel | Avg time (s) | Congestion | Z |
|---|---|---|---|---|---|---|
| 0.50 | 0.50 | 0.00 | 132.2 | 109.3 | 2.281 | 0.371 |
| 0.40 | 0.40 | 0.20 | 132.5 | 109.5 | 2.246 | 0.764 |
| 0.30 | 0.30 | 0.40 | 208.3 | 163.7 | 1.576 | 0.997 |
| 0.20 | 0.20 | 0.60 | 213.8 | 167.6 | 1.701 | 1.294 |
| 0.10 | 0.10 | 0.80 | 205.8 | 161.9 | 1.651 | 1.486 |
| 0.00 | 0.00 | 1.00 | 218.2 | 170.8 | 1.513 | 1.573 |

**This is a real, non-obvious threshold effect, not a smooth linear
trade-off.** Congestion barely moves between w_congestion=0 and 0.2 (the
search can't find a cheap congestion win yet), then drops sharply once
w_congestion crosses ~0.3-0.4 -- at the cost of roughly 55-65% more
travel distance and picking time, a much bigger jump than the ABC→
Optimized step in the fixed-policy comparison above. Past that point,
further congestion weight buys only marginal additional improvement
(diminishing returns).

**So: how should a warehouse prioritize individual picker efficiency
versus system-wide congestion?** This data says it's not a gradual dial
-- there's a real regime change around giving congestion roughly a third
of the objective's weight, and a warehouse should decide *which side of
that threshold it needs to be on* based on its actual bottleneck: if
picker labor cost dominates, stay left of the threshold (accept some
congestion for shorter walks); if congestion is throttling throughput
(the picking-time metric doesn't capture queue-and-wait delay, only
walking + handling time), it's worth crossing it even though every
individual pick gets slower.

## Known limitations

- **Routing is a simplified heuristic, not an optimal TSP.** `routing.py`
  models a return-trip-per-aisle traversal (walk to the farthest aisle
  needed and back, and within each aisle walk to the deepest required
  bay and back). Real "S-shape" routing can exit an aisle from the far
  end and continue to the next without doubling back, which would lower
  all three policies' distances somewhat -- but proportionally, since
  the simplification applies identically to all three.
- **Congestion approximates aisle occupation as the entire order
  duration**, not just the portion of time actually spent in that aisle.
  This overstates absolute congestion but is applied identically across
  policies, so the *relative* comparison (Random vs ABC vs Optimized)
  is meaningful even if the absolute rate isn't a precise real-world
  contention estimate.
- **Capacity is modeled as continuous volume**, not discrete pallet/bin
  slots -- a reasonable simplification for comparing placement
  strategies, not a warehouse management system.
- **`OptimizedPolicy`'s affinity placement is a single greedy pass**
  (place near an already-placed affinity partner if possible, else fall
  back to the ABC ordering), not a full local-search/2-opt optimization
  over the whole assignment. It reliably beats ABC on this synthetic
  data (verified by test), but isn't a claim of global optimality.
- **The multi-objective search is simulated annealing with a fixed
  iteration budget, not a guaranteed global optimum.** Each weight
  vector's result depends on its random seed and iteration count; the
  sweep table above shows the real trend clearly (congestion trends down
  as its weight rises) but isn't a perfectly smooth curve -- a few points
  wobble by seed noise, which is inherent to the method, not hidden by
  cherry-picking a cleaner-looking run.

## Tests

43 tests covering: ABC classification boundary correctness, affinity
score symmetry, hand-computed routing distances (not just "it runs"),
capacity constraints holding under all three policies plus the
multi-objective search, the ABC tier distance ordering, affinity
co-location improving over ABC, congestion correctly requiring
*different* concurrent pickers (not just repeated aisle visits by the
same picker), the end-to-end Random > ABC > Optimized ordering on the
full comparison, and the multi-objective search never regressing past
its starting assignment while genuinely trading efficiency for lower
congestion as weights shift.

```bash
python -m pytest tests/ -v
```
