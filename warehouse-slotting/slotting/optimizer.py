"""Multi-objective slotting: instead of only observing travel distance,
picking time, and congestion from three fixed heuristic policies, search
directly for an assignment that minimizes a weighted combination of all
three --

    Z(w) = w_travel * (avg_travel / baseline_travel)
         + w_time * (avg_picking_time / baseline_picking_time)
         + w_congestion * (congestion_rate / baseline_congestion_rate)

Each term is normalized against RandomPolicy's metrics (`compute_baseline`)
so the three weights are comparable despite travel/time/congestion living
on completely different raw scales (hundreds of distance units, hundreds
of seconds, a small dimensionless ratio) -- without this, a weighted sum
would just be dominated by whichever metric happens to have the largest
absolute magnitude, making a weight sweep meaningless.

Search is simulated annealing over single-SKU-pair location swaps, seeded
from `OptimizedPolicy`'s assignment. Each swap candidate requires a full
metrics re-evaluation (`compute_metrics`) to score congestion correctly --
congestion is a genuinely global, assignment-dependent property (it
depends on which OTHER SKUs share an aisle and when), not something that
can be cheaply updated incrementally from a single swap without much more
engineering complexity. Benchmarked at ~27ms per full-scale evaluation
(300 SKUs, 2000 orders), which keeps a few hundred iterations per weight
vector well within a few seconds -- fast enough that this project doesn't
need to fall back to evaluating on a reduced order sample.
"""

import math

import numpy as np

from .metrics import compute_metrics
from .policies import RandomPolicy


def compute_baseline(skus, warehouse, orders, skus_by_id, n_pickers=5):
    """RandomPolicy's metrics on this scenario, used purely as the
    normalization reference for `objective()` -- not itself a candidate
    the optimizer searches from."""
    assignment, _ = RandomPolicy().assign(skus, warehouse, {}, {}, {})
    return compute_metrics(orders, assignment, warehouse, skus_by_id, n_pickers=n_pickers)


def objective(metrics: dict, weights: tuple, baseline: dict) -> float:
    """Z = w_travel*travel_term + w_time*time_term + w_congestion*congestion_term,
    each term expressed relative to `baseline` (Random policy) so 1.0 means
    "no better than doing nothing" on that axis."""
    w_travel, w_time, w_congestion = weights
    travel_term = metrics["avg_travel_distance"] / baseline["avg_travel_distance"]
    time_term = metrics["avg_picking_time_seconds"] / baseline["avg_picking_time_seconds"]
    if baseline["congestion_rate"] > 0:
        congestion_term = metrics["congestion_rate"] / baseline["congestion_rate"]
    else:
        congestion_term = metrics["congestion_rate"]
    return w_travel * travel_term + w_time * time_term + w_congestion * congestion_term


def _used_capacity(assignment: dict, skus_by_id: dict, warehouse) -> dict:
    used = {loc.id: 0.0 for loc in warehouse.locations}
    for sku_id, loc_id in assignment.items():
        used[loc_id] += skus_by_id[sku_id].volume
    return used


def _try_propose_swap(assignment, used_capacity, capacity_by_loc, skus_by_id, sku_ids, rng, max_attempts=20):
    """Pick two assigned SKUs at random and check whether swapping their
    locations respects both locations' capacity. Retries up to
    `max_attempts` times (most random pairs are capacity-feasible in
    practice since locations have real headroom); returns None if no
    valid swap was found, in which case the caller should treat this
    iteration as a no-op rather than force an invalid move."""
    for _ in range(max_attempts):
        sku_a, sku_b = rng.choice(sku_ids, size=2, replace=False)
        loc_a, loc_b = assignment[sku_a], assignment[sku_b]
        if loc_a == loc_b:
            continue
        vol_a, vol_b = skus_by_id[sku_a].volume, skus_by_id[sku_b].volume
        new_used_a = used_capacity[loc_a] - vol_a + vol_b
        new_used_b = used_capacity[loc_b] - vol_b + vol_a
        if new_used_a <= capacity_by_loc[loc_a] + 1e-9 and new_used_b <= capacity_by_loc[loc_b] + 1e-9:
            return sku_a, sku_b, loc_a, loc_b, new_used_a, new_used_b
    return None


def simulated_annealing_search(
    skus,
    warehouse,
    orders,
    weights,
    baseline,
    initial_assignment,
    n_iterations=400,
    n_pickers=5,
    initial_temperature=0.05,
    cooling_rate=0.985,
    seed=42,
):
    """Local search over SKU-pair swaps minimizing `objective()`. Always
    accepts an improving swap; accepts a worsening one with probability
    exp(-delta/temperature) (standard simulated annealing), which cools
    geometrically each iteration so the search explores broadly early on
    and settles late. The best assignment seen (by objective value) is
    tracked separately from the current state, since SA can wander to a
    worse state -- the return value is always at least as good as the
    starting assignment, never worse.
    """
    skus_by_id = {s.id: s for s in skus}
    capacity_by_loc = {loc.id: loc.capacity for loc in warehouse.locations}
    rng = np.random.default_rng(seed)

    assignment = dict(initial_assignment)
    used_capacity = _used_capacity(assignment, skus_by_id, warehouse)
    sku_ids = list(assignment.keys())

    current_metrics = compute_metrics(orders, assignment, warehouse, skus_by_id, n_pickers=n_pickers)
    current_z = objective(current_metrics, weights, baseline)
    best_assignment, best_metrics, best_z = dict(assignment), current_metrics, current_z

    temperature = initial_temperature
    history = [current_z]

    for _ in range(n_iterations):
        proposal = _try_propose_swap(assignment, used_capacity, capacity_by_loc, skus_by_id, sku_ids, rng)
        if proposal is not None:
            sku_a, sku_b, loc_a, loc_b, new_used_a, new_used_b = proposal
            candidate_assignment = dict(assignment)
            candidate_assignment[sku_a], candidate_assignment[sku_b] = loc_b, loc_a

            candidate_metrics = compute_metrics(orders, candidate_assignment, warehouse, skus_by_id, n_pickers=n_pickers)
            candidate_z = objective(candidate_metrics, weights, baseline)

            delta = candidate_z - current_z
            accept = delta <= 0 or rng.random() < math.exp(-delta / max(temperature, 1e-9))
            if accept:
                assignment = candidate_assignment
                used_capacity[loc_a], used_capacity[loc_b] = new_used_a, new_used_b
                current_metrics, current_z = candidate_metrics, candidate_z
                if current_z < best_z:
                    best_assignment, best_metrics, best_z = dict(assignment), current_metrics, current_z

        temperature *= cooling_rate
        history.append(current_z)

    return {"assignment": best_assignment, "metrics": best_metrics, "objective": best_z, "history": history}


def generate_weight_sweep(n_points: int = 6) -> list:
    """(w_travel, w_time, w_congestion) vectors sweeping the congestion
    weight from 0 (pure individual picking efficiency) to 1 (pure
    congestion-averse), splitting the remainder evenly between travel and
    picking time. Travel and picking time are highly correlated in this
    simulation (picking time is travel-distance-derived plus a fixed
    per-item term), so independently sweeping them wouldn't meaningfully
    change the trade-off frontier's shape -- the axis that actually
    matters is efficiency vs. congestion.
    """
    congestion_weights = np.linspace(0.0, 1.0, n_points)
    return [(round((1 - wc) / 2, 4), round((1 - wc) / 2, 4), round(float(wc), 4)) for wc in congestion_weights]


def sweep_weights(skus, warehouse, orders, weight_vectors, initial_assignment, baseline, n_iterations=400, n_pickers=5, seed=42, **sa_kwargs):
    """Run an independent SA search per weight vector (same starting
    assignment, so the sweep isolates the effect of the weights rather
    than the starting point), returning the resulting metrics for each --
    the actual empirical travel/time-vs-congestion trade-off frontier.
    Extra keyword arguments (e.g. `initial_temperature`, `cooling_rate`)
    pass through to `simulated_annealing_search`."""
    results = []
    for i, weights in enumerate(weight_vectors):
        outcome = simulated_annealing_search(
            skus,
            warehouse,
            orders,
            weights,
            baseline,
            initial_assignment=initial_assignment,
            n_iterations=n_iterations,
            n_pickers=n_pickers,
            seed=seed + i,
            **sa_kwargs,
        )
        results.append({"weights": weights, "metrics": outcome["metrics"], "objective": outcome["objective"]})
    return results


def format_sweep_table(sweep_results: list) -> str:
    headers = ["w_travel", "w_time", "w_congestion", "Avg travel", "Avg time (s)", "Congestion", "Z"]
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for r in sweep_results:
        w_travel, w_time, w_congestion = r["weights"]
        m = r["metrics"]
        lines.append(
            "| "
            + " | ".join(
                [
                    f"{w_travel:.2f}",
                    f"{w_time:.2f}",
                    f"{w_congestion:.2f}",
                    f"{m['avg_travel_distance']:.1f}",
                    f"{m['avg_picking_time_seconds']:.1f}",
                    f"{m['congestion_rate']:.3f}",
                    f"{r['objective']:.3f}",
                ]
            )
            + " |"
        )
    return "\n".join(lines)
