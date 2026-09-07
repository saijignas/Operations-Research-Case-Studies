"""CLI entry point: sweep the travel/time-vs-congestion weight vector and
print the resulting trade-off frontier.

This is significantly slower than run_comparison.py -- each weight vector
runs its own simulated-annealing search, re-evaluating the full metrics
suite (including a full congestion simulation) on every accepted swap.
At the default scale (300 SKUs, 2000 orders, 400 iterations/point, 6
points) this takes a few minutes; reduce --iterations or --points for a
quicker look.

Usage: python scripts/run_multiobjective_sweep.py [--iterations N] [--points N]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from slotting.affinity import affinity_scores, build_cooccurrence
from slotting.classification import classify_abc, compute_demand_frequency
from slotting.data_generator import generate_affinity_groups, generate_orders, generate_skus, generate_warehouse
from slotting.optimizer import compute_baseline, format_sweep_table, generate_weight_sweep, sweep_weights
from slotting.policies import OptimizedPolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skus", type=int, default=300)
    parser.add_argument("--orders", type=int, default=2000)
    parser.add_argument("--aisles", type=int, default=15)
    parser.add_argument("--bays", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=400)
    parser.add_argument("--points", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    skus, demand_weights = generate_skus(args.skus, seed=args.seed)
    groups = generate_affinity_groups([s.id for s in skus], seed=args.seed)
    orders = generate_orders(skus, demand_weights, n_orders=args.orders, affinity_groups=groups, seed=args.seed)
    warehouse = generate_warehouse(n_aisles=args.aisles, bays_per_aisle=args.bays, seed=args.seed)
    skus_by_id = {s.id: s for s in skus}

    demand_frequency = compute_demand_frequency(orders)
    classification = classify_abc(demand_frequency)
    scores = affinity_scores(build_cooccurrence(orders), demand_frequency)
    initial_assignment, _ = OptimizedPolicy().assign(skus, warehouse, classification, scores, demand_frequency)
    baseline = compute_baseline(skus, warehouse, orders, skus_by_id)

    weight_vectors = generate_weight_sweep(args.points)
    print(f"Sweeping {len(weight_vectors)} weight vectors, {args.iterations} SA iterations each...\n")
    results = sweep_weights(
        skus,
        warehouse,
        orders,
        weight_vectors,
        initial_assignment,
        baseline,
        n_iterations=args.iterations,
        initial_temperature=0.08,
        cooling_rate=0.99,
        seed=args.seed,
    )
    print(format_sweep_table(results))


if __name__ == "__main__":
    main()
