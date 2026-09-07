"""CLI entry point: generate a synthetic warehouse + demand history, run
all three slotting policies, and print the comparison table.

Usage: python scripts/run_comparison.py [--skus N] [--orders N] [--aisles N] [--bays N] [--pickers N]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from slotting.compare import format_comparison_table, run_comparison
from slotting.data_generator import generate_affinity_groups, generate_orders, generate_skus, generate_warehouse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skus", type=int, default=300)
    parser.add_argument("--orders", type=int, default=2000)
    parser.add_argument("--aisles", type=int, default=15)
    parser.add_argument("--bays", type=int, default=20)
    parser.add_argument("--pickers", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    skus, demand_weights = generate_skus(args.skus, seed=args.seed)
    groups = generate_affinity_groups([s.id for s in skus], seed=args.seed)
    orders = generate_orders(skus, demand_weights, n_orders=args.orders, affinity_groups=groups, seed=args.seed)
    warehouse = generate_warehouse(n_aisles=args.aisles, bays_per_aisle=args.bays, seed=args.seed)

    print(f"SKUs: {len(skus)} | Locations: {len(warehouse.locations)} | Orders: {len(orders)} | Pickers: {args.pickers}\n")
    results = run_comparison(skus, warehouse, orders, n_pickers=args.pickers)
    print(format_comparison_table(results))


if __name__ == "__main__":
    main()
