"""Comparison harness: run the same SKUs/warehouse/order stream through
Random, ABC, and Optimized placement, and report all five metrics for
each so the three policies can be judged on identical data.
"""

from .affinity import affinity_scores, build_cooccurrence
from .classification import classify_abc, compute_demand_frequency
from .metrics import compute_metrics
from .policies import ABCPolicy, OptimizedPolicy, RandomPolicy

POLICIES = [RandomPolicy(), ABCPolicy(), OptimizedPolicy()]


def run_comparison(skus, warehouse, orders, n_pickers=5) -> dict:
    skus_by_id = {s.id: s for s in skus}
    demand_frequency = compute_demand_frequency(orders)
    classification = classify_abc(demand_frequency)
    cooccurrence = build_cooccurrence(orders)
    scores = affinity_scores(cooccurrence, demand_frequency)

    results = {}
    for policy in POLICIES:
        assignment, unassigned = policy.assign(skus, warehouse, classification, scores, demand_frequency)
        metrics = compute_metrics(orders, assignment, warehouse, skus_by_id, n_pickers=n_pickers)
        metrics["unassigned_count"] = len(unassigned)
        results[policy.name] = metrics
    return results


def format_comparison_table(results: dict) -> str:
    order = ["random", "abc", "optimized"]
    headers = ["Metric", "Random", "ABC", "Optimized"]
    rows = [
        ("Avg travel distance/order", "avg_travel_distance", "{:.1f}"),
        ("Avg picking time/order (s)", "avg_picking_time_seconds", "{:.1f}"),
        ("Throughput (orders/hr)", "throughput_orders_per_hour", "{:.1f}"),
        ("Congestion rate", "congestion_rate", "{:.3f}"),
        ("Storage utilization", "storage_utilization", "{:.1%}"),
        ("Unassigned SKUs", "unassigned_count", "{:.0f}"),
    ]
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for label, key, fmt in rows:
        values = [fmt.format(results[p][key]) for p in order]
        lines.append("| " + " | ".join([label] + values) + " |")
    return "\n".join(lines)
