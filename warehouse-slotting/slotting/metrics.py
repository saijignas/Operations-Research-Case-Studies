"""Aggregate the five comparison metrics from a policy's simulation
output: average picker travel distance, average picking time, throughput,
congestion, and storage utilization.
"""

from .simulation import congestion_rate, simulate, storage_utilization, throughput_orders_per_hour


def compute_metrics(orders, assignment, warehouse, skus_by_id, n_pickers=5) -> dict:
    sim = simulate(orders, assignment, warehouse, n_pickers=n_pickers)
    distances = sim["distances"]
    picking_times = sim["picking_times"]

    return {
        "avg_travel_distance": sum(distances) / len(distances) if distances else 0.0,
        "avg_picking_time_seconds": sum(picking_times) / len(picking_times) if picking_times else 0.0,
        "throughput_orders_per_hour": throughput_orders_per_hour(sim["picker_finish_times"], sim["n_orders"]),
        "congestion_rate": congestion_rate(sim["aisle_intervals"]),
        "storage_utilization": storage_utilization(assignment, skus_by_id, warehouse),
    }
