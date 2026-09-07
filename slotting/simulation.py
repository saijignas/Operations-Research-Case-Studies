"""Picking-time, throughput, and congestion simulation for a completed
slotting assignment.

Congestion is modeled by distributing orders round-robin across
`n_pickers` concurrent pickers, tracking each picker's occupied
[start, end) time interval per aisle they visit, and counting how often
two *different* pickers' intervals overlap in the same aisle -- a real
proxy for aisle contention, not just a guessed penalty. Each order's
aisle-occupation window is approximated as the order's *entire* picking
duration (a conservative simplification: an order that touches an aisle
is treated as blocking it for the whole order, not just the portion of
travel actually spent there) -- documented in the README, not hidden.
"""

from collections import defaultdict

from .routing import route_distance


def order_picking_time(order, assignment: dict, warehouse, walking_speed: float = 1.4, pick_time_per_item: float = 5.0):
    """Seconds to pick one order: travel time (distance / walking speed)
    plus a fixed per-item pick time. SKUs absent from `assignment`
    (unassigned) are skipped -- they contribute no travel or pick time,
    which slightly favors policies with more unassigned SKUs; tests
    guard against comparing policies with materially different
    unassigned counts."""
    location_ids = [assignment[s] for s in order.sku_ids if s in assignment]
    distance = route_distance(location_ids, warehouse)
    travel_time = distance / walking_speed
    pick_time = pick_time_per_item * len(location_ids)
    return distance, travel_time + pick_time


def simulate(
    orders: list,
    assignment: dict,
    warehouse,
    n_pickers: int = 5,
    walking_speed: float = 1.4,
    pick_time_per_item: float = 5.0,
):
    """Run every order through `n_pickers` concurrent pickers (round-robin
    assignment of orders to pickers). Returns per-order distances/times
    plus the aisle-interval log needed for congestion analysis."""
    picker_queues = [[] for _ in range(n_pickers)]
    for i, order in enumerate(orders):
        picker_queues[i % n_pickers].append(order)

    aisle_intervals = defaultdict(list)  # aisle -> [(start, end, picker_idx), ...]
    distances = []
    picking_times = []
    picker_finish_times = [0.0] * n_pickers

    for picker_idx, queue in enumerate(picker_queues):
        clock = 0.0
        for order in queue:
            distance, duration = order_picking_time(order, assignment, warehouse, walking_speed, pick_time_per_item)
            distances.append(distance)
            picking_times.append(duration)

            location_ids = [assignment[s] for s in order.sku_ids if s in assignment]
            aisles_touched = {warehouse.by_id(loc_id).aisle for loc_id in location_ids}
            start, end = clock, clock + duration
            for aisle in aisles_touched:
                aisle_intervals[aisle].append((start, end, picker_idx))
            clock = end
        picker_finish_times[picker_idx] = clock

    return {
        "distances": distances,
        "picking_times": picking_times,
        "aisle_intervals": dict(aisle_intervals),
        "picker_finish_times": picker_finish_times,
        "n_orders": len(orders),
    }


def congestion_rate(aisle_intervals: dict) -> float:
    """Fraction of aisle-visits that overlap in time with a *different*
    picker's visit to the same aisle. 0.0 means no contention observed;
    higher means pickers are frequently queued up waiting on each other."""
    overlap_events = 0
    total_visits = 0
    for intervals in aisle_intervals.values():
        ordered = sorted(intervals)  # sorts by start time first
        total_visits += len(ordered)
        for i, (start_i, end_i, picker_i) in enumerate(ordered):
            for start_j, end_j, picker_j in ordered[i + 1 :]:
                if start_j >= end_i:
                    break  # sorted by start: no later interval can overlap either
                if picker_j != picker_i:
                    overlap_events += 1
    return overlap_events / total_visits if total_visits else 0.0


def throughput_orders_per_hour(picker_finish_times: list, n_orders: int) -> float:
    wall_clock_seconds = max(picker_finish_times) if picker_finish_times else 0.0
    if wall_clock_seconds == 0:
        return 0.0
    return n_orders / (wall_clock_seconds / 3600.0)


def storage_utilization(assignment: dict, skus_by_id: dict, warehouse) -> float:
    used_volume = sum(skus_by_id[sku_id].volume for sku_id in assignment)
    total_capacity = sum(loc.capacity for loc in warehouse.locations)
    return used_volume / total_capacity if total_capacity else 0.0
