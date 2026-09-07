"""Aggregates raw ProductionLine + Server state into the metrics this
project's core deliverables ask for: throughput, machine performance,
queueing, and system-level performance including bottleneck
identification and lost production.
"""

import numpy as np


def machine_metrics(server, horizon: float) -> dict:
    return {
        "parts_completed": server.parts_completed,
        "utilization": server.operating_time / horizon,
        "uptime_fraction": (horizon - server.downtime) / horizon,
        "downtime_hours": server.downtime,
        "n_failures": server.n_failures,
        "n_scheduled_maintenance": server.n_scheduled_maintenance,
        "maintenance_cost": server.maintenance_cost,
        "repair_cost": server.repair_cost,
        "total_maintenance_and_repair_cost": server.maintenance_cost + server.repair_cost,
        "operating_cost": server.operating_cost,
        "avg_wait_time": float(np.mean(server.wait_times)) if server.wait_times else 0.0,
        "blocked_hours": server.blocked_time,
        "blocked_fraction": server.blocked_time / horizon,
        "operating_time": server.operating_time,
    }


def stage_metrics(line, stage_name: str, horizon: float) -> dict:
    servers = line.stages[stage_name]
    per_server = [machine_metrics(s, horizon) for s in servers]
    queue_samples = line.queue_length_samples[stage_name]
    all_wait_times = [wt for s in servers for wt in s.wait_times]

    return {
        "capacity": len(servers),
        "parts_completed": sum(m["parts_completed"] for m in per_server),
        "utilization": float(np.mean([m["utilization"] for m in per_server])),
        "uptime_fraction": float(np.mean([m["uptime_fraction"] for m in per_server])),
        "downtime_hours": sum(m["downtime_hours"] for m in per_server),
        "n_failures": sum(m["n_failures"] for m in per_server),
        "n_scheduled_maintenance": sum(m["n_scheduled_maintenance"] for m in per_server),
        "maintenance_cost": sum(m["maintenance_cost"] for m in per_server),
        "repair_cost": sum(m["repair_cost"] for m in per_server),
        "total_maintenance_and_repair_cost": sum(m["total_maintenance_and_repair_cost"] for m in per_server),
        "operating_cost": sum(m["operating_cost"] for m in per_server),
        "avg_queue_length": float(np.mean(queue_samples)) if queue_samples else 0.0,
        "max_queue_length": max(queue_samples) if queue_samples else 0,
        "avg_wait_time": float(np.mean(all_wait_times)) if all_wait_times else 0.0,
        "blocked_fraction": float(np.mean([m["blocked_fraction"] for m in per_server])),
        "operating_time_total": sum(m["operating_time"] for m in per_server),
    }


def line_metrics(line, horizon: float) -> dict:
    stage_stats = {stage.name: stage_metrics(line, stage.name, horizon) for stage in line.stage_configs}
    completed = line.parts_completed()

    # The stage with the highest average utilization is the constraint on
    # the whole line: in steady state every stage sees roughly the same
    # arrival rate, so whichever is busiest relative to its own capacity
    # is what's actually limiting throughput -- the standard bottleneck
    # heuristic in queueing/manufacturing analysis.
    bottleneck = max(stage_stats, key=lambda name: stage_stats[name]["utilization"])
    bottleneck_stats = stage_stats[bottleneck]

    # Lost production at the bottleneck: its downtime hours, converted to
    # units at the rate it actually demonstrated it can run (its own
    # completed-units / operating-hours) -- "how many more units would
    # the constraint have made in that downtime, at its own proven rate."
    rate = (bottleneck_stats["parts_completed"] / bottleneck_stats["operating_time_total"]) if bottleneck_stats["operating_time_total"] > 0 else 0.0
    lost_production_units = rate * bottleneck_stats["downtime_hours"]

    return {
        "horizon_hours": horizon,
        "parts_released": line.parts_released,
        "parts_completed": completed,
        "throughput_per_hour": completed / horizon,
        "avg_wip": float(np.mean(line.wip_samples)) if line.wip_samples else 0.0,
        "max_wip": max(line.wip_samples) if line.wip_samples else 0,
        "bottleneck_stage": bottleneck,
        "total_maintenance_cost": sum(s["maintenance_cost"] for s in stage_stats.values()),
        "total_repair_cost": sum(s["repair_cost"] for s in stage_stats.values()),
        "total_maintenance_and_repair_cost": sum(s["total_maintenance_and_repair_cost"] for s in stage_stats.values()),
        "total_operating_cost": sum(s["operating_cost"] for s in stage_stats.values()),
        "lost_production_units_at_bottleneck": lost_production_units,
        "stages": stage_stats,
    }
