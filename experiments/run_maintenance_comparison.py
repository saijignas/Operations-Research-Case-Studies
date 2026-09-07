"""Compares Corrective, Preventive, and RiskThreshold maintenance across
TWO demand regimes, because the comparison genuinely depends on which one
you're in:

- NORMAL demand: the bottleneck (M2) comfortably clears its arrival rate
  even under pure run-to-failure maintenance -- there's capacity slack,
  so throughput is DEMAND-limited, not RELIABILITY-limited. Improving
  M2's uptime can't increase throughput further because arrivals aren't
  coming in fast enough to use the freed-up capacity.
- HIGH demand: arrivals approach M2's raw processing ceiling, so uptime
  itself becomes the binding constraint. This is where proactive
  maintenance actually has something to work with.

This is the direct, demonstrated answer to "when does preventive
maintenance become worthwhile": once demand pushes the bottleneck close
enough to its reliability-constrained capacity that uptime, not raw
processing speed, is what's limiting throughput.
"""

import sys
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulation.distributions import exponential_mean
from simulation.experiment import format_mean_ci, run_replications, summarize
from experiments.scenario import DEFAULT_MEAN_INTERARRIVAL, HIGH_DEMAND_MEAN_INTERARRIVAL, make_baseline_stages, make_maintenance_policies

N_REPLICATIONS = 25
HORIZON = 10_000.0


def arrival_fn(mean):
    return lambda rng: exponential_mean(rng, mean)


def run_all_policies(mean_interarrival):
    rows = {}
    for kind in ("corrective", "preventive", "risk_threshold"):
        policies = make_maintenance_policies(kind)
        stages = make_baseline_stages(maintenance_policies=policies)
        results = run_replications(stages, arrival_fn(mean_interarrival), horizon=HORIZON, n_replications=N_REPLICATIONS)
        rows[kind] = {
            "throughput_per_hour": summarize(results, "throughput_per_hour"),
            "M2_downtime_hours": summarize(results, "stages.M2.downtime_hours"),
            "M2_utilization": summarize(results, "stages.M2.utilization"),
            "total_cost": summarize(results, "total_maintenance_and_repair_cost"),
            "avg_wip": summarize(results, "avg_wip"),
        }
    return rows


def print_table(title, rows):
    print(f"\n=== {title} ===")
    labels = {"corrective": "Corrective", "preventive": "Preventive", "risk_threshold": "Risk-Threshold"}
    print(f"{'Policy':<16}{'Throughput/hr (95% CI)':<26}{'M2 Downtime(h)':<20}{'M2 Util':<16}{'Total Cost($)':<20}{'Avg WIP':<16}")
    for kind, label in labels.items():
        r = rows[kind]
        print(
            f"{label:<16}"
            f"{format_mean_ci(r['throughput_per_hour'], '{:.4f}'):<26}"
            f"{format_mean_ci(r['M2_downtime_hours'], '{:.1f}'):<20}"
            f"{format_mean_ci(r['M2_utilization'], '{:.3f}'):<16}"
            f"{format_mean_ci(r['total_cost'], '{:.0f}'):<20}"
            f"{format_mean_ci(r['avg_wip'], '{:.1f}'):<16}"
        )


def main():
    normal = run_all_policies(DEFAULT_MEAN_INTERARRIVAL)
    print_table(f"NORMAL demand (mean interarrival={DEFAULT_MEAN_INTERARRIVAL}h)", normal)

    high = run_all_policies(HIGH_DEMAND_MEAN_INTERARRIVAL)
    print_table(f"HIGH demand (mean interarrival={HIGH_DEMAND_MEAN_INTERARRIVAL}h)", high)

    base_tp = high["corrective"]["throughput_per_hour"]["mean"]
    for kind in ("preventive", "risk_threshold"):
        tp = high[kind]["throughput_per_hour"]["mean"]
        cost = high[kind]["total_cost"]["mean"]
        base_cost = high["corrective"]["total_cost"]["mean"]
        tp_gain_pct = (tp - base_tp) / base_tp * 100
        cost_change_pct = (cost - base_cost) / base_cost * 100
        print(f"\n{kind}: {tp_gain_pct:+.1f}% throughput vs corrective, {cost_change_pct:+.1f}% total cost, at HIGH demand")


if __name__ == "__main__":
    main()
