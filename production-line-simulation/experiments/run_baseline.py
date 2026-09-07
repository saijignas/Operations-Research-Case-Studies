"""Single-scenario baseline report: the core outputs (throughput, machine
performance, queueing, system performance) for the normal-demand,
corrective-maintenance, 1-server-per-stage line, averaged over multiple
replications.
"""

import sys

sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulation.experiment import format_mean_ci, run_replications, summarize
from experiments.scenario import DEFAULT_MEAN_INTERARRIVAL, STAGE_ORDER, arrival_time_fn, make_baseline_stages, make_maintenance_policies

N_REPLICATIONS = 20
HORIZON = 8_000.0


def main():
    policies = make_maintenance_policies("corrective")
    stages = make_baseline_stages(maintenance_policies=policies)
    results = run_replications(stages, arrival_time_fn, horizon=HORIZON, n_replications=N_REPLICATIONS)

    print(f"Baseline scenario: {N_REPLICATIONS} replications x {HORIZON}h, mean interarrival={DEFAULT_MEAN_INTERARRIVAL}h, corrective maintenance\n")

    print("=== Throughput ===")
    tp = summarize(results, "throughput_per_hour")
    completed = summarize(results, "parts_completed")
    print(f"  Units/hour: {format_mean_ci(tp, '{:.4f}')}")
    print(f"  Total completed units: {format_mean_ci(completed, '{:.1f}')}")

    print("\n=== Machine performance (mean ± 95% CI margin) ===")
    print(f"  {'Stage':<12}{'Utilization':<18}{'Uptime':<18}{'Downtime(h)':<20}{'Failures':<16}{'Sched. Maint.':<16}")
    for stage in STAGE_ORDER:
        util = summarize(results, f"stages.{stage}.utilization")
        uptime = summarize(results, f"stages.{stage}.uptime_fraction")
        downtime = summarize(results, f"stages.{stage}.downtime_hours")
        failures = summarize(results, f"stages.{stage}.n_failures")
        sched = summarize(results, f"stages.{stage}.n_scheduled_maintenance")
        print(
            f"  {stage:<12}"
            f"{format_mean_ci(util, '{:.3f}'):<18}"
            f"{format_mean_ci(uptime, '{:.3f}'):<18}"
            f"{format_mean_ci(downtime, '{:.1f}'):<20}"
            f"{format_mean_ci(failures, '{:.1f}'):<16}"
            f"{format_mean_ci(sched, '{:.1f}'):<16}"
        )

    print("\n=== Queueing (mean ± 95% CI margin) ===")
    print(f"  {'Stage':<12}{'Avg Queue':<18}{'Max Queue':<18}{'Avg Wait(h)':<18}")
    for stage in STAGE_ORDER:
        avg_q = summarize(results, f"stages.{stage}.avg_queue_length")
        max_q = summarize(results, f"stages.{stage}.max_queue_length")
        avg_wait = summarize(results, f"stages.{stage}.avg_wait_time")
        print(f"  {stage:<12}{format_mean_ci(avg_q, '{:.2f}'):<18}{format_mean_ci(max_q, '{:.1f}'):<18}{format_mean_ci(avg_wait, '{:.2f}'):<18}")
    wip = summarize(results, "avg_wip")
    max_wip = summarize(results, "max_wip")
    print(f"  Line-wide WIP: avg={format_mean_ci(wip, '{:.2f}')}, max={format_mean_ci(max_wip, '{:.1f}')}")

    print("\n=== System performance ===")
    from collections import Counter

    bottleneck_counts = Counter(r["bottleneck_stage"] for r in results)
    lost = summarize(results, "lost_production_units_at_bottleneck")
    cost = summarize(results, "total_maintenance_and_repair_cost")
    print(f"  Bottleneck stage (by replication): {dict(bottleneck_counts)}")
    print(f"  Lost production at bottleneck: {format_mean_ci(lost, '{:.1f}')} units")
    print(f"  Total maintenance + repair cost: ${format_mean_ci(cost, '{:,.0f}')}")


if __name__ == "__main__":
    main()
