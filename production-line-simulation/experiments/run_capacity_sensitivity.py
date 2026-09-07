"""Capacity sensitivity: with M2 already established as the bottleneck
(highest utilization in the baseline and maintenance-comparison runs),
vary its server count 1 -> 2 -> 3 and compare against varying a
NON-bottleneck stage (M1) the same way, under the same HIGH-demand
scenario used in the maintenance comparison (capacity only matters when
demand is actually pushing against it).

The expected -- and specifically testable -- claim: adding capacity to
the bottleneck should produce a real throughput improvement, while
adding the same capacity to a non-bottleneck stage should do almost
nothing, because the line's throughput ceiling was never actually set by
that stage.
"""

import sys
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulation.distributions import exponential_mean
from simulation.experiment import format_mean_ci, run_replications, summarize
from experiments.scenario import HIGH_DEMAND_MEAN_INTERARRIVAL, make_baseline_stages, make_maintenance_policies

N_REPLICATIONS = 20
HORIZON = 10_000.0


def arrival_fn(rng):
    return exponential_mean(rng, HIGH_DEMAND_MEAN_INTERARRIVAL)


def run_capacity(stage_name, capacity):
    policies = make_maintenance_policies("corrective")
    stages = make_baseline_stages(maintenance_policies=policies, capacities={stage_name: capacity})
    results = run_replications(stages, arrival_fn, horizon=HORIZON, n_replications=N_REPLICATIONS)
    return {
        "throughput": summarize(results, "throughput_per_hour"),
        "avg_wip": summarize(results, "avg_wip"),
        "bottleneck_util": summarize(results, f"stages.{stage_name}.utilization"),
    }


def main():
    print(f"HIGH demand scenario (mean interarrival={HIGH_DEMAND_MEAN_INTERARRIVAL}h), corrective maintenance, {N_REPLICATIONS} reps x {HORIZON}h\n")

    for stage_name, label in [("M2", "BOTTLENECK (M2)"), ("M1", "NON-BOTTLENECK (M1)")]:
        print(f"=== Varying {label} capacity ===")
        print(f"{'Servers':<10}{'Throughput/hr (95% CI)':<26}{'Avg WIP':<18}{'Stage Util':<16}")
        baseline_tp = None
        for capacity in (1, 2, 3):
            r = run_capacity(stage_name, capacity)
            tp = r["throughput"]["mean"]
            if capacity == 1:
                baseline_tp = tp
            gain_pct = (tp - baseline_tp) / baseline_tp * 100
            print(
                f"{capacity:<10}"
                f"{format_mean_ci(r['throughput'], '{:.4f}'):<26}"
                f"{format_mean_ci(r['avg_wip'], '{:.1f}'):<18}"
                f"{format_mean_ci(r['bottleneck_util'], '{:.3f}'):<16}"
                f"({gain_pct:+.1f}% vs 1 server)"
            )
        print()


if __name__ == "__main__":
    main()
