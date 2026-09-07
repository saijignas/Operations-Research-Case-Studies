"""One-factor-at-a-time sensitivity analysis: vary MTBF, repair-time
(mean), processing-time variability, demand rate, and buffer capacity
independently around the HIGH-demand, single-server, corrective-
maintenance baseline (the same "before capacity fix" scenario used in
run_capacity_sensitivity.py), and report the effect on throughput for
each. All parameters vary on M2 (the bottleneck) specifically, except
demand rate and buffer capacity, which are line-wide by construction.
"""

import sys
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulation.distributions import exponential_mean
from simulation.experiment import format_mean_ci, run_replications, summarize
from experiments.scenario import HIGH_DEMAND_MEAN_INTERARRIVAL, make_baseline_stages, make_maintenance_policies

N_REPLICATIONS = 15
HORIZON = 8_000.0


def run_scenario(params_override=None, buffer_capacity=5, mean_interarrival=HIGH_DEMAND_MEAN_INTERARRIVAL):
    policies = make_maintenance_policies("corrective")
    overrides = {"M2": params_override} if params_override else None
    stages = make_baseline_stages(maintenance_policies=policies, buffer_capacity=buffer_capacity, params_overrides=overrides)
    results = run_replications(
        stages, lambda rng, m=mean_interarrival: exponential_mean(rng, m), horizon=HORIZON, n_replications=N_REPLICATIONS
    )
    return summarize(results, "throughput_per_hour")


def report(sweep_name, cases):
    print(f"\n=== {sweep_name} ===")
    print(f"{'Value':<12}{'Throughput/hr (95% CI)':<26}{'vs baseline':<14}")
    baseline_tp = None
    for label, tp in cases:
        if baseline_tp is None:
            baseline_tp = tp["mean"]
        pct = (tp["mean"] - baseline_tp) / baseline_tp * 100
        print(f"{label:<12}{format_mean_ci(tp, '{:.4f}'):<26}{pct:+.1f}%")


def main():
    print(f"Baseline: HIGH demand (mean interarrival={HIGH_DEMAND_MEAN_INTERARRIVAL}h), M2 capacity=1, corrective maintenance")

    report(
        "Mean Time Between Failures (M2, hours)",
        [(str(mttf), run_scenario({"mttf_mean": mttf})) for mttf in (40.0, 60.0, 80.0, 120.0)],
    )

    report(
        "Repair-time mean (M2, hours)",
        [(str(rt), run_scenario({"repair_mean": rt})) for rt in (3.0, 6.0, 9.0, 12.0)],
    )

    report(
        "Processing-time variability (M2, coefficient of variation)",
        [(str(cv), run_scenario({"processing_cv": cv})) for cv in (0.1, 0.25, 0.4, 0.6)],
    )

    report(
        "Demand rate (mean interarrival, hours)",
        [(str(m), run_scenario(mean_interarrival=m)) for m in (1.3, 1.5, 1.7, 2.0)],
    )

    report(
        "Buffer capacity (all stages, units)",
        [(str(b), run_scenario(buffer_capacity=b)) for b in (2, 5, 10, 20)],
    )


if __name__ == "__main__":
    main()
