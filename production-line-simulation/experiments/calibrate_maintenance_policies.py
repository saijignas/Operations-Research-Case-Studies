"""Calibration step: sweep Preventive's fixed interval and RiskThreshold's
hazard target under the CALIBRATION seed range, and report the best
found value for each. The winning values get hardcoded as
PREVENTIVE_UNIFORM_INTERVAL / RISK_HAZARD_TARGET in scenario.py.

Every OTHER experiment script in this project (run_maintenance_comparison,
run_capacity_sensitivity, run_parameter_sensitivity, run_baseline,
make_plots) calls run_replications() without an explicit base_seed, which
defaults to EVALUATION_SEED_BASE -- a disjoint range this calibration
step never touches. That separation is the entire point: without it, a
parameter "tuned" and then "evaluated" on the same replications would
look better than it actually is, the same leakage a train/test split
guards against in ML.
"""

import sys
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulation.experiment import CALIBRATION_SEED_BASE, run_replications, summarize
from simulation.maintenance import PreventiveMaintenance, RiskThresholdMaintenance
from experiments.scenario import BASE_PARAMS, HIGH_DEMAND_MEAN_INTERARRIVAL, make_baseline_stages, arrival_time_fn

N_REPLICATIONS = 15
HORIZON = 8_000.0


def arrival_fn(rng):
    from simulation.distributions import exponential_mean

    return exponential_mean(rng, HIGH_DEMAND_MEAN_INTERARRIVAL)


def calibrate_preventive(candidates):
    print("=== Calibrating Preventive interval (CALIBRATION seed range) ===")
    print(f"{'Interval':<12}{'Throughput':>12}{'Cost':>12}")
    best = None
    for interval in candidates:
        policies = {name: PreventiveMaintenance(interval=interval, cost_per_event=p["scheduled_cost"]) for name, p in BASE_PARAMS.items()}
        stages = make_baseline_stages(maintenance_policies=policies)
        results = run_replications(stages, arrival_fn, horizon=HORIZON, n_replications=N_REPLICATIONS, base_seed=CALIBRATION_SEED_BASE)
        tp = summarize(results, "throughput_per_hour")["mean"]
        cost = summarize(results, "total_maintenance_and_repair_cost")["mean"]
        print(f"{interval:<12}{tp:>12.4f}{cost:>12.0f}")
        if best is None or tp > best[1]:
            best = (interval, tp)
    print(f"-> best interval: {best[0]} (throughput={best[1]:.4f})\n")
    return best[0]


def calibrate_risk_threshold(candidates):
    print("=== Calibrating RiskThreshold hazard_target (CALIBRATION seed range) ===")
    print(f"{'Hazard target':<14}{'Throughput':>12}{'Cost':>12}")
    best = None
    for hazard in candidates:
        policies = {
            name: RiskThresholdMaintenance(hazard_target=hazard, mttf_mean=p["mttf_mean"], mttf_shape=p["mttf_shape"], cost_per_event=p["scheduled_cost"])
            for name, p in BASE_PARAMS.items()
        }
        stages = make_baseline_stages(maintenance_policies=policies)
        results = run_replications(stages, arrival_fn, horizon=HORIZON, n_replications=N_REPLICATIONS, base_seed=CALIBRATION_SEED_BASE)
        tp = summarize(results, "throughput_per_hour")["mean"]
        cost = summarize(results, "total_maintenance_and_repair_cost")["mean"]
        print(f"{hazard:<14}{tp:>12.4f}{cost:>12.0f}")
        if best is None or tp > best[1]:
            best = (hazard, tp)
    print(f"-> best hazard_target: {best[0]} (throughput={best[1]:.4f})\n")
    return best[0]


if __name__ == "__main__":
    calibrate_preventive([25.0, 30.0, 35.0, 40.0, 45.0, 50.0])
    calibrate_risk_threshold([0.01, 0.015, 0.02, 0.025, 0.03, 0.04])
