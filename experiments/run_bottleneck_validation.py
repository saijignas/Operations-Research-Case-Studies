"""Validates the bottleneck claim with THREE independent methods, run
blind (no method is told which stage the others picked) under the
HIGH-demand, corrective-maintenance scenario, and checks that they agree:

1. Utilization ranking -- whichever stage runs busiest relative to its
   own capacity (the method line_metrics() already uses).
2. Capacity-addition ranking -- add one server to EACH stage
   independently and see which addition improves line throughput most.
3. Capacity-removal ranking -- degrade EACH stage independently (halve
   its MTTF, doubling its failure rate) and see which degradation hurts
   line throughput most.

If a single stage tops all three, that's real triangulated evidence for
"this is the bottleneck," not just one metric's opinion.
"""

import sys

sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulation.experiment import format_mean_ci, run_replications, summarize
from experiments.scenario import HIGH_DEMAND_MEAN_INTERARRIVAL, STAGE_ORDER, arrival_time_fn, make_baseline_stages, make_maintenance_policies

N_REPLICATIONS = 15
HORIZON = 8_000.0


def arrival_fn(rng):
    return arrival_time_fn(rng, mean=HIGH_DEMAND_MEAN_INTERARRIVAL)


def run_utilization_ranking():
    policies = make_maintenance_policies("corrective")
    stages = make_baseline_stages(maintenance_policies=policies)
    results = run_replications(stages, arrival_fn, horizon=HORIZON, n_replications=N_REPLICATIONS)
    ranking = {}
    for stage in STAGE_ORDER:
        ranking[stage] = summarize(results, f"stages.{stage}.utilization")
    return ranking


def run_capacity_addition_ranking():
    baseline_policies = make_maintenance_policies("corrective")
    baseline_stages = make_baseline_stages(maintenance_policies=baseline_policies)
    baseline_results = run_replications(baseline_stages, arrival_fn, horizon=HORIZON, n_replications=N_REPLICATIONS)
    baseline_tp = summarize(baseline_results, "throughput_per_hour")["mean"]

    ranking = {}
    for stage in STAGE_ORDER:
        policies = make_maintenance_policies("corrective")
        stages = make_baseline_stages(maintenance_policies=policies, capacities={stage: 2})
        results = run_replications(stages, arrival_fn, horizon=HORIZON, n_replications=N_REPLICATIONS)
        tp = summarize(results, "throughput_per_hour")
        tp["gain_pct"] = (tp["mean"] - baseline_tp) / baseline_tp * 100
        ranking[stage] = tp
    return baseline_tp, ranking


def run_capacity_removal_ranking():
    baseline_policies = make_maintenance_policies("corrective")
    baseline_stages = make_baseline_stages(maintenance_policies=baseline_policies)
    baseline_results = run_replications(baseline_stages, arrival_fn, horizon=HORIZON, n_replications=N_REPLICATIONS)
    baseline_tp = summarize(baseline_results, "throughput_per_hour")["mean"]

    ranking = {}
    for stage in STAGE_ORDER:
        policies = make_maintenance_policies("corrective")
        # Halve MTTF (double the failure rate) at just this one stage.
        from experiments.scenario import BASE_PARAMS

        override = {stage: {"mttf_mean": BASE_PARAMS[stage]["mttf_mean"] / 2}}
        stages = make_baseline_stages(maintenance_policies=policies, params_overrides=override)
        results = run_replications(stages, arrival_fn, horizon=HORIZON, n_replications=N_REPLICATIONS)
        tp = summarize(results, "throughput_per_hour")
        tp["drop_pct"] = (tp["mean"] - baseline_tp) / baseline_tp * 100
        ranking[stage] = tp
    return baseline_tp, ranking


def main():
    print(f"HIGH demand scenario (mean interarrival={HIGH_DEMAND_MEAN_INTERARRIVAL}h), corrective maintenance, {N_REPLICATIONS} reps x {HORIZON}h\n")

    print("=== Method 1: Utilization ranking ===")
    util_ranking = run_utilization_ranking()
    for stage in STAGE_ORDER:
        print(f"  {stage:<12}{format_mean_ci(util_ranking[stage], '{:.3f}')}")
    method1_winner = max(util_ranking, key=lambda s: util_ranking[s]["mean"])
    print(f"  -> highest utilization: {method1_winner}\n")

    print("=== Method 2: Capacity-addition ranking (+1 server at each stage independently) ===")
    baseline_tp, addition_ranking = run_capacity_addition_ranking()
    print(f"  baseline throughput (1 server/stage): {baseline_tp:.4f}")
    for stage in STAGE_ORDER:
        r = addition_ranking[stage]
        print(f"  +1 server at {stage:<12}{format_mean_ci(r, '{:.4f}')}  ({r['gain_pct']:+.1f}%)")
    method2_winner = max(addition_ranking, key=lambda s: addition_ranking[s]["gain_pct"])
    print(f"  -> largest throughput gain from added capacity: {method2_winner}\n")

    print("=== Method 3: Capacity-removal ranking (halve MTTF at each stage independently) ===")
    baseline_tp2, removal_ranking = run_capacity_removal_ranking()
    print(f"  baseline throughput: {baseline_tp2:.4f}")
    for stage in STAGE_ORDER:
        r = removal_ranking[stage]
        print(f"  halved MTTF at {stage:<12}{format_mean_ci(r, '{:.4f}')}  ({r['drop_pct']:+.1f}%)")
    method3_winner = min(removal_ranking, key=lambda s: removal_ranking[s]["drop_pct"])
    print(f"  -> largest throughput drop from degradation: {method3_winner}\n")

    print("=== Triangulation ===")
    print(f"  Method 1 (utilization):        {method1_winner}")
    print(f"  Method 2 (capacity addition):   {method2_winner}")
    print(f"  Method 3 (capacity removal):    {method3_winner}")
    if method1_winner == method2_winner == method3_winner:
        print(f"  -> All three methods independently identify {method1_winner} as the bottleneck.")
    else:
        print("  -> Methods disagree -- bottleneck identification is NOT robust in this scenario.")


if __name__ == "__main__":
    main()
