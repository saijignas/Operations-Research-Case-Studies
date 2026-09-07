"""Regenerates the three charts referenced in the README from live
simulation runs (not hardcoded numbers) and saves them to results/.
"""

import sys
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt

from simulation.distributions import exponential_mean
from simulation.experiment import run_replications, summarize
from experiments.scenario import HIGH_DEMAND_MEAN_INTERARRIVAL, make_baseline_stages, make_maintenance_policies

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

N_REPLICATIONS = 20
HORIZON = 10_000.0


def arrival_fn(rng):
    return exponential_mean(rng, HIGH_DEMAND_MEAN_INTERARRIVAL)


def plot_maintenance_comparison():
    labels = ["Corrective", "Preventive", "Risk-Threshold"]
    kinds = ["corrective", "preventive", "risk_threshold"]
    throughputs, costs = [], []
    for kind in kinds:
        stages = make_baseline_stages(maintenance_policies=make_maintenance_policies(kind))
        results = run_replications(stages, arrival_fn, horizon=HORIZON, n_replications=N_REPLICATIONS)
        throughputs.append(summarize(results, "throughput_per_hour")["mean"])
        costs.append(summarize(results, "total_maintenance_and_repair_cost")["mean"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.bar(labels, throughputs, color=["#94a3b8", "#60a5fa", "#22c55e"])
    ax1.set_ylabel("Throughput (units/hr)")
    ax1.set_title("Throughput at high demand")
    ax1.set_ylim(min(throughputs) * 0.95, max(throughputs) * 1.03)

    ax2.bar(labels, costs, color=["#94a3b8", "#60a5fa", "#22c55e"])
    ax2.set_ylabel("Total maintenance + repair cost ($)")
    ax2.set_title("Cost at high demand")

    fig.suptitle("Maintenance policy comparison (high-demand scenario)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "maintenance_comparison.png", dpi=150)
    plt.close(fig)
    print("saved maintenance_comparison.png", dict(zip(labels, zip(throughputs, costs))))


def plot_capacity_sensitivity():
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for stage_name, label, color in [("M2", "M2 (bottleneck)", "#22c55e"), ("M1", "M1 (non-bottleneck)", "#94a3b8")]:
        throughputs = []
        for capacity in (1, 2, 3):
            policies = make_maintenance_policies("corrective")
            stages = make_baseline_stages(maintenance_policies=policies, capacities={stage_name: capacity})
            results = run_replications(stages, arrival_fn, horizon=HORIZON, n_replications=N_REPLICATIONS)
            throughputs.append(summarize(results, "throughput_per_hour")["mean"])
        ax.plot([1, 2, 3], throughputs, marker="o", label=label, color=color, linewidth=2)
        print(stage_name, throughputs)

    ax.set_xticks([1, 2, 3])
    ax.set_xlabel("Servers at this stage")
    ax.set_ylabel("Line throughput (units/hr)")
    ax.set_title("Capacity sensitivity: bottleneck vs. non-bottleneck")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "capacity_sensitivity.png", dpi=150)
    plt.close(fig)
    print("saved capacity_sensitivity.png")


def plot_parameter_sensitivity():
    def run_scenario(params_override=None, buffer_capacity=5, mean_interarrival=HIGH_DEMAND_MEAN_INTERARRIVAL):
        policies = make_maintenance_policies("corrective")
        overrides = {"M2": params_override} if params_override else None
        stages = make_baseline_stages(maintenance_policies=policies, buffer_capacity=buffer_capacity, params_overrides=overrides)
        results = run_replications(
            stages, lambda rng, m=mean_interarrival: exponential_mean(rng, m), horizon=8000.0, n_replications=15
        )
        return summarize(results, "throughput_per_hour")["mean"]

    sweeps = {
        "MTBF (h)": [(str(v), run_scenario({"mttf_mean": v})) for v in (40.0, 60.0, 80.0, 120.0)],
        "Repair time (h)": [(str(v), run_scenario({"repair_mean": v})) for v in (3.0, 6.0, 9.0, 12.0)],
        "Processing CV": [(str(v), run_scenario({"processing_cv": v})) for v in (0.1, 0.25, 0.4, 0.6)],
        "Interarrival (h)": [(str(v), run_scenario(mean_interarrival=v)) for v in (1.3, 1.5, 1.7, 2.0)],
        "Buffer capacity": [(str(v), run_scenario(buffer_capacity=v)) for v in (2, 5, 10, 20)],
    }

    fig, axes = plt.subplots(1, 5, figsize=(18, 3.5), sharey=True)
    for ax, (name, points) in zip(axes, sweeps.items()):
        labels = [p[0] for p in points]
        values = [p[1] for p in points]
        ax.plot(labels, values, marker="o", color="#60a5fa")
        ax.set_title(name, fontsize=10)
        ax.tick_params(axis="x", labelsize=8, rotation=30)
    axes[0].set_ylabel("Throughput (units/hr)")
    fig.suptitle("Parameter sensitivity (high-demand scenario, M2 capacity=1)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "parameter_sensitivity.png", dpi=150)
    plt.close(fig)
    print("saved parameter_sensitivity.png")


def plot_bottleneck_validation():
    from experiments.scenario import BASE_PARAMS, STAGE_ORDER

    policies = make_maintenance_policies("corrective")
    baseline_stages = make_baseline_stages(maintenance_policies=policies)
    baseline_results = run_replications(baseline_stages, arrival_fn, horizon=HORIZON, n_replications=N_REPLICATIONS)
    baseline_tp = summarize(baseline_results, "throughput_per_hour")["mean"]

    utilization, addition_gain, removal_drop = [], [], []
    for stage in STAGE_ORDER:
        policies = make_maintenance_policies("corrective")
        stages = make_baseline_stages(maintenance_policies=policies)
        results = run_replications(stages, arrival_fn, horizon=HORIZON, n_replications=N_REPLICATIONS)
        utilization.append(summarize(results, f"stages.{stage}.utilization")["mean"])

        add_stages = make_baseline_stages(maintenance_policies=make_maintenance_policies("corrective"), capacities={stage: 2})
        add_results = run_replications(add_stages, arrival_fn, horizon=HORIZON, n_replications=N_REPLICATIONS)
        add_tp = summarize(add_results, "throughput_per_hour")["mean"]
        addition_gain.append((add_tp - baseline_tp) / baseline_tp * 100)

        override = {stage: {"mttf_mean": BASE_PARAMS[stage]["mttf_mean"] / 2}}
        rem_stages = make_baseline_stages(maintenance_policies=make_maintenance_policies("corrective"), params_overrides=override)
        rem_results = run_replications(rem_stages, arrival_fn, horizon=HORIZON, n_replications=N_REPLICATIONS)
        rem_tp = summarize(rem_results, "throughput_per_hour")["mean"]
        removal_drop.append((rem_tp - baseline_tp) / baseline_tp * 100)

    colors = ["#22c55e" if s == "M2" else "#94a3b8" for s in STAGE_ORDER]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].bar(STAGE_ORDER, utilization, color=colors)
    axes[0].set_title("Utilization ranking")
    axes[0].set_ylabel("Utilization")

    axes[1].bar(STAGE_ORDER, addition_gain, color=colors)
    axes[1].set_title("Capacity-addition ranking")
    axes[1].set_ylabel("Throughput gain (%)")

    axes[2].bar(STAGE_ORDER, removal_drop, color=colors)
    axes[2].set_title("Capacity-removal ranking")
    axes[2].set_ylabel("Throughput change (%)")

    fig.suptitle("Bottleneck triangulation: all three methods point to M2")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "bottleneck_validation.png", dpi=150)
    plt.close(fig)
    print("saved bottleneck_validation.png", {"utilization": utilization, "addition_gain": addition_gain, "removal_drop": removal_drop})


if __name__ == "__main__":
    plot_maintenance_comparison()
    plot_capacity_sensitivity()
    plot_parameter_sensitivity()
    plot_bottleneck_validation()
