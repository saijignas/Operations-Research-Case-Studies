"""Shared base scenario for all four experiments: a 4-stage line

    Raw Material -> M1 -> Buffer -> M2 -> Buffer -> Inspection -> Buffer -> M3 -> Finished Goods

Every experiment builds its stages from this one set of "ground truth"
per-machine parameters, varying only what that experiment is actually
studying (maintenance policy, a stage's capacity, or one parameter at a
time in the sensitivity sweep) -- so results across experiments are
directly comparable, not confounded by silently different baselines.

M2 is deliberately both the slowest stage AND the least reliable
(lowest MTBF) -- a common real pattern (the highest-throughput-need
machine is also the most heavily worked and therefore most failure-prone)
and what should make it emerge as the bottleneck once the simulation
actually runs, rather than being asserted a priori.
"""

from simulation.distributions import exponential_mean, lognormal_mean, weibull_mean
from simulation.line import StageConfig
from simulation.maintenance import CorrectiveMaintenance, PreventiveMaintenance, RiskThresholdMaintenance

# scheduled_cost: $ for a planned service call. unplanned_repair_cost: $
# for an emergency repair after an actual failure -- set to ~2x the
# scheduled cost, reflecting real MRO economics (rush parts, overtime,
# risk of secondary damage from running to failure) rather than assuming
# run-to-failure is free just because it has no *scheduled* cost.
# maintenance_mean/cv: a SCHEDULED service's own (shorter) duration --
# distinct from repair_mean/cv, the unplanned-failure repair time.
BASE_PARAMS = {
    "M1": dict(processing_mean=1.0, processing_cv=0.25, mttf_mean=100.0, mttf_shape=2.0, repair_mean=4.0, repair_cv=0.5, maintenance_mean=1.5, maintenance_cv=0.3, cost=50.0, scheduled_cost=300.0, unplanned_repair_cost=600.0),
    "M2": dict(processing_mean=1.5, processing_cv=0.25, mttf_mean=60.0, mttf_shape=2.0, repair_mean=6.0, repair_cv=0.5, maintenance_mean=2.0, maintenance_cv=0.3, cost=80.0, scheduled_cost=500.0, unplanned_repair_cost=1000.0),
    "Inspection": dict(processing_mean=0.5, processing_cv=0.2, mttf_mean=300.0, mttf_shape=2.0, repair_mean=2.0, repair_cv=0.5, maintenance_mean=0.75, maintenance_cv=0.3, cost=30.0, scheduled_cost=100.0, unplanned_repair_cost=200.0),
    "M3": dict(processing_mean=1.0, processing_cv=0.25, mttf_mean=120.0, mttf_shape=2.0, repair_mean=5.0, repair_cv=0.5, maintenance_mean=1.75, maintenance_cv=0.3, cost=60.0, scheduled_cost=400.0, unplanned_repair_cost=800.0),
}

# A single uniform interval applied to every stage regardless of its own
# reliability profile -- deliberately naive, representing a real "service
# everything every N hours" shop rule that ignores per-machine
# differences (Inspection, which barely ever fails, gets serviced far
# more often than it needs; M2, the least reliable, isn't treated any
# differently from the rest). Value found by sweeping 15-80h under the
# high-demand scenario (see experiments/run_maintenance_comparison.py):
# throughput plateaus by ~45h, and shorter intervals only add scheduled-
# service overhead without a further throughput gain.
PREVENTIVE_UNIFORM_INTERVAL = 45.0

# Target instantaneous hazard rate at which RiskThresholdMaintenance
# services a machine. Value found by sweeping 0.005-0.1 under the
# high-demand scenario: too aggressive (0.005) actively hurts throughput
# (over-servicing eats into capacity faster than it prevents failures);
# too relaxed (>=0.04) converges to corrective behavior (intervals so
# long maintenance rarely triggers before a real failure). 0.03 is the
# sweet spot -- matches Preventive's throughput gain at ~18% lower cost.
RISK_HAZARD_TARGET = 0.03

# Two demand regimes used across the maintenance-policy experiment:
# NORMAL keeps the bottleneck comfortably under its capacity ceiling
# (this is DEFAULT_MEAN_INTERARRIVAL below); HIGH pushes demand close to
# the bottleneck's raw processing ceiling, which is what actually makes
# maintenance policy matter -- see the module-level note in
# run_maintenance_comparison.py for why.
HIGH_DEMAND_MEAN_INTERARRIVAL = 1.5  # hours


def make_maintenance_policies(kind: str) -> dict:
    """Build one maintenance policy per stage for the given policy `kind`
    ("corrective" | "preventive" | "risk_threshold")."""
    if kind == "corrective":
        return {name: CorrectiveMaintenance() for name in BASE_PARAMS}
    if kind == "preventive":
        return {
            name: PreventiveMaintenance(interval=PREVENTIVE_UNIFORM_INTERVAL, cost_per_event=p["scheduled_cost"])
            for name, p in BASE_PARAMS.items()
        }
    if kind == "risk_threshold":
        return {
            name: RiskThresholdMaintenance(
                hazard_target=RISK_HAZARD_TARGET, mttf_mean=p["mttf_mean"], mttf_shape=p["mttf_shape"], cost_per_event=p["scheduled_cost"]
            )
            for name, p in BASE_PARAMS.items()
        }
    raise ValueError(f"unknown maintenance policy kind: {kind}")

STAGE_ORDER = ["M1", "M2", "Inspection", "M3"]
DEFAULT_BUFFER_CAPACITY = 5
DEFAULT_MEAN_INTERARRIVAL = 1.8  # hours -- calibrated so the bottleneck (M2)
# runs at ~80% utilization with bounded, stable WIP at this horizon scale
# (verified empirically: WIP settles rather than growing without bound
# across 2,000-10,000h horizons); a materially tighter interarrival time
# oversaturates the line and queue length never reaches steady state,
# which would make the maintenance/capacity comparisons meaningless.


def make_stage(name, capacity=1, maintenance_policy=None, params_override=None, buffer_capacity=DEFAULT_BUFFER_CAPACITY):
    params = dict(BASE_PARAMS[name])
    if params_override:
        params.update(params_override)
    return StageConfig(
        name=name,
        capacity=capacity,
        processing_time_fn=lambda rng, p=params: lognormal_mean(rng, p["processing_mean"], p["processing_cv"]),
        failure_time_fn=lambda rng, p=params: weibull_mean(rng, p["mttf_mean"], p["mttf_shape"]),
        repair_time_fn=lambda rng, p=params: lognormal_mean(rng, p["repair_mean"], p["repair_cv"]),
        operating_cost_per_hour=params["cost"],
        output_buffer_capacity=buffer_capacity,
        maintenance_policy=maintenance_policy,
        unplanned_repair_cost=params["unplanned_repair_cost"],
        maintenance_time_fn=lambda rng, p=params: lognormal_mean(rng, p["maintenance_mean"], p["maintenance_cv"]),
    )


def make_baseline_stages(maintenance_policies=None, capacities=None, buffer_capacity=DEFAULT_BUFFER_CAPACITY, params_overrides=None):
    maintenance_policies = maintenance_policies or {}
    capacities = capacities or {}
    params_overrides = params_overrides or {}
    return [
        make_stage(
            name,
            capacity=capacities.get(name, 1),
            maintenance_policy=maintenance_policies.get(name),
            params_override=params_overrides.get(name),
            buffer_capacity=buffer_capacity,
        )
        for name in STAGE_ORDER
    ]


def arrival_time_fn(rng, mean=DEFAULT_MEAN_INTERARRIVAL):
    return exponential_mean(rng, mean)
