"""Replication runner: repeat a scenario across independent seeds and
aggregate with a 95% confidence interval, since a single replication's
throughput/utilization/etc. is itself a random variable, not a fixed
truth about the scenario.

Two disjoint seed ranges keep policy CALIBRATION (sweeping a parameter
to find the best value) separate from EVALUATION (reporting that value's
performance): reusing the same replications for both is a real form of
overfitting -- the "best" interval found on a given batch of seeds will
look better on THOSE seeds than it does in general, the same leakage
problem a train/test split guards against in ML. Calibration sweeps in
this project use CALIBRATION_SEED_BASE; every reported result uses
EVALUATION_SEED_BASE, on seeds the tuning step never saw. The gap
between them (100,000) is far larger than any replication count used
here, so the ranges never collide.
"""

import numpy as np
import simpy
from scipy import stats

from .line import ProductionLine
from .metrics import line_metrics

CALIBRATION_SEED_BASE = 0
EVALUATION_SEED_BASE = 100_000


def run_replication(stage_configs, arrival_time_fn, horizon, seed, **line_kwargs):
    rng = np.random.default_rng(seed)
    env = simpy.Environment()
    line = ProductionLine(env, rng, stage_configs, arrival_time_fn, **line_kwargs)
    env.run(until=horizon)
    return line_metrics(line, horizon)


def run_replications(stage_configs, arrival_time_fn, horizon, n_replications, base_seed=EVALUATION_SEED_BASE, **line_kwargs):
    return [
        run_replication(stage_configs, arrival_time_fn, horizon, seed=base_seed + i, **line_kwargs)
        for i in range(n_replications)
    ]


def extract(result: dict, path: str):
    """Pull a (possibly nested, dot-separated) value out of a line_metrics
    result, e.g. extract(result, "stages.M2.utilization")."""
    node = result
    for key in path.split("."):
        node = node[key]
    return node


def summarize(results: list, path: str) -> dict:
    """Mean, std, and a 95% CI for one metric across a list of replication
    results, using a t-interval (critical value from the t-distribution
    at n-1 degrees of freedom) rather than the normal approximation
    (fixed 1.96) -- the t-distribution has fatter tails at small-to-
    moderate n (this project mostly uses 15-25 replications), so it
    doesn't understate uncertainty the way the normal approximation does
    when the sample is this size. The two converge as n grows; the
    difference matters most exactly where this project lives.
    """
    values = np.array([extract(r, path) for r in results], dtype=float)
    n = len(values)
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if n > 1 else 0.0
    if n > 1:
        t_critical = float(stats.t.ppf(0.975, df=n - 1))
        margin = t_critical * std / np.sqrt(n)
    else:
        margin = 0.0
    return {"mean": mean, "std": std, "margin": margin, "ci95_low": mean - margin, "ci95_high": mean + margin, "n": n}


def format_mean_ci(summary: dict, fmt: str = "{:.4f}", style: str = "pm") -> str:
    """Render a summarize() result as "mean ± margin" (style="pm") or
    "mean [low, high]" (style="range") for direct use in result tables."""
    mean = fmt.format(summary["mean"])
    if style == "range":
        return f"{mean} [{fmt.format(summary['ci95_low'])}, {fmt.format(summary['ci95_high'])}]"
    return f"{mean} ± {fmt.format(summary['margin'])}"
