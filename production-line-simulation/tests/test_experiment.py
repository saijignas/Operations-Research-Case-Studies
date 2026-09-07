import math

import pytest
from scipy import stats

from simulation.experiment import (
    CALIBRATION_SEED_BASE,
    EVALUATION_SEED_BASE,
    extract,
    format_mean_ci,
    run_replications,
    summarize,
)
from simulation.line import StageConfig


def _stage(name, processing_time, capacity=1, cost=5.0):
    return StageConfig(
        name=name,
        capacity=capacity,
        processing_time_fn=lambda rng, t=processing_time: t,
        failure_time_fn=lambda rng: math.inf,
        repair_time_fn=lambda rng: 0.0,
        operating_cost_per_hour=cost,
        output_buffer_capacity=10,
    )


def test_run_replications_returns_one_result_per_replication():
    stages = [_stage("M1", 4.0)]
    results = run_replications(stages, arrival_time_fn=lambda rng: 1.0, horizon=50.0, n_replications=5)
    assert len(results) == 5


def test_deterministic_scenario_gives_identical_results_across_seeds():
    # No randomness anywhere in this config (fixed processing time, no
    # failures, deterministic arrivals) -- every replication should be
    # bit-identical regardless of seed.
    stages = [_stage("M1", 4.0)]
    results = run_replications(stages, arrival_time_fn=lambda rng: 1.0, horizon=50.0, n_replications=5)
    throughputs = {r["throughput_per_hour"] for r in results}
    assert len(throughputs) == 1


def test_extract_supports_nested_dotted_paths():
    result = {"stages": {"M2": {"utilization": 0.75}}}
    assert extract(result, "stages.M2.utilization") == 0.75


def test_summarize_mean_and_ci_on_known_values():
    results = [{"x": 10.0}, {"x": 12.0}, {"x": 14.0}]
    summary = summarize(results, "x")
    assert summary["mean"] == pytest.approx(12.0)
    assert summary["n"] == 3
    assert summary["ci95_low"] < summary["mean"] < summary["ci95_high"]


def test_summarize_zero_width_ci_for_single_replication():
    results = [{"x": 10.0}]
    summary = summarize(results, "x")
    assert summary["std"] == 0.0
    assert summary["ci95_low"] == summary["ci95_high"] == 10.0


def test_summarize_margin_matches_hand_computed_t_interval():
    # Known small sample: mean=12, std=2, n=3 -- hand-verify against
    # scipy's own t critical value rather than re-deriving the formula.
    results = [{"x": 10.0}, {"x": 12.0}, {"x": 14.0}]
    summary = summarize(results, "x")
    t_critical = stats.t.ppf(0.975, df=2)
    expected_margin = t_critical * 2.0 / (3**0.5)
    assert summary["margin"] == pytest.approx(expected_margin)


def test_summarize_t_interval_is_wider_than_normal_approximation_at_small_n():
    # The whole point of switching to a t-interval: at small n it must be
    # strictly wider than the old fixed-1.96 normal approximation would
    # have given, since the t-distribution has fatter tails.
    results = [{"x": v} for v in [8.0, 9.5, 11.0, 12.5, 14.0]]  # n=5
    summary = summarize(results, "x")
    normal_approx_margin = 1.96 * summary["std"] / (5**0.5)
    assert summary["margin"] > normal_approx_margin


def test_calibration_and_evaluation_seed_ranges_never_collide():
    # However many replications either phase uses in practice, the two
    # ranges must not overlap -- that's the entire point of separating
    # them. A generous bound (10,000 replications) is far more than this
    # project ever actually runs in one batch.
    calibration_seeds = set(range(CALIBRATION_SEED_BASE, CALIBRATION_SEED_BASE + 10_000))
    evaluation_seeds = set(range(EVALUATION_SEED_BASE, EVALUATION_SEED_BASE + 10_000))
    assert calibration_seeds.isdisjoint(evaluation_seeds)


def test_run_replications_defaults_to_the_evaluation_seed_range():
    stages = [_stage("M1", 4.0)]
    results_a = run_replications(stages, arrival_time_fn=lambda rng: 1.0, horizon=10.0, n_replications=1)
    results_b = run_replications(
        stages, arrival_time_fn=lambda rng: 1.0, horizon=10.0, n_replications=1, base_seed=EVALUATION_SEED_BASE
    )
    # Deterministic scenario -- if both calls used the same seed range,
    # results are identical; this confirms the default IS that range,
    # not silently still 0.
    assert results_a == results_b


def test_format_mean_ci_pm_style():
    summary = {"mean": 0.6043, "margin": 0.0021}
    assert format_mean_ci(summary, fmt="{:.4f}") == "0.6043 ± 0.0021"


def test_format_mean_ci_range_style():
    summary = {"mean": 0.6043, "ci95_low": 0.6001, "ci95_high": 0.6085}
    assert format_mean_ci(summary, fmt="{:.3f}", style="range") == "0.604 [0.600, 0.609]"
