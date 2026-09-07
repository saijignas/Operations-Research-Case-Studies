import math

import pytest
import simpy

from simulation.line import ProductionLine, StageConfig
from simulation.metrics import line_metrics


def _stage(name, processing_time, capacity=1, cost=5.0, output_buffer_capacity=10):
    return StageConfig(
        name=name,
        capacity=capacity,
        processing_time_fn=lambda rng, t=processing_time: t,
        failure_time_fn=lambda rng: math.inf,
        repair_time_fn=lambda rng: 0.0,
        operating_cost_per_hour=cost,
        output_buffer_capacity=output_buffer_capacity,
    )


def test_bottleneck_identified_as_the_slower_higher_utilization_stage():
    env = simpy.Environment()
    stages = [_stage("Fast", 2.0), _stage("Slow", 8.0)]
    line = ProductionLine(env, None, stages, arrival_time_fn=lambda rng: 1.0)
    env.run(until=200.0)

    metrics = line_metrics(line, horizon=200.0)
    assert metrics["bottleneck_stage"] == "Slow"
    assert metrics["stages"]["Slow"]["utilization"] > metrics["stages"]["Fast"]["utilization"]


def test_throughput_per_hour_matches_completed_over_horizon():
    env = simpy.Environment()
    stages = [_stage("M1", 4.0)]
    line = ProductionLine(env, None, stages, arrival_time_fn=lambda rng: 1.0)
    env.run(until=100.0)

    metrics = line_metrics(line, horizon=100.0)
    assert metrics["throughput_per_hour"] == pytest.approx(metrics["parts_completed"] / 100.0)


def test_operating_cost_matches_operating_time_times_rate():
    env = simpy.Environment()
    stages = [_stage("M1", 4.0, cost=10.0)]
    line = ProductionLine(env, None, stages, arrival_time_fn=lambda rng: 1.0)
    env.run(until=100.0)

    metrics = line_metrics(line, horizon=100.0)
    m1_operating_time = metrics["stages"]["M1"]["operating_time_total"]
    assert metrics["stages"]["M1"]["operating_cost"] == pytest.approx(m1_operating_time * 10.0)


def test_lost_production_is_zero_with_no_downtime():
    env = simpy.Environment()
    stages = [_stage("M1", 4.0)]
    line = ProductionLine(env, None, stages, arrival_time_fn=lambda rng: 1.0)
    env.run(until=100.0)

    metrics = line_metrics(line, horizon=100.0)
    assert metrics["lost_production_units_at_bottleneck"] == 0.0
    assert metrics["stages"]["M1"]["downtime_hours"] == 0.0


def test_lost_production_is_positive_when_bottleneck_has_downtime():
    env = simpy.Environment()
    # M1 fails predictably every 20h of operating time, taking 5h to repair.
    stage = StageConfig(
        name="M1",
        capacity=1,
        processing_time_fn=lambda rng: 4.0,
        failure_time_fn=lambda rng: 20.0,
        repair_time_fn=lambda rng: 5.0,
        operating_cost_per_hour=5.0,
        output_buffer_capacity=10,
    )
    env = simpy.Environment()
    line = ProductionLine(env, None, [stage], arrival_time_fn=lambda rng: 1.0)
    env.run(until=200.0)

    metrics = line_metrics(line, horizon=200.0)
    assert metrics["stages"]["M1"]["downtime_hours"] > 0
    assert metrics["lost_production_units_at_bottleneck"] > 0


def test_avg_wip_and_max_wip_are_consistent_with_samples():
    env = simpy.Environment()
    stages = [_stage("Fast", 2.0), _stage("Slow", 8.0)]
    line = ProductionLine(env, None, stages, arrival_time_fn=lambda rng: 1.0, monitor_interval=0.5)
    env.run(until=100.0)

    metrics = line_metrics(line, horizon=100.0)
    assert metrics["avg_wip"] <= metrics["max_wip"]
    assert metrics["max_wip"] == max(line.wip_samples)
