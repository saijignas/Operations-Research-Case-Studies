import math

import simpy

from simulation.line import ProductionLine, StageConfig


def _no_failure_stage(name, processing_time, capacity=1, output_buffer_capacity=10, cost=5.0):
    return StageConfig(
        name=name,
        capacity=capacity,
        processing_time_fn=lambda rng, t=processing_time: t,
        failure_time_fn=lambda rng: math.inf,
        repair_time_fn=lambda rng: 0.0,
        operating_cost_per_hour=cost,
        output_buffer_capacity=output_buffer_capacity,
    )


def test_two_stage_line_throughput_is_bounded_by_the_slower_stage():
    env = simpy.Environment()
    rng = None
    # Stage 1 is fast (2h/part), Stage 2 is slow (5h/part) -- Stage 2 is
    # the bottleneck, so completed throughput should track ~1 part/5h,
    # not the faster stage's rate, regardless of ample arrivals/buffer.
    stages = [_no_failure_stage("M1", 2.0), _no_failure_stage("M2", 5.0)]
    line = ProductionLine(env, rng, stages, arrival_time_fn=lambda rng: 1.0)
    horizon = 100.0
    env.run(until=horizon)

    completed = line.parts_completed()
    theoretical_max_by_bottleneck = horizon / 5.0  # 20
    theoretical_max_by_fast_stage_alone = horizon / 2.0  # 50

    assert completed <= theoretical_max_by_bottleneck  # never exceeds the bottleneck's own ceiling
    assert completed < theoretical_max_by_fast_stage_alone  # meaningfully throttled, not running at the fast stage's rate
    assert completed >= theoretical_max_by_bottleneck - 2  # close to the bottleneck ceiling (small startup slack)


def test_parts_released_tracks_arrivals_independent_of_completions():
    env = simpy.Environment()
    stages = [_no_failure_stage("M1", 100.0)]  # deliberately slower than the horizon so nothing completes
    line = ProductionLine(env, None, stages, arrival_time_fn=lambda rng: 1.0)
    env.run(until=10.0)

    # Arrivals land at t=1,2,...,10, but SimPy's run(until=X) doesn't
    # execute an event scheduled at exactly X -- so 9 arrivals (t=1..9)
    # have landed by the time the run stops, not 10.
    assert line.parts_released == 9
    assert line.parts_completed() == 0  # M1 hasn't finished its first part yet (needs 100h)


def test_small_buffer_blocks_upstream_stage_reducing_its_effective_output():
    # Same fast/slow pairing as above, but the inter-stage buffer can
    # hold only 1 part -- Stage 1 should spend real time blocked, and the
    # line's completed count should still be bottleneck-bound (blocking
    # doesn't change the ultimate ceiling, just how Stage 1 experiences
    # it while waiting on Stage 2).
    env = simpy.Environment()
    stages = [_no_failure_stage("M1", 2.0, output_buffer_capacity=1), _no_failure_stage("M2", 5.0, output_buffer_capacity=1)]
    line = ProductionLine(env, None, stages, arrival_time_fn=lambda rng: 1.0)
    env.run(until=100.0)

    m1 = line.stages["M1"][0]
    assert m1.blocked_time > 0  # M1 genuinely waits on the slower downstream stage
    assert line.parts_completed() <= 100.0 / 5.0


def test_monitor_samples_queue_length_and_wip_over_time():
    env = simpy.Environment()
    stages = [_no_failure_stage("M1", 2.0), _no_failure_stage("M2", 5.0)]
    line = ProductionLine(env, None, stages, arrival_time_fn=lambda rng: 1.0, monitor_interval=1.0)
    env.run(until=20.0)

    assert len(line.time_samples) == 20
    assert len(line.queue_length_samples["M1"]) == 20
    assert len(line.wip_samples) == 20
    assert max(line.wip_samples) > 0  # the line actually has work in it at some point
    assert all(w >= 0 for w in line.wip_samples)


def test_wait_time_at_downstream_stage_excludes_upstream_processing_time():
    # part0 arrives at t=1, M1 (1h/part) is idle and takes it immediately,
    # finishing at t=2 and handing it straight to an idle M2 (5h/part).
    # M2's wait time for this part should be 0 -- it was free and ready
    # the instant the part arrived. If `part.arrival_time` were never
    # updated on handoff (the bug), M2 would instead see
    # now(2) - original_arrival(1) = 1.0h of "wait" that never actually
    # happened at M2's own queue -- it's M1's processing time leaking in.
    env = simpy.Environment()
    stages = [_no_failure_stage("M1", 1.0, output_buffer_capacity=1000), _no_failure_stage("M2", 5.0, output_buffer_capacity=1000)]
    line = ProductionLine(env, None, stages, arrival_time_fn=lambda rng: 1.0)
    env.run(until=3.0)

    m2 = line.stages["M2"][0]
    assert m2.wait_times[0] == 0.0


def test_stage_capacity_of_two_roughly_doubles_bottleneck_throughput():
    # Doubling the bottleneck stage's server count should let the line
    # keep pace with a faster upstream stage instead of being throttled.
    env = simpy.Environment()
    stages = [_no_failure_stage("M1", 2.0), _no_failure_stage("M2", 5.0, capacity=2)]
    line = ProductionLine(env, None, stages, arrival_time_fn=lambda rng: 1.0)
    env.run(until=100.0)

    single_server_ceiling = 100.0 / 5.0  # 20
    assert line.parts_completed() > single_server_ceiling  # two parallel M2 servers roughly double effective capacity
