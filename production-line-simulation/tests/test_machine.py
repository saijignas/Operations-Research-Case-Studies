import math

import pytest
import simpy

from simulation.machine import Part, Server
from simulation.maintenance import CorrectiveMaintenance, PreventiveMaintenance


def _make_server(env, processing_time, failure_time, repair_time, maintenance_policy, input_buffer=None, output_buffer=None, unplanned_repair_cost=0.0):
    input_buffer = input_buffer or simpy.Store(env)
    output_buffer = output_buffer or simpy.Store(env)
    server = Server(
        env=env,
        name="M1",
        rng=None,
        input_buffer=input_buffer,
        output_buffer=output_buffer,
        processing_time_fn=lambda: processing_time,
        failure_time_fn=lambda: failure_time,
        repair_time_fn=lambda: repair_time,
        maintenance_policy=maintenance_policy,
        operating_cost_per_hour=10.0,
        unplanned_repair_cost=unplanned_repair_cost,
    )
    return server, input_buffer, output_buffer


def test_server_processes_parts_with_no_failures():
    env = simpy.Environment()
    server, input_buffer, output_buffer = _make_server(
        env, processing_time=5.0, failure_time=math.inf, repair_time=0.0, maintenance_policy=CorrectiveMaintenance()
    )

    def feed():
        for i in range(3):
            yield input_buffer.put(Part(id=i, arrival_time=env.now))

    env.process(feed())
    env.run(until=20)

    assert server.parts_completed == 3
    assert server.operating_time == 15.0  # 3 parts * 5 hours each
    assert server.n_failures == 0
    assert server.downtime == 0.0
    assert server.operating_cost == 150.0  # 15 operating hours * $10/hr


def test_server_records_wait_time_when_part_arrives_before_server_is_free():
    env = simpy.Environment()
    server, input_buffer, output_buffer = _make_server(
        env, processing_time=5.0, failure_time=math.inf, repair_time=0.0, maintenance_policy=CorrectiveMaintenance()
    )

    def feed():
        yield input_buffer.put(Part(id=0, arrival_time=0.0))
        yield input_buffer.put(Part(id=1, arrival_time=0.0))  # arrives immediately, but server busy until t=5

    env.process(feed())
    env.run(until=20)

    assert server.wait_times[0] == 0.0  # first part: no wait
    assert server.wait_times[1] == 5.0  # second part waited for the first to finish


def test_server_records_unplanned_failure_mid_job_and_resumes_remaining_time():
    env = simpy.Environment()
    # Processing takes 7h; failure_time_fn always returns 4.0, so the
    # first failure hits 4h into the job (3h remaining). Since 3h < the
    # next redrawn time-to-failure (also 4.0, as the fn is constant), the
    # job completes without a second failure -- verifying the remaining
    # 3h of processing correctly resumes after repair rather than
    # restarting the part from scratch or being lost.
    server, input_buffer, output_buffer = _make_server(
        env, processing_time=7.0, failure_time=4.0, repair_time=3.0, maintenance_policy=CorrectiveMaintenance()
    )

    def feed():
        yield input_buffer.put(Part(id=0, arrival_time=0.0))

    env.process(feed())
    env.run(until=100)

    assert server.n_failures == 1
    assert server.downtime == 3.0
    assert server.parts_completed == 1
    assert server.operating_time == 7.0  # full 7h of processing still counted, just interrupted once
    assert len(output_buffer.items) == 1


def test_server_never_fails_or_maintains_while_idle():
    # failure_time is tiny (would "fire" almost immediately), but with no
    # part to process, operating time never accrues, so the clock should
    # never actually trigger until a part arrives.
    env = simpy.Environment()
    server, input_buffer, output_buffer = _make_server(
        env, processing_time=2.0, failure_time=0.1, repair_time=1.0, maintenance_policy=CorrectiveMaintenance()
    )
    env.run(until=50)  # no parts ever fed
    assert server.n_failures == 0
    assert server.parts_completed == 0


def test_server_enters_blocked_state_and_tracks_blocked_time_when_output_full():
    env = simpy.Environment()
    output_buffer = simpy.Store(env, capacity=1)
    server, input_buffer, _ = _make_server(
        env,
        processing_time=5.0,
        failure_time=math.inf,
        repair_time=0.0,
        maintenance_policy=CorrectiveMaintenance(),
        output_buffer=output_buffer,
    )

    def fill_downstream_buffer():
        yield output_buffer.put("occupying-slot")

    def feed():
        yield input_buffer.put(Part(id=0, arrival_time=0.0))

    def drain_at(t):
        yield env.timeout(t)
        yield output_buffer.get()  # frees the slot, unblocking the server

    env.process(fill_downstream_buffer())
    env.process(feed())
    env.process(drain_at(12.0))
    env.run(until=13)

    # Job finishes at t=5 (output_buffer already full) -> blocked from
    # t=5 until the slot frees at t=12 -> 7h blocked.
    assert server.state == "idle"  # unblocked and handed off by t=13
    assert server.blocked_time == pytest.approx(7.0)
    assert server.parts_completed == 1


def test_holds_a_part_is_false_only_when_idle():
    env = simpy.Environment()
    server, input_buffer, _ = _make_server(
        env, processing_time=5.0, failure_time=math.inf, repair_time=0.0, maintenance_policy=CorrectiveMaintenance()
    )
    assert server.holds_a_part is False  # nothing fed yet -- idle

    def feed():
        yield input_buffer.put(Part(id=0, arrival_time=0.0))

    env.process(feed())
    env.run(until=2)  # mid-processing (job takes 5h)
    assert server.state == "processing"
    assert server.holds_a_part is True

    env.run(until=100)
    assert server.state == "idle"
    assert server.holds_a_part is False


def test_unplanned_repair_cost_charged_only_on_actual_failures_not_scheduled_service():
    env = simpy.Environment()
    # No failures (inf), so only scheduled maintenance occurs -- unplanned
    # repair cost should never be charged.
    server, input_buffer, _ = _make_server(
        env,
        processing_time=3.0,
        failure_time=math.inf,
        repair_time=1.0,
        maintenance_policy=PreventiveMaintenance(interval=5.0, cost_per_event=50.0),
        unplanned_repair_cost=999.0,
    )

    def feed():
        for i in range(3):
            yield input_buffer.put(Part(id=i, arrival_time=env.now))

    env.process(feed())
    env.run(until=100)

    assert server.n_failures == 0
    assert server.repair_cost == 0.0
    assert server.maintenance_cost == server.n_scheduled_maintenance * 50.0


def test_unplanned_repair_cost_charged_per_actual_failure():
    env = simpy.Environment()
    server, input_buffer, _ = _make_server(
        env,
        processing_time=7.0,
        failure_time=4.0,
        repair_time=3.0,
        maintenance_policy=CorrectiveMaintenance(),
        unplanned_repair_cost=250.0,
    )

    def feed():
        yield input_buffer.put(Part(id=0, arrival_time=0.0))

    env.process(feed())
    env.run(until=100)

    assert server.n_failures == 1
    assert server.repair_cost == 250.0
    assert server.maintenance_cost == 0.0  # CorrectiveMaintenance never schedules service


def test_scheduled_maintenance_uses_its_own_duration_not_the_repair_time():
    env = simpy.Environment()
    output_buffer = simpy.Store(env)
    server = Server(
        env=env,
        name="M1",
        rng=None,
        input_buffer=simpy.Store(env),
        output_buffer=output_buffer,
        processing_time_fn=lambda: 5.0,
        failure_time_fn=lambda: math.inf,
        repair_time_fn=lambda: 10.0,  # would be a long outage if (mis)used for scheduled service
        maintenance_policy=PreventiveMaintenance(interval=5.0, cost_per_event=50.0),
        operating_cost_per_hour=1.0,
        maintenance_time_fn=lambda: 1.0,  # a real scheduled service is much faster
    )
    input_buffer = server.input_buffer

    def feed():
        yield input_buffer.put(Part(id=0, arrival_time=0.0))

    env.process(feed())
    env.run(until=4.0)  # 4h in: maintenance triggered at t=5's boundary? job needs 5h, interval=5h -- trigger exactly at completion
    env.run(until=100)

    assert server.n_scheduled_maintenance >= 1
    # Total downtime should reflect the SHORT maintenance_time_fn (1.0h
    # per event), not the long repair_time_fn (10.0h) -- if the code
    # regressed to using repair_time_fn for scheduled events too, this
    # would be 10x too large.
    assert server.downtime == pytest.approx(server.n_scheduled_maintenance * 1.0)


def test_maintenance_time_fn_defaults_to_repair_time_fn_when_not_given():
    env = simpy.Environment()
    server, input_buffer, _ = _make_server(
        env,
        processing_time=3.0,
        failure_time=math.inf,
        repair_time=2.0,
        maintenance_policy=PreventiveMaintenance(interval=5.0, cost_per_event=50.0),
    )

    def feed():
        for i in range(3):
            yield input_buffer.put(Part(id=i, arrival_time=env.now))

    env.process(feed())
    env.run(until=100)

    assert server.n_scheduled_maintenance >= 1
    assert server.downtime == pytest.approx(server.n_scheduled_maintenance * 2.0)


def test_preventive_maintenance_triggers_at_fixed_operating_interval():
    env = simpy.Environment()
    # No failures (inf); maintenance every 5h of operating time; each part
    # takes 3h to process -- maintenance should land mid-second-part
    # (5h into cumulative operating time: 3h (part 1) + 2h into part 2).
    server, input_buffer, output_buffer = _make_server(
        env,
        processing_time=3.0,
        failure_time=math.inf,
        repair_time=2.0,
        maintenance_policy=PreventiveMaintenance(interval=5.0, cost_per_event=100.0),
    )

    def feed():
        for i in range(3):
            yield input_buffer.put(Part(id=i, arrival_time=env.now))

    env.process(feed())
    env.run(until=100)

    assert server.n_scheduled_maintenance >= 1
    assert server.maintenance_cost == server.n_scheduled_maintenance * 100.0
    assert server.n_failures == 0
    assert server.parts_completed == 3
