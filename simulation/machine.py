"""A `Server` is one physical machine unit at a stage: pulls parts from
`input_buffer`, processes them, and puts finished parts in
`output_buffer`. A stage with capacity N is simply N independent Server
instances sharing the same input/output buffers -- SimPy `Store`s handle
concurrent get()/put() from multiple processes correctly on their own,
so no extra coordination code is needed for parallel servers.

Both the failure clock and the maintenance clock are driven by
accumulated OPERATING time (time spent actually processing a part), not
wall-clock time -- a deliberate modeling choice (consistent with
usage-based wear models like aircraft engine flight-hours) that also
sidesteps a real SimPy correctness hazard: interrupting a process that's
suspended on a `Store.get()` request can leave an orphaned request
registered with the store. Because failure/maintenance can only trigger
while a server is actively inside its processing timeout (never while
idle waiting for a part), this implementation never needs to interrupt a
`get()` wait at all -- the race between "job finishes," "failure
occurs," and "maintenance is due" is resolved with plain arithmetic
inside the processing loop.
"""

from dataclasses import dataclass, field


@dataclass
class Part:
    id: int
    arrival_time: float
    stage_wait_times: dict = field(default_factory=dict)


class Server:
    def __init__(
        self,
        env,
        name: str,
        rng,
        input_buffer,
        output_buffer,
        processing_time_fn,
        failure_time_fn,
        repair_time_fn,
        maintenance_policy,
        operating_cost_per_hour: float,
        unplanned_repair_cost: float = 0.0,
        maintenance_time_fn=None,
        monitor=None,
    ):
        self.env = env
        self.name = name
        self.rng = rng
        self.input_buffer = input_buffer
        self.output_buffer = output_buffer
        self.processing_time_fn = processing_time_fn
        self.failure_time_fn = failure_time_fn
        self.repair_time_fn = repair_time_fn
        # A SCHEDULED service is typically much faster than an unplanned
        # repair -- parts on hand, no diagnosis or fault-finding, no risk
        # of the failure having damaged anything else. Defaults to
        # `repair_time_fn` if not given (e.g. for CorrectiveMaintenance,
        # which never uses it anyway), but a real preventive/risk-based
        # policy should supply a genuinely shorter distribution here --
        # otherwise more frequent scheduled stops just means more
        # equally-long outages, which can never be a net win and would
        # make the whole maintenance-policy comparison meaningless.
        self.maintenance_time_fn = maintenance_time_fn or repair_time_fn
        self.maintenance_policy = maintenance_policy
        self.operating_cost_per_hour = operating_cost_per_hour
        # Cost of an UNPLANNED repair -- distinct from (and typically
        # higher than) `maintenance_policy.cost_per_event`, the cost of a
        # SCHEDULED service. Real emergency repairs cost more: rush
        # parts, overtime labor, risk of secondary damage from running to
        # failure. Without this, run-to-failure (CorrectiveMaintenance,
        # cost_per_event=0.0) would look artificially free in a maintenance-
        # cost comparison, when its real cost shows up as lost throughput,
        # not zero dollars.
        self.unplanned_repair_cost = unplanned_repair_cost
        self.monitor = monitor

        # "idle": waiting for a part. "processing": actively working one.
        # "blocked": finished a part but the downstream buffer is full, so
        # it can't hand it off (and can't pull a new part either) --
        # holding the finished part the whole time, distinct from both
        # active processing and true idleness. "down": failed/under
        # maintenance (always mid-job, since both clocks only run while
        # processing -- see module docstring).
        self.state = "idle"
        self.parts_completed = 0
        self.operating_time = 0.0
        self.downtime = 0.0
        self.blocked_time = 0.0
        self.n_failures = 0
        self.n_scheduled_maintenance = 0
        self.maintenance_cost = 0.0
        self.repair_cost = 0.0
        self.operating_cost = 0.0
        self.wait_times = []

        self.action = env.process(self._run())

    @property
    def holds_a_part(self) -> bool:
        """True whenever this server currently has a part in its
        possession (processing it, blocked holding it, or down mid-job)
        -- the condition line.py's WIP monitor needs, since a part isn't
        "gone" just because the server briefly isn't actively processing."""
        return self.state != "idle"

    def _reset_clocks(self):
        self._time_to_failure = self.failure_time_fn()
        self._time_to_maintenance = self.maintenance_policy.next_interval()

    def _run(self):
        self._reset_clocks()
        while True:
            part = yield self.input_buffer.get()
            self.wait_times.append(self.env.now - part.arrival_time)
            self.state = "processing"
            remaining = self.processing_time_fn()

            while remaining > 1e-9:
                step = min(remaining, self._time_to_failure, self._time_to_maintenance)
                yield self.env.timeout(step)

                self.operating_time += step
                self.operating_cost += step * self.operating_cost_per_hour
                remaining -= step
                self._time_to_failure -= step
                self._time_to_maintenance -= step

                if self._time_to_failure <= 1e-9:
                    yield from self._repair(planned=False)
                elif self._time_to_maintenance <= 1e-9:
                    yield from self._repair(planned=True)

            self.parts_completed += 1
            self.state = "blocked"
            block_start = self.env.now
            yield self.output_buffer.put(part)
            # Mark this as the part's arrival time at the NEXT stage's
            # queue -- without this, `wait_times` at every downstream
            # stage would measure cumulative dwell time since the part's
            # original system entry (including every upstream stage's
            # own processing/blocking time), not that stage's own local
            # queueing delay, which is what avg_wait_time is supposed to
            # report.
            part.arrival_time = self.env.now
            self.blocked_time += self.env.now - block_start
            self.state = "idle"

    def _repair(self, planned: bool):
        self.state = "down"
        start = self.env.now
        duration = self.maintenance_time_fn() if planned else self.repair_time_fn()
        yield self.env.timeout(duration)
        self.downtime += self.env.now - start
        if planned:
            self.n_scheduled_maintenance += 1
            self.maintenance_cost += self.maintenance_policy.cost_per_event
        else:
            self.n_failures += 1
            self.repair_cost += self.unplanned_repair_cost
        self._reset_clocks()
        self.state = "processing"
