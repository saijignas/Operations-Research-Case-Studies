"""Wires stages into a production line:

    Raw material -> [Stage 1] -> Buffer -> [Stage 2] -> Buffer -> [Inspection] -> Buffer -> [Stage 3] -> Finished goods

Each stage is 1+ parallel `Server`s (capacity) sharing one input and one
output `simpy.Store`. Buffers *between* stages are capacity-bounded: a
server that finishes a part blocks on `output_buffer.put()` if the
downstream buffer is full, which is exactly how a real blocked/starved
line behaves -- this isn't special-cased, it falls directly out of using
bounded `simpy.Store`s.

The raw-material buffer feeding Stage 1 and the finished-goods buffer
after the last stage are both given a large default capacity (ample
incoming material and shipping capacity are assumed) so the line's
behavior is governed by machine capacity/reliability and the *internal*
buffers actually specified per stage, not by artificial starvation or
backpressure at the line's edges -- a modeling choice, not a hidden
default.
"""

from dataclasses import dataclass

import simpy

from .machine import Part, Server
from .maintenance import CorrectiveMaintenance

LARGE_BUFFER_CAPACITY = 10_000


@dataclass
class StageConfig:
    name: str
    capacity: int
    processing_time_fn: callable  # (rng) -> float
    failure_time_fn: callable  # (rng) -> float
    repair_time_fn: callable  # (rng) -> float
    operating_cost_per_hour: float
    output_buffer_capacity: int  # capacity of the buffer AFTER this stage (ignored for the last stage -- see module docstring)
    maintenance_policy: object = None  # defaults to CorrectiveMaintenance if None
    unplanned_repair_cost: float = 0.0
    maintenance_time_fn: callable = None  # (rng) -> float; defaults to repair_time_fn if None


class ProductionLine:
    def __init__(self, env, rng, stage_configs: list, arrival_time_fn, raw_material_buffer_capacity: int = LARGE_BUFFER_CAPACITY, monitor_interval: float = 1.0):
        self.env = env
        self.rng = rng
        self.stage_configs = stage_configs
        self.arrival_time_fn = arrival_time_fn

        self.buffers = [simpy.Store(env, capacity=raw_material_buffer_capacity)]
        for i, stage in enumerate(stage_configs):
            is_last = i == len(stage_configs) - 1
            capacity = LARGE_BUFFER_CAPACITY if is_last else stage.output_buffer_capacity
            self.buffers.append(simpy.Store(env, capacity=capacity))

        self.stages = {}
        for i, stage in enumerate(stage_configs):
            input_buffer = self.buffers[i]
            output_buffer = self.buffers[i + 1]
            policy = stage.maintenance_policy or CorrectiveMaintenance()
            servers = [
                Server(
                    env=env,
                    name=f"{stage.name}#{k}",
                    rng=rng,
                    input_buffer=input_buffer,
                    output_buffer=output_buffer,
                    processing_time_fn=lambda fn=stage.processing_time_fn: fn(rng),
                    failure_time_fn=lambda fn=stage.failure_time_fn: fn(rng),
                    repair_time_fn=lambda fn=stage.repair_time_fn: fn(rng),
                    maintenance_policy=policy,
                    operating_cost_per_hour=stage.operating_cost_per_hour,
                    unplanned_repair_cost=stage.unplanned_repair_cost,
                    maintenance_time_fn=(lambda fn=stage.maintenance_time_fn: fn(rng)) if stage.maintenance_time_fn else None,
                )
                for k in range(stage.capacity)
            ]
            self.stages[stage.name] = servers

        self.finished_goods = self.buffers[-1]
        self.parts_released = 0
        self.queue_length_samples = {stage.name: [] for stage in stage_configs}
        self.wip_samples = []
        self.time_samples = []

        env.process(self._generate_arrivals())
        env.process(self._monitor(monitor_interval))

    def _generate_arrivals(self):
        part_id = 0
        while True:
            yield self.env.timeout(self.arrival_time_fn(self.rng))
            part = Part(id=part_id, arrival_time=self.env.now)
            part_id += 1
            yield self.buffers[0].put(part)
            self.parts_released += 1

    def _monitor(self, interval):
        # WIP = anything released but not yet in finished goods: queued in
        # any inter-stage buffer, plus a part actively on any server
        # (including the last stage -- a part being processed by Stage 3
        # is WIP until it lands in finished_goods).
        while True:
            self.time_samples.append(self.env.now)
            wip = 0
            for i, stage in enumerate(self.stage_configs):
                queue_len = len(self.buffers[i].items)
                self.queue_length_samples[stage.name].append(queue_len)
                wip += queue_len
                wip += sum(1 for server in self.stages[stage.name] if server.holds_a_part)
            self.wip_samples.append(wip)
            yield self.env.timeout(interval)

    def parts_completed(self) -> int:
        last_stage_name = self.stage_configs[-1].name
        return sum(server.parts_completed for server in self.stages[last_stage_name])

    def all_servers(self):
        for stage in self.stage_configs:
            for server in self.stages[stage.name]:
                yield stage.name, server
