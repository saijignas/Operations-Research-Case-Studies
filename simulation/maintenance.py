"""Three maintenance policies, sharing one interface: `next_interval()`
returns the accumulated-operating-time interval after which a server
should be pulled offline for scheduled maintenance (math.inf means "never
-- only repair on actual failure").

All three differ only in *how that interval is chosen*, not in the
mechanism that acts on it (Server, in machine.py, treats every policy
identically: whichever comes first between the failure clock and the
maintenance clock wins). This is a deliberate simplification: the
interesting engineering question this project asks isn't "does scheduled
maintenance exist," it's "how well-informed is the schedule" --
Preventive uses a human-guessed round number, RiskThreshold derives its
interval from the actual (assumed-known) Weibull hazard function.
"""

import math

from .distributions import weibull_age_for_hazard


class CorrectiveMaintenance:
    """Run to failure. No proactive maintenance at all."""

    name = "corrective"
    cost_per_event = 0.0

    def next_interval(self) -> float:
        return math.inf


class PreventiveMaintenance:
    """Service every `interval` hours of accumulated operating time,
    regardless of the machine's actual condition -- a simple, common
    real-world rule of thumb that may be too frequent (wasted cost) or
    too infrequent (still many failures) relative to the machine's real
    failure distribution, since it isn't derived from one."""

    name = "preventive"

    def __init__(self, interval: float, cost_per_event: float):
        self.interval = interval
        self.cost_per_event = cost_per_event

    def next_interval(self) -> float:
        return self.interval


class RiskThresholdMaintenance:
    """Service whenever the instantaneous failure hazard would otherwise
    cross `hazard_target` -- i.e., derive the interval from the machine's
    actual (Weibull) wear-out curve instead of guessing a round number.
    Represents a facility that actually models its failure risk (e.g.
    from condition monitoring or run-to-failure history) rather than
    following a fixed calendar/usage rule.
    """

    name = "risk_threshold"

    def __init__(self, hazard_target: float, mttf_mean: float, mttf_shape: float, cost_per_event: float):
        self.interval = weibull_age_for_hazard(hazard_target, mttf_mean, mttf_shape)
        self.cost_per_event = cost_per_event

    def next_interval(self) -> float:
        return self.interval
