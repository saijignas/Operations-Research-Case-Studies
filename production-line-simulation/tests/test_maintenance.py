import math

import pytest

from simulation.distributions import weibull_hazard
from simulation.maintenance import CorrectiveMaintenance, PreventiveMaintenance, RiskThresholdMaintenance


def test_corrective_never_triggers_proactively():
    policy = CorrectiveMaintenance()
    assert policy.next_interval() == math.inf
    assert policy.cost_per_event == 0.0


def test_preventive_returns_its_configured_fixed_interval():
    policy = PreventiveMaintenance(interval=40.0, cost_per_event=200.0)
    assert policy.next_interval() == 40.0
    assert policy.cost_per_event == 200.0


def test_risk_threshold_interval_actually_matches_the_target_hazard():
    policy = RiskThresholdMaintenance(hazard_target=0.01, mttf_mean=100.0, mttf_shape=2.0, cost_per_event=150.0)
    achieved_hazard = weibull_hazard(policy.interval, mean=100.0, shape=2.0)
    assert achieved_hazard == pytest.approx(0.01, rel=1e-6)


def test_risk_threshold_stricter_target_gives_shorter_interval():
    # A lower acceptable hazard (more risk-averse) should mean servicing
    # sooner (before risk climbs as high), not later.
    strict = RiskThresholdMaintenance(hazard_target=0.005, mttf_mean=100.0, mttf_shape=2.0, cost_per_event=150.0)
    lenient = RiskThresholdMaintenance(hazard_target=0.02, mttf_mean=100.0, mttf_shape=2.0, cost_per_event=150.0)
    assert strict.interval < lenient.interval
