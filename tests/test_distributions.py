import numpy as np
import pytest

from simulation.distributions import exponential_mean, lognormal_mean, weibull_age_for_hazard, weibull_hazard, weibull_mean


def test_exponential_mean_converges_to_target_mean():
    rng = np.random.default_rng(1)
    samples = [exponential_mean(rng, 10.0) for _ in range(20000)]
    assert sum(samples) / len(samples) == pytest.approx(10.0, rel=0.05)


def test_lognormal_mean_converges_to_target_mean():
    rng = np.random.default_rng(2)
    samples = [lognormal_mean(rng, 5.0, cv=0.4) for _ in range(20000)]
    assert sum(samples) / len(samples) == pytest.approx(5.0, rel=0.05)


def test_weibull_mean_converges_to_target_mean():
    rng = np.random.default_rng(3)
    samples = [weibull_mean(rng, 100.0, shape=2.0) for _ in range(20000)]
    assert sum(samples) / len(samples) == pytest.approx(100.0, rel=0.05)


def test_weibull_shape_one_is_equivalent_to_exponential():
    # Shape=1 Weibull IS the exponential distribution -- sanity check the
    # parameterization is consistent between the two helpers.
    rng_a, rng_b = np.random.default_rng(4), np.random.default_rng(4)
    weibull_samples = [weibull_mean(rng_a, 50.0, shape=1.0) for _ in range(20000)]
    exp_samples = [exponential_mean(rng_b, 50.0) for _ in range(20000)]
    assert (sum(weibull_samples) / len(weibull_samples)) == pytest.approx(sum(exp_samples) / len(exp_samples), rel=0.1)


def test_weibull_hazard_increases_with_age_for_wearout_shape():
    hazard_early = weibull_hazard(t=10.0, mean=100.0, shape=2.0)
    hazard_late = weibull_hazard(t=200.0, mean=100.0, shape=2.0)
    assert hazard_late > hazard_early


def test_weibull_hazard_zero_at_time_zero():
    assert weibull_hazard(t=0.0, mean=100.0, shape=2.0) == 0.0


def test_weibull_age_for_hazard_is_inverse_of_hazard_function():
    mean, shape = 120.0, 2.5
    target_hazard = 0.02
    age = weibull_age_for_hazard(target_hazard, mean, shape)
    recovered_hazard = weibull_hazard(age, mean, shape)
    assert recovered_hazard == pytest.approx(target_hazard, rel=1e-6)
