"""Stochastic sampling helpers, all drawing from a caller-supplied seeded
`numpy.random.Generator` -- no hidden global RNG state, so a full
simulation run (or a single replication within one) is reproducible end
to end from one seed.

Time-to-failure deliberately defaults to Weibull with shape > 1 (wear-out:
failure risk increases with accumulated operating time), not exponential.
With a memoryless (exponential) failure process, preventive maintenance
provides zero expected benefit over run-to-failure -- a real result from
reliability theory, not a simulation quirk -- so a wear-out distribution
is required for the maintenance-policy comparison to be meaningful at
all.
"""

import math


def exponential_mean(rng, mean: float) -> float:
    return float(rng.exponential(mean))


def lognormal_mean(rng, mean: float, cv: float = 0.5) -> float:
    """Lognormal parameterized by its target mean and coefficient of
    variation (std/mean), which is a more intuitive dial than the raw
    mu/sigma of the underlying normal."""
    variance = (cv * mean) ** 2
    sigma2 = math.log(1 + variance / (mean**2))
    sigma = math.sqrt(sigma2)
    mu = math.log(mean) - sigma2 / 2
    return float(rng.lognormal(mu, sigma))


def weibull_mean(rng, mean: float, shape: float = 2.0) -> float:
    """Weibull parameterized by its target mean and shape (shape=1 is
    exponential/memoryless; shape>1 is wear-out -- increasing hazard with
    age; shape<1 is infant-mortality -- decreasing hazard)."""
    scale = mean / math.gamma(1 + 1 / shape)
    return float(scale * rng.weibull(shape))


def weibull_hazard(t: float, mean: float, shape: float = 2.0) -> float:
    """Instantaneous failure hazard rate h(t) at accumulated operating
    time `t`, for a Weibull distribution parameterized the same way as
    `weibull_mean` above."""
    if t <= 0:
        return 0.0
    scale = mean / math.gamma(1 + 1 / shape)
    return (shape / scale) * (t / scale) ** (shape - 1)


def weibull_age_for_hazard(hazard_target: float, mean: float, shape: float = 2.0) -> float:
    """Inverse of `weibull_hazard`: the accumulated operating age at which
    the instantaneous hazard rate first reaches `hazard_target`. This is
    how the risk-threshold maintenance policy derives its service
    interval from a target acceptable failure risk, rather than an
    arbitrarily guessed number."""
    scale = mean / math.gamma(1 + 1 / shape)
    return scale * (hazard_target * scale / shape) ** (1 / (shape - 1))
