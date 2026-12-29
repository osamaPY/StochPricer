"""Monte Carlo pricing for European options with variance reduction."""

import math
import numbers
from dataclasses import dataclass

import numpy as np

from ._validation import _validate


@dataclass(frozen=True)
class MonteCarloResult:
    """Price estimate and its standard error.

    standard_error is the sample standard deviation of the estimator divided
    by the square root of the number of independent units (path pairs when
    antithetic=True). It does not include the uncertainty in the control
    variate coefficient.
    """

    price: float
    standard_error: float
    paths: int


def monte_carlo_price(
    spot,
    strike,
    maturity,
    rate,
    volatility,
    kind="call",
    paths=100_000,
    antithetic=False,
    control_variate=False,
    seed=None,
):
    """Price a European call or put under Black-Scholes by Monte Carlo.

    The terminal stock price is sampled in one step from its risk-neutral
    lognormal distribution. antithetic=True pairs every normal draw with its
    negative, so paths must be even and at least 4. control_variate=True uses
    the discounted terminal stock price (expectation spot) as a control variate
    with its coefficient estimated from the same sample. seed makes the result
    reproducible.
    """
    spot, strike, maturity, rate, volatility = _validate(
        spot, strike, maturity, rate, volatility, kind
    )
    if isinstance(paths, bool) or not isinstance(paths, numbers.Integral):
        raise ValueError("paths must be an integer")
    paths = int(paths)
    if not isinstance(antithetic, bool):
        raise ValueError("antithetic must be a boolean")
    if not isinstance(control_variate, bool):
        raise ValueError("control_variate must be a boolean")
    minimum = 4 if antithetic else 2
    if paths < minimum:
        raise ValueError(f"paths must be at least {minimum}")
    if antithetic and paths % 2:
        raise ValueError("paths must be even when antithetic=True")
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, numbers.Integral):
            raise ValueError("seed must be a non-negative integer or None")
        seed = int(seed)
        if seed < 0:
            raise ValueError("seed must be a non-negative integer or None")

    rng = np.random.default_rng(seed)
    if antithetic:
        half = paths // 2
        positive = rng.standard_normal(half)
        z = np.concatenate((positive, -positive))
    else:
        z = rng.standard_normal(paths)

    sqrt_t = math.sqrt(maturity)
    stock = spot * np.exp(
        (rate - 0.5 * volatility**2) * maturity + volatility * sqrt_t * z
    )
    discount = math.exp(-rate * maturity)
    if kind == "call":
        values = discount * np.maximum(stock - strike, 0.0)
    else:
        values = discount * np.maximum(strike - stock, 0.0)
    control = discount * stock

    if antithetic:
        values = 0.5 * (values[:half] + values[half:])
        control = 0.5 * (control[:half] + control[half:])

    if control_variate:
        centered_control = control - control.mean()
        variance = float(np.dot(centered_control, centered_control))
        if variance > 0.0:
            covariance = float(np.dot(values - values.mean(), centered_control))
            beta = covariance / variance
            values = values - beta * (control - spot)

    price = float(values.mean())
    standard_error = float(values.std(ddof=1) / math.sqrt(values.size))
    return MonteCarloResult(price=price, standard_error=standard_error, paths=paths)
