"""Black-Scholes prices and Greeks for European options without dividends."""

import math
import numbers
from dataclasses import dataclass

from scipy.special import ndtr

_SQRT_TWO_PI = math.sqrt(2.0 * math.pi)


@dataclass(frozen=True)
class Greeks:
    """Black-Scholes sensitivities for one European option.

    delta is dV/dS, gamma is d2V/dS2, vega is dV/dvol per unit volatility
    (1.00 means 100 percentage points), and theta is dV/dt per year of
    calendar time passing, so it is negative for a long option when rates
    are non-negative.
    """

    delta: float
    gamma: float
    vega: float
    theta: float


def _real(name, value):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive(name, value):
    result = _real(name, value)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _validate(spot, strike, maturity, rate, volatility, kind):
    spot = _positive("spot", spot)
    strike = _positive("strike", strike)
    maturity = _positive("maturity", maturity)
    rate = _real("rate", rate)
    volatility = _positive("volatility", volatility)
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    return spot, strike, maturity, rate, volatility


def _d1_d2(spot, strike, maturity, rate, volatility):
    vol_time = volatility * math.sqrt(maturity)
    d1 = (math.log(spot) - math.log(strike) + (rate + 0.5 * volatility**2) * maturity) / vol_time
    return d1, d1 - vol_time


def black_scholes_price(spot, strike, maturity, rate, volatility, kind="call"):
    """Price a European call or put under Black-Scholes.

    spot and strike are in the same currency, maturity is in years, rate is
    the continuously compounded risk-free rate and volatility is annualized.
    """
    spot, strike, maturity, rate, volatility = _validate(
        spot, strike, maturity, rate, volatility, kind
    )
    d1, d2 = _d1_d2(spot, strike, maturity, rate, volatility)
    discount = math.exp(-rate * maturity)
    if kind == "call":
        return float(spot * ndtr(d1) - strike * discount * ndtr(d2))
    return float(strike * discount * ndtr(-d2) - spot * ndtr(-d1))


def black_scholes_greeks(spot, strike, maturity, rate, volatility, kind="call"):
    """Return delta, gamma, vega and theta for a European call or put."""
    spot, strike, maturity, rate, volatility = _validate(
        spot, strike, maturity, rate, volatility, kind
    )
    d1, d2 = _d1_d2(spot, strike, maturity, rate, volatility)
    sqrt_t = math.sqrt(maturity)
    discount = math.exp(-rate * maturity)
    pdf_d1 = math.exp(-0.5 * d1 * d1) / _SQRT_TWO_PI
    gamma = pdf_d1 / (spot * volatility * sqrt_t)
    vega = spot * pdf_d1 * sqrt_t
    decay = -spot * pdf_d1 * volatility / (2.0 * sqrt_t)
    if kind == "call":
        delta = float(ndtr(d1))
        theta = decay - rate * strike * discount * ndtr(d2)
    else:
        delta = float(ndtr(d1) - 1.0)
        theta = decay + rate * strike * discount * ndtr(-d2)
    return Greeks(delta=delta, gamma=float(gamma), vega=float(vega), theta=float(theta))
