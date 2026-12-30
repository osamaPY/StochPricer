"""Shared input validation for option pricing functions."""

import math
import numbers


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


def _market(spot, strike, maturity, rate):
    spot = _positive("spot", spot)
    strike = _positive("strike", strike)
    maturity = _positive("maturity", maturity)
    rate = _real("rate", rate)
    return spot, strike, maturity, rate


def _kind(kind):
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    return kind


def _validate(spot, strike, maturity, rate, volatility, kind):
    spot, strike, maturity, rate = _market(spot, strike, maturity, rate)
    volatility = _positive("volatility", volatility)
    _kind(kind)
    return spot, strike, maturity, rate, volatility
