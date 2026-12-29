import dataclasses
import math

import numpy as np
import pytest

from stochpricer import MonteCarloResult, black_scholes_price, monte_carlo_price

PARAMS = [
    (100.0, 100.0, 1.0, 0.05, 0.20),
    (42.0, 40.0, 0.5, 0.10, 0.20),
    (80.0, 110.0, 2.0, -0.01, 0.35),
    (130.0, 90.0, 0.25, 0.03, 0.60),
    (50.0, 50.0, 5.0 / 12.0, 0.10, 0.40),
]


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("params", PARAMS)
def test_converges_to_black_scholes(params, kind):
    expected = black_scholes_price(*params, kind=kind)
    plain = monte_carlo_price(*params, kind=kind, paths=400_000, seed=1)
    reduced = monte_carlo_price(
        *params, kind=kind, paths=400_000, control_variate=True, seed=1
    )
    assert plain.price == pytest.approx(expected, abs=4.0 * plain.standard_error + 1e-6)
    assert reduced.price == pytest.approx(expected, abs=0.02)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_control_variate_reduces_standard_error(kind):
    params = (100.0, 100.0, 1.0, 0.04, 0.20)
    plain = monte_carlo_price(*params, kind=kind, paths=200_000, seed=2)
    reduced = monte_carlo_price(
        *params, kind=kind, paths=200_000, control_variate=True, seed=2
    )
    assert reduced.standard_error < 0.75 * plain.standard_error


@pytest.mark.parametrize("kind", ["call", "put"])
def test_antithetic_reduces_standard_error(kind):
    params = (100.0, 100.0, 1.0, 0.04, 0.20)
    plain = monte_carlo_price(*params, kind=kind, paths=200_000, seed=3)
    antithetic = monte_carlo_price(
        *params, kind=kind, paths=200_000, antithetic=True, seed=3
    )
    assert antithetic.standard_error < plain.standard_error


def test_combining_variance_reduction_methods_helps_further():
    params = (100.0, 100.0, 1.0, 0.04, 0.20)
    plain = monte_carlo_price(*params, paths=200_000, seed=4)
    reduced = monte_carlo_price(
        *params, paths=200_000, antithetic=True, control_variate=True, seed=4
    )
    assert reduced.standard_error < 0.5 * plain.standard_error
    assert reduced.price == pytest.approx(
        black_scholes_price(*params), abs=0.02
    )


def test_standard_error_shrinks_like_inverse_square_root_of_paths():
    params = (100.0, 100.0, 1.0, 0.04, 0.20)
    small = monte_carlo_price(*params, paths=4_000, seed=5)
    large = monte_carlo_price(*params, paths=16_000, seed=5)
    ratio = small.standard_error / large.standard_error
    assert 1.5 < ratio < 2.5


def test_same_seed_is_deterministic():
    params = (100.0, 100.0, 1.0, 0.04, 0.20)
    first = monte_carlo_price(*params, paths=10_000, antithetic=True, seed=7)
    second = monte_carlo_price(*params, paths=10_000, antithetic=True, seed=7)
    other = monte_carlo_price(*params, paths=10_000, antithetic=True, seed=8)
    assert first == second
    assert first.price != other.price


def test_seed_none_still_prices():
    result = monte_carlo_price(100, 100, 1.0, 0.04, 0.20, paths=50_000)
    assert isinstance(result, MonteCarloResult)
    assert result.price == pytest.approx(black_scholes_price(100, 100, 1.0, 0.04, 0.20), abs=0.5)
    assert result.standard_error > 0.0
    assert math.isfinite(result.price)
    assert math.isfinite(result.standard_error)
    assert result.paths == 50_000


def test_result_is_frozen():
    result = monte_carlo_price(100, 100, 1.0, 0.04, 0.20, paths=1000, seed=0)
    assert isinstance(result.paths, int)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.price = 1.0


def test_put_call_parity_with_common_draws():
    spot, strike, maturity, rate, volatility = 100.0, 100.0, 1.0, 0.04, 0.20
    call = monte_carlo_price(
        spot, strike, maturity, rate, volatility,
        kind="call", paths=200_000, control_variate=True, seed=9,
    )
    put = monte_carlo_price(
        spot, strike, maturity, rate, volatility,
        kind="put", paths=200_000, control_variate=True, seed=9,
    )
    parity = spot - strike * math.exp(-rate * maturity)
    assert call.price - put.price == pytest.approx(parity, abs=0.02)


def test_scales_linearly_with_spot_and_strike():
    base = monte_carlo_price(
        100, 100, 1.0, 0.04, 0.20, kind="put", paths=5000,
        antithetic=True, control_variate=True, seed=10,
    )
    scaled = monte_carlo_price(
        200, 200, 1.0, 0.04, 0.20, kind="put", paths=5000,
        antithetic=True, control_variate=True, seed=10,
    )
    assert scaled.price == pytest.approx(2.0 * base.price, rel=1e-12)
    assert scaled.standard_error == pytest.approx(2.0 * base.standard_error, rel=1e-12)


def test_manual_plain_price():
    spot, strike, maturity, rate, volatility = 100.0, 95.0, 0.75, 0.03, 0.25
    paths = 5
    z = np.random.default_rng(11).standard_normal(paths)
    stock = spot * np.exp(
        (rate - 0.5 * volatility**2) * maturity
        + volatility * math.sqrt(maturity) * z
    )
    values = math.exp(-rate * maturity) * np.maximum(strike - stock, 0.0)
    expected_price = float(values.mean())
    expected_se = float(values.std(ddof=1) / math.sqrt(paths))
    result = monte_carlo_price(
        spot, strike, maturity, rate, volatility, kind="put", paths=paths, seed=11
    )
    assert result.price == pytest.approx(expected_price, rel=1e-12)
    assert result.standard_error == pytest.approx(expected_se, rel=1e-12)


def test_manual_antithetic_price_uses_pair_averages():
    spot, strike, maturity, rate, volatility = 100.0, 100.0, 1.0, 0.04, 0.20
    half = 3
    z = np.random.default_rng(12).standard_normal(half)
    drift = (rate - 0.5 * volatility**2) * maturity
    scale = volatility * math.sqrt(maturity)
    discount = math.exp(-rate * maturity)
    up = discount * np.maximum(
        spot * np.exp(drift + scale * z) - strike, 0.0
    )
    down = discount * np.maximum(
        spot * np.exp(drift - scale * z) - strike, 0.0
    )
    pairs = 0.5 * (up + down)
    result = monte_carlo_price(
        spot, strike, maturity, rate, volatility, kind="call",
        paths=2 * half, antithetic=True, seed=12,
    )
    assert result.price == pytest.approx(float(pairs.mean()), rel=1e-12)
    assert result.standard_error == pytest.approx(
        float(pairs.std(ddof=1) / math.sqrt(half)), rel=1e-12
    )


def test_manual_control_variate_price():
    spot, strike, maturity, rate, volatility = 100.0, 105.0, 0.5, 0.02, 0.30
    paths = 6
    z = np.random.default_rng(13).standard_normal(paths)
    stock = spot * np.exp(
        (rate - 0.5 * volatility**2) * maturity
        + volatility * math.sqrt(maturity) * z
    )
    discount = math.exp(-rate * maturity)
    values = discount * np.maximum(stock - strike, 0.0)
    control = discount * stock
    centered = control - control.mean()
    beta = float(np.dot(values - values.mean(), centered) / np.dot(centered, centered))
    adjusted = values - beta * (control - spot)
    result = monte_carlo_price(
        spot, strike, maturity, rate, volatility, kind="call",
        paths=paths, control_variate=True, seed=13,
    )
    assert result.price == pytest.approx(float(adjusted.mean()), rel=1e-12)
    assert result.standard_error == pytest.approx(
        float(adjusted.std(ddof=1) / math.sqrt(paths)), rel=1e-12
    )


@pytest.mark.parametrize("paths", [0, 1, -5, 2.5, True, "100"])
def test_rejects_invalid_paths(paths):
    with pytest.raises(ValueError, match="paths"):
        monte_carlo_price(100, 100, 1.0, 0.04, 0.20, paths=paths)


def test_rejects_bad_antithetic_path_counts():
    with pytest.raises(ValueError, match="at least 4"):
        monte_carlo_price(100, 100, 1.0, 0.04, 0.20, paths=2, antithetic=True)
    with pytest.raises(ValueError, match="even"):
        monte_carlo_price(100, 100, 1.0, 0.04, 0.20, paths=5, antithetic=True)


@pytest.mark.parametrize("flag", [1, "yes", None])
def test_rejects_non_boolean_flags(flag):
    with pytest.raises(ValueError, match="antithetic"):
        monte_carlo_price(100, 100, 1.0, 0.04, 0.20, antithetic=flag)
    with pytest.raises(ValueError, match="control_variate"):
        monte_carlo_price(100, 100, 1.0, 0.04, 0.20, control_variate=flag)


@pytest.mark.parametrize("seed", [-1, 1.5, True, "0"])
def test_rejects_invalid_seed(seed):
    with pytest.raises(ValueError, match="seed"):
        monte_carlo_price(100, 100, 1.0, 0.04, 0.20, paths=100, seed=seed)


def test_rejects_invalid_option_inputs():
    with pytest.raises(ValueError, match="kind"):
        monte_carlo_price(100, 100, 1.0, 0.04, 0.20, kind="straddle")
    with pytest.raises(ValueError, match="spot"):
        monte_carlo_price(0, 100, 1.0, 0.04, 0.20)
    with pytest.raises(ValueError, match="volatility"):
        monte_carlo_price(100, 100, 1.0, 0.04, float("nan"))
