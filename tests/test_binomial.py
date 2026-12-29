import math

import pytest

from stochpricer import binomial_tree_price, black_scholes_price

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
    price = binomial_tree_price(*params, kind=kind, steps=512)
    assert price == pytest.approx(expected, abs=0.01)


def test_error_shrinks_with_more_steps():
    params = (100.0, 100.0, 1.0, 0.04, 0.20)
    expected = black_scholes_price(*params, kind="call")
    coarse = abs(binomial_tree_price(*params, kind="call", steps=16) - expected)
    fine = abs(binomial_tree_price(*params, kind="call", steps=512) - expected)
    assert fine < coarse / 10.0


def test_reference_values():
    assert binomial_tree_price(100, 100, 1.0, 0.04, 0.20, kind="call", steps=100) == pytest.approx(
        9.905183, abs=1e-6
    )
    assert binomial_tree_price(
        50, 50, 5.0 / 12.0, 0.10, 0.40, kind="put", steps=2000, american=True
    ) == pytest.approx(4.283922, abs=1e-5)


def test_put_call_parity():
    for params in PARAMS:
        spot, strike, maturity, rate, _ = params
        call = binomial_tree_price(*params, kind="call", steps=50)
        put = binomial_tree_price(*params, kind="put", steps=50)
        parity = spot - strike * math.exp(-rate * maturity)
        assert call - put == pytest.approx(parity, abs=1e-10)


def test_scales_linearly_with_spot_and_strike():
    base = binomial_tree_price(100, 100, 1.0, 0.04, 0.20, kind="put", steps=64)
    scaled = binomial_tree_price(200, 200, 1.0, 0.04, 0.20, kind="put", steps=64)
    assert scaled == pytest.approx(2.0 * base, rel=1e-12)


def test_american_put_is_worth_more_than_european():
    params = (100.0, 100.0, 1.0, 0.04, 0.20)
    european = binomial_tree_price(*params, kind="put", steps=200, american=False)
    american = binomial_tree_price(*params, kind="put", steps=200, american=True)
    assert american > european
    assert american >= max(100.0 - 100.0, 0.0)


def test_american_put_at_least_intrinsic_value():
    for spot in (60.0, 80.0, 100.0, 120.0):
        value = binomial_tree_price(spot, 100, 2.0, 0.08, 0.25, kind="put", steps=100, american=True)
        assert value >= max(100.0 - spot, 0.0)


def test_american_call_equals_european_call_without_dividends():
    params = (100.0, 90.0, 1.0, 0.05, 0.25)
    european = binomial_tree_price(*params, kind="call", steps=200, american=False)
    american = binomial_tree_price(*params, kind="call", steps=200, american=True)
    assert american == pytest.approx(european, abs=1e-12)


def test_one_step_tree_matches_discounted_expectation():
    spot, strike, maturity, rate, volatility = 100.0, 100.0, 1.0, 0.05, 0.20
    up = math.exp(volatility * math.sqrt(maturity))
    down = 1.0 / up
    probability = (math.exp(rate * maturity) - down) / (up - down)
    expected = math.exp(-rate * maturity) * (
        probability * max(spot * up - strike, 0.0)
        + (1.0 - probability) * max(spot * down - strike, 0.0)
    )
    assert binomial_tree_price(
        spot, strike, maturity, rate, volatility, kind="call", steps=1
    ) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("steps", [0, -10, 1.5, True, "100"])
def test_rejects_invalid_steps(steps):
    with pytest.raises(ValueError, match="steps"):
        binomial_tree_price(100, 100, 1.0, 0.04, 0.20, steps=steps)


@pytest.mark.parametrize("american", [1, "yes", None])
def test_rejects_non_boolean_american(american):
    with pytest.raises(ValueError, match="american"):
        binomial_tree_price(100, 100, 1.0, 0.04, 0.20, american=american)


def test_rejects_invalid_option_inputs():
    with pytest.raises(ValueError, match="kind"):
        binomial_tree_price(100, 100, 1.0, 0.04, 0.20, kind="straddle")
    with pytest.raises(ValueError, match="spot"):
        binomial_tree_price(0, 100, 1.0, 0.04, 0.20)
    with pytest.raises(ValueError, match="volatility"):
        binomial_tree_price(100, 100, 1.0, 0.04, float("nan"))


@pytest.mark.parametrize("rate", [0.5, -0.5])
def test_rejects_tree_with_probability_outside_unit_interval(rate):
    with pytest.raises(ValueError, match="probability"):
        binomial_tree_price(100, 100, 1.0, rate, 0.01, steps=2)
