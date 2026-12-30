import math

import pytest

from stochpricer import black_scholes_price, implied_volatility


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize(
    "params, volatility",
    [
        ((100.0, 100.0, 1.0, 0.04), 0.20),
        ((42.0, 40.0, 0.5, 0.10), 0.35),
        ((80.0, 110.0, 2.0, -0.01), 0.15),
        ((130.0, 90.0, 0.25, 0.03), 0.60),
        ((100.0, 100.0, 5.0, 0.02), 0.05),
        ((100.0, 100.0, 0.1, 0.05), 2.0),
    ],
)
def test_round_trip_recovers_input_volatility(kind, params, volatility):
    spot, strike, maturity, rate = params
    price = black_scholes_price(spot, strike, maturity, rate, volatility, kind=kind)
    recovered = implied_volatility(price, spot, strike, maturity, rate, kind=kind)
    assert recovered == pytest.approx(volatility, abs=1e-6)


def test_call_and_put_prices_give_same_volatility():
    params = (100.0, 105.0, 1.5, 0.03)
    call = black_scholes_price(*params, 0.30, kind="call")
    put = black_scholes_price(*params, 0.30, kind="put")
    assert implied_volatility(call, *params, kind="call") == pytest.approx(
        implied_volatility(put, *params, kind="put"), abs=1e-8
    )


def test_default_kind_is_call():
    price = black_scholes_price(100.0, 100.0, 1.0, 0.04, 0.25)
    assert implied_volatility(price, 100.0, 100.0, 1.0, 0.04) == pytest.approx(
        0.25, abs=1e-8
    )


def test_tolerance_controls_root_accuracy():
    price = black_scholes_price(100.0, 100.0, 1.0, 0.04, 0.20)
    loose = implied_volatility(price, 100.0, 100.0, 1.0, 0.04, tolerance=1e-3)
    assert loose == pytest.approx(0.20, abs=1e-3)


def test_rejects_price_without_solution():
    intrinsic = 100.0 - 80.0 * math.exp(-0.04)
    with pytest.raises(ValueError):
        implied_volatility(intrinsic, 100.0, 80.0, 1.0, 0.04, kind="call")
    with pytest.raises(ValueError):
        implied_volatility(101.0, 100.0, 80.0, 1.0, 0.04, kind="call")
    with pytest.raises(ValueError):
        implied_volatility(101.0, 100.0, 80.0, 1.0, 0.04, kind="put")


@pytest.mark.parametrize("price", [0.0, -1.0, math.nan, math.inf, "10", True, None])
def test_rejects_invalid_price(price):
    with pytest.raises(ValueError):
        implied_volatility(price, 100.0, 100.0, 1.0, 0.04)


@pytest.mark.parametrize(
    "overrides",
    [
        {"spot": 0.0},
        {"strike": -1.0},
        {"maturity": 0.0},
        {"rate": math.inf},
        {"kind": "straddle"},
        {"tolerance": 0.0},
        {"tolerance": math.nan},
        {"tolerance": True},
    ],
)
def test_rejects_invalid_arguments(overrides):
    params = {
        "price": 10.0,
        "spot": 100.0,
        "strike": 100.0,
        "maturity": 1.0,
        "rate": 0.04,
        "kind": "call",
    }
    params.update(overrides)
    with pytest.raises(ValueError):
        implied_volatility(**params)
