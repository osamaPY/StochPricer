import dataclasses
import math

import pytest
from scipy.integrate import quad

from stochpricer import Greeks, black_scholes_greeks, black_scholes_price


def numerical_price(spot, strike, maturity, rate, volatility, kind):
    """Risk-neutral expectation by numerical integration over the normal draw."""
    root = math.sqrt(maturity)

    def integrand(z):
        terminal = spot * math.exp(
            (rate - 0.5 * volatility * volatility) * maturity + volatility * root * z
        )
        if kind == "call":
            payoff = max(terminal - strike, 0.0)
        else:
            payoff = max(strike - terminal, 0.0)
        return payoff * math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)

    value, _ = quad(integrand, -12.0, 12.0, epsabs=1e-12, epsrel=1e-12, limit=200)
    return math.exp(-rate * maturity) * value


@pytest.mark.parametrize(
    "params, call, put",
    [
        ((100.0, 100.0, 1.0, 0.05, 0.20), 10.450583572185565, 5.573526022256971),
        ((42.0, 40.0, 0.5, 0.10, 0.20), 4.759422392871535, 0.8085993729000958),
    ],
)
def test_matches_reference_values(params, call, put):
    assert black_scholes_price(*params, kind="call") == pytest.approx(call, abs=1e-10)
    assert black_scholes_price(*params, kind="put") == pytest.approx(put, abs=1e-10)


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize(
    "params",
    [
        (100.0, 100.0, 1.0, 0.05, 0.20),
        (42.0, 40.0, 0.5, 0.10, 0.20),
        (80.0, 110.0, 2.0, -0.01, 0.35),
        (130.0, 90.0, 0.25, 0.03, 0.60),
    ],
)
def test_matches_numerical_expectation(kind, params):
    expected = numerical_price(*params, kind=kind)
    assert black_scholes_price(*params, kind=kind) == pytest.approx(expected, abs=1e-8)


def test_put_call_parity():
    for spot in (80.0, 100.0, 120.0):
        for strike in (90.0, 100.0, 110.0):
            for maturity in (0.25, 1.0, 2.0):
                for rate in (-0.01, 0.05):
                    for volatility in (0.10, 0.40):
                        call = black_scholes_price(
                            spot, strike, maturity, rate, volatility, kind="call"
                        )
                        put = black_scholes_price(
                            spot, strike, maturity, rate, volatility, kind="put"
                        )
                        parity = spot - strike * math.exp(-rate * maturity)
                        assert call - put == pytest.approx(parity, abs=1e-11)


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize(
    "params",
    [
        (100.0, 100.0, 1.0, 0.04, 0.20),
        (95.0, 110.0, 0.5, -0.01, 0.30),
        (120.0, 100.0, 2.0, 0.06, 0.15),
    ],
)
def test_greeks_match_finite_differences(kind, params):
    spot, strike, maturity, rate, volatility = params
    greeks = black_scholes_greeks(*params, kind=kind)

    h_spot = 1e-2
    up = black_scholes_price(spot + h_spot, strike, maturity, rate, volatility, kind=kind)
    down = black_scholes_price(spot - h_spot, strike, maturity, rate, volatility, kind=kind)
    assert greeks.delta == pytest.approx((up - down) / (2.0 * h_spot), rel=1e-6)
    mid = black_scholes_price(spot, strike, maturity, rate, volatility, kind=kind)
    assert greeks.gamma == pytest.approx(
        (up - 2.0 * mid + down) / (h_spot * h_spot), rel=1e-5
    )

    h_vol = 1e-5
    up = black_scholes_price(spot, strike, maturity, rate, volatility + h_vol, kind=kind)
    down = black_scholes_price(spot, strike, maturity, rate, volatility - h_vol, kind=kind)
    assert greeks.vega == pytest.approx((up - down) / (2.0 * h_vol), rel=1e-5)

    h_time = 1e-5
    up = black_scholes_price(spot, strike, maturity + h_time, rate, volatility, kind=kind)
    down = black_scholes_price(spot, strike, maturity - h_time, rate, volatility, kind=kind)
    assert greeks.theta == pytest.approx(-(up - down) / (2.0 * h_time), rel=1e-5)


def test_greeks_signs_and_call_put_relations():
    params = (100.0, 100.0, 1.0, 0.04, 0.20)
    call = black_scholes_greeks(*params, kind="call")
    put = black_scholes_greeks(*params, kind="put")
    assert 0.0 < call.delta < 1.0
    assert -1.0 < put.delta < 0.0
    assert call.delta - put.delta == pytest.approx(1.0, abs=1e-12)
    assert call.gamma > 0.0
    assert call.vega > 0.0
    assert call.theta < 0.0
    assert put.theta < 0.0
    assert call.gamma == pytest.approx(put.gamma, rel=1e-12)
    assert call.vega == pytest.approx(put.vega, rel=1e-12)


def test_theta_is_negative_even_with_zero_rates():
    for kind in ("call", "put"):
        greeks = black_scholes_greeks(100.0, 100.0, 1.0, 0.0, 0.20, kind=kind)
        assert greeks.theta < 0.0


def test_price_bounds():
    rate = 0.04
    maturity = 1.5
    discount = math.exp(-rate * maturity)
    for spot in (70.0, 100.0, 130.0):
        for strike in (80.0, 100.0, 120.0):
            call = black_scholes_price(spot, strike, maturity, rate, 0.25, kind="call")
            put = black_scholes_price(spot, strike, maturity, rate, 0.25, kind="put")
            assert max(spot - strike * discount, 0.0) <= call <= spot
            assert max(strike * discount - spot, 0.0) <= put <= strike * discount


def test_monotonicity():
    base = (100.0, 100.0, 1.0, 0.04, 0.20)
    call = black_scholes_price(*base, kind="call")
    put = black_scholes_price(*base, kind="put")

    lower_strike = black_scholes_price(100.0, 90.0, 1.0, 0.04, 0.20, kind="call")
    higher_strike = black_scholes_price(100.0, 110.0, 1.0, 0.04, 0.20, kind="call")
    assert lower_strike > call > higher_strike

    higher_spot = black_scholes_price(110.0, 100.0, 1.0, 0.04, 0.20, kind="call")
    assert higher_spot > call

    higher_vol_call = black_scholes_price(100.0, 100.0, 1.0, 0.04, 0.30, kind="call")
    higher_vol_put = black_scholes_price(100.0, 100.0, 1.0, 0.04, 0.30, kind="put")
    assert higher_vol_call > call
    assert higher_vol_put > put

    higher_rate_call = black_scholes_price(100.0, 100.0, 1.0, 0.06, 0.20, kind="call")
    higher_rate_put = black_scholes_price(100.0, 100.0, 1.0, 0.06, 0.20, kind="put")
    assert higher_rate_call > call
    assert higher_rate_put < put


def test_scaling_homogeneity():
    base = (100.0, 100.0, 1.0, 0.04, 0.20)
    scaled = (200.0, 200.0, 1.0, 0.04, 0.20)
    for kind in ("call", "put"):
        assert black_scholes_price(*scaled, kind=kind) == pytest.approx(
            2.0 * black_scholes_price(*base, kind=kind), rel=1e-12
        )
        g1 = black_scholes_greeks(*base, kind=kind)
        g2 = black_scholes_greeks(*scaled, kind=kind)
        assert g2.delta == pytest.approx(g1.delta, rel=1e-12)
        assert g2.gamma == pytest.approx(g1.gamma / 2.0, rel=1e-12)
        assert g2.vega == pytest.approx(2.0 * g1.vega, rel=1e-12)
        assert g2.theta == pytest.approx(2.0 * g1.theta, rel=1e-12)


def test_deep_in_the_money_and_out_of_the_money():
    rate = 0.03
    maturity = 1.0
    discount = math.exp(-rate * maturity)
    deep_call = black_scholes_price(150.0, 50.0, maturity, rate, 0.20, kind="call")
    assert deep_call == pytest.approx(150.0 - 50.0 * discount, abs=1e-6)

    deep_put = black_scholes_price(50.0, 150.0, maturity, rate, 0.20, kind="put")
    assert deep_put == pytest.approx(150.0 * discount - 50.0, abs=1e-6)

    cheap_call = black_scholes_price(50.0, 150.0, maturity, rate, 0.20, kind="call")
    assert 0.0 <= cheap_call < 1e-5
    cheap_put = black_scholes_price(150.0, 50.0, maturity, rate, 0.20, kind="put")
    assert 0.0 <= cheap_put < 1e-5


def test_negative_rate_is_allowed():
    call = black_scholes_price(100.0, 100.0, 1.0, -0.02, 0.20, kind="call")
    put = black_scholes_price(100.0, 100.0, 1.0, -0.02, 0.20, kind="put")
    parity = 100.0 - 100.0 * math.exp(0.02)
    assert call - put == pytest.approx(parity, abs=1e-11)
    assert call > 0.0 and put > 0.0


def test_return_types():
    price = black_scholes_price(100, 100, 1, 0.04, 0.20, kind="call")
    greeks = black_scholes_greeks(100, 100, 1, 0.04, 0.20, kind="call")
    assert type(price) is float
    assert all(type(value) is float for value in dataclasses.astuple(greeks))


def test_greeks_dataclass_is_frozen():
    greeks = black_scholes_greeks(100.0, 100.0, 1.0, 0.04, 0.20, kind="call")
    assert isinstance(greeks, Greeks)
    with pytest.raises(dataclasses.FrozenInstanceError):
        greeks.delta = 0.5


@pytest.mark.parametrize(
    "overrides",
    [
        {"spot": 0.0},
        {"spot": -100.0},
        {"strike": 0.0},
        {"strike": -50.0},
        {"maturity": 0.0},
        {"maturity": -1.0},
        {"volatility": 0.0},
        {"volatility": -0.20},
    ],
)
def test_rejects_non_positive_inputs(overrides):
    params = {"spot": 100.0, "strike": 100.0, "maturity": 1.0, "rate": 0.04, "volatility": 0.20}
    params.update(overrides)
    with pytest.raises(ValueError):
        black_scholes_price(**params, kind="call")
    with pytest.raises(ValueError):
        black_scholes_greeks(**params, kind="call")


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, "100", True, None])
def test_rejects_invalid_numbers(value):
    with pytest.raises(ValueError):
        black_scholes_price(value, 100.0, 1.0, 0.04, 0.20, kind="call")
    with pytest.raises(ValueError):
        black_scholes_price(100.0, 100.0, 1.0, value, 0.20, kind="call")
    with pytest.raises(ValueError):
        black_scholes_greeks(100.0, 100.0, 1.0, 0.04, value, kind="put")


@pytest.mark.parametrize("kind", ["CALL", "put ", "straddle", 1, None])
def test_rejects_invalid_kind(kind):
    with pytest.raises(ValueError):
        black_scholes_price(100.0, 100.0, 1.0, 0.04, 0.20, kind=kind)
    with pytest.raises(ValueError):
        black_scholes_greeks(100.0, 100.0, 1.0, 0.04, 0.20, kind=kind)


def test_default_kind_is_call():
    assert black_scholes_price(100.0, 100.0, 1.0, 0.04, 0.20) == black_scholes_price(
        100.0, 100.0, 1.0, 0.04, 0.20, kind="call"
    )
    assert black_scholes_greeks(100.0, 100.0, 1.0, 0.04, 0.20) == black_scholes_greeks(
        100.0, 100.0, 1.0, 0.04, 0.20, kind="call"
    )
