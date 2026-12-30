"""Compare Black-Scholes, binomial tree and Monte Carlo prices for a one-year option."""

import math

from stochpricer import (
    binomial_tree_price,
    black_scholes_greeks,
    black_scholes_price,
    implied_volatility,
    monte_carlo_price,
)

SPOT = 100.0
STRIKE = 100.0
MATURITY = 1.0
RATE = 0.04
VOLATILITY = 0.20
STEPS = 500
PATHS = 200_000
SEED = 0


def main():
    call = black_scholes_price(SPOT, STRIKE, MATURITY, RATE, VOLATILITY, kind="call")
    put = black_scholes_price(SPOT, STRIKE, MATURITY, RATE, VOLATILITY, kind="put")
    call_greeks = black_scholes_greeks(SPOT, STRIKE, MATURITY, RATE, VOLATILITY, kind="call")
    put_greeks = black_scholes_greeks(SPOT, STRIKE, MATURITY, RATE, VOLATILITY, kind="put")
    parity_gap = call - put - (SPOT - STRIKE * math.exp(-RATE * MATURITY))
    implied = implied_volatility(call, SPOT, STRIKE, MATURITY, RATE, kind="call")
    tree_call = binomial_tree_price(
        SPOT, STRIKE, MATURITY, RATE, VOLATILITY, kind="call", steps=STEPS
    )
    tree_american_put = binomial_tree_price(
        SPOT, STRIKE, MATURITY, RATE, VOLATILITY, kind="put", steps=STEPS, american=True
    )
    mc_variants = [
        ("plain", False, False),
        ("antithetic", True, False),
        ("control variate", False, True),
        ("both", True, True),
    ]

    print(f"spot {SPOT:.0f}, strike {STRIKE:.0f}, maturity {MATURITY:.0f}y, "
          f"rate {RATE:.2%}, volatility {VOLATILITY:.2%}")
    print(f"call: {call:.4f}")
    print(f"  delta {call_greeks.delta:.4f}  gamma {call_greeks.gamma:.4f}  "
          f"vega {call_greeks.vega:.4f}  theta {call_greeks.theta:.4f}")
    print(f"put:  {put:.4f}")
    print(f"  delta {put_greeks.delta:.4f}  gamma {put_greeks.gamma:.4f}  "
          f"vega {put_greeks.vega:.4f}  theta {put_greeks.theta:.4f}")
    print(f"put-call parity gap: {parity_gap:.2e}")
    print(f"implied volatility from call price: {implied:.4f}")
    print(f"binomial call ({STEPS} steps): {tree_call:.4f}  "
          f"gap to Black-Scholes: {tree_call - call:+.4f}")
    print(f"binomial American put ({STEPS} steps): {tree_american_put:.4f}")
    print(f"Monte Carlo call ({PATHS} paths, seed {SEED}):")
    for label, antithetic, control_variate in mc_variants:
        result = monte_carlo_price(
            SPOT, STRIKE, MATURITY, RATE, VOLATILITY, kind="call",
            paths=PATHS, antithetic=antithetic, control_variate=control_variate,
            seed=SEED,
        )
        print(f"  {label:<16} price {result.price:.4f}  "
              f"std error {result.standard_error:.4f}")


if __name__ == "__main__":
    main()
