"""Binomial tree pricing for European and American options."""

import math
import numbers

from ._validation import _validate


def binomial_tree_price(
    spot,
    strike,
    maturity,
    rate,
    volatility,
    kind="call",
    steps=100,
    american=False,
):
    """Price a vanilla option on a recombining Cox-Ross-Rubinstein tree.

    steps is the number of time steps in the tree. With american=True the
    holder may exercise early at any node. The risk-neutral probability of
    an up move must land in (0, 1); very coarse trees can violate that.
    """
    spot, strike, maturity, rate, volatility = _validate(
        spot, strike, maturity, rate, volatility, kind
    )
    if isinstance(steps, bool) or not isinstance(steps, numbers.Integral):
        raise ValueError("steps must be a positive integer")
    steps = int(steps)
    if steps < 1:
        raise ValueError("steps must be a positive integer")
    if not isinstance(american, bool):
        raise ValueError("american must be a boolean")

    dt = maturity / steps
    up = math.exp(volatility * math.sqrt(dt))
    down = 1.0 / up
    probability = (math.exp(rate * dt) - down) / (up - down)
    if not 0.0 < probability < 1.0:
        raise ValueError(
            "risk-neutral probability is outside (0, 1); use more steps or check the inputs"
        )
    discount = math.exp(-rate * dt)

    def payoff(stock_price):
        if kind == "call":
            return max(stock_price - strike, 0.0)
        return max(strike - stock_price, 0.0)

    values = [
        payoff(spot * (up**j) * (down ** (steps - j)))
        for j in range(steps + 1)
    ]
    for step in range(steps - 1, -1, -1):
        for node in range(step + 1):
            continuation = discount * (
                probability * values[node + 1] + (1.0 - probability) * values[node]
            )
            if american:
                stock_price = spot * (up**node) * (down ** (step - node))
                values[node] = max(continuation, payoff(stock_price))
            else:
                values[node] = continuation
    return float(values[0])
