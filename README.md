# StochPricer

Small Python library for pricing vanilla options. It has Black-Scholes
closed-form prices and Greeks, and a Cox-Ross-Rubinstein binomial tree for
European and American exercise. Monte Carlo pricing comes next.

## What is in it

- `black_scholes_price(spot, strike, maturity, rate, volatility, kind="call")`:
  European call or put price with no dividends.
- `black_scholes_greeks(...)`: returns `Greeks(delta, gamma, vega, theta)` for
  the same inputs.
- `binomial_tree_price(spot, strike, maturity, rate, volatility, kind="call", steps=100, american=False)`:
  recombining CRR tree with a chosen number of steps; `american=True` allows
  early exercise at any node.

## Install

Requires Python 3.10+ and SciPy.

Install the tagged release from GitHub:

```powershell
pip install "stochpricer @ git+https://github.com/osamaPY/StochPricer.git@v0.2.0"
```

For development:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python examples/demo.py
```

## Example

```python
from stochpricer import binomial_tree_price, black_scholes_greeks, black_scholes_price

call = black_scholes_price(100, 100, 1.0, 0.04, 0.20, kind="call")
greeks = black_scholes_greeks(100, 100, 1.0, 0.04, 0.20, kind="call")
tree_call = binomial_tree_price(100, 100, 1.0, 0.04, 0.20, kind="call", steps=500)
american_put = binomial_tree_price(
    100, 100, 1.0, 0.04, 0.20, kind="put", steps=500, american=True
)
print(f"{call:.4f}")              # 9.9251
print(f"{greeks.delta:.4f}")      # 0.6179
print(f"{tree_call:.4f}")         # 9.9211
print(f"{american_put:.4f}")      # 6.4024
```

`examples/demo.py` prices a one-year at-the-money call and put at 4% rate and
20% volatility, checks put-call parity, and compares a 500-step tree call with
Black-Scholes. Output:

```text
spot 100, strike 100, maturity 1y, rate 4.00%, volatility 20.00%
call: 9.9251
  delta 0.6179  gamma 0.0191  vega 38.1388  theta -5.8885
put:  6.0040
  delta -0.3821  gamma 0.0191  vega 38.1388  theta -2.0454
put-call parity gap: 0.00e+00
binomial call (500 steps): 9.9211  gap to Black-Scholes: -0.0040
binomial American put (500 steps): 6.4024
```

## Method notes

With spot `S`, strike `K`, maturity `T` in years, continuously compounded rate
`r` and annualized volatility `sigma`:

```text
d1 = (ln(S / K) + (r + sigma^2 / 2) * T) / (sigma * sqrt(T))
d2 = d1 - sigma * sqrt(T)
call = S * N(d1) - K * exp(-r * T) * N(d2)
put  = K * exp(-r * T) * N(-d2) - S * N(-d1)
```

Greeks are the standard closed forms:

```text
delta_call = N(d1)                    delta_put = N(d1) - 1
gamma      = phi(d1) / (S * sigma * sqrt(T))
vega       = S * phi(d1) * sqrt(T)
theta_call = -S * phi(d1) * sigma / (2 * sqrt(T)) - r * K * exp(-r * T) * N(d2)
theta_put  = -S * phi(d1) * sigma / (2 * sqrt(T)) + r * K * exp(-r * T) * N(-d2)
```

`N` is the standard normal CDF and `phi` its density.

The binomial tree uses the Cox-Ross-Rubinstein parametrisation with `n = steps`
and `dt = T / n`:

```text
u = exp(sigma * sqrt(dt))       d = 1 / u
p = (exp(r * dt) - d) / (u - d)
```

It rolls the discounted risk-neutral expectation back from the terminal
payoffs. With `american=True` each node takes the larger of the continuation
value and the intrinsic value. The European tree price converges to
Black-Scholes at rate `O(1 / n)`.

Conventions:

- `vega` is per unit volatility: a change from 0.20 to 0.21 moves the price by
  about `vega * 0.01`.
- `theta` is `dV/dt` per year of calendar time passing, not `dV/dT`, so it is
  negative for a long option when rates are non-negative.
- `gamma` is per unit spot squared, `delta` per unit spot.

## Rules

- `spot`, `strike`, `maturity` and `volatility` must be finite and positive.
- `rate` must be finite; negative rates are allowed.
- `kind` must be `"call"` or `"put"`.
- `steps` must be a positive integer; `american` must be a boolean.
- The tree raises `ValueError` when a coarse tree gives a risk-neutral
  probability `p` outside `(0, 1)`, which can happen with very low volatility
  relative to the rate and step size.
- Inputs are scalars and outputs are plain floats.

## Tests

```powershell
pytest
python examples/demo.py
```

75 tests check Black-Scholes against hard-coded textbook values and numerical
integration of the risk-neutral expectation, put-call parity, Greeks against
finite differences, bounds, monotonicity, scaling, extreme moneyness and input
validation. The tree tests cover convergence to Black-Scholes as steps grow,
reference values, parity, linear scaling, American early exercise (American
put above the European put and never below intrinsic value, American call
equal to the European call without dividends), a one-step hand calculation, and rejection
of bad steps, flags and probabilities.

## Limitations

- Vanilla options only, no dividends. Black-Scholes covers European exercise;
  early exercise is only available through the binomial tree.
- Scalar inputs only; there is no array interface yet.
- No Monte Carlo yet, so no variance reduction, convergence or C++ comparison.
- Greeks come from Black-Scholes only; there are no tree Greeks or rho, and no
  implied volatility solver.
