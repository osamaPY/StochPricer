# StochPricer

Small Python library for pricing European options. Right now it has the
Black-Scholes closed-form price and the main Greeks; binomial tree and Monte
Carlo pricing come next.

## What is in it

- `black_scholes_price(spot, strike, maturity, rate, volatility, kind="call")`:
  European call or put price with no dividends.
- `black_scholes_greeks(...)`: returns `Greeks(delta, gamma, vega, theta)` for
  the same inputs.

## Install

Requires Python 3.10+ and SciPy.

Install the tagged release from GitHub:

```powershell
pip install "stochpricer @ git+https://github.com/osamaPY/StochPricer.git@v0.1.0"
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
from stochpricer import black_scholes_greeks, black_scholes_price

call = black_scholes_price(100, 100, 1.0, 0.04, 0.20, kind="call")
greeks = black_scholes_greeks(100, 100, 1.0, 0.04, 0.20, kind="call")
print(f"{call:.4f}")          # 9.9251
print(f"{greeks.delta:.4f}")  # 0.6179
```

`examples/demo.py` prices a one-year at-the-money call and put at 4% rate and
20% volatility and checks put-call parity. Output:

```text
spot 100, strike 100, maturity 1y, rate 4.00%, volatility 20.00%
call: 9.9251
  delta 0.6179  gamma 0.0191  vega 38.1388  theta -5.8885
put:  6.0040
  delta -0.3821  gamma 0.0191  vega 38.1388  theta -2.0454
put-call parity gap: 0.00e+00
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
- Inputs are scalars and outputs are plain floats.

## Tests

```powershell
pytest
python examples/demo.py
```

46 tests check the price against hard-coded textbook values and against
numerical integration of the risk-neutral expectation, put-call parity across
a parameter grid, Greeks against finite differences, bounds, monotonicity,
scaling, extreme moneyness, and input validation.

## Limitations

- European vanilla options only, no dividends.
- Scalar inputs only; there is no array interface yet.
- No binomial tree or Monte Carlo yet, so no convergence study, numerical
  error analysis or C++ comparison.
- No implied volatility solver and no rho.
