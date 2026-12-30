# StochPricer

Live report: <https://osamapy.github.io/StochPricer/>

Small Python library for pricing vanilla options. It has Black-Scholes
closed-form prices, Greeks and implied volatility, a Cox-Ross-Rubinstein
binomial tree for European and American exercise, and Monte Carlo for European
options with antithetic variates and a control variate.

## What is in it

- `black_scholes_price(spot, strike, maturity, rate, volatility, kind="call")`:
  European call or put price with no dividends.
- `black_scholes_greeks(...)`: returns `Greeks(delta, gamma, vega, theta)` for
  the same inputs.
- `implied_volatility(price, spot, strike, maturity, rate, kind="call", tolerance=1e-8)`:
  returns the volatility that reproduces a European option price.
- `binomial_tree_price(spot, strike, maturity, rate, volatility, kind="call", steps=100, american=False)`:
  recombining CRR tree with a chosen number of steps; `american=True` allows
  early exercise at any node.
- `monte_carlo_price(spot, strike, maturity, rate, volatility, kind="call", paths=100_000, antithetic=False, control_variate=False, seed=None)`:
  European price by simulation, returning `MonteCarloResult(price, standard_error, paths)`.

## Install

Requires Python 3.10+, NumPy and SciPy.

Install the tagged release from GitHub:

```powershell
pip install "stochpricer @ git+https://github.com/osamaPY/StochPricer.git@v0.6.0"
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
from stochpricer import (
    binomial_tree_price,
    black_scholes_greeks,
    black_scholes_price,
    implied_volatility,
    monte_carlo_price,
)

call = black_scholes_price(100, 100, 1.0, 0.04, 0.20, kind="call")
greeks = black_scholes_greeks(100, 100, 1.0, 0.04, 0.20, kind="call")
implied = implied_volatility(call, 100, 100, 1.0, 0.04, kind="call")
tree_call = binomial_tree_price(100, 100, 1.0, 0.04, 0.20, kind="call", steps=500)
american_put = binomial_tree_price(
    100, 100, 1.0, 0.04, 0.20, kind="put", steps=500, american=True
)
mc_call = monte_carlo_price(
    100, 100, 1.0, 0.04, 0.20, kind="call", paths=200_000, seed=0
)
print(f"{call:.4f}")              # 9.9251
print(f"{greeks.delta:.4f}")      # 0.6179
print(f"{implied:.4f}")           # 0.2000
print(f"{tree_call:.4f}")         # 9.9211
print(f"{american_put:.4f}")      # 6.4024
print(f"{mc_call.price:.4f} +/- {mc_call.standard_error:.4f}")  # 9.9384 +/- 0.0323
```

`examples/demo.py` prices a one-year at-the-money call and put at 4% rate and
20% volatility, checks put-call parity, recovers the volatility from the call
price, compares a 500-step tree call with Black-Scholes, and runs the four
Monte Carlo variance settings with 200,000 paths. Output:

```text
spot 100, strike 100, maturity 1y, rate 4.00%, volatility 20.00%
call: 9.9251
  delta 0.6179  gamma 0.0191  vega 38.1388  theta -5.8885
put:  6.0040
  delta -0.3821  gamma 0.0191  vega 38.1388  theta -2.0454
put-call parity gap: 0.00e+00
implied volatility from call price: 0.2000
binomial call (500 steps): 9.9211  gap to Black-Scholes: -0.0040
binomial American put (500 steps): 6.4024
Monte Carlo call (200000 paths, seed 0):
  plain            price 9.9384  std error 0.0323
  antithetic       price 9.9260  std error 0.0234
  control variate  price 9.9338  std error 0.0128
  both             price 9.9243  std error 0.0064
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

`implied_volatility` solves `black_scholes_price(...) = price` for volatility
with Brent's method over the bracket `[1e-6, 5.0]`. The option price is
monotone in volatility, so the root is unique when it exists inside the
bracket. A price outside the range the bracket can produce (for example at or
below the discounted intrinsic value) raises `ValueError`.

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

Monte Carlo samples `paths` terminal prices in one step:

```text
S_T = S * exp((r - sigma^2 / 2) * T + sigma * sqrt(T) * Z),  Z ~ N(0, 1)
```

and averages the discounted payoff. Its standard error is the sample standard
deviation of the independent estimates divided by `sqrt(n)`, so it shrinks at
rate `1 / sqrt(paths)`. With `antithetic=True` each draw `Z` is paired with
`-Z`; the pair average is one independent estimate and `paths` must be even,
so the standard error is taken over `paths / 2` pairs. With
`control_variate=True` the discounted terminal price `X = exp(-rT) S_T` is
subtracted with its known expectation `E[X] = S`:

```text
Y_cv = Y - beta * (X - S),   beta = Cov(Y, X) / Var(X)
```

where `beta` is estimated from the same sample. Both methods can be combined;
on the demo call the standard error falls from 0.0323 to 0.0064.

The [report](https://osamapy.github.io/StochPricer/) has a longer derivation
of the tree and Monte Carlo formulas, plus a convergence and error study:
CRR error against step count (and the parity oscillation when the strike is
not on a terminal node), American put convergence, `1 / sqrt(paths)` scaling
of Monte Carlo standard errors, and a 200-seed check that reported standard
errors and 95% intervals are calibrated. Build it with
`python reports/build_report.py`.

## C++ benchmark

`cpp/stochpricer.cpp` is a standalone C++20 version of the Black-Scholes price
and the CRR tree, with the same validation as the Python functions.
`benchmarks/compare_cpp.py` runs both on the same four cases, checks that the
prices agree within `1e-9`, and prints the average time per call over repeated
calls. Both sides do one warm-up call first.

```bash
mkdir -p cpp/build
g++ -O2 -std=c++20 -Wall -Wextra -Wpedantic -Werror cpp/stochpricer.cpp -o cpp/build/stochpricer_bench
python benchmarks/compare_cpp.py
```

The script looks for `cpp/build/stochpricer_bench` by default; pass
`--cpp-bin PATH` to point at another build. CI compiles the binary and runs the
comparison on Ubuntu; timings depend on the machine and compiler. One CI run on
Python 3.12 printed:

```text
case                            price  python ms    C++ ms  speedup
-------------------------------------------------------------------
black-scholes call           9.925054    0.00303   0.00005    67.2x
european tree call 500       9.921076    5.95013   0.07848    75.8x
american tree put 500        6.402423   42.71661   2.18158    19.6x
european tree call 2000      9.924059  116.74408   1.11007   105.2x
```

Python pays for the per-call validation, the `scipy.special.ndtr` calls in
Black-Scholes, and the `**` powers inside the tree loops. The C++ code runs the
same recursion with `std::erfc` and `std::pow`, single-threaded, without being
wrapped as a Python extension.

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
- `implied_volatility` needs a finite positive `price` and `tolerance` and
  raises `ValueError` when the price has no solution in `[1e-6, 5.0]`.
- `steps` must be a positive integer; `american` must be a boolean.
- The tree raises `ValueError` when a coarse tree gives a risk-neutral
  probability `p` outside `(0, 1)`, which can happen with very low volatility
  relative to the rate and step size.
- Monte Carlo `paths` must be an integer of at least 2 (at least 4 and even
  when `antithetic=True`); `antithetic` and `control_variate` must be booleans;
  `seed` must be a non-negative integer or `None`.
- Inputs are scalars and outputs are plain floats, except `monte_carlo_price`,
  which returns a `MonteCarloResult`.

## Tests

```powershell
pytest
python examples/demo.py
python benchmarks/compare_cpp.py
```

155 tests check Black-Scholes against hard-coded textbook values and numerical
integration of the risk-neutral expectation, put-call parity, Greeks against
finite differences, bounds, monotonicity, scaling, extreme moneyness and input
validation. Implied volatility tests round-trip calls and puts across strikes,
maturities, rates and volatilities, check call/put consistency, and reject
prices with no solution. The tree tests cover convergence to Black-Scholes as
steps grow,
reference values, parity, linear scaling, American early exercise (American
put above the European put and never below intrinsic value, American call
equal to the European call without dividends), a one-step hand calculation, and rejection
of bad steps, flags and probabilities. The Monte Carlo tests cover convergence
to Black-Scholes, manual price and standard error calculations for plain,
antithetic and control-variate sampling, variance reduction, `1 / sqrt(n)` error
scaling, seeded determinism, parity, linear scaling and input validation.
The report tests check the convergence ratios, parity sign flips, calibration
range, table and chart helpers, and that the generated page is plain and
self-contained. The C++ test checks price agreement between the built
`cpp/build/stochpricer_bench` binary and Python; it skips when the binary is
not built.

## Limitations

- Vanilla options only, no dividends. Black-Scholes and Monte Carlo cover
  European exercise; early exercise is only available through the binomial tree.
- Scalar inputs only; there is no array interface yet.
- Monte Carlo has no path-dependent or American options, quasi-Monte Carlo or
  importance sampling. The control variate coefficient is estimated from the
  same sample, and the reported standard error ignores the uncertainty in that
  coefficient.
- Greeks come from Black-Scholes only; there are no tree or Monte Carlo Greeks
  and no rho. Implied volatility uses the Black-Scholes model only, with a fixed
  search bracket `[1e-6, 5.0]`.
- The C++ code covers Black-Scholes prices and the CRR tree only, for the
  benchmark. It has no Greeks or Monte Carlo and is not exposed as a Python
  extension. The report covers one parameter set (spot 100, strike 100,
  maturity 1 year, rate 4%, volatility 20%) and uses a 1600-step tree as the
  American put reference.
