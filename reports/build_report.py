"""Build the self-contained StochPricer report.

Run from the repo root:

    python reports/build_report.py

The output is written to ``docs/index.html`` from fixed seeds and has no
external assets.
"""

from __future__ import annotations

import html
import math
import statistics
from dataclasses import dataclass
from pathlib import Path

from stochpricer import (
    binomial_tree_price,
    black_scholes_price,
    monte_carlo_price,
)

DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "index.html"
SPOT = 100.0
STRIKE = 100.0
MATURITY = 1.0
RATE = 0.04
VOLATILITY = 0.20
CALL_STEPS = (16, 32, 64, 128, 256, 512, 1024, 2048)
PARITY_STEPS = tuple(range(64, 72))
PARITY_STRIKE = 105.0
AMERICAN_STEPS = (50, 100, 200, 400, 800)
AMERICAN_REFERENCE_STEPS = 1600
MC_PATHS = (1000, 4000, 16000, 64000, 256000)
MC_VARIANTS = (
    ("plain", False, False),
    ("antithetic", True, False),
    ("control variate", False, True),
    ("both", True, True),
)
MC_COLORS = {
    "plain": "#1f6f8b",
    "antithetic": "#d17a22",
    "control variate": "#4c7a34",
    "both": "#8a3f7d",
}
CALL_COLOR = "#1f6f8b"
PUT_COLOR = "#d17a22"
CALIBRATION_SEEDS = 200
CALIBRATION_PATHS = 10_000


@dataclass(frozen=True)
class ConvergenceRow:
    steps: int
    price: float
    error: float


@dataclass(frozen=True)
class ScalingRow:
    paths: int
    standard_errors: dict[str, float]


@dataclass(frozen=True)
class CalibrationRow:
    variant: str
    mean_price: float
    mean_standard_error: float
    empirical_std: float
    ratio: float
    coverage: float


def european_convergence():
    reference = black_scholes_price(
        SPOT, STRIKE, MATURITY, RATE, VOLATILITY, kind="call"
    )
    rows = []
    for steps in CALL_STEPS:
        price = binomial_tree_price(
            SPOT, STRIKE, MATURITY, RATE, VOLATILITY, kind="call", steps=steps
        )
        rows.append(ConvergenceRow(steps=steps, price=price, error=price - reference))
    return rows


def parity_errors():
    reference = black_scholes_price(
        SPOT, PARITY_STRIKE, MATURITY, RATE, VOLATILITY, kind="call"
    )
    rows = []
    for steps in PARITY_STEPS:
        price = binomial_tree_price(
            SPOT,
            PARITY_STRIKE,
            MATURITY,
            RATE,
            VOLATILITY,
            kind="call",
            steps=steps,
        )
        rows.append(ConvergenceRow(steps=steps, price=price, error=price - reference))
    return rows


def american_convergence(reference_steps=AMERICAN_REFERENCE_STEPS):
    reference = binomial_tree_price(
        SPOT,
        STRIKE,
        MATURITY,
        RATE,
        VOLATILITY,
        kind="put",
        steps=reference_steps,
        american=True,
    )
    rows = []
    for steps in AMERICAN_STEPS:
        price = binomial_tree_price(
            SPOT,
            STRIKE,
            MATURITY,
            RATE,
            VOLATILITY,
            kind="put",
            steps=steps,
            american=True,
        )
        rows.append(ConvergenceRow(steps=steps, price=price, error=price - reference))
    return reference, rows


def monte_carlo_scaling():
    rows = []
    for paths in MC_PATHS:
        errors = {}
        for label, antithetic, control_variate in MC_VARIANTS:
            result = monte_carlo_price(
                SPOT,
                STRIKE,
                MATURITY,
                RATE,
                VOLATILITY,
                kind="call",
                paths=paths,
                antithetic=antithetic,
                control_variate=control_variate,
                seed=0,
            )
            errors[label] = result.standard_error
        rows.append(ScalingRow(paths=paths, standard_errors=errors))
    return rows


def calibration():
    reference = black_scholes_price(
        SPOT, STRIKE, MATURITY, RATE, VOLATILITY, kind="call"
    )
    rows = []
    for label, antithetic, control_variate in MC_VARIANTS:
        prices = []
        errors = []
        for seed in range(CALIBRATION_SEEDS):
            result = monte_carlo_price(
                SPOT,
                STRIKE,
                MATURITY,
                RATE,
                VOLATILITY,
                kind="call",
                paths=CALIBRATION_PATHS,
                antithetic=antithetic,
                control_variate=control_variate,
                seed=seed,
            )
            prices.append(result.price)
            errors.append(result.standard_error)
        mean_price = sum(prices) / len(prices)
        mean_error = sum(errors) / len(errors)
        empirical_std = statistics.stdev(prices)
        covered = sum(
            abs(price - reference) <= 1.96 * error
            for price, error in zip(prices, errors)
        )
        rows.append(
            CalibrationRow(
                variant=label,
                mean_price=mean_price,
                mean_standard_error=mean_error,
                empirical_std=empirical_std,
                ratio=empirical_std / mean_error,
                coverage=covered / len(prices),
            )
        )
    return rows


def _fmt(value, digits=4):
    if not math.isfinite(value):
        raise ValueError("report values must be finite")
    if abs(value) < 0.5 * 10.0 ** (-digits):
        value = 0.0
    return f"{value:.{digits}f}"


def _fmt_tick(value):
    if abs(value) < 1e-12:
        return "0"
    magnitude = abs(value)
    if magnitude >= 100.0 or magnitude < 0.001:
        return f"{value:.3g}"
    if magnitude >= 1.0:
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{value:.4f}".rstrip("0").rstrip(".")


def _padded_range(values):
    low = min(values)
    high = max(values)
    span = high - low
    padding = 0.08 * span if span > 0.0 else max(abs(low) * 0.1, 1.0)
    return low - padding, high + padding


def _svg_line_chart(series, colors, *, aria_label, x_label, y_label):
    if not series:
        raise ValueError("chart needs at least one series")
    if len(series) != len(colors):
        raise ValueError("series and colors must have the same length")
    xs_all = []
    ys_all = []
    for _, xs, ys in series:
        if len(xs) == 0 or len(xs) != len(ys):
            raise ValueError("each series needs matching non-empty x and y values")
        xs_all.extend(xs)
        ys_all.extend(ys)
    if not (all(math.isfinite(v) for v in xs_all) and all(math.isfinite(v) for v in ys_all)):
        raise ValueError("chart values must be finite")
    x_min, x_max = _padded_range(xs_all)
    y_min, y_max = _padded_range(ys_all)
    if min(xs_all) >= 0.0:
        x_min = 0.0
    if min(ys_all) >= 0.0:
        y_min = 0.0
    width, height = 640, 360
    left, right, top, bottom = 68, 18, 16, 48
    plot_width = width - left - right
    plot_height = height - top - bottom

    def x_coord(value):
        return left + (value - x_min) / (x_max - x_min) * plot_width

    def y_coord(value):
        return top + plot_height - (value - y_min) / (y_max - y_min) * plot_height

    parts = [
        (
            f'<svg viewBox="0 0 {width} {height}" role="img" '
            f'aria-label="{html.escape(aria_label)}">'
        )
    ]
    for tick in (y_min + (y_max - y_min) * i / 4 for i in range(5)):
        y = y_coord(tick)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" '
            'stroke="#e2e2e2" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" '
            f'class="axis-label">{_fmt_tick(tick)}</text>'
        )
    for tick in (x_min + (x_max - x_min) * i / 4 for i in range(5)):
        x = x_coord(tick)
        parts.append(
            f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" '
            f'y2="{height - bottom}" stroke="#e2e2e2" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{height - bottom + 18:.1f}" '
            f'text-anchor="middle" class="axis-label">{_fmt_tick(tick)}</text>'
        )
    parts.append(
        f'<line x1="{left}" y1="{height - bottom}" x2="{width - right}" '
        f'y2="{height - bottom}" stroke="#555555" stroke-width="1"/>'
    )
    parts.append(
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height - bottom}" '
        'stroke="#555555" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{left + plot_width / 2:.1f}" y="{height - 10}" '
        f'text-anchor="middle" class="axis-label">{html.escape(x_label)}</text>'
    )
    parts.append(
        f'<text x="16" y="{top + plot_height / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 16 {top + plot_height / 2:.1f})" '
        f'class="axis-label">{html.escape(y_label)}</text>'
    )
    for (_, xs, ys), color in zip(series, colors):
        coords = " L".join(
            f"{x_coord(x):.1f},{y_coord(y):.1f}" for x, y in zip(xs, ys)
        )
        parts.append(
            f'<path d="M{coords}" fill="none" stroke="{color}" '
            'stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _legend(items):
    entries = "".join(
        f'<li><span class="swatch" style="background:{color}"></span>'
        f"{html.escape(label)}</li>"
        for label, color in items
    )
    return f'<ul class="legend">{entries}</ul>'


def _tree_table(rows, error_label, show_ratio):
    body = []
    previous = None
    for row in rows:
        ratio = ""
        if show_ratio and previous is not None and row.error != 0.0:
            ratio = _fmt(abs(previous.error / row.error), 2)
        cells = (
            f"<td>{row.steps}</td>"
            f"<td>{_fmt(row.price, 4)}</td>"
            f"<td>{row.error:+.3e}</td>"
        )
        if show_ratio:
            cells += f"<td>{ratio}</td>"
        body.append(f"<tr>{cells}</tr>")
        previous = row
    ratio_header = "<th>error ratio</th>" if show_ratio else ""
    return (
        '<div class="table-wrap"><table>'
        f"<thead><tr><th>steps</th><th>price</th>"
        f"<th>{html.escape(error_label)}</th>{ratio_header}</tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table></div>"
    )


def _scaling_table(rows):
    labels = [label for label, _, _ in MC_VARIANTS]
    header = "".join(f"<th>{html.escape(label)}</th>" for label in labels)
    body = []
    for row in rows:
        cells = "".join(
            f"<td>{_fmt(row.standard_errors[label], 5)}</td>" for label in labels
        )
        body.append(f"<tr><td>{row.paths}</td>{cells}</tr>")
    return (
        '<div class="table-wrap"><table>'
        f"<thead><tr><th>paths</th>{header}</tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table></div>"
    )


def _calibration_table(rows):
    body = []
    for row in rows:
        body.append(
            "<tr>"
            f'<th scope="row">{html.escape(row.variant)}</th>'
            f"<td>{_fmt(row.mean_price, 4)}</td>"
            f"<td>{_fmt(row.mean_standard_error, 5)}</td>"
            f"<td>{_fmt(row.empirical_std, 5)}</td>"
            f"<td>{_fmt(row.ratio, 3)}</td>"
            f"<td>{100.0 * row.coverage:.1f}%</td>"
            "</tr>"
        )
    return (
        '<div class="table-wrap"><table>'
        "<thead><tr><th>variant</th><th>mean price</th><th>mean reported SE</th>"
        "<th>std across seeds</th><th>std / SE</th><th>95% coverage</th>"
        "</tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table></div>"
    )


def _binomial_svg(call_rows, american_rows):
    series = [
        (
            "European call, K=100",
            [1.0 / row.steps for row in call_rows],
            [abs(row.error) for row in call_rows],
        ),
        (
            "American put, K=100",
            [1.0 / row.steps for row in american_rows],
            [abs(row.error) for row in american_rows],
        ),
    ]
    colors = [CALL_COLOR, PUT_COLOR]
    svg = _svg_line_chart(
        series,
        colors,
        aria_label="binomial tree absolute error against 1 / steps",
        x_label="1 / steps",
        y_label="absolute error",
    )
    return svg, _legend([(item[0], color) for item, color in zip(series, colors)])


def _mc_svg(rows):
    series = []
    colors = []
    for label, _, _ in MC_VARIANTS:
        series.append(
            (
                label,
                [1.0 / math.sqrt(row.paths) for row in rows],
                [row.standard_errors[label] for row in rows],
            )
        )
        colors.append(MC_COLORS[label])
    svg = _svg_line_chart(
        series,
        colors,
        aria_label="Monte Carlo standard error against 1 / sqrt(paths)",
        x_label="1 / sqrt(paths)",
        y_label="standard error",
    )
    return svg, _legend([(label, MC_COLORS[label]) for label, _, _ in MC_VARIANTS])


def _ratio_range(rows, field):
    values = [
        abs(getattr(rows[i - 1], field) / getattr(rows[i], field))
        for i in range(1, len(rows))
    ]
    return min(values), max(values)


def _findings(call_rows, parity_rows, american_rows, scaling_rows, calibration_rows):
    call_low, call_high = _ratio_range(call_rows, "error")
    scaling_ratios = []
    labels = [label for label, _, _ in MC_VARIANTS]
    for i in range(1, len(scaling_rows)):
        for label in labels:
            previous = scaling_rows[i - 1].standard_errors[label]
            current = scaling_rows[i].standard_errors[label]
            scaling_ratios.append(previous / current)
    last_scaling = scaling_rows[-1]
    plain_error = last_scaling.standard_errors["plain"]
    reductions = ", ".join(
        f"{label} {last_scaling.standard_errors[label]:.5f} "
        f"({last_scaling.standard_errors[label] / plain_error:.2f}x plain)"
        for label in labels[1:]
    )
    parity_signs = {row.error > 0.0 for row in parity_rows}
    parity_magnitudes = [abs(row.error) for row in parity_rows]
    cal_ratios = [row.ratio for row in calibration_rows]
    cal_coverage = [100.0 * row.coverage for row in calibration_rows]
    parity_text = (
        "The error alternates sign at every step, with magnitudes between "
        f"{_fmt(min(parity_magnitudes), 4)} and {_fmt(max(parity_magnitudes), 4)} "
        f"over steps {PARITY_STEPS[0]} to {PARITY_STEPS[-1]}, so comparing two "
        "trees with different parity can overstate the error."
        if len(parity_signs) == 2
        else "The error does not alternate sign over these steps."
    )
    return (
        "<ul>"
        "<li>The European call error against Black-Scholes falls from "
        f"{abs(call_rows[0].error):.4g} at {call_rows[0].steps} steps to "
        f"{abs(call_rows[-1].error):.4g} at {call_rows[-1].steps} steps. "
        "Doubling the steps reduces it by a factor between "
        f"{call_low:.2f} and {call_high:.2f}, close to 2 for O(1 / n).</li>"
        "<li>The American put error against the "
        f"{AMERICAN_REFERENCE_STEPS}-step tree falls from "
        f"{abs(american_rows[0].error):.4g} at {american_rows[0].steps} steps "
        f"to {abs(american_rows[-1].error):.4g} at "
        f"{american_rows[-1].steps} steps.</li>"
        f"<li>With K={PARITY_STRIKE:.0f}, the strike is not on a terminal node. "
        f"{parity_text}</li>"
        "<li>Monte Carlo standard errors fall by a factor between "
        f"{min(scaling_ratios):.2f} and {max(scaling_ratios):.2f} each time "
        "the path count grows 4x, consistent with 1 / sqrt(paths) up to "
        "seed-0 sampling noise. At "
        f"{last_scaling.paths} paths the errors are plain {plain_error:.5f}, "
        f"{reductions}.</li>"
        f"<li>Across {CALIBRATION_SEEDS} seeds at {CALIBRATION_PATHS} paths, "
        "the empirical standard deviation divided by the mean reported "
        f"standard error ranges from {min(cal_ratios):.3f} to "
        f"{max(cal_ratios):.3f}, and 1.96-SE coverage of Black-Scholes ranges "
        f"from {min(cal_coverage):.1f}% to {max(cal_coverage):.1f}%. The "
        "deviation from 95% is at most "
        f"{max(abs(value - 95.0) for value in cal_coverage):.1f} percentage "
        "points, against a 1.5-point standard error on this many seeds.</li>"
        "</ul>"
    )


MATH_SECTION = """
<section>
<h2>Math notes</h2>
<p>Black-Scholes assumes the stock follows geometric Brownian motion
<code>dS = r S dt + sigma S dW</code> under the risk-neutral measure. The
price at time zero is the discounted expected payoff:</p>
<pre>price = exp(-r T) * E[payoff(S_T)]
S_T   = S * exp((r - sigma^2 / 2) * T + sigma * sqrt(T) * Z),  Z ~ N(0, 1)</pre>
<p>Integrating the payoff against the lognormal density of <code>S_T</code>
gives the closed forms used by <code>black_scholes_price</code>:</p>
<pre>d1 = (ln(S / K) + (r + sigma^2 / 2) * T) / (sigma * sqrt(T))
d2 = d1 - sigma * sqrt(T)
call = S * N(d1) - K * exp(-r T) * N(d2)
put  = K * exp(-r T) * N(-d2) - S * N(-d1)</pre>
<p><code>N</code> is the standard normal CDF. Greeks are derivatives of the
price. <code>delta = N(d1)</code> for a call is also the share position in the
replicating hedge, and <code>gamma</code> is its derivative with respect to
spot:</p>
<pre>delta_call = N(d1)                    delta_put = N(d1) - 1
gamma      = phi(d1) / (S * sigma * sqrt(T))
vega       = S * phi(d1) * sqrt(T)
theta_call = -S * phi(d1) * sigma / (2 * sqrt(T)) - r K exp(-r T) N(d2)
theta_put  = -S * phi(d1) * sigma / (2 * sqrt(T)) + r K exp(-r T) N(-d2)</pre>
<p><code>phi</code> is the standard normal density. <code>vega</code> is per
unit volatility and <code>theta</code> is the change per year of calendar
time passing.</p>

<p>The CRR tree matches the mean and variance of the log return over one step
<code>dt = T / n</code>:</p>
<pre>u = exp(sigma * sqrt(dt)),  d = 1 / u
p = (exp(r dt) - d) / (u - d)</pre>
<p>After <code>n</code> steps the log price is a sum of independent moves of
size <code>log(u)</code>. By the central limit theorem that sum approaches
the normal law of <code>log(S_T)</code> as <code>n</code> grows. Rolling the
discounted expectation back through the tree gives the European value; at
each node with <code>american=True</code> the value is the larger of the
continuation value and the intrinsic value. Because the payoff is kinked at
the strike, the European error is O(1 / n) rather than O(1 / sqrt(n)), and
the error alternates with step parity when the strike is not on a terminal
node. The American put has no closed form, so the report compares it with a
finer tree.</p>

<p>Monte Carlo estimates the same expectation from independent draws:</p>
<pre>Y_i = exp(-r T) * payoff(S_T^(i))
Y_hat = (1 / n) * sum Y_i
Var(Y_hat) = Var(Y) / n,  standard error = s / sqrt(n)</pre>
<p>where <code>s</code> is the sample standard deviation of the <code>Y_i</code>.
The interval <code>Y_hat +/- 1.96 * s / sqrt(n)</code> covers the true price
about 95% of the time for large <code>n</code> by the central limit
theorem.</p>

<p>Antithetic sampling pairs <code>Z</code> and <code>-Z</code> and averages
the two payoffs into one unit:</p>
<pre>Y_pair = (Y(Z) + Y(-Z)) / 2
Var(Y_pair) = (Var(Y) / 2) * (1 + rho)</pre>
<p><code>rho</code> is the correlation between the paired payoffs. A call
payoff is monotone in <code>Z</code>, so <code>rho</code> is negative and the
pair variance is below <code>Var(Y) / 2</code>. With <code>paths = 2m</code>
there are <code>m</code> independent pairs and the standard error is taken
across pairs.</p>

<p>The control variate uses <code>X = exp(-r T) * S_T</code>, whose
expectation is the spot price <code>S</code>:</p>
<pre>Y_cv = Y - beta * (X - S),  beta = Cov(Y, X) / Var(X)
Var(Y_cv) = Var(Y) * (1 - rho^2)</pre>
<p>The optimal <code>beta</code> is estimated from the same sample, so the
reported standard error ignores the small extra uncertainty in
<code>beta</code>. With both methods on, the pair average is treated as the
<code>Y</code> and the same control variate is applied to the pair values.</p>

<p>The calibration table below checks the reported standard error against the
actual spread of independent runs. If the estimator behaves as described, the
ratio of empirical standard deviation to mean reported standard error is
near 1 and the 1.96-SE intervals cover Black-Scholes about 95% of the
time.</p>
</section>
"""

CSS = """
:root {
  color-scheme: light;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: #ffffff;
  color: #111111;
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  line-height: 1.5;
}
main { max-width: 860px; margin: 0 auto; padding: 32px 20px 56px; }
h1 { margin: 0 0 12px; font-size: 26px; line-height: 1.25; }
h2 { margin: 32px 0 8px; font-size: 19px; }
p { max-width: 76ch; }
code, pre {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.92em;
}
pre { overflow-x: auto; line-height: 1.45; }
.table-wrap { overflow-x: auto; margin: 12px 0; }
table { width: 100%; border-collapse: collapse; font-size: 14px; }
th, td {
  padding: 6px 8px;
  border-bottom: 1px solid #d0d0d0;
  text-align: right;
  white-space: nowrap;
}
th:first-child, td:first-child { text-align: left; }
thead th { font-weight: 600; }
tbody th { font-weight: 600; }
.chart { overflow-x: auto; margin: 14px 0 6px; }
.chart svg { display: block; width: 100%; min-width: 620px; height: auto; }
.axis-label { fill: #555555; font-size: 11px; font-family: inherit; }
.legend { display: flex; flex-wrap: wrap; gap: 8px 16px; margin: 6px 0 0; padding: 0; list-style: none; font-size: 13px; }
.swatch { display: inline-block; width: 10px; height: 10px; margin-right: 6px; }
footer { margin-top: 36px; padding-top: 12px; border-top: 1px solid #d0d0d0; font-size: 13px; }
@media (max-width: 560px) {
  main { padding-top: 20px; }
  h1 { font-size: 22px; }
}
"""


def build_report(path=DEFAULT_OUTPUT):
    call_rows = european_convergence()
    parity_rows = parity_errors()
    american_reference, american_rows = american_convergence()
    scaling_rows = monte_carlo_scaling()
    calibration_rows = calibration()
    binomial_svg, binomial_legend = _binomial_svg(call_rows, american_rows)
    mc_svg, mc_legend = _mc_svg(scaling_rows)
    black_scholes_call = black_scholes_price(
        SPOT, STRIKE, MATURITY, RATE, VOLATILITY, kind="call"
    )

    body = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>StochPricer report</title>
<style>{CSS}</style>
</head>
<body>
<main>
<h1>StochPricer report</h1>
<p>This page runs the package at spot 100, strike 100, maturity 1 year, rate
4% and volatility 20% unless a section says otherwise. Seeds are fixed, so the
numbers are reproducible. The Black-Scholes call price for these inputs is
{_fmt(black_scholes_call, 4)}.</p>

<section>
<h2>Binomial tree convergence</h2>
<p>European call prices from the CRR tree compared with Black-Scholes, and
American put prices compared with a {AMERICAN_REFERENCE_STEPS}-step tree.</p>
{_tree_table(call_rows, "error vs Black-Scholes", True)}
{_tree_table(american_rows, f"gap to {AMERICAN_REFERENCE_STEPS}-step reference", True)}
<p>American put reference price ({AMERICAN_REFERENCE_STEPS} steps):
{_fmt(american_reference, 4)}.</p>
<div class="chart">
{binomial_svg}
</div>
{binomial_legend}
<p class="caption">Absolute error against 1 / steps. Straight lines through
the origin mean the error is proportional to 1 / steps. The American series
uses steps 50 to 800; the reference tree has {AMERICAN_REFERENCE_STEPS} steps.</p>
</section>

<section>
<h2>Strike alignment and parity oscillation</h2>
<p>Here the strike is 105 instead of 100, so it does not sit on a terminal
node of the tree.</p>
{_tree_table(parity_rows, "error vs Black-Scholes", False)}
</section>

<section>
<h2>Monte Carlo error scaling</h2>
<p>Standard error of the call price estimate as the number of paths grows,
seed 0 for every run.</p>
{_scaling_table(scaling_rows)}
<div class="chart">
{mc_svg}
</div>
{mc_legend}
<p class="caption">Standard error against 1 / sqrt(paths). Straight lines
through the origin mean the standard error is proportional to
1 / sqrt(paths).</p>
<p>Standard error calibration across {CALIBRATION_SEEDS} seeds with
{CALIBRATION_PATHS} paths per run. "std / SE" is the empirical standard
deviation of the price estimates divided by the mean reported standard error;
"95% coverage" is the share of runs where Black-Scholes lies within
1.96 standard errors of the estimate.</p>
{_calibration_table(calibration_rows)}
</section>
{MATH_SECTION}
<section>
<h2>What the numbers show</h2>
{_findings(call_rows, parity_rows, american_rows, scaling_rows, calibration_rows)}
</section>

<section>
<h2>Limitations</h2>
<ul>
<li>One parameter set (spot 100, maturity 1 year, rate 4%, volatility 20%)
and one option type per table. Convergence rates can differ for deep
in-the-money or out-of-the-money strikes and for high volatility.</li>
<li>The American put reference is a
{AMERICAN_REFERENCE_STEPS}-step tree, not a closed-form value.</li>
<li>The calibration check uses {CALIBRATION_SEEDS} seeds at
{CALIBRATION_PATHS} paths on one option. On {CALIBRATION_SEEDS} runs the
coverage estimate itself has a standard error of about 1.5 percentage
points.</li>
<li>No C++ implementation yet; this report covers the Python package
only.</li>
</ul>
</section>

<footer>
Generated by <code>reports/build_report.py</code>; no external assets.
</footer>
</main>
</body>
</html>
"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(body, encoding="utf-8")
    return target


def main():
    path = build_report()
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
