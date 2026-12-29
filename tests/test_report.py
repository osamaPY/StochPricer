import re
from pathlib import Path

import pytest

from reports.build_report import (
    AMERICAN_REFERENCE_STEPS,
    AMERICAN_STEPS,
    CALL_STEPS,
    MC_PATHS,
    MC_VARIANTS,
    PARITY_STEPS,
    ConvergenceRow,
    _svg_line_chart,
    _tree_table,
    american_convergence,
    build_report,
    calibration,
    european_convergence,
    monte_carlo_scaling,
    parity_errors,
)
from stochpricer import black_scholes_price

REPO_ROOT = Path(__file__).resolve().parents[1]
HEADINGS = (
    "Binomial tree convergence",
    "Strike alignment and parity oscillation",
    "Monte Carlo error scaling",
    "Math notes",
    "What the numbers show",
    "Limitations",
)


def _assert_plain_report(text):
    assert text.startswith("<!doctype html>")
    for heading in HEADINGS:
        assert f"<h2>{heading}</h2>" in text
    assert text.count("<svg viewBox=") == 2
    assert text.count("<table>") == 5
    for marker in ("<script", "<link", " src=", " href="):
        assert marker not in text
    assert re.search(r"\b(?:nan|inf|infinity)\b", text, re.IGNORECASE) is None


@pytest.fixture(scope="module")
def generated_report(tmp_path_factory):
    path = tmp_path_factory.mktemp("report") / "index.html"
    build_report(path)
    return path.read_text(encoding="utf-8")


def test_european_convergence_shows_first_order_rate():
    rows = european_convergence()
    assert [row.steps for row in rows] == list(CALL_STEPS)
    assert all(row.error < 0.0 for row in rows)
    ratios = [
        abs(rows[i - 1].error / rows[i].error) for i in range(1, len(rows))
    ]
    assert all(1.8 < ratio < 2.2 for ratio in ratios)
    assert abs(rows[0].error) > 100.0 * abs(rows[-1].error)


def test_parity_oscillation_flips_sign_each_step():
    rows = parity_errors()
    assert [row.steps for row in rows] == list(PARITY_STEPS)
    assert all(0.01 < abs(row.error) < 0.05 for row in rows)
    assert all(
        rows[i - 1].error * rows[i].error < 0.0 for i in range(1, len(rows))
    )


def test_american_put_convergence_approaches_reference():
    reference, rows = american_convergence()
    assert [row.steps for row in rows] == list(AMERICAN_STEPS)
    assert 6.3 < reference < 6.5
    assert all(row.error < 0.0 for row in rows)
    magnitudes = [abs(row.error) for row in rows]
    assert all(
        magnitudes[i] < magnitudes[i - 1] for i in range(1, len(magnitudes))
    )
    assert magnitudes[-1] < magnitudes[0] / 20.0


def test_monte_carlo_scaling_matches_sqrt_paths():
    rows = monte_carlo_scaling()
    assert [row.paths for row in rows] == list(MC_PATHS)
    labels = [label for label, _, _ in MC_VARIANTS]
    for label in labels:
        errors = [row.standard_errors[label] for row in rows]
        assert all(
            errors[i] < errors[i - 1] for i in range(1, len(errors))
        )
        ratios = [errors[i - 1] / errors[i] for i in range(1, len(errors))]
        assert all(1.8 < ratio < 2.3 for ratio in ratios)
    last = rows[-1].standard_errors
    assert last["plain"] > last["antithetic"] > last["both"]
    assert last["plain"] > last["control variate"] > last["both"]


def test_calibration_ratio_and_coverage_are_reasonable():
    rows = calibration()
    expected = black_scholes_price(100.0, 100.0, 1.0, 0.04, 0.20)
    assert [row.variant for row in rows] == [
        label for label, _, _ in MC_VARIANTS
    ]
    for row in rows:
        assert row.mean_standard_error > 0.0
        assert 0.8 < row.ratio < 1.2
        assert 0.85 <= row.coverage <= 1.0
        assert abs(row.mean_price - expected) < 0.05


def test_tree_table_formats_and_escapes_labels():
    rows = [
        ConvergenceRow(steps=10, price=1.23456, error=-0.0123456),
        ConvergenceRow(steps=20, price=1.24, error=-0.00617),
    ]
    table = _tree_table(rows, "a<b", True)
    assert "a&lt;b" in table
    assert "error ratio" in table
    assert "2.00" in table
    assert "-1.235e-02" in table
    plain = _tree_table(rows, "error", False)
    assert "error ratio" not in plain


def test_line_chart_rejects_bad_input():
    series = [("a", [0.0, 1.0], [0.0, 1.0])]
    with pytest.raises(ValueError):
        _svg_line_chart([], ["#000000"], aria_label="bad", x_label="x", y_label="y")
    with pytest.raises(ValueError):
        _svg_line_chart(
            [("a", [0.0, 1.0], [0.0, float("nan")])],
            ["#000000"],
            aria_label="bad",
            x_label="x",
            y_label="y",
        )
    with pytest.raises(ValueError):
        _svg_line_chart(
            series,
            ["#000000", "#111111"],
            aria_label="bad",
            x_label="x",
            y_label="y",
        )
    with pytest.raises(ValueError):
        _svg_line_chart(
            [("a", [0.0], [0.0, 1.0])],
            ["#000000"],
            aria_label="bad",
            x_label="x",
            y_label="y",
        )
    svg = _svg_line_chart(
        series, ["#000000"], aria_label="good", x_label="x", y_label="y"
    )
    assert svg.startswith("<svg viewBox=")
    assert svg.count("<path d=") == 1


def test_build_report_writes_plain_self_contained_page(generated_report):
    _assert_plain_report(generated_report)
    assert "9.9251" in generated_report
    assert "K=105" in generated_report
    assert f"{AMERICAN_REFERENCE_STEPS}-step reference" in generated_report
    assert "d1 = (ln(S / K)" in generated_report
    assert "Var(Y_hat) = Var(Y) / n" in generated_report


def test_committed_report_is_present_and_plain():
    committed = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    _assert_plain_report(committed)
    assert "K=105" in committed
    assert "Binomial tree convergence" in committed
