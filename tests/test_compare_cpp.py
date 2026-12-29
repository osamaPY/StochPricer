"""Check the C++ benchmark helper and, when the binary is built, its prices."""

from __future__ import annotations

from pathlib import Path

import pytest

from benchmarks.compare_cpp import CASES, compare, main

ROOT = Path(__file__).resolve().parents[1]


def test_reports_missing_binary(tmp_path, capsys):
    missing = tmp_path / "stochpricer_bench"
    assert main(["--cpp-bin", str(missing)]) == 1
    assert "not found" in capsys.readouterr().err


@pytest.fixture(scope="module")
def cpp_binary():
    binary = ROOT / "cpp" / "build" / "stochpricer_bench"
    if not binary.is_file():
        pytest.skip("cpp/build/stochpricer_bench is not built")
    return binary


def test_cpp_prices_match_python(cpp_binary):
    rows = compare(cpp_binary)
    assert len(rows) == len(CASES)
    for row in rows:
        assert row.python_price == pytest.approx(row.cpp_price, abs=1e-9)
        assert row.python_ms > 0.0
        assert row.cpp_ms > 0.0
