"""Compare the Python pricing functions with the standalone C++20 version.

Build the binary first (g++ with C++20 support):

    mkdir -p cpp/build
    g++ -O2 -std=c++20 -Wall -Wextra -Wpedantic -Werror cpp/stochpricer.cpp -o cpp/build/stochpricer_bench

Then run from the repo root:

    python benchmarks/compare_cpp.py

Both sides validate inputs, do one warm-up call, and time the same number of
calls on the same parameters. Prices must agree within 1e-9 or the script exits
non-zero.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from stochpricer import binomial_tree_price, black_scholes_price

DEFAULT_BINARY = (
    Path(__file__).resolve().parents[1] / "cpp" / "build" / "stochpricer_bench"
)
SPOT = 100.0
STRIKE = 100.0
MATURITY = 1.0
RATE = 0.04
VOLATILITY = 0.20
PRICE_TOLERANCE = 1e-9


@dataclass(frozen=True)
class Case:
    label: str
    mode: str
    kind: str
    steps: int | None
    american: bool
    repeats: int


CASES = (
    Case("black-scholes call", "bs", "call", None, False, 50_000),
    Case("european tree call 500", "tree", "call", 500, False, 20),
    Case("american tree put 500", "tree", "put", 500, True, 10),
    Case("european tree call 2000", "tree", "call", 2000, False, 2),
)


@dataclass(frozen=True)
class Comparison:
    case: Case
    python_price: float
    cpp_price: float
    python_ms: float
    cpp_ms: float

    @property
    def speedup(self) -> float:
        return self.python_ms / self.cpp_ms


def python_price(case: Case) -> float:
    if case.mode == "bs":
        return black_scholes_price(
            SPOT, STRIKE, MATURITY, RATE, VOLATILITY, kind=case.kind
        )
    if case.steps is None:
        raise ValueError("tree case needs steps")
    return binomial_tree_price(
        SPOT,
        STRIKE,
        MATURITY,
        RATE,
        VOLATILITY,
        kind=case.kind,
        steps=case.steps,
        american=case.american,
    )


def time_python(case: Case) -> tuple[float, float]:
    python_price(case)  # warm-up
    start = time.perf_counter()
    for _ in range(case.repeats):
        price = python_price(case)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return price, elapsed_ms / case.repeats


def cpp_command(binary: Path, case: Case) -> list[str]:
    params = [
        str(SPOT),
        str(STRIKE),
        str(MATURITY),
        str(RATE),
        str(VOLATILITY),
    ]
    if case.mode == "bs":
        return [str(binary), "bs", case.kind, *params, str(case.repeats)]
    if case.steps is None:
        raise ValueError("tree case needs steps")
    exercise = "american" if case.american else "european"
    return [
        str(binary),
        "tree",
        case.kind,
        *params,
        str(case.steps),
        exercise,
        str(case.repeats),
    ]


def run_cpp(binary: Path, case: Case) -> tuple[float, float]:
    completed = subprocess.run(
        cpp_command(binary, case), capture_output=True, text=True, check=False
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"C++ benchmark failed for {case.label}: {completed.stderr.strip()}"
        )
    try:
        payload = json.loads(completed.stdout)
        price = float(payload["price"])
        ms_per_call = float(payload["ms_per_call"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        raise RuntimeError(
            f"unexpected C++ benchmark output for {case.label}: "
            f"{completed.stdout!r}"
        ) from error
    if ms_per_call <= 0.0:
        raise RuntimeError(f"C++ benchmark returned a non-positive time for {case.label}")
    return price, ms_per_call


def compare(binary: Path) -> list[Comparison]:
    rows = []
    for case in CASES:
        py_price, py_ms = time_python(case)
        cpp_price, cpp_ms = run_cpp(binary, case)
        if abs(py_price - cpp_price) > PRICE_TOLERANCE:
            raise RuntimeError(
                f"price mismatch for {case.label}: python {py_price!r}, "
                f"C++ {cpp_price!r}"
            )
        rows.append(Comparison(case, py_price, cpp_price, py_ms, cpp_ms))
    return rows


def format_table(rows: list[Comparison]) -> str:
    header = (
        f"{'case':<26} {'price':>10} {'python ms':>10} {'C++ ms':>9} "
        f"{'speedup':>8}"
    )
    lines = [header, "-" * len(header)]
    for row in rows:
        lines.append(
            f"{row.case.label:<26} {row.python_price:>10.6f} "
            f"{row.python_ms:>10.4f} {row.cpp_ms:>9.4f} {row.speedup:>7.1f}x"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cpp-bin", type=Path, default=DEFAULT_BINARY)
    args = parser.parse_args(argv)
    if not args.cpp_bin.is_file():
        print(
            f"C++ binary not found at {args.cpp_bin}; build it first with "
            "g++ -O2 -std=c++20 -Wall -Wextra -Wpedantic -Werror "
            f"cpp/stochpricer.cpp -o {args.cpp_bin}",
            file=sys.stderr,
        )
        return 1
    try:
        rows = compare(args.cpp_bin)
    except (OSError, RuntimeError) as error:
        print(error, file=sys.stderr)
        return 1
    print(format_table(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
