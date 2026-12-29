// Standalone C++20 implementation of the Black-Scholes price and the
// Cox-Ross-Rubinstein tree used by benchmarks/compare_cpp.py. Validation and
// the tree recursion mirror the Python functions.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

double positive(const std::string& name, double value) {
    if (!std::isfinite(value) || value <= 0.0) {
        throw std::invalid_argument(name + " must be finite and positive");
    }
    return value;
}

double real(const std::string& name, double value) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument(name + " must be finite");
    }
    return value;
}

void validate_kind(const std::string& kind) {
    if (kind != "call" && kind != "put") {
        throw std::invalid_argument("kind must be 'call' or 'put'");
    }
}

double normal_cdf(double x) {
    return 0.5 * std::erfc(-x / std::sqrt(2.0));
}

double black_scholes_price(double spot, double strike, double maturity,
                           double rate, double volatility,
                           const std::string& kind) {
    positive("spot", spot);
    positive("strike", strike);
    positive("maturity", maturity);
    real("rate", rate);
    positive("volatility", volatility);
    validate_kind(kind);
    const double vol_time = volatility * std::sqrt(maturity);
    const double d1 =
        (std::log(spot) - std::log(strike) +
         (rate + 0.5 * volatility * volatility) * maturity) /
        vol_time;
    const double d2 = d1 - vol_time;
    const double discount = std::exp(-rate * maturity);
    if (kind == "call") {
        return spot * normal_cdf(d1) - strike * discount * normal_cdf(d2);
    }
    return strike * discount * normal_cdf(-d2) - spot * normal_cdf(-d1);
}

double binomial_tree_price(double spot, double strike, double maturity,
                           double rate, double volatility,
                           const std::string& kind, int steps,
                           bool american) {
    positive("spot", spot);
    positive("strike", strike);
    positive("maturity", maturity);
    real("rate", rate);
    positive("volatility", volatility);
    validate_kind(kind);
    if (steps < 1) {
        throw std::invalid_argument("steps must be a positive integer");
    }
    const double dt = maturity / steps;
    const double up = std::exp(volatility * std::sqrt(dt));
    const double down = 1.0 / up;
    const double probability = (std::exp(rate * dt) - down) / (up - down);
    if (!(probability > 0.0 && probability < 1.0)) {
        throw std::invalid_argument(
            "risk-neutral probability is outside (0, 1); use more steps or "
            "check the inputs");
    }
    const double discount = std::exp(-rate * dt);
    auto payoff = [&](double stock_price) {
        return kind == "call" ? std::max(stock_price - strike, 0.0)
                              : std::max(strike - stock_price, 0.0);
    };
    std::vector<double> values(static_cast<std::size_t>(steps) + 1);
    for (int j = 0; j <= steps; ++j) {
        values[static_cast<std::size_t>(j)] =
            payoff(spot * std::pow(up, j) * std::pow(down, steps - j));
    }
    for (int step = steps - 1; step >= 0; --step) {
        for (int node = 0; node <= step; ++node) {
            const double continuation =
                discount * (probability * values[static_cast<std::size_t>(node) + 1] +
                            (1.0 - probability) * values[static_cast<std::size_t>(node)]);
            if (american) {
                const double stock_price =
                    spot * std::pow(up, node) * std::pow(down, step - node);
                values[static_cast<std::size_t>(node)] =
                    std::max(continuation, payoff(stock_price));
            } else {
                values[static_cast<std::size_t>(node)] = continuation;
            }
        }
    }
    return values[0];
}

double parse_double(const std::string& text, const std::string& name) {
    std::size_t used = 0;
    double value = 0.0;
    try {
        value = std::stod(text, &used);
    } catch (const std::exception&) {
        throw std::invalid_argument(name + " must be a number");
    }
    if (used != text.size()) {
        throw std::invalid_argument(name + " must be a number");
    }
    return value;
}

int parse_int(const std::string& text, const std::string& name) {
    std::size_t used = 0;
    long value = 0;
    try {
        value = std::stol(text, &used);
    } catch (const std::exception&) {
        throw std::invalid_argument(name + " must be a positive integer");
    }
    if (used != text.size() || value < 1 ||
        value > std::numeric_limits<int>::max()) {
        throw std::invalid_argument(name + " must be a positive integer");
    }
    return static_cast<int>(value);
}

template <typename Function>
void print_result(const Function& price_once, int repeats) {
    double price = price_once();
    const auto start = std::chrono::steady_clock::now();
    for (int run = 0; run < repeats; ++run) {
        price = price_once();
    }
    const auto stop = std::chrono::steady_clock::now();
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(stop - start).count();
    std::cout << std::setprecision(17) << "{\"price\": " << price
              << ", \"ms_per_call\": " << elapsed_ms / repeats << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            throw std::invalid_argument(
                "usage: stochpricer_bench bs KIND SPOT STRIKE MATURITY RATE "
                "VOLATILITY REPEATS | tree KIND SPOT STRIKE MATURITY RATE "
                "VOLATILITY STEPS EUROPEAN|AMERICAN REPEATS");
        }
        const std::string mode = argv[1];
        if (mode == "bs") {
            if (argc != 9) {
                throw std::invalid_argument(
                    "usage: stochpricer_bench bs KIND SPOT STRIKE MATURITY "
                    "RATE VOLATILITY REPEATS");
            }
            const std::string kind = argv[2];
            const double spot = parse_double(argv[3], "spot");
            const double strike = parse_double(argv[4], "strike");
            const double maturity = parse_double(argv[5], "maturity");
            const double rate = parse_double(argv[6], "rate");
            const double volatility = parse_double(argv[7], "volatility");
            const int repeats = parse_int(argv[8], "repeats");
            print_result(
                [&]() {
                    return black_scholes_price(spot, strike, maturity, rate,
                                               volatility, kind);
                },
                repeats);
        } else if (mode == "tree") {
            if (argc != 11) {
                throw std::invalid_argument(
                    "usage: stochpricer_bench tree KIND SPOT STRIKE MATURITY "
                    "RATE VOLATILITY STEPS EUROPEAN|AMERICAN REPEATS");
            }
            const std::string kind = argv[2];
            const double spot = parse_double(argv[3], "spot");
            const double strike = parse_double(argv[4], "strike");
            const double maturity = parse_double(argv[5], "maturity");
            const double rate = parse_double(argv[6], "rate");
            const double volatility = parse_double(argv[7], "volatility");
            const int steps = parse_int(argv[8], "steps");
            const std::string exercise = argv[9];
            bool american = false;
            if (exercise == "american") {
                american = true;
            } else if (exercise != "european") {
                throw std::invalid_argument(
                    "exercise must be 'european' or 'american'");
            }
            const int repeats = parse_int(argv[10], "repeats");
            print_result(
                [&]() {
                    return binomial_tree_price(spot, strike, maturity, rate,
                                               volatility, kind, steps,
                                               american);
                },
                repeats);
        } else {
            throw std::invalid_argument("mode must be 'bs' or 'tree'");
        }
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << "\n";
        return 1;
    }
    return 0;
}
