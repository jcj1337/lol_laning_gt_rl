// Ticks per second of the toy scene, on one core and on several.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#include "script.hpp"
#include "toy.hpp"

namespace {

constexpr std::uint32_t TICKS = 300'000;
constexpr int RUNS = 5;

struct Run {
    double ticks_per_s;
    std::uint32_t deaths;
    std::uint8_t digest_byte;
};

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

Run run_one() {
    toy::State s = toy::State::initial();
    const auto start = std::chrono::steady_clock::now();
    for (std::uint32_t t = 0; t < TICKS; ++t) {
        s.step(toy::replay_drift(t));
    }
    const double secs = seconds_since(start);
    return {TICKS / secs, s.deaths, s.digest()[0]};
}

struct Spread {
    double median, low, high;
};

Spread spread(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return {v[v.size() / 2], v.front(), v.back()};
}

}  // namespace

int main() {
    run_one();
    std::vector<Run> single;
    for (int r = 0; r < RUNS; ++r) {
        single.push_back(run_one());
    }
    std::vector<double> rates;
    for (const Run& r : single) {
        rates.push_back(r.ticks_per_s);
        if (r.deaths != single[0].deaths || r.digest_byte != single[0].digest_byte || r.deaths == 0) {
            std::fprintf(stderr, "runs disagree, or the scene never fought\n");
            return EXIT_FAILURE;
        }
    }
    const Spread one = spread(rates);
    std::printf("single core: %.0f ticks/s (range %.0f to %.0f), deaths per run %u, digest byte %u\n", one.median, one.low,
                one.high, single[0].deaths, static_cast<unsigned>(single[0].digest_byte));

    for (const unsigned threads : {5u, 6u, 12u}) {
        std::vector<double> totals;
        for (int r = 0; r < RUNS; ++r) {
            const auto start = std::chrono::steady_clock::now();
            {
                std::vector<std::jthread> pool;
                for (unsigned t = 0; t < threads; ++t) {
                    pool.emplace_back([] { run_one(); });
                }
            }
            totals.push_back(static_cast<double>(threads) * TICKS / seconds_since(start));
        }
        const Spread many = spread(totals);
        std::printf("%u threads: %.0f ticks/s total (range %.0f to %.0f), %.0f per thread\n", threads, many.median, many.low,
                    many.high, many.median / threads);
    }
    return EXIT_SUCCESS;
}
