// The S1 speed baseline: ticks per second for the standard lane with marching minions.
// Usage: lanesim_bench <ruleset.toml>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "game.hpp"
#include "ruleset_toml.hpp"

namespace {

constexpr int TICKS_PER_GAME = 30 * 60 * 20;
constexpr int GAMES_PER_RUN = 50;
constexpr int RUNS = 7;

struct RunResult {
    double ticks_per_second;
    std::uint32_t minions_per_team;  // spawned in the last game, to show the timed work was real
    lanesim::Digest digest;
};

RunResult run(const lanesim::Ruleset& rules) {
    lanesim::Game game(rules);
    const auto start = std::chrono::steady_clock::now();
    for (int g = 0; g < GAMES_PER_RUN; ++g) {
        game.reset();
        for (int t = 0; t < TICKS_PER_GAME; ++t) {
            game.step();
        }
    }
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    return {static_cast<double>(TICKS_PER_GAME) * GAMES_PER_RUN / elapsed.count(), game.state().next_serial[0] - 1, game.digest()};
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: lanesim_bench <ruleset.toml>\n");
        return EXIT_FAILURE;
    }
    std::ifstream file(argv[1], std::ios::binary);
    const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    std::string error;
    const auto rules = lanesim::parse_ruleset(text, error);
    if (!rules) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return EXIT_FAILURE;
    }

    std::vector<double> rates;
    RunResult last{};
    const lanesim::Digest expected = run(*rules).digest;
    for (int r = 0; r < RUNS; ++r) {
        last = run(*rules);
        if (last.digest != expected) {
            std::fprintf(stderr, "run %d ended on a different digest: the timed work was not the same\n", r);
            return EXIT_FAILURE;
        }
        rates.push_back(last.ticks_per_second);
    }
    std::sort(rates.begin(), rates.end());
    std::printf("standard lane, %d games of %d ticks per run, %d runs after one warm-up\n", GAMES_PER_RUN, TICKS_PER_GAME, RUNS);
    std::printf("ticks per second: median %.0f, min %.0f, max %.0f\n", rates[RUNS / 2], rates.front(), rates.back());
    std::printf("minions spawned per team per game: %u\n", last.minions_per_team);
    std::printf("final digest of every run: %s\n", lanesim::to_hex(last.digest).c_str());
    return EXIT_SUCCESS;
}
