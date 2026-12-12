// Behaviour tests for the toy scene and the worker pool. No test framework: each test
// returns normally or prints the failed check and exits.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "script.hpp"
#include "toy.hpp"
#ifndef TOY_NO_THREADS
#include "worker_pool.hpp"
#endif

namespace {

#define CHECK(condition, message)                                                  \
    do {                                                                           \
        if (!(condition)) {                                                        \
            std::fprintf(stderr, "FAILED %s:%d: %s\n", __FILE__, __LINE__, message); \
            std::exit(EXIT_FAILURE);                                               \
        }                                                                          \
    } while (false)

void same_inputs_give_same_digests_and_a_restore_continues_identically() {
    toy::State a = toy::State::initial();
    toy::State b = toy::State::initial();
    std::vector<std::byte> saved;
    for (std::uint32_t t = 0; t < 3000; ++t) {
        const toy::Drift drift = toy::replay_drift(t);
        a.step(drift);
        b.step(drift);
        CHECK(a.digest() == b.digest(), "two runs with the same inputs diverged");
        if (t == 1500) {
            saved.assign(a.bytes().begin(), a.bytes().end());
        }
    }
    toy::State c{};
    CHECK(saved.size() == sizeof c, "the snapshot has the wrong size");
    std::memcpy(&c, saved.data(), saved.size());
    for (std::uint32_t t = 1501; t < 3000; ++t) {
        c.step(toy::replay_drift(t));
    }
    CHECK(a.digest() == c.digest(), "a restored snapshot did not continue identically");
}

void mirrored_commands_keep_the_teams_mirrored_bit_for_bit() {
    toy::State s = toy::State::initial();
    for (std::uint32_t t = 0; t < 30'000; ++t) {
        const auto d = static_cast<std::int8_t>(static_cast<int>((t / 40) % 3) - 1);
        s.step({d, d});
        CHECK(s.is_mirrored(), "symmetry broke");
    }
    CHECK(s.deaths > 0 && s.shots > 0, "the scene never fought");
}

void no_value_is_ever_nan_and_units_stay_in_the_lane() {
    toy::State s = toy::State::initial();
    for (std::uint32_t t = 0; t < 10'000; ++t) {
        s.step(toy::scripted_drift(t, 13, 17));
        for (const toy::Unit& u : s.units) {
            CHECK(std::isfinite(u.pos.x) && std::isfinite(u.pos.y), "a position is not finite");
            CHECK(std::fabs(u.pos.y) <= toy::HALF_WIDTH + toy::PUSH_MAX, "a unit left the lane");
        }
    }
}

void observations_mirror_between_the_teams() {
    toy::State s = toy::State::initial();
    for (std::uint32_t t = 0; t < 2000; ++t) {
        s.step({1, 1});
    }
    std::array<float, toy::OBS_LEN> a{};
    std::array<float, toy::OBS_LEN> b{};
    s.observe(0, a);
    s.observe(1, b);
    CHECK(a == b, "mirrored teams see different observations");
}

#ifndef TOY_NO_THREADS
void the_pool_runs_every_index_once_and_parallel_games_match_serial_games() {
    constexpr std::size_t GAMES = 64;
    constexpr std::uint32_t CALLS = 50;
    std::vector<toy::State> serial(GAMES, toy::State::initial());
    std::vector<toy::State> parallel = serial;
    std::vector<std::atomic<std::uint32_t>> visits(GAMES);
    toy::WorkerPool pool(4);
    for (std::uint32_t call = 0; call < CALLS; ++call) {
        const auto drift = [call](std::size_t g) { return toy::scripted_drift(call + static_cast<std::uint32_t>(g), 3, 5); };
        for (std::size_t g = 0; g < GAMES; ++g) {
            for (int k = 0; k < 4; ++k) {
                serial[g].step(drift(g));
            }
        }
        pool.parallel_for(GAMES, [&](std::size_t g) {
            visits[g].fetch_add(1, std::memory_order_relaxed);
            for (int k = 0; k < 4; ++k) {
                parallel[g].step(drift(g));
            }
        });
    }
    for (std::size_t g = 0; g < GAMES; ++g) {
        CHECK(visits[g].load() == CALLS, "the pool skipped or repeated an index");
        CHECK(serial[g].digest() == parallel[g].digest(), "a game stepped on the pool differs from the same game stepped serially");
    }
    CHECK(serial[0].digest() != serial[1].digest(), "different commands gave the same game");
}
#endif

// Compares this build against the digests recorded from the Rust toy on 2026-12-12.
void digests_match_the_recorded_file(const char* path) {
    std::ifstream file(path);
    CHECK(file.is_open(), "cannot open the recorded digest file");
    toy::State s = toy::State::initial();
    std::string line;
    std::uint32_t checkpoints = 0;
    for (std::uint32_t t = 0; t < 30'000; ++t) {
        s.step(toy::replay_drift(t));
        if ((t + 1) % 100 != 0) {
            continue;
        }
        CHECK(static_cast<bool>(std::getline(file, line)), "the recorded file is too short");
        std::string hex;
        for (const std::uint8_t b : s.digest()) {
            hex += "0123456789abcdef"[b / 16u];
            hex += "0123456789abcdef"[b % 16u];
        }
        CHECK(line.compare(0, 64, hex) == 0, "a digest differs from the recorded Rust digest");
        ++checkpoints;
    }
    CHECK(checkpoints == 300, "expected 300 checkpoints");
}

}  // namespace

int main(int argc, char** argv) {
    same_inputs_give_same_digests_and_a_restore_continues_identically();
    mirrored_commands_keep_the_teams_mirrored_bit_for_bit();
    no_value_is_ever_nan_and_units_stay_in_the_lane();
    observations_mirror_between_the_teams();
#ifndef TOY_NO_THREADS
    the_pool_runs_every_index_once_and_parallel_games_match_serial_games();
#endif
    if (argc > 1) {
        digests_match_the_recorded_file(argv[1]);
    }
    std::printf("all toy tests passed%s\n", argc > 1 ? ", including the recorded Rust digests" : "");
    return EXIT_SUCCESS;
}
