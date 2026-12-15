// Games share nothing, so games stepped at the same time on several threads must match the
// same games stepped one after another. ThreadSanitizer runs this test on Linux and would
// report any hidden shared state in the engine.
#include <thread>

#include <doctest/doctest.h>

#include "support.hpp"

using namespace lanesim;

TEST_CASE("games stepped on separate threads match the same games stepped in turn") {
    constexpr std::size_t GAMES = 8;
    constexpr int TICKS = 4000;
    const Ruleset rules = support::standard_rules();
    const auto play = [](Game& game, std::size_t index) {
        support::Rng rng(100 + index);
        for (int t = 0; t < TICKS; ++t) {
            game.step(support::scene_commands(rng, game.state()));
        }
    };

    std::vector<Game> in_turn(GAMES, Game(rules));
    for (std::size_t g = 0; g < GAMES; ++g) {
        play(in_turn[g], g);
    }

    std::vector<Game> together(GAMES, Game(rules));
    {
        std::vector<std::jthread> threads;
        for (std::size_t g = 0; g < GAMES; ++g) {
            threads.emplace_back(play, std::ref(together[g]), g);
        }
    }

    for (std::size_t g = 0; g < GAMES; ++g) {
        CHECK(in_turn[g].digest() == together[g].digest());
    }
    CHECK(in_turn[0].digest() != in_turn[1].digest());
}
