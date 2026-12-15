// Golden digests. They guard against a change of behaviour nobody intended, and because
// every compiler and the browser build run this same test, they also prove that all builds
// compute the same game.
//
// These values may change only together with MECHANICS_VERSION or the standard ruleset, and
// that change needs an entry in docs/v2/decisions.md. They were last pinned for mechanics
// version 2 (decision D-59).
#include <array>

#include <doctest/doctest.h>

#include "support.hpp"

using namespace lanesim;

TEST_CASE("the standard ruleset has its pinned hash") {
    CHECK(to_hex(support::standard_rules().hash()) == "67ceb233beaaeffc8bc139e757dabd85f80d40325504a8f65ba9d17a8feae67d");
}

TEST_CASE("the scripted scene reaches its pinned digests") {
    Game game(support::standard_rules());
    support::Rng rng(20261214);
    std::array<int, 4> commands_by_tag{};
    std::size_t ticks_with_missiles = 0;
    for (int t = 0; t < 36'000; ++t) {
        const std::vector<Command> commands = support::scene_commands(rng, game.state());
        for (const Command& c : commands) {
            commands_by_tag[static_cast<std::size_t>(c.tag)] += 1;
        }
        REQUIRE(game.step(commands) == StepResult::Advanced);
        ticks_with_missiles += support::living_projectiles(game.state(), 0) + support::living_projectiles(game.state(), 1) > 0 ? 1 : 0;
        if (game.state().tick == 3000) {
            CHECK(to_hex(game.digest()) == "c176313b1acb2ab0ac7f4e6780d6f95c32685335a38d30519f8f9a23f85d20d7");
        }
    }
    CHECK(to_hex(game.digest()) == "f6eebc1d218607bc8637a13a91fb247ebb61fd57796c7c36f84487a0f490de6a");
    // The scene covers what the digests are meant to guard: every command, and fights.
    CHECK(commands_by_tag[static_cast<std::size_t>(CommandTag::PlaceMinion)] > 100);
    CHECK(commands_by_tag[static_cast<std::size_t>(CommandTag::RemoveMinion)] > 50);
    CHECK(commands_by_tag[static_cast<std::size_t>(CommandTag::DamageMinion)] > 50);
    CHECK(ticks_with_missiles > 10'000);
    CHECK(game.state().next_serial[0] > 300);
}
