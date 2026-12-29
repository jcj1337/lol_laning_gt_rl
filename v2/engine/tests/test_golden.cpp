// Golden digests. They guard against a change of behaviour nobody intended, and because
// every compiler and the browser build run this same test, they also prove that all builds
// compute the same game.
//
// These values may change only together with MECHANICS_VERSION or the standard ruleset, and
// that change needs an entry in docs/v2/decisions.md. They were last pinned for mechanics
// version 5 (decision D-139).
#include <array>

#include <doctest/doctest.h>

#include "support.hpp"

using namespace lanesim;

TEST_CASE("the standard ruleset has its pinned hash") {
    CHECK(to_hex(support::standard_rules().hash()) == "8de21eccbe23b875a9bb3618ffa753d10ae139dba0f60ba7bc6f49751a15ec99");
}

TEST_CASE("the scripted scene reaches its pinned digests") {
    // The seed is one whose game runs the full 20 minutes. With seeds 20261214 and 20261215 a
    // team runs out of minion slots near minute 14: after an outer tower falls, a wave can pile
    // up at the inner tower faster than the tower kills it (open question O-55).
    Game game(support::standard_rules());
    support::Rng rng(20261217);
    std::array<int, 12> commands_by_tag{};
    std::size_t ticks_with_missiles = 0;
    for (int t = 0; t < 36'000; ++t) {
        const std::vector<Command> commands = support::scene_commands(rng, game.state());
        for (const Command& c : commands) {
            commands_by_tag[static_cast<std::size_t>(c.tag)] += 1;
        }
        const StepResult result = game.step(commands);
        CAPTURE(game.state().tick);
        CAPTURE(static_cast<int>(game.state().failure));
        CAPTURE(support::living_minions(game.state(), 0));
        CAPTURE(support::living_minions(game.state(), 1));
        CAPTURE(support::living_projectiles(game.state(), 0));
        CAPTURE(support::living_projectiles(game.state(), 1));
        REQUIRE(result == StepResult::Advanced);
        if (support::living_projectiles(game.state(), 0) + support::living_projectiles(game.state(), 1) > 0) {
            ticks_with_missiles += 1;
        }
        if (game.state().tick == 3000) {
            CHECK(to_hex(game.digest()) == "4cfa2e18938e62d351e04bd8641e75287fc8a7b34e9a789ed1f12c987da06a05");
        }
    }
    CHECK(to_hex(game.digest()) == "7dc3a4a2765b31bbdda45d0a185af155ce6073513e8e468819f1f03c564bc219");
    // The scene covers what the digests are meant to guard: every command, and fights.
    CHECK(commands_by_tag[static_cast<std::size_t>(CommandTag::PlaceMinion)] > 100);
    CHECK(commands_by_tag[static_cast<std::size_t>(CommandTag::RemoveMinion)] > 50);
    CHECK(commands_by_tag[static_cast<std::size_t>(CommandTag::DamageMinion)] > 50);
    for (const CommandTag tag : {CommandTag::Move, CommandTag::Attack, CommandTag::Stop, CommandTag::Recall, CommandTag::CastOrb}) {
        CHECK(commands_by_tag[static_cast<std::size_t>(tag)] > 20);
    }
    CHECK(commands_by_tag[static_cast<std::size_t>(CommandTag::BuyItem)] > 5);
    CHECK(game.state().champions[0].creep_score + game.state().champions[1].creep_score > 5);
    CHECK(ticks_with_missiles > 10'000);
    CHECK(game.state().next_serial[0] > 300);
}
