#include <array>
#include <limits>

#include <doctest/doctest.h>

#include "support.hpp"

using namespace lanesim;

TEST_CASE("two games given the same commands have equal digests at every tick") {
    Game a(support::standard_rules());
    Game b(support::standard_rules());
    support::Rng rng_a(7);
    support::Rng rng_b(7);
    for (int t = 0; t < 6000; ++t) {
        REQUIRE(a.step(support::scene_commands(rng_a, a.state())) == StepResult::Advanced);
        REQUIRE(b.step(support::scene_commands(rng_b, b.state())) == StepResult::Advanced);
        REQUIRE(a.digest() == b.digest());
    }
    CHECK(a.state().next_serial[0] > 40);
}

TEST_CASE("different commands give different digests") {
    Game a(support::standard_rules());
    Game b(support::standard_rules());
    const Command extra = support::place(0, MinionKind::Melee, -100.0f, 50.0f);
    REQUIRE(a.step() == StepResult::Advanced);
    REQUIRE(b.step(std::span(&extra, 1)) == StepResult::Advanced);
    CHECK(a.digest() != b.digest());
}

TEST_CASE("reset returns a game to its first digest") {
    Game game(support::standard_rules());
    const Digest first = game.digest();
    for (int t = 0; t < 2000; ++t) {
        game.step();
    }
    CHECK(game.digest() != first);
    game.reset();
    CHECK(game.digest() == first);
}

TEST_CASE("a refused command changes nothing") {
    Game game(support::standard_rules());
    const Digest before = game.digest();
    const Command outside = support::place(0, MinionKind::Melee, 0.0f, 601.0f);
    const Command bad_team = support::place(2, MinionKind::Melee, 0.0f, 0.0f);
    const Command not_a_number = support::place(0, MinionKind::Melee, 0.0f, std::numeric_limits<float>::quiet_NaN());
    const Command fine = support::place(1, MinionKind::Siege, 10.0f, 10.0f);
    for (const Command& bad : {outside, bad_team, not_a_number}) {
        const std::array<Command, 2> commands{fine, bad};
        CHECK(game.step(commands) == StepResult::InvalidCommand);
        CHECK(game.digest() == before);
        CHECK(game.state().tick == 0);
    }
}
