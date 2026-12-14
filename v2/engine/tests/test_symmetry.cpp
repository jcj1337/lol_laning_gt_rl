#include <doctest/doctest.h>

#include "support.hpp"

using namespace lanesim;

namespace {

// Field by field, comparing positions by value: +0 and -0 are equal here, and a state can
// hold either (docs/v2/design.md section 5.3).
bool same_values(const State& a, const State& b) {
    if (a.tick != b.tick || a.failure != b.failure || a.next_serial != b.next_serial) {
        return false;
    }
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (std::size_t i = 0; i < MINIONS_PER_TEAM; ++i) {
            const Minion& m = a.minions[team][i];
            const Minion& n = b.minions[team][i];
            const bool same = m.alive == n.alive && m.kind == n.kind && m.serial == n.serial && m.pos.x == n.pos.x &&
                              m.pos.y == n.pos.y;
            if (!same) {
                return false;
            }
        }
    }
    return true;
}

}  // namespace

TEST_CASE("with mirrored commands the game equals its own mirror image at every tick") {
    Game game(support::standard_rules());
    support::Rng rng(21);
    for (int t = 0; t < 12'000; ++t) {
        std::vector<Command> commands;
        for (const Command& c : support::scene_commands(rng)) {
            commands.push_back(c);
            commands.push_back(support::place(static_cast<Team>(1 - c.team), c.kind, -c.pos.x, -c.pos.y));
        }
        REQUIRE(game.step(commands) == StepResult::Advanced);
        REQUIRE(same_values(mirrored(game.state()), game.state()));
    }
    CHECK(game.state().next_serial[0] > 100);
}

TEST_CASE("one-sided commands break the mirror, so the comparison can fail") {
    Game game(support::standard_rules());
    const Command one_sided = support::place(0, MinionKind::Caster, -300.0f, 20.0f);
    game.step(std::span(&one_sided, 1));
    CHECK_FALSE(same_values(mirrored(game.state()), game.state()));
}

TEST_CASE("mirroring the commands of a game mirrors the game") {
    Game game(support::standard_rules());
    Game twin(support::standard_rules());
    support::Rng rng(22);
    for (int t = 0; t < 6000; ++t) {
        const std::vector<Command> commands = support::scene_commands(rng);
        std::vector<Command> flipped;
        for (const Command& c : commands) {
            flipped.push_back(support::place(static_cast<Team>(1 - c.team), c.kind, -c.pos.x, -c.pos.y));
        }
        game.step(commands);
        twin.step(flipped);
        REQUIRE(same_values(mirrored(game.state()), twin.state()));
    }
}
