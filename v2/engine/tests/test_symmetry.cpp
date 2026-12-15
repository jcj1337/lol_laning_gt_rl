// The two teams play by the same rules: a game with mirrored input equals its own mirror
// image, in every field of the state, at every tick.
#include <array>
#include <bit>
#include <string>

#include <doctest/doctest.h>

#include "support.hpp"

using namespace lanesim;

namespace {

// A coordinate can be +0 or -0, which are equal as values and differ as bytes. Adding zero
// turns both into +0, so that states can then be compared byte for byte, which covers every field.
State with_plain_zeros(const State& state) {
    State out = state;
    for (auto& slots : out.minions) {
        for (Minion& m : slots) {
            m.pos = {m.pos.x + 0.0f, m.pos.y + 0.0f};
        }
    }
    for (auto& slots : out.projectiles) {
        for (Projectile& p : slots) {
            p.pos = {p.pos.x + 0.0f, p.pos.y + 0.0f};
        }
    }
    return out;
}

template <typename T>
bool same_bytes(const T& a, const T& b) {
    using Bytes = std::array<std::uint8_t, sizeof(T)>;
    return std::bit_cast<Bytes>(a) == std::bit_cast<Bytes>(b);
}

// Where two states first differ by value, or an empty text.
std::string difference(const State& first, const State& second) {
    const State a = with_plain_zeros(first);
    const State b = with_plain_zeros(second);
    if (same_bytes(a, b)) {
        return {};
    }
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (std::size_t i = 0; i < MINIONS_PER_TEAM; ++i) {
            if (!same_bytes(a.minions[team][i], b.minions[team][i])) {
                return "minion slot " + std::to_string(i) + " of team " + std::to_string(team);
            }
        }
        for (std::size_t i = 0; i < PROJECTILES_PER_TEAM; ++i) {
            if (!same_bytes(a.projectiles[team][i], b.projectiles[team][i])) {
                return "projectile slot " + std::to_string(i) + " of team " + std::to_string(team);
            }
        }
        for (std::size_t i = 0; i < TOWERS_PER_TEAM; ++i) {
            if (!same_bytes(a.towers[team][i], b.towers[team][i])) {
                return "tower " + std::to_string(i) + " of team " + std::to_string(team);
            }
        }
    }
    return "the tick, the failure, the serial counters or the spawner";
}

}  // namespace

TEST_CASE("the standard game with its fights equals its own mirror image at every tick for 25 minutes") {
    Game game(support::standard_rules());
    std::size_t ticks_with_missiles = 0;
    for (int t = 0; t < 30 * 60 * 25; ++t) {
        REQUIRE(game.step() == StepResult::Advanced);
        CAPTURE(game.state().tick);
        REQUIRE(difference(mirrored(game.state()), game.state()) == "");
        ticks_with_missiles += support::living_projectiles(game.state(), 0) > 0 ? 1 : 0;
    }
    CHECK(game.state().next_serial[0] > 250);
    CHECK(ticks_with_missiles > 10'000);
}

TEST_CASE("with mirrored commands the game equals its own mirror image at every tick for 20 minutes") {
    Game game(support::standard_rules());
    support::Rng rng(21);
    std::size_t hand_tool_commands = 0;
    for (int t = 0; t < 30 * 60 * 20; ++t) {
        std::vector<Command> commands;
        for (const Command& c : support::scene_commands(rng, game.state())) {
            commands.push_back(c);
            commands.push_back(support::mirrored_command(c));
            hand_tool_commands += c.tag == CommandTag::PlaceMinion ? 0 : 1;
        }
        REQUIRE(game.step(commands) == StepResult::Advanced);
        CAPTURE(game.state().tick);
        REQUIRE(difference(mirrored(game.state()), game.state()) == "");
    }
    CHECK(hand_tool_commands > 50);
}

TEST_CASE("one-sided commands break the mirror, so the comparison can fail") {
    Game placed(support::standard_rules());
    support::step_with(placed, {support::place(0, MinionKind::Caster, -300.0f, 20.0f)});
    CHECK(difference(mirrored(placed.state()), placed.state()) != "");

    Game damaged(support::standard_rules());
    support::step_with(damaged, {support::place(0, MinionKind::Melee, -300.0f, 20.0f), support::place(1, MinionKind::Melee, 300.0f, -20.0f)});
    REQUIRE(difference(mirrored(damaged.state()), damaged.state()) == "");
    support::step_with(damaged, {support::damage(0, 1, 1)});
    CHECK(difference(mirrored(damaged.state()), damaged.state()) != "");
}

TEST_CASE("the comparison treats +0 and -0 as equal and sees every other difference") {
    Game game(support::standard_rules());
    support::step_with(game, {support::place(0, MinionKind::Melee, -300.0f, 0.0f), support::place(1, MinionKind::Melee, 300.0f, 0.0f)});
    State other = game.state();
    other.minions[0][0].pos.y = -0.0f;
    CHECK(difference(game.state(), other) == "");
    other.minions[0][0].retarget_at += 1;
    CHECK(difference(game.state(), other) == "minion slot 0 of team 0");
    other = game.state();
    other.towers[1][INNER_TOWER].attack_ready_at += 1;
    CHECK(difference(game.state(), other) == "tower 1 of team 1");
    other = game.state();
    other.spawner.wave_melee += 1;
    CHECK(difference(game.state(), other) != "");
}

TEST_CASE("mirroring the commands of a game mirrors the game") {
    Game game(support::standard_rules());
    Game twin(support::standard_rules());
    support::Rng rng(22);
    for (int t = 0; t < 12'000; ++t) {
        const std::vector<Command> commands = support::scene_commands(rng, game.state());
        std::vector<Command> flipped;
        for (const Command& c : commands) {
            flipped.push_back(support::mirrored_command(c));
        }
        REQUIRE(game.step(commands) == StepResult::Advanced);
        REQUIRE(twin.step(flipped) == StepResult::Advanced);
        CAPTURE(game.state().tick);
        REQUIRE(difference(mirrored(game.state()), twin.state()) == "");
    }
    CHECK(difference(game.state(), twin.state()) != "");
}
