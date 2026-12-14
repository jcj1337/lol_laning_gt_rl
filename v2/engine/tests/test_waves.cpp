// Spawn timing and marching, against the reference schedule in docs/v2/reference_mechanics.md.
#include <cmath>
#include <map>

#include <doctest/doctest.h>

#include "support.hpp"

using namespace lanesim;

namespace {

struct Spawn {
    std::uint32_t tick;  // the minion first exists in the state at this tick
    MinionKind kind;
};

// Runs the standard game for `ticks` and lists every team-0 minion in spawn order.
std::vector<Spawn> spawns_of_team_a(std::uint32_t ticks) {
    Game game(support::standard_rules());
    std::vector<Spawn> spawns;
    while (game.state().tick < ticks) {
        const std::uint32_t before = game.state().next_serial[0];
        game.step();
        for (const Minion& m : game.state().minions[0]) {
            if (m.alive == 1 && m.serial >= before) {
                spawns.push_back({game.state().tick, m.kind});
            }
        }
    }
    return spawns;
}

// The tick at which a minion due at `ms` milliseconds exists: the step that starts at the
// first whole tick at or after the due time, plus one.
std::uint32_t tick_after_due(std::uint64_t ms) { return static_cast<std::uint32_t>((ms * 30 + 999) / 1000) + 1; }

}  // namespace

TEST_CASE("the first wave is three melee and three casters, 0.792 s apart from 0:30") {
    const std::vector<Spawn> spawns = spawns_of_team_a(1100);
    REQUIRE(spawns.size() == 6);
    for (std::size_t j = 0; j < 6; ++j) {
        CHECK(spawns[j].tick == tick_after_due(30'000 + 792 * j));
        CHECK(spawns[j].kind == (j < 3 ? MinionKind::Melee : MinionKind::Caster));
    }
}

TEST_CASE("the third wave carries a siege minion between the melee and the casters") {
    const std::vector<Spawn> spawns = spawns_of_team_a(3000);
    REQUIRE(spawns.size() == 6 + 6 + 7);
    const std::array<MinionKind, 7> expected{MinionKind::Melee, MinionKind::Melee,  MinionKind::Melee, MinionKind::Siege,
                                             MinionKind::Caster, MinionKind::Caster, MinionKind::Caster};
    for (std::size_t j = 0; j < 7; ++j) {
        CHECK(spawns[12 + j].tick == tick_after_due(90'000 + 792 * j));
        CHECK(spawns[12 + j].kind == expected[j]);
    }
}

TEST_CASE("waves come every 30 s until 14:00 and every 25 s after, with the siege cadence of each period") {
    const std::vector<Spawn> spawns = spawns_of_team_a(30 * 60 * 17);
    // Group by wave: a new wave begins wherever the gap to the previous minion is over 5 s.
    std::vector<std::uint32_t> wave_start_ticks;
    std::vector<bool> wave_has_siege;
    for (std::size_t i = 0; i < spawns.size(); ++i) {
        if (i == 0 || spawns[i].tick - spawns[i - 1].tick > 150) {
            wave_start_ticks.push_back(spawns[i].tick);
            wave_has_siege.push_back(false);
        }
        if (spawns[i].kind == MinionKind::Siege) {
            wave_has_siege.back() = true;
        }
    }
    // Waves 1 to 28 at 0:30, 1:00, ..., 14:00. Then 14:25, 14:50, ... up to 17:00.
    REQUIRE(wave_start_ticks.size() == 28 + 7);
    for (std::size_t n = 0; n < wave_start_ticks.size(); ++n) {
        const std::uint64_t due_ms = n < 28 ? 30'000 * (n + 1) : 840'000 + 25'000 * (n - 27);
        CHECK(wave_start_ticks[n] == tick_after_due(due_ms));
        const std::size_t wave_number = n + 1;
        // Every third wave to 13:30 (wave 27). After 14:00 every second wave, counted from wave 27.
        const bool siege_expected = wave_number <= 27 ? wave_number % 3 == 0 : (wave_number - 27) % 2 == 0;
        CHECK(wave_has_siege[n] == siege_expected);
    }
}

TEST_CASE("the first minions of both teams reach the midpoint 24 s after they spawn") {
    Game game(support::standard_rules());
    std::uint32_t crossed_a = 0;
    std::uint32_t crossed_b = 0;
    while (game.state().tick < 2000 && (crossed_a == 0 || crossed_b == 0)) {
        game.step();
        for (const Minion& m : game.state().minions[0]) {
            if (m.alive == 1 && m.serial == 1 && m.pos.x >= 0.0f && crossed_a == 0) {
                crossed_a = game.state().tick;
            }
        }
        for (const Minion& m : game.state().minions[1]) {
            if (m.alive == 1 && m.serial == 1 && m.pos.x <= 0.0f && crossed_b == 0) {
                crossed_b = game.state().tick;
            }
        }
    }
    // Spawned in the step from tick 900, then 8400 / (350 / 30) = 720 steps: tick 1620, which
    // is 0:54. One tick of slack for the rounding of 720 float additions.
    CHECK(crossed_a == crossed_b);
    CHECK(crossed_a >= 1620);
    CHECK(crossed_a <= 1621);
}

TEST_CASE("minions keep their y, walk 350 units per second, and leave the lane at the far spawn") {
    Game game(support::standard_rules());
    const Command placed = support::place(0, MinionKind::Caster, 8000.0f, -123.5f);
    game.step(std::span(&placed, 1));
    const Minion& m = game.state().minions[0][0];
    REQUIRE(m.alive == 1);
    CHECK(m.pos.y == -123.5f);
    CHECK(m.pos.x == doctest::Approx(8000.0 + 350.0 / 30.0));
    for (int t = 0; t < 29; ++t) {
        game.step();
    }
    CHECK(m.pos.x == doctest::Approx(8350.0).epsilon(1e-6));
    CHECK(m.pos.y == -123.5f);
    // 400 units to go at 350 per second: gone during the 35th step.
    for (int t = 0; t < 4; ++t) {
        game.step();
    }
    CHECK(m.alive == 1);
    game.step();
    CHECK(m.alive == 0);
    CHECK(state_error(game.state(), game.rules()) == "");
}

TEST_CASE("a serial is never reused, so a stale reference to a reused slot is detectable") {
    Game game(support::standard_rules());
    const Command near_the_end = support::place(0, MinionKind::Melee, 8399.0f, 0.0f);
    game.step(std::span(&near_the_end, 1));
    CHECK(game.state().minions[0][0].alive == 0);
    game.step(std::span(&near_the_end, 1));
    CHECK(game.state().minions[0][0].alive == 0);
    const Command stays = support::place(0, MinionKind::Melee, 0.0f, 0.0f);
    game.step(std::span(&stays, 1));
    // The same slot, used for the third time, holds serial 3.
    CHECK(game.state().minions[0][0].alive == 1);
    CHECK(game.state().minions[0][0].serial == 3);
}
