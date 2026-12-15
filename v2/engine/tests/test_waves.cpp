// The spawn schedule and the stats a minion spawns with, against the standard ruleset.
#include <array>
#include <vector>

#include <doctest/doctest.h>

#include "support.hpp"
#include "view.hpp"

using namespace lanesim;

namespace {

struct Spawn {
    std::uint32_t tick;  // the minion first exists in the state at this tick
    MinionKind kind;
    std::int32_t hp;
    float x;
};

// Runs the standard game for `ticks` and lists every team-0 minion in spawn order.
std::vector<Spawn> spawns_of_team_a(std::uint32_t ticks) {
    Game game(support::standard_rules());
    std::vector<Spawn> spawns;
    while (game.state().tick < ticks) {
        const std::uint32_t before = game.state().next_serial[0];
        REQUIRE(game.step() == StepResult::Advanced);
        for (std::uint32_t serial = before; serial < game.state().next_serial[0]; ++serial) {
            const Minion* m = support::minion(game.state(), 0, serial);
            REQUIRE(m != nullptr);
            spawns.push_back({game.state().tick, m->kind, m->hp, m->pos.x});
        }
    }
    return spawns;
}

// The tick at which a minion due at `ms` milliseconds exists: the step that starts at the
// first whole tick at or after the due time, plus one.
std::uint32_t tick_after_due(std::uint64_t ms) { return static_cast<std::uint32_t>((ms * 30 + 999) / 1000) + 1; }

struct Wave {
    std::uint32_t first_tick;
    std::vector<MinionKind> kinds;
};

// A new wave begins wherever the gap to the previous minion is over 5 s.
std::vector<Wave> waves_of(const std::vector<Spawn>& spawns) {
    std::vector<Wave> waves;
    for (std::size_t i = 0; i < spawns.size(); ++i) {
        if (i == 0 || spawns[i].tick - spawns[i - 1].tick > 150) {
            waves.push_back({spawns[i].tick, {}});
        }
        waves.back().kinds.push_back(spawns[i].kind);
    }
    return waves;
}

constexpr MinionKind M = MinionKind::Melee;
constexpr MinionKind C = MinionKind::Caster;
constexpr MinionKind S = MinionKind::Siege;

}  // namespace

TEST_CASE("the first wave is three melee and three casters, 0.8 s apart from 0:30, at the spawn point") {
    const std::vector<Spawn> spawns = spawns_of_team_a(1100);
    REQUIRE(spawns.size() == 6);
    for (std::size_t j = 0; j < 6; ++j) {
        // 0.8 s is 24 ticks: ticks 901, 925, 949, 973, 997, 1021.
        CHECK(spawns[j].tick == 901 + 24 * j);
        CHECK(spawns[j].tick == tick_after_due(30'000 + 800 * j));
        CHECK(spawns[j].kind == (j < 3 ? M : C));
        // A minion walks in the step it appears in: 7632 - 350 / 30.
        CHECK(spawns[j].x == doctest::Approx(-7632.0 + 350.0 / 30.0));
    }
}

TEST_CASE("the third wave carries a siege minion between the melee and the casters") {
    const std::vector<Spawn> spawns = spawns_of_team_a(3000);
    REQUIRE(spawns.size() == 6 + 6 + 7);
    const std::array<MinionKind, 7> expected{M, M, M, S, C, C, C};
    for (std::size_t j = 0; j < 7; ++j) {
        CHECK(spawns[12 + j].tick == tick_after_due(90'000 + 800 * j));
        CHECK(spawns[12 + j].kind == expected[j]);
    }
}

TEST_CASE("waves come every 30 s until 14:00 and every 25 s after, with the siege cadence and melee count of each period") {
    const std::vector<Wave> waves = waves_of(spawns_of_team_a(30 * 60 * 17));
    // Waves 1 to 28 at 0:30, 1:00, ..., 14:00. Then 14:25, 14:50, ... up to 17:00.
    REQUIRE(waves.size() == 28 + 7);
    for (std::size_t n = 0; n < waves.size(); ++n) {
        const std::uint64_t due_ms = n < 28 ? 30'000 * (n + 1) : 840'000 + 25'000 * (n - 27);
        CHECK(waves[n].first_tick == tick_after_due(due_ms));
        const std::size_t wave_number = n + 1;
        // Every third wave to 13:30 (wave 27). From 14:00 every second wave, counted from wave 27:
        // waves 29, 31, 33 and 35, each with two melee minions instead of three.
        std::vector<MinionKind> expected{M, M, M, C, C, C};
        if (wave_number <= 27 && wave_number % 3 == 0) {
            expected = {M, M, M, S, C, C, C};
        } else if (wave_number > 27 && (wave_number - 27) % 2 == 0) {
            expected = {M, M, S, C, C, C};
        }
        CAPTURE(wave_number);
        CHECK(waves[n].kinds == expected);
    }
}

TEST_CASE("a minion spawns with the stat upgrades of its wave's spawn time") {
    const std::vector<Spawn> spawns = spawns_of_team_a(30 * 60 * 9);
    const std::vector<Wave> waves = waves_of(spawns);
    const RulesetValues v = support::standard_rules().values();
    std::size_t i = 0;
    for (std::size_t n = 0; n < waves.size(); ++n) {
        // Upgrades come at 0:30 and every 90 s after, so wave n + 1, due at 30 (n + 1) s, has 1 + n / 3.
        const std::int32_t upgrades = 1 + static_cast<std::int32_t>(n) / 3;
        for (const MinionKind kind : waves[n].kinds) {
            CAPTURE(n);
            CHECK(spawns[i].hp == minion_stats(v, kind, upgrades).max_hp);
            i += 1;
        }
    }
    // By hand. Wave 1 (0:30, one upgrade): melee 430 + 35, caster 275 + 9.
    CHECK(spawns[0].hp == 46'500);
    CHECK(spawns[3].hp == 28'400);
    // Wave 3 (1:30, still one upgrade): siege 750 + 85.
    CHECK(spawns[12 + 3].hp == 83'500);
    // Wave 4 (2:00, two upgrades): melee 430 + 70.
    CHECK(spawns[19].hp == 50'000);
    // Wave 16 (8:00, six upgrades): melee 430 + 210.
    CHECK(spawns[6 * 15 + 5].hp == 64'000);
}

TEST_CASE("minion stats follow the reference growth: early and late damage steps, armor and caps") {
    const RulesetValues v = support::standard_rules().values();
    // Melee: 430 HP + 35 per upgrade. 11 AD for upgrades 0 to 5, then + 3 each.
    // Armor 0.085 * (n - 5)(n - 6) / 2 above upgrade 5.
    CHECK(minion_stats(v, M, 0).max_hp == 43'000);
    CHECK(minion_stats(v, M, 5).attack_damage == 1100);
    CHECK(minion_stats(v, M, 6).attack_damage == 1400);
    CHECK(minion_stats(v, M, 6).armor == 0);
    CHECK(minion_stats(v, M, 10).armor == 850);    // 0.085 * 5 * 4 / 2
    CHECK(minion_stats(v, M, 14).max_hp == 92'000);
    CHECK(minion_stats(v, M, 14).attack_damage == 3800);
    CHECK(minion_stats(v, M, 14).armor == 3060);   // 0.085 * 9 * 8 / 2
    CHECK(minion_stats(v, M, 255).max_hp == 155'000);
    CHECK(minion_stats(v, M, 255).attack_damage == 8000);
    CHECK(minion_stats(v, M, 255).armor == 20'000);
    // Caster: 275 HP + 9. 19.5 AD + 1.5 for five upgrades, then + 4.
    CHECK(minion_stats(v, C, 1).attack_damage == 2100);
    CHECK(minion_stats(v, C, 10).max_hp == 36'500);
    CHECK(minion_stats(v, C, 10).attack_damage == 4700);
    CHECK(minion_stats(v, C, 255).max_hp == 60'000);
    CHECK(minion_stats(v, C, 255).attack_damage == 12'500);
    // Siege: 750 HP + 85. 36 AD + 1.5 for five upgrades, then + 4.
    CHECK(minion_stats(v, S, 1).attack_damage == 3750);
    CHECK(minion_stats(v, S, 14).max_hp == 194'000);
    CHECK(minion_stats(v, S, 14).attack_damage == 7950);
    CHECK(minion_stats(v, S, 255).max_hp == 585'000);
    CHECK(minion_stats(v, S, 255).attack_damage == 12'600);
}

TEST_CASE("a placed minion has the upgrades of the time it is placed at") {
    Game game(support::rules_from(support::no_waves()));
    // 20:00 is 30 s + 13 * 90 s, the fourteenth upgrade. One tick earlier there are thirteen.
    support::run_until_tick(game, 36'000 - 1);
    support::step_with(game, {support::place(0, M, -100.0f, 0.0f)});
    support::step_with(game, {support::place(0, M, -300.0f, 0.0f)});
    CHECK(support::minion(game.state(), 0, 1)->upgrades == 13);
    CHECK(support::minion(game.state(), 0, 2)->upgrades == 14);
    CHECK(support::minion(game.state(), 0, 2)->hp == 92'000);

    MinionViews views{};
    REQUIRE(collect_minions(game.state(), game.rules().values(), views) == 2);
    CHECK(views[1].max_hp == 92'000);
    CHECK(views[1].attack_damage == 3800);
    CHECK(views[1].upgrades == 14);
}

TEST_CASE("the first melee minions of the two waves begin to fight 21.5 s after they spawn") {
    Game game(support::standard_rules());
    std::uint32_t first_windup = 0;
    std::uint32_t first_damage = 0;
    while (game.state().tick < 2000 && first_damage == 0) {
        REQUIRE(game.step() == StepResult::Advanced);
        const Minion* a = support::minion(game.state(), 0, 1);
        const Minion* b = support::minion(game.state(), 1, 1);
        if (a == nullptr || b == nullptr) {
            continue;
        }
        if (first_windup == 0 && (a->action == Action::WindingUp || b->action == Action::WindingUp)) {
            CHECK(a->action == Action::WindingUp);
            CHECK(b->action == Action::WindingUp);
            first_windup = game.state().tick;
        }
        if (a->hp < 46'500 || b->hp < 46'500) {
            // Each hit is 11 + 2% of 465 = 20.3.
            CHECK(a->hp == 46'500 - 2030);
            CHECK(b->hp == 46'500 - 2030);
            first_damage = game.state().tick;
        }
    }
    // By hand. Both spawn in the step from tick 900, 15264 apart, and close 2 * 350 / 30 = 23.33
    // per step. After 633 steps they are 494 apart and see each other (500). After 12 more they
    // are 214 apart, step to 197, inside the reach of 110 + 48 + 48 = 206, and begin to attack in
    // that step, the one from tick 1545 (51.5 s). The windup of 0.393 s ends in the step from
    // tick 1557.
    CHECK(first_windup == 1546);
    CHECK(first_damage == 1558);
}
