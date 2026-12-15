// Towers: how they pick targets, what a shot does to each minion kind, what minions do to a
// tower, and the fall of the outer tower. Team 1's outer tower stands at (1864, -321) and its
// inner tower at (3649, -348). Team 0's minions attack them in a lane with no waves.
#include <array>
#include <utility>
#include <vector>

#include <doctest/doctest.h>

#include "support.hpp"
#include "view.hpp"

using namespace lanesim;

namespace {

constexpr MinionKind M = MinionKind::Melee;
constexpr MinionKind C = MinionKind::Caster;
constexpr MinionKind S = MinionKind::Siege;
constexpr float TOWER_X = 1864.0f;
constexpr float TOWER_Y = -321.0f;
constexpr std::int32_t TOWER_HP = 900'000;

// A point `distance` from team 1's outer tower, on the side its enemies come from.
Command place_before_tower(MinionKind kind, float distance) { return support::place(0, kind, TOWER_X - distance, TOWER_Y); }

const Tower& outer_tower(const Game& game) { return game.state().towers[1][OUTER_TOWER]; }

struct HpChange {
    std::uint32_t tick;
    std::int32_t hp;  // 0 once the minion is gone
};

// Runs until team 0's minion `serial` is gone and lists every change of its HP.
std::vector<HpChange> hp_history(Game& game, std::uint32_t serial) {
    std::vector<HpChange> changes;
    std::int32_t hp = support::minion(game.state(), 0, serial)->hp;
    const std::uint32_t give_up_at = game.state().tick + 2000;
    while (hp > 0 && game.state().tick < give_up_at) {
        support::run(game, 1);
        const Minion* m = support::minion(game.state(), 0, serial);
        const std::int32_t now = m != nullptr ? m->hp : 0;
        if (now != hp) {
            changes.push_back({game.state().tick, now});
            hp = now;
        }
    }
    return changes;
}

std::vector<std::uint32_t> ticks_of(const std::vector<HpChange>& changes) {
    std::vector<std::uint32_t> out;
    for (const HpChange& c : changes) {
        out.push_back(c.tick);
    }
    return out;
}

std::vector<std::int32_t> hps_of(const std::vector<HpChange>& changes) {
    std::vector<std::int32_t> out;
    for (const HpChange& c : changes) {
        out.push_back(c.hp);
    }
    return out;
}

// Places a siege minion 430 from the outer tower and returns what its first hit took.
std::int32_t first_siege_hit_on_tower(Game& game) {
    const std::int32_t before = outer_tower(game).hp;
    const std::uint32_t serial = game.state().next_serial[0];
    support::step_with(game, {place_before_tower(S, 430.0f)});
    for (int t = 0; t < 100 && outer_tower(game).hp == before; ++t) {
        support::run(game, 1);
    }
    support::step_with(game, {support::remove(0, serial)});
    return before - outer_tower(game).hp;
}

}  // namespace

TEST_CASE("the four towers stand where the ruleset puts them, team 0's the mirror image of team 1's") {
    const Game game(support::standard_rules());
    TowerViews towers{};
    REQUIRE(collect_towers(game.state(), game.rules().values(), towers) == 4);
    const std::array<std::pair<float, float>, 4> expected{{{-1864.0f, 321.0f}, {-3649.0f, 348.0f}, {1864.0f, -321.0f}, {3649.0f, -348.0f}}};
    for (std::size_t i = 0; i < 4; ++i) {
        CHECK(towers[i].x == expected[i].first);
        CHECK(towers[i].y == expected[i].second);
        CHECK(towers[i].team == i / 2);
        CHECK(towers[i].slot == i % 2);
        CHECK(towers[i].alive == 1);
        CHECK(towers[i].hp == TOWER_HP);
        CHECK(towers[i].exposed == (i % 2 == 0 ? 1 : 0));
    }
}

TEST_CASE("a tower shot takes 45% of a melee minion's maximum HP: three shots kill, 1.2 s apart") {
    Game game(support::rules_from(support::no_waves()));
    support::step_with(game, {place_before_tower(M, 230.0f)});
    const std::vector<HpChange> changes = hp_history(game, 1);
    // 430 - 193.5 = 236.5, then 43, then dead.
    CHECK(hps_of(changes) == std::vector<std::int32_t>{23'650, 4300, 0});
    // The tower's windup of 0.167 s (5.01 ticks) ends in the step from tick 6. 230 units at
    // 40 per step is 5.75 steps: the shot lands in its 6th step, the one from tick 11. The
    // next shots follow 36 ticks apart.
    CHECK(ticks_of(changes) == std::vector<std::uint32_t>{12, 48, 84});
}

TEST_CASE("a tower shot takes 70% of a caster minion's maximum HP: two shots kill") {
    Game game(support::rules_from(support::no_waves()));
    support::step_with(game, {place_before_tower(C, 590.0f)});
    const std::vector<HpChange> changes = hp_history(game, 1);
    CHECK(hps_of(changes) == std::vector<std::int32_t>{8250, 0});
    // 590 units is 14.75 steps: launched in the step from tick 6, landing in the one from tick 20.
    CHECK(ticks_of(changes) == std::vector<std::uint32_t>{21, 57});
}

TEST_CASE("a tower shot takes 14% of a siege minion's maximum HP: eight shots kill") {
    Game game(support::rules_from(support::no_waves()));
    support::step_with(game, {place_before_tower(S, 430.0f)});
    const std::vector<HpChange> changes = hp_history(game, 1);
    CHECK(hps_of(changes) == std::vector<std::int32_t>{64'500, 54'000, 43'500, 33'000, 22'500, 12'000, 1500, 0});
    // 430 units is 10.75 steps: the first shot lands in the step from tick 16. Seven more
    // attack periods of 36 ticks follow.
    CHECK(ticks_of(changes) == std::vector<std::uint32_t>{17, 53, 89, 125, 161, 197, 233, 269});
}

TEST_CASE("the share is of maximum HP, so an upgraded siege minion still takes eight shots") {
    Game game(support::rules_from(support::no_waves()));
    support::run_until_tick(game, 36'000);
    support::step_with(game, {place_before_tower(S, 430.0f)});
    const std::vector<HpChange> changes = hp_history(game, 1);
    // Fourteen upgrades: 1940 HP, and 14% of it is 271.6.
    REQUIRE(changes.size() == 8);
    CHECK(changes[0].hp == 194'000 - 27'160);
    CHECK(changes[6].hp == 194'000 - 7 * 27'160);
}

TEST_CASE("a tower prefers siege, then melee, then caster, whatever their distance") {
    Game game(support::rules_from(support::no_waves()));
    support::step_with(game, {place_before_tower(C, 300.0f), place_before_tower(M, 400.0f), place_before_tower(S, 700.0f)});
    CHECK(outer_tower(game).target.serial == 3);
    support::step_with(game, {support::remove(0, 3)});
    CHECK(outer_tower(game).target.serial == 2);
    support::step_with(game, {support::remove(0, 2)});
    CHECK(outer_tower(game).target.serial == 1);
    support::step_with(game, {support::remove(0, 1)});
    CHECK(outer_tower(game).target.kind == RefKind::None);
}

TEST_CASE("among minions of one kind a tower takes the closest, and of two equally close the one that spawned first") {
    Game game(support::rules_from(support::no_waves()));
    support::step_with(game, {place_before_tower(C, 400.0f), place_before_tower(C, 350.0f)});
    CHECK(outer_tower(game).target.serial == 2);

    // A melee minion holds the tower's attention while two casters take their places, equally
    // far from the tower. The caster that spawned later sits in the lower slot.
    Game tie(support::rules_from(support::no_waves()));
    support::step_with(tie, {place_before_tower(M, 200.0f), support::place(0, C, TOWER_X - 300.0f, TOWER_Y + 100.0f)});
    REQUIRE(outer_tower(tie).target.serial == 1);
    support::step_with(tie, {support::remove(0, 1), support::place(0, C, TOWER_X - 300.0f, TOWER_Y - 100.0f)});
    REQUIRE(tie.state().minions[0][0].serial == 3);
    REQUIRE(tie.state().minions[0][1].serial == 2);
    CHECK(outer_tower(tie).target.serial == 2);
}

TEST_CASE("a tower keeps its target when a minion of a preferred kind arrives, until the target dies") {
    Game game(support::rules_from(support::no_waves()));
    support::step_with(game, {place_before_tower(C, 590.0f)});
    support::step_with(game, {place_before_tower(S, 430.0f)});
    // The caster dies to the second shot, which the state at tick 57 shows.
    while (game.state().tick < 57) {
        CHECK(outer_tower(game).target.serial == 1);
        support::run(game, 1);
    }
    CHECK(support::minion(game.state(), 0, 1) == nullptr);
    support::run(game, 1);
    CHECK(outer_tower(game).target.serial == 2);
}

TEST_CASE("a tower drops a target that leaves its range, and the shot it was winding up is not spent") {
    Game game(support::rules_from(support::no_waves()));
    // The melee minion stands 790 from the tower, inside its range of 750 + 48, and walks off
    // toward the enemy minion behind it. The caster stays.
    support::step_with(game, {place_before_tower(M, 790.0f), place_before_tower(C, 300.0f), support::place(1, M, TOWER_X - 1270.0f, TOWER_Y)});
    CHECK(outer_tower(game).target.serial == 1);
    CHECK(outer_tower(game).action == Action::WindingUp);
    support::run(game, 1);
    CHECK(outer_tower(game).target.serial == 2);
    std::uint32_t first_damage = 0;
    while (game.state().tick < 60 && first_damage == 0) {
        support::run(game, 1);
        if (support::minion(game.state(), 0, 2)->hp < 27'500) {
            first_damage = game.state().tick;
        }
    }
    // The new windup begins in the step from tick 1 and ends in the step from tick 7. 300 units
    // is 7.5 steps, so the shot lands in the step from tick 14. Had the cancelled windup used
    // the attack timer, the tower could not begin again before tick 36.
    CHECK(first_damage == 15);
}

TEST_CASE("minions deal 60% of their damage to a tower after its armor of 60, and siege minions 84%") {
    // Armor 60 leaves 100 / 160 of the damage, cut to a hundredth, and the share is cut again.
    // Melee: 11 -> 6.87 -> 4.12. Caster: 19.5 -> 12.18 -> 7.30. Siege: 36 -> 22.5 -> 18.9.
    const std::array<std::pair<MinionKind, float>, 3> attackers{{{M, 230.0f}, {C, 590.0f}, {S, 430.0f}}};
    const std::array<std::int32_t, 3> expected{412, 730, 1890};
    for (std::size_t i = 0; i < attackers.size(); ++i) {
        Game game(support::rules_from(support::no_waves()));
        support::step_with(game, {place_before_tower(attackers[i].first, attackers[i].second)});
        while (game.state().tick < 100 && outer_tower(game).hp == TOWER_HP) {
            support::run(game, 1);
        }
        CAPTURE(i);
        CHECK(outer_tower(game).hp == TOWER_HP - expected[i]);
    }
}

TEST_CASE("the tower's armor falls by 15 at the start of each minute from 11:00, down to none") {
    Game game(support::rules_from(support::no_waves_no_upgrades()));
    // A siege hit of 36 at 84%. Armor 60: 22.5 -> 18.9. Armor 45: 24.82 -> 20.84.
    // Armor 30: 27.69 -> 23.25. Armor 15: 31.3 -> 26.29. Armor 0: 36 -> 30.24.
    support::run_until_tick(game, 30 * (10 * 60 + 30));
    CHECK(first_siege_hit_on_tower(game) == 1890);
    support::run_until_tick(game, 30 * (11 * 60 + 30));
    CHECK(first_siege_hit_on_tower(game) == 2084);
    support::run_until_tick(game, 30 * (12 * 60 + 30));
    CHECK(first_siege_hit_on_tower(game) == 2325);
    support::run_until_tick(game, 30 * (13 * 60 + 30));
    CHECK(first_siege_hit_on_tower(game) == 2629);
    support::run_until_tick(game, 30 * (14 * 60 + 30));
    CHECK(first_siege_hit_on_tower(game) == 3024);
    support::run_until_tick(game, 30 * (20 * 60));
    CHECK(first_siege_hit_on_tower(game) == 3024);
}

TEST_CASE("a hit that lands in the last tick before 11:00 meets the full armor, and one tick later the reduced armor") {
    Game game(support::rules_from(support::no_waves_no_upgrades()));
    // A siege minion placed in the step from tick T launches in the step from T + 9, and its
    // missile needs 11 steps for 430 units: it lands in the step from T + 19. 11:00 is tick 19800.
    support::run_until_tick(game, 19'780);
    support::step_with(game, {place_before_tower(S, 430.0f)});
    support::step_with(game, {support::place(0, S, TOWER_X - 344.0f, TOWER_Y + 258.0f)});
    support::run_until_tick(game, 19'799);
    CHECK(outer_tower(game).hp == TOWER_HP);
    support::run(game, 1);
    CHECK(outer_tower(game).hp == TOWER_HP - 1890);
    support::run(game, 1);
    CHECK(outer_tower(game).hp == TOWER_HP - 1890 - 2084);
}

TEST_CASE("the outer tower falls at 0 HP, only then can the inner tower be attacked, and the inner tower never loses HP") {
    RulesetValues v = support::no_waves_no_upgrades();
    v.tower_outer_hp = 2 * 1890;
    Game game(support::rules_from(v));
    const auto& towers = game.state().towers[1];

    // A siege minion attacks the outer tower. A melee minion walks past the inner tower.
    support::step_with(game, {place_before_tower(S, 430.0f), support::place(0, M, 3649.0f - 300.0f, -348.0f)});
    std::vector<std::int32_t> outer_hp{towers[OUTER_TOWER].hp};
    while (towers[OUTER_TOWER].alive == 1 && game.state().tick < 200) {
        const Minion* passer = support::minion(game.state(), 0, 2);
        REQUIRE(passer != nullptr);
        CHECK(passer->target.kind == RefKind::None);
        support::run(game, 1);
        if (towers[OUTER_TOWER].hp != outer_hp.back()) {
            outer_hp.push_back(towers[OUTER_TOWER].hp);
        }
    }
    // Two hits of 18.9 bring 37.8 HP to exactly 0. They land in the steps from ticks 19 and 49.
    CHECK(outer_hp == std::vector<std::int32_t>{3780, 1890, 0});
    CHECK(game.state().tick == 50);
    CHECK(state_error(game.state(), game.rules()) == "");

    TowerViews views{};
    collect_towers(game.state(), game.rules().values(), views);
    CHECK(views[2].alive == 0);
    CHECK(views[2].exposed == 0);
    CHECK(views[3].exposed == 1);

    // Now a siege minion beside the inner tower attacks it, and its hits do nothing.
    const std::uint32_t attacker = game.state().next_serial[0];
    support::step_with(game, {support::place(0, S, 3649.0f - 430.0f, -348.0f)});
    CHECK(support::minion(game.state(), 0, attacker)->target.kind == RefKind::Tower);
    CHECK(support::minion(game.state(), 0, attacker)->target.slot == INNER_TOWER);
    std::size_t missiles_seen = 0;
    for (int t = 0; t < 150; ++t) {
        support::run(game, 1);
        missiles_seen += support::living_projectiles(game.state(), 0);
        CHECK(towers[INNER_TOWER].hp == 3780);
        CHECK(towers[INNER_TOWER].alive == 1);
    }
    CHECK(missiles_seen > 20);
    CHECK(game.state().towers[0][OUTER_TOWER].hp == 3780);
    CHECK(state_error(game.state(), game.rules()) == "");
}

TEST_CASE("a missile on its way to the outer tower disappears when the tower falls") {
    RulesetValues v = support::no_waves_no_upgrades();
    v.tower_outer_hp = 1890;
    Game game(support::rules_from(v));
    // Two siege minions, the second one tick behind the first: its missile is in flight when
    // the first one's lands and fells the tower.
    support::step_with(game, {place_before_tower(S, 430.0f)});
    support::step_with(game, {support::place(0, S, TOWER_X - 344.0f, TOWER_Y + 258.0f)});
    support::run_until_tick(game, 19);
    CHECK(support::living_projectiles(game.state(), 0) == 2);
    support::run(game, 1);
    CHECK(game.state().towers[1][OUTER_TOWER].alive == 0);
    CHECK(support::living_projectiles(game.state(), 0) == 1);
    support::run(game, 1);
    CHECK(support::living_projectiles(game.state(), 0) == 0);
    CHECK(state_error(game.state(), game.rules()) == "");
}

TEST_CASE("the largest damage a ruleset allows, landing on a tower three times in one tick, fells it and does not wrap around") {
    // A million attack damage at ten times the share against no armor is ten million a hit,
    // a billion hundredths. Three hits are more than 32 bits hold. The tower has 5 million HP.
    RulesetValues v = support::no_waves_no_upgrades();
    v.melee_ad = v.melee_ad_max = 100'000'000;
    v.melee_tower_damage_share = 100'000;
    v.tower_armor = 0;
    v.tower_outer_hp = 500'000'000;
    v.minion_separation_speed = 0;
    Game game(support::rules_from(v));
    support::step_with(game, {place_before_tower(M, 230.0f), place_before_tower(M, 230.0f), place_before_tower(M, 230.0f)});
    support::run_until_tick(game, 12);
    REQUIRE(outer_tower(game).hp == 500'000'000);
    support::run(game, 1);
    CHECK(outer_tower(game).alive == 0);
    CHECK(state_error(game.state(), game.rules()) == "");
}

TEST_CASE("last-hit grace does not apply when a tower shot lands in the same tick as the minion's hit") {
    Game game(support::rules_from(support::no_waves()));
    // The minion stands 260 from the tower and fights an enemy minion, so it does not move.
    // The tower's shot leaves in the step from tick 6 and needs 6.5 steps: it lands in the
    // step from tick 12, the step in which the enemy's first hit lands too.
    support::step_with(game, {place_before_tower(M, 260.0f), support::place(1, M, TOWER_X - 460.0f, TOWER_Y)});
    support::step_with(game, {support::damage(0, 1, 43'000 - 150)});
    support::run_until_tick(game, 12);
    REQUIRE(support::minion(game.state(), 0, 1) != nullptr);
    CHECK(support::living_projectiles(game.state(), 1) == 1);
    support::run(game, 1);
    CHECK(support::minion(game.state(), 0, 1) == nullptr);
}
