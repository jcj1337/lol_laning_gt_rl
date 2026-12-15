// Attacks between minions: timing, missiles, damage, the last-hit grace and death.
// Every scene is built by hand in a lane with no waves, far from the towers.
#include <array>
#include <vector>

#include <doctest/doctest.h>

#include "support.hpp"
#include "view.hpp"

using namespace lanesim;

namespace {

constexpr MinionKind M = MinionKind::Melee;
constexpr MinionKind C = MinionKind::Caster;
constexpr MinionKind S = MinionKind::Siege;
constexpr std::array<MinionKind, 3> KINDS{M, C, S};

// True when the minion released an attack (a hit or a launch) in the step between two
// states. A windup that was cancelled also ends, and it gives the attack timer back.
bool released_attack(const Minion& before, const Minion& after) {
    return before.action == Action::WindingUp && after.action == Action::Free && after.attack_ready_at == before.attack_ready_at;
}

std::uint32_t ceil_ticks(std::uint64_t subticks) { return static_cast<std::uint32_t>((subticks + 999) / 1000); }

// One attacker of team 0 and one target of team 1, 150 apart, inside every attack range.
// Returns the HP the target lost to the first hit.
std::int32_t first_hit(Game& game, MinionKind attacker, MinionKind target) {
    const std::uint32_t attacker_serial = game.state().next_serial[0];
    const std::uint32_t target_serial = game.state().next_serial[1];
    support::step_with(game, {support::place(0, attacker, -75.0f, 0.0f), support::place(1, target, 75.0f, 0.0f)});
    const std::int32_t full = support::minion(game.state(), 1, target_serial)->hp;
    for (int t = 0; t < 200; ++t) {
        support::run(game, 1);
        const std::int32_t hp = support::minion(game.state(), 1, target_serial)->hp;
        if (hp < full) {
            support::step_with(game, {support::remove(0, attacker_serial), support::remove(1, target_serial)});
            return full - hp;
        }
    }
    return 0;
}

}  // namespace

TEST_CASE("each kind attacks at its attack period and releases after its windup, exactly, over 200 attacks") {
    const Ruleset rules = support::rules_from(support::durable_minions());
    for (const MinionKind kind : KINDS) {
        CAPTURE(static_cast<int>(kind));
        const MinionKindValues k = kind_values(rules.values(), kind);
        Game game(rules);
        support::step_with(game, {support::place(0, kind, -100.0f, 0.0f), support::place(1, M, 100.0f, 0.0f)});

        std::vector<std::uint32_t> release_steps;
        while (release_steps.size() < 200) {
            REQUIRE(game.state().tick < 12'000);
            const Minion before = *support::minion(game.state(), 0, 1);
            const std::uint32_t step = game.state().tick;
            support::run(game, 1);
            if (released_attack(before, *support::minion(game.state(), 0, 1))) {
                release_steps.push_back(step);
            }
        }
        // The first attack begins in the step from tick 0. Attack n begins n periods later, to
        // the thousandth of a tick, and is released in the first step at or after its windup's
        // end. Melee: 0.8 s and 0.393 s give steps 12, 36, 60. Caster: 1.499 s and 0.47 s give
        // 15, 60, 105. Siege: 1.0 s and 0.3 s give 9, 39, 69.
        const std::uint64_t period = static_cast<std::uint64_t>(k.attack_period_ms) * 30;
        const std::uint64_t windup = static_cast<std::uint64_t>(k.attack_windup_ms) * 30;
        for (std::size_t n = 0; n < release_steps.size(); ++n) {
            CAPTURE(n);
            REQUIRE(release_steps[n] == ceil_ticks(n * period + windup));
        }
        const std::array<std::array<std::uint32_t, 3>, 3> by_hand{{{12, 36, 60}, {15, 60, 105}, {9, 39, 69}}};
        const auto& expected = by_hand[static_cast<std::size_t>(kind)];
        CHECK(release_steps[0] == expected[0]);
        CHECK(release_steps[1] == expected[1]);
        CHECK(release_steps[2] == expected[2]);
        // 199 periods between the first release and the last, within one tick.
        const std::int64_t taken = (std::int64_t{release_steps[199]} - release_steps[0]) * 1000;
        CHECK(taken > static_cast<std::int64_t>(199 * period) - 1000);
        CHECK(taken < static_cast<std::int64_t>(199 * period) + 1000);

        // Every release did its damage: one point each, once the missiles in flight have landed.
        support::step_with(game, {support::remove(0, 1)});
        support::run(game, 60);
        CHECK(support::minion(game.state(), 1, 1)->hp == 100'000'000 - 100 * 200);
    }
}

TEST_CASE("a melee hit lands when its windup ends, and a second hit one attack period later") {
    Game game(support::rules_from(support::no_waves()));
    support::step_with(game, {support::place(0, M, -100.0f, 0.0f), support::place(1, M, 100.0f, 0.0f)});
    std::vector<std::uint32_t> ticks_with_damage;
    std::int32_t hp = 43'000;
    while (game.state().tick < 40) {
        support::run(game, 1);
        const std::int32_t now = support::minion(game.state(), 1, 1)->hp;
        if (now < hp) {
            ticks_with_damage.push_back(game.state().tick);
            hp = now;
        }
    }
    // The windup of 0.393 s is 11.79 ticks: the hit is in the step from tick 12, and the state
    // at tick 13 shows it. The next one is 0.8 s, 24 ticks, later.
    CHECK(ticks_with_damage == std::vector<std::uint32_t>{13, 37});
}

TEST_CASE("one hit of each kind on each kind: attack damage plus a share of the target's current HP") {
    Game game(support::rules_from(support::no_waves()));
    // Base stats. Attack damage 11, 19.5, 36. Bonus 2%, 3.5%, 5% of the target's 430, 275, 750.
    CHECK(first_hit(game, M, M) == 1100 + 860);
    CHECK(first_hit(game, M, C) == 1100 + 550);
    CHECK(first_hit(game, M, S) == 1100 + 1500);
    CHECK(first_hit(game, C, M) == 1950 + 1505);
    CHECK(first_hit(game, C, C) == 1950 + 962);  // 3.5% of 275 is 9.625, cut to 9.62
    CHECK(first_hit(game, C, S) == 1950 + 2625);
    CHECK(first_hit(game, S, M) == 3600 + 2150);
    CHECK(first_hit(game, S, C) == 3600 + 1375);
    CHECK(first_hit(game, S, S) == 3600 + 3750);
}

TEST_CASE("the bonus is a share of current HP, so a second hit on the same minion does less") {
    Game game(support::rules_from(support::no_waves()));
    support::step_with(game, {support::place(0, S, -75.0f, 0.0f), support::place(1, M, 75.0f, 0.0f)});
    std::vector<std::int32_t> hp_values{43'000};
    while (hp_values.size() < 3) {
        REQUIRE(game.state().tick < 200);
        support::run(game, 1);
        const std::int32_t hp = support::minion(game.state(), 1, 1)->hp;
        if (hp != hp_values.back()) {
            hp_values.push_back(hp);
        }
    }
    // 430 - (36 + 5% of 430) = 372.5. Then 372.5 - (36 + 5% of 372.5 = 18.625, cut to 18.62) = 317.88.
    CHECK(hp_values == std::vector<std::int32_t>{43'000, 37'250, 31'788});
}

TEST_CASE("at 20:00 a melee minion's armor reduces the attack damage it takes, and not the bonus") {
    Game game(support::rules_from(support::no_waves()));
    support::run_until_tick(game, 36'000);
    // Fourteen upgrades. Melee: 920 HP, 38 AD, armor 3.06. Caster 63 AD. Siege 79.5 AD.
    // Damage after armor is AD * 100 / 103.06, cut to a hundredth: 36.87, 61.12, 77.13.
    CHECK(first_hit(game, M, M) == 3687 + 1840);   // + 2% of 920
    CHECK(first_hit(game, C, M) == 6112 + 3220);   // + 3.5% of 920
    CHECK(first_hit(game, S, M) == 7713 + 4600);   // + 5% of 920
    // Casters have no armor: 38 + 2% of 401.
    CHECK(first_hit(game, M, C) == 3800 + 802);
}

TEST_CASE("a caster missile flies at 650 units per second") {
    Game game(support::rules_from(support::no_waves()));
    // The target fights a melee minion beside it, so it stands still, 600 from the caster.
    support::step_with(game, {support::place(1, M, 300.0f, 0.0f), support::place(0, M, 150.0f, 0.0f)});
    support::step_with(game, {support::place(0, C, -300.0f, 0.0f)});
    std::vector<std::uint32_t> ticks_in_flight;
    while (game.state().tick < 50) {
        support::run(game, 1);
        if (support::living_projectiles(game.state(), 0) > 0) {
            ticks_in_flight.push_back(game.state().tick);
        }
    }
    // Placed in the step from tick 1, so the windup of 0.47 s (14.1 ticks) ends in the step
    // from tick 16, which launches the missile and moves it once. 600 units at 650 / 30 per
    // step is 27.7 steps: it lands in its 28th step, the one from tick 43. Exact time 0.923 s.
    REQUIRE(ticks_in_flight.size() == 27);
    CHECK(ticks_in_flight.front() == 17);
    CHECK(ticks_in_flight.back() == 43);
}

TEST_CASE("a siege missile flies at 1200 units per second") {
    Game game(support::rules_from(support::no_waves()));
    support::step_with(game, {support::place(1, M, 200.0f, 0.0f), support::place(0, M, 50.0f, 0.0f)});
    support::step_with(game, {support::place(0, S, -190.0f, 0.0f)});
    std::vector<std::uint32_t> ticks_in_flight;
    std::vector<std::uint32_t> ticks_with_siege_damage;
    std::int32_t hp = 43'000;
    while (game.state().tick < 25) {
        support::run(game, 1);
        if (support::living_projectiles(game.state(), 0) > 0) {
            ticks_in_flight.push_back(game.state().tick);
        }
        const std::int32_t now = support::minion(game.state(), 1, 1)->hp;
        // A melee hit takes under 20 HP and the siege hit over 50.
        if (hp - now > 4000) {
            ticks_with_siege_damage.push_back(game.state().tick);
        }
        hp = now;
    }
    // The windup of 0.3 s ends in the step from tick 10. 390 units at 40 per step is 9.75
    // steps: it lands in its 10th step, the one from tick 19. Exact time 0.325 s.
    REQUIRE(ticks_in_flight.size() == 9);
    CHECK(ticks_in_flight.front() == 11);
    CHECK(ticks_in_flight.back() == 19);
    CHECK(ticks_with_siege_damage == std::vector<std::uint32_t>{20});
}

TEST_CASE("a missile disappears when its target dies before it lands") {
    Game game(support::rules_from(support::no_waves()));
    support::step_with(game, {support::place(1, M, 300.0f, 0.0f), support::place(0, M, 150.0f, 0.0f)});
    support::step_with(game, {support::place(0, C, -300.0f, 0.0f)});
    support::run_until_tick(game, 25);
    REQUIRE(support::living_projectiles(game.state(), 0) == 1);
    support::step_with(game, {support::remove(1, 1)});
    CHECK(support::living_projectiles(game.state(), 0) == 0);
    CHECK(state_error(game.state(), game.rules()) == "");
    ProjectileViews views{};
    CHECK(collect_projectiles(game.state(), views) == 0);
}

TEST_CASE("a windup whose target dies is cancelled, and the attack it would have been is still available") {
    Game game(support::rules_from(support::no_waves()));
    support::step_with(game, {support::place(0, M, -100.0f, 0.0f), support::place(1, M, 100.0f, 0.0f)});
    support::run_until_tick(game, 5);
    REQUIRE(support::minion(game.state(), 0, 1)->action == Action::WindingUp);
    // In the step from tick 5 the target is replaced by a fresh minion on the same spot.
    support::step_with(game, {support::remove(1, 1), support::place(1, M, 100.0f, 0.0f)});
    std::uint32_t first_damage = 0;
    while (game.state().tick < 60 && first_damage == 0) {
        support::run(game, 1);
        if (support::minion(game.state(), 1, 2)->hp < 43'000) {
            first_damage = game.state().tick;
        }
    }
    // The hit that was due in the step from tick 12 never lands. A new attack begins at once,
    // in the step from tick 5, and lands 11.79 ticks later, in the step from tick 17. Had the
    // cancelled attack used up the attack timer, the next one could not begin before tick 24.
    CHECK(first_damage == 18);
    CHECK(support::minion(game.state(), 1, 2)->hp == 43'000 - 1960);
}

TEST_CASE("two minions that land lethal hits in the same tick both die") {
    Game game(support::rules_from(support::no_waves()));
    support::step_with(game, {support::place(0, M, -100.0f, 0.0f), support::place(1, M, 100.0f, 0.0f)});
    support::step_with(game, {support::damage(0, 1, 41'500), support::damage(1, 1, 41'500)});
    // Both have 15 HP. The first hits, in the step from tick 12, take 11 + 2% of 15 = 11.3 and
    // leave 3.7. The second, in the step from tick 36, are lethal for both.
    support::run_until_tick(game, 13);
    CHECK(support::minion(game.state(), 0, 1)->hp == 370);
    CHECK(support::minion(game.state(), 1, 1)->hp == 370);
    support::run_until_tick(game, 36);
    CHECK(support::living_minions(game.state(), 0) == 1);
    CHECK(support::living_minions(game.state(), 1) == 1);
    support::run(game, 1);
    CHECK(support::living_minions(game.state(), 0) == 0);
    CHECK(support::living_minions(game.state(), 1) == 0);
    CHECK(state_error(game.state(), game.rules()) == "");
}

TEST_CASE("last-hit grace: a minion under 0.35% of its HP that a minion would kill stays at the lowest HP for 35 ms") {
    Game game(support::rules_from(support::no_waves()));
    support::step_with(game, {support::place(0, M, -100.0f, 0.0f), support::place(1, M, 100.0f, 0.0f)});
    // 0.35% of 430 HP is 1.505 HP. The target is left with 1.50.
    support::step_with(game, {support::damage(1, 1, 43'000 - 150)});
    support::run_until_tick(game, 12);
    CHECK(support::minion(game.state(), 1, 1)->hp == 150);
    // The hit in the step from tick 12 would kill. The minion is kept at one hundredth of a hit
    // point until 12 ticks + 35 ms = 13.05 ticks, so it is removed in the step from tick 14.
    support::run(game, 1);
    REQUIRE(support::minion(game.state(), 1, 1) != nullptr);
    CHECK(support::minion(game.state(), 1, 1)->hp == 1);
    MinionViews views{};
    REQUIRE(collect_minions(game.state(), game.rules().values(), views) == 2);
    CHECK(views[0].doomed == 0);
    CHECK(views[1].doomed == 1);
    support::run(game, 1);
    CHECK(support::minion(game.state(), 1, 1) != nullptr);
    support::run(game, 1);
    CHECK(support::minion(game.state(), 1, 1) == nullptr);
    CHECK(state_error(game.state(), game.rules()) == "");
}

TEST_CASE("last-hit grace does not apply at 0.35% of HP or above") {
    Game game(support::rules_from(support::no_waves()));
    support::step_with(game, {support::place(0, M, -100.0f, 0.0f), support::place(1, M, 100.0f, 0.0f)});
    support::step_with(game, {support::damage(1, 1, 43'000 - 151)});
    support::run_until_tick(game, 12);
    REQUIRE(support::minion(game.state(), 1, 1) != nullptr);
    support::run(game, 1);
    CHECK(support::minion(game.state(), 1, 1) == nullptr);
}

TEST_CASE("last-hit grace does not apply to a hit above the damage limit") {
    // The hit on a minion with 1 HP is 11 + 2% of 1 = 11.02.
    for (const std::int32_t limit : {1102, 1101}) {
        RulesetValues v = support::no_waves();
        v.minion_grace_max_damage = limit;
        Game game(support::rules_from(v));
        support::step_with(game, {support::place(0, M, -100.0f, 0.0f), support::place(1, M, 100.0f, 0.0f)});
        support::step_with(game, {support::damage(1, 1, 43'000 - 100)});
        support::run_until_tick(game, 13);
        CAPTURE(limit);
        CHECK((support::minion(game.state(), 1, 1) != nullptr) == (limit == 1102));
    }
}

TEST_CASE("a second lethal hit during the grace time kills at once") {
    Game game(support::rules_from(support::no_waves()));
    support::step_with(game, {support::place(0, M, -100.0f, 0.0f), support::place(1, M, 100.0f, 0.0f)});
    // The second attacker begins one tick later, so its hit lands in the step from tick 13.
    support::step_with(game, {support::place(0, M, 100.0f, 200.0f), support::damage(1, 1, 43'000 - 100)});
    support::run_until_tick(game, 13);
    REQUIRE(support::minion(game.state(), 1, 1) != nullptr);
    CHECK(support::minion(game.state(), 1, 1)->hp == 1);
    support::run(game, 1);
    CHECK(support::minion(game.state(), 1, 1) == nullptr);
}

TEST_CASE("the largest damage a ruleset allows, landing twelve times in one tick, kills and does not wrap around") {
    // Attack damage of a million, and a bonus of the whole of the target's million hit points:
    // two million a hit. Twelve hits are 24 million, 2.4 billion hundredths, more than 32 bits hold.
    RulesetValues v = support::no_waves_no_upgrades();
    v.melee_ad = v.melee_ad_max = 100'000'000;
    v.melee_minion_bonus_share = 10'000;
    v.siege_hp = v.siege_hp_max = 100'000'000;
    v.minion_separation_speed = 0;
    Game game(support::rules_from(v));
    std::vector<Command> commands{support::place(1, S, 100.0f, 0.0f)};
    for (int i = 0; i < 12; ++i) {
        commands.push_back(support::place(0, M, -100.0f, 0.0f));
    }
    REQUIRE(game.step(commands) == StepResult::Advanced);
    support::run_until_tick(game, 12);
    REQUIRE(support::minion(game.state(), 1, 1)->hp == 100'000'000);
    support::run(game, 1);
    CHECK(support::minion(game.state(), 1, 1) == nullptr);
    CHECK(state_error(game.state(), game.rules()) == "");
}
