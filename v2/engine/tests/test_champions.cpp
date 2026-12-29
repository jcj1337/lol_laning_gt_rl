// Champions: orders, attack timing and cancelling, last hits and kill credit, experience,
// what minions and towers do to a champion, death, recall and the fountain.
//
// The numbers come from the standard ruleset: a level-1 champion has 583 HP, 54 attack
// damage, armor 25, an attack every 1 / 0.658 s with a windup of 18.75% of it, a range of
// 550 between edges, a missile at 1800 per second and a walking speed of 330 per second.
#include <cstring>
#include <vector>

#include <doctest/doctest.h>

#include "support.hpp"

using namespace lanesim;

namespace {

constexpr MinionKind M = MinionKind::Melee;
constexpr MinionKind C = MinionKind::Caster;
constexpr MinionKind S = MinionKind::Siege;

// No waves, no upgrades, no regeneration, and minions that hardly move, so that a scene
// keeps its distances and a test can count hit points exactly.
RulesetValues quiet() {
    RulesetValues v = support::no_waves_no_upgrades();
    v.minion_move_speed = 1;
    v.champion_hp_regen = 0;
    v.champion_hp_regen_per_level = 0;
    return v;
}

// quiet() with minions that never die and hardly hurt.
RulesetValues quiet_and_durable() {
    RulesetValues v = quiet();
    v.melee_hp = v.melee_hp_max = v.caster_hp = v.caster_hp_max = v.siege_hp = v.siege_hp_max = 100'000'000;
    v.melee_ad = v.caster_ad = v.siege_ad = 100;
    v.melee_minion_bonus_share = v.caster_minion_bonus_share = v.siege_minion_bonus_share = 0;
    v.melee_tower_shot_share = v.caster_tower_shot_share = v.siege_tower_shot_share = 0;
    return v;
}

const Champion& champion(const Game& game, std::size_t team) { return game.state().champions[team]; }

std::size_t champion_missiles(const Game& game, std::size_t team) {
    std::size_t count = 0;
    for (const Projectile& p : game.state().projectiles[team]) {
        if (p.alive == 1 && p.source == ProjectileSource::Champion) {
            count += 1;
        }
    }
    return count;
}

EntityRef target_of(const Game& game, std::size_t team, std::uint32_t serial) { return support::minion(game.state(), team, serial)->target; }

// Steps until `done` holds, for at most `limit` ticks. Returns the tick the game is at.
template <typename Done>
std::uint32_t run_until(Game& game, int limit, Done done) {
    for (int t = 0; t < limit && !done(); ++t) {
        support::run(game, 1);
    }
    return game.state().tick;
}

std::string_view restore_edited(Game& game, void (*edit)(State&)) {
    State edited = game.state();
    edit(edited);
    Snapshot bytes;
    std::memcpy(bytes.data(), &edited, sizeof(State));
    return game.restore(bytes);
}

}  // namespace

TEST_CASE("both champions start alive at their fountains at level 1 with full HP") {
    const Game game(support::standard_rules());
    for (std::size_t team = 0; team < TEAMS; ++team) {
        const Champion& c = champion(game, team);
        CHECK(c.alive == 1);
        CHECK(c.level == 1);
        CHECK(c.hp == 58'300);
        CHECK(c.pos.x == (team == 0 ? -9800.0f : 9800.0f));
        CHECK(c.pos.y == 0.0f);
        CHECK(c.order == Order::None);
        CHECK(c.gold == 0);
    }
}

TEST_CASE("an idle champion does nothing, even with an enemy minion hitting it") {
    Game game(support::rules_from(quiet()));
    support::step_with(game, {support::place_champion(0, 0.0f, 0.0f), support::place(1, M, 150.0f, 0.0f)});
    support::run(game, 150);
    CHECK(champion(game, 0).pos.x == 0.0f);
    CHECK(champion(game, 0).order == Order::None);
    CHECK(champion_missiles(game, 0) == 0);
    CHECK(champion(game, 0).hp < 58'300);
    CHECK(support::minion(game.state(), 1, 1)->hp == 43'000);
}

TEST_CASE("a move order walks the champion at 330 units per second and ends at the point") {
    Game game(support::rules_from(quiet()));
    support::step_with(game, {support::place_champion(0, 0.0f, 0.0f)});
    support::step_with(game, {support::move(0, 330.0f, 0.0f)});
    CHECK(champion(game, 0).pos.x == 11.0f);
    CHECK(champion(game, 0).order == Order::Move);
    support::run(game, 28);
    CHECK(champion(game, 0).pos.x == 319.0f);
    support::run(game, 1);
    CHECK(champion(game, 0).pos.x == 330.0f);
    CHECK(champion(game, 0).order == Order::None);
    support::run(game, 30);
    CHECK(champion(game, 0).pos.x == 330.0f);

    // A diagonal walk covers the same distance per tick, and the lane's side is a wall.
    support::step_with(game, {support::move(0, 630.0f, 400.0f)});
    CHECK(support::distance(champion(game, 0).pos, {330.0f, 0.0f}) == doctest::Approx(11.0));
    support::step_with(game, {support::place_champion(0, 0.0f, 590.0f)});
    support::step_with(game, {support::move(0, 0.0f, 600.0f)});
    CHECK(champion(game, 0).pos.y == 600.0f);
}

TEST_CASE("an attack order walks into range, measured between edges, and no closer") {
    Game game(support::rules_from(quiet_and_durable()));
    // Range 550, champion radius 65, melee radius 48: centres at most 663 apart.
    support::step_with(game, {support::place_champion(0, -1000.0f, 0.0f), support::place(1, M, 0.0f, 0.0f)});
    support::step_with(game, {support::attack_minion(0, 1)});
    run_until(game, 200, [&game] { return champion(game, 0).action == Action::WindingUp; });
    const float gap = support::distance(champion(game, 0).pos, support::minion(game.state(), 1, 1)->pos);
    CHECK(gap <= 663.0f);
    CHECK(gap > 663.0f - 11.0f);
}

TEST_CASE("a champion's attack is a windup, a missile and a hit, and its attacks come exactly one period apart") {
    const RulesetValues v = quiet_and_durable();
    const ChampionStats stats = champion_level_stats(v, 1);
    CHECK(stats.attack_period == 45'592);  // 1 / 0.658 s is 45.59 ticks
    CHECK(stats.attack_windup == 8'548);   // 18.75% of it
    Game game(support::rules_from(v));
    support::step_with(game, {support::place_champion(0, 0.0f, 0.0f), support::place(1, M, 500.0f, 0.0f)});
    const std::uint32_t ordered_at = game.state().tick;
    support::step_with(game, {support::attack_minion(0, 1)});
    CHECK(champion(game, 0).action == Action::WindingUp);

    // The n-th missile leaves on the first tick at or after n periods plus one windup.
    std::vector<std::uint32_t> launches;
    std::vector<std::uint32_t> hits;
    std::int32_t hp = support::minion(game.state(), 1, 1)->hp;
    while (launches.size() < 12) {
        const std::uint32_t tick = game.state().tick;
        const bool was_winding_up = champion(game, 0).action == Action::WindingUp;
        support::run(game, 1);
        if (was_winding_up && champion(game, 0).action == Action::Free) {
            launches.push_back(tick);
        }
        if (support::minion(game.state(), 1, 1)->hp < hp) {
            CHECK(hp - support::minion(game.state(), 1, 1)->hp == 5'400);  // 54 attack damage against no armor
            hits.push_back(tick);
            hp = support::minion(game.state(), 1, 1)->hp;
        }
    }
    for (std::size_t n = 0; n < launches.size(); ++n) {
        const std::uint64_t due = std::uint64_t{ordered_at} * 1000 + n * std::uint64_t{stats.attack_period} + stats.attack_windup;
        CHECK(launches[n] == (due + 999) / 1000);
    }
    // The missile flies 60 units a tick over about 500 units: it leaves on tick 9 after the
    // order and arrives 8 ticks later.
    REQUIRE(!hits.empty());
    CHECK(launches[0] == ordered_at + 9);
    CHECK(hits[0] == launches[0] + 8);
}

TEST_CASE("a new command cancels a windup: no attack happens and the attack timer is given back") {
    Game game(support::rules_from(quiet_and_durable()));
    support::step_with(game, {support::place_champion(0, 0.0f, 0.0f), support::place(1, M, 500.0f, 0.0f), support::place(1, C, 500.0f, 200.0f)});
    SUBCASE("a move") {
        support::step_with(game, {support::attack_minion(0, 1)});
        support::run(game, 4);
        REQUIRE(champion(game, 0).action == Action::WindingUp);
        support::step_with(game, {support::move(0, -100.0f, 0.0f)});
        CHECK(champion(game, 0).action == Action::Free);
        CHECK(champion(game, 0).order == Order::Move);
        CHECK(champion(game, 0).attack_ready_at == 1000);  // the tick the cancelled attack began
    }
    SUBCASE("a stop") {
        support::step_with(game, {support::attack_minion(0, 1)});
        support::run(game, 4);
        support::step_with(game, {support::stop(0)});
        CHECK(champion(game, 0).action == Action::Free);
        CHECK(champion(game, 0).order == Order::None);
    }
    SUBCASE("an attack on another target, which begins at once") {
        support::step_with(game, {support::attack_minion(0, 1)});
        support::run(game, 4);
        support::step_with(game, {support::attack_minion(0, 2)});
        CHECK(champion(game, 0).action == Action::WindingUp);
        CHECK(champion(game, 0).target.serial == 2);
        CHECK(champion(game, 0).windup_began_at == 6000);
    }
    support::run(game, 6);
    // Ten ticks after the first order its missile would have left. It never does.
    CHECK(support::minion(game.state(), 1, 1)->hp == 100'000'000);
    support::run(game, 30);
    CHECK(support::minion(game.state(), 1, 1)->hp == 100'000'000);
}

TEST_CASE("repeating the same attack order every tick does not cancel the windup") {
    Game game(support::rules_from(quiet_and_durable()));
    support::step_with(game, {support::place_champion(0, 0.0f, 0.0f), support::place(1, M, 500.0f, 0.0f)});
    for (int t = 0; t < 10; ++t) {
        support::step_with(game, {support::attack_minion(0, 1)});
    }
    CHECK(champion_missiles(game, 0) == 1);
}

TEST_CASE("an attack order ends when its target dies, and the champion then stands still") {
    Game game(support::rules_from(quiet()));
    support::step_with(game, {support::place_champion(0, 0.0f, 0.0f), support::place(1, C, 400.0f, 0.0f), support::place(1, C, 400.0f, 300.0f)});
    support::step_with(game, {support::damage(1, 1, 27'000), support::attack_minion(0, 1)});
    run_until(game, 100, [&game] { return support::minion(game.state(), 1, 1) == nullptr; });
    REQUIRE(support::minion(game.state(), 1, 1) == nullptr);
    support::run(game, 1);
    CHECK(champion(game, 0).order == Order::None);
    support::run(game, 120);
    CHECK(support::minion(game.state(), 1, 2)->hp == 27'500);
    CHECK(champion(game, 0).pos.x == 0.0f);
}

TEST_CASE("the champion that lands the killing hit gets the minion's gold, and one in range gets its experience") {
    struct Case {
        MinionKind kind;
        std::int32_t hp;
        std::int32_t gold;
        std::int32_t xp;
    };
    for (const Case& c : {Case{M, 43'000, 2'000, 6'200}, Case{C, 27'500, 1'400, 3'100}, Case{S, 75'000, 4'900, 7'500}}) {
        CAPTURE(static_cast<int>(c.kind));
        Game game(support::rules_from(quiet()));
        support::step_with(game, {support::place_champion(0, 0.0f, 0.0f), support::place(1, c.kind, 400.0f, 0.0f)});
        // Left with 50 HP: one attack of 54 kills it.
        support::step_with(game, {support::damage(1, 1, c.hp - 5'000), support::attack_minion(0, 1)});
        run_until(game, 100, [&game] { return support::minion(game.state(), 1, 1) == nullptr; });
        CHECK(champion(game, 0).gold == c.gold);
        CHECK(champion(game, 0).creep_score == 1);
        CHECK(champion(game, 0).xp == c.xp);
        CHECK(champion(game, 1).gold == 0);
    }
}

TEST_CASE("a hit that does not kill pays nothing, and a minion killed by a minion pays experience only") {
    Game game(support::rules_from(quiet()));
    support::step_with(game, {support::place_champion(0, -300.0f, 0.0f), support::place(1, C, 400.0f, 0.0f), support::place(0, M, 250.0f, 0.0f)});
    support::step_with(game, {support::attack_minion(0, 1)});
    run_until(game, 60, [&game] { return support::minion(game.state(), 1, 1)->hp < 27'500; });
    support::step_with(game, {support::stop(0)});
    CHECK(champion(game, 0).gold == 0);
    CHECK(champion(game, 0).creep_score == 0);
    run_until(game, 3000, [&game] { return support::minion(game.state(), 1, 1) == nullptr; });
    REQUIRE(support::minion(game.state(), 1, 1) == nullptr);
    CHECK(champion(game, 0).gold == 0);
    CHECK(champion(game, 0).xp == 3'100);
}

TEST_CASE("experience reaches a champion within 1500 units of the minion that dies, and no farther") {
    for (const float distance : {1490.0f, 1510.0f}) {
        CAPTURE(distance);
        Game game(support::rules_from(quiet()));
        support::step_with(game, {support::place_champion(0, -distance, 0.0f), support::place(1, C, 0.0f, 0.0f), support::place(0, M, -150.0f, 0.0f)});
        support::step_with(game, {support::damage(1, 1, 27'400)});
        run_until(game, 100, [&game] { return support::minion(game.state(), 1, 1) == nullptr; });
        REQUIRE(support::minion(game.state(), 1, 1) == nullptr);
        CHECK(champion(game, 0).xp == (distance < 1500.0f ? 3'100 : 0));
    }
}

// Kill credit when a minion's hit and the champion's hit could both kill. The enemy caster
// has 10 HP unless `hp_left` (hundredths) says otherwise. The allied melee minion begins its attack `minion_at` ticks after the scene is
// built and the champion is ordered `champion_at` ticks after. Returns the champion's gold.
struct CreditRun {
    std::int32_t gold;
    bool landed_together;  // both hits arrived on the tick the caster died
};
CreditRun credit_run(const RulesetValues& v, float champion_x, int champion_at, int minion_at, std::int32_t hp_left = 1'000) {
    Game game(support::rules_from(v));
    support::step_with(game, {support::place_champion(0, champion_x, 0.0f), support::place(1, C, 0.0f, 0.0f)});
    support::step_with(game, {support::damage(1, 1, 27'500 - hp_left)});
    bool together = false;
    for (int t = 0; t < 80 && support::minion(game.state(), 1, 1) != nullptr; ++t) {
        std::vector<Command> commands;
        if (t == champion_at) {
            commands.push_back(support::attack_minion(0, 1));
        }
        if (t == minion_at) {
            commands.push_back(support::place(0, M, -150.0f, 0.0f));
        }
        const State before = game.state();
        REQUIRE(game.step(commands) == StepResult::Advanced);
        if (support::minion(game.state(), 1, 1) == nullptr) {
            // The melee hit landed this tick if its windup was due, and the champion's if its missile is gone.
            const Minion* ally = support::minion(before, 0, 1);
            const bool minion_hit = ally != nullptr && ally->action == Action::WindingUp && ally->windup_ends_at <= before.tick * 1000;
            bool missile_before = false;
            for (const Projectile& p : before.projectiles[0]) {
                missile_before = missile_before || (p.alive == 1 && p.source == ProjectileSource::Champion);
            }
            together = minion_hit && missile_before && champion_missiles(game, 0) == 0;
        }
    }
    REQUIRE(support::minion(game.state(), 1, 1) == nullptr);
    return {game.state().champions[0].gold, together};
}

TEST_CASE("kill credit goes to the hit that arrives first, and on one tick to the attack that began first") {
    const RulesetValues v = quiet();
    // The champion stands 600 away: its attack takes 18 ticks from the order to the hit.
    // The melee minion's takes 12 from the tick it is placed.
    for (int minion_at = 0; minion_at <= 12; ++minion_at) {
        CAPTURE(minion_at);
        const CreditRun run = credit_run(v, -600.0f, 0, minion_at);
        CHECK(run.landed_together == (minion_at == 6));
        // Placed before tick 6 the minion's hit arrives first. At tick 6 both arrive together
        // and the champion's attack began first. After that the champion's arrives first.
        CHECK(run.gold == (minion_at < 6 ? 0 : 1'400));
    }
    // The champion stands 100 away: 10 ticks from the order to the hit. Ordered two ticks
    // after the minion began, its hit arrives on the same tick, and the minion's began first.
    for (int champion_at = 0; champion_at <= 4; ++champion_at) {
        CAPTURE(champion_at);
        const CreditRun run = credit_run(v, -100.0f, champion_at, 0);
        CHECK(run.landed_together == (champion_at == 2));
        CHECK(run.gold == (champion_at < 2 ? 1'400 : 0));
    }
}

TEST_CASE("when both attacks began at the same instant and land together, the kill is the minion's") {
    RulesetValues v = quiet();
    v.melee_attack_windup_ms = 590;  // the melee hit now also takes 18 ticks
    const CreditRun run = credit_run(v, -600.0f, 0, 0);
    CHECK(run.landed_together);
    CHECK(run.gold == 0);
}

TEST_CASE("a champion's level follows its experience, and a level adds its HP to the champion") {
    const RulesetValues v = quiet();
    CHECK(champion_level_stats(v, 1).xp_for_next == 28'000);
    CHECK(champion_level_stats(v, 2).xp_for_next == 66'000);   // 280 + 380
    CHECK(champion_level_stats(v, 17).xp_for_next == 1'836'000);  // the sum of 280, 380, ... 1880
    CHECK(champion_level_stats(v, 2).max_hp == 65'500);  // 583 + 100 * 0.72
    CHECK(champion_level_stats(v, 18).max_hp == 228'300);
    CHECK(champion_level_stats(v, 18).attack_damage == 10'330);
    CHECK(champion_level_stats(v, 18).armor == 93'000);
    CHECK(champion_level_stats(v, 18).attack_period == 34'462);  // 0.658 + 0.625 * 0.34 attacks per second

    Game game(support::rules_from(v));
    // The champion takes one caster hit first, so that a heal to full HP would show.
    support::step_with(game, {support::place_champion(0, 0.0f, 0.0f), support::place(1, C, 500.0f, 0.0f)});
    run_until(game, 100, [&game] { return champion(game, 0).hp < 58'300; });
    support::step_with(game, {support::remove(1, 1)});
    REQUIRE(champion(game, 0).hp == 58'300 - 936);
    // Five melee minions die near it: 5 * 62 = 310 experience, and level 2 needs 280. They
    // stand 600 away, outside their search range and inside the champion's reach.
    for (std::uint32_t n = 2; n <= 6; ++n) {
        CHECK(champion(game, 0).level == 1);
        support::step_with(game, {support::place(1, M, 600.0f, 0.0f)});
        support::step_with(game, {support::damage(1, n, 38'000), support::attack_minion(0, n)});
        run_until(game, 100, [&game, n] { return support::minion(game.state(), 1, n) == nullptr; });
        support::run(game, 60);
    }
    CHECK(champion(game, 0).level == 2);
    CHECK(champion(game, 0).xp == 31'000);
    CHECK(champion(game, 0).hp == 58'300 - 936 + 7'200);
}

TEST_CASE("the sandbox sets a champion's level, with the HP of that level") {
    Game game(support::rules_from(quiet()));
    support::step_with(game, {support::set_level(1, 6)});
    CHECK(champion(game, 1).level == 6);
    CHECK(champion(game, 1).hp == champion_level_stats(quiet(), 6).max_hp);
    CHECK(champion(game, 1).xp == champion_level_stats(quiet(), 5).xp_for_next);
    support::run(game, 30);
    CHECK(champion(game, 1).level == 6);
}

TEST_CASE("a minion takes an enemy champion as its last choice, inside its acquisition range") {
    Game alone(support::rules_from(quiet()));
    support::step_with(alone, {support::place_champion(0, 0.0f, 0.0f), support::place(1, C, 700.0f, 0.0f), support::place(1, M, 500.5f, 0.0f)});
    CHECK(target_of(alone, 1, 1).kind == RefKind::Champion);
    CHECK(target_of(alone, 1, 2).kind == RefKind::None);

    // With an allied minion to shoot, even one that is farther away, it leaves the champion alone.
    Game with_minion(support::rules_from(quiet()));
    support::step_with(with_minion, {support::place_champion(0, 0.0f, 0.0f), support::place(0, M, -100.0f, 300.0f), support::place(1, C, 500.0f, 0.0f)});
    CHECK(target_of(with_minion, 1, 1).kind == RefKind::Minion);
}

TEST_CASE("a minion lets a champion go when it walks out of the minion's acquisition range") {
    Game game(support::rules_from(quiet()));
    support::step_with(game, {support::place_champion(0, 0.0f, 0.0f), support::place(1, C, 600.0f, 0.0f)});
    REQUIRE(target_of(game, 1, 1).kind == RefKind::Champion);
    support::step_with(game, {support::move(0, -400.0f, 0.0f)});
    run_until(game, 60, [&game] { return target_of(game, 1, 1).kind == RefKind::None; });
    CHECK(target_of(game, 1, 1).kind == RefKind::None);
    CHECK(support::distance(champion(game, 0).pos, support::minion(game.state(), 1, 1)->pos) > 700.0f);
    // It is let go on the first tick that begins with the champion beyond 700, and the champion walks 11 a tick.
    CHECK(support::distance(champion(game, 0).pos, support::minion(game.state(), 1, 1)->pos) < 700.0f + 2.0f * 11.0f + 1.0f);
}

TEST_CASE("a champion that attacks the enemy champion draws the minions near its victim, for a time") {
    Game game(support::rules_from(quiet_and_durable()));
    // Team 1's caster shoots team 0's melee minion. Champion 0 stands in the caster's reach.
    support::step_with(game, {support::place_champion(0, -200.0f, 0.0f), support::place_champion(1, 300.0f, 0.0f),
                              support::place(0, M, 0.0f, 200.0f), support::place(1, C, 350.0f, 0.0f)});
    support::run(game, 60);
    REQUIRE(target_of(game, 1, 1).kind == RefKind::Minion);

    support::step_with(game, {support::attack_champion(0)});
    CHECK(champion(game, 0).help_until == game.state().tick * 1000 - 1000 + 75'000);  // 2.5 s from the windup's start
    // The caster answers as soon as it is between attacks, well before its 3 s retarget time.
    const std::uint32_t switched = run_until(game, 46, [&game] { return target_of(game, 1, 1).kind == RefKind::Champion; });
    CHECK(target_of(game, 1, 1).kind == RefKind::Champion);
    // Its windup is 14 ticks, and its next retarget time is 30 ticks away.
    CHECK(switched <= 62 + 16);

    // The champion stops. The call lapses 2.5 s after its last attack began, and at the
    // caster's next look for a better target the minion is the better one again.
    support::step_with(game, {support::stop(0)});
    support::run(game, 75 + 90 + 46);
    CHECK(target_of(game, 1, 1).kind == RefKind::Minion);
}

TEST_CASE("attacking a minion draws no minion onto the champion") {
    Game game(support::rules_from(quiet_and_durable()));
    support::step_with(game, {support::place_champion(0, -200.0f, 0.0f), support::place_champion(1, 300.0f, 0.0f),
                              support::place(0, M, 0.0f, 200.0f), support::place(1, C, 350.0f, 0.0f)});
    support::run(game, 60);
    support::step_with(game, {support::attack_minion(0, 1)});
    for (int t = 0; t < 300; ++t) {
        support::run(game, 1);
        REQUIRE(target_of(game, 1, 1).kind == RefKind::Minion);
    }
    CHECK(champion(game, 0).help_until == 0);
}

TEST_CASE("the call for help reaches only minions within 1000 units of the champion that was attacked") {
    Game game(support::rules_from(quiet_and_durable()));
    // The caster at 0 shoots a melee minion. Champion 0 at 650 is in its reach, and champion 1,
    // the victim, is 1310 from the caster.
    support::step_with(game, {support::place_champion(0, 650.0f, 0.0f), support::place_champion(1, 1310.0f, 0.0f),
                              support::place(0, M, -300.0f, 0.0f), support::place(1, C, 0.0f, 0.0f)});
    support::run(game, 60);
    support::step_with(game, {support::attack_champion(0)});
    for (int t = 0; t < 200; ++t) {
        support::run(game, 1);
        REQUIRE(target_of(game, 1, 1).kind == RefKind::Minion);
    }
    CHECK(champion(game, 1).hp < 58'300);
}

TEST_CASE("a minion that is attacking a tower ignores the call for help") {
    Game game(support::rules_from(quiet_and_durable()));
    // Team 0's outer tower is at (-1864, 321). Team 1's melee minion stands at it.
    support::step_with(game, {support::place(1, M, -1700.0f, 321.0f)});
    support::run(game, 30);
    REQUIRE(target_of(game, 1, 1).kind == RefKind::Tower);
    // Champion 0 stands 378 from the minion, inside its search range of 500, so only the exception keeps the minion on the tower.
    support::step_with(game, {support::place_champion(0, -1500.0f, 0.0f), support::place_champion(1, -1350.0f, 321.0f)});
    support::step_with(game, {support::attack_champion(0)});
    for (int t = 0; t < 120; ++t) {
        support::run(game, 1);
        REQUIRE(target_of(game, 1, 1).kind == RefKind::Tower);
    }
}

TEST_CASE("minions deal 60% of their hit, after armor, to a champion") {
    Game game(support::rules_from(quiet()));
    support::step_with(game, {support::place_champion(0, 0.0f, 0.0f), support::place(1, C, 500.0f, 0.0f)});
    run_until(game, 100, [&game] { return champion(game, 0).hp < 58'300; });
    // 19.5 attack damage against armor 25 is 15.6, and 60% of that is 9.36.
    CHECK(champion(game, 0).hp == 58'300 - 936);
}

TEST_CASE("a champion's attack deals its attack damage after armor to a champion and to a tower") {
    Game game(support::rules_from(quiet()));
    support::step_with(game, {support::place_champion(0, 0.0f, 0.0f), support::place_champion(1, 500.0f, 0.0f)});
    support::step_with(game, {support::attack_champion(0)});
    run_until(game, 60, [&game] { return champion(game, 1).hp < 58'300; });
    CHECK(champion(game, 1).hp == 58'300 - 4'320);  // 54 against armor 25

    Game siege(support::rules_from(quiet_and_durable()));
    // A minion beside the tower takes its shots, so the champion is left alone.
    support::step_with(siege, {support::place_champion(0, 1300.0f, -321.0f), support::place(0, M, 1600.0f, -321.0f)});
    support::step_with(siege, {support::attack_tower(0, OUTER_TOWER)});
    run_until(siege, 120, [&siege] { return siege.state().towers[1][OUTER_TOWER].hp < 900'000 - 100; });
    // 54 against the tower's armor of 60 is 33.75. The minion's own hits are under one HP each.
    const std::int32_t lost = 900'000 - siege.state().towers[1][OUTER_TOWER].hp;
    CHECK(lost >= 3'375);
    CHECK(lost < 3'375 + 400);
    CHECK(champion(siege, 0).hp == 58'300);
}

TEST_CASE("a tower shoots a champion only when no minion is in its range, and harder with each shot in a row") {
    RulesetValues v = quiet();
    v.champion_hp = 500'000;  // a champion that survives five shots
    Game game(support::rules_from(v));
    // Team 0's outer tower at (-1864, 321) reaches 750 plus the champion's radius of 65.
    support::step_with(game, {support::place_champion(1, -1864.0f + 814.0f, 321.0f)});
    std::vector<std::int32_t> shots;
    std::int32_t hp = champion(game, 1).hp;
    while (shots.size() < 5 && game.state().tick < 400) {
        support::run(game, 1);
        if (champion(game, 1).hp < hp) {
            shots.push_back(hp - champion(game, 1).hp);
            hp = champion(game, 1).hp;
        }
    }
    // 182 attack damage, plus 50% per earlier shot up to 150%, against armor 25.
    CHECK(shots == std::vector<std::int32_t>{14'560, 21'840, 29'120, 36'400, 36'400});
    CHECK(game.state().towers[0][OUTER_TOWER].ramp == 3);

    // Out of range for five seconds from the last hit, and the count starts again.
    support::step_with(game, {support::place_champion(1, 0.0f, 0.0f)});
    support::run(game, 148);
    CHECK(game.state().towers[0][OUTER_TOWER].ramp == 3);
    support::run(game, 30);
    CHECK(game.state().towers[0][OUTER_TOWER].ramp == 0);

    Game outside(support::rules_from(v));
    support::step_with(outside, {support::place_champion(1, -1864.0f + 816.0f, 321.0f)});
    support::run(outside, 120);
    CHECK(champion(outside, 1).hp == 500'000);
}

TEST_CASE("a level-1 champion dies to the third tower shot") {
    Game game(support::rules_from(quiet()));
    support::step_with(game, {support::place_champion(1, -1500.0f, 321.0f)});
    int shots = 0;
    std::int32_t hp = champion(game, 1).hp;
    while (champion(game, 1).alive == 1 && game.state().tick < 400) {
        support::run(game, 1);
        shots += champion(game, 1).hp < hp ? 1 : 0;
        hp = champion(game, 1).hp;
    }
    CHECK(shots == 3);  // 145.6 + 218.4 + 291.2 is more than 583
    CHECK(champion(game, 1).alive == 0);
}

TEST_CASE("a tower with a minion to shoot leaves a champion alone until it damages the allied champion nearby") {
    Game game(support::rules_from(quiet_and_durable()));
    // Team 1's minion and champion stand in the range of team 0's outer tower. Team 0's
    // champion stands beside its tower.
    support::step_with(game, {support::place(1, M, -1500.0f, 321.0f), support::place_champion(1, -1300.0f, 0.0f), support::place_champion(0, -1800.0f, 0.0f)});
    support::run(game, 90);
    CHECK(game.state().towers[0][OUTER_TOWER].target.kind == RefKind::Minion);
    CHECK(champion(game, 1).hp == 58'300);

    support::step_with(game, {support::attack_champion(1)});
    const std::uint32_t hit_at = run_until(game, 60, [&game] { return champion(game, 0).hp < 58'300; });
    CHECK(game.state().towers[0][OUTER_TOWER].target.kind == RefKind::Minion);
    support::run(game, 1);
    CHECK(game.state().towers[0][OUTER_TOWER].target.kind == RefKind::Champion);
    run_until(game, 90, [&game] { return champion(game, 1).hp < 58'300; });
    CHECK(champion(game, 1).hp < 58'300);
    CHECK(game.state().tick < hit_at + 60);
}

TEST_CASE("a dead champion waits at its fountain, takes no commands, and returns with full HP and its gold") {
    Game game(support::rules_from(quiet()));
    support::step_with(game, {support::place_champion(0, 0.0f, 0.0f), support::place(1, C, 400.0f, 0.0f)});
    support::step_with(game, {support::damage(1, 1, 27'000), support::attack_minion(0, 1)});
    run_until(game, 100, [&game] { return champion(game, 0).gold > 0; });
    REQUIRE(champion(game, 0).gold == 1'400);

    // It walks under the enemy tower and dies there.
    support::step_with(game, {support::place_champion(0, 1500.0f, -321.0f)});
    run_until(game, 400, [&game] { return champion(game, 0).alive == 0; });
    REQUIRE(champion(game, 0).alive == 0);
    const std::uint32_t died_at = game.state().tick - 1;
    CHECK(champion(game, 0).hp == 0);
    CHECK(champion(game, 0).pos.x == -9800.0f);
    CHECK(champion(game, 0).respawn_at == died_at * 1000 + 300'000);  // 10 s at level 1
    CHECK(state_error(game.state(), game.rules()) == "");

    const Command order = support::move(0, 0.0f, 0.0f);
    CHECK(game.step(std::span(&order, 1)) == StepResult::InvalidCommand);
    CHECK(command_error(order, game.rules(), game.state()) == "a command names a champion that is dead");

    run_until(game, 400, [&game] { return champion(game, 0).alive == 1; });
    CHECK(game.state().tick == died_at + 300 + 1);
    CHECK(champion(game, 0).hp == 58'300);
    CHECK(champion(game, 0).gold == 1'400);
    CHECK(game.step(std::span(&order, 1)) == StepResult::Advanced);
}

TEST_CASE("the enemy fountain kills a champion that enters it") {
    Game game(support::rules_from(quiet()));
    support::step_with(game, {support::place_champion(1, -8790.0f, 0.0f)});  // team 0's fountain ends at -8800
    CHECK(champion(game, 1).alive == 1);
    support::step_with(game, {support::move(1, -9800.0f, 0.0f)});
    CHECK(champion(game, 1).alive == 0);
    CHECK(champion(game, 1).pos.x == 9800.0f);
}

TEST_CASE("a recall takes 8 seconds of standing still and ends at the fountain") {
    Game game(support::rules_from(quiet()));
    support::step_with(game, {support::place_champion(0, 0.0f, 0.0f)});
    support::step_with(game, {support::recall(0)});
    CHECK(champion(game, 0).order == Order::Recall);
    support::run(game, 120);
    // The order again does not start the channel over.
    support::step_with(game, {support::recall(0)});
    support::run(game, 118);
    CHECK(champion(game, 0).pos.x == 0.0f);
    support::run(game, 1);
    CHECK(champion(game, 0).pos.x == -9800.0f);
    CHECK(champion(game, 0).order == Order::None);
}

TEST_CASE("damage interrupts a recall, and so does a new command") {
    Game hit(support::rules_from(quiet()));
    support::step_with(hit, {support::place_champion(0, 0.0f, 0.0f), support::place(1, C, 500.0f, 0.0f)});
    support::step_with(hit, {support::recall(0)});
    run_until(hit, 100, [&hit] { return champion(hit, 0).hp < 58'300; });
    CHECK(champion(hit, 0).order == Order::None);
    CHECK(champion(hit, 0).recall_ends_at == 0);
    support::run(hit, 300);
    CHECK(champion(hit, 0).pos.x == 0.0f);

    Game moved(support::rules_from(quiet()));
    support::step_with(moved, {support::place_champion(0, 0.0f, 0.0f)});
    support::step_with(moved, {support::recall(0)});
    support::run(moved, 100);
    support::step_with(moved, {support::move(0, 100.0f, 0.0f)});
    support::run(moved, 300);
    CHECK(champion(moved, 0).pos.x == 100.0f);
}

TEST_CASE("a champion regenerates its HP at the exact rate, and its fountain heals 2% every quarter second") {
    RulesetValues v = support::no_waves_no_upgrades();
    v.minion_move_speed = 1;
    v.caster_ad = v.caster_ad_max = 50'000;  // one hit takes 500 * 0.8 * 0.6 = 240 HP
    Game game(support::rules_from(v));
    // Team 0's fountain reaches from -9800 to -8800. The caster stands at the minions' end of the lane.
    support::step_with(game, {support::place_champion(0, -7100.0f, 0.0f), support::place(1, C, -6600.0f, 0.0f)});
    run_until(game, 200, [&game] { return champion(game, 0).hp < 58'300; });
    support::step_with(game, {support::remove(1, 1)});
    const std::int32_t hurt = champion(game, 0).hp;
    // One hit of 240 HP, less the regeneration of the two ticks since.
    REQUIRE(hurt > 58'300 - 24'000);
    REQUIRE(hurt < 58'300 - 24'000 + 20);
    support::run(game, 150);
    CHECK(champion(game, 0).hp == hurt + 650);  // 6.5 HP per 5 s
    support::run(game, 1500);
    CHECK(champion(game, 0).hp == hurt + 650 * 11);

    support::step_with(game, {support::place_champion(0, -8800.0f, 0.0f)});
    const std::int32_t entering = champion(game, 0).hp;
    support::run(game, 60);
    // Eight heals of 2% of 583 in two seconds, and the regeneration of 60 ticks.
    CHECK(champion(game, 0).hp == entering + 8 * 1'166 + 260);
    support::run(game, 600);
    CHECK(champion(game, 0).hp == 58'300);
}

TEST_CASE("a step refuses two orders for one champion, an attack on nothing, and a walk off the field") {
    Game game(support::rules_from(quiet()));
    support::step_with(game, {support::place_champion(0, 0.0f, 0.0f), support::place(1, M, 300.0f, 0.0f)});
    const std::vector<Command> two{support::move(0, 10.0f, 0.0f), support::stop(0)};
    CHECK(game.step(two) == StepResult::InvalidCommand);
    // A placement clears the champion's order, so the two cannot share a step in either order.
    const std::vector<Command> order_then_place{support::move(0, 10.0f, 0.0f), support::place_champion(0, 5.0f, 0.0f)};
    CHECK(game.step(order_then_place) == StepResult::InvalidCommand);
    const std::vector<Command> place_then_order{support::place_champion(0, 5.0f, 0.0f), support::move(0, 10.0f, 0.0f)};
    CHECK(game.step(place_then_order) == StepResult::InvalidCommand);
    const std::vector<Command> level_and_order{support::set_level(0, 2), support::move(0, 10.0f, 0.0f)};
    CHECK(game.step(level_and_order) == StepResult::Advanced);
    const std::vector<Command> one_each{support::move(0, 10.0f, 0.0f), support::stop(1)};
    CHECK(game.step(one_each) == StepResult::Advanced);

    CHECK(command_error(support::attack_minion(0, 7), game.rules(), game.state()) != "");
    CHECK(command_error(support::attack_minion(0, 1), game.rules(), game.state()) == "");
    // The inner tower cannot be attacked while the outer one stands.
    CHECK(command_error(support::attack_tower(0, INNER_TOWER), game.rules(), game.state()) != "");
    CHECK(command_error(support::attack_tower(0, OUTER_TOWER), game.rules(), game.state()) == "");
    CHECK(command_error(support::move(0, 9801.0f, 0.0f), game.rules(), game.state()) != "");
    CHECK(command_error(support::move(0, 0.0f, 601.0f), game.rules(), game.state()) != "");
    CHECK(command_error(support::set_level(0, 19), game.rules(), game.state()) != "");
    Command stray = support::stop(0);
    stray.serial = 3;
    CHECK(command_error(stray, game.rules(), game.state()) != "");
}

TEST_CASE("restore refuses a snapshot with a damaged champion") {
    Game game(support::rules_from(quiet_and_durable()));
    support::step_with(game, {support::place_champion(0, 0.0f, 0.0f), support::place(1, M, 500.0f, 0.0f)});
    support::step_with(game, {support::attack_minion(0, 1)});
    REQUIRE(champion(game, 0).action == Action::WindingUp);
    const Digest before = game.digest();
    CHECK(restore_edited(game, [](State&) {}) == "");
    CHECK(restore_edited(game, [](State& s) { s.champions[0].alive = 2; }) != "");
    CHECK(restore_edited(game, [](State& s) { s.champions[0].level = 0; }) != "");
    CHECK(restore_edited(game, [](State& s) { s.champions[0].level = 19; }) != "");
    CHECK(restore_edited(game, [](State& s) { s.champions[0].hp = 58'301; }) != "");
    CHECK(restore_edited(game, [](State& s) { s.champions[0].hp = 0; }) != "");
    CHECK(restore_edited(game, [](State& s) { s.champions[0].gold = -1; }) != "");
    CHECK(restore_edited(game, [](State& s) { s.champions[0].pos.x = 9801.0f; }) != "");
    CHECK(restore_edited(game, [](State& s) { s.champions[0].champion_hit_at = s.tick * SUBTICKS_PER_TICK + 1; }) != "");
    CHECK(restore_edited(game, [](State& s) { s.champions[0].order = static_cast<Order>(4); }) != "");
    CHECK(restore_edited(game, [](State& s) { s.champions[0].order = Order::None; }) != "");
    CHECK(restore_edited(game, [](State& s) { s.champions[0].target = {}; }) != "");
    CHECK(restore_edited(game, [](State& s) { s.champions[0].destination.x = 1.0f; }) != "");
    CHECK(restore_edited(game, [](State& s) { s.champions[0].windup_ends_at = 0; }) != "");
    CHECK(restore_edited(game, [](State& s) { s.champions[0].windup_began_at = s.champions[0].windup_ends_at + 1; }) != "");
    CHECK(restore_edited(game, [](State& s) { s.champions[0].recall_ends_at = 5; }) != "");
    CHECK(restore_edited(game, [](State& s) { s.champions[0].respawn_at = 5; }) != "");
    CHECK(restore_edited(game, [](State& s) { s.champions[0].regen_carry = 150; }) != "");
    CHECK(restore_edited(game, [](State& s) { s.champions[1].alive = 0; }) != "");
    CHECK(game.digest() == before);
}

TEST_CASE("a snapshot taken while champions fight restores and continues to the same digests") {
    Game game(support::standard_rules());
    support::Rng rng(7);
    for (int t = 0; t < 4000; ++t) {
        REQUIRE(game.step(support::scene_commands(rng, game.state())) == StepResult::Advanced);
    }
    const Snapshot saved = game.snapshot();
    support::Rng tail = rng;
    std::vector<Digest> digests;
    for (int t = 0; t < 2000; ++t) {
        REQUIRE(game.step(support::scene_commands(rng, game.state())) == StepResult::Advanced);
        digests.push_back(game.digest());
    }
    Game restored(support::standard_rules());
    REQUIRE(restored.restore(saved).empty());
    for (int t = 0; t < 2000; ++t) {
        REQUIRE(restored.step(support::scene_commands(tail, restored.state())) == StepResult::Advanced);
        REQUIRE(restored.digest() == digests[static_cast<std::size_t>(t)]);
    }
}

TEST_CASE("a minion faster than a champion that walks away still lands hits on it") {
    // Audit of S3, finding M-1. A melee minion walks 350 a second and a champion 330.
    RulesetValues v = support::no_waves_no_upgrades();
    v.champion_hp_regen = 0;
    // The towers stand far out, so that the chase passes none of them.
    v.lane_outer_tower_x = 6000;
    v.lane_inner_tower_x = 7000;
    Game game(support::rules_from(v));
    support::step_with(game, {support::place_champion(0, 3000.0f, 0.0f), support::place(1, M, 3300.0f, 0.0f)});
    REQUIRE(target_of(game, 1, 1).kind == RefKind::Champion);
    support::step_with(game, {support::move(0, -6000.0f, 0.0f)});
    support::run(game, 30 * 15);
    REQUIRE(target_of(game, 1, 1).kind == RefKind::Champion);
    CHECK(champion(game, 0).order == Order::Move);
    CHECK(champion(game, 0).hp <= 58'300 - 2 * 528);  // 11 attack damage against armor 25, at 60%
}

TEST_CASE("the last-hit grace does not hold a minion on a tick in which a champion's hit lands") {
    // The caster has half a hit point, under 0.35% of 275. A melee hit alone would leave it at
    // one hundredth for a moment. With the champion's hit on the same tick it dies, and the
    // champion, whose attack began first, is paid.
    const CreditRun run = credit_run(quiet(), -600.0f, 0, 6, 50);
    CHECK(run.landed_together);
    CHECK(run.gold == 1'400);
}

TEST_CASE("a champion can kill, and is paid for, a minion that the grace is holding") {
    RulesetValues v = quiet();
    v.minion_grace_ms = 3'000;  // long enough for an attack to arrive
    Game game(support::rules_from(v));
    support::step_with(game, {support::place_champion(0, -400.0f, 0.0f), support::place(1, C, 0.0f, 0.0f), support::place(0, M, -150.0f, 0.0f)});
    support::step_with(game, {support::damage(1, 1, 27'450)});
    run_until(game, 60, [&game] { return support::minion(game.state(), 1, 1)->dies_at != 0; });
    REQUIRE(support::minion(game.state(), 1, 1)->hp == 1);
    support::step_with(game, {support::attack_minion(0, 1)});
    run_until(game, 60, [&game] { return support::minion(game.state(), 1, 1) == nullptr; });
    CHECK(champion(game, 0).gold == 1'400);
    CHECK(champion(game, 0).creep_score == 1);
}

TEST_CASE("a tower does not turn on an attacker whose victim is more than 1400 from the tower") {
    Game game(support::rules_from(quiet_and_durable()));
    // Team 0's outer tower is at (-1864, 321). Team 1's minion keeps it busy. Champion 1 stands
    // 760 from the tower, in its range, and attacks champion 0, which is 1410 from the tower.
    support::step_with(game, {support::place(1, M, -1500.0f, 321.0f), support::place_champion(1, -1104.0f, 321.0f), support::place_champion(0, -454.0f, 321.0f)});
    support::run(game, 60);
    REQUIRE(game.state().towers[0][OUTER_TOWER].target.kind == RefKind::Minion);
    support::step_with(game, {support::attack_champion(1)});
    for (int t = 0; t < 150; ++t) {
        support::run(game, 1);
        REQUIRE(game.state().towers[0][OUTER_TOWER].target.kind == RefKind::Minion);
    }
    CHECK(champion(game, 0).hp < 58'300);
    CHECK(champion(game, 1).hp == 58'300);
}

TEST_CASE("a missile that outlives the champion that fired it still pays that champion for the kill") {
    Game game(support::rules_from(quiet()));
    support::step_with(game, {support::place_champion(0, 0.0f, 0.0f), support::place(1, C, 600.0f, 0.0f)});
    support::step_with(game, {support::damage(1, 1, 27'000), support::attack_minion(0, 1)});
    run_until(game, 30, [&game] { return champion_missiles(game, 0) == 1; });
    REQUIRE(champion_missiles(game, 0) == 1);
    // The champion is put into the enemy fountain and dies there while its missile flies.
    support::step_with(game, {support::place_champion(0, 9000.0f, 0.0f)});
    REQUIRE(champion(game, 0).alive == 0);
    REQUIRE(champion_missiles(game, 0) == 1);
    run_until(game, 30, [&game] { return support::minion(game.state(), 1, 1) == nullptr; });
    CHECK(champion(game, 0).alive == 0);
    CHECK(champion(game, 0).gold == 1'400);
    CHECK(champion(game, 0).creep_score == 1);
    CHECK(champion(game, 0).xp == 0);  // experience needs a living champion in range
}

TEST_CASE("a step refuses an attack on a minion that a hand tool of the same step takes away, in either order") {
    Game game(support::rules_from(quiet()));
    support::step_with(game, {support::place_champion(0, 0.0f, 0.0f), support::place(1, M, 300.0f, 0.0f)});
    for (const Command& tool : {support::remove(1, 1), support::damage(1, 1, 43'000)}) {
        const std::vector<Command> tool_first{tool, support::attack_minion(0, 1)};
        CHECK(game.step(tool_first) == StepResult::InvalidCommand);
        const std::vector<Command> attack_first{support::attack_minion(0, 1), tool};
        CHECK(game.step(attack_first) == StepResult::InvalidCommand);
    }
    const std::vector<Command> hurt_and_attack{support::damage(1, 1, 100), support::attack_minion(0, 1)};
    CHECK(game.step(hurt_and_attack) == StepResult::Advanced);
    CHECK(champion(game, 0).order == Order::Attack);
}

TEST_CASE("the ruleset refuses champion values whose attack period at level 18 is under one tick") {
    RulesetValues v = support::standard_rules().values();
    v.champion_attack_speed = 10'000;
    v.champion_attack_speed_ratio = 10'000;
    v.champion_attack_speed_per_level = 2'000;
    std::string error;
    CHECK_FALSE(Ruleset::from_values(v, error).has_value());
    CHECK(error.find("attack period") != std::string::npos);
}

// Decision D-131, the owner's four statements about a tower and a champion that harasses.
TEST_CASE("a tower does not remember an attacker that was out of its range when the damage landed") {
    Game game(support::rules_from(quiet_and_durable()));
    // Team 0's outer tower at (-1864, 321) reaches a champion at 815. It has a minion to shoot.
    // Team 1's champion attacks from just inside that reach and steps out behind its missile.
    const float inside = -1864.0f + 805.0f;
    support::step_with(game, {support::place(1, M, -1500.0f, 321.0f), support::place_champion(1, inside, 321.0f), support::place_champion(0, inside - 670.0f, 321.0f)});
    support::run(game, 90);
    const auto attacks_champion = [&game] { return game.state().towers[0][OUTER_TOWER].target.kind == RefKind::Champion; };
    support::step_with(game, {support::attack_champion(1)});
    run_until(game, 60, [&game] { return champion_missiles(game, 1) == 1; });
    REQUIRE(champion_missiles(game, 1) == 1);
    support::step_with(game, {support::move(1, inside + 200.0f, 321.0f)});
    run_until(game, 60, [&game] { return champion(game, 0).hp < 58'300; });
    REQUIRE(champion(game, 0).hp < 58'300);

    // It comes straight back inside, and the tower keeps shooting the minion.
    support::step_with(game, {support::move(1, inside - 20.0f, 321.0f)});
    for (int t = 0; t < 40; ++t) {
        support::run(game, 1);
        CHECK_FALSE(attacks_champion());
    }
    // New damage while it stands inside calls the tower on the next tick.
    const std::int32_t hp = champion(game, 0).hp;
    support::step_with(game, {support::attack_champion(1)});
    run_until(game, 60, [&game, hp] { return champion(game, 0).hp < hp; });
    support::run(game, 1);
    CHECK(attacks_champion());
}

TEST_CASE("a champion that leaves a tower's range before the shot avoids it, and a shot already fired lands") {
    const auto shots_in_flight = [](const Game& game) { return support::living_projectiles(game.state(), 0); };
    for (const bool leaves_before_the_shot : {true, false}) {
        CAPTURE(leaves_before_the_shot);
        Game game(support::rules_from(quiet()));
        support::step_with(game, {support::place_champion(1, -1864.0f + 814.0f, 321.0f)});
        run_until(game, 30, [&] { return leaves_before_the_shot ? game.state().towers[0][OUTER_TOWER].action == Action::WindingUp : shots_in_flight(game) == 1; });
        support::step_with(game, {support::move(1, 0.0f, 321.0f)});
        support::run(game, 60);
        CHECK(shots_in_flight(game) == 0);
        CHECK(champion(game, 1).hp == (leaves_before_the_shot ? 58'300 : 58'300 - 14'560));
    }
}

TEST_CASE("a champion kill pays gold and experience, whoever deals the last blow, if the enemy champion hit the victim in time") {
    // Team 1's champion has 60 HP left and one attack of 43.2 does not kill it. A caster
    // beside team 0's champion does the rest, soon or late.
    for (const bool in_time : {true, false}) {
        CAPTURE(in_time);
        RulesetValues v = quiet();
        v.caster_ad = in_time ? 3'000 : 100;  // 14.4 and 0.48 HP a hit after armor and the share
        v.champion_kill_credit_ms = 5'000;
        Game game(support::rules_from(v));
        support::step_with(game, {support::place_champion(0, 0.0f, 0.0f), support::place_champion(1, 500.0f, 0.0f), support::place(0, C, 100.0f, 0.0f)});
        REQUIRE(restore_edited(game, [](State& s) { s.champions[1].hp = 6'000; }) == "");
        support::step_with(game, {support::attack_champion(0)});
        run_until(game, 60, [&game] { return champion_missiles(game, 0) == 1; });
        support::step_with(game, {support::stop(0)});
        run_until(game, 4000, [&game] { return champion(game, 1).alive == 0; });
        REQUIRE(champion(game, 1).alive == 0);
        CHECK(champion(game, 0).kills == (in_time ? 1U : 0U));
        CHECK(champion(game, 0).gold == (in_time ? 30'000 : 0));
        CHECK(champion(game, 0).xp == 4'200);  // near the death, so it gets the experience either way
        CHECK(champion(game, 1).champion_hit_at == 0);
    }
}

TEST_CASE("a champion executed by a tower pays no gold, and experience only to an enemy champion within 1600") {
    for (const float distance : {1'500.0f, 1'700.0f}) {
        CAPTURE(distance);
        RulesetValues v = quiet();
        v.tower_ad = v.tower_ad_max = 100'000;
        Game game(support::rules_from(v));
        support::step_with(game, {support::place_champion(1, -1864.0f, 100.0f), support::place_champion(0, -1864.0f - distance, 100.0f)});
        run_until(game, 200, [&game] { return champion(game, 1).alive == 0; });
        REQUIRE(champion(game, 1).alive == 0);
        CHECK(champion(game, 0).kills == 0);
        CHECK(champion(game, 0).gold == 0);
        CHECK(champion(game, 0).xp == (distance < 1'600.0f ? 4'200 : 0));
    }
}

TEST_CASE("two champions that kill each other on one tick are both paid, and the experience waits for the respawn") {
    RulesetValues v = quiet();
    v.champion_kill_xp_level_1 = 30'000;  // more than the 280 a champion needs for level 2
    Game game(support::rules_from(v));
    support::step_with(game, {support::place_champion(0, -200.0f, 0.0f), support::place_champion(1, 200.0f, 0.0f)});
    REQUIRE(restore_edited(game, [](State& s) { s.champions[0].hp = s.champions[1].hp = 1'000; }) == "");
    support::step_with(game, {support::attack_champion(0), support::attack_champion(1)});
    run_until(game, 90, [&game] { return champion(game, 0).alive == 0; });
    for (std::size_t team = 0; team < TEAMS; ++team) {
        CAPTURE(team);
        CHECK(champion(game, team).alive == 0);
        CHECK(champion(game, team).kills == 1);
        CHECK(champion(game, team).gold == 30'000);
        CHECK(champion(game, team).xp == 30'000);
        CHECK(champion(game, team).level == 2);
        CHECK(champion(game, team).hp == 0);
    }
    CHECK(state_error(game.state(), game.rules()) == "");
    run_until(game, 400, [&game] { return champion(game, 0).alive == 1; });
    CHECK(champion(game, 0).hp == champion_level_stats(v, 2).max_hp);
}

TEST_CASE("what a kill pays follows the victim's level and the difference in levels") {
    const RulesetValues v = support::standard_rules().values();
    CHECK(kill_gold(v, 1) == 30'000);
    CHECK(kill_gold(v, 6) == 30'000);
    CHECK(kill_gold(v, 7) == 31'000);
    CHECK(kill_gold(v, 18) == 42'000);
    const std::int32_t at_5 = v.champion_kill_xp_level_5;
    CHECK(kill_xp(v, 50'000, 50'000) == at_5);
    CHECK(kill_xp(v, 50'000, 60'000) == at_5);           // one level of difference changes nothing
    CHECK(kill_xp(v, 50'000, 65'000) == at_5 / 10 * 9);  // half a level beyond it: 10% less
    CHECK(kill_xp(v, 50'000, 110'000) == at_5 / 10 * 4);  // the reduction stops at 60%
    CHECK(kill_xp(v, 50'000, 30'000) == at_5 / 10 * 12);
}
