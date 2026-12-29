// The Orb, mana and magic resistance (decision D-139).
#include <doctest/doctest.h>

#include "phases.hpp"
#include "support.hpp"

using namespace lanesim;

namespace {

constexpr std::uint32_t DELAY_TICKS = 18;  // 0.6 s

// Two champions 600 apart on an empty lane.
Game duel(const RulesetValues& v) {
    Game game(support::rules_from(v));
    support::step_with(game, {support::place_champion(0, -300.0f, 0.0f), support::place_champion(1, 300.0f, 0.0f)});
    return game;
}

bool refused(const Game& game, const Command& command) { return !command_error(command, game.rules(), game.state()).empty(); }

}  // namespace

TEST_CASE("the orb lands 0.6 s after the cast on what stands in the area then") {
    Game game = duel(support::no_waves());
    const std::int32_t full = game.state().champions[1].hp;
    support::step_with(game, {support::cast_orb(0, 300.0f, 0.0f)});
    CHECK(game.state().areas[0].alive == 1);
    support::run(game, DELAY_TICKS - 1);
    CHECK(game.state().champions[1].hp == full);
    support::run(game, 1);
    CHECK(game.state().areas[0].alive == 0);
    // 90 damage after 30 magic resistance is 69.23. The victim regenerates in the same tick.
    CHECK(full - game.state().champions[1].hp == doctest::Approx(6923).epsilon(0.002));
    CHECK(game.state().champions[1].champion_hit_at == (game.state().tick - 1) * SUBTICKS_PER_TICK);
}

TEST_CASE("a champion that walks out of the area in time takes nothing, and the edge counts to its radius") {
    Game walked = duel(support::no_waves());
    // Off-centre by 150, so 125 units to the edge are left, 12 ticks of walking.
    support::step_with(walked, {support::cast_orb(0, 300.0f, -150.0f), support::move(1, 300.0f, 600.0f)});
    support::run(walked, 30);
    CHECK(walked.state().champions[1].hp == walked.rules().values().champion_hp);

    for (const float offset : {274.0f, 276.0f}) {
        Game stood = duel(support::no_waves());
        support::step_with(stood, {support::cast_orb(0, 300.0f, offset)});
        support::run(stood, DELAY_TICKS);
        CHECK((stood.state().champions[1].hp < stood.rules().values().champion_hp) == (offset < 275.0f));
    }
}

TEST_CASE("the orb hits every enemy minion in the area, kills pay the caster, and nothing of its own team or a tower is hurt") {
    RulesetValues v = support::no_waves_no_upgrades();
    v.minion_move_speed = 1;  // they stay where they are placed
    v.minion_separation_speed = 0;
    v.caster_attack_range = v.melee_attack_range = 0;
    Game game(support::rules_from(v));
    support::step_with(game, {support::place_champion(0, -300.0f, 0.0f), support::place(1, MinionKind::Caster, 300.0f, 0.0f), support::place(1, MinionKind::Caster, 300.0f, 200.0f),
                              support::place(1, MinionKind::Caster, 300.0f, -500.0f), support::place(0, MinionKind::Caster, 200.0f, 0.0f)});
    support::step_with(game, {support::damage(1, 1, v.caster_hp - 5000)});  // 50 HP left: the orb kills it
    support::step_with(game, {support::cast_orb(0, 300.0f, 0.0f)});
    support::run(game, DELAY_TICKS);
    const State& s = game.state();
    CHECK(support::minion(s, 1, 1) == nullptr);
    CHECK(support::minion(s, 1, 2)->hp == v.caster_hp - 9000);
    CHECK(support::minion(s, 1, 3)->hp == v.caster_hp);
    CHECK(support::minion(s, 0, 1)->hp == v.caster_hp);
    CHECK(s.champions[0].creep_score == 1);
    CHECK(s.champions[0].gold == v.caster_gold);
    CHECK(s.champions[1].gold == 0);

    Game at_tower(support::rules_from(v));
    support::step_with(at_tower, {support::place_champion(0, static_cast<float>(v.lane_outer_tower_x) - 500.0f, 0.0f)});
    support::step_with(at_tower, {support::cast_orb(0, static_cast<float>(v.lane_outer_tower_x), -static_cast<float>(v.lane_outer_tower_y))});
    support::run(at_tower, DELAY_TICKS);
    CHECK(at_tower.state().towers[1][OUTER_TOWER].hp == v.tower_outer_hp);
}

TEST_CASE("a cast costs mana and starts the cooldown, and the engine refuses one that cannot be made") {
    Game game = duel(support::no_waves());
    const RulesetValues& v = game.rules().values();
    const Command cast = support::cast_orb(0, 300.0f, 0.0f);
    CHECK(!refused(game, cast));
    CHECK(refused(game, support::cast_orb(0, 501.0f, 0.0f)));  // 801 away
    support::step_with(game, {cast});
    CHECK(game.state().champions[0].mana <= v.champion_mana - v.orb_rank_1_mana + 10);
    CHECK(refused(game, cast));
    support::run(game, 208);
    CHECK(refused(game, cast));
    support::run(game, 1);  // 210 ticks after the cast's own
    CHECK(!refused(game, cast));

    // Without regeneration, 480 mana pays for twelve casts at 40.
    RulesetValues dry = support::no_waves();
    dry.champion_mana_regen = 0;
    Game spent = duel(dry);
    for (int i = 0; i < 12; ++i) {
        support::step_with(spent, {support::cast_orb(0, -300.0f, 300.0f)});
        support::run(spent, 209);
    }
    CHECK(spent.state().champions[0].mana == 0);
    CHECK(command_error(cast, spent.rules(), spent.state()) == "a champion casts an ability it has no mana for");

    Game unlearned = duel(support::without_orb(support::no_waves()));
    CHECK(command_error(cast, unlearned.rules(), unlearned.state()) == "a champion casts an ability it has not learned");
}

TEST_CASE("a cast leaves a walk and a windup as they are, and ends a recall") {
    Game walking = duel(support::no_waves());
    support::step_with(walking, {support::move(0, -900.0f, 0.0f)});
    support::step_with(walking, {support::cast_orb(0, 0.0f, 0.0f)});
    CHECK(walking.state().champions[0].order == Order::Move);

    Game attacking = duel(support::no_waves());
    support::step_with(attacking, {support::attack_champion(0)});
    support::run(attacking, 2);
    REQUIRE(attacking.state().champions[0].action == Action::WindingUp);
    const std::uint32_t ends = attacking.state().champions[0].windup_ends_at;
    support::step_with(attacking, {support::cast_orb(0, 0.0f, 0.0f)});
    CHECK(attacking.state().champions[0].windup_ends_at == ends);

    Game recalling = duel(support::no_waves());
    support::step_with(recalling, {support::recall(0)});
    support::step_with(recalling, {support::cast_orb(0, 0.0f, 0.0f)});
    CHECK(recalling.state().champions[0].order == Order::None);
    CHECK(recalling.state().champions[0].recall_ends_at == 0);
}

TEST_CASE("a hit by the orb turns the tower on the caster and does not call the minions for help") {
    const RulesetValues v = support::no_waves_no_upgrades();
    const float tower_x = static_cast<float>(v.lane_outer_tower_x);
    Game game(support::rules_from(v));
    // Both champions near team 1's outer tower, and a minion of team 0 that the tower shoots.
    support::step_with(game, {support::place_champion(0, tower_x - 600.0f, 0.0f), support::place_champion(1, tower_x, 0.0f), support::place(0, MinionKind::Siege, tower_x - 300.0f, 0.0f)});
    support::run(game, 2);
    REQUIRE(game.state().towers[1][OUTER_TOWER].target.kind == RefKind::Minion);
    support::step_with(game, {support::cast_orb(0, tower_x, 0.0f)});
    support::run(game, DELAY_TICKS + 1);
    CHECK(game.state().towers[1][OUTER_TOWER].target.kind == RefKind::Champion);
    CHECK(game.state().champions[0].help_until == 0);
}

TEST_CASE("ranks rise with the level, and off means that no level has one") {
    const RulesetValues v = support::standard_rules().values();
    const int ranks[] = {1, 1, 1, 2, 3, 3, 4, 4, 5, 5};
    for (std::int32_t level = 1; level <= 10; ++level) {
        CHECK(champion_level_stats(v, level).orb_rank == ranks[level - 1]);
    }
    CHECK(champion_level_stats(v, 9).orb_damage == 23000);
    CHECK(champion_level_stats(v, 9).orb_mana == 6000);
    CHECK(champion_level_stats(support::without_orb(v), CHAMPION_MAX_LEVEL).orb_rank == 0);

    std::string error;
    RulesetValues wrong = v;
    wrong.orb_rank_3_level = 3;
    CHECK(!Ruleset::from_values(wrong, error));
    CHECK(error == "a rank of the orb is learned before the rank below it");
    wrong = v;
    wrong.economy_item_slots = 0;  // no item can shorten the cooldown
    wrong.orb_cooldown_ms = v.orb_delay_ms + 33;
    CHECK(!Ruleset::from_values(wrong, error));
    wrong.orb_cooldown_ms = v.orb_delay_ms + 34;
    CHECK(Ruleset::from_values(wrong, error));
}

TEST_CASE("mana comes back over time, at the fountain and at a respawn, and a level adds its share") {
    RulesetValues v = support::no_waves();
    Game game = duel(v);
    support::step_with(game, {support::cast_orb(0, 0.0f, 0.0f)});
    const std::int32_t after = game.state().champions[0].mana;
    support::run(game, 150);
    CHECK(game.state().champions[0].mana == after + v.champion_mana_regen);

    support::step_with(game, {support::place_champion(0, -static_cast<float>(v.lane_fountain_x), 0.0f)});
    support::run(game, 60);
    CHECK(game.state().champions[0].mana == v.champion_mana);

    support::step_with(game, {support::place_champion(0, static_cast<float>(v.lane_fountain_x), 0.0f)});
    CHECK(game.state().champions[0].alive == 0);
    CHECK(game.state().champions[0].mana == 0);
    support::run(game, 301);
    CHECK(game.state().champions[0].alive == 1);
    CHECK(game.state().champions[0].mana == champion_level_stats(v, 1).max_mana);
}

TEST_CASE("an area still lands when its caster has died, and a kill by it is paid") {
    RulesetValues v = support::no_waves();
    v.champion_hp = 6000;  // one orb kills
    v.champion_hp_regen = 0;
    Game game = duel(v);
    support::step_with(game, {support::cast_orb(0, 300.0f, 0.0f), support::cast_orb(1, -300.0f, 0.0f)});
    support::run(game, 5);
    support::step_with(game, {support::place_champion(0, static_cast<float>(v.lane_fountain_x), 0.0f)});  // it dies there
    REQUIRE(game.state().champions[0].alive == 0);
    support::run(game, DELAY_TICKS);
    CHECK(game.state().champions[1].alive == 0);
    CHECK(game.state().champions[0].kills == 1);
    CHECK(game.state().champions[0].gold == v.champion_kill_gold);
}

TEST_CASE("a step refuses a cast beside another order, a placement or a new level of the same champion") {
    Game game = duel(support::no_waves());
    const Command cast = support::cast_orb(0, 0.0f, 0.0f);
    for (const Command& other : {support::stop(0), support::place_champion(0, 0.0f, 0.0f), support::set_level(0, 3), cast}) {
        for (const std::vector<Command>& pair : {std::vector<Command>{cast, other}, std::vector<Command>{other, cast}}) {
            CHECK(game.step(pair) == StepResult::InvalidCommand);
        }
    }
    CHECK(game.step(std::vector<Command>{cast, support::cast_orb(1, 0.0f, 0.0f)}) == StepResult::Advanced);
}

TEST_CASE("a snapshot with a damaged area, mana or cooldown is refused") {
    Game game = duel(support::no_waves());
    support::step_with(game, {support::cast_orb(0, 0.0f, 0.0f)});
    const State good = game.state();
    CHECK(state_error(good, game.rules()).empty());
    State bad = good;
    bad.champions[0].mana = -1;
    CHECK(!state_error(bad, game.rules()).empty());
    bad = good;
    bad.champions[0].orb_ready_at = 0;  // the next cast would write over the area
    CHECK(!state_error(bad, game.rules()).empty());
    bad = good;
    bad.areas[0].pos.x = 1e9f;
    CHECK(!state_error(bad, game.rules()).empty());
    bad = good;
    bad.areas[1].damage = 1;  // an empty area is all zero
    CHECK(!state_error(bad, game.rules()).empty());
}
