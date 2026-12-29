// Long games, random rulesets and random command streams: the engine never crashes, never
// breaks an invariant, never loses a minion, never lets a unit attack faster than its attack
// speed, and reports a full lane or a full sky as a failure.
#include <algorithm>
#include <stdexcept>
#include <string>

#include <doctest/doctest.h>

#include "census.hpp"
#include "support.hpp"

using namespace lanesim;

namespace {

// The value with this key, such as "caster.radius".
std::int32_t& field(RulesetValues& v, const std::string& key) {
    for (const RulesetField& f : RULESET_FIELDS) {
        if (f.key == key) {
            return v.*f.member;
        }
    }
    throw std::runtime_error("no ruleset field " + key);
}

// Random values for one minion kind ("melee", "caster" or "siege") that respect the rules
// tying them together: a collision radius inside the radius, a windup shorter than the
// period, starting values under their caps.
void randomize_kind(support::Rng& rng, RulesetValues& v, const std::string& kind) {
    const auto at = [&v, &kind](const char* name) -> std::int32_t& { return field(v, kind + "." + name); };
    at("radius") = rng.between(5, 200);
    at("collision_radius") = rng.between(1, at("radius"));
    at("hp") = rng.between(100, 200'000);
    at("hp_per_upgrade") = rng.between(0, 5000);
    at("hp_max") = at("hp") + rng.between(0, 300'000);
    at("ad") = rng.between(0, 20'000);
    at("ad_per_upgrade") = rng.between(0, 500);
    at("ad_per_late_upgrade") = rng.between(0, 1000);
    at("ad_max") = at("ad") + rng.between(0, 20'000);
    at("armor_growth") = rng.between(0, 2000);
    at("armor_max") = rng.between(0, 100'000);
    at("attack_period_ms") = rng.between(100, 3000);
    at("attack_windup_ms") = rng.between(0, at("attack_period_ms") - 1);
    at("attack_range") = rng.between(0, 900);
    at("acquisition_range") = rng.between(1, 1200);
    // No missile, a missile that hardly moves, or an ordinary one.
    const std::int32_t missile = rng.between(0, 5);
    at("missile_speed") = missile == 0 ? 0 : missile == 1 ? rng.between(1, 30) : rng.between(100, 3000);
    at("minion_bonus_share") = rng.between(0, 2000);
    at("tower_shot_share") = rng.between(0, 10'000);
    at("tower_damage_share") = rng.between(0, 20'000);
}

RulesetValues random_values(support::Rng& rng) {
    RulesetValues v = support::standard_rules().values();
    v.lane_half_width = rng.between(100, 1500);
    v.lane_outer_tower_x = rng.between(200, 3000);
    v.lane_outer_tower_y = rng.between(0, v.lane_half_width);
    v.lane_inner_tower_x = v.lane_outer_tower_x + rng.between(100, 3000);
    v.lane_inner_tower_y = rng.between(0, v.lane_half_width);
    v.lane_minion_spawn_x = v.lane_inner_tower_x + rng.between(100, 5000);
    v.lane_fountain_x = v.lane_minion_spawn_x + 1000;
    v.lane_fountain_radius = rng.between(1, 999);

    v.minion_help_range = rng.between(0, 2000);
    v.minion_help_duration_ms = rng.between(0, 6000);
    v.minion_champion_damage_share = rng.between(0, 20'000);
    v.champion_radius = rng.between(5, 200);
    v.champion_move_speed = rng.between(50, 2000);
    v.champion_attack_range = rng.between(0, 900);
    v.champion_missile_speed = rng.between(1, 4000);
    v.champion_hp = rng.between(100, 200'000);
    v.champion_hp_per_level = rng.between(0, 20'000);
    v.champion_hp_regen = rng.between(0, 5000);
    v.champion_ad = rng.between(0, 30'000);
    v.champion_armor = rng.between(0, 200'000);
    v.champion_attack_speed = rng.between(200, 3000);
    v.champion_attack_windup_share = rng.between(0, 9000);
    v.champion_xp_first_level = rng.between(100, 60'000);
    v.champion_xp_range = rng.between(0, 3000);
    v.champion_recall_ms = rng.between(0, 12'000);
    v.champion_respawn_level_1_ms = rng.between(1, 20'000);
    v.champion_fountain_heal_share = rng.between(0, 1000);
    v.tower_ad = rng.between(0, 30'000);
    v.tower_ad_max = v.tower_ad + rng.between(0, 30'000);
    v.tower_ramp_share = rng.between(0, 10'000);
    v.tower_ramp_max_steps = rng.between(0, 6);
    v.tower_ramp_reset_ms = rng.between(0, 10'000);
    v.tower_champion_switch_range = rng.between(0, 3000);

    v.waves_first_spawn_ms = rng.between(0, 5000);
    v.waves_melee_count = rng.between(0, 12);
    v.waves_late_siege_melee_count = rng.between(0, v.waves_melee_count);
    v.waves_caster_count = rng.between(0, 12);
    v.waves_spacing_ms = rng.between(0, 400);
    // Longer than the largest wave takes to spawn, as the ruleset requires.
    const std::int32_t wave_ms = (v.waves_melee_count + v.waves_caster_count) * v.waves_spacing_ms;
    v.waves_interval_ms = wave_ms + rng.between(1000, 20'000);
    v.waves_late_interval_ms = wave_ms + rng.between(1000, 20'000);
    v.waves_late_interval_from_ms = rng.between(0, 120'000);
    v.waves_siege_every = rng.between(1, 5);
    v.waves_late_siege_every = rng.between(1, 5);
    v.waves_late_siege_from_ms = rng.between(0, 120'000);

    v.minion_move_speed = rng.between(50, 2000);
    v.minion_move_speed_step = rng.between(0, 200);
    v.minion_move_speed_first_step_ms = rng.between(0, 60'000);
    v.minion_move_speed_step_interval_ms = rng.between(1000, 60'000);
    v.minion_move_speed_max_steps = rng.between(0, 10);
    v.minion_upgrade_first_ms = rng.between(0, 60'000);
    v.minion_upgrade_interval_ms = rng.between(1000, 60'000);
    v.minion_early_upgrades = rng.between(0, 10);
    v.minion_retarget_interval_ms = rng.between(1, 5000);
    v.minion_separation_speed = rng.between(0, 2000);
    v.minion_march_lookahead = rng.between(1, 2000);
    v.minion_grace_hp_share = rng.between(0, 10'000);
    v.minion_grace_ms = rng.between(0, 200);
    v.minion_grace_max_damage = rng.between(0, 50'000);

    randomize_kind(rng, v, "melee");
    randomize_kind(rng, v, "caster");
    randomize_kind(rng, v, "siege");

    v.tower_radius = rng.between(1, 300);
    v.tower_outer_hp = rng.between(100, 2'000'000);
    v.tower_armor = rng.between(0, 200'000);
    v.tower_armor_decay_from_ms = rng.between(0, 120'000);
    v.tower_armor_decay_per_minute = rng.between(0, 100'000);
    v.tower_attack_period_ms = rng.between(100, 3000);
    v.tower_attack_windup_ms = rng.between(0, v.tower_attack_period_ms - 1);
    v.tower_attack_range = rng.between(1, 2000);
    v.tower_missile_speed = rng.between(1, 5000);

    v.orb_range = rng.between(0, 2000);
    v.orb_radius = rng.between(0, 1000);
    v.orb_delay_ms = rng.between(0, 2000);
    v.orb_ability_power_share = rng.between(0, 20'000);
    v.economy_starting_gold = rng.between(0, 500'000);
    v.economy_passive_gold = rng.between(0, 20'000);
    v.economy_passive_gold_start_ms = rng.between(0, 60'000);
    v.economy_item_slots = rng.between(0, 6);
    std::int32_t most_haste = 0;
    for (ItemValues& item : v.items) {
        item.hp = rng.between(0, 1) * rng.between(0, 50'000);
        item.mana = rng.between(0, 1) * rng.between(0, 50'000);
        item.mana_regen = rng.between(0, 1000);
        item.ability_power = rng.between(0, 20'000);
        item.haste = rng.between(0, 30);
        item.move_speed = rng.between(0, 100);
        most_haste = std::max(most_haste, item.haste * v.economy_item_slots);
    }
    // Longer than the delay by a tick whatever the caster owns, as the ruleset requires.
    v.orb_cooldown_ms = (v.orb_delay_ms + rng.between(34, 3000)) * (100 + most_haste) / 100 + 1;
    v.orb_rank_1_damage = rng.between(0, 100'000);
    v.champion_mana_regen = rng.between(0, 60'000);
    return v;
}

struct Outcome {
    Failure failure;
    std::uint64_t departed;
    std::uint64_t attacks_timed;
    std::uint64_t champion_attacks_timed;
    bool outer_tower_fell;
};

// Plays one game and checks every invariant after every step. `commands_for` gives the
// commands of each step from the state before it.
template <typename CommandsFor>
Outcome play_checked(Game& game, int ticks, CommandsFor commands_for) {
    support::Census census(game.rules());
    for (int t = 0; t < ticks; ++t) {
        const State before = game.state();
        const std::vector<Command> commands = commands_for(before);
        const StepResult result = game.step(commands);
        REQUIRE(result != StepResult::InvalidCommand);
        REQUIRE(state_error(game.state(), game.rules()) == "");
        REQUIRE(census.check_step(before, game.state(), commands, result) == "");
        if (result == StepResult::Failed) {
            // A failure is one of the two capacities, and that capacity is in fact used up.
            const State& s = game.state();
            if (s.failure == Failure::MinionCapacity) {
                REQUIRE(std::max(support::living_minions(s, 0), support::living_minions(s, 1)) == MINIONS_PER_TEAM);
            } else {
                REQUIRE(s.failure == Failure::ProjectileCapacity);
                REQUIRE(std::max(support::living_projectiles(s, 0), support::living_projectiles(s, 1)) == PROJECTILES_PER_TEAM);
            }
            REQUIRE(s.tick == before.tick);
            break;
        }
    }
    REQUIRE(census.everyone_accounted_for(game.state()));
    const bool fell = game.state().towers[0][OUTER_TOWER].alive == 0 || game.state().towers[1][OUTER_TOWER].alive == 0;
    return {game.state().failure, census.departed(), census.attacks_timed(), census.champion_attacks_timed(), fell};
}

}  // namespace

TEST_CASE("the standard game keeps every invariant for 30 minutes, and no unit attacks faster than its attack speed") {
    Game game(support::standard_rules());
    const Outcome outcome = play_checked(game, 30 * 60 * 30, [](const State&) { return std::vector<Command>{}; });
    CHECK(outcome.failure == Failure::None);
    // The checks must have had something to check.
    CHECK(outcome.departed > 100);
    CHECK(outcome.attacks_timed > 1000);
}

TEST_CASE("the scripted scene keeps every invariant for 20 minutes") {
    Game game(support::standard_rules());
    support::Rng rng(41);
    const Outcome outcome = play_checked(game, 30 * 60 * 20, [&rng](const State& state) { return support::scene_commands(rng, state); });
    CHECK(outcome.failure == Failure::None);
    CHECK(outcome.departed > 100);
    CHECK(outcome.attacks_timed > 1000);
    CHECK(outcome.champion_attacks_timed > 100);
    CHECK(game.state().champions[0].creep_score + game.state().champions[1].creep_score > 5);
}

// One quarter of the random games. Each quarter has its own seed and its own test case, so that CTest runs the four
// side by side: under the WebAssembly sanitizers the whole takes more than five minutes.
void play_random_games(std::uint64_t seed) {
    support::Rng rng(seed);
    int minion_capacity = 0;
    int projectile_capacity = 0;
    int ran_through = 0;
    int towers_fell = 0;
    int casts = 0;
    int purchases = 0;
    std::uint64_t departed = 0;
    for (int trial = 0; trial < 16; ++trial) {
        const RulesetValues values = random_values(rng);
        CAPTURE(trial);
        Game game(support::rules_from(values));
        const Outcome outcome = play_checked(game, 4000, [&rng, &values, &game, &casts, &purchases](const State& state) {
            std::vector<Command> commands;
            if (rng.between(0, 9) == 0) {
                commands.push_back(support::random_place(rng, values.lane_minion_spawn_x, values.lane_half_width));
            }
            if (rng.between(0, 14) == 0) {
                for (const Command& c : support::random_hand_tool(rng, state)) {
                    commands.push_back(c);
                }
            }
            if (rng.between(0, 5) == 0) {
                for (const Command& c : support::random_champion_order(rng, state, values.lane_fountain_x, values.lane_half_width)) {
                    commands.push_back(c);
                }
            }
            support::drop_attacks_on_tooled_minions(commands);
            // The scene draws casts and purchases for the standard values. A random ruleset may refuse one.
            std::erase_if(commands, [&game, &state, &casts, &purchases](const Command& c) {
                const bool drawn = c.tag == CommandTag::CastOrb || c.tag == CommandTag::BuyItem;
                const bool refused = drawn && !command_error(c, game.rules(), state).empty();
                purchases += c.tag == CommandTag::BuyItem && !refused ? 1 : 0;
                casts += c.tag == CommandTag::CastOrb && !refused ? 1 : 0;
                return refused;
            });
            return commands;
        });
        minion_capacity += outcome.failure == Failure::MinionCapacity ? 1 : 0;
        projectile_capacity += outcome.failure == Failure::ProjectileCapacity ? 1 : 0;
        ran_through += outcome.failure == Failure::None ? 1 : 0;
        towers_fell += outcome.outer_tower_fell ? 1 : 0;
        departed += outcome.departed;
    }
    // Every quarter must exercise every outcome, or this test proves less than it says.
    CHECK(casts > 100);
    CHECK(purchases > 5);
    CHECK(minion_capacity >= 1);
    CHECK(projectile_capacity >= 1);
    CHECK(ran_through >= 1);
    CHECK(towers_fell >= 1);
    CHECK(departed > 1000);
}

TEST_CASE("random rulesets and random commands keep every invariant, and a capacity that runs out is reported, part 1") { play_random_games(2026); }
TEST_CASE("random rulesets and random commands keep every invariant, and a capacity that runs out is reported, part 2") { play_random_games(2027); }
TEST_CASE("random rulesets and random commands keep every invariant, and a capacity that runs out is reported, part 3") { play_random_games(2030); }
TEST_CASE("random rulesets and random commands keep every invariant, and a capacity that runs out is reported, part 4") { play_random_games(2032); }

TEST_CASE("placing a 49th minion fails the game instead of dropping the minion") {
    Game game(support::rules_from(support::no_waves()));
    for (std::size_t i = 0; i < MINIONS_PER_TEAM; ++i) {
        const Command c = support::place(1, MinionKind::Melee, 0.0f, 0.0f);
        REQUIRE(game.step(std::span(&c, 1)) == StepResult::Advanced);
    }
    CHECK(support::living_minions(game.state(), 1) == MINIONS_PER_TEAM);
    const Command one_more = support::place(1, MinionKind::Melee, 0.0f, 0.0f);
    CHECK(game.step(std::span(&one_more, 1)) == StepResult::Failed);
    CHECK(game.state().failure == Failure::MinionCapacity);
    CHECK(support::living_minions(game.state(), 1) == MINIONS_PER_TEAM);
    CHECK(game.step() == StepResult::Failed);
}

TEST_CASE("a 65th missile fails the game instead of dropping the attack") {
    // Caster missiles that cover one unit per second never arrive in this test.
    RulesetValues v = support::no_waves();
    v.caster_missile_speed = 1;
    v.minion_separation_speed = 0;  // the casters stay on one spot, all in range
    Game game(support::rules_from(v));
    std::vector<Command> commands{support::place(1, MinionKind::Siege, 300.0f, 0.0f)};
    for (int i = 0; i < 40; ++i) {
        commands.push_back(support::place(0, MinionKind::Caster, -300.0f, 0.0f));
    }
    REQUIRE(game.step(commands) == StepResult::Advanced);
    StepResult result = StepResult::Advanced;
    while (result == StepResult::Advanced && game.state().tick < 300) {
        result = game.step();
        REQUIRE(state_error(game.state(), game.rules()) == "");
    }
    // Forty launches in the step from tick 15. The second volley, 1.499 s later, in the step
    // from tick 60, has room for 24 more.
    CHECK(result == StepResult::Failed);
    CHECK(game.state().failure == Failure::ProjectileCapacity);
    CHECK(game.state().tick == 60);
    CHECK(support::living_projectiles(game.state(), 0) == PROJECTILES_PER_TEAM);
    CHECK(support::living_minions(game.state(), 0) == 40);
    const Digest failed = game.digest();
    CHECK(game.step() == StepResult::Failed);
    CHECK(game.digest() == failed);
}
