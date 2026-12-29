// One tick of the simulation.
#pragma once

#include <array>
#include <cstdint>
#include <span>

#include "command.hpp"
#include "ruleset.hpp"
#include "state.hpp"

namespace lanesim {

// One minion kind's values in the units the tick works in.
struct KindTuning {
    float radius;             // attack ranges are measured to it
    float collision_radius;   // minions push apart inside it
    float attack_range;       // between the edges of attacker and target
    float acquisition_range;  // between centres
    float missile_per_tick;   // 0 for a kind that hits at once
    std::uint32_t attack_period;  // sub-ticks from the start of one attack to the start of the next
    std::uint32_t attack_windup;  // sub-ticks
    std::int32_t minion_bonus_share;
    std::int32_t tower_shot_share;
    std::int32_t tower_damage_share;
    std::int32_t xp;  // hundredths, to a champion in range when it dies
};

inline constexpr std::size_t MAX_SPEED_STEPS = 100;

// The ruleset's values converted once into the units the tick works in: distances per tick
// as floats, durations as sub-ticks. Derived from a Ruleset, so it is never stored in a snapshot.
struct Tuning {
    explicit Tuning(const RulesetValues& v);

    float spawn_x;
    float half_width;
    Vec2 outer_tower;  // team 1's position. Team 0's is the mirror image.
    Vec2 inner_tower;
    float march_lookahead;
    float separation_per_tick;
    std::array<float, MAX_SPEED_STEPS + 1> march_per_tick;  // by speed steps passed
    std::uint32_t speed_first_step;
    std::uint32_t speed_step_interval;
    std::uint32_t speed_max_steps;

    std::uint32_t wave_interval;
    std::uint32_t late_wave_interval;
    std::uint32_t late_interval_from;
    std::uint32_t minion_spacing;
    std::uint32_t late_siege_from;
    std::uint32_t siege_every;
    std::uint32_t late_siege_every;
    std::uint8_t melee_count;
    std::uint8_t late_siege_melee_count;
    std::uint8_t caster_count;

    std::uint32_t upgrade_first;
    std::uint32_t upgrade_interval;
    std::uint32_t retarget_interval;
    std::uint32_t grace_delay;
    std::int32_t grace_hp_share;
    std::int32_t grace_max_damage;

    std::array<KindTuning, MINION_KIND_SLOTS> kinds;  // the lane ruleset sets the first MINION_KINDS
    std::array<std::array<MinionStats, MAX_UPGRADES + 1>, MINION_KIND_SLOTS> stats;  // by [kind][upgrades]

    float tower_radius;
    float tower_attack_range;  // to the target's edge
    float tower_missile_per_tick;
    std::uint32_t tower_attack_period;
    std::uint32_t tower_attack_windup;
    std::uint32_t tower_armor_decay_from;
    std::int32_t tower_outer_hp;
    std::int32_t tower_armor;
    std::int32_t tower_armor_decay_per_minute;

    // Stage S3.
    RulesetValues values;  // for the formulas that depend on time or on a minion's upgrades
    float fountain_x;
    float fountain_radius;
    float champion_radius;
    float champion_attack_range;  // between the edges of attacker and target
    float champion_missile_per_tick;
    float xp_range;
    float help_range;
    float tower_switch_range;
    std::uint32_t recall_time;
    std::uint32_t fountain_heal_interval;
    std::uint32_t help_duration;
    std::uint32_t kill_credit;  // sub-ticks, 0 when kills pay nothing
    float kill_xp_range;
    std::uint32_t tower_ramp_reset;
    std::int32_t fountain_heal_share;
    std::int32_t fountain_mana_share;
    float orb_range;   // from the champion's centre to the centre of the area
    float orb_radius;
    std::uint32_t orb_delay;     // sub-ticks from the cast to the damage
    std::int32_t minion_champion_damage_share;
    std::int32_t tower_ramp_share;
    std::int32_t tower_ramp_max_steps;
    std::array<ChampionStats, CHAMPION_MAX_LEVEL + 1> champion;  // by level, without items. Entry 0 is unused.
};

// What this champion has now: its level's statistics and what its items add. Items add
// nothing to attacks, armor, magic resistance and timers, so code that needs only those
// reads Tuning::champion.
ChampionStats champion_stats(const Tuning& t, const Champion& c);

float per_tick(std::int32_t units_per_second);
std::uint32_t subticks(std::int32_t milliseconds);

// How many stat upgrades a minion that appears at `time` (sub-ticks) has.
std::uint8_t upgrades_at(const Tuning& t, std::uint32_t time);

// Advances `state` by one tick, or sets state.failure and leaves the tick number unchanged.
// `commands` must already have passed command_error. Allocates no memory.
void advance(State& state, const Tuning& tuning, std::span<const Command> commands);

}  // namespace lanesim
