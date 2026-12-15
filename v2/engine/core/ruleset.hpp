// The ruleset: every constant of the game, as validated values with a hash.
//
// RulesetValues is the plain list of numbers. RULESET_FIELDS names each one once, with its
// allowed range. The TOML reader, the range check and the hash all walk that one table, so
// a new constant is added in two places only: a member here and a row in the table.
//
// Ruleset is a RulesetValues that passed every check. A Game accepts only a Ruleset, so the
// tick never has to ask whether a value makes sense.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "digest.hpp"
#include "types.hpp"

namespace lanesim {

// Units: distances in world units, times in milliseconds, speeds in units per second, HP
// and damage in hundredths, armor in thousandths, shares in ten-thousandths.
struct RulesetValues {
    // [lane]
    std::int32_t lane_half_width;
    std::int32_t lane_outer_tower_x;
    std::int32_t lane_outer_tower_y;
    std::int32_t lane_inner_tower_x;
    std::int32_t lane_inner_tower_y;
    std::int32_t lane_minion_spawn_x;
    std::int32_t lane_fountain_x;

    // [waves]
    std::int32_t waves_first_spawn_ms;
    std::int32_t waves_interval_ms;
    std::int32_t waves_late_interval_ms;
    std::int32_t waves_late_interval_from_ms;
    std::int32_t waves_spacing_ms;
    std::int32_t waves_melee_count;
    std::int32_t waves_caster_count;
    std::int32_t waves_siege_every;
    std::int32_t waves_late_siege_every;
    std::int32_t waves_late_siege_from_ms;
    std::int32_t waves_late_siege_melee_count;

    // [minion]
    std::int32_t minion_move_speed;
    std::int32_t minion_move_speed_step;
    std::int32_t minion_move_speed_first_step_ms;
    std::int32_t minion_move_speed_step_interval_ms;
    std::int32_t minion_move_speed_max_steps;
    std::int32_t minion_upgrade_first_ms;
    std::int32_t minion_upgrade_interval_ms;
    std::int32_t minion_early_upgrades;
    std::int32_t minion_retarget_interval_ms;
    std::int32_t minion_separation_speed;
    std::int32_t minion_march_lookahead;
    std::int32_t minion_grace_hp_share;
    std::int32_t minion_grace_ms;
    std::int32_t minion_grace_max_damage;

    // [melee]
    std::int32_t melee_radius;

    // [caster]
    std::int32_t caster_radius;

    // [siege]
    std::int32_t siege_radius;

    // [melee]
    std::int32_t melee_collision_radius;

    // [caster]
    std::int32_t caster_collision_radius;

    // [siege]
    std::int32_t siege_collision_radius;

    // [melee]
    std::int32_t melee_hp;

    // [caster]
    std::int32_t caster_hp;

    // [siege]
    std::int32_t siege_hp;

    // [melee]
    std::int32_t melee_hp_per_upgrade;

    // [caster]
    std::int32_t caster_hp_per_upgrade;

    // [siege]
    std::int32_t siege_hp_per_upgrade;

    // [melee]
    std::int32_t melee_hp_max;

    // [caster]
    std::int32_t caster_hp_max;

    // [siege]
    std::int32_t siege_hp_max;

    // [melee]
    std::int32_t melee_ad;

    // [caster]
    std::int32_t caster_ad;

    // [siege]
    std::int32_t siege_ad;

    // [melee]
    std::int32_t melee_ad_per_upgrade;

    // [caster]
    std::int32_t caster_ad_per_upgrade;

    // [siege]
    std::int32_t siege_ad_per_upgrade;

    // [melee]
    std::int32_t melee_ad_per_late_upgrade;

    // [caster]
    std::int32_t caster_ad_per_late_upgrade;

    // [siege]
    std::int32_t siege_ad_per_late_upgrade;

    // [melee]
    std::int32_t melee_ad_max;

    // [caster]
    std::int32_t caster_ad_max;

    // [siege]
    std::int32_t siege_ad_max;

    // [melee]
    std::int32_t melee_armor_growth;

    // [caster]
    std::int32_t caster_armor_growth;

    // [siege]
    std::int32_t siege_armor_growth;

    // [melee]
    std::int32_t melee_armor_max;

    // [caster]
    std::int32_t caster_armor_max;

    // [siege]
    std::int32_t siege_armor_max;

    // [melee]
    std::int32_t melee_attack_period_ms;

    // [caster]
    std::int32_t caster_attack_period_ms;

    // [siege]
    std::int32_t siege_attack_period_ms;

    // [melee]
    std::int32_t melee_attack_windup_ms;

    // [caster]
    std::int32_t caster_attack_windup_ms;

    // [siege]
    std::int32_t siege_attack_windup_ms;

    // [melee]
    std::int32_t melee_attack_range;

    // [caster]
    std::int32_t caster_attack_range;

    // [siege]
    std::int32_t siege_attack_range;

    // [melee]
    std::int32_t melee_acquisition_range;

    // [caster]
    std::int32_t caster_acquisition_range;

    // [siege]
    std::int32_t siege_acquisition_range;

    // [melee]
    std::int32_t melee_missile_speed;

    // [caster]
    std::int32_t caster_missile_speed;

    // [siege]
    std::int32_t siege_missile_speed;

    // [melee]
    std::int32_t melee_minion_bonus_share;

    // [caster]
    std::int32_t caster_minion_bonus_share;

    // [siege]
    std::int32_t siege_minion_bonus_share;

    // [melee]
    std::int32_t melee_tower_shot_share;

    // [caster]
    std::int32_t caster_tower_shot_share;

    // [siege]
    std::int32_t siege_tower_shot_share;

    // [melee]
    std::int32_t melee_tower_damage_share;

    // [caster]
    std::int32_t caster_tower_damage_share;

    // [siege]
    std::int32_t siege_tower_damage_share;

    // [tower]
    std::int32_t tower_radius;
    std::int32_t tower_outer_hp;
    std::int32_t tower_armor;
    std::int32_t tower_armor_decay_from_ms;
    std::int32_t tower_armor_decay_per_minute;
    std::int32_t tower_attack_period_ms;
    std::int32_t tower_attack_windup_ms;
    std::int32_t tower_attack_range;
    std::int32_t tower_missile_speed;
};

struct RulesetField {
    std::string_view key;                  // the TOML table that holds the value, such as "lane.half_width"
    std::int32_t RulesetValues::* member;  // which member of RulesetValues it fills
    std::int32_t min;
    std::int32_t max;
};

inline constexpr std::int32_t MAX_DURATION_MS = 3'600'000;

// The latest time a timer can hold is the last tick plus one longest duration. It must fit in 32 bits.
static_assert(std::uint64_t{MAX_TICK} * SUBTICKS_PER_TICK + std::uint64_t{MAX_DURATION_MS} * SUBTICKS_PER_MS < (std::uint64_t{1} << 32));

inline constexpr std::array<RulesetField, 98> RULESET_FIELDS{{
    {"lane.half_width", &RulesetValues::lane_half_width, 1, 100'000},
    {"lane.outer_tower_x", &RulesetValues::lane_outer_tower_x, 1, 1'000'000},
    {"lane.outer_tower_y", &RulesetValues::lane_outer_tower_y, 0, 100'000},
    {"lane.inner_tower_x", &RulesetValues::lane_inner_tower_x, 1, 1'000'000},
    {"lane.inner_tower_y", &RulesetValues::lane_inner_tower_y, 0, 100'000},
    {"lane.minion_spawn_x", &RulesetValues::lane_minion_spawn_x, 1, 1'000'000},
    {"lane.fountain_x", &RulesetValues::lane_fountain_x, 1, 1'000'000},
    {"waves.first_spawn_ms", &RulesetValues::waves_first_spawn_ms, 0, MAX_DURATION_MS},
    {"waves.interval_ms", &RulesetValues::waves_interval_ms, 1'000, MAX_DURATION_MS},
    {"waves.late_interval_ms", &RulesetValues::waves_late_interval_ms, 1'000, MAX_DURATION_MS},
    {"waves.late_interval_from_ms", &RulesetValues::waves_late_interval_from_ms, 0, MAX_DURATION_MS},
    {"waves.spacing_ms", &RulesetValues::waves_spacing_ms, 0, MAX_DURATION_MS},
    {"waves.melee_count", &RulesetValues::waves_melee_count, 0, 16},
    {"waves.caster_count", &RulesetValues::waves_caster_count, 0, 16},
    {"waves.siege_every", &RulesetValues::waves_siege_every, 1, 1'000'000},
    {"waves.late_siege_every", &RulesetValues::waves_late_siege_every, 1, 1'000'000},
    {"waves.late_siege_from_ms", &RulesetValues::waves_late_siege_from_ms, 0, MAX_DURATION_MS},
    {"waves.late_siege_melee_count", &RulesetValues::waves_late_siege_melee_count, 0, 16},
    {"minion.move_speed", &RulesetValues::minion_move_speed, 1, 5'000},
    {"minion.move_speed_step", &RulesetValues::minion_move_speed_step, 0, 1'000},
    {"minion.move_speed_first_step_ms", &RulesetValues::minion_move_speed_first_step_ms, 0, MAX_DURATION_MS},
    {"minion.move_speed_step_interval_ms", &RulesetValues::minion_move_speed_step_interval_ms, 1'000, MAX_DURATION_MS},
    {"minion.move_speed_max_steps", &RulesetValues::minion_move_speed_max_steps, 0, 100},
    {"minion.upgrade_first_ms", &RulesetValues::minion_upgrade_first_ms, 0, MAX_DURATION_MS},
    {"minion.upgrade_interval_ms", &RulesetValues::minion_upgrade_interval_ms, 1'000, MAX_DURATION_MS},
    {"minion.early_upgrades", &RulesetValues::minion_early_upgrades, 0, 255},
    {"minion.retarget_interval_ms", &RulesetValues::minion_retarget_interval_ms, 1, MAX_DURATION_MS},
    {"minion.separation_speed", &RulesetValues::minion_separation_speed, 0, 5'000},
    {"minion.march_lookahead", &RulesetValues::minion_march_lookahead, 1, 100'000},
    {"minion.grace_hp_share", &RulesetValues::minion_grace_hp_share, 0, 10'000},
    {"minion.grace_ms", &RulesetValues::minion_grace_ms, 0, MAX_DURATION_MS},
    {"minion.grace_max_damage", &RulesetValues::minion_grace_max_damage, 0, 100'000'000},
    {"melee.radius", &RulesetValues::melee_radius, 1, 500},
    {"caster.radius", &RulesetValues::caster_radius, 1, 500},
    {"siege.radius", &RulesetValues::siege_radius, 1, 500},
    {"melee.collision_radius", &RulesetValues::melee_collision_radius, 1, 500},
    {"caster.collision_radius", &RulesetValues::caster_collision_radius, 1, 500},
    {"siege.collision_radius", &RulesetValues::siege_collision_radius, 1, 500},
    {"melee.hp", &RulesetValues::melee_hp, 100, 100'000'000},
    {"caster.hp", &RulesetValues::caster_hp, 100, 100'000'000},
    {"siege.hp", &RulesetValues::siege_hp, 100, 100'000'000},
    {"melee.hp_per_upgrade", &RulesetValues::melee_hp_per_upgrade, 0, 100'000'000},
    {"caster.hp_per_upgrade", &RulesetValues::caster_hp_per_upgrade, 0, 100'000'000},
    {"siege.hp_per_upgrade", &RulesetValues::siege_hp_per_upgrade, 0, 100'000'000},
    {"melee.hp_max", &RulesetValues::melee_hp_max, 100, 100'000'000},
    {"caster.hp_max", &RulesetValues::caster_hp_max, 100, 100'000'000},
    {"siege.hp_max", &RulesetValues::siege_hp_max, 100, 100'000'000},
    {"melee.ad", &RulesetValues::melee_ad, 0, 100'000'000},
    {"caster.ad", &RulesetValues::caster_ad, 0, 100'000'000},
    {"siege.ad", &RulesetValues::siege_ad, 0, 100'000'000},
    {"melee.ad_per_upgrade", &RulesetValues::melee_ad_per_upgrade, 0, 100'000'000},
    {"caster.ad_per_upgrade", &RulesetValues::caster_ad_per_upgrade, 0, 100'000'000},
    {"siege.ad_per_upgrade", &RulesetValues::siege_ad_per_upgrade, 0, 100'000'000},
    {"melee.ad_per_late_upgrade", &RulesetValues::melee_ad_per_late_upgrade, 0, 100'000'000},
    {"caster.ad_per_late_upgrade", &RulesetValues::caster_ad_per_late_upgrade, 0, 100'000'000},
    {"siege.ad_per_late_upgrade", &RulesetValues::siege_ad_per_late_upgrade, 0, 100'000'000},
    {"melee.ad_max", &RulesetValues::melee_ad_max, 0, 100'000'000},
    {"caster.ad_max", &RulesetValues::caster_ad_max, 0, 100'000'000},
    {"siege.ad_max", &RulesetValues::siege_ad_max, 0, 100'000'000},
    {"melee.armor_growth", &RulesetValues::melee_armor_growth, 0, 100'000},
    {"caster.armor_growth", &RulesetValues::caster_armor_growth, 0, 100'000},
    {"siege.armor_growth", &RulesetValues::siege_armor_growth, 0, 100'000},
    {"melee.armor_max", &RulesetValues::melee_armor_max, 0, 10'000'000},
    {"caster.armor_max", &RulesetValues::caster_armor_max, 0, 10'000'000},
    {"siege.armor_max", &RulesetValues::siege_armor_max, 0, 10'000'000},
    {"melee.attack_period_ms", &RulesetValues::melee_attack_period_ms, 1, MAX_DURATION_MS},
    {"caster.attack_period_ms", &RulesetValues::caster_attack_period_ms, 1, MAX_DURATION_MS},
    {"siege.attack_period_ms", &RulesetValues::siege_attack_period_ms, 1, MAX_DURATION_MS},
    {"melee.attack_windup_ms", &RulesetValues::melee_attack_windup_ms, 0, MAX_DURATION_MS},
    {"caster.attack_windup_ms", &RulesetValues::caster_attack_windup_ms, 0, MAX_DURATION_MS},
    {"siege.attack_windup_ms", &RulesetValues::siege_attack_windup_ms, 0, MAX_DURATION_MS},
    {"melee.attack_range", &RulesetValues::melee_attack_range, 0, 10'000},
    {"caster.attack_range", &RulesetValues::caster_attack_range, 0, 10'000},
    {"siege.attack_range", &RulesetValues::siege_attack_range, 0, 10'000},
    {"melee.acquisition_range", &RulesetValues::melee_acquisition_range, 1, 10'000},
    {"caster.acquisition_range", &RulesetValues::caster_acquisition_range, 1, 10'000},
    {"siege.acquisition_range", &RulesetValues::siege_acquisition_range, 1, 10'000},
    {"melee.missile_speed", &RulesetValues::melee_missile_speed, 0, 100'000},
    {"caster.missile_speed", &RulesetValues::caster_missile_speed, 0, 100'000},
    {"siege.missile_speed", &RulesetValues::siege_missile_speed, 0, 100'000},
    {"melee.minion_bonus_share", &RulesetValues::melee_minion_bonus_share, 0, 10'000},
    {"caster.minion_bonus_share", &RulesetValues::caster_minion_bonus_share, 0, 10'000},
    {"siege.minion_bonus_share", &RulesetValues::siege_minion_bonus_share, 0, 10'000},
    {"melee.tower_shot_share", &RulesetValues::melee_tower_shot_share, 0, 10'000},
    {"caster.tower_shot_share", &RulesetValues::caster_tower_shot_share, 0, 10'000},
    {"siege.tower_shot_share", &RulesetValues::siege_tower_shot_share, 0, 10'000},
    {"melee.tower_damage_share", &RulesetValues::melee_tower_damage_share, 0, 100'000},
    {"caster.tower_damage_share", &RulesetValues::caster_tower_damage_share, 0, 100'000},
    {"siege.tower_damage_share", &RulesetValues::siege_tower_damage_share, 0, 100'000},
    {"tower.radius", &RulesetValues::tower_radius, 1, 1'000},
    {"tower.outer_hp", &RulesetValues::tower_outer_hp, 100, 2'000'000'000},
    {"tower.armor", &RulesetValues::tower_armor, 0, 10'000'000},
    {"tower.armor_decay_from_ms", &RulesetValues::tower_armor_decay_from_ms, 0, MAX_DURATION_MS},
    {"tower.armor_decay_per_minute", &RulesetValues::tower_armor_decay_per_minute, 0, 10'000'000},
    {"tower.attack_period_ms", &RulesetValues::tower_attack_period_ms, 1, MAX_DURATION_MS},
    {"tower.attack_windup_ms", &RulesetValues::tower_attack_windup_ms, 0, MAX_DURATION_MS},
    {"tower.attack_range", &RulesetValues::tower_attack_range, 1, 10'000},
    {"tower.missile_speed", &RulesetValues::tower_missile_speed, 1, 100'000},
}};

// The values of one minion kind, so that code can treat the three kinds alike.
struct MinionKindValues {
    std::int32_t radius;
    std::int32_t collision_radius;
    std::int32_t hp;
    std::int32_t hp_per_upgrade;
    std::int32_t hp_max;
    std::int32_t ad;
    std::int32_t ad_per_upgrade;
    std::int32_t ad_per_late_upgrade;
    std::int32_t ad_max;
    std::int32_t armor_growth;
    std::int32_t armor_max;
    std::int32_t attack_period_ms;
    std::int32_t attack_windup_ms;
    std::int32_t attack_range;
    std::int32_t acquisition_range;
    std::int32_t missile_speed;
    std::int32_t minion_bonus_share;
    std::int32_t tower_shot_share;
    std::int32_t tower_damage_share;
};
MinionKindValues kind_values(const RulesetValues& v, MinionKind kind);

// What a minion of a kind has after a number of stat upgrades.
struct MinionStats {
    std::int32_t max_hp;         // hundredths
    std::int32_t attack_damage;  // hundredths
    std::int32_t armor;          // thousandths
};
MinionStats minion_stats(const RulesetValues& v, MinionKind kind, std::int32_t upgrades);

// Every member of RulesetValues has a row in RULESET_FIELDS. A member without one would never be read from a file.
static_assert(sizeof(RulesetValues) == RULESET_FIELDS.size() * sizeof(std::int32_t));

class Ruleset {
public:
    // Checks every range in RULESET_FIELDS and the rules that tie values together.
    // Returns nothing and writes the reason into `error` when a check fails.
    static std::optional<Ruleset> from_values(const RulesetValues& values, std::string& error);

    const RulesetValues& values() const { return values_; }

    // BLAKE3 of canonical_text(). It depends on the values only, never on how the TOML file
    // was written, so line endings, comments and source notes cannot change it.
    const Digest& hash() const { return hash_; }

    // One "key=value" line per field, in table order.
    std::string canonical_text() const;

private:
    Ruleset(const RulesetValues& values, const Digest& hash) : values_(values), hash_(hash) {}

    RulesetValues values_;
    Digest hash_;
};

}  // namespace lanesim
