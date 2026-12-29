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

// One item. It gives its statistics for as long as a champion owns it.
struct ItemValues {
    std::int32_t cost;           // hundredths of gold, its components included
    std::int32_t hp;             // hundredths
    std::int32_t mana;           // hundredths
    std::int32_t mana_regen;     // hundredths per five seconds
    std::int32_t ability_power;  // hundredths
    std::int32_t haste;          // 100 of it halves a cooldown
    std::int32_t move_speed;     // units per second
    // The number of the item it is built from, counted from 1, or 0 for none. A component
    // comes earlier in the list, so a chain of components always ends.
    std::int32_t component_1;
    std::int32_t component_2;
    std::int32_t most_owned;  // how many a champion may own, 0 for no limit
};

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
    // Stage S3: champions, gold and experience, and what towers and minions do to champions.
    std::int32_t lane_fountain_radius;
    std::int32_t minion_help_range;
    std::int32_t minion_help_duration_ms;
    std::int32_t minion_champion_damage_share;
    std::int32_t melee_gold;
    std::int32_t caster_gold;
    std::int32_t siege_gold;
    std::int32_t melee_gold_per_upgrade;
    std::int32_t caster_gold_per_upgrade;
    std::int32_t siege_gold_per_upgrade;
    std::int32_t melee_gold_max;
    std::int32_t caster_gold_max;
    std::int32_t siege_gold_max;
    std::int32_t melee_xp;
    std::int32_t caster_xp;
    std::int32_t siege_xp;
    std::int32_t tower_ad;
    std::int32_t tower_ad_per_step;
    std::int32_t tower_ad_first_step_ms;
    std::int32_t tower_ad_step_interval_ms;
    std::int32_t tower_ad_max;
    std::int32_t tower_inner_ad;
    std::int32_t tower_inner_ad_per_step;
    std::int32_t tower_inner_ad_first_step_ms;
    std::int32_t tower_inner_ad_max;
    std::int32_t tower_ramp_share;
    std::int32_t tower_ramp_max_steps;
    std::int32_t tower_ramp_reset_ms;
    std::int32_t tower_champion_switch_range;
    std::int32_t champion_radius;
    std::int32_t champion_move_speed;
    std::int32_t champion_attack_range;
    std::int32_t champion_missile_speed;
    std::int32_t champion_hp;
    std::int32_t champion_hp_per_level;
    std::int32_t champion_hp_regen;
    std::int32_t champion_hp_regen_per_level;
    std::int32_t champion_ad;
    std::int32_t champion_ad_per_level;
    std::int32_t champion_armor;
    std::int32_t champion_armor_per_level;
    std::int32_t champion_attack_speed;
    std::int32_t champion_attack_speed_ratio;
    std::int32_t champion_attack_speed_per_level;
    std::int32_t champion_attack_windup_share;
    std::int32_t champion_growth_base_share;
    std::int32_t champion_growth_step_share;
    std::int32_t champion_xp_first_level;
    std::int32_t champion_xp_level_step;
    std::int32_t champion_xp_range;
    std::int32_t champion_recall_ms;
    std::int32_t champion_fountain_heal_share;
    std::int32_t champion_fountain_heal_interval_ms;
    std::int32_t champion_respawn_level_1_ms;
    std::int32_t champion_respawn_level_2_ms;
    std::int32_t champion_respawn_level_3_ms;
    std::int32_t champion_respawn_level_4_ms;
    std::int32_t champion_respawn_level_5_ms;
    std::int32_t champion_respawn_level_6_ms;
    std::int32_t champion_respawn_level_7_ms;
    std::int32_t champion_respawn_level_8_ms;
    std::int32_t champion_respawn_level_9_ms;
    std::int32_t champion_respawn_level_10_ms;
    std::int32_t champion_respawn_level_11_ms;
    std::int32_t champion_respawn_level_12_ms;
    std::int32_t champion_respawn_level_13_ms;
    std::int32_t champion_respawn_level_14_ms;
    std::int32_t champion_respawn_level_15_ms;
    std::int32_t champion_respawn_level_16_ms;
    std::int32_t champion_respawn_level_17_ms;
    std::int32_t champion_respawn_level_18_ms;

    // Kill economics. A credit time of zero pays nobody for a kill, and an experience range of
    // zero leaves only the champion with the credit.
    std::int32_t champion_kill_gold;
    std::int32_t champion_kill_gold_per_level;
    std::int32_t champion_kill_gold_flat_levels;
    std::int32_t champion_kill_credit_ms;
    std::int32_t champion_kill_xp_level_1;
    std::int32_t champion_kill_xp_level_2;
    std::int32_t champion_kill_xp_level_3;
    std::int32_t champion_kill_xp_level_4;
    std::int32_t champion_kill_xp_level_5;
    std::int32_t champion_kill_xp_level_6;
    std::int32_t champion_kill_xp_level_7;
    std::int32_t champion_kill_xp_level_8;
    std::int32_t champion_kill_xp_level_9;
    std::int32_t champion_kill_xp_level_10;
    std::int32_t champion_kill_xp_level_11;
    std::int32_t champion_kill_xp_level_12;
    std::int32_t champion_kill_xp_level_13;
    std::int32_t champion_kill_xp_level_14;
    std::int32_t champion_kill_xp_level_15;
    std::int32_t champion_kill_xp_level_16;
    std::int32_t champion_kill_xp_level_17;
    std::int32_t champion_kill_xp_level_18;
    std::int32_t champion_kill_xp_range;
    std::int32_t champion_kill_xp_level_share;
    std::int32_t champion_kill_xp_least_share;

    // Stage F1: mana, magic resistance and the Orb.
    std::int32_t champion_mana;
    std::int32_t champion_mana_per_level;
    std::int32_t champion_mana_regen;
    std::int32_t champion_mana_regen_per_level;
    std::int32_t champion_magic_resist;
    std::int32_t champion_magic_resist_per_level;
    std::int32_t champion_fountain_mana_share;
    std::int32_t orb_range;
    std::int32_t orb_radius;
    std::int32_t orb_delay_ms;
    std::int32_t orb_cooldown_ms;
    std::int32_t orb_rank_1_level;
    std::int32_t orb_rank_2_level;
    std::int32_t orb_rank_3_level;
    std::int32_t orb_rank_4_level;
    std::int32_t orb_rank_5_level;
    std::int32_t orb_rank_1_damage;
    std::int32_t orb_rank_2_damage;
    std::int32_t orb_rank_3_damage;
    std::int32_t orb_rank_4_damage;
    std::int32_t orb_rank_5_damage;
    std::int32_t orb_rank_1_mana;
    std::int32_t orb_rank_2_mana;
    std::int32_t orb_rank_3_mana;
    std::int32_t orb_rank_4_mana;
    std::int32_t orb_rank_5_mana;

    // Stage F1.5: ability power on the Orb, and money to spend.
    std::int32_t orb_ability_power_share;
    std::int32_t economy_starting_gold;
    std::int32_t economy_passive_gold;
    std::int32_t economy_passive_gold_start_ms;
    std::int32_t economy_item_slots;

    std::array<ItemValues, ITEMS> items;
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

inline constexpr std::array<RulesetField, 225> RULESET_FIELDS{{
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
    {"lane.fountain_radius", &RulesetValues::lane_fountain_radius, 1, 100'000},
    {"minion.help_range", &RulesetValues::minion_help_range, 0, 100'000},
    {"minion.help_duration_ms", &RulesetValues::minion_help_duration_ms, 0, MAX_DURATION_MS},
    {"minion.champion_damage_share", &RulesetValues::minion_champion_damage_share, 0, 100'000},
    {"melee.gold", &RulesetValues::melee_gold, 0, 100'000'000},
    {"caster.gold", &RulesetValues::caster_gold, 0, 100'000'000},
    {"siege.gold", &RulesetValues::siege_gold, 0, 100'000'000},
    {"melee.gold_per_upgrade", &RulesetValues::melee_gold_per_upgrade, 0, 100'000'000},
    {"caster.gold_per_upgrade", &RulesetValues::caster_gold_per_upgrade, 0, 100'000'000},
    {"siege.gold_per_upgrade", &RulesetValues::siege_gold_per_upgrade, 0, 100'000'000},
    {"melee.gold_max", &RulesetValues::melee_gold_max, 0, 100'000'000},
    {"caster.gold_max", &RulesetValues::caster_gold_max, 0, 100'000'000},
    {"siege.gold_max", &RulesetValues::siege_gold_max, 0, 100'000'000},
    {"melee.xp", &RulesetValues::melee_xp, 0, 100'000'000},
    {"caster.xp", &RulesetValues::caster_xp, 0, 100'000'000},
    {"siege.xp", &RulesetValues::siege_xp, 0, 100'000'000},
    {"tower.ad", &RulesetValues::tower_ad, 0, 100'000'000},
    {"tower.ad_per_step", &RulesetValues::tower_ad_per_step, 0, 100'000'000},
    {"tower.ad_first_step_ms", &RulesetValues::tower_ad_first_step_ms, 0, MAX_DURATION_MS},
    {"tower.ad_step_interval_ms", &RulesetValues::tower_ad_step_interval_ms, 1000, MAX_DURATION_MS},
    {"tower.ad_max", &RulesetValues::tower_ad_max, 0, 100'000'000},
    {"tower.inner_ad", &RulesetValues::tower_inner_ad, 0, 100'000'000},
    {"tower.inner_ad_per_step", &RulesetValues::tower_inner_ad_per_step, 0, 100'000'000},
    {"tower.inner_ad_first_step_ms", &RulesetValues::tower_inner_ad_first_step_ms, 0, MAX_DURATION_MS},
    {"tower.inner_ad_max", &RulesetValues::tower_inner_ad_max, 0, 100'000'000},
    {"tower.ramp_share", &RulesetValues::tower_ramp_share, 0, 100'000},
    {"tower.ramp_max_steps", &RulesetValues::tower_ramp_max_steps, 0, 100},
    {"tower.ramp_reset_ms", &RulesetValues::tower_ramp_reset_ms, 0, MAX_DURATION_MS},
    {"tower.champion_switch_range", &RulesetValues::tower_champion_switch_range, 0, 100'000},
    {"champion.radius", &RulesetValues::champion_radius, 1, 500},
    {"champion.move_speed", &RulesetValues::champion_move_speed, 1, 5000},
    {"champion.attack_range", &RulesetValues::champion_attack_range, 0, 10'000},
    {"champion.missile_speed", &RulesetValues::champion_missile_speed, 1, 100'000},
    {"champion.hp", &RulesetValues::champion_hp, 100, 10'000'000},
    {"champion.hp_per_level", &RulesetValues::champion_hp_per_level, 0, 1'000'000},
    {"champion.hp_regen", &RulesetValues::champion_hp_regen, 0, 60'000},
    {"champion.hp_regen_per_level", &RulesetValues::champion_hp_regen_per_level, 0, 60'000},
    {"champion.ad", &RulesetValues::champion_ad, 0, 10'000'000},
    {"champion.ad_per_level", &RulesetValues::champion_ad_per_level, 0, 1'000'000},
    {"champion.armor", &RulesetValues::champion_armor, 0, 10'000'000},
    {"champion.armor_per_level", &RulesetValues::champion_armor_per_level, 0, 1'000'000},
    {"champion.attack_speed", &RulesetValues::champion_attack_speed, 100, 10'000},
    {"champion.attack_speed_ratio", &RulesetValues::champion_attack_speed_ratio, 0, 10'000},
    {"champion.attack_speed_per_level", &RulesetValues::champion_attack_speed_per_level, 0, 2'000},
    {"champion.attack_windup_share", &RulesetValues::champion_attack_windup_share, 0, 9999},
    {"champion.growth_base_share", &RulesetValues::champion_growth_base_share, 0, 20'000},
    {"champion.growth_step_share", &RulesetValues::champion_growth_step_share, 0, 2'000},
    {"champion.xp_first_level", &RulesetValues::champion_xp_first_level, 100, 10'000'000},
    {"champion.xp_level_step", &RulesetValues::champion_xp_level_step, 0, 1'000'000},
    {"champion.xp_range", &RulesetValues::champion_xp_range, 0, 100'000},
    {"champion.recall_ms", &RulesetValues::champion_recall_ms, 0, MAX_DURATION_MS},
    {"champion.fountain_heal_share", &RulesetValues::champion_fountain_heal_share, 0, 10'000},
    {"champion.fountain_heal_interval_ms", &RulesetValues::champion_fountain_heal_interval_ms, 1, MAX_DURATION_MS},
    {"champion.respawn_level_1_ms", &RulesetValues::champion_respawn_level_1_ms, 1, MAX_DURATION_MS},
    {"champion.respawn_level_2_ms", &RulesetValues::champion_respawn_level_2_ms, 1, MAX_DURATION_MS},
    {"champion.respawn_level_3_ms", &RulesetValues::champion_respawn_level_3_ms, 1, MAX_DURATION_MS},
    {"champion.respawn_level_4_ms", &RulesetValues::champion_respawn_level_4_ms, 1, MAX_DURATION_MS},
    {"champion.respawn_level_5_ms", &RulesetValues::champion_respawn_level_5_ms, 1, MAX_DURATION_MS},
    {"champion.respawn_level_6_ms", &RulesetValues::champion_respawn_level_6_ms, 1, MAX_DURATION_MS},
    {"champion.respawn_level_7_ms", &RulesetValues::champion_respawn_level_7_ms, 1, MAX_DURATION_MS},
    {"champion.respawn_level_8_ms", &RulesetValues::champion_respawn_level_8_ms, 1, MAX_DURATION_MS},
    {"champion.respawn_level_9_ms", &RulesetValues::champion_respawn_level_9_ms, 1, MAX_DURATION_MS},
    {"champion.respawn_level_10_ms", &RulesetValues::champion_respawn_level_10_ms, 1, MAX_DURATION_MS},
    {"champion.respawn_level_11_ms", &RulesetValues::champion_respawn_level_11_ms, 1, MAX_DURATION_MS},
    {"champion.respawn_level_12_ms", &RulesetValues::champion_respawn_level_12_ms, 1, MAX_DURATION_MS},
    {"champion.respawn_level_13_ms", &RulesetValues::champion_respawn_level_13_ms, 1, MAX_DURATION_MS},
    {"champion.respawn_level_14_ms", &RulesetValues::champion_respawn_level_14_ms, 1, MAX_DURATION_MS},
    {"champion.respawn_level_15_ms", &RulesetValues::champion_respawn_level_15_ms, 1, MAX_DURATION_MS},
    {"champion.respawn_level_16_ms", &RulesetValues::champion_respawn_level_16_ms, 1, MAX_DURATION_MS},
    {"champion.respawn_level_17_ms", &RulesetValues::champion_respawn_level_17_ms, 1, MAX_DURATION_MS},
    {"champion.respawn_level_18_ms", &RulesetValues::champion_respawn_level_18_ms, 1, MAX_DURATION_MS},
    {"champion.kill_gold", &RulesetValues::champion_kill_gold, 0, 100'000'000},
    {"champion.kill_gold_per_level", &RulesetValues::champion_kill_gold_per_level, 0, 1'000'000},
    {"champion.kill_gold_flat_levels", &RulesetValues::champion_kill_gold_flat_levels, 1, CHAMPION_MAX_LEVEL},
    {"champion.kill_credit_ms", &RulesetValues::champion_kill_credit_ms, 0, MAX_DURATION_MS},
    {"champion.kill_xp_level_1", &RulesetValues::champion_kill_xp_level_1, 0, 100'000'000},
    {"champion.kill_xp_level_2", &RulesetValues::champion_kill_xp_level_2, 0, 100'000'000},
    {"champion.kill_xp_level_3", &RulesetValues::champion_kill_xp_level_3, 0, 100'000'000},
    {"champion.kill_xp_level_4", &RulesetValues::champion_kill_xp_level_4, 0, 100'000'000},
    {"champion.kill_xp_level_5", &RulesetValues::champion_kill_xp_level_5, 0, 100'000'000},
    {"champion.kill_xp_level_6", &RulesetValues::champion_kill_xp_level_6, 0, 100'000'000},
    {"champion.kill_xp_level_7", &RulesetValues::champion_kill_xp_level_7, 0, 100'000'000},
    {"champion.kill_xp_level_8", &RulesetValues::champion_kill_xp_level_8, 0, 100'000'000},
    {"champion.kill_xp_level_9", &RulesetValues::champion_kill_xp_level_9, 0, 100'000'000},
    {"champion.kill_xp_level_10", &RulesetValues::champion_kill_xp_level_10, 0, 100'000'000},
    {"champion.kill_xp_level_11", &RulesetValues::champion_kill_xp_level_11, 0, 100'000'000},
    {"champion.kill_xp_level_12", &RulesetValues::champion_kill_xp_level_12, 0, 100'000'000},
    {"champion.kill_xp_level_13", &RulesetValues::champion_kill_xp_level_13, 0, 100'000'000},
    {"champion.kill_xp_level_14", &RulesetValues::champion_kill_xp_level_14, 0, 100'000'000},
    {"champion.kill_xp_level_15", &RulesetValues::champion_kill_xp_level_15, 0, 100'000'000},
    {"champion.kill_xp_level_16", &RulesetValues::champion_kill_xp_level_16, 0, 100'000'000},
    {"champion.kill_xp_level_17", &RulesetValues::champion_kill_xp_level_17, 0, 100'000'000},
    {"champion.kill_xp_level_18", &RulesetValues::champion_kill_xp_level_18, 0, 100'000'000},
    {"champion.kill_xp_range", &RulesetValues::champion_kill_xp_range, 0, 100'000},
    {"champion.kill_xp_level_share", &RulesetValues::champion_kill_xp_level_share, 0, 10'000},
    {"champion.kill_xp_least_share", &RulesetValues::champion_kill_xp_least_share, 0, 10'000},
    {"champion.mana", &RulesetValues::champion_mana, 0, 10'000'000},
    {"champion.mana_per_level", &RulesetValues::champion_mana_per_level, 0, 1'000'000},
    {"champion.mana_regen", &RulesetValues::champion_mana_regen, 0, 60'000},
    {"champion.mana_regen_per_level", &RulesetValues::champion_mana_regen_per_level, 0, 60'000},
    {"champion.magic_resist", &RulesetValues::champion_magic_resist, 0, 10'000'000},
    {"champion.magic_resist_per_level", &RulesetValues::champion_magic_resist_per_level, 0, 1'000'000},
    {"champion.fountain_mana_share", &RulesetValues::champion_fountain_mana_share, 0, 10'000},
    {"orb.range", &RulesetValues::orb_range, 0, 10'000},
    {"orb.radius", &RulesetValues::orb_radius, 0, 5'000},
    {"orb.delay_ms", &RulesetValues::orb_delay_ms, 0, MAX_DURATION_MS},
    {"orb.cooldown_ms", &RulesetValues::orb_cooldown_ms, 0, MAX_DURATION_MS},
    {"orb.rank_1_level", &RulesetValues::orb_rank_1_level, 1, CHAMPION_MAX_LEVEL + 1},
    {"orb.rank_2_level", &RulesetValues::orb_rank_2_level, 1, CHAMPION_MAX_LEVEL + 1},
    {"orb.rank_3_level", &RulesetValues::orb_rank_3_level, 1, CHAMPION_MAX_LEVEL + 1},
    {"orb.rank_4_level", &RulesetValues::orb_rank_4_level, 1, CHAMPION_MAX_LEVEL + 1},
    {"orb.rank_5_level", &RulesetValues::orb_rank_5_level, 1, CHAMPION_MAX_LEVEL + 1},
    {"orb.rank_1_damage", &RulesetValues::orb_rank_1_damage, 0, 10'000'000},
    {"orb.rank_2_damage", &RulesetValues::orb_rank_2_damage, 0, 10'000'000},
    {"orb.rank_3_damage", &RulesetValues::orb_rank_3_damage, 0, 10'000'000},
    {"orb.rank_4_damage", &RulesetValues::orb_rank_4_damage, 0, 10'000'000},
    {"orb.rank_5_damage", &RulesetValues::orb_rank_5_damage, 0, 10'000'000},
    {"orb.rank_1_mana", &RulesetValues::orb_rank_1_mana, 0, 10'000'000},
    {"orb.rank_2_mana", &RulesetValues::orb_rank_2_mana, 0, 10'000'000},
    {"orb.rank_3_mana", &RulesetValues::orb_rank_3_mana, 0, 10'000'000},
    {"orb.rank_4_mana", &RulesetValues::orb_rank_4_mana, 0, 10'000'000},
    {"orb.rank_5_mana", &RulesetValues::orb_rank_5_mana, 0, 10'000'000},
    {"orb.ability_power_share", &RulesetValues::orb_ability_power_share, 0, 100'000},
    {"economy.starting_gold", &RulesetValues::economy_starting_gold, 0, 100'000'000},
    {"economy.passive_gold", &RulesetValues::economy_passive_gold, 0, 100'000},
    {"economy.passive_gold_start_ms", &RulesetValues::economy_passive_gold_start_ms, 0, MAX_DURATION_MS},
    {"economy.item_slots", &RulesetValues::economy_item_slots, 0, 6},
}};

// The items, in the order of their numbers. The ruleset file holds one table per item, such as
// [item.dorans_ring], with the fields below. A field that a table leaves out is 0.
inline constexpr std::array<std::string_view, ITEMS> ITEM_KEYS{"amplifying_tome", "sapphire_crystal", "ruby_crystal",
                                                                "boots", "dorans_ring", "lost_chapter", "needlessly_large_rod", "ludens_echo"};

struct ItemField {
    std::string_view key;
    std::int32_t ItemValues::* member;
    std::int32_t min;
    std::int32_t max;
};
inline constexpr std::array<ItemField, 10> ITEM_FIELDS{{
    {"cost", &ItemValues::cost, 1, 100'000'000},
    {"hp", &ItemValues::hp, 0, 10'000'000},
    {"mana", &ItemValues::mana, 0, 10'000'000},
    {"mana_regen", &ItemValues::mana_regen, 0, 60'000},
    {"ability_power", &ItemValues::ability_power, 0, 1'000'000},
    {"haste", &ItemValues::haste, 0, 100},
    {"move_speed", &ItemValues::move_speed, 0, 500},
    {"component_1", &ItemValues::component_1, 0, static_cast<std::int32_t>(ITEMS)},
    {"component_2", &ItemValues::component_2, 0, static_cast<std::int32_t>(ITEMS)},
    {"most_owned", &ItemValues::most_owned, 0, 6},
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
// The gold a minion of a kind pays the champion that kills it. Hundredths.
std::int32_t minion_gold(const RulesetValues& v, MinionKind kind, std::int32_t upgrades);
// The experience a minion of a kind gives. Hundredths.
std::int32_t minion_xp(const RulesetValues& v, MinionKind kind);

// All values in one row, first those of RULESET_FIELDS and then those of each item. The key of
// an item's value is such as "item.boots.cost".
inline constexpr std::size_t RULE_COUNT = RULESET_FIELDS.size() + ITEMS * ITEM_FIELDS.size();
std::string rule_key(std::size_t index);
std::int32_t rule_value(const RulesetValues& v, std::size_t index);

// What a champion has at a level, from 1 to CHAMPION_MAX_LEVEL.
struct ChampionStats {
    std::int32_t max_hp;         // hundredths
    std::int32_t attack_damage;  // hundredths
    std::int32_t armor;          // thousandths
    std::int32_t regen_per_5s;   // hundredths
    std::int32_t xp_for_next;    // hundredths: the total that reaches the next level. The largest int at the last level.
    std::uint32_t attack_period;  // sub-ticks from the start of one attack to the start of the next
    std::uint32_t attack_windup;  // sub-ticks
    std::uint32_t respawn;        // sub-ticks from death to respawn
    std::int32_t max_mana;           // hundredths
    std::int32_t mana_regen_per_5s;  // hundredths
    std::int32_t magic_resist;       // thousandths
    // The Orb at the rank this level gives. Rank 0 means not learned, with no damage and no cost.
    std::uint8_t orb_rank;
    std::int32_t orb_damage;  // hundredths, before magic resistance
    std::int32_t orb_mana;    // hundredths
    std::uint32_t orb_cooldown;  // sub-ticks from one cast to the next
    std::int32_t ability_power;  // hundredths. A level gives none.
    std::int32_t move_speed;     // units per second
};
ChampionStats champion_level_stats(const RulesetValues& v, std::int32_t level);
// The Orb's cooldown with this much ability haste, in sub-ticks.
std::uint32_t cooldown_with_haste(const RulesetValues& v, std::int32_t haste);
// `level_stats` with what these items add to it.
ChampionStats with_items(ChampionStats level_stats, const RulesetValues& v, const ItemCounts& items);
// No champion casts an Orb with more damage than this: the last level with every slot full.
std::int32_t largest_orb_damage(const RulesetValues& v);

// The gold every champion has been given by a time in sub-ticks: what it starts with, and
// the steady income. Hundredths. What it earned by killing is not in it.
std::int64_t given_gold(const RulesetValues& v, std::uint32_t time);

// What buying an item costs a champion that owns `items`, and what it owns afterwards. An
// owned component is used up and its price taken off, and so are the parts of a component
// it does not own.
struct Purchase {
    std::int32_t price;  // hundredths
    ItemCounts items;
    bool fits;  // false when it would leave more items than slots, or more of this item than allowed
};
Purchase purchase(const RulesetValues& v, const ItemCounts& items, std::size_t item);
// What the champion credited with a kill is paid, by the level of the champion that died. Hundredths.
std::int32_t kill_gold(const RulesetValues& v, std::int32_t victim_level);
// The experience a champion's death gives the enemy champion. Hundredths. The levels are exact:
// 30000 is level 3 and nothing more, 35000 is halfway from level 3 to level 4.
std::int32_t kill_xp(const RulesetValues& v, std::int32_t victim_exact_level, std::int32_t killer_exact_level);

// A tower's attack damage against champions at a time in sub-ticks. Hundredths.
std::int32_t tower_attack_damage(const RulesetValues& v, std::size_t slot, std::uint32_t time);

// Every member of RulesetValues has a row in RULESET_FIELDS, and every member of ItemValues one in ITEM_FIELDS. A member without one would never be read from a file.
static_assert(sizeof(ItemValues) == ITEM_FIELDS.size() * sizeof(std::int32_t));
static_assert(sizeof(RulesetValues) == RULE_COUNT * sizeof(std::int32_t));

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
