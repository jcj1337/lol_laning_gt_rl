#include "ruleset.hpp"

#include <algorithm>
#include <cstddef>
#include <span>

namespace lanesim {
namespace {

std::string canonical_text_of(const RulesetValues& values) {
    std::string text = "lanesim-ruleset\n";
    for (const RulesetField& field : RULESET_FIELDS) {
        text += field.key;
        text += '=';
        text += std::to_string(values.*field.member);
        text += '\n';
    }
    return text;
}

constexpr std::array<MinionKind, MINION_KINDS> ALL_KINDS{MinionKind::Melee, MinionKind::Caster, MinionKind::Siege};

// The first rule that ties several values together and does not hold, or an empty text.
std::string_view cross_field_error(const RulesetValues& v) {
    if (!(v.lane_outer_tower_x < v.lane_inner_tower_x && v.lane_inner_tower_x < v.lane_minion_spawn_x &&
          v.lane_minion_spawn_x < v.lane_fountain_x)) {
        return "lane positions must be ordered: outer tower, inner tower, minion spawn, fountain";
    }
    if (v.lane_outer_tower_y > v.lane_half_width || v.lane_inner_tower_y > v.lane_half_width) {
        return "a tower stands outside the lane";
    }
    const std::int32_t largest_wave = v.waves_melee_count + v.waves_caster_count + 1;
    if (largest_wave > static_cast<std::int32_t>(MINIONS_PER_TEAM)) {
        return "one wave is larger than a team's minion capacity";
    }
    if (v.waves_late_siege_melee_count > v.waves_melee_count) {
        return "a late siege wave cannot have more melee minions than an early wave";
    }
    // The spawner holds one wave at a time, so a wave must finish before the next begins.
    const std::int64_t wave_duration_ms = static_cast<std::int64_t>(largest_wave - 1) * v.waves_spacing_ms;
    if (wave_duration_ms >= std::min(v.waves_interval_ms, v.waves_late_interval_ms)) {
        return "a wave must finish spawning before the next wave starts";
    }
    for (const MinionKind kind : ALL_KINDS) {
        const MinionKindValues k = kind_values(v, kind);
        if (k.hp > k.hp_max || k.ad > k.ad_max) {
            return "a minion's starting HP or attack damage is above its maximum";
        }
        // One attack at a time: the windup ends before the next attack may begin.
        if (k.attack_windup_ms >= k.attack_period_ms) {
            return "a minion's attack windup must be shorter than its attack period";
        }
        if (k.collision_radius > k.radius) {
            return "a minion's collision radius cannot exceed its gameplay radius";
        }
    }
    if (v.tower_attack_windup_ms >= v.tower_attack_period_ms) {
        return "the tower's attack windup must be shorter than its attack period";
    }
    return {};
}

}  // namespace

MinionKindValues kind_values(const RulesetValues& v, MinionKind kind) {
    switch (kind) {
        case MinionKind::Melee:
            return {
                .radius = v.melee_radius,
                .collision_radius = v.melee_collision_radius,
                .hp = v.melee_hp,
                .hp_per_upgrade = v.melee_hp_per_upgrade,
                .hp_max = v.melee_hp_max,
                .ad = v.melee_ad,
                .ad_per_upgrade = v.melee_ad_per_upgrade,
                .ad_per_late_upgrade = v.melee_ad_per_late_upgrade,
                .ad_max = v.melee_ad_max,
                .armor_growth = v.melee_armor_growth,
                .armor_max = v.melee_armor_max,
                .attack_period_ms = v.melee_attack_period_ms,
                .attack_windup_ms = v.melee_attack_windup_ms,
                .attack_range = v.melee_attack_range,
                .acquisition_range = v.melee_acquisition_range,
                .missile_speed = v.melee_missile_speed,
                .minion_bonus_share = v.melee_minion_bonus_share,
                .tower_shot_share = v.melee_tower_shot_share,
                .tower_damage_share = v.melee_tower_damage_share,
            };
        case MinionKind::Caster:
            return {
                .radius = v.caster_radius,
                .collision_radius = v.caster_collision_radius,
                .hp = v.caster_hp,
                .hp_per_upgrade = v.caster_hp_per_upgrade,
                .hp_max = v.caster_hp_max,
                .ad = v.caster_ad,
                .ad_per_upgrade = v.caster_ad_per_upgrade,
                .ad_per_late_upgrade = v.caster_ad_per_late_upgrade,
                .ad_max = v.caster_ad_max,
                .armor_growth = v.caster_armor_growth,
                .armor_max = v.caster_armor_max,
                .attack_period_ms = v.caster_attack_period_ms,
                .attack_windup_ms = v.caster_attack_windup_ms,
                .attack_range = v.caster_attack_range,
                .acquisition_range = v.caster_acquisition_range,
                .missile_speed = v.caster_missile_speed,
                .minion_bonus_share = v.caster_minion_bonus_share,
                .tower_shot_share = v.caster_tower_shot_share,
                .tower_damage_share = v.caster_tower_damage_share,
            };
        case MinionKind::Siege:
            return {
                .radius = v.siege_radius,
                .collision_radius = v.siege_collision_radius,
                .hp = v.siege_hp,
                .hp_per_upgrade = v.siege_hp_per_upgrade,
                .hp_max = v.siege_hp_max,
                .ad = v.siege_ad,
                .ad_per_upgrade = v.siege_ad_per_upgrade,
                .ad_per_late_upgrade = v.siege_ad_per_late_upgrade,
                .ad_max = v.siege_ad_max,
                .armor_growth = v.siege_armor_growth,
                .armor_max = v.siege_armor_max,
                .attack_period_ms = v.siege_attack_period_ms,
                .attack_windup_ms = v.siege_attack_windup_ms,
                .attack_range = v.siege_attack_range,
                .acquisition_range = v.siege_acquisition_range,
                .missile_speed = v.siege_missile_speed,
                .minion_bonus_share = v.siege_minion_bonus_share,
                .tower_shot_share = v.siege_tower_shot_share,
                .tower_damage_share = v.siege_tower_damage_share,
            };
    }
    return {};
}

// 64-bit arithmetic inside, because an upgrade count times an increment can pass 32 bits
// for values at the edge of their allowed ranges.
MinionStats minion_stats(const RulesetValues& v, MinionKind kind, std::int32_t upgrades) {
    const MinionKindValues k = kind_values(v, kind);
    const std::int64_t n = upgrades;
    const std::int64_t early = std::min<std::int64_t>(n, v.minion_early_upgrades);
    const std::int64_t late = n - early;
    const std::int64_t hp = std::min<std::int64_t>(k.hp + n * k.hp_per_upgrade, k.hp_max);
    const std::int64_t ad = std::min<std::int64_t>(k.ad + early * k.ad_per_upgrade + late * k.ad_per_late_upgrade, k.ad_max);
    // The reference formula: growth times (n - 5)(n - 6) / 2 for upgrade n above 5, where 5
    // is the number of early upgrades. The product of two neighbours is always even.
    const std::int64_t armor = std::min<std::int64_t>(k.armor_growth * (late * (late - 1) / 2), k.armor_max);
    return {static_cast<std::int32_t>(hp), static_cast<std::int32_t>(ad), static_cast<std::int32_t>(armor)};
}

std::optional<Ruleset> Ruleset::from_values(const RulesetValues& values, std::string& error) {
    for (const RulesetField& field : RULESET_FIELDS) {
        const std::int32_t value = values.*field.member;
        if (value < field.min || value > field.max) {
            error = std::string(field.key) + " = " + std::to_string(value) + " is outside " + std::to_string(field.min) +
                    " to " + std::to_string(field.max);
            return std::nullopt;
        }
    }
    const std::string_view cross = cross_field_error(values);
    if (!cross.empty()) {
        error = cross;
        return std::nullopt;
    }
    const std::string text = canonical_text_of(values);
    return Ruleset(values, hash_bytes(std::as_bytes(std::span(text))));
}

std::string Ruleset::canonical_text() const { return canonical_text_of(values_); }

}  // namespace lanesim
