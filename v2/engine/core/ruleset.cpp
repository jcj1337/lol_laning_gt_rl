#include "ruleset.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <span>

namespace lanesim {

// The Orb's cooldown in sub-ticks. The reference game's rule: haste h lets a champion cast
// (100 + h) / 100 times as often, and haste above 500 counts as 500.
std::uint32_t cooldown_with_haste(const RulesetValues& v, std::int32_t haste) {
    constexpr std::int32_t MOST_HASTE = 500;
    return static_cast<std::uint32_t>(std::int64_t{v.orb_cooldown_ms} * SUBTICKS_PER_MS * 100 / (100 + std::min(haste, MOST_HASTE)));
}

namespace {

std::string canonical_text_of(const RulesetValues& values) {
    std::string text = "lanesim-ruleset\n";
    for (std::size_t index = 0; index < RULE_COUNT; ++index) {
        text += rule_key(index);
        text += '=';
        text += std::to_string(rule_value(values, index));
        text += '\n';
    }
    return text;
}

constexpr std::array<MinionKind, MINION_KINDS> ALL_KINDS{MinionKind::Melee, MinionKind::Caster, MinionKind::Siege};

// The respawn times by level, as pointers to the members that hold them, so that code can
// index them. A "pointer to member" names a field of a struct without naming an object.
constexpr std::array<std::int32_t RulesetValues::*, CHAMPION_MAX_LEVEL> RESPAWN_MS{
    &RulesetValues::champion_respawn_level_1_ms,  &RulesetValues::champion_respawn_level_2_ms,  &RulesetValues::champion_respawn_level_3_ms,
    &RulesetValues::champion_respawn_level_4_ms,  &RulesetValues::champion_respawn_level_5_ms,  &RulesetValues::champion_respawn_level_6_ms,
    &RulesetValues::champion_respawn_level_7_ms,  &RulesetValues::champion_respawn_level_8_ms,  &RulesetValues::champion_respawn_level_9_ms,
    &RulesetValues::champion_respawn_level_10_ms, &RulesetValues::champion_respawn_level_11_ms, &RulesetValues::champion_respawn_level_12_ms,
    &RulesetValues::champion_respawn_level_13_ms, &RulesetValues::champion_respawn_level_14_ms, &RulesetValues::champion_respawn_level_15_ms,
    &RulesetValues::champion_respawn_level_16_ms, &RulesetValues::champion_respawn_level_17_ms, &RulesetValues::champion_respawn_level_18_ms};

constexpr std::array<std::int32_t RulesetValues::*, CHAMPION_MAX_LEVEL> KILL_XP{
    &RulesetValues::champion_kill_xp_level_1, &RulesetValues::champion_kill_xp_level_2, &RulesetValues::champion_kill_xp_level_3,
    &RulesetValues::champion_kill_xp_level_4, &RulesetValues::champion_kill_xp_level_5, &RulesetValues::champion_kill_xp_level_6,
    &RulesetValues::champion_kill_xp_level_7, &RulesetValues::champion_kill_xp_level_8, &RulesetValues::champion_kill_xp_level_9,
    &RulesetValues::champion_kill_xp_level_10, &RulesetValues::champion_kill_xp_level_11, &RulesetValues::champion_kill_xp_level_12,
    &RulesetValues::champion_kill_xp_level_13, &RulesetValues::champion_kill_xp_level_14, &RulesetValues::champion_kill_xp_level_15,
    &RulesetValues::champion_kill_xp_level_16, &RulesetValues::champion_kill_xp_level_17, &RulesetValues::champion_kill_xp_level_18};

// The Orb by rank, from rank 1: the champion level that gives the rank, its damage and its cost.
constexpr std::array<std::int32_t RulesetValues::*, ORB_MAX_RANK> ORB_LEVEL{
    &RulesetValues::orb_rank_1_level, &RulesetValues::orb_rank_2_level, &RulesetValues::orb_rank_3_level,
    &RulesetValues::orb_rank_4_level, &RulesetValues::orb_rank_5_level};
constexpr std::array<std::int32_t RulesetValues::*, ORB_MAX_RANK> ORB_DAMAGE{
    &RulesetValues::orb_rank_1_damage, &RulesetValues::orb_rank_2_damage, &RulesetValues::orb_rank_3_damage,
    &RulesetValues::orb_rank_4_damage, &RulesetValues::orb_rank_5_damage};
constexpr std::array<std::int32_t RulesetValues::*, ORB_MAX_RANK> ORB_MANA{
    &RulesetValues::orb_rank_1_mana, &RulesetValues::orb_rank_2_mana, &RulesetValues::orb_rank_3_mana,
    &RulesetValues::orb_rank_4_mana, &RulesetValues::orb_rank_5_mana};

// What `levels_gained` levels add to a statistic that grows by `per_level`: the reference
// game's formula per_level * n * (0.7025 + 0.0175 * n). At 17 levels the bracket is exactly 1.
std::int64_t level_growth(const RulesetValues& v, std::int64_t per_level, std::int64_t levels_gained) {
    return per_level * levels_gained * (v.champion_growth_base_share + v.champion_growth_step_share * levels_gained) / SHARE_SCALE;
}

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
    if (v.tower_ad > v.tower_ad_max || v.tower_inner_ad > v.tower_inner_ad_max) {
        return "a tower's starting attack damage is above its maximum";
    }
    if (v.lane_fountain_radius >= v.lane_fountain_x - v.lane_minion_spawn_x) {
        return "the fountain must end before the point where minions spawn";
    }
    // At the last level the bracket of the level formula is at its largest, and attacks are
    // at their fastest. One attack at a time needs a period of at least one tick.
    const ChampionStats last = champion_level_stats(v, CHAMPION_MAX_LEVEL);
    if (last.attack_period < SUBTICKS_PER_TICK) {
        return "a champion's attack period at its last level is shorter than one tick";
    }
    for (std::size_t rank = 1; rank < ORB_MAX_RANK; ++rank) {
        if (v.*ORB_LEVEL[rank] < v.*ORB_LEVEL[rank - 1]) {
            return "a rank of the orb is learned before the rank below it";
        }
    }
    for (std::size_t item = 0; item < ITEMS; ++item) {
        std::int64_t parts = 0;
        for (const std::int32_t part : {v.items[item].component_1, v.items[item].component_2}) {
            if (part > static_cast<std::int32_t>(item)) {
                return "an item is built from one that does not come before it";
            }
            parts += part == 0 ? 0 : v.items[static_cast<std::size_t>(part - 1)].cost;
        }
        if (v.items[item].cost < parts) {
            return "an item costs less than its components";
        }
    }
    // The state holds one marked area per champion, so an area must land in a tick before
    // the one in which the next cast can come, whatever the caster owns.
    std::int32_t most_haste = 0;
    for (const ItemValues& item : v.items) {
        most_haste = std::max(most_haste, item.haste * v.economy_item_slots);
    }
    if (std::int64_t{cooldown_with_haste(v, most_haste)} < std::int64_t{v.orb_delay_ms} * SUBTICKS_PER_MS + SUBTICKS_PER_TICK) {
        return "the orb's cooldown must be longer than its delay by at least one tick";
    }
    for (const MinionKind kind : ALL_KINDS) {
        if (minion_gold(v, kind, 0) > minion_gold(v, kind, MAX_UPGRADES)) {
            return "a minion's starting gold is above its maximum";
        }
    }
    return {};
}

}  // namespace

std::string rule_key(std::size_t index) {
    if (index < RULESET_FIELDS.size()) {
        return std::string(RULESET_FIELDS[index].key);
    }
    const std::size_t past = index - RULESET_FIELDS.size();
    return "item." + std::string(ITEM_KEYS[past / ITEM_FIELDS.size()]) + "." + std::string(ITEM_FIELDS[past % ITEM_FIELDS.size()].key);
}

std::int32_t rule_value(const RulesetValues& v, std::size_t index) {
    if (index < RULESET_FIELDS.size()) {
        return v.*RULESET_FIELDS[index].member;
    }
    const std::size_t past = index - RULESET_FIELDS.size();
    return v.items[past / ITEM_FIELDS.size()].*ITEM_FIELDS[past % ITEM_FIELDS.size()].member;
}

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
        case MinionKind::Super:
        case MinionKind::Herald:
            break;  // the full map's own rules hold their values (engine/rift)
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

std::int32_t minion_gold(const RulesetValues& v, MinionKind kind, std::int32_t upgrades) {
    const std::int64_t n = upgrades;
    switch (kind) {
        case MinionKind::Melee:
            return static_cast<std::int32_t>(std::min<std::int64_t>(v.melee_gold + n * v.melee_gold_per_upgrade, v.melee_gold_max));
        case MinionKind::Caster:
            return static_cast<std::int32_t>(std::min<std::int64_t>(v.caster_gold + n * v.caster_gold_per_upgrade, v.caster_gold_max));
        case MinionKind::Siege:
            return static_cast<std::int32_t>(std::min<std::int64_t>(v.siege_gold + n * v.siege_gold_per_upgrade, v.siege_gold_max));
        case MinionKind::Super:
        case MinionKind::Herald:
            break;
    }
    return 0;
}

std::int32_t minion_xp(const RulesetValues& v, MinionKind kind) {
    switch (kind) {
        case MinionKind::Melee:
            return v.melee_xp;
        case MinionKind::Caster:
            return v.caster_xp;
        case MinionKind::Siege:
            return v.siege_xp;
        case MinionKind::Super:
        case MinionKind::Herald:
            break;
    }
    return 0;
}

ChampionStats champion_level_stats(const RulesetValues& v, std::int32_t level) {
    const std::int64_t gained = level - 1;
    // Attack speed in millionths of an attack per second: the base value plus the ratio
    // times the bonus, where the bonus grows with level like every other statistic.
    const std::int64_t bonus = level_growth(v, v.champion_attack_speed_per_level, gained);  // ten-thousandths
    const std::int64_t attack_speed = std::int64_t{v.champion_attack_speed} * 1000 + std::int64_t{v.champion_attack_speed_ratio} * bonus / 10;
    const std::int64_t period = std::int64_t{TICKS_PER_SECOND} * SUBTICKS_PER_TICK * 1'000'000 / attack_speed;
    // The experience that reaches level n + 1 is the sum of the steps from level 1.
    std::int64_t xp_for_next = std::numeric_limits<std::int32_t>::max();
    if (level < CHAMPION_MAX_LEVEL) {
        xp_for_next = 0;
        for (std::int64_t n = 1; n <= level; ++n) {
            xp_for_next += v.champion_xp_first_level + (n - 1) * v.champion_xp_level_step;
        }
    }
    std::uint8_t rank = 0;
    while (rank < ORB_MAX_RANK && level >= v.*ORB_LEVEL[rank]) {
        rank += 1;
    }
    return {.max_hp = static_cast<std::int32_t>(v.champion_hp + level_growth(v, v.champion_hp_per_level, gained)),
            .attack_damage = static_cast<std::int32_t>(v.champion_ad + level_growth(v, v.champion_ad_per_level, gained)),
            .armor = static_cast<std::int32_t>(v.champion_armor + level_growth(v, v.champion_armor_per_level, gained)),
            .regen_per_5s = static_cast<std::int32_t>(v.champion_hp_regen + level_growth(v, v.champion_hp_regen_per_level, gained)),
            .xp_for_next = static_cast<std::int32_t>(xp_for_next),
            .attack_period = static_cast<std::uint32_t>(period),
            .attack_windup = static_cast<std::uint32_t>(period * v.champion_attack_windup_share / SHARE_SCALE),
            .respawn = static_cast<std::uint32_t>(v.*RESPAWN_MS[static_cast<std::size_t>(level - 1)]) * SUBTICKS_PER_MS,
            .max_mana = static_cast<std::int32_t>(v.champion_mana + level_growth(v, v.champion_mana_per_level, gained)),
            .mana_regen_per_5s = static_cast<std::int32_t>(v.champion_mana_regen + level_growth(v, v.champion_mana_regen_per_level, gained)),
            .magic_resist = static_cast<std::int32_t>(v.champion_magic_resist + level_growth(v, v.champion_magic_resist_per_level, gained)),
            .orb_rank = rank,
            .orb_damage = rank == 0 ? 0 : v.*ORB_DAMAGE[rank - 1U],
            .orb_mana = rank == 0 ? 0 : v.*ORB_MANA[rank - 1U],
            .orb_cooldown = cooldown_with_haste(v, 0),
            .ability_power = 0,
            .move_speed = v.champion_move_speed};
}

ChampionStats with_items(ChampionStats stats, const RulesetValues& v, const ItemCounts& items) {
    std::int32_t haste = 0;
    for (std::size_t item = 0; item < ITEMS; ++item) {
        const std::int32_t count = items[item];
        const ItemValues& gives = v.items[item];
        stats.max_hp += count * gives.hp;
        stats.max_mana += count * gives.mana;
        stats.mana_regen_per_5s += count * gives.mana_regen;
        stats.ability_power += count * gives.ability_power;
        stats.move_speed += count * gives.move_speed;
        haste += count * gives.haste;
    }
    if (stats.orb_rank > 0) {
        stats.orb_damage += static_cast<std::int32_t>(std::int64_t{stats.ability_power} * v.orb_ability_power_share / SHARE_SCALE);
    }
    stats.orb_cooldown = cooldown_with_haste(v, haste);
    return stats;
}

std::int32_t largest_orb_damage(const RulesetValues& v) {
    std::int32_t base = 0;
    for (const auto damage : ORB_DAMAGE) {
        base = std::max(base, v.*damage);
    }
    std::int64_t power = 0;
    for (const ItemValues& item : v.items) {
        power = std::max<std::int64_t>(power, item.ability_power);
    }
    return static_cast<std::int32_t>(base + power * v.economy_item_slots * v.orb_ability_power_share / SHARE_SCALE);
}

std::int64_t given_gold(const RulesetValues& v, std::uint32_t time) {
    constexpr std::int64_t TEN_SECONDS = std::int64_t{10} * TICKS_PER_SECOND * SUBTICKS_PER_TICK;
    const std::int64_t paid_for = std::int64_t{time} - std::int64_t{v.economy_passive_gold_start_ms} * SUBTICKS_PER_MS;
    return v.economy_starting_gold + std::max<std::int64_t>(paid_for, 0) * v.economy_passive_gold / TEN_SECONDS;
}

Purchase purchase(const RulesetValues& v, const ItemCounts& items, std::size_t item) {
    Purchase result{.price = v.items[item].cost, .items = items, .fits = false};
    // The parts still to look for, as item numbers from 1. Taking a part off the list puts at
    // most two on it, and each of those comes earlier among the items, so the list stays short.
    std::array<std::int32_t, ITEMS + 2> wanted{};
    std::size_t count = 0;
    const auto want_parts_of = [&wanted, &count, &v](std::size_t whole) {
        for (const std::int32_t part : {v.items[whole].component_1, v.items[whole].component_2}) {
            if (part != 0) {
                wanted[count++] = part;
            }
        }
    };
    want_parts_of(item);
    while (count > 0) {
        const std::size_t part = static_cast<std::size_t>(wanted[--count] - 1);
        if (result.items[part] > 0) {
            result.items[part] -= 1;
            result.price -= v.items[part].cost;
        } else {
            want_parts_of(part);
        }
    }
    result.items[item] += 1;
    std::int32_t owned = 0;
    for (const std::uint8_t number : result.items) {
        owned += number;
    }
    const std::int32_t most = v.items[item].most_owned;
    result.fits = owned <= v.economy_item_slots && (most == 0 || result.items[item] <= most);
    return result;
}

std::int32_t kill_gold(const RulesetValues& v, std::int32_t victim_level) {
    const std::int64_t above = std::max(victim_level - v.champion_kill_gold_flat_levels, 0);
    return static_cast<std::int32_t>(v.champion_kill_gold + above * v.champion_kill_gold_per_level);
}

std::int32_t kill_xp(const RulesetValues& v, std::int32_t victim_exact_level, std::int32_t killer_exact_level) {
    const std::int64_t base = v.*KILL_XP[static_cast<std::size_t>(victim_exact_level / SHARE_SCALE - 1)];
    // The first level of difference changes nothing. Beyond it, a killer that is ahead gets
    // less, down to the least share, and one that is behind gets more.
    const std::int64_t ahead = std::int64_t{killer_exact_level} - victim_exact_level;
    std::int64_t share = SHARE_SCALE;
    if (ahead > SHARE_SCALE) {
        share -= (ahead - SHARE_SCALE) * v.champion_kill_xp_level_share / SHARE_SCALE;
        share = std::max<std::int64_t>(share, v.champion_kill_xp_least_share);
    } else if (ahead < -SHARE_SCALE) {
        share += (-ahead - SHARE_SCALE) * v.champion_kill_xp_level_share / SHARE_SCALE;
    }
    return static_cast<std::int32_t>(base * share / SHARE_SCALE);
}

std::int32_t tower_attack_damage(const RulesetValues& v, std::size_t slot, std::uint32_t time) {
    const bool outer = slot == OUTER_TOWER;
    const std::int64_t base = outer ? v.tower_ad : v.tower_inner_ad;
    const std::int64_t step = outer ? v.tower_ad_per_step : v.tower_inner_ad_per_step;
    const std::int64_t most = outer ? v.tower_ad_max : v.tower_inner_ad_max;
    const std::uint32_t first = static_cast<std::uint32_t>(outer ? v.tower_ad_first_step_ms : v.tower_inner_ad_first_step_ms) * SUBTICKS_PER_MS;
    const std::uint32_t interval = static_cast<std::uint32_t>(v.tower_ad_step_interval_ms) * SUBTICKS_PER_MS;
    const std::int64_t steps = time < first ? 0 : 1 + (time - first) / interval;
    return static_cast<std::int32_t>(std::min(base + steps * step, most));
}

std::optional<Ruleset> Ruleset::from_values(const RulesetValues& values, std::string& error) {
    for (std::size_t index = 0; index < RULE_COUNT; ++index) {
        const std::int32_t value = rule_value(values, index);
        const bool of_item = index >= RULESET_FIELDS.size();
        const std::size_t field = of_item ? (index - RULESET_FIELDS.size()) % ITEM_FIELDS.size() : index;
        const std::int32_t min = of_item ? ITEM_FIELDS[field].min : RULESET_FIELDS[field].min;
        const std::int32_t max = of_item ? ITEM_FIELDS[field].max : RULESET_FIELDS[field].max;
        if (value < min || value > max) {
            error = rule_key(index) + " = " + std::to_string(value) + " is outside " + std::to_string(min) + " to " + std::to_string(max);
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
