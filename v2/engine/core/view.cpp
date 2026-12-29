#include "view.hpp"

#include <algorithm>
#include <limits>

namespace lanesim {

std::size_t collect_minions(const State& state, const RulesetValues& v, MinionViews& out) {
    std::size_t count = 0;
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (const Minion& m : state.minions[team]) {
            if (m.alive == 1) {
                const MinionStats stats = minion_stats(v, m.kind, m.upgrades);
                out[count] = {.x = m.pos.x,
                              .y = m.pos.y,
                              .serial = m.serial,
                              .hp = m.hp,
                              .max_hp = stats.max_hp,
                              .attack_damage = stats.attack_damage,
                              .target_serial = m.target.serial,
                              .attack_ready_at = m.attack_ready_at,
                              .windup_ends_at = m.windup_ends_at,
                              .retarget_at = m.retarget_at,
                              .team = static_cast<std::uint8_t>(team),
                              .kind = static_cast<std::uint8_t>(m.kind),
                              .action = static_cast<std::uint8_t>(m.action),
                              .engaged = m.engaged,
                              .upgrades = m.upgrades,
                              .target_kind = static_cast<std::uint8_t>(m.target.kind),
                              .target_slot = m.target.slot,
                              .doomed = static_cast<std::uint8_t>(m.dies_at != 0 ? 1 : 0)};
                count += 1;
            }
        }
    }
    return count;
}

std::size_t collect_towers(const State& state, const RulesetValues& v, TowerViews& out) {
    std::size_t count = 0;
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (std::size_t slot = 0; slot < TOWERS_PER_TEAM; ++slot) {
            const Tower& tower = state.towers[team][slot];
            const float x = static_cast<float>(slot == OUTER_TOWER ? v.lane_outer_tower_x : v.lane_inner_tower_x);
            const float y = static_cast<float>(slot == OUTER_TOWER ? v.lane_outer_tower_y : v.lane_inner_tower_y);
            const bool exposed = tower.alive == 1 && (slot == OUTER_TOWER || state.towers[team][OUTER_TOWER].alive == 0);
            out[count] = {.x = team == 0 ? -x : x,
                          .y = team == 0 ? y : -y,
                          .hp = tower.hp,
                          .max_hp = v.tower_outer_hp,
                          .target_serial = tower.target.serial,
                          .attack_ready_at = tower.attack_ready_at,
                          .windup_ends_at = tower.windup_ends_at,
                          .team = static_cast<std::uint8_t>(team),
                          .slot = static_cast<std::uint8_t>(slot),
                          .alive = tower.alive,
                          .action = static_cast<std::uint8_t>(tower.action),
                          .target_kind = static_cast<std::uint8_t>(tower.target.kind),
                          .exposed = static_cast<std::uint8_t>(exposed ? 1 : 0),
                          .ramp = tower.ramp,
                          .reserved = 0};
            count += 1;
        }
    }
    return count;
}

std::size_t collect_projectiles(const State& state, ProjectileViews& out) {
    std::size_t count = 0;
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (const Projectile& p : state.projectiles[team]) {
            if (p.alive == 1) {
                out[count] = {.x = p.pos.x,
                              .y = p.pos.y,
                              .target_serial = p.target.serial,
                              .team = static_cast<std::uint8_t>(team),
                              .source = static_cast<std::uint8_t>(p.source),
                              .target_kind = static_cast<std::uint8_t>(p.target.kind),
                              .target_slot = p.target.slot};
                count += 1;
            }
        }
    }
    return count;
}

std::size_t collect_areas(const State& state, const RulesetValues& v, AreaViews& out) {
    std::size_t count = 0;
    for (std::size_t team = 0; team < TEAMS; ++team) {
        const Area& area = state.areas[team];
        if (area.alive == 1) {
            out[count] = {.x = area.pos.x,
                          .y = area.pos.y,
                          .radius = static_cast<float>(v.orb_radius),
                          .lands_at = area.lands_at,
                          .damage = area.damage,
                          .team = static_cast<std::uint32_t>(team)};
            count += 1;
        }
    }
    return count;
}

std::size_t collect_champions(const State& state, const RulesetValues& v, ChampionViews& out) {
    for (std::size_t team = 0; team < TEAMS; ++team) {
        const Champion& c = state.champions[team];
        const ChampionStats stats = with_items(champion_level_stats(v, c.level), v, c.items);
        const std::int64_t spendable = spendable_gold(state, v, static_cast<Team>(team));
        out[team] = {.x = c.pos.x,
                     .y = c.pos.y,
                     .destination_x = c.destination.x,
                     .destination_y = c.destination.y,
                     .hp = c.hp,
                     .max_hp = stats.max_hp,
                     .attack_damage = stats.attack_damage,
                     .armor = stats.armor,
                     .gold = c.gold,
                     .xp = c.xp,
                     .xp_for_next = stats.xp_for_next,
                     .creep_score = c.creep_score,
                     .target_serial = c.target.serial,
                     .attack_ready_at = c.attack_ready_at,
                     .windup_began_at = c.windup_began_at,
                     .windup_ends_at = c.windup_ends_at,
                     .attack_period = stats.attack_period,
                     .respawn_at = c.respawn_at,
                     .recall_ends_at = c.recall_ends_at,
                     .help_until = c.help_until,
                     .mana = c.mana,
                     .max_mana = stats.max_mana,
                     .orb_ready_at = c.orb_ready_at,
                     .orb_damage = stats.orb_damage,
                     .orb_mana = stats.orb_mana,
                     .orb_cooldown = stats.orb_cooldown,
                     .ability_power = stats.ability_power,
                     .move_speed = stats.move_speed,
                     .spendable_gold = static_cast<std::int32_t>(std::min<std::int64_t>(spendable, std::numeric_limits<std::int32_t>::max())),
                     .items = c.items,
                     .team = static_cast<std::uint8_t>(team),
                     .alive = c.alive,
                     .level = c.level,
                     .order = static_cast<std::uint8_t>(c.order),
                     .action = static_cast<std::uint8_t>(c.action),
                     .target_kind = static_cast<std::uint8_t>(c.target.kind),
                     .target_slot = c.target.slot,
                     .orb_rank = stats.orb_rank};
    }
    return TEAMS;
}

}  // namespace lanesim
