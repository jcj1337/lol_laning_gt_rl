// Combat (phases 5 to 8): attacks, projectiles, marked areas, damage and death.
//
// An attack is a windup and then a hit (melee) or the launch of a projectile (casters, siege
// minions, towers and champions). The attack timer runs from the start of one attack to the start of
// the next, whatever the unit does in between, so nothing can attack faster than its
// attack speed (docs/v2/design.md section 7.1).
#include <algorithm>
#include <cmath>
#include <limits>

#include "phases.hpp"

namespace lanesim {
namespace {

// Damage after armor or magic resistance: D * 100 / (100 + R), with R in thousandths of a point.
std::int32_t after_resistance(std::int32_t damage, std::int32_t resistance) {
    return static_cast<std::int32_t>(std::int64_t{damage} * 100'000 / (100'000 + resistance));
}

std::int32_t share_of(std::int32_t amount, std::int32_t share) {
    return static_cast<std::int32_t>(std::int64_t{amount} * share / SHARE_SCALE);
}

// The tower's armor falls by a fixed amount at the start of each minute from a set time.
std::int32_t tower_armor_now(const State& s, const Tuning& t) {
    const std::uint32_t now = now_subticks(s);
    if (now < t.tower_armor_decay_from) {
        return t.tower_armor;
    }
    const std::uint32_t minute = 60 * TICKS_PER_SECOND * SUBTICKS_PER_TICK;
    const std::int64_t lost = std::int64_t{1 + (now - t.tower_armor_decay_from) / minute} * t.tower_armor_decay_per_minute;
    return static_cast<std::int32_t>(std::max<std::int64_t>(t.tower_armor - lost, 0));
}

// Remembers a hit on a minion by a minion or a tower, for the kill credit of this tick.
void note_hit(Damage& damage, Team team_hit, std::uint8_t slot, std::uint32_t began, std::int32_t amount) {
    damage.hits[damage.hit_count] = {.began = began, .amount = amount, .team = team_hit, .slot = slot};
    damage.hit_count += 1;
}

// One minion attack arrives at whatever `target` names among the enemies of `team`. The
// target's HP has not changed yet this tick, so the bonus is a share of its HP at the
// start of the tick. An attack whose target has died does nothing. `began` is when the
// attack's windup started.
void land_minion_attack(const State& s, const Tuning& t, Team team, EntityRef target, std::int32_t attack_damage,
                        MinionKind attacker, std::uint32_t began, Damage& damage) {
    const Team enemy = enemy_of(team);
    const KindTuning& kind = t.kinds[static_cast<std::size_t>(attacker)];
    if (target.kind == RefKind::Minion) {
        const Minion* m = find_minion(s, enemy, target);
        if (m != nullptr) {
            const std::int32_t armor = t.stats[static_cast<std::size_t>(m->kind)][m->upgrades].armor;
            const std::int32_t amount = after_resistance(attack_damage, armor) + share_of(m->hp, kind.minion_bonus_share);
            damage.minions_from_minions[enemy][target.slot] += amount;
            note_hit(damage, enemy, target.slot, began, amount);
        }
    } else if (target.kind == RefKind::Tower && tower_is_exposed(s, enemy, target.slot)) {
        damage.towers[enemy][target.slot] += share_of(after_resistance(attack_damage, tower_armor_now(s, t)), kind.tower_damage_share);
    } else if (target.kind == RefKind::Champion && s.champions[enemy].alive == 1) {
        const std::int32_t armor = t.champion[s.champions[enemy].level].armor;
        damage.champions[enemy] += share_of(after_resistance(attack_damage, armor), t.minion_champion_damage_share);
    }
}

// A tower shot removes a fixed share of a minion's maximum HP. Against a champion it deals
// the tower's attack damage, raised for each shot in a row that hit a champion.
void land_tower_shot(State& s, const Tuning& t, Team team, const Projectile& p, Damage& damage) {
    const Team enemy = enemy_of(team);
    if (p.target.kind == RefKind::Champion) {
        if (s.champions[enemy].alive == 0) {
            return;
        }
        Tower& tower = s.towers[team][p.tower_slot];
        const std::int64_t ramp = tower.alive == 1 ? tower.ramp : 0;
        const std::int64_t raised = std::int64_t{p.attack_damage} * (SHARE_SCALE + ramp * t.tower_ramp_share) / SHARE_SCALE;
        const std::int32_t armor = t.champion[s.champions[enemy].level].armor;
        damage.champions[enemy] += raised * 100'000 / (100'000 + armor);
        if (tower.alive == 1) {
            tower.ramp = static_cast<std::uint8_t>(std::min<std::int64_t>(ramp + 1, t.tower_ramp_max_steps));
            tower.ramp_resets_at = tower.ramp == 0 ? 0 : now_subticks(s) + t.tower_ramp_reset;
        }
        return;
    }
    const Minion* m = find_minion(s, enemy, p.target);
    if (m != nullptr) {
        const std::size_t kind = static_cast<std::size_t>(m->kind);
        const std::int32_t amount = share_of(t.stats[kind][m->upgrades].max_hp, t.kinds[kind].tower_shot_share);
        damage.minions_from_towers[enemy][p.target.slot] += amount;
        note_hit(damage, enemy, p.target.slot, p.began_at, amount);
    }
}

// Adds a hit by the enemy champion on one minion. `began` is when the attack or the cast behind it began.
void note_champion_hit(Damage& damage, Team team_hit, std::size_t slot, std::uint32_t began, std::int32_t amount) {
    std::uint32_t& earliest = damage.champion_hit_began[team_hit][slot];
    earliest = damage.minions_from_champion[team_hit][slot] == 0 ? began : std::min(earliest, began);
    damage.minions_from_champion[team_hit][slot] += amount;
}

// A champion's basic attack arrives: its attack damage after the target's armor.
void land_champion_attack(const State& s, const Tuning& t, Team team, const Projectile& p, Damage& damage) {
    const Team enemy = enemy_of(team);
    if (p.target.kind == RefKind::Minion) {
        const Minion* m = find_minion(s, enemy, p.target);
        if (m != nullptr) {
            const std::int32_t armor = t.stats[static_cast<std::size_t>(m->kind)][m->upgrades].armor;
            note_champion_hit(damage, enemy, p.target.slot, p.began_at, after_resistance(p.attack_damage, armor));
        }
    } else if (p.target.kind == RefKind::Tower && tower_is_exposed(s, enemy, p.target.slot)) {
        damage.towers[enemy][p.target.slot] += after_resistance(p.attack_damage, tower_armor_now(s, t));
    } else if (p.target.kind == RefKind::Champion && s.champions[enemy].alive == 1) {
        damage.champions[enemy] += after_resistance(p.attack_damage, t.champion[s.champions[enemy].level].armor);
        damage.champions_hit_by_champion[enemy] = 1;
    }
}

struct Shot {
    Vec2 from;
    EntityRef target;
    std::int32_t attack_damage;
    std::uint32_t began;
    ProjectileSource source;
    std::uint8_t tower_slot;  // 0 unless a tower fires
};

bool launch(State& s, Team team, const Shot& shot) {
    for (Projectile& p : s.projectiles[team]) {
        if (p.alive == 0) {
            p = {.pos = shot.from,
                 .target = shot.target,
                 .attack_damage = shot.attack_damage,
                 .began_at = shot.began,
                 .alive = 1,
                 .source = shot.source,
                 .tower_slot = shot.tower_slot,
                 .reserved = 0};
            return true;
        }
    }
    s.failure = Failure::ProjectileCapacity;
    return false;
}

// When an attack that is due at `ready_at` begins. A unit that attacks without a pause
// begins exactly when its timer allows, inside the last tick, so the fraction of a tick is
// carried and its attack rate is exact. A unit that was not waiting on its timer begins now.
std::uint32_t attack_start(std::uint32_t ready_at, std::uint32_t now) {
    return ready_at + SUBTICKS_PER_TICK > now ? ready_at : now;
}

bool minion_attacks(State& s, const Tuning& t, Team team, Minion& m, Damage& damage) {
    const std::uint32_t now = now_subticks(s);
    const KindTuning& kind = t.kinds[static_cast<std::size_t>(m.kind)];
    if (m.action == Action::WindingUp) {
        if (m.windup_ends_at > now) {
            return true;
        }
        const std::uint32_t began = m.windup_ends_at - kind.attack_windup;
        m.action = Action::Free;
        m.windup_ends_at = 0;
        const std::int32_t attack_damage = t.stats[static_cast<std::size_t>(m.kind)][m.upgrades].attack_damage;
        if (kind.missile_per_tick > 0.0f) {
            const ProjectileSource source = m.kind == MinionKind::Siege ? ProjectileSource::Siege : ProjectileSource::Caster;
            return launch(s, team, {.from = m.pos, .target = m.target, .attack_damage = attack_damage, .began = began, .source = source, .tower_slot = 0});
        }
        land_minion_attack(s, t, team, m.target, attack_damage, m.kind, began, damage);
        return true;
    }
    if (m.attack_ready_at > now) {
        return true;
    }
    const TargetSpot target = locate_target(s, t, team, m.target);
    if (!target.found) {
        return true;
    }
    const float reach = kind.attack_range + kind.radius + target.radius;
    if (distance_squared(m.pos, target.pos) <= reach * reach) {
        const std::uint32_t start = attack_start(m.attack_ready_at, now);
        m.action = Action::WindingUp;
        m.windup_ends_at = start + kind.attack_windup;
        m.attack_ready_at = start + kind.attack_period;
        m.engaged = 1;
    }
    return true;
}

bool tower_attacks(State& s, const Tuning& t, Team team, std::size_t slot) {
    Tower& tower = s.towers[team][slot];
    const std::uint32_t now = now_subticks(s);
    if (tower.ramp != 0 && tower.ramp_resets_at <= now) {
        tower.ramp = 0;
        tower.ramp_resets_at = 0;
    }
    if (tower.action == Action::WindingUp) {
        if (tower.windup_ends_at > now) {
            return true;
        }
        const std::uint32_t began = tower.windup_ends_at - t.tower_attack_windup;
        tower.action = Action::Free;
        tower.windup_ends_at = 0;
        return launch(s, team,
                      {.from = tower_position(t, team, slot),
                       .target = tower.target,
                       .attack_damage = tower_attack_damage(t.values, slot, now),
                       .began = began,
                       .source = ProjectileSource::Tower,
                       .tower_slot = static_cast<std::uint8_t>(slot)});
    }
    // Target selection checked at the start of this tick that the target is alive and in range.
    if (tower.attack_ready_at <= now && tower.target.kind != RefKind::None) {
        const std::uint32_t start = attack_start(tower.attack_ready_at, now);
        tower.action = Action::WindingUp;
        tower.windup_ends_at = start + t.tower_attack_windup;
        tower.attack_ready_at = start + t.tower_attack_period;
        tower.engaged = 1;
    }
    return true;
}

// A champion's attack: the same windup, launch and timer as every other unit's. It begins
// only under an Attack order, with the target in range.
bool champion_attacks(State& s, const Tuning& t, Team team) {
    Champion& c = s.champions[team];
    const std::uint32_t now = now_subticks(s);
    const ChampionStats& stats = t.champion[c.level];
    if (c.action == Action::WindingUp) {
        if (c.windup_ends_at > now) {
            return true;
        }
        const std::uint32_t began = c.windup_began_at;
        c.action = Action::Free;
        c.windup_began_at = 0;
        c.windup_ends_at = 0;
        return launch(s, team, {.from = c.pos, .target = c.target, .attack_damage = stats.attack_damage, .began = began, .source = ProjectileSource::Champion, .tower_slot = 0});
    }
    if (c.order != Order::Attack || c.attack_ready_at > now) {
        return true;
    }
    const TargetSpot target = locate_target(s, t, team, c.target);
    if (!target.found) {
        return true;
    }
    const float reach = t.champion_attack_range + t.champion_radius + target.radius;
    if (distance_squared(c.pos, target.pos) <= reach * reach) {
        const std::uint32_t start = attack_start(c.attack_ready_at, now);
        c.action = Action::WindingUp;
        c.windup_began_at = start;
        c.windup_ends_at = start + stats.attack_windup;
        c.attack_ready_at = start + stats.attack_period;
        if (c.target.kind == RefKind::Champion) {
            c.help_until = now + t.help_duration;  // the allied minions near the victim will answer
        }
    }
    return true;
}

float missile_step(const Tuning& t, ProjectileSource source) {
    switch (source) {
        case ProjectileSource::None:
            break;
        case ProjectileSource::Caster:
            return t.kinds[static_cast<std::size_t>(MinionKind::Caster)].missile_per_tick;
        case ProjectileSource::Siege:
            return t.kinds[static_cast<std::size_t>(MinionKind::Siege)].missile_per_tick;
        case ProjectileSource::Tower:
            return t.tower_missile_per_tick;
        case ProjectileSource::Champion:
            return t.champion_missile_per_tick;
    }
    return 0.0f;
}

// Whether the champion's hit is the one that kills. The tick's hits on the minion are put in
// order by the time their attacks began, and a hit by a minion or a tower goes before a
// champion's hit that began at the same time (docs/v2/design.md section 5.4). The kill is
// the champion's when the hits before its own leave the minion alive and its own does not.
bool champion_gets_the_kill(const Damage& damage, std::size_t team_hit, std::size_t slot, std::int64_t hp) {
    const std::uint32_t champion_began = damage.champion_hit_began[team_hit][slot];
    std::int64_t earlier = 0;
    for (std::size_t i = 0; i < damage.hit_count; ++i) {
        const Hit& hit = damage.hits[i];
        if (hit.team == team_hit && hit.slot == slot && hit.began <= champion_began) {
            earlier += hit.amount;
        }
    }
    return earlier < hp && earlier + damage.minions_from_champion[team_hit][slot] >= hp;
}

}  // namespace

bool run_attacks(State& s, const Tuning& t, Damage& damage) {
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (Minion& m : s.minions[team]) {
            if (m.alive == 1 && !minion_attacks(s, t, static_cast<Team>(team), m, damage)) {
                return false;
            }
        }
        for (std::size_t slot = 0; slot < TOWERS_PER_TEAM; ++slot) {
            if (s.towers[team][slot].alive == 1 && !tower_attacks(s, t, static_cast<Team>(team), slot)) {
                return false;
            }
        }
        if (s.champions[team].alive == 1 && !champion_attacks(s, t, static_cast<Team>(team))) {
            return false;
        }
    }
    return true;
}

void fly_projectiles(State& s, const Tuning& t, Damage& damage) {
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (Projectile& p : s.projectiles[team]) {
            if (p.alive == 0) {
                continue;
            }
            const TargetSpot target = locate_target(s, t, static_cast<Team>(team), p.target);
            if (!target.found) {
                p = Projectile{};  // the target died first
                continue;
            }
            const float step = missile_step(t, p.source);
            const float dx = target.pos.x - p.pos.x;
            const float dy = target.pos.y - p.pos.y;
            const float distance = std::sqrt(dx * dx + dy * dy);
            if (distance > step) {
                p.pos = {p.pos.x + dx / distance * step, p.pos.y + dy / distance * step};
                continue;
            }
            if (p.source == ProjectileSource::Tower) {
                land_tower_shot(s, t, static_cast<Team>(team), p, damage);
            } else if (p.source == ProjectileSource::Champion) {
                land_champion_attack(s, t, static_cast<Team>(team), p, damage);
            } else {
                const MinionKind attacker = p.source == ProjectileSource::Siege ? MinionKind::Siege : MinionKind::Caster;
                land_minion_attack(s, t, static_cast<Team>(team), p.target, p.attack_damage, attacker, p.began_at, damage);
            }
            p = Projectile{};
        }
    }
}

void land_areas(State& s, const Tuning& t, Damage& damage) {
    const std::uint32_t now = now_subticks(s);
    for (std::size_t team = 0; team < TEAMS; ++team) {
        Area& area = s.areas[team];
        if (area.alive == 0 || area.lands_at > now) {
            continue;
        }
        const Team enemy = enemy_of(static_cast<Team>(team));
        for (std::size_t slot = 0; slot < MINIONS_PER_TEAM; ++slot) {
            const Minion& m = s.minions[enemy][slot];
            const float reach = t.orb_radius + t.kinds[static_cast<std::size_t>(m.kind)].radius;
            // Minions have no magic resistance (reference_mechanics.md, "Base stats").
            if (m.alive == 1 && distance_squared(m.pos, area.pos) <= reach * reach) {
                note_champion_hit(damage, enemy, slot, area.cast_at, area.damage);
            }
        }
        const Champion& foe = s.champions[enemy];
        const float reach = t.orb_radius + t.champion_radius;
        if (foe.alive == 1 && distance_squared(foe.pos, area.pos) <= reach * reach) {
            damage.champions[enemy] += after_resistance(area.damage, t.champion[foe.level].magic_resist);
            damage.champions_hit_by_champion[enemy] = 1;
        }
        area = Area{};
    }
}

void apply_damage(State& s, const Tuning& t, const Damage& damage) {
    const std::uint32_t now = now_subticks(s);
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (std::size_t i = 0; i < MINIONS_PER_TEAM; ++i) {
            Minion& m = s.minions[team][i];
            const std::int64_t from_minions = damage.minions_from_minions[team][i];
            const std::int64_t from_towers = damage.minions_from_towers[team][i];
            const std::int64_t from_champion = damage.minions_from_champion[team][i];
            const std::int64_t total = from_minions + from_towers + from_champion;
            if (m.alive == 0 || total == 0) {
                continue;
            }
            // The last-hit grace of the reference game: a minion that is almost dead and would
            // die to minion damage alone is left at 1 HP for a moment.
            const std::int32_t max_hp = t.stats[static_cast<std::size_t>(m.kind)][m.upgrades].max_hp;
            const bool nearly_dead = std::int64_t{m.hp} * SHARE_SCALE < std::int64_t{max_hp} * t.grace_hp_share;
            if (from_towers == 0 && from_champion == 0 && from_minions >= m.hp && from_minions <= t.grace_max_damage && nearly_dead &&
                m.dies_at == 0) {
                m.hp = 1;
                m.dies_at = now + t.grace_delay;
            } else {
                if (from_champion > 0 && total >= m.hp && champion_gets_the_kill(damage, team, i, m.hp)) {
                    Champion& killer = s.champions[1 - team];
                    killer.gold = saturating_add(killer.gold, minion_gold(t.values, m.kind, m.upgrades));
                    killer.creep_score += 1;
                }
                m.hp = static_cast<std::int32_t>(std::max<std::int64_t>(m.hp - total, 0));
            }
        }
        Champion& c = s.champions[team];
        if (c.alive == 1 && damage.champions[team] > 0) {
            c.hp = static_cast<std::int32_t>(std::max<std::int64_t>(c.hp - damage.champions[team], 0));
            if (damage.champions_hit_by_champion[team] == 1) {
                c.champion_hit_at = now;
            }
            if (c.order == Order::Recall) {  // damage interrupts a recall
                c.order = Order::None;
                c.recall_ends_at = 0;
            }
        }
        // The inner tower cannot be damaged (decision D-13).
        Tower& outer = s.towers[team][OUTER_TOWER];
        outer.hp = static_cast<std::int32_t>(std::max<std::int64_t>(outer.hp - damage.towers[team][OUTER_TOWER], 0));
    }
}

void remove_dead(State& s, const Tuning& t) {
    const std::uint32_t now = now_subticks(s);
    for (std::size_t team = 0; team < TEAMS; ++team) {
        // Experience goes to the enemy champion when it is alive and near, whoever made the kill.
        Champion& watcher = s.champions[1 - team];
        for (Minion& m : s.minions[team]) {
            if (m.alive == 1 && (m.hp <= 0 || (m.dies_at != 0 && m.dies_at <= now))) {
                if (watcher.alive == 1 && distance_squared(watcher.pos, m.pos) <= t.xp_range * t.xp_range) {
                    watcher.xp = saturating_add(watcher.xp, t.kinds[static_cast<std::size_t>(m.kind)].xp);
                }
                m = Minion{};
            }
        }
        Tower& outer = s.towers[team][OUTER_TOWER];
        if (outer.alive == 1 && outer.hp <= 0) {
            outer = Tower{};
        }
    }
    kill_champions(s, t);
}

}  // namespace lanesim
