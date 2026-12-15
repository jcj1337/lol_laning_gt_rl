// Combat (phases 5 to 8): attacks, projectiles, damage and death.
//
// An attack is a windup and then a hit (melee) or the launch of a projectile (casters, siege
// minions and towers). The attack timer runs from the start of one attack to the start of
// the next, whatever the unit does in between, so nothing can attack faster than its
// attack speed (docs/v2/design.md section 7.1).
#include <algorithm>
#include <cmath>

#include "phases.hpp"

namespace lanesim {
namespace {

// Damage after armor: D * 100 / (100 + R), with R in thousandths of a point.
std::int32_t after_armor(std::int32_t damage, std::int32_t armor) {
    return static_cast<std::int32_t>(std::int64_t{damage} * 100'000 / (100'000 + armor));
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

// One minion attack arrives at whatever `target` names among the enemies of `team`. The
// target's HP has not changed yet this tick, so the bonus is a share of its HP at the
// start of the tick. An attack whose target has died does nothing.
void land_minion_attack(const State& s, const Tuning& t, Team team, EntityRef target, std::int32_t attack_damage,
                        MinionKind attacker, Damage& damage) {
    const Team enemy = enemy_of(team);
    const KindTuning& kind = t.kinds[static_cast<std::size_t>(attacker)];
    if (target.kind == RefKind::Minion) {
        const Minion* m = find_minion(s, enemy, target);
        if (m != nullptr) {
            const std::int32_t armor = t.stats[static_cast<std::size_t>(m->kind)][m->upgrades].armor;
            damage.minions_from_minions[enemy][target.slot] += after_armor(attack_damage, armor) + share_of(m->hp, kind.minion_bonus_share);
        }
    } else if (target.kind == RefKind::Tower && tower_is_exposed(s, enemy, target.slot)) {
        damage.towers[enemy][target.slot] += share_of(after_armor(attack_damage, tower_armor_now(s, t)), kind.tower_damage_share);
    }
}

// A tower shot removes a fixed share of the minion's maximum HP.
void land_tower_shot(const State& s, const Tuning& t, Team team, EntityRef target, Damage& damage) {
    const Team enemy = enemy_of(team);
    const Minion* m = find_minion(s, enemy, target);
    if (m != nullptr) {
        const std::size_t kind = static_cast<std::size_t>(m->kind);
        damage.minions_from_towers[enemy][target.slot] += share_of(t.stats[kind][m->upgrades].max_hp, t.kinds[kind].tower_shot_share);
    }
}

bool launch(State& s, Team team, Vec2 from, EntityRef target, std::int32_t attack_damage, ProjectileSource source) {
    for (Projectile& p : s.projectiles[team]) {
        if (p.alive == 0) {
            p = {.pos = from, .target = target, .attack_damage = attack_damage, .alive = 1, .source = source, .reserved = 0};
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
        m.action = Action::Free;
        m.windup_ends_at = 0;
        const std::int32_t attack_damage = t.stats[static_cast<std::size_t>(m.kind)][m.upgrades].attack_damage;
        if (kind.missile_per_tick > 0.0f) {
            const ProjectileSource source = m.kind == MinionKind::Siege ? ProjectileSource::Siege : ProjectileSource::Caster;
            return launch(s, team, m.pos, m.target, attack_damage, source);
        }
        land_minion_attack(s, t, team, m.target, attack_damage, m.kind, damage);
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
    if (tower.action == Action::WindingUp) {
        if (tower.windup_ends_at > now) {
            return true;
        }
        tower.action = Action::Free;
        tower.windup_ends_at = 0;
        return launch(s, team, tower_position(t, team, slot), tower.target, 0, ProjectileSource::Tower);
    }
    // Target selection checked at the start of this tick that the target is alive and in range.
    if (tower.attack_ready_at <= now && tower.target.kind == RefKind::Minion) {
        const std::uint32_t start = attack_start(tower.attack_ready_at, now);
        tower.action = Action::WindingUp;
        tower.windup_ends_at = start + t.tower_attack_windup;
        tower.attack_ready_at = start + t.tower_attack_period;
        tower.engaged = 1;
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
    }
    return 0.0f;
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
                land_tower_shot(s, t, static_cast<Team>(team), p.target, damage);
            } else {
                const MinionKind attacker = p.source == ProjectileSource::Siege ? MinionKind::Siege : MinionKind::Caster;
                land_minion_attack(s, t, static_cast<Team>(team), p.target, p.attack_damage, attacker, damage);
            }
            p = Projectile{};
        }
    }
}

void apply_damage(State& s, const Tuning& t, const Damage& damage) {
    const std::uint32_t now = now_subticks(s);
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (std::size_t i = 0; i < MINIONS_PER_TEAM; ++i) {
            Minion& m = s.minions[team][i];
            const std::int64_t from_minions = damage.minions_from_minions[team][i];
            const std::int64_t from_towers = damage.minions_from_towers[team][i];
            if (m.alive == 0 || from_minions + from_towers == 0) {
                continue;
            }
            // The last-hit grace of the reference game: a minion that is almost dead and would
            // die to minion damage alone is left at 1 HP for a moment.
            const std::int32_t max_hp = t.stats[static_cast<std::size_t>(m.kind)][m.upgrades].max_hp;
            const bool nearly_dead = std::int64_t{m.hp} * SHARE_SCALE < std::int64_t{max_hp} * t.grace_hp_share;
            if (from_towers == 0 && from_minions >= m.hp && from_minions <= t.grace_max_damage && nearly_dead && m.dies_at == 0) {
                m.hp = 1;
                m.dies_at = now + t.grace_delay;
            } else {
                m.hp = static_cast<std::int32_t>(std::max<std::int64_t>(m.hp - (from_minions + from_towers), 0));
            }
        }
        // The inner tower cannot be damaged (decision D-13).
        Tower& outer = s.towers[team][OUTER_TOWER];
        outer.hp = static_cast<std::int32_t>(std::max<std::int64_t>(outer.hp - damage.towers[team][OUTER_TOWER], 0));
    }
}

void remove_dead(State& s) {
    const std::uint32_t now = now_subticks(s);
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (Minion& m : s.minions[team]) {
            if (m.alive == 1 && (m.hp <= 0 || (m.dies_at != 0 && m.dies_at <= now))) {
                m = Minion{};
            }
        }
        Tower& outer = s.towers[team][OUTER_TOWER];
        if (outer.alive == 1 && outer.hp <= 0) {
            outer = Tower{};
        }
    }
}

}  // namespace lanesim
