// Combat (phases 5 to 8): attacks, projectiles, marked areas, damage and death.
//
// An attack is a windup and then a hit (melee) or the launch of a projectile (casters, siege
// minions, towers and champions). The attack timer runs from the start of one attack to the start of
// the next, whatever the unit does in between, so nothing can attack faster than its
// attack speed (docs/v2/design.md section 7.1).
#include <algorithm>
#include <cmath>
#include <limits>

#include "lane_world.hpp"
#include "phases.hpp"
#include "rift_world.hpp"

namespace lanesim {
namespace {

// One minion attack arrives at whatever `target` names among the enemies of `team`. The
// target's HP has not changed yet this tick, so the bonus is a share of its HP at the
// start of the tick. An attack whose target has died does nothing. `began` is when the
// attack's windup started.
template <class S, class T>
void land_minion_attack(S& s, const T& t, Team team, EntityRef target, std::int32_t attack_damage, MinionKind attacker,
                        std::uint32_t began, Damage<S>& damage) {
    const Team enemy = enemy_of(team);
    const KindTuning& kind = t.kinds[static_cast<std::size_t>(attacker)];
    if (target.kind == RefKind::Minion) {
        const Minion* m = find_minion(s, enemy, target);
        if (m != nullptr) {
            const std::int32_t armor = t.stats[static_cast<std::size_t>(m->kind)][m->upgrades].armor;
            const std::int32_t raw = after_resistance(attack_damage, armor) + share_of(m->hp, kind.minion_bonus_share);
            const std::int32_t amount = minion_takes_from_minion(t, *m, raw);
            damage.minions_from_minions[enemy][target.slot] += amount;
            note_hit(damage, {.began = began, .amount = amount, .kind = RefKind::Minion, .team = enemy, .slot = target.slot, .champion = NO_CHAMPION});
        }
    } else if (target.kind == RefKind::Tower && tower_is_exposed(s, enemy, target.slot)) {
        const std::int32_t amount = share_of(after_resistance(attack_damage, tower_armor(s, t, enemy, target.slot)), structure_damage_share(t, attacker, target.slot));
        damage.towers[enemy][target.slot] += tower_takes(s, t, enemy, target.slot, amount);
    } else if (target.kind == RefKind::Champion && champions_of(s, enemy)[target.slot].alive == 1) {
        const std::int32_t armor = defences_of(s, t, enemy, target.slot).armor;
        damage.champions[enemy][target.slot] += share_of(after_resistance(attack_damage, armor), t.minion_champion_damage_share);
    }
}

// A tower shot removes a fixed share of a minion's maximum HP. Against a champion it deals
// the tower's attack damage, raised for each shot in a row that hit a champion.
template <class S, class T>
void land_tower_shot(S& s, const T& t, Team team, const Projectile& p, Damage<S>& damage) {
    const Team enemy = enemy_of(team);
    if (p.target.kind == RefKind::Champion) {
        if (champions_of(s, enemy)[p.target.slot].alive == 0) {
            return;
        }
        Tower& tower = s.towers[team][p.tower_slot];
        const std::int64_t ramp = tower.alive == 1 ? tower.ramp : 0;
        const std::int64_t raised = std::int64_t{p.attack_damage} * (SHARE_SCALE + ramp * t.tower_ramp_share) / SHARE_SCALE;
        const std::int32_t armor = defences_of(s, t, enemy, p.target.slot).armor;
        damage.champions[enemy][p.target.slot] += raised * 100'000 / (100'000 + armor);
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
        note_hit(damage, {.began = p.began_at, .amount = amount, .kind = RefKind::Minion, .team = enemy, .slot = p.target.slot, .champion = NO_CHAMPION});
    }
}

// A champion's hit on a minion, by attack or by the Orb.
template <class S, class T>
void hit_minion(S& s, const T& t, Damage<S>& damage, Team team, std::uint8_t champion, std::uint8_t slot, std::uint32_t began, std::int32_t raw) {
    const Team enemy = enemy_of(team);
    const Minion& m = s.minions[enemy][slot];
    const std::int32_t amount = minion_takes_from_champion(t, m, raw);
    damage.minions_from_champions[enemy][slot] += amount;
    note_hit(damage, {.began = began, .amount = amount, .kind = RefKind::Minion, .team = enemy, .slot = slot, .champion = champion});
    record_damage(s, team, champion, RefKind::Minion, std::min(amount, m.hp));
}

// A champion's hit on a champion, by attack or by the Orb.
template <class S>
void hit_champion(S& s, Damage<S>& damage, Team team, std::uint8_t champion, std::uint8_t slot, std::int32_t amount) {
    const Team enemy = enemy_of(team);
    damage.champions[enemy][slot] += amount;
    damage.champions_hit_by[enemy][slot] |= static_cast<std::uint8_t>(1U << champion);
    record_damage(s, team, champion, RefKind::Champion, std::min(amount, champions_of(s, enemy)[slot].hp));
}

// A champion's basic attack arrives: its attack damage after the target's armor.
template <class S, class T>
void land_champion_attack(S& s, const T& t, Team team, const Projectile& p, Damage<S>& damage) {
    const Team enemy = enemy_of(team);
    if (p.target.kind == RefKind::Minion) {
        const Minion* m = find_minion(s, enemy, p.target);
        if (m != nullptr) {
            const std::int32_t armor = t.stats[static_cast<std::size_t>(m->kind)][m->upgrades].armor;
            hit_minion(s, t, damage, team, p.champion, p.target.slot, p.began_at, after_resistance(p.attack_damage, armor));
        }
    } else if (p.target.kind == RefKind::Tower && tower_is_exposed(s, enemy, p.target.slot)) {
        const std::int32_t raw = after_resistance(p.attack_damage, tower_armor(s, t, enemy, p.target.slot));
        const std::int32_t amount = tower_takes(s, t, enemy, p.target.slot, raw);
        damage.towers[enemy][p.target.slot] += amount;
        record_damage(s, team, p.champion, RefKind::Tower, std::min(amount, s.towers[enemy][p.target.slot].hp));
    } else if (p.target.kind == RefKind::Champion && champions_of(s, enemy)[p.target.slot].alive == 1) {
        const std::int32_t amount = after_resistance(p.attack_damage, defences_of(s, t, enemy, p.target.slot).armor);
        hit_champion(s, damage, team, p.champion, p.target.slot, amount + bonus_on_hit(s, t, team, p.champion));
    } else if constexpr (S::MONSTERS > 0) {
        land_attack_on_monster(s, t, team, p, damage);
    }
}

struct Shot {
    Vec2 from;
    EntityRef target;
    std::int32_t attack_damage;
    std::uint32_t began;
    ProjectileSource source;
    std::uint8_t tower_slot;  // 0 unless a tower fires
    std::uint8_t champion;    // 0 unless a champion fires
};

template <class S>
bool launch(S& s, Team team, const Shot& shot) {
    for (Projectile& p : s.projectiles[team]) {
        if (p.alive == 0) {
            p = {.pos = shot.from,
                 .target = shot.target,
                 .attack_damage = shot.attack_damage,
                 .began_at = shot.began,
                 .alive = 1,
                 .source = shot.source,
                 .tower_slot = shot.tower_slot,
                 .champion = shot.champion};
            return true;
        }
    }
    s.failure = Failure::ProjectileCapacity;
    return false;
}

template <class S, class T>
bool minion_attacks(S& s, const T& t, Team team, Minion& m, Damage<S>& damage) {
    const std::uint32_t now = now_subticks(s);
    const KindTuning& kind = t.kinds[static_cast<std::size_t>(m.kind)];
    if (m.action == Action::WindingUp) {
        if (m.windup_ends_at > now) {
            return true;
        }
        const std::uint32_t began = m.windup_ends_at - kind.attack_windup;
        m.action = Action::Free;
        m.windup_ends_at = 0;
        const std::int32_t attack_damage = minion_attack_damage(s, t, team, m);
        if (kind.missile_per_tick > 0.0f) {
            const ProjectileSource source = m.kind == MinionKind::Siege ? ProjectileSource::Siege : ProjectileSource::Caster;
            return launch(s, team, {.from = m.pos, .target = m.target, .attack_damage = attack_damage, .began = began, .source = source, .tower_slot = 0, .champion = 0});
        }
        if (!charges_at_tower(s, t, team, m, damage)) {
            land_minion_attack(s, t, team, m.target, attack_damage, m.kind, began, damage);
        }
        return true;
    }
    if (m.attack_ready_at > now) {
        return true;
    }
    const TargetSpot target = locate_target(s, t, team, m.target);
    if (!target.found) {
        return true;
    }
    const float reach = minion_attack_range(t, m) + kind.radius + target.radius;
    if (distance_squared(m.pos, target.pos) <= reach * reach) {
        const std::uint32_t start = attack_start(m.attack_ready_at, now);
        m.action = Action::WindingUp;
        m.windup_ends_at = start + kind.attack_windup;
        m.attack_ready_at = start + kind.attack_period;
        m.engaged = 1;
    }
    return true;
}

template <class S, class T>
bool tower_attacks(S& s, const T& t, Team team, std::size_t slot) {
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
                       .attack_damage = tower_shot_damage(t, slot, now),
                       .began = began,
                       .source = ProjectileSource::Tower,
                       .tower_slot = static_cast<std::uint8_t>(slot),
                       .champion = 0});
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
template <class S, class T>
bool champion_attacks(S& s, const T& t, Team team, std::size_t i) {
    Champion& c = champions_of(s, team)[i];
    const std::uint32_t now = now_subticks(s);
    if (c.order != Order::Attack && c.action == Action::Free) {
        return true;
    }
    const ChampionStats stats = attacks_of(s, t, team, i);
    if (c.action == Action::WindingUp) {
        if (c.windup_ends_at > now) {
            return true;
        }
        const std::uint32_t began = c.windup_began_at;
        c.action = Action::Free;
        c.windup_began_at = 0;
        c.windup_ends_at = 0;
        return launch(s, team,
                      {.from = c.pos,
                       .target = c.target,
                       .attack_damage = stats.attack_damage,
                       .began = began,
                       .source = ProjectileSource::Champion,
                       .tower_slot = 0,
                       .champion = static_cast<std::uint8_t>(i)});
    }
    if (c.order != Order::Attack || c.attack_ready_at > now) {
        return true;
    }
    const TargetSpot target = locate_target(s, t, team, c.target);
    if (!target.found) {
        return true;
    }
    const float reach = attack_range_of(s, t, team, i) + t.champion_radius + target.radius;
    if (distance_squared(c.pos, target.pos) <= reach * reach) {
        const std::uint32_t start = attack_start(c.attack_ready_at, now);
        c.action = Action::WindingUp;
        c.windup_began_at = start;
        c.windup_ends_at = start + stats.attack_windup;
        c.attack_ready_at = start + stats.attack_period;
        if (c.target.kind == RefKind::Champion) {
            c.help_until = now + t.help_duration;  // the allied minions near the victim will answer
        }
        note_champion_attack(s, t, team, i);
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

}  // namespace

template <class S, class T>
bool run_attacks(S& s, const T& t, Damage<S>& damage) {
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (Minion& m : s.minions[team]) {
            if (m.alive == 1 && !minion_attacks(s, t, static_cast<Team>(team), m, damage)) {
                return false;
            }
        }
        for (std::size_t slot = 0; slot < S::TOWERS; ++slot) {
            if (s.towers[team][slot].alive == 1 && tower_shoots(s, slot) && !tower_attacks(s, t, static_cast<Team>(team), slot)) {
                return false;
            }
        }
        for (std::size_t i = 0; i < S::CHAMPIONS; ++i) {
            if (champions_of(s, static_cast<Team>(team))[i].alive == 1 && !champion_attacks(s, t, static_cast<Team>(team), i)) {
                return false;
            }
        }
    }
    return true;
}

template <class S, class T>
void fly_projectiles(S& s, const T& t, Damage<S>& damage) {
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

template <class S, class T>
void land_areas(S& s, const T& t, Damage<S>& damage) {
    const std::uint32_t now = now_subticks(s);
    for (std::size_t team = 0; team < TEAMS; ++team) {
        const Team own = static_cast<Team>(team);
        const Team enemy = enemy_of(own);
        for (std::size_t caster = 0; caster < S::CHAMPIONS; ++caster) {
            Area& area = areas_of(s, own)[caster];
            if (area.alive == 0 || area.lands_at > now) {
                continue;
            }
            const auto by = static_cast<std::uint8_t>(caster);
            for (std::size_t slot = 0; slot < S::MINIONS; ++slot) {
                const Minion& m = s.minions[enemy][slot];
                const float reach = t.orb_radius + t.kinds[static_cast<std::size_t>(m.kind)].radius;
                // Minions have no magic resistance (reference_mechanics.md, "Base stats").
                if (m.alive == 1 && distance_squared(m.pos, area.pos) <= reach * reach) {
                    hit_minion(s, t, damage, own, by, static_cast<std::uint8_t>(slot), area.cast_at, area.damage);
                }
            }
            const float reach = t.orb_radius + t.champion_radius;
            for (std::size_t i = 0; i < S::CHAMPIONS; ++i) {
                const Champion& foe = champions_of(s, enemy)[i];
                if (foe.alive == 1 && distance_squared(foe.pos, area.pos) <= reach * reach) {
                    const std::int32_t amount = after_resistance(area.damage, defences_of(s, t, enemy, i).magic_resist);
                    hit_champion(s, damage, own, by, static_cast<std::uint8_t>(i), amount);
                }
            }
            if constexpr (S::MONSTERS > 0) {
                land_area_on_monsters(s, t, own, by, area, damage);
            }
            area = Area{};
        }
    }
}

template <class S, class T>
void apply_damage(S& s, const T& t, const Damage<S>& damage) {
    const std::uint32_t now = now_subticks(s);
    for (std::size_t team = 0; team < TEAMS; ++team) {
        const Team own = static_cast<Team>(team);
        for (std::size_t i = 0; i < S::MINIONS; ++i) {
            const std::int64_t from_minions = damage.minions_from_minions[team][i];
            const std::int64_t from_towers = damage.minions_from_towers[team][i];
            const std::int64_t from_champions = damage.minions_from_champions[team][i];
            const std::int64_t total = from_minions + from_towers + from_champions;
            Minion& m = s.minions[team][i];
            if (total == 0 || m.alive == 0) {
                continue;
            }
            // The last-hit grace of the reference game: a minion that is almost dead and would
            // die to minion damage alone is left at 1 HP for a moment.
            const std::int32_t max_hp = t.stats[static_cast<std::size_t>(m.kind)][m.upgrades].max_hp;
            const bool nearly_dead = std::int64_t{m.hp} * SHARE_SCALE < std::int64_t{max_hp} * t.grace_hp_share;
            if (from_towers == 0 && from_champions == 0 && from_minions >= m.hp && from_minions <= t.grace_max_damage && nearly_dead &&
                m.dies_at == 0) {
                m.hp = 1;
                m.dies_at = now + t.grace_delay;
            } else {
                if (from_champions > 0 && total >= m.hp) {
                    const std::uint8_t killer = who_gets_the_kill(damage, RefKind::Minion, own, i, m.hp, turns_at(s, m));
                    if (killer != NO_CHAMPION) {
                        pay_for_minion(s, t, enemy_of(own), killer, m);
                    }
                }
                m.hp = static_cast<std::int32_t>(std::max<std::int64_t>(m.hp - total, 0));
            }
        }
        for (std::size_t i = 0; i < S::CHAMPIONS; ++i) {
            Champion& c = champions_of(s, own)[i];
            const std::int64_t total = damage.champions[team][i];
            if (c.alive == 0 || total == 0) {
                continue;
            }
            record_damage_taken(s, own, i, std::min<std::int64_t>(total, c.hp));
            c.hp = static_cast<std::int32_t>(std::max<std::int64_t>(c.hp - total, 0));
            if (damage.champions_hit_by[team][i] != 0) {
                c.champion_hit_at = now;
                note_hits_by(s, own, i, damage.champions_hit_by[team][i]);
            }
            if (c.order == Order::Recall) {  // damage interrupts a recall
                c.order = Order::None;
                c.recall_ends_at = 0;
            }
        }
        for (std::size_t slot = 0; slot < S::TOWERS; ++slot) {
            Tower& tower = s.towers[team][slot];
            if (damage.towers[team][slot] > 0 && tower_takes_damage(s, own, slot)) {
                tower.hp = static_cast<std::int32_t>(std::max<std::int64_t>(tower.hp - damage.towers[team][slot], 0));
            }
        }
    }
}

template <class S, class T>
void remove_dead_minions(S& s, const T& t) {
    const std::uint32_t now = now_subticks(s);
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (Minion& m : s.minions[team]) {
            if (m.alive == 1 && (m.hp <= 0 || (m.dies_at != 0 && m.dies_at <= now))) {
                give_minion_xp(s, t, enemy_of(static_cast<Team>(team)), m);
                m = Minion{};
            }
        }
    }
}

template bool run_attacks(State&, const Tuning&, Damage<State>&);
template bool run_attacks(RiftState&, const RiftTuning&, Damage<RiftState>&);
template void fly_projectiles(State&, const Tuning&, Damage<State>&);
template void fly_projectiles(RiftState&, const RiftTuning&, Damage<RiftState>&);
template void land_areas(State&, const Tuning&, Damage<State>&);
template void land_areas(RiftState&, const RiftTuning&, Damage<RiftState>&);
template void apply_damage(State&, const Tuning&, const Damage<State>&);
template void apply_damage(RiftState&, const RiftTuning&, const Damage<RiftState>&);
template void remove_dead_minions(State&, const Tuning&);
template void remove_dead_minions(RiftState&, const RiftTuning&);

}  // namespace lanesim
