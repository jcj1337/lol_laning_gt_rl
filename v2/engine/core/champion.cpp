// Champions: orders, walking, respawning, and the upkeep at the end of a tick.
//
// A champion carries one order at a time (docs/v2/design.md section 9.2). An order stays
// until it completes or a command replaces it. An idle champion does nothing: it never
// picks a target on its own. The champion's attacks are in combat.cpp with every other
// unit's, because they follow the same windup, launch and timer rules.
#include <algorithm>
#include <array>
#include <cmath>

#include "phases.hpp"

namespace lanesim {
namespace {

// An attack that was winding up does not happen, and the attack timer goes back to where
// the attack began: a cancelled attack costs nothing and gains nothing.
void cancel_windup(Champion& c) {
    if (c.action == Action::WindingUp) {
        c.attack_ready_at = c.windup_began_at;
        c.windup_began_at = 0;
        c.windup_ends_at = 0;
        c.action = Action::Free;
    }
}

void clear_order(Champion& c) {
    c.order = Order::None;
    c.destination = {0.0f, 0.0f};
    c.target = {};
    c.recall_ends_at = 0;
}

bool same_target(EntityRef a, EntityRef b) { return a.kind == b.kind && a.slot == b.slot && a.serial == b.serial; }

void die(Champion& c, const Tuning& t, Team team, std::uint32_t now) {
    const std::uint8_t level = c.level;
    cancel_windup(c);
    clear_order(c);
    c.alive = 0;
    c.hp = 0;
    c.mana = 0;
    c.pos = fountain_position(t, team);
    c.respawn_at = now + t.champion[level].respawn;
    c.fountain_heal_at = 0;
    c.help_until = 0;
    c.regen_carry = 0;
    c.mana_regen_carry = 0;
    c.champion_hit_at = 0;
}

// The level with the part of the way to the next one, in ten-thousandths of a level.
std::int32_t exact_level(const Champion& c, const Tuning& t) {
    if (c.level == CHAMPION_MAX_LEVEL) {
        return c.level * SHARE_SCALE;
    }
    const std::int64_t reached = c.level == 1 ? 0 : t.champion[c.level - 1U].xp_for_next;
    const std::int64_t part = (c.xp - reached) * SHARE_SCALE / (t.champion[c.level].xp_for_next - reached);
    return static_cast<std::int32_t>(std::int64_t{c.level} * SHARE_SCALE + std::clamp<std::int64_t>(part, 0, SHARE_SCALE - 1));
}

// What the death of champion `team` gives the enemy champion. The gold goes with the credit:
// the enemy champion damaged it within the credit time, whoever dealt the last blow, and
// being dead or far away does not matter. An execution pays no gold. The experience goes
// with the credit too, and also to a living enemy champion that is near.
void reward_kill(const State& before, Champion& paid, const Tuning& t, Team team, std::uint32_t now) {
    const Champion& victim = before.champions[team];
    const Champion& enemy = before.champions[enemy_of(team)];
    const bool credited = t.kill_credit != 0 && victim.champion_hit_at != 0 && now - victim.champion_hit_at <= t.kill_credit;
    const bool near = enemy.alive == 1 && distance_squared(victim.pos, enemy.pos) <= t.kill_xp_range * t.kill_xp_range;
    if (credited) {
        paid.kills += 1;
        paid.gold = saturating_add(paid.gold, kill_gold(t.values, victim.level));
    }
    if (credited || near) {
        paid.xp = saturating_add(paid.xp, kill_xp(t.values, exact_level(victim, t), exact_level(enemy, t)));
    }
}

}  // namespace

EntityRef command_target(const State& s, const Command& command) {
    const Team enemy = enemy_of(command.team);
    if (command.target_kind == RefKind::Minion) {
        for (std::size_t slot = 0; slot < MINIONS_PER_TEAM; ++slot) {
            const Minion& m = s.minions[enemy][slot];
            if (m.alive == 1 && m.serial == command.serial) {
                return {.serial = m.serial, .kind = RefKind::Minion, .slot = static_cast<std::uint8_t>(slot), .reserved = 0};
            }
        }
        return {};
    }
    if (command.target_kind == RefKind::Tower && command.serial < TOWERS_PER_TEAM && tower_is_exposed(s, enemy, command.serial)) {
        return {.serial = 0, .kind = RefKind::Tower, .slot = static_cast<std::uint8_t>(command.serial), .reserved = 0};
    }
    if (command.target_kind == RefKind::Champion && command.serial == 0 && s.champions[enemy].alive == 1) {
        return {.serial = 0, .kind = RefKind::Champion, .slot = 0, .reserved = 0};
    }
    return {};
}

void apply_champion_command(State& s, const Tuning& t, const Command& command) {
    Champion& c = s.champions[command.team];
    // command_error has refused a command for a dead champion. This guards a caller that skipped it.
    if (c.alive == 0 && command.tag != CommandTag::BuyItem) {
        return;
    }
    const std::uint32_t now = now_subticks(s);
    switch (command.tag) {
        case CommandTag::Move:
            cancel_windup(c);
            clear_order(c);
            c.order = Order::Move;
            c.destination = command.pos;
            break;
        case CommandTag::Attack: {
            const EntityRef target = command_target(s, command);
            // The same order again changes nothing, so repeating it does not cancel a windup.
            if (target.kind == RefKind::None || (c.order == Order::Attack && same_target(c.target, target))) {
                break;
            }
            cancel_windup(c);
            clear_order(c);
            c.order = Order::Attack;
            c.target = target;
            break;
        }
        case CommandTag::Stop:
            cancel_windup(c);
            clear_order(c);
            break;
        case CommandTag::Recall:
            if (c.order != Order::Recall) {
                cancel_windup(c);
                clear_order(c);
                c.order = Order::Recall;
                c.recall_ends_at = now + t.recall_time;
            }
            break;
        case CommandTag::PlaceChampion:
            cancel_windup(c);
            clear_order(c);
            c.pos = command.pos;
            break;
        case CommandTag::SetChampionLevel: {
            const auto level = static_cast<std::uint8_t>(command.amount);
            cancel_windup(c);
            c.level = level;
            c.xp = level == 1 ? 0 : t.champion[level - 1].xp_for_next;
            const ChampionStats stats = champion_stats(t, c);
            c.hp = stats.max_hp;
            c.mana = stats.max_mana;
            break;
        }
        case CommandTag::CastOrb: {
            const ChampionStats stats = champion_stats(t, c);
            // As above: command_error has refused a cast that cannot be made.
            if (stats.orb_rank == 0 || c.mana < stats.orb_mana || c.orb_ready_at > now) {
                break;
            }
            if (c.order == Order::Recall) {
                clear_order(c);
            }
            c.mana -= stats.orb_mana;
            c.orb_ready_at = now + stats.orb_cooldown;
            s.areas[command.team] = {.pos = command.pos, .lands_at = now + t.orb_delay, .cast_at = now, .damage = stats.orb_damage, .alive = 1};
            break;
        }
        case CommandTag::BuyItem: {
            const ChampionStats was = champion_stats(t, c);
            const Purchase bought = purchase(t.values, c.items, static_cast<std::size_t>(command.amount));
            c.gold_spent = saturating_add(c.gold_spent, bought.price);
            c.items = bought.items;
            if (c.alive == 1) {
                // As with a level, new HP and mana come filled. Using up a component can also take some away.
                const ChampionStats is = champion_stats(t, c);
                c.hp = std::min(c.hp + std::max(is.max_hp - was.max_hp, 0), is.max_hp);
                c.mana = std::min(c.mana + std::max(is.max_mana - was.max_mana, 0), is.max_mana);
            }
            break;
        }
        case CommandTag::PlaceMinion:
        case CommandTag::RemoveMinion:
        case CommandTag::DamageMinion:
            break;
    }
}

void respawn_champions(State& s, const Tuning& t) {
    const std::uint32_t now = now_subticks(s);
    for (std::size_t team = 0; team < TEAMS; ++team) {
        Champion& c = s.champions[team];
        if (c.alive == 0 && c.respawn_at <= now) {
            c.alive = 1;
            c.respawn_at = 0;
            const ChampionStats stats = champion_stats(t, c);
            c.hp = stats.max_hp;
            c.mana = stats.max_mana;
            c.pos = fountain_position(t, static_cast<Team>(team));
        }
    }
}

void move_champions(State& s, const Tuning& t) {
    const State before = s;
    for (std::size_t team = 0; team < TEAMS; ++team) {
        Champion& c = s.champions[team];
        if (c.alive == 0) {
            continue;
        }
        const float step = per_tick(champion_stats(t, c).move_speed);
        if (c.order == Order::Attack) {
            const TargetSpot target = locate_target(before, t, static_cast<Team>(team), c.target);
            if (!target.found) {
                // The target died or can no longer be attacked. The order ends, and so does
                // an attack that was winding up on it.
                cancel_windup(c);
                clear_order(c);
                continue;
            }
            if (c.action == Action::WindingUp) {
                continue;
            }
            const float reach = t.champion_attack_range + t.champion_radius + target.radius;
            const float dx = target.pos.x - c.pos.x;
            const float dy = target.pos.y - c.pos.y;
            const float distance = std::sqrt(dx * dx + dy * dy);
            if (distance > reach) {
                // Stops half a unit inside its range, as a minion does (decision D-73).
                const float move = std::min(step, distance - reach + 0.5f);
                c.pos = {c.pos.x + dx / distance * move, c.pos.y + dy / distance * move};
            }
        } else if (c.order == Order::Move) {
            const float dx = c.destination.x - c.pos.x;
            const float dy = c.destination.y - c.pos.y;
            const float distance = std::sqrt(dx * dx + dy * dy);
            if (distance <= step) {
                c.pos = c.destination;
                clear_order(c);
            } else {
                c.pos = {c.pos.x + dx / distance * step, c.pos.y + dy / distance * step};
            }
        }
        // A champion may leave the minions' part of the lane and walk on to a fountain.
        c.pos.x = std::clamp(c.pos.x, -t.fountain_x, t.fountain_x);
        c.pos.y = std::clamp(c.pos.y, -t.half_width, t.half_width);
    }
}

void kill_champions(State& s, const Tuning& t) {
    const std::uint32_t now = now_subticks(s);
    std::array<bool, TEAMS> dies{};
    for (std::size_t team = 0; team < TEAMS; ++team) {
        const Champion& c = s.champions[team];
        // The enemy fountain kills a champion that enters it (decision D-13).
        const float r = t.fountain_radius;
        const bool in_enemy_fountain = distance_squared(c.pos, fountain_position(t, enemy_of(static_cast<Team>(team)))) <= r * r;
        dies[team] = c.alive == 1 && (c.hp <= 0 || in_enemy_fountain);
    }
    // Both rewards come from the state in which both champions still stand, so two champions
    // that kill each other in one tick are paid alike.
    const State before = s;
    for (std::size_t team = 0; team < TEAMS; ++team) {
        if (dies[team]) {
            reward_kill(before, s.champions[1 - team], t, static_cast<Team>(team), now);
        }
    }
    for (std::size_t team = 0; team < TEAMS; ++team) {
        if (dies[team]) {
            die(s.champions[team], t, static_cast<Team>(team), now);
        }
    }
}

void champion_upkeep(State& s, const Tuning& t) {
    const std::uint32_t now = now_subticks(s);
    for (std::size_t team = 0; team < TEAMS; ++team) {
        Champion& c = s.champions[team];
        // Levels. A new level adds its HP and mana to what the champion has as well. A dead
        // champion can gain one from a kill, and comes back with that level's HP and mana.
        while (c.level < CHAMPION_MAX_LEVEL && c.xp >= t.champion[c.level].xp_for_next) {
            c.hp += c.alive == 1 ? t.champion[c.level + 1].max_hp - t.champion[c.level].max_hp : 0;
            c.mana += c.alive == 1 ? t.champion[c.level + 1].max_mana - t.champion[c.level].max_mana : 0;
            c.level += 1;
        }
        if (c.alive == 0) {
            continue;
        }
        const ChampionStats stats = champion_stats(t, c);

        // A recall that was not interrupted ends at the fountain.
        if (c.order == Order::Recall && c.recall_ends_at <= now) {
            clear_order(c);
            c.pos = fountain_position(t, static_cast<Team>(team));
        }

        // Regeneration is given per five seconds. The remainder of each tick's share is
        // carried, so the long-run rate is exact.
        constexpr std::uint32_t TICKS_PER_FIVE_SECONDS = 5 * TICKS_PER_SECOND;
        c.regen_carry += static_cast<std::uint32_t>(stats.regen_per_5s);
        c.hp += static_cast<std::int32_t>(c.regen_carry / TICKS_PER_FIVE_SECONDS);
        c.regen_carry %= TICKS_PER_FIVE_SECONDS;
        c.mana_regen_carry += static_cast<std::uint32_t>(stats.mana_regen_per_5s);
        c.mana += static_cast<std::int32_t>(c.mana_regen_carry / TICKS_PER_FIVE_SECONDS);
        c.mana_regen_carry %= TICKS_PER_FIVE_SECONDS;

        const float r = t.fountain_radius;
        if (distance_squared(c.pos, fountain_position(t, static_cast<Team>(team))) <= r * r) {
            if (c.fountain_heal_at == 0) {
                c.fountain_heal_at = now + t.fountain_heal_interval;
            } else if (c.fountain_heal_at <= now) {
                const std::int64_t healed = c.hp + std::int64_t{stats.max_hp} * t.fountain_heal_share / SHARE_SCALE;
                c.hp = static_cast<std::int32_t>(std::min<std::int64_t>(healed, stats.max_hp));
                const std::int64_t refilled = c.mana + std::int64_t{stats.max_mana} * t.fountain_mana_share / SHARE_SCALE;
                c.mana = static_cast<std::int32_t>(std::min<std::int64_t>(refilled, stats.max_mana));
                c.fountain_heal_at += t.fountain_heal_interval;
            }
        } else {
            c.fountain_heal_at = 0;
        }
        c.hp = std::min(c.hp, stats.max_hp);
        c.mana = std::min(c.mana, stats.max_mana);
    }
}

}  // namespace lanesim
