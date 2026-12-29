// Champions: orders, walking, respawning, and the upkeep at the end of a tick.
//
// A champion carries one order at a time (docs/v2/design.md section 9.2). An order stays
// until it completes or a command replaces it. An idle champion does nothing: it never
// picks a target on its own. The champion's attacks are in combat.cpp with every other
// unit's, because they follow the same windup, launch and timer rules.
#include <algorithm>
#include <array>
#include <cmath>

#include "lane_world.hpp"
#include "phases.hpp"
#include "rift_world.hpp"

namespace lanesim {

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

void die(Champion& c, Vec2 fountain, std::uint32_t respawn_at) {
    cancel_windup(c);
    clear_order(c);
    c.alive = 0;
    c.hp = 0;
    c.mana = 0;
    c.pos = fountain;
    c.respawn_at = respawn_at;
    c.fountain_heal_at = 0;
    c.help_until = 0;
    c.regen_carry = 0;
    c.mana_regen_carry = 0;
    c.champion_hit_at = 0;
}

std::int32_t exact_level(const Champion& c, const Tuning& t) {
    if (c.level == CHAMPION_MAX_LEVEL) {
        return c.level * SHARE_SCALE;
    }
    const std::int64_t reached = c.level == 1 ? 0 : t.champion[c.level - 1U].xp_for_next;
    const std::int64_t part = (c.xp - reached) * SHARE_SCALE / (t.champion[c.level].xp_for_next - reached);
    return static_cast<std::int32_t>(std::int64_t{c.level} * SHARE_SCALE + std::clamp<std::int64_t>(part, 0, SHARE_SCALE - 1));
}

template <class S, class T>
void apply_champion_order(S& s, const T& t, Team team, std::size_t i, const ChampionOrder& order) {
    Champion& c = champions_of(s, team)[i];
    // command_error has refused a command for a dead champion. This guards a caller that skipped it.
    if (c.alive == 0 && order.tag != CommandTag::BuyItem) {
        return;
    }
    const std::uint32_t now = now_subticks(s);
    switch (order.tag) {
        case CommandTag::Move:
            cancel_windup(c);
            clear_order(c);
            c.order = Order::Move;
            c.destination = order.pos;
            break;
        case CommandTag::Attack:
            // The same order again changes nothing, so repeating it does not cancel a windup.
            if (order.target.kind == RefKind::None || (c.order == Order::Attack && same_target(c.target, order.target))) {
                break;
            }
            cancel_windup(c);
            clear_order(c);
            c.order = Order::Attack;
            c.target = order.target;
            break;
        case CommandTag::Stop:
            cancel_windup(c);
            clear_order(c);
            break;
        case CommandTag::Recall:
            if (c.order != Order::Recall) {
                cancel_windup(c);
                clear_order(c);
                c.order = Order::Recall;
                c.recall_ends_at = now + recall_time_of(s, t, team, i);
            }
            break;
        case CommandTag::PlaceChampion:
            cancel_windup(c);
            clear_order(c);
            c.pos = order.pos;
            break;
        case CommandTag::SetChampionLevel: {
            const auto level = static_cast<std::uint8_t>(order.amount);
            cancel_windup(c);
            c.level = level;
            c.xp = level == 1 ? 0 : t.champion[level - 1].xp_for_next;
            const ChampionStats stats = stats_of(s, t, team, i);
            c.hp = stats.max_hp;
            c.mana = stats.max_mana;
            break;
        }
        case CommandTag::CastOrb: {
            const ChampionStats stats = stats_of(s, t, team, i);
            // As above: command_error has refused a cast that cannot be made.
            if (stats.orb_rank == 0 || c.mana < stats.orb_mana || c.orb_ready_at > now) {
                break;
            }
            if (c.order == Order::Recall) {
                clear_order(c);
            }
            c.mana -= stats.orb_mana;
            c.orb_ready_at = now + stats.orb_cooldown;
            areas_of(s, team)[i] = {.pos = order.pos, .lands_at = now + t.orb_delay, .cast_at = now, .damage = stats.orb_damage, .alive = 1};
            break;
        }
        case CommandTag::BuyItem: {
            const ChampionStats was = stats_of(s, t, team, i);
            const Purchase bought = purchase(t.values, c.items, static_cast<std::size_t>(order.amount));
            c.gold_spent = saturating_add(c.gold_spent, bought.price);
            c.items = bought.items;
            if (c.alive == 1) {
                // As with a level, new HP and mana come filled. Using up a component can also take some away.
                const ChampionStats is = stats_of(s, t, team, i);
                c.hp = std::min(c.hp + std::max(is.max_hp - was.max_hp, 0), is.max_hp);
                c.mana = std::min(c.mana + std::max(is.max_mana - was.max_mana, 0), is.max_mana);
            }
            break;
        }
        case CommandTag::PlaceMinion:
        case CommandTag::RemoveMinion:
        case CommandTag::DamageMinion:
            break;  // not a champion's
    }
}

template <class S, class T>
void respawn_champions(S& s, const T& t) {
    const std::uint32_t now = now_subticks(s);
    for (std::size_t side = 0; side < TEAMS; ++side) {
        const Team team = static_cast<Team>(side);
        for (std::size_t i = 0; i < S::CHAMPIONS; ++i) {
            Champion& c = champions_of(s, team)[i];
            if (c.alive == 0 && c.respawn_at <= now) {
                c.alive = 1;
                c.respawn_at = 0;
                const ChampionStats stats = stats_of(s, t, team, i);
                c.hp = stats.max_hp;
                c.mana = stats.max_mana;
                c.pos = champion_spawn(t, team, i);
            }
        }
    }
}

template <class S, class T>
void move_champions(S& s, const T& t) {
    // Where every champion stands after this phase. A champion that chases another reads
    // where that one stood when the phase began.
    std::array<std::array<Vec2, S::CHAMPIONS>, TEAMS> walked{};
    for (std::size_t side = 0; side < TEAMS; ++side) {
        const Team team = static_cast<Team>(side);
        for (std::size_t i = 0; i < S::CHAMPIONS; ++i) {
            Champion& c = champions_of(s, team)[i];
            Vec2& pos = walked[team][i];
            pos = c.pos;
            if (c.alive == 0 || (c.order != Order::Attack && c.order != Order::Move)) {
                continue;
            }
            const float step = per_tick(stats_of(s, t, team, i).move_speed);
            if (c.order == Order::Attack) {
                const TargetSpot target = locate_target(s, t, team, c.target);
                if (!target.found || !can_see_target(s, team, c.target)) {
                    // The target died or can no longer be attacked. The order ends, and so does
                    // an attack that was winding up on it.
                    cancel_windup(c);
                    clear_order(c);
                    continue;
                }
                if (c.action == Action::WindingUp) {
                    continue;
                }
                const float reach = attack_range_of(s, t, team, i) + t.champion_radius + target.radius;
                float dx = target.pos.x - c.pos.x;
                float dy = target.pos.y - c.pos.y;
                float distance = std::sqrt(dx * dx + dy * dy);
                if (distance > reach) {
                    // Stops half a unit inside its range, as a minion does (decision D-73).
                    float move = std::min(step, distance - reach + 0.5f);
                    const Vec2 next = way_to(s, t, team, i, target.pos);
                    if (next.x != target.pos.x || next.y != target.pos.y) {  // a wall is in the way
                        dx = next.x - c.pos.x;
                        dy = next.y - c.pos.y;
                        distance = std::sqrt(dx * dx + dy * dy);
                        move = std::min(step, distance);
                    }
                    if (distance > 0.0f) {
                        pos = {c.pos.x + dx / distance * move, c.pos.y + dy / distance * move};
                    }
                }
            } else {
                const Vec2 next = way_to(s, t, team, i, c.destination);
                const float dx = next.x - c.pos.x;
                const float dy = next.y - c.pos.y;
                const float distance = std::sqrt(dx * dx + dy * dy);
                if (distance > step) {
                    pos = {c.pos.x + dx / distance * step, c.pos.y + dy / distance * step};
                } else {
                    pos = next;
                    if (next.x == c.destination.x && next.y == c.destination.y) {
                        clear_order(c);
                    }
                }
            }
        }
    }
    for (std::size_t side = 0; side < TEAMS; ++side) {
        const Team team = static_cast<Team>(side);
        for (std::size_t i = 0; i < S::CHAMPIONS; ++i) {
            Champion& c = champions_of(s, team)[i];
            if (c.alive == 1) {
                c.pos = keep_champion_inside(t, c.pos, walked[team][i]);
            }
        }
    }
}

template <class S, class T>
void champion_upkeep(S& s, const T& t) {
    const std::uint32_t now = now_subticks(s);
    for (std::size_t n = 0; n < TEAMS * S::CHAMPIONS; ++n) {
        const Team team = static_cast<Team>(n / S::CHAMPIONS);
        const std::size_t i = n % S::CHAMPIONS;
        Champion& c = champions_of(s, team)[i];
        // Levels. A new level adds its HP and mana to what the champion has as well. A dead
        // champion can gain one from a kill, and comes back with that level's HP and mana.
        while (c.level < CHAMPION_MAX_LEVEL && c.xp >= t.champion[c.level].xp_for_next) {
            const ChampionStats was = stats_of(s, t, team, i);
            c.level += 1;
            if (c.alive == 1) {
                const ChampionStats is = stats_of(s, t, team, i);
                c.hp += is.max_hp - was.max_hp;
                c.mana += is.max_mana - was.max_mana;
            }
        }
        if (c.alive == 0) {
            continue;
        }
        const ChampionStats stats = stats_of(s, t, team, i);

        // A recall that was not interrupted ends at the fountain.
        if (c.order == Order::Recall && c.recall_ends_at <= now) {
            clear_order(c);
            c.pos = champion_spawn(t, team, i);
            note_recall(s, t, team, i);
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
        if (distance_squared(c.pos, fountain_position(t, team)) <= r * r) {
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

template void apply_champion_order(State&, const Tuning&, Team, std::size_t, const ChampionOrder&);
template void apply_champion_order(RiftState&, const RiftTuning&, Team, std::size_t, const ChampionOrder&);
template void respawn_champions(State&, const Tuning&);
template void respawn_champions(RiftState&, const RiftTuning&);
template void move_champions(State&, const Tuning&);
template void move_champions(RiftState&, const RiftTuning&);
template void champion_upkeep(State&, const Tuning&);
template void champion_upkeep(RiftState&, const RiftTuning&);

}  // namespace lanesim
