// What the lane game answers to the questions the shared rules ask.
//
// The rules of a tick are function templates. They are written once and compiled twice: for
// the lane's State and for the full map's RiftState. Where the two games differ, a rule calls
// a small function that both define under the same name. The compiler picks the version by the
// type of its arguments. This file holds the lane's versions. engine/rift/rift_world.hpp holds
// the others, in the same order.
#pragma once

#include <algorithm>
#include <span>

#include "command.hpp"
#include "phases.hpp"
#include "state.hpp"
#include "tick.hpp"

namespace lanesim {

// A span is a view of a row of objects that somebody else owns. This one has exactly one.
inline std::span<Champion, 1> champions_of(State& s, Team team) { return std::span<Champion, 1>(&s.champions[team], 1); }
inline std::span<const Champion, 1> champions_of(const State& s, Team team) { return std::span<const Champion, 1>(&s.champions[team], 1); }
inline std::span<Area, 1> areas_of(State& s, Team team) { return std::span<Area, 1>(&s.areas[team], 1); }

// What champion `i` of `team` has now, its items included.
inline ChampionStats stats_of(const State& s, const Tuning& t, Team team, std::size_t i) { return champion_stats(t, champions_of(s, team)[i]); }
// The same without its items, which add nothing to attacks, armor and magic resistance.
inline const ChampionStats& attacks_of(const State& s, const Tuning& t, Team team, std::size_t i) { return t.champion[champions_of(s, team)[i].level]; }
inline const ChampionStats& defences_of(const State& s, const Tuning& t, Team team, std::size_t i) { return attacks_of(s, t, team, i); }
inline float attack_range_of(const State&, const Tuning& t, Team, std::size_t) { return t.champion_attack_range; }

// Team 0's towers stand at negative x and positive y, beside the line the minions walk.
// Team 1's are the mirror image.
inline Vec2 tower_position(const Tuning& t, Team team, std::size_t slot) {
    const Vec2 p = slot == OUTER_TOWER ? t.outer_tower : t.inner_tower;  // team 1's
    return team == 0 ? Vec2{-p.x, -p.y} : p;
}
inline float tower_radius(const Tuning& t, std::size_t) { return t.tower_radius; }
inline bool tower_shoots(const State&, std::size_t) { return true; }
inline std::int32_t tower_shot_damage(const Tuning& t, std::size_t slot, std::uint32_t now) { return tower_attack_damage(t.values, slot, now); }

// A tower can be attacked while it stands, and the inner one only after the outer has fallen.
inline bool tower_is_exposed(const State& s, Team team, std::size_t slot) {
    return s.towers[team][slot].alive == 1 && (slot == OUTER_TOWER || s.towers[team][OUTER_TOWER].alive == 0);
}
// The inner tower cannot be damaged (decision D-13).
inline bool tower_takes_damage(const State&, Team, std::size_t slot) { return slot == OUTER_TOWER; }

// Both towers lose armor alike: a fixed amount at the start of each minute from a set time.
inline std::int32_t tower_armor(const State& s, const Tuning& t, Team, std::size_t) {
    const std::uint32_t now = now_subticks(s);
    if (now < t.tower_armor_decay_from) {
        return t.tower_armor;
    }
    const std::uint32_t minute = 60 * TICKS_PER_SECOND * SUBTICKS_PER_TICK;
    const std::int64_t lost = std::int64_t{1 + (now - t.tower_armor_decay_from) / minute} * t.tower_armor_decay_per_minute;
    return static_cast<std::int32_t>(std::max<std::int64_t>(t.tower_armor - lost, 0));
}

// What a hit that `amount` is left of after armor takes from a tower.
inline std::int32_t tower_takes(const State&, const Tuning&, Team, std::size_t, std::int32_t amount) { return amount; }
inline std::int32_t structure_damage_share(const Tuning& t, MinionKind kind, std::size_t) { return t.kinds[static_cast<std::size_t>(kind)].tower_damage_share; }

// Where a team's champions appear at the start, after a recall and after a death.
inline Vec2 fountain_position(const Tuning& t, Team team) { return {team == 0 ? -t.fountain_x : t.fountain_x, 0.0f}; }
inline Vec2 champion_spawn(const Tuning& t, Team team, std::size_t) { return fountain_position(t, team); }
inline std::uint32_t recall_time_of(const State&, const Tuning& t, Team, std::size_t) { return t.recall_time; }
inline void note_recall(State&, const Tuning&, Team, std::size_t) {}

// The living unit an Attack command names, or an empty reference.
EntityRef command_target(const State& s, const Command& command);

// Everything is seen in the lane.
inline bool sees_champion(const State&, Team, std::size_t) { return true; }
inline bool can_see_target(const State&, Team, EntityRef) { return true; }

// The lane has one champion a side, so the victim of an attack on a champion is known.
inline std::size_t attacked_ally(const State&, Team, std::size_t) { return 0; }
// Whether champion `attacker` of the other team damaged champion `victim` of `team` in the tick before this one.
inline bool was_hit_last_tick(const State& s, Team team, std::size_t, std::size_t) {
    const std::uint32_t hit_at = s.champions[team].champion_hit_at;
    return hit_at != 0 && now_subticks(s) - hit_at == SUBTICKS_PER_TICK;
}

// What the full map remembers of an attack that begins and of damage that is done.
inline void note_champion_attack(State&, const Tuning&, Team, std::size_t) {}
inline void note_hits_by(State&, Team, std::size_t, std::uint8_t) {}
inline void record_damage(State&, Team, std::uint8_t, RefKind, std::int32_t) {}
inline void record_damage_taken(State&, Team, std::size_t, std::int64_t) {}
inline std::int32_t bonus_on_hit(State&, const Tuning&, Team, std::uint8_t) { return 0; }

// The direction a minion without a target walks in: toward the centre line, a fixed distance
// ahead. Team 0 walks toward positive x.
inline Vec2 march_direction(const Tuning& t, Team team, Minion& m) { return {side_of(team) * t.march_lookahead, -m.pos.y}; }
inline float minion_step(const State&, const Tuning&, Team, const Minion&, float step) { return step; }
// Whether minions of different lanes can meet at this place.
inline bool lanes_meet(const Tuning&, Vec2) { return false; }
// The lane's sides and ends are walls.
inline Vec2 keep_minion_inside(const Tuning& t, Vec2, Vec2 to) {
    return {std::clamp(to.x, -t.spawn_x, t.spawn_x), std::clamp(to.y, -t.half_width, t.half_width)};
}
inline Vec2 walk_around_walls(const Tuning&, Vec2, Vec2 to) { return to; }
// A champion may leave the minions' part of the lane and walk on to a fountain.
inline Vec2 keep_champion_inside(const Tuning& t, Vec2, Vec2 to) {
    return {std::clamp(to.x, -t.fountain_x, t.fountain_x), std::clamp(to.y, -t.half_width, t.half_width)};
}
// The point to walk toward on the way to `goal`. Nothing stands in the way in the lane.
inline Vec2 way_to(State&, const Tuning&, Team, std::size_t, Vec2 goal) { return goal; }

inline std::int32_t minion_attack_damage(const State&, const Tuning& t, Team, const Minion& m) {
    return t.stats[static_cast<std::size_t>(m.kind)][m.upgrades].attack_damage;
}

inline float minion_attack_range(const Tuning& t, const Minion& m) { return t.kinds[static_cast<std::size_t>(m.kind)].attack_range; }
inline std::int32_t minion_takes_from_minion(const Tuning&, const Minion&, std::int32_t amount) { return amount; }
inline std::int32_t minion_takes_from_champion(const Tuning&, const Minion&, std::int32_t amount) { return amount; }
// Whether this attack is the charge of a summoned Herald, which the function then carries out.
inline bool charges_at_tower(State&, const Tuning&, Team, Minion&, Damage<State>&) { return false; }

// The order in which a team's champions hit a minion when their hits began together. Here a team has one.
inline std::array<std::uint32_t, 1> turns_at(const State&, const Minion&) { return {0}; }

// Rewards. The champion that kills a minion is paid.
inline void pay_for_minion(State& s, const Tuning& t, Team team, std::size_t, const Minion& m) {
    Champion& killer = s.champions[team];
    killer.gold = saturating_add(killer.gold, minion_gold(t.values, m.kind, m.upgrades));
    killer.creep_score += 1;
}
// Experience goes to the enemy champion when it is alive and near, whoever made the kill.
inline void give_minion_xp(State& s, const Tuning& t, Team team, const Minion& m) {
    Champion& watcher = s.champions[team];
    if (watcher.alive == 1 && distance_squared(watcher.pos, m.pos) <= t.xp_range * t.xp_range) {
        watcher.xp = saturating_add(watcher.xp, t.kinds[static_cast<std::size_t>(m.kind)].xp);
    }
}

}  // namespace lanesim
