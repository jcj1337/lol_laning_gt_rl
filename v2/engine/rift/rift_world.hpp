// What the full map answers to the questions the shared rules ask, in the order of
// core/lane_world.hpp, and the phases that only the full map has.
#pragma once

#include <algorithm>
#include <array>
#include <memory>
#include <span>

#include "phases.hpp"
#include "rift_command.hpp"
#include "rift_state.hpp"
#include "tick.hpp"

namespace lanesim {

// One monster kind at one level.
struct MonsterStats {
    std::int32_t max_hp;         // hundredths
    std::int32_t attack_damage;  // hundredths
    std::int32_t armor;          // thousandths
    std::int32_t magic_resist;   // thousandths
    std::int32_t xp;             // hundredths, shared by the living allies near
    std::int32_t gold;           // hundredths, for the killer
};

// The way one lane's minions of one team walk.
struct LanePath {
    std::array<Vec2, MAX_PATH_POINTS> points;
    std::array<Vec2, MAX_PATH_POINTS> along;    // the direction of the piece that starts at a point, length 1
    std::array<float, MAX_PATH_POINTS> length;  // of that piece
    std::size_t count;
};

// The rules converted into the units of the tick. It is a Tuning, with the lane's values in it, and
// what only the full map needs.
struct RiftTuning : Tuning {
    explicit RiftTuning(const RiftRules& rules);

    RiftValues rift;
    std::shared_ptr<const RiftMap> map;
    std::array<Vec2, TEAMS> fountains;
    std::array<std::array<Vec2, STRUCTURES>, TEAMS> structures;
    std::array<std::array<LanePath, LANE_COUNT>, TEAMS> paths;
    std::array<Vec2, CAMPS> camps;
    std::array<Vec2, MONSTER_SLOTS> homes;  // where each monster stands in its camp
    std::array<std::array<MonsterStats, CHAMPION_MAX_LEVEL + 1>, MONSTER_KINDS> monsters;  // by [kind][level]
    float herald_step;  // units per tick
};

// What the bits of Minion::marks mean beside the two that say which team sees it.
inline constexpr std::size_t STRENGTHENED_BIT = 2;  // it walks with a champion that has the Baron's buff
inline constexpr std::uint8_t MARK_ONE_CHARGE = 8;    // the summoned Herald counts her charges from this bit up
inline bool is_strengthened(const Minion& m) { return has_bit(m.marks, STRENGTHENED_BIT); }

// Around a Nexus the three lanes come together. Outside this distance they are too far apart for
// their minions to meet.
inline constexpr float BASE_RADIUS = 3600.0f;

inline std::span<Champion, TEAM_SIZE> champions_of(RiftState& s, Team team) { return s.champions[team]; }
inline std::span<const Champion, TEAM_SIZE> champions_of(const RiftState& s, Team team) { return s.champions[team]; }
inline std::span<Area, TEAM_SIZE> areas_of(RiftState& s, Team team) { return s.areas[team]; }
inline const RoleValues& role_of(const RiftState& s, const RiftTuning& t, Team team, std::size_t i) {
    return t.rift.role[static_cast<std::size_t>(s.fighters[team][i].role)];
}

// Level, items, role, buffs and dragons together.
ChampionStats stats_of(const RiftState& s, const RiftTuning& t, Team team, std::size_t i);
// The same for an attack on the champion's present target: the grubs' buff adds to attacks on structures.
ChampionStats attacks_of(const RiftState& s, const RiftTuning& t, Team team, std::size_t i);
struct Defences {
    std::int32_t armor;         // thousandths
    std::int32_t magic_resist;  // thousandths
};
inline Defences defences_of(const RiftState& s, const RiftTuning& t, Team team, std::size_t i) {
    const ChampionStats& base = t.champion[s.champions[team][i].level];
    const std::int32_t share = SHARE_SCALE + t.rift.dragon.mountain_share * s.sides[team].dragons[static_cast<std::size_t>(Element::Mountain)];
    Defences sum{.armor = base.armor, .magic_resist = base.magic_resist};
    const std::array<std::uint8_t, GEAR>& owned = s.fighters[team][i].gear;
    for (std::size_t n = 0; n < GEAR; ++n) {
        sum.armor += owned[n] * t.rift.gear[n].armor;
        sum.magic_resist += owned[n] * t.rift.gear[n].magic_resist;
    }
    return {.armor = share_of(sum.armor, share), .magic_resist = share_of(sum.magic_resist, share)};
}
inline float attack_range_of(const RiftState& s, const RiftTuning& t, Team team, std::size_t i) {
    return static_cast<float>(role_of(s, t, team, i).attack_range);
}

inline Vec2 tower_position(const RiftTuning& t, Team team, std::size_t slot) { return t.structures[team][slot]; }
inline float tower_radius(const RiftTuning& t, std::size_t slot) {
    return slot < FIRST_INHIBITOR ? t.tower_radius
           : slot < NEXUS         ? static_cast<float>(t.rift.structures.inhibitor_radius)
                                  : static_cast<float>(t.rift.structures.nexus_radius);
}
std::int32_t structure_max_hp(const RiftTuning& t, std::size_t slot);
inline bool tower_shoots(const RiftState&, std::size_t slot) { return slot < FIRST_INHIBITOR; }
inline std::int32_t tower_shot_damage(const RiftTuning& t, std::size_t slot, std::uint32_t now) {
    return tower_attack_damage(t.values, slot < LANE_TOWERS && slot % 3 == 0 ? OUTER_TOWER : INNER_TOWER, now);
}
bool tower_is_exposed(const RiftState& s, Team team, std::size_t slot);
inline bool tower_takes_damage(const RiftState& s, Team team, std::size_t slot) { return tower_is_exposed(s, team, slot); }
std::int32_t tower_armor(const RiftState& s, const RiftTuning& t, Team team, std::size_t slot);
std::int32_t tower_takes(const RiftState& s, const RiftTuning& t, Team team, std::size_t slot, std::int32_t amount);
// The share of its damage that a minion does to a structure. A super minion does little to inhibitors and the Nexus.
std::int32_t structure_damage_share(const RiftTuning& t, MinionKind kind, std::size_t slot);

inline Vec2 fountain_position(const RiftTuning& t, Team team) { return t.fountains[team]; }
Vec2 champion_spawn(const RiftTuning& t, Team team, std::size_t i);
std::uint32_t recall_time_of(const RiftState& s, const RiftTuning& t, Team team, std::size_t i);
inline void note_recall(RiftState&, const RiftTuning&, Team, std::size_t) {}

// Whether `team` sees champion `i` of the other team, as of the last refresh (rift_vision.cpp).
inline bool sees_champion(const RiftState& s, Team team, std::size_t i) { return has_bit(s.fighters[enemy_of(team)][i].seen_by, team); }
bool can_see_target(const RiftState& s, Team team, EntityRef ref);

inline std::size_t attacked_ally(const RiftState& s, Team team, std::size_t i) { return s.fighters[team][i].victim; }
inline bool was_hit_last_tick(const RiftState& s, Team team, std::size_t victim, std::size_t attacker) {
    const std::uint32_t hit_at = s.fighters[team][victim].hit_by_at[attacker];
    return hit_at != 0 && now_subticks(s) - hit_at == SUBTICKS_PER_TICK;
}

void note_champion_attack(RiftState& s, const RiftTuning& t, Team team, std::size_t i);
void note_hits_by(RiftState& s, Team team, std::size_t i, std::uint8_t attackers);
void record_damage(RiftState& s, Team team, std::uint8_t champion, RefKind target, std::int32_t amount);
void record_damage_taken(RiftState& s, Team team, std::size_t i, std::int64_t amount);
// What the red buff, a soul and the Elder's buff add to an attack that lands on a champion.
std::int32_t bonus_on_hit(RiftState& s, const RiftTuning& t, Team team, std::uint8_t champion);

Vec2 march_direction(const RiftTuning& t, Team team, Minion& m);
inline float minion_step(const RiftState&, const RiftTuning& t, Team, const Minion& m, float step) {
    return m.kind == MinionKind::Herald ? t.herald_step : step;
}
inline bool lanes_meet(const RiftTuning& t, Vec2 p) {
    return distance_squared(p, t.structures[0][NEXUS]) < BASE_RADIUS * BASE_RADIUS || distance_squared(p, t.structures[1][NEXUS]) < BASE_RADIUS * BASE_RADIUS;
}
inline Vec2 keep_minion_inside(const RiftTuning& t, Vec2 from, Vec2 to) { return t.map->slide(from, to); }
inline Vec2 walk_around_walls(const RiftTuning& t, Vec2 from, Vec2 to) { return t.map->slide(from, to); }
inline Vec2 keep_champion_inside(const RiftTuning& t, Vec2 from, Vec2 to) { return t.map->slide(from, to); }
// Where something at `pos` walks now to get to `goal`: straight there, or to the next corner.
Vec2 follow_way(const RiftMap& map, Way& way, std::uint8_t& on_way, Vec2 pos, Vec2 goal);
inline Vec2 way_to(RiftState& s, const RiftTuning& t, Team team, std::size_t i, Vec2 goal) {
    Fighter& f = s.fighters[team][i];
    return follow_way(*t.map, f.way, f.on_way, s.champions[team][i].pos, goal);
}

std::int32_t minion_attack_damage(const RiftState& s, const RiftTuning& t, Team team, const Minion& m);
float minion_attack_range(const RiftTuning& t, const Minion& m);
std::int32_t minion_takes_from_minion(const RiftTuning& t, const Minion& m, std::int32_t amount);
std::int32_t minion_takes_from_champion(const RiftTuning& t, const Minion& m, std::int32_t amount);
bool charges_at_tower(RiftState& s, const RiftTuning& t, Team team, Minion& m, Damage<RiftState>& damage);
void pay_for_minion(RiftState& s, const RiftTuning& t, Team team, std::size_t killer, const Minion& m);
void give_minion_xp(RiftState& s, const RiftTuning& t, Team team, const Minion& m);

// Gold and healing go through these, so that the ledger always agrees with the champion.
void give_gold(RiftState& s, Team team, std::size_t i, std::int32_t amount, GoldSource source);
void give_xp(RiftState& s, Team team, std::size_t i, std::int64_t amount);
void heal(RiftState& s, const RiftTuning& t, Team team, std::size_t i, std::int64_t amount);

// A number that depends only on the seed, on what is drawn and on how often it was drawn before.
enum class Draw : std::uint8_t { Element = 1, ScuttlerSide = 2, KillTie = 3, LastHitTie = 4, MinionTurn = 5, MonsterTurn = 6, Build = 7 };
std::uint32_t draw(std::uint64_t seed, Draw what, std::uint32_t count);
// A number for each champion of a team, for hits on one unit that began together: the smallest was
// first. The numbers depend on the unit's serial alone, so both teams of a mirrored game draw the same.
std::array<std::uint32_t, TEAM_SIZE> turns_at(const RiftState& s, const Minion& m);
std::array<std::uint32_t, TEAM_SIZE> turns_at(const RiftState& s, const Monster& m);

// The lane whose path passes closest to a point, and the piece of the path that does.
struct LanePlace {
    std::uint8_t lane;
    std::uint8_t leg;
    float distance;
};
LanePlace place_in_lane(const RiftTuning& t, Team team, std::uint8_t lane, Vec2 p);
LanePlace nearest_lane(const RiftTuning& t, Team team, Vec2 p);
// How far along a lane's path the point of the path nearest to `p` is, as the minions of `team` walk it.
float progress_in_lane(const RiftTuning& t, Team team, std::size_t lane, Vec2 p);
float lane_length(const RiftTuning& t, Team team, std::size_t lane);

// ------------------------------------------------------------------- monsters (rift_monsters.cpp)
inline std::size_t camp_of_slot(std::size_t slot) {
    std::size_t camp = 0;
    while (CAMP_SLOTS[camp + 1] <= slot) {
        camp += 1;
    }
    return camp;
}
bool camp_is_alive(const RiftState& s, std::size_t camp);
// What a slain dragon leaves the team for the rest of the game, and the soul when it was the last one needed.
void give_dragon(RiftState& s, const RiftTuning& t, Team team, Element element);
const Monster* find_monster(const RiftState& s, EntityRef ref);
TargetSpot locate_monster(const RiftState& s, const RiftTuning& t, EntityRef ref);
void land_attack_on_monster(RiftState& s, const RiftTuning& t, Team team, const Projectile& p, Damage<RiftState>& damage);
void land_area_on_monsters(RiftState& s, const RiftTuning& t, Team team, std::uint8_t caster, const Area& area, Damage<RiftState>& damage);
// Adds a hit of `amount`, whatever caused it, to the damage of this tick.
void hit_monster(RiftState& s, Damage<RiftState>& damage, Team team, std::uint8_t champion, std::size_t slot, std::uint32_t began, std::int32_t amount);
void spawn_camp(RiftState& s, const RiftTuning& t, std::size_t camp);
// Takes the camp's monsters away and sets when it returns, as after a kill but without a reward.
void clear_camp(RiftState& s, const RiftTuning& t, std::size_t camp);
void spawn_due_camps(RiftState& s, const RiftTuning& t);           // phase 2
void choose_monster_targets(RiftState& s, const RiftTuning& t);    // phase 3
void move_monsters(RiftState& s, const RiftTuning& t);             // phase 4
void run_monster_attacks(RiftState& s, const RiftTuning& t, Damage<RiftState>& damage);        // phase 5
void apply_damage_to_monsters(RiftState& s, const RiftTuning& t, const Damage<RiftState>& damage);  // phases 7 and 8

// --------------------------------------------------------------------- vision (rift_vision.cpp)
// Sight is looked at every few ticks, because it costs more than any other phase and a tenth of a
// second changes little.
inline constexpr std::uint32_t VISION_EVERY = 4;
void refresh_vision(RiftState& s, const RiftTuning& t);

// ----------------------------------------------------------------------- the tick (rift_tick.cpp)
void place_ward(RiftState& s, const RiftTuning& t, Team team, std::size_t i, Vec2 pos);
void advance(RiftState& s, const RiftTuning& t, std::span<const RiftCommand> commands);

}  // namespace lanesim
