// The phases of a tick that stage S2 added, and the small helpers they share. tick.cpp
// calls them in the fixed order of docs/v2/architecture.md section 2.1.
//
// Each phase reads the state as it was when the phase began. A phase in which one unit
// reads another takes a copy of what it reads first, so no unit sees another's update from
// the same phase and a slot number never gives an advantage.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>

#include "state.hpp"
#include "tick.hpp"

namespace lanesim {

// One hit on a minion by a minion or a tower, kept so that kill credit can be decided.
struct Hit {
    std::uint32_t began;  // sub-ticks: when the attack that caused it began
    std::int32_t amount;  // hundredths
    std::uint8_t team;    // the team of the minion that was hit
    std::uint8_t slot;
};
// Each minion lands at most one melee hit in a tick, and each projectile lands at most once.
inline constexpr std::size_t MAX_HITS = TEAMS * (MINIONS_PER_TEAM + PROJECTILES_PER_TEAM);

// The damage of one tick, collected by the attack and projectile phases and applied
// together afterwards, so that two units can kill each other on the same tick.
struct Damage {
    // Hundredths, by [team hit][slot]. Minion hits are kept apart from tower shots because
    // the last-hit grace applies to minion damage only. The sums are 64 bits wide: one hit
    // fits in 32, and a dozen of the largest hits a ruleset allows do not.
    std::array<std::array<std::int64_t, MINIONS_PER_TEAM>, TEAMS> minions_from_minions{};
    std::array<std::array<std::int64_t, MINIONS_PER_TEAM>, TEAMS> minions_from_towers{};
    std::array<std::array<std::int64_t, TOWERS_PER_TEAM>, TEAMS> towers{};
    // A champion's hits on minions, by attack or by the Orb, and when the earliest of them began.
    std::array<std::array<std::int64_t, MINIONS_PER_TEAM>, TEAMS> minions_from_champion{};
    std::array<std::array<std::uint32_t, MINIONS_PER_TEAM>, TEAMS> champion_hit_began{};
    std::array<std::int64_t, TEAMS> champions{};                 // by team hit
    std::array<std::uint8_t, TEAMS> champions_hit_by_champion{};  // 1 when the enemy champion was among the sources
    std::array<Hit, MAX_HITS> hits{};
    std::size_t hit_count = 0;
};

inline Team enemy_of(Team team) { return static_cast<Team>(1 - team); }

// Gold and experience stop at the largest number they can hold.
inline std::int32_t saturating_add(std::int32_t a, std::int64_t b) {
    return static_cast<std::int32_t>(std::min<std::int64_t>(a + b, std::numeric_limits<std::int32_t>::max()));
}

inline std::uint32_t now_subticks(const State& s) { return s.tick * SUBTICKS_PER_TICK; }

inline float distance_squared(Vec2 a, Vec2 b) {
    const float dx = a.x - b.x;
    const float dy = a.y - b.y;
    return dx * dx + dy * dy;
}

// Team 0's towers stand at negative x and positive y, beside the line the minions walk.
// Team 1's are the mirror image.
inline Vec2 tower_position(const Tuning& t, Team team, std::size_t slot) {
    const Vec2 p = slot == OUTER_TOWER ? t.outer_tower : t.inner_tower;  // team 1's
    return team == 0 ? Vec2{-p.x, -p.y} : p;
}

// Where a team's champion appears at the start, after a recall and after a death.
inline Vec2 fountain_position(const Tuning& t, Team team) { return {team == 0 ? -t.fountain_x : t.fountain_x, 0.0f}; }

// A tower can be attacked while it stands, and the inner one only after the outer has fallen.
inline bool tower_is_exposed(const State& s, Team team, std::size_t slot) {
    return s.towers[team][slot].alive == 1 && (slot == OUTER_TOWER || s.towers[team][OUTER_TOWER].alive == 0);
}

// Where the target of one of `team`'s units stands and how large it is. `found` is false
// when the reference is empty or its target is gone.
struct TargetSpot {
    bool found;
    Vec2 pos;
    float radius;
};
TargetSpot locate_target(const State& s, const Tuning& t, Team team, EntityRef ref);

// Phase 3. Minions and towers choose whom to attack.
void select_targets(State& s, const Tuning& t);
// Phase 4, second half. Minions walk, then overlapping minions push apart. They read the
// champions' new positions.
void move_minions(State& s, const Tuning& t);
// Phase 5. Windups end in a hit or a launch, and new windups begin. Returns false after
// setting state.failure when a projectile has no free slot.
bool run_attacks(State& s, const Tuning& t, Damage& damage);
// Phase 6. Projectiles fly toward their targets and hit.
void fly_projectiles(State& s, const Tuning& t, Damage& damage);
// Phase 6, second half. Marked areas whose time has come damage the enemies that stand in them.
void land_areas(State& s, const Tuning& t, Damage& damage);
// Phase 7. All of the tick's damage is applied at once.
void apply_damage(State& s, const Tuning& t, const Damage& damage);
// Phase 8. Minions at zero HP, or past their grace time, leave the lane and give experience.
// An outer tower at zero HP falls. A champion at zero HP, or inside the enemy fountain, dies.
void remove_dead(State& s, const Tuning& t);

// Champions (champion.cpp).
// The living unit an Attack command names, or an empty reference.
EntityRef command_target(const State& s, const Command& command);
// Phase 1, for an order, a cast or a sandbox command on a champion.
void apply_champion_command(State& s, const Tuning& t, const Command& command);
// Phase 2. A dead champion whose time has come stands at its fountain again.
void respawn_champions(State& s, const Tuning& t);
// Phase 4, first half. Champions walk: to a point, or into range of what they attack.
void move_champions(State& s, const Tuning& t);
// Part of phase 8.
void kill_champions(State& s, const Tuning& t);
// Phase 9. Levels, the end of a recall, regeneration of HP and mana, the fountain.
void champion_upkeep(State& s, const Tuning& t);

}  // namespace lanesim
