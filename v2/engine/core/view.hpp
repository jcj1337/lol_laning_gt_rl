// Read-only projections of the state for tools: the viewer and Python read these records
// instead of decoding the state's bytes themselves.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "state.hpp"

namespace lanesim {

// A target is named by kind (RefKind as a number), and then by serial for a minion or by
// slot for a tower. The target is always on the other team.
struct MinionView {
    float x;
    float y;
    std::uint32_t serial;
    std::int32_t hp;             // hundredths
    std::int32_t max_hp;         // hundredths
    std::int32_t attack_damage;  // hundredths
    std::uint32_t target_serial;
    std::uint32_t attack_ready_at;  // sub-ticks
    std::uint32_t windup_ends_at;   // sub-ticks, 0 unless winding up
    std::uint32_t retarget_at;      // sub-ticks
    std::uint8_t team;
    std::uint8_t kind;
    std::uint8_t action;  // Action as a number
    std::uint8_t engaged;
    std::uint8_t upgrades;
    std::uint8_t target_kind;
    std::uint8_t target_slot;
    std::uint8_t doomed;  // 1 while the last-hit grace holds it at 1 HP
};
static_assert(sizeof(MinionView) == 48);

struct TowerView {
    float x;
    float y;
    std::int32_t hp;      // hundredths
    std::int32_t max_hp;  // hundredths
    std::uint32_t target_serial;
    std::uint32_t attack_ready_at;
    std::uint32_t windup_ends_at;
    std::uint8_t team;
    std::uint8_t slot;    // OUTER_TOWER or INNER_TOWER
    std::uint8_t alive;
    std::uint8_t action;
    std::uint8_t target_kind;
    std::uint8_t exposed;  // 1 when it can be attacked
    std::uint8_t ramp;     // hits in a row on a champion
    std::uint8_t reserved;
};
static_assert(sizeof(TowerView) == 36);

struct ProjectileView {
    float x;
    float y;
    std::uint32_t target_serial;
    std::uint8_t team;  // the team that fired
    std::uint8_t source;  // ProjectileSource as a number
    std::uint8_t target_kind;
    std::uint8_t target_slot;
};
static_assert(sizeof(ProjectileView) == 16);

struct ChampionView {
    float x;
    float y;
    float destination_x;  // where a Move order leads, otherwise 0
    float destination_y;
    std::int32_t hp;             // hundredths
    std::int32_t max_hp;         // hundredths
    std::int32_t attack_damage;  // hundredths
    std::int32_t armor;          // thousandths
    std::int32_t gold;           // hundredths
    std::int32_t xp;             // hundredths
    std::int32_t xp_for_next;    // hundredths
    std::uint32_t creep_score;
    std::uint32_t target_serial;
    std::uint32_t attack_ready_at;  // sub-ticks
    std::uint32_t windup_began_at;  // sub-ticks, 0 unless winding up
    std::uint32_t windup_ends_at;   // sub-ticks, 0 unless winding up
    std::uint32_t attack_period;    // sub-ticks
    std::uint32_t respawn_at;       // sub-ticks, 0 unless dead
    std::uint32_t recall_ends_at;   // sub-ticks, 0 unless recalling
    std::uint32_t help_until;       // sub-ticks: until then enemy minions near its victim rank it first
    std::int32_t mana;              // hundredths
    std::int32_t max_mana;          // hundredths
    std::uint32_t orb_ready_at;     // sub-ticks
    std::int32_t orb_damage;        // hundredths, at its rank and before magic resistance
    std::int32_t orb_mana;          // hundredths, the cost of a cast
    std::uint32_t orb_cooldown;     // sub-ticks from one cast to the next
    std::int32_t ability_power;     // hundredths
    std::int32_t move_speed;        // units per second
    std::int32_t spendable_gold;    // hundredths
    std::array<std::uint8_t, ITEMS> items;  // how many of each it owns
    std::uint8_t team;
    std::uint8_t alive;
    std::uint8_t level;
    std::uint8_t order;   // Order as a number
    std::uint8_t action;  // Action as a number
    std::uint8_t target_kind;
    std::uint8_t target_slot;
    std::uint8_t orb_rank;  // 0 before it is learned
};
static_assert(sizeof(ChampionView) == 132);

// A marked part of the ground that has not landed yet.
struct AreaView {
    float x;
    float y;
    float radius;
    std::uint32_t lands_at;  // sub-ticks
    std::int32_t damage;     // hundredths, before magic resistance
    std::uint32_t team;      // the team that cast it
};
static_assert(sizeof(AreaView) == 24);

using AreaViews = std::array<AreaView, TEAMS>;
using ChampionViews = std::array<ChampionView, TEAMS>;
using MinionViews = std::array<MinionView, TEAMS * MINIONS_PER_TEAM>;
using TowerViews = std::array<TowerView, TEAMS * TOWERS_PER_TEAM>;
using ProjectileViews = std::array<ProjectileView, TEAMS * PROJECTILES_PER_TEAM>;

// Each writes one record per living unit, team 0 first, and returns how many it wrote.
// collect_towers writes all four towers, fallen ones included, with alive set to 0.
std::size_t collect_minions(const State& state, const RulesetValues& v, MinionViews& out);
std::size_t collect_towers(const State& state, const RulesetValues& v, TowerViews& out);
std::size_t collect_projectiles(const State& state, ProjectileViews& out);
std::size_t collect_areas(const State& state, const RulesetValues& v, AreaViews& out);
// Writes both champions, team 0 first, dead ones included with alive set to 0. Returns 2.
std::size_t collect_champions(const State& state, const RulesetValues& v, ChampionViews& out);

}  // namespace lanesim
