// The shape of what an agent on the full map reads and writes (docs/v2/full_map.md section 8). The
// lane's interface is in layout.hpp, and the two share nothing but their style.
//
// There are ten seats: seat = team * 5 + champion. Everything is seen from the observer's own base
// at the bottom left, for both teams: positions are turned, and lanes, structures and camps are
// renumbered. The two pits are not images of each other, so the clock section says which team one is.
//
// An observation holds what the seat's team can know and nothing else: units it sees now, places
// where it last saw somebody, and what the game announces to everybody. It holds no judgement, such
// as who is stronger or where one should be.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "layout.hpp"
#include "rift_items.hpp"
#include "rift_types.hpp"

namespace lanesim::env {

inline constexpr std::size_t RIFT_SEATS = TEAMS * TEAM_SIZE;

inline constexpr std::size_t UNIT_ROWS = 16;         // the nearest enemy minions and monsters in sight
inline constexpr std::size_t ALLY_MINION_ROWS = 12;  // the nearest allied minions
inline constexpr float NEAR = 2000.0f;               // both within this distance
// Along each lane the visible minions of both teams are counted in this many equal pieces, as they
// are on the minimap. Piece 0 starts at the own Nexus.
inline constexpr std::size_t LANE_PIECES = 16;

struct RiftSection {
    std::string_view name;
    std::size_t rows;
    std::size_t width;
};
inline constexpr std::array<RiftSection, 15> RIFT_SECTIONS{{
    {"clock", 1, 2},           // game time in units of 30 minutes, which team
    {"self", 1, 37},           // the champion, its timers, buffs, order and role
    {"items", 1, GOODS},       // how many of each it owns
    {"shop", 1, 2},            // what the next item of its build still costs, and the gold that is missing for it
    {"champions", 10, 13},     // the own five by role, then the enemy's five by role
    {"structures", 30, 5},     // the own fifteen, then the enemy's
    {"camps", CAMPS, 5},       // the own jungle, the enemy's, the two scuttlers, the dragon, the pit
    {"pit", 1, 3 + ELEMENTS},  // what the pit holds next, and the element of the dragons from the third on
    {"teams", TEAMS, 14},      // the own team, then the enemy: kills, objectives, inhibitors
    {"own_minions_by_lane", LANE_COUNT, LANE_PIECES},
    {"enemy_minions_by_lane", LANE_COUNT, LANE_PIECES},
    {"units", UNIT_ROWS, 13},
    {"ally_minions", ALLY_MINION_ROWS, 5},
    {"marked_ground", TEAM_SIZE, 4},  // where an Orb of a visible enemy will land
    {"wards", TEAM_SIZE * WARDS_PER_CHAMPION, 4},  // the own team's
}};
inline constexpr std::size_t rift_section_at(std::size_t section) {
    std::size_t at = 0;
    for (std::size_t i = 0; i < section; ++i) {
        at += RIFT_SECTIONS[i].rows * RIFT_SECTIONS[i].width;
    }
    return at;
}
inline constexpr std::size_t RIFT_OBS_SIZE = rift_section_at(RIFT_SECTIONS.size());

inline constexpr float MAP_SCALE = 7000.0f;  // for places anywhere on the map. Near units use DISTANCE_SCALE.

// How a seat is played.
enum class Control : std::uint8_t {
    Orders = 0,  // the agent gives an order in each environment step
    Job = 1,     // the agent names a job, and the scripted hand of rift_bots.cpp carries it out
    Script = 2,  // nothing is asked of the agent
};

// An action is four numbers. A seat under Control::Orders reads all of them as below, one under
// Control::Job reads the first as a job.
enum class RiftVerb : std::uint8_t {
    Continue = 0,
    Stop = 1,
    Move = 2,  // reads direction and distance. Walls are walked around.
    Attack = 3,  // reads unit
    Recall = 4,
    CastAtUnit = 5,
    CastAtPoint = 6,  // direction and distance, at most the Orb's range
    Ward = 7,         // direction and distance, at most a ward's range
    Smite = 8,        // reads unit
    CallHerald = 9,
};
// There is no verb for buying. Every seat follows its build whenever it can shop (bots/rift_shop.hpp).
inline constexpr std::size_t RIFT_VERBS = 10;
inline constexpr std::array<float, 4> RIFT_DISTANCES{150.0f, 500.0f, 1500.0f, 4000.0f};
// The rows of "units", then the enemy champions by role, then the nearest enemy structure that can be attacked.
inline constexpr std::size_t RIFT_UNIT_CHAMPIONS = UNIT_ROWS;
inline constexpr std::size_t RIFT_UNIT_STRUCTURE = UNIT_ROWS + TEAM_SIZE;
inline constexpr std::size_t RIFT_UNIT_CHOICES = UNIT_ROWS + TEAM_SIZE + 1;
inline constexpr std::array<std::size_t, ACTION_HEADS> RIFT_HEAD_SIZES{RIFT_VERBS, DIRECTIONS, RIFT_DISTANCES.size(), RIFT_UNIT_CHOICES};
inline constexpr std::size_t RIFT_MASK_SIZE = RIFT_VERBS + RIFT_UNIT_CHOICES;

// The jobs: what the script would do, rest, then a lane to farm, a lane to push, a camp to clear and
// an enemy to hunt. Lanes and camps are numbered as the observer sees them.
inline constexpr std::size_t JOB_SCRIPT = 0;
inline constexpr std::size_t JOB_REST = 1;
inline constexpr std::size_t JOB_FARM = 2;
inline constexpr std::size_t JOB_PUSH = JOB_FARM + LANE_COUNT;
inline constexpr std::size_t JOB_CLEAR = JOB_PUSH + LANE_COUNT;
inline constexpr std::size_t JOB_HUNT = JOB_CLEAR + CAMPS;
inline constexpr std::size_t JOB_CHOICES = JOB_HUNT + TEAM_SIZE;

}  // namespace lanesim::env
