// The shape of what a learning agent reads and writes: the observation vector, the action
// heads and the action mask (docs/v2/learning_interface.md).
//
// One observation is OBS_SIZE floats in the sections of OBS_SECTIONS. A section is a
// number of rows of equal width, so a later encoder can read the same vector as a table of
// entities. Every position is relative to the observer and reflected for team 1, so both
// seats see their own base at negative x.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "types.hpp"

namespace lanesim::env {

inline constexpr std::size_t SEATS = TEAMS;

// The nearest minions of each team and the nearest shots in flight get a row each. Units
// beyond these counts are not shown.
inline constexpr std::size_t MINION_ROWS = 16;
inline constexpr std::size_t PROJECTILE_ROWS = 12;
inline constexpr std::size_t TOWER_ROWS = TEAMS * TOWERS_PER_TEAM;

inline constexpr std::size_t CLOCK_WIDTH = 2;
inline constexpr std::size_t PRIVATE_WIDTH = 12;
inline constexpr std::size_t SELF_WIDTH = 7;
inline constexpr std::size_t ENEMY_WIDTH = 12;
inline constexpr std::size_t TOWER_WIDTH = 6;
inline constexpr std::size_t MINION_WIDTH = 10;
inline constexpr std::size_t PROJECTILE_WIDTH = 9;

struct ObsSection {
    std::string_view name;
    std::size_t offset;
    std::size_t rows;
    std::size_t width;
    // True when the section shows the game as it was `observation_delay` ticks before the
    // decision. False when it shows what the player knows at once: its own orders and timers.
    bool delayed;
};

inline constexpr std::size_t CLOCK_AT = 0;
inline constexpr std::size_t PRIVATE_AT = CLOCK_AT + CLOCK_WIDTH;
inline constexpr std::size_t SELF_AT = PRIVATE_AT + PRIVATE_WIDTH;
inline constexpr std::size_t ENEMY_AT = SELF_AT + SELF_WIDTH;
inline constexpr std::size_t TOWERS_AT = ENEMY_AT + ENEMY_WIDTH;
inline constexpr std::size_t ALLY_MINIONS_AT = TOWERS_AT + TOWER_ROWS * TOWER_WIDTH;
inline constexpr std::size_t ENEMY_MINIONS_AT = ALLY_MINIONS_AT + MINION_ROWS * MINION_WIDTH;
inline constexpr std::size_t PROJECTILES_AT = ENEMY_MINIONS_AT + MINION_ROWS * MINION_WIDTH;
inline constexpr std::size_t OBS_SIZE = PROJECTILES_AT + PROJECTILE_ROWS * PROJECTILE_WIDTH;

inline constexpr std::array<ObsSection, 8> OBS_SECTIONS{{
    {"clock", CLOCK_AT, 1, CLOCK_WIDTH, false},
    {"private", PRIVATE_AT, 1, PRIVATE_WIDTH, false},
    {"self", SELF_AT, 1, SELF_WIDTH, true},
    {"enemy_champion", ENEMY_AT, 1, ENEMY_WIDTH, true},
    {"towers", TOWERS_AT, TOWER_ROWS, TOWER_WIDTH, true},
    {"ally_minions", ALLY_MINIONS_AT, MINION_ROWS, MINION_WIDTH, true},
    {"enemy_minions", ENEMY_MINIONS_AT, MINION_ROWS, MINION_WIDTH, true},
    {"projectiles", PROJECTILES_AT, PROJECTILE_ROWS, PROJECTILE_WIDTH, true},
}};

// Divisors that bring each quantity to the order of one. They change no decision.
inline constexpr float DISTANCE_SCALE = 1000.0f;       // units of length
inline constexpr float HP_UNIT_SCALE = 100.0f;         // hit points, also attack damage
inline constexpr float CHAMPION_HP_SCALE = 2000.0f;    // hit points
inline constexpr float GOLD_SCALE = 1000.0f;           // gold
inline constexpr float CREEP_SCORE_SCALE = 100.0f;
inline constexpr float CLOCK_SCALE_SECONDS = 1200.0f;  // 20 minutes
inline constexpr float RESPAWN_SCALE_SECONDS = 60.0f;
// The reward is the change in the earned-gold difference divided by this (design.md section 13.1).
inline constexpr float REWARD_GOLD_SCALE = 100.0f;

// An action is one choice per head. Only the verb's own heads are read.
enum class Verb : std::uint8_t {
    Continue = 0,  // issue nothing: the current order carries on
    Stop = 1,
    Move = 2,    // reads the direction and distance heads
    Attack = 3,  // reads the unit head
    Recall = 4,
};
inline constexpr std::size_t VERBS = 5;
inline constexpr std::size_t DIRECTIONS = 16;
inline constexpr std::size_t DISTANCES = 4;
// The enemy minion rows in order, then the enemy champion, then the enemy tower that can be attacked.
inline constexpr std::size_t UNIT_CHAMPION = MINION_ROWS;
inline constexpr std::size_t UNIT_TOWER = MINION_ROWS + 1;
inline constexpr std::size_t UNIT_CHOICES = MINION_ROWS + 2;

inline constexpr std::size_t ACTION_HEADS = 4;  // verb, direction, distance, unit
inline constexpr std::array<std::size_t, ACTION_HEADS> HEAD_SIZES{VERBS, DIRECTIONS, DISTANCES, UNIT_CHOICES};

// How far a Move order reaches, by the distance head. A champion walks 11 units in a tick.
inline constexpr std::array<float, DISTANCES> MOVE_DISTANCES{50.0f, 150.0f, 400.0f, 1000.0f};

// The mask is one byte per verb and then one per unit choice: 1 when the choice can be taken.
inline constexpr std::size_t MASK_SIZE = VERBS + UNIT_CHOICES;

// What the environment reports about each seat beside its observation, for evaluation.
// None of it is shown to a policy.
inline constexpr std::size_t INFO_GOLD = 0;           // gold earned this episode
inline constexpr std::size_t INFO_CREEP_SCORE = 1;
inline constexpr std::size_t INFO_XP = 2;
inline constexpr std::size_t INFO_LEVEL = 3;
inline constexpr std::size_t INFO_HP_SHARE = 4;       // from 0 to 1
inline constexpr std::size_t INFO_DEATHS = 5;         // this episode
inline constexpr std::size_t INFO_MASKED_ORDERS = 6;  // actions the mask did not allow, taken as Continue
// Orders the engine refused when they were due, such as an attack on a minion that had died.
inline constexpr std::size_t INFO_STALE_ORDERS = 7;
inline constexpr std::size_t INFO_TICKS = 8;          // simulation ticks this episode has run
inline constexpr std::size_t INFO_SIZE = 9;

}  // namespace lanesim::env
