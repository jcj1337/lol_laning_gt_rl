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
inline constexpr std::size_t PRIVATE_WIDTH = 17;
inline constexpr std::size_t SELF_WIDTH = 7;
inline constexpr std::size_t ENEMY_WIDTH = 14;
inline constexpr std::size_t TOWER_WIDTH = 6;
inline constexpr std::size_t MINION_WIDTH = 10;
inline constexpr std::size_t PROJECTILE_WIDTH = 9;
inline constexpr std::size_t AREA_WIDTH = 4;
inline constexpr std::size_t INVENTORY_WIDTH = 1 + ITEMS;  // gold to spend, then how many of each item
inline constexpr std::size_t ENEMY_ITEMS_WIDTH = ITEMS;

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
// The observer's marked area, then the enemy's.
inline constexpr std::size_t AREAS_AT = PROJECTILES_AT + PROJECTILE_ROWS * PROJECTILE_WIDTH;
inline constexpr std::size_t INVENTORY_AT = AREAS_AT + TEAMS * AREA_WIDTH;
inline constexpr std::size_t ENEMY_ITEMS_AT = INVENTORY_AT + INVENTORY_WIDTH;
inline constexpr std::size_t OBS_SIZE = ENEMY_ITEMS_AT + ENEMY_ITEMS_WIDTH;

inline constexpr std::array<ObsSection, 11> OBS_SECTIONS{{
    {"clock", CLOCK_AT, 1, CLOCK_WIDTH, false},
    {"private", PRIVATE_AT, 1, PRIVATE_WIDTH, false},
    {"self", SELF_AT, 1, SELF_WIDTH, true},
    {"enemy_champion", ENEMY_AT, 1, ENEMY_WIDTH, true},
    {"towers", TOWERS_AT, TOWER_ROWS, TOWER_WIDTH, true},
    {"ally_minions", ALLY_MINIONS_AT, MINION_ROWS, MINION_WIDTH, true},
    {"enemy_minions", ENEMY_MINIONS_AT, MINION_ROWS, MINION_WIDTH, true},
    {"projectiles", PROJECTILES_AT, PROJECTILE_ROWS, PROJECTILE_WIDTH, true},
    {"areas", AREAS_AT, TEAMS, AREA_WIDTH, true},
    {"inventory", INVENTORY_AT, 1, INVENTORY_WIDTH, false},
    {"enemy_items", ENEMY_ITEMS_AT, 1, ENEMY_ITEMS_WIDTH, true},
}};

// Divisors that bring each quantity to the order of one. They change no decision.
inline constexpr float DISTANCE_SCALE = 1000.0f;       // units of length
inline constexpr float HP_UNIT_SCALE = 100.0f;         // hit points, also attack damage
inline constexpr float CHAMPION_HP_SCALE = 2000.0f;    // hit points
inline constexpr float GOLD_SCALE = 1000.0f;           // gold
inline constexpr float MANA_SCALE = 1000.0f;           // points of mana
inline constexpr float COOLDOWN_SCALE_SECONDS = 10.0f;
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
    // The two ways to aim a cast. A point beyond the range is pulled back to it.
    CastAtUnit = 5,   // reads the unit head: where that unit was seen, not where it is now
    CastAtPoint = 6,  // reads the direction and distance heads
    // The first of ITEMS verbs: BuyFirst + i buys item i. They read no other head.
    BuyFirst = 7,
};
inline constexpr std::size_t VERBS = static_cast<std::size_t>(Verb::BuyFirst) + ITEMS;
inline constexpr std::size_t DIRECTIONS = 16;
inline constexpr std::size_t DISTANCES = 4;
// The enemy minion rows in order, then the enemy champion, then the enemy tower that can be attacked.
inline constexpr std::size_t UNIT_CHAMPION = MINION_ROWS;
inline constexpr std::size_t UNIT_TOWER = MINION_ROWS + 1;
inline constexpr std::size_t UNIT_CHOICES = MINION_ROWS + 2;

inline constexpr std::size_t ACTION_HEADS = 4;  // verb, direction, distance, unit
inline constexpr std::array<std::size_t, ACTION_HEADS> HEAD_SIZES{VERBS, DIRECTIONS, DISTANCES, UNIT_CHOICES};

// How far a Move order reaches, and how far away a cast is aimed, by the distance head. A champion walks 11 units in a tick.
inline constexpr std::array<float, DISTANCES> MOVE_DISTANCES{50.0f, 150.0f, 400.0f, 1000.0f};

// The mask is one byte per verb and then one per unit choice: 1 when the choice can be taken.
inline constexpr std::size_t MASK_SIZE = VERBS + UNIT_CHOICES;

// What the environment reports about each seat beside its observation, for evaluation and
// diagnosis. None of it is shown to a policy and none of it is rewarded. The names are in
// the order of the values. Every index below is looked up in this one table, and Python
// reads the same table.
inline constexpr std::array<std::string_view, 20> INFO_FIELDS{
    "gold",           // earned this episode
    "creep_score",    // minions it was credited with this episode
    "xp",             // all the champion has ever gained
    "level",
    "hp_share",       // from 0 to 1
    "deaths",         // this episode
    "masked_orders",  // actions the mask did not allow, taken as Continue
    "stale_orders",   // orders the engine refused when they were due, such as an attack on a minion that had died
    "ticks",          // simulation ticks this episode has run
    "orders_accepted",      // orders the engine took, this episode
    "enemy_minion_deaths",  // enemy minions that died this episode, whoever killed them
    // Of those, the ones that stood inside the reach of this seat's living champion's
    // attack in the state before the tick they died in.
    "enemy_minion_deaths_in_range",
    // Observations of this episode in which a living unit had no row: more than
    // MINION_ROWS minions of one team, or more than PROJECTILE_ROWS shots in flight.
    // The view at the cut is counted in the episode it ends.
    "views_with_dropped_minions",
    "views_with_dropped_projectiles",
    "start_index",  // which entry of the start book this episode began from, 0 without a book
    "kills",        // champion kills it was credited with this episode
    "casts",        // casts the engine took, this episode
    "gold_spent",      // this episode
    "spendable_gold",  // now
    "recalls",         // recalls that ended at the fountain, this episode
};
inline constexpr std::size_t INFO_SIZE = INFO_FIELDS.size();

// The place of a field in the report, or INFO_SIZE when no field has that name.
constexpr std::size_t info_index(std::string_view name) {
    for (std::size_t field = 0; field < INFO_SIZE; ++field) {
        if (INFO_FIELDS[field] == name) {
            return field;
        }
    }
    return INFO_SIZE;
}

inline constexpr std::size_t INFO_GOLD = info_index("gold");
inline constexpr std::size_t INFO_CREEP_SCORE = info_index("creep_score");
inline constexpr std::size_t INFO_XP = info_index("xp");
inline constexpr std::size_t INFO_LEVEL = info_index("level");
inline constexpr std::size_t INFO_HP_SHARE = info_index("hp_share");
inline constexpr std::size_t INFO_DEATHS = info_index("deaths");
inline constexpr std::size_t INFO_MASKED_ORDERS = info_index("masked_orders");
inline constexpr std::size_t INFO_STALE_ORDERS = info_index("stale_orders");
inline constexpr std::size_t INFO_TICKS = info_index("ticks");
inline constexpr std::size_t INFO_ORDERS_ACCEPTED = info_index("orders_accepted");
inline constexpr std::size_t INFO_ENEMY_MINION_DEATHS = info_index("enemy_minion_deaths");
inline constexpr std::size_t INFO_ENEMY_MINION_DEATHS_IN_RANGE = info_index("enemy_minion_deaths_in_range");
inline constexpr std::size_t INFO_VIEWS_WITH_DROPPED_MINIONS = info_index("views_with_dropped_minions");
inline constexpr std::size_t INFO_VIEWS_WITH_DROPPED_PROJECTILES = info_index("views_with_dropped_projectiles");
inline constexpr std::size_t INFO_START_INDEX = info_index("start_index");
inline constexpr std::size_t INFO_KILLS = info_index("kills");
inline constexpr std::size_t INFO_CASTS = info_index("casts");
inline constexpr std::size_t INFO_GOLD_SPENT = info_index("gold_spent");
inline constexpr std::size_t INFO_SPENDABLE_GOLD = info_index("spendable_gold");
inline constexpr std::size_t INFO_RECALLS = info_index("recalls");

// A misspelled name above gives INFO_SIZE, which no field has.
static_assert(INFO_GOLD < INFO_SIZE && INFO_CREEP_SCORE < INFO_SIZE && INFO_XP < INFO_SIZE && INFO_LEVEL < INFO_SIZE && INFO_HP_SHARE < INFO_SIZE &&
              INFO_DEATHS < INFO_SIZE && INFO_MASKED_ORDERS < INFO_SIZE && INFO_STALE_ORDERS < INFO_SIZE && INFO_TICKS < INFO_SIZE &&
              INFO_ORDERS_ACCEPTED < INFO_SIZE && INFO_ENEMY_MINION_DEATHS < INFO_SIZE && INFO_ENEMY_MINION_DEATHS_IN_RANGE < INFO_SIZE &&
              INFO_VIEWS_WITH_DROPPED_MINIONS < INFO_SIZE && INFO_VIEWS_WITH_DROPPED_PROJECTILES < INFO_SIZE && INFO_START_INDEX < INFO_SIZE && INFO_KILLS < INFO_SIZE && INFO_CASTS < INFO_SIZE &&
              INFO_GOLD_SPENT < INFO_SIZE && INFO_SPENDABLE_GOLD < INFO_SIZE && INFO_RECALLS < INFO_SIZE);

}  // namespace lanesim::env
