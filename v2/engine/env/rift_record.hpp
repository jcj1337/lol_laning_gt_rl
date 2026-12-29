// What a study or a learner measures of a game on the full map: one row of numbers for each
// champion and one for each team, read off the state (docs/v2/rewards.md section 2).
//
// This is the first of four layers that are kept apart. The engine keeps the facts (rift_state.hpp,
// Ledger). This file lays them out. A reward is computed from two records in Python
// (lanesim/rift/rewards.py), and what a learner optimizes is chosen there. So a new reward needs no
// new game: it can be computed again from records that were kept. That a number is here does not
// mean that anybody is rewarded for it.
//
// Every number is either a sum that only grows, such as gold earned, or a present value, such as
// HP. A sum is never set back, so the difference of two records says what happened between them, and
// nothing is counted twice however often somebody looks. "gold" is what a champion earned. What the
// game gives to everybody, 500 at the start and then a steady income, is in "gold_to_spend" alone,
// and it cancels in every difference between two champions. A record shows both teams without fog. It
// is not an observation and no policy may read it.
#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <string_view>

#include "rift_world.hpp"

namespace lanesim::env {

inline constexpr std::array<std::string_view, 34> CHAMPION_FIELDS{
    "present", "alive", "level", "x", "y",               // now
    "hp", "max_hp", "mana", "max_mana", "gold_to_spend",  // now
    "xp", "gold", "gold_spent",                           // sums from here on
    "gold_minions", "gold_monsters", "gold_kills", "gold_assists", "gold_structures", "gold_income",  // these six add up to gold
    "creep_score", "monsters", "large_monsters", "epic_monsters",
    "kills", "deaths", "assists", "structures", "wards",
    "damage_champions", "damage_minions", "damage_monsters", "damage_structures",
    "damage_taken", "healed"};
inline constexpr std::size_t CHAMPION_FIELD_COUNT = CHAMPION_FIELDS.size();

// The HP of structures are shares: 1 for a whole one, and the sum over the structures of a class.
inline constexpr std::array<std::string_view, 27> TEAM_FIELDS{
    "seconds",  // game time
    "won",      // 1 once this team destroyed the enemy's Nexus
    "over",     // 1 once a Nexus has fallen
    "kills", "towers_taken", "plates_lost",
    "outer_standing", "inner_standing", "inhibitor_towers_standing", "nexus_towers_standing", "inhibitors_standing", "nexus_standing",
    "outer_hp", "inner_hp", "inhibitor_tower_hp", "nexus_tower_hp", "inhibitor_hp", "nexus_hp",
    "dragons", "soul", "elders", "grubs", "heralds", "barons",
    "baron_buffs",  // living champions with the Baron's buff
    "minions",      // alive now
    "wards_standing"};
inline constexpr std::size_t TEAM_FIELD_COUNT = TEAM_FIELDS.size();

using ChampionRow = std::span<double, CHAMPION_FIELD_COUNT>;
using TeamRow = std::span<double, TEAM_FIELD_COUNT>;

// Writes the row of one champion or one team. Gold, HP and the like are in whole units, not hundredths.
void write_champion_row(const RiftState& s, const RiftTuning& t, Team team, std::size_t i, ChampionRow row);
void write_team_row(const RiftState& s, const RiftTuning& t, Team team, TeamRow row);

}  // namespace lanesim::env
