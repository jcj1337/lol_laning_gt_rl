// Constants and small types that every part of the engine shares.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace lanesim {

// Changes whenever a rule in code changes. Each change needs an entry in docs/v2/decisions.md.
// 1: stage S1, waves spawn and walk. 2: stage S2, minions and towers fight (D-59).
// 3: stage S3, champions that move, attack, earn gold and experience, die and recall (D-75).
// 4: stage F0, a champion kill pays gold and experience (D-131).
// 5: stage F1, the Orb, mana and magic resistance (D-139).
// 6: stage F1.5, gold that can be spent on items (D-142).
inline constexpr std::uint32_t MECHANICS_VERSION = 6;

inline constexpr std::uint32_t TICKS_PER_SECOND = 30;

// Timers count sub-ticks, thousandths of a tick. One millisecond is 30 / 1000 of a tick,
// which is exactly 30 sub-ticks, so every duration given in milliseconds is a whole number
// of sub-ticks and repeating timers never drift.
inline constexpr std::uint32_t SUBTICKS_PER_TICK = 1000;
inline constexpr std::uint32_t SUBTICKS_PER_MS = 30;

// Whether bit `n` of a set of flags is on.
constexpr bool has_bit(std::uint32_t bits, std::size_t n) { return ((bits >> n) & 1U) != 0; }
// The flags with bit `n` switched on or off.
constexpr std::uint8_t with_bit(std::uint8_t bits, std::size_t n, bool on) {
    const std::uint32_t bit = 1U << n;
    return static_cast<std::uint8_t>(on ? bits | bit : bits & ~bit);
}

// A game stops with Failure::TickLimit here, about 37 hours of game time. The bound keeps
// every sub-tick timer inside 32 bits (ruleset.cpp checks the other half of that sum).
inline constexpr std::uint32_t MAX_TICK = 4'000'000;

inline constexpr std::size_t TEAMS = 2;
inline constexpr std::size_t MINIONS_PER_TEAM = 48;
inline constexpr std::size_t MINION_KINDS = 3;
// The full map (engine/rift) adds two kinds. Tables that both worlds use have room for them.
inline constexpr std::size_t MINION_KIND_SLOTS = 5;
inline constexpr std::size_t TOWERS_PER_TEAM = 2;
inline constexpr std::size_t PROJECTILES_PER_TEAM = 64;
// One champion per team. A champion's level runs from 1 to this.
inline constexpr std::uint8_t CHAMPION_MAX_LEVEL = 18;
// An ability's rank runs from 0, not learned yet, to this.
inline constexpr std::uint8_t ORB_MAX_RANK = 5;

// The items on sale. An item is named by its place in ITEM_KEYS (ruleset.hpp), from 0.
inline constexpr std::size_t ITEMS = 8;
// How many of each item a champion owns.
using ItemCounts = std::array<std::uint8_t, ITEMS>;

// Minion stats rise in steps. A minion remembers how many steps had passed when it spawned.
inline constexpr std::int32_t MAX_UPGRADES = 255;

// HP and damage are whole numbers of hundredths, so no fraction of a hit point is ever
// rounded differently on two machines.
inline constexpr std::int32_t HP_SCALE = 100;
// Shares (a percentage of HP, a damage factor) are whole numbers of ten-thousandths.
inline constexpr std::int32_t SHARE_SCALE = 10'000;

// Team 0 has its base at negative x and marches toward positive x. Team 1 is its mirror image.
using Team = std::uint8_t;

// Super minions and the summoned Herald walk on the full map only.
enum class MinionKind : std::uint8_t { Melee = 0, Caster = 1, Siege = 2, Super = 3, Herald = 4 };

// A team's towers, from the lane outward to its base.
inline constexpr std::size_t OUTER_TOWER = 0;
inline constexpr std::size_t INNER_TOWER = 1;

// Why a game stopped. A failed game never advances again and never drops anything silently.
enum class Failure : std::uint8_t {
    None = 0,
    MinionCapacity = 1,      // a minion had to spawn and its team had no free slot
    TickLimit = 2,           // the game reached MAX_TICK
    SerialExhausted = 3,     // a team spawned 2^32 - 1 minions
    ProjectileCapacity = 4,  // an attack had to launch a projectile and its team had no free slot
};
inline constexpr std::uint8_t FAILURE_COUNT = 5;

struct Vec2 {
    float x;
    float y;
};

// What an attacker is aiming at. A reference always names a unit of the other team, so it
// does not store a team. `serial` makes a stale reference detectable: when the minion dies
// and its slot is reused, the new minion has another serial (decision D-47).
// Monsters are on the full map only. They belong to neither team.
enum class RefKind : std::uint8_t { None = 0, Minion = 1, Tower = 2, Champion = 3, Monster = 4 };

struct EntityRef {
    std::uint32_t serial;  // the minion's or the monster's serial. 0 for a tower, a champion and None.
    RefKind kind;
    std::uint8_t slot;     // the unit's place in its team's array. 0 for the lane's one champion.
    std::uint16_t reserved;  // always 0
};

// What an attacking unit is doing. An attack is a windup, during which the unit stands
// still, and then the hit or the launch of a projectile.
enum class Action : std::uint8_t { Free = 0, WindingUp = 1 };

// The order a champion is carrying out. It stays until it completes or a command replaces
// it (docs/v2/design.md section 9.2). None means the champion stands still.
enum class Order : std::uint8_t { None = 0, Move = 1, Attack = 2, Recall = 3 };

}  // namespace lanesim
