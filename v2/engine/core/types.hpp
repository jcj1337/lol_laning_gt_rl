// Constants and small types that every part of the engine shares.
#pragma once

#include <cstddef>
#include <cstdint>

namespace lanesim {

// Changes whenever a rule in code changes. Each change needs an entry in docs/v2/decisions.md.
inline constexpr std::uint32_t MECHANICS_VERSION = 1;

inline constexpr std::uint32_t TICKS_PER_SECOND = 30;

// Timers count sub-ticks, thousandths of a tick. One millisecond is 30 / 1000 of a tick,
// which is exactly 30 sub-ticks, so every duration given in milliseconds is a whole number
// of sub-ticks and repeating timers never drift.
inline constexpr std::uint32_t SUBTICKS_PER_TICK = 1000;
inline constexpr std::uint32_t SUBTICKS_PER_MS = 30;

// A game stops with Failure::TickLimit here, about 37 hours of game time. The bound keeps
// every sub-tick timer inside 32 bits (ruleset.cpp checks the other half of that sum).
inline constexpr std::uint32_t MAX_TICK = 4'000'000;

inline constexpr std::size_t TEAMS = 2;
inline constexpr std::size_t MINIONS_PER_TEAM = 48;
inline constexpr std::size_t MINION_KINDS = 3;

// Team 0 has its base at negative x and marches toward positive x. Team 1 is its mirror image.
using Team = std::uint8_t;

enum class MinionKind : std::uint8_t { Melee = 0, Caster = 1, Siege = 2 };

// Why a game stopped. A failed game never advances again and never drops anything silently.
enum class Failure : std::uint8_t {
    None = 0,
    MinionCapacity = 1,   // a minion had to spawn and its team had no free slot
    TickLimit = 2,        // the game reached MAX_TICK
    SerialExhausted = 3,  // a team spawned 2^32 - 1 minions
};

struct Vec2 {
    float x;
    float y;
};

}  // namespace lanesim
