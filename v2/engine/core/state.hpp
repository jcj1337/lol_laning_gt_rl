// The whole game state: one fixed-size value with no pointers and no heap memory.
//
// Three things depend on that shape (docs/v2/design.md section 5.3):
//   - a snapshot is a copy of the bytes,
//   - a digest is a hash of the bytes,
//   - a replay is a ruleset plus the commands of each tick.
// So every type here is built from fixed-width integers and 32-bit floats, in an order
// that leaves no padding, and the static_asserts at the bottom fail the build otherwise.
#pragma once

#include <array>
#include <cstdint>
#include <string_view>
#include <type_traits>

#include "digest.hpp"
#include "ruleset.hpp"
#include "types.hpp"

namespace lanesim {

struct Minion {
    Vec2 pos;
    // The minion's number in its team's spawn order, from 1. A serial is never used twice
    // in one game, so (slot, serial) names one minion for good: after the minion dies and
    // the slot is reused, an old reference no longer matches. Mirrored minions share a serial.
    std::uint32_t serial;
    std::uint8_t alive;  // 1 or 0. An empty slot is all zero bytes.
    MinionKind kind;
    std::uint16_t reserved;  // always 0
};

// Both teams spawn at the same instants, so one spawner serves both.
struct WaveSpawner {
    std::uint32_t next_wave_due;      // sub-ticks
    std::uint32_t next_minion_due;    // sub-ticks, used while a wave is spawning
    std::uint32_t waves_started;
    std::uint32_t waves_since_siege;  // waves started since the last one with a siege minion
    std::uint8_t wave_size;           // minions in the wave now spawning, 0 when none is
    std::uint8_t wave_spawned;        // how many of them exist already
    std::uint8_t wave_has_siege;      // 1 or 0
    std::uint8_t reserved;            // always 0
};

struct State {
    std::uint32_t mechanics_version;
    std::uint32_t tick;
    Digest ruleset_hash;
    Failure failure;
    std::array<std::uint8_t, 3> reserved;  // always 0
    std::array<std::uint32_t, TEAMS> next_serial;
    WaveSpawner spawner;
    std::array<std::array<Minion, MINIONS_PER_TEAM>, TEAMS> minions;  // minions[team][slot]
};

static_assert(sizeof(Vec2) == 8 && alignof(Vec2) == 4);
static_assert(sizeof(Minion) == 16 && alignof(Minion) == 4);
static_assert(sizeof(WaveSpawner) == 20 && alignof(WaveSpawner) == 4);
static_assert(sizeof(State) == 4 + 4 + 32 + 4 + 8 + 20 + 16 * MINIONS_PER_TEAM * TEAMS);
static_assert(alignof(State) == 4);
static_assert(std::is_trivially_copyable_v<State> && std::is_standard_layout_v<State>);

// The state at tick 0 for a ruleset.
State initial_state(const Ruleset& rules);

// The first thing wrong with a state under these rules, or an empty text. A restore runs
// this before it accepts a snapshot, and the tests run it after every tick as the list of
// invariants: positions are finite and inside the lane, flags are 0 or 1, empty slots are
// zero, serials are unique.
//
// It checks what the tick needs to run safely. It does not check that the state can be
// reached by play: a snapshot edited by hand may hold wave timers that no game would have.
std::string_view state_error(const State& state, const Ruleset& rules);

// The same game seen from the other side: teams swapped, every position negated.
State mirrored(const State& state);

}  // namespace lanesim
