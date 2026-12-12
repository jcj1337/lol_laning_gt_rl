// S0 toy scene, C++ port of v2/spikes/rust/crates/toy. Throwaway code: it exists to
// measure speed and to test that a simulation built the way docs/v2/design.md section 5
// describes gives identical state in the native and WebAssembly builds. It is not the game.
//
// Sixty units in two mirrored teams march, pick the nearest enemy in range, separate
// when they overlap, and attack in melee or with homing projectiles. A unit that dies
// respawns at its start, so the load stays constant.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

namespace toy {

inline constexpr std::size_t TEAM = 30;
inline constexpr std::size_t SLOTS = 32;
inline constexpr std::size_t UNITS = 2 * SLOTS;
inline constexpr std::size_t PROJ_PER_TEAM = 64;
inline constexpr std::size_t PROJS = 2 * PROJ_PER_TEAM;
inline constexpr std::uint16_t NO_TARGET = 0xFFFF;
inline constexpr std::size_t OBS_LEN = 64;
inline constexpr float HALF_WIDTH = 600.0f;
inline constexpr float PUSH_MAX = 4.0f;

struct Vec2 {
    float x;
    float y;
};

struct Unit {
    Vec2 pos;
    std::int32_t hp;
    std::uint32_t attack_timer;
    std::uint16_t target;
    std::uint8_t alive;
    std::uint8_t ranged;
};

struct Proj {
    Vec2 pos;
    std::int32_t damage;
    std::uint16_t target;
    std::uint8_t alive;
    std::uint8_t pad;
};

using Digest = std::array<std::uint8_t, 32>;
using Drift = std::array<std::int8_t, 2>;

struct State {
    std::uint32_t tick;
    std::uint32_t deaths;
    std::uint32_t shots;
    std::uint32_t hits;
    std::array<Unit, UNITS> units;
    std::array<Proj, PROJS> projs;

    // The state at tick 0. Returned by value: a State is 3,344 plain bytes.
    static State initial();

    // Advance one tick. `drift` is each team's sideways command: -1, 0 or 1.
    // Every phase reads the state from the start of the phase.
    void step(Drift drift);

    // BLAKE3 of the state bytes.
    Digest digest() const;

    // True when team B is the mirror image of team A. Positions compare by value, because
    // a sum that reaches zero is +0 on both sides and so cannot be mirrored in its sign bit.
    bool is_mirrored() const;

    // A stand-in observation for one team: the first units' positions, relative and mirrored.
    void observe(std::size_t team, std::span<float, OBS_LEN> out) const;

    std::span<const std::byte, 16 + 20 * UNITS + 16 * PROJS> bytes() const;
    std::span<std::byte, 16 + 20 * UNITS + 16 * PROJS> bytes();
};

// A snapshot is a byte copy and a digest is a hash of the bytes. Both need a state with
// no padding, no pointers and no hidden fields. These checks fail the build otherwise.
static_assert(sizeof(Unit) == 20 && alignof(Unit) == 4);
static_assert(sizeof(Proj) == 16 && alignof(Proj) == 4);
static_assert(sizeof(State) == 16 + 20 * UNITS + 16 * PROJS);
static_assert(std::is_trivially_copyable_v<State> && std::is_standard_layout_v<State>);
static_assert(std::is_aggregate_v<State>);

}  // namespace toy
