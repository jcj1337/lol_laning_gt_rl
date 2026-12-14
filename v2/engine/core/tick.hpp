// One tick of the simulation.
#pragma once

#include <cstdint>
#include <span>

#include "command.hpp"
#include "ruleset.hpp"
#include "state.hpp"

namespace lanesim {

// The ruleset's values converted once into the units the tick works in: distances per tick
// as floats, durations as sub-ticks. Derived from a Ruleset, so it is never stored in a snapshot.
struct Tuning {
    explicit Tuning(const RulesetValues& v);

    float spawn_x;
    float march_per_tick;
    std::uint32_t wave_interval;
    std::uint32_t late_wave_interval;
    std::uint32_t late_interval_from;
    std::uint32_t minion_spacing;
    std::uint32_t late_siege_from;
    std::uint32_t siege_every;
    std::uint32_t late_siege_every;
    std::uint8_t melee_count;
    std::uint8_t caster_count;
};

// Advances `state` by one tick, or sets state.failure and leaves the tick number unchanged.
// `commands` must already have passed command_error. Allocates no memory.
void advance(State& state, const Tuning& tuning, std::span<const Command> commands);

}  // namespace lanesim
