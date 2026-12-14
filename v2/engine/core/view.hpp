// Read-only projections of the state for tools: the viewer and Python read these records
// instead of decoding the state's bytes themselves.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "state.hpp"

namespace lanesim {

struct MinionView {
    float x;
    float y;
    std::uint32_t serial;
    std::uint8_t team;
    std::uint8_t kind;
    std::uint16_t reserved;
};
static_assert(sizeof(MinionView) == 16);

using MinionViews = std::array<MinionView, TEAMS * MINIONS_PER_TEAM>;

// Writes one record per living minion, team 0 first, and returns how many it wrote.
std::size_t collect_minions(const State& state, MinionViews& out);

}  // namespace lanesim
