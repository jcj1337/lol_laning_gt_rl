// The fixed command script that the benchmark, the digest printers and the browser page share.
#pragma once

#include <cstdint>

#include "toy.hpp"

namespace toy {

constexpr Drift scripted_drift(std::uint32_t t, std::uint32_t period_a, std::uint32_t period_b) {
    return {static_cast<std::int8_t>(static_cast<int>((t / period_a) % 3) - 1),
            static_cast<std::int8_t>(static_cast<int>((t / period_b) % 3) - 1)};
}

constexpr Drift replay_drift(std::uint32_t t) { return scripted_drift(t, 50, 70); }

}  // namespace toy
