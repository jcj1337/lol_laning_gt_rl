// The scripted scene: a random generator with a fixed algorithm and the commands it picks.
// The golden digest test and the replay tool both play this scene.
#pragma once

#include <cstdint>
#include <vector>

#include "command.hpp"

namespace support {

// A small random generator with a fixed algorithm (SplitMix64). The standard library's
// distributions give different numbers on different platforms, and the tests must not.
class Rng {
public:
    explicit Rng(std::uint64_t seed) : state_(seed) {}

    std::uint64_t next() {
        state_ += 0x9E3779B97F4A7C15u;
        std::uint64_t z = state_;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9u;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBu;
        return z ^ (z >> 31);
    }

    // A whole number from `low` to `high`, both included.
    std::int32_t between(std::int32_t low, std::int32_t high) {
        const std::uint64_t width = static_cast<std::uint64_t>(high - low) + 1;
        return low + static_cast<std::int32_t>(next() % width);
    }

private:
    std::uint64_t state_;
};

inline lanesim::Command place(lanesim::Team team, lanesim::MinionKind kind, float x, float y) {
    return {.tag = lanesim::CommandTag::PlaceMinion, .team = team, .kind = kind, .reserved = 0, .pos = {x, y}};
}

// A random placement inside the standard lane, on a grid of eighths so that the same
// numbers come out of every compiler.
inline lanesim::Command random_place(Rng& rng) {
    const auto team = static_cast<lanesim::Team>(rng.between(0, 1));
    const auto kind = static_cast<lanesim::MinionKind>(rng.between(0, 2));
    const float x = static_cast<float>(rng.between(-8000 * 8, 8000 * 8)) / 8.0f;
    const float y = static_cast<float>(rng.between(-600 * 8, 600 * 8)) / 8.0f;
    return place(team, kind, x, y);
}

// The commands of the scripted scene the golden digest and the replay tool use: now and
// then, one to three random placements.
inline std::vector<lanesim::Command> scene_commands(Rng& rng) {
    std::vector<lanesim::Command> commands;
    if (rng.between(0, 119) == 0) {
        const std::int32_t count = rng.between(1, 3);
        for (std::int32_t i = 0; i < count; ++i) {
            commands.push_back(random_place(rng));
        }
    }
    return commands;
}

}  // namespace support
