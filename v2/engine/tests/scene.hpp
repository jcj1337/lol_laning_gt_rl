// The scripted scene: a random generator with a fixed algorithm and the commands it picks.
// The golden digest test, the replay tool and the benchmark all play this scene.
#pragma once

#include <cstdint>
#include <vector>

#include "command.hpp"
#include "state.hpp"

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
    return {.tag = lanesim::CommandTag::PlaceMinion, .team = team, .kind = kind, .reserved = 0, .pos = {x, y}, .serial = 0, .amount = 0};
}

inline lanesim::Command remove(lanesim::Team team, std::uint32_t serial) {
    return {.tag = lanesim::CommandTag::RemoveMinion, .team = team, .kind = lanesim::MinionKind::Melee, .reserved = 0, .pos = {0.0f, 0.0f}, .serial = serial, .amount = 0};
}

// `amount` is in hundredths of a hit point.
inline lanesim::Command damage(lanesim::Team team, std::uint32_t serial, std::int32_t amount) {
    return {.tag = lanesim::CommandTag::DamageMinion, .team = team, .kind = lanesim::MinionKind::Melee, .reserved = 0, .pos = {0.0f, 0.0f}, .serial = serial, .amount = amount};
}

// The same command for the other team, seen in the mirror. A removal or a damage command
// carries no position, and its zero must stay a plain zero.
inline lanesim::Command mirrored_command(const lanesim::Command& c) {
    lanesim::Command out = c;
    out.team = static_cast<lanesim::Team>(1 - c.team);
    if (c.tag == lanesim::CommandTag::PlaceMinion) {
        out.pos = {-c.pos.x, -c.pos.y};
    }
    return out;
}

// A random placement on a grid of eighths, so that the same numbers come out of every
// compiler. The default bounds lie inside the standard lane.
inline lanesim::Command random_place(Rng& rng, std::int32_t max_x = 7600, std::int32_t max_y = 600) {
    const auto team = static_cast<lanesim::Team>(rng.between(0, 1));
    const auto kind = static_cast<lanesim::MinionKind>(rng.between(0, 2));
    const float x = static_cast<float>(rng.between(-max_x * 8, max_x * 8)) / 8.0f;
    const float y = static_cast<float>(rng.between(-max_y * 8, max_y * 8)) / 8.0f;
    return place(team, kind, x, y);
}

// The serial of one of a random team's living minions, or 0 when that team has none.
inline std::uint32_t random_living_serial(Rng& rng, const lanesim::State& state, lanesim::Team team) {
    std::int32_t living = 0;
    for (const lanesim::Minion& m : state.minions[team]) {
        living += m.alive;
    }
    if (living == 0) {
        return 0;
    }
    std::int32_t skip = rng.between(0, living - 1);
    for (const lanesim::Minion& m : state.minions[team]) {
        if (m.alive == 1) {
            if (skip == 0) {
                return m.serial;
            }
            skip -= 1;
        }
    }
    return 0;
}

// A removal of a random living minion, or a hit on one for up to 300 HP. Empty when the
// team it picked has no minion.
inline std::vector<lanesim::Command> random_hand_tool(Rng& rng, const lanesim::State& state) {
    const auto team = static_cast<lanesim::Team>(rng.between(0, 1));
    const bool removes = rng.between(0, 1) == 0;
    const std::int32_t amount = rng.between(1, 30'000);
    const std::uint32_t serial = random_living_serial(rng, state, team);
    if (serial == 0) {
        return {};
    }
    return {removes ? remove(team, serial) : damage(team, serial, amount)};
}

// The commands of the scripted scene for the tick that `state` is about to play: now and
// then one to three random placements, and now and then the hand tool on one minion.
inline std::vector<lanesim::Command> scene_commands(Rng& rng, const lanesim::State& state) {
    std::vector<lanesim::Command> commands;
    if (rng.between(0, 119) == 0) {
        const std::int32_t count = rng.between(1, 3);
        for (std::int32_t i = 0; i < count; ++i) {
            commands.push_back(random_place(rng));
        }
    }
    if (rng.between(0, 149) == 0) {
        for (const lanesim::Command& c : random_hand_tool(rng, state)) {
            commands.push_back(c);
        }
    }
    return commands;
}

}  // namespace support
