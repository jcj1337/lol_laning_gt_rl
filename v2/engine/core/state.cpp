#include "state.hpp"

#include <array>
#include <bit>
#include <cmath>

#include "command.hpp"

namespace lanesim {
namespace {

// Byte for byte, so that a -0.0 left in an empty slot counts as not zero.
bool is_zero(const Minion& m) {
    using Bytes = std::array<std::uint8_t, sizeof(Minion)>;
    return std::bit_cast<Bytes>(m) == Bytes{};
}

bool inside_lane(Vec2 pos, const RulesetValues& v) {
    return std::isfinite(pos.x) && std::isfinite(pos.y) && std::fabs(pos.x) <= static_cast<float>(v.lane_minion_spawn_x) &&
           std::fabs(pos.y) <= static_cast<float>(v.lane_half_width);
}

std::string_view minions_error(const State& state, const RulesetValues& v) {
    for (std::size_t team = 0; team < TEAMS; ++team) {
        const auto& slots = state.minions[team];
        for (std::size_t i = 0; i < slots.size(); ++i) {
            const Minion& m = slots[i];
            if (m.alive == 0) {
                if (!is_zero(m)) {
                    return "an empty minion slot is not zero";
                }
                continue;
            }
            if (m.alive != 1 || m.reserved != 0 || static_cast<std::size_t>(m.kind) >= MINION_KINDS) {
                return "a minion has an invalid flag or kind";
            }
            if (m.serial == 0 || m.serial >= state.next_serial[team]) {
                return "a minion's serial was never issued";
            }
            if (!inside_lane(m.pos, v)) {
                return "a minion is outside the lane or its position is not a number";
            }
            for (std::size_t j = 0; j < i; ++j) {
                if (slots[j].alive == 1 && slots[j].serial == m.serial) {
                    return "two minions of one team share a serial";
                }
            }
        }
    }
    return {};
}

}  // namespace

State initial_state(const Ruleset& rules) {
    State s{};
    s.mechanics_version = MECHANICS_VERSION;
    s.ruleset_hash = rules.hash();
    s.next_serial = {1, 1};
    s.spawner.next_wave_due = static_cast<std::uint32_t>(rules.values().waves_first_spawn_ms) * SUBTICKS_PER_MS;
    return s;
}

std::string_view state_error(const State& state, const Ruleset& rules) {
    const RulesetValues& v = rules.values();
    if (state.mechanics_version != MECHANICS_VERSION) {
        return "the state was made by a different mechanics version";
    }
    if (state.ruleset_hash != rules.hash()) {
        return "the state was made under a different ruleset";
    }
    if (state.tick > MAX_TICK) {
        return "the tick is beyond the limit";
    }
    if (static_cast<std::uint8_t>(state.failure) > static_cast<std::uint8_t>(Failure::SerialExhausted) ||
        state.reserved != std::array<std::uint8_t, 3>{}) {
        return "the failure field is invalid";
    }
    if (state.next_serial[0] == 0 || state.next_serial[1] == 0) {
        return "a serial counter is zero";
    }
    const WaveSpawner& w = state.spawner;
    const std::int32_t largest_wave = v.waves_melee_count + v.waves_caster_count + 1;
    if (w.wave_spawned > w.wave_size || w.wave_size > largest_wave || w.wave_has_siege > 1 || w.reserved != 0) {
        return "the wave spawner is inconsistent";
    }
    return minions_error(state, v);
}

State mirrored(const State& state) {
    State out = state;
    out.next_serial = {state.next_serial[1], state.next_serial[0]};
    out.minions = {state.minions[1], state.minions[0]};
    for (auto& slots : out.minions) {
        for (Minion& m : slots) {
            if (m.alive == 1) {
                m.pos = {-m.pos.x, -m.pos.y};
            }
        }
    }
    return out;
}

std::string_view command_error(const Command& command, const Ruleset& rules) {
    if (command.tag != CommandTag::PlaceMinion) {
        return "unknown command";
    }
    if (command.team >= TEAMS || static_cast<std::size_t>(command.kind) >= MINION_KINDS || command.reserved != 0) {
        return "a command names a team or minion kind that does not exist";
    }
    if (!inside_lane(command.pos, rules.values())) {
        return "a command places a minion outside the lane";
    }
    return {};
}

}  // namespace lanesim
