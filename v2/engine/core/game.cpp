#include "game.hpp"

#include <cstring>

#include "float_env.hpp"

namespace lanesim {
namespace {

// Tuning divides floats, so it is built under the default float mode like everything else.
Tuning tuning_of(const Ruleset& rules) {
    const FloatEnvGuard float_env;
    return Tuning(rules.values());
}

}  // namespace

Game::Game(const Ruleset& rules) : rules_(rules), tuning_(tuning_of(rules)), state_(initial_state(rules)) {}

void Game::reset() { state_ = initial_state(rules_); }

StepResult Game::step(std::span<const Command> commands) {
    if (state_.failure != Failure::None) {
        return StepResult::Failed;
    }
    for (std::size_t i = 0; i < commands.size(); ++i) {
        const Command& command = commands[i];
        if (!command_error(command, rules_, state_).empty()) {
            return StepResult::InvalidCommand;
        }
        // One command per minion per step. A second one could find its minion already
        // removed by the first, and it would then be dropped without a word.
        for (std::size_t j = 0; j < i && command.tag != CommandTag::PlaceMinion; ++j) {
            const Command& earlier = commands[j];
            if (earlier.tag != CommandTag::PlaceMinion && earlier.team == command.team && earlier.serial == command.serial) {
                return StepResult::InvalidCommand;
            }
        }
    }
    const FloatEnvGuard float_env;
    advance(state_, tuning_, commands);
    return state_.failure == Failure::None ? StepResult::Advanced : StepResult::Failed;
}

Digest Game::digest() const { return hash_bytes(std::as_bytes(std::span(&state_, 1))); }

Snapshot Game::snapshot() const {
    Snapshot bytes{};
    std::memcpy(bytes.data(), &state_, sizeof state_);
    return bytes;
}

std::string_view Game::restore(std::span<const std::byte> bytes) {
    if (bytes.size() != sizeof(State)) {
        return "the snapshot has the wrong size";
    }
    State candidate{};
    std::memcpy(&candidate, bytes.data(), sizeof candidate);
    const std::string_view error = state_error(candidate, rules_);
    if (error.empty()) {
        state_ = candidate;
    }
    return error;
}

}  // namespace lanesim
