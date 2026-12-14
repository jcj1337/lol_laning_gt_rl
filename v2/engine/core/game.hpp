// One game: a ruleset and the state it has reached. This is the engine's public face.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

#include "command.hpp"
#include "digest.hpp"
#include "ruleset.hpp"
#include "state.hpp"
#include "tick.hpp"

namespace lanesim {

using Snapshot = std::array<std::byte, sizeof(State)>;

enum class StepResult : std::uint8_t {
    Advanced,        // the game is one tick further
    Failed,          // the game has failed (see state().failure) and did not advance
    InvalidCommand,  // a command was refused, and nothing changed
};

class Game {
public:
    explicit Game(const Ruleset& rules);

    const Ruleset& rules() const { return rules_; }
    const State& state() const { return state_; }

    // Back to tick 0.
    void reset();

    // Advances one tick, applying `commands` first. Every command is checked before any is applied.
    StepResult step(std::span<const Command> commands = {});

    // BLAKE3 of the state bytes. Two games are in the same state exactly when their digests are equal.
    Digest digest() const;

    Snapshot snapshot() const;

    // Replaces the state with a snapshot, after checking its size and running state_error.
    // Returns an empty text on success. On failure it says why, and the game is unchanged.
    std::string_view restore(std::span<const std::byte> bytes);

private:
    Ruleset rules_;
    Tuning tuning_;
    State state_;
};

}  // namespace lanesim
