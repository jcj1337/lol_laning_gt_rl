// One game on the full map: its rules and the state it has reached. The counterpart of core/game.hpp.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>

#include "digest.hpp"
#include "rift_command.hpp"
#include "rift_state.hpp"
#include "rift_world.hpp"

namespace lanesim {

using RiftSnapshot = std::array<std::byte, sizeof(RiftState)>;

// The rules and what is computed from them once. It never changes after it was made, so every game
// of a batch holds a pointer to the same one.
class RiftSetup {
public:
    // Returns nothing and writes the reason into `error` when a text is wrong.
    static std::shared_ptr<const RiftSetup> make(const RiftSources& sources, std::string& error);

    const RiftRules& rules() const { return rules_; }
    const RiftTuning& tuning() const { return tuning_; }

private:
    explicit RiftSetup(RiftRules rules);

    RiftRules rules_;
    RiftTuning tuning_;
};

enum class RiftStep : std::uint8_t {
    Advanced,        // the game is one tick further
    Over,            // a Nexus has fallen (see state().winner). In the step that brings it down the result is Advanced.
    Failed,          // the game has failed (see state().failure) and did not advance
    InvalidCommand,  // a command was refused, and nothing changed
};

class RiftGame {
public:
    RiftGame(std::shared_ptr<const RiftSetup> setup, std::uint64_t seed);

    const std::shared_ptr<const RiftSetup>& setup() const { return setup_; }
    const RiftTuning& tuning() const { return setup_->tuning(); }
    const RiftState& state() const { return state_; }

    void reset(std::uint64_t seed);

    // The first reason to refuse this list of commands for the next tick, or an empty text. Beside
    // the check of each command: a champion has one order in a tick (Move, Attack, Stop or Recall)
    // and each kind of instant once. A recall stands alone, apart from purchases.
    std::string_view commands_error(std::span<const RiftCommand> commands) const;

    RiftStep step(std::span<const RiftCommand> commands = {});

    Digest digest() const;
    RiftSnapshot snapshot() const;
    // As Game::restore: an empty text on success, otherwise the reason, and the game is unchanged.
    std::string_view restore(std::span<const std::byte> bytes);

private:
    std::shared_ptr<const RiftSetup> setup_;
    RiftState state_;
};

}  // namespace lanesim
