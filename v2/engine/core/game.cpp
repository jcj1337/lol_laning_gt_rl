#include "game.hpp"

#include <cstring>

#include "float_env.hpp"

namespace lanesim {
namespace {

// Whether a hand tool takes its minion off the lane: a removal, or damage of all its HP.
bool takes_minion_away(const Command& tool, const State& state) {
    if (tool.tag == CommandTag::RemoveMinion) {
        return true;
    }
    for (const Minion& m : state.minions[tool.team]) {
        if (m.alive == 1 && m.serial == tool.serial) {
            return tool.amount >= m.hp;
        }
    }
    return false;
}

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
        // removed by the first, and it would then be dropped without a word. One order per
        // champion per step, because the second would silently replace the first. For the
        // same reason an order cannot share a step with a placement of that champion, which
        // clears its order.
        const bool on_minion = command.tag == CommandTag::RemoveMinion || command.tag == CommandTag::DamageMinion;
        for (std::size_t j = 0; j < i; ++j) {
            const Command& earlier = commands[j];
            const bool earlier_on_minion = earlier.tag == CommandTag::RemoveMinion || earlier.tag == CommandTag::DamageMinion;
            // An attack on a minion cannot share a step with a hand tool that takes that
            // minion away: the attack would be dropped, or not, by the order of the two.
            const bool attack_on_tooled = command.tag == CommandTag::Attack && command.target_kind == RefKind::Minion && earlier_on_minion &&
                                          earlier.team != command.team && earlier.serial == command.serial && takes_minion_away(earlier, state_);
            const bool tool_on_attacked = on_minion && earlier.tag == CommandTag::Attack && earlier.target_kind == RefKind::Minion &&
                                          earlier.team != command.team && earlier.serial == command.serial && takes_minion_away(command, state_);
            if (attack_on_tooled || tool_on_attacked) {
                return StepResult::InvalidCommand;
            }
            if (earlier.team != command.team) {
                continue;
            }
            if ((on_minion && earlier_on_minion && earlier.serial == command.serial) ||
                (is_champion_order(command.tag) && is_champion_order(earlier.tag)) ||
                (is_champion_order(command.tag) && earlier.tag == CommandTag::PlaceChampion) ||
                (command.tag == CommandTag::PlaceChampion && is_champion_order(earlier.tag)) ||
                // A new level changes the rank and the mana that the cast was checked against.
                (command.tag == CommandTag::CastOrb && earlier.tag == CommandTag::SetChampionLevel) ||
                (command.tag == CommandTag::SetChampionLevel && earlier.tag == CommandTag::CastOrb)) {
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
