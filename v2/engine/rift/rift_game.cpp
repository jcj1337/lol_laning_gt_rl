#include "rift_game.hpp"

#include <cstring>
#include <optional>
#include <utility>

#include "float_env.hpp"

namespace lanesim {
namespace {

RiftTuning tuning_of(const RiftRules& rules) {
    const FloatEnvGuard float_env;
    return RiftTuning(rules);
}

RiftState first_state(const RiftSetup& setup, std::uint64_t seed) {
    const FloatEnvGuard float_env;
    return initial_rift_state(setup.rules(), setup.tuning(), seed);
}

bool on_champion(RiftTag tag) {
    return is_player_order(tag) || tag == RiftTag::PlaceChampion || tag == RiftTag::SetChampionLevel || tag == RiftTag::SetHp || tag == RiftTag::GiveGold;
}

// Whether two commands for one champion can share a tick.
bool can_share_a_tick(RiftTag a, RiftTag b) {
    if (a == RiftTag::GiveGold || b == RiftTag::GiveGold) {
        return a != b;
    }
    if (!is_player_order(a) || !is_player_order(b)) {
        return a != b && !is_player_order(a) && !is_player_order(b);  // two different sandbox tools
    }
    if (a == RiftTag::Recall || b == RiftTag::Recall) {
        return a == RiftTag::BuyItem || b == RiftTag::BuyItem;
    }
    return a != b && (is_instant(a) || is_instant(b));
}

}  // namespace

RiftSetup::RiftSetup(RiftRules rules) : rules_(std::move(rules)), tuning_(tuning_of(rules_)) {}

std::shared_ptr<const RiftSetup> RiftSetup::make(const RiftSources& sources, std::string& error) {
    std::optional<RiftRules> rules = RiftRules::parse(sources, error);
    if (!rules) {
        return nullptr;
    }
    // The constructor is private, so make_shared cannot call it. It can move from a setup that is built here.
    return std::make_shared<const RiftSetup>(RiftSetup(std::move(*rules)));
}

RiftGame::RiftGame(std::shared_ptr<const RiftSetup> setup, std::uint64_t seed) : setup_(std::move(setup)), state_(first_state(*setup_, seed)) {}

void RiftGame::reset(std::uint64_t seed) { state_ = first_state(*setup_, seed); }

std::string_view RiftGame::commands_error(std::span<const RiftCommand> commands) const {
    for (std::size_t i = 0; i < commands.size(); ++i) {
        const RiftCommand& command = commands[i];
        if (const std::string_view error = rift_command_error(command, setup_->rules(), tuning(), state_); !error.empty()) {
            return error;
        }
        for (std::size_t j = 0; j < i; ++j) {
            const RiftCommand& earlier = commands[j];
            if (on_champion(command.tag) && on_champion(earlier.tag) && earlier.team == command.team && earlier.champion == command.champion &&
                !can_share_a_tick(command.tag, earlier.tag)) {
                return "two commands of one tick contradict each other";
            }
        }
    }
    return {};
}

RiftStep RiftGame::step(std::span<const RiftCommand> commands) {
    if (state_.failure != Failure::None) {
        return RiftStep::Failed;
    }
    if (state_.winner != 0) {
        return RiftStep::Over;
    }
    const FloatEnvGuard float_env;
    if (!commands_error(commands).empty()) {
        return RiftStep::InvalidCommand;
    }
    advance(state_, tuning(), commands);
    return state_.failure == Failure::None ? RiftStep::Advanced : RiftStep::Failed;
}

Digest RiftGame::digest() const { return hash_bytes(std::as_bytes(std::span(&state_, 1))); }

RiftSnapshot RiftGame::snapshot() const {
    RiftSnapshot bytes{};
    std::memcpy(bytes.data(), &state_, sizeof state_);
    return bytes;
}

std::string_view RiftGame::restore(std::span<const std::byte> bytes) {
    if (bytes.size() != sizeof(RiftState)) {
        return "the snapshot has the wrong size";
    }
    RiftState candidate{};
    std::memcpy(&candidate, bytes.data(), sizeof candidate);
    const std::string_view error = rift_state_error(candidate, setup_->rules(), tuning());
    if (error.empty()) {
        state_ = candidate;
    }
    return error;
}

}  // namespace lanesim
