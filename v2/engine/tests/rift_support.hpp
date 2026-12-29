// Shared by the tests of the full map: its rules, read once, and small helpers.
#pragma once

#include <doctest/doctest.h>

#include <memory>
#include <string>
#include <vector>

#include "rift_game.hpp"
#include "support.hpp"

namespace lanesim {

// The rules of the full map with some values replaced ("group.key = number", one per line).
// Building the map takes a moment, so each set of overrides is built once.
std::shared_ptr<const RiftSetup> rift_setup(const std::string& overrides = "");
RiftSources rift_sources(const std::string& overrides = "");

// The same state with everything changed that `team` cannot see: hidden champions, minions,
// monsters and wards, and when camps return. What `team` does or observes must not change.
RiftState with_other_secrets(const RiftState& s, Team team);

inline RiftCommand order(RiftTag tag, Team team, std::uint8_t champion) {
    return {.tag = tag, .team = team, .champion = champion, .target_kind = RefKind::None, .pos = {0.0f, 0.0f}, .serial = 0, .amount = 0};
}
inline RiftCommand move_to(Team team, std::uint8_t champion, Vec2 pos) {
    RiftCommand c = order(RiftTag::Move, team, champion);
    c.pos = pos;
    return c;
}
inline RiftCommand place(Team team, std::uint8_t champion, Vec2 pos) {
    RiftCommand c = order(RiftTag::PlaceChampion, team, champion);
    c.pos = pos;
    return c;
}
inline RiftCommand attack(Team team, std::uint8_t champion, RefKind kind, std::uint32_t serial) {
    RiftCommand c = order(RiftTag::Attack, team, champion);
    c.target_kind = kind;
    c.serial = serial;
    return c;
}
inline RiftCommand tool(RiftTag tag, Team team, std::uint8_t champion, std::uint32_t serial, std::int32_t amount) {
    RiftCommand c = order(tag, team, champion);
    c.serial = serial;
    c.amount = amount;
    return c;
}

// Steps without commands, or with the same ones only in the first step, and checks every state.
inline void run_ticks(RiftGame& game, std::uint32_t ticks, std::vector<RiftCommand> first = {}) {
    for (std::uint32_t i = 0; i < ticks; ++i) {
        REQUIRE(game.commands_error(first) == "");
        REQUIRE(game.step(first) == RiftStep::Advanced);
        first.clear();
    }
    REQUIRE(rift_state_error(game.state(), game.setup()->rules(), game.tuning()) == "");
}

inline float distance_between(Vec2 a, Vec2 b) { return std::sqrt(distance_squared(a, b)); }

}  // namespace lanesim
