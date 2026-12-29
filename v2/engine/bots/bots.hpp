// Scripted controllers: small programs that read the state and issue champion commands.
//
// They live outside the core on purpose. The core has no idea of a strategy, and words
// such as "last hit" and "push" belong here (docs/v2/design.md section 3, rule 2). A
// controller keeps no memory: its command is a function of the state alone, so a replay
// that recorded its commands needs nothing else to play back.
#pragma once

#include <cstdint>
#include <optional>

#include "command.hpp"
#include "ruleset.hpp"
#include "state.hpp"

namespace lanesim::bots {

enum class BotKind : std::uint8_t {
    Still = 0,       // never issues a command
    Passive = 1,     // walks to its own outer tower and stays there
    LastHitter = 2,  // attacks a minion only when one attack kills it, and stands behind its own wave
    Pusher = 3,      // attacks the nearest enemy minion without pause, then the tower
    Harasser = 4,    // the last-hitter, and casts the Orb where the enemy champion stands whenever it can
};
inline constexpr std::uint8_t BOT_KIND_COUNT = 5;

// The command this controller issues for `team` before the next tick, or nothing when the
// champion should carry on with its current order.
std::optional<Command> decide(BotKind kind, const State& state, const RulesetValues& v, Team team);

}  // namespace lanesim::bots
