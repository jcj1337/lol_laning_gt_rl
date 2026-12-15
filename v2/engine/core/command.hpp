// Commands: the only way anything outside the engine changes a game.
//
// There are no champions yet, so these are sandbox tools: place a minion, remove one,
// damage one. Scenarios and the viewer's hand tools are built from them. Champion commands
// (move, attack, cast) join this type at stage S3.
#pragma once

#include <cstdint>
#include <string_view>
#include <type_traits>

#include "ruleset.hpp"
#include "state.hpp"
#include "types.hpp"

namespace lanesim {

enum class CommandTag : std::uint8_t {
    PlaceMinion = 1,   // put a new minion of `kind` for `team` at `pos`
    RemoveMinion = 2,  // take `team`'s minion `serial` off the lane
    DamageMinion = 3,  // take `amount` hundredths of HP from `team`'s minion `serial`
};

struct Command {
    CommandTag tag;
    Team team;
    MinionKind kind;        // PlaceMinion only, otherwise Melee (0)
    std::uint8_t reserved;  // always 0
    Vec2 pos;               // PlaceMinion only, otherwise 0
    std::uint32_t serial;   // RemoveMinion and DamageMinion only, otherwise 0
    std::int32_t amount;    // DamageMinion only, otherwise 0
};

static_assert(sizeof(Command) == 20 && alignof(Command) == 4);
static_assert(std::is_trivially_copyable_v<Command>);

// Why the engine refuses a command in this state, or an empty text. Commands come from
// Python, the browser and replay files, so this is where their contents are checked. A
// command that names a minion is refused unless that minion is alive now, so no command
// is ever dropped: it is applied or the caller is told.
std::string_view command_error(const Command& command, const Ruleset& rules, const State& state);

}  // namespace lanesim
