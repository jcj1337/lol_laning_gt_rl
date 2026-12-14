// Commands: the only way anything outside the engine changes a game.
//
// Stage S1 has no champions, so its single command is a sandbox tool that places a minion.
// Champion commands (move, attack, cast) join this type at stage S3.
#pragma once

#include <cstdint>
#include <string_view>
#include <type_traits>

#include "ruleset.hpp"
#include "types.hpp"

namespace lanesim {

enum class CommandTag : std::uint8_t {
    PlaceMinion = 1,  // put a new minion of `kind` for `team` at `pos`
};

struct Command {
    CommandTag tag;
    Team team;
    MinionKind kind;
    std::uint8_t reserved;  // always 0
    Vec2 pos;
};

static_assert(sizeof(Command) == 12 && alignof(Command) == 4);
static_assert(std::is_trivially_copyable_v<Command>);

// Why the engine refuses a command, or an empty text. Commands come from Python, the
// browser and replay files, so this is where their contents are checked.
std::string_view command_error(const Command& command, const Ruleset& rules);

}  // namespace lanesim
