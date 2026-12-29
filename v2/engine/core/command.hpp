// Commands: the only way anything outside the engine changes a game.
//
// Two families. Champion orders are what a player or an agent issues: move, attack, stop,
// recall, cast, buy. "Continue" is the absence of a command. Sandbox tools build scenes: place, remove
// or damage a minion, place a champion, set its level.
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
    Move = 4,          // `team`'s champion walks to `pos` and stops there
    Attack = 5,        // `team`'s champion walks into range of a target and attacks it until it dies
    Stop = 6,          // `team`'s champion drops its order and stands still
    Recall = 7,        // `team`'s champion stands still, and returns to its fountain unless interrupted
    PlaceChampion = 8,     // sandbox: put `team`'s champion at `pos`
    SetChampionLevel = 9,  // sandbox: give `team`'s champion level `amount`, with full HP and mana
    // `team`'s champion casts the Orb at `pos`, which must be in range now. A cast takes no time
    // and leaves the order and an attack that is winding up as they are, except that it ends a recall.
    CastOrb = 10,
    // `team`'s champion buys item `amount`, counted from 0, in its own fountain or while dead. It
    // takes no time and leaves the order as it is.
    BuyItem = 11,
};

inline bool is_champion_order(CommandTag tag) {
    return tag == CommandTag::Move || tag == CommandTag::Attack || tag == CommandTag::Stop || tag == CommandTag::Recall ||
           tag == CommandTag::CastOrb || tag == CommandTag::BuyItem;
}

struct Command {
    CommandTag tag;
    Team team;
    MinionKind kind;        // PlaceMinion only, otherwise Melee (0)
    RefKind target_kind;    // Attack only: what the target is. Otherwise None (0).
    Vec2 pos;               // PlaceMinion, Move, PlaceChampion and CastOrb only, otherwise 0
    // RemoveMinion and DamageMinion: the minion's serial. Attack: the enemy minion's serial,
    // or the enemy tower's slot, or 0 for the enemy champion. Otherwise 0.
    std::uint32_t serial;
    std::int32_t amount;    // DamageMinion: hundredths of HP. SetChampionLevel: the level. BuyItem: the item. Otherwise 0.
};

static_assert(sizeof(Command) == 20 && alignof(Command) == 4);
static_assert(std::is_trivially_copyable_v<Command>);

// Why the engine refuses a command in this state, or an empty text. Commands come from
// Python, the browser and replay files, so this is where their contents are checked. A
// command that names a minion is refused unless that minion is alive now, and an order for
// a dead champion or at a target that cannot be attacked is refused, so no command is ever
// dropped: it is applied or the caller is told.
std::string_view command_error(const Command& command, const Ruleset& rules, const State& state);

}  // namespace lanesim
