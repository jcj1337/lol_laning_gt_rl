// Commands for the full map. A command is the lane's with one more thing to say: which champion
// of the team it is for.
#pragma once

#include <cstdint>
#include <string_view>
#include <type_traits>

#include "command.hpp"
#include "rift_state.hpp"

namespace lanesim {

// The tags 4 to 11 of CommandTag mean the same here. The lane refuses all of the following.
enum class RiftTag : std::uint8_t {
    Move = 4,
    Attack = 5,
    Stop = 6,
    Recall = 7,
    PlaceChampion = 8,     // sandbox
    SetChampionLevel = 9,  // sandbox
    CastOrb = 10,
    BuyItem = 11,
    // The champion puts a ward at `pos`, within reach. Its oldest one is taken away when it has three.
    PlaceWard = 12,
    // Smite: true damage at once to the monster or enemy minion that `serial` names. Junglers only.
    Smite = 13,
    // The champion that holds the Herald's eye calls her into the nearest lane, where it stands.
    CallHerald = 14,
    // Sandbox tools, for scenes and for counterfactual starts.
    SetHp = 20,          // the champion has `amount` hundredths of HP, at most its maximum
    GiveGold = 21,       // the champion gets `amount` hundredths
    PlaceMinion = 22,    // `amount` is lane * 8 + kind, at `pos`
    RemoveStructure = 23,  // structure `serial` of the team falls, without a reward
    SpawnCamp = 24,      // camp `serial` appears now
    ClearCamp = 25,      // camp `serial` is cleared now, without a reward. It returns after its usual time, and both teams know when.
    SetSpawnTimes = 26,  // camp `serial` appears at `amount` milliseconds of game time
    GiveDragon = 27,     // the team has slain a dragon of element `amount`: its lasting bonus alone, without gold or experience
};

struct RiftCommand {
    RiftTag tag;
    Team team;
    std::uint8_t champion;  // 0 to 4. 0 for a sandbox tool that is not about a champion.
    RefKind target_kind;    // Attack and Smite only, otherwise None
    Vec2 pos;
    // Attack: the serial of a minion or a monster, a structure's slot or an enemy champion. Smite: a serial.
    std::uint32_t serial;
    std::int32_t amount;
};
static_assert(sizeof(RiftCommand) == 20 && alignof(RiftCommand) == 4);
static_assert(std::is_trivially_copyable_v<RiftCommand>);

inline bool is_player_order(RiftTag tag) { return tag <= RiftTag::CallHerald && tag != RiftTag::PlaceChampion && tag != RiftTag::SetChampionLevel; }
// These can stand beside a move or an attack of the same champion in one tick, since they take no
// time and leave its order alone.
inline bool is_instant(RiftTag tag) {
    return tag == RiftTag::CastOrb || tag == RiftTag::BuyItem || tag == RiftTag::PlaceWard || tag == RiftTag::Smite || tag == RiftTag::CallHerald;
}

struct RiftTuning;
// Why the engine refuses a command in this state, or an empty text. An order that names a unit is
// refused when the team does not see that unit, so an answer never tells where an enemy is.
std::string_view rift_command_error(const RiftCommand& command, const RiftRules& rules, const RiftTuning& tuning, const RiftState& state);

}  // namespace lanesim
