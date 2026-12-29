// What one seat sees at a decision, and the orders its action stands for.
//
// These are functions of states and nothing else, so the browser build can show a person
// exactly what an agent reads. The delay and the decision phases live in lane_env.hpp.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>

#include "command.hpp"
#include "layout.hpp"
#include "state.hpp"
#include "tick.hpp"

namespace lanesim::env {

// What each choice of the unit head names in the observation it came with, and where the
// observation showed it. An empty reference (kind None) marks a choice with no unit behind it.
struct UnitChoice {
    EntityRef ref;
    Vec2 seen_at;
};
using UnitRefs = std::array<UnitChoice, UNIT_CHOICES>;

// The living units of `seen` that an observation has no row for: minions of either team
// beyond the nearest MINION_ROWS of that team, and shots beyond the nearest PROJECTILE_ROWS.
struct Dropped {
    std::uint32_t minions = 0;
    std::uint32_t projectiles = 0;
};

// Writes `seat`'s observation. `seen` is the game as the seat sees it, which is some ticks
// old. `now` is the present game, read only for what the seat knows at once: the clock and
// its own champion's order, timers, gold, experience, mana and items. Nothing else of `now` reaches `out`.
// Returns what did not fit, so the caller can count it.
Dropped observe(const State& seen, const State& now, const Tuning& tuning, Team seat, std::span<float, OBS_SIZE> out, UnitRefs& units);

// Writes which verbs and which unit choices `seat` can take. A dead champion can only
// Continue or buy, a cast needs the ability learned, off cooldown and paid for, and an item
// can be bought in the fountain or while dead, with the gold and the room for it.
void action_mask(const State& now, const Tuning& tuning, const UnitRefs& units, Team seat, std::span<std::uint8_t, MASK_SIZE> out);

struct AgentAction {
    std::int32_t verb;
    std::int32_t direction;
    std::int32_t distance;
    std::int32_t unit;
};

// True when every head of the action is one of its choices.
bool in_range(const AgentAction& action);

// True when the mask allows the action's verb and, for a verb that reads the unit head, its unit.
bool allowed(const AgentAction& action, std::span<const std::uint8_t, MASK_SIZE> mask);

// The command an allowed action stands for, or nothing for Continue. A Move leads to a
// point at the chosen direction and distance from where the champion stands in `now`,
// pulled back inside the field. A cast's point is pulled back into the ability's range as
// well. The engine may still refuse the command when it is due:
// the unit an Attack names was seen some ticks ago and may have died since.
std::optional<Command> decode(const AgentAction& action, const State& now, const Tuning& tuning, Team seat, const UnitRefs& units);

}  // namespace lanesim::env
