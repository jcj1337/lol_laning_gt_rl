// Scripted players for the full map. They are fixtures: something that plays all ten positions, so
// that the map can be watched, measured and compared. What they do was written by hand, and none
// of it is a finding (docs/v2/full_map.md section 7).
//
// The work is split in two. `plan` gives each champion of a team a job, such as "farm the bottom
// lane" or "kill the dragon". `act` carries a job out: whom to attack, where to stand, when to run.
// A study replaces the jobs of some champions and leaves the rest to `plan`, so that two
// alternatives differ in what a champion is asked to do and not in how well it does it.
//
// Both are functions of the state alone, as the lane's controllers are. They use only what the team
// can know: units it sees, places where it last saw somebody, and announced times.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "rift_command.hpp"
#include "rift_world.hpp"

namespace lanesim::bots {

enum class Task : std::uint8_t {
    Rest = 0,   // go home, by recall where it is safe, then heal and shop
    Farm = 1,   // lane `which`: take minions that one attack kills, and stay behind the own wave
    Push = 2,   // lane `which`: attack minions without pause, then the structure behind them
    Clear = 3,  // camp `which`: kill it. Objectives are camps too.
    Guard = 4,  // stand at `place` and fight what comes near
    Hunt = 5,   // enemy champion `which`: go where it was last seen and attack it
};
inline constexpr std::uint8_t TASK_COUNT = 6;

struct Job {
    Task task = Task::Rest;
    std::uint8_t which = 0;
    Vec2 place{0.0f, 0.0f};
};
using Jobs = std::array<Job, TEAM_SIZE>;

// What the team's champions do when nobody says otherwise.
Jobs plan(const RiftState& s, const RiftTuning& t, Team team);

// Adds the commands of champion `i` for the next tick to `out`: at most one order, and the instants
// that go with it. Together they pass RiftGame::commands_error.
void act(const RiftState& s, const RiftTuning& t, Team team, std::size_t i, const Job& job, std::vector<RiftCommand>& out);

// `plan` and `act` for a whole team.
void play(const RiftState& s, const RiftTuning& t, Team team, std::vector<RiftCommand>& out);

// The bots look at the game this often, about four times a second.
inline constexpr std::uint32_t DECIDE_EVERY = 8;

}  // namespace lanesim::bots
