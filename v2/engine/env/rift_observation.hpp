// Turns a state of the full map into what one seat observes, and a seat's action into a command.
#pragma once

#include <cstdint>
#include <optional>
#include <span>

#include "rift_bots.hpp"
#include "rift_layout.hpp"
#include "rift_world.hpp"

namespace lanesim::env {

// What the unit head's choices named in an observation. An empty entry has kind None.
using RiftUnitRefs = std::array<EntityRef, RIFT_UNIT_CHOICES>;

// Writes the observation, the mask and the unit list of a seat. It reads only what the seat's team
// sees. Returns false when the sections were not filled exactly, which is a defect in this file.
bool observe_rift(const RiftState& s, const RiftRules& rules, const RiftTuning& t, std::size_t seat, std::span<float, RIFT_OBS_SIZE> obs,
                  std::span<std::uint8_t, RIFT_MASK_SIZE> mask, RiftUnitRefs& units);

// Whether the four numbers are choices that exist for a seat played this way.
bool rift_action_in_range(Control control, std::span<const std::int32_t, ACTION_HEADS> action);

// The command an action asks for, or nothing for Continue and for a unit that the list does not name.
std::optional<RiftCommand> rift_command_of(const RiftState& s, const RiftTuning& t, std::size_t seat, std::span<const std::int32_t, ACTION_HEADS> action,
                                           const RiftUnitRefs& units);

// The job a seat's number names, in the engine's own numbering, or nothing for JOB_SCRIPT.
std::optional<bots::Job> rift_job_of(std::size_t seat, std::int32_t job);

}  // namespace lanesim::env
