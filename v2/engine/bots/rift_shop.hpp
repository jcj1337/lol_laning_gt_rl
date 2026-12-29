// What a champion on the full map buys. Every seat buys this way, whoever plays it: the list of a
// build is followed in its order, and nobody chooses an item. What stays a decision is when to have
// the gold, when to walk back for it, and what else could have been done in that time (D-160).
//
// The builds are the [build.*] tables of data/rift/rules.toml. A role has several, and the game's
// seed draws one for each place in the team, so a study over many seeds is not about one list of items.
// The two teams get the same ones: neither has the better draw, and a turned game stays the same game.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

#include "rift_command.hpp"
#include "rift_items.hpp"

namespace lanesim::bots {

inline constexpr std::size_t BUILD_ITEMS = 6;
using Build = std::array<std::int32_t, BUILD_ITEMS>;  // numbers of goods from 1, 0 for none

// The build that the seed drew for this champion.
Build build_of(const RiftState& s, const RiftTuning& t, Team team, std::size_t i);

// The first item of the build that the champion has neither whole nor used up in a later one.
std::optional<std::size_t> wanted_good(const RiftState& s, const RiftTuning& t, Team team, std::size_t i);

// What it still has to pay for that item, in hundredths, or 0 when the build is complete.
std::int32_t missing_price(const RiftState& s, const RiftTuning& t, Team team, std::size_t i);

// The best purchase towards that item with the gold at hand: the item, or else the dearest part of
// it that is missing.
std::optional<std::size_t> next_purchase(const RiftState& s, const RiftTuning& t, Team team, std::size_t i);

// Whether the champion can buy where it is: in its fountain, or dead.
bool can_shop(const RiftState& s, const RiftTuning& t, Team team, std::size_t i);

// Adds the purchase for the next tick to `out`, if there is one. A tick takes one purchase of a
// champion, so a champion with much gold shops for a few ticks.
void shop(const RiftState& s, const RiftTuning& t, Team team, std::size_t i, std::vector<RiftCommand>& out);

}  // namespace lanesim::bots
