// What the full map sells. The lane's eight items are here too, and they keep their numbers. The
// map's own items, called gear, go on from there in the order of the [gear.*] tables of
// data/rift/rules.toml. A number that counts through both is called a good.
//
// The lane's ruleset does not know the gear, so a change here cannot touch the lane game.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "rift_state.hpp"
#include "rift_world.hpp"

namespace lanesim {

inline constexpr std::size_t GOODS = ITEMS + GEAR;
inline constexpr std::size_t PARTS = 3;  // the most that one item is made of
using GoodCounts = std::array<std::uint8_t, GOODS>;

// How many of each good a champion owns.
GoodCounts goods_of(const RiftState& s, Team team, std::size_t i);

std::int32_t cost_of(const RiftTuning& t, std::size_t good);  // hundredths of gold
// The parts it is made of, as numbers of goods from 1. 0 stands for none.
std::array<std::int32_t, PARTS> parts_of(const RiftTuning& t, std::size_t good);

// What buying a good costs a champion that owns `goods`, and what it owns afterwards. Parts that it
// has are used up and paid for already, and so are parts of parts.
struct RiftPurchase {
    std::int32_t price;
    GoodCounts goods;
    bool fits;  // false when it would leave more items than slots, or more of this item than allowed
};
RiftPurchase purchase_of(const RiftTuning& t, const GoodCounts& goods, std::size_t good);

// Whether a good is on sale. Gear is not while the switch game.gear is off.
bool on_sale(const RiftTuning& t, std::size_t good);

// The champion pays and gets the item. The caller has checked that it can.
void buy_good(RiftState& s, const RiftTuning& t, Team team, std::size_t i, std::size_t good);

// Why the items or builds of a rules file cannot be used, or an empty text.
std::string_view goods_error(const RulesetValues& lane, const RiftValues& rift);

}  // namespace lanesim
