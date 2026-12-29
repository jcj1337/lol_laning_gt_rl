#include "rift_shop.hpp"

#include <algorithm>

namespace lanesim::bots {
namespace {

// The builds of the first full map, used while the switch game.gear is off: Doran's Ring, Boots,
// Luden's Echo, then Ruby Crystals or Needlessly Large Rods.
constexpr Build LANE_STURDY{5, 4, 8, 3, 3, 3};
constexpr Build LANE_POWER{5, 4, 8, 7, 7, 7};

// Takes the parts of a good, and theirs, and adds them to `parts`.
void add_parts(const RiftTuning& t, std::size_t good, GoodCounts& parts) {
    for (const std::int32_t part : parts_of(t, good)) {
        if (part != 0) {
            parts[static_cast<std::size_t>(part - 1)] += 1;
            add_parts(t, static_cast<std::size_t>(part - 1), parts);
        }
    }
}

// The dearest thing on the way to `good` that the champion lacks, can pay and has room for.
void find_best(const RiftTuning& t, const GoodCounts& owned, std::int64_t gold, std::size_t good, GoodCounts& left, std::int32_t& price, std::optional<std::size_t>& best) {
    const RiftPurchase bought = purchase_of(t, owned, good);
    if (bought.fits && bought.price <= gold && bought.price > price) {
        price = bought.price;
        best = good;
    }
    for (const std::int32_t number : parts_of(t, good)) {
        if (number == 0) {
            continue;
        }
        const auto part = static_cast<std::size_t>(number - 1);
        if (left[part] > 0) {
            left[part] -= 1;
        } else {
            find_best(t, owned, gold, part, left, price, best);
        }
    }
}

}  // namespace

Build build_of(const RiftState& s, const RiftTuning& t, Team team, std::size_t i) {
    const auto role = static_cast<std::int32_t>(s.fighters[team][i].role);
    if (t.rift.game.gear == 0) {
        return role == static_cast<std::int32_t>(Role::Top) || role == static_cast<std::int32_t>(Role::Support) ? LANE_STURDY : LANE_POWER;
    }
    const auto count = static_cast<std::uint32_t>(std::count_if(t.rift.build.begin(), t.rift.build.end(), [role](const BuildValues& b) { return b.role == role; }));
    std::uint32_t skip = draw(s.seed, Draw::Build, static_cast<std::uint32_t>(i)) % count;
    for (const BuildValues& b : t.rift.build) {
        if (b.role == role) {
            if (skip == 0) {
                return {b.item_1, b.item_2, b.item_3, b.item_4, b.item_5, b.item_6};
            }
            skip -= 1;
        }
    }
    return {};
}

std::optional<std::size_t> wanted_good(const RiftState& s, const RiftTuning& t, Team team, std::size_t i) {
    const Build build = build_of(s, t, team, i);
    GoodCounts owned = goods_of(s, team, i);
    GoodCounts used{};  // what the finished items were made of
    std::optional<std::size_t> wanted;
    // From the last item to the first, so that Boots count as bought once they are Berserker's Greaves.
    for (std::size_t n = BUILD_ITEMS; n-- > 0;) {
        if (build[n] == 0) {
            continue;
        }
        const auto good = static_cast<std::size_t>(build[n] - 1);
        if (owned[good] > 0) {
            owned[good] -= 1;
            add_parts(t, good, used);
        } else if (used[good] > 0) {
            used[good] -= 1;
        } else {
            wanted = good;
        }
    }
    return wanted;
}

std::int32_t missing_price(const RiftState& s, const RiftTuning& t, Team team, std::size_t i) {
    const std::optional<std::size_t> good = wanted_good(s, t, team, i);
    return good ? purchase_of(t, goods_of(s, team, i), *good).price : 0;
}

std::optional<std::size_t> next_purchase(const RiftState& s, const RiftTuning& t, Team team, std::size_t i) {
    const std::optional<std::size_t> good = wanted_good(s, t, team, i);
    if (!good) {
        return std::nullopt;
    }
    const GoodCounts owned = goods_of(s, team, i);
    GoodCounts left = owned;
    std::int32_t price = 0;
    std::optional<std::size_t> best;
    find_best(t, owned, spendable_gold(s, t.values, team, i), *good, left, price, best);
    return best;
}

bool can_shop(const RiftState& s, const RiftTuning& t, Team team, std::size_t i) {
    const Champion& c = s.champions[team][i];
    return s.fighters[team][i].present == 1 && (c.alive == 0 || distance_squared(c.pos, t.fountains[team]) <= t.fountain_radius * t.fountain_radius);
}

void shop(const RiftState& s, const RiftTuning& t, Team team, std::size_t i, std::vector<RiftCommand>& out) {
    if (!can_shop(s, t, team, i)) {
        return;
    }
    if (const std::optional<std::size_t> good = next_purchase(s, t, team, i)) {
        out.push_back({.tag = RiftTag::BuyItem, .team = team, .champion = static_cast<std::uint8_t>(i), .target_kind = RefKind::None, .pos = {0.0f, 0.0f}, .serial = 0,
                       .amount = static_cast<std::int32_t>(*good)});
    }
}

}  // namespace lanesim::bots
