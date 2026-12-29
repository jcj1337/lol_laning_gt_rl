#include "rift_items.hpp"

#include <algorithm>
#include <numeric>

namespace lanesim {
namespace {

// The most parts, parts of parts included, that any item may be made of. purchase_of keeps the
// parts it looks for in an array of this size, so goods_error checks it when the rules are loaded.
constexpr std::size_t MOST_PARTS = 16;

std::array<std::int32_t, PARTS> parts_in(const RulesetValues& lane, const RiftValues& rift, std::size_t good) {
    if (good < ITEMS) {
        return {lane.items[good].component_1, lane.items[good].component_2, 0};
    }
    const GearValues& g = rift.gear[good - ITEMS];
    return {g.component_1, g.component_2, g.component_3};
}

std::int32_t cost_in(const RulesetValues& lane, const RiftValues& rift, std::size_t good) {
    return good < ITEMS ? lane.items[good].cost : rift.gear[good - ITEMS].cost;
}

}  // namespace

GoodCounts goods_of(const RiftState& s, Team team, std::size_t i) {
    GoodCounts goods{};
    std::copy_n(s.champions[team][i].items.begin(), ITEMS, goods.begin());
    std::copy_n(s.fighters[team][i].gear.begin(), GEAR, goods.begin() + ITEMS);
    return goods;
}

std::int32_t cost_of(const RiftTuning& t, std::size_t good) { return cost_in(t.values, t.rift, good); }
std::array<std::int32_t, PARTS> parts_of(const RiftTuning& t, std::size_t good) { return parts_in(t.values, t.rift, good); }

bool on_sale(const RiftTuning& t, std::size_t good) { return good < ITEMS || (good < GOODS && t.rift.game.gear == 1); }

RiftPurchase purchase_of(const RiftTuning& t, const GoodCounts& goods, std::size_t good) {
    RiftPurchase result{.price = cost_of(t, good), .goods = goods, .fits = false};
    std::array<std::int32_t, MOST_PARTS + PARTS> wanted{};
    std::size_t count = 0;
    const auto want_parts_of = [&t, &wanted, &count](std::size_t whole) {
        for (const std::int32_t part : parts_of(t, whole)) {
            if (part != 0) {
                wanted[count++] = part;
            }
        }
    };
    want_parts_of(good);
    while (count > 0) {
        const auto part = static_cast<std::size_t>(wanted[--count] - 1);
        if (result.goods[part] > 0) {
            result.goods[part] -= 1;
            result.price -= cost_of(t, part);
        } else {
            want_parts_of(part);
        }
    }
    result.goods[good] += 1;
    const std::int32_t owned = std::accumulate(result.goods.begin(), result.goods.end(), std::int32_t{0});
    const std::int32_t most = good < ITEMS ? t.values.items[good].most_owned : t.rift.gear[good - ITEMS].most_owned;
    result.fits = owned <= t.values.economy_item_slots && (most == 0 || result.goods[good] <= most);
    return result;
}

void buy_good(RiftState& s, const RiftTuning& t, Team team, std::size_t i, std::size_t good) {
    Champion& c = s.champions[team][i];
    const ChampionStats was = stats_of(s, t, team, i);
    const RiftPurchase bought = purchase_of(t, goods_of(s, team, i), good);
    c.gold_spent = saturating_add(c.gold_spent, bought.price);
    std::copy_n(bought.goods.begin(), ITEMS, c.items.begin());
    std::copy_n(bought.goods.begin() + ITEMS, GEAR, s.fighters[team][i].gear.begin());
    if (c.alive == 1) {
        // As with a level, new HP and mana come filled. Using up a part can also take some away.
        const ChampionStats is = stats_of(s, t, team, i);
        c.hp = std::min(c.hp + std::max(is.max_hp - was.max_hp, 0), is.max_hp);
        c.mana = std::min(c.mana + std::max(is.max_mana - was.max_mana, 0), is.max_mana);
    }
}

std::string_view goods_error(const RulesetValues& lane, const RiftValues& rift) {
    std::array<std::size_t, GOODS> size{};  // how many parts a good is made of, parts of parts included
    for (std::size_t good = 0; good < GOODS; ++good) {
        std::int64_t paid = 0;
        for (const std::int32_t part : parts_in(lane, rift, good)) {
            if (part < 0 || part > static_cast<std::int32_t>(good)) {
                return "a part of an item must stand before the item";
            }
            if (part != 0) {
                paid += cost_in(lane, rift, static_cast<std::size_t>(part - 1));
                size[good] += 1 + size[static_cast<std::size_t>(part - 1)];
            }
        }
        if (paid > cost_in(lane, rift, good) || size[good] > MOST_PARTS) {
            return "an item costs less than its parts, or has too many of them";
        }
    }
    std::array<bool, TEAM_SIZE> has_build{};
    for (const BuildValues& build : rift.build) {
        for (const std::int32_t item : {build.item_1, build.item_2, build.item_3, build.item_4, build.item_5, build.item_6}) {
            if (item > static_cast<std::int32_t>(GOODS)) {
                return "a build names an item that does not exist";
            }
        }
        if (build.role >= static_cast<std::int32_t>(TEAM_SIZE)) {
            return "a build names a role that does not exist";
        }
        has_build[static_cast<std::size_t>(build.role)] = true;
    }
    return std::find(has_build.begin(), has_build.end(), false) != has_build.end() ? "a role has no build" : "";
}

}  // namespace lanesim
