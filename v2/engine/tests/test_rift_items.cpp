// The full map's own items: what they cost, what they give, and the lists that every seat buys from.
#include <numeric>

#include "rift_items.hpp"
#include "rift_shop.hpp"
#include "rift_support.hpp"

using namespace lanesim;

namespace {

constexpr std::string_view ALONE = "game.lane_top=0\ngame.lane_mid=0\ngame.lane_bot=0\ngame.jungle=0\ngame.objectives=0\n";

std::size_t good_named(std::string_view key) {
    std::size_t good = ITEMS;
    for (const std::string_view name : RIFT_KEYS) {
        if (name.starts_with("gear.") && name.ends_with(".cost")) {
            if (name.substr(5, name.size() - 10) == key) {
                return good;
            }
            good += 1;
        }
    }
    FAIL("no such item");
    return 0;
}

void give(RiftState& s, Team team, std::size_t i, std::string_view key) { s.fighters[team][i].gear[good_named(key) - ITEMS] += 1; }

}  // namespace

TEST_CASE("an item uses up the parts that a champion has, and parts of parts, and costs what is left") {
    const auto setup = rift_setup(std::string(ALONE));
    const RiftTuning& t = setup->tuning();
    const std::size_t axe = good_named("hearthbound_axe");
    const std::size_t kraken = good_named("kraken_slayer");
    GoodCounts owned{};
    CHECK(purchase_of(t, owned, kraken).price == 300'000);
    owned[good_named("long_sword")] = 1;
    owned[good_named("dagger")] = 1;
    // 3000 less a Long Sword of 350 and a Dagger of 250, whichever part they were for.
    const RiftPurchase whole = purchase_of(t, owned, kraken);
    CHECK(whole.price == 240'000);
    CHECK(whole.fits);
    CHECK(std::accumulate(whole.goods.begin(), whole.goods.end(), 0) == 1);
    const RiftPurchase half = purchase_of(t, owned, axe);
    CHECK(half.price == 60'000);
    CHECK(purchase_of(t, half.goods, kraken).price == 180'000);
    CHECK_FALSE(purchase_of(t, whole.goods, kraken).fits);  // one of a kind
    // Six slots.
    GoodCounts full{};
    full[good_named("pickaxe")] = 6;
    CHECK_FALSE(purchase_of(t, full, good_named("dagger")).fits);
    CHECK(purchase_of(t, full, good_named("infinity_edge")).fits);
}

TEST_CASE("items add what their tables say to a champion's statistics") {
    const auto setup = rift_setup(std::string(ALONE));
    const RiftTuning& t = setup->tuning();
    RiftGame game(setup, 1);
    run_ticks(game, 1, {tool(RiftTag::SetChampionLevel, 0, 3, 0, 11)});
    RiftState s = game.state();
    const ChampionStats bare = stats_of(s, t, 0, 3);

    give(s, 0, 3, "bf_sword");
    give(s, 0, 3, "giants_belt");
    give(s, 0, 3, "wardens_mail");
    ChampionStats now = stats_of(s, t, 0, 3);
    CHECK(now.attack_damage == bare.attack_damage + 4'000);
    CHECK(now.max_hp == bare.max_hp + 35'000);
    CHECK(now.armor == bare.armor + 40'000);
    CHECK(defences_of(s, t, 0, 3).armor == now.armor);
    CHECK(now.magic_resist == bare.magic_resist);

    // Attack speeds add up as shares of the speed at level 1.
    s = game.state();
    give(s, 0, 3, "phantom_dancer");
    now = stats_of(s, t, 0, 3);
    const auto speed = [](std::uint32_t period) { return 1.0 / static_cast<double>(period); };
    CHECK(speed(now.attack_period) == doctest::Approx(speed(bare.attack_period) + 0.65 * speed(t.champion[1].attack_period)).epsilon(0.001));
    CHECK(static_cast<double>(now.attack_windup) / now.attack_period == doctest::Approx(static_cast<double>(bare.attack_windup) / bare.attack_period).epsilon(0.001));
    // Critical hits raise every attack by their average, but not one on a structure.
    CHECK(now.attack_damage == bare.attack_damage * 5 / 4);
    s.champions[0][3].order = Order::Attack;
    s.champions[0][3].target = {.serial = 0, .kind = RefKind::Tower, .slot = 0, .reserved = 0};
    CHECK(attacks_of(s, t, 0, 3).attack_damage == bare.attack_damage);

    // Rabadon's Deathcap raises the ability power of the lane's items too, and the Orb with it.
    s = game.state();
    s.champions[0][3].items[7] = 1;
    const ChampionStats with_echo = stats_of(s, t, 0, 3);
    give(s, 0, 3, "rabadons_deathcap");
    now = stats_of(s, t, 0, 3);
    CHECK(now.ability_power == (with_echo.ability_power + 13'000) * 13 / 10);
    const std::int64_t added = std::int64_t{now.ability_power - with_echo.ability_power} * t.values.orb_ability_power_share / SHARE_SCALE;
    CHECK(now.orb_damage == doctest::Approx(static_cast<double>(with_echo.orb_damage) + static_cast<double>(added) * t.rift.role[3].orb_share / SHARE_SCALE).epsilon(0.001));
    CHECK(stats_of(s, t, 1, 3).ability_power == bare.ability_power);
}

TEST_CASE("every build can be finished in its order, and a champion with gold is never stuck") {
    for (const std::uint64_t seed : {1ULL, 2ULL, 3ULL, 4ULL, 5ULL, 6ULL}) {
        RiftGame game(rift_setup(std::string(ALONE)), seed);
        const RiftTuning& t = game.tuning();
        std::int32_t whole = 0;
        for (std::uint8_t i = 0; i < TEAM_SIZE; ++i) {
            CHECK(bots::build_of(game.state(), t, 0, i) == bots::build_of(game.state(), t, 1, i));
        }
        std::vector<RiftCommand> orders;
        // Little gold at a time, so that parts are bought on the way.
        for (int round = 0; round < 60; ++round) {
            orders.clear();
            for (std::uint8_t i = 0; i < TEAM_SIZE; ++i) {
                orders.push_back(tool(RiftTag::GiveGold, 0, i, 0, 40'000));
            }
            run_ticks(game, 1, orders);
            for (int tick = 0; tick < 3; ++tick) {
                orders.clear();
                for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
                    bots::shop(game.state(), t, 0, i, orders);
                }
                run_ticks(game, 1, orders);
            }
        }
        for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
            CAPTURE(seed);
            CAPTURE(i);
            CHECK_FALSE(bots::wanted_good(game.state(), t, 0, i).has_value());
            CHECK(bots::missing_price(game.state(), t, 0, i) == 0);
            const GoodCounts goods = goods_of(game.state(), 0, i);
            whole = std::accumulate(goods.begin(), goods.end(), 0);
            CHECK(whole <= 6);
            std::int64_t worth = 0;
            for (std::size_t good = 0; good < GOODS; ++good) {
                worth += std::int64_t{goods[good]} * cost_of(t, good);
            }
            CHECK(worth == game.state().champions[0][i].gold_spent);  // nothing was paid for twice
            CHECK(worth > 1'200'000);
        }
    }
}

TEST_CASE("without the gear the shop sells the lane's eight items, as before") {
    RiftGame game(rift_setup(std::string(ALONE) + "game.gear=0\n"), 1);
    CHECK(game.commands_error(std::array{tool(RiftTag::BuyItem, 0, 3, 0, static_cast<std::int32_t>(ITEMS))}) == "a champion buys an item that is not on sale");
    CHECK(bots::build_of(game.state(), game.tuning(), 0, 3) == bots::Build{5, 4, 8, 7, 7, 7});
    CHECK(rift_setup()->rules().hash() != game.setup()->rules().hash());
    CHECK(RiftGame(rift_setup(), 1).commands_error(std::array{tool(RiftTag::BuyItem, 0, 3, 0, static_cast<std::int32_t>(GOODS))}) == "a champion buys an item that is not on sale");
}

TEST_CASE("rules with an item before its part, or below the price of its parts, are refused") {
    std::string error;
    CHECK(RiftSetup::make(rift_sources("gear.long_sword.component_1=9"), error) == nullptr);
    CHECK(error == "a part of an item must stand before the item");
    CHECK(RiftSetup::make(rift_sources("gear.kraken_slayer.cost=100000"), error) == nullptr);
    CHECK(error == "an item costs less than its parts, or has too many of them");
    CHECK(RiftSetup::make(rift_sources("build.mid_deathcap.item_3=99"), error) == nullptr);
    CHECK(RiftSetup::make(rift_sources("build.mid_deathcap.role=1\nbuild.mid_hourglass.role=1"), error) == nullptr);
    CHECK(error == "a role has no build");
}
