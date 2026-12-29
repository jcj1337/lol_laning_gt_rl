// Gold that can be spent, and items (decision D-142).
#include <doctest/doctest.h>

#include <cmath>

#include "bots.hpp"
#include "phases.hpp"
#include "support.hpp"

using namespace lanesim;

namespace {

constexpr std::int32_t TOME = 0;
constexpr std::int32_t SAPPHIRE = 1;
constexpr std::int32_t RUBY = 2;
constexpr std::int32_t BOOTS = 3;
constexpr std::int32_t RING = 4;
constexpr std::int32_t LOST_CHAPTER = 5;
constexpr std::int32_t ROD = 6;
constexpr std::int32_t LUDENS = 7;

// No waves, and this much gold from the start.
RulesetValues rich(std::int32_t gold) {
    RulesetValues v = support::no_waves();
    v.economy_starting_gold = gold * HP_SCALE;
    return v;
}

ChampionStats stats_of(const Game& game, Team team) {
    const Champion& c = game.state().champions[team];
    return with_items(champion_level_stats(game.rules().values(), c.level), game.rules().values(), c.items);
}

bool refused(const Game& game, const Command& command) { return !command_error(command, game.rules(), game.state()).empty(); }

}  // namespace

TEST_CASE("a champion starts with 500 gold and gets 2.04 a second from 1:05") {
    Game game(support::rules_from(support::no_waves()));
    const RulesetValues& v = game.rules().values();
    CHECK(spendable_gold(game.state(), v, 0) == 50'000);
    support::run_until_tick(game, 1950);
    CHECK(spendable_gold(game.state(), v, 0) == 50'000);
    support::run_until_tick(game, 1950 + 300);
    CHECK(spendable_gold(game.state(), v, 0) == 52'040);
    support::run_until_tick(game, 1950 + 1800);
    CHECK(spendable_gold(game.state(), v, 1) == 50'000 + 6 * 2'040);
    CHECK(game.state().champions[0].gold == 0);  // what it earned is another number
}

TEST_CASE("an item gives its statistics at once, and the new HP and mana come filled") {
    Game game(support::rules_from(rich(500)));
    const ChampionStats before = stats_of(game, 0);
    support::step_with(game, {support::buy(0, RING)});
    const Champion& c = game.state().champions[0];
    const ChampionStats after = stats_of(game, 0);
    CHECK(c.items[RING] == 1);
    CHECK(c.gold_spent == 40'000);
    CHECK(after.max_hp == before.max_hp + 9'000);
    CHECK(c.hp == after.max_hp);
    CHECK(after.ability_power == 1'800);
    CHECK(after.orb_damage == before.orb_damage + 1'260);  // 70 percent of 18
    CHECK(after.mana_regen_per_5s == before.mana_regen_per_5s + 500);
    // The other champion has nothing of it.
    CHECK(stats_of(game, 1).max_hp == before.max_hp);
}

TEST_CASE("a purchase needs the shop, the gold, the room and an item that may be owned again") {
    Game game(support::rules_from(rich(100'000)));
    CHECK(refused(game, support::buy(0, -1)));
    CHECK(refused(game, support::buy(0, static_cast<std::int32_t>(ITEMS))));
    support::step_with(game, {support::buy(0, BOOTS), support::buy(1, BOOTS)});
    CHECK(refused(game, support::buy(0, BOOTS)));
    for (int i = 0; i < 5; ++i) {
        support::step_with(game, {support::buy(0, RUBY)});
    }
    CHECK(refused(game, support::buy(0, RUBY)));   // a seventh item
    CHECK_FALSE(refused(game, support::buy(1, RUBY)));
    const float edge = static_cast<float>(game.rules().values().lane_fountain_x - game.rules().values().lane_fountain_radius);
    support::step_with(game, {support::place_champion(1, edge + 1.0f, 0.0f)});
    CHECK_FALSE(refused(game, support::buy(1, RUBY)));
    support::step_with(game, {support::place_champion(1, edge - 1.0f, 0.0f)});
    CHECK(refused(game, support::buy(1, RUBY)));

    Game poor(support::rules_from(rich(399)));
    CHECK(refused(poor, support::buy(0, RING)));
    CHECK_FALSE(refused(poor, support::buy(0, SAPPHIRE)));
    CHECK(poor.step(std::vector<Command>{support::buy(0, SAPPHIRE), support::stop(0)}) == StepResult::InvalidCommand);

    RulesetValues closed = rich(100'000);
    closed.economy_item_slots = 0;
    CHECK(refused(Game(support::rules_from(closed)), support::buy(0, SAPPHIRE)));
}

TEST_CASE("a finished item uses up the parts that are owned and costs the rest") {
    Game game(support::rules_from(rich(2'750)));
    support::step_with(game, {support::buy(0, TOME)});
    support::step_with(game, {support::buy(0, SAPPHIRE)});
    CHECK(purchase(game.rules().values(), game.state().champions[0].items, LOST_CHAPTER).price == 50'000);
    // Straight to the end: the parts of a part count as well.
    CHECK(purchase(game.rules().values(), game.state().champions[0].items, LUDENS).price == 205'000);
    support::step_with(game, {support::buy(0, LOST_CHAPTER)});
    support::step_with(game, {support::buy(0, TOME)});
    const Purchase last = purchase(game.rules().values(), game.state().champions[0].items, LUDENS);
    CHECK(last.price == 115'000);
    support::step_with(game, {support::buy(0, LUDENS)});
    const Champion& c = game.state().champions[0];
    CHECK(c.items == ItemCounts{0, 0, 0, 0, 0, 0, 0, 1});
    CHECK(c.gold_spent == 275'000);  // the same by any road
    CHECK(spendable_gold(game.state(), game.rules().values(), 0) == 0);
}

TEST_CASE("a full inventory still takes an item that is built from what is in it") {
    Game game(support::rules_from(rich(100'000)));
    for (const std::int32_t item : {TOME, SAPPHIRE, ROD, ROD, ROD, ROD}) {
        support::step_with(game, {support::buy(0, item)});
    }
    CHECK(refused(game, support::buy(0, TOME)));
    support::step_with(game, {support::buy(0, LOST_CHAPTER)});
    CHECK(game.state().champions[0].items == ItemCounts{0, 0, 0, 0, 0, 1, 4, 0});
}

TEST_CASE("boots make the champion faster and haste shortens the cooldown") {
    Game game(support::rules_from(rich(10'000)));
    support::step_with(game, {support::buy(0, BOOTS)});
    support::step_with(game, {support::buy(0, LUDENS), support::move(1, 8000.0f, 0.0f)});
    support::step_with(game, {support::move(0, -8000.0f, 0.0f)});
    const float own_start = game.state().champions[0].pos.x;
    const float other_start = game.state().champions[1].pos.x;
    support::run(game, 30);
    CHECK(std::fabs(game.state().champions[0].pos.x - own_start - 355.0f) < 0.1f);
    CHECK(std::fabs(other_start - game.state().champions[1].pos.x - 330.0f) < 0.1f);
    // 7 s times 100 / 110, in sub-ticks.
    CHECK(stats_of(game, 0).orb_cooldown == 190'909);
    CHECK(stats_of(game, 1).orb_cooldown == 210'000);
    const Champion& c = game.state().champions[0];
    const std::uint32_t now = game.state().tick * SUBTICKS_PER_TICK;
    support::step_with(game, {support::cast_orb(0, c.pos.x, c.pos.y)});
    CHECK(game.state().champions[0].orb_ready_at == now + 190'909);
    CHECK(game.state().areas[0].damage == 9'000 + 7'000);
}

TEST_CASE("a dead champion can shop, and comes back with what it bought") {
    Game game(support::rules_from(rich(10'000)));
    // The enemy fountain kills it.
    support::step_with(game, {support::place_champion(0, 9000.0f, 0.0f)});
    REQUIRE(game.state().champions[0].alive == 0);
    support::step_with(game, {support::buy(0, RUBY)});
    CHECK(game.state().champions[0].hp == 0);
    while (game.state().champions[0].alive == 0) {
        support::run(game, 1);
    }
    CHECK(game.state().champions[0].hp == stats_of(game, 0).max_hp);
    CHECK(game.state().champions[0].hp == game.rules().values().champion_hp + 15'000);
}

TEST_CASE("a state with items or spending that cannot be is refused") {
    Game game(support::rules_from(rich(500)));
    const auto error_with = [&game](auto change) {
        State state = game.state();
        change(state.champions[0]);
        return !state_error(state, game.rules()).empty();
    };
    CHECK_FALSE(error_with([](Champion&) {}));
    CHECK(error_with([](Champion& c) { c.gold_spent = 50'001; }));
    CHECK(error_with([](Champion& c) { c.gold_spent = -1; }));
    CHECK(error_with([](Champion& c) { c.items[static_cast<std::size_t>(TOME)] = 7; }));
    CHECK(error_with([](Champion& c) { c.items[static_cast<std::size_t>(BOOTS)] = 2; }));
    CHECK_FALSE(error_with([](Champion& c) { c.items[static_cast<std::size_t>(TOME)] = 6; }));
}

TEST_CASE("item data that contradict each other are refused") {
    const auto error_with = [](auto change) {
        RulesetValues v = support::standard_rules().values();
        change(v);
        std::string error;
        return !Ruleset::from_values(v, error).has_value();
    };
    CHECK_FALSE(error_with([](RulesetValues&) {}));
    CHECK(error_with([](RulesetValues& v) { v.items[0].component_1 = 1; }));              // built from itself
    CHECK(error_with([](RulesetValues& v) { v.items[0].component_1 = 2; }));              // built from a later one
    CHECK(error_with([](RulesetValues& v) { v.items[LOST_CHAPTER].cost = 69'999; }));     // cheaper than its parts
    CHECK(error_with([](RulesetValues& v) { v.items[RUBY].haste = 101; }));
    CHECK(error_with([](RulesetValues& v) { v.orb_cooldown_ms = 1'000; }));               // 6 items of 10 haste bring it to 0.625 s
}

TEST_CASE("a ruleset file with a mistake in an item is refused") {
    const auto error_of = [](const std::string& from, const std::string& to) {
        std::string text = support::standard_ruleset_text();
        const std::size_t at = text.find(from);
        REQUIRE(at != std::string::npos);
        text.replace(at, from.size(), to);
        std::string error;
        CHECK_FALSE(parse_ruleset(text, error).has_value());
        return error;
    };
    CHECK(error_of("[item.boots]", "[item.sandals]").find("sandals") != std::string::npos);
    CHECK(error_of("move_speed = 25", "speed = 25").find("item.boots.speed") != std::string::npos);
    CHECK(error_of("move_speed = 25", "move_speed = 2.5").find("integer") != std::string::npos);
}

TEST_CASE("the shopping controller buys the ring first, then the parts of its item as the gold comes in") {
    Game game(support::rules_from(support::no_waves()));
    const RulesetValues& v = game.rules().values();
    std::vector<std::int32_t> bought;
    for (int t = 0; t < 30 * 60 * 25 && bought.size() < 6; ++t) {
        if (const std::optional<Command> c = bots::shop(game.state(), v, 0)) {
            bought.push_back(c->amount);
            REQUIRE(game.step(std::vector<Command>{*c}) == StepResult::Advanced);
        } else {
            support::run(game, 1);
        }
    }
    CHECK(bought == std::vector<std::int32_t>{RING, SAPPHIRE, TOME, LOST_CHAPTER, TOME, LUDENS});
    support::step_with(game, {support::place_champion(0, 0.0f, 0.0f)});
    CHECK_FALSE(bots::shop(game.state(), v, 0).has_value());
}
