// The scripted controllers: what each one does, and that a game they play is deterministic
// and stays a mirror image of itself.
#include <optional>
#include <vector>

#include <doctest/doctest.h>

#include "bots.hpp"
#include "phases.hpp"
#include "support.hpp"

using namespace lanesim;
using bots::BotKind;

namespace {

// One step of a game in which each team's champion is driven by a controller.
void step_with_bots(Game& game, BotKind team0, BotKind team1) {
    std::vector<Command> commands;
    if (game.state().tick == 0) {
        // Both champions start beside their outer towers, so that a test need not wait for the walk.
        commands.push_back(support::place_champion(0, -1800.0f, 0.0f));
        commands.push_back(support::place_champion(1, 1800.0f, 0.0f));
    }
    const BotKind kinds[2] = {team0, team1};
    // A step cannot hold a placement and an order for one champion, so the controllers start a tick later.
    const bool placing = !commands.empty();
    for (Team team = 0; team < TEAMS && !placing; ++team) {
        if (const std::optional<Command> c = bots::decide(kinds[team], game.state(), game.rules().values(), team)) {
            commands.push_back(*c);
        }
    }
    REQUIRE(game.step(commands) == StepResult::Advanced);
}

void play(Game& game, BotKind team0, BotKind team1, int ticks) {
    for (int t = 0; t < ticks; ++t) {
        step_with_bots(game, team0, team1);
    }
}

}  // namespace

TEST_CASE("the controller that stands still never issues a command") {
    Game game(support::standard_rules());
    for (int t = 0; t < 600; ++t) {
        CHECK_FALSE(bots::decide(BotKind::Still, game.state(), game.rules().values(), 0).has_value());
        support::run(game, 1);
    }
}

TEST_CASE("the passive controller walks to its own outer tower and stays there") {
    Game game(support::standard_rules());
    play(game, BotKind::Passive, BotKind::Passive, 30 * 60 * 3);
    CHECK(support::distance(game.state().champions[0].pos, {-1864.0f, 0.0f}) <= 60.0f);
    CHECK(support::distance(game.state().champions[1].pos, {1864.0f, 0.0f}) <= 60.0f);
    CHECK(game.state().champions[0].creep_score == 0);
}

TEST_CASE("the last-hitting controller is credited with minions and attacks nothing it cannot kill") {
    Game game(support::standard_rules());
    std::uint32_t wasted = 0;
    for (int t = 0; t < 30 * 60 * 5; ++t) {
        const State before = game.state();
        step_with_bots(game, BotKind::LastHitter, BotKind::Still);
        // Every attack it begins is on a minion that one attack kills at that moment.
        const Champion& was = before.champions[0];
        const Champion& is = game.state().champions[0];
        if (was.action == Action::Free && is.action == Action::WindingUp) {
            const Minion* target = find_minion(before, 1, is.target);
            REQUIRE(target != nullptr);
            if (target->hp > champion_level_stats(game.rules().values(), is.level).attack_damage) {
                wasted += 1;
            }
        }
    }
    CHECK(game.state().champions[0].creep_score >= 20);
    CHECK(wasted == 0);
    CHECK(game.state().champions[0].gold > 0);
    CHECK(game.state().champions[1].creep_score == 0);
}

TEST_CASE("the pushing controller kills minions faster than the last-hitting one lets them die") {
    Game pushed(support::standard_rules());
    play(pushed, BotKind::Pusher, BotKind::Still, 30 * 60 * 4);
    Game farmed(support::standard_rules());
    play(farmed, BotKind::LastHitter, BotKind::Still, 30 * 60 * 4);
    // Team 1 has lost more minions when its enemy attacks without pause.
    CHECK(pushed.state().next_serial[1] == farmed.state().next_serial[1]);
    CHECK(support::living_minions(pushed.state(), 1) < support::living_minions(farmed.state(), 1));
}

TEST_CASE("a game between two controllers of one kind equals its own mirror image at every tick") {
    for (const BotKind kind : {BotKind::LastHitter, BotKind::Pusher, BotKind::Passive}) {
        CAPTURE(static_cast<int>(kind));
        Game game(support::standard_rules());
        for (int t = 0; t < 30 * 60 * 8; ++t) {
            step_with_bots(game, kind, kind);
            CAPTURE(game.state().tick);
            REQUIRE(support::difference(mirrored(game.state()), game.state()) == "");
            REQUIRE(state_error(game.state(), game.rules()) == "");
        }
    }
}

TEST_CASE("a game between two different controllers plays out the same way twice") {
    Game first(support::standard_rules());
    Game second(support::standard_rules());
    for (int t = 0; t < 30 * 60 * 6; ++t) {
        step_with_bots(first, BotKind::LastHitter, BotKind::Pusher);
        step_with_bots(second, BotKind::LastHitter, BotKind::Pusher);
        REQUIRE(first.digest() == second.digest());
    }
    CHECK(first.state().champions[0].creep_score + first.state().champions[1].creep_score > 20);
}
