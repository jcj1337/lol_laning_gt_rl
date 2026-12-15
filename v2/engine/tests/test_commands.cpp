// The sandbox commands that remove and damage a minion.
#include <array>

#include <doctest/doctest.h>

#include "support.hpp"

using namespace lanesim;

namespace {

// One caster of each team, far from each other and from the towers.
Game two_lone_casters() {
    Game game(support::rules_from(support::no_waves()));
    support::step_with(game, {support::place(0, MinionKind::Caster, -900.0f, 0.0f), support::place(1, MinionKind::Caster, 900.0f, 0.0f)});
    return game;
}

}  // namespace

TEST_CASE("a removal takes the named minion off the lane and leaves the others") {
    Game game = two_lone_casters();
    support::step_with(game, {support::remove(1, 1)});
    CHECK(support::minion(game.state(), 1, 1) == nullptr);
    CHECK(support::minion(game.state(), 0, 1) != nullptr);
    CHECK(state_error(game.state(), game.rules()) == "");
}

TEST_CASE("a damage command takes its amount, and removes the minion when the amount reaches its HP") {
    Game game = two_lone_casters();
    support::step_with(game, {support::damage(0, 1, 12'345)});
    CHECK(support::minion(game.state(), 0, 1)->hp == 27'500 - 12'345);
    support::step_with(game, {support::damage(0, 1, 27'500 - 12'345 - 1)});
    CHECK(support::minion(game.state(), 0, 1)->hp == 1);
    support::step_with(game, {support::damage(0, 1, 1)});
    CHECK(support::minion(game.state(), 0, 1) == nullptr);
    CHECK(support::minion(game.state(), 1, 1)->hp == 27'500);
}

TEST_CASE("a command that names a minion that is not alive is refused, and nothing changes") {
    Game game = two_lone_casters();
    support::step_with(game, {support::remove(0, 1)});
    const Digest before = game.digest();
    const std::uint32_t tick = game.state().tick;
    const Command fine = support::place(1, MinionKind::Melee, 10.0f, 10.0f);
    for (const Command& bad : {support::remove(0, 1), support::damage(0, 1, 100), support::remove(0, 2), support::damage(1, 7, 100),
                               support::remove(0, 0)}) {
        const std::array<Command, 2> commands{fine, bad};
        CHECK(game.step(commands) == StepResult::InvalidCommand);
        CHECK(game.digest() == before);
        CHECK(game.state().tick == tick);
    }
}

TEST_CASE("a removal or damage command with a field it does not use, or with no amount, is refused") {
    Game game = two_lone_casters();
    const Digest before = game.digest();
    Command removal_with_amount = support::remove(0, 1);
    removal_with_amount.amount = 5;
    Command removal_with_position = support::remove(0, 1);
    removal_with_position.pos.x = 1.0f;
    Command removal_with_negative_zero = support::remove(0, 1);
    removal_with_negative_zero.pos.y = -0.0f;
    Command removal_with_kind = support::remove(0, 1);
    removal_with_kind.kind = MinionKind::Siege;
    Command placement_with_serial = support::place(0, MinionKind::Melee, 0.0f, 0.0f);
    placement_with_serial.serial = 1;
    Command unknown_tag = support::remove(0, 1);
    unknown_tag.tag = static_cast<CommandTag>(4);
    for (const Command& bad : {removal_with_amount, removal_with_position, removal_with_negative_zero, removal_with_kind,
                               placement_with_serial, unknown_tag, support::damage(0, 1, 0), support::damage(0, 1, -5),
                               support::remove(2, 1)}) {
        CHECK(game.step(std::span(&bad, 1)) == StepResult::InvalidCommand);
        CHECK(game.digest() == before);
    }
}

TEST_CASE("a serial is never reused, so a stale reference to a reused slot is detectable") {
    Game game(support::rules_from(support::no_waves()));
    support::step_with(game, {support::place(0, MinionKind::Melee, -900.0f, 0.0f)});
    support::step_with(game, {support::remove(0, 1)});
    support::step_with(game, {support::place(0, MinionKind::Melee, -900.0f, 0.0f)});
    // The same slot, used for the second time, holds serial 2.
    CHECK(game.state().minions[0][0].alive == 1);
    CHECK(game.state().minions[0][0].serial == 2);
    const Command stale = support::remove(0, 1);
    CHECK(game.step(std::span(&stale, 1)) == StepResult::InvalidCommand);
}

TEST_CASE("two commands of one step that name the same minion are refused together, and nothing changes") {
    Game game = two_lone_casters();
    const Digest before = game.digest();
    const std::array<Command, 2> twice{support::remove(0, 1), support::damage(0, 1, 100)};
    CHECK(game.step(twice) == StepResult::InvalidCommand);
    CHECK(game.digest() == before);
    const std::array<Command, 2> two_minions{support::damage(0, 1, 100), support::damage(1, 1, 100)};
    CHECK(game.step(two_minions) == StepResult::Advanced);
}
