// Whom a minion chooses to attack. A target is chosen before anything moves, so most checks
// read the state right after the step that placed the minions.
#include <array>
#include <cstring>
#include <utility>

#include <doctest/doctest.h>

#include "support.hpp"

using namespace lanesim;

namespace {

constexpr MinionKind M = MinionKind::Melee;
constexpr MinionKind C = MinionKind::Caster;
constexpr MinionKind S = MinionKind::Siege;

// Minions that hardly move (one unit per second), so that a scene keeps its distances.
RulesetValues slow_minions() {
    RulesetValues v = support::no_waves();
    v.minion_move_speed = 1;
    return v;
}

EntityRef target_of(const Game& game, std::size_t team, std::uint32_t serial) { return support::minion(game.state(), team, serial)->target; }

}  // namespace

TEST_CASE("a minion acquires an enemy minion inside its acquisition range, centre to centre, and not beyond") {
    const std::array<std::pair<MinionKind, float>, 3> ranges{{{M, 500.0f}, {C, 700.0f}, {S, 500.0f}}};
    for (const auto& [kind, range] : ranges) {
        CAPTURE(static_cast<int>(kind));
        Game inside(support::rules_from(support::no_waves()));
        support::step_with(inside, {support::place(0, kind, 0.0f, 0.0f), support::place(1, M, range, 0.0f)});
        CHECK(target_of(inside, 0, 1).kind == RefKind::Minion);
        CHECK(target_of(inside, 0, 1).serial == 1);

        Game outside(support::rules_from(support::no_waves()));
        support::step_with(outside, {support::place(0, kind, 0.0f, 0.0f), support::place(1, M, range + 0.5f, 0.0f)});
        CHECK(target_of(outside, 0, 1).kind == RefKind::None);
    }
}

TEST_CASE("a minion acquires a tower when the tower's edge is inside its acquisition range") {
    // Team 1's outer tower is at (1864, -321) with radius 88: 500 + 88 for a melee minion.
    Game inside(support::rules_from(support::no_waves()));
    support::step_with(inside, {support::place(0, M, 1864.0f - 588.0f, -321.0f)});
    CHECK(target_of(inside, 0, 1).kind == RefKind::Tower);
    CHECK(target_of(inside, 0, 1).slot == OUTER_TOWER);

    Game outside(support::rules_from(support::no_waves()));
    support::step_with(outside, {support::place(0, M, 1864.0f - 588.5f, -321.0f)});
    CHECK(target_of(outside, 0, 1).kind == RefKind::None);
}

TEST_CASE("a minion with nothing better to do attacks the closest enemy minion") {
    Game game(support::rules_from(support::no_waves()));
    support::step_with(game, {support::place(1, M, 300.0f, 0.0f), support::place(1, M, 200.0f, 100.0f), support::place(0, C, 0.0f, 0.0f)});
    CHECK(target_of(game, 0, 1).serial == 2);
}

TEST_CASE("of two equally close enemies a minion takes the one that spawned first, whichever slot it is in") {
    Game in_order(support::rules_from(support::no_waves()));
    support::step_with(in_order, {support::place(1, M, 300.0f, 100.0f), support::place(1, M, 300.0f, -100.0f), support::place(0, C, 0.0f, 0.0f)});
    CHECK(target_of(in_order, 0, 1).serial == 1);

    // Here the later minion fills the lower slot, which an earlier minion left empty.
    Game game(support::rules_from(support::no_waves()));
    support::step_with(game, {support::place(1, M, 3000.0f, 0.0f), support::place(1, M, 300.0f, 100.0f)});
    support::step_with(game, {support::remove(1, 1)});
    const Vec2 first = support::minion(game.state(), 1, 2)->pos;
    support::step_with(game, {support::place(1, M, first.x, -first.y), support::place(0, C, first.x - 300.0f, 0.0f)});
    REQUIRE(game.state().minions[1][0].serial == 3);
    REQUIRE(game.state().minions[1][1].serial == 2);
    CHECK(target_of(game, 0, 1).serial == 2);
}

TEST_CASE("a minion prefers an enemy that is attacking an allied minion over a closer enemy that is not") {
    Game game(support::rules_from(support::no_waves()));
    // An allied melee minion and an enemy one begin to fight each other.
    support::step_with(game, {support::place(0, M, 0.0f, 300.0f), support::place(1, M, 150.0f, 300.0f)});
    // The caster is 652 from that enemy and 600 from a second enemy that has nobody in its range.
    support::step_with(game, {support::place(0, C, -200.0f, -250.0f), support::place(1, M, -800.0f, -250.0f)});
    CHECK(target_of(game, 0, 2).serial == 1);

    Game nobody_fights(support::rules_from(support::no_waves()));
    support::step_with(nobody_fights, {support::place(1, M, 150.0f, 300.0f)});
    support::step_with(nobody_fights, {support::place(0, C, -200.0f, -250.0f), support::place(1, M, -800.0f, -250.0f)});
    CHECK(target_of(nobody_fights, 0, 1).serial == 2);
}

TEST_CASE("a minion switches to a higher-priority target only when its retarget time comes, 3 s after it chose") {
    Game game(support::rules_from(slow_minions()));
    // The caster attacks an enemy 600 away that cannot see it. An allied melee minion waits apart.
    support::step_with(game, {support::place(0, C, 0.0f, -250.0f), support::place(1, M, 600.0f, -250.0f), support::place(0, M, 0.0f, 300.0f)});
    REQUIRE(target_of(game, 0, 1).serial == 1);
    support::run_until_tick(game, 10);
    // A second enemy begins to attack the ally, 570 from the caster.
    support::step_with(game, {support::place(1, M, 150.0f, 300.0f)});
    // The caster chose in the step from tick 0 and looks again in the step from tick 90.
    while (game.state().tick < 90) {
        support::run(game, 1);
        REQUIRE(target_of(game, 0, 1).serial == 1);
    }
    support::run(game, 1);
    CHECK(target_of(game, 0, 1).serial == 2);
}

TEST_CASE("a minion does not switch targets in the middle of a windup") {
    RulesetValues v = slow_minions();
    v.minion_retarget_interval_ms = 1700;
    Game game(support::rules_from(v));
    support::step_with(game, {support::place(0, C, 0.0f, -250.0f), support::place(1, M, 600.0f, -250.0f), support::place(0, M, 0.0f, 300.0f)});
    support::run_until_tick(game, 10);
    support::step_with(game, {support::place(1, M, 150.0f, 300.0f)});
    // The retarget time is tick 51. The caster's second attack began at 44.97 ticks and its
    // missile leaves in the step from tick 60, so the first step that finds the caster free
    // is the one from tick 61.
    while (game.state().tick < 61) {
        support::run(game, 1);
        REQUIRE(target_of(game, 0, 1).serial == 1);
    }
    CHECK(support::minion(game.state(), 0, 1)->action == Action::Free);
    support::run(game, 1);
    CHECK(target_of(game, 0, 1).serial == 2);
}

TEST_CASE("a minion does not switch to a closer enemy of the same priority") {
    Game game(support::rules_from(slow_minions()));
    support::step_with(game, {support::place(0, C, 0.0f, 0.0f), support::place(1, M, 640.0f, 0.0f)});
    support::run_until_tick(game, 5);
    support::step_with(game, {support::place(1, M, 0.0f, 550.0f)});
    while (game.state().tick < 200) {
        support::run(game, 1);
        REQUIRE(target_of(game, 0, 1).serial == 1);
    }
}

TEST_CASE("a minion prefers a tower that is attacking an allied minion over an enemy minion, and an enemy minion over an idle tower") {
    Game game(support::rules_from(support::no_waves()));
    // The ally stands in the tower's range, and the tower begins to attack it.
    support::step_with(game, {support::place(0, M, 1864.0f - 230.0f, -321.0f)});
    REQUIRE(game.state().towers[1][OUTER_TOWER].target.serial == 1);
    // The caster has the tower 700 away and an enemy minion 650 away that cannot see it.
    support::step_with(game, {support::place(0, C, 1864.0f - 700.0f, -321.0f), support::place(1, M, 1864.0f - 1350.0f, -321.0f)});
    CHECK(target_of(game, 0, 2).kind == RefKind::Tower);
    CHECK(target_of(game, 0, 2).slot == OUTER_TOWER);

    Game idle_tower(support::rules_from(support::no_waves()));
    support::step_with(idle_tower, {support::place(0, C, 1864.0f - 700.0f, -321.0f), support::place(1, M, 1864.0f - 1350.0f, -321.0f)});
    CHECK(target_of(idle_tower, 0, 1).kind == RefKind::Minion);
    CHECK(target_of(idle_tower, 0, 1).serial == 1);
}

TEST_CASE("a minion whose target is gone takes a new one in the same step") {
    Game game(support::rules_from(support::no_waves()));
    support::step_with(game, {support::place(0, C, 0.0f, 0.0f), support::place(1, M, 200.0f, 0.0f), support::place(1, M, 400.0f, 0.0f)});
    REQUIRE(target_of(game, 0, 1).serial == 1);
    support::step_with(game, {support::remove(1, 1)});
    CHECK(target_of(game, 0, 1).serial == 2);
}

TEST_CASE("a minion keeps its target however far away the target is") {
    // Audit A1: "no leash" (decision D-66) had no test. The target is moved by editing a
    // snapshot, because no rule of the game carries a minion that far from its attacker.
    Game game(support::rules_from(slow_minions()));
    support::step_with(game, {support::place(0, C, 0.0f, 0.0f), support::place(1, M, 600.0f, 0.0f)});
    REQUIRE(target_of(game, 0, 1).serial == 1);
    State moved = game.state();
    moved.minions[1][0].pos = {3000.0f, 0.0f};
    Snapshot bytes;
    std::memcpy(bytes.data(), &moved, sizeof(State));
    REQUIRE(game.restore(bytes).empty());
    support::run(game, 200);  // past two retarget times
    CHECK(target_of(game, 0, 1).kind == RefKind::Minion);
    CHECK(target_of(game, 0, 1).serial == 1);
}
