// How minions walk: marching, approaching a target, standing during an attack, pushing
// apart, and the lane's walls.
#include <algorithm>
#include <array>
#include <utility>
#include <vector>

#include <doctest/doctest.h>

#include "support.hpp"

using namespace lanesim;

namespace {

constexpr MinionKind M = MinionKind::Melee;
constexpr MinionKind C = MinionKind::Caster;
constexpr MinionKind S = MinionKind::Siege;

Vec2 position_of(const Game& game, std::size_t team, std::uint32_t serial) { return support::minion(game.state(), team, serial)->pos; }

}  // namespace

TEST_CASE("a marching minion walks 350 units per second along the centre line, each team toward the other's base") {
    Game game(support::rules_from(support::no_waves()));
    support::step_with(game, {support::place(0, M, -3000.0f, 0.0f), support::place(1, C, 3000.0f, 0.0f)});
    CHECK(position_of(game, 0, 1).x == doctest::Approx(-3000.0 + 350.0 / 30.0));
    support::run(game, 29);
    CHECK(position_of(game, 0, 1).x == doctest::Approx(-2650.0).epsilon(1e-6));
    CHECK(position_of(game, 1, 1).x == doctest::Approx(2650.0).epsilon(1e-6));
    CHECK(position_of(game, 0, 1).y == 0.0f);
    CHECK(position_of(game, 1, 1).y == 0.0f);
}

TEST_CASE("a marching minion off the centre line heads for the line 600 units ahead, at the same speed") {
    Game game(support::rules_from(support::no_waves()));
    support::step_with(game, {support::place(0, M, -3000.0f, 300.0f)});
    // The heading is (600, -300), of length 670.82. One step of 11.667 is (10.435, -5.217).
    CHECK(position_of(game, 0, 1).x == doctest::Approx(-3000.0 + 10.435).epsilon(1e-6));
    CHECK(position_of(game, 0, 1).y == doctest::Approx(300.0 - 5.2175).epsilon(1e-5));
    Vec2 previous = position_of(game, 0, 1);
    for (int t = 0; t < 300; ++t) {
        support::run(game, 1);
        const Vec2 now = position_of(game, 0, 1);
        REQUIRE(support::distance(previous, now) == doctest::Approx(350.0 / 30.0).epsilon(1e-4));
        REQUIRE(now.y < previous.y);
        REQUIRE(now.y > 0.0f);
        previous = now;
    }
    CHECK(previous.y < 2.0f);
}

TEST_CASE("minions walk 25 units per second faster from 10:00, and again every five minutes, four times") {
    Game game(support::rules_from(support::no_waves()));
    const std::array<std::pair<std::uint32_t, double>, 8> expected{{
        {17'999, 350.0}, {18'000, 375.0}, {26'999, 375.0}, {27'000, 400.0}, {36'000, 425.0}, {45'000, 450.0}, {54'000, 450.0}, {90'000, 450.0},
    }};
    std::uint32_t previous = 0;
    for (const auto& [tick, speed] : expected) {
        support::run_until_tick(game, tick);
        const std::uint32_t serial = game.state().next_serial[0];
        const Command placed = support::place(0, M, 0.0f, 0.0f);
        // The minion of the previous measurement is in the way unless a tower has killed it since.
        if (support::minion(game.state(), 0, previous) == nullptr) {
            support::step_with(game, {placed});
        } else {
            support::step_with(game, {support::remove(0, previous), placed});
        }
        CAPTURE(tick);
        CHECK(position_of(game, 0, serial).x == doctest::Approx(speed / 30.0).epsilon(1e-6));
        previous = serial;
    }
}

TEST_CASE("two melee minions walk at each other and stop inside attack range, measured edge to edge") {
    Game game(support::rules_from(support::no_waves()));
    support::step_with(game, {support::place(0, M, -300.0f, 0.0f), support::place(1, M, 300.0f, 0.0f)});
    while (support::minion(game.state(), 0, 1)->action == Action::Free) {
        REQUIRE(game.state().tick < 100);
        support::run(game, 1);
    }
    const Vec2 a = position_of(game, 0, 1);
    const Vec2 b = position_of(game, 1, 1);
    // The reach is 110 + 48 + 48 = 206 between centres. Both took a last step of at most
    // 350 / 30, so they are no more than two steps inside it.
    CHECK(support::distance(a, b) <= 206.0f);
    CHECK(support::distance(a, b) > 206.0f - 2.0f * 350.0f / 30.0f - 1.0f);
    CHECK(a.x == -b.x);
    for (int t = 0; t < 100; ++t) {
        support::run(game, 1);
        REQUIRE(position_of(game, 0, 1).x == a.x);
        REQUIRE(position_of(game, 1, 1).x == b.x);
    }
}

TEST_CASE("a minion that walks alone to a standing target stops within half a unit inside its range") {
    Game game(support::rules_from(support::no_waves()));
    support::step_with(game, {support::place(0, M, -400.0f, 0.0f), support::place(1, S, 400.0f, 0.0f)});
    // The siege minion stops first, at its range of 300 + 65 + 48. The melee minion walks on
    // to its own: 110 + 48 + 65 = 223 between centres.
    while (support::minion(game.state(), 0, 1)->action == Action::Free) {
        REQUIRE(game.state().tick < 100);
        support::run(game, 1);
    }
    const float distance = support::distance(position_of(game, 0, 1), position_of(game, 1, 1));
    CHECK(distance <= 223.0f);
    CHECK(distance >= 222.49f);
}

TEST_CASE("a minion stands still through its windup even when the target walks out of range, and then follows") {
    Game game(support::rules_from(support::no_waves()));
    // The enemy marches toward the caster and comes into its range of 646, but not yet into
    // its own view of 500.
    support::step_with(game, {support::place(0, C, 0.0f, 0.0f), support::place(1, M, 640.0f, 0.0f)});
    REQUIRE(support::minion(game.state(), 0, 1)->action == Action::WindingUp);
    support::run_until_tick(game, 3);
    // An allied minion appears behind the enemy, which turns and walks away from the caster.
    const float enemy_x = position_of(game, 1, 1).x;
    support::step_with(game, {support::place(0, M, enemy_x + 400.0f, 0.0f)});
    bool target_left_range = false;
    while (game.state().tick < 15) {
        support::run(game, 1);
        REQUIRE(support::minion(game.state(), 0, 1)->action == Action::WindingUp);
        REQUIRE(position_of(game, 0, 1).x == 0.0f);
        target_left_range = target_left_range || position_of(game, 1, 1).x > 646.0f;
    }
    CHECK(target_left_range);
    // The windup of 0.47 s ends in the step from tick 15, and the missile leaves all the same.
    support::run(game, 1);
    CHECK(support::living_projectiles(game.state(), 0) == 1);
    support::run(game, 2);
    CHECK(position_of(game, 0, 1).x > 0.0f);
}

TEST_CASE("minions of one team placed on the same spot push apart within three seconds") {
    Game game(support::rules_from(support::no_waves()));
    support::step_with(game, {support::place(0, M, -3000.0f, 0.0f), support::place(0, M, -3000.0f, 0.0f), support::place(0, M, -3000.0f, 0.0f),
                              support::place(0, M, -3000.0f, 0.0f), support::place(0, M, -3000.0f, 0.0f), support::place(0, M, -3000.0f, 0.0f)});
    support::run(game, 90);
    // Two melee minions touch at 36 + 36. No pair may be left closer than half of that.
    float closest = 1e9f;
    for (std::uint32_t i = 1; i <= 6; ++i) {
        for (std::uint32_t j = i + 1; j <= 6; ++j) {
            closest = std::min(closest, support::distance(position_of(game, 0, i), position_of(game, 0, j)));
        }
    }
    CHECK(closest >= 36.0f);
    CHECK(state_error(game.state(), game.rules()) == "");
}

TEST_CASE("a minion that walks up behind a fighting ally gets around it and joins the fight") {
    Game game(support::rules_from(support::durable_minions()));
    // Two melee minions fight on the centre line. A third walks straight at the enemy from
    // behind its ally, whose spot is exactly where it would have to stand.
    support::step_with(game, {support::place(0, M, -103.0f, 0.0f), support::place(1, M, 103.0f, 0.0f)});
    support::step_with(game, {support::place(0, M, -380.0f, 0.0f)});
    std::uint32_t joined_at = 0;
    while (game.state().tick < 300 && joined_at == 0) {
        support::run(game, 1);
        if (support::minion(game.state(), 0, 2)->action == Action::WindingUp) {
            joined_at = game.state().tick;
        }
    }
    CHECK(joined_at > 0);
    CHECK(joined_at < 150);
    support::run(game, 150);
    CHECK(support::distance(position_of(game, 0, 1), position_of(game, 0, 2)) >= 36.0f);
    CHECK(support::distance(position_of(game, 0, 2), position_of(game, 1, 1)) <= 206.0f);
}

TEST_CASE("a minion that reaches the far end of the lane stays there, alive") {
    Game game(support::rules_from(support::no_waves()));
    support::step_with(game, {support::place(0, M, 7600.0f, 590.0f), support::place(1, C, -7600.0f, -590.0f)});
    support::run(game, 600);
    CHECK(position_of(game, 0, 1).x == 7632.0f);
    CHECK(position_of(game, 1, 1).x == -7632.0f);
    CHECK(support::minion(game.state(), 0, 1)->hp == 43'000);
    CHECK(state_error(game.state(), game.rules()) == "");
}

TEST_CASE("minions crowded into a corner of the lane stay inside it") {
    Game game(support::rules_from(support::no_waves()));
    for (int i = 0; i < 12; ++i) {
        support::step_with(game, {support::place(0, S, 7632.0f, 600.0f), support::place(1, S, -7632.0f, -600.0f)});
        REQUIRE(state_error(game.state(), game.rules()) == "");
    }
    for (int t = 0; t < 300; ++t) {
        support::run(game, 1);
        REQUIRE(state_error(game.state(), game.rules()) == "");
    }
    CHECK(support::living_minions(game.state(), 0) == 12);
}

TEST_CASE("two minions closer together than a float can square still push apart, and stay on the lane") {
    // A marching minion's y shrinks toward the centre line for ever, so a y of 1e-30 beside a y
    // of exactly 0 does occur. Its square is too small for a float and rounds to zero.
    for (const float y : {1e-30f, -1e-30f, 1e-44f}) {
        Game game(support::rules_from(support::no_waves()));
        support::step_with(game, {support::place(0, M, -3000.0f, 0.0f), support::place(0, M, -3000.0f, y)});
        CAPTURE(y);
        REQUIRE(state_error(game.state(), game.rules()) == "");
        support::run(game, 60);
        CHECK(state_error(game.state(), game.rules()) == "");
        CHECK(support::distance(position_of(game, 0, 1), position_of(game, 0, 2)) >= 36.0f);
    }
}
