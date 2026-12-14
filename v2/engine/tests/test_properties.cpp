// Random rulesets and random command streams: the engine never crashes, never breaks an
// invariant, and reports a full lane as a failure without losing a minion.
#include <doctest/doctest.h>

#include "support.hpp"

using namespace lanesim;

namespace {

RulesetValues random_values(support::Rng& rng) {
    RulesetValues v = support::standard_rules().values();
    v.waves_first_spawn_ms = rng.between(0, 5000);
    v.waves_melee_count = rng.between(0, 12);
    v.waves_caster_count = rng.between(0, 12);
    v.waves_spacing_ms = rng.between(0, 400);
    // Longer than the largest wave takes to spawn, as the ruleset requires.
    const std::int32_t wave_ms = (v.waves_melee_count + v.waves_caster_count) * v.waves_spacing_ms;
    v.waves_interval_ms = wave_ms + rng.between(1000, 20'000);
    v.waves_late_interval_ms = wave_ms + rng.between(1000, 20'000);
    v.waves_late_interval_from_ms = rng.between(0, 120'000);
    v.waves_siege_every = rng.between(1, 5);
    v.waves_late_siege_every = rng.between(1, 5);
    v.waves_late_siege_from_ms = rng.between(0, 120'000);
    v.minion_move_speed = rng.between(50, 2000);
    return v;
}

}  // namespace

TEST_CASE("random spawn schedules and commands keep every invariant, and a full lane is reported") {
    support::Rng rng(2026);
    int games_that_filled_up = 0;
    int games_that_ran_through = 0;
    for (int trial = 0; trial < 60; ++trial) {
        Game game(support::rules_from(random_values(rng)));
        // Minions ever created and ever removed, counted from outside the engine.
        std::uint64_t removed = 0;
        for (int t = 0; t < 6000; ++t) {
            const std::size_t living_before = support::living_minions(game.state(), 0) + support::living_minions(game.state(), 1);
            const std::uint32_t issued_before = game.state().next_serial[0] + game.state().next_serial[1];
            std::vector<Command> commands;
            if (rng.between(0, 9) == 0) {
                commands.push_back(support::random_place(rng));
            }
            const StepResult result = game.step(commands);
            REQUIRE(state_error(game.state(), game.rules()) == "");

            const std::size_t living = support::living_minions(game.state(), 0) + support::living_minions(game.state(), 1);
            const std::uint32_t issued = game.state().next_serial[0] + game.state().next_serial[1] - issued_before;
            if (result == StepResult::Failed) {
                // The only way to fail here is a team with no free slot, and that team is full.
                REQUIRE(game.state().failure == Failure::MinionCapacity);
                const bool a_team_is_full = support::living_minions(game.state(), 0) == MINIONS_PER_TEAM ||
                                            support::living_minions(game.state(), 1) == MINIONS_PER_TEAM;
                REQUIRE(a_team_is_full);
                // Everything created before the failure is still there.
                REQUIRE(living == living_before + issued);
                break;
            }
            REQUIRE(result == StepResult::Advanced);
            removed += living_before + issued - living;
        }
        // No minion vanished: every serial ever issued is alive or was removed at the lane's end.
        const std::uint64_t ever = game.state().next_serial[0] - 1 + game.state().next_serial[1] - 1;
        const std::uint64_t living = support::living_minions(game.state(), 0) + support::living_minions(game.state(), 1);
        REQUIRE(ever == living + removed);
        (game.state().failure == Failure::None ? games_that_ran_through : games_that_filled_up) += 1;
    }
    // The random rulesets must exercise both outcomes, or this test proves less than it says.
    CHECK(games_that_filled_up >= 5);
    CHECK(games_that_ran_through >= 5);
}

TEST_CASE("placing a 49th minion fails the game instead of dropping the minion") {
    Game game(support::standard_rules());
    for (std::size_t i = 0; i < MINIONS_PER_TEAM; ++i) {
        const Command c = support::place(1, MinionKind::Melee, 0.0f, 0.0f);
        REQUIRE(game.step(std::span(&c, 1)) == StepResult::Advanced);
    }
    CHECK(support::living_minions(game.state(), 1) == MINIONS_PER_TEAM);
    const Command one_more = support::place(1, MinionKind::Melee, 0.0f, 0.0f);
    CHECK(game.step(std::span(&one_more, 1)) == StepResult::Failed);
    CHECK(game.state().failure == Failure::MinionCapacity);
    CHECK(support::living_minions(game.state(), 1) == MINIONS_PER_TEAM);
    CHECK(game.step() == StepResult::Failed);
}

TEST_CASE("the standard game never comes near capacity in 25 minutes") {
    Game game(support::standard_rules());
    std::size_t most = 0;
    for (int t = 0; t < 30 * 60 * 25; ++t) {
        REQUIRE(game.step() == StepResult::Advanced);
        most = std::max(most, support::living_minions(game.state(), 0));
    }
    CHECK(most > 10);
    CHECK(most <= MINIONS_PER_TEAM / 2);
}
