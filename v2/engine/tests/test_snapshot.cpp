#include <cstring>
#include <limits>

#include <doctest/doctest.h>

#include "support.hpp"

using namespace lanesim;

namespace {

// A game some way in, with waves on the lane and one mid-spawn.
Game busy_game() {
    Game game(support::standard_rules());
    support::Rng rng(11);
    for (int t = 0; t < 2730; ++t) {
        game.step(support::scene_commands(rng));
    }
    return game;
}

// Applies `damage` to a copy of the game's state and tries to restore the result.
template <typename Damage>
std::string_view restore_damaged(Game& game, Damage damage) {
    State state = game.state();
    damage(state);
    Snapshot bytes{};
    std::memcpy(bytes.data(), &state, sizeof state);
    return game.restore(bytes);
}

Minion& first_living(State& state) {
    for (Minion& m : state.minions[0]) {
        if (m.alive == 1) {
            return m;
        }
    }
    throw std::runtime_error("no living minion");
}

}  // namespace

TEST_CASE("a restored snapshot continues to the same digests") {
    Game original(support::standard_rules());
    support::Rng rng(3);
    std::vector<std::vector<Command>> script;
    for (int t = 0; t < 5000; ++t) {
        script.push_back(support::scene_commands(rng));
    }
    Snapshot saved{};
    std::vector<Digest> digests;
    for (int t = 0; t < 5000; ++t) {
        if (t == 2222) {
            saved = original.snapshot();
        }
        original.step(script[static_cast<std::size_t>(t)]);
        digests.push_back(original.digest());
    }

    Game restored(support::standard_rules());
    REQUIRE(restored.restore(saved).empty());
    for (int t = 2222; t < 5000; ++t) {
        restored.step(script[static_cast<std::size_t>(t)]);
        REQUIRE(restored.digest() == digests[static_cast<std::size_t>(t)]);
    }
}

TEST_CASE("the state passes its own checks after every tick") {
    Game game(support::standard_rules());
    support::Rng rng(5);
    for (int t = 0; t < 8000; ++t) {
        REQUIRE(game.step(support::scene_commands(rng)) == StepResult::Advanced);
        REQUIRE(state_error(game.state(), game.rules()) == "");
    }
}

TEST_CASE("restore refuses a snapshot of the wrong size") {
    Game game = busy_game();
    const Snapshot bytes = game.snapshot();
    CHECK(game.restore(std::span(bytes).first(bytes.size() - 1)) != "");
    CHECK(game.restore(std::span<const std::byte>{}) != "");
}

TEST_CASE("restore refuses every kind of damaged state and leaves the game unchanged") {
    Game game = busy_game();
    const Digest before = game.digest();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();

    CHECK(restore_damaged(game, [](State& s) { s.mechanics_version += 1; }) != "");
    CHECK(restore_damaged(game, [](State& s) { s.ruleset_hash[0] ^= 1; }) != "");
    CHECK(restore_damaged(game, [](State& s) { s.tick = MAX_TICK + 1; }) != "");
    CHECK(restore_damaged(game, [](State& s) { s.failure = static_cast<Failure>(9); }) != "");
    CHECK(restore_damaged(game, [](State& s) { s.reserved[1] = 1; }) != "");
    CHECK(restore_damaged(game, [](State& s) { s.next_serial[1] = 0; }) != "");
    CHECK(restore_damaged(game, [](State& s) { s.spawner.wave_spawned = 9; }) != "");
    CHECK(restore_damaged(game, [](State& s) { s.spawner.wave_has_siege = 2; }) != "");
    CHECK(restore_damaged(game, [](State& s) { s.spawner.reserved = 1; }) != "");
    CHECK(restore_damaged(game, [nan](State& s) { first_living(s).pos.x = nan; }) != "");
    CHECK(restore_damaged(game, [inf](State& s) { first_living(s).pos.y = inf; }) != "");
    CHECK(restore_damaged(game, [](State& s) { first_living(s).pos.y = 601.0f; }) != "");
    CHECK(restore_damaged(game, [](State& s) { first_living(s).pos.x = -8401.0f; }) != "");
    CHECK(restore_damaged(game, [](State& s) { first_living(s).alive = 2; }) != "");
    CHECK(restore_damaged(game, [](State& s) { first_living(s).kind = static_cast<MinionKind>(3); }) != "");
    CHECK(restore_damaged(game, [](State& s) { first_living(s).reserved = 1; }) != "");
    CHECK(restore_damaged(game, [](State& s) { first_living(s).serial = 0; }) != "");
    CHECK(restore_damaged(game, [](State& s) { first_living(s).serial = s.next_serial[0]; }) != "");
    CHECK(restore_damaged(game, [](State& s) { first_living(s).alive = 0; }) != "");
    CHECK(restore_damaged(game, [](State& s) {
        Minion& a = first_living(s);
        a.alive = 0;
        const std::uint32_t serial = first_living(s).serial;
        a.alive = 1;
        a.serial = serial;
    }) != "");

    CHECK(game.digest() == before);
    CHECK(restore_damaged(game, [](State&) {}) == "");
}

TEST_CASE("a team that has used every serial fails the game on its next spawn") {
    Game game(support::standard_rules());
    REQUIRE(restore_damaged(game, [](State& s) { s.next_serial[0] = std::numeric_limits<std::uint32_t>::max(); }) == "");
    const Command c = support::place(0, MinionKind::Melee, 0.0f, 0.0f);
    CHECK(game.step(std::span(&c, 1)) == StepResult::Failed);
    CHECK(game.state().failure == Failure::SerialExhausted);
    CHECK(support::living_minions(game.state(), 0) == 0);
}

TEST_CASE("a game stops with a tick-limit failure, and a failed game stays where it is") {
    Game game(support::standard_rules());
    REQUIRE(restore_damaged(game, [](State& s) { s.tick = MAX_TICK - 2; }) == "");
    CHECK(game.step() == StepResult::Advanced);
    CHECK(game.step() == StepResult::Advanced);
    CHECK(game.step() == StepResult::Failed);
    CHECK(game.state().failure == Failure::TickLimit);
    CHECK(game.state().tick == MAX_TICK);
    const Digest failed = game.digest();
    CHECK(game.step() == StepResult::Failed);
    CHECK(game.digest() == failed);
}
