#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include <doctest/doctest.h>

#include "support.hpp"

using namespace lanesim;

namespace {

// A game in the middle of a fight: a minion winding up, a missile in the air, a wave
// mid-spawn, and a tower that is shooting.
Game busy_game() {
    Game game(support::standard_rules());
    support::Rng rng(11);
    const auto is_busy = [&game] {
        const State& s = game.state();
        bool winding_up = false;
        for (const Minion& m : s.minions[0]) {
            winding_up = winding_up || (m.alive == 1 && m.action == Action::WindingUp);
        }
        return winding_up && support::living_projectiles(s, 0) > 0 && s.spawner.wave_size > 0 &&
               s.towers[1][OUTER_TOWER].action == Action::WindingUp;
    };
    while (!is_busy()) {
        if (game.state().tick > 20'000) {
            throw std::runtime_error("the scripted scene never became busy");
        }
        std::vector<Command> commands = support::scene_commands(rng, game.state());
        // A siege minion at the enemy tower keeps the tower shooting.
        if (game.state().tick % 240 == 0) {
            commands.push_back(support::place(0, MinionKind::Siege, 1864.0f - 430.0f, -321.0f));
        }
        game.step(commands);
    }
    return game;
}

// Applies `damage` to a copy of the game's state and tries to restore the result. The copy
// lives on the heap: a test calls this dozens of times, and in an unoptimized build every
// call would otherwise add two states to the test's stack frame.
template <typename Damage>
std::string_view restore_damaged(Game& game, Damage damage) {
    const auto state = std::make_unique<State>(game.state());
    damage(*state);
    std::vector<std::byte> bytes(sizeof(State));
    std::memcpy(bytes.data(), state.get(), sizeof(State));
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

Minion& first_winding_up(State& state) {
    for (Minion& m : state.minions[0]) {
        if (m.alive == 1 && m.action == Action::WindingUp) {
            return m;
        }
    }
    throw std::runtime_error("no minion is winding up");
}

Minion& first_empty_slot(State& state) {
    for (Minion& m : state.minions[0]) {
        if (m.alive == 0) {
            return m;
        }
    }
    throw std::runtime_error("no empty minion slot");
}

Projectile& first_projectile(State& state) {
    for (Projectile& p : state.projectiles[0]) {
        if (p.alive == 1) {
            return p;
        }
    }
    throw std::runtime_error("no projectile");
}

// Any shot that no tower fired.
Projectile& first_minion_shot(State& state) {
    for (Projectile& p : state.projectiles[0]) {
        if (p.alive == 1 && p.source != ProjectileSource::Tower) {
            return p;
        }
    }
    throw std::runtime_error("no such projectile");
}

Projectile& first_empty_projectile_slot(State& state) {
    for (Projectile& p : state.projectiles[0]) {
        if (p.alive == 0) {
            return p;
        }
    }
    throw std::runtime_error("no empty projectile slot");
}

Tower& shooting_tower(State& state) { return state.towers[1][OUTER_TOWER]; }

constexpr std::uint32_t TOO_LATE = std::numeric_limits<std::uint32_t>::max();

}  // namespace

TEST_CASE("a snapshot taken in the middle of a fight restores and continues to the same digests") {
    Game original(support::standard_rules());
    support::Rng rng(3);
    std::vector<std::vector<Command>> script;
    Snapshot saved{};
    std::vector<Digest> digests;
    for (int t = 0; t < 6000; ++t) {
        if (t == 3333) {
            saved = original.snapshot();
            CHECK(support::living_projectiles(original.state(), 0) + support::living_projectiles(original.state(), 1) > 0);
        }
        script.push_back(support::scene_commands(rng, original.state()));
        REQUIRE(original.step(script.back()) == StepResult::Advanced);
        digests.push_back(original.digest());
    }

    Game restored(support::standard_rules());
    REQUIRE(restored.restore(saved).empty());
    for (std::size_t t = 3333; t < 6000; ++t) {
        REQUIRE(restored.step(script[t]) == StepResult::Advanced);
        REQUIRE(restored.digest() == digests[t]);
    }
}

TEST_CASE("a snapshot of every tick of a fight restores to an equal game") {
    Game game(support::standard_rules());
    Game other(support::standard_rules());
    support::run_until_tick(game, 1500);
    for (int t = 0; t < 1500; ++t) {
        support::run(game, 1);
        REQUIRE(other.restore(game.snapshot()).empty());
        REQUIRE(other.digest() == game.digest());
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

    SUBCASE("the header and the spawner") {
        CHECK(restore_damaged(game, [](State& s) { s.mechanics_version += 1; }) != "");
        CHECK(restore_damaged(game, [](State& s) { s.ruleset_hash[0] ^= 1; }) != "");
        CHECK(restore_damaged(game, [](State& s) { s.tick = MAX_TICK + 1; }) != "");
        CHECK(restore_damaged(game, [](State& s) { s.failure = static_cast<Failure>(FAILURE_COUNT); }) != "");
        CHECK(restore_damaged(game, [](State& s) { s.reserved[1] = 1; }) != "");
        CHECK(restore_damaged(game, [](State& s) { s.next_serial[1] = 0; }) != "");
        CHECK(restore_damaged(game, [](State& s) { s.spawner.wave_spawned = 9; }) != "");
        CHECK(restore_damaged(game, [](State& s) { s.spawner.wave_size = 8; }) != "");
        CHECK(restore_damaged(game, [](State& s) { s.spawner.wave_has_siege = 2; }) != "");
        CHECK(restore_damaged(game, [](State& s) { s.spawner.wave_melee = static_cast<std::uint8_t>(s.spawner.wave_size + 1); }) != "");
        CHECK(restore_damaged(game, [](State& s) { s.spawner.reserved[2] = 1; }) != "");
    }
    SUBCASE("a minion's place, identity and HP") {
        CHECK(restore_damaged(game, [nan](State& s) { first_living(s).pos.x = nan; }) != "");
        CHECK(restore_damaged(game, [inf](State& s) { first_living(s).pos.y = inf; }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_living(s).pos.y = 601.0f; }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_living(s).pos.x = -7633.0f; }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_living(s).alive = 2; }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_living(s).kind = static_cast<MinionKind>(3); }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_living(s).reserved[0] = 1; }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_living(s).serial = 0; }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_living(s).serial = s.next_serial[0]; }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_living(s).alive = 0; }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_empty_slot(s).pos.x = -0.0f; }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_empty_slot(s).hp = 1; }) != "");
        CHECK(restore_damaged(game, [](State& s) {
            Minion& a = first_living(s);
            a.alive = 0;
            const std::uint32_t serial = first_living(s).serial;
            a.alive = 1;
            a.serial = serial;
        }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_living(s).hp = 0; }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_living(s).hp = -5; }) != "");
        CHECK(restore_damaged(game, [](State& s) {
            Minion& m = first_living(s);
            m.hp = minion_stats(support::standard_rules().values(), m.kind, m.upgrades).max_hp + 1;
        }) != "");
    }
    SUBCASE("a minion's target and attack state") {
        // A windup that ends before one windup after time 0 could never have begun.
        CHECK(restore_damaged(game, [](State& s) {
            Minion& m = first_living(s);
            m.target = {.serial = 1, .kind = RefKind::Minion, .slot = 0, .reserved = 0};
            m.action = Action::WindingUp;
            m.windup_ends_at = 0;
        }) != "");
        CHECK(restore_damaged(game, [](State& s) {
            s.towers[0][OUTER_TOWER].target = {.serial = 1, .kind = RefKind::Minion, .slot = 0, .reserved = 0};
            s.towers[0][OUTER_TOWER].action = Action::WindingUp;
            s.towers[0][OUTER_TOWER].windup_ends_at = 1;
        }) != "");
        CHECK(restore_damaged(game, [](State& s) {
            s.projectiles[0][PROJECTILES_PER_TEAM - 1] = {.pos = {0.0f, 0.0f},
                                                           .target = {.serial = 1, .kind = RefKind::Minion, .slot = 0, .reserved = 0},
                                                           .attack_damage = 2'000'000'000,
                                                           .began_at = 0,
                                                           .alive = 1,
                                                           .source = ProjectileSource::Caster,
                                                           .tower_slot = 0,
                                                           .reserved = 0};
        }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_living(s).target.kind = static_cast<RefKind>(4); }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_living(s).target.reserved = 1; }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_living(s).target = {.serial = 0, .kind = RefKind::Minion, .slot = 0, .reserved = 0}; }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_living(s).target = {.serial = 1, .kind = RefKind::Minion, .slot = MINIONS_PER_TEAM, .reserved = 0}; }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_living(s).target = {.serial = 0, .kind = RefKind::Tower, .slot = TOWERS_PER_TEAM, .reserved = 0}; }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_living(s).target = {.serial = 5, .kind = RefKind::Tower, .slot = 0, .reserved = 0}; }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_living(s).target = {.serial = 5, .kind = RefKind::None, .slot = 0, .reserved = 0}; }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_living(s).action = static_cast<Action>(2); }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_living(s).engaged = 2; }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_living(s).attack_ready_at = TOO_LATE; }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_living(s).retarget_at = TOO_LATE; }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_living(s).dies_at = TOO_LATE; }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_winding_up(s).windup_ends_at = TOO_LATE; }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_winding_up(s).action = Action::Free; }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_winding_up(s).target = {}; }) != "");
    }
    SUBCASE("a tower") {
        CHECK(restore_damaged(game, [](State& s) { shooting_tower(s).alive = 2; }) != "");
        CHECK(restore_damaged(game, [](State& s) { shooting_tower(s).ramp = 4; }) != "");
        CHECK(restore_damaged(game, [](State& s) { shooting_tower(s).ramp = 1; }) != "");
        CHECK(restore_damaged(game, [](State& s) { shooting_tower(s).ramp_resets_at = 1; }) != "");
        CHECK(restore_damaged(game, [](State& s) { shooting_tower(s).hp = 0; }) != "");
        CHECK(restore_damaged(game, [](State& s) { shooting_tower(s).hp = 900'001; }) != "");
        CHECK(restore_damaged(game, [](State& s) { shooting_tower(s).alive = 0; }) != "");
        CHECK(restore_damaged(game, [](State& s) { s.towers[0][INNER_TOWER] = Tower{}; }) != "");
        CHECK(restore_damaged(game, [](State& s) { shooting_tower(s).target = {.serial = 0, .kind = RefKind::Tower, .slot = 0, .reserved = 0}; }) != "");
        CHECK(restore_damaged(game, [](State& s) { shooting_tower(s).target.slot = MINIONS_PER_TEAM; }) != "");
        CHECK(restore_damaged(game, [](State& s) { shooting_tower(s).action = static_cast<Action>(7); }) != "");
        CHECK(restore_damaged(game, [](State& s) { shooting_tower(s).action = Action::Free; }) != "");
        CHECK(restore_damaged(game, [](State& s) { shooting_tower(s).target = {}; }) != "");
        CHECK(restore_damaged(game, [](State& s) { shooting_tower(s).engaged = 2; }) != "");
        CHECK(restore_damaged(game, [](State& s) { shooting_tower(s).attack_ready_at = TOO_LATE; }) != "");
        // A fallen outer tower is a legal state.
        Game copy = game;
        CHECK(restore_damaged(copy, [](State& s) { s.towers[0][OUTER_TOWER] = Tower{}; }) == "");
        CHECK(copy.digest() != before);
    }
    SUBCASE("a projectile") {
        CHECK(restore_damaged(game, [](State& s) { first_projectile(s).alive = 2; }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_projectile(s).reserved = 1; }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_projectile(s).source = static_cast<ProjectileSource>(0); }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_projectile(s).source = static_cast<ProjectileSource>(5); }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_projectile(s).attack_damage = -1; }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_projectile(s).began_at = TOO_LATE; }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_minion_shot(s).tower_slot = 1; }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_projectile(s).target = {}; }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_projectile(s).target.reserved = 1; }) != "");
        CHECK(restore_damaged(game, [](State& s) {
            first_projectile(s).source = ProjectileSource::Tower;
            first_projectile(s).target = {.serial = 0, .kind = RefKind::Tower, .slot = 0, .reserved = 0};
        }) != "");
        CHECK(restore_damaged(game, [nan](State& s) { first_projectile(s).pos.y = nan; }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_projectile(s).pos.x = 9801.0f; }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_projectile(s).alive = 0; }) != "");
        CHECK(restore_damaged(game, [](State& s) { first_empty_projectile_slot(s).attack_damage = 1; }) != "");
    }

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
    Game game(support::rules_from(support::no_waves()));
    REQUIRE(restore_damaged(game, [](State& s) { s.tick = MAX_TICK - 2; }) == "");
    support::step_with(game, {support::place(0, MinionKind::Caster, -300.0f, 0.0f), support::place(1, MinionKind::Caster, 300.0f, 0.0f)});
    CHECK(game.step() == StepResult::Advanced);
    CHECK(game.step() == StepResult::Failed);
    CHECK(game.state().failure == Failure::TickLimit);
    CHECK(game.state().tick == MAX_TICK);
    CHECK(state_error(game.state(), game.rules()) == "");
    const Digest failed = game.digest();
    CHECK(game.step() == StepResult::Failed);
    CHECK(game.digest() == failed);
}
