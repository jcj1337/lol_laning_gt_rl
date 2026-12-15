// Helpers shared by the tests.
#pragma once

#include <cmath>
#include <cstdint>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "command.hpp"
#include "game.hpp"
#include "ruleset_toml.hpp"
#include "scene.hpp"

namespace support {

// v2/data/ruleset.toml. Opened in binary mode: text mode on Windows would rewrite line endings.
inline std::string standard_ruleset_text() {
    std::ifstream file(LANESIM_RULESET_PATH, std::ios::binary);
    if (!file) {
        throw std::runtime_error("cannot open " LANESIM_RULESET_PATH);
    }
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

inline lanesim::Ruleset standard_rules() {
    std::string error;
    const auto rules = lanesim::parse_ruleset(standard_ruleset_text(), error);
    if (!rules) {
        throw std::runtime_error("the standard ruleset does not load: " + error);
    }
    return *rules;
}

inline lanesim::Ruleset rules_from(const lanesim::RulesetValues& values) {
    std::string error;
    const auto rules = lanesim::Ruleset::from_values(values, error);
    if (!rules) {
        throw std::runtime_error("test ruleset rejected: " + error);
    }
    return *rules;
}

// The standard values with wave spawning switched off: the first wave is due after the
// longest game a test plays. A scene then holds only the minions a test places.
inline lanesim::RulesetValues no_waves() {
    lanesim::RulesetValues v = standard_rules().values();
    v.waves_first_spawn_ms = lanesim::MAX_DURATION_MS;
    return v;
}

// no_waves() with no stat upgrades either, so a minion placed at any time has its base stats.
inline lanesim::RulesetValues no_waves_no_upgrades() {
    lanesim::RulesetValues v = no_waves();
    v.minion_upgrade_first_ms = lanesim::MAX_DURATION_MS;
    return v;
}

// Minions that never die in a test: a million hit points, one point of damage per hit and
// no bonus damage. Attack timing and movement are the standard ones.
inline lanesim::RulesetValues durable_minions() {
    lanesim::RulesetValues v = no_waves_no_upgrades();
    v.melee_hp = v.melee_hp_max = v.caster_hp = v.caster_hp_max = v.siege_hp = v.siege_hp_max = 100'000'000;
    v.melee_ad = v.caster_ad = v.siege_ad = 100;
    v.melee_minion_bonus_share = v.caster_minion_bonus_share = v.siege_minion_bonus_share = 0;
    return v;
}

inline std::size_t living_minions(const lanesim::State& state, std::size_t team) {
    std::size_t count = 0;
    for (const lanesim::Minion& m : state.minions[team]) {
        count += m.alive;
    }
    return count;
}

inline std::size_t living_projectiles(const lanesim::State& state, std::size_t team) {
    std::size_t count = 0;
    for (const lanesim::Projectile& p : state.projectiles[team]) {
        count += p.alive;
    }
    return count;
}

// The living minion of `team` with this serial, or nullptr.
inline const lanesim::Minion* minion(const lanesim::State& state, std::size_t team, std::uint32_t serial) {
    for (const lanesim::Minion& m : state.minions[team]) {
        if (m.alive == 1 && m.serial == serial) {
            return &m;
        }
    }
    return nullptr;
}

// One step with these commands. A test that builds a scene needs every command to be taken.
inline void step_with(lanesim::Game& game, std::initializer_list<lanesim::Command> commands) {
    if (game.step(std::span<const lanesim::Command>(commands.begin(), commands.size())) != lanesim::StepResult::Advanced) {
        throw std::runtime_error("a step of a test's scene was refused or failed");
    }
}

inline void run(lanesim::Game& game, int ticks) {
    for (int t = 0; t < ticks; ++t) {
        if (game.step() != lanesim::StepResult::Advanced) {
            throw std::runtime_error("the game failed while a test was running it");
        }
    }
}

inline void run_until_tick(lanesim::Game& game, std::uint32_t tick) {
    while (game.state().tick < tick) {
        run(game, 1);
    }
}

inline float distance(lanesim::Vec2 a, lanesim::Vec2 b) {
    const float dx = a.x - b.x;
    const float dy = a.y - b.y;
    return std::sqrt(dx * dx + dy * dy);
}

}  // namespace support
