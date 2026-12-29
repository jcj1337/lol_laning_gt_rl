// Helpers shared by the tests.
#pragma once

#include <array>
#include <bit>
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

// The same values with the Orb never learned: its first rank comes after the last level.
inline lanesim::RulesetValues without_orb(lanesim::RulesetValues v) {
    v.orb_rank_1_level = v.orb_rank_2_level = v.orb_rank_3_level = v.orb_rank_4_level = v.orb_rank_5_level = lanesim::CHAMPION_MAX_LEVEL + 1;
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

// A coordinate can be +0 or -0, which are equal as values and differ as bytes. Adding zero
// turns both into +0, so that states can then be compared byte for byte, which covers every field.
inline lanesim::State with_plain_zeros(const lanesim::State& state) {
    using namespace lanesim;
    State out = state;
    for (auto& slots : out.minions) {
        for (Minion& m : slots) {
            m.pos = {m.pos.x + 0.0f, m.pos.y + 0.0f};
        }
    }
    for (auto& slots : out.projectiles) {
        for (Projectile& p : slots) {
            p.pos = {p.pos.x + 0.0f, p.pos.y + 0.0f};
        }
    }
    for (Champion& c : out.champions) {
        c.pos = {c.pos.x + 0.0f, c.pos.y + 0.0f};
        c.destination = {c.destination.x + 0.0f, c.destination.y + 0.0f};
    }
    for (Area& area : out.areas) {
        area.pos = {area.pos.x + 0.0f, area.pos.y + 0.0f};
    }
    return out;
}

template <typename T>
inline bool same_bytes(const T& a, const T& b) {
    using Bytes = std::array<std::uint8_t, sizeof(T)>;
    return std::bit_cast<Bytes>(a) == std::bit_cast<Bytes>(b);
}

// Where two states first differ by value, or an empty text.
inline std::string difference(const lanesim::State& first, const lanesim::State& second) {
    using namespace lanesim;
    const State a = with_plain_zeros(first);
    const State b = with_plain_zeros(second);
    if (same_bytes(a, b)) {
        return {};
    }
    for (std::size_t team = 0; team < TEAMS; ++team) {
        if (!same_bytes(a.champions[team], b.champions[team])) {
            return "the champion of team " + std::to_string(team);
        }
        if (!same_bytes(a.areas[team], b.areas[team])) {
            return "the marked area of team " + std::to_string(team);
        }
        for (std::size_t i = 0; i < MINIONS_PER_TEAM; ++i) {
            if (!same_bytes(a.minions[team][i], b.minions[team][i])) {
                return "minion slot " + std::to_string(i) + " of team " + std::to_string(team);
            }
        }
        for (std::size_t i = 0; i < PROJECTILES_PER_TEAM; ++i) {
            if (!same_bytes(a.projectiles[team][i], b.projectiles[team][i])) {
                return "projectile slot " + std::to_string(i) + " of team " + std::to_string(team);
            }
        }
        for (std::size_t i = 0; i < TOWERS_PER_TEAM; ++i) {
            if (!same_bytes(a.towers[team][i], b.towers[team][i])) {
                return "tower " + std::to_string(i) + " of team " + std::to_string(team);
            }
        }
    }
    return "the tick, the failure, the serial counters or the spawner";
}

inline float distance(lanesim::Vec2 a, lanesim::Vec2 b) {
    const float dx = a.x - b.x;
    const float dy = a.y - b.y;
    return std::sqrt(dx * dx + dy * dy);
}

}  // namespace support
