// Helpers shared by the tests.
#pragma once

#include <cstdint>
#include <fstream>
#include <iterator>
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

inline std::size_t living_minions(const lanesim::State& state, std::size_t team) {
    std::size_t count = 0;
    for (const lanesim::Minion& m : state.minions[team]) {
        count += m.alive;
    }
    return count;
}

}  // namespace support
