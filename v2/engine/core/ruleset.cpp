#include "ruleset.hpp"

#include <algorithm>
#include <cstddef>
#include <span>

namespace lanesim {
namespace {

std::string canonical_text_of(const RulesetValues& values) {
    std::string text = "lanesim-ruleset\n";
    for (const RulesetField& field : RULESET_FIELDS) {
        text += field.key;
        text += '=';
        text += std::to_string(values.*field.member);
        text += '\n';
    }
    return text;
}

// The first rule that ties several values together and does not hold, or an empty text.
std::string_view cross_field_error(const RulesetValues& v) {
    if (!(v.lane_outer_tower_x < v.lane_inner_tower_x && v.lane_inner_tower_x < v.lane_minion_spawn_x &&
          v.lane_minion_spawn_x < v.lane_fountain_x)) {
        return "lane positions must be ordered: outer tower, inner tower, minion spawn, fountain";
    }
    const std::int32_t largest_wave = v.waves_melee_count + v.waves_caster_count + 1;
    if (largest_wave > static_cast<std::int32_t>(MINIONS_PER_TEAM)) {
        return "one wave is larger than a team's minion capacity";
    }
    // The spawner holds one wave at a time, so a wave must finish before the next begins.
    const std::int64_t wave_duration_ms = static_cast<std::int64_t>(largest_wave - 1) * v.waves_spacing_ms;
    if (wave_duration_ms >= std::min(v.waves_interval_ms, v.waves_late_interval_ms)) {
        return "a wave must finish spawning before the next wave starts";
    }
    return {};
}

}  // namespace

std::optional<Ruleset> Ruleset::from_values(const RulesetValues& values, std::string& error) {
    for (const RulesetField& field : RULESET_FIELDS) {
        const std::int32_t value = values.*field.member;
        if (value < field.min || value > field.max) {
            error = std::string(field.key) + " = " + std::to_string(value) + " is outside " + std::to_string(field.min) +
                    " to " + std::to_string(field.max);
            return std::nullopt;
        }
    }
    const std::string_view cross = cross_field_error(values);
    if (!cross.empty()) {
        error = cross;
        return std::nullopt;
    }
    const std::string text = canonical_text_of(values);
    return Ruleset(values, hash_bytes(std::as_bytes(std::span(text))));
}

std::string Ruleset::canonical_text() const { return canonical_text_of(values_); }

}  // namespace lanesim
