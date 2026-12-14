// The ruleset: every constant of the game, as validated values with a hash.
//
// RulesetValues is the plain list of numbers. RULESET_FIELDS names each one once, with its
// allowed range. The TOML reader, the range check and the hash all walk that one table, so
// a new constant is added in two places only: a member here and a row in the table.
//
// Ruleset is a RulesetValues that passed every check. A Game accepts only a Ruleset, so the
// tick never has to ask whether a value makes sense.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "digest.hpp"
#include "types.hpp"

namespace lanesim {

struct RulesetValues {
    // Lane geometry, in world units. The lane runs along x with its midpoint at x = 0.
    std::int32_t lane_half_width;
    std::int32_t lane_outer_tower_x;
    std::int32_t lane_inner_tower_x;
    std::int32_t lane_minion_spawn_x;
    std::int32_t lane_fountain_x;

    // Wave schedule. Times are in milliseconds of game time.
    std::int32_t waves_first_spawn_ms;
    std::int32_t waves_interval_ms;
    std::int32_t waves_late_interval_ms;
    std::int32_t waves_late_interval_from_ms;
    std::int32_t waves_spacing_ms;
    std::int32_t waves_melee_count;
    std::int32_t waves_caster_count;
    std::int32_t waves_siege_every;
    std::int32_t waves_late_siege_every;
    std::int32_t waves_late_siege_from_ms;

    // Minions.
    std::int32_t minion_move_speed;  // world units per second
    std::int32_t minion_melee_radius;
    std::int32_t minion_caster_radius;
    std::int32_t minion_siege_radius;
};

struct RulesetField {
    std::string_view key;                  // the TOML table that holds the value, such as "lane.half_width"
    std::int32_t RulesetValues::* member;  // which member of RulesetValues it fills
    std::int32_t min;
    std::int32_t max;
};

inline constexpr std::int32_t MAX_DURATION_MS = 3'600'000;

// The latest time a timer can hold is the last tick plus one longest duration. It must fit in 32 bits.
static_assert(std::uint64_t{MAX_TICK} * SUBTICKS_PER_TICK + std::uint64_t{MAX_DURATION_MS} * SUBTICKS_PER_MS < (std::uint64_t{1} << 32));

inline constexpr std::array<RulesetField, 19> RULESET_FIELDS{{
    {"lane.half_width", &RulesetValues::lane_half_width, 1, 100'000},
    {"lane.outer_tower_x", &RulesetValues::lane_outer_tower_x, 1, 1'000'000},
    {"lane.inner_tower_x", &RulesetValues::lane_inner_tower_x, 1, 1'000'000},
    {"lane.minion_spawn_x", &RulesetValues::lane_minion_spawn_x, 1, 1'000'000},
    {"lane.fountain_x", &RulesetValues::lane_fountain_x, 1, 1'000'000},
    {"waves.first_spawn_ms", &RulesetValues::waves_first_spawn_ms, 0, MAX_DURATION_MS},
    {"waves.interval_ms", &RulesetValues::waves_interval_ms, 1000, MAX_DURATION_MS},
    {"waves.late_interval_ms", &RulesetValues::waves_late_interval_ms, 1000, MAX_DURATION_MS},
    {"waves.late_interval_from_ms", &RulesetValues::waves_late_interval_from_ms, 0, MAX_DURATION_MS},
    {"waves.spacing_ms", &RulesetValues::waves_spacing_ms, 0, MAX_DURATION_MS},
    {"waves.melee_count", &RulesetValues::waves_melee_count, 0, 16},
    {"waves.caster_count", &RulesetValues::waves_caster_count, 0, 16},
    {"waves.siege_every", &RulesetValues::waves_siege_every, 1, 1'000'000},
    {"waves.late_siege_every", &RulesetValues::waves_late_siege_every, 1, 1'000'000},
    {"waves.late_siege_from_ms", &RulesetValues::waves_late_siege_from_ms, 0, MAX_DURATION_MS},
    {"minion.move_speed", &RulesetValues::minion_move_speed, 1, 5000},
    {"minion.melee_radius", &RulesetValues::minion_melee_radius, 1, 500},
    {"minion.caster_radius", &RulesetValues::minion_caster_radius, 1, 500},
    {"minion.siege_radius", &RulesetValues::minion_siege_radius, 1, 500},
}};

class Ruleset {
public:
    // Checks every range in RULESET_FIELDS and the rules that tie values together.
    // Returns nothing and writes the reason into `error` when a check fails.
    static std::optional<Ruleset> from_values(const RulesetValues& values, std::string& error);

    const RulesetValues& values() const { return values_; }

    // BLAKE3 of canonical_text(). It depends on the values only, never on how the TOML file
    // was written, so line endings, comments and source notes cannot change it.
    const Digest& hash() const { return hash_; }

    // One "key=value" line per field, in table order.
    std::string canonical_text() const;

private:
    Ruleset(const RulesetValues& values, const Digest& hash) : values_(values), hash_(hash) {}

    RulesetValues values_;
    Digest hash_;
};

}  // namespace lanesim
