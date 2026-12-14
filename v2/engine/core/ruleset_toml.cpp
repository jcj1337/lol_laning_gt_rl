#include "ruleset_toml.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>

// toml++ reports errors through return values with this setting, so the engine needs no
// exception handling and the same code runs in the browser build.
#define TOML_EXCEPTIONS 0
#define TOML_ENABLE_FORMATTERS 0
#include <toml++/toml.hpp>

namespace lanesim {
namespace {

constexpr std::array<std::string_view, 4> PROVENANCE_CLASSES{"reference", "measured", "assumed", "simplification"};

bool is_known_key(std::string_view key) {
    return std::any_of(RULESET_FIELDS.begin(), RULESET_FIELDS.end(),
                       [key](const RulesetField& field) { return field.key == key; });
}

// A file may not carry a value this engine does not read: it would look like a rule and do nothing.
bool has_only_known_keys(const toml::table& root, std::string& error) {
    for (const auto& [group_name, group_node] : root) {
        const toml::table* group = group_node.as_table();
        if (group == nullptr) {
            error = "'" + std::string(group_name.str()) + "' must be a table of values";
            return false;
        }
        for (const auto& [value_name, value_node] : *group) {
            const std::string key = std::string(group_name.str()) + "." + std::string(value_name.str());
            if (!is_known_key(key)) {
                error = "unknown value '" + key + "'";
                return false;
            }
        }
    }
    return true;
}

bool read_field(const toml::table& root, const RulesetField& field, RulesetValues& values, std::string& error) {
    const std::string key(field.key);
    const toml::table* entry = root.at_path(field.key).as_table();
    if (entry == nullptr) {
        error = "missing value '" + key + "'";
        return false;
    }
    const toml::value<std::int64_t>* value = (*entry)["value"].as_integer();
    const toml::value<std::string>* unit = (*entry)["unit"].as_string();
    const toml::value<std::string>* provenance = (*entry)["provenance"].as_string();
    const toml::value<std::string>* source = (*entry)["source"].as_string();
    if (value == nullptr) {
        error = "'" + key + "' needs an integer 'value'";
        return false;
    }
    if (unit == nullptr || unit->get().empty()) {
        error = "'" + key + "' needs a 'unit'";
        return false;
    }
    if (provenance == nullptr ||
        std::find(PROVENANCE_CLASSES.begin(), PROVENANCE_CLASSES.end(), provenance->get()) == PROVENANCE_CLASSES.end()) {
        error = "'" + key + "' needs a 'provenance' of reference, measured, assumed or simplification";
        return false;
    }
    if (source == nullptr || source->get().empty()) {
        error = "'" + key + "' needs a 'source'";
        return false;
    }
    if (entry->size() != 4) {
        error = "'" + key + "' may hold only value, unit, provenance and source";
        return false;
    }
    const std::int64_t wide = value->get();
    if (wide < std::numeric_limits<std::int32_t>::min() || wide > std::numeric_limits<std::int32_t>::max()) {
        error = "'" + key + "' does not fit in 32 bits";
        return false;
    }
    values.*field.member = static_cast<std::int32_t>(wide);
    return true;
}

}  // namespace

std::optional<Ruleset> parse_ruleset(std::string_view toml_text, std::string& error) {
    const toml::parse_result parsed = toml::parse(toml_text);
    if (!parsed) {
        error = "not valid TOML, line " + std::to_string(parsed.error().source().begin.line) + ": " +
                std::string(parsed.error().description());
        return std::nullopt;
    }
    const toml::table& root = parsed.table();
    if (!has_only_known_keys(root, error)) {
        return std::nullopt;
    }
    RulesetValues values{};
    for (const RulesetField& field : RULESET_FIELDS) {
        if (!read_field(root, field, values, error)) {
            return std::nullopt;
        }
    }
    return Ruleset::from_values(values, error);
}

}  // namespace lanesim
