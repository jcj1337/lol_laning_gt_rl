#include "rift_rules.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "rift_items.hpp"
#include "ruleset_toml.hpp"

#define TOML_EXCEPTIONS 0
#define TOML_ENABLE_FORMATTERS 0
#include <toml++/toml.hpp>

namespace lanesim {
namespace {

using ValueArray = std::array<std::int32_t, RIFT_VALUE_COUNT>;

constexpr std::array<std::string_view, 4> PROVENANCE_CLASSES{"reference", "measured", "assumed", "simplification"};

bool ends_with_any(std::string_view key, std::initializer_list<std::string_view> endings) {
    return std::any_of(endings.begin(), endings.end(), [key](std::string_view e) { return key.ends_with(e); });
}

// What a value may be, by the kind of number its name says it is.
bool in_range(std::string_view key, std::int32_t value) {
    if (key.starts_with("game.") || ends_with_any(key, {".smite", ".pet", ".large"})) {
        return value == 0 || value == 1;
    }
    if (key.starts_with("gear.") || key.starts_with("build.")) {
        return value >= 0 && value <= 10'000'000;
    }
    if (ends_with_any(key, {"_period_ms", "_windup_ms", ".hp", "_hp", "radius", ".decay_ms", ".step_ms", "_full_ms"})) {
        return value >= 1 && value <= 100'000'000;
    }
    if (ends_with_any(key, {"_ms"})) {
        return value >= 0 && value <= MAX_DURATION_MS;
    }
    if (ends_with_any(key, {".min_level"})) {
        return value >= 1 && value <= CHAMPION_MAX_LEVEL;
    }
    return value >= 0 && value <= 100'000'000;
}

bool has_notes(const toml::table& table, const std::string& name, std::string& error) {
    const toml::value<std::string>* provenance = table["provenance"].as_string();
    const toml::value<std::string>* source = table["source"].as_string();
    if (provenance == nullptr || source == nullptr || source->get().empty() ||
        std::find(PROVENANCE_CLASSES.begin(), PROVENANCE_CLASSES.end(), provenance->get()) == PROVENANCE_CLASSES.end()) {
        error = "[" + name + "] needs a provenance and a source";
        return false;
    }
    return true;
}

// Reads every value by its name, and refuses a table without notes or with a name nobody reads.
bool read_values(const toml::table& root, ValueArray& out, std::string& error) {
    for (std::size_t i = 0; i < RIFT_VALUE_COUNT; ++i) {
        const std::string key(RIFT_KEYS[i]);
        // The last part of a list's key is a place in it.
        const std::size_t dot = key.rfind('.');
        const bool in_list = key[dot + 1] >= '0' && key[dot + 1] <= '9';
        const toml::node_view<const toml::node> node =
            in_list ? root.at_path(key.substr(0, dot))[static_cast<std::size_t>(std::stoi(key.substr(dot + 1)))] : root.at_path(key);
        const toml::value<std::int64_t>* value = node.as_integer();
        if (value == nullptr || value->get() < std::numeric_limits<std::int32_t>::min() || value->get() > std::numeric_limits<std::int32_t>::max()) {
            error = "'" + key + "' is missing or not a whole number of 32 bits";
            return false;
        }
        out[i] = static_cast<std::int32_t>(value->get());
    }
    std::size_t found = 0;
    for (const auto& [group_name, group_node] : root) {
        const std::string name(group_name.str());
        const toml::table* group = group_node.as_table();
        if (group == nullptr) {
            error = "'" + name + "' is not a table";
            return false;
        }
        const bool nested = !group->empty() && group->begin()->second.is_table();
        if (!nested && !has_notes(*group, name, error)) {
            return false;
        }
        for (const auto& [key, node] : *group) {
            const std::string inner = name + "." + std::string(key.str());
            if (const toml::table* entry = node.as_table(); entry != nullptr) {
                if (!has_notes(*entry, inner, error)) {
                    return false;
                }
                found += entry->size() - 2;
            } else if (const toml::array* list = node.as_array(); list != nullptr) {
                found += list->size();
            } else {
                found += node.is_integer() ? 1U : 0U;
            }
        }
    }
    if (found != RIFT_VALUE_COUNT) {
        error = "the rules hold " + std::to_string(found) + " numbers and the engine reads " + std::to_string(RIFT_VALUE_COUNT) +
                ". Run v2/tools/gen_rift_values.py after a change of the keys";
        return false;
    }
    return true;
}

std::string_view trimmed(std::string_view text) {
    const std::size_t first = text.find_first_not_of(" \t\r");
    return first == std::string_view::npos ? std::string_view{} : text.substr(first, text.find_last_not_of(" \t\r") - first + 1);
}

bool apply_overrides(std::string_view text, ValueArray& values, std::string& error) {
    while (!text.empty()) {
        const std::size_t end = std::min(text.find('\n'), text.size());
        const std::string_view line = trimmed(text.substr(0, end));
        text.remove_prefix(std::min(end + 1, text.size()));
        if (line.empty()) {
            continue;
        }
        const std::size_t equals = line.find('=');
        const std::string_view key = trimmed(line.substr(0, equals));
        const std::string_view number = equals == std::string_view::npos ? std::string_view{} : trimmed(line.substr(equals + 1));
        const auto place = std::find(RIFT_KEYS.begin(), RIFT_KEYS.end(), key);
        std::int32_t value = 0;
        const auto [stopped, code] = std::from_chars(number.data(), number.data() + number.size(), value);
        if (place == RIFT_KEYS.end() || number.empty() || code != std::errc{} || stopped != number.data() + number.size()) {
            error = "the override '" + std::string(line) + "' does not name a value of the rules and a whole number";
            return false;
        }
        values[static_cast<std::size_t>(place - RIFT_KEYS.begin())] = value;
    }
    return true;
}

bool read_point(const toml::node_view<const toml::node>& node, const std::string& name, Vec2& out, std::string& error) {
    const toml::value<std::int64_t>* x = node[0].as_integer();
    const toml::value<std::int64_t>* y = node[1].as_integer();
    if (x == nullptr || y == nullptr || x->get() < -10'000 || x->get() > 10'000 || y->get() < -10'000 || y->get() > 10'000) {
        error = "the map's '" + name + "' is not a pair of whole numbers";
        return false;
    }
    out = {static_cast<float>(x->get()), static_cast<float>(y->get())};
    return true;
}

bool read_places(std::string_view text, MapPlaces& out, std::string& error) {
    const toml::parse_result parsed = toml::parse(text);
    if (!parsed) {
        error = "the map is not valid TOML: " + std::string(parsed.error().description());
        return false;
    }
    const toml::table& root = parsed.table();
    const toml::node_view<const toml::node> structures = root["structures"];
    for (std::size_t slot = 0; slot < STRUCTURES; ++slot) {
        if (!read_point(structures[slot], "structures", out.structures[slot], error)) {
            return false;
        }
    }
    constexpr std::array<std::string_view, LANE_COUNT> PATHS{"path_top", "path_mid", "path_bot"};
    for (std::size_t lane = 0; lane < LANE_COUNT; ++lane) {
        const toml::array* path = root[PATHS[lane]].as_array();
        if (path == nullptr || path->size() < 2 || path->size() > MAX_PATH_POINTS) {
            error = "the map's paths need 2 to " + std::to_string(MAX_PATH_POINTS) + " points";
            return false;
        }
        out.path_points[lane] = path->size();
        for (std::size_t i = 0; i < path->size(); ++i) {
            if (!read_point(root[PATHS[lane]][i], std::string(PATHS[lane]), out.paths[lane][i], error)) {
                return false;
            }
        }
    }
    constexpr std::array<std::string_view, JUNGLE_CAMPS> CAMP_NAMES{"camp_blue", "camp_gromp", "camp_wolves", "camp_raptors", "camp_red", "camp_krugs"};
    for (std::size_t camp = 0; camp < JUNGLE_CAMPS; ++camp) {
        if (!read_point(root[CAMP_NAMES[camp]], std::string(CAMP_NAMES[camp]), out.camps[camp], error)) {
            return false;
        }
    }
    return read_point(root["fountain"], "fountain", out.fountain, error) && read_point(root["scuttle"], "scuttle", out.scuttle, error) &&
           read_point(root["pit"], "pit", out.pit, error);
}

}  // namespace

RiftRules::RiftRules(const Ruleset& base, const RiftValues& values, std::shared_ptr<const RiftMap> map, std::shared_ptr<const RiftSources> sources)
    : base_(base), values_(values), map_(std::move(map)), sources_(std::move(sources)), hash_{} {
    std::vector<std::byte> bytes;
    const auto add = [&bytes](std::span<const std::byte> part) { bytes.insert(bytes.end(), part.begin(), part.end()); };
    add(std::as_bytes(std::span(base_.hash())));
    add(std::as_bytes(std::span(&values_, 1)));
    add(std::as_bytes(std::span(map_->digest())));
    hash_ = hash_bytes(bytes);
}

std::optional<RiftRules> RiftRules::parse(const RiftSources& sources, std::string& error) {
    std::optional<Ruleset> base = parse_ruleset(sources.ruleset, error);
    if (!base) {
        return std::nullopt;
    }
    const toml::parse_result parsed = toml::parse(std::string_view(sources.rules));
    if (!parsed) {
        error = "the rules are not valid TOML, line " + std::to_string(parsed.error().source().begin.line) + ": " +
                std::string(parsed.error().description());
        return std::nullopt;
    }
    ValueArray numbers{};
    if (!read_values(parsed.table(), numbers, error) || !apply_overrides(sources.overrides, numbers, error)) {
        return std::nullopt;
    }
    for (std::size_t i = 0; i < RIFT_VALUE_COUNT; ++i) {
        if (!in_range(RIFT_KEYS[i], numbers[i])) {
            error = std::string(RIFT_KEYS[i]) + " = " + std::to_string(numbers[i]) + " is out of range";
            return std::nullopt;
        }
    }
    const auto values = std::bit_cast<RiftValues>(numbers);
    // What grows in a straight line is divided by the time that it takes.
    if (values.pit.baron_from_ms >= values.pit.baron_until_ms || values.dragon.elder_burn_from_ms >= values.dragon.elder_burn_until_ms) {
        error = "a value that grows between two times needs the second to be later";
        return std::nullopt;
    }
    if (const std::string_view reason = goods_error(base->values(), values); !reason.empty()) {
        error = std::string(reason);
        return std::nullopt;
    }
    MapPlaces places{};
    if (!read_places(sources.map, places, error)) {
        return std::nullopt;
    }
    std::shared_ptr<const RiftMap> map = RiftMap::build(places, sources.terrain, error);
    if (map == nullptr) {
        return std::nullopt;
    }
    return RiftRules(*base, values, std::move(map), std::make_shared<const RiftSources>(sources));
}

}  // namespace lanesim
