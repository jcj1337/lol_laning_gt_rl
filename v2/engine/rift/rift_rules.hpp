// The full map's rules: the lane's ruleset, the values of v2/data/rift/rules.toml, and the map.
#pragma once

#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include "digest.hpp"
#include "rift_map.hpp"
#include "rift_values.hpp"
#include "ruleset.hpp"

namespace lanesim {

// The texts that define a full-map game. A replay carries all five.
struct RiftSources {
    std::string ruleset;  // v2/data/ruleset.toml
    std::string rules;    // v2/data/rift/rules.toml
    std::string map;      // v2/data/rift/map.toml
    std::string terrain;  // v2/data/rift/terrain.txt
    // Lines of the form "group.key = number" that replace values of `rules`. A scenario switches
    // parts of the map off with them. Usually empty.
    std::string overrides;
};

class RiftRules {
public:
    // Returns nothing and writes the reason into `error` when a text is wrong. Building the map
    // takes about a tenth of a second, so callers keep the result.
    static std::optional<RiftRules> parse(const RiftSources& sources, std::string& error);

    const Ruleset& base() const { return base_; }
    const RiftValues& values() const { return values_; }
    const RiftMap& map() const { return *map_; }
    const std::shared_ptr<const RiftMap>& shared_map() const { return map_; }
    const RiftSources& sources() const { return *sources_; }

    // BLAKE3 of the lane ruleset's hash, every value and the map.
    const Digest& hash() const { return hash_; }

private:
    RiftRules(const Ruleset& base, const RiftValues& values, std::shared_ptr<const RiftMap> map, std::shared_ptr<const RiftSources> sources);

    Ruleset base_;
    RiftValues values_;
    // Shared, because the map is large and never changes: a hundred games of a batch use one copy.
    std::shared_ptr<const RiftMap> map_;
    std::shared_ptr<const RiftSources> sources_;
    Digest hash_;
};

}  // namespace lanesim
