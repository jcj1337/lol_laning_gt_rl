#include "rift_support.hpp"

#include <fstream>
#include <map>
#include <sstream>

namespace lanesim {
namespace {

std::string file_text(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    REQUIRE_MESSAGE(file.good(), "cannot read ", path);
    std::ostringstream text;
    text << file.rdbuf();
    return text.str();
}

}  // namespace

RiftSources rift_sources(const std::string& overrides) {
    const std::string data = LANESIM_DATA_PATH;
    return {.ruleset = file_text(data + "/ruleset.toml"),
            .rules = file_text(data + "/rift/rules.toml"),
            .map = file_text(data + "/rift/map.toml"),
            .terrain = file_text(data + "/rift/terrain.txt"),
            .overrides = overrides};
}

std::shared_ptr<const RiftSetup> rift_setup(const std::string& overrides) {
    static std::map<std::string, std::shared_ptr<const RiftSetup>> built;
    std::shared_ptr<const RiftSetup>& setup = built[overrides];
    if (setup == nullptr) {
        std::string error;
        setup = RiftSetup::make(rift_sources(overrides), error);
        REQUIRE_MESSAGE(setup != nullptr, error);
    }
    return setup;
}

}  // namespace lanesim
