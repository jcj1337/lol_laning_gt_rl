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

// The same state with everything changed that `team` cannot see: hidden champions, minions,
// monsters and wards, and when camps return.
RiftState with_other_secrets(const RiftState& s, Team team) {
    RiftState out = s;
    const Team enemy = enemy_of(team);
    for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
        Champion& c = out.champions[enemy][i];
        if (c.alive == 1 && !sees_champion(s, team, i)) {
            c.pos = {c.pos.x * 0.5f, c.pos.y * 0.5f};
            c.hp = 1 + c.hp / 3;
            c.gold += 100'000;
            c.items = {};
            out.fighters[enemy][i].gear = {};
        }
    }
    for (Minion& m : out.minions[enemy]) {
        if (m.alive == 1 && !has_bit(m.marks, team)) {
            m.hp = 1;
            m.pos = {0.0f, 0.0f};
        }
    }
    for (Monster& m : out.monsters) {
        if (m.alive == 1 && !has_bit(m.seen_by, team)) {
            m.hp = 1 + m.hp / 5;
            m.pos = {0.0f, 0.0f};
        }
    }
    for (Camp& camp : out.camps) {
        camp.spawns_at += camp.spawns_at == 0 ? 0U : 12'345U;
    }
    for (Ward& ward : out.wards[enemy]) {
        ward = Ward{};
    }
    return out;
}

}  // namespace lanesim
