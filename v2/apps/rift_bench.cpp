// The speed of the full map on one core, scene by scene, and what the parts of a tick and of an
// environment step cost (docs/v2/rift_benchmark.md).
//
// A scene is played once with the scripted players. That run counts the living units and keeps every
// command. It is then played again RUNS times in two ways: from the kept commands, which times the
// engine alone, and with the scripts deciding, which times a game that a study would run. Every run
// must end on the first run's digest, so all of them did the same work.
//
// The parts are timed on states kept from the scene "all rules", one every ten seconds.
//
// Usage: lanesim_rift_bench DATA_DIR [RUNS]
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "digest.hpp"
#include "rift_bots.hpp"
#include "rift_game.hpp"
#include "rift_observation.hpp"
#include "rift_record.hpp"

namespace {

using namespace lanesim;

struct Scene {
    const char* name;
    const char* overrides;
    std::uint32_t seconds;  // of game time, or until a Nexus falls
    bool brawl;             // ten champions fight at the centre and are healed every second
};

constexpr const char* ONLY_MID = "game.champion_top = 0\ngame.champion_jungle = 0\ngame.champion_carry = 0\ngame.champion_support = 0\n";
constexpr const char* NO_JUNGLE = "game.jungle = 0\ngame.objectives = 0\ngame.fog = 0\ngame.wards = 0\n";

const std::array<Scene, 7> SCENES{{
    {"one lane, 2 champions", "MID NO_JUNGLE game.lane_top = 0\ngame.lane_bot = 0\n", 1200, false},
    {"three lanes, 2 champions", "MID NO_JUNGLE", 1200, false},
    {"three lanes, 10 champions", "NO_JUNGLE", 1200, false},
    {"with jungle and objectives", "game.fog = 0\ngame.wards = 0\n", 1200, false},
    {"all rules", "", 1200, false},
    {"a whole game", "", 3600, false},
    {"ten champions in one fight", "", 300, true},
}};

std::string overrides_of(const Scene& scene) {
    std::string text = scene.overrides;
    for (const auto& [word, lines] : {std::pair{"MID ", ONLY_MID}, std::pair{"NO_JUNGLE", NO_JUNGLE}}) {
        if (const std::size_t at = text.find(word); at != std::string::npos) {
            text.replace(at, std::string(word).size(), lines);
        }
    }
    return text;
}

std::string read_text(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        std::exit(1);
    }
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

double seconds_since(std::chrono::steady_clock::time_point began) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
}

void decide(const RiftState& s, const RiftTuning& t, const Scene& scene, std::vector<RiftCommand>& out) {
    if (!scene.brawl) {
        if (s.tick % bots::DECIDE_EVERY == 0) {
            bots::play(s, t, 0, out);
            bots::play(s, t, 1, out);
        }
        return;
    }
    const bool heal = s.tick % TICKS_PER_SECOND == 0;
    for (Team team = 0; team < TEAMS; ++team) {
        const float side = team == 0 ? -1.0f : 1.0f;
        for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
            RiftCommand tool{.tag = RiftTag::SetChampionLevel, .team = team, .champion = static_cast<std::uint8_t>(i), .target_kind = RefKind::None, .pos = {0.0f, 0.0f}, .serial = 0, .amount = 13};
            if (s.tick == 0) {
                out.push_back(tool);
                tool.tag = RiftTag::PlaceChampion;
                tool.amount = 0;
                tool.pos = {side * 300.0f, side * (static_cast<float>(i) * 100.0f - 200.0f)};
                out.push_back(tool);
            } else if (heal && s.champions[team][i].alive == 1) {
                tool.tag = RiftTag::SetHp;
                                tool.amount = stats_of(s, t, team, i).max_hp;
                out.push_back(tool);
            }
            if (s.tick % bots::DECIDE_EVERY == 1) {
                bots::act(s, t, team, i, {.task = bots::Task::Guard, .which = 0, .place = {0.0f, 0.0f}}, out);
            }
        }
    }
}

// The commands of a run: those of tick n are commands[ends[n - 1]] up to commands[ends[n]].
struct Script {
    std::vector<RiftCommand> commands;
    std::vector<std::size_t> ends;
};

struct Census {
    std::uint64_t minions = 0;
    std::uint64_t champions = 0;
    std::uint64_t monsters = 0;
};

bool stopped(RiftStep result, const RiftGame& game, std::span<const RiftCommand> commands) {
    if (result == RiftStep::Advanced) {
        return false;
    }
    const std::string_view why = game.commands_error(commands);
    std::fprintf(stderr, "stopped at tick %u: %.*s\n", game.state().tick, static_cast<int>(why.size()), why.data());
    return true;
}

bool play_and_keep(RiftGame& game, const Scene& scene, Script& script, Census& census, std::vector<RiftState>* states) {
    game.reset(1);
    const RiftState& s = game.state();
    std::vector<RiftCommand> now;
    while (s.tick < scene.seconds * TICKS_PER_SECOND && s.winner == 0) {
        now.clear();
        decide(s, game.tuning(), scene, now);
        if (states != nullptr && s.tick % (10 * TICKS_PER_SECOND) == 0) {
            states->push_back(s);
        }
        if (stopped(game.step(now), game, now)) {
            return false;
        }
        script.commands.insert(script.commands.end(), now.begin(), now.end());
        script.ends.push_back(script.commands.size());
        for (std::size_t team = 0; team < TEAMS; ++team) {
            for (const Minion& m : s.minions[team]) {
                census.minions += m.alive;
            }
            for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
                census.champions += s.fighters[team][i].present == 1 && s.champions[team][i].alive == 1 ? 1U : 0U;
            }
        }
        for (const Monster& m : s.monsters) {
            census.monsters += m.alive;
        }
    }
    return true;
}

double time_from_script(RiftGame& game, const Script& script) {
    game.reset(1);
    const auto began = std::chrono::steady_clock::now();
    std::size_t from = 0;
    for (const std::size_t to : script.ends) {
        game.step(std::span(script.commands).subspan(from, to - from));
        from = to;
    }
    return seconds_since(began);
}

double time_with_players(RiftGame& game, const Scene& scene, std::size_t ticks) {
    game.reset(1);
    std::vector<RiftCommand> now;
    now.reserve(64);
    const auto began = std::chrono::steady_clock::now();
    for (std::size_t n = 0; n < ticks; ++n) {
        now.clear();
        decide(game.state(), game.tuning(), scene, now);
        game.step(now);
    }
    return seconds_since(began);
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

// Calls `work` for every state, over and over for a tenth of a second or longer, and prints the
// time of one call as the median of the runs.
template <typename Work>
double time_part(const std::vector<RiftState>& states, int runs, double calls_per_state, const Work& work) {
    std::vector<double> times;
    for (int run = 0; run < runs; ++run) {
        std::size_t calls = 0;
        const auto began = std::chrono::steady_clock::now();
        double spent = 0.0;
        while (spent < 0.1) {
            for (const RiftState& s : states) {
                work(s);
            }
            calls += states.size();
            spent = seconds_since(began);
        }
        times.push_back(spent / (static_cast<double>(calls) * calls_per_state) * 1e6);
    }
    return median(times);
}

void write_record(const RiftState& s, const RiftTuning& t, std::span<double> champions, std::span<double> teams) {
    for (std::size_t seat = 0; seat < env::RIFT_SEATS; ++seat) {
        env::write_champion_row(s, t, static_cast<Team>(seat / TEAM_SIZE), seat % TEAM_SIZE, champions.subspan(seat * env::CHAMPION_FIELD_COUNT).first<env::CHAMPION_FIELD_COUNT>());
    }
    for (std::size_t team = 0; team < TEAMS; ++team) {
        env::write_team_row(s, t, static_cast<Team>(team), teams.subspan(team * env::TEAM_FIELD_COUNT).first<env::TEAM_FIELD_COUNT>());
    }
}

void time_parts(const RiftSetup& setup, const std::vector<RiftState>& states, int runs) {
    const RiftTuning& t = setup.tuning();
    std::vector<float> obs(env::RIFT_OBS_SIZE);
    std::vector<std::uint8_t> mask(env::RIFT_MASK_SIZE);
    std::vector<double> champions(env::RIFT_SEATS * env::CHAMPION_FIELD_COUNT);
    std::vector<double> teams(TEAMS * env::TEAM_FIELD_COUNT);
    std::vector<RiftCommand> commands;
    env::RiftUnitRefs units{};
    float kept = 0.0f;  // printed at the end, so that the compiler cannot leave the work out
    RiftState copy = states.front();
    std::printf("\nparts, in microseconds for one call, over %zu states\n", states.size());
    const auto line = [](const char* what, double us, const char* when) { std::printf("  %-42s %8.2f   %s\n", what, us, when); };

    line("copy a state", time_part(states, runs, 1.0, [&](const RiftState& s) { copy = s; kept += static_cast<float>(copy.tick); }), "to branch a game");
    line("copy a state and refresh sight", time_part(states, runs, 1.0, [&](const RiftState& s) { copy = s; refresh_vision(copy, t); kept += static_cast<float>(copy.fighters[0][0].seen_by); }), "every fourth tick");
    line("observation and mask of one seat", time_part(states, runs, 10.0, [&](const RiftState& s) {
             for (std::size_t seat = 0; seat < env::RIFT_SEATS; ++seat) {
                 env::observe_rift(s, setup.rules(), t, seat, std::span<float, env::RIFT_OBS_SIZE>(obs), std::span<std::uint8_t, env::RIFT_MASK_SIZE>(mask), units);
                 kept += obs[1];
             }
         }), "ten per environment step");
    line("record of all champions and teams", time_part(states, runs, 1.0, [&](const RiftState& s) {
             write_record(s, t, champions, teams);
             kept += static_cast<float>(champions[0]);
         }), "one per environment step");
    line("scripted plan and orders of one team", time_part(states, runs, 2.0, [&](const RiftState& s) {
             commands.clear();
             bots::play(s, t, 0, commands);
             bots::play(s, t, 1, commands);
             kept += static_cast<float>(commands.size());
         }), "every eighth tick");
    line("where to walk next, between two champions", time_part(states, runs, 10.0, [&](const RiftState& s) {
             for (std::size_t n = 0; n < 10; ++n) {
                 const std::size_t other = (n + 3) % 10;
                 kept += t.map->next_corner(s.champions[n / 5][n % 5].pos, s.champions[other / 5][other % 5].pos).x;
             }
         }), "one per walking champion and tick");
    line("digest of a state", time_part(states, runs, 1.0, [&](const RiftState& s) { kept += static_cast<float>(static_cast<unsigned char>(hash_bytes(std::as_bytes(std::span(&s, 1)))[0])); }), "replays only");
    std::printf("  (sum of the work, to keep it: %g)\n", static_cast<double>(kept));
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: lanesim_rift_bench DATA_DIR [RUNS]\n");
        return 2;
    }
    const std::string data = argv[1];
    const int runs = argc > 2 ? std::max(1, static_cast<int>(std::strtol(argv[2], nullptr, 10))) : 5;
    std::printf("one core, %d runs of each. A state has %zu bytes. Ticks per second in thousands: median (slowest to fastest)\n", runs, sizeof(RiftState));
    std::printf("%-28s %7s %8s %9s %9s  %-24s %-24s\n", "scene", "ticks", "minions", "champions", "monsters", "engine alone", "with scripted players");
    std::vector<RiftState> states;
    std::shared_ptr<const RiftSetup> whole;
    for (const Scene& scene : SCENES) {
        std::string error;
        const auto setup = RiftSetup::make({.ruleset = read_text(data + "/ruleset.toml"),
                                            .rules = read_text(data + "/rift/rules.toml"),
                                            .map = read_text(data + "/rift/map.toml"),
                                            .terrain = read_text(data + "/rift/terrain.txt"),
                                            .overrides = overrides_of(scene)},
                                           error);
        if (setup == nullptr) {
            std::fprintf(stderr, "%s: %s\n", scene.name, error.c_str());
            return 1;
        }
        RiftGame game(setup, 1);
        Script script;
        Census census;
        const bool keep = std::string(scene.name) == "all rules";
        if (!play_and_keep(game, scene, script, census, keep ? &states : nullptr)) {
            return 1;
        }
        whole = keep ? setup : whole;
        const Digest first = game.digest();
        const double ticks = static_cast<double>(script.ends.size());
        std::vector<double> engine;
        std::vector<double> scripted;
        for (int run = 0; run < runs; ++run) {
            engine.push_back(ticks / time_from_script(game, script) / 1000.0);
            const bool same = game.digest() == first;
            scripted.push_back(ticks / time_with_players(game, scene, script.ends.size()) / 1000.0);
            if (!same || game.digest() != first) {
                std::fprintf(stderr, "%s: a repeated run ended differently\n", scene.name);
                return 1;
            }
        }
        const auto [slow_e, fast_e] = std::minmax_element(engine.begin(), engine.end());
        const auto [slow_s, fast_s] = std::minmax_element(scripted.begin(), scripted.end());
        std::printf("%-28s %7.0f %8.1f %9.1f %9.1f  %6.0f (%.0f to %.0f)%*s %6.0f (%.0f to %.0f)\n", scene.name, ticks, static_cast<double>(census.minions) / ticks, static_cast<double>(census.champions) / ticks,
                    static_cast<double>(census.monsters) / ticks, median(engine), *slow_e, *fast_e, 2, "", median(scripted), *slow_s, *fast_s);
    }
    time_parts(*whole, states, runs);
    return 0;
}
