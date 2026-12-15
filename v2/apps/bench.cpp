// The speed baseline: ticks per second on one core, for two scenes.
//
// From stage S3 both scenes have two champions driven by scripted controllers, team 0's by
// the last-hitting one and team 1's by the pushing one, and the timed work includes their
// decisions.
//
//   standard lane    the standard game for 20 minutes: waves spawn, meet and fight.
//   crowded fight    the stage S2 benchmark scene of docs/v2/roadmap.md, about 40 minions and
//                    20 missiles. On top of the standard waves, each team is kept at 2 melee,
//                    16 caster and 2 siege minions: a minion that dies is replaced behind its
//                    team's line in the next tick. The mix is caster-heavy on purpose, to
//                    keep many missiles in the air.
//
// Each scene is played once as a warm-up, which also counts the living minions and missiles
// per tick, and then timed RUNS times. A timed run includes the scene's own commands and
// nothing else. Every run must end on the warm-up's digest, which shows that all of them
// did the same work.
//
// Usage: lanesim_bench <ruleset.toml>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <vector>

#include "bots.hpp"
#include "game.hpp"
#include "ruleset_toml.hpp"

namespace {

using namespace lanesim;

constexpr int RUNS = 7;

struct Scene {
    const char* name;
    int ticks_per_game;
    int games_per_run;
    bool crowded;
};

constexpr Scene STANDARD_LANE{"standard lane", 30 * 60 * 20, 10, false};
constexpr Scene CROWDED_FIGHT{"crowded fight", 30 * 60 * 5, 40, true};

// What the crowded fight keeps on the lane for each team, and where replacements appear.
constexpr std::array<int, MINION_KINDS> CROWD{2, 16, 2};
constexpr std::array<float, MINION_KINDS> CROWD_X{500.0f, 800.0f, 650.0f};
constexpr std::size_t CROWD_PER_TEAM = 20;

// Fills `commands` with one placement for every minion the crowd is short of. `placed`
// counts each team's placements and spreads them across the lane.
void refill_crowd(const State& state, std::array<std::uint32_t, TEAMS>& placed, std::vector<Command>& commands) {
    for (std::size_t team = 0; team < TEAMS; ++team) {
        std::array<int, MINION_KINDS> living{};
        for (const Minion& m : state.minions[team]) {
            if (m.alive == 1) {
                living[static_cast<std::size_t>(m.kind)] += 1;
            }
        }
        const float side = team == 0 ? -1.0f : 1.0f;
        for (std::size_t kind = 0; kind < MINION_KINDS; ++kind) {
            for (int missing = CROWD[kind] - living[kind]; missing > 0; --missing) {
                const float y = static_cast<float>(placed[team] * 97 % 801) - 400.0f;
                placed[team] += 1;
                commands.push_back({.tag = CommandTag::PlaceMinion,
                                    .team = static_cast<Team>(team),
                                    .kind = static_cast<MinionKind>(kind),
                                    .target_kind = lanesim::RefKind::None,
                                    .pos = {side * CROWD_X[kind], -side * y},
                                    .serial = 0,
                                    .amount = 0});
            }
        }
    }
}

struct Census {
    std::uint64_t ticks = 0;
    std::uint64_t minions = 0;
    std::uint64_t projectiles = 0;
    std::uint64_t champion_orders = 0;
};

// The champions start beside their outer towers, and each controller adds its command.
void add_champion_commands(const Game& game, std::vector<Command>& commands) {
    const Command blank{.tag = CommandTag::PlaceChampion, .team = 0, .kind = MinionKind::Melee, .target_kind = RefKind::None, .pos = {0.0f, 0.0f}, .serial = 0, .amount = 0};
    if (game.state().tick == 0) {
        for (Team team = 0; team < TEAMS; ++team) {
            Command place = blank;
            place.team = team;
            place.pos = {team == 0 ? -1800.0f : 1800.0f, 0.0f};
            commands.push_back(place);
        }
        return;  // a step cannot hold a placement and an order for one champion
    }
    constexpr std::array<bots::BotKind, TEAMS> CONTROLLERS{bots::BotKind::LastHitter, bots::BotKind::Pusher};
    for (Team team = 0; team < TEAMS; ++team) {
        if (const std::optional<Command> c = bots::decide(CONTROLLERS[team], game.state(), game.rules().values(), team)) {
            commands.push_back(*c);
        }
    }
}

void count_living(const State& state, Census& census) {
    census.ticks += 1;
    for (const auto& team : state.minions) {
        for (const Minion& m : team) {
            census.minions += m.alive;
        }
    }
    for (const auto& team : state.projectiles) {
        for (const Projectile& p : team) {
            census.projectiles += p.alive;
        }
    }
}

// Plays the scene's games one after another. Returns false if a game fails. `census` may be null.
bool play(Game& game, const Scene& scene, Census* census) {
    // Room for a whole crowd, taken once: no step of a timed run allocates.
    std::vector<Command> commands;
    commands.reserve(TEAMS * CROWD_PER_TEAM + 2 * TEAMS);
    for (int g = 0; g < scene.games_per_run; ++g) {
        game.reset();
        std::array<std::uint32_t, TEAMS> placed{};
        for (int t = 0; t < scene.ticks_per_game; ++t) {
            commands.clear();
            if (scene.crowded) {
                refill_crowd(game.state(), placed, commands);
            }
            const std::size_t before_champions = commands.size();
            add_champion_commands(game, commands);
            if (census != nullptr) {
                census->champion_orders += commands.size() - before_champions;
            }
            if (game.step(commands) != StepResult::Advanced) {
                return false;
            }
            if (census != nullptr) {
                count_living(game.state(), *census);
            }
        }
    }
    return true;
}

bool measure(const Ruleset& rules, const Scene& scene) {
    Game game(rules);
    Census census;
    if (!play(game, scene, &census)) {
        std::fprintf(stderr, "%s: a game failed (failure %d)\n", scene.name, static_cast<int>(game.state().failure));
        return false;
    }
    const Digest expected = game.digest();

    std::vector<double> rates;
    for (int r = 0; r < RUNS; ++r) {
        const auto start = std::chrono::steady_clock::now();
        const bool played = play(game, scene, nullptr);
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
        if (!played || game.digest() != expected) {
            std::fprintf(stderr, "%s: run %d ended on a different digest: the timed work was not the same\n", scene.name, r);
            return false;
        }
        rates.push_back(static_cast<double>(scene.ticks_per_game) * scene.games_per_run / elapsed.count());
    }
    std::sort(rates.begin(), rates.end());
    const double ticks = static_cast<double>(census.ticks);
    std::printf("%s: %d games of %d ticks per run, %d runs after one warm-up\n", scene.name, scene.games_per_run, scene.ticks_per_game, RUNS);
    std::printf("  ticks per second: median %.0f, min %.0f, max %.0f\n", rates[RUNS / 2], rates.front(), rates.back());
    std::printf("  living per tick, mean over the run: %.1f minions, %.1f missiles\n", static_cast<double>(census.minions) / ticks,
                static_cast<double>(census.projectiles) / ticks);
    std::printf("  minions created per team in the last game: %u\n", game.state().next_serial[0] - 1);
    std::printf("  champion orders per game: %.0f. Creep score at the end of the last game: %u and %u\n",
                static_cast<double>(census.champion_orders) / scene.games_per_run, game.state().champions[0].creep_score,
                game.state().champions[1].creep_score);
    std::printf("  final digest of every run: %s\n", to_hex(expected).c_str());
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: lanesim_bench <ruleset.toml>\n");
        return EXIT_FAILURE;
    }
    std::ifstream file(argv[1], std::ios::binary);
    const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    std::string error;
    const auto rules = parse_ruleset(text, error);
    if (!rules) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return EXIT_FAILURE;
    }
    const bool ok = measure(*rules, STANDARD_LANE) && measure(*rules, CROWDED_FIGHT);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
