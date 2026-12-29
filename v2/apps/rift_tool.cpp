// A command line for the full map: plays games between the scripted players, writes replays and
// checks them.
//
//   lanesim_rift play   DATA_DIR SEED [MINUTES] [REPLAY_FILE] [OVERRIDES]
//   lanesim_rift trace  DATA_DIR SEED MINUTES [FROM_MINUTE] [EVERY_SECONDS] [OVERRIDES]
//                       plays the same game and prints what each champion is doing
//   lanesim_rift verify REPLAY_FILE...
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <vector>

#include "digest.hpp"
#include "rift_bots.hpp"
#include "rift_replay.hpp"

using namespace lanesim;

namespace {

std::string read_text(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        std::exit(1);
    }
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

int standing(const RiftState& s, std::size_t team) {
    int count = 0;
    for (std::size_t slot = 0; slot < FIRST_INHIBITOR; ++slot) {
        count += s.towers[team][slot].alive;
    }
    return count;
}

int structure_hp(const RiftState& s, std::size_t team) {
    int sum = 0;
    for (const Tower& tower : s.towers[team]) {
        sum += tower.alive == 1 ? tower.hp / 100 : 0;
    }
    return sum;
}

void print_line(const RiftState& s) {
    std::int64_t gold[2]{};
    int level[2]{};
    std::uint32_t minions[2]{};
    std::uint32_t camps[2]{};
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
            gold[team] += s.champions[team][i].gold / 100;
            level[team] += s.champions[team][i].level;
            minions[team] += s.champions[team][i].creep_score;
            camps[team] += s.fighters[team][i].ledger.monsters;
        }
    }
    const auto dragons = [&s](std::size_t team) {
        int count = 0;
        for (const std::uint8_t n : s.sides[team].dragons) {
            count += n;
        }
        return count;
    };
    std::printf("%5.1f min | gold %6lld %6lld | levels %2d %2d | cs %4u %4u | monsters %3u %3u | kills %2u %2u | towers %2d %2d, hp %6d %6d | dragons %d %d | grubs %d %d | heralds %d %d | barons %d %d\n",
                static_cast<double>(s.tick) / 1800.0, static_cast<long long>(gold[0]), static_cast<long long>(gold[1]), level[0], level[1], minions[0], minions[1], camps[0], camps[1],
                s.sides[0].kills, s.sides[1].kills, standing(s, 0), standing(s, 1), structure_hp(s, 0), structure_hp(s, 1), dragons(0), dragons(1), s.sides[0].grubs, s.sides[1].grubs, s.sides[0].heralds, s.sides[1].heralds,
                s.sides[0].barons, s.sides[1].barons);
}

// What every champion is doing, for the command trace.
void print_jobs(const RiftState& s, const RiftTuning& t) {
    constexpr std::array<const char*, bots::TASK_COUNT> TASKS{"rest", "farm", "push", "clear", "guard", "hunt"};
    std::printf("%8.1f s", static_cast<double>(s.tick) / 30.0);
    for (const Monster& m : s.monsters) {
        if (m.alive == 1 && is_epic(m.kind)) {
            std::printf("  monster %d: hp %d of %d, mood %d", static_cast<int>(m.kind), m.hp / 100, m.max_hp / 100, static_cast<int>(m.mood));
        }
    }
    std::printf("\n");
    constexpr std::array<const char*, 4> ORDERS{"-", "move", "attack", "recall"};
    for (std::size_t team = 0; team < TEAMS; ++team) {
        const bots::Jobs jobs = bots::plan(s, t, static_cast<Team>(team));
        for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
            const Champion& c = s.champions[team][i];
            if (s.fighters[team][i].present == 0) {
                continue;
            }
            const ChampionStats stats = stats_of(s, t, static_cast<Team>(team), i);
            std::printf("   %zu %-7s L%-2d hp %3d%% mana %3d%% (%6.0f,%6.0f) %-5s %d, %-6s gold %5lld cs %3u\n", team, std::string(ROLE_KEYS[i]).c_str(), c.level, c.hp / (stats.max_hp / 100),
                        c.mana / (stats.max_mana / 100), static_cast<double>(c.pos.x), static_cast<double>(c.pos.y), TASKS[static_cast<std::size_t>(jobs[i].task)], jobs[i].which,
                        ORDERS[static_cast<std::size_t>(c.order)], static_cast<long long>(spendable_gold(s, t.values, static_cast<Team>(team), i) / 100), c.creep_score);
        }
    }
}

int play_game(int argc, char** argv) {
    const std::string data = argv[2];
    const std::uint64_t seed = std::strtoull(argv[3], nullptr, 10);
    const std::uint32_t minutes = argc > 4 ? static_cast<std::uint32_t>(std::strtoul(argv[4], nullptr, 10)) : 60;
    const bool trace = std::string(argv[1]) == "trace";
    const std::uint32_t trace_from = trace && argc > 5 ? static_cast<std::uint32_t>(std::strtoul(argv[5], nullptr, 10)) * 60 : 0;
    const std::uint32_t trace_every = trace && argc > 6 ? static_cast<std::uint32_t>(std::strtoul(argv[6], nullptr, 10)) : 120;
    std::string overrides = !trace && argc > 6 ? argv[6] : trace && argc > 7 ? argv[7] : "";
    for (char& c : overrides) {
        c = c == ',' ? '\n' : c;
    }
    std::string error;
    const auto setup = RiftSetup::make({.ruleset = read_text(data + "/ruleset.toml"),
                                        .rules = read_text(data + "/rift/rules.toml"),
                                        .map = read_text(data + "/rift/map.toml"),
                                        .terrain = read_text(data + "/rift/terrain.txt"),
                                        .overrides = overrides},
                                       error);
    if (setup == nullptr) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }
    RiftRecorder recorder(setup, seed, 300);
    const RiftState& s = recorder.game().state();
    std::vector<RiftCommand> orders;
    while (s.tick < minutes * 60 * TICKS_PER_SECOND && s.winner == 0) {
        orders.clear();
        if (s.tick % bots::DECIDE_EVERY == 0) {
            bots::play(s, setup->tuning(), 0, orders);
            bots::play(s, setup->tuning(), 1, orders);
        }
        if (const RiftStep result = recorder.step(orders); result != RiftStep::Advanced) {
            const std::string_view why = recorder.game().commands_error(orders);
            std::fprintf(stderr, "stopped at tick %u: %.*s (failure %d)\n", s.tick, static_cast<int>(why.size()), why.data(), static_cast<int>(s.failure));
            return 1;
        }
        if (s.tick % (120 * TICKS_PER_SECOND) == 0) {
            print_line(s);
        }
        if (trace && s.tick >= trace_from * TICKS_PER_SECOND && s.tick % (trace_every * TICKS_PER_SECOND) == 0) {
            print_jobs(s, setup->tuning());
        }
    }
    print_line(s);
    std::printf("winner %d, digest %s\n", s.winner, to_hex(recorder.game().digest()).c_str());
    if (const std::string_view wrong = rift_state_error(s, setup->rules(), setup->tuning()); !wrong.empty()) {
        std::fprintf(stderr, "the last state is invalid: %.*s\n", static_cast<int>(wrong.size()), wrong.data());
        return 1;
    }
    if (!trace && argc > 5 && argv[5][0] != '\0') {
        const std::vector<std::byte> bytes = encode_rift_replay(recorder.replay());
        std::ofstream file(argv[5], std::ios::binary);
        file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        std::printf("wrote %zu bytes to %s\n", bytes.size(), argv[5]);
    }
    return 0;
}

int verify(int argc, char** argv) {
    int bad = 0;
    for (int i = 2; i < argc; ++i) {
        const std::string bytes = read_text(argv[i]);
        std::string error;
        std::optional<RiftReplay> replay = decode_rift_replay(std::as_bytes(std::span(bytes)), error);
        std::optional<RiftPlayer> player = replay ? RiftPlayer::open(std::move(*replay), error) : std::nullopt;
        const bool good = player && player->run_to_end() == RiftPlayback::Finished;
        std::printf("%s: %s\n", argv[i], good ? "every digest matches" : player ? "this engine plays it differently" : error.c_str());
        bad += good ? 0 : 1;
    }
    return bad == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string what = argc > 1 ? argv[1] : "";
    if ((what == "play" || what == "trace") && argc >= 4) {
        return play_game(argc, argv);
    }
    if (what == "verify" && argc >= 3) {
        return verify(argc, argv);
    }
    std::fprintf(stderr, "usage: lanesim_rift play DATA_DIR SEED [MINUTES] [REPLAY_FILE] [OVERRIDES] | lanesim_rift verify REPLAY_FILE...\n");
    return 2;
}
