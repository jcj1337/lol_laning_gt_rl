// What the learning interface costs beside the tick, on one core (criterion B2 of
// docs/v2/learning_interface.md: building observations costs less than the tick itself).
//
// One game is played through LaneEnv with seeded random allowed actions, for three kinds
// of game: agents at both seats, the last-hitting controller at seat 1, and the pushing one.
// A recording pass keeps the actions and the commands of every tick. Four pieces of work
// are then timed over that same game:
//
//   engine             the bare Game replaying the recorded commands
//   environment        LaneEnv::step over the recorded actions: the engine, the delay
//                      history, the episode's counts, the observations and the masks
//   observe and mask   observe and action_mask alone, for both seats once per step, on the
//                      states of the game. They are timed in place during a replay, so the
//                      states are as warm in the cache as the environment has them.
//   state copy         the copy of one state per tick into the delay history, alone
//
// LaneEnv does not hand out its commands, so the recording pass derives them with a copy
// of the rule in LaneEnv::step and checks after every step that its game has the digest of
// the environment's and that its observations and masks equal the environment's. A timed run of the engine and one of
// the environment must end on the recording's digest, which shows both did the same work.
//
// The episode is set one step longer than the stretch that is played, so no cut and no
// restart falls inside the timed work.
//
// Usage: lanesim_env_bench <ruleset.toml> [seed] [ticks per episode] [episodes per run] [runs]
// It prints one JSON object. Every run is one pass of each of the four, in that order,
// after one untimed pass of each.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "bots.hpp"
#include "game.hpp"
#include "lane_env.hpp"
#include "observation.hpp"
#include "ruleset_toml.hpp"

namespace {

using namespace lanesim;
using namespace lanesim::env;

using Clock = std::chrono::steady_clock;

struct Sizes {
    std::uint64_t seed = 0;
    std::uint32_t episode_ticks = 30 * 60 * 10;
    std::uint32_t episodes = 1;
    std::uint32_t runs = 3;
};

struct Matchup {
    const char* name = "";
    std::optional<bots::BotKind> opponent;
};

constexpr std::array<Matchup, 3> MATCHUPS{{
    {"self_play_shaped", std::nullopt},
    {"LAST_HITTER", bots::BotKind::LastHitter},
    {"PUSHER", bots::BotKind::Pusher},
}};

using SeatActions = std::array<std::int32_t, SEATS * ACTION_HEADS>;
using Phases = std::array<std::uint32_t, SEATS>;

// The arrays one LaneEnv writes into.
struct Arrays {
    std::array<float, SEATS * OBS_SIZE> obs{};
    std::array<std::uint8_t, SEATS * MASK_SIZE> mask{};
    std::array<float, SEATS> reward{};
    std::array<float, SEATS * INFO_SIZE> info{};
    std::array<float, SEATS * OBS_SIZE> final_obs{};
    std::array<float, SEATS * INFO_SIZE> final_info{};
    EpisodeEnd ended = EpisodeEnd::None;

    GameArrays view() {
        return {.obs = obs, .mask = mask, .reward = reward, .info = info, .final_obs = final_obs, .final_info = final_info, .ended = &ended};
    }
};

// A game with what LaneEnv keeps beside it to build a view: the delay history, and each
// seat's unit choices and mask.
struct Replica {
    Game game;
    Tuning tuning;
    std::uint32_t observation_delay;
    std::vector<State> history;
    std::array<UnitRefs, SEATS> units{};
    std::array<std::array<std::uint8_t, MASK_SIZE>, SEATS> masks{};
    std::array<float, SEATS * OBS_SIZE> obs{};

    Replica(const Ruleset& rules, const EnvConfig& config)
        : game(rules), tuning(rules.values()), observation_delay(config.observation_delay), history(std::max(config.observation_delay + 1U, 2U), game.state()) {}
};

void restart(Replica& r) {
    r.game.reset();
    std::fill(r.history.begin(), r.history.end(), r.game.state());
}

void keep_state(Replica& r) { r.history[r.game.state().tick % r.history.size()] = r.game.state(); }

// Both seats' observations and masks, as LaneEnv::write_view builds them for an episode that began at tick 0.
void build_views(Replica& r, const Phases& phases) {
    const State& now = r.game.state();
    for (Team seat = 0; seat < SEATS; ++seat) {
        const std::uint32_t acts_at = now.tick + phases[seat];
        const std::uint32_t seen_tick = acts_at > r.observation_delay ? acts_at - r.observation_delay : 0;
        observe(r.history[seen_tick % r.history.size()], now, r.tuning, seat, std::span(r.obs).subspan(std::size_t{seat} * OBS_SIZE).first<OBS_SIZE>(),
                r.units[seat]);
        action_mask(now, r.tuning, r.units[seat], seat, r.masks[seat]);
    }
}

// The commands LaneEnv::step sends to the engine in the tick `offset` of a step. Returns how many.
std::size_t tick_commands(const Replica& r, const Matchup& matchup, const Phases& phases, std::uint32_t offset, const SeatActions& actions,
                          std::array<Command, SEATS>& out) {
    const State& now = r.game.state();
    std::size_t count = 0;
    for (Team seat = 0; seat < SEATS; ++seat) {
        std::optional<Command> command;
        if (seat == 1 && matchup.opponent) {
            command = bots::play(*matchup.opponent, now, now, r.game.rules().values(), seat);
        } else if (phases[seat] == offset) {
            const std::size_t at = std::size_t{seat} * ACTION_HEADS;
            const AgentAction action{.verb = actions[at], .direction = actions[at + 1], .distance = actions[at + 2], .unit = actions[at + 3]};
            if (allowed(action, r.masks[seat])) {
                command = decode(action, now, r.tuning, seat, r.units[seat]);
            }
        }
        if (command && command_error(*command, r.game.rules(), now).empty()) {
            out[count++] = *command;
        }
    }
    return count;
}

// SplitMix64, the generator of the random actions.
std::uint64_t next_draw(std::uint64_t& state) {
    state += 0x9E3779B97F4A7C15ULL;
    std::uint64_t x = state;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

// One of the choices the mask allows, each equally likely, or 0 when it allows none.
std::int32_t pick_allowed(std::span<const std::uint8_t> mask, std::uint64_t draw) {
    const std::uint64_t allowed_count = static_cast<std::uint64_t>(std::count(mask.begin(), mask.end(), std::uint8_t{1}));
    if (allowed_count == 0) {
        return 0;
    }
    std::uint64_t skip = draw % allowed_count;
    for (std::size_t choice = 0; choice < mask.size(); ++choice) {
        if (mask[choice] == 1) {
            if (skip == 0) {
                return static_cast<std::int32_t>(choice);
            }
            skip -= 1;
        }
    }
    return 0;
}

SeatActions random_actions(std::span<const std::uint8_t, SEATS * MASK_SIZE> mask, std::uint64_t& rng) {
    SeatActions actions{};
    for (std::size_t seat = 0; seat < SEATS; ++seat) {
        const std::span<const std::uint8_t> row = mask.subspan(seat * MASK_SIZE, MASK_SIZE);
        const std::size_t at = seat * ACTION_HEADS;
        actions[at] = pick_allowed(row.first(VERBS), next_draw(rng));
        actions[at + 1] = static_cast<std::int32_t>(next_draw(rng) % DIRECTIONS);
        actions[at + 2] = static_cast<std::int32_t>(next_draw(rng) % DISTANCES);
        actions[at + 3] = pick_allowed(row.subspan(VERBS), next_draw(rng));
    }
    return actions;
}

// FNV-1a over the bytes of the observations: a cheap proof that two passes built the same ones.
constexpr std::uint64_t CHECKSUM_START = 0xCBF29CE484222325ULL;
std::uint64_t add_to_checksum(std::uint64_t checksum, std::span<const float> values) {
    for (const std::byte b : std::as_bytes(values)) {
        checksum = (checksum ^ std::to_integer<std::uint64_t>(b)) * 0x100000001B3ULL;
    }
    return checksum;
}

struct Recording {
    Phases phases{};
    std::vector<SeatActions> actions;            // one entry per environment step
    std::vector<Command> commands;               // every command, in the order the engine took them
    std::vector<std::uint8_t> commands_in_tick;  // how many of them each tick took
    std::vector<State> last_states;              // the delay history at the end, the source of the timed copies
    Digest final_digest{};
    std::uint64_t views_checksum = CHECKSUM_START;
    std::uint64_t living_minions = 0;
    std::uint64_t living_projectiles = 0;
    std::array<std::uint32_t, SEATS> creep_score{};
};

void count_living(const State& state, Recording& rec) {
    for (const auto& team : state.minions) {
        for (const Minion& m : team) {
            rec.living_minions += m.alive;
        }
    }
    for (const auto& team : state.projectiles) {
        for (const Projectile& p : team) {
            rec.living_projectiles += p.alive;
        }
    }
}

bool same_views(const Replica& r, const Arrays& arrays) {
    bool same = r.obs == arrays.obs;
    for (std::size_t seat = 0; seat < SEATS; ++seat) {
        same = same && std::equal(r.masks[seat].begin(), r.masks[seat].end(), arrays.mask.begin() + static_cast<std::ptrdiff_t>(seat * MASK_SIZE));
    }
    return same;
}

// Plays the game once through LaneEnv and keeps what the timed passes replay. Returns
// nothing when the replica and the environment disagree, or the game does not run.
std::optional<Recording> record(const Ruleset& rules, const EnvConfig& config, const Matchup& matchup, std::uint32_t ticks) {
    LaneEnv env(rules, config, 0);
    env.set_opponent(matchup.opponent);
    Arrays arrays;
    const GameArrays out = arrays.view();
    env.reset(out);

    Recording rec;
    rec.phases = env.phases();
    Replica replica(rules, config);
    restart(replica);
    build_views(replica, rec.phases);
    if (!same_views(replica, arrays)) {
        std::fprintf(stderr, "%s: the first views differ from the environment's\n", matchup.name);
        return std::nullopt;
    }
    rec.views_checksum = add_to_checksum(rec.views_checksum, replica.obs);

    const Command unused{.tag = CommandTag::Stop, .team = 0, .kind = MinionKind::Melee, .target_kind = RefKind::None, .pos = {0.0f, 0.0f}, .serial = 0, .amount = 0};
    std::uint64_t rng = config.seed;
    const std::uint32_t steps = ticks / config.decision_interval;
    for (std::uint32_t step = 0; step < steps; ++step) {
        const SeatActions actions = random_actions(arrays.mask, rng);
        rec.actions.push_back(actions);
        for (std::uint32_t offset = 0; offset < config.decision_interval; ++offset) {
            std::array<Command, SEATS> commands{unused, unused};
            const std::size_t count = tick_commands(replica, matchup, rec.phases, offset, actions, commands);
            rec.commands.insert(rec.commands.end(), commands.begin(), commands.begin() + static_cast<std::ptrdiff_t>(count));
            rec.commands_in_tick.push_back(static_cast<std::uint8_t>(count));
            if (replica.game.step(std::span<const Command>(commands).first(count)) != StepResult::Advanced) {
                std::fprintf(stderr, "%s: the game did not advance at step %u (failure %d)\n", matchup.name, step, static_cast<int>(replica.game.state().failure));
                return std::nullopt;
            }
            keep_state(replica);
            count_living(replica.game.state(), rec);
        }
        env.step(actions, out);
        build_views(replica, rec.phases);
        const bool same_game = replica.game.digest() == env.game().digest();
        if (arrays.ended != EpisodeEnd::None || !same_game || !same_views(replica, arrays)) {
            std::fprintf(stderr, "%s: at step %u the recorded commands are not the ones the environment sent\n", matchup.name, step);
            return std::nullopt;
        }
        rec.views_checksum = add_to_checksum(rec.views_checksum, replica.obs);
    }
    rec.last_states = replica.history;
    rec.final_digest = replica.game.digest();
    rec.creep_score = {replica.game.state().champions[0].creep_score, replica.game.state().champions[1].creep_score};
    return rec;
}

double seconds_since(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

// Advances the game one tick with the commands recorded for `tick`. `at` is the place of that tick's first command.
bool replay_tick(Game& game, const Recording& rec, std::size_t tick, std::size_t& at) {
    const std::size_t count = rec.commands_in_tick[tick];
    const StepResult result = game.step(std::span<const Command>(rec.commands).subspan(at, count));
    at += count;
    return result == StepResult::Advanced;
}

// Each timed pass returns its seconds, or nothing when it did not do the recorded work.

std::optional<double> time_engine(Game& game, const Recording& rec, std::uint32_t episodes) {
    const Clock::time_point start = Clock::now();
    for (std::uint32_t e = 0; e < episodes; ++e) {
        game.reset();
        std::size_t at = 0;
        for (std::size_t tick = 0; tick < rec.commands_in_tick.size(); ++tick) {
            if (!replay_tick(game, rec, tick, at)) {
                return std::nullopt;
            }
        }
    }
    const double seconds = seconds_since(start);
    return game.digest() == rec.final_digest ? std::optional<double>(seconds) : std::nullopt;
}

std::optional<double> time_environment(LaneEnv& env, Arrays& arrays, const Recording& rec, std::uint32_t episodes) {
    const GameArrays out = arrays.view();
    const Clock::time_point start = Clock::now();
    for (std::uint32_t e = 0; e < episodes; ++e) {
        env.reset(out);
        for (const SeatActions& actions : rec.actions) {
            env.step(actions, out);
            if (arrays.ended != EpisodeEnd::None) {
                return std::nullopt;
            }
        }
    }
    const double seconds = seconds_since(start);
    return env.game().digest() == rec.final_digest ? std::optional<double>(seconds) : std::nullopt;
}

// Builds the views and adds the time that took to `seconds`. The checksum is taken outside the timed part.
void timed_views(Replica& r, const Recording& rec, double& seconds, std::uint64_t& checksum) {
    const Clock::time_point start = Clock::now();
    build_views(r, rec.phases);
    seconds += seconds_since(start);
    checksum = add_to_checksum(checksum, r.obs);
}

// The game is replayed with its delay history, and only the building of the views is timed.
std::optional<double> time_views(Replica& r, const Recording& rec, std::uint32_t decision_interval, std::uint32_t episodes) {
    double seconds = 0.0;
    for (std::uint32_t e = 0; e < episodes; ++e) {
        restart(r);
        std::uint64_t checksum = CHECKSUM_START;
        timed_views(r, rec, seconds, checksum);
        std::size_t at = 0;
        for (std::size_t tick = 0; tick < rec.commands_in_tick.size(); ++tick) {
            if (!replay_tick(r.game, rec, tick, at)) {
                return std::nullopt;
            }
            keep_state(r);
            if ((tick + 1) % decision_interval == 0) {
                timed_views(r, rec, seconds, checksum);
            }
        }
        if (checksum != rec.views_checksum) {
            return std::nullopt;
        }
    }
    return seconds;
}

std::optional<double> time_copies(Replica& r, const Recording& rec, std::uint32_t episodes) {
    const std::size_t size = r.history.size();
    std::uint64_t ticks_copied = 0;
    std::uint64_t ticks_expected = 0;
    for (std::size_t tick = 0; tick < rec.commands_in_tick.size(); ++tick) {
        ticks_expected += rec.last_states[(tick + 1) % size].tick;
    }
    const Clock::time_point start = Clock::now();
    for (std::uint32_t e = 0; e < episodes; ++e) {
        for (std::size_t tick = 0; tick < rec.commands_in_tick.size(); ++tick) {
            r.history[tick % size] = rec.last_states[(tick + 1) % size];
            ticks_copied += r.history[tick % size].tick;
        }
    }
    const double seconds = seconds_since(start);
    return ticks_copied == ticks_expected * episodes ? std::optional<double>(seconds) : std::nullopt;
}

// What two readings of the clock cost, in nanoseconds. Each timed building of the views holds one such pair.
double clock_pair_ns() {
    constexpr int PAIRS = 100'000;
    const Clock::time_point start = Clock::now();
    Clock::time_point last = start;
    for (int i = 0; i < PAIRS; ++i) {
        last = Clock::now();
        last = Clock::now();
    }
    return std::chrono::duration<double>(last - start).count() * 1.0e9 / PAIRS;
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const std::size_t n = values.size();
    return n % 2 == 1 ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

struct Timings {
    std::vector<double> engine;
    std::vector<double> environment;
    std::vector<double> views;
    std::vector<double> copies;
};

void print_seconds(const char* name, const std::vector<double>& seconds, const char* end) {
    std::printf("    \"%s\": [", name);
    for (std::size_t i = 0; i < seconds.size(); ++i) {
        std::printf("%s%.9f", i == 0 ? "" : ", ", seconds[i]);
    }
    std::printf("]%s\n", end);
}

bool measure(const Ruleset& rules, const EnvConfig& config, const Matchup& matchup, const Sizes& sizes, bool last) {
    const std::optional<Recording> recorded = record(rules, config, matchup, sizes.episode_ticks);
    if (!recorded) {
        return false;
    }
    const Recording& rec = *recorded;

    Game game(rules);
    LaneEnv env(rules, config, 0);
    env.set_opponent(matchup.opponent);
    Arrays arrays;
    Replica replica(rules, config);

    Timings timings;
    // Pass 0 is the warm-up.
    for (std::uint32_t pass = 0; pass <= sizes.runs; ++pass) {
        const std::optional<double> engine = time_engine(game, rec, sizes.episodes);
        const std::optional<double> environment = time_environment(env, arrays, rec, sizes.episodes);
        const std::optional<double> views = time_views(replica, rec, config.decision_interval, sizes.episodes);
        const std::optional<double> copies = time_copies(replica, rec, sizes.episodes);
        if (!engine || !environment || !views || !copies) {
            std::fprintf(stderr, "%s: pass %u did not do the recorded work: engine %d, environment %d, observe and mask %d, state copy %d\n", matchup.name, pass,
                         engine.has_value(), environment.has_value(), views.has_value(), copies.has_value());
            return false;
        }
        if (pass > 0) {
            timings.engine.push_back(*engine);
            timings.environment.push_back(*environment);
            timings.views.push_back(*views);
            timings.copies.push_back(*copies);
        }
    }

    const double ticks = static_cast<double>(sizes.episode_ticks) * sizes.episodes;
    const double per_tick = 1.0e9 / ticks;
    const std::uint32_t steps = sizes.episode_ticks / config.decision_interval;
    std::printf("  {\n");
    std::printf("    \"matchup\": \"%s\",\n", matchup.name);
    std::printf("    \"simulation_ticks_per_run\": %.0f,\n", ticks);
    std::printf("    \"environment_steps_per_run\": %u,\n", steps * sizes.episodes);
    std::printf("    \"views_per_run\": %u,\n", (steps + 1) * sizes.episodes * static_cast<std::uint32_t>(SEATS));
    std::printf("    \"commands_per_episode\": %zu,\n", rec.commands.size());
    std::printf("    \"mean_living_minions\": %.2f,\n", static_cast<double>(rec.living_minions) / sizes.episode_ticks);
    std::printf("    \"mean_living_projectiles\": %.2f,\n", static_cast<double>(rec.living_projectiles) / sizes.episode_ticks);
    std::printf("    \"creep_score\": [%u, %u],\n", rec.creep_score[0], rec.creep_score[1]);
    std::printf("    \"final_digest\": \"%s\",\n", to_hex(rec.final_digest).c_str());
    std::printf("    \"checks\": {\"recorded_commands_are_the_environments\": true, \"engine_and_environment_end_on_one_digest\": true, "
                "\"timed_views_are_the_environments\": true, \"every_state_copy_ran\": true},\n");
    print_seconds("engine_seconds", timings.engine, ",");
    print_seconds("environment_seconds", timings.environment, ",");
    print_seconds("observe_and_mask_seconds", timings.views, ",");
    print_seconds("state_copy_seconds", timings.copies, ",");
    std::printf("    \"median_ns_per_simulation_tick\": {\"engine\": %.1f, \"environment\": %.1f, \"observe_and_mask\": %.1f, \"state_copy\": %.1f}\n",
                median(timings.engine) * per_tick, median(timings.environment) * per_tick, median(timings.views) * per_tick, median(timings.copies) * per_tick);
    std::printf("  }%s\n", last ? "" : ",");
    return true;
}

// The number at `index` of the arguments, or `fallback` when there is none. Returns false for text that is not a number.
bool read_number(int argc, char** argv, int index, std::uint64_t fallback, std::uint64_t& out) {
    out = fallback;
    if (index >= argc) {
        return true;
    }
    const std::span<char*> args(argv, static_cast<std::size_t>(argc));
    const char* text = args[static_cast<std::size_t>(index)];
    char* end = nullptr;
    out = std::strtoull(text, &end, 10);
    return end != text && *end == '\0';
}

}  // namespace

int main(int argc, char** argv) {
    Sizes sizes;
    std::uint64_t seed = 0;
    std::uint64_t ticks = 0;
    std::uint64_t episodes = 0;
    std::uint64_t runs = 0;
    const bool parsed = argc >= 2 && argc <= 6 && read_number(argc, argv, 2, sizes.seed, seed) && read_number(argc, argv, 3, sizes.episode_ticks, ticks) &&
                        read_number(argc, argv, 4, sizes.episodes, episodes) && read_number(argc, argv, 5, sizes.runs, runs);
    EnvConfig config;
    const bool sized = parsed && ticks >= config.decision_interval && ticks % config.decision_interval == 0 && ticks < MAX_TICK - config.decision_interval &&
                       episodes >= 1 && episodes <= 1000 && runs >= 1 && runs <= 1000;
    if (!sized) {
        std::fprintf(stderr, "usage: lanesim_env_bench <ruleset.toml> [seed] [ticks per episode, a multiple of %u] [episodes per run] [runs]\n",
                     config.decision_interval);
        return EXIT_FAILURE;
    }
    sizes = {.seed = seed, .episode_ticks = static_cast<std::uint32_t>(ticks), .episodes = static_cast<std::uint32_t>(episodes), .runs = static_cast<std::uint32_t>(runs)};
    config.seed = sizes.seed;
    // One step longer than what is played: no cut and no restart inside the timed work.
    config.episode_ticks = sizes.episode_ticks + config.decision_interval;
    if (!config_error(config).empty()) {
        std::fprintf(stderr, "%s\n", std::string(config_error(config)).c_str());
        return EXIT_FAILURE;
    }

    const std::span<char*> args(argv, static_cast<std::size_t>(argc));
    std::ifstream file(args[1], std::ios::binary);
    const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    std::string error;
    const auto rules = parse_ruleset(text, error);
    if (!rules) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return EXIT_FAILURE;
    }

    std::printf("{\n");
    std::printf(" \"program\": \"lanesim_env_bench\",\n");
    std::printf(" \"seed\": %llu,\n", static_cast<unsigned long long>(sizes.seed));
    std::printf(" \"episode_ticks\": %u,\n", sizes.episode_ticks);
    std::printf(" \"episodes_per_run\": %u,\n", sizes.episodes);
    std::printf(" \"runs\": %u,\n", sizes.runs);
    std::printf(" \"warm_up_runs\": 1,\n");
    std::printf(" \"decision_interval\": %u,\n", config.decision_interval);
    std::printf(" \"observation_delay\": %u,\n", config.observation_delay);
    std::printf(" \"state_bytes\": %zu,\n", sizeof(State));
    std::printf(" \"clock_pair_ns\": %.1f,\n", clock_pair_ns());
    std::printf(" \"matchups\": [\n");
    for (std::size_t i = 0; i < MATCHUPS.size(); ++i) {
        if (!measure(*rules, config, MATCHUPS[i], sizes, i + 1 == MATCHUPS.size())) {
            return EXIT_FAILURE;
        }
    }
    std::printf(" ]\n}\n");
    return EXIT_SUCCESS;
}
