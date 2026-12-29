// One game as a learning agent meets it: a decision every few ticks, a view of the game
// that is some ticks old, a reward, and episodes that are cut and restarted.
//
// Four units of time are kept apart everywhere (docs/v2/learning_interface.md):
//   - a simulation tick is one advance of the engine, 1/30 s of game time;
//   - an environment step is one call of step(), `decision_interval` ticks;
//   - an agent transition is what one seat gets from one step: an observation, its action,
//     a reward. A step of a game with two learning seats makes two;
//   - game time is ticks divided by 30, in seconds.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

#include "bots.hpp"
#include "game.hpp"
#include "layout.hpp"
#include "observation.hpp"

namespace lanesim::env {

struct EnvConfig {
    // Ticks per environment step: each seat issues one order per step.
    std::uint32_t decision_interval = 4;
    // How old the game a seat sees is, in ticks, when its order takes effect.
    std::uint32_t observation_delay = 5;
    // An episode is cut at the first step that reaches this many ticks after its start. The
    // game is not over then: a learner bootstraps from the observation at the cut.
    std::uint32_t episode_ticks = 30 * 60 * 10;
    std::uint64_t seed = 0;
    // When true, each seat's order takes effect at its own tick of the step, drawn per
    // episode. When false, both take effect at the step's first tick.
    bool random_phases = true;
    // When true, the first episode of each game in a batch is cut early, at a point that
    // is a fixed scramble of the seed and the game's index, so that the games of a batch
    // are at different game times from then on. Later episodes have the full length.
    bool stagger_first_episode = false;
    // When true, the entry of the start book an episode begins from is (game index +
    // episode number) modulo the book's size, not a scrambled draw. A batch of as many
    // games as the book has entries then plays every entry once per round of episodes,
    // which is what an evaluation over a held-out book needs.
    bool starts_in_order = false;
};

// A staggered batch spreads its first cuts over this many evenly spaced points.
inline constexpr std::uint64_t STAGGER_POINTS = 64;

inline constexpr std::uint32_t MAX_DECISION_INTERVAL = 30;
inline constexpr std::uint32_t MAX_OBSERVATION_DELAY = 30;

// Why a configuration cannot be used, or an empty text.
std::string_view config_error(const EnvConfig& config);

// A start book is a list of game states that episodes begin from. Which entry an episode
// gets is a fixed scramble of the seed, the game's index and the episode's number, or the
// next entry in order under `starts_in_order`. With no book every episode begins at tick 0. Building the states is the caller's work: the
// environment only copies them.
inline constexpr std::size_t MAX_STARTS = 65'536;

// Why a state cannot be an entry of a start book under these rules, or an empty text.
std::string_view start_error(const State& state, const Ruleset& rules);

// What an environment keeps about its running episode beside the game itself. A snapshot
// holds these bytes as they are, so every field has a fixed width and there is no padding.
struct Episode {
    std::uint64_t number;       // 0 for a game's first episode
    std::uint32_t start_tick;   // the game's tick when the episode began
    std::uint32_t start_index;  // the entry of the start book it began from, 0 without a book
    // What each seat's champion had when the episode began.
    std::array<std::int32_t, SEATS> start_gold;
    std::array<std::uint32_t, SEATS> start_creep_score;
    std::array<std::uint32_t, SEATS> start_kills;
    std::array<std::int32_t, SEATS> start_gold_spent;
    // Counts per seat since the episode began. layout.hpp says what each one counts.
    std::array<std::uint32_t, SEATS> deaths;
    std::array<std::uint32_t, SEATS> masked_orders;
    std::array<std::uint32_t, SEATS> stale_orders;
    std::array<std::uint32_t, SEATS> orders_accepted;
    std::array<std::uint32_t, SEATS> casts;
    std::array<std::uint32_t, SEATS> recalls;
    std::array<std::uint32_t, SEATS> enemy_minion_deaths;
    std::array<std::uint32_t, SEATS> enemy_minion_deaths_in_range;
    std::array<std::uint32_t, SEATS> views_with_dropped_minions;
    std::array<std::uint32_t, SEATS> views_with_dropped_projectiles;
};
static_assert(sizeof(Episode) == 128 && std::has_unique_object_representations_v<Episode>);

enum class EpisodeEnd : std::uint8_t {
    None = 0,
    Truncated = 1,  // the episode reached `episode_ticks`
    Failed = 2,     // the engine failed the game (Failure in types.hpp)
    Refused = 3,    // the engine refused a step that passed its own checks: a defect in this module
};

// Where one game writes what a step produced. The spans point into arrays that the caller owns.
struct GameArrays {
    std::span<float, SEATS * OBS_SIZE> obs;
    std::span<std::uint8_t, SEATS * MASK_SIZE> mask;
    std::span<float, SEATS> reward;
    std::span<float, SEATS * INFO_SIZE> info;
    // Written only by a step that ended an episode: the observation and the report of the
    // game at the cut. `obs` and `info` then already belong to the next episode.
    std::span<float, SEATS * OBS_SIZE> final_obs;
    std::span<float, SEATS * INFO_SIZE> final_info;
    EpisodeEnd* ended = nullptr;
};

class LaneEnv {
public:
    // `config` must have passed config_error. `game_index` separates the random draws of
    // the games in one batch. `starts` is the start book: every entry must have passed
    // start_error, and the caller keeps the states alive and unchanged for as long as this
    // object lives.
    LaneEnv(const Ruleset& rules, const EnvConfig& config, std::uint64_t game_index, std::span<const State> starts = {});

    // Seat 1 is played by a scripted controller, or by an agent again when `kind` is empty.
    // Seat 1's actions are ignored while a controller plays.
    //
    // An untimed controller decides on every tick from the present game, which no agent
    // can do. A timed one is held to an agent's timing: it decides once per environment
    // step, on the tick of seat 1's phase, from the game as it was `observation_delay`
    // ticks before. An order of a timed controller that the engine then refuses is counted
    // as a stale order, as an agent's is. `timed` is ignored when `kind` is empty.
    void set_opponent(std::optional<bots::BotKind> kind, bool timed = false);

    // Starts the first episode again and writes its first observations.
    void reset(const GameArrays& out);

    // Advances one environment step. `actions` holds one action per seat, each
    // ACTION_HEADS numbers that have passed in_range.
    void step(std::span<const std::int32_t, SEATS * ACTION_HEADS> actions, const GameArrays& out);

    // Everything a later step depends on, as bytes: the running episode, the opponent, the
    // game and the delay history. save writes saved_size() bytes into `out`.
    std::size_t saved_size() const;
    void save(std::span<std::byte> out) const;
    // Why bytes cannot be loaded into this environment, or an empty text. Every state in
    // them is checked as the engine checks a snapshot.
    std::string_view saved_error(std::span<const std::byte> saved) const;
    // Replaces what save wrote and writes the arrays as the step before the save left
    // them, with no reward and no ended episode. Returns saved_error and changes nothing
    // when that is not empty. Steps after a load are the steps the saved environment
    // would have taken.
    std::string_view load(std::span<const std::byte> saved, const GameArrays& out);

    const Game& game() const { return game_; }
    const Episode& episode() const { return episode_; }
    // The tick of a step at which each seat's order takes effect.
    std::array<std::uint32_t, SEATS> phases() const { return phases_; }

private:
    void start_episode(std::uint64_t number);
    void draw_phases();
    std::uint32_t episode_limit() const;
    const State& delayed(std::uint32_t acts_at) const;
    const State& seen_by(Team seat) const;
    void count_tick(const State& before, const State& after, const std::array<bool, SEATS>& ordered);
    void write_view(std::span<float, SEATS * OBS_SIZE> obs, std::span<float, SEATS * INFO_SIZE> info, bool count_dropped);
    void write_start(const GameArrays& out);

    Game game_;
    Tuning tuning_;
    EnvConfig config_;
    std::uint64_t game_index_;
    std::span<const State> starts_;
    Episode episode_{};
    std::optional<bots::BotKind> opponent_;
    bool opponent_timed_ = false;
    std::array<std::uint32_t, SEATS> phases_{};
    // The state after each of the latest ticks, by tick modulo the size: `observation_delay`
    // + 1 of them, and at least 2 so that the state before the latest tick is always here.
    // The entry of the game's own tick is always a copy of the game's state.
    std::vector<State> history_;
    // What the unit head named in each seat's latest observation, and that observation's mask.
    std::array<UnitRefs, SEATS> units_{};
    std::array<std::array<std::uint8_t, MASK_SIZE>, SEATS> masks_{};
};

}  // namespace lanesim::env
