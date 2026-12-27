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
    // An episode is cut at the first step that reaches this tick. The game is not over
    // then: a learner bootstraps from the observation at the cut.
    std::uint32_t episode_ticks = 30 * 60 * 10;
    std::uint64_t seed = 0;
    // When true, each seat's order takes effect at its own tick of the step, drawn per
    // episode. When false, both take effect at the step's first tick.
    bool random_phases = true;
    // When true, the first episode of each game in a batch is cut early, at a point that
    // is a fixed scramble of the seed and the game's index, so that the games of a batch
    // are at different game times from then on. Later episodes have the full length.
    bool stagger_first_episode = false;
};

// A staggered batch spreads its first cuts over this many evenly spaced points.
inline constexpr std::uint64_t STAGGER_POINTS = 64;

inline constexpr std::uint32_t MAX_DECISION_INTERVAL = 30;
inline constexpr std::uint32_t MAX_OBSERVATION_DELAY = 30;

// Why a configuration cannot be used, or an empty text.
std::string_view config_error(const EnvConfig& config);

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
    // `config` must have passed config_error. `game_index` separates the random phases of
    // the games in one batch.
    LaneEnv(const Ruleset& rules, const EnvConfig& config, std::uint64_t game_index);

    // Seat 1 is played by a scripted controller, which decides on every tick, or by an
    // agent again when `kind` is empty. Seat 1's actions are ignored while a controller plays.
    void set_opponent(std::optional<bots::BotKind> kind) { opponent_ = kind; }

    // Starts the first episode again and writes its first observations.
    void reset(const GameArrays& out);

    // Advances one environment step. `actions` holds one action per seat, each
    // ACTION_HEADS numbers that have passed in_range.
    void step(std::span<const std::int32_t, SEATS * ACTION_HEADS> actions, const GameArrays& out);

    const Game& game() const { return game_; }
    // The tick of a step at which each seat's order takes effect.
    std::array<std::uint32_t, SEATS> phases() const { return phases_; }

private:
    void start_episode();
    std::uint32_t episode_limit() const;
    void remember();
    const State& seen_by(Team seat) const;
    void give_order(Team seat, const AgentAction& action);
    void write_view(std::span<float, SEATS * OBS_SIZE> obs, std::span<float, SEATS * INFO_SIZE> info);

    Game game_;
    Tuning tuning_;
    EnvConfig config_;
    std::uint64_t game_index_;
    std::uint64_t episode_ = 0;
    std::optional<bots::BotKind> opponent_;
    std::array<std::uint32_t, SEATS> phases_{};
    // The state after each of the last `observation_delay` + 1 ticks, by tick modulo the size.
    std::vector<State> history_;
    // What the unit head named in each seat's latest observation, and that observation's mask.
    std::array<UnitRefs, SEATS> units_{};
    std::array<std::array<std::uint8_t, MASK_SIZE>, SEATS> masks_{};
    std::array<std::uint32_t, SEATS> deaths_{};
    std::array<std::uint32_t, SEATS> masked_orders_{};
    std::array<std::uint32_t, SEATS> stale_orders_{};
};

}  // namespace lanesim::env
