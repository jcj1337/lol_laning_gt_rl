// Games on the full map as environments, many stepped together on this object's own threads. What a
// seat reads and writes is in rift_layout.hpp, and what is measured in rift_record.hpp. There is no
// reward here: the caller computes one from two records.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "rift_bots.hpp"
#include "rift_game.hpp"
#include "rift_layout.hpp"
#include "rift_observation.hpp"
#include "rift_record.hpp"
#include "worker_pool.hpp"

namespace lanesim::env {

struct RiftEnvConfig {
    // Ticks per environment step. Every seat acts on the step's first tick.
    std::uint32_t decision_interval = 8;
    // An episode is cut at the first step that reaches this many ticks after its start. That is not
    // an end of the game: a learner bootstraps from the observation at the cut.
    std::uint32_t episode_ticks = 45 * 60 * TICKS_PER_SECOND;
    std::uint64_t seed = 0;
};
inline constexpr std::uint32_t MAX_RIFT_INTERVAL = 60 * TICKS_PER_SECOND;

std::string_view rift_config_error(const RiftEnvConfig& config);

enum class RiftEnd : std::uint8_t {
    None = 0,
    Won = 1,        // a Nexus fell. The game is over, and nothing comes after it.
    Truncated = 2,  // the episode reached its length, or the game its last possible tick
    Failed = 3,     // the engine failed the game or refused a step: a defect
};

// What a seat did in its running episode, for diagnosis.
struct SeatCounts {
    std::int32_t orders = 0;         // that the engine took
    std::int32_t masked_orders = 0;  // that the mask did not allow, taken as Continue
    std::int32_t refused_orders = 0;  // that the mask allowed and the engine refused, such as a walk of the Orb's range that rounds up
};
inline constexpr std::size_t SEAT_COUNTS = 3;

class RiftVecEnv {
public:
    // `starts` are states to begin episodes from, each accepted by RiftGame::restore under these
    // rules, or none for games from tick 0. Episode e of game g begins from entry (g + e) modulo their number.
    // `lengths` gives each start its own episode length in ticks, or is empty for the length of the
    // config. A study with a deadline sets it to the deadline minus the start's own time.
    RiftVecEnv(std::shared_ptr<const RiftSetup> setup, std::size_t games, const RiftEnvConfig& config, std::size_t threads, std::vector<RiftState> starts = {},
               std::vector<std::uint32_t> lengths = {});

    std::size_t games() const { return games_.size(); }
    const RiftEnvConfig& config() const { return config_; }
    const RiftGame& game(std::size_t index) const { return games_[index].game; }

    // How a seat is played from the next step on. Every seat starts under Control::Orders.
    void set_control(std::size_t game, std::size_t seat, Control control);
    // How the script leads a team whose seats, or some of them, it plays. Every team starts under Style::First.
    void set_style(std::size_t game, std::size_t team, bots::Style style) { styles_[game * TEAMS + team] = style; }

    // Why an action array cannot be used, or an empty text. It holds games * RIFT_SEATS * ACTION_HEADS numbers.
    std::string_view action_error(std::span<const std::int32_t> actions) const;

    void reset();
    void step(std::span<const std::int32_t> actions);

    // One entry per game, and within a game one per seat or team. A seat that the script plays has
    // no observation: its numbers stay 0.
    std::span<const float> obs() const { return obs_; }
    std::span<const std::uint8_t> mask() const { return mask_; }
    std::span<const double> champions() const { return champions_; }  // games * RIFT_SEATS * CHAMPION_FIELD_COUNT
    std::span<const double> teams() const { return teams_; }          // games * TEAMS * TEAM_FIELD_COUNT
    std::span<const RiftEnd> ended() const { return ended_; }
    std::span<const SeatCounts> counts() const { return counts_; }
    // Of the state at which the latest step ended an episode. obs, champions and teams then already
    // belong to the next one.
    std::span<const float> final_obs() const { return final_obs_; }
    std::span<const double> final_champions() const { return final_champions_; }
    std::span<const double> final_teams() const { return final_teams_; }

private:
    struct Running {
        RiftGame game;
        std::uint64_t episode = 0;
        std::uint32_t start_tick = 0;
        std::uint32_t length = 0;
        std::array<RiftUnitRefs, RIFT_SEATS> units{};
        std::vector<RiftCommand> commands;
    };

    void begin(std::size_t g, std::uint64_t episode);
    void step_game(std::size_t g, std::span<const std::int32_t> actions);
    void write_records(std::size_t g, std::span<double> champions, std::span<double> teams) const;
    void write_views(std::size_t g, std::span<float> obs);

    std::shared_ptr<const RiftSetup> setup_;
    RiftEnvConfig config_;
    std::vector<RiftState> starts_;
    std::vector<std::uint32_t> lengths_;
    std::vector<Running> games_;
    std::vector<Control> control_;    // games * RIFT_SEATS
    std::vector<bots::Style> styles_;  // games * TEAMS
    std::vector<float> obs_;
    std::vector<std::uint8_t> mask_;
    std::vector<double> champions_;
    std::vector<double> teams_;
    std::vector<RiftEnd> ended_;
    std::vector<SeatCounts> counts_;
    std::vector<float> final_obs_;
    std::vector<double> final_champions_;
    std::vector<double> final_teams_;
    WorkerPool pool_;  // last, so that its threads end before anything they use
};

}  // namespace lanesim::env
