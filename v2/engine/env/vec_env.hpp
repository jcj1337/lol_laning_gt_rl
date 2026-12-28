// Many games stepped together on this object's own threads. A trainer reads every game's
// observations from one array and writes every game's actions into another, so no Python
// loop runs over games.
//
// Games share nothing. Each thread owns a fixed run of games, and the results do not
// depend on how many threads there are.
#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "lane_env.hpp"

namespace lanesim::env {

inline constexpr std::size_t MAX_GAMES = 65'536;
inline constexpr std::size_t MAX_THREADS = 64;

class VecEnv {
public:
    // `config` must have passed config_error, `games` is from 1 to MAX_GAMES and `threads`
    // from 1 to MAX_THREADS. The calling thread does one thread's share of the work.
    // `starts` is the start book (lane_env.hpp): at most MAX_STARTS states that have each
    // passed start_error, or none for games that all begin at tick 0.
    VecEnv(const Ruleset& rules, std::size_t games, const EnvConfig& config, std::size_t threads, std::vector<State> starts = {});
    ~VecEnv();
    VecEnv(const VecEnv&) = delete;
    VecEnv& operator=(const VecEnv&) = delete;
    VecEnv(VecEnv&&) = delete;
    VecEnv& operator=(VecEnv&&) = delete;

    std::size_t games() const { return envs_.size(); }
    const EnvConfig& config() const { return config_; }

    std::span<const State> starts() const { return starts_; }

    void set_opponent(std::size_t game, std::optional<bots::BotKind> kind, bool timed = false) { envs_[game].set_opponent(kind, timed); }

    // Why an action array cannot be used, or an empty text. It must hold games() * SEATS *
    // ACTION_HEADS numbers, each one of its head's choices.
    std::string_view action_error(std::span<const std::int32_t> actions) const;

    // Starts every game again from its first episode.
    void reset();
    // One environment step of every game. `actions` must have passed action_error.
    void step(std::span<const std::int32_t> actions);

    // Everything the next steps depend on, as bytes: every game with its episode, its
    // opponent and its delay history. A trainer saves this with a checkpoint, so that a
    // run that is stopped and resumed plays the games an unbroken run would have played.
    // The bytes are in this machine's own layout and are meant for the program that wrote them.
    std::vector<std::byte> snapshot() const;
    // Continues from a snapshot. The batch must have been built with the arguments of the
    // batch that made it: ruleset, number of games, configuration and start book. The
    // number of threads is free. Afterwards obs, mask and info are what they were when the
    // snapshot was taken, reward is 0 and no episode is marked as ended. Returns an empty
    // text, or says why the snapshot cannot be used, and then nothing has changed.
    std::string restore(std::span<const std::byte> bytes);

    // The arrays below hold one entry per game, in order, and within a game one per seat.
    std::span<const float> obs() const { return obs_; }              // games * SEATS * OBS_SIZE
    std::span<const std::uint8_t> mask() const { return mask_; }     // games * SEATS * MASK_SIZE
    std::span<const float> reward() const { return reward_; }        // games * SEATS
    std::span<const float> info() const { return info_; }            // games * SEATS * INFO_SIZE
    std::span<const EpisodeEnd> ended() const { return ended_; }     // games
    // Valid for the games whose episode the latest step ended.
    std::span<const float> final_obs() const { return final_obs_; }
    std::span<const float> final_info() const { return final_info_; }

    const LaneEnv& game(std::size_t index) const { return envs_[index]; }

private:
    enum class Job : std::uint8_t { Reset, Step };

    GameArrays arrays_of(std::size_t game);
    void run_share(std::size_t share, Job job, const std::int32_t* actions);
    void run_all(Job job, const std::int32_t* actions);
    void work(std::size_t share);

    EnvConfig config_;
    // Never changed after construction: every game reads it from its own thread.
    std::vector<State> starts_;
    Digest starts_digest_;
    std::vector<LaneEnv> envs_;
    std::vector<float> obs_;
    std::vector<std::uint8_t> mask_;
    std::vector<float> reward_;
    std::vector<float> info_;
    std::vector<float> final_obs_;
    std::vector<float> final_info_;
    std::vector<EpisodeEnd> ended_;

    // The threads wait on `start_` for `round_` to change, do their share, and count
    // themselves off `unfinished_`. Every field below is read and written under `mutex_`.
    std::size_t shares_;
    std::mutex mutex_;
    std::condition_variable start_;
    std::condition_variable done_;
    std::uint64_t round_ = 0;
    std::size_t unfinished_ = 0;
    Job job_ = Job::Reset;
    const std::int32_t* actions_ = nullptr;
    bool closing_ = false;
    std::vector<std::thread> threads_;
};

}  // namespace lanesim::env
