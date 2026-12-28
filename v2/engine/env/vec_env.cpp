#include "vec_env.hpp"

#include <cstring>
#include <type_traits>
#include <utility>

namespace lanesim::env {

namespace {

// The start of a snapshot: what the batch that reads it must have in common with the
// batch that wrote it. The two are compared byte for byte, so there is no padding.
struct SavedHeader {
    std::array<char, 8> magic;
    std::uint32_t format;
    std::uint32_t mechanics_version;
    std::uint64_t games;
    std::uint64_t seed;
    std::uint64_t starts;
    std::uint64_t bytes_per_game;
    std::uint32_t state_size;
    std::uint32_t decision_interval;
    std::uint32_t observation_delay;
    std::uint32_t episode_ticks;
    std::uint8_t random_phases;
    std::uint8_t stagger_first_episode;
    std::uint8_t starts_in_order;
    std::array<std::uint8_t, 5> reserved;  // always 0
    Digest ruleset_hash;
    Digest starts_digest;
};
static_assert(sizeof(SavedHeader) == 136 && std::has_unique_object_representations_v<SavedHeader>);

constexpr std::array<char, 8> SNAPSHOT_MAGIC{'L', 'S', 'V', 'E', 'C', 'E', 'N', 'V'};
constexpr std::uint32_t SNAPSHOT_FORMAT = 1;

// The header a batch writes, which is also the only header it accepts.
SavedHeader header_of(const VecEnv& batch, const Digest& starts_digest) {
    const EnvConfig& config = batch.config();
    SavedHeader header{};
    header.magic = SNAPSHOT_MAGIC;
    header.format = SNAPSHOT_FORMAT;
    header.mechanics_version = MECHANICS_VERSION;
    header.games = batch.games();
    header.seed = config.seed;
    header.starts = batch.starts().size();
    header.bytes_per_game = batch.game(0).saved_size();
    header.state_size = sizeof(State);
    header.decision_interval = config.decision_interval;
    header.observation_delay = config.observation_delay;
    header.episode_ticks = config.episode_ticks;
    header.random_phases = static_cast<std::uint8_t>(config.random_phases);
    header.stagger_first_episode = static_cast<std::uint8_t>(config.stagger_first_episode);
    header.starts_in_order = static_cast<std::uint8_t>(config.starts_in_order);
    header.ruleset_hash = batch.game(0).game().rules().hash();
    header.starts_digest = starts_digest;
    return header;
}

}  // namespace

VecEnv::VecEnv(const Ruleset& rules, std::size_t games, const EnvConfig& config, std::size_t threads, std::vector<State> starts)
    : config_(config),
      starts_(std::move(starts)),
      starts_digest_(hash_bytes(std::as_bytes(std::span(starts_)))),
      obs_(games * SEATS * OBS_SIZE),
      mask_(games * SEATS * MASK_SIZE),
      reward_(games * SEATS),
      info_(games * SEATS * INFO_SIZE),
      final_obs_(games * SEATS * OBS_SIZE),
      final_info_(games * SEATS * INFO_SIZE),
      ended_(games, EpisodeEnd::None),
      shares_(threads < games ? threads : games) {
    envs_.reserve(games);
    for (std::size_t g = 0; g < games; ++g) {
        envs_.emplace_back(rules, config, g, std::span<const State>(starts_));
    }
    threads_.reserve(shares_ - 1);
    for (std::size_t share = 1; share < shares_; ++share) {
        threads_.emplace_back(&VecEnv::work, this, share);
    }
    reset();
}

VecEnv::~VecEnv() {
    {
        const std::lock_guard lock(mutex_);
        closing_ = true;
    }
    start_.notify_all();
    for (std::thread& thread : threads_) {
        thread.join();
    }
}

GameArrays VecEnv::arrays_of(std::size_t game) {
    const std::size_t seat0 = game * SEATS;
    return {
        .obs = std::span(obs_).subspan(seat0 * OBS_SIZE).first<SEATS * OBS_SIZE>(),
        .mask = std::span(mask_).subspan(seat0 * MASK_SIZE).first<SEATS * MASK_SIZE>(),
        .reward = std::span(reward_).subspan(seat0).first<SEATS>(),
        .info = std::span(info_).subspan(seat0 * INFO_SIZE).first<SEATS * INFO_SIZE>(),
        .final_obs = std::span(final_obs_).subspan(seat0 * OBS_SIZE).first<SEATS * OBS_SIZE>(),
        .final_info = std::span(final_info_).subspan(seat0 * INFO_SIZE).first<SEATS * INFO_SIZE>(),
        .ended = &ended_[game],
    };
}

// Share s of n games among k shares is the games from s * n / k up to (s + 1) * n / k.
void VecEnv::run_share(std::size_t share, Job job, const std::int32_t* actions) {
    const std::size_t first = share * envs_.size() / shares_;
    const std::size_t last = (share + 1) * envs_.size() / shares_;
    for (std::size_t g = first; g < last; ++g) {
        if (job == Job::Reset) {
            envs_[g].reset(arrays_of(g));
        } else {
            const std::span<const std::int32_t, SEATS * ACTION_HEADS> of_game(actions + g * SEATS * ACTION_HEADS, SEATS * ACTION_HEADS);
            envs_[g].step(of_game, arrays_of(g));
        }
    }
}

void VecEnv::work(std::size_t share) {
    std::uint64_t seen_round = 0;
    while (true) {
        Job job = Job::Reset;
        const std::int32_t* actions = nullptr;
        {
            std::unique_lock lock(mutex_);
            start_.wait(lock, [&] { return closing_ || round_ != seen_round; });
            if (closing_) {
                return;
            }
            seen_round = round_;
            job = job_;
            actions = actions_;
        }
        run_share(share, job, actions);
        {
            const std::lock_guard lock(mutex_);
            unfinished_ -= 1;
        }
        done_.notify_one();
    }
}

void VecEnv::run_all(Job job, const std::int32_t* actions) {
    {
        const std::lock_guard lock(mutex_);
        job_ = job;
        actions_ = actions;
        unfinished_ = shares_ - 1;
        round_ += 1;
    }
    start_.notify_all();
    run_share(0, job, actions);
    std::unique_lock lock(mutex_);
    done_.wait(lock, [&] { return unfinished_ == 0; });
}

std::string_view VecEnv::action_error(std::span<const std::int32_t> actions) const {
    if (actions.size() != envs_.size() * SEATS * ACTION_HEADS) {
        return "the action array must hold four numbers for each seat of each game";
    }
    for (std::size_t at = 0; at < actions.size(); at += ACTION_HEADS) {
        if (!in_range({.verb = actions[at], .direction = actions[at + 1], .distance = actions[at + 2], .unit = actions[at + 3]})) {
            return "an action names a choice that its head does not have";
        }
    }
    return {};
}

void VecEnv::reset() { run_all(Job::Reset, nullptr); }

std::vector<std::byte> VecEnv::snapshot() const {
    const std::size_t per_game = envs_[0].saved_size();
    const SavedHeader header = header_of(*this, starts_digest_);
    std::vector<std::byte> bytes(sizeof header + envs_.size() * per_game);
    std::memcpy(bytes.data(), &header, sizeof header);
    for (std::size_t g = 0; g < envs_.size(); ++g) {
        envs_[g].save(std::span(bytes).subspan(sizeof header + g * per_game, per_game));
    }
    return bytes;
}

std::string VecEnv::restore(std::span<const std::byte> bytes) {
    const SavedHeader expected = header_of(*this, starts_digest_);
    if (bytes.size() < sizeof(SavedHeader)) {
        return "this is not a snapshot of a batch of games";
    }
    SavedHeader header{};
    std::memcpy(&header, bytes.data(), sizeof header);
    if (header.magic != expected.magic || header.format != expected.format) {
        return "this is not a snapshot of a batch of games in a format this build reads";
    }
    if (header.mechanics_version != expected.mechanics_version || header.state_size != expected.state_size ||
        header.ruleset_hash != expected.ruleset_hash) {
        return "the snapshot was made under another ruleset or another version of the engine";
    }
    if (header.starts != expected.starts || header.starts_digest != expected.starts_digest) {
        return "the snapshot was made with another start book";
    }
    if (std::memcmp(&header, &expected, sizeof header) != 0) {
        return "the snapshot was made by a batch with another number of games or another configuration";
    }
    const std::size_t per_game = envs_[0].saved_size();
    if (bytes.size() != sizeof header + envs_.size() * per_game) {
        return "the snapshot has the wrong size";
    }
    for (std::size_t g = 0; g < envs_.size(); ++g) {
        const std::string_view error = envs_[g].saved_error(bytes.subspan(sizeof header + g * per_game, per_game));
        if (!error.empty()) {
            return "game " + std::to_string(g) + " of the snapshot: " + std::string(error);
        }
    }
    // Every game has passed the check that load makes, so none of them refuses from here on.
    for (std::size_t g = 0; g < envs_.size(); ++g) {
        const std::string_view error = envs_[g].load(bytes.subspan(sizeof header + g * per_game, per_game), arrays_of(g));
        if (!error.empty()) {
            return "game " + std::to_string(g) + " of the snapshot: " + std::string(error);
        }
    }
    return {};
}

void VecEnv::step(std::span<const std::int32_t> actions) { run_all(Job::Step, actions.data()); }

}  // namespace lanesim::env
