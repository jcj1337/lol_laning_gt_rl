#include "vec_env.hpp"

namespace lanesim::env {

VecEnv::VecEnv(const Ruleset& rules, std::size_t games, const EnvConfig& config, std::size_t threads)
    : config_(config),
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
        envs_.emplace_back(rules, config, g);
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

void VecEnv::step(std::span<const std::int32_t> actions) { run_all(Job::Step, actions.data()); }

}  // namespace lanesim::env
