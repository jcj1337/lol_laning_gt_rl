#include "rift_env.hpp"

#include <algorithm>
#include <utility>

#include "rift_shop.hpp"
#include "ruleset.hpp"

namespace lanesim::env {
namespace {

// A scramble of 64 bits (the finalizer of SplitMix64), so that neighbouring games get unrelated seeds.
std::uint64_t mix(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

template <typename T, std::size_t N>
std::span<T, N> part(std::span<T> all, std::size_t index) {
    return all.subspan(index * N).template first<N>();
}

}  // namespace

std::string_view rift_config_error(const RiftEnvConfig& config) {
    if (config.decision_interval < 1 || config.decision_interval > MAX_RIFT_INTERVAL) {
        return "the decision interval must be from 1 to 1800 ticks";
    }
    if (config.episode_ticks < config.decision_interval || config.episode_ticks > MAX_TICK) {
        return "an episode must be at least one step long and end before the last possible tick";
    }
    return {};
}

RiftVecEnv::RiftVecEnv(std::shared_ptr<const RiftSetup> setup, std::size_t games, const RiftEnvConfig& config, std::size_t threads, std::vector<RiftState> starts,
                       std::vector<std::uint32_t> lengths)
    : setup_(std::move(setup)),
      config_(config),
      starts_(std::move(starts)),
      lengths_(std::move(lengths)),
      control_(games * RIFT_SEATS, Control::Orders),
      styles_(games * TEAMS, bots::Style::First),
      obs_(games * RIFT_SEATS * RIFT_OBS_SIZE),
      mask_(games * RIFT_SEATS * RIFT_MASK_SIZE),
      champions_(games * RIFT_SEATS * CHAMPION_FIELD_COUNT),
      teams_(games * TEAMS * TEAM_FIELD_COUNT),
      ended_(games, RiftEnd::None),
      counts_(games * RIFT_SEATS),
      final_obs_(games * RIFT_SEATS * RIFT_OBS_SIZE),
      final_champions_(games * RIFT_SEATS * CHAMPION_FIELD_COUNT),
      final_teams_(games * TEAMS * TEAM_FIELD_COUNT),
      pool_(std::min(threads, games)) {
    games_.reserve(games);
    for (std::size_t g = 0; g < games; ++g) {
        games_.push_back({.game = RiftGame(setup_, 0), .episode = 0, .start_tick = 0, .length = 0, .units = {}, .commands = {}});
        games_.back().commands.reserve(RIFT_SEATS * 4);
    }
    reset();
}

void RiftVecEnv::set_control(std::size_t game, std::size_t seat, Control control) {
    control_[game * RIFT_SEATS + seat] = control;
    write_views(game, obs_);
}

std::string_view RiftVecEnv::action_error(std::span<const std::int32_t> actions) const {
    if (actions.size() != control_.size() * ACTION_HEADS) {
        return "the action array must hold four numbers for each of the ten seats of each game";
    }
    for (std::size_t seat = 0; seat < control_.size(); ++seat) {
        if (!rift_action_in_range(control_[seat], part<const std::int32_t, ACTION_HEADS>(actions, seat))) {
            return "an action names a choice that its head does not have";
        }
    }
    return {};
}

void RiftVecEnv::begin(std::size_t g, std::uint64_t episode) {
    Running& run = games_[g];
    run.episode = episode;
    run.length = config_.episode_ticks;
    if (starts_.empty()) {
        run.game.reset(mix(mix(config_.seed ^ mix(g)) + episode));
    } else {
        const std::size_t entry = (g + episode) % starts_.size();
        const RiftState& start = starts_[entry];
        run.length = lengths_.empty() ? run.length : lengths_[entry];
        // The caller has checked every start, so the engine takes it.
        static_cast<void>(run.game.restore(std::as_bytes(std::span(&start, 1))));
    }
    run.start_tick = run.game.state().tick;
    std::fill_n(counts_.begin() + static_cast<std::ptrdiff_t>(g * RIFT_SEATS), RIFT_SEATS, SeatCounts{});
}

void RiftVecEnv::write_records(std::size_t g, std::span<double> champions, std::span<double> teams) const {
    const RiftState& s = games_[g].game.state();
    for (std::size_t seat = 0; seat < RIFT_SEATS; ++seat) {
        write_champion_row(s, setup_->tuning(), static_cast<Team>(seat / TEAM_SIZE), seat % TEAM_SIZE, part<double, CHAMPION_FIELD_COUNT>(champions, g * RIFT_SEATS + seat));
    }
    for (std::size_t team = 0; team < TEAMS; ++team) {
        write_team_row(s, setup_->tuning(), static_cast<Team>(team), part<double, TEAM_FIELD_COUNT>(teams, g * TEAMS + team));
    }
}

void RiftVecEnv::write_views(std::size_t g, std::span<float> obs) {
    Running& run = games_[g];
    for (std::size_t seat = 0; seat < RIFT_SEATS; ++seat) {
        const std::size_t at = g * RIFT_SEATS + seat;
        const auto view = part<float, RIFT_OBS_SIZE>(obs, at);
        const auto allowed = part<std::uint8_t, RIFT_MASK_SIZE>(std::span(mask_), at);
        if (control_[at] == Control::Script) {
            std::fill(view.begin(), view.end(), 0.0f);
            std::fill(allowed.begin(), allowed.end(), std::uint8_t{0});
            continue;
        }
        static_cast<void>(observe_rift(run.game.state(), setup_->rules(), setup_->tuning(), seat, view, allowed, run.units[seat]));
    }
}

void RiftVecEnv::step_game(std::size_t g, std::span<const std::int32_t> actions) {
    Running& run = games_[g];
    const RiftTuning& t = setup_->tuning();
    const std::size_t first_seat = g * RIFT_SEATS;
    std::array<std::optional<bots::Job>, RIFT_SEATS> jobs{};
    std::array<bool, TEAMS> scripted{};
    run.commands.clear();
    for (std::size_t seat = 0; seat < RIFT_SEATS; ++seat) {
        const Control control = control_[first_seat + seat];
        const auto action = part<const std::int32_t, ACTION_HEADS>(actions, first_seat + seat);
        if (control != Control::Orders) {
            jobs[seat] = control == Control::Job ? rift_job_of(seat, action[0]) : std::nullopt;
            scripted[seat / TEAM_SIZE] = scripted[seat / TEAM_SIZE] || !jobs[seat];
            continue;
        }
        const auto allowed = part<const std::uint8_t, RIFT_MASK_SIZE>(std::span<const std::uint8_t>(mask_), first_seat + seat);
        const auto verb = static_cast<RiftVerb>(action[0]);
        const bool reads_unit = verb == RiftVerb::Attack || verb == RiftVerb::CastAtUnit || verb == RiftVerb::Smite;
        SeatCounts& counts = counts_[first_seat + seat];
        if (allowed[static_cast<std::size_t>(action[0])] == 0 || (reads_unit && allowed[RIFT_VERBS + static_cast<std::size_t>(action[3])] == 0)) {
            counts.masked_orders += 1;
            continue;
        }
        const std::optional<RiftCommand> command = rift_command_of(run.game.state(), t, seat, action, run.units[seat]);
        if (!command) {
            // The Orb at a structure. The unit head cannot rule it out, since one mask serves every verb that reads it.
            counts.refused_orders += verb == RiftVerb::CastAtUnit ? 1 : 0;
            continue;
        }
        if (rift_command_error(*command, setup_->rules(), t, run.game.state()).empty()) {
            counts.orders += 1;
            run.commands.push_back(*command);
        } else {
            counts.refused_orders += 1;
        }
    }

    RiftStep result = RiftStep::Advanced;
    for (std::uint32_t tick = 0; tick < config_.decision_interval && result == RiftStep::Advanced; ++tick) {
        const RiftState& s = run.game.state();
        if (s.tick % bots::DECIDE_EVERY == 0) {
            for (std::size_t team = 0; team < TEAMS; ++team) {
                const bots::Jobs plan = scripted[team] ? bots::plan(s, t, static_cast<Team>(team), styles_[g * TEAMS + team]) : bots::Jobs{};
                for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
                    const std::size_t seat = team * TEAM_SIZE + i;
                    if (control_[first_seat + seat] == Control::Orders) {
                        bots::shop(s, t, static_cast<Team>(team), i, run.commands);
                    } else {
                        bots::act(s, t, static_cast<Team>(team), i, jobs[seat].value_or(plan[i]), run.commands);
                    }
                }
            }
        }
        result = run.game.step(run.commands);
        run.commands.clear();
        if (run.game.state().winner != 0) {
            break;
        }
    }

    const RiftState& s = run.game.state();
    const bool failed = result == RiftStep::Failed || result == RiftStep::InvalidCommand;
    const bool cut = s.tick - run.start_tick >= run.length || s.tick >= MAX_TICK;
    ended_[g] = failed ? RiftEnd::Failed : s.winner != 0 ? RiftEnd::Won : cut ? RiftEnd::Truncated : RiftEnd::None;
    if (ended_[g] != RiftEnd::None) {
        write_records(g, final_champions_, final_teams_);
        write_views(g, final_obs_);
        begin(g, run.episode + 1);
    }
    write_records(g, champions_, teams_);
    write_views(g, obs_);
}

void RiftVecEnv::reset() {
    pool_.run([this](std::size_t share) {
        for (std::size_t g = pool_.first_of(share, games_.size()); g < pool_.first_of(share + 1, games_.size()); ++g) {
            begin(g, 0);
            ended_[g] = RiftEnd::None;
            write_records(g, champions_, teams_);
            write_views(g, obs_);
        }
    });
}

void RiftVecEnv::step(std::span<const std::int32_t> actions) {
    pool_.run([this, actions](std::size_t share) {
        for (std::size_t g = pool_.first_of(share, games_.size()); g < pool_.first_of(share + 1, games_.size()); ++g) {
            step_game(g, actions);
        }
    });
}

}  // namespace lanesim::env
