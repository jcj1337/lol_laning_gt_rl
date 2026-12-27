#include "lane_env.hpp"

#include <algorithm>

#include "phases.hpp"

namespace lanesim::env {

namespace {

// SplitMix64: a fixed scramble of 64 bits. The phases of an episode are a function of the
// seed, the game's index and the episode's number, so no action changes any draw.
std::uint64_t mix(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

AgentAction action_of(std::span<const std::int32_t, SEATS * ACTION_HEADS> actions, Team seat) {
    const std::size_t at = std::size_t{seat} * ACTION_HEADS;
    return {.verb = actions[at], .direction = actions[at + 1], .distance = actions[at + 2], .unit = actions[at + 3]};
}

}  // namespace

std::string_view config_error(const EnvConfig& config) {
    if (config.decision_interval < 1 || config.decision_interval > MAX_DECISION_INTERVAL) {
        return "the decision interval must be from 1 to 30 ticks";
    }
    if (config.observation_delay > MAX_OBSERVATION_DELAY) {
        return "the observation delay must be from 0 to 30 ticks";
    }
    if (config.episode_ticks < config.decision_interval || config.episode_ticks >= MAX_TICK) {
        return "an episode must last at least one step and end before the engine's tick limit";
    }
    return {};
}

LaneEnv::LaneEnv(const Ruleset& rules, const EnvConfig& config, std::uint64_t game_index)
    : game_(rules), tuning_(rules.values()), config_(config), game_index_(game_index), history_(config.observation_delay + 1U, game_.state()) {
    start_episode();
}

void LaneEnv::start_episode() {
    game_.reset();
    std::fill(history_.begin(), history_.end(), game_.state());
    deaths_ = {};
    masked_orders_ = {};
    stale_orders_ = {};
    phases_ = {};
    if (config_.random_phases) {
        // A seat's view is `observation_delay` ticks older than the tick its order takes
        // effect, and it is built at the step's first tick. So the phase cannot exceed the delay.
        const std::uint32_t choices = std::min(config_.decision_interval, config_.observation_delay + 1U);
        const std::uint64_t draw = mix(mix(config_.seed ^ mix(game_index_)) + episode_);
        phases_ = {static_cast<std::uint32_t>(draw % choices), static_cast<std::uint32_t>((draw >> 32U) % choices)};
    }
}

// The tick at which the running episode is cut.
std::uint32_t LaneEnv::episode_limit() const {
    if (!config_.stagger_first_episode || episode_ > 0) {
        return config_.episode_ticks;
    }
    // Scrambled, so that any run of neighbouring games covers the whole range of cut points.
    const std::uint64_t point = mix(config_.seed ^ mix(game_index_ + STAGGER_POINTS)) % STAGGER_POINTS + 1;
    const std::uint64_t limit = std::uint64_t{config_.episode_ticks} * point / STAGGER_POINTS;
    return std::max(static_cast<std::uint32_t>(limit), config_.decision_interval);
}

void LaneEnv::remember() { history_[game_.state().tick % history_.size()] = game_.state(); }

const State& LaneEnv::seen_by(Team seat) const {
    const std::uint32_t acts_at = game_.state().tick + phases_[seat];
    const std::uint32_t seen_tick = acts_at > config_.observation_delay ? acts_at - config_.observation_delay : 0;
    return history_[seen_tick % history_.size()];
}

void LaneEnv::write_view(std::span<float, SEATS * OBS_SIZE> obs, std::span<float, SEATS * INFO_SIZE> info) {
    const State& now = game_.state();
    for (Team seat = 0; seat < SEATS; ++seat) {
        observe(seen_by(seat), now, tuning_, seat, obs.subspan(std::size_t{seat} * OBS_SIZE).first<OBS_SIZE>(), units_[seat]);
        action_mask(now, units_[seat], seat, masks_[seat]);

        const Champion& c = now.champions[seat];
        const std::span<float> row = info.subspan(std::size_t{seat} * INFO_SIZE, INFO_SIZE);
        row[INFO_GOLD] = static_cast<float>(c.gold) / static_cast<float>(HP_SCALE);
        row[INFO_CREEP_SCORE] = static_cast<float>(c.creep_score);
        row[INFO_XP] = static_cast<float>(c.xp) / static_cast<float>(HP_SCALE);
        row[INFO_LEVEL] = static_cast<float>(c.level);
        row[INFO_HP_SHARE] = static_cast<float>(c.hp) / static_cast<float>(tuning_.champion[c.level].max_hp);
        row[INFO_DEATHS] = static_cast<float>(deaths_[seat]);
        row[INFO_MASKED_ORDERS] = static_cast<float>(masked_orders_[seat]);
        row[INFO_STALE_ORDERS] = static_cast<float>(stale_orders_[seat]);
        row[INFO_TICKS] = static_cast<float>(now.tick);
    }
}

void LaneEnv::reset(const GameArrays& out) {
    episode_ = 0;
    start_episode();
    write_view(out.obs, out.info);
    for (Team seat = 0; seat < SEATS; ++seat) {
        std::copy(masks_[seat].begin(), masks_[seat].end(), out.mask.begin() + static_cast<std::ptrdiff_t>(std::size_t{seat} * MASK_SIZE));
    }
    std::fill(out.reward.begin(), out.reward.end(), 0.0f);
    *out.ended = EpisodeEnd::None;
}

void LaneEnv::step(std::span<const std::int32_t, SEATS * ACTION_HEADS> actions, const GameArrays& out) {
    const std::array<std::int32_t, SEATS> gold_before{game_.state().champions[0].gold, game_.state().champions[1].gold};
    EpisodeEnd ended = EpisodeEnd::None;

    for (std::uint32_t offset = 0; offset < config_.decision_interval && ended == EpisodeEnd::None; ++offset) {
        const State& now = game_.state();
        // Filled up to `count`. The rest keeps this placeholder, which is never sent.
        const Command unused{.tag = CommandTag::Stop, .team = 0, .kind = MinionKind::Melee, .target_kind = RefKind::None, .pos = {0.0f, 0.0f}, .serial = 0, .amount = 0};
        std::array<Command, SEATS> commands{unused, unused};
        std::size_t count = 0;
        for (Team seat = 0; seat < SEATS; ++seat) {
            std::optional<Command> command;
            if (seat == 1 && opponent_) {
                command = bots::decide(*opponent_, now, game_.rules().values(), seat);
            } else if (phases_[seat] == offset) {
                const AgentAction action = action_of(actions, seat);
                if (!allowed(action, masks_[seat])) {
                    masked_orders_[seat] += static_cast<Verb>(action.verb) != Verb::Continue ? 1U : 0U;
                } else {
                    command = decode(action, now, tuning_, seat, units_[seat]);
                }
            }
            if (!command) {
                continue;
            }
            if (command_error(*command, game_.rules(), now).empty()) {
                commands[count++] = *command;
            } else {
                stale_orders_[seat] += 1;
            }
        }

        const std::array<std::uint8_t, SEATS> alive_before{now.champions[0].alive, now.champions[1].alive};
        const StepResult result = game_.step(std::span<const Command>(commands.data(), count));
        if (result == StepResult::Failed) {
            ended = EpisodeEnd::Failed;
        } else if (result == StepResult::InvalidCommand) {
            ended = EpisodeEnd::Refused;
        } else {
            remember();
            for (Team seat = 0; seat < SEATS; ++seat) {
                if (alive_before[seat] == 1 && game_.state().champions[seat].alive == 0) {
                    deaths_[seat] += 1;
                }
            }
        }
    }

    const State& after = game_.state();
    const std::int32_t lead_change = (after.champions[0].gold - gold_before[0]) - (after.champions[1].gold - gold_before[1]);
    out.reward[0] = static_cast<float>(lead_change) / (static_cast<float>(HP_SCALE) * REWARD_GOLD_SCALE);
    out.reward[1] = -out.reward[0];

    if (ended == EpisodeEnd::None && after.tick >= episode_limit()) {
        ended = EpisodeEnd::Truncated;
    }
    if (ended != EpisodeEnd::None) {
        write_view(out.final_obs, out.final_info);
        episode_ += 1;
        start_episode();
    }
    write_view(out.obs, out.info);
    for (Team seat = 0; seat < SEATS; ++seat) {
        std::copy(masks_[seat].begin(), masks_[seat].end(), out.mask.begin() + static_cast<std::ptrdiff_t>(std::size_t{seat} * MASK_SIZE));
    }
    *out.ended = ended;
}

}  // namespace lanesim::env
