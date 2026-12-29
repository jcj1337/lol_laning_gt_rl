#include "lane_env.hpp"

#include <algorithm>
#include <cstring>

#include "phases.hpp"

namespace lanesim::env {

namespace {

// SplitMix64: a fixed scramble of 64 bits. The draws of an episode are functions of the
// seed, the game's index and the episode's number, so no action changes any draw.
std::uint64_t mix(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

// Keeps the draw of an episode's start apart from the draw of its phases.
constexpr std::uint64_t START_SALT = 0x5354415254424F4BULL;

AgentAction action_of(std::span<const std::int32_t, SEATS * ACTION_HEADS> actions, Team seat) {
    const std::size_t at = std::size_t{seat} * ACTION_HEADS;
    return {.verb = actions[at], .direction = actions[at + 1], .distance = actions[at + 2], .unit = actions[at + 3]};
}

// What a snapshot holds of one game before its states.
struct SavedGame {
    Episode episode;
    std::uint8_t opponent;  // a BotKind, or NO_OPPONENT
    std::uint8_t opponent_timed;
    std::array<std::uint8_t, 6> reserved;  // always 0
};
static_assert(sizeof(SavedGame) == 136 && std::has_unique_object_representations_v<SavedGame>);

constexpr std::uint8_t NO_OPPONENT = 255;

std::span<const std::byte> bytes_of(const State& state) { return std::as_bytes(std::span(&state, 1)); }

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

std::string_view start_error(const State& state, const Ruleset& rules) {
    if (const std::string_view error = state_error(state, rules); !error.empty()) {
        return error;
    }
    if (state.failure != Failure::None) {
        return "a start must be a game that has not failed";
    }
    return {};
}

LaneEnv::LaneEnv(const Ruleset& rules, const EnvConfig& config, std::uint64_t game_index, std::span<const State> starts)
    : game_(rules),
      tuning_(rules.values()),
      config_(config),
      game_index_(game_index),
      starts_(starts),
      history_(std::max(config.observation_delay + 1U, 2U), game_.state()) {
    start_episode(0);
}

void LaneEnv::set_opponent(std::optional<bots::BotKind> kind, bool timed) {
    opponent_ = kind;
    opponent_timed_ = kind.has_value() && timed;
}

void LaneEnv::start_episode(std::uint64_t number) {
    episode_ = Episode{};
    episode_.number = number;
    if (starts_.empty()) {
        game_.reset();
    } else {
        const std::uint64_t draw =
            config_.starts_in_order ? game_index_ + number : mix(mix(mix(config_.seed ^ mix(game_index_)) + number) ^ START_SALT);
        episode_.start_index = static_cast<std::uint32_t>(draw % starts_.size());
        // Every entry passed start_error before this object was built, so the engine takes it.
        static_cast<void>(game_.restore(bytes_of(starts_[episode_.start_index])));
    }
    const State& start = game_.state();
    episode_.start_tick = start.tick;
    for (Team seat = 0; seat < SEATS; ++seat) {
        episode_.start_gold[seat] = start.champions[seat].gold;
        episode_.start_creep_score[seat] = start.champions[seat].creep_score;
        episode_.start_kills[seat] = start.champions[seat].kills;
        episode_.start_gold_spent[seat] = start.champions[seat].gold_spent;
    }
    std::fill(history_.begin(), history_.end(), start);
    draw_phases();
}

void LaneEnv::draw_phases() {
    phases_ = {};
    if (config_.random_phases) {
        // A seat's view is `observation_delay` ticks older than the tick its order takes
        // effect, and it is built at the step's first tick. So the phase cannot exceed the delay.
        const std::uint32_t choices = std::min(config_.decision_interval, config_.observation_delay + 1U);
        const std::uint64_t draw = mix(mix(config_.seed ^ mix(game_index_)) + episode_.number);
        phases_ = {static_cast<std::uint32_t>(draw % choices), static_cast<std::uint32_t>((draw >> 32U) % choices)};
    }
}

// How many ticks after its start the running episode is cut.
std::uint32_t LaneEnv::episode_limit() const {
    if (!config_.stagger_first_episode || episode_.number > 0) {
        return config_.episode_ticks;
    }
    // Scrambled, so that any run of neighbouring games covers the whole range of cut points.
    const std::uint64_t point = mix(config_.seed ^ mix(game_index_ + STAGGER_POINTS)) % STAGGER_POINTS + 1;
    const std::uint64_t limit = std::uint64_t{config_.episode_ticks} * point / STAGGER_POINTS;
    return std::max(static_cast<std::uint32_t>(limit), config_.decision_interval);
}

// The game as it is shown for an order that takes effect at tick `acts_at`: the state
// `observation_delay` ticks before, or the episode's start when that is later.
const State& LaneEnv::delayed(std::uint32_t acts_at) const {
    const std::uint32_t earliest = episode_.start_tick + config_.observation_delay;
    const std::uint32_t seen_tick = acts_at > earliest ? acts_at - config_.observation_delay : episode_.start_tick;
    return history_[seen_tick % history_.size()];
}

const State& LaneEnv::seen_by(Team seat) const { return delayed(game_.state().tick + phases_[seat]); }

// Adds what one tick did to the episode's counts. `ordered` says which seats gave an order
// that the engine took in this tick.
void LaneEnv::count_tick(const State& before, const State& after, const std::array<bool, SEATS>& ordered) {
    for (Team seat = 0; seat < SEATS; ++seat) {
        const Champion& champion = before.champions[seat];
        if (ordered[seat]) {
            episode_.orders_accepted[seat] += 1;
        }
        if (champion.alive == 1 && after.champions[seat].alive == 0) {
            episode_.deaths[seat] += 1;
        }
        const bool was_away = champion.order == Order::Recall && !at_shop(before, tuning_.values, seat);
        if (was_away && after.champions[seat].alive == 1 && at_shop(after, tuning_.values, seat)) {
            episode_.recalls[seat] += 1;
        }
        const Team enemy = enemy_of(seat);
        for (std::size_t slot = 0; slot < MINIONS_PER_TEAM; ++slot) {
            const Minion& was = before.minions[enemy][slot];
            const Minion& is = after.minions[enemy][slot];
            if (was.alive == 0 || (is.alive == 1 && is.serial == was.serial)) {
                continue;
            }
            episode_.enemy_minion_deaths[seat] += 1;
            if (champion.alive == 0) {
                continue;
            }
            // The test the engine makes before a champion's attack begins (champion_attacks
            // in core/combat.cpp), on the state before the tick in which the minion died.
            const EntityRef ref{.serial = was.serial, .kind = RefKind::Minion, .slot = static_cast<std::uint8_t>(slot), .reserved = 0};
            const TargetSpot target = locate_target(before, tuning_, seat, ref);
            const float reach = tuning_.champion_attack_range + tuning_.champion_radius + target.radius;
            if (target.found && distance_squared(champion.pos, target.pos) <= reach * reach) {
                episode_.enemy_minion_deaths_in_range[seat] += 1;
            }
        }
    }
}

// `count_dropped` is false when a view is written a second time, after a load.
void LaneEnv::write_view(std::span<float, SEATS * OBS_SIZE> obs, std::span<float, SEATS * INFO_SIZE> info, bool count_dropped) {
    const State& now = game_.state();
    for (Team seat = 0; seat < SEATS; ++seat) {
        const Dropped dropped = observe(seen_by(seat), now, tuning_, seat, obs.subspan(std::size_t{seat} * OBS_SIZE).first<OBS_SIZE>(), units_[seat]);
        action_mask(now, tuning_, units_[seat], seat, masks_[seat]);
        if (count_dropped && dropped.minions > 0) {
            episode_.views_with_dropped_minions[seat] += 1;
        }
        if (count_dropped && dropped.projectiles > 0) {
            episode_.views_with_dropped_projectiles[seat] += 1;
        }

        const Champion& c = now.champions[seat];
        const std::span<float> row = info.subspan(std::size_t{seat} * INFO_SIZE, INFO_SIZE);
        row[INFO_GOLD] = static_cast<float>(c.gold - episode_.start_gold[seat]) / static_cast<float>(HP_SCALE);
        row[INFO_CREEP_SCORE] = static_cast<float>(c.creep_score - episode_.start_creep_score[seat]);
        row[INFO_KILLS] = static_cast<float>(c.kills - episode_.start_kills[seat]);
        row[INFO_CASTS] = static_cast<float>(episode_.casts[seat]);
        row[INFO_GOLD_SPENT] = static_cast<float>(c.gold_spent - episode_.start_gold_spent[seat]) / static_cast<float>(HP_SCALE);
        row[INFO_SPENDABLE_GOLD] = static_cast<float>(spendable_gold(now, tuning_.values, seat)) / static_cast<float>(HP_SCALE);
        row[INFO_RECALLS] = static_cast<float>(episode_.recalls[seat]);
        row[INFO_XP] = static_cast<float>(c.xp) / static_cast<float>(HP_SCALE);
        row[INFO_LEVEL] = static_cast<float>(c.level);
        row[INFO_HP_SHARE] = static_cast<float>(c.hp) / static_cast<float>(champion_stats(tuning_, c).max_hp);
        row[INFO_DEATHS] = static_cast<float>(episode_.deaths[seat]);
        row[INFO_MASKED_ORDERS] = static_cast<float>(episode_.masked_orders[seat]);
        row[INFO_STALE_ORDERS] = static_cast<float>(episode_.stale_orders[seat]);
        row[INFO_TICKS] = static_cast<float>(now.tick - episode_.start_tick);
        row[INFO_ORDERS_ACCEPTED] = static_cast<float>(episode_.orders_accepted[seat]);
        row[INFO_ENEMY_MINION_DEATHS] = static_cast<float>(episode_.enemy_minion_deaths[seat]);
        row[INFO_ENEMY_MINION_DEATHS_IN_RANGE] = static_cast<float>(episode_.enemy_minion_deaths_in_range[seat]);
        row[INFO_VIEWS_WITH_DROPPED_MINIONS] = static_cast<float>(episode_.views_with_dropped_minions[seat]);
        row[INFO_VIEWS_WITH_DROPPED_PROJECTILES] = static_cast<float>(episode_.views_with_dropped_projectiles[seat]);
        row[INFO_START_INDEX] = static_cast<float>(episode_.start_index);
    }
}

// The masks of the latest view, no reward and no ended episode.
void LaneEnv::write_start(const GameArrays& out) {
    for (Team seat = 0; seat < SEATS; ++seat) {
        std::copy(masks_[seat].begin(), masks_[seat].end(), out.mask.begin() + static_cast<std::ptrdiff_t>(std::size_t{seat} * MASK_SIZE));
    }
    std::fill(out.reward.begin(), out.reward.end(), 0.0f);
    *out.ended = EpisodeEnd::None;
}

void LaneEnv::reset(const GameArrays& out) {
    start_episode(0);
    write_view(out.obs, out.info, true);
    write_start(out);
}

void LaneEnv::step(std::span<const std::int32_t, SEATS * ACTION_HEADS> actions, const GameArrays& out) {
    const std::array<std::int32_t, SEATS> gold_before{game_.state().champions[0].gold, game_.state().champions[1].gold};
    EpisodeEnd ended = EpisodeEnd::None;

    for (std::uint32_t offset = 0; offset < config_.decision_interval && ended == EpisodeEnd::None; ++offset) {
        const State& now = game_.state();
        const std::uint32_t tick_before = now.tick;
        // Filled up to `count`. The rest keeps this placeholder, which is never sent.
        const Command unused{.tag = CommandTag::Stop, .team = 0, .kind = MinionKind::Melee, .target_kind = RefKind::None, .pos = {0.0f, 0.0f}, .serial = 0, .amount = 0};
        std::array<Command, SEATS> commands{unused, unused};
        std::array<bool, SEATS> ordered{};
        std::size_t count = 0;
        for (Team seat = 0; seat < SEATS; ++seat) {
            std::optional<Command> command;
            if (seat == 1 && opponent_) {
                // It knows its own items and gold at once, as an agent does, and sees the rest late.
                if (!opponent_timed_ || phases_[seat] == offset) {
                    command = bots::play(*opponent_, now, opponent_timed_ ? delayed(now.tick) : now, game_.rules().values(), seat);
                }
            } else if (phases_[seat] == offset) {
                const AgentAction action = action_of(actions, seat);
                if (allowed(action, masks_[seat])) {
                    command = decode(action, now, tuning_, seat, units_[seat]);
                } else if (static_cast<Verb>(action.verb) != Verb::Continue) {
                    episode_.masked_orders[seat] += 1;
                }
            }
            if (!command) {
                continue;
            }
            if (command_error(*command, game_.rules(), now).empty()) {
                commands[count++] = *command;
                ordered[seat] = true;
                if (command->tag == CommandTag::CastOrb) {
                    episode_.casts[seat] += 1;
                }
            } else {
                episode_.stale_orders[seat] += 1;
            }
        }

        const StepResult result = game_.step(std::span<const Command>(commands.data(), count));
        if (result == StepResult::Failed) {
            ended = EpisodeEnd::Failed;
        } else if (result == StepResult::InvalidCommand) {
            ended = EpisodeEnd::Refused;
        } else {
            const State& after = game_.state();
            history_[after.tick % history_.size()] = after;
            count_tick(history_[tick_before % history_.size()], after, ordered);
        }
    }

    const State& after = game_.state();
    const std::int32_t lead_change = (after.champions[0].gold - gold_before[0]) - (after.champions[1].gold - gold_before[1]);
    out.reward[0] = static_cast<float>(lead_change) / (static_cast<float>(HP_SCALE) * REWARD_GOLD_SCALE);
    out.reward[1] = -out.reward[0];

    if (ended == EpisodeEnd::None && after.tick - episode_.start_tick >= episode_limit()) {
        ended = EpisodeEnd::Truncated;
    }
    if (ended != EpisodeEnd::None) {
        write_view(out.final_obs, out.final_info, true);
        start_episode(episode_.number + 1);
    }
    write_view(out.obs, out.info, true);
    for (Team seat = 0; seat < SEATS; ++seat) {
        std::copy(masks_[seat].begin(), masks_[seat].end(), out.mask.begin() + static_cast<std::ptrdiff_t>(std::size_t{seat} * MASK_SIZE));
    }
    *out.ended = ended;
}

std::size_t LaneEnv::saved_size() const { return sizeof(SavedGame) + (1 + history_.size()) * sizeof(State); }

void LaneEnv::save(std::span<std::byte> out) const {
    SavedGame saved{};
    saved.episode = episode_;
    saved.opponent = opponent_ ? static_cast<std::uint8_t>(*opponent_) : NO_OPPONENT;
    saved.opponent_timed = static_cast<std::uint8_t>(opponent_timed_);
    std::memcpy(out.data(), &saved, sizeof saved);
    std::memcpy(out.data() + sizeof saved, &game_.state(), sizeof(State));
    std::memcpy(out.data() + sizeof saved + sizeof(State), history_.data(), history_.size() * sizeof(State));
}

std::string_view LaneEnv::saved_error(std::span<const std::byte> saved) const {
    if (saved.size() != saved_size()) {
        return "the snapshot of a game has the wrong size";
    }
    SavedGame head{};
    std::memcpy(&head, saved.data(), sizeof head);
    const bool has_opponent = head.opponent != NO_OPPONENT;
    if ((has_opponent && head.opponent >= bots::BOT_KIND_COUNT) || head.opponent_timed > 1 || (!has_opponent && head.opponent_timed == 1) ||
        head.reserved != std::array<std::uint8_t, 6>{}) {
        return "the snapshot names an opponent that does not exist";
    }
    if (head.episode.start_index >= std::max(starts_.size(), std::size_t{1})) {
        return "the snapshot names a start that the start book does not have";
    }

    const std::span<const std::byte> states = saved.subspan(sizeof head);
    State state{};
    std::memcpy(&state, states.data(), sizeof state);
    if (const std::string_view error = state_error(state, game_.rules()); !error.empty()) {
        return error;
    }
    if (state.tick < head.episode.start_tick) {
        return "the snapshot holds a game that is earlier than the start of its episode";
    }
    const std::size_t own = 1 + state.tick % history_.size();
    if (std::memcmp(states.data(), states.data() + own * sizeof(State), sizeof(State)) != 0) {
        return "the snapshot's history does not hold the game's own state";
    }
    for (std::size_t entry = 1; entry <= history_.size(); ++entry) {
        std::memcpy(&state, states.data() + entry * sizeof(State), sizeof state);
        if (const std::string_view error = state_error(state, game_.rules()); !error.empty()) {
            return error;
        }
    }
    return {};
}

std::string_view LaneEnv::load(std::span<const std::byte> saved, const GameArrays& out) {
    if (const std::string_view error = saved_error(saved); !error.empty()) {
        return error;
    }
    SavedGame head{};
    std::memcpy(&head, saved.data(), sizeof head);
    const std::span<const std::byte> states = saved.subspan(sizeof head);
    if (const std::string_view error = game_.restore(states.first(sizeof(State))); !error.empty()) {
        return error;
    }
    episode_ = head.episode;
    opponent_.reset();
    if (head.opponent != NO_OPPONENT) {
        opponent_ = static_cast<bots::BotKind>(head.opponent);
    }
    opponent_timed_ = head.opponent_timed == 1;
    std::memcpy(history_.data(), states.data() + sizeof(State), history_.size() * sizeof(State));
    draw_phases();
    write_view(out.obs, out.info, false);
    write_start(out);
    return {};
}

}  // namespace lanesim::env
