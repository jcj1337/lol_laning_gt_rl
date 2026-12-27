// The learning interface: what a seat sees, when it sees it, what its actions do, what it
// is paid, and how an episode is cut.
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include <doctest/doctest.h>

#include "bots.hpp"
#include "env_support.hpp"
#include "support.hpp"

using namespace lanesim;
using namespace lanesim::env;
using bots::BotKind;
using env_support::Actions;
using env_support::both;
using env_support::CONTINUE;
using env_support::Output;

namespace {

struct View {
    std::array<float, OBS_SIZE> features{};
    UnitRefs units{};
};

View view_of(const State& state, const Tuning& tuning, Team seat) {
    View view;
    observe(state, state, tuning, seat, view.features, view.units);
    return view;
}

void step_with_bots(Game& game, BotKind team0, BotKind team1) {
    std::vector<Command> commands;
    const BotKind kinds[2] = {team0, team1};
    for (Team team = 0; team < TEAMS; ++team) {
        if (const std::optional<Command> c = bots::decide(kinds[team], game.state(), game.rules().values(), team)) {
            commands.push_back(*c);
        }
    }
    REQUIRE(game.step(commands) == StepResult::Advanced);
}

constexpr std::array<std::int32_t, ACTION_HEADS> MOVE_TO_ENEMY_SIDE{static_cast<std::int32_t>(Verb::Move), 0, 3, 0};

}  // namespace

TEST_CASE("the observation sections fill the vector with no gap and no overlap") {
    std::size_t at = 0;
    for (const ObsSection& section : OBS_SECTIONS) {
        CHECK(section.offset == at);
        at += section.rows * section.width;
    }
    CHECK(at == OBS_SIZE);
}

TEST_CASE("team 1 sees a mirrored game exactly as team 0 sees the game") {
    Game game(support::standard_rules());
    const Tuning tuning(game.rules().values());
    bool saw_minions = false;
    bool saw_projectiles = false;
    for (int t = 0; t < 4500; ++t) {
        step_with_bots(game, BotKind::LastHitter, BotKind::Pusher);
        if (t % 150 != 0) {
            continue;
        }
        const State mirror = mirrored(game.state());
        for (Team seat = 0; seat < TEAMS; ++seat) {
            const View direct = view_of(game.state(), tuning, seat);
            const View reflected = view_of(mirror, tuning, static_cast<Team>(1 - seat));
            CHECK(direct.features == reflected.features);
            for (std::size_t choice = 0; choice < UNIT_CHOICES; ++choice) {
                CHECK(direct.units[choice].kind == reflected.units[choice].kind);
                CHECK(direct.units[choice].serial == reflected.units[choice].serial);
            }
            saw_minions = saw_minions || direct.features[ENEMY_MINIONS_AT] == 1.0f;
            saw_projectiles = saw_projectiles || direct.features[PROJECTILES_AT] == 1.0f;
        }
    }
    CHECK(saw_minions);
    CHECK(saw_projectiles);
}

TEST_CASE("an enemy's move is first seen at the step the delay and the two phases give") {
    constexpr std::uint32_t MOVE_STEP = 3;
    std::set<std::pair<std::uint32_t, std::uint32_t>> phase_pairs;
    for (std::uint64_t seed = 0; seed < 24; ++seed) {
        const EnvConfig config{.decision_interval = 4, .observation_delay = 5, .episode_ticks = 4000, .seed = seed, .random_phases = true};
        REQUIRE(config_error(config).empty());
        LaneEnv env(support::standard_rules(), config, 0);
        Output out;
        env.reset(out.arrays());
        const auto [phase0, phase1] = env.phases();
        phase_pairs.insert({phase0, phase1});
        const float at_rest = out.seat_obs(1, ENEMY_AT + 1);

        // Seat 0's order takes effect in the tick after `ordered_at`, so the game first differs at the next one.
        const std::uint32_t ordered_at = MOVE_STEP * config.decision_interval + phase0;
        std::optional<std::uint32_t> first_seen;
        for (std::uint32_t step = 0; step < 12 && !first_seen; ++step) {
            env.step(both(step == MOVE_STEP ? MOVE_TO_ENEMY_SIDE : CONTINUE, CONTINUE), out.arrays());
            if (out.seat_obs(1, ENEMY_AT + 1) != at_rest) {
                first_seen = step;
            }
        }
        REQUIRE(first_seen);
        // After step s the game is at tick 4 (s + 1), and seat 1 sees tick 4 (s + 1) + phase1 - 5.
        const std::uint32_t seen_tick = (*first_seen + 1) * config.decision_interval + phase1 - config.observation_delay;
        CHECK(seen_tick >= ordered_at + 1);
        CHECK(seen_tick < ordered_at + 1 + config.decision_interval);
    }
    CHECK(phase_pairs.size() >= 4);
}

TEST_CASE("with no delay and no phases a move is seen after the step that ordered it") {
    const EnvConfig config{.decision_interval = 4, .observation_delay = 0, .episode_ticks = 4000, .seed = 0, .random_phases = false};
    LaneEnv env(support::standard_rules(), config, 0);
    Output out;
    env.reset(out.arrays());
    const float at_rest = out.seat_obs(1, ENEMY_AT + 1);
    env.step(both(MOVE_TO_ENEMY_SIDE, CONTINUE), out.arrays());
    CHECK(out.seat_obs(1, ENEMY_AT + 1) != at_rest);
}

TEST_CASE("the reward is the change in the earned-gold difference, and the seats' rewards cancel") {
    const EnvConfig config{.decision_interval = 4, .observation_delay = 5, .episode_ticks = 40'000, .seed = 7, .random_phases = true};
    LaneEnv env(support::standard_rules(), config, 0);
    env.set_opponent(BotKind::LastHitter);
    Output out;
    env.reset(out.arrays());
    support::Rng rng(11);
    double paid = 0.0;
    for (int step = 0; step < 1500; ++step) {
        env.step(both(env_support::random_action(rng), CONTINUE), out.arrays());
        REQUIRE(out.ended == EpisodeEnd::None);
        CHECK(out.reward[0] == -out.reward[1]);
        paid += static_cast<double>(out.reward[0]);
    }
    const double lead = static_cast<double>(out.seat_info(0, INFO_GOLD)) - static_cast<double>(out.seat_info(1, INFO_GOLD));
    CHECK(out.seat_info(1, INFO_GOLD) > 0.0f);
    CHECK(paid * static_cast<double>(REWARD_GOLD_SCALE) == doctest::Approx(lead).epsilon(1e-4));
}

TEST_CASE("a cut episode hands over the view at the cut and starts again") {
    const EnvConfig cut_config{.decision_interval = 4, .observation_delay = 5, .episode_ticks = 40, .seed = 3, .random_phases = false};
    EnvConfig long_config = cut_config;
    long_config.episode_ticks = 4000;
    LaneEnv cut(support::standard_rules(), cut_config, 0);
    LaneEnv uncut(support::standard_rules(), long_config, 0);
    Output cut_out;
    Output uncut_out;
    cut.reset(cut_out.arrays());
    uncut.reset(uncut_out.arrays());
    const auto first_obs = cut_out.obs;

    const Actions actions = both(MOVE_TO_ENEMY_SIDE, MOVE_TO_ENEMY_SIDE);
    for (int step = 0; step < 9; ++step) {
        cut.step(actions, cut_out.arrays());
        uncut.step(actions, uncut_out.arrays());
        CHECK(cut_out.ended == EpisodeEnd::None);
        CHECK(cut_out.obs == uncut_out.obs);
    }
    cut.step(actions, cut_out.arrays());
    uncut.step(actions, uncut_out.arrays());
    CHECK(cut_out.ended == EpisodeEnd::Truncated);
    CHECK(cut_out.final_obs == uncut_out.obs);
    CHECK(cut_out.final_info == uncut_out.info);
    CHECK(cut_out.obs == first_obs);
    CHECK(cut_out.obs != uncut_out.obs);
    CHECK(cut.game().state().tick == 0);
}

TEST_CASE("a dead champion can only continue, and a living one can attack what it sees") {
    Game game(support::rules_from(support::no_waves()));
    const Tuning tuning(game.rules().values());
    support::step_with(game, {support::place_champion(0, -1000.0f, 0.0f), support::place_champion(1, 1000.0f, 0.0f)});

    View view = view_of(game.state(), tuning, 0);
    std::array<std::uint8_t, MASK_SIZE> mask{};
    action_mask(game.state(), view.units, 0, mask);
    CHECK(mask[static_cast<std::size_t>(Verb::Attack)] == 1);
    CHECK(mask[VERBS + UNIT_CHAMPION] == 1);
    CHECK(mask[VERBS + UNIT_TOWER] == 1);
    CHECK(mask[VERBS + 0] == 0);
    CHECK(view.units[UNIT_TOWER].slot == OUTER_TOWER);

    // A champion inside the enemy fountain dies.
    support::step_with(game, {support::place_champion(0, tuning.fountain_x, 0.0f)});
    support::run(game, 2);
    REQUIRE(game.state().champions[0].alive == 0);
    view = view_of(game.state(), tuning, 0);
    action_mask(game.state(), view.units, 0, mask);
    CHECK(mask[static_cast<std::size_t>(Verb::Continue)] == 1);
    for (std::size_t choice = 1; choice < MASK_SIZE; ++choice) {
        CHECK(mask[choice] == 0);
    }
    CHECK(!allowed({.verb = static_cast<std::int32_t>(Verb::Move), .direction = 0, .distance = 0, .unit = 0}, mask));

    // The other seat no longer has a champion to attack.
    view = view_of(game.state(), tuning, 1);
    CHECK(view.units[UNIT_CHAMPION].kind == RefKind::None);
    CHECK(view.features[ENEMY_AT] == 0.0f);
}

TEST_CASE("a move leads toward the enemy side for both seats and stays inside the field") {
    Game game(support::rules_from(support::no_waves()));
    const Tuning tuning(game.rules().values());
    const UnitRefs none{};
    const AgentAction forward{.verb = static_cast<std::int32_t>(Verb::Move), .direction = 0, .distance = 1, .unit = 0};
    const AgentAction backward{.verb = static_cast<std::int32_t>(Verb::Move), .direction = 8, .distance = 3, .unit = 0};
    const AgentAction sideways{.verb = static_cast<std::int32_t>(Verb::Move), .direction = 4, .distance = 3, .unit = 0};

    const Command forward0 = decode(forward, game.state(), tuning, 0, none).value();
    const Command forward1 = decode(forward, game.state(), tuning, 1, none).value();
    CHECK(forward0.pos.x == -tuning.fountain_x + MOVE_DISTANCES[1]);
    CHECK(forward1.pos.x == tuning.fountain_x - MOVE_DISTANCES[1]);
    CHECK(forward0.pos.y == 0.0f);

    CHECK(decode(backward, game.state(), tuning, 0, none).value().pos.x == -tuning.fountain_x);
    CHECK(decode(sideways, game.state(), tuning, 0, none).value().pos.y == tuning.half_width);
    CHECK(decode(sideways, game.state(), tuning, 1, none).value().pos.y == -tuning.half_width);

    for (Team seat = 0; seat < TEAMS; ++seat) {
        for (std::int32_t direction = 0; direction < static_cast<std::int32_t>(DIRECTIONS); ++direction) {
            const AgentAction action{.verb = static_cast<std::int32_t>(Verb::Move), .direction = direction, .distance = 3, .unit = 0};
            CHECK(command_error(decode(action, game.state(), tuning, seat, none).value(), game.rules(), game.state()).empty());
        }
    }
    CHECK(!decode({.verb = static_cast<std::int32_t>(Verb::Continue), .direction = 0, .distance = 0, .unit = 0}, game.state(), tuning, 0, none));
}

TEST_CASE("the first unit choice is the nearest enemy minion, and an order on a minion that died is refused") {
    Game game(support::rules_from(support::durable_minions()));
    const Tuning tuning(game.rules().values());
    support::step_with(game, {support::place_champion(0, -500.0f, 0.0f), support::place(1, MinionKind::Caster, 400.0f, 0.0f),
                              support::place(1, MinionKind::Melee, -100.0f, 0.0f)});
    const View view = view_of(game.state(), tuning, 0);
    REQUIRE(view.units[0].kind == RefKind::Minion);
    const Minion* nearest = find_minion(game.state(), 1, view.units[0]);
    REQUIRE(nearest != nullptr);
    CHECK(nearest->kind == MinionKind::Melee);
    CHECK(view.features[ENEMY_MINIONS_AT + 1] == 1.0f);
    CHECK(view.features[ENEMY_MINIONS_AT + MINION_WIDTH + 2] == 1.0f);
    CHECK(view.features[ENEMY_MINIONS_AT + 2 * MINION_WIDTH] == 0.0f);

    const AgentAction attack{.verb = static_cast<std::int32_t>(Verb::Attack), .direction = 0, .distance = 0, .unit = 0};
    const Command command = decode(attack, game.state(), tuning, 0, view.units).value();
    CHECK(command.serial == nearest->serial);
    CHECK(command_error(command, game.rules(), game.state()).empty());

    support::step_with(game, {support::remove(1, command.serial)});
    CHECK(!command_error(command, game.rules(), game.state()).empty());
}

TEST_CASE("an action the mask forbids is counted and changes nothing") {
    const EnvConfig config{.decision_interval = 4, .observation_delay = 5, .episode_ticks = 4000, .seed = 0, .random_phases = false};
    LaneEnv masked(support::standard_rules(), config, 0);
    LaneEnv idle(support::standard_rules(), config, 0);
    Output masked_out;
    Output idle_out;
    masked.reset(masked_out.arrays());
    idle.reset(idle_out.arrays());
    REQUIRE(masked_out.mask[VERBS + 0] == 0);

    const std::array<std::int32_t, ACTION_HEADS> attack_nothing{static_cast<std::int32_t>(Verb::Attack), 0, 0, 0};
    masked.step(both(attack_nothing, CONTINUE), masked_out.arrays());
    idle.step(both(CONTINUE, CONTINUE), idle_out.arrays());
    CHECK(masked_out.seat_info(0, INFO_MASKED_ORDERS) == 1.0f);
    CHECK(idle_out.seat_info(0, INFO_MASKED_ORDERS) == 0.0f);
    CHECK(masked.game().digest() == idle.game().digest());
}

TEST_CASE("a controller inside the environment plays the game it plays when driven directly") {
    const EnvConfig config{.decision_interval = 4, .observation_delay = 5, .episode_ticks = 40'000, .seed = 5, .random_phases = true};
    LaneEnv env(support::standard_rules(), config, 0);
    env.set_opponent(BotKind::LastHitter);
    Output out;
    env.reset(out.arrays());
    Game direct(support::standard_rules());
    for (int step = 0; step < 1200; ++step) {
        env.step(both(CONTINUE, CONTINUE), out.arrays());
        for (std::uint32_t tick = 0; tick < config.decision_interval; ++tick) {
            step_with_bots(direct, BotKind::Still, BotKind::LastHitter);
        }
    }
    CHECK(env.game().digest() == direct.digest());
    CHECK(out.seat_info(1, INFO_CREEP_SCORE) > 0.0f);
}

TEST_CASE("two environments given the same seed and actions agree at every step") {
    const EnvConfig config{.decision_interval = 4, .observation_delay = 5, .episode_ticks = 2000, .seed = 9, .random_phases = true};
    LaneEnv first(support::standard_rules(), config, 2);
    LaneEnv second(support::standard_rules(), config, 2);
    Output first_out;
    Output second_out;
    first.reset(first_out.arrays());
    second.reset(second_out.arrays());
    support::Rng rng(21);
    int cuts = 0;
    for (int step = 0; step < 1200; ++step) {
        const Actions actions = both(env_support::random_action(rng), env_support::random_action(rng));
        first.step(actions, first_out.arrays());
        second.step(actions, second_out.arrays());
        REQUIRE(first_out.obs == second_out.obs);
        REQUIRE(first_out.mask == second_out.mask);
        REQUIRE(first_out.reward == second_out.reward);
        REQUIRE(first_out.ended != EpisodeEnd::Failed);
        REQUIRE(first_out.ended != EpisodeEnd::Refused);
        cuts += first_out.ended == EpisodeEnd::Truncated ? 1 : 0;
    }
    CHECK(cuts == 2);
    CHECK(first.game().digest() == second.game().digest());
}

TEST_CASE("a configuration outside the allowed ranges is refused") {
    CHECK(config_error({}).empty());
    CHECK(!config_error({.decision_interval = 0}).empty());
    CHECK(!config_error({.decision_interval = 4, .observation_delay = 31}).empty());
    CHECK(!config_error({.decision_interval = 8, .observation_delay = 5, .episode_ticks = 4}).empty());
}
