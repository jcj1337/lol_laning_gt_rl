// The learning interface: what a seat sees, when it sees it, what its actions do, what it
// is paid, and how an episode is cut.
#include <algorithm>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include <doctest/doctest.h>

#include "bots.hpp"
#include "env_support.hpp"
#include "phases.hpp"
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
        if (const std::optional<Command> c = bots::play(kinds[team], game.state(), game.state(), game.rules().values(), team)) {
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
    bool saw_area = false;
    for (int t = 0; t < 4500; ++t) {
        step_with_bots(game, BotKind::Harasser, BotKind::Pusher);
        if (t % 150 != 0 && game.state().areas[0].alive == 0) {
            continue;
        }
        const State mirror = mirrored(game.state());
        for (Team seat = 0; seat < TEAMS; ++seat) {
            const View direct = view_of(game.state(), tuning, seat);
            const View reflected = view_of(mirror, tuning, static_cast<Team>(1 - seat));
            CHECK(direct.features == reflected.features);
            for (std::size_t choice = 0; choice < UNIT_CHOICES; ++choice) {
                CHECK(direct.units[choice].ref.kind == reflected.units[choice].ref.kind);
                CHECK(direct.units[choice].ref.serial == reflected.units[choice].ref.serial);
            }
            saw_minions = saw_minions || direct.features[ENEMY_MINIONS_AT] == 1.0f;
            saw_projectiles = saw_projectiles || direct.features[PROJECTILES_AT] == 1.0f;
            saw_area = saw_area || direct.features[AREAS_AT + AREA_WIDTH] == 1.0f;
        }
    }
    CHECK(saw_minions);
    CHECK(saw_projectiles);
    CHECK(saw_area);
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

TEST_CASE("a dead champion can only continue or buy, and a living one can attack what it sees") {
    Game game(support::rules_from(support::no_waves()));
    const Tuning tuning(game.rules().values());
    support::step_with(game, {support::place_champion(0, -1000.0f, 0.0f), support::place_champion(1, 1000.0f, 0.0f)});

    View view = view_of(game.state(), tuning, 0);
    std::array<std::uint8_t, MASK_SIZE> mask{};
    action_mask(game.state(), tuning, view.units, 0, mask);
    CHECK(mask[static_cast<std::size_t>(Verb::Attack)] == 1);
    CHECK(mask[VERBS + UNIT_CHAMPION] == 1);
    CHECK(mask[VERBS + UNIT_TOWER] == 1);
    CHECK(mask[VERBS + 0] == 0);
    CHECK(view.units[UNIT_TOWER].ref.slot == OUTER_TOWER);

    // A champion inside the enemy fountain dies.
    support::step_with(game, {support::place_champion(0, tuning.fountain_x, 0.0f)});
    support::run(game, 2);
    REQUIRE(game.state().champions[0].alive == 0);
    view = view_of(game.state(), tuning, 0);
    action_mask(game.state(), tuning, view.units, 0, mask);
    CHECK(mask[static_cast<std::size_t>(Verb::Continue)] == 1);
    for (std::size_t choice = 1; choice < MASK_SIZE; ++choice) {
        // With 500 gold it can pay for the five items that cost at most that.
        const bool affordable = choice >= static_cast<std::size_t>(Verb::BuyFirst) && choice < static_cast<std::size_t>(Verb::BuyFirst) + 5;
        CHECK(mask[choice] == (affordable ? 1 : 0));
    }
    CHECK(!allowed({.verb = static_cast<std::int32_t>(Verb::Move), .direction = 0, .distance = 0, .unit = 0}, mask));

    // The other seat no longer has a champion to attack.
    view = view_of(game.state(), tuning, 1);
    CHECK(view.units[UNIT_CHAMPION].ref.kind == RefKind::None);
    CHECK(view.features[ENEMY_AT] == 0.0f);
}

TEST_CASE("an agent buys with one verb per item, sees its own purchase at once and the enemy's after the delay") {
    const EnvConfig config{.decision_interval = 4, .observation_delay = 5, .episode_ticks = 40'000, .seed = 1, .random_phases = false};
    LaneEnv env(support::standard_rules(), config, 0);
    Output out;
    env.reset(out.arrays());
    constexpr std::size_t RING = 4;
    const std::array<std::int32_t, ACTION_HEADS> buy_ring{static_cast<std::int32_t>(Verb::BuyFirst) + static_cast<std::int32_t>(RING), 0, 0, 0};
    CHECK(out.obs[INVENTORY_AT] == 0.5f);
    env.step(both(buy_ring, CONTINUE), out.arrays());
    CHECK(env.game().state().champions[0].items[RING] == 1);
    CHECK(out.obs[INVENTORY_AT] == 0.1f);
    CHECK(out.obs[INVENTORY_AT + 1 + RING] == 1.0f);
    CHECK(out.obs[OBS_SIZE + ENEMY_ITEMS_AT + RING] == 0.0f);  // the other seat sees tick 0 still
    CHECK(out.seat_info(0, INFO_GOLD_SPENT) == 400.0f);
    CHECK(out.seat_info(0, INFO_SPENDABLE_GOLD) == 100.0f);
    CHECK(out.reward[0] == 0.0f);  // spending is not losing
    env.step(both(buy_ring, CONTINUE), out.arrays());
    CHECK(out.seat_info(0, INFO_MASKED_ORDERS) == 1.0f);  // one ring is all it may own
    CHECK(out.obs[OBS_SIZE + ENEMY_ITEMS_AT + RING] == 1.0f);
}

TEST_CASE("a recall that ends at the fountain is counted, and one that is broken off is not") {
    const EnvConfig config{.decision_interval = 4, .observation_delay = 5, .episode_ticks = 40'000, .seed = 1, .random_phases = false};
    Game away(support::rules_from(support::no_waves()));
    support::step_with(away, {support::place_champion(0, -1000.0f, 0.0f), support::place_champion(1, 1000.0f, 0.0f)});
    const std::vector<State> starts{away.state()};
    LaneEnv env(support::rules_from(support::no_waves()), config, 0, starts);
    Output out;
    env.reset(out.arrays());
    const std::array<std::int32_t, ACTION_HEADS> recall{static_cast<std::int32_t>(Verb::Recall), 0, 0, 0};
    const std::array<std::int32_t, ACTION_HEADS> stop{static_cast<std::int32_t>(Verb::Stop), 0, 0, 0};
    env.step(both(recall, recall), out.arrays());
    env.step(both(CONTINUE, stop), out.arrays());
    for (int step = 0; step < 100; ++step) {
        env.step(both(CONTINUE, CONTINUE), out.arrays());
    }
    CHECK(out.seat_info(0, INFO_RECALLS) == 1.0f);
    CHECK(out.seat_info(1, INFO_RECALLS) == 0.0f);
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
    REQUIRE(view.units[0].ref.kind == RefKind::Minion);
    const Minion* nearest = find_minion(game.state(), 1, view.units[0].ref);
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

TEST_CASE("a cast is aimed where a unit was seen, is pulled back into range, and is masked while it cannot be made") {
    Game game(support::rules_from(support::no_waves()));
    const Tuning tuning(game.rules().values());
    support::step_with(game, {support::place_champion(0, -300.0f, 0.0f), support::place_champion(1, 300.0f, 0.0f)});
    const View view = view_of(game.state(), tuning, 0);
    std::array<std::uint8_t, MASK_SIZE> mask{};
    action_mask(game.state(), tuning, view.units, 0, mask);
    const AgentAction at_champion{.verb = static_cast<std::int32_t>(Verb::CastAtUnit), .direction = 0, .distance = 0, .unit = UNIT_CHAMPION};
    CHECK(allowed(at_champion, mask));

    // The enemy walks on after it was seen. The cast still goes to where it was seen.
    support::step_with(game, {support::move(1, 300.0f, 500.0f)});
    support::run(game, 5);
    const Command cast = decode(at_champion, game.state(), tuning, 0, view.units).value();
    CHECK(cast.pos.x == 300.0f);
    CHECK(cast.pos.y == 0.0f);

    for (Team seat = 0; seat < TEAMS; ++seat) {
        for (std::int32_t direction = 0; direction < static_cast<std::int32_t>(DIRECTIONS); ++direction) {
            for (std::int32_t distance = 0; distance < static_cast<std::int32_t>(DISTANCES); ++distance) {
                const AgentAction at_point{.verb = static_cast<std::int32_t>(Verb::CastAtPoint), .direction = direction, .distance = distance, .unit = 0};
                const Command c = decode(at_point, game.state(), tuning, seat, view.units).value();
                CHECK(command_error(c, game.rules(), game.state()).empty());
                // The two seats aim at mirrored points.
                CHECK((c.pos.x - game.state().champions[seat].pos.x) * (seat == 0 ? 1.0f : -1.0f) <= 800.0f);
            }
        }
    }
    const AgentAction far{.verb = static_cast<std::int32_t>(Verb::CastAtPoint), .direction = 0, .distance = 3, .unit = 0};
    CHECK(static_cast<double>(decode(far, game.state(), tuning, 0, view.units).value().pos.x) == doctest::Approx(500.0).epsilon(0.001));

    support::step_with(game, {cast});
    action_mask(game.state(), tuning, view.units, 0, mask);
    CHECK(mask[static_cast<std::size_t>(Verb::CastAtUnit)] == 0);
    CHECK(mask[static_cast<std::size_t>(Verb::CastAtPoint)] == 0);
    CHECK(mask[static_cast<std::size_t>(Verb::Attack)] == 1);
}

TEST_CASE("the enemy's cooldown is not in the observation, and its mark is") {
    Game game(support::rules_from(support::no_waves()));
    const Tuning tuning(game.rules().values());
    support::step_with(game, {support::place_champion(0, -300.0f, 0.0f), support::place_champion(1, 300.0f, 0.0f)});
    support::step_with(game, {support::cast_orb(1, -300.0f, 100.0f)});
    const View view = view_of(game.state(), tuning, 0);
    CHECK(view.features[AREAS_AT] == 0.0f);
    CHECK(view.features[AREAS_AT + AREA_WIDTH] == 1.0f);
    CHECK(static_cast<double>(view.features[AREAS_AT + AREA_WIDTH + 1]) == doctest::Approx(0.0));
    CHECK(static_cast<double>(view.features[AREAS_AT + AREA_WIDTH + 2]) == doctest::Approx(0.1));
    CHECK(static_cast<double>(view.features[AREAS_AT + AREA_WIDTH + 3]) == doctest::Approx(17.0 / 30.0));

    State later = game.state();
    later.champions[1].orb_ready_at += 1000;
    CHECK(view_of(later, tuning, 0).features == view.features);
    CHECK(view_of(later, tuning, 1).features != view_of(game.state(), tuning, 1).features);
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

namespace {

// The nearest enemy minion when the mask offers one, otherwise a walk toward the enemy side.
std::array<std::int32_t, ACTION_HEADS> attack_or_advance(const Output& out, std::size_t seat) {
    if (out.seat_mask(seat, VERBS + 0) == 1) {
        return {static_cast<std::int32_t>(Verb::Attack), 0, 0, 0};
    }
    return {static_cast<std::int32_t>(Verb::Move), 0, 1, 0};
}

std::array<float, SEATS> info_of(const Output& out, std::size_t field) { return {out.seat_info(0, field), out.seat_info(1, field)}; }

Digest digest_of(const State& state) { return hash_bytes(std::as_bytes(std::span(&state, 1))); }

}  // namespace

TEST_CASE("two seats that act alike get the same views and the same counts") {
    const EnvConfig config{.decision_interval = 4, .observation_delay = 5, .episode_ticks = 40'000, .seed = 1, .random_phases = false};
    LaneEnv env(support::standard_rules(), config, 0);
    Output out;
    env.reset(out.arrays());
    for (int step = 0; step < 3000; ++step) {
        const auto seat0 = attack_or_advance(out, 0);
        const auto seat1 = attack_or_advance(out, 1);
        REQUIRE(seat0 == seat1);
        env.step(both(seat0, seat1), out.arrays());
        REQUIRE(out.ended == EpisodeEnd::None);
        for (std::size_t field = 0; field < INFO_SIZE; ++field) {
            REQUIRE(out.seat_info(0, field) == out.seat_info(1, field));
        }
        const auto seat1_obs = out.obs.begin() + static_cast<std::ptrdiff_t>(OBS_SIZE);
        REQUIRE(std::equal(out.obs.begin(), seat1_obs, seat1_obs));
    }
    CHECK(out.seat_info(0, INFO_ORDERS_ACCEPTED) > 0.0f);
    CHECK(out.seat_info(0, INFO_CREEP_SCORE) > 0.0f);
    CHECK(out.seat_info(0, INFO_ENEMY_MINION_DEATHS) > out.seat_info(0, INFO_ENEMY_MINION_DEATHS_IN_RANGE));
    CHECK(out.seat_info(0, INFO_ENEMY_MINION_DEATHS_IN_RANGE) >= out.seat_info(0, INFO_CREEP_SCORE));
}

TEST_CASE("an episode begins from an entry of the start book and is cut a full length after it") {
    const Ruleset rules = support::standard_rules();
    const Tuning tuning(rules.values());
    const std::vector<State> starts = env_support::states_of_a_bot_game(rules, {900, 2100, 3300});
    for (const State& start : starts) {
        REQUIRE(start_error(start, rules).empty());
    }
    const EnvConfig config{.decision_interval = 4, .observation_delay = 5, .episode_ticks = 200, .seed = 6, .random_phases = true};
    std::set<std::size_t> used;
    for (std::uint64_t game_index = 0; game_index < 4; ++game_index) {
        LaneEnv env(rules, config, game_index, starts);
        Output out;
        env.reset(out.arrays());
        for (int episode = 0; episode < 6; ++episode) {
            const std::size_t index = static_cast<std::size_t>(out.seat_info(0, INFO_START_INDEX));
            REQUIRE(index < starts.size());
            used.insert(index);
            const State& start = starts[index];
            CHECK(env.game().digest() == digest_of(start));
            CHECK(info_of(out, INFO_TICKS) == std::array<float, SEATS>{0.0f, 0.0f});
            CHECK(info_of(out, INFO_GOLD) == std::array<float, SEATS>{0.0f, 0.0f});
            CHECK(info_of(out, INFO_CREEP_SCORE) == std::array<float, SEATS>{0.0f, 0.0f});
            // Both seats are shown the start itself, and the clock keeps the game's own time.
            for (Team seat = 0; seat < SEATS; ++seat) {
                const View direct = view_of(start, tuning, seat);
                CHECK(std::equal(direct.features.begin(), direct.features.end(), out.obs.begin() + static_cast<std::ptrdiff_t>(seat * OBS_SIZE)));
            }
            CHECK(out.seat_obs(0, CLOCK_AT) > 0.0f);

            for (int step = 0; step < 49; ++step) {
                env.step(both(CONTINUE, CONTINUE), out.arrays());
                REQUIRE(out.ended == EpisodeEnd::None);
            }
            CHECK(out.seat_info(0, INFO_TICKS) == 196.0f);
            CHECK(env.game().state().tick == start.tick + 196);
            env.step(both(CONTINUE, CONTINUE), out.arrays());
            REQUIRE(out.ended == EpisodeEnd::Truncated);
            CHECK(out.seat_final_info(0, INFO_TICKS) == 200.0f);
            CHECK(out.seat_final_info(1, INFO_START_INDEX) == static_cast<float>(index));
        }
    }
    CHECK(used.size() == starts.size());
}

TEST_CASE("a start book read in order gives game g its entry g, then the next one at every episode, whatever the seed") {
    const Ruleset rules = support::standard_rules();
    const std::vector<State> starts = env_support::states_of_a_bot_game(rules, {900, 2100, 3300});
    for (const std::uint64_t seed : {std::uint64_t{6}, std::uint64_t{7}}) {
        const EnvConfig config{.decision_interval = 4, .observation_delay = 5, .episode_ticks = 8, .seed = seed, .random_phases = true, .starts_in_order = true};
        for (std::uint64_t game_index = 0; game_index < 5; ++game_index) {
            LaneEnv env(rules, config, game_index, starts);
            Output out;
            env.reset(out.arrays());
            for (std::uint64_t episode = 0; episode < 7; ++episode) {
                const std::size_t expected = static_cast<std::size_t>((game_index + episode) % starts.size());
                CHECK(out.seat_info(0, INFO_START_INDEX) == static_cast<float>(expected));
                CHECK(env.game().digest() == digest_of(starts[expected]));
                env.step(both(CONTINUE, CONTINUE), out.arrays());
                REQUIRE(out.ended == EpisodeEnd::None);
                env.step(both(CONTINUE, CONTINUE), out.arrays());
                REQUIRE(out.ended == EpisodeEnd::Truncated);
            }
        }
    }
}

TEST_CASE("a start book takes only a running game of its own ruleset") {
    const Ruleset rules = support::standard_rules();
    State start = env_support::states_of_a_bot_game(rules, {300})[0];
    CHECK(start_error(start, rules).empty());
    CHECK(!start_error(start, support::rules_from(support::no_waves())).empty());
    start.failure = Failure::TickLimit;
    CHECK(!start_error(start, rules).empty());
}

TEST_CASE("an enemy minion's death is counted for the seat, and as in range only when the champion could attack it") {
    const Ruleset rules = support::rules_from(support::no_waves_no_upgrades());
    Game scene(rules);
    // Team 1's minion beside team 0's champion, and another far from it beside a caster of team 0.
    support::step_with(scene, {support::place_champion(0, -300.0f, 0.0f), support::place(1, MinionKind::Melee, -100.0f, 0.0f),
                               support::place(1, MinionKind::Melee, 3000.0f, 0.0f), support::place(0, MinionKind::Caster, 2700.0f, 0.0f)});
    std::vector<Command> wounds;
    for (const Minion& m : scene.state().minions[1]) {
        if (m.alive == 1) {
            wounds.push_back(support::damage(1, m.serial, m.hp - 100));
        }
    }
    REQUIRE(wounds.size() == 2);
    REQUIRE(scene.step(wounds) == StepResult::Advanced);
    const std::vector<State> starts{scene.state()};
    REQUIRE(start_error(starts[0], rules).empty());

    const EnvConfig config{.decision_interval = 4, .observation_delay = 5, .episode_ticks = 4000, .seed = 0, .random_phases = false};
    LaneEnv env(rules, config, 0, starts);
    Output out;
    env.reset(out.arrays());
    REQUIRE(out.seat_mask(0, VERBS + 0) == 1);
    env.step(both({static_cast<std::int32_t>(Verb::Attack), 0, 0, 0}, CONTINUE), out.arrays());
    for (int step = 0; step < 60 && out.seat_info(0, INFO_ENEMY_MINION_DEATHS) < 2.0f; ++step) {
        env.step(both(CONTINUE, CONTINUE), out.arrays());
    }
    CHECK(info_of(out, INFO_ENEMY_MINION_DEATHS) == std::array<float, SEATS>{2.0f, 0.0f});
    CHECK(info_of(out, INFO_ENEMY_MINION_DEATHS_IN_RANGE) == std::array<float, SEATS>{1.0f, 0.0f});
    CHECK(info_of(out, INFO_CREEP_SCORE) == std::array<float, SEATS>{1.0f, 0.0f});
    CHECK(info_of(out, INFO_ORDERS_ACCEPTED) == std::array<float, SEATS>{1.0f, 0.0f});
    CHECK(info_of(out, INFO_STALE_ORDERS) == std::array<float, SEATS>{0.0f, 0.0f});
}

TEST_CASE("a view with more units than rows says how many it left out, and the environment counts such views") {
    const Ruleset rules = support::rules_from(support::durable_minions());
    const Tuning tuning(rules.values());
    Game scene(rules);
    std::vector<Command> placed;
    for (int i = 0; i < 20; ++i) {
        const float y = -475.0f + 50.0f * static_cast<float>(i);
        placed.push_back(support::place(0, MinionKind::Caster, -250.0f, y));
        placed.push_back(support::place(1, MinionKind::Caster, 250.0f, -y));
    }
    REQUIRE(scene.step(placed) == StepResult::Advanced);
    for (Team seat = 0; seat < SEATS; ++seat) {
        View view;
        const Dropped dropped = observe(scene.state(), scene.state(), tuning, seat, view.features, view.units);
        CHECK(dropped.minions == 2 * (20 - MINION_ROWS));
        CHECK(dropped.projectiles == 0);
    }

    const std::vector<State> starts{scene.state()};
    const EnvConfig config{.decision_interval = 4, .observation_delay = 5, .episode_ticks = 4000, .seed = 0, .random_phases = false};
    LaneEnv env(rules, config, 0, starts);
    Output out;
    env.reset(out.arrays());
    CHECK(info_of(out, INFO_VIEWS_WITH_DROPPED_MINIONS) == std::array<float, SEATS>{1.0f, 1.0f});
    CHECK(info_of(out, INFO_VIEWS_WITH_DROPPED_PROJECTILES) == std::array<float, SEATS>{0.0f, 0.0f});
    for (int step = 0; step < 100; ++step) {
        env.step(both(CONTINUE, CONTINUE), out.arrays());
    }
    CHECK(info_of(out, INFO_VIEWS_WITH_DROPPED_MINIONS) == std::array<float, SEATS>{101.0f, 101.0f});
    CHECK(out.seat_info(0, INFO_VIEWS_WITH_DROPPED_PROJECTILES) > 0.0f);
    CHECK(out.seat_info(0, INFO_VIEWS_WITH_DROPPED_PROJECTILES) < 101.0f);
    CHECK(out.seat_info(0, INFO_VIEWS_WITH_DROPPED_PROJECTILES) == out.seat_info(1, INFO_VIEWS_WITH_DROPPED_PROJECTILES));
}

TEST_CASE("a timed controller with no delay and a decision on every tick plays the untimed controller's game") {
    const EnvConfig config{.decision_interval = 1, .observation_delay = 0, .episode_ticks = 40'000, .seed = 5, .random_phases = true};
    LaneEnv untimed(support::standard_rules(), config, 0);
    LaneEnv timed(support::standard_rules(), config, 0);
    untimed.set_opponent(BotKind::LastHitter);
    timed.set_opponent(BotKind::LastHitter, true);
    Output untimed_out;
    Output timed_out;
    untimed.reset(untimed_out.arrays());
    timed.reset(timed_out.arrays());
    for (int step = 0; step < 4800; ++step) {
        untimed.step(both(CONTINUE, CONTINUE), untimed_out.arrays());
        timed.step(both(CONTINUE, CONTINUE), timed_out.arrays());
    }
    CHECK(timed.game().digest() == untimed.game().digest());
    CHECK(timed_out.info == untimed_out.info);
    CHECK(timed_out.seat_info(1, INFO_CREEP_SCORE) > 0.0f);
}

TEST_CASE("a timed controller under the default delay plays another game, and its late orders are counted as stale") {
    const EnvConfig config{.decision_interval = 4, .observation_delay = 5, .episode_ticks = 40'000, .seed = 5, .random_phases = true};
    LaneEnv untimed(support::standard_rules(), config, 0);
    LaneEnv timed(support::standard_rules(), config, 0);
    untimed.set_opponent(BotKind::LastHitter);
    timed.set_opponent(BotKind::LastHitter, true);
    Output untimed_out;
    Output timed_out;
    untimed.reset(untimed_out.arrays());
    timed.reset(timed_out.arrays());
    for (int step = 0; step < 3000; ++step) {
        untimed.step(both(CONTINUE, CONTINUE), untimed_out.arrays());
        timed.step(both(CONTINUE, CONTINUE), timed_out.arrays());
        REQUIRE(timed_out.ended == EpisodeEnd::None);
        REQUIRE(state_error(timed.game().state(), timed.game().rules()).empty());
    }
    CHECK(timed.game().digest() != untimed.game().digest());
    CHECK(timed_out.seat_info(1, INFO_CREEP_SCORE) > 0.0f);
    CHECK(timed_out.seat_info(1, INFO_STALE_ORDERS) > 0.0f);
    CHECK(untimed_out.seat_info(1, INFO_STALE_ORDERS) == 0.0f);
    // An untimed controller may order on every tick, a timed one at most once per step.
    CHECK(timed_out.seat_info(1, INFO_ORDERS_ACCEPTED) + timed_out.seat_info(1, INFO_STALE_ORDERS) <= 3000.0f);
    MESSAGE("creep score of the last hitter after 400 s: untimed " << untimed_out.seat_info(1, INFO_CREEP_SCORE) << ", timed "
                                                                 << timed_out.seat_info(1, INFO_CREEP_SCORE) << ", stale orders "
                                                                 << timed_out.seat_info(1, INFO_STALE_ORDERS));
}

// The two tests above cannot tell a controller that keeps its seat's phase from one that
// ignores it. Here the same controller is driven by hand through a plain game: once per
// step, on the tick of seat 1's phase, from the state `observation_delay` ticks before
// that tick, and with an order dropped when the engine would refuse it now.
TEST_CASE("a timed controller decides on the tick of its seat's phase, from the game as it was a delay before that tick") {
    const Ruleset rules = support::standard_rules();
    std::set<std::uint32_t> phases_seen;
    for (std::uint64_t seed = 0; seed < 64 && phases_seen.size() < 4; ++seed) {
        const EnvConfig config{.decision_interval = 4, .observation_delay = 5, .episode_ticks = 40'000, .seed = seed, .random_phases = true};
        LaneEnv env(rules, config, 0);
        env.set_opponent(BotKind::LastHitter, true);
        Output out;
        env.reset(out.arrays());
        const std::uint32_t phase = env.phases()[1];
        if (!phases_seen.insert(phase).second) {
            continue;
        }
        CAPTURE(phase);

        Game direct(rules);
        // The state after each of the latest ticks, by tick modulo the size.
        std::vector<State> history(config.observation_delay + 1, direct.state());
        float accepted = 0.0f;
        float stale = 0.0f;
        for (int step = 0; step < 2000; ++step) {
            env.step(both(CONTINUE, CONTINUE), out.arrays());
            REQUIRE(out.ended == EpisodeEnd::None);
            for (std::uint32_t offset = 0; offset < config.decision_interval; ++offset) {
                const std::uint32_t tick = direct.state().tick;
                std::vector<Command> commands;
                if (offset == phase) {
                    const std::uint32_t seen_tick = tick > config.observation_delay ? tick - config.observation_delay : 0;
                    const std::optional<Command> command =
                        bots::play(BotKind::LastHitter, direct.state(), history[seen_tick % history.size()], rules.values(), 1);
                    if (command && command_error(*command, rules, direct.state()).empty()) {
                        commands.push_back(*command);
                        accepted += 1.0f;
                    } else if (command) {
                        stale += 1.0f;
                    }
                }
                REQUIRE(direct.step(commands) == StepResult::Advanced);
                history[direct.state().tick % history.size()] = direct.state();
            }
            REQUIRE(env.game().digest() == direct.digest());
        }
        CHECK(out.seat_info(1, INFO_ORDERS_ACCEPTED) == accepted);
        CHECK(out.seat_info(1, INFO_STALE_ORDERS) == stale);
        CHECK(out.seat_info(1, INFO_CREEP_SCORE) > 0.0f);
        CHECK(stale > 0.0f);
    }
    CHECK(phases_seen == std::set<std::uint32_t>{0, 1, 2, 3});
}

// A view is counted when it is first written. A load writes the latest view a second time
// and must not count it again.
TEST_CASE("loading a saved game does not count its latest view a second time") {
    const Ruleset rules = support::rules_from(support::durable_minions());
    Game scene(rules);
    std::vector<Command> placed;
    for (int i = 0; i < 20; ++i) {
        const float y = -475.0f + 50.0f * static_cast<float>(i);
        placed.push_back(support::place(0, MinionKind::Caster, -250.0f, y));
        placed.push_back(support::place(1, MinionKind::Caster, 250.0f, -y));
    }
    REQUIRE(scene.step(placed) == StepResult::Advanced);
    const std::vector<State> starts{scene.state()};
    const EnvConfig config{.decision_interval = 4, .observation_delay = 5, .episode_ticks = 4000, .seed = 0, .random_phases = false};

    LaneEnv saved(rules, config, 0, starts);
    Output saved_out;
    saved.reset(saved_out.arrays());
    for (int step = 0; step < 30; ++step) {
        saved.step(both(CONTINUE, CONTINUE), saved_out.arrays());
    }
    REQUIRE(info_of(saved_out, INFO_VIEWS_WITH_DROPPED_MINIONS) == std::array<float, SEATS>{31.0f, 31.0f});
    REQUIRE(saved_out.seat_info(0, INFO_VIEWS_WITH_DROPPED_PROJECTILES) > 0.0f);
    std::vector<std::byte> bytes(saved.saved_size());
    saved.save(bytes);

    LaneEnv loaded(rules, config, 0, starts);
    Output loaded_out;
    loaded.reset(loaded_out.arrays());
    REQUIRE(loaded.load(bytes, loaded_out.arrays()).empty());
    CHECK(loaded_out.info == saved_out.info);
    CHECK(loaded.episode().views_with_dropped_minions == saved.episode().views_with_dropped_minions);
    CHECK(loaded.episode().views_with_dropped_projectiles == saved.episode().views_with_dropped_projectiles);
    // Loading the same bytes again changes nothing either.
    REQUIRE(loaded.load(bytes, loaded_out.arrays()).empty());
    CHECK(loaded_out.info == saved_out.info);
    for (int step = 0; step < 10; ++step) {
        saved.step(both(CONTINUE, CONTINUE), saved_out.arrays());
        loaded.step(both(CONTINUE, CONTINUE), loaded_out.arrays());
    }
    CHECK(loaded_out.info == saved_out.info);
    CHECK(info_of(loaded_out, INFO_VIEWS_WITH_DROPPED_MINIONS) == std::array<float, SEATS>{41.0f, 41.0f});
}

// The environment decides "in range" with its own copy of the reach test, because the
// engine's is private to core/combat.cpp. This test ties the two together by what they do.
// An enemy minion stands still in a fight and dies there, and a champion stands at a chosen
// distance from it. The death must be counted as in range exactly when the engine lets
// that champion begin an attack on that minion from where it stands. A change of the
// engine's rule that the environment does not follow makes the two disagree at some distance.
TEST_CASE("a death is counted as in range exactly where the engine lets the champion attack without walking") {
    const Ruleset rules = support::rules_from(support::no_waves_no_upgrades());
    const EnvConfig config{.decision_interval = 1, .observation_delay = 0, .episode_ticks = 4000, .seed = 0, .random_phases = false};
    for (const MinionKind kind : {MinionKind::Melee, MinionKind::Caster, MinionKind::Siege}) {
        CAPTURE(static_cast<int>(kind));
        Game fight(rules);
        support::step_with(fight, {support::place(1, kind, 0.0f, 0.0f), support::place(0, MinionKind::Melee, -150.0f, 60.0f),
                                   support::place(0, MinionKind::Melee, -150.0f, 0.0f), support::place(0, MinionKind::Melee, -150.0f, -60.0f)});
        support::run(fight, 150);
        const Minion* settled = nullptr;
        for (const Minion& m : fight.state().minions[1]) {
            if (m.alive == 1) {
                settled = &m;
            }
        }
        REQUIRE(settled != nullptr);
        const std::uint32_t serial = settled->serial;
        const Vec2 spot = settled->pos;
        const std::int32_t hp = settled->hp;
        const State fighting = fight.state();

        int in_range_count = 0;
        int out_of_range_count = 0;
        int disagreements = 0;
        float first_disagreement = 0.0f;
        // Half units from 560 to 760 between the centres: the reach is in between for every kind.
        for (int half_units = 1120; half_units <= 1520; ++half_units) {
            const float apart = static_cast<float>(half_units) / 2.0f;
            Game scene(rules);
            REQUIRE(scene.restore(std::as_bytes(std::span(&fighting, 1))).empty());
            support::step_with(scene, {support::place_champion(0, spot.x - apart, spot.y), support::damage(1, serial, hp - 100)});
            const std::vector<State> starts{scene.state()};
            const Vec2 stands = starts[0].champions[0].pos;
            REQUIRE(support::minion(starts[0], 1, serial) != nullptr);

            Game ordered(rules);
            REQUIRE(ordered.restore(std::as_bytes(std::span(starts.data(), 1))).empty());
            support::step_with(ordered, {support::attack_minion(0, serial)});
            const Champion& attacker = ordered.state().champions[0];
            const bool begins = attacker.action == Action::WindingUp && attacker.pos.x == stands.x && attacker.pos.y == stands.y;

            LaneEnv env(rules, config, 0, starts);
            Output out;
            env.reset(out.arrays());
            for (int step = 0; step < 300 && out.seat_info(0, INFO_ENEMY_MINION_DEATHS) == 0.0f; ++step) {
                const Minion* before = support::minion(env.game().state(), 1, serial);
                REQUIRE(before != nullptr);
                REQUIRE((before->pos.x == spot.x && before->pos.y == spot.y));
                REQUIRE((env.game().state().champions[0].pos.x == stands.x && env.game().state().champions[0].pos.y == stands.y));
                env.step(both(CONTINUE, CONTINUE), out.arrays());
            }
            REQUIRE(out.seat_info(0, INFO_ENEMY_MINION_DEATHS) == 1.0f);
            const bool counted = out.seat_info(0, INFO_ENEMY_MINION_DEATHS_IN_RANGE) == 1.0f;

            in_range_count += counted ? 1 : 0;
            out_of_range_count += counted ? 0 : 1;
            if (counted != begins && disagreements++ == 0) {
                first_disagreement = apart;
            }
        }
        CAPTURE(first_disagreement);
        CHECK(disagreements == 0);
        CHECK(in_range_count > 0);
        CHECK(out_of_range_count > 0);
    }
}
