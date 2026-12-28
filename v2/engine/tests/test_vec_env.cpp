// The batched environment: its arrays do not depend on the number of threads, and
// ThreadSanitizer, which runs this file on Linux, would report shared state between games.
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <vector>

#include <doctest/doctest.h>

#include "env_support.hpp"
#include "support.hpp"
#include "vec_env.hpp"

using namespace lanesim;
using namespace lanesim::env;

namespace {

bool same(std::span<const float> a, std::span<const float> b) { return std::equal(a.begin(), a.end(), b.begin(), b.end()); }

}  // namespace

TEST_CASE("a batch stepped on three threads matches the same batch stepped on one") {
    constexpr std::size_t GAMES = 7;
    const EnvConfig config{.decision_interval = 4, .observation_delay = 5, .episode_ticks = 600, .seed = 4, .random_phases = true};
    const Ruleset rules = support::standard_rules();
    VecEnv one(rules, GAMES, config, 1);
    VecEnv three(rules, GAMES, config, 3);
    for (VecEnv* batch : {&one, &three}) {
        batch->set_opponent(1, bots::BotKind::Pusher);
        batch->set_opponent(5, bots::BotKind::LastHitter);
    }
    CHECK(same(one.obs(), three.obs()));

    support::Rng rng(31);
    std::vector<std::int32_t> actions(GAMES * SEATS * ACTION_HEADS);
    int cuts = 0;
    for (int step = 0; step < 400; ++step) {
        for (std::size_t at = 0; at < actions.size(); at += ACTION_HEADS) {
            const auto action = env_support::random_action(rng);
            std::copy(action.begin(), action.end(), actions.begin() + static_cast<std::ptrdiff_t>(at));
        }
        REQUIRE(one.action_error(actions).empty());
        one.step(actions);
        three.step(actions);
        REQUIRE(same(one.obs(), three.obs()));
        REQUIRE(same(one.reward(), three.reward()));
        REQUIRE(same(one.info(), three.info()));
        REQUIRE(std::equal(one.mask().begin(), one.mask().end(), three.mask().begin()));
        REQUIRE(std::equal(one.ended().begin(), one.ended().end(), three.ended().begin()));
        for (std::size_t g = 0; g < GAMES; ++g) {
            if (one.ended()[g] != EpisodeEnd::None) {
                REQUIRE(one.ended()[g] == EpisodeEnd::Truncated);
                REQUIRE(same(one.final_obs().subspan(g * SEATS * OBS_SIZE, SEATS * OBS_SIZE), three.final_obs().subspan(g * SEATS * OBS_SIZE, SEATS * OBS_SIZE)));
                cuts += 1;
            }
        }
    }
    CHECK(cuts == static_cast<int>(GAMES) * 2);
    for (std::size_t g = 0; g < GAMES; ++g) {
        CHECK(one.game(g).game().digest() == three.game(g).game().digest());
    }
    CHECK(one.game(0).game().digest() != one.game(2).game().digest());
}

TEST_CASE("a staggered batch cuts its first episodes at different points and later ones at full length") {
    constexpr std::size_t GAMES = 16;
    const EnvConfig config{.decision_interval = 4, .observation_delay = 5, .episode_ticks = 6400, .seed = 2, .random_phases = true, .stagger_first_episode = true};
    VecEnv batch(support::standard_rules(), GAMES, config, 2);
    const std::vector<std::int32_t> actions(GAMES * SEATS * ACTION_HEADS, 0);
    std::vector<std::vector<int>> cut_ticks(GAMES);
    for (int step = 0; step < 3200; ++step) {
        batch.step(actions);
        for (std::size_t g = 0; g < GAMES; ++g) {
            if (batch.ended()[g] == EpisodeEnd::Truncated) {
                cut_ticks[g].push_back(static_cast<int>(batch.final_info()[g * SEATS * INFO_SIZE + INFO_TICKS]));
            }
        }
    }
    // A first cut falls on one of 64 evenly spaced points of the 6400 ticks, and the next one 6400 ticks later.
    std::vector<int> first_cuts;
    for (std::size_t g = 0; g < GAMES; ++g) {
        REQUIRE(cut_ticks[g].size() >= 2);
        CHECK(cut_ticks[g][0] % 100 == 0);
        CHECK(cut_ticks[g][0] >= 100);
        CHECK(cut_ticks[g][0] <= 6400);
        CHECK(cut_ticks[g][1] == 6400);
        first_cuts.push_back(cut_ticks[g][0]);
    }
    std::sort(first_cuts.begin(), first_cuts.end());
    const auto distinct = std::unique(first_cuts.begin(), first_cuts.end()) - first_cuts.begin();
    CHECK(distinct >= 8);
    // Both halves of the batch reach into the early and into the late part of the episode.
    for (std::size_t half = 0; half < 2; ++half) {
        int earliest = 6400;
        int latest = 0;
        for (std::size_t g = half * GAMES / 2; g < (half + 1) * GAMES / 2; ++g) {
            earliest = std::min(earliest, cut_ticks[g][0]);
            latest = std::max(latest, cut_ticks[g][0]);
        }
        CHECK(earliest < 3200);
        CHECK(latest > 3200);
    }
}

TEST_CASE("an action array of the wrong size or with a choice out of range is refused") {
    const Ruleset rules = support::standard_rules();
    VecEnv batch(rules, 2, EnvConfig{}, 2);
    std::vector<std::int32_t> actions(2 * SEATS * ACTION_HEADS, 0);
    CHECK(batch.action_error(actions).empty());
    actions[5] = static_cast<std::int32_t>(DIRECTIONS);
    CHECK(!batch.action_error(actions).empty());
    actions[5] = -1;
    CHECK(!batch.action_error(actions).empty());
    actions.pop_back();
    CHECK(!batch.action_error(actions).empty());
}

TEST_CASE("a reset returns a batch to the arrays it started with") {
    const Ruleset rules = support::standard_rules();
    VecEnv batch(rules, 3, EnvConfig{.decision_interval = 4, .observation_delay = 5, .episode_ticks = 4000, .seed = 1, .random_phases = true}, 2);
    const std::vector<float> first(batch.obs().begin(), batch.obs().end());
    std::vector<std::int32_t> actions(3 * SEATS * ACTION_HEADS, 0);
    for (std::size_t at = 0; at < actions.size(); at += ACTION_HEADS) {
        actions[at] = static_cast<std::int32_t>(Verb::Move);
    }
    for (int step = 0; step < 50; ++step) {
        batch.step(actions);
    }
    CHECK(!same(batch.obs(), first));
    batch.reset();
    CHECK(same(batch.obs(), first));
}

namespace {

// Everything a batch shows after one step.
struct Shown {
    std::vector<float> obs;
    std::vector<std::uint8_t> mask;
    std::vector<float> reward;
    std::vector<float> info;
    std::vector<EpisodeEnd> ended;
    // Only the games whose episode the step ended, so that stale rows are not compared.
    std::vector<float> final_obs;
    std::vector<float> final_info;

    bool operator==(const Shown&) const = default;
};

Shown shown_by(const VecEnv& batch) {
    Shown shown{.obs = {batch.obs().begin(), batch.obs().end()},
                .mask = {batch.mask().begin(), batch.mask().end()},
                .reward = {batch.reward().begin(), batch.reward().end()},
                .info = {batch.info().begin(), batch.info().end()},
                .ended = {batch.ended().begin(), batch.ended().end()},
                .final_obs = {},
                .final_info = {}};
    for (std::size_t g = 0; g < batch.games(); ++g) {
        if (batch.ended()[g] != EpisodeEnd::None) {
            const auto obs = batch.final_obs().subspan(g * SEATS * OBS_SIZE, SEATS * OBS_SIZE);
            const auto info = batch.final_info().subspan(g * SEATS * INFO_SIZE, SEATS * INFO_SIZE);
            shown.final_obs.insert(shown.final_obs.end(), obs.begin(), obs.end());
            shown.final_info.insert(shown.final_info.end(), info.begin(), info.end());
        }
    }
    return shown;
}

constexpr std::size_t SAVED_GAMES = 6;
constexpr int SAVED_STEPS = 420;
constexpr int SAVED_AT = 170;
const EnvConfig SAVED_CONFIG{.decision_interval = 4, .observation_delay = 5, .episode_ticks = 600, .seed = 12, .random_phases = true, .stagger_first_episode = true};

std::vector<std::vector<std::int32_t>> random_action_stream(std::uint64_t seed) {
    support::Rng rng(seed);
    std::vector<std::vector<std::int32_t>> stream(SAVED_STEPS, std::vector<std::int32_t>(SAVED_GAMES * SEATS * ACTION_HEADS));
    for (std::vector<std::int32_t>& actions : stream) {
        for (std::size_t at = 0; at < actions.size(); at += ACTION_HEADS) {
            const auto action = env_support::random_action(rng);
            std::copy(action.begin(), action.end(), actions.begin() + static_cast<std::ptrdiff_t>(at));
        }
    }
    return stream;
}

void set_saved_opponents(VecEnv& batch) {
    batch.set_opponent(1, bots::BotKind::Pusher);
    batch.set_opponent(4, bots::BotKind::LastHitter, true);
}

// Steps one batch without a break, and another up to a snapshot that a third, fresh batch
// then continues from. All three must show the same arrays at every step.
void check_a_restored_batch_continues_the_run(const std::vector<State>& starts) {
    const Ruleset rules = support::standard_rules();
    const std::vector<std::vector<std::int32_t>> stream = random_action_stream(41);

    VecEnv unbroken(rules, SAVED_GAMES, SAVED_CONFIG, 1, starts);
    set_saved_opponents(unbroken);
    std::vector<Shown> expected;
    int cuts_before = 0;
    int cuts_after = 0;
    for (int step = 0; step < SAVED_STEPS; ++step) {
        unbroken.step(stream[static_cast<std::size_t>(step)]);
        expected.push_back(shown_by(unbroken));
        for (const EpisodeEnd end : unbroken.ended()) {
            REQUIRE((end == EpisodeEnd::None || end == EpisodeEnd::Truncated));
            if (end == EpisodeEnd::Truncated && step < SAVED_AT) {
                cuts_before += 1;
            } else if (end == EpisodeEnd::Truncated) {
                cuts_after += 1;
            }
        }
    }
    REQUIRE(cuts_before >= static_cast<int>(SAVED_GAMES));
    REQUIRE(cuts_after >= static_cast<int>(SAVED_GAMES));

    VecEnv saved(rules, SAVED_GAMES, SAVED_CONFIG, 3, starts);
    set_saved_opponents(saved);
    for (int step = 0; step < SAVED_AT; ++step) {
        saved.step(stream[static_cast<std::size_t>(step)]);
    }
    const Shown at_save = shown_by(saved);
    REQUIRE(at_save == expected[SAVED_AT - 1]);
    const std::vector<std::byte> snapshot = saved.snapshot();
    CHECK(shown_by(saved) == at_save);
    CHECK(saved.snapshot() == snapshot);

    // A fresh batch: nobody tells it the opponents, and it runs on another number of threads.
    VecEnv resumed(rules, SAVED_GAMES, SAVED_CONFIG, 2, starts);
    REQUIRE(resumed.restore(snapshot).empty());
    CHECK(same(resumed.obs(), saved.obs()));
    CHECK(same(resumed.info(), saved.info()));
    CHECK(std::equal(resumed.mask().begin(), resumed.mask().end(), saved.mask().begin()));
    for (std::size_t g = 0; g < SAVED_GAMES; ++g) {
        CHECK(resumed.reward()[g * SEATS] == 0.0f);
        CHECK(resumed.ended()[g] == EpisodeEnd::None);
    }
    CHECK(resumed.snapshot() == snapshot);

    for (int step = SAVED_AT; step < SAVED_STEPS; ++step) {
        saved.step(stream[static_cast<std::size_t>(step)]);
        resumed.step(stream[static_cast<std::size_t>(step)]);
        REQUIRE(shown_by(saved) == expected[static_cast<std::size_t>(step)]);
        REQUIRE(shown_by(resumed) == expected[static_cast<std::size_t>(step)]);
    }
    for (std::size_t g = 0; g < SAVED_GAMES; ++g) {
        CHECK(resumed.game(g).game().digest() == unbroken.game(g).game().digest());
    }
    MESSAGE("a snapshot holds " << (snapshot.size() / SAVED_GAMES) << " bytes for each game at a delay of 5 ticks");
}

}  // namespace

TEST_CASE("a batch restored from a snapshot continues as the batch that was saved") {
    check_a_restored_batch_continues_the_run({});
}

TEST_CASE("a batch with a start book restored from a snapshot continues as the batch that was saved") {
    check_a_restored_batch_continues_the_run(env_support::states_of_a_bot_game(support::standard_rules(), {600, 1500, 2400, 3300}));
}

TEST_CASE("a batch with no delay restored from a snapshot continues as the batch that was saved") {
    const Ruleset rules = support::standard_rules();
    const EnvConfig config{.decision_interval = 3, .observation_delay = 0, .episode_ticks = 300, .seed = 2, .random_phases = true};
    VecEnv saved(rules, 2, config, 1);
    VecEnv resumed(rules, 2, config, 1);
    support::Rng rng(5);
    std::vector<std::int32_t> actions(2 * SEATS * ACTION_HEADS);
    for (int step = 0; step < 260; ++step) {
        for (std::size_t at = 0; at < actions.size(); at += ACTION_HEADS) {
            const auto action = env_support::random_action(rng);
            std::copy(action.begin(), action.end(), actions.begin() + static_cast<std::ptrdiff_t>(at));
        }
        if (step == 130) {
            REQUIRE(resumed.restore(saved.snapshot()).empty());
        }
        saved.step(actions);
        if (step >= 130) {
            resumed.step(actions);
            REQUIRE(shown_by(resumed) == shown_by(saved));
        }
    }
}

TEST_CASE("a snapshot that does not fit the batch, or that holds a broken game, is refused and changes nothing") {
    const Ruleset rules = support::standard_rules();
    const EnvConfig config{.decision_interval = 4, .observation_delay = 5, .episode_ticks = 600, .seed = 3, .random_phases = true};
    const std::vector<State> starts = env_support::states_of_a_bot_game(rules, {600, 1500});
    VecEnv source(rules, 3, config, 1);
    std::vector<std::int32_t> walk(3 * SEATS * ACTION_HEADS, 0);
    for (std::size_t at = 0; at < walk.size(); at += ACTION_HEADS) {
        walk[at] = static_cast<std::int32_t>(Verb::Move);
    }
    for (int step = 0; step < 40; ++step) {
        source.step(walk);
    }
    const std::vector<std::byte> good = source.snapshot();

    VecEnv target(rules, 3, config, 2);
    target.set_opponent(2, bots::BotKind::Pusher);
    for (int step = 0; step < 7; ++step) {
        target.step(walk);
    }
    const Shown before = shown_by(target);
    const std::vector<std::byte> own = target.snapshot();

    std::vector<std::vector<std::byte>> bad;
    bad.push_back({});
    bad.push_back(std::vector<std::byte>(good.begin(), good.end() - 1));
    bad.push_back(good);
    bad.back()[0] = std::byte{'X'};
    EnvConfig other_seed = config;
    other_seed.seed = 4;
    bad.push_back(VecEnv(rules, 3, other_seed, 1).snapshot());
    EnvConfig other_delay = config;
    other_delay.observation_delay = 4;
    bad.push_back(VecEnv(rules, 3, other_delay, 1).snapshot());
    EnvConfig in_order = config;
    in_order.starts_in_order = true;
    bad.push_back(VecEnv(rules, 3, in_order, 1).snapshot());
    bad.push_back(VecEnv(rules, 2, config, 1).snapshot());
    bad.push_back(VecEnv(rules, 3, config, 1, starts).snapshot());
    bad.push_back(VecEnv(support::rules_from(support::no_waves()), 3, config, 1).snapshot());
    // The last game's last history entry is given a tick beyond the engine's limit. The
    // games before it are sound, and none of them may be loaded either.
    bad.push_back(good);
    const std::size_t last_state = good.size() - sizeof(State);
    const std::uint32_t late_tick = MAX_TICK + 1;
    std::memcpy(bad.back().data() + last_state + offsetof(State, tick), &late_tick, sizeof late_tick);

    for (const std::vector<std::byte>& snapshot : bad) {
        CHECK(!target.restore(snapshot).empty());
        CHECK(shown_by(target) == before);
        CHECK(target.snapshot() == own);
    }
    // A batch built with a start book refuses a snapshot made without one.
    VecEnv with_book(rules, 3, config, 1, starts);
    CHECK(!with_book.restore(good).empty());

    REQUIRE(target.restore(good).empty());
    CHECK(target.snapshot() == good);
}
