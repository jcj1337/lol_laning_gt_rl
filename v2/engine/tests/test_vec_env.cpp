// The batched environment: its arrays do not depend on the number of threads, and
// ThreadSanitizer, which runs this file on Linux, would report shared state between games.
#include <algorithm>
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
