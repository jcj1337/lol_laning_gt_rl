// The scripted players of the full map: they obey the rules, and they use only what their team sees.
#include "rift_bots.hpp"
#include "rift_support.hpp"

using namespace lanesim;

namespace {

bool same(const std::vector<RiftCommand>& a, const std::vector<RiftCommand>& b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].tag != b[i].tag || a[i].champion != b[i].champion || a[i].target_kind != b[i].target_kind || a[i].pos.x != b[i].pos.x || a[i].pos.y != b[i].pos.y ||
            a[i].serial != b[i].serial || a[i].amount != b[i].amount) {
            return false;
        }
    }
    return true;
}

}  // namespace

TEST_CASE("the scripted players play by the rules, and do not look at what is hidden from them") {
    const auto setup = rift_setup();
    std::array<bots::Style, TEAMS> styles{};
    // Every style plays once, on either side.
    SUBCASE("the first script against the reactive one") { styles = {bots::Style::First, bots::Style::Reactive}; }
    SUBCASE("the aggressive script against the quiet one") { styles = {bots::Style::Aggressive, bots::Style::Quiet}; }
    RiftGame game(setup, 5);
    std::vector<RiftCommand> orders;
    std::vector<RiftCommand> blind;
    const std::uint32_t minutes = 12;
    std::uint32_t hidden = 0;
    while (game.state().tick < minutes * 60 * TICKS_PER_SECOND) {
        const RiftState& s = game.state();
        orders.clear();
        if (s.tick % bots::DECIDE_EVERY == 0) {
            for (const Team team : {Team{0}, Team{1}}) {
                const std::size_t before = orders.size();
                bots::play(s, setup->tuning(), team, orders, styles[team]);
                blind.clear();
                bots::play(with_other_secrets(s, team), setup->tuning(), team, blind, styles[team]);
                REQUIRE(same({orders.begin() + static_cast<std::ptrdiff_t>(before), orders.end()}, blind));
                for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
                    hidden += s.champions[enemy_of(team)][i].alive == 1 && !sees_champion(s, team, i) ? 1U : 0U;
                }
            }
            REQUIRE(game.commands_error(orders) == "");
        }
        REQUIRE(game.step(orders) == RiftStep::Advanced);
    }
    CHECK(hidden > 1000);  // otherwise the comparison above says nothing
    const RiftState& s = game.state();
    for (std::size_t team = 0; team < TEAMS; ++team) {
        CAPTURE(team);
        std::uint32_t minions = 0;
        for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
            CHECK(s.champions[team][i].level >= 4);
            minions += s.champions[team][i].creep_score;
        }
        CHECK(minions > 100);
        CHECK(s.fighters[team][static_cast<std::size_t>(Role::Jungle)].ledger.monsters > 10);
    }
}

TEST_CASE("the scripted game is the one on record, in every build") {
    // Changed only together with RIFT_MECHANICS_VERSION or the rules, as test_golden.cpp for the lane.
    const auto setup = rift_setup();
    CHECK(to_hex(setup->rules().hash()) == "7ee3c7a05e858af9747a84122e0eea2c41e6781e4e4d4933577b8a589cc04dfa");
    RiftGame game(setup, 1);
    std::vector<RiftCommand> orders;
    while (game.state().tick < 18000) {
        orders.clear();
        if (game.state().tick % bots::DECIDE_EVERY == 0) {
            bots::play(game.state(), game.tuning(), 0, orders);
            bots::play(game.state(), game.tuning(), 1, orders);
        }
        REQUIRE(game.step(orders) == RiftStep::Advanced);
        if (game.state().tick == 3000) {
            CHECK(to_hex(game.digest()) == "a345d7d8055660e5d719e22ca21a50c9c23d888b02aaa7c83e88be50e5a8c297");
        }
    }
    CHECK(to_hex(game.digest()) == "78b16b76bb5183cfd24acf519b4de445865daf2846d3debc4be6f4d44273a23e");
}

TEST_CASE("a study can give one champion another job and leaves the others alone") {
    const auto setup = rift_setup();
    RiftGame game(setup, 5);
    std::vector<RiftCommand> orders;
    while (game.state().tick < 4 * 60 * TICKS_PER_SECOND) {
        orders.clear();
        if (game.state().tick % bots::DECIDE_EVERY == 0) {
            const RiftState& s = game.state();
            bots::Jobs jobs = bots::plan(s, setup->tuning(), 0);
            jobs[2] = {bots::Task::Guard, 0, setup->tuning().camps[DRAGON_CAMP]};
            for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
                bots::act(s, setup->tuning(), 0, i, jobs[i], orders);
            }
            bots::play(s, setup->tuning(), 1, orders);
        }
        REQUIRE(game.step(orders) == RiftStep::Advanced);
    }
    CHECK(distance_between(game.state().champions[0][2].pos, setup->tuning().camps[DRAGON_CAMP]) < 1500.0f);
    CHECK(game.state().champions[0][2].creep_score < 5);
    CHECK(game.state().champions[0][0].creep_score > 10);
}

namespace {

// Two teams at level 9 and with full HP, on a map without minions, just after the dragon appeared.
RiftGame after_the_dragon_came(std::uint64_t seed) {
    RiftGame game(rift_setup("game.lane_top=0\ngame.lane_mid=0\ngame.lane_bot=0\n"), seed);
    std::vector<RiftCommand> levels;
    for (std::uint8_t seat = 0; seat < TEAMS * TEAM_SIZE; ++seat) {
        levels.push_back(tool(RiftTag::SetChampionLevel, static_cast<Team>(seat / TEAM_SIZE), static_cast<std::uint8_t>(seat % TEAM_SIZE), 0, 9));
    }
    run_ticks(game, 1, levels);
    run_ticks(game, 302 * TICKS_PER_SECOND);
    return game;
}
Vec2 beside(Vec2 p, float x, float y) { return {p.x + x, p.y + y}; }
int hunters(const bots::Jobs& jobs) {
    return static_cast<int>(std::count_if(jobs.begin(), jobs.end(), [](const bots::Job& j) { return j.task == bots::Task::Hunt; }));
}

}  // namespace

TEST_CASE("the reactive script turns on enemies beside an objective, and leaves it to a stronger group") {
    // Whether a team wants the dragon at all depends on its mood, so we look for a seed where it does.
    const auto at_dragon = [](const bots::Jobs& jobs) { return std::count_if(jobs.begin(), jobs.end(), [](const bots::Job& j) { return j.task == bots::Task::Clear && j.which == DRAGON_CAMP; }); };
    int scenes = 0;
    for (std::uint64_t seed = 1; seed <= 8; ++seed) {
        RiftGame game = after_the_dragon_came(seed);
        const RiftTuning& t = game.tuning();
        const Vec2 pit = t.camps[DRAGON_CAMP];
        // Three against one, at the dragon.
        run_ticks(game, 1, {place(0, 1, beside(pit, -300, 0)), place(0, 2, beside(pit, -300, 200)), place(0, 3, beside(pit, -300, -200)), place(1, 2, beside(pit, 600, 0))});
        run_ticks(game, VISION_EVERY);
        REQUIRE(sees_champion(game.state(), 0, 2));
        const bots::Jobs first = bots::plan(game.state(), t, 0);
        if (at_dragon(first) < 2) {
            continue;
        }
        scenes += 1;
        CHECK(hunters(first) == 0);
        CHECK(hunters(bots::plan(game.state(), t, 0, bots::Style::Reactive)) >= 2);
    }
    CHECK(scenes > 0);

    // One alone against four goes away.
    RiftGame outnumbered = after_the_dragon_came(1);
    const RiftTuning& t = outnumbered.tuning();
    const Vec2 pit = t.camps[DRAGON_CAMP];
    run_ticks(outnumbered, 1, {place(0, 1, beside(pit, -300, 0)), place(1, 1, beside(pit, 500, 0)), place(1, 2, beside(pit, 500, 200)), place(1, 3, beside(pit, 500, -200)), place(1, 4, beside(pit, 600, 0))});
    run_ticks(outnumbered, VISION_EVERY);
    const bots::Jobs calm = bots::plan(outnumbered.state(), t, 0, bots::Style::Reactive);
    CHECK_FALSE((calm[1].task == bots::Task::Clear && calm[1].which == DRAGON_CAMP));
}

TEST_CASE("the reactive script goes after an enemy in its jungle, and the quiet one never leaves its place") {
    RiftGame game = after_the_dragon_came(1);
    const RiftTuning& t = game.tuning();
    const Vec2 wolves = t.camps[static_cast<std::size_t>(CampKind::Wolves)];
    run_ticks(game, 1, {place(0, 1, beside(wolves, -900, 0)), place(0, 2, beside(wolves, 0, -1500)), place(1, 1, beside(wolves, 200, 0))});
    run_ticks(game, VISION_EVERY);
    if (!sees_champion(game.state(), 0, 1)) {
        run_ticks(game, 1, {place(0, 1, beside(wolves, -300, 100))});
        run_ticks(game, VISION_EVERY);
    }
    REQUIRE(sees_champion(game.state(), 0, 1));
    const bots::Jobs jobs = bots::plan(game.state(), t, 0, bots::Style::Reactive);
    CHECK(jobs[1].task == bots::Task::Hunt);
    CHECK(jobs[1].which == 1);
    CHECK(hunters(jobs) == 2);
    const bots::Jobs quiet = bots::plan(game.state(), t, 0, bots::Style::Quiet);
    CHECK(hunters(quiet) == 0);
    CHECK(quiet[2].task == bots::Task::Farm);
}
