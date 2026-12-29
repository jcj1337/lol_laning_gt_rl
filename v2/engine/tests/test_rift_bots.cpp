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
                bots::play(s, setup->tuning(), team, orders);
                blind.clear();
                bots::play(with_other_secrets(s, team), setup->tuning(), team, blind);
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
    CHECK(to_hex(setup->rules().hash()) == "61e9d76c9f38e1fe9accdd73937e30af96cd2f17433522681d2823e3732d7185");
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
            CHECK(to_hex(game.digest()) == "a85c4f7781ac677185bf60d154dbd9143a87daa00b59108b25c03e90a61d7990");
        }
    }
    CHECK(to_hex(game.digest()) == "76c1329958c1193ac8baf760f0d16ceb09328c03a71e592c7969b67cff39cb2a");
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
