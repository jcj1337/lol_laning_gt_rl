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

// The same state with everything changed that `team` cannot see: hidden champions, minions,
// monsters and wards, and when camps return.
RiftState with_other_secrets(const RiftState& s, Team team) {
    RiftState out = s;
    const Team enemy = enemy_of(team);
    for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
        Champion& c = out.champions[enemy][i];
        if (c.alive == 1 && !sees_champion(s, team, i)) {
            c.pos = {c.pos.x * 0.5f, c.pos.y * 0.5f};
            c.hp = 1 + c.hp / 3;
            c.gold += 100'000;
            c.items = {};
        }
    }
    for (Minion& m : out.minions[enemy]) {
        if (m.alive == 1 && ((m.marks >> team) & 1) == 0) {
            m.hp = 1;
            m.pos = {0.0f, 0.0f};
        }
    }
    for (Monster& m : out.monsters) {
        if (m.alive == 1 && ((m.seen_by >> team) & 1) == 0) {
            m.hp = 1 + m.hp / 5;
            m.pos = {0.0f, 0.0f};
        }
    }
    for (Camp& camp : out.camps) {
        camp.spawns_at += camp.spawns_at == 0 ? 0 : 12'345;
    }
    for (Ward& ward : out.wards[enemy]) {
        ward = Ward{};
    }
    return out;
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
                    hidden += s.champions[enemy_of(team)][i].alive == 1 && !sees_champion(s, team, i) ? 1 : 0;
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
