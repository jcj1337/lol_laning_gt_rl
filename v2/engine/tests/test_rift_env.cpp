// The learning interface of the full map: what an observation shows and hides, what the record of a
// game adds up to, and that a batch of games does not depend on its threads.
#include <cmath>
#include <string>

#include "rift_env.hpp"
#include "rift_support.hpp"

using namespace lanesim;
using namespace lanesim::env;

namespace {

constexpr std::size_t field(std::string_view name) {
    for (std::size_t i = 0; i < CHAMPION_FIELDS.size(); ++i) {
        if (CHAMPION_FIELDS[i] == name) {
            return i;
        }
    }
    return CHAMPION_FIELDS.size();
}

struct View {
    std::array<float, RIFT_OBS_SIZE> obs{};
    std::array<std::uint8_t, RIFT_MASK_SIZE> mask{};
    RiftUnitRefs units{};
    bool complete = false;
};
View view_of(const RiftState& s, const RiftSetup& setup, std::size_t seat) {
    View v;
    v.complete = observe_rift(s, setup.rules(), setup.tuning(), seat, v.obs, v.mask, v.units);
    return v;
}

// Lets the scripts play, and calls `look` every `every` ticks.
template <typename Look>
void play(RiftGame& game, std::uint32_t minutes, std::uint32_t every, const Look& look) {
    std::vector<RiftCommand> orders;
    while (game.state().tick < minutes * 60 * TICKS_PER_SECOND) {
        orders.clear();
        if (game.state().tick % bots::DECIDE_EVERY == 0) {
            bots::play(game.state(), game.tuning(), 0, orders);
            bots::play(game.state(), game.tuning(), 1, orders);
        }
        REQUIRE(game.step(orders) == RiftStep::Advanced);
        if (game.state().tick % every == 0) {
            look(game.state());
        }
    }
}

std::string section_of(std::size_t at) {
    std::size_t section = 0;
    while (section + 1 < RIFT_SECTIONS.size() && rift_section_at(section + 1) <= at) {
        section += 1;
    }
    return std::string(RIFT_SECTIONS[section].name) + " + " + std::to_string(at - rift_section_at(section));
}

}  // namespace

TEST_CASE("an observation is complete, finite, and does not change with what is hidden") {
    const auto setup = rift_setup();
    RiftGame game(setup, 3);
    play(game, 9, 97, [&](const RiftState& s) {
        for (std::size_t seat = 0; seat < RIFT_SEATS; ++seat) {
            const View now = view_of(s, *setup, seat);
            REQUIRE(now.complete);
            for (std::size_t i = 0; i < RIFT_OBS_SIZE; ++i) {
                if (!std::isfinite(now.obs[i]) || std::abs(now.obs[i]) > 20.0f) {
                    CAPTURE(section_of(i));
                    FAIL(now.obs[i]);
                }
            }
            const View blind = view_of(with_other_secrets(s, static_cast<Team>(seat / TEAM_SIZE)), *setup, seat);
            for (std::size_t i = 0; i < RIFT_OBS_SIZE; ++i) {
                if (now.obs[i] != blind.obs[i]) {
                    CAPTURE(section_of(i));
                    CAPTURE(seat);
                    FAIL("an observation shows something hidden");
                }
            }
            REQUIRE(now.mask == blind.mask);
        }
    });
}

TEST_CASE("the two teams see the same picture of a turned game") {
    const auto setup = rift_setup("game.objectives=0\n");
    RiftGame game(setup, 3);
    play(game, 6, 211, [&](const RiftState& s) {
        const RiftState turned = mirrored(s);
        for (std::size_t seat = 0; seat < RIFT_SEATS; ++seat) {
            const View here = view_of(s, *setup, seat);
            const View there = view_of(turned, *setup, (seat + TEAM_SIZE) % RIFT_SEATS);
            for (std::size_t i = 0; i < RIFT_OBS_SIZE; ++i) {
                const bool which_team = i == 1;
                const bool pits = i >= rift_section_at(6) + DRAGON_CAMP * RIFT_SECTIONS[6].width && i < rift_section_at(7);  // not images of each other
                if (!which_team && !pits && std::abs(here.obs[i] - there.obs[i]) > 1e-5f) {
                    CAPTURE(section_of(i));
                    CAPTURE(seat);
                    FAIL("the two teams see different things");
                }
            }
        }
    });
}

TEST_CASE("the record's sums never fall, and its gold adds up") {
    const auto setup = rift_setup();
    RiftGame game(setup, 4);
    std::array<std::array<double, CHAMPION_FIELD_COUNT>, RIFT_SEATS> before{};
    play(game, 8, 150, [&](const RiftState& s) {
        for (std::size_t seat = 0; seat < RIFT_SEATS; ++seat) {
            std::array<double, CHAMPION_FIELD_COUNT> row{};
            write_champion_row(s, setup->tuning(), static_cast<Team>(seat / TEAM_SIZE), seat % TEAM_SIZE, row);
            for (std::size_t i = field("xp"); i < CHAMPION_FIELD_COUNT; ++i) {
                CAPTURE(CHAMPION_FIELDS[i]);
                REQUIRE(row[i] >= before[seat][i]);
            }
            double sources = 0.0;
            for (std::size_t i = field("gold_minions"); i <= field("gold_income"); ++i) {
                sources += row[i];
            }
            REQUIRE(std::abs(sources - row[field("gold")]) < 1e-6);
            // What everybody is given, at the start and by the minute, was not earned.
            const double given = row[field("gold_to_spend")] + row[field("gold_spent")] - row[field("gold")];
            const RulesetValues& v = setup->rules().base().values();
            REQUIRE(std::abs(given - static_cast<double>(given_gold(v, now_subticks(s))) / HP_SCALE) < 1e-6);
            before[seat] = row;
        }
    });
    CHECK(before[2][field("creep_score")] > 10.0);
    CHECK(before[2][field("damage_minions")] > 1000.0);
}

#ifndef __EMSCRIPTEN__
TEST_CASE("a batch plays random orders, jobs and scripts, and its threads change nothing") {
    const auto setup = rift_setup();
    const RiftEnvConfig config{.decision_interval = 10, .episode_ticks = 3600, .seed = 11};
    RiftVecEnv one(setup, 3, config, 1);
    RiftVecEnv three(setup, 3, config, 3);
    for (RiftVecEnv* batch : {&one, &three}) {
        for (std::size_t seat = 0; seat < RIFT_SEATS; ++seat) {
            batch->set_control(1, seat, seat < 5 ? Control::Job : Control::Script);
            batch->set_control(2, seat, seat % 3 == 0 ? Control::Script : Control::Orders);
        }
    }
    std::vector<std::int32_t> actions(3 * RIFT_SEATS * ACTION_HEADS);
    std::uint32_t count = 0;
    int ends = 0;
    for (int step = 0; step < 500; ++step) {
        for (std::size_t seat = 0; seat < 3 * RIFT_SEATS; ++seat) {
            for (std::size_t head = 0; head < ACTION_HEADS; ++head) {
                actions[seat * ACTION_HEADS + head] = static_cast<std::int32_t>(draw(5, Draw::KillTie, count++) % RIFT_HEAD_SIZES[head]);
            }
        }
        REQUIRE(one.action_error(actions) == "");
        one.step(actions);
        three.step(actions);
        REQUIRE(std::ranges::equal(one.obs(), three.obs()));
        REQUIRE(std::ranges::equal(one.mask(), three.mask()));
        REQUIRE(std::ranges::equal(one.champions(), three.champions()));
        REQUIRE(std::ranges::equal(one.teams(), three.teams()));
        for (std::size_t g = 0; g < 3; ++g) {
            REQUIRE(one.ended()[g] == three.ended()[g]);
            REQUIRE(one.ended()[g] != RiftEnd::Failed);
            ends += one.ended()[g] == RiftEnd::Truncated ? 1 : 0;
            REQUIRE(one.game(g).digest() == three.game(g).digest());
        }
    }
    CHECK(ends == 3);
    const std::span<const SeatCounts> counts = one.counts();
    std::int32_t orders = 0;
    std::int32_t refused = 0;
    for (const SeatCounts& c : counts) {
        orders += c.orders;
        refused += c.refused_orders;
    }
    CHECK(orders > 300);
    CHECK(refused * 20 < orders);  // the mask says nearly always what the engine takes
}

TEST_CASE("a batch refuses numbers that are not choices, and tells an end from a cut") {
    const auto setup = rift_setup();
    CHECK(rift_config_error({.decision_interval = 0, .episode_ticks = 100, .seed = 0}) != "");
    CHECK(rift_config_error({.decision_interval = 8, .episode_ticks = 4, .seed = 0}) != "");
    // A start one tick before the end: the Nexus towers are gone and the Nexus has one hit left.
    RiftGame game(setup, 1);
    std::vector<RiftCommand> open;
    for (const std::uint32_t slot : {6U, 7U, 8U, 13U, 9U, 10U}) {
        open.push_back(tool(RiftTag::RemoveStructure, 1, 0, slot, 0));
    }
    run_ticks(game, 1, open);
    RiftState nearly = game.state();
    nearly.towers[1][NEXUS].hp = 1;
    nearly.champions[0][3].pos = {setup->tuning().structures[1][NEXUS].x - 400.0f, setup->tuning().structures[1][NEXUS].y - 400.0f};
    RiftVecEnv batch(setup, 1, {.decision_interval = 30, .episode_ticks = 9000, .seed = 0}, 1, {nearly});
    std::vector<std::int32_t> actions(RIFT_SEATS * ACTION_HEADS, 0);
    actions[3 * ACTION_HEADS] = 99;
    CHECK(batch.action_error(actions) != "");
    actions[3 * ACTION_HEADS] = static_cast<std::int32_t>(RiftVerb::Attack);
    actions[3 * ACTION_HEADS + 3] = static_cast<std::int32_t>(RIFT_UNIT_STRUCTURE);
    CHECK(batch.action_error(actions) == "");
    bool won = false;
    for (int step = 0; step < 10 && !won; ++step) {
        batch.step(actions);
        won = batch.ended()[0] == RiftEnd::Won;
    }
    CHECK(won);
    CHECK(batch.final_teams()[1] == 1.0);  // team 0 won
    CHECK(batch.teams()[1] == 0.0);        // and the next episode has begun
}

TEST_CASE("each start of a batch has its own length, each team its style, and a seat under orders shops by itself") {
    const auto setup = rift_setup();
    RiftGame game(setup, 2);
    run_ticks(game, 300);
    const RiftState early = game.state();
    run_ticks(game, 300);
    const RiftState late = game.state();
    // Both episodes end at tick 900.
    RiftVecEnv batch(setup, 2, {.decision_interval = 30, .episode_ticks = 9000, .seed = 0}, 1, {early, late}, {600, 300});
    const std::vector<std::int32_t> nothing(2 * RIFT_SEATS * ACTION_HEADS, 0);
    for (int step = 1; step <= 20; ++step) {
        batch.step(nothing);
        CHECK((batch.ended()[0] == RiftEnd::Truncated) == (step == 20));
        CHECK((batch.ended()[1] == RiftEnd::Truncated) == (step == 10));
    }
    CHECK(batch.final_teams()[0] == 30.0);

    // A seat that does nothing stands in its fountain and buys what its build says.
    RiftVecEnv idle(setup, 1, {.decision_interval = 30, .episode_ticks = 9000, .seed = 0}, 1);
    const std::vector<std::int32_t> none(RIFT_SEATS * ACTION_HEADS, 0);
    idle.step(none);
    for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
        CHECK(idle.game(0).state().champions[0][i].items[4] == 1);  // Doran's Ring
    }

    // The style changes what the script does.
    std::array<Digest, 2> digests{};
    for (const std::size_t n : {std::size_t{0}, std::size_t{1}}) {
        RiftVecEnv scripted(setup, 1, {.decision_interval = 300, .episode_ticks = 27000, .seed = 3}, 1);
        for (std::size_t seat = 0; seat < RIFT_SEATS; ++seat) {
            scripted.set_control(0, seat, Control::Script);
        }
        scripted.set_style(0, 0, n == 0 ? bots::Style::First : bots::Style::Aggressive);
        for (int step = 0; step < 60; ++step) {
            scripted.step(none);
        }
        digests[n] = scripted.game(0).digest();
    }
    CHECK(digests[0] != digests[1]);
}
#endif
