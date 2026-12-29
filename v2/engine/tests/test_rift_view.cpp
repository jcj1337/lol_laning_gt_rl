// The records that tools read from a state of the full map.
#include <algorithm>

#include "rift_support.hpp"
#include "rift_view.hpp"
#include "scene.hpp"

using namespace lanesim;

namespace {

RiftCommand place_minion(Team team, std::uint8_t lane, MinionKind kind, Vec2 pos) {
    RiftCommand c = tool(RiftTag::PlaceMinion, team, 0, 0, lane * 8 + static_cast<std::int32_t>(kind));
    c.pos = pos;
    return c;
}

RiftCommand cast_at(Team team, std::uint8_t champion, Vec2 pos) {
    RiftCommand c = order(RiftTag::CastOrb, team, champion);
    c.pos = pos;
    return c;
}

std::vector<RiftEvent> events_of(RiftGame& game, std::vector<RiftCommand> first, std::uint32_t ticks) {
    std::vector<RiftEvent> events;
    for (std::uint32_t i = 0; i < ticks; ++i) {
        const RiftState before = game.state();
        REQUIRE(game.commands_error(first) == "");
        REQUIRE(game.step(first) == RiftStep::Advanced);
        first.clear();
        append_events(before, game.state(), game.tuning(), events);
    }
    return events;
}

}  // namespace

TEST_CASE("a new game's records say what the state holds") {
    const RiftGame game(rift_setup(), 1);
    const RiftState& s = game.state();
    const RiftTuning& t = game.tuning();

    RiftChampionViews champions{};
    REQUIRE(collect_champions(s, t, champions) == 10);
    for (std::size_t n = 0; n < champions.size(); ++n) {
        const RiftChampionView& c = champions[n];
        CHECK(c.team == n / TEAM_SIZE);
        CHECK(c.slot == n % TEAM_SIZE);
        CHECK(c.role == c.slot);
        CHECK(c.hp == c.max_hp);
        CHECK(c.alive == 1);
        CHECK(c.total_gold == c.spendable_gold);
        CHECK(c.wards == 1);
    }

    RiftStructureViews structures{};
    REQUIRE(collect_structures(s, t, structures) == 30);
    CHECK(structures[0].kind == static_cast<std::uint8_t>(StructureKind::Outer));
    CHECK(structures[0].exposed == 1);
    CHECK(structures[1].exposed == 0);
    CHECK(structures[lane_tower(2, 1)].lane == 2);
    CHECK(structures[FIRST_INHIBITOR + 1].lane == 1);
    CHECK(structures[NEXUS].lane == NO_LANE);
    CHECK(structures[NEXUS].hp == structures[NEXUS].max_hp);
    CHECK(structures[STRUCTURES + NEXUS].x == -structures[NEXUS].x);

    RiftCampViews camps{};
    REQUIRE(collect_camps(s, t, camps) == CAMPS);
    CHECK(camps[0].side == 0);
    CHECK(camps[JUNGLE_CAMPS].side == 1);
    CHECK(camps[DRAGON_CAMP].side == 2);
    CHECK(camps[0].living == 0);
    CHECK(camps[0].spawns_at == camps[0].known_spawn_at[1]);

    RiftMonsterViews monsters{};
    CHECK(collect_monsters(s, t, monsters) == 0);
    const RiftGameView whole = game_view(s, t);
    CHECK(whole.tick == 0);
    CHECK(whole.sides[0].total_gold == 5 * champions[0].total_gold);
}

TEST_CASE("records of units name their targets, owners and kinds") {
    RiftGame game(rift_setup("game.fog=0"), 1);
    run_ticks(game, 1,
              {tool(RiftTag::SetChampionLevel, 0, 2, 0, 6), place(0, 2, {-300.0f, -300.0f}), place(1, 2, {100.0f, 100.0f}),
               place_minion(0, 1, MinionKind::Super, {-200.0f, -200.0f}), place_minion(1, 1, MinionKind::Siege, {400.0f, 400.0f}), tool(RiftTag::SpawnCamp, 0, 0, 0, 0)});
    RiftCommand ward = order(RiftTag::PlaceWard, 0, 2);
    ward.pos = {-300.0f, -300.0f};
    run_ticks(game, 1, {attack(0, 2, RefKind::Champion, 2), ward, cast_at(0, 2, {100.0f, 100.0f})});

    const RiftState& s = game.state();
    const RiftTuning& t = game.tuning();
    RiftChampionViews champions{};
    collect_champions(s, t, champions);
    CHECK(champions[2].order == static_cast<std::uint8_t>(Order::Attack));
    CHECK(champions[2].target_kind == static_cast<std::uint8_t>(RefKind::Champion));
    CHECK(champions[2].target_slot == 2);
    CHECK(champions[2].wards_placed == 1);

    RiftMinionViews minions{};
    REQUIRE(collect_minions(s, t, minions) == 2);
    CHECK(minions[0].kind == static_cast<std::uint8_t>(MinionKind::Super));
    CHECK(minions[0].lane == 1);
    CHECK(minions[0].max_hp == t.rift.super.hp);
    CHECK(minions[1].team == 1);

    RiftWardViews wards{};
    REQUIRE(collect_wards(s, t, wards) == 1);
    CHECK(wards[0].champion == 2);
    CHECK(wards[0].radius == static_cast<float>(t.rift.vision.ward));

    RiftAreaViews areas{};
    REQUIRE(collect_areas(s, t, areas) == 1);
    CHECK(areas[0].team == 0);
    CHECK(areas[0].champion == 2);
    CHECK(areas[0].x == 100.0f);

    RiftMonsterViews monsters{};
    REQUIRE(collect_monsters(s, t, monsters) == 1);
    CHECK(monsters[0].kind == static_cast<std::uint8_t>(MonsterKind::Blue));
    CHECK(monsters[0].camp == 0);
    CHECK(monsters[0].large == 1);
    CHECK(monsters[0].target_champion == NO_CHAMPION);

    RiftSightingViews sightings{};
    run_ticks(game, VISION_EVERY);
    CHECK(collect_sightings(s, sightings) == 10);  // without fog each team sees all five
}

TEST_CASE("the picture of what a team sees agrees with the engine") {
    // Ten champions wander about, and after each look of the engine its answer is compared.
    RiftGame game(rift_setup("game.jungle=0\ngame.objectives=0"), 7);
    support::Rng random(3);
    const auto anywhere = [&random] { return static_cast<float>(random.between(-6500, 6500)); };
    std::size_t seen = 0;
    std::size_t hidden = 0;
    SightGrid grid{};
    const std::int32_t middle = SIGHT_SIDE / 2;
    for (int round = 0; round < 60; ++round) {
        std::vector<RiftCommand> jumps;
        for (std::size_t n = 0; n < TEAMS * TEAM_SIZE; ++n) {
            const Team team = static_cast<Team>(n / TEAM_SIZE);
            const float x = anywhere();
            const float y = anywhere();
            const RiftCommand jump = place(team, static_cast<std::uint8_t>(n % TEAM_SIZE), {x, y});
            if (rift_command_error(jump, game.setup()->rules(), game.tuning(), game.state()).empty()) {
                jumps.push_back(jump);
            }
        }
        run_ticks(game, VISION_EVERY, jumps);
        REQUIRE(game.state().tick % VISION_EVERY == 0);
        for (std::size_t side = 0; side < TEAMS; ++side) {
            const Team team = static_cast<Team>(side);
            collect_sight(game.state(), game.tuning(), team, grid);
            for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
                const Champion& enemy = game.state().champions[enemy_of(team)][i];
                if (enemy.alive == 0 || game.state().fighters[enemy_of(team)][i].revealed_until > now_subticks(game.state())) {
                    continue;
                }
                const bool sees = sees_champion(game.state(), team, i);
                CHECK(sees_point(game.state(), game.tuning(), team, enemy.pos) == sees);
                (sees ? seen : hidden) += 1;
            }
            // The grid is the same answer at the middle of its cells.
            for (int n = 0; n < 200; ++n) {
                const std::int32_t col = random.between(0, SIGHT_SIDE - 1);
                const std::int32_t row = random.between(0, SIGHT_SIDE - 1);
                const Vec2 p{static_cast<float>(col - middle) * SIGHT_CELL, static_cast<float>(row - middle) * SIGHT_CELL};
                const std::size_t cell = static_cast<std::size_t>(row) * static_cast<std::size_t>(SIGHT_SIDE) + static_cast<std::size_t>(col);
                REQUIRE((grid[cell] == 1) == sees_point(game.state(), game.tuning(), team, p));
            }
        }
    }
    CHECK(seen > 20);
    CHECK(hidden > 20);
}

TEST_CASE("events are found where the state changes") {
    RiftGame game(rift_setup("game.fog=0"), 1);
    std::vector<RiftEvent> events =
        events_of(game, {tool(RiftTag::SetChampionLevel, 1, 3, 0, 18), place(1, 3, {200.0f, 200.0f}), place(0, 0, {-100.0f, -100.0f})}, 1);
    CHECK(events.empty());
    events = events_of(game, {tool(RiftTag::SetHp, 0, 0, 0, 100), attack(1, 3, RefKind::Champion, 0), tool(RiftTag::RemoveStructure, 1, 0, 1, 0)}, 90);
    REQUIRE(events.size() == 2);
    CHECK(events[0].kind == static_cast<std::uint8_t>(RiftEventKind::Structure));
    CHECK(events[0].team == 0);
    CHECK(events[0].subject == 1);
    CHECK(events[0].tick == 2);
    CHECK(events[1].kind == static_cast<std::uint8_t>(RiftEventKind::ChampionKill));
    CHECK(events[1].team == 1);
    CHECK(events[1].subject == 0);
    CHECK(events[1].actor == 3);
    CHECK(events[1].tick > 2);
}
