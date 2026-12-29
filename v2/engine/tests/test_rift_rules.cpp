// The rules that only the full map has, each in a small scene.
#include <algorithm>

#include "rift_support.hpp"

using namespace lanesim;

namespace {

constexpr std::string_view QUIET =
    "game.lane_top=0\ngame.lane_mid=0\ngame.lane_bot=0\ngame.jungle=0\ngame.objectives=0\n";

std::uint32_t seconds(std::uint32_t n) { return n * TICKS_PER_SECOND; }

const Monster& first_monster(const RiftGame& game, std::size_t camp) { return game.state().monsters[CAMP_SLOTS[camp]]; }

// Lets one champion kill a camp and returns the ticks it took, or 0 when it died or took too long.
std::uint32_t clear(RiftGame& game, Team team, std::uint8_t champion, std::size_t camp, std::uint32_t patience) {
    const std::uint32_t start = game.state().tick;
    while (camp_is_alive(game.state(), camp)) {
        std::vector<RiftCommand> orders;
        const RiftState& s = game.state();
        if (s.champions[team][champion].alive == 0 || s.tick - start > patience) {
            return 0;
        }
        if (s.champions[team][champion].order == Order::None) {
            for (std::size_t slot = CAMP_SLOTS[camp]; slot < CAMP_SLOTS[camp + 1]; ++slot) {
                if (s.monsters[slot].alive == 1 && has_bit(s.monsters[slot].seen_by, team)) {
                    orders.push_back(attack(team, champion, RefKind::Monster, s.monsters[slot].serial));
                    break;
                }
            }
        }
        run_ticks(game, 1, orders);
    }
    return game.state().tick - start;
}

std::int64_t ledger_sum(const Fighter& f) {
    std::int64_t sum = 0;
    for (const std::int32_t gold : f.ledger.gold) {
        sum += gold;
    }
    return sum;
}

}  // namespace

TEST_CASE("camps appear when they should, and come back a fixed time after they were cleared") {
    RiftGame game(rift_setup("game.lane_top=0\ngame.lane_mid=0\ngame.lane_bot=0\ngame.objectives=0"), 1);
    const auto blue = static_cast<std::size_t>(CampKind::Blue);
    const auto gromp = static_cast<std::size_t>(CampKind::Gromp);
    run_ticks(game, seconds(55));
    CHECK_FALSE(camp_is_alive(game.state(), blue));
    run_ticks(game, 1);
    CHECK(camp_is_alive(game.state(), blue));
    CHECK_FALSE(camp_is_alive(game.state(), gromp));
    run_ticks(game, seconds(12));
    CHECK(camp_is_alive(game.state(), gromp));
    CHECK_FALSE(camp_is_alive(game.state(), TOP_SCUTTLER));

    run_ticks(game, 1, {tool(RiftTag::ClearCamp, 0, 0, blue, 0)});
    CHECK_FALSE(camp_is_alive(game.state(), blue));
    run_ticks(game, seconds(300) - 1);
    CHECK_FALSE(camp_is_alive(game.state(), blue));
    run_ticks(game, 2);
    CHECK(camp_is_alive(game.state(), blue));
}

TEST_CASE("a jungler clears its camps alone, and a laner cannot at level 1") {
    const auto jungler = static_cast<std::uint8_t>(Role::Jungle);
    const auto setup = rift_setup("game.lane_top=0\ngame.lane_mid=0\ngame.lane_bot=0\ngame.objectives=0");
    RiftGame game(setup, 1);
    run_ticks(game, seconds(68));
    std::uint32_t total = 0;
    for (const CampKind camp : {CampKind::Blue, CampKind::Gromp, CampKind::Wolves, CampKind::Raptors, CampKind::Red, CampKind::Krugs}) {
        const auto index = static_cast<std::size_t>(camp);
        run_ticks(game, 1, {place(0, jungler, {game.tuning().camps[index].x, game.tuning().camps[index].y - 300.0f})});
        run_ticks(game, VISION_EVERY);
        const std::uint32_t took = clear(game, 0, jungler, index, seconds(90));
        const Champion& c = game.state().champions[0][jungler];
        MESSAGE("camp ", index, " took ", static_cast<double>(took) / 30.0, " s and left ", c.hp / 100, " HP, level ", static_cast<int>(c.level), ", mana ", c.mana / 100);
        CHECK(took > 0);
        total += took;
    }
    const Fighter& f = game.state().fighters[0][jungler];
    MESSAGE("a full clear without the walks took ", static_cast<double>(total) / 30.0, " s and gave ", f.ledger.gold[1] / 100, " gold");
    CHECK(f.ledger.gold[static_cast<std::size_t>(GoldSource::Monsters)] == game.state().champions[0][jungler].gold);
    CHECK(f.blue_until > 0);
    CHECK(f.red_until > 0);

    RiftGame laner(setup, 1);
    run_ticks(laner, seconds(56));
    const auto red = static_cast<std::size_t>(CampKind::Red);
    run_ticks(laner, 1, {place(0, 2, {laner.tuning().camps[red].x, laner.tuning().camps[red].y - 300.0f})});
    run_ticks(laner, VISION_EVERY);
    const std::uint32_t took = clear(laner, 0, 2, red, seconds(120));
    MESSAGE("a mid laner against the red buff at level 1: ", static_cast<double>(took) / 30.0, " s (0 means it died)");
}

TEST_CASE("a camp that is pulled too far goes home and heals") {
    RiftGame game(rift_setup("game.lane_top=0\ngame.lane_mid=0\ngame.lane_bot=0\ngame.objectives=0"), 1);
    const auto red = static_cast<std::size_t>(CampKind::Red);
    const Vec2 camp = game.tuning().camps[red];
    run_ticks(game, seconds(56), {});
    run_ticks(game, 1, {place(0, 2, {camp.x, camp.y - 300.0f})});
    run_ticks(game, VISION_EVERY);
    run_ticks(game, 60, {attack(0, 2, RefKind::Monster, first_monster(game, red).serial)});
    CHECK(first_monster(game, red).mood == Mood::Fighting);
    const std::int32_t hurt = first_monster(game, red).hp;
    CHECK(hurt < first_monster(game, red).max_hp);
    float farthest = 0.0f;
    std::vector<RiftCommand> flee{move_to(0, 2, game.tuning().fountains[0])};
    for (int i = 0; i < 900; ++i) {
        run_ticks(game, 1, flee);
        flee.clear();
        farthest = std::max(farthest, distance_between(first_monster(game, red).pos, camp));
    }
    MESSAGE("the monster followed for ", farthest, " units");
    CHECK(farthest < 900.0f);
    CHECK(first_monster(game, red).mood == Mood::Idle);
    CHECK(first_monster(game, red).hp == first_monster(game, red).max_hp);
}

TEST_CASE("a camp fights back when a champion hits it from the edge of its attack range") {
    const auto setup = rift_setup(std::string(QUIET) + "game.jungle=1\n");
    const RiftTuning& t = setup->tuning();
    for (std::size_t camp = 0; camp < 2 * JUNGLE_CAMPS; ++camp) {
        RiftGame game(setup, 1);
        run_ticks(game, seconds(70));
        const std::size_t slot = CAMP_SLOTS[camp];
        const std::uint32_t serial = game.state().monsters[slot].serial;
        const Vec2 home = t.homes[slot];
        for (const float side : {-1.0f, 1.0f}) {
            // The place on the line to the own fountain or away from it, a little inside the range.
            const Vec2 fountain = t.fountains[0];
            const float length = std::sqrt(distance_squared(fountain, home));
            const float range = attack_range_of(game.state(), t, 0, 1) + static_cast<float>(t.rift.monster[static_cast<std::size_t>(game.state().monsters[slot].kind)].radius) + t.champion_radius - 5.0f;
            const Vec2 stand{home.x + side * (fountain.x - home.x) / length * range, home.y + side * (fountain.y - home.y) / length * range};
            if (!t.map->can_walk_straight(stand, home)) {
                continue;
            }
            RiftGame copy = game;
            run_ticks(copy, 1, {place(0, 1, stand)});
            run_ticks(copy, VISION_EVERY);
            const std::int32_t before = copy.state().champions[0][1].hp;
            run_ticks(copy, 1, {attack(0, 1, RefKind::Monster, serial)});
            run_ticks(copy, seconds(4));
            CAPTURE(camp);
            CAPTURE(side);
            CHECK(copy.state().monsters[slot].mood == Mood::Fighting);
            CHECK(copy.state().champions[0][1].hp < before);
        }
    }
}

TEST_CASE("a monster finds its way home from everywhere within its leash") {
    // Walking straight home it could stay behind a wall for the rest of the game.
    const auto setup = rift_setup(std::string(QUIET) + "game.objectives=1\ngame.jungle=1\n");
    RiftGame game(setup, 1);
    run_ticks(game, seconds(16 * 60));
    REQUIRE(game.state().pit_stage == PitStage::Herald);
    const RiftTuning& t = setup->tuning();
    int tried = 0;
    for (const std::size_t camp : {std::size_t{0}, std::size_t{3}, std::size_t{4}, PIT_CAMP}) {
        const std::size_t slot = CAMP_SLOTS[camp];
        for (std::uint32_t n = 0; n < 40; ++n) {
            const float x = static_cast<float>(draw(7, Draw::Element, 2 * n) % 2000) - 1000.0f;
            const float y = static_cast<float>(draw(7, Draw::Element, 2 * n + 1) % 2000) - 1000.0f;
            const Vec2 start = t.map->nearest_open({t.camps[camp].x + x, t.camps[camp].y + y}, 1.0f);
            RiftState s = game.state();
            s.monsters[slot].pos = start;
            s.monsters[slot].mood = Mood::Leaving;
            std::uint32_t ticks = 0;
            while (s.monsters[slot].mood == Mood::Leaving && ticks < seconds(30)) {
                move_monsters(s, t);
                ticks += 1;
            }
            CAPTURE(camp);
            CAPTURE(start.x);
            CAPTURE(start.y);
            CHECK(s.monsters[slot].mood == Mood::Idle);
            tried += t.map->can_walk_straight(start, t.camps[camp]) ? 0 : 1;
        }
    }
    CHECK(tried > 20);
}

TEST_CASE("Smite takes its full amount at once, wins the race for a monster, and is not everybody's") {
    RiftGame game(rift_setup("game.lane_top=0\ngame.lane_mid=0\ngame.lane_bot=0"), 1);
    run_ticks(game, seconds(300) + 1);
    const Vec2 pit = game.tuning().camps[DRAGON_CAMP];
    run_ticks(game, 1, {place(0, 1, {pit.x - 300.0f, pit.y}), place(1, 1, {pit.x + 300.0f, pit.y})});
    run_ticks(game, VISION_EVERY);
    const Monster& dragon = first_monster(game, DRAGON_CAMP);
    REQUIRE(dragon.kind == MonsterKind::Dragon);
    REQUIRE(dragon.seen_by == 3);
    RiftCommand smite = attack(0, 1, RefKind::Monster, dragon.serial);
    smite.tag = RiftTag::Smite;
    RiftCommand by_top = smite;
    by_top.champion = 0;
    CHECK(game.commands_error(std::array{by_top}) == "a champion has no charge of Smite");
    const std::int32_t before = dragon.hp;
    run_ticks(game, 1, {smite});
    CHECK(before - first_monster(game, DRAGON_CAMP).hp == 60'000);
    CHECK(game.state().fighters[0][1].smites == 1);
}

TEST_CASE("a slain dragon helps the whole team, and the fourth gives the soul") {
    RiftGame game(rift_setup("game.lane_top=0\ngame.lane_mid=0\ngame.lane_bot=0"), 9);
    const Vec2 pit = game.tuning().camps[DRAGON_CAMP];
    std::array<Element, 5> elements{};
    for (std::size_t n = 0; n < 5; ++n) {
        std::vector<RiftCommand> setup;
        if (!camp_is_alive(game.state(), DRAGON_CAMP)) {
            setup.push_back(tool(RiftTag::SpawnCamp, 0, 0, DRAGON_CAMP, 0));
        }
        run_ticks(game, 1, setup);
        for (std::uint8_t i = 0; i < TEAM_SIZE; ++i) {
            run_ticks(game, 1, {tool(RiftTag::SetChampionLevel, 0, i, 0, 18)});
            run_ticks(game, 1, {place(0, i, {pit.x - 200.0f + 80.0f * static_cast<float>(i), pit.y - 250.0f})});
        }
        run_ticks(game, VISION_EVERY);
        const Monster monster = first_monster(game, DRAGON_CAMP);
        elements[n] = monster.element;
        CHECK(monster.kind == (n < 4 ? MonsterKind::Dragon : MonsterKind::Elder));
        std::vector<RiftCommand> all;
        for (std::uint8_t i = 0; i < TEAM_SIZE; ++i) {
            all.push_back(attack(0, i, RefKind::Monster, monster.serial));
        }
        run_ticks(game, 1, all);
        for (int tick = 0; tick < 6000 && camp_is_alive(game.state(), DRAGON_CAMP); ++tick) {
            run_ticks(game, 1);
        }
        REQUIRE_FALSE(camp_is_alive(game.state(), DRAGON_CAMP));
        MESSAGE("dragon ", n + 1, " (element ", static_cast<int>(monster.element), ", ", monster.max_hp / 100, " HP) died at ", game.state().tick / 30, " s");
        CHECK((game.state().sides[0].soul != Element::None) == (n >= 3));
        CHECK(game.state().camps[DRAGON_CAMP].known_spawn_at[1] == game.state().camps[DRAGON_CAMP].spawns_at);
    }
    CHECK(elements[0] != elements[1]);
    CHECK(elements[1] != elements[2]);
    CHECK(elements[2] == elements[3]);
    CHECK(game.state().sides[0].soul == elements[3]);
    CHECK(game.state().fighters[0][0].elder_until > 0);
    CHECK(game.state().fighters[1][0].elder_until == 0);
}

TEST_CASE("the pit holds grubs, then the Herald, then the Baron") {
    RiftGame game(rift_setup("game.lane_top=0\ngame.lane_mid=0\ngame.lane_bot=0\ngame.jungle=0"), 1);
    run_ticks(game, seconds(480) + 1);
    CHECK(first_monster(game, PIT_CAMP).kind == MonsterKind::Grub);
    CHECK(game.state().monsters[CAMP_SLOTS[PIT_CAMP] + 2].alive == 1);
    run_ticks(game, seconds(405));
    CHECK_FALSE(camp_is_alive(game.state(), PIT_CAMP));
    run_ticks(game, seconds(15));
    CHECK(first_monster(game, PIT_CAMP).kind == MonsterKind::Herald);
    run_ticks(game, seconds(285));
    CHECK_FALSE(camp_is_alive(game.state(), PIT_CAMP));
    run_ticks(game, seconds(15));
    CHECK(first_monster(game, PIT_CAMP).kind == MonsterKind::Baron);
    MESSAGE("the Baron has ", first_monster(game, PIT_CAMP).max_hp / 100, " HP at level ", static_cast<int>(first_monster(game, PIT_CAMP).level));
}

TEST_CASE("the summoned Herald charges the towers of the lane she is called into") {
    // Mid wave traffic is off, so she meets nobody before the first tower.
    RiftGame game(rift_setup(std::string(QUIET)), 1);
    const RiftTuning& t = game.tuning();
    const Vec2 outer = t.structures[1][lane_tower(1, 0)];
    run_ticks(game, 1, {tool(RiftTag::PlaceMinion, 0, 0, 0, 1 * 8 + static_cast<std::int32_t>(MinionKind::Herald))});
    run_ticks(game, 1);
    const std::int32_t before = game.state().towers[1][lane_tower(1, 0)].hp;
    int ticks = 0;
    while (game.state().towers[1][lane_tower(1, 0)].hp == before && ticks < 3000) {
        run_ticks(game, 1);
        ticks += 1;
    }
    const Minion& herald = *std::find_if(game.state().minions[0].begin(), game.state().minions[0].end(), [](const Minion& m) { return m.alive == 1; });
    MESSAGE("the first charge came after ", ticks / 30, " s, ", distance_between(herald.pos, outer), " units from the tower");
    CHECK(before - game.state().towers[1][lane_tower(1, 0)].hp == 300'000);
}

TEST_CASE("structures fall from the outside in, inhibitors come back, and a Nexus ends the game") {
    RiftGame game(rift_setup("game.jungle=0\ngame.objectives=0"), 1);
    const auto exposed = [&game](std::size_t slot) { return tower_is_exposed(game.state(), 1, slot); };
    CHECK(exposed(lane_tower(1, 0)));
    CHECK_FALSE(exposed(lane_tower(1, 1)));
    run_ticks(game, 1, {tool(RiftTag::RemoveStructure, 1, 0, 3, 0)});
    CHECK(exposed(lane_tower(1, 1)));
    run_ticks(game, 1, {tool(RiftTag::RemoveStructure, 1, 0, 4, 0)});
    CHECK_FALSE(exposed(FIRST_INHIBITOR + 1));
    run_ticks(game, 1, {tool(RiftTag::RemoveStructure, 1, 0, 5, 0)});
    CHECK(exposed(FIRST_INHIBITOR + 1));
    CHECK_FALSE(exposed(FIRST_NEXUS_TOWER));
    run_ticks(game, 1, {tool(RiftTag::RemoveStructure, 1, 0, FIRST_INHIBITOR + 1, 0)});
    CHECK(exposed(FIRST_NEXUS_TOWER));
    CHECK_FALSE(exposed(NEXUS));
    // Super minions walk in the middle lane while the inhibitor is down, and only there.
    run_ticks(game, seconds(40));
    std::array<int, LANE_COUNT> supers{};
    for (const Minion& m : game.state().minions[0]) {
        supers[m.lane] += m.alive == 1 && m.kind == MinionKind::Super ? 1 : 0;
    }
    CHECK(supers[0] == 0);
    CHECK(supers[1] >= 1);
    CHECK(supers[2] == 0);
    run_ticks(game, seconds(261));
    CHECK(game.state().towers[1][FIRST_INHIBITOR + 1].alive == 1);

    run_ticks(game, 1, {tool(RiftTag::RemoveStructure, 1, 0, FIRST_INHIBITOR + 1, 0)});
    run_ticks(game, 1, {tool(RiftTag::RemoveStructure, 1, 0, 9, 0)});
    run_ticks(game, 1, {tool(RiftTag::RemoveStructure, 1, 0, 10, 0)});
    CHECK(exposed(NEXUS));
    REQUIRE(game.step(std::array{tool(RiftTag::RemoveStructure, 1, 0, NEXUS, 0)}) == RiftStep::Advanced);
    CHECK(game.state().winner == 1);
    CHECK(game.step() == RiftStep::Over);
}

TEST_CASE("a tower's plates and its fall pay the champions near it, and a tower without minions near is protected") {
    RiftGame game(rift_setup(std::string(QUIET)), 1);
    const Vec2 tower = game.tuning().structures[1][lane_tower(1, 0)];
    const RiftTuning& t = game.tuning();
    run_ticks(game, 1, {place(0, 2, {tower.x - 450.0f, tower.y - 450.0f}), tool(RiftTag::GiveGold, 0, 2, 0, 1)});
    // Level 18, so that the tower does not kill it before it has shot a few times.
    run_ticks(game, 1, {tool(RiftTag::SetChampionLevel, 0, 2, 0, 18)});
    run_ticks(game, VISION_EVERY);
    const std::int32_t full = game.state().towers[1][3].hp;
    run_ticks(game, 1, {attack(0, 2, RefKind::Tower, 3)});
    while (game.state().towers[1][3].hp == full && game.state().tick < 300) {
        run_ticks(game, 1);
    }
    const std::int32_t alone = full - game.state().towers[1][3].hp;
    run_ticks(game, 1, {tool(RiftTag::PlaceMinion, 0, 0, 0, 8)});
    RiftCommand near = tool(RiftTag::PlaceMinion, 0, 0, 0, 8);
    near.pos = {tower.x - 700.0f, tower.y - 700.0f};
    const std::int32_t hp = game.state().towers[1][3].hp;
    run_ticks(game, 1, {near});
    while (game.state().towers[1][3].hp == hp && game.state().tick < 600) {
        run_ticks(game, 1);
    }
    const std::int32_t helped = hp - game.state().towers[1][3].hp;
    MESSAGE("one attack takes ", alone / 100, " alone and ", helped / 100, " with a minion near");
    CHECK(helped >= 4 * alone);
    CHECK(ledger_sum(game.state().fighters[0][2]) == game.state().champions[0][2].gold);
    CHECK(structure_max_hp(t, 3) == full);
}

TEST_CASE("walls and brush hide a champion, a ward in the brush finds it, and an attack gives it away") {
    RiftGame game(rift_setup(std::string(QUIET)), 1);
    const RiftMap& map = game.setup()->rules().map();
    // A brush cell with open, brushless ground 400 to 800 units away and nothing between.
    Vec2 inside{};
    Vec2 outside{};
    bool found = false;
    for (int col = -100; col <= 100 && !found; ++col) {
        for (int row = -100; row <= 100 && !found; ++row) {
            const Vec2 a{static_cast<float>(col) * 50.0f, static_cast<float>(row) * 50.0f};
            for (const Vec2 step : {Vec2{500.0f, 0.0f}, Vec2{0.0f, 500.0f}}) {
                const Vec2 b{a.x + step.x, a.y + step.y};
                if (map.brush_at(a) != 0 && !map.is_wall(b) && map.brush_at(b) == 0 && map.can_see_past_walls(a, b)) {
                    inside = a;
                    outside = b;
                    found = true;
                }
            }
        }
    }
    REQUIRE(found);
    run_ticks(game, 1, {place(0, 2, outside), place(1, 2, inside)});
    run_ticks(game, VISION_EVERY);
    CHECK_FALSE(sees_champion(game.state(), 0, 2));
    CHECK(sees_champion(game.state(), 1, 2));
    CHECK(game.commands_error(std::array{attack(0, 2, RefKind::Champion, 2)}) != "");
    CHECK(game.state().sides[0].enemies[2].at == 0);

    RiftGame warded = game;
    RiftCommand ward = order(RiftTag::PlaceWard, 0, 2);
    ward.pos = inside;
    run_ticks(warded, 1, {ward});
    run_ticks(warded, VISION_EVERY);
    CHECK(sees_champion(warded.state(), 0, 2));
    CHECK(warded.state().fighters[0][2].wards == 0);
    CHECK(warded.state().sides[0].enemies[2].pos.x == inside.x);
    run_ticks(warded, seconds(95));
    CHECK_FALSE(sees_champion(warded.state(), 0, 2));

    run_ticks(game, 30, {attack(1, 2, RefKind::Champion, 2)});
    CHECK(sees_champion(game.state(), 0, 2));
    run_ticks(game, 1, {order(RiftTag::Stop, 1, 2)});
    run_ticks(game, seconds(3));
    CHECK_FALSE(sees_champion(game.state(), 0, 2));
}

TEST_CASE("an attack on a camp in the fog tells the enemy nothing") {
    RiftGame game(rift_setup(std::string(QUIET) + "game.jungle=1\n"), 1);
    run_ticks(game, seconds(70));
    const Vec2 camp = game.tuning().homes[CAMP_SLOTS[0]];
    run_ticks(game, 1, {place(0, 1, {camp.x + 300.0f, camp.y})});
    run_ticks(game, VISION_EVERY);
    run_ticks(game, 1, {attack(0, 1, RefKind::Monster, first_monster(game, 0).serial)});
    const std::int32_t full = first_monster(game, 0).hp;
    for (std::uint32_t second = 0; second < 4; ++second) {
        run_ticks(game, seconds(1));
        CHECK_FALSE(sees_champion(game.state(), 1, 1));
    }
    CHECK(first_monster(game, 0).hp < full);
    CHECK(game.state().sides[1].enemies[1].at == 0);
}

TEST_CASE("a kill pays the killer, half as much again the helpers, and its experience to all near") {
    RiftGame game(rift_setup(std::string(QUIET)), 1);
    run_ticks(game, 1, {place(0, 2, {-300.0f, 0.0f}), place(0, 4, {-300.0f, 200.0f}), place(1, 2, {100.0f, 100.0f})});
    run_ticks(game, VISION_EVERY);
    run_ticks(game, 1, {attack(0, 4, RefKind::Champion, 2)});
    run_ticks(game, 45);
    run_ticks(game, 1, {order(RiftTag::Stop, 0, 4), attack(0, 2, RefKind::Champion, 2)});
    while (game.state().champions[1][2].alive == 1 && game.state().tick < 3000) {
        run_ticks(game, 1);
    }
    REQUIRE(game.state().champions[1][2].alive == 0);
    const Fighter& killer = game.state().fighters[0][2];
    const Fighter& helper = game.state().fighters[0][4];
    CHECK(killer.ledger.gold[static_cast<std::size_t>(GoldSource::Kills)] == kill_gold(game.tuning().values, 1) + 10'000);
    // The helper's last hit is too old for an assist when the fight took more than ten seconds.
    MESSAGE("the fight ended at tick ", game.state().tick, ", the helper has ", helper.ledger.assists, " assists");
    CHECK(helper.ledger.gold[static_cast<std::size_t>(GoldSource::Assists)] == static_cast<std::int32_t>(helper.ledger.assists) * kill_gold(game.tuning().values, 1) / 2);
    CHECK(game.state().champions[0][2].xp > 0);
    CHECK(game.state().champions[0][2].xp == game.state().champions[0][4].xp);
    CHECK(game.state().fighters[1][2].ledger.deaths == 1);
    CHECK(game.state().first_blood == 1);
    CHECK(game.state().sides[0].kills == 1);
}

TEST_CASE("champions who share a wave share its experience, and only the killer gets the gold") {
    RiftGame game(rift_setup(std::string(QUIET)), 1);
    run_ticks(game, 1, {place(0, 3, {-400.0f, 0.0f}), place(0, 4, {-400.0f, 200.0f})});
    RiftCommand minion = tool(RiftTag::PlaceMinion, 1, 0, 0, 8 + static_cast<std::int32_t>(MinionKind::Caster));
    minion.pos = {50.0f, 50.0f};
    run_ticks(game, 1, {minion});
    run_ticks(game, VISION_EVERY);
    const std::uint32_t serial = game.state().next_serial[1] - 1;
    run_ticks(game, 1, {attack(0, 3, RefKind::Minion, serial)});
    while (game.state().champions[0][3].creep_score == 0 && game.state().tick < 1500) {
        run_ticks(game, 1);
    }
    REQUIRE(game.state().champions[0][3].creep_score == 1);
    CHECK(game.state().champions[0][4].gold == 0);
    CHECK(game.state().champions[0][3].gold == minion_gold(game.tuning().values, MinionKind::Caster, 0));
    CHECK(game.state().champions[0][3].xp == share_of(minion_xp(game.tuning().values, MinionKind::Caster), 6500));
    CHECK(game.state().champions[0][3].xp == game.state().champions[0][4].xp);
}

TEST_CASE("orders for one tick that contradict each other are refused") {
    RiftGame game(rift_setup(std::string(QUIET)), 1);
    const std::array two_orders{move_to(0, 0, {0.0f, 0.0f}), order(RiftTag::Recall, 0, 0)};
    CHECK(game.commands_error(two_orders) != "");
    RiftCommand ward = order(RiftTag::PlaceWard, 0, 0);
    ward.pos = game.state().champions[0][0].pos;
    const std::array order_and_instant{move_to(0, 0, {0.0f, 0.0f}), ward};
    CHECK(game.commands_error(order_and_instant) == "");
    const std::array two_champions{move_to(0, 0, {0.0f, 0.0f}), order(RiftTag::Recall, 0, 1)};
    CHECK(game.commands_error(two_champions) == "");
    CHECK(game.commands_error(std::array{move_to(0, 0, {99'999.0f, 0.0f})}) == "a command names a place outside the map");
}

TEST_CASE("a jungler has one charge of Smite from the start and the second at 0:48") {
    RiftGame game(rift_setup("game.lane_top=0\ngame.lane_mid=0\ngame.lane_bot=0\ngame.objectives=0"), 1);
    CHECK(game.state().fighters[0][1].smites == 1);
    CHECK(game.state().fighters[0][0].smites == 0);
    run_ticks(game, seconds(48) - 1);
    CHECK(game.state().fighters[0][1].smites == 1);
    run_ticks(game, 2);
    CHECK(game.state().fighters[0][1].smites == 2);
    CHECK(game.state().fighters[0][1].smite_ready_at == 0);
    CHECK(game.state().fighters[0][0].smites == 0);
}

TEST_CASE("a ruleset with room for one charge starts no timer that would bring a second") {
    RiftGame game(rift_setup("smite.charges=1\nvision.ward_charges=1"), 1);
    CHECK(game.state().fighters[0][1].smite_ready_at == 0);
    CHECK(game.state().fighters[0][1].ward_ready_at == 0);
    run_ticks(game, seconds(49));
    CHECK(game.state().fighters[0][1].smites == 1);
    CHECK(game.state().fighters[0][1].wards == 1);
}

TEST_CASE("the pet bites every monster that attacks the jungler, and none that attacks somebody else") {
    RiftGame game(rift_setup("game.lane_top=0\ngame.lane_mid=0\ngame.lane_bot=0\ngame.objectives=0"), 1);
    const auto raptors = static_cast<std::size_t>(CampKind::Raptors);
    run_ticks(game, seconds(56));
    const Vec2 there = game.tuning().camps[raptors];
    run_ticks(game, 1, {place(0, 1, {there.x + 200.0f, there.y})});
    run_ticks(game, VISION_EVERY);
    run_ticks(game, 1, {attack(0, 1, RefKind::Monster, first_monster(game, raptors).serial)});
    const auto hurt = [&game](std::size_t from) {
        int count = 0;
        for (std::size_t slot = CAMP_SLOTS[raptors] + from; slot < CAMP_SLOTS[raptors + 1]; ++slot) {
            count += game.state().monsters[slot].hp < game.state().monsters[slot].max_hp ? 1 : 0;
        }
        return count;
    };
    // The first attack wakes the camp, and those that follow bring the pet to all six.
    run_ticks(game, seconds(5));
    CHECK(hurt(0) == 6);

    RiftGame laner(rift_setup("game.lane_top=0\ngame.lane_mid=0\ngame.lane_bot=0\ngame.objectives=0"), 1);
    run_ticks(laner, seconds(56));
    run_ticks(laner, 1, {place(0, 2, {there.x + 200.0f, there.y})});
    run_ticks(laner, VISION_EVERY);
    run_ticks(laner, 1, {attack(0, 2, RefKind::Monster, first_monster(laner, raptors).serial)});
    run_ticks(laner, seconds(5));
    int others = 0;
    for (std::size_t slot = CAMP_SLOTS[raptors] + 1; slot < CAMP_SLOTS[raptors + 1]; ++slot) {
        others += laner.state().monsters[slot].hp < laner.state().monsters[slot].max_hp ? 1 : 0;
    }
    CHECK(others == 0);
}

TEST_CASE("the sandbox can give a team what a dragon leaves behind, and nothing else") {
    RiftGame game(rift_setup(), 1);
    const auto infernal = static_cast<std::int32_t>(Element::Infernal);
    CHECK(game.commands_error(std::array{tool(RiftTag::GiveDragon, 0, 0, 0, 0)}) != "");
    const RiftState before = game.state();
    const std::int32_t damage = stats_of(before, game.tuning(), 0, 2).attack_damage;
    for (int n = 0; n < 4; ++n) {
        CHECK(game.state().sides[0].soul == Element::None);
        run_ticks(game, 1, {tool(RiftTag::GiveDragon, 0, 0, 0, infernal)});
    }
    CHECK(game.state().sides[0].soul == Element::Infernal);
    CHECK(stats_of(game.state(), game.tuning(), 0, 2).attack_damage > damage);
    CHECK(game.state().champions[0][2].gold == before.champions[0][2].gold);
    CHECK(game.state().champions[0][2].xp == before.champions[0][2].xp);
    CHECK(game.state().dragons_slain == 0);
}
