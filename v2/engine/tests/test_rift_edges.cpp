// Edges of the full map's rules: several things in one tick, and what happens in the middle of a
// change. Most scenes begin from a state that the test has edited, since play reaches them seldom.
#include <algorithm>
#include <set>

#include "rift_bots.hpp"
#include "rift_env.hpp"
#include "rift_support.hpp"

using namespace lanesim;

namespace {

constexpr std::string_view QUIET = "game.lane_top=0\ngame.lane_mid=0\ngame.lane_bot=0\ngame.jungle=0\ngame.objectives=0\n";

std::uint32_t seconds(std::uint32_t n) { return n * TICKS_PER_SECOND; }

// The state after one more tick.
RiftState next(RiftState s, const RiftTuning& t, std::vector<RiftCommand> commands = {}) {
    advance(s, t, commands);
    REQUIRE(s.failure == Failure::None);
    return s;
}

RiftCommand smite(const Monster& m) {
    RiftCommand c = attack(0, 1, RefKind::Monster, m.serial);
    c.tag = RiftTag::Smite;
    return c;
}

// The blue jungler beside its Gromp, which is alone in its camp, with the camp's monster fighting it.
RiftGame beside_gromp() {
    RiftGame game(rift_setup(std::string(QUIET) + "game.jungle=1\n"), 1);
    run_ticks(game, seconds(120));
    std::size_t camp = 0;
    while (camp_kind(camp) != CampKind::Gromp) {
        camp += 1;
    }
    const Vec2 home = game.tuning().homes[CAMP_SLOTS[camp]];
    run_ticks(game, 1, {tool(RiftTag::SetChampionLevel, 0, 1, 0, 6)});
    run_ticks(game, 1, {place(0, 1, {home.x + 200.0f, home.y})});
    run_ticks(game, VISION_EVERY);
    run_ticks(game, 1, {attack(0, 1, RefKind::Monster, game.state().monsters[CAMP_SLOTS[camp]].serial)});
    return game;
}

std::size_t slot_of_gromp(const RiftState& s) {
    return static_cast<std::size_t>(std::find_if(s.monsters.begin(), s.monsters.end(), [](const Monster& m) { return m.alive == 1 && m.kind == MonsterKind::Gromp; }) - s.monsters.begin());
}

// `victim` has no HP left, and `by` are the enemies that hurt it in this moment.
void fell(RiftState& s, Team team, std::size_t victim, std::initializer_list<std::size_t> by) {
    s.champions[team][victim].hp = 0;
    for (const std::size_t i : by) {
        s.fighters[team][victim].hit_by_at[i] = now_subticks(s);
    }
}

std::size_t only_killer(const RiftState& s, Team team) {
    std::size_t killer = TEAM_SIZE;
    for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
        if (s.champions[team][i].kills == 1) {
            REQUIRE(killer == TEAM_SIZE);
            killer = i;
        }
    }
    REQUIRE(killer < TEAM_SIZE);
    return killer;
}

}  // namespace

TEST_CASE("a jungler that falls in the tick in which it takes a monster stays down") {
    RiftGame game = beside_gromp();
    const RiftTuning& t = game.tuning();
    // The first tick in which the monster's attack arrives.
    RiftState before = game.state();
    while (game.state().champions[0][1].hp >= before.champions[0][1].hp) {
        before = game.state();
        run_ticks(game, 1);
        REQUIRE(game.state().tick < seconds(160));
    }
    const std::size_t slot = slot_of_gromp(before);
    before.champions[0][1].hp = 1;
    before.monsters[slot].hp = 1;
    const RiftState after = next(before, t, {smite(before.monsters[slot])});
    CHECK(after.monsters[slot].alive == 0);
    CHECK(after.fighters[0][1].ledger.monsters == before.fighters[0][1].ledger.monsters + 1);
    CHECK(after.champions[0][1].alive == 0);
    CHECK(after.fighters[0][1].ledger.deaths == 1);
}

TEST_CASE("when several champions hurt the victim last, chance decides who gets the kill, for both teams alike") {
    RiftGame game(rift_setup(std::string(QUIET)), 1);
    run_ticks(game, 30);
    std::set<std::size_t> killers;
    for (std::uint32_t deaths = 0; deaths < 40; ++deaths) {
        std::array<std::size_t, TEAMS> killer{};
        for (std::size_t side = 0; side < TEAMS; ++side) {
            const Team team = static_cast<Team>(side);
            RiftState s = game.state();
            s.fighters[team][3].ledger.deaths = deaths;
            fell(s, team, 3, {1, 2, 4});
            killer[side] = only_killer(next(s, game.tuning()), enemy_of(team));
        }
        CHECK(killer[0] == killer[1]);
        killers.insert(killer[0]);
    }
    CHECK(killers == std::set<std::size_t>{1, 2, 4});
}

TEST_CASE("when two teammates hit a minion or a monster together, chance decides who gets it, for both teams alike") {
    RiftGame game(rift_setup(std::string(QUIET) + "game.jungle=1\n"), 1);
    run_ticks(game, seconds(120));
    // Two shots of the champions 2 and 3 that were fired together and arrive now.
    const auto shoot = [](RiftState& s, Team team, EntityRef target, Vec2 at) {
        for (std::size_t n = 0; n < 2; ++n) {
            Projectile& p = s.projectiles[team][n];
            p = Projectile{};
            p.pos = at;
            p.target = target;
            p.attack_damage = 100'000;
            p.source = ProjectileSource::Champion;
            p.champion = static_cast<std::uint8_t>(n + 2);
            p.began_at = now_subticks(s) - 100;
            p.alive = 1;
        }
    };
    const auto paid = [](const RiftState& before, const RiftState& after, Team team) {
        std::size_t who = TEAM_SIZE;
        for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
            if (after.champions[team][i].gold > before.champions[team][i].gold) {
                REQUIRE(who == TEAM_SIZE);
                who = i;
            }
        }
        return who;
    };
    std::set<std::size_t> of_minions;
    std::set<std::size_t> of_monsters;
    const Vec2 middle{0.0f, 0.0f};
    for (std::uint32_t serial = 1000; serial < 1040; ++serial) {
        std::array<std::size_t, TEAMS> killer{};
        for (std::size_t side = 0; side < TEAMS; ++side) {
            const Team team = static_cast<Team>(side);
            const Team other = enemy_of(team);
            RiftState s = game.state();
            RiftCommand put = tool(RiftTag::PlaceMinion, other, 0, 0, static_cast<std::int32_t>(LaneName::Mid) * 8);
            put.pos = middle;
            s = next(s, game.tuning(), {put});
            const auto minion = std::find_if(s.minions[other].begin(), s.minions[other].end(), [](const Minion& m) { return m.alive == 1; });
            REQUIRE(minion != s.minions[other].end());
            minion->serial = serial;
            const auto slot = static_cast<std::uint8_t>(minion - s.minions[other].begin());
            shoot(s, team, {.serial = serial, .kind = RefKind::Minion, .slot = slot, .reserved = 0}, minion->pos);
            killer[side] = paid(s, next(s, game.tuning()), team);
        }
        CHECK(killer[0] == killer[1]);
        of_minions.insert(killer[0]);
        RiftState s = game.state();
        const std::size_t slot = slot_of_gromp(s);
        s.monsters[slot].serial = serial;
        s.monsters[slot].hp = 1;
        shoot(s, 0, {.serial = serial, .kind = RefKind::Monster, .slot = static_cast<std::uint8_t>(slot), .reserved = 0}, s.monsters[slot].pos);
        of_monsters.insert(paid(s, next(s, game.tuning()), 0));
    }
    CHECK(of_minions == std::set<std::size_t>{2, 3});
    CHECK(of_monsters == std::set<std::size_t>{2, 3});
}

TEST_CASE("a jungler that falls in the tick in which it takes a buff leaves none to its killer") {
    RiftGame game(rift_setup(std::string(QUIET) + "game.jungle=1\n"), 1);
    run_ticks(game, seconds(120));
    for (const CampKind kind : {CampKind::Blue, CampKind::Red}) {
        std::size_t camp = 0;
        while (camp_kind(camp) != kind) {
            camp += 1;
        }
        RiftState s = game.state();
        Monster& buff = s.monsters[CAMP_SLOTS[camp]];
        s.champions[0][1].pos = game.tuning().map->nearest_open({buff.pos.x + 200.0f, buff.pos.y}, 1.0f);
        buff.hp = 1;
        buff.seen_by = with_bit(buff.seen_by, 0, true);
        fell(s, 0, 1, {3});
        const RiftState after = next(s, game.tuning(), {smite(buff)});
        CHECK(after.fighters[0][1].ledger.monsters == s.fighters[0][1].ledger.monsters + 1);
        CHECK(after.champions[1][3].kills == 1);
        CHECK(after.fighters[1][3].blue_until == 0);
        CHECK(after.fighters[1][3].red_until == 0);
    }
}

TEST_CASE("a buff goes to the one who killed its holder and no further in the same tick") {
    RiftGame game(rift_setup(std::string(QUIET)), 1);
    run_ticks(game, 30);
    for (std::size_t side = 0; side < TEAMS; ++side) {
        const Team first = static_cast<Team>(side);
        const Team second = enemy_of(first);
        RiftState s = game.state();
        s.fighters[first][0].blue_until = now_subticks(s) + 100'000;
        fell(s, first, 0, {1});
        fell(s, second, 1, {2});
        const RiftState after = next(s, game.tuning());
        CHECK(after.champions[first][2].kills == 1);
        CHECK(after.fighters[first][2].blue_until == 0);
        // The one who took it has died as well, and a death ends every buff.
        CHECK(after.fighters[second][1].blue_until == 0);
    }
}

TEST_CASE("a team that looks at an empty camp does not learn whether its monsters still live elsewhere") {
    RiftGame game(rift_setup(std::string(QUIET) + "game.jungle=1\n"), 1);
    run_ticks(game, seconds(120));
    const RiftTuning& t = game.tuning();
    for (std::size_t camp = 0; camp < DRAGON_CAMP; ++camp) {
        if (!camp_is_alive(game.state(), camp)) {
            continue;
        }
        CAPTURE(camp);
        RiftState pulled = game.state();
        const Vec2 home = t.camps[camp];
        pulled.champions[1][0].pos = t.map->nearest_open({home.x + 150.0f, home.y}, 1.0f);
        // Somebody has pulled them out of sight and holds them there.
        const Vec2 away = t.fountains[0];
        for (std::size_t slot = CAMP_SLOTS[camp]; slot < CAMP_SLOTS[camp + 1]; ++slot) {
            pulled.monsters[slot].pos = away;
        }
        RiftState dead = pulled;
        for (std::size_t slot = CAMP_SLOTS[camp]; slot < CAMP_SLOTS[camp + 1]; ++slot) {
            dead.monsters[slot] = Monster{};
        }
        dead.camps[camp].spawns_at = now_subticks(dead) + 1'000'000;
        for (std::uint32_t tick = 0; tick < seconds(2); ++tick) {
            advance(pulled, t, {});
            advance(dead, t, {});
        }
        REQUIRE(camp_is_alive(pulled, camp));
        CHECK(pulled.camps[camp].believed_alive[1] == 0);
        CHECK(dead.camps[camp].believed_alive[1] == 0);
        CHECK(pulled.camps[camp].known_spawn_at[1] == dead.camps[camp].known_spawn_at[1]);
    }
    // The monsters themselves are what a team believes in, wherever it sees them.
    RiftState seen = game.state();
    std::size_t camp = 0;
    while (camp_kind(camp) != CampKind::Gromp) {
        camp += 1;
    }
    seen.camps[camp].believed_alive[1] = 0;
    seen.champions[1][0].pos = t.map->nearest_open({t.camps[camp].x + 300.0f, t.camps[camp].y}, 1.0f);
    for (std::uint32_t tick = 0; tick < seconds(2); ++tick) {
        advance(seen, t, {});
    }
    CHECK(seen.camps[camp].believed_alive[1] == 1);

    // Also far from the camp, whose place nobody looks at.
    RiftState met = game.state();
    met.camps[camp].believed_alive[1] = 0;
    met.monsters[CAMP_SLOTS[camp]].pos = {0.0f, 0.0f};
    met.champions[1][0].pos = {400.0f, 0.0f};
    for (std::uint32_t tick = 0; tick < seconds(2); ++tick) {
        advance(met, t, {});
    }
    CHECK(met.camps[camp].believed_alive[1] == 1);
}

TEST_CASE("a super minion does an eighth of its damage to an inhibitor and three fifths to a tower") {
    RiftGame game(rift_setup(std::string(QUIET)), 1);
    const RiftTuning& t = game.tuning();
    const auto first_hit = [&](std::size_t slot) {
        RiftGame scene = game;
        const Vec2 there = t.structures[1][slot];
        RiftCommand super = tool(RiftTag::PlaceMinion, 0, 0, 0, 1 * 8 + static_cast<std::int32_t>(MinionKind::Super));
        super.pos = {there.x - 400.0f, there.y - 400.0f};
        run_ticks(scene, 1, {super});
        const std::int32_t full = scene.state().towers[1][slot].hp;
        while (scene.state().towers[1][slot].hp == full) {
            run_ticks(scene, 1);
            REQUIRE(scene.state().tick < seconds(60));
        }
        return full - scene.state().towers[1][slot].hp;
    };
    const std::int32_t ad = t.rift.super.ad;
    CHECK(first_hit(lane_tower(1, 0)) == share_of(after_resistance(ad, tower_armor(game.state(), t, 1, lane_tower(1, 0))), 6000));
    for (std::uint32_t slot = 3; slot < 6; ++slot) {
        run_ticks(game, 1, {tool(RiftTag::RemoveStructure, 1, 0, slot, 0)});
    }
    CHECK(first_hit(FIRST_INHIBITOR + 1) == share_of(after_resistance(ad, t.rift.structures.base_armor), 1250));
}

TEST_CASE("an inhibitor pays 50 gold in all, to those who are near") {
    RiftGame game(rift_setup(std::string(QUIET)), 1);
    const std::size_t slot = FIRST_INHIBITOR + 1;
    const Vec2 there = game.tuning().structures[1][slot];
    run_ticks(game, 1, {place(0, 0, {there.x - 500.0f, there.y - 500.0f}), place(0, 3, {there.x - 500.0f, there.y - 600.0f})});
    RiftState s = game.state();
    s.towers[1][slot].hp = 0;
    const RiftState after = next(s, game.tuning());
    CHECK(after.towers[1][slot].alive == 0);
    CHECK(after.champions[0][0].gold == 2500);
    CHECK(after.champions[0][3].gold == 2500);
    CHECK(after.champions[0][1].gold == 0);
}

TEST_CASE("the plates of outer towers pay less from minute to minute after 11:00, and those of the others do not") {
    RiftGame game(rift_setup(std::string(QUIET)), 1);
    const RiftTuning& t = game.tuning();
    const auto one_plate = [&](std::size_t slot) {
        const Vec2 there = t.structures[1][slot];
        RiftState s = game.state();
        s.champions[0][0].pos = {there.x - 700.0f, there.y - 700.0f};
        s.towers[1][slot].hp = structure_max_hp(t, slot) * 89 / 100;
        return next(s, t).champions[0][0].gold - s.champions[0][0].gold;
    };
    for (const auto& [second, outer] : {std::pair{659U, 12'000}, {690U, 12'000}, {720U, 11'000}, {899U, 9'000}, {900U, 8'000}, {1200U, 8'000}}) {
        CAPTURE(second);
        run_ticks(game, seconds(second) - game.state().tick);
        CHECK(one_plate(lane_tower(1, 0)) == outer);
        CHECK(one_plate(lane_tower(1, 1)) == 12'000);
        CHECK(one_plate(lane_tower(1, 2)) == 12'000);
    }
}

TEST_CASE("the mountain soul's shield comes back after five seconds without damage, and not in the middle of a fight") {
    RiftGame game(rift_setup(std::string(QUIET)), 1);
    run_ticks(game, 1, {tool(RiftTag::SetChampionLevel, 0, 0, 0, 18)});
    run_ticks(game, 1, {place(0, 0, {0.0f, 0.0f})});
    RiftState s = game.state();
    s.sides[0].soul = Element::Mountain;
    const auto blocked_ticks = [&](std::uint32_t ticks, std::uint32_t every) {
        std::uint32_t blocked = 0;
        for (std::uint32_t tick = 0; tick < ticks; ++tick) {
            // A small shot of a caster minion that lands in this tick.
            const bool hit = tick % every == 0;
            const std::int64_t taken = s.fighters[0][0].ledger.damage_taken;
            if (hit) {
                Projectile& p = s.projectiles[1][0];
                p = Projectile{};
                p.pos = s.champions[0][0].pos;
                p.target = {.serial = 0, .kind = RefKind::Champion, .slot = 0, .reserved = 0};
                p.attack_damage = 1'000;
                p.source = ProjectileSource::Caster;
                p.alive = 1;
            }
            advance(s, game.tuning(), {});
            REQUIRE(s.failure == Failure::None);
            blocked += hit && s.fighters[0][0].ledger.damage_taken == taken ? 1U : 0U;
        }
        return blocked;
    };
    CHECK(blocked_ticks(seconds(20), seconds(1)) == 1);
    for (std::uint32_t tick = 0; tick < seconds(5); ++tick) {
        advance(s, game.tuning(), {});
    }
    CHECK(blocked_ticks(seconds(3), seconds(1)) == 1);
}

TEST_CASE("the mountain soul does not shield at once a champion that was in a fight when it was won") {
    RiftGame game(rift_setup(std::string(QUIET) + "game.objectives=1\n"), 1);
    run_ticks(game, seconds(310));
    const RiftTuning& t = game.tuning();
    const std::size_t dragon = CAMP_SLOTS[DRAGON_CAMP];
    RiftState s = game.state();
    REQUIRE(s.monsters[dragon].alive == 1);
    s.sides[0].dragons[static_cast<std::size_t>(Element::Mountain)] = static_cast<std::uint8_t>(t.rift.dragon.to_soul - 1);
    s.rift_element = Element::Mountain;
    s.champions[0][1].pos = {s.monsters[dragon].pos.x - 300.0f, s.monsters[dragon].pos.y};
    s.fighters[0][0].combat_at = now_subticks(s) - subticks(1'000);
    s.fighters[0][2].combat_at = now_subticks(s) - subticks(60'000);
    s.monsters[dragon].hp = 1;
    s.monsters[dragon].seen_by = with_bit(s.monsters[dragon].seen_by, 0, true);
    const RiftState after = next(s, t, {smite(s.monsters[dragon])});
    REQUIRE(after.sides[0].soul == Element::Mountain);
    CHECK(after.fighters[0][0].soul_ready_at == now_subticks(s) + subticks(4'000));
    CHECK(after.fighters[0][2].soul_ready_at <= now_subticks(after));
    CHECK(after.fighters[0][3].soul_ready_at == 0);
}

TEST_CASE("a team that looks into an empty pit goes on believing in the monster until its death is announced") {
    RiftGame game(rift_setup(std::string(QUIET) + "game.objectives=1\n"), 1);
    run_ticks(game, seconds(310));
    const RiftTuning& t = game.tuning();
    const std::size_t dragon = CAMP_SLOTS[DRAGON_CAMP];
    RiftState s = game.state();
    // One team holds the dragon outside of its pit, in the dark for the other, which stands in the pit.
    s.champions[1][0].pos = t.map->nearest_open(t.camps[DRAGON_CAMP], 1.0f);
    for (std::uint32_t tick = 0; tick < seconds(2); ++tick) {
        s.monsters[dragon].pos = t.fountains[0];
        advance(s, t, {});
    }
    REQUIRE(!has_bit(s.monsters[dragon].seen_by, 1));
    CHECK(s.camps[DRAGON_CAMP].believed_alive[1] == 1);
    s.champions[0][1].pos = {s.monsters[dragon].pos.x + 300.0f, s.monsters[dragon].pos.y};
    s.monsters[dragon].hp = 1;
    s.monsters[dragon].seen_by = with_bit(s.monsters[dragon].seen_by, 0, true);
    s = next(s, t, {smite(s.monsters[dragon])});
    CHECK(s.camps[DRAGON_CAMP].believed_alive[1] == 0);
    CHECK(s.camps[DRAGON_CAMP].known_spawn_at[1] == s.camps[DRAGON_CAMP].spawns_at);
}

TEST_CASE("the Elder's burn grows from 25:00 to 45:00") {
    RiftGame game(rift_setup(std::string(QUIET)), 1);
    run_ticks(game, 30);
    const RiftTuning& t = game.tuning();
    RiftState s = game.state();
    s.champions[0][2].level = 1;
    const auto burn_at = [&](std::uint32_t minute) {
        s.tick = seconds(minute * 60);
        s.fighters[0][2].elder_until = now_subticks(s) + 1;
        RiftState copy = s;
        return bonus_on_hit(copy, t, 0, 2);
    };
    const std::int64_t part = std::min<std::int64_t>(t.champion[1].attack_period, subticks(2250));
    CHECK(burn_at(20) == 7'500 * part / subticks(2250));
    CHECK(burn_at(25) == 7'500 * part / subticks(2250));
    CHECK(burn_at(35) == 15'000 * part / subticks(2250));
    CHECK(burn_at(50) == 22'500 * part / subticks(2250));
}

TEST_CASE("a wave has a siege minion or a super minion, also when the inhibitor falls or returns while it appears") {
    for (const bool falls : {true, false}) {
        CAPTURE(falls);
        RiftGame game(rift_setup("game.lane_top=0\ngame.lane_bot=0\ngame.jungle=0\ngame.objectives=0"), 1);
        const std::size_t slot = FIRST_INHIBITOR + 1;
        while (game.state().spawner.wave_has_siege == 0 || game.state().spawner.wave_spawned != 0) {
            run_ticks(game, 1);
            // The moment before the first siege wave begins cannot be seen from outside, so look back.
            if (game.state().spawner.wave_has_siege == 1) {
                break;
            }
        }
        // The wave's first minion stands already. Go on to the next siege wave from its very beginning.
        const std::uint32_t started = game.state().spawner.waves_started;
        RiftState s = game.state();
        while (s.spawner.waves_started == started || s.spawner.wave_has_siege == 0) {
            RiftState later = s;
            if (!falls && later.towers[1][slot].alive == 1) {
                advance(later, game.tuning(), std::array{tool(RiftTag::RemoveStructure, 1, 0, slot, 0)});
            } else {
                advance(later, game.tuning(), {});
            }
            REQUIRE(later.failure == Failure::None);
            s = later;
        }
        const std::uint32_t from = s.next_serial[0];
        if (falls) {
            advance(s, game.tuning(), std::array{tool(RiftTag::RemoveStructure, 1, 0, slot, 0)});
        } else {
            s.sides[1].inhibitor_back_at[1] = now_subticks(s);
            advance(s, game.tuning(), {});
            CHECK(s.towers[1][slot].alive == 1);
        }
        while (s.spawner.wave_size != 0) {
            advance(s, game.tuning(), {});
        }
        int sieges = 0;
        int supers = 0;
        for (const Minion& m : s.minions[0]) {
            // The super minion appears together with the first minion of its wave.
            const bool this_wave = m.alive == 1 && m.serial + 2 >= from;
            sieges += this_wave && m.kind == MinionKind::Siege ? 1 : 0;
            supers += this_wave && m.kind == MinionKind::Super ? 1 : 0;
        }
        CHECK(sieges == (falls ? 1 : 0));
        CHECK(supers == (falls ? 0 : 1));
    }
}

TEST_CASE("super minions walk in the mirrored game as they do in the game") {
    const auto setup = rift_setup("game.objectives=0\ngame.jungle=0");
    RiftGame game(setup, 5);
    RiftGame image(setup, 5);
    const std::size_t lane = 0;
    run_ticks(game, 1, {tool(RiftTag::RemoveStructure, 1, 0, static_cast<std::uint32_t>(FIRST_INHIBITOR + lane), 0)});
    run_ticks(image, 1, {tool(RiftTag::RemoveStructure, 0, 0, static_cast<std::uint32_t>(FIRST_INHIBITOR + mirrored_lane(lane)), 0)});
    run_ticks(game, seconds(90));
    run_ticks(image, seconds(90));
    CHECK(game.state().super_lanes[0] == 1);
    CHECK(std::any_of(game.state().minions[0].begin(), game.state().minions[0].end(), [](const Minion& m) { return m.alive == 1 && m.kind == MinionKind::Super; }));
    CHECK(support::same_bytes(mirrored(game.state()), image.state()));

    RiftState broken = game.state();
    broken.super_lanes[1] = 1U << LANE_COUNT;
    CHECK(rift_state_error(broken, setup->rules(), game.tuning()) != "");
}

TEST_CASE("a value that grows between two equal times is refused, since the growth would be divided by nothing") {
    for (const std::string overrides : {"dragon.elder_burn_from_ms=2700000", "pit.baron_until_ms=0"}) {
        CAPTURE(overrides);
        std::string error;
        CHECK_FALSE(RiftRules::parse(rift_sources(overrides), error).has_value());
        CHECK(error == "a value that grows between two times needs the second to be later");
    }
}

TEST_CASE("a jungler that is told to go home beside a fight for a camp gives orders that fit into one tick") {
    RiftGame game = beside_gromp();
    const RiftTuning& t = game.tuning();
    RiftState s = game.state();
    const std::size_t slot = slot_of_gromp(s);
    // Its top laner fights the monster, and the jungler has been calm for a while.
    s.champions[0][0].pos = {s.monsters[slot].pos.x + 200.0f, s.monsters[slot].pos.y + 100.0f};
    s.monsters[slot].target = 0;
    s.fighters[0][1].combat_at = 0;
    s.champions[0][1].order = Order::None;
    s.champions[0][1].action = Action::Free;
    s.fighters[0][1].smites = 2;
    std::vector<RiftCommand> orders;
    bots::act(s, t, 0, 1, {bots::Task::Rest, 0, {0.0f, 0.0f}}, orders);
    REQUIRE(std::any_of(orders.begin(), orders.end(), [](const RiftCommand& c) { return c.tag == RiftTag::Recall; }));
    CHECK(orders.size() == 1);
}

TEST_CASE("the Orb is offered at a unit only when there is one beside a structure") {
    RiftGame game(rift_setup(std::string(QUIET)), 1);
    const Vec2 tower = game.tuning().structures[1][lane_tower(1, 0)];
    run_ticks(game, 1, {tool(RiftTag::SetChampionLevel, 0, 2, 0, 9)});
    run_ticks(game, 1, {place(0, 2, {tower.x - 700.0f, tower.y - 700.0f})});
    run_ticks(game, VISION_EVERY);
    const auto allowed = [&game](env::RiftVerb verb) {
        std::array<float, env::RIFT_OBS_SIZE> obs{};
        std::array<std::uint8_t, env::RIFT_MASK_SIZE> mask{};
        env::RiftUnitRefs units{};
        REQUIRE(env::observe_rift(game.state(), game.setup()->rules(), game.tuning(), 2, obs, mask, units));
        return mask[static_cast<std::size_t>(verb)] == 1;
    };
    CHECK(allowed(env::RiftVerb::Attack));
    CHECK(allowed(env::RiftVerb::CastAtPoint));
    CHECK_FALSE(allowed(env::RiftVerb::CastAtUnit));
    run_ticks(game, 1, {place(1, 2, {tower.x - 500.0f, tower.y - 500.0f})});
    run_ticks(game, VISION_EVERY);
    CHECK(allowed(env::RiftVerb::CastAtUnit));
}
