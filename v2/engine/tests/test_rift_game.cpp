// The full map as a whole: a game is determined by its rules, seed and commands, its two sides are
// images of each other, and its lanes do not disturb each other.
#include <algorithm>
#include <cstring>
#include <span>

#include "rift_replay.hpp"
#include "rift_support.hpp"

using namespace lanesim;

namespace {

std::size_t living(const RiftState& s, Team team, std::uint8_t lane) {
    std::size_t count = 0;
    for (const Minion& m : s.minions[team]) {
        count += m.alive == 1 && m.lane == lane ? 1U : 0U;
    }
    return count;
}

// Random orders for ten champions, a legal one each time.
std::vector<RiftCommand> random_orders(const RiftGame& game, support::Rng& random) {
    std::vector<RiftCommand> orders;
    const auto die = [&random] { return random.between(0, 99); };
    const auto place = [&random] { return static_cast<float>(random.between(-7000, 7000)); };
    for (std::size_t n = 0; n < TEAMS * TEAM_SIZE; ++n) {
        const Team team = static_cast<Team>(n / TEAM_SIZE);
        const auto i = static_cast<std::uint8_t>(n % TEAM_SIZE);
        const int roll = die();
        RiftCommand c = move_to(team, i, {place(), place()});
        if (roll < 30) {
            c = attack(team, i, RefKind::Champion, static_cast<std::uint32_t>(die() % 5));
        } else if (roll < 55) {
            c = attack(team, i, RefKind::Minion, game.state().minions[1 - team][static_cast<std::size_t>(die())].serial);
        } else if (roll < 70) {
            c = attack(team, i, RefKind::Monster, game.state().monsters[static_cast<std::size_t>(die() % 34)].serial);
        } else if (roll < 73) {
            c = order(RiftTag::Recall, team, i);
        } else if (roll < 78) {
            c = tool(RiftTag::BuyItem, team, i, 0, die() % 8);
        } else if (roll < 86) {
            c = order(RiftTag::CastOrb, team, i);
            c.pos = game.state().champions[team][i].pos;
        } else if (roll < 90) {
            c = order(RiftTag::PlaceWard, team, i);
            c.pos = game.state().champions[team][i].pos;
        }
        const std::array<RiftCommand, 1> one{c};
        if (game.commands_error(one).empty()) {
            orders.push_back(c);
        }
    }
    return orders;
}

template <typename T>
std::span<const std::byte> bytes_of(const T& value) {
    return std::as_bytes(std::span(&value, 1));
}

template <typename T>
bool same_bytes(const T& a, const T& b) {
    return std::ranges::equal(bytes_of(a), bytes_of(b));
}

}  // namespace

TEST_CASE("a new game is valid and starts as the rules say") {
    const RiftGame game(rift_setup(), 1);
    const RiftState& s = game.state();
    CHECK(rift_state_error(s, game.setup()->rules(), game.tuning()) == "");
    CHECK(s.tick == 0);
    CHECK(s.winner == 0);
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
            CHECK(s.champions[team][i].alive == 1);
            CHECK(static_cast<std::size_t>(s.fighters[team][i].role) == i);
        }
        CHECK(s.towers[team][NEXUS].hp == 550'000);
        CHECK_FALSE(tower_is_exposed(s, static_cast<Team>(team), NEXUS));
        CHECK(tower_is_exposed(s, static_cast<Team>(team), lane_tower(0, 0)));
        CHECK_FALSE(tower_is_exposed(s, static_cast<Team>(team), lane_tower(0, 1)));
    }
}

TEST_CASE("without champions every lane fights to a standstill in the middle") {
    RiftGame game(rift_setup("game.champion_top=0\ngame.champion_jungle=0\ngame.champion_mid=0\ngame.champion_carry=0\ngame.champion_support=0"), 1);
    std::size_t most = 0;
    for (int minute = 1; minute <= 10; ++minute) {
        run_ticks(game, 60 * TICKS_PER_SECOND);
        for (std::uint8_t lane = 0; lane < LANE_COUNT; ++lane) {
            CHECK(living(game.state(), 0, lane) == living(game.state(), 1, mirrored_lane(lane)));
            most = std::max(most, living(game.state(), 0, lane));
        }
    }
    MESSAGE("at most ", most, " minions of a team in one lane at a full minute");
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (std::size_t slot = 0; slot < STRUCTURES; ++slot) {
            CHECK(game.state().towers[team][slot].alive == 1);
        }
    }
}

TEST_CASE("a game plays the same twice, from a snapshot, and from its replay") {
    const auto setup = rift_setup();
    RiftRecorder recorder(setup, 42, 150);
    RiftGame twin(setup, 42);
    support::Rng random(5);
    RiftSnapshot half{};
    std::vector<std::vector<RiftCommand>> after;
    for (std::uint32_t tick = 0; tick < 9000; ++tick) {
        if (tick == 4500) {
            half = recorder.game().snapshot();
        }
        const std::vector<RiftCommand> orders = tick % 10 == 0 ? random_orders(recorder.game(), random) : std::vector<RiftCommand>{};
        REQUIRE(recorder.step(orders) == RiftStep::Advanced);
        REQUIRE(twin.step(orders) == RiftStep::Advanced);
        if (tick >= 4500) {
            after.push_back(orders);
        }
        if (tick % 100 == 0) {
            REQUIRE(rift_state_error(recorder.game().state(), setup->rules(), setup->tuning()) == "");
        }
    }
    CHECK(recorder.game().digest() == twin.digest());

    RiftGame resumed(setup, 1);
    REQUIRE(resumed.restore(half) == "");
    for (const std::vector<RiftCommand>& orders : after) {
        REQUIRE(resumed.step(orders) == RiftStep::Advanced);
    }
    CHECK(resumed.digest() == twin.digest());

    const std::vector<std::byte> bytes = encode_rift_replay(recorder.replay());
    std::string error;
    std::optional<RiftReplay> replay = decode_rift_replay(bytes, error);
    REQUIRE_MESSAGE(replay.has_value(), error);
    std::optional<RiftPlayer> player = RiftPlayer::open(*replay, error);
    REQUIRE_MESSAGE(player.has_value(), error);
    CHECK(player->run_to_end() == RiftPlayback::Finished);
    CHECK(player->game().digest() == twin.digest());
}

TEST_CASE("the game seen from the other side is the same game") {
    // The two pits differ, so the objectives are off. Scuttlers come back on a random side, and the
    // image of that draw is another draw, so the game stops before the first can come back.
    const auto setup = rift_setup("game.objectives=0");
    RiftGame game(setup, 3);
    RiftGame image(setup, 3);
    REQUIRE(same_bytes(mirrored(game.state()), image.state()));
    support::Rng random(11);
    for (std::uint32_t tick = 0; tick < 300 * TICKS_PER_SECOND; ++tick) {
        std::vector<RiftCommand> orders = tick % 7 == 0 ? random_orders(game, random) : std::vector<RiftCommand>{};
        REQUIRE(game.step(orders) == RiftStep::Advanced);
        for (RiftCommand& c : orders) {
            c.team = static_cast<Team>(1 - c.team);
            if (c.tag == RiftTag::Move || c.tag == RiftTag::CastOrb || c.tag == RiftTag::PlaceWard) {
                c.pos = {-c.pos.x, -c.pos.y};
            }
            if (c.target_kind == RefKind::Monster) {
                const std::size_t slot = c.serial % MONSTER_SERIALS;
                const std::size_t camp = camp_of_slot(slot);
                c.serial = c.serial - static_cast<std::uint32_t>(slot) + CAMP_SLOTS[mirrored_camp(camp)] + static_cast<std::uint32_t>(slot - CAMP_SLOTS[camp]);
            }
        }
        REQUIRE(image.step(orders) == RiftStep::Advanced);
        if (tick % 10 == 0 && !same_bytes(mirrored(game.state()), image.state())) {
            const RiftState m = mirrored(game.state());
            for (std::size_t n = 0; n < TEAMS * TEAM_SIZE; ++n) {
                const Champion& a = m.champions[n / TEAM_SIZE][n % TEAM_SIZE];
                const Champion& b = image.state().champions[n / TEAM_SIZE][n % TEAM_SIZE];
                if (!same_bytes(a, b)) {
                    MESSAGE("champion ", n, ": at ", a.pos.x, ",", a.pos.y, " and ", b.pos.x, ",", b.pos.y, ", going to ", a.destination.x, ",", a.destination.y, " and ",
                            b.destination.x, ",", b.destination.y);
                }
            }
            for (std::size_t offset = 0; offset < sizeof m; ++offset) {
                if (bytes_of(m)[offset] != bytes_of(image.state())[offset]) {
                    FAIL("tick ", tick, ": the first difference is at byte ", offset, " of ", sizeof m);
                }
            }
        }
    }
}

TEST_CASE("a lane plays the same whether or not the others are there") {
    const std::string nobody = "game.champion_top=0\ngame.champion_jungle=0\ngame.champion_mid=0\ngame.champion_carry=0\ngame.champion_support=0\ngame.jungle=0\ngame.objectives=0\n";
    RiftGame all(rift_setup(nobody), 1);
    RiftGame alone(rift_setup(nobody + "game.lane_top=0\ngame.lane_bot=0"), 1);
    for (int second = 0; second < 480; ++second) {
        run_ticks(all, TICKS_PER_SECOND);
        run_ticks(alone, TICKS_PER_SECOND);
        for (std::size_t team = 0; team < TEAMS; ++team) {
            // Minions keep their order within a lane, but not their slots or serials.
            std::vector<std::pair<std::uint32_t, const Minion*>> mid;
            for (const Minion& m : all.state().minions[team]) {
                if (m.alive == 1 && m.lane == 1) {
                    mid.emplace_back(m.serial, &m);
                }
            }
            std::vector<std::pair<std::uint32_t, const Minion*>> only;
            for (const Minion& m : alone.state().minions[team]) {
                if (m.alive == 1) {
                    only.emplace_back(m.serial, &m);
                }
            }
            std::sort(mid.begin(), mid.end());
            std::sort(only.begin(), only.end());
            REQUIRE(mid.size() == only.size());
            for (std::size_t i = 0; i < mid.size(); ++i) {
                REQUIRE(mid[i].second->pos.x == only[i].second->pos.x);
                REQUIRE(mid[i].second->pos.y == only[i].second->pos.y);
                REQUIRE(mid[i].second->hp == only[i].second->hp);
            }
        }
    }
}

TEST_CASE("a snapshot of other rules, or a damaged one, is refused") {
    RiftGame game(rift_setup(), 1);
    RiftGame other(rift_setup("game.fog=0"), 1);
    const RiftSnapshot theirs = other.snapshot();
    CHECK(game.restore(theirs) == "the state was made under different rules");
    RiftSnapshot own = game.snapshot();
    CHECK(game.restore(std::span(own).first(100)) == "the snapshot has the wrong size");
    RiftState broken = game.state();
    broken.champions[0][0].hp = -5;
    std::memcpy(own.data(), &broken, sizeof broken);
    CHECK(game.restore(own) != "");
}
