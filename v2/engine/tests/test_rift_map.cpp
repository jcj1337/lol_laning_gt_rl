// The full map's ground: distances, walls, and the ways around them.
#include <cmath>
#include <random>

#include "rift_support.hpp"

using namespace lanesim;

namespace {

// Walks from one point to another as a champion does, which goes on to a corner until it is there, and returns how far it went, or -1 when it
// did not arrive.
float walk(const RiftMap& map, Vec2 from, Vec2 to, float step) {
    Vec2 pos = from;
    float walked = 0.0f;
    Vec2 next = map.next_corner(pos, to);
    for (int i = 0; i < 20'000; ++i) {
        if (pos.x == next.x && pos.y == next.y) {
            next = map.next_corner(pos, to);
        }
        const float left = distance_between(pos, next);
        Vec2 wanted = next;
        if (left > step) {
            wanted = {pos.x + (next.x - pos.x) / left * step, pos.y + (next.y - pos.y) / left * step};
        }
        const Vec2 after = map.slide(pos, wanted);
        REQUIRE_FALSE(map.is_wall(after));
        walked += distance_between(pos, after);
        pos = after;
        if (pos.x == to.x && pos.y == to.y) {
            return walked;
        }
        if (i == 19'999) {
            MESSAGE("stuck at ", pos.x, ",", pos.y, " on the way to ", next.x, ",", next.y);
        }
    }
    return -1.0f;
}

}  // namespace

TEST_CASE("the map is its own image under a half turn") {
    const RiftMap& map = rift_setup()->rules().map();
    for (int col = -RiftMap::MIDDLE; col <= RiftMap::MIDDLE; ++col) {
        for (int row = -RiftMap::MIDDLE; row <= RiftMap::MIDDLE; ++row) {
            const Vec2 p{static_cast<float>(col) * RiftMap::CELL, static_cast<float>(row) * RiftMap::CELL};
            REQUIRE(map.ground_at(p) == map.ground_at({-p.x, -p.y}));
        }
    }
    for (std::size_t i = 0; i + 1 < map.corners().size(); i += 2) {
        CHECK(map.corners()[i].x == -map.corners()[i + 1].x);
        CHECK(map.corners()[i].y == -map.corners()[i + 1].y);
    }
}

TEST_CASE("the lanes have the lengths of the reference map, the side lanes the longer ones") {
    const RiftTuning& t = rift_setup()->tuning();
    std::array<float, LANE_COUNT> length{};
    for (std::size_t lane = 0; lane < LANE_COUNT; ++lane) {
        const LanePath& path = t.paths[0][lane];
        for (std::size_t leg = 0; leg + 1 < path.count; ++leg) {
            length[lane] += path.length[leg];
        }
        MESSAGE("lane ", lane, " is ", length[lane], " units long");
    }
    CHECK(std::fabs(length[0] - length[2]) < 0.02f * length[0]);
    CHECK(length[0] > 1.25f * length[1]);
}

TEST_CASE("everything on the map stands on open ground and can be walked to") {
    const RiftTuning& t = rift_setup()->tuning();
    const RiftMap& map = *t.map;
    for (std::size_t camp = 0; camp < CAMPS; ++camp) {
        const float way = map.walking_distance(t.fountains[0], t.camps[camp]);
        MESSAGE("camp ", camp, ": ", way, " units from the first team's fountain");
        CHECK(std::isfinite(way));
    }
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (std::size_t slot = 0; slot < STRUCTURES; ++slot) {
            CHECK_FALSE(map.is_wall(t.structures[team][slot]));
        }
        for (const Vec2 home : t.homes) {
            CHECK_FALSE(map.is_wall(home));
        }
    }
}

TEST_CASE("a champion that follows the corners arrives, by nearly the length that was promised") {
    const RiftMap& map = rift_setup()->rules().map();
    std::mt19937 random(7);
    std::uniform_int_distribution<int> cell(-RiftMap::MIDDLE + 2, RiftMap::MIDDLE - 2);
    const auto open_point = [&] {
        for (;;) {
            const Vec2 p{static_cast<float>(cell(random)) * RiftMap::CELL + 7.0f, static_cast<float>(cell(random)) * RiftMap::CELL - 11.0f};
            if (!map.is_wall(p) && std::isfinite(map.walking_distance(p, {0.0f, 0.0f}))) {
                return p;
            }
        }
    };
    float worst = 1.0f;
    for (int i = 0; i < 300; ++i) {
        const Vec2 from = open_point();
        const Vec2 to = open_point();
        const float promised = map.walking_distance(from, to);
        const float walked = walk(map, from, to, 11.0f);
        INFO("from ", from.x, ",", from.y, " to ", to.x, ",", to.y, " promised ", promised, " walked ", walked);
        REQUIRE(walked >= 0.0f);
        CHECK(walked <= promised * 1.03f + 60.0f);
        worst = std::max(worst, walked / std::max(promised, 1.0f));
        CHECK(map.walking_distance({-from.x, -from.y}, {-to.x, -to.y}) == promised);
    }
    MESSAGE("the longest detour is ", worst, " of the promised length");
}

TEST_CASE("walls stop sight and steps, and a unit slides along them") {
    const RiftMap& map = rift_setup()->rules().map();
    const Vec2 pit = map.places().pit;
    const Vec2 behind = map.places().camps[static_cast<std::size_t>(CampKind::Red)];
    CHECK_FALSE(map.can_see_past_walls(pit, behind));
    CHECK_FALSE(map.can_walk_straight(pit, behind));
    CHECK(map.walking_distance(pit, behind) > distance_between(pit, behind));
    const Vec2 off = map.nearest_open({1.0e4f, 1.0e4f}, 1.0f);
    CHECK_FALSE(map.is_wall(off));
}
