// The ground of the full map: walls, river and brush, where everything stands, and the way
// around walls. Built once from the map's two data files and never changed.
//
// Everything here is an exact image of itself under a half turn: p is a wall when -p is. That
// is why a cell is found by rounding away from zero on both sides, and why every search below
// that has to choose between equals does it by a rule that turns with the map.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "digest.hpp"
#include "rift_types.hpp"
#include "types.hpp"

namespace lanesim {

inline constexpr std::size_t MAX_PATH_POINTS = 24;

// Where things stand, for team 0. Team 1's are the images under the half turn.
struct MapPlaces {
    Vec2 fountain;
    std::array<Vec2, STRUCTURES> structures;
    std::array<std::array<Vec2, MAX_PATH_POINTS>, LANE_COUNT> paths;  // from where minions appear to the enemy Nexus
    std::array<std::uint64_t, LANE_COUNT> path_points;  // eight bytes everywhere, because the rules' digest reads this layout
    std::array<Vec2, JUNGLE_CAMPS> camps;
    Vec2 scuttle;  // in the lower half of the river
    Vec2 pit;      // the dragon's. The Baron's is its image.
};

enum class Ground : std::uint8_t { Open = 0, Wall = 1, River = 2, Brush = 3 };

class RiftMap {
public:
    static constexpr float CELL = 50.0f;
    static constexpr int SIZE = 297;  // cells along a side. Odd, so that the middle cell is centred on the centre.
    static constexpr int MIDDLE = SIZE / 2;
    static constexpr float EDGE = CELL * static_cast<float>(MIDDLE);  // the largest coordinate with a cell

    static std::shared_ptr<const RiftMap> build(const MapPlaces& places, std::string_view terrain, std::string& error);

    const MapPlaces& places() const { return places_; }
    const Digest& digest() const { return digest_; }

    bool is_wall(Vec2 p) const { return wall_at(cell_of(p.x), cell_of(p.y)); }
    Ground ground_at(Vec2 p) const;
    // Which patch of brush a point is in, from 1, or 0 outside brush.
    std::uint8_t brush_at(Vec2 p) const;

    // Whether a unit can walk or see straight from one point to the other.
    bool can_walk_straight(Vec2 from, Vec2 to) const { return is_clear(from, to, CELL * 0.25f); }
    bool can_see_past_walls(Vec2 from, Vec2 to) const { return is_clear(from, to, CELL * 0.75f); }

    // The point itself, or the nearest open ground when it is in a wall or off the map. `side` is
    // the side of the asking team, +1 or -1. It decides between places that are equally near.
    Vec2 nearest_open(Vec2 p, float side) const;
    // Where to walk now on the way to `goal`: the goal itself, or the next corner to go around.
    Vec2 next_corner(Vec2 from, Vec2 goal) const;
    // How far it is to walk. Infinite when there is no way.
    float walking_distance(Vec2 from, Vec2 to) const;
    // Where a unit ends that steps from open ground at `from` toward `to`: there, or along the wall it meets.
    Vec2 slide(Vec2 from, Vec2 to) const;

    // The corners that ways lead around, for tests and drawings.
    const std::vector<Vec2>& corners() const { return corners_; }

private:
    explicit RiftMap(const MapPlaces& places) : places_(places) {}
    bool read_terrain(std::string_view terrain, std::string& error);
    void number_brush();
    void place_corners();
    void connect_corners();

    // Rounds half away from zero, so that the cell of -v is minus the cell of v.
    static int cell_of(float v) {
        const float cells = v / CELL;
        const float half = cells >= 0.0f ? 0.5f : -0.5f;
        return static_cast<int>(cells + half);
    }
    static bool on_map(int col, int row) { return col >= -MIDDLE && col <= MIDDLE && row >= -MIDDLE && row <= MIDDLE; }
    static std::size_t index_of(int col, int row) {
        return static_cast<std::size_t>(row + MIDDLE) * static_cast<std::size_t>(SIZE) + static_cast<std::size_t>(col + MIDDLE);
    }
    bool wall_at(int col, int row) const {
        if (!on_map(col, row)) {
            return true;
        }
        const std::size_t i = index_of(col, row);
        return (walls_[i / 64] >> (i % 64) & 1U) != 0;
    }
    bool is_clear(Vec2 from, Vec2 to, float spacing) const;

    // The few corners seen from a point, nearest first.
    static constexpr std::size_t MAX_VISIBLE = 10;
    struct Visible {
        std::array<std::uint16_t, MAX_VISIBLE> corner{};
        std::array<float, MAX_VISIBLE> distance{};
        std::size_t count = 0;
    };
    Visible corners_near(Vec2 p) const;
    // The first and the last corner of the shortest way, or false when there is none.
    struct Way {
        std::uint16_t first;
        std::uint16_t last;
        float length;
    };
    bool shortest_way(Vec2 from, Vec2 to, Way& way) const;

    MapPlaces places_;
    Digest digest_{};
    std::vector<std::uint64_t> walls_;   // one bit per cell, small enough to stay in the fastest cache
    std::vector<Ground> ground_;         // by index_of
    std::vector<std::uint8_t> brush_;    // by index_of
    std::vector<Vec2> corners_;          // corner i and corner i ^ 1 are images of each other
    std::vector<float> distance_;        // [from * corners + to], infinite when there is no way
    std::vector<std::uint16_t> next_;    // [from * corners + to]: the corner to go to first
};

}  // namespace lanesim
