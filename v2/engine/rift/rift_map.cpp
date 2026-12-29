#include "rift_map.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <span>

#include "float_env.hpp"

namespace lanesim {
namespace {

constexpr float INFINITE = std::numeric_limits<float>::infinity();
// Two corners stand at least this far apart. Fewer corners make a search quicker and a way a
// little longer than the shortest one (tested in test_rift_map.cpp).
constexpr float CORNER_SPACING = 175.0f;

float distance_between(Vec2 a, Vec2 b) {
    const float dx = a.x - b.x;
    const float dy = a.y - b.y;
    return std::sqrt(dx * dx + dy * dy);
}

}  // namespace



std::shared_ptr<const RiftMap> RiftMap::build(const MapPlaces& places, std::string_view terrain, std::string& error) {
    const FloatEnvGuard float_env;
    // The constructor is private, so make_shared cannot call it. It can move from a map that is built here.
    std::shared_ptr<RiftMap> map = std::make_shared<RiftMap>(RiftMap(places));
    if (!map->read_terrain(terrain, error)) {
        return nullptr;
    }
    map->number_brush();
    map->place_corners();
    map->connect_corners();
    const auto must_be_open = [&map, &error](Vec2 p, std::string_view what) {
        if (map->is_wall(p)) {
            error = "the map puts " + std::string(what) + " into a wall";
        }
    };
    must_be_open(places.fountain, "the fountain");
    must_be_open(places.pit, "the pit");
    must_be_open(places.scuttle, "the scuttler");
    for (const Vec2 camp : places.camps) {
        must_be_open(camp, "a camp");
    }
    for (std::size_t lane = 0; lane < LANE_COUNT; ++lane) {
        for (std::size_t i = 0; i < places.path_points[lane]; ++i) {
            must_be_open(places.paths[lane][i], "a lane's path");
        }
    }
    return error.empty() ? map : nullptr;
}

// The file holds the row through the centre and the rows below it. The rows above are the image.
bool RiftMap::read_terrain(std::string_view terrain, std::string& error) {
    const std::size_t cells = static_cast<std::size_t>(SIZE) * static_cast<std::size_t>(SIZE);
    walls_.assign(cells / 64 + 1, 0);
    ground_.assign(cells, Ground::Wall);
    brush_.assign(cells, 0);
    int row = 0;
    while (!terrain.empty()) {
        const std::size_t end = std::min(terrain.find('\n'), terrain.size());
        std::string_view line = terrain.substr(0, end);
        terrain.remove_prefix(std::min(end + 1, terrain.size()));
        if (line.ends_with('\r')) {
            line.remove_suffix(1);
        }
        if (line.empty()) {
            continue;
        }
        if (line.size() != static_cast<std::size_t>(SIZE) || row > MIDDLE) {
            error = "the terrain must have " + std::to_string(MIDDLE + 1) + " rows of " + std::to_string(SIZE) + " cells";
            return false;
        }
        for (int col = -MIDDLE; col <= MIDDLE; ++col) {
            const int from_left = col + MIDDLE;
            const char c = line[static_cast<std::size_t>(from_left)];
            if (c != '#' && c != '.' && c != '~' && c != '"') {
                error = "the terrain has an unknown cell";
                return false;
            }
            const Ground ground = c == '#' ? Ground::Wall : c == '~' ? Ground::River : c == '"' ? Ground::Brush : Ground::Open;
            if (row == 0 && col > 0 && ground != ground_[index_of(-col, 0)]) {
                error = "the terrain's middle row is not its own image";
                return false;
            }
            ground_[index_of(col, -row)] = ground;
            ground_[index_of(-col, row)] = ground;
        }
        row += 1;
    }
    if (row != MIDDLE + 1) {
        error = "the terrain has " + std::to_string(row) + " rows and needs " + std::to_string(MIDDLE + 1);
        return false;
    }
    for (std::size_t i = 0; i < cells; ++i) {
        if (ground_[i] == Ground::Wall) {
            walls_[i / 64] |= std::uint64_t{1} << (i % 64);
        }
    }
    std::vector<std::byte> bytes;
    const auto places = std::as_bytes(std::span(&places_, 1));
    const auto ground = std::as_bytes(std::span(ground_));
    bytes.insert(bytes.end(), places.begin(), places.end());
    bytes.insert(bytes.end(), ground.begin(), ground.end());
    digest_ = hash_bytes(bytes);
    return true;
}

// Cells of brush that touch belong to one patch.
void RiftMap::number_brush() {
    std::uint8_t patches = 0;
    std::vector<std::array<int, 2>> open;
    for (int row = -MIDDLE; row <= MIDDLE; ++row) {
        for (int col = -MIDDLE; col <= MIDDLE; ++col) {
            if (ground_[index_of(col, row)] != Ground::Brush || brush_[index_of(col, row)] != 0 || patches == 255) {
                continue;
            }
            patches += 1;
            open.push_back({col, row});
            brush_[index_of(col, row)] = patches;
            while (!open.empty()) {
                const std::array<int, 2> at = open.back();
                open.pop_back();
                for (int n = 0; n < 9; ++n) {
                    const int c = at[0] + n % 3 - 1;
                    const int r = at[1] + n / 3 - 1;
                    if (on_map(c, r) && ground_[index_of(c, r)] == Ground::Brush && brush_[index_of(c, r)] == 0) {
                        brush_[index_of(c, r)] = patches;
                        open.push_back({c, r});
                    }
                }
            }
        }
    }
}

Ground RiftMap::ground_at(Vec2 p) const {
    const int col = cell_of(p.x);
    const int row = cell_of(p.y);
    return on_map(col, row) ? ground_[index_of(col, row)] : Ground::Wall;
}

std::uint8_t RiftMap::brush_at(Vec2 p) const {
    const int col = cell_of(p.x);
    const int row = cell_of(p.y);
    return on_map(col, row) ? brush_[index_of(col, row)] : std::uint8_t{0};
}

// Looks at points along the straight line, a fixed spacing apart.
bool RiftMap::is_clear(Vec2 from, Vec2 to, float spacing) const {
    const float dx = to.x - from.x;
    const float dy = to.y - from.y;
    const int steps = 1 + static_cast<int>(std::sqrt(dx * dx + dy * dy) / spacing);
    const float part = 1.0f / static_cast<float>(steps);
    for (int i = 0; i <= steps; ++i) {
        const float f = static_cast<float>(i) * part;
        if (is_wall({from.x + dx * f, from.y + dy * f})) {
            return false;
        }
    }
    return true;
}

Vec2 RiftMap::nearest_open(Vec2 p, float side) const {
    p = {std::clamp(p.x, -EDGE, EDGE), std::clamp(p.y, -EDGE, EDGE)};
    if (!is_wall(p)) {
        return p;
    }
    const int col = cell_of(p.x);
    const int row = cell_of(p.y);
    const int turn = side > 0.0f ? 1 : -1;
    Vec2 best = p;
    float best_distance = INFINITE;
    for (int ring = 1; ring <= 2 * MIDDLE; ++ring) {
        // No cell of this ring or a later one can beat what was found.
        if (static_cast<float>(ring - 1) * CELL > best_distance) {
            break;
        }
        for (int a = -ring; a <= ring; ++a) {
            for (int b = -ring; b <= ring; b += (a == -ring || a == ring) ? 1 : 2 * ring) {
                const int c = col + turn * a;
                const int r = row + turn * b;
                if (wall_at(c, r)) {
                    continue;
                }
                const Vec2 centre{static_cast<float>(c) * CELL, static_cast<float>(r) * CELL};
                const float d = distance_between(p, centre);
                if (d < best_distance) {
                    best = centre;
                    best_distance = d;
                }
            }
        }
    }
    return best;
}

// A shortest way turns only at corners of walls that stick out. So the corners are the open
// cells next to such a corner, and where many are close together, as along a round wall, the
// one with the least wall around it stands for its neighbours. Corners are placed in pairs of
// images, so that both teams walk the same ways.
void RiftMap::place_corners() {
    struct Place {
        int around;  // how many cells near it are wall
        int row;
        int col;
    };
    std::vector<Place> places;
    const auto is_image_half = [](int col, int row) { return row < 0 || (row == 0 && col < 0); };
    for (int row = -MIDDLE; row <= 0; ++row) {
        for (int col = -MIDDLE; col <= MIDDLE; ++col) {
            if (!is_image_half(col, row) || wall_at(col, row)) {
                continue;
            }
            bool sticks_out = false;
            for (int n = 0; n < 4; ++n) {
                const int dc = n % 2 == 0 ? 1 : -1;
                const int dr = n / 2 == 0 ? 1 : -1;
                sticks_out = sticks_out || (wall_at(col + dc, row + dr) && !wall_at(col + dc, row) && !wall_at(col, row + dr));
            }
            if (!sticks_out) {
                continue;
            }
            int around = 0;
            for (int dr = -4; dr <= 4; ++dr) {
                for (int dc = -4; dc <= 4; ++dc) {
                    around += wall_at(col + dc, row + dr) ? 1 : 0;
                }
            }
            places.push_back({around, row, col});
        }
    }
    std::sort(places.begin(), places.end(), [](const Place& a, const Place& b) {
        return a.around != b.around ? a.around < b.around : a.row != b.row ? a.row < b.row : a.col < b.col;
    });
    const auto add_pair = [this](Vec2 p) {
        const bool crowded = std::any_of(corners_.begin(), corners_.end(), [p](Vec2 c) { return distance_between(p, c) < CORNER_SPACING; });
        if (!crowded) {
            corners_.push_back(p);
            corners_.push_back({0.0f - p.x, 0.0f - p.y});  // from 0, so that no -0 appears
        }
        return !crowded;
    };
    for (const Place& place : places) {
        add_pair({static_cast<float>(place.col) * CELL, static_cast<float>(place.row) * CELL});
    }
    // Every open cell must see a corner. Where one does not, it becomes a corner itself.
    for (int row = -MIDDLE; row <= 0; ++row) {
        for (int col = -MIDDLE; col <= MIDDLE; ++col) {
            const Vec2 p{static_cast<float>(col) * CELL, static_cast<float>(row) * CELL};
            if (is_image_half(col, row) && !wall_at(col, row) && corners_near(p).count == 0) {
                corners_.push_back(p);
                corners_.push_back({0.0f - p.x, 0.0f - p.y});  // from 0, so that no -0 appears
            }
        }
    }
}

// The length of the shortest way between every two corners, and its first step (Floyd and
// Warshall's method: for each corner k, see whether going through k shortens any way).
void RiftMap::connect_corners() {
    const std::size_t n = corners_.size();
    distance_.assign(n * n, INFINITE);
    next_.assign(n * n, 0);
    for (std::size_t a = 0; a < n; ++a) {
        distance_[a * n + a] = 0.0f;
        next_[a * n + a] = static_cast<std::uint16_t>(a);
        for (std::size_t b = a + 1; b < n; ++b) {
            if (can_walk_straight(corners_[a], corners_[b])) {
                const float d = distance_between(corners_[a], corners_[b]);
                distance_[a * n + b] = d;
                distance_[b * n + a] = d;
                next_[a * n + b] = static_cast<std::uint16_t>(b);
                next_[b * n + a] = static_cast<std::uint16_t>(a);
            }
        }
    }
    for (std::size_t k = 0; k < n; ++k) {
        for (std::size_t a = 0; a < n; ++a) {
            const float to_k = distance_[a * n + k];
            if (to_k == INFINITE) {
                continue;
            }
            for (std::size_t b = 0; b < n; ++b) {
                const float through = to_k + distance_[k * n + b];
                if (through < distance_[a * n + b]) {
                    distance_[a * n + b] = through;
                    next_[a * n + b] = next_[a * n + k];
                }
            }
        }
    }
}

RiftMap::Visible RiftMap::corners_near(Vec2 p) const {
    // How many corners to look at, nearest first, before giving up on finding more in sight.
    constexpr std::size_t MAX_LOOKS = 40;
    Visible found{};
    std::array<std::uint16_t, MAX_LOOKS> nearest{};
    std::array<float, MAX_LOOKS> squared{};
    std::size_t count = 0;
    for (std::size_t i = 0; i < corners_.size(); ++i) {
        const float dx = corners_[i].x - p.x;
        const float dy = corners_[i].y - p.y;
        const float d2 = dx * dx + dy * dy;
        if (count == MAX_LOOKS && d2 >= squared[count - 1]) {
            continue;
        }
        std::size_t place = count < MAX_LOOKS ? count++ : count - 1;
        while (place > 0 && squared[place - 1] > d2) {
            squared[place] = squared[place - 1];
            nearest[place] = nearest[place - 1];
            place -= 1;
        }
        squared[place] = d2;
        nearest[place] = static_cast<std::uint16_t>(i);
    }
    for (std::size_t i = 0; i < count && found.count < MAX_VISIBLE; ++i) {
        if (can_walk_straight(p, corners_[nearest[i]])) {
            found.corner[found.count] = nearest[i];
            found.distance[found.count] = std::sqrt(squared[i]);
            found.count += 1;
        }
    }
    return found;
}

bool RiftMap::shortest_way(Vec2 from, Vec2 to, Way& way) const {
    const Visible starts = corners_near(from);
    const Visible ends = corners_near(to);
    way.length = INFINITE;
    for (std::size_t a = 0; a < starts.count; ++a) {
        for (std::size_t b = 0; b < ends.count; ++b) {
            const float length = starts.distance[a] + distance_[starts.corner[a] * corners_.size() + ends.corner[b]] + ends.distance[b];
            if (length < way.length) {
                way = {.first = starts.corner[a], .last = ends.corner[b], .length = length};
            }
        }
    }
    return way.length != INFINITE;
}

Vec2 RiftMap::next_corner(Vec2 from, Vec2 goal) const {
    if (can_walk_straight(from, goal)) {
        return goal;
    }
    Way way{};
    if (!shortest_way(from, goal, way)) {
        return goal;
    }
    // Skips every corner that the walker can already see past. A walker that stands on a corner
    // sees the next one, so it never waits there.
    std::uint16_t at = way.first;
    while (at != way.last) {
        const std::uint16_t after = next_[at * corners_.size() + way.last];
        if (!can_walk_straight(from, corners_[after])) {
            break;
        }
        at = after;
    }
    return corners_[at];
}

float RiftMap::walking_distance(Vec2 from, Vec2 to) const {
    if (can_walk_straight(from, to)) {
        return distance_between(from, to);
    }
    Way way{};
    return shortest_way(from, to, way) ? way.length : INFINITE;
}

Vec2 RiftMap::slide(Vec2 from, Vec2 to) const {
    if (!is_wall(to)) {
        return to;
    }
    // Along the wall: only the larger part of the step, or only the smaller one, or not at all.
    const Vec2 along_x{to.x, from.y};
    const Vec2 along_y{from.x, to.y};
    const float dx = to.x > from.x ? to.x - from.x : from.x - to.x;
    const float dy = to.y > from.y ? to.y - from.y : from.y - to.y;
    const Vec2 first = dx >= dy ? along_x : along_y;
    const Vec2 second = dx >= dy ? along_y : along_x;
    return !is_wall(first) ? first : !is_wall(second) ? second : from;
}

}  // namespace lanesim
