// Movement (phase 4): minions walk, then overlapping minions push apart.
//
// A minion with a target walks straight at it until the target is inside its attack range.
// A minion without one marches along the lane. A minion that is winding up an attack
// stands still and is not pushed.
#include <algorithm>
#include <array>
#include <cmath>

#include "lane_world.hpp"
#include "phases.hpp"
#include "rift_world.hpp"

namespace lanesim {
namespace {

float march_step(const Tuning& t, std::uint32_t now) {
    std::uint32_t steps = 0;
    if (now >= t.speed_first_step) {
        steps = std::min(t.speed_max_steps, 1 + (now - t.speed_first_step) / t.speed_step_interval);
    }
    return t.march_per_tick[std::min<std::size_t>(steps, MAX_SPEED_STEPS)];
}

// Where `m` stands after this tick's walk. Marching along its lane can move its `leg` on.
template <class S, class T>
Vec2 walk(const S& before, const T& t, std::size_t team, Minion& m, float step) {
    const KindTuning& kind = t.kinds[static_cast<std::size_t>(m.kind)];
    const TargetSpot target = locate_target(before, t, static_cast<Team>(team), m.target);
    if (target.found) {
        const float reach = minion_attack_range(t, m) + kind.radius + target.radius;
        const float dx = target.pos.x - m.pos.x;
        const float dy = target.pos.y - m.pos.y;
        const float distance = std::sqrt(dx * dx + dy * dy);
        if (distance <= reach) {
            return m.pos;
        }
        // Stops half a unit inside its range, so that rounding cannot leave it just outside.
        const float move = std::min(step, distance - reach + 0.5f);
        return {m.pos.x + dx / distance * move, m.pos.y + dy / distance * move};
    }
    const Vec2 ahead = march_direction(t, static_cast<Team>(team), m);
    const float length = std::sqrt(ahead.x * ahead.x + ahead.y * ahead.y);
    return {m.pos.x + ahead.x / length * step, m.pos.y + ahead.y / length * step};
}

// The push on minion `m` from one overlapping minion `other`. The two push apart along the
// line between their centres, each by half of the overlap.
//
// When the centres are level in y, that line gives no way around, and a minion walking
// behind another would stay behind it for good. So the offset is given one unit of y by a
// rule that maps through the mirror: of two allies the one with the higher serial goes to
// the side its serial's parity names, and the other goes the opposite way. Of two enemies
// each goes to its own team's left: "left" is positive y for team 0, which walks toward positive x.
Vec2 push_from(const Tuning& t, std::size_t team, const Minion& m, std::size_t other_team, const Minion& other) {
    const float room = t.kinds[static_cast<std::size_t>(m.kind)].collision_radius +
                       t.kinds[static_cast<std::size_t>(other.kind)].collision_radius;
    float dx = m.pos.x - other.pos.x;
    float dy = m.pos.y - other.pos.y;
    const float squared = dx * dx + dy * dy;
    if (squared >= room * room) {
        return {0.0f, 0.0f};
    }
    // The same rule serves two minions so close that the square of their offset rounds to
    // zero: that offset gives no direction either, and dividing by its length would not
    // give a number.
    if (dy == 0.0f || squared == 0.0f) {
        if (team == other_team) {
            const std::uint32_t higher = std::max(m.serial, other.serial);
            const float higher_side = (higher % 2 == 1 ? 1.0f : -1.0f) * side_of(team);
            dy = m.serial == higher ? higher_side : -higher_side;
        } else {
            dy = side_of(team);
        }
    }
    const float distance = std::sqrt(dx * dx + dy * dy);
    const float half_overlap = std::max(room - distance, 0.0f) * 0.5f;
    return {dx / distance * half_overlap, dy / distance * half_overlap};
}

}  // namespace

template <class S, class T>
void move_minions(S& s, const T& t, const Rosters<S>& rosters) {
    const float step = march_step(t, now_subticks(s));
    // Where each living minion stands after walking. Nobody reads another's new position
    // before all have walked.
    std::array<std::array<Vec2, S::MINIONS>, TEAMS> walked{};
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (std::size_t lane = 0; lane < S::LANES; ++lane) {
            for (std::size_t n = 0; n < rosters[team].count[lane]; ++n) {
                const std::uint8_t slot = rosters[team].slots[lane][n];
                Minion& m = s.minions[team][slot];
                const float own_step = minion_step(s, t, static_cast<Team>(team), m, step);
                walked[team][slot] = m.action == Action::Free ? walk_around_walls(t, m.pos, walk(s, t, team, m, own_step)) : m.pos;
            }
        }
    }
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (std::size_t lane = 0; lane < S::LANES; ++lane) {
            for (std::size_t n = 0; n < rosters[team].count[lane]; ++n) {
                const std::uint8_t slot = rosters[team].slots[lane][n];
                s.minions[team][slot].pos = walked[team][slot];
            }
        }
    }

    std::array<std::array<Vec2, S::MINIONS>, TEAMS>& pushed = walked;  // the same memory, now for the second half
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (std::size_t lane = 0; lane < S::LANES; ++lane) {
            for (std::size_t n = 0; n < rosters[team].count[lane]; ++n) {
                const std::uint8_t i = rosters[team].slots[lane][n];
                const Minion& m = s.minions[team][i];
                Vec2 to = m.pos;
                if (m.action == Action::Free) {
                    Vec2 push{0.0f, 0.0f};
                    const bool all_lanes = lanes_meet(t, m.pos);
                    // Allies first, then enemies. A sum of floats depends on its order, so both
                    // teams must add their pushes up in the same one to stay mirror images. For
                    // the same reason the own lane comes first, and then the others from the top
                    // lane down for team 0 and from the bottom lane up for team 1.
                    const std::array<std::size_t, TEAMS> allies_then_enemies{team, 1 - team};
                    for (const std::size_t other_team : allies_then_enemies) {
                        for (std::size_t k = 0; k <= S::LANES; ++k) {
                            const std::size_t other_lane = k == 0 ? lane : team == 0 ? k - 1 : S::LANES - k;
                            if (k > 0 && (other_lane == lane || !all_lanes)) {
                                continue;
                            }
                            for (std::size_t o = 0; o < rosters[other_team].count[other_lane]; ++o) {
                                const std::uint8_t j = rosters[other_team].slots[other_lane][o];
                                if (other_team == team && j == i) {
                                    continue;
                                }
                                const Vec2 p = push_from(t, team, m, other_team, s.minions[other_team][j]);
                                push.x += p.x;
                                push.y += p.y;
                            }
                        }
                    }
                    const float length = std::sqrt(push.x * push.x + push.y * push.y);
                    if (length > t.separation_per_tick) {
                        push.x = push.x / length * t.separation_per_tick;
                        push.y = push.y / length * t.separation_per_tick;
                    }
                    to.x += push.x;
                    to.y += push.y;
                }
                pushed[team][i] = keep_minion_inside(t, m.pos, to);
            }
        }
    }
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (std::size_t lane = 0; lane < S::LANES; ++lane) {
            for (std::size_t n = 0; n < rosters[team].count[lane]; ++n) {
                const std::uint8_t slot = rosters[team].slots[lane][n];
                s.minions[team][slot].pos = pushed[team][slot];
            }
        }
    }
}

template void move_minions(State&, const Tuning&, const Rosters<State>&);
template void move_minions(RiftState&, const RiftTuning&, const Rosters<RiftState>&);

}  // namespace lanesim
