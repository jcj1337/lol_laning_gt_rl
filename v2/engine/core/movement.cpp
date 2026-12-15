// Movement (phase 4): minions walk, then overlapping minions push apart.
//
// A minion with a target walks straight at it until the target is inside its attack range.
// A minion without one marches along the lane. A minion that is winding up an attack
// stands still and is not pushed.
#include <algorithm>
#include <array>
#include <cmath>

#include "phases.hpp"

namespace lanesim {
namespace {

float march_step(const State& s, const Tuning& t) {
    const std::uint32_t now = now_subticks(s);
    std::uint32_t steps = 0;
    if (now >= t.speed_first_step) {
        steps = std::min(t.speed_max_steps, 1 + (now - t.speed_first_step) / t.speed_step_interval);
    }
    return t.march_per_tick[std::min<std::size_t>(steps, MAX_SPEED_STEPS)];
}

// Team 0 walks toward positive x, and "left" for it is positive y. Team 1 is the mirror image.
float side_of(std::size_t team) { return team == 0 ? 1.0f : -1.0f; }

Vec2 walk(const State& before, const Tuning& t, std::size_t team, const Minion& m, float step) {
    const KindTuning& kind = t.kinds[static_cast<std::size_t>(m.kind)];
    const TargetSpot target = locate_target(before, t, static_cast<Team>(team), m.target);
    if (target.found) {
        const float reach = kind.attack_range + kind.radius + target.radius;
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
    // Marching: toward the centre line of the lane, a fixed distance ahead.
    const float dx = side_of(team) * t.march_lookahead;
    const float dy = -m.pos.y;
    const float length = std::sqrt(dx * dx + dy * dy);
    return {m.pos.x + dx / length * step, m.pos.y + dy / length * step};
}

// The push on minion `m` from one overlapping minion `other`. The two push apart along the
// line between their centres, each by half of the overlap.
//
// When the centres are level in y, that line gives no way around, and a minion walking
// behind another would stay behind it for good. So the offset is given one unit of y by a
// rule that maps through the mirror: of two allies the one with the higher serial goes to
// the side its serial's parity names, and the other goes the opposite way. Of two enemies
// each goes to its own team's left.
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

void move_minions(State& s, const Tuning& t) {
    const float step = march_step(s, t);
    {
        const State before = s;
        for (std::size_t team = 0; team < TEAMS; ++team) {
            for (Minion& m : s.minions[team]) {
                if (m.alive == 1 && m.action == Action::Free) {
                    m.pos = walk(before, t, team, m, step);
                }
            }
        }
    }

    const auto walked = s.minions;
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (std::size_t i = 0; i < MINIONS_PER_TEAM; ++i) {
            Minion& m = s.minions[team][i];
            if (m.alive == 0) {
                continue;
            }
            if (m.action == Action::Free) {
                Vec2 push{0.0f, 0.0f};
                // Allies first, then enemies. A sum of floats depends on its order, so both
                // teams must add their pushes up in the same one to stay mirror images.
                const std::array<std::size_t, TEAMS> allies_then_enemies{team, 1 - team};
                for (const std::size_t other_team : allies_then_enemies) {
                    for (std::size_t j = 0; j < MINIONS_PER_TEAM; ++j) {
                        const Minion& other = walked[other_team][j];
                        if (other.alive == 1 && !(other_team == team && j == i)) {
                            const Vec2 p = push_from(t, team, walked[team][i], other_team, other);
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
                m.pos.x += push.x;
                m.pos.y += push.y;
            }
            // The lane's sides and ends are walls.
            m.pos.x = std::clamp(m.pos.x, -t.spawn_x, t.spawn_x);
            m.pos.y = std::clamp(m.pos.y, -t.half_width, t.half_width);
        }
    }
}

}  // namespace lanesim
