// Sight: which units each team sees, where it last saw the enemy champions, and what it knows of
// the camps.
//
// A team sees what one of its champions, minions, structures or wards sees. A unit sees a point
// within its radius when no wall stands between them. Brush hides what is in it from everybody
// outside that patch. Structures are always seen, and nobody sees an enemy ward.
#include "rift_world.hpp"

namespace lanesim {
namespace {

// Something that looks.
struct Eye {
    Vec2 pos;
    float radius_squared;
    std::uint8_t brush;  // the patch it stands in, 0 for none
};

struct Eyes {
    std::array<Eye, TEAM_SIZE + WARD_SLOTS + STRUCTURES> eyes;
    std::size_t champions_and_wards;  // these come first
    std::size_t count;
};

float squared(std::int32_t radius) { return static_cast<float>(radius) * static_cast<float>(radius); }

Eyes eyes_of(const RiftState& s, const RiftTuning& t, std::size_t team) {
    const VisionValues& v = t.rift.vision;
    Eyes out{};
    for (const Champion& c : s.champions[team]) {
        if (c.alive == 1) {
            out.eyes[out.count++] = {.pos = c.pos, .radius_squared = squared(v.champion), .brush = t.map->brush_at(c.pos)};
        }
    }
    for (std::size_t slot = 0; slot < WARD_SLOTS; ++slot) {
        const Ward& w = s.wards[team][slot];
        if (w.alive == 1) {
            const std::int32_t radius = slot >= FIRST_SHRINE ? t.rift.camps.shrine_radius : v.ward;
            out.eyes[out.count++] = {.pos = w.pos, .radius_squared = squared(radius), .brush = t.map->brush_at(w.pos)};
        }
    }
    out.champions_and_wards = out.count;
    for (std::size_t slot = 0; slot < STRUCTURES; ++slot) {
        if (s.towers[team][slot].alive == 1) {
            out.eyes[out.count++] = {.pos = t.structures[team][slot], .radius_squared = squared(v.structure), .brush = 0};
        }
    }
    return out;
}

bool sees(const RiftTuning& t, const Eye& eye, Vec2 p, std::uint8_t brush) {
    return distance_squared(eye.pos, p) <= eye.radius_squared && (brush == 0 || brush == eye.brush) && t.map->can_see_past_walls(eye.pos, p);
}

bool any_eye_sees(const RiftTuning& t, const Eyes& eyes, std::size_t count, Vec2 p, std::uint8_t brush) {
    for (std::size_t i = 0; i < count; ++i) {
        if (sees(t, eyes.eyes[i], p, brush)) {
            return true;
        }
    }
    return false;
}

// Whether a minion of `team` in one of the lanes sees the point. Two minions of one lane have open
// ground between them, so walls are looked for only when a champion or another lane is concerned.
bool any_minion_sees(const RiftState& s, const RiftTuning& t, const Roster<RiftState>& roster, std::size_t team, Vec2 p, std::uint8_t brush, std::size_t own_lane) {
    const float radius_squared = squared(t.rift.vision.minion);
    for (std::size_t lane = 0; lane < LANE_COUNT; ++lane) {
        for (std::size_t n = 0; n < roster.count[lane]; ++n) {
            const Vec2 from = s.minions[team][roster.slots[lane][n]].pos;
            if (distance_squared(from, p) <= radius_squared && (brush == 0 || brush == t.map->brush_at(from)) &&
                (lane == own_lane || t.map->can_see_past_walls(from, p))) {
                return true;
            }
        }
    }
    return false;
}

// Marks the minions that stand near a champion of their team with the Baron's buff.
void strengthen_minions(RiftState& s, const RiftTuning& t, const Rosters<RiftState>& rosters) {
    const std::uint32_t now = now_subticks(s);
    const float reach = static_cast<float>(t.rift.pit.baron_aura);
    for (std::size_t team = 0; team < TEAMS; ++team) {
        bool any = false;
        for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
            any = any || (s.champions[team][i].alive == 1 && s.fighters[team][i].baron_until > now);
        }
        for (std::size_t lane = 0; lane < LANE_COUNT; ++lane) {
            for (std::size_t n = 0; n < rosters[team].count[lane]; ++n) {
                Minion& m = s.minions[team][rosters[team].slots[lane][n]];
                bool near = false;
                for (std::size_t i = 0; i < TEAM_SIZE && any && !near; ++i) {
                    near = s.champions[team][i].alive == 1 && s.fighters[team][i].baron_until > now &&
                           distance_squared(s.champions[team][i].pos, m.pos) <= reach * reach;
                }
                m.marks = with_bit(m.marks, STRENGTHENED_BIT, near);
            }
        }
    }
}

bool sees_a_monster_of(const RiftState& s, std::size_t camp, std::size_t team) {
    for (std::size_t slot = CAMP_SLOTS[camp]; slot < CAMP_SLOTS[camp + 1]; ++slot) {
        if (s.monsters[slot].alive == 1 && has_bit(s.monsters[slot].seen_by, team)) {
            return true;
        }
    }
    return false;
}

// What a team that looks at a camp's place learns, and what it expects when it knew the time. A
// place where it sees no monster is empty to it, also while somebody holds the monsters elsewhere.
// The two pits are different: every death there is announced, so without one the monster lives.
void update_camp_knowledge(RiftState& s, const RiftTuning& t, const std::array<Eyes, TEAMS>& eyes) {
    const std::uint32_t now = now_subticks(s);
    for (std::size_t camp = 0; camp < CAMPS; ++camp) {
        Camp& c = s.camps[camp];
        for (std::size_t team = 0; team < TEAMS; ++team) {
            if (c.known_spawn_at[team] != 0 && c.known_spawn_at[team] <= now) {
                c.known_spawn_at[team] = 0;
                c.believed_alive[team] = 1;
            }
            if (sees_a_monster_of(s, camp, team)) {
                c.believed_alive[team] = 1;
                c.known_spawn_at[team] = 0;
            } else if (camp < DRAGON_CAMP &&
                       (t.rift.game.fog == 0 || any_eye_sees(t, eyes[team], eyes[team].champions_and_wards, t.camps[camp], t.map->brush_at(t.camps[camp])))) {
                c.believed_alive[team] = 0;
            }
        }
    }
}

}  // namespace

void refresh_vision(RiftState& s, const RiftTuning& t) {
    const std::uint32_t now = now_subticks(s);
    const bool fog = t.rift.game.fog == 1;
    const Rosters<RiftState> rosters = living_minions(s);
    const std::array<Eyes, TEAMS> eyes{eyes_of(s, t, 0), eyes_of(s, t, 1)};
    strengthen_minions(s, t, rosters);

    for (std::size_t looking = 0; looking < TEAMS; ++looking) {
        const std::size_t seen = 1 - looking;
        const Eyes& own = eyes[looking];
        const Roster<RiftState>& minions = rosters[looking];
        for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
            const Champion& c = s.champions[seen][i];
            Fighter& f = s.fighters[seen][i];
            const std::uint8_t brush = t.map->brush_at(c.pos);
            const bool visible = c.alive == 1 && (!fog || f.revealed_until > now || any_eye_sees(t, own, own.count, c.pos, brush) ||
                                                  any_minion_sees(s, t, minions, looking, c.pos, brush, LANE_COUNT));
            f.seen_by = with_bit(f.seen_by, looking, visible);
            if (visible) {
                s.sides[looking].enemies[i] = {.pos = c.pos, .at = now};
            }
        }
        for (std::size_t lane = 0; lane < LANE_COUNT; ++lane) {
            for (std::size_t n = 0; n < rosters[seen].count[lane]; ++n) {
                Minion& m = s.minions[seen][rosters[seen].slots[lane][n]];
                const std::uint8_t brush = t.map->brush_at(m.pos);
                const bool visible = !fog || any_minion_sees(s, t, minions, looking, m.pos, brush, lane) || any_eye_sees(t, own, own.count, m.pos, brush);
                m.marks = with_bit(m.marks, looking, visible);
            }
        }
        for (Monster& m : s.monsters) {
            if (m.alive == 1) {
                const bool visible = !fog || any_eye_sees(t, own, own.champions_and_wards, m.pos, t.map->brush_at(m.pos));
                m.seen_by = with_bit(m.seen_by, looking, visible);
            }
        }
    }
    // A look at the camps' places once a second is enough to learn that one is empty.
    if (s.tick % TICKS_PER_SECOND < VISION_EVERY) {
        update_camp_knowledge(s, t, eyes);
    }
}

}  // namespace lanesim
