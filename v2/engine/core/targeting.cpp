// Target selection for minions and towers (phase 3).
//
// A minion's choices are ranked by the reference game's priority list, restricted to the
// units stage S2 has (docs/v2/reference_mechanics.md, "Target priority"). Within one rank
// the closest unit wins, and an exact tie goes to the lower serial. A serial maps through
// the mirror, so neither team gains from the order of the slots.
#include <limits>

#include "phases.hpp"

namespace lanesim {
namespace {

// Higher is preferred. The names say what the candidate is doing, read from physical
// state only: whom it targets and whether it has begun an attack on that target.
enum class Priority : std::uint8_t {
    None = 0,
    Tower = 1,                  // an enemy tower that can be attacked
    ClosestMinion = 2,          // an enemy minion
    TowerAttackingAlly = 3,     // an enemy tower that is attacking an allied minion
    MinionAttackingAlly = 4,    // an enemy minion that is attacking an allied minion
};

struct Candidate {
    EntityRef ref{};
    Priority priority = Priority::None;
    float distance_squared = std::numeric_limits<float>::infinity();
};

bool is_better(const Candidate& a, const Candidate& b) {
    if (a.priority != b.priority) {
        return a.priority > b.priority;
    }
    if (a.distance_squared != b.distance_squared) {
        return a.distance_squared < b.distance_squared;
    }
    return a.ref.serial < b.ref.serial;
}

// `before` is the state when the phase began. "Attacking an allied minion" is read from it.
Priority minion_priority(const State& before, Team team_of_candidate, const Minion& candidate) {
    const bool attacking_a_minion = candidate.engaged == 1 && candidate.target.kind == RefKind::Minion &&
                                    find_minion(before, enemy_of(team_of_candidate), candidate.target) != nullptr;
    return attacking_a_minion ? Priority::MinionAttackingAlly : Priority::ClosestMinion;
}

Priority tower_priority(const State& before, Team team_of_tower, std::size_t slot) {
    const Tower& tower = before.towers[team_of_tower][slot];
    const bool attacking_a_minion = tower.engaged == 1 && tower.target.kind == RefKind::Minion &&
                                    find_minion(before, enemy_of(team_of_tower), tower.target) != nullptr;
    return attacking_a_minion ? Priority::TowerAttackingAlly : Priority::Tower;
}

// The rank of whatever `ref` names, for a unit of `team`. None when the target is gone.
Priority priority_of(const State& before, Team team, EntityRef ref) {
    const Team enemy = enemy_of(team);
    if (ref.kind == RefKind::Minion) {
        const Minion* target = find_minion(before, enemy, ref);
        return target != nullptr ? minion_priority(before, enemy, *target) : Priority::None;
    }
    if (ref.kind == RefKind::Tower && tower_is_exposed(before, enemy, ref.slot)) {
        return tower_priority(before, enemy, ref.slot);
    }
    return Priority::None;
}

// The best target within the acquisition range of a minion of `team` standing at `pos`.
Candidate best_for_minion(const State& before, const Tuning& t, Team team, const Minion& m) {
    const Vec2 pos = m.pos;
    const float acquisition = t.kinds[static_cast<std::size_t>(m.kind)].acquisition_range;
    const Team enemy = enemy_of(team);
    Candidate best;
    for (std::size_t slot = 0; slot < MINIONS_PER_TEAM; ++slot) {
        const Minion& other = before.minions[enemy][slot];
        if (other.alive == 0) {
            continue;
        }
        const float d2 = distance_squared(pos, other.pos);
        if (d2 > acquisition * acquisition) {
            continue;
        }
        const Candidate candidate{.ref = {.serial = other.serial, .kind = RefKind::Minion, .slot = static_cast<std::uint8_t>(slot), .reserved = 0},
                                  .priority = minion_priority(before, enemy, other),
                                  .distance_squared = d2};
        if (is_better(candidate, best)) {
            best = candidate;
        }
    }
    for (std::size_t slot = 0; slot < TOWERS_PER_TEAM; ++slot) {
        if (!tower_is_exposed(before, enemy, slot)) {
            continue;
        }
        const float reach = acquisition + t.tower_radius;
        const float d2 = distance_squared(pos, tower_position(t, enemy, slot));
        if (d2 > reach * reach) {
            continue;
        }
        const Candidate candidate{.ref = {.serial = 0, .kind = RefKind::Tower, .slot = static_cast<std::uint8_t>(slot), .reserved = 0},
                                  .priority = tower_priority(before, enemy, slot),
                                  .distance_squared = d2};
        if (is_better(candidate, best)) {
            best = candidate;
        }
    }
    return best;
}

void select_for_minion(Minion& m, const State& before, const Tuning& t, Team team) {
    const std::uint32_t now = now_subticks(before);
    const Priority current = priority_of(before, team, m.target);
    if (current != Priority::None) {
        // A minion looks for something better at intervals, never in the middle of an attack,
        // and switches only to a higher rank.
        if (m.action == Action::Free && now >= m.retarget_at) {
            const Candidate best = best_for_minion(before, t, team, m);
            if (best.priority > current) {
                m.target = best.ref;
                m.engaged = 0;
            }
            m.retarget_at = now + t.retarget_interval;
        }
        return;
    }
    // The target is gone, or there never was one. An attack that was winding up does not
    // happen, and its attack timer goes back to where the attack began.
    if (m.action == Action::WindingUp) {
        m.attack_ready_at = m.windup_ends_at - t.kinds[static_cast<std::size_t>(m.kind)].attack_windup;
        m.windup_ends_at = 0;
        m.action = Action::Free;
    }
    m.engaged = 0;
    m.target = best_for_minion(before, t, team, m).ref;
    if (m.target.kind != RefKind::None) {
        m.retarget_at = now + t.retarget_interval;
    }
}

// Lower is preferred by a tower: siege, then melee, then caster.
int tower_tier(MinionKind kind) {
    switch (kind) {
        case MinionKind::Siege:
            return 0;
        case MinionKind::Melee:
            return 1;
        case MinionKind::Caster:
            return 2;
    }
    return 3;
}

bool tower_reaches(const Tuning& t, Vec2 tower_pos, const Minion& m) {
    const float reach = t.tower_attack_range + t.kinds[static_cast<std::size_t>(m.kind)].radius;
    return distance_squared(tower_pos, m.pos) <= reach * reach;
}

// A tower keeps its target until the target dies or leaves its range.
void select_for_tower(Tower& tower, const State& before, const Tuning& t, Team team, std::size_t slot) {
    const Team enemy = enemy_of(team);
    const Vec2 pos = tower_position(t, team, slot);
    const Minion* current = find_minion(before, enemy, tower.target);
    if (current != nullptr && tower_reaches(t, pos, *current)) {
        return;
    }
    if (tower.action == Action::WindingUp) {
        tower.attack_ready_at = tower.windup_ends_at - t.tower_attack_windup;
        tower.windup_ends_at = 0;
        tower.action = Action::Free;
    }
    tower.engaged = 0;
    tower.target = {};
    int best_tier = 3;
    float best_d2 = std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < MINIONS_PER_TEAM; ++i) {
        const Minion& m = before.minions[enemy][i];
        if (m.alive == 0 || !tower_reaches(t, pos, m)) {
            continue;
        }
        const int tier = tower_tier(m.kind);
        const float d2 = distance_squared(pos, m.pos);
        const bool better = tier != best_tier ? tier < best_tier
                            : d2 != best_d2   ? d2 < best_d2
                                              : m.serial < tower.target.serial;
        if (better) {
            best_tier = tier;
            best_d2 = d2;
            tower.target = {.serial = m.serial, .kind = RefKind::Minion, .slot = static_cast<std::uint8_t>(i), .reserved = 0};
        }
    }
}

}  // namespace

TargetSpot locate_target(const State& s, const Tuning& t, Team team, EntityRef ref) {
    const Team enemy = enemy_of(team);
    if (ref.kind == RefKind::Minion) {
        const Minion* target = find_minion(s, enemy, ref);
        if (target != nullptr) {
            return {true, target->pos, t.kinds[static_cast<std::size_t>(target->kind)].radius};
        }
    } else if (ref.kind == RefKind::Tower && tower_is_exposed(s, enemy, ref.slot)) {
        return {true, tower_position(t, enemy, ref.slot), t.tower_radius};
    }
    return {false, {}, 0.0f};
}

void select_targets(State& s, const Tuning& t) {
    const State before = s;
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (Minion& m : s.minions[team]) {
            if (m.alive == 1) {
                select_for_minion(m, before, t, static_cast<Team>(team));
            }
        }
        for (std::size_t slot = 0; slot < TOWERS_PER_TEAM; ++slot) {
            if (s.towers[team][slot].alive == 1) {
                select_for_tower(s.towers[team][slot], before, t, static_cast<Team>(team), slot);
            }
        }
    }
}

}  // namespace lanesim
