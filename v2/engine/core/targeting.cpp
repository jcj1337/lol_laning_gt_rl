// Target selection for minions and towers (phase 3).
//
// A minion's choices are ranked by the reference game's priority list
// (docs/v2/reference_mechanics.md, "Target priority"). Within one rank the closest unit
// wins, and an exact tie goes to the lower serial. A serial maps through the mirror, so
// neither team gains from the order of the slots.
//
// Champions enter the list at both ends. An enemy champion is the last choice, unless it
// has just attacked the allied champion near this minion: then it is the first. That is the
// reference game's "call for help", and it is read from physical state only.
#include <array>
#include <limits>

#include "lane_world.hpp"
#include "phases.hpp"
#include "rift_world.hpp"

namespace lanesim {
namespace {

// Higher is preferred. The names say what the candidate is doing, read from physical
// state only: whom it targets and whether it has begun an attack on that target.
enum class Priority : std::uint8_t {
    None = 0,
    ClosestChampion = 1,                // an enemy champion
    Tower = 2,                          // an enemy tower that can be attacked
    ClosestMinion = 3,                  // an enemy minion
    TowerAttackingAlly = 4,             // an enemy tower that is attacking an allied minion
    MinionAttackingAlly = 5,            // an enemy minion that is attacking an allied minion
    MinionAttackingAlliedChampion = 6,  // an enemy minion that is attacking an allied champion
    ChampionAttackingAlliedChampion = 7,  // an enemy champion, while the call for help lasts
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

// "Attacking an allied minion" is read from the state at the beginning of the phase, as is
// everything else here: select_targets writes nothing back before every unit has chosen.
template <class S>
Priority minion_priority(const S& before, Team team_of_candidate, const Minion& candidate) {
    if (candidate.engaged == 1 && candidate.target.kind == RefKind::Champion &&
        champions_of(before, enemy_of(team_of_candidate))[candidate.target.slot].alive == 1) {
        return Priority::MinionAttackingAlliedChampion;
    }
    const bool attacking_a_minion = candidate.engaged == 1 && candidate.target.kind == RefKind::Minion &&
                                    find_minion(before, enemy_of(team_of_candidate), candidate.target) != nullptr;
    return attacking_a_minion ? Priority::MinionAttackingAlly : Priority::ClosestMinion;
}

// The rank of enemy champion `i` for minion `m` of `team`, or None when that champion is
// dead, unseen or outside the minion's acquisition range. The same range decides whether a minion
// keeps a champion as its target, so a champion that walks away is let go (decision D-81).
template <class S, class T>
Priority champion_priority(const S& before, const T& t, Team team, const Minion& m, std::size_t i) {
    const Team enemy = enemy_of(team);
    const Champion& foe = champions_of(before, enemy)[i];
    const float acquisition = t.kinds[static_cast<std::size_t>(m.kind)].acquisition_range;
    if (foe.alive == 0 || distance_squared(m.pos, foe.pos) > acquisition * acquisition || !sees_champion(before, team, i)) {
        return Priority::None;
    }
    // The call for help: the enemy champion has begun an attack on an allied champion, and
    // that ally stands near this minion. A minion that is attacking a tower does not answer.
    const Champion& ally = champions_of(before, team)[attacked_ally(before, enemy, i)];
    const bool attacking_a_tower = m.engaged == 1 && m.target.kind == RefKind::Tower;
    const bool called = foe.help_until > now_subticks(before) && ally.alive == 1 && !attacking_a_tower &&
                        distance_squared(m.pos, ally.pos) <= t.help_range * t.help_range;
    return called ? Priority::ChampionAttackingAlliedChampion : Priority::ClosestChampion;
}

template <class S>
Priority tower_priority(const S& before, Team team_of_tower, std::size_t slot) {
    const Tower& tower = before.towers[team_of_tower][slot];
    const bool attacking_a_minion = tower.engaged == 1 && tower.target.kind == RefKind::Minion &&
                                    find_minion(before, enemy_of(team_of_tower), tower.target) != nullptr;
    return attacking_a_minion ? Priority::TowerAttackingAlly : Priority::Tower;
}

// The rank of minion `m`'s current target. None when the target is gone.
template <class S, class T>
Priority priority_of(const S& before, const T& t, Team team, const Minion& m) {
    const Team enemy = enemy_of(team);
    const EntityRef ref = m.target;
    if (ref.kind == RefKind::Champion) {
        return champion_priority(before, t, team, m, ref.slot);
    }
    if (ref.kind == RefKind::Minion) {
        const Minion* target = find_minion(before, enemy, ref);
        return target != nullptr ? minion_priority(before, enemy, *target) : Priority::None;
    }
    if (ref.kind == RefKind::Tower && tower_is_exposed(before, enemy, ref.slot)) {
        return tower_priority(before, enemy, ref.slot);
    }
    return Priority::None;
}

// The best target within the acquisition range of a minion of `team`. Minions of another lane
// count only where lanes meet, which is in the bases of the full map.
template <class S, class T>
Candidate best_for_minion(const S& before, const T& t, const Rosters<S>& rosters, Team team, const Minion& m) {
    const Vec2 pos = m.pos;
    const float acquisition = t.kinds[static_cast<std::size_t>(m.kind)].acquisition_range;
    const Team enemy = enemy_of(team);
    Candidate best;
    const bool all_lanes = lanes_meet(t, pos);
    for (std::size_t lane = 0; lane < S::LANES; ++lane) {
        if (lane != m.lane && !all_lanes) {
            continue;
        }
        for (std::size_t n = 0; n < rosters[enemy].count[lane]; ++n) {
            const std::uint8_t slot = rosters[enemy].slots[lane][n];
            const Minion& other = before.minions[enemy][slot];
            const float d2 = distance_squared(pos, other.pos);
            if (d2 > acquisition * acquisition) {
                continue;
            }
            const Candidate candidate{.ref = {.serial = other.serial, .kind = RefKind::Minion, .slot = slot, .reserved = 0},
                                      .priority = minion_priority(before, enemy, other),
                                      .distance_squared = d2};
            if (is_better(candidate, best)) {
                best = candidate;
            }
        }
    }
    for (std::size_t slot = 0; slot < S::TOWERS; ++slot) {
        if (!tower_is_exposed(before, enemy, slot)) {
            continue;
        }
        const float reach = acquisition + tower_radius(t, slot);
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
    for (std::size_t i = 0; i < S::CHAMPIONS; ++i) {
        const Candidate champion{.ref = {.serial = 0, .kind = RefKind::Champion, .slot = static_cast<std::uint8_t>(i), .reserved = 0},
                                 .priority = champion_priority(before, t, team, m, i),
                                 .distance_squared = distance_squared(pos, champions_of(before, enemy)[i].pos)};
        if (champion.priority != Priority::None && is_better(champion, best)) {
            best = champion;
        }
    }
    return best;
}

// Whether an enemy champion that `m` can answer has just attacked an allied champion near it.
template <class S, class T>
bool is_called(const S& before, const T& t, Team team, const Minion& m) {
    for (std::size_t i = 0; i < S::CHAMPIONS; ++i) {
        if (champion_priority(before, t, team, m, i) == Priority::ChampionAttackingAlliedChampion) {
            return true;
        }
    }
    return false;
}

template <class S, class T>
void select_for_minion(Minion& m, const S& before, const T& t, const Rosters<S>& rosters, Team team) {
    const std::uint32_t now = now_subticks(before);
    const Priority current = priority_of(before, t, team, m);
    if (current != Priority::None) {
        // A minion looks for something better at intervals, never in the middle of an attack,
        // and switches only to a higher rank. A call for help does not wait for the interval.
        const bool may_switch = m.action == Action::Free &&
                                (now >= m.retarget_at || (current != Priority::ChampionAttackingAlliedChampion && is_called(before, t, team, m)));
        if (may_switch) {
            const Candidate best = best_for_minion(before, t, rosters, team, m);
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
    m.target = best_for_minion(before, t, rosters, team, m).ref;
    if (m.target.kind != RefKind::None) {
        m.retarget_at = now + t.retarget_interval;
    }
}

// Lower is preferred by a tower: siege, then melee, then caster.
int tower_tier(MinionKind kind) {
    switch (kind) {
        case MinionKind::Siege:
        case MinionKind::Super:
        case MinionKind::Herald:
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

bool tower_reaches_champion(const Tuning& t, Vec2 tower_pos, const Champion& c) {
    const float reach = t.tower_attack_range + t.champion_radius;
    return c.alive == 1 && distance_squared(tower_pos, c.pos) <= reach * reach;
}

inline constexpr std::size_t NOBODY = 255;

// The closest enemy champion the tower reaches, of all of them or of those that damaged an
// allied champion near the tower in the last tick. NOBODY when there is none.
template <class S, class T>
std::size_t closest_champion(const S& before, const T& t, Team team, Vec2 tower_pos, bool only_attackers) {
    const Team enemy = enemy_of(team);
    std::size_t best = NOBODY;
    float best_d2 = std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < S::CHAMPIONS; ++i) {
        const Champion& foe = champions_of(before, enemy)[i];
        if (!tower_reaches_champion(t, tower_pos, foe) || !sees_champion(before, team, i)) {
            continue;
        }
        bool counts = !only_attackers;
        for (std::size_t a = 0; a < S::CHAMPIONS && !counts; ++a) {
            const Champion& ally = champions_of(before, team)[a];
            counts = was_hit_last_tick(before, team, a, i) && ally.alive == 1 &&
                     distance_squared(tower_pos, ally.pos) <= t.tower_switch_range * t.tower_switch_range;
        }
        const float d2 = distance_squared(tower_pos, foe.pos);
        if (counts && d2 < best_d2) {
            best = i;
            best_d2 = d2;
        }
    }
    return best;
}

EntityRef champion_ref(std::size_t i) { return {.serial = 0, .kind = RefKind::Champion, .slot = static_cast<std::uint8_t>(i), .reserved = 0}; }

// A tower keeps its target until the target dies or leaves its range, with one exception:
// an enemy champion that has just damaged an allied champion near the tower becomes the
// target at once. The tower does not remember: an attacker that was out of its range when the
// damage landed is let go, and only new damage calls the tower again (decision D-131).
template <class S, class T>
void select_for_tower(Tower& tower, const S& before, const T& t, const Rosters<S>& rosters, Team team, std::size_t slot) {
    const Team enemy = enemy_of(team);
    const Vec2 pos = tower_position(t, team, slot);
    const std::size_t attacker = closest_champion(before, t, team, pos, true);
    const Minion* current = find_minion(before, enemy, tower.target);
    const bool keeps = (current != nullptr && tower_reaches(t, pos, *current)) ||
                       (tower.target.kind == RefKind::Champion && sees_champion(before, team, tower.target.slot) &&
                        tower_reaches_champion(t, pos, champions_of(before, enemy)[tower.target.slot]));
    if (keeps && !(attacker != NOBODY && tower.target.kind != RefKind::Champion)) {
        return;
    }
    if (tower.action == Action::WindingUp) {
        tower.attack_ready_at = tower.windup_ends_at - t.tower_attack_windup;
        tower.windup_ends_at = 0;
        tower.action = Action::Free;
    }
    tower.engaged = 0;
    tower.target = {};
    if (attacker != NOBODY) {
        tower.target = champion_ref(attacker);
        return;
    }
    int best_tier = 3;
    float best_d2 = std::numeric_limits<float>::infinity();
    for (std::size_t lane = 0; lane < S::LANES; ++lane) {
        for (std::size_t n = 0; n < rosters[enemy].count[lane]; ++n) {
            const std::uint8_t i = rosters[enemy].slots[lane][n];
            const Minion& m = before.minions[enemy][i];
            if (!tower_reaches(t, pos, m)) {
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
                tower.target = {.serial = m.serial, .kind = RefKind::Minion, .slot = i, .reserved = 0};
            }
        }
    }
    // A champion is a tower's last choice.
    if (tower.target.kind == RefKind::None) {
        const std::size_t closest = closest_champion(before, t, team, pos, false);
        if (closest != NOBODY) {
            tower.target = champion_ref(closest);
        }
    }
}

}  // namespace

template <class S, class T>
TargetSpot locate_target(const S& s, const T& t, Team team, EntityRef ref) {
    const Team enemy = enemy_of(team);
    if (ref.kind == RefKind::Minion) {
        const Minion* target = find_minion(s, enemy, ref);
        if (target != nullptr) {
            return {true, target->pos, t.kinds[static_cast<std::size_t>(target->kind)].radius};
        }
    } else if (ref.kind == RefKind::Tower && tower_is_exposed(s, enemy, ref.slot)) {
        return {true, tower_position(t, enemy, ref.slot), tower_radius(t, ref.slot)};
    } else if (ref.kind == RefKind::Champion && champions_of(s, enemy)[ref.slot].alive == 1) {
        return {true, champions_of(s, enemy)[ref.slot].pos, t.champion_radius};
    } else if constexpr (S::MONSTERS > 0) {
        return locate_monster(s, t, ref);
    }
    return {false, {}, 0.0f};
}

template <class S, class T>
void select_targets(S& s, const T& t, const Rosters<S>& rosters) {
    // Every unit chooses into a copy, and the copies are written back at the end, so all of
    // them read the state as it was when the phase began.
    std::array<std::array<Minion, S::MINIONS>, TEAMS> minions{};  // set for the living only
    std::array<std::array<Tower, S::TOWERS>, TEAMS> towers = s.towers;
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (std::size_t lane = 0; lane < S::LANES; ++lane) {
            for (std::size_t n = 0; n < rosters[team].count[lane]; ++n) {
                const std::uint8_t slot = rosters[team].slots[lane][n];
                minions[team][slot] = s.minions[team][slot];
                select_for_minion(minions[team][slot], s, t, rosters, static_cast<Team>(team));
            }
        }
        for (std::size_t slot = 0; slot < S::TOWERS; ++slot) {
            if (towers[team][slot].alive == 1 && tower_shoots(s, slot)) {
                select_for_tower(towers[team][slot], s, t, rosters, static_cast<Team>(team), slot);
            }
        }
    }
    s.towers = towers;
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (std::size_t lane = 0; lane < S::LANES; ++lane) {
            for (std::size_t n = 0; n < rosters[team].count[lane]; ++n) {
                const std::uint8_t slot = rosters[team].slots[lane][n];
                s.minions[team][slot] = minions[team][slot];
            }
        }
    }
}

template TargetSpot locate_target(const State&, const Tuning&, Team, EntityRef);
template TargetSpot locate_target(const RiftState&, const RiftTuning&, Team, EntityRef);
template void select_targets(State&, const Tuning&, const Rosters<State>&);
template void select_targets(RiftState&, const RiftTuning&, const Rosters<RiftState>&);

}  // namespace lanesim
