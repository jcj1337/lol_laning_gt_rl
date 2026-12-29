// The phases of a tick that both worlds share, and the small helpers they use. tick.cpp and
// engine/rift/rift_tick.cpp call them in a fixed order (docs/v2/architecture.md section 2.1).
//
// Each phase is a function template over the state S and the tuning T: State and Tuning for
// the lane, RiftState and RiftTuning for the full map. A template is a recipe from which the
// compiler makes one function per type. The .cpp file of each phase ends with a line that asks
// for each of the two. What differs between the worlds is in lane_world.hpp and
// engine/rift/rift_world.hpp.
//
// Each phase reads the state as it was when the phase began. A phase in which one unit
// reads another takes a copy of what it reads first, so no unit sees another's update from
// the same phase and a slot number never gives an advantage.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>

#include "state.hpp"
#include "tick.hpp"

namespace lanesim {

// What Hit::champion holds when a minion or a tower made the hit.
inline constexpr std::uint8_t NO_CHAMPION = 255;

// One hit on a minion or a monster, kept so that kill credit can be decided.
struct Hit {
    std::uint32_t began;    // sub-ticks: when the attack or the cast that caused it began
    std::int32_t amount;    // hundredths
    RefKind kind;           // Minion or Monster: what was hit
    Team team;              // the team of the minion that was hit. For a monster, the team that hit it.
    std::uint8_t slot;      // of the unit that was hit
    std::uint8_t champion;  // which champion of its team made the hit, or NO_CHAMPION
};

// The damage of one tick, collected by the attack and projectile phases and applied
// together afterwards, so that two units can kill each other on the same tick.
template <class S>
struct Damage {
    // Each minion lands at most one melee hit in a tick, each projectile lands at most once, and
    // each champion has one marked area, which hits a unit at most once, and one Smite. On the full
    // map a jungler's attack on a monster brings one hit on each other monster too. An attack takes
    // longer than its projectile flies, so no more than one of them lands in a tick.
    static constexpr std::size_t MAX_HITS =
        TEAMS * (S::MINIONS + S::PROJECTILES + S::CHAMPIONS * (S::MINIONS + 2 * S::MONSTERS + 1));

    // Hundredths, by [team hit][slot]. Minion hits are kept apart from tower shots because
    // the last-hit grace applies to minion damage only. The sums are 64 bits wide: one hit
    // fits in 32, and a dozen of the largest hits a ruleset allows do not.
    std::array<std::array<std::int64_t, S::MINIONS>, TEAMS> minions_from_minions{};
    std::array<std::array<std::int64_t, S::MINIONS>, TEAMS> minions_from_towers{};
    std::array<std::array<std::int64_t, S::MINIONS>, TEAMS> minions_from_champions{};
    std::array<std::array<std::int64_t, S::TOWERS>, TEAMS> towers{};
    std::array<std::int64_t, S::MONSTERS> monsters{};
    std::array<std::array<std::int64_t, S::CHAMPIONS>, TEAMS> champions{};  // by [team hit][champion]
    // By [team hit][champion]: bit i is 1 when champion i of the other team was among the sources.
    std::array<std::array<std::uint8_t, S::CHAMPIONS>, TEAMS> champions_hit_by{};
    std::size_t hit_count = 0;
    std::array<Hit, MAX_HITS> hits{};  // the first hit_count are set
};

template <class S>
void note_hit(Damage<S>& damage, const Hit& hit) {
    damage.hits[damage.hit_count] = hit;
    damage.hit_count += 1;
}

// Which champion of `team` made the hit that takes the last of the unit's `hp`, or NO_CHAMPION.
// The tick's hits are put in order by the time their attacks began. A hit by a minion or a
// tower goes before a champion's that began at the same time (docs/v2/design.md section 5.4),
// and all hits of one champion count as one, made when the first of them began. The kill is
// a champion's when the hits before its own leave the unit alive and its own does not.
// Of two champions whose hits began together, the one with the smaller number in `turns` was first.
template <class S>
std::uint8_t who_gets_the_kill(const Damage<S>& damage, RefKind kind, Team team, std::size_t slot, std::int64_t hp, const std::array<std::uint32_t, S::CHAMPIONS>& turns) {
    const auto first_of_two = [&turns](std::size_t a, std::size_t b) { return turns[a] < turns[b] || (turns[a] == turns[b] && a < b); };
    std::array<std::int64_t, S::CHAMPIONS> amount{};
    std::array<std::uint32_t, S::CHAMPIONS> began{};
    for (std::size_t h = 0; h < damage.hit_count; ++h) {
        const Hit& hit = damage.hits[h];
        if (hit.kind == kind && hit.team == team && hit.slot == slot && hit.champion != NO_CHAMPION) {
            began[hit.champion] = amount[hit.champion] == 0 ? hit.began : std::min(began[hit.champion], hit.began);
            amount[hit.champion] += hit.amount;
        }
    }
    for (std::size_t i = 0; i < S::CHAMPIONS; ++i) {
        if (amount[i] == 0) {
            continue;
        }
        std::int64_t earlier = 0;
        for (std::size_t h = 0; h < damage.hit_count; ++h) {
            const Hit& hit = damage.hits[h];
            if (hit.kind == kind && hit.team == team && hit.slot == slot && hit.champion == NO_CHAMPION && hit.began <= began[i]) {
                earlier += hit.amount;
            }
        }
        for (std::size_t j = 0; j < S::CHAMPIONS; ++j) {
            if (amount[j] != 0 && (began[j] < began[i] || (began[j] == began[i] && first_of_two(j, i)))) {
                earlier += amount[j];
            }
        }
        if (earlier < hp && earlier + amount[i] >= hp) {
            return static_cast<std::uint8_t>(i);
        }
    }
    return NO_CHAMPION;
}

inline Team enemy_of(Team team) { return static_cast<Team>(1 - team); }

// +1 for the team that marches toward positive x, -1 for the other, its mirror image.
inline float side_of(std::size_t team) { return team == 0 ? 1.0f : -1.0f; }

// Gold and experience stop at the largest number they can hold.
inline std::int32_t saturating_add(std::int32_t a, std::int64_t b) {
    return static_cast<std::int32_t>(std::min<std::int64_t>(a + b, std::numeric_limits<std::int32_t>::max()));
}

template <class S>
std::uint32_t now_subticks(const S& s) {
    return s.tick * SUBTICKS_PER_TICK;
}

inline float distance_squared(Vec2 a, Vec2 b) {
    const float dx = a.x - b.x;
    const float dy = a.y - b.y;
    return dx * dx + dy * dy;
}

// Damage after armor or magic resistance: D * 100 / (100 + R), with R in thousandths of a point.
inline std::int32_t after_resistance(std::int32_t damage, std::int32_t resistance) {
    return static_cast<std::int32_t>(std::int64_t{damage} * 100'000 / (100'000 + resistance));
}
inline std::int32_t share_of(std::int32_t amount, std::int32_t share) {
    return static_cast<std::int32_t>(std::int64_t{amount} * share / SHARE_SCALE);
}

// When an attack that is due at `ready_at` begins. A unit that attacks without a pause
// begins exactly when its timer allows, inside the last tick, so the fraction of a tick is
// carried and its attack rate is exact. A unit that was not waiting on its timer begins now.
inline std::uint32_t attack_start(std::uint32_t ready_at, std::uint32_t now) { return ready_at + SUBTICKS_PER_TICK > now ? ready_at : now; }

inline bool same_target(EntityRef a, EntityRef b) { return a.kind == b.kind && a.slot == b.slot && a.serial == b.serial; }

// The living minion a reference names among `team`'s minions, or nullptr when the reference
// is not to a minion, or that minion has died.
template <class S>
const Minion* find_minion(const S& s, Team team, EntityRef ref) {
    if (ref.kind != RefKind::Minion) {
        return nullptr;
    }
    const Minion& m = s.minions[team][ref.slot];
    return m.alive == 1 && m.serial == ref.serial ? &m : nullptr;
}

// Which minion slots are in use, lane by lane and in rising order, so that a phase that
// compares every minion with every other skips the empty slots.
template <class S>
struct Roster {
    std::array<std::array<std::uint8_t, S::MINIONS>, S::LANES> slots{};
    std::array<std::size_t, S::LANES> count{};
};
template <class S>
using Rosters = std::array<Roster<S>, TEAMS>;

template <class S>
Rosters<S> living_minions(const S& s) {
    Rosters<S> rosters;
    for (std::size_t team = 0; team < TEAMS; ++team) {
        Roster<S>& roster = rosters[team];
        for (std::size_t slot = 0; slot < S::MINIONS; ++slot) {
            const Minion& m = s.minions[team][slot];
            if (m.alive == 1) {
                roster.slots[m.lane][roster.count[m.lane]] = static_cast<std::uint8_t>(slot);
                roster.count[m.lane] += 1;
            }
        }
    }
    return rosters;
}

// Where the target of one of `team`'s units stands and how large it is. `found` is false
// when the reference is empty or its target is gone.
struct TargetSpot {
    bool found;
    Vec2 pos;
    float radius;
};
template <class S, class T>
TargetSpot locate_target(const S& s, const T& t, Team team, EntityRef ref);

// Phase 2, a part of it: puts a minion into the team's first empty slot. Fails the game when there is none.
template <class S, class T>
bool spawn_minion(S& s, const T& t, Team team, std::uint8_t lane, MinionKind kind, Vec2 pos, std::uint8_t upgrades);
// The kind of the next minion of the wave that is spawning.
MinionKind kind_in_wave(const WaveSpawner& w);
// Starts a wave when one is due. The schedule is the same for every lane.
void start_wave(WaveSpawner& w, const Tuning& t, std::uint32_t now);
void finish_wave(WaveSpawner& w);

// Phase 3. Minions and towers choose whom to attack.
template <class S, class T>
void select_targets(S& s, const T& t, const Rosters<S>& rosters);
// Phase 4, second half. Minions walk, then overlapping minions push apart. They read the
// champions' new positions.
template <class S, class T>
void move_minions(S& s, const T& t, const Rosters<S>& rosters);
// Phase 5. Windups end in a hit or a launch, and new windups begin. Returns false after
// setting state.failure when a projectile has no free slot.
template <class S, class T>
bool run_attacks(S& s, const T& t, Damage<S>& damage);
// Phase 6. Projectiles fly toward their targets and hit.
template <class S, class T>
void fly_projectiles(S& s, const T& t, Damage<S>& damage);
// Phase 6, second half. Marked areas whose time has come damage the enemies that stand in them.
template <class S, class T>
void land_areas(S& s, const T& t, Damage<S>& damage);
// Phase 7. All of the tick's damage is applied at once.
template <class S, class T>
void apply_damage(S& s, const T& t, const Damage<S>& damage);
// Phase 8. Minions at zero HP, or past their grace time, leave the lane and give experience.
template <class S, class T>
void remove_dead_minions(S& s, const T& t);

// Champions (champion.cpp).
// An attack that was winding up does not happen, and the attack timer goes back to where
// the attack began: a cancelled attack costs nothing and gains nothing.
void cancel_windup(Champion& c);
void clear_order(Champion& c);
void die(Champion& c, Vec2 fountain, std::uint32_t respawn_at);
// The level with the part of the way to the next one, in ten-thousandths of a level.
std::int32_t exact_level(const Champion& c, const Tuning& t);
// Phase 1, for an order, a cast, a purchase, a placement or a new level of champion `i`. `target`
// is what an Attack command names, or empty.
struct ChampionOrder {
    CommandTag tag;  // a champion's order, PlaceChampion or SetChampionLevel
    Vec2 pos;
    std::int32_t amount;
    EntityRef target;
};
template <class S, class T>
void apply_champion_order(S& s, const T& t, Team team, std::size_t i, const ChampionOrder& order);
// Phase 2. A dead champion whose time has come stands at its fountain again.
template <class S, class T>
void respawn_champions(S& s, const T& t);
// Phase 4, first half. Champions walk: to a point, or into range of what they attack.
template <class S, class T>
void move_champions(S& s, const T& t);
// Phase 9. Levels, the end of a recall, regeneration of HP and mana, the fountain.
template <class S, class T>
void champion_upkeep(S& s, const T& t);

}  // namespace lanesim
