// The whole game state: one fixed-size value with no pointers and no heap memory.
//
// Three things depend on that shape (docs/v2/design.md section 5.3):
//   - a snapshot is a copy of the bytes,
//   - a digest is a hash of the bytes,
//   - a replay is a ruleset plus the commands of each tick.
// So every type here is built from fixed-width integers and 32-bit floats, in an order
// that leaves no padding, and the static_asserts at the bottom fail the build otherwise.
#pragma once

#include <array>
#include <cstdint>
#include <string_view>
#include <type_traits>

#include "digest.hpp"
#include "ruleset.hpp"
#include "types.hpp"

namespace lanesim {

struct Minion {
    Vec2 pos;
    // The minion's number in its team's spawn order, from 1. A serial is never used twice
    // in one game, so (slot, serial) names one minion for good: after the minion dies and
    // the slot is reused, an old reference no longer matches. Mirrored minions share a serial.
    std::uint32_t serial;
    std::int32_t hp;  // hundredths, from 1 to the maximum for its kind and upgrades
    EntityRef target;
    // The attack timer is separate from what the minion is doing: the next attack may begin
    // at this time whatever happened in between (docs/v2/design.md section 7.1).
    std::uint32_t attack_ready_at;  // sub-ticks
    std::uint32_t windup_ends_at;   // sub-ticks, 0 unless action is WindingUp
    std::uint32_t retarget_at;      // sub-ticks: the next time it may switch to a better target
    // Sub-ticks, 0 for most minions. Set when the last-hit grace left the minion with one hundredth of a hit point:
    // it dies at this time unless something kills it first.
    std::uint32_t dies_at;
    std::uint8_t alive;  // 1 or 0. An empty slot is all zero bytes.
    MinionKind kind;
    Action action;
    std::uint8_t engaged;   // 1 once it has begun an attack on its current target
    std::uint8_t upgrades;  // stat steps that had passed when it spawned
    // The full map only. In the lane game all three are always 0.
    std::uint8_t lane;     // which lane it marches along
    std::uint8_t leg;      // which straight piece of that lane's path it is on
    std::uint8_t marks;    // bit t is 1 while team t sees it. The other bits: rift_world.hpp.
};

// A tower's position is in the ruleset. The inner tower cannot be damaged (decision D-13),
// so its hp never changes.
struct Tower {
    std::int32_t hp;  // hundredths
    EntityRef target;
    std::uint32_t attack_ready_at;  // sub-ticks
    std::uint32_t windup_ends_at;   // sub-ticks, 0 unless action is WindingUp
    std::uint8_t alive;  // 1 or 0. A fallen tower is all zero bytes.
    Action action;
    std::uint8_t engaged;  // 1 once it has begun an attack on its current target
    // Consecutive hits on a champion, from 0 to the ruleset's limit. Each one raises the
    // damage of the next shot at a champion.
    std::uint8_t ramp;
    std::uint32_t ramp_resets_at;  // sub-ticks, 0 while ramp is 0
};

// None is what an empty slot holds. A projectile in flight always has one of the others.
enum class ProjectileSource : std::uint8_t { None = 0, Caster = 1, Siege = 2, Tower = 3, Champion = 4 };

// A shot in flight. It follows its target and lands unless the target dies first.
struct Projectile {
    Vec2 pos;
    EntityRef target;
    std::int32_t attack_damage;  // hundredths, the attacker's value when it fired
    // Sub-ticks: when the attack that fired it began. Kill credit goes by this (design.md section 5.4).
    std::uint32_t began_at;
    std::uint8_t alive;  // 1 or 0. An empty slot is all zero bytes.
    ProjectileSource source;
    std::uint8_t tower_slot;  // which tower fired it, 0 for every other source
    std::uint8_t champion;    // which champion of its team fired it, 0 for every other source
};

// A champion is never an empty slot: it keeps its gold, experience and level while dead.
struct Champion {
    Vec2 pos;
    Vec2 destination;  // where a Move order leads, otherwise 0
    EntityRef target;  // what an Attack order aims at, otherwise empty
    std::int32_t hp;    // hundredths, 0 while dead
    // Hundredths, earned from the minions and the champions it killed. It never falls: what it
    // bought is in gold_spent, and spendable_gold below puts the two together.
    std::int32_t gold;
    std::int32_t xp;    // hundredths, all it has ever gained
    std::uint32_t creep_score;      // minions it was credited with
    std::uint32_t kills;            // champion kills it was credited with
    std::uint32_t attack_ready_at;  // sub-ticks, separate from the order as for a minion
    std::uint32_t windup_began_at;  // sub-ticks, 0 unless action is WindingUp
    std::uint32_t windup_ends_at;   // sub-ticks, 0 unless action is WindingUp
    std::uint32_t respawn_at;       // sub-ticks, 0 unless dead
    std::uint32_t recall_ends_at;   // sub-ticks, 0 unless the order is Recall
    std::uint32_t fountain_heal_at; // sub-ticks: the next heal while it stands in its fountain, otherwise 0
    // Sub-ticks. Until then it counts as "attacking an enemy champion" for the minions near
    // its victim (the call for help). 0 when it has not attacked the enemy champion lately.
    std::uint32_t help_until;
    // Sub-ticks: the last tick in which the enemy champion damaged it, 0 for none since it
    // last appeared. It decides who is paid for its death, and which champion a tower turns to.
    std::uint32_t champion_hit_at;
    std::uint32_t regen_carry;  // the part of its regeneration not yet a whole hundredth
    std::int32_t mana;               // hundredths, 0 while dead
    std::uint32_t mana_regen_carry;  // as regen_carry
    std::uint32_t orb_ready_at;      // sub-ticks: the Orb can be cast again from this time
    std::int32_t gold_spent;  // hundredths
    ItemCounts items;         // how many of each item it owns
    std::uint8_t alive;  // 1 or 0
    std::uint8_t level;  // 1 to CHAMPION_MAX_LEVEL
    Order order;
    Action action;
};

// A part of the ground that a cast has marked. When its time comes it damages the enemies
// that stand in it, and it is gone. A champion has at most one, because the Orb's cooldown
// is longer than its delay (checked in ruleset.cpp).
struct Area {
    Vec2 pos;
    std::uint32_t lands_at;  // sub-ticks. An empty area is all zero bytes.
    std::uint32_t cast_at;   // sub-ticks. Kill credit goes by this, as by the start of an attack.
    std::int32_t damage;     // hundredths, the caster's value at the cast
    std::uint32_t alive;     // 1 or 0
};

// Both teams spawn at the same instants, so one spawner serves both.
struct WaveSpawner {
    std::uint32_t next_wave_due;      // sub-ticks
    std::uint32_t next_minion_due;    // sub-ticks, used while a wave is spawning
    std::uint32_t waves_started;
    std::uint32_t waves_since_siege;  // waves started since the last one with a siege minion
    std::uint8_t wave_size;           // minions in the wave now spawning, 0 when none is
    std::uint8_t wave_spawned;        // how many of them exist already
    std::uint8_t wave_has_siege;      // 1 or 0
    std::uint8_t wave_melee;          // melee minions in the wave now spawning
    std::uint8_t wave_upgrades;       // stat steps of the wave now spawning
    std::array<std::uint8_t, 3> reserved;  // always 0
};

// The lane game. The full map has its own state, RiftState (engine/rift/rift_state.hpp), built
// from the same units. The rules of a tick are written once, as function templates over the two
// (docs/v2/walkthroughs/e5_full_map.md). The constants say how much of each unit there is.
struct State {
    static constexpr bool FULL_MAP = false;
    static constexpr std::size_t LANES = 1;
    static constexpr std::size_t CHAMPIONS = 1;  // per team, as are the next three
    static constexpr std::size_t MINIONS = MINIONS_PER_TEAM;
    static constexpr std::size_t TOWERS = TOWERS_PER_TEAM;
    static constexpr std::size_t PROJECTILES = PROJECTILES_PER_TEAM;
    static constexpr std::size_t MONSTERS = 0;  // in all

    std::uint32_t mechanics_version;
    std::uint32_t tick;
    Digest ruleset_hash;
    Failure failure;
    std::array<std::uint8_t, 3> reserved;  // always 0
    std::array<std::uint32_t, TEAMS> next_serial;
    WaveSpawner spawner;
    std::array<Champion, TEAMS> champions;  // champions[team]
    std::array<std::array<Tower, TOWERS_PER_TEAM>, TEAMS> towers;              // towers[team][OUTER_TOWER or INNER_TOWER]
    std::array<std::array<Minion, MINIONS_PER_TEAM>, TEAMS> minions;           // minions[team][slot]
    std::array<std::array<Projectile, PROJECTILES_PER_TEAM>, TEAMS> projectiles;  // projectiles[team that fired][slot]
    std::array<Area, TEAMS> areas;  // areas[team that cast]
};

static_assert(sizeof(Vec2) == 8 && alignof(Vec2) == 4);
static_assert(sizeof(EntityRef) == 8 && alignof(EntityRef) == 4);
static_assert(sizeof(Minion) == 48 && alignof(Minion) == 4);
static_assert(sizeof(Tower) == 28 && alignof(Tower) == 4);
static_assert(sizeof(Projectile) == 28 && alignof(Projectile) == 4);
static_assert(sizeof(Champion) == 108 && alignof(Champion) == 4);
static_assert(sizeof(Area) == 24 && alignof(Area) == 4);
static_assert(sizeof(WaveSpawner) == 24 && alignof(WaveSpawner) == 4);
static_assert(sizeof(State) == 4 + 4 + 32 + 4 + 8 + 24 + 108 * TEAMS + 28 * TOWERS_PER_TEAM * TEAMS + 48 * MINIONS_PER_TEAM * TEAMS +
                                   28 * PROJECTILES_PER_TEAM * TEAMS + 24 * TEAMS);
static_assert(alignof(State) == 4);
static_assert(std::is_trivially_copyable_v<State> && std::is_standard_layout_v<State>);

// The state at tick 0 for a ruleset.
State initial_state(const Ruleset& rules);

// The first thing wrong with a state under these rules, or an empty text. A restore runs
// this before it accepts a snapshot, and the tests run it after every tick as the list of
// invariants: positions are finite and inside the lane, HP is within bounds, flags and
// kinds are valid, empty slots are zero, serials are unique, timers are within range.
//
// It checks what the tick needs to run safely. It does not check that the state can be
// reached by play: a snapshot edited by hand may hold wave timers that no game would have.
std::string_view state_error(const State& state, const Ruleset& rules);

// The same game seen from the other side: teams swapped, every position negated.
State mirrored(const State& state);

// The gold a champion can spend now: what it was given by this tick, plus what it earned,
// less what it spent. Hundredths.
std::int64_t spendable_gold(const State& state, const RulesetValues& v, Team team);

// Whether a champion can shop: it stands in its own fountain, or it is dead.
bool at_shop(const State& state, const RulesetValues& v, Team team);

}  // namespace lanesim
