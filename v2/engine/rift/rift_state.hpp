// The whole state of a game on the full map. As for the lane's State, it is one fixed-size value
// without pointers or padding: a snapshot is its bytes and a digest is their hash.
//
// Minions, structures, projectiles, champions and marked areas are the lane's own types, which is
// what lets both games share one set of combat rules (core/phases.hpp). What only the full map
// needs stands beside them: a Fighter next to each Champion, a Side for each team, and the
// monsters, camps and wards.
#pragma once

#include <array>
#include <cstdint>
#include <string_view>
#include <tuple>
#include <type_traits>

#include "digest.hpp"
#include "rift_rules.hpp"
#include "rift_types.hpp"
#include "state.hpp"

namespace lanesim {

// What one champion has done and received since the start, as running sums. A sum never falls. So
// the events of any stretch of a game are the difference of two ledgers, a reward is computed
// from recorded ledgers without playing the game again, and nothing is counted twice when an
// agent looks at different intervals. The ledger is a record, and one rule reads it: the count of
// large monsters decides how strong Smite and how large the first monster's reward is.
struct Ledger {
    std::array<std::int32_t, GOLD_SOURCES> gold;      // hundredths, by GoldSource. Its sum is Champion::gold.
    std::array<std::int64_t, DAMAGE_TARGETS> damage;  // hundredths, by DamageTo, at most what the target had left
    std::int64_t damage_taken;                        // hundredths, from every source
    std::int64_t healed;                              // hundredths, by monsters, dragons and buffs. Not by regeneration, the fountain or items.
    std::uint32_t assists;
    std::uint32_t deaths;
    std::uint32_t monsters;        // killed, small ones included
    std::uint32_t large_monsters;  // Smite grows with it
    std::uint32_t epic_monsters;
    std::uint32_t wards;           // placed
    std::uint32_t structures;      // destroyed with this champion near
    std::uint32_t reserved;        // always 0
};

// How something that walks around walls remembers its way: it goes on to the corner it chose
// until it is there. Choosing anew every tick can send it back and forth between two corners.
struct Way {
    Vec2 corner;  // the next turn
    Vec2 goal;    // where it was going when that turn was chosen
};

// How many items only the full map sells (rift_items.hpp).
inline constexpr std::size_t GEAR = std::tuple_size_v<decltype(RiftValues::gear)>;

// What the full map adds to a champion.
struct Fighter {
    Way way;  // used while `on_way` is 1, otherwise 0
    std::array<std::uint32_t, TEAM_SIZE> hit_by_at;  // sub-ticks: when each enemy champion last damaged it, 0 for never in this life
    std::uint32_t combat_at;        // sub-ticks: when it last dealt or took damage, 0 for not in this life
    std::uint32_t revealed_until;   // sub-ticks: an attack from the fog shows it for a moment
    std::uint32_t homeguard_from;   // sub-ticks: when it left the fountain, 0 without the bonus
    std::uint32_t blue_until;       // sub-ticks, 0 without the buff, as are the next three
    std::uint32_t red_until;
    std::uint32_t baron_until;
    std::uint32_t elder_until;
    std::uint32_t eye_until;        // sub-ticks: it can call the Herald until then
    std::uint32_t soul_ready_at;    // sub-ticks: the dragon soul's hit or guard works again from then
    std::uint32_t soul_heal_until;  // sub-ticks: the ocean soul heals until then
    std::uint32_t smite_ready_at;   // sub-ticks: the next charge of Smite, 0 when all are there
    std::uint32_t ward_ready_at;    // sub-ticks: the next ward, 0 when all are there
    std::uint32_t extra_regen_carry;  // as Champion::regen_carry, for the healing below
    std::uint8_t present;   // 0 for a place in the team that a scenario leaves empty. Its champion is dead for good.
    Role role;
    std::uint8_t victim;    // the enemy champion it attacked last, for the call for help
    std::uint8_t seen_by;   // bit t is 1 while team t sees it
    std::uint8_t smites;    // charges
    std::uint8_t wards;     // charges
    std::uint8_t on_way;    // 1 while `way.corner` is where it is going
    std::array<std::uint8_t, GEAR> gear;  // how many of each of these items it owns. The lane's eight are in Champion::items.
    std::array<std::uint8_t, 5> reserved;  // always 0. They fill the struct up to a multiple of eight bytes.
    Ledger ledger;
};

inline constexpr std::uint32_t MONSTER_SERIALS = 64;

// Idle monsters stand in their camp and heal. Fighting ones attack. Leaving ones walk home and
// take no notice of anybody.
enum class Mood : std::uint8_t { Idle = 0, Fighting = 1, Leaving = 2 };

struct Monster {
    Vec2 pos;
    Way way;               // used while `on_way` is 1, otherwise 0
    std::uint32_t serial;  // MONSTER_SERIALS times how often its camp has appeared, plus its slot
    std::int32_t hp;       // hundredths
    std::int32_t max_hp;   // hundredths
    std::uint32_t attack_ready_at;  // sub-ticks
    std::uint32_t windup_ends_at;   // sub-ticks, 0 unless winding up
    std::uint32_t heal_carry;
    std::uint8_t alive;  // 1 or 0. An empty slot is all zero bytes.
    MonsterKind kind;
    std::uint8_t level;
    Mood mood;
    std::uint8_t target;    // team * TEAM_SIZE + champion while Fighting, otherwise 0
    std::uint8_t seen_by;   // bit t is 1 while team t sees it
    Element element;        // of a dragon, otherwise None
    std::uint8_t on_way;    // 1 while `way.corner` is where it is going
};

// What stands in the pit next, or stands there now.
enum class PitStage : std::uint8_t { Grubs = 0, Herald = 1, Baron = 2 };

struct Camp {
    std::uint32_t spawns_at;  // sub-ticks: when its monsters appear next, 0 while they are there or never come again
    // What each team knows. A team that watched the camp being cleared knows when it returns. One
    // that did not goes on believing what it last saw.
    std::array<std::uint32_t, TEAMS> known_spawn_at;  // sub-ticks, 0 for unknown
    std::array<std::uint8_t, TEAMS> believed_alive;   // 1 or 0
    std::uint16_t appeared;                           // how many times its monsters have appeared
};

struct Ward {
    Vec2 pos;
    std::uint32_t expires_at;  // sub-ticks
    std::uint8_t alive;        // 1 or 0. An empty slot is all zero bytes.
    std::array<std::uint8_t, 3> reserved;  // always 0
};

// What a team last saw of an enemy champion.
struct Sighting {
    Vec2 pos;
    std::uint32_t at;  // sub-ticks, 0 for never
};

// What belongs to a team as a whole.
struct Side {
    std::array<std::uint32_t, LANE_COUNT> inhibitor_back_at;  // sub-ticks, 0 while it stands
    std::array<Sighting, TEAM_SIZE> enemies;
    std::array<std::uint8_t, ELEMENTS + 1> dragons;  // slain, by Element. Entry 0 is unused.
    Element soul;
    std::uint8_t grubs;     // killed
    std::array<std::uint8_t, LANE_TOWERS> plates;  // how many plates each of its lane towers has lost
    std::uint8_t towers_taken;  // enemy towers it has destroyed
    std::uint8_t heralds;       // killed
    std::uint8_t barons;
    std::uint8_t elders;
    std::array<std::uint8_t, 3> reserved;  // always 0
    std::uint32_t kills;
};

struct RiftState {
    static constexpr bool FULL_MAP = true;
    static constexpr std::size_t LANES = LANE_COUNT;
    static constexpr std::size_t CHAMPIONS = TEAM_SIZE;  // per team, as are the next three
    static constexpr std::size_t MINIONS = 128;
    static constexpr std::size_t TOWERS = STRUCTURES;
    static constexpr std::size_t PROJECTILES = 128;
    static constexpr std::size_t MONSTERS = MONSTER_SLOTS;  // in all

    std::uint32_t mechanics_version;  // RIFT_MECHANICS_VERSION
    std::uint32_t tick;
    Digest rules_hash;
    Failure failure;
    std::uint8_t winner;           // 0 while the game runs, 1 + the team that won, or 3 when both Nexus fell in one tick
    std::uint8_t first_blood;      // 1 once a champion was killed by another
    std::uint8_t first_tower;      // 1 once a tower fell
    Element rift_element;          // of the third dragon and every later one, None before
    PitStage pit_stage;
    std::array<std::uint8_t, TEAMS> super_lanes;  // by team: bit k is 1 when the wave of lane k that began last has super minions
    // The one source of chance, for the elements of the dragons and the side of the river on which
    // a scuttler returns. A draw is a hash of the seed and a count, so what a champion does can
    // change when a draw is made and never what it gives.
    std::uint64_t seed;
    std::array<std::uint32_t, TEAMS> next_serial;
    std::uint32_t dragons_slain;
    std::uint32_t scuttlers_slain;
    WaveSpawner spawner;
    std::array<std::array<Champion, TEAM_SIZE>, TEAMS> champions;
    std::array<std::array<Fighter, TEAM_SIZE>, TEAMS> fighters;
    std::array<std::array<Area, TEAM_SIZE>, TEAMS> areas;
    std::array<std::array<Tower, STRUCTURES>, TEAMS> towers;
    std::array<Side, TEAMS> sides;
    std::array<Camp, CAMPS> camps;
    std::array<std::array<Ward, WARD_SLOTS>, TEAMS> wards;
    std::array<Monster, MONSTER_SLOTS> monsters;
    std::array<std::array<Minion, MINIONS>, TEAMS> minions;
    std::array<std::array<Projectile, PROJECTILES>, TEAMS> projectiles;
};

static_assert(sizeof(Ledger) == 104 && alignof(Ledger) == 8);
static_assert(sizeof(Fighter) == 232 && alignof(Fighter) == 8);
static_assert(sizeof(Monster) == 56);
static_assert(sizeof(Camp) == 16);
static_assert(sizeof(Ward) == 16);
static_assert(sizeof(Side) == 100);
static_assert(sizeof(RiftState) == 72 + 24 + 10 * (108 + 232 + 24) + 30 * 28 + 2 * 100 + 16 * 16 + 34 * 16 + 34 * 56 + 256 * (48 + 28));
static_assert(sizeof(RiftState) % 8 == 0 && alignof(RiftState) == 8);
static_assert(std::is_trivially_copyable_v<RiftState> && std::is_standard_layout_v<RiftState>);

struct RiftTuning;
RiftState initial_rift_state(const RiftRules& rules, const RiftTuning& tuning, std::uint64_t seed);

// The first thing wrong with a state under these rules, or an empty text, as state_error for the lane.
std::string_view rift_state_error(const RiftState& state, const RiftRules& rules, const RiftTuning& tuning);

// The same game seen from the other side: teams swapped and every position negated, which also
// swaps the top and the bottom lane. The two pits do not map onto each other, since the dragon has
// one and the Baron the other, so this is an image only of games without objectives.
RiftState mirrored(const RiftState& state);

std::int64_t spendable_gold(const RiftState& state, const RulesetValues& v, Team team, std::size_t champion);

}  // namespace lanesim
