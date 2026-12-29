// Read-only projections of the full map's state for tools, as core/view.hpp has for the lane.
//
// Every record is flat and has a fixed size, so that JavaScript can read an array of them from the
// module's memory. HP, mana, gold, experience and damage are in hundredths, armor in thousandths,
// times in sub-ticks. Bit t of `seen_by` is 1 while team t sees the unit.
//
// A target is named as in EntityRef: a kind, then the serial of a minion or a monster, or the slot
// of a structure or a champion. It is always on the other team, or a monster.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "rift_items.hpp"
#include "rift_state.hpp"
#include "rift_world.hpp"

namespace lanesim {

inline constexpr std::uint8_t NO_LANE = 255;

struct RiftChampionView {
    float x;
    float y;
    float destination_x;  // where a Move order leads, otherwise 0
    float destination_y;
    float corner_x;  // the next turn on its way, used while on_way is 1
    float corner_y;
    std::int32_t hp;
    std::int32_t max_hp;
    std::int32_t mana;
    std::int32_t max_mana;
    std::int32_t attack_damage;
    std::int32_t armor;
    std::int32_t magic_resist;
    std::int32_t ability_power;
    std::int32_t orb_damage;    // at its rank and before magic resistance
    std::int32_t move_speed;    // units per second
    std::int32_t attack_range;  // between the edges of attacker and target
    std::int32_t total_gold;    // all it was given and has earned
    std::int32_t spendable_gold;
    std::int32_t xp;
    std::int32_t xp_for_next;  // the largest int at the last level
    std::uint32_t kills;
    std::uint32_t deaths;
    std::uint32_t assists;
    std::uint32_t creep_score;
    std::uint32_t target_serial;
    std::uint32_t attack_ready_at;
    std::uint32_t windup_began_at;  // 0 unless winding up
    std::uint32_t windup_ends_at;   // 0 unless winding up
    std::uint32_t respawn_at;       // 0 unless dead
    std::uint32_t recall_ends_at;   // 0 unless recalling
    std::uint32_t orb_ready_at;
    std::uint32_t smite_ready_at;  // the next charge, 0 when all are there
    std::uint32_t ward_ready_at;   // the next charge, 0 when all are there
    std::uint32_t soul_ready_at;
    std::uint32_t blue_until;  // the ends of the buffs, 0 for one it does not have
    std::uint32_t red_until;
    std::uint32_t baron_until;
    std::uint32_t elder_until;
    std::uint32_t eye_until;
    std::uint32_t revealed_until;
    std::uint32_t homeguard_from;
    std::array<std::int32_t, GOLD_SOURCES> gold_from;  // by GoldSource, without what every champion is given
    // The sums below stop at the largest int instead of going round.
    std::array<std::int32_t, DAMAGE_TARGETS> damage_to;  // by DamageTo
    std::int32_t damage_taken;
    std::int32_t healed;
    std::uint32_t monsters;  // killed, small ones included
    std::uint32_t large_monsters;
    std::uint32_t epic_monsters;
    std::uint32_t wards_placed;
    std::uint32_t structures;  // destroyed with this champion near
    GoodCounts goods;  // how many of each item it owns, the lane's eight first
    std::uint8_t team;
    std::uint8_t slot;
    std::uint8_t role;
    std::uint8_t present;  // 0 for a place that the scenario leaves empty
    std::uint8_t alive;
    std::uint8_t level;
    std::uint8_t order;
    std::uint8_t action;
    std::uint8_t target_kind;
    std::uint8_t target_slot;
    std::uint8_t orb_rank;  // 0 before it is learned
    std::uint8_t smites;    // charges
    std::uint8_t wards;     // charges
    std::uint8_t on_way;
    std::uint8_t seen_by;
    std::uint8_t reserved;
};
static_assert(sizeof(RiftChampionView) == 288);

struct RiftMinionView {
    float x;
    float y;
    std::uint32_t serial;
    std::int32_t hp;
    std::int32_t max_hp;
    std::uint32_t target_serial;
    std::uint32_t windup_ends_at;  // 0 unless winding up
    std::uint8_t team;
    std::uint8_t kind;
    std::uint8_t lane;
    std::uint8_t action;
    std::uint8_t target_kind;
    std::uint8_t target_slot;
    std::uint8_t strengthened;  // 1 while the Baron's buff of a champion near it works on it
    std::uint8_t seen_by;
};
static_assert(sizeof(RiftMinionView) == 36);

enum class StructureKind : std::uint8_t { Outer = 0, Inner = 1, InhibitorTower = 2, NexusTower = 3, Inhibitor = 4, Nexus = 5 };

struct RiftStructureView {
    float x;
    float y;
    float radius;
    std::int32_t hp;
    std::int32_t max_hp;
    std::uint32_t target_serial;
    std::uint32_t windup_ends_at;  // 0 unless winding up
    std::uint32_t back_at;         // of a fallen inhibitor, otherwise 0
    std::uint8_t team;
    std::uint8_t slot;
    std::uint8_t kind;  // StructureKind as a number
    std::uint8_t lane;  // NO_LANE for the Nexus and its towers
    std::uint8_t alive;
    std::uint8_t exposed;      // 1 when it can be attacked
    std::uint8_t plates_lost;  // 0 for what has no plates
    std::uint8_t target_kind;
    std::uint8_t target_slot;
    std::uint8_t ramp;  // hits in a row on a champion
    std::array<std::uint8_t, 2> reserved;
};
static_assert(sizeof(RiftStructureView) == 44);

struct RiftMonsterView {
    float x;
    float y;
    float radius;
    std::uint32_t serial;
    std::int32_t hp;
    std::int32_t max_hp;
    std::uint8_t kind;
    std::uint8_t level;
    std::uint8_t mood;
    std::uint8_t element;      // of a dragon, otherwise 0
    std::uint8_t target_team;  // both NO_CHAMPION unless it is fighting
    std::uint8_t target_champion;
    std::uint8_t camp;
    std::uint8_t large;
    std::uint8_t seen_by;
    std::array<std::uint8_t, 3> reserved;
};
static_assert(sizeof(RiftMonsterView) == 36);

struct RiftCampView {
    float x;
    float y;
    std::uint32_t spawns_at;  // 0 while its monsters are there, and when they never come again
    std::array<std::uint32_t, TEAMS> known_spawn_at;  // what each team knows, 0 for unknown
    std::array<std::uint8_t, TEAMS> believed_alive;
    std::uint16_t appeared;
    std::uint8_t camp;
    std::uint8_t kind;    // CampKind as a number
    std::uint8_t side;    // the team whose jungle it is in, or 2
    std::uint8_t living;  // how many of its monsters are alive
};
static_assert(sizeof(RiftCampView) == 28);

struct RiftWardView {
    float x;
    float y;
    float radius;
    std::uint32_t expires_at;
    std::uint8_t team;
    std::uint8_t champion;  // whose it is, or NO_CHAMPION for the sight that a scuttler leaves
    std::array<std::uint8_t, 2> reserved;
};
static_assert(sizeof(RiftWardView) == 20);

struct RiftProjectileView {
    float x;
    float y;
    std::uint32_t target_serial;
    std::uint8_t team;    // the team that fired
    std::uint8_t source;  // ProjectileSource as a number
    std::uint8_t target_kind;
    std::uint8_t target_slot;
};
static_assert(sizeof(RiftProjectileView) == 16);

struct RiftAreaView {
    float x;
    float y;
    float radius;
    std::uint32_t lands_at;
    std::int32_t damage;  // before magic resistance
    std::uint8_t team;    // the team that cast it
    std::uint8_t champion;
    std::array<std::uint8_t, 2> reserved;
};
static_assert(sizeof(RiftAreaView) == 24);

// Where `team` last saw champion `champion` of the other team. While it sees it, `at` is the last look.
struct RiftSightingView {
    float x;
    float y;
    std::uint32_t at;
    std::uint8_t team;
    std::uint8_t champion;
    std::array<std::uint8_t, 2> reserved;
};
static_assert(sizeof(RiftSightingView) == 16);

struct RiftSideView {
    std::int32_t total_gold;  // of its five champions
    std::uint32_t kills;
    std::array<std::uint8_t, ELEMENTS + 1> dragons;  // slain, by Element. Entry 0 is unused.
    std::uint8_t soul;
    std::uint8_t grubs;
    std::uint8_t heralds;
    std::uint8_t barons;
    std::uint8_t elders;
    std::uint8_t towers_taken;
};
static_assert(sizeof(RiftSideView) == 20);

struct RiftGameView {
    std::uint32_t tick;
    std::uint32_t waves_started;
    std::uint32_t next_wave_due;
    std::uint32_t dragons_slain;
    std::uint8_t winner;  // as RiftState::winner
    std::uint8_t failure;
    std::uint8_t rift_element;
    std::uint8_t pit_stage;
    std::array<RiftSideView, TEAMS> sides;
};
static_assert(sizeof(RiftGameView) == 60);

using RiftChampionViews = std::array<RiftChampionView, TEAMS * TEAM_SIZE>;
using RiftMinionViews = std::array<RiftMinionView, TEAMS * RiftState::MINIONS>;
using RiftStructureViews = std::array<RiftStructureView, TEAMS * STRUCTURES>;
using RiftMonsterViews = std::array<RiftMonsterView, MONSTER_SLOTS>;
using RiftCampViews = std::array<RiftCampView, CAMPS>;
using RiftWardViews = std::array<RiftWardView, TEAMS * WARD_SLOTS>;
using RiftProjectileViews = std::array<RiftProjectileView, TEAMS * RiftState::PROJECTILES>;
using RiftAreaViews = std::array<RiftAreaView, TEAMS * TEAM_SIZE>;
using RiftSightingViews = std::array<RiftSightingView, TEAMS * TEAM_SIZE>;

// Each writes one record per living unit, team 0 first, and returns how many it wrote. Champions,
// structures and camps are all written, dead and empty ones too. A sighting is written once there is one.
std::size_t collect_champions(const RiftState& s, const RiftTuning& t, RiftChampionViews& out);
std::size_t collect_minions(const RiftState& s, const RiftTuning& t, RiftMinionViews& out);
std::size_t collect_structures(const RiftState& s, const RiftTuning& t, RiftStructureViews& out);
std::size_t collect_monsters(const RiftState& s, const RiftTuning& t, RiftMonsterViews& out);
std::size_t collect_camps(const RiftState& s, const RiftTuning& t, RiftCampViews& out);
std::size_t collect_wards(const RiftState& s, const RiftTuning& t, RiftWardViews& out);
std::size_t collect_projectiles(const RiftState& s, RiftProjectileViews& out);
std::size_t collect_areas(const RiftState& s, const RiftTuning& t, RiftAreaViews& out);
std::size_t collect_sightings(const RiftState& s, RiftSightingViews& out);
RiftGameView game_view(const RiftState& s, const RiftTuning& t);

// ------------------------------------------------------------------------------------------- sight
// The fog as a picture: a grid over the map with 1 where a team would see an enemy champion now.
// Its cells are two of the map's cells wide and centred on every second one, so that one more cell
// than fits on each side of the middle reaches the edge exactly. The bottom row comes first.
//
// The engine looks every few ticks (VISION_EVERY) and remembers the answer, so between two looks a
// unit's `seen_by` and this picture can differ at an edge.
inline constexpr int SIGHT_SIDE = RiftMap::MIDDLE + 1;
inline constexpr float SIGHT_CELL = 2.0f * RiftMap::CELL;
static_assert(RiftMap::MIDDLE % 2 == 0);
using SightGrid = std::array<std::uint8_t, static_cast<std::size_t>(SIGHT_SIDE) * static_cast<std::size_t>(SIGHT_SIDE)>;

void collect_sight(const RiftState& s, const RiftTuning& t, Team team, SightGrid& out);
// The same for one point, by the rules of rift_vision.cpp.
bool sees_point(const RiftState& s, const RiftTuning& t, Team team, Vec2 p);

// ------------------------------------------------------------------------------------------ events
enum class RiftEventKind : std::uint8_t {
    ChampionKill = 0,   // `subject` is the champion that died and `actor` the one that killed it
    Structure = 1,      // `subject` is the slot of the other team's structure
    Monster = 2,        // an epic monster. `subject` is its MonsterKind.
    InhibitorBack = 3,  // `team`'s inhibitor in slot `subject` stands again
    GameOver = 4,       // `team` won, or 2 when both Nexus fell in one tick
};

// Something a timeline shows. It is found by comparing the states before and after a tick.
struct RiftEvent {
    std::uint32_t tick;  // the first tick at which it is so
    float x;
    float y;
    std::uint8_t kind;
    std::uint8_t team;     // the team that did it
    std::uint8_t subject;
    std::uint8_t actor;    // a champion of `team`, or NO_CHAMPION: the kill was nobody's, or the event has no actor
    std::uint8_t element;  // of a dragon, otherwise 0
    std::array<std::uint8_t, 3> reserved;
};
static_assert(sizeof(RiftEvent) == 20);

// Adds what happened between two states that are one tick apart. When one tick brings several
// deaths to a team, the state says how many kills each champion got and not whose, so the kills
// are given out in the order of the slots.
void append_events(const RiftState& before, const RiftState& after, const RiftTuning& t, std::vector<RiftEvent>& out);

}  // namespace lanesim
