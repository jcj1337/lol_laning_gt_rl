// The first state of a game, the check of a state that came from outside, and its mirror image.
#include "rift_state.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>

#include "rift_items.hpp"
#include "rift_world.hpp"

namespace lanesim {
namespace {

template <typename T>
bool is_zero(const T& value) {
    using Bytes = std::array<std::uint8_t, sizeof(T)>;
    return std::bit_cast<Bytes>(value) == Bytes{};
}

constexpr std::uint32_t NEVER = std::numeric_limits<std::uint32_t>::max();
// No timer lies further ahead than the last tick plus the longest duration.
constexpr std::uint64_t LATEST_TIME = std::uint64_t{MAX_TICK} * SUBTICKS_PER_TICK + std::uint64_t{MAX_DURATION_MS} * SUBTICKS_PER_MS;

bool on_map(Vec2 p) { return std::fabs(p.x) <= RiftMap::EDGE && std::fabs(p.y) <= RiftMap::EDGE; }  // false for what is not a number

bool is_valid_ref(EntityRef ref) {
    if (ref.reserved != 0) {
        return false;
    }
    switch (ref.kind) {
        case RefKind::None:
            return ref.serial == 0 && ref.slot == 0;
        case RefKind::Minion:
            return ref.serial != 0 && ref.slot < RiftState::MINIONS;
        case RefKind::Tower:
            return ref.serial == 0 && ref.slot < STRUCTURES;
        case RefKind::Champion:
            return ref.serial == 0 && ref.slot < TEAM_SIZE;
        case RefKind::Monster:
            return ref.serial % MONSTER_SERIALS == ref.slot && ref.slot < MONSTER_SLOTS;
    }
    return false;
}

bool is_valid_attack_state(Action action, std::uint32_t ready_at, std::uint32_t windup_ends_at) {
    return ready_at <= LATEST_TIME && windup_ends_at <= LATEST_TIME && (action == Action::Free ? windup_ends_at == 0 : action == Action::WindingUp);
}

std::string_view champions_error(const RiftState& s, const RiftTuning& t) {
    for (std::size_t side = 0; side < TEAMS; ++side) {
        const Team team = static_cast<Team>(side);
        for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
            const Champion& c = s.champions[team][i];
            const Fighter& f = s.fighters[team][i];
            if (c.alive > 1 || c.level < 1 || c.level > CHAMPION_MAX_LEVEL || static_cast<std::size_t>(f.role) >= TEAM_SIZE || f.present > 1 || f.victim >= TEAM_SIZE ||
                f.on_way > 1 || f.seen_by > 3 || f.reserved != decltype(f.reserved){} || f.ledger.reserved != 0 || (f.present == 0 && (c.alive == 1 || c.respawn_at != NEVER))) {
                return "a champion has an invalid flag, level or role";
            }
            if (!on_map(c.pos) || !on_map(c.destination) || !on_map(f.way.corner) || !on_map(f.way.goal) || (c.alive == 1 && t.map->is_wall(c.pos))) {
                return "a champion is in a wall or off the map";
            }
            const ChampionStats stats = stats_of(s, t, team, i);
            if (c.gold < 0 || c.gold_spent < 0 || c.xp < 0 || c.hp < 0 || c.hp > stats.max_hp || (c.alive == 1) != (c.hp > 0) || c.mana < 0 || c.mana > stats.max_mana) {
                return "a champion's HP, mana, gold or experience is invalid";
            }
            if (spendable_gold(s, t.values, team, i) < 0) {
                return "a champion has spent gold it never had";
            }
            const GoodCounts goods = goods_of(s, team, i);
            if (std::accumulate(goods.begin(), goods.end(), std::int32_t{0}) > t.values.economy_item_slots ||
                (t.rift.game.gear == 0 && std::any_of(f.gear.begin(), f.gear.end(), [](std::uint8_t n) { return n != 0; }))) {
                return "a champion owns too many items, or one that is not on sale";
            }
            std::int64_t earned = 0;
            for (const std::int32_t gold : f.ledger.gold) {
                earned += gold;
            }
            if (earned != c.gold) {
                return "a champion's gold is not the sum of its sources";
            }
            if (f.smites > t.rift.smite.charges || f.wards > t.rift.vision.ward_charges) {
                return "a champion has more charges than it can hold";
            }
            if (!is_valid_ref(c.target) || !is_valid_attack_state(c.action, c.attack_ready_at, c.windup_ends_at) || (c.respawn_at > LATEST_TIME && c.respawn_at != NEVER) ||
                (c.order == Order::Attack) != (c.target.kind != RefKind::None) || (c.order == Order::Recall) != (c.recall_ends_at != 0) ||
                (c.action == Action::WindingUp && c.order != Order::Attack) || (c.alive == 0 && (c.order != Order::None || c.respawn_at == 0))) {
                return "a champion's order, target or timers are invalid";
            }
        }
    }
    return {};
}

std::string_view units_error(const RiftState& s, const RiftTuning& t) {
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (std::size_t slot = 0; slot < RiftState::MINIONS; ++slot) {
            const Minion& m = s.minions[team][slot];
            if (m.alive == 0) {
                if (!is_zero(m)) {
                    return "an empty minion slot is not zero";
                }
                continue;
            }
            const auto kind = static_cast<std::size_t>(m.kind);
            if (m.alive != 1 || kind >= MINION_KIND_SLOTS || m.lane >= LANE_COUNT || m.leg + 1U >= t.paths[team][m.lane].count || m.serial == 0 || m.serial >= s.next_serial[team]) {
                return "a minion has an invalid flag, kind, lane or serial";
            }
            if (!on_map(m.pos) || t.map->is_wall(m.pos) || m.hp < 1 || m.hp > t.stats[kind][m.upgrades].max_hp) {
                return "a minion is in a wall or off the map, or its HP is invalid";
            }
            if (!is_valid_ref(m.target) || !is_valid_attack_state(m.action, m.attack_ready_at, m.windup_ends_at) ||
                (m.action == Action::WindingUp && (m.target.kind == RefKind::None || m.windup_ends_at < t.kinds[kind].attack_windup))) {
                return "a minion's target or timers are invalid";
            }
        }
        for (std::size_t slot = 0; slot < STRUCTURES; ++slot) {
            const Tower& tower = s.towers[team][slot];
            if (tower.alive == 0 ? !is_zero(tower) : tower.alive != 1 || tower.hp < 1 || tower.hp > structure_max_hp(t, slot)) {
                return "a structure has an invalid flag or HP";
            }
            if (!is_valid_ref(tower.target) || !is_valid_attack_state(tower.action, tower.attack_ready_at, tower.windup_ends_at) || tower.ramp > t.tower_ramp_max_steps) {
                return "a structure's target or timers are invalid";
            }
        }
        for (const Projectile& p : s.projectiles[team]) {
            if (p.alive == 0 ? !is_zero(p)
                             : p.alive != 1 || p.source == ProjectileSource::None || p.source > ProjectileSource::Champion || p.target.kind == RefKind::None || !is_valid_ref(p.target) ||
                                   p.tower_slot >= STRUCTURES || p.champion >= TEAM_SIZE || p.attack_damage < 0 || !on_map(p.pos)) {
                return "a projectile is invalid";
            }
        }
        for (const Area& area : s.areas[team]) {
            if (area.alive == 0 ? !is_zero(area) : area.alive != 1 || area.damage < 0 || !on_map(area.pos)) {
                return "a marked area is invalid";
            }
        }
        for (const Ward& w : s.wards[team]) {
            if (w.alive == 0 ? !is_zero(w) : w.alive != 1 || !on_map(w.pos) || w.expires_at == 0) {
                return "a ward is invalid";
            }
        }
    }
    for (std::size_t slot = 0; slot < MONSTER_SLOTS; ++slot) {
        const Monster& m = s.monsters[slot];
        if (m.alive == 0) {
            if (!is_zero(m)) {
                return "an empty monster slot is not zero";
            }
            continue;
        }
        if (m.alive != 1 || static_cast<std::size_t>(m.kind) >= MONSTER_KINDS || m.level < 1 || m.level > CHAMPION_MAX_LEVEL || m.mood > Mood::Leaving ||
            m.target >= TEAMS * TEAM_SIZE || m.serial % MONSTER_SERIALS != slot || m.hp < 1 || m.hp > m.max_hp || m.element > Element::Hextech || m.on_way > 1 || !on_map(m.pos) || !on_map(m.way.corner) || !on_map(m.way.goal)) {
            return "a monster is invalid";
        }
    }
    return {};
}

EntityRef mirrored_ref(EntityRef ref) {
    if (ref.kind == RefKind::Tower) {
        ref.slot = static_cast<std::uint8_t>(mirrored_structure(ref.slot));
    } else if (ref.kind == RefKind::Monster) {
        const std::size_t camp = camp_of_slot(ref.slot);
        const auto slot = static_cast<std::size_t>(CAMP_SLOTS[mirrored_camp(camp)] + ref.slot - CAMP_SLOTS[camp]);
        ref.serial = ref.serial - ref.slot + static_cast<std::uint32_t>(slot);
        ref.slot = static_cast<std::uint8_t>(slot);
    }
    return ref;
}

// Taken from 0, so that the image of 0 is 0 and not -0, which has other bytes.
Vec2 turned(Vec2 p) { return {0.0f - p.x, 0.0f - p.y}; }
Way turned(Way w) { return {.corner = turned(w.corner), .goal = turned(w.goal)}; }
std::uint8_t swapped_bits(std::uint32_t bits) { return static_cast<std::uint8_t>((bits & ~3U) | ((bits & 1U) << 1U) | ((bits >> 1U) & 1U)); }

}  // namespace

RiftState initial_rift_state(const RiftRules& rules, const RiftTuning& t, std::uint64_t seed) {
    RiftState s{};
    s.mechanics_version = RIFT_MECHANICS_VERSION;
    s.rules_hash = rules.hash();
    s.seed = seed;
    s.next_serial = {1, 1};
    s.spawner.next_wave_due = subticks(t.values.waves_first_spawn_ms);
    const GameValues& game = t.rift.game;
    const std::array<std::int32_t, TEAM_SIZE> plays{game.champion_top, game.champion_jungle, game.champion_mid, game.champion_carry, game.champion_support};
    for (std::size_t side = 0; side < TEAMS; ++side) {
        const Team team = static_cast<Team>(side);
        for (std::size_t slot = 0; slot < STRUCTURES; ++slot) {
            s.towers[team][slot].hp = structure_max_hp(t, slot);
            s.towers[team][slot].alive = 1;
        }
        for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
            Champion& c = s.champions[team][i];
            Fighter& f = s.fighters[team][i];
            c.pos = champion_spawn(t, team, i);
            c.level = 1;
            f.role = static_cast<Role>(i);
            if (plays[i] == 0) {
                c.respawn_at = NEVER;
                continue;
            }
            f.present = 1;
            // One charge of Smite is there from the start, and the timer brings the second.
            f.smites = role_of(s, t, team, i).smite == 1 ? 1 : 0;
            f.smite_ready_at = f.smites == 1 && t.rift.smite.charges > 1 ? subticks(t.rift.smite.first_ms) : 0;
            // The first ward is there from the start, the second comes after a recharge.
            f.wards = game.wards == 1 ? 1 : 0;
            f.ward_ready_at = game.wards == 1 && t.rift.vision.ward_charges > 1 ? subticks(t.rift.vision.ward_recharge_ms) : 0;
            const ChampionStats stats = stats_of(s, t, team, i);
            c.hp = stats.max_hp;
            c.mana = stats.max_mana;
            c.alive = 1;
        }
    }
    const CampsValues& camps = t.rift.camps;
    for (std::size_t camp = 0; camp < CAMPS; ++camp) {
        const CampKind kind = camp_kind(camp);
        const bool switched_on = (camp >= DRAGON_CAMP ? game.objectives : game.jungle) == 1;
        const std::int32_t first = kind == CampKind::Gromp || kind == CampKind::Krugs ? camps.first_outer_ms
                                   : kind == CampKind::Scuttler                       ? camps.scuttle_first_ms
                                   : kind == CampKind::Dragon                         ? t.rift.dragon.first_ms
                                   : kind == CampKind::Pit                            ? t.rift.pit.grubs_ms
                                                                                      : camps.first_ms;
        // Everybody knows when the camps appear for the first time.
        s.camps[camp].spawns_at = switched_on ? subticks(first) : 0;
        s.camps[camp].known_spawn_at = {s.camps[camp].spawns_at, s.camps[camp].spawns_at};
    }
    refresh_vision(s, t);
    return s;
}

std::string_view rift_state_error(const RiftState& s, const RiftRules& rules, const RiftTuning& t) {
    if (s.mechanics_version != RIFT_MECHANICS_VERSION) {
        return "the state was made by a different mechanics version";
    }
    if (s.rules_hash != rules.hash()) {
        return "the state was made under different rules";
    }
    if (s.tick > MAX_TICK || static_cast<std::uint8_t>(s.failure) >= FAILURE_COUNT || s.winner > 3 || s.first_blood > 1 || s.first_tower > 1 ||
        s.rift_element > Element::Hextech || s.pit_stage > PitStage::Baron || s.super_lanes[0] >= 1U << LANE_COUNT || s.super_lanes[1] >= 1U << LANE_COUNT || s.next_serial[0] == 0 || s.next_serial[1] == 0) {
        return "a field of the game as a whole is invalid";
    }
    const WaveSpawner& w = s.spawner;
    if (w.wave_spawned > w.wave_size || w.wave_melee > w.wave_size || w.wave_size > t.melee_count + t.caster_count + 1 || !is_zero(w.reserved)) {
        return "the wave spawner is inconsistent";
    }
    for (const Side& side : s.sides) {
        if (side.soul > Element::Hextech || !is_zero(side.reserved)) {
            return "a team's record is invalid";
        }
        for (const std::uint8_t plates : side.plates) {
            if (plates > 5) {
                return "a tower has lost more plates than it had";
            }
        }
    }
    if (const std::string_view error = champions_error(s, t); !error.empty()) {
        return error;
    }
    return units_error(s, t);
}

RiftState mirrored(const RiftState& s) {
    RiftState out = s;
    // A game that one team has won is won by the other in the image. 0 and 3 are their own images.
    out.winner = swapped_bits(s.winner);
    for (std::size_t team = 0; team < TEAMS; ++team) {
        const std::size_t other = 1 - team;
        out.next_serial[team] = s.next_serial[other];
        out.super_lanes[team] = 0;
        for (std::uint8_t lane = 0; lane < LANE_COUNT; ++lane) {
            out.super_lanes[team] = with_bit(out.super_lanes[team], mirrored_lane(lane), has_bit(s.super_lanes[other], lane));
        }
        out.champions[team] = s.champions[other];
        out.fighters[team] = s.fighters[other];
        out.areas[team] = s.areas[other];
        out.wards[team] = s.wards[other];
        out.minions[team] = s.minions[other];
        out.projectiles[team] = s.projectiles[other];
        out.sides[team] = s.sides[other];
        for (std::size_t slot = 0; slot < STRUCTURES; ++slot) {
            out.towers[team][slot] = s.towers[other][mirrored_structure(slot)];
        }
        for (std::size_t slot = 0; slot < LANE_TOWERS; ++slot) {
            out.sides[team].plates[slot] = s.sides[other].plates[mirrored_structure(slot)];
        }
        std::reverse(out.sides[team].inhibitor_back_at.begin(), out.sides[team].inhibitor_back_at.end());
        std::swap(out.wards[team][FIRST_SHRINE], out.wards[team][FIRST_SHRINE + 1]);
        for (Sighting& seen : out.sides[team].enemies) {
            seen.pos = seen.at != 0 ? turned(seen.pos) : seen.pos;
        }
        for (Champion& c : out.champions[team]) {
            c.pos = turned(c.pos);
            c.target = mirrored_ref(c.target);
            c.destination = c.order == Order::Move ? turned(c.destination) : c.destination;
        }
        for (Fighter& f : out.fighters[team]) {
            f.seen_by = swapped_bits(f.seen_by);
            if (f.on_way == 1) {
                f.way = turned(f.way);
            }
        }
        for (Area& area : out.areas[team]) {
            area.pos = area.alive == 1 ? turned(area.pos) : area.pos;
        }
        for (Ward& w : out.wards[team]) {
            w.pos = w.alive == 1 ? turned(w.pos) : w.pos;
        }
        for (Minion& m : out.minions[team]) {
            if (m.alive == 1) {
                m.pos = turned(m.pos);
                m.lane = mirrored_lane(m.lane);
                m.target = mirrored_ref(m.target);
                m.marks = swapped_bits(m.marks);
            }
        }
        for (Projectile& p : out.projectiles[team]) {
            if (p.alive == 1) {
                p.pos = turned(p.pos);
                p.target = mirrored_ref(p.target);
                p.tower_slot = p.source == ProjectileSource::Tower ? static_cast<std::uint8_t>(mirrored_structure(p.tower_slot)) : p.tower_slot;
            }
        }
        for (Tower& tower : out.towers[team]) {
            tower.target = mirrored_ref(tower.target);
        }
    }
    for (std::size_t camp = 0; camp < CAMPS; ++camp) {
        const std::size_t image = mirrored_camp(camp);
        out.camps[image] = s.camps[camp];
        std::swap(out.camps[image].known_spawn_at[0], out.camps[image].known_spawn_at[1]);
        std::swap(out.camps[image].believed_alive[0], out.camps[image].believed_alive[1]);
        for (std::size_t member = 0; member < static_cast<std::size_t>(CAMP_SLOTS[camp + 1] - CAMP_SLOTS[camp]); ++member) {
            const Monster& from = s.monsters[CAMP_SLOTS[camp] + member];
            const std::size_t slot = CAMP_SLOTS[image] + member;
            Monster& m = out.monsters[slot];
            m = from;
            if (m.alive == 1) {
                m.pos = turned(m.pos);
                if (m.on_way == 1) {
                    m.way = turned(m.way);
                }
                m.serial = m.serial - m.serial % MONSTER_SERIALS + static_cast<std::uint32_t>(slot);
                m.target = m.mood == Mood::Fighting ? static_cast<std::uint8_t>((m.target + TEAM_SIZE) % (TEAMS * TEAM_SIZE)) : m.target;
                m.seen_by = swapped_bits(m.seen_by);
            }
        }
    }
    return out;
}

}  // namespace lanesim
