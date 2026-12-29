// The full map's tuning, and its answers to the shared rules (rift_world.hpp).
#include "rift_world.hpp"

#include <cmath>
#include <limits>

namespace lanesim {
namespace {

Vec2 turned(Vec2 p) { return {0.0f - p.x, 0.0f - p.y}; }

LanePath path_of(const MapPlaces& places, std::size_t lane, bool turn) {
    LanePath path{};
    path.count = static_cast<std::size_t>(places.path_points[lane]);
    for (std::size_t i = 0; i < path.count; ++i) {
        path.points[i] = turn ? turned(places.paths[lane][i]) : places.paths[lane][i];
    }
    for (std::size_t i = 0; i + 1 < path.count; ++i) {
        const float dx = path.points[i + 1].x - path.points[i].x;
        const float dy = path.points[i + 1].y - path.points[i].y;
        path.length[i] = std::sqrt(dx * dx + dy * dy);
        path.along[i] = {dx / path.length[i], dy / path.length[i]};
    }
    return path;
}

// Where the monsters of a camp stand around its middle, for the camps with more than one.
Vec2 place_in_camp(CampKind camp, std::size_t member) {
    constexpr std::array<Vec2, 3> THREE{Vec2{0.0f, 0.0f}, Vec2{130.0f, 90.0f}, Vec2{130.0f, -90.0f}};
    constexpr std::array<Vec2, 6> SIX{Vec2{0.0f, 0.0f},     Vec2{110.0f, 60.0f},   Vec2{110.0f, -60.0f},
                                      Vec2{-110.0f, 60.0f}, Vec2{-110.0f, -60.0f}, Vec2{0.0f, 130.0f}};
    constexpr std::array<Vec2, 3> GRUBS{Vec2{0.0f, 120.0f}, Vec2{-105.0f, -60.0f}, Vec2{105.0f, -60.0f}};
    switch (camp) {
        case CampKind::Wolves:
            return THREE[member];
        case CampKind::Raptors:
            return SIX[member];
        case CampKind::Krugs:
            return member == 0 ? Vec2{0.0f, 0.0f} : Vec2{-140.0f, 40.0f};
        case CampKind::Pit:
            return GRUBS[member];
        case CampKind::Blue:
        case CampKind::Gromp:
        case CampKind::Red:
        case CampKind::Scuttler:
        case CampKind::Dragon:
            break;
    }
    return {0.0f, 0.0f};
}

std::int32_t grown(std::int64_t base, std::int64_t per_level, std::int64_t level) {
    // base + per_level * (L - 1) * (0.7025 + 0.0175 * (L - 1)), in ten-thousandths until the end.
    const std::int64_t gained = level - 1;
    return static_cast<std::int32_t>(base + per_level * gained * (7025 + 175 * gained) / SHARE_SCALE);
}

MonsterStats monster_stats(const RiftValues& v, std::size_t kind, std::size_t level) {
    const MonsterValues& m = v.monster[kind];
    const auto l = static_cast<std::int64_t>(level);
    MonsterStats stats{.max_hp = m.hp, .attack_damage = m.ad, .armor = m.armor, .magic_resist = m.magic_resist, .xp = m.xp, .gold = m.gold};
    if (m.growth == 2) {
        stats.max_hp = grown(m.hp, m.hp_per_level, l);
        stats.attack_damage = grown(m.ad, m.ad_per_level, l);
        stats.armor = grown(m.armor, m.armor_per_level, l);
        stats.magic_resist = grown(m.magic_resist, m.magic_resist_per_level, l);
        if (static_cast<MonsterKind>(kind) == MonsterKind::Dragon) {
            // 160 at level 6 to 400 at level 18, a straight line between the two ends that are known.
            stats.xp = m.xp + static_cast<std::int32_t>(std::clamp<std::int64_t>(l - 6, 0, 12)) * m.xp / 8;
        }
        return stats;
    }
    std::int64_t hp_share = v.camp_growth.hp[level - 1];
    if (m.growth == 1 && level >= 3) {
        hp_share = SHARE_SCALE + 1000 * (l - 1);
    } else if (m.growth == 3) {
        hp_share = SHARE_SCALE + 1000 * (std::min<std::int64_t>(l, 9) - 1) + 2000 * (std::clamp<std::int64_t>(l, 9, 17) - 9);
        const std::int64_t gold_share = SHARE_SCALE + 500 * (std::min<std::int64_t>(l, 9) - 1) + 1000 * (std::clamp<std::int64_t>(l, 9, 17) - 9);
        stats.gold = share_of(m.gold, static_cast<std::int32_t>(gold_share));
    }
    stats.max_hp = share_of(m.hp, static_cast<std::int32_t>(hp_share));
    stats.attack_damage = share_of(m.ad, v.camp_growth.ad[level - 1]);
    stats.xp = share_of(m.xp, v.camp_growth.xp[level - 1]);
    return stats;
}

}  // namespace

RiftTuning::RiftTuning(const RiftRules& rules)
    : Tuning(rules.base().values()),
      rift(rules.values()),
      map(rules.shared_map()),
      fountains{map->places().fountain, turned(map->places().fountain)},
      structures{},
      paths{},
      camps{},
      homes{},
      monsters{},
      herald_step(per_tick(rift.herald_minion.move_speed)) {
    const MapPlaces& places = map->places();
    for (std::size_t slot = 0; slot < STRUCTURES; ++slot) {
        structures[0][slot] = places.structures[slot];
        structures[1][slot] = turned(places.structures[mirrored_structure(slot)]);
    }
    for (std::size_t lane = 0; lane < LANE_COUNT; ++lane) {
        paths[0][lane] = path_of(places, lane, false);
        paths[1][lane] = path_of(places, 2 - lane, true);
    }
    for (std::size_t camp = 0; camp < JUNGLE_CAMPS; ++camp) {
        camps[camp] = places.camps[camp];
        camps[camp + JUNGLE_CAMPS] = turned(places.camps[camp]);
    }
    camps[BOT_SCUTTLER] = places.scuttle;
    camps[TOP_SCUTTLER] = turned(places.scuttle);
    camps[DRAGON_CAMP] = places.pit;
    camps[PIT_CAMP] = turned(places.pit);
    for (std::size_t camp = 0; camp < CAMPS; ++camp) {
        const bool turn = camp >= JUNGLE_CAMPS && camp < 2 * JUNGLE_CAMPS;
        for (std::size_t slot = CAMP_SLOTS[camp]; slot < CAMP_SLOTS[camp + 1]; ++slot) {
            const Vec2 place = place_in_camp(camp_kind(camp), slot - CAMP_SLOTS[camp]);
            homes[slot] = {camps[camp].x + (turn ? -place.x : place.x), camps[camp].y + (turn ? -place.y : place.y)};
        }
    }
    for (std::size_t kind = 0; kind < MONSTER_KINDS; ++kind) {
        for (std::size_t level = 1; level <= CHAMPION_MAX_LEVEL; ++level) {
            monsters[kind][level] = monster_stats(rift, kind, level);
        }
    }
    const SuperValues& super = rift.super;
    kinds[static_cast<std::size_t>(MinionKind::Super)] = {.radius = static_cast<float>(super.radius),
                                                          .collision_radius = static_cast<float>(super.collision_radius),
                                                          .attack_range = static_cast<float>(super.attack_range),
                                                          .acquisition_range = static_cast<float>(super.acquisition_range),
                                                          .missile_per_tick = 0.0f,
                                                          .attack_period = subticks(super.attack_period_ms),
                                                          .attack_windup = subticks(super.attack_windup_ms),
                                                          .minion_bonus_share = 0,
                                                          .tower_shot_share = super.tower_shot_share,
                                                          .tower_damage_share = super.tower_damage_share,
                                                          .xp = super.xp};
    const HeraldMinionValues& herald = rift.herald_minion;
    kinds[static_cast<std::size_t>(MinionKind::Herald)] = {.radius = static_cast<float>(herald.radius),
                                                           .collision_radius = static_cast<float>(herald.collision_radius),
                                                           .attack_range = static_cast<float>(herald.attack_range),
                                                           .acquisition_range = static_cast<float>(herald.acquisition_range),
                                                           .missile_per_tick = 0.0f,
                                                           .attack_period = subticks(herald.attack_period_ms),
                                                           .attack_windup = subticks(herald.attack_windup_ms),
                                                           .minion_bonus_share = 0,
                                                           .tower_shot_share = herald.tower_shot_share,
                                                           .tower_damage_share = SHARE_SCALE,
                                                           .xp = 0};
    for (std::int32_t step = 0; step <= MAX_UPGRADES; ++step) {
        const auto at = static_cast<std::size_t>(step);
        stats[static_cast<std::size_t>(MinionKind::Super)][at] = {.max_hp = std::min(super.hp + step * super.hp_per_upgrade, super.hp_max),
                                                                  .attack_damage = std::min(super.ad + step * super.ad_per_upgrade, super.ad_max),
                                                                  .armor = super.armor};
        // The Herald's `upgrades` are her level.
        const std::int64_t level = std::clamp<std::int64_t>(step, 1, CHAMPION_MAX_LEVEL);
        stats[static_cast<std::size_t>(MinionKind::Herald)][at] = {.max_hp = grown(herald.hp, herald.hp_growth, level),
                                                                   .attack_damage = grown(herald.ad, herald.ad_growth, level),
                                                                   .armor = herald.armor};
    }
}

// The reference game's soft limits on movement speed (Dossier: B6f).
static std::int32_t limited_speed(std::int64_t raw) {
    const std::int64_t limited = raw > 490 ? raw / 2 + 230 : raw > 415 ? raw * 4 / 5 + 83 : raw;
    return static_cast<std::int32_t>(limited);
}

// What grows in a straight line from `low` to `high` between two times, and stays there.
static std::int32_t growing(std::int32_t low, std::int32_t high, std::int32_t from_ms, std::int32_t until_ms, std::uint32_t now) {
    const std::int64_t from = subticks(from_ms);
    const std::int64_t until = subticks(until_ms);
    const std::int64_t part = std::clamp<std::int64_t>(now, from, until) - from;
    return low + static_cast<std::int32_t>((high - low) * part / (until - from));
}

namespace {

// The sum of what a champion's gear gives. Armor and magic resistance are in defences_of.
GearValues gear_of(const RiftTuning& t, const Fighter& f) {
    GearValues sum{};
    for (std::size_t n = 0; n < GEAR; ++n) {
        const std::int32_t count = f.gear[n];
        if (count == 0) {
            continue;
        }
        const GearValues& gives = t.rift.gear[n];
        sum.hp += count * gives.hp;
        sum.ability_power += count * gives.ability_power;
        sum.attack_damage += count * gives.attack_damage;
        sum.attack_speed += count * gives.attack_speed;
        sum.haste += count * gives.haste;
        sum.move_speed += count * gives.move_speed;
        sum.crit_share += count * gives.crit_share;
        sum.power_share += count * gives.power_share;
    }
    return sum;
}

// A time between attacks that gets shorter by `share`, in ten-thousandths, of the attack speed whose
// time is `base`. Speeds add up: 1 / result = 1 / time + share / base.
std::uint32_t hastened(std::uint32_t time, std::uint32_t base, std::int32_t share) {
    const std::uint64_t scaled = std::uint64_t{base} * SHARE_SCALE;
    return static_cast<std::uint32_t>(std::uint64_t{time} * scaled / (scaled + std::uint64_t{time} * static_cast<std::uint32_t>(share)));
}

// `crits` is off for an attack on a structure, which takes no critical hits.
ChampionStats stats_with(const RiftState& s, const RiftTuning& t, Team team, std::size_t i, bool crits) {
    const Champion& c = s.champions[team][i];
    const Fighter& f = s.fighters[team][i];
    const Side& side = s.sides[team];
    const RoleValues& role = role_of(s, t, team, i);
    const std::uint32_t now = now_subticks(s);
    const auto slain = [&side](Element e) { return static_cast<std::int32_t>(side.dragons[static_cast<std::size_t>(e)]); };

    ChampionStats stats = champion_stats(t, c);
    const GearValues gear = gear_of(t, f);
    stats.max_hp = share_of(stats.max_hp, role.hp_share) + gear.hp;
    stats.attack_damage = share_of(stats.attack_damage, role.ad_share) + gear.attack_damage;
    stats.move_speed += gear.move_speed;
    if (gear.attack_speed > 0) {
        const std::uint32_t period = hastened(stats.attack_period, t.champion[1].attack_period, gear.attack_speed);
        stats.attack_windup = static_cast<std::uint32_t>(std::uint64_t{stats.attack_windup} * period / stats.attack_period);
        stats.attack_period = period;
    }
    const std::int32_t lane_power = stats.ability_power;
    stats.ability_power = share_of(stats.ability_power + gear.ability_power, SHARE_SCALE + gear.power_share);
    if (stats.orb_rank > 0) {
        stats.orb_damage += share_of(stats.ability_power - lane_power, t.values.orb_ability_power_share);
    }
    if (f.baron_until > now) {
        const PitValues& pit = t.rift.pit;
        stats.attack_damage += growing(pit.baron_ad, pit.baron_ad_max, pit.baron_from_ms, pit.baron_until_ms, now);
        if (stats.orb_rank > 0) {
            const std::int32_t power = growing(pit.baron_ap, pit.baron_ap_max, pit.baron_from_ms, pit.baron_until_ms, now);
            stats.orb_damage += share_of(power, t.values.orb_ability_power_share);
        }
    }
    const std::int32_t might = SHARE_SCALE + t.rift.dragon.infernal_share * slain(Element::Infernal);
    stats.attack_damage = share_of(stats.attack_damage, might);
    if (crits) {
        stats.attack_damage = share_of(stats.attack_damage, SHARE_SCALE + gear.crit_share);
    }
    stats.orb_damage = share_of(share_of(stats.orb_damage, role.orb_share), might);
    const Defences guard = defences_of(s, t, team, i);
    stats.armor = guard.armor;
    stats.magic_resist = guard.magic_resist;

    const std::int32_t hextech = slain(Element::Hextech);
    const bool blue = f.blue_until > now;
    if (hextech > 0) {
        const std::uint32_t faster = static_cast<std::uint32_t>(SHARE_SCALE + t.rift.dragon.hextech_attack_speed * hextech);
        stats.attack_period = static_cast<std::uint32_t>(std::uint64_t{stats.attack_period} * SHARE_SCALE / faster);
        stats.attack_windup = static_cast<std::uint32_t>(std::uint64_t{stats.attack_windup} * SHARE_SCALE / faster);
    }
    if (hextech > 0 || blue || gear.haste > 0) {
        std::int32_t haste = t.rift.dragon.hextech_haste * hextech + (blue ? t.rift.camps.blue_haste : 0) + gear.haste;
        for (std::size_t item = 0; item < ITEMS; ++item) {
            haste += c.items[item] * t.values.items[item].haste;
        }
        stats.orb_cooldown = cooldown_with_haste(t.values, haste);
    }
    if (blue) {
        stats.mana_regen_per_5s += t.rift.camps.blue_regen + share_of(stats.max_mana, t.rift.camps.blue_regen_share);
    }

    std::int64_t bonus = side.soul == Element::Cloud ? t.rift.dragon.soul_cloud_share : 0;
    const bool in_combat = f.combat_at != 0 && now - f.combat_at < subticks(5000);
    if (!in_combat) {
        bonus += std::int64_t{t.rift.dragon.cloud_share} * slain(Element::Cloud);
    }
    if (f.homeguard_from != 0) {
        const HomeguardValues& home = t.rift.homeguard;
        const bool late = now >= subticks(home.late_from_ms);
        const std::int64_t start = late ? home.late_start_share : home.start_share;
        const std::int64_t end = late ? home.late_end_share : home.end_share;
        const std::int64_t decay = subticks(home.decay_ms);
        const std::int64_t passed = std::min<std::int64_t>(now - f.homeguard_from, decay);
        bonus += start - (start - end) * passed / decay;
    }
    stats.move_speed = limited_speed(stats.move_speed * (SHARE_SCALE + bonus) / SHARE_SCALE);
    return stats;
}

}  // namespace

ChampionStats stats_of(const RiftState& s, const RiftTuning& t, Team team, std::size_t i) { return stats_with(s, t, team, i, true); }

std::int32_t structure_max_hp(const RiftTuning& t, std::size_t slot) {
    const StructuresValues& v = t.rift.structures;
    if (slot < LANE_TOWERS) {
        const std::array<std::int32_t, 3> by_tier{t.tower_outer_hp, v.inner_hp, v.inhibitor_tower_hp};
        return by_tier[slot % 3];
    }
    return slot < FIRST_INHIBITOR ? v.nexus_tower_hp : slot < NEXUS ? v.inhibitor_hp : v.nexus_hp;
}

ChampionStats attacks_of(const RiftState& s, const RiftTuning& t, Team team, std::size_t i) {
    const bool on_structure = s.champions[team][i].target.kind == RefKind::Tower;
    ChampionStats stats = stats_with(s, t, team, i, !on_structure);
    if (on_structure && s.sides[team].grubs > 0) {
        // The burn of the grubs' buff ticks every half second for four seconds, and the next attack
        // starts it anew. So an attack brings what burns until the next one.
        const PitValues& pit = t.rift.pit;
        const std::int32_t burn = s.sides[team].grubs == 1 ? pit.grub_burn_1 : s.sides[team].grubs == 2 ? pit.grub_burn_2 : pit.grub_burn_3;
        const std::int64_t time = std::min<std::int64_t>(stats.attack_period, subticks(4000));
        stats.attack_damage += static_cast<std::int32_t>(burn * time / subticks(500));
    }
    return stats;
}

bool tower_is_exposed(const RiftState& s, Team team, std::size_t slot) {
    const std::array<Tower, STRUCTURES>& own = s.towers[team];
    if (own[slot].alive == 0) {
        return false;
    }
    if (slot < LANE_TOWERS) {
        return slot % 3 == 0 || own[slot - 1].alive == 0;
    }
    const bool inhibitor_down = own[FIRST_INHIBITOR].alive == 0 || own[FIRST_INHIBITOR + 1].alive == 0 || own[FIRST_INHIBITOR + 2].alive == 0;
    if (slot < FIRST_INHIBITOR) {
        return inhibitor_down;
    }
    if (slot < NEXUS) {
        return own[lane_tower(slot - FIRST_INHIBITOR, INHIBITOR_TOWER_TIER)].alive == 0;
    }
    return inhibitor_down && own[FIRST_NEXUS_TOWER].alive == 0 && own[FIRST_NEXUS_TOWER + 1].alive == 0;
}

std::int32_t tower_armor(const RiftState& s, const RiftTuning& t, Team, std::size_t slot) {
    if (slot >= FIRST_INHIBITOR) {
        return t.rift.structures.base_armor;
    }
    const std::uint32_t now = now_subticks(s);
    if (now < t.tower_armor_decay_from) {
        return t.tower_armor;
    }
    const std::uint32_t minute = 60 * TICKS_PER_SECOND * SUBTICKS_PER_TICK;
    const std::int64_t lost = std::int64_t{1 + (now - t.tower_armor_decay_from) / minute} * t.tower_armor_decay_per_minute;
    return static_cast<std::int32_t>(std::max<std::int64_t>(t.tower_armor - lost, 0));
}

std::int32_t structure_damage_share(const RiftTuning& t, MinionKind kind, std::size_t slot) {
    return kind == MinionKind::Super && slot >= FIRST_INHIBITOR ? t.rift.super.base_damage_share : t.kinds[static_cast<std::size_t>(kind)].tower_damage_share;
}

// A tower that no enemy minion stands near loses only a fifth of a hit.
std::int32_t tower_takes(const RiftState& s, const RiftTuning& t, Team team, std::size_t slot, std::int32_t amount) {
    if (slot >= FIRST_INHIBITOR) {
        return amount;
    }
    const float range = static_cast<float>(t.rift.structures.backdoor_range);
    const Vec2 pos = t.structures[team][slot];
    for (const Minion& m : s.minions[enemy_of(team)]) {
        if (m.alive == 1 && distance_squared(m.pos, pos) <= range * range) {
            return amount;
        }
    }
    return share_of(amount, SHARE_SCALE - t.rift.structures.backdoor_share);
}

Vec2 champion_spawn(const RiftTuning& t, Team team, std::size_t i) {
    constexpr std::array<Vec2, TEAM_SIZE> PLACES{Vec2{0.0f, 0.0f}, Vec2{160.0f, 0.0f}, Vec2{0.0f, 160.0f}, Vec2{-160.0f, 0.0f}, Vec2{0.0f, -160.0f}};
    const float side = side_of(team);
    return {t.fountains[team].x + side * PLACES[i].x, t.fountains[team].y + side * PLACES[i].y};
}

std::uint32_t recall_time_of(const RiftState& s, const RiftTuning& t, Team team, std::size_t i) {
    return s.fighters[team][i].baron_until > now_subticks(s) ? subticks(t.rift.pit.baron_recall_ms) : t.recall_time;
}

bool can_see_target(const RiftState& s, Team team, EntityRef ref) {
    switch (ref.kind) {
        case RefKind::None:
            return false;
        case RefKind::Tower:
            return true;
        case RefKind::Champion:
            return sees_champion(s, team, ref.slot);
        case RefKind::Minion:
            return has_bit(s.minions[enemy_of(team)][ref.slot].marks, team);
        case RefKind::Monster:
            return has_bit(s.monsters[ref.slot].seen_by, team);
    }
    return false;
}

void note_champion_attack(RiftState& s, const RiftTuning& t, Team team, std::size_t i) {
    Fighter& f = s.fighters[team][i];
    const std::uint32_t now = now_subticks(s);
    if (s.champions[team][i].target.kind == RefKind::Champion) {
        f.victim = s.champions[team][i].target.slot;
    }
    f.combat_at = now;
    // Clearing a camp in the fog tells the enemy nothing.
    if (s.champions[team][i].target.kind != RefKind::Monster) {
        f.revealed_until = now + subticks(t.rift.vision.reveal_ms);
    }
    f.homeguard_from = 0;
}

void note_hits_by(RiftState& s, Team team, std::size_t i, std::uint8_t attackers) {
    for (std::size_t a = 0; a < TEAM_SIZE; ++a) {
        if (has_bit(attackers, a)) {
            s.fighters[team][i].hit_by_at[a] = now_subticks(s);
        }
    }
}

void record_damage(RiftState& s, Team team, std::uint8_t champion, RefKind target, std::int32_t amount) {
    Fighter& f = s.fighters[team][champion];
    const DamageTo to = target == RefKind::Champion  ? DamageTo::Champions
                        : target == RefKind::Minion  ? DamageTo::Minions
                        : target == RefKind::Monster ? DamageTo::Monsters
                                                     : DamageTo::Structures;
    f.ledger.damage[static_cast<std::size_t>(to)] += amount;
    f.combat_at = now_subticks(s);
}

void record_damage_taken(RiftState& s, Team team, std::size_t i, std::int64_t amount) {
    Fighter& f = s.fighters[team][i];
    f.ledger.damage_taken += amount;
    f.combat_at = now_subticks(s);
    f.homeguard_from = 0;
}

std::int32_t bonus_on_hit(RiftState& s, const RiftTuning& t, Team team, std::uint8_t champion) {
    const Champion& c = s.champions[team][champion];
    Fighter& f = s.fighters[team][champion];
    const DragonValues& d = t.rift.dragon;
    const std::uint32_t now = now_subticks(s);
    const std::int32_t gained = c.level - 1;
    std::int32_t bonus = 0;
    if (f.red_until > now) {
        bonus += t.rift.camps.red_damage + gained * t.rift.camps.red_damage_per_level;
    }
    if (f.elder_until > now) {
        // A burn that lasts longer than the time between two attacks is renewed, not added.
        const std::int64_t part = std::min<std::int64_t>(t.champion[c.level].attack_period, subticks(2250));
        const std::int32_t burn = growing(d.elder_burn, d.elder_burn_max, d.elder_burn_from_ms, d.elder_burn_until_ms, now);
        bonus += static_cast<std::int32_t>(std::int64_t{burn} * part / subticks(2250));
    }
    const Element soul = s.sides[team].soul;
    if (f.soul_ready_at <= now && (soul == Element::Infernal || soul == Element::Hextech)) {
        const bool infernal = soul == Element::Infernal;
        bonus += infernal ? d.soul_infernal_damage : d.soul_hextech_damage + gained * d.soul_hextech_damage_per_level;
        f.soul_ready_at = now + subticks(infernal ? d.soul_infernal_ms : d.soul_hextech_ms);
    }
    if (soul == Element::Ocean) {
        f.soul_heal_until = now + subticks(d.soul_ocean_ms);
    }
    return bonus;
}

// A marching minion aims at the point of its path that lies a fixed distance ahead of it, and at
// the next corner when that is nearer. So it comes back to its path after a fight, and it takes
// the corners of the side lanes as they come.
Vec2 march_direction(const RiftTuning& t, Team team, Minion& m) {
    const LanePath& path = t.paths[team][m.lane];
    std::size_t leg = m.leg;
    float along = (m.pos.x - path.points[leg].x) * path.along[leg].x + (m.pos.y - path.points[leg].y) * path.along[leg].y;
    while (along >= path.length[leg] - 1.0f && leg + 2 < path.count) {
        leg += 1;
        along = (m.pos.x - path.points[leg].x) * path.along[leg].x + (m.pos.y - path.points[leg].y) * path.along[leg].y;
    }
    m.leg = static_cast<std::uint8_t>(leg);
    const float ahead = std::min(std::max(along, 0.0f) + t.march_lookahead, path.length[leg]);
    const Vec2 aim{path.points[leg].x + path.along[leg].x * ahead, path.points[leg].y + path.along[leg].y * ahead};
    const Vec2 way{aim.x - m.pos.x, aim.y - m.pos.y};
    // At the end of the path there is nowhere to aim. It keeps its direction, and the Nexus stops it.
    return way.x * way.x + way.y * way.y < 1.0f ? path.along[leg] : way;
}

Vec2 follow_way(const RiftMap& map, Way& way, std::uint8_t& on_way, Vec2 pos, Vec2 goal) {
    // A goal that moved a little, as a champion that is chased does, is still behind the same corner.
    constexpr float SAME_GOAL = 200.0f;
    const bool is_corner = way.corner.x != way.goal.x || way.corner.y != way.goal.y;
    const bool arrived = pos.x == way.corner.x && pos.y == way.corner.y;
    if (on_way == 1 && is_corner && !arrived && distance_squared(goal, way.goal) <= SAME_GOAL * SAME_GOAL) {
        return way.corner;
    }
    way = {.corner = map.next_corner(pos, goal), .goal = goal};
    on_way = 1;
    return way.corner;
}

std::int32_t minion_attack_damage(const RiftState&, const RiftTuning& t, Team, const Minion& m) {
    const std::int32_t own = t.stats[static_cast<std::size_t>(m.kind)][m.upgrades].attack_damage;
    if (!is_strengthened(m)) {
        return own;
    }
    return own + (m.kind == MinionKind::Caster ? t.rift.pit.baron_minion_caster_ad : m.kind == MinionKind::Siege ? t.rift.pit.baron_minion_siege_ad : 0);
}

float minion_attack_range(const RiftTuning& t, const Minion& m) {
    const float own = t.kinds[static_cast<std::size_t>(m.kind)].attack_range;
    if (!is_strengthened(m)) {
        return own;
    }
    const std::int32_t more = m.kind == MinionKind::Melee    ? t.rift.pit.baron_minion_melee_range
                              : m.kind == MinionKind::Caster ? t.rift.pit.baron_minion_caster_range
                              : m.kind == MinionKind::Siege  ? t.rift.pit.baron_minion_siege_range
                                                             : 0;
    return own + static_cast<float>(more);
}

std::int32_t minion_takes_from_minion(const RiftTuning& t, const Minion& m, std::int32_t amount) {
    return is_strengthened(m) && m.kind == MinionKind::Melee ? share_of(amount, SHARE_SCALE - t.rift.pit.baron_minion_melee_guard) : amount;
}

std::int32_t minion_takes_from_champion(const RiftTuning& t, const Minion& m, std::int32_t amount) {
    const bool guarded = is_strengthened(m) && (m.kind == MinionKind::Melee || m.kind == MinionKind::Caster);
    return guarded ? share_of(amount, SHARE_SCALE - t.rift.pit.baron_minion_champion_guard) : amount;
}

bool charges_at_tower(RiftState& s, const RiftTuning& t, Team team, Minion& m, Damage<RiftState>& damage) {
    if (m.kind != MinionKind::Herald || m.target.kind != RefKind::Tower) {
        return false;
    }
    const Team enemy = enemy_of(team);
    if (tower_is_exposed(s, enemy, m.target.slot)) {
        std::int32_t amount = t.rift.pit.charge_damage;
        for (std::uint8_t charge = 0; charge < m.marks / MARK_ONE_CHARGE; ++charge) {
            amount = share_of(amount, t.rift.pit.charge_decay);
        }
        damage.towers[enemy][m.target.slot] += amount;
        m.hp = std::max(share_of(m.hp, SHARE_SCALE - t.rift.pit.charge_cost), 1);
        if (m.marks < 256 - MARK_ONE_CHARGE) {
            m.marks = static_cast<std::uint8_t>(m.marks + MARK_ONE_CHARGE);
        }
    }
    return true;
}

void give_gold(RiftState& s, Team team, std::size_t i, std::int32_t amount, GoldSource source) {
    Champion& c = s.champions[team][i];
    const std::int32_t before = c.gold;
    c.gold = saturating_add(c.gold, amount);
    s.fighters[team][i].ledger.gold[static_cast<std::size_t>(source)] += c.gold - before;
}

void give_xp(RiftState& s, Team team, std::size_t i, std::int64_t amount) {
    s.champions[team][i].xp = saturating_add(s.champions[team][i].xp, amount);
}

void heal(RiftState& s, const RiftTuning& t, Team team, std::size_t i, std::int64_t amount) {
    Champion& c = s.champions[team][i];
    if (c.hp <= 0) {
        return;  // it has fallen in this tick, and nothing brings it back
    }
    const std::int64_t room = std::max<std::int64_t>(stats_of(s, t, team, i).max_hp - c.hp, 0);
    const std::int64_t healed = std::min(room, amount);
    c.hp += static_cast<std::int32_t>(healed);
    s.fighters[team][i].ledger.healed += healed;
}

void pay_for_minion(RiftState& s, const RiftTuning& t, Team team, std::size_t killer, const Minion& m) {
    const std::int32_t gold = m.kind == MinionKind::Super    ? t.rift.super.gold + m.upgrades * t.rift.super.gold_per_upgrade
                              : m.kind == MinionKind::Herald ? t.rift.herald_minion.gold
                                                             : minion_gold(t.values, m.kind, m.upgrades);
    give_gold(s, team, killer, gold, GoldSource::Minions);
    s.champions[team][killer].creep_score += 1;
}

void give_minion_xp(RiftState& s, const RiftTuning& t, Team team, const Minion& m) {
    std::array<bool, TEAM_SIZE> near{};
    std::size_t count = 0;
    for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
        const Champion& c = s.champions[team][i];
        near[i] = c.alive == 1 && distance_squared(c.pos, m.pos) <= t.xp_range * t.xp_range;
        count += near[i] ? 1U : 0U;
    }
    if (count == 0) {
        return;
    }
    const RewardsValues& r = t.rift.rewards;
    const std::array<std::int32_t, TEAM_SIZE> shares{r.minion_xp_share_1, r.minion_xp_share_2, r.minion_xp_share_3, r.minion_xp_share_4, r.minion_xp_share_5};
    for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
        if (near[i]) {
            std::int32_t xp = share_of(t.kinds[static_cast<std::size_t>(m.kind)].xp, shares[count - 1]);
            if (role_of(s, t, team, i).pet == 1) {
                // A jungler learns less from minions, and the less the earlier it is.
                const std::int64_t full_at = subticks(t.rift.pet.minion_xp_full_ms);
                const std::int64_t part = std::min<std::int64_t>(now_subticks(s), full_at);
                xp = share_of(xp, t.rift.pet.minion_xp_share + static_cast<std::int32_t>((SHARE_SCALE - t.rift.pet.minion_xp_share) * part / full_at));
            }
            give_xp(s, team, i, xp);
        }
    }
}

// The finishing steps of the splitmix64 generator, which spread every bit of the input over the output.
std::uint32_t draw(std::uint64_t seed, Draw what, std::uint32_t count) {
    std::uint64_t x = seed + 0x9E3779B97F4A7C15U * ((std::uint64_t{static_cast<std::uint32_t>(what)} << 32U) + count + 1);
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9U;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBU;
    return static_cast<std::uint32_t>((x ^ (x >> 31U)) >> 32U);
}

static std::array<std::uint32_t, TEAM_SIZE> turns(std::uint64_t seed, Draw what, std::uint32_t serial) {
    std::array<std::uint32_t, TEAM_SIZE> out{};
    for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
        out[i] = draw(seed, what, serial * std::uint32_t{TEAM_SIZE} + static_cast<std::uint32_t>(i));
    }
    return out;
}
std::array<std::uint32_t, TEAM_SIZE> turns_at(const RiftState& s, const Minion& m) { return turns(s.seed, Draw::MinionTurn, m.serial); }
std::array<std::uint32_t, TEAM_SIZE> turns_at(const RiftState& s, const Monster& m) { return turns(s.seed, Draw::MonsterTurn, m.serial); }

LanePlace place_in_lane(const RiftTuning& t, Team team, std::uint8_t lane, Vec2 p) {
    LanePlace best{.lane = lane, .leg = 0, .distance = std::numeric_limits<float>::infinity()};
    const LanePath& path = t.paths[team][lane];
    for (std::size_t leg = 0; leg + 1 < path.count; ++leg) {
        const Vec2 from = path.points[leg];
        const float along = std::clamp((p.x - from.x) * path.along[leg].x + (p.y - from.y) * path.along[leg].y, 0.0f, path.length[leg]);
        const float d = std::sqrt(distance_squared(p, {from.x + path.along[leg].x * along, from.y + path.along[leg].y * along}));
        if (d < best.distance) {
            best = {.lane = lane, .leg = static_cast<std::uint8_t>(leg), .distance = d};
        }
    }
    return best;
}

float progress_in_lane(const RiftTuning& t, Team team, std::size_t lane, Vec2 p) {
    const LanePath& path = t.paths[team][lane];
    const LanePlace place = place_in_lane(t, team, static_cast<std::uint8_t>(lane), p);
    float before = 0.0f;
    for (std::size_t leg = 0; leg < place.leg; ++leg) {
        before += path.length[leg];
    }
    const Vec2 from = path.points[place.leg];
    return before + std::clamp((p.x - from.x) * path.along[place.leg].x + (p.y - from.y) * path.along[place.leg].y, 0.0f, path.length[place.leg]);
}

float lane_length(const RiftTuning& t, Team team, std::size_t lane) {
    const LanePath& path = t.paths[team][lane];
    float sum = 0.0f;
    for (std::size_t leg = 0; leg + 1 < path.count; ++leg) {
        sum += path.length[leg];
    }
    return sum;
}

LanePlace nearest_lane(const RiftTuning& t, Team team, Vec2 p) {
    LanePlace best = place_in_lane(t, team, 0, p);
    for (std::uint8_t lane = 1; lane < LANE_COUNT; ++lane) {
        const LanePlace place = place_in_lane(t, team, lane, p);
        best = place.distance < best.distance ? place : best;
    }
    return best;
}

}  // namespace lanesim
