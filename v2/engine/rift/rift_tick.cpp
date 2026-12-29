// The tick of the full map. It runs the shared phases of core/phases.hpp in the lane's order, with
// the full map's own phases between them, and holds what belongs to none of the other files: the
// commands, the waves, structures that fall, and kills.
#include <algorithm>
#include <array>
#include <limits>

#include "rift_items.hpp"
#include "rift_world.hpp"

namespace lanesim {
namespace {

using RiftDamage = Damage<RiftState>;

// The living, visible unit that an Attack or a Smite names, or an empty reference.
EntityRef named_target(const RiftState& s, const RiftCommand& c) {
    const Team enemy = enemy_of(c.team);
    EntityRef ref{};
    if (c.target_kind == RefKind::Minion) {
        for (std::size_t slot = 0; slot < RiftState::MINIONS; ++slot) {
            const Minion& m = s.minions[enemy][slot];
            if (m.alive == 1 && m.serial == c.serial) {
                ref = {.serial = m.serial, .kind = RefKind::Minion, .slot = static_cast<std::uint8_t>(slot), .reserved = 0};
            }
        }
    } else if (c.target_kind == RefKind::Monster) {
        const std::uint32_t slot = c.serial % MONSTER_SERIALS;
        if (slot < MONSTER_SLOTS && s.monsters[slot].alive == 1 && s.monsters[slot].serial == c.serial) {
            ref = {.serial = c.serial, .kind = RefKind::Monster, .slot = static_cast<std::uint8_t>(slot), .reserved = 0};
        }
    } else if (c.target_kind == RefKind::Tower && c.serial < STRUCTURES && tower_is_exposed(s, enemy, c.serial)) {
        ref = {.serial = 0, .kind = RefKind::Tower, .slot = static_cast<std::uint8_t>(c.serial), .reserved = 0};
    } else if (c.target_kind == RefKind::Champion && c.serial < TEAM_SIZE && s.champions[enemy][c.serial].alive == 1) {
        ref = {.serial = 0, .kind = RefKind::Champion, .slot = static_cast<std::uint8_t>(c.serial), .reserved = 0};
    }
    return can_see_target(s, c.team, ref) ? ref : EntityRef{};
}

bool on_map(Vec2 p) { return p.x >= -RiftMap::EDGE && p.x <= RiftMap::EDGE && p.y >= -RiftMap::EDGE && p.y <= RiftMap::EDGE; }

bool at_shop(const RiftState& s, const RiftTuning& t, Team team, std::size_t i) {
    const Champion& c = s.champions[team][i];
    return c.alive == 0 || distance_squared(c.pos, t.fountains[team]) <= t.fountain_radius * t.fountain_radius;
}

std::int32_t smite_damage(const RiftTuning& t, const Fighter& f) {
    const SmiteValues& v = t.rift.smite;
    const auto kills = static_cast<std::int32_t>(f.ledger.large_monsters);
    return kills >= v.kills_3 ? v.damage_3 : kills >= v.kills_2 ? v.damage_2 : v.damage;
}

// How far from a lane the Herald can be called.
constexpr float CALL_DISTANCE = 1200.0f;

std::string_view player_order_error(const RiftCommand& c, const RiftRules& rules, const RiftTuning& t, const RiftState& s) {
    const std::uint32_t now = now_subticks(s);
    const Champion& own = s.champions[c.team][c.champion];
    const Fighter& f = s.fighters[c.team][c.champion];
    if (own.alive == 0 && c.tag != RiftTag::BuyItem) {
        return "a command names a champion that is dead";
    }
    switch (c.tag) {
        case RiftTag::Attack:
            return named_target(s, c).kind == RefKind::None ? "an attack names a target that is not there, not seen or cannot be attacked" : "";
        case RiftTag::CastOrb: {
            const ChampionStats stats = stats_of(s, t, c.team, c.champion);
            if (stats.orb_rank == 0 || own.orb_ready_at > now || own.mana < stats.orb_mana) {
                return "a champion casts an ability that it has not learned, that is on cooldown or that it has no mana for";
            }
            return distance_squared(own.pos, c.pos) > t.orb_range * t.orb_range ? "a champion casts at a point out of range" : "";
        }
        case RiftTag::BuyItem: {
            if (c.amount < 0 || !on_sale(t, static_cast<std::size_t>(c.amount))) {
                return "a champion buys an item that is not on sale";
            }
            if (!at_shop(s, t, c.team, c.champion)) {
                return "a champion buys away from its fountain";
            }
            const RiftPurchase bought = purchase_of(t, goods_of(s, c.team, c.champion), static_cast<std::size_t>(c.amount));
            if (!bought.fits) {
                return "a champion has no room for the item";
            }
            return bought.price > spendable_gold(s, rules.base().values(), c.team, c.champion) ? "a champion cannot pay for the item" : "";
        }
        case RiftTag::PlaceWard: {
            const auto range = static_cast<float>(t.rift.vision.ward_range);
            if (f.wards == 0) {
                return "a champion has no ward to place";
            }
            return distance_squared(own.pos, c.pos) > range * range ? "a champion places a ward out of range" : "";
        }
        case RiftTag::Smite: {
            if (f.smites == 0) {
                return "a champion has no charge of Smite";
            }
            const EntityRef ref = named_target(s, c);
            if (ref.kind != RefKind::Minion && ref.kind != RefKind::Monster) {
                return "Smite names a target that is not there, not seen, or neither a monster nor a minion";
            }
            const TargetSpot spot = locate_target(s, t, c.team, ref);
            const float reach = static_cast<float>(t.rift.smite.range) + spot.radius;
            return distance_squared(own.pos, spot.pos) > reach * reach ? "Smite names a target out of range" : "";
        }
        case RiftTag::CallHerald:
            if (f.eye_until <= now) {
                return "a champion calls the Herald without her eye";
            }
            return nearest_lane(t, c.team, own.pos).distance > CALL_DISTANCE ? "a champion calls the Herald too far from a lane" : "";
        default:
            return "";
    }
}

std::string_view sandbox_error(const RiftCommand& c, const RiftState& s, const RiftTuning& t) {
    const bool on_champion = c.tag == RiftTag::PlaceChampion || c.tag == RiftTag::SetChampionLevel || c.tag == RiftTag::SetHp || c.tag == RiftTag::GiveGold;
    if (on_champion && (s.fighters[c.team][c.champion].present == 0 || (c.tag != RiftTag::GiveGold && s.champions[c.team][c.champion].alive == 0))) {
        return "a command names a champion that is dead or not in this game";
    }
    switch (c.tag) {
        case RiftTag::SetChampionLevel:
            return c.amount < 1 || c.amount > CHAMPION_MAX_LEVEL ? "a command sets a champion level that does not exist" : "";
        case RiftTag::SetHp:
        case RiftTag::GiveGold:
            return c.amount < 1 ? "a command sets HP or gives gold of less than one hundredth" : "";
        case RiftTag::GiveDragon:
            return c.amount < 1 || c.amount > static_cast<std::int32_t>(ELEMENTS) ? "a command names a dragon that does not exist" : "";
        case RiftTag::PlaceMinion: {
            const bool known = c.amount >= 0 && c.amount / 8 < static_cast<std::int32_t>(LANE_COUNT) && c.amount % 8 < static_cast<std::int32_t>(MINION_KIND_SLOTS);
            return !known ? "a placement names a lane or a minion kind that does not exist" : t.map->is_wall(c.pos) ? "a command places a minion in a wall" : "";
        }
        case RiftTag::RemoveStructure:
            return c.serial >= STRUCTURES || s.towers[c.team][c.serial].alive == 0 ? "a command removes a structure that does not stand" : "";
        case RiftTag::SpawnCamp:
            return c.serial >= CAMPS || camp_is_alive(s, c.serial) ? "a command names a camp that does not exist or is there already" : "";
        case RiftTag::ClearCamp:
        case RiftTag::SetSpawnTimes:
            return c.serial >= CAMPS || c.amount < 0 || c.amount > MAX_DURATION_MS ? "a command names a camp or a time that does not exist" : "";
        default:
            return "";
    }
}

// Structures, their plates and their fall.

// Puts out of the game a structure that has no HP left, without what its fall pays.
void remove_structure(RiftState& s, const RiftTuning& t, Team team, std::size_t slot) {
    s.towers[team][slot] = Tower{};
    if (slot == NEXUS) {
        s.winner = static_cast<std::uint8_t>(s.winner | (1U << enemy_of(team)));
    } else if (slot >= FIRST_INHIBITOR) {
        s.sides[team].inhibitor_back_at[slot - FIRST_INHIBITOR] = now_subticks(s) + subticks(t.rift.structures.inhibitor_respawn_ms);
    }
}

// Pays `gold` in equal parts to the living champions of `team` that are near a place.
void share_gold(RiftState& s, const RiftTuning& t, Team team, Vec2 place, std::int32_t gold) {
    const auto range = static_cast<float>(t.rift.structures.share_range);
    std::array<bool, TEAM_SIZE> near{};
    std::int32_t count = 0;
    for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
        const Champion& c = s.champions[team][i];
        near[i] = c.alive == 1 && distance_squared(c.pos, place) <= range * range;
        count += near[i] ? 1 : 0;
    }
    for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
        if (near[i]) {
            give_gold(s, team, i, gold / count, GoldSource::Structures);
        }
    }
}

// What one plate pays. An outer tower's lose worth with every full minute after a set time.
std::int32_t plate_gold(const RiftTuning& t, std::size_t slot, std::uint32_t now) {
    const StructuresValues& v = t.rift.structures;
    const std::uint32_t from = subticks(v.plate_gold_decay_from_ms);
    if (slot % 3 != 0 || now < from) {
        return v.plate_gold;
    }
    const std::uint32_t minutes = (now - from) / subticks(60'000);
    return v.plate_gold - static_cast<std::int32_t>(std::min<std::int64_t>(std::int64_t{minutes} * v.plate_gold_decay_per_minute, v.plate_gold_decay_max));
}

void break_plates(RiftState& s, const RiftTuning& t, Team team, std::size_t slot) {
    const StructuresValues& v = t.rift.structures;
    const std::array<std::int32_t, 5> breaks_at{v.plate_1_missing, v.plate_2_missing, v.plate_3_missing, v.plate_4_missing, v.plate_5_missing};
    const Tower& tower = s.towers[team][slot];
    const std::int64_t full = structure_max_hp(t, slot);
    const std::int64_t missing = (full - tower.hp) * SHARE_SCALE / full;
    std::uint8_t& broken = s.sides[team].plates[slot];
    while (broken < breaks_at.size() && missing >= breaks_at[broken]) {
        broken += 1;
        share_gold(s, t, enemy_of(team), t.structures[team][slot], plate_gold(t, slot, now_subticks(s)));
    }
}

void pay_for_structure(RiftState& s, const RiftTuning& t, Team team, std::size_t slot, bool first) {
    const StructuresValues& v = t.rift.structures;
    const Team enemy = enemy_of(team);
    const Vec2 place = t.structures[team][slot];
    const std::array<std::int32_t, 3> lane_gold{v.outer_gold, v.inner_gold, v.inhibitor_tower_gold};
    const std::int32_t gold = slot < LANE_TOWERS ? lane_gold[slot % 3] : slot < FIRST_INHIBITOR ? v.nexus_tower_gold : 0;
    const auto range = static_cast<float>(v.share_range);
    for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
        if (s.fighters[enemy][i].present == 1) {
            give_gold(s, enemy, i, gold, GoldSource::Structures);
        }
        if (s.champions[enemy][i].alive == 1 && distance_squared(s.champions[enemy][i].pos, place) <= range * range) {
            s.fighters[enemy][i].ledger.structures += 1;
        }
    }
    if (slot < FIRST_INHIBITOR) {
        s.sides[enemy].towers_taken += 1;
        if (first) {
            share_gold(s, t, enemy, place, v.first_tower_gold);
        }
    } else if (slot < NEXUS) {
        share_gold(s, t, enemy, place, v.inhibitor_gold);
    }
}

// Phase 8 for structures. Both teams' first towers count as the first when they fall in one tick.
void fall_structures(RiftState& s, const RiftTuning& t) {
    const bool first = s.first_tower == 0;
    for (std::size_t side = 0; side < TEAMS; ++side) {
        const Team team = static_cast<Team>(side);
        for (std::size_t slot = 0; slot < STRUCTURES; ++slot) {
            Tower& tower = s.towers[team][slot];
            if (tower.alive == 0) {
                continue;
            }
            if (slot < LANE_TOWERS) {
                break_plates(s, t, team, slot);
            }
            if (tower.hp <= 0) {
                pay_for_structure(s, t, team, slot, first);
                s.first_tower = slot < FIRST_INHIBITOR ? 1 : s.first_tower;
                remove_structure(s, t, team, slot);
            }
        }
    }
}

// Phase 9 for structures: inhibitors come back, and what stands in the base mends once a second.
void mend_structures(RiftState& s, const RiftTuning& t) {
    const std::uint32_t now = now_subticks(s);
    const StructuresValues& v = t.rift.structures;
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (std::size_t lane = 0; lane < LANE_COUNT; ++lane) {
            std::uint32_t& back_at = s.sides[team].inhibitor_back_at[lane];
            if (back_at != 0 && back_at <= now) {
                back_at = 0;
                s.towers[team][FIRST_INHIBITOR + lane] = Tower{};
                s.towers[team][FIRST_INHIBITOR + lane].alive = 1;
                s.towers[team][FIRST_INHIBITOR + lane].hp = v.inhibitor_hp;
            }
        }
        if (s.tick % TICKS_PER_SECOND == 0) {
            for (std::size_t slot = FIRST_INHIBITOR; slot < STRUCTURES; ++slot) {
                Tower& tower = s.towers[team][slot];
                if (tower.alive == 1) {
                    tower.hp = std::min(tower.hp + (slot == NEXUS ? v.nexus_regen_per_5s : v.inhibitor_regen_per_5s) / 5, structure_max_hp(t, slot));
                }
            }
        }
    }
}

// Kills. As in the lane, every death of the tick is paid from the state in which all still stood.

// The champions as they stood when the deaths of a tick were found.
struct Standing {
    std::array<std::array<Champion, TEAM_SIZE>, TEAMS> champions;
    std::array<std::array<Fighter, TEAM_SIZE>, TEAMS> fighters;
};

// The champion that is credited with the kill of champion `i`: of those that hurt it within the
// credit time, the one that did so last. When several did in one tick, chance picks one of them, by
// a number that both teams share. NO_CHAMPION for an execution.
std::uint8_t killer_of_champion(const RiftTuning& t, const Fighter& victim, std::size_t i, std::uint64_t seed, std::uint32_t now) {
    std::array<std::uint8_t, TEAM_SIZE> last_ones{};
    std::uint32_t count = 0;
    std::uint32_t last = 1;  // 0 stands for never
    for (std::size_t a = 0; a < TEAM_SIZE; ++a) {
        const std::uint32_t at = victim.hit_by_at[a];
        if (at < last || now - at > t.kill_credit) {
            continue;
        }
        count = at > last ? 0 : count;
        last = at;
        last_ones[count] = static_cast<std::uint8_t>(a);
        count += 1;
    }
    return count == 0 ? NO_CHAMPION : last_ones[draw(seed, Draw::LastHitTie, victim.ledger.deaths * std::uint32_t{TEAM_SIZE} + static_cast<std::uint32_t>(i)) % count];
}

void pay_for_champion(RiftState& s, const RiftTuning& t, const Standing& stood, Team team, std::size_t i, std::uint8_t killer, bool first) {
    const std::uint32_t now = now_subticks(s);
    const RewardsValues& r = t.rift.rewards;
    const Team enemy = enemy_of(team);
    const std::array<std::array<Champion, TEAM_SIZE>, TEAMS>& before = stood.champions;
    const Champion& victim = before[team][i];
    const Fighter& f = stood.fighters[team][i];
    std::array<bool, TEAM_SIZE> assists{};
    std::array<bool, TEAM_SIZE> learns{};
    std::int32_t assist_count = 0;
    std::int32_t learn_count = 0;
    for (std::size_t j = 0; j < TEAM_SIZE; ++j) {
        const Champion& foe = before[enemy][j];
        const std::uint32_t at = f.hit_by_at[j];
        assists[j] = killer != NO_CHAMPION && j != killer && at != 0 && now - at <= subticks(r.assist_window_ms);
        const bool near = foe.alive == 1 && distance_squared(foe.pos, victim.pos) <= t.kill_xp_range * t.kill_xp_range;
        learns[j] = near || assists[j] || j == killer;
        assist_count += assists[j] ? 1 : 0;
        learn_count += learns[j] ? 1 : 0;
    }
    if (killer != NO_CHAMPION) {
        const std::int32_t gold = kill_gold(t.values, victim.level);
        give_gold(s, enemy, killer, gold + (first ? r.first_blood_gold : 0), GoldSource::Kills);
        s.champions[enemy][killer].kills += 1;
        s.sides[enemy].kills += 1;
        Fighter& winner = s.fighters[enemy][killer];
        if (before[enemy][killer].alive == 1) {
            const std::uint32_t until = now + subticks(t.rift.camps.buff_ms);
            winner.blue_until = f.blue_until > now ? until : winner.blue_until;
            winner.red_until = f.red_until > now ? until : winner.red_until;
        }
        for (std::size_t j = 0; j < TEAM_SIZE; ++j) {
            if (assists[j]) {
                give_gold(s, enemy, j, share_of(gold, r.assist_share) / assist_count, GoldSource::Assists);
                s.fighters[enemy][j].ledger.assists += 1;
            }
        }
    }
    for (std::size_t j = 0; j < TEAM_SIZE; ++j) {
        if (learns[j]) {
            const std::int32_t alone = kill_xp(t.values, exact_level(victim, t), exact_level(before[enemy][j], t));
            give_xp(s, enemy, j, learn_count == 1 ? alone : share_of(alone, r.shared_kill_xp_share) / learn_count);
        }
    }
}

// How much longer a death lasts late in the game, in hundred-thousandths.
std::int64_t longer_death(const DeathValues& v, std::uint32_t now) {
    const auto steps_between = [&v, now](std::int32_t from_ms, std::int32_t until_ms) {
        const std::uint32_t from = subticks(from_ms);
        const std::uint32_t until = subticks(until_ms);
        return now < from ? std::int64_t{0} : std::int64_t{1} + (std::min(now, until - 1) - from) / subticks(v.step_ms);
    };
    const std::int64_t share = steps_between(v.from_1_ms, v.from_2_ms) * v.step_1_share + steps_between(v.from_2_ms, v.from_3_ms) * v.step_2_share +
                               steps_between(v.from_3_ms, MAX_DURATION_MS) * v.step_3_share;
    return std::min<std::int64_t>(share, v.most_share);
}

void kill_champions(RiftState& s, const RiftTuning& t) {
    const std::uint32_t now = now_subticks(s);
    std::array<std::array<bool, TEAM_SIZE>, TEAMS> dies{};
    bool any = false;
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
            const Champion& c = s.champions[team][i];
            // The enemy fountain kills a champion that enters it (decision D-13).
            const float d2 = distance_squared(c.pos, t.fountains[1 - team]);
            dies[team][i] = c.alive == 1 && (c.hp <= 0 || d2 <= t.fountain_radius * t.fountain_radius);
            any = any || dies[team][i];
        }
    }
    if (!any) {
        return;
    }
    const Standing stood{.champions = s.champions, .fighters = s.fighters};
    // Every kill of the first tick with a kill counts as the first, for either team.
    const bool first = s.first_blood == 0;
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
            if (dies[team][i]) {
                const std::uint8_t killer = killer_of_champion(t, stood.fighters[team][i], i, s.seed, now);
                pay_for_champion(s, t, stood, static_cast<Team>(team), i, killer, first);
                s.first_blood = killer != NO_CHAMPION ? 1 : s.first_blood;
            }
        }
    }
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
            if (dies[team][i]) {
                Champion& c = s.champions[team][i];
                const std::int64_t base = t.champion[c.level].respawn;
                die(c, t.fountains[team], now + static_cast<std::uint32_t>(base * (100'000 + longer_death(t.rift.death, now)) / 100'000));
                // What a life held is gone. What the champion is and what it has done stays.
                const Fighter old = s.fighters[team][i];
                Fighter& f = s.fighters[team][i];
                f = Fighter{};
                f.present = old.present;
                f.role = old.role;
                f.smites = old.smites;
                f.smite_ready_at = old.smite_ready_at;
                f.wards = old.wards;
                f.ward_ready_at = old.ward_ready_at;
                f.ledger = old.ledger;
                f.ledger.deaths += 1;
            }
        }
    }
}

// The mountain soul's shield takes the first part of the tick's damage, when its champion has not
// been hurt for a while.
void raise_shields(RiftState& s, const RiftTuning& t, RiftDamage& damage) {
    const std::uint32_t now = now_subticks(s);
    for (std::size_t team = 0; team < TEAMS; ++team) {
        if (s.sides[team].soul != Element::Mountain) {
            continue;
        }
        for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
            Fighter& f = s.fighters[team][i];
            if (damage.champions[team][i] <= 0) {
                continue;
            }
            if (f.soul_ready_at <= now) {
                damage.champions[team][i] = std::max<std::int64_t>(damage.champions[team][i] - t.rift.dragon.soul_mountain_block, 0);
            }
            f.soul_ready_at = now + subticks(t.rift.dragon.soul_mountain_ms);
        }
    }
}

// The Elder's buff: a champion that its holder has just hurt dies below a share of its HP.
void execute_the_weak(RiftState& s, const RiftTuning& t, const RiftDamage& damage) {
    const std::uint32_t now = now_subticks(s);
    for (std::size_t side = 0; side < TEAMS; ++side) {
        const Team team = static_cast<Team>(side);
        std::uint32_t holders = 0;
        for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
            holders |= s.fighters[enemy_of(team)][i].elder_until > now ? 1U << i : 0U;
        }
        for (std::size_t i = 0; i < TEAM_SIZE && holders != 0; ++i) {
            Champion& c = s.champions[team][i];
            if (c.alive == 1 && (damage.champions_hit_by[team][i] & holders) != 0 && c.hp < share_of(stats_of(s, t, team, i).max_hp, t.rift.dragon.elder_execute_share)) {
                c.hp = 0;
            }
        }
    }
}

// A charge comes back at a time, and the next one is counted from there.
void recharge(std::uint8_t& charges, std::uint32_t& ready_at, std::int32_t most, std::uint32_t time, std::uint32_t now) {
    if (ready_at != 0 && ready_at <= now) {
        charges += 1;
        ready_at = charges < most ? ready_at + time : 0;
    }
}

std::uint32_t ward_recharge(const RiftTuning& t, std::uint8_t level) {
    return subticks(t.rift.vision.ward_recharge_ms - (level - 1) * t.rift.vision.ward_recharge_per_level_ms);
}

// Phase 9 for what the full map adds to a champion.
void fighter_upkeep(RiftState& s, const RiftTuning& t) {
    constexpr std::uint32_t INCOME_EVERY = 10 * TICKS_PER_SECOND;
    constexpr std::uint32_t INCOME_FROM = 65 * TICKS_PER_SECOND;
    constexpr std::uint32_t TICKS_PER_FIVE_SECONDS = 5 * TICKS_PER_SECOND;
    const std::uint32_t now = now_subticks(s);
    const DragonValues& d = t.rift.dragon;
    for (std::size_t n = 0; n < TEAMS * TEAM_SIZE; ++n) {
        const Team team = static_cast<Team>(n / TEAM_SIZE);
        const std::size_t i = n % TEAM_SIZE;
        const Champion& c = s.champions[team][i];
        Fighter& f = s.fighters[team][i];
        if (f.present == 0) {
            continue;
        }
        const RoleValues& role = role_of(s, t, team, i);
        if (role.income > 0 && s.tick >= INCOME_FROM && (s.tick - INCOME_FROM) % INCOME_EVERY == 0) {
            give_gold(s, team, i, role.income, GoldSource::Income);
        }
        recharge(f.smites, f.smite_ready_at, t.rift.smite.charges, subticks(t.rift.smite.recharge_ms), now);
        recharge(f.wards, f.ward_ready_at, t.rift.vision.ward_charges, ward_recharge(t, c.level), now);
        if (c.order != Order::Move && c.order != Order::Attack) {
            f.on_way = 0;
            f.way = Way{};
        }
        if (c.alive == 0) {
            continue;
        }
        const float from_home = distance_squared(c.pos, t.fountains[team]);
        const auto reach = static_cast<float>(t.rift.homeguard.reach);
        if (from_home <= t.fountain_radius * t.fountain_radius) {
            f.homeguard_from = now;
        } else if (from_home > reach * reach) {
            f.homeguard_from = 0;
        }
        const std::int32_t oceans = s.sides[team].dragons[static_cast<std::size_t>(Element::Ocean)];
        const bool in_combat = f.combat_at != 0 && now - f.combat_at < subticks(5000);
        const bool red = f.red_until > now && !in_combat;
        if (red || oceans > 0 || f.soul_heal_until > now) {
            const std::int32_t max_hp = stats_of(s, t, team, i).max_hp;
            const std::int32_t per_five_seconds = (red ? share_of(max_hp, t.rift.camps.red_regen_share) : 0) + share_of(max_hp - c.hp, d.ocean_missing_share * oceans) +
                                                  (f.soul_heal_until > now ? static_cast<std::int32_t>(std::int64_t{d.soul_ocean_heal} * 5000 / d.soul_ocean_ms) : 0);
            f.extra_regen_carry += static_cast<std::uint32_t>(std::max(per_five_seconds, 0));
            heal(s, t, team, i, f.extra_regen_carry / TICKS_PER_FIVE_SECONDS);
            f.extra_regen_carry %= TICKS_PER_FIVE_SECONDS;
        }
    }
    for (std::array<Ward, WARD_SLOTS>& wards : s.wards) {
        for (Ward& w : wards) {
            if (w.alive == 1 && w.expires_at <= now) {
                w = Ward{};
            }
        }
    }
}

// Commands.

bool place_minion(RiftState& s, const RiftTuning& t, Team team, std::uint8_t lane, MinionKind kind, Vec2 pos, std::uint8_t upgrades) {
    if (!spawn_minion(s, t, team, lane, kind, pos, upgrades)) {
        return false;
    }
    for (Minion& m : s.minions[team]) {
        if (m.alive == 1 && m.serial == s.next_serial[team] - 1) {
            m.leg = place_in_lane(t, team, lane, pos).leg;
        }
    }
    return true;
}

void use_smite(RiftState& s, const RiftTuning& t, const RiftCommand& c, RiftDamage& damage) {
    Fighter& f = s.fighters[c.team][c.champion];
    const EntityRef ref = named_target(s, c);
    if (f.smites == 0 || (ref.kind != RefKind::Minion && ref.kind != RefKind::Monster)) {
        return;
    }
    const std::uint32_t now = now_subticks(s);
    const std::int32_t amount = smite_damage(t, f);
    f.smites -= 1;
    f.smite_ready_at = f.smite_ready_at == 0 ? now + subticks(t.rift.smite.recharge_ms) : f.smite_ready_at;
    if (ref.kind == RefKind::Monster) {
        hit_monster(s, damage, c.team, c.champion, ref.slot, now, amount);
        return;
    }
    const Team enemy = enemy_of(c.team);
    damage.minions_from_champions[enemy][ref.slot] += amount;
    note_hit(damage, {.began = now, .amount = amount, .kind = RefKind::Minion, .team = enemy, .slot = ref.slot, .champion = c.champion});
    record_damage(s, c.team, c.champion, RefKind::Minion, std::min(amount, s.minions[enemy][ref.slot].hp));
}

bool call_herald(RiftState& s, const RiftTuning& t, Team team, std::size_t i) {
    std::int32_t levels = 0;
    std::int32_t count = 0;
    for (std::size_t j = 0; j < TEAM_SIZE; ++j) {
        levels += s.fighters[team][j].present == 1 ? s.champions[team][j].level : 0;
        count += s.fighters[team][j].present;
    }
    s.fighters[team][i].eye_until = 0;
    const Vec2 pos = s.champions[team][i].pos;
    return place_minion(s, t, team, nearest_lane(t, team, pos).lane, MinionKind::Herald, pos, static_cast<std::uint8_t>(levels / count));
}

// The champion's own order, and what goes beside it.
bool apply_player_order(RiftState& s, const RiftTuning& t, const RiftCommand& c, RiftDamage& damage) {
    Champion& own = s.champions[c.team][c.champion];
    // Whatever a champion does with its hands ends its recall.
    if (own.order == Order::Recall && (c.tag == RiftTag::PlaceWard || c.tag == RiftTag::Smite || c.tag == RiftTag::CallHerald)) {
        clear_order(own);
    }
    switch (c.tag) {
        case RiftTag::PlaceWard:
            place_ward(s, t, c.team, c.champion, c.pos);
            return true;
        case RiftTag::Smite:
            use_smite(s, t, c, damage);
            return true;
        case RiftTag::CallHerald:
            return call_herald(s, t, c.team, c.champion);
        case RiftTag::BuyItem:
            buy_good(s, t, c.team, c.champion, static_cast<std::size_t>(c.amount));
            return true;
        default: {
            const EntityRef target = c.tag == RiftTag::Attack ? named_target(s, c) : EntityRef{};
            const Vec2 pos = c.tag == RiftTag::Move ? t.map->nearest_open(c.pos, side_of(c.team)) : c.pos;
            apply_champion_order(s, t, c.team, c.champion, {.tag = static_cast<CommandTag>(c.tag), .pos = pos, .amount = c.amount, .target = target});
            return true;
        }
    }
}

bool apply_sandbox_tool(RiftState& s, const RiftTuning& t, const RiftCommand& c) {
    switch (c.tag) {
        case RiftTag::PlaceChampion: {
            Fighter& f = s.fighters[c.team][c.champion];
            apply_champion_order(s, t, c.team, c.champion, {.tag = CommandTag::PlaceChampion, .pos = t.map->nearest_open(c.pos, side_of(c.team)), .amount = 0, .target = {}});
            f.on_way = 0;
            f.homeguard_from = 0;
            return true;
        }
        case RiftTag::SetChampionLevel:
            apply_champion_order(s, t, c.team, c.champion, {.tag = CommandTag::SetChampionLevel, .pos = {}, .amount = c.amount, .target = {}});
            return true;
        case RiftTag::SetHp:
            s.champions[c.team][c.champion].hp = std::min(c.amount, stats_of(s, t, c.team, c.champion).max_hp);
            return true;
        case RiftTag::GiveGold:
            give_gold(s, c.team, c.champion, c.amount, GoldSource::Income);
            return true;
        case RiftTag::GiveDragon:
            give_dragon(s, t, c.team, static_cast<Element>(c.amount));
            return true;
        case RiftTag::PlaceMinion:
            return place_minion(s, t, c.team, static_cast<std::uint8_t>(c.amount / 8), static_cast<MinionKind>(c.amount % 8), c.pos, upgrades_at(t, now_subticks(s)));
        case RiftTag::RemoveStructure:
            remove_structure(s, t, c.team, c.serial);
            return true;
        case RiftTag::SpawnCamp:
            spawn_camp(s, t, c.serial);
            return true;
        case RiftTag::ClearCamp: {
            // Both teams know it, as if they had watched. A scene must not begin with a false belief.
            clear_camp(s, t, c.serial);
            Camp& camp = s.camps[c.serial];
            camp.believed_alive = {0, 0};
            camp.known_spawn_at = {camp.spawns_at, camp.spawns_at};
            return true;
        }
        case RiftTag::SetSpawnTimes:
            s.camps[c.serial].spawns_at = subticks(c.amount);
            s.camps[c.serial].known_spawn_at = {subticks(c.amount), subticks(c.amount)};
            return true;
        default:
            return true;
    }
}

bool apply_commands(RiftState& s, const RiftTuning& t, std::span<const RiftCommand> commands, RiftDamage& damage) {
    for (const RiftCommand& c : commands) {
        if (!(is_player_order(c.tag) ? apply_player_order(s, t, c, damage) : apply_sandbox_tool(s, t, c))) {
            return false;
        }
    }
    return true;
}

// Phase 2. One schedule for all lanes. A wave that begins while the enemy inhibitor of its lane is
// down has a super minion at its front in place of the siege minion, and two while all three are.
bool spawn_waves(RiftState& s, const RiftTuning& t) {
    const std::uint32_t now = now_subticks(s);
    const std::array<std::int32_t, LANE_COUNT> plays{t.rift.game.lane_top, t.rift.game.lane_mid, t.rift.game.lane_bot};
    WaveSpawner& w = s.spawner;
    start_wave(w, t, now);
    while (w.wave_spawned < w.wave_size && w.next_minion_due <= now) {
        const MinionKind kind = kind_in_wave(w);
        for (std::size_t side = 0; side < TEAMS; ++side) {
            const Team team = static_cast<Team>(side);
            const std::array<Tower, STRUCTURES>& enemy = s.towers[1 - side];
            if (w.wave_spawned == 0) {
                s.super_lanes[team] = 0;
                for (std::size_t lane = 0; lane < LANE_COUNT; ++lane) {
                    s.super_lanes[team] = with_bit(s.super_lanes[team], lane, enemy[FIRST_INHIBITOR + lane].alive == 0);
                }
            }
            for (std::size_t k = 0; k < LANE_COUNT; ++k) {
                // The second team goes through its lanes backwards, so that a mirrored game
                // gives the mirrored minions the same numbers.
                const std::size_t lane = team == 0 ? k : LANE_COUNT - 1 - k;
                if (plays[lane] == 0) {
                    continue;
                }
                const LanePath& path = t.paths[team][lane];
                const auto lane_number = static_cast<std::uint8_t>(lane);
                const bool super = has_bit(s.super_lanes[team], lane);
                const std::size_t supers = w.wave_spawned != 0 || !super ? 0 : s.super_lanes[team] == (1U << LANE_COUNT) - 1 ? 2 : 1;
                for (std::size_t n = 0; n < supers; ++n) {
                    const float ahead = 130.0f * static_cast<float>(n + 1);
                    const Vec2 pos{path.points[0].x + path.along[0].x * ahead, path.points[0].y + path.along[0].y * ahead};
                    if (!spawn_minion(s, t, team, lane_number, MinionKind::Super, pos, w.wave_upgrades)) {
                        return false;
                    }
                }
                if (super && kind == MinionKind::Siege) {
                    continue;
                }
                if (!spawn_minion(s, t, team, lane_number, kind, path.points[0], w.wave_upgrades)) {
                    return false;
                }
            }
        }
        w.wave_spawned += 1;
        w.next_minion_due += t.minion_spacing;
    }
    finish_wave(w);
    return true;
}

}  // namespace

void place_ward(RiftState& s, const RiftTuning& t, Team team, std::size_t i, Vec2 pos) {
    Fighter& f = s.fighters[team][i];
    if (f.wards == 0) {
        return;
    }
    const std::uint32_t now = now_subticks(s);
    const std::uint8_t level = s.champions[team][i].level;
    std::size_t place = i * WARDS_PER_CHAMPION;
    for (std::size_t slot = place + 1; slot < (i + 1) * WARDS_PER_CHAMPION; ++slot) {
        // An empty slot expires at 0, so it is always taken before a standing ward.
        if (s.wards[team][slot].expires_at < s.wards[team][place].expires_at) {
            place = slot;
        }
    }
    const std::uint32_t lasts = subticks(t.rift.vision.ward_ms + (level - 1) * t.rift.vision.ward_per_level_ms);
    s.wards[team][place] = {.pos = t.map->nearest_open(pos, side_of(team)), .expires_at = now + lasts, .alive = 1, .reserved = {}};
    f.wards -= 1;
    f.ward_ready_at = f.ward_ready_at == 0 ? now + ward_recharge(t, level) : f.ward_ready_at;
    f.ledger.wards += 1;
}

std::string_view rift_command_error(const RiftCommand& c, const RiftRules& rules, const RiftTuning& t, const RiftState& s) {
    if (c.team >= TEAMS || c.champion >= TEAM_SIZE) {
        return "a command names a team or a champion that does not exist";
    }
    const auto tag = static_cast<std::uint8_t>(c.tag);
    const bool known = (tag >= static_cast<std::uint8_t>(RiftTag::Move) && tag <= static_cast<std::uint8_t>(RiftTag::CallHerald)) ||
                       (tag >= static_cast<std::uint8_t>(RiftTag::SetHp) && tag <= static_cast<std::uint8_t>(RiftTag::GiveDragon));
    if (!known) {
        return "unknown command";
    }
    const bool has_pos = c.tag == RiftTag::Move || c.tag == RiftTag::PlaceChampion || c.tag == RiftTag::CastOrb || c.tag == RiftTag::PlaceWard || c.tag == RiftTag::PlaceMinion;
    const bool has_target = c.tag == RiftTag::Attack || c.tag == RiftTag::Smite;
    const bool has_serial = has_target || (tag >= static_cast<std::uint8_t>(RiftTag::RemoveStructure) && tag <= static_cast<std::uint8_t>(RiftTag::SetSpawnTimes));
    const bool has_amount = c.tag == RiftTag::SetChampionLevel || c.tag == RiftTag::BuyItem || c.tag == RiftTag::SetHp || c.tag == RiftTag::GiveGold ||
                            c.tag == RiftTag::PlaceMinion || c.tag == RiftTag::SetSpawnTimes || c.tag == RiftTag::GiveDragon;
    if ((!has_pos && (c.pos.x != 0.0f || c.pos.y != 0.0f)) || (!has_target && c.target_kind != RefKind::None) || (!has_serial && c.serial != 0) ||
        (!has_amount && c.amount != 0)) {
        return "a command carries fields it does not use";
    }
    if (has_pos && !on_map(c.pos)) {  // also refuses what is not a number
        return "a command names a place outside the map";
    }
    return is_player_order(c.tag) ? player_order_error(c, rules, t, s) : sandbox_error(c, s, t);
}

std::int64_t spendable_gold(const RiftState& state, const RulesetValues& v, Team team, std::size_t champion) {
    const Champion& c = state.champions[team][champion];
    return given_gold(v, now_subticks(state)) + c.gold - c.gold_spent;
}

void advance(RiftState& s, const RiftTuning& t, std::span<const RiftCommand> commands) {
    if (s.failure != Failure::None || s.winner != 0) {
        return;
    }
    if (s.tick >= MAX_TICK) {
        s.failure = Failure::TickLimit;
        return;
    }
    RiftDamage damage;
    if (!apply_commands(s, t, commands, damage)) {  //  1. commands. Smite is a hit of this tick.
        return;
    }
    if (!spawn_waves(s, t)) {                       //  2. minions, camps and champions that are due
        return;
    }
    spawn_due_camps(s, t);
    respawn_champions(s, t);
    const Rosters<RiftState> rosters = living_minions(s);
    select_targets(s, t, rosters);                  //  3. minions, towers and monsters choose targets
    choose_monster_targets(s, t);
    move_champions(s, t);                           //  4. champions walk, then minions and monsters
    move_minions(s, t, rosters);
    move_monsters(s, t);
    if (!run_attacks(s, t, damage)) {               //  5. windups end in hits and launches
        return;
    }
    run_monster_attacks(s, t, damage);
    fly_projectiles(s, t, damage);                  //  6. projectiles, then marked areas
    land_areas(s, t, damage);
    raise_shields(s, t, damage);                    //  7. all damage at once, and gold for minions and monsters
    apply_damage(s, t, damage);
    apply_damage_to_monsters(s, t, damage);
    execute_the_weak(s, t, damage);
    remove_dead_minions(s, t);                      //  8. deaths, structures that fall, kills
    fall_structures(s, t);
    kill_champions(s, t);
    champion_upkeep(s, t);                          //  9. levels, recall, regeneration, charges, buffs
    fighter_upkeep(s, t);
    mend_structures(s, t);
    s.tick += 1;
    if (s.tick % VISION_EVERY == 0) {               // 10. what each team sees from here on
        refresh_vision(s, t);
    }
}

}  // namespace lanesim
