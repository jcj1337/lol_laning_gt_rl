// Monsters: when camps appear, whom monsters attack, and what killing them gives.
//
// A camp stands idle until a champion damages one of its monsters. Then all of them attack the
// nearest champion. A monster that is drawn too far from its place, or finds no champion near it,
// walks home, takes no notice of anybody on the way, and heals (docs/v2/full_map.md section 5).
#include <cmath>
#include <limits>
#include <tuple>

#include "rift_world.hpp"

namespace lanesim {
namespace {

const MonsterValues& values_of(const RiftTuning& t, MonsterKind kind) { return t.rift.monster[static_cast<std::size_t>(kind)]; }
const MonsterStats& stats_of_monster(const RiftTuning& t, const Monster& m) { return t.monsters[static_cast<std::size_t>(m.kind)][m.level]; }

float leash_of(const RiftTuning& t, MonsterKind kind) {
    switch (kind) {
        case MonsterKind::Gromp:
            return static_cast<float>(t.rift.camps.gromp_leash);
        case MonsterKind::Dragon:
        case MonsterKind::Elder:
            return static_cast<float>(t.rift.dragon.leash);
        case MonsterKind::Grub:
            return static_cast<float>(t.rift.pit.grub_leash);
        case MonsterKind::Herald:
            return static_cast<float>(t.rift.pit.herald_leash);
        case MonsterKind::Baron:
            return static_cast<float>(t.rift.pit.baron_reach);
        default:
            return static_cast<float>(t.rift.camps.leash);
    }
}

// The level of monsters that appear now: the champions' average, rounded, and at least the kind's own least.
std::uint8_t level_now(const RiftState& s, std::int32_t least) {
    std::int32_t sum = 0;
    std::int32_t count = 0;
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
            if (s.fighters[team][i].present == 1) {
                sum += s.champions[team][i].level;
                count += 1;
            }
        }
    }
    const std::int32_t average = count == 0 ? 1 : (2 * sum + count) / (2 * count);
    return static_cast<std::uint8_t>(std::clamp(average, least, std::int32_t{CHAMPION_MAX_LEVEL}));
}

// The first and the second dragon each have an element of their own, the third another one, and
// every later dragon the third one's.
Element next_element(RiftState& s) {
    if (s.rift_element != Element::None) {
        return s.rift_element;
    }
    // A random order of the elements, of which the first three are used.
    std::array<Element, ELEMENTS> order{Element::Infernal, Element::Mountain, Element::Ocean, Element::Cloud, Element::Hextech};
    for (std::uint32_t i = 0; i < 3; ++i) {
        std::swap(order[i], order[i + draw(s.seed, Draw::Element, i) % (ELEMENTS - i)]);
    }
    const std::size_t which = std::min<std::uint32_t>(s.dragons_slain, 2);
    if (which == 2) {
        s.rift_element = order[2];
    }
    return order[which];
}

void put_monster(RiftState& s, const RiftTuning& t, std::size_t slot, MonsterKind kind) {
    const std::uint8_t level = level_now(s, values_of(t, kind).min_level);
    Monster& m = s.monsters[slot];
    m = Monster{};
    m.pos = t.homes[slot];
    m.serial = MONSTER_SERIALS * s.camps[camp_of_slot(slot)].appeared + static_cast<std::uint32_t>(slot);
    m.kind = kind;
    m.level = level;
    m.max_hp = stats_of_monster(t, m).max_hp;
    m.hp = m.max_hp;
    m.alive = 1;
}

std::uint32_t respawn_time(const RiftTuning& t, CampKind kind) {
    return subticks(kind == CampKind::Blue || kind == CampKind::Red ? t.rift.camps.buff_respawn_ms : t.rift.camps.respawn_ms);
}

// Sets when a camp comes back, and what the two teams know of it.
void schedule(RiftState& s, const RiftTuning& t, std::size_t camp, bool elder_is_next) {
    const std::uint32_t now = now_subticks(s);
    Camp& c = s.camps[camp];
    const CampKind kind = camp_kind(camp);
    if (kind == CampKind::Scuttler) {
        // Only one scuttler comes back, on a side that chance picks, and only when both are gone.
        const std::size_t other = TOP_SCUTTLER + BOT_SCUTTLER - camp;
        c.spawns_at = 0;
        s.scuttlers_slain += 1;
        if (!camp_is_alive(s, other) && s.camps[other].spawns_at == 0) {
            const std::size_t next = draw(s.seed, Draw::ScuttlerSide, s.scuttlers_slain) % 2 == 0 ? TOP_SCUTTLER : BOT_SCUTTLER;
            s.camps[next].spawns_at = now + subticks(t.rift.camps.scuttle_respawn_ms);
        }
    } else if (kind == CampKind::Dragon) {
        c.spawns_at = now + subticks(elder_is_next ? t.rift.dragon.elder_ms : t.rift.dragon.respawn_ms);
    } else if (kind == CampKind::Pit) {
        const PitValues& pit = t.rift.pit;
        if (s.pit_stage == PitStage::Grubs) {
            s.pit_stage = PitStage::Herald;
            c.spawns_at = std::max(now + SUBTICKS_PER_TICK, subticks(pit.herald_ms));
        } else if (s.pit_stage == PitStage::Herald) {
            s.pit_stage = PitStage::Baron;
            c.spawns_at = std::max(now + SUBTICKS_PER_TICK, subticks(pit.baron_ms));
        } else {
            c.spawns_at = now + subticks(pit.baron_respawn_ms);
        }
    } else {
        c.spawns_at = now + respawn_time(t, kind);
    }
}

bool has_soul(const RiftState& s) { return s.sides[0].soul != Element::None || s.sides[1].soul != Element::None; }

void pay_epic(RiftState& s, const RiftTuning& t, Team team, std::size_t killer, const Monster& m) {
    const std::uint32_t now = now_subticks(s);
    Side& side = s.sides[team];
    const auto for_the_living = [&s, team](auto&& give) {
        for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
            if (s.fighters[team][i].present == 1 && s.champions[team][i].alive == 1) {
                give(s.fighters[team][i]);
            }
        }
    };
    switch (m.kind) {
        case MonsterKind::Dragon:
            s.dragons_slain += 1;
            give_dragon(s, t, team, m.element);
            break;
        case MonsterKind::Elder:
            side.elders += 1;
            for_the_living([now, &t](Fighter& f) { f.elder_until = now + subticks(t.rift.dragon.elder_buff_ms); });
            break;
        case MonsterKind::Grub:
            side.grubs += 1;
            break;
        case MonsterKind::Herald:
            side.heralds += 1;
            s.fighters[team][killer].eye_until = now + subticks(t.rift.pit.eye_ms);
            break;
        case MonsterKind::Baron:
            side.barons += 1;
            for_the_living([now, &t](Fighter& f) { f.baron_until = now + subticks(t.rift.pit.baron_buff_ms); });
            break;
        default:
            break;
    }
}

void pay_for_monster(RiftState& s, const RiftTuning& t, Team team, std::size_t killer, const Monster& m, std::size_t camp) {
    const std::uint32_t now = now_subticks(s);
    const MonsterValues& values = values_of(t, m.kind);
    const MonsterStats& stats = stats_of_monster(t, m);
    give_gold(s, team, killer, stats.gold, GoldSource::Monsters);

    // Experience: a pool for the living allies near, in equal parts of an epic monster's, and by
    // the shares of minions for the others. What the whole team gets does not depend on place.
    const float range = is_epic(m.kind) ? 2000.0f : t.xp_range;
    std::array<bool, TEAM_SIZE> near{};
    std::int32_t count = 0;
    for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
        const Champion& c = s.champions[team][i];
        near[i] = c.alive == 1 && distance_squared(c.pos, m.pos) <= range * range;
        count += near[i] ? 1 : 0;
    }
    const RewardsValues& r = t.rift.rewards;
    const std::array<std::int32_t, TEAM_SIZE> shares{r.minion_xp_share_1, r.minion_xp_share_2, r.minion_xp_share_3, r.minion_xp_share_4, r.minion_xp_share_5};
    for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
        if (near[i]) {
            give_xp(s, team, i, is_epic(m.kind) ? stats.xp / count : share_of(stats.xp, shares[static_cast<std::size_t>(count - 1)]));
        }
        if (s.fighters[team][i].present == 1) {
            give_gold(s, team, i, values.team_gold, GoldSource::Monsters);
            give_xp(s, team, i, values.team_xp);
        }
    }

    Fighter& f = s.fighters[team][killer];
    f.ledger.monsters += 1;
    f.ledger.large_monsters += static_cast<std::uint32_t>(values.large);
    f.ledger.epic_monsters += is_epic(m.kind) ? 1U : 0U;
    if (role_of(s, t, team, killer).pet == 1 && values.large == 1) {
        give_xp(s, team, killer, t.rift.pet.large_xp + (f.ledger.large_monsters == 1 ? t.rift.pet.first_xp : 0));
    }
    if (role_of(s, t, team, killer).pet == 1 && values.large == 1 && s.champions[team][killer].alive == 1) {
        // Healing grows with what is missing: 1.25% of the full amount for each 1% of HP missing.
        const PetValues& pet = t.rift.pet;
        const std::int64_t full = std::min(pet.large_heal + pet.large_heal_per_level * m.level, pet.large_heal_max);
        const ChampionStats own = stats_of(s, t, team, killer);
        Champion& c = s.champions[team][killer];
        c.mana = std::min(c.mana + pet.large_mana + pet.large_mana_per_level * c.level, own.max_mana);
        const std::int64_t max_hp = own.max_hp;
        const std::int64_t missing = (max_hp - c.hp) * SHARE_SCALE / max_hp;
        heal(s, t, team, killer, full * std::min<std::int64_t>(missing * 5 / 4, SHARE_SCALE) / SHARE_SCALE);
    }
    // One that falls in this tick takes no buff, so its killer finds none.
    const bool stands = s.champions[team][killer].alive == 1 && s.champions[team][killer].hp > 0;
    if (m.kind == MonsterKind::Blue) {
        f.blue_until = stands ? now + subticks(t.rift.camps.buff_ms) : f.blue_until;
    } else if (m.kind == MonsterKind::Red) {
        f.red_until = stands ? now + subticks(t.rift.camps.buff_ms) : f.red_until;
    } else if (m.kind == MonsterKind::Scuttler) {
        Ward& shrine = s.wards[team][FIRST_SHRINE + (camp - TOP_SCUTTLER)];
        shrine = {.pos = t.camps[camp], .expires_at = now + subticks(t.rift.camps.shrine_ms), .alive = 1, .reserved = {}};
    }
    if (is_epic(m.kind)) {
        pay_epic(s, t, team, killer, m);
    }
}

// The champion whose hit takes the last of the monster's HP. Both teams may have hit it in this
// tick. Hits are ordered by when they began. When several began at the same moment, chance decides
// which came first, by numbers that depend on the monster alone: first the team, then the champion.
bool killer_of(const RiftState& s, const Damage<RiftState>& damage, std::size_t slot, std::int64_t hp, Team& team, std::size_t& champion) {
    struct Share {
        std::int64_t amount;
        std::uint32_t began;
        bool second_team;
    };
    std::array<Share, TEAMS * TEAM_SIZE> shares{};
    const std::uint32_t first_team = draw(s.seed, Draw::KillTie, s.monsters[slot].serial) % 2;
    const std::array<std::uint32_t, TEAM_SIZE> turns = turns_at(s, s.monsters[slot]);
    const auto sooner = [&shares, &turns](std::size_t a, std::size_t b) {
        return std::tuple(shares[a].began, shares[a].second_team, turns[a % TEAM_SIZE], a) < std::tuple(shares[b].began, shares[b].second_team, turns[b % TEAM_SIZE], b);
    };
    for (std::size_t h = 0; h < damage.hit_count; ++h) {
        const Hit& hit = damage.hits[h];
        if (hit.kind != RefKind::Monster || hit.slot != slot) {
            continue;
        }
        Share& share = shares[hit.team * TEAM_SIZE + hit.champion];
        share.began = share.amount == 0 ? hit.began : std::min(share.began, hit.began);
        share.amount += hit.amount;
        share.second_team = hit.team != first_team;
    }
    std::int64_t left = hp;
    for (std::size_t n = 0; n < shares.size(); ++n) {
        std::size_t next = shares.size();
        for (std::size_t i = 0; i < shares.size(); ++i) {
            if (shares[i].amount != 0 && (next == shares.size() || sooner(i, next))) {
                next = i;
            }
        }
        if (next == shares.size()) {
            return false;
        }
        left -= shares[next].amount;
        if (left <= 0) {
            team = static_cast<Team>(next / TEAM_SIZE);
            champion = next % TEAM_SIZE;
            return true;
        }
        shares[next].amount = 0;
    }
    return false;
}

// The nearest living champion that this monster can hit without leaving the area of its camp.
// Between two at the same distance, one of the team whose jungle it is.
std::uint8_t nearest_champion(const RiftState& s, const RiftTuning& t, const Monster& m, std::size_t slot, Vec2 home) {
    constexpr std::uint8_t NONE = 255;
    const MonsterValues& values = values_of(t, m.kind);
    const float reach = leash_of(t, m.kind) + static_cast<float>(values.attack_range + values.radius) + t.champion_radius;
    std::uint8_t best = NONE;
    float best_d2 = std::numeric_limits<float>::infinity();
    const std::size_t camp = camp_of_slot(slot);
    const std::size_t first = camp >= JUNGLE_CAMPS && camp < 2 * JUNGLE_CAMPS ? TEAM_SIZE : 0;
    for (std::size_t k = 0; k < TEAMS * TEAM_SIZE; ++k) {
        const std::size_t n = (first + k) % (TEAMS * TEAM_SIZE);
        const Champion& c = s.champions[n / TEAM_SIZE][n % TEAM_SIZE];
        const float d2 = distance_squared(c.pos, m.pos);
        if (c.alive == 1 && d2 < best_d2 && distance_squared(c.pos, home) <= reach * reach) {
            best = static_cast<std::uint8_t>(n);
            best_d2 = d2;
        }
    }
    return best;
}

void go_home(Monster& m) {
    m.mood = Mood::Leaving;
    m.target = 0;
    m.windup_ends_at = 0;
}

}  // namespace

void give_dragon(RiftState& s, const RiftTuning& t, Team team, Element element) {
    Side& side = s.sides[team];
    side.dragons[static_cast<std::size_t>(element)] += 1;
    std::int32_t slain = 0;
    for (const std::uint8_t count : side.dragons) {
        slain += count;
    }
    if (slain >= t.rift.dragon.to_soul && side.soul == Element::None) {
        side.soul = s.rift_element == Element::None ? element : s.rift_element;
        for (Fighter& f : s.fighters[team]) {
            // The mountain's shield needs a while without a fight, and the time before the soul counts.
            f.soul_ready_at = side.soul == Element::Mountain && f.combat_at != 0 ? f.combat_at + subticks(t.rift.dragon.soul_mountain_ms) : 0;
        }
    }
}

bool camp_is_alive(const RiftState& s, std::size_t camp) {
    for (std::size_t slot = CAMP_SLOTS[camp]; slot < CAMP_SLOTS[camp + 1]; ++slot) {
        if (s.monsters[slot].alive == 1) {
            return true;
        }
    }
    return false;
}

const Monster* find_monster(const RiftState& s, EntityRef ref) {
    if (ref.kind != RefKind::Monster) {
        return nullptr;
    }
    const Monster& m = s.monsters[ref.slot];
    return m.alive == 1 && m.serial == ref.serial ? &m : nullptr;
}

TargetSpot locate_monster(const RiftState& s, const RiftTuning& t, EntityRef ref) {
    const Monster* m = find_monster(s, ref);
    if (m == nullptr) {
        return {false, {}, 0.0f};
    }
    return {true, m->pos, static_cast<float>(values_of(t, m->kind).radius)};
}

void hit_monster(RiftState& s, Damage<RiftState>& damage, Team team, std::uint8_t champion, std::size_t slot, std::uint32_t began, std::int32_t amount) {
    damage.monsters[slot] += amount;
    note_hit(damage, {.began = began, .amount = amount, .kind = RefKind::Monster, .team = team, .slot = static_cast<std::uint8_t>(slot), .champion = champion});
    record_damage(s, team, champion, RefKind::Monster, std::min(amount, s.monsters[slot].hp));
}

// What a champion's hit of `raw` takes from a monster after its armor or magic resistance.
static std::int32_t against_monster(const RiftState& s, const RiftTuning& t, Team team, std::size_t champion, const Monster& m, std::int32_t raw, bool physical) {
    const MonsterStats& stats = stats_of_monster(t, m);
    std::int32_t amount = after_resistance(raw, physical ? stats.armor : stats.magic_resist);
    amount = share_of(amount, role_of(s, t, team, champion).monster_share);
    if (m.kind == MonsterKind::Dragon || m.kind == MonsterKind::Elder) {
        std::int32_t slain = 0;
        for (const std::uint8_t count : s.sides[team].dragons) {
            slain += count;
        }
        amount = share_of(amount, SHARE_SCALE - std::min(slain * t.rift.dragon.slayer_share, t.rift.dragon.slayer_max));
    }
    return amount;
}

void land_attack_on_monster(RiftState& s, const RiftTuning& t, Team team, const Projectile& p, Damage<RiftState>& damage) {
    const Monster* m = find_monster(s, p.target);
    if (m == nullptr) {
        return;
    }
    std::int32_t amount = against_monster(s, t, team, p.champion, *m, p.attack_damage, true);
    const Champion& c = s.champions[team][p.champion];
    if (role_of(s, t, team, p.champion).pet == 1) {
        // The pet works every second while its champion fights monsters, on each of those that attack
        // the champion. Here each attack brings what the pet does in the time from one to the next.
        const PetValues& pet = t.rift.pet;
        const std::int64_t gained = c.level - 1;
        const std::int64_t time = stats_of(s, t, team, p.champion).attack_period;
        const std::int64_t second = subticks(1000);
        const auto bite = static_cast<std::int32_t>((pet.damage + gained * pet.damage_per_level) * time / second);
        amount += bite;
        const auto reach = static_cast<float>(pet.reach);
        for (std::size_t slot = 0; slot < MONSTER_SLOTS; ++slot) {
            const Monster& other = s.monsters[slot];
            if (slot != p.target.slot && other.alive == 1 && other.mood == Mood::Fighting && other.target == team * TEAM_SIZE + p.champion &&
                distance_squared(other.pos, c.pos) <= reach * reach) {
                hit_monster(s, damage, team, p.champion, slot, p.began_at, bite);
            }
        }
        if (c.alive == 1) {
            heal(s, t, team, p.champion, (pet.heal + gained * pet.heal_per_level) * time / second);
        }
    }
    hit_monster(s, damage, team, p.champion, p.target.slot, p.began_at, amount);
}

void land_area_on_monsters(RiftState& s, const RiftTuning& t, Team team, std::uint8_t caster, const Area& area, Damage<RiftState>& damage) {
    for (std::size_t slot = 0; slot < MONSTER_SLOTS; ++slot) {
        const Monster& m = s.monsters[slot];
        const float reach = t.orb_radius + static_cast<float>(values_of(t, m.kind).radius);
        if (m.alive == 1 && distance_squared(m.pos, area.pos) <= reach * reach) {
            hit_monster(s, damage, team, caster, slot, area.cast_at, against_monster(s, t, team, caster, m, area.damage, false));
        }
    }
}

void spawn_camp(RiftState& s, const RiftTuning& t, std::size_t camp) {
    const std::size_t first = CAMP_SLOTS[camp];
    s.camps[camp].appeared += 1;
    switch (camp_kind(camp)) {
        case CampKind::Blue:
            put_monster(s, t, first, MonsterKind::Blue);
            break;
        case CampKind::Gromp:
            put_monster(s, t, first, MonsterKind::Gromp);
            break;
        case CampKind::Wolves:
            put_monster(s, t, first, MonsterKind::GreaterWolf);
            put_monster(s, t, first + 1, MonsterKind::Wolf);
            put_monster(s, t, first + 2, MonsterKind::Wolf);
            break;
        case CampKind::Raptors:
            put_monster(s, t, first, MonsterKind::CrimsonRaptor);
            for (std::size_t slot = first + 1; slot < CAMP_SLOTS[camp + 1]; ++slot) {
                put_monster(s, t, slot, MonsterKind::Raptor);
            }
            break;
        case CampKind::Red:
            put_monster(s, t, first, MonsterKind::Red);
            break;
        case CampKind::Krugs:
            put_monster(s, t, first, MonsterKind::AncientKrug);
            put_monster(s, t, first + 1, MonsterKind::Krug);
            break;
        case CampKind::Scuttler:
            put_monster(s, t, first, MonsterKind::Scuttler);
            break;
        case CampKind::Dragon:
            if (has_soul(s)) {
                put_monster(s, t, first, MonsterKind::Elder);
            } else {
                put_monster(s, t, first, MonsterKind::Dragon);
                s.monsters[first].element = next_element(s);
            }
            break;
        case CampKind::Pit:
            if (s.pit_stage == PitStage::Grubs) {
                for (std::size_t slot = first; slot < CAMP_SLOTS[camp + 1]; ++slot) {
                    put_monster(s, t, slot, MonsterKind::Grub);
                }
            } else {
                put_monster(s, t, first, s.pit_stage == PitStage::Herald ? MonsterKind::Herald : MonsterKind::Baron);
                s.monsters[first].pos = t.camps[camp];
            }
            break;
    }
    s.camps[camp].spawns_at = 0;
}

void clear_camp(RiftState& s, const RiftTuning& t, std::size_t camp) {
    for (std::size_t slot = CAMP_SLOTS[camp]; slot < CAMP_SLOTS[camp + 1]; ++slot) {
        s.monsters[slot] = Monster{};
    }
    schedule(s, t, camp, has_soul(s));
    if (camp >= DRAGON_CAMP) {
        s.camps[camp].believed_alive = {0, 0};
        s.camps[camp].known_spawn_at = {s.camps[camp].spawns_at, s.camps[camp].spawns_at};
    }
}

void spawn_due_camps(RiftState& s, const RiftTuning& t) {
    const std::uint32_t now = now_subticks(s);
    // Grubs and the Herald leave when it is time for what comes after them, unless they are fighting.
    const std::size_t first = CAMP_SLOTS[PIT_CAMP];
    const std::uint32_t leave_at = subticks(s.pit_stage == PitStage::Grubs ? t.rift.pit.grubs_leave_ms : t.rift.pit.herald_leave_ms);
    if (t.rift.game.objectives == 1 && s.pit_stage != PitStage::Baron && now >= leave_at) {
        bool fighting = false;
        for (std::size_t slot = first; slot < CAMP_SLOTS[PIT_CAMP + 1]; ++slot) {
            fighting = fighting || (s.monsters[slot].alive == 1 && s.monsters[slot].mood == Mood::Fighting);
        }
        if (!fighting) {
            clear_camp(s, t, PIT_CAMP);
        }
    }
    for (std::size_t camp = 0; camp < CAMPS; ++camp) {
        if (s.camps[camp].spawns_at != 0 && s.camps[camp].spawns_at <= now) {
            spawn_camp(s, t, camp);
        }
    }
}

void choose_monster_targets(RiftState& s, const RiftTuning& t) {
    for (std::size_t slot = 0; slot < MONSTER_SLOTS; ++slot) {
        Monster& m = s.monsters[slot];
        if (m.alive == 0 || m.mood != Mood::Fighting || m.windup_ends_at != 0) {
            continue;
        }
        const Vec2 home = m.kind == MonsterKind::Baron || m.kind == MonsterKind::Herald ? t.camps[PIT_CAMP] : t.homes[slot];
        const float leash = leash_of(t, m.kind);
        const std::uint8_t target = nearest_champion(s, t, m, slot, home);
        if (target == 255 || distance_squared(m.pos, home) > leash * leash) {
            go_home(m);
        } else {
            m.target = target;
        }
    }
}

void move_monsters(RiftState& s, const RiftTuning& t) {
    for (std::size_t slot = 0; slot < MONSTER_SLOTS; ++slot) {
        Monster& m = s.monsters[slot];
        if (m.alive == 0 || m.windup_ends_at != 0 || m.mood == Mood::Idle) {
            continue;
        }
        const MonsterValues& values = values_of(t, m.kind);
        const float step = per_tick(values.move_speed);
        Vec2 goal = m.kind == MonsterKind::Baron || m.kind == MonsterKind::Herald ? t.camps[PIT_CAMP] : t.homes[slot];
        float stop = 0.0f;
        float speed = step;
        if (m.mood == Mood::Fighting) {
            goal = s.champions[m.target / TEAM_SIZE][m.target % TEAM_SIZE].pos;
            stop = static_cast<float>(values.attack_range + values.radius) + t.champion_radius - 1.0f;
        } else {
            speed = step * static_cast<float>(t.rift.camps.return_speed_share) / static_cast<float>(SHARE_SCALE);
        }
        const float left = std::sqrt(distance_squared(m.pos, goal));
        if (left > stop && speed > 0.0f) {
            const Vec2 next = follow_way(*t.map, m.way, m.on_way, m.pos, goal);
            const float dx = next.x - m.pos.x;
            const float dy = next.y - m.pos.y;
            const float distance = std::sqrt(dx * dx + dy * dy);
            const float move = std::min({speed, distance, left - stop});
            if (move < distance) {
                m.pos = t.map->slide(m.pos, {m.pos.x + dx / distance * move, m.pos.y + dy / distance * move});
            } else {
                m.pos = next;
            }
        }
        if (m.mood == Mood::Leaving && m.pos.x == goal.x && m.pos.y == goal.y) {
            m.mood = Mood::Idle;
            m.way = Way{};
            m.on_way = 0;
        }
    }
}

void run_monster_attacks(RiftState& s, const RiftTuning& t, Damage<RiftState>& damage) {
    const std::uint32_t now = now_subticks(s);
    for (Monster& m : s.monsters) {
        if (m.alive == 0) {
            continue;
        }
        const MonsterValues& values = values_of(t, m.kind);
        if (m.mood != Mood::Fighting) {
            if (m.hp < m.max_hp) {
                m.heal_carry += static_cast<std::uint32_t>(share_of(m.max_hp, t.rift.camps.reset_heal_per_s));
                m.hp = std::min(m.hp + static_cast<std::int32_t>(m.heal_carry / TICKS_PER_SECOND), m.max_hp);
                m.heal_carry %= TICKS_PER_SECOND;
            }
            continue;
        }
        if (values.ad == 0) {
            continue;  // the scuttler
        }
        const Team team = static_cast<Team>(m.target / TEAM_SIZE);
        const std::size_t i = m.target % TEAM_SIZE;
        const Champion& c = s.champions[team][i];
        const float reach = static_cast<float>(values.attack_range + values.radius) + t.champion_radius;
        if (m.windup_ends_at != 0) {
            if (m.windup_ends_at > now) {
                continue;
            }
            m.windup_ends_at = 0;
            // The hit lands unless the champion got well away during the windup.
            constexpr float SLACK = 150.0f;
            if (c.alive == 1 && distance_squared(c.pos, m.pos) <= (reach + SLACK) * (reach + SLACK)) {
                const std::int32_t raw = stats_of_monster(t, m).attack_damage + share_of(c.hp, values.on_hit_share);
                std::int32_t amount = after_resistance(raw, defences_of(s, t, team, i).armor);
                if (role_of(s, t, team, i).pet == 1 && !is_epic(m.kind)) {
                    amount = share_of(amount, t.rift.pet.damage_taken_share);
                }
                damage.champions[team][i] += amount;
            }
        } else if (m.attack_ready_at <= now && c.alive == 1 && distance_squared(c.pos, m.pos) <= reach * reach) {
            const std::uint32_t start = attack_start(m.attack_ready_at, now);
            m.windup_ends_at = start + subticks(values.attack_windup_ms);
            m.attack_ready_at = start + subticks(values.attack_period_ms);
        }
    }
}

void apply_damage_to_monsters(RiftState& s, const RiftTuning& t, const Damage<RiftState>& damage) {
    for (std::size_t camp = 0; camp < CAMPS; ++camp) {
        bool hit = false;
        std::uint8_t seen_by = 0;
        for (std::size_t slot = CAMP_SLOTS[camp]; slot < CAMP_SLOTS[camp + 1]; ++slot) {
            Monster& m = s.monsters[slot];
            if (m.alive == 0 || damage.monsters[slot] == 0) {
                continue;
            }
            hit = true;
            if (damage.monsters[slot] < m.hp) {
                m.hp -= static_cast<std::int32_t>(damage.monsters[slot]);
                continue;
            }
            const Monster dead = m;
            Team team = 0;
            std::size_t champion = 0;
            const bool known = killer_of(s, damage, slot, dead.hp, team, champion);
            m = Monster{};
            seen_by = static_cast<std::uint8_t>(seen_by | dead.seen_by);
            if (known) {
                seen_by = static_cast<std::uint8_t>(seen_by | (1U << team));
                pay_for_monster(s, t, team, champion, dead, camp);
            }
        }
        if (!hit) {
            continue;
        }
        if (!camp_is_alive(s, camp)) {
            schedule(s, t, camp, has_soul(s));
            // Everybody learns of an epic monster's death. Of another camp's, only who saw it.
            Camp& c = s.camps[camp];
            for (std::size_t team = 0; team < TEAMS; ++team) {
                if (camp >= DRAGON_CAMP || has_bit(seen_by, team)) {
                    c.believed_alive[team] = 0;
                    // Nobody knows on which side of the river the next scuttler will be.
                    c.known_spawn_at[team] = camp_kind(camp) == CampKind::Scuttler ? 0 : c.spawns_at;
                }
            }
            continue;
        }
        for (std::size_t slot = CAMP_SLOTS[camp]; slot < CAMP_SLOTS[camp + 1]; ++slot) {
            if (s.monsters[slot].alive == 1 && s.monsters[slot].mood == Mood::Idle) {
                s.monsters[slot].mood = Mood::Fighting;
            }
        }
    }
}

}  // namespace lanesim
