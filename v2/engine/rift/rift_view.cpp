#include "rift_view.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace lanesim {
namespace {

constexpr std::array<std::uint8_t, 2> ZERO_2{};
constexpr std::array<std::uint8_t, 3> ZERO_3{};

std::int32_t clipped(std::int64_t v) { return static_cast<std::int32_t>(std::min<std::int64_t>(v, std::numeric_limits<std::int32_t>::max())); }

std::int64_t total_gold(const RiftState& s, const RiftTuning& t, std::size_t team, std::size_t i) {
    return given_gold(t.values, now_subticks(s)) + s.champions[team][i].gold;
}

StructureKind structure_kind(std::size_t slot) {
    return slot < LANE_TOWERS       ? static_cast<StructureKind>(slot % 3)
           : slot < FIRST_INHIBITOR ? StructureKind::NexusTower
           : slot < NEXUS           ? StructureKind::Inhibitor
                                    : StructureKind::Nexus;
}

std::uint8_t structure_lane(std::size_t slot) {
    return static_cast<std::uint8_t>(slot < LANE_TOWERS ? slot / 3 : slot >= FIRST_INHIBITOR && slot < NEXUS ? slot - FIRST_INHIBITOR : NO_LANE);
}

}  // namespace

std::size_t collect_champions(const RiftState& s, const RiftTuning& t, RiftChampionViews& out) {
    std::size_t count = 0;
    for (std::size_t side = 0; side < TEAMS; ++side) {
        const Team team = static_cast<Team>(side);
        for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
            const Champion& c = s.champions[team][i];
            const Fighter& f = s.fighters[team][i];
            const Ledger& ledger = f.ledger;
            const ChampionStats stats = stats_of(s, t, team, i);
            const bool on_way = f.on_way == 1;
            RiftChampionView& view = out[count];
            view = {.x = c.pos.x,
                    .y = c.pos.y,
                    .destination_x = c.destination.x,
                    .destination_y = c.destination.y,
                    .corner_x = on_way ? f.way.corner.x : 0.0f,
                    .corner_y = on_way ? f.way.corner.y : 0.0f,
                    .hp = c.hp,
                    .max_hp = stats.max_hp,
                    .mana = c.mana,
                    .max_mana = stats.max_mana,
                    .attack_damage = stats.attack_damage,
                    .armor = stats.armor,
                    .magic_resist = stats.magic_resist,
                    .ability_power = stats.ability_power,
                    .orb_damage = stats.orb_damage,
                    .move_speed = stats.move_speed,
                    .attack_range = role_of(s, t, team, i).attack_range,
                    .total_gold = clipped(total_gold(s, t, team, i)),
                    .spendable_gold = clipped(spendable_gold(s, t.values, team, i)),
                    .xp = c.xp,
                    .xp_for_next = stats.xp_for_next,
                    .kills = c.kills,
                    .deaths = ledger.deaths,
                    .assists = ledger.assists,
                    .creep_score = c.creep_score,
                    .target_serial = c.target.serial,
                    .attack_ready_at = c.attack_ready_at,
                    .windup_began_at = c.windup_began_at,
                    .windup_ends_at = c.windup_ends_at,
                    .respawn_at = c.respawn_at,
                    .recall_ends_at = c.recall_ends_at,
                    .orb_ready_at = c.orb_ready_at,
                    .smite_ready_at = f.smite_ready_at,
                    .ward_ready_at = f.ward_ready_at,
                    .soul_ready_at = f.soul_ready_at,
                    .blue_until = f.blue_until,
                    .red_until = f.red_until,
                    .baron_until = f.baron_until,
                    .elder_until = f.elder_until,
                    .eye_until = f.eye_until,
                    .revealed_until = f.revealed_until,
                    .homeguard_from = f.homeguard_from,
                    .gold_from = ledger.gold,
                    .damage_to = {},
                    .damage_taken = clipped(ledger.damage_taken),
                    .healed = clipped(ledger.healed),
                    .monsters = ledger.monsters,
                    .large_monsters = ledger.large_monsters,
                    .epic_monsters = ledger.epic_monsters,
                    .wards_placed = ledger.wards,
                    .structures = ledger.structures,
                    .goods = goods_of(s, team, i),
                    .team = team,
                    .slot = static_cast<std::uint8_t>(i),
                    .role = static_cast<std::uint8_t>(f.role),
                    .present = f.present,
                    .alive = c.alive,
                    .level = c.level,
                    .order = static_cast<std::uint8_t>(c.order),
                    .action = static_cast<std::uint8_t>(c.action),
                    .target_kind = static_cast<std::uint8_t>(c.target.kind),
                    .target_slot = c.target.slot,
                    .orb_rank = stats.orb_rank,
                    .smites = f.smites,
                    .wards = f.wards,
                    .on_way = f.on_way,
                    .seen_by = f.seen_by,
                    .reserved = 0};
            for (std::size_t to = 0; to < DAMAGE_TARGETS; ++to) {
                view.damage_to[to] = clipped(ledger.damage[to]);
            }
            count += 1;
        }
    }
    return count;
}

std::size_t collect_minions(const RiftState& s, const RiftTuning& t, RiftMinionViews& out) {
    std::size_t count = 0;
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (const Minion& m : s.minions[team]) {
            if (m.alive == 1) {
                out[count] = {.x = m.pos.x,
                              .y = m.pos.y,
                              .serial = m.serial,
                              .hp = m.hp,
                              .max_hp = t.stats[static_cast<std::size_t>(m.kind)][m.upgrades].max_hp,
                              .target_serial = m.target.serial,
                              .windup_ends_at = m.windup_ends_at,
                              .team = static_cast<std::uint8_t>(team),
                              .kind = static_cast<std::uint8_t>(m.kind),
                              .lane = m.lane,
                              .action = static_cast<std::uint8_t>(m.action),
                              .target_kind = static_cast<std::uint8_t>(m.target.kind),
                              .target_slot = m.target.slot,
                              .strengthened = static_cast<std::uint8_t>(is_strengthened(m) ? 1 : 0),
                              .seen_by = static_cast<std::uint8_t>(m.marks & 3)};
                count += 1;
            }
        }
    }
    return count;
}

std::size_t collect_structures(const RiftState& s, const RiftTuning& t, RiftStructureViews& out) {
    std::size_t count = 0;
    for (std::size_t side = 0; side < TEAMS; ++side) {
        const Team team = static_cast<Team>(side);
        for (std::size_t slot = 0; slot < STRUCTURES; ++slot) {
            const Tower& tower = s.towers[team][slot];
            const Vec2 pos = tower_position(t, team, slot);
            const bool inhibitor = slot >= FIRST_INHIBITOR && slot < NEXUS;
            out[count] = {.x = pos.x,
                          .y = pos.y,
                          .radius = tower_radius(t, slot),
                          .hp = tower.hp,
                          .max_hp = structure_max_hp(t, slot),
                          .target_serial = tower.target.serial,
                          .windup_ends_at = tower.windup_ends_at,
                          .back_at = inhibitor ? s.sides[team].inhibitor_back_at[slot - FIRST_INHIBITOR] : 0,
                          .team = team,
                          .slot = static_cast<std::uint8_t>(slot),
                          .kind = static_cast<std::uint8_t>(structure_kind(slot)),
                          .lane = structure_lane(slot),
                          .alive = tower.alive,
                          .exposed = static_cast<std::uint8_t>(tower_is_exposed(s, team, slot) ? 1 : 0),
                          .plates_lost = slot < LANE_TOWERS ? s.sides[team].plates[slot] : std::uint8_t{0},
                          .target_kind = static_cast<std::uint8_t>(tower.target.kind),
                          .target_slot = tower.target.slot,
                          .ramp = tower.ramp,
                          .reserved = ZERO_2};
            count += 1;
        }
    }
    return count;
}

std::size_t collect_monsters(const RiftState& s, const RiftTuning& t, RiftMonsterViews& out) {
    std::size_t count = 0;
    for (std::size_t slot = 0; slot < MONSTER_SLOTS; ++slot) {
        const Monster& m = s.monsters[slot];
        if (m.alive == 1) {
            const MonsterValues& values = t.rift.monster[static_cast<std::size_t>(m.kind)];
            const bool fights = m.mood == Mood::Fighting;
            out[count] = {.x = m.pos.x,
                          .y = m.pos.y,
                          .radius = static_cast<float>(values.radius),
                          .serial = m.serial,
                          .hp = m.hp,
                          .max_hp = m.max_hp,
                          .kind = static_cast<std::uint8_t>(m.kind),
                          .level = m.level,
                          .mood = static_cast<std::uint8_t>(m.mood),
                          .element = static_cast<std::uint8_t>(m.element),
                          .target_team = fights ? static_cast<std::uint8_t>(m.target / TEAM_SIZE) : NO_CHAMPION,
                          .target_champion = fights ? static_cast<std::uint8_t>(m.target % TEAM_SIZE) : NO_CHAMPION,
                          .camp = static_cast<std::uint8_t>(camp_of_slot(slot)),
                          .large = static_cast<std::uint8_t>(values.large),
                          .seen_by = m.seen_by,
                          .reserved = ZERO_3};
            count += 1;
        }
    }
    return count;
}

std::size_t collect_camps(const RiftState& s, const RiftTuning& t, RiftCampViews& out) {
    for (std::size_t camp = 0; camp < CAMPS; ++camp) {
        const Camp& c = s.camps[camp];
        std::uint8_t living = 0;
        for (std::size_t slot = CAMP_SLOTS[camp]; slot < CAMP_SLOTS[camp + 1]; ++slot) {
            living = static_cast<std::uint8_t>(living + s.monsters[slot].alive);
        }
        out[camp] = {.x = t.camps[camp].x,
                     .y = t.camps[camp].y,
                     .spawns_at = c.spawns_at,
                     .known_spawn_at = c.known_spawn_at,
                     .believed_alive = c.believed_alive,
                     .appeared = c.appeared,
                     .camp = static_cast<std::uint8_t>(camp),
                     .kind = static_cast<std::uint8_t>(camp_kind(camp)),
                     .side = static_cast<std::uint8_t>(std::min(camp / JUNGLE_CAMPS, TEAMS)),
                     .living = living};
    }
    return CAMPS;
}

std::size_t collect_wards(const RiftState& s, const RiftTuning& t, RiftWardViews& out) {
    std::size_t count = 0;
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (std::size_t slot = 0; slot < WARD_SLOTS; ++slot) {
            const Ward& w = s.wards[team][slot];
            if (w.alive == 1) {
                const bool shrine = slot >= FIRST_SHRINE;
                out[count] = {.x = w.pos.x,
                              .y = w.pos.y,
                              .radius = static_cast<float>(shrine ? t.rift.camps.shrine_radius : t.rift.vision.ward),
                              .expires_at = w.expires_at,
                              .team = static_cast<std::uint8_t>(team),
                              .champion = shrine ? NO_CHAMPION : static_cast<std::uint8_t>(slot / WARDS_PER_CHAMPION),
                              .reserved = ZERO_2};
                count += 1;
            }
        }
    }
    return count;
}

std::size_t collect_projectiles(const RiftState& s, RiftProjectileViews& out) {
    std::size_t count = 0;
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (const Projectile& p : s.projectiles[team]) {
            if (p.alive == 1) {
                out[count] = {.x = p.pos.x,
                              .y = p.pos.y,
                              .target_serial = p.target.serial,
                              .team = static_cast<std::uint8_t>(team),
                              .source = static_cast<std::uint8_t>(p.source),
                              .target_kind = static_cast<std::uint8_t>(p.target.kind),
                              .target_slot = p.target.slot};
                count += 1;
            }
        }
    }
    return count;
}

std::size_t collect_areas(const RiftState& s, const RiftTuning& t, RiftAreaViews& out) {
    std::size_t count = 0;
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
            const Area& area = s.areas[team][i];
            if (area.alive == 1) {
                out[count] = {.x = area.pos.x,
                              .y = area.pos.y,
                              .radius = t.orb_radius,
                              .lands_at = area.lands_at,
                              .damage = area.damage,
                              .team = static_cast<std::uint8_t>(team),
                              .champion = static_cast<std::uint8_t>(i),
                              .reserved = ZERO_2};
                count += 1;
            }
        }
    }
    return count;
}

std::size_t collect_sightings(const RiftState& s, RiftSightingViews& out) {
    std::size_t count = 0;
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
            const Sighting& seen = s.sides[team].enemies[i];
            if (seen.at != 0) {
                out[count] = {.x = seen.pos.x,
                              .y = seen.pos.y,
                              .at = seen.at,
                              .team = static_cast<std::uint8_t>(team),
                              .champion = static_cast<std::uint8_t>(i),
                              .reserved = ZERO_2};
                count += 1;
            }
        }
    }
    return count;
}

RiftGameView game_view(const RiftState& s, const RiftTuning& t) {
    RiftGameView view{.tick = s.tick,
                      .waves_started = s.spawner.waves_started,
                      .next_wave_due = s.spawner.next_wave_due,
                      .dragons_slain = s.dragons_slain,
                      .winner = s.winner,
                      .failure = static_cast<std::uint8_t>(s.failure),
                      .rift_element = static_cast<std::uint8_t>(s.rift_element),
                      .pit_stage = static_cast<std::uint8_t>(s.pit_stage),
                      .sides = {}};
    for (std::size_t team = 0; team < TEAMS; ++team) {
        const Side& side = s.sides[team];
        std::int64_t gold = 0;
        for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
            gold += s.fighters[team][i].present == 1 ? total_gold(s, t, team, i) : 0;
        }
        view.sides[team] = {.total_gold = clipped(gold),
                            .kills = side.kills,
                            .dragons = side.dragons,
                            .soul = static_cast<std::uint8_t>(side.soul),
                            .grubs = side.grubs,
                            .heralds = side.heralds,
                            .barons = side.barons,
                            .elders = side.elders,
                            .towers_taken = side.towers_taken};
    }
    return view;
}

// ------------------------------------------------------------------------------------------- sight
namespace {

struct Eye {
    Vec2 pos;
    float radius;
    std::uint8_t brush;  // the patch it stands in, 0 for none
};

bool eye_sees(const RiftTuning& t, const Eye& eye, Vec2 p, std::uint8_t brush) {
    return distance_squared(eye.pos, p) <= eye.radius * eye.radius && (brush == 0 || brush == eye.brush) && t.map->can_see_past_walls(eye.pos, p);
}

// Calls `look` with everything of a team that sees champions: champions, wards, structures, minions.
template <typename Look>
void for_each_eye(const RiftState& s, const RiftTuning& t, Team team, Look look) {
    const VisionValues& v = t.rift.vision;
    for (const Champion& c : s.champions[team]) {
        if (c.alive == 1) {
            look(Eye{.pos = c.pos, .radius = static_cast<float>(v.champion), .brush = t.map->brush_at(c.pos)});
        }
    }
    for (std::size_t slot = 0; slot < WARD_SLOTS; ++slot) {
        const Ward& w = s.wards[team][slot];
        if (w.alive == 1) {
            const std::int32_t radius = slot >= FIRST_SHRINE ? t.rift.camps.shrine_radius : v.ward;
            look(Eye{.pos = w.pos, .radius = static_cast<float>(radius), .brush = t.map->brush_at(w.pos)});
        }
    }
    for (std::size_t slot = 0; slot < STRUCTURES; ++slot) {
        if (s.towers[team][slot].alive == 1) {
            look(Eye{.pos = tower_position(t, team, slot), .radius = static_cast<float>(v.structure), .brush = 0});
        }
    }
    for (const Minion& m : s.minions[team]) {
        if (m.alive == 1) {
            look(Eye{.pos = m.pos, .radius = static_cast<float>(v.minion), .brush = t.map->brush_at(m.pos)});
        }
    }
}

}  // namespace

bool sees_point(const RiftState& s, const RiftTuning& t, Team team, Vec2 p) {
    if (t.rift.game.fog == 0) {
        return true;
    }
    const std::uint8_t brush = t.map->brush_at(p);
    bool seen = false;
    for_each_eye(s, t, team, [&](const Eye& eye) { seen = seen || eye_sees(t, eye, p, brush); });
    return seen;
}

void collect_sight(const RiftState& s, const RiftTuning& t, Team team, SightGrid& out) {
    out.fill(t.rift.game.fog == 0 ? 1 : 0);
    if (t.rift.game.fog == 0) {
        return;
    }
    static constexpr int MIDDLE = SIGHT_SIDE / 2;
    const auto lowest = [](float v) { return std::max(static_cast<int>(std::ceil(v / SIGHT_CELL)), -MIDDLE); };
    const auto highest = [](float v) { return std::min(static_cast<int>(std::floor(v / SIGHT_CELL)), MIDDLE); };
    for_each_eye(s, t, team, [&](const Eye& eye) {
        for (int row = lowest(eye.pos.y - eye.radius); row <= highest(eye.pos.y + eye.radius); ++row) {
            for (int col = lowest(eye.pos.x - eye.radius); col <= highest(eye.pos.x + eye.radius); ++col) {
                std::uint8_t& seen = out[static_cast<std::size_t>(row + MIDDLE) * static_cast<std::size_t>(SIGHT_SIDE) + static_cast<std::size_t>(col + MIDDLE)];
                const Vec2 p{static_cast<float>(col) * SIGHT_CELL, static_cast<float>(row) * SIGHT_CELL};
                if (seen == 0 && eye_sees(t, eye, p, t.map->brush_at(p))) {
                    seen = 1;
                }
            }
        }
    });
}

// ------------------------------------------------------------------------------------------ events
namespace {

RiftEvent event_at(const RiftState& s, RiftEventKind kind, std::size_t team, std::size_t subject, Vec2 pos) {
    return {.tick = s.tick,
            .x = pos.x,
            .y = pos.y,
            .kind = static_cast<std::uint8_t>(kind),
            .team = static_cast<std::uint8_t>(team),
            .subject = static_cast<std::uint8_t>(subject),
            .actor = NO_CHAMPION,
            .element = 0,
            .reserved = ZERO_3};
}

void append_kills(const RiftState& before, const RiftState& after, std::vector<RiftEvent>& out) {
    for (std::size_t team = 0; team < TEAMS; ++team) {
        const std::size_t enemy = 1 - team;
        std::array<std::uint32_t, TEAM_SIZE> kills{};
        for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
            kills[i] = after.champions[enemy][i].kills - before.champions[enemy][i].kills;
        }
        for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
            if (after.fighters[team][i].ledger.deaths == before.fighters[team][i].ledger.deaths) {
                continue;
            }
            RiftEvent event = event_at(after, RiftEventKind::ChampionKill, enemy, i, before.champions[team][i].pos);
            const auto killer = std::find_if(kills.begin(), kills.end(), [](std::uint32_t n) { return n > 0; });
            if (killer != kills.end()) {
                *killer -= 1;
                event.actor = static_cast<std::uint8_t>(killer - kills.begin());
            }
            out.push_back(event);
        }
    }
}

void append_monsters(const RiftState& before, const RiftState& after, const RiftTuning& t, std::vector<RiftEvent>& out) {
    for (std::size_t team = 0; team < TEAMS; ++team) {
        const Side& was = before.sides[team];
        const Side& is = after.sides[team];
        const auto slain = [&](MonsterKind kind, std::size_t camp, std::size_t element) {
            RiftEvent event = event_at(after, RiftEventKind::Monster, team, static_cast<std::size_t>(kind), t.camps[camp]);
            event.element = static_cast<std::uint8_t>(element);
            out.push_back(event);
        };
        for (std::size_t element = 1; element <= ELEMENTS; ++element) {
            if (is.dragons[element] > was.dragons[element]) {
                slain(MonsterKind::Dragon, DRAGON_CAMP, element);
            }
        }
        if (is.elders > was.elders) {
            slain(MonsterKind::Elder, DRAGON_CAMP, 0);
        }
        for (std::uint8_t n = was.grubs; n < is.grubs; ++n) {
            slain(MonsterKind::Grub, PIT_CAMP, 0);
        }
        if (is.heralds > was.heralds) {
            slain(MonsterKind::Herald, PIT_CAMP, 0);
        }
        if (is.barons > was.barons) {
            slain(MonsterKind::Baron, PIT_CAMP, 0);
        }
    }
}

}  // namespace

void append_events(const RiftState& before, const RiftState& after, const RiftTuning& t, std::vector<RiftEvent>& out) {
    append_kills(before, after, out);
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (std::size_t slot = 0; slot < STRUCTURES; ++slot) {
            const std::uint8_t was = before.towers[team][slot].alive;
            const std::uint8_t is = after.towers[team][slot].alive;
            if (was == 1 && is == 0) {
                out.push_back(event_at(after, RiftEventKind::Structure, 1 - team, slot, t.structures[team][slot]));
            } else if (was == 0 && is == 1) {
                out.push_back(event_at(after, RiftEventKind::InhibitorBack, team, slot, t.structures[team][slot]));
            }
        }
    }
    append_monsters(before, after, t, out);
    if (before.winner == 0 && after.winner != 0) {
        const std::size_t loser = after.winner == 1 ? 1 : 0;
        out.push_back(event_at(after, RiftEventKind::GameOver, after.winner - 1U, NEXUS, t.structures[loser][NEXUS]));
    }
}

}  // namespace lanesim
