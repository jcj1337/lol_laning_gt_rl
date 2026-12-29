// The tick pipeline. The phases run in the fixed order of docs/v2/architecture.md section 2.1,
// and that order is part of MECHANICS_VERSION. This file holds the pipeline, the sandbox
// commands and the wave spawner. The fighting phases are in targeting.cpp, movement.cpp
// and combat.cpp, declared in phases.hpp.
#include "tick.hpp"

#include <algorithm>
#include <array>
#include <limits>

#include "lane_world.hpp"
#include "phases.hpp"
#include "rift_world.hpp"

namespace lanesim {
namespace {

constexpr Team TEAM_A = 0;
constexpr Team TEAM_B = 1;

// What the death of champion `team` gives the enemy champion. The gold goes with the credit:
// the enemy champion damaged it within the credit time, whoever dealt the last blow, and
// being dead or far away does not matter. An execution pays no gold. The experience goes
// with the credit too, and also to a living enemy champion that is near.
void reward_kill(const std::array<Champion, TEAMS>& before, Champion& paid, const Tuning& t, Team team, std::uint32_t now) {
    const Champion& victim = before[team];
    const Champion& enemy = before[enemy_of(team)];
    const bool credited = t.kill_credit != 0 && victim.champion_hit_at != 0 && now - victim.champion_hit_at <= t.kill_credit;
    const bool near = enemy.alive == 1 && distance_squared(victim.pos, enemy.pos) <= t.kill_xp_range * t.kill_xp_range;
    if (credited) {
        paid.kills += 1;
        paid.gold = saturating_add(paid.gold, kill_gold(t.values, victim.level));
    }
    if (credited || near) {
        paid.xp = saturating_add(paid.xp, kill_xp(t.values, exact_level(victim, t), exact_level(enemy, t)));
    }
}

void kill_champions(State& s, const Tuning& t) {
    const std::uint32_t now = now_subticks(s);
    std::array<bool, TEAMS> dies{};
    for (std::size_t team = 0; team < TEAMS; ++team) {
        const Champion& c = s.champions[team];
        // The enemy fountain kills a champion that enters it (decision D-13).
        const float r = t.fountain_radius;
        const bool in_enemy_fountain = distance_squared(c.pos, fountain_position(t, enemy_of(static_cast<Team>(team)))) <= r * r;
        dies[team] = c.alive == 1 && (c.hp <= 0 || in_enemy_fountain);
    }
    // Both rewards come from the state in which both champions still stand, so two champions
    // that kill each other in one tick are paid alike.
    const std::array<Champion, TEAMS> before = s.champions;
    for (std::size_t team = 0; team < TEAMS; ++team) {
        if (dies[team]) {
            reward_kill(before, s.champions[1 - team], t, static_cast<Team>(team), now);
        }
    }
    for (std::size_t team = 0; team < TEAMS; ++team) {
        if (dies[team]) {
            Champion& c = s.champions[team];
            die(c, fountain_position(t, static_cast<Team>(team)), now + t.champion[c.level].respawn);
        }
    }
}

// Phase 8. Units at zero HP leave the lane.
void remove_dead(State& s, const Tuning& t) {
    remove_dead_minions(s, t);
    for (std::size_t team = 0; team < TEAMS; ++team) {
        Tower& outer = s.towers[team][OUTER_TOWER];
        if (outer.alive == 1 && outer.hp <= 0) {
            outer = Tower{};
        }
    }
    kill_champions(s, t);
}

Minion* minion_with_serial(State& s, Team team, std::uint32_t serial) {
    for (Minion& m : s.minions[team]) {
        if (m.alive == 1 && m.serial == serial) {
            return &m;
        }
    }
    return nullptr;
}

// Phase 1. Each team fills its own slots and orders its own champion, so the order of two
// teams' commands cannot matter. command_error has checked that a named minion is alive.
bool apply_commands(State& s, const Tuning& t, std::span<const Command> commands) {
    for (const Command& c : commands) {
        if (is_champion_order(c.tag) || c.tag == CommandTag::PlaceChampion || c.tag == CommandTag::SetChampionLevel) {
            apply_champion_order(s, t, c.team, 0, {.tag = c.tag, .pos = c.pos, .amount = c.amount, .target = command_target(s, c)});
            continue;
        }
        if (c.tag == CommandTag::PlaceMinion) {
            if (!spawn_minion(s, t, c.team, 0, c.kind, c.pos, upgrades_at(t, now_subticks(s)))) {
                return false;
            }
            continue;
        }
        // Game::step has checked that the minion is alive and that no other command of
        // this step names it. The check for nullptr guards a caller that skipped that.
        Minion* m = minion_with_serial(s, c.team, c.serial);
        if (m == nullptr) {
            continue;
        }
        if (c.tag == CommandTag::RemoveMinion || c.amount >= m->hp) {
            *m = Minion{};
        } else {
            m->hp -= c.amount;
        }
    }
    return true;
}

// Phase 2. A wave is due at an exact sub-tick time and its minions follow at an exact
// spacing. A minion appears on the first tick at or after its due time, and the next due
// time is counted from the exact one, so the fraction is carried and never lost.
bool spawn_waves(State& s, const Tuning& t) {
    const std::uint32_t now = now_subticks(s);
    WaveSpawner& w = s.spawner;
    start_wave(w, t, now);
    while (w.wave_spawned < w.wave_size && w.next_minion_due <= now) {
        const MinionKind kind = kind_in_wave(w);
        if (!spawn_minion(s, t, TEAM_A, 0, kind, {-t.spawn_x, 0.0f}, w.wave_upgrades) ||
            !spawn_minion(s, t, TEAM_B, 0, kind, {t.spawn_x, 0.0f}, w.wave_upgrades)) {
            return false;
        }
        w.wave_spawned += 1;
        w.next_minion_due += t.minion_spacing;
    }
    finish_wave(w);
    return true;
}

KindTuning kind_tuning(const RulesetValues& v, MinionKind kind) {
    const MinionKindValues k = kind_values(v, kind);
    return {.radius = static_cast<float>(k.radius),
            .collision_radius = static_cast<float>(k.collision_radius),
            .attack_range = static_cast<float>(k.attack_range),
            .acquisition_range = static_cast<float>(k.acquisition_range),
            .missile_per_tick = per_tick(k.missile_speed),
            .attack_period = subticks(k.attack_period_ms),
            .attack_windup = subticks(k.attack_windup_ms),
            .minion_bonus_share = k.minion_bonus_share,
            .tower_shot_share = k.tower_shot_share,
            .tower_damage_share = k.tower_damage_share,
            .xp = minion_xp(v, kind)};
}

}  // namespace

template <class S, class T>
bool spawn_minion(S& s, const T& t, Team team, std::uint8_t lane, MinionKind kind, Vec2 pos, std::uint8_t upgrades) {
    if (s.next_serial[team] == std::numeric_limits<std::uint32_t>::max()) {
        s.failure = Failure::SerialExhausted;
        return false;
    }
    for (Minion& slot : s.minions[team]) {
        if (slot.alive == 0) {
            slot = Minion{};
            slot.pos = pos;
            slot.serial = s.next_serial[team];
            slot.hp = t.stats[static_cast<std::size_t>(kind)][upgrades].max_hp;
            slot.alive = 1;
            slot.kind = kind;
            slot.upgrades = upgrades;
            slot.lane = lane;
            s.next_serial[team] += 1;
            return true;
        }
    }
    s.failure = Failure::MinionCapacity;
    return false;
}
template bool spawn_minion(State&, const Tuning&, Team, std::uint8_t, MinionKind, Vec2, std::uint8_t);
template bool spawn_minion(RiftState&, const RiftTuning&, Team, std::uint8_t, MinionKind, Vec2, std::uint8_t);

MinionKind kind_in_wave(const WaveSpawner& w) {
    if (w.wave_spawned < w.wave_melee) {
        return MinionKind::Melee;
    }
    if (w.wave_has_siege == 1 && w.wave_spawned == w.wave_melee) {
        return MinionKind::Siege;
    }
    return MinionKind::Caster;
}

void start_wave(WaveSpawner& w, const Tuning& t, std::uint32_t now) {
    if (w.wave_size != 0 || w.next_wave_due > now) {
        return;
    }
    const std::uint32_t wave_time = w.next_wave_due;
    w.waves_started += 1;
    w.waves_since_siege += 1;
    const bool late = wave_time >= t.late_siege_from;
    w.wave_has_siege = w.waves_since_siege >= (late ? t.late_siege_every : t.siege_every) ? 1 : 0;
    if (w.wave_has_siege == 1) {
        w.waves_since_siege = 0;
    }
    // From the late time on, a wave with a siege minion has fewer melee minions.
    w.wave_melee = late && w.wave_has_siege == 1 ? t.late_siege_melee_count : t.melee_count;
    w.wave_size = static_cast<std::uint8_t>(w.wave_melee + t.caster_count + w.wave_has_siege);
    w.wave_spawned = 0;
    w.wave_upgrades = upgrades_at(t, wave_time);
    w.next_minion_due = wave_time;
    w.next_wave_due = wave_time + (wave_time >= t.late_interval_from ? t.late_wave_interval : t.wave_interval);
}

void finish_wave(WaveSpawner& w) {
    if (w.wave_spawned == w.wave_size) {
        w.wave_size = 0;
        w.wave_spawned = 0;
        w.wave_has_siege = 0;
        w.wave_melee = 0;
        w.wave_upgrades = 0;
    }
}

std::uint32_t subticks(std::int32_t milliseconds) { return static_cast<std::uint32_t>(milliseconds) * SUBTICKS_PER_MS; }

float per_tick(std::int32_t units_per_second) { return static_cast<float>(units_per_second) / static_cast<float>(TICKS_PER_SECOND); }

ChampionStats champion_stats(const Tuning& t, const Champion& c) { return with_items(t.champion[c.level], t.values, c.items); }

Tuning::Tuning(const RulesetValues& v)
    : spawn_x(static_cast<float>(v.lane_minion_spawn_x)),
      half_width(static_cast<float>(v.lane_half_width)),
      outer_tower{static_cast<float>(v.lane_outer_tower_x), -static_cast<float>(v.lane_outer_tower_y)},
      inner_tower{static_cast<float>(v.lane_inner_tower_x), -static_cast<float>(v.lane_inner_tower_y)},
      march_lookahead(static_cast<float>(v.minion_march_lookahead)),
      separation_per_tick(per_tick(v.minion_separation_speed)),
      march_per_tick{},
      speed_first_step(subticks(v.minion_move_speed_first_step_ms)),
      speed_step_interval(subticks(v.minion_move_speed_step_interval_ms)),
      speed_max_steps(static_cast<std::uint32_t>(v.minion_move_speed_max_steps)),
      wave_interval(subticks(v.waves_interval_ms)),
      late_wave_interval(subticks(v.waves_late_interval_ms)),
      late_interval_from(subticks(v.waves_late_interval_from_ms)),
      minion_spacing(subticks(v.waves_spacing_ms)),
      late_siege_from(subticks(v.waves_late_siege_from_ms)),
      siege_every(static_cast<std::uint32_t>(v.waves_siege_every)),
      late_siege_every(static_cast<std::uint32_t>(v.waves_late_siege_every)),
      melee_count(static_cast<std::uint8_t>(v.waves_melee_count)),
      late_siege_melee_count(static_cast<std::uint8_t>(v.waves_late_siege_melee_count)),
      caster_count(static_cast<std::uint8_t>(v.waves_caster_count)),
      upgrade_first(subticks(v.minion_upgrade_first_ms)),
      upgrade_interval(subticks(v.minion_upgrade_interval_ms)),
      retarget_interval(subticks(v.minion_retarget_interval_ms)),
      grace_delay(subticks(v.minion_grace_ms)),
      grace_hp_share(v.minion_grace_hp_share),
      grace_max_damage(v.minion_grace_max_damage),
      kinds{kind_tuning(v, MinionKind::Melee), kind_tuning(v, MinionKind::Caster), kind_tuning(v, MinionKind::Siege)},
      stats{},
      tower_radius(static_cast<float>(v.tower_radius)),
      tower_attack_range(static_cast<float>(v.tower_attack_range)),
      tower_missile_per_tick(per_tick(v.tower_missile_speed)),
      tower_attack_period(subticks(v.tower_attack_period_ms)),
      tower_attack_windup(subticks(v.tower_attack_windup_ms)),
      tower_armor_decay_from(subticks(v.tower_armor_decay_from_ms)),
      tower_outer_hp(v.tower_outer_hp),
      tower_armor(v.tower_armor),
      tower_armor_decay_per_minute(v.tower_armor_decay_per_minute),
      values(v),
      fountain_x(static_cast<float>(v.lane_fountain_x)),
      fountain_radius(static_cast<float>(v.lane_fountain_radius)),
      champion_radius(static_cast<float>(v.champion_radius)),
      champion_attack_range(static_cast<float>(v.champion_attack_range)),
      champion_missile_per_tick(per_tick(v.champion_missile_speed)),
      xp_range(static_cast<float>(v.champion_xp_range)),
      help_range(static_cast<float>(v.minion_help_range)),
      tower_switch_range(static_cast<float>(v.tower_champion_switch_range)),
      recall_time(subticks(v.champion_recall_ms)),
      fountain_heal_interval(subticks(v.champion_fountain_heal_interval_ms)),
      help_duration(subticks(v.minion_help_duration_ms)),
      kill_credit(subticks(v.champion_kill_credit_ms)),
      kill_xp_range(static_cast<float>(v.champion_kill_xp_range)),
      tower_ramp_reset(subticks(v.tower_ramp_reset_ms)),
      fountain_heal_share(v.champion_fountain_heal_share),
      fountain_mana_share(v.champion_fountain_mana_share),
      orb_range(static_cast<float>(v.orb_range)),
      orb_radius(static_cast<float>(v.orb_radius)),
      orb_delay(subticks(v.orb_delay_ms)),
      minion_champion_damage_share(v.minion_champion_damage_share),
      tower_ramp_share(v.tower_ramp_share),
      tower_ramp_max_steps(v.tower_ramp_max_steps),
      champion{} {
    for (std::int32_t level = 1; level <= CHAMPION_MAX_LEVEL; ++level) {
        champion[static_cast<std::size_t>(level)] = champion_level_stats(v, level);
    }
    for (std::size_t step = 0; step < march_per_tick.size(); ++step) {
        march_per_tick[step] = per_tick(v.minion_move_speed + static_cast<std::int32_t>(step) * v.minion_move_speed_step);
    }
    for (std::size_t kind = 0; kind < MINION_KINDS; ++kind) {
        for (std::int32_t upgrades = 0; upgrades <= MAX_UPGRADES; ++upgrades) {
            stats[kind][static_cast<std::size_t>(upgrades)] = minion_stats(v, static_cast<MinionKind>(kind), upgrades);
        }
    }
}

std::uint8_t upgrades_at(const Tuning& t, std::uint32_t time) {
    if (time < t.upgrade_first) {
        return 0;
    }
    const std::uint32_t count = 1 + (time - t.upgrade_first) / t.upgrade_interval;
    return static_cast<std::uint8_t>(std::min<std::uint32_t>(count, MAX_UPGRADES));
}

void advance(State& s, const Tuning& t, std::span<const Command> commands) {
    if (s.failure != Failure::None) {
        return;
    }
    if (s.tick >= MAX_TICK) {
        s.failure = Failure::TickLimit;
        return;
    }
    if (!apply_commands(s, t, commands)) {  //  1. commands issued for this tick
        return;
    }
    if (!spawn_waves(s, t)) {               //  2. minions due this tick, and champions due to respawn
        return;
    }
    respawn_champions(s, t);
    const Rosters<State> rosters = living_minions(s);
    select_targets(s, t, rosters);          //  3. minions and towers choose targets
    // Champions first: a minion that chases a champion then closes in on where the champion
    // is now. In the other order it would stop at the edge of its reach of where the champion
    // was, and a champion that keeps walking could never be hit (audit of S3, finding M-1).
    move_champions(s, t);                   //  4. champions walk, then minions walk and push apart
    move_minions(s, t, rosters);
    Damage<State> damage;
    if (!run_attacks(s, t, damage)) {       //  5. windups end in hits and launches, new windups begin
        return;
    }
    fly_projectiles(s, t, damage);          //  6. projectiles fly and hit, then marked areas land
    land_areas(s, t, damage);
    apply_damage(s, t, damage);             //  7. the tick's damage, all at once, and the gold for kills
    remove_dead(s, t);                      //  8. deaths, and the experience they give
    champion_upkeep(s, t);                  //  9. levels, recall, regeneration, the fountain
    //                                         10. the tick's reward and events: stage R0
    s.tick += 1;
}

}  // namespace lanesim
