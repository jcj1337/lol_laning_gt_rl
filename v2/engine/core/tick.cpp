// The tick pipeline. The phases run in the fixed order of docs/v2/architecture.md section 2.1,
// and that order is part of MECHANICS_VERSION.
//
// The rule every phase follows: it reads the state as it was when the phase began. A phase
// in which one entity reads another (target selection, separation, damage) must take a copy
// of what it reads first, so that no entity sees another's update from the same phase and a
// slot number never gives an advantage. The S1 phases read only the entity they update, so
// they need no copy.
#include "tick.hpp"

#include <limits>

namespace lanesim {
namespace {

constexpr Team TEAM_A = 0;
constexpr Team TEAM_B = 1;

// Puts a minion into the team's first empty slot. Fails the game when there is none.
bool spawn_minion(State& s, Team team, MinionKind kind, Vec2 pos) {
    if (s.next_serial[team] == std::numeric_limits<std::uint32_t>::max()) {
        s.failure = Failure::SerialExhausted;
        return false;
    }
    for (Minion& slot : s.minions[team]) {
        if (slot.alive == 0) {
            slot = {.pos = pos, .serial = s.next_serial[team], .alive = 1, .kind = kind, .reserved = 0};
            s.next_serial[team] += 1;
            return true;
        }
    }
    s.failure = Failure::MinionCapacity;
    return false;
}

// Phase 1. Each team fills its own slots, so the order of two teams' commands cannot matter.
bool apply_commands(State& s, std::span<const Command> commands) {
    for (const Command& c : commands) {
        if (!spawn_minion(s, c.team, c.kind, c.pos)) {
            return false;
        }
    }
    return true;
}

MinionKind kind_in_wave(const WaveSpawner& w, const Tuning& t) {
    if (w.wave_spawned < t.melee_count) {
        return MinionKind::Melee;
    }
    if (w.wave_has_siege == 1 && w.wave_spawned == t.melee_count) {
        return MinionKind::Siege;
    }
    return MinionKind::Caster;
}

// Phase 2. A wave is due at an exact sub-tick time and its minions follow at an exact
// spacing. A minion appears on the first tick at or after its due time, and the next due
// time is counted from the exact one, so the fraction is carried and never lost.
bool spawn_waves(State& s, const Tuning& t) {
    const std::uint32_t now = s.tick * SUBTICKS_PER_TICK;
    WaveSpawner& w = s.spawner;

    if (w.wave_size == 0 && w.next_wave_due <= now) {
        const std::uint32_t wave_time = w.next_wave_due;
        w.waves_started += 1;
        w.waves_since_siege += 1;
        const std::uint32_t siege_every = wave_time >= t.late_siege_from ? t.late_siege_every : t.siege_every;
        w.wave_has_siege = w.waves_since_siege >= siege_every ? 1 : 0;
        if (w.wave_has_siege == 1) {
            w.waves_since_siege = 0;
        }
        w.wave_size = static_cast<std::uint8_t>(t.melee_count + t.caster_count + w.wave_has_siege);
        w.wave_spawned = 0;
        w.next_minion_due = wave_time;
        w.next_wave_due = wave_time + (wave_time >= t.late_interval_from ? t.late_wave_interval : t.wave_interval);
    }

    while (w.wave_spawned < w.wave_size && w.next_minion_due <= now) {
        const MinionKind kind = kind_in_wave(w, t);
        if (!spawn_minion(s, TEAM_A, kind, {-t.spawn_x, 0.0f}) || !spawn_minion(s, TEAM_B, kind, {t.spawn_x, 0.0f})) {
            return false;
        }
        w.wave_spawned += 1;
        w.next_minion_due += t.minion_spacing;
    }
    if (w.wave_spawned == w.wave_size) {
        w.wave_size = 0;
        w.wave_spawned = 0;
        w.wave_has_siege = 0;
    }
    return true;
}

// Phase 4. Minions walk straight along the lane toward the enemy base.
void march(State& s, const Tuning& t) {
    for (Minion& m : s.minions[TEAM_A]) {
        if (m.alive == 1) {
            m.pos.x += t.march_per_tick;
        }
    }
    for (Minion& m : s.minions[TEAM_B]) {
        if (m.alive == 1) {
            m.pos.x -= t.march_per_tick;
        }
    }
}

// Phase 8. Nothing can kill a minion yet, so a minion that has walked the whole lane is
// removed where the enemy's minions spawn. Without this the lane would fill up. It is a
// placeholder of mechanics version 1: from stage S2 minions die in fights and at towers.
void remove_arrived(State& s, const Tuning& t) {
    for (Minion& m : s.minions[TEAM_A]) {
        if (m.alive == 1 && m.pos.x >= t.spawn_x) {
            m = Minion{};
        }
    }
    for (Minion& m : s.minions[TEAM_B]) {
        if (m.alive == 1 && m.pos.x <= -t.spawn_x) {
            m = Minion{};
        }
    }
}

std::uint32_t subticks(std::int32_t milliseconds) { return static_cast<std::uint32_t>(milliseconds) * SUBTICKS_PER_MS; }

}  // namespace

Tuning::Tuning(const RulesetValues& v)
    : spawn_x(static_cast<float>(v.lane_minion_spawn_x)),
      march_per_tick(static_cast<float>(v.minion_move_speed) / static_cast<float>(TICKS_PER_SECOND)),
      wave_interval(subticks(v.waves_interval_ms)),
      late_wave_interval(subticks(v.waves_late_interval_ms)),
      late_interval_from(subticks(v.waves_late_interval_from_ms)),
      minion_spacing(subticks(v.waves_spacing_ms)),
      late_siege_from(subticks(v.waves_late_siege_from_ms)),
      siege_every(static_cast<std::uint32_t>(v.waves_siege_every)),
      late_siege_every(static_cast<std::uint32_t>(v.waves_late_siege_every)),
      melee_count(static_cast<std::uint8_t>(v.waves_melee_count)),
      caster_count(static_cast<std::uint8_t>(v.waves_caster_count)) {}

void advance(State& s, const Tuning& t, std::span<const Command> commands) {
    if (s.failure != Failure::None) {
        return;
    }
    if (s.tick >= MAX_TICK) {
        s.failure = Failure::TickLimit;
        return;
    }
    if (!apply_commands(s, commands)) {  //  1. commands issued for this tick
        return;
    }
    if (!spawn_waves(s, t)) {            //  2. minions due this tick
        return;
    }
    //                                       3. select targets: stage S2
    march(s, t);                         //  4. move. Separation of overlapping minions: stage S2
    //                                       5. windups, casts and channels: stages S2 to S4
    //                                       6. projectiles: stage S2
    //                                       7. apply the tick's damage together: stage S2
    remove_arrived(s, t);                //  8. deaths
    //                                       9. cooldowns, regeneration, gold, levels: stages S3 to S5
    //                                      10. the tick's reward and events: stages S3 and R0
    s.tick += 1;
}

}  // namespace lanesim
