#include "observation.hpp"

#include <algorithm>
#include <cmath>

#include "lane_world.hpp"
#include "phases.hpp"

namespace lanesim::env {

namespace {

constexpr std::size_t BUY_AT = static_cast<std::size_t>(Verb::BuyFirst);
constexpr float SUBTICKS_PER_SECOND = static_cast<float>(SUBTICKS_PER_TICK * TICKS_PER_SECOND);

float as_float(std::int32_t value) { return static_cast<float>(value); }
float as_float(std::uint32_t value) { return static_cast<float>(value); }
float flag(bool value) { return value ? 1.0f : 0.0f; }

// Seconds from `now` until `time`, both in sub-ticks. 0 when the time has passed.
float seconds_until(std::uint32_t time, std::uint32_t now) { return time > now ? as_float(time - now) / SUBTICKS_PER_SECOND : 0.0f; }

float share(std::int32_t part, std::int32_t whole) { return whole > 0 ? as_float(part) / as_float(whole) : 0.0f; }

// Writes floats one after another into a section of the observation.
struct Cursor {
    std::span<float, OBS_SIZE> out;
    std::size_t at = 0;
    void put(float value) { out[at++] = value; }
};

// The observer's frame: its own champion at the origin, and its own base at negative x.
struct Frame {
    Vec2 origin;
    float sign;  // 1 for team 0, -1 for team 1
    float dx(Vec2 p) const { return sign * (p.x - origin.x) / DISTANCE_SCALE; }
    float dy(Vec2 p) const { return sign * (p.y - origin.y) / DISTANCE_SCALE; }
};

struct Candidate {
    float distance_squared;
    std::uint32_t key;  // breaks ties the same way on both sides of the mirror
    std::uint8_t team;
    std::uint8_t slot;
};

bool nearer(const Candidate& a, const Candidate& b) {
    return a.distance_squared != b.distance_squared ? a.distance_squared < b.distance_squared : a.key < b.key;
}

void write_clock(Cursor cursor, const State& now, const Tuning& t) {
    const std::uint32_t time = now_subticks(now);
    cursor.put(as_float(now.tick) / (as_float(TICKS_PER_SECOND) * CLOCK_SCALE_SECONDS));
    const float to_wave = now.spawner.next_wave_due > time ? as_float(now.spawner.next_wave_due - time) / as_float(t.wave_interval) : 0.0f;
    cursor.put(std::min(to_wave, 1.0f));
}

void write_private(Cursor cursor, const State& now, const Tuning& t, Team seat) {
    const Champion& me = now.champions[seat];
    const std::uint32_t time = now_subticks(now);
    const std::int32_t reached = me.level > 1 ? t.champion[me.level - 1U].xp_for_next : 0;
    const std::int32_t next = t.champion[me.level].xp_for_next;
    cursor.put(as_float(me.gold) / (as_float(HP_SCALE) * GOLD_SCALE));
    cursor.put(me.level < CHAMPION_MAX_LEVEL ? share(me.xp - reached, next - reached) : 0.0f);
    cursor.put(seconds_until(me.attack_ready_at, time));
    cursor.put(flag(me.order == Order::None));
    cursor.put(flag(me.order == Order::Move));
    cursor.put(flag(me.order == Order::Attack));
    cursor.put(flag(me.order == Order::Recall));
    cursor.put(flag(me.action == Action::WindingUp));
    cursor.put(seconds_until(me.windup_ends_at, time));
    cursor.put(seconds_until(me.recall_ends_at, time));
    cursor.put(flag(me.alive == 1));
    cursor.put(seconds_until(me.respawn_at, time) / RESPAWN_SCALE_SECONDS);
    const ChampionStats stats = champion_stats(t, me);
    cursor.put(share(me.mana, stats.max_mana));
    cursor.put(as_float(me.mana) / (as_float(HP_SCALE) * MANA_SCALE));
    cursor.put(seconds_until(me.orb_ready_at, time) / COOLDOWN_SCALE_SECONDS);
    cursor.put(as_float(stats.orb_mana) / (as_float(HP_SCALE) * HP_UNIT_SCALE));
    cursor.put(as_float(stats.orb_damage) / (as_float(HP_SCALE) * HP_UNIT_SCALE));
}

void write_self(Cursor cursor, const State& seen, const Tuning& t, Team seat, float sign) {
    const Champion& me = seen.champions[seat];
    const ChampionStats stats = champion_stats(t, me);
    cursor.put(sign * me.pos.x / t.fountain_x);
    cursor.put(sign * me.pos.y / t.half_width);
    cursor.put(share(me.hp, stats.max_hp));
    cursor.put(as_float(stats.max_hp) / (as_float(HP_SCALE) * CHAMPION_HP_SCALE));
    cursor.put(as_float(std::int32_t{me.level}) / as_float(std::int32_t{CHAMPION_MAX_LEVEL}));
    cursor.put(as_float(stats.attack_damage) / (as_float(HP_SCALE) * HP_UNIT_SCALE));
    cursor.put(as_float(me.creep_score) / CREEP_SCORE_SCALE);
}

void write_enemy_champion(Cursor cursor, const State& seen, const Tuning& t, Team seat, const Frame& frame) {
    const Champion& foe = seen.champions[enemy_of(seat)];
    const ChampionStats stats = champion_stats(t, foe);
    const bool alive = foe.alive == 1;
    const bool winding = alive && foe.action == Action::WindingUp;
    cursor.put(flag(alive));
    cursor.put(alive ? frame.dx(foe.pos) : 0.0f);
    cursor.put(alive ? frame.dy(foe.pos) : 0.0f);
    cursor.put(share(foe.hp, stats.max_hp));
    cursor.put(as_float(stats.max_hp) / (as_float(HP_SCALE) * CHAMPION_HP_SCALE));
    cursor.put(as_float(std::int32_t{foe.level}) / as_float(std::int32_t{CHAMPION_MAX_LEVEL}));
    cursor.put(as_float(stats.attack_damage) / (as_float(HP_SCALE) * HP_UNIT_SCALE));
    cursor.put(as_float(foe.creep_score) / CREEP_SCORE_SCALE);
    cursor.put(flag(winding));
    cursor.put(flag(winding && foe.target.kind == RefKind::Champion));
    cursor.put(flag(alive && foe.order == Order::Recall));
    cursor.put(seconds_until(foe.respawn_at, now_subticks(seen)) / RESPAWN_SCALE_SECONDS);
    cursor.put(share(foe.mana, stats.max_mana));
    cursor.put(as_float(foe.mana) / (as_float(HP_SCALE) * MANA_SCALE));
}

// Own outer, own inner, enemy outer, enemy inner.
void write_towers(Cursor cursor, const State& seen, const Tuning& t, Team seat, const Frame& frame) {
    for (const Team team : {seat, enemy_of(seat)}) {
        for (std::size_t slot = 0; slot < TOWERS_PER_TEAM; ++slot) {
            const Tower& tower = seen.towers[team][slot];
            const Vec2 pos = tower_position(t, team, slot);
            const bool alive = tower.alive == 1;
            cursor.put(flag(alive));
            cursor.put(frame.dx(pos));
            cursor.put(frame.dy(pos));
            cursor.put(share(tower.hp, t.tower_outer_hp));
            cursor.put(flag(alive && tower.target.kind == RefKind::Champion));
            cursor.put(flag(alive && tower.action == Action::WindingUp));
        }
    }
}

// The living minions of `team`, nearest first. Returns how many.
std::size_t sorted_minions(const State& seen, Team team, Vec2 origin, std::array<Candidate, MINIONS_PER_TEAM>& found) {
    std::size_t count = 0;
    for (std::size_t slot = 0; slot < MINIONS_PER_TEAM; ++slot) {
        const Minion& m = seen.minions[team][slot];
        if (m.alive == 1) {
            found[count++] = {distance_squared(m.pos, origin), m.serial, team, static_cast<std::uint8_t>(slot)};
        }
    }
    std::sort(found.begin(), found.begin() + static_cast<std::ptrdiff_t>(count), nearer);
    return count;
}

// Returns how many living minions of `team` got no row.
std::uint32_t write_minions(Cursor cursor, const State& seen, const Tuning& t, Team team, const Frame& frame, UnitRefs* units) {
    std::array<Candidate, MINIONS_PER_TEAM> found{};
    const std::size_t count = sorted_minions(seen, team, frame.origin, found);
    const std::size_t rows = std::min(count, MINION_ROWS);
    for (std::size_t row = 0; row < rows; ++row) {
        const Minion& m = seen.minions[team][found[row].slot];
        const std::size_t kind = static_cast<std::size_t>(m.kind);
        cursor.put(1.0f);
        cursor.put(flag(m.kind == MinionKind::Melee));
        cursor.put(flag(m.kind == MinionKind::Caster));
        cursor.put(flag(m.kind == MinionKind::Siege));
        cursor.put(frame.dx(m.pos));
        cursor.put(frame.dy(m.pos));
        cursor.put(share(m.hp, t.stats[kind][m.upgrades].max_hp));
        cursor.put(as_float(m.hp) / (as_float(HP_SCALE) * HP_UNIT_SCALE));
        cursor.put(flag(m.action == Action::WindingUp));
        cursor.put(flag(m.target.kind == RefKind::Champion));
        if (units != nullptr) {
            (*units)[row] = {.ref = {.serial = m.serial, .kind = RefKind::Minion, .slot = found[row].slot, .reserved = 0}, .seen_at = m.pos};
        }
    }
    return static_cast<std::uint32_t>(count - rows);
}

// Returns how many shots in flight got no row.
std::uint32_t write_projectiles(Cursor cursor, const State& seen, Team seat, const Frame& frame) {
    std::array<Candidate, TEAMS * PROJECTILES_PER_TEAM> found{};
    std::size_t count = 0;
    for (const Team team : {seat, enemy_of(seat)}) {
        for (std::size_t slot = 0; slot < PROJECTILES_PER_TEAM; ++slot) {
            const Projectile& p = seen.projectiles[team][slot];
            if (p.alive == 1) {
                const std::uint32_t key = static_cast<std::uint32_t>((team == seat ? 0U : PROJECTILES_PER_TEAM) + slot);
                found[count++] = {distance_squared(p.pos, frame.origin), key, team, static_cast<std::uint8_t>(slot)};
            }
        }
    }
    std::sort(found.begin(), found.begin() + static_cast<std::ptrdiff_t>(count), nearer);
    const std::size_t rows = std::min(count, PROJECTILE_ROWS);
    for (std::size_t row = 0; row < rows; ++row) {
        const Projectile& p = seen.projectiles[found[row].team][found[row].slot];
        const bool hostile = found[row].team != seat;
        cursor.put(1.0f);
        cursor.put(frame.dx(p.pos));
        cursor.put(frame.dy(p.pos));
        cursor.put(flag(hostile));
        cursor.put(flag(p.source == ProjectileSource::Caster));
        cursor.put(flag(p.source == ProjectileSource::Siege));
        cursor.put(flag(p.source == ProjectileSource::Tower));
        cursor.put(flag(p.source == ProjectileSource::Champion));
        cursor.put(flag(hostile && p.target.kind == RefKind::Champion));
    }
    return static_cast<std::uint32_t>(count - rows);
}

// The observer's area and then the enemy's.
void write_areas(Cursor cursor, const State& seen, Team seat, const Frame& frame) {
    for (const Team team : {seat, enemy_of(seat)}) {
        const Area& area = seen.areas[team];
        const bool there = area.alive == 1;
        cursor.put(flag(there));
        cursor.put(there ? frame.dx(area.pos) : 0.0f);
        cursor.put(there ? frame.dy(area.pos) : 0.0f);
        cursor.put(there ? seconds_until(area.lands_at, now_subticks(seen)) : 0.0f);
    }
}

void write_items(Cursor cursor, const Champion& c) {
    for (const std::uint8_t count : c.items) {
        cursor.put(as_float(std::int32_t{count}));
    }
}

// (cos, sin) of 0, 22.5, 45 and 67.5 degrees. The other twelve directions are these four
// turned by quarter circles, so the table is exactly symmetric under the mirror.
constexpr std::array<Vec2, 4> FIRST_QUARTER{{{1.0f, 0.0f}, {0.92387953f, 0.38268343f}, {0.70710678f, 0.70710678f}, {0.38268343f, 0.92387953f}}};

Vec2 direction(std::size_t index) {
    const Vec2 base = FIRST_QUARTER[index % 4];
    switch (index / 4) {
        case 0:
            return base;
        case 1:
            return {-base.y, base.x};
        case 2:
            return {-base.x, -base.y};
        default:
            return {base.y, -base.x};
    }
}

Command order(CommandTag tag, Team seat) {
    return {.tag = tag, .team = seat, .kind = MinionKind::Melee, .target_kind = RefKind::None, .pos = {0.0f, 0.0f}, .serial = 0, .amount = 0};
}

// The point at the action's direction and distance from `from`, in the seat's own frame.
Vec2 aimed_point(const AgentAction& action, Team seat, Vec2 from) {
    const Vec2 unit = direction(static_cast<std::size_t>(action.direction));
    const float reach = MOVE_DISTANCES[static_cast<std::size_t>(action.distance)];
    const float sign = seat == 0 ? 1.0f : -1.0f;
    return {from.x + sign * unit.x * reach, from.y + sign * unit.y * reach};
}

Vec2 inside_field(const Tuning& t, Vec2 p) { return {std::clamp(p.x, -t.fountain_x, t.fountain_x), std::clamp(p.y, -t.half_width, t.half_width)}; }

// `point`, or the last point in range on the way to it.
Vec2 inside_range(const Tuning& t, Vec2 from, Vec2 point) {
    const float dx = point.x - from.x;
    const float dy = point.y - from.y;
    const float distance = std::sqrt(dx * dx + dy * dy);
    // A little inside, so that no rounding puts the point beyond the range the engine checks.
    const float most = t.orb_range * 0.9999f;
    return distance <= most ? point : Vec2{from.x + dx / distance * most, from.y + dy / distance * most};
}

}  // namespace

Dropped observe(const State& seen, const State& now, const Tuning& tuning, Team seat, std::span<float, OBS_SIZE> out, UnitRefs& units) {
    std::fill(out.begin(), out.end(), 0.0f);
    units = {};
    const Team enemy = enemy_of(seat);
    const Frame frame{.origin = seen.champions[seat].pos, .sign = seat == 0 ? 1.0f : -1.0f};

    write_clock({out, CLOCK_AT}, now, tuning);
    write_private({out, PRIVATE_AT}, now, tuning, seat);
    write_self({out, SELF_AT}, seen, tuning, seat, frame.sign);
    write_enemy_champion({out, ENEMY_AT}, seen, tuning, seat, frame);
    write_towers({out, TOWERS_AT}, seen, tuning, seat, frame);
    Dropped dropped;
    dropped.minions = write_minions({out, ALLY_MINIONS_AT}, seen, tuning, seat, frame, nullptr);
    dropped.minions += write_minions({out, ENEMY_MINIONS_AT}, seen, tuning, enemy, frame, &units);
    dropped.projectiles = write_projectiles({out, PROJECTILES_AT}, seen, seat, frame);
    write_areas({out, AREAS_AT}, seen, seat, frame);
    out[INVENTORY_AT] = static_cast<float>(spendable_gold(now, tuning.values, seat)) / (as_float(HP_SCALE) * GOLD_SCALE);
    write_items({out, INVENTORY_AT + 1}, now.champions[seat]);
    write_items({out, ENEMY_ITEMS_AT}, seen.champions[enemy]);

    if (seen.champions[enemy].alive == 1) {
        units[UNIT_CHAMPION] = {.ref = {.serial = 0, .kind = RefKind::Champion, .slot = 0, .reserved = 0}, .seen_at = seen.champions[enemy].pos};
    }
    for (std::size_t slot = 0; slot < TOWERS_PER_TEAM; ++slot) {
        if (tower_is_exposed(seen, enemy, slot)) {
            units[UNIT_TOWER] = {.ref = {.serial = 0, .kind = RefKind::Tower, .slot = static_cast<std::uint8_t>(slot), .reserved = 0},
                                 .seen_at = tower_position(tuning, enemy, slot)};
        }
    }
    return dropped;
}

void action_mask(const State& now, const Tuning& tuning, const UnitRefs& units, Team seat, std::span<std::uint8_t, MASK_SIZE> out) {
    std::fill(out.begin(), out.end(), std::uint8_t{0});
    out[static_cast<std::size_t>(Verb::Continue)] = 1;
    if (at_shop(now, tuning.values, seat)) {
        const std::int64_t gold = spendable_gold(now, tuning.values, seat);
        for (std::size_t item = 0; item < ITEMS; ++item) {
            const Purchase bought = purchase(tuning.values, now.champions[seat].items, item);
            out[BUY_AT + item] = bought.fits && bought.price <= gold ? 1 : 0;
        }
    }
    if (now.champions[seat].alive == 0) {
        return;
    }
    bool any_unit = false;
    for (std::size_t choice = 0; choice < UNIT_CHOICES; ++choice) {
        if (units[choice].ref.kind != RefKind::None) {
            out[VERBS + choice] = 1;
            any_unit = true;
        }
    }
    out[static_cast<std::size_t>(Verb::Stop)] = 1;
    out[static_cast<std::size_t>(Verb::Move)] = 1;
    out[static_cast<std::size_t>(Verb::Recall)] = 1;
    out[static_cast<std::size_t>(Verb::Attack)] = any_unit ? 1 : 0;
    const Champion& me = now.champions[seat];
    const ChampionStats stats = champion_stats(tuning, me);
    const bool can_cast = stats.orb_rank > 0 && me.mana >= stats.orb_mana && me.orb_ready_at <= now_subticks(now);
    out[static_cast<std::size_t>(Verb::CastAtUnit)] = can_cast && any_unit ? 1 : 0;
    out[static_cast<std::size_t>(Verb::CastAtPoint)] = can_cast ? 1 : 0;
}

bool in_range(const AgentAction& action) {
    const std::array<std::int32_t, ACTION_HEADS> heads{action.verb, action.direction, action.distance, action.unit};
    for (std::size_t head = 0; head < ACTION_HEADS; ++head) {
        if (heads[head] < 0 || static_cast<std::size_t>(heads[head]) >= HEAD_SIZES[head]) {
            return false;
        }
    }
    return true;
}

bool allowed(const AgentAction& action, std::span<const std::uint8_t, MASK_SIZE> mask) {
    if (mask[static_cast<std::size_t>(action.verb)] == 0) {
        return false;
    }
    const Verb verb = static_cast<Verb>(action.verb);
    return (verb != Verb::Attack && verb != Verb::CastAtUnit) || mask[VERBS + static_cast<std::size_t>(action.unit)] == 1;
}

std::optional<Command> decode(const AgentAction& action, const State& now, const Tuning& tuning, Team seat, const UnitRefs& units) {
    if (action.verb >= static_cast<std::int32_t>(Verb::BuyFirst)) {
        Command command = order(CommandTag::BuyItem, seat);
        command.amount = action.verb - static_cast<std::int32_t>(Verb::BuyFirst);
        return command;
    }
    switch (static_cast<Verb>(action.verb)) {
        case Verb::BuyFirst:  // handled above
        case Verb::Continue:
            return std::nullopt;
        case Verb::Stop:
            return order(CommandTag::Stop, seat);
        case Verb::Recall:
            return order(CommandTag::Recall, seat);
        case Verb::Move: {
            Command command = order(CommandTag::Move, seat);
            command.pos = inside_field(tuning, aimed_point(action, seat, now.champions[seat].pos));
            return command;
        }
        case Verb::Attack: {
            const EntityRef target = units[static_cast<std::size_t>(action.unit)].ref;
            Command command = order(CommandTag::Attack, seat);
            command.target_kind = target.kind;
            command.serial = target.kind == RefKind::Minion ? target.serial : target.slot;
            return command;
        }
        case Verb::CastAtUnit:
        case Verb::CastAtPoint: {
            const Vec2 from = now.champions[seat].pos;
            const bool at_unit = static_cast<Verb>(action.verb) == Verb::CastAtUnit;
            const Vec2 point = at_unit ? units[static_cast<std::size_t>(action.unit)].seen_at : aimed_point(action, seat, from);
            Command command = order(CommandTag::CastOrb, seat);
            command.pos = inside_field(tuning, inside_range(tuning, from, point));
            return command;
        }
    }
    return std::nullopt;
}

}  // namespace lanesim::env
