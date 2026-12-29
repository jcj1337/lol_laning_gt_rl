#include "bots.hpp"

#include <array>
#include <cmath>

namespace lanesim::bots {
namespace {

// +1 for the team that walks toward positive x, -1 for the other.
float forward_of(Team team) { return team == 0 ? 1.0f : -1.0f; }

float distance(Vec2 a, Vec2 b) {
    const float dx = a.x - b.x;
    const float dy = a.y - b.y;
    return std::sqrt(dx * dx + dy * dy);
}

Command order(CommandTag tag, Team team) {
    return {.tag = tag, .team = team, .kind = MinionKind::Melee, .target_kind = RefKind::None, .pos = {0.0f, 0.0f}, .serial = 0, .amount = 0};
}

// A move order, unless the champion is already there or already walking there.
std::optional<Command> walk_to(const Champion& me, Team team, Vec2 spot) {
    constexpr float CLOSE_ENOUGH = 60.0f;
    if (me.order == Order::Move ? distance(me.destination, spot) <= CLOSE_ENOUGH : distance(me.pos, spot) <= CLOSE_ENOUGH) {
        return std::nullopt;
    }
    Command c = order(CommandTag::Move, team);
    c.pos = spot;
    return c;
}

std::optional<Command> attack_minion(const Champion& me, Team team, const Minion& m) {
    if (me.order == Order::Attack && me.target.kind == RefKind::Minion && me.target.serial == m.serial) {
        return std::nullopt;
    }
    Command c = order(CommandTag::Attack, team);
    c.target_kind = RefKind::Minion;
    c.serial = m.serial;
    return c;
}

Vec2 own_tower_spot(const RulesetValues& v, Team team) {
    return {-forward_of(team) * static_cast<float>(v.lane_outer_tower_x), 0.0f};
}

// Behind the allied minion that has walked farthest, or at the own tower when no allied
// minion is on the lane.
Vec2 spot_behind_own_wave(const State& s, const RulesetValues& v, Team team) {
    constexpr float BEHIND = 250.0f;
    const float forward = forward_of(team);
    bool any = false;
    float lead = 0.0f;
    for (const Minion& m : s.minions[team]) {
        if (m.alive == 1 && (!any || m.pos.x * forward > lead * forward)) {
            lead = m.pos.x;
            any = true;
        }
    }
    return any ? Vec2{lead - forward * BEHIND, 0.0f} : own_tower_spot(v, team);
}

// The enemy tower that can shoot now: the outer one while it stands, then the inner one.
struct EnemyTower {
    Vec2 pos;
    std::size_t slot;
};
EnemyTower enemy_tower(const State& s, const RulesetValues& v, Team team) {
    const std::size_t slot = s.towers[1 - team][OUTER_TOWER].alive == 1 ? OUTER_TOWER : INNER_TOWER;
    const float forward = forward_of(team);
    return {{forward * static_cast<float>(slot == OUTER_TOWER ? v.lane_outer_tower_x : v.lane_inner_tower_x),
             -forward * static_cast<float>(slot == OUTER_TOWER ? v.lane_outer_tower_y : v.lane_inner_tower_y)},
            slot};
}

// A walk out of the enemy tower's range, when the champion stands in it and the tower has
// no minion to shoot. Both attacking controllers do this before anything else.
std::optional<Command> leave_tower(const State& s, const RulesetValues& v, Team team) {
    constexpr float MARGIN = 150.0f;
    const Champion& me = s.champions[team];
    const EnemyTower tower = enemy_tower(s, v, team);
    const float danger = static_cast<float>(v.tower_attack_range + v.champion_radius) + MARGIN;
    if (s.towers[1 - team][tower.slot].target.kind == RefKind::Minion || distance(me.pos, tower.pos) > danger) {
        return std::nullopt;
    }
    Command c = order(CommandTag::Move, team);
    c.pos = {tower.pos.x - forward_of(team) * (danger + MARGIN), 0.0f};
    return me.order == Order::Move && distance(me.destination, c.pos) <= 1.0f ? std::nullopt : std::optional(c);
}

// Whether the champion would be in that tower's range at `spot` with no minion for it to shoot.
bool tower_would_shoot(const State& s, const RulesetValues& v, Team team, Vec2 spot) {
    const EnemyTower tower = enemy_tower(s, v, team);
    return s.towers[1 - team][tower.slot].target.kind != RefKind::Minion &&
           distance(spot, tower.pos) <= static_cast<float>(v.tower_attack_range + v.champion_radius) + 150.0f;
}

// What one basic attack of this champion removes from this minion.
std::int32_t damage_to(const RulesetValues& v, const Champion& me, const Minion& m) {
    const std::int32_t attack = champion_level_stats(v, me.level).attack_damage;
    const std::int32_t armor = minion_stats(v, m.kind, m.upgrades).armor;
    return static_cast<std::int32_t>(std::int64_t{attack} * 100'000 / (100'000 + armor));
}

std::optional<Command> last_hitter(const State& s, const RulesetValues& v, Team team) {
    const Champion& me = s.champions[team];
    // How far it will walk for a minion it can kill, beyond its attack range.
    constexpr float EXTRA_REACH = 300.0f;
    const float reach = static_cast<float>(v.champion_attack_range) + EXTRA_REACH;
    const Minion* best = nullptr;
    for (const Minion& m : s.minions[1 - team]) {
        if (m.alive == 1 && m.hp <= damage_to(v, me, m) && distance(me.pos, m.pos) <= reach &&
            (best == nullptr || m.hp < best->hp || (m.hp == best->hp && m.serial < best->serial))) {
            best = &m;
        }
    }
    if (best != nullptr) {
        return attack_minion(me, team, *best);
    }
    if (me.order == Order::Attack) {
        return std::nullopt;  // an attack already under way finishes
    }
    const Vec2 spot = spot_behind_own_wave(s, v, team);
    return tower_would_shoot(s, v, team, spot) ? std::nullopt : walk_to(me, team, spot);
}

std::optional<Command> pusher(const State& s, const RulesetValues& v, Team team) {
    const Champion& me = s.champions[team];
    constexpr float SEARCH = 900.0f;
    if (me.order == Order::Attack) {
        return std::nullopt;  // it stays on a target until the target dies
    }
    const Minion* nearest = nullptr;
    float nearest_distance = SEARCH;
    for (const Minion& m : s.minions[1 - team]) {
        const float d = m.alive == 1 ? distance(me.pos, m.pos) : SEARCH;
        if (m.alive == 1 && (d < nearest_distance || (d == nearest_distance && nearest != nullptr && m.serial < nearest->serial))) {
            nearest = &m;
            nearest_distance = d;
        }
    }
    if (nearest != nullptr) {
        return attack_minion(me, team, *nearest);
    }
    // No minion near: the enemy tower, when its own minions are there to take the shots.
    const Team enemy = static_cast<Team>(1 - team);
    const EnemyTower tower = enemy_tower(s, v, team);
    if (tower.slot == OUTER_TOWER && s.towers[enemy][tower.slot].target.kind == RefKind::Minion && distance(me.pos, tower.pos) <= SEARCH) {
        Command c = order(CommandTag::Attack, team);
        c.target_kind = RefKind::Tower;
        c.serial = static_cast<std::uint32_t>(tower.slot);
        return c;
    }
    const Vec2 spot = spot_behind_own_wave(s, v, team);
    return tower_would_shoot(s, v, team, spot) ? std::nullopt : walk_to(me, team, spot);
}

// A cast at the place where the enemy champion stands, when the Orb is ready and it is in range.
std::optional<Command> cast_at_champion(const State& s, const RulesetValues& v, Team team) {
    const Champion& foe = s.champions[1 - team];
    if (foe.alive == 0) {
        return std::nullopt;
    }
    Command c = order(CommandTag::CastOrb, team);
    c.pos = foe.pos;
    const Champion& me = s.champions[team];
    const ChampionStats stats = champion_level_stats(v, me.level);
    const bool ready = stats.orb_rank > 0 && me.mana >= stats.orb_mana && me.orb_ready_at <= s.tick * SUBTICKS_PER_TICK;
    return ready && distance(me.pos, foe.pos) <= static_cast<float>(v.orb_range) - 1.0f ? std::optional(c) : std::nullopt;
}

constexpr std::size_t DORANS_RING = 4;
constexpr std::size_t BOOTS = 3;
constexpr std::size_t LUDENS_ECHO = 7;
constexpr std::size_t NEEDLESSLY_LARGE_ROD = 6;
static_assert(ITEM_KEYS[DORANS_RING] == "dorans_ring" && ITEM_KEYS[BOOTS] == "boots" && ITEM_KEYS[LUDENS_ECHO] == "ludens_echo" &&
              ITEM_KEYS[NEEDLESSLY_LARGE_ROD] == "needlessly_large_rod");
constexpr std::array<std::size_t, 4> SHOPPING_LIST{DORANS_RING, LUDENS_ECHO, BOOTS, NEEDLESSLY_LARGE_ROD};

// `item`, or a part of it, or a part of a part: the first that fits and can be paid for.
std::optional<std::size_t> affordable_part(const RulesetValues& v, const ItemCounts& owned, std::int64_t gold, std::size_t item) {
    const Purchase whole = purchase(v, owned, item);
    if (whole.fits && whole.price <= gold) {
        return item;
    }
    // A part comes earlier in the list of items than the whole, so this ends.
    for (const std::int32_t part : {v.items[item].component_1, v.items[item].component_2}) {
        if (part != 0 && owned[static_cast<std::size_t>(part - 1)] == 0) {
            if (const std::optional<std::size_t> found = affordable_part(v, owned, gold, static_cast<std::size_t>(part - 1))) {
                return found;
            }
        }
    }
    return std::nullopt;
}

}  // namespace

std::optional<Command> shop(const State& state, const RulesetValues& v, Team team) {
    if (!at_shop(state, v, team)) {
        return std::nullopt;
    }
    const ItemCounts& owned = state.champions[team].items;
    for (const std::size_t item : SHOPPING_LIST) {
        if (owned[item] > 0) {
            continue;
        }
        const std::optional<std::size_t> next = affordable_part(v, owned, spendable_gold(state, v, team), item);
        if (!next) {
            return std::nullopt;  // it saves for this one
        }
        Command c = order(CommandTag::BuyItem, team);
        c.amount = static_cast<std::int32_t>(*next);
        return c;
    }
    return std::nullopt;
}

std::optional<Command> play(BotKind kind, const State& now, const State& seen, const RulesetValues& v, Team team) {
    const std::optional<Command> buys = kind == BotKind::Still ? std::nullopt : shop(now, v, team);
    return buys ? buys : decide(kind, seen, v, team);
}

std::optional<Command> decide(BotKind kind, const State& state, const RulesetValues& v, Team team) {
    const Champion& me = state.champions[team];
    if (me.alive == 0) {
        return std::nullopt;
    }
    // A cast takes no time and disturbs neither a walk nor a windup, so it goes first.
    if (kind == BotKind::Harasser) {
        if (const std::optional<Command> cast = cast_at_champion(state, v, team)) {
            return cast;
        }
    }
    // A windup is left to finish, except under a tower with nothing else to shoot.
    if (me.action == Action::WindingUp && (kind == BotKind::Still || kind == BotKind::Passive || !leave_tower(state, v, team))) {
        return std::nullopt;
    }
    switch (kind) {
        case BotKind::Still:
            return std::nullopt;
        case BotKind::Passive:
            return walk_to(me, team, own_tower_spot(v, team));
        case BotKind::LastHitter:
        case BotKind::Pusher:
        case BotKind::Harasser:
            if (const std::optional<Command> away = leave_tower(state, v, team)) {
                return away;
            }
            if (state.champions[team].order == Order::Move && tower_would_shoot(state, v, team, state.champions[team].pos)) {
                return std::nullopt;  // still walking out
            }
            return kind == BotKind::Pusher ? pusher(state, v, team) : last_hitter(state, v, team);
    }
    return std::nullopt;
}

}  // namespace lanesim::bots
