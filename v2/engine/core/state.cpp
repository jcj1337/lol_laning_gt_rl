#include "state.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>

#include "command.hpp"
#include "lane_world.hpp"
#include "phases.hpp"

namespace lanesim {
namespace {

// Byte for byte, so that a -0.0 left in an empty slot counts as not zero.
template <typename T>
bool is_zero(const T& value) {
    using Bytes = std::array<std::uint8_t, sizeof(T)>;
    return std::bit_cast<Bytes>(value) == Bytes{};
}

bool inside_lane(Vec2 pos, const RulesetValues& v) {
    return std::isfinite(pos.x) && std::isfinite(pos.y) && std::fabs(pos.x) <= static_cast<float>(v.lane_minion_spawn_x) &&
           std::fabs(pos.y) <= static_cast<float>(v.lane_half_width);
}

// Champions and the shots that follow them may also be between a spawn point and a fountain.
bool inside_field(Vec2 pos, const RulesetValues& v) {
    return std::isfinite(pos.x) && std::isfinite(pos.y) && std::fabs(pos.x) <= static_cast<float>(v.lane_fountain_x) &&
           std::fabs(pos.y) <= static_cast<float>(v.lane_half_width);
}

// No timer can lie further ahead than this: the last tick plus the longest duration.
constexpr std::uint64_t LATEST_TIME = std::uint64_t{MAX_TICK} * SUBTICKS_PER_TICK + std::uint64_t{MAX_DURATION_MS} * SUBTICKS_PER_MS;

// A reference is empty, or names a minion slot with a serial, or names a tower, or names
// the enemy champion.
bool is_valid_ref(EntityRef ref, bool may_be_tower) {
    if (ref.reserved != 0) {
        return false;
    }
    switch (ref.kind) {
        case RefKind::None:
            return ref.serial == 0 && ref.slot == 0;
        case RefKind::Minion:
            return ref.serial != 0 && ref.slot < MINIONS_PER_TEAM;
        case RefKind::Tower:
            return may_be_tower && ref.serial == 0 && ref.slot < TOWERS_PER_TEAM;
        case RefKind::Champion:
            return ref.serial == 0 && ref.slot == 0;
        case RefKind::Monster:
            return false;
    }
    return false;
}

// The fields every attacker has: what it is doing and its two attack timers.
bool is_valid_attack_state(Action action, std::uint32_t attack_ready_at, std::uint32_t windup_ends_at, std::uint8_t engaged) {
    if (engaged > 1 || attack_ready_at > LATEST_TIME || windup_ends_at > LATEST_TIME) {
        return false;
    }
    return action == Action::Free ? windup_ends_at == 0 : action == Action::WindingUp;
}

std::string_view minions_error(const State& state, const RulesetValues& v) {
    for (std::size_t team = 0; team < TEAMS; ++team) {
        const auto& slots = state.minions[team];
        for (std::size_t i = 0; i < slots.size(); ++i) {
            const Minion& m = slots[i];
            if (m.alive == 0) {
                if (!is_zero(m)) {
                    return "an empty minion slot is not zero";
                }
                continue;
            }
            if (m.alive != 1 || m.lane != 0 || m.leg != 0 || m.seen_by != 0 || static_cast<std::size_t>(m.kind) >= MINION_KINDS) {
                return "a minion has an invalid flag or kind";
            }
            if (m.serial == 0 || m.serial >= state.next_serial[team]) {
                return "a minion's serial was never issued";
            }
            if (!inside_lane(m.pos, v)) {
                return "a minion is outside the lane or its position is not a number";
            }
            if (m.hp < 1 || m.hp > minion_stats(v, m.kind, m.upgrades).max_hp) {
                return "a minion's HP is outside 1 to its maximum";
            }
            if (!is_valid_ref(m.target, true) || !is_valid_attack_state(m.action, m.attack_ready_at, m.windup_ends_at, m.engaged) ||
                m.retarget_at > LATEST_TIME || m.dies_at > LATEST_TIME) {
                return "a minion's target or timers are invalid";
            }
            // A windup is always an attack on something, and it ends no earlier than one
            // windup after time 0. The tick relies on both: cancelling a windup subtracts
            // its length from the end time.
            const std::uint32_t windup = static_cast<std::uint32_t>(kind_values(v, m.kind).attack_windup_ms) * SUBTICKS_PER_MS;
            if (m.action == Action::WindingUp && (m.target.kind == RefKind::None || m.windup_ends_at < windup)) {
                return "a minion is winding up with no target, or its windup ends before it could have begun";
            }
            for (std::size_t j = 0; j < i; ++j) {
                if (slots[j].alive == 1 && slots[j].serial == m.serial) {
                    return "two minions of one team share a serial";
                }
            }
        }
    }
    return {};
}

std::string_view towers_error(const State& state, const RulesetValues& v) {
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (std::size_t slot = 0; slot < TOWERS_PER_TEAM; ++slot) {
            const Tower& tower = state.towers[team][slot];
            if (tower.alive == 0) {
                // Only the outer tower can fall.
                if (slot != OUTER_TOWER || !is_zero(tower)) {
                    return "a fallen tower is not zero, or the inner tower has fallen";
                }
                continue;
            }
            if (tower.alive != 1 || tower.hp < 1 || tower.hp > v.tower_outer_hp) {
                return "a tower has an invalid flag or HP";
            }
            if (tower.ramp > v.tower_ramp_max_steps || tower.ramp_resets_at > LATEST_TIME || (tower.ramp == 0) != (tower.ramp_resets_at == 0)) {
                return "a tower's count of hits on a champion is invalid";
            }
            if (!is_valid_ref(tower.target, false) || !is_valid_attack_state(tower.action, tower.attack_ready_at, tower.windup_ends_at, tower.engaged)) {
                return "a tower's target or timers are invalid";
            }
            const std::uint32_t windup = static_cast<std::uint32_t>(v.tower_attack_windup_ms) * SUBTICKS_PER_MS;
            if (tower.action == Action::WindingUp && (tower.target.kind == RefKind::None || tower.windup_ends_at < windup)) {
                return "a tower is winding up with no target, or its windup ends before it could have begun";
            }
        }
    }
    return {};
}

std::string_view projectiles_error(const State& state, const RulesetValues& v) {
    for (const auto& slots : state.projectiles) {
        for (const Projectile& p : slots) {
            if (p.alive == 0) {
                if (!is_zero(p)) {
                    return "an empty projectile slot is not zero";
                }
                continue;
            }
            const bool known_source = p.source == ProjectileSource::Caster || p.source == ProjectileSource::Siege ||
                                      p.source == ProjectileSource::Tower || p.source == ProjectileSource::Champion;
            // No attacker has more attack damage than the largest maximum in the ruleset.
            const std::int32_t most_damage =
                std::max({v.melee_ad_max, v.caster_ad_max, v.siege_ad_max, v.tower_ad_max, v.tower_inner_ad_max,
                          champion_level_stats(v, CHAMPION_MAX_LEVEL).attack_damage});
            if (p.alive != 1 || p.champion != 0 || !known_source || p.attack_damage < 0 || p.attack_damage > most_damage ||
                p.began_at > LATEST_TIME || p.tower_slot >= TOWERS_PER_TEAM || (p.source != ProjectileSource::Tower && p.tower_slot != 0)) {
                return "a projectile has an invalid flag, source, damage or time";
            }
            // A tower shoots minions and champions. Any other shot may also be at a tower.
            if (!is_valid_ref(p.target, p.source != ProjectileSource::Tower) || p.target.kind == RefKind::None) {
                return "a projectile's target is invalid";
            }
            if (!inside_field(p.pos, v)) {
                return "a projectile is outside the lane or its position is not a number";
            }
        }
    }
    return {};
}

std::string_view champions_error(const State& state, const RulesetValues& v) {
    for (std::size_t team = 0; team < TEAMS; ++team) {
        const Champion& c = state.champions[team];
        if (c.alive > 1 || c.level < 1 || c.level > CHAMPION_MAX_LEVEL) {
            return "a champion has an invalid flag or level";
        }
        const ChampionStats stats = with_items(champion_level_stats(v, c.level), v, c.items);
        if (!inside_field(c.pos, v) || !inside_field(c.destination, v)) {
            return "a champion or its destination is outside the field, or not a number";
        }
        if (c.gold < 0 || c.xp < 0 || c.hp < 0 || c.hp > stats.max_hp || (c.alive == 1) != (c.hp > 0)) {
            return "a champion's HP, gold or experience is invalid";
        }
        if (c.attack_ready_at > LATEST_TIME || c.windup_began_at > c.windup_ends_at || c.windup_ends_at > LATEST_TIME ||
            c.respawn_at > LATEST_TIME || c.recall_ends_at > LATEST_TIME || c.fountain_heal_at > LATEST_TIME || c.help_until > LATEST_TIME ||
            c.champion_hit_at > now_subticks(state) || c.regen_carry >= 5 * TICKS_PER_SECOND) {
            return "a champion's timers are invalid";
        }
        if (c.mana < 0 || c.mana > stats.max_mana || c.mana_regen_carry >= 5 * TICKS_PER_SECOND || c.orb_ready_at > LATEST_TIME) {
            return "a champion's mana or cooldown is invalid";
        }
        std::int32_t owned = 0;
        for (std::size_t item = 0; item < ITEMS; ++item) {
            const std::int32_t most = v.items[item].most_owned;
            if (most != 0 && c.items[item] > most) {
                return "a champion owns more of an item than it may";
            }
            owned += c.items[item];
        }
        if (owned > v.economy_item_slots || c.gold_spent < 0 || spendable_gold(state, v, static_cast<Team>(team)) < 0) {
            return "a champion owns too many items, or has spent gold it never had";
        }
        if (!is_valid_ref(c.target, true)) {
            return "a champion's target is invalid";
        }
        // The order decides which of its fields are in use.
        const bool move = c.order == Order::Move;
        const bool attack = c.order == Order::Attack;
        const bool recall = c.order == Order::Recall;
        if (!(c.order == Order::None || move || attack || recall) || (!move && !is_zero(c.destination)) ||
            attack != (c.target.kind != RefKind::None) || recall != (c.recall_ends_at != 0)) {
            return "a champion's order does not match its fields";
        }
        const bool winding = c.action == Action::WindingUp;
        if ((!winding && c.action != Action::Free) || winding != (c.windup_ends_at != 0) || (winding && !attack) ||
            (!winding && c.windup_began_at != 0)) {
            return "a champion's attack state is invalid";
        }
        if (c.alive == 0 && (c.order != Order::None || winding || c.respawn_at == 0 || c.fountain_heal_at != 0 || c.help_until != 0 ||
                             c.champion_hit_at != 0 || c.regen_carry != 0 || c.mana != 0 || c.mana_regen_carry != 0)) {
            return "a dead champion still acts";
        }
        if (c.alive == 1 && c.respawn_at != 0) {
            return "a living champion waits to respawn";
        }
    }
    return {};
}

std::string_view areas_error(const State& state, const RulesetValues& v) {
    for (std::size_t team = 0; team < TEAMS; ++team) {
        const Area& area = state.areas[team];
        if (area.alive == 0) {
            if (!is_zero(area)) {
                return "an empty area is not zero";
            }
            continue;
        }
        if (area.alive != 1 || !inside_field(area.pos, v) || area.damage < 0 || area.damage > largest_orb_damage(v) || area.cast_at > now_subticks(state) ||
            area.lands_at > LATEST_TIME) {
            return "a marked area has an invalid flag, place, damage or time";
        }
        // Otherwise the next cast could find this area still there.
        if (area.lands_at + SUBTICKS_PER_TICK > state.champions[team].orb_ready_at) {
            return "a marked area lands after its caster can cast again";
        }
    }
    return {};
}

}  // namespace

State initial_state(const Ruleset& rules) {
    State s{};
    s.mechanics_version = MECHANICS_VERSION;
    s.ruleset_hash = rules.hash();
    s.next_serial = {1, 1};
    s.spawner.next_wave_due = static_cast<std::uint32_t>(rules.values().waves_first_spawn_ms) * SUBTICKS_PER_MS;
    for (auto& towers : s.towers) {
        for (Tower& tower : towers) {
            tower.hp = rules.values().tower_outer_hp;
            tower.alive = 1;
        }
    }
    for (std::size_t team = 0; team < TEAMS; ++team) {
        Champion& c = s.champions[team];
        const float x = static_cast<float>(rules.values().lane_fountain_x);
        c.pos = {team == 0 ? -x : x, 0.0f};
        const ChampionStats stats = champion_level_stats(rules.values(), 1);
        c.hp = stats.max_hp;
        c.mana = stats.max_mana;
        c.alive = 1;
        c.level = 1;
    }
    return s;
}

std::string_view state_error(const State& state, const Ruleset& rules) {
    const RulesetValues& v = rules.values();
    if (state.mechanics_version != MECHANICS_VERSION) {
        return "the state was made by a different mechanics version";
    }
    if (state.ruleset_hash != rules.hash()) {
        return "the state was made under a different ruleset";
    }
    if (state.tick > MAX_TICK) {
        return "the tick is beyond the limit";
    }
    if (static_cast<std::uint8_t>(state.failure) >= FAILURE_COUNT || state.reserved != std::array<std::uint8_t, 3>{}) {
        return "the failure field is invalid";
    }
    if (state.next_serial[0] == 0 || state.next_serial[1] == 0) {
        return "a serial counter is zero";
    }
    const WaveSpawner& w = state.spawner;
    const std::int32_t largest_wave = v.waves_melee_count + v.waves_caster_count + 1;
    if (w.wave_spawned > w.wave_size || w.wave_size > largest_wave || w.wave_has_siege > 1 || w.wave_melee > w.wave_size ||
        w.reserved != std::array<std::uint8_t, 3>{}) {
        return "the wave spawner is inconsistent";
    }
    if (const std::string_view error = champions_error(state, v); !error.empty()) {
        return error;
    }
    if (const std::string_view error = towers_error(state, v); !error.empty()) {
        return error;
    }
    if (const std::string_view error = projectiles_error(state, v); !error.empty()) {
        return error;
    }
    if (const std::string_view error = areas_error(state, v); !error.empty()) {
        return error;
    }
    return minions_error(state, v);
}

State mirrored(const State& state) {
    State out = state;
    out.next_serial = {state.next_serial[1], state.next_serial[0]};
    out.towers = {state.towers[1], state.towers[0]};
    out.minions = {state.minions[1], state.minions[0]};
    out.projectiles = {state.projectiles[1], state.projectiles[0]};
    out.champions = {state.champions[1], state.champions[0]};
    out.areas = {state.areas[1], state.areas[0]};
    for (Area& area : out.areas) {
        if (area.alive == 1) {
            area.pos = {-area.pos.x, -area.pos.y};
        }
    }
    for (Champion& c : out.champions) {
        c.pos = {-c.pos.x, -c.pos.y};
        if (c.order == Order::Move) {
            c.destination = {-c.destination.x, -c.destination.y};
        }
    }
    // A reference names a unit of the other team by slot and serial, and both survive the
    // swap unchanged. Only positions change.
    for (auto& slots : out.minions) {
        for (Minion& m : slots) {
            if (m.alive == 1) {
                m.pos = {-m.pos.x, -m.pos.y};
            }
        }
    }
    for (auto& slots : out.projectiles) {
        for (Projectile& p : slots) {
            if (p.alive == 1) {
                p.pos = {-p.pos.x, -p.pos.y};
            }
        }
    }
    return out;
}

std::int64_t spendable_gold(const State& state, const RulesetValues& v, Team team) {
    const Champion& c = state.champions[team];
    return given_gold(v, now_subticks(state)) + c.gold - c.gold_spent;
}

bool at_shop(const State& state, const RulesetValues& v, Team team) {
    const Champion& c = state.champions[team];
    const float x = static_cast<float>(v.lane_fountain_x);
    const float r = static_cast<float>(v.lane_fountain_radius);
    return c.alive == 0 || distance_squared(c.pos, {team == 0 ? -x : x, 0.0f}) <= r * r;
}

// The living unit an Attack command names, or an empty reference.
EntityRef command_target(const State& s, const Command& command) {
    const Team enemy = enemy_of(command.team);
    if (command.target_kind == RefKind::Minion) {
        for (std::size_t slot = 0; slot < MINIONS_PER_TEAM; ++slot) {
            const Minion& m = s.minions[enemy][slot];
            if (m.alive == 1 && m.serial == command.serial) {
                return {.serial = m.serial, .kind = RefKind::Minion, .slot = static_cast<std::uint8_t>(slot), .reserved = 0};
            }
        }
        return {};
    }
    if (command.target_kind == RefKind::Tower && command.serial < TOWERS_PER_TEAM && tower_is_exposed(s, enemy, command.serial)) {
        return {.serial = 0, .kind = RefKind::Tower, .slot = static_cast<std::uint8_t>(command.serial), .reserved = 0};
    }
    if (command.target_kind == RefKind::Champion && command.serial == 0 && s.champions[enemy].alive == 1) {
        return {.serial = 0, .kind = RefKind::Champion, .slot = 0, .reserved = 0};
    }
    return {};
}

namespace {

// The check of the commands that act on a champion.
std::string_view champion_command_error(const Command& command, const Ruleset& rules, const State& state) {
    const bool casts = command.tag == CommandTag::CastOrb;
    const bool has_pos = command.tag == CommandTag::Move || command.tag == CommandTag::PlaceChampion || casts;
    const bool buys = command.tag == CommandTag::BuyItem;
    const bool has_amount = command.tag == CommandTag::SetChampionLevel || buys;
    const bool has_target = command.tag == CommandTag::Attack;
    if (command.kind != MinionKind::Melee || (!has_pos && !is_zero(command.pos)) || (!has_amount && command.amount != 0) ||
        (!has_target && (command.target_kind != RefKind::None || command.serial != 0))) {
        return "a command on a champion carries fields it does not use";
    }
    if (state.champions[command.team].alive == 0 && !buys) {
        return "a command names a champion that is dead";
    }
    if (has_pos && !inside_field(command.pos, rules.values())) {
        return "a command sends or places a champion outside the field";
    }
    if (casts) {
        const Champion& c = state.champions[command.team];
        const ChampionStats stats = with_items(champion_level_stats(rules.values(), c.level), rules.values(), c.items);
        const float range = static_cast<float>(rules.values().orb_range);
        if (stats.orb_rank == 0) {
            return "a champion casts an ability it has not learned";
        }
        if (c.orb_ready_at > now_subticks(state)) {
            return "a champion casts an ability that is on cooldown";
        }
        if (c.mana < stats.orb_mana) {
            return "a champion casts an ability it has no mana for";
        }
        if (distance_squared(c.pos, command.pos) > range * range) {
            return "a champion casts at a point out of range";
        }
    }
    if (buys) {
        if (command.amount < 0 || command.amount >= static_cast<std::int32_t>(ITEMS)) {
            return "a champion buys an item that does not exist";
        }
        if (!at_shop(state, rules.values(), command.team)) {
            return "a champion buys away from its fountain";
        }
        const Purchase bought = purchase(rules.values(), state.champions[command.team].items, static_cast<std::size_t>(command.amount));
        if (!bought.fits) {
            return "a champion has no room for the item";
        }
        if (bought.price > spendable_gold(state, rules.values(), command.team)) {
            return "a champion cannot pay for the item";
        }
    }
    if (command.tag == CommandTag::SetChampionLevel && (command.amount < 1 || command.amount > CHAMPION_MAX_LEVEL)) {
        return "a command sets a champion level that does not exist";
    }
    if (has_target && command_target(state, command).kind == RefKind::None) {
        return "an attack names a target that is not alive or cannot be attacked";
    }
    return {};
}

}  // namespace

std::string_view command_error(const Command& command, const Ruleset& rules, const State& state) {
    if (command.team >= TEAMS) {
        return "a command names a team that does not exist";
    }
    if (is_champion_order(command.tag) || command.tag == CommandTag::PlaceChampion || command.tag == CommandTag::SetChampionLevel) {
        return champion_command_error(command, rules, state);
    }
    if (command.target_kind != RefKind::None) {
        return "a command on a minion carries fields it does not use";
    }
    if (command.tag == CommandTag::PlaceMinion) {
        if (static_cast<std::size_t>(command.kind) >= MINION_KINDS || command.serial != 0 || command.amount != 0) {
            return "a placement names a minion kind that does not exist, or carries fields it does not use";
        }
        if (!inside_lane(command.pos, rules.values())) {
            return "a command places a minion outside the lane";
        }
        return {};
    }
    if (command.tag != CommandTag::RemoveMinion && command.tag != CommandTag::DamageMinion) {
        return "unknown command";
    }
    if (command.kind != MinionKind::Melee || !is_zero(command.pos)) {
        return "a command on a minion carries fields it does not use";
    }
    if (command.tag == CommandTag::RemoveMinion ? command.amount != 0 : command.amount < 1) {
        return "a removal carries an amount, or a damage command has none";
    }
    for (const Minion& m : state.minions[command.team]) {
        if (m.alive == 1 && m.serial == command.serial) {
            return {};
        }
    }
    return "a command names a minion that is not alive";
}

}  // namespace lanesim
