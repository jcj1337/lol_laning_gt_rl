#include "state.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>

#include "command.hpp"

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

// No timer can lie further ahead than this: the last tick plus the longest duration.
constexpr std::uint64_t LATEST_TIME = std::uint64_t{MAX_TICK} * SUBTICKS_PER_TICK + std::uint64_t{MAX_DURATION_MS} * SUBTICKS_PER_MS;

// A reference is empty, or names a minion slot with a serial, or names a tower.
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
            if (m.alive != 1 || m.reserved != std::array<std::uint8_t, 3>{} || static_cast<std::size_t>(m.kind) >= MINION_KINDS) {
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
            if (tower.alive != 1 || tower.reserved != 0 || tower.hp < 1 || tower.hp > v.tower_outer_hp) {
                return "a tower has an invalid flag or HP";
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
                                      p.source == ProjectileSource::Tower;
            // No attacker has more attack damage than the largest maximum in the ruleset.
            const std::int32_t most_damage = std::max(v.melee_ad_max, std::max(v.caster_ad_max, v.siege_ad_max));
            if (p.alive != 1 || p.reserved != 0 || !known_source || p.attack_damage < 0 || p.attack_damage > most_damage) {
                return "a projectile has an invalid flag, source or damage";
            }
            // A tower shoots minions only. A minion's shot may be at a minion or at a tower.
            if (!is_valid_ref(p.target, p.source != ProjectileSource::Tower) || p.target.kind == RefKind::None) {
                return "a projectile's target is invalid";
            }
            if (!inside_lane(p.pos, v)) {
                return "a projectile is outside the lane or its position is not a number";
            }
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
    if (const std::string_view error = towers_error(state, v); !error.empty()) {
        return error;
    }
    if (const std::string_view error = projectiles_error(state, v); !error.empty()) {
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

const Minion* find_minion(const State& state, Team team, EntityRef ref) {
    if (ref.kind != RefKind::Minion) {
        return nullptr;
    }
    const Minion& m = state.minions[team][ref.slot];
    return m.alive == 1 && m.serial == ref.serial ? &m : nullptr;
}

std::string_view command_error(const Command& command, const Ruleset& rules, const State& state) {
    if (command.team >= TEAMS || command.reserved != 0) {
        return "a command names a team that does not exist";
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
