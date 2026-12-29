// The scripted scene: a random generator with a fixed algorithm and the commands it picks.
// The golden digest test, the replay tool and the benchmark all play this scene.
#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include "command.hpp"
#include "state.hpp"

namespace support {

// A small random generator with a fixed algorithm (SplitMix64). The standard library's
// distributions give different numbers on different platforms, and the tests must not.
class Rng {
public:
    explicit Rng(std::uint64_t seed) : state_(seed) {}

    std::uint64_t next() {
        state_ += 0x9E3779B97F4A7C15u;
        std::uint64_t z = state_;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9u;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBu;
        return z ^ (z >> 31);
    }

    // A whole number from `low` to `high`, both included.
    std::int32_t between(std::int32_t low, std::int32_t high) {
        const std::uint64_t width = static_cast<std::uint64_t>(high - low) + 1;
        return low + static_cast<std::int32_t>(next() % width);
    }

private:
    std::uint64_t state_;
};

inline lanesim::Command place(lanesim::Team team, lanesim::MinionKind kind, float x, float y) {
    return {.tag = lanesim::CommandTag::PlaceMinion, .team = team, .kind = kind, .target_kind = lanesim::RefKind::None, .pos = {x, y}, .serial = 0, .amount = 0};
}

inline lanesim::Command remove(lanesim::Team team, std::uint32_t serial) {
    return {.tag = lanesim::CommandTag::RemoveMinion, .team = team, .kind = lanesim::MinionKind::Melee, .target_kind = lanesim::RefKind::None, .pos = {0.0f, 0.0f}, .serial = serial, .amount = 0};
}

// `amount` is in hundredths of a hit point.
inline lanesim::Command damage(lanesim::Team team, std::uint32_t serial, std::int32_t amount) {
    return {.tag = lanesim::CommandTag::DamageMinion, .team = team, .kind = lanesim::MinionKind::Melee, .target_kind = lanesim::RefKind::None, .pos = {0.0f, 0.0f}, .serial = serial, .amount = amount};
}

// A command on `team`'s champion with every unused field at zero.
inline lanesim::Command champion_command(lanesim::CommandTag tag, lanesim::Team team) {
    return {.tag = tag, .team = team, .kind = lanesim::MinionKind::Melee, .target_kind = lanesim::RefKind::None, .pos = {0.0f, 0.0f}, .serial = 0, .amount = 0};
}

inline lanesim::Command move(lanesim::Team team, float x, float y) {
    lanesim::Command c = champion_command(lanesim::CommandTag::Move, team);
    c.pos = {x, y};
    return c;
}

// An attack by `team`'s champion on the enemy minion with this serial.
inline lanesim::Command attack_minion(lanesim::Team team, std::uint32_t serial) {
    lanesim::Command c = champion_command(lanesim::CommandTag::Attack, team);
    c.target_kind = lanesim::RefKind::Minion;
    c.serial = serial;
    return c;
}

inline lanesim::Command attack_tower(lanesim::Team team, std::size_t slot) {
    lanesim::Command c = champion_command(lanesim::CommandTag::Attack, team);
    c.target_kind = lanesim::RefKind::Tower;
    c.serial = static_cast<std::uint32_t>(slot);
    return c;
}

inline lanesim::Command attack_champion(lanesim::Team team) {
    lanesim::Command c = champion_command(lanesim::CommandTag::Attack, team);
    c.target_kind = lanesim::RefKind::Champion;
    return c;
}

inline lanesim::Command stop(lanesim::Team team) { return champion_command(lanesim::CommandTag::Stop, team); }
inline lanesim::Command recall(lanesim::Team team) { return champion_command(lanesim::CommandTag::Recall, team); }

inline lanesim::Command cast_orb(lanesim::Team team, float x, float y) {
    lanesim::Command c = champion_command(lanesim::CommandTag::CastOrb, team);
    c.pos = {x, y};
    return c;
}

inline lanesim::Command buy(lanesim::Team team, std::int32_t item) {
    lanesim::Command c = champion_command(lanesim::CommandTag::BuyItem, team);
    c.amount = item;
    return c;
}

inline lanesim::Command place_champion(lanesim::Team team, float x, float y) {
    lanesim::Command c = champion_command(lanesim::CommandTag::PlaceChampion, team);
    c.pos = {x, y};
    return c;
}

inline lanesim::Command set_level(lanesim::Team team, std::int32_t level) {
    lanesim::Command c = champion_command(lanesim::CommandTag::SetChampionLevel, team);
    c.amount = level;
    return c;
}

// The same command for the other team, seen in the mirror. A command that carries no
// position keeps its plain zero.
inline lanesim::Command mirrored_command(const lanesim::Command& c) {
    lanesim::Command out = c;
    out.team = static_cast<lanesim::Team>(1 - c.team);
    if (c.tag == lanesim::CommandTag::PlaceMinion || c.tag == lanesim::CommandTag::Move || c.tag == lanesim::CommandTag::PlaceChampion ||
        c.tag == lanesim::CommandTag::CastOrb) {
        out.pos = {-c.pos.x, -c.pos.y};
    }
    return out;
}

// A random placement on a grid of eighths, so that the same numbers come out of every
// compiler. The default bounds lie inside the standard lane.
inline lanesim::Command random_place(Rng& rng, std::int32_t max_x = 7600, std::int32_t max_y = 600) {
    const auto team = static_cast<lanesim::Team>(rng.between(0, 1));
    const auto kind = static_cast<lanesim::MinionKind>(rng.between(0, 2));
    const float x = static_cast<float>(rng.between(-max_x * 8, max_x * 8)) / 8.0f;
    const float y = static_cast<float>(rng.between(-max_y * 8, max_y * 8)) / 8.0f;
    return place(team, kind, x, y);
}

// The serial of one of a random team's living minions, or 0 when that team has none.
inline std::uint32_t random_living_serial(Rng& rng, const lanesim::State& state, lanesim::Team team) {
    std::int32_t living = 0;
    for (const lanesim::Minion& m : state.minions[team]) {
        living += m.alive;
    }
    if (living == 0) {
        return 0;
    }
    std::int32_t skip = rng.between(0, living - 1);
    for (const lanesim::Minion& m : state.minions[team]) {
        if (m.alive == 1) {
            if (skip == 0) {
                return m.serial;
            }
            skip -= 1;
        }
    }
    return 0;
}

// A removal of a random living minion, or a hit on one for up to 300 HP. Empty when the
// team it picked has no minion.
inline std::vector<lanesim::Command> random_hand_tool(Rng& rng, const lanesim::State& state) {
    const auto team = static_cast<lanesim::Team>(rng.between(0, 1));
    const bool removes = rng.between(0, 1) == 0;
    const std::int32_t amount = rng.between(1, 30'000);
    const std::uint32_t serial = random_living_serial(rng, state, team);
    if (serial == 0) {
        return {};
    }
    return {removes ? remove(team, serial) : damage(team, serial, amount)};
}

// The purchase of an item, or nothing when the champion cannot make it under the standard
// ruleset. The gold is a little less than it has, and the price is the one without parts.
inline std::vector<lanesim::Command> random_purchase(const lanesim::State& state, lanesim::Team team, std::int32_t item) {
    constexpr std::array<std::int32_t, lanesim::ITEMS> COSTS{40'000, 30'000, 40'000, 30'000, 40'000, 120'000, 120'000, 275'000};
    constexpr std::array<bool, lanesim::ITEMS> ONLY_ONE{false, false, false, true, true, false, false, true};
    const lanesim::Champion& me = state.champions[team];
    const auto place = static_cast<std::size_t>(item);
    const std::int64_t steady = std::int64_t{state.tick > 1950 ? state.tick - 1950 : 0} * 68 / 10;
    const std::int64_t gold = 50'000 + steady + me.gold - me.gold_spent;
    std::int32_t owned = 0;
    for (const std::uint8_t count : me.items) {
        owned += count;
    }
    const float from_fountain = me.pos.x - (team == 0 ? -9800.0f : 9800.0f);
    const bool shops = me.alive == 0 || (from_fountain > -900.0f && from_fountain < 900.0f && me.pos.y > -10.0f && me.pos.y < 10.0f);
    if (!shops || owned >= 6 || COSTS[place] > gold || (ONLY_ONE[place] && me.items[place] > 0)) {
        return {};
    }
    return {buy(team, item)};
}

// A random order for one team's living champion: mostly a walk to a point near the middle of
// the lane, an attack on a living enemy unit or a cast, now and then a stop, a recall or a
// purchase. Empty when the champion it picked cannot carry out the order it picked.
inline std::vector<lanesim::Command> random_champion_order(Rng& rng, const lanesim::State& state, std::int32_t max_x = 2600, std::int32_t max_y = 500) {
    const auto team = static_cast<lanesim::Team>(rng.between(0, 1));
    const std::int32_t choice = rng.between(0, 30);
    const std::int32_t item = rng.between(0, static_cast<std::int32_t>(lanesim::ITEMS) - 1);
    const float x = static_cast<float>(rng.between(-max_x * 8, max_x * 8)) / 8.0f;
    const float y = static_cast<float>(rng.between(-max_y * 8, max_y * 8)) / 8.0f;
    const std::uint32_t serial = random_living_serial(rng, state, static_cast<lanesim::Team>(1 - team));
    if (choice >= 28 || state.champions[team].alive == 0) {
        return random_purchase(state, team, item);
    }
    if (choice < 8) {
        return {move(team, x, y)};
    }
    if (choice < 15) {
        if (serial == 0) {
            return {};
        }
        return {attack_minion(team, serial)};
    }
    if (choice < 17) {
        if (state.champions[1 - team].alive == 0) {
            return {};
        }
        return {attack_champion(team)};
    }
    if (choice == 17) {
        return {attack_tower(team, state.towers[1 - team][lanesim::OUTER_TOWER].alive == 1 ? lanesim::OUTER_TOWER : lanesim::INNER_TOWER)};
    }
    if (choice >= 20) {
        const lanesim::Champion& me = state.champions[team];
        const float cast_x = me.pos.x + x / 5.0f;
        const float cast_y = me.pos.y + y;
        const float dx = cast_x - me.pos.x;
        const float dy = cast_y - me.pos.y;
        // Within the standard ruleset's range, field and largest cost.
        const bool fits = dx * dx + dy * dy < 790.0f * 790.0f && cast_y > -600.0f && cast_y < 600.0f && cast_x > -9000.0f && cast_x < 9000.0f;
        if (!fits || me.mana < 6000 || me.orb_ready_at > state.tick * lanesim::SUBTICKS_PER_TICK) {
            return {};
        }
        return {cast_orb(team, cast_x, cast_y)};
    }
    return {choice == 18 ? stop(team) : recall(team)};
}

// The engine refuses a step in which a champion attacks a minion that a hand tool takes
// away. A random scene can draw that pair, so the attack is left out.
inline void drop_attacks_on_tooled_minions(std::vector<lanesim::Command>& commands) {
    std::vector<lanesim::Command> kept;
    for (const lanesim::Command& c : commands) {
        bool tooled = false;
        for (const lanesim::Command& tool : commands) {
            const bool is_tool = tool.tag == lanesim::CommandTag::RemoveMinion || tool.tag == lanesim::CommandTag::DamageMinion;
            tooled = tooled || (is_tool && tool.team != c.team && tool.serial == c.serial);
        }
        if (!(c.tag == lanesim::CommandTag::Attack && c.target_kind == lanesim::RefKind::Minion && tooled)) {
            kept.push_back(c);
        }
    }
    commands = std::move(kept);
}

// The commands of the scripted scene for the tick that `state` is about to play: now and
// then one to three random placements, now and then the hand tool on one minion, and now
// and then an order for one of the two champions, which start beside their outer towers.
inline std::vector<lanesim::Command> scene_commands(Rng& rng, const lanesim::State& state) {
    std::vector<lanesim::Command> commands;
    if (state.tick == 0) {
        commands.push_back(place_champion(0, -1800.0f, 0.0f));
        commands.push_back(place_champion(1, 1800.0f, 0.0f));
    }
    if (rng.between(0, 24) == 0) {
        for (const lanesim::Command& c : random_champion_order(rng, state)) {
            commands.push_back(c);
        }
    }
    if (rng.between(0, 119) == 0) {
        const std::int32_t count = rng.between(1, 3);
        for (std::int32_t i = 0; i < count; ++i) {
            commands.push_back(random_place(rng));
        }
    }
    if (rng.between(0, 149) == 0) {
        for (const lanesim::Command& c : random_hand_tool(rng, state)) {
            commands.push_back(c);
        }
    }
    drop_attacks_on_tooled_minions(commands);
    return commands;
}

}  // namespace support
