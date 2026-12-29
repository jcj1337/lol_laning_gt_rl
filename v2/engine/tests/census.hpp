// Checks a running game from outside: counts every minion that was ever created, and
// times every attack. The tests feed it the state before and after each step.
#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "command.hpp"
#include "game.hpp"

namespace support {

class Census {
public:
    explicit Census(const lanesim::Ruleset& rules) : values_(rules.values()) {}

    // The first thing wrong with the step from `before` to `after`, or an empty text.
    std::string check_step(const lanesim::State& before, const lanesim::State& after, std::span<const lanesim::Command> commands,
                           lanesim::StepResult result) {
        using namespace lanesim;
        for (std::size_t team = 0; team < TEAMS; ++team) {
            const std::vector<std::uint32_t> were = serials(before, team);
            const std::vector<std::uint32_t> are = serials(after, team);
            for (const std::uint32_t serial : are) {
                const bool is_new = serial >= before.next_serial[team];
                if (!is_new && !contains(were, serial)) {
                    return "a minion that had gone is back";
                }
            }
            // A minion dies in the step that creates it only when it appears where an enemy Orb
            // lands in that step. No attack is aimed at it yet.
            const Area& area = before.areas[1 - team];
            const bool orb_lands = area.alive == 1 && area.lands_at <= before.tick * SUBTICKS_PER_TICK;
            for (std::uint32_t serial = before.next_serial[team]; serial < after.next_serial[team]; ++serial) {
                if (contains(are, serial)) {
                    continue;
                }
                if (!orb_lands) {
                    return "a minion was created and is not on the lane";
                }
                departed_ += 1;
            }
            for (const std::uint32_t serial : were) {
                if (contains(are, serial)) {
                    continue;
                }
                departed_ += 1;
                // A step that failed stopped before any fighting, so only a command can have
                // taken a minion away.
                if (result == StepResult::Failed && !named_by(commands, team, serial)) {
                    return "a minion vanished in a step that failed";
                }
            }
        }
        if (result != StepResult::Advanced) {
            return {};
        }
        // A champion never loses gold or experience, and it is credited with no more minions
        // than the enemy lost in this step.
        for (std::size_t team = 0; team < TEAMS; ++team) {
            const Champion& was = before.champions[team];
            const Champion& is = after.champions[team];
            const std::size_t enemy_gone = serials(before, 1 - team).size() + (after.next_serial[1 - team] - before.next_serial[1 - team]) -
                                           serials(after, 1 - team).size();
            if (is.gold < was.gold || is.xp < was.xp || is.level < was.level || is.creep_score < was.creep_score ||
                is.creep_score - was.creep_score > enemy_gone) {
                return "a champion lost gold, experience or a level, or was credited with a minion that did not die";
            }
            if ((is.gold > was.gold) != (is.creep_score > was.creep_score || is.kills > was.kills)) {
                return "a champion was paid without a kill, or killed without pay";
            }
            // An attack is released when the windup ends in a launch. The next one comes no
            // sooner than one attack period later, less the tick a release is rounded to.
            const bool launched = was.action == Action::WindingUp && is.action == Action::Free && is.attack_ready_at == was.attack_ready_at &&
                                  was.alive == 1 && is.alive == 1 && was.windup_ends_at <= before.tick * SUBTICKS_PER_TICK;
            if (launched) {
                champion_attacks_timed_ += 1;
                const std::uint32_t period = champion_level_stats(values_, is.level).attack_period;
                if (champion_launched_[team] && (before.tick - champion_last_launch_[team] + 1) * SUBTICKS_PER_TICK <= period) {
                    return "a champion attacked faster than its attack speed";
                }
                champion_launched_[team] = true;
                champion_last_launch_[team] = before.tick;
            }
        }
        return check_attack_rates(before, after);
    }

    std::uint64_t champion_attacks_timed() const { return champion_attacks_timed_; }

    // Every minion ever created is on the lane or was seen to leave it.
    bool everyone_accounted_for(const lanesim::State& state) const {
        const std::uint64_t created = std::uint64_t{state.next_serial[0]} - 1 + state.next_serial[1] - 1;
        return created == serials(state, 0).size() + serials(state, 1).size() + departed_;
    }

    std::uint64_t departed() const { return departed_; }
    std::uint64_t attacks_timed() const { return attacks_timed_; }

private:
    struct AttackRecord {
        std::uint32_t first_tick = 0;
        std::uint64_t count = 0;
    };

    static std::vector<std::uint32_t> serials(const lanesim::State& state, std::size_t team) {
        std::vector<std::uint32_t> out;
        for (const lanesim::Minion& m : state.minions[team]) {
            if (m.alive == 1) {
                out.push_back(m.serial);
            }
        }
        return out;
    }

    static bool contains(const std::vector<std::uint32_t>& list, std::uint32_t serial) {
        for (const std::uint32_t s : list) {
            if (s == serial) {
                return true;
            }
        }
        return false;
    }

    static bool named_by(std::span<const lanesim::Command> commands, std::size_t team, std::uint32_t serial) {
        for (const lanesim::Command& c : commands) {
            const bool on_minion = c.tag == lanesim::CommandTag::RemoveMinion || c.tag == lanesim::CommandTag::DamageMinion;
            if (on_minion && c.team == team && c.serial == serial) {
                return true;
            }
        }
        return false;
    }

    // A unit released an attack (a hit or a launch) when its windup ended and its attack
    // timer stayed where it was. A cancelled windup gives the timer back instead.
    template <typename Unit>
    static bool released(const Unit& before, const Unit& after) {
        return before.action == lanesim::Action::WindingUp && after.action == lanesim::Action::Free &&
               after.attack_ready_at == before.attack_ready_at;
    }

    // No unit attacks faster than its attack speed: n attacks after the first take at
    // least n attack periods, less the one tick a release is rounded to.
    bool too_fast(AttackRecord& record, std::uint32_t tick, std::int32_t period_ms) {
        attacks_timed_ += 1;
        if (record.count == 0) {
            record.first_tick = tick;
        }
        const std::uint64_t taken = std::uint64_t{tick - record.first_tick} * lanesim::SUBTICKS_PER_TICK;
        const std::uint64_t needed = record.count * static_cast<std::uint64_t>(period_ms) * lanesim::SUBTICKS_PER_MS;
        record.count += 1;
        return taken + lanesim::SUBTICKS_PER_TICK <= needed;
    }

    std::string check_attack_rates(const lanesim::State& before, const lanesim::State& after) {
        using namespace lanesim;
        for (std::size_t team = 0; team < TEAMS; ++team) {
            for (std::size_t i = 0; i < MINIONS_PER_TEAM; ++i) {
                const Minion& was = before.minions[team][i];
                const Minion& is = after.minions[team][i];
                if (was.alive == 1 && is.alive == 1 && was.serial == is.serial && released(was, is)) {
                    const std::int32_t period = kind_values(values_, is.kind).attack_period_ms;
                    if (too_fast(minion_attacks_[{team, is.serial}], before.tick, period)) {
                        return "a minion attacked faster than its attack speed";
                    }
                }
            }
            for (std::size_t slot = 0; slot < TOWERS_PER_TEAM; ++slot) {
                const Tower& was = before.towers[team][slot];
                const Tower& is = after.towers[team][slot];
                if (was.alive == 1 && is.alive == 1 && released(was, is) &&
                    too_fast(tower_attacks_[team][slot], before.tick, values_.tower_attack_period_ms)) {
                    return "a tower attacked faster than its attack speed";
                }
            }
        }
        return {};
    }

    lanesim::RulesetValues values_;
    std::uint64_t departed_ = 0;
    std::uint64_t attacks_timed_ = 0;
    std::uint64_t champion_attacks_timed_ = 0;
    std::array<bool, lanesim::TEAMS> champion_launched_{};
    std::array<std::uint32_t, lanesim::TEAMS> champion_last_launch_{};
    std::map<std::pair<std::size_t, std::uint32_t>, AttackRecord> minion_attacks_;
    std::array<std::array<AttackRecord, lanesim::TOWERS_PER_TEAM>, lanesim::TEAMS> tower_attacks_{};
};

}  // namespace support
