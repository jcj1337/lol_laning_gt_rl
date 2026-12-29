#include "rift_record.hpp"

#include <algorithm>

namespace lanesim::env {
namespace {

// Puts numbers into a row one after the other, so that the order here is the order of the names.
class RowWriter {
public:
    explicit RowWriter(std::span<double> row) : row_(row) {}
    template <typename Number>
    void put(Number value) {
        row_[at_] = static_cast<double>(value);
        at_ += 1;
    }
    template <typename Number>
    void put_hundredths(Number value) {
        row_[at_] = static_cast<double>(value) / HP_SCALE;
        at_ += 1;
    }

private:
    std::span<double> row_;
    std::size_t at_ = 0;
};

}  // namespace

void write_champion_row(const RiftState& s, const RiftTuning& t, Team team, std::size_t i, ChampionRow row) {
    const Champion& c = s.champions[team][i];
    const Fighter& f = s.fighters[team][i];
    const Ledger& ledger = f.ledger;
    const ChampionStats stats = stats_of(s, t, team, i);
    RowWriter out(row);
    out.put(f.present);
    out.put(c.alive);
    out.put(c.level);
    out.put(c.pos.x);
    out.put(c.pos.y);
    out.put_hundredths(c.hp);
    out.put_hundredths(stats.max_hp);
    out.put_hundredths(c.mana);
    out.put_hundredths(stats.max_mana);
    out.put_hundredths(spendable_gold(s, t.values, team, i));
    out.put_hundredths(c.xp);
    out.put_hundredths(c.gold);
    out.put_hundredths(c.gold_spent);
    for (const GoldSource source : {GoldSource::Minions, GoldSource::Monsters, GoldSource::Kills, GoldSource::Assists, GoldSource::Structures, GoldSource::Income}) {
        out.put_hundredths(ledger.gold[static_cast<std::size_t>(source)]);
    }
    out.put(c.creep_score);
    out.put(ledger.monsters);
    out.put(ledger.large_monsters);
    out.put(ledger.epic_monsters);
    out.put(c.kills);
    out.put(ledger.deaths);
    out.put(ledger.assists);
    out.put(ledger.structures);
    out.put(ledger.wards);
    for (const DamageTo target : {DamageTo::Champions, DamageTo::Minions, DamageTo::Monsters, DamageTo::Structures}) {
        out.put_hundredths(ledger.damage[static_cast<std::size_t>(target)]);
    }
    out.put_hundredths(ledger.damage_taken);
    out.put_hundredths(ledger.healed);
}

void write_team_row(const RiftState& s, const RiftTuning& t, Team team, TeamRow row) {
    // The classes of structures: outer, inner and inhibitor towers, Nexus towers, inhibitors, the Nexus.
    std::array<double, 6> standing{};
    std::array<double, 6> hp{};
    for (std::size_t slot = 0; slot < STRUCTURES; ++slot) {
        const Tower& tower = s.towers[team][slot];
        const std::size_t group = slot < LANE_TOWERS ? slot % 3 : slot < FIRST_INHIBITOR ? 3 : slot < NEXUS ? 4 : 5;
        if (tower.alive == 1) {
            standing[group] += 1.0;
            hp[group] += static_cast<double>(tower.hp) / static_cast<double>(structure_max_hp(t, slot));
        }
    }
    const Side& side = s.sides[team];
    RowWriter out(row);
    out.put(static_cast<double>(s.tick) / TICKS_PER_SECOND);
    out.put(s.winner == team + 1 ? 1 : 0);
    out.put(s.winner != 0 ? 1 : 0);
    out.put(side.kills);
    out.put(side.towers_taken);
    int plates = 0;
    for (const std::uint8_t lost : side.plates) {
        plates += lost;
    }
    out.put(plates);
    for (const double n : standing) {
        out.put(n);
    }
    for (const double share : hp) {
        out.put(share);
    }
    int dragons = 0;
    for (const std::uint8_t n : side.dragons) {
        dragons += n;
    }
    out.put(dragons);
    out.put(side.soul == Element::None ? 0 : 1);
    out.put(side.elders);
    out.put(side.grubs);
    out.put(side.heralds);
    out.put(side.barons);
    int buffs = 0;
    for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
        buffs += s.champions[team][i].alive == 1 && s.fighters[team][i].baron_until > now_subticks(s) ? 1 : 0;
    }
    out.put(buffs);
    out.put(std::count_if(s.minions[team].begin(), s.minions[team].end(), [](const Minion& m) { return m.alive == 1; }));
    out.put(std::count_if(s.wards[team].begin(), s.wards[team].begin() + FIRST_SHRINE, [](const Ward& w) { return w.alive == 1; }));
}

}  // namespace lanesim::env
