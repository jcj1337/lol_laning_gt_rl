#include "rift_observation.hpp"

#include <algorithm>
#include <cmath>

namespace lanesim::env {
namespace {

enum Section : std::uint8_t { CLOCK, SELF, OWN_ITEMS, CHAMPION_LIST, STRUCTURE_LIST, CAMP_LIST, PIT, TEAM_LIST, OWN_LANES, ENEMY_LANES, UNITS, ALLY_MINIONS, MARKED, WARD_LIST };

float distance(Vec2 a, Vec2 b) { return std::sqrt(distance_squared(a, b)); }

// The map as one team looks at it.
struct Facing {
    Team team;
    Vec2 turn(Vec2 p) const { return team == 0 ? p : Vec2{0.0f - p.x, 0.0f - p.y}; }
    std::size_t lane(std::size_t l) const { return team == 0 ? l : LANE_COUNT - 1 - l; }
    std::size_t structure(std::size_t slot) const { return team == 0 ? slot : mirrored_structure(slot); }
    std::size_t camp(std::size_t c) const { return team == 0 ? c : mirrored_camp(c); }
};

// Fills one section from its first number to its last.
class SectionWriter {
public:
    SectionWriter(std::span<float, RIFT_OBS_SIZE> obs, Section section)
        : out_(obs.subspan(rift_section_at(section), RIFT_SECTIONS[section].rows * RIFT_SECTIONS[section].width)), width_(RIFT_SECTIONS[section].width) {}

    void put(float value) {
        if (at_ < out_.size()) {
            out_[at_] = value;
        }
        at_ += 1;
    }
    void put_flag(bool value) { put(value ? 1.0f : 0.0f); }
    void put_hundredths(std::int32_t value, float scale) { put(static_cast<float>(value) / (static_cast<float>(HP_SCALE) * scale)); }
    void put_place(Vec2 p, float scale) {
        put(p.x / scale);
        put(p.y / scale);
    }
    // One of `count` flags.
    void put_choice(std::size_t choice, std::size_t count) {
        for (std::size_t i = 0; i < count; ++i) {
            put_flag(i == choice);
        }
    }
    void put_empty_row() {
        for (std::size_t i = 0; i < width_; ++i) {
            put(0.0f);
        }
    }
    bool is_full() const { return at_ == out_.size(); }

private:
    std::span<float> out_;
    std::size_t width_;
    std::size_t at_ = 0;
};

class Observer {
public:
    Observer(const RiftState& s, const RiftRules& rules, const RiftTuning& t, std::size_t seat, std::span<float, RIFT_OBS_SIZE> obs)
        : s_(s),
          rules_(rules),
          t_(t),
          view_{static_cast<Team>(seat / TEAM_SIZE)},
          enemy_(enemy_of(view_.team)),
          i_(seat % TEAM_SIZE),
          now_(now_subticks(s)),
          me_(s.champions[view_.team][i_]),
          fighter_(s.fighters[view_.team][i_]),
          stats_(stats_of(s, t, view_.team, i_)),
          obs_(obs) {}

    void write_all(RiftUnitRefs& units) {
        units = {};
        write_clock();
        write_self();
        write_champions();
        write_structures(units);
        write_camps();
        write_teams();
        write_lanes();
        write_units(units);
        write_ally_minions();
        write_marked_ground();
        write_wards();
    }
    bool complete() const { return complete_; }

    void write_mask(const RiftUnitRefs& units, std::span<std::uint8_t, RIFT_MASK_SIZE> mask) const {
        const auto allow = [&mask](RiftVerb verb, bool yes) { mask[static_cast<std::size_t>(verb)] = yes ? 1 : 0; };
        const bool alive = me_.alive == 1;
        const bool can_cast = alive && stats_.orb_rank > 0 && me_.mana >= stats_.orb_mana && me_.orb_ready_at <= now_;
        bool any_unit = false;
        bool any_orb = false;  // the Orb does nothing to a structure
        bool any_smite = false;
        for (std::size_t u = 0; u < RIFT_UNIT_CHOICES; ++u) {
            const bool there = alive && units[u].kind != RefKind::None;
            mask[RIFT_VERBS + u] = there ? 1 : 0;
            any_unit = any_unit || there;
            any_orb = any_orb || (there && units[u].kind != RefKind::Tower);
            any_smite = any_smite || (there && accepted(RiftTag::Smite, units[u]));
        }
        allow(RiftVerb::Continue, true);
        allow(RiftVerb::Stop, alive);
        allow(RiftVerb::Move, alive);
        allow(RiftVerb::Attack, any_unit);
        allow(RiftVerb::Recall, alive);
        allow(RiftVerb::CastAtUnit, can_cast && any_orb);
        allow(RiftVerb::CastAtPoint, can_cast);
        allow(RiftVerb::Ward, alive && fighter_.wards > 0);
        allow(RiftVerb::Smite, any_smite);
        allow(RiftVerb::CallHerald, alive && accepted(RiftTag::CallHerald, {}));
        for (std::size_t item = 0; item < ITEMS; ++item) {
            RiftCommand c = command(RiftTag::BuyItem);
            c.amount = static_cast<std::int32_t>(item);
            mask[static_cast<std::size_t>(RiftVerb::BuyFirst) + item] = rift_command_error(c, rules_, t_, s_).empty() ? 1 : 0;
        }
    }

private:
    RiftCommand command(RiftTag tag) const {
        return {.tag = tag, .team = view_.team, .champion = static_cast<std::uint8_t>(i_), .target_kind = RefKind::None, .pos = {0.0f, 0.0f}, .serial = 0, .amount = 0};
    }
    bool accepted(RiftTag tag, EntityRef ref) const {
        RiftCommand c = command(tag);
        c.target_kind = ref.kind;
        c.serial = ref.serial;
        return rift_command_error(c, rules_, t_, s_).empty();
    }
    Vec2 from_me(Vec2 p) const { return view_.turn({p.x - me_.pos.x, p.y - me_.pos.y}); }
    // Seconds until a time in sub-ticks, 0 when it is past.
    float left(std::uint32_t at) const { return at > now_ ? static_cast<float>(at - now_) / static_cast<float>(SUBTICKS_PER_TICK * TICKS_PER_SECOND) : 0.0f; }
    void close(const SectionWriter& out) { complete_ = complete_ && out.is_full(); }

    void write_clock() {
        SectionWriter out(obs_, CLOCK);
        out.put(static_cast<float>(s_.tick) / (30.0f * 60.0f * static_cast<float>(TICKS_PER_SECOND)));
        out.put(static_cast<float>(view_.team));
        close(out);
    }

    void write_self() {
        SectionWriter out(obs_, SELF);
        out.put_place(view_.turn(me_.pos), MAP_SCALE);
        out.put_flag(me_.alive == 1);
        out.put(left(me_.respawn_at == UINT32_MAX ? 0 : me_.respawn_at) / RESPAWN_SCALE_SECONDS);
        out.put(static_cast<float>(me_.hp) / static_cast<float>(stats_.max_hp));
        out.put_hundredths(me_.hp, CHAMPION_HP_SCALE);
        out.put(static_cast<float>(me_.mana) / static_cast<float>(stats_.max_mana));
        out.put(static_cast<float>(me_.level) / static_cast<float>(CHAMPION_MAX_LEVEL));
        out.put_hundredths(me_.xp, 10'000.0f);
        out.put_hundredths(static_cast<std::int32_t>(spendable_gold(s_, t_.values, view_.team, i_)), GOLD_SCALE);
        out.put_hundredths(stats_.attack_damage, HP_UNIT_SCALE);
        out.put_hundredths(stats_.orb_damage, HP_UNIT_SCALE);
        out.put(static_cast<float>(stats_.move_speed) / 400.0f);
        out.put(left(me_.attack_ready_at));
        out.put_flag(me_.action == Action::WindingUp);
        out.put(left(me_.orb_ready_at) / COOLDOWN_SCALE_SECONDS);
        out.put(left(me_.recall_ends_at) / COOLDOWN_SCALE_SECONDS);
        out.put_choice(static_cast<std::size_t>(me_.order), 4);
        out.put_place(me_.order == Order::Move ? from_me(me_.destination) : Vec2{0.0f, 0.0f}, MAP_SCALE);
        out.put(static_cast<float>(fighter_.smites));
        out.put(static_cast<float>(fighter_.wards));
        out.put(left(fighter_.smite_ready_at) / RESPAWN_SCALE_SECONDS);
        out.put(left(fighter_.ward_ready_at) / RESPAWN_SCALE_SECONDS);
        for (const std::uint32_t until : {fighter_.blue_until, fighter_.red_until, fighter_.baron_until, fighter_.elder_until, fighter_.eye_until}) {
            out.put(left(until) / RESPAWN_SCALE_SECONDS);
        }
        out.put_choice(static_cast<std::size_t>(fighter_.role), TEAM_SIZE);
        close(out);

        SectionWriter items(obs_, OWN_ITEMS);
        for (const std::uint8_t count : me_.items) {
            items.put(static_cast<float>(count));
        }
        close(items);
    }

    void write_champions() {
        SectionWriter out(obs_, CHAMPION_LIST);
        for (const Team team : {view_.team, enemy_}) {
            for (std::size_t j = 0; j < TEAM_SIZE; ++j) {
                const Champion& c = s_.champions[team][j];
                const Fighter& f = s_.fighters[team][j];
                if (f.present == 0) {
                    out.put_empty_row();
                    continue;
                }
                const bool own = team == view_.team;
                const bool seen = c.alive == 1 && (own || sees_champion(s_, view_.team, j));
                // The place of an enemy is where the team saw it last. Deaths and returns are announced.
                const Sighting& last = s_.sides[view_.team].enemies[j];
                const bool known = seen || (c.alive == 1 && !own && last.at != 0);
                out.put_flag(true);
                out.put_flag(c.alive == 1);
                out.put(left(c.respawn_at) / RESPAWN_SCALE_SECONDS);
                out.put_flag(seen);
                out.put_flag(known);
                out.put_place(known ? from_me(seen ? c.pos : last.pos) : Vec2{0.0f, 0.0f}, MAP_SCALE);
                out.put(known && !seen ? std::min(static_cast<float>(now_ - last.at) / static_cast<float>(SUBTICKS_PER_TICK * TICKS_PER_SECOND * 60), 5.0f) : 0.0f);
                const std::int32_t max_hp = seen ? stats_of(s_, t_, team, j).max_hp : 1;
                out.put(seen ? static_cast<float>(c.hp) / static_cast<float>(max_hp) : 0.0f);
                out.put_hundredths(seen ? c.hp : 0, CHAMPION_HP_SCALE);
                out.put(seen ? static_cast<float>(c.level) / static_cast<float>(CHAMPION_MAX_LEVEL) : 0.0f);
                out.put_flag(seen && c.order == Order::Recall);
                out.put_flag(seen && f.baron_until > now_);
            }
        }
        close(out);
    }

    // Structures are seen by both teams at all times, as in the reference.
    void write_structures(RiftUnitRefs& units) {
        SectionWriter out(obs_, STRUCTURE_LIST);
        float nearest = INFINITY;
        for (const Team team : {view_.team, enemy_}) {
            for (std::size_t row = 0; row < STRUCTURES; ++row) {
                const std::size_t slot = view_.structure(row);
                const Tower& tower = s_.towers[team][slot];
                const Vec2 place = t_.structures[team][slot];
                const bool open = tower.alive == 1 && tower_is_exposed(s_, team, slot);
                out.put_flag(tower.alive == 1);
                out.put(tower.alive == 1 ? static_cast<float>(tower.hp) / static_cast<float>(structure_max_hp(t_, slot)) : 0.0f);
                out.put_flag(open);
                out.put_place(from_me(place), MAP_SCALE);
                const float d = distance(place, me_.pos);
                if (team == enemy_ && open && d < nearest) {
                    nearest = d;
                    units[RIFT_UNIT_STRUCTURE] = {.serial = 0, .kind = RefKind::Tower, .slot = static_cast<std::uint8_t>(slot), .reserved = 0};
                }
            }
        }
        close(out);
    }

    void write_camps() {
        SectionWriter out(obs_, CAMP_LIST);
        for (std::size_t row = 0; row < CAMPS; ++row) {
            const std::size_t camp = view_.camp(row);
            const Camp& c = s_.camps[camp];
            out.put_place(from_me(t_.camps[camp]), MAP_SCALE);
            out.put_flag(c.believed_alive[view_.team] == 1);
            out.put_flag(c.known_spawn_at[view_.team] != 0);
            out.put(left(c.known_spawn_at[view_.team]) / RESPAWN_SCALE_SECONDS);
        }
        close(out);
        SectionWriter pit(obs_, PIT);
        pit.put_choice(static_cast<std::size_t>(s_.pit_stage), 3);
        for (std::size_t element = 1; element <= ELEMENTS; ++element) {
            pit.put_flag(static_cast<std::size_t>(s_.rift_element) == element);
        }
        close(pit);
    }

    void write_teams() {
        SectionWriter out(obs_, TEAM_LIST);
        for (const Team team : {view_.team, enemy_}) {
            const Side& side = s_.sides[team];
            out.put(static_cast<float>(side.kills) / 20.0f);
            for (std::size_t element = 1; element <= ELEMENTS; ++element) {
                out.put(static_cast<float>(side.dragons[element]));
            }
            out.put_flag(side.soul != Element::None);
            out.put(static_cast<float>(side.grubs) / 3.0f);
            out.put(static_cast<float>(side.heralds));
            out.put(static_cast<float>(side.barons));
            out.put(static_cast<float>(side.elders));
            for (std::size_t lane = 0; lane < LANE_COUNT; ++lane) {
                out.put(left(side.inhibitor_back_at[view_.lane(lane)]) / 300.0f);
            }
        }
        close(out);
    }

    void write_lanes() {
        std::array<std::array<std::array<float, LANE_PIECES>, LANE_COUNT>, TEAMS> counts{};
        std::array<float, LANE_COUNT> lengths{};
        for (std::size_t lane = 0; lane < LANE_COUNT; ++lane) {
            lengths[lane] = lane_length(t_, view_.team, lane);
        }
        for (const Team team : {view_.team, enemy_}) {
            for (const Minion& m : s_.minions[team]) {
                if (m.alive == 0 || (team == enemy_ && !has_bit(m.marks, view_.team))) {
                    continue;
                }
                const float share = progress_in_lane(t_, view_.team, m.lane, m.pos) / lengths[m.lane];
                const auto piece = std::min(static_cast<std::size_t>(share * static_cast<float>(LANE_PIECES)), LANE_PIECES - 1);
                counts[team == view_.team ? 0 : 1][m.lane][piece] += 1.0f;
            }
        }
        for (const std::size_t whose : {std::size_t{0}, std::size_t{1}}) {
            SectionWriter out(obs_, whose == 0 ? OWN_LANES : ENEMY_LANES);
            for (std::size_t lane = 0; lane < LANE_COUNT; ++lane) {
                for (const float count : counts[whose][view_.lane(lane)]) {
                    out.put(count / 6.0f);
                }
            }
            close(out);
        }
    }

    // The nearest units of a list, the closest first. Ties go to the earlier one.
    template <std::size_t N>
    struct Nearest {
        std::array<EntityRef, N> ref{};
        std::array<float, N> distance{};
        std::size_t count = 0;
        void add(EntityRef what, float d) {
            if (d > NEAR || (count == N && d >= distance[N - 1])) {
                return;
            }
            std::size_t at = count < N ? count++ : N - 1;
            while (at > 0 && distance[at - 1] > d) {
                distance[at] = distance[at - 1];
                ref[at] = ref[at - 1];
                at -= 1;
            }
            distance[at] = d;
            ref[at] = what;
        }
    };

    void write_units(RiftUnitRefs& units) {
        Nearest<UNIT_ROWS> near;
        if (me_.alive == 1) {
            for (std::size_t slot = 0; slot < RiftState::MINIONS; ++slot) {
                const Minion& m = s_.minions[enemy_][slot];
                if (m.alive == 1 && has_bit(m.marks, view_.team)) {
                    near.add({.serial = m.serial, .kind = RefKind::Minion, .slot = static_cast<std::uint8_t>(slot), .reserved = 0}, distance(m.pos, me_.pos));
                }
            }
            for (std::size_t slot = 0; slot < MONSTER_SLOTS; ++slot) {
                const Monster& m = s_.monsters[slot];
                if (m.alive == 1 && has_bit(m.seen_by, view_.team)) {
                    near.add({.serial = m.serial, .kind = RefKind::Monster, .slot = static_cast<std::uint8_t>(slot), .reserved = 0}, distance(m.pos, me_.pos));
                }
            }
        }
        SectionWriter out(obs_, UNITS);
        for (std::size_t row = 0; row < UNIT_ROWS; ++row) {
            if (row >= near.count) {
                out.put_empty_row();
                continue;
            }
            const EntityRef ref = near.ref[row];
            units[row] = ref;
            const bool minion = ref.kind == RefKind::Minion;
            const Minion& m = s_.minions[enemy_][minion ? ref.slot : 0];
            const Monster& monster = s_.monsters[minion ? 0 : ref.slot];
            const std::int32_t hp = minion ? m.hp : monster.hp;
            const std::int32_t max_hp = minion ? t_.stats[static_cast<std::size_t>(m.kind)][m.upgrades].max_hp : monster.max_hp;
            const bool at_me = minion ? m.target.kind == RefKind::Champion && m.target.slot == i_
                                      : monster.mood == Mood::Fighting && monster.target == view_.team * TEAM_SIZE + i_;
            out.put_flag(true);
            out.put_place(from_me(minion ? m.pos : monster.pos), DISTANCE_SCALE);
            out.put_hundredths(hp, 1000.0f);
            out.put(static_cast<float>(hp) / static_cast<float>(max_hp));
            out.put_choice(minion ? static_cast<std::size_t>(m.kind) : MINION_KIND_SLOTS, MINION_KIND_SLOTS);
            out.put_flag(!minion);
            out.put_flag(!minion && is_epic(monster.kind));
            out.put_flag(at_me);
        }
        close(out);
        if (me_.alive == 1) {
            for (std::size_t j = 0; j < TEAM_SIZE; ++j) {
                if (s_.champions[enemy_][j].alive == 1 && sees_champion(s_, view_.team, j)) {
                    units[RIFT_UNIT_CHAMPIONS + j] = {.serial = 0, .kind = RefKind::Champion, .slot = static_cast<std::uint8_t>(j), .reserved = 0};
                }
            }
        }
    }

    void write_ally_minions() {
        Nearest<ALLY_MINION_ROWS> near;
        for (std::size_t slot = 0; slot < RiftState::MINIONS; ++slot) {
            const Minion& m = s_.minions[view_.team][slot];
            if (m.alive == 1) {
                near.add({.serial = m.serial, .kind = RefKind::Minion, .slot = static_cast<std::uint8_t>(slot), .reserved = 0}, distance(m.pos, me_.pos));
            }
        }
        SectionWriter out(obs_, ALLY_MINIONS);
        for (std::size_t row = 0; row < ALLY_MINION_ROWS; ++row) {
            if (row >= near.count) {
                out.put_empty_row();
                continue;
            }
            const Minion& m = s_.minions[view_.team][near.ref[row].slot];
            out.put_flag(true);
            out.put_place(from_me(m.pos), DISTANCE_SCALE);
            out.put_hundredths(m.hp, 1000.0f);
            out.put(static_cast<float>(m.kind) / static_cast<float>(MINION_KIND_SLOTS));
        }
        close(out);
    }

    void write_marked_ground() {
        SectionWriter out(obs_, MARKED);
        for (std::size_t j = 0; j < TEAM_SIZE; ++j) {
            const Area& area = s_.areas[enemy_][j];
            if (area.alive == 0 || !sees_champion(s_, view_.team, j)) {
                out.put_empty_row();
                continue;
            }
            out.put_flag(true);
            out.put_place(from_me(area.pos), DISTANCE_SCALE);
            out.put(left(area.lands_at));
        }
        close(out);
    }

    void write_wards() {
        SectionWriter out(obs_, WARD_LIST);
        for (std::size_t slot = 0; slot < FIRST_SHRINE; ++slot) {
            const Ward& ward = s_.wards[view_.team][slot];
            if (ward.alive == 0) {
                out.put_empty_row();
                continue;
            }
            out.put_flag(true);
            out.put_place(from_me(ward.pos), MAP_SCALE);
            out.put(left(ward.expires_at) / RESPAWN_SCALE_SECONDS);
        }
        close(out);
    }

    const RiftState& s_;
    const RiftRules& rules_;
    const RiftTuning& t_;
    Facing view_;
    Team enemy_;
    std::size_t i_;
    std::uint32_t now_;
    const Champion& me_;
    const Fighter& fighter_;
    ChampionStats stats_;
    std::span<float, RIFT_OBS_SIZE> obs_;
    bool complete_ = true;
};

// The 16 directions, a turn apart. The table is written out, because the engine's build has no sine.
constexpr float A = 0.92387953f;
constexpr float B = 0.70710678f;
constexpr float C = 0.38268343f;
constexpr std::array<Vec2, DIRECTIONS> COMPASS{{{1, 0}, {A, C}, {B, B}, {C, A}, {0, 1}, {-C, A}, {-B, B}, {-A, C}, {-1, 0}, {-A, -C}, {-B, -B}, {-C, -A}, {0, -1}, {C, -A}, {B, -B}, {A, -C}}};

}  // namespace

bool observe_rift(const RiftState& s, const RiftRules& rules, const RiftTuning& t, std::size_t seat, std::span<float, RIFT_OBS_SIZE> obs,
                  std::span<std::uint8_t, RIFT_MASK_SIZE> mask, RiftUnitRefs& units) {
    Observer observer(s, rules, t, seat, obs);
    observer.write_all(units);
    observer.write_mask(units, mask);
    return observer.complete();
}

bool rift_action_in_range(Control control, std::span<const std::int32_t, ACTION_HEADS> action) {
    const auto within = [](std::int32_t choice, std::size_t count) { return choice >= 0 && static_cast<std::size_t>(choice) < count; };
    switch (control) {
        case Control::Script:
            return true;
        case Control::Job:
            return within(action[0], JOB_CHOICES);
        case Control::Orders:
            break;
    }
    for (std::size_t head = 0; head < ACTION_HEADS; ++head) {
        if (!within(action[head], RIFT_HEAD_SIZES[head])) {
            return false;
        }
    }
    return true;
}

std::optional<RiftCommand> rift_command_of(const RiftState& s, const RiftTuning& t, std::size_t seat, std::span<const std::int32_t, ACTION_HEADS> action,
                                           const RiftUnitRefs& units) {
    const Team team = static_cast<Team>(seat / TEAM_SIZE);
    const std::size_t i = seat % TEAM_SIZE;
    const Champion& me = s.champions[team][i];
    const Facing view{team};
    RiftCommand c{.tag = RiftTag::Stop, .team = team, .champion = static_cast<std::uint8_t>(i), .target_kind = RefKind::None, .pos = {0.0f, 0.0f}, .serial = 0, .amount = 0};
    // The point the direction and distance heads name, at most `most` away.
    const auto point = [&](float most) {
        const Vec2 way = view.turn(COMPASS[static_cast<std::size_t>(action[1])]);
        const float far = std::min(RIFT_DISTANCES[static_cast<std::size_t>(action[2])], most);
        return Vec2{me.pos.x + way.x * far, me.pos.y + way.y * far};
    };
    const EntityRef unit = units[static_cast<std::size_t>(action[3])];
    const auto verb = static_cast<std::size_t>(action[0]);
    if (verb >= static_cast<std::size_t>(RiftVerb::BuyFirst)) {
        c.tag = RiftTag::BuyItem;
        c.amount = static_cast<std::int32_t>(verb - static_cast<std::size_t>(RiftVerb::BuyFirst));
        return c;
    }
    switch (static_cast<RiftVerb>(verb)) {
        case RiftVerb::Continue:
        case RiftVerb::BuyFirst:
            return std::nullopt;
        case RiftVerb::Stop:
            return c;
        case RiftVerb::Move:
            c.tag = RiftTag::Move;
            c.pos = t.map->nearest_open(point(INFINITY), team == 0 ? 1.0f : -1.0f);
            return c;
        case RiftVerb::Recall:
            c.tag = RiftTag::Recall;
            return c;
        case RiftVerb::CastAtPoint:
            c.tag = RiftTag::CastOrb;
            c.pos = point(t.orb_range - 1.0f);
            return c;
        case RiftVerb::Ward:
            c.tag = RiftTag::PlaceWard;
            c.pos = t.map->nearest_open(point(static_cast<float>(t.rift.vision.ward_range) - 60.0f), team == 0 ? 1.0f : -1.0f);
            return c;
        case RiftVerb::CallHerald:
            c.tag = RiftTag::CallHerald;
            return c;
        case RiftVerb::Attack:
        case RiftVerb::Smite:
            if (unit.kind == RefKind::None) {
                return std::nullopt;
            }
            c.tag = static_cast<RiftVerb>(verb) == RiftVerb::Attack ? RiftTag::Attack : RiftTag::Smite;
            c.target_kind = unit.kind;
            c.serial = unit.kind == RefKind::Minion || unit.kind == RefKind::Monster ? unit.serial : unit.slot;
            return c;
        case RiftVerb::CastAtUnit: {
            Vec2 there = me.pos;
            if (unit.kind == RefKind::Minion) {
                there = s.minions[enemy_of(team)][unit.slot].pos;
            } else if (unit.kind == RefKind::Monster) {
                there = s.monsters[unit.slot].pos;
            } else if (unit.kind == RefKind::Champion) {
                there = s.champions[enemy_of(team)][unit.slot].pos;
            } else {
                return std::nullopt;
            }
            const float d = distance(there, me.pos);
            const float share = d > t.orb_range - 1.0f ? (t.orb_range - 1.0f) / d : 1.0f;
            c.tag = RiftTag::CastOrb;
            c.pos = {me.pos.x + (there.x - me.pos.x) * share, me.pos.y + (there.y - me.pos.y) * share};
            return c;
        }
    }
    return std::nullopt;
}

std::optional<bots::Job> rift_job_of(std::size_t seat, std::int32_t job) {
    const Facing view{static_cast<Team>(seat / TEAM_SIZE)};
    const auto n = static_cast<std::size_t>(job);
    const auto make = [](bots::Task task, std::size_t which) { return bots::Job{.task = task, .which = static_cast<std::uint8_t>(which), .place = {0.0f, 0.0f}}; };
    if (n == JOB_SCRIPT) {
        return std::nullopt;
    }
    if (n == JOB_REST) {
        return make(bots::Task::Rest, 0);
    }
    if (n < JOB_PUSH) {
        return make(bots::Task::Farm, view.lane(n - JOB_FARM));
    }
    if (n < JOB_CLEAR) {
        return make(bots::Task::Push, view.lane(n - JOB_PUSH));
    }
    if (n < JOB_HUNT) {
        return make(bots::Task::Clear, view.camp(n - JOB_CLEAR));
    }
    return make(bots::Task::Hunt, n - JOB_HUNT);
}

}  // namespace lanesim::env
