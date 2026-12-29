#include "rift_bots.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

namespace lanesim::bots {
namespace {

constexpr float FAR = std::numeric_limits<float>::infinity();

float distance(Vec2 a, Vec2 b) { return std::sqrt(distance_squared(a, b)); }
std::uint32_t seconds(std::uint32_t n) { return n * TICKS_PER_SECOND * SUBTICKS_PER_TICK; }

// What the bots of one team work with. It hides what the team cannot see.
struct Look {
    const RiftState& s;
    const RiftTuning& t;
    Team team;
    Team enemy;
    std::uint32_t now;

    const Champion& own(std::size_t i) const { return s.champions[team][i]; }
    const Fighter& fighter(std::size_t i) const { return s.fighters[team][i]; }
    bool sees(std::size_t foe) const { return s.champions[enemy][foe].alive == 1 && sees_champion(s, team, foe); }
    bool sees(const Minion& m) const { return m.alive == 1 && ((m.marks >> team) & 1) != 0; }
    bool sees(const Monster& m) const { return m.alive == 1 && ((m.seen_by >> team) & 1) != 0; }
};

// A few parts of the scripts depend on a number between 0 and 1 that is fixed for a champion and a
// stretch of time. Without it every game of the scripts would be the same one.
float mood_of(const Look& l, std::size_t i, std::uint32_t every_seconds) {
    const std::uint32_t stretch = l.now / seconds(every_seconds);
    const std::uint32_t number = draw(l.s.seed ^ 0x626F7473U, Draw::KillTie, stretch * 64 + l.team * 32U + static_cast<std::uint32_t>(i));
    return static_cast<float>(number % 1000) / 1000.0f;
}

RiftCommand command(RiftTag tag, Team team, std::size_t i) {
    return {.tag = tag, .team = team, .champion = static_cast<std::uint8_t>(i), .target_kind = RefKind::None, .pos = {0.0f, 0.0f}, .serial = 0, .amount = 0};
}

// ------------------------------------------------------------------------------------ the lanes

// How far along its lane's path a point is, seen by the team that walks it.
float progress_of(const RiftTuning& t, Team team, std::size_t lane, Vec2 p) {
    const LanePath& path = t.paths[team][lane];
    const LanePlace place = place_in_lane(t, team, static_cast<std::uint8_t>(lane), p);
    float sum = 0.0f;
    for (std::size_t leg = 0; leg < place.leg; ++leg) {
        sum += path.length[leg];
    }
    const Vec2 from = path.points[place.leg];
    return sum + std::clamp((p.x - from.x) * path.along[place.leg].x + (p.y - from.y) * path.along[place.leg].y, 0.0f, path.length[place.leg]);
}

Vec2 point_on_lane(const RiftTuning& t, Team team, std::size_t lane, float progress) {
    const LanePath& path = t.paths[team][lane];
    std::size_t leg = 0;
    progress = std::max(progress, 0.0f);
    while (leg + 2 < path.count && progress > path.length[leg]) {
        progress -= path.length[leg];
        leg += 1;
    }
    progress = std::min(progress, path.length[leg]);
    return {path.points[leg].x + path.along[leg].x * progress, path.points[leg].y + path.along[leg].y * progress};
}

struct LaneView {
    float own_front = -1.0f;    // progress of the foremost own minion, -1 without one
    float enemy_front = FAR;    // progress of the nearest visible enemy minion on its way here
    float own_line = 0.0f;      // progress of the outermost own structure that stands
    float enemy_line = FAR;     // the same for the enemy
    std::size_t target = NEXUS;  // the enemy structure of this lane that can be attacked next
    int enemy_minions = 0;
};

// The enemy structure at the end of the lane that is exposed. One always is.
std::size_t next_structure(const Look& l, std::size_t lane) {
    for (const std::size_t slot : {lane_tower(lane, 0), lane_tower(lane, 1), lane_tower(lane, 2), FIRST_INHIBITOR + lane, FIRST_NEXUS_TOWER, FIRST_NEXUS_TOWER + 1}) {
        if (tower_is_exposed(l.s, l.enemy, slot)) {
            return slot;
        }
    }
    return NEXUS;
}

LaneView look_at_lane(const Look& l, std::size_t lane) {
    LaneView view;
    for (const Minion& m : l.s.minions[l.team]) {
        if (m.alive == 1 && m.lane == lane) {
            view.own_front = std::max(view.own_front, progress_of(l.t, l.team, lane, m.pos));
        }
    }
    for (const Minion& m : l.s.minions[l.enemy]) {
        if (l.sees(m) && m.lane == lane) {
            view.enemy_front = std::min(view.enemy_front, progress_of(l.t, l.team, lane, m.pos));
            view.enemy_minions += 1;
        }
    }
    for (std::size_t tier = 0; tier < 3; ++tier) {
        if (l.s.towers[l.team][lane_tower(lane, tier)].alive == 1) {
            view.own_line = progress_of(l.t, l.team, lane, l.t.structures[l.team][lane_tower(lane, tier)]);
            break;
        }
    }
    view.target = next_structure(l, lane);
    view.enemy_line = progress_of(l.t, l.team, lane, l.t.structures[l.enemy][view.target]);
    return view;
}

// ------------------------------------------------------------------------------- danger and fights

// The enemy structure whose shots reach `p`, or nothing.
std::optional<std::size_t> tower_over(const Look& l, Vec2 p) {
    const float reach = l.t.tower_attack_range + l.t.champion_radius + 40.0f;
    for (std::size_t slot = 0; slot < FIRST_INHIBITOR; ++slot) {
        if (l.s.towers[l.enemy][slot].alive == 1 && distance(p, l.t.structures[l.enemy][slot]) <= reach) {
            return slot;
        }
    }
    return std::nullopt;
}

int own_minions_near(const Look& l, Vec2 p, float range) {
    int count = 0;
    for (const Minion& m : l.s.minions[l.team]) {
        count += m.alive == 1 && distance(m.pos, p) <= range ? 1 : 0;
    }
    return count;
}

// Whether champion `i` should not stand at `p` because of a tower: it would be the one that is shot.
bool tower_forbids(const Look& l, std::size_t i, Vec2 p) {
    const std::optional<std::size_t> slot = tower_over(l, p);
    if (!slot) {
        return false;
    }
    const EntityRef aim = l.s.towers[l.enemy][*slot].target;
    return (aim.kind == RefKind::Champion && aim.slot == i) || own_minions_near(l, l.t.structures[l.enemy][*slot], l.t.tower_attack_range) < 2;
}

// What a champion is worth in a fight right now: its HP times the damage it does in a second.
float strength(const Look& l, Team team, std::size_t i) {
    const Champion& c = l.s.champions[team][i];
    const ChampionStats stats = stats_of(l.s, l.t, team, i);
    const float per_second = static_cast<float>(stats.attack_damage) * static_cast<float>(seconds(1)) / static_cast<float>(stats.attack_period);
    const float orbs = stats.orb_rank > 0 && c.mana >= stats.orb_mana ? static_cast<float>(stats.orb_damage) * static_cast<float>(seconds(1)) / static_cast<float>(stats.orb_cooldown) : 0.0f;
    return static_cast<float>(c.hp) * (per_second + orbs);
}

struct Odds {
    float ours = 0.0f;
    float theirs = 0.0f;
    float dive = 1.0f;  // how much stronger the towers make the nearest foe, for one who attacks it
    int foes = 0;
    std::optional<std::size_t> nearest;  // visible enemy champion
    float nearest_distance = FAR;
};

Odds odds_near(const Look& l, std::size_t i) {
    const Vec2 pos = l.own(i).pos;
    Odds odds;
    float ours = 0.0f;
    float theirs = 0.0f;
    float ours_count = 0.0f;
    float theirs_count = 0.0f;
    for (std::size_t j = 0; j < TEAM_SIZE; ++j) {
        if (l.own(j).alive == 1 && distance(l.own(j).pos, pos) <= 1100.0f) {
            ours += strength(l, l.team, j);
            ours_count += 1.0f;
        }
        if (l.sees(j)) {
            const float d = distance(l.s.champions[l.enemy][j].pos, pos);
            if (d <= 1500.0f) {
                theirs += strength(l, l.enemy, j);
                theirs_count += 1.0f;
                odds.foes += 1;
            }
            if (d < odds.nearest_distance) {
                odds.nearest = j;
                odds.nearest_distance = d;
            }
        }
    }
    // Two who fight together last twice as long and do twice the damage, so a group counts by the
    // square of its size: the sum of products times the size.
    odds.ours = ours * std::max(ours_count, 1.0f);
    odds.theirs = theirs * std::max(theirs_count, 1.0f);
    if (odds.nearest) {
        if (tower_over(l, l.s.champions[l.enemy][*odds.nearest].pos)) {
            odds.dive *= 2.5f;
        }
        for (std::size_t slot = 0; slot < FIRST_INHIBITOR; ++slot) {
            if (l.s.towers[l.team][slot].alive == 1 && distance(l.t.structures[l.team][slot], l.s.champions[l.enemy][*odds.nearest].pos) <= l.t.tower_attack_range) {
                odds.dive *= 0.5f;
            }
        }
    }
    return odds;
}

// --------------------------------------------------------------------------------------- one bot

class Hand {
public:
    Hand(const Look& look, std::size_t champion, std::vector<RiftCommand>& out) : l_(look), i_(champion), me_(look.own(champion)), out_(out) {}

    const Champion& me() const { return me_; }

    void walk(Vec2 goal) {
        goal = l_.t.map->nearest_open(goal, side_of(l_.team));
        // The same way again, or a step on the spot, is not worth an order.
        if ((me_.order == Order::Move && distance(me_.destination, goal) < 60.0f) || (me_.order == Order::None && distance(me_.pos, goal) < 40.0f)) {
            return;
        }
        RiftCommand c = command(RiftTag::Move, l_.team, i_);
        c.pos = goal;
        out_.push_back(c);
    }

    void attack(RefKind kind, std::uint32_t serial, std::size_t slot) {
        const EntityRef ref{.serial = kind == RefKind::Minion || kind == RefKind::Monster ? serial : 0, .kind = kind, .slot = static_cast<std::uint8_t>(slot), .reserved = 0};
        if (me_.order == Order::Attack && same_target(me_.target, ref)) {
            return;
        }
        RiftCommand c = command(RiftTag::Attack, l_.team, i_);
        c.target_kind = kind;
        c.serial = kind == RefKind::Minion || kind == RefKind::Monster ? serial : static_cast<std::uint32_t>(slot);
        out_.push_back(c);
    }

    void recall() {
        if (me_.order != Order::Recall) {
            out_.push_back(command(RiftTag::Recall, l_.team, i_));
        }
    }

    // Casts where `pos` is, when the Orb is ready and `pos` in range.
    bool cast(Vec2 pos) {
        const ChampionStats stats = stats_of(l_.s, l_.t, l_.team, i_);
        if (cast_ || me_.order == Order::Recall || stats.orb_rank == 0 || me_.mana < stats.orb_mana || me_.orb_ready_at > l_.now || distance(me_.pos, pos) > l_.t.orb_range - 1.0f) {
            return false;
        }
        RiftCommand c = command(RiftTag::CastOrb, l_.team, i_);
        c.pos = pos;
        out_.push_back(c);
        cast_ = true;
        return true;
    }

    void add(const RiftCommand& c) { out_.push_back(c); }

private:
    const Look& l_;
    std::size_t i_;
    const Champion& me_;
    std::vector<RiftCommand>& out_;
    bool cast_ = false;
};

// Shopping. The items are the lane game's eight, so every role buys the same mage's things.
constexpr std::size_t RUBY = 2;
constexpr std::size_t BOOTS = 3;
constexpr std::size_t DORANS_RING = 4;
constexpr std::size_t ROD = 6;
constexpr std::size_t LUDENS_ECHO = 7;

std::optional<std::size_t> affordable_part(const RulesetValues& v, const ItemCounts& owned, std::int64_t gold, std::size_t item) {
    const Purchase whole = purchase(v, owned, item);
    if (whole.fits && whole.price <= gold) {
        return item;
    }
    for (const std::int32_t part : {v.items[item].component_1, v.items[item].component_2}) {
        if (part != 0 && owned[static_cast<std::size_t>(part - 1)] == 0) {
            if (const std::optional<std::size_t> found = affordable_part(v, owned, gold, static_cast<std::size_t>(part - 1))) {
                return found;
            }
        }
    }
    return std::nullopt;
}

std::optional<std::size_t> wanted_item(const ItemCounts& owned, Role role) {
    if (owned[DORANS_RING] == 0) {
        return DORANS_RING;
    }
    if (owned[BOOTS] == 0) {
        return BOOTS;
    }
    if (owned[LUDENS_ECHO] == 0) {
        return LUDENS_ECHO;
    }
    // Three places are left.
    const bool sturdy = role == Role::Top || role == Role::Support;
    if (owned[ROD] + owned[RUBY] < 3) {
        return sturdy ? RUBY : ROD;
    }
    return std::nullopt;
}

std::optional<std::size_t> next_purchase(const Look& l, std::size_t i) {
    const std::optional<std::size_t> item = wanted_item(l.own(i).items, l.fighter(i).role);
    return item ? affordable_part(l.t.values, l.own(i).items, spendable_gold(l.s, l.t.values, l.team, i), *item) : std::nullopt;
}

bool in_fountain(const Look& l, Vec2 p) { return distance(p, l.t.fountains[l.team]) <= l.t.fountain_radius; }

// Smite: always for the last part of an epic monster, and for a large camp monster when both charges are there.
void smite_if_worth_it(const Look& l, std::size_t i, Hand& hand) {
    const Fighter& f = l.fighter(i);
    if (f.smites == 0) {
        return;
    }
    const SmiteValues& v = l.t.rift.smite;
    const auto kills = static_cast<std::int32_t>(f.ledger.large_monsters);
    const std::int32_t damage = kills >= v.kills_3 ? v.damage_3 : kills >= v.kills_2 ? v.damage_2 : v.damage;
    for (const Monster& m : l.s.monsters) {
        const MonsterValues& kind = l.t.rift.monster[static_cast<std::size_t>(m.kind)];
        const float reach = static_cast<float>(v.range + kind.radius) - 1.0f;
        if (!l.sees(m) || distance(m.pos, hand.me().pos) > reach) {
            continue;
        }
        const bool epic = is_epic(m.kind);
        if ((epic && m.hp <= damage) || (!epic && kind.large == 1 && m.kind != MonsterKind::Scuttler && f.smites == v.charges && m.hp >= damage && m.mood == Mood::Fighting)) {
            RiftCommand c = command(RiftTag::Smite, l.team, i);
            c.target_kind = RefKind::Monster;
            c.serial = m.serial;
            hand.add(c);
            return;
        }
    }
}

// Wards go into the river by the two pits and by the scuttlers' places, when the way leads past.
void ward_if_passing(const Look& l, std::size_t i, Hand& hand) {
    if (l.fighter(i).wards == 0 || l.own(i).order == Order::Recall) {
        return;
    }
    const float side = side_of(l.team);
    for (const std::size_t camp : {DRAGON_CAMP, PIT_CAMP, TOP_SCUTTLER, BOT_SCUTTLER}) {
        const Vec2 middle = l.t.camps[camp];
        // On the far side of the place, where the other team comes from.
        const Vec2 spot = l.t.map->nearest_open({middle.x + side * 250.0f, middle.y + side * 250.0f}, side);
        if (distance(spot, l.own(i).pos) > static_cast<float>(l.t.rift.vision.ward_range) - 60.0f) {
            continue;
        }
        const bool covered = std::any_of(l.s.wards[l.team].begin(), l.s.wards[l.team].end(), [spot](const Ward& w) { return w.alive == 1 && distance(w.pos, spot) < 700.0f; });
        if (!covered) {
            RiftCommand c = command(RiftTag::PlaceWard, l.team, i);
            c.pos = spot;
            hand.add(c);
            return;
        }
    }
}

void go_home(const Look& l, std::size_t i, const Odds& odds, Hand& hand) {
    const Champion& me = l.own(i);
    if (in_fountain(l, me.pos)) {
        hand.walk(champion_spawn(l.t, l.team, i));
        return;
    }
    const Fighter& f = l.fighter(i);
    const bool calm = odds.nearest_distance > 1700.0f && !tower_over(l, me.pos) && (f.combat_at == 0 || l.now - f.combat_at > seconds(3));
    if (calm || me.order == Order::Recall) {
        hand.recall();
    } else {
        hand.walk(l.t.fountains[l.team]);
    }
}

// Attacks an enemy champion, unless the walk into range leads under a tower.
void fight(const Look& l, std::size_t i, const Odds& odds, Hand& hand) {
    // Of those in reach the one with the least HP, otherwise the nearest.
    const float reach = attack_range_of(l.s, l.t, l.team, i) + 2.0f * l.t.champion_radius;
    std::size_t victim = *odds.nearest;
    std::int32_t least = std::numeric_limits<std::int32_t>::max();
    for (std::size_t j = 0; j < TEAM_SIZE; ++j) {
        const Champion& foe = l.s.champions[l.enemy][j];
        if (l.sees(j) && distance(foe.pos, l.own(i).pos) <= reach + 60.0f && foe.hp < least) {
            victim = j;
            least = foe.hp;
        }
    }
    const Vec2 there = l.s.champions[l.enemy][victim].pos;
    hand.cast(there);
    hand.attack(RefKind::Champion, 0, victim);
}

std::int32_t hit_on(const Look& l, const ChampionStats& stats, const Minion& m) {
    return after_resistance(stats.attack_damage, l.t.stats[static_cast<std::size_t>(m.kind)][m.upgrades].armor);
}

// What the own minions that attack `slot` take from it in a second.
float minions_on(const Look& l, std::size_t slot, std::uint32_t serial) {
    float sum = 0.0f;
    for (const Minion& m : l.s.minions[l.team]) {
        if (m.alive == 1 && m.target.kind == RefKind::Minion && m.target.slot == slot && m.target.serial == serial && m.engaged == 1) {
            const auto kind = static_cast<std::size_t>(m.kind);
            sum += static_cast<float>(minion_attack_damage(l.s, l.t, l.team, m)) * static_cast<float>(seconds(1)) / static_cast<float>(l.t.kinds[kind].attack_period);
        }
    }
    return sum;
}

// Casts the Orb on the enemy minion that has the most others around it.
void cast_on_wave(const Look& l, Hand& hand, int least) {
    int most = 0;
    Vec2 best{};
    for (const Minion& m : l.s.minions[l.enemy]) {
        if (!l.sees(m) || distance(m.pos, hand.me().pos) > l.t.orb_range - 1.0f) {
            continue;
        }
        int around = 0;
        for (const Minion& other : l.s.minions[l.enemy]) {
            around += l.sees(other) && distance(other.pos, m.pos) <= l.t.orb_radius + 40.0f ? 1 : 0;
        }
        if (around > most) {
            most = around;
            best = m.pos;
        }
    }
    if (most >= least) {
        hand.cast(best);
    }
}

void work_lane(const Look& l, std::size_t i, std::size_t lane, bool push, Hand& hand) {
    const Champion& me = l.own(i);
    const LaneView view = look_at_lane(l, lane);
    const ChampionStats stats = stats_of(l.s, l.t, l.team, i);
    const float reach = attack_range_of(l.s, l.t, l.team, i) + l.t.champion_radius;
    const bool support = l.fighter(i).role == Role::Support;

    if (l.fighter(i).eye_until > l.now && view.enemy_line - progress_of(l.t, l.team, lane, me.pos) < 3000.0f && nearest_lane(l.t, l.team, me.pos).distance < 600.0f) {
        hand.add(command(RiftTag::CallHerald, l.team, i));
    }

    // A minion to attack: one that this attack kills, and when pushing also the weakest one near.
    const Minion* best = nullptr;
    std::size_t best_slot = 0;
    bool best_dies = false;
    for (std::size_t slot = 0; slot < RiftState::MINIONS; ++slot) {
        const Minion& m = l.s.minions[l.enemy][slot];
        if (!l.sees(m) || distance(m.pos, me.pos) > reach + 350.0f || tower_forbids(l, i, m.pos)) {
            continue;
        }
        // Between the order and the hit lie the way there, the windup and the flight of the shot.
        const float way = std::max(distance(m.pos, me.pos) - reach, 0.0f) / 350.0f + 0.45f;
        const bool dies = static_cast<float>(m.hp) - way * minions_on(l, slot, m.serial) <= static_cast<float>(hit_on(l, stats, m));
        if ((dies && support && !push) || (!dies && !push)) {
            continue;  // a support leaves the gold to its lane partner
        }
        if (best == nullptr || (dies && !best_dies) || (dies == best_dies && m.hp < best->hp)) {
            best = &m;
            best_slot = slot;
            best_dies = dies;
        }
    }
    const bool rich_in_mana = me.mana * 2 > stats.max_mana;
    if (push || rich_in_mana) {
        cast_on_wave(l, hand, push ? 2 : 3);
    }
    if (me.action == Action::WindingUp) {
        return;
    }
    if (best != nullptr) {
        hand.attack(RefKind::Minion, best->serial, best_slot);
        return;
    }
    // Nothing to kill here: the structure behind the wave, when the own minions draw its shots.
    const Vec2 structure = l.t.structures[l.enemy][view.target];
    const bool open = view.enemy_minions == 0 || view.enemy_front > view.enemy_line - 300.0f;
    if (open && distance(me.pos, structure) < 1300.0f && !tower_forbids(l, i, structure) && own_minions_near(l, structure, 900.0f) >= 1) {
        hand.attack(RefKind::Tower, 0, view.target);
        return;
    }
    // Stand behind the own wave, and never past the enemy tower's reach without minions.
    float stand = view.own_line + 250.0f;
    if (view.own_front >= 0.0f) {
        stand = std::max(view.own_front - (push ? 200.0f : 350.0f), view.own_line - 200.0f);
    }
    stand = std::min(stand, view.enemy_front - 450.0f);
    stand = std::max(stand, std::min(view.own_line - 500.0f, stand + 900.0f));
    Vec2 spot = point_on_lane(l.t, l.team, lane, stand);
    if (tower_forbids(l, i, spot)) {
        spot = point_on_lane(l.t, l.team, lane, view.enemy_line - l.t.tower_attack_range - 350.0f);
    }
    if (support) {
        const float side = side_of(l.team);
        spot = l.t.map->nearest_open({spot.x - side * 160.0f, spot.y + side * 160.0f}, side);
    }
    hand.walk(spot);
}

void work_camp(const Look& l, std::size_t i, std::size_t camp, Hand& hand) {
    const Champion& me = l.own(i);
    const Vec2 middle = l.t.camps[camp];
    const Monster* best = nullptr;
    std::size_t best_slot = 0;
    for (std::size_t slot = CAMP_SLOTS[camp]; slot < CAMP_SLOTS[camp + 1]; ++slot) {
        const Monster& m = l.s.monsters[slot];
        // Monsters on their way home heal faster than one champion hits.
        if (l.sees(m) && m.mood != Mood::Leaving && (best == nullptr || m.max_hp > best->max_hp || (m.max_hp == best->max_hp && m.hp < best->hp))) {
            best = &m;
            best_slot = slot;
        }
    }
    if (best == nullptr) {
        const float reach = attack_range_of(l.s, l.t, l.team, i);
        if (distance(me.pos, middle) > reach - 100.0f) {
            hand.walk(middle);
        }
        return;
    }
    if (is_epic(best->kind) && best->hp == best->max_hp) {
        // One after the other they would lose. They meet in front of the pit, on their own side.
        int here = 0;
        int coming = 0;
        for (std::size_t j = 0; j < TEAM_SIZE; ++j) {
            const float d = l.own(j).alive == 1 && l.own(j).order != Order::Recall ? distance(l.own(j).pos, middle) : FAR;
            here += d < 1500.0f ? 1 : 0;
            coming += d >= 1500.0f && d < 6000.0f ? 1 : 0;
        }
        if (here < 4 && coming > 0) {
            const float side = side_of(l.team);
            const Vec2 way{l.t.fountains[l.team].x - middle.x, l.t.fountains[l.team].y - middle.y};
            const float length = std::sqrt(way.x * way.x + way.y * way.y);
            hand.walk(l.t.map->nearest_open({middle.x + way.x / length * 1100.0f, middle.y + way.y / length * 1100.0f}, side));
            return;
        }
    }
    const bool near = distance(me.pos, best->pos) <= l.t.orb_range;
    if (near && (me.mana * 4 > stats_of(l.s, l.t, l.team, i).max_mana || is_epic(best->kind))) {
        hand.cast(best->pos);
    }
    hand.attack(RefKind::Monster, best->serial, best_slot);
}

}  // namespace

void act(const RiftState& s, const RiftTuning& t, Team team, std::size_t i, const Job& job, std::vector<RiftCommand>& out) {
    const Look l{s, t, team, enemy_of(team), now_subticks(s)};
    const Champion& me = l.own(i);
    if (l.fighter(i).present == 0) {
        return;
    }
    Hand hand(l, i, out);
    if (me.alive == 0 || in_fountain(l, me.pos)) {
        if (const std::optional<std::size_t> item = next_purchase(l, i)) {
            RiftCommand c = command(RiftTag::BuyItem, team, i);
            c.amount = static_cast<std::int32_t>(*item);
            out.push_back(c);
        }
        if (me.alive == 0) {
            return;
        }
        const ChampionStats stats = stats_of(s, t, team, i);
        if (me.hp * 10LL < stats.max_hp * 9LL || me.mana * 10LL < stats.max_mana * 9LL) {
            hand.walk(champion_spawn(t, team, i));
            return;
        }
    }
    const Odds odds = odds_near(l, i);
    smite_if_worth_it(l, i, hand);
    if (job.task == Task::Rest) {
        go_home(l, i, odds, hand);
        return;
    }
    ward_if_passing(l, i, hand);

    // Fights come before every job. How bold a champion is changes a little from minute to minute.
    const ChampionStats stats = stats_of(s, t, team, i);
    const bool weak = me.hp * 100LL < stats.max_hp * 30LL;
    const float boldness = 0.8f + 0.5f * mood_of(l, i, 60);
    const float reach = attack_range_of(s, t, team, i) + 2.0f * t.champion_radius;
    if (odds.nearest && odds.nearest_distance < 1300.0f) {
        const bool finish = s.champions[l.enemy][*odds.nearest].hp <= after_resistance(stats.attack_damage, defences_of(s, t, l.enemy, *odds.nearest).armor) * 2;
        if ((weak && !finish) || odds.ours * boldness < odds.theirs * 0.6f) {
            if (odds.nearest_distance < reach) {
                hand.cast(s.champions[l.enemy][*odds.nearest].pos);
            }
            hand.walk(t.fountains[team]);
            return;
        }
        const bool wins = odds.ours * boldness > odds.theirs * odds.dive * 1.3f;
        const Vec2 there = s.champions[l.enemy][*odds.nearest].pos;
        // At an objective, where nobody can go on with the job, an even fight is taken too.
        const bool contest = (job.task == Task::Clear && job.which >= DRAGON_CAMP) || job.task == Task::Guard || job.task == Task::Hunt;
        const bool even = contest && odds.nearest_distance < reach;
        if ((wins || finish || even) && odds.nearest_distance < reach + 500.0f && !tower_forbids(l, i, there)) {
            fight(l, i, odds, hand);
            return;
        }
        // Now and then an Orb at an enemy in reach, without going closer.
        if (mood_of(l, i, 20) < 0.4f) {
            hand.cast(there);
        }
    }
    // Under a tower that aims at it, a champion steps back whatever its job.
    if (tower_over(l, me.pos) && tower_forbids(l, i, me.pos) && me.action != Action::WindingUp) {
        hand.walk(t.fountains[team]);
        return;
    }
    switch (job.task) {
        case Task::Rest:
            break;
        case Task::Farm:
            work_lane(l, i, job.which, false, hand);
            break;
        case Task::Push:
            work_lane(l, i, job.which, true, hand);
            break;
        case Task::Clear:
            work_camp(l, i, job.which, hand);
            break;
        case Task::Guard:
            hand.walk(job.place);
            break;
        case Task::Hunt:
            if (l.sees(job.which) && !tower_forbids(l, i, s.champions[l.enemy][job.which].pos)) {
                hand.cast(s.champions[l.enemy][job.which].pos);
                hand.attack(RefKind::Champion, 0, job.which);
            } else if (s.sides[team].enemies[job.which].at != 0) {
                hand.walk(s.sides[team].enemies[job.which].pos);
            }
            break;
    }
}

namespace {

constexpr std::size_t TOP = static_cast<std::size_t>(Role::Top);
constexpr std::size_t JUNGLE = static_cast<std::size_t>(Role::Jungle);
constexpr std::size_t MID = static_cast<std::size_t>(Role::Mid);
constexpr std::size_t CARRY = static_cast<std::size_t>(Role::Carry);
constexpr std::size_t SUPPORT = static_cast<std::size_t>(Role::Support);

bool needs_rest(const Look& l, std::size_t i) {
    const Champion& c = l.own(i);
    if (c.alive == 0) {
        return true;
    }
    const ChampionStats stats = stats_of(l.s, l.t, l.team, i);
    const std::int64_t hp = c.hp * 100LL / stats.max_hp;
    const std::int64_t mana = c.mana * 100LL / stats.max_mana;
    if (c.order == Order::Recall) {
        return true;  // it goes on with a recall that it began, unless somebody comes
    }
    // In the middle of an objective a champion stays longer.
    const bool busy = std::any_of(l.s.monsters.begin(), l.s.monsters.end(), [&l, &c](const Monster& m) {
        return l.sees(m) && is_epic(m.kind) && m.mood == Mood::Fighting && distance(m.pos, c.pos) < 1200.0f;
    });
    if (hp < (busy ? 15 : 32) || (mana < 8 && hp < 60 && !busy)) {
        return true;
    }
    // Enough gold for something that matters, and nobody near.
    const std::optional<std::size_t> item = wanted_item(c.items, l.fighter(i).role);
    const std::int64_t gold = spendable_gold(l.s, l.t.values, l.team, i);
    return item && gold >= 130'000 && purchase(l.t.values, c.items, *item).price <= gold && hp < 75;
}

// Whether a camp is there, as far as the team knows, or will be within a few seconds.
bool expected(const Look& l, std::size_t camp, std::uint32_t within) {
    const Camp& c = l.s.camps[camp];
    return c.believed_alive[l.team] == 1 || (c.known_spawn_at[l.team] != 0 && c.known_spawn_at[l.team] <= l.now + within);
}

// The best camp to clear next, or nothing. The own jungle and the river.
std::optional<std::size_t> next_camp(const Look& l, std::size_t i) {
    const Vec2 pos = l.own(i).pos;
    std::optional<std::size_t> best;
    float best_cost = 9000.0f;
    const std::size_t first = l.team == 0 ? 0 : JUNGLE_CAMPS;
    for (std::size_t k = 0; k < JUNGLE_CAMPS + 2; ++k) {
        const std::size_t camp = k < JUNGLE_CAMPS ? first + k : l.team == 0 ? TOP_SCUTTLER + k - JUNGLE_CAMPS : BOT_SCUTTLER + JUNGLE_CAMPS - k;
        if (!expected(l, camp, seconds(8))) {
            continue;
        }
        // The buffs first, by a little.
        const bool buff = camp_kind(camp) == CampKind::Blue || camp_kind(camp) == CampKind::Red;
        const float cost = l.t.map->walking_distance(pos, l.t.camps[camp]) - (buff ? 1500.0f : 0.0f);
        if (cost < best_cost) {
            best = camp;
            best_cost = cost;
        }
    }
    return best;
}

// How many enemies are alive. The game announces every death, so both teams know.
int alive_enemies(const Look& l) {
    int count = 0;
    for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
        count += l.s.champions[l.enemy][i].alive;
    }
    return count;
}

// Damage per second that champion `i` does to a monster with attacks and Orbs.
float damage_per_second(const Look& l, std::size_t i, const MonsterStats& monster) {
    const ChampionStats stats = stats_of(l.s, l.t, l.team, i);
    const float attacks = static_cast<float>(after_resistance(stats.attack_damage, monster.armor)) * static_cast<float>(seconds(1)) / static_cast<float>(stats.attack_period);
    const float orbs = stats.orb_rank > 0 ? static_cast<float>(after_resistance(stats.orb_damage, monster.magic_resist)) * static_cast<float>(seconds(1)) / static_cast<float>(stats.orb_cooldown) : 0.0f;
    return attacks + orbs;
}

// Whether the team should be at the objective in `camp` now. It adds up what the champions who could
// go do in a second and how much they can take, and compares that with the monster.
bool take_objective(const Look& l, std::size_t camp) {
    if (!expected(l, camp, seconds(15))) {
        return false;
    }
    const Vec2 middle = l.t.camps[camp];
    const bool soul = l.s.sides[0].soul != Element::None || l.s.sides[1].soul != Element::None;
    const MonsterKind kind = camp == DRAGON_CAMP                  ? (soul ? MonsterKind::Elder : MonsterKind::Dragon)
                             : l.s.pit_stage == PitStage::Grubs  ? MonsterKind::Grub
                             : l.s.pit_stage == PitStage::Herald ? MonsterKind::Herald
                                                                 : MonsterKind::Baron;
    // A team that sees the monsters knows their HP. Otherwise it takes them to be whole and as
    // strong as its own level says.
    std::int32_t levels = 0;
    for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
        levels += l.own(i).level;
    }
    const MonsterValues& values = l.t.rift.monster[static_cast<std::size_t>(kind)];
    const auto level = static_cast<std::size_t>(std::max({levels / static_cast<std::int32_t>(TEAM_SIZE), values.min_level, 1}));
    const MonsterStats& stats = l.t.monsters[static_cast<std::size_t>(kind)][level];
    const float whole = static_cast<float>(stats.max_hp) * (kind == MonsterKind::Grub ? 3.0f : 1.0f);
    float hp = 0.0f;
    for (std::size_t slot = CAMP_SLOTS[camp]; slot < CAMP_SLOTS[camp + 1]; ++slot) {
        hp += l.sees(l.s.monsters[slot]) ? static_cast<float>(l.s.monsters[slot].hp) : 0.0f;
    }
    const bool seen = hp > 0.0f;
    hp = seen ? hp : whole;
    float ours = 0.0f;
    float health = 0.0f;
    int count = 0;
    int there = 0;
    for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
        const Champion& c = l.own(i);
        if (l.fighter(i).present == 0 || c.alive == 0 || c.order == Order::Recall || (i == TOP && camp == DRAGON_CAMP)) {
            continue;
        }
        const bool near = distance(c.pos, middle) < 1200.0f;
        if (!near && c.hp * 2LL < stats_of(l.s, l.t, l.team, i).max_hp) {
            continue;
        }
        ours += damage_per_second(l, i, stats);
        health += static_cast<float>(c.hp);
        count += 1;
        there += near ? 1 : 0;
    }
    if (count < 3) {
        return false;
    }
    const float its = static_cast<float>(after_resistance(stats.attack_damage, defences_of(l.s, l.t, l.team, JUNGLE).armor)) * 1000.0f / static_cast<float>(values.attack_period_ms);
    const float time = hp / ours;
    // For the Baron and the Elder a team risks more.
    const bool great = kind == MonsterKind::Baron || kind == MonsterKind::Elder;
    const bool safe = time * its < (great ? 1.1f : 0.7f) * health && time < 120.0f;
    const int foes = alive_enemies(l);
    // Begun and still at it: that is not the moment to leave.
    if (seen && there >= 2 && hp < 0.97f * whole) {
        return time * its < 1.2f * health;
    }
    // Not at every moment: two teams that always want it would stand there for the whole game. Each
    // team makes up its mind anew every 75 seconds, and goes when more enemies are dead.
    const float will = mood_of(l, camp, 75) - 0.15f * static_cast<float>(count - foes);
    return safe && count >= foes - (great ? 1 : 2) && will < 0.5f;
}

}  // namespace

Jobs plan(const RiftState& s, const RiftTuning& t, Team team) {
    const Look l{s, t, team, enemy_of(team), now_subticks(s)};
    Jobs jobs{};
    const std::uint32_t minute = l.now / seconds(60);
    const auto lane_of = [](LaneName lane) { return static_cast<std::uint8_t>(lane); };

    // Everybody in the own lane, except when a team can break something: with two enemies fewer on
    // the map, with the Baron's buff, or late in the game. Then four go together and one alone.
    int ahead = -alive_enemies(l);
    bool strengthened = false;
    for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
        ahead += l.own(i).alive;
        strengthened = strengthened || l.fighter(i).baron_until > l.now;
    }
    const bool together = minute >= 32 || (minute >= 10 && ahead >= 2) || strengthened;
    const Task early = minute < 6 ? Task::Farm : Task::Push;
    jobs[TOP] = {early, lane_of(LaneName::Top), {}};
    jobs[MID] = {early, lane_of(LaneName::Mid), {}};
    jobs[CARRY] = {early, lane_of(LaneName::Bot), {}};
    jobs[SUPPORT] = {early, lane_of(LaneName::Bot), {}};
    if (together) {
        // The four go where the enemy's line is nearest to its Nexus, and the middle on a tie.
        std::uint8_t group = lane_of(LaneName::Mid);
        std::size_t fallen = 0;
        for (const LaneName lane : {LaneName::Mid, LaneName::Top, LaneName::Bot}) {
            std::size_t gone = 0;
            for (std::size_t tier = 0; tier < 3; ++tier) {
                gone += s.towers[l.enemy][lane_tower(lane_of(lane), tier)].alive == 0 ? 1 : 0;
            }
            if (gone > fallen) {
                fallen = gone;
                group = lane_of(lane);
            }
        }
        // The one that is alone takes the side lane in which the enemy's minions have come farthest.
        std::uint8_t side = group == lane_of(LaneName::Top) ? lane_of(LaneName::Bot) : lane_of(LaneName::Top);
        float nearest = FAR;
        for (const std::uint8_t lane : {lane_of(LaneName::Top), lane_of(LaneName::Mid), lane_of(LaneName::Bot)}) {
            const float front = lane == group ? FAR : look_at_lane(l, lane).enemy_front;
            if (front < nearest) {
                nearest = front;
                side = lane;
            }
        }
        jobs = {Job{Task::Push, side, {}}, Job{Task::Push, group, {}}, Job{Task::Push, group, {}}, Job{Task::Push, group, {}}, Job{Task::Push, group, {}}};
    }

    // The jungler clears what is there, and helps in a lane when nothing is.
    if (const std::optional<std::size_t> camp = next_camp(l, JUNGLE)) {
        jobs[JUNGLE] = {Task::Clear, static_cast<std::uint8_t>(*camp), {}};
    } else if (!together) {
        std::uint8_t lane = lane_of(LaneName::Mid);
        float deepest = FAR;
        for (std::size_t foe = 0; foe < TEAM_SIZE; ++foe) {
            if (l.sees(foe)) {
                const Vec2 pos = s.champions[l.enemy][foe].pos;
                const LanePlace place = nearest_lane(t, team, pos);
                const float progress = progress_of(t, team, place.lane, pos);
                if (place.distance < 900.0f && progress < deepest) {
                    deepest = progress;
                    lane = place.lane;
                }
            }
        }
        jobs[JUNGLE] = {Task::Push, lane, {}};
    }

    // Objectives. The dragon is nearer to the bottom lane, the pit to the top lane.
    if (take_objective(l, DRAGON_CAMP)) {
        const Job kill{Task::Clear, static_cast<std::uint8_t>(DRAGON_CAMP), {}};
        jobs[JUNGLE] = kill;
        jobs[MID] = kill;
        jobs[CARRY] = kill;
        jobs[SUPPORT] = kill;
    } else if (take_objective(l, PIT_CAMP)) {
        const Job kill{Task::Clear, static_cast<std::uint8_t>(PIT_CAMP), {}};
        jobs[TOP] = kill;
        jobs[JUNGLE] = kill;
        jobs[MID] = kill;
        if (s.pit_stage == PitStage::Baron) {
            jobs[CARRY] = kill;
            jobs[SUPPORT] = kill;
        }
    }

    // An inhibitor tower or what lies behind it under attack calls home whoever is alive and near enough.
    for (std::uint8_t lane = 0; lane < LANE_COUNT; ++lane) {
        const LaneView view = look_at_lane(l, lane);
        const float base = progress_of(t, team, lane, t.structures[team][lane_tower(lane, 2)]);
        if (view.enemy_front < base + 700.0f && view.enemy_minions >= 3) {
            for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
                if (l.own(i).alive == 1 && distance(l.own(i).pos, t.structures[team][NEXUS]) < 6500.0f) {
                    jobs[i] = {Task::Push, lane, {}};
                }
            }
        }
    }
    for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
        if (needs_rest(l, i)) {
            jobs[i] = {Task::Rest, 0, {}};
        }
    }
    return jobs;
}

void play(const RiftState& s, const RiftTuning& t, Team team, std::vector<RiftCommand>& out) {
    const Jobs jobs = plan(s, t, team);
    for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
        act(s, t, team, i, jobs[i], out);
    }
}

}  // namespace lanesim::bots
