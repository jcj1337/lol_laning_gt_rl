#include "toy.hpp"

#include <cmath>

#include "blake3.h"

namespace toy {
namespace {

constexpr float TICKS_PER_SECOND = 30.0f;
constexpr float MARCH = 350.0f / TICKS_PER_SECOND;
constexpr float ACQUIRE2 = 500.0f * 500.0f;
constexpr float RADIUS = 48.0f;
constexpr float MISSILE = 650.0f / TICKS_PER_SECOND;
constexpr std::uint32_t RETARGET_EVERY = 8;
constexpr std::uint32_t MILLI = 1000;

struct Stats {
    std::int32_t hp;
    float range;
    std::uint32_t period;  // attack period in thousandths of a tick
    std::int32_t damage;
};

constexpr Stats stats(std::uint8_t ranged) {
    return ranged == 1 ? Stats{284, 550.0f, 44'978, 22} : Stats{465, 110.0f, 24'000, 12};
}

constexpr std::size_t team_of(std::size_t i) { return i / SLOTS; }

constexpr float sign_of(std::size_t team) { return team == 0 ? 1.0f : -1.0f; }

constexpr Vec2 start_pos(std::size_t i) {
    const std::size_t k = i % SLOTS;
    const float s = sign_of(team_of(i));
    const std::size_t row = k / 6;
    const std::size_t column = k % 6;
    const float x = -1500.0f - 60.0f * static_cast<float>(row);
    const float y = -250.0f + 100.0f * static_cast<float>(column);
    return {s * x, s * y};
}

constexpr Unit fresh_unit(std::size_t i, std::uint8_t ranged) {
    return {.pos = start_pos(i), .hp = stats(ranged).hp, .attack_timer = 0, .target = NO_TARGET, .alive = 1, .ranged = ranged};
}

}  // namespace

State State::initial() {
    State s{};
    for (std::size_t i = 0; i < UNITS; ++i) {
        if (i % SLOTS >= TEAM) {
            continue;
        }
        s.units[i] = fresh_unit(i, static_cast<std::uint8_t>((i % SLOTS) % 2));
    }
    return s;
}

std::span<const std::byte, sizeof(State)> State::bytes() const {
    return std::as_bytes(std::span<const State, 1>(this, 1));
}

std::span<std::byte, sizeof(State)> State::bytes() {
    return std::as_writable_bytes(std::span<State, 1>(this, 1));
}

Digest State::digest() const {
    blake3_hasher hasher;
    blake3_hasher_init(&hasher);
    blake3_hasher_update(&hasher, bytes().data(), bytes().size());
    Digest out{};
    blake3_hasher_finalize(&hasher, out.data(), out.size());
    return out;
}

bool State::is_mirrored() const {
    for (std::size_t k = 0; k < TEAM; ++k) {
        const Unit& a = units[k];
        const Unit& b = units[SLOTS + k];
        const std::uint16_t mirrored_target = a.target == NO_TARGET ? NO_TARGET : static_cast<std::uint16_t>(a.target ^ SLOTS);
        const bool same = a.pos.x == -b.pos.x && a.pos.y == -b.pos.y && a.hp == b.hp && a.alive == b.alive &&
                          a.attack_timer == b.attack_timer && b.target == mirrored_target;
        if (!same) {
            return false;
        }
    }
    return true;
}

void State::step(Drift drift) {
    const std::array<Unit, UNITS> prev = units;

    // 1. Targets: keep a living target in acquisition range, otherwise the nearest enemy.
    for (std::size_t i = 0; i < UNITS; ++i) {
        const Unit& u = prev[i];
        if (u.alive == 0) {
            continue;
        }
        const std::size_t k = i % SLOTS;
        const bool due = (tick + static_cast<std::uint32_t>(k)) % RETARGET_EVERY == 0;
        const bool keep = u.target != NO_TARGET && prev[u.target].alive == 1 && !due;
        if (keep) {
            continue;
        }
        const std::size_t base = (1 - team_of(i)) * SLOTS;
        std::uint16_t best = NO_TARGET;
        float best_d2 = ACQUIRE2;
        for (std::size_t j = base; j < base + TEAM; ++j) {
            const Unit& e = prev[j];
            if (e.alive == 0) {
                continue;
            }
            const float dx = e.pos.x - u.pos.x;
            const float dy = e.pos.y - u.pos.y;
            const float d2 = dx * dx + dy * dy;
            if (d2 < best_d2) {
                best_d2 = d2;
                best = static_cast<std::uint16_t>(j);
            }
        }
        units[i].target = best;
    }

    // 2. Movement: toward the target until in range, otherwise march.
    for (std::size_t i = 0; i < UNITS; ++i) {
        const Unit& u = units[i];
        if (u.alive == 0) {
            continue;
        }
        const std::size_t team = team_of(i);
        Vec2 pos = prev[i].pos;
        if (u.target == NO_TARGET) {
            pos.x += sign_of(team) * MARCH;
        } else {
            const Vec2 t = prev[u.target].pos;
            const float dx = t.x - pos.x;
            const float dy = t.y - pos.y;
            const float d = std::sqrt(dx * dx + dy * dy);
            if (d > stats(u.ranged).range && d > 0.0f) {
                pos.x += dx / d * MARCH;
                pos.y += dy / d * MARCH;
            }
        }
        pos.y += sign_of(team) * static_cast<float>(drift[team]) * 2.0f;
        if (pos.y > HALF_WIDTH) {
            pos.y = HALF_WIDTH;
        }
        if (pos.y < -HALF_WIDTH) {
            pos.y = -HALF_WIDTH;
        }
        units[i].pos = pos;
    }

    // 3. Separation inside each team, computed from the positions after movement.
    const std::array<Unit, UNITS> moved = units;
    for (std::size_t i = 0; i < UNITS; ++i) {
        if (moved[i].alive == 0) {
            continue;
        }
        const std::size_t team = team_of(i);
        const std::size_t base = team * SLOTS;
        const Vec2 p = moved[i].pos;
        float px = 0.0f;
        float py = 0.0f;
        for (std::size_t j = base; j < base + TEAM; ++j) {
            if (j == i || moved[j].alive == 0) {
                continue;
            }
            const Vec2 q = moved[j].pos;
            const float dx = p.x - q.x;
            const float dy = p.y - q.y;
            const float d2 = dx * dx + dy * dy;
            if (d2 >= 4.0f * RADIUS * RADIUS) {
                continue;
            }
            if (d2 > 0.0f) {
                const float d = std::sqrt(d2);
                const float w = (2.0f * RADIUS - d) / (2.0f * RADIUS);
                px += dx / d * w;
                py += dy / d * w;
            } else {
                // Coincident bodies part along y, mirrored between the teams.
                py += sign_of(team) * (i < j ? 1.0f : -1.0f);
            }
        }
        const float n2 = px * px + py * py;
        if (n2 > 0.0f) {
            const float n = std::sqrt(n2);
            const float scale = n > 1.0f ? PUSH_MAX / n : PUSH_MAX;
            units[i].pos.x += px * scale;
            units[i].pos.y += py * scale;
        }
    }

    // 4. Attacks on a fractional timer. Damage is collected, not applied.
    const std::array<Unit, UNITS> placed = units;
    std::array<std::int32_t, UNITS> damage{};
    for (std::size_t i = 0; i < UNITS; ++i) {
        const Unit& u = placed[i];
        if (u.alive == 0) {
            continue;
        }
        const Stats st = stats(u.ranged);
        const std::uint32_t timer = u.attack_timer < st.period ? u.attack_timer + MILLI : u.attack_timer;
        units[i].attack_timer = timer;
        if (u.target == NO_TARGET || timer < st.period) {
            continue;
        }
        const Unit& t = placed[u.target];
        const float dx = t.pos.x - u.pos.x;
        const float dy = t.pos.y - u.pos.y;
        if (t.alive == 0 || dx * dx + dy * dy > st.range * st.range) {
            continue;
        }
        units[i].attack_timer = timer - st.period;
        if (u.ranged == 0) {
            damage[u.target] += st.damage;
            hits += 1;
        } else {
            const std::size_t base = team_of(i) * PROJ_PER_TEAM;
            for (std::size_t slot = base; slot < base + PROJ_PER_TEAM; ++slot) {
                if (projs[slot].alive == 0) {
                    projs[slot] = {.pos = u.pos, .damage = st.damage, .target = u.target, .alive = 1, .pad = 0};
                    shots += 1;
                    break;
                }
            }
        }
    }

    // 5. Projectiles home on their target and hit when within one step.
    for (Proj& p : projs) {
        if (p.alive == 0) {
            continue;
        }
        const Unit& t = placed[p.target];
        if (t.alive == 0) {
            p = Proj{};
            continue;
        }
        const float dx = t.pos.x - p.pos.x;
        const float dy = t.pos.y - p.pos.y;
        const float d = std::sqrt(dx * dx + dy * dy);
        if (d <= MISSILE) {
            damage[p.target] += p.damage;
            hits += 1;
            p = Proj{};
        } else {
            p.pos.x += dx / d * MISSILE;
            p.pos.y += dy / d * MISSILE;
        }
    }

    // 6. All damage of the tick lands together. The dead respawn at their start.
    for (std::size_t i = 0; i < UNITS; ++i) {
        if (placed[i].alive == 0 || damage[i] == 0) {
            continue;
        }
        const std::int32_t hp = units[i].hp - damage[i];
        if (hp > 0) {
            units[i].hp = hp;
        } else {
            deaths += 1;
            units[i] = fresh_unit(i, units[i].ranged);
        }
    }
    tick += 1;
}

void State::observe(std::size_t team, std::span<float, OBS_LEN> out) const {
    const float s = sign_of(team);
    const std::size_t own = team * SLOTS;
    const std::size_t foe = (1 - team) * SLOTS;
    for (std::size_t k = 0; k < OBS_LEN / 4; ++k) {
        out[4 * k] = s * units[own + k].pos.x / 1000.0f;
        out[4 * k + 1] = s * units[own + k].pos.y / 1000.0f;
        out[4 * k + 2] = s * units[foe + k].pos.x / 1000.0f;
        out[4 * k + 3] = static_cast<float>(units[foe + k].hp) / 465.0f;
    }
}

}  // namespace toy
