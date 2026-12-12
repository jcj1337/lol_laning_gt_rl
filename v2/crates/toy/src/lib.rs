//! S0 toy scene. Throwaway code: it exists to measure speed and to test that a
//! simulation built the way docs/v2/design.md section 5 describes gives identical
//! state in the native and WebAssembly builds. It is not the game.
//!
//! Sixty units in two mirrored teams march, pick the nearest enemy in range, separate
//! when they overlap, and attack in melee or with homing projectiles. A unit that dies
//! respawns at its start, so the load stays constant.

use bytemuck::{Pod, Zeroable};

pub const TEAM: usize = 30;
pub const SLOTS: usize = 32;
pub const UNITS: usize = 2 * SLOTS;
pub const PROJ_PER_TEAM: usize = 64;
pub const PROJS: usize = 2 * PROJ_PER_TEAM;
pub const NO_TARGET: u16 = u16::MAX;
pub const OBS_LEN: usize = 64;

const TICKS_PER_SECOND: f32 = 30.0;
const MARCH: f32 = 350.0 / TICKS_PER_SECOND;
const ACQUIRE2: f32 = 500.0 * 500.0;
const RADIUS: f32 = 48.0;
const PUSH_MAX: f32 = 4.0;
const HALF_WIDTH: f32 = 600.0;
const MISSILE: f32 = 650.0 / TICKS_PER_SECOND;
const RETARGET_EVERY: u32 = 8;
const MILLI: u32 = 1000;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Unit {
    pub pos: [f32; 2],
    pub hp: i32,
    pub attack_timer: u32,
    pub target: u16,
    pub alive: u8,
    pub ranged: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Proj {
    pub pos: [f32; 2],
    pub damage: i32,
    pub target: u16,
    pub alive: u8,
    pub pad: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct State {
    pub tick: u32,
    pub deaths: u32,
    pub shots: u32,
    pub hits: u32,
    pub units: [Unit; UNITS],
    pub projs: [Proj; PROJS],
}

const _: () = assert!(core::mem::size_of::<Unit>() == 20);
const _: () = assert!(core::mem::size_of::<Proj>() == 16);
const _: () = assert!(core::mem::size_of::<State>() == 16 + 20 * UNITS + 16 * PROJS);

fn team_of(i: usize) -> usize {
    i / SLOTS
}

fn sign_of(team: usize) -> f32 {
    if team == 0 { 1.0 } else { -1.0 }
}

fn start_pos(i: usize) -> [f32; 2] {
    let k = i % SLOTS;
    let s = sign_of(team_of(i));
    let x = -1500.0 - 60.0 * (k / 6) as f32;
    let y = -250.0 + 100.0 * (k % 6) as f32;
    [s * x, s * y]
}

fn stats(ranged: u8) -> (i32, f32, u32, i32) {
    // hp, attack range, attack period in thousandths of a tick, damage
    if ranged == 1 { (284, 550.0, 44_978, 22) } else { (465, 110.0, 24_000, 12) }
}

impl State {
    pub fn new() -> Box<State> {
        let mut s: Box<State> = bytemuck::zeroed_box();
        for i in 0..UNITS {
            if i % SLOTS >= TEAM {
                continue;
            }
            let ranged = ((i % SLOTS) % 2) as u8;
            s.units[i] = Unit { pos: start_pos(i), hp: stats(ranged).0, attack_timer: 0, target: NO_TARGET, alive: 1, ranged };
        }
        s
    }

    pub fn digest(&self) -> [u8; 32] {
        *blake3::hash(bytemuck::bytes_of(self)).as_bytes()
    }

    /// True when team B is the mirror image of team A. Positions compare by value, because
    /// a sum that reaches zero is +0 on both sides and so cannot be mirrored in its sign bit.
    pub fn is_mirrored(&self) -> bool {
        (0..TEAM).all(|k| {
            let (a, b) = (&self.units[k], &self.units[SLOTS + k]);
            let mirrored_target = if a.target == NO_TARGET { NO_TARGET } else { (a.target as usize ^ SLOTS) as u16 };
            a.pos[0] == -b.pos[0]
                && a.pos[1] == -b.pos[1]
                && a.hp == b.hp
                && a.alive == b.alive
                && a.attack_timer == b.attack_timer
                && b.target == mirrored_target
        })
    }

    /// Advance one tick. `drift` is each team's sideways command: -1, 0 or 1.
    /// Every phase reads the state from the start of the phase.
    pub fn step(&mut self, drift: [i8; 2]) {
        let prev = self.units;

        // 1. Targets: keep a living target in acquisition range, otherwise the nearest enemy.
        for i in 0..UNITS {
            let u = prev[i];
            if u.alive == 0 {
                continue;
            }
            let k = i % SLOTS;
            let due = (self.tick + k as u32) % RETARGET_EVERY == 0;
            let keep = u.target != NO_TARGET && prev[u.target as usize].alive == 1 && !due;
            if keep {
                continue;
            }
            let base = (1 - team_of(i)) * SLOTS;
            let (mut best, mut best_d2) = (NO_TARGET, ACQUIRE2);
            for j in base..base + TEAM {
                let e = prev[j];
                if e.alive == 0 {
                    continue;
                }
                let (dx, dy) = (e.pos[0] - u.pos[0], e.pos[1] - u.pos[1]);
                let d2 = dx * dx + dy * dy;
                if d2 < best_d2 {
                    best_d2 = d2;
                    best = j as u16;
                }
            }
            self.units[i].target = best;
        }

        // 2. Movement: toward the target until in range, otherwise march.
        for i in 0..UNITS {
            let u = self.units[i];
            if u.alive == 0 {
                continue;
            }
            let team = team_of(i);
            let mut pos = prev[i].pos;
            if u.target == NO_TARGET {
                pos[0] += sign_of(team) * MARCH;
            } else {
                let t = prev[u.target as usize].pos;
                let (dx, dy) = (t[0] - pos[0], t[1] - pos[1]);
                let d = (dx * dx + dy * dy).sqrt();
                if d > stats(u.ranged).1 && d > 0.0 {
                    pos[0] += dx / d * MARCH;
                    pos[1] += dy / d * MARCH;
                }
            }
            pos[1] += sign_of(team) * drift[team] as f32 * 2.0;
            if pos[1] > HALF_WIDTH {
                pos[1] = HALF_WIDTH;
            }
            if pos[1] < -HALF_WIDTH {
                pos[1] = -HALF_WIDTH;
            }
            self.units[i].pos = pos;
        }

        // 3. Separation inside each team, computed from the positions after movement.
        let moved = self.units;
        for i in 0..UNITS {
            if moved[i].alive == 0 {
                continue;
            }
            let team = team_of(i);
            let base = team * SLOTS;
            let p = moved[i].pos;
            let (mut px, mut py) = (0.0f32, 0.0f32);
            for j in base..base + TEAM {
                if j == i || moved[j].alive == 0 {
                    continue;
                }
                let q = moved[j].pos;
                let (dx, dy) = (p[0] - q[0], p[1] - q[1]);
                let d2 = dx * dx + dy * dy;
                if d2 >= 4.0 * RADIUS * RADIUS {
                    continue;
                }
                if d2 > 0.0 {
                    let d = d2.sqrt();
                    let w = (2.0 * RADIUS - d) / (2.0 * RADIUS);
                    px += dx / d * w;
                    py += dy / d * w;
                } else {
                    // Coincident bodies part along y, mirrored between the teams.
                    py += sign_of(team) * if i < j { 1.0 } else { -1.0 };
                }
            }
            let n2 = px * px + py * py;
            if n2 > 0.0 {
                let n = n2.sqrt();
                let scale = if n > 1.0 { PUSH_MAX / n } else { PUSH_MAX };
                self.units[i].pos[0] += px * scale;
                self.units[i].pos[1] += py * scale;
            }
        }

        // 4. Attacks on a fractional timer. Damage is collected, not applied.
        let placed = self.units;
        let mut damage = [0i32; UNITS];
        for i in 0..UNITS {
            let u = placed[i];
            if u.alive == 0 {
                continue;
            }
            let (_, range, period, dmg) = stats(u.ranged);
            let timer = if u.attack_timer < period { u.attack_timer + MILLI } else { u.attack_timer };
            self.units[i].attack_timer = timer;
            if u.target == NO_TARGET || timer < period {
                continue;
            }
            let t = placed[u.target as usize];
            let (dx, dy) = (t.pos[0] - u.pos[0], t.pos[1] - u.pos[1]);
            if t.alive == 0 || dx * dx + dy * dy > range * range {
                continue;
            }
            self.units[i].attack_timer = timer - period;
            if u.ranged == 0 {
                damage[u.target as usize] += dmg;
                self.hits += 1;
            } else {
                let base = team_of(i) * PROJ_PER_TEAM;
                if let Some(slot) = (base..base + PROJ_PER_TEAM).find(|&s| self.projs[s].alive == 0) {
                    self.projs[slot] = Proj { pos: u.pos, damage: dmg, target: u.target, alive: 1, pad: 0 };
                    self.shots += 1;
                }
            }
        }

        // 5. Projectiles home on their target and hit when within one step.
        for p in self.projs.iter_mut() {
            if p.alive == 0 {
                continue;
            }
            let t = placed[p.target as usize];
            if t.alive == 0 {
                *p = Proj::zeroed();
                continue;
            }
            let (dx, dy) = (t.pos[0] - p.pos[0], t.pos[1] - p.pos[1]);
            let d = (dx * dx + dy * dy).sqrt();
            if d <= MISSILE {
                damage[p.target as usize] += p.damage;
                self.hits += 1;
                *p = Proj::zeroed();
            } else {
                p.pos[0] += dx / d * MISSILE;
                p.pos[1] += dy / d * MISSILE;
            }
        }

        // 6. All damage of the tick lands together. The dead respawn at their start.
        for i in 0..UNITS {
            if placed[i].alive == 0 || damage[i] == 0 {
                continue;
            }
            let hp = self.units[i].hp - damage[i];
            if hp > 0 {
                self.units[i].hp = hp;
            } else {
                self.deaths += 1;
                let ranged = self.units[i].ranged;
                self.units[i] = Unit { pos: start_pos(i), hp: stats(ranged).0, attack_timer: 0, target: NO_TARGET, alive: 1, ranged };
            }
        }
        self.tick += 1;
    }

    /// A stand-in observation for one team: the first units' positions, relative and mirrored.
    pub fn observe(&self, team: usize, out: &mut [f32]) {
        let s = sign_of(team);
        let own = team * SLOTS;
        let foe = (1 - team) * SLOTS;
        for k in 0..OBS_LEN / 4 {
            out[4 * k] = s * self.units[own + k].pos[0] / 1000.0;
            out[4 * k + 1] = s * self.units[own + k].pos[1] / 1000.0;
            out[4 * k + 2] = s * self.units[foe + k].pos[0] / 1000.0;
            out[4 * k + 3] = self.units[foe + k].hp as f32 / 465.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_inputs_give_same_digests_and_a_restore_continues_identically() {
        let (mut a, mut b) = (State::new(), State::new());
        let mut saved = None;
        for t in 0..3000u32 {
            let drift = [((t / 50) % 3) as i8 - 1, ((t / 70) % 3) as i8 - 1];
            a.step(drift);
            b.step(drift);
            assert_eq!(a.digest(), b.digest());
            if t == 1500 {
                saved = Some(bytemuck::bytes_of(&*a).to_vec());
            }
        }
        let mut c: Box<State> = bytemuck::zeroed_box();
        bytemuck::bytes_of_mut(&mut *c).copy_from_slice(&saved.unwrap());
        for t in 1501..3000u32 {
            c.step([((t / 50) % 3) as i8 - 1, ((t / 70) % 3) as i8 - 1]);
        }
        assert_eq!(a.digest(), c.digest());
    }

    #[test]
    fn mirrored_commands_keep_the_teams_mirrored_bit_for_bit() {
        let mut s = State::new();
        for t in 0..30_000u32 {
            let d = ((t / 40) % 3) as i8 - 1;
            s.step([d, d]);
            assert!(s.is_mirrored(), "symmetry broke at tick {t}");
        }
        assert!(s.deaths > 0 && s.shots > 0, "the scene never fought");
    }

    #[test]
    fn no_value_is_ever_nan_and_units_stay_in_the_lane() {
        let mut s = State::new();
        for t in 0..10_000u32 {
            s.step([((t / 13) % 3) as i8 - 1, ((t / 17) % 3) as i8 - 1]);
            for u in s.units.iter() {
                assert!(u.pos[0].is_finite() && u.pos[1].is_finite());
                assert!(u.pos[1].abs() <= HALF_WIDTH + PUSH_MAX);
            }
        }
    }
}
