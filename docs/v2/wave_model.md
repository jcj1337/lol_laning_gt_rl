# The wave model note

Status: written on 2026-12-14, before the engine ran any scenario of the wave validation book. Its predictions are frozen. [wave_results.md](wave_results.md) records the SHA-256 of this file as it stood before the first run, then reports each prediction as met or missed. Corrections go there, not here.

This note is the worked model that roadmap stage S2 asks for. It replaces the sketch in design.md §8.2 with numbers. It has four parts: the quantities, the model, the predictions for hypotheses H-1a to H-1c, and the two lists that design rule 5 keeps apart (calibration targets and validation targets).

The numbers come from two sources that share no code with the engine.

- Arithmetic on the ruleset values (`v2/data/ruleset.toml`).
- A coarse model, `v2/studies/s2_waves/coarse.py`. It is one-dimensional and unit-level: each minion has HP and an attack timer, walks at the reference speed, and attacks the nearest enemy in reach. It reads the same ruleset and the same scenario scripts as the engine. Its output is `artifacts/v2/s2/coarse_predictions.json`.

The coarse model leaves out the y axis, collision and separation, attack windups, missile flight, the acquisition range, the target priority list, the retarget interval and the last-hit grace. Where the engine differs from it, one of those mechanics is the cause, and the results page has to say which.

## 1. The quantities

Minions of the first wave have one stat upgrade (assumed, see the ruleset).

| | Melee | Caster | Siege |
|---|---|---|---|
| HP | 465 | 284 | 835 |
| Attack damage | 11 | 21 | 37.5 |
| Attack period | 0.8 s | 1.499 s | 1.0 s |
| Bonus on a minion, share of its current HP | 2% | 3.5% | 5% |
| Reach, centre to centre, on a melee or caster | 206 | 646 | 461 |
| Tower shots to kill | 3 | 2 | 8 |

A hit is the attack damage plus the bonus. A melee hit on a full-HP melee minion does 11 + 9.3 = 20.3, which is 25 HP per second. A caster hit on it does 21 + 16.3 = 37.3, also 25 per second. The bonus shrinks as the target's HP falls, so the last part of a kill is slow. One melee minion needs 31 hits (24.8 s) to kill another alone. One caster needs 17 hits (25.5 s) to kill a melee minion.

A wave of three melee and three casters has 2,247 HP and deals about 125 HP per second while all six live. Two such waves cannot finish each other in one wave interval of 30 s once deaths thin their damage.

Geometry. The spawn points are 7,632 from the midpoint and minions walk 350 per second, so a wave needs 21.8 s to reach the midpoint. The outer towers stand at x = ±1,864, 321 to the side of the path, so a tower reaches minions on the path within 730 of its x. For team 1's tower that is x ≥ 1,134.

## 2. The model

**One fight.** While every unit on both sides is in reach, the side with more units kills faster and loses fewer, so an advantage grows inside a fight (design.md §8.2, the square law). For side HP totals a and b and damage per HP of k_a and k_b, k_a·a² − k_b·b² stays constant. Seven minions against six by that formula leave the winner 48% of its HP. The coarse model, which kills the front melee minions first and keeps the casters shooting, gives the numbers below.

| Fight, no reinforcements | Coarse model |
|---|---|
| 3 melee + 3 casters each | Both sides dead on the same tick, 46.6 s after the start |
| One extra caster | 4 survivors with 939 HP in total, after 25.2 s |
| Three extra casters | 6 survivors with 1,704 HP, after 19.7 s |

**Where the next fight forms.** Suppose a fight at position x (positive toward team 1's base) ends D seconds after team 1's wave arrived there. Team 1's next wave arrives at the same point 30 s after the previous one. If D is under 30, the survivors walk on and meet that wave about 175·(30 − D) further forward. If D is over 30, the next waves walk into a fight that is still going on, and the position does not move. So a large advantage moves the lane a long way per wave, and a small one moves it slowly or not at all while it builds.

**Who is reinforced first.** At position x, team 1's wave arrives 2x / 350 seconds before team 0's. At the edge of a tower's reach that is 6.5 s. For that time the advancing side's survivors face a fresh wave alone. A fresh wave deals about 125 HP per second, so the advancing side pays up to about 800 HP per wave for standing at the enemy tower, which is the HP of three casters (852).

**The tower.** A tower kills a plain wave in 3 × 3 + 3 × 2 = 15 shots, 18 s. It needs 8 more shots (9.6 s) for a siege minion and shoots it first.

**What the model says about stability.** The reinforcement offset is at most 6.5 s between the towers, and fights last 25 to 45 s. So reinforcements nearly always join a fight in progress, and the square law acts on the combined groups. In this model nothing restores the midpoint: an advantage of any size grows until the wave reaches a tower. The tower and the defender's earlier reinforcements then build a surplus for the defender, and the lane travels to the other tower.

## 3. Predictions

Each prediction says what would count as a miss. Times are game clock. "Reaches the tower" means a minion first stands inside the enemy outer tower's reach along the lane, at |x| ≥ 1,134.

### H-1a: symmetric waves

- **P-1.** In the standard game the state is its own mirror image at every tick, so the midpoint of the two fronts is x = 0 exactly, for the whole 20 minutes. A miss is any tick where it is not.
- **P-2.** Fights do not finish before the next wave arrives: at each wave's arrival some minions of the previous wave are still alive. The number of living minions per team stays bounded. The coarse model peaks at 12. The engine wastes some attacks (windups cancelled by a death, missiles whose target dies), so we expect more carry-over: a peak between 10 and 16 per team before 14:00, and no capacity failure in 20 minutes. A miss is a peak above 16 or a count that keeps growing.
- **P-3.** The even fight of scenario `fight-6v6` ends with both sides dead on the same tick, between 42 and 62 s after the start (the coarse 46.6 s, up to a third longer for the wasted attacks).

H-1a therefore holds in the engine for a reason that says nothing about stability: an exact mirror cannot drift. P-5 is the test of stability.

### H-1b: a one-time surplus

- **P-4.** `fight-7v6`: team 0 wins with 3 to 5 survivors holding 700 to 1,300 HP in total, between 22 and 35 s. `fight-9v6`: 5 to 7 survivors holding 1,400 to 2,100 HP, sooner than `fight-7v6`.
- **P-5.** `nudge`: a deficit of 100 HP on one melee minion at first contact, about 4% of a wave's HP, is enough to decide the lane. Team 1 reaches team 0's tower before 4:00 (coarse model: 2:17). A miss is a lane that stays within 300 units of the midpoint for 5 minutes.
- **P-6.** `plus-1-caster`: the advantage grows from wave to wave. The fight moves toward team 1's side without returning, and team 0 reaches team 1's tower between 1:50 and 3:10 (coarse model: 2:10). A miss is a fight that stalls or turns back before the tower.
- **P-7.** Larger advantages arrive sooner, in this order: `plus-wave` (coarse 1:40), then `plus-3-casters` (2:01), then `plus-1-caster` (2:10). `thin-casters` arrives within 30 s of `plus-3-casters`.
- **P-8.** The second half of H-1b is false for this lane. H-1b says a surplus stops growing or reverses beyond the midpoint. The model says the reinforcement offset between the towers is too small to stop it, and that only the tower does. A miss for us, and a confirmation of H-1b as written, is a surplus that stalls between x = 300 and the tower's reach for two wave intervals without the tower shooting.

### H-1c: after a crash

- **P-9.** `crash-1-wave`: team 0's first wave enters the tower's reach at about 0:56 and is dead between 1:12 and 1:30 (18 s of tower shots, plus the time the tower needs to change targets and the minions need to walk in).
- **P-10.** After the crash the next fights stand just outside team 1's tower, with front positions between x = 700 and 1,134, for one to three waves. Then the lane moves to team 0's side, and team 1 reaches team 0's tower between 2:10 and 3:40 (coarse model: 2:41). That is the bounce of H-1c. A miss is a lane that returns to the midpoint and stays there.
- **P-11.** The lane does not settle afterwards. It goes from tower to tower with about 2.5 to 3 minutes between successive crashes (coarse model: 0:56, 2:41, then team 0 again near 5:00). A miss is a lane that comes to rest.
- **P-12.** `crash-3-waves`: a stack of 18 reaches the tower at about 1:08, kills team 1's next waves under the tower, and damages the tower heavily. The coarse model has the tower fall. We give that low confidence, because in one dimension every minion of the stack can hit the tower at once. Our prediction is that the tower loses at least 30% of its HP. A miss is less than that.

### Siege waves, positions near a tower, timing

- **P-13.** `siege-surplus`: one siege minion is worth more than one caster. Measured from the contact of the wave that carries the advantage, team 0 reaches the tower sooner than in `plus-1-caster` (coarse model: 21 s against 48 s).
- **P-14.** `siege-crash`: the siege wave lasts 8 to 12 s longer under the tower than the plain wave of `crash-1-wave`.
- **P-15.** `hold-0` to `hold-6`: no fight stays just outside the tower without a champion. In every one of the five scenarios the fight leaves the band −1,134 < x < −700 within 45 s. With no extra casters team 0 pushes out and reaches team 1's tower (coarse model: 1:06). With 2 or 3 extra casters team 1 enters the tower's reach within 15 s, loses the wave there, and the lane bounces. With 4 or 6 the stack grows faster than the tower kills it (the coarse model has team 0's tower fall, low confidence as in P-12). A miss is any of the five holding its position for 90 s.
- **P-16.** `late-waves`: with team 1's waves 4 s late, even fights form at x = 700 ± 100 and stay there for all ten waves. Team 0's minions never enter the tower's reach.
- **P-17.** `after-14`: the lane stays at x = 0 (P-1). The larger and faster waves after 14:00 raise the peak number of living minions per team above its value before 14:00.

## 4. Calibration targets

These are low-level. Each is checked by a C++ test in `v2/engine/tests` against a number computed by hand from the ruleset, and each can be measured by the owner in the reference game's practice mode. A value may be changed to meet one of these, with the measurement as evidence.

| Target | Expected from the ruleset |
|---|---|
| First melee attack of the game begins | 0:51.5 (21.1 s to acquisition at 500 apart, 0.4 s more to close to 206) |
| Attack period of each kind over many attacks | 0.8 s, 1.499 s, 1.0 s, exact in the long run |
| Windup of each kind | 0.393 s, 0.47 s, 0.3 s |
| Caster and siege missile speed | 650 and 1,200 per second |
| One hit of each kind on each kind | Attack damage after armor, plus 2%, 3.5% or 5% of the target's current HP |
| Tower shots to kill | Melee 3, caster 2, siege 8 |
| Tower attack period | 1.2 s |
| Tower target order | Siege, melee, caster, then the closest. It keeps a target until that target dies or leaves its range. |
| Minion damage to the tower | 60% of the hit after armor, 84% for siege. Armor 60, falling by 15 per minute from 11:00. |
| Wave schedule | Every 30 s from 0:30, 0.8 s spacing, siege on every third wave from wave 3. From 14:00 every 25 s, siege on every second wave, two melee on those waves. |
| Stat upgrades | Every 90 s from 0:30, the first wave included |
| Movement speed | 350, then 25 more at 10:00, 15:00, 20:00 and 25:00 |

## 5. Validation targets

These are wave-level. The owner supplies the reference value of each from experience, at review H2. None of them may set a ruleset value. The right-hand column is what the model above expects, for comparison only.

| Question for the owner | The model expects |
|---|---|
| With no champions, how long do two equal waves take to kill each other? | Longer than one wave interval, so minions carry over |
| Left alone from 0:00, does the mid lane stay even, and for how long? | Exactly even in the engine, because nothing breaks the mirror. Any small difference then decides it (P-5). |
| How many extra caster minions make a wave push slowly, and how many make it crash at once? | One is enough to push. More arrive sooner (P-7). |
| How long does a tower take to clear one wave, and a wave with a siege minion? | 18 s, and about 28 s |
| After one wave crashes into the tower, where does the next fight form, and which way does the lane go? | Just outside that tower, then back to the other side within about two minutes (P-10) |
| How many extra enemy casters hold a wave just outside your tower, with nobody touching it? | None for long. It crashes or bounces within 45 s (P-15). |
| How long does an untouched lane take to go from one tower to the other? | About 2.5 to 3 minutes (P-11) |
| How large a stack takes an outer tower with no champion? | The coarse model says 18 minions do. Low confidence (P-12). |

## 6. What could make the engine differ

We expect these directions, written down so that a difference can be traced to its cause.

- **Wasted attacks.** A windup is cancelled when its target dies, and a missile vanishes when its target dies first. Focused fire therefore loses damage in the engine. Fights last longer than in the coarse model.
- **Reach and room.** Melee minions must stand within 206 of their target and cannot overlap. In a large stack some of them cannot reach anything. The coarse model lets every unit attack. Large advantages should count for less in the engine.
- **Target priority.** The engine's minions prefer an enemy that is attacking an ally, which concentrates fire on whoever attacked first. The coarse model's "nearest enemy" does the same in one dimension, so we expect little difference.
- **The retarget interval** is assumed (3 s). It decides how soon a minion leaves a tower or a low-priority target for a better one. The sweep varies it.
- **The tower's position beside the path** shortens its reach along the lane to 730 and makes minions walk sideways to hit it. The coarse model handles the first and guesses the second.
