# Wave validation results

Status: stage S2, 2026-12-14. This page reports what the engine did on the wave validation book and compares it with the predictions of [wave_model.md](wave_model.md). No ruleset value was changed after the first run. The independent audit A1 (`artifacts/v2/s2/audit_a1_2026-12-14.md`) then checked this page, and its corrections are applied here and marked. The owner's review H2 and the validation targets of wave_model.md §5 are still open.

## The order of events

The model note was written first. Its SHA-256 before the engine ran any scenario was `933b44b757da809769987048fad784f1d9e1b5e29e3621ebfbcd1bc5419dad67`, recorded with a timestamp in `runs/v2/s2/decisions.tsv` together with the hash of `artifacts/v2/s2/coarse_predictions.json`. The work is uncommitted, so the hash is the only evidence of order, and it rests on that log. The audit points out that this is consistent with the tree and not provable from it: the log's first rows were written together and share one timestamp, the log has no row for the first book run, and engine files changed after the freeze (the defect fixes listed in decisions.md and three hardening edits). The file is unchanged since the hash was taken, which anyone can check with `sha256sum`. Two other agents had run the engine before then, to write its tests and its viewer. They were told not to report wave-level outcomes, and their reports contain none.

One error in the note, found afterwards by a reader: its table gives the siege minion's reach as 461. It is 413 (300 + 65 + 48). The coarse model computes reach from the ruleset and was not affected.

## How to reproduce

```bash
source v2/env.sh
"$LANESIM_PY" v2/studies/s2_waves/predict.py     # the coarse model, about a minute
"$LANESIM_PY" v2/studies/s2_waves/run_book.py    # the engine on all 20 scenarios
"$LANESIM_PY" v2/studies/s2_waves/report.py      # the numbers quoted below
"$LANESIM_PY" v2/studies/s2_waves/sweep.py       # 26 rulesets by 10 scenarios, a few minutes
```

Every scenario is in the viewer's library with its prediction and its measured history (`v2/data/scenarios.json`, `v2/data/scenario_results.json`). `artifacts/v2/s2/book_results.json` holds the engine's and the coarse model's summaries side by side, with the final state digest of each run.

## Predictions against measurements

"Reaches the tower" means a minion stands at |x| ≥ 1,134 on the enemy side. Times are game clock.

| | Prediction | Measured | Result |
|---|---|---|---|
| P-1 | The standard game is its own mirror image for 20 minutes | Fronts and counts mirror at every sample. The symmetry test compares every field at every tick of a 20-minute game. | Met. It tests the engine's symmetry, not a wave behaviour. |
| P-2 | Fights outlast the wave interval. Peak of 10 to 16 living minions per team, no failure. | Minions carry over at every wave. Peak 13. No failure. | Met |
| P-3 | `fight-6v6` ends in a double kill after 42 to 62 s | Both sides dead on the same tick at 46.9 s (coarse model 46.6) | Met |
| P-4 | `fight-7v6`: 3 to 5 survivors, 700 to 1,300 HP, in 22 to 35 s. `fight-9v6`: 5 to 7 survivors, 1,400 to 2,100 HP, sooner. | 4 survivors with 750 HP at 28 s. 7 survivors with 1,723 HP at 20 s. | Met |
| P-5 | `nudge`: 100 HP on one melee minion decides the lane, team 1 at team 0's tower before 4:00 | Team 1 reaches the tower at 2:42 in the book's one run. The audit's 60 variants show that run is one draw: below one whole minion the direction is close to arbitrary. | Met in the letter only. See "The direction of a small difference". |
| P-6 | `plus-1-caster`: the fight moves to team 1's side without returning, tower between 1:50 and 3:10 | Tower at 2:17. The fight's midpoint went out to x = 141 at 1:45, back to about 0 at 1:55, then on. | Missed by its own test (the fight turned back once). The arrival time was inside the predicted window. |
| P-7 | Order of arrival: `plus-wave`, `plus-3-casters`, `plus-1-caster`. `thin-casters` within 30 s of `plus-3-casters`. | 1:45, 2:11, 2:17. `thin-casters` at 1:42, 29 s before `plus-3-casters`. | Met, the last one narrowly |
| P-8 | No surplus stalls between x = 300 and the tower's reach | None of the five surplus scenarios stalled there | Met |
| P-9 | `crash-1-wave`: in reach near 0:56, dead between 1:12 and 1:30 | In reach at 0:56, the last of the wave dead between 1:12 and 1:16 | Met |
| P-10 | After that crash the lane bounces, team 1 at team 0's tower between 2:10 and 3:40 | No bounce. From 1:20 the game is an exact mirror again and stays one for 15 minutes. | Missed |
| P-11 | The lane goes from tower to tower, 2.5 to 3 minutes between crashes | In the thirteen scenarios that bounce it never settles in 6 to 16 minutes. The time between successive crashes is 1 to 2.5 minutes, about 1.5 on average. | "Never settles" met, the period missed |
| P-12 | `crash-3-waves`: the stack takes at least 30% of the tower's HP | The stack took 1,567 of 9,000 HP, 17%, and was dead by 2:00 | Missed |
| P-13 | `siege-surplus` reaches the tower sooner after contact than `plus-1-caster` | 25 s after contact, against 55 s | Met |
| P-14 | `siege-crash`: the wave lasts 8 to 12 s longer under the tower | About 28 s against about 19 s | Met |
| P-15 | `hold-0` to `hold-6`: no fight stays outside the tower for 45 s. With 2 or 3 extra casters team 1 is in the tower's reach within 15 s. With 4 or 6 the tower falls (low confidence). | The midpoint left the band after 33 s with none, and after 11, 10, 9 and 8 s with 2, 3, 4 and 6. Every one bounced. No tower fell: the lowest stood at 90.6% after 6 minutes. | Met on the part stated in advance (team 1 in the tower's reach within 15 s). The band measure was written after the runs, so the 33 s figure is a description, not a test. The low-confidence part was wrong. |
| P-16 | `late-waves`: fights form at x = 700 ± 100 and stay | Every fight's midpoint was x = 700. Nobody reached a tower. | Met, and it could not have failed: the scenario is an exact mirror about x = 700, as the audit notes. |
| P-17 | `after-14`: the peak count is higher after 14:00 | 13 before 14:00, 11 after | Missed |

Our first tally was 13 of 17 met in full or in their main part. The audit's tally is stricter and we adopt it: 2 predictions that could not fail (P-1, P-16), 9 met (P-2, P-3, P-4, P-7, P-8, P-9, P-13, P-14, P-15), 1 met in the letter only (P-5), and 5 missed (P-6, P-10, P-11's period, P-12, P-17). No miss led to a change of a value.

## The hypotheses

- **H-1a holds, for a trivial reason.** Symmetric waves stay at the midpoint because the game is an exact mirror and nothing in it is random. That says nothing about stability.
- **H-1b is half right, for surpluses of a whole minion or more.** A one-time surplus grows. It does not stop or reverse beyond the midpoint: in every surplus scenario it reached the tower within one to two wave intervals of the first advantage. The reason is the one the model gave. Between the towers the defender's reinforcements arrive at most 6.5 s earlier, and fights last 25 to 45 s, so the offset is too small to stop an advantage that the square law keeps enlarging.
- **H-1c holds when the crash overlaps the defender's next wave, and only then.** See the first miss.

## The misses, and what caused each

### A single early wave does not bounce (P-10)

The first wave reaches the tower's reach at 0:56. The tower kills the last of it between 1:12 and 1:16. Team 1's second wave passes its own tower at 1:16.5. The crash was over three to four seconds before the defender's next wave could engage (the audit's measurement: the last minion dies at 73.1 s, and no team 1 minion has a target before 81.1 s, by which time it is the next team 0 wave). So that wave fought nothing, lost nothing, and met team 0's second wave at the midpoint on equal terms. From 1:20 the recorded history is an exact mirror.

The coarse model predicted a bounce because its tower is slower: it has no target-switch detail, and its minions stop 250 units short of the tower's x, so they stay alive a few seconds longer and overlap the next wave. The difference between the two is a few seconds of tower time, and the outcome turns on it.

The sweep supports this reading. `crash-1-wave` showed no return in all 25 varied rulesets, including a tower windup of 0.4 s and the tower on the path. (The 40/60/12% variant does not slow the tower against melee minions or casters, which still die in 3 and 2 shots, so it is no evidence here.) `siege-crash`, where the siege minion keeps the wave alive about 9 s longer, bounced in all 25. Our reading is that a crash bounces when it lasts until the defender's next wave arrives. That is argued from these scenarios and is not shown as an equivalence. The audit moved the removal by up to 4.7 s without producing a bounce, and a whole second wave removed at 1:22 did bounce. Later waves are larger and carry over, which is why every other scenario bounced.

This is a finding about timing, and it is the kind of thing the owner can check in the reference game: does the very first wave, crashed alone at 0:56, pull the next one back?

### The lane swings faster than predicted (P-11)

The coarse model had the pushing side stand at the edge of the tower's reach for one to two minutes while the defender built a surplus. In the engine the pushing wave walks into the reach and dies within about 20 to 30 s, and the defender's surplus then crosses the lane in under a minute. We have not established the cause. Two candidates, neither tested: in one dimension the coarse model's casters can stand outside the tower's reach and still hit the defenders, while the engine's casters follow their targets in. And the coarse model's minions never dive past the front line, while the engine's do (see below).

### The stack does less to the tower (P-12), and no tower falls (P-15)

The note gave this low confidence for the right reason. In the coarse model all 18 minions hit the tower at once. In the engine a minion attacks the tower only while no enemy minion is in its acquisition range, melee minions must walk 321 sideways to reach it, and the tower with the defending waves kills the stack in under a minute. Across all scenarios an untouched lane took 2% to 36% of an outer tower's HP in the 6 to 16 minutes each one ran. With no champions, outer towers do not fall to minions before 15:00 in any scenario we ran.

### Fewer minions alive after 14:00, not more (P-17)

The prediction counted only the faster schedule. It missed that attack damage grows faster than HP: from the first wave to 14:00 a caster's damage rises from 21 to 47 while a melee minion's HP rises from 465 to 780. Fights therefore end sooner and fewer minions carry over. Siege waves also have one melee minion fewer from 14:00.

## Behaviour we did not expect

1. **Melee minions dive onto the casters, and the fronts interleave.** Once the enemy melee line is dead, or when a fresh wave arrives at a fight where only casters are left, melee minions walk through to the enemy casters. Team 0's foremost minion is then further forward than team 1's foremost minion is back. This follows from the target rule (the closest enemy that is attacking an ally) and from melee reach.
2. **Two waves can pass through each other.** At 18:48 of the standard game each team's last casters died on the same tick while each team's two surviving melee minions stood among them, 770 apart and back to back. Neither pair had an enemy within its 500 acquisition range, so both marched on, met the next enemy wave near the enemy tower and died there. It happened once in 20 minutes. Whether the reference game allows it depends on how far a minion looks for a target after a fight, which O-29 and the missing leash rule cover.
3. **Removing three casters is slightly stronger than adding three.** `thin-casters` reached the tower 29 s before `plus-3-casters`. The removed casters had already drawn fire and done no more damage, while the added ones arrive behind their wave.
4. **Nothing holds near a tower without upkeep.** With equal numbers the side nearer its own base wins and pushes out within 33 s. With two or more extra casters the attackers are in the tower's reach within 11 s. We did not find a count that holds. The model said a hold is an unstable balance, and the engine agrees.
5. **The exact mirror is fragile in one more way than expected.** The first acceptance tests found that adding the same pushes in a different order for the two teams changed one coordinate by one unit in the last place at tick 3,714, and the mirror was gone from there. The order is now fixed (allies first, then enemies). It shows how little it takes.

## The direction of a small difference

In the book's run the team that lost 100 HP on one minion was pushed in. The sweep showed the direction flip under one assumed value. The audit then ran 60 variants in the base ruleset, with the damage on each of the six minions of the first wave and five amounts.

| Damage at 0:52 | Over the six minions |
|---|---|
| 1 HP | The game returns to the mirror in all six |
| 10 HP | No tower reached in four. The damaged team is pushed in, late, in two. |
| 50 HP | The damaged team reaches the enemy tower first in four |
| 100 HP | The damaged team reaches the enemy tower first in two |
| 200 HP | The damaged team is pushed in first in all six |

So the model note's sentence "any small difference then decides it" is wrong in two ways. A difference of 1 HP dies out. And a difference below about one minion, when it breaks the mirror, sends the lane to a tower without telling us which. The cause is that hits are discrete: a few HP change the tick on which a minion dies, that changes who targets whom, and the outcome follows from that chain and not from the size of the advantage. A whole-minion difference is robust: in 16 of the audit's 16 runs with one minion added or removed, the advantaged team reached the tower first.

## What these findings depend on

The audit's finding M-5, which we accept. Two properties of the engine stand under the main results, and the reference game may have neither.

- **Focused fire.** Every minion picks the closest enemy that is attacking an ally, so a wave concentrates on one target and the square law applies in full. The game's files hold crowd-aware targeting constants that V2 does not model (O-29). If the reference game spreads its fire, advantages grow more slowly there, and "a surplus always reaches the tower" and "the lane never settles" may not hold.
- **Exact determinism.** With no random draw the mirror is either exact or broken. The reference game has small asymmetries all the time. What a real lane does left alone is closer to our broken-mirror scenarios than to `neutral`.

The results on this page are statements about this engine under its assumed values. None is yet a statement about the reference game.

## The sensitivity sweep

Ten scenarios under 25 varied rulesets. The full table is `artifacts/v2/s2/sweep.md`. A cell there is an outcome class: who reaches a tower first, in which 30 s bucket, and when the other side first reaches the opposite tower.

Outcomes that no variant changed:

- The even fight is a double kill. One extra caster wins with 3 or 4 survivors.
- The standard game reaches no tower in 10 minutes.
- A surplus reaches the tower. The first arrival of `plus-1-caster` moved by at most one bucket.
- `crash-1-wave` does not bounce. `siege-crash` and every `hold` scenario do.
- Which side enters a tower's reach first in the `hold` scenarios.

Outcomes that depend on a guessed value:

- **The time of the return crash** moved by one to five buckets (30 to 150 s) under most variants. The largest shifts came from the march lookahead and the separation speed. The period of the tower-to-tower swing is therefore not a result we can state to better than about a factor of two.
- **The direction in `nudge`** flipped under one variant, as above.
- **The survivor count of `fight-7v6`** is 3 or 4 depending on windups, missile speed, acquisition range, range measurement and the collision radius.

The lane's half-width (400 in place of 600) changed nothing. The grace threshold at 35% changed timings by one bucket in three scenarios and no qualitative outcome, so O-34 can wait for champions.

Most single-bucket changes sit at the edge of a 30 s bucket, so the count in the table's last column overstates how much each value matters. The table is a screen for which outcomes are fragile. It is not a ranking of values.

## Calibration targets

Every target of wave_model.md §4 has a C++ test that computes the expected number from the ruleset and passes in all five presets (walkthroughs/s2.md lists them). These tests show that the engine does what the ruleset says. They are not measurements of the reference game. The values the owner can measure in practice mode are listed in decisions.md as flags and as O-31 to O-34.

## Limits

- One machine, one run per scenario. The engine is deterministic, so a rerun gives the same digests, and that is all a rerun shows.
- The coarse model and the scenario metrics were written by the same author as the engine. The audit (`artifacts/v2/s2/audit_a1_2026-12-14.md`) is the independent view.
- The thresholds of the predictions are wide. A met prediction means the engine and a much simpler model agree on direction and rough size, not that either matches the reference game.
- Nothing here compares the engine with the reference game at wave level. That is review H2.
