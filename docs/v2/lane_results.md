# Lane results with champions

Status: stage S3, 2026-12-15. This page reports what the engine did on the lane book, the thirteen scripted scenarios with champions, and compares each with the expectation written before it ran. The independent audit of S3 (`artifacts/v2/s3/audit_s3_2026-12-15.md`) then checked the stage. It found one defect in the engine, which is corrected, and several errors in an earlier version of this page, which are corrected here. The numbers below are those of the corrected engine. The section on the order of events says what changed between runs.

These are observations of the simulator. None is a claim about the reference game, and none is a research finding. Nothing here has been compared with real play.

## The order of events

The expectations are the `prediction` texts in `v2/studies/s3_lane/lane_book.py`. The file's SHA-256 before the engine ran any scenario is the first entry of `artifacts/v2/s3/predictions_hash.txt`, with a timestamp. The work was uncommitted at the time, so the order is consistent with the tree and not provable from it. That is the same weakness the S2 audit named, and it has the same remedy: the owner commits the predictions of the next stage before its scenarios run.

Four things happened after the first run.

- The setup of `tower-dive` was corrected. Champion 1 stood 164 units in front of its tower, and champion 0 could attack it for 20 s from outside the tower's range. The scenario never tested the tower. Champion 1 now stands behind its tower. The prediction text did not change. The second hash in the record is the file after this change.
- The two attacking controllers got a rule: walk out of an enemy tower's range when the tower has no minion to shoot. We added it because the pushing controller died twice in five minutes in the first run, and we took the tower for the cause without checking. The audit checked: enemy minions killed it, about 150 units outside the tower's reach. The rule stayed, it did not address the deaths, and the controller still dies once in five minutes. Nothing from the first run is on record, so the audit could not check our account of it.
- One measurement in the runner was fixed. The first version found the recall's arrival at tick 0, before the champion had been placed in the lane.
- After the audit, one engine rule was corrected and the book was run again. Minions moved before champions in each tick. A minion closed in on where a champion had been, the champion then stepped away, and a champion that kept walking could never be hit (audit finding M-1, decision D-89). Champions now move first. This is the only change to a game rule made after the first run. It was made on the audit's evidence about the tick, and not to move any scenario toward its expectation. It moved numbers all the same: `farm-mirror` went from 38 credited minions each to 34, `lasthit-vs-push` from 27 and 18 to 20 and 23, and champion 1's loss in `trade-into-wave` from 248 HP to 219. No verdict changed side except the share clause of `lasthit-vs-push`, which was "met in the letter only" at 54% against 55% and is met at 39% against 54%.

One prediction was written with knowledge of a result. The benchmark had already shown 104 credited minions in 20 minutes for the last-hitting controller against the pushing one. The text of `farm-lasthit` says so.

## How to reproduce

```bash
source v2/env.sh
"$LANESIM_PY" v2/studies/s3_lane/run_lane_book.py           # the engine on all 13 scenarios, a few seconds
"$LANESIM_PY" v2/studies/s3_lane/run_lane_book.py --check   # writes nothing, fails if a number moved
```

Every scenario is in the viewer's library with its expectation and its measured result (`v2/data/scenarios_s3.json`, `v2/data/scenario_results_s3.json`). `artifacts/v2/s3/lane_book_results.json` holds each summary with the final state digest of its run.

## Expectations against measurements

"Credited" means the champion's attack was the killing hit under the rule of D-79. The share is credited minions over all enemy minions that died in that run. Times are game clock.

| Scenario | Expectation | Measured | Result |
|---|---|---|---|
| `farm-lasthit` | 50% to 75% of dying enemy minions credited in 5 minutes. The fight drifts toward team 1, slowly. | 27 of 50, 54%. Team 0's wave stood in team 1's tower range at 2:16. | Share met. "Slowly" missed. |
| `farm-push` | Team 0's wave at team 1's tower before 3:00. Under half of the minions credited. | At the tower at 1:31. 16 of 50, 32%. The controller died once, to minions. | Met. The death was not predicted. |
| `farm-mirror` | An exact mirror. Each creep score within a few of the empty-lane run. | 34 and 614 gold on both sides, the fight at x = 0 throughout. 34 is 7 more than 27. | The mirror clause cannot fail. The creep score clause is missed. |
| `lasthit-vs-push` | Team 1's wave in team 0's tower within 3 minutes. The last-hitter's share falls below its empty-lane share. Team 1's champion enters the tower's range only while minions take the shots. | In the tower's range at 1:20. 39% against 54%. The audit found the tower shooting team 1's champion with no team 1 minion in reach. | Two clauses met, the third missed. |
| `under-tower` | 4 to 7 of 12 credited: most melee minions, almost no casters. | 6 of 12, all melee. | Met |
| `hold-1-lasthit` | H-2: the fight stays outside the tower's reach for at least 90 s. | It entered at 0:14. With no champion (`hold-1-empty`) it entered at 0:46. | Missed |
| `hold-3-lasthit` | The same. | It entered at 0:11. With no champion at 0:10. | Missed |
| `trade-into-wave` | Champion 1 loses 129.6 HP. Champion 0 loses 80 to 200 HP to the minions that answer. Team 0's minions do not join in. | Champion 0 lost 102 HP. Champion 1 lost 219 HP. | Met for champion 0. Missed for champion 1. |
| `trade-alone` | Champion 1 loses 129.6 HP, champion 0 none. | 129.5 and 0. | Met |
| `tower-dive` | The tower turns on the tick after the first attack lands. Champion 0 dies to the third shot after three or four attacks. | First hit on tick 89, the tower turned on tick 90. Three shots, three attacks landed. | Met, after the setup correction |
| `recall-return` | At the fountain 8.0 s after the order. Back at x = -1000 at 0:36.7. | 8.03 s after the order. Back at 0:36.67. | Met |

Our first tally counted 5 met in full, 4 in part and 2 missed. The audit's tally is stricter and we adopt it. Informative and met in full: `farm-push`, `under-tower`, and `tower-dive` after its setup change. Restatements of arithmetic that a C++ test already checks, met: `trade-alone` and `recall-return`. Met in part: `farm-lasthit`, `trade-into-wave` and `lasthit-vs-push`. Missed: `farm-mirror` (its one clause that could fail), `hold-1-lasthit` and `hold-3-lasthit`. The two `-empty` scenarios are comparisons and carry no expectation of their own.

## The misses, and what caused each

### Hypothesis H-2: a last-hitting champion does not hold a wave

H-2 says that a scripted controller that only last-hits and positions itself holds the fight outside its own tower's range for at least 90 s. In both scenarios that test it, the fight entered the tower's reach within 15 s.

The scenarios start from the S2 `hold` setups: the fight stands 40 units outside the tower's reach, and team 1 has one or three extra casters. S2 already showed that this fight does not stay there untouched. The question for S3 was whether a last-hitting champion changes that. It does not, for two reasons.

- The controller attacks only minions that one attack kills. Those minions were about to die. It removes each a fraction of a second early and changes the count of living enemy minions by almost nothing. It has no rule that would keep a number of enemy minions alive or thin a wave to a size.
- In `hold-1-lasthit` the champion made things worse. Team 0's three melee minions died within the same second. The enemy melee minions then had no minion inside their 500 search range, because team 0's casters stand 420 behind their melee line. They took the champion, which stood between the two lines, as their only target. The controller walked back behind its casters, and the minions followed it into the tower's reach. With no champion the same minions marched on at their own pace and arrived 32 s later.

The second point follows from D-81: an enemy champion is a minion's last choice, and a minion drops it only when it leaves the minion's search range. Whether the reference game does the same is open question O-52. It is the first thing to try by hand in the viewer.

H-2 is recorded as not supported. No value was changed in response.

### A trade into a fighting wave cost the defender more than the attacker

Champion 0's three attacks dealt 129.6 HP as computed. Champion 1 lost 219 HP. The other 90 HP came from team 0's minions, which the prediction said would not join in.

They did not answer a call for help. Champion 1 attacked nobody, so there was none. What happened is this. Four of team 1's six minions, the three melee minions and one caster, turned on champion 0 for about six seconds. While they chased it they did not fight team 0's wave. Team 0's wave killed all six for the loss of two. The four team 0 minions left had only champion 1 inside their search range and attacked it, as any minion does with a lone champion in reach.

So the call for help has a second price in this simulator, paid by the side that answers it: the minions that leave the fight lose it. Whether that matches the reference depends on how long the reference's minions stay on a champion (O-45).

### Two last-hitting champions earn more than one

In the empty lane the last-hitting controller's own wave wins every fight, a little sooner each time, and by 2:16 the fight is at the enemy tower, where the tower takes kills. In the mirror game the two champions cancel each other. The fight stays at x = 0, both champions reach every minion, and each is credited with 68% of the minions that died.

### The drift in the empty lane was not slow

A last hit removes a minion a fraction of a second before its wave would have. The prediction took that for a small effect. It adds up: team 0's wave reached the tower's range 136 s into the game, against 91 s for the controller that attacks without pause.

## What the scripted controllers are worth

| Controller | Scenario | Credited | Enemy minions that died | Share |
|---|---|---|---|---|
| Last-hitting | `farm-lasthit`, empty lane, 5 minutes | 27 | 50 | 54% |
| Last-hitting | `farm-mirror`, against itself | 34 | 50 | 68% |
| Last-hitting | `lasthit-vs-push` | 20 | 51 | 39% |
| Last-hitting | `under-tower` | 6 | 12 | 50% |
| Pushing | `farm-push`, empty lane | 16 | 50 | 32% |
| Pushing | `lasthit-vs-push` | 23 | 48 | 48% |

The acceptance script pins these numbers through `--check`. They are regression values. They are not a measure of how good a controller is. An earlier version of this page called the share an upper bound on what any controller could reach, and the audit showed that this is wrong (finding M-5): the number of enemy minions that die depends on the controller's own play, so the share of one game bounds nothing about another. The roadmap asks for a creep score as a fraction of a search-based oracle's. That oracle is not built (D-87), and the roadmap item stays open.

What the audit measured on the runs before the correction, which the share hides: in `farm-lasthit` the last-hitting controller launched 32 attacks for 26 credits, losing 6 to allied minions that landed the kill first, and it never attacked about 16 minions within its reach, which went from more than one attack's damage to dead between its looks. The pushing controller launched 128 attacks for 17 credits.

The last-hitting controller never begins an attack on a minion that one attack cannot kill. A test checks that over five minutes. It does not predict incoming damage.

Neither attacking controller has a rule about its own HP. The pushing one stands under an attack order at low HP until minions kill it, about once in five minutes.

## What the engine does that the owner should judge

These are the behaviours in the scenarios that rest on an assumed rule. Each has an open question in decisions.md.

- Minions take a lone champion inside their search range and follow it until it leaves that range (O-45, O-50, O-52). A caster or a siege minion whose target walks out of that range in the middle of its windup loses the attack, so drawing those minions costs a champion that keeps moving nothing. The audit measured it, and the one documented source describes no such rule (O-53). This is the first thing for the owner to judge.
- A windup on the enemy champion that is cancelled has still called the minions for 2.5 s, and the cancel gives the attack timer back (O-49).
- A missile follows a champion through its recall and lands on it at its fountain (O-54).
- The call for help starts when the attacker's windup begins, lasts 2.5 s from the last such start, and reaches only minions that have the attacker inside their own search range (O-49).
- A tower turns on the tick after the hit, and a windup in progress starts again (O-51).
- A champion can attack a champion that stands just in front of its tower from outside the tower's range. That is geometry: 550 range plus two radii of 65 is 680 between centres, and the tower reaches 815 from its own centre.
- Kill credit on a shared tick goes by the start of the attack, with a tie to the minion (O-18).
