# Audit follow-up: results, 2026-12-10

*Status: completed, exploratory. The [plan](audit_followup_plan_2026-12-10.md) wrote down a prediction for each of
ten tasks before any result existed. This document compares each prediction with what we measured. Nothing here is a
registered study, and no result changes a registered M5 verdict. A result that matters needs a registered
replication.*

All ten tasks ran to completion with exit code 0. The scripts, logs and per-task `summary.json` files are in
`runs/audit_2026-12-10/` (git-ignored). The run used no `--confirm-*` flag and changed no tracked code, record or
existing checkpoint.

## 1. Summary

Leads are earned gold at turn 114 unless a row says otherwise. Intervals are 95%.

| # | Task | Prediction | Result | Verdict on the prediction |
|---|---|---|---|---|
| 1 | Temperature | Argmax leads the sampled self by +1 to +2.5 | +1.62 (om) and +1.75 (sp), every final positive | Held |
| 1 | Attackers against an argmax target | The attacker's lead shrinks by more than half | 2.89 to 2.31 (om), 1.14 to 0.64 (sp) | Failed |
| 1 | om − sp with both at argmax | Stays negative | −1.14 [−1.70, −0.58] | Held |
| 2 | Exposure | om − matched snapshot between −0.25 and +0.1 | −0.10 [−0.59, +0.39] | Held, with a wide interval |
| 3 | Belief at the prior | The gain against library styles drops by 1 to 4 | Drops by 5.06 [4.21, 5.92] | Failed, the drop is larger |
| 3 | Belief against competent opponents | No change | +0.39 [+0.07, +0.72] | Failed, a small effect exists |
| 4 | Battery equivalence | Fewer than half of the alternatives shown within 0.2 | 55 of 63 (om) and 59 of 63 (sp) | Failed |
| 4 | Battery on controls | Always-Shove fails wave management, a control passes two behaviours | Always-Shove holds it, every control passes at least two | First part failed, second held |
| 5 | Cross-play | Intransitive triples with attackers, equilibrium weight on sp finals and attackers | 14 triples of 4,060, equilibrium 78% sp finals and 15% sp attackers | Held |
| 6 | Per-state Nash gap | Cross-fitted gain of +0.02 to +0.10 per state | −0.05 [−0.10, +0.00] for `sp:0` | Not confirmed, the instrument lacks resolution |
| 7 | Constants | At least two forced-action signs flip under ±25% | None of 128 comparisons flips | Failed |
| 7 | Safe slope at zero | The weaker side stands back more | 0.08 in one of 12 cells, 0 elsewhere | Failed |
| 7 | Ganks off | The cost of skipping Recall shrinks | −0.64 to −0.42, inside the noise | Direction held, not resolved |
| 8 | Census | Less than 20% of transitions before turn 94 | 28.9% | Failed |
| 8 | Cache | Hit rate under 30% | 9.5%, no measurable speed-up | Held |
| 9 | Entropy anneal | +0.5 to +1.5 over the control at temperature 1 | +0.79 ± 0.65, three of three lineages positive | Held |
| 10 | 160-turn games | Turn-94 lead of 0 to +0.5, interval includes 0 | +0.36 ± 0.47 | Held |

About half of the predictions failed or were not confirmed. The failures matter as much as the successes, and §3
lists what each changes in the audit.

## 2. Results by task

### Task 1: evaluation temperature

Each of the 12 M5 finals played itself at temperature 1 with one seat at a lower temperature, on 128 seat-swapped
pairs. The unit of the intervals is the training seed.

| Temperature of the focal seat | om | sp |
|---|---|---|
| 0.7 | +0.79 [+0.53, +1.04] | +0.98 [+0.65, +1.31] |
| 0.5 | +1.24 [+1.05, +1.43] | +1.26 [+0.81, +1.70] |
| 0.25 | +1.72 [+1.39, +2.06] | +1.50 [+1.30, +1.69] |
| 0 (argmax) | +1.62 [+1.40, +1.85] | +1.75 [+1.61, +1.89] |

Every final gains by sharpening its own distribution. Most of the gain is reached at 0.25.

Against its own attacker (64 pairs), a final's lead is:

| Final / attacker | om | sp |
|---|---|---|
| sampled / sampled | −2.89 [−5.45, −0.33] | −1.14 [−2.06, −0.22] |
| argmax / sampled | −2.31 [−5.84, +1.22] | −0.64 [−1.46, +0.18] |
| sampled / argmax | −5.51 [−9.46, −1.55] | −3.04 [−4.47, −1.61] |
| argmax / argmax | −5.28 [−9.83, −0.73] | −2.31 [−3.00, −1.62] |

Sharpening the target recovers about 0.5 gold, not half of the attacker's lead. Sharpening the attacker adds 1.9 to
2.6 gold to its lead. The registered attacker numbers, which sampled both sides, understate what the attackers found.

Head to head, om − sp is −0.44 [−0.72, −0.16] at temperature 1, −0.88 [−1.28, −0.48] at 0.25 and −1.14 [−1.70,
−0.58] at argmax. The temperature-1 values reproduce the registered P2b cell per seed.

### Task 2: self-play exposure

The om runs spent about 21.8M of their 32.8M transitions in self-play. We compared each om final with the sp
snapshot of the same seed at the same self-play count, on 256 pairs.

| Comparison | Lead |
|---|---|
| om against the matched sp snapshot | −0.10 [−0.59, +0.39] |
| om against the sp final | −0.49 [−0.71, −0.27] |
| Difference, same chance seeds | +0.39 [+0.11, +0.67] |
| om − matched snapshot against the 10 C_hist opponents | −0.12 [−0.43, +0.18] |
| sp final − matched snapshot against C_hist | +0.44 [+0.18, +0.70] |

Interpretation. The last 11M self-play transitions are worth about 0.4 gold to the sp arm, which is the size of the
registered om − sp gap. At matched exposure we detect no gap, although the interval still admits one of half a gold.

### Task 3: the belief input

The om finals played with the belief live and with the belief held at its prior, 32 pairs per opponent.

| Opponents | Live | Prior | Live − prior |
|---|---|---|---|
| Six library styles (S_in) | +16.92 [+16.48, +17.36] | +11.86 [+11.15, +12.56] | +5.06 [+4.21, +5.92] |
| Ten C_hist opponents | +0.78 [+0.53, +1.02] | +0.38 [−0.04, +0.81] | +0.39 [+0.07, +0.72] |
| Live against prior, direct (128 pairs) | | | +0.16 [−0.25, +0.58] |

By style, the difference runs from +2.54 (`g_bully`) to +9.17 (`g_safe`). The belief carries more of the
exploitation than we predicted. One caveat applies. A network trained with a moving belief has rarely seen a belief
frozen at the prior late in a game, so part of the drop may be an off-distribution input and not lost information.

### Task 4: the strategic battery

**Re-analysis (4a).** We re-read the stored per-rollout records of all 12 finals. Every registered verdict and gap
reproduces exactly (maximum gap difference 0.0). Pooled over the six seeds, a one-sided test at the 0.2 margin gives:

| Arm | Alternatives | Shown not to beat the policy by 0.2 | Shown to beat the policy | Unresolved |
|---|---|---|---|---|
| om | 63 | 55 | 1 | 7 |
| sp | 63 | 59 | 1 | 3 |

The unresolved and beaten rows are all in the constructed families (freeze, trade and zone). Within a single seed
the picture differs. The half-width of the best alternative's interval has a median of 0.27 over the 72 verdict
cells, and only 4% of cells have a half-width at or below 0.2. Of those cells, 32 read "holds, resolved", 35 "holds,
unresolved" and 5 "fails, unresolved".

Interpretation. The audit said the battery lacks the power to support "holds". That is right for one seed and wrong
for the pooled claim, which the six seeds together support.

**Controls (4b).** We ran the instrument on three policies that should not pass: uniform random, the always-Shove
script and a snapshot after 28,672 transitions. Each was read on its own states and on `sp:0`'s states. Gaps are in
gold, and "holds" means a gap of at most 0.2.

| Control, states | Wave management | Freezing | Trading | Concession | Recall |
|---|---|---|---|---|---|
| uniform, own | holds (+0.16) | fails (+0.94) | holds (+0.13) | fails (+1.06) | fails (+0.94) |
| uniform, sp:0's | holds (+0.16) | fails (+0.77) | fails (+0.22) | fails (+1.06) | fails (+1.09) |
| always-Shove, own | holds (+0.02) | fails (+0.58) | holds (+0.08) | holds (+0.00) | holds (+0.14) |
| always-Shove, sp:0's | holds (+0.04) | fails (+0.31) | holds (+0.06) | holds (+0.00) | fails (+0.45) |
| early snapshot, own | holds (−0.07) | fails (+0.78) | holds (+0.09) | fails (+0.85) | holds (+0.19) |
| early snapshot, sp:0's | holds (+0.01) | fails (+1.05) | holds (+0.06) | fails (+0.85) | fails (+0.57) |

The uniform policy loses to `sp:0` by 14.2 gold at turn 114 and still "holds" conditional wave management.

Interpretation. The battery asks whether one changed decision, followed by the policy's own play, pays. A policy
whose later play wastes the advantage passes that test. "Holds" for wave management and trading therefore does not
separate a good policy from a bad one. Freezing does separate them, since every control fails it. The design
differs from M5 in the ways `summary.json` lists, above all 24 natural states per family instead of 48 and one
policy per control.

### Task 5: cross-play

Thirty policies played every pair on 32 seat-swapped game pairs: the 12 finals, the 6 starting points and the 12
attackers. Mean lead of the row group against the column group:

| | om | sp | start | om attackers | sp attackers |
|---|---|---|---|---|---|
| om | | −0.48 | +0.30 | −1.30 | +0.08 |
| sp | +0.48 | | +1.00 | +1.25 | +0.21 |
| start | −0.30 | −1.00 | | +0.47 | −0.17 |
| om attackers | +1.30 | −1.25 | −0.47 | | −0.49 |
| sp attackers | −0.08 | −0.21 | +0.17 | +0.49 | |

- An om attacker beats its own target by 2.79 and the other om finals by 1.00. It loses to the sp finals and to
  the starting points. The om finals share a weakness that the sp finals do not have.
- An sp attacker beats its own target by 1.02 and loses to the other sp finals by 0.45. That exploit is specific to
  one network.
- We found 14 intransitive triples beyond 2 standard errors among 4,060. The five largest each contain an attacker.
- The maximin mixture of the matrix puts 78% on sp finals, 15% on sp attackers and 7% on `om:2`.

Interpretation. Strength is close to transitive among the finals and not among the attackers. A head-to-head lead
is a fair ranking of finals and a poor description of an attacker.

### Task 6: the per-state Nash gap

For 400 natural states of `sp:0`, 120 of `om:0` and 80 each of `sp:1` and `sp:2`, we estimated the stage-game payoff
matrix with 8 rollouts of 30 turns per joint action class and cross-fitted the best response.

| Policy | Cross-fitted deviation gain per seat | Naive gain | Gain of the modal action |
|---|---|---|---|
| `sp:0` | −0.05 [−0.10, +0.00] | +0.74 | +0.024 [+0.003, +0.045] |
| `om:0` | −0.05 [−0.13, +0.03] | +0.77 | +0.029 [−0.005, +0.059] |
| `sp:1` | +0.00 [−0.13, +0.13] | +0.72 | |
| `sp:2` | −0.04 [−0.14, +0.05] | +0.79 | |

The naive estimate picks the best of about ten noisy means and is biased upward by the full noise. The cross-fitted
estimate is biased downward, since it evaluates an action chosen on noisy data, and it does not detect a gain. The
per-state noise of about 0.6 gold is ten times the effect we predicted. The instrument would need several hundred
rollouts per action to answer the question.

The one resolved number is the modal action. Playing the policy's most likely action for one step gains 0.024 gold
for `sp:0`. That agrees in sign and rough size with task 1. Actions the policy plays with probability below 5% lose
0.12 gold on average when the cross-fit picks them, so we see no sign of a missing strategy among rare actions.

### Task 7: mechanics constants

`sp:0` was trained under the baseline constants, so its forced costs under a variant show the incentive facing a
fixed policy, not re-optimised play.

**Forced one-turn costs.** On 300 natural states we forced each of eight action classes for one turn under the
baseline, 14 variants of ±25% on seven constants, tower damage 2 and ganks off. No cost changes sign under the rule
"both more than 2 standard errors from zero with opposite signs". The baseline costs are small: −0.64 for skipping
to Recall, −0.36 for Ward, −0.30 for Trade and below 0.2 for the wave actions.

**Restricted games.** In the 12-plan matrix game the baseline equilibrium is a Shove plan with a reset. Shove plans
keep the equilibrium under 14 of the 15 variants. The exception is own-tower collection at 1.0 instead of 0.8, where
plain farming takes all the mass. This agrees with the M4.3d reading that the crash tax carries Shove.

**Concession.** With the Safe slope at zero the weaker side's equilibrium mass on standing back is 0.08 in one of
12 cells and 0 in the others. The slope does not explain why the weaker side never stands back.

**Ganks off.** Deaths fall from 9.0 to 3.0 per 1,000 champion-turns, and recalls from 45.7 to 38.7. Two thirds of
deaths in self-play involve the gank roll. The cost of skipping Recall moves from −0.64 to −0.42, within noise.

### Task 8: training data and the cache

In 208,220 transitions collected the way the sp arm trains, 28.9% fall before turn 94, 17.4% in turns 94 to 150 and
53.7% after turn 150. A champion is at the level cap in 70% of all transitions. The archive share is 23.8%.

The lane-step cache hits on 9.5% of calls under trained play. Wall time with the cache on was 1.02 times the time
with it off. The machine was loaded during the timing, so we read this as "no measurable speed-up", not as a cost.

### Tasks 9 and 10: training pilots

Three lineages continued from the sp finals for 8,192,000 transitions per arm. The control kept the M5 settings. The
anneal arm stepped the entropy coefficient 0.03, 0.02, 0.01, 0. The short arm played 160-turn standard games.
Intervals are over three lineages.

| Comparison | Turn 94 | Turn 114 |
|---|---|---|
| anneal − control, both at temperature 1 | +0.80 ± 0.26 | +0.79 ± 0.65 |
| anneal − control, both at argmax | +0.17 ± 1.20 | +0.24 ± 1.12 |
| short − control, both at temperature 1 | +0.36 ± 0.47 | +0.30 ± 0.68 |
| short − control, both at argmax | +0.50 ± 1.53 | +0.59 ± 1.89 |

| Arm | Gain of argmax over the sampled self | Policy entropy in self-play |
|---|---|---|
| control | +1.65 ± 0.64 | 1.55 |
| anneal | +0.69 ± 0.98 | 0.93 |
| short | +1.75 ± 0.94 | 1.55 |

The annealed policy beats the control when both sample, in all three lineages. The lead mostly disappears when both
play argmax. Its self-sharpening gain falls by more than half and stays above zero. The short games show no loss at
this size.

## 3. What changes in the audit

Stronger than the audit claimed:

- **Finding 2.2, the entropy tax.** All 12 finals gain 1.6 to 1.75 gold by playing argmax. Training with a falling
  entropy coefficient removes more than half of that gain. Evaluation at temperature 1 measures a policy the
  training did not optimise.
- **The exposure confound.** The om − sp gap is not detected at matched self-play exposure. "Opponent modelling
  costs competence" should read "the package, with a third of its training spent on fixed opponents, ends 0.4 gold
  behind".
- **Attackers.** Sampling the attacker understates its lead by about 2 gold.

Weaker than the audit claimed:

- **Battery power.** The pooled verdicts are supported. The lack of power is a per-seed property.
- **Tuned constants.** No behaviour of `sp:0` changes sign under a ±25% change of seven constants. The one fragile
  constant we found is own-tower collection.
- **Game length.** 29% of training data is lane-phase data, not under 20%.
- **The belief input.** It carries about 5 of the gold gained against library styles, more than the training mix
  explanation predicted.

New:

- **"Holds" is not a quality test** for wave management and trading. A random policy passes.
- **The om finals share a weakness.** One om attacker beats the other five om finals by 1.0 gold on average.
- **The per-state Nash gap is out of reach** at 8 rollouts per action.

## 4. Decisions this opens

Each is unresolved and waits for review. None has been acted on.

1. State the evaluation temperature in every reported lead, and decide whether argmax or 0.25 becomes the default
   beside temperature 1.
2. A registered study of the entropy schedule. The pilot supports it.
3. Reword the M5 competence finding in `docs/findings.md` in a later correction, with task 2 as exploratory
   evidence.
4. Redesign the battery's pass rule so that a control fails it, for example by scoring a behaviour against a
   reference policy's continuation.
5. Remove the lane-step cache. It needs a determinism re-check, since the cache is a tested exact memo.
6. A larger pilot of 160-turn games. The pilot shows no loss and no resolved gain.

## 5. Deviations and limits

- Task 4b used 24 natural states per family, not M5's 48, and one policy per control.
- Task 6 spent 11.7 of its 16 core-hours. The om policy cost four times more per state than `sp:0`, so it has 120
  states.
- Task 7 had no field to turn evasion off, so the concession games ran the reverse case (`position_rule="m2"`),
  which changed nothing.
- Task 10 used an archive probability of 0.262 per game to keep the archive's share of transitions near 25%.
- The pilots reset Adam, the collector and the snapshot pool at each of four chunks. The control did the same.
- The machine ran about 20 worker processes on 12 cores for the first hours. This slows jobs and changes no
  result, since every rollout is seeded. It does make the task 8 timings unreliable.
- Three lineages give wide intervals. A pilot result means "worth a registered study" or "not worth one".
