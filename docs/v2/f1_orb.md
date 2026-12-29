# F1: does one ability change a decision?

Status: finished on 2026-12-28. The gate passed, and one learning pilot passed. Sections 1 to 6 were committed before any value was computed, and section 7 before the pilot ran. **It supports no research claim.**

## 1. The question

F1 adds one ability to the lane: a marked circle that lands after 0.6 s, for mana and with a cooldown ([walkthroughs/f1.md](walkthroughs/f1.md)). Before anything is trained we ask whether it matters for the decisions we study. If the ability leaves every decision where it was, training on it buys nothing. This is the owner's order of 2026-12-28: a small predefined set of situations, scripts first, learning only where the evidence justifies it (D-138).

## 2. The situations

Eight, from three kinds of decision. They are recipes as in [f0_decisions.md](f0_decisions.md) §2, rebuilt under mechanics version 5. Within a decision they differ in one condition where that is possible.

| Decision | Situations | What differs |
|---|---|---|
| **Wave management** | `wave_even`, `wave_ahead`, `wave_behind` | Even waves, three minions more for us, or their wave at our tower. 80% HP on both sides. |
| **Farming under threat** | `contest_healthy`, `contest_hurt` | 80% HP on both sides, or 35% against 90%. The enemy champion stands at the front in both. |
| **Trading** | `trade_ahead`, `trade_even`, `trade_outnumbered` | 80% HP against 40%, 60% on both sides, or 60% on both sides with three minions fewer for us |

Only `trade_even` is new. It gives `trade_outnumbered` a partner that differs in the minions alone, which F0 lacked.

## 3. Who plays

**One player and four rules for the Orb.** Every arm uses the same scripted player, on both sides and in every branch. It last-hits from behind its wave. Below 25% HP it walks clear, recalls and heals to 95%. It attacks an enemy champion that is below 25% HP when it has more HP itself and no tower would answer. The last two are new. At F0 almost nothing punished low HP, and the values of HP were distorted by it.

| Rule | When it casts |
|---|---|
| Off | Never. This is the lane of F0: a game without a cast is the same in mechanics versions 4 and 5. |
| Wave | At the minion with the most minions around it, if the circle holds three of them or kills two |
| Champion | At the enemy champion whenever it is in range, unless an enemy tower would answer |
| Mixed | At the champion if possible, otherwise at the wave while more than half the mana is left |

The rules aim at the place where the target was seen, 5 ticks ago. They do not lead a target, and no player dodges. Both are limits of this study.

**No player starts a fight under a tower.** An attack or a cast at the champion is not made from inside the range of a standing enemy tower, because a tower turns to whoever hits its champion.

**The two alternatives** are those of F0, with one change. "Push" now takes a last hit when there is one, and attacks the nearest minion otherwise. The old one never waited for a last hit, so it was worse than it had to be. Wave: push and last-hit, or last-hit only. Contest: stand forward for every last hit, or stay out of the champion's reach. Trade: attack the champion for 8 s, or keep farming. The window is 30 s.

## 4. What is measured

- 64 variants of each situation, each from both seats. The two seats are averaged first, and the 95% interval is over the variants.
- Both alternatives are played for 300 s with the same rule for the Orb on both sides.
- **The value** is the lead in earned gold of alternative A over alternative B. It is discounted with a half-life of 60 s first, and undiscounted second. It is the mean of the ten readings of the last 90 s, because a single reading swings with the waves (D-137).
- **What the Orb does to a decision** is the value under a rule minus the value under Off, over the same variants.

Two smaller measurements go with it. In three situations our side casts at the wave or at the champion for 60 s while everything else stays the same, which prices the choice of what to spend mana on. And each rule plays the player without casts from `wave_even`.

## 5. The gate

The Orb **moves a situation** when at least two of the three casting rules move its discounted value by at least 20 gold in the same direction, each with an interval that excludes zero. 20 gold is the pay of one melee minion, the margin of F0.

**Training is justified when at least two of the eight situations move.** One would hang the stage on one scene, which the owner ruled out. With 24 comparisons, one or two single cells may pass by chance. Two rules that agree in two scenes are unlikely to.

If the gate is not passed, the Orb stays in the simulator, scripts cast it, and nothing is trained on it. F1.5 follows in both cases.

## 6. What we expect

1. The Orb at the champion raises the value of a trade when ahead, because it finishes a target that walks away.
2. It lowers the value of contesting while hurt, because standing forward is now punished.
3. The Orb at the wave narrows the gap between pushing and last-hitting: both players clear faster.
4. Casting at the champion beats not casting by more than casting at the wave does.
5. At least two situations move.

## 7. The learning pilot, written before it ran

The gate passed (section 8), so one pilot runs. **The question is feasibility:** can self-play learn to use the Orb within the budget?

- **It starts from the 60M agent of F0.** `lanesim.rl.widen` copies its weights into the wider interface. New inputs start with weight zero, and the two casting verbs start at logit 0 in every state, which gives about 5 casts a minute when they are sampled.
- **Before training,** over 40 held-out starts and 10 minutes: the F0 agent without casts leads the timed last-hitter by 87 ± 43 gold and the pusher by 192 ± 69. **It loses to the timed `Harasser` by 1,888 ± 65,** with 4.2 deaths. That script last-hits and casts at the champion whenever it can.
- **Training** is the self-play of Checkpoint C: 1,024 games, a quarter of them against the last-hitter or the pusher. **The `Harasser` is not in the training,** so it tests what self-play found by itself.
- **The pass line.** The lower end of the 95% interval of the earned-gold lead is above 0 against each of the last-hitter, the pusher and the `Harasser`, all timed, at two evaluations in a row.
- **It ends** at the pass, at a plateau, or after 28 minutes. One seed.

## 8. What the scripts found

Discounted gold lead of alternative A over B, 64 variants. The 95% intervals are ± 5 to ± 30. **Bold** marks a cell that moved by at least 20 against Off with an interval that excludes zero.

| Situation | A over B | Off | Wave | Champion | Mixed | Moves |
|---|---|---:|---:|---:|---:|---|
| `wave_even` | push over last-hit | −12 | −23 | −6 | −22 | no |
| `wave_ahead` | push over last-hit | −50 | **−26** | −63 | **+41** | yes |
| `wave_behind` | push over last-hit | −25 | −21 | −42 | −17 | no |
| `contest_healthy` | stand forward over stay back | +63 | **+40** | **+25** | **+27** | yes |
| `contest_hurt` | stand forward over stay back | −40 | **+24** | −19 | **+10** | yes |
| `trade_ahead` | attack over farm | +40 | +28 | **−5** | +38 | no |
| `trade_even` | attack over farm | −42 | −33 | **+34** | **+43** | yes |
| `trade_outnumbered` | attack over farm | −57 | **−103** | **+13** | **−5** | yes |

**The gate passed: five of eight situations move, two were needed.** Undiscounted values, HP, deaths and kills are in `artifacts/v2/f1/orb_values.json`.

**The first run was thrown away.** In it a player followed its target under the enemy tower and died there, and those deaths carried the values. We added the rule "no player starts a fight under a tower", committed it, and ran everything again. The gate and the situations were not changed.

**What to spend mana on.** 60 s of casting at the wave instead of the champion costs 85, 78 and 138 discounted gold in `wave_even`, `contest_healthy` and `trade_even`. Over 300 s against a player that never casts, casting at the wave leads by 304 ± 21 gold, at the champion by 430 ± 21, and mixed by 298 ± 23.

**The expectations of section 6.** Numbers 4 and 5 held.

- Number 1 was wrong. The Orb did not make a trade when ahead more valuable. It made the even trade worth taking.
- Number 2 was wrong. Contesting while hurt became better, not worse. We have not isolated the reason. One candidate is that the Orb also farms from a distance, so standing forward pays more.
- Number 3 has no clear answer. The gap between pushing and last-hitting narrowed in one situation of three.

## 9. What learning found

### 9.1 The pilot passed

It ended by itself at the second pass in a row: 73.4 million agent transitions in 10.6 minutes of training, about 115,000 a second, one seed. Earned gold lead per 10 minutes over 40 held-out starts, greedy:

| Agent transitions | Last-hitter | Pusher | `Harasser`, never trained against |
|---:|---:|---:|---:|
| 0 | 87 ± 43 | 192 ± 69 | −1,888 ± 65 |
| 18.4 million | 1,365 ± 85 | 1,842 ± 106 | −61 ± 169 |
| 36.7 million | 1,587 ± 87 | 2,029 ± 91 | −232 ± 142 |
| 55.1 million | 2,484 ± 78 | 2,603 ± 95 | 1,031 ± 148 |
| 73.4 million | 2,346 ± 90 | 2,654 ± 85 | 818 ± 127 |

The lead over the `Harasser` rests on two evaluations of one seed.

### 9.2 What it does with the Orb

Ten minutes against each script, measured again on the same 40 starts:

| Against | Gold lead | Same agent, casts forbidden | Casts | Circles that hold the champion | Minions per circle | Deaths | Kills |
|---|---:|---:|---:|---:|---:|---:|---:|
| Last-hitter | 2,295 ± 70 | 1,005 ± 88 | 43 | 68% | 2.1 | 0.1 | 5.6 |
| Pusher | 2,686 ± 95 | 1,595 ± 116 | 43 | 62% | 2.2 | 0.1 | 7.0 |
| `Harasser` | 799 ± 115 | −1,691 ± 141 | 48 | 67% | 2.4 | 3.1 | 4.3 |

- It casts about once every 13 to 14 s, mostly at places that hold the champion and two minions at once.
- Without its casts it loses to the `Harasser` about as badly as the agent it started from. The lead comes with the Orb.
- Forbidding the casts is not the same as an agent trained without them. We did not train that second agent. Step 4 of f0_decisions.md §14 asked for it, and the gate and the pass had already answered the feasibility question.
- "Holds the champion" is counted on what the agent sees, 5 ticks late.

### 9.3 The decisions, with this agent playing on

The same situations and alternatives, cast with the mixed rule. After 30 s the agent plays both sides. Discounted gold lead of A over B:

| Situation | Scripts, mixed | Agent, greedy | Agent, sampled | Same sign in both, zero excluded |
|---|---:|---:|---:|---|
| `wave_even` | −22 ± 10 | +24 ± 22 | +114 ± 29 | push |
| `wave_ahead` | +41 ± 29 | +3 ± 13 | +30 ± 23 | no |
| `wave_behind` | −17 ± 7 | −19 ± 12 | −36 ± 26 | last-hit |
| `contest_healthy` | +27 ± 12 | −110 ± 22 | −132 ± 23 | stay back |
| `contest_hurt` | +10 ± 8 | −15 ± 11 | +14 ± 22 | no |
| `trade_ahead` | +38 ± 11 | −21 ± 28 | +3 ± 24 | no |
| `trade_even` | +43 ± 20 | −92 ± 18 | −25 ± 23 | farm |
| `trade_outnumbered` | −5 ± 28 | −236 ± 23 | −84 ± 25 | farm |

**The value still depends on who plays on.** `wave_even`, `contest_healthy` and `trade_even` change sign between the scripts and the agent. Standing forward, or attacking for 8 s, gives a scripted opponent little to use. This agent punishes both. This repeats the main result of Checkpoint D (D-137) with an ability in the game.

Greedy and sampled play of the one agent agree in five of eight situations. That is agreement within one trained agent, not between two.

## 10. Conclusion and limits

**F1 is feasible.** One ability moves most of the decisions we looked at, and self-play learned to use it in under 11 minutes of training. The stage used about 12 of its 60 minutes with the evaluations. We extend nothing (D-141).

**What this does not show.**

- One seed, one set of ability values and one scripted player.
- No script dodges or leads a target. The value of dodging is not known.
- No value here is a statement about the reference game.
- Gold still buys nothing in this version. F1.5 changes that.

## 11. Reproduce

These numbers belong to mechanics version 5, commit `c4ab1f83`. Later versions refuse its agents and snapshots.

```bash
"$LANESIM_PY" v2/studies/f1_orb/run.py --help                              # sections 4 and 8
bash artifacts/v2/f1/pilot_command.sh                                      # section 9.1, needs the owner's compute approval
"$LANESIM_PY" v2/studies/f1_orb/agent.py behaviour ACTOR.pt --book BOOK    # section 9.2
"$LANESIM_PY" v2/studies/f1_orb/agent.py values ACTOR.pt                   # section 9.3
```

The records are in `artifacts/v2/f1/`. The agents are in `runs/`, outside git.
