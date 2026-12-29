# F1: does one ability change a decision?

Status: sections 1 to 6 were committed before any value was computed. **It supports no research claim.**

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
