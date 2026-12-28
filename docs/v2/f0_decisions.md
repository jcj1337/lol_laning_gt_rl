# F0 Checkpoint D: a first decision evaluation experiment

Status: the method (sections 1 to 7) was committed on 2026-12-28 before any value was computed. No results yet.

## 1. The question

A post-game advisor would take a moment of a game and say what another choice would have been worth. We try that on ten situations, with the policies we already have and no training. The questions:

1. Does a value keep its sign when we look further ahead, or when another policy plays on?
2. Does the learned agent's own choice do as well as the better scripted one?
3. Are the differences large enough to matter, and can we measure them?
4. Do limits of the simulator decide the answer?

**This tests the method first** ([research_framework.md](research_framework.md) §3.4). A value here belongs to one situation and one way of playing on. It is not advice about League of Legends.

## 2. The situations

Two or three per decision. The pairs differ in one condition where possible, so that we can see what the condition does. We chose each because both alternatives are plausible for a player. "Us" is the side that decides.

| Situation | HP, us and them | Waves | Level and time |
|---|---|---|---|
| `recall_low_even` | 32%, 69% | 8 against 8 minions, meeting at the midpoint | 3, at 2:57 |
| `recall_low_crash` | 32%, 69% | Our 8 stand at their tower, their next wave is on the way | 3, at 3:03 |
| `recall_half_even` | 55%, 55% | 8 against 8 at the midpoint | 4, at 3:57 |
| `wave_even` | 81%, 81% | 8 against 8 at the midpoint | 3, at 2:57 |
| `wave_ahead` | 81%, 81% | 8 against 5 at the midpoint | 3, at 2:57 |
| `wave_behind` | 81%, 81% | Their 7 stand at our tower, our next wave is on the way | 3, at 3:03 |
| `contest_healthy` | 81%, 81% | 7 against 7. Their champion stands at the front, so every minion near it is inside its attack range. | 3, at 2:30 |
| `contest_hurt` | 32%, 87% | The same | 3, at 2:30 |
| `trade_ahead` | 77%, 38% | 8 against 8. The champions stand about 700 units apart. | 4, at 3:57 |
| `trade_outnumbered` | 60%, 60% | 5 against 8, the same distance | 4, at 3:57 |

- **They are recipes** in `v2/studies/f0_decisions/situations.py`: a wave number, a time after the waves meet, minions removed, HP shares and distances behind the front. F1 can rebuild them under its own rules.
- **They are reached from 0:00 with engine commands only.** The champions get their HP by hitting each other far behind the lane. So every branch can be saved as a replay.
- **Each has 128 variants,** with both champions moved by up to 60 units in each direction. Each variant is played from both seats. A value that depends on a few units of position is then averaged out, and does not look exact.

## 3. The alternatives

Scripts in `v2/studies/f0_decisions/scripts.py`. A script sees the agent's own delayed observation, decides 7.5 times per second and gives ordinary orders.

| Decision | A | B | Window |
|---|---|---|---|
| **Recall** | Walk clear, recall, heal to 95%, walk back, last-hit | Last-hit for 30 s, then the same | 100 s |
| **Wave** | Push: attack the nearest minion without pause | Attack only a minion that one hit kills | 30 s |
| **Contest** | Stand within reach of their front minion and take every last hit | Give up every minion and every spot inside the enemy champion's reach | 30 s |
| **Trade** | Attack the champion for 8 s or until our HP falls below 25%, then last-hit | Last-hit | 30 s |

Three rules are common to all scripts, so that none plays carelessly: stay out of a tower's range unless two of our minions are in it, walk back when four or more minions attack the champion, and finish an attack that has begun.

The recall window is longer because the walk alone takes 30 s. Both of its branches hold one recall and the same script around it. They differ only in when it happens.

## 4. The branches

From each state we play three branches for 300 s:

1. The side that decides follows A for the window.
2. It follows B for the window.
3. It plays its own choice.

The enemy plays its policy throughout. After the window the same policy plays both sides.

**The policies.** The primary ones are the scripted last-hitter, and the greedy P1b, 40M and 60M agents. The last three are the agent of Checkpoint B2 and the self-play agent after 40 and 60 million transitions. We take greedy play because only greedy play met the criterion of Checkpoint C. The same three agents with sampled actions are a second reading. The last-hitter is a new Python script that can sit at both seats. It never attacks a champion and never recalls.

**What the branches share.** The state, the decision phases, the delay buffer (filled with the start state, as in a training episode that begins from a book), an empty recurrent memory (the same), and the random draws of the sampled policies. The policy reads every observation of both seats in every branch, also while a script plays. Its memory is therefore current when it takes over.

## 5. Checks of the machinery

`rollout.py --check`. All passed before this commit.

| Check | Result |
|---|---|
| The same branch played twice | Identical readings |
| The policy's own actions, recorded and then forced through the script path for 40 s | Identical readings afterwards. Forcing a champion changes nothing by itself, and the memory stays current. |
| Every branch of every situation against its mirror image, with fixed phases | Identical |

**What we had seen before this commit.** We ran the scripts to check that they do what they say. We read the deciding champion's own creep score, HP, deaths and position inside the window, for the last-hitter and the 60M agent. From this we added the three common rules of section 3 and the 25% limit of the trade, and we moved two situations whose waves were not where the recipe said. We computed no gold lead, no comparison of branches and nothing after the window.

## 6. What a value is

Let `s` be the state, `π` the policy that plays on, and `d` the script of the window. Let `L(t)` be the earned gold of our side minus that of the enemy, counted from the decision. The value of a choice at horizon `H` is

    V(s, d; H, π) = E[ L(H) ]

where the mean is over the variants, the phases and the random draws. The value of the decision is the difference between two choices:

    Δ(s; H, π) = V(s, A; H, π) − V(s, B; H, π)

The discounted form weights each change of the lead by the training discount, `γ = 2^(−(4/30)/60)` per step, a half-life of 60 s:

    V_γ(s, d; H, π) = E[ Σ_k γ^k (L_{k+1} − L_k) ]

**An example.** A takes three melee minions now and B takes them two minutes later. At 300 s both have 60 gold and Δ is 0. Under the discount A has 60 and B has 15, so Δ is 45. The undiscounted value asks who is ahead. The discounted one asks who is ahead sooner.

**What it is not.** Δ is the difference of two values of the policy `π`, not of the best play. If `π` cannot use an advantage, the advantage has no value here. A last-hitter that ignores champions, for example, will price HP at almost nothing. That is why we compare policies, and why we print HP, experience, levels, deaths and wave position beside the gold. Whatever has not turned into gold by `H` is missing from Δ.

**The interval.** The two branches of a variant are paired. The two seats of a variant are averaged first, and the 95% interval is over the 128 variants. It covers the variants and the random draws. It does not cover the training seed, because we have only one.

**When a cell is called.** A cell is one policy at one horizon, discounted or not. The horizons are 60, 120, 180, 240 and 300 s, and for the recall the last four.

| Cell | When |
|---|---|
| A or B | Δ is at least 20 gold, the pay of one melee minion, and its interval excludes zero |
| Small | The whole interval lies inside ±20 gold |
| Open | Anything else |

**The reading of a situation,** over the four primary policies, all horizons and both forms:

| Reading | When |
|---|---|
| Stable | Every cell is called for the same side |
| Conditional, sign changes | Some cells say A and others B |
| Conditional, one side | Some cells say A (or B), the rest are small or open |
| Too small to call | Every cell is small |
| No call | No cell is called, and some are open |

The framework has three readings. We split "conditional" in two, because a value that turns around is a worse problem than one that fades. With about 400 cells some will be called by chance, so no single cell carries a conclusion.

**The learned agent's own choice** is compared with A and with B in the same way. It "holds up" when it is not called worse than either. The scripts farm in their own way during the window, so this comparison mixes the decision with the quality of the last-hitting. We look at that before we blame the decision.

## 7. What we expect

Written before the run, to be checked in the results.

1. **Recall.** Recalling now loses gold at first. With these policies it does not pay back, because none of them punishes low HP. The value will say more about them than about recalling.
2. **Wave.** The sign depends on the policy that plays on. Pushing gives up last hits at once.
3. **Contest.** Contesting wins by two to three minions inside the window. The agents that attack will take some of that back when we are hurt.
4. **Trade.** The largest values and the widest intervals, because a kill pays 300 gold. The sign depends on the policy.
5. **Overall.** At most three of ten situations are stable.
