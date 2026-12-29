# F0 Checkpoint D: a first decision evaluation experiment

Status: done on 2026-12-28, waiting for the owner's review. Sections 1 to 7 were committed before any value was computed. No training. **It supports no research claim.**

**The answer in short.**

- **The machinery works and is cheap.** Branches repeat exactly, and ten decisions under seven ways to play on took 14 minutes.
- **The time horizon is not a problem, the policy that plays on is.** No value changed its sign over time. No situation was stable across policies.
- **Two conclusions hold for all seven policies, inside this simulator.** At low HP a recall is worth 53 to 107 gold more when our wave stands at their tower than when it is in the middle. And trading while outnumbered is never called the better choice.
- **HP is almost free here,** because most policies never punish. Gold buys nothing either. Both distort recalls and waves, the most macro decisions.
- **The learned agent does as well as the better script in 7 of 10 situations.** Its losses are missed last hits. A simple script farms as well as it does.
- **We recommend a small F1:** one ability, tested with scripts first, and trained only if it changes a decision.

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

## 8. Results

![The value of A over B for each situation and each primary policy, over 300 seconds](../../artifacts/v2/f0/d_decisions/values.svg)

Gold that A is worth more than B, 300 s after the decision, undiscounted. The half interval is 15 to 31. Bold values are called.

| Situation | A, B | Last-hitter | P1b | 40M | 60M | The three agents, sampled | Reading, primary policies | All seven |
|---|---|---|---|---|---|---|---|---|
| `recall_low_even` | recall now, one wave later | −1 | −18 | **−48** | **−38** | **−40**, **−51**, **−36** | Conditional, B in 24 of 32 cells | B in 48 of 56 |
| `recall_low_crash` | the same | **52** | **89** | **21** | **42** | **53**, **46**, **41** | Conditional, A in 19 of 32 | A in 39 of 56 |
| `recall_half_even` | the same | **41** | −3 | 0 | 12 | **−29**, −16, −6 | Conditional, A in 4 of 32 | Sign changes |
| `wave_even` | push, last-hit only | **−35** | **21** | −11 | 16 | **26**, **55**, 2 | Sign changes | Sign changes |
| `wave_ahead` | the same | **−75** | 8 | **−21** | −1 | **23**, **−27**, 1 | Conditional, B in 15 of 40 | Sign changes |
| `wave_behind` | the same | **−21** | 18 | **−33** | **−45** | 16, 7, −15 | Sign changes | Sign changes |
| `contest_healthy` | contest, concede | **72** | **130** | **45** | 3 | **86**, **40**, **31** | Conditional, A in 32 of 40 | A in 62 of 70 |
| `contest_hurt` | the same | **68** | **127** | **37** | −14 | **83**, **76**, **−32** | Conditional, A in 30 of 40 | Sign changes |
| `trade_ahead` | trade, keep farming | **−74** | **100** | **41** | 3 | **259**, **259**, **153** | Sign changes | Sign changes |
| `trade_outnumbered` | the same | −4 | **−138** | **−42** | **−137** | **−114**, **−99**, **−181** | Conditional, B in 38 of 40 | B in 68 of 70 |

**No situation is stable** by the rule of section 6. In five, more than half of the primary cells are called, and all of them for the same side: the two recalls at low HP, both contests and the trade while outnumbered.

For scale, an agent farms about 90 to 100 gold per minute. Fifty gold is half a minute of farming.

### 8.1 Does the preferred choice change over time?

**No.** Over 70 pairs of situation and policy, not one is called for A at one horizon and for B at another. Adding the discounted form changes nothing in that. What changes is the size. From an even wave, recalling now costs 40 to 100 gold in the first 40 s, and at least half of it is back by 100 s.

The curves also swing with the waves. In `contest_healthy` the P1b value goes 138, 84, 106, 130 at 120, 180, 240 and 300 s. One reading at one moment is a poor summary. A mean over some wave cycles would be better.

### 8.2 Do the policies agree?

**This is where values break.** The standard deviation between the three greedy agents is 36 gold on average, and 19 discounted. The half interval is 20, and 7 discounted.

- **`trade_ahead` turns on who plays on.** The last-hitter gives a wounded enemy time to heal, so the trade costs it about three minions for nothing. The sampled agents keep attacking, and get 0.36 to 0.88 kills more than the enemy: 150 to 260 gold. The final greedy agent does not follow up, and gets 3.
- **`contest_hurt` turns on whether the enemy punishes.** Only the sampled 60M agent does. Its enemy side then leads by 0.18 kills, and contesting turns from +31 when healthy to −32 when hurt.
- **The wave decision is small and has no direction.** All but one value lie within ±55 gold. The last-hitter is the exception. Our "push" also takes fewer last hits, so it mixes a wave choice with worse farming.

### 8.3 Does the learned agent choose well?

The final greedy agent's own choice against each script, at 300 s:

| Situation | Own minus A | Own minus B | Holds up? |
|---|---|---|---|
| `recall_low_even` | **82 ± 21** | **44 ± 21** | Better than both. It does not recall. |
| `recall_low_crash` | **26 ± 18** | **68 ± 16** | Better than both, the same way |
| `recall_half_even` | **111 ± 19** | **123 ± 20** | Better than both, the same way |
| `wave_even` | **−34 ± 20** | −18 ± 19 | No |
| `wave_ahead` | 17 ± 17 | 16 ± 20 | Yes |
| `wave_behind` | **27 ± 20** | −19 ± 19 | Yes |
| `contest_healthy` | **−52 ± 21** | **−49 ± 20** | No |
| `contest_hurt` | **−26 ± 25** | **−40 ± 20** | No |
| `trade_ahead` | **68 ± 22** | **71 ± 23** | Better than both |
| `trade_outnumbered` | **118 ± 19** | −19 ± 21 | Yes. It keeps farming. |

It holds up in 7 of 10. The agents P1b and 40M hold up in 5 and 7. Two things explain most of the table:

- **Never recalling is right against these opponents.** Regeneration alone brings it from 32% to 56% HP in 100 s, and nobody attacks it. That says nothing about a real lane.
- **Its losses are lost last hits.** In the 30 s of the contest it takes 2.7 minions, and the contesting script takes 5.7. It loses to both alternatives there. We infer that the loss is in the execution and not in the decision.

**A simple script farms as well as the agent.** We put the last-hitting script at one seat and each greedy agent at the other, for 300 s from `wave_even`. This was chosen after the values were read. The script's lead is −23 ± 17 gold against P1b, 17 ± 20 against 40M and 7 ± 19 against 60M. In five minutes we cannot tell it from the agent that took 25 minutes to train.

### 8.4 What the conditions do

Also chosen after the values were read. The change of the value when one condition changes, across the seven policies:

| Change | Effect on the value of A | Reading |
|---|---|---|
| Recall at low HP: our wave at their tower, against an even wave | +53 to +107, every interval excludes zero | **Every policy agrees.** With the wave at their tower there is little to last-hit, so the recall costs nothing. |
| Trade: outnumbered with even HP, against even waves with an HP lead | −83 to −373 for the six agents, +70 for the last-hitter | The agents agree. The last-hitter never uses the damage. |
| Contest: hurt, against healthy | −17 to +36 for six policies, −64 for the sampled 60M agent | HP does not matter unless the enemy attacks. |
| Wave: ahead or behind, against even | −82 to +14, most intervals contain zero | Nothing to say |

`recall_low_even` and `recall_half_even` differ in wave number and level as well as in HP, so we do not compare them.

### 8.5 The expectations of section 7

| Expected | Found |
|---|---|
| Recalling now does not pay back | **Partly wrong.** It pays back when our wave is at their tower, for every policy. |
| Wave: the sign depends on the policy, and pushing loses at once | The sign does. **Pushing does not always lose at once.** |
| Contest wins two to three minions. Agents that attack take some back when we are hurt. | One to four minions. Only one policy takes it back. |
| Trade: largest values, widest intervals, sign by policy | Yes for `trade_ahead`. The outnumbered trade has one sign. |
| At most three stable | None |

## 9. Policy-dependent values and general conclusions

| Level | What we can say |
|---|---|
| **Holds for all seven ways to play on,** in this simulator | At low HP, a recall gains 53 to 107 gold in value when our wave stands at their tower. No policy is ever called for trading while outnumbered. |
| **Holds for most, with a named exception** | Taking contested last hits pays, unless we are hurt and the enemy punishes. A recall in the middle of an even wave costs a little. |
| **Depends on the policy** | Whether to trade with an HP lead, whether to push, how much HP is worth |
| **Not a claim** | Anything about League of Legends. One training seed, scripts we wrote, no real play. |

## 10. Examples to watch

Each file is the median game of 16 by the value of A over B, played from 0:00. Until the decision both champions stand idle and are then moved by command. Open them with the load button in the viewer's bottom bar. We are blue. They are in `artifacts/v2/f0/d_decisions/replays/`.

| Files | Go to | Gold lead 120 s later | Watch for |
|---|---|---|---|
| `recall_low_crash_60M_greedy_A`, `_B`, `_own` | 3:03 | −88, −179, −45 | A leaves while the wave dies at the tower and is back for the next one. B finds little to last-hit, then recalls and misses a wave. The agent stays, at 32% HP, and nobody attacks it. |
| `recall_low_even_60M_greedy_A`, `_B` | 2:57 | −110, −50 | The same choice with the wave in the middle: leaving now gives up the fight that is under way |
| `trade_outnumbered_60M_greedy_A`, `_B` | 3:57 | 48, 172 | The extra minions join the trade |
| `trade_ahead_60M_sampled_A`, `_B` | 3:57 | 60, −48 | What an HP lead is worth when it is used |

## 11. How far the simulator distorts the answers

| Limit | Effect on the values |
|---|---|
| **Gold buys nothing** | A recall only restores HP. Its main reason in the real game is missing, so its value is far too low. |
| **HP is hardly punished** | Six of seven policies price an HP difference at about zero. With basic attacks alone, punishing takes long. |
| **HP regenerates by itself** | 32% to 56% in 100 s without a recall. The constants are the reference's. The effect is large only because nobody attacks. |
| **The enemy is a copy of our policy** | A mistake that our policy never punishes looks free. |
| **No jungler, no roaming** | A pushed wave carries no risk, so the wave decision loses its strategic side. |
| **The scripts are ours** | A better "push" would last-hit while it pushes. We expect the wave values to rise with it. That is a guess. |

So the recall and wave values are the least trustworthy, and those are the most macro decisions of the set.

## 12. Is the method useful for the macro advisor?

**The machinery is ready. The policy that plays on is the weak part.**

| Part | Assessment |
|---|---|
| Branching, pairing, replays | Works. Branches repeat exactly, and any branch can be watched. |
| Cost | Small. 53,760 games of five minutes took 13.6 minutes, on a machine that was busy. One question to one policy is 512 games. |
| Precision | 128 variants from two seats give ±20 gold undiscounted and ±7 discounted. Two halves of the variants never gave opposite signs above the margin. |
| Horizon | Not a problem. The sign never changed. |
| Continuation policy | **The main problem.** Policies differ by more than the margin in most situations. |
| Truth | Untested. Nothing here was compared with real play (O-67). |

**What we would carry into an advisor:**

1. Ask several ways to play on, and at least one that punishes. **Speak only when they agree.** At 300 s no policy contradicts another in 4 of our 10 situations: both recalls at low HP, the healthy contest and the outnumbered trade.
2. When they disagree, say what it depends on. "This trade pays only if you follow up" is useful advice, and it came out of the disagreement.
3. Prefer comparisons of conditions over single values. "Recall when the wave is at their tower" was firmer than either value alone.
4. Compare the player's own choice with scripts that execute well, and report lost last hits apart from the decision.

**On O-66.** The sampling error is under control. The spread between the greedy agents, 36 gold, is far above the 8 that three seeds would need. These are stages of one run and not seeds, so the spread between seeds is still unknown. We propose the discounted value as the main one from F1 on (`assumed`), and no "unchanged" reading from undiscounted gold.

## 13. F0 closeout

Against [research_framework.md](research_framework.md) §2 and §7.

| Question | Answer at F0 |
|---|---|
| PQ-1 Decision relevance | Does not apply, there is no earlier stage. The ten situations are the reference for F1. |
| PQ-2 Cost | Engine 425,000 to 451,000 ticks per second on one core. Self-play training 133,200 agent transitions per second on the machine alone, 84,000 to 92,000 in everyday use. |
| PQ-3 Learnability | **Learned in 25 minutes** on one seed: 13.4 for farming alone, 11.9 for self-play from there. From scratch, self-play learned no farming in 41 million transitions. |
| PQ-4 Behaviour | Competitive farming, and a first sign of choosing the moment to attack. No recall, denial, wave control or sustained trading. |
| PQ-5 Transfer | Does not apply. Inside F0, starting from the farming agent was the difference between learning and not. |
| PQ-6 Substitutability | **Half.** A simple script farms as well as the agent. It does not give the same decision values, because it ignores champions. |
| PQ-7 Evaluation validity | **Horizons yes, continuation policies no, seeds not tested.** |

**Outcome by §7: continue.** F0 was learned far inside the 2-hour limit. But the reason to pay for learned micro is weaker than before. Its farming is matched by a script, and the values fail where the opponent does not punish, which more farming skill does not repair.

F0 supports no research claim. The final evaluation book is still unread.

## 14. Recommended F1

**One ability, scripts first, training only if a decision moves.** The question is PQ-1: does an area ability change a decision of this set?

### 14.1 Scope

| In | Out, and when |
|---|---|
| Orb: a point within 800, damage in an area after 0.6 s | The orb that stays for 6 s. Nothing uses it until Grasp (F3). |
| Mana, its regeneration, the cooldown, ranks that rise with the level on a fixed schedule | Choosing ranks. The mana-free arm, which only runs if the ability changes a decision. |
| One new verb, aimed with the existing heads: at a unit's seen position, or by direction and distance | A finer aiming grid (F2). The buffered command (D-87), unless the tests show lost casts. |
| Mana, cooldown and marked areas in the observation | |

Orb is also the cheapest way to repair the weak part of section 12: it lets a policy punish low HP and a predictable position from a distance.

### 14.2 Design

| Step | What | Ceiling |
|---|---|---|
| 1 | Build and test the ability. The ruleset change needs the owner's approval of its values. | No training |
| 2 | The ten recipes, rebuilt, with the ability on and off. Three scripts play on: the last-hitter, one that casts at the wave, one that casts at the champion. | About 10 minutes of simulation |
| **Gate** | **Go on only if a decision changes:** its discounted value moves by at least 20 gold between on and off, the interval of the move excludes zero, and at least two of the three scripts agree on the direction. The named decision is push or hold, in `wave_even`. | |
| 3 | Self-play from the 60M agent, its input widened with zeros, ability on. One seed, criterion C1 against the stage's scripts, stop at two passes in a row. | 30 minutes |
| 4 | The same with the ability off, only if step 3 passes | 30 minutes |
| 5 | The ten recipes with the agents of steps 3 and 4 | About 15 minutes |

**Compute.** At most 1 hour of training and about 25 minutes of inference. At 84,000 agent transitions per second, 30 minutes are 150 million transitions, 2.5 times what self-play used at F0. We expect F1 to run slower for its extra entities. We have not measured by how much, and step 1 will.

**If the gate fails,** we simplify by §7: the ability stays in the simulator, a script casts it, and nothing is trained. We then recommend the lane's economy before skillshots. Recall and wave control are the macro decisions, and section 11 shows that gold without items is what distorts them most. This bears on O-59, which is the owner's.

**Changes to the method for F1,** from what we learned here: at least one policy that punishes, discounted values first, readings averaged over 90 s and not taken at one moment, a "push" that also last-hits, and pairs of situations that differ in one condition only.

## 15. Reproduce

```bash
"$LANESIM_PY" v2/studies/f0_decisions/situations.py                                   # what each situation holds
"$LANESIM_PY" v2/studies/f0_decisions/rollout.py --check                              # section 5
"$LANESIM_PY" v2/studies/f0_decisions/rollout.py --out runs/v2/f0_decisions --device cuda
"$LANESIM_PY" v2/studies/f0_decisions/read.py runs/v2/f0_decisions --out artifacts/v2/f0/d_decisions
"$LANESIM_PY" v2/studies/f0_decisions/rollout.py --head-to-head --variants 64 --players "60M greedy"
```

The method was committed as `15ba50de`. After it, only the check, the output format, the comparisons of 8.3 and 8.4 and the export were added. The agents are in `runs/`, outside git.
