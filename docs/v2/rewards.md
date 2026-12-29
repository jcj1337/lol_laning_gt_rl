# Rewards for the full map

Status: written 2026-12-29. The code exists and is tested. The recommendation in section 1 is provisional. Agents have been trained with one of these rewards only, the team's lead in gold and XP by its difference, in MC1b and MC2 with a price for a dragon beside it ([mc1_mc2.md](mc1_mc2.md)). The measured numbers in sections 5, 7 and 8 come from 384 scripted games under mechanics version 3. The figures of 96 games under version 2, which stood here before, are in git at the tag `milestone/full-map`.

This page answers one question: **which learning signal is cheap to learn from and still wants what we want, which is to win?** It is also written to be learned from. Section 4 has the mathematics, with every step that a reader needs.

The programs are in `v2/studies/rift_rewards/`, and each one runs in at most a few minutes:

| Program | What it answers | Section |
|---|---|---|
| `prices.py` | How much gold is one XP worth? | 3 |
| `shaping.py` | What does a potential change, on a game small enough to solve? | 4 |
| `horizons.py` | How far does each discount and each trace look? | 6 |
| `games.py`, `signals.py` | Does a score know the later winner? Whose gains move a reward? | 5, 7 |
| `exploits.py` | What can be collected without playing well? | 8 |

## 1. The short answer

1. **Pay for the win, and guide with a potential.** The reward is ±W when a Nexus falls, plus γφ(s′) − φ(s), where φ is the lead in gold and XP. The guide cannot change which play is best (section 4).
2. **Do not pay for the lead by its plain difference and call it harmless.** That form pays a team for letting its lead grow before it ends the game, and never takes the pay back. In our solved example it makes the best player put off winning. We have not measured this on the map itself.
3. **Pay for the lead by its difference only in a short scenario that has no winner,** and say so. Then the lead is the objective, and there is nothing to distort.
4. **Use a half-life of 180 to 300 s for macro, not 60 s.** With 60 s, a dragon that comes in five minutes weighs 3%.
5. **State GAE's trace in seconds.** The usual 0.95 per step looks 3.5 s ahead at our decision interval. Macro needs about 0.99 (17 s) to 0.998 (61 s).
6. **Begin with a team spirit of 0.3 when several learners share a team, and raise it once they can farm.** With 0, a sacrifice never pays. With 1, almost all changes in a champion's reward come from what others earn. Where one policy moves the whole team, use 1 from the start.
7. **Predict the win beside the value, and never pay for the prediction.**

## 2. Four layers that stay apart

| Layer | Where | Example |
|---|---|---|
| **Facts.** What happened | the engine's ledgers, `engine/env/rift_record.*` | champion 3 has earned 2,140 gold |
| **Score.** One number per champion, from one record | `rewards.score` | 21.4 |
| **Reward.** From the scores of two records | `rewards.reward` | +0.21 in this step |
| **Objective.** What the learner maximizes | `RewardSpec`, the discount, the trace | discounted sum, half-life 180 s |

A record has 34 numbers for each champion and 27 for each team. Every one is either a sum that only grows or a present value. The engine never sets a sum back, so **the difference of two records says what happened between them, and nothing can be counted twice**, however often somebody looks. A test checks that the rewards of 330 short steps add up to the reward of 10 long ones.

Two consequences matter in practice. A new reward needs no new game, because it can be computed from records that were kept. And an evaluation number never becomes a reward by accident, because it is computed in another place.

A record shows both teams without fog. A policy must not read it.

## 3. What a lead is worth

**Gold** counts what a champion earned: minions, monsters, kills, assists, structures. The 500 at the start and the steady income are left out. Everybody gets them, so they cancel in every comparison.

**XP** needs a price in gold before the two can be added. We ask what a level adds to a champion, and what the shop asks for the same attributes:

| Levels | Gold for one XP |
|---|---|
| 1 to 4 | 1.97 |
| 4 to 7 | 1.64 |
| 7 to 9 | 1.04 |
| 9 to 12 | 0.42 |
| 12 to 15 | 0.35 |
| 15 to 18 | 0.31 |

The first nine levels also make the Orb stronger, and each of them costs little XP. We use **0.42** everywhere (`XP_IN_GOLD`), the price in the middle of a game. The average over all levels is 0.67. So 0.42 is `assumed` as one number for all levels, and it is too low before level 9.

Two weaknesses of this price are worth knowing. Nearly half of what a level gives is attack, armor, magic resistance and attack speed. Our shop sells none of these, so we priced them by basic items of the reference game, from general knowledge. And the price is calibrated against a shop and not against who wins. The choice matters little for the macro decisions that we have. At 1.5 gold for a point of XP the best alternative changes in 2 of 56 cells, both of them close ([macro_results.md](macro_results.md) §3).

**No score here sees all of a dragon.** A dragon pays its killer 75 gold, those near it 220 XP at level 9, and gives the team a lasting bonus. The gold and XP are counted. The bonus is not. Section 5 says what we know about that. MC2 adds 1,298 gold for it, from a shop (`assumed`, D-167), and shows what other prices change.

## 4. Potential-based shaping

### 4.1 The idea

Give every state a number φ(s), the *potential*. Add to the reward of each step

> F(s, s′) = γ φ(s′) − φ(s)

where γ is the learner's discount for that step. This is the form of Ng, Harada and Russell (1999). The added rewards **telescope**: when we add them up with their discounts, each φ appears twice with opposite signs, and only the ends are left.

> Σ γᵗ F(sₜ, sₜ₊₁) = (γφ(s₁) − φ(s₀)) + (γ²φ(s₂) − γφ(s₁)) + … = γᵀ φ(s_T) − φ(s₀)

If the game ends at T and we set φ to 0 after the end, the sum is −φ(s₀). **No action can change φ(s₀), because the start comes before every action.** So every policy's return moves by the same constant, and the order of the policies stays as it was. That is the whole proof. It needs no assumption about how the game moves from state to state.

### 4.2 The conditions, one by one

| Condition | Why it matters | What breaks without it |
|---|---|---|
| The γ inside F is the learner's γ | Otherwise the terms do not cancel | In our example the best play then never ends the game |
| φ = 0 after a true end | Otherwise the final state's potential is a prize for ending there | The best play waits for a larger lead: worth 89% of the best at a half-life of 180 s, 86% at 300 s |
| A cut of an episode is not an end | The game goes on. The learner must add γᵀ times its own value of the state at the cut, and that value already contains −φ | A cut would act as an end, with a prize or a fine of φ |
| φ depends on the state, and on the time if we like | A decay with game time must belong to φ at its own moment | Our code first multiplied the whole step by one factor, which is not a potential. That is corrected and tested. |
| φ stays finite, and γ < 1 or the game ends | So that the sum exists | |

**Partial observability is no obstacle.** The proof looks at one played game and not at what the player saw. φ may therefore use facts that the player does not know. They reach the player only through training, as they do through a critic that sees everything.

**Several players are no obstacle either, with a limit.** If each player i has its own φᵢ, each player's return moves by its own constant, whatever the others do. So a best answer stays a best answer, and the equilibria are the same set (Devlin and Kudenko, 2011). What may change is *which* equilibrium learning finds. Zero-sum form and team spirit are linear, so a blend of potentials is again a potential.

### 4.3 What the plain difference does

OpenAI Five, and our lane agents so far, use the difference of a score without γ, φ(s′) − φ(s). It pays for a lead at the moment the lead grows. **A lead that stays as it is pays nothing.** The trouble is at the end: the harmless potential gives the whole lead back there, and the difference keeps it.

To see what that changes, add up a game that ends at T. Each φ(sₜ) in the middle appears once with the weight γᵗ⁻¹ and once with −γᵗ, and the last one appears once:

> Σ γᵗ (φ(sₜ₊₁) − φ(sₜ)) = −φ(s₀) + (1 − γ) · [φ(s₁) + γφ(s₂) + … + γᵀ⁻² φ(s_T₋₁)] + γᵀ⁻¹ φ(s_T)

The first term is the constant that a potential leaves. The other two are extra, and a player can move them. **They pay for having a large lead early and for ending with a large one.** A team that is ahead may therefore earn more by letting the lead grow and winning later.

When does ending the game still pay? Suppose the win is safe and the lead grows by g per second for as long as we stay. Staying for good is worth about g · H, where H is the horizon of section 6. Ending now is worth W. So ending pays when

> W > g · H

If waiting also raises the chance to win, W must be larger still, by what that chance is worth. A longer horizon therefore asks for a larger win reward. **We have no measured value of W for this map.** Section 8 says what we tried.

### 4.4 The two forms on a game that can be solved

`shaping.py` has 21 states, a lead from 0 to 20. A step of ten seconds is spent farming, which mostly adds a point, or trying to finish, which wins more often with a larger lead. Dynamic programming gives the exact best policy under each reward, and we ask what it is worth when only the win counts.

| Reward | Same best policy | Worth, half-life 60 s | 180 s | 300 s |
|---|---|---|---|---|
| Win alone | yes | 100% | 100% | 100% |
| Win and a potential: the lead, the exact value, even random numbers | yes | 100% | 100% | 100% |
| Win and 0.1 for each point, by its difference | no | 98% | 99% | 97% |
| Win and 0.5 for each point, by its difference | no | 60% | 75% | 86% |
| Win and 1.0 for each point, by its difference | no | 28% | 75% | 86% |
| A "potential" with γ = 1 inside | no | 0% | 0% | 0% |
| Only the lead, by its difference | no | 0% | 0% | 0% |

A small difference reward does little harm. A large one, or one without a win, does a lot.

### 4.5 Does a potential make learning faster?

It makes the critic's job easier, and nothing else. Let V be the critic of the plain game. In the shaped game the right critic is V − φ, and then

> δ′ = r + γφ(s′) − φ(s) + γ(V(s′) − φ(s′)) − (V(s) − φ(s)) = r + γV(s′) − V(s) = δ

Every error δ is the same, and so is every advantage that GAE builds from them. **A potential in the reward and a fixed offset in the critic are one algorithm** (Wiewiora, 2003). In `shaping.py` the two runs agree to 2 · 10⁻¹⁴.

So a potential helps as much as a good first critic helps. With a perfect critic it does nothing. With a short trace it does much, because a short trace leans on the critic:

| Updates to reach 90% of the best, median of 20 seeds | Trace 0.95 | Trace 0.50 |
|---|---|---|
| No potential | 35 | 68 |
| A quarter for each point of lead | 35 | 25 |
| The exact value | 28 | 25 |
| The exact value with the wrong sign | 45 | 185 |

This is a tabular learner with 21 states. We expect the same direction with our networks and have not shown it.

**The price of being harmless.** The potential does not make an early choice matter more than it does for the discounted win. At a half-life of 180 s, a win that comes in 25 minutes weighs 0.3%. A learner with a perfect critic would then see almost no signal in minute five, with or without a potential. The remedy is a longer half-life, or a scenario that ends sooner, and not a larger φ.

## 5. The variants we compared

| Variant | What it pays | Our reading |
|---|---|---|
| Gold difference | earned gold | The simplest. It misses XP, which is 56 to 66% of what a lane pays early. |
| Gold and XP difference | gold + 0.42 XP | **For scenarios without a winner.** The objective of the first experiments. |
| Territory | gold, XP, and what stands of the base | Useful as a second measure. A tower's gold and its fall are both paid, so its weight is a choice. |
| OpenAI Five's | 14 weights from Dota 2, with the win | A reference. Its weights were set for another game's gold and pace, and we have no reason to believe them here. |
| Combat | gold, XP and every point of damage | **Rejected.** It can be farmed (section 8). |
| Win alone | ±1 at the end | The truth, and nearly silent: one signal per game. OpenAI's own run with it still learned, with a horizon of one hour and far more compute than we have. |
| Win and gold and XP by difference | both | Works only while W is large enough (section 4.3), and we do not know how large that is. |
| **Win and a gold and XP potential** | both, the second as a potential | **For whole games.** |

We checked the OpenAI Five weights against the paper (arXiv 1912.06680, appendix G, table 5). Mana, denies, lane assignment, courier, shrines, gold spent and the unlocking of mega creeps are left out, most of them because they have no counterpart here. The Aegis is put on the Baron.

**Does a score know who will win?** We recorded 384 scripted games, and 366 ended within an hour. The table is the chance that the later winner is ahead of a later loser, and 0.50 is a coin:

| Lead in | 5:00 | 10:00 | 15:00 | 20:00 | 25:00 | 30:00 | 35:00 | 40:00 |
|---|---|---|---|---|---|---|---|---|
| Gold | 0.45 | 0.48 | 0.49 | 0.56 | 0.64 | 0.75 | 0.82 | 0.83 |
| Gold and XP | 0.44 | 0.49 | 0.49 | 0.57 | 0.65 | 0.77 | 0.83 | 0.85 |
| Territory | 0.44 | 0.47 | 0.49 | 0.57 | 0.64 | 0.74 | 0.80 | 0.83 |
| OpenAI Five's | 0.46 | 0.49 | 0.50 | 0.57 | 0.66 | 0.74 | 0.80 | 0.82 |

A value has a standard error of about 0.03. **Before 20:00 no score says who will win, and from 30:00 on the chance is 0.74 or more.** That is a fact about these scripts. It is no fact about good play. Under version 2 a lead said less, 0.61 at 30:00, but that came from 96 games.

*How a small set misleads.* The first 96 of these games gave 0.30 for the gold lead at 5:00. Read alone, that says "the team that is behind wins". The other 288 gave 0.50. We had already seen 0.64 and 0.42 from 96 games under earlier rules, and had warned against reading a trend into them.

All scores were computed on the same games, so a difference between two of them is known better, to 0.01 to 0.03. From 30:00 on gold and XP is ahead of plain gold by 0.01 to 0.02, which is two to three errors. It is probably real, and it is small. The other two are never clearly ahead of it.

**Does more score mean more wins for one decision?** We played one decision to the end of the game, 720 times each way ([macro_results.md](macro_results.md) §6). Sending four champions to a dragon left our team 1,230 gold and XP behind the alternative of farming on, after five minutes. It won 2.2 points less often, with an interval of 5.0. So a clear lead in the score was no visible lead in wins. Either the dragon is worth about as much as the lead, or a lead at this time hardly matters in these games. The second is true at least in part: five minutes after the decision, the later winner had the larger lead in 52% of the pairs. This was measured under version 2. No score here counts what a dragon gives beyond its gold and XP, so we **judge decisions about objectives by the winner as well,** and put the win itself into the reward as soon as whole games are trained.

## 6. How far ahead

We state the discount as a half-life h in seconds of game time. After h seconds a reward counts half. OpenAI Five states a horizon H = T / (1 − γ), with T the length of a step. For short steps

> H = h / ln 2 ≈ 1.44 h

so their 180 s is our 125 s. Mixing the two up is an error of 44%.

| Our half-life | OpenAI's horizon | A camp returns, 135 s | The next dragon, 300 s | An item, 420 s | 25 minutes |
|---|---|---|---|---|---|
| 42 s | 61 s | 0.11 | 0.01 | 0.00 | 0.000 |
| **60 s**, our lane agents | 87 s | 0.21 | 0.03 | 0.01 | 0.000 |
| 125 s | 180 s | 0.47 | 0.19 | 0.10 | 0.000 |
| **180 s** | 260 s | 0.59 | 0.31 | 0.20 | 0.003 |
| **300 s** | 433 s | 0.73 | 0.50 | 0.38 | 0.031 |
| 582 s | 840 s | 0.85 | 0.70 | 0.61 | 0.168 |

**A half-life of 60 s was right for the lane and is wrong for macro.** It hardly sees the next dragon. OpenAI began at 60 s of horizon and ended at 840 s.

**The trace is a second horizon.** GAE's trace λ decides how far a learner looks along what really happened before it trusts its critic. With a step of 8 ticks (0.27 s) and a half-life of 180 s, the weight halves after:

| λ per step | 0.90 | 0.95 | 0.98 | 0.99 | 0.995 | 0.998 |
|---|---|---|---|---|---|---|
| Seconds | 1.7 | 3.5 | 8.7 | 17 | 31 | 61 |

A walk from the middle to the bottom takes 23 s. With λ = 0.95 the learner has stopped listening long before it arrives, and the critic has to carry the credit alone. Fewer and longer decisions help as well. A learner that names a job every two seconds decides 7.5 times less often. With the same λ its weight halves after 6.6 times as many seconds at λ = 0.95, 4.7 times at 0.99 and 2.3 times at 0.998. The gain shrinks because the discount cuts the reach as well.

**Rollout and memory are a third.** 128 decisions of 8 ticks are 34 s. OpenAI Five's rollouts were 256 steps of 4 ticks, also 34 s, and its recurrent network was unrolled for 16 steps, about 2 s. Long credit came from the critic and from a very large batch, not from a long unroll.

**Weights over the game.** OpenAI multiplies everything except the win by 0.6 for each ten minutes, because late rewards are larger and would drown the early ones. For a potential this must be part of φ (section 4.2). We leave it at 1 until a full-game run shows the need.

## 7. Team spirit

Let ρᵢ be champion i's own reward and ρ̄ the mean of its team. With team spirit τ it is paid

> rᵢ = (1 − τ) ρᵢ + τ ρ̄, and then the enemy team's mean is taken off.

The team's sum stays the same for every τ. Tests check that, and that all ten rewards add up to 0.

**When does a sacrifice pay?** Champion A gives up c so that B gains b. A's own reward changes by −(1 − τ)c + τ(b − c)/5, which is positive when

> b > c · (1 + 5(1 − τ)/τ)

| τ | 0 | 0.3 | 0.6 | 0.8 | 1 |
|---|---|---|---|---|---|
| B must gain this many times what A gives up | never | 12.7 | 4.3 | 2.3 | 1 |

A support that protects its carry, or a jungler that gives up a camp for a gank, needs a high τ to want that. **Kill stealing goes the other way:** the last hit moves gold inside the team, so the team's sum does not change, and the thief gains (1 − τ) times the difference.

**What a high τ costs.** The learner is paid for what others earn. We measured this for steps of ten seconds in the scripted games. The table splits the *variance* of a champion's gold and XP reward by the ledger it comes from. It says whose gains move the reward up and down. It does not say who caused them, and it is no share of the pay itself.

| τ | Its own ledger | Its teammates' | The enemies' |
|---|---|---|---|
| 0 | 70% | 0% | 30% |
| 0.3 | 56% | 3% | 41% |
| 0.6 | 34% | 13% | 53% |
| 1 | 5% | 39% | 56% |

The rest is noise to this learner until its critic can explain it. So τ trades a right incentive against a clear signal, which is why OpenAI raised it during training from 0.3 to 1.0. Our proposal is the same where several learners share a team: start at 0.3, and raise it only after farming is learned. **Where one policy moves the whole team, or where a single champion learns beside scripts, use τ = 1 or the team's sum**: there is no selfish teammate to guard against.

Roles do not need rewards of their own. At 20:00 the scripted roles had earned, in gold and XP: top 5,700, jungle 7,000, middle 5,600, carry 4,100, support 5,300. The support is that high mostly by a rule: 57% of its gold is the income that its role has. That income goes to one team member whatever it does, so a reward should not count it as an achievement. In a zero-sum difference between two teams that both have a support it cancels.

## 8. How each reward could be cheated

| Behaviour | Which reward pays it | What we know |
|---|---|---|
| Let the lead grow, end later | every plain difference | **Solved** on the small game of section 4.4, and **seen on the map in seven games, which is few.** In seven scripted games in which blue led with an inhibitor down, blue went on by script or only farmed. With farming the games took twice as long (305 s against 155 s, medians), and the gold and XP reward was larger in six of the seven. So the later end pays more. Farming also won more often here, 7 of 7 against 5, so for these scripts it was no worse play. |
| Hit a camp, step back, let it heal, repeat | anything that pays for damage | **Measured,** for three minutes. The loop earned 0.78 a minute with the combat reward, and clearing camps earned 5.48. About 0.54 of the 0.78 is honest pay, because the loop killed the camp once. The damage itself earned about 0.24. We did not test it with no other camp alive, where it would be most tempting. |
| Trade damage and heal, both sides | damage dealt without the zero-sum form | Argued. With the zero-sum form the two cancel. |
| Ignore dragons | every score here | Computed. A learner sees the gold and XP of a dragon, 1.7 for the team, and nothing of its bonus. |
| Take the last hit from a teammate | τ < 1 | Computed in section 7. |
| Die for a small gain | difference rewards without a cost for death | Computed at level 9. A death costs the victim nothing of its own. It costs what the enemy gains: 1.1 for each member and 5.3 for the team in gold and XP. A short half-life hides the lost time. |
| Give up champions for a monster | a large fixed prize for an objective | Computed. With OpenAI's weights the Baron pays a team 36.6 and one death costs it 3.4, so eleven deaths would be a fair price. In gold and XP the two are 22.2 and 5.3, about four deaths. |
| Count a tower twice | gold and structure terms together | Computed at 15:00. An outer tower pays the team 2.5 in gold and XP, and 6.5 with its five plates. In the territory score it pays 21 to 25. The weight is a choice and not a price. |
| Make the game long | rewards per minute without a discount or without an end | Argued. Zero-sum rewards remove it for the pair of teams and not for the team in front. |
| Use the cut of an episode | a cut that is treated as an end | Excluded by construction. The environment marks a cut and an end differently, and keeps the last observation. |
| Fresh resources at a new start | rewards for absolute amounts | Excluded. A record at a start is the base of the first difference. |

The amounts are in units of 100 gold. `exploits.py` reads them from the two rule files.

## 9. What a network should put out

Four numbers are easily confused, and an advisor needs them apart:

| Output | What it is | What it may be used for |
|---|---|---|
| Policy π(a given o) | what this agent does | playing on after a decision |
| Value V(o) | the expected discounted *shaped* reward under π | learning only. Its unit is the reward's, and it contains −φ. |
| Win chance P(o) | how often games like this one are won under π | the advisor's first sentence, and a check of every score |
| Value of a decision, Q(s, a) − Q(s, b) | the difference that a decision makes | **advice.** We compute it by branching the game and playing both ways (research_framework.md §3), not from a head. |

**A win predictor is not a reward.** A small model on our recorded games (six leads, held-out games) has a log loss of 0.60 against 0.69 for a coin. What it says is about right: where it says 0.10 or 0.89, 0.09 and 0.89 of the games are won. But it is seldom that sure. Its weights are associations among scripted games in any case. A tower goes along with winning partly because the stronger side takes it. If a learner is paid for the prediction, it finds whatever moves the prediction without moving the game.

We propose to train the win chance as an extra head with a small weight on the shared body, as OpenAI Five did, or on a separate network, to log it from the first run, and to compare it with branches. Paying for it is excluded unless it is used as a potential. There it is harmless by section 4, however wrong it is.

## 10. What we recommend, and for what

| Experiment | Reward | Half-life | Why |
|---|---|---|---|
| A scenario of up to ten minutes with no winner | gold and XP difference, zero-sum for the team | 180 s, with a value at the cut | The lead is the question asked, and there is no end that a larger lead could put off. We report the undiscounted lead beside it. |
| A scenario about an objective | the same, and **judged by the winner** | 300 s | The score does not see a dragon. See section 5. |
| The whole game | win ±W, and a gold and XP potential | 300 s, later more | Nothing that guides can change what is best. |
| Advice to a player | no reward at all | none | Report the gold, the structures and the win share of the branches. |

**Alternatives we would try next, in this order.** Structures in the potential, since that costs nothing in safety. A difference reward with a small weight if the potential proves too quiet. OpenAI's weights only as a comparison.

## 11. What we do not know

- Whether a potential helps our network learn on the full map. The toy says it should when the trace is short.
- What a dragon, a tower or a level is worth for winning when both sides play well.
- Whether 0.42 gold per XP holds for early decisions. Values below level 9 should be read with 0.42 and with 1.5.
- How large W has to be before ending a won game pays under a plain difference. The solved example shows the effect, and no measurement on the map does.
- Every measured number on this page comes from scripted players.
