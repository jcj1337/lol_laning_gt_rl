# More training on MC1 and MC2, and plans chosen by playing them out

Status: finished on 2026-12-29 and waiting for the owner's review. This page follows [mc1_mc2.md](mc1_mc2.md) and corrects it in one point (section 6). Every pass line was committed before its run. Training used 53.8 of 60 minutes. It supports no research claim. All partners and opponents are scripts that we wrote, there is one seed for each run, and nothing was compared with real games.

**The answer in short.**

| | Question | Result | |
|---|---|---|---|
| **MC1a** | Does the repaired learner find the best order of camps? | 5.7% lost on the registered starts, where the line was 5%. 8.3% on four times as many. | Miss |
| **MC1b** | Do 15 more minutes bring it above the script? | 65 ±85 gold behind the script. 79 ±75 ahead of the network it began from. | Miss. A gain at the edge of what we can show. |
| **MC2** | Do 15 more minutes bring it above a simple rule? | 87 ±193 gold behind the rule. 125 ±170 ahead of the network it began from. | Miss. The gain is not certain on these scenes. |
| **Playing plans out, MC1b** | Does it beat always playing the script, from what the player could know? | +34 ±95 gold | Not shown |
| **Playing plans out, MC2** | The same | +112 ±148 gold | Not shown |

- **More training helped a little and changed no verdict.** MC2's learner gained 155 ±94 gold on scenes like its training. On fresh final scenes the gains are 79 ±75 in MC1b and 125 ±170 in MC2. What one round teaches is almost all luck.
- **One new behaviour appeared.** When its own camps are gone and the enemy's are there, MC1b's learner goes to take them. That is 61% of its first minute, and it was 3% before. Nobody told it to.
- **MC2's learner uses a wave that is already ahead, and does not make one.** In these scenes pushing first is worth no more than farming first.
- **The large gain of the last report came mostly from the scripts' dice.** Playing every plan out had found 393 and 543 gold. All those games shared the same dice, so the best plan was the one that fits what nine scripts were about to feel like doing. With other dice in every game, 34 and 112 gold are left, and neither is certain.
- **What the hidden enemies cost is too small to measure here,** or our test is too small for it.
- **The same dice misled the learner.** About half of the lead that MC2's learner has on its own training starts, 132 ±93 of 282 gold, is gone when only the dice change. Rules that cannot learn lose nothing.
- **We propose no more training in this way.** Before the next learner, measure how much there is to gain. Then give every episode new dice, and judge on many more scenes (section 9).

## 1. What was asked

1. Check the learner before training it.
2. Train MC1a, MC1b and MC2 with at most 60 minutes in all, and stop where it brings nothing.
3. Choose plans by playing them out from what a player could know, without training, and compare with everything else.

**Which numbers confirm and which describe.** A number confirms if its question, its scenes and its pass line were committed before the run. Those are the first table of section 3, the two judgements in section 4, and the two gains in section 6.2. Everything else describes, and we say so where it matters.

## 2. Is the learner sound?

The first 83 minutes of training went into a learner with faults ([mc1_mc2.md](mc1_mc2.md) §8). So the checks came first this time (`pipeline.py`), on real scenes and without training.

| Question | Check | Result |
|---|---|---|
| **Observation.** Does one input drown the others? | Share of inputs that are cut at five spreads | 0.2% (MC1b), 0.3% (MC2). Sound. |
| **Pay.** Is an episode paid what the records say? | The pay of 64 episodes against our lead after 180 s, dragons included | Equal to 0.001 gold |
| **Credit.** Does a decision answer for all that follows it? | The credit of the first decision against the sum of all later pay | Equal. The last decision is made at 115 s, and pay runs to 180 s. |
| **Sampling.** Is every start used? | A test: each start comes once before any comes again | Holds |
| **Boundaries.** Is a decision cut in the middle? | Every round plays whole episodes | Holds |
| **Going on.** Does a saved run continue as it was? | A test: networks, optimizer, scales and memory come back equal | Holds. Going on is new. |
| **Signal.** How much of one round's lesson do other rounds repeat? | The gradients of 20 rounds, each from 64 other episodes | **1.8% in MC1b, and nothing that we can measure in MC2** |

The positive controls of the last report (D-170) were not run again. The rules of credit and pay did not change, except for the critic below.

**The last row is the finding.** The bookkeeping is right, and the lesson of one round is nearly all luck. In MC1b about 3,500 episodes carry as much signal as luck, and a run of 15 minutes has 21,000. In MC2 the signal is below what 20 rounds can show.

*A policy with nothing left to learn also shows no signal.* So the number alone does not say that a learner is stuck.

**One justified change.** Every start is played about 14 times in a run, and MC1b's and MC2's starts had been played as often before. The critic now also reads what earlier plays of the same start were paid (`learner.Memory`). The policy never sees this. Earlier plays do not depend on today's choices, so they favour no choice and take luck out of the lesson.

*Why we expected much of it:* 87% of the spread of a return in MC1b, and 78% in MC2, belongs to the start and not to the luck of one game. We learned later that this counts the start's dice too (section 6.2). With new dice in each game only 40% and 44% belong to the scene.

**One weakness that these checks did not see.** All plays of a start had the same dice (section 5).

**One thing that we saw and did not change.** Half of the units in the first layer stand at their limit after training, and none do in a fresh network. After 15 more minutes it is 64% in both problems. No unit is stuck on one side. Such a unit tells "more" from "less" and no longer "how much". We do not know whether that costs anything.

## 3. MC1a with the repaired learner

MC1a is the positive control of the whole pipeline. One jungler is alone on the map, so nothing is left to luck and the best order is known.

**Registered before the run** (`mc1a.py --repaired`, commit 29ee8f9): the old pass line, which is at most 5% lost and an interval above the best simple rule, on 128 starts that no run had seen. We expected 4 to 7% and gave a pass 40%.

**Result: a miss, close to the line.** It used 15 minutes, 48,896 episodes and 247,046 decisions.

| On the 128 registered starts | Lost against the best order |
|---|---:|
| **Learner, repaired** | **5.7%** |
| The script of full games | 6.4% |
| Best pay per second, if it can be finished | 8.1% |

It is 5 ±17 gold of 765 ahead of the script, and 18 ±19 ahead of the best pay per second. Both are level, and the line asked for more.

**The learner did unusually well on that book.** We played it on the starts of all four books, 512 in all. This was not registered.

| On all 512 starts | Lost | Finds the best order |
|---|---:|---:|
| The script of full games | **6.5%** | 39% |
| **Learner, repaired** | **8.3%** | 34% |
| Best pay per second, if it can be finished | 10.0% | |

- It is **1.8 ±1.3 points behind the script** and 1.7 ±1.4 points ahead of the best simple rule.
- **The repair helped.** On the same starts it is 11.1 ±3.4, 3.7 ±2.0 and 1.6 ±2.5 points ahead of the three earlier networks. The last of these is not certain.
- In the enemy's jungle, where no training start was, it loses 10.8% and the script 8.5%.

**It stopped improving after about five minutes.** The checks on the validation starts read 9.7, 11.5, 8.0, 7.7, 6.2, 8.0, 8.6, 7.9 and 7.7%. Ten more minutes brought nothing.

**Why? We tested four explanations.** None of the first three is the main cause.

| Explanation | Test | Answer |
|---|---|---|
| Luck in the pay | There is none here. The critic foresees about 95% of the returns. | No |
| Too few starts, learned by heart | The network on its 2,048 training starts and on 2,048 new ones of the same kind (`mc1a_books.py --memory`) | A small part. It is behind the script by 1.4 ±0.6% on the old ones and by 2.3 ±0.6% on the new ones. The difference is 0.9 ±0.9%. |
| It becomes certain too early | The same run with five times the bonus for open options, compared on 2,048 new starts after equal time (`mc1a.py --open`, 6.3 minutes, registered) | No. It is 0.9 ±0.5 points *worse*. |
| The network cannot express more, or needs better lessons | A teacher with exact values for 2,475 decisions (`mc1a_teacher.py`, 2.3 minutes, registered) | Open. The network got worse, from 9.2 to 12.4%. By our own rule that decides nothing, because the examples were few. |

Where it chooses badly, it is sure of itself. 22% of its choices lose more than 15 gold, and there it gives the better camp a chance of 0.0003 and its own 0.98 (medians). The ablation shows that forcing it to stay open does not repair that.

**What MC1a says now.** The pipeline works. From pay alone it learns an order of camps that is a little better than the simple rules, over all 512 starts, and comes close to a script that we wrote with care. It does not get past the script. Most of what is left must be in the network or in how PPO teaches it. *In a problem without luck, searching finds the best order, and learning does not.*

## 4. MC1b and MC2, trained further

**Registered before the runs** (`mc1b.py --more`, `mc2.py --more`, commit 29ee8f9): both go on from the networks of the last report, with the same pay, scenes and pass lines. New are the critic's memory, 8 threads in place of 6, and another seed for the chances. Both were judged once, on 288 final scenes that nobody had seen.

**Did they improve while they trained?** Every check was played on the used-up final book of the last report, which has 288 scenes. The numbers are gold ahead of the network that the run began from.

| Minutes | 3 | 6 | 9 | 12 | 15 | The last three together |
|---|---:|---:|---:|---:|---:|---:|
| **MC1b** | −55 ±69 | +14 ±70 | +22 ±71 | +34 ±75 | +36 ±81 | **+31 ±62** |
| **MC2** | −109 ±159 | +18 ±172 | −51 ±167 | −105 ±182 | +33 ±162 | **−41 ±142** |

- **MC1b rose at every check, and the whole rise is smaller than its interval.** The first check is lower than the start. A new run throws the optimizer's scales away, and the critic changed.
- **MC2 went up and down,** and all of it is inside the noise.
- We had registered that MC2 trains on only if the last checks are 100 ahead. They were not, so it stopped. Section 5 suggests that this check was too blunt.

### 4.1 The judgements

**MC1b is a miss.** On 288 fresh final scenes the network is **65 ±85 gold behind the script**. The line asked for a lead.

| On the 288 fresh scenes | Ahead of the script | Itself earns | Deaths |
|---|---:|---:|---:|
| The script | 0 | 1,659 | 0.06 |
| **Learner, 15 more minutes** | **−65 ±85** | 1,561 | 0.04 |
| Home first, then own camps | −80 ±75 | 1,605 | 0.03 |
| Own camps (its assigned role) | −98 ±80 | 1,597 | 0.02 |
| Learner of the last report | −145 ±72 | 1,530 | 0.06 |
| Rule: best pay per second | −211 ±100 | 1,460 | 0.19 |
| Rule: the nearest | −370 ±97 | 1,463 | 0.32 |
| Rule: the highest value | −477 ±88 | 1,299 | 0.24 |

- **Training may have helped a little here.** The network is 79 ±75 ahead of the one that it began from, on scenes that neither had met. On the used-up book it was 36 ±81, and both books together give 58 ±55. The 288 scenes begin from 48 saved games, so they are not quite independent. Counted by saved game, the interval is ±84 and includes zero.
- It beats the three rules of thumb by 146 ±108, 304 ±105 and 412 ±81. It is level with always taking its own camps (33 ±77).
- Against the style that it never met it is 182 behind the script, and 31 behind on scenes like its training.

**MC2 is a miss.** On 288 fresh final scenes the network is **87 ±193 gold behind the rule** "leave in time, home first when hurt".

| On the 288 fresh scenes | Ahead of the rule | Gold and XP alone | Dragons ahead | Deaths |
|---|---:|---:|---:|---:|
| Rule: leave in time | +3 ±137 | −449 | +0.21 | 0.44 |
| **Rule: in time, home first when hurt** | 0 | −317 | +0.10 | 0.19 |
| **Learner, 15 more minutes** | **−87 ±193** | −393 | +0.09 | 0.19 |
| Rule: the same, with the numbers | −94 ±130 | −342 | +0.05 | 0.14 |
| The script | −167 ±172 | −199 | −0.12 | 0.12 |
| Learner of the last report | −212 ±181 | −484 | +0.07 | 0.23 |
| Farm | −272 ±156 | −188 | −0.21 | 0.10 |
| Farm 45 s, then the dragon | −280 ±174 | −403 | −0.05 | 0.39 |
| Push 45 s, then the dragon | −314 ±172 | −406 | −0.07 | 0.48 |
| The dragon at once | −429 ±182 | −751 | +0.11 | 0.56 |

- **On these scenes we cannot say that training helped.** It is 125 ±170 ahead of the network that it began from. On the used-up book it was 33 ±162. Both books together give 79 ±117. Counting by saved game changes little (±165). Section 5 has a sharper look on the training starts.
- It is ahead of always going at once by 342 ±191 and of never going by 185 ±170. It is level with the script (80 ±184) and with all three rules.

**What we had expected, and what came.**

| | Expected | Came |
|---|---|---|
| MC1b | The critic foresees at least 65% of a return. 60 gold gained. A pass at 25%. | 69%. 79 ±75 gained. No pass. |
| MC2 | The critic foresees at least 45%. 100 gold gained, at 50%. A pass at 20%. | 45%. 125 ±170 gained, which may be nothing. No pass. |

**The better critic did what it was built for, and that was not enough.**

| | MC1b before | MC1b after | MC2 before | MC2 after |
|---|---:|---:|---:|---:|
| The critic foresees, of the spread of returns | 45% | **69%** | 22% | **45%** |
| Spread of the credit of one decision, in gold | 338 | 236 | 808 | 688 |
| Share of one round's lesson that other rounds repeat | 1.8% | 0.05% | not measurable | not measurable |

The measure of the first row was made stricter after MC1b's run and before its value was read. It now uses all that is paid later, on 256 episodes. The old one had given 50% and 27% for the networks before. The networks after the runs were read with the new one only.

In MC1b the spread went down, and the signal is now too small to measure, as in MC2. Half a percent would still be hidden in our noise.

### 4.2 Which behaviours came by themselves?

The learner is paid for gold, XP and dragons only. It names jobs, and scripts carry them out. So "it goes to the enemy's camps" is a choice of its own, and how a camp is cleared is not.

| Behaviour | Problem | Seen? | Evidence |
|---|---|---|---|
| Take the enemy's camps when its own are gone | MC1b | **Yes, and new** | 61% of the first minute goes to them, before 3% |
| Push a lane when both teams' camps are gone | MC1b | **Yes, and new** | 28% of the first minute, before 0%. The scuttlers still get 48%. |
| React to its health, the wave, the laner or its purse | MC1b | No | No share of the first minute moves by more than 3 points |
| Go to the dragon when it is there or soon there, and stay in the lane when it is not | MC2 | **Yes** | It leaves after 44 s when the dragon is there and after 84 s when it comes in 90 s |
| Hold back when the enemy's wave is ahead | MC2 | **Yes, a little** | 17% of the first minute goes to the dragon, and 22 to 24% when it is not. The rule, which does not look at waves, does not move (−1 ±3 points). |
| Go home when hurt, before the dragon | MC2 | **Yes** | At home for 24% of the first minute with 35% HP, and for 15% with 95% (−10 ±3 points) |
| Hold back when many enemies come | MC2 | Open | Its first choice does not change (9% and 10%), and before it did. It leaves 11 ±10 s later, the rule 4 ±5 s. The share falls as much as the rule's, because the dragon is dead sooner. |
| Look at what our jungler does | MC2 | Open | It leaves 25 ±8 s later when our jungler is busy, the rule 4 ±4 s. The first choice does not change. |
| **Push first, so that the wave is ahead when the dragon comes** | MC2 | **No** | It pushes the middle lane in 5% of the first minute when the dragon is there and in 9% when it comes in 90 s (+4 ±3 points). Its predecessor did more of that, 14% and 26% in the first probes. |

**In MC2, 15 more minutes made it more patient and less sensitive.** We changed one thing at a time in 128 scenes, the same ones as in the last report (`closer.py probes`). The numbers are points of percent.

| What changed | First choice is the dragon, before | after | Share of the first minute on the dragon, before | after |
|---|---:|---:|---:|---:|
| The dragon comes in 90 s, and not at once | −21 ±7 | −9 ±5 | −29 ±4 | −29 ±5 |
| Ten minions of ours come, and not ten of theirs | +13 ±6 | **+3 ±3** | +13 ±4 | **+6 ±4** |
| 95% HP, and not 35% | +7 ±5 | +2 ±3 | +14 ±5 | +8 ±4 |
| Four enemies come, and not none. The dragon is there. | −9 ±6 | **+1 ±3** | −13 ±5 | −13 ±6 |

With the dragon there it now goes at once in 9% of the scenes, where its predecessor did in 25%. So its first choice has less room to move. But the share of the minute moves less too. *The conditional timing that the last report found is still there for the clock. For the wave and its health it is weaker, and for the enemies the first choice no longer shows it.* What a learner has found in 15 minutes here is not stable.

**The new behaviour in MC1b earns something.** Where at most one own camp and at least two of the enemy's are there (60 scenes), the network is 232 ±156 gold ahead of its predecessor. Against the script it is level there (69 ±233). With three or more own camps it is behind the script (−164 ±128). These groups were cut after the run, and MC1b's shares have no intervals and no rule beside them.

**Using a wave that is ahead is not the same as making one.** MC2's learner waits longer when the enemy's wave happens to be ahead. We see no sign that it pushes in order to get there. It also has little reason to. Pushing first and then going is worth no more than farming first and then going (−34 ±156 gold for 45 s, −78 ±140 for 20 s). *This may be true, or it may be our scripts, who do not punish a lane that is left behind as people would.* We changed no rule to make the pattern pay.

## 5. Did the learners learn the dice by heart?

This question came out of section 6. A training start is one saved game, and its seed is saved with it. The nine scripts decide by that seed whether they go for an objective and how bold they are. So whenever a start came round again, the others were in the same mood at the same second. A policy that sees a start more than twenty times could learn what worked there.

`dice.py` plays the 1,536 training starts twice, with their own dice and with new ones. The hidden state is the same. The script and three rules play as well. *They cannot learn, so they show what is only the luck of these seeds.* All numbers are gold ahead of the mean of these four, and the intervals are counted by saved game, of which there are 96.

| On the training starts | Their own dice | New dice | Lost with new dice |
|---|---:|---:|---:|
| MC1b's learner, before | +61 ±28 | +60 ±32 | 2 ±39 |
| MC1b's learner, after 15 more minutes | +143 ±33 | +99 ±31 | 44 ±44 |
| **MC2's learner, before** | +121 ±70 | −5 ±79 | **126 ±100** |
| **MC2's learner, after 15 more minutes** | +282 ±75 | +150 ±75 | **132 ±93** |

- **MC2's learners had learned a part of their starts by heart.** They lose 126 and 132 gold with new dice. None of the rules loses or gains more than 26 against the script. For the later learner this is about half of its lead, and for the earlier one all of it.
- In MC1b the later learner points the same way, at the edge of what we can show.

**Take the dice away, and the extra training did help MC2.** With new dice the later learner is **155 ±94 gold ahead of the earlier one** over these 1,536 starts. MC1b's is 39 ±40 ahead. That is a sharper look than the 288 final scenes allow. It has two limits. These are the training starts, so other things about them can be learned by heart too. And we looked because the table above suggested it.

*A part of the training went into something that is worth nothing in any other game.* The remedy is a new seed in every episode, and the engine can do it at once. Whether a learner then ends higher we have not tested. The 6.2 minutes that were left could not have shown it.

## 6. Can playing a moment out name a better plan, from what the player could know?

The last report found that playing every plan from a scene gains 393 ±84 gold in MC1b and 543 ±180 in MC2 over the best single plan. That number knows what no player knows. This section asks how much is left without it. No network was trained for it (`belief.py`, `foresight.py`).

### 6.1 How it works

```mermaid
flowchart LR
  A["The scene<br/>(hidden part closed)"] --> B["What our team sees<br/>and saw last"]
  B --> C["16 hidden states<br/>that look the same"]
  C --> D["Every plan is played<br/>in all 16, 5 minutes each"]
  D --> E["The plan with<br/>the best expected value"]
  E --> F["The true game,<br/>with luck nobody has seen"]
```

**What is drawn anew in each of the 16 states:**

| Hidden from the player | Where the draw comes from |
|---|---|
| Where each unseen enemy is, and its HP | An enemy of the same role in one of 160 other scripted games, last seen near the same place about as long ago |
| Who sets out for the dragon (MC2) | Training scenes in which the team saw the same, and would see the same places |
| How the enemy likes to play | One of the three styles, each with the same chance |
| What the scripts will feel like doing | A new seed for everything that is left to chance |

A drawn state is thrown away and drawn again if our team would see something else in it than in the true game. In the end 99.7% of the states fit in MC1b and 92.4% in MC2.

**What each comparison knows.**

| | Hidden enemies | The enemy's style | The dice of the scripts | The luck of the true game |
|---|---|---|---|---|
| **Planner** | drawn | drawn | drawn | no |
| No fog | **true** | **true** | drawn | no |
| Hindsight | **true** | **true** | **true** | no |

**How a plan is picked.** The plan with the best mean of 16 noisy games is often only the luckiest. So every mean is pulled towards what that plan is worth in general, by the share of its spread that is luck. What a plan is worth in general comes from the validation scenes. The planner never names a plan because of a value from the true game.

*This step matters.* Without it, taking the best plain mean, the planner loses 41 ±124 gold in MC1b and 57 ±225 in MC2.

**How it is judged.** The true game is played twice with small displacements that no planner had, on the first 96 (MC1b) and 144 (MC2) of the fresh final scenes. Those are the games that judged the networks in section 4.

**What we registered** (`foresight.py`, commit 7ce0e93): the planner is *viable* for a problem if its gain over the best single plan has an interval that leaves out zero, choosing among the fixed plans alone. After that, and before any gain was read, we changed how much the two planners *without fog* trust their games. The planner itself stayed as it was. With the registered version no fog gains −2 ±129 and +77 ±249.

**A reviewer found a leak before the first game.** The first version copied the seed of the true game into every drawn state. The scripts decide by that seed whether they go for an objective and how bold they are, up to 75 s ahead. So the planner would have known what the enemy was about to feel like doing. Now every drawn state has a new seed, and a test holds that down. Two games that look the same and differ in what is hidden, the seed included, give the same draws.

### 6.2 What it found

**Against always playing the script,** which was the best single plan on the validation scenes in both problems.

| Who picks the plan | MC1b, 96 scenes | MC2, 144 scenes |
|---|---:|---:|
| Hindsight: true hidden state, true dice | **+555 ±123** | **+721 ±234** |
| No fog: true hidden state, new dice | +22 ±116 | +136 ±153 |
| **Planner: 16 drawn hidden states** | **+34 ±95** | **+112 ±148** |
| The learner of section 4, on the same scenes | −114 ±136 | +106 ±262 |
| The best simple rule, on the same scenes | −193 ±160 | +141 ±258 |
| *Share of hindsight that the planner recovers* | *6% (−13 to 21)* | *15% (−5 to 35)* |

**By the line that we had registered, playing plans out is viable in neither problem.** *Not shown* is not *worthless*. The intervals allow 129 and 260 gold.

| Expected before the games | MC1b | came | MC2 | came |
|---|---:|---:|---:|---:|
| Hindsight | 330 | 555 | 430 | 721 |
| No fog | 290 | 22 | 300 | 136 |
| The planner | 200, viable at 85% | 34, no | 150, viable at 55% | 112, no |

**We were wrong about what matters.** We had expected that hiding the enemies costs the most and new dice cost little. It is the dice that cost, 533 ±117 gold in MC1b and 585 ±218 in MC2.

**What the fog costs we cannot say.** With 8 games each, whoever sees through it is ahead of the planner by −9 ±102 gold in MC1b and by 75 ±146 in MC2. These intervals are as large as every realistic gain on this page.

**So most of the gain of the last report was the dice.** Our scripts throw a die every 75 s for whether they go for an objective, every 60 s for how bold they are, and every 20 s for whether they throw. All of it follows from one number, the seed of the game. The last report compared plans in copies of one game with one seed. The best plan of a scene was the one that fits what nine scripts would do in the next minutes. The other results of that report are means over scenes from 48 saved games with a seed each, so they are not touched. The same holds for [macro_results.md](macro_results.md), whose 24 variants have 24 seeds.

*No player could know all of this, with or without fog. A part a player could know.* Four of the nine scripts are team-mates, who would say what they are about to do. And a mood lasts up to 75 s, so it already shows in how people move. The new dice throw both away. How much of the 533 and 585 gold that is, we have not measured.

**The spread of a plan's lead over the script says it once more** (standard deviations in gold).

| | MC1b, between scenes | MC1b, within one scene | MC2, between scenes | MC2, within one scene |
|---|---:|---:|---:|---:|
| With the true dice, as in the last report | 639 | 491 | 1,161 | 1,329 |
| With new dice in each game | **281** | 806 | **325** | 1,695 |

*Between scenes* is all that a choice by the scene can use. In MC1b it is about a tenth of the variance with new dice, and in MC2 a twenty-fifth.

**A more exact look finds a small gain at best.** The true game is one throw of the dice. The eight games without fog have eight other throws, which the planner did not have either. Valued there, its choices gain **50 ±52** in MC1b and **51 ±84** in MC2. Hindsight's choices gain −18 ±76 and −18 ±111 there. So the plans that hindsight picks are no better than the script as soon as the dice fall differently. This look was added after MC1b was read and before MC2 was.

**In MC2 it is no better than a simple rule.** When it may also choose the rules and the network, it gains 115 ±215. Always playing "leave in time, home first when hurt" gains 141 ±258 on the same scenes.

**The learners, measured over the dice.** In the drawn states of these scenes every contestant plays 16 games for each scene, so the intervals are narrower than in the true game. MC1b's learner is 80 ±46 gold behind the script there. MC2's is 75 ±85 ahead of it, and the rule that also counts enemies 148 ±84. This is description.

### 6.3 Would more computing help?

What the planner gained in the true game with fewer drawn states:

| Drawn states for each scene | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| MC1b | +9 | +23 | +26 | +30 | +34 ±95 |
| MC2 | −2 | +9 | +29 | +66 | +112 ±148 |

What it could gain with more, **estimated and not measured**:

| Games for each scene and plan | 16 | 64 | 256 | no end |
|---|---:|---:|---:|---:|
| MC1b, the planner | 53 | 83 | 96 | **102** |
| MC1b, choosing among rules and network too | 63 | 100 | 116 | 122 |
| MC1b, no fog | 122 | 159 | 172 | 177 |
| MC2, the planner | 110 | 183 | 230 | **253** |
| MC2, choosing among rules and network too | 221 | 312 | 363 | 386 |
| MC2, no fog | 134 | 220 | 262 | 292 |

The estimate takes how the leads spread in the planner's own games, and assumes that its belief is right and that leads are normal (`with_more_draws`). We added it after both problems were read. On made-up books with a known answer it is right to about ±25 gold in MC1b and ±60 in MC2. If the scenes of MC2 did not differ at all, it would still find about 80.

- **Four times the computing could give 60% more.**
- **Even endless computing would leave most of the hindsight gain out of reach,** about four fifths of it in MC1b and two thirds in MC2.
- *This is no limit for every way to play.* It is what choosing **once** among our plans can bring. Whoever looks again every few seconds could gain more.

### 6.4 What it costs

| | MC1b | MC2 |
|---|---:|---:|
| Plans × drawn states × minutes | 12 × 16 × 5 | 14 × 16 × 5 |
| Game time for one decision | 16 hours | 18.7 hours |
| **One decision, 8 threads of the desktop PC** | **about 10 s** | **about 12 s** |
| The whole study, with rules, network, no fog and hindsight | 35 min | 61 min |

With 256 drawn states, which section 6.3 suggests for a single moment, a decision takes about 3 minutes. A decision every 30 s in a game of 30 minutes would then be 3 hours of computing for one player on this machine. That is possible overnight, and too slow to wait for. Plans that are clearly behind after 16 games need not be played further, which we have not built.

### 6.5 The price of a dragon changes the values more than the choice

We chose and valued everything in MC2 again at five prices. The games are the same. All of it is description.

| A dragon counts | Best single plan | Planner | No fog | Hindsight | Same plan as at our price | Our choices, counted at this price |
|---|---|---:|---:|---:|---:|---:|
| 0 | farm | −62 ±113 | +83 ±131 | +658 ±164 | **21%** | −12 ±195 |
| 480 (the poorest bonus, bought in the shop) | script | +12 ±123 | −6 ±114 | +525 ±184 | 55% | −8 ±124 |
| **1,298 (ours)** | script | +112 ±148 | +136 ±153 | +721 ±234 | 100% | +112 ±148 |
| 1,875 (the richest bonus) | script | +222 ±211 | +285 ±240 | +999 ±277 | 79% | +196 ±181 |
| 2,553 (from won games, very imprecise) | script | +360 ±300 | +361 ±328 | +1,316 ±334 | 63% | +295 ±229 |

- **Another price names another plan in a fifth to four fifths of the scenes.** Many of these scenes are close calls. At our own price the planner and "no fog" name the same plan in only 47%.
- **What the other choice is worth is small.** Whoever chose at our price loses at most 65 gold when a dragon is really worth something else, and nothing that we can measure.
- **The price does decide how large a gain looks.** At 1,875 and 2,553 the interval leaves out zero, and at our price it does not. We do not count that as a pass. It is five looks at the same games.
- The dice cost most at all five prices.

### 6.6 What this belief still leaves out

- **It keeps some things as they truly are.** They are the enemies' level, items, gold, mana, cooldowns, Smite, buffs and wards. So are what they know of us, minions in the dark, and in MC2 the state of camps that we have lost sight of. The scoreboard shows level and items to a player. The rest is a small help that no player has.
- **The other nine are scripts, and the planner has the same scripts.** It knows exactly how a quiet, a reactive and an aggressive enemy plays, and only not which one it faces. *A planner for games of people would have to guess that as well.* This is the largest gap between this result and an advisor.
- **It knows how our scenes are made.** Who goes for the dragon is drawn from the same generator as the scenes. The held-out scenes have more enemies than training, and the planner was not told.
- **Enemies that are sent vanish.** In MC2 a scene puts them on their way in one step, so "just gone out of sight" gives them away. The network sees that too. In the 42 scenes in which it happens the planner gains 245 ±346, and 57 ±152 in the other 102. So a part of the small gain in MC2 may come from there.
- **It throws away what people would say and show.** See section 6.2: team-mates' plans, and moods that already show.
- **It chooses once and then a script plays on.** A planner that looks again every five seconds could gain more. That costs 24 times as much for two minutes, and we did not try it.

## 7. What it cost

| Training | Minutes | Episodes | Decisions | Game hours |
|---|---:|---:|---:|---:|
| MC1a with the repaired learner | 15.0 | 48,896 | 247,046 | 1,388 |
| MC1a, taught exact values | 2.3 | | 2,475 | |
| MC1a with a larger bonus for open options | 6.3 | 22,592 | 121,458 | 641 |
| MC1b, further | 15.1 | 20,800 | 131,879 | 1,040 |
| MC2, further | 15.0 | 20,928 | 205,615 | 1,046 |
| **Together, of 60** | **53.8** | | | **4,115** |

- **6.2 minutes were left on purpose.** No question was left that they could have answered.
- One seed for each run. 8 threads for the games and 3 for the networks, on the development PC.
- **Not training:** the planner's games, 96 minutes and 116,736 games. The judgements, curves, checks and the dice study came on top and were not added up. Some of them ran beside other work of the owner, so we state no speed from them.

## 8. What was reviewed, and what it found

An independent reader, another agent that had not written it, read the planner before its games were played. We asked what in it could make the result wrong.

| It found | What it would have done | What we did |
|---|---|---|
| Every drawn state had the true game's seed | The planner would have known the scripts' moods. It would have looked viable. | New dice for every drawn state, and a test |
| The prior's luck came from games that differ less than drawn states do | Too much trust in single scenes | The spreads come from the planner's own games |
| "Who goes" did not depend on whether our team could see the place | The belief would have been a little wrong near our wards | What is in sight belongs to the key |
| Two programs could have read results of another network or other states | Mixed records | Every file says what it was made from, and refuses |
| The held-out scenes have more enemies than the belief assumes | The planner is a little worse than it could be | Not changed. It is a limit (section 6.6). |

**The first finding is the most important event of this work.** It also explained the last report's own number, which had the same leak and which nobody had noticed.

A second reader checked this page against its records before it was finished. The table cells agreed. Fifteen sentences claimed more than the evidence carries, and we corrected them. Section 5 had no control and now has one. The fog was called harmless without a test that could show harm. The estimate of section 6.3 was used as a limit for every learner.

## 9. What this means, and what we propose

**Why do the learners stop at the level of a simple rule?** We do not know. There are three candidates, and none is excluded.

1. **These scenes may hold little to choose.** Choosing once among our plans is worth about 100 to 180 gold in MC1b and 250 to 390 in MC2 by the estimate of section 6.3, and the luck of one game is 800 and 1,700. A learner has to find small differences in very loud games.
2. **The learner may have a limit of its own.** MC1a has no luck and known room, and it stops there too. We know that half of its first layer saturates, and not whether that matters.
3. **The starts always had the same dice.** A part of MC2's training went into them (section 5).

**Would more training pass the lines?** In MC1b we do not expect it. A quarter of an hour brought 40 to 80 gold there, and the last checks hardly rose. In MC2 it is open. A quarter of an hour brought 125 to 155 gold, and the rule is ahead by 87 ±193 on the final scenes and by about 66 on the training starts with new dice. But a part of the training is lost on the dice, and 288 final scenes cannot tell a gain of 100 from none.

**For the post-game advisor:**

1. **Values have to be averaged over the dice of the future.** An advisor that replays one game with its own seed will tell the player what fitted that one future. It would be sure of itself and wrong. Here the gain fell from 555 to 34 and from 721 to 112 gold.
2. **"What would have been better" and "what could you have known" are now two numbers** that we can compute. The second one still misses what team-mates say and what people already show.
3. **One moment is rarely worth an advice.** With 16 draws the lead of a plan in one MC2 scene is known to about ±830 gold, and scenes differ by 325. Several hundred draws are needed, or many similar moments of one player taken together.
4. **General advice is on firmer ground.** Over 288 scenes, leaving in time is 432 gold ahead of going at once. That holds for these scripts.
5. **The computing is affordable.** Ten seconds for a rough look at a decision, about three minutes for one that can be trusted more.

**What we recommend, in this order.** None of it is started, and only the last needs training.

| | Step | Why |
|---|---|---|
| 1 | **A check of the room before any learner.** Play the plans of a new problem with new dice, and measure how much a plan's lead differs from scene to scene. Train only where choosing by the scene can gain more than a number written down before. | About ten minutes for each problem. With the true hidden state it reads a little too high (177 and not 102 in MC1b). |
| 2 | **That check on several kinds of moment:** roaming to a lane under attack, an even fight against one with more people, a dive, giving up a tower for an objective, going home before a purchase | MC1b and MC2 may be poor questions and not poor learners. Moments with larger consequences should have more room. |
| 3 | **A belief about intentions.** Keep what team-mates are about to do and the moods that already show, and draw the rest. | It says how much of the 533 and 585 gold a player could have known. The bots need one seed for each team and stretch of time. |
| 4 | **What a dragon is worth in wins.** Several thousand scripted games. | The size of every value in MC2 follows from it, and the choice only a little (section 6.5) |
| 5 | **If a learner trains again: new dice in every episode, and a judgement on at least 1,500 scenes with new dice.** The cheapest test is MC2 once more, 15 minutes. MC3 only if its problem passes step 1. | A learner should not be able to learn a future by heart (section 5). 1,536 starts see ±94 gold, and 288 scenes ±170. |

**We advise against** more minutes on MC1b or MC2 in the way they were trained and judged here. The same goes for a larger network or orders in place of jobs on them. Each would look for less than the noise.

**Does the reward need more work?** For gold and XP, we see no reason. The learners do what it pays, and we found no exploit. For lasting effects, yes, and it is not urgent. The dragon's price is `assumed` and known to a factor of five at best. It sets the size of every value in MC2, and changed the choice at a small measured cost.

## 10. Limits

- **One seed for each run,** scripts all around, and nothing compared with real games.
- **The planner's test could only have seen a large gain.** Its intervals are 95 and 148 gold wide on each side. We had expected 200 and 150.
- **The best of 12 to 14 plans is not the best play.** A plan is fixed for up to a minute and then a script takes over.
- **"Dice" are how our scripts vary.** People also vary, and not at random. A player who knows an opponent foresees a part of it. So for real games the share that nobody could have known may be smaller than here.
- **Five minutes, gold, XP and a price.** Not a win.
- **What was added after a result was read:** the values over new dice, the spreads, the estimate for more draws and its test, the planners at 8 games, the learners over the drawn states, the dice study with its control, the groups of scenes, the intervals by saved game, and MC1a on 512 starts.
- **Scenes are not quite independent.** 288 scenes begin from 48 saved games. Counted by saved game (`closer.py by_game`), most intervals change by less than a tenth. MC1b's gain over its predecessor is the only one that crosses zero.

## 11. How to repeat it

Every program lives in `v2/studies/rift_learning` and says at its top how it runs. The networks and the played games stay in `runs/`, which git ignores.

| Program | What it gives |
|---|---|
| `pipeline.py` | The checks of section 2 |
| `mc1a.py --repaired`, `--open`, `mc1a_books.py`, `mc1a_choices.py`, `mc1a_teacher.py` | Section 3 |
| `mc1b.py --more`, `mc2.py --more`, their `--judge`, `curve.py`, `closer.py probes`, `closer.py by_game` | Section 4 |
| `dice.py`, and with `--gained` | Section 5 |
| `belief.py`, `foresight.py` | Section 6 |
| `ledger.py` | Section 7 |

Training is refused when the ledger is full. How the hidden states are drawn, and why the dice must be drawn too, is explained in [walkthroughs/mc1_mc2.md](walkthroughs/mc1_mc2.md).
