# MC1 and MC2: allocation and objectives, with learners

Status: finished on 2026-12-29 and waiting for the owner's review. This page is the report of the assignment of that day. Every pass line was committed before its run. Training used 119.9 of 120 minutes. It supports no research claim, all partners and opponents are scripts that we wrote, and nothing was compared with real games.

**Continued and corrected in [mc1_mc2_more.md](mc1_mc2_more.md), written later the same day.** 54 more minutes of training changed no verdict. *And one number of this page means less than it seems:* the best plan of each scene was 393 and 543 gold ahead because every plan was played with the same dice, so it knew what the scripts were about to do. With dice that nobody knows, 34 ±95 and 112 ±148 are left. The text below is as it was.

**The answer in short.**

| | Question | Pass line | Result | |
|---|---|---|---|---|
| **MC1a** | Which camp next, with a deadline? | At most 5% lost against the best order | 11.4% lost, level with the best simple rule on average | Miss, with a learner that had faults |
| **MC1b** | Camp, lane, the enemy's jungle, or home? | Above the script of full games | 87 ±78 gold behind it, well ahead of "nearest" and "highest value" | Miss |
| **MC2** | The wave or the dragon, and when? | Above the rule that was best on the validation scenes | 29 ±176 gold ahead of that rule, and 81 ±182 behind another registered one | Miss |

- **In MC2 a learner found a part of conditional timing by itself.** It goes to the dragon sooner when our wave is ahead, when it is healthy, when the dragon is there already and, by a little, when fewer enemies come. Whether it watches our jungler is open. It does not allow for a longer way, and the gold in its purse changes nothing. It is paid only for gold, XP and dragons. This is one seed. It is much better than always going at once, and level with simple rules.
- **In MC1b it did not.** It allocates by which camps are there, and hardly by health, laner or wave. A linear model of these circumstances found nothing to gain there either, and it did find a planted rule worth 170 gold.
- **Playing a moment out finds more than any policy we have.** Whoever plays 12 to 14 plans from a scene finds one that is 393 ±84 (MC1b) and 543 ±180 (MC2) better than the best single plan. This number knows what no player knows, such as where hidden enemies are. How much of it a player could have had is not measured.
- **Pushing before the dragon showed no gain.** We changed no rule of the game to make a familiar strategy pay.
- **The price of a dragon decides much of this.** At no lasting value, farming is the best plan, and at our price it is level with going in time.
- **Our own learner had faults, and we found them late.** A review showed that it could not see its health in MC1b, which we had already reported as a result (section 8). 83 minutes were spent by then.

**Where the fourteen parts of the assignment are.**

| | Asked for | Where | State |
|---|---|---|---|
| 1 | OpenAI Five and what we adapt | Section 10.1, in full in [learning_architecture.md](learning_architecture.md) §2 | Done |
| 2 | Learned or scripted, a matrix | Section 10.2, in full in [learning_architecture.md](learning_architecture.md) §3 | Done, provisional |
| 3 | Simulator corrections and their validation | Section 11 | Done |
| 4 | Results of MC1 and MC2 | Sections 5 to 7 | Done, three misses |
| 5 | Heuristics and optimal baselines | Sections 5 to 7 | Done. MC1a has the exact best, the others a tested best of 12 to 14 plans. |
| 6 | Evidence of conditional behaviour | The probes in sections 6 and 7 | Done. In part in MC2, no in MC1b. |
| 7 | Reward sensitivity and exploitation | Section 9 | Partly. The learner without the dragon's price was not run. |
| 8 | Are jobs or a hierarchy justified? | Section 10.3 | Partly. The learner that gives orders was not run. |
| 9 | Replays to watch | Section 12 | Done |
| 10 | Compute | Section 13 | Done |
| 11 | What it means for the advisor | Section 14 | Done |
| 12 | Next experiments | Section 15 | Proposed |
| 13 | Limits and decisions | Section 16 | Done |
| 14 | Growth, commits, CI | Section 17 | Done |

**What was finished, what failed, and what was left out.**

| State | What |
|---|---|
| **Finished** | The review of OpenAI Five against its text. The matrix of learned and scripted decisions. Mechanics version 3 with a checked reason for every changed digest. Four styles of script. The exact best order for MC1a. Values of 12 plans and 3 rules for MC1b, of 14 plans and 3 rules for MC2. A price for the dragon. Probes, planted effects, a positive control, sensitivity to prices, replays. |
| **Run, and the pass line was missed** | MC1a (three runs), MC1b (three runs, one of them paid for itself), MC2 (one run). MC2's first run stopped before it was judged. |
| **Not run, no minutes left** | MC2 without the dragon's price. A learner that gives orders in place of jobs. MC1a with the repaired learner. A second seed. |
| **Not run, by choice** | A potential, or pay for winning, in training: no episode ends with a win here, and a potential changes how fast a learner learns and not what is best. Other half-lives and prices of XP in training: the finished games were counted again instead (section 9). A blend of team spirits: one learner has only the two ends, and MC1b ran both. The F1 agent with an adapter: argued on paper ([learning_architecture.md](learning_architecture.md) §6). |
| **Proposed** | Section 15 |

## 1. The assignment

The owner accepted the full map and asked for this, in short:

- Value macro decisions. The later product is an advisor that looks at a finished game. Execution may be scripted where that helps.
- Review how OpenAI Five divided learning and scripts, and decide the division here ([learning_architecture.md](learning_architecture.md)).
- Correct the simulator where a decision depends on it: the first jungle clear, items, scripts that react.
- MC1: one champion with several incomes. MC2: an objective with a price, uncontested, contested, and in circumstances in which it should be left.
- Pay nothing for a behaviour we like. Measure against simple rules and the best alternatives, on circumstances that training never showed.
- At most 120 minutes of training in all, 30 for one run, one seed. Stop when a run passes, and explain a plateau before anything is extended.
- Stop after MC2.

## 2. Questions that stay apart

| | What it is | Where it is used |
|---|---|---|
| Pay | What the learner is given during training | Section 4 |
| Pass line | A number that was written down before the run | Sections 5 to 7 |
| Value of an alternative | What the team gains when one plan is played from a saved moment and scripts play on | The yardstick of sections 6 and 7 |
| Winning | Who destroys the Nexus | Section 4, for the price of a dragon |
| Diagnosis | Everything else, such as how often it went home | Never paid and never a pass line |

## 3. What a value is here

Every scene of MC1b and MC2 is a moment of a scripted game with some circumstances set by hand. The one champion under study follows a plan, a rule or a learner for 120 s, and scripts play on for another 180 s. **The value is what its team gained on the enemy in gold and XP in these five minutes.** One XP counts 0.42 gold, by the prices of the reference (`rewards.md`).

Two things follow. A value belongs to the scripts that play on: with other partners it would be another number (section 9). And it contains luck, because nine others fight as well. So every scene is played two to four times with the champion a few steps displaced, and every comparison is made on the same starts.

*The best plan of a scene is not known exactly.* Whoever takes the plan with the highest measured value takes its luck too. We pick a scene's plan on all displacements but one and read its value on that one. This number is a little too low, and the plain highest mean is too high.

## 4. What the learners are paid

| Run | Pay for each decision | Half-life |
|---|---|---|
| MC1a | The jungler's gold and 0.42 of its XP | none, the deadline is the end |
| MC1b, for the team | The change of the team's lead over the enemy in gold and XP | 180 s |
| MC1b, for itself | The jungler's own gold and XP | 180 s |
| MC2, the dragon at its price | As MC1b for the team, and the price below for each dragon that the team takes more than the enemy | 180 s |
| MC2, gold and XP alone | As MC1b for the team | 180 s |

In MC1b and MC2 the learner decides for 120 s, and what happens in the 60 s after that still belongs to its last decision. **Nothing else is paid.** There is no pay for having pushed, for being early, for helping, for following an enemy, for a full health bar or for a safe retreat. A death costs what the enemy gets for it.

**What helped the learners.** Three things, and all of them stayed in the evaluation. Episodes begin at moments of scripted games with varied circumstances. The learner has one role and a list of jobs for it. Scripts carry the jobs out. There was no pay for a lane, no weaker monster, no opponent that grows stronger and no network from an earlier task. So there was no aid that had to be taken away at the end.

The run without the dragon's price was not made (D-171).

"For the team" is a team spirit of 1 and "for itself" one of 0. With a single learner a blend of the two adds nothing that we ask about. What a blend does among several learners is computed in [rewards.md](rewards.md) §7.

### 4.1 What a dragon is worth

A dragon pays about 75 gold and 220 XP on the spot and leaves a bonus that lasts for the rest of the game. No score of ours sees the bonus. A learner that is paid gold and XP therefore undervalues dragons, and a study that finds "leave the dragon" may only have found that.

**We asked who wins** (`dragon_price.py`). In 240 scripted games one team got a present at 12:00, and scripts played to the end. Either the five got gold, or the team got the bonus of dragons and not their gold and XP. Without a present each side wins half of the games by symmetry.

| Present at 12:00 | The team wins, of 240 games |
|---|---:|
| 300 gold for each of the five | 49.8% ±6.3 |
| 600 gold for each | 57.1% ±6.1 |
| The bonus of two dragons | **63.7% ±6.0** |
| Of three | 61.0% ±6.1 |
| Of four, with the soul | 64.6% ±6.0 |

**The bonus is worth something**, and more dragons were not visibly worth more. Put together, one dragon does as much as 2,550 gold for the team, but the interval runs from 840 to 16,200. A lead in gold moves these games too little to measure with. We had written down before the run that an interval wider than a factor of ten is not used.

**So we took the price from a shop**, as for a level ([rewards.md](rewards.md) §3): what five champions of level 10 would pay for the same attributes.

| Infernal | Mountain | Ocean | Cloud | Hextech | Mean |
|---:|---:|---:|---:|---:|---:|
| 1,687 | 480 | 1,459 | 990 | 1,875 | **1,298** |

We use **1,298 gold for a dragon**. It is `assumed`. Some of its prices are those of the reference game's basic items from general knowledge, and it does not see that a bonus grows with the game. It lies inside the interval that the wins gave, near its lower end. Section 9 shows what other prices would change.

## 5. MC1a: which camp next?

**The problem.** Our jungler is alone on the map with a deadline of 60 to 150 s. Of 14 camps some are there, some come back at a known time, and some are gone. It earns gold and XP until the deadline. The best order is known: a search plays the orders in the engine and gives up those that cannot win (`sequence.py`, which finds the best of every order on 16 small starts).

**What no training start has:** sets of own camps that were set aside (16 of 64), deadlines of 90 and 135 s, and starts in the enemy's jungle. Each is a group of its own in the results.

**The simple rules are good, and each fails somewhere.** On the 128 final starts:

| Rule | Lost against the best order | Like training | Other camps | Other deadlines | From their side |
|---|---:|---:|---:|---:|---:|
| The script of full games | **5.3%** | 5.0% | 0.0% | 8.9% | 6.8% |
| Best pay per second, if it can be finished | 9.6% | 8.9% | 10.9% | 8.6% | 9.9% |
| Best pay per second | 9.8% | 8.9% | 11.5% | 9.1% | 9.9% |
| Where work can begin soonest | 10.3% | 10.9% | 9.0% | 14.4% | 6.2% |
| The nearest camp that is there | 10.8% | 12.0% | 9.5% | 14.5% | 7.0% |
| The richest camp | 41.4% | 41.4% | 36.2% | 40.8% | 47.1% |

"Nearest first" costs a tenth on average. It goes wrong when a rich camp comes back on the way, or when the deadline allows one more camp only in another order.

**The first run missed.** Registered before it: at most 5% lost, and better than the best simple rule. It lost **20.1%** after its 10 minutes and 301,000 decisions. On starts like its training it lost 20.2%, so it did not fail to generalize. It had not learned the task.

**Why.** We let the same network copy a rule that it could watch (`mc1a_why.py`), without any reinforcement learning. The rule loses 9.0% on the validation starts.

| Copy of the rule "where work can begin soonest" | Agrees with the rule | Lost |
|---|---:|---:|
| The network of the first run | 88% | 16.8% |
| The same with scaled inputs | 90% | 13.7% |
| The same, twice as wide | 91% | 13.9% |
| **One small network for all camps** (`learner.CampActor`) | 94% | **9.5%** |

The first network could not express a simple comparison of 14 camps from 11,000 examples, so no amount of reinforcement learning was a good use of time. The second one reads each camp with the same weights. It contains no hint of which camp is good.

**The second run missed too, and by less.** Same pay, seed, time and pass line, only the new network, and 128 final starts that no run had seen. It lost **12.5%**: 10.8% on starts like training, 10.7% with other camps, 12.8% with other deadlines and 15.6% from the enemy's side. The simple rules lost between 9.9% and 12.1% there, except for "richest" with 48.8%, and the script lost 7.6%. It improved for four and a half minutes and then stood still.

**A first explanation, and its test.** One jungler alone meets no luck, which means that every choice can be played again with another camp named, and the difference is exact. We did this for all 313 decisions on 64 fresh starts (`mc1a_choices.py`). In 28% of them another camp was worth more than 15 gold more, and there the policy gave the better camp a chance of **0.0001** and its own 0.99 (medians). It had become certain too early.

PPO adds a small bonus to the pay for keeping options open. The odds between two jobs end at about exp(g / c), where g is their difference in spreads of the advantage and c the bonus. At our c = 0.01 a third of a spread gives 10¹⁴ to 1. So we registered a third run with c = 0.05 and nothing else changed, on 128 more starts that no run had seen.

**The third run missed as well, and it did not confirm the explanation.** It lost **11.4%**, against 10.7% for the best simple rule and 6.7% for the script. Its policy did keep its options open: it now gave the better camp a chance of 0.01 and its own 0.80 (medians). But 29% of its choices were still poor, and on the validation starts its last two checks lost 10.3%, against 9.8% in the second run. *Keeping its options open was not enough.*

**A teacher that tells the truth** (`mc1a_teacher.py`). At each of 2,512 decisions on 512 fresh starts we computed what every camp would have been worth, and fitted the second network to those values. On the validation starts the policy then lost 8.7% instead of 9.7%, and on the third book 12.9% instead of 11.1%.

| Run | What it changed | Lost on its own final starts | Best simple rule there | Script there | Training |
|---|---|---:|---:|---:|---:|
| First | | 20.1% | 9.6% | 5.3% | 10.0 min |
| Second | One small network for all camps | 12.5% | 9.9% | 7.6% | 10.0 min |
| Third | A larger bonus for open options | 11.4% | 10.7% | 6.7% | 10.0 min |

**Two statements that we take back.** They stood here until a review of the code (section 8).

- *"It had not learned its starts by heart."* We had tested it on starts that it had last played in the first half of the run. On the starts that it had played last, the second run is level with the script (0.1% ±3.0 behind). On starts that it never played it is 3.8% ±2.9 behind. The two other runs show the same direction. So a part of what is missing is memory of a few starts.
- *"Even a teacher with exact values does not help."* The program charged the taught network too much whenever it named a camp that does not come in time: all that the jungler had earned before that decision. By the reviewer's count its decisions lost about 22 gold and not 30, against 27.6 before the teaching. The test was also small. It cannot tell a limit of the network from too few examples.

**By group, the third run:**

| Lost against the best order | Like training | Other camps | Other deadlines | From their side |
|---|---:|---:|---:|---:|
| **Learner** | 9.0% | 8.0% | 9.4% | **19.0%** |
| The nearest camp that is there | 14.9% | 10.3% | 9.4% | 11.6% |
| Best pay per second, if it can be finished | 10.8% | 11.1% | 5.6% | 15.6% |
| The script of full games | 8.4% | 6.0% | 3.4% | 9.2% |

**What MC1a says.** The learner went from 87% lost, untrained, to the level of the best simple rule *on average*. With sets of camps that it had not met it did as well as on starts like its training, in both later runs. In the enemy's jungle, where no training start was, it lost twice as much as elsewhere and far more than "nearest". It did not reach the pass line of 5%. All three runs had the faults of section 8, so *how good this learner can become at this problem is open*. We ran no fourth training, because the minutes were needed for MC1b and MC2.

What does not depend on the learner: simple rules lose a tenth, the script of full games 5 to 8%, and a search over the orders finds the best one. Where nothing is left to luck, an advisor should search.

## 6. MC1b: a camp, a lane, the enemy's jungle, or home?

**The scene.** A scripted game stands between 5:00 and 11:00. Our jungler is at home, at its raptors, at its blue camp or behind a tower, with 35, 65 or 95% HP and sometimes gold to spend. Each of the 14 camps is there, comes back within 90 s, or stays away. In one lane a wave is on its way, to our tower or to theirs, and its laner is there or at home. All this is drawn at random, so easy and hard scenes come as they fall. *The learner's time is always 120 s.* Deadlines were varied in MC1a only.

**Why the jungler.** We built this problem for the mid laner first. A laner of level 6 to 8 dies at every camp of this map even with full HP, so "camp or lane" was no question for it. The missing abilities of our champions explain only a factor of 1.2 of that (`laner_share.py`, D-165). We did not tune the camps to rescue the question. We asked the champion that really has the choice.

**Where our wish and its interest part.** Farming a lane pays the jungler in every scene. It pays the *team* when nobody else would take the minions. With the laner there, the jungler takes its teammate's income, and XP is split between them. Nothing in the scene or in the pay says so.

**What the learner names.** One of 26 jobs: home, three lanes to farm or to push, fourteen camps, five enemies to hunt. The pay is the change of the team's lead in gold and XP. There is no word in it about lanes, camps, roles or teammates.

**What the fixed plans are worth**, on the 72 validation scenes, before any training:

| Plan | The team gains on the enemy | The jungler itself earns |
|---|---:|---:|
| The script of full games | **+150** | 1,673 |
| Own camps (its assigned role) | +83 | 1,616 |
| Home first, then own camps | +76 | 1,614 |
| Own and enemy camps, the soonest first | +31 | 1,476 |
| Camps for 60 s, then push the lane | +9 | 1,539 |
| Farm the lane for 40 s, then camps | +2 | 1,624 |
| Camps for 30 s, then farm the lane | −11 | 1,544 |
| Push the lane for 40 s, then camps | −91 | 1,606 |
| Home first, then farm the lane | −237 | 1,483 |
| Push the lane | −277 | 1,452 |
| Farm the lane | −279 | 1,476 |
| The enemy's camps | −432 | 1,260 |

Three things are in this table and its scenes.

- **No plan is best everywhere.** Each of the twelve is the best one in 1% to 17% of the scenes. Whoever could pick the right plan for every scene would gain **460 ±153** more than the script.
- **What pays the jungler best costs the team.** Choosing in every scene the plan with the most gold and XP for itself leaves the team 323 ±122 behind choosing for the team.
- **Simple rules are worse than the script.** Going to the nearest camp or wave gives −194, to the most valuable −244, and to the best pay per second −44.

**MC1b missed, twice.** The pass line was a value above the script's on the final scenes, with an interval that leaves out zero. The first runs had the faults of section 8. The run that counts is the third, with the repaired learner: 15 minutes, 21,376 episodes, 145,915 decisions. It ended **87 ±78 behind** the script, on 288 final scenes that no earlier run had touched.

| On the 288 final scenes | Ahead of the script | Itself earns | Deaths |
|---|---:|---:|---:|
| The script | 0 | 1,668 | 0.05 |
| Own camps (its assigned role) | −45 ±72 | 1,600 | 0.02 |
| **Learner, paid for the team** | **−87 ±78** | 1,538 | 0.04 |
| Home first, then own camps | −94 ±76 | 1,589 | 0.03 |
| Rule: best pay per second | −224 ±98 | 1,457 | 0.18 |
| Own and enemy camps, the soonest first | −246 ±93 | 1,457 | 0.46 |
| Rule: the nearest | −392 ±97 | 1,459 | 0.31 |
| Rule: the highest value | −436 ±94 | 1,302 | 0.25 |
| The best plan of each scene, tested | **+393 ±84** | | |

Of the three heuristics that the assignment names it beats two: "nearest" by 305 ±93 and "highest value" by 350 ±93. With the third, its assigned role, it is level (−42 ±69). It also beats "best pay per second" by 137 ±99. On scenes like training it is 5 behind the script, on combinations it had not met 91, and against the style it had not met 164. A policy that names jobs by lot is 487 ±83 behind the script, so the learner is **400 ±80 ahead of chance**.

**Over time** it was still improving at its last check, after 12 of 15 minutes. The script has +150 on these scenes.

| Minutes | 3 | 6 | 9 | 12 | 15 |
|---|---:|---:|---:|---:|---:|
| Decisions, about | 36,000 | 64,000 | 91,000 | 119,000 | 145,915 |
| Value on the validation scenes | −38 | +35 | +67 | +94 | not checked |

**The repair did not make it better.** On the same 288 scenes the network of the first run is 41 ±92 behind the script, and the repaired one is 46 ±93 behind that. The first one had trained for 20 minutes.

**Does it choose by circumstance?** We changed one thing at a time in 96 fresh scenes and looked at the first 60 s.

| What changed | What it does then |
|---|---|
| Own camps are there, or gone | Own camps 82% → 9%. Then scuttlers 50%, home 25%, hunting 14% |
| Own gone. Enemy camps are there, or gone | Enemy camps 3% or 0%. It hardly ever goes there. |
| The laner is there, or at home | No change |
| Whose wave is coming | No change |
| 35, 65 or 95% HP | Home 9%, 8% or 6%. No change to speak of |
| 1,400 gold to spend | No change |

It allocates by which camps are there, and by little else. For the first learner this was blindness. The repaired one can use its health, as the control of section 8 shows, and after 15 minutes it still does not.

**Is there anything to find in these circumstances?** We asked the plans' values, not the learner (`circumstances.py`). A linear model predicted each plan's lead over the script from what was drawn for a scene, and named the best plan for scenes that it had not seen. On 504 scenes its choices were 59 to 73 *behind* the script. The same scenes hold a gain of 449 ±61 for whoever plays every plan.

A test that finds nothing has to say what it would have found. So we planted an effect: a bonus for "farm the lane first" when the laner is at home. A rule worth 170 ±50 was found, with 131 ±57 of it. One worth 70 was not. *So a linear rule in the words "laner, wave, health, gold, camps" that is worth clearly more than about 150 gold would probably have been found. Smaller ones, and rules of another form, may exist.*

**What we had expected.** A pass at 30%: no. Home at least 10 points more often with 35% HP than with 95%: no, 3 points. Farming at least 10 points more when the laner is at home: no, 0 points. We had written that this would then be a result: these circumstances matter little to this pay. The planted effects support it for large effects only.

**Paid for itself** (first runs, faulty learner, both judged on 144 other scenes). The selfish learner took the lane when its camps were gone, 99% of the time, and the one paid for the team never did. It earned 125 ±39 more for itself. The team was no worse for it (10 ±120). Both missed: 128 ±113 and 119 ±112 behind the script.

**What MC1b says.** Playing every plan finds a gain of about 390 gold. Three learners, three rules of thumb and a linear model did not find it. Two explanations are open, and only the first helps a player: it lies in particulars of the moment that a better policy could see, or in things that nobody sees, such as hidden enemies and what the scripts will do next. Section 15 proposes the experiment that tells them apart.

## 7. MC2: the wave or the dragon, and when?

**The scene.** A scripted game stands between 7:00 and 14:00, and our mid laner is behind its tower, before it, far forward or at home. The dragon is there or comes in 20 to 90 s. Our jungler goes for it when it is due, from close by or from home, unless it is busy on the other side of the map. None, one, two or four enemies go for it too: from home, from close by, or from the pit itself. In the middle a wave is on its way to a tower. The mid laner has 35, 65 or 95% HP and sometimes gold to spend. Nobody tells it who goes. It sees its team, and enemies where its team sees them.

| Part of the assignment | Which scenes |
|---|---|
| MC2a, nobody contests the dragon | 30%: no enemy goes |
| MC2b, somebody contests it | 70%: one, two or four enemies go |
| MC2c, reasons to leave it | Mixed in: four enemies are at the pit already, our jungler is elsewhere, nobody contests so that help is of little use, ten enemy minions come to our tower, 35% HP |

**A first draft had no question in it.** It sent nobody to the dragon, and our mid laner stood there alone. It died in nine of ten visits, with full HP and with every enemy at home. In this map laners are weak against monsters (D-165). A study of that draft would have found "stay in your lane" and called it a result. The version above asks about *joining*, which is also the question a player asks after a game: my jungler started the dragon, should I have left my wave?

**What the learner names.** One of 16 jobs: home, three lanes to farm or to push, the raptors, the wolves, the dragon, the other pit, five enemies to hunt. What it does at the dragon is scripted, including whether it fights the enemies there. So MC2b can show *being there and when*. It cannot show how to fight.

**Mana was not varied.** The tools of the engine cannot set it, so it is what the scripted game left.

**What the plans and rules are worth**, on the 108 validation scenes, before any training. A dragon counts 1,298 gold.

| Plan or rule | Value | Gold and XP alone | Dragons ahead | Deaths |
|---|---:|---:|---:|---:|
| Rule: to the dragon when the way takes as long as it needs to appear, home first when hurt | **−232** | −184 | −0.04 | 0.18 |
| The same rule without the way home | −237 | −351 | +0.09 | 0.52 |
| The script | −283 | −96 | −0.14 | 0.09 |
| The first rule, and only when our jungler comes and at most two enemies are known there | −423 | −267 | −0.12 | 0.14 |
| Farm the middle, never the dragon | −427 | **−72** | −0.27 | 0.07 |
| Farm for 45 s, then the dragon | −469 | −313 | −0.12 | 0.43 |
| Farm for 20 s, then the dragon | −520 | −574 | +0.04 | 0.52 |
| Push the middle | −562 | −232 | −0.25 | 0.16 |
| Push for 45 s, then the dragon | −663 | −387 | −0.21 | 0.50 |
| To the dragon at once | −852 | −738 | −0.09 | 0.66 |
| Home, then the dragon | −863 | −923 | +0.05 | 0.32 |

*The values are below zero because two thirds of the scenes send enemies to the dragon and a quarter leave our jungler elsewhere. Six more plans are in the record.*

- **Pushing first shows no gain.** "Push for 45 s, then go" is worth less than "farm for 45 s, then go", and it gets no more dragons. In the study with four champions pushing first also loses clearly when the dragon comes in 60 s. When the dragon is already there it is open, and there pushing first may be right ([macro_results.md](macro_results.md) §5.1).
- **Going at once is one of the worst plans here,** together with going home and then to the dragon. Where nobody contests the dragon it is 814 ±655 behind farming, and that rests on 14 scenes. *On the final scenes it stands in the middle of the 14 plans, and where nobody contests it is 287 ±428 behind farming on 59 scenes, which is open.*
- **Going in time may pay when somebody comes.** With one or two enemies on their way, the rule is 329 ±481 ahead of farming. These scenes do not decide it.
- Whoever picks the best plan of each scene gains **435 ±258** over the script.

**Two repairs before the registration.** The first books had only 4 uncontested dragons in 72 scenes, because almost all held-out combinations had enemies in them. And scenes differed much more than repeats of one scene. So we drew the combinations that training never sees for each number of enemies, and took 288 final scenes with two displacements in place of 144 with four. We had seen values of the first validation book by then, and none of a final one.

**Registered** (`mc2.py`, commit 5fbff51): the learner passes if it is above "the best rule" on the final scenes with an interval that leaves out zero. The program took the rule that was best on the validation scenes. The words could also mean the one that is best on the final scenes. The result is a miss by both readings. We gave a pass a chance of 25%.

**The first run** had the faults of section 8. It ended at −279 on the validation scenes after 20 minutes, behind the rule's −232. The review arrived while it trained, so we did not judge it and kept the final book closed.

**The run that counts missed as well.** 15 minutes, 17,920 episodes, 187,163 decisions. On the 288 final scenes it is **29 ±176 ahead** of the rule that we had chosen on the validation scenes. That is level, and the line asked for more. Another rule that we had registered, and that looked poor on the validation scenes, did best here. The learner is **81 ±182 behind** it.

| On the 288 final scenes | Ahead of the rule | Gold and XP alone | Dragons ahead | Deaths |
|---|---:|---:|---:|---:|
| The rule, and only when our jungler comes and at most two enemies are known there | +110 ±116 | −253 | +0.01 | 0.17 |
| **Learner, a dragon at its price** | **+29 ±176** | −503 | **+0.14** | 0.22 |
| The rule: in time, home first when hurt | 0 | −382 | +0.02 | 0.20 |
| The script | −53 ±181 | −306 | −0.08 | 0.10 |
| Farm the middle | −64 ±164 | −184 | −0.18 | 0.10 |
| Farm for 45 s, then the dragon | −114 ±179 | −437 | −0.02 | 0.36 |
| Push the middle | −189 ±172 | −257 | −0.22 | 0.29 |
| Push for 45 s, then the dragon | −221 ±183 | −442 | −0.10 | 0.50 |
| To the dragon at once | −420 ±183 | −862 | +0.07 | 0.56 |
| The best plan of each scene, tested | **+489 ±194** | | | |

- It is clearly ahead of *always going at once* (449 ±186) and of chance (677 ±166). It is not separated from *never going* (93 ±184), the script (82 ±177) or either rule.
- **The two books disagree about it.** On the 108 validation scenes the finished network is 282 ±328 *behind* the same rule, and on all 396 scenes together 56 ±157 behind. The rule was chosen on the validation scenes, which favours it there. So "level" is all that can be said.
- It takes the most dragons of all. Against farming it gives up 319 gold and XP and gains 0.32 dragons, so it buys them at about 1,000 gold each. Its pay said 1,298.
- The network of the first run is 136 ±165 behind the rule here. The repaired one is 165 ±178 ahead of that network, so the repair is likely but not shown to help.

| Kind of scene | Number | Learner against the rule |
|---|---:|---:|
| Like its training | 96 | −27 |
| Combinations that it had not met, and a quieter enemy | 96 | −122 |
| Combinations that it had not met, and a more aggressive enemy | 96 | +236 |

*Scenes that it had not met did not cost it anything that we can see.* The intervals of these rows are about ±300.

**Over time** we see no steady progress after the sixth minute. The rule has −232 on these scenes.

| Minutes | 3 | 6 | 9 | 12 | 15 |
|---|---:|---:|---:|---:|---:|
| Decisions, about | 44,000 | 82,000 | 120,000 | 156,000 | 187,163 |
| Value on the validation scenes | −596 | −463 | −493 | −421 | −514 |

**Does it choose by circumstance?** We changed one thing at a time in 96 fresh scenes and looked at the share of the first 60 s that it spends on the dragon. After the review of this report we did it once more on 128 new scenes, with intervals, and beside it the *rule* (`closer.py probes`). The table shows this second time. The first had the same signs and similar sizes (`mc2_judged.json`).

*The share of a minute is not a pure choice.* When the dragon is taken early, there is nothing left to spend time on. Two things tell the choice apart from what merely happens:

- **The first choice.** It falls before anything has happened, so only what the learner sees can move it.
- **The rule beside it.** It knows the dragon's clock, its own health and its way, and nothing about enemies, the wave or our jungler. What its share does under those three is no choice.

| What changed | Learner, first choice is the dragon | Learner, share of 60 s | Rule, first choice | Rule, share of 60 s |
|---|---:|---:|---:|---:|
| The dragon comes in 90 s, and not at once | 25% → 4%, **−21 ±7** | −29 ±4 | −67 ±8 | −46 ±5 |
| Ten minions of ours come, and not ten of theirs | 2% → 16%, **+13 ±6** | +13 ±4 | 0 | −1 ±3 |
| 95% HP, and not 35% | 5% → 12%, **+7 ±5** | +14 ±5 | +31 ±8 | +3 ±7 |
| Four enemies come, and not none. The dragon is there. | 25% → 16%, **−9 ±6** | −13 ±5 | 0 | **−17 ±4** |
| The same, and the dragon comes in 40 s | 5% → 6%, +1 ±4 | −1 ±5 | 0 | −4 ±3 |
| Our jungler is busy, and not near | 17% → 15%, −2 ±3 | **−13 ±5** | 0 | −6 ±4 |
| It stands at home, and not forward in the lane. The dragon comes in 40 s. | 12% → 5%, −8 ±5 | +8 ±6 | +67 ±8 | +46 ±4 |
| 1,400 gold more to spend | 7% → 6%, −1 ±2 | −1 ±2 | 0 | 0 |

- **The clock, the wave and its health move its choice.** For the wave the rule moves in no column, so nothing but the choice can explain it. With 35% HP it also spends 27% of the minute at home, and 15% with 95%.
- **The number of enemies moves it a little,** when the dragon is there. Its team knows of 3.9 enemies near the pit when four come, and of 2.4 when none is sent. Most of the change of its share is no choice: the rule's share falls as much, because the dragon is dead after 37 s and not after 65 (means). For a dragon that comes in 40 s it does not react at all.
- **Our jungler: open.** Its share falls by twice as much as the rule's, and it leaves 16 ±7 s later, where the rule leaves 4 ±4 s later. But its first choice does not change, and the dragon is also dead sooner, after 34 s and not after 56. It may see that the jungler does not come, or only find the dragon gone.
- **It does not allow for its way.** From home it is 10,100 units to the dragon, which takes about 35 s, and from the lane 14 s. A player who knows that leaves home at once. The learner does so in 5% of the scenes, less often than from the lane, and leaves 7 ±5 s sooner on average where the way alone asks for 21.
- The gold in its purse does nothing.

Nobody told it any of this. The pay names gold, XP and dragons. *It is one network from one seed.* Another seed may have learned another part. *An earlier version of this report read all of it from the shares and called the enemies and the jungler choices as well.*

**What we had expected.**

| | Expected | Came |
|---|---|---|
| 1 | A pass at 25% | No |
| 2 | 10 points more for the dragon when our jungler is near than when it is busy, and when one or two enemies come than when four do | Jungler: yes, 17 points, and 13 ±5 on the new scenes. Enemies: yes in the first probes, 13 and 17 points. On the new scenes 5 and 11. *These are shares, so a part of each is no choice, see above.* |
| 3 | It leaves later when the dragon comes later, and spends less than a quarter of the first minute on it at 90 s | Yes: 22 ±7 s later, and 13 to 14% |
| 4 | Without the dragon's price it goes there less | Not run, for lack of minutes |
| 5 | Home 10 points more often with 35% HP than with 95% | Yes: 12 points, and 12 ±3 on the new scenes |

**The parts of the assignment,** by kind of scene. *These groups were cut after the run, the intervals are wide, and few of the differences are certain.* In 75 scenes no enemy goes. In 16 of those our jungler is busy as well, and they are counted in that row.

| Scenes | Number | Learner against the rule | against never going | Always going against never going |
|---|---:|---:|---:|---:|
| MC2a: nobody contests | 59 | +99 ±295 | −86 ±352 | −287 ±428 |
| MC2b: somebody contests, our jungler comes | 155 | +8 ±269 | +100 ±273 | −488 ±254 |
| MC2c: four enemies stand at the pit | 22 | −247 ±733 | +57 ±703 | −964 ±546 |
| MC2c: our jungler is busy | 74 | +17 ±314 | +221 ±328 | −136 ±383 |
| MC2c: ten enemy minions come | 82 | +147 ±335 | +206 ±344 | −387 ±391 |
| MC2c: 35% HP | 91 | +200 ±304 | **+527 ±318** | −85 ±341 |
| The dragon comes in 60 or 90 s | 90 | −40 ±305 | +174 ±354 | −592 ±356 |
| The dragon is there | 48 | +47 ±392 | +246 ±410 | +251 ±427 |

*Going at once, always,* is 356 ±190 behind never going over all scenes. Of the eight rows, three exclude zero: somebody contests, four stand at the pit, and the dragon comes late. In the other five it is open. *Never going* is worse than the learner with 35% HP, where going home first is part of what is better, and it is level elsewhere. The one kind in which going at once looks right is a dragon that is already there. That agrees with the usual advice, and it is not certain.

**Do these circumstances name the best plan?** The linear model of section 6 was between 13 and 34 *behind* the script here, on 396 scenes. It is less sharp than in MC1b: a planted rule had to be worth about 260 before it was found. Playing every plan gains 513 ±149.

**What MC2 says.**

1. *A part of conditional timing was learned.* From gold, XP and a price for the dragon, one learner came to leave its lane by the clock, by the wave, by its health and, a little, by the enemies it sees. That is strategic timing. How to farm, push and fight at the dragon was scripted, so the run says nothing about those.
2. *Some of what a player would look at is missing.* It does not allow for the length of its way, and nothing shows that it watches our jungler.
3. *It was not better than a few lines of rule.* Whoever knows "leave in time, and go home first when hurt" has as much.
4. *Pushing before the dragon showed no advantage* (−106 ±152 against farming first). We did not look for a rule change that would make it pay.
5. *Joining always and joining never are both beaten by choosing.* On the final scenes going at once is 356 ±190 behind farming. Going in time is 267 ±158 ahead of going at once, and going home first when hurt adds 153 ±140. "Farm", "script" and this rule lie within 64 gold of each other. The rule that joins only when our jungler comes and at most two enemies are known there is 174 ±153 ahead of farming. *It is the best of three rules on these scenes, so this number is a little too high.*

## 8. Faults in the learner, found late

All of MC1a and MC1b had missed, two explanations had failed, and MC2 was training. We then gave the code to a reader who had not written it and asked what in it could make a result wrong. The judging was right. The training was not. The numbers in the table are the reviewer's, and we checked the code behind each fault.

| Fault | What it did | Where |
|---|---|---|
| Each round brought one new start, and each start was played in 64 rounds in a row and never again | Only 282 to 876 of the 1,536 to 2,048 starts were ever used. The policy leaned towards the latest ones. | All six runs |
| A round lasted 24 looks and an episode 36 | In every second episode the 60 s after the last decision were not paid, although section 4 promised it. A decision that was cut in the middle looked 50 to 70 gold too poor. | MC1b and MC2. In MC1a only the cut. |
| A camp that is gone was "25 minutes away", in an input whose other numbers are near one | It drowned everything else. 92% of the units in MC1b's first layer stood at their limit. The step from 35% to 95% HP moved the policy by 0.003. | MC1b, probably MC1a |

**A positive control** (`control.py`). A learner that ignores something either does not need it or cannot use it. To tell the two apart, we showed the learner real scenes and paid it by a rule that we made up: going home pays when it has less than half of its HP, and costs otherwise. Luck was added to each pay. The number of decisions was 280,000, that of a run of 20 minutes. MC1b's run that counts had 145,915, so the control says what the learner *can* see and not what it has learned after 15 minutes.

| Share of the possible gain that it found, on scenes that were kept out | MC1b's scenes, before | after the repair | MC2's scenes, before | after |
|---|---:|---:|---:|---:|
| An effect of 0.3 spreads of luck | **0%** | 77% | 86% | 91% |
| An effect of a whole spread | **0%** | 93% | 92% | 97% |

*"Before" and "after" differ only in how the inputs are scaled. The other two faults have no part in this test.*

In MC1b's scenes the old learner could not have found *any* choice by its health. We had reported that "it ignored its health" as something about the game.

**The repair.** Every round plays 64 whole episodes. Every start is used once before any comes again. A camp that comes later than 3 minutes counts as 3 minutes, and every input is brought to a spread of one. Three tests hold this down. The values of the plans and rules were not touched. Four of them, played again, are equal to the record in every number.

**What it cost.** 50 of the first 83 minutes went into learners for MC1b and MC2 with these faults. A control of a few minutes before the first run would have shown the worst of them. It is now the first step of every learning experiment here (D-170).

## 9. What the pay and the prices change

**The price of a dragon and of XP** (`sensitivity.py`). The final games of MC2 were counted again. Nothing was played or trained.

| An XP counts | A dragon counts | Best single plan | Another plan is best in | The learner is ahead of the rule by |
|---:|---:|---|---:|---:|
| **0.42** | **1,298** (ours) | the script | | +29 ±176 |
| 0.42 | 0 | farm | 27% of the scenes | −120 ±130 |
| 0.42 | 480 | farm | 17% | −65 ±139 |
| 0.42 | 1,875 | the script | 6% | +95 ±211 |
| 0.42 | 2,553 (what the wins say) | farm 45 s, then the dragon | 9% | +173 ±257 |
| 1.0 | 1,298 | farm | 18% | −37 ±232 |
| 1.5 | 0 | farm | 46% | −242 ±260 |

- **A score without the dragon's lasting value answers "farm".** Whoever follows our price while the truth is zero gives up 224 gold a scene, and 77 when the truth is what the wins say.
- **The price of XP matters as much.** In MC1b the script stays the best plan at every price of XP, and the best plan of a scene changes in 19 to 30% of them.
- *The learner was trained at one price.* A learner that is trained at another one would behave otherwise, and this table cannot show that.

**Who plays on.** A value belongs to the scripts that play the three minutes after the learner's two. We played five plans of MC2's validation scenes again with the same first two minutes, and then let another style lead both teams (`closer.py play_on`).

| Ahead of farming the middle | Reactive against the scene's enemy, as everywhere here | Quiet | Aggressive |
|---|---:|---:|---:|
| The script | +144 ±249 | +45 ±231 | 0 ±252 |
| Farm for 45 s, then the dragon | −42 ±230 | −19 ±248 | −145 ±263 |
| Push for 45 s, then the dragon | −236 ±251 | −202 ±236 | −299 ±287 |
| To the dragon at once | −425 ±274 | −461 ±286 | −420 ±273 |
| *The value of farming itself* | −427 | −254 | +37 |

*We saw no change in the comparison of plans, and could only have seen a large one.* No difference moved by more than its interval, but those intervals are about ±200, as large as most of the leads. Going at once is behind farming under all three. The value itself did move, by up to 460. *For a single scene who plays on matters.* The leads of a plan under two styles have a correlation of 0.6 on average, although their first two minutes are the same. A learned player in place of a script was not tried (section 15).

**The horizon.** After the learner's own two minutes it is 163 ±31 behind the script in MC1b, and in the three minutes after that it wins back 76 ±74. In MC2 the picture is the same against the rule, in gold and XP: 189 ±87 behind, then 69 ±117 won back. A judge who looks two minutes ahead would have called both learners clearly worse. In 70 to 75% of the scenes another plan looks best after two minutes than after five. A good part of that is luck, because the best of 12 to 14 noisy values changes easily.

**For itself or for the team.** The plan that pays the jungler best costs the team 271 ±68 in MC1b, and the one that pays the mid laner best costs it 502 ±163 in MC2, against choosing for the team. The one learner that was paid for itself took its teammate's lane (section 6).

**Did a learner cheat its pay?** We looked at what the pay could tempt it to: dying for a small gain, waiting at home, taking a teammate's income, and trading champions for dragons. Paid for the team, MC1b's learner dies as seldom as the script (0.04 and 0.05 times a scene, the three rules of thumb 0.18 to 0.31), and MC2's as often as the rule (0.22 and 0.20). They spend 6 to 27% of the first minute at home, and the jungler leaves its teammates' lanes alone. We found no trick. *This is a look at a few numbers and eight replays, and no proof.* What each kind of reward would pay for a trick is computed in [rewards.md](rewards.md) §8.

**Winning was not measured here.** 288 scenes of five minutes say who gains, and not who wins. An earlier study of the same map found that 1,200 gold and XP more did not visibly win more games ([macro_results.md](macro_results.md)).

## 10. What is learned, what is scripted, and is a hierarchy justified?

### 10.1 What OpenAI Five did, and what we took from it

Every statement was checked against the text of the paper (arXiv:1912.06680). The full table is in [learning_architecture.md](learning_architecture.md) §2.

- **They scripted too.** Buying items, learning abilities, the reserve of items and the courier stayed scripts to the end. We script the same kind of thing: builds, ranks of the ability, the way around walls.
- **They did not use a hierarchy.** One policy gave an order every fourth frame, with 770 PFlop/s-days of training. We had two hours on one desktop. That is why our learner names jobs.
- **Two aids are often cited as if they had been shown to help.** Pay for staying in an assigned lane "provided little benefit" in their own test. The random HP of Roshan has no test of its own in the paper. We use neither.
- **We took three things:** varied starts, a pay by differences against the enemy, and more than one opponent.

### 10.2 Who decides what, in short

| Class | Decisions |
|---|---|
| **A. Scripted for good** | Which items and in which order, ranks of the ability, walking around walls |
| **B. Scripted for now** | Last hits, the Orb, trading, fighting or stepping back, Smite, wards, how a camp or a wave is cleared, the nine others |
| **C. Must be learned** | When to go home, the next camp, wave or lane, when to leave for an objective, whether to wait for others. *Later:* roaming, answering a roam, invading |
| **D. To be compared** | Orders or jobs, how long a job lasts, what the list contains, a learned hand under a job |

### 10.3 Are jobs justified, and is a hierarchy?

**Jobs are good enough to learn with.** In 15 minutes the learner with jobs came 400 ±80 (MC1b) and 677 ±166 (MC2) ahead of chance, and in MC2 to a choice that moves with the clock, the wave, its health and a little with the enemies. A learner decides 7 to 10 times in two minutes. With an order every 8 ticks it would be 450 times.

**That they are better than orders is not shown.** It needs the same problem with orders. The program is written (`mc1a.py --orders`) and was not run, because the review cost us the minutes. The case for jobs rests on the argument of [learning_architecture.md](learning_architecture.md) §4 and not on a measurement.

**A hierarchy: no, not on this evidence.** In a hierarchy a manager names goals and a learned worker carries them out. We saw no failure that a better hand would clearly have cured, and we did not test for one. What we saw fail was choosing. A learned hand adds a second learner that changes while the first one learns. We would build one only after the test of [learning_architecture.md](learning_architecture.md) §7: a macro value that changes its sign when another hand does the same job.

**What the jobs already know.** A policy that chooses when to push shows timing. It does not show that it found out how pushing is done. In MC2 the learner showed a part of *when to leave, join, stay and go home*. Farming, pushing, clearing, fighting at the dragon and walking home were scripted, and so was every other champion.

## 11. What was corrected in the simulator

Mechanics version 3 of the full map, before any training. The single lane and its digests are unchanged.

| Correction | Source or reason | Decision |
|---|---|---|
| **The first clear.** The pet hits every monster that fights the jungler, Smite's second charge comes at 0:48, and one number, the jungler's damage to monsters, went from 2.2 to 2.0. Our fastest clear takes 173.9 s, where a tracker has 177 s as the median of Master and above. | Client files of 16.24 for HP, attack, gold and times of all six camps. Published times at which six champions finish each camp. *One number was fitted to these times, so they are no independent test of it.* | D-159 |
| **Gold keeps a use.** 28 more items and ten builds as data, bought by a script. A champion ends a scripted game with 440 to 1,840 gold unspent, where it was 4,460 to 10,080. | Prices and attributes from the client's data. Effects beyond attributes are left out. | D-160 |
| **Four small faults,** such as gold for a shared kill that always went to the lower seat | A scene for each | D-161 |
| **Four styles of script** as partners and opponents | OpenAI Five trained against a pool. None of ours is the best. | D-162 |
| **A job never waits for teammates** | A learner that named it would have seemed to group | D-163 |

**Was the first clear really wrong?** Our fastest full clear took 183 s before. The owner expected about 170 s for an efficient one, and a tracker says 171 to 173 s for four fast champions of Master and above and 177 s for all of them. A gap of 6 to 12 s hardly touches MC1 and MC2, whose scenes begin after 5:00. What mattered were two rules behind it that disagreed with their sources, because they change what every camp costs. We corrected them without looking at the clock. With the corrected rules and the old number the clear takes 167 s, *faster* than any of those four. Only then did we fit the one number without a source, to the times of all six camps and not to the owner's estimate. That made our jungler slower again, 174 s.

**The four faults of the old script that the assignment names,** and what the reactive style does about them:

| Fault | What reactive does | How sure |
|---|---|---|
| It ignores harassment while it takes an objective | At least two turn on enemies who are too few, and one alone leaves when four come | A test holds both. The old style keeps hitting the dragon in the same scenes. |
| It does not defend an invaded jungle | The jungler and the nearest laner go after the invader | A test holds it |
| It does not answer a fight near by | It joins a serious one | In the code. In whole games it has twice the kills of the old style, 17 against 8. |
| It does not use a lead | It gathers and goes for objectives sooner when it is ahead | **No effect shown.** Against itself it needs 52 minutes and leaves 9 of 32 games unfinished after an hour. The old style needs 44 and leaves 2. |

*Reactive is not stronger.* It is even with the old style (48% ±17 of 32 games), and the quiet style, which only farms, beats it in 73% ±15. The old style is unchanged and still the default.

**The new digests were checked by an agent that had not made the changes.** It put a switch on each of them. With all off, 72 of 72 scripted games were equal to the old engine. Each alone changed games only from the first tick at which it can act (D-164). That check also found a cause that we had not listed, and two mistakes.

**What we left as it is.** Laners die at jungle camps. That follows from the reference's own numbers, and we asked the jungler in MC1b in place of tuning it (D-165).

## 12. Replays to watch

`v2/studies/rift_learning/show.py` makes eight, and `v2/studies/rift_map/make_replays.py` seven of the map itself. Then `cd v2/viewer && npm run dev`, and open `/rift.html`.

**No scene was picked by eye.** For each of MC1b and MC2 all 288 final scenes were ranked by how far the learner is ahead. We show the one nine tenths of the way up and the one a tenth of the way up, each once as the learner played it and once as the script or the rule did.

| Scene | What to look for |
|---|---|
| MC1b, a good one (+751) | The learner clears its two camps at the bottom of its jungle, takes a scuttler, goes home, and takes the other scuttler. |
| MC1b, a bad one (−892) | It goes home first, spends 35 s on a scuttler, hunts an enemy, goes home again, and only then turns to its camps. |
| MC2, a good one (+2,012) | It stays in the lanes while the rule has already left, comes to the dragon 20 s later, and pushes the top lane afterwards. |
| MC2, a bad one (−1,624) | With 35% HP it farms and pushes for 30 s, goes home, and leaves for the dragon at 50 s. The rule went home at once and left at 25 s. |

The choices of all ten seats are on record (`results/shown.json`), so the replays can be made again without the trained networks. Each recorded game ends with the same numbers as the learner's own.

## 13. What it cost

| Training | Minutes | Episodes | Decisions |
|---|---:|---:|---:|
| MC1a, three runs | 30.0 | 151,566 | 819,948 |
| MC1a, why it missed (copying a rule, exact values) | 2.5 | | 2,512 |
| MC1b, two runs with the faulty learner | 30.0 | 41,408 | 273,656 |
| MC2, one run with the faulty learner | 20.0 | 26,368 | 305,530 |
| The positive control | 6.3 | made-up pay | 2.2 million |
| **MC1b, the run that counts** | 15.0 | 21,376 | 145,915 |
| **MC2, the run that counts** | 15.0 | 17,920 | 187,163 |
| Four smoke tests | 1.0 | 194 | 2,425 |
| **Together, of 120** | **119.9** | | |

- One seed for each run, no run above 20 minutes, six threads for the games and three for the networks on the development PC. A program kept the ledger and refused what did not fit.
- The learners played 9,688 hours of game time.
- **Not training, and not counted there:** the plans' values, about 25 minutes, the scripted games for the price of a dragon, and what was measured after the review (`closer.py`, about 15 minutes, because the probes were played three times). The automatic tests also call the trainers for a few seconds each.
- *The control was planned with about 2 minutes for both parts and took 6.3.* We had guessed the time of an update and not measured it. Each part had a limit of 3 minutes, and one of them ran 3.5, because the ledger checks the limit before a run and not inside this one. With the four minutes the learner with orders could have had a short run.
- **What we would do again in another order:** control first, review of the learner second, training third.

## 14. What this means for the post-game advisor

1. **Branching is the core.** The advisor should take a moment of a finished game, play the alternatives from it, and compare. It found 393 to 543 gold more than the best fixed plan in two different problems. Nothing that named an answer without playing came close. *These numbers include what nobody could have known, see point 5.*
2. **A learned policy is a player and not a judge.** Its place is to play on after an alternative, as a more natural partner than a script. For that, "level with a good rule, and depending on the situation" may be enough. MC2's learner would be a first candidate.
3. **The advisor has to show its uncertainty.** When one MC2 scene is played again with the champions a few steps away, a value moves by about 1,000 gold (root mean square), and the difference of two plans by 1,400. So a gain of 500 in one moment needs about 30 repeats before it is an advice. In MC1b, where no dragon is at stake, the difference moves by 470, and four repeats are enough for the same gain.
4. **It has to say what it counts.** A dragon at 0 or at 2,553 gives other advice. The price, or better the chance to win, belongs on the page beside the advice.
5. **It knows more than the player did.** Playing on uses what nobody could see. An honest advisor separates "this would have been better" from "you could have known it". We have not measured how large the second part is, and it is the most important open question for the product.
6. **Real games are still far away.** The states came from our scripts, the champions share one kit, and no value was checked against real play.

## 15. The experiments we propose next

None is started. The order is ours, and the owner decides. Each would begin with a positive control (D-170).

| | Experiment | What it would settle | Learner | Training |
|---|---|---|---|---:|
| 1 | **How much of a gain could the player have known?** Play every plan from states that look the same to the team and differ in what is hidden. | Point 5 above. Needed for any advice. | None | 0 |
| 2 | **A policy as the one who plays on.** Value MC2's plans once more with the learner in the middle lane after the two minutes, in place of the script. | Do values depend on who plays on? | MC2's, as it is | 0 |
| 3 | **Jobs against orders** on MC1a, and MC1a with the repaired learner | What jobs give away (section 10) | Ready | 25 min |
| 4 | **MC3, roaming:** the mid laner may leave for a side lane that is under attack | A choice between two places whose worth depends on others | One seat | 30 min, two seeds |
| 5 | **Invading, and answering an invasion:** the jungler finds the enemy's jungler near, far away or unseen, and a camp of theirs or its own at stake. Reactive defends, quiet does not, so both opponents exist. | Does the learner use what its team *last saw* of the other jungler? In MC1b it hardly ever went there. | One seat | 30 min, two seeds |
| 6 | **Jungle and lane together:** jungler and mid laner learn at once | Do two learners share a dragon and a wave? The first step to MC5. | Two seats, one network, team spirit 1 | 45 min |
| 7 | **Coordinated play of a whole team** | Do five learners group for an objective without being told? | Five seats | Not before 1, 2 and 6 |

We would run 1 and 2 first. They cost no training and decide whether the numbers of 3 to 7 can be used for advice.

## 16. Limits, and what the owner has to decide

**Limits.**

- **One seed for each run.** Another seed could end above or below. The intervals cover scenes and not seeds.
- **MC1b's learner was still improving at its last check,** after 12 of 15 minutes. MC2's was not, on five checks that are noisy. "This learner in 15 minutes" is what was measured.
- **Scripts all around.** A value holds for these nine scripts. Against the enemy that it had not met, MC1b's learner was 164 behind the script, and MC2's was 236 ±339 ahead of the rule.
- **The best plan is the best of 12 to 14 that we wrote.** The true best is higher.
- **MC2 sends the others by a fixed rule.** They do not react to what the learner does, and it cannot call them.
- **Fights are scripted, and mana was not varied.** MC2b shows being there, and not fighting well.
- **Five minutes, gold, XP and a price.** Not a win.
- **Groups of scenes were cut after the run,** and the second probes, the comparison with chance and the look at who plays on were made after it. Read them as description.

**Decisions for the owner.**

| | Question | Our proposal |
|---|---|---|
| O-88 | What is a dragon worth? | Keep 1,298 and show 0 to 2,553 beside it. A better number needs several thousand scripted games, about two hours without training. |
| O-89 | What comes first after this? | Experiments 1 and 2 of section 15, before MC3 |
| O-90 | Is another training budget granted, and for what? | 25 minutes for experiment 3 when 1 and 2 are done. Nothing before. |
| O-81, O-85, O-87 | One kit for ten, a delay of the observation, laners at camps | Unchanged. Nothing in MC1 or MC2 forces them. |

## 17. The repository

Everything is on the branch `v2/mc1-mc2`, which begins at the milestone `full-map` and holds all of `main`. It is pushed and **not merged**.

| Compared with `main` | Files | Lines added | Lines removed |
|---|---:|---:|---:|
| Study programs | 24 | 3,370 | 0 |
| Records of the studies (JSON) | 38 | 3,480 | 460 |
| Engine, bindings and package | 28 | 1,520 | 200 |
| Documents | 13 | 1,180 | 85 |
| Data: items, builds, sources | 1 | 660 | 5 |
| Tests | 8 | 610 | 5 |
| Other | 7 | 50 | 10 |
| **Together** | **119** | **about 10,870** | **about 770** |

The new files weigh 550 KB. Networks, start books and the values of single branches stay in `runs/`, which git ignores, about 1 MB for each problem.

**Commits.** 21, one for each step, and each registration is a commit before its run. The first is mechanics version 3, the last two are the corrections after two checks of this report.

**Continuous integration.** Builds and tests run on Linux with GCC and Clang and on Windows, with the sanitizers. Three pushes were red on the first day: a cast that only GCC refuses, and twice the viewer, which did not know the longer champion record. Every push since then is green.

**What could be removed after the review.** `mc1a_why.py`, `mc1a_choices.py` and `mc1a_teacher.py` answer one question each and will not be needed again. They can only be run with the networks of commit 0817bee.
