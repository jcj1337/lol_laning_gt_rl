# MC1 and MC2: allocation and objectives, with learners

Status: in progress, 2026-12-29. This page is the report of the assignment of that day. Sections 5 to 7 were registered before their runs, and the commit history shows it.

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

Two things follow. A value belongs to the scripts that play on: with other partners it would be another number. And it contains luck, because nine others fight as well. So every scene is played two to four times with the champion a few steps displaced, and every comparison is made on the same starts.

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

We use **1,298 gold for a dragon**. It is `assumed`. Some of its prices are those of the reference game's basic items from general knowledge, and it does not see that a bonus grows with the game. It lies inside the interval that the wins gave, near its lower end. Section 8 shows what other prices would change.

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

**The second run missed too, and by less.** Same pay, seed, time and pass line, only the new network, and 128 final starts that no run had seen. It lost **12.5%**: 10.8% on starts like training, 10.7% with other camps, 12.8% with other deadlines and 15.6% from the enemy's side. The simple rules lost between 9.9% and 12.1% there, and the script 7.6%. It improved for four and a half minutes and then stood still.

**A first explanation, and its test.** It was behind the script by 2.9% on starts that it had trained on and by 4.2% on fresh ones of the same kind. So it had not learned its starts by heart. One jungler alone meets no luck, which means that every choice can be played again with another camp named, and the difference is exact. We did this for all 313 decisions on 64 fresh starts (`mc1a_choices.py`). In 28% of them another camp was worth more than 15 gold more, and there the policy gave the better camp a chance of **0.0001** and its own 0.99. It had become certain too early.

PPO adds a small bonus to the pay for keeping options open. The odds between two jobs end at about exp(g / c), where g is their difference in spreads of the advantage and c the bonus. At our c = 0.01 a third of a spread gives 10¹⁴ to 1. So we registered a third run with c = 0.05 and nothing else changed, on 128 more starts that no run had seen.

**The third run missed as well, and it did not confirm the explanation.** It lost **11.4%**, against 10.7% for the best simple rule and 6.7% for the script. Its policy did keep its options open: it now gave the better camp a chance of 0.01 and its own 0.80. But 29% of its choices were still poor, and on the validation starts its last two checks lost 10.3%, against 9.8% in the second run. *Early certainty was a symptom and not the limit.*

**A teacher that tells the truth did not help either** (`mc1a_teacher.py`). At each of 2,512 decisions on 512 fresh starts we computed what every camp would have been worth, and fitted the second network to those values. That is one step of improvement with a perfect signal. A decision on starts that were kept out lost 27.6 gold before and 30.2 after. On the validation starts the policy lost 8.7% instead of 9.7%, and on the third book 12.9% instead of 11.1%. So more exact pay would not have closed the gap at this size.

| Run | What it changed | Lost on its own final starts | Best simple rule there | Script there | Training |
|---|---|---:|---:|---:|---:|
| First | | 20.1% | 9.6% | 5.3% | 10.0 min |
| Second | One small network for all camps | 12.5% | 9.9% | 7.6% | 10.0 min |
| Third | A larger bonus for open options | 11.4% | 10.7% | 6.7% | 10.0 min |

**What MC1a says.** The learner went from 86% lost to about as good as the best simple rule, also with camps and deadlines that it had not met. It did not reach the pass line of 5%, and it is not better than any simple rule. What is left needs exact arithmetic: whether a camp two walks away still fits into the deadline. A search over orders does that, and a network of this size did not learn it in ten minutes. We ran no fourth training. For an advisor this points to *searching and playing branches*, with a policy as the player that goes on afterwards.

## 6. MC1b: a camp, a lane, the enemy's jungle, or home?

**The scene.** A scripted game stands between 5:00 and 11:00. Our jungler is at home, at its raptors, at its blue camp or behind a tower, with 35, 65 or 95% HP and sometimes gold to spend. Each of the 14 camps is there, comes back within 90 s, or stays away. In one lane a wave is on its way, to our tower or to theirs, and its laner is there or at home. All this is drawn at random, so easy and hard scenes come as they fall.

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

**MC1b missed.** The pass line was a value above the script's on the 144 final scenes, with an interval that leaves out zero. The learner paid for the team ended **128 ±113 behind** the script. It had 20 minutes, 27,456 episodes and 178,000 decisions. On the validation scenes it had looked better, 77 ahead at its last check.

| On the 144 final scenes | Ahead of the script | Itself earns | Deaths |
|---|---:|---:|---:|
| The script | 0 | 1,663 | 0.06 |
| Home first, then own camps | −28 ±110 | 1,654 | 0.04 |
| Own camps (its assigned role) | −41 ±105 | 1,628 | 0.01 |
| **Learner, paid for itself** | −119 ±112 | 1,609 | 0.07 |
| **Learner, paid for the team** | **−128 ±113** | 1,484 | 0.13 |
| Rule: best pay per second | −195 ±127 | 1,456 | 0.20 |
| Own and enemy camps, the soonest first | −226 ±132 | 1,476 | 0.48 |
| Rule: the highest value | −343 ±132 | 1,321 | 0.20 |
| Rule: the nearest | −388 ±136 | 1,467 | 0.32 |
| The best plan of each scene, tested | **+555 ±108** | | |

It is ahead of the rules "nearest" (259 ±127) and "highest value" (215 ±138). It is not separated from "best pay per second" or from its role's plan. On scenes like training it is 23 behind the script, on combinations it had not met 262 behind, and against the style it had not met 100 behind.

**Does it choose by circumstance?** We changed one thing at a time in 96 fresh scenes and looked at the first 60 s.

| What changed | Paid for the team | Paid for itself |
|---|---|---|
| Own camps are there, or gone | Own camps 92% → 0%. Then scuttlers 71%, home 18% | Own camps 98% → 0%. Then it pushes and farms the lane, 99% |
| Own gone. Enemy camps are there, or gone | Enemy camps 77% → 0% | Farms the lane 95%, or 34% |
| The laner is there, or at home | No change | No change |
| Whose wave is coming | No change | No change |
| 35, 65 or 95% HP | No change | No change |
| 1,400 gold to spend | No change | No change |

So it allocates by which camps are there, and by nothing else. **The pay changed what it does in the way we expected of a selfish jungler:** paid for itself it takes the lane when its camps are gone, paid for the team it never does. It then earns 125 ±39 more for itself than the other learner. The team is no worse for it here (10 ±120).

**What we had expected, and what came.** A pass at 50%: no. More farming when the laner is at home, by 10 points: no, the laner made no difference. Own camps when they are there: yes. Paid for itself, 100 more for itself: yes, and 100 less for the team: no. Half of its lead kept against a new style: there was no lead.

**Why it ignored the laner, the wave and its health.** We asked the plans' values on record, not the learner (`circumstances.py`). A linear model predicted each plan's lead over the script from the circumstances of a scene, and named the best one for scenes that it had not seen. Its choices were 61 to 91 *behind* the script, on 216 scenes. The same scenes hold a gain of 524 ±88 for whoever plays every plan. With the laner at home, "farm the lane first, then camps" was as good as the script and not better. So these circumstances say little about what is best here. The gain is in the particulars of a moment: who stands where, and what the others are about to do.

This is the main result of MC1b, and it is not one about learning. **A moment has to be played to be judged. A rule of thumb in the words "laner, wave, health, gold" did not find the better alternative, and neither did a learner.** A larger model, more scenes or a longer training might find some of it. We did not extend the run, because this result says that there is little to find in what the scenes varied.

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
| Rule: to the dragon when the way takes as long as it needs to appear, home first when hurt | **−232** | | | |
| The same rule without the way home | −237 | | | |
| The script | −283 | −96 | −0.14 | 0.09 |
| Farm the middle, never the dragon | −427 | **−72** | −0.27 | 0.07 |
| Farm for 45 s, then the dragon | −469 | −313 | −0.12 | 0.43 |
| Farm for 20 s, then the dragon | −520 | −574 | +0.04 | 0.52 |
| Push the middle | −562 | −232 | −0.25 | 0.16 |
| Push for 45 s, then the dragon | −663 | −387 | −0.21 | 0.50 |
| To the dragon at once | −852 | −738 | −0.09 | 0.66 |
| Home, then the dragon | −863 | −923 | +0.05 | 0.32 |

*The values are below zero because two thirds of the scenes send enemies to the dragon and a quarter leave our jungler elsewhere. Six more plans are in the record.*

- **Pushing first does not pay here.** "Push for 45 s, then go" is worth less than "farm for 45 s, then go", and the dragon plans that push get no more dragons. The usual advice to push before an objective fails in these scenes. An earlier study with four champions gave the same picture ([macro_results.md](macro_results.md) §3).
- **Going too early is the most expensive mistake.** Where nobody contests the dragon, going at once is 814 ±655 behind farming.
- **Going in time pays when somebody comes.** With one or two enemies on their way, the rule is 329 ±481 ahead of farming, so the direction is not certain on these scenes.
- Whoever picks the best plan of each scene gains **435 ±258** over the script.

**Two repairs before the registration.** The first books had only 4 uncontested dragons in 72 scenes, because almost all held-out combinations had enemies in them. And scenes differed much more than repeats of one scene. So we drew the combinations that training never sees for each number of enemies, and took 288 final scenes with two displacements in place of 144 with four. We had seen values of the first validation book by then, and none of a final one.

**Registered** (`mc2.py`, commit 5fbff51): the learner passes if it is above the best rule on the final scenes with an interval that leaves out zero. We gave that a chance of 25%.

