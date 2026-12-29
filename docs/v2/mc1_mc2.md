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

Two things follow. A value belongs to the scripts that play on: with other partners it would be another number. And it contains luck, because nine others fight as well. So every scene is played three or four times with the champion a few steps displaced, and every comparison is made on the same starts.

*The best plan of a scene is not known exactly.* Whoever takes the plan with the highest measured value takes its luck too. We pick a scene's plan on all displacements but one and read its value on that one. This number is a little too low, and the plain highest mean is too high.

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

**Why it stood still** (`mc1a_choices.py`). It was behind the script by 2.9% on starts that it had trained on and by 4.2% on fresh ones of the same kind. So it had not learned its starts by heart. One jungler alone meets no luck, which means that every choice can be played again with another camp named, and the difference is exact. We did this for all 311 decisions on 64 fresh starts:

- In 28% of the decisions another camp was worth more than 15 gold more.
- There the policy gave the better camp a chance of **0.0001**, and its own 0.99.

It had become certain too early and no longer tried anything else. PPO adds a small bonus to the pay for keeping options open, and ours was too small. The odds between two jobs end at about exp(g / c), where g is their difference in spreads of the advantage and c the bonus. With c = 0.01 a third of a spread gives 10¹⁴ to 1. With 0.05 it gives 800 to 1. *This matters beyond MC1a:* in a problem with luck a policy can become just as certain of a mistake.
