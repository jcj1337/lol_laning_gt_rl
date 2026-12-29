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
