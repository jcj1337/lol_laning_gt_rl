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
