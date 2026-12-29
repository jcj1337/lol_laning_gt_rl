# V2 research framework

Status: written on 2026-12-28 at F0 Checkpoint A.1, and revised the same day at Checkpoint B1. The owner's direction is in section 1 and in the first list of section 1.1, and it is agreed. Everything else is our design for carrying that direction out, and it waits for the owner's review. Thresholds are labelled `assumed`, except the limit of two hours per seed, which the owner set.

This page says which questions V2 asks at every fidelity stage, how an answer is recorded, and what makes us continue, simplify or abandon a stage. Other pages hold the rest:

- [roadmap.md](roadmap.md) orders the stages and holds the questions that belong to one stage.
- [f0_pilots.md](f0_pilots.md) holds the F0 pilots, the behaviour metrics and the diagnostics.
- [learning_interface.md](learning_interface.md) holds the four units of speed and data (§1) and the benchmark protocol (§9.2).

Every result produced under this page is exploratory. A finding still needs a pre-registered campaign and an audit (D-90).

## 1. The research priority

Agreed: the owner set this direction on 2026-12-28 (D-102).

- **The primary long-term objective is macro decision evaluation and counterfactual post-game analysis.** For a moment in a game, we want to say how much one decision was worth against another.
- The progressive-fidelity investigation determines how much micro we can reasonably keep while pursuing that objective.
- Mechanical emergence is independently interesting. We do not become attached to detailed mechanical simulation or mechanical RL if their computational or engineering costs become disproportionate to their strategic contribution.
- Scripted mechanical execution, hierarchical RL, configurable abstractions and other cheaper alternatives stay open.
- Explicit criteria say when to continue, simplify or abandon a fidelity level. Section 7 proposes them.
- The work stays proportionate. We do not commit to an exhaustive grid of experiments.
- Mechanical RL is an exploratory feasibility investigation. It is a means to the primary objective.

### 1.1 Minimum necessary compute

Agreed: the owner set these rules for every learning experiment on 2026-12-28 (D-120).

- A training budget is a ceiling and never a target.
- The competency criterion is measurable and is written down before training starts.
- The policy is evaluated at regular intervals on held-out validation scenarios.
- A run stops early once it has shown competency consistently.
- A plateau is detected, and it is diagnosed before a run is extended.
- The time and the agent transitions to competency are recorded.
- Exploratory feasibility begins with one seed.
- Replication and extensive optimization wait until findings justify them.
- The final evaluation scenarios stay untouched until formal validation.
- A failure to learn is told apart from a simulation that is expensive to run.
- Scripted mechanical execution stays available as an alternative.
- **An experiment above two hours per seed needs a written justification and the owner's approval**, for as long as the work is exploratory.

What follows is how we propose to apply them (D-121). Each definition is `assumed`.

| Term | Definition |
|---|---|
| **Competency** | The greedy score on the stopping book is at or above the pass line at two evaluations in a row. The trainer stops there. |
| **Time to competency** | The training time and the agent transitions at the first of those two evaluations. Evaluation time is reported beside it. The spacing of the evaluations limits its precision, so it is reported as the interval between the last evaluation that failed and the first that passed. |
| **Plateau** | Past the middle of the budget, the last quarter of the budget improved the greedy score by less than 5% of the pass line. The sampled score is read as well, because it can rise while the greedy score is still flat. |
| **Ceiling** | The largest number of agent transitions a run may use, set from the benchmarked speed so that training and evaluation together stay inside the stated time |
| **Extension** | Any training past the ceiling. It is a new experiment: it needs a diagnosis of the first run, a new ceiling and, above two hours per seed in total, the owner's approval. |

A plateau does not stop a run before its ceiling. The smoke run of pilot P1a was flat by the greedy score for five evaluations and passed at the sixth, so a rule that stopped there would have reported a false failure (D-119). The ceiling already limits what a plateau can cost.

**When a run ends without competency, the report names one of four causes.** Each has its own evidence, and only the third is an argument for more compute.

| Cause | Evidence | What follows |
|---|---|---|
| Defect | A script that gives the right orders fails in the same scene, or the speed or the losses are not what the benchmark and the tests say | Fix it. The run does not count. |
| Failure to learn | The planned agent transitions were used at the expected speed, and both scores are flat | Diagnose with the tables of f0_pilots.md §10. Change one thing, or hand the skill to a script. More of the same training is not the answer. |
| Learning, but too slowly for the ceiling | Both scores were still rising in the last quarter of the budget | State the transitions that the slope suggests and what they cost at the benchmarked speed. Then ask the owner. |
| Expensive simulation | The run reached its time limit with far fewer agent transitions than planned, because the environment, the inference or the update was slower than the benchmark | Name the part of the wall time that grew. The question is then one of engineering, and nothing was learned about learnability. |

**One seed answers whether something can be learned at all.** It gives no spread, so it supports no comparison and no claim. A run that fails on one seed is weaker evidence still, because another seed may succeed. The report says so.

**Scripted execution can be chosen at any of these points.** If a mechanical skill is not learned within its ceiling and no defect is found, the default is to try a scripted executor for it before asking for more training time (section 7.4).

## 2. The questions

### 2.1 Persistent questions

These seven questions are asked at every stage, and their ids do not change. They are the only standing list. They replace the six questions of the earlier roadmap.

| Id | Question | What answers it |
|---|---|---|
| PQ-1 | **Decision relevance.** Does this stage's added fidelity change a strategically relevant decision? A change means that the sign or the ranking of the counterfactual values moves, in the fixed set of decisions of section 3. | Decision values with the new mechanic on and off |
| PQ-2 | **Cost.** What does the stage cost to simulate and to learn? | Simulation ticks, environment steps and agent transitions per second, memory, and hours of training until the stage is learned (section 7) |
| PQ-3 | **Learnability.** How much training do agents need to beat the stage's scripted controllers? | Agent transitions and wall-clock time to that point |
| PQ-4 | **Behaviour.** Which behaviours appear that the reward does not name? | Measures over physical state, each divided by the number of opportunities for the behaviour |
| PQ-5 | **Transfer.** Does the previous stage's policy speed learning? | Learning curves of a warm start and a fresh start |
| PQ-6 | **Substitutability.** Does a cheaper stand-in give the same decision values as learned play at full fidelity? | Decision values under a scripted mechanical executor below a learned policy, a hierarchical policy, or an abstracted mechanic |
| PQ-7 | **Evaluation validity.** Are the decision values stable across training seeds, across the policy that plays out the branches, and across horizons? | The same decision values, recomputed under each |

**PQ-7 comes first.** If a decision value changes with the training seed, PQ-1 and PQ-6 cannot be read. That is why Checkpoint D tests the method at F0, before the outcome of any stage depends on it.

**PQ-1 is the question that serves the primary objective.** A stage can be affordable, learnable and full of new behaviour, and still leave every macro decision where it was. The other questions tell us what that stage cost and what else we learned from it.

### 2.2 Stage-specific questions

Each stage also has questions of its own, such as whether agents dodge by reaction or by prediction at F2. They stay in the roadmap, under "What becomes testable".

Before a stage trains, its plan names the one decision it is most expected to change, and one state of that decision. The table is our first proposal, written before any run. The owner's judgment of the real game should correct it.

| Stage | Decision most expected to change | Why |
|---|---|---|
| F0 | None. Its values are the reference for F1. | There is no earlier stage. |
| F1, kill gold and experience | Walk up to farm, or give up the minions | A death starts to pay the enemy. |
| F1, the area ability | Push the wave, or hold it | One cast can hit several minions. |
| F2 | Walk up to farm, or give up the minions | A line skillshot threatens from farther away, and minions can block it. |
| F3, the full kit | Trade, or farm | Cooldowns and burst create moments when a trade is safe. |
| F3, the economy | Recall now, or after the next wave | Gold buys items only at the fountain. |
| F4 | Walk up to farm, or give up the minions, per matchup | Range and mobility differ between the champions. |
| F5 | Push the wave, or hold it | A pushed wave leaves a champion far from its tower when the enemy jungler arrives. |

The naming has a statistical reason. The set holds about ten states. If each were tested independently at 95%, about four stages in ten would show some change by chance alone. A change in the named state therefore counts directly. A change anywhere else is a lead, and it counts after it repeats on new training seeds.

The table also bears on the order of the stages. Recall timing and wave control are the most macro decisions of the set, and we expect them to move most with the economy and with the jungle. The stages before those add mostly mechanics. That is an argument for an earlier economy, which is the owner's open question O-59.

### 2.3 Where the six questions went

| Earlier question | Now |
|---|---|
| 1 Cost | PQ-2 |
| 2 Feasibility | PQ-3, with the hours it takes in PQ-2 |
| 3 Emergence | PQ-4 |
| 4 Does fidelity matter? | PQ-1 for decisions and PQ-4 for behaviour. The method is kept: train with the new mechanic switched off in data. |
| 5 Transfer | PQ-5 |
| 6 Abstraction | PQ-6 |
| Not asked before | PQ-7 |

## 3. Counterfactual decision experiments

These begin at F0 Checkpoint D and stay small and exploratory. They are a first use of the branch design in [architecture.md](architecture.md) §3.4.

### 3.1 The decision set

| Decision | Alternative A | Alternative B | In the set from |
|---|---|---|---|
| Recall | Recall now | Farm the next wave, then recall | F0 |
| Wave | Push: attack every minion in reach | Hold: attack only minions about to die | F0 |
| Farm under threat | Walk up and last-hit inside the enemy champion's attack range | Stay outside that range and give up those minions | F0 |
| Trade | Attack the enemy champion | Keep last-hitting | F1, once a kill pays |

Each alternative is a short script that issues the engine's ordinary orders, at the agents' own decision interval and delay. The scripts live with the studies, outside the core.

Four rules protect the set:

- The states and scripts are committed before any value is computed from them. From F1 on, they are also committed before the stage's policies are trained.
- We pick a state because both alternatives are plausible in it, never because we know which one should win.
- A decision value never sets a ruleset constant (design rule 5).
- The set is stored as recipes: game time, HP shares, levels, wave counts and positions. A saved state is the bytes of one engine version. F1 adds mana and abilities to the state, so a state saved at F0 cannot be loaded there. The recipe rebuilds the same situation at each stage.

### 3.2 One experiment

1. Start from a saved state. Since Checkpoint A.1 the environment can begin episodes from saved states, and a whole batch can be saved and restored (D-114, D-115).
2. Branch it three ways. In two branches, one side follows alternative A or alternative B for a fixed window. In the third, that side plays its own choice.
3. After the window, the same continuation policy plays both sides for a fixed horizon.
4. Read the earned-gold lead at several times along that one continuation, so that shorter horizons cost nothing extra. Report it undiscounted and under the training discount (design.md §13.2).
5. The value of the decision is the lead after A minus the lead after B. The branches are paired: same start, same random streams, averaged over repeats.
6. Repeat with a trained policy and with a scripted controller as the continuation, and with the policies of the other training seeds.

The third branch shows what the policy's own choice costs against the better alternative. That number is our measure of strategic decision quality.

Three details are easy to miss, and missing one would spoil the result without any error message:

- Every branch starts with the same observation delay buffer, the same recurrent state and the same decision phases.
- While a script controls a champion, the network keeps reading its observations. Its memory is then current when it takes over.
- The experience lead, the levels and the HP at the horizon are reported beside the gold lead. V1 found that raw gold alone misled in about two thirds of lane-exit states (design.md §13.5).

The compute is small. A 30 s window and a 240 s horizon are about 2,000 decisions. At the 7 ms per batched decision that S0 measured on synthetic observations, a batch of up to 1,024 self-play branches takes about 15 s of inference. We inferred that figure from S0 and have not measured it.

### 3.3 How a value is read

A value belongs to one decision in one state. We do not average over states, because the right choice can differ between them: a recall at 30% HP is not a recall at 90%. Each value gets one of three readings.

| Reading | When |
|---|---|
| Too small to call | The value is under the margin. The margin starts at 20 gold, the pay of one melee minion, `assumed`. |
| Stable | The value is over the margin, and its sign is the same for every training seed, for both kinds of continuation and at every horizon we read. |
| Conditional | The sign depends on one of those. The report names which one. A conditional value is not used for PQ-1 or PQ-6. |

A comparison between two versions of the game also gets one of three readings. The interval is the 95% interval of the difference across training seeds.

| Reading | When |
|---|---|
| Changed | A value is stable in both versions with opposite signs, or two values swap their order by more than the margin. The interval of that change also excludes zero. |
| Unchanged | The whole interval lies inside the margin. |
| Inconclusive | Anything else. |

The third reading matters most. A wide interval means that we do not know. If we read it as "no change", noisy training would look like proof that a cheap stand-in is good enough.

The ranking counts beside the sign because a post-game analysis that lists a player's costliest decisions needs their order to be right.

For PQ-1 the two versions are the stage's game with the new mechanic on and with it off, trained on the same budget. We do not compare with the previous stage's own agents, because their budget differed.

### 3.4 What Checkpoint D can show

**Done on 2026-12-28.** The results, and the changes to the method for F1, are in [f0_decisions.md](f0_decisions.md). The text below was written before it. Kill gold has been part of F0 since D-131.

Checkpoint D uses two or three states per decision, the policies of Checkpoint C and one scripted controller. It reports how many values are stable, how large the spread across seeds is, and whether 3 seeds can resolve the 20-gold margin. To read "unchanged" from 3 seeds, the standard deviation between seeds must be about 8 gold or less. If the measured spread is larger, the owner raises the margin or approves more seeds before any stage comparison is read. If most values are conditional, we repair the method before F1 relies on it.

**At F0 this tests the method, not the game.** A kill pays nothing at F0 and a death costs only time, so F0 makes no claim about fights (D-98). The "farm under threat" values will understate the threat for the same reason.

## 4. Controlled comparisons

A controlled comparison changes one mechanic and keeps the rest. It follows four rules.

1. **One mechanic at a time, switched by data** (D-92). The variant is a ruleset file labelled `intervention`, or a named configuration when the change is outside the ruleset.
2. **It names the decision it informs before it runs.** We do not run a comparison that nobody can name a decision for.
3. **It begins with one seed per arm, and it needs at least 3 before anyone reads a difference from it.** The single seed shows whether both arms learn at all and what they cost. The others run only if that result justifies them. Three seeds resolve only large effects: the 95% interval of three values is their mean plus or minus 2.5 standard deviations.
4. **Its ceiling is stated in agent transitions and in wall-clock time** (section 5), and section 1.1 applies to every run in it.

We foresee five comparisons.

| Stage | Comparison | The decision it informs | State |
|---|---|---|---|
| F0 | Decision interval of 1, 2 and 4 ticks (P-01) | Which interval the later stages use | proposed |
| F0 | With and without one derived feature, "this minion dies to one attack" | Whether later stages can afford the rule against derived features (D-95). A measure of cost, not a proposed feature. | proposed |
| F0 to F1 | Kill gold and kill experience on, with no ability | Whether a later change comes from the economic incentive or from the ability | Not run. The owner put both into F0 before self-play (D-131), so the stages no longer differ in them. A comparison without them would need its own run. |
| F1 | The area ability on and off | Whether the ability is continued, simplified or abandoned | proposed |
| F1 | Mana as designed, and mana free | Whether mana is carried forward | proposed, only if the ability changes a decision |

The "ability off" arm of F1 is the kill-gold variant with a wider observation. If F1 with an empty kit plays the same games, the kill-gold runs serve as that arm and save its training time.

The list is short because each entry is expensive. At the limit of two hours per seed, two arms of 3 seeds take up to 12 hours. A new comparison joins the list when a checkpoint names a decision that needs it. Pilots on trainer settings, such as the network's width, are in f0_pilots.md and do not belong here.

## 5. Two axes for every learning curve

Every learning curve is reported against agent transitions and against wall-clock time, with the simulated game time beside them. The two axes can disagree. A wider network may learn more from each transition and still lose per hour. At S0 the update ran at 450,000 sample-epochs per second at width 256 and at 911,000 at width 128. If the update sets the speed, width 256 must learn from half the transitions to break even.

Two arms that differ in cost cannot match on both axes, so we use one budget and read it twice:

- **Every arm gets the same wall-clock ceiling.** Comparing the time to competency, or the scores at the ceiling when an arm does not get there, says what we can afford.
- **The arms are then compared at the largest number of agent transitions that all of them reached.** That says which one learns more from the same data. When the arms differ in decision interval, a transition covers a different length of game time in each. This second reading then uses simulated game time, and the discount's half-life and the GAE trace are held fixed in game seconds.

Wall-clock time here means training time in one named benchmark profile. Evaluation time is reported apart. The pilots will often share the machine with the owner's work, so a run reports its measured time and also the time that its transitions take at the benchmarked speed of the dedicated profile, which the program calls `overnight`.

## 6. The longitudinal matrix

The matrix has one row per stage and per named variant. A cell is filled only from a benchmark that followed the protocol of learning_interface.md §9.2, or from a pilot that reports its seeds. A smoke run fills nothing. The records go under `artifacts/v2/`, in the folder of the stage.

| Column | Filled with | Question |
|---|---|---|
| Behaviour | The stage's behaviour measures with their opportunity counts, for the trained policy, the random policy and the scripted controllers | PQ-4 |
| Strategic decision quality | The table of decision values with their readings (section 3.3), and the gold that the policy's own choices give up | PQ-1, PQ-6, PQ-7 |
| Compute cost | Median ticks, steps and transitions per second with their range, peak memory, the named limiter and the profile | PQ-2 |
| Learning, transitions | Agent transitions to competency, and to beat each scripted controller, per seed, with the controllers' own scores beside them | PQ-3 |
| Learning, wall-clock | Training hours to the same points, per seed, with the profile named | PQ-2, PQ-3 |
| Transfer | Transitions and hours of a warm start over those of a fresh start. The earlier stage's training cost is stated beside it. | PQ-5 |

The controllers' own scores are needed because each stage brings new controllers. Without the scores, a stage with weak controllers would look easy to learn.

| Stage or variant | Behaviour | Strategic decision quality | Compute cost | Learning, transitions | Learning, wall-clock | Transfer |
|---|---|---|---|---|---|---|
| F0 | not measured | not measured | Dedicated profile: engine 425,000 to 451,000 ticks/s on one core, self-play training 133,200 agent transitions/s (131,800 to 134,500) at 1,024 games and width 128, 1.5 GB of GPU memory. Everyday, contended: 94,300 (67,400 to 118,200). Limiter: the parts run in turn, inference first | Farming alone, one seed: at the timed last-hitter's level (52.9 ± 0.7 against 52.5 ± 0.6 creep score per ten minutes) after 34.9 million agent transitions (f0_pilots.md §10.10). Self-play without kill gold: not run. | Farming alone: 13.4 minutes for one seed, everyday. All pilots of B2 together: 19.2. | does not apply |
| F0 with kill gold and experience | One seed: farms beside its own copy, 52 creep score per ten minutes, no recall, no denial, almost no kills. A first sign that it attacks when fewer minions would answer (f0_selfplay.md §8) | Ten situations, seven ways to play on: none stable, no sign changed over time, the policies disagree. The agent does as well as the better script in 7 of 10 (f0_decisions.md §8) | Everyday: self-play training 84,000 to 92,000 agent transitions/s | One seed. From the farming agent: C1 met at 40 and 60 million. From scratch: no gold after 41 million. | One seed, everyday: 11.9 minutes of training from the farming agent, after that agent's own 13.4 | Not a ratio: the start from scratch never got there. The farming agent cost 34.9 million agent transitions. |
| F1 | One seed: casts every 13 to 14 s, 62 to 68% of the circles hold the enemy champion, 2.1 to 2.4 minions each (f1_orb.md §9.2) | The Orb moves 5 of 8 decisions with scripts. With the trained agent playing on, 3 change sign (f1_orb.md §8 and §9.3). | Everyday: self-play training 110,000 to 125,000 agent transitions/s | One seed, from the F0 agent: the pass line met at 55 and 73 million, against three scripts, one of them never trained against | 10.6 minutes of training for one seed, everyday | Not measured against a fresh start |
| F1.5 (E1) | No training | A shop moves 1 of 11 decisions. A purse for Lost Chapter raises the value of going home by 38 to 46 gold with scripts and by 23 to 60 with the F1 agent (f1_5_economy.md §7 and §8). | Not benchmarked. One informal reading of the engine alone: 388,000 ticks/s on one core in the standard lane. | No training: the gate was not met | does not apply | The F1 agent plays on with items it never saw |
| F1 with mana free | not measured | not measured | not measured | not measured | not measured | not measured |
| F2 | not measured | not measured | not measured | not measured | not measured | not measured |
| F3 | not measured | not measured | not measured | not measured | not measured | not measured |
| F4 | not measured | not measured | not measured | not measured | not measured | not measured |
| E2 to E5 | not measured | not measured | not measured | not measured | not measured | not measured |

An empty cell is acceptable. The matrix records what we ran for a reason, and it is not a list of experiments to complete.

## 7. Continue, simplify or abandon

Status: proposed, and revised on 2026-12-28 at the owner's request. The first version let a stage train for 3 to 5 nights per seed. Every threshold but the two-hour limit is `assumed`, and the owner sets it (O-64). The chart gives a recommendation. The owner decides at each checkpoint.

Three terms are used below.

- **Training hours** are hours of training at the benchmarked speed of the dedicated profile, with the evaluations counted.
- A stage is **learned** when its agents lead each of the stage's scripted controllers in earned gold, by criterion C1 of learning_interface.md §8.3. One seed is enough for a feasibility decision. Any claim needs 3 of 3.
- **Changed**, **unchanged** and **inconclusive** have the meanings of section 3.3.

### 7.1 The three outcomes

| Outcome | What happens to the mechanic | Proposed criterion |
|---|---|---|
| **Continue** | It stays at full fidelity, and agents learn to execute it. | The benchmarks meet the stage's pass line, and the stage is learned within 2 training hours on the first seed. Also, a decision of the fixed set changed, or a named later stage needs this stage's learned execution. |
| **Simplify** | It stays in the simulator. A script, a hierarchical policy or an abstraction takes over its execution. | It changes a decision, but it is not learned within 2 training hours and the owner does not approve an extension. Or it is learned and the decision values are unchanged, so learned execution buys nothing for the primary objective. |
| **Abandon** | It is not carried forward. The stage's tag still reproduces it. | It does not change a decision, it is not learned within 2 training hours, and no later stage needs the mechanic. Or its engineering passes the number of sessions written in the stage's plan, with no effect on PQ-1. |

**An extension is the exception.** We ask for one only when all four of these hold. The scores were still rising in the last quarter of the budget. The diagnosis of section 1.1 found no defect. The mechanic changes a decision when scripts play it. And the estimate of the remaining training is at most 8 hours for one seed. If the estimate is larger, the outcome is simplify.

For scale, 2 hours at the 133,000 agent transitions per second measured for F0 are 9.6 × 10⁸. Honor of Kings Arena reports about 2 × 10⁹ samples to beat a scripted controller in a full 1v1 game, about twice as many, and later stages will be slower than F0. The later stages may therefore not be learnable inside this limit. That is a result the limit is meant to bring out early, and the scripted alternatives exist for it.

### 7.2 The decision

```mermaid
flowchart TD
    S["Stage checkpoint:<br/>the persistent questions<br/>are answered in writing"]
    E{"Engineering over the stage's<br/>session limit, with no<br/>effect on PQ-1?"}
    D{"PQ-1: does a decision<br/>of the fixed set change?"}
    N{"Learned within<br/>2 training hours<br/>on the first seed?"}
    L{"Learned within<br/>2 training hours<br/>on the first seed?"}
    X{"Still improving, no defect,<br/>and at most 8 more<br/>hours estimated?"}
    P1{"Does a named later stage<br/>need the learned execution?"}
    P2{"Does a later stage<br/>need the mechanic at all?"}
    CONT(["Continue<br/>at full fidelity"])
    SIMP(["Simplify:<br/>script, hierarchy<br/>or abstraction"])
    ABAN(["Abandon:<br/>not carried forward"])
    OWN(["Owner's choice: extend with<br/>a written justification,<br/>or simplify"])

    S --> E
    E -->|"yes"| ABAN
    E -->|"no"| D
    D -->|"changed"| N
    D -->|"unchanged, or inconclusive after<br/>seeds were added once"| L
    N -->|"yes, and the<br/>benchmarks pass"| CONT
    N -->|"no, or a benchmark<br/>misses its line"| X
    X -->|"yes"| OWN
    X -->|"no"| SIMP
    L -->|"yes"| P1
    L -->|"no"| P2
    P1 -->|"yes"| CONT
    P1 -->|"no"| SIMP
    P2 -->|"yes"| SIMP
    P2 -->|"no"| ABAN
```

### 7.3 How to apply it

- **The clause about a later stage is narrow on purpose.** Every stage comes before another one, so a loose clause would let every stage pass. The stage's plan must name the later stage, must name the decision which that later stage is expected to change, and must say why a scripted execution would not do. If the later stage needs only the mechanic, the outcome is simplify.
- **Inconclusive leads to the cheaper outcome.** We may add seeds once, if the owner approves their training time. After that we treat the decision as unchanged. The priority of section 1 sets that default.
- **A stage that is not learned still gets an answer to PQ-1.** Its decision values then come from scripted controllers alone, and the report says that they rest on weaker evidence. A stage that reaches its session limit before it trains is judged in the same way.
- **PQ-1 can be asked before any training.** Scripts can play both alternatives of a decision with the new mechanic on and off. If that changes nothing, a learned policy has to justify its cost in another way. This costs minutes, so it comes first.
- **F0 has no earlier stage, so PQ-1 does not apply.** F0 continues if it is learned within the limit. If it is not, the first thing to simplify is last-hitting, with a scripted executor.
- **A tenfold rise in cost over the previous stage is a warning,** even inside the limit. It does not stop the stage, but the next stage's estimate must account for it.

### 7.4 Simplifying is a normal outcome

A scripted executor, a hierarchical policy and an abstracted mechanic are standing alternatives. Any checkpoint may select one, and we may build one early if its test is cheap. Each is a named variant with its own row in the matrix.

PQ-6 tests the stand-in. It passes when the decision values under it and under learned play read "unchanged" in the sense of section 3.3. Two limits apply:

- A stand-in for a mechanic that was never learned has no learned play to be compared with. We then compare the two on a small task, and we report that part of the loss is unknown.
- A scripted executor is an order that carries out a tactic. The base interface forbids those (D-97), so the executor stays outside it. Results on such a variant say nothing about whether agents discover the mechanic.

### 7.5 Mechanical emergence as a side study

Interest in mechanical behaviour alone can justify a side study. Its size in training hours and in sessions is written down before it starts, section 1.1 applies to it, and it stops when that is spent. It never becomes the main line and never delays a stage's checkpoint.

## 8. What this framework does not settle

- **Whether a decision value is right about the real game.** PQ-7 tests whether the method agrees with itself. A simulator can give stable values and still be wrong about League. Nothing in V2 has been compared with real play yet, and a post-game analysis needs that comparison before anyone acts on its advice (O-67).
- **The thresholds of section 7,** and the session limit of each stage. We have no measured basis for a default limit, so each stage's plan states one (O-64).
- **The decision set and the expectations of section 2.2.** They are an agent's first draft and need the owner's knowledge of the lane (O-65).
- **The margin of 20 gold.** Checkpoint D measures whether it can be resolved (O-66).
- **The quality of the scripted alternatives.** A badly written "hold" makes "push" look good. The report on each decision shows the script's play in the viewer.
