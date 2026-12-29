# The learning interface and the F0 plan

Status: the interface is as of F1 (mechanics version 5, D-140). The measurements are of F0 Checkpoint B2, 2026-12-28, with the benchmark measured in both profiles and criterion B3 met by one training seed. The interface, a small trainer and a benchmark program were built at Checkpoint A on 2026-12-27. Checkpoint A.1 added start books, saved games, named diagnostics, controllers held to an agent's timing, and a complete benchmark suite. That suite ran in both profiles at Checkpoint B1 (§10). The first learning pilots ran at Checkpoint B2, and one agent farms at the level of the timed last-hitter (f0_pilots.md §10.10). Everything marked provisional waits for the owner's review.

This page says how a learning agent meets the S3 engine, why each choice was made, how we will measure cost, and what F0 must show. [design.md](design.md) §12 to §14 hold the earlier plan this page builds on. Where the two differ, this page says so. [f0_pilots.md](f0_pilots.md) holds the learning pilots, the behaviour metrics and the diagnostics. Decisions are in [decisions.md](decisions.md) under D-90 to D-101 and D-110 to D-119.

## 1. Four units of time

Every number about speed or data in V2 uses one of these four units, by these names.

| Unit | Meaning | Size at the defaults |
|---|---|---|
| Simulation tick | One advance of the engine | 1/30 s of game time |
| Environment step | One call of `step` for one game: every seat issues one order | 4 ticks, 133 ms of game time |
| Agent transition | What one seat gets from one environment step: an observation, its action, a reward | 2 per step in self-play, 1 per step against a scripted controller |
| Game time | Ticks divided by 30 | seconds |

A ten-minute episode is 18,000 ticks, 4,500 environment steps and, in self-play, 9,000 agent transitions. "Samples" and "frames" are not used, because published systems count them differently.

## 2. The game an agent plays

V2 is a two-player zero-sum game with partial and delayed observation. It holds movement, basic attacks, farming, minion and tower aggro, death and recall, and since F1 one ability with mana and a cooldown.

- The **state** is the engine state. The transition is deterministic.
- Every k ticks each seat chooses one **action**, which stands for at most one order.
- Each seat receives an **observation** built from a state d ticks old and from its own present timers (§3).
- The **reward** to a seat for a step is the change in its earned gold minus the change in the enemy's, divided by 100. The two rewards of a game sum to zero.
- An **episode** begins at 0:00 or from a saved state (§2.1). It is cut a fixed number of ticks after its start. The game is not over at the cut, so a learner bootstraps from the value of the view at the cut (design.md §13.3).

The environment is `lanesim.VecEnv`, written in C++ in `v2/engine/env` beside the core. The core is untouched: the mechanics version, the golden digests and the replays are what they were.

### 2.1 Where an episode begins

By default every episode begins at tick 0. With a **start book** it begins from a saved game state (D-114):

    lanesim.VecEnv(rules, games, starts=[snapshots], starts_in_order=False)

- `starts` is a list of up to 65,536 `Game.snapshot()` results. The constructor refuses a game that has failed, and a state that the engine would not restore under these rules.
- The entry an episode gets is a fixed scramble of the seed, the game's index and the episode's number, so no action changes a draw. With `starts_in_order` it is the game's index plus the episode's number, modulo the size of the book. A batch with one game per entry then plays every entry once in each round of episodes, which is what an evaluation needs.
- The episode is cut `episode_ticks` after its start. In its first d ticks the delayed sections show the start itself, because nothing older exists.

`lanesim.start_book` reads and writes a book as a file. The file holds the states, a table of what the builder varied, the ruleset hash and the mechanics version. It also names the book's one use: training, early stopping, or the final reading. The trainer and the evaluation refuse a book that is given to another use. They compare the named use and the digest of the states, so a copy under another name is refused too. Python builds the scenes, in `v2/studies/f0_pilots/build_books.py`. A book chooses where practice begins and changes no rule of the game.

## 3. What an agent sees

### 3.1 Layout

An observation is 517 numbers in eleven sections. A new column stands at the end of its section's row and a new section at the end of the vector, so a network trained on an older layout can be widened with zeros. Each section is a number of rows of equal width, so a later encoder can read the same vector as a table of entities. Positions are relative to the observer's own champion and reflected for team 1, so both seats see their own base at negative x and one network plays both. A test checks that team 1's view of a mirrored game equals team 0's view of the game, value for value.

| Section | Rows × width | As of | Contents |
|---|---|---|---|
| `clock` | 1 × 2 | now | Game time, time until the next wave spawns |
| `private` | 1 × 17 | now | Own gold, progress to the next level, seconds until the next attack may begin, own order (four flags), winding up, windup time left, recall time left, alive, respawn time left, mana share, mana, seconds until the next cast, its mana cost, its damage |
| `self` | 1 × 7 | delayed | Own position in the field, HP share, maximum HP, level, attack damage, creep score |
| `enemy_champion` | 1 × 14 | delayed | Alive, relative position, HP share, maximum HP, level, attack damage, creep score, winding up, winding up at us, recalling, respawn time left, mana share, mana |
| `towers` | 4 × 6 | delayed | Own outer, own inner, enemy outer, enemy inner: alive, relative position, HP share, aiming at a champion, winding up |
| `ally_minions` | 16 × 10 | delayed | The 16 nearest: present, kind (three flags), relative position, HP share, HP, winding up, aiming at a champion |
| `enemy_minions` | 16 × 10 | delayed | The same. Row i is choice i of the unit head. |
| `projectiles` | 12 × 9 | delayed | The 12 nearest shots in flight: present, relative position, fired by the enemy, source (four flags), aimed at us |
| `areas` | 2 × 4 | delayed | The marked circle of our cast, then of the enemy's: present, relative position, time to its landing |
| `inventory` | 1 × 9 | now | Gold that can be spent now, then how many of each of the eight items the champion owns |
| `enemy_items` | 1 × 8 | delayed | How many of each item the enemy champion owns |

`lanesim.obs_sections()` returns this table from the code, and a checkpoint stores it, so a trained network cannot be loaded under a different layout.

### 3.2 What is left out, and why

- **The enemy's private state.** Its gold, its order, its attack timer, its cooldown and where it is walking to are not shown. A player of the reference game cannot see them either. An agent that wants the enemy's attack timer must remember when it saw the windup.
- **Minion internals.** Which unit a minion targets is shown only as "aiming at a champion", which a player sees. Retarget timers and the call-for-help timer are not shown.
- **Derived tactical features.** There is no "this minion dies to one attack" flag, no wave count, no "inside tower range" flag and no distance-to-attack-range feature. The agent gets HP and its own attack damage in the same unit and must learn the comparison. This follows the project's rule that the simulator supplies causes and not strategies. It costs learning speed, which F0 measures (§9, the ablation A3).
- **Units beyond the caps.** A 17th minion of a team and a 13th projectile are not shown. The standard game peaks at 13 minions per team, and a stacked wave can exceed 16. The caps are provisional (P-11), and the environment counts the views in which one of them hid a unit (§4.6).

Sight is not modelled at F0, because the isolated lane has no brush and no fog. It arrives with F5.

### 3.3 Delay and reaction time

A seat's order takes effect at tick t = T + φ, where T is the first tick of the environment step and φ is the seat's phase, drawn once per episode from 0 to min(k, d + 1) − 1. The phase cannot exceed the delay, because the view is built at tick T. The delayed sections show the game as it was at tick t − d. The `clock` and `private` sections show tick T.

It follows that the time from the tick an enemy order takes effect to the tick our answering order takes effect is between d + 1 and d + k ticks. At d = 5 and k = 4 that is 6 to 9 ticks, 200 to 300 ms. A test pins when the enemy's move is first seen, for the phase pairs it draws. The rest of the bound follows from the rule and has no test of its own. Design.md §12.1 states 5 to 8 ticks for the same rule, because it counts from the tick the enemy's move becomes visible in the state.

That bound holds for what the delayed sections show. The `private` section is not delayed, and two of its fields move at once when the enemy acts: damage ends a recall, and the death of an attacked unit ends an Attack order. Own gold also rises a step before the delayed creep score does. An agent can therefore learn that it was hit, or that its target died, up to d ticks sooner than it sees why. A player of the reference game knows the same things about its own champion without delay, so we keep it, and record it as a known channel (D-96).

Two departures from design.md §12.2, both to keep one batched step simple:

- The `private` section and the action mask are as of tick T, not T + φ. They can be up to k − 1 ticks stale, and they hold only the seat's own state.
- The environment keeps whole states in place of a buffer of visible features, the last `max(d + 1, 2)` of each game. The minimum of two is there for the counts of §4.6, which compare a tick with the one before. At d = 5 that costs about 51 KB per game and one 8.5 KB copy per tick, and it makes the delay rule a single array index.

The phases are a function of the seed, the game's index in the batch and the episode's number. No action changes any random draw, which the repository's determinism rule requires.

### 3.4 Why a delay at all

The exploit audit measured what unlimited reaction buys ([s3_closeout.md](s3_closeout.md) §5, finding 3): stepping out of a tower's reach between an attack's launch and its landing works at depth only with an order on every tick. A fixed delay from human reaction data, chosen before any training, bounds that class of behaviour without choosing a strategy. It does not remove it: finding 1 still works at shallow depth at any interval.

## 4. What an agent does

### 4.1 Action heads

An action is one choice in each of four heads. Only the heads its verb uses are read, and only those count in the action's probability.

| Head | Choices | Used by |
|---|---|---|
| Verb | Continue, Stop, Move, Attack, Recall, Cast at a unit, Cast at a point, and one Buy verb per item (8) | always |
| Direction | 16, relative to the observer | Move, Cast at a point |
| Distance | 50, 150, 400, 1,000 units | Move, Cast at a point |
| Unit | The 16 enemy minion rows, the enemy champion, the enemy tower that can be attacked | Attack, Cast at a unit |

Continue issues nothing, so the current order carries on. A Move leads to a point measured from where the champion stands when the order takes effect, pulled back inside the field. A cast at a unit marks the ground where the observation showed the unit, so it aims at a place that is d ticks old and never leads a moving target. A point beyond the ability's range is pulled back to the range. These are the engine's own orders: the interface adds no order that executes a tactic.

### 4.2 The mask and orders that arrive too late

The mask has one byte per verb and one per unit choice. A dead champion can only Continue or buy. A Buy verb is allowed at the own fountain or while dead, when the purse pays for the item and the bag has room for it. Attack is allowed when the observation shows at least one unit. A cast is allowed when the ability is learned, off its cooldown and paid for by the mana at hand.

Unit choices come from the delayed view, so the minion an Attack names may have died in the d ticks since. The engine refuses such an order. The environment then issues nothing for that seat and counts a **stale order**. An action the mask forbids is taken as Continue and counted as a **masked order**. Both counts are reported per seat and never rewarded or punished. No order is dropped without a count.

### 4.3 Discrete or continuous

We use discrete heads at F0. The reasons:

- The three orders that matter most at F0 are discrete by nature: which unit to attack, whether to stop, whether to recall.
- A discrete Move grid can be checked exactly. With 16 directions the worst angular error is 11.25 degrees, which at a 150-unit step is 29 units to the side, under half a champion's radius of 65.
- The published MOBA systems use discrete grids, so sample counts stay comparable.
- A mixed discrete and continuous policy needs a second kind of probability and a second entropy scale, which is one more thing to tune before anything has been learned.

A continuous aim becomes worth testing at F2, where a skillshot's hit depends on a few degrees. The plan there is to compare a finer grid, a continuous angle, and "aim at a unit plus an offset" on the same task (O-10). The observation and the environment do not change for that comparison, only the heads.

### 4.4 Decision interval and tick rate

The engine always runs at 30 ticks per second. The decision interval k is how often a seat may issue an order. It trades three things.

| k | Decisions per second | For | Against |
|---|---|---|---|
| 1 | 30 | Nothing is lost in execution | 4 times the transitions per game second, and credit must travel 4 times as many decisions. The audit's finding 3 is strongest here. |
| 2 | 15 | | |
| 4 (default) | 7.5 | The rate of OpenAI Five and Tencent's 1v1 agents, near a fast human's order rate | A stop or an attack can be up to 3 ticks late |
| 8 | 3.75 | Half the transitions per game second | One decision per windup at most, so a windup can rarely be cancelled or answered in time |

An attack windup is the tightest timing at F0. A champion's windup at level 1 is 8.5 ticks (18.75% of an attack period of 45.6 ticks), so k = 4 leaves two decisions inside one. The owner asked for a comparison of 1, 2 and 4 on grounds that ignore strategy (P-01). §9 plans it as pilot A1, judged on learning speed per unit of wall time and on the audit's finding 3.

### 4.5 Limits on execution

Three limits exist, and all are physical:

- One order per decision per seat.
- The engine's own rules: an attack takes a windup during which the champion stands still, the attack timer cannot be reset by orders (measured, s3_closeout.md §5), and movement is 11 units per tick.
- The observation delay of §3.3.

There is no aiming noise and no cap on actions per minute beyond the decision interval. Design.md §4.5 fixed that, and it stands: noise and caps may be studied later only as named intervention variants.

### 4.6 What the environment reports beside the observation

Every step also writes a report for each seat, `info`. A step that cuts an episode writes the report of the game at the cut into `final_info`. No policy sees these values, and none is rewarded (D-116). `lanesim.info_fields()` returns the names in order, from the table in `layout.hpp`.

| Fields | Meaning |
|---|---|
| `gold`, `creep_score`, `ticks` | Counted from the episode's start |
| `xp`, `level`, `hp_share` | The champion's present values. `xp` is all it has ever gained, before the start too. |
| `deaths`, `masked_orders`, `stale_orders`, `orders_accepted` | Counted from the episode's start |
| `enemy_minion_deaths` | Enemy minions that died this episode, whoever killed them |
| `enemy_minion_deaths_in_range` | Those of them that stood within reach of this seat's living champion on the tick before they died |
| `views_with_dropped_minions`, `views_with_dropped_projectiles` | Views of this episode in which a living unit had no row |
| `start_index` | The entry of the start book this episode began from, 0 without a book |
| `kills` | Champion kills the seat was credited with this episode (mechanics version 4, D-131) |
| `casts` | Casts of this episode that the engine accepted (mechanics version 5) |
| `gold_spent`, `recalls` | Gold spent and recalls finished in this episode (mechanics version 6) |
| `spendable_gold` | What the champion could spend now. It is not the reward, which stays the lead in earned gold. |

f0_pilots.md §7 defines the diagnostics built from these counts, and it says where the counts are only approximate.

### 4.7 A scripted controller at seat 1

`set_opponent(game, kind, timed=False)` gives seat 1 of a game to one of the scripted controllers.

- **Untimed**, the controller decides before every tick from the present state. No agent can do that.
- **Timed**, it decides once per environment step, on the tick of its seat's phase, from the state d ticks before (D-117). Its own champion is in that old state too, where an agent reads its own order and timers without delay. A timed controller is therefore slightly worse informed about itself than an agent.

Every comparison reports both. f0_pilots.md §9 lists what else separates a controller from an agent.

## 5. Reward and credit

### 5.1 The reward

    r = (ΔG_own − ΔG_enemy) / 100

G is gold earned from minions, the only gold the S3 engine pays. A caster's last hit pays 0.14 and a full early wave 1.02. Nothing else is rewarded: not experience, HP, damage, distance or wave position. The division by 100 changes no decision.

This objective is the game's own currency and it is zero-sum, so one policy can play both seats and each game gives two transitions per step. Its known weaknesses at F0, from the audit:

- A kill pays nothing and a death costs only time. Trading and diving learned at F0 would not be laning behaviour, so F0 makes no claim about them.
- A tower pays nothing, so pushing has no value beyond the minions it kills.
- Experience matters only through the gold it later produces.

We do not add shaping terms for these. A shaped term for damage or HP would be a strategy hint, and the published systems that used them cannot say what their agents discovered. The honest response at F0 is to limit what we read from the result. Kill gold is a rule of the reference game, and bringing it forward is a ruleset decision for the owner (O-58).

### 5.2 Discount and credit

The discount is set by a half-life h in game seconds, so a change of k does not change the objective:

    γ = 2^(−(k / 30) / h)

| Half-life | γ at k = 4 | 1 / (1 − γ) |
|---|---|---|
| 60 s (default) | 0.99846 | 650 decisions, 87 s |
| 300 s | 0.99969 | 3,250 decisions, 433 s |

How far credit must travel at F0:

| Behaviour | Delay from decision to gold | Reachable at h = 60 s? |
|---|---|---|
| A last hit | The windup and the missile: 0.3 to 0.8 s, 2 to 6 decisions | Yes |
| Standing where the next last hit is possible | A few seconds | Yes |
| Not dying, so as not to miss a wave | 10 to 50 s | Yes, weakened by a factor of up to 2 |
| Thinning or holding a wave so that later waves are farmed safely | One to several minutes | Partly. This is where h = 300 s should differ. |

The advantage estimate is GAE. Its λ is a property of the estimator and not of the objective, but it too has to cover the same game time at every k. `gae_lambda` is therefore the value at a reference interval of 4 ticks, and the trainer converts it (D-111):

    λ_k = 0.95^(k / 4)

The weight of a later surprise then falls to 1/e in 2.52 s of game time at every k. f0_pilots.md §8 derives this. It also explains how the discount, the trace decay and the length of a rollout differ.

With a symmetric zero-sum game the value of a state for one seat is minus its value for the other. A critic that is antisymmetric by construction is an option we record and do not build yet.

## 6. Training design

Nothing here is new: it is design.md §14 with the parts F0 needs. The trainer is `lanesim.rl`, in Python with PyTorch.

- **PPO with one shared policy in self-play.** Both seats of a game are rows of one batch.
- **A recurrent policy and a separate recurrent critic.** A GRU each, with no shared layers. V1 measured that a shared trunk starved the critic. Memory is needed at F0 only to bridge the delay and to time the enemy's attack. Its width is a benchmark variable.
- **Hidden states are carried across rollouts and reset when an episode is cut.** The update runs backpropagation through the stored rollout.
- **Start books.** `start_book` names the file that every training episode begins from. Without one, episodes begin at 0:00.
- **Scripted opponents in a share of the games.** Seat 1 of those games is played by a controller inside the environment, on every tick, or at an agent's timing with `controllers_timed`. Those seats give no transitions. The share is a reported hyperparameter and starts at 0 for pure self-play pilots.
- **Truncation.** The value target at a cut bootstraps from the critic's value of the view at the cut, which the environment returns apart from the next episode's first view. A test checks that it is the cut game's view.
- **A failed game** is counted and treated as a cut. Its last step still pays the gold earned in the ticks before the failure, and the failure itself pays nothing.
- **Staggered first episodes.** Without a start book every game starts at 0:00, so without a correction all games of a batch are at the same game time and one rollout holds a few seconds of one stretch of the game. The trainer therefore asks the environment to cut each game's first episode early, at one of 64 evenly spaced points fixed by a scramble of the seed and the game's index. From then on a batch of 64 or more games is spread over the whole episode at every step, and so is any group of neighbouring games in it. A smaller batch covers only part. The short first episodes are trained on and left out of the reported episode averages.

### 6.1 Is PPO self-play likely to work here?

The case for: OpenAI Five and Tencent's 1v1 system used this method on far larger games, V1 trained with it, and the S0 spike measured 90,200 samples per second with a toy engine inside the loop on this GPU. F0's game is small: one champion each, four orders, no abilities.

The risks, each with the check that would show it:

| Risk | Check |
|---|---|
| The mirror game: one deterministic policy against itself from a symmetric start produces no lead and no asymmetry to learn from (design.md §4.7). | The random phases already break exact symmetry. Evaluation uses sampled actions, scripted opponents and imbalanced starts. |
| Cycling: self-play has no convergence guarantee in a zero-sum game. | A fresh attacker trained against the frozen agent for a fixed budget. Its lead is the exploitability we report. |
| Sparse reward early: a random policy rarely lands a last hit. | Measured first, as the floor of §8. In a script check of 2026-12-28, a uniform random policy from 0:00 was paid in 8 of 216,000 agent transitions at k = 4. At k = 2 and k = 1 it was never paid. The first curriculum step is therefore a start beside the wave, not a shaped reward (f0_pilots.md §10.4). |
| A learned artifact: one of the exploits of s3_closeout.md §5 carries the lead. | The detectors of §8.3, run on every trained agent before any other reading. |

### 6.2 Reproducibility, evaluation and checkpoints

- A run is defined by a commit, a ruleset hash, a mechanics version, an observation layout, a configuration and a seed. A checkpoint stores all of them with both networks, the optimizer, the return normalizer, the counters, the random generators' states, the running games, both hidden states and the digests of the run's training book and stopping book (format 3, D-115 and D-119). Loading under a different ruleset, mechanics version or layout is refused. So is a checkpoint whose games do not fit the run's number of games, configuration or start book.
- **Saving does not change a run.** `VecEnv.snapshot()` returns every game with its episode, its opponent and its delay history, and `restore` continues from there. A game takes 59,948 bytes at d = 5, so 1,024 games take about 61 MB before the checkpoint compresses them. Tests on the CPU show that a resumed run equals the unbroken one bit for bit, and that a run which saves at every iteration equals one that never saves. They also show that the games keep their age across a save.
- On the CPU, the same seed gives the same parameters, by test. On this machine's GPU it did so as well at the one size we measured, and so did a resumed run (f0_pilots.md §11). Two tests pin that size and skip without CUDA. We do not rely on it at other sizes, on other machines or under other drivers.
- The environment itself is deterministic everywhere: the number of threads does not change any array, which a test checks, and ThreadSanitizer runs that test on Linux.
- `lanesim.rl.evaluate` plays whole episodes with the checkpoint at seat 0, with sampled and with greedy actions, against each scripted controller at seat 1, untimed and timed. The episodes begin at 0:00 or from the starts of a held-out book, in order. Two baselines need no checkpoint: the uniform random policy and an agent that always continues. It reports the earned-gold lead per ten minutes and the diagnostics of f0_pilots.md §7, with standard errors over games.
- A scripted controller can only sit at seat 1. From 0:00 the game is an exact mirror, so we do not expect a seat effect, and the random phases are the one asymmetry. A saved start is not symmetric, so a controller's own score on a book needs the mirrored book (`--mirror-book`).
- With `eval_every` the trainer evaluates the policy during the run on `eval_book`, against `eval_controller`, and writes the learning curve. With `pass_line` it stops when two evaluations in a row meet the line (f0_pilots.md §10.1). Each line of the curve also says whether the greedy score has reached a plateau, which stops nothing.
- The evaluations count toward the size above which a run needs `--confirm-long-run`, and `lanesim.rl.evaluate` has the same limit for its own games. A new run refuses a folder that already holds a run. A resumed run first cuts `metrics.jsonl` and `evaluation.jsonl` back to the checkpoint's iteration, and `--resume` refuses any option that it would not apply.

## 7. Parallelism

| Layer | Design | Why |
|---|---|---|
| Games | `VecEnv` owns N games. Each of its threads owns a fixed run of games. | Games share nothing, so there is no lock on any game and results do not depend on the thread count. |
| Python | One `step` call advances every game one environment step and releases the interpreter lock. Observations, masks and rewards are read-only NumPy views of the batch's arrays, with no copy. | No Python loop over games. |
| GPU | One forward pass for all 2N seats per step, one copy of observations to the GPU and of actions back. | S0 measured a fixed cost of about 7 ms per batched decision up to 2,048 agents, so larger batches are nearly free until the update binds. |
| Update | On the GPU, over the stored rollout. | S0 measured the update as the part bound by GPU arithmetic. |

We did not put the engine on the GPU. Design.md §5.2 explains why: branching entity logic, no browser build, and the GPU is already the scarce resource.

## 8. What F0 must show

These criteria are fixed before any training. A missed criterion is a result with a written conclusion. It is never a reason to change a rule or a reward. On 2026-12-28, still before any training, the owner set the rules of minimum necessary compute (D-120, [research_framework.md](research_framework.md) §1.1). They changed the training budgets of B3, C1 and C4 below and no pass line.

### 8.1 Checkpoints A and A.1: the interface

Checkpoint A, reached on 2026-12-27:

| Criterion | State |
|---|---|
| Both seats see a mirrored game identically | Test passes |
| An enemy move is first seen at the step the delay and the phases give | Test passes |
| The reward equals the change in the gold difference and sums to zero | Test passes |
| The view at a cut is the cut game's, and the next view is a new game's | Test passes |
| A controller inside the environment plays the game it plays when driven directly | Test passes, by digest |
| Thread count changes no array | Test passes |
| Each of four deliberate defects (delay, reward, mirror, controller timing) fails its test | Checked by hand once on 2026-12-27 |
| Trainer: a masked choice is never sampled, the probability of an action counts only its verb's heads, GAE against a hand-computed case with a cut, the same seed gives the same parameters, a checkpoint round trip continues identically, a checkpoint under another layout or ruleset is refused, a long run is refused without the owner's flag | Tests pass |

Checkpoint A.1, built on 2026-12-28. It holds what had to come before any long run:

| Criterion | State |
|---|---|
| Saving does not change a run, and a resumed run continues its games (O-63) | Tests pass, for the batch in C++ and in Python and for the trainer |
| An episode begins from the start book's entry and is cut a full length after it. A failed game is refused as a start. | Tests pass |
| Farming opportunity, missed last hits, reward sparsity, dropped units, masked and stale orders are reported per seat | Tests pass. One of them ties the count of deaths in reach to the engine's own rule. |
| A timed controller with no delay and a decision on every tick plays the untimed controller's game | Test passes, by digest |
| The trace decay covers the same game time at every decision interval | Test passes |
| The same seed on this GPU gives the same parameters, and so does a resumed run | Tests pass at one size |
| The interface's cost is measured apart from the engine's (criterion B2) | Built at A.1, and measured at B1 (§10) |
| The training benchmark reaches 1,024 games, behind the owner's flag (criterion B1) | Built at A.1. Measured at B1 (§10). |

### 8.2 Checkpoint B: cost and single-agent learning

| Id | Criterion | Pass line |
|---|---|---|
| B1 | End-to-end training speed, measured by the protocol of §9 | At least 30,000 agent transitions per second in the overnight profile, the bar gate G0a used. Between 10,000 and 30,000 we continue with smaller batches and say so. Below 10,000 we stop and review. |
| B2 | Cost of the interface | Building observations and masks costs less than the tick itself (the roadmap's R0 target): the ratio that `interface` reports is below 1. |
| B3 | Farming alone: seat 1 stands still | Creep score per ten minutes at least that of the scripted last-hitter in the same setting, within the ceiling of pilot P1c and never above two hours per seed. One seed answers whether it is feasible. A claim needs 3 of 3 seeds, and they run only once the first has justified them. The last-hitter is the timed one, by the owner's answer to O-70, with the untimed score printed beside it. |
| B4 | The floor and the ceiling are known | The random policy's creep score, the scripted last-hitter's in both timings, and the count of minions that died within reach, all reported beside B3. That count is not a true ceiling (f0_pilots.md §7). |

### 8.3 Checkpoint C: self-play on the basic-attack lane

| Id | Criterion | Pass line |
|---|---|---|
| C1 | Competence | A positive earned-gold lead per ten minutes against each of the four scripted controllers, with an interval that excludes zero, on one seed for feasibility and on 3 of 3 for a claim. |
| C2 | Exploitability | A fresh attacker trained against the frozen agent for one tenth of its budget leads by less than the agent's own lead over the scripted last-hitter. |
| C3 | No artifact | Each of the audit's exploits is measured in the agent's play: tower-reach dodges per game, deaths taken above the HP share where dying beats recalling, time behind the enemy towers and behind the spawn point, cancelled attacks on the enemy champion. If removing the games that use one changes the sign of C1, the result is reported as an artifact. |
| C4 | Feasibility | A written estimate, from measured speed and the learning curves, of the training hours that the next stage needs, set against the limit of two hours per seed. |

**Result on 2026-12-28, one seed** ([f0_selfplay.md](f0_selfplay.md)). C1 is met by the run that began from the agent of P1b, by a thin margin. C2 was not run, because the owner asked to avoid it unless the result called for it. C3: no exploit carries the result, and kill gold on the pusher is a weakness of that script. C4: §11 and §12 there.

Behaviours are measured and never used as pass lines. They are stated as hypotheses so that they are on record before any agent exists. The first three, H-8 to H-10, did not measure what they named. H-8 compared two numbers that are equal by definition, and the other two can come out positive without the behaviour. Four others replace them (O-71):

- **H-11**, the response to a spent attack, and **H-12**, standing back while the enemy champion is present, replace H-8.
- **H-13**, answering a last hit, replaces H-9.
- **H-14**, choosing the moment of an attack by the minions it would call, replaces H-10.

f0_pilots.md §3 to §6 defines them, with the controls that each metric has to pass first and the outcome we expect. Each is a measure over physical state. None names a strategy in the engine, and none is rewarded.

## 9. Benchmark protocol and pilot plan

### 9.1 The program

`v2/bench/f0_bench.py` has four measurements, a plan and a projection. [v2/bench/README.md](../../v2/bench/README.md) describes each of them and every option.

| Command | What it does |
|---|---|
| `plan` | Runs nothing. Prints every measurement of a full run with its estimated duration, cores and memory. |
| `env` | Simulation ticks and environment steps per second with random allowed actions, over whole ten-minute episodes so that waves and fights are in the timed work, across thread counts, at 64, 256 and 1,024 games |
| `interface` | The same games on one core through the native program `lanesim_env_bench`: the engine alone, the environment, observations and masks, and the copy of a state. Criterion B2 is observations and masks over the engine. |
| `inference` | Agent transitions per second of the policy's forward pass, with the copy of observations to the device and of actions back, on the GPU and the CPU, across batch sizes and at widths 64, 128 and 256 |
| `train` | End-to-end agent transitions per second at 256, 512 and 1,024 games and widths 64, 128 and 256. Each result splits the wall time into environment, inference and update, and gives the peak memory of the process and of the GPU. Then ten minutes of uninterrupted training at the fastest size, to see whether the machine slows as it heats. |
| `all` | The four measurements and the projection |
| `project` | From a results file: agent transitions in 5, 15, 30, 60 and 120 minutes of training. Also what nights of 6, 7 and 8 hours hold, and nights for 10⁸, 10⁹ and 10¹⁰ transitions. |

At full size the training sweep is above 200,000 agent transitions. It refuses to start without `--confirm-long-run`, which only the owner approves. `--widths` and similar options shorten a sweep.

`all --smoke` runs everything at small sizes in about 43 s. It needs `lanesim_env_bench`, which the `clang-release` preset builds. Its numbers prove that the program runs and nothing else.

### 9.2 The protocol

The machine is the owner's working computer, with other programs running. Contention is treated as a source of variance, and the program records it.

1. **Claim first.** Each benchmark has its sentence written before it runs, such as "end-to-end training reaches at least 30,000 agent transitions per second at 1,024 games and width 128".
2. **Snapshot.** Before a run: CPU model and core counts, CPU utilization over one second, available memory, CPU frequency against its maximum, and per GPU its utilization, memory in use, temperature, power draw and throttle reasons. A sampler records the same once a second during the run.
3. **Warm-up, then repeats.** One untimed warm-up, then at least 5 timed repeats. We report the median, the minimum, the maximum and the relative spread, never one number.
4. **Flags.** A run is marked `contended` when background CPU use before it exceeds 15%, or other programs use more than 15% of the CPU during it, or another process holds more than 1.5 GB of GPU memory or 10% of GPU utilization, or the repeats spread by more than 10%. For the soak the spread is taken over the medians of 5 consecutive blocks of its iterations. It is marked `thermal` when the GPU reaches 83 °C or reports a throttle reason, or the CPU frequency falls under 80% of its nominal one. A flagged run is kept and labelled.
5. **Two profiles.** `everyday` uses the physical cores minus two and at most 60% of the free GPU memory, and stands for training while the machine is in use. `overnight` uses every physical core and stands for a dedicated window, in which nobody uses the machine. Every result names its profile, and the two are never mixed in one comparison.
6. **Nothing else is touched.** The program never stops, slows or reprioritizes another process.
7. **Errors are counted.** Failed and refused games, masked and stale orders. The program checks that the timed work happened: ticks advanced by the expected count and digests changed.
8. **The limiter is named.** Each result says what bounds it, from the wall-time split and the sampled utilization. A profiler runs only in a separate run that is not reported as a speed.
9. **No conclusion from one run.** An architectural choice needs the comparison repeated in alternation (A, B, A, B) on two separate occasions, at least one of them unflagged.
10. **Memory guard.** Before each size the program estimates its memory from the shapes of the arrays. A size that needs more than two thirds of what is free is skipped and recorded.

### 9.3 Pilots, in order, each needing the owner's approval of its compute

The learning pilots P1a to P2 are a ladder of their own. f0_pilots.md §10 holds their questions, starts, pass lines, budgets and diagnoses.

| Pilot | Question | Size |
|---|---|---|
| P0 | The benchmarks of §9.1 in both profiles | Done on 2026-12-28, the three pilot settings included: 40 minutes for the everyday profile and 38 for the dedicated one |
| P1a to P1d | The trainer works, then farming beside a wave, then B3 and B4 | f0_pilots.md §10 |
| A1 | Decision interval 1, 2, 4 on the farming task, equal wall time, with the rollout and the trace equal in game seconds (f0_pilots.md §8) | One short run each, within the limit of two hours per seed. Deferred until P1c has learned. |
| A2 | Width 64, 128, 256 and a feed-forward policy on the farming task | Short runs. Deferred, because it optimizes a trainer that has not yet been shown to work. |
| A3 | With and without a derived "dies to one attack" feature, as a measure of what leaving it out costs | Short runs, intervention variant only. First choice if P1b or P1c fails to learn and no defect is found. |
| P2 | C1 to C3: self-play, 3 seeds, half-life 60 s | f0_pilots.md §10 |
| A4 | Half-life 60 s against 300 s in self-play | Within the limit of two hours per seed. Deferred until P2 has shown competence. |

## 10. What F0 costs

### 10.1 Measured at Checkpoint B1

Benchmark P0 ran once in each profile on 2026-12-28: the everyday one while other programs used much of the machine, and the dedicated one on a freed machine. **Criteria B1 and B2 pass.** [decisions.md](decisions.md), under "Measurements", has the full tables, the state of the machine and the limits. The records are in `artifacts/v2/f0/b1_benchmark/`.

| Quantity | Everyday, contended | Dedicated |
|---|---|---|
| Engine alone, one core, ticks per second | 455,000 to 474,000 | 425,000 to 451,000 |
| Environment with observations, one core, native, ticks per second | 356,000 to 383,000 | 333,000 to 364,000 |
| `VecEnv`, ticks per second. One environment step is 4 ticks. | 646,000 to 848,000 at 4 threads | 1,093,000 to 1,238,000 at 6 threads |
| Observations and masks over the engine (criterion B2) | 0.14 to 0.15. Passes in every repeat. | 0.15. Passes in every repeat. |
| Batched decision on the GPU | About 2.2 to 2.4 ms fixed, plus 0.5 to 1.4 µs per row | 2.1 to 2.7 ms up to 2,048 rows at widths 64 and 256, and 5.8 ms at 2,048 rows and width 128 |
| Self-play training at 1,024 games, agent transitions per second at widths 64, 128 and 256 | 113,000, 94,000 and 108,000 | 173,000, 133,000 and 134,000 |
| Training in the settings of P1a, P1b and P1c, 1,024 games, agent transitions per second | 40,000, 70,500 and 58,800 | 43,800, 75,800 and 96,600 |

**The estimates below had the order of the limiters wrong.** They put the update first and the environment last. At 1,024 games and width 128 inference takes 45% to 51% of the time, the environment 28% to 36% and the update 19% to 20%. The parts run one after another, and none of them fills the machine.

### 10.2 The estimates made before the benchmark

These stay on record, to be compared with the measurements. None was a benchmark of the F0 system. Each is labelled with where it came from.

| Quantity | Estimate | Source |
|---|---|---|
| Engine alone, one core | 429,000 ticks per second in the standard game, 209,000 in a crowded fight | Measured at S3 on a machine in use, 7 runs |
| Environment with observations, one thread | Not benchmarked. The smoke runs of the benchmark program, over whole ten-minute episodes of 4 and 8 games on a machine in use, gave medians of 267,000 to 292,000 ticks per second. A run over the first 40 s of games, when the lane is empty, gave 606,000, which shows how much the stretch of the game matters. | Smoke runs on 2026-12-27, flagged contended, not a benchmark |
| Interface beside the engine, one core (criterion B2) | Not benchmarked. A smoke run gave observations and masks at 0.13 to 0.14 of the engine's time, and the whole interface at 0.17 to 0.33 on top of it, by the kind of game. At k = 1 a view is built four times as often, so the first ratio should be about 0.55 there, which is inferred. | Smoke run on 2026-12-28, 3 repeats, flagged contended, not a benchmark |
| Policy forward pass | About 7 ms per batched decision up to 2,048 seats | Measured at S0 on synthetic observations of 768 values |
| Update | 450,000 sample-epochs per second at width 256, 911,000 at width 128 | Measured at S0 |
| End to end with a toy engine | 90,200 samples per second | Measured at S0 |
| End to end at F0 | 40,000 to 90,000 agent transitions per second overnight, less in the everyday profile | Inferred from the rows above |
| Memory per game | About 68 KB at d = 5: the game's state, six stored states of 8.5 KB each, and 8 KB of rows in the batch's arrays | Computed from the shapes of the arrays (`env_bytes` in `f0_bench.py`) |
| Saved games in a checkpoint | About 61 MB for 1,024 games before compression | Computed, 59,884 bytes per game |
| Rollout on the GPU, 2,048 seats × 64 steps | About 260 MB of observations | Arithmetic |

Expected limiters, in order: the update's GPU arithmetic, then the fixed cost of each batched forward pass, then the environment. The environment should not bind at four or more threads, because 60,000 transitions per second at k = 4 needs 120,000 ticks per second across all threads. That ordering was an inference from S0, and benchmark P0 did not confirm it.

### 10.3 What a run can hold

Two hours of self-play at 1,024 games and width 128 hold about 6.8 × 10⁸ agent transitions at the everyday speed and 9.6 × 10⁸ at the dedicated one. Decisions.md has the table for 5 to 120 minutes in each setting. These figures leave out the evaluations.

For scale, Honor of Kings Arena reports about 2 × 10⁹ samples for PPO to beat a scripted baseline in a full 1v1 game with abilities and shaped rewards. F0 is far smaller and its reward is sparser, so that figure is an upper landmark and not a forecast.

Later stages raise the cost in three known ways: more entities per tick, a wider observation, and longer credit. The fidelity loop of the roadmap measures each at every stage, so the question "how much fidelity can this machine train" gets a measured answer per stage and not an assumption.

## 11. What is built

| Part | Where | State |
|---|---|---|
| Observation, mask, action decoding | `v2/engine/env/observation.{hpp,cpp}`, `layout.hpp` | Built. Compiles for the browser too. |
| One game with delay, phases, reward, starts, cuts and counts | `v2/engine/env/lane_env.{hpp,cpp}` | Built |
| The batch with threads and snapshots | `v2/engine/env/vec_env.{hpp,cpp}` | Built, native only |
| Python class | `lanesim.VecEnv` in `v2/bindings/python/module.cpp` | Built |
| Start books as files | `v2/python/lanesim/start_book.py` | Built |
| C++ tests | `v2/engine/tests/test_env.cpp`, `test_vec_env.cpp` | 32 test cases. The 8 of the batch run natively only, the others in every preset. |
| Policy and critic, PPO, collector, diagnostics, checkpoints, training and evaluation commands | `v2/python/lanesim/rl/` | Built. 42 tests at tiny sizes, two of them on the GPU. The longest run has 266 iterations and 34.9 million agent transitions: pilot P1b, which passed (f0_pilots.md §10.10). |
| Python tests of the batch | `v2/tests/test_vec_env.py` | 20 tests |
| Start books of the pilots, and the checks behind the pilot plan | `v2/studies/f0_pilots/` | Built. 18 books, written to `runs/v2/f0_pilots/books`, outside git. |
| Benchmark program | `v2/bench/`, with the native part in `v2/apps/env_bench.cpp` | Built, with 9 tests in `v2/tests/test_bench.py`. Both profiles have run at full size. |
| Acceptance script | `v2/tools/accept_f0.sh` | Runs every S3 check and the new ones |

Not built, on purpose: the viewer's display of an agent's view, the antisymmetric critic, the search for the best achievable creep score, and any ability.

### Known limits at Checkpoint A.1

- **Nothing records a game tick by tick for the behaviour metrics.** H-11 to H-14 need every timer and every minion's target on every tick, and `VecEnv` gives views and counts. A recorder for evaluation games has to be built before Checkpoint C.
- **A saved batch belongs to one build on one machine.** The bytes are in that build's memory layout. The header refuses another mechanics version, ruleset, state size, configuration or start book. It holds no name of the compiler or the machine, so carrying a checkpoint to another platform is untested.
- **The reach rule is written twice.** The count of deaths in reach repeats the test of `champion_attacks`, because the engine's own is private to `combat.cpp`. A test compares the two at 401 distances for each kind of minion and fails if one changes alone.
- **A random draw does not cover a start book evenly.** Each episode draws its start independently, so a short run repeats some starts and misses others. An evaluation reads its book in order for that reason.
- **A timed controller is not an agent's equal in information.** It sees its own champion late, and it still sees every unit on the lane. Nobody has retuned it for the delay (f0_pilots.md §9).
- **The default training sweep does not describe the pilots.** It has a controller at seat 1 in a quarter of the games and ten-minute episodes. The pilots P1a to P1d have a controller in every game, and two of them have short episodes. Measure a pilot with its own start book, episode length and controller share, as Checkpoint B1 did.
- **Short episodes slow the update.** The recurrent sequence is cut at every step in which some game of the batch ends. With 1,024 rows the update took 0.88 s with a cut at every step and 0.30 s with none (`v2/bench/update_cuts.py`).
- **Greedy evaluation from 0:00 has few distinct games.** The game is deterministic, so against a scripted controller a greedy policy plays at most four different games, one per phase. Its standard error understates the uncertainty. A held-out start book gives one game per start. Checkpoint C needs a book for the whole lane, which is not built yet.
- **The `contended` flag reads the desktop as GPU load.** The idle card reports about 27% utilization at 20 W, above the flag's limit of 10%, so nearly every dedicated measurement is flagged. A limit on power or on the clock would tell the two apart. It is not changed, because the data that suggest it are the data it would judge.
- **A GRU step's cost on the GPU does not follow its width.** Width 128 costs more per step than 64 and 256 (`v2/bench/width_check.py`). Measure a width before choosing it for speed.
- **A short episode does not fit the rule for cuts.** The trainer credits the critic's value at a cut. In pilot P1a, with episodes of 5 s and a half-life of 60 s, that value grew without correction and the policy stopped taking gold (f0_pilots.md §10.9). `--time-limit-is-terminal` credits nothing at a time limit, for a task that is over there. It is off by default, and only P1a uses it (D-128).
- **The machine reader is tested on this machine only.** `psutil` is not installed, so the benchmark program reads the CPU's load and clock from the Windows performance counters. The `psutil` path and the paths for other systems have not run. A test raises the thermal flag from made-up readings, and no real run has raised it.
- **One optimizer serves both networks**, and the entropy bonus is constant. Design.md §14.1 plans an annealed entropy. Both are trainer settings to revisit at pilot P1c.
- **GPU determinism is tested at one size only** (§6.2).
- **A checkpoint's commit can be stale.** It stores the commit of the tree, with no mark for uncommitted changes, and it does not check the observation's scale constants at load. Run from a clean tree.
- **The delay test watches one field.** It proves when the enemy champion's position is seen. No test yet proves that minions, towers and projectiles are read from the delayed state and not the present one, though one function builds all of them from the same argument.
