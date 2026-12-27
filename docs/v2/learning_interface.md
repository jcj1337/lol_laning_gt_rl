# The learning interface and the F0 plan

Status: F0 Checkpoint A, 2026-12-27. The interface, a small trainer and a benchmark program are built and pass their tests. No benchmark beyond a smoke run and no training has run. Everything marked provisional waits for the owner's review at this checkpoint.

This page says how a learning agent meets the S3 engine, why each choice was made, how we will measure cost, and what F0 must show. [design.md](design.md) §12 to §14 hold the earlier plan this page builds on. Where the two differ, this page says so. Decisions are in [decisions.md](decisions.md) under D-90 to D-101.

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

V2 is a two-player zero-sum game with partial and delayed observation. At F0 it is the S3 engine unchanged: movement, basic attacks, farming, minion and tower aggro, death and recall.

- The **state** is the engine state. The transition is deterministic.
- Every k ticks each seat chooses one **action**, which stands for at most one order.
- Each seat receives an **observation** built from a state d ticks old and from its own present timers (§3).
- The **reward** to a seat for a step is the change in its earned gold minus the change in the enemy's, divided by 100. The two rewards of a game sum to zero.
- An **episode** is cut at a fixed tick. The game is not over at the cut, so a learner bootstraps from the value of the view at the cut (design.md §13.3).

The environment is `lanesim.VecEnv`, written in C++ in `v2/engine/env` beside the core. The core is untouched: the mechanics version, the golden digests and the replays are what they were.

## 3. What an agent sees

### 3.1 Layout

An observation is 485 numbers in eight sections. Each section is a number of rows of equal width, so a later encoder can read the same vector as a table of entities. Positions are relative to the observer's own champion and reflected for team 1, so both seats see their own base at negative x and one network plays both. A test checks that team 1's view of a mirrored game equals team 0's view of the game, value for value.

| Section | Rows × width | As of | Contents |
|---|---|---|---|
| `clock` | 1 × 2 | now | Game time, time until the next wave spawns |
| `private` | 1 × 12 | now | Own gold, progress to the next level, seconds until the next attack may begin, own order (four flags), winding up, windup time left, recall time left, alive, respawn time left |
| `self` | 1 × 7 | delayed | Own position in the field, HP share, maximum HP, level, attack damage, creep score |
| `enemy_champion` | 1 × 12 | delayed | Alive, relative position, HP share, maximum HP, level, attack damage, creep score, winding up, winding up at us, recalling, respawn time left |
| `towers` | 4 × 6 | delayed | Own outer, own inner, enemy outer, enemy inner: alive, relative position, HP share, aiming at a champion, winding up |
| `ally_minions` | 16 × 10 | delayed | The 16 nearest: present, kind (three flags), relative position, HP share, HP, winding up, aiming at a champion |
| `enemy_minions` | 16 × 10 | delayed | The same. Row i is choice i of the unit head. |
| `projectiles` | 12 × 9 | delayed | The 12 nearest shots in flight: present, relative position, fired by the enemy, source (four flags), aimed at us |

`lanesim.obs_sections()` returns this table from the code, and a checkpoint stores it, so a trained network cannot be loaded under a different layout.

### 3.2 What is left out, and why

- **The enemy's private state.** Its gold, its order, its attack timer and where it is walking to are not shown. A player of the reference game cannot see them either. An agent that wants the enemy's attack timer must remember when it saw the windup.
- **Minion internals.** Which unit a minion targets is shown only as "aiming at a champion", which a player sees. Retarget timers and the call-for-help timer are not shown.
- **Derived tactical features.** There is no "this minion dies to one attack" flag, no wave count, no "inside tower range" flag and no distance-to-attack-range feature. The agent gets HP and its own attack damage in the same unit and must learn the comparison. This follows the project's rule that the simulator supplies causes and not strategies. It costs learning speed, which F0 measures (§9, the ablation A3).
- **Units beyond the caps.** A 17th minion of a team and a 13th projectile are not shown. The standard game peaks at 13 minions per team, and a stacked wave can exceed 16. The caps are provisional (P-11).

Sight is not modelled at F0, because the isolated lane has no brush and no fog. It arrives with F5.

### 3.3 Delay and reaction time

A seat's order takes effect at tick t = T + φ, where T is the first tick of the environment step and φ is the seat's phase, drawn once per episode from 0 to min(k, d + 1) − 1. The phase cannot exceed the delay, because the view is built at tick T. The delayed sections show the game as it was at tick t − d. The `clock` and `private` sections show tick T.

It follows that the time from the tick an enemy order takes effect to the tick our answering order takes effect is between d + 1 and d + k ticks. At d = 5 and k = 4 that is 6 to 9 ticks, 200 to 300 ms. A test pins this for the phase pairs it draws. Design.md §12.1 states 5 to 8 ticks for the same rule, because it counts from the tick the enemy's move becomes visible in the state.

That bound holds for what the delayed sections show. The `private` section is not delayed, and two of its fields move at once when the enemy acts: damage ends a recall, and the death of an attacked unit ends an Attack order. Own gold also rises a step before the delayed creep score does. An agent can therefore learn that it was hit, or that its target died, up to d ticks sooner than it sees why. A player of the reference game knows the same things about its own champion without delay, so we keep it, and record it as a known channel (D-96).

Two departures from design.md §12.2, both to keep one batched step simple:

- The `private` section and the action mask are as of tick T, not T + φ. They can be up to k − 1 ticks stale, and they hold only the seat's own state.
- The environment keeps the last d + 1 whole states per game in place of a buffer of visible features. That costs about 51 KB per game and one 8.5 KB copy per tick, and makes the delay rule a single array index.

The phases are a function of the seed, the game's index in the batch and the episode's number. No action changes any random draw, which the repository's determinism rule requires.

### 3.4 Why a delay at all

The exploit audit measured what unlimited reaction buys ([s3_closeout.md](s3_closeout.md) §5, finding 3): stepping out of a tower's reach between an attack's launch and its landing works at depth only with an order on every tick. A fixed delay from human reaction data, chosen before any training, bounds that class of behaviour without choosing a strategy. It does not remove it: finding 1 still works at shallow depth at any interval.

## 4. What an agent does

### 4.1 Action heads

An action is one choice in each of four heads. Only the heads its verb uses are read, and only those count in the action's probability.

| Head | Choices | Used by |
|---|---|---|
| Verb | Continue, Stop, Move, Attack, Recall | always |
| Direction | 16, relative to the observer | Move |
| Distance | 50, 150, 400, 1,000 units | Move |
| Unit | The 16 enemy minion rows, the enemy champion, the enemy tower that can be attacked | Attack |

Continue issues nothing, so the current order carries on. A Move leads to a point measured from where the champion stands when the order takes effect, pulled back inside the field. These are the engine's own four orders: the interface adds no order that executes a tactic.

### 4.2 The mask and orders that arrive too late

The mask has one byte per verb and one per unit choice. A dead champion can only Continue. Attack is allowed when the observation shows at least one unit.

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

The advantage estimate is GAE with λ = 0.95, which averages over about 20 decisions, 2.7 s. That is a property of the estimator and not of the objective.

With a symmetric zero-sum game the value of a state for one seat is minus its value for the other. A critic that is antisymmetric by construction is an option we record and do not build yet.

## 6. Training design

Nothing here is new: it is design.md §14 with the parts F0 needs. The trainer is `lanesim.rl`, in Python with PyTorch.

- **PPO with one shared policy in self-play.** Both seats of a game are rows of one batch.
- **A recurrent policy and a separate recurrent critic.** A GRU each, with no shared layers. V1 measured that a shared trunk starved the critic. Memory is needed at F0 only to bridge the delay and to time the enemy's attack. Its width is a benchmark variable.
- **Hidden states are carried across rollouts and reset when an episode is cut.** The update runs backpropagation through the stored rollout.
- **Scripted opponents in a share of the games.** Seat 1 of those games is played by a controller inside the environment, on every tick. Those seats give no transitions. The share is a reported hyperparameter and starts at 0 for pure self-play pilots.
- **Truncation.** The value target at a cut bootstraps from the critic's value of the view at the cut, which the environment returns apart from the next episode's first view. A test checks that it is the cut game's view.
- **A failed game** is counted and treated as a cut. Its last step still pays the gold earned in the ticks before the failure, and the failure itself pays nothing.
- **Staggered first episodes.** Every game starts at 0:00, so without a correction all games of a batch are at the same game time and one rollout holds a few seconds of one stretch of the game. The trainer therefore asks the environment to cut each game's first episode early, at one of 64 evenly spaced points fixed by a scramble of the seed and the game's index. From then on a batch of 64 or more games is spread over the whole episode at every step, and so is any group of neighbouring games in it. A smaller batch covers only part. The short first episodes are trained on and left out of the reported episode averages.

### 6.1 Is PPO self-play likely to work here?

The case for: OpenAI Five and Tencent's 1v1 system used this method on far larger games, V1 trained with it, and the S0 spike measured 90,200 samples per second with a toy engine inside the loop on this GPU. F0's game is small: one champion each, four orders, no abilities.

The risks, each with the check that would show it:

| Risk | Check |
|---|---|
| The mirror game: one deterministic policy against itself from a symmetric start produces no lead and no asymmetry to learn from (design.md §4.7). | The random phases already break exact symmetry. Evaluation uses sampled actions, scripted opponents and imbalanced starts. |
| Cycling: self-play has no convergence guarantee in a zero-sum game. | A fresh attacker trained against the frozen agent for a fixed budget. Its lead is the exploitability we report. |
| Sparse reward early: a random policy rarely lands a last hit. | Measured first, as the floor of §8: creep score of the random policy. If it is zero, the first curriculum step is a start beside the wave, not a shaped reward. |
| A learned artifact: one of the exploits of s3_closeout.md §5 carries the lead. | The detectors of §8.3, run on every trained agent before any other reading. |

### 6.2 Reproducibility, evaluation and checkpoints

- A run is defined by a commit, a ruleset hash, a mechanics version, an observation layout, a configuration and a seed. A checkpoint stores all of them with both networks, the optimizer, the return normalizer, the counters and the random generators' states. Loading under a different ruleset, mechanics version or layout is refused.
- On the CPU, the same seed gives the same parameters, and "train two iterations" equals "train one, save, load, train one". Tests check both. On the GPU we expect the same on this machine and do not rely on it across machines.
- The environment itself is deterministic everywhere: the number of threads does not change any array, which a test checks, and ThreadSanitizer runs that test on Linux.
- Evaluation plays a checkpoint at seat 0 against each scripted controller at seat 1, with sampled and with greedy actions, and reports the earned-gold lead per ten minutes with its standard error. The scripted controller can only sit at seat 1. The game is an exact mirror, so we do not expect a seat effect, and the random phases are the one asymmetry.

## 7. Parallelism

| Layer | Design | Why |
|---|---|---|
| Games | `VecEnv` owns N games. Each of its threads owns a fixed run of games. | Games share nothing, so there is no lock on any game and results do not depend on the thread count. |
| Python | One `step` call advances every game one environment step and releases the interpreter lock. Observations, masks and rewards are read-only NumPy views of the batch's arrays, with no copy. | No Python loop over games. |
| GPU | One forward pass for all 2N seats per step, one copy of observations to the GPU and of actions back. | S0 measured a fixed cost of about 7 ms per batched decision up to 2,048 agents, so larger batches are nearly free until the update binds. |
| Update | On the GPU, over the stored rollout. | S0 measured the update as the part bound by GPU arithmetic. |

We did not put the engine on the GPU. Design.md §5.2 explains why: branching entity logic, no browser build, and the GPU is already the scarce resource.

## 8. What F0 must show

These criteria are fixed now, before any training. A missed criterion is a result with a written conclusion. It is never a reason to change a rule or a reward.

### 8.1 Checkpoint A: the interface (this checkpoint)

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

### 8.2 Checkpoint B: cost and single-agent learning

| Id | Criterion | Pass line |
|---|---|---|
| B1 | End-to-end training speed, measured by the protocol of §9 | At least 30,000 agent transitions per second in the overnight profile, the bar gate G0a used. Between 10,000 and 30,000 we continue with smaller batches and say so. Below 10,000 we stop and review. |
| B2 | Cost of the interface | Building observations costs less than the tick itself (the roadmap's R0 target). |
| B3 | Farming alone: seat 1 stands still | In at most one night of training, creep score per ten minutes at least that of the scripted last-hitter in the same setting, on 3 of 3 seeds. |
| B4 | The floor and the ceiling are known | The random policy's creep score, the scripted last-hitter's, and the count of minions that died within reach, all reported beside B3. |

### 8.3 Checkpoint C: self-play on the basic-attack lane

| Id | Criterion | Pass line |
|---|---|---|
| C1 | Competence | A positive earned-gold lead per ten minutes against each of the four scripted controllers, with an interval that excludes zero, on 3 of 3 seeds. |
| C2 | Exploitability | A fresh attacker trained against the frozen agent for one tenth of its budget leads by less than the agent's own lead over the scripted last-hitter. |
| C3 | No artifact | Each of the audit's exploits is measured in the agent's play: tower-reach dodges per game, deaths taken above the HP share where dying beats recalling, time behind the enemy towers and behind the spawn point, cancelled attacks on the enemy champion. If removing the games that use one changes the sign of C1, the result is reported as an artifact. |
| C4 | Feasibility | A written estimate, from measured speed and the learning curves, of the nights each later stage needs. |

Behaviours are measured and never used as pass lines. They are stated here as hypotheses so that they are on record before any agent exists (H-8 to H-10 in decisions.md):

- **Spacing (H-8).** Against the scripted last-hitter, a self-play agent spends more of its time between its own attack range and the enemy's attack range plus one decision of walking than the scripted last-hitter does.
- **Trading on the enemy's last hit (H-9).** The agent attacks the enemy champion more often per second while the enemy is winding up on a minion than while the enemy is idle.
- **Aggro management (H-10).** HP lost to minions per attack on the enemy champion falls during training.

Each is a count over physical state. None names a strategy in the engine, and none is rewarded.

## 9. Benchmark protocol and pilot plan

### 9.1 The program

`v2/bench/f0_bench.py` has four measurements and a projection.

| Command | Measures |
|---|---|
| `env` | Simulation ticks and environment steps per second with random allowed actions, over whole ten-minute episodes so that waves and fights are in the timed work, across thread counts and batch sizes |
| `inference` | Agent transitions per second of the policy's forward pass, with the copy of observations to the device and of actions back, across batch sizes and widths |
| `train` | End-to-end agent transitions per second, with wall time split into environment, inference and update, peak memory of the process and of the GPU |
| `project` | From a results file: agent transitions and game-hours per 7-hour night, and nights for 10⁸, 10⁹ and 10¹⁰ transitions |

`--smoke` runs each for a few seconds at small sizes. That is the only mode run so far.

### 9.2 The protocol

The machine is the owner's working computer, with other programs running. Contention is treated as a source of variance, and the program records it.

1. **Claim first.** Each benchmark has its sentence written before it runs, such as "end-to-end training reaches at least 30,000 agent transitions per second at 1,024 games and width 128".
2. **Snapshot.** Before a run: CPU model and core counts, CPU utilization over one second, available memory, CPU frequency against its maximum, and per GPU its utilization, memory in use, temperature, power draw and throttle reasons. A sampler records the same once a second during the run.
3. **Warm-up, then repeats.** One untimed warm-up, then at least 5 timed repeats. We report the median, the minimum, the maximum and the relative spread, never one number.
4. **Flags.** A run is marked `contended` when background CPU use before it exceeds 15%, or another process holds more than 1.5 GB of GPU memory or 10% of GPU utilization, or the repeats spread by more than 10%. It is marked `thermal` when the GPU reaches 83 °C or reports a throttle reason, or the CPU frequency falls under 80% of its maximum. A flagged run is kept and labelled.
5. **Two profiles.** `everyday` uses the physical cores minus two and at most 60% of the free GPU memory, and stands for training while the machine is in use. `overnight` uses every physical core and stands for a dedicated 6 to 8 hour window. Every result names its profile, and the two are never mixed in one comparison.
6. **Nothing else is touched.** The program never stops, slows or reprioritizes another process.
7. **Errors are counted.** Failed and refused games, masked and stale orders. The program checks that the timed work happened: ticks advanced by the expected count and digests changed.
8. **The limiter is named.** Each result says what bounds it, from the wall-time split and the sampled utilization. A profiler runs only in a separate run that is not reported as a speed.
9. **No conclusion from one run.** An architectural choice needs the comparison repeated in alternation (A, B, A, B) on two separate occasions, at least one of them unflagged.

### 9.3 Pilots, in order, each needing the owner's approval of its compute

| Pilot | Question | Size |
|---|---|---|
| P0 | The benchmarks of §9.1 in both profiles | One to two hours of machine time. The training benchmark must first be allowed larger batches: see the known limits. |
| P1 | B3 and B4: farming alone, 3 seeds | Up to one night each |
| A1 | Decision interval 1, 2, 4 on the farming task, equal wall time | 3 short runs, then one night |
| A2 | Width 64, 128, 256 and a feed-forward policy on the farming task | Short runs |
| A3 | With and without a derived "dies to one attack" feature, as a measure of what leaving it out costs | Short runs, intervention variant only |
| P2 | C1 to C3: self-play, 3 seeds, half-life 60 s | One night each |
| A4 | Half-life 60 s against 300 s in self-play | One night each |

## 10. Preliminary cost estimates

None of these is a measurement of the F0 system. Each is labelled with where it comes from.

| Quantity | Estimate | Source |
|---|---|---|
| Engine alone, one core | 429,000 ticks per second in the standard game, 209,000 in a crowded fight | Measured at S3 on a machine in use, 7 runs |
| Environment with observations, one thread | Not benchmarked. The smoke runs of the benchmark program, over whole ten-minute episodes of 4 and 8 games on a machine in use, gave medians of 267,000 to 292,000 ticks per second. A run over the first 40 s of games, when the lane is empty, gave 606,000, which shows how much the stretch of the game matters. | Smoke runs on 2026-12-27, flagged contended, not a benchmark |
| Policy forward pass | About 7 ms per batched decision up to 2,048 seats | Measured at S0 on synthetic observations of 768 values |
| Update | 450,000 sample-epochs per second at width 256, 911,000 at width 128 | Measured at S0 |
| End to end with a toy engine | 90,200 samples per second | Measured at S0 |
| End to end at F0 | 40,000 to 90,000 agent transitions per second overnight, less in the everyday profile | Inferred from the rows above |
| Memory per game | About 100 KB: six stored states of 8.5 KB, the game, and its rows of the batch arrays | Inferred from the type sizes |
| Rollout on the GPU, 2,048 seats × 64 steps | About 260 MB of observations | Arithmetic |

Expected limiters, in order: the update's GPU arithmetic, then the fixed cost of each batched forward pass, then the environment. The environment should not bind at four or more threads, because 60,000 transitions per second at k = 4 needs 120,000 ticks per second across all threads. That ordering is an inference from S0. Benchmark P0 exists to test it.

What a night buys, as arithmetic on two assumed speeds:

| Speed | Agent transitions in 7 hours | Ten-minute self-play games | Game time |
|---|---|---|---|
| 30,000 per second | 7.6 × 10⁸ | 84,000 | 14,000 hours |
| 60,000 per second | 1.5 × 10⁹ | 168,000 | 28,000 hours |

For scale, Honor of Kings Arena reports about 2 × 10⁹ samples for PPO to beat a scripted baseline in a full 1v1 game with abilities and shaped rewards. F0 is far smaller and its reward is sparser, so that figure is an upper landmark and not a forecast.

Later stages raise the cost in three known ways: more entities per tick, a wider observation, and longer credit. The fidelity loop of the roadmap measures each at every stage, so the question "how much fidelity can this machine train" gets a measured answer per stage and not an assumption.

## 11. What is built

| Part | Where | State |
|---|---|---|
| Observation, mask, action decoding | `v2/engine/env/observation.{hpp,cpp}`, `layout.hpp` | Built. Compiles for the browser too. |
| One game with delay, phases, reward, cuts | `v2/engine/env/lane_env.{hpp,cpp}` | Built |
| The batch with threads | `v2/engine/env/vec_env.{hpp,cpp}` | Built, native only |
| Python class | `lanesim.VecEnv` in `v2/bindings/python/module.cpp` | Built |
| C++ tests | `v2/engine/tests/test_env.cpp`, `test_vec_env.cpp` | 17 test cases, in every preset |
| Policy and critic, PPO, collector, checkpoints, training and evaluation commands | `v2/python/lanesim/rl/` | Built. 14 tests on the CPU at tiny sizes. No run longer than four iterations exists, so nothing is known yet about whether it learns. |
| Python tests of the batch | `v2/tests/test_vec_env.py` | 11 tests |
| Benchmark program | `v2/bench/` | Built. Smoke mode run only. |
| Acceptance script | `v2/tools/accept_f0.sh` | Runs every S3 check and the new ones |

Not built, on purpose: the viewer's display of an agent's view, start-state variation, the antisymmetric critic, the search for the best achievable creep score, and any ability.

### Known limits at Checkpoint A

- **Every checkpoint restarts the games, in an unbroken run too.** The batch of games cannot be saved, so a checkpoint holds the networks, the optimizer, the counters and the random generators, and after it the games begin again at 0:00 with staggered first episodes. That is what makes "train N" equal "train k, save, load, train N − k", which a test pins. Its price is that no game grows older than the time between two checkpoints: at the defaults an iteration is 256 ticks and an episode 18,000, so with a checkpoint every 70 iterations or fewer no game reaches minute 10. The default saves only at the end, and a crash then loses the run. Saving the games with the checkpoint removes all of this. **It must be built before pilot P1** (O-63).
- **The training benchmark cannot yet test criterion B1.** It trains 128 games, which is 224 agent rows. The trainer's guard refuses the larger batches B1 names, and the benchmark has no way to pass the owner's approval on. At 224 rows the fixed cost of a forward pass alone caps the speed near the pass line. Before P0 the benchmark needs a sweep over 256, 512 and 1,024 games behind the same flag as the trainer.
- **Greedy evaluation has few distinct games.** The game is deterministic, so against a scripted controller a greedy policy plays at most four different games, one per phase. Its standard error understates the uncertainty. Start-state variation (O-14) is the remedy, and it is needed before Checkpoint C.
- **The machine reader is tested on this machine only.** `psutil` is not installed, so the benchmark program reads CPU load from the Windows performance counter. The `psutil` path, the paths for other systems and the thermal flag have not fired in a test.
- **One optimizer serves both networks**, and the entropy bonus is constant. Design.md §14.1 plans an annealed entropy. Both are trainer settings to revisit at pilot P1.
- **GPU determinism is not tested.** The seed tests run on the CPU.
- **A checkpoint's commit can be stale.** It stores the commit of the tree, with no mark for uncommitted changes, and it does not check the observation's scale constants at load. Run from a clean tree.
- **The delay test watches one field.** It proves when the enemy champion's position is seen. No test yet proves that minions, towers and projectiles are read from the delayed state and not the present one, though one function builds all of them from the same argument.
