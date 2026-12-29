# V2 design specification

Status: proposed, 2026-12-12. Stage S1 (2026-12-14) implemented the first part of §5: the state layout, the tick pipeline with four of its phases, rulesets, snapshots, digests and replays. Where S1 departs from the text below, the paragraph says so and names the decision. Stage S2 (2026-12-14) implemented the minion and tower parts of §6 to §8: lane positions from the game's map data, minion stats with upgrades, target selection, basic attacks with windups and homing missiles, collected damage with the last-hit grace, soft separation, and towers that shoot minions (decisions D-59 to D-72). Where S2 departs from or sharpens the text, a sentence beginning "As built at S2" says so. Stage S3 (2026-12-15) implemented the champion with basic attacks only (step C0 of §9.4) and the parts of §5 to §10 that need it (decisions D-75 to D-88, and D-89 for the answers to its independent audit). They are orders, attacks that can be cancelled, kill credit, minion gold and experience, levels, death, recall, the fountain, the call for help, towers that shoot champions, and scripted controllers. A paragraph beginning "As built at S3" marks each place, and says so where S3 moved a proposed part to a later stage. The rest is not implemented. Two independent agent reviews (one scientific, one engineering) were applied on the same day. The owner then reviewed the specification, agreed with the overall direction, and chose C++20 for the engine in place of Rust (decision D-40), which changed §5.1, §5.2, §5.3, §5.5 and §5.7. On 2026-12-14 the owner agreed D-35 and D-41 to D-46 and answered O-17 in part, O-20 and O-21 (decisions.md). The other recommendations still await the owner's item-by-item answers.

Diagrams for this document are in [architecture.md](architecture.md): the system, the tick pipeline, the state, the minion and champion state machines, observation delay, the economy, and the learning loop.

V2 is the second-generation simulator of this project. It replaces V1's turn-based lane game with a real-time, two-dimensional simulation of a 1v1 mid lane in which minions, towers, projectiles and champions are individual entities. This document says what V2 models, why, and how we will know that it works. [roadmap.md](roadmap.md) says in what order we build it. [decisions.md](decisions.md) lists every decision with its status. [reference_mechanics.md](reference_mechanics.md) holds the reference-game values and their sources.

In these documents "V2" always means this simulator. The Phase 1 preset `GameConfig.v2()` in `lanegame` is an unrelated farming revision of the exact game.

Each statement in this document is one of four kinds, and the text says which when it matters.

- A **reference fact** describes League of Legends. Its source is in reference_mechanics.md.
- A **modelling decision** says what V2 includes, simplifies or leaves out.
- An **engineering decision** says how we build it.
- A **hypothesis** is something we expect and will test.

## 1. The research question and what V2 can claim

The question is unchanged. Can reinforcement learning agents rediscover established laning strategies through self-play, given a mechanically grounded game and an economic objective?

V1 answered a weaker form of it. Its agents learned state-dependent wave management, selective trading and recall timing. The audit of 2026-12-10 then showed how much of that the environment supplied:

- The engine computed the right amount of wave damage for Thin and Slow Push.
- Hold, Yield, Safe and Trade moved, chased and evaded for the agent.
- We adopted the economy preset because it cut the share of Shove in learned play from 70–75% to 31–34%.
- No behaviour was predicted first and confirmed later. The one held-out behaviour, concession, failed.

V2 exists to remove that objection. A V2 result should survive the question "did the simulator hand the agent this strategy?"

That goal sets a limit on what V2 can claim. A strategy counts as rediscovered only if the causes that produce it in League are present in the simulator. V2 leaves out Flash, Teleport, runes, potions, the jungle, roaming and champion matchups. A finding about wave states can transfer. A finding about recall timing transfers only in part, because League's recall timing depends on Teleport. Every finding in V2 will name the excluded systems it depends on.

One limit deserves its own warning. In League, freezing is strongest in the long side lanes, and its main punishment for the frozen-against player is the enemy jungler. V2's lane is the short mid lane with no jungle. If agents do not freeze in V2, that may be correct play. The owner's judgment on which strategies a 1v1 mid lane without a jungle really shows is an input the plan needs before the first campaign (open question O-17).

## 2. What V1 taught

### 2.1 Abstractions V2 removes

The left column is what V1's engine did. The right column is the cause V2 simulates instead.

| V1 abstraction (model.md section) | V2 cause |
|---|---|
| Thin and Slow Push compute the damage that leaves the wave at a target strength (§3.1, §4.5) | The champion attacks one minion at a time. The wave state follows from which minions die and when. |
| Hold, Yield, Safe and Trade place the champion, chase, and evade automatically (§5.2, §6.1) | The agent issues move, attack and cast commands. Position is a point in the plane. |
| A wave is an 8-HP packet whose firepower follows a half-wave law (§4.1–§4.4) | Each minion has its own HP, attack timer, target and position. |
| Farm collection rates of 0.9, 0.8, and 0.6 down to 0 by cell and behaviour (§5.1, §5.3) | Gold goes to the champion that lands the killing hit. |
| A trade is a hit roll with a 0.8 farm factor (§6.2) | Damage happens when an attack or a spell geometrically hits. A champion that trades is not last-hitting, and that is the whole cost. |
| Gank probability reads the action name (§6.4) | No jungle at first. Later, a gank is a simulated arrival (§17). |
| Nine minion cells and five champion cells, about 15 s per turn (§0.1, §0.2) | Continuous coordinates, 30 ticks per second. |
| Ten chance draws per turn | No chance events in the isolated lane, apart from one draw per game for decision timing (§12.1). |

### 2.2 Lessons V2 keeps

1. **Determinism is a contract.** The same initial state, actions and seed give a bit-identical game, and tests enforce it.
2. **Paired comparisons on common random numbers**, with seeds as the statistical unit.
3. **Pre-registration with an amendment chain** for every campaign. An inconclusive result stays inconclusive.
4. **Counterfactual branches from restorable states** measure whether a behaviour pays.
5. **Attackers bound exploitability from below.** V1's play sat far from equilibrium (argmax play beat its own sampled play by +1.97), so V2 reports that gap for every campaign and budgets one training arm that targets equilibrium (§14.1).
6. **Negative controls.** In V1 a random policy passed the wave-management and trading tests. Every V2 behaviour test must fail a set of control policies before it counts (§15.2).
7. **Predictions come before training.** V2 writes down the expected behaviours and their detectors before any self-play on the lane, with held-out behaviours.
8. **Play never tunes mechanics.** V1 broke this rule with learned play and with scripted play. §3 turns it into a rule that can be checked by date.
9. **The continuing-time objective.** No terminal state, truncation with a bootstrapped value, and the end of the lane phase as an evaluation checkpoint (decision of 2026-10-17).
10. **Watch the critic.** V1's value loss was about 0.003 beside an entropy term near 0.05, and the gradient norm exceeded the clip in every update. V2 normalizes value targets and tracks explained variance from the first run.

### 2.3 What V1 did well that V2 gives up

V1 could solve small games exactly and compare learned play with the equilibrium. V2 cannot. Two weaker substitutes replace it: small tasks whose optimum a search computes (§14.4), and a search over coarse wave plans on engine snapshots (§15.1). V1 remains in the repository as the exact reference.

## 3. Design rules

These rules turn the design philosophy into checks a reviewer can apply.

1. **Mechanics read physical state only.** A transition rule may read positions, timers, HP and other entity state. It may not read a command's name or infer intent. V1's gank term (+0.02 for Shove, +0.03 for Trade) is the pattern this rule forbids.
2. **No strategy vocabulary in the engine.** The words freeze, slow push, crash, bounce, zone and trade appear only in evaluation code, scripted controllers and documents.
3. **Every constant has a provenance class.** Each value in the ruleset carries one of these labels.
   - `reference`: taken from the reference game, with a source.
   - `measured`: the reference value is undocumented and we measured it in the reference game.
   - `assumed`: a guess that stands until someone measures it.
   - `simplification`: a deliberate departure, with the reason.
   - `intervention`: an experimental variant, never part of the base ruleset.
4. **Three kinds of change.** A *mechanical correction* fixes a rule that departs from the reference, and its evidence is the reference. An *empirical calibration* replaces an assumed value with one measured in the reference game. An *experimental intervention* changes a rule to study its effect and lives in a named variant.
5. **Calibration targets and validation targets are separate lists.** A calibration target is a low-level measurement: an attack timing, a missile speed, shots to kill, the time for waves to meet. A validation target is a wave-level or strategy-level outcome: how large a wave can be held, how long a stack takes to crash, where the next fight happens. Validation targets may never set a value. When the simulator misses one, the response is an investigation with a written conclusion.
6. **The freeze is checked by date.** Each ruleset is hash-frozen before the first self-play run that uses it. After that date, a change to the base ruleset needs reference evidence that predates the run. Any other change is an intervention. This replaces a ban on "changes motivated by learned play", which nobody can audit. The same rule applies to outcomes of scripted play.
7. **Every claimed rediscovery is investigated,** expected or not. The first question is whether a bug or a simplification produces it. The second is whether an excluded system would prevent it in League. A strategy is a finding only if the answer to both is no.
8. **Abstraction may remove computation. It may not remove decisions.** Fixed build order, fixed skill order and a straight lane are acceptable because none of the studied strategies is a choice among them.

## 4. Critical evaluation of the proposed direction

We agree with the direction. The points below are where we recommend a change or see a risk the proposal understates. Each has an entry in decisions.md.

### 4.1 Compute decides which form of the question is answerable

This is the largest risk. A V2 episode has about 8,100 decisions per agent (18 minutes at 7.5 decisions per second). A V1 lane phase had 94.

Published budgets for comparable games:

| System | Result | Samples |
|---|---|---|
| Honor of Kings Arena, PPO (arXiv 2209.08483) | Beats the scripted baseline | About 2 × 10⁹ |
| Tencent 1v1 (arXiv 1912.09729) | Beats the scripted AI after about 6 h at 500 game-years per day | About 3 × 10¹⁰ decisions (derived) |
| Tencent 1v1 | Professional level after about 80 h | About 4 × 10¹¹ decisions (derived) |

The owner's machine is an i5-11600K (6 cores), 16 GB of memory and an RTX 3060 with 12 GB. Our estimate for it is 30,000 agent decisions per second end to end, counting both seats. That is a guess. A rough count of the arithmetic a small recurrent network needs for PPO puts 100,000 per second at the ceiling of this GPU and 30,000 within reach. The GPU is the limit, not the engine: 30,000 decisions per second needs only 60,000 ticks per second across all cores.

At 30,000 per second, one day gives 2.6 × 10⁹ decisions. On the published numbers, beating a scripted opponent would then take between one day and two weeks, and professional-level play is out of reach.

That comparison is a hypothesis, and it leans optimistic for three reasons. The published systems used rewards with several shaped terms, and V2 rewards gold difference only. Their sample counts and ours may differ by a factor of two in how seats are counted. Nothing has been published for wave management at all. In V2's favour, the game is simpler: one champion, a mirror match, no item choices.

The roadmap therefore measures training speed on the real GPU in its first stage, puts a feasibility gate (stage R1) before any full-lane training, and stages the research question: last-hitting first, then trading, then wave management.

### 4.2 Faithful minion behaviour matters more than faithful champions

Freezing, slow pushing and bouncing are consequences of how minions pick targets, how fast they kill each other, and how far reinforcements walk. If those rules are wrong, the strategies will be wrong or absent whatever the agents do. The reference documents the target priority list but not the re-evaluation interval, missile speeds, attack windups or spreading behaviour (reference_mechanics.md).

We recommend spending the first two simulator stages on waves alone, before a champion exists. The undocumented values are the ones that drive the wave phenomena, so they get two protections.

- They are calibrated only against low-level measurements. The owner can take these frame by frame in the reference game's practice mode.
- The wave validation book is run across a sweep of each undocumented value, so we know which conclusions depend on a guess.

The owner's knowledge of wave-level facts ("this many extra casters hold here") is used as held-out validation under design rule 5. It never sets a value.

### 4.3 The 14-minute endpoint needs less machinery than proposed

The proposal randomizes training endpoints between 16 and 20 minutes so that agents cannot exploit a known end. With a bootstrapped value at truncation (Pardo et al., arXiv 1712.00378), the cut carries no incentive, because the learner treats the game as continuing. V1 already works this way. We recommend keeping the randomized cut only as a way to vary the data, treating minute 14 as an evaluation checkpoint, and reporting a continuation readout beside the raw gold lead as V1's E_h did (§13).

The argument holds only as far as the critic is accurate, and values near the cut rest on the critic's estimates of later game times. V2 therefore checks the critic's calibration by game-clock bucket and extends a share of training games to 25 minutes.

The game clock stays in the observation. A player sees it, and reference rules depend on it (minion upgrades, the siege cadence, plate gold decay).

### 4.4 Discounting must be chosen in seconds

V1 used γ = 0.99 per turn. A turn was about 15 s, so the half-life of a reward was about 17 minutes of game time. The same half-life at 7.5 decisions per second is γ = 0.99991, which PPO cannot estimate usefully. OpenAI Five and Tencent started near a 46 s half-life, and OpenAI annealed toward 5 minutes. A slow push pays off over one to two minutes and a freeze over several. The horizon is a research variable in V2 (§13.2), specified in seconds.

### 4.5 Agents will have superhuman mechanics, and that can distort strategy

With no aiming noise and frame-exact timing, an agent can last-hit perfectly, hold the exact edge of attack range, and sidestep any skillshot it has time to see. Two identical ranged champions with perfect spacing may settle into a standoff that human laning never shows.

The reaction model is fixed now, on grounds of human performance, so that it is not chosen later by looking at what agents do. The observation delay is set from published human reaction times (§12.1). There is no aiming noise and no action-rate cap in the base game, as the proposal says. If the pilots show a standoff, noise and caps may be studied only as named intervention variants, and a campaign run on a variant answers a different question from the base campaign.

### 4.6 Partial observability is thin in an isolated lane

The reference game shows a player the enemy's HP, mana, level, items and creep score. What it hides is the enemy's cooldowns, unspent gold, queued commands, and position when out of sight. In a 1v1 lane with no jungle and no brush, the enemy is out of sight only when recalling or dead. So the real memory demand is tracking cooldowns and compensating for the observation delay. That is enough to justify a recurrent policy, but V2 should not claim more about partial observability until the jungle exists.

### 4.7 A deterministic, symmetric game needs varied starts and varied evaluation

The isolated lane has no chance events, the lane is exactly symmetric, and one network plays both seats. Two copies of a deterministic policy would then play a perfect mirror game from the standard start: no lead, no wave imbalance, nothing to detect. In sampled play, every asymmetry comes from the sampling noise.

Two measures follow. Training uses a labelled share of varied starts (§13.4). Evaluation never relies on the mirror game alone: it pre-registers the sampling temperature, a distribution of imbalanced start states, and a panel of fixed non-mirror opponents (§13.5).

### 4.8 The champion should arrive in stages, and Human vs Human last

We agree with the incremental kit. §9.4 fixes the order. Human vs Human needs networking and adds nothing to validation that Human vs Scripted lacks, so it is the last stage to schedule.

### 4.9 Do not repeat V1's configuration sprawl

V1 ended with 159 config fields and 17 presets, and 53% of engine lines never ran on the research preset. The cause was the rule that every old preset must stay runnable in the same code. V2 drops that rule. Parameters live in data files. Mechanics live in code with no feature flags. A campaign pins a commit and a ruleset hash, and reproducing an old result means checking out its tag (§5.6).

### 4.10 Learning waits for the frozen simulator, with one exception

**Changed on 2026-12-27 (D-90).** The owner moved learning forward: self-play now runs at every fidelity stage, on that stage's frozen ruleset, and its results are exploratory. A finding still needs a campaign on a game the owner has declared frozen. The paragraph below is the reasoning of 2026-12-12, kept for the record. [roadmap.md](roadmap.md) holds the new sequence.

The proposal says not to rush into learning, and design rule 6 needs a frozen ruleset before self-play. The trainer itself is a large risk, though, and learning late that it cannot work would be costly. We recommend one exception: once the basic-attack lane exists, the trainer is built and tested on single-agent tasks with computable optima. No self-play on the lane runs, and the owner sees no learned lane play, until the full ruleset is frozen. The owner decides whether to accept this exception (D-35).

## 5. Architecture

### 5.1 Layers

```text
ruleset data (TOML)      every constant, with provenance
        |
core engine (C++20)      state, tick function, snapshot, no I/O
        |
observation module       visibility, delay, encoding, action decoding (C++)
scripted controllers     bots that issue commands (C++, outside the core)
        |
   +----+------------------+
   |                       |
Python bindings          WebAssembly bindings
(pybind11)               (Emscripten, plain C interface)
batched stepping,        single game, commands in, state out
replay
   |                       |
trainer, evaluation,     viewer and sandbox (TypeScript, canvas)
studies (Python)
```

The core knows nothing about policies, observations for learning, rendering or files. The observation module and the scripted controllers are separate libraries beside the core. Both compile to native code and to WebAssembly, because the viewer needs them too: to show a human what an agent sees, and to give a human a scripted opponent.

### 5.2 Engine language: C++20

The owner chose C++20 on 2026-12-12 (decision D-40). It replaces the earlier recommendation of Rust (D-15). The reason is educational as well as technical: the owner wants working experience of C++ and systems programming, and this engine is where that experience comes from. Stage S0 then checked that the choice costs nothing the project needs. The C++ toy scene runs at the same speed as the Rust one, and its replay digests equal the Rust digests byte for byte in the native and the browser builds (decisions.md "Measurements").

The alternatives we weighed:

| Option | For | Against |
|---|---|---|
| Python with NumPy | No new toolchain | V1 measured 2,200 to 3,500 turns per second per core. V2 needs about 100 times more steps per episode. |
| JAX on the GPU | Thousands of games in one batch | No official GPU build on native Windows. Branching entity logic with variable counts is awkward to vectorize. It cannot run in the browser sandbox. It would share the GPU with the network, which is already the limit. |
| C in the PufferLib style | The fastest published route (over 1 million steps per second per core for its environments). Compiles to the browser. | Its training stack targets Linux. Memory errors in C are silent, and a silent error breaks determinism without failing a test. |
| Rust | Speed in the same class as C. One source for native code and WebAssembly. The compiler rejects the memory errors that would corrupt a replay. | Not the language the owner wants to learn. No published MOBA-class RL environment to copy. |
| C++20 (chosen) | Speed in the same class as C, measured. One source for native code and WebAssembly through Emscripten. The language of most game engines, simulators and ML infrastructure. Mature tools on Windows. | The compiler does not reject memory errors or data races. No standard build tool or package manager. Undefined behaviour is easy to write. |

The cost of the choice is the third column of the last row. Most of this code will be written by AI agents and reviewed by an owner who is learning the language, so nobody can be relied on to spot a memory error by eye. The engine therefore replaces the Rust compiler's guarantees with checks that run on every change. They are part of the design, not an option.

- **A state that cannot dangle.** The state is one plain value with no pointers and no heap memory (§5.3). Most memory errors need a pointer to go wrong.
- **Warnings are errors,** on two compilers (Clang and the Microsoft compiler), including implicit conversions and float-to-double promotion.
- **Sanitizers run the whole test suite.** AddressSanitizer and UndefinedBehaviorSanitizer on the native build and on the WebAssembly build. ThreadSanitizer on Linux in continuous integration, because it does not exist on Windows. A canary test commits deliberate errors and fails if a sanitizer misses one.
- **Bounds-checked containers stay on in release builds.** S0 measured the cost on the toy scene at about 4% of single-core speed (decisions.md).
- **A lint bans the float functions that are not reproducible** (§5.5).
- **Ownership by value.** Owners are values and standard containers. No `new` or `delete` in engine code. References, pointers and spans never own.

These checks find errors on the paths the tests execute. They do not prove their absence, which the Rust compiler did for memory safety. That gap is the main technical risk of the decision, and it is why the test suite must reach every phase and every capacity limit.

Raw engine speed does not separate these languages here, because all of them far exceed what the GPU can consume (§4.1).

### 5.3 The data shape

The whole game state is one fixed-size value with no pointers and no heap allocation.

- Entity storage is a set of fixed-capacity arrays, one per kind: 2 champions, 4 towers, 96 minions, 128 projectiles, 16 spell entities. A slot holds an alive flag and a serial, the entity's number in its team's spawn order, which is never reused within a game. A stale reference to a dead minion is therefore detectable. (As built at S1, decision D-47. The first draft had a generation counter per slot.)
- Each team has its own slots and fills its first empty one. In a mirrored game both teams choose the same slots, so slot i of team A corresponds to slot i of team B, and the symmetry of §6.1 holds exactly in value. (As built at S1, decision D-48. The first draft allocated slots in pairs.) It cannot hold in every bit: a sum that reaches zero is +0 on both sides, so the sign bit of a zero is not mirrored. The S0 spike showed this, and the symmetry test compares values.
- Every state type is a padding-free plain-data struct with a fixed layout: a trivially copyable standard-layout struct of fixed-width integers and 32-bit floats, with flags stored as bytes and commands stored as a tag plus parameter fields. `static_assert` checks of size, alignment and trivial copyability reject any type with padding, and they hold on both build targets.
- Positions and speeds are 32-bit floats. Gold, experience and HP are integers in hundredths. Time is an integer count of ticks, and timers count thousandths of a tick (decision D-50).

As built at S3 (D-75), the state holds the 2 champions, the 4 towers, the 96 minion slots and the 128 projectile slots. Spell entities wait for the abilities at S4. A champion's slot is never empty. A dead champion keeps its gold, experience, level and creep score, with its alive flag at 0 and a respawn time. What it is doing is two one-byte fields, its order and its action, and its target is the same reference type a minion uses, with a new kind for the enemy champion. Each tower gained a count of its recent hits on a champion and the time that count resets. Each projectile gained the sub-tick its attack began, which kill credit reads (§5.4), and the slot of the tower that fired it. The champion's regeneration keeps its fractional remainder in a field, as the repeating timers do, so its long-run rate is exact. Mana, cooldowns, items and the buffered command are not in the state yet. architecture.md §2.2 draws every field.

Three properties follow, and the rest of the project depends on them.

- A **snapshot** is a byte copy of the state. Restoring one validates the fields and copies it back.
- A **replay** is an initial state, the ruleset, and the list of commands by tick.
- A **state digest** is a named, pinned hash (BLAKE3) of the state bytes, so two runs can be compared at every tick.

Reference durations are rarely whole ticks: a level-1 attack takes 45.6 ticks and the minion spawn spacing is 23.76. Each timer that repeats keeps a fractional accumulator in integer sub-tick units, so long-run rates match the reference exactly and no rounding rule changes damage per second.

Capacity is a design constant. If a game would exceed it, the engine marks that game as failed in the state and reports it (decision D-51). It never drops an entity silently. Batched stepping records the failure, resets that game, and counts the occurrences.

A counterfactual branch with learned agents needs more than the engine state. An **agent snapshot** holds each player's observation delay buffer, pending commands and recurrent network state. Branching restores both.

### 5.4 Time: a fixed 30 Hz tick

The engine advances in ticks of 1/30 s, the reference game's server rate. We considered an event-driven clock, which suited V1's discrete game. Continuous movement with dozens of interacting bodies produces an event almost every tick anyway, and a fixed tick makes replays and batching simple.

Fast objects do not need a faster tick. A projectile at speed 2,000 moves 67 units per tick, and hit tests sweep the segment travelled, so a hit cannot be skipped.

Within a tick the phases run in a fixed order, listed in architecture.md §2.1. The order is part of the mechanics version (§5.6). Three rules keep the result fair and symmetric.

- **Each phase reads the state as it was when the phase began** and writes a new one. No entity sees another's update from the same phase, so a slot index never gives an advantage.
- **Ties break by a key that maps through the mirror,** never by raw slot index. Coincident bodies separate along a fixed, mirror-consistent direction.
- **Damage is collected during a tick and applied together.** Two units can kill each other on the same tick.

Credit for a kill needs an order even when damage is simultaneous. The damage events of a tick are ordered by the tick their attack began, earliest first. Ties go to the source that is not a champion. The kill belongs to the event that brings HP to zero in that order. This rule defines the last-hit window, so a reference scenario pins it (open question O-18).

As built at S3 (D-79), each hit that lands on a minion keeps the sub-tick at which its attack began, so two attacks that began within one tick are still ordered. On a tick in which the champion's hit lands on a minion, the hits of minions and towers whose attack began no later than the champion's are counted first. The champion is credited when those hits leave the minion alive and its own hit then brings it to zero. A tie goes to the minion or the tower, as above. Credit pays the minion's gold and one creep score. A minion that dies without the champion's credit pays nobody. A champion that is dead when its missile lands is still credited and paid (D-89). The last-hit grace of §7.2 never holds a minion on a tick in which a champion's hit lands on it, and a minion already held by the grace can still be killed, and credited, by a champion. The rule has not been checked against the reference (O-18). architecture.md §2.1 draws it as a flowchart.

### 5.5 Determinism

The contract has two levels.

- **Same build, same machine.** Bit-identical replays, always. Tests enforce it from the first commit.
- **Native and browser.** The same replay gives the same state digests in the native build and the WebAssembly build, in both directions. Training replays play in the viewer, and demonstrations the owner records in the viewer become test inputs in Python.

IEEE 754 defines correctly rounded results for addition, subtraction, multiplication, division and square root, and both x86-64 and WebAssembly implement them. The standard defines no such result for sine, cosine, exponentials or powers, and `fmin` and `fmax` do not fix the sign of zero. C++ adds a hazard that Rust did not have: the compiler may change float arithmetic unless told not to. The rules for the core:

- Only the guaranteed operations. A lint (`bugprone-unsafe-functions` in clang-tidy, with the banned list in `.clang-tidy`) reports every call to the rest by name, including `fma`, `fmin`, `fmax`, `hypot` and `lerp`, as an error.
- The compiler performs the operations as written. Every build sets `-ffp-contract=off` (Clang and Emscripten otherwise fuse `a * b + c` into one instruction with one rounding) and never sets `-ffast-math` or `/fp:fast`. The Microsoft compiler uses `/fp:precise`. S0 confirmed on the toy scene that breaking either rule changes the digests (decisions.md "Measurements").
- All arithmetic is in 32-bit floats. `-Wdouble-promotion` as an error stops a value from widening to 64 bits inside a formula.
- Directions are unit vectors. The direction table and the cone cosine are stored as literal bit patterns, never computed at load.
- Both builds parse the ruleset from the same TOML text with the same C++ code, so no number passes through JavaScript. Every ruleset value is an integer in a stated unit, so no decimal number is parsed at all (decision D-49).
- No state field may hold a NaN. Iteration never uses hash-map order.
- The engine sets the floating-point control state at step entry, because a host library can change denormal handling on the calling thread.
- The compiler versions for both build targets are pinned, and a second native compiler builds the same digests in continuous integration.

The cross-build digest comparison runs in continuous integration at every stage, on a scene that uses every operation class the engine uses. If it cannot be made to hold, the fallback is to move snapshots across builds in a canonical field-by-field encoding. Fixed-point arithmetic is the second fallback.

Randomness enters only through an explicit seed in the initial state and a counter-based generator in the state.

**Training is reproducible statistically, not bit for bit.** GPU recurrent layers are not deterministic by default. V2's contract covers the engine and evaluation. Action sampling draws its random numbers per game from a counter-based stream keyed by game and decision, so paired evaluations keep common random numbers whatever the batch.

### 5.6 Rulesets and versions

- A ruleset is a TOML file under `v2/data/`. Each value has a unit, a provenance class (§3) and a source or a reason, and the loader refuses a file that lacks one or that holds a value the engine does not read.
- The **ruleset hash** is computed over a canonical encoding of the parsed values, not over file bytes, so line endings cannot change it. The repository also pins line endings in `.gitattributes`.
- The **mechanics version** is an integer constant in the core. It changes whenever a rule in code changes, and each change needs an entry in decisions.md.
- A replay embeds its ruleset and mechanics version. Loading a replay under a different mechanics version is refused.
- A checkpoint records the observation and action schema version, the ruleset hash and the mechanics version it was trained on.
- Mechanics have no on-off flags. A variant that changes numbers is a second data file. A variant that changes a rule is a registered intervention with its own mechanics version.
- A campaign records its commit. A git tag marks each campaign and each accepted stage.

Tests do not pin digests of long replays, because every legitimate calibration would break them. A test fixture is a scenario, a command script and assertions on the outcome. A small set of golden digests guards against unintended change, and it may be re-pinned only together with a mechanics-version or ruleset change that has a decisions.md entry. (V1's rule "never update a digest pin" stays as it is for V1.)

### 5.7 Repository layout

```text
v2/
  CMakeLists.txt        the C++ build, with CMakePresets.json beside it
  apps/                 small native programs: the benchmark, the replay tool
  tools/                acceptance scripts
  engine/core/          the simulation
  engine/obs/           visibility, latency, observation and action encoding
  engine/bots/          scripted controllers
  engine/tests/         C++ tests
  bindings/python/      Python bindings, batched stepping (pybind11)
  bindings/wasm/        browser bindings (Emscripten)
  data/                 rulesets
  python/lanesim/       Python package: env, trainer, evaluation, statistics
  viewer/               the sandbox and viewer (TypeScript, Vite)
  studies/              one directory per pre-registered study
  tests/                Python-level tests
  spikes/               throwaway S0 feasibility code. Nothing outside it may depend on it.
docs/v2/                these documents
artifacts/v2/           curated records
runs/v2/                everything else (git-ignored)
```

`v2/spikes/` holds the S0 feasibility code: the C++ toy (`spikes/cpp`), the Rust toy it was compared with (`spikes/rust`), the Python spike scripts and the spike web page. Production code starts at S1 in the directories above. It may copy ideas from the spikes but never includes, links or imports them.

As built at S3 (D-86, D-87), `engine/bots/` holds the scripted controllers. They build as the library `lanesim_bots`, which links `lanesim_core`, and the C++ tests, the benchmark and both bindings link it. `engine/obs/` does not exist yet, because the observation module moved to stage R0.

`v2/` has its own `pyproject.toml`, so V1's setuptools install is untouched. The recommended build backend is scikit-build-core, which runs CMake from `pip install` (D-42, not yet tried). V2 also has its own virtual environment with a CUDA build of PyTorch. V1's environment keeps its CPU build, because V1's tests pin trained weights bit for bit.

The Python package is `lanesim`. It does not import `lanegame` or `experiments`. The few generic pieces worth keeping from V1 (GAE, the weights digest, the pre-registration chain, seed-level statistics, the run-directory discipline) are ported once into `lanesim` with their tests. V1 then stays untouched by V2, and V2 can change its copies freely.

The repository sits inside a OneDrive folder. The CMake build directories, `runs/v2/` and `node_modules` must stay out of file sync, or builds will hit locked files. Stage S0 sets the build directory outside the synced tree.

Branching: tag the last V1 commit `v1-final`. Each roadmap stage has a branch named `v2/<stage>`, merged to `main` when its acceptance criteria pass and the owner has done the stage's review, then tagged `v2-<stage>`. The owner commits, merges and tags, or asks an agent to.

What V2 reuses from V1:

| V1 component | V2 use |
|---|---|
| `compute_gae`, weights digest, snapshot pool, matchup sampler | Ported into `lanesim` |
| Pre-registration chain, seed-level statistics, health monitor | Ported into `lanesim` |
| Paired counterfactual branch design | Reimplemented on engine snapshots |
| Collector, networks, `LaneEnv`, observations | Not reused. They assume turns, a flat categorical action, an MLP and CPU. |
| Web shell (Vite, store pattern, theme) | Copied as the starting point of `v2/viewer` |
| Demo scene, frames, controls, API routes | Not reused |

## 6. World

Everything in this section is a modelling decision unless marked.

### 6.1 Geometry

The lane is a rectangle. The x axis runs along the lane with the midpoint at x = 0, which the project calls "the lane". The y axis runs across it. Team A's base is at negative x. The game is exactly symmetric under the reflection x → −x, y → −y with the teams swapped, and a test checks that symmetry on full games.

| Feature | Position on x | Distance from the minions' path, on y | Provenance |
|---|---|---|---|
| Outer towers | ±1,864 | 321 | reference: game map data, patch 26.24, projected on the mid minion path (D-61) |
| Inner towers | ±3,649 | 348 | reference: game map data, patch 26.24 (D-61) |
| Minion spawn | ±7,632 | 0 | reference: half the barracks-to-barracks distance along the mid minion path (D-61) |
| Fountain | ±9,800 | | assumed |
| Half-width of the lane | 600 | | assumed |

As built at S2 (D-61), the towers stand to the side of the line the minions walk, team A's (team 0 in the code) at positive y and team B's at negative y, so the reflection maps each onto the other. The lane stays straight. With these positions the first melee minions begin to fight 21.5 s after they spawn, at 0:51.5, which the owner can check with a stopwatch. The positions above replace the S1 guesses of ±1,880, ±3,650 and ±8,400.

The lane edges are walls. The reference mid lane opens onto the river and has brush at its sides. V2 has neither at first. That is a simplification, and it removes flanking and brush play from what V2 can claim.

Each side has an outer and an inner tower. The outer tower has plates and can be destroyed. The inner tower cannot be damaged while the outer stands (reference), and in V2 it cannot be destroyed at all (simplification, decision D-13). It is the backstop that kills waves after the outer tower falls, so the game never ends and minions never pile up in a base. The fountain kills an enemy champion that enters it, as the reference's does.

As built at S3 (D-83), each fountain is a circle of radius 1,000 around its fountain point, at x = ±9,800 and y = 0. The radius is assumed, because the map file gave no fountain platform. Inside its own fountain a champion is healed 2% of its maximum HP every 0.25 s. An enemy champion inside it dies on that tick, which stands in for the reference's fountain turret. Champions start at their fountain points, wait there while dead, and arrive there at the end of a recall. A champion may walk anywhere between the two fountain points and within the half-width, while minions stay between the spawn points.

Whether the lane should be longer, like a side lane, is open (O-17).

### 6.2 Movement and collision

A moving entity travels in a straight line toward its target point at its movement speed. The lane has no obstacles, so no pathfinding is needed.

Minions collide with each other softly: overlapping minions push apart by a bounded amount per tick. Without this, a wave collapses into one point and area damage hits all of it, which would overstate every area spell.

Whether champions collide with minions is open (O-3). The reference has it, and minion block matters when escaping. It also needs steering around bodies, which is a real cost. We recommend starting without it and recording the simplification.

As built at S3 (D-84), champions do not collide with minions or with each other, which answers O-3 provisionally. Soft separation acts between minions only, and a champion walks in a straight line through any unit, so minion block is absent. A champion walks at 330 units per second toward the point of its Move order, or toward its target until it stands half a unit inside its attack range (D-73). In the movement phase champions walk before minions (D-89). A minion that chases a champion then closes in on where the champion is now, and a melee minion, which walks at 350, lands hits on a champion that walks away. With minions first, a chasing minion stopped at the edge of its reach of where the champion had been, and a champion that kept walking was never hit.

## 7. Combat

### 7.1 Basic attacks

Reference facts, applied to every unit that attacks.

- The time between attacks is T = 1 / (attack speed).
- An attack begins with a windup of w·T, where w is the unit's windup share. The attacker stands still during it. A champion may cancel its own windup with a new command, and then no attack happens and the attack timer does not reset.
- At the end of the windup a melee attack lands at once. A ranged attack launches a projectile that follows its target and always lands, unless the target dies first.
- The attacker may move again after the windup. The next attack may start T after the start of this one, whatever the attacker did in between.

The attack timer is a field of the unit, separate from what the unit is doing. No sequence of commands can make a unit attack faster than its attack speed, and a test checks that.

Last-hitting follows from these rules with nothing added. A champion's attack lands one windup plus one flight time after the command, and in that time allied minions keep attacking the same target.

As built at S3 (D-78), a champion's basic attack follows the rule of every other unit (D-65). Its windup is 18.75% of the attack time, its missile flies at 1,800 units per second and follows its target, and its range of 550 is measured between edges. It begins an attack only under an Attack order, with the target in range and the attack timer ready. A new order during the windup cancels the attack, and the attack timer goes back to the moment the windup began, so a cancelled attack costs nothing and gains nothing. Repeating the same Attack order changes nothing, so it neither restarts nor cancels a windup (D-76). Without that rule an agent that issues its order at every decision could never finish a windup. A missile already launched flies on whatever the champion is ordered next. The length of the windup and the attack period are fixed when the attack begins. The damage is read when the missile leaves, so a level gained during a windup raises the damage of that attack. A ruleset whose attack period at level 18 would be under one tick is refused, so one attack always ends before the next begins (D-89).

### 7.2 Damage

Damage after mitigation is D · 100 / (100 + R), where R is the target's armor for physical damage or magic resistance for magic damage (reference). Type modifiers from the reference apply after that: minions deal 60% to champions, and each minion hit on a minion adds a share of the target's HP at the start of the tick.

The reference's last-hit grace is included: lethal minion damage on a minion below 0.35% of its HP leaves it at 1 HP for 0.066 s.

As built at S2 (D-67), HP and damage are whole hundredths of a hit point. The grace delay is 0.035 s, from the game's data files, and the grace does not apply when the minion damage on that minion in the tick exceeds 190. The minion is left at one hundredth of a hit point. A minion is removed on the first tick at or after its due time, so the 1/30 s tick turns the 0.035 s into two ticks.

Gold for a kill goes to the champion credited with the killing hit under the rule of §5.4. Experience goes to champions in range, as §10 specifies.

As built at S3 (D-81, D-82), a minion of any kind deals 60% of its attack damage, after the champion's armor, to a champion. A champion's attack deals its attack damage after the target's armor to a minion, to the enemy champion and to a tower. It adds no share of a minion's HP, which only minion hits add, and no reduced share applies against the tower. A tower's shot at a champion deals the tower's attack damage at the moment it fires, after the champion's armor, raised by the tower's ramp count (§8.3). All the damage a champion takes in a tick is applied together in phase 7, and any of it interrupts a recall. The last-hit grace does not apply on a tick in which a champion's hit lands on the minion (§5.4). The champion's armor and its other statistics grow with level by the formula of D-77, whose two constants are assumed (O-48). The reference's 80% reduction of the damage a tower takes when no enemy minions are near is not modelled (O-30).

### 7.3 Spell geometry

A spell resolves by geometry and time. A delayed area spell marks a circle and damages what stands in it when the delay ends. A line spell sweeps a segment each tick. A cone tests angle and distance. The engine has no hit probability, no aim assist and no automatic dodge.

## 8. Minions and towers

### 8.1 Waves

Reference facts: a wave spawns for each side every 30 s from 0:30, as three melee minions, then a siege minion on scheduled waves, then three casters, 0.792 s apart. Stats rise every 90 s. The cadence changes at 14:00.

As built at S2 (D-62, D-63), the minions of a wave are 0.8 s apart, the value in the game's data files. A minion's stats are a base value plus a step per upgrade, with an upgrade every 90 s from 0:30, so the first wave already has one (assumed, from the wiki's wording). A minion keeps the stats of the time its wave began.

Each minion runs the same loop. It walks toward the enemy base along the lane. When an enemy enters its acquisition range (500), it picks a target by the reference priority list, approaches to attack range and attacks. It re-evaluates its target at an interval during its windup, and switches only to a target of higher priority.

As built at S2 (D-66), the acquisition range is 500 between centres, and 700 for casters, the value in the caster's record in the game's data files. A minion re-evaluates only between attacks, never during a windup, following the wiki's "in between each attack windup". The interval is assumed to be 3 s.

The call for help is a reference rule with exact triggers. When an enemy champion hits an allied champion with a basic attack or a unit-targeted ability, allied minions within 1,000 raise that enemy champion to the top of their list for a time. Area spells and skillshots do not trigger it. In V2 that means basic attacks and Barrage draw minion aggro, and Orb, Grasp and Repel do not. This asymmetry sets the price of each kind of trade.

The interval, the duration of a call for help, the missile speeds and the windups are `assumed` until stage S0 sources or measures them.

As built at S2 (D-60, D-65), the windups and missile speeds come from the game's data files. The re-evaluation interval is still assumed. The call for help waits for champions at S3.

As built at S3 (D-81), the call for help starts when the enemy champion begins a basic attack on the allied champion, that is, when its windup starts. For 2.5 s from the latest such start, the enemy champion is the first choice of every minion that has it inside its own acquisition range and has the allied champion within 1,000, unless that minion is attacking a tower. Such a minion switches as soon as it is between attacks, without waiting for its re-evaluation interval. A windup that is then cancelled still draws the minions, because the call starts with the windup. A champion's attack on a minion draws nothing. Below the call, an enemy minion that is attacking the allied champion ranks above one that is attacking an allied minion, and the S2 list follows (architecture.md §2.3). The enemy champion is a minion's last choice, below an enemy tower, and only inside the minion's acquisition range. A minion drops a champion that leaves that range. The trigger at the start of the windup and the need for the attacker to be inside the minion's own acquisition range are assumed (O-49), and so are the 2.5 s and the drop rule (O-45) and the rank below a tower (O-50). [lane_results.md](lane_results.md) reports what these rules did in the lane book, including minions that took a lone champion as their target and followed it toward its tower (O-52). The drop also cancels a windup in progress, so casters and siege minions, whose reach on a champion is close to their acquisition range, never hit a champion that keeps walking, and drawing them costs nothing, which removes the price this section gives the call for help until the owner decides open question O-53.

### 8.2 How individual minions could produce the wave strategies

This section is a hypothesis with its reasoning. Nothing in it is coded into the engine, and a first draft of it contained a sign error that a reviewer caught. Stage S2 replaces it with a worked model and numeric predictions, written before the simulator runs the scenarios. That model is [wave_model.md](wave_model.md), and it supersedes the sketch below.

**Numbers compound inside one fight.** Let a(t) and b(t) be the number of minions alive on each side, and let each minion remove enemy minions at rate k. Because every living minion shoots,

    da/dt = −k·b,    db/dt = −k·a

and a² − b² stays constant (Lanchester's square law). Seven minions against six win with √(49 − 36) ≈ 3.6 left.

**Position decides whose reinforcements arrive first.** If the fight is at position x, minions walk at speed v, and both spawns are at distance S from the midpoint, then the side whose base is nearer gets its next wave 2|x| / v sooner. At |x| = 1,500 and v = 350 that is 8.6 s. The effect always pushes the fight back toward the midpoint.

**Whether a surplus grows depends on which arrives first: the winner's next wave or the loser's.** If the 3.6 survivors merge with their own next wave before meeting the enemy's, the surplus compounds from wave to wave. If they meet the enemy's fresh wave alone, they lose, and the surplus changes sides. Which happens depends on the position of the fight, through the arrival offset above.

From these three pieces we expect the following, as hypotheses H-1a to H-1c in decisions.md.

- A wave pushing away from its own base meets enemy reinforcements earlier and earlier. A small surplus can therefore grow slowly while the fight is on one's own side and stall as it crosses the midpoint. That would be a slow push.
- A wave that reaches the enemy tower is killed by the tower. The next fight then starts from the tower's side with the arrival offset favouring the defender's wave count. That would be a bounce.
- Near one's own tower, one's own reinforcements arrive first, which pushes the fight outward. Holding the fight there requires an enemy surplus large enough to balance that edge. A player who kills minions only at the last moment keeps that surplus in place. That would be a freeze, and it is an unstable balance that needs upkeep, not a resting point.

V1 imposed these effects with the packet rules and the window-strength targets. In V2 they must appear on their own or not at all.

### 8.3 Towers

Reference facts: a tower attacks the closest target in its priority order (siege, melee, caster, then champions). It switches to an enemy champion that damages an allied champion within 1,400. Its damage to champions ramps by 50% per consecutive hit, up to +150%, and the ramp resets 5 s after its last hit on a champion. Its shots remove a fixed share of a minion's maximum HP (three shots for a melee minion, two for a caster). Outer towers have five plates that pay gold.

The fixed shares are what make last-hitting under a tower a learnable skill with exact rules, so V2 keeps them exactly.

As built at S2 (D-69), a tower keeps its target until that minion dies or leaves its range, and a tower's range is measured from its centre to the minion's edge (assumed). The shares are 45%, 70% and 14% of maximum HP, the only figures found, in a 2016 patch line of the wiki. Minions deal 60% of their attack damage after the tower's armor to it, and siege minions 84%. The tower's windup of 0.167 s is assumed. Plates, the growth of tower damage, and the switch to champions are not built yet.

As built at S3 (D-82), a champion is a tower's last choice. A tower shoots the enemy champion only when no enemy minion is in its range, and keeps a champion target while the champion stays in range, measured from the tower's centre to the champion's edge. One rule overrides the target. On the tick after the enemy champion's attack damaged the allied champion, with that ally within 1,400 of the tower and the attacker in the tower's range, the tower turns to the attacker. Only a champion's attack sets this off. A windup in progress is cancelled with its timer given back, so the tower begins a new windup at once (assumed, O-51). A tower's shot at a champion deals the tower's attack damage after the champion's armor. The outer tower's attack damage is 182, rising by 12 every minute from 0:30 to 350, and the inner tower's is 187, rising by 16 every minute from 3:00 to 427. This answers the tower damage part of O-30. Each shot that hits a champion raises the tower's ramp count by one, to at most 3, and each step adds 50% to the next shot at a champion, so the fourth such shot and every later one deal 250%. The count returns to zero 5 s after the last hit on a champion, and a shot at a minion in between does not reset it. A champion's attack on a tower deals its full attack damage after the tower's armor. Plates (S5), the siege minion's 30% attack speed against mid-lane towers and the tower's 80% damage reduction with no enemy minions near are still not modelled (O-30).

V2 excludes three tower systems of the current season as simplifications: Bulwark, Crystalline Overgrowth and the backdoor reduction (decision D-14).

## 9. The champion

### 9.1 Identity

Both players control the same champion, an original design of this project. Syndra is the mechanical reference for its kit: a ranged mage whose main spell leaves an object on the ground that other spells can move. The names, visuals and presentation are our own.

Base stats and growth per level start from the reference values in reference_mechanics.md.

### 9.2 Commands

A command persists until it completes or another replaces it. The command set is the reference game's own input model.

| Command | Parameter | Behaviour |
|---|---|---|
| Move | a point | Walk to the point, then stop |
| Attack | an enemy unit or tower | Walk into range, then attack repeatedly while the target lives and stays visible |
| Cast (one per ability) | a point, a direction or a unit | Cast if in range. If not, walk into range and cast. |
| Recall | none | Channel 8 s, then appear at the fountain. Damage or a stun interrupts it. |
| Stop | none | Cancel the current command and stand still |
| Continue | none | Issue nothing, so the current command carries on |

A command whose target has died or left sight ends, and the champion stands still.

Three points need a decision because each could hide automation.

- **Attack follows its target.** The reference does this, and it is execution of one stated intent. It stays.
- **No automatic target acquisition.** An idle champion in the reference attacks nearby enemies by default. V2 turns this off. An idle champion does nothing.
- **One buffered command.** A command issued during a cast or a windup that cannot be cancelled waits and executes when the champion is free. The reference does this. It is what lets an agent chain abilities without reacting to anything new.

As built at S3 (D-76), the orders are Move, Attack, Stop and Recall, and Continue is the absence of a command. An order stays until it completes or another replaces it. An Attack order names an enemy minion, an enemy tower that can be attacked, or the enemy champion, and it ends when its target dies or can no longer be attacked. Sight is not modelled yet, so no order ends because a target left sight. An idle champion does nothing. A step takes one order per champion, and the engine refuses an order for a dead champion or at a target that is not alive or cannot be attacked. It also refuses a step that holds an order and a placement of the same champion, or an attack on a minion and a sandbox command that removes or kills that minion, because one would undo the other (D-89). So no order is dropped silently. Repeating the current Attack order, or a Recall during a recall, changes nothing. Damage or any other order interrupts a recall. The single buffered command is not built. It matters only for a windup or cast that cannot be cancelled, S3 has none, and it moved to S4a with the first ability (D-87). Casts join the command type at S4. Two sandbox commands, which place a champion at a point and set its level with full HP, build scenes for tests, scenarios and the viewer (D-85).

### 9.3 Abilities

The four abilities, with our working names and the reference ability each one follows. Values start from the reference.

| Ability | Follows | Mechanic |
|---|---|---|
| Orb | Q | Target a point within 800. After 0.6 s the area takes damage and an orb remains there for 6 s. The marked area is visible to both players from the moment of the cast. |
| Grasp | W | First cast targets a point and picks up the orb nearest to it. Second cast throws the orb to a point. The landing area takes damage and is slowed. |
| Repel | E | A cone in a direction. Enemies in it take damage and are knocked back. Orbs in it fly outward and stun enemies they pass through. |
| Barrage | R | Target the enemy champion. Each orb on the field and three more hit it in turn. Available from level 6. |

Mana, cooldowns, ability ranks on a fixed skill order, and ability haste from items all apply.

Two simplifications are recommended. Grasp picks up orbs only, not minions (O-5). The reference passive, which upgrades abilities through collected splinters, is left out (O-6). Both add states and rules without adding a strategy we study.

A point on dodging, as an example of what the geometry implies. Orb lands 18 ticks after the cast. An agent first sees the mark 5 to 8 ticks after the cast (§12.1), which leaves 10 to 13 ticks of movement, or 110 to 143 units at speed 330. Escaping from the centre of the area needs 275 units (the 210 radius plus the champion's 65). So a well-centred Orb on a standing target cannot be dodged by reaction, and an off-centre one can. That matches the reference qualitatively, and it means hitting Orb is about predicting movement.

### 9.4 Order of introduction

| Step | Kit | What becomes testable |
|---|---|---|
| C0 | Basic attacks only | Last-hitting, spacing, minion and tower aggro, wave control by attacks |
| C1 | Orb | Predictive aiming, mana, area damage on waves |
| C2 | Repel | Knockback, the stun through an orb, the Orb then Repel sequence |
| C3 | Grasp | Repositioning an orb, the slow |
| C4 | Barrage | Burst thresholds at level 6 |

Repel comes before Grasp because the orb stun is the kit's defining interaction and the main reason cooldown tracking matters.

## 10. Economy and progression

| System | V2 rule | Kind |
|---|---|---|
| Minion gold | To the champion credited with the killing hit | reference |
| Minion experience | To a champion within 1,500 of a dying enemy minion | reference |
| Champion kill experience | By the victim's level, with the reference's level-difference adjustment | reference, 15 of the 18 amounts assumed |
| Levels | The reference table, to level 18 | reference |
| Passive gold | 20.4 per 10 s from 1:05 | reference |
| Kill gold | 300 at levels 1 to 6, rising to 420 | reference |
| Bounties, first blood, the first-tower bonus | Excluded | simplification |
| Death | Respawn at the fountain after the reference timer for the level | reference |
| Plates and tower gold | Reference values | reference |
| Recall | 8 s channel, interrupted by damage or a stun, then walk back from the fountain | reference |
| Fountain | Reference regeneration. Purchases happen here. | reference |
| Homeguard | The reference speed bonus on leaving the fountain | reference |
| Items | A fixed list bought automatically, in order, whenever the champion is at the fountain and can afford the next entry. Components count as entries. | simplification |
| Item effects | Stats only at first. Procs are excluded. | simplification |
| Skill order | Fixed | simplification |
| Potions, summoner spells, runes | Excluded | simplification |
| Minion pushing advantage, catch-up experience | Included, at stage S5 | reference |

The automatic purchase keeps what matters for recall timing: gold in the pocket does nothing until the champion goes to base, and each component is a threshold worth timing a recall around.

As built at F1.5 (D-142), a champion or a script chooses what to buy, among eight items. Automatic purchase was dropped, because choosing when to go home and what to finish is a decision under study.

Bounties are excluded because they change the value of a kill with the state of the game in a way that would be hard to separate from the behaviours under study. The first-tower bonus is excluded because in a one-lane game it would always go to this lane. Both choices are open to the owner's judgment (O-8).

As built at S3 (D-80, D-83), six rows of the table exist. Minion gold goes to the champion credited under §5.4. A melee, caster and siege minion pay 20, 14 and 49, and the siege minion's gold rises by 1 per upgrade to 90. Minion experience goes to the enemy champion when it is alive and within 1,500 of the dying minion, whoever killed it. The range is assumed (O-46), and so is experience that stays constant over the game (O-47). Levels come at 280 experience and then 100 more for each level, to level 18, and a new level adds its HP to the champion's current HP. The statistics of each level follow a formula whose two constants are assumed (O-48). Death leaves the champion at its fountain until the reference timer for its level runs out, without the time factor after 15:00, and it keeps its gold, experience and level. Recall is 8 s of standing still, interrupted by damage or any other order, and ends at the fountain. The fountain heals 2% of maximum HP every 0.25 s within an assumed radius of 1,000 (§6.1). Nothing is bought there yet. Champion kill experience, passive gold, kill gold, starting gold, plates and tower gold, items and their effects, the minion pushing advantage and catch-up experience wait for S5. Kill gold and champion kill experience came earlier, at F0 with mechanics version 4 (D-131, [f0_selfplay.md](f0_selfplay.md) §1.2). S3 moved homeguard to S5 as well (D-87), because it changes only how fast a champion returns to the lane (D-83). The skill order comes with the abilities at S4.

## 11. Exclusions in one place

Not in V2 at the start: other lanes, the jungle, roaming, wards, brush, the river, Flash, Teleport, other summoner spells, runes, potions, item choices, item procs, bounties, first blood, the first-tower bonus, the ability passive, the season's mid-lane quest, Bulwark, Crystalline Overgrowth, inner-tower destruction, champion-minion collision, and champions other than the one mage.

Each exclusion limits a claim. The pre-registration of each campaign lists the strategies under test and the exclusions each depends on.

## 12. The game as the agents see it

### 12.1 Formal definition

V2 is a two-player zero-sum partially observable stochastic game.

- The **state** s is the engine state of §5.3.
- Every k ticks, each player i chooses an **action** aᵢ, which is one command.
- Each player receives an **observation** oᵢ, a function of the state history (§12.2).
- The **reward** to player A is r = ΔG_A − ΔG_B (§13.1), and player B receives −r.
- The transition is deterministic.

Three time scales stay separate, as the proposal asks.

| Quantity | Symbol | Starting value | Kind |
|---|---|---|---|
| Simulation tick | Δ | 1/30 s | engineering decision |
| Decision interval | k | 4 ticks (133 ms, 7.5 decisions per second) | provisional, chosen at R2 by criteria that ignore strategy |
| Observation delay | d | 5 ticks (167 ms) | modelling decision from human reaction data |
| Decision phase | φᵢ | one of 0, 1, 2, 3, drawn per player per game | modelling decision |

Both OpenAI Five and Tencent's 1v1 agents decided every 133 ms.

Player i decides on the ticks t with t mod k = φᵢ. The phase matters. If both players decided on the same ticks, every enemy command would be seen exactly 8 ticks later, a fixed 267 ms that agents could learn as a rhythm. With phases drawn per game, the reaction to an enemy command is 5, 6, 7 or 8 ticks depending on the two phases: 167 to 267 ms, the range OpenAI Five reported. Paired evaluation swaps seats and phases together.

### 12.2 Observation and reaction latency

At a decision tick t, a player's observation contains exactly the fields below.

| Part of the observation | As of tick | Why |
|---|---|---|
| Visible entities: positions, HP, mana, animation states, levels, items, creep score | t − d | The delayed world |
| The player's own champion as an entity: position, HP, status effects | t − d | Its HP and position change through enemy action, so they are delayed like the rest |
| Visible events: casts, spell marks, deaths | up to t − d | Events are released with the same delay |
| The player's own commands | up to t | The player knows what it ordered |
| The player's own cooldowns, mana and gold | t | They follow from the player's own commands |
| The action mask | t | It says only what the player can do now |
| The game clock | t | |

Visibility follows the reference sight rules: a unit is visible if it is within sight range of any allied unit or tower.

This table gives the behaviour the proposal asks for. An agent can chain a planned sequence at full speed, because it always knows its own commands and cooldowns. It cannot react to anything an enemy does sooner than d ticks after it became visible.

The observation never includes the enemy's cooldowns, gold, command target or buffered command. Tracking a cooldown from the moment a cast was seen is the agent's job. A test at stage R0 checks every field of the observation against this table.

The engine produces the observation in a canonical form:

- a table of visible entities, one row each, with a type, a team, a position relative to the observer, and the visible attributes;
- a vector of the player's own private state;
- a list of visible events since the previous decision.

Positions are relative to the observer, and team B's view is reflected, so both players see their own base on the left. One network can then play both sides.

Encoders for different architectures are adapters over this form. The first is a flattened vector with a fixed number of slots per entity type, for a recurrent network of modest size. Entity attention and an egocentric image are later adapters. The engine side does not change.

The delay buffer stores the visible-entity features of the last d ticks, not copies of the whole state.

### 12.3 Actions

An action has a verb and parameters, sampled in sequence so that a parameter's mask can depend on the verb.

| Head | Choices | Used by |
|---|---|---|
| Verb | continue, stop, move, attack, Orb, Grasp pick-up, Grasp throw, Repel, Barrage, recall | always |
| Direction | 32 directions relative to the observer | move, Orb, both Grasp verbs, Repel |
| Distance | 8 steps | move (100 to 800 units), Orb and Grasp (fractions of the ability's range) |
| Unit | any visible enemy unit or tower in the entity table | attack, Barrage |

Grasp's two casts are two verbs, so the heads a verb uses never depend on state. A verb is masked when it cannot be used (cooldown, mana, level, dead, stunned, nothing held). Heads a verb does not use are left out of the action's probability.

Directions and distances are measured from the champion's position when the engine executes the command.

The grid is coarser than a mouse. Stage R0 measures whether it is fine enough: for every target position in range, the distance from the nearest grid point to the target, compared with each spell's radius. That is a calculation, so we do not need to guess. A second option, aiming at a visible unit plus a small offset, is recorded as an alternative (O-10).

Continuous action parameters were considered and set aside for now. The published MOBA systems all use discrete grids, and a discrete grid lets us compute coverage exactly.

## 13. Objective

### 13.1 Reward

The reward at each decision is the change in earned-gold difference:

    r = (ΔG_A − ΔG_B) / 100

Earned gold is minion gold, kill gold, plate gold and tower gold. Passive gold is equal for both sides and cancels. Nothing else is rewarded: not experience, HP, damage, spell hits, position or wave state. The division by 100 is a scale for learning and changes no decision.

This is V1's objective and has V1's known weakness. Experience and tempo matter only through the gold they produce inside the horizon. We keep it because it is the cleanest objective that is still the game's own currency, and we report experience, levels, HP and tower health beside every gold result.

### 13.2 Discount and horizon

The discount is defined by a half-life h in seconds: γ = 2^(−kΔ / h).

| Half-life | γ at 7.5 decisions per second | Note |
|---|---|---|
| 9 s | 0.99 | V1's number copied without conversion. Shorter than one wave. |
| 46 s | 0.9980 | Starting point of OpenAI Five and Tencent |
| 120 s | 0.99923 | |
| 300 s | 0.99969 | Where OpenAI annealed to |
| 1,034 s | 0.99991 | V1's γ = 0.99 per turn, expressed in game time |

With the definition in seconds, a change of the decision interval does not change the meaning of the objective (Tallec et al., arXiv 1901.09732).

The GAE parameter starts at λ = 0.95, the value both published systems used at this decision rate. It averages over about 20 decisions, or 2.7 s, and is a hyperparameter of the estimator, not part of the objective.

The half-life is part of the objective, so it is not tuned by looking for behaviours. It is either fixed in advance or run as pre-registered arms (H-5). The starting proposal is two arms, 60 s and 300 s.

A consequence for evaluation: an agent trained with half-life h is right to ignore a payoff that arrives much later than h. Every "does it pay" measurement is therefore reported twice, undiscounted and under the training discount (§15.1).

### 13.3 Truncation, not termination

The game has no terminal state. Training games are cut at a time drawn between 16 and 20 minutes, with a share extended to 25, and the value target at the cut bootstraps from the critic. Deaths and fallen towers end nothing.

The batched engine returns the observation at the cut separately from the first observation of the next game. Losing it is a classic error that silently breaks the bootstrap.

### 13.4 Starts

Every game starts at 0:00 in the standard position, except for a labelled share of training games that start from a varied state. Variation means a saved state from earlier self-play, or a small perturbation of the standard start. The share is a training hyperparameter and is reported.

### 13.5 Evaluation

- The primary readout is the earned-gold lead at 14:00.
- Beside it we report a continuation readout, as V1's E_h did: the lead at 14:00 plus its expected change over a fixed continuation, with the experience lead, levels, HP, items and tower health alongside. V1 found that raw gold alone misled in about two thirds of lane-exit states.
- The secondary checkpoint is 16:00.
- Comparisons are paired, with seats and decision phases swapped, on identical starts and seeds.
- The pre-registration fixes the sampling temperature of evaluated policies, a distribution of imbalanced start states (wave, HP and level differences), and a panel of fixed opponents that do not mirror the agent: scripted controllers and earlier checkpoints.
- Every campaign reports the gap between sampled and argmax play, and the attackers' lead.

## 14. Learning approach

Everything here is provisional. It is a starting point for stage R1, written so that the simulator's interfaces can be designed now. The interface and a first trainer were built at F0 Checkpoint A on 2026-12-27. [learning_interface.md](learning_interface.md) says what was built and where it departs from §12 to §14.

### 14.1 Algorithm

PPO with shared-policy self-play, as in V1, with these changes.

- A recurrent policy (a GRU of modest size) over the flattened observation, trained on sequences. Hypothesis H-7 needs memory across a 15 to 17 s cooldown, which is 113 to 128 decisions, so the recurrent state is carried across training sequences and not reset.
- A separate value network with normalized targets. The game is zero-sum and symmetric, so one option to test is a critic that is antisymmetric by construction, with V for one seat equal to minus V for the other.
- A factored action distribution over the heads of §12.3.
- An entropy coefficient that anneals. V1's follow-up measured a gain from annealing.

Two choices are open questions for the pilots, each with a criterion that ignores strategy.

- **Opponents.** OpenAI Five mixed 80% current policy with 20% past snapshots. V1 tried the same mix and found it bought nothing. The pilots compare pure self-play with the mix on exploitability by attackers.
- **Equilibrium.** Plain self-play PPO has no convergence guarantee in zero-sum games, and V1's play showed it. One arm of the baseline campaign uses a method aimed at equilibrium, such as regularizing toward a lagged copy of the policy.

Whether the critic sees privileged state is a third question (O-11). A critic that sees the full current state while the policy sees a delayed partial one can be biased, so the option to test is a critic that sees both the policy's history and the full state.

The trainer is new code in `lanesim`. V1's collector steps a Python loop on the CPU and assumes a flat categorical action and an MLP.

### 14.2 Batched stepping

The engine side owns N games, steps them on its own thread pool, and writes observations for all 2N players into arrays that Python reads without copying. Python sends back one array of actions per head. One call advances every game by one decision interval.

### 14.3 What we expect to be hard

- **Credit over minutes.** A freeze pays through gold the opponent fails to collect a minute later, hundreds to thousands of decisions after the actions that set it up.
- **Exploration of sequences.** The Orb then Repel stun needs two specific actions in order before it pays anything.
- **Self-play cycles.** V1's results were non-transitive.
- **A starved critic.** See §2.2, lesson 10.

### 14.4 Small tasks with computed optima

Stage R1 uses small single-agent tasks. Each is deterministic, so a search computes the best achievable score, and the gate is a stated fraction of it.

- Last-hit a wave with no opponent. The naive bound of every minion is not reachable, because two minions can become killable less than one attack time apart.
- Last-hit under a tower, where the fixed tower shares set the timing.
- Hit a target that walks in a straight line with Orb.
- Dodge a scripted Orb given the observation delay.
- Act on something seen n seconds earlier and not shown since. This is the only task that needs memory, and memory is the stated reason for a recurrent policy.

A trainer that cannot reach these gates will not learn the lane, and finding that out costs minutes.

## 15. Validation

### 15.1 The four levels

The proposal's four levels each get their own method and their own evidence.

| Level | Question | Method | Stage |
|---|---|---|---|
| L1 | Is the strategy mechanically possible? | A scripted controller or the owner's own play performs it in the sandbox, recorded as a scenario and command script | S2 to S5 |
| L2 | Is it economically worthwhile? | Paired counterfactual rollouts from the same snapshot with scripted controllers against several scripted opponents, and a search over coarse wave plans | S5 |
| L3 | Does an agent do it, and is that consistent with best play? | Detectors and counterfactuals on trained agents, with predictions registered before training | R3 |
| L4 | Does it generalize? | Attackers, held-out opponents, and retraining under perturbed ruleset values | R4 |

L1 and L2 need no learning. They tell us, before any training, which strategies the simulator supports.

L2 has a known weakness: it is only as good as the scripted opponents. Two measures address it. Results are reported per opponent with that opponent's measured strength. And a **plan search** gives a second opinion: from a snapshot, a search over sequences of coarse plans (for example "last-hit only", "kill the wave", "stand back") finds the best plan against a fixed opponent by brute force on the deterministic engine. If neither scripts nor search find that a freeze pays, an agent that never freezes is probably right, and the question becomes why the simulator differs from the reference. Without this, a null result at L3 could not be told apart from a failure of learning.

The claim L3 supports is limited. A counterfactual shows that the tested alternatives do not beat the agent's choice. That is consistent with the agent best-responding. It does not show why the agent acts. The test is an equivalence test with a margin fixed before training and powered from pilot variance, and every control policy of §15.2 must fail it.

### 15.2 Behaviour detectors

A detector is evaluation code that reads a game and reports where a behaviour occurs. A good definition includes the player's agency. A freeze, for example, is not "the fight stays near my tower". It is "the fight stays near my tower because my kills keep the enemy surplus in place". Without that clause the detector fires on a passive player who is simply being pushed in.

The owner and the agents write the definitions together, because the owner is the domain expert. They are frozen at stage S5, before any self-play on the lane, and their output is not shown during pilots.

Each detector is validated on a labelled set of clips, positive and negative, and its precision and recall are reported. It must stay silent on these controls:

1. Random play.
2. A scripted player that farms and pushes.
3. A scripted passive player that last-hits at its tower.
4. Early training checkpoints.
5. Where feasible, agents trained on a variant with the behaviour's cause removed, such as equal reinforcement timing.

### 15.3 Engine tests

- **Reference scenarios.** Short scripted situations with outcomes known from the reference: shots for a tower to kill each minion type, the time for waves to meet, the last-hit window on a caster minion at level 1, kill credit on a shared tick.
- **Invariants,** checked every tick in test builds. HP stays within bounds. Gold never decreases except at purchase. No entity leaves the lane. Timers are never negative. No value is a NaN. Entity counts stay within capacity. No unit attacks faster than its attack speed.
- **Symmetry.** A full game with mirrored commands gives a mirrored state at every tick, equal in value (the sign of a zero aside, see §5.3).
- **Determinism.** Replays reproduce state digests, natively and in the browser build. A snapshot restored mid-game continues identically.
- **Property tests.** Random command streams never break an invariant or crash the engine.
- **Conservation.** Gold paid out equals the value of what died.

### 15.4 Changing the ruleset

A change to a ruleset value or a mechanic needs an entry in decisions.md with its kind under §3 and its evidence. Design rule 6 decides what is allowed after a freeze.

### 15.5 Audits

An independent agent with no context beyond the repository audits the project at four points: after the wave mechanics (S2), after the full simulator and before any self-play on the lane (S5), after the trainer's feasibility gate (R1), and before any claim from a campaign (R3). The audit of 2026-12-10 is the model. Its findings go to the owner unedited.

## 16. Visualization

The viewer runs the engine itself, compiled to WebAssembly, in the browser. A server does not simulate anything. That gives one implementation of the rules, a sandbox that works offline, and a demo that can be hosted as static files.

A replay recorded in training loads in the viewer and plays back exactly, and a session recorded in the viewer replays in Python (§5.5).

The engine ticks 30 times per second and a display refreshes 60 to 144 times. The viewer interpolates positions between ticks for drawing only. Slow motion and stepping show true ticks.

Features, in the order the roadmap delivers them:

1. Top-down rendering of the lane, towers, minions and projectiles, with pause, single-tick stepping, and speeds from slow motion to fast forward.
2. Entity inspection: click a unit to see its stats, target, timers and current command.
3. Overlays: attack ranges, acquisition ranges, target lines, experience range, tower aggro.
4. Human control of a champion with the mouse and keyboard, through the same command interface the agents use. An option applies the agents' decision interval and observation delay to the human, so the owner can feel what the agent is given.
5. A scripted opponent to play against, running in the browser.
6. A scenario editor: place units, set HP, levels and gold, save the state, and load it as a test input.
7. Replay loading, scrubbing by snapshot, and branching: resume play from any point of a replay.
8. For trained agents, later: action probabilities, the aiming distribution drawn on the lane, and the value estimate over time.

Human vs Agent in the browser needs the policy network to run there. The plan is to export it to ONNX and run it with a browser runtime. Stage R1 checks that the chosen network can be exported, so that the option stays open.

The presentation is original: our own shapes, colours and names.

## 17. Deferred: the jungle and vision

Deferred until the isolated lane is validated and trained. The intended design is unchanged from the proposal.

- A gank is an arrival process. At a random time a scripted enemy unit walks from the side of the lane toward the player and fights by simple rules.
- A ward gives sight of the approach path. Its value is the warning time it gives. Nothing multiplies a probability.
- The lane gains side entrances and the wall assumption of §6.1 is revisited.

V1's lesson applies: its Ward lost by arithmetic because its benefit was a discount on a probability. In V2 the benefit must come from what the agent does with the information.

## 18. Open questions that need the owner

The full list with recommendations is in decisions.md. The ones that shape the first stages:

1. Which patch to pin, and which season systems to exclude (D-14).
2. Which strategies a 1v1 mid lane without a jungle really shows, and whether the lane should be longer (O-17).
3. Whether to accept the early trainer work on single-agent tasks (D-35).
4. Whether champions collide with minions (O-3).
5. Whether Grasp can pick up minions, and whether the passive exists (O-5, O-6).
6. Bounties, first blood and the first-tower bonus (O-8).
7. The item list (O-7).
8. The engineering recommendations that follow from the choice of C++: compilers, bindings, the mandatory safety checks, and where continuous integration runs (D-41 to D-46, O-20).

## 19. Glossary

- **Tick.** One simulation step of 1/30 s.
- **Decision.** One action choice by an agent, every k ticks.
- **Decision phase.** Which of the k ticks in each interval a player decides on.
- **Snapshot.** A byte copy of the full engine state.
- **Replay.** An initial state, a ruleset and every command with its tick.
- **Ruleset.** The data files holding every constant of the game.
- **Mechanics version.** A number that changes whenever a rule in code changes.
- **Detector.** Evaluation code that finds a named behaviour in a game.
- **Attacker.** A policy trained against one frozen target to measure how exploitable the target is.
- **Counterfactual branch.** Two continuations from one snapshot that differ in one player's plan.
- **Plan search.** A brute-force search over coarse plans from a snapshot against a fixed opponent.
- **Lanchester's square law.** The result that in a fight where every unit shoots, fighting strength grows with the square of the numbers.
- **GAE.** Generalized advantage estimation, the method PPO uses to turn rewards and value estimates into a learning signal.
- **Bootstrapping.** Using the critic's own estimate of the future in place of rewards not yet seen.
- **Equivalence test.** A statistical test that two quantities differ by less than a stated margin.
