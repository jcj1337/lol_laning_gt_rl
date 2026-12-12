# V2 decision log

This is the living record of what has been decided for V2, by whom, and on what evidence. [design.md](design.md) explains the reasoning at length. This page is the index and the authority on status.

## How to use this log

Each entry has an id that never changes and one of four statuses.

| Status | Meaning |
|---|---|
| **agreed** | The owner decided it. Change it only with the owner. |
| **recommended** | An agent proposes it, with reasons. It is the working assumption until the owner accepts or rejects it. |
| **provisional** | A starting value that a named stage will test. Expect it to change. |
| **open** | A question nobody has answered. The entry says who answers it and when. |

Ids starting with D are decisions. P marks a provisional value. O marks an open question. H marks a research hypothesis.

To add an entry, append it to the right table and add a line to the change log at the bottom. Never delete an entry. When a decision is replaced, set its status to "superseded by D-xx" and keep it.

A significant architectural or mathematical decision also gets a full record below the tables, with five parts: the problem, the alternatives, the tradeoffs, the choice with its reason, and the evidence.

## Agreed with the owner

The owner gave these in the planning conversation of 2026-12-12. The brief itself is not in the repository. This table and [workflow.md](workflow.md) are its record.

| Id | Decision |
|---|---|
| D-01 | V2 lives in this repository. V1 stays reproducible and unchanged. |
| D-02 | V2 is an independent engine. It does not extend V1's engine or its configuration. |
| D-03 | The game is an isolated 1v1 mid lane with continuous two-dimensional positions and individually simulated minions, towers, projectiles and champions. |
| D-04 | Both players control the same original mage. Syndra is the mechanical reference. Presentation is original. |
| D-05 | The agent controls the champion through persistent low-level commands. The engine provides no combos, automatic dodging or strategic actions. |
| D-06 | Simulation rate, decision rate and perception delay are separate parameters. |
| D-07 | No hit probabilities and no aiming noise at the start. |
| D-08 | The reward is the incremental zero-sum earned-gold difference, with no other reward terms. |
| D-09 | Items come from a fixed build, bought automatically. Ability ranks follow a fixed order. |
| D-10 | The jungle and vision are deferred until the isolated lane is validated. |
| D-11 | The first objective is a mechanically convincing, playable, validated simulator. Reinforcement learning comes after. |
| D-12 | The owner reviews modelling assumptions and mechanical behaviour at planned review points. |
| D-40 | The engine is written in modern C++20, not Rust. Decided by the owner on 2026-12-12, after reviewing the specification and the Rust spikes. The owner wants practical C++ and systems programming experience from this project. Full record below. |

## Recommended, awaiting the owner

| Id | Recommendation | Reason in brief | Design section |
|---|---|---|---|
| D-13 | Two towers per side. The outer tower has plates and can fall. The inner tower cannot be destroyed. The fountain kills an enemy champion that enters. | The lane keeps a meaning after the first tower falls, the game never ends, and minions never pile up in a base. | §6.1 |
| D-14 | Pin the reference patch at 26.23, the patch of the pages we collected. Exclude the season systems Bulwark, Crystalline Overgrowth, the mid-lane quest and the backdoor reduction. | Current pages are the ones we can source. The excluded systems add rules without adding a studied strategy. The owner may prefer an older patch they know better. | §8.3, §11 |
| D-15 | **Superseded by D-40.** Write the core engine in Rust, with Python bindings for training and a WebAssembly build for the viewer. | Full record below. | §5.2 |
| D-16 | Use a fixed tick of 1/30 s. Each phase of a tick reads the state from the start of the phase. Ties break by a key that maps through the mirror. | Matches the reference server rate. No slot gets an advantage. | §5.4 |
| D-17 | Keep the whole state in fixed-capacity, padding-free plain-data arrays, with mirrored slot allocation, so a snapshot is a byte copy and the game is symmetric bit for bit. | Snapshots, replays, digests and counterfactual branches all follow from it. | §5.3 |
| D-18 | Use only correctly rounded floating-point operations in the core, enforced by a lint. Compare native and browser digests in continuous integration at every stage. | Needed for identical replays in both builds, in both directions. | §5.5 |
| D-19 | Keep constants in data files with a provenance class each. No feature flags for mechanics. A mechanics version number changes with every rule change. Reproduce old results by git tag. | V1's 159 fields and 17 presets came from keeping every old ruleset runnable in one code base. | §5.6 |
| D-20 | Put all V2 code under `v2/`, with the Python package named `lanesim` and its own virtual environment. `lanesim` does not import `lanegame`. Port the few generic V1 pieces once. | Keeps V1 untouched and V2 free to change. V1's weight pins need its CPU build of PyTorch. | §5.7 |
| D-21 | Tag V1 as `v1-final`. Each stage has a `v2/<stage>` branch, merged to `main` on acceptance. The owner commits, merges and tags, or asks an agent to. | Short branches, visible milestones, and the owner's existing practice. | §5.7 |
| D-22 | Treat the end of a training game as a truncation with a bootstrapped value. Minute 14 is an evaluation checkpoint. | Full record below. | §4.3, §13.3 |
| D-23 | Specify the discount in seconds, as a half-life. | Full record below. | §4.4, §13.2 |
| D-24 | Define the observation by a field table: the visible world, own HP and own position as of d ticks ago, the agent's own commands, cooldowns, mana and mask as of now. | Planned sequences run at full speed, reactions are delayed, and no field leaks an enemy action early. | §12.2 |
| D-25 | The engine emits one canonical observation (entity table, own state, events). Network-specific encodings are adapters. | No commitment to an architecture. | §12.2 |
| D-26 | Discretize aiming as 32 directions by 8 distances relative to the champion. Sample the verb first, then its parameters. Grasp is two verbs. | Every published MOBA system uses a discrete grid, and its coverage can be computed. | §12.3 |
| D-27 | Turn off automatic target acquisition for champions. Keep attack-follows-target and the single command buffer. | The first is automation of a decision. The other two are execution of one stated intent. | §9.2 |
| D-28 | Introduce the kit in the order basic attacks, Orb, Repel, Grasp, Barrage. | Each step adds one testable interaction. | §9.4 |
| D-29 | Run the engine, the observation module and the scripted controllers in the browser for the viewer. No simulation server. | One implementation of the rules. Static hosting for the demo. | §16 |
| D-30 | Schedule Human vs Human last. | It needs networking and adds nothing to validation. | §4.8 |
| D-31 | Validate waves without champions first. Calibrate undocumented values only against low-level measurements, and sweep them. | Wave strategies depend on minion rules more than on anything else, and those rules are the least documented. | §4.2 |
| D-32 | Freeze behaviour detectors and predictions at S5. Validate each detector on labelled clips. Every detector and every "it pays" test must fail five control policies. | V1's audit found that control policies passed its behaviour tests and that no behaviour was predicted in advance. | §15.2 |
| D-33 | Keep calibration targets (low-level measurements) and validation targets (wave-level outcomes) as separate lists. Validation targets never set a value. After a ruleset is frozen for self-play, only reference evidence that predates the run can change it. Anything else is an intervention. | V1 tuned mechanics from learned play and from scripted play. A rule about dates can be audited. A rule about motives cannot. | §3 |
| D-34 | Use stage names S0 to S5, R0 to R4, X1 to X3 for V2. | V1 already uses M1 to M6. | roadmap |
| D-35 | Build and test the trainer on single-agent tasks with computed optima once the basic-attack lane exists. Run no self-play on the lane before the S5 freeze. | Learning late that the trainer cannot work would be costly. This is an exception to the letter of D-11, so the owner decides. | §4.10 |
| D-36 | Give each player a decision phase drawn per game. | With equal phases every reaction to an enemy command is exactly 267 ms, a rhythm agents could learn. | §12.1 |
| D-37 | Fix the observation delay at 5 ticks from human reaction data. Study aiming noise or action caps only as named variants. | The reaction model must not be chosen by looking at what agents do. | §4.5 |
| D-38 | The engine and evaluation are bit-reproducible. Training is reproducible statistically, by seed. | GPU recurrent layers are not deterministic by default. | §5.5 |
| D-39 | Report every "does it pay" result both undiscounted and under the training discount. Add a brute-force plan search at S5 as a second opinion to scripted opponents. | An agent is right to ignore payoffs beyond its horizon. Without the search, a missing behaviour cannot be told apart from a failure to learn. | §13.2, §15.1 |
| D-41 | Build with CMake presets and Ninja. Clang is the main compiler on Windows. Emscripten, which is also Clang, builds the browser module. The Microsoft compiler is a second native compiler in continuous integration. | One front end and one set of float flags for the native and browser builds. Clang has the sanitizers and the lint. A second compiler shows that the digests do not depend on one compiler. S0 measured equal speed and equal digests on all three. | §5.2, §5.5 |
| D-42 | Bind Python with pybind11. Arrays cross as typed NumPy arrays, checked once at the boundary, never converted. The interpreter lock is released while the engine steps. Package with scikit-build-core. | pybind11 is the most documented choice and worked on the first attempt at S0. nanobind is faster per call, which does not matter at one call per decision step. scikit-build-core is not yet tried. | §5.7, §14.2 |
| D-43 | Build the browser module with Emscripten behind a plain C interface, with no Embind and no generated JavaScript objects. The viewer wraps it in a small hand-written TypeScript module. | The S0 module is 17 KB and imports nothing. State bytes and digests are read from the module's memory, so no number passes through JavaScript. | §5.5, §16 |
| D-44 | Replace the Rust compiler's safety checks with a fixed set: warnings as errors on two compilers, the test suite under AddressSanitizer and UndefinedBehaviorSanitizer natively and as WebAssembly, ThreadSanitizer on Linux, a canary test that proves the sanitizers are on, bounds-checked containers in release builds, and a lint that bans non-reproducible float functions. | C++ does not reject memory errors, data races or undefined behaviour. S0 showed each check working on the toy and measured bounds checking at about 4% of single-core speed. | §5.2 |
| D-45 | Step games in parallel on an engine-owned pool of threads with a parallel loop over games. Each game is touched by one thread per call. No threads in the browser build. | Games do not interact, so no locking of game data is needed and results do not depend on the thread count. S0 verified both. A 130-line pool is enough. A library (oneTBB, OpenMP) can replace it if profiling at R0 says so. | §14.2 |
| D-46 | Keep all S0 code under `v2/spikes/`. Production code never includes, links or imports it. | The spikes are disposable. The engine's state layout is the most expensive decision to change and should be designed at S1, not inherited. | §5.7 |

## Provisional values

| Id | Value | Tested at |
|---|---|---|
| P-01 | Decision interval k = 4 ticks (133 ms) | R2, by criteria that ignore strategy |
| P-03 | Discount half-life: two pre-registered arms, 60 s and 300 s | R2, R3 |
| P-04 | Training games cut at a time drawn between 16 and 20 minutes, a share extended to 25 | R2 |
| P-05 | Lane positions: outer towers ±1,880, inner towers ±3,650, spawns ±8,400, fountains ±9,800, half-width 600 | S0 |
| P-06 | Capacities: 96 minions, 128 projectiles, 16 spell entities | S1 |
| P-07 | Recurrent policy (GRU), separate value network with normalized targets, λ = 0.95, annealed entropy | R1 |
| P-08 | Throughput: 30,000 agent decisions per second end to end. The engine needs at least 40,000 ticks per second per core to stay clear of the GPU limit. Measured 2026-12-12: the trainer alone reaches 97,000 samples per second on synthetic observations (see "Measurements"). | S0, R1 |
| P-09 | Every minion value marked "recollection" or "unknown" in reference_mechanics.md | Sourced at S0, measured and swept at S2 |

P-02 (the observation delay) became decision D-37.

## Open questions

| Id | Question | Recommendation | Who decides, when |
|---|---|---|---|
| O-1 | Is the compute budget enough for wave management to emerge, not only last-hitting and trading? | Unknown. Stages S0 (GPU spike) and R1 are the gates. | Evidence, R1 |
| O-2 | Does perfect mechanical play make two identical ranged champions stop trading? | Measure trade frequency in the pilots. Any response is a named variant (D-37). | Evidence, R2 |
| O-3 | Do champions collide with minions? | Start without. Record the simplification. | Owner, S3 |
| O-4 | How do minions spread out and steer around each other? The reference is undocumented. | Soft separation, calibrated on low-level observations of wave shape. | Owner, S2 |
| O-5 | Can Grasp pick up minions? | No, orbs only. | Owner, S4 |
| O-6 | Does the ability passive exist? | No. | Owner, S4 |
| O-7 | Which items, in which order, and do item procs exist? | Start with stats only on the build in reference_mechanics.md. The owner fixes the list. | Owner, S5 |
| O-8 | Bounties, first blood and the first-tower bonus? | Exclude all three. | Owner, S5 |
| O-9 | Should projectiles in flight appear in the observation, or a per-minion summary of incoming damage? | Raw projectiles, capped in number. A summary would be computed judgment. | Owner and evidence, R0 |
| O-10 | Is the polar grid fine enough, or is "aim at a unit plus an offset" needed? | Compute the coverage at R0 and decide from the number. | Evidence, R0 |
| O-11 | Does the critic see privileged state, and in what form? | Test a critic that sees the policy's history plus the full state. | Evidence, R2 |
| O-12 | Opponent sampling: pure self-play, or a mix with past snapshots? | Compare on exploitability. V1 found the mix bought nothing. | Evidence, R2 |
| O-13 | Are the lane edges walls, or open ground? | Walls until the jungle stage. | Owner, S1 |
| O-14 | How much start-state variation in training? | A reported hyperparameter, chosen at R2. | Evidence, R2 |
| O-15 | Potions: excluded, or an item with an explicit use command? | Excluded at the start. | Owner, S5 |
| O-16 | Does native-to-browser replay equality hold? | Test at S0 and at every stage after. Fallbacks are in design.md §5.5. Answered yes at S0 for the toy's operation set, in Rust and in C++. | Evidence, S0 |
| O-17 | Which strategies does a 1v1 mid lane without a jungle really show? Should the lane be longer, like a side lane, for the freeze studies? | The owner's judgment first. Then the L2 results. | Owner, S0 and S5 |
| O-18 | Who gets the kill when a champion's hit and a minion's hit are lethal only together on one tick? | Order by the tick the attack began, ties to the non-champion. Check against the reference in practice mode. | Owner, S3 |
| O-19 | Which equilibrium-seeking method for one campaign arm? | Regularize toward a lagged policy. Decide after reading the current literature. | Evidence, R2 |

| O-20 | Where does continuous integration run, and does it include Linux? ThreadSanitizer needs Linux, and a Linux build with GCC would be a fourth compiler for the digest comparison. | GitHub Actions with a Windows job and a Linux job. Until then the thread pool has no race detector behind it. | Owner, S0 |
| O-21 | When is the Rust toy deleted? | When S1 closes. Its results stay in `artifacts/v2/s0/` and its code stays in git history. Until then it is the baseline for re-measuring. | Owner, S1 |
| O-22 | Which C++ test framework and which TOML parser does the engine use? | doctest and toml++, both single-header. Decide at the start of S1 after a short trial. | Evidence, S1 |

## Research hypotheses

A hypothesis is recorded before the evidence exists. Stage S2 adds numeric predictions to H-1a to H-1c from a worked model before running the scenarios. When a stage tests a hypothesis, add the result and a link here.

| Id | Hypothesis | Tested at | Result |
|---|---|---|---|
| H-1a | With no champions, symmetric waves keep their fight within a band around the midpoint indefinitely. | S2 | |
| H-1b | A one-time surplus on one side grows over the following waves while the fight is on that side's half of the lane, and stops growing or reverses beyond the midpoint. | S2 | |
| H-1c | After a wave dies at the enemy tower, the next fight moves back toward the pusher's side. | S2 | |
| H-2 | A scripted controller that only last-hits and positions itself holds the fight outside its own tower's range for at least 90 s (three waves) against an unattended enemy wave. | S3 | |
| H-3 | A compiled core steps a 60-entity scene at 100,000 ticks per second per core or better. (Written for Rust, restated for C++ after D-40.) | S0 | Confirmed on the toy scene: 319,000 in Rust, 329,000 in C++. See "Measurements". |
| H-4 | The trainer reaches the stated fraction of the searched optimum on every small task of design.md §14.4, including the memory task. | R1 | |
| H-5 | Last-hitting and trading emerge at both half-lives (60 s and 300 s). Wave-level behaviours, if they pay at L2, appear at 300 s and not at 60 s. | R3 | |
| H-6 | Agents learn the Orb then Repel stun without any shaped reward. | R3 | |
| H-7 | Agents act on the enemy's Repel cooldown, which they can know only by remembering the cast. | R3 | |

Held-out behaviours, which are predicted but not used for any design choice, are named at S5 with the owner.

## Measurements

### Gate G0a, the GPU spike (2026-12-12): passed

**Result.** Recurrent PPO on synthetic observations trains at 97,600 agent samples per second on the RTX 3060 (median of 5 iterations, range 95,900 to 98,300, and 96,900 on a repeat at the end of the sweep). The gate was 30,000.

**Setup.** 2,048 agents, 64-step sequences, 768 observation values, a GRU policy of width 256 with the four action heads, a separate GRU value network, 1.87 million parameters, 3 epochs, 32-bit floats, PyTorch 2.14.1 with CUDA 13.0. Each decision copies observations to the GPU and actions back to the CPU, as the real loop will. Peak GPU memory was 1.65 GB.

**What limits it.** Two different things.

- The rollout is bound by a fixed cost per decision of about 7 ms, not by GPU arithmetic. The step time stayed between 6.5 and 7.2 ms from 512 to 2,048 agents, so rollout throughput rose in proportion to the batch.
- The update is bound by GPU arithmetic. It held 447,000 to 469,000 sample-epochs per second from 2,048 to 8,192 agents, fell to 185,000 at width 512, and rose to 911,000 at width 128.

| Variant | Samples per second |
|---|---|
| Primary (2,048 agents, width 256, 3 epochs) | 97,600 |
| 512 agents | 44,200 |
| 1,024 agents | 69,600 |
| 4,096 agents | 112,600 |
| 8,192 agents | 121,600 |
| Width 512 | 48,000 |
| Width 128 | 111,900 |
| 1,536 observation values | 79,400 |
| 1 epoch | 173,800 |

**What it does not include.** No game is simulated, so the engine's time comes on top. Sequences have no mid-sequence resets. There are no past-opponent networks, no privileged critic input and no logging. The real trainer will be slower. The 30,000 planning figure now looks conservative, and it stays until R1 measures the real loop.

**What follows.**

- At this rate the engine must supply about 195,000 ticks per second in total to keep up, which is about 39,000 per core on five cores. That matches the 40,000 line in gate G0b.
- Large batches are cheap. Going from 512 to 2,048 agents more than doubled throughput.
- Network width is the expensive choice. Doubling it to 512 halved throughput.
- One unexplained number: the width-128 rollout step took 11.6 ms, slower than width 256. It was a single configuration and was not investigated.

**Record.** `artifacts/v2/s0/gpu_ppo_spike.json`. Rerun with `C:/Users/light/.venvs/lanesim/Scripts/python.exe v2/spikes/gpu_ppo_spike.py`.

### Gates G0b and G0c, the engine spikes (2026-12-12): passed

These are the Rust measurements, kept as the baseline. The C++ repeat follows in the next section. All numbers are from a throwaway toy scene, now in `v2/spikes/rust/crates/toy`: 60 units in two mirrored teams that march, pick the nearest enemy, separate when they overlap, and attack in melee or with homing projectiles. It follows the planned design: padding-free plain-data state, phases that read the state from the start of the phase, fractional integer timers, and only correctly rounded float operations. It is not the game. The real engine does more work per tick.

**G0b, engine speed: passed.** 319,000 ticks per second on one core (median of 5 runs of 300,000 ticks, range 300,000 to 324,000). The gate was 100,000.

| Threads | Ticks per second, total | Per thread |
|---|---|---|
| 1 | 319,000 | 319,000 |
| 5 | 1,246,000 | 249,000 |
| 6 | 1,382,000 | 230,000 |
| 12 | 1,921,000 | 160,000 |

The machine has 6 cores and 12 hardware threads. Beyond 6 threads each extra thread shares a core, which is why the per-thread rate falls. Every run produced the same death count and digest, so the timed work was real and identical.

**G0c, native and browser replay: passed.** The native Windows build, the WebAssembly build under Node 24, and the WebAssembly build in headless Edge gave identical state digests at all 300 checkpoints of a 30,000-tick run, in which 1,843 units died and 19,147 projectiles flew. Open question O-16 is answered yes for this operation set. The test must keep running as the real engine grows.

**Batched stepping from Python: passed.** One call steps every game on Rust threads with the interpreter lock released and writes observations into NumPy arrays in place. Python never loops over games.

| Games | Threads | Ticks per second | Agent decisions per second |
|---|---|---|---|
| 256 | 1 | 247,000 | 123,000 |
| 1,024 | 5 | 1,070,000 | 535,000 |
| 1,024 | 6 | 1,261,000 | 631,000 |
| 1,024 | 12 | 1,533,000 | 766,000 |
| 4,096 | 5 | 1,040,000 | 520,000 |

A cut game returns its final observation separately from the next game's first one, and a test checks that the two differ.

**Trainer and engine in one loop.** With the toy engine stepping inside the PPO loop, the whole loop ran at 80,400 samples per second (2,048 agents, 5 engine threads), 87,200 with 12 engine threads, and 93,800 at 4,096 agents. Without the engine the same run gave 96,800. The engine costs about 4 ms per decision step here because the loop waits for it. It does not slow the GPU update.

**Things the spikes taught.**

- Mirror symmetry holds exactly in value but not in the sign bit of a zero. A sum that reaches zero is +0 for both teams. Design §5.3 is corrected.
- The float lint works: it flagged `sin`, `powi` and `max` in a probe. It only warns by default, so the core crate must deny it.
- The MSVC build tools were already installed. Rust 1.100.1, PyO3 0.30 and maturin 1.16 built a Python 3.13 extension on the first attempt.
- Decision D-15 (Rust) has its evidence. The engine is 5 to 8 times faster than the GPU can consume. (D-15 was later superseded by D-40.)

**Records.** `artifacts/v2/s0/`: `toy_bench.txt`, `toy_digests_native.txt`, `batch_spike.json`, `gpu_ppo_spike_engine.json`. The commands are in the root `CLAUDE.md`.

### The C++ repeat of the engine spikes (2026-12-12): passed

After the owner chose C++ (D-40), the engine, determinism and batching spikes were ported to C++20 in `v2/spikes/cpp` and measured against the Rust toy. The port keeps the Rust toy's state layout, phases and arithmetic. The GPU-only spike (G0a) has no engine in it and was not repeated.

**Verdict.** C++ is feasible. Both gates pass with the same margins as Rust: 329,000 ticks per second on one core (gate 100,000) and 90,200 agent samples per second with the engine inside the PPO loop (gate 30,000). No measurement separates the two languages by more than the run-to-run spread. The C++ replay digests equal the recorded Rust digests byte for byte on every build we tried.

**How it was measured.** The machine was in use during the runs, so every comparison alternates the sides (Rust, C++, Rust, C++, ...). All builds are optimized release builds for the baseline x86-64 instruction set, with link-time optimization, as the Rust build was. Compilers: Rust 1.100.1, Clang 23.1.7, Microsoft C++ 19.51, Emscripten 7.0.5. The Rust numbers below are from these alternating runs, not from the morning's record above, because the machine's state differs between sessions.

**G0b, engine speed.** Ticks per second, total. Each cell is the median over 4 rounds of a program that itself takes the median of 5 runs of 300,000 ticks. The range is over the 4 rounds. Every run of every build produced the same death count (18,558) and digest byte, so the timed work was real and identical.

| Threads | Rust | C++, Clang | C++, Microsoft | C++, Clang, bounds-checked |
|---|---|---|---|---|
| 1 | 314,000 (301,000 to 320,000) | 329,000 (323,000 to 333,000) | 332,000 (322,000 to 338,000) | 317,000 (307,000 to 321,000) |
| 5 | 1,371,000 (1,220,000 to 1,406,000) | 1,283,000 (1,247,000 to 1,309,000) | 1,347,000 (1,261,000 to 1,356,000) | 1,262,000 (1,236,000 to 1,271,000) |
| 6 | 1,528,000 (1,516,000 to 1,548,000) | 1,457,000 (1,297,000 to 1,505,000) | 1,559,000 (1,532,000 to 1,606,000) | 1,463,000 (1,360,000 to 1,480,000) |
| 12 | 1,811,000 (1,750,000 to 1,851,000) | 1,826,000 (1,737,000 to 1,869,000) | 1,981,000 (1,880,000 to 1,994,000) | 1,753,000 (1,685,000 to 1,923,000) |

On one core C++ is about 5% ahead of Rust, which is at the edge of the spread. With several threads the ranges overlap, and the order of the sides changes from row to row. The largest gap, Rust ahead of Clang by 6% at 5 threads, reverses in the batched path below, which is the path training uses. We did not profile. From the code, the single-core rate is bound by the pairwise distance loops of target selection and separation.

The last column is the cost of safety. Bounds-checking every `array[i]` in the optimized build costs about 4% on one core.

**Batched stepping from Python.** One `Batch.step` call steps every game on C++ threads with the interpreter lock released. Ticks per second, median of 3 alternating rounds, each the median of 5 runs of 300 calls. Death counts were identical between the languages in every configuration.

| Games | Threads | Rust | C++ |
|---|---|---|---|
| 256 | 1 | 251,000 (250,000 to 257,000) | 266,000 (260,000 to 270,000) |
| 256 | 5 | 1,048,000 (940,000 to 1,051,000) | 1,140,000 (1,114,000 to 1,153,000) |
| 1,024 | 5 | 1,124,000 (1,044,000 to 1,137,000) | 1,153,000 (1,114,000 to 1,171,000) |
| 1,024 | 6 | 1,337,000 (1,170,000 to 1,364,000) | 1,267,000 (1,226,000 to 1,296,000) |
| 1,024 | 12 | 1,606,000 (1,493,000 to 1,688,000) | 1,576,000 (1,498,000 to 1,644,000) |
| 4,096 | 5 | 1,137,000 (1,098,000 to 1,159,000) | 1,165,000 (1,104,000 to 1,202,000) |

`v2/spikes/compare_backends.py` goes further than equal counts. Over 400 calls of 96 games with random commands and short games, the two modules wrote identical bytes into every observation, final observation, reward and flag array, with 5 Rust threads against 3 C++ threads. The C++ module also refuses an array of the wrong dtype, shape, layout or writeability. The Rust spike took raw addresses and checked nothing.

**Trainer and engine in one loop.** The existing GPU spike, unchanged except for a `--backend` switch. Samples per second, median of 3 alternating rounds, each the median of 5 iterations after 2 warm-up iterations.

| Configuration | Rust engine | C++ engine |
|---|---|---|
| No engine (the same code on both sides) | 109,900 (104,900 to 112,900) | 115,500 (114,400 to 121,900) |
| 2,048 agents, 5 engine threads | 90,100 (86,500 to 92,500) | 90,200 (85,300 to 95,400) |
| 2,048 agents, 6 engine threads | 91,300 (88,700 to 93,700) | 90,600 (85,600 to 95,900) |
| 2,048 agents, 12 engine threads | 102,800 (94,700 to 103,700) | 94,700 (83,100 to 102,200) |
| 4,096 agents, 5 engine threads | 104,400 (99,200 to 110,900) | 106,300 (87,900 to 109,500) |

The first row runs identical code on both sides, so its 5% gap is the noise of this measurement. No engine row differs by more than its spread. The loop is bound by the trainer, as before: the engine adds about 4.5 ms to a decision step of about 6 ms, and the GPU update is unaffected.

**G0c, replay equality.** The C++ toy prints the same 300 digests as the file recorded from the Rust toy (`artifacts/v2/s0/toy_digests_native.txt`) in all of these builds:

| Build | Result |
|---|---|
| Windows, Clang 23, optimized | equal |
| Windows, Microsoft C++ 19.51, optimized | equal |
| WebAssembly (Emscripten 7.0.5) under Node 24 | equal |
| WebAssembly in headless Edge 159 | equal |
| Linux, GCC 15.3, optimized (in a container) | equal |
| Windows, Clang, with AVX2 and FMA instructions enabled | equal |

Two languages, four compilers and three platforms produce one byte sequence over 30,000 ticks. The WebAssembly module steps at about 230,000 ticks per second in Node (the Rust one at about 240,000), which is 70% of native speed and far more than a viewer needs.

**What breaks replay equality.** We built the toy with settings the design forbids and counted how many of the 300 checkpoints still matched (`v2/spikes/cpp/fp_probe.sh`).

| Compiler setting | Checkpoints equal |
|---|---|
| The spike's flags, with AVX2 and FMA instructions available | 300 of 300 |
| Clang `-ffp-contract=on` or `fast`, FMA available | 1 of 300 |
| Clang `-ffast-math` | 0 of 300 |
| Microsoft `/arch:AVX2` | 300 of 300 |
| Microsoft `/fp:fast` | 1 of 300 |
| Microsoft `/fp:contract` with `/arch:AVX2` | 1 of 300 |

`-ffp-contract=on` is Clang's default. With it, a build for a newer processor fuses `a * b + c` into one instruction, rounds once instead of twice, and diverges from the browser build within 200 ticks. The spike sets `-ffp-contract=off` in every build. This hazard did not exist in Rust, which never fuses on its own.

**Memory safety and undefined behaviour.**

- The tests pass under AddressSanitizer and UndefinedBehaviorSanitizer with Clang on Windows, with Emscripten as WebAssembly under Node, and with GCC on Linux.
- The tests, which include the thread pool test, pass under ThreadSanitizer with GCC on Linux. ThreadSanitizer does not exist on Windows.
- A canary program commits a heap overflow, a use after free, a signed overflow, an out-of-range float conversion, a float division by zero, an out-of-range array index and a data race. Every sanitizer build stops on each error it is responsible for. Without the canary, a passing run would not show that the sanitizers were on.
- The code compiles with no warnings under `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wdouble-promotion` on Clang, Emscripten and GCC, and under `/W4` on the Microsoft compiler, all as errors.
- clang-tidy reports nothing on the spike. Its lint for banned float functions reports all six calls in a probe file and does not report `sqrt`.

**Things this round taught.**

- The first version of the float lint matched nothing, because of how the check reads its patterns, and reported a clean result. The probe file exposed it. A check needs a test that it can fail.
- GCC refused to compile the use-after-free canary, because it saw the error at compile time. Compilers catch some of these errors. The sanitizers are for the rest.
- On Windows, a C++ program that prints text writes CRLF line endings. Digest and replay files must be written in binary mode, or comparisons fail on the line ending and not on the content.
- Two more compilers cost little. The Microsoft and GCC builds each took minutes to add, and each is an independent check on the digests.

**Limits.**

- The toy is not the game. The real engine does more work per tick and has more kinds of state. Both languages face that equally.
- The machine was not idle. Alternating runs spread the disturbance over both sides, but spreads of 5 to 10% remain, so differences of that size are not established in either direction.
- No profiler was run. What limits each number is inferred from the code and from the step times.
- Sanitizers report errors only on code paths that the tests execute. They do not prove memory safety, as the Rust compiler did.
- ThreadSanitizer ran once, by hand, in a container. It is not yet part of any automated check (O-20).
- The Python extension was not run under a sanitizer. Loading an instrumented module into the stock interpreter needs extra setup that we left for S1.
- Packaging through `pip install` (scikit-build-core, D-42) is not tried. The spike installs its module with `cmake --install`.
- The design's rule that the engine sets the floating-point control state at step entry is not tested in either language.

**Records.** `artifacts/v2/s0_cpp/`: `native_compare.json`, `rounds/` (every batching and PPO round for both engines), `fp_probe.txt`, `sanitizer_tests.txt`, `linux_checks.txt`, `wasm_speed_node.txt`, `toy_digests_native_clang.txt`. The commands are in the root `CLAUDE.md`, and [walkthroughs/s0_cpp.md](walkthroughs/s0_cpp.md) explains the code.

## Full decision records

### D-15: the engine language (superseded by D-40)

**Problem.** One V2 game has about 32,000 ticks and 8,100 decisions per agent. V1's Python engine ran 2,200 to 3,500 turns per second per core. The engine must also run in a browser for the sandbox.

**Alternatives.** Python with NumPy. JAX on the GPU. C in the PufferLib style. Rust.

**Tradeoffs.** Python is too slow by about two orders of magnitude. JAX has no official GPU build on native Windows, handles branching logic over a changing number of entities poorly, does not run in a browser, and would compete with the network for a GPU that is already the limit. C has the best published evidence (over 1 million steps per second per core for PufferLib's environments, and browser builds), but its training stack targets Linux, and a memory error in C corrupts state silently. Rust matches C's speed class in principle, builds for Windows and for WebAssembly from one source, and rejects memory errors at compile time. Rust has no published environment of this kind to copy, and it is a new language for the project.

**Choice.** Rust. The code will be written mostly by agents and reviewed by an owner who is learning the area. A compiler that refuses unsafe memory use protects determinism in a way code review cannot. Raw speed does not decide between Rust and C, because either is far faster than the GPU can consume.

**Evidence.** Throughput and platform facts are from the sources in design.md §5.2. The speed of our own engine is unmeasured. Stage S0 measures it (H-3). If it falls below 40,000 ticks per second per core, this decision reopens.

### D-40: C++20 replaces Rust as the engine language

**Problem.** D-15 recommended Rust, and the first S0 spikes were written in it. The owner then reviewed the specification and decided that the engine should be modern C++20. The owner's interests are quantitative development, ML infrastructure and software engineering, where C++ is the working language, and this project is where the owner wants to learn it. The question for S0 was whether that choice costs the project anything it needs: speed, replay equality between the native and browser builds, or the safety that protects determinism.

**Alternatives.** Stay with Rust. Move to C++20. Write the core in C++ and keep Rust for the bindings (not considered further: two toolchains for no gain).

**Tradeoffs.** Speed and replay equality turned out equal, by measurement. Tooling differs in kind. Rust has one build tool and one package manager. C++ needs CMake, a compiler choice per platform and a way to fetch dependencies, and in exchange has several independent compilers that check each other. Safety is the real cost. Rust rejects memory errors and data races at compile time. C++ accepts them, and a silent memory error would corrupt a replay without failing a test. C++ also lets the compiler change float arithmetic (fused multiply-add, fast-math), which Rust never does unasked.

**Choice.** C++20, decided by the owner. The safety gap is closed as far as it can be by design and by checks that run on every change (D-44): a state with no pointers, warnings as errors on two compilers, sanitizers on the whole test suite with a canary that proves they are on, bounds-checked containers in release builds, and a lint and compiler flags for float reproducibility. The choice stays sound as long as those checks stay mandatory and the tests reach every phase of the tick.

**Evidence.** "The C++ repeat of the engine spikes" under "Measurements". In brief: 329,000 against 314,000 ticks per second on one core, 90,200 against 90,100 samples per second with the engine in the PPO loop, identical digests on six builds, identical bytes through the Python boundary. The Rust results and the Rust toy are kept for comparison (O-21).

### D-22: truncation and the evaluation point

**Problem.** The proposal evaluates at minute 14 and randomizes training endpoints between minutes 16 and 20 so that agents cannot exploit the end of the game.

**Alternatives.** A true terminal state at a fixed time. A terminal state at a random time. Truncation with a bootstrapped value.

**Tradeoffs.** A terminal state makes HP, mana, position and unspent gold worthless at the end, so agents play the last minute differently. Randomizing the time blurs that effect but does not remove it. Truncation with a bootstrap removes it to the extent the critic is accurate. The learner never sees an end, so nothing is worthless. The cost is that values late in the game rest on the critic's own estimates.

**Choice.** Truncation with a bootstrap. Keep the random cut time to vary the data, extend a share of games to 25 minutes, and check critic calibration by game-clock bucket. Report minute 14 with a continuation readout.

**Evidence.** Pardo et al. (arXiv 1712.00378). V1 has trained this way since the decision of 2026-10-17. V1's lane-exit study found that raw gold at the checkpoint misled in about two thirds of states, which is why the continuation readout is kept. V1's critic reached an explained variance of only 0.40 to 0.47, which is why the calibration check is added.

### D-23: discounting in seconds

**Problem.** V1's γ = 0.99 applied to turns of about 15 s. V2 decides 7.5 times per second.

**Alternatives.** Copy γ = 0.99. Convert V1's horizon exactly. Choose a half-life in seconds and derive γ.

**Tradeoffs.** Copying 0.99 gives a half-life of 9 s, shorter than one wave. Converting V1's horizon exactly gives γ = 0.99991, a half-life of 17 minutes, which makes value targets too noisy for PPO at this decision rate. A half-life in seconds makes the objective independent of the decision interval and lets us compare with published systems.

**Choice.** γ = 2^(−kΔ / h). The half-life is part of the objective, so it is fixed in advance or run as pre-registered arms, never tuned by looking for behaviours. Start with arms at 60 s and 300 s.

**Evidence.** OpenAI Five (arXiv 1912.06680) and Tencent's 1v1 agents (arXiv 1912.09729) used half-lives near 46 s at the same decision rate, and OpenAI annealed toward 5 minutes. Tallec et al. (arXiv 1901.09732) give the scaling. V1's horizon study (M4.7) found no gain from a shorter horizon on its own game, which does not transfer to this time scale.

## Change log

| Date | Change |
|---|---|
| 2026-12-12 | Log created with D-01 to D-34, P-01 to P-09, O-1 to O-16, H-1 to H-7. |
| 2026-12-12 | Gate G0a measured and passed. "Measurements" section added. |
| 2026-12-12 | Gates G0b and G0c and the batching spike measured and passed. O-16 answered for the toy's operation set. H-3 confirmed on the toy scene. |
| 2026-12-12 | After two independent reviews: D-13, D-16 to D-21, D-24, D-26, D-29, D-31 to D-33 revised. D-35 to D-39 added. P-02 became D-37. P-03, P-07, P-08, P-09 revised. O-11 moved to R2, O-12 repurposed for opponent sampling, O-17 to O-19 added. H-1 split into H-1a to H-1c. H-2, H-3, H-4 and H-5 given numbers. |
| 2026-12-12 | The owner chose C++20 for the engine: D-40 added as agreed, D-15 superseded. The engine spikes were repeated in C++ and passed. D-41 to D-46 and O-20 to O-22 added. H-3 restated. The Rust toy moved to `v2/spikes/rust`. |
