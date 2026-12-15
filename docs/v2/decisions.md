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

## Decided by the owner on 2026-12-14

The owner gave these at the start of the S1 session. The entries they settle keep their rows below, marked "agreed".

| Id | Decision |
|---|---|
| D-41 to D-46 | Agreed as recommended: Clang as the main compiler with the Microsoft compiler for compatibility, pybind11 with scikit-build-core, Emscripten behind a plain C interface, the mandatory safety and determinism checks, the C++ worker pool, and feasibility code kept apart from production code. |
| D-35 | Agreed, in the owner's wording: early isolated learning feasibility experiments may run once the mechanics they need exist. No full-lane self-play before the S5 mechanical validation. |
| O-20 | Continuous integration runs on GitHub Actions with a Linux job and a Windows job. V1 stays reproducible, and its machine-specific weight-pin tests are told apart from its portable correctness tests (D-58). |
| O-21 | The Rust spike stays for now, as historical benchmark evidence. |
| O-17 | The isolated lane should support the study of wave management, trading, spacing, cooldown management, farming, zoning, economic conversion, recall timing and tower pressure. Roaming and external objectives are excluded on purpose. Whether the lane should be longer stays open. |
| D-14 | The proposed reference patch and the mechanical exclusions are kept provisionally. The owner has not verified the mechanics dossier, and review H0 is not done. Agents verify reference values independently where they can and flag assumptions and values that need the owner's knowledge of the game. |

The owner also passed on seven findings from an independent review of the C++ spike, as lessons for the production engine. Where each one went:

| Finding | Where it is handled |
|---|---|
| A reused slot must not let an old projectile follow a new entity | D-47: serials that are never reused |
| No unsafe concurrent calls into one batch while the interpreter lock is released | D-55: an "in use" flag per object. The batch at R0 takes the same guard. |
| Fixed-capacity arrays need explicit overflow handling | D-51: the game is marked failed and reports it. Nothing is dropped. |
| Simultaneous resolution, no iteration-order advantage between teams | D-16 and D-48, with the phase rule written at the top of `tick.cpp` and the symmetry tests |
| Strict float reproducibility across native and WebAssembly | D-18, D-49, D-54, and the cross-build replay check of S1 |
| Command frequency stays provisional | P-01, now with the comparison the owner asked for |
| Targeting grid resolution stays provisional | O-10, now with the comparison the owner asked for |

## Recommended, awaiting the owner

| Id | Recommendation | Reason in brief | Design section |
|---|---|---|---|
| D-13 | Two towers per side. The outer tower has plates and can fall. The inner tower cannot be destroyed. The fountain kills an enemy champion that enters. | The lane keeps a meaning after the first tower falls, the game never ends, and minions never pile up in a base. | §6.1 |
| D-14 | **Kept provisionally by the owner, 2026-12-14. Not verified.** Pin the reference patch at 26.23, the patch of the pages we collected. Exclude the season systems Bulwark, Crystalline Overgrowth, the mid-lane quest and the backdoor reduction. | Current pages are the ones we can source. The excluded systems add rules without adding a studied strategy. The owner may prefer an older patch they know better. | §8.3, §11 |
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
| D-35 | **Agreed by the owner, 2026-12-14.** Build and test the trainer on single-agent tasks with computed optima once the basic-attack lane exists. Run no self-play on the lane before the S5 freeze. | Learning late that the trainer cannot work would be costly. This is an exception to the letter of D-11, so the owner decides. | §4.10 |
| D-36 | Give each player a decision phase drawn per game. | With equal phases every reaction to an enemy command is exactly 267 ms, a rhythm agents could learn. | §12.1 |
| D-37 | Fix the observation delay at 5 ticks from human reaction data. Study aiming noise or action caps only as named variants. | The reaction model must not be chosen by looking at what agents do. | §4.5 |
| D-38 | The engine and evaluation are bit-reproducible. Training is reproducible statistically, by seed. | GPU recurrent layers are not deterministic by default. | §5.5 |
| D-39 | Report every "does it pay" result both undiscounted and under the training discount. Add a brute-force plan search at S5 as a second opinion to scripted opponents. | An agent is right to ignore payoffs beyond its horizon. Without the search, a missing behaviour cannot be told apart from a failure to learn. | §13.2, §15.1 |
| D-41 | **Agreed by the owner, 2026-12-14.** Build with CMake presets and Ninja. Clang is the main compiler on Windows. Emscripten, which is also Clang, builds the browser module. The Microsoft compiler is a second native compiler in continuous integration. | One front end and one set of float flags for the native and browser builds. Clang has the sanitizers and the lint. A second compiler shows that the digests do not depend on one compiler. S0 measured equal speed and equal digests on all three. | §5.2, §5.5 |
| D-42 | **Agreed by the owner, 2026-12-14.** Bind Python with pybind11. Arrays cross as typed NumPy arrays, checked once at the boundary, never converted. The interpreter lock is released while the engine steps. Package with scikit-build-core. | pybind11 is the most documented choice and worked on the first attempt at S0. nanobind is faster per call, which does not matter at one call per decision step. scikit-build-core is not yet tried. | §5.7, §14.2 |
| D-43 | **Agreed by the owner, 2026-12-14.** Build the browser module with Emscripten behind a plain C interface, with no Embind and no generated JavaScript objects. The viewer wraps it in a small hand-written TypeScript module. | The S0 module is 17 KB and imports nothing. State bytes and digests are read from the module's memory, so no number passes through JavaScript. | §5.5, §16 |
| D-44 | **Agreed by the owner, 2026-12-14.** Replace the Rust compiler's safety checks with a fixed set: warnings as errors on two compilers, the test suite under AddressSanitizer and UndefinedBehaviorSanitizer natively and as WebAssembly, ThreadSanitizer on Linux, a canary test that proves the sanitizers are on, bounds-checked containers in release builds, and a lint that bans non-reproducible float functions. | C++ does not reject memory errors, data races or undefined behaviour. S0 showed each check working on the toy and measured bounds checking at about 4% of single-core speed. | §5.2 |
| D-45 | **Agreed by the owner, 2026-12-14.** Step games in parallel on an engine-owned pool of threads with a parallel loop over games. Each game is touched by one thread per call. No threads in the browser build. | Games do not interact, so no locking of game data is needed and results do not depend on the thread count. S0 verified both. A 130-line pool is enough. A library (oneTBB, OpenMP) can replace it if profiling at R0 says so. | §14.2 |
| D-46 | **Agreed by the owner, 2026-12-14.** Keep all S0 code under `v2/spikes/`. Production code never includes, links or imports it. | The spikes are disposable. The engine's state layout is the most expensive decision to change and should be designed at S1, not inherited. | §5.7 |

## Made at stage S1, awaiting the owner's review

Agents made these while building S1. Each is the working assumption until the owner accepts or rejects it at review H1. The walkthrough [walkthroughs/s1.md](walkthroughs/s1.md) explains them with the code.

| Id | Decision | Reason in brief |
|---|---|---|
| D-47 | Every minion carries a serial: its number in its team's spawn order, from 1, never reused in a game. A reference to an entity is a slot plus a serial. This replaces the per-slot generation counter of design.md §5.3. | A stale reference is detectable, as with a generation counter. Mirrored minions share a serial, spawn order is a tie-break that maps through the mirror, and the viewer can tell a new minion in a reused slot from the old one. |
| D-48 | Minion slots are `minions[team][slot]`, 48 per team, which is P-06's 96 in total. Each team fills its own first empty slot. Design.md §5.3 proposed allocating slots in mirrored pairs. | In a mirrored game both teams choose the same slots, so the symmetry holds without pairing. Pairing would waste a slot whenever one of the pair died. No rule reads a slot number. |
| D-49 | Every ruleset value is an integer with a unit (world units, milliseconds, units per second, counts). The parser requires a unit, a provenance class and a source for each, and refuses unknown keys. The ruleset hash is BLAKE3 of one `key=value` line per constant. | An integer parses identically everywhere. A value the engine does not know cannot sit in the file. (Six S1 values are known but drive no rule yet: tower and fountain positions and radii, which the viewer draws.) The hash does not depend on line endings, comments or notes. |
| D-50 | Timers count sub-ticks, thousandths of a tick, in 32 bits. One millisecond is 30 sub-ticks. A game fails with a tick-limit failure at 4,000,000 ticks, about 37 hours. | Every duration in milliseconds is a whole number of sub-ticks, so repeating timers never drift. The limit keeps every timer inside 32 bits, which keeps the state free of 64-bit fields and of padding on both targets. |
| D-51 | When a rule cannot be carried out (no free minion slot, the tick limit, serials exhausted), the engine sets a failure code in the state and never advances that game again. A replay of a failed game records the failing step and must fail the same way on playback. | Nothing is dropped silently. The viewer shows the failure. Batched stepping at R0 counts and resets failed games. |
| D-52 | S1's only command is the sandbox command `PlaceMinion`. Replay format 1 embeds the ruleset's TOML text, names the mechanics version, holds 16-byte command records, a state digest every 30 ticks, and the final digest. | Without champions there is nothing else to command, and a replay with no commands would test little. Embedded digests make every playback a check. |
| D-53 | Mechanics version 1. The tick runs commands, wave spawning, marching and removal, in that order. Minions spawn at (±spawn x, 0) on the first tick at or after their due time, walk along the lane at a constant speed and keep their y. A minion that reaches the enemy's spawn point is removed. | The removal rule is a placeholder so that the lane does not fill up while nothing can die. It goes at S2. Single file follows from the reference's spawn spacing. |
| D-54 | `Game::step` sets the processor's float control state to its default on entry and restores the caller's on exit, and the `Game` constructor does the same while it derives the tick's constants. (The constructor was not covered at first. An independent review found it, and the test now compares every tick.) The file refuses to compile for a processor other than x86-64 or WebAssembly. | A host library can change rounding or switch on flush-to-zero for the calling thread. Design.md §5.5 required this and S0 left it untested. A test now steps under a hostile mode. |
| D-55 | Each Python object that wraps a game carries an "in use" flag. A call that finds it set raises `RuntimeError`. | The interpreter lock is released during a step. Waiting for the other thread would be memory-safe but would make a game depend on thread timing, so the call is refused. |
| D-56 | doctest for C++ tests and toml++ for TOML, both fetched by CMake at a pinned tag. This answers O-22. The browser module imports four host functions that the page supplies as no-ops, which amends D-43's "imports nothing". | Both worked on every compiler and in the browser build at the first attempt. The four imports come from the part of the C++ runtime that toml++ uses. |
| D-57 | Bounds-checked standard containers are on in every build, not in a separate preset. | D-44 asks for them in release builds, and S0 measured the cost at about 4%. A canary proves the check is on in each preset. |
| D-58 | Continuous integration is two GitHub Actions workflows. The V2 workflow has a Linux job and a Windows job. The V1 workflow runs `pytest -m "not reference_machine"`. V1 tests whose pinned values depend on bit-identical PyTorch results carry the marker `reference_machine` and run on the reference machine only. | The owner's answer to O-20. A plain `pytest` on the reference machine still runs everything, so V1's reproducibility check is unchanged. |

## Made at stage S2, awaiting the owner's review

Agents made these while building S2. The owner accepted H1 for progression on 2026-12-14 and asked that uncertain mechanical values be decided provisionally, documented, and flagged. Each entry is the working assumption until review H2. The entries marked **flag** are the ones most worth the owner's attention. [walkthroughs/s2.md](walkthroughs/s2.md) explains them with the code, and [wave_results.md](wave_results.md) says which of them the wave outcomes depend on.

| Id | Decision | Reason in brief |
|---|---|---|
| D-59 | Mechanics version 2. The tick runs commands, wave spawning, target selection, movement with separation, attacks, projectiles, damage and deaths, in that order. The S1 rule that removed a minion at the far spawn point (D-53) is gone: the lane's ends are walls, and a minion dies only by damage. The golden digests are re-pinned with this change. | Stage S2. Nothing is removed without a rule that kills it. |
| D-60 | The ruleset's primary source is the game's own data files for patch 26.24, as published by Community Dragon and read by script (`artifacts/v2/s2/reference_research_2026-12-14.md`). The wiki and the patch 26.1 notes fill what the files lack. The ruleset grew from 19 to 98 values. D-14's pin of 26.23 stays the nominal patch: the files are one patch newer, and the record lists where they differ from the dossier. | A value read from the game's files is exact. The dossier's wiki values came through a summarizing tool, and several were wrong: base HP (the dossier held the values after one upgrade), the spacing inside a wave, the grace delay. |
| D-61 | Lane geometry from the map file. The minion spawn points are 7,632 from the midpoint (half the barracks-to-barracks distance along the mid minion path). The outer towers are at x = ±1,864 and 321 to the side of the path, the inner towers at ±3,649 and 348 to the side. Team 0's towers are at positive y. This replaces most of P-05. The lane stays straight, and its half-width of 600 stays assumed. **Flag.** | The side offset is real and shortens a tower's reach along the path from 750 to 730. The first waves now make contact at 0:51.5, not 0:54. The owner can check that with a stopwatch. |
| D-62 | Minion stats are a base value plus a per-upgrade step, with an upgrade every 90 s from 0:30. A minion keeps the stats of the moment it spawned. The first wave has one upgrade (melee 465 HP). Attack damage steps change after the fifth upgrade, and melee armor grows from the seventh. **Flag:** whether wave 1 has the 0:30 upgrade is read from the wiki's wording. | The files give the base values and the steps. The first melee minion of a game shows 465 or 430 HP, which settles it. |
| D-63 | Wave schedule: 0.8 s between minions (the files) in place of 0.792 (the wiki). The first siege wave is wave 3, which answers O-26 from the patch 26.1 notes and the files. From 14:00 a siege wave has two melee minions, as the owner asked and the files confirm. The siege cadence after 14:00 counts from the last siege wave, which gives 13:30, 14:25, 15:15 (O-23). The changes at 25:00 and 30:00 are not modelled (O-24). | The owner's instruction of 2026-12-14 for the two patch 26.1 rules. The later changes fall outside nearly every game. |
| D-64 | Minion movement speed is 350 and rises by 25 at 10:00, 15:00, 20:00 and 25:00, for every living minion. **Flag:** the wiki says 11:00 to 26:00 (O-25). | The files give a delay of 600 s, an interval of 300 s and four steps. |
| D-65 | Attacks. A unit attacks when its target is in range and its attack timer allows. The attack is a windup, during which the unit stands still, then a hit (melee) or a projectile that follows its target (casters, siege minions, towers). The next attack may begin one attack period after the start of this one. A windup whose target dies is cancelled and the timer is given back. A projectile whose target dies disappears. Attack range is measured between the edges of the two units. **Flag:** the last three are assumed. | design.md §7.1. The files give periods, windups and missile speeds. They do not say how range is measured or what a missile does when its target dies. |
| D-66 | Target selection. A minion ranks its choices: an enemy minion attacking an allied minion, an enemy tower attacking an allied minion, the closest enemy minion, an enemy tower. "Attacking" means the unit has begun a windup on its current target. Within a rank the closest wins, then the lower serial. A minion keeps its target until it dies, and at intervals of 3 s, between attacks, it switches if a higher rank is available. The acquisition range is 500 between centres, 700 for casters. **Flag:** the interval is a guess at the wiki's "every few seconds" (the research record's own guess was once per attack cycle, about 1 s), the caster's 700 comes from the files and contradicts the wiki's general 500, and there is no leash. | The priority list is the reference's, cut down to the units S2 has. The interval is swept. |
| D-67 | Damage is whole hundredths of a hit point. All damage of a tick is collected and applied together. A minion's hit on a minion is its attack damage after armor plus a share of the target's HP at the start of the tick (2%, 3.5%, 5% by attacker). A tower shot removes a share of the minion's maximum HP (45%, 70%, 14%). The last-hit grace is implemented as the wiki states it: a minion below 0.35% of its maximum HP that would die to minion damage of at most 190 is left with one hundredth of a hit point and dies 0.035 s later, which is two ticks. The 190 limit is applied to the tick's whole minion damage on it. **Flag:** 0.35% may be a misreading of 35%, and the tower shares come from a 2016 patch line. | Integer arithmetic is identical on every machine. The grace cannot matter without champions unless the threshold is 35%, and the sweep tests that. |
| D-68 | Movement. A minion with a target walks straight at it and stops inside its range. A minion without one heads for the lane's centre line 600 units ahead, which stands in for the reference's waypoints (the 600 is an assumed number in a rule of our own). Minions that overlap push apart along the line between their centres, each by half the overlap, by at most 350 units per second. They overlap inside the pathfinding radius of the files (36, 36, 56), not the gameplay radius, which answers O-27 provisionally. When two centres are level in y, a fixed rule that maps through the mirror sends them to opposite sides, so a minion can get around one in front of it. A minion in a windup is not pushed. **Flag:** this is O-4, and the reference documents none of it. | The simplest rule that keeps a wave from collapsing into a point and lets a second rank reach the fight. The sweep varies the speed and the radii. |
| D-69 | Towers. Each team has an outer and an inner tower. A tower shoots the enemy minion in its range that ranks first (siege, melee, caster, then the closest) and keeps that target until it dies or leaves the range. The outer tower has 9,000 HP and armor 60, which falls by 15 per minute from 11:00. Minions deal 60% of their hit to it, siege minions 84%. It falls at 0 HP. The inner tower cannot be targeted while the outer stands and cannot be damaged at all (D-13). Not modelled yet: the siege minion's 30% attack speed against towers in the mid lane, the tower's 80% damage reduction with no enemy minions near, the growth of tower attack damage (S3), plates (S5). These are O-30. | The reference's rules, and the files' values. The exclusions either need champions or matter only to how fast a tower falls. |
| D-70 | Three sandbox commands: place a minion, remove a minion, damage a minion. A command that names a minion is refused unless that minion is alive at the start of the step, and a step may hold one such command per minion, so none is dropped. Replay format 2 holds 24-byte command records. | The roadmap's hand tool, and what scripted scenarios are built from. |
| D-71 | The wave validation book is one list of scripted scenarios (`v2/studies/s2_waves/book.py`). A coarse one-dimensional model that shares no code with the engine predicts each one first, the engine measures it, and the viewer loads the same list as its scenario library (`v2/data/scenarios.json`, `v2/data/scenario_results.json`). | Predictions before measurements, and one definition of each scenario for the model, the engine and the owner's eyes. |
| D-72 | Continuous integration downloads the Clang release that the reference machine uses, for the Windows job. | The first run failed because the runner's own Clang 20 is older than its Microsoft standard library accepts. Pinning removes the dependence on the runner image. |

## Provisional values

| Id | Value | Tested at |
|---|---|---|
| P-01 | Decision interval k = 4 ticks (133 ms). The owner asked on 2026-12-14 for a comparison of 1, 2 and 4 ticks per decision at 30 Hz, made independently of the reaction latency d. | R2, by criteria that ignore strategy |
| P-03 | Discount half-life: two pre-registered arms, 60 s and 300 s | R2, R3 |
| P-04 | Training games cut at a time drawn between 16 and 20 minutes, a share extended to 25 | R2 |
| P-05 | Lane positions: outer towers ±1,880, inner towers ±3,650, spawns ±8,400, fountains ±9,800, half-width 600. **Replaced at S2 by D-61 for the towers and the spawns, from the map file. The fountain and the half-width stay assumed.** | S0 |
| P-06 | Capacities: 96 minions (48 per team, D-48), 128 projectiles, 16 spell entities. The S1 game peaks at 14 minions per team. Fights will hold more, so the minion capacity is tested again in S2's long runs. At S2 the standard game peaks at 13 minions per team and the book at 22, and projectiles have 64 slots per team. A random-ruleset test fills both and checks that the failure is reported. | S1, S2 |
| P-07 | Recurrent policy (GRU), separate value network with normalized targets, λ = 0.95, annealed entropy | R1 |
| P-08 | Throughput: 30,000 agent decisions per second end to end. The engine needs at least 40,000 ticks per second per core to stay clear of the GPU limit. Measured 2026-12-12: the trainer alone reaches 97,000 samples per second on synthetic observations (see "Measurements"). | S0, R1 |
| P-09 | Every minion value marked "recollection" or "unknown" in reference_mechanics.md. **Sourced at S2 from the game's files where they hold it (D-60). What is still assumed is flagged in D-61 to D-69 and swept in wave_results.md.** | Sourced at S0, measured and swept at S2 |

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
| O-10 | Is the polar grid fine enough, or is "aim at a unit plus an offset" needed? The owner asked on 2026-12-14 that the grid resolution stay provisional and that polar and Cartesian grids be compared. | Compute the coverage of both grids at R0 and decide from the numbers. | Evidence, R0 |
| O-11 | Does the critic see privileged state, and in what form? | Test a critic that sees the policy's history plus the full state. | Evidence, R2 |
| O-12 | Opponent sampling: pure self-play, or a mix with past snapshots? | Compare on exploitability. V1 found the mix bought nothing. | Evidence, R2 |
| O-13 | Are the lane edges walls, or open ground? | Walls until the jungle stage. | Owner, S1 |
| O-14 | How much start-state variation in training? | A reported hyperparameter, chosen at R2. | Evidence, R2 |
| O-15 | Potions: excluded, or an item with an explicit use command? | Excluded at the start. | Owner, S5 |
| O-16 | Does native-to-browser replay equality hold? | Test at S0 and at every stage after. Fallbacks are in design.md §5.5. Answered yes at S0 for the toy's operation set, in Rust and in C++. | Evidence, S0 |
| O-17 | **Partly answered by the owner, 2026-12-14, see above. The lane length stays open.** Which strategies does a 1v1 mid lane without a jungle really show? Should the lane be longer, like a side lane, for the freeze studies? | The owner's judgment first. Then the L2 results. | Owner, S0 and S5 |
| O-18 | Who gets the kill when a champion's hit and a minion's hit are lethal only together on one tick? | Order by the tick the attack began, ties to the non-champion. Check against the reference in practice mode. | Owner, S3 |
| O-19 | Which equilibrium-seeking method for one campaign arm? | Regularize toward a lagged policy. Decide after reading the current literature. | Evidence, R2 |

| O-20 | **Answered by the owner, 2026-12-14: GitHub Actions, Linux and Windows (D-58).** Where does continuous integration run, and does it include Linux? ThreadSanitizer needs Linux, and a Linux build with GCC would be a fourth compiler for the digest comparison. | GitHub Actions with a Windows job and a Linux job. Until then the thread pool has no race detector behind it. | Owner, S0 |
| O-21 | **Answered by the owner, 2026-12-14: kept for now as historical benchmark evidence.** When is the Rust toy deleted? | When S1 closes. Its results stay in `artifacts/v2/s0/` and its code stays in git history. Until then it is the baseline for re-measuring. | Owner, S1 |
| O-22 | **Answered at S1: doctest and toml++ (D-56).** Which C++ test framework and which TOML parser does the engine use? | doctest and toml++, both single-header. Decide at the start of S1 after a short trial. | Evidence, S1 |
| O-23 | **Supported at S2 by the game's files, still for the owner to confirm.** After 14:00 a siege minion comes "every second wave". Which waves? | We count from the last siege wave: 13:30, then 14:25, 15:15. The wiki's own sequence, read verbatim on 2026-12-14, is "12:00 / 13:30 / 14:25 / 15:15", which agrees. The owner confirms from experience. | Owner, H1 |
| O-24 | **The 14:00 melee change is modelled at S2 (D-63). The 25:00 and 30:00 changes are not.** The wiki's Minion page, read verbatim on 2026-12-14, gives schedule changes the ruleset does not model: one fewer melee minion on a siege wave after 14:00, a siege minion on every wave after 25:00, a 20 s interval and one fewer caster after 30:00. Model them? | Model the 14:00 melee change at S2, because it is inside every game. The 25:00 and 30:00 changes matter only to the share of training games extended to 25 minutes. | Owner, S2 |
| O-25 | **Provisional at S2: 10:00, 15:00, 20:00, 25:00 from the game's files (D-64). The wiki says 11:00 to 26:00.** Minion movement speed rises "350 / 375 / 400 / 425 / 450 (based on minutes)". At which minutes? A summary of the same page gave 325 as the old base value. | S1 keeps 350 for the whole game, labelled a simplification. The owner measures the times in practice mode, or we find a source. | Owner, S2 |
| O-26 | **Answered at S2: wave 3. The patch 26.1 notes say "wave 4 ⇒ wave 3" and the files' rotation is [0, 0, 1]. The owner confirmed keeping it on 2026-12-14.** The Siege minion page's patch history says the first siege minion moved to wave 4. The Minion page says wave 3 at 1:30. Which holds on the pinned patch? | Wave 3, as the Minion page and the dossier say, until the owner checks in the game. | Owner, H0 |
| O-27 | **Provisional at S2: the pathing radius for collision, the gameplay radius for ranges (D-68). The sweep runs the other choice.** The wiki lists a pathing radius (35.74 for melee and caster minions, 55.74 for siege) beside the gameplay radius (48, 48, 65). Which one does minion separation use? | Decide at S2 with the separation rule (O-4). The ruleset holds the gameplay radius only. | Owner, S2 |
| O-28 | How does a game start from a varied state (design.md §13.4), and where do the seed and the random generator live? | The state has neither yet, because S1 has no random draw. Add them with the first rule that needs them, and add a starting snapshot to the replay format at S5. | Evidence, S3 to S5 |
| O-29 | The game's files hold targeting constants that no page explains: at most 5 attackers counted per target, a distance factor of 0.8 per attacker and 0.6 per neighbour, a range factor of 0.7. They suggest that the reference scores targets by distance adjusted for crowding, which would spread a wave's fire. V2 does not model this. Does the owner see minions spread their fire in the reference game, or focus one target? | Watch which minion a wave's casters shoot in practice mode. If they spread, a crowding term is a missing mechanic, and it would change how fast an advantage grows. | Owner, H2 |
| O-30 | Tower systems left out at S2: the siege minion's 30% attack speed against mid-lane towers, the 80% damage reduction of a tower with no enemy minions near, tower attack damage growth, plates. | The first two with tower economy at S5, the third with champions at S3, plates at S5. | Owner, S3 and S5 |
| O-31 | Does the first wave already have the 0:30 stat upgrade (melee 465 HP) or base stats (430)? | 465, from the wiki's wording. The first melee minion of a game settles it. | Owner, H2 |
| O-32 | Is attack range measured between edges (centre distance up to range plus both radii), and does a missile disappear when its target dies first? | Both yes, from recollection. The sweep runs centre-to-edge ranges. | Owner, H2 |
| O-33 | What share of a minion's maximum HP does a tower shot remove on the current patch? The 45%, 70% and 14% are from a 2016 patch line. | Count tower shots per minion kind in practice mode. | Owner, H2 |
| O-34 | Is the last-hit grace threshold 0.35% or 35% of maximum HP? | Unknown. It matters with champions (S3). The sweep runs both. | Owner, S3 |

## Research hypotheses

A hypothesis is recorded before the evidence exists. Stage S2 adds numeric predictions to H-1a to H-1c from a worked model before running the scenarios. When a stage tests a hypothesis, add the result and a link here.

| Id | Hypothesis | Tested at | Result |
|---|---|---|---|
| H-1a | With no champions, symmetric waves keep their fight within a band around the midpoint indefinitely. | S2 | Holds, for a trivial reason: the game is an exact mirror with no randomness. It is not evidence of stability. A difference of 1 HP dies out, and larger ones below one minion break the mirror in a direction that is close to arbitrary. [wave_results.md](wave_results.md) |
| H-1b | A one-time surplus on one side grows over the following waves while the fight is on that side's half of the lane, and stops growing or reverses beyond the midpoint. | S2 | Half right, for a surplus of one minion or more. The surplus grows. It does not stop beyond the midpoint: in every surplus scenario it reached the tower. This rests on focused fire (O-29). The model note predicted this before the runs. |
| H-1c | After a wave dies at the enemy tower, the next fight moves back toward the pusher's side. | S2 | Holds when the crash lasts until the defender's next wave arrives (13 of 14 scenarios with a crash). The first wave of the game, crashed alone, dies about a second too early and does not bounce. The lane then swings from tower to tower and does not settle. |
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

### Stage S1, the walking skeleton (2026-12-14): acceptance checks passed on the reference machine

**What ran.** `v2/tools/accept_s1.sh` on Windows and `v2/tools/linux_checks.sh` in a Linux container. Compilers: Clang 23.1.7, Microsoft C++ 19.51, Emscripten 7.0.5, GCC 15.3. [walkthroughs/s1.md](walkthroughs/s1.md) §10 has the full table.

- The C++ suite (40 test cases natively, 37 as WebAssembly, which leaves out the thread test and the two x86 float-mode tests) passes in eight presets: Clang, the Microsoft compiler and GCC optimized, Clang and GCC under AddressSanitizer and UndefinedBehaviorSanitizer, GCC under ThreadSanitizer, and WebAssembly optimized and under the sanitizers. Every preset reproduces the same three pinned digests.
- A replay recorded by any of five builds (Clang, Microsoft, GCC, the browser module under Node, Python) verifies in all the others. The Clang, Microsoft and GCC files of the 36,000-tick scripted scene are byte-identical.
- The safety canary is caught in every preset for every error that preset is responsible for. The float lint reports 6 of 6 banned calls in its probe.
- The Python package installs with `pip install ./v2` through scikit-build-core, and its 18 tests pass, also with the module built under AddressSanitizer on Linux.

**Speed baseline.** The standard lane with marching minions steps at about 12 million ticks per second on one core with Clang: medians of 12.5, 12.4 and 12.3 million over three rounds of the benchmark, each 7 runs of 50 twenty-minute games, range 11.8 to 13.0 million, with the processor load at 36% just before the runs. The Microsoft build, run in alternation, gave 8.6 to 8.7 million. An earlier set of rounds on a quieter machine gave 14.3 to 15.1 million for Clang, and its output was not kept. The benchmark stops with an error if two runs end on different digests. The limiter was not profiled. From the code the work is two passes over 96 minion slots. The tick is almost empty at this stage, so this number says nothing about S2, where targeting and separation arrive.

**What the V1 marker work found.** Three of V1's 1,502 tests depend on bit-identical PyTorch results and carry `reference_machine`. The set was found by reading the code and by running the suite with every network output perturbed by a few units in the last place. The same work found that V1's first continuous integration run will fail for reasons the marker does not cover, and these are left for the owner because they touch V1 records and tests:

- `test_m5_corrections.py::test_the_real_preregistration_chain_verifies` fails on the reference machine today. The recorded hashes match the committed bytes with LF line endings, and git's `core.autocrlf` checks the files out with CRLF.
- `test_evidence.py::test_the_committed_manifest_matches_the_records` is the opposite case: its hashes are of the CRLF bytes, so it fails on a Linux checkout. No single line-ending setting passes both.
- Seven tests in `test_m46a.py` and `test_m46b.py` need git-ignored checkpoints under `runs/` and raise an error without them.
- One unmarked test, `test_demo_session.py::test_the_seed0_research_recordings_reproduce_exactly_through_the_session_core`, passes under a one-unit perturbation and fails under four, so it may fail on another machine.

**Limits.**

- Continuous integration has not run. The workflow files are written and unpushed. They use GCC 14 and a clang-tidy installed on the runner, neither of which has compiled or linted this code, and they leave out the headless page check.
- Restore does not check that a snapshot's wave timers are reachable by play, only that the state is safe to step.
- The timing test checks the engine's arithmetic against a spawn distance that was chosen to give 24 s. It is not evidence about the reference game.
- "A session recorded in the browser replays in Python" was shown with the browser module driven under Node, not with a file saved by the page.
- The sanitized Python module has no canary of its own.
- The browser module was driven under Node and in headless Edge. No other browser was tried.
- ThreadSanitizer ran in a container on this machine, on a test that steps eight games on eight threads. The engine has no thread pool yet (it arrives at R0).

**Records.** `artifacts/v2/s1/`: `accept_s1.log` and `linux_checks.log` (the raw logs with the lint's progress lines removed), `bench.txt`, and `wiki_wave_values_2026-12-14.md`.

### Stage S2, waves and towers (2026-12-14): acceptance checks passed on the reference machine

**What ran.** `v2/tools/accept_s2.sh` on Windows, with Clang 23.1.7, Microsoft C++ 19.51 and Emscripten 7.0.5. The Linux checks (`v2/tools/linux_checks.sh`: GCC, ThreadSanitizer, the Python module under AddressSanitizer) did not run, because Docker Desktop was not started. Continuous integration has not run on this work, because nothing is pushed.

- The C++ suite, 105 test cases, passes in five presets: Clang and the Microsoft compiler optimized, Clang under AddressSanitizer and UndefinedBehaviorSanitizer, WebAssembly optimized and under the sanitizers (which leave out the thread test). Every preset reproduces the re-pinned digests.
- The float lint is clean and reports 6 of 6 banned calls in its probe. The safety canary is caught in every preset.
- The Python package installs through `pip`, and its 28 tests pass.
- A replay recorded by Clang, the Microsoft compiler, the browser module under Node or Python verifies in the others. The Clang and Microsoft files are byte-identical.
- The viewer typechecks, passes its 44 unit tests, builds, and passes its page check in headless Edge.
- 25 deliberate changes to the engine were tried in a scratch copy. The suite caught 23, one did not compile, and one survived (a grace that ignored tower damage). A test was added and catches it.

**Defects the tests found in the first version of the engine.** The pushes of separation were summed in a different order for the two teams, which broke the mirror by one unit in the last place at tick 3,714. Two minions closer than a float can square divided by zero. The tick's damage sums could wrap at the largest values a ruleset allows. The replay decoder refused one failure code. All four are fixed, each with a test that failed before the fix.

**Speed.** Possibly disturbed: the owner was using the machine, and processor load was 59% before the runs and 70% after. Clang, optimized, one core, 7 runs after a warm-up, every run ending on the same digest.

| Scene | Ticks per second, median (range) | Living per tick, mean |
|---|---|---|
| The standard game for 20 minutes | 399,000 (361,000 to 442,000) | not measured |
| The crowded fight | 177,000 (168,000 to 191,000) | 42.6 minions, 14.6 projectiles |

The crowded fight is the roadmap's scene of about 40 minions. It has 15 projectiles in the air, not the 20 the roadmap names. The target was 40,000 ticks per second. The limiter was not profiled. From the code, the work is the pairwise loops of target selection and separation and two copies of the state per tick. The S1 figure of 12 million ticks per second was for a tick that did almost nothing, so the two are not comparable. These numbers should be rerun on an idle machine before anyone relies on them.

**The wave study.** [wave_results.md](wave_results.md): 17 predictions written first. By the audit's count 9 were met, 2 could not have failed, 1 was met in the letter only and 5 were missed. The sensitivity sweep is `artifacts/v2/s2/sweep.md`.

**Audit A1.** `artifacts/v2/s2/audit_a1_2026-12-14.md`. No critical finding and no tuned value. Six major findings, mostly about how the wave study was reported. [walkthroughs/s2.md](walkthroughs/s2.md) lists each with its answer. Three stay open: two rules the tests do not pin, the book outside the acceptance script, and small constants in code without an entry here.

**Limits.**

- No value has been compared with the reference game by eye or by measurement at this stage. The tests show that the engine follows its ruleset.
- The Linux presets and ThreadSanitizer did not run on S2. The continuous integration change (D-72) has not run.
- One acceptance run stopped in the Microsoft link step with an internal compiler error. A clean rebuild passed. The cause was not investigated.
- A failed step leaves the state as far as the tick had got. The game never advances again (D-51), but the state is not the one before the step.
- A minion's windup continues if its target walks out of range, and a tower's is cancelled. Minions keep a target that leaves their acquisition range. Both are stated in D-65 and D-66 as "no leash".

**Records.** `artifacts/v2/s2/`: `reference_research_2026-12-14.md`, `coarse_predictions.json`, `book_results.json`, `sweep.json`, `sweep.md`, `audit_a1_2026-12-14.md`. The raw acceptance log is `runs/v2/s2/accept_s2.log`, outside git.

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
| 2026-12-14 | The owner agreed D-35 and D-41 to D-46, answered O-20 and O-21, answered O-17 in part, and kept D-14 provisionally without verifying the dossier. Stage S1 built: D-47 to D-58 added, O-22 answered, O-23 to O-28 added, P-01, P-06 and O-10 extended, S1 measurements recorded. |
| 2026-12-14 | The owner accepted H1 for progression, kept wave 3 as the first siege wave and asked for the 14:00 melee rule. Stage S2 built: D-59 to D-72 added, O-26 answered, O-23 to O-25 and O-27 updated, O-29 to O-34 added, P-05, P-06 and P-09 updated, H-1a to H-1c given results, S2 measurements recorded. |
