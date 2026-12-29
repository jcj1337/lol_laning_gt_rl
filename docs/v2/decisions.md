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
| D-35 | **Superseded by D-90 on 2026-12-27.** Agreed, in the owner's wording: early isolated learning feasibility experiments may run once the mechanics they need exist. No full-lane self-play before the S5 mechanical validation. |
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
| D-35 | **Superseded by D-90 on 2026-12-27.** **Agreed by the owner, 2026-12-14.** Build and test the trainer on single-agent tasks with computed optima once the basic-attack lane exists. Run no self-play on the lane before the S5 freeze. | Learning late that the trainer cannot work would be costly. This is an exception to the letter of D-11, so the owner decides. | §4.10 |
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

## Made while closing stage S2, 2026-12-15

The owner looked at the S2 viewer, was satisfied with the general direction, and approved review H2 provisionally so that work could go on. The comparison with real play is still to be done: no value of the ruleset has been measured in the reference game, the validation targets of wave_model.md §5 have not been supplied, and the practice-mode checks listed in handoff.md are open.

| Id | Decision | Reason in brief |
|---|---|---|
| D-73 | Three small numbers stay constants in code and are part of the mechanics version, not ruleset values. A unit that walks into range stops half a unit inside it (`movement.cpp`, `champion.cpp`). Two overlapping units level in y step aside by one unit of offset (`movement.cpp`). A missile lands when its target's centre is within one tick's flight, so it hits the centre and not the edge (`combat.cpp`). | Audit A1 asked for them to be recorded. Each exists to make float arithmetic safe or to break a tie, and none was chosen for an outcome. The half unit keeps rounding from leaving a unit just outside its range. Landing at the centre makes a missile's flight time longer by radius / speed than an edge hit would: 0.07 s for a caster's missile on a minion. That is a simplification the owner can measure (O-32). |
| D-74 | The acceptance scripts run the wave book in a mode that writes nothing (`run_book.py --check`) and fail when a scenario no longer measures what is on record. Two tests cover the rules that audit A1 saw survive mutation: a minion keeps its target at any distance, and two overlapping enemies level in y step aside as mirror images. The sanitized Python module is built with one GCC warning demoted (`-Wno-error=array-bounds`), for GCC only. | The three open findings of audit A1. Both tests fail when their rule is mutated. The warning is a false positive of GCC 14 inside pybind11's headers under sanitizer instrumentation. |

## Made at stage S3, awaiting the owner's review

Agents made these while building S3 on 2026-12-15. Each is the working assumption until review H3. The entries marked **flag** are the ones most worth the owner's attention. [walkthroughs/s3.md](walkthroughs/s3.md) explains them with the code, and [lane_results.md](lane_results.md) reports the scenarios.

| Id | Decision | Reason in brief |
|---|---|---|
| D-75 | Mechanics version 3. The tick runs commands, wave spawning and champion respawns, target selection, movement (champions, then minions, since D-89), attacks, projectiles, damage with kill credit, deaths with experience, and champion upkeep (levels, the end of a recall, regeneration, the fountain), in that order. The state gains two champions, a ramp count per tower, and the start time of the attack on every projectile. The golden digests and the ruleset hash are re-pinned with this change. | Stage S3. With both champions idle at their fountains the 20 scenarios of the S2 wave book measure exactly what they measured under version 2, which the acceptance script checks. |
| D-76 | Champion orders: move to a point, attack a unit, stop, recall. "Continue" is the absence of a command. An order stays until it completes or another replaces it. An idle champion does nothing, and an attack order ends when its target dies. A step takes one order per champion, and an order for a dead champion or at a target that cannot be attacked is refused. Repeating the same attack order does not restart or cancel anything. The single command buffer of design.md §9.2 is not built yet. | design.md §9.2 and D-27. Without the repeat rule an agent that issues its order every decision could never finish a windup. The buffer only matters for a windup or cast that cannot be cancelled, and S3 has none: it comes with the first ability at S4a. |
| D-77 | Champion statistics come from the Syndra page of the dossier: 583 HP, 54 attack damage, armor 25, 0.658 attacks per second with ratio 0.625 and 2% per level, a windup of 18.75% of the attack time, range 550, missile speed 1800, movement 330, radius 65. A per-level statistic g gives g × (n − 1) × (0.7025 + 0.0175 × (n − 1)) at level n. **Flag:** the level formula is from recollection of the wiki and was not read for this ruleset (O-48), and every champion value came through a summarizing tool. | The dossier. The formula's two constants are ruleset values labelled `assumed`. |
| D-78 | A champion's attack follows the rule of every other unit (D-65): a windup, then a missile that follows its target, with the next attack one period after the start of this one. Range is between edges. A new order during the windup cancels the attack and gives the attack timer back, so a cancelled attack costs nothing. The windup and the period are fixed when the attack begins. The missile carries the attack damage of the champion's level at the moment it leaves, so a level gained during the windup raises that attack's damage. | design.md §7.1. A test plays random order streams and checks that no two launches are closer than one attack period. |
| D-79 | Kill credit. The hits of a tick on one minion are ordered by the time their attacks began. A hit by a minion or a tower goes before a champion's hit that began at the same sub-tick. The champion is credited when the hits before its own leave the minion alive and its own does not. Credit pays the minion's gold and one creep score. The last-hit grace of D-67 does not apply on a tick in which a champion's hit lands on that minion. A minion in its grace time can still be killed, and credited, by a champion. **Flag:** this is the rule of design.md §5.4 and has not been checked against the reference (O-18). | design.md §5.4. Three tests pin it: the earlier arrival wins, on a shared tick the earlier start wins, and on an exact tie the minion wins. |
| D-80 | Gold: 20, 14 and 49 for a melee, caster and siege minion, the siege minion's rising by 1 per upgrade to 90. Experience: 62, 31 and 75, constant, to the enemy champion when it is alive and within 1500 of the minion that dies, whoever killed it. A minion taken off the lane by a sandbox command gives nothing. Levels at 280, then 100 more each, to level 18. A level adds its HP to current HP. Kill gold, kill experience, passive gold and starting gold wait for S5. **Flag:** the experience range is 1500 or 1400 depending on the source (O-46), and minion experience may grow with time (O-47). | The game's data files for the per-minion values, the wiki for the level table. |
| D-81 | Minions and champions. An enemy champion is a minion's last choice, below an enemy tower, and only inside the minion's acquisition range. A minion drops a champion that leaves that range. An enemy minion that is attacking the allied champion ranks above one that is attacking an allied minion. The call for help: for 2.5 s from the moment an enemy champion begins a basic attack on the allied champion, it is the first choice of every minion that has it in acquisition range and has the allied champion within 1000, except a minion that is attacking a tower. Such a minion switches as soon as it is between attacks, without waiting for its retarget time. Attacking a minion draws nothing. A windup that is cancelled has still called: the 2.5 s run from its start. Minions deal 60% of their hit after armor to a champion. **Flag:** the trigger moment (the start of the windup, not the hit), the 2.5 s, the drop rule, the rank below a tower, and the need for the attacker to be inside the minion's own acquisition range are all assumed (O-45, O-49, O-50). | The wiki gives the priority list, the 1000 range, the 60%, the tower exception, and the removal of the minion trigger in patch 26.10. It gives no duration and no drop rule. [targeting_review.md](targeting_review.md) lists what a 2016 developer post adds. |
| D-82 | Towers and champions. A champion is a tower's last choice. A tower keeps its target, with one exception: on the tick after an enemy champion's attack damages the allied champion, with that ally within 1400 of the tower and the attacker in the tower's range, the tower turns to the attacker. A tower's shot at a champion deals the tower's attack damage (182, rising by 12 per minute from 0:30 to 350; the inner tower 187, by 16 from 3:00 to 427) after armor, plus 50% for each earlier hit on a champion, up to 150%. The count resets 5 s after the last hit on a champion, and a shot at a minion in between does not reset it, as the wiki states. A champion's attack deals its full attack damage after armor to a tower. **Flag:** a tower that turns in the middle of a windup starts a new windup (O-51). | The wiki's turret page for every number. This answers the tower attack damage part of O-30. |
| D-83 | Death, recall and the fountain. A champion at 0 HP is dead until its respawn time (10 s at level 1, by the dossier's table), then stands at its fountain with full HP. It keeps its gold, experience and level. A recall is 8 s of standing still and ends at the fountain. Damage, or any new order, interrupts it. Regeneration is 6.5 HP per 5 s plus 0.6 per level, exact through a carried remainder. Inside 1000 units of its own fountain point a champion is healed 2% of its maximum HP every 0.25 s. An enemy champion inside that distance dies at once. Homeguard is not modelled. **Flag:** the fountain's size is assumed, and the instant death stands in for the reference's fountain turret. | design.md §10 and D-13. Homeguard changes only how fast a champion returns to the lane, which matters once recall timing is studied at S5. |
| D-84 | Champions do not collide with minions or with each other. This answers O-3 provisionally. | design.md §6.2. Collision needs steering around bodies. The simplification removes minion block, which the reference has. |
| D-85 | Two sandbox commands for champions: place a champion at a point, and set its level with full HP. Replay format 2 keeps its 24-byte command record. The byte that was reserved now names the kind of an attack's target. | Scenes for tests, scenarios and the viewer need a champion in the lane without a 30 s walk. |
| D-86 | Scripted controllers live in `v2/engine/bots`, outside the core, and compile to native code and to the browser module. A controller keeps no memory: its command is a function of the state. There are four: one that stands still, one that stays at its own tower, one that attacks a minion only when one attack kills it and otherwise stands behind its own wave, and one that attacks the nearest enemy minion without pause and then the tower. The last two walk out of an enemy tower's range when the tower has no minion to shoot. Their commands are recorded like a player's, so a replay needs no controller. Neither has a rule about its own HP. The search-based last-hit oracle of the roadmap is not built. A controller's creep score is reported beside the number of enemy minions that died, as a regression value. It is not a bound on any oracle: the audit showed that the number of deaths depends on the controller's own play. | design.md §5.1 and D-29. The walk-out rule was added after the first run of the lane book, in which the pushing controller died twice. We took the tower for the cause without checking, and the audit showed that minions killed it. The rule stayed and did not address the deaths. A controller is not a game rule, and its quality is measured, not assumed. |
| D-87 | Four parts of the roadmap's S3 scope are moved to later stages: the observation module with visibility and the delay buffer (to R0), the single command buffer (to S4a), homeguard (to S5), and the search-based last-hit oracle (to R1, with the other searched optima). The viewer offers an "agent timing" option of its own that delays the picture by 5 ticks and sends orders every 4. | The owner's priorities for this stage were movement, attacks, cancelling, minion aggro and last-hitting under manual control. Each moved part is used first at the stage it moves to. The viewer option is an approximation and is labelled as one. |
| D-88 | The lane book is one list of scripted scenarios with champions (`v2/studies/s3_lane/lane_book.py`). Each has an expectation written before the engine ran it, and the viewer loads the same list (`v2/data/scenarios_s3.json`). | The S2 pattern (D-71). The order of prediction and measurement rests on two hashes in `artifacts/v2/s3/predictions_hash.txt`, which is consistent with the tree and not provable from it, as at S2. |
| D-89 | Answers to the audit of S3 (`artifacts/v2/s3/audit_s3_2026-12-15.md`), all before any commit of mechanics version 3, so the version number stays. **Champions now move before minions in a tick.** A minion that chases a champion then closes in on where the champion is, and a melee minion, which is faster, lands hits on a champion that walks away. A step that holds an order and a placement for one champion, or an attack on a minion that a hand tool of the same step takes away, is refused. The fountain's heal and the level-18 statistics can no longer overflow: the allowed ranges of eight champion values are narrower, and a ruleset whose attack period at level 18 is under one tick is refused. Seven tests were added for rules that survived the audit's mutations, and three tests that did not exercise their rule were repaired. A champion that is dead when its missile lands is still paid for the kill, which is now tested. The golden scene uses a new seed (see O-55). The gold growth and gold cap of melee and caster minions are relabelled `assumed`. **Flag:** the second half of the audit's main finding is not changed and waits for the owner (O-53). | The audit measured 0, 0 and 1 hits in 20 s by a caster, a siege and a melee minion on a walking champion, against 6, 10 and 13 in 10 s on one standing still. The phase order was an artifact of our tick. The drop rule is a modelling choice with two candidates, and the reference has not been measured. Not done from the audit's list: a level-1 last-hit window scenario per minion kind, a test of attack-rate drift over many attacks, behavioural tests for the ten rules that only the golden digest pins, and moving the controllers' copies of the damage and reach arithmetic into shared code. |

## Decided by the owner on 2026-12-27, and made at F0 Checkpoint A

The owner changed the direction of V2 on 2026-12-27 (D-90) and asked for the S3 closeout and the first learning checkpoint. D-90 is the owner's. D-91 to D-101 are agents' choices that follow from it. Each is the working assumption until the owner's review of Checkpoint A. [roadmap.md](roadmap.md), [learning_interface.md](learning_interface.md) and [s3_closeout.md](s3_closeout.md) explain them.

| Id | Decision | Reason in brief |
|---|---|---|
| D-90 | **Agreed, the owner's direction of 2026-12-27.** V2 investigates fidelity progressively: at each level of mechanical detail we measure what this machine can simulate and learn, and learning runs at every level in place of waiting for the complete simulator. The long-run aim is a simulator that supports the evaluation of strategic decisions by counterfactual simulation, and in time a post-game macro advisor. Mechanical behaviour (spacing, tethering, trading on a last hit, dodging, ability sequencing, punishing cooldowns) is a research interest of its own. **Supersedes D-35.** Self-play may run on a stage's game once that stage's ruleset is hash-frozen. Such results are exploratory. A finding still needs a pre-registered campaign and an audit. | Design.md §4.1 assumed that compute limits the fidelity that can be learned. That was never measured. Learning late that the trainer or the compute fails would be costly. Design rule 6 is kept: it asks for a freeze before self-play, and each stage now has one. |
| D-91 | **D-103 replaces the six questions, 2026-12-28. The stages stand.** The fidelity stages are F0 (the basic-attack lane), F1 (mana, cooldowns, a first area ability), F2 (skillshots and dodging), F3 (the full kit, then the lane's economy), F4 (champion archetypes), F5 (jungle, vision, roaming). Every stage runs the same loop and answers the same six questions: cost, feasibility, emergence, whether fidelity changes behaviour, transfer, abstraction. The stages S4, S5, R0 to R4 and X1 of the first plan are mapped onto them and kept in the roadmap for their content. | The owner's outline, with two refinements: the economy joins F3 so that the mirror lane is complete before archetypes, and kill gold is proposed for F1 (O-58, O-59). The owner may move any boundary. |
| D-92 | A mechanic is switched by data, never by a flag in the tick: an ability outside a champion's kit does not exist, a cost of zero makes a resource inert. Each stage has its own ruleset file and hash, and a comparison variant is a ruleset file labelled `intervention`. We do not keep old code paths alive for old stages: reproducing one exactly means checking out its tag. | The owner asked for mechanics that can be disabled for controlled comparisons. Design.md §4.9 forbids feature flags in mechanics, after V1's 159 config fields. Data switches give the first without the second. **Flag:** the owner should confirm that this reading of §4.9 is acceptable. |
| D-93 | From F1 an ability is a row of data built from parts: a cast (target kind, range, cast time, cost, cooldown), a delivery (at once, delayed area, following projectile, line projectile that stops at the first unit, cone), a shape, and effects (damage, slow, stun, knockback, dash, an object left on the ground). A champion is base statistics and a kit of such rows. The code of a part is written when the first ability needs it. | The owner asked for configurable, reusable ability parts and for archetypes later. The parts are physical and name no tactic, so design rules 1 and 2 hold. Identical mages remain the first controlled setting. |
| D-94 | The learning interface is a C++ library `lanesim_env` in `v2/engine/env`, beside the core: observation and action decoding, one game with delay and episodes (`LaneEnv`), and a batch with its own threads (`VecEnv`). The core is unchanged, so mechanics version 3, the golden digests and the replays stand. The observation code compiles for the browser, and the batch is native only. Its float code keeps to `+ - * /`, and the lint covers it. | Design.md §5.1 places the observation module beside the core. This is the module D-87 moved to R0. It is named `env` because it also holds episodes and rewards. |
| D-95 | The observation is 485 floats in eight sections of fixed rows (`OBS_SECTIONS` in `layout.hpp`): clock, own private state, own champion, enemy champion, four towers, the 16 nearest minions of each team, the 12 nearest projectiles. Positions are relative to the observer and reflected for team 1. It holds no derived tactical feature and nothing of the enemy that a player of the reference game cannot see. The canonical form of design.md §12.2 (an entity table, with a flatten adapter over it) is not built as a separate layer: the flat vector is laid out as a table. Visible events are not a section yet, because S3 has none beyond what the rows show. | One layer is simpler and loses nothing: an attention encoder can read the same rows. Leaving out "dies to one attack" and similar features follows the rule that the simulator supplies causes. Its cost is measured as ablation A3. |
| D-96 | The delay rule. A seat's order takes effect at tick T + φ, with T the first tick of the environment step and φ the seat's phase, drawn per episode from 0 to min(k, d + 1) − 1 as a function of the seed, the game's index and the episode's number. Delayed sections show tick T + φ − d. The clock, the private section and the mask show tick T. The environment keeps the last d + 1 whole states per game. The time from an enemy order taking effect to our answer taking effect is d + 1 to d + k ticks, 200 to 300 ms at the defaults. | It is the rule of design.md §12.1 arranged so that both seats act in one batched step. Two departures are recorded: the private section can be k − 1 ticks stale, and whole states are stored where the design stored features (51 KB per game). One channel is known: the private section is not delayed, so a seat learns at once that its recall was broken or that the unit it attacked died. Design.md's "5 to 8 ticks" counts from the tick a move becomes visible. |
| D-101 | A batch can stagger its first episodes: a game's first episode is cut at one of 64 evenly spaced points of the episode length, fixed by a scramble of the seed and the game's index, and later episodes have the full length. The trainer turns this on. `step` accepts only an int32 array of shape (games, 2, 4). The report of each seat gained the episode's length in ticks. **Correction, 2026-12-28:** `step` also takes integer types that always fit into int32 (8 and 16 bits, and booleans) and converts them. It refuses floats and 64-bit integers. | Found in review of the first trainer. All games start at 0:00, so an unstaggered batch is at one game time and a rollout of 64 steps holds 8.5 s of it. The cut point is a function of the seed and the game's index, so no action changes it. A first version used the index directly, which gave the games against scripted controllers, the last indices, a narrow band of game times. The independent review found that. The array check stops a float or misshapen array from being converted silently. |
| D-97 | Actions are four discrete heads: verb (Continue, Stop, Move, Attack, Recall), direction (16), distance (4), unit (16 enemy minion rows, the enemy champion, the attackable enemy tower). An action the mask forbids is taken as Continue and counted. An order the engine refuses when it is due, such as an attack on a minion that died during the delay, is not issued and is counted. Both counts are reported per seat. | The interface exposes the engine's four orders and adds none that executes a tactic. Discrete heads can be checked exactly and match the published systems. A continuous aim is compared at F2 (O-10). No order is dropped without a count, which is the engine's own rule carried outward. |
| D-98 | The F0 reward is the change in the earned-gold difference divided by 100, zero-sum, with no shaping term. A failed game is reported as failed, treated as a cut, and pays nothing. F0 makes no claim about trading, diving or kills. **Correction, 2026-12-28:** the failure itself pays nothing. The step in which a game fails still pays the gold earned in its ticks before the failure (learning_interface.md §6). | Design.md §13.1. The audit found that a death costs only time and that a tower can be dodged ([s3_closeout.md](s3_closeout.md) §5), so those behaviours cannot be read at F0. A shaped term would hint at a strategy. |
| D-99 | Every benchmark follows the protocol of learning_interface.md §9.2: a claim written first, a machine snapshot before and sampled during, a warm-up, at least 5 repeats, the median with its range, `contended` and `thermal` flags, two profiles (`everyday` and `overnight`), error counts, a named limiter, and no architectural conclusion from one run. The program never touches another process. The trainer refuses a run above 200,000 agent transitions without `--confirm-long-run`, which only the owner approves. | The owner's instruction of 2026-12-27: the machine is in daily use, and contention is a source of variance. The confirm flag carries the repository's rule for compute budgets into V2. |
| D-100 | The S3 closeout changed no rule and no value. The Windows job of continuous integration is fixed (a Windows path given to GNU `tar`). The roadmap, the handoff and CLAUDE.md now say that S3 is committed on `main`. H-2 keeps its result. The investigation scripts are kept in `v2/studies/s3_closeout`. | The owner asked for the investigation before building on S3. Each finding that needs judgment of the real game is an open question (O-56 to O-62) and waits for the owner. |

## Decided by the owner on 2026-12-28, and made at F0 Checkpoint A.1

The owner set the research priority on 2026-12-28 and asked for the work that has to come before any long run. D-102 is the owner's. D-103 to D-119 are agents' choices that follow from it. Each is the working assumption until the owner's review of Checkpoint A.1. [research_framework.md](research_framework.md) explains D-103 to D-107, [f0_pilots.md](f0_pilots.md) explains D-110 to D-113, and [learning_interface.md](learning_interface.md) explains D-114 to D-119. The ids D-108 and D-109 are not used.

| Id | Decision | Reason in brief |
|---|---|---|
| D-102 | **Agreed, the owner's direction of 2026-12-28.** The primary long-term objective is macro decision evaluation and counterfactual post-game analysis. The fidelity investigation determines how much micro we can reasonably keep while pursuing it. Mechanical emergence is independently interesting. We do not become attached to detailed mechanical simulation or mechanical RL if their computational or engineering costs become disproportionate to their strategic contribution. Scripted mechanical execution, hierarchical RL, configurable abstractions and other cheaper alternatives stay open at every stage. D-90 stands, and this puts its two aims in order. | The owner's instruction. D-90 named strategic evaluation and mechanical discovery and did not say which comes first. |
| D-103 | Seven persistent questions, PQ-1 to PQ-7, are asked at every stage: decision relevance, cost, learnability, behaviour, transfer, substitutability and evaluation validity. Their ids do not change. **They replace the six questions of D-91.** Questions that belong to one stage stay in the roadmap. Before a stage trains, its plan names the one decision, in one state, that it is most expected to change (O-65). | The six questions asked whether fidelity changes behaviour. D-102 needs to know whether it changes a decision. A decision value that depends on the training seed cannot be read, so PQ-7 asks about that first. One change named in advance counts, because about ten states tested at 95% would show some change by chance in about four stages out of ten. |
| D-104 | Results go into a longitudinal matrix with one row per stage and per named variant. Its columns are behaviour, strategic decision quality, compute cost, learning in agent transitions, learning in wall-clock time, and transfer. Every learning curve is drawn against agent transitions and against wall-clock time, with the simulated game time beside them. The arms of a comparison get the same wall-clock budget, and we read them at its end and again at the largest number of agent transitions that all of them reached. A smoke run fills no cell. | The two axes can disagree. A wider network may learn more from each transition and less in each hour. One budget read twice answers both questions with one set of runs. |
| D-105 | A controlled comparison changes one mechanic, by data (D-92). It names the decision it informs before it runs, has at least 3 training seeds per arm before anyone reads a difference from it (since D-120 it starts with one), and states its budget in agent transitions and in wall-clock time. We foresee five. A new one joins the list only when a checkpoint names a decision that needs it. | The owner asked for comparisons that isolate single mechanics, and for no exhaustive grid. Three seeds resolve only large effects, so each comparison has to be worth its nights. |
| D-106 | F0 gains a Checkpoint D after Checkpoint C: small, exploratory counterfactual decision experiments on two or three saved states per decision. The states and the scripted alternatives are committed before any value is computed. A single value is read as too small to call, stable or conditional. A comparison of two versions of the game is read as changed, unchanged or inconclusive. Checkpoint D tests the method and makes no claim about the game. | The owner asked for these experiments from F0 Checkpoint D. The method has to be stable across seeds, continuations and horizons before the outcome of a later stage depends on it (PQ-7). |
| D-107 | Every stage checkpoint ends in continue, simplify or abandon, by the criteria of research_framework.md §7. **Every threshold is `assumed`** (O-64). **D-121 replaces the limits in nights that follow.** In short, we continue a stage that is learned within about 3 nights per seed when a decision changed, or when a named later stage needs its learned execution. We simplify when a decision changed and learning it takes more than about 5 nights, or when the stage is learned and no decision changed. We abandon a mechanic that changes no decision, is not learned within about 5 nights and is needed by no later stage. The page has the full criteria. They give a recommendation, and the owner decides. | The owner asked for explicit criteria. D-102 values a mechanic by the decisions it changes, so simplifying one is a normal outcome. |
| D-110 | A behaviour metric is used on agents only after it has told two controls apart: a script that cannot have the behaviour and a script written to have it. Every rate comes with its exposure and its number of events. Intervals resample games, never ticks. A result must hold on 3 of 3 training seeds. | Two scripted last-hitters, which never read the enemy champion, scored 0.29 on the tether index. Without that control, the index would have passed as evidence of spacing. |
| D-111 | The trace decay of GAE and the length of a rollout are held constant in game seconds when decision intervals are compared. `gae_lambda` is the value at the reference interval of 4 ticks, and the trainer uses `gae_lambda ** (k / 4)` at k ticks per decision. The rollout is a setting of each run: 64 steps at k = 4, 128 at k = 2, 256 at k = 1. | With one λ per decision, the trace would fade in 0.65 s of game time at k = 1 and in 2.52 s at k = 4. A comparison of intervals would then compare two estimators as well. The discount was already defined in seconds (D-23). |
| D-112 | Every comparison with a scripted controller reports the controller twice, untimed and timed (D-117). The untimed one is an upper reference, because it decides on every tick from the present state. The timed one matches the agent in decision interval and delay, and not in information. Which of the two is the pass line of criterion B3 is open (O-70). | No agent can act on every tick from the present state. A score against the untimed controller alone would mix the cost of the interface with the quality of the play. |
| D-113 | Each pilot has three separate start books: one to train on, one that decides when to stop, and one for the final reading. The final one is meant to be used once. A book's file records which of the three it is, and the builder fails if two books of a pilot share a start. | An agent that stops on a lucky evaluation would otherwise report its luck. |
| D-114 | **Start books.** An episode can begin from a saved game state. `VecEnv` takes a list of `Game.snapshot()` bytes as `starts`. The entry that an episode gets is a fixed scramble of the seed, the game's index and the episode's number. With `starts_in_order` it is the game's index plus the episode's number, modulo the size of the book. An episode is cut `episode_ticks` after its start. A state that has failed, or that the engine would not restore under the ruleset, is refused. Python builds the scenes (`v2/studies/f0_pilots/build_books.py`), and `lanesim.start_book` is the file format. | One mechanism serves start variation, held-out evaluation and the small pilot tasks. It changes no physical rule, it keeps scenes out of the engine, and no action changes a draw. |
| D-115 | **Answers O-63.** `VecEnv.snapshot()` returns the whole batch as bytes, and `restore` continues from them. They hold every game with its episode, its opponent and its delay history: 59,884 bytes per game at a delay of 5 ticks, after a header of 136 bytes. That is about 61 MB for 1,024 games before compression. The header pins the mechanics version, the ruleset hash, the size of a state, the configuration, the number of games and the start book. A snapshot that does not fit is refused, and nothing changes. Checkpoint format 2 holds these bytes, compressed, and the hidden states of both networks. A checkpoint of format 1 is refused. D-119 raised the format to 3. | Saving used to restart every game at 0:00, which changed the training distribution. The bytes are in the memory layout of the build that wrote them, so a snapshot is meant for the same build on the same machine. In exchange there is no second description of the state to keep in step with the first. |
| D-116 | The report for each seat (`info`) has 15 named values, in one table that C++ and Python both read (`lanesim.info_fields()`). Gold, creep score and ticks count from the episode's start. Six values are new. They are the orders accepted, the enemy minions that died, those that died within the champion's reach, the views that dropped a minion, the views that dropped a projectile, and the index of the start. The reach test repeats the rule of `champion_attacks`, which is private to `combat.cpp`, and a test compares the two at 401 distances for each kind of minion. The delay history holds `max(d + 1, 2)` states, so that a tick can always be compared with the one before it. | The pilots need to see farming opportunity, missed last hits, reward sparsity, observation overflow and refused orders (f0_pilots.md §7). No policy sees these values, and none is rewarded. |
| D-117 | `set_opponent(game, kind, timed=True)` holds a scripted controller to an agent's timing. It decides once per environment step, on the tick of its seat's phase, from the state d ticks before. Its own champion is in that old state too, so it knows slightly less about itself than an agent does. An order of a timed controller that the engine refuses is counted as stale. | A comparison is fair in timing only if both sides decide equally often and see equally late. Nobody has retuned the controllers for the delay. |
| D-118 | The benchmark program gains two commands. `interface` runs the native program `lanesim_env_bench` and reports criterion B2 as the time to build observations and masks over the time of the engine. `plan` runs nothing and prints every measurement of a full run with its estimated duration and memory. The training sweep covers 256, 512 and 1,024 games at widths 64, 128 and 256, and ends with ten minutes of uninterrupted training. It refuses to start at full size without `--confirm-long-run`, the owner's flag. A memory guard skips a size whose estimated memory, times 1.5, is more than what is free, and records it. | At Checkpoint A the training benchmark was too small to test criterion B1, and B2 had no measurement of its own. The owner can approve a run from the plan before anything loads the machine. |
| D-119 | **Fixes after the independent review of Checkpoint A.1.** A new run refuses a folder that holds a checkpoint, metrics or evaluations, and a resumed run cuts both line files back to the checkpoint's iteration. `--resume` refuses any option it would not apply. The periodic evaluations count toward the size that needs `--confirm-long-run`, and `lanesim.rl.evaluate` has the same limit. A plateau of the greedy score no longer stops a run and is written into each evaluation line as a reading. A book is taken only for the use it names: the training book must be a training split, the book of the learning curve a stopping split, and a checkpoint is read from a final split whose states differ from both, unless `--any-book` is given. Checkpoint format 3 records the digests that this needs. The soak's spread is taken over the medians of 5 consecutive blocks. | Without the first, a run read another run's evaluations and stopped at once as passed. The plateau rule stopped the recorded P1a curve one evaluation before its jump. A plan of 12,800 agent transitions could play millions in evaluations. The spread rule for 5 repeats flagged almost every soak of a hundred iterations. |


## Decided by the owner on 2026-12-28, and made at F0 Checkpoint B1

The owner approved Checkpoint A.1 for progression on 2026-12-28, set the rules of minimum necessary compute, and authorized Checkpoint B1, the computational benchmark. D-120 is the owner's. The others are agents' choices that follow from it, and each is the working assumption until the owner's review of B1.

| Id | Decision | Reason in brief |
|---|---|---|
| D-120 | **Agreed, the owner's direction of 2026-12-28.** Learning experiments use the minimum necessary compute. A training budget is a ceiling and never a target. Competency criteria are measurable and written before training. The policy is evaluated at intervals on held-out validation scenarios, and the run stops early once it shows competency consistently. Plateaus are detected and diagnosed before a run is extended. Time and agent transitions to competency are recorded. Exploratory feasibility begins with one seed, and replication and extensive optimization wait until findings justify them. The final evaluation scenarios stay untouched until formal validation. A failure to learn is told apart from an expensive simulation. Scripted mechanical execution stays available. An experiment above two hours per seed needs explicit justification and the owner's approval at this exploratory stage. Macro decision evaluation remains the primary objective (D-102), and mechanical RL is an exploratory feasibility investigation. | The owner's instruction. |
| D-121 | research_framework.md §1.1 defines competency, time to competency, plateau, ceiling and extension, and names four causes for a run that ends without competency: a defect, a failure to learn, learning too slowly for the ceiling, and an expensive simulation. **The thresholds of D-107 change.** The limits of 3 and 5 nights per seed are replaced by 2 training hours on the first seed. An extension is asked for only when the scores still rise, no defect is found, scripts show that the mechanic changes a decision, and at most 8 more hours are estimated. Otherwise the outcome is simplify or abandon. PQ-1 is first asked with scripts, before any training. | D-120 asks for a revision of the multi-night thresholds. Only one of the four causes is an argument for more compute, so a report has to say which one it found. A question that scripts can answer in minutes should not wait for a trained agent. |
| D-122 | **Corrections to the benchmark program, made before its first full run.** The `contended` flag also reads the CPU use of other programs during a run, which is the sampled total minus the benchmark's own process time. On Windows the CPU clock comes from the counter "% Processor Performance". Every result is saved as soon as it exists, and a locked results file is retried and never ends a run. Training can be measured with a pilot's start book and episode length. `project` states what 5 to 120 minutes hold. `v2/bench/tables.py` renders the tables of a report from the records. | The flag looked only at the second before a run. The clock it read never left its nominal value, so the thermal flag could not fire for the CPU. One crash would have lost an hour of measurements. The default sweep has ten-minute episodes, and the pilots have episodes of 5 s and 40 s, which train at a different speed. |
| D-123 | **Recommended from B1.** Pilots P1b and P1c and self-play train with 1,024 games, a rollout of 128 and width 128. P1a uses 256 games. The choice of width is a default and not a finding: width 64 trains 1.3 times as fast, and width 256 as fast as 128. The trainer is not optimized now, because every pilot fits inside its ceiling at the measured speed. | "Measurements", Checkpoint B1. Both profiles agree on the batch. |
| D-124 | **Recommended, waiting for the owner.** Three minimal experiments, P1a, P1b and P1c, with one seed each and ceilings of 5, 30 and 60 minutes, evaluations included. f0_pilots.md §10.8 has their pass lines, evaluation intervals and stopping rules. Exploratory runs never read a final book. If P1b or P1c misses with flat scores and no defect, the next step is a scripted last-hit executor and not a longer run. | D-120. The ceilings are guesses sized by what the machine can do, because nothing measured says how much training is needed. |

## Decided by the owner on 2026-12-28, and made at F0 Checkpoint B2

The owner approved Checkpoint B1 and authorized pilots P1a, P1b and P1c in sequence. D-125 is the owner's. The others are agents' choices, and each is the working assumption until the owner's review of B2.

| Id | Decision | Reason in brief |
|---|---|---|
| D-125 | **Agreed, the owner's direction of 2026-12-28.** P1a, P1b and P1c run with the pass lines of f0_pilots.md §10.8, one seed each, for at most 5, 30 and 60 minutes, and each only after the one before it showed competency at two evaluations in a row. P1b is read against the timed last-hitter and the timed `Pusher`. The policy of P1b is evaluated on P1c before any training of P1c. If a pilot fails or is materially ambiguous, we investigate briefly and stop for review before spending more or changing the method. This settles O-70 and O-73. | The owner's instruction. |
| D-126 | The trainer has two guards. `--max-minutes` ends a run inside a wall-clock limit that counts its evaluations. `--pause-on-plateau` saves and stops at the first evaluation that reads as a plateau, and `--resume` goes on without a second pause. Each evaluation keeps its actor. | The budgets are in minutes, and the trainer could bound only iterations. A plateau has to be looked at before more is spent, and D-119 showed that it must not end a run by itself. |
| D-127 | **P1a missed on the first round, and P1b and P1c did not start then.** The cause is that a 5 s task meets the truncation rule of D-22. The value credited at the cut makes waiting as good as attacking, and nothing corrects it. The diagnosis used the rest of P1a's own 5 minutes. Its second arm, in which the cut pays nothing, met the pass line, and we do not count it as a pass. | f0_pilots.md §10.9. Its target differs from the authorized one, and the gate of D-125 is the owner's. |
| D-128 | **Agreed, the owner's answer to O-74 on 2026-12-28.** The trainer tells a terminal episode from a truncation. A time limit is a truncation by default, credited with the critic's value (D-22). `--time-limit-is-terminal` makes it a real end that is credited with nothing, and only P1a uses it. A game that the engine failed is a truncation in both cases. Every training line prints the critic's value at an episode's start and end. | f0_pilots.md §10.9 and §10.10. P1a's task is over at its limit, and the lane's is not. |
| D-129 | **P1a and P1b passed, and P1c is met by the agent of P1b without training.** P1b's agent takes 52.9 ± 0.7 minions in ten minutes, against 52.45 for the timed last-hitter, over the same 8 seeds of the phases. The first two seeds fell on either side of the line, so the rule of 8 seeds was set after them and before the other results. One training seed. Criterion B3 is met for feasibility and not for a claim. | D-125: P1c is not trained if the policy of P1b is already competent. |
| D-130 | **Provisional.** Learned last-hitting stays at F0, and the scripted executor is not built. The self-play experiment of f0_pilots.md §10.11 trains from scratch, for at most 30 minutes, on a start book that contains the empty lane. | P1b learned it in 13.4 minutes. A warm start would save about 6 minutes and blur what self-play taught. The agent died in the empty lane it had never seen. |
| D-131 | **Agreed, the owner's answers of 2026-12-28 before self-play.** (1) A champion kill pays gold and experience by the reference rules, so the mechanics version is 4. The state now holds when the enemy champion last damaged a champion, and a count of kills. (2) A tower gets no memory: an attacker that has left before the tower fires is let go, a shot already fired lands, and only new damage in range calls the tower. (3) A minion still gives up an attack on a champion that leaves its search range. The experience for victims of level 3 to 17, and that a dead champion is paid, are `assumed`. | f0_selfplay.md §1. The free hits under a tower come from the flight time of the champion's missile and not from a tower time, so they are harassment with correct timing. The owner: "Don't eliminate it solely because an agent can exploit it." With the new amounts at zero, the engine reproduced all 33 recorded scenarios. |
| D-132 | The periodic evaluation of a training run meets several controllers in one batch, and its score is the lowest over them. The score of criterion C1 is `lead_low`, the lower end of the 95% interval of the earned-gold lead. `--plateau-gain` states the least gain that is not a plateau in units of the score. `info` has a 16th field, `kills`. No observation changed. | Criterion C1 asks for a lead over each of four controllers. Four separate evaluations would have taken about four times as long. |
| D-133 | **Agreed, the owner's answer of 2026-12-28.** The from-scratch self-play run is ended at 40.8 million agent transitions. A second run starts from the actor of P1b with a new critic, inside the same 30 minutes of training. The critic learns alone for its first 10 iterations (`assumed`). This replaces the from-scratch condition of D-130. | f0_selfplay.md §6. The from-scratch agent earned no gold for 160 iterations. The P1b agent is measured on the same starts, so what goes beyond it comes from self-play. |
| D-134 | **Provisional.** No more F0 training is recommended. Checkpoint D uses the policies of Checkpoint C and trains nothing. A later self-play run starts from an agent that farms, saves its policy every 20 iterations, and counts deaths and kills per iteration. A lead over a scripted controller is read with and without kill gold. | f0_selfplay.md §7, §10 and §12. The policy went through a phase of fighting that no saved policy holds. |
| D-135 | **The owner accepted Checkpoint C for exploratory feasibility on 2026-12-28 and authorized Checkpoint D,** without training. The method of [f0_decisions.md](f0_decisions.md) is fixed before any value is computed: ten situations as recipes that engine commands alone can rebuild, two scripts per decision that see only the agent's observation, 128 jittered variants from both seats, seven ways to play on, and the readings of its section 6. Greedy play is primary, because only greedy play met criterion C1. | The owner's direction. A recipe without edited bytes can be rebuilt at F1 and saved as a replay. |
| D-136 | **Provisional.** F0 closes with the outcome continue (f0_decisions.md §13). F1 is recommended in its smallest form: Orb without the orb that stays, mana and a cooldown. Scripts value the ten situations with the ability on and off first, and training starts only if a decision changes (f0_decisions.md §14). | F0 was learned in 25 minutes. A simple script farms as well as the learned agent, so learned execution has to earn its cost. The framework allows PQ-1 to be asked before training (§7.3). |
| D-137 | **Provisional.** From F1 on, decision values are read discounted first and averaged over 90 s, and at least one policy that punishes plays on. A value is stated only when the policies agree, or together with what it depends on. | At Checkpoint D the sampling error was ±20 gold undiscounted and ±7 discounted, single readings swung with the waves, and the disagreement was between policies and never between horizons. |

## Decided by the owner on 2026-12-28, and made at stages F1 and F1.5

The owner accepted Checkpoint D and F0 for exploratory feasibility and gave one authorization for F1 and F1.5. D-138 is the owner's. The others are agents' choices, and each is the working assumption until the owner's review of the final checkpoint.

| Id | Decision | Reason in brief |
|---|---|---|
| D-138 | **Agreed, the owner's direction of 2026-12-28.** (1) F1 is the minimal ability of f0_decisions.md §14, judged over a small fixed set of wave, trade and farming-under-threat situations and not over one even wave. (2) F1.5, a minimal economy, follows at once, before skillshots. This answers O-77 and O-59. (3) Mechanical fidelity and the complexity of the strategic environment are two separate axes of the roadmap. After F1.5, river access, objectives and jungle come before a deeper champion. (4) Routine choices need no approval between the two stages. (5) Training: the everyday profile, one seed, at most 30 minutes per pilot, 60 per stage and 120 in total. | The owner's instruction. The destination is a multi-lane macro simulator for counterfactual decisions and the review of games. |
| D-139 | **Orb, mana and magic resistance, mechanics version 5.** The ability marks a circle within 800 of the caster and damages every enemy unit in it 0.6 s later. Its damage, mana, cooldown, range and radius are the reference mage's. **`assumed`:** its rank follows the level alone, with ranks at levels 1, 4, 5, 7 and 9. A cast takes no time and leaves a walk and a windup as they are, because the reference ability has no cast time. A cast beyond the range is refused and does not walk the champion closer. A hit counts for kill credit by the time of the cast. A hit on the champion calls the tower and not the minions, because the reference call for help needs a targeted attack. It does no damage to towers. The golden digests are re-pinned, and the golden scene has a new seed because the old one no longer reached its minimum of credited kills. | f0_decisions.md §14.1. A game without a cast is unchanged: three 20-minute games of the controllers are identical in versions 4 and 5. |
| D-140 | The interface gets two verbs, one that casts at the seen position of a unit and one that casts by direction and distance. A chosen point beyond the range is pulled back to it. Own mana, mana cost, cooldown and damage are present values. The enemy's mana is delayed, and its cooldown is never shown. Areas on their way are a section of their own. New columns stand at the end of a section, so a trained network can be widened. | learning_interface.md §3 and §4. A player sees the enemy's mana and the marked ground, and not its cooldown. |
| D-141 | **Provisional.** F1 closes with the outcome continue (f1_orb.md §10). Five of eight situations moved and two were needed, and one self-play pilot met its pass line after 10.6 minutes of training. It is not extended, no second seed is trained, and the agent without casts of f0_decisions.md §14 step 4 is not trained either. | f1_orb.md §8 and §9. The question was feasibility, and it is answered. A stage uses the minimum necessary compute (D-120). |
| D-142 | **Gold can be spent, mechanics version 6.** A champion buys at its own fountain or while it is dead. Eight items are rows of the ruleset: Amplifying Tome, Sapphire Crystal, Ruby Crystal, Boots, Doran's Ring, Lost Chapter, Needlessly Large Rod and Luden's Echo. Owned components are used up and taken off the price, at any depth. Items give HP, mana, mana regeneration, ability power (70% of it is added to the Orb), haste and movement speed. Starting gold is 500 and passive gold 20.4 per 10 s from 1:05. **Earned gold stays the score and the reward**, so a purchase is worth what it brings in later. The golden digests are re-pinned with a ruleset of 305 values. **`assumed`:** the second component of Luden's Echo is a Tome. **Left out:** selling, potions, Homeguard, the items' own damage effects, Lost Chapter's mana at a level-up, magic penetration and the slower growth of high movement speed. | The owner's order for F1.5 (D-138): a small data-driven item system in which recalls pay through purchases and not through a rule. The scenarios of S2 and S3 measure the same as before, 20 of 20 and 13 of 13. walkthroughs/f1_5.md |
| D-143 | The interface gets one Buy verb per item. The own purse and items are present values, the enemy's items are delayed and its purse is never shown. The timed scripts of the environment shop from a fixed list, by their own purse as it is now. `bots::decide` still never buys, so the scenarios of S3 stay comparable. A ruleset with `economy.item_slots` = 0 closes the shop. | learning_interface.md §3 and §4. A player knows its own gold and does not see the enemy's. |
| D-144 | **Provisional.** F1.5 closes with the outcome continue, and **no agent is trained at this stage.** The gate written before the values asked for two moved situations and a script that gains by going home for an item. One situation moved, and that script broke even. Scripts shop. | f1_5_economy.md §5, §7 and §10. A full purse does raise the value of going home, for scripts and for the trained agent of F1. |
| D-145 | **Provisional.** Learned micro is kept as one of the players that carry a game on after a decision, and is not extended for its own sake. Values of recalls may be read from scripts alone, once a script punishes low HP. Values of trades and contested last hits need the trained agent beside the scripts, because the two disagree on the sign. | f1_orb.md §9.3, f1_5_economy.md §8 and §9. The agent cost 10.6 minutes of training on top of the F0 agent. |

## Decided by the owner on 2026-12-28, and made while building the full map, 2026-12-29

The owner accepted F1 and F1.5 for exploratory feasibility and asked for the full map in one unattended session. D-146 is the owner's. The others are the agent's choices, and each is the working assumption until the owner's review.

| Id | Decision | Reason in brief |
|---|---|---|
| D-146 | **Agreed, the owner's direction of 2026-12-28.** The strategic environment goes straight to the full map with ten champions, and learning grows inside it one decision at a time. This answers O-78. The principle for every later stage: *implement the mechanisms that make strategies valuable, and never the hoped-for strategies in the action space or the reward.* Substantial training on the full map and a merge into `main` wait for the owner. | The owner's instruction. Macro decisions do not exist in one lane. |
| D-147 | **Two worlds, one text of the shared rules.** The phases of the tick are function templates over the state and its rules, and `State` and `RiftState` stay two types. The full map has its own mechanics version (`RIFT_MECHANICS_VERSION`, 1 at first and 2 since D-157). A rule that both share changes both versions. | [full_map.md](full_map.md) §6. A copy would need every fix twice. One state for both would make every lane game three times larger and move every lane digest. The lane's digests and speed are unchanged. |
| D-148 | **The map is exactly symmetric under a half turn,** although the reference map is not quite. Structures, camps and paths are averaged with their counterparts, and the terrain of one half serves both. The dragon and the Baron keep different pits. | A mirrored game must stay the mirrored game to the last byte. It finds faults that nothing else finds, and a learner may use it to double its data. |
| D-149 | **Ground and ways.** Walls come from the published minimap picture, on cells of 50 units, because no navigation grid is published. Units go around corners by the shortest way between corners, computed when the rules are loaded. `assumed`: the picture is good to about 30 units. | rift_reference.md. The error is far smaller than a macro distance. |
| D-150 | **One kit for ten champions,** with small shares by role, the Orb as the only ability and the eight items of F1.5. The jungler's damage to monsters is fitted to the time of a first clear in guides, which turned out to describe an older season (O-86). All shares are `assumed`. | Mechanical fidelity is the other axis (D-138). It costs the most, and it should wait for a macro decision that needs it. |
| D-151 | **Sight belongs to the core.** It is a bit on each unit, refreshed every fourth tick. The observation, the mask and the scripts read this bit and nothing else decides what is hidden. A team keeps where it last saw an enemy and what it believes about each camp. | One rule in one place can be tested in one place: whatever a team cannot see may change without changing its observation. |
| D-152 | **Chance is a hash of the seed and a count,** for the elements of the dragons, the side of a scuttler and ties. There is no generator whose state moves. | Two branches of a counterfactual meet the same luck. The repository's rule forbids chance whose use depends on actions. |
| D-153 | **Three ways to play a seat:** orders every 8 ticks, one of 29 jobs that a script carries out, or the script. A job names a place or a unit and never a purpose. Seats can be mixed in one game. | [full_map.md](full_map.md) §8. A macro learner then decides about twenty times less often than one that gives orders, and about fifty times less often when a job lasts until it is done. Learned micro is one of the comparisons and not a condition. |
| D-154 | **Four layers of reward:** facts, score, reward, objective. The engine keeps facts without fog, and Python computes the rest from two records. Critic value, win probability and counterfactual value are three different things with three names. | [rewards.md](rewards.md). A new reward needs no new game, and a fact does not become a reward by being recorded. |
| D-155 | **Provisional, the recommended first reward.** For whole games: ±W for the win, and gold + 0.42 XP as a potential. For scenarios without a winner: the difference of the same score between the teams. Team spirit 0.3 at first when several learners share a team, raised once they can farm, and 1 when one policy leads all five. Half-life 180 to 300 s, and longer for whole games once a critic has learned. If a plain difference is used beside the win, W must be large enough that ending a won game pays. | [rewards.md](rewards.md) §1. A potential cannot move the best play. A difference can, because it keeps what it paid for a lead when the game ends. |
| D-156 | **The macro curriculum is MC0 to MC7,** as situations that we evaluate. M belongs to V1, and F and E are the two axes. Values are read under four ways of playing on, at five horizons, in four scores, and for decisions about objectives by the winner. An answer is sure when it leads by its 95% interval and by 100 gold for the team (`assumed`). | [macro_curriculum.md](macro_curriculum.md), [macro_results.md](macro_results.md). No score that we have holds an entry for a dragon. |
| D-157 | **Mechanics version 2 of the full map: what two reviews corrected.** An independent reviewer read the engine, and we then compared every rule with the source it cites. *Rules that disagreed with their source:* a super minion did 60% of its damage to inhibitors and the Nexus and now does 12.5%. An inhibitor paid 50 gold to each of the five and now pays 50 in all, shared by those near (a simplification of the last hit). Plates of every tower lost worth from 11:00, and now only those of outer towers do, from 12:00. The mountain soul's shield came back every 5 s in a fight and now needs 5 s without damage. The Elder's burn had its size of 45:00 at any time and now grows from 25:00. *Faults in a tick:* a jungler could be healed out of its death by the monster it killed in the same tick. A kill of a champion that several shared went to the lowest seat, and chance now picks (D-152). A buff could pass through two kills in one tick. A wave could lose its siege minion while an inhibitor fell. *A leak:* a team that saw a camp's empty place learned whether the monsters still lived elsewhere. *Interface:* a script could order Smite and a recall in one tick, which ended the game as failed. | The review of 2026-12-29 and rift_reference.md rows A4i, I4, E14d, D41, D47. Each fault has a test in `test_rift_edges.cpp`, and each test failed before its correction. A third reviewer read the corrections and found none of them broken. The four smaller points it raised are in full_map.md §9 and wait for the next change of the rules (O-86), so that the studies are repeated once and not twice. The full map's pins and rules hash changed. The lane's did not. Every study was run again. |

## Decided by the owner on 2026-12-29, and made for MC1 and MC2

Each row is awaiting the owner's review unless it says agreed.

| ID | Decision | Where it is argued, and why |
|---|---|---|
| D-158 | **Agreed, the owner's assignment of 2026-12-29.** The full map is accepted. Next come the learning architecture, corrections of the simulator, MC1 and MC2, with at most 120 minutes of training in all, 30 for one run and one seed, and a stop for review before MC3. The first purpose of the project is to value macro decisions, for an advisor that looks at a finished game. Mechanical execution may be scripted where that helps. This answers O-80, O-82 and O-84 as far as each row there says. | The assignment, condensed in [mc1_mc2.md](mc1_mc2.md) §1. Nothing is merged into `main`. |
| D-159 | **Mechanics version 3 of the full map, part 1: the jungler.** *Two rules disagreed with their sources and are corrected without a look at the time of a clear.* The pet hits every monster that fights the jungler and not only the one it attacks (M6). Smite has one charge from the start, and its timer brings the second at 0:48 (M3). Whether two charges at 0:48 is the right reading is likely and not confirmed. *Then one number was fitted again.* `role.jungle.monster_share` goes from 2.2 to 2.0, the value that is closest to the times at which six champions finish each of the six camps on a match tracker (patch 26.24). Our fastest full clear is now 173.9 s. | [rift_reference.md](rift_reference.md) §"The first clear", `studies/rift_map/first_clear.py`. **This is a fit to six published times, and the full clear is one of them.** So the full clear is no evidence for the model. The other five times are close (2.6 s of root mean square error over all six), and that is weak evidence, because one number was free. We first tried to fit the first camp alone and keep the other five as a test, and the test failed by 15 to 22 s. A second tracker gives 171 to 173 s for four fast champions and 177 s for all. |
| D-160 | **Part 2: gold keeps a use.** 28 items join the lane's eight, with the prices and attributes of patch 26.24, and ten builds, two for each role. A component that we do not sell is replaced by the nearest one that we do. All of it is data in `rules.toml` (`[gear.*]`, `[build.*]`), and `game.gear = 0` brings the old items back. Special effects are left out: an item is its attributes. Every seat shops by a script (`bots/rift_shop.cpp`), also one that learns. The build is drawn for each place in the team, the same for both teams, so that a mirrored game stays mirrored. The order of buying is no longer an action. The observation shows the price of the next item and the gold that is missing. | Assignment, part 2. A recall then costs the time it takes and brings what the purse can pay, and a learner can only choose when. In scripted games a champion ends with 440 to 1,840 gold in its purse, where it was 4,460 to 10,080. OpenAI Five scripted builds as well ([learning_architecture.md](learning_architecture.md) §2). |
| D-161 | **Part 3: four small faults** of [full_map.md](full_map.md) §9 as it stood under version 2. Kills that teammates share in the same instant are drawn by chance. A jungler that falls in the tick in which it takes a buff passes nothing on. The mountain soul's shield counts the time before the soul. A team that sees an empty pit goes on believing in the monster, because every death there is announced. | Each has a scene in `test_rift_edges.cpp`. An independent check reverted each change alone, see D-164. |
| D-162 | **Four styles of script.** The first one is unchanged. *Reactive* turns on enemies at an objective, defends its jungle, joins a serious fight near by, uses a lead, farms unless the lane is free, and sends no more people to an objective than it needs. *Aggressive* also hunts weak enemies and takes camps while the enemy's jungler is elsewhere. *Quiet* farms its own place. The decision is a function of what the team knows, without memory. | Assignment, part 2, and O-84. They are partners and opponents for learners. None is the best: over 32 games each, quiet beats reactive in 73%, first beats quiet in 69%, and first against reactive is even (`studies/rift_map/styles.py`). |
| D-163 | **A learner's job never waits for teammates.** The rule that four gather in front of a dragon belonged to the job and now belongs to the script's plan (`Job::party`). | [learning_architecture.md](learning_architecture.md) §5. A learner that named the job would have seemed to group. |
| D-164 | **The digests of the scripted game and the hash of the full map's rules are pinned anew for mechanics version 3.** The lane's digests and the hash of its ruleset are untouched. | An agent that had not written the changes put a switch on each of them and compared the new engine with the old one, field by field. With every change off, 72 of 72 scripted games are equal to the old engine up to 40 minutes or their end. Each change was then turned on alone in 12 games. The first tick that differs lies where the change can act: monster share from the first camp (tick 1,682), the pet (2,486), items from the first shopping trips (3,193 to 6,753), Smite at the start, minions killed together (4,171 to 30,481), a pit seen empty (9,000 and later), monsters killed together (6 games of 12). The mountain soul's shield differs in 8 of the 72 games. The fallen killer never occurs in scripted play, so only its own scene covers it. The check also found **a cause that we had not listed**: the shop buys the dearest part that it can pay, and the old one took the parts in their order. So `game.gear = 0` brings back the old items and not the old order of parts. It found two mistakes, which are corrected: a ruleset with one charge of Smite or one ward broke the state at 0:48, and one test had been loosened. |
| D-165 | **Laners stay poor at jungle camps, and MC1b asks the jungler instead of the middle laner.** The first values of MC1b's plans had the middle laner die in about half of its visits to a camp. Alone and with full HP it dies at every camp at levels 6 to 8. | The second and third ability of the reference mage would shorten the fight by a factor of 1.2 (`studies/rift_map/laner_share.py`), which does not change the answer. The rest follows from the reference's own numbers and from the pet, which halves what camps do to a jungler. We did not raise a number until camps looked right. For a jungler both a wave and a camp are real options, so the question of MC1b keeps its sense. The values that were computed for the middle laner were thrown away before any training. |
| D-166 | **MC1a is closed as a miss after three runs, and MC1b and MC2 went on.** The learner lost 11.4% against the best order, where the pass line was 5%. | Two explanations were tested, too little choice kept open and a noisy signal, and neither closed the gap ([mc1_mc2.md](mc1_mc2.md) §5). A fourth run would have been a search for a setting. *Later the same day a review found faults in the learner that all three runs had (D-170), so how far it can get here is open.* MC1b and MC2 do not depend on a pass: their scenes ask for one or two choices in place of an exact order, and they use the same network, which had learned as much as a simple rule knows. |
| D-167 | **A dragon counts 1,298 gold in every value and pay of MC2.** `assumed`, from what five champions would pay in a shop for its lasting bonus. | The way that we preferred asked who wins games with and without the bonus. It gave 2,553 gold with an interval from 839 to 16,189, and we had fixed before the run that an interval wider than a factor of ten is not used. Results are counted again at prices from 0 to 2,553 ([mc1_mc2.md](mc1_mc2.md) §9). See O-88. |
| D-168 | **In MC2 the scene sends the others to the dragon, and the learner decides whether it joins.** Our jungler goes unless it is busy, and none, one, two or four enemies go. They follow a fixed rule and do not react to the learner's choice. | In the first draft nobody went. The mid laner stood alone at the dragon and died in nine of ten visits, so there was no question. Whoever is sent, from where and when, is drawn at random with a seed and is not chosen by a result. The price is that MC2 says nothing about calling others to an objective. |
| D-169 | **MC2's books have more scenes and fewer repeats, and its held-out combinations are drawn for each number of enemies.** 288 final scenes with two displacements in place of 144 with four. | The first validation book had an uncontested dragon in 4 of 72 scenes. Scenes also differed much more than repeats of one scene, so repeats bought little. Changed before the registration and with no value of a final book seen. |
| D-170 | **A learning experiment begins with a positive control:** pay by a made-up rule that needs the circumstances in question, on real observations, with as many decisions as the planned run. The run starts only when the learner finds that rule. The learner of MC1 and MC2 was repaired in the same step: whole episodes in each round, every start once per pass, inputs capped and scaled. | A review found that the learner of MC1b could not react to its health at all, and we had reported this as a result about the game ([mc1_mc2.md](mc1_mc2.md) §8). `control.py`: before the repair it found nothing even at an effect of a whole spread of luck, and afterwards 77% and 93% of the gain. |
| D-171 | **The last 30 minutes of the budget went to MC1b and MC2 once more, 15 each.** Not run: MC2 paid without the dragon's price, orders in place of jobs, and a repaired MC1a. | MC1b's result was damaged most, and MC2 is what the assignment ends with. The other three answer side questions. What a missing dragon price does can be read from the plans' values ([mc1_mc2.md](mc1_mc2.md) §9), and the code of the other two is ready. |
| D-172 | **A probe is read at the first choice, and beside a rule that cannot see the circumstance.** The share of a minute is shown as well, with intervals, but it mixes a choice with what happens afterwards. | We had read MC2's probes from shares. With four enemies the learner's share for the dragon fell by 13 ±5 points, and the share of a rule that knows nothing of enemies by 17 ±4, because the dragon is dead sooner. The first choice, before anything has happened, fell by 9 ±6 and the rule's by 0. For our jungler the share fell and the first choice did not ([mc1_mc2.md](mc1_mc2.md) §7, `closer.py`). |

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
| P-10 | The Move grid: 16 directions and four distances, 50, 150, 400 and 1,000 units. The worst angular error is 11.25 degrees, 29 units to the side on a 150-unit step. | F0 Checkpoint B, and again at F2 with O-10 |
| P-11 | Observation caps: the 16 nearest minions of each team and the 12 nearest projectiles. The standard game peaks at 13 minions per team, and a stacked wave can exceed 16. Since D-116 the environment counts the views in which a cap hid a unit. | F0 Checkpoint C: how often a cap hides a unit in learned play |
| P-12 | F0 episodes are cut at a fixed 10 minutes from the standard start. P-04's random cut between 16 and 20 minutes waits for a game with an economy. | F0 Checkpoint C |
| P-13 | Trainer defaults: a GRU of width 128 for the policy and another for the critic, half-life 60 s, λ = 0.95 at a decision interval of 4 ticks (D-111). | F0 pilots A2 and A4 |

P-02 (the observation delay) became decision D-37.

## Open questions

| Id | Question | Recommendation | Who decides, when |
|---|---|---|---|
| O-1 | Is the compute budget enough for wave management to emerge, not only last-hitting and trading? | Unknown. Stages S0 (GPU spike) and R1 are the gates. | Evidence, R1 |
| O-2 | Does perfect mechanical play make two identical ranged champions stop trading? | Measure trade frequency in the pilots. Any response is a named variant (D-37). | Evidence, R2 |
| O-3 | **Provisional at S3: no collision (D-84).** Do champions collide with minions? | Start without. Record the simplification. | Owner, S3 |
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
| O-14 | **The means exist since D-114. The amount stays open.** How much start-state variation in training? | A reported hyperparameter, chosen at R2. | Evidence, R2 |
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
| O-28 | **Answered for learning at F0 by D-114: from a start book, with the seed in the environment and not in the state. A replay still has no starting snapshot.** How does a game start from a varied state (design.md §13.4), and where do the seed and the random generator live? | The state has neither yet, because S1 has no random draw. Add them with the first rule that needs them, and add a starting snapshot to the replay format at S5. | Evidence, S3 to S5 |
| O-29 | The game's files hold targeting constants that no page explains: at most 5 attackers counted per target, a distance factor of 0.8 per attacker and 0.6 per neighbour, a range factor of 0.7. They suggest that the reference scores targets by distance adjusted for crowding, which would spread a wave's fire. V2 does not model this. Does the owner see minions spread their fire in the reference game, or focus one target? | Watch which minion a wave's casters shoot in practice mode. If they spread, a crowding term is a missing mechanic, and it would change how fast an advantage grows. | Owner, H2 |
| O-30 | Tower systems left out at S2: the siege minion's 30% attack speed against mid-lane towers, the 80% damage reduction of a tower with no enemy minions near, tower attack damage growth, plates. | The first two with tower economy at S5, the third with champions at S3, plates at S5. | Owner, S3 and S5 |
| O-31 | Does the first wave already have the 0:30 stat upgrade (melee 465 HP) or base stats (430)? | 465, from the wiki's wording. The first melee minion of a game settles it. | Owner, H2 |
| O-32 | Is attack range measured between edges (centre distance up to range plus both radii), and does a missile disappear when its target dies first? | Both yes, from recollection. The sweep runs centre-to-edge ranges. | Owner, H2 |
| O-33 | What share of a minion's maximum HP does a tower shot remove on the current patch? The 45%, 70% and 14% are from a 2016 patch line. | Count tower shots per minion kind in practice mode. | Owner, H2 |
| O-34 | Is the last-hit grace threshold 0.35% or 35% of maximum HP? | Unknown. It matters with champions (S3). The sweep runs both. | Owner, S3 |
| O-35 | In waves after the first, how many different enemy minions do the three casters of one wave hit per volley on the current patch? This refines O-29. | Unknown. The engine sends each to its nearest enemy. Measurement T1 and T2 of [targeting_review.md](targeting_review.md). | Owner, H2 |
| O-36 | Does the first wave still follow its documented special rules (attacks spread over the three melee minions, special ranges, no re-evaluation), and does V2 need them to reproduce the first deaths? | Not modelled. Measurement T3. | Owner, H2 |
| O-37 | What do the `ai_Target*` constants of O-29 do: the first-wave rule, a crowd score for all waves, or nothing in use? | Unknown. No source explains them. | Owner, H2 |
| O-38 | When does a minion with a live target change it: on a timer, on a heard call for help, on a collision, or never? | The engine looks every 3 s between attacks (D-66). Measurement T4. | Owner, H2 |
| O-39 | Does a minion attacking a minion still raise a call for help on the current patch, and from how far is it heard? | Unknown. Measurement T5. | Owner, H2 |
| O-40 | Among enemies of equal rank, does a minion take the nearest in a straight line or the easiest to walk to? | Straight line in the engine. Measurement T6. | Owner, H2 |
| O-41 | Does a minion give up a target it has not attacked for about 4 s? | Not modelled. Measurement T6. | Owner, H2 |
| O-42 | What is the search range of later waves per minion kind: 500 for all, or 700 for casters? | 500 and 700 (D-66). Measurement T7. | Owner, H2 |
| O-43 | Do the two fronts of an untouched fight cross each other, and by how much? | They cross by 600 to 770 units in the engine. Measurement T8. | Owner, H2 |
| O-44 | How often does an untouched reference lane stay even through the second and third waves? | Always in the engine, which has no randomness. Measurement T9. | Owner, H2 |
| O-45 | How far and how long do minions follow a champion, and what ends it? What are `ar_stopattackrangemodifier` and `ar_ClosingAttackRangeModifier`? | The engine drops a champion that leaves the minion's acquisition range, and a call for help lasts 2.5 s (D-81). Measurement T10. | Owner, H3 |
| O-46 | Is the experience range 1500 (the wiki, the barracks configuration) or 1400 (each minion's record)? | 1500. | Owner, H3 |
| O-47 | Does the experience a minion gives grow with game time? | Constant in the engine. | Owner, H3 |
| O-48 | Is the level formula g × (n − 1) × (0.7025 + 0.0175 × (n − 1)) right for the pinned patch? | Assumed from recollection. Read the wiki's champion statistics page. | Owner, H3 |
| O-49 | Does a basic attack on a champion draw minions when its windup begins, when the missile leaves, or when it lands? Must the attacker be inside each minion's own acquisition range? | At the start of the windup, and yes. | Owner, H3 |
| O-50 | Where does "the closest enemy champion" rank against a plain enemy tower for a minion? | Below it, so a wave at a tower ignores a champion that has not attacked. | Owner, H3 |
| O-51 | What does a tower do with a windup in progress when it turns to a champion? | It starts a new windup. **2026-12-28:** an experiment that made this windup 1 ms changed nothing for an attacker up to 100 units inside the tower's reach (f0_selfplay.md §1.1). | Owner, H3 |
| O-52 | Hypothesis H-2 failed because minions with no minion in reach take a champion and follow it. Is that how the reference behaves when a champion stands within 500 of enemy melee minions whose targets have just died? | Unknown. It follows from D-81 and is the first thing to try by hand in the viewer scenario `hold-1-lasthit`. | Owner, H3 |
| O-53 | A minion drops a champion that leaves its search range, and a windup in progress is cancelled. A caster's reach (663 between centres) is close to its search range (700), so a champion that keeps walking is never hit by casters or siege minions, and drawing them costs nothing. The 2016 developer post describes no leash and a give-up after 4 s without an attack. Which rule does the reference follow today? | The drop rule of D-81 stands, flagged. The audit's finding M-1 and [targeting_review.md](targeting_review.md) rows 10 and 12 hold the evidence. Measurement T10. **Kept on 2026-12-28 by the owner (D-131).** At an agent's timing the dodge works against a caster only within about 5 units of the edge of its reach. Reopened if trained agents use it. | Owner, H3. Decide before R0 builds on minion aggro. |
| O-54 | Does a missile in flight follow a champion through its recall? | Yes in the engine: it lands at the fountain some seconds later. | Owner, H3 |
| O-55 | After an outer tower falls, a wave can pile up at the inner tower faster than the tower kills it, and the game fails for lack of minion slots. Two of four seeds of the scripted scene, which adds one to three minions every four seconds on top of the waves, ended that way near minute 14. Does a real game without those extra minions reach the limit, and what should the backstop of D-13 be? | Unknown. The standard game without commands runs 30 minutes in the tests. | Evidence, S5 |
| O-56 | A tower turns to a champion that damages the enemy champion only if the attacker is inside the tower's reach on the tick the damage lands. An attacker that steps out while its missile flies is never targeted (measured: 0 HP lost over 25 s, the victim dies). What does the reference do with an attacker that has left the range when its attack lands? | **Answered on 2026-12-28 (D-131): no memory.** Such an attacker is let go. Its frequency is measured in every reading of self-play, and it comes back to the owner if it becomes disproportionately effective. | Closed |
| O-57 | Two positions cost nothing: the lane's side wall is outside both enemy towers' reach, and a champion 680 behind the enemy spawn point is targeted by casters that stop at their wall and cannot reach it. Is the half-width of 600 right, and what does a minion do with a target it cannot reach? | Unknown. Both stand, flagged. s3_closeout.md §5, findings 4 and 5. | Owner, H3 |
| O-58 | Should kill gold and kill experience move ahead of the economy stage? At S3 a death costs only time: from 38% HP, dying returns a champion to full HP at the fountain 4.5 s sooner than recalling. | **Answered on 2026-12-28 (D-131): yes, before self-play and independently of abilities.** | Closed |
| O-59 | **Answered on 2026-12-28: directly after F1, as F1.5 (D-138).** Where does the lane's economy (items, plates, tower gold, the pushing advantage, homeguard) sit in the fidelity sequence? | The second half of F3, so the mirror lane is complete before archetypes. Earlier if F1 or F2 shows recall timing is distorted without it. **Checkpoint D gives a reason to bring it earlier:** gold that buys nothing distorts recalls and waves most (f0_decisions.md §11). | Owner, at the F1 checkpoint |
| O-60 | Can the champion representations and matchup associations of our separate drafting project serve V2? | Possibly at F4, as an input that tells a shared policy which champions are in the game, and as a guide to which archetypes to build. No dependency is taken, and an association learned from match data never sets a rule or a value of the simulator. | Research opportunity, F4 |
| O-61 | Should H-2 be restated? The closeout found that a hold of 221 s exists with a starting surplus of three casters and thinning allowed, and that on the start with one extra caster the wave is pushed out, not let in. | A two-sided band, a named starting surplus, thinning allowed. The two measures disagree: by the lane book's one-sided measure a last-hitter standing at a fixed spot keeps the one-caster wave out of the tower's reach for 217 s, while the wave leaves at 58 s. That changes a hypothesis, so the owner decides. s3_closeout.md §4. | Owner |
| O-63 | **Answered on 2026-12-28 by D-115: yes, and it is built. The text below describes Checkpoint A.** Should the batch of games be saved with a checkpoint, so that a resumed run continues its games? Today a resume restarts them, which loses partial episodes. | Yes, before pilot P1. Until then every checkpoint restarts the games, in an unbroken run too, so no game grows older than the time between two checkpoints. The state is plain bytes, so a snapshot of each game's stored states and counters is small. | Before F0 pilot P1 |
| O-62 | What should happen to an agent's order on a unit that died during the observation delay? | Nothing is issued and the order is counted as stale (D-97). In the reference game a click on a unit that has just died lands on the ground and becomes a move (unverified recollection). | Owner, at Checkpoint A |
| O-64 | Which thresholds separate continue, simplify and abandon, and how many sessions of engineering may a stage take? | **Revised on 2026-12-28 (D-121):** 2 training hours on the first seed, the owner's limit, and at most 8 more by exception, `assumed`. The other values of research_framework.md §7 are `assumed` too. Nothing measured supports a default limit on sessions, so each stage's plan states one. | Owner, before the first stage is judged by them |
| O-65 | Is the set of decisions in research_framework.md §3.1 right, and is each stage's most expected change (§2.2) the right one? | Both are an agent's first draft and need the owner's knowledge of the lane. | Owner, before F0 Checkpoint D |
| O-66 | Can 3 training seeds resolve a margin of 20 gold? Below that margin, the pay of one melee minion, a decision value is too small to call. | Unknown. To read "unchanged", the standard deviation between seeds must be about 8 gold or less. If it is larger, the owner raises the margin or approves more seeds. **Partly answered at Checkpoint D:** the sampling error is ±20 gold undiscounted and ±7 discounted. Three agents of one run differ by 36 and 19. The spread between seeds is still unknown. | Evidence, F0 Checkpoint D |
| O-67 | How and when are decision values compared with real play? PQ-7 tests only whether the method agrees with itself. | Not planned yet. It has to happen before anyone acts on a post-game analysis. | Owner |
| O-70 | Which scripted last-hitter is the pass line of criterion B3, the untimed or the timed one (D-117)? | **Answered on 2026-12-28 (D-125): the timed one,** with the untimed score printed beside it. | Closed |
| O-71 | Do H-11 to H-14 replace H-8 to H-10 as written? | **Answered on 2026-12-28: yes.** The owner asked for the revised hypotheses at Checkpoint C. | Closed |
| O-72 | Are the thresholds marked `assumed` in f0_pilots.md right? They include the pass line of P1a, the smallest exposure for which a rate is reported, the rule for early stopping and the budgets. | As written. Each may change before the run that uses it, and not after. | Owner, before each run |
| O-73 | Does the creep score of the timed last-hitter stay the pass line of pilot P1b? Over 12 seeds of the phases the timed `Pusher`, which attacks without pause, is within 0.28 ± 0.24 to 0.73 ± 0.22 minions of it, and on the stopping book within 0.39 ± 0.26 (f0_pilots.md §10.3). | **Answered on 2026-12-28 (D-125): yes,** with the timed `Pusher` as a second comparison. | Closed |
| O-74 | Is P1a repeated with the value at a cut set to zero, for that pilot only? The alternatives are to count the diagnosis as a pass, to lengthen the episode, or to shorten the half-life. | **Answered on 2026-12-28 (D-128): yes.** P1a then passed. | Closed |
| O-75 | Is the self-play experiment of f0_pilots.md §10.11 approved as written: one seed from scratch, at most 30 minutes of training, criterion C1 at two evaluations in a row? | **Answered on 2026-12-28: yes,** with kill gold and experience built first (D-131). | Closed |
| O-76 | Does the project go on to Checkpoint D, on saved states and without training, and then to F1? | **Answered in part on 2026-12-28: Checkpoint D yes (D-135), and it is done.** F1 is O-77. | Closed |
| O-77 | **Answered on 2026-12-28: yes, with a set of situations, and the economy follows in any case (D-138).** Is the minimal F1 of f0_decisions.md §14 approved: Orb, mana and a cooldown, scripts first, a gate before training, at most 30 minutes of training per arm? And if the gate fails, does the lane's economy come before skillshots (O-59)? | Recommended: yes to both | Owner, after the review of Checkpoint D |
| O-78 | What comes after F1.5? We recommend environment level E2 with one piece of E3: ground beside the lane, one neutral objective that appears there at known times, and no jungler and no sight yet. | **Answered on 2026-12-28 by D-146: the full map at once.** The recommendation was: River access alone gives nowhere worth going. One objective makes leaving the lane a decision with a price, which wave, HP and purse then set. The gate would be the one of F1.5: scripts first. |
| O-79 | May the full map be merged into `main`? | **Answered on 2026-12-29: yes.** The owner asked for the merge as the milestone `full-map`. The recommendation was: Yes, after the owner has watched the replays. The lane is unchanged, and the full map stands beside it. | Closed |
| O-80 | **Answered on 2026-12-29: MC1, then MC2 (D-158).** Which learning experiment comes first? | MC1, one learner that names jobs among nine scripts, one seed, at most an hour (macro_curriculum.md). | Owner |
| O-81 | Is one kit for ten champions enough for macro values? | Yes for the first levels. Add crowd control or a second kit only when a decision under study depends on it. | Owner, after MC2 |
| O-82 | **Answered on 2026-12-29 by D-160.** The scripts' item lists end at 4,650 gold for the top and the support and at 7,050 for the others, complete between 18 and 33 minutes in the median game. After that a lead stops growing in strength. Which items come next, and do attack items belong to them? | Six to eight more finished items, two of them for attack damage, before whole games are trained. | Owner |
| O-83 | Scripted games are long: of 96 games 20 were not over after an hour, and the median is 50 minutes. Is that a fault of the scripts or of the rules? | Find out with a script that groups after a won fight. Change no rule to shorten games. | Evidence |
| O-84 | **Answered on 2026-12-29 by D-162: more scripts.** The scripts have known holes: nobody helps an invaded jungler, and a group that was told to take an objective does not turn against enemies who shoot at it. Is a second script written before learning, or does a pool of learned opponents replace it? | A second script. It is cheap, and macro values need it as well. | Owner |
| O-85 | Does the interface of the full map get an observation delay, as the lane has (D-37)? | Yes for learned orders, and not for jobs. | Owner, before orders are learned |
| O-86 | **Answered on 2026-12-29 by D-159, with published times.** One check in the practice tool is still useful: does a jungler have two charges of Smite at 0:50? How long does a first clear of six camps take in the current season? The jungler's damage to monsters was set so that ours ends near 3:15 to 3:30, and that range is from before patch 26.1, when scuttlers came 35 s later. | Time one clear in the practice tool with an average jungler, then set `role.jungle.monster_share` once and repeat the studies. We expect about 2:40 to 2:55, so our jungler is probably too slow now. | Owner, a measurement |
| O-87 | How much HP does a laner of level 6 to 9 lose at the raptors in the reference game, and how long does it take? In ours it dies or nearly dies until about 10:00. | A few minutes in the practice tool answer it. Until then no study lets a laner clear camps and calls the result macro. | Owner |
| O-88 | What is a dragon worth for the rest of a game? Ours is 1,298 gold from a shop (D-167). The shares of won games say about 2,550 and are too imprecise. | Keep the price and report how a result changes between 0 and 2,553. A better number needs either several thousand scripted games, about two hours without any training, or published win rates by dragons taken with the gold lead held equal. | Owner |
| O-89 | What comes first after MC2? | Two studies without training: how much of a gain could the player have known, and does a plan's value change when MC2's learner plays on in place of the script ([mc1_mc2.md](mc1_mc2.md) §15). MC3 after them. | Owner |
| O-90 | Is there a new training budget, and for what? | 25 minutes for jobs against orders and for MC1a with the repaired learner, after O-89. The first 120 minutes are spent (119.9). | Owner |

## Research hypotheses

A hypothesis is recorded before the evidence exists. Stage S2 adds numeric predictions to H-1a to H-1c from a worked model before running the scenarios. When a stage tests a hypothesis, add the result and a link here.

| Id | Hypothesis | Tested at | Result |
|---|---|---|---|
| H-1a | With no champions, symmetric waves keep their fight within a band around the midpoint indefinitely. | S2 | Holds, for a trivial reason: the game is an exact mirror with no randomness. It is not evidence of stability. A difference of 1 HP dies out, and larger ones below one minion break the mirror in a direction that is close to arbitrary. [wave_results.md](wave_results.md) |
| H-1b | A one-time surplus on one side grows over the following waves while the fight is on that side's half of the lane, and stops growing or reverses beyond the midpoint. | S2 | Half right, for a surplus of one minion or more. The surplus grows. It does not stop beyond the midpoint: in every surplus scenario it reached the tower. This rests on focused fire (O-29). The model note predicted this before the runs. |
| H-1c | After a wave dies at the enemy tower, the next fight moves back toward the pusher's side. | S2 | Holds when the crash lasts until the defender's next wave arrives (13 of 14 scenarios with a crash). The first wave of the game, crashed alone, dies about a second too early and does not bounce. The lane then swings from tower to tower and does not settle. |
| H-2 | A scripted controller that only last-hits and positions itself holds the fight outside its own tower's range for at least 90 s (three waves) against an unattended enemy wave. | S3 | Not supported. In the two scenarios that test it the fight entered the tower's reach after 14 s and 11 s, against 46 s and 10 s with no champion. The controller attacks only minions that are about to die and has no way to hold a count. In one scenario it made things worse: enemy minions with no minion in reach took the champion as their target and followed it in (O-52). See [lane_results.md](lane_results.md). **Closeout, 2026-12-27:** the result stands. Its cause is the controller and the scenario, not the mechanics: a controller that stands inside its tower's reach, last-hits and thins the enemy to parity held the three-caster start for 221 s ([s3_closeout.md](s3_closeout.md) §4, O-61). |
| H-3 | A compiled core steps a 60-entity scene at 100,000 ticks per second per core or better. (Written for Rust, restated for C++ after D-40.) | S0 | Confirmed on the toy scene: 319,000 in Rust, 329,000 in C++. See "Measurements". |
| H-4 | The trainer reaches the stated fraction of the searched optimum on every small task of design.md §14.4, including the memory task. | R1 | |
| H-5 | Last-hitting and trading emerge at both half-lives (60 s and 300 s). Wave-level behaviours, if they pay at L2, appear at 300 s and not at 60 s. | R3 | |
| H-6 | Agents learn the Orb then Repel stun without any shaped reward. | R3 | |
| H-7 | Agents act on the enemy's Repel cooldown, which they can know only by remembering the cast. | R3 | |
| H-8 | Spacing. Against the scripted last-hitter, a self-play agent spends more of its time between its own attack range and the enemy's attack range plus one decision of walking than the scripted last-hitter does. | Withdrawn | **Withdrawn on 2026-12-28, before any test, subject to O-71.** Both champions share one distance and have the same range, so the two shares of a game are equal whatever the champions do. H-11 and H-12 take its place. |
| H-9 | Trading on the enemy's last hit. A self-play agent attacks the enemy champion more often per second while the enemy winds up on a minion than while the enemy is idle. Read only as a behaviour of the simulator: a kill pays nothing at F0. | Replaced | **Replaced by H-13 on 2026-12-28, before any test, subject to O-71.** The enemy winds up on minions when it stands at the wave, and that is when it is near us. The rate then rises without any intent. |
| H-10 | Aggro management. HP lost to minions per attack on the enemy champion falls during self-play training. | Replaced | **Replaced by H-14 on 2026-12-28, before any test, subject to O-71.** The ratio has no value for an agent that stops attacking champions, and it falls without any skill when fewer minions are near. |
| H-11 | Response to a spent attack. In the two branches of f0_pilots.md §3.4, the mean response of a self-play agent is above zero, its interval excludes zero, and it is larger than the scripted last-hitter's in the same states. Expected: uncertain, leaning null. | F0 Checkpoint C, 3 of 3 seeds, subject to O-71 | One seed: not supported. Response −13 [−20, −6] units, and the control −17 (f0_selfplay.md §8). |
| H-12 | Standing back. With the enemy champion present, a self-play agent stands farther behind its leading minion than with the enemy absent, at a matched front position, minion count and HP share. Expected: uncertain. | F0 Checkpoint C, 3 of 3 seeds, subject to O-71 | Not tested at Checkpoint C. |
| H-13 | Answering a last hit. In the same branches, the agent launches an attack on the enemy champion within the window more often when the enemy attacked a minion than when it did not. Expected: null, because a kill pays nothing at F0. | F0 Checkpoint C, 3 of 3 seeds, subject to O-71 | One seed: no difference, as expected. No attack in 298 pairs of branches. |
| H-14 | Choosing the moment. The mean number of melee minions called is lower at the agent's launched attacks on the enemy champion than over the ticks when it could have attacked. Expected: not estimable if such attacks are rare. | F0 Checkpoint C, 3 of 3 seeds, subject to O-71 | One seed: met against its own copy, 1.16 [0.88, 1.43] against 1.81. No difference against the last-hitter. Needs 3 seeds. |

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

### Stage S3, champion basics and farming (2026-12-15): acceptance checks passed on the reference machine

**What ran.** `v2/tools/accept_s3.sh` on Windows, with Clang 23.1.7, Microsoft C++ 19.51 and Emscripten 7.0.5, and from inside it `v2/tools/linux_checks.sh` in a `gcc:14` container. The run is the fourth: the first three stopped at the lint, at the browser module's check script and at a viewer test, each on a consequence of the answers to the audit. Continuous integration has not run on this work.

- The C++ suite, 154 test cases, passes in five presets on Windows (Clang and the Microsoft compiler optimized, Clang under AddressSanitizer and UndefinedBehaviorSanitizer, WebAssembly optimized and under the sanitizers) and in three on Linux (GCC optimized, under the sanitizers, under ThreadSanitizer).
- The float lint is clean over the core, the controllers, the bindings, the apps and the tests, and reports 6 of 6 banned calls in its probe.
- The Python package installs through `pip`, and its 32 tests pass, on Linux under AddressSanitizer too.
- A replay of the scripted scene with champions, 36,000 ticks, is byte-identical from Clang, the Microsoft compiler and GCC. Replays recorded by the browser module under Node and by Python verify in every build.
- The S2 wave book measures what it measured without champions, 20 of 20 scenarios. The lane book measures what is on record, 13 of 13.
- The viewer typechecks, passes its 67 unit tests, builds, and passes its page check in headless Edge, which drives a champion with real mouse events.

**Defects the tests and the reviews found in the first version.** The random-ruleset test found two within minutes: a missile that outlived its champion marked the dead champion as having just hit the enemy, and a tower with a ramp limit of zero kept a reset time. The lint found three. The writer of the walkthrough found that a step could drop an order silently. The audit found the rest (D-89).

**Speed.** The machine was in use. Clang, optimized, one core, 7 runs after a warm-up, every run ending on the same digest. Both scenes now have two champions under scripted controllers, and the timed work includes the controllers' decisions.

| Scene | Ticks per second, median (range) | Living per tick, mean |
|---|---|---|
| The standard game for 20 minutes | 429,000 (419,000 to 451,000) | 15.7 minions, 2.8 missiles |
| The crowded fight | 209,000 (205,000 to 213,000) | 42.8 minions, 14.5 missiles |

The S2 figures were 399,000 and 177,000 on a busier machine, so the two sets do not show that champions made the tick faster. They show that the engine is still about five times above the 40,000 it needs. The limiter was not profiled. The roadmap asks for observation building in this number, and that module is not built (D-87).

**The lane study.** [lane_results.md](lane_results.md): expectations written first for eleven scenarios. By the audit's count 3 informative ones were met in full, 2 restate arithmetic, 3 were met in part and 3 were missed, hypothesis H-2 among them.

**The audit.** `artifacts/v2/s3/audit_s3_2026-12-15.md`, by a different model from the builder, in its own copy of the tree. No value tuned toward an outcome. Six major findings and ten minor ones. D-89 answers them. One is open for the owner (O-53).

**Limits.**

- No value has been compared with the reference game by eye or by measurement. The tests show that the engine follows its ruleset and its decision log.
- Casters and siege minions never hit a champion that keeps walking, and drawing them costs such a champion nothing (O-53).
- The order of prediction and measurement rests on hashes in an uncommitted tree.
- Seven rules are pinned only by the golden digest, by the walkthrough's count, and the roadmap's last-hit window scenario and the search oracle do not exist.
- In a long lopsided game a wave can fill a team's minion slots at the inner tower and fail the game (O-55).

**Records.** `artifacts/v2/s3/`: `predictions_hash.txt`, `lane_book_results.json`, `audit_s3_2026-12-15.md`. The raw acceptance log is `runs/v2/s3/accept_s3.log`, and the session's decision trail is `runs/v2/s3/decisions.tsv`. Both are outside git.

### Stage F0, Checkpoint A (2026-12-27): acceptance checks passed on Windows, the Linux checks did not run

**What ran.** `v2/tools/accept_f0.sh` on the reference machine, which runs `accept_s3.sh` and then the checks of the learning interface. The log is `runs/v2/f0/accept_f0.log`, outside git.

- The C++ suite, 171 test cases, of which 17 are new for the learning interface, passes in five presets on Windows: Clang and the Microsoft compiler optimized, Clang under AddressSanitizer and UndefinedBehaviorSanitizer, WebAssembly optimized and under the sanitizers. The batch's thread tests run in the three native presets.
- **The Linux container did not run, because Docker was not started.** GCC, ThreadSanitizer on the batch's thread pool, and the Python module under AddressSanitizer are therefore unchecked on this machine for this stage. Continuous integration ran them on the branch. Its first run failed to build the Python module under GCC, which rejects a lambda parameter that has the name of an outer local. After that fix, run 52175003083 passed both jobs: on Linux the three GCC presets with ThreadSanitizer, both WebAssembly presets, the lint, the Python tests with the trainer's, the replay checks and the viewer, and on Windows the Microsoft compiler, the pinned Clang, and the replays recorded on Linux, with a byte-identical recording. It is the first green run of the V2 workflow.
- The float lint is clean over the core, the controllers, the learning interface, the bindings, the apps and the tests.
- The Python package installs, and its 58 tests pass. 26 are new: 11 for `VecEnv` and 15 for the trainer.
- Replays are byte-identical from Clang and the Microsoft compiler and verify in every build. The S2 wave book and the S3 lane book measure what is on record, so the core is unchanged.
- The trainer runs two tiny iterations, resumes to four and evaluates. It refuses a run above 200,000 agent transitions without the owner's flag. The benchmark program runs at smoke size.

**No speed and no learning result exists.** The only timings are smoke runs of a few seconds on a machine in use, every one flagged `contended` by the program (background CPU 27% to 42%, GPU 17% to 45% busy). They are recorded here only to show what a flagged smoke run looks like: 267,000 to 292,000 simulation ticks per second on one thread over whole ten-minute episodes of 4 and 8 games. No estimate may be built on them.

**How the tests were checked.** The new C++ tests passed on their first run, so four rules were broken on purpose, one at a time: the view one tick too old, a reward that ignores the enemy's gold, team 1 not mirrored in y, a controller that decides only on phase ticks. Each broke exactly the test written for it. This was done by hand and left no script.

**The independent review.** A different model from the builder read the code, the documents and the decision trail. No critical defect. Five major findings: the training benchmark is too small to test criterion B1, every checkpoint restarts the games, the stagger points were confounded with the opponent type, the H-2 text switched measures, and the trainer's hidden-state reset was untested. The last three are corrected. The first two are recorded as work to do before any long run (learning_interface.md, "Known limits", and O-63).

**Records.** `artifacts/v2/f0/decisions.tsv` is the session's decision trail. The investigation scripts are in `v2/studies/s3_closeout`.

### Stage F0, Checkpoint A.1 (2026-12-28): smoke evidence only

**Acceptance.** `v2/tools/accept_f0.sh` passed on the reference machine on 2026-12-28, after the review's fixes: every check of the earlier stages, the C++ suite in five presets on Windows, the Python tests, the start books, a training run from a start book with a resume that continues its games, the evaluation with baselines, the refusals, and the benchmark program at smoke size. The log is `runs/v2/f0/accept_f0_a1.log`, outside git. A first run stopped on an internal error of the Microsoft compiler in the default build folder. Cleaning that folder fixed it, so it was stale output and not the code. **The Linux container did not run, because Docker was not started.** GCC, ThreadSanitizer and the Python module under AddressSanitizer are left to continuous integration. Continuous integration then passed both jobs, Linux and Windows, on commit `078860ed`.

**The independent review, 2026-12-28.** A different model from the builders read the code and the documents. It found no critical defect. It had seven major findings:

- Early stopping read the evaluations of another run when the folder was not empty.
- The plateau rule stopped runs that were still learning.
- An agent that always attacked the same row could win the two-minion books of P1a.
- The three books of P1b were confounded with game time.
- The phase of a timed controller had no test.
- The periodic evaluations escaped the budget guard.
- The rule for the soak's spread would have flagged almost every soak.

It also had six minor ones. All were fixed with tests. Where it applied, we checked each new test with two deliberate mutations. D-119 records the changes to the trainer and the benchmark program. **Not done:** GCC and ThreadSanitizer did not run on this machine, because Docker was not started.

The suites have grown to 186 C++ test cases, of which 32 are for the learning interface, and 94 Python tests, of which 20 are for `VecEnv`, 38 for the trainer and 4 for the arithmetic of the benchmark program. 92 of the Python tests pass, and 2 skip unless they are given the replays of another build.

**No benchmark and no training beyond a smoke run exists.** Each entry below says what it is. The core is unchanged: the mechanics version and the golden digests are what they were.

**GPU reproducibility, measured at one size.** The size was 64 games, a rollout of 32, width 128 and 2 iterations, on the RTX 3060 with PyTorch 2.14.1 and CUDA 13.0. Two runs with the same seed ended with bit-identical parameters. A run that was saved, loaded and resumed ended with the parameters of the unbroken run, also bit for bit. Both held in 6 of 6 repeats, over two processes. Two tests pin this and skip without CUDA. We do not rely on it at another size, on another machine or under another driver.

**The first learning run, a smoke test of pilot P1a. Smoke evidence, one seed, so it is no result.** 64 games against `Still`, rollout 64, width 128, on the GPU. It ran twice with the same settings and gave the same curve both times. The first run was planned at 196,608 agent transitions of training. With its evaluations that plan is 422,784, which the trainer now refuses without the owner's flag (D-119). The second run, after the review of Checkpoint A.1, was planned at 90,112 of training and 103,664 in 11 evaluations, 193,776 together. Each stopped by the pass line at 57,344, the second after 9.2 s of training. The score is the share of the 124 starts of the stopping book in which the agent took the minion's gold.

| Agent transitions | 8,192 | 16,384 | 24,576 | 32,768 | 40,960 | 49,152 | 57,344 |
|---|---|---|---|---|---|---|---|
| Greedy actions | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 |
| Sampled actions | 0.10 | 0.32 | 0.65 | 0.88 | 0.92 | 0.95 | 0.94 |

On the 124 starts of the final book the second run scored 1.00 with greedy actions and 0.968 ± 0.016 with sampled ones. The uniform random policy scored 0.056 to 0.065 on the three books of the task. The two-minion books were rebuilt after the review, so that the damaged minion is the first row in half of the starts and the second in the other half. On the rebuilt final book of 112 starts, which the agent never trained on, it scored 0.411 ± 0.047 greedy and 0.312 ± 0.044 sampled, where always attacking the first row scores 0.50. That fits the shortcut f0_pilots.md §10.2 predicts: with one minion on the lane, always choosing the first row is enough. The standard errors are over starts of one trained network and say nothing about another seed.

Both runs read final books. The first read the one-minion final book and the two-minion final book of that time, in which the damaged minion was always the second row, and scored 0.065 greedy and 0.137 sampled there. The second read the one-minion final book again and the rebuilt two-minion one. A run that counts needs new final books, or has to say that they were read before.

**The scripted baselines of pilot P1b, a script check over 12 seeds of the phases.** Minions taken per 40 s episode on the final book, 54 starts at 18 saved moments, with the standard error over saved moments: last-hitter 5.63 ± 0.33 untimed and 4.26 ± 0.27 timed, `Pusher` 3.94 ± 0.21 untimed and 3.53 ± 0.23 timed, uniform random 0.05 ± 0.01. The timed last-hitter minus the timed `Pusher`, paired by saved moment, is +0.73 ± 0.22 on the final book, +0.39 ± 0.26 on the stopping book and +0.28 ± 0.24 on the training book. The single-seed numbers first written into f0_pilots.md §10.3 (3.35 against 3.88) had the order wrong. The books were rebuilt after the review so that all three draw from waves 1 to 9 (O-73).

**The floor of the random policy, a script check.** A uniform random policy played 48 ten-minute games from 0:00 against `Still`. With a decision every 4 ticks it was paid in 8 of 216,000 agent transitions. With one every 2 ticks (432,000 transitions) or every tick (864,000) it was never paid. Beside a healthy siege minion it carried 69 of 1,007 windups to a launch at 4 ticks, 6 of 2,140 at 2 ticks and none of 4,300 at 1 tick.

**The checks behind the behaviour metrics.** Two scripted last-hitters gave a tether index of 0.29 and 0.30, against a mean of 0.22 when one path is shifted in time. In the test with two branches, with events taken from 680 units apart as f0_pilots.md §3.4 says, the last-hitter's median response was 0.3 units (mean −8, standard error 9, 44 events). A script written to tether gave a median of 109 (mean 102, standard error 3, 122 events). All 38 enemy minions that a call for help reached turned on the attacker, whether it stood or walked away.

**The interface beside the engine, a smoke run.** Three repeats on one core, flagged `contended` (CPU 31% busy and GPU 27% busy before the run), so these are not benchmark results.

| Kind of game | Observe and mask / engine (criterion B2) | Whole interface: (environment − engine) / engine | Engine, ns per tick |
|---|---|---|---|
| Agents at both seats | 0.134 (0.114 to 0.149) | 0.17 | 2,516 |
| Last-hitter at seat 1 | 0.142 (0.141 to 0.145) | 0.33 | 2,269 |
| Pusher at seat 1 | 0.140 (0.136 to 0.142) | 0.23 | 2,234 |

A copy of one state took about 175 ns. With a controller at seat 1, the environment's time includes the controller's decision on every tick. Over the eight smoke runs of that day the medians went from 0.134 to 0.160 for the first ratio and from 0.17 to 0.49 for the second.

**Records.** `artifacts/v2/f0/a1_decision_log.tsv` is the session's decision trail. The scripts are in `v2/studies/f0_pilots`. The output of the smoke runs is in `runs/v2/f0_pilots` and `v2/bench/out` (the table above is `f0_20261228-024310_interface_smoke.json`), outside git.

### Stage F0, Checkpoint B1, benchmark P0 (2026-12-28)

Both profiles ran once, in full. The everyday one comes first. The dedicated one, on a freed machine, follows it.

#### The everyday profile

The machine was in heavy use by another project. The settings were 4 environment threads, at most 60% of the free GPU memory, 5 timed repeats after a warm-up, medians with their range.

**State of the runs.** 46 measurements, no failed check, no failed and no refused episode. 45 of them are flagged `contended`, and none `thermal`. Other programs used 8% to 51% of the CPU while a measurement ran. A look at the processes with no benchmark running showed a web browser at more than 60% of the CPU, so the load was not ours. We repeated nothing: a loaded machine is what this profile describes, and the dedicated run is the clean comparison. By rule 9 of the protocol no architectural choice may rest on these runs alone.

**Simulation and interface, one core.** The native program, three kinds of game.

| Kind of game | Engine alone, ticks/s | Environment, ticks/s | Observe and mask / engine (B2) | Whole interface / engine |
|---|---|---|---|---|
| Agents at both seats | 455,000 | 363,000 | 0.145 (0.136 to 0.147) | 0.24 (0.14 to 0.27) |
| Last-hitter at seat 1 | 467,000 | 356,000 | 0.144 (0.140 to 0.148) | 0.30 (0.28 to 0.39) |
| `Pusher` at seat 1 | 474,000 | 383,000 | 0.139 (0.138 to 0.142) | 0.24 (0.22 to 0.27) |

Criterion B2 passes in every repeat, by a factor of about seven. At a decision on every tick a view is built four times as often, so the ratio should be about 0.58 there. That is inferred.

**The batch and its threads.** Simulation ticks per second through `VecEnv`, whole ten-minute episodes, and the speed-up against one thread.

| Games | 1 thread | 2 threads | 4 threads | Speed-up at 4 |
|---|---|---|---|---|
| 64 | 250,000 | 384,000 | 707,000 | 2.8 |
| 256 | 231,000 | 402,000 | 848,000 | 3.7 |
| 1,024 | 234,000 | 393,000 | 646,000 | 2.8 |

Repeats spread by up to 44% of their median here, so the differences between batch sizes are not resolved.

**The networks alone.** One batched decision on the GPU takes about 2.2 to 2.4 ms however few rows it has, and about 0.5 to 1.4 µs more per row, from a line through the fastest repeats at each size. At 2,048 rows that is 360,000 to 430,000 agent transitions per second. **At 256 rows the CPU is faster for widths 64 and 128:** 1.5 and 2.1 ms against 3.2 and 3.8 ms. The evaluations of the pilots have 32 to 112 games.

**Training, end to end.** Width 128 unless stated, rollout 128. The last column is the share of the wall time.

| Setting | Games | Agent transitions/s | Environment / inference / update |
|---|---|---|---|
| Self-play, a quarter against controllers | 256 | 74,400 (73,500 to 77,000) | 21 / 55 / 25% |
| The same | 512 | 77,900 (65,000 to 83,700) | 25 / 52 / 26% |
| The same | 1,024 | 94,300 (67,400 to 118,200) | 36 / 45 / 19% |
| The same, width 64 | 1,024 | 112,800 (105,200 to 120,300) | 38 / 41 / 20% |
| The same, width 256 | 1,024 | 107,600 (95,300 to 117,300) | 33 / 34 / 32% |
| Ten minutes without a pause, width 64 | 1,024 | 105,600, blocks spread by 27% | 38 / 41 / 22% |
| Pilot P1a: 5 s episodes from its book | 256 | 15,000 (11,500 to 16,900) | 5 / 32 / 62% |
| The same | 1,024 | 40,100 (39,600 to 40,100) | 11 / 27 / 62% |
| Pilot P1b: 40 s episodes from its book | 256 | 31,200 (29,500 to 33,500) | 16 / 48 / 35% |
| The same | 1,024 | 70,500 (67,000 to 71,800) | 35 / 35 / 30% |
| Pilot P1c: ten minutes from 0:00, alone | 256 | 26,500 (24,100 to 28,400) | 18 / 56 / 27% |
| The same | 1,024 | 58,800 (57,200 to 65,600) | 34 / 44 / 22% |

**What limits it.** No single resource is full. The three parts run one after another, so the GPU waits while the games step and the CPU waits while the networks run. The GPU was busy 30% to 62% of the time, and the benchmark itself used 9% to 17% of the CPU, about one to two logical cores. Inference takes the largest share in self-play, and at 256 games it is mostly the fixed cost of a batched call. More games spread that cost, which is why 1,024 games are fastest. Doubling the speed of any one part would shorten a self-play iteration at 1,024 games by at most a quarter.

**Short episodes slow the update.** The update cuts the recurrent sequence at every step in which some game ends. `v2/bench/update_cuts.py` times the update alone, cases in alternation: with 1,024 rows it took 0.30 s with no cut, 0.40 s with one every 5 steps and 0.88 s with one at every step. An episode of P1a lasts about 38 environment steps and the first episodes are staggered over 64 points, so some game of the batch ends at almost every step. We infer that this is why P1a trains slowest. Its run lasts minutes, so we did not change the trainer.

**Memory and heat.** GPU memory peaked at 1.96 GB, at 1,024 games and width 256. The process held 1.7 GB. The machine as a whole had as little as 3.2 GB free. The GPU reached at most 62 °C, and the CPU clock never fell below its nominal one. Speed fell by 13% from the first block of the soak to the last, while other programs used 48% of the CPU. We cannot tell heat from contention in that figure, but the temperature gives no sign of heat.

**What a stretch of training holds,** in millions of agent transitions at the medians, width 128 and 1,024 games. Evaluations are not counted.

| Setting | 5 min | 15 min | 30 min | 60 min | 120 min |
|---|---|---|---|---|---|
| Self-play | 28 | 85 | 170 | 340 | 679 |
| P1a | 12 | 36 | 72 | 144 | 289 |
| P1b | 21 | 63 | 127 | 254 | 508 |
| P1c | 18 | 53 | 106 | 212 | 423 |

#### The dedicated profile

It ran once the same day, from 11:53 to 12:31, on commit `6413aca4`, after the owner freed the machine: 6 environment threads and no cap on GPU memory. 49 measurements, no failed check, none `thermal`.

**Nearly every measurement is flagged, and mostly by one reading.** The GPU reported 11% to 40% utilization before a run, above the limit of 10%. During the runs that use only the CPU it reported about 27% while it drew 20 W. We infer that this is the desktop on an idle card at a low clock, because utilization is a share of time and not of the card's capacity. Other programs used 0% to 16% of the CPU, against 8% to 51% in the everyday run. We did not change the flag after seeing the data. We repeated nothing, because no recommendation depends on a difference inside the spread.

| Quantity | Everyday, 4 threads, busy machine | Dedicated, 6 threads |
|---|---|---|
| Engine alone, one core, ticks/s | 455,000 to 474,000 | 425,000 to 451,000 |
| Environment, one core, native, ticks/s | 356,000 to 383,000 | 333,000 to 364,000 |
| Observe and mask / engine (B2) | 0.139 to 0.145 | 0.147 to 0.149, at most 0.151 in any repeat |
| `VecEnv` at 1,024 games, 1 / 2 / 4 / 6 threads, ticks/s | 234,000 / 393,000 / 646,000 / not run | 253,000 / 484,000 / 890,000 / 1,093,000 |
| Best speed-up | 3.7 at 4 threads | 4.3 to 5.1 at 6 threads |
| Self-play training, 1,024 games, width 64 | 112,800 | 172,600 (167,000 to 175,600) |
| The same, width 128 | 94,300 | 133,200 (131,800 to 134,500) |
| The same, width 256 | 107,600 | 134,400 (132,800 to 135,500) |
| Self-play training, width 128, 256 / 512 games | 74,400 / 77,900 | 73,900 / 110,600 |
| Pilot P1a, 256 / 1,024 games | 15,000 / 40,100 | 17,700 / 43,800 |
| Pilot P1b, 256 / 1,024 games | 31,200 / 70,500 | 35,800 / 75,800 |
| Pilot P1c, 256 / 1,024 games | 26,500 / 58,800 | 39,100 / 96,600 |
| Ten minutes without a pause, width 64, 1,024 games | 105,600, blocks spread by 27% | 171,500, blocks spread by 3% |
| Highest GPU temperature | 62 °C | 55 °C |

Training rows are agent transitions per second. The profiles differ in threads as well as in load, so the gap between the columns has two causes that we did not separate. The one-core rows are 3% to 7% slower in the dedicated run, which we did not explain.

**Criterion B1 passes.** It asks for 30,000 agent transitions per second in this profile, and self-play at 1,024 games and width 128 reaches 133,200, over four times the line. P1a at 256 games is below that figure, by choice of batch and of episode length, and it needs only 3 million transitions.

**What a stretch of training holds, dedicated,** in millions of agent transitions, width 128 and 1,024 games unless stated, evaluations not counted.

| Setting | 5 min | 15 min | 30 min | 60 min | 120 min |
|---|---|---|---|---|---|
| Self-play | 40 | 120 | 240 | 479 | 959 |
| P1a, 256 games | 5 | 16 | 32 | 64 | 128 |
| P1b | 23 | 68 | 136 | 273 | 545 |
| P1c | 29 | 87 | 174 | 348 | 696 |

**What limits it.** The picture is the everyday one. At 1,024 games and width 128 inference takes 51% of the time, the environment 28% and the update 20%. The GPU was busy 43% of the time, and the benchmark used about a fifth of the CPU.

**The cost of a GRU step on the GPU does not follow its width.** Both profiles showed a decision for 2,048 rows taking about 5.7 ms at width 128, and less at width 256. `v2/bench/width_check.py` lets the widths take turns, which rules out a change of the machine between them. One GRU step for 1,024 rows took 0.34 ms at width 64, 1.33 ms at 128, 3.91 ms at 192 and 0.20 ms at 256. The effect is real on this machine. Its cause is a guess: the library may pick another GPU routine at some sizes. So a speed measured at one width predicts nothing about the next one, and width 256 trains as fast as width 128 at 1,024 games although its update is slower.

#### Reading of both profiles

- **Computationally, F0 is feasible.** Criteria B1 and B2 pass, and every setting at 1,024 games trained above 30,000 agent transitions per second even on a machine in heavy use. Feasible here means affordable to run. Whether an agent learns the lane is not measured.
- **Batch.** 1,024 games for P1b, P1c and self-play. In the pilots' settings it gave 2.1 to 2.7 times the speed of 256 games, in both profiles. Rule 9 of the protocol also asks for alternation and an unflagged occasion, which this comparison does not have, so the choice stays a default that later data may change.
- **Width.** In the dedicated run width 64 trains 1.3 times as fast as 128, and 128 and 256 are equal. The everyday run could not separate them. Speed does not decide between them, because every pilot fits its ceiling at 128. Which width learns best is not measured. We keep 128, the width of the smoke runs.
- **CPU for small evaluations.** At 256 rows the CPU decides faster than the GPU at width 64 in both profiles. At width 128 it is faster in the everyday run and level in the dedicated one.
- **Two hours of self-play hold 7 × 10⁸ to 1 × 10⁹ agent transitions,** a third to a half of the 2 × 10⁹ samples that Honor of Kings Arena reports for its scripted opponent in a larger game.

**Records.** `artifacts/v2/f0/b1_benchmark/` holds the seven results files of each profile, and `everyday_tables.md` and `overnight_tables.md`, which `v2/bench/tables.py` renders from them. `overnight` is the program's name for the dedicated profile. `update_cuts.txt`, `width_check.txt` and `p1c_baselines.txt` there are the output of the three side checks. The everyday parts ran on commit `8fd704ab`, and `v2/bench/run_profile.sh` repeats them for either profile. The decision trail is `artifacts/v2/f0/b1_decision_log.tsv`. One earlier attempt stopped after two results because the results file was locked (D-122). It is not used.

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

**A limit found on 2026-12-28 (D-127).** The bootstrap is sound only where the critic is corrected by play beyond views like those at the cut. Pilot P1a has episodes of 5 s and a half-life of 60 s, and nothing after its cut is ever played. Its critic's value at the cut grew until the policy stopped taking gold. A task that is over at its time limit now says so with `--time-limit-is-terminal` (D-128). Pilot P1b, with episodes of 40 s, kept the bootstrap and passed.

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
| 2026-12-15 | The owner approved H2 provisionally. S2 closed out: D-73 and D-74 added for the three open findings of audit A1, O-35 to O-44 added from the targeting review. Stage S3 built: D-75 to D-88 added, O-3 answered provisionally, O-45 to O-52 added, H-2 given its result. |
| 2026-12-15 | The independent audit of S3 ran. D-89 answers it. D-75, D-78, D-80, D-81, D-82 and D-86 corrected where they misstated the code or the results. O-53 to O-55 added. |
| 2026-12-27 | The owner changed the direction to progressive fidelity with learning at every stage: D-90 added as agreed, D-35 superseded. S3 closed out and F0 Checkpoint A built: D-91 to D-101, P-10 to P-13, O-56 to O-63 and H-8 to H-10 added, H-2 annotated. |
| 2026-12-28 | The owner set the research priority: D-102 added as agreed. F0 Checkpoint A.1 built: D-103 to D-107, D-110 to D-118, O-64 to O-67, O-70 to O-72 and H-11 to H-14 added. O-63 answered by D-115. The six questions of D-91 replaced by D-103. H-8 withdrawn, H-9 and H-10 replaced. O-14, O-28, P-11 and P-13 annotated. Smoke measurements recorded. |
| 2026-12-28 | After the independent review of Checkpoint A.1: D-119 and O-73 added. The start books of P1a (two minions) and P1b rebuilt, the P1a smoke run repeated, and the baselines of P1b measured over 12 seeds. |
| 2026-12-28 | The owner approved A.1 for progression, set the rules of minimum necessary compute and authorized B1: D-120 added as agreed, D-121 to D-124 added, D-105 and D-107 annotated, O-64 revised. Both profiles of benchmark P0 measured, and criteria B1 and B2 passed. |
| 2026-12-28 | The owner approved B1 and authorized the pilots of B2: D-125 added as agreed, D-126 and D-127 added, O-70 and O-73 answered, O-74 added, a limit recorded at D-22. P1a missed, and P1b and P1c did not run. |
| 2026-12-28 | The owner approved O-74: D-128 added as agreed. P1a and P1b passed, and P1c was met without training: D-129 and D-130 added, O-75 opened. |
| 2026-12-28 | The owner authorized Checkpoint C and answered the mechanical questions before training: D-131 added as agreed, with mechanics version 4 and new golden digests. D-132 added. O-56, O-58, O-71 and O-75 answered, O-51 and O-53 annotated. |
| 2026-12-28 | The first self-play run learned no farming and was paused. The owner chose a start from the P1b agent: D-133 added as agreed, D-130 replaced in part. |
| 2026-12-28 | The second self-play run met C1. Results of H-11, H-13 and H-14 added for one seed, D-134 added, O-76 opened. |
| 2026-12-28 | The owner accepted Checkpoint C and authorized Checkpoint D: D-135 added before any value was computed. After the results: D-136, D-137 and O-77 added, O-76 answered, O-59 and O-66 annotated. |
| 2026-12-28 | The owner accepted Checkpoint D and F0 and authorized F1 and F1.5. D-138 to D-140 added, O-59 and O-77 answered. |
| 2026-12-28 | F1 finished: D-141 added. |
| 2026-12-28 | F1.5 begun: D-142 and D-143 added, mechanics version 6 with new golden digests. |
| 2026-12-28 | F1.5 finished without training: D-144 and D-145 added, O-78 opened. |
| 2026-12-29 | The owner accepted F1 and F1.5 and asked for the full map: D-146 added as agreed, O-78 answered. The full map built, measured and played by scripts: D-147 to D-156 and O-79 to O-85 added. The lane's digests are unchanged. |
| 2026-12-29 | Two independent reviews of the full map, one of the engine and one of the claims. D-157 added, the full map's digests pinned anew, and D-147, D-153 and D-155 corrected in what they say. |
| 2026-12-29 | The owner accepted the full map and asked for MC1 and MC2: D-158 added as agreed, O-80, O-82, O-84 and O-86 answered or narrowed. Mechanics version 3 of the full map: D-159 to D-165 added, its digests pinned anew. O-87 opened. |
| 2026-12-29 | MC1 and MC2 run with 119.9 of 120 minutes, all three pass lines missed: D-166 to D-171 added, O-88 to O-90 opened. |
| 2026-12-29 | The report of MC1 and MC2 reviewed against its records and corrected: D-172 added. The macro values, the scripted games and the reward studies played again under mechanics version 3. |
