# V2 roadmap

Status: in progress, 2026-12-15. The owner reviewed the specification and the S0 spikes, agreed with the direction, and chose C++20 for the engine (decision D-40). The S0 feasibility gates passed. Stages S1 and S2 are committed. The owner accepted review H1 for progression and approved review H2 provisionally on 2026-12-15, with the comparison against real play still to be done. Stage S3 is built on the branch `v2/s3`, uncommitted, and has passed its acceptance checks on the reference machine. It waits for the owner's review H3.

This page orders the work. [design.md](design.md) says what is built and why. [decisions.md](decisions.md) holds the decisions this page refers to by id. [handoff.md](handoff.md) says where the work stands today.

Stages named S build the simulator. Stages named R are reinforcement learning. Stages named X are extensions. (V1 used M1 to M6, so V2 avoids the letter M.)

## Status

| Stage | Name | Status |
|---|---|---|
| S0 | Foundations and feasibility gates | Engineering done. All three gates passed on 2026-12-12. On 2026-12-14 the owner agreed D-35 and D-41 to D-46 and answered O-20 and O-21, the continuous integration workflows were written, and S1 delivered the `lanesim` package and the viewer app. Left, all with the owner: the dossier review H0 (D-14 is kept provisionally, unverified), the first push that runs continuous integration, and the `v1-final` tag. |
| S1 | Walking skeleton | Built 2026-12-14 and committed to `main`. The owner accepted review H1 for progression. Continuous integration has run twice and failed twice (the Windows Clang step, then a GCC-only error in two tests). Both are fixed and neither fix has run there yet. Not yet done: the tag. See [walkthroughs/s1.md](walkthroughs/s1.md). |
| S2 | Waves and towers | Built 2026-12-14 and committed to `main`. The owner approved review H2 provisionally on 2026-12-15 after looking at the viewer. Closed out the same day on the branch `v2/s3`: the GCC errors, the three open findings of audit A1 (D-73, D-74), and a review of minion targeting ([targeting_review.md](targeting_review.md)). Not yet done, all with the owner: the comparison with real play (no value has been measured in the reference game, and the validation targets are not supplied), a green continuous integration run, the tag. See [walkthroughs/s2.md](walkthroughs/s2.md) and [wave_results.md](wave_results.md). |
| S3 | Champion basics and farming | Built 2026-12-15 on the branch `v2/s3`, uncommitted. `v2/tools/accept_s3.sh` passes on Windows and in a Linux container. An independent audit ran and is answered (D-89). Four parts of the scope are moved to later stages (D-87). Not yet done: the owner's review H3, the owner's decision on the audit's open item (O-53), a continuous integration run, the merge and the tag. See [walkthroughs/s3.md](walkthroughs/s3.md) and [lane_results.md](lane_results.md). |
| S4 | Abilities | not started |
| S5 | Economy, full lane, and what the game rewards | not started |
| R0 | Learning interface | not started |
| R1 | Trainer and feasibility gate | not started |
| R2 | Full-lane pilots and pre-registration | not started |
| R3 | Baseline campaign and emergence analysis | not started |
| R4 | Robustness and architecture experiments | not started |
| X1 | Jungle and vision | not started |
| X2 | Human vs Agent in the browser | not started |
| X3 | Human vs Human | not started |

## Dependencies

```mermaid
flowchart TD
    S0["S0 Foundations<br/>and feasibility gates"]
    S1["S1 Walking skeleton"]
    S2["S2 Waves and towers"]
    S3["S3 Champion basics<br/>and farming"]
    S4["S4 Abilities"]
    S5["S5 Economy and full lane<br/>ruleset frozen here"]
    R0["R0 Learning interface"]
    R1["R1 Trainer on single-agent tasks<br/>feasibility gate"]
    R2["R2 Pilots and<br/>pre-registration"]
    R3["R3 Baseline campaign"]
    R4["R4 Robustness and<br/>architectures"]
    X1["X1 Jungle and vision"]
    X2["X2 Human vs Agent"]
    X3["X3 Human vs Human"]

    S0 --> S1 --> S2 --> S3 --> S4 --> S5
    S3 --> R0
    R0 --> R1
    S5 --> R2
    R1 --> R2 --> R3 --> R4
    R3 --> X1
    R3 --> X2
    X2 --> X3

    G0{{"Gates: GPU training speed,<br/>engine speed, native and browser replay"}}
    G1{{"Gate: small tasks solved,<br/>measured training speed"}}
    A1(["Audit"])
    A2(["Audit"])
    A3(["Audit"])
    A4(["Audit"])
    S0 -.- G0
    R1 -.- G1
    S2 -.- A1
    S5 -.- A2
    R1 -.- A3
    R3 -.- A4
```

R0 and R1 depend on S3, not on S5. The learning interface and the trainer can be built on a lane with basic attacks only, while S4 and S5 proceed. R1 trains on single-agent tasks only. No self-play on the lane runs before the ruleset freeze at S5 (decision D-35, agreed by the owner on 2026-12-14).

## Rules for every stage

- A stage ends with all its acceptance criteria met, the owner's review done, a walkthrough written (see [workflow.md](workflow.md)), and a tag.
- Each stage starts by writing its tests and its acceptance script. The script is what a reviewer reruns.
- A stage that changes a ruleset value or a mechanic records the change in decisions.md under the classification of design.md §3.
- Performance is measured at every stage on the same benchmark scene, and the numbers go in the walkthrough with their run count, their spread and what limits them.
- The native-against-browser digest comparison runs in continuous integration from S1 on.
- Scripted controllers grow with the simulator. Each stage from S3 on adds what its mechanics need, and each controller has a measured quality.

## S0: foundations and feasibility gates

**Objective.** Settle the facts the rest of the plan assumes: this GPU can train a recurrent policy fast enough, a compiled engine keeps clear of that limit, replays agree between the native and browser builds, and the reference values are good enough to start.

**Scope.** The development environment, four throwaway spikes, the mechanics dossier, continuous integration. No game rules beyond what a spike needs.

**Exclusions.** No real minion AI, no champion, no viewer beyond dots on a canvas.

**Dependencies.** None. The owner's answers to D-13, D-14 and D-15 help but do not block the spikes.

**Deliverables.**

1. The environment, written into handoff.md as it is set up:
   - The Visual Studio build tools (Microsoft compiler, CMake, Ninja), a pinned Clang, a pinned Emscripten SDK.
   - A separate virtual environment for V2 with a CUDA build of PyTorch and pybind11.
   - The build directories set outside the OneDrive-synced tree. `git config core.longpaths true`.
   - For the first round of spikes only: rustup with a pinned toolchain and maturin. The Rust toy stays under `v2/spikes/rust` as the comparison baseline.
   - `.gitattributes` that pins line endings and marks binary fixtures. `.gitignore` entries for build output, compiled extensions and `v2/viewer/node_modules`.
2. The `v2/` workspace: the CMake project with its presets, a Python build that runs it (scikit-build-core, D-42), a `lanesim` package that imports, a Vite app that loads the WebAssembly module.
3. **GPU spike.** PPO with a GRU policy and a separate value network on synthetic observations of the planned shape and batch size, on the RTX 3060. It reports samples per second for inference and for the update, and what limits each.
4. **Engine spike.** A toy scene of 60 entities that move, pick the nearest enemy within a range, separate when they overlap, and exchange projectiles, stepped at fixed capacity with no allocation. It uses every class of arithmetic the engine will use: division, square root, normalization, comparisons, the fractional timers.
5. **Determinism spike.** The toy scene run for 30,000 ticks natively and in the browser build, with a state digest every 100 ticks. The lint that bans non-reproducible float functions is in place.
6. **Batching spike.** N copies of the toy scene stepped from Python on engine-owned threads, with observations written into shared arrays and the final observation of a finished game returned separately.
7. The mechanics dossier: every "wiki" value in [reference_mechanics.md](reference_mechanics.md) checked by eye, unknowns sourced, lane distances measured, and a list of the low-level measurements the owner will take in practice mode.
8. Continuous integration: the C++ tests on two compilers, the same tests under AddressSanitizer and UndefinedBehaviorSanitizer, the threaded tests under ThreadSanitizer on Linux, the lint, the browser-build test run under Node, the V2 Python tests, and the V1 suite. V1 tests that pin trained weights are marked as bound to the reference machine.
9. **The C++ repeat of the spikes** (added 2026-12-12, done). The engine, determinism and batching spikes ported to C++20 in `v2/spikes/cpp`, measured against the Rust toy in alternating runs, with sanitizer runs and a walkthrough for the owner ([walkthroughs/s0_cpp.md](walkthroughs/s0_cpp.md)).
10. The tag `v1-final` on the last V1 commit, when the owner says the V1 tree is committed.

**Validation.** Each benchmark follows a fixed procedure: release build, warm-up, at least five runs, median and spread reported, and a profile that names what limits the number.

**Acceptance criteria.**

- Gate G0a (GPU): the spike reaches at least 30,000 samples per second end to end. Between 10,000 and 30,000 the plan continues with the budget in design.md §4.1 scaled down and recorded. Below 10,000 the owner and the agent revisit the network size and the research staging before S1.
- Gate G0b (engine): at least 100,000 ticks per second on one core for the toy scene (hypothesis H-3). The real engine will be several times slower than the toy, and it needs 40,000 to stay clear of the GPU limit. Below 40,000 on the toy, decision D-15 reopens.
- Gate G0c (replay): native and browser digests agree at every checkpoint (O-16). If they do not, the fallback of design.md §5.5 is chosen and recorded.
- The batching spike steps at least 256 games from Python with no per-step Python loop over games.
- The owner has reviewed the dossier, decided D-14, and answered O-17.

**Performance.** G0a is the real compute gate. The engine gates are ceiling checks.

**Human review H0.** The owner reads the dossier and corrects it from experience, decides the patch pin and the excluded systems, says which strategies a 1v1 mid lane without a jungle really shows, and reads the C++ spike with its walkthrough as a first exposure to the engine's layout. The walkthrough has exercises.

**Risks and open decisions.** D-13, D-14, D-35, D-41 to D-45, O-13, O-17, O-20, O-21. The main risk is spending too long on spikes. Each spike is throwaway code with a budget of one session.

## S1: walking skeleton

**Objective.** A thin slice through every layer: the engine advances a lane where minions spawn and walk, Python can step it, the browser can show it, and a replay reproduces it in both.

**Scope.**

- The state layout of design.md §5.3 and the tick pipeline of §5.4, with empty phases where rules are missing.
- Ruleset loading from TOML with provenance fields, the canonical hash, the mechanics version.
- Lane geometry. Minion spawning on the reference schedule, with fractional timers. Marching.
- Snapshot, restore with validation, state digest.
- The replay format: versioned, with the ruleset embedded. Record and playback.
- Python bindings for one game. WebAssembly bindings for one game.
- Viewer v0: draws the lane and the minions, with pause, single step, speed control, and interpolation between ticks for drawing.

**Exclusions.** Combat, towers, champions, gold.

**Dependencies.** S0.

**Deliverables.** The engine libraries under `v2/engine` with their CMake project, the `lanesim` package with `reset`, `step`, `snapshot`, `restore` and `digest`, the viewer app, and the first tests.

**Validation.**

- Determinism: two runs give equal digests at every tick. A restore at tick n continues to the same digests.
- Replay: a recorded game plays back to the same digests in Python and in the browser, and a session recorded in the browser replays in Python.
- Symmetry: the mirrored state of side A equals the state of side B at every tick, bit for bit.
- Timing: the first waves reach x = 0 at the time the dossier gives.
- Property test: random capacities and spawn schedules never crash, and exceeding capacity is reported.
- Layout: compile-time size and padding assertions pass on both targets.
- Safety: the whole C++ test suite passes under AddressSanitizer and UndefinedBehaviorSanitizer, natively and as WebAssembly, and the canary test shows the sanitizers catch deliberate errors. The lint reports no banned float function.

**Acceptance criteria.** All tests above pass in continuous integration. The viewer shows two waves meeting at the midpoint. A replay made in Python loads in the viewer.

**Performance.** Record ticks per second for a lane with marching minions as the baseline for later stages.

**Human review H1.** The owner runs the viewer, steps through ticks, and reads the state layout. The walkthrough explains the layout and the tick pipeline.

**Risks.** The state layout is the decision that is most expensive to change later. The walkthrough for this stage must explain it fully, and the owner should challenge it here.

**Result (2026-12-14).** Built as specified, with these differences, each recorded in decisions.md.

- The state names its entities by a serial that is never reused, in place of a generation counter per slot (D-47), and each team fills its own slots (D-48).
- With no champions, the one command is a sandbox tool that places a minion (D-52). Replays record it.
- A minion that walks the whole lane is removed at the far end, as a placeholder until S2 (D-53).
- The property test varies wave sizes and spawn schedules against the fixed capacity of 48 minions per team. The capacity itself is a compile-time constant and is not varied.
- "All tests pass in continuous integration" is not met yet. The workflows are written and have not run, because nothing has been pushed. The same checks pass when run by hand, on Windows and in a Linux container.
- The viewer shows two waves meeting at the midpoint, and loads replays made in Python.
- The timing check passes, but it is circular: the spawn distance is an assumed value chosen so that the first waves meet 24 s after spawning, and the 24 s is a recollection. The check becomes evidence only when the lane is measured.
- "A session recorded in the browser replays in Python" was shown with the browser module driven under Node.

The validation table and the measured speed are in [walkthroughs/s1.md](walkthroughs/s1.md) §10.

## S2: waves and towers

**Objective.** Minion waves that fight, die and push by the reference rules, with towers, and no champions. This stage tests hypotheses H-1a to H-1c.

**Scope.**

- Three minion types with stats, upgrades over time, and the siege cadence.
- Target selection by the reference priority list, the acquisition range, re-evaluation.
- Basic attacks with windup, melee hits and ranged projectiles. Damage, mitigation, the minion-on-minion bonus, the last-hit grace, death.
- Soft separation between minions (O-4).
- Towers: targeting priority, fixed-share damage to minions, HP. The inner tower as an indestructible backstop.
- Viewer v1: entity inspection, overlays for ranges and target lines, a wave-position plot over time, a tool that removes or damages chosen minions by hand.

**Exclusions.** Champions, gold, experience, plates, the pushing advantage.

**Dependencies.** S1.

**Deliverables.**

1. The combat, targeting and tower modules, and viewer v1.
2. **The wave model note.** A short worked model of surplus, fight position, arrival offset and the tower, with numeric predictions for H-1a to H-1c. It is written before the scenarios run.
3. **The calibration list and the validation list,** written before any value is tuned (design rule 5).
   - Calibration targets are low-level: shots to kill, time for waves to meet, attack timings and missile speeds measured in the reference game's practice mode.
   - Validation targets are wave-level: how large a wave can be held near a tower, how long a stack takes to crash, where the fight restarts after a crash. The owner supplies these from experience.
4. **The wave validation book.** Scripted scenarios, each with its expectation written first.
5. **The sensitivity sweep.** The validation book run across a range of each undocumented value (re-evaluation interval, separation strength, windups, missile speeds), with a table of which outcomes change.

**Validation.**

- Every calibration target is met.
- Symmetric waves stay near the midpoint for many waves (H-1a).
- The wave-position plot after a one-time surplus is compared with the model note's prediction (H-1b, H-1c).
- Each validation target is reported as met or missed. A miss gets an investigation with a written conclusion. It never gets a tuned value.
- Invariants and conservation checks from design.md §15.3 run in every scenario.

**Acceptance criteria.**

- Every calibration target passes.
- Every validation target has a recorded result.
- Each changed value has a classification in decisions.md, and none was set from a validation target.
- The sweep table exists, and the walkthrough says which wave outcomes depend on a guessed value.
- The independent audit has run, and its findings are answered.

**Performance.** Measure the benchmark scene at realistic entity counts (about 40 minions, 20 projectiles). Target: above 40,000 ticks per second per core, with the measured number recorded.

**Human review H2.** This is the most important review of the simulator. The owner watches waves for an extended session, uses the hand tool to thin waves and see what follows, takes the practice-mode measurements, and states what looks wrong.

**Audit A1.** An independent agent checks the wave mechanics against the dossier and looks for values tuned toward outcomes.

**Risks.** The reference does not document the re-evaluation interval or spreading. If the validation targets cannot be met by any value in the plausible range, that is a finding to record, and possibly a missing mechanic to look for in the reference. It is not a reason to add a rule.

**Result (2026-12-14).** Built as specified, with these differences, each recorded in decisions.md (D-59 to D-72).

- The reference values came mostly from the game's own data files, which the roadmap did not foresee. Several dossier values were wrong.
- The model note is [wave_model.md](wave_model.md), with the calibration and validation lists in its §4 and §5. Its predictions were written before the engine ran a scenario. The book, the results and the sweep are in [wave_results.md](wave_results.md).
- "Every calibration target is met" holds in this sense: each has a test that computes the expected number from the ruleset. No target has been measured in the reference game yet. That is for the owner in practice mode.
- "Every validation target has a recorded result" is not met. The owner has not yet supplied the validation targets. The page lists the questions and what the engine does.
- No value was set from a wave outcome, which the audit confirmed. Five of seventeen predictions were missed and stand as missed.
- Viewer v1 has everything the scope lists, and a scenario library on top, which the owner asked for.
- The benchmark scene has 43 minions and 15 projectiles and steps at about 177,000 ticks per second on one core, measured on a machine in use.
- The audit A1 ran. Its report is `artifacts/v2/s2/audit_a1_2026-12-14.md`. It found no critical defect and no tuned value, and it corrected how the wave study was reported. The walkthrough lists each finding with its answer. Three are open.
- The Linux checks and continuous integration did not run on S2.

**Closed out (2026-12-15).** The owner approved H2 provisionally after looking at the viewer, so that S3 could start. What that approval does not cover is recorded here so that it is not lost: nothing in the ruleset has been measured in the reference game, the owner's wave-level validation targets have not been supplied, and the practice-mode checks of handoff.md are open.

- Continuous integration failed on the S2 commit because GCC rejects an int added to a size_t in two tests. Both are fixed. The three GCC presets, ThreadSanitizer and the Python module under AddressSanitizer pass in a `gcc:14` container. The fix has not run in continuous integration.
- The three open findings of audit A1 are closed: tests for the two rules that survived mutation, the wave book inside the acceptance script in a mode that writes nothing, and a decision entry for the small constants in code (D-73, D-74).
- [targeting_review.md](targeting_review.md) compares the engine's target selection with what is documented about the reference, including a 2016 developer post the first collection did not have. It changes no rule. It adds ten open questions (O-35 to O-44) and a measurement for each. The main one: no source says which enemy the three casters of a later wave shoot, and the wave results rest on focused fire.

## S3: champion basics and farming

**Objective.** A champion that moves, attacks and farms under human or scripted control, with gold, experience, death and recall. The first playable lane.

**Scope.**

- The command model of design.md §9.2: move, attack, stop, continue, recall, with persistence and the single buffer.
- Champion basic attacks with windup, cancel, projectile, and the attack timer as a separate field.
- Gold for the killing hit, with the credit rule of design.md §5.4. Experience by range. Levels and base stat growth.
- Minions and towers targeting champions: the call for help with its exact triggers, the tower switch rule, the tower damage ramp.
- Death, respawn timers, the fountain and its defence, regeneration, homeguard, recall with interruption, walking back.
- Decision on champion-minion collision (O-3).
- Visibility and the observation delay buffer in `engine/obs`, compiled for the browser, so the viewer can show a human what an agent sees.
- `engine/bots`: a last-hitter, a pusher, a passive player that stays at its tower, a player that stands still. A search-based last-hit oracle for measuring them.
- Viewer v2: human control with mouse and keyboard, the heads-up display (HP, gold, experience, creep score), a scripted opponent, an option that applies the agents' decision interval and observation delay to the human.

**Exclusions.** Abilities, mana, items, plates.

**Dependencies.** S2.

**Validation.**

- Reference scenarios: the level-1 last-hit window on each minion type, kill credit on a shared tick (O-18), the tower shots a champion can take at level 1, respawn and recall times.
- A test that no command sequence attacks faster than attack speed.
- The scripted last-hitter's creep score, as a fraction of the oracle's, is a regression value.
- Hypothesis H-2, with its 90 s threshold.
- Symmetry and determinism with two scripted champions.

**Acceptance criteria.** The tests above pass. The owner has played ten minutes against a scripted opponent, and every mechanic the owner found unlike the reference in a way that matters to laning has a recorded decision.

**Performance.** The benchmark scene now includes two scripted champions and observation building.

**Human review H3.** The owner plays. Things to judge by feel: last-hit timing, attack cancelling, how minions respond to being attacked near them, tower aggro. The owner also checks the kill-credit rule against the reference in practice mode.

**Risks.** Feel is subjective. The review produces a written list, and each item ends as a correction, a calibration, a simplification or "matches the reference".

**Result (2026-12-15).** Built with these differences from the scope above, each recorded in decisions.md (D-75 to D-89).

- Built: the four orders, champion basic attacks with windup, cancel and missile, kill credit and gold, experience and levels, minions and towers that target champions with the call for help, the tower switch and the damage ramp, death, respawn, the fountain, regeneration and recall, four scripted controllers in `engine/bots`, viewer v2 with manual control, a heads-up display and a scripted opponent, and thirteen scenarios with champions.
- Moved to later stages (D-87): the observation module with visibility and the delay buffer (R0), the single command buffer (S4a), homeguard (S5), the search-based last-hit oracle (R1). The viewer has its own "agent timing" option, which is an approximation and says so.
- Champions do not collide with minions (D-84), which answers O-3 provisionally.
- "The level-1 last-hit window on each minion type" has no scenario of its own. The attack timings it would rest on are pinned by tests. "Kill credit on a shared tick" has three tests and has not been checked against the reference (O-18). "The tower shots a champion can take at level 1" is three, by test. Respawn and recall times are tested.
- "No command sequence attacks faster than attack speed" is checked on random order streams, as a bound on each gap between two launches. Drift over many attacks is pinned separately for a champion that attacks without pause.
- The last-hitter's creep score is a regression value in the acceptance script. It is not a fraction of an oracle's, because the oracle is not built.
- Hypothesis H-2 is not supported: in the two scenarios that test it the fight entered the tower's reach after 14 s and 11 s.
- Symmetry and determinism with two scripted champions hold, by test, on every build. The native and browser builds replay each other's games with champions.
- An independent audit ran, on a different model from the builder. It found one defect in the engine that matters to the research question, of which one half is corrected (champions now move before minions, so a faster minion can hit a champion that walks away) and the other half waits for the owner (O-53: a caster's attack is cancelled when its target leaves the search range, so drawing casters costs a moving champion nothing). It also corrected how the results were reported. D-89 lists every answer and what was not done.
- The acceptance criterion "the owner has played ten minutes against a scripted opponent" is review H3 and is open. The scripted opponents are weak: neither attacking controller looks at its own HP.
- The benchmark scenes now include two scripted champions. They do not include observation building, which is not built. The numbers are in the walkthrough.

## S4: abilities

**Objective.** The four abilities, introduced one at a time in the order of design.md §9.4.

**Scope.** One substage per ability. Each substage adds the ability's rules, its ruleset values, its rendering, its scripted test scenarios, what the scripted controllers need to use it, and its human review.

| Substage | Ability | New engine concepts |
|---|---|---|
| S4a | Orb | Mana, cooldowns, ability ranks, delayed area damage, visible spell marks, persistent spell entities |
| S4b | Repel | Cones, knockback, stun, spell entities as projectiles |
| S4c | Grasp | A two-verb cast, carrying an entity, slow |
| S4d | Barrage | A unit-targeted multi-hit spell, level gating, the call for help from a targeted ability |

**Exclusions.** The passive (O-6), Grasp on minions (O-5), unless the owner decides otherwise.

**Dependencies.** S3.

**Validation.** For each ability: geometric hit tests at the boundaries of its area, timing tests on cast time and delay, a scripted combo that must connect on a stationary target and must miss a target that moves away in time, and invariants on mana and cooldowns.

**Acceptance criteria.** Each substage passes its scenarios and the owner's review before the next begins.

**Performance.** Spell entities and area tests add work per tick. Measure after each substage.

**Human review H4.** The owner plays with each ability as it lands and compares ranges, delays and the feel of the stun combo with the reference.

**Risks.** Ability details that the dossier marks unclear (the Grasp grab range, the Repel stun-line width).

## S5: economy, full lane, and what the game rewards

**Objective.** The complete game of design.md, playable from 0:00 to 20:00, and the first evidence about which strategies it supports. No learning on the lane yet. The ruleset is frozen at the end of this stage.

**Scope.**

- Items from the fixed list, bought at the fountain (O-7). Kill gold and kill experience. Plates, tower gold, outer-tower destruction.
- The minion pushing advantage and catch-up experience.
- Viewer v3: the scenario editor, replay scrubbing, branching from a replay.
- Scripted controllers that can play a whole lane with abilities, each with a measured strength.
- Counterfactual tooling on snapshots, and the plan search (design.md §15.1).
- Behaviour detectors, defined with the owner and validated on labelled clips (D-32).
- The L1 and L2 studies.

**Dependencies.** S4.

**Deliverables.**

1. The complete ruleset, version 1.0, hash-frozen.
2. The strategy feasibility book (level L1): for each studied strategy, a scenario and command script in which a controller or the owner performs it.
3. The economics report (level L2): for each strategy, paired counterfactual results per scripted opponent, undiscounted and under each planned training discount, and the plan-search result.
4. Detectors with precision and recall on labelled clips, and silence on the control policies.
5. The predictions for the first campaign, including the held-out behaviours.

**Validation.** Full-game invariants and conservation of gold. Symmetry over 20-minute games. A long run of random-policy games ends with no capacity failure.

**Acceptance criteria.**

- A 20-minute game between scripted controllers runs with no invariant failure.
- The L1 book covers freezing, slow pushing, crashing, bouncing, zoning, trading, and recall timing, each as "demonstrated" or "not possible, because ...".
- The L2 report gives a number with an interval for each demonstrated strategy.
- The independent audit has run.
- The owner declares ruleset 1.0 frozen.

**Human review H5.** The owner plays full lanes, records demonstrations and labels clips, reviews every detector definition, and reads the L2 report. This review decides whether the simulator is ready to train on.

**Audit A2.** A pre-training audit of the whole simulator, with the question "which results could this simulator hand to an agent?"

**Risks.** Scripted controllers for a full lane with four abilities are a large piece of work, and the L2 evidence is only as good as they are. That is why they are built up from S3, measured against an oracle, and backed by the plan search. L2 may also show that a strategy does not pay in V2. That is a result. The response is to compare with the reference and find the missing cause, under design rule 6.

## R0: learning interface

**Objective.** Observation encoding, actions and batched stepping, ready for a trainer.

**Scope.** The canonical observation and the flatten adapter. The action heads, masks and the decode to commands. Decision phases. Batched stepping across engine-owned threads with shared arrays, the final observation at a cut, per-game failure handling. The scripted controllers running through this interface. The agent snapshot for branching.

**Dependencies.** S3. The interface gains fields as S4 and S5 land. Each such change raises the observation and action schema version.

**Validation.**

- A test checks every observation field against the table in design.md §12.2, including events, own state and masks.
- A test proves the delay: an enemy action at tick e first appears at the decision the formula predicts, for every pair of phases.
- The aiming coverage calculation (O-10) produces its table.
- A scripted controller driven through the learning interface matches its direct-command version.
- The observation at a truncation is the cut state's, not the next game's.

**Acceptance criteria.** The above, plus a measured stepping rate with observations included.

**Performance.** Target: observation building costs less than the tick itself. Report agent decisions per second from Python with a random policy.

**Human review.** The owner reads the observation field list and the action table, and plays in the viewer with the agents' delay applied.

## R1: trainer and feasibility gate

**Objective.** A PPO trainer that solves the small tasks of design.md §14.4, and a measured answer to whether this hardware can train the lane.

**Scope.** The trainer in `lanesim` (recurrent policy, factored actions, sequence batches, GPU, per-game random streams for sampling). The ported V1 pieces. The health monitor. The small tasks with their searched optima. A check that the network exports to ONNX. No self-play on the lane.

**Dependencies.** R0.

**Acceptance criteria (gate G1).**

- On each small task, including the memory task, the trainer reaches at least 90% of the searched optimum on at least three of three seeds (H-4).
- Training speed is measured end to end on the real observation, with its limit named by a profile.
- A written feasibility estimate for the full lane, from the measured speed and the small-task learning curves, with a stated pass line: the estimated time to beat the scripted full-lane controllers is under two weeks of training.

If the gate fails, the options are recorded and the owner chooses: a smaller game, a longer decision interval, more compute, or a narrower research question.

**Human review.** The owner watches trained agents on the small tasks in the viewer and reads the feasibility estimate.

**Audit A3.** An independent check of the trainer against reference implementations of GAE and PPO on a standard task, and of the feasibility estimate.

## R2: full-lane pilots and pre-registration

**Objective.** Settle the remaining training choices by criteria fixed in advance, and freeze the plan for the baseline campaign.

**Scope.**

- The first self-play runs on the frozen lane.
- Short matched pilots on the decision interval (P-01), start variation (O-14), the critic's inputs (O-11), opponent sampling (O-12) and the equilibrium-seeking method (O-19).
- A measurement of trade frequency (O-2).
- The pre-registration: arms (including the two half-lives of P-03), seeds, budgets, endpoints, evaluation temperature, evaluation start distribution, the opponent panel, the predicted and held-out behaviours with their frozen detectors, equivalence margins, the analysis.

**Selection criteria for pilots.** Explained variance of the critic, learning speed on gold difference against the fixed opponent panel, and exploitability by short attackers. Detector output is not computed on pilot runs.

**Dependencies.** R1 and S5.

**Acceptance criteria.** Each pilot has a recorded outcome, including "inconclusive". The pre-registration is hashed, and the owner has approved it and the compute budget.

## R3: baseline campaign and emergence analysis

**Objective.** The first answer to the research question on V2.

**Scope.** The pre-registered campaign on several seeds. Detectors and counterfactuals on the trained agents (level L3). Attackers against the final agents. The argmax-versus-sampled gap. Cross-play against the snapshot pool. The report and the findings.

**Dependencies.** R2.

**Acceptance criteria.** Every pre-registered analysis is reported, whatever its result. Every claimed rediscovery has passed the investigation of design rule 7. The independent scientific audit (A4) has run before any claim enters `docs/findings.md`.

## R4: robustness and architecture experiments

**Objective.** Level L4, and the architecture questions the proposal lists.

**Scope.** Retraining under perturbed ruleset values, starting with the values the S2 sweep found influential. Held-out opponents. Entity attention, image encoders and recurrent variants compared on matched budgets, each as its own pre-registered study. Memory for image observations must be budgeted before that study: a 64 by 64 image per sample is about 20 times the flat observation.

**Dependencies.** R3.

## X1: jungle and vision

**Objective.** Ganks as simulated arrivals and wards as sight, per design.md §17.

**Dependencies.** R3. This stage changes the ruleset, so it starts a new ruleset version and a new baseline.

## X2: Human vs Agent in the browser

**Objective.** A visitor plays against a trained agent, with the policy running in the browser.

**Dependencies.** R3 for the agents. The viewer from S5. The ONNX export checked at R1.

## X3: Human vs Human

**Objective.** Two people play over a network.

**Dependencies.** X2. Deterministic replays make a lockstep design possible.

## Effort

We do not give calendar estimates. The stages differ too much in how many owner reviews they need. In agent work, S0 and S1 are each a few sessions, S2 to S5 are each several sessions plus review rounds, and R1 onward is bounded by compute time more than by coding.
