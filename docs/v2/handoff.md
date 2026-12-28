# V2 handoff

Rewrite this page at the end of every V2 session. Keep it under one screen. A fresh session reads this page first.

Last updated: 2026-12-28, at F0 Checkpoint A.1.

## Where we are

- **The research priority was set on 2026-12-28 (D-102).** Macro decision evaluation and counterfactual post-game analysis come first. Mechanical fidelity is kept only while its cost is proportionate, and scripted execution, hierarchical policies and abstractions stay open. [research_framework.md](research_framework.md) holds the persistent questions PQ-1 to PQ-7, the longitudinal matrix and the criteria to continue, simplify or abandon a fidelity level.
- **S0 to S3 are committed on `main`.** Reviews H0 and H3 and the comparison of S2 with real play are still open, and no tag exists.
- **F0 is at Checkpoint A.1, on the branch `v2/f0-checkpoint-a`. Stop here until the owner approves a benchmark window. Do not run the full benchmark or any training above smoke size.**
- Built at A.1, with the core engine unchanged (mechanics version 3, the same golden digests):
  - the environment starts episodes from a **start book** of saved states, and a whole batch can be **snapshotted and restored**;
  - a **checkpoint keeps the games** and the hidden states, so saving no longer restarts anything (O-63 answered by D-115);
  - 15 named per-episode counters, a scripted opponent under the agent's timing, a trace decay defined in game time;
  - evaluation on held-out books with baselines, and the P1a and P1b start books in `v2/studies/f0_pilots`;
  - the benchmark suite P0 with a `plan` command, the measurement of criterion B2, and batches up to 1,024 games behind the owner's flag.
- [f0_pilots.md](f0_pilots.md) holds the pilot ladder P1a to P2, the diagnostics, and the review of H-8 to H-10. H-8 is withdrawn, and H-11 to H-14 replace the three, subject to the owner (O-71).
- [walkthroughs/f0.md](walkthroughs/f0.md) is the walkthrough of the learning interface, the C++ decisions and the RL mathematics.
- The only learning evidence is a smoke run of P1a on one seed: the one-minion task was learned in under ten seconds. Nothing is known about the lane. A random policy from 0:00 earns a reward on 8 of 216,000 agent transitions, so P1b is probably needed before P1c.
- An independent review found no critical defect and seven major findings, all fixed with tests. `accept_f0.sh` passes on Windows. The Linux container was not run locally, because Docker was not started. Continuous integration passed both its jobs on commit `078860ed`: Linux with GCC and ThreadSanitizer, and Windows.

## What V2 is, in four sentences

V2 is a real-time 2D simulator of a 1v1 mid lane with individually simulated minions, towers, projectiles and two champions. Agents control a champion through the engine's own low-level orders, see a delayed view of the game, and are rewarded only for the earned-gold difference. The engine is C++20, with Python bindings through pybind11 for training and a WebAssembly build through Emscripten for a browser sandbox. The aim is a simulator faithful enough to evaluate laning decisions by counterfactual simulation, reached by measuring at each level of fidelity what this machine can simulate and learn.

## The environment on this machine

- Visual Studio Build Tools 2026 (Microsoft C++ 19.51, CMake 4.3, Ninja 1.13), Clang 23.1.7 and the Emscripten SDK 7.0.5 in `C:\Users\light\.cache\lanesim-tools`. None is on the default path.
- `source v2/env.sh` in Git Bash puts them on the path. Build output goes to `C:\Users\light\.cache\lanesim-build\engine`, outside OneDrive.
- The V2 virtual environment is `C:\Users\light\.venvs\lanesim` (`$LANESIM_PY`), with PyTorch 2.14 for CUDA. `pip install ./v2` installs `lanesim`.
- Node 24 and npm 12 for the viewer. Docker Desktop for the Linux checks.
- Hardware: i5-11600K (6 cores, 12 threads), 16 GB of memory, RTX 3060 with 12 GB. It is the owner's working machine, so every benchmark follows learning_interface.md §9.2.
- In Git Bash, `python - <<EOF` can hang. Write a script file and pass its path.
- Two agents that build at once need different build roots: set `LANESIM_BUILD_ROOT` before `source v2/env.sh`. Only one may run `pip install ./v2` at a time.

## Next task

1. **The owner's approval of a benchmark window.** `"$LANESIM_PY" v2/bench/f0_bench.py plan --profile everyday` prints what a full run does: about 42 minutes, at most 53, on 4 cores with about 1.7 GB of host memory and 2.6 GB of GPU memory. The overnight profile takes about 44 minutes, at most 55, on 6 cores. The training sweep and the soak need `--confirm-long-run`, which only the owner approves.
2. **Then benchmark P0** in both profiles, each on two occasions, and record the results in decisions.md under "Measurements" and in the matrix of research_framework.md §6.
3. **Then the pilot ladder** of f0_pilots.md §10: P1a as a trainer check, P1b, then P1c (criterion B3) and P1d. Every run above 200,000 agent transitions needs the owner's flag.
4. Before Checkpoint C: a recorder of the true state per tick for evaluation games, which the behaviour statistics H-11 to H-14 need. It is not built.
5. The owner's review H3 in the viewer and the decisions of s3_closeout.md §6 can proceed in parallel. O-53 and the tower rule (O-56) should be settled before any self-play result is read.

## Waiting on the owner

- **The benchmark window**, and the review of Checkpoints A and A.1: D-91 to D-119.
- **The research framework**: the thresholds for continue, simplify and abandon (O-64), the decision set of Checkpoint D (O-65), the 20-gold margin (O-66), how decision values are checked against real play (O-67).
- **The pilots**: which scripted last-hitter is the pass line of B3 (O-70, we recommend the timed one), the replacement hypotheses (O-71), the `assumed` thresholds (O-72), the pass line of P1b (O-73: the timed last-hitter and the timed pusher separate clearly only on the final book).
- **Kill gold and kill experience** at the boundary to F1 (O-58), as the first controlled comparison.
- **Open questions O-56 to O-62**, review H3, decisions D-73 to D-89, open questions O-35 to O-55, review H2's comparison with real play, review H0.
- The tags `v1-final`, `v2-s1`, `v2-s2`, `v2-s3`.

## Things a new session should know

- "V2" means this simulator. `GameConfig.v2()` in `lanegame` is an unrelated V1 preset.
- V2 code must not import `lanegame` or `experiments`. Production code never includes `v2/spikes/`.
- The owner is learning C++. Write plain code, and explain new language features in each walkthrough.
- Never enable `-ffast-math` or `/fp:fast`, and never drop `-ffp-contract=off`. Simulation code, the learning interface included, uses `+ - * /` and `sqrt` only.
- GCC rejects `unsigned += condition ? 1 : 0`, which Clang and the Microsoft compiler accept. Write an `if`. GCC also rejects a lambda parameter that has the name of a local outside the lambda (`-Wshadow`), which failed the first F0 run in continuous integration. Run the Linux container before a push: start Docker Desktop first.
- Speed and data are stated in simulation ticks, environment steps, agent transitions or game time. One environment step is 4 ticks and gives 2 agent transitions in self-play.
- The learning interface adds no order that executes a tactic, and the observation holds no derived tactical feature. Words such as last hit and trade stay in `v2/engine/bots`, the studies and the documents.
- An unrepresentative speed is easy to produce: the first minute of a game has an empty lane and steps three times faster than a fight.
- A scripted controller inside `VecEnv` can sit only at seat 1.
- A checkpoint holds the games. A batch snapshot is native bytes for the same build and machine, so a checkpoint does not move between machines or builds.
- A new run refuses a used `--out` folder, and `--resume` refuses options it does not honour.
- The Microsoft compiler can fail with an internal error on stale output in the default build folder. `cmake --build --preset msvc-release --target clean` fixes it.
- Two agents that build at once: 16 GB of memory is tight on this machine. Check free memory before a benchmark.
- Greedy evaluation from 0:00 against a controller has at most four distinct games. Evaluate on a held-out start book.
- A step is refused when it holds an order and a placement for one champion. Scripts and tests place first and order on the next tick.
- Mirror symmetry is exact and fragile: any loop over both teams must add in an order that maps through the mirror. The observation's mirror test will catch a slip.
- Validation targets never set a value. H-2 stands as failed, with its cause recorded.
- On Windows runners `RUNNER_TEMP` is a Windows path. Convert it with `cygpath -u` before giving it to GNU `tar`.
- Ask for an independent review at the end of each stage, on a different model when one is available.

## Recent sessions

| Date | What happened |
|---|---|
| 2026-12-12 | Planning, then the S0 spikes in Rust and in C++. |
| 2026-12-14 | Stages S1 and S2 built. The owner committed both. Continuous integration failed on Windows, then on GCC. |
| 2026-12-15 | S2 closed out. Stage S3 built, audited and committed to `main`. Continuous integration: Linux passed, Windows failed while unpacking Clang. |
| 2026-12-27 | The owner changed the direction to progressive fidelity. S3 closed out with three investigations. F0 Checkpoint A built on `v2/f0-checkpoint-a`: learning interface, trainer, benchmark program, revised roadmap. No benchmark and no training run. |
| 2026-12-28 | The owner set the research priority. F0 Checkpoint A.1 built: research framework, pilot design, start books, saved games in checkpoints, diagnostics, benchmark suite P0, the F0 walkthrough. Reviewed independently and fixed. No benchmark and no training beyond smoke size. |
