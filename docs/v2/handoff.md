# V2 handoff

Rewrite this page at the end of every V2 session. Keep it under one screen. A fresh session reads this page first.

Last updated: 2026-12-28, at F0 Checkpoint B2.

## Where we are

- **F0 has finished Checkpoint B2, on the branch `v2/f0-checkpoint-a`. Stop here for the owner's review. Do not begin self-play, change a mechanic, add an ability or merge into `main`.**
- **One agent farms the lane alone at the level of the timed scripted last-hitter** (D-129). It takes 52.9 ± 0.7 minions in ten minutes against 52.5 ± 0.6. It learned this in pilot P1b, from 40 s episodes at a fighting wave: 34.9 million agent transitions, 13.4 minutes. It met the line of P1c without training, so P1c's 60 minutes are unspent. One training seed, which supports no claim.
- **It times its attacks.** It lands 10 attacks per 40 s where `Pusher` lands 24, at a median of 1.3 attacks from the kill. Early in training it attacked like `Pusher`.
- **Its known fault:** in an empty lane it walks forward and dies to the enemy tower. No training start showed it one.
- P1a missed first and passed after its repair (D-127, D-128). The trainer tells a terminal episode from a truncation. Truncation is the default, and only P1a uses `--time-limit-is-terminal`.
- [f0_pilots.md](f0_pilots.md) §10.10 has the results, and §10.11 recommends the self-play experiment.
- The rules of minimum necessary compute are in force (D-120, research_framework.md §1.1).
- Benchmark P0 is measured in both profiles, and criteria B1 and B2 pass. Self-play trains at about 133,000 agent transitions per second on a free machine and 94,000 on a busy one, with 1,024 games and width 128.
- S0 to S3 are committed on `main`. Reviews H0 and H3 and the comparison of S2 with real play are still open, and no tag exists.
- B2 changed the trainer, study scripts and documents. The engine and the interface are as at A.1.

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

1. **The owner's review of B2 and the answer to O-75,** the self-play experiment of f0_pilots.md §10.11: one seed, from scratch, at most 30 minutes of training.
2. Can be built before the answer, without training: the training and stopping books for self-play (0:00, the empty lane, contested waves), evaluation against four controllers in one run, and the recorder of the true state per tick. `attack_timing.py` shows how to rebuild every tick from `VecEnv.snapshot()`.
3. Then step 0 of the experiment, which trains nothing: the agent of P1b against the four timed controllers.
4. O-53 and O-56 should be settled before any self-play result is read. Review H3 in the viewer can proceed in parallel.

## Waiting on the owner

- **O-75: the self-play experiment of Checkpoint C.**
- **The review of B2:** D-126 to D-130.
- **The research framework:** the thresholds (O-64), the decision set of Checkpoint D (O-65), the 20-gold margin (O-66), how decision values are checked against real play (O-67).
- **The pilots' design:** the replacement hypotheses (O-71) and the remaining `assumed` thresholds (O-72).
- **Kill gold and kill experience** at the boundary to F1 (O-58).
- **Older items:** D-73 to D-119, open questions O-35 to O-62, reviews H0, H2 and H3, and the tags `v1-final`, `v2-s1`, `v2-s2`, `v2-s3`.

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
- OneDrive can lock a file while the benchmark replaces it. The program retries and goes on.
- Two agents that build at once: 16 GB of memory is tight on this machine. Check free memory before a benchmark.
- Each team numbers its own minions, so a serial needs its team. A study script that forgot this read the wrong minion's HP.
- A rising critic value at the cut is no alarm by itself. Compare it with the income per decision divided by 1 − γ (walkthroughs/f0.md §3.5).
- Do not run `pip install ./v2` while a training run uses the package.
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
| 2026-12-28 | A.1 approved for progression. Checkpoint B1: the rules of minimum necessary compute, corrections to the benchmark program, the everyday profile, three minimal pilots recommended. The dedicated profile followed the same day. |
| 2026-12-28 | B1 approved. Checkpoint B2: P1a missed, its cause found and tested inside its budget. P1b and P1c not started, by the owner's rule. |
| 2026-12-28 | O-74 approved. P1a repeated and passed, P1b passed, P1c met without training. Self-play experiment recommended (O-75). |
