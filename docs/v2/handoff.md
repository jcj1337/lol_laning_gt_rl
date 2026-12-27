# V2 handoff

Rewrite this page at the end of every V2 session. Keep it under one screen. A fresh session reads this page first.

Last updated: 2026-12-27, at F0 Checkpoint A.

## Where we are

- **The plan changed on 2026-12-27 (D-90).** The owner moved learning forward. V2 now advances through fidelity stages F0 to F5, and each stage builds mechanics, benchmarks them and trains on them. [roadmap.md](roadmap.md) has the sequence and how the first plan's stages map onto it.
- **S0 to S3 are committed on `main`.** S3 was committed on 2026-12-15 in the two commits named "s2 closeout". Reviews H0 and H3 and the comparison of S2 with real play are still open, and no tag exists.
- **S3 is closed out.** [s3_closeout.md](s3_closeout.md) reports the Windows fix for continuous integration, the O-53 investigation with three candidate rules, the cause of H-2's failure (the scripted controller and the scenario, not the mechanics), and ten rules a learning agent could exploit. No rule and no value changed.
- **F0 is at Checkpoint A, on the branch `v2/f0-checkpoint-a`. Stop here until the owner has reviewed it. Do not run a full benchmark or any training.**
- Built at Checkpoint A: the learning interface `v2/engine/env` (485-value observation with a 5-tick delay, four discrete action heads, zero-sum gold reward, episodes, a threaded batch), `lanesim.VecEnv`, the PPO trainer `lanesim.rl`, the benchmark program `v2/bench`, and `v2/tools/accept_f0.sh`. [learning_interface.md](learning_interface.md) holds the design, the F0 success criteria, the benchmark protocol and the cost estimates.
- The core engine is unchanged: mechanics version 3, 169 ruleset values, the same golden digests.
- Continuous integration is green on the branch, for the first time in V2, Windows included. `accept_f0.sh` passes on Windows. The Linux container was not run locally, because Docker was not started.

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

1. **The owner's review of Checkpoint A.** Read learning_interface.md §3 to §5 (what an agent sees, does and is paid), §8 (the criteria) and §9 (the benchmarks), and the decisions flagged below.
2. **Before any long run, two pieces of work** (learning_interface.md, "Known limits"): save the batch of games with a checkpoint (O-63), because today every checkpoint restarts the games at 0:00, and give the training benchmark a sweep over 256 to 1,024 games behind the owner's flag, because at its 128 games it cannot test criterion B1.
3. **With the owner's approval, benchmark P0**: `"$LANESIM_PY" v2/bench/f0_bench.py all` in the `everyday` profile, and once in a dedicated window with `--profile overnight`. One to two hours of machine time. Record the results in decisions.md under "Measurements".
4. **Then pilot P1**, farming alone, 3 seeds, up to one night each. It needs `--confirm-long-run`, which only the owner approves.
5. The owner's review H3 in the viewer and the decisions of s3_closeout.md §6 can proceed in parallel. O-53 and the tower rule (O-56) should be settled before any self-play result is read.
6. A walkthrough of the learning interface for the owner (`walkthroughs/f0.md`) is not written yet. Write it before Checkpoint B closes.

## Waiting on the owner

- **Checkpoint A.** D-91 to D-101, P-10 to P-13, and these in particular: mechanics switched by data (D-92), the delay rule's two departures from the design (D-96), no derived features in the observation (D-95), no claim about fights at F0 (D-98).
- **New open questions O-56 to O-63**: the tower's switch rule, two positions that cost nothing, kill gold at F1, where the economy sits, the drafting project, restating H-2, orders on units that died during the delay, saving the games with a checkpoint.
- **Review H3**, decisions D-73 to D-89, and open questions O-35 to O-55. O-53 has three candidate rules in s3_closeout.md §3 and none is applied.
- **Review H2's comparison with real play**, the validation targets of wave_model.md §5. **Review H0.**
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
- Every checkpoint restarts the games at 0:00, in an unbroken run too (O-63). The trainer has never run more than four iterations, so nothing is known about whether it learns.
- Greedy evaluation against a controller has at most four distinct games. Start variation (O-14) is needed before Checkpoint C.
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
