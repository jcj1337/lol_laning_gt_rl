# V2 handoff

Rewrite this page at the end of every V2 session. Keep it under one screen. A fresh session reads this page first.

Last updated: 2026-12-29, when the full map was merged into `main` as the milestone `full-map`.

## Where we are

- **The full map runs and is on `main`, with the tag `milestone/full-map`. The owner accepted it for exploratory progression on 2026-12-29** and authorized the next task below. No substantial integrated training is allowed.
- **What is there:** three lanes, bases with towers, inhibitors and a Nexus, walls, brush, river, the jungle, dragons, grubs, Herald and Baron, sight with wards, gold for structures and objectives, ten champions with roles, and an end ([full_map.md](full_map.md)). Scripts play whole games, and a viewer page shows them.
- **It is at mechanics version 2.** Two independent reviews, of the engine and of the claims, corrected 13 defects and many sentences (D-157). A third read the corrections and found none broken. Every study was run again after that. Only the first four pilot runs are from version 1.
- **The lane is untouched.** Its ruleset hash, its golden digests and its speed are the same. Both worlds are compiled from one text of the shared rules (D-147, [walkthroughs/e5_full_map.md](walkthroughs/e5_full_map.md)).
- **Rewards:** ±W for the win and gold + 0.42 XP as a potential for whole games, the plain difference only for scenarios without a winner ([rewards.md](rewards.md), D-155).
- **Macro values by script:** 14 situations. Ten best answers are the same for every way of playing on, and three are surely so. Eight of our 14 expectations were wrong. The correction of the rules changed 3 of 56 best answers and none that was sure. Leaving a dragon gave 1,230 gold and XP more and no visible advantage in wins (+2.2 ± 5.0 points) ([macro_results.md](macro_results.md)).
- **One learning pilot** met its line after a fault in its starts was corrected: a jungler's next camp, 1.4% behind the exact best on 96 starts that no run had seen, once a decision lasted until the camp was gone. It is not shown to be better than "nearest camp first" ([macro_curriculum.md](macro_curriculum.md)). Training that night: about 15 of 30 authorized minutes.
- **Speed:** 46,000 to 63,000 ticks a second on one core, 210,000 to 240,000 agent transitions a second on eight to twelve threads, on a busy machine. The learner is the limit ([rift_benchmark.md](rift_benchmark.md)).
- Nothing on the full map was compared with real games. The final evaluation books are unread. `main` holds S0 to S3, F0 to F1.5 and the full map. The next development branch from it is `v2/macro-learning`. The assignment below was started on `v2/mc1-mc2`, which branched from the same work before the merge.

## What V2 is

V2 is a real-time 2D simulator of a 1v1 mid lane with individually simulated minions, towers, projectiles and two champions. On the lane, agents control a champion through the engine's own low-level orders, see a delayed view of the game, and are rewarded only for the earned-gold difference. The engine is C++20, with Python bindings through pybind11 for training and a WebAssembly build through Emscripten for a browser sandbox. Since 2026-12-29 the full map with ten champions stands beside the lane. The aim is a simulator faithful enough to evaluate macro decisions by counterfactual simulation, reached by measuring at each level of fidelity what this machine can simulate and learn.

## The environment on this machine

- Visual Studio Build Tools 2026 (Microsoft C++ 19.51, CMake 4.3, Ninja 1.13), Clang 23.1.7 and the Emscripten SDK 7.0.5 in `C:\Users\light\.cache\lanesim-tools`. None is on the default path.
- `source v2/env.sh` in Git Bash puts them on the path. Build output goes to `C:\Users\light\.cache\lanesim-build\engine`, outside OneDrive.
- The V2 virtual environment is `C:\Users\light\.venvs\lanesim` (`$LANESIM_PY`), with PyTorch 2.14 for CUDA. `pip install ./v2` installs `lanesim`.
- Node 24 and npm 12 for the viewer. Docker Desktop for the Linux checks.
- Hardware: i5-11600K (6 cores, 12 threads), 16 GB of memory, RTX 3060 with 12 GB. It is the owner's working machine, so every benchmark follows learning_interface.md §9.2.
- In Git Bash, `python -` hangs, with a heredoc and with `/dev/null` alike. Write a script file and pass its path.
- Two agents that build at once need different build roots: set `LANESIM_BUILD_ROOT` before `source v2/env.sh`. Only one may run `pip install ./v2` at a time.

## Next task

**The assignment of 2026-12-29: learning architecture, targeted corrections, MC1 and MC2. Then stop for review.** Its full text is in `runs/v2/assignments/2026-12-29_mc1_mc2.md`, on this machine and not in git. Read it before starting. Nothing of it is done yet: no file changed, 0 of 120 training minutes used.

Limits: at most 120 minutes of training in total and 30 for each first pilot, one seed at first, the everyday hardware profile. No MC3, no unrestricted 5v5 training, no merge into `main`, no `--confirm-*` flag. The study programs should enforce the minutes themselves and keep a ledger.

The order we drafted:

1. A branch from `v2/full-map`, a decision log beside `logs/full_map_run.tsv`, and D-158 for the owner's acceptance.
2. OpenAI Five from the paper itself (arXiv:1912.06680): what it scripted, how it assisted learning, what we adapt. Then a design document: which decisions are scripted, assisted, learned or to be compared, three architectures side by side, whether the F1 policies can be reused, and what the jobs Push, Farm and Clear already give away.
3. Mechanics version 3 of the full map in one change: the four known faults of full_map.md §9, the time of a first clear (O-86), build orders with more items, and new scripted opponents beside the old ones (O-83, O-84). Then new pins, new replays and every study again.
   - The fastest of our 720 clears takes 3:03. The owner reports about 2:57 as the median of Master and above in patch 26.24, and 2:50 to 2:55 for fast champions. That is a target to check against, and it sets no value.
   - New items stay out of `v2/data/ruleset.toml`. That file's hash belongs to the lane.
4. MC1a: camp sequencing on camp sets, starts and deadlines that differ in structure from the training ones. In the first pilot 75 of 96 test starts shared the camp set and place of a training start, so it did not test this.
5. MC1b: one learner beside nine scripts, wave against camp. Then MC2a, MC2b and MC2c.
6. Hypotheses and pass lines are committed before each run.
7. Replays, documents, a walkthrough, this page, `accept_full_map.sh`, CI, an independent review, and one report with the fourteen deliverables of the assignment.

## Waiting on the owner

- **The answers to O-81 and O-85**: one kit for ten, the observation delay. The assignment covers the first experiment, more items, a second script and the time of a first clear.
- **The values of the full map** (`v2/data/rift/rules.toml`): 11 tables are `assumed`. rift_reference.md lists the sources of the rest.
- **The review of D-126 to D-145,** and of D-73 to D-119.
- **The item values** were read through a summarizing tool. They need a check by eye, with the rest of review H0.
- **The research framework:** the thresholds (O-64), the decision set (O-65), the margin (O-66), how decision values are checked against real play (O-67).
- **Older items:** O-35 to O-62, O-72, reviews H0, H2 and H3, and the tags `v1-final`, `v2-s1`, `v2-s2`, `v2-s3`.

## Things a new session should know

- **On the full map:**
  - The sandbox tool that clears a camp does not tell the team. A start state must let somebody look at the empty camp for 30 ticks.
  - `RiftVecEnv` seats play orders, jobs or the script. A job is best held until it is done. `lasting_gae` in `studies/rift_pilot/next_camp.py` counts the length of a decision.
  - Seats 0 to 4 are blue top, jungle, mid, carry, support, and 5 to 9 red. A half turn swaps top and bottom.
  - Values of a decision about an objective need the winner. To see a difference of five points with a chance of 80% takes about 1,500 pairs of whole games. 720 pairs give an interval of five points.
  - An enumeration, a trace, the viewer and a reader with the sources beside the code each found faults that tests had missed. Use them on every new rule.
  - A change of a rule moves the full map's digests and refuses old replays. Record the replays again (`studies/rift_map/make_replays.py`) and run the studies again. They take about an hour.
  - `size_t` differs between native and WebAssembly. A struct whose bytes enter a digest uses fixed widths.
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
- The deaths and kills in a training line belong to games that lasted 35 iterations. They can describe a policy that no longer exists.
- A run that begins from a saved actor uses `--init-actor` and `--critic-warmup`.
- `v2/studies/f0_decisions/situations.py` builds any start with engine commands alone, HP included, so its branches can be saved as replays. The older books edit bytes for HP.
- The rollouts of Checkpoint D took 14 minutes on a busy machine, about 5 minutes per policy. `--variants 32` is enough to try something.
- `bots::decide` never buys and `bots::play` does. The environment uses `play`, and `Game.step(bots=...)` uses `decide`, so the scenarios of S2 and S3 stay comparable.
- An actor of an earlier interface is carried over with `lanesim.rl.widen`. The agents of F1 were trained at mechanics version 5 and have never seen an item.
- A ruleset with `economy.item_slots` = 0 closes the shop.
- Sanitized WebAssembly tests take three minutes. Run the presets side by side.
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
| 2026-12-28 | Checkpoint C. The owner settled the mechanical questions, and kill gold and experience were built. Self-play from scratch failed and was paused. A second run from the B2 agent met C1. |
| 2026-12-28 | Checkpoint C accepted. Checkpoint D: ten decisions valued under seven ways to play on, F0 closed out, a minimal F1 proposed (O-77). No training. Old build folders and temporary browser profiles of this project removed. |
| 2026-12-28 | Checkpoint D and F0 accepted. F1: the Orb, eight situations with scripts, one pilot that passed. F1.5: eight items, eleven situations and six purses with scripts, no training. The roadmap got its second dimension. O-78 opened. |
| 2026-12-29 | F1 and F1.5 accepted. One unattended night: the full map, its scripts, interface and viewer page, the reward layers and their mathematics, 14 macro situations, a benchmark, one small pilot. Two independent reviews, mechanics version 2 of the full map, every study again. D-146 to D-157, O-79 to O-86. |
| 2026-12-29 | The owner accepted the full map for exploratory progression and assigned the learning architecture, targeted corrections, MC1 and MC2. The session ended before any of it began. |
| 2026-12-29 | The milestone `full-map`: F0 to F1.5 and the full map merged into `main` and tagged. Only documents changed. |
