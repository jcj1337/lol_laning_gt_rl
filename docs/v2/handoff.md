# V2 handoff

Rewrite this page at the end of every V2 session. Keep it under one screen. A fresh session reads this page first.

Last updated: 2026-12-29, when the second round of MC1 and MC2 was finished and stopped for the owner's review.

## Where we are

- **Both assignments of 2026-12-29 are done up to their stops.** The first built the learning architecture, mechanics version 3 of the full map, MC1 and MC2 ([mc1_mc2.md](mc1_mc2.md)). The second gave 60 more minutes and asked for plans chosen by playing them out ([mc1_mc2_more.md](mc1_mc2_more.md)). Everything is on the branch `v2/mc1-mc2`, pushed and not merged. Training used 53.8 of the 60 minutes, and that budget is closed. **No training of any kind is authorized now.**
- **All three pass lines were missed again.** MC1a loses 5.7% on its registered starts (line: 5%) and 8.3% on 512. MC1b is 65 ±85 gold behind the script and 79 ±75 ahead of its predecessor. MC2 is 87 ±193 behind the rule and 125 ±170 ahead of its predecessor.
- **The learner's bookkeeping is right,** and what one round teaches is nearly all luck. Its training starts always had the same dice, and MC2's learner learned a part of them by heart (132 ±93 of 282 gold, `dice.py`). With new dice the extra training still gained 155 ±94 gold in MC2 and 39 ±40 in MC1b on starts of the training kind.
- **MC1b's learner found something new:** it takes the enemy's camps when its own are gone. MC2's learner uses a wave that is ahead and does not make one.
- **Playing plans out from what the player could know gains 34 ±95 (MC1b) and 112 ±148 (MC2) gold.** By the registered line that is not viable. Hindsight gains 555 and 721. Most of the difference is the scripts' dice. What the hidden enemies cost is too small to measure so far.
- **The last report's 393 and 543 gold for "the best plan of each scene" knew those dice.** A branch for one moment now always gets new dice (D-176).
- **There may be little to choose in these scenes.** Choosing once among our plans is worth about 100 to 180 and 250 to 390 gold by an estimate, against 800 and 1,700 of luck in one game. We advise against more training in the way it was done (D-174).
- **A dragon counts 1,298 gold** (`assumed`, D-167). Another price names another plan in 21% to 79% of the scenes, and that costs at most 65 gold.
- **The full map is at mechanics version 3** (D-159 to D-164). The lane is untouched. `main` still has version 2 and the tag `milestone/full-map`.
- Nothing was compared with real games. The final evaluation books of the lane are unread.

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

**The owner reviews [mc1_mc2_more.md](mc1_mc2_more.md).** Do not begin MC3, a new training run or a merge before that.

What we propose afterwards, in this order (mc1_mc2_more.md §9). None of it trains.

1. A check of the room before any learner: play the plans of a new problem with new dice, and measure how much a plan's lead differs between scenes (O-91). About ten minutes for each problem.
2. That check on several kinds of moment (O-92).
3. How much of the scripts' dice a player could know (O-93).
4. What a dragon is worth in wins, from several thousand scripted games (O-88).
5. If a learner trains again: new dice in every episode, and at least 1,500 scenes with new dice for its judgement. The cheapest test is MC2 once more, 15 minutes, which needs a new budget.

## Waiting on the owner

- **The review of both reports,** and the decisions in them: the price of a dragon (O-88), the check before a learner (O-91), the next moments (O-92), what a player knows of the dice (O-93).
- **The merge of `v2/mc1-mc2` into `main`.**
- **The answers to O-81, O-85 and O-87**: one kit for ten, the observation delay, how much a laner loses at a camp.
- **The values of the full map** (`v2/data/rift/rules.toml`): 11 tables are `assumed`. rift_reference.md lists the sources of the rest.
- **The review of D-126 to D-176,** and of D-73 to D-119.
- **The item values** were read through a summarizing tool. They need a check by eye, with the rest of review H0.
- **The research framework:** the thresholds (O-64), the decision set (O-65), the margin (O-66), how decision values are checked against real play (O-67).
- **Older items:** O-35 to O-62, O-72, reviews H0, H2 and H3, and the tags `v1-final`, `v2-s1`, `v2-s2`, `v2-s3`.

## Things a new session should know

- **On learning with jobs** (`v2/studies/rift_learning`):
  - Every run goes through `ledger.training`, which refuses what does not fit. The ledger is full.
  - A snapshot holds the seed, and the scripts take their moods from it for up to 75 s ahead. `belief.with_new_dice` gives a state another future. Use it in every branch that values one moment.
  - `belief.py` draws hidden states that look the same to a team, and `foresight.py` chooses plans from them. A decision takes 10 to 12 s. `--play` can be stopped and goes on.
  - `torch.load` needs `weights_only=False` for checkpoints that hold the critic's memory.
  - `values.py`, then `control.py`, then the training program, then its `--judge`, once. A final book that was read is used up. Books are added in `crossroads.py` and `objective.py`.
  - `RiftVecEnv` begins episode e of game g from start (g + e) modulo their number. With one env for a whole run, neighbours are played for hours and most starts never. `learner.rounds` deals them, and each round has its own env (0.03 s).
  - A camp that is gone has a return time of 25 minutes in the observation. Cap and scale inputs.
  - Read a probe at the first choice, and beside a rule that cannot see the circumstance (D-172). A share of time also moves when the dragon dies sooner.
  - Do not run CPU studies beside a training run: its minutes are wall time.
  - One update of the learner takes 0.13 s and a round of 64 episodes about 3 s.
- **On the full map:**
  - The sandbox tool that clears a camp does not tell the team. A start state must let somebody look at the empty camp for 30 ticks.
  - `RiftVecEnv` seats play orders, jobs or the script. A job is best held until it is done. `lasting_gae` in `studies/rift_learning/learner.py` counts the length of a decision.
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
| 2026-12-29 | The assignment on `v2/mc1-mc2`: learning architecture with OpenAI Five, mechanics version 3, MC1a, MC1b and MC2 with learners. A review found faults in the learner after 83 minutes. MC1b and MC2 were run again with a repaired one. Three misses, a part of conditional timing in MC2. The report was reviewed against its records and corrected. D-158 to D-172, O-87 to O-90. Stopped for review. |
| 2026-12-29 | 60 more minutes for MC1 and MC2, 53.8 used, and plans chosen by playing them out. Three misses again, the planner not shown to gain, the last report's best plans found to know the dice. D-173 to D-176, O-91 to O-93. Two reviews. Stopped for review. |
