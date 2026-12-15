# V2 handoff

Rewrite this page at the end of every V2 session. Keep it under one screen. A fresh session reads this page first.

Last updated: 2026-12-15, after stage S2 was closed out and stage S3 was built.

## Where we are

- **S1 and S2 are committed on `main`.** The owner accepted H1 for progression and approved H2 provisionally on 2026-12-15 after looking at the viewer. H0, the dossier review, is still open.
- **S2 is closed out, except for real play.** The GCC errors that failed continuous integration are fixed, the three open findings of audit A1 are closed (D-73, D-74), and [targeting_review.md](targeting_review.md) records what is uncertain about minion targeting. Nothing in the ruleset has been measured in the reference game, and the owner's validation targets are not supplied.
- **S3, champion basics and farming, is built and waits for the owner's review H3. Do not start S4 or R0.** The work is on the local branch `v2/s3`, uncommitted. The owner commits, merges and tags.
- The engine (mechanics version 3, 169 ruleset values) has two champions that take four orders (move, attack, stop, recall), attack with a windup that can be cancelled and a missile, earn gold by kill credit and experience by range, level up, draw minions and towers, die, respawn and recall. Four scripted controllers live in `v2/engine/bots`. Viewer v2 lets a person play a champion.
- `v2/tools/accept_s3.sh` passes on Windows and, from inside it, in a Linux container. Continuous integration has not run on any of this.
- An independent audit ran: `artifacts/v2/s3/audit_s3_2026-12-15.md`. D-89 answers it. [lane_results.md](lane_results.md) reports the thirteen scenarios, and [walkthroughs/s3.md](walkthroughs/s3.md) explains the stage, with exercises.

## What V2 is, in four sentences

V2 is a real-time 2D simulator of a 1v1 mid lane with individually simulated minions, towers, projectiles and two identical mages. Agents control a champion through low-level commands, see a delayed and partial view of the game, and are rewarded only for the earned-gold difference. The engine is C++20, with Python bindings through pybind11 for training and a WebAssembly build through Emscripten for a browser sandbox. The aim is to test whether laning strategies emerge when the simulator supplies only their causes.

## The environment on this machine

- Visual Studio Build Tools 2026 (Microsoft C++ 19.51, CMake 4.3, Ninja 1.13), Clang 23.1.7 and the Emscripten SDK 7.0.5 in `C:\Users\light\.cache\lanesim-tools`. None is on the default path.
- `source v2/env.sh` in Git Bash puts them on the path. Build output goes to `C:\Users\light\.cache\lanesim-build\engine`, outside OneDrive.
- The V2 virtual environment is `C:\Users\light\.venvs\lanesim` (`$LANESIM_PY`). `pip install ./v2` installs `lanesim`.
- Node 24 and npm 12 for the viewer. Docker Desktop for the Linux checks: the acceptance script runs them when Docker is up and says so when it is not.
- In Git Bash on this machine, `python - <<EOF` hangs. Write a script file and pass its path.
- Two agents that build at once need different build roots: set `LANESIM_BUILD_ROOT` before `source v2/env.sh`.

## Next task

1. **The owner's review H3 in the viewer.** `source v2/env.sh`, then `cd v2/viewer && npm install && npm run sync && npm run dev`. Choose "Free play", press "Put both champions at their outer towers", pick the Play tool and take team 0. Right click moves and attacks, S stops, B recalls. walkthroughs/s3.md §5.5 is the checklist, with the open question each item settles.
2. **The owner's decision on O-53.** A caster's attack is cancelled when its target leaves the caster's search range, so casters and siege minions never hit a champion that keeps walking, and drawing them is free. Try it first: attack the enemy champion beside its wave and walk away. It should be settled before R0 builds on minion aggro.
3. The practice-mode checks that are still open from S2 (first melee minion's HP, the clock when the first waves meet, tower shots per minion kind, whether casters focus one target) and the new ones for S3 (kill credit on a shared tick, how far minions follow a champion, when a basic attack draws them, tower shots on a champion).
4. Commit and push, so that continuous integration runs for the first time with the GCC and Clang fixes. Commit a stage's predictions before its scenarios run from now on: the audit asked for that twice.
5. When the owner approves H3: merge `v2/s3`, tag, and choose between S4a (the first ability) and R0 (the learning interface). Both depend only on S3.

## Waiting on the owner

- **Review H3**, decisions D-73 to D-89, and open questions O-35 to O-55. The flagged ones are the level formula (O-48), kill credit (O-18), everything about minions and champions (O-45, O-49, O-50, O-52, O-53), and the tower's switch (O-51).
- **Review H2's comparison with real play**, decisions D-59 to D-72, the validation targets of wave_model.md §5, and O-29 with its refinements O-35 to O-44.
- **Review H0** is still open. The patch pin D-14 is provisional.
- Committing this work, and the `v1-final`, `v2-s1` and `v2-s2` tags.

## Things a new session should know

- "V2" means this simulator. `GameConfig.v2()` in `lanegame` is an unrelated V1 preset.
- V2 code must not import `lanegame` or `experiments`. Production code never includes `v2/spikes/`.
- The owner is learning C++. Write plain code, and explain new language features in each walkthrough.
- Never enable `-ffast-math` or `/fp:fast`, and never drop `-ffp-contract=off`. Simulation code uses `+ - * /` and `sqrt` only.
- GCC rejects `unsigned += condition ? 1 : 0`, which Clang and the Microsoft compiler accept. It failed continuous integration once and the local Linux run once. Write an `if`.
- A step is refused when it holds an order and a placement for one champion, or an attack on a minion that a hand tool of the same step takes away. Scripts, tests and the viewer place first and order on the next tick.
- Champions move before minions in a tick. Mirror symmetry is exact and fragile: any loop over both teams must add in an order that maps through the mirror.
- Words such as last hit, push and trade belong in `v2/engine/bots`, the studies and the documents. The core reads physical state only.
- Validation targets never set a value. H-2 failed at S3 and stands as failed. The one rule changed after the first scenario run was changed on the audit's evidence about the tick, and lane_results.md says so.
- The scripted controllers are weak opponents: neither attacking one looks at its own HP. Their creep score is a regression value, and no oracle exists to measure it against.
- The scenario files under `v2/data` are generated by `v2/studies/s2_waves/run_book.py` and `v2/studies/s3_lane/run_lane_book.py`. Do not edit them by hand.
- A test setup is easy to get wrong near a tower or a fountain: three of this session's test failures were a champion placed inside a tower's range by mistake.
- Ask for an independent review at the end of each stage, on a different model when one is available. At S1, S2 and S3 it found what the tests had missed.

## Recent sessions

| Date | What happened |
|---|---|
| 2026-12-12 | Planning, then the S0 spikes in Rust and in C++. |
| 2026-12-14 | Stage S1 built and checked. The owner committed and pushed it. The first continuous integration run failed on Windows (the runner's Clang) and on V1 (line endings, missing networks). |
| 2026-12-14 | Stage S2 built: combat, targeting, towers, 98-value ruleset from the game's files, viewer v1 with a scenario library, the wave study, audit A1. The owner committed it. Continuous integration failed on GCC. |
| 2026-12-15 | S2 closed out. Stage S3 built: champions, kill credit, experience, aggro, death and recall, four controllers, viewer v2 with manual control, the lane book, the S3 audit and the answers to it, the S3 walkthrough. Uncommitted on `v2/s3`. |
