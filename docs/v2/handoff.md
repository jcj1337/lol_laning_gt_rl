# V2 handoff

Rewrite this page at the end of every V2 session. Keep it under one screen. A fresh session reads this page first.

Last updated: 2026-12-14, after stage S2 was built.

## Where we are

- **S1 is committed and pushed to `main`** (7392ff66). The owner accepted review H1 for progression on 2026-12-14. H0, the dossier review, is still open.
- **S2, waves and towers, is built and waits for the owner's review H2. Do not start S3.** The owner wants to review the minion interactions before champions exist.
- The work is on the local branch `v2/s2`, uncommitted. The owner commits, merges and tags.
- The engine (`v2/engine/core`, mechanics version 2) now has minions that fight and die, target selection by the reference priority list, attack timers with windups, projectiles, soft separation, and towers. The ruleset has 98 values, most read from the game's own data files.
- `v2/tools/accept_s2.sh` passes on Windows. The Linux checks did not run on S2 (Docker was not started), and continuous integration has not run on it.
- The wave study is done: predictions first ([wave_model.md](wave_model.md)), then measurements and a sensitivity sweep ([wave_results.md](wave_results.md)). The independent audit A1 is `artifacts/v2/s2/audit_a1_2026-12-14.md`. It found no critical defect and no tuned value. Its corrections to the wave study are applied, and walkthroughs/s2.md lists the three findings still open.
- [walkthroughs/s2.md](walkthroughs/s2.md) explains the stage, with exercises. The viewer has a scenario library of 20 scripted scenarios.

## What V2 is, in four sentences

V2 is a real-time 2D simulator of a 1v1 mid lane with individually simulated minions, towers, projectiles and two identical mages. Agents control a champion through low-level commands, see a delayed and partial view of the game, and are rewarded only for the earned-gold difference. The engine is C++20, with Python bindings through pybind11 for training and a WebAssembly build through Emscripten for a browser sandbox. The aim is to test whether laning strategies emerge when the simulator supplies only their causes.

## The environment on this machine

- Visual Studio Build Tools 2026 (Microsoft C++ 19.51, CMake 4.3, Ninja 1.13), Clang 23.1.7 and the Emscripten SDK 7.0.5 in `C:\Users\light\.cache\lanesim-tools`. None is on the default path.
- `source v2/env.sh` in Git Bash puts them on the path. Build output goes to `C:\Users\light\.cache\lanesim-build\engine`, outside OneDrive.
- The V2 virtual environment is `C:\Users\light\.venvs\lanesim` (`$LANESIM_PY`): Python 3.13, PyTorch 2.14.1 with CUDA 13.0, NumPy, pybind11, pytest. `pip install ./v2` installs `lanesim`.
- Node 24 and npm 12 for the viewer. Docker Desktop for the Linux checks, started by hand.
- In Git Bash on this machine, `python - <<EOF` hangs. Write a script file and pass its path.
- Two agents that build at once need different build roots: set `LANESIM_BUILD_ROOT` before `source v2/env.sh`.

## Next task

1. The owner's review H2 in the viewer: `source v2/env.sh`, then `cd v2/viewer && npm install && npm run sync && npm run dev`, and open the scenario library. The summary at the end of the S2 session lists the scenarios in the order worth watching.
2. The owner's practice-mode checks, which settle the flagged values: the first melee minion's HP (465 or 430), the clock when the first waves meet (0:51.5 here), tower shots per minion kind, whether casters focus one target or spread, whether the first wave crashed alone pulls the next one back.
3. Start Docker Desktop and run `v2/tools/linux_checks.sh`. Push the branch so that continuous integration runs with the pinned Clang (D-72) and the V1 line-ending fixes.
4. Close the audit's open findings: a symmetry test with enemy minions level in y, the book inside `accept_s2.sh`, decision entries for the small constants in `movement.cpp` and `combat.cpp`.
5. When the owner approves: merge `v2/s2`, tag `v2-s2`, start S3.

## Waiting on the owner

- **Review H2**, and decisions D-59 to D-72. The flagged ones are the geometry (D-61), the first wave's upgrade (D-62), the speed steps (D-64), range measurement and missiles (D-65), targeting (D-66), the grace and the tower shares (D-67), separation (D-68).
- **Open questions O-29 to O-34.** O-29 matters most: the game's files hold crowd-aware targeting constants that V2 does not model.
- **The validation targets** of wave_model.md §5: the owner's wave-level expectations from experience.
- **Review H0** is still open. The patch pin D-14 is provisional.
- **V1 continuous integration.** `.gitattributes` now pins the line endings of ten hashed files, and seven tests that need git-ignored networks carry the `reference_machine` marker. Four working copies under `docs/archive/m5` and `artifacts/m5/prereg_versions` were checked out again with LF endings. Their content equals the committed blobs. Other clones need the same checkout once.
- Committing this work, the `v2-s1` and `v1-final` tags.

## Things a new session should know

- "V2" means this simulator. `GameConfig.v2()` in `lanegame` is an unrelated V1 preset.
- V2 code must not import `lanegame` or `experiments`. Production code never includes `v2/spikes/`.
- The owner is learning C++. Write plain code, and explain new language features in each walkthrough.
- Never enable `-ffast-math` or `/fp:fast`, and never drop `-ffp-contract=off`. Simulation code uses `+ - * /` and `sqrt` only.
- Mirror symmetry is exact and fragile. At S2 a float sum taken in a different order for the two teams broke it at tick 3,714. Any loop over both teams must add in an order that maps through the mirror.
- Validation targets never set a value. S2 changed no value after its first scenario run, and five predictions stand as missed.
- Commit a stage's predictions before running its scenarios. At S2 the order rests on a hash in a local log, which the audit called consistent and not provable.
- The golden digests in `v2/engine/tests/test_golden.cpp` change only with a mechanics-version or ruleset change that has a decisions.md entry.
- The scenario files `v2/data/scenarios.json` and `scenario_results.json` are generated by `v2/studies/s2_waves/run_book.py`. Do not edit them by hand.
- Benchmarks of S2 were taken while the owner used the machine. Rerun them idle before quoting them.
- Ask for an independent review at the end of each stage. At S1 and at S2 it found what the tests had missed.

## Recent sessions

| Date | What happened |
|---|---|
| 2026-12-12 | Planning, then the S0 spikes in Rust and in C++. |
| 2026-12-14 | Stage S1 built and checked. The owner committed and pushed it. The first continuous integration run failed on Windows (the runner's Clang) and on V1 (line endings, missing networks). |
| 2026-12-14 | Stage S2 built: combat, targeting, towers, 98-value ruleset from the game's files, 105 C++ tests, viewer v1 with a scenario library, the wave model note, the book, the sweep, audit A1, the S2 walkthrough. Continuous integration fixes written, not yet run. |
