# V2 handoff

Rewrite this page at the end of every V2 session. Keep it under one screen. A fresh session reads this page first.

Last updated: 2026-12-14, after stage S1 was built.

## Where we are

- **S1, the walking skeleton, is built and waits for the owner's review H1.** Do not start S2 before that review. The owner asked to inspect the viewer and the implementation first.
- The production engine is in `v2/engine/core` (C++20). Minion waves spawn on the reference schedule, walk the lane, pass through each other and are removed at the far end. Nothing fights. There are no towers, champions or gold.
- Around it: `data/ruleset.toml` (every constant, with provenance), snapshots with validated restore, state digests, a versioned replay format, the Python package `lanesim` (`pip install ./v2`), the browser module `lanesim.wasm`, and the viewer in `v2/viewer`.
- Every S1 check that can run on this machine passes: `v2/tools/accept_s1.sh` on Windows (five presets, lint, Python, replays across builds, the viewer in headless Edge) and `v2/tools/linux_checks.sh` in a container (GCC, ThreadSanitizer, the Python module under AddressSanitizer). Results are in [decisions.md](decisions.md) under "Measurements" and in `artifacts/v2/s1/`.
- [walkthroughs/s1.md](walkthroughs/s1.md) explains the stage for the owner, with a reading order and eight exercises.
- The work is on the branch `v2/s1`, uncommitted. The owner commits, merges and tags.

## What V2 is, in four sentences

V2 is a real-time 2D simulator of a 1v1 mid lane with individually simulated minions, towers, projectiles and two identical mages. Agents control a champion through low-level commands, see a delayed and partial view of the game, and are rewarded only for the earned-gold difference. The engine is C++20, with Python bindings through pybind11 for training and a WebAssembly build through Emscripten for a browser sandbox. The aim is to test whether laning strategies emerge when the simulator supplies only their causes.

## The environment on this machine

- Visual Studio Build Tools 2026 (Microsoft C++ 19.51, CMake 4.3, Ninja 1.13), Clang 23.1.7 and the Emscripten SDK 7.0.5 in `C:\Users\light\.cache\lanesim-tools`. None is on the default path.
- `source v2/env.sh` in Git Bash puts them on the path and sets what the presets and `pip` read. Build output goes to `C:\Users\light\.cache\lanesim-build\engine`, outside OneDrive. (`v2/spikes/cpp/env.sh` is the spikes' own copy.)
- The V2 virtual environment is `C:\Users\light\.venvs\lanesim`: Python 3.13, PyTorch 2.14.1 with CUDA 13.0, NumPy, pybind11 3.1, scikit-build-core, pytest. Install PyTorch from `https://download.pytorch.org/whl/cu130` only.
- Node 24 and npm 12 for the viewer. `v2/viewer/node_modules` is inside OneDrive, as V1's `web/node_modules` is.
- Docker Desktop, for the Linux checks. Start it by hand first.
- In Git Bash on this machine, `python - <<EOF` hangs. Write a script file and pass its path.

## Next task

1. The owner's review H1: run the viewer, step through ticks, read the state layout in the walkthrough, and answer the questions below.
2. Push the branch so that continuous integration runs for the first time, and fix what the first run finds (`.github/workflows/v2.yml`, `v1.yml`).
3. When the owner approves: merge `v2/s1`, tag `v2-s1`, and start S2 (waves and towers) with its wave model note and its calibration and validation lists, written before any value is tuned.

## Waiting on the owner

- **Review H1.** The state layout (D-47, D-48), the ruleset format (D-49), the time base (D-50), failure handling (D-51), the sandbox command and replay format (D-52), and the other S1 decisions D-53 to D-58.
- **Reference questions that need knowledge of the game:** the siege cadence after 14:00 (O-23), the schedule changes the ruleset does not model (O-24), when minion movement speed rises (O-25), the first siege wave (O-26), which radius separation uses (O-27).
- **Review H0 is still open.** The mechanics dossier is unverified, the patch pin D-14 is provisional, and the lane geometry is assumed (P-05).
- The viewer's look and controls. It is the base of the later demo, so say what should change.
- Committing this work, the first push, and the `v1-final` tag.
- V1 test problems found while preparing continuous integration: one test fails on this machine today because of line endings, and eight more will fail on a clean Linux checkout (decisions.md, S1 measurements). They touch V1 records, so nothing was changed.

## Things a new session should know

- "V2" means this simulator. `GameConfig.v2()` in `lanegame` is an unrelated V1 preset. V2 stages are named S, R and X.
- V2 code must not import `lanegame` or `experiments`. Do not install V2's packages into V1's `.venv`.
- Production code never includes, links or imports `v2/spikes/`.
- The owner is learning C++. Write plain code, and explain new language features in each walkthrough.
- Never enable `-ffast-math` or `/fp:fast`, and never drop `-ffp-contract=off`.
- A check that reports "clean" needs a test that it can fail: the safety canary, the lint probe, the mutation checks in the S1 walkthrough. At S1 the canary found that GCC's sanitizer skips float-to-integer overflow unless asked.
- The golden digests in `v2/engine/tests/test_golden.cpp` change only with a mechanics-version or ruleset change that has a decisions.md entry. S2 will change both, so it starts with that entry.
- V1 tests that depend on bit-identical PyTorch results carry the pytest marker `reference_machine`. A plain `pytest` still runs them.
- The values in reference_mechanics.md came through a summarizing tool. A second read at S1 agreed on the wave values (`artifacts/v2/s1/wiki_wave_values_2026-12-14.md`), and nobody has checked any value by eye.
- Continuous integration has never run. Its tools differ from the ones used here (GCC 14, the runner's clang-tidy).
- An independent review at the end of S1 found a real defect (the float guard did not cover game creation) that 39 passing tests had missed. Ask for one at the end of each stage.

## Recent sessions

| Date | What happened |
|---|---|
| 2026-12-12 | Planning. Wrote design, roadmap, decisions, architecture, workflow, reference mechanics and this page. |
| 2026-12-12 | S0 spikes. Created the V2 environment and passed gates G0a, G0b and G0c, first in Rust, then in C++ after the owner chose C++20. |
| 2026-12-14 | The owner agreed D-35 and D-41 to D-46 and answered O-20, O-21 and part of O-17. Stage S1 built and checked: engine core, ruleset, snapshots, replays, Python package, browser module, viewer, acceptance scripts, continuous integration workflows (unrun), and the S1 walkthrough. |
