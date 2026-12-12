# V2 handoff

Rewrite this page at the end of every V2 session. Keep it under one screen. A fresh session reads this page first.

Last updated: 2026-12-12, after the C++ repeat of the S0 spikes.

## Where we are

- The owner reviewed the specification, agreed with the direction, and chose **C++20 for the engine** in place of Rust (decision D-40).
- Stage S0 is under way. Its feasibility gates passed with a Rust toy in the morning and again with a C++ toy after the decision. The numbers and their limits are in [decisions.md](decisions.md) under "Measurements".
  - G0a: recurrent PPO trains at 97,600 samples per second on the RTX 3060 (gate 30,000). No engine is involved, so it was not repeated.
  - G0b: the C++ toy steps at 329,000 ticks per second on one core (gate 100,000). The Rust toy gave 314,000 in the same alternating runs.
  - G0c: the C++ toy's digests equal the recorded Rust digests over 30,000 ticks on Windows (Clang and the Microsoft compiler), Linux (GCC), Node and headless Edge.
  - Trainer and C++ toy in one loop: 90,200 samples per second, the same as with the Rust toy.
  - The tests pass under AddressSanitizer, UndefinedBehaviorSanitizer and ThreadSanitizer, and a canary shows the sanitizers catch deliberate errors.
- All V2 code is throwaway and lives in `v2/spikes/`: the C++ toy (`cpp/`), the Rust toy kept as the baseline (`rust/`), the spike page (`web/`) and the Python spike scripts. No game engine exists. Production code starts at S1 in `v2/engine/` and `v2/bindings/` (design.md §5.7) and never depends on `v2/spikes/`.
- [walkthroughs/s0_cpp.md](walkthroughs/s0_cpp.md) explains the C++ spike for the owner, with a reading order and six exercises.

## What V2 is, in four sentences

V2 is a real-time 2D simulator of a 1v1 mid lane with individually simulated minions, towers, projectiles and two identical mages. Agents control a champion through low-level commands, see a delayed and partial view of the game, and are rewarded only for the earned-gold difference. The engine is planned in C++20, with Python bindings through pybind11 for training and a WebAssembly build through Emscripten for a browser sandbox. The aim is to test whether laning strategies emerge when the simulator supplies only their causes.

## The environment on this machine

- Visual Studio Build Tools 2026: Microsoft C++ 19.51, CMake 4.3 and Ninja 1.13. None of them is on the default path.
- `C:\Users\light\.cache\lanesim-tools`: Clang 23.1.7 (a portable archive) and the Emscripten SDK 7.0.5. `emsdk/downloads` holds 700 MB of installers that can be deleted.
- `source v2/spikes/cpp/env.sh` in Git Bash puts all of these on the path and sets the variables the CMake presets read. C++ build output goes to `C:\Users\light\.cache\lanesim-build`, because the repository is inside a OneDrive folder.
- The V2 virtual environment is `C:\Users\light\.venvs\lanesim`: Python 3.13, PyTorch 2.14.1 with CUDA 13.0, NumPy, pybind11 3.1, maturin 1.16. Install PyTorch from `https://download.pytorch.org/whl/cu130` only. With PyPI as an extra index, pip picks a newer CPU build.
- Rust 1.100.1 through rustup, for the baseline toy only. Its workspace is `v2/spikes/rust`, and its build output goes to `C:\Users\light\.cache\lanesim-target` (set in the git-ignored `v2/spikes/rust/.cargo/config.toml`).
- Docker Desktop is installed. `v2/spikes/cpp/linux_checks.sh` uses it for GCC and ThreadSanitizer. Start it by hand first.
- `.gitattributes` fixes line endings for `v2/` and `artifacts/v2/` only. `core.longpaths` is on for this repository.
- In Git Bash on this machine, `python - <<EOF` hangs. Call an interpreter by its full path and pass a script file.

## Next task

1. Get the owner's answers under "Waiting on the owner".
2. Finish S0: continuous integration (not started; see O-20, and it needs a decision on V1's weight-pin tests, which are bound to this machine), the `v1-final` tag when the owner says so, and the mechanics dossier checks.
3. Start S1, the walking skeleton, in [roadmap.md](roadmap.md). Begin with the production CMake project and its presets, the sanitizer and lint jobs, and the packaging trial (scikit-build-core, D-42). The C++ toy shows the intended shape of the state, the phases, the tests and the build, and can be read as a model. Do not grow it into the engine.

## Waiting on the owner

- The recommendations that follow from the C++ decision: D-41 (Clang as the main compiler, the Microsoft compiler second), D-42 (pybind11 and scikit-build-core), D-43 (Emscripten behind a plain C interface), D-44 (the mandatory safety checks), D-45 (the thread pool), D-46 (spikes kept apart).
- O-20: where continuous integration runs, and whether it includes a Linux job. O-21: when the Rust toy is deleted.
- Review of [design.md](design.md), especially §4 (where the plan departs from the original proposal), §5.2 (the cost of C++ and what replaces the Rust compiler's checks) and §11 (exclusions).
- The questions in design.md §18. The two that matter most now: which strategies a 1v1 mid lane without a jungle really shows (O-17), and whether the trainer may be tested on single-agent tasks before the simulator is complete (D-35).
- A read of [reference_mechanics.md](reference_mechanics.md) for values that look wrong from experience, and the patch pin (D-14).
- Committing this session's work. The Rust files were moved with `git mv`, so the renames are staged. Nothing else is staged.

## Things a new session should know

- "V2" means this simulator. `GameConfig.v2()` in `lanegame` is an unrelated V1 preset.
- V2 stages are named S, R and X. V1 used M1 to M6.
- V2 code must not import `lanegame` or `experiments`. Do not install V2's packages into V1's `.venv`.
- The owner is learning C++. Write plain code, and explain new language features in each walkthrough.
- Never enable `-ffast-math` or `/fp:fast`, and never drop `-ffp-contract=off`. S0 showed that either breaks replay equality within 200 ticks.
- A check that reports "clean" needs a test that it can fail. The spike has a sanitizer canary and a lint probe for this reason.
- The values in reference_mechanics.md were extracted by a summarizing tool and have not been checked by eye.
- The owner's original brief for V2 was given in conversation and is not in the repository. decisions.md D-01 to D-12 and workflow.md are its record.
- The repository has no continuous integration yet.

## Recent sessions

| Date | What happened |
|---|---|
| 2026-12-12 | Planning. Wrote design, roadmap, decisions, architecture, workflow, reference mechanics and this page. Moved the V1 agent guide to `docs/agent_guide_v1.md` and shortened the root `CLAUDE.md`. Two independent reviews applied. |
| 2026-12-12 | S0 spikes. Created the V2 environment, installed Rust, and passed gates G0a, G0b and G0c. |
| 2026-12-12 | The owner chose C++20. Ported the engine spikes to C++, measured them against Rust, ran sanitizers and the float probe, wrote the C++ walkthrough, and updated design, architecture, roadmap, decisions and `CLAUDE.md`. Moved the Rust toy to `v2/spikes/rust`. |
