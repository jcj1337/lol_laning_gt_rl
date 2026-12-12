# V2 handoff

Rewrite this page at the end of every V2 session. Keep it under one screen. A fresh session reads this page first.

Last updated: 2026-12-12, after the S0 spikes.

## Where we are

- Stage S0 is under way. Its three feasibility gates passed on this machine. The numbers and their limits are in [decisions.md](decisions.md) under "Measurements".
  - G0a: recurrent PPO trains at 97,600 samples per second on the RTX 3060 (gate 30,000).
  - G0b: a toy Rust scene steps at 319,000 ticks per second on one core (gate 100,000).
  - G0c: native, Node and headless Edge give identical state digests over 30,000 ticks.
  - Trainer and toy engine in one loop: 80,000 to 94,000 samples per second.
- All V2 code so far is throwaway spike code: `v2/crates/toy`, `v2/crates/toy-py`, `v2/crates/toy-wasm`, `v2/spikes/`. No game engine exists. The real crates of design.md §5.7 start at S1.
- The owner has not reviewed the plan. Every decision in decisions.md with status "recommended" awaits the owner.

## What V2 is, in four sentences

V2 is a real-time 2D simulator of a 1v1 mid lane with individually simulated minions, towers, projectiles and two identical mages. Agents control a champion through low-level commands, see a delayed and partial view of the game, and are rewarded only for the earned-gold difference. The engine is planned in Rust, with Python bindings for training and a WebAssembly build for a browser sandbox. The aim is to test whether laning strategies emerge when the simulator supplies only their causes.

## The environment on this machine

- Rust 1.100.1 through rustup, pinned in `v2/rust-toolchain.toml`, with clippy and the `wasm32-unknown-unknown` target. Cargo lives in `~/.cargo/bin`, which a shell opened before the install does not have on its path.
- The MSVC build tools (Visual Studio Build Tools 2026) and the Windows SDK were already installed.
- The V2 virtual environment is `C:\Users\light\.venvs\lanesim`: Python 3.13, PyTorch 2.14.1 with CUDA 13.0, NumPy, maturin 1.16. Install PyTorch from `https://download.pytorch.org/whl/cu130` only. With PyPI as an extra index, pip picks a newer CPU build.
- Build output goes to `C:\Users\light\.cache\lanesim-target`, set in the git-ignored `v2/.cargo/config.toml`, because the repository is inside a OneDrive folder.
- `.gitattributes` fixes line endings for `v2/` and `artifacts/v2/` only. `core.longpaths` is on for this repository.
- In Git Bash on this machine, `python - <<EOF` hangs. Call an interpreter by its full path and pass a script file.

## Next task

1. Get the owner's answers under "Waiting on the owner".
2. Finish S0: continuous integration (not started, and it needs a decision on V1's weight-pin tests, which are bound to this machine), the `v1-final` tag when the owner says so, and the mechanics dossier checks.
3. Start S1, the walking skeleton, in [roadmap.md](roadmap.md). The toy crate shows the intended shape of the state, the phases and the tests, and can be read as a model. Do not grow it into the engine.

## Waiting on the owner

- Review of [design.md](design.md), especially §4 (where the plan departs from the original proposal) and §11 (exclusions).
- The questions in design.md §18. The two that matter most now: which strategies a 1v1 mid lane without a jungle really shows (O-17), and whether the trainer may be tested on single-agent tasks before the simulator is complete (D-35).
- A read of [reference_mechanics.md](reference_mechanics.md) for values that look wrong from experience, and the patch pin (D-14).
- Committing the spike work, and saying when the V1 tree is ready for the `v1-final` tag.

## Things a new session should know

- "V2" means this simulator. `GameConfig.v2()` in `lanegame` is an unrelated V1 preset.
- V2 stages are named S, R and X. V1 used M1 to M6.
- V2 code must not import `lanegame` or `experiments`. Do not install V2's packages into V1's `.venv`.
- The values in reference_mechanics.md were extracted by a summarizing tool and have not been checked by eye.
- The owner's original brief for V2 was given in conversation and is not in the repository. decisions.md D-01 to D-12 and workflow.md are its record.
- Uncommitted V1 audit work (`docs/evidence.md`, `experiments/evidence/`, the 2026-12-10 audit) belongs to the owner. Leave it alone.
- The repository has no continuous integration yet.

## Recent sessions

| Date | What happened |
|---|---|
| 2026-12-12 | Planning. Wrote design, roadmap, decisions, architecture, workflow, reference mechanics and this page. Moved the V1 agent guide to `docs/agent_guide_v1.md` and shortened the root `CLAUDE.md`. Two independent reviews applied. |
| 2026-12-12 | S0 spikes. Created the V2 environment, installed Rust, and passed gates G0a, G0b and G0c. |
