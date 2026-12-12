# CLAUDE.md

Guidance for Claude Code in this repository. Keep this file short. It routes to the document a task needs.

## What this is

A research project that asks whether reinforcement learning agents rediscover League of Legends laning strategies
through self-play on an economic objective. It has two generations.

- **V1** (research complete): a turn-based abstract lane game. The `lanegame` library, the `experiments` studies, the
  web demo in `web/`. Results are in `docs/findings.md`. The owner still has a few open V1 items, listed in
  `docs/agent_guide_v1.md`.
- **V2** (planned, stage S0): a real-time 2D simulator with individually simulated minions and champions. Its engine
  will be C++20. Only throwaway feasibility code exists, in `v2/spikes/`. The plan is in `docs/v2/`.

"V2" always means the second-generation simulator. `GameConfig.v2()` is an unrelated V1 preset.

## Read this first, by task

| Task | Read |
|---|---|
| Any V2 work | `docs/v2/handoff.md`, then the current stage in `docs/v2/roadmap.md` |
| A V2 game rule or constant | `docs/v2/design.md` §3 and §15.4, `docs/v2/reference_mechanics.md`, `docs/v2/decisions.md` |
| How V2's parts fit together | `docs/v2/architecture.md` |
| How the C++ build, bindings and checks work | `docs/v2/walkthroughs/s0_cpp.md` |
| Why a V2 decision was made | `docs/v2/decisions.md` |
| How the owner and agents work together, walkthroughs, audits | `docs/v2/workflow.md` |
| Any V1 work (library, studies, demo, V1 docs) | `docs/agent_guide_v1.md`. Read it in full before changing V1. |
| What V1 found and where it fell short | `docs/findings.md`, `docs/archive/audit/critical_audit_2026-12-10.md` |

Do not read `docs/archive/` unless a task needs a specific historical report.

## Rules for the whole repository

- **Never pass a `--confirm-*` flag on your own initiative.** It means the owner approved a compute budget. Ask first.
- **Never edit anything in `docs/archive/`,** the V1 pre-registration documents, or a record under `artifacts/`.
  Corrections go into a later document.
- **Determinism is a tested contract** for both engines. No unseeded randomness. No randomness whose consumption
  depends on actions.
- **The owner commits, merges and tags.** Do so only when asked.
- Documents in `docs/` use "we" or impersonal phrasing, sentence-case headings, and plain words.
- Run commands from the repository root unless a document says otherwise.

## Rules for V1

- Never update a V1 digest pin to make a test pass. A failing pin is a regression.
- V1 terminology: the midpoint cell is "the lane", never "river". The reward term for a champion's death is "kills",
  never "bounty".
- Do not add fields, presets or flags to `lanegame` for V2's sake.

## Rules for V2

**Stop and ask the owner before:**

1. changing a frozen ruleset;
2. starting a long training run, or any run behind a confirm flag;
3. writing a research claim, or changing a pre-registration;
4. doing anything hard to undo: deleting records, rewriting history, publishing.

**Everything else is routine.** Write code, tests and documents for the current stage without asking. Record decisions
in `docs/v2/decisions.md` as you make them.

- Modelling decisions belong to the owner but do not stop work. Pick a provisional answer, label it `assumed`, add an
  open question to `docs/v2/decisions.md`, and continue.
- V2 code lives under `v2/`. Its Python package is `lanesim`, with its own virtual environment. It must not import
  `lanegame` or `experiments`. Do not install V2's packages into V1's `.venv`.
- The engine is C++20, built with CMake (decision D-40). `v2/spikes/` is throwaway feasibility code. Production code
  never includes, links or imports anything from it. Do not grow a spike into the engine.
- C++ rules (`docs/v2/design.md` §5.2 and §5.5):
  - Warnings are errors. A stage does not close until the tests pass in the sanitizer presets, natively and as
    WebAssembly, and the canary tests show the sanitizers are on.
  - Simulation code uses 32-bit floats with `+ - * /` and `sqrt` only. Never enable `-ffast-math` or `/fp:fast`, and
    never remove `-ffp-contract=off`. The clang-tidy lint bans the other math functions.
  - Owners are values and standard containers. No `new` or `delete` in engine code. No heap allocation in a tick.
  - The owner is learning C++. Prefer plain, readable code over templates and clever constructs, and explain new
    language features in the stage walkthrough.
- Game mechanics read physical state only. The engine has no concept of a strategy (freeze, slow push, zone).
- Every ruleset constant has a provenance class and a source. Calibrate only against low-level measurements of the
  reference game. Wave-level and strategy-level outcomes never set a value, whether they come from scripts or from
  trained agents (`docs/v2/design.md` §3).
- A V2 golden digest may be re-pinned only together with a mechanics-version or ruleset change that has an entry in
  `docs/v2/decisions.md`.
- In V2 documents, "the lane" is still the midpoint x = 0. The reference game's river and bounty system may be named
  when describing what V2 excludes.
- End every V2 session by rewriting `docs/v2/handoff.md`. End every stage with a walkthrough
  (`docs/v2/workflow.md`).
- Keep the diagrams in `docs/v2/architecture.md` in step with the code, including their status lines.

## Commands

V1 (venv in `.venv/`, Python 3.13, CPU torch):

```bash
pip install -e ".[test,rl,demo]"
python -m pytest                      # about 1,500 tests, 9 to 12 minutes
python -m pytest tests/test_m4_env.py::test_name
python -m lanegame.demo               # the web demo on 127.0.0.1:8765
```

V2 (venv in `C:\Users\light\.venvs\lanesim`, outside the repository; Python 3.13, CUDA torch). Only the S0 spikes
exist so far. The C++ tools are the Visual Studio build tools (Microsoft compiler, CMake, Ninja), Clang and the
Emscripten SDK, the last two in `C:\Users\light\.cache\lanesim-tools`. Run these in Git Bash. `env.sh` puts the tools
on the path and sets `LANESIM_PY`, `LANESIM_BUILD_ROOT` and `LANESIM_SITE`.

```bash
source v2/spikes/cpp/env.sh           # once per shell, from the repository root
cd v2/spikes/cpp
cmake --preset clang-release && cmake --build --preset clang-release && ctest --preset clang-release
# other presets: msvc-release, clang-hardened, clang-sanitize, wasm-release, wasm-sanitize
"$LANESIM_BUILD_ROOT/clang-release/toy_bench.exe"      # gate G0b, engine speed
cmake --install "$LANESIM_BUILD_ROOT/clang-release" --prefix "$LANESIM_SITE"   # the Python module, into the V2 venv
cp "$LANESIM_BUILD_ROOT/wasm-release/toy_cpp.wasm" ../web/ && node ../web/digests.mjs   # gate G0c digests
clang-tidy -p "$LANESIM_BUILD_ROOT/clang-release" toy/*.cpp apps/*.cpp tests/toy_tests.cpp py/module.cpp
cd ../../..
$LANESIM_PY v2/spikes/cpp/compare_native.py            # Rust and C++ benchmarks in alternation
$LANESIM_PY v2/spikes/compare_backends.py              # the two Python modules give identical bytes
$LANESIM_PY v2/spikes/batch_spike.py --backend cpp     # batched stepping from Python
$LANESIM_PY v2/spikes/gpu_ppo_spike.py                 # gate G0a; add --engine --backend cpp for the engine in the loop
python docs/v2/figures/make_figures.py   # regenerate the SVG figures of docs/v2/architecture.md
```

The Rust toy is kept as the comparison baseline (rustup, cargo in `~/.cargo/bin`):

```bash
cd v2/spikes/rust && cargo test -p toy --release
cd v2/spikes/rust && cargo run --release -p toy --features bench --bin toy-bench
cd v2/spikes/rust/crates/toy-py && maturin develop --release      # with VIRTUAL_ENV set to the V2 venv
```
