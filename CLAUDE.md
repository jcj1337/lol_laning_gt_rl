# CLAUDE.md

Guidance for Claude Code in this repository. Keep this file short. It routes to the document a task needs.

## What this is

A research project that asks whether reinforcement learning agents rediscover League of Legends laning strategies
through self-play on an economic objective. It has two generations.

- **V1** (research complete): a turn-based abstract lane game. The `lanegame` library, the `experiments` studies, the
  web demo in `web/`. Results are in `docs/findings.md`. The owner still has a few open V1 items, listed in
  `docs/agent_guide_v1.md`.
- **V2** (on `main`: stages S0 to S3, F0, F1, F1.5 and the full map (E5), tag `milestone/full-map`. The owner accepted
  the full map for exploratory progression on 2026-12-29. Substantial training on it still needs the owner's approval):
  a real-time 2D simulator with individually simulated minions and champions. Its engine is C++20 in `v2/engine/`, with Python
  bindings, a WebAssembly build and a viewer. Minion waves fight each other and the towers, and two champions move,
  attack, cast one ability, farm, die, recall and buy items under human, scripted or learned control. `v2/engine/env` is the learning interface,
  `lanesim.rl` a first PPO trainer, and `v2/bench` the benchmark program. **The full map** in `v2/engine/rift` is a second
  world beside the lane: ten champions, three lanes, jungle, objectives, sight and a Nexus. Both share the text of the
  tick's phases as templates (D-147), and the lane's digests do not depend on it. It is at its own
  mechanics version 3, with 36 items. Scripts play it, and single champions among scripts learned to name jobs in MC1 and
  MC2 (174 training minutes in all, `docs/v2/mc1_mc2.md`, `docs/v2/mc1_mc2_more.md`). On the lane there is one ability (mechanics
  version 5) and there are eight items (version 6). Every learning run used one seed, and nothing has been compared with
  real play. Mechanical fidelity (F levels) and the strategic environment (E levels) advance independently (D-90, D-138). The primary
  objective is macro decision evaluation, and micro is kept only while its cost is proportionate (D-102).
  `v2/spikes/` holds the throwaway S0 feasibility code. The plan is in `docs/v2/`.

"V2" always means the second-generation simulator. `GameConfig.v2()` is an unrelated V1 preset.

## Read this first, by task

| Task | Read |
|---|---|
| Any V2 work | `docs/v2/handoff.md`, then the current stage in `docs/v2/roadmap.md` |
| A V2 game rule or constant | `docs/v2/design.md` §3 and §15.4, `docs/v2/reference_mechanics.md`, `docs/v2/decisions.md` |
| How V2's parts fit together | `docs/v2/architecture.md` |
| How the engine, its state and its tick work | `docs/v2/walkthroughs/s1.md`, then `s2.md` for combat and `s3.md` for champions |
| What the waves do without champions, and what was predicted | `docs/v2/wave_model.md`, `docs/v2/wave_results.md` |
| What the lane does with champions, and what was predicted | `docs/v2/lane_results.md` |
| What an agent sees and does, the F0 criteria, the benchmark protocol | `docs/v2/learning_interface.md` |
| The questions every stage answers, comparisons, when to continue, simplify or abandon a stage | `docs/v2/research_framework.md` |
| The F0 learning pilots, behaviour metrics and diagnostics | `docs/v2/f0_pilots.md` |
| The self-play runs of Checkpoint C, the kill rules, behaviours and exploits | `docs/v2/f0_selfplay.md` |
| How decisions are valued by branching a game, the F0 closeout, the proposed F1 | `docs/v2/f0_decisions.md` |
| What the first ability does to decisions, and the F1 learning pilot | `docs/v2/f1_orb.md` |
| What a shop does to decisions, and values across the stages | `docs/v2/f1_5_economy.md` |
| The full map: what is there, what is simpler, scripts, interface | `docs/v2/full_map.md`, sources in `docs/v2/rift_reference.md`, code in `docs/v2/walkthroughs/e5_full_map.md` |
| Rewards, potentials, team spirit, horizons | `docs/v2/rewards.md` |
| The macro curriculum MC0 to MC7 and the first learning experiments | `docs/v2/macro_curriculum.md` |
| Values of the first macro decisions | `docs/v2/macro_results.md` |
| MC1 and MC2 trained further, plans chosen by playing them out, why branches need new dice | `docs/v2/mc1_mc2_more.md` |
| MC1 and MC2 with learners: the report, what a dragon is worth, what is scripted and what is learned | `docs/v2/mc1_mc2.md`, `docs/v2/learning_architecture.md`, code in `docs/v2/walkthroughs/mc1_mc2.md` |
| Whether macro decisions matter in the simulator (SEV1), its deficiencies, which scenes suit a learner, how to branch a game | `docs/v2/sev1.md`, code and statistics in `docs/v2/walkthroughs/sev1.md` |
| How fast the full map is and what learning on it would cost | `docs/v2/rift_benchmark.md` |
| Rules of the S3 engine that a learning agent could exploit, and open owner decisions | `docs/v2/s3_closeout.md` |
| What is uncertain about minion targeting | `docs/v2/targeting_review.md` |
| How the learning interface, the trainer and the mathematics behind it work | `docs/v2/walkthroughs/f0.md` |
| How the ability, the areas and the items work in the engine | `docs/v2/walkthroughs/f1.md`, `docs/v2/walkthroughs/f1_5.md` |
| How a C++ build, bindings and sanitizers work in general | `docs/v2/walkthroughs/s0_cpp.md` |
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
2. starting a long training run, a full benchmark, or any run behind a confirm flag. Smoke runs are routine. An
   experiment above two hours per seed also needs a written justification (`docs/v2/research_framework.md` §1.1);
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
- A stage's acceptance script is what a reviewer reruns. The latest is `v2/tools/accept_full_map.sh`, which runs
  `accept_f0.sh`, and that runs `accept_s3.sh`. `--map` runs only the checks of the full map. Run it before saying that
  a change to the engine or the interface works.
- A rule in a shared phase changes both worlds and both mechanics versions. A rule of one world belongs in
  `core/lane_world.hpp` or `rift/rift_world.hpp`. What is hidden is decided only in `rift_vision.cpp`.
- Scripted play on the full map is a fixture. Whatever the scripts do is no finding.
- The learning interface lives in `v2/engine/env`, outside the core, and adds no order that executes a tactic. An
  observation holds no derived tactical feature. Speed and data are stated in simulation ticks, environment steps,
  agent transitions or game time, never in "samples" or "frames" (`docs/v2/learning_interface.md` §1).
- A learning experiment uses the minimum necessary compute (D-120): its budget is a ceiling, its competency criterion is
  written before it trains, it stops when it meets it, it starts with one seed, and a plateau is diagnosed before
  anything is extended. The final evaluation books stay unread until formal validation.
- A benchmark follows the protocol of `docs/v2/learning_interface.md` §9.2 and never touches another process.
- Scripted controllers live in `v2/engine/bots`, outside the core. Words such as last hit and push belong there and in
  the studies, never in `v2/engine/core`.
- The engine fails a game explicitly (`Failure` in `v2/engine/core/types.hpp`) when a rule cannot be carried out. It
  never drops an entity or a command silently.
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

V2 (venv in `C:\Users\light\.venvs\lanesim`, outside the repository; Python 3.13, CUDA torch). The C++ tools are the
Visual Studio build tools (Microsoft compiler, CMake, Ninja), Clang and the Emscripten SDK, the last two in
`C:\Users\light\.cache\lanesim-tools`. Run these in Git Bash. `v2/env.sh` puts the tools on the path and sets
`LANESIM_PY` and `LANESIM_BUILD_ROOT`.

```bash
source v2/env.sh                      # once per shell, from the repository root
bash v2/tools/accept_full_map.sh      # every check on Windows: accept_f0.sh (lane, learning interface, trainer), then the full map
cd v2
cmake --preset clang-release && cmake --build --preset clang-release && ctest --preset clang-release
# other presets: msvc-release, clang-sanitize, wasm-release, wasm-sanitize (and gcc-release, gcc-sanitize, gcc-tsan on Linux)
"$LANESIM_BUILD_ROOT/clang-release/engine/tests/lanesim_tests.exe" --test-case="*midpoint*"   # one C++ test
"$LANESIM_BUILD_ROOT/clang-release/lanesim_bench.exe" data/ruleset.toml                       # the speed baseline
"$LANESIM_PY" -m pip install ./ && "$LANESIM_PY" -m pytest      # the lanesim package and its tests, from v2/
"$LANESIM_PY" studies/s2_waves/run_book.py --check             # the wave scenarios still measure what is on record
"$LANESIM_PY" studies/s3_lane/run_lane_book.py                 # the scenarios with champions: results and the viewer's library
"$LANESIM_PY" studies/f0_pilots/build_books.py                 # the start books of the pilots, into runs/v2/f0_pilots/books
"$LANESIM_PY" studies/f1_orb/run.py --help                      # the scripted values of F1. f1_5_economy/run.py does the same for the shop.
"$LANESIM_BUILD_ROOT/clang-release/lanesim_rift.exe" play data 1 60 game.rift   # a scripted game on the full map as a replay
"$LANESIM_PY" studies/rift_map/make_replays.py                  # the full map's replays for the viewer, then open /rift.html
"$LANESIM_PY" studies/rift_macro/run.py                         # values of the macro decisions, about 13 minutes. --read shows the last ones.
"$LANESIM_PY" studies/rift_learning/ledger.py                   # MC1 and MC2: the training minutes spent. Each program there says how it runs.
"$LANESIM_PY" studies/sev1/study.py read invade --book confirm   # SEV1: a book of branched games. compute.py shows the minutes spent.
"$LANESIM_PY" bench/f0_bench.py plan                           # what a full benchmark run would do and take. Runs nothing.
"$LANESIM_PY" bench/f0_bench.py all --smoke                    # smoke size, needs lanesim_env_bench from clang-release. A full run needs the owner's approval.
"$LANESIM_PY" -m lanesim.rl.train --help                       # the PPO trainer. Runs above 200,000 agent transitions need --confirm-long-run.
cd viewer && npm install && npm run sync && npm run dev          # the viewer; sync copies the module built by wasm-release
```

The Linux checks (GCC, ThreadSanitizer, the Python module under AddressSanitizer) run in a container. The command is
at the top of `v2/tools/linux_checks.sh`, and Docker Desktop must be started first.

The S0 spikes have their own build in `v2/spikes/cpp`, with its own `env.sh`:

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
