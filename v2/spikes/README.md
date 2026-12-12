# V2 spikes

Everything in this directory is throwaway code from stage S0. It exists to answer feasibility questions, and its results are recorded in `docs/v2/decisions.md` under "Measurements". It is not the game engine.

**The rule.** Production code under `v2/` never includes, links or imports anything from `v2/spikes/`. The engine that starts at S1 may reuse ideas from here, rewritten in its own directories.

| Path | What it is |
|---|---|
| `cpp/` | The C++20 toy scene, its tests, benchmark, Python module and WebAssembly module. Explained in `docs/v2/walkthroughs/s0_cpp.md`. |
| `rust/` | The Rust toy scene from the first round of S0, kept as the baseline the C++ toy is compared with. |
| `web/` | A page and a Node script that load either WebAssembly build and print its replay digests. |
| `toy_backend.py` | Picks the Rust or the C++ Python module for the scripts below. |
| `batch_spike.py` | Steps many toy games from Python and measures the rate. |
| `gpu_ppo_spike.py` | Recurrent PPO on the GPU, alone or with a toy engine in the loop. |
| `compare_backends.py` | Checks that the two Python modules produce identical bytes. |

The commands are in the root `CLAUDE.md`.
