# V2 handoff

Rewrite this page at the end of every V2 session. Keep it under one screen. A fresh session reads this page first.

Last updated: 2026-12-12, by the planning session.

## Where we are

- V2 is planned and not started. No V2 code exists. The directory `v2/` does not exist yet.
- The planning session wrote the documents in `docs/v2/`, and two independent agent reviews were applied to them. The owner has not reviewed them.
- Every decision in [decisions.md](decisions.md) with status "recommended" awaits the owner.
- Nothing from the planning session is committed. A fresh clone or a git worktree will not contain `docs/v2/` or the new root `CLAUDE.md` until the owner commits them.

## What V2 is, in four sentences

V2 is a real-time 2D simulator of a 1v1 mid lane with individually simulated minions, towers, projectiles and two identical mages. Agents control a champion through low-level commands, see a delayed and partial view of the game, and are rewarded only for the earned-gold difference. The engine is planned in Rust, with Python bindings for training and a WebAssembly build for a browser sandbox. The aim is to test whether laning strategies emerge when the simulator supplies only their causes.

## Next task

Stage S0 in [roadmap.md](roadmap.md), in this order.

1. Get the owner's answers to the questions under "Waiting on the owner". The spikes can start before the answers arrive.
2. Set up the environment (S0 deliverable 1). On 2026-12-12 the machine had Node 24 but no Rust toolchain and no maturin. The repository is inside a OneDrive folder, so the Rust build directory must be set outside it.
3. Run the GPU spike first (gate G0a). It tests the largest risk in the plan.
4. Create the `v2/` workspace, then run the engine, determinism and batching spikes (gates G0b, G0c).

## Waiting on the owner

- Review of [design.md](design.md), especially §4 (where the plan departs from the original proposal) and §11 (exclusions).
- The questions in design.md §18. The two that matter most now: which strategies a 1v1 mid lane without a jungle really shows (O-17), and whether the trainer may be tested on single-agent tasks before the simulator is complete (D-35).
- A read of [reference_mechanics.md](reference_mechanics.md) for values that look wrong from experience.
- Committing the planning documents, and saying when the V1 tree is ready for the `v1-final` tag.

## Things a new session should know

- "V2" means this simulator. `GameConfig.v2()` in `lanegame` is an unrelated V1 preset.
- V2 stages are named S, R and X. V1 used M1 to M6.
- V2 code must not import `lanegame` or `experiments`, and V2 gets its own virtual environment. V1's `.venv` has a CPU build of PyTorch that V1's weight pins depend on.
- The values in reference_mechanics.md were extracted by a summarizing tool and have not been checked by eye.
- The owner's original brief for V2 was given in conversation and is not in the repository. decisions.md D-01 to D-12 and workflow.md are its record.
- The working tree had uncommitted V1 audit work on 2026-12-12 (`docs/evidence.md`, `experiments/evidence/`, the 2026-12-10 audit). It belongs to the owner. Leave it alone.
- The repository has no continuous integration and no `.gitattributes` yet. Git on this machine converts line endings (`core.autocrlf`), which matters for anything hashed.

## Recent sessions

| Date | What happened |
|---|---|
| 2026-12-12 | Planning. Wrote design, roadmap, decisions, architecture, workflow, reference mechanics and this page. Moved the V1 agent guide to `docs/agent_guide_v1.md` and shortened the root `CLAUDE.md`. Two independent reviews applied. |
