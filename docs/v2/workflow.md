# Working on V2: the owner and the agents

Status: proposed, 2026-12-12.

V2 has two goals beyond the research. The owner wants to stay an active technical collaborator while agents write most of the code, and wants to learn the software engineering, simulation and reinforcement learning involved. This page is the working agreement that serves both. It is short on purpose. If a rule here costs more than it saves, change the rule.

## Which document to read

Read only what the task needs. The root `CLAUDE.md` holds this table in brief.

| Task | Read | Skip |
|---|---|---|
| Start any V2 session | [handoff.md](handoff.md), then the roadmap entry for the current stage | Everything in `docs/archive/` |
| Implement part of a stage | The stage in [roadmap.md](roadmap.md), the design sections it cites | The other stages |
| Change a game rule or a constant | [design.md](design.md) §3 and §15.4, [reference_mechanics.md](reference_mechanics.md), [decisions.md](decisions.md) | |
| Understand how the parts fit | [architecture.md](architecture.md) | |
| Work on training or evaluation | design.md §12 to §15, the stage in roadmap.md | The V1 trainer in `lanegame/rl`, unless porting a named piece |
| Ask why something is the way it is | decisions.md, then the design section it points to | |
| Work on V1 (the old game, its demo, its studies) | [../agent_guide_v1.md](../agent_guide_v1.md) | `docs/v2/` |
| Compare with what V1 found | [../findings.md](../findings.md), and the audit `docs/archive/audit/critical_audit_2026-12-10.md` | The per-study reports, unless a claim needs checking |

`docs/v2/` is the authority for V2. `docs/model.md`, `docs/findings.md` and `docs/methodology.md` are the authority for V1. `docs/archive/` is history and is never edited.

## Who decides what

```mermaid
flowchart LR
    subgraph Owner["The owner decides"]
        O1["What the game models<br/>and what it leaves out"]
        O2["Whether a mechanic matches the reference"]
        O3["Ruleset changes after a freeze"]
        O4["Research claims and pre-registrations"]
        O5["Compute budgets"]
    end
    subgraph Agent["Agents decide and report"]
        A1["Code structure inside a module"]
        A2["Tests, refactors, performance work"]
        A3["Tooling, CI, documentation upkeep"]
        A4["Provisional values, labelled as such"]
    end
    subgraph Review["An independent reviewer checks"]
        R1["Stage acceptance"]
        R2["Audits at S2, S5, R1, R3"]
        R3["Any result before it becomes a claim"]
    end
    Agent -->|"walkthrough, decision entries"| Owner
    Agent -->|"code and evidence"| Review
    Review -->|"findings, unedited"| Owner
```

**Agents work autonomously on routine engineering.** An agent does not ask before writing code, tests or documentation inside the current stage, before refactoring, or before fixing a bug it found. It records what it decided.

**Agents stop for the owner in four cases.** The root `CLAUDE.md` repeats this list.

1. A change to a frozen ruleset.
2. A compute run that needs a confirm flag, or any long training run.
3. A research claim, or a change to a pre-registration.
4. An action that is hard to undo: deleting records, rewriting history, publishing.

**Modelling decisions belong to the owner, but they do not stop the work.** When a question comes up mid-task about what to include, simplify or exclude, or whether behaviour matches the reference, the agent picks a provisional answer, labels the value `assumed` in the ruleset, adds an open question to decisions.md, and carries on. The owner settles it at the stage review.

**An independent reviewer** is an agent that starts with no context from the session that did the work. It gets the repository and a question. Its report goes to the owner as written.

## The rhythm of a stage

1. **Start.** The agent reads handoff.md and the stage entry, and says in a few lines what it will build first and how it will check it.
2. **Build.** Tests and the acceptance script come first. Work stays on the stage branch. The owner commits, or asks the agent to. The agent says when a coherent unit is ready to commit.
3. **Record.** Decisions go to decisions.md as they are made. Diagrams in architecture.md that the stage implements are updated and their status line changed.
4. **Walkthrough.** At the end of the stage the agent writes `docs/v2/walkthroughs/<stage>.md` using the template below.
5. **Review.** The owner does the stage's review from the roadmap. Findings become corrections, calibrations, simplifications or open questions.
6. **Close.** Acceptance criteria pass, the roadmap status changes, handoff.md is rewritten. The owner merges the branch and tags the stage, or asks the agent to.

Every session, whatever its length, ends by updating handoff.md.

## The walkthrough

One page per stage, written for the owner. It has six parts.

1. **What was built and how it works.** The mechanism, in plain words, with one diagram if it helps.
2. **Why this approach.** The alternatives considered and what decided between them.
3. **Where to look.** The five or so files and functions that matter most, with one line each on what to notice.
4. **Assumptions and limits.** What is assumed, simplified or untested.
5. **How to check it yourself.** Exact commands and what their output should show. Things to try in the viewer.
6. **Worth studying.** Two to four concepts the stage relied on, each with a sentence on why it mattered here and a pointer to a good source. The owner is learning C++ through this project, so each walkthrough also explains the C++ features the stage used for the first time, with examples from the stage's own code, and ends with a few short exercises. [walkthroughs/s0_cpp.md](walkthroughs/s0_cpp.md) is the model.

A walkthrough is not a changelog. If the owner could not explain the stage to someone else after reading it, it has failed.

## Decision records

Routine decisions get one row in decisions.md. A significant architectural or mathematical decision gets a full record there with five parts: the problem, the alternatives, the tradeoffs, the choice and its reason, the evidence. "Significant" means that reversing it later would cost more than a session, or that it changes what the research can claim.

## Audits

| When | Question | By |
|---|---|---|
| After S2 | Do the wave mechanics follow the dossier, and was any value tuned toward an outcome? | Independent agent |
| After S3, at the owner's request | Do the champion mechanics follow the decision log, does any rule read intent, and which rules survive mutation? | Independent agent |
| After S5, before any self-play on the lane | What could this simulator hand to an agent? | Independent agent |
| After R1 | Is the trainer correct, and is the feasibility estimate honest? | Independent agent |
| After R3, before any claim | Do the results support the claims? What else could explain them? | Independent agent, then the owner |

An audit reads code and records, reruns what it can, and separates what it verified from what it inferred. The audit of 2026-12-10 on V1 is the model.

## Keeping the documentation small

- One place per fact. design.md explains, decisions.md records status, roadmap.md orders, handoff.md says where we are. Link between them. Do not copy.
- Update a document in the same piece of work as the change it describes.
- A diagram that no longer matches the code is a bug. Fix it or delete it.
- No status reports, meeting notes or planning documents beyond the ones named here, unless the owner asks.
- Documents in `docs/` use "we" or impersonal phrasing.

## For the owner: how to stay in the loop cheaply

- Read handoff.md and the latest walkthrough. Together they take about ten minutes.
- At each stage review, use the viewer before reading code. Disagreements about behaviour are the most valuable input you can give.
- When an agent's explanation does not make sense, say so. An unclear walkthrough is a defect to fix.
- Scan the open questions in decisions.md now and then. They are the decisions waiting for you.
