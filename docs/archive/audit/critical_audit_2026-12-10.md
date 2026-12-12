# Critical audit, 2026-12-10

*A read-only audit of the repository at commit `dbea191c`. It asks whether the research design is right, where the
[audit of 2026-10-22](repository_audit_2026-10-22.md) asked whether the code and the records are correct. Nothing in
the repository was changed during the audit. The follow-up experiments that test its claims are planned in
[audit_followup_plan_2026-12-10.md](audit_followup_plan_2026-12-10.md).*

## 1. How the audit was done

Four read-only passes ran in parallel, one each on the game model, the learning setup, the experimental evidence,
and the software architecture. Each pass read its files in full and ran short probes from scripts kept outside the
repository. A fifth reading covered the README, the design standard and the living summaries.

Every finding carries one of three labels:

- **Verified** means read in the code or a record, or recomputed from a record.
- **Measured** means measured during the audit with a new script, not with the project's instruments. A measured
  number is exploratory until an instrument of record reproduces it.
- **Inferred** means a reading of the evidence that no measurement supports yet.

One check came out clean. All M5 headline intervals recompute from the per-seed values in
`artifacts/m5/analysis_main.json`: P1 +9.26 [+8.95, +9.56], P2a −0.63 [−0.98, −0.27], P2b −0.44 [−0.72, −0.16],
S6 +1.81 [−0.56, +4.19]. The findings below concern what the numbers mean.

## 2. Findings, ranked by impact on the research

### 2.1 The headline claim is partly designed in, and nothing ties it to League

**The approach.** The README asks whether an RL agent can learn laning strategy "without being explicitly taught".
The reward is the gold difference and no strategy is scripted. The rules went through about 12 presets and about 30
rejected rules before `m45_calibrated()`.

**The problem (verified).**

- [design_philosophy.md](../../design_philosophy.md) §4 says that learned play "is never used to tune mechanics".
  [findings.md](../../findings.md) §3 records that the economy preset was adopted because it cut Shove from 70% to
  75% of PPO's play down to 31% to 34% in a two-seed pilot. M4.4b then compared three economies by PPO.
- Kill gold went from 0 to 0.5 because scripted play was "100% naive Hold", then to 2.0 because it "makes play
  state-dependent" ([history.md](../history.md) §3).
- "Shove is used where it pays" is therefore the calibration target, met. The audit found no behaviour that was
  predicted before it was observed and then confirmed. The one held-out behaviour, concession under threat, failed
  to replicate in both M5 arms.
- No match data and no human play was used anywhere, so "League-like" rests on the designer's judgment.

**What the record supports.** In this simulator, after calibration, self-play PPO is locally near-optimal against a
hand-written set of deviations, within the resolution of the battery (§2.4), and it is exploitable (§2.2).

**Alternatives.** Freeze the rules and pre-register behavioural predictions before training. Hold out one League
regularity that calibration never used. State the claim in its internal form in the README.

**How to decide.** Build a table from the archive with one row per reported behaviour: the date its incentive was
calibrated, and whether the evidence was scripted play, a solved restricted game or PPO output. No compute is
needed.

### 2.2 The agents are far from equilibrium, and the training method does not aim at one

**The approach.** Independent PPO with one network on both seats, 100% current-policy play, entropy coefficient 0.03
(`experiments/m46c/common.py`), and evaluation that samples at temperature 1 (`experiments/m5/players.py`).
Exploitability is probed by one attacker per target, started from the target's weights, at a quarter of the budget.

**The problem.**

- **Measured.** The `sp:0` final that plays the argmax of its own policy leads its sampled self by +1.97 ± 0.37 gold
  at turn 114 (300 seat-paired games, 95% interval over games). An M4.5c final gives +2.01 ± 0.42. At a Nash
  equilibrium every action in the support has equal value, so the gain would be zero.
- **Verified.** The trained attackers lead the self-play finals by +1.15 [+0.34, +1.96] and the modelling finals by
  +2.96 [+0.32, +5.61]. Both lower bounds exceed every effect that M5 calls material (0.25, −0.44, −0.63) and the
  battery's 0.2 margin.
- **Verified.** Policy entropy stays between 1.70 and 1.76 nats over about 17.6 legal actions for all 32.8M
  transitions of `sp/s0`. The bonus holds the entropy there.
- **Verified.** The record shows non-transitive results. The self-play attacker beats its target by +1.15, the
  target beats its starting point by about +0.9, and the attacker against the starting point is +0.03.
- **Inferred.** The attackers may mostly rediscover sharpening. The "restraint is the correct response" readings of
  M4.5c §9 describe a best response to an exploitable opponent, not to the game.

**The rationale and its limit.** The recipe follows OpenAI Five. Last-iterate policy-gradient self-play has no
convergence guarantee in zero-sum games. The guarantees belong to average-policy and regularised methods. The roadmap
dropped PSRO on cost, and no other equilibrium method or exploitability trend replaced it.

**Alternatives.** Anneal the entropy coefficient to zero. Report evaluations at a chosen temperature. Add a KL term
to a slowly updated reference policy (magnetic mirror descent, R-NaD). Distil the saved snapshots into an average
policy. Measure the per-state Nash gap, since the state is restorable and `lanegame/exact/matrix_game.py` solves the
stage game.

### 2.3 A lead cannot compound, so the game lacks the central phenomenon of laning

**The approach.** Farm pays for minion HP that dies within reach, whoever killed it
(`lanegame/engine/champions_m4.py`, the farm ledger near line 685). Spawns cap income at 0.5 per turn. The two
champions are identical and the start is symmetric. Power follows one saturating curve.

**The problem.**

- **Measured.** With 64 invested gold against 0, both sides choosing Last Hit and Hold for 100 turns without chance
  events, the reward is exactly 0.00. Shove against Last Hit gives +0.79 per 100 turns, against about 40 earned by
  each side. Power becomes gold only through kills and absence.
- **Inferred from the rules.** A power gap can only come from kills, at 7.1 per 1,000 turns. The rarity of gaps
  (0.07% to 0.37% of turns at ×1.25) and the weak late-game leads follow from the rules. The M4 closeout accepts
  both as limitations.
- **Measured.** Both champions reach the level cap by about turn 155. About 71% of a standard 512-turn game is
  played at the cap, and about 14% of all training transitions fall before turn 94. The agents train mostly on a
  stationary farming duel that League does not have.

**Alternatives.** A terminal payoff at lane exit. Income tied to the champion's own last hits. Asymmetric matchups
through the existing `skill_a` and `skill_b`. Games of about 160 turns. A randomised start distribution over level,
investment and HP. Each raises variance or snowball risk.

### 2.4 The strategic battery cannot resolve its own threshold

**The approach.** A behaviour holds for a seed when the largest point estimate of (alternative − policy) over a
family's alternatives is at most 0.2 (`experiments/m5/strategic.py`). It replicates when it holds in five of six
seeds.

**The problem (recomputed from `artifacts/m5/strategic_main.json`).**

- Over the 144 (final, family) cells, the 95% half-width of the best alternative has median 0.30.
- The alternative beats the policy on the point estimate in 66 of 144 cells.
- Freezing "replicates" in the self-play arm with per-seed gaps +0.19, +0.18, +0.17, +0.10, −0.03 and +0.08. The
  mean is +0.115 with t = 3.35, so the best alternative beats the policy on average.
- Two of ten arm verdicts flip under the rollout-only statistic.
- The test never asks whether the behaviour occurs. A policy that never freezes passes the freezing family if forced
  freezes do not pay.
- No policy known to lack the behaviours was ever run through the battery.
- The 0.2 margin has no stated derivation, and Q50 gives the critic a weight of about 0.61.

**Alternatives.** A pooled equivalence test per fixed alternative, an occurrence criterion, and a negative-control
policy.

### 2.5 Concession is priced by constants, and several rules pay by the name of the action

**The approach.** A player never picks a cell. Hold, Yield, Safe and Trade each map to a position. Safe collects at
`collect_safe` minus a slope per cell. Gank probability adds 0.02 for a Shove and a behaviour term of 0.03 for Trade
(`lanegame/engine/champions.py`, the gank block near line 275).

**The problem.**

- **Verified.** The gank terms read the chosen action. Principle 1 of the design standard forbids a rule that pays
  or penalises an action "because of what the action is called".
- **Verified in code, inferred as a cause.** Standing back one cell costs about 0.15 per turn on every turn. Staying
  costs about the same only on a turn when the opponent throws a Trade, and the trader pays for it. Standing forward
  without trading carries no threat. This matches the missing concession behaviour.
- **Measured.** Ganks cause 37% of champion damage in `sp:0` self-play, trades 48%, the tower 11% and minions 4%.
- **Verified.** The Ward loses by arithmetic on the constants. A ward saves about 0.14 and costs a turn of farm,
  about 0.4.
- **Verified.** The design standard names constants that stand in for consequences as unacceptable. The preset has
  about 30 of them, and the collection rates alone remove 13.1% of the ledger in learned lane play.

**Alternatives.** An explicit target cell as the position action. A sub-turn order in which position commits before
the trade. Ganks removed, or a hidden jungler that a ward reveals.

### 2.6 M5's competence cost is confounded with self-play exposure

**Verified in the training histories.** The modelling arm had 21.84M self-play transitions against 32.77M, 10,669
gradient updates against 8,000, and two extra inputs. [findings.md](../../findings.md) §9 lists three candidate
causes. Exposure and the update count are two more.

**Inferred.** Self-play was worth +1.03 per doubling in M4.5c. The exposure gap is about 0.3 doublings, so exposure
alone could explain about −0.3 of the −0.44.

**Verified.** OM2 ran the control that M5 dropped (the same mix with the belief held at the prior). Training against
the styles gave +5.1 of the +7.2, and the belief added +2.03 ± 1.72 with three seeds.

### 2.7 The critic is starved by the loss design

**Verified in the histories.** The reward scale is 0.1 and nothing normalises observations or returns. The value
term of the loss is about 0.003, against an entropy term near 0.05. The gradient norm exceeds the clip in 100% of
updates. Explained variance stays between 0.40 and 0.47 for all 32.8M transitions. The value clip never binds.

**Inferred.** This explains the critic's blindness to strength (M4.6e) more simply than the architecture does.
M4.6f started its separate critic from a copy of the shared trunk and NC1 kept the same loss weights, so neither
tested the loss design.

**Alternatives.** Return normalisation, a separate critic trained from scratch with its own optimiser, or an
antisymmetric critic, which the zero-sum identity V_A = −V_B allows.

### 2.8 The action space is mostly redundant

**Measured.** Last Hit, Thin and Slow Push give an identical next state and reward in 61% of 3,016 lane decisions,
and all four wave actions coincide in 30%. The archive quotes 68% to 77% for an earlier ruleset. The entropy bonus
is partly spent on duplicate codes, and the engine computes the correct Thin and Slow Push amounts for the agent.

### 2.9 The tower protects little

**Verified in `artifacts/reference/selfplay.json`.** In `sp:0` play, 64% of kills have the killer in the victim's
tower cell, 53% land on an interrupted Recall, and 44% of Recall attempts are interrupted. An uninterrupted Recall
costs about nothing. Health is a cheaply reset resource guarded by a guessing game under the tower, the reverse of
League.

### 2.10 Architecture and technical debt

All verified with import graphs, line traces and profiles.

- `experiments/m5` reaches 19 of the 24 other study packages through imports. Three import cycles exist, and 53% of
  the import statements in `experiments/` sit inside functions. M5's PPO hyperparameters live in
  `experiments/m46c/common.py`.
- `GameConfig` has 159 fields and 17 presets. Under random play on `m45_calibrated()`, 53% of the executable lines
  of eight engine and env modules never run. About 480 tests exercise superseded presets.
- `lanegame/engine/champions.py` is named as the M2 resolver and also holds `ChampState`, legality and the chance
  layout that the M4 path uses.
- The game loop is written at least nine times. One copy checks legality, and the resolver accepts illegal codes
  silently.
- `experiments/m43c/sequences.py` imports a package that no longer exists. Two entries of `lanegame.paths.relocated`
  point at files that do not exist.
- The engine runs between 2,200 and 3,500 turns per second per core, depending on the harness. That speed makes the
  equilibrium methods of §2.2 expensive.
- No CI, linter, type checker or dependency lock exists.
- The demo and its verification packages total about 11,400 lines, against 6,641 for the engine, the RL code and the
  opponent code.

### 2.11 Process

**Verified.** Seventeen archived documents still say "awaiting review" or "awaiting approval". The agent that ran
each study wrote its report. The economy, entropy 0.03, 100% self-play, γ 0.99, the shared critic and the 2 × 128
network each rest on one pilot that was never replicated.

## 3. Three different approaches worth more than incremental work

1. **A small champion game solved exactly.** Bucketed HP, two power levels and the Phase 1 lane, solved by value
   iteration with the existing LP. Only an exact solution separates "the rules do not reward a behaviour" from "PPO
   did not find it".
2. **Training that targets equilibrium**, in place of last-iterate self-play (§2.2).
3. **One clean ruleset.** A single-ruleset resolver for `m45_calibrated()`, tested differentially against
   `resolve_turn_m4`, then made fast. The audit estimates 700 to 900 lines, which is a guess.

## 4. Study guide

Each session takes one design decision. It has a reading, a question to answer in your own words, and something to
run.

| # | Decision | Read | Do |
|---|---|---|---|
| 1 | What the project claims | README, [design_philosophy.md](../../design_philosophy.md) | Write one falsifiable sentence the record supports. Build the calibration table of §2.1. |
| 2 | Equilibrium against best response | `lanegame/exact/solver.py`, [findings.md](../../findings.md) §1 | Solve a small horizon and compute the exploitability of one fixed style. |
| 3 | The reward and the economy | [model.md](../../model.md) §5 to §7 | Reproduce the 0.00 power test of §2.3. Decide whether you accept it. |
| 4 | Turn resolution | the docstring and `resolve_turn_m4` in `lanegame/engine/champions_m4.py` | Trace one landed trade and one evaded trade by hand. |
| 5 | Consequence against constant | `lanegame/engine/config.py` | Classify each constant of §2.5. Pick one to derive from mechanics. |
| 6 | PPO in continuing time | `lanegame/rl/ppo.py`, `lanegame/rl/shared.py` | Explain the truncation bootstrap, and what the reward scale does to the critic. |
| 7 | Entropy and temperature | the follow-up results for task 1 | Decide which temperature evaluations use. |
| 8 | How to read a counterfactual | `lanegame/diagnostics/branch.py`, the M4.5c report §5 | Redo one battery family as an equivalence test. |
| 9 | What M5 can say | the M5 pre-registration, [research_overview.md](../../research_overview.md) | Design the factorial that separates the ingredients of the package. |
| 10 | State distribution | the follow-up results for task 8 | Propose a start distribution. |
| 11 | Architecture | the 12 files from `GameConfig.m45_calibrated()` to `experiments/m5/train.py` | Decide whether superseded rulesets stay at HEAD. |
| 12 | Direction | this document §3 | Choose among the three approaches. |

The 12 files of session 11, in order: [model.md](../../model.md), `lanegame/engine/config.py`,
`lanegame/engine/champions.py` (only `ChampState`, legality and the chance layout), `lanegame/engine/mechanics.py`,
`lanegame/engine/champions_m4.py`, `lanegame/env/core.py`, `lanegame/env/observation_m4.py`, `lanegame/rl/ppo.py`
with `network.py`, `lanegame/rl/shared.py`, `experiments/m46c/common.py` with `experiments/m46c/train.py`,
`experiments/om2/collector.py` with `lanegame/opponent/belief.py`, and `experiments/m5/train.py`.
