# Evidence: why we believe the game and the results

*Status: a summary of completed work. It adds no result. Every chart is drawn from a record that already exists in
`artifacts/`, by `python -m experiments.evidence figures`.*

The web demo shows one game at a time. This document is the faster check. It has seven charts, and each chart
answers one question of the form "does this part work the way we say it does?" Under each chart are the same five
lines:

- **Result** is what the chart shows, with its numbers.
- **Method** is how we got those numbers.
- **Why this method** is the reason we trust that method for that question.
- **Record** is the file the numbers come from and the command that rebuilds it.
- **Limit** is what the chart can't tell you.

[Findings](findings.md) has the full list of results and [methodology](methodology.md) the full description of the
instruments. Values are in the game's gold unit. One fresh minion wave fully collected is worth 1, and a self-play
agent earns about 0.4 per turn.

## 1. Three questions, three kinds of evidence

A claim such as "freezing works" hides three separate questions. Each needs its own method, because a method that
answers one of them says nothing about the others.

| question | method | why this method |
|---|---|---|
| Does the rule do what the [model](model.md) says? | Run the engine on a hand-built position with chance switched off. | The wave engine is deterministic. One run is the whole answer, so there is nothing to average and no statistics to argue about. |
| Does a trained agent use the rule because it pays? | Restore a game state, play it forward twice on the same random numbers, once with the agent's choice and once with a fixed alternative, and compare the gold. | Self-play return is zero by construction, and an action count shows what an agent does, not whether it was right. The paired difference isolates one decision. |
| Is a campaign result real? | Fix the endpoints and thresholds in a pre-registration before training, train six seed pairs, and report each seed. | The seed is the unit of evidence. Registration stops us from choosing the measure after seeing the data. |

Sections 2, 3 and 4 take the three questions in that order. Section 5 lists what none of the charts can show.

## 2. The rules do what the model says

### 2.1 The four wave actions move the wave by different amounts

![Wave advantage by wave action](../artifacts/evidence/fig1_wave_actions.png)

- **Result.** From an even start against an opponent on Last Hit, Last Hit and Thin keep the wave level for all 8
  turns. Slow Push builds a lead of 7 minion HP without a crash. Shove builds a lead of 19 by turn 5 and crashes
  into the enemy tower on turns 6 and 8. Over the 8 turns the gold difference is 0 for Last Hit and Thin, +0.79 for
  Slow Push and +0.14 for Shove.
- **Method.** The reference generator plays each action for 8 turns from the neutral start with no chance events
  and records the lane after every turn. The chart sums each side's minion HP on the lane.
- **Why this method.** The four actions are meant to differ in how hard they push. A fixed opponent and no chance
  leave the action as the only thing that varies. Thin equals Last Hit here because Thin adds damage only when the
  enemy wave is the stronger one ([model](model.md) §4.8).
- **Record.** `artifacts/reference/examples.json`, key `wave_actions`, rebuilt by
  `python -m experiments.reference examples`. `tests/test_reference_examples.py` pins the values. The model shows
  the same traces turn by turn in §4.9.
- **Limit.** One start position. The chart shows that the actions are ordered as designed, not which one is best.

### 2.2 A freeze holds against a passive opponent and breaks to a large enough Shove

![Freeze durability and the walk-up Shove](../artifacts/evidence/fig2_freeze_rules.png)

- **Result, left.** A scripted freezer on Thin + Hold keeps an enemy wave of 5 or 8 HP frozen for 18 or 20 of 40
  turns at every level tested. A 20-HP wave is too large to freeze early. It holds for 2 turns at levels 4 and 10,
  and for 24 turns at levels 16 and 18. Both champions have equal power.
- **Result, right.** One walk-up Shove breaks a freeze that is kept passively, except for the smallest wave against
  a breaker with wave capacity 5 or less. A freeze that the freezer guards with a trade survives while the breaker's
  capacity is 7 or less (level 7 or lower) and breaks from capacity 8 on, for all three wave sizes.
- **Method.** Both panels start from the same constructed freeze position: the freezer's 8-HP wave in its tower
  unit and the enemy wave one unit outside. The left panel plays 40 turns without chance. The right panel plays one
  turn under 200 random chance draws, and every cell came out as all 200 or none.
- **Why this method.** These are the two properties a freeze needs to be a strategy at all. It must last when
  nobody contests it, and the opponent must be able to end it at a price. A constructed position tests each
  property alone, which natural play never does.
- **Record.** `artifacts/reference/examples.json`, keys `freeze_hold` and `freeze_break`, same command and test as
  above. Model §4.8 states the rule.
- **Limit.** The right panel is also the reason freezes are weak in trained play. The guard only works through
  level 7, a window of 0.03% of self-play turns ([findings](findings.md) §5). The rule behaves as written. Whether
  the rule should let a freeze last longer is an open design question, not a bug.

## 3. Trained agents use the rules because they pay

### 3.1 No fixed alternative beats the trained agents in four of five behaviours, and freezing is the test that bad policies fail

![Strategic battery with controls](../artifacts/evidence/fig3_battery_verdicts.png)

- **Result.** A dot left of the dashed line means that the best fixed alternative gained less than 0.2 gold over
  the policy's own choice. All 12 final networks pass on wave management, freezing, trading and Recall timing.
  Concession under threat passes in 4 of 6 self-play seeds and 3 of 6 modelling seeds, which is below the 5 that
  count as a replication.
- **Result, controls.** The grey marks are three policies that should fail: uniform random play, a script that
  always Shoves, and a network after 28,672 training transitions. All three fail freezing, by +0.58 to +0.94. All
  three pass wave management and trading.
- **Method.** The strategic battery (M4.5c, re-run in M5 as S8). For each behaviour it collects states, natural
  ones from the policy's own games and constructed ones. In each state it compares the policy's choice with every
  fixed alternative over 50 turns on common random numbers. The control runs are task 4b of the audit follow-up of
  2026-12-10, with the same rule on 24 states per family.
- **Why this method.** "The agent starts a freeze 2.5 times per 100 turns" says nothing about whether freezing was right. "Forcing
  any other choice in those states loses gold" does. The controls answer the next question, whether the test can
  fail at all. A test that every policy passes carries no information.
- **Record.** `artifacts/m5/strategic_main.json` (summarized by `python -m experiments.m5 analyse` from the battery records; the
  battery itself needs the checkpoints) and
  `artifacts/audit_2026-12-10/t4b_summary.json`, a byte-identical copy of the audit run's summary. The reports are
  the [M5 final report](archive/m5/m5e_closeout_report.md) §4 and the
  [audit follow-up](archive/audit/audit_followup_results_2026-12-10.md), task 4.
- **Limit.** Read the rows differently. Freezing is the strongest row, because trained networks pass and every control
  fails. Wave management and trading are weak rows, since a random policy that loses to `sp:0` by 14.2 gold also
  passes them. Passing those two shows that the policy is consistent with its own later play, not that it is good.
  The self-play freezing dots also sit close to the line (three seeds within 0.03), and the controls are
  exploratory with one policy each.

### 3.2 In natural freeze states the agents already make the paying choice

![Freeze alternatives](../artifacts/evidence/fig4_freeze_alternatives.png)

- **Result.** In states where the agent holds a freeze (left) and in states where it is frozen on (middle), every
  alternative sits at or below zero. The best one is a one-turn guard at −0.07 ± 0.18 for self-play and a one-turn
  Shove at −0.04 ± 0.17. From the constructed freeze start (right) the picture changes. Guarding for one turn beats
  the self-play policy by +0.24 ± 0.13, and a guard plan beats the modelling policy by +0.53 ± 0.40, in 6 of 6 seeds
  each.
- **Method.** The same battery as §3.1, one point per alternative instead of the best one per behaviour. Points
  are means over six seeds with 95% intervals.
- **Why this method.** §3.1 reports only the worst case. This chart shows the whole menu, so you can see which
  alternative comes closest and that keeping, guarding, breaking, stepping back and recalling were all tried.
- **Record.** `artifacts/m5/strategic_main.json`, key `family_summary`, families `B_freeze`, `B_frozen` and
  `F_freeze_c`.
- **Limit.** The registered freezing verdict reads the two natural families only. The constructed family shows a
  real gap: placed in a textbook freeze, the agents defend it less than pays. Such positions are rare in their own
  games (§2.2), which is the likely reason, and that reading is an inference, not a measurement.

### 3.3 Plain statistics of self-play match the model's economy

![Self-play statistics](../artifacts/evidence/fig5_selfplay_statistics.png)

- **Result.** In 32 games of `sp:0` against itself, no wave action dominates: Last Hit 23%, Thin 20%, Slow Push
  22%, Shove 34%. Champions reach level 14 at turn 94 (median), which is the end of the lane phase. Income stays
  near 0.4 gold per turn through turn 300. Of earned gold, 95.6% is farm, 3.6% kills and 0.8% plates. A freeze
  episode starts 2.55 times per 100 seat-turns and lasts 1.94 turns on average, and 13% last four turns or more.
- **Method.** Counts over 32 seeded games of 1,000 turns with the M5 self-play final of seed 0 in both seats.
- **Why this method.** Counts are the cheapest check that the game is in the regime the model describes: the lane
  phase ends at the turn findings §5 reports, income matches the unit, and the action mix is not a single dominant
  action, as it was before the economic calibration (findings §3).
- **Record.** `artifacts/reference/selfplay.json`, rebuilt by `python -m experiments.reference selfplay`.
- **Limit.** Frequencies describe and never justify. No behaviour in findings rests on them. One network, seed 0.

## 4. The campaign results

### 4.1 Opponent modelling gains against scripted styles and loses against competent play, in every seed

![M5 endpoints](../artifacts/evidence/fig6_m5_endpoints.png)

- **Result.** Against scripted styles the modelling arm leads the self-play arm by +9.26 [+8.95, +9.56]. Against
  competent opponents it trails by −0.63 [−0.98, −0.27], and head to head by −0.44 [−0.72, −0.16]. All six seeds
  have the same sign in each panel. An attacker trained against one final leads it by +1.15 [+0.34, +1.96] for
  self-play and +2.96 [+0.32, +5.61] for modelling.
- **Method.** Six seed pairs, 32,768,000 transitions per run, both arms continued from the same starting network.
  The endpoints, the opponents, the turn-114 readout and the thresholds were frozen in the pre-registration before
  training. Each coloured dot is one seed. The black mark is the seed mean with its 95% t interval.
- **Why this method.** Two arms from one start separate the package from everything else. Seeds as units give an
  honest interval, since games within a seed are not independent. Registration fixed the classification rule first,
  so "pays at a competence cost" (outcome 2) was read off a table written before the data existed.
- **Record.** `artifacts/m5/analysis_main.json`, key `endpoints` (`P1`, `P2a`, `P2b`, `X_sp`, `X_om`), rebuilt by
  `python -m experiments.m5 analyse`. The pre-registration chain is `artifacts/m5/preregistration.json`. The
  critical audit recomputed all headline intervals from the per-seed values.
- **Limit.** An attacker's lead is a lower bound on exploitability from one attacker at a quarter of the budget.
  The difference between the arms' bounds is inconclusive (+1.81 [−0.56, +4.19]). The audit follow-up found no gap
  between the arms at matched self-play exposure (−0.10 [−0.59, +0.39], exploratory), so the cost may come from the
  training mix and not from the modelling.

### 4.2 Training was healthy, and self-play had not finished improving

![Learning curves](../artifacts/evidence/fig7_learning_curves.png)

- **Result.** Both arms rise through training against a fixed panel of five opponents. Self-play goes from +2.28 to
  +3.51 and modelling from +5.41 to +9.92. The final self-play networks beat their own 75% checkpoints by +0.59
  [+0.14, +1.05]. The modelling finals do not (−0.08 [−0.40, +0.24]).
- **Method.** Every 2,048,000 transitions each run's snapshot played the panel (`start:s`, `base:o`, `g_farm`,
  `g_shove`, `g_bully`). Lines are seed means and bands are 95% intervals.
- **Why this method.** Self-play return is always zero, so progress needs an outside yardstick that does not
  change. The monitor never selected a checkpoint and never fed an endpoint, so it could not bias the results.
- **Record.** `artifacts/m5/monitoring_main.json`, keys `curve_summary` and `convergence`.
- **Limit.** The gap between the two lines is not a strength comparison. Three panel members are scripted styles,
  and the modelling arm trains against such styles. The self-play arm was still improving when training stopped,
  which findings §7 lists as a limitation.

## 5. What these charts do not show

- **That the game resembles League.** No match data or human play was used. The rules were calibrated until
  scripted play and small solved games rewarded the intended strategies, so "Shove is used where it pays" is partly
  a calibration target that was met ([critical audit](archive/audit/critical_audit_2026-12-10.md) §2.1).
- **That the agents are near an equilibrium.** Every final loses to its own attacker (§4.1).
- **That every battery row is a quality test.** Freezing separates trained policies from controls. Wave management
  and trading do not (§3.1).
- **Concession under threat.** The weaker side does not learn to stand back. This behaviour replicates in neither
  arm.
- **Play against people.** It was never measured.

The audit follow-up of 2026-12-10 is exploratory and its review is open. Where this document cites it, the label
says so.

## 6. Rebuilding the charts

```bash
python -m experiments.evidence figures
```

The command reads only tracked records, runs in a few seconds and needs no checkpoint. It writes the seven PNG
files and `artifacts/evidence/figures.json`. That JSON file lists, for each chart, the SHA-256 of every record it
read and each number quoted above. `tests/test_evidence.py` fails when a record or a chart function changes
without the JSON file being rebuilt. A number added to this document should come from that file.
