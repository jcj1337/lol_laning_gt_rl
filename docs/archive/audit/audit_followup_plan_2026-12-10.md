# Audit follow-up: plan and predictions, 2026-12-10

*Written before any follow-up result existed. The [critical audit](critical_audit_2026-12-10.md) made claims on thin
evidence. This plan lists the ten tasks that test those claims, what we predict, and what each outcome would change.
Everything here is exploratory. Nothing is a registered study, and no result changes a registered M5 verdict.*

## 1. Rules of the run

- The scripts live in `runs/audit_2026-12-10/scripts/` and write only under `runs/audit_2026-12-10/`, which git
  ignores. No tracked file, record or existing checkpoint is changed.
- No `--confirm-*` flag is passed and no campaign stage of `experiments.m5` runs. The scripts import the project's
  functions.
- Comparisons use common random numbers with the seats swapped. The outcome is the earned-gold lead at turn 114 from
  the standard opening, with turn 94 beside it.
- Intervals are 95% t intervals over seeds where seeds are the units. Each table names its unit.
- A prediction below is a guess written down so that the result can contradict it.

## 2. Tasks, predictions and consequences

### Block A: evaluation and re-analysis, no training

| # | Task | Prediction | If the prediction holds | If it fails |
|---|---|---|---|---|
| 1 | Each of the 12 M5 finals at temperature 0.7, 0.5, 0.25 and 0 against itself at temperature 1. Each final against its attacker at both temperatures. The om against sp head to head with both at argmax. | Argmax leads the sampled self by +1 to +2.5 in every final. The attacker's lead against an argmax target shrinks by more than half. The sign of om − sp stays negative at argmax. | The agents are measurably off equilibrium. Evaluations need a stated temperature, and an entropy study is justified. | The audit's finding 2.2 shrinks to a property of two networks. |
| 2 | The om finals against the sp snapshot with the same self-play exposure (about 21.8M transitions). | om minus the matched snapshot lies between −0.25 and +0.1, so exposure explains at least half of the −0.44. | "Opponent modelling costs competence" is wrong as worded. The cost belongs to the smaller share of self-play. | The cost is a property of the package beyond exposure. |
| 3 | The om finals with the belief input held at its prior. | The gain against library styles drops by 1 to 4 gold of the +12. Nothing changes against competent opponents. | Most of the gain comes from the training mix, as in OM2. | A larger drop means the belief carries the exploitation. |
| 4 | The stored battery records as pooled equivalence tests per alternative. The battery on a random policy, an always-Shove script and an early snapshot. | Fewer than half of the alternatives are shown to be within 0.2. The always-Shove control fails wave management. At least one control passes at least two of the five behaviours. | "Holds" does not separate a good policy from a bad one, and the instrument needs a redesign. | The battery has more power than the audit claimed. |
| 5 | A cross-play matrix over 12 finals, 6 starting points and 12 attackers. | Several intransitive triples beyond 2 standard errors, each with an attacker in it. The meta-game equilibrium puts most of its weight on sp finals and attackers. | Head-to-head leads are not a ranking. "Competence" needs a population definition. | Strength is close to transitive, and the M5 comparisons stand as read. |
| 6 | The per-state Nash gap of `sp:0` and `om:0` on natural states, cross-fitted against selection bias. | A mean cross-fitted one-step deviation gain between 0.02 and 0.10 gold per state. Most of it comes from sharpening among the policy's own top actions, not from rare actions. | The distance from equilibrium is mostly the entropy tax. | A gain concentrated in rare actions points at missing strategies, a larger problem than temperature. |
| 7 | Solved restricted games and forced-action costs under ±25% changes of eight constants. Concession games with the Safe slope at zero. Ganks off. | At least two forced-action signs flip under a ±25% change. The weaker side's mass on standing back rises with the slope at zero. With ganks off, the cost of skipping Recall shrinks. | Several reported behaviours are properties of tuned constants. Those constants are the first candidates for a mechanical replacement. | The behaviours are robust to the constants, which strengthens the M4.5c findings. |
| 8 | A census of training data by turn and level. The hit rate of the lane-step cache under trained play. | Less than 20% of transitions before turn 94. A cache hit rate under 30%. | The game length is worth a pilot. The cache can go. | No action. |

### Block B: training pilots, three lineages each, 8,192,000 transitions per arm

| # | Task | Prediction | If the prediction holds | If it fails |
|---|---|---|---|---|
| 9 | Entropy coefficient stepped 0.03, 0.02, 0.01, 0 against a matched control at 0.03. | The annealed policy leads the control by +0.5 to +1.5 when both sample at temperature 1, and by less than 0.5 when both play argmax. Its self-sharpening gain falls below 0.5. | The entropy tax is removable by training. A registered study of the schedule is worth its compute. | Sharpening after training is as good as training sharp, and evaluation temperature is the only change needed. |
| 10 | Standard-start games of 160 turns against 512 turns. | A lead at turn 94 between 0 and +0.5 for the short games, with an interval that includes 0 at three seeds. | Not decisive at this size. A positive mean justifies a larger pilot. | A clear loss means late-game data helps lane play, and the 512-turn games stay. |

Three seeds give wide intervals. A pilot result means "worth a registered study" or "not worth one".

## 3. What the run does not do

- It produces no finding about laning and no claim about League.
- It does not test the critic's loss design (audit §2.7). That needs a change to the PPO loss, which is a design
  decision to take first.
- It does not replace an instrument of record. A result that matters gets a registered replication.

The results are reported in `audit_followup_results_2026-12-10.md` in this folder.
