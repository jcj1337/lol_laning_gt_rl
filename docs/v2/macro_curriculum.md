# The macro curriculum

Status: written 2026-12-29. MC0 is built. MC1 has an exact study and a small learning pilot. MC2 to MC4 and MC6 have first scripted values ([macro_results.md](macro_results.md)). MC5 and MC7 are plans.

This page orders the macro questions from the simplest to the whole game. Each level is a **kind of situation that we evaluate, and never an action or a reward.** An agent is not told that it is "roaming" or "preparing an objective". It moves, attacks and spends time, and we look at what that earned.

The names start with MC, because V1 used M1 to M6 for its milestones, and F and E already name mechanical fidelity and strategic environment ([roadmap.md](roadmap.md)). All levels use the full map ([full_map.md](full_map.md)). A level that needs less switches parts off in the rules, such as one lane, no fog or no jungle.

## The levels

| Level | The question | What is scarce | Where the usual advice should fail | State |
|---|---|---|---|---|
| **MC0** | Does the map work? Ten champions, structures, camps, objectives, sight, an end | computation | not applicable | Built, tested and measured |
| **MC1** | One champion, several incomes: which first? | one champion's time | "Nearest camp first" when a deadline comes. "Clear the wave" when the wave is safe and the camp is large. | Exact for the first clear. Values for wave or camp, and for recalls. One learning pilot. |
| **MC2** | Is a wave worth pushing before an objective? | time before a known moment | When the objective is already there, or when the push cannot reach a tower | First values |
| **MC3** | What does it cost to leave a lane, and what does it cost not to answer? | presence in a lane | When the own wave is lost at the tower. When the target steps back in time. | First values |
| **MC4** | What is it worth to know where the enemy is? | sight, wards | When the ward costs more time than the knowledge saves | One pair of values with a known enemy. No study of wards or uncertainty yet. |
| **MC5** | Do several learners share work without being told to? | agreement | When the leader's plan is worse than five separate ones | Planned |
| **MC6** | Give up one thing for another across the map | bodies on each side | "Always contest" when two are missing | First values |
| **MC7** | The whole game | all of these | Any plan that does not end the game | Scripts play it. Nothing learned. |

## What each level needs before it counts as done

1. The situations and alternatives are written and committed before any value is computed. Each decision has at least two circumstances, one in which the usual advice should hold and one in which it should fail.
2. All alternatives begin from the same bytes, and several policies carry the game on (research_framework.md §3).
3. Values are read at several horizons, in more than one score, and for the decisions about objectives by the winner.
4. Regret of the usual advice, of simple rules and of a learned agent is reported against the best alternative we know, and exactly where a full enumeration is possible.
5. A learned agent is judged on starts it has not seen.

The names of strategies appear in the studies and documents. They never enter the engine, the observation or the action list.

## MC1 in detail: the first clear can be solved

One jungler, six camps, nobody else on the map. There are 720 orders, and `studies/rift_macro/routes.py` plays all of them in 20 seconds. 611 finish by 4:00.

- The fastest full clear is blue, gromp, wolves, raptors, red, krugs: 182.7 s, that is 3:03. The median order takes 3:42.
- Walking always to the nearest camp that is left, starting at the blue one, gives this same order.
- **With a deadline the answer changes.** A jungler that must be free at 1:45 does best with red and krugs, which are close together and pay well. At 2:00 it is raptors, red, krugs. Starting on the blue side costs up to 55 gold and XP at 3:00, and nothing from 3:15.
- A random order loses 155 to 290 at the same deadlines.

So the "best route" is a property of the next appointment and not of the jungle. This is the pattern we expect in the larger questions.

**The learning pilot** `studies/rift_pilot/next_camp.py` asks whether a learner finds such an allocation from the full map's observation. The jungler stands at a random place at 2:00, some camps are there, and it has two minutes. The exact best is known for each start.

It learns by PPO with a small network, is paid the difference in gold and XP, and is judged on 24 starts that it has not seen. The pass line, written before training: lose at most 5% of the best, and less than the rule "nearest camp first".

| Run, 8,000 episodes of two minutes | Lost against the exact best | Decisions | Training | |
|---|---:|---:|---:|---|
| Any order, the middle one | 16.6% | | | |
| Nearest camp first | 3.5% | | | |
| First run, with a fault in the starts | 53% | 192,000 | 175 s | miss |
| Starts corrected, a decision every 5 s | 60% | 192,000 | 131 s | miss |
| Starts corrected, **a decision lasts until the camp is gone** | **1.9%** | 69,000 | 113 s | **pass** |
| The same with a second seed | 1.9% | 70,000 | 116 s | pass |

*The fault.* The tool that removes a camp did not tell the team, so the learner saw every missing camp as present. The first policy walked one memorised route. Correcting it alone did not help, as we had expected.

*What helped* was the length of a decision. Reaching and clearing a camp takes three to five decisions of 5 s, and choosing the same camp that often in a row is rare by chance. With a held decision, one choice is one camp, and credit goes where it belongs. **A macro learner should decide when something has happened, and not on a clock.** This is the lesson for all later levels. The return and GAE have to count the length of each decision then (`lasting_gae` in the script).

*What it does not show.* The learner is better than the simple rule only on average (0.09 ± 0.23 and 0.09 ± 0.22 hundreds of gold). Looked at afterwards, the rule fails badly on three of the 24 starts, where it loses 19%, and there both seeds lose less than 1%. On the other starts the rule is slightly better. The script itself earns 10% more than the "best", because its choice is not limited to these six camps. And one jungler alone on an empty map is far from a game.

## The first learning experiments we propose

None of these has been run. The owner decides. Times are projections for one seed, from the 70,000 to 116,000 ticks a second that [rift_benchmark.md](rift_benchmark.md) measured for scripted games. How many games a learner needs is a guess, scaled up from the pilot. The rule of minimum necessary compute holds (D-120): a run stops when it passes.

| Order | Experiment | Learner | Reward | Pass line, to be fixed before | Size |
|---|---|---|---|---|---|
| 1 | **MC1, wave or camp.** One jungler or middle learns jobs, nine others are scripts. Starts from recorded games. | one seat, a job held until it is done or its reason is gone | gold and XP difference of its team, half-life 180 s | regret on held-out starts below that of the best simple rule | 20,000 games of 5 min, 26 to 43 min |
| 2 | **MC2, an objective in 90 seconds.** The same learner, from starts before a dragon. | one seat, then the four of the bottom half | the same, judged by the winner | the chosen alternative agrees with the branch values where those are stable | 20,000 games of 3 min, 16 to 26 min for one seat |
| 3 | **MC3 and MC6, one policy names the jobs of all five.** | five seats, one network with a role input, τ from 0.5 to 1 | the same | beats the script at even starts, and does not lose to the counter-scripts | 40,000 games of 5 min, 50 to 90 min |
| 4 | Orders instead of jobs for one seat, the rest scripted | flat PPO at 8 ticks | the same | keeps the value of experiment 1 | 20,000 games of 5 min, 35 to 50 min |

**Why jobs first.** A job such as "clear this camp" is carried out by a script. The learner then chooses among 29 things every few seconds, and not among orders four times a second. That keeps the macro question and drops most of the cost. What it gives up is that the learner can be no better than the hand that carries the job out. Experiment 4 measures how much that is.

## What is still missing for the later levels

- MC4 needs starts in which only the hidden enemy differs, so that the value of knowing can be computed as the gain of the best answer with sight over the best without.
- MC5 needs at least two learners on a team and a measure of who does what.
- Vision items, a control ward and a sweeper are not in the rules.
- The scripts play all sides alike. A second, different script is needed before a macro value can be called stable for more than this pair.
