# The macro curriculum

Status: written 2026-12-29, brought up to date the same day after MC1 and MC2. MC0 is built. **MC1 and MC2 were run with learners and missed their pass lines** ([mc1_mc2.md](mc1_mc2.md)), and missed them again after 54 more minutes ([mc1_mc2_more.md](mc1_mc2_more.md)). MC3, MC4 and MC6 have first scripted values ([macro_results.md](macro_results.md)), and SEV1 added larger and confirmed ones for MC2, MC3 and MC4 ([sev1.md](sev1.md)). MC5 and MC7 are plans.

This page orders the macro questions from the simplest to the whole game. Each level is a **kind of situation that we evaluate, and never an action or a reward.** An agent is not told that it is "roaming" or "preparing an objective". It moves, attacks and spends time, and we look at what that earned.

The names start with MC, because V1 used M1 to M6 for its milestones, and F and E already name mechanical fidelity and strategic environment ([roadmap.md](roadmap.md)). All levels use the full map ([full_map.md](full_map.md)). A level that needs less switches parts off in the rules, such as one lane, no fog or no jungle.

## The levels

| Level | The question | What is scarce | Where the usual advice should fail | State |
|---|---|---|---|---|
| **MC0** | Does the map work? Ten champions, structures, camps, objectives, sight, an end | computation | not applicable | Built, tested and measured |
| **MC1** | One champion, several incomes: which first? | one champion's time | "Nearest camp first" when a deadline comes. "Clear the wave" when the wave is safe and the camp is large. | Exact for the first clear. A learner is as good as the best simple rule for the next camp (MC1a) and a little behind the script between camps, lanes and home (MC1b). |
| **MC2** | Is a wave worth pushing before an objective? | time before a known moment | When the objective is already there, or when the push cannot reach a tower | A learner found a part of conditional timing and is level with a good rule. Pushing first showed no gain, and SEV1 confirms that on new scenes. The likely cause is that nothing in the simulator rewards whoever arrives first. |
| **MC3** | What does it cost to leave a lane, and what does it cost not to answer? | presence in a lane | When the own wave is lost at the tower. When the target steps back in time. | A roam from mid does not pay, even with a sure kill, because leaving the lane costs more than one kill brings (SEV1). Not a question for a learner before that is understood (O-95). |
| **MC4** | What is it worth to know where the enemy is? | sight, wards | When the ward costs more time than the knowledge saves | The place of the enemy jungler decides an invasion (SEV1). A rule that stays out when the enemy is at its wolves gains 31 ±19 gold if it always knows, and 18 ±12 if it knows only what was shown. A ward that one places oneself costs more than it tells. |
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

One jungler, six camps, nobody else on the map. There are 720 orders, and `studies/rift_macro/routes.py` plays all of them in 20 seconds. 674 finish by 4:00. The numbers are those of mechanics version 3, in which the jungler clears faster than before (D-159). The learning pilot below ran under version 2.

- The fastest full clear is blue, gromp, wolves, raptors, red, krugs: 174.1 s, that is 2:54. The median order takes 3:36.
- Walking always to the nearest camp that is left, starting at the blue one, gives this same order.
- **With a deadline the answer changes.** A jungler that must be free at 1:45 does best with red and krugs, which are close together and pay well. At 2:00 it is raptors, red, krugs. At 2:15 it is blue, red, krugs. At 2:30 and 2:45 the best orders start at blue and leave out other camps for each deadline. From 3:00 on there is time for all six.
- **Following the fastest full clear without looking at the clock costs 15 to 55 gold and XP** at deadlines up to 2:45, and nothing from 3:00. The median order costs 55 to 193 up to 2:45 and 316 at 3:00.

So the "best route" depends on the next appointment, and not on the jungle alone. This is the pattern we expect in the larger questions.

**The learning pilot** `studies/rift_pilot/next_camp.py` asks whether a learner finds such an allocation from the full map's observation. The jungler stands at a random place at 2:00, some camps are there, and it has two minutes. The exact best is known for each start.

It learns by PPO with a small network, is paid the difference in gold and XP, and is judged on 24 starts that it was not trained on. The starts are not far from the training starts: 14 of the 24, and 75 of the 96 fresh ones below, share the set of camps and the place with one of them, and differ only by some hundred units of position. The pass line, written before training: lose at most 5% of the best, and less than the rule "nearest camp first".

| Run, 8,000 episodes of two minutes | Lost against the exact best | Decisions | Training | |
|---|---:|---:|---:|---|
| Any order, the middle one | 16.6% | | | |
| Nearest camp first | 3.5% | | | |
| First run, with a fault in the starts | 53% | 192,000 | 175 s | miss |
| Starts corrected, a decision every 5 s | 60% | 192,000 | 131 s | miss |
| Starts corrected, **a decision lasts until the camp is gone** | **1.9%** | 69,000 | 113 s | **pass** |
| The same with a second seed | 1.9% | 70,000 | 116 s | pass |

**Once more, on starts that no run had seen.** The four runs above used mechanics version 1 and were all judged on the same 24 starts. So we trained once more under version 2 and judged it on 96 other starts, with the pass line and the expectation written before.

| 96 fresh starts, mechanics version 2 | Lost against the exact best |
|---|---:|
| Any order, the middle one | 15.1% |
| Nearest camp first | 2.0% |
| Trained, a decision lasts until the camp is gone (68,000 decisions, 189 s on a busy machine) | **1.4%**, pass |

*The fault.* The tool that removes a camp did not tell the team, so the learner saw every missing camp as present. The first policy walked one memorised route (seen by hand, no record kept). Correcting it alone did not help, as we had expected.

*What helped in this task* was the length of a decision. Reaching and clearing a camp takes three to five decisions of 5 s, and choosing the same camp that often in a row is rare by chance. With a held decision, one choice is one camp. The return and GAE have to count the length of each decision then (`lasting_gae` in the script).

**We take this as the default for the next experiment, and not as a proven rule.** It is one toy task, and the run without holding had one seed. Holding also changes how much the learner explores and how far credit travels back, and we did not separate the three. A longer fixed interval was not tried.

*What it does not show.* **The learner is not shown to be better than the simple rule.** On the 96 fresh starts it is ahead by 4 ± 8 gold and XP. Looked at afterwards, the two fail in different places. The rule loses 16 to 21% on six starts, and the learner at most 2% there. The learner loses 6 to 17% on five others, and the rule at most 2% there. On the other 85 starts both are close to the best.

*Where it left its own registration.* The pilot was registered with one seed and no second run. The first run had a fault, and three more on the same 24 starts looked for the cause. The run on the 96 fresh starts is the one to quote. The script itself earns 10% more than the "best", because its choice is not limited to these six camps. And one jungler alone on an empty map is far from a game.

## The first learning experiments we proposed

**Experiments 1 and 2 were run on 2026-12-29,** with one seat each and other pass lines than this table names. The report is [mc1_mc2.md](mc1_mc2.md), and its section 15 has proposals. The ones that now come first are in [mc1_mc2_more.md](mc1_mc2_more.md) §9. A program for experiment 4 exists and was not run. The table stays as it was written before. Times are projections for one seed, from the 70,000 to 145,000 ticks a second that [rift_benchmark.md](rift_benchmark.md) measured for scripted games on all threads. How many games a learner needs is a guess, scaled up from the pilot. The rule of minimum necessary compute holds (D-120): a run stops when it passes.

| Order | Experiment | Learner | Reward | Pass line, to be fixed before | Size |
|---|---|---|---|---|---|
| 1 | **MC1, wave or camp.** One jungler or middle learns jobs, nine others are scripts. Starts from recorded games. | one seat, a job held until it is done or its reason is gone | gold and XP difference of its team, half-life 180 s | regret on held-out starts below that of the best simple rule | 20,000 games of 5 min, 21 to 43 min |
| 2 | **MC2, an objective in 90 seconds.** The same learner, from starts before a dragon. | one seat, then the four of the bottom half | the same with a half-life of 300 s, judged by the winner | the chosen alternative agrees with the branch values where those are stable | 20,000 games of 3 min, 12 to 26 min for one seat |
| 3 | **MC3 and MC6, one policy names the jobs of all five.** | five seats, one network with a role input, each seat paid for itself with a team spirit τ from 0.3 up to 1 | the same | beats the script at even starts, and does not lose to the counter-scripts | 40,000 games of 5 min, 41 to 86 min |
| 4 | Orders instead of jobs for one seat, the rest scripted | flat PPO at 8 ticks | the same | keeps the value of experiment 1 | 20,000 games of 5 min, 35 to 50 min |

**Why jobs first.** A job such as "clear this camp" is carried out by a script. The learner then chooses among 29 things when the last job is done, which is every few seconds to half a minute, and not among orders four times a second. That keeps the macro question and drops most of the cost. What it gives up is that the learner can be no better than the hand that carries the job out. Experiment 4 measures how much that is.

## What is still missing for the later levels

- MC4 has its starts since SEV1: the enemy jungler stands at one of three camps and its own script says where it goes next (`studies/sev1/targeted.py`, "tracking").
- MC5 needs at least two learners on a team and a measure of who does what.
- Every level needs to know how much of a gain a player could have known. For MC1 and MC2 this is measured, and it is little: 34 ±95 and 112 ±148 gold for one decision ([mc1_mc2_more.md](mc1_mc2_more.md) §6). We propose this check before any learner trains on a new level (O-91).
- Vision items, a control ward and a sweeper are not in the rules.
- Four styles of script exist since D-162. A macro value still holds only for the scripts that played it.
