# What is learned and what is scripted on the full map

Status: written 2026-12-29 for MC1 and MC2. The parts about our own experiments point to [mc1_mc2.md](mc1_mc2.md) and to its continuation, [mc1_mc2_more.md](mc1_mc2_more.md). The classification in section 3 is provisional and belongs to the owner.

The project's first purpose is to value macro decisions, so that a game that was played can be looked at afterwards: what else could have been done here, and what would it have been worth? This page asks which parts of play a learner has to find for that purpose, which parts may stay in scripts, and which arrangement of the two we should build on.

## 1. The short answer

1. **Script what is not under study.** Builds, purchases, ranks of the ability and walking around walls are scripted for good. They cost game time and gold as before, so the decisions that depend on them stay real.
2. **Learn allocation and timing.** What to do next, when to leave, when to go home, whether to be at an objective. No script may decide these for the learner's seat.
3. **Let the learner name jobs, and a script carry them out.** One learner among scripts is the arrangement for MC1 and MC2. We do not build a full hierarchy yet.
4. **Say what a job gives away.** A policy that chooses when to push shows timing. It does not show that it found out how pushing is done, because the script knew (section 5).
5. **Do not load the lane agents of F1 into the full map.** Their inputs, their timing and what they have seen all differ (section 6).

## 2. What OpenAI Five did

The source is the paper "Dota 2 with Large Scale Deep Reinforcement Learning" (arXiv:1912.06680). We checked each statement below against its text. "Not in the paper" means that we looked for it and did not find it.

| Topic | What they did | What they say about its effect | What we take from it |
|---|---|---|---|
| **Scripted actions** | Four stayed scripted to the end: the order of buying items, the order of learning abilities, which items stay in reserve, and the courier. | "While we believe the agent could ultimately perform better if these actions were not scripted, we achieved superhuman performance before doing so." | The same choice for builds and ranks, for the same reason: they are not what we ask about. |
| **Item builds** | One fixed order for each hero, changed at random in training by removing and inserting items. | It makes the policy robust to opponents with other items. A randomly picked team "is likely to perform worse". | Two builds for each role in a data file, one drawn for each place in the team. The policy sees what its next item still costs. We do not perturb them. |
| **From script to policy** | Buyback moved to the policy in the middle of training, with the share of games in which the policy decided raised step by step. | Without that, the policy's use of it was at first worse than the script, and the whole strategy adapted to the misuse. | A later step that hands a job's execution to a policy should mix the two and raise the share. |
| **Lane assignment** | Each hero gets a random set of lanes and pays 0.15 a second outside them. The policy sees its lanes. | Introduced against five heroes in one lane. The ablation "provided little benefit". Its length in a game is not in the paper. | We do not use it. It pays for a behaviour that we want to observe, and their own test does not support it. |
| **Randomized starts** | Level, experience, gold and attributes vary around the default. | They keep the agent from one repeated game. No sizes are given, and no ablation. | We go further, because our episodes are short: they begin from states of scripted games, with varied HP, waves, camps, times and deadlines. |
| **Roshan** | HP drawn between zero and the full value, 5 reward for the team, and his state in the observation. | It gives an early agent a chance to win against him. No ablation. | Nothing yet. Our scripts can kill a dragon, so chance finds it. We keep it as the first remedy if a learner never takes one. |
| **Shaped reward** | Gold, XP, HP, kills, deaths, last hits, towers and the win, by the difference of a score, zero-sum, and scaled by 0.6 for each ten minutes. | A win-only agent reached TrueSkill 155, against 100 for their scripted bot, and needed about seven to ten times as long as the shaped one (read from a plot). Its horizon was an hour instead of 180 s, so two things changed. | Gold and XP in scenarios without a winner. We measure what a dragon is worth instead of taking their weights ([mc1_mc2.md](mc1_mc2.md) §4). |
| **Team spirit** | From 0.3 up to 1 (0.8 in the rerun). | A lower value early helps learning. | One learner needs no blend of rewards for credit, but the choice between its own gain and the team's remains. MC1b trained both. |
| **Horizon** | From 60 s up to 840 s (180 s to 360 s in the rerun), raised in training. | Going on with a longer horizon helped an agent that was already good, up to 6 to 12 minutes. The paper does not claim it from scratch, and the rerun was better with 360 s. | Half-life 180 s for episodes of three minutes. |
| **Surgery** | The network was carried over when the observation, the actions or the game changed. New inputs start with zero weights. | It carried skill over each change. The rerun from scratch took about a fifth of the compute and won over 98% against the final agent. | Their method for changing a running project. At our run length, training again is cheaper than surgery. |
| **Hierarchy** | None. One policy, an order every fourth frame, five heroes with the same weights. | The paper does not discuss a hierarchy or a split of macro and micro. | We differ here, because of scale. |

**The scale is the reason for our difference.** Their training used 770 ± 50 PFlop/s-days. The baseline of their ablations needed about 2.8 billion time steps to reach their scripted opponent. We have 120 minutes on one desktop for MC1 and MC2 together. An agent that names jobs decides about 50 times less often than one that gives an order every 8 ticks (section 4).

**What the paper does not claim.** It does not say that the agents found lane pushing or Roshan without help. It credits neither the lane assignment nor the randomized Roshan with a measured gain. So we cite both as things they did, and not as things that were shown to help.

## 3. Who decides what

A: scripted for good. B: scripted for now, or helped along in a curriculum. C: must be learned, because it is what we ask about. D: arrangements to compare by experiment.

| Decision | Class | Today on the full map | Why |
|---|---|---|---|
| Which items, in which order | A | `rift_shop.cpp` follows a build from `rules.toml` whenever the champion can shop | An advisor for macro needs what gold buys and when, not the choice between two rods. |
| *When* to go home and buy | **C** | The learner's job "rest" | The price of a recall is macro. Gold in the purse, the price of the next item and what is missing are in the observation. |
| Ranks of the ability | A | Automatic by level | One ability, no choice |
| Walking around walls | A | The engine's shortest way | Not a decision |
| When to use Smite | B | The hand uses it on the largest monster when the hit pays | It becomes C when stealing an objective is under study. |
| Placing wards | B | The hand puts them down in passing | It becomes C at MC4. |
| Last hits, the Orb, dodging, trading in a lane | B | The hand | Learned once for one lane (F1). See section 6. |
| Whether to fight or step back when an enemy is near | B, **and a limit** | The hand compares strengths before it does any job | In MC2b the learner decides to be there. The script decides to fight. |
| The next camp, wave or lane | **C** | The learner's job | MC1 |
| Leaving a wave for an objective, and when | **C** | The learner's job | MC2 |
| Whether to wait for teammates at an objective | **C** | The script waits only where its own plan sends people. A learner's job never waits. | See section 5. |
| Helping another lane, answering a roam, invading | **C** | Jobs exist. Nobody trained on them. | MC3 and MC4 |
| What the other nine do | B | Four styles of script | One learner at a time keeps the credit clear. Class C at MC5. |
| Where an episode begins | B | States of scripted games with varied circumstances | A distribution of practice. It changes no rule. |
| Orders or jobs, how long a job lasts, what the list contains | **D** | Jobs held until they are done | Section 4. The comparison is written and was not run. |
| A learned hand under a job, starting with one lane | **D** | Not built | Section 6 |

## 4. Three arrangements

| | Flat: orders from one policy | Learned hierarchy | Jobs carried out by scripts |
|---|---|---|---|
| What decides | One network, an order every 8 ticks | A manager names goals, a worker learns to reach them | One network names a job when the last one is over |
| Decisions in three minutes | 675 | about 12 by the manager, 675 by the worker | about 12 |
| What it can find | Everything the rules allow | The same, if the worker is good | Allocation and timing. Never a better way to do a job. |
| How it fails | It has to learn walking and hitting before a macro question can arise. | Two learners change at once. A manager learns to avoid what its worker cannot do. Goals have to be designed, and they carry our ideas as jobs do. | It cannot leave the list of jobs. Its values belong to these scripts. |
| Cost for us | Not measured. The run was given up for lack of minutes (D-171). | Not measured. More than either of the others, because both parts train. | 15 minutes to pass three rules of thumb in MC1b, and to be level with a good rule in MC2 |
| Evidence we have | OpenAI Five at a scale that we cannot reach. In our lane, F0 and F1 learned from 73 million transitions. | None in this project | The pilot on six camps ([macro_curriculum.md](macro_curriculum.md)) and MC1 and MC2 |

**Recommendation.** Stay with jobs for macro questions. Replace one scripted hand at a time by a learned one, when a value is shown to depend on it. Such a replacement is the first piece of a hierarchy, and it can be tested alone: does the learned hand do the job better than the script from the same states? We do not train a manager and workers together before such a test has succeeded.

Whether the detour through jobs is needed at all is a question for an experiment. `mc1a.py --orders` gives the problem of MC1a, its starts, reward and network size to a learner that gives orders. It is written and was not run, so the case for jobs rests on the argument above. [mc1_mc2.md](mc1_mc2.md) §10 says what MC1 and MC2 add to it.

## 5. What the jobs give away

A job names a place or a unit and never a purpose. But the script behind it knows how the work is done, and in some cases this is more than execution.

| Job | What the script brings | What a policy with it can show | What it cannot show |
|---|---|---|---|
| Farm a lane | Where to stand, last hits, trading, stepping back when weak | That it spends its time in this lane now | That it learned to farm, to freeze or to give up a wave |
| Push a lane | Hitting every minion, using the Orb on the wave, following it to the tower | **When** pushing is worth its time | **How** a wave is pushed, or that pushing exists at all |
| Clear a camp | The way, the order of the monsters, Smite | Which camp and when, also as a trade against a wave | How a camp is cleared fast |
| Clear the dragon or the pit | The same, and staying in the pit | Being there, and at which moment | Grouping: see below |
| Hunt an enemy | The approach, the fight, not diving a tower | Whom and when to attack | How to catch or fight anybody |
| Rest | The way home, waiting until healed, shopping | When to go home | How to recall safely |

**One job did encode a tactic.** The script lets champions wait in front of the dragon until four of them are together. A learner that named this job would have appeared to group. The waiting is now part of the script's own plan (`Job::party`), and a learner's job does not have it. A learner that arrives alone starts alone.

**The list itself is a hint.** Farming and pushing are two jobs because we know that the difference matters. A learner that uses both at different moments shows that the moments differ. It does not show that the distinction would have been found. The full test is a policy with orders in the same situations. It is proposed in [mc1_mc2.md](mc1_mc2.md) §15.

**"Fights come before every job"** in `act`. The hand fights or flees by comparing strengths, whatever the job is. So no result of MC1 or MC2 is about the decision to fight.

## 6. Could the agents of F1 be reused?

They farm and trade in a single lane with orders every 4 ticks, so they are the natural candidates for a learned hand.

| | F1 agent | A seat on the full map | Consequence |
|---|---|---|---|
| Rules | Mechanics version 5. Later versions refuse its files. | Lane version 6 values with ten kits' shares, gear and mechanics version 3 of the map | Its values of damage and timing are only partly right. |
| Observation | 500 numbers, relative to one lane along x, 5 ticks old | 917 numbers in 15 sections, a turned map, not delayed | Every input has another meaning. An adapter would have to rebuild the lane's view from the map. That is possible for one lane. |
| Actions | 7 verbs with steps of 50 to 1,000 units, every 4 ticks | 10 verbs with steps of 150 to 4,000 units, every 8 ticks | Fine positioning, which last hits need, is missing in the map's action space. |
| Walking | One straight lane without walls | Walls, brush, bent side lanes | It never saw any of it. |
| What it met | One enemy, two towers a side, gold without a use | Two enemies in the bottom lane, junglers, a shop, sight | It never had a reason to leave. |

**We do not reuse the weights.** What we reuse is the method: the trainer's parts (`ReturnNormalizer`, GAE, the checks), evaluation from fixed starts, and the counterfactual tools.

**The cheapest useful test**, proposed and not run: an adapter for the middle lane alone, no jungler and no sight, and the question whether the F1 agent farms as well as the script's hand there. If it does not within one retraining of ten minutes, the lane's hand stays scripted.

## 7. What would change this recommendation

- A macro value changes its sign when another hand carries out the same job. Then the hand has to be learned or improved before the value is used.
- The learner with orders comes close to the learner with jobs at the same training time. Then jobs give away more than they save.
- A learner needs something that no job offers, such as standing between two places. Then the list grows by a place to be, not by a tactic.
