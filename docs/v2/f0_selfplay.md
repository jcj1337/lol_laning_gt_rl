# F0 Checkpoint C: minimal competitive self-play

Status: done on 2026-12-28, waiting for the owner's review. Sections 1 to 5 and 6.2 were written before the runs they describe. One training seed. **It supports no research claim.**

**The answer in short.**

- **From scratch, self-play learned to survive and not to farm.** We paused it after 41 million agent transitions.
- **From the farming agent of B2, it met criterion C1** in 12 minutes of training: ahead of all four scripted controllers at two evaluations in a row. The margin is thin.
- **It farms better than the agent it came from.** We saw no denial, no trading on last hits, no wave control and no recall. There is a first sign that it attacks when fewer minions would answer.
- **No exploit of the simulator carries the result.** Its kills on the pusher come from a weakness of that script.
- **We recommend no more F0 training, a small Checkpoint D, and F1 after it.**

The question is whether learned mechanical execution can live beside competitive decisions at a reasonable cost. We do not try to solve the basic-attack lane.

## 1. Mechanical readiness

The scripts are `v2/studies/f0_selfplay/readiness.py`. It repeats two known exploits at the timing an agent has: an order every 4 ticks, from a view 5 ticks old. The closeout had measured them with scripts that act on every tick. All numbers are measured unless they say otherwise.

| Rule | What we found | Decision (D-131) |
|---|---|---|
| **Kill gold and experience** (O-58) | A kill paid nothing, and a death below 84% HP at level 1 returned a champion to full HP sooner than a recall. | **Built and on.** The owner approved the reference rules. |
| **Tower targeting** (O-56) | An attacker fires at a champion under its tower, steps out while the missile flies, and is never targeted. The victim loses 610 HP and dies, the attacker loses 0. An agent's timing is enough for it. | **Rule kept**, on the owner's decision. The tower has no memory. We count these hits in every reading. |
| **Tower windup** (O-51) | A tower that turns in a windup starts a new one, 167 ms. | Kept. The tower tests below show that this time does not matter here. |
| **Minion attack that is given up** (O-53) | An agent dodges a caster this way only within about 5 units of the edge of its reach. Deeper inside it loses 56 to 121 HP in 20 s. | Kept, on the owner's decision |

### 1.1 Why a champion can be hit under its tower for free

The owner asked whether a wrong tower time causes it. We changed one time at a time. The attacker steps out right after it fires. Each cell is the HP lost in 25 s by the victim and by the attacker, over the four phases of the decision interval. The tower always has a minion to shoot.

| Changed | 5 units inside the tower's reach | 60 | 100 | 150 | 200 | 300 |
|---|---|---|---|---|---|---|
| Nothing | 610 / 0 | 610 / 0 | 611 / 0 | 604 / 0 | 259 to 561 / 0 to 593 | 86 / 586 |
| Tower windup 1 ms | 610 / 0 | 610 / 0 | 611 / 0 | 604 / 146 to 291 | 561 / 509 to 610 | 86 / 586 |
| Tower attack period 300 ms | 610 / 0 | 610 / 0 | 611 / 0 | 604 / 0 | 129 / 588 | 43 / 584 |
| Both | 610 / 0 | 610 / 0 | 611 / 0 | 259 to 345 / 594 to 599 | 86 to 129 / 586 to 588 | 43 / 584 |
| Champion missile 20 times faster | 610 / 0 | 610 / 437 | 345 / 595 | 259 to 345 / 594 to 599 | 216 / 593 | 86 to 129 / 586 |

- **No tower time causes it.** Up to 100 units inside, the tower never takes the attacker as a target, so its windup and its timer never matter.
- **The flight of the champion's missile does.** It takes 378 ms from full range, and the attacker walks 125 units in that time. The tower turns when the damage lands, as the wiki states, and by then the attacker has left.
- **Every number in that chain comes from the reference:** the range of 550, the missile speed of 1800, the walking speed of 330 and the rule that damage calls the tower. We conclude that this is harassment with correct timing, and not a defect. The victim in this test never moves.
- One part is `assumed`: that a tower's range is measured to the edge of its target.

Three C++ tests hold the owner's statements: a champion that leaves before the shot avoids it, a shot that was fired lands, and coming back does not call the tower again until there is new damage.

### 1.2 The kill rules

| Rule | Value | Provenance |
|---|---|---|
| Gold | 300, and 10 more for each level of the victim above 6 (420 at 18) | `reference`, wiki |
| Who gets it | The enemy champion, if it damaged the victim in the last 15 s, whoever dealt the last blow, at any distance and even when dead | `reference`. That a dead champion is paid is `assumed`. |
| Execution, a death without that credit | No gold | `reference` |
| Experience | 42 at a level 1 victim to 990 at level 18 | Levels 1, 2 and 18 `reference`. The 15 values between are `assumed`: we recalled them, and the page gives only the ends. |
| Difference in levels | 20% less or more per level beyond the first, at most 60% less | `reference` |
| Who gets the experience | The credited champion at any distance, and any living enemy champion within 1600, executions included | `reference` |

Bounties, the lower gold for repeated deaths and assists are left out. The reward formula did not change: kill gold is earned gold, so a kill is worth 3.0, and a full early wave without a siege minion 1.02. At level 1 a kill pays 2.9 waves of gold but only 0.2 waves of experience.

With the credit time and all amounts at zero, the engine reproduced all 33 recorded scenarios of the wave book and the lane book. With the rules on, two scenarios changed: a tower kill now pays 42 experience to a champion nearby, and so does a death to minions.

**What stays open.** A death to minions or a tower, with no champion hit in the last 15 s, still costs only time. The reference has the same rule. We measure how often agents use it.

## 2. The experiment, fixed before it ran

| | |
|---|---|
| Question | Does one shared policy in both seats become competent at the lane against an opponent that acts? |
| Run | One seed, from scratch. Recurrent actor and critic of width 128, 1,024 games, rollout 128, half-life 60 s, decisions every 4 ticks from a view 5 ticks old. |
| Opponents | 75% of the games against itself, 25% against the timed last-hitter and the timed pusher |
| Ceiling | 30 minutes of training, 34 with evaluations, everyday profile (4 threads) |
| Evaluation | Every 20 million agent transitions: greedy and sampled, 40 starts against each of the four timed controllers |
| Success, C1 | The lower end of the 95% interval of the earned-gold lead is above zero against **each** of the four controllers, at two evaluations in a row |
| Pause | Past half of the ceiling, when the worst of the four lower ends gained less than 50 gold per 10 minutes over a quarter of the ceiling (`assumed`) |

A failure to beat every controller is not by itself evidence against feasibility. The owner said so before the run.

## 3. The start books

`v2/studies/f0_selfplay/build_books.py` writes them.

| Book | Starts | Use |
|---|---|---|
| Training | 64 at 0:00, 64 in the empty lane before the waves meet, 64 at a fight | Every training episode |
| Stopping | 40: 4 at 0:00, 12 in the empty lane, 24 at a fight | The learning curve and every reading in this document |
| Final | 40 of the same kinds from other moments | **Nothing has played it.** |

A fight is uneven on purpose: up to 3 minions taken from one side, levels that differ by up to one, and 40% to 100% HP for each champion. In the two held-out books every start is followed by its mirror image, so half of the starts favour each seat, and two equal players have an expected lead of zero.

## 4. Step 0: what the farming agent of B2 is worth against an opponent

It learned alone, against an idle opponent, before kill gold existed. Nothing was trained for this. `panel.py`, 40 starts each, greedy. The lead is gold per 10 minutes with a 95% interval.

| Player | Still | Passive | Last-hitter | Pusher |
|---|---|---|---|---|
| P1b agent | 956 ± 38 | 913 ± 42 | **78 ± 55** | **−115 ± 44** |
| Untrained policy | 16 ± 20 | 1 ± 1 | −900 ± 43 | −800 ± 37 |
| Uniform random policy | 9 ± 15 | 4 ± 3 | −831 ± 40 | −709 ± 47 |

- **Farming alone nearly meets C1.** The P1b agent beats three of the four controllers. It has never seen an opponent that acts.
- **Only the pusher separates the two.** Against it the agent earns 696 gold and not 960, because the pusher drives the wave to the agent's tower.
- C1 against the scripted controllers is therefore a test of competence, and a weak test of competition.

## 5. How the behaviour is read

`record.py` plays any two players and keeps the true state of every tick. `behaviour.py` turns it into ratios of sums over games, each with a bootstrap interval over games. A rate with under 60 s of exposure or fewer than 10 contributing games reads "not estimable".

- **Opponents.** Each player meets its own frozen copy, the timed last-hitter, the timed pusher and an idle champion.
- **Control.** The scripted controllers never attack a champion, so their rates of attacks on one must be zero, and they are.
- **Replays.** `export_replays.py` finds the engine commands of a recorded game and writes a file for the viewer. It accepts a command only when the engine's whole state then equals the recorded one.

## 6. The first run learned to survive and not to farm

It was paused by hand at iteration 178, after 40.8 million agent transitions, 7.4 minutes of training and 1.2 minutes of evaluation. The automatic pause could not act before half of the ceiling. We did not wait for it, because the self-play games had shown no gold for 160 iterations.

| Evaluation | Transitions | Lead against still, passive, last-hitter, pusher | Creep score | Deaths per game |
|---|---|---|---|---|
| 1 | 20 million | 0, 0, −842, −810 | 0 | 1.2 to 3.5 |
| 2 | 40 million | 0, 0, −916, −858 | 0 | 0 |

### 6.1 Why

We played the saved policies against themselves on the stopping starts, sampled as in training, and trained nothing. The scripts are `exposure.py`, `attacks.py` and `first_signal.py`.

| First 300 s of a game | Untrained | Iteration 87 | Iteration 174 | P1b agent |
|---|---|---|---|---|
| Seconds per minute with a killable minion in reach | 2.8 | 0.6 | 3.7 | 7.4 |
| Attacks on minions per minute | 2.1 | 0.6 | 1.0 | 13.6 |
| Share of that time with an attack order | 27% | 33% | 13% | 72% |
| Last hits per minute | 0.014 | 0 | 0.0025 | 4.3 |

1. **There is little to learn farming from.** In four samples of 64 opening fights of 40 s, the untrained policy made 16 last hits and 16 champion kills. A kill pays 3.0 and a last hit about 0.17, so last hits were about 5% of the reward.
2. **It first left the lane.** By iteration 87 it stood near its base after the first two minutes. Episodes of ten minutes then hold almost no time near a wave. The P1b run restarted at a fight every 40 s and always had 3 to 15 seconds per minute with a chance.
3. **It then came back and no longer attacked.** By iteration 174 it stood near the wave and almost never died. It took one last hit in 400 minutes of play.

This describes what happened. We did not isolate how much of it comes from the rare last hits, from the kill reward or from the long episodes. Each needs its own training run.

### 6.2 The second run, fixed before it ran

The owner chose between four ways to use the rest of the 30 minutes, and took this one (D-133).

| | |
|---|---|
| Start | The actor of P1b, iteration 266. A new critic, which learns alone for the first 10 iterations. |
| Everything else | As in section 2: the opponents, books, sizes, evaluation, C1 and the pause at a plateau |
| Ceiling | 25 minutes with evaluations, 522 iterations. Both runs together stay below 30 minutes of training. |
| Baseline | Section 4 measured the P1b agent on the same starts. **Only what goes beyond that agent counts as learned in self-play.** |

## 7. The second run met C1, by a thin margin

It stopped by itself at iteration 261, after 59.9 million agent transitions, when C1 held at two evaluations in a row. The curves are in [run2_learning_curve.svg](../../artifacts/v2/f0/c_selfplay/run2_learning_curve.svg) and [run1_learning_curve.svg](../../artifacts/v2/f0/c_selfplay/run1_learning_curve.svg), against transitions and against wall-clock time.

Lead in gold per 10 minutes, greedy, 40 starts, 95% interval:

| Transitions | Minutes | Still | Passive | Last-hitter | Pusher | C1 |
|---|---|---|---|---|---|---|
| 0 (P1b agent) | 0 | 956 ± 38 | 913 ± 42 | 78 ± 55 | −115 ± 44 | no |
| 20 million | 5.2 | 982 ± 57 | 951 ± 34 | −45 ± 55 | 371 ± 107 | no |
| 40 million | 9.7 | 1022 ± 33 | 1073 ± 34 | 134 ± 57 | 186 ± 67 | yes |
| 60 million | 13.8 | 986 ± 47 | 997 ± 38 | 85 ± 39 | 70 ± 56 | yes |

**What self-play added to the P1b agent.** The final agent and the P1b agent played each other from the same 40 starts. The intervals are over pairs of mirrored starts.

| Play | Gold lead | Creep score lead | Kills per game |
|---|---|---|---|
| Greedy | 59 [10, 109] | 4.2 [1.8, 6.6] | 0 |
| Sampled | 161 [117, 207] | 8.8 [7.1, 10.5] | 0.1 |

With other random phases the final agent leads the last-hitter by 74 ± 46 and the pusher by 128 ± 54. The P1b agent gets 73 ± 52 and −82 ± 46 there. **Self-play improved the play against the pusher and against the agent's own earlier self. It did not improve the greedy lead over the last-hitter.**

**Four limits on this result.**

- **The last pass is close to the line.** The lower end against the pusher was 14 gold. The agent made 0.1 kills per game there, which is about 30 of its 70 gold. Without kill gold the interval would contain zero.
- **The stopping book chose the moment to stop,** and all readings here use the same book. The estimates may be a little high. The final book is still unread.
- **Only greedy play passes.** With sampled actions, as in training, the agent loses to the last-hitter by 129 ± 44.
- **The policy was still changing style.** Self-play games that ended around iteration 250 had about 0.9 kills and 1.8 deaths per seat. The final agent has almost none. In the last checkpoint, no game younger than two minutes held a death, and nearly every game older than six minutes held one. We infer a phase of fighting that ended a few iterations before the run did. We saved no policy from it, so we cannot replay it.

## 8. What the agent does

One seed, on the stopping starts. "Itself" is a frozen copy. Rates have a 95% bootstrap interval over games. The untrained policy is in the records and shows none of these behaviours.

| Per 10 minutes, unless stated | P1b agent, itself | Final agent, itself | Final agent, sampled, itself | Final agent, pusher | Final agent, sampled, pusher |
|---|---|---|---|---|---|
| Creep score | 47.6 | 52.1 | 43.8 | 45.6 | 40.6 |
| Minutes near the enemy champion | 6.4 | 9.3 | 9.5 | 8.0 | 7.3 |
| Attacks on it, per minute near it | 0 | 0.04 | 0.52 | 0.18 | 1.54 |
| Kills | 0 | 0 | 0.01 | 0.18 | 2.0 |
| Deaths | 0 | 0.01 | 0.06 | 0.08 | 0.10 |
| Recalls completed | 0 | 0 | 0 | 0 | 0 |
| Distance behind the leading minion | 465 | 280 | 267 | 154 | 209 |

| Behaviour | Reading | Evidence |
|---|---|---|
| **Competitive farming** | **Yes** | It takes 4.2 more minions than the P1b agent when they meet, and stands about 185 units closer to the front. |
| **Resource denial** | **Not seen** | The last-hitter keeps a creep score of 45.0 against it and 45.1 against the P1b agent. The pusher keeps 45.5 and 43.9. |
| **Trading while the enemy last-hits** (H-13) | **Not seen** | Sampled, it begins an attack at 0.56 per second while the enemy winds up on a minion and at 0.57 otherwise. In 298 pairs of branches it never attacked. |
| **Spacing and tethering** (H-11, H-12) | **H-11 not supported, H-12 not tested** | Told apart by branches, it comes no closer after a spent attack: −13 [−20, −6] units. The control, a last-hitter that ignores champions, gives −17. It stands nearer when the enemy's attack is spent, but the P1b agent does so too, with no enemy to learn from. |
| **Minion aggression** (H-14) | **A first sign** | Its attacks call fewer melee minions than an average moment would: 1.16 [0.88, 1.43] against 1.81, and 0.57 [0.48, 0.66] against 0.91 when sampled. At 20 million transitions there was no difference (0.88 against 0.87). Against the last-hitter there is none either. The greedy numbers rest on about 30 attacks. |
| **Wave manipulation** | **Not seen** | Against the pusher the waves meet at its own tower 34% of the time. For the P1b agent it was 36%. |
| **Recall** | **Never** | It completes no recall. In greedy play against itself it loses 226 HP in 10 minutes and died once in 80 seats played, so it seldom needs one. |

**Controls.** The scripted controllers never attack a champion, and their rates read zero. The number of attacks we count agrees with the engine's own record of hits: 93% to 100% land.

**Our reading.** Two copies of the agent settle into farming side by side. They stand near each other for nine of ten minutes and almost never fight. Attacking the champion rarely pays with basic attacks alone. This is an inference from one seed. It fits the owner's expectation that the basic-attack lane is a small strategic game.

## 9. Replays

Each is the median game of five by gold lead, ten minutes from 0:00. Open one with the load button in the viewer's bottom bar (`cd v2/viewer && npm run dev`). The agent is blue. The files are in `artifacts/v2/f0/c_selfplay/replays/`.

| File | Creep score | Kills | Gold lead | Watch for |
|---|---|---|---|---|
| `agent_vs_itself` | 49 to 54 | 0 to 0 | −120 | Farming side by side |
| `agent_vs_p1b` | 49 to 42 | 0 to 0 | 146 | The distance to the wave |
| `agent_vs_last_hitter` | 50 to 45 | 0 to 0 | 128 | |
| `agent_vs_pusher` | 46 to 40 | 0 to 0 | 124 | Farming under its own tower |
| `agent_vs_pusher_sampled` | 39 to 37 | 2 to 0 | 694 | How it gets its kills |
| `agent_vs_itself_sampled` | 40 to 41 | 0 to 0 | 12 | More attacks on the champion |

## 10. Exploits and reward hacking

| Candidate | Per 10 minutes | Reading |
|---|---|---|
| Free hits under the tower (O-56) | 0.04 [0, 0.08] sampled against itself, 0 in every other reading | **Rare.** Nothing to bring back to the owner. |
| Dying in place of recalling | 0.01 to 0.10 deaths | Not used |
| Standing behind the enemy tower or spawn | 0 s | Not used |
| Attacks on the champion given up in the windup | 0.25 to 1.1 greedy, 13 to 39 sampled | Sampled play changes its mind often. We see no gain from it. |
| Kill credit on the pusher | 2.0 kills sampled, 0.18 greedy | **A weakness of the script.** Against the greedy agent, which hardly hits it, the pusher dies 2.4 times per game, 2.2 of them to towers and minions without a recent hit. One hit within 15 s turns such a death into 300 gold. That is about 600 of the 655 gold of the sampled lead. |

The rule behind the last row is the reference game's. A lead over the pusher should still be read without kill gold.

## 11. Compute

| | Transitions | Training | Evaluation |
|---|---|---|---|
| Run 1, from scratch | 40.8 million | 7.4 min | 1.2 min |
| Run 2, from the P1b agent | 59.9 million | 11.9 min | 1.9 min |
| **Together** | **100.7 million** | **19.3 min** | **3.1 min** |

That is 11 of the 30 authorized minutes unspent. The P1b agent cost another 13.4 minutes at Checkpoint B2. Self-play ran at 84,000 to 92,000 agent transitions per second on the machine in everyday use. The readings of sections 6 to 9 took about 12 more minutes of inference, without training.

## 12. Assessment and recommendation

**The question.** Learned mechanical execution can live beside competitive play at a small cost: 25 minutes of training for farming and self-play together, on one seed. Meaningful competitive decisions did not appear, apart from a first sign in the choice of when to attack. We cannot tell from one run whether the game or the training is the reason. We expect the game, because basic attacks give little to decide.

**More F0 training: not recommended.** The lead over the last-hitter and the pusher did not grow between 40 and 60 million transitions. More training would polish a lane that is not the objective. We also advise against the attacker of C2 here, because the agent is not a candidate for a claim.

**Checkpoint D: go on, small and without training.** It tests the method for valuing decisions on a few saved states. The P1b agent, the agents at 40 and 60 million transitions and the last-hitter can serve as different ways to play on. The change of style in section 7 is a reason to ask first how much a value depends on that choice.

**F1: after D, and it needs the owner's word.** Three lessons for it:

1. Start self-play from an agent that already farms. From scratch, at these settings, it learned nothing useful in 41 million transitions.
2. Save the policy every 20 iterations, and count deaths and kills per iteration and not only per finished game. We missed the fighting phase for want of both.
3. Read a lead over a scripted controller with and without kill gold.
