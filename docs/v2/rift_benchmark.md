# How fast the full map is

Status: measured on 2026-12-29 on the development PC, an i5-11600K with six cores, 16 GB of memory and an RTX 3060. **Every number was taken while other programs used 20 to 98% of the processor,** so all of them are marked `contended`. They are good enough to plan with and not good enough to compare two designs. The speed of learning in section 5 is a projection.

**The answer in short.**

- **One core plays the full map at 46,000 to 62,000 ticks a second.** That is 26 to 34 minutes of game time in one second, without the scripts.
- **The three waves are most of the cost.** Two champions among three lanes already need 60 to 85% of the time of the full game.
- **Ten seats at 3.75 decisions a second give about 200,000 agent transitions a second** on eight threads, before any network.
- **The learner is the limit and not the engine.** With a network of width 256 we project 41,000 transitions a second, and the engine takes a fifth of that time.
- **A whole game costs 90,000 transitions.** This is why we recommend jobs and short scenarios before whole games from raw orders.

## 1. The engine on one core

Each scene is played once with scripts. The engine then repeats it five times from the recorded commands, and five times with the scripts deciding. Every run must end on the same digest, so all did the same work. The lane's own engine is not in the table. It runs 450,000 to 560,000 ticks a second, as before.

Two occasions, in thousands of ticks a second. Other programs used about 25% of the processor during the first and 45 to 55% during the second.

| Scene | Minions there | Engine alone, first and second | With scripts, first and second |
|---|---:|---:|---:|
| One lane, 2 champions | 14 | 163, 215 | 129, 169 |
| Three lanes, 2 champions | 56 | 72, 74 | 61, 61 |
| Three lanes, 10 champions | 51 | 60, 48 | 48, 41 |
| With jungle and objectives | 51 | 62, 54 | 38, 33 |
| All rules, with fog and wards | 52 | 62, 46 | 37, 29 |
| A whole game of 53 minutes | 51 | 62, 56 | 37, 37 |
| Ten champions in one fight | 63 | 71, 59 | 60, 52 |

The same scene differs by up to a third between the two occasions. So read the table for its large steps only.

- **From one lane to three, a tick takes two to three times as long,** and there are four times as many minions. Each minion looks for targets and keeps a distance from its neighbours.
- **All the rest together,** eight champions, jungle, objectives and sight, added 16% to a tick on the first occasion and 60% on the second. A quiet machine has to say which is right.
- **A teamfight is not the worst case.** Champions in a fight stand still more often and search no ways.

## 2. What the parts cost

| Part | Microseconds | How often |
|---|---:|---|
| One tick, all rules | 16 to 22 | |
| Copy a state | 0.6 | to branch a game |
| Refresh what both teams see | 6 to 7 | every fourth tick, so about a tenth of a tick |
| Observation and mask of one seat | 4.4 to 5.2 | ten per environment step |
| Record of facts for all | 0.8 | one per environment step |
| Scripts of one team | 48 | every eighth tick, so 12 for each tick and both teams |
| The next corner between two random places | 18 to 19 | only when a unit has reached a corner or its goal moved |
| Digest of a state | 31 to 52 | replays and tests only |

**The scripts are the most expensive part that we can remove.** They almost double the cost of a tick. A policy that names jobs uses them for every seat. If that becomes the limit, the first step is to decide every sixteenth tick and not every eighth.

**Ways are cheap because they are remembered.** One search costs as much as a whole tick. A unit repeats it only at a corner.

## 3. The environment

64 games that start in the middle of scripted games, ten seats with random legal orders, 8 ticks for each step. One environment step gives ten agent transitions.

| Threads | Environment steps a second | Agent transitions a second |
|---:|---:|---:|
| 1 | 4,960 | 50,000 |
| 2 | 9,530 | 95,000 |
| 4 | 12,700 | 127,000 |
| 6 | 17,600 | 176,000 |
| 8 | 21,400 | 214,000 |
| 12 | 20,500 | 205,000 |

Eight threads give 4.3 times the speed of one. The processor has six cores, and other programs held 21 to 98% of it. With 256 games at 6 threads the speed was 12,700, less than with 64, and it varied by a factor of three. 0.25% of the random orders were refused by the engine, although the mask allowed them. Those are orders whose target died or left within the step.

At 6 threads, ten scripted seats run at 14,500 steps and ten seats with jobs at 8,700. The job run had the most contention of all, so the difference is not a finding.

**Memory.** A game takes 98 kB: 27 for the state and 71 for two blocks of observations. A thousand games need 100 MB. Memory does not limit us here.

## 4. The networks

A GRU with a policy head and a value head on the RTX 3060, for 64 games of ten seats. Random numbers of the right shape, nothing is learned.

| Width | Parameters | Acting, transitions a second | One pass of an update, transitions a second | GPU memory |
|---:|---:|---:|---:|---:|
| 128 | 0.4 million | 27,000 (contended, do not use) | 238,000 | 0.3 GB |
| 256 | 1.3 million | 150,000 | 155,000 | 0.4 GB |
| 512 | 4.1 million | 128,000 | 53,000 | 0.5 GB |
| 1024 | 14.5 million | 44,000 | 10,000 | 1.0 GB |
| 256, on the CPU | 1.3 million | 75,000 | 21,000 | none |

The first row's acting speed is lower than that of a larger network, which cannot be right. The GPU was used by another program at that moment.

## 5. What learning would cost (projected)

Self-play of ten seats with orders at 3.75 decisions a second. We add the time to simulate, to act and to learn from each transition twice, and let them take turns. **Nothing here was measured as a whole.**

| Width | Transitions a second | In one hour | Whole games of 40 minutes in an hour | Simulating, acting, learning |
|---:|---:|---:|---:|---|
| 256 | 41,000 | 149 million | 1,650 | 19%, 28%, 53% |
| 512 | 20,000 | 72 million | 800 | 9%, 16%, 75% |
| 1024 | 4,500 | 16 million | 180 | 2%, 10%, 88% |

We had expected 40,000 transitions a second from the environment, with its ticks as the limit. The environment was four times faster, and the learner is the limit.

**What that means.** A night of eight hours here is about one year of game time at width 256. OpenAI Five played some 180 years a day for ten months, by OpenAI's own account (from general knowledge, not looked up again). Whole games from raw orders are therefore out of reach, whatever the reward. Three things bring the cost down by large factors:

| Lever | Factor | Price |
|---|---|---|
| Jobs in place of orders, a decision every 5 s | about 19 fewer decisions | The learner can be no better than the script that carries the job out |
| Scenarios of 3 to 5 minutes from saved states | about 10 | No learning about how a game ends |
| One learner among nine scripts | 10 fewer transitions for the same game | It learns against scripts, holes included |

With jobs the simulator becomes the limit again. At 70,000 to 116,000 ticks a second, one learning seat gets 460 to 770 decisions of 5 s a second.

## 6. What we did not measure

- A quiet machine. The next benchmark should run overnight in the dedicated profile of [learning_interface.md](learning_interface.md) §9.2.
- One whole training loop on the full map with a GRU. The pilot of [macro_curriculum.md](macro_curriculum.md) is far smaller: one jungler alone, 250,000 ticks a second for the whole loop with a small network on the CPU.
- Where the time goes inside a tick. No profiler was run. The reading in section 1 comes from comparing scenes.

## 7. How to repeat it

From `v2/`, with the environment of `v2/env.sh`:

```bash
"$LANESIM_BUILD_ROOT/clang-release/lanesim_rift_bench.exe" data 5   # sections 1 and 2, about a minute
"$LANESIM_PY" bench/rift_bench.py                                   # sections 3 to 5, about two minutes
```

Results: `v2/bench/results/rift_engine.txt` holds the second occasion of sections 1 and 2, and `rift_bench.json` holds sections 3 to 5.
