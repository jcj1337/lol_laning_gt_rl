# Benchmark P0: what the learning interface costs

These programs measure how fast the engine, the environment, the networks and the trainer run on this machine. The
results feed the estimates of how much training fits in a night.

Run them from the repository root, in Git Bash, after `source v2/env.sh`.

## The four units

Every number is in one of these units, and they are never mixed.

| Unit | Meaning |
|---|---|
| Simulation tick | One advance of the engine: 1/30 s of game time. |
| Environment step | One `env.step` call for one game: `decision_interval` simulation ticks, 4 by default. |
| Agent transition | One seat's observation, action and reward from one environment step. A self-play game makes 2 per step. A game against a scripted controller makes 1. |
| Game time | Simulation ticks / 30, in seconds. |

A batch of 64 games stepped once is 64 environment steps and 256 simulation ticks. It is between 64 and 128 agent
transitions, depending on how many games have a controller at seat 1.

## Commands

```bash
"$LANESIM_PY" v2/bench/machine.py                      # one snapshot of the machine, as JSON
"$LANESIM_PY" v2/bench/f0_bench.py plan                # runs nothing: every measurement of a full run, with estimates
"$LANESIM_PY" v2/bench/f0_bench.py env --smoke         # the environment across thread counts and batch sizes
"$LANESIM_PY" v2/bench/f0_bench.py interface --smoke   # the engine against the environment on one core, criterion B2
"$LANESIM_PY" v2/bench/f0_bench.py inference --smoke   # the networks alone, on the GPU and the CPU
"$LANESIM_PY" v2/bench/f0_bench.py train --smoke       # PPO end to end across batch sizes and widths, then a soak
"$LANESIM_PY" v2/bench/f0_bench.py train --smoke --controller-share 1 --controllers STILL   # a controller in every game
"$LANESIM_PY" v2/bench/f0_bench.py all --smoke         # the four above and the projection, about 43 s
"$LANESIM_PY" v2/bench/f0_bench.py project             # the projection again, from results files
```

`--smoke` uses small sizes and at most 2 threads. It proves that the harness works. Its numbers are not representative
and must not be used for any estimate.

Without `--smoke` the benchmarks run at full size and load the machine, so the owner decides when to run them. `plan`
prints what a full run would do before anything runs. The training benchmark at full size is above 200,000 agent
transitions, the budget above which a training run needs the owner's approval. It refuses to start, with the size in
its message, unless `--confirm-long-run` is passed. That flag means the owner approved the run. The other three
benchmarks need no flag.

Options:

- `--profile everyday` (the default) or `--profile overnight`, described below.
- `--device cpu`, `--device cuda`, or `--device auto` (the default). With `auto`, training uses the GPU when there is
  one, and the inference benchmark runs on the GPU and then on the CPU.
- `--games`, `--threads`, `--rows`, `--widths`, `--train-games`, `--train-rollout` replace the sizes of a sweep.
- `--start-book FILE` and `--episode-ticks N` give training the starts and the episode length of a pilot. `--no-soak`
  leaves out the ten minutes of uninterrupted training after the sweep.
- `--env-bench-exe FILE` names the native program of `interface`. The default is
  `$LANESIM_BUILD_ROOT/clang-release/lanesim_env_bench`, which the `clang-release` preset builds.
- `--results FILE...` chooses the files that `project` reads. `--rest-of-machine-watts` replaces its power assumption.

Results are written to `v2/bench/out/`, one JSON file per run, saved again after every result. A run that breaks off
keeps what it measured, and its file says `"complete": false`. That folder is not tracked by git. Each file holds the git
commit, the ruleset hash, the package versions, the machine, the protocol, the sizes, every result with its flags, the
sizes the memory guard skipped, and the projections.

## What each benchmark measures

Every size is in the table `SIZES` at the top of `f0_bench.py`. The benchmarks and `plan` read the same table.

**env.** Simulation ticks per second and environment steps per second, with uniform-random allowed actions. Each timed
repeat plays every game for a whole 10-minute episode, so waves and fights are in the timed work, not only the empty
first minute. Half the games have agents at both seats, a quarter have LAST_HITTER at seat 1 and a quarter PUSHER. Only
the time inside `env.step` counts. The sweep covers thread counts 1, 2, 4 and up to the profile's, and 64, 256 and
1,024 games. After the sweep it prints each result's speed-up against one thread at the same batch size, with the range
the repeats allow, and the efficiency, which is the speed-up divided by the thread count.

**interface.** The native program `lanesim_env_bench` (`v2/apps/env_bench.cpp`) plays one game through `LaneEnv` with
seeded random allowed actions and records its actions and the commands of every tick. It then times four pieces of
work over that same game, on one core:

| Piece | What is timed |
|---|---|
| Engine | The bare `Game` replaying the recorded commands |
| Environment | `LaneEnv::step` over the recorded actions: the engine, the delay history, the counts, the observations and masks |
| Observe and mask | `observe` and `action_mask` alone, for both seats once per step, on the game's own states |
| State copy | The copy of one state per tick into the delay history, alone |

Criterion B2 is the ratio of observe and mask to the engine, and it passes below 1. The overhead of the whole interface
is (environment − engine) / engine. Both come with the minimum and maximum over the repeats. The program does this for
three kinds of game: agents at both seats, LAST_HITTER at seat 1, and PUSHER at seat 1. With a controller at seat 1,
the environment's time includes the controller's decision on every tick, and the engine's time does not.

Three things keep the comparison honest. `LaneEnv` does not hand out its commands, so the recording pass derives them
with a copy of the rule in `LaneEnv::step`, and after every step it checks that its game has the digest of the
environment's and that its observations and masks equal the environment's. Every timed run of the engine and of the
environment must end on the recording's digest, and the timed views must have the recording's checksum. Observe and
mask are timed in place during a replay, so the states are as warm in the cache as the environment has them. Each
timed view includes two readings of the clock, whose cost the program reports as `clock_pair_ns`.

The episode is set one step longer than the stretch that is played, so no cut and no restart falls in the timed work.

**inference.** Agent transitions per second of forward passes alone: the copy of observations and masks to the device,
the actor and the critic, the sampling, and the copy of actions back. The sweep covers widths 64, 128 and 256. On the
GPU it covers 256, 512, 1,024 and 2,048 rows, and on the CPU 256 and 2,048.

**train.** Agent transitions per second for whole PPO iterations, for 256, 512 and 1,024 games at widths 64, 128 and
256. Each result has the wall time split into environment, inference and update, the memory of the process and the
peak GPU memory, and a drift line: the first timed repeat against the last, with the GPU temperature at both ends. The
games are first played forward with random actions, 5 minutes of game time at full size, so that the timed rollouts
are not the empty start of a game. The peak memory of the process is its peak since it started, so within a sweep it
belongs to the largest size so far.

By default a quarter of the games have a scripted controller at seat 1, LAST_HITTER or PUSHER, as in self-play
training. `--controller-share` and `--controllers` change that, and every result records both. Pilots P1a to P1c put
a controller in every game, where an environment step gives one agent transition and not two. To measure that
setting, pass `--controller-share 1 --controllers STILL`. `plan` prints the share it would use.

The length of an episode matters too. The update cuts the recurrent network's sequence at every step in which any game
of the batch ends. With ten-minute episodes that is one or two cuts per rollout. With the 40 s and 5 s episodes of
pilots P1b and P1a it is a cut every few steps or at every step. Measure a pilot with its own start book and episode
length:

```bash
"$LANESIM_PY" v2/bench/f0_bench.py train --no-soak --controller-share 1 --controllers STILL \
    --start-book runs/v2/f0_pilots/books/p1b_training.book --episode-ticks 1200
```

After the sweep comes one **soak**: the fastest size of the sweep trains for 10 minutes without a pause. Five repeats
of a few seconds cannot show a machine that slows as it heats, and a night of training runs at the heated speed. The
soak's iterations are cut into 5 equal consecutive blocks. Its spread is (maximum − minimum) / median of the 5 block
medians, and its drift line compares the first block with the last. Its median, minimum and maximum are over all
iterations.

Before each size a **memory guard** estimates the host memory and the GPU memory from the shapes of the arrays. A size
whose estimate, times 1.5, exceeds what is free is skipped and recorded in the results file with the reason. In the
everyday profile "free" on the GPU is the profile's cap. The estimate of the update's working memory is an assumption,
40 floats per step, row and unit of width. A full run reports the measured peak beside the estimate.

**project.** From each training result of a results file: agent transitions in 5, 15, 30, 60 and 120 minutes of
training, evaluations not counted. Then agent transitions, environment steps, simulation ticks and
game-hours in a night of 6, 7 and 8 hours, and the nights needed for 1e8, 1e9 and 1e10 agent transitions, at the
median, the minimum and the maximum of the repeats. It prints one line per training size and the whole table for the
soak and for the fastest size of the sweep. Without `--results` it reads the newest file with a training result for
each profile, and prints each profile on its own.

The energy of a night is in kWh, with no price. It is the GPU's mean sampled power plus 150 W assumed for the rest of
the machine: the processor's 125 W long-term limit and about 25 W for everything else, before the losses of the power
supply. Only the GPU's part is measured. A meter at the wall replaces the assumption.

**plan.** Runs nothing. For a profile it prints every measurement of `all` with its passes, an estimated duration, the
cores, the host memory and the GPU memory it holds, and whether it needs the flag, then the totals. Every duration is
an estimate, and the command prints how each was derived and from which numbers: the smoke runs and the S0
measurements of `docs/v2/learning_interface.md` §10. For training it also gives an upper bound that prices the work at
10,000 agent transitions per second, the line below which criterion B1 says stop.

**tables.py.** Renders the Markdown tables of a report from the results files of one profile, so that no number is
copied by hand:

```bash
"$LANESIM_PY" v2/bench/tables.py artifacts/v2/f0/b1_benchmark/everyday_*.json
```

**run_profile.sh.** Runs every part of the suite for one profile, one after another, with the settings of pilots P1a,
P1b and P1c included. The training parts refuse to start without `--confirm-long-run`, which only the owner approves.

**update_cuts.py.** Times the PPO update alone against how often a game ends, in under a minute on the GPU.

**width_check.py.** Times one decision at seven network widths that take turns, in about a minute on the GPU.

## The protocol

The code in `f0_bench.py` (`PROTOCOL`, `watched` and `result_of`) carries the protocol out, and every report prints it.

1. **Warm-up.** One untimed pass of the same work comes first.
2. **Repeats.** At least 5 timed repeats, 3 in smoke mode. We report the median, the minimum, the maximum and the
   relative spread, which is (maximum − minimum) / median. A single measurement is never reported. The native
   interface program runs its four pieces one after another within each repeat, so a slow moment falls on all four.
3. **Machine state.** A snapshot is taken before and after, and a sampler thread takes one every second during the
   run: CPU utilization, available RAM, CPU frequency against its maximum, and per GPU the utilization, memory,
   temperature, power draw and throttle reasons. Every result carries the means and the extremes. It also splits the
   CPU utilization during the run into the benchmark's own, from its process time, and that of other programs.
4. **The `contended` flag** is set when any of these holds:
   - the CPU utilization before the run is above 15%;
   - other programs use more than 15% of the CPU during the run;
   - other processes hold more than 1.5 GB of GPU memory, or the GPU is more than 10% busy, before the run;
   - the repeats spread by more than 10%. For the soak this is the spread of its 5 block medians. Over a hundred
     single iterations the extremes lie farther apart than over 5 repeats, and the rule for 5 would flag almost
     every soak.
5. **The `thermal` flag** is set when the GPU reaches 83 C, when the GPU reports a slowdown reason, or when the CPU
   frequency falls under 80% of its nominal one during the run.
6. **Profiles.** `everyday` uses the physical cores minus 2 as threads and caps PyTorch at 60% of the free GPU memory,
   so the machine stays usable for other work. `overnight` uses all physical cores and no cap, for a dedicated run.
   Every result records its profile, a results file holds one profile, and `project` never mixes two. An everyday
   result describes training beside normal use. Only an overnight result taken on an idle machine describes a
   dedicated night.
7. **Errors.** Every result counts FAILED and REFUSED episode ends, masked orders and stale orders. Random actions
   cause stale orders, for example an attack on a minion that died before the order was due. They are counted, not
   treated as a fault.
8. **The work really ran.** Each result checks that ticks advanced by the expected amount and that state digests
   changed. A result that fails a check says so, and the script exits with an error.
9. **What bounds it.** Each result has a `bound by` line, read from the wall-time split and the sampled utilization.
   No profiler runs. It is a reading of counters, and a profile in a separate, unreported run is the way to confirm it.
10. **Flagged runs are kept.** A contended or thermal run is saved and marked, and the report says that no
    architectural conclusion should be drawn from it alone. Repeat it on a quieter machine before comparing designs.

The harness only reads the state of the machine. It never stops, slows or changes another process.

## How the machine is read

`machine.py` uses `psutil` when it is installed (`pip install "./v2[bench]"`). Without it, on Windows, it reads the
memory and the core counts from the operating system directly. On another system without `psutil`
those numbers are missing and the flags that need them cannot be raised.

Four limits are worth knowing.

- On Windows the CPU utilization always comes from the system counter "% Processor Time". On the development machine
  the call that `psutil` uses returned an idle time that did not advance.
- On Windows the CPU frequency comes from the system counter "% Processor Performance", because the power manager's
  number never left the nominal frequency on the development machine. It is an average over all logical cores, and a
  boosting processor reads above 100% of nominal.
- The CPU time of the `nvidia-smi` calls that the sampler starts counts as another program's.
- The GPU memory of other processes is the total in use minus what this process took through PyTorch. The CUDA context
  of this process, a few hundred megabytes, counts as someone else's.

The GPU's `clocks_throttle_reasons.active` is a set of bits. Hardware slowdown, thermal slowdown and power brake raise
the thermal flag. Idle, clock settings and the power cap are recorded but do not.
