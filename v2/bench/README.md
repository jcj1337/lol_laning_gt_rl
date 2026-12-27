# Benchmarks for the learning interface

These scripts measure how fast the environment, the networks and the trainer run on this machine. The results feed the
estimates of how much training fits in a night.

Run them from the repository root, in Git Bash, after `source v2/env.sh`.

## The four units of time

Every number is in one of these units, and they are never mixed.

| Unit | Meaning |
|---|---|
| Simulation tick | One advance of the engine: 1/30 s of game time. |
| Environment step | One `env.step` call for one game: `decision_interval` simulation ticks, 4 by default. |
| Agent transition | One seat's observation, action and reward from one environment step. A self-play game makes 2 per step. A game against a scripted controller makes 1. |
| Game time | Simulation ticks / 30, in seconds. |

A batch of 64 games stepped once is 64 environment steps and 256 simulation ticks. It is between 64 and 128 agent
transitions, depending on how many games have a controller at seat 1.

## How to run each benchmark

`--smoke` takes seconds, uses small sizes and at most 2 threads. It proves that the harness works. Its numbers are not
representative and must not be used for any estimate.

```bash
"$LANESIM_PY" v2/bench/machine.py                    # one snapshot of the machine, as JSON
"$LANESIM_PY" v2/bench/f0_bench.py env --smoke       # the environment alone
"$LANESIM_PY" v2/bench/f0_bench.py inference --smoke # the networks alone
"$LANESIM_PY" v2/bench/f0_bench.py train --smoke     # PPO end to end
"$LANESIM_PY" v2/bench/f0_bench.py all --smoke       # the three above and the projection, about half a minute
"$LANESIM_PY" v2/bench/f0_bench.py project           # the projection again, from the newest results file with a train result
```

Without `--smoke` the benchmarks run at full size. They take several minutes and load the machine, so the owner decides
when to run them. Useful options:

- `--profile everyday` (the default) or `--profile overnight`, described below.
- `--device cpu`, `--device cuda`, or `--device auto` (the default: the GPU when there is one).
- `--games`, `--threads`, `--rows`, `--train-games`, `--train-rollout` replace the sizes of a sweep.
- `--results FILE` chooses the file that `project` reads.

What each benchmark measures:

- **env**: simulation ticks per second and environment steps per second, with uniform-random allowed actions. Each
  timed repeat plays every game for a whole 10-minute episode, so waves and fights are in the timed work, not only the
  empty first minute. Half the games have agents at both seats, a quarter have LAST_HITTER at seat 1 and a quarter
  PUSHER. Only the time inside `env.step` counts. The sweep covers thread counts and batch sizes.
- **inference**: agent decisions per second for one forward pass of the actor and the critic over a batch. The time
  includes the copy of observations and masks to the device, the sampling, and the copy of actions back.
- **train**: agent transitions per second for whole PPO iterations, with the wall time split into environment,
  inference and update, the peak memory of the process and the peak GPU memory. The games are first played forward with
  random actions (5 minutes of game time at full size) so that the timed rollouts are not the empty start of a game.
  The benchmark stays under 200,000 agent transitions, the budget above which a training run needs the owner's approval.
- **project**: from a train result, the agent transitions and game-hours in a 7-hour night, and the nights needed for
  1e8, 1e9 and 1e10 agent transitions. It gives the median, the minimum and the maximum of the repeats.

Results are written to `v2/bench/out/`, one JSON file per run. That folder is not tracked by git. Each file holds the git
commit, the ruleset hash, the package versions, the machine, the protocol, and every result with its flags.

## The protocol

The code in `f0_bench.py` (`PROTOCOL` and `measure`) carries the protocol out, and every report prints it.

1. **Warm-up.** One untimed pass of the same work comes first.
2. **Repeats.** At least 5 timed repeats, 3 in smoke mode. We report the median, the minimum, the maximum and the
   relative spread, which is (maximum - minimum) / median. A single measurement is never reported.
3. **Machine state.** A snapshot is taken before and after, and a sampler thread takes one every second during the
   run: CPU utilization, available RAM, CPU frequency against its maximum, and per GPU the utilization, memory,
   temperature, power draw and throttle reasons.
4. **The `contended` flag** is set when any of these holds:
   - the CPU utilization before the run is above 15%;
   - other processes hold more than 1.5 GB of GPU memory, or the GPU is more than 10% busy, before the run;
   - the repeats spread by more than 10%.
5. **The `thermal` flag** is set when the GPU reaches 83 C, when the GPU reports a slowdown reason, or when the CPU
   frequency falls under 80% of its maximum during the run.
6. **Profiles.** `everyday` uses the physical cores minus 2 as threads and caps PyTorch at 60% of the free GPU memory,
   so the machine stays usable for other work. `overnight` uses all physical cores and no cap, for a dedicated run.
   Every result records its profile. An everyday result describes training beside normal use. Only an overnight result
   taken on an idle machine describes a dedicated night.
7. **Errors.** Every result counts FAILED and REFUSED episode ends, masked orders and stale orders. Random actions
   cause stale orders, for example an attack on a minion that died before the order was due. They are counted, not
   treated as a fault.
8. **The work really ran.** Each result checks that ticks advanced by the expected amount, that state digests changed
   and that every game was cut exactly once. A result that fails a check says so, and the script exits with an error.
9. **Flagged runs are kept.** A contended or thermal run is saved and marked, and the report says that no
   architectural conclusion should be drawn from it alone. Repeat it on a quieter machine before comparing designs.

The harness only reads the state of the machine. It never stops, slows or changes another process.

## How the machine is read

`machine.py` uses `psutil` when it is installed (`pip install "./v2[bench]"`). Without it, on Windows, it reads the
memory, the CPU frequency and the core counts from the operating system directly. On another system without `psutil`
those numbers are missing and the flags that need them cannot be raised.

Three limits are worth knowing.

- On Windows the CPU utilization always comes from the system counter "% Processor Time". On the development machine
  the call that `psutil` uses returned an idle time that did not advance.
- Windows reports the CPU frequency through its power manager. On some machines that number stays at the nominal
  frequency, and the frequency part of the thermal flag then never fires.
- The GPU memory of other processes is the total in use minus what this process took through PyTorch. The CUDA context
  of this process, a few hundred megabytes, counts as someone else's.

The GPU's `clocks_throttle_reasons.active` is a set of bits. Hardware slowdown, thermal slowdown and power brake raise
the thermal flag. Idle, clock settings and the power cap are recorded but do not.
