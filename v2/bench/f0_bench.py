"""Benchmark P0: what the engine, the learning interface, the networks and the trainer cost.

    python v2/bench/f0_bench.py plan --profile everyday   # runs nothing: what a full run would do and take
    python v2/bench/f0_bench.py env --smoke         # the environment: thread counts and batch sizes
    python v2/bench/f0_bench.py interface --smoke   # the engine against the environment, criterion B2
    python v2/bench/f0_bench.py inference --smoke   # the networks alone, on the CPU and the GPU
    python v2/bench/f0_bench.py train --smoke       # PPO end to end: batch sizes, widths, a soak
    python v2/bench/f0_bench.py train --smoke --controller-share 1 --controllers STILL   # the setting of pilots P1a to P1c
    python v2/bench/f0_bench.py all --smoke         # the four above and the projection
    python v2/bench/f0_bench.py project             # what minutes and nights of training hold, from results files

`--smoke` takes under a minute (`all --smoke --device cpu` took 43 s on 2026-12-28) and
proves only that the harness works. Its numbers are not representative. Without it the benchmarks load the machine for the time `plan` prints,
and the training benchmark needs `--confirm-long-run`, which means the owner approved it.

The protocol is in PROTOCOL below, is carried out by `watched` and `result_of`, and is
printed with every report. The sizes of every run are in SIZES, which `plan` reads too.
v2/bench/README.md describes all of it.
"""

import argparse
import datetime
import gc
import importlib.metadata
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import lanesim
from lanesim.rl.random_policy import random_actions

sys.path.insert(0, str(Path(__file__).resolve().parent))
import machine  # noqa: E402

V2 = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "out"

PROTOCOL = {
    "warm_up": "one untimed pass of the same work before the timed repeats",
    "timed_repeats": {"full": 5, "smoke": 3},
    "reported": "median, minimum, maximum and relative spread (maximum - minimum) / median of the repeats",
    "soak_spread": "the soak's iterations are cut into 5 equal consecutive blocks, and its spread is (maximum - minimum) / median "
                   "of the block medians. Its median, minimum and maximum are over all iterations",
    "machine": "a snapshot before and after, and a sample every second during the run",
    "contended_when": {
        "cpu_utilization_before_percent_above": 15.0,
        "other_cpu_utilization_during_percent_above": 15.0,
        "other_gpu_memory_gb_above": 1.5,
        "other_gpu_utilization_percent_above": 10.0,
        "spread_above": 0.10,
    },
    "thermal_when": {
        "gpu_temperature_c_at_least": 83.0,
        "gpu_reports_a_slowdown_reason": True,
        "cpu_frequency_share_of_nominal_below": 0.80,
    },
    "profiles": {
        "everyday": "physical cores minus 2 threads, at most 60% of the free GPU memory: the machine stays usable",
        "overnight": "all physical cores, no GPU memory cap: a dedicated run",
    },
    "flagged_runs": "a contended or thermal run is saved and marked. No architectural conclusion should be drawn from it alone.",
    "bound_by": "each result says what bounds it, read from the wall-time split and the sampled utilization. No profiler runs.",
    "memory_guard": "a size whose estimated memory, times 1.5, exceeds what is free is skipped and recorded, never run into swap",
    "units": {
        "simulation tick": "1/30 s of game time",
        "environment step": "one env.step call for one game: decision_interval simulation ticks",
        "agent transition": "one seat's observation, action and reward from one environment step: "
                            "2 per step of a self-play game, 1 per step of a game against a controller",
        "game time": "simulation ticks / 30, in seconds",
    },
}

# Every size of a run. `plan` prints a run from this table and the benchmarks read the same one.
SIZES = {
    "smoke": {
        "repeats": 3,
        "env_games": (4, 8),
        "interface_episodes": 1,
        "inference_widths": (32, 64),
        "inference_rows": {"cuda": (64, 256), "cpu": (64, 256)},
        "inference_steps": 20,
        "train_games": (8, 16),
        "train_widths": (32,),
        "train_rollout": 16,
        "train_start_game_time_s": 30.0,
        "soak_s": 3.0,
        "soak_iterations_at_most": 8,
    },
    "full": {
        "repeats": 5,
        "env_games": (64, 256, 1024),
        "interface_episodes": 10,
        "inference_widths": (64, 128, 256),
        "inference_rows": {"cuda": (256, 512, 1024, 2048), "cpu": (256, 2048)},
        "inference_steps": 200,
        "train_games": (256, 512, 1024),
        "train_widths": (64, 128, 256),
        "train_rollout": 128,
        "train_start_game_time_s": 300.0,
        "soak_s": 600.0,
        "soak_iterations_at_most": 2000,
    },
}
SMOKE_THREADS = 2
# A soak's spread is taken over the medians of this many equal consecutive blocks of its iterations.
SOAK_BLOCKS = 5
BUDGET_MINUTES = (5, 15, 30, 60, 120)
NIGHT_HOURS = (6, 7, 8)
TARGETS = (1e8, 1e9, 1e10)
# The power of everything but the GPU, which is the only part whose draw is sampled. An
# assumption, not a measurement: the i5-11600K's 125 W long-term limit under load and about
# 25 W for the board, memory, drives and fans, before the losses of the power supply.
REST_OF_MACHINE_W = 150.0

MEMORY_MARGIN = 1.5
# Floats kept per step, row and unit of width while one minibatch is pushed through both
# networks and back: an assumption that the measured peaks of a full run replace.
ACTIVATION_FLOATS = 40
# What the Python process holds before any game or rollout exists, from the smoke runs of 2026-12-27.
PROCESS_BASELINE_GB = {"cpu": 0.7, "cuda": 1.6}

# What `plan` turns sizes into durations with. None is a measurement of the F0 system at
# full size. Each has its source, and `plan` prints them.
ESTIMATES = {
    "env_ticks_per_s_one_thread": (280_000.0, "smoke runs of 2026-12-27, whole episodes, 284,000 to 304,000 at one thread (learning_interface.md section 10)"),
    "env_thread_efficiency": (0.8, "assumed for 2 or more threads. The smoke runs gave 0.69 to 0.78 at 2 threads with 4 and 8 games"),
    "env_loop_overhead": (1.3, "the benchmark's loop over its time inside env.step, 1.3 to 1.5 in the smoke runs: drawing random actions in NumPy"),
    "interface_s_per_tick": (9.5e-6, "lanesim_env_bench at smoke size on 2026-12-28: 2.6 + 3.2 + 3.5 + 0.2 microseconds per tick for its four timed pieces"),
    "inference_s_per_batch_cuda": (0.007, "about 7 ms per batched decision up to 2,048 seats, measured at S0 (learning_interface.md section 10)"),
    "inference_s_per_batch_cpu": (0.003, "3 ms at 256 rows and width 128 in the smoke runs, scaled by rows / 256 and (width / 128) squared: a guess"),
    "update_row_epochs_per_s_cuda": ({64: 911_000.0, 128: 911_000.0, 256: 450_000.0}, "measured at S0 for widths 128 and 256 (learning_interface.md section 10). Width 64 is taken as width 128"),
    "update_cpu_slowdown": (20.0, "a guess: the update on the CPU against the GPU"),
    "measurement_overhead_s": (4.0, "the snapshots before and after a measurement and the sampler's last second"),
    "b1_floor_agent_transitions_per_s": (10_000.0, "the line of criterion B1 below which we stop and review: the slowest training speed worth planning for"),
}


def estimate(name: str):
    return ESTIMATES[name][0]


def profile_threads(profile: str, smoke: bool) -> int:
    cores = machine.physical_cores() or 1
    threads = cores if profile == "overnight" else max(1, cores - 2)
    return min(threads, SMOKE_THREADS) if smoke else threads


def thread_sweep(most: int) -> list[int]:
    """1, 2, 4 and so on up to `most`, and `most` itself."""
    counts = []
    n = 1
    while n < most:
        counts.append(n)
        n *= 2
    return [*counts, most]


# ---------------------------------------------------------------------------------------------
# The measurements of a run, from SIZES. The benchmarks run these lists and `plan` prints them.


def env_specs(sizes: dict, most_threads: int, games=None, threads=None) -> list[dict]:
    return [{"games": g, "threads": t} for t in (threads or thread_sweep(most_threads)) for g in (games or sizes["env_games"])]


def inference_specs(sizes: dict, devices: list[str], widths=None, rows=None) -> list[dict]:
    return [{"device": device, "width": width, "rows": count, "steps": sizes["inference_steps"]}
            for device in devices for width in (widths or sizes["inference_widths"]) for count in (rows or sizes["inference_rows"][device])]


def train_specs(sizes: dict, device: str, threads: int, games=None, widths=None, rollout=None) -> list[dict]:
    """The sweep, smallest batch first. One warm-up iteration and `repeats` timed ones each."""
    return [{"device": device, "threads": threads, "games": g, "width": width, "rollout": rollout or sizes["train_rollout"], "iterations": sizes["repeats"] + 1}
            for g in sorted(games or sizes["train_games"]) for width in sorted(widths or sizes["train_widths"])]


def soak_spec(sizes: dict, spec: dict) -> dict:
    """The same training as `spec`, kept up for `soak_s` seconds."""
    return {**spec, "iterations": sizes["soak_iterations_at_most"], "soak_s": sizes["soak_s"]}


def train_config(spec: dict, args):
    """The trainer's configuration for one size. The share of games against a controller and the controllers are the trainer's defaults unless given."""
    from lanesim.rl.ppo import Config

    cfg = Config(ruleset=str(args.ruleset), games=spec["games"], rollout=spec["rollout"], threads=spec["threads"], device=spec["device"],
                 seed=args.seed, episode_ticks=args.episode_ticks, width=spec["width"], iterations=spec["iterations"])
    if args.controller_share is not None:
        cfg.controller_share = args.controller_share
    if args.controllers:
        cfg.controllers = tuple(args.controllers)
    if args.start_book:
        cfg.start_book = str(args.start_book)
    return cfg


def planned_agent_transitions(spec: dict, args) -> int:
    from lanesim.rl import train

    return train.planned_agent_transitions(train_config(spec, args))


def check_training_budget(specs: list[dict], sizes: dict, args) -> None:
    """Refuses the training benchmark before anything runs when its size needs the owner's flag."""
    from lanesim.rl import budget, train

    if not specs:
        return
    planned = [planned_agent_transitions(spec, args) for spec in specs]
    largest = specs[planned.index(max(planned))]
    soak = 0 if args.no_soak else max(planned_agent_transitions(soak_spec(sizes, spec), args) for spec in specs)
    size = (f"{len(specs)} measurements of {sum(planned):,} agent transitions together, the largest {max(planned):,} "
            f"({largest['games']} games, rollout {largest['rollout']}, {largest['iterations']} iterations), "
            + ("and no soak" if args.no_soak else f"and a soak of {sizes['soak_s']:.0f} s that is at most {soak:,}"))
    try:
        if sum(planned) + soak > budget.LONG_RUN_AGENT_TRANSITIONS and not args.confirm_long_run:
            raise budget.BudgetNotApproved("the sweep and its soak together are above the limit")
        for spec in (*specs, *(() if args.no_soak else (soak_spec(sizes, largest),))):
            train.check_budget(train_config(spec, args), args.confirm_long_run)
    except budget.BudgetNotApproved:
        print(f"REFUSED: the training benchmark at this size is {size}. That is above {budget.LONG_RUN_AGENT_TRANSITIONS:,} agent transitions.\n"
              "Pass --confirm-long-run only when the owner has approved the compute budget. `plan` shows what the run would take, "
              "and --smoke stays under the limit.", file=sys.stderr)
        raise SystemExit(2) from None


# ---------------------------------------------------------------------------------------------
# Memory, estimated from the shapes of the arrays.


def env_bytes(games: int, observation_delay: int = 5) -> int:
    """A batch of games: each game's state, its delay history and its rows of the batch's arrays."""
    states = 1 + max(observation_delay + 1, 2)
    arrays = lanesim.SEATS * (2 * lanesim.OBS_SIZE * 4 + lanesim.MASK_SIZE + 2 * lanesim.INFO_SIZE * 4 + 4) + 1
    return games * (states * lanesim.STATE_SIZE + arrays)


def rollout_bytes(steps: int, rows: int) -> int:
    """ppo.Rollout: observations, masks, four 64-bit action heads, four float columns and the cut marks."""
    return steps * rows * (lanesim.OBS_SIZE * 4 + lanesim.MASK_SIZE + 4 * 8 + 4 * 4 + 1)


def update_bytes(steps: int, rows: int, width: int, minibatches: int) -> int:
    return steps * math.ceil(rows / minibatches) * width * 4 * ACTIVATION_FLOATS


def train_memory_gb(spec: dict, rows: int, minibatches: int) -> dict:
    """What one training size holds. `host_new_gb` leaves out what the process holds already."""
    learner = rollout_bytes(spec["rollout"], rows) + update_bytes(spec["rollout"], rows, spec["width"], minibatches)
    on_gpu = spec["device"] == "cuda"
    host_new = env_bytes(spec["games"]) + (0 if on_gpu else learner)
    return {"host_new_gb": host_new / 2**30, "host_gb": host_new / 2**30 + PROCESS_BASELINE_GB[spec["device"]], "gpu_gb": learner / 2**30 if on_gpu else 0.0}


def memory_refusal(needs: dict, gpu_budget_gb: float | None) -> str | None:
    """Why a size does not fit in the free memory with the margin, or None."""
    free = machine.available_ram_gb()
    if free is not None and needs["host_new_gb"] * MEMORY_MARGIN > free:
        return f"it needs about {needs['host_new_gb']:.2f} GB of host memory, and {MEMORY_MARGIN} times that is more than the {free:.2f} GB that are free"
    if gpu_budget_gb is not None and needs["gpu_gb"] * MEMORY_MARGIN > gpu_budget_gb:
        return f"it needs about {needs['gpu_gb']:.2f} GB of GPU memory, and {MEMORY_MARGIN} times that is more than the {gpu_budget_gb:.2f} GB it may use"
    return None


def skipped(benchmark: str, spec: dict, needs: dict, reason: str) -> dict:
    print(f"{benchmark:<10} SKIPPED {spec}: {reason}.")
    return {"benchmark": benchmark, "params": spec, "estimated_memory_gb": needs, "reason": reason}


# ---------------------------------------------------------------------------------------------
# The protocol around one measurement.


def own_gpu_memory_gb() -> float:
    """The GPU memory this process has taken through PyTorch. The CUDA context itself, a few
    hundred megabytes, is not in it and counts as another process's."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return 0.0
    return torch.cuda.memory_reserved() / 2**30


def flags_of(before: dict, own_gpu_gb: float, during: dict, spread: float, spread_of_what: str = "the repeats") -> dict:
    limits = PROTOCOL["contended_when"]
    contended = []
    cpu = before["cpu_utilization_percent"]
    if cpu is not None and cpu > limits["cpu_utilization_before_percent_above"]:
        contended.append(f"CPU utilization before the run was {cpu:.0f}%")
    for gpu in before["gpus"]:
        used = gpu["memory_used_gb"]
        if used is not None and used - own_gpu_gb > limits["other_gpu_memory_gb_above"]:
            contended.append(f"other processes held {used - own_gpu_gb:.1f} GB of GPU memory before the run")
        busy = gpu["utilization_percent"]
        if busy is not None and busy > limits["other_gpu_utilization_percent_above"]:
            contended.append(f"GPU utilization before the run was {busy:.0f}%")
    others = during.get("other_cpu_utilization_percent_mean")
    if others is not None and others > limits["other_cpu_utilization_during_percent_above"]:
        contended.append(f"other processes used {others:.0f}% of the CPU during the run")
    if spread > limits["spread_above"]:
        contended.append(f"{spread_of_what} spread by {100 * spread:.0f}% of their median")

    limits = PROTOCOL["thermal_when"]
    thermal = []
    hottest = during["gpu_temperature_c_max"]
    if hottest is not None and hottest >= limits["gpu_temperature_c_at_least"]:
        thermal.append(f"the GPU reached {hottest:.0f} C")
    if during["gpu_throttle_reasons"] & machine.GPU_SLOWDOWN_BITS:
        thermal.append(f"the GPU reported slowdown reasons {during['gpu_throttle_reasons']:#x}")
    slowest = during["cpu_frequency_share_min"]
    if slowest is not None and slowest < limits["cpu_frequency_share_of_nominal_below"]:
        thermal.append(f"the CPU frequency fell to {100 * slowest:.0f}% of its nominal one")
    return {"contended": bool(contended), "thermal": bool(thermal), "reasons": contended + thermal}


def split_cpu(busy_percent: float | None, own_core_seconds: float, wall_s: float, logical_cores: int) -> dict:
    """The CPU use of a run, split into the benchmark's own and everyone else's, in percent of all logical cores."""
    own = 100 * own_core_seconds / (wall_s * logical_cores)
    return {"own_cpu_utilization_percent_mean": own, "other_cpu_utilization_percent_mean": None if busy_percent is None else max(0.0, busy_percent - own)}


def watched(run, child_threads: int = 0):
    """Runs `run()` between two snapshots of the machine and beside the sampler. Returns its result and the machine's record.

    `child_threads` is how many threads a child process keeps busy throughout, because this
    process's own CPU time does not hold a child's.
    """
    before = machine.snapshot(1.0)
    own_gpu_gb = own_gpu_memory_gb()
    with machine.Sampler() as sampler:
        wall, cpu = time.perf_counter(), time.process_time()
        out = run()
        wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
    after = machine.snapshot(0.5)
    during = sampler.summary()
    during |= split_cpu(during["cpu_utilization_percent_mean"], cpu + child_threads * wall, wall, os.cpu_count() or 1)
    return out, {"before": before, "during": during, "after": after, "own_gpu_memory_gb_before": own_gpu_gb}


def spread_of(values) -> dict:
    middle = statistics.median(values)
    return {"median": middle, "min": min(values), "max": max(values), "spread": (max(values) - min(values)) / middle if middle else math.inf}


def block_medians(values: list[float], blocks: int) -> list[float]:
    """The medians of `blocks` equal consecutive blocks of `values`. Values left over at the end
    belong to no block. With fewer values than blocks, each value is its own block."""
    size = len(values) // blocks
    if size == 0:
        return list(values)
    return [statistics.median(values[i * size:(i + 1) * size]) for i in range(blocks)]


def result_of(benchmark: str, params: dict, unit: str, profile: str, runs: list[dict], watch: dict, blocks: int | None = None) -> dict:
    """One result from its timed runs. A run is a dict with "value", the number in `unit`,
    and optionally "errors" (counts), "checks" (name to bool) and anything else worth keeping.

    The spread is over the runs. With `blocks` it is over the medians of that many
    consecutive blocks of them: the rule for a handful of repeats flags almost any long
    series, because the extremes of a hundred values lie farther apart than those of five.
    """
    values = [run["value"] for run in runs]
    errors: dict = {}
    for run in runs:
        for name, count in run.get("errors", {}).items():
            errors[name] = errors.get(name, 0) + count
    checks = {name: all(run["checks"][name] for run in runs) for name in runs[0].get("checks", {})}
    stats = spread_of(values)
    spread_over = {"what": "the repeats"}
    if blocks is not None:
        medians = block_medians(values, blocks)
        stats["spread"] = spread_of(medians)["spread"]
        spread_over = {"what": f"the medians of {len(medians)} consecutive blocks of {len(values) // len(medians)} iteration(s)", "block_medians": medians}
    return {
        "benchmark": benchmark,
        "params": params,
        "profile": profile,
        "unit": unit,
        "warm_up_passes": 1,
        "values": values,
        **stats,
        "spread_over": spread_over,
        "flags": flags_of(watch["before"], watch["own_gpu_memory_gb_before"], watch["during"], stats["spread"], spread_over["what"]),
        "errors": errors,
        "checks": checks,
        "work_ran": all(checks.values()),
        "runs": runs,
        "machine": watch,
    }


def measure(benchmark: str, params: dict, unit: str, work, repeats: int, profile: str) -> dict:
    """One warm-up pass of `work()`, then `repeats` timed ones, under the protocol."""
    def passes():
        work()
        return [work() for _ in range(repeats)]

    runs, watch = watched(passes)
    return result_of(benchmark, params, unit, profile, runs, watch)


def drift_of(values: list[float], during: dict, parts: int = 4) -> dict:
    """The start of a measurement against its end, so that a machine that slows as it heats is seen."""
    count = max(1, len(values) // parts)
    first, last = statistics.median(values[:count]), statistics.median(values[-count:])
    return {
        "compares": f"the median of the first {count} timed repeat(s) with the median of the last {count}",
        "first": first,
        "last": last,
        "relative_change": (last - first) / first if first else None,
        "gpu_temperature_c_first": during["gpu_temperature_c_first"],
        "gpu_temperature_c_last": during["gpu_temperature_c_last"],
        "cpu_frequency_share_first": during["cpu_frequency_share_first"],
        "cpu_frequency_share_last": during["cpu_frequency_share_last"],
    }


# ---------------------------------------------------------------------------------------------
# env: the batch of games across thread counts and batch sizes.


def set_controllers(env: lanesim.VecEnv) -> dict:
    """Half the games stay self-play-shaped, a quarter meet LAST_HITTER and a quarter PUSHER."""
    games = env.games
    last_hitter, pusher = games // 4, games // 4
    for i in range(last_hitter):
        env.set_opponent(games - 1 - i, lanesim.BotKind.LAST_HITTER)
    for i in range(pusher):
        env.set_opponent(games - 1 - last_hitter - i, lanesim.BotKind.PUSHER)
    return {"self_play_shaped": games - last_hitter - pusher, "LAST_HITTER": last_hitter, "PUSHER": pusher}


def play_whole_episode(env: lanesim.VecEnv, episode_ticks: int, rng: np.random.Generator) -> dict:
    """Every game from its start to its cut, with random allowed actions. Only env.step is timed."""
    env.reset()
    games, interval = env.games, env.decision_interval
    steps = math.ceil(episode_ticks / interval)
    truncated, failed, refused = int(lanesim.EpisodeEnd.TRUNCATED), int(lanesim.EpisodeEnd.FAILED), int(lanesim.EpisodeEnd.REFUSED)
    ends = {truncated: 0, failed: 0, refused: 0}
    masked = stale = 0.0
    masked_at, stale_at = (lanesim.info_fields().index(name) for name in ("masked_orders", "stale_orders"))
    start_digest = env.digest(0)
    half = steps // 2
    ticks_as_expected = digest_changed = False
    in_step = 0.0
    begun = time.perf_counter()
    for step in range(1, steps + 1):
        actions = random_actions(env.mask, rng)
        a = time.perf_counter()
        env.step(actions)
        in_step += time.perf_counter() - a
        if step == half:
            ticks_as_expected = env.tick(0) == half * interval and env.tick(games - 1) == half * interval
            digest_changed = env.digest(0) != start_digest
        ended = env.ended
        if ended.any():
            for code in ends:
                ends[code] += int((ended == code).sum())
            cut = ended != 0
            masked += float(env.final_info[cut][:, :, masked_at].sum())
            stale += float(env.final_info[cut][:, :, stale_at].sum())
    whole = time.perf_counter() - begun
    return {
        "value": games * steps * interval / in_step,
        "environment_steps_per_s": games * steps / in_step,
        "seconds_in_env_step": in_step,
        "seconds_in_loop": whole,
        "errors": {"failed_episodes": ends[failed], "refused_episodes": ends[refused], "masked_orders": masked, "stale_orders": stale},
        "checks": {
            "ticks_advanced_as_expected": ticks_as_expected,
            "digest_changed": digest_changed,
            "every_game_cut_once_at_the_end": ends[truncated] == games and bool((env.ended == truncated).all()),
            "no_failed_or_refused_episode": ends[failed] == 0 and ends[refused] == 0,
        },
    }


def add_scaling(results: list[dict]) -> None:
    """Each result's speed against one thread at the same batch size, and that speed-up per thread."""
    one_thread = {r["params"]["games"]: r for r in results if r["params"]["threads"] == 1}
    for result in results:
        base, threads = one_thread.get(result["params"]["games"]), result["params"]["threads"]
        if base is None:
            result["scaling"] = None
            continue
        speed_up = result["median"] / base["median"]
        result["scaling"] = {"speed_up_against_one_thread": speed_up, "efficiency": speed_up / threads,
                             "speed_up_at_least": result["min"] / base["max"], "speed_up_at_most": result["max"] / base["min"]}


def bench_env(args, rules, sizes: dict, doc: dict) -> list[dict]:
    results = []
    logical = os.cpu_count() or 1
    for spec in env_specs(sizes, profile_threads(args.profile, args.smoke), args.games, args.threads):
        games, threads = spec["games"], spec["threads"]
        needs = {"host_new_gb": env_bytes(games) / 2**30, "gpu_gb": 0.0}
        if reason := memory_refusal(needs, None):
            doc["skipped"].append(skipped("env", spec, needs, reason))
            continue
        env = lanesim.VecEnv(rules, games, episode_ticks=args.episode_ticks, seed=args.seed, threads=threads)
        mix = set_controllers(env)
        rng = np.random.default_rng(args.seed)
        params = {"games": games, "threads": threads, "episode_ticks": args.episode_ticks,
                  "episode_game_time_s": args.episode_ticks / lanesim.TICKS_PER_SECOND,
                  "decision_interval": env.decision_interval, "game_mix": mix, "actions": "uniform random among the allowed"}
        result = measure("env", params, "simulation ticks per second", lambda: play_whole_episode(env, args.episode_ticks, rng), sizes["repeats"], args.profile)
        busy = result["machine"]["during"]["cpu_utilization_percent_mean"]
        result["bound_by"] = (f"the CPU: {threads} thread(s) step the games and nothing else is timed. The sampled CPU utilization averaged "
                              f"{shown(busy, '.0f')}% of {logical} logical cores, which also holds the untimed drawing of actions on one thread. "
                              f"{threads} busy thread(s) alone are {100 * threads / logical:.0f}%.")
        results.append(result)
        keep(doc, result)
        del env
    add_scaling(results)
    print("    CPU scaling of the environment, from the medians above:")
    for result in results:
        scaling = result["scaling"]
        if scaling:
            print(f"      games {result['params']['games']:>5}  threads {result['params']['threads']:>2}  speed-up against one thread "
                  f"{scaling['speed_up_against_one_thread']:.2f} ({scaling['speed_up_at_least']:.2f} to {scaling['speed_up_at_most']:.2f})  "
                  f"efficiency {100 * scaling['efficiency']:.0f}%")
    return results


# ---------------------------------------------------------------------------------------------
# interface: the engine alone against the environment, on one core, by the native program.


def env_bench_program(args) -> Path:
    if args.env_bench_exe:
        return args.env_bench_exe
    root = os.environ.get("LANESIM_BUILD_ROOT") or f"C:/Users/{os.environ.get('USERNAME', '')}/.cache/lanesim-build/engine"
    return Path(root) / "clang-release" / ("lanesim_env_bench.exe" if machine.WINDOWS else "lanesim_env_bench")


INTERFACE_PARTS = {"engine": "engine_seconds", "environment": "environment_seconds", "observe_and_mask": "observe_and_mask_seconds", "state_copy": "state_copy_seconds"}


def bench_interface(args, rules, sizes: dict, doc: dict) -> list[dict]:
    program = env_bench_program(args)
    if not program.is_file():
        raise SystemExit(f"{program} is not built. Run `cmake --build --preset clang-release --target lanesim_env_bench` in v2 after `source v2/env.sh`, "
                         "or pass --env-bench-exe.")
    command = [str(program), str(args.ruleset), str(args.seed), str(args.episode_ticks), str(sizes["interface_episodes"]), str(sizes["repeats"])]

    def run():
        done = subprocess.run(command, capture_output=True, text=True, check=False)
        if done.returncode != 0:
            raise SystemExit(f"{program.name} failed: {done.stderr.strip()}")
        return json.loads(done.stdout)

    report, watch = watched(run, child_threads=1)
    results = []
    for matchup in report["matchups"]:
        ticks = matchup["simulation_ticks_per_run"]
        seconds = {part: matchup[key] for part, key in INTERFACE_PARTS.items()}
        runs = []
        for i in range(report["runs"]):
            a, b, c, d = (seconds[part][i] for part in INTERFACE_PARTS)
            runs.append({"value": c / a, "interface_overhead": (b - a) / a,
                         "ns_per_simulation_tick": {part: 1e9 * seconds[part][i] / ticks for part in INTERFACE_PARTS},
                         "remainder_ns_per_simulation_tick": 1e9 * (b - a - c - d) / ticks,
                         "checks": matchup["checks"]})
        params = {"matchup": matchup["matchup"], "threads": 1, "seed": report["seed"], "episode_ticks": report["episode_ticks"],
                  "episodes_per_run": report["episodes_per_run"], "decision_interval": report["decision_interval"],
                  "observation_delay": report["observation_delay"], "simulation_ticks_per_run": ticks,
                  "environment_steps_per_run": matchup["environment_steps_per_run"], "views_per_run": matchup["views_per_run"],
                  "actions": "uniform random among the allowed", "program": program.name, "final_digest": matchup["final_digest"],
                  "mean_living_minions": matchup["mean_living_minions"], "mean_living_projectiles": matchup["mean_living_projectiles"],
                  "clock_pair_ns": report["clock_pair_ns"], "state_bytes": report["state_bytes"]}
        result = result_of("interface", params, "observe and mask time / engine time", args.profile, runs, watch)
        per_tick = {part: spread_of([run["ns_per_simulation_tick"][part] for run in runs]) for part in INTERFACE_PARTS}
        one_view_ns = per_tick["observe_and_mask"]["median"] * ticks / matchup["views_per_run"]
        result["interface"] = {
            "ns_per_simulation_tick": per_tick,
            "simulation_ticks_per_s": {part: 1e9 / per_tick[part]["median"] for part in ("engine", "environment")},
            "overhead_of_the_whole_interface": spread_of([run["interface_overhead"] for run in runs]),
            "remainder_ns_per_simulation_tick": statistics.median(run["remainder_ns_per_simulation_tick"] for run in runs),
            "one_view_ns": one_view_ns,
            "one_view_in_ticks": one_view_ns / per_tick["engine"]["median"],
            "criterion_b2": "passes in every run" if result["max"] < 1.0 else ("passes at the median, not in every run" if result["median"] < 1.0 else "fails"),
        }
        result["bound_by"] = (
            "one core throughout. The engine is bound by the arithmetic of the tick. Observe and mask are bound by building two views per "
            f"environment step, one per seat: at {report['decision_interval']} ticks per step that is half a view per tick, so the ratio doubles "
            "when the decision interval halves. The whole interface adds the views, one copy of the state per tick into the delay history, and a "
            "remainder: the counts of each tick, the decoding and checking of orders, the report"
            + (", and the scripted controller's decision on every tick." if matchup["matchup"] != "self_play_shaped" else "."))
        results.append(result)
        keep(doc, result)
    return results


# ---------------------------------------------------------------------------------------------
# inference and train: the networks.


def devices_for(choice: str, both: bool) -> list[str]:
    """The devices a command runs on: the one named, or with "auto" the GPU when there is one. `both` adds the CPU to "auto"."""
    import torch

    if choice != "auto":
        return [choice.split(":")[0]]
    if not torch.cuda.is_available():
        return ["cpu"]
    return ["cuda", "cpu"] if both else ["cuda"]


def prepare_torch(args, device_name: str):
    """PyTorch with the profile's limits applied. Returns the module, the device and the limits."""
    import torch

    device = torch.device(device_name)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    threads = profile_threads(args.profile, args.smoke)
    torch.set_num_threads(threads)
    limits = {"torch_threads": threads, "gpu_memory_cap_gb": None}
    if device.type == "cuda" and args.profile == "everyday":
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info(device)
        share = 0.6 * (free + torch.cuda.memory_reserved(device)) / total
        torch.cuda.set_per_process_memory_fraction(share, device)
        limits["gpu_memory_cap_gb"] = share * total / 2**30
    return torch, device, limits


def gpu_budget_gb(torch, device, limits: dict) -> float | None:
    """The GPU memory a size may use: the profile's cap, or without one all that is free now."""
    if device.type != "cuda":
        return None
    if limits["gpu_memory_cap_gb"] is not None:
        return limits["gpu_memory_cap_gb"]
    torch.cuda.empty_cache()
    return (torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_reserved(device)) / 2**30


def gpu_reading(during: dict) -> str:
    return (f"The sampled GPU utilization averaged {shown(during['gpu_utilization_percent_mean'], '.0f')}% "
            f"and peaked at {shown(during['gpu_utilization_percent_max'], '.0f')}%.")


def bench_inference(args, rules, sizes: dict, doc: dict) -> list[dict]:
    from lanesim.rl import policy

    results = []
    for spec in inference_specs(sizes, devices_for(args.device, both=True), args.widths, args.rows):
        torch, device, limits = prepare_torch(args, spec["device"])
        rows, width, steps = spec["rows"], spec["width"], spec["steps"]
        torch.manual_seed(args.seed)
        actor, critic = policy.Actor(width).to(device), policy.Critic(width).to(device)
        generator = torch.Generator(device=device).manual_seed(args.seed)
        rng = np.random.default_rng(args.seed)
        obs_host = rng.standard_normal((rows, lanesim.OBS_SIZE)).astype(np.float32)
        mask_host = np.ones((rows, lanesim.MASK_SIZE), dtype=np.uint8)
        no_reset = torch.zeros(1, rows, device=device)

        @torch.no_grad()
        def work():
            actor_h = torch.zeros(rows, width, device=device)
            critic_h = torch.zeros(rows, width, device=device)
            in_range = True
            begun = time.perf_counter()
            for _ in range(steps):
                obs = torch.from_numpy(obs_host).to(device)
                mask = torch.from_numpy(mask_host).to(device)
                logits, actor_h = actor(obs[None], actor_h, no_reset)
                _, critic_h = critic(obs[None], critic_h, no_reset)
                actions = policy.sample(policy.head_log_probs(logits[0], mask), generator).cpu().numpy()
                in_range = in_range and actions.shape == (rows, 4) and bool((actions >= 0).all() and (actions < lanesim.HEAD_SIZES).all())
            if device.type == "cuda":
                torch.cuda.synchronize()
            seconds = time.perf_counter() - begun
            return {"value": rows * steps / seconds, "seconds": seconds, "seconds_per_batch": seconds / steps,
                    "checks": {"actions_in_range": in_range, "hidden_state_moved": bool(actor_h.abs().sum() > 0 and critic_h.abs().sum() > 0)}}

        params = {"rows": rows, "steps": steps, "device": str(device), "width": width, **limits,
                  "includes": "host-to-device copy of observations and masks, actor and critic forward, sampling, device-to-host copy of actions"}
        result = measure("inference", params, "agent transitions per second, forward passes only", work, sizes["repeats"], args.profile)
        result["seconds_per_batch"] = statistics.median(run["seconds_per_batch"] for run in result["runs"])
        during = result["machine"]["during"]
        if device.type == "cuda":
            result["bound_by"] = ("the GPU or the fixed cost of each batched call on one Python thread. " + gpu_reading(during) +
                                  " A low average means the fixed cost of a call bounds the speed, and rows are then nearly free.")
        else:
            result["bound_by"] = (f"the CPU arithmetic of the networks on {limits['torch_threads']} PyTorch thread(s). The sampled CPU utilization "
                                  f"averaged {shown(during['cpu_utilization_percent_mean'], '.0f')}%.")
        results.append(result)
        keep(doc, result)
    return results


def run_training(args, sizes: dict, spec: dict, torch, device, limits: dict) -> dict:
    """One training size: a warm-up iteration and the timed ones, or with `soak_s` in the spec as many as fit in that time."""
    from lanesim.rl import selfplay, train

    cfg = train_config(spec, args)
    train.check_budget(cfg, args.confirm_long_run)
    trainer = train.Trainer(cfg)
    games, rollout = spec["games"], spec["rollout"]

    # Rollouts from the start of a game would time the empty first minute, so the games are played forward first.
    rng = np.random.default_rng(args.seed)
    for _ in range(int(sizes["train_start_game_time_s"] * lanesim.TICKS_PER_SECOND / cfg.decision_interval)):
        trainer.env.step(random_actions(trainer.env.mask, rng))
    start_tick = trainer.env.tick(0)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def work():
        before = dict(trainer.counters)
        tick_before, digest_before = trainer.env.tick(0), trainer.env.digest(0)
        line = trainer.iterate()
        finite = all(math.isfinite(line[key]) for key in ("policy_loss", "value_loss", "approx_kl", "entropy"))
        # Game 0 is rollout * interval ticks further, unless an episode was cut on the way.
        advanced = trainer.env.tick(0) - tick_before == rollout * cfg.decision_interval or line["episode_ends"]["TRUNCATED"] > 0
        return {
            "value": line["agent_transitions_per_s"],
            "environment_steps_per_s": line["environment_steps_per_s"],
            "wall_s": line["wall_s"],
            "errors": {"failed_episodes": line["episode_ends"]["FAILED"], "refused_episodes": line["episode_ends"]["REFUSED"]},
            "checks": {
                "counters_advanced_as_expected": line["agent_transitions"] - before["agent_transitions"] == rollout * selfplay.agent_rows(cfg)
                and line["simulation_ticks"] - before["simulation_ticks"] == rollout * games * cfg.decision_interval,
                "game_advanced_as_expected": advanced and trainer.env.digest(0) != digest_before,
                "losses_finite": finite,
                "no_failed_or_refused_episode": line["episode_ends"]["FAILED"] == 0 and line["episode_ends"]["REFUSED"] == 0,
            },
        }

    params = {"games": games, "rollout": rollout, "agent_rows": selfplay.agent_rows(cfg), "threads": spec["threads"], "device": str(device),
              "width": spec["width"], "epochs": cfg.epochs, "minibatches": cfg.minibatches, "decision_interval": cfg.decision_interval,
              "controller_share": cfg.controller_share, "controllers": list(cfg.controllers), "episode_ticks": cfg.episode_ticks,
              "start_book": Path(cfg.start_book).name if cfg.start_book else None,
              "game_time_at_start_s": start_tick / lanesim.TICKS_PER_SECOND, **limits}
    unit = "agent transitions per second"
    if "soak_s" not in spec:
        result = measure("train", params, unit, work, sizes["repeats"], args.profile)
    else:
        params["soak_s"] = spec["soak_s"]

        def soak():
            work()
            runs, begun = [], time.perf_counter()
            while len(runs) < spec["iterations"] - 1 and (len(runs) < 2 or time.perf_counter() - begun < spec["soak_s"]):
                runs.append(work())
            return runs

        runs, watch = watched(soak)
        result = result_of("soak", params, unit, args.profile, runs, watch, blocks=SOAK_BLOCKS)

    during = result["machine"]["during"]
    result["wall_share"] = {part: statistics.median(run["wall_s"][part] / run["wall_s"]["total"] for run in result["runs"])
                            for part in ("environment", "inference", "update")}
    # A soak's drift compares its first block with its last, the blocks its spread is taken over.
    result["drift"] = drift_of(result["values"], during, SOAK_BLOCKS if "soak_s" in spec else 4)
    result["estimated_memory_gb"] = train_memory_gb(spec, selfplay.agent_rows(cfg), cfg.minibatches)
    result["process_ram_gb"] = machine.process_ram_gb()
    result["peak_process_ram_gb"] = machine.peak_process_ram_gb()
    result["peak_gpu_memory_gb"] = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None
    largest = max(result["wall_share"], key=result["wall_share"].get)
    result["bound_by"] = (f"the {largest}, {100 * result['wall_share'][largest]:.0f}% of the wall time. " + (gpu_reading(during) + " " if device.type == "cuda" else "") +
                          f"The sampled CPU utilization averaged {shown(during['cpu_utilization_percent_mean'], '.0f')}% with {spec['threads']} environment thread(s).")
    return result


def bench_train(args, rules, sizes: dict, doc: dict) -> list[dict]:
    from lanesim.rl import selfplay

    device_name = devices_for(args.device, both=False)[0]
    torch, device, limits = prepare_torch(args, device_name)
    specs = train_specs(sizes, device_name, profile_threads(args.profile, args.smoke), args.train_games, args.widths, args.train_rollout)
    results = []
    ran = []
    for spec in specs:
        cfg = train_config(spec, args)
        needs = train_memory_gb(spec, selfplay.agent_rows(cfg), cfg.minibatches)
        if reason := memory_refusal(needs, gpu_budget_gb(torch, device, limits)):
            doc["skipped"].append(skipped("train", spec, needs, reason))
            continue
        results.append(run_training(args, sizes, spec, torch, device, limits))
        keep(doc, results[-1])
        ran.append(spec)
        gc.collect()
    if not results or args.no_soak:
        return results
    # The soak repeats the fastest size, the one a night of training would use.
    fastest = ran[max(range(len(results)), key=lambda i: results[i]["median"])]
    results.append(run_training(args, sizes, soak_spec(sizes, fastest), torch, device, limits))
    keep(doc, results[-1])
    return results


# ---------------------------------------------------------------------------------------------
# project: what a stretch of training holds.


def in_minutes(rate: float) -> dict:
    """The agent transitions of BUDGET_MINUTES of uninterrupted training at `rate` per second.
    Evaluations and checkpoints are not in it."""
    return {str(count): rate * 60 * count for count in BUDGET_MINUTES}


def project(result: dict, rest_of_machine_w: float) -> dict:
    """What BUDGET_MINUTES and nights of 6, 7 and 8 hours hold at the speed of one `train` or `soak` result."""
    params = result["params"]
    steps_per_transition = params["games"] / params["agent_rows"]
    ticks_per_transition = steps_per_transition * params["decision_interval"]
    gpu_w = result["machine"]["during"].get("gpu_power_w_mean")
    out = {
        "from": {"benchmark": result["benchmark"], "profile": result["profile"], "flags": result["flags"], "params": params},
        "power": {"gpu_w_sampled_mean": gpu_w, "rest_of_machine_w_assumed": rest_of_machine_w,
                  "kwh_per_night": {str(hours): None if gpu_w is None else (gpu_w + rest_of_machine_w) * hours / 1000 for hours in NIGHT_HOURS}},
        "rates": {},
    }
    for name in ("median", "min", "max"):
        rate = result[name]
        nights = {}
        for hours in NIGHT_HOURS:
            transitions = rate * hours * 3600
            nights[str(hours)] = {
                "agent_transitions": transitions,
                "environment_steps": transitions * steps_per_transition,
                "simulation_ticks": transitions * ticks_per_transition,
                "game_hours": transitions * ticks_per_transition / lanesim.TICKS_PER_SECOND / 3600,
                "nights_for": {f"{target:.0e}": target / transitions for target in TARGETS},
            }
        out["rates"][name] = {"agent_transitions_per_s": rate, "agent_transitions_in_minutes": in_minutes(rate), "nights": nights}
    return out


def print_projection(projection: dict, smoke: bool) -> None:
    source = projection["from"]
    p = source["params"]
    print(f"projection from the {source['benchmark']} result: profile {source['profile']}, games {p['games']}, width {p['width']}, {p['device']}")
    if smoke:
        print("    SMOKE sizes: these numbers are not representative and are no feasibility estimate.")
    if source["profile"] == "everyday":
        print("    The everyday profile leaves the machine usable. A dedicated night needs the overnight profile, measured on an idle machine.")
    for name, rate in projection["rates"].items():
        print(f"    at the {name} of the repeats, {rate['agent_transitions_per_s']:,.0f} agent transitions per second:")
        print("      training alone, evaluations not counted: "
              + ", ".join(f"{count} min {transitions:.2e}" for count, transitions in rate["agent_transitions_in_minutes"].items()))
        for hours, night in rate["nights"].items():
            needed = ", ".join(f"{target}: {count:,.1f}" for target, count in night["nights_for"].items())
            print(f"      {hours} h night  {night['agent_transitions']:.2e} agent transitions  {night['environment_steps']:.2e} environment steps  "
                  f"{night['simulation_ticks']:.2e} simulation ticks  {night['game_hours']:>9,.0f} game-hours   nights for {needed}")
    power = projection["power"]
    if power["gpu_w_sampled_mean"] is None:
        print("    energy: unknown, the GPU's power draw was not sampled")
    else:
        energy = ", ".join(f"{hours} h: {kwh:.2f} kWh" for hours, kwh in power["kwh_per_night"].items())
        print(f"    energy per night: {energy}. That is the GPU's sampled mean of {power['gpu_w_sampled_mean']:.0f} W plus "
              f"{power['rest_of_machine_w_assumed']:.0f} W ASSUMED for the rest of the machine, which is not measured.")
    flags = source["flags"]
    if flags["contended"] or flags["thermal"]:
        print(f"    The source run was FLAGGED ({'; '.join(flags['reasons'])}). No architectural conclusion should be drawn from it alone.")


def print_projections(doc: dict, rest_of_machine_w: float) -> list[dict]:
    """A line per training size, then the whole projection of the soak and of the fastest size of the sweep."""
    trained = [r for r in doc["results"] if r["benchmark"] in ("train", "soak")]
    if not trained:
        return []
    projections = [project(result, rest_of_machine_w) for result in trained]
    print(f"projections, profile {doc['profile']}. Every training size at the median of its repeats, for a 7-hour night:")
    for result, projection in zip(trained, projections):
        night = projection["rates"]["median"]["nights"]["7"]
        p = result["params"]
        print(f"    {result['benchmark']:<5} games {p['games']:>5}  width {p['width']:>3}  {result['median']:>9,.0f} agent transitions/s  "
              f"{night['agent_transitions']:.2e} agent transitions  {night['game_hours']:>9,.0f} game-hours  nights for 1e+09: {night['nights_for']['1e+09']:,.1f}"
              + ("  FLAGGED" if result["flags"]["contended"] or result["flags"]["thermal"] else ""))
    sweep = [i for i, r in enumerate(trained) if r["benchmark"] == "train"]
    soaks = [i for i, r in enumerate(trained) if r["benchmark"] == "soak"]
    detailed = soaks + ([max(sweep, key=lambda i: trained[i]["median"])] if sweep else [])
    for i in detailed:
        print_projection(projections[i], doc["smoke"])
    return projections


# ---------------------------------------------------------------------------------------------
# plan: what a run would do, without running it.


def env_rate(threads: int) -> float:
    return estimate("env_ticks_per_s_one_thread") * threads * (1.0 if threads == 1 else estimate("env_thread_efficiency"))


def nearest(table: dict, width: int):
    return table[min(table, key=lambda key: abs(key - width))]


def inference_batch_s(device: str, rows: int, width: int) -> float:
    if device == "cuda":
        return estimate("inference_s_per_batch_cuda")
    return max(0.001, estimate("inference_s_per_batch_cpu") * rows / 256 * (width / 128) ** 2)


def iteration_s(spec: dict, rows: int, epochs: int, interval: int) -> dict:
    """One training iteration from the estimates: its three parts in seconds."""
    update_rate = nearest(estimate("update_row_epochs_per_s_cuda"), spec["width"]) / (1.0 if spec["device"] == "cuda" else estimate("update_cpu_slowdown"))
    return {"environment": spec["rollout"] * spec["games"] * interval / env_rate(spec["threads"]),
            "inference": spec["rollout"] * inference_batch_s(spec["device"], rows, spec["width"]),
            "update": epochs * spec["rollout"] * rows / update_rate}


def plan_rows(args, sizes: dict, commands: tuple[str, ...]) -> list[dict]:
    """One row per measurement of a run: what it is, how long it should take and what it holds."""
    from lanesim.rl import selfplay

    overhead = estimate("measurement_overhead_s")
    passes = sizes["repeats"] + 1
    threads = profile_threads(args.profile, args.smoke)
    rows = []
    if "env" in commands:
        for spec in env_specs(sizes, threads, args.games, args.threads):
            ticks = spec["games"] * args.episode_ticks
            seconds = passes * ticks / env_rate(spec["threads"]) * estimate("env_loop_overhead") + overhead
            rows.append({"benchmark": "env", "what": f"games {spec['games']}, threads {spec['threads']}", "passes": passes, "seconds": seconds, "seconds_at_most": None,
                         "cores": spec["threads"], "host_new_gb": env_bytes(spec["games"]) / 2**30,
                         "host_gb": env_bytes(spec["games"]) / 2**30 + PROCESS_BASELINE_GB["cpu"], "gpu_gb": 0.0, "flag": False,
                         "how": f"{passes} passes x {ticks:,} simulation ticks / ({env_rate(spec['threads']):,.0f} ticks/s) x loop overhead"})
    if "interface" in commands:
        ticks = args.episode_ticks * sizes["interface_episodes"]
        seconds = 3 * (passes * ticks * estimate("interface_s_per_tick") + args.episode_ticks * 7e-6) + overhead
        rows.append({"benchmark": "interface", "what": f"3 kinds of game, {sizes['interface_episodes']} episode(s) per run", "passes": passes, "seconds": seconds,
                     "seconds_at_most": None, "cores": 1, "host_new_gb": 0.05, "host_gb": 0.05, "gpu_gb": 0.0, "flag": False,
                     "how": f"3 games x {passes} passes x {ticks:,} simulation ticks x {1e6 * estimate('interface_s_per_tick'):.1f} microseconds, and one recording pass each"})
    if "inference" in commands:
        for spec in inference_specs(sizes, devices_for(args.device, both=True), args.widths, args.rows):
            batch = inference_batch_s(spec["device"], spec["rows"], spec["width"])
            rows.append({"benchmark": "inference", "what": f"{spec['device']}, width {spec['width']}, rows {spec['rows']}", "passes": passes,
                         "seconds": passes * spec["steps"] * batch + overhead, "seconds_at_most": None, "cores": threads if spec["device"] == "cpu" else 1,
                         "host_new_gb": 0.0, "host_gb": PROCESS_BASELINE_GB[spec["device"]], "gpu_gb": 0.05 if spec["device"] == "cuda" else 0.0, "flag": False,
                         "how": f"{passes} passes x {spec['steps']} batched decisions x {1000 * batch:.1f} ms"})
    if "train" in commands:
        from lanesim.rl import budget

        device = devices_for(args.device, both=False)[0]
        specs = train_specs(sizes, device, threads, args.train_games, args.widths, args.train_rollout)
        floor = estimate("b1_floor_agent_transitions_per_s")
        needs_flag = bool(specs) and sum(planned_agent_transitions(s, args) for s in specs) + max(
            planned_agent_transitions(soak_spec(sizes, s), args) for s in specs) > budget.LONG_RUN_AGENT_TRANSITIONS
        fastest = None
        for spec in specs:
            cfg = train_config(spec, args)
            agent_rows = selfplay.agent_rows(cfg)
            parts = iteration_s(spec, agent_rows, cfg.epochs, cfg.decision_interval)
            one = sum(parts.values())
            transitions = spec["rollout"] * agent_rows
            forward = sizes["train_start_game_time_s"] * lanesim.TICKS_PER_SECOND * spec["games"] / env_rate(spec["threads"]) * estimate("env_loop_overhead")
            needs = train_memory_gb(spec, agent_rows, cfg.minibatches)
            if fastest is None or transitions / one > fastest[1]:
                fastest = (spec, transitions / one, needs, forward, agent_rows)
            rows.append({"benchmark": "train", "what": f"games {spec['games']}, width {spec['width']}, rollout {spec['rollout']}, {agent_rows} agent rows, {device}",
                         "passes": spec["iterations"], "seconds": forward + spec["iterations"] * one + overhead,
                         "seconds_at_most": forward + spec["iterations"] * max(one, transitions / floor) + overhead, "cores": spec["threads"],
                         "host_new_gb": needs["host_new_gb"], "host_gb": needs["host_gb"], "gpu_gb": needs["gpu_gb"], "flag": needs_flag,
                         "how": f"{sizes['train_start_game_time_s']:.0f} s of game time played forward, then {spec['iterations']} iterations of "
                                f"{transitions:,} agent transitions at {parts['environment']:.2f} + {parts['inference']:.2f} + {parts['update']:.2f} s "
                                f"(environment, inference, update: {transitions / one:,.0f} agent transitions/s)"})
        if fastest and not args.no_soak:
            spec, _, needs, forward, agent_rows = fastest
            rows.append({"benchmark": "soak", "what": f"the fastest size of the sweep for {sizes['soak_s']:.0f} s. Shown: games {spec['games']}, width {spec['width']}",
                         "passes": None, "seconds": forward + sizes["soak_s"] + overhead, "seconds_at_most": None, "cores": spec["threads"],
                         "host_new_gb": needs["host_new_gb"], "host_gb": needs["host_gb"], "gpu_gb": needs["gpu_gb"], "flag": needs_flag,
                         "how": "the played-forward start, then a fixed time of training"})
    return rows


def minutes(seconds: float) -> str:
    return f"{seconds / 60:.1f} min" if seconds >= 90 else f"{seconds:.0f} s"


def print_plan(args, sizes: dict) -> None:
    import torch

    rows = plan_rows(args, sizes, ("env", "interface", "inference", "train"))
    mode = "SMOKE" if args.smoke else "full"
    cores, logical = machine.physical_cores(), os.cpu_count()
    print("=" * 100)
    print(f"plan of `f0_bench.py all`   size: {mode}   profile: {args.profile}   NOTHING RUNS. Every duration is an ESTIMATE, not a measurement.")
    print(f"profile {args.profile}: {PROTOCOL['profiles'][args.profile]}")
    print(f"this machine: {cores} physical and {logical} logical cores, {shown(machine.available_ram_gb(), '.1f')} GB of memory free now"
          + (f", {torch.cuda.mem_get_info()[0] / 2**30:.1f} GB of GPU memory free now" if torch.cuda.is_available() else ", no GPU for PyTorch"))
    print(f"each measurement: 1 warm-up pass and {sizes['repeats']} timed repeats. A whole episode is {args.episode_ticks:,} simulation ticks, "
          f"{args.episode_ticks / lanesim.TICKS_PER_SECOND / 60:.0f} minutes of game time.")
    print("=" * 100)
    print(f"{'benchmark':<10} {'passes':>6} {'estimate':>9} {'at most':>9} {'cores':>5} {'host RAM':>9} {'GPU mem':>8} {'flag':>5}  measurement")
    for row in rows:
        print(f"{row['benchmark']:<10} {'-' if row['passes'] is None else row['passes']:>6} {minutes(row['seconds']):>9} "
              f"{'' if row['seconds_at_most'] is None else minutes(row['seconds_at_most']):>9} {row['cores']:>5} {row['host_gb']:>6.2f} GB {row['gpu_gb']:>5.2f} GB "
              f"{'yes' if row['flag'] else 'no':>5}  {row['what']}")
    print("-" * 100)
    for name in ("env", "interface", "inference", "train", "soak"):
        mine = [row for row in rows if row["benchmark"] == name]
        if mine:
            most = sum(row["seconds_at_most"] or row["seconds"] for row in mine)
            print(f"{name:<10} {len(mine):>3} measurement(s)  estimate {minutes(sum(row['seconds'] for row in mine)):>9}   at most {minutes(most):>9}   "
                  f"cores {max(row['cores'] for row in mine)}   host RAM {max(row['host_gb'] for row in mine):.2f} GB   GPU memory {max(row['gpu_gb'] for row in mine):.2f} GB")
    total = sum(row["seconds"] for row in rows)
    most = sum(row["seconds_at_most"] or row["seconds"] for row in rows)
    print(f"{'all':<10} {len(rows):>3} measurement(s)  estimate {minutes(total):>9}   at most {minutes(most):>9}   "
          f"cores {max(row['cores'] for row in rows)}   host RAM {max(row['host_gb'] for row in rows):.2f} GB   GPU memory {max(row['gpu_gb'] for row in rows):.2f} GB")
    print("\"at most\" prices the training at the B1 floor of 10,000 agent transitions per second. Starting Python, PyTorch and CUDA adds under a minute.")
    shown_cfg = train_config({"games": 1, "rollout": 1, "threads": 1, "device": "cpu", "width": 1, "iterations": 1}, args)
    print(f"train and soak: {100 * shown_cfg.controller_share:.0f}% of the games have a controller at seat 1 ({', '.join(shown_cfg.controllers)}) and give 1 agent "
          "transition per environment step, the others 2. --controller-share 1 measures the setting of pilots P1a to P1c.")
    if any(row["flag"] for row in rows):
        print("The training benchmark and its soak at this size need --confirm-long-run: only the owner approves that.")
    free_ram = machine.available_ram_gb()
    tight = [row for row in rows if free_ram is not None and row["host_new_gb"] * MEMORY_MARGIN > free_ram]
    print(f"memory guard: {PROTOCOL['memory_guard']}." + (f" With the memory free now, {len(tight)} measurement(s) would be skipped." if tight else ""))
    print("\nhow each estimate was derived:")
    for name in ("env", "interface", "inference", "train", "soak"):
        mine = [row for row in rows if row["benchmark"] == name]
        # The first of each kind shows the rule, and the last the largest size.
        for row in mine[:1] + mine[1:][-1:]:
            print(f"  {row['benchmark']:<10} {row['what']}: {row['how']}")
    print("the numbers behind them:")
    for name, (value, source) in ESTIMATES.items():
        print(f"  {name} = {value}: {source}")
    print(f"  host RAM = the arrays' shapes and {PROCESS_BASELINE_GB} GB for the process itself. GPU memory = the rollout's arrays and "
          f"{ACTIVATION_FLOATS} floats per step, row and unit of width for one minibatch of the update, an assumption.")


# ---------------------------------------------------------------------------------------------
# Printing.


def shown(value, form: str) -> str:
    return "unknown" if value is None else format(value, form)


def print_protocol(doc: dict) -> None:
    print("=" * 100)
    print(f"lanesim F0 benchmark   mode: {'SMOKE (numbers are not representative)' if doc['smoke'] else 'full'}   profile: {doc['profile']}")
    print(f"commit {doc['git_commit']}   ruleset {doc['ruleset_hash'][:16]}   mechanics version {doc['mechanics_version']}")
    m = doc["machine"]
    print(f"{m['cpu_model']}, {m['physical_cores']} physical and {m['logical_cores']} logical cores, numbers from {m['source']}")
    print("protocol:")
    print(f"  warm-up: {PROTOCOL['warm_up']}")
    print(f"  timed repeats: {doc['repeats']}. Reported: {PROTOCOL['reported']}")
    print(f"  machine: {PROTOCOL['machine']}")
    c, t = PROTOCOL["contended_when"], PROTOCOL["thermal_when"]
    print(f"  contended when the CPU utilization before the run is above {c['cpu_utilization_before_percent_above']:.0f}%, other processes use more than "
          f"{c['other_cpu_utilization_during_percent_above']:.0f}% of the CPU during it, another process holds more than {c['other_gpu_memory_gb_above']} GB of GPU memory")
    print(f"    or the GPU is more than {c['other_gpu_utilization_percent_above']:.0f}% busy, or the repeats spread by more than {100 * c['spread_above']:.0f}%")
    print(f"  soak: {PROTOCOL['soak_spread']}")
    print(f"  thermal when the GPU reaches {t['gpu_temperature_c_at_least']:.0f} C or reports a slowdown reason, or the CPU frequency falls under "
          f"{100 * t['cpu_frequency_share_of_nominal_below']:.0f}% of its nominal one")
    print(f"  profile {doc['profile']}: {PROTOCOL['profiles'][doc['profile']]}")
    print(f"  {PROTOCOL['flagged_runs']}")
    print(f"  {PROTOCOL['bound_by']}")
    print(f"  {PROTOCOL['memory_guard']}")
    print("units: " + "; ".join(f"{name} = {meaning}" for name, meaning in PROTOCOL["units"].items()))
    print("=" * 100)


def print_result(result: dict) -> None:
    p = result["params"]
    what = {"env": lambda: f"env        games {p['games']:>5}  threads {p['threads']:>2}",
            "interface": lambda: f"interface  {p['matchup']:<16} 1 thread",
            "inference": lambda: f"inference  rows {p['rows']:>6}  width {p['width']:>3}  {p['device']}",
            "train": lambda: f"train      games {p['games']:>5}  width {p['width']:>3}  rollout {p['rollout']}  threads {p['threads']}  {p['device']}",
            "soak": lambda: f"soak       games {p['games']:>5}  width {p['width']:>3}  {p['soak_s']:.0f} s, {len(result['values'])} iterations  {p['device']}",
            }[result["benchmark"]]()
    form = ".3f" if result["benchmark"] == "interface" else ",.0f"
    print(f"{what}  median {result['median']:>12{form}}  min {result['min']:>12{form}}  max {result['max']:>12{form}}  "
          f"spread {100 * result['spread']:>4.1f}%  {result['unit']}")
    if "block_medians" in result["spread_over"]:
        print(f"    the spread is over {result['spread_over']['what']}: " + ", ".join(f"{value:,.0f}" for value in result["spread_over"]["block_medians"]))
    during, before = result["machine"]["during"], result["machine"]["before"]
    print(f"    machine: CPU before {shown(before['cpu_utilization_percent'], '.0f')}%, during mean {shown(during['cpu_utilization_percent_mean'], '.0f')}% "
          f"(this program {shown(during['own_cpu_utilization_percent_mean'], '.0f')}%, others {shown(during['other_cpu_utilization_percent_mean'], '.0f')}%), "
          f"lowest clock {shown(during['cpu_frequency_share_min'], '.2f')} of nominal, "
          f"RAM free min {shown(during['available_ram_gb_min'], '.1f')} GB, GPU mean {shown(during['gpu_utilization_percent_mean'], '.0f')}% "
          f"max {shown(during['gpu_utilization_percent_max'], '.0f')}%, {shown(during['gpu_memory_used_gb_max'], '.1f')} GB, "
          f"{shown(during['gpu_temperature_c_max'], '.0f')} C, {shown(during['gpu_power_w_mean'], '.0f')} W mean")
    if result["benchmark"] == "interface":
        detail = result["interface"]
        ns = detail["ns_per_simulation_tick"]
        print("    nanoseconds per simulation tick, median (min to max): " + ", ".join(
            f"{part.replace('_', ' ')} {ns[part]['median']:,.0f} ({ns[part]['min']:,.0f} to {ns[part]['max']:,.0f})" for part in INTERFACE_PARTS)
              + f", remainder {detail['remainder_ns_per_simulation_tick']:,.0f}")
        whole = detail["overhead_of_the_whole_interface"]
        print(f"    criterion B2, observe and mask / engine: {result['median']:.3f} ({result['min']:.3f} to {result['max']:.3f}): {detail['criterion_b2']}. "
              f"One view costs {detail['one_view_in_ticks']:.2f} ticks.")
        print(f"    the whole interface, (environment - engine) / engine: {whole['median']:.3f} ({whole['min']:.3f} to {whole['max']:.3f}).  "
              f"Engine {detail['simulation_ticks_per_s']['engine']:,.0f}, environment {detail['simulation_ticks_per_s']['environment']:,.0f} simulation ticks per second.")
    if result["benchmark"] in ("train", "soak"):
        share, drift = result["wall_share"], result["drift"]
        print(f"    wall time: environment {100 * share['environment']:.0f}%, inference {100 * share['inference']:.0f}%, update {100 * share['update']:.0f}%   "
              f"process RAM {shown(result['process_ram_gb'], '.2f')} GB now, {shown(result['peak_process_ram_gb'], '.2f')} GB at its peak since the start, "
              + ("no GPU used" if result["peak_gpu_memory_gb"] is None else f"peak GPU memory {result['peak_gpu_memory_gb']:.2f} GB"))
        print(f"    drift: {drift['first']:,.0f} at the start, {drift['last']:,.0f} at the end ({100 * drift['relative_change']:+.1f}%). GPU "
              f"{shown(drift['gpu_temperature_c_first'], '.0f')} C then {shown(drift['gpu_temperature_c_last'], '.0f')} C. This compares {drift['compares']}.")
    print(f"    bound by: {result['bound_by']}")
    print(f"    errors: {result['errors']}")
    if not result["work_ran"]:
        print(f"    THE TIMED WORK DID NOT RUN AS EXPECTED: {[name for name, ok in result['checks'].items() if not ok]}")
    flags = result["flags"]
    if flags["contended"] or flags["thermal"]:
        marks = " and ".join(name for name in ("contended", "thermal") if flags[name])
        print(f"    FLAGGED {marks}: {'; '.join(flags['reasons'])}.")
        print("    No architectural conclusion should be drawn from this run alone.")


def versions() -> dict:
    out = {"python": sys.version.split()[0], "numpy": np.__version__}
    for package in ("lanesim", "torch", "psutil"):
        try:
            out[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            out[package] = None
    return out


def save(doc: dict, patience_s: float = 10.0) -> Path:
    """Writes the results file. A sync client or a virus scanner can hold it for a moment, so a refusal is retried for `patience_s`."""
    path = OUT / doc["file"]
    OUT.mkdir(exist_ok=True)
    partial = path.with_suffix(".partial")
    give_up = time.monotonic() + patience_s
    while True:
        try:
            partial.write_text(json.dumps(doc, indent=1), encoding="utf-8")
            partial.replace(path)
            return path
        except PermissionError:
            if time.monotonic() > give_up:
                raise
            time.sleep(0.2)


def keep(doc: dict, result: dict) -> None:
    """Prints a result and saves the file at once, so that a run that breaks off keeps what it measured.
    A save that fails here ends nothing: the next one writes every result again."""
    doc["results"].append(result)
    print_result(result)
    sys.stdout.flush()
    try:
        save(doc)
    except OSError as refusal:
        print(f"    not saved yet: {refusal}", file=sys.stderr)


def git_commit() -> str | None:
    try:
        done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=V2, capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def newest_trained_results() -> list[tuple[Path, dict]]:
    """The newest results file with a training result, for each profile."""
    found: dict = {}
    for path in sorted(OUT.glob("f0_*.json"), reverse=True):
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("schema") == SCHEMA and doc["profile"] not in found and any(r["benchmark"] in ("train", "soak") for r in doc["results"]):
            found[doc["profile"]] = (path, doc)
    if not found:
        raise SystemExit(f"no results file of this version with a train benchmark in {OUT}: run the train benchmark first, or pass --results")
    return [found[profile] for profile in sorted(found)]


SCHEMA = 3
BENCHMARKS = {"env": bench_env, "interface": bench_interface, "inference": bench_inference, "train": bench_train}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=(*BENCHMARKS, "all", "project", "plan"))
    parser.add_argument("--smoke", action="store_true", help="small sizes, at most 2 threads: proves the harness only")
    parser.add_argument("--profile", choices=("everyday", "overnight"), default="everyday")
    parser.add_argument("--device", default="auto", help="cpu, cuda, or auto: the GPU when there is one, and for inference the CPU as well")
    parser.add_argument("--confirm-long-run", action="store_true",
                        help="the owner approved the training benchmark at a size above 200,000 agent transitions")
    parser.add_argument("--ruleset", type=Path, default=V2 / "data" / "ruleset.toml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episode-ticks", type=int, default=18000, help="the length of an episode: 18000 simulation ticks are 10 minutes")
    parser.add_argument("--widths", type=int, nargs="+", help="inference and train: the widths of the networks, in place of the sweep")
    parser.add_argument("--games", type=int, nargs="+", help="env: the batch sizes, in place of the sweep")
    parser.add_argument("--threads", type=int, nargs="+", help="env: the thread counts, in place of the sweep")
    parser.add_argument("--rows", type=int, nargs="+", help="inference: the batch sizes, in place of the sweep")
    parser.add_argument("--train-games", type=int, nargs="+", help="train: the batch sizes, in place of the sweep")
    parser.add_argument("--train-rollout", type=int)
    parser.add_argument("--controller-share", type=float,
                        help="train: the share of games with a scripted controller at seat 1, the trainer's 0.25 by default. Pilots P1a to P1c use 1")
    parser.add_argument("--controllers", nargs="+", choices=[kind.name for kind in lanesim.BotKind], help="train: those controllers, LAST_HITTER and PUSHER by default")
    parser.add_argument("--start-book", type=Path, help="train: a training start book that every episode begins from. Pilots P1a and P1b use one, with --episode-ticks")
    parser.add_argument("--no-soak", action="store_true", help="train: the sweep alone, without the ten minutes of uninterrupted training after it")
    parser.add_argument("--env-bench-exe", type=Path, help="interface: the native program, $LANESIM_BUILD_ROOT/clang-release/lanesim_env_bench by default")
    parser.add_argument("--results", type=Path, nargs="+", help="project: the results files to read, the newest with a train result of each profile by default")
    parser.add_argument("--rest-of-machine-watts", type=float, default=REST_OF_MACHINE_W,
                        help="project: the assumed power of everything but the GPU, for the energy of a night")
    args = parser.parse_args(argv)
    sizes = SIZES["smoke" if args.smoke else "full"]

    if args.command == "project":
        sources = [(path, json.loads(path.read_text(encoding="utf-8"))) for path in args.results] if args.results else newest_trained_results()
        for path, doc in sources:
            print(f"results file: {path}")
            print_protocol(doc)
            print_projections(doc, args.rest_of_machine_watts)
        return 0
    if args.command == "plan":
        print_plan(args, sizes)
        return 0

    if args.smoke and (args.threads and max(args.threads) > SMOKE_THREADS):
        parser.error(f"--smoke runs on at most {SMOKE_THREADS} threads")
    names = tuple(BENCHMARKS) if args.command == "all" else (args.command,)
    if "train" in names:
        device = devices_for(args.device, both=False)[0]
        check_training_budget(train_specs(sizes, device, profile_threads(args.profile, args.smoke), args.train_games, args.widths, args.train_rollout), sizes, args)
    rules = lanesim.load_ruleset(args.ruleset)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    doc = {
        "schema": SCHEMA,
        "file": f"f0_{stamp}_{args.command}_{'smoke' if args.smoke else args.profile}.json",
        "complete": False,
        "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": args.command,
        "smoke": args.smoke,
        "profile": args.profile,
        "repeats": sizes["repeats"],
        "sizes": sizes,
        "git_commit": git_commit(),
        "ruleset_hash": rules.hash.hex(),
        "mechanics_version": int(lanesim.MECHANICS_VERSION),
        "versions": versions(),
        "machine": machine.static(),
        "protocol": PROTOCOL,
        "results": [],
        "skipped": [],
    }
    print_protocol(doc)
    for name in names:
        BENCHMARKS[name](args, rules, sizes, doc)
    doc["projections"] = print_projections(doc, args.rest_of_machine_watts)
    if doc["skipped"]:
        print(f"{len(doc['skipped'])} size(s) were SKIPPED by the memory guard and are recorded in the results file.")

    doc["complete"] = True
    print(f"saved {save(doc)}")
    return 0 if all(result["work_ran"] for result in doc["results"]) else 1


if __name__ == "__main__":
    sys.exit(main())
