"""Throughput benchmarks for the learning interface and the trainer.

    python v2/bench/f0_bench.py env --smoke         # the environment alone
    python v2/bench/f0_bench.py inference --smoke   # the networks alone
    python v2/bench/f0_bench.py train --smoke       # PPO end to end
    python v2/bench/f0_bench.py project             # nights of training, from a results file
    python v2/bench/f0_bench.py all --smoke

`--smoke` takes seconds and proves only that the harness works. Its numbers are not
representative. Without it the benchmarks take several minutes and load the machine.

The protocol is in PROTOCOL below, is carried out by `measure`, and is printed with every
report. v2/bench/README.md describes it in full.
"""

import argparse
import datetime
import importlib.metadata
import json
import math
import statistics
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
    "machine": "a snapshot before and after, and a sample every second during the run",
    "contended_when": {
        "cpu_utilization_before_percent_above": 15.0,
        "other_gpu_memory_gb_above": 1.5,
        "other_gpu_utilization_percent_above": 10.0,
        "spread_above": 0.10,
    },
    "thermal_when": {
        "gpu_temperature_c_at_least": 83.0,
        "gpu_reports_a_slowdown_reason": True,
        "cpu_frequency_share_of_maximum_below": 0.80,
    },
    "profiles": {
        "everyday": "physical cores minus 2 threads, at most 60% of the free GPU memory: the machine stays usable",
        "overnight": "all physical cores, no GPU memory cap: a dedicated run",
    },
    "flagged_runs": "a contended or thermal run is saved and marked. No architectural conclusion should be drawn from it alone.",
    "units": {
        "simulation tick": "1/30 s of game time",
        "environment step": "one env.step call for one game: decision_interval simulation ticks",
        "agent transition": "one seat's observation, action and reward from one environment step: "
                            "2 per step of a self-play game, 1 per step of a game against a controller",
        "game time": "simulation ticks / 30, in seconds",
    },
}

SIZES = {
    "smoke": {
        "repeats": 3,
        "env_games": (4, 8),
        "inference_rows": (64, 256),
        "inference_steps": 20,
        "train_games": 8,
        "train_rollout": 16,
        "train_start_game_time_s": 30.0,
    },
    "full": {
        "repeats": 5,
        "env_games": (64, 256, 1024),
        "inference_rows": (128, 512, 2048, 8192),
        "inference_steps": 200,
        "train_games": 128,
        "train_rollout": 128,
        "train_start_game_time_s": 300.0,
    },
}
SMOKE_THREADS = 2
NIGHT_S = 7 * 3600
TARGETS = (1e8, 1e9, 1e10)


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


def own_gpu_memory_gb() -> float:
    """The GPU memory this process has taken through PyTorch. The CUDA context itself, a few
    hundred megabytes, is not in it and counts as another process's."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return 0.0
    return torch.cuda.memory_reserved() / 2**30


def flags_of(before: dict, own_gpu_gb: float, during: dict, spread: float) -> dict:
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
    if spread > limits["spread_above"]:
        contended.append(f"the repeats spread by {100 * spread:.0f}% of their median")

    limits = PROTOCOL["thermal_when"]
    thermal = []
    hottest = during["gpu_temperature_c_max"]
    if hottest is not None and hottest >= limits["gpu_temperature_c_at_least"]:
        thermal.append(f"the GPU reached {hottest:.0f} C")
    if during["gpu_throttle_reasons"] & machine.GPU_SLOWDOWN_BITS:
        thermal.append(f"the GPU reported slowdown reasons {during['gpu_throttle_reasons']:#x}")
    slowest = during["cpu_frequency_share_min"]
    if slowest is not None and slowest < limits["cpu_frequency_share_of_maximum_below"]:
        thermal.append(f"the CPU frequency fell to {100 * slowest:.0f}% of its maximum")
    return {"contended": bool(contended), "thermal": bool(thermal), "reasons": contended + thermal}


def measure(benchmark: str, params: dict, unit: str, work, repeats: int, profile: str) -> dict:
    """The protocol around one benchmark.

    `work()` does one pass and returns a dict with "value", the throughput in `unit`, and
    optionally "errors" (counts), "checks" (name to bool) and anything else worth keeping.
    """
    before = machine.snapshot(1.0)
    own_gpu_gb = own_gpu_memory_gb()
    with machine.Sampler() as sampler:
        work()
        runs = [work() for _ in range(repeats)]
    after = machine.snapshot(0.5)
    during = sampler.summary()

    values = [run["value"] for run in runs]
    median = statistics.median(values)
    spread = (max(values) - min(values)) / median if median else math.inf
    errors: dict = {}
    for run in runs:
        for name, count in run.get("errors", {}).items():
            errors[name] = errors.get(name, 0) + count
    checks = {name: all(run["checks"][name] for run in runs) for name in runs[0].get("checks", {})}
    return {
        "benchmark": benchmark,
        "params": params,
        "profile": profile,
        "unit": unit,
        "warm_up_passes": 1,
        "values": values,
        "median": median,
        "min": min(values),
        "max": max(values),
        "spread": spread,
        "flags": flags_of(before, own_gpu_gb, during, spread),
        "errors": errors,
        "checks": checks,
        "work_ran": all(checks.values()),
        "runs": runs,
        "machine": {"before": before, "during": during, "after": after},
    }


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
            masked += float(env.final_info[cut][:, :, 6].sum())
            stale += float(env.final_info[cut][:, :, 7].sum())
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


def bench_env(args, rules) -> list[dict]:
    sizes = SIZES["smoke" if args.smoke else "full"]
    results = []
    for threads in args.threads or thread_sweep(profile_threads(args.profile, args.smoke)):
        for games in args.games or sizes["env_games"]:
            env = lanesim.VecEnv(rules, games, episode_ticks=args.episode_ticks, seed=args.seed, threads=threads)
            mix = set_controllers(env)
            rng = np.random.default_rng(args.seed)
            params = {"games": games, "threads": threads, "episode_ticks": args.episode_ticks,
                      "episode_game_time_s": args.episode_ticks / lanesim.TICKS_PER_SECOND,
                      "decision_interval": env.decision_interval, "game_mix": mix, "actions": "uniform random among the allowed"}
            results.append(measure("env", params, "simulation ticks per second",
                                   lambda: play_whole_episode(env, args.episode_ticks, rng), sizes["repeats"], args.profile))
            print_result(results[-1])
    return results


def prepare_torch(args):
    """PyTorch with the profile's limits applied. Returns the module, the device and the limits."""
    import torch

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    threads = profile_threads(args.profile, args.smoke)
    torch.set_num_threads(threads)
    limits = {"torch_threads": threads, "gpu_memory_cap_gb": None}
    if device.type == "cuda" and args.profile == "everyday":
        free, total = torch.cuda.mem_get_info(device)
        torch.cuda.set_per_process_memory_fraction(0.6 * free / total, device)
        limits["gpu_memory_cap_gb"] = 0.6 * free / 2**30
    return torch, device, limits


def bench_inference(args, rules) -> list[dict]:
    torch, device, limits = prepare_torch(args)
    from lanesim.rl import policy

    sizes = SIZES["smoke" if args.smoke else "full"]
    steps = sizes["inference_steps"]
    results = []
    for rows in args.rows or sizes["inference_rows"]:
        torch.manual_seed(args.seed)
        actor, critic = policy.Actor(args.width).to(device), policy.Critic(args.width).to(device)
        generator = torch.Generator(device=device).manual_seed(args.seed)
        rng = np.random.default_rng(args.seed)
        obs_host = rng.standard_normal((rows, lanesim.OBS_SIZE)).astype(np.float32)
        mask_host = np.ones((rows, lanesim.MASK_SIZE), dtype=np.uint8)
        no_reset = torch.zeros(1, rows, device=device)

        @torch.no_grad()
        def work():
            actor_h = torch.zeros(rows, args.width, device=device)
            critic_h = torch.zeros(rows, args.width, device=device)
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
            return {"value": rows * steps / seconds, "seconds": seconds,
                    "checks": {"actions_in_range": in_range, "hidden_state_moved": bool(actor_h.abs().sum() > 0 and critic_h.abs().sum() > 0)}}

        params = {"rows": rows, "steps": steps, "device": str(device), "width": args.width, **limits,
                  "includes": "host-to-device copy of observations and masks, actor and critic forward, sampling, device-to-host copy of actions"}
        results.append(measure("inference", params, "agent decisions per second", work, sizes["repeats"], args.profile))
        print_result(results[-1])
    return results


def bench_train(args, rules) -> list[dict]:
    torch, device, limits = prepare_torch(args)
    from lanesim.rl import selfplay, train
    from lanesim.rl.ppo import Config

    sizes = SIZES["smoke" if args.smoke else "full"]
    threads = profile_threads(args.profile, args.smoke)
    games = args.train_games or sizes["train_games"]
    rollout = args.train_rollout or sizes["train_rollout"]
    cfg = Config(ruleset=str(args.ruleset), games=games, rollout=rollout, threads=threads, device=str(device), seed=args.seed,
                 episode_ticks=args.episode_ticks, width=args.width, iterations=sizes["repeats"] + 1)
    # The benchmark is a short training run, so it stays under the budget that needs the owner's approval.
    train.check_budget(cfg, confirmed=False)
    trainer = train.Trainer(cfg)

    # Rollouts from the start of a game would time the empty first minute, so the games are played forward first.
    rng = np.random.default_rng(args.seed)
    start_steps = int(sizes["train_start_game_time_s"] * lanesim.TICKS_PER_SECOND / cfg.decision_interval)
    for _ in range(start_steps):
        trainer.env.step(random_actions(trainer.env.mask, rng))
    start_tick = trainer.env.tick(0)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def work():
        before = dict(trainer.counters)
        line = trainer.iterate()
        finite = all(math.isfinite(line[key]) for key in ("policy_loss", "value_loss", "approx_kl", "entropy"))
        return {
            "value": line["agent_transitions_per_s"],
            "environment_steps_per_s": line["environment_steps_per_s"],
            "wall_s": line["wall_s"],
            "errors": {"failed_episodes": line["episode_ends"]["FAILED"], "refused_episodes": line["episode_ends"]["REFUSED"]},
            "checks": {
                "counters_advanced_as_expected": line["agent_transitions"] - before["agent_transitions"] == rollout * selfplay.agent_rows(cfg)
                and line["simulation_ticks"] - before["simulation_ticks"] == rollout * games * cfg.decision_interval,
                "losses_finite": finite,
                "no_failed_or_refused_episode": line["episode_ends"]["FAILED"] == 0 and line["episode_ends"]["REFUSED"] == 0,
            },
        }

    params = {"games": games, "rollout": rollout, "agent_rows": selfplay.agent_rows(cfg), "threads": threads, "device": str(device),
              "width": args.width, "epochs": cfg.epochs, "minibatches": cfg.minibatches, "decision_interval": cfg.decision_interval,
              "controller_share": cfg.controller_share, "controllers": list(cfg.controllers),
              "game_time_at_start_s": start_tick / lanesim.TICKS_PER_SECOND, **limits}
    result = measure("train", params, "agent transitions per second", work, sizes["repeats"], args.profile)
    end_tick = trainer.env.tick(0)
    result["checks"]["ticks_advanced_as_expected"] = end_tick - start_tick == (sizes["repeats"] + 1) * rollout * cfg.decision_interval
    result["work_ran"] = all(result["checks"].values())
    result["wall_share"] = {part: statistics.median(run["wall_s"][part] / run["wall_s"]["total"] for run in result["runs"])
                            for part in ("environment", "inference", "update")}
    result["peak_process_ram_gb"] = machine.peak_process_ram_gb()
    result["peak_gpu_memory_gb"] = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None
    print_result(result)
    return [result]


def project(result: dict) -> dict:
    """Nights of training from one `train` result. A night is 7 hours."""
    params = result["params"]
    game_seconds_per_transition = params["games"] / params["agent_rows"] * params["decision_interval"] / lanesim.TICKS_PER_SECOND
    out = {"from": {"benchmark": "train", "profile": result["profile"], "flags": result["flags"], "params": params},
           "night_hours": NIGHT_S / 3600, "rates": {}}
    for name in ("median", "min", "max"):
        rate = result[name]
        per_night = rate * NIGHT_S
        out["rates"][name] = {
            "agent_transitions_per_s": rate,
            "agent_transitions_per_night": per_night,
            "game_hours_per_night": per_night * game_seconds_per_transition / 3600,
            "nights_for": {f"{target:.0e}": target / per_night for target in TARGETS},
        }
    return out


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
    print(f"  contended when the CPU utilization before the run is above {c['cpu_utilization_before_percent_above']:.0f}%, another process holds more than "
          f"{c['other_gpu_memory_gb_above']} GB of GPU memory")
    print(f"    or the GPU is more than {c['other_gpu_utilization_percent_above']:.0f}% busy, or the repeats spread by more than {100 * c['spread_above']:.0f}%")
    print(f"  thermal when the GPU reaches {t['gpu_temperature_c_at_least']:.0f} C or reports a slowdown reason, or the CPU frequency falls under "
          f"{100 * t['cpu_frequency_share_of_maximum_below']:.0f}% of its maximum")
    print(f"  profile {doc['profile']}: {PROTOCOL['profiles'][doc['profile']]}")
    print(f"  {PROTOCOL['flagged_runs']}")
    print("units: " + "; ".join(f"{name} = {meaning}" for name, meaning in PROTOCOL["units"].items()))
    print("=" * 100)


def print_result(result: dict) -> None:
    p = result["params"]
    what = {"env": lambda: f"env        games {p['games']:>5}  threads {p['threads']:>2}",
            "inference": lambda: f"inference  rows {p['rows']:>6}  {p['device']}",
            "train": lambda: f"train      games {p['games']:>5}  rollout {p['rollout']}  threads {p['threads']}  {p['device']}"}[result["benchmark"]]()
    print(f"{what}  median {result['median']:>12,.0f}  min {result['min']:>12,.0f}  max {result['max']:>12,.0f}  "
          f"spread {100 * result['spread']:>4.1f}%  {result['unit']}")
    during, before = result["machine"]["during"], result["machine"]["before"]

    def shown(value, form):
        return "unknown" if value is None else format(value, form)

    print(f"    machine: CPU before {shown(before['cpu_utilization_percent'], '.0f')}%, during mean {shown(during['cpu_utilization_percent_mean'], '.0f')}%, "
          f"RAM free min {shown(during['available_ram_gb_min'], '.1f')} GB, GPU max {shown(during['gpu_utilization_percent_max'], '.0f')}% "
          f"{shown(during['gpu_memory_used_gb_max'], '.1f')} GB {shown(during['gpu_temperature_c_max'], '.0f')} C")
    if result["benchmark"] == "train":
        share = result["wall_share"]
        print(f"    wall time: environment {100 * share['environment']:.0f}%, inference {100 * share['inference']:.0f}%, update {100 * share['update']:.0f}%   "
              f"peak process RAM {shown(result['peak_process_ram_gb'], '.2f')} GB, " + ("no GPU used" if result["peak_gpu_memory_gb"] is None else f"peak GPU memory {result['peak_gpu_memory_gb']:.2f} GB"))
    print(f"    errors: {result['errors']}")
    if not result["work_ran"]:
        print(f"    THE TIMED WORK DID NOT RUN AS EXPECTED: {[name for name, ok in result['checks'].items() if not ok]}")
    flags = result["flags"]
    if flags["contended"] or flags["thermal"]:
        marks = " and ".join(name for name in ("contended", "thermal") if flags[name])
        print(f"    FLAGGED {marks}: {'; '.join(flags['reasons'])}.")
        print("    No architectural conclusion should be drawn from this run alone.")


def print_projection(projection: dict, smoke: bool) -> None:
    source = projection["from"]
    print(f"projection from the train result (profile {source['profile']}, games {source['params']['games']}, {source['params']['device']}), "
          f"one night = {projection['night_hours']:.0f} hours")
    if smoke:
        print("    SMOKE sizes: these numbers are not representative and are no feasibility estimate.")
    if source["profile"] == "everyday":
        print("    The everyday profile leaves the machine usable. A dedicated overnight run needs the overnight profile, measured on an idle machine.")
    for name, rate in projection["rates"].items():
        nights = ", ".join(f"{target}: {count:,.1f} nights" for target, count in rate["nights_for"].items())
        print(f"    {name:<6} {rate['agent_transitions_per_s']:>10,.0f} agent transitions/s  {rate['agent_transitions_per_night']:.2e} per night  "
              f"{rate['game_hours_per_night']:>9,.0f} game-hours per night  {nights}")
    flags = source["flags"]
    if flags["contended"] or flags["thermal"]:
        print(f"    The source run was FLAGGED ({'; '.join(flags['reasons'])}). No architectural conclusion should be drawn from it alone.")


def versions() -> dict:
    out = {"python": sys.version.split()[0], "numpy": np.__version__}
    for package in ("lanesim", "torch", "psutil"):
        try:
            out[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            out[package] = None
    return out


def git_commit() -> str | None:
    import subprocess

    try:
        done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=V2, capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def latest_train_result() -> tuple[Path, dict]:
    for path in sorted(OUT.glob("f0_*.json"), reverse=True):
        doc = json.loads(path.read_text(encoding="utf-8"))
        if any(result["benchmark"] == "train" for result in doc["results"]):
            return path, doc
    raise SystemExit(f"no results file with a train benchmark in {OUT}: run the train benchmark first, or pass --results")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("env", "inference", "train", "project", "all"))
    parser.add_argument("--smoke", action="store_true", help="seconds, small sizes, at most 2 threads: proves the harness only")
    parser.add_argument("--profile", choices=("everyday", "overnight"), default="everyday")
    parser.add_argument("--device", default="auto", help="cpu, cuda, or auto: cuda when there is one")
    parser.add_argument("--ruleset", type=Path, default=V2 / "data" / "ruleset.toml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episode-ticks", type=int, default=18000, help="the length of an episode: 18000 simulation ticks are 10 minutes")
    parser.add_argument("--width", type=int, default=128, help="the width of the networks")
    parser.add_argument("--games", type=int, nargs="+", help="env: the batch sizes, in place of the sweep")
    parser.add_argument("--threads", type=int, nargs="+", help="env: the thread counts, in place of the sweep")
    parser.add_argument("--rows", type=int, nargs="+", help="inference: the batch sizes, in place of the sweep")
    parser.add_argument("--train-games", type=int)
    parser.add_argument("--train-rollout", type=int)
    parser.add_argument("--results", type=Path, help="project: the results file to read, the newest with a train result by default")
    args = parser.parse_args(argv)

    if args.command == "project":
        path, doc = (args.results, json.loads(args.results.read_text(encoding="utf-8"))) if args.results else latest_train_result()
        print(f"results file: {path}")
        print_protocol(doc)
        for result in doc["results"]:
            if result["benchmark"] == "train":
                print_result(result)
                print_projection(project(result), doc["smoke"])
        return 0

    if args.smoke and (args.threads and max(args.threads) > SMOKE_THREADS):
        parser.error(f"--smoke runs on at most {SMOKE_THREADS} threads")
    rules = lanesim.load_ruleset(args.ruleset)
    doc = {
        "schema": 1,
        "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": args.command,
        "smoke": args.smoke,
        "profile": args.profile,
        "repeats": SIZES["smoke" if args.smoke else "full"]["repeats"],
        "git_commit": git_commit(),
        "ruleset_hash": rules.hash.hex(),
        "mechanics_version": int(lanesim.MECHANICS_VERSION),
        "versions": versions(),
        "machine": machine.static(),
        "protocol": PROTOCOL,
        "results": [],
    }
    print_protocol(doc)
    benchmarks = {"env": bench_env, "inference": bench_inference, "train": bench_train}
    for name in (benchmarks if args.command == "all" else (args.command,)):
        doc["results"] += benchmarks[name](args, rules)
    for result in doc["results"]:
        if result["benchmark"] == "train":
            doc["projection"] = project(result)
            print_projection(doc["projection"], args.smoke)

    OUT.mkdir(exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = OUT / f"f0_{stamp}_{args.command}_{'smoke' if args.smoke else args.profile}.json"
    path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(f"saved {path}")
    return 0 if all(result["work_ran"] for result in doc["results"]) else 1


if __name__ == "__main__":
    sys.exit(main())
