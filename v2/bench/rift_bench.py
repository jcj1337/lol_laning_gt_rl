"""What learning on the full map would cost on this machine (docs/v2/rift_benchmark.md).

    "$LANESIM_PY" v2/bench/rift_bench.py            # about three minutes
    "$LANESIM_PY" v2/bench/rift_bench.py --smoke    # proves that it runs, its numbers mean nothing

Three things are measured and one is computed from them. The environment steps games that start in the
middle of a scripted game, with random orders that the mask allows. The networks answer for ten seats of
every game, and are updated from random numbers of the right shape. Nothing is learned here. The last
table puts the two together. It is a projection, not a measurement.

The protocol is that of docs/v2/learning_interface.md section 9.2: a warm-up, five repeats, and the
load of other programs beside every number. The engine alone is measured by lanesim_rift_bench.

What we expected, written before the first run: 40,000 agent transitions per second at 6 threads, with
the engine's ticks as the limit, and a flat network of width 256 on the GPU at three times that or more.
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from lanesim import rift
from lanesim.rl.policy import run_gru

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import machine  # noqa: E402

V2 = Path(__file__).resolve().parents[1]
OUT = V2 / "bench" / "results" / "rift_bench.json"
MINUTE = 1800
SEATS = rift.RIFT_SEATS
HEADS = rift.RIFT_HEAD_SIZES
VERBS, UNITS = HEADS[0], HEADS[3]


def random_actions(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One allowed verb and unit for each seat, and any direction and distance."""
    def pick(allowed: np.ndarray) -> np.ndarray:
        return np.argmax(np.where(allowed > 0, rng.random(allowed.shape), -1.0), axis=-1)
    shape = mask.shape[:-1]
    return np.stack([pick(mask[..., :VERBS]), rng.integers(0, HEADS[1], shape), rng.integers(0, HEADS[2], shape), pick(mask[..., VERBS:])], axis=-1).astype(np.int32)


def middle_starts(setup: rift.RiftSetup, count: int) -> list[bytes]:
    """States of one scripted game, a minute and a half apart, from 3:00."""
    game = rift.RiftGame(setup, 1)
    game.play(3 * MINUTE)
    states = []
    while len(states) < count and game.winner is None:
        states.append(game.snapshot())
        game.play(3 * MINUTE // 2)
    return states


def spread(values: list[float]) -> dict:
    return {"median": statistics.median(values), "least": min(values), "most": max(values)}


def time_env(setup: rift.RiftSetup, starts: list[bytes], games: int, threads: int, control: rift.Control, steps: int, repeats: int) -> dict:
    env = rift.RiftVecEnv(setup, games, threads=threads, starts=starts)
    for g in range(games):
        for seat in range(SEATS):
            env.set_control(g, seat, control)
    env.reset()
    rng = np.random.default_rng(0)
    rates, own_cores = [], []
    in_numpy = 0.0
    for run in range(repeats + 1):
        cpu, began = time.process_time(), time.perf_counter()
        in_numpy = 0.0
        for _ in range(steps):
            t = time.perf_counter()
            if control == rift.Control.ORDERS:
                actions = random_actions(env.mask, rng)
            else:
                actions = np.zeros((games, SEATS, 4), dtype=np.int32)
            in_numpy += time.perf_counter() - t
            env.step(actions)
        wall = time.perf_counter() - began - in_numpy
        if run > 0:
            rates.append(games * steps / wall)
            own_cores.append((time.process_time() - cpu) / (wall + in_numpy))
    if (env.ended == rift.RiftEnd.FAILED).any():
        raise RuntimeError("a game failed")
    counts = env.counts.sum(axis=(0, 1))
    return {"games": games, "threads": threads, "control": control.name, "environment_steps_per_s": spread(rates), "cores_used": round(statistics.median(own_cores), 1),
            "orders": int(counts[0]), "masked": int(counts[1]), "refused": int(counts[2])}


class Net(nn.Module):
    """The lane trainer's shape with the full map's sizes: a layer, a GRU and the heads."""
    def __init__(self, width: int, out: int) -> None:
        super().__init__()
        self.encoder, self.gru, self.heads = nn.Linear(rift.RIFT_OBS_SIZE, width), nn.GRU(width, width), nn.Linear(width, out)

    def forward(self, obs: torch.Tensor, h: torch.Tensor, resets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out, h = run_gru(self.gru, torch.relu(self.encoder(obs)), h, resets)
        return self.heads(out), h


def time_networks(width: int, games: int, rollout: int, repeats: int, device: torch.device) -> dict:
    rows = games * SEATS
    actor, critic = Net(width, sum(HEADS)).to(device), Net(width, 1).to(device)
    optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=1e-4)
    h = torch.zeros(rows, width, device=device)
    none = torch.zeros(1, rows, device=device)
    host = np.random.default_rng(0).random((rows, rift.RIFT_OBS_SIZE), dtype=np.float32)

    def answer() -> None:
        with torch.no_grad():
            obs = torch.from_numpy(host).to(device).unsqueeze(0)
            logits, _ = actor(obs, h, none)
            critic(obs, h, none)
            torch.stack([torch.multinomial(p.softmax(-1)[0], 1)[:, 0] for p in logits.split(list(HEADS), dim=-1)], -1).cpu().numpy()

    calls = 30
    forward = []
    for run in range(repeats + 1):
        began = time.perf_counter()
        for _ in range(calls):
            answer()
        if run > 0:
            forward.append(rows * calls / (time.perf_counter() - began))

    obs = torch.randn(rollout, rows, rift.RIFT_OBS_SIZE, device=device)
    resets = torch.zeros(rollout, rows, device=device)
    chosen = torch.randint(0, HEADS[0], (rollout, rows, 1), device=device)
    updates = []
    minibatches = 8
    for run in range(repeats + 1):
        if device.type == "cuda":
            torch.cuda.synchronize()
        began = time.perf_counter()
        for part in torch.randperm(rows, device=device).chunk(minibatches):
            logits, _ = actor(obs[:, part], h[part], resets[:, part])
            value, _ = critic(obs[:, part], h[part], resets[:, part])
            loss = -logits[..., : HEADS[0]].log_softmax(-1).gather(-1, chosen[:, part]).mean() + value.square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        loss.item()
        if run > 0:
            updates.append(rollout * rows / (time.perf_counter() - began))
    memory = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
    return {"width": width, "device": device.type, "rows": rows, "parameters": sum(p.numel() for n in (actor, critic) for p in n.parameters()),
            "acting_transitions_per_s": spread(forward), "one_pass_update_transitions_per_s": spread(updates), "gpu_memory_gb": round(memory, 2)}


def project(env: dict, net: dict, epochs: int = 2) -> dict:
    """Agent transitions per second when acting, simulating and updating take turns, as in the lane's trainer."""
    simulate = env["environment_steps_per_s"]["median"] * SEATS
    act, learn = net["acting_transitions_per_s"]["median"], net["one_pass_update_transitions_per_s"]["median"] / epochs
    rate = 1.0 / (1.0 / simulate + 1.0 / act + 1.0 / learn)
    game_seconds = rate / SEATS * 8 / 30
    return {"width": net["width"], "threads": env["threads"], "transitions_per_s": round(rate), "millions_per_hour": round(rate * 3600 / 1e6),
            "games_of_40_minutes_per_hour": round(game_seconds * 3600 / 2400), "share_simulating": round(rate / simulate, 2), "share_acting": round(rate / act, 2), "share_learning": round(rate / learn, 2)}


def memory_per_game(setup: rift.RiftSetup) -> float:
    before = machine.process_ram_gb()
    env = rift.RiftVecEnv(setup, 2048)
    env.reset()
    after = machine.process_ram_gb()
    return (after - before) * 1e6 / 2048 if before is not None and after is not None else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    repeats, steps = (1, 4) if args.smoke else (5, 60)
    setup = rift.load_setup(V2 / "data")
    result: dict = {"machine": machine.static(), "before": machine.snapshot(), "smoke": args.smoke, "kb_per_game": round(memory_per_game(setup), 1),
                    "obs_size": rift.RIFT_OBS_SIZE, "state_bytes": rift.RIFT_STATE_SIZE, "env": [], "networks": []}
    print(f"memory {result['kb_per_game']} kB per game, {result['before']}")
    starts = middle_starts(setup, 2 if args.smoke else 16)

    orders, script = rift.Control.ORDERS, rift.Control.SCRIPT
    plan = [(64, n, orders) for n in (1, 2, 4, 6, 8, 12)] + [(256, 6, orders), (64, 6, script), (64, 6, rift.Control.JOB)]
    for games, threads, control in plan[:2] if args.smoke else plan:
        row = time_env(setup, starts, games, threads, control, steps, repeats)
        row["other_programs"] = machine.cpu_load(0.5)[0]
        result["env"].append(row)
        r = row["environment_steps_per_s"]
        print(f"env {games:4d} games {threads:2d} threads {control.name:6s}: {r['median']:7,.0f} steps/s ({r['least']:,.0f} to {r['most']:,.0f}), {r['median'] * 8 / 1000:5.0f}k ticks/s, "
              f"{r['median'] * SEATS / 1000:5.0f}k agent transitions/s, {row['cores_used']} cores, others {row['other_programs']}%, refused {row['refused']} of {row['orders'] + row['refused']}", flush=True)

    for device in ("cuda", "cpu") if torch.cuda.is_available() else ("cpu",):
        for width in (256,) if args.smoke or device == "cpu" else (128, 256, 512, 1024):
            row = time_networks(width, 4 if args.smoke else 64, 8 if args.smoke else 64, repeats, torch.device(device))
            result["networks"].append(row)
            print(f"net width {width:4d} {device}: {row['parameters'] / 1e6:.1f}M parameters, acting {row['acting_transitions_per_s']['median'] / 1000:,.0f}k transitions/s, "
                  f"one pass of updates {row['one_pass_update_transitions_per_s']['median'] / 1000:,.0f}k, {row['gpu_memory_gb']} GB", flush=True)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    best = max((e for e in result["env"] if e["control"] == "ORDERS" and e["games"] == 64), key=lambda e: e["environment_steps_per_s"]["median"])
    result["projections"] = [project(best, net) for net in result["networks"] if net["device"] == "cuda" or len(result["networks"]) == 1]
    print("projected, taking turns, two passes over the data:")
    for p in result["projections"]:
        print("  " + ", ".join(f"{k} {v}" for k, v in p.items()))
    result["after"] = machine.snapshot()
    if not args.smoke:
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
