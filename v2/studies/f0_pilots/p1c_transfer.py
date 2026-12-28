"""Does the agent of P1b already farm the whole lane? (docs/v2/f0_pilots.md section 10.10)

    "$LANESIM_PY" v2/studies/f0_pilots/p1c_transfer.py --run runs/v2/f0_b2/p1b

Plays ten minutes from every start of P1c's stopping book, under the same 8 phase seeds for
the agent, the timed last-hitter and the timed `Pusher`, and prints the paired differences.
It then plays the agent from 0:00 at the fountain, and prints each player's creep score by
minute. Nothing is trained. Four processes take about a minute.

The unit of a standard error is the start, whose score is its mean over the phase seeds.
"""

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

import lanesim
from lanesim import start_book
from lanesim.rl import checkpoint, evaluate, policy

from common import FIELD, REPOSITORY, RULES

BOOK = REPOSITORY / "runs" / "v2" / "f0_pilots" / "books" / "p1c_held_out_stopping.book"
EPISODE_TICKS, SEEDS, GAMES_FROM_ZERO = 18000, 8, 16
PLAYERS = ("agent, greedy", "agent, sampled", "last-hitter, timed", "Pusher, timed", "agent, greedy, from 0:00")
CONTROLLER = {"last-hitter, timed": "LAST_HITTER", "Pusher, timed": "PUSHER"}


def play(run: str, name: str, seed: int) -> dict:
    """One episode of every start: final counts per game, and creep score and deaths at each whole minute."""
    torch.set_num_threads(1)
    cfg = checkpoint.saved_config(Path(run) / "checkpoint.pt")
    cfg.episode_ticks = EPISODE_TICKS
    controller = CONTROLLER.get(name)
    seat = 1 if controller else 0
    path = BOOK.with_name(BOOK.stem + "_mirror.book") if controller else BOOK
    book = None if "0:00" in name else start_book.read(path, RULES)
    env = evaluate.build_env(RULES, cfg, book, None if book else GAMES_FROM_ZERO, seed, 2)
    for game in range(env.games):
        env.set_opponent(game, lanesim.BotKind[controller or "STILL"], timed=controller is not None)
    env.reset()
    if controller:
        player = evaluate.ContinuePlayer()
    else:
        actor = policy.Actor(cfg.width)
        actor.load_state_dict(torch.load(sorted((Path(run) / "actors").glob("*.pt"))[-1], map_location="cpu", weights_only=True))
        player = evaluate.ActorPlayer(actor, env.games, torch.device("cpu"), "greedy" in name, seed=seed)
    steps, minute = EPISODE_TICKS // cfg.decision_interval, 60 * lanesim.TICKS_PER_SECOND // cfg.decision_interval
    actions = np.zeros((env.games, lanesim.SEATS, 4), dtype=np.int32)
    by_minute = []
    for step in range(1, steps + 1):
        actions[:, 0] = player.act(env.obs[:, 0].copy(), env.mask[:, 0].copy())
        env.step(actions)
        if step < steps and env.ended.any():
            raise RuntimeError("a game ended early")
        if step % minute == 0:
            now = env.final_info if step == steps else env.info
            by_minute.append(now[:, seat][:, [FIELD["creep_score"], FIELD["deaths"]]].copy())
    return {"final": env.final_info[:, seat].copy(), "by_minute": np.array(by_minute)}


def mean_and_error(values: np.ndarray) -> str:
    return f"{values.mean():.2f} +- {values.std(ddof=1) / math.sqrt(len(values)):.2f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--processes", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.processes) as pool:
        jobs = {(name, seed): pool.submit(play, args.run, name, seed) for name in PLAYERS for seed in range(SEEDS)}
        played = {name: [jobs[name, seed].result() for seed in range(SEEDS)] for name in PLAYERS}

    final = {name: np.array([one["final"] for one in runs]) for name, runs in played.items()}  # (seeds, games, fields)
    score = {name: values[:, :, FIELD["creep_score"]].mean(axis=0) for name, values in final.items()}
    print(f"{BOOK.stem}: 32 starts, {SEEDS} phase seeds, ten minutes each. Mean and standard error over starts.")
    print(f"{'player':<26}{'creep score':>16}{'by seed':>16}{'gold':>8}{'capture':>9}{'deaths':>8}{'games with a death':>20}")
    for name in PLAYERS:
        of = final[name]
        seeds = of[:, :, FIELD["creep_score"]].mean(axis=1)
        capture = of[:, :, FIELD["creep_score"]].sum() / of[:, :, FIELD["enemy_minion_deaths_in_range"]].sum()
        deaths = of[:, :, FIELD["deaths"]]
        print(f"{name:<26}{mean_and_error(score[name]):>16}{f'{seeds.min():.1f} to {seeds.max():.1f}':>16}{of[:, :, FIELD['gold']].mean():>8.0f}"
              f"{capture:>9.0%}{deaths.mean():>8.2f}{(deaths > 0).mean():>20.0%}")
    for other in ("last-hitter, timed", "Pusher, timed"):
        print(f"agent, greedy, minus {other}, paired by start: {mean_and_error(score['agent, greedy'] - score[other])}")
    for index, title in ((0, "creep score"), (1, "deaths")):
        print(f"\n{title} gained in each minute\n{'player':<26}" + "".join(f"{minute:>6}" for minute in range(1, 11)))
        for name in PLAYERS:
            total = np.mean([one["by_minute"][:, :, index].mean(axis=1) for one in played[name]], axis=0)
            print(f"{name:<26}" + "".join(f"{gained:>6.{1 if index == 0 else 2}f}" for gained in np.diff(total, prepend=0.0)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
