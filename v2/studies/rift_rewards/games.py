"""Plays scripted games and keeps the record of each, so that rewards can be computed from them later.

Every ten seconds the two arrays of a record are kept. The games are fixtures: scripts play all ten
positions, and nothing about them says how learned agents would play.

    "$LANESIM_PY" studies/rift_rewards/games.py           # from v2/, 48 games of at most an hour
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from lanesim import rift
from lanesim.rift.rewards import TEAM

V2 = Path(__file__).resolve().parents[2]
RECORDS = V2.parent / "runs" / "v2" / "rift_rewards" / "games.npz"
EVERY = 300
LONGEST = 60 * 60 * 30


def play(setup: rift.RiftSetup, seed: int) -> tuple[np.ndarray, np.ndarray]:
    game = rift.RiftGame(setup, seed)
    champions, teams = [game.champions()], [game.teams()]
    while game.winner is None and game.tick < LONGEST:
        game.play(EVERY)
        champions.append(game.champions())
        teams.append(game.teams())
    return np.array(champions, dtype=np.float32), np.array(teams, dtype=np.float32)


def load() -> list[tuple[np.ndarray, np.ndarray]]:
    """The records of the games, as (champions, teams) with time first."""
    with np.load(RECORDS) as raw:
        champions, teams, ends = raw["champions"].astype(float), raw["teams"].astype(float), raw["ends"]
    return [(champions[a:b], teams[a:b]) for a, b in zip([0, *ends[:-1]], ends, strict=True)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--games", type=int, default=48)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    setup = rift.load_setup(V2 / "data")
    began = time.perf_counter()
    with ThreadPoolExecutor(args.threads) as pool:
        games = list(pool.map(lambda seed: play(setup, seed), range(1001, 1001 + args.games)))
    RECORDS.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RECORDS, champions=np.concatenate([c for c, _ in games]), teams=np.concatenate([t for _, t in games]), ends=np.cumsum([len(c) for c, _ in games]), ruleset=setup.hash.hex())
    last = np.array([t[-1] for _, t in games])
    minutes = last[:, 0, TEAM["seconds"]] / 60.0
    won = last[:, :, TEAM["won"]].sum(axis=0)
    print(f"{args.games} games in {time.perf_counter() - began:.0f} s: {int(won[0])} won by blue, {int(won[1])} by red, {int((last[:, 0, TEAM['over']] == 0).sum())} not over after an hour. "
          f"Length {np.median(minutes):.0f} minutes (median), {minutes.min():.0f} to {minutes.max():.0f}.")


if __name__ == "__main__":
    main()
