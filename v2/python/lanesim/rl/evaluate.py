"""Plays a checkpoint at seat 0 against each scripted controller at seat 1.

    python -m lanesim.rl.evaluate --checkpoint DIR/checkpoint.pt --games 32

Each controller is met for whole episodes three times: by the checkpoint with sampled
actions, by the checkpoint with greedy actions, and by a uniform-random policy that
respects the masks, which is the floor.

The games of one batch differ only by the tick of the step at which seat 0's order takes
effect (at most `decision_interval` values) and by the sampling. Greedy play against a
controller therefore has few distinct games, and its standard error is smaller than the
number of games suggests.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

import lanesim
from lanesim.rl import checkpoint, policy
from lanesim.rl.random_policy import random_actions

CONTROLLERS = ("STILL", "PASSIVE", "LAST_HITTER", "PUSHER")
GOLD, CREEP_SCORE, DEATHS = 0, 1, 5
TEN_MINUTES_S = 600.0


class CheckpointPlayer:
    """Seat 0 of every game, played by the actor of a checkpoint."""

    def __init__(self, actor: policy.Actor, games: int, device: torch.device, greedy: bool, seed: int):
        self.actor, self.device, self.greedy = actor, device, greedy
        self.h = torch.zeros(games, actor.width, device=device)
        self.no_reset = torch.zeros(1, games, device=device)
        self.generator = torch.Generator(device=device)
        self.generator.manual_seed(seed)

    @torch.no_grad()
    def act(self, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
        logits, self.h = self.actor(torch.from_numpy(obs).to(self.device)[None], self.h, self.no_reset)
        log_probs = policy.head_log_probs(logits[0], torch.from_numpy(mask).to(self.device))
        return policy.sample(log_probs, self.generator, greedy=self.greedy).cpu().numpy()


class RandomPlayer:
    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)

    def act(self, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return random_actions(mask, self.rng)


def play(env: lanesim.VecEnv, player, episode_ticks: int) -> dict:
    """One whole episode of every game of `env`, seat 0 played by `player`. Returns the measurements."""
    env.reset()
    games = env.games
    actions = np.zeros((games, lanesim.SEATS, 4), dtype=np.int32)
    final = np.zeros((games, lanesim.SEATS, lanesim.INFO_SIZE))
    ends = np.zeros(games, dtype=np.uint8)
    # A game that the engine fails restarts early, so only each game's first ending is kept.
    for _ in range(math.ceil(episode_ticks / env.decision_interval)):
        actions[:, 0] = player.act(env.obs[:, 0].copy(), env.mask[:, 0].copy())
        env.step(actions)
        first = (env.ended != 0) & (ends == 0)
        final[first] = env.final_info[first]
        ends[first] = env.ended[first]

    whole = ends == int(lanesim.EpisodeEnd.TRUNCATED)
    count = int(whole.sum())
    per_ten_minutes = TEN_MINUTES_S / (episode_ticks / lanesim.TICKS_PER_SECOND)
    lead = (final[whole, 0, GOLD] - final[whole, 1, GOLD]) * per_ten_minutes
    return {
        "games": count,
        "failed": int((ends == int(lanesim.EpisodeEnd.FAILED)).sum()),
        "refused": int((ends == int(lanesim.EpisodeEnd.REFUSED)).sum()),
        "gold_lead_per_10_min": float(lead.mean()) if count else None,
        "gold_lead_per_10_min_se": float(lead.std(ddof=1) / math.sqrt(count)) if count > 1 else None,
        "creep_score_per_10_min": [float(final[whole, seat, CREEP_SCORE].mean() * per_ten_minutes) if count else None for seat in range(lanesim.SEATS)],
        "deaths": [float(final[whole, seat, DEATHS].mean()) if count else None for seat in range(lanesim.SEATS)],
    }


def evaluate(checkpoint_path: str | Path, ruleset: str | None = None, games: int = 32, device: str = "cpu", seed: int = 0,
             threads: int = 1, episode_ticks: int | None = None) -> list[dict]:
    """One row per policy and controller. The environment's settings come from the checkpoint's configuration."""
    cfg = checkpoint.saved_config(checkpoint_path)
    rules = lanesim.load_ruleset(ruleset or cfg.ruleset)
    record = checkpoint.load(checkpoint_path, rules, device)
    actor = policy.Actor(cfg.width).to(device)
    actor.load_state_dict(record["actor"])
    episode_ticks = episode_ticks or cfg.episode_ticks

    env = lanesim.VecEnv(rules, games, decision_interval=cfg.decision_interval, observation_delay=cfg.observation_delay,
                         episode_ticks=episode_ticks, seed=seed, random_phases=cfg.random_phases, threads=threads)
    rows = []
    for name in CONTROLLERS:
        for game in range(games):
            env.set_opponent(game, lanesim.BotKind[name])
        players = {
            "sampled": CheckpointPlayer(actor, games, torch.device(device), greedy=False, seed=seed),
            "greedy": CheckpointPlayer(actor, games, torch.device(device), greedy=True, seed=seed),
            "uniform_random": RandomPlayer(seed),
        }
        for label, player in players.items():
            rows.append({"policy": label, "controller": name, "episode_game_time_s": episode_ticks / lanesim.TICKS_PER_SECOND,
                         **play(env, player, episode_ticks)})
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--ruleset", help="the ruleset file, when not at the path the checkpoint recorded")
    parser.add_argument("--games", type=int, default=32, help="games per policy and controller")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--episode-ticks", type=int, help="the length of an episode in simulation ticks, when not the checkpoint's")
    parser.add_argument("--out", help="also write the rows to this JSON file")
    args = parser.parse_args(argv)

    rows = evaluate(args.checkpoint, args.ruleset, args.games, args.device, args.seed, args.threads, args.episode_ticks)
    print(f"{'policy':<15}{'controller':<13}{'games':>6}{'gold lead / 10 min':>20}{'se':>8}{'cs / 10 min (0, 1)':>22}{'deaths (0, 1)':>16}")
    for row in rows:
        if not row["games"]:
            print(f"{row['policy']:<15}{row['controller']:<13}{0:>6}  no whole episode: failed {row['failed']}, refused {row['refused']}")
            continue
        se = row["gold_lead_per_10_min_se"]
        cs, deaths = row["creep_score_per_10_min"], row["deaths"]
        print(f"{row['policy']:<15}{row['controller']:<13}{row['games']:>6}{row['gold_lead_per_10_min']:>20.1f}"
              f"{(f'{se:.1f}' if se is not None else '-'):>8}{f'{cs[0]:.1f}, {cs[1]:.1f}':>22}{f'{deaths[0]:.2f}, {deaths[1]:.2f}':>16}")
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
