"""The collector: it plays the batch of games with the current policy and fills a rollout.

One policy plays both seats of the self-play games. In the other games seat 1 belongs to
a scripted controller, and that seat gives no agent transition. The agent rows are seat 0
of every game, then seat 1 of every self-play game. Every step reads and writes the
batch's arrays through those two index arrays, so no Python loop runs over games.
"""

import time
from dataclasses import dataclass, field

import numpy as np
import torch

import lanesim
from lanesim.rl import policy
from lanesim.rl.ppo import Config, ReturnNormalizer, Rollout

END_NAMES = {int(end): end.name for end in lanesim.EpisodeEnd if end != lanesim.EpisodeEnd.NONE}
# The fields of final_info that a training line reports, by their place in it.
REPORTED_INFO = {"gold": 0, "creep_score": 1, "deaths": 5, "masked_orders": 6, "stale_orders": 7}
INFO_TICKS = 8


def controller_games(cfg: Config) -> int:
    return round(cfg.controller_share * cfg.games)


def agent_rows(cfg: Config) -> int:
    """Agent transitions per environment step of the whole batch."""
    return cfg.games + (cfg.games - controller_games(cfg))


@dataclass
class EpisodeStats:
    """What the finished episodes of one iteration reported, by kind of game."""

    ends: dict = field(default_factory=lambda: {name: 0 for name in END_NAMES.values()})
    # Per kind of game: the episodes that reached their cut, and the sum of their final info, (2 seats, INFO_SIZE).
    episodes: dict = field(default_factory=lambda: {"self_play": 0, "controller": 0})
    sums: dict = field(default_factory=lambda: {kind: np.zeros((lanesim.SEATS, lanesim.INFO_SIZE)) for kind in ("self_play", "controller")})

    def add(self, ended: np.ndarray, final_info: np.ndarray, self_play_games: int, episode_ticks: int) -> None:
        for code, name in END_NAMES.items():
            self.ends[name] += int((ended == code).sum())
        # Only episodes of full length are averaged: a staggered first episode is shorter.
        truncated = (ended == int(lanesim.EpisodeEnd.TRUNCATED)) & (final_info[:, 0, INFO_TICKS] >= episode_ticks)
        for kind, part in (("self_play", slice(0, self_play_games)), ("controller", slice(self_play_games, None))):
            self.episodes[kind] += int(truncated[part].sum())
            self.sums[kind] += final_info[part][truncated[part]].sum(axis=0)

    def report(self) -> dict:
        out = {}
        for kind, count in self.episodes.items():
            means = self.sums[kind] / count if count else None
            out[kind] = {"episodes": count}
            for seat in range(lanesim.SEATS):
                out[kind][f"seat{seat}"] = None if means is None else {name: float(means[seat, i]) for name, i in REPORTED_INFO.items()}
        return out


class Collector:
    def __init__(self, env: lanesim.VecEnv, actor: policy.Actor, critic: policy.Critic, cfg: Config,
                 device: torch.device, generator: torch.Generator):
        self.env, self.actor, self.critic, self.device, self.generator = env, actor, critic, device, generator
        self.episode_ticks = cfg.episode_ticks
        games = env.games
        controlled = controller_games(cfg)
        self.self_play_games = games - controlled
        if controlled and not cfg.controllers:
            raise ValueError("a controller share above 0 needs at least one controller")
        for i in range(controlled):
            env.set_opponent(self.self_play_games + i, lanesim.BotKind[cfg.controllers[i % len(cfg.controllers)]])

        self.row_game = np.concatenate([np.arange(games), np.arange(self.self_play_games)])
        self.row_seat = np.concatenate([np.zeros(games, dtype=np.intp), np.ones(self.self_play_games, dtype=np.intp)])
        rows = len(self.row_game)
        self.actor_h = torch.zeros(rows, actor.width, device=device)
        self.critic_h = torch.zeros(rows, critic.width, device=device)
        self.no_reset = torch.zeros(1, rows, device=device)
        self.actions = np.zeros((games, lanesim.SEATS, 4), dtype=np.int32)

    def rows_of(self, array: np.ndarray) -> torch.Tensor:
        """The agent rows of one of the batch's arrays, copied to the training device."""
        return torch.from_numpy(array[self.row_game, self.row_seat]).to(self.device)

    @torch.no_grad()
    def collect(self, steps: int, normalizer: ReturnNormalizer) -> tuple[Rollout, EpisodeStats, dict]:
        """Plays `steps` environment steps. Returns the rollout, the episode report and the
        wall time spent in the environment and in the networks, in seconds."""
        env = self.env
        rollout = Rollout.empty(steps, len(self.row_game), lanesim.OBS_SIZE, lanesim.MASK_SIZE, self.device)
        rollout.actor_h0 = self.actor_h.clone()
        rollout.critic_h0 = self.critic_h.clone()
        stats = EpisodeStats()
        wall = {"environment": 0.0, "inference": 0.0}

        for t in range(steps):
            start = time.perf_counter()
            obs = self.rows_of(env.obs)
            mask = self.rows_of(env.mask)
            logits, self.actor_h = self.actor(obs[None], self.actor_h, self.no_reset)
            value, self.critic_h = self.critic(obs[None], self.critic_h, self.no_reset)
            log_probs = policy.head_log_probs(logits[0], mask)
            actions = policy.sample(log_probs, self.generator)
            rollout.obs[t] = obs
            rollout.mask[t] = mask
            rollout.actions[t] = actions
            rollout.log_prob[t] = policy.action_log_prob(log_probs, actions)
            rollout.value[t] = value[0] * normalizer.std + normalizer.mean
            self.actions[self.row_game, self.row_seat] = actions.cpu().numpy()
            acted = time.perf_counter()

            env.step(self.actions)
            stepped = time.perf_counter()

            rollout.reward[t] = self.rows_of(env.reward)
            ended = env.ended.copy()
            if ended.any():
                stats.add(ended, env.final_info, self.self_play_games, self.episode_ticks)
                cut = torch.from_numpy(ended[self.row_game] != 0).to(self.device)
                # The value of the game at the cut, from the hidden state that saw the episode.
                cut_value, _ = self.critic(self.rows_of(env.final_obs)[None], self.critic_h, self.no_reset)
                rollout.ended[t] = cut
                rollout.cut_value[t] = torch.where(cut, cut_value[0] * normalizer.std + normalizer.mean, torch.zeros_like(cut_value[0]))
                keep = (~cut).float().unsqueeze(-1)
                self.actor_h = self.actor_h * keep
                self.critic_h = self.critic_h * keep
            wall["environment"] += stepped - acted
            wall["inference"] += (acted - start) + (time.perf_counter() - stepped)

        start = time.perf_counter()
        last_value, _ = self.critic(self.rows_of(env.obs)[None], self.critic_h, self.no_reset)
        rollout.last_value = last_value[0] * normalizer.std + normalizer.mean
        wall["inference"] += time.perf_counter() - start
        return rollout, stats, wall
