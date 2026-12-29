"""The collector: it plays the batch of games with the current policy and fills a rollout.

One policy plays both seats of the self-play games. In the other games seat 1 belongs to
a scripted controller, and that seat gives no agent transition. The agent rows are seat 0
of every game, then seat 1 of every self-play game. Every step reads and writes the
batch's arrays through those two index arrays, so no Python loop runs over games.
"""

import time

import numpy as np
import torch

import lanesim
from lanesim.rl import policy
from lanesim.rl.diagnostics import FIELD, diagnose
from lanesim.rl.ppo import Config, ReturnNormalizer, Rollout

END_NAMES = {int(end): end.name for end in lanesim.EpisodeEnd if end != lanesim.EpisodeEnd.NONE}
KINDS = ("self_play", "controller")


def controller_games(cfg: Config) -> int:
    return round(cfg.controller_share * cfg.games)


def agent_rows(cfg: Config) -> int:
    """Agent transitions per environment step of the whole batch."""
    return cfg.games + (cfg.games - controller_games(cfg))


def share(count: int, total: int) -> float | None:
    return count / total if total else None


class EpisodeStats:
    """What one iteration's play reported, by kind of game and seat.

    The self-play games are the first `self_play_games` of the batch and the games against
    a controller are the rest.
    """

    def __init__(self, self_play_games: int, games: int, cfg: Config):
        self.parts = {"self_play": slice(0, self_play_games), "controller": slice(self_play_games, games)}
        self.episode_ticks, self.decision_interval = cfg.episode_ticks, cfg.decision_interval
        self.ends = {name: 0 for name in END_NAMES.values()}
        self.finished = {kind: [] for kind in KINDS}
        # Per game and seat: steps played, and steps in which the seat's own gold changed.
        self.steps = 0
        self.own_gold_steps = np.zeros((games, lanesim.SEATS), dtype=np.int64)

    def add_step(self, own_gold_changed: np.ndarray) -> None:
        self.steps += 1
        self.own_gold_steps += own_gold_changed

    def add_ended(self, ended: np.ndarray, final_info: np.ndarray) -> None:
        for code, name in END_NAMES.items():
            self.ends[name] += int((ended == code).sum())
        # Only episodes of full length are reported: a staggered first episode is shorter.
        whole = (ended == int(lanesim.EpisodeEnd.TRUNCATED)) & (final_info[:, 0, FIELD["ticks"]] >= self.episode_ticks)
        for kind, part in self.parts.items():
            self.finished[kind].append(final_info[part][whole[part]])

    def report(self) -> dict:
        """Per kind of game: its finished episodes and each seat's diagnostics over them, or None with no episode."""
        out = {}
        for kind in KINDS:
            episodes = np.concatenate(self.finished[kind]) if self.finished[kind] else np.zeros((0, lanesim.SEATS, lanesim.INFO_SIZE))
            out[kind] = {"episodes": len(episodes)}
            for seat in range(lanesim.SEATS):
                out[kind][f"seat{seat}"] = diagnose(episodes[:, seat], self.decision_interval) if len(episodes) else None
        return out

    def reward_sparsity(self, reward: np.ndarray) -> dict:
        """Per kind of game and seat: the share of steps in which the seat's own gold changed,
        and for a seat the policy plays the share of its agent transitions with a non-zero reward.

        The two differ where the enemy also earns: the reward is a difference, so it moves
        with either seat's gold. `reward` is the rollout's, (steps, agent rows).
        """
        games = len(self.own_gold_steps)
        self_play = self.parts["self_play"].stop
        nonzero = (reward != 0).sum(axis=0)
        agent = {("self_play", 0): nonzero[:self_play], ("controller", 0): nonzero[self_play:games], ("self_play", 1): nonzero[games:]}
        out = {}
        for kind, part in self.parts.items():
            seats = self.steps * (part.stop - part.start)
            out[kind] = {}
            for seat in range(lanesim.SEATS):
                rates = {"own_gold_rate": share(int(self.own_gold_steps[part, seat].sum()), seats)}
                if (kind, seat) in agent:
                    rates["reward_rate"] = share(int(agent[kind, seat].sum()), seats)
                out[kind][f"seat{seat}"] = rates
        return out


class Collector:
    def __init__(self, env: lanesim.VecEnv, actor: policy.Actor, critic: policy.Critic, cfg: Config,
                 device: torch.device, generator: torch.Generator):
        self.env, self.actor, self.critic, self.device, self.generator = env, actor, critic, device, generator
        self.cfg = cfg
        games = env.games
        controlled = controller_games(cfg)
        self.self_play_games = games - controlled
        if controlled and not cfg.controllers:
            raise ValueError("a controller share above 0 needs at least one controller")
        for i in range(controlled):
            env.set_opponent(self.self_play_games + i, lanesim.BotKind[cfg.controllers[i % len(cfg.controllers)]], timed=cfg.controllers_timed)

        self.row_game = np.concatenate([np.arange(games), np.arange(self.self_play_games)])
        self.row_seat = np.concatenate([np.zeros(games, dtype=np.intp), np.ones(self.self_play_games, dtype=np.intp)])
        rows = len(self.row_game)
        # The memory of each agent row. It lives across rollouts, so a checkpoint saves it.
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
        stats = EpisodeStats(self.self_play_games, env.games, self.cfg)
        wall = {"environment": 0.0, "inference": 0.0}
        gold = env.info[:, :, FIELD["gold"]].copy()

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
            # A cut game's `info` already belongs to its next episode, whose gold starts at 0.
            gold_after = np.where((ended != 0)[:, None], env.final_info[:, :, FIELD["gold"]], env.info[:, :, FIELD["gold"]])
            stats.add_step(gold_after != gold)
            gold = env.info[:, :, FIELD["gold"]].copy()
            if ended.any():
                stats.add_ended(ended, env.final_info)
                cut = torch.from_numpy(ended[self.row_game] != 0).to(self.device)
                # The value of the game at the cut, from the hidden state that saw the episode.
                cut_value, _ = self.critic(self.rows_of(env.final_obs)[None], self.critic_h, self.no_reset)
                rollout.ended[t] = cut
                if self.cfg.time_limit_is_terminal:
                    # A game that the engine failed stopped for another reason, so it stays a truncation.
                    rollout.terminal[t] = torch.from_numpy(ended[self.row_game] == int(lanesim.EpisodeEnd.TRUNCATED)).to(self.device)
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
