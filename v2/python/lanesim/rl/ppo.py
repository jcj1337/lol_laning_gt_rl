"""PPO for the recurrent actor and critic: the rollout, the advantages and the update.

A rollout holds `steps` environment steps of `rows` agents. A row is one seat of one game
that the policy plays. The hidden state at the rollout's first step is stored, and the
update runs each network again over the whole stored sequence from that state (truncated
backpropagation through time over one rollout).
"""

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from lanesim import TICKS_PER_SECOND
from lanesim.rl import policy


@dataclass
class Config:
    ruleset: str = "v2/data/ruleset.toml"
    out: str = ""
    seed: int = 0
    device: str = "cpu"
    iterations: int = 2
    # A checkpoint every this many iterations. 0 saves only when the run stops.
    checkpoint_every: int = 0

    games: int = 64
    rollout: int = 64  # environment steps per iteration
    threads: int = 1
    decision_interval: int = 4
    observation_delay: int = 5
    episode_ticks: int = 18000
    random_phases: bool = True
    # What reaching `episode_ticks` means to the learner. False: a truncation. The game goes on,
    # and the target credits the critic's value of the view at the cut. True: a terminal end.
    # Nothing can be earned after it, and the target credits nothing. True is for a task that is
    # over at its time limit, such as pilot P1a (docs/v2/f0_pilots.md section 10.9).
    time_limit_is_terminal: bool = False
    # A start-book file (lanesim.start_book) that every training episode begins from. Empty
    # for the standard start at 0:00.
    start_book: str = ""
    # A file of saved actor parameters that a new run begins from, instead of random ones. The
    # critic is new in any case: it depends on the opponents, and it must learn the new game.
    init_actor: str = ""
    # In the first so many iterations only the critic learns. A new critic's advantages are
    # noise, and they would spoil an actor that already plays.
    critic_warmup: int = 0

    # The share of games whose seat 1 is played by a scripted controller, and which ones.
    controller_share: float = 0.25
    controllers: tuple[str, ...] = ("LAST_HITTER", "PUSHER")
    # True holds those controllers to an agent's decision interval and observation delay.
    controllers_timed: bool = False

    # The learning curve: every `eval_every` iterations the actor plays whole episodes at
    # seat 0 against each of `eval_controllers`, from the starts of `eval_book` in order (from
    # 0:00 when that is empty). 0 never evaluates. A book used here must be a held-out one, and
    # not the one kept for the final reading.
    eval_every: int = 0
    eval_book: str = ""
    eval_controllers: tuple[str, ...] = ("STILL",)
    # Early stopping on the greedy score of those evaluations (lanesim.rl.evaluate.SCORES
    # names the scores), the lowest over the controllers. A pass line of 0 never stops a run early.
    pass_score: str = "gold_share"
    pass_line: float = 0.0
    # The first evaluation that reads as a plateau saves the run and stops it, so that someone
    # looks before more is spent. `--resume` goes on, and the run does not pause again.
    pause_on_plateau: bool = False
    # The least gain over a quarter of the budget that is not a plateau, in units of the score.
    # 0 means 5% of the pass line.
    plateau_gain: float = 0.0
    # The most minutes a run may take, its evaluations included, across resumes. 0 is no limit.
    max_minutes: float = 0.0

    width: int = 128
    half_life_s: float = 60.0
    # The trace decay of GAE at a decision interval of 4 ticks. `lambda_for_interval`
    # converts it to the run's own interval.
    gae_lambda: float = 0.95
    learning_rate: float = 3.0e-4
    epochs: int = 2
    minibatches: int = 4
    clip: float = 0.2
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5


def gamma_from_half_life(decision_interval: int, half_life_s: float) -> float:
    """The discount per environment step under which a reward loses half its weight in
    `half_life_s` seconds of game time."""
    return 2.0 ** (-(decision_interval / TICKS_PER_SECOND) / half_life_s)


REFERENCE_DECISION_INTERVAL = 4


def lambda_for_interval(decision_interval: int, gae_lambda: float) -> float:
    """The trace decay per environment step that fades as fast, in seconds of game time, as
    `gae_lambda` does at the reference interval of 4 ticks.

    With a fixed decay per step, an agent that decides every tick would average its
    advantages over a quarter of the game time of one that decides every 4 ticks, and a
    comparison of intervals would also compare two estimators (docs/v2/f0_pilots.md section 8).
    """
    return gae_lambda ** (decision_interval / REFERENCE_DECISION_INTERVAL)


@dataclass
class Rollout:
    obs: torch.Tensor  # (steps, rows, OBS_SIZE)
    mask: torch.Tensor  # (steps, rows, MASK_SIZE)
    actions: torch.Tensor  # (steps, rows, 4)
    log_prob: torch.Tensor  # (steps, rows)
    value: torch.Tensor  # (steps, rows), in reward units
    reward: torch.Tensor  # (steps, rows)
    ended: torch.Tensor  # (steps, rows) bool: the episode ended with this step, in either way
    terminal: torch.Tensor  # (steps, rows) bool: of those, the ends after which nothing can be earned
    cut_value: torch.Tensor  # (steps, rows): the critic's value of the game at the cut, 0 elsewhere
    actor_h0: torch.Tensor  # (rows, width): hidden state before the first step
    critic_h0: torch.Tensor
    last_value: torch.Tensor  # (rows,): the value of the observation after the last step

    @staticmethod
    def empty(steps: int, rows: int, obs_size: int, mask_size: int, device: torch.device) -> "Rollout":
        def zeros(*shape, dtype=torch.float32):
            return torch.zeros(shape, dtype=dtype, device=device)

        return Rollout(
            obs=zeros(steps, rows, obs_size),
            mask=zeros(steps, rows, mask_size, dtype=torch.uint8),
            actions=zeros(steps, rows, 4, dtype=torch.int64),
            log_prob=zeros(steps, rows),
            value=zeros(steps, rows),
            reward=zeros(steps, rows),
            ended=zeros(steps, rows, dtype=torch.bool),
            terminal=zeros(steps, rows, dtype=torch.bool),
            cut_value=zeros(steps, rows),
            actor_h0=zeros(0),
            critic_h0=zeros(0),
            last_value=zeros(rows),
        )

    def resets(self) -> torch.Tensor:
        """1 where a row's hidden state is cleared before a step: the step after a cut."""
        resets = torch.zeros_like(self.reward)
        resets[1:] = self.ended[:-1].float()
        return resets


def gae(reward, value, ended, terminal, cut_value, last_value, gamma: float, lam: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalized advantage estimates and the returns they imply.

    Every argument but `last_value` is (steps, rows). An episode that `ended` is a truncation
    unless `terminal` says otherwise. After a truncation the step's target bootstraps from
    `cut_value`, and after a terminal end from nothing. Nothing of the next episode flows
    back across either.
    """
    steps = reward.shape[0]
    advantage = torch.zeros_like(reward)
    carried = torch.zeros_like(last_value)
    next_value = last_value
    for t in reversed(range(steps)):
        cut = ended[t]
        following = torch.where(cut, cut_value[t].masked_fill(terminal[t], 0.0), next_value)
        delta = reward[t] + gamma * following - value[t]
        carried = delta + gamma * lam * torch.where(cut, torch.zeros_like(carried), carried)
        advantage[t] = carried
        next_value = value[t]
    return advantage, advantage + value


class ReturnNormalizer:
    """The running mean and variance of the returns. The critic predicts (return - mean) / std."""

    def __init__(self):
        self.mean = 0.0
        self.var = 1.0
        self.count = 0.0

    @property
    def std(self) -> float:
        return math.sqrt(self.var) + 1.0e-8

    def update(self, returns: torch.Tensor) -> None:
        n = float(returns.numel())
        mean = float(returns.double().mean())
        var = float(returns.double().var(correction=0))
        total = self.count + n
        shift = mean - self.mean
        self.var = (self.var * self.count + var * n + shift * shift * self.count * n / total) / total
        self.mean += shift * n / total
        self.count = total

    def state(self) -> dict:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load(self, state: dict) -> None:
        self.mean, self.var, self.count = state["mean"], state["var"], state["count"]


def explained_variance(value: torch.Tensor, returns: torch.Tensor) -> float:
    """1 when the critic predicts the returns exactly, 0 when it does no better than their mean."""
    spread = float(returns.var())
    return float("nan") if spread == 0.0 else 1.0 - float((returns - value).var()) / spread


def update(actor: nn.Module, critic: nn.Module, optimizer: torch.optim.Optimizer, normalizer: ReturnNormalizer,
           rollout: Rollout, cfg: Config, rng: np.random.Generator, train_actor: bool = True) -> dict:
    """One PPO update from one rollout. Returns the statistics of the update. The actor stays as it is without `train_actor`."""
    gamma = gamma_from_half_life(cfg.decision_interval, cfg.half_life_s)
    lam = lambda_for_interval(cfg.decision_interval, cfg.gae_lambda)
    advantage, returns = gae(rollout.reward, rollout.value, rollout.ended, rollout.terminal, rollout.cut_value, rollout.last_value, gamma, lam)
    normalizer.update(returns)
    target = (returns - normalizer.mean) / normalizer.std
    advantage = (advantage - advantage.mean()) / (advantage.std() + 1.0e-8)
    resets = rollout.resets()
    rows = rollout.reward.shape[1]

    sums = {"policy_loss": 0.0, "value_loss": 0.0, "approx_kl": 0.0, "clip_fraction": 0.0, "entropy": 0.0}
    head_entropy = torch.zeros(4, device=rollout.reward.device)
    batches = 0
    for _ in range(cfg.epochs):
        for chosen in np.array_split(rng.permutation(rows), min(cfg.minibatches, rows)):
            idx = torch.as_tensor(chosen, device=rollout.reward.device)
            logits, _ = actor(rollout.obs[:, idx], rollout.actor_h0[idx], resets[:, idx])
            log_probs = policy.head_log_probs(logits, rollout.mask[:, idx])
            log_prob = policy.action_log_prob(log_probs, rollout.actions[:, idx])
            action_entropy, per_head = policy.entropy(log_probs)

            change = log_prob - rollout.log_prob[:, idx]
            ratio = change.exp()
            adv = advantage[:, idx]
            policy_loss = -torch.min(ratio * adv, ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip) * adv).mean()

            value, _ = critic(rollout.obs[:, idx], rollout.critic_h0[idx], resets[:, idx])
            value_loss = 0.5 * ((value - target[:, idx]) ** 2).mean()

            loss = value_loss
            if train_actor:
                loss = loss + policy_loss - cfg.entropy_coef * action_entropy.mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm)
            nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                sums["policy_loss"] += float(policy_loss)
                sums["value_loss"] += float(value_loss)
                sums["approx_kl"] += float(-change.mean())
                sums["clip_fraction"] += float(((ratio - 1.0).abs() > cfg.clip).float().mean())
                sums["entropy"] += float(action_entropy.mean())
                head_entropy += per_head.mean(dim=(0, 1))
            batches += 1

    stats = {key: total / batches for key, total in sums.items()}
    stats["entropy_per_head"] = dict(zip(("verb", "direction", "distance", "unit"), (head_entropy / batches).tolist()))
    stats["explained_variance"] = explained_variance(rollout.value, returns)
    stats["gamma"] = gamma
    stats["gae_lambda"] = lam
    return stats
