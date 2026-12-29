"""The same learner without jobs: one seat gives an order every 8 ticks, as an agent of the lane does.

It is the plain alternative to learner.py and exists for one comparison (mc1a.py --orders). The starts,
the pay, the size of the networks and the time are the same. What differs is the action: ten verbs with
a direction, a distance or a unit, four times a second, instead of a camp every few looks.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from learner import EXTRAS, OBS, REST, Pay, Work, inputs_of, layers
from ledger import Clock
from torch import nn

from lanesim import rift
from lanesim.rl.ppo import ReturnNormalizer, explained_variance

EVERY = 8
SECONDS = EVERY / 30.0
HEADS = rift.RIFT_HEAD_SIZES
VERBS = HEADS[0]
READS_PLACE, READS_UNIT = torch.zeros(VERBS), torch.zeros(VERBS)
READS_PLACE[[2, 6, 7]] = 1.0  # Move, CastAtPoint, Ward
READS_UNIT[[3, 5, 8]] = 1.0  # Attack, CastAtUnit, Smite


@dataclass(frozen=True)
class OrderSettings:
    games: int = 128
    steps: int = 128
    threads: int = 6
    rate: float = 5e-4
    entropy: float = 0.01
    trace: float = 0.99
    """In each step. It looks 27 s ahead, about as far as 0.95 for each decision of the learner with jobs."""
    epochs: int = 3
    parts: int = 8
    seed: int = 0


class Choice:
    """The four heads. A head counts only when the verb reads it."""

    def __init__(self, logits: torch.Tensor, mask: torch.Tensor) -> None:
        verb, direction, distance, unit = logits.split(list(HEADS), dim=-1)
        shut = torch.finfo(logits.dtype).min
        units = mask[:, VERBS:]
        self.verb = torch.distributions.Categorical(logits=verb.masked_fill(~mask[:, :VERBS], shut))
        self.direction, self.distance = torch.distributions.Categorical(logits=direction), torch.distributions.Categorical(logits=distance)
        self.unit = torch.distributions.Categorical(logits=unit.masked_fill(~units & units.any(-1, keepdim=True), shut))

    def sample(self) -> torch.Tensor:
        return torch.stack([self.verb.sample(), self.direction.sample(), self.distance.sample(), self.unit.sample()], dim=-1)

    def best(self) -> torch.Tensor:
        return torch.stack([h.logits.argmax(-1) for h in (self.verb, self.direction, self.distance, self.unit)], dim=-1)

    def log_prob(self, a: torch.Tensor) -> torch.Tensor:
        return self.verb.log_prob(a[:, 0]) + READS_PLACE[a[:, 0]] * (self.direction.log_prob(a[:, 1]) + self.distance.log_prob(a[:, 2])) + READS_UNIT[a[:, 0]] * self.unit.log_prob(a[:, 3])

    def entropy(self) -> torch.Tensor:
        p = self.verb.probs
        return self.verb.entropy() + (p * READS_PLACE).sum(-1) * (self.direction.entropy() + self.distance.entropy()) + (p * READS_UNIT).sum(-1) * self.unit.entropy()


def batch(setup: rift.RiftSetup, work: Work, starts: Sequence[bytes], seconds: Sequence[float], games: int, threads: int) -> rift.RiftVecEnv:
    env = rift.RiftVecEnv(setup, games, decision_interval=EVERY, threads=threads, starts=list(starts), lengths=[round(s * 30) for s in seconds])
    for g in range(games):
        for seat in range(rift.RIFT_SEATS):
            env.set_control(g, seat, rift.Control.ORDERS if seat == work.seat else rift.Control.JOB if seat in work.idle else rift.Control.SCRIPT)
    env.reset()
    return env


def act(env: rift.RiftVecEnv, work: Work, chosen: torch.Tensor) -> None:
    actions = np.zeros((env.games, rift.RIFT_SEATS, 4), dtype=np.int32)
    actions[:, list(work.idle), 0] = REST
    actions[:, work.seat] = chosen.numpy()
    env.step(actions)


def play(setup: rift.RiftSetup, work: Work, starts: Sequence[bytes], seconds: Sequence[float], actor: nn.Module, threads: int = 6, greedy: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """The records of the champions at the start and at each game's own deadline."""
    env = batch(setup, work, starts, seconds, len(starts), threads)
    first, last = env.champions.copy(), env.champions.copy()
    done = np.zeros(len(starts), dtype=bool)
    for step in range(int(np.ceil(max(seconds) * 30 / EVERY))):
        with torch.no_grad():
            choice = Choice(actor(inputs_of(env.obs[:, work.seat].copy(), np.asarray(seconds) - step * SECONDS)), torch.from_numpy(env.mask[:, work.seat].copy()) > 0)
        act(env, work, choice.best() if greedy else choice.sample())
        ended = (np.asarray(env.ended) != int(rift.RiftEnd.NONE)) & ~done
        last[ended] = env.final_champions[ended]
        done |= ended
    return first, last


def train(setup: rift.RiftSetup, work: Work, starts: Sequence[bytes], seconds: Sequence[float], pay: Pay, clock: Clock, s: OrderSettings, stop: Callable[[nn.Module, int], bool],
          check_every: float = 3.0) -> tuple[nn.Module, list[dict]]:
    torch.manual_seed(s.seed)
    torch.set_num_threads(4)
    actor, critic = layers(OBS + EXTRAS, sum(HEADS), 0.01), layers(OBS + EXTRAS, 1, 1.0)
    optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=s.rate)
    normalizer = ReturnNormalizer()
    env = batch(setup, work, starts, seconds, s.games, s.threads)
    lengths, start_of = np.asarray(seconds, dtype=float), np.arange(s.games) % len(starts)
    left = lengths[start_of].copy()
    log: list[dict] = []
    transitions = episodes = 0
    next_check = check_every
    while not clock.over():
        xs, masks, acts, logps, values, pays, ends = [], [], [], [], [], [], []
        for _ in range(s.steps):
            x, mask = inputs_of(env.obs[:, work.seat].copy(), left), torch.from_numpy(env.mask[:, work.seat].copy()) > 0
            before = env.champions.copy(), env.teams.copy()
            with torch.no_grad():
                choice = Choice(actor(x), mask)
                a = choice.sample()
                values.append(critic(x)[:, 0].numpy() * normalizer.std + normalizer.mean)
            act(env, work, a)
            ended = np.asarray(env.ended) != int(rift.RiftEnd.NONE)
            after = np.where(ended[:, None, None], env.final_champions, env.champions), np.where(ended[:, None, None], env.final_teams, env.teams)
            for kept, what in zip((xs, masks, acts, logps, pays, ends), (x, mask, a, choice.log_prob(a), pay(*before, *after), ended), strict=True):
                kept.append(what)
            left = left - SECONDS
            start_of[ended] = (start_of[ended] + 1) % len(starts)
            left[ended] = lengths[start_of[ended]]
            episodes += int(ended.sum())
        with torch.no_grad():
            following = critic(inputs_of(env.obs[:, work.seat].copy(), left))[:, 0].numpy() * normalizer.std + normalizer.mean
        advantage, carried = np.zeros((s.steps, s.games)), np.zeros(s.games)
        discount = 2.0 ** (-SECONDS / work.half_life)
        for t in range(s.steps - 1, -1, -1):
            alive = ~ends[t]
            carried = pays[t] + discount * following * alive - values[t] + discount * s.trace * carried * alive
            advantage[t], following = carried, values[t]
        x, mask, a, old = torch.cat(xs), torch.cat(masks), torch.cat(acts), torch.cat(logps)
        adv, old_value = torch.from_numpy(advantage.ravel()).float(), torch.from_numpy(np.array(values).ravel()).float()
        target = adv + old_value
        fit = explained_variance(old_value, target)
        normalizer.update(target)
        goal = ((target - normalizer.mean) / normalizer.std).float()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        for _ in range(s.epochs):
            for part in torch.randperm(len(x)).chunk(s.parts):
                now = Choice(actor(x[part]), mask[part])
                ratio = (now.log_prob(a[part]) - old[part]).exp()
                loss = -torch.min(ratio * adv[part], ratio.clamp(0.8, 1.2) * adv[part]).mean() + 0.5 * (critic(x[part])[:, 0] - goal[part]).square().mean() - s.entropy * now.entropy().mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters()], 0.5)
                optimizer.step()
        transitions += len(x)
        log.append({"minutes": round(clock.minutes(), 2), "episodes": episodes, "transitions": transitions, "paid_per_episode": round(float(np.sum(pays) / max(np.sum(ends), 1)), 3),
                    "entropy": round(float(now.entropy().mean().detach()), 3), "critic_fit": round(fit, 3)})
        if clock.minutes() >= next_check:
            next_check = clock.minutes() + check_every
            if stop(actor, len(log)):
                break
    clock.notes |= {"episodes": episodes, "transitions": transitions, "game_hours": round(transitions * SECONDS / 3600.0, 1)}
    return actor, log
