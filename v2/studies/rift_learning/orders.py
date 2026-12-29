"""The same learner without jobs: one seat gives an order every 8 ticks, as an agent of the lane does.

It is the plain alternative to learner.py and exists for one comparison (mc1a.py --orders). The starts,
the pay, the size of the networks and the time are the same. What differs is the action: ten verbs with
a direction, a distance or a unit, four times a second, instead of a camp every few looks.

It was written and tried for a few seconds, and never trained, because the minutes were needed elsewhere.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from learner import EXTRAS, OBS, REST, Pay, Work, inputs_of, layers, measure_inputs, rounds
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
    games: int = 64
    """Episodes of one round, each played to its end."""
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


def practise(setup: rift.RiftSetup, work: Work, starts: Sequence[bytes], seconds: float, pay: Pay, actor: nn.Module, critic: nn.Module, normalizer: ReturnNormalizer, s: OrderSettings) -> tuple[list[torch.Tensor], float]:
    """Plays every start once to its end. Returns inputs, masks, orders, log-probabilities, values and advantages of all steps, and what was paid in all."""
    env = batch(setup, work, starts, [seconds] * len(starts), len(starts), s.threads)
    kept: list[tuple] = []
    pays = []
    for step in range(round(seconds * 30 / EVERY)):
        x, mask = inputs_of(env.obs[:, work.seat].copy(), np.full(len(starts), seconds - step * SECONDS)), torch.from_numpy(env.mask[:, work.seat].copy()) > 0
        before = env.champions.copy(), env.teams.copy()
        with torch.no_grad():
            choice = Choice(actor(x), mask)
            order = choice.sample()
            kept.append((x, mask, order, choice.log_prob(order), critic(x)[:, 0] * normalizer.std + normalizer.mean))
        act(env, work, order)
        ended = np.asarray(env.ended) != int(rift.RiftEnd.NONE)
        pays.append(pay(*before, np.where(ended[:, None, None], env.final_champions, env.champions), np.where(ended[:, None, None], env.final_teams, env.teams)))
    x, mask, order, logp, value = (torch.stack(part) for part in zip(*kept, strict=True))
    discount, advantage, carried, following = 2.0 ** (-SECONDS / work.half_life), np.zeros(value.shape), 0.0, 0.0
    for t in range(len(pays) - 1, -1, -1):
        now = value[t].numpy()
        carried = pays[t] + discount * following - now + discount * s.trace * carried
        advantage[t], following = carried, now
    return [part.flatten(0, 1) for part in (x, mask, order, logp, value, torch.from_numpy(advantage).float())], float(np.sum(pays))


def train(setup: rift.RiftSetup, work: Work, starts: Sequence[bytes], seconds: Sequence[float], pay: Pay, clock: Clock, s: OrderSettings, stop: Callable[[nn.Module, int], bool],
          check_every: float = 3.0) -> tuple[nn.Module, list[dict]]:
    torch.manual_seed(s.seed)
    torch.set_num_threads(4)
    actor, critic = layers(OBS + EXTRAS, sum(HEADS), 0.01), layers(OBS + EXTRAS, 1, 1.0)
    optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=s.rate)
    normalizer, lengths = ReturnNormalizer(), np.asarray(seconds, dtype=float)

    def play_round(numbers: np.ndarray) -> tuple[list[torch.Tensor], float]:
        groups = [(length, numbers[lengths[numbers] == length]) for length in np.unique(lengths[numbers])]
        played = [practise(setup, work, [starts[n] for n in of], float(length), pay, actor, critic, normalizer, s) for length, of in groups]
        return [torch.cat(parts) for parts in zip(*[steps for steps, _ in played], strict=True)], sum(paid for _, paid in played)

    order = rounds(len(starts), s.games, np.random.default_rng(s.seed))
    measure_inputs(play_round(next(order))[0][0], actor, critic)
    log: list[dict] = []
    transitions = episodes = 0
    next_check = check_every
    while not clock.over():
        (x, mask, a, old, old_value, adv), paid = play_round(next(order))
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
        transitions, episodes = transitions + len(x), episodes + s.games
        log.append({"minutes": round(clock.minutes(), 2), "episodes": episodes, "transitions": transitions, "paid_per_episode": round(paid / s.games, 3), "entropy": round(float(now.entropy().mean().detach()), 3), "critic_fit": round(fit, 3)})
        if clock.minutes() >= next_check:
            next_check = clock.minutes() + check_every
            if stop(actor, len(log)):
                break
    clock.notes |= {"episodes": episodes, "transitions": transitions, "game_hours": round(transitions * SECONDS / 3600.0, 1)}
    return actor, log
