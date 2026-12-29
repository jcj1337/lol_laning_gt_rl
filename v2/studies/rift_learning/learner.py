"""One learner that names jobs on the full map, while scripts play the other nine seats.

A job is one of the engine's 29 (rift_layout.hpp), and a script carries it out. The learner is asked again
when the job is over, so a decision lasts from 5 s to about a minute (`Holder`). Its return counts the real
length of each decision. The parts here are shared by all studies of this folder:

  Work        which seat learns, which jobs it may name, and how long an episode can be
  play        lets any chooser play a list of starts, and keeps the records: agents, rules and fixed plans alike
  train       PPO for one Work, with the clock of the ledger. Each round plays 64 starts from beginning to end

The first runs of MC1a, MC1b and MC2 used another `train` (commit 0817bee), in which a review found three faults.
Their networks load only with the code of that commit. docs/v2/mc1_mc2.md section 8 says what was wrong.
"""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace

import numpy as np
import torch
from ledger import Clock
from torch import nn

from lanesim import rift
from lanesim.rl.ppo import ReturnNormalizer, explained_variance

SCRIPT, REST = 0, 1
INTERVAL = 150
"""Ticks between two looks at the game: 5 s."""
SECONDS = INTERVAL / 30.0
SECTION = {name: at for name, at, _, _ in rift.RIFT_SECTIONS}
OBS = rift.RIFT_OBS_SIZE
EXTRAS = 1
"""What the learner sees besides the observation: the time that is left in the episode."""
FAR = 3.0
"""Minutes. A camp that comes later comes after the end of every episode here, so the learner reads any later time as this one."""


def farm(lane: int) -> int:
    return 2 + lane


def push(lane: int) -> int:
    return 5 + lane


def clear(camp: int) -> int:
    return 8 + camp


def hunt(enemy: int) -> int:
    return 24 + enemy


def camp_rows(obs: np.ndarray) -> np.ndarray:
    """What the seat's team knows of the camps, shape (games, 16, 5): place (2), believed there, time known, minutes until then."""
    return obs[:, SECTION["camps"] : SECTION["camps"] + 80].reshape(-1, 16, 5)


def alive(obs: np.ndarray) -> np.ndarray:
    return obs[:, SECTION["self"] + 2] > 0


def health(obs: np.ndarray) -> np.ndarray:
    return obs[:, SECTION["self"] + 4]


def place(obs: np.ndarray) -> np.ndarray:
    """The seat's own place, turned so that its base is at the bottom left."""
    return obs[:, SECTION["self"] : SECTION["self"] + 2] * 7000.0


@dataclass(frozen=True)
class Work:
    seat: int
    jobs: tuple[int, ...]
    """The jobs that it chooses from, as the engine numbers them."""
    half_life: float
    """Seconds after which a reward counts half. Infinite when an episode is the whole problem."""
    idle: tuple[int, ...] = ()
    """Seats that stay at home, for a study of one champion alone."""
    hurt: float = 0.0
    """Below this share of its HP the learner is asked at every look, so that it can break off what it does."""
    others: tuple[int, ...] = ()
    """Seats that a start can send to `camp` (`send`)."""
    camp: int = -1

    @property
    def discount(self) -> float:
        """For one look of 5 s."""
        return float(2.0 ** (-SECONDS / self.half_life))


DUE = 25.0
"""Seconds before its camp comes at which a sent seat sets out."""


def send(work: Work, obs: np.ndarray, sent: np.ndarray, actions: np.ndarray) -> None:
    """The seats that a start sends to the camp go there when it is there or due, while they have 30% of their HP. Until then, after it and otherwise they follow the script.

    `obs` has all seats of every game, and `sent` says who is sent, shape (games, 10). Each seat goes by what its own team knows.
    """
    for seat in work.others:
        row = camp_rows(obs[:, seat])[:, work.camp]
        due = (row[:, 2] > 0) | ((row[:, 3] > 0) & (row[:, 4] * 60.0 < DUE))
        actions[:, seat, 0] = np.where(sent[:, seat] & due & (health(obs[:, seat]) > 0.3), clear(work.camp), SCRIPT)


class Holder:
    """Which job each game's learner has, and whether it goes on.

    A camp is held until it is gone, also while the champion waits for one that comes within 45 s, for a
    minute at most. Going home lasts until the champion is there and well, for 40 s at most. Work in a
    lane and a hunt last 10 s. A champion below `hurt` is asked at every look, unless it is going home.
    Nobody is asked while the champion is dead.
    """

    def __init__(self, games: int, home: np.ndarray, hurt: float = 0.0) -> None:
        self.job, self.held, self.home, self.hurt = np.full(games, REST), np.zeros(games, dtype=int), home, hurt

    def asks(self, obs: np.ndarray) -> np.ndarray:
        camp = np.clip(self.job - clear(0), 0, 15)
        row = camp_rows(obs)[np.arange(len(obs)), camp]
        is_camp = (self.job >= clear(0)) & (self.job < hunt(0))
        soon = (row[:, 3] > 0) & (row[:, 4] * 60.0 < 45.0)
        goes_on = np.where(is_camp, ((row[:, 2] > 0) | soon) & (self.held < 12), self.held < 2)
        goes_on &= health(obs) >= self.hurt
        resting = self.job == REST
        well = (np.hypot(*(place(obs) - self.home).T) < 1200.0) & (health(obs) > 0.9)
        goes_on = np.where(resting, ~well & (self.held < 8), goes_on)
        return alive(obs) & ~(goes_on & (self.held > 0))

    def take(self, asked: np.ndarray, jobs: np.ndarray) -> np.ndarray:
        self.job = np.where(asked, jobs, self.job)
        self.held = np.where(asked, 1, self.held + 1)
        return self.job

    def begin_again(self, ended: np.ndarray) -> None:
        self.held[ended] = 0


Chooser = Callable[[np.ndarray, np.ndarray, int], np.ndarray]
"""Names a job for every game from (what the seats see, seconds left, the number of the look). Only the games that ask use it."""


def batch(setup: rift.RiftSetup, work: Work, starts: Sequence[bytes], seconds: Sequence[float], games: int, styles: Sequence[tuple[rift.Style, rift.Style]], threads: int) -> rift.RiftVecEnv:
    """Games whose learner names jobs. Game g plays by `styles[g % len(styles)]`, and its episodes go through the starts from the g-th on."""
    env = rift.RiftVecEnv(setup, games, decision_interval=INTERVAL, threads=threads, starts=list(starts), lengths=[round(s * 30) for s in seconds])
    for g in range(games):
        for seat in range(rift.RIFT_SEATS):
            env.set_control(g, seat, rift.Control.JOB if seat in (work.seat, *work.idle, *work.others) else rift.Control.SCRIPT)
        for team in range(2):
            env.set_style(g, team, styles[g % len(styles)][team])
    env.reset()
    return env


def no_actions(work: Work, games: int) -> np.ndarray:
    """The array of actions with the idle seats told to rest. The learner's job goes into column `work.seat`."""
    actions = np.zeros((games, rift.RIFT_SEATS, 4), dtype=np.int32)
    actions[:, list(work.idle), 0] = REST
    return actions


def home_of(setup: rift.RiftSetup) -> np.ndarray:
    return np.array(setup.fountains[0])


@dataclass
class Played:
    champions: np.ndarray  # (looks + 1, starts, 10, fields)
    teams: np.ndarray  # (looks + 1, starts, 2, fields)
    jobs: np.ndarray  # (looks, starts), the job in each look
    asked: np.ndarray  # (looks, starts), whether it was chosen there
    everybody: np.ndarray  # (looks, starts, 10), the job of every seat, 0 for the script's own choice

    def at(self, seconds: Sequence[float]) -> np.ndarray:
        """The champions of each start at its own time, shape (starts, 10, fields). The games go on until the longest one is over."""
        looks = np.round(np.asarray(seconds) / SECONDS).astype(int)
        return self.champions[looks, np.arange(len(looks))]


def play(setup: rift.RiftSetup, work: Work, starts: Sequence[bytes], seconds: Sequence[float], choose: Chooser, styles: Sequence[tuple[rift.Style, rift.Style]] = ((rift.Style.FIRST, rift.Style.FIRST),),
         then: float = 0.0, threads: int = 6, sent: np.ndarray | None = None, after: tuple[rift.Style, rift.Style] | None = None) -> Played:
    """Plays every start once. The chooser has `seconds` of each, and then the script leads the seat for `then` seconds more. `sent` holds for the chooser's seconds.

    Game g is played by `styles[g % len(styles)]`, and by `after` once the chooser's seconds are over, when that is given. A game that ends early keeps its last record and is not asked again.
    """
    count, longest = len(starts), int(np.ceil((max(seconds) + then) / SECONDS))
    env = batch(setup, work, starts, [(longest + 1) * SECONDS] * count, count, styles, threads)
    holder, own = Holder(count, home_of(setup), work.hurt), np.asarray(seconds)
    actions = no_actions(work, count)
    champions, teams, jobs, asked, everybody = [env.champions.astype(np.float32)], [env.teams.astype(np.float32)], [], [], []
    over = np.zeros(count, dtype=bool)
    sent = np.zeros((count, rift.RIFT_SEATS), dtype=bool) if sent is None else sent
    for look in range(longest):
        obs = env.obs[:, work.seat].copy()
        left = own - look * SECONDS
        for g in np.flatnonzero((left <= 0) & (left > -SECONDS)) if after else ():
            env.set_style(g, 0, after[0])
            env.set_style(g, 1, after[1])
        asks = holder.asks(obs) & (left > 0) & ~over
        job = holder.take(asks, choose(obs, left, look))
        actions[:, work.seat, 0] = np.where(left > 0, np.where(alive(obs), job, REST), SCRIPT)
        send(work, env.obs, sent & (left > 0)[:, None], actions)
        everybody.append(actions[:, :, 0].copy())
        env.step(actions)
        ended = np.asarray(env.ended) != int(rift.RiftEnd.NONE)
        now = np.where(ended[:, None, None], env.final_champions, env.champions), np.where(ended[:, None, None], env.final_teams, env.teams)
        champions.append(np.where(over[:, None, None], champions[-1], now[0]).astype(np.float32))
        teams.append(np.where(over[:, None, None], teams[-1], now[1]).astype(np.float32))
        jobs.append(np.where(left > 0, job, SCRIPT))
        asked.append(asks)
        over |= ended
    return Played(np.array(champions), np.array(teams), np.array(jobs), np.array(asked), np.array(everybody))


class Scaled(nn.Module):
    """Gives every input a mean of 0 and a spread of 1, and cuts it at 5 spreads. `train` measures both in one round before it learns, and they stay."""

    def __init__(self, inputs: int) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(inputs))
        self.register_buffer("spread", torch.ones(inputs))

    def measure(self, x: torch.Tensor) -> None:
        spread = x.std(0)
        self.mean.copy_(x.mean(0))
        # An input that never changed keeps its size, and one that hardly changed is not blown up more than 20 times.
        self.spread.copy_(torch.where(spread < 1e-6, torch.ones_like(spread), spread.clamp(min=0.05)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / self.spread).clamp(-5.0, 5.0)


def layers(inputs: int, out: int, last: float) -> nn.Sequential:
    net = nn.Sequential(Scaled(inputs), nn.Linear(inputs, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, out))
    nn.init.orthogonal_(net[-1].weight, last)
    return net


class CampActor(nn.Module):
    """Names a job, and scores every camp with the same small network.

    The plain network of `layers` has to learn for each of the camps anew what "near" and "comes soon" mean. Here
    one network sees a camp's own five numbers, a learned mark for which camp it is, and what the rest of the
    network made of the whole observation. It says nothing of what is good.
    """

    def __init__(self, work: Work) -> None:
        super().__init__()
        self.trunk = nn.Sequential(Scaled(OBS + EXTRAS), nn.Linear(OBS + EXTRAS, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh())
        self.jobs = nn.Linear(128, len(work.jobs))
        self.mark = nn.Parameter(torch.zeros(16, 8))
        self.score = nn.Sequential(nn.Linear(128 + 5 + 8, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
        camps = [(k, job - clear(0)) for k, job in enumerate(work.jobs) if clear(0) <= job < hunt(0)]
        self.columns, self.camps = [k for k, _ in camps], [c for _, c in camps]
        nn.init.orthogonal_(self.jobs.weight, 0.01)
        nn.init.orthogonal_(self.score[-1].weight, 0.01)
        nn.init.normal_(self.mark, std=0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seen = self.trunk(x)
        # Places are in units of 7,000 and times in minutes. The factor gives both a spread near 1.
        rows = x[:, SECTION["camps"] : SECTION["camps"] + 80].reshape(-1, 16, 5)[:, self.camps] * torch.tensor([4.0, 4.0, 1.0, 1.0, 1.0])
        marks = self.mark[self.camps].expand(len(x), -1, -1)
        each = torch.cat([seen[:, None].expand(-1, len(self.camps), -1), rows, marks], dim=-1)
        out = self.jobs(seen)
        return out.index_add(1, torch.tensor(self.columns), self.score(each)[..., 0])


class Critic(nn.Module):
    """Foresees what is still paid, from what the policy sees and from what earlier plays of the same start were paid from this look on.

    A start is played many times, and most of the spread of what it pays belongs to the start and not to the choices.
    The policy never sees the second part. Earlier plays do not depend on what is chosen now, so the
    advantage is as right on average as with any critic (GAE is exact only at a trace of 1) and has less luck in it. `earlier` is 0 for a start that is new.
    """

    def __init__(self, inputs: int) -> None:
        super().__init__()
        self.net = layers(inputs, 1, 1.0)
        self.trust = nn.Parameter(torch.tensor(0.5))

    def forward(self, x: torch.Tensor, earlier: torch.Tensor) -> torch.Tensor:
        return self.net(x)[:, 0] + self.trust * earlier


def inputs_of(obs: np.ndarray, left: np.ndarray) -> torch.Tensor:
    x = np.concatenate([obs, np.asarray(left, dtype=np.float32)[:, None] / 60.0], axis=1).astype(np.float32)
    minutes = x[:, SECTION["camps"] + 4 : SECTION["camps"] + 80 : 5]
    np.minimum(minutes, FAR, out=minutes)
    return torch.from_numpy(x)


def agent(work: Work, actor: nn.Module) -> Chooser:
    """The learned policy, always its most probable job."""
    jobs = np.array(work.jobs)

    def choose(obs: np.ndarray, left: np.ndarray, look: int) -> np.ndarray:
        with torch.no_grad():
            return jobs[actor(inputs_of(obs, left)).argmax(-1).numpy()]
    return choose


def lasting_gae(reward: np.ndarray, value: np.ndarray, asked: np.ndarray, discount: float, trace: float) -> np.ndarray:
    """GAE for decisions that last, over complete episodes, shape (looks, games). `asked` marks the looks at which one begins.

    The reward of a decision is the discounted sum of its looks, and the value after it is discounted by its
    length. The last decision of an episode gets all that is paid until its end, and nothing comes after that.
    """
    games = reward.shape[1]
    paid, carried, lasts, following = np.zeros(games), np.zeros(games), np.zeros(games), np.zeros(games)
    advantage = np.zeros(reward.shape)
    for t in range(len(reward) - 1, -1, -1):
        paid = reward[t] + discount * paid
        lasts = lasts + 1
        factor = discount**lasts
        delta = paid + factor * following - value[t] + factor * trace * carried
        advantage[t] = np.where(asked[t], delta, 0.0)
        carried, following = np.where(asked[t], delta, carried), np.where(asked[t], value[t], following)
        paid, lasts = np.where(asked[t], 0.0, paid), np.where(asked[t], 0.0, lasts)
    return advantage


@dataclass(frozen=True)
class Settings:
    games: int = 64
    """Episodes of one round. Each is played to its end, and then the networks change."""
    threads: int = 8
    rate: float = 5e-4
    entropy: float = 0.01
    trace: float = 0.95
    epochs: int = 4
    parts: int = 4
    seed: int = 0


Pay = Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray]
"""The learner's reward in each game from (champions, teams) before and after a look."""


@dataclass
class Decisions:
    """What a round leaves to learn from, a row for each decision."""

    x: torch.Tensor
    earlier: torch.Tensor
    job: torch.Tensor
    logp: torch.Tensor
    value: torch.Tensor
    advantage: torch.Tensor


def rounds(starts: int, games: int, rng: np.random.Generator) -> Iterator[np.ndarray]:
    """The numbers of the starts of each round, without end. Every start comes once before any of them comes again."""
    waiting = np.zeros(0, dtype=int)
    while True:
        while len(waiting) < games:
            waiting = np.concatenate([waiting, rng.permutation(starts)])
        yield waiting[:games]
        waiting = waiting[games:]


class Memory:
    """What earlier plays of each start were paid from every look on, discounted: a mean in which the latest play counts at least a quarter."""

    def __init__(self, starts: int, looks: int) -> None:
        self.paid, self.plays = np.zeros((starts, looks)), np.zeros(starts, dtype=int)

    def earlier(self, numbers: np.ndarray, normalizer: ReturnNormalizer) -> np.ndarray:
        """In the units of the critic, shape (games, looks)."""
        return np.where(self.plays[numbers, None] > 0, (self.paid[numbers] - normalizer.mean) / normalizer.std, 0.0)

    def keep(self, numbers: np.ndarray, paid: np.ndarray, discount: float) -> None:
        """`paid` has the shape (looks, games)."""
        follows = np.zeros_like(paid)
        total = np.zeros(len(numbers))
        for t in range(len(paid) - 1, -1, -1):
            total = paid[t] + discount * total
            follows[t] = total
        self.plays[numbers] += 1
        weight = np.maximum(1.0 / self.plays[numbers], 0.25)[:, None]
        self.paid[numbers, : len(paid)] += weight * (follows.T - self.paid[numbers, : len(paid)])


def practise(setup: rift.RiftSetup, work: Work, starts: Sequence[bytes], sent: np.ndarray, seconds: float, tail: float, styles: Sequence[tuple[rift.Style, rift.Style]], pay: Pay, actor: nn.Module, critic: Critic, normalizer: ReturnNormalizer, s: Settings,
             earlier: np.ndarray | None = None) -> tuple[Decisions, np.ndarray]:
    """Plays every start once to its end with jobs drawn from the policy. Returns the decisions and what was paid, shape (looks, games). `earlier` is from `Memory`."""
    jobs = np.array(work.jobs)
    looks: list[tuple[torch.Tensor, ...]] = []
    before = torch.zeros(len(starts), int(np.ceil((seconds + tail) / SECONDS))) if earlier is None else torch.from_numpy(earlier).float()

    def explore(obs: np.ndarray, left: np.ndarray, look: int) -> np.ndarray:
        x = inputs_of(obs, np.maximum(left, 0.0))
        with torch.no_grad():
            chosen = torch.distributions.Categorical(logits=actor(x))
            job = chosen.sample()
            looks.append((x, before[:, look], job, chosen.log_prob(job), critic(x, before[:, look]) * normalizer.std + normalizer.mean))
        return jobs[job.numpy()]

    played = play(setup, work, starts, [seconds] * len(starts), explore, styles, tail, s.threads, sent)
    paid = pay(played.champions[:-1], played.teams[:-1], played.champions[1:], played.teams[1:])
    x, known, job, logp, value = (torch.stack(part) for part in zip(*looks, strict=True))
    advantage = torch.from_numpy(lasting_gae(paid, value.numpy(), played.asked, work.discount, s.trace)).float()
    asked = torch.from_numpy(played.asked)
    return Decisions(x[asked], known[asked], job[asked], logp[asked], value[asked], advantage[asked]), paid


def improve(actor: nn.Module, critic: Critic, optimizer: torch.optim.Optimizer, normalizer: ReturnNormalizer, d: Decisions, s: Settings) -> tuple[float, float]:
    """One update of PPO. Returns the entropy of the policy and how much of the returns the critic had foreseen."""
    target = d.advantage + d.value
    fit = explained_variance(d.value, target)
    normalizer.update(target)
    goal = ((target - normalizer.mean) / normalizer.std).float()
    advantage = (d.advantage - d.advantage.mean()) / (d.advantage.std() + 1e-8)
    for _ in range(s.epochs):
        for part in torch.randperm(len(d.x)).chunk(s.parts):
            now = torch.distributions.Categorical(logits=actor(d.x[part]))
            ratio = (now.log_prob(d.job[part]) - d.logp[part]).exp()
            loss = -torch.min(ratio * advantage[part], ratio.clamp(0.8, 1.2) * advantage[part]).mean() + 0.5 * (critic(d.x[part], d.earlier[part]) - goal[part]).square().mean() - s.entropy * now.entropy().mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters()], 0.5)
            optimizer.step()
    return float(now.entropy().mean().detach()), fit


def measure_inputs(x: torch.Tensor, *networks: nn.Module) -> None:
    for network in networks:
        for part in network.modules():
            if isinstance(part, Scaled):
                part.measure(x)


def normalizer_of(d: Decisions) -> ReturnNormalizer:
    """The mean and spread that a critic's output is scaled by, for one that was saved without them: the line that fits the returns best.

    `d` was played with a new normalizer, no memory and a trace of 1.
    """
    raw, target = d.value.double(), (d.advantage + d.value).double()
    slope = float(((raw - raw.mean()) * (target - target.mean())).mean() / raw.var(correction=0))
    out = ReturnNormalizer()
    out.load({"mean": float(target.mean()) - slope * float(raw.mean()), "var": max(slope, 1e-3) ** 2, "count": float(len(raw))})
    return out


def train(setup: rift.RiftSetup, work: Work, starts: Sequence[bytes], seconds: Sequence[float], styles: Sequence[tuple[rift.Style, rift.Style]], pay: Pay, clock: Clock, s: Settings, actor: nn.Module,
          stop: Callable[[nn.Module, int], bool] | None = None, check_every: float = 2.0, tail: float = 0.0, sent: np.ndarray | None = None, saved: dict | None = None) -> tuple[dict, list[dict]]:
    """Trains `actor` until `stop` says that the criterion is met, asked every `check_every` minutes, or until the clock is over. Returns all that a later run needs to go on, and the curve.

    `saved` goes on from such a record. From a run before the critic had a memory it holds only the two networks. Then the
    scale of the critic is measured again, and the optimizer and the memory begin anew.

    Checks count as training time. The learner decides for `seconds` of each start. Then the script leads its
    seat for `tail` seconds more, whose pay belongs to the last decision, so that a decision answers for what
    it leaves behind.
    """
    torch.manual_seed(s.seed)
    torch.set_num_threads(3)
    critic = Critic(OBS + EXTRAS)
    optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=s.rate)
    normalizer, lengths = ReturnNormalizer(), np.asarray(seconds, dtype=float)
    memory = Memory(len(starts), int(np.ceil((lengths.max() + tail) / SECONDS)))
    sent = np.zeros((len(starts), rift.RIFT_SEATS), dtype=bool) if sent is None else sent

    def play_round(numbers: np.ndarray, s: Settings = s) -> tuple[Decisions, float]:
        """Starts with the same deadline are played together, so that no game waits for a longer one."""
        parts, total = [], 0.0
        for length in np.unique(lengths[numbers]):
            of = numbers[lengths[numbers] == length]
            decisions, paid = practise(setup, work, [starts[n] for n in of], sent[of], float(length), tail, styles, pay, actor, critic, normalizer, s, memory.earlier(of, normalizer))
            memory.keep(of, paid, work.discount)
            parts.append(decisions)
            total += float(paid.sum())
        return Decisions(*(torch.cat([getattr(p, name) for p in parts]) for name in Decisions.__dataclass_fields__)), total

    order = rounds(len(starts), s.games, np.random.default_rng(s.seed))
    if saved is None:
        measure_inputs(play_round(next(order))[0].x, actor, critic)
    elif "normalizer" in saved:
        actor.load_state_dict(saved["actor"])
        critic.load_state_dict(saved["critic"])
        optimizer.load_state_dict(saved["optimizer"])
        normalizer.load(saved["normalizer"])
        memory.paid, memory.plays = saved["memory"]["paid"], saved["memory"]["plays"]
    else:
        actor.load_state_dict(saved["actor"])
        critic.net.load_state_dict(saved["critic"])
        found = [play_round(next(order), replace(s, trace=1.0))[0] for _ in range(4)]
        normalizer = normalizer_of(Decisions(*(torch.cat([getattr(d, name) for d in found]) for name in Decisions.__dataclass_fields__)))
    log: list[dict] = []
    decisions, episodes, played_seconds, next_check = 0, 0, 0.0, check_every
    while not clock.over():
        numbers = next(order)
        d, paid = play_round(numbers)
        entropy, fit = improve(actor, critic, optimizer, normalizer, d, s)
        decisions, episodes, played_seconds = decisions + len(d.x), episodes + len(numbers), played_seconds + float((lengths[numbers] + tail).sum())
        log.append({"minutes": round(clock.minutes(), 2), "episodes": episodes, "decisions": decisions, "paid_per_episode": round(paid / len(numbers), 3), "entropy": round(entropy, 3), "critic_fit": round(fit, 3)})
        if stop is not None and clock.minutes() >= next_check:
            next_check = clock.minutes() + check_every
            if stop(actor, len(log)):
                break
    clock.notes |= {"episodes": episodes, "decisions": decisions, "game_hours": round(played_seconds / 3600.0, 1)}
    return {"actor": actor.state_dict(), "critic": critic.state_dict(), "optimizer": optimizer.state_dict(), "normalizer": normalizer.state(), "memory": {"paid": memory.paid, "plays": memory.plays}}, log
