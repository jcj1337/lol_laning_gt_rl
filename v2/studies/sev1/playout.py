"""Plays one moment of a full-map game on in many ways, and keeps what came of it (docs/v2/sev1.md section 2).

This is the reusable part of SEV1. A study describes a `Scenario`: how a scene is arranged, which plans compete, and
what the scene orders everybody else to do. This module draws scenes, gives every branch a future and plays it.

  Scene     a moment of a scripted game (moments.py) with circumstances drawn by chance, each independently of the others
  Plan      for some seats a list of steps. A step is a job, or a rule that names a job each second, and says when it is over
  Future    the seed of all that is left to chance. Every plan of a scene is played in the same futures, so plans are
            compared in pairs. No future is ever the one of the game that the scene was taken from (decision D-176)
  Purpose   futures come from separate streams: one to choose a plan by and one to judge the choice. A chooser never
            reads a value from the second stream

A scripted hand carries the jobs out (rift_bots.cpp). When the steps of a seat are over, or when it dies, its team's script
leads it, the same for every plan. So a plan's value always belongs to the scripts that play on.
"""

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from lanesim import rift
from lanesim.rift import RiftCommand, RiftGame, RiftTag, Style, Task
from lanesim.rift.rewards import CHAMPION, TEAM

V2 = Path(__file__).resolve().parents[2]
KEPT = V2.parent / "runs" / "v2" / "sev1"
RESULTS = Path(__file__).with_name("results")

Place = tuple[float, float]
Job = tuple[Task, int, float, float]
TICKS = 30
"""In a second of the game."""
THREADS = 8
BOTH_REACT = (Style.REACTIVE, Style.REACTIVE)
"""The script that plays on in both teams: it answers at objectives, defends its jungle and joins fights near by."""

CHOOSE, JUDGE = 0, 1
"""The two streams of futures."""

# What is kept of every champion and team at each mark. Sums only grow, so a difference says what happened between.
OF_CHAMPION = ("alive", "level", "x", "y", "hp", "max_hp", "xp", "gold", "gold_minions", "gold_monsters", "gold_kills", "gold_assists", "gold_structures", "creep_score", "monsters", "kills", "deaths")
OF_TEAM = ("kills", "towers_taken", "plates_lost", "outer_hp", "inner_hp", "dragons", "grubs", "heralds", "minions", "wards_standing", "won")
C = {name: n for n, name in enumerate(OF_CHAMPION)}
T = {name: n for n, name in enumerate(OF_TEAM)}
_CHAMPION_COLUMNS = [CHAMPION[name] for name in OF_CHAMPION]
_TEAM_COLUMNS = [TEAM[name] for name in OF_TEAM]


def farm(lane: int) -> Job:
    return (Task.FARM, lane, 0.0, 0.0)


def push(lane: int) -> Job:
    return (Task.PUSH, lane, 0.0, 0.0)


def hunt(enemy: int) -> Job:
    """`enemy` counts from 0 to 4 in the other team."""
    return (Task.HUNT, enemy, 0.0, 0.0)


def guard(place: Place) -> Job:
    return (Task.GUARD, 0, float(place[0]), float(place[1]))


def clear(camp: int) -> Job:
    return (Task.CLEAR, camp, 0.0, 0.0)


HOME: Job = (Task.REST, 0, 0.0, 0.0)


class Now:
    """The game at one second of a branch, for those who give the orders. Seats 0 to 4 are ours, 5 to 9 theirs."""

    def __init__(self, game: RiftGame, second: int) -> None:
        self.game, self.second, self.setup = game, second, game.setup
        self.rows = game.champions()
        self.places = [(row[0], row[1]) for row in self.rows[:, [CHAMPION["x"], CHAMPION["y"]]].tolist()]
        self.alive = (self.rows[:, CHAMPION["alive"]] > 0).tolist()

    @cached_property
    def camps(self) -> np.ndarray:
        """(16, 3): monsters alive, their HP, seconds until the camp appears."""
        return self.game.camps()

    @cached_property
    def minions(self) -> np.ndarray:
        return self.game.minions()

    def health(self, seat: int) -> float:
        return float(self.rows[seat, CHAMPION["hp"]] / self.rows[seat, CHAMPION["max_hp"]])

    def mana(self, seat: int) -> float:
        return float(self.rows[seat, CHAMPION["mana"]] / self.rows[seat, CHAMPION["max_mana"]])

    def apart(self, seat: int, place: Place) -> float:
        x, y = self.places[seat]
        return float(((x - place[0]) ** 2 + (y - place[1]) ** 2) ** 0.5)

    def near(self, team: int, place: Place, within: float) -> list[int]:
        return [seat for seat in range(5 * team, 5 * team + 5) if self.alive[seat] and self.apart(seat, place) <= within]

    def seen(self, seat: int) -> bool:
        """Whether a champion or a minion of the other team is close enough to see it. Walls, brush, towers and wards are left out, so it errs to both sides a little."""
        other = 1 - seat // 5
        if not self.alive[seat]:
            return False
        if self.near(other, self.places[seat], SIGHT):
            return True
        x, y = self.places[seat]
        eyes = self.minions[self.minions[:, 0] == other]
        return bool(((eyes[:, 3] - x) ** 2 + (eyes[:, 4] - y) ** 2 <= SIGHT_OF_A_MINION**2).any())

    def force(self, seats: Sequence[int]) -> float:
        """How strong a group is: HP times what it can deal, and a group counts by its size as well, as in `odds_near` of the scripts. What one deals is put together from level and items (`assumed`)."""
        rows = self.rows[list(seats)]
        each = rows[:, CHAMPION["hp"]] * (1.0 + 0.08 * rows[:, CHAMPION["level"]] + rows[:, CHAMPION["gold_spent"]] / 3000.0)
        return float(each.sum()) * max(len(seats), 1)


SIGHT, SIGHT_OF_A_MINION = 1350.0, 1200.0
"""The radii of `[vision]` in rules.toml."""

Act = Callable[[Now, int], "Job | None"]
Until = Callable[[Now, int], bool]


@dataclass(frozen=True)
class Step:
    """One part of what a seat is told. `act` is a job, a rule that names one, or None for the script's own choice."""

    act: "Job | Act | None"
    seconds: float = 1e9
    """The longest it takes."""
    until: Until | None = None
    ward: Place | None = None
    """Where the champion puts a ward when the step is over, if it has one and the place is in reach."""


Orders = dict[int, list[Step]]


@dataclass(frozen=True)
class Circumstance:
    """One thing that differs between scenes. `known` says who can know it when the decision is made."""

    name: str
    levels: tuple[Any, ...]
    known: str = "player"
    """player: the player sees it or was told by the own team. state: it is a fact of the game that the player cannot see.
    orders: it is what enemies will do, which no information about the present state gives."""
    neutral: Any = None
    """The level of a scene in which nothing favours anybody."""
    chances: tuple[float, ...] | None = None


@dataclass(frozen=True)
class Scene:
    number: int
    moment: int
    facts: Mapping[str, Any]

    def __getitem__(self, name: str) -> Any:
        return self.facts[name]


@dataclass(frozen=True)
class Scenario:
    name: str
    code: int
    """Keeps the random numbers of two scenarios apart."""
    seat: int
    """Who decides."""
    minutes: tuple[float, float]
    """The scripted games are stopped between these."""
    circumstances: tuple[Circumstance, ...]
    arrange: Callable[[rift.RiftSetup, RiftGame, Scene, np.random.Generator], None]
    others: Callable[[rift.RiftSetup, Scene, str], Orders]
    """What the scene makes the other seats do. It gets the plan's name, because a plan of the whole team can say something else."""
    plans: Mapping[str, Callable[[rift.RiftSetup, Scene], Orders]]
    site: Callable[[rift.RiftSetup, Scene], Place]
    """Where it happens. Who is near it is counted every second."""
    key: Callable[[Scene], int] = lambda scene: 30
    """The second at which sight is looked at."""
    fits: Callable[[Now], bool] = lambda now: True
    """Whether a moment of a scripted game can carry the scene at all."""
    reference: str = ""
    """The plan that leads are measured against. The first plan when empty."""

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self.plans)

    @property
    def base(self) -> str:
        return self.reference or self.names[0]

    def circumstance(self, name: str) -> Circumstance:
        return next(c for c in self.circumstances if c.name == name)


def draw_scene(scenario: Scenario, number: int, moments: int, fixed: Mapping[str, Any] | None = None) -> Scene:
    """Every circumstance falls by itself. `fixed` sets some of them, and the others stay what they would have been."""
    rng = np.random.default_rng([2026_12_30, 1, scenario.code, number])
    facts = {c.name: c.levels[int(rng.choice(len(c.levels), p=c.chances))] for c in scenario.circumstances}
    moment = int(rng.integers(moments))
    unknown = set(fixed or {}) - set(facts)
    if unknown:
        raise KeyError(f"{scenario.name} has no circumstance {sorted(unknown)}")
    return Scene(number, moment, facts | dict(fixed or {}))


def neutral(scenario: Scenario) -> dict[str, Any]:
    return {c.name: c.neutral for c in scenario.circumstances if c.neutral is not None}


# ------------------------------------------------------------------------------------------------ one branch


TIRED, WORN_OUT = 0.32, 0.15
"""Shares of HP at which the script goes home: always, and beside a dragon that somebody fights (`needs_rest` in rift_bots.cpp)."""


class Leader:
    """Carries out the steps of all seats that have some.

    An order replaces the script's plan, and with it the script's rule to go home when hurt. Without that rule a
    champion farms on with a tenth of its HP, and long plans look worse than they are. So the rule holds here too.
    """

    def __init__(self, orders: Orders) -> None:
        self.left = {seat: list(steps) for seat, steps in orders.items() if steps}
        self.resting: set[int] = set()
        self.dragon_whole = 0.0
        self.began = dict.fromkeys(self.left, 0)
        self.wards: list[tuple[int, Place]] = []

    def jobs(self, now: Now) -> list[Job | None]:
        out: list[Job | None] = [None] * rift.RIFT_SEATS
        self.dragon_whole = max(self.dragon_whole, float(now.camps[rift.DRAGON, 1]))
        for seat, steps in self.left.items():
            if not now.alive[seat]:
                steps.clear()  # whoever dies has no plan any more
            while steps:
                step = steps[0]
                over = now.second - self.began[seat] >= step.seconds or (step.until is not None and step.until(now, seat))
                if not over:
                    out[seat] = HOME if self.rests(now, seat) else step.act(now, seat) if callable(step.act) else step.act
                    break
                if step.ward is not None:
                    self.wards.append((seat, step.ward))
                steps.pop(0)
                self.began[seat] = now.second
        return out

    def rests(self, now: Now, seat: int) -> bool:
        health = now.health(seat)
        if seat in self.resting:
            if health > 0.9:
                self.resting.discard(seat)
        elif health < WORN_OUT or (health < TIRED and not self.at_a_dragon_fight(now, seat)):
            self.resting.add(seat)
        return seat in self.resting

    def at_a_dragon_fight(self, now: Now, seat: int) -> bool:
        alive, hp, _ = now.camps[rift.DRAGON]
        return bool(alive and hp < self.dragon_whole and now.apart(seat, now.setup.camps[rift.DRAGON]) < 1200.0)

    def finished(self) -> bool:
        return not any(self.left.values())


MARKS = (0, 30, 60, 90, 120, 180, 300)
WATCHED = 180
"""Seconds in which it is counted who is near the site."""
NEAR = 1500.0


@dataclass
class Branch:
    champions: np.ndarray  # (marks, 10, OF_CHAMPION)
    teams: np.ndarray  # (marks, 2, OF_TEAM)
    near: np.ndarray  # (WATCHED + 1, 2), living champions near the site
    way: np.ndarray  # (WATCHED + 1, 10), distance from the site, infinite while dead
    warded: int
    state: bytes = b""
    """The game at the scenario's key second."""
    minutes: float = 0.0
    won: float = 0.5
    """1 when we won, 0 when they did, 0.5 while nobody has."""


def lay_wards(game: RiftGame, wards: list[tuple[int, Place]]) -> int:
    """Puts each ward down. A champion without a charge or too far away puts none, and that is counted."""
    laid = 0
    for seat, place in wards:
        try:
            game.step([RiftCommand(RiftTag.PLACE_WARD, seat // 5, seat % 5, x=place[0], y=place[1])])
            laid += 1
        except ValueError:
            pass
    wards.clear()
    return laid


def play_branch(setup: rift.RiftSetup, state: bytes, orders: Orders, site: Place, key: int, styles: tuple[Style, Style] = BOTH_REACT, marks: Sequence[int] = MARKS, whole: bool = False) -> Branch:
    """One plan in one future. With `whole` the game is played to its end after the last mark, for 75 minutes at most."""
    game = RiftGame(setup, 1)
    game.restore(state)
    leader, last = Leader(orders), marks[-1]
    champions, teams, near, way, at_key, warded, second = [], [], [], [], b"", 0, 0
    while True:
        now = Now(game, second)
        if second in marks:
            champions.append(now.rows[:, _CHAMPION_COLUMNS])
            teams.append(game.teams()[:, _TEAM_COLUMNS])
        if second == key:
            at_key = game.snapshot()
        if second <= WATCHED:
            apart = np.array([now.apart(s, site) if now.alive[s] else np.inf for s in range(10)])
            way.append(apart)
            near.append(((apart[:5] <= NEAR).sum(), (apart[5:] <= NEAR).sum()))
        if second >= last or game.winner is not None:
            at_key = at_key or game.snapshot()  # over before the key second
            break
        jobs = leader.jobs(now)
        warded += lay_wards(game, leader.wards)
        # With nobody left to lead and nothing left to count, the scripts play to the next mark in one go.
        step = 1 if second < WATCHED or not leader.finished() else min(m for m in marks if m > second) - second
        # Nobody waits at the dragon for a teammate that has other orders. The hand would, unless told not to.
        game.play(step * TICKS, jobs if step == 1 else [None] * 10, styles=styles, gather=False)
        second += step
    while whole and game.winner is None and game.tick < 75 * 60 * TICKS:
        game.play(60 * TICKS, styles=styles)
    if game.failure != 0:
        raise RuntimeError(f"the engine failed a game: {game.failure}")
    # A game that ended early keeps its last record.
    champions += [champions[-1]] * (len(marks) - len(champions))
    teams += [teams[-1]] * (len(marks) - len(teams))
    way += [way[-1]] * (WATCHED + 1 - len(way))
    near += [near[-1]] * (WATCHED + 1 - len(near))
    won = 0.5 if game.winner not in (0, 1) else float(game.winner == 0)
    return Branch(np.array(champions, dtype=np.float32), np.array(teams, dtype=np.float32), np.array(near, dtype=np.uint8), np.array(way, dtype=np.float32), warded, at_key, game.tick / TICKS / 60.0, won)


# ------------------------------------------------------------------------------------------------ many branches


@dataclass(frozen=True)
class Book:
    """Everything that a run played. The axes are scenes, plans, futures."""

    scenario: str
    plans: tuple[str, ...]
    scenes: list[Scene]
    champions: np.ndarray  # (S, P, F, marks, 10, OF_CHAMPION)
    teams: np.ndarray  # (S, P, F, marks, 2, OF_TEAM)
    near: np.ndarray  # (S, P, F, WATCHED + 1, 2)
    way: np.ndarray  # (S, P, F, WATCHED + 1, 10)
    sight: np.ndarray  # (S, P, F, 2), living enemies that each team sees at the key second
    extra: np.ndarray  # (S, P, F, 3): wards laid by steps, minutes at the end, won
    observed: np.ndarray  # (S, OBSERVED), what the seat's team knows of the enemies at the decision
    marks: tuple[int, ...] = MARKS

    def at(self, second: int) -> int:
        return self.marks.index(second)


SCENE_SEED, FUTURE_SEED = 2, 3


def scene_state(setup: rift.RiftSetup, scenario: Scenario, scene: Scene, bank: Sequence[bytes]) -> bytes:
    """The game at the moment of the decision, still with the seed of the scripted game. `future` replaces that."""
    game = RiftGame(setup, 1)
    game.restore(bank[scene.moment])
    scenario.arrange(setup, game, scene, np.random.default_rng([2026_12_30, SCENE_SEED, scenario.code, scene.number]))
    return game.snapshot()


def future(state: bytes, at: int, scenario: Scenario, scene: Scene, stream: int, n: int) -> bytes:
    """The scene with the n-th future of a stream. The plan is not an argument, so all plans share it."""
    from belief import with_new_dice

    return with_new_dice(state, at, np.random.default_rng([2026_12_30, FUTURE_SEED, scenario.code, scene.number, stream, n]))


def orders_of(setup: rift.RiftSetup, scenario: Scenario, scene: Scene, plan: str) -> Orders:
    return scenario.others(setup, scene, plan) | scenario.plans[plan](setup, scene)


OBSERVED = 15
RECENT, CLOSE_BY = 0.5, 4500.0
"""Minutes since a sighting, and a distance from the site that takes about 13 s to walk."""


def observe(setup: rift.RiftSetup, scenario: Scenario, scenes: Sequence[Scene], states: Sequence[bytes]) -> np.ndarray:
    """What the seat's observation says of the enemies: for each whether it is in sight, whether it was seen in the last 30 s
    close to the site, and whether far from it. What the team believes of their camps is left out, because the commands that
    set a scene's camps tell it the truth."""
    env = rift.RiftVecEnv(setup, len(states), decision_interval=30, threads=THREADS, starts=list(states), lengths=[60] * len(states))
    env.reset()
    obs = env.obs[:, scenario.seat]
    rows = obs[:, CHAMPIONS_AT : CHAMPIONS_AT + 130].reshape(-1, 10, 13)[:, 5:]
    out = np.zeros((len(states), OBSERVED), dtype=np.float32)
    game = RiftGame(setup, 1)
    for k, state in enumerate(states):
        game.restore(state)
        me, site = game.champions()[scenario.seat, [CHAMPION["x"], CHAMPION["y"]]], scenario.site(setup, scenes[k])
        apart = np.hypot(*(me + rows[k, :, 5:7] * 7000.0 - np.array(site)).T)
        recent = (rows[k, :, 4] > 0) & (rows[k, :, 7] < RECENT)
        out[k] = np.concatenate([rows[k, :, 3] > 0, recent & (apart < CLOSE_BY), recent & (apart >= CLOSE_BY)])
    return out


def sight(setup: rift.RiftSetup, states: Sequence[bytes]) -> np.ndarray:
    """How many living enemies each team sees in each game, from the observations that the engine gives."""
    env = rift.RiftVecEnv(setup, len(states), decision_interval=30, threads=THREADS, starts=list(states), lengths=[60] * len(states))
    env.reset()
    rows = env.obs[:, [2, 7], CHAMPIONS_AT : CHAMPIONS_AT + 130].reshape(len(states), 2, 10, 13)[:, :, 5:]
    return (rows[:, :, :, 3] > 0).sum(2)


CHAMPIONS_AT = next(at for name, at, _, _ in rift.RIFT_SECTIONS if name == "champions")


def play_book(setup: rift.RiftSetup, scenario: Scenario, scenes: Sequence[Scene], bank: Sequence[bytes], futures: Sequence[int] = (0,), stream: int = JUDGE, plans: Sequence[str] | None = None,
              styles: tuple[Style, Style] = BOTH_REACT, marks: Sequence[int] = MARKS, whole: bool = False, over: Callable[[], bool] = lambda: False, chunk: int = 64) -> Book:
    """Every plan of every scene in every future. It stops after a chunk of scenes when `over` says so, and the book is shorter then."""
    from belief import dice_at

    names, where = tuple(plans or scenario.names), dice_at(setup)
    parts: list[list[np.ndarray]] = []
    done: list[Scene] = []
    observed: list[np.ndarray] = []
    with ThreadPoolExecutor(THREADS) as pool:
        for first in range(0, len(scenes), chunk):
            some = list(scenes[first : first + chunk])
            states = list(pool.map(lambda s: scene_state(setup, scenario, s, bank), some))
            jobs = [(k, name, n) for k in range(len(some)) for name in names for n in futures]

            def one(job: tuple[int, str, int], some: list[Scene] = some, states: list[bytes] = states) -> Branch:
                k, name, n = job
                return play_branch(setup, future(states[k], where, scenario, some[k], stream, n), orders_of(setup, scenario, some[k], name), scenario.site(setup, some[k]), scenario.key(some[k]), styles, marks, whole)

            played = list(pool.map(one, jobs))
            shape = (len(some), len(names), len(futures))
            seen = sight(setup, [b.state for b in played])
            parts.append([a.reshape(*shape, *a.shape[1:]) for a in (np.stack([b.champions for b in played]), np.stack([b.teams for b in played]), np.stack([b.near for b in played]), np.stack([b.way for b in played]),
                                                                    seen.astype(np.uint8), np.array([(b.warded, b.minutes, b.won) for b in played], dtype=np.float32))])
            observed.append(observe(setup, scenario, some, states))
            done += some
            if over():
                break
    return Book(scenario.name, names, done, *(np.concatenate(p) for p in zip(*parts, strict=True)), observed=np.concatenate(observed), marks=tuple(marks))


def save(book: Book, file: Path, ruleset: str) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    facts = {f"fact_{name}": np.array([s[name] for s in book.scenes]) for name in book.scenes[0].facts}
    np.savez_compressed(file, scenario=book.scenario, plans=np.array(book.plans), number=[s.number for s in book.scenes], moment=[s.moment for s in book.scenes], champions=book.champions, teams=book.teams,
                        near=book.near, way=book.way.astype(np.float16), sight=book.sight, extra=book.extra, observed=book.observed, marks=book.marks, ruleset=ruleset, **facts)


def load(file: Path, ruleset: str | None = None) -> Book:
    with np.load(file) as raw:
        if ruleset is not None and str(raw["ruleset"]) != ruleset:
            raise SystemExit(f"{file.name} was played under other rules")
        facts = {k.removeprefix("fact_"): raw[k].tolist() for k in raw.files if k.startswith("fact_")}
        scenes = [Scene(int(n), int(m), {name: values[i] for name, values in facts.items()}) for i, (n, m) in enumerate(zip(raw["number"], raw["moment"], strict=True))]
        return Book(str(raw["scenario"]), tuple(str(p) for p in raw["plans"]), scenes, raw["champions"], raw["teams"], raw["near"], raw["way"].astype(np.float32), raw["sight"], raw["extra"], raw["observed"], tuple(int(m) for m in raw["marks"]))


def join(a: Book, b: Book) -> Book:
    """Two books of the same scenario with different scenes."""
    if (a.scenario, a.plans, a.marks) != (b.scenario, b.plans, b.marks) or {s.number for s in a.scenes} & {s.number for s in b.scenes}:
        raise ValueError("the books do not belong together, or share scenes")
    return replace(a, scenes=a.scenes + b.scenes, **{k: np.concatenate([getattr(a, k), getattr(b, k)]) for k in ("champions", "teams", "near", "way", "sight", "extra", "observed")})


@dataclass
class Bench:
    """What every program needs: the rules and the moments."""

    setup: rift.RiftSetup
    bank: list[bytes] = field(default_factory=list)
    game: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    """The scripted game that each moment comes from. Scenes from one game are not independent."""

    @property
    def ruleset(self) -> str:
        return self.setup.hash.hex()
