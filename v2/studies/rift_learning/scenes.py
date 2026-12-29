"""What the scenes of MC1b and MC2 share: moments of scripted games, books of scenes, and how a chooser is valued on them.

A scene is a moment of a scripted game with some circumstances set by hand. They are drawn independently of
each other, so easy and hard scenes come as they fall, and nothing says what is right. A plan is a fixed way
to use the time, such as "camps for 60 s, then the lane". The plans are the yardstick of a learner, and they
were written before it was trained.

A value is what our team gains on theirs in gold and XP from the scene on: 120 s that the chooser leads and
180 s of scripts after it.
"""

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from learner import SECONDS, Chooser, Played, Work, play

from lanesim import rift
from lanesim.rift import RiftCommand, RiftGame, RiftRecorder, RiftTag, Style
from lanesim.rift.rewards import CHAMPION, TEAM, XP_IN_GOLD

V2 = Path(__file__).resolve().parents[2]
RESULTS = Path(__file__).with_name("results")
KEPT = V2.parent / "runs" / "v2" / "rift_learning"
WINDOW = 120.0
"""Seconds that the learner decides. The scripts lead all ten afterwards."""
THEN = 180.0
NEVER = 1500
"""Seconds until a camp returns that does not return within a scene."""


BOOKS = {"validation": (24, 3, 500_000), "final": (48, 4, 800_000)}
"""Scenes in each cell, displacements of each scene, and the first seed. Base games are numbered from the same seed."""


@dataclass(frozen=True)
class Problem:
    name: str
    work: Work
    minutes: tuple[float, float]
    """The scripted games are stopped between these minutes."""
    draw: Callable[[int, int], Any]
    """A scene from a seed and the number of base games. It has the fields `base` and `shake`."""
    arrange: Callable[..., None]
    """Sets the circumstances of a scene in a game that stands at its moment: (game, setup, scene, more commands of the same tick)."""
    combination: Callable[[Any], tuple]
    """What a scene looks like in words. A fifth of the combinations never occur in training."""
    plans: Callable[[rift.RiftSetup, Sequence[Any]], dict[str, Callable[[], Chooser]]]
    sends: Callable[[Any], tuple[int, ...]] = lambda scene: ()
    """The seats that the scene sends to the objective (`learner.send`)."""
    books: dict[str, tuple[int, int, int]] = field(default_factory=lambda: BOOKS)


@dataclass(frozen=True)
class Built:
    """Scenes as games to start from, and who is sent in each, shape (scenes, 10)."""

    states: list[bytes]
    sent: np.ndarray

    def __len__(self) -> int:
        return len(self.states)


@dataclass(frozen=True)
class Cell:
    """A part of a book: scenes of one kind against one enemy. Our own team always follows the reactive style."""

    name: str
    enemy: Style
    held: bool


CELLS = (Cell("like training", Style.REACTIVE, False), Cell("other scenes", Style.QUIET, True), Cell("other scenes, other enemy", Style.AGGRESSIVE, True))
MEASURES = ("team", "own", "dragons", "deaths", "team at 120 s", "team XP")
TEAM_VALUE, OWN_VALUE, DRAGONS, DEATHS, TEAM_EARLY, TEAM_XP = range(6)
BASE_STYLES = ((Style.REACTIVE, Style.QUIET), (Style.REACTIVE, Style.REACTIVE), (Style.QUIET, Style.QUIET), (Style.FIRST, Style.REACTIVE))


def base_states(setup: rift.RiftSetup, first: int, count: int, minutes: tuple[float, float], threads: int = 8) -> list[bytes]:
    """Moments of scripted games. Game n is played with its own seed and pair of styles to its own time, and on until everybody lives."""
    def one(n: int) -> bytes:
        game = RiftGame(setup, 700_000 + first + n)
        play_to_the_moment(game, first + n, minutes)
        return game.snapshot()
    with ThreadPoolExecutor(threads) as pool:
        return list(pool.map(one, range(count)))


def play_to_the_moment(game: RiftGame | RiftRecorder, number: int, minutes: tuple[float, float]) -> None:
    rng = np.random.default_rng([2026_12_29, 42, number])
    styles = BASE_STYLES[int(rng.integers(len(BASE_STYLES)))]
    game.play(int(rng.uniform(*minutes) * 1800), styles=styles)
    while not (game.champions()[:, CHAMPION["alive"]] > 0).all():
        game.play(30, styles=styles)


def along(setup: rift.RiftSetup, lane: int, units: float) -> tuple[float, float]:
    """The place on a lane this many units before our outer tower. Behind it when negative."""
    path = np.array(setup.lane_path(0, lane))
    lengths = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
    fine = np.linspace(0.0, lengths[-1], 2000)
    points = np.stack([np.interp(fine, lengths, path[:, k]) for k in (0, 1)], axis=1)
    tower = fine[np.hypot(*(points - np.array(setup.structures(0)[lane * 3])).T).argmin()]
    return float(np.interp(tower + units, fine, points[:, 0])), float(np.interp(tower + units, fine, points[:, 1]))


def put(setup: rift.RiftSetup, rng: np.random.Generator, seat: int, spot: Sequence[float]) -> RiftCommand:
    x, y = setup.nearest_open(*(np.array(spot) + rng.uniform(-60.0, 60.0, 2)))
    return RiftCommand(RiftTag.PLACE_CHAMPION, seat // 5, seat % 5, x=x, y=y)


def extra_wave(setup: rift.RiftSetup, lane: int, count: int) -> list[RiftCommand]:
    """Extra minions of ours in front of their outer tower when positive, of theirs in front of ours when negative."""
    out = []
    for n in range(abs(count)):
        # A half turn of the map shows it from the other base, and changes the top lane for the bottom one.
        x, y = along(setup, lane if count < 0 else 2 - lane, 1100.0 + 60.0 * n)
        x, y = setup.nearest_open(x, y) if count < 0 else setup.nearest_open(-x, -y)
        out.append(RiftCommand(RiftTag.PLACE_MINION, 0 if count > 0 else 1, amount=lane * 8 + (0 if n < abs(count) // 2 else 1), x=x, y=y))
    return out


def set_camps(game: RiftGame, wanted: dict[int, int]) -> None:
    """For each camp 0 when it has to be there, otherwise the seconds until it is. A camp that has to be there and is not appears after a second, so that both teams know it."""
    now, alive = game.tick * 1000 // 30, game.camps()[:, 0] > 0
    game.step([RiftCommand(RiftTag.CLEAR_CAMP, 0, serial=c) for c, t in wanted.items() if alive[c] and t > 0])
    game.step([RiftCommand(RiftTag.SET_SPAWN_TIMES, 0, serial=c, amount=int(now + max(t, 1) * 1000)) for c, t in wanted.items() if t > 0 or not alive[c]])


def is_held(problem: Problem, scene: Any) -> bool:
    text = repr(problem.combination(scene)).encode()
    return sum(b * 31**i for i, b in enumerate(text)) % 1_000_003 % 5 == 0


def draw_book(problem: Problem, held: bool, count: int, first: int, bases: int) -> list[Any]:
    out, seed = [], first
    while len(out) < count:
        scene = problem.draw(seed, bases)
        if is_held(problem, scene) == held:
            out.append(scene)
        seed += 1
    return out


def shaken(scenes: Sequence[Any], times: int) -> list[Any]:
    """Every scene `times` times, each a little displaced, so that a value is a mean over some luck."""
    return [replace(s, shake=k) for s in scenes for k in range(times)]


def build_all(setup: rift.RiftSetup, problem: Problem, scenes: Sequence[Any], bases: Sequence[bytes]) -> Built:
    def one(scene: Any) -> bytes:
        game = RiftGame(setup, 1)
        game.restore(bases[scene.base])
        problem.arrange(game, setup, scene)
        return game.snapshot()
    sent = np.zeros((len(scenes), rift.RIFT_SEATS), dtype=bool)
    for n, scene in enumerate(scenes):
        sent[n, list(problem.sends(scene))] = True
    with ThreadPoolExecutor(8) as pool:
        return Built(list(pool.map(one, scenes)), sent)


def book_of(setup: rift.RiftSetup, problem: Problem, name: str) -> dict[str, tuple[list[Any], Built]]:
    """For each cell its scenes with their displacements, and the states."""
    count, times, first = problem.books[name]
    bases = base_states(setup, first, 48, problem.minutes)
    out = {}
    for n, cell in enumerate(CELLS):
        scenes = shaken(draw_book(problem, cell.held, count, first + 10_000 * n, len(bases)), times)
        out[cell.name] = scenes, build_all(setup, problem, scenes, bases)
    return out


def team_lead(champions: np.ndarray) -> np.ndarray:
    """Our lead in gold and XP over all five, in gold, over any leading axes."""
    worth = champions[..., CHAMPION["gold"]] + XP_IN_GOLD * champions[..., CHAMPION["xp"]]
    return worth[..., :5].sum(-1) - worth[..., 5:].sum(-1)


def xp_lead(champions: np.ndarray) -> np.ndarray:
    xp = champions[..., CHAMPION["xp"]]
    return xp[..., :5].sum(-1) - xp[..., 5:].sum(-1)


def own_worth(champions: np.ndarray, seat: int) -> np.ndarray:
    return champions[..., seat, CHAMPION["gold"]] + XP_IN_GOLD * champions[..., seat, CHAMPION["xp"]]


def dragon_lead(teams: np.ndarray) -> np.ndarray:
    return teams[..., 0, TEAM["dragons"]] - teams[..., 1, TEAM["dragons"]]


def play_on(setup: rift.RiftSetup, problem: Problem, built: Built, choose: Chooser, enemy: Style | Sequence[Style], then: float = THEN, after: tuple[Style, Style] | None = None) -> Played:
    """`enemy` is one style for all games or one for each."""
    styles = [(Style.REACTIVE, e) for e in ([enemy] if isinstance(enemy, Style) else enemy)]
    return play(setup, problem.work, built.states, [WINDOW] * len(built), choose, styles, then, threads=8, sent=built.sent, after=after)


def measure(setup: rift.RiftSetup, problem: Problem, built: Built, choose: Chooser, enemy: Style | Sequence[Style], after: tuple[Style, Style] | None = None) -> np.ndarray:
    """What changed from the scene on, shape (scenes, MEASURES). `after` are the styles that play on, when they are not those of the scene."""
    played, at, seat = play_on(setup, problem, built, choose, enemy, after=after), int(WINDOW / SECONDS), problem.work.seat
    team, own, dragons = team_lead(played.champions), own_worth(played.champions, seat), dragon_lead(played.teams)
    deaths, xp = played.champions[..., seat, CHAMPION["deaths"]], xp_lead(played.champions)
    return np.stack([team[-1] - team[0], own[-1] - own[0], dragons[-1] - dragons[0], deaths[-1] - deaths[0], team[at] - team[0], xp[-1] - xp[0]], axis=1)
