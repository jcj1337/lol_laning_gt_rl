"""The scenes of MC2: our mid laner, a wave, and a dragon that is there or comes soon (docs/v2/mc1_mc2.md section 7).

The dragon appears in 0 to 90 s. Our jungler goes for it when it is due, unless it is busy on the other side
of the map. None, one, two or four enemies go for it too, from home, from close by, or from where the dragon
is. All of them set out 25 s before it comes, and scripts fight for them. A wave is on its way to a tower. The mid may be hurt or have gold to spend. It
is not told who goes. It sees its team, and enemies where its team sees them.

So nobody contests the dragon in some scenes (MC2a), some enemies do in others (MC2b), and in some it is lost or
the wave, the way home or another lane is worth more (MC2c). `category` names them for the report. Training never sees the names.

The first draft of these scenes sent nobody. There the mid laner stood alone at the dragon and died in nine of ten
visits, with full HP and with all enemies at home. So "the wave or the dragon" was no question for it.
"""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache

import numpy as np
from crossroads import CAMP
from learner import REST, SCRIPT, SECTION, Chooser, Work, clear, farm, health, hunt, place, push
from scenes import NEVER, V2, WINDOW, Problem, along, extra_wave, put, set_camps

from lanesim import rift
from lanesim.rift import BOT, DRAGON, MID, PIT, TOP, RiftCommand, RiftGame, RiftRecorder, RiftTag
from lanesim.rift.rewards import CHAMPION

MIDDLE, OUR_JUNGLER, THEIR_FOUR = 2, 1, (6, 7, 8, 9)
"""Of theirs the jungler goes first, then the mid laner, the carry and the support."""
WORK = Work(seat=MIDDLE, half_life=180.0, hurt=0.3, others=(OUR_JUNGLER, *THEIR_FOUR), camp=DRAGON, jobs=(
    REST, *(farm(lane) for lane in (TOP, MID, BOT)), *(push(lane) for lane in (TOP, MID, BOT)), clear(CAMP["raptors"]), clear(CAMP["wolves"]), clear(DRAGON), clear(PIT), *(hunt(enemy) for enemy in range(5))))
"""16 jobs: home, three lanes to farm or push, the two camps beside the middle, both pits, five enemies to hunt."""
THEIR_SIDE = (3500.0, -2100.0)


@dataclass(frozen=True)
class Scene:
    base: int
    stands: str
    health: float
    purse: int
    wave: int
    dragon: int
    """Seconds until the dragon appears, 0 when it is there."""
    foes: int
    """How many of their four go for the dragon."""
    place: str
    """Where those stand now: at home, on the way, or at the dragon."""
    jungler: str
    """Our jungler: near the dragon or at home, from where it goes for it, or busy at our blue camp."""
    raptors: int
    shake: int = 0


SPOTS = {"behind the tower": -300.0, "before the tower": 500.0, "forward": 2400.0}


def draw(seed: int, bases: int) -> Scene:
    rng = np.random.default_rng([2026_12_29, 60, seed])
    return Scene(
        base=int(rng.integers(bases)), stands=str(rng.choice(["behind the tower", "before the tower", "forward", "home"], p=[0.3, 0.35, 0.15, 0.2])),
        health=float(rng.choice([0.35, 0.65, 0.95], p=[0.3, 0.3, 0.4])), purse=int(rng.choice([0, 700, 1400])), wave=int(rng.choice([-10, -6, 0, 6, 10])),
        dragon=int(rng.choice([0, 20, 40, 60, 90])), foes=int(rng.choice([0, 1, 2, 4], p=[0.3, 0.25, 0.25, 0.2])), place=str(rng.choice(["at home", "on the way", "at it"])), jungler=str(rng.choice(["near", "at home", "busy"], p=[0.5, 0.25, 0.25])),
        raptors=int(rng.choice([0, 40, NEVER])))


def arrange(game: RiftGame | RiftRecorder, setup: rift.RiftSetup, scene: Scene, more: Sequence[RiftCommand] = ()) -> None:
    """Sets the scene's circumstances in a game that stands at its moment. `more` happens in the same tick (belief.py)."""
    rng = np.random.default_rng([2026_12_29, 61, scene.shake])
    most, home = game.champions()[:, CHAMPION["max_hp"]], setup.fountains[0]
    out = [put(setup, rng, MIDDLE, home if scene.stands == "home" else along(setup, MID, SPOTS[scene.stands])), RiftCommand(RiftTag.SET_HP, 0, MIDDLE, amount=int(most[MIDDLE] * scene.health * 100))]
    if scene.purse:
        out.append(RiftCommand(RiftTag.GIVE_GOLD, 0, MIDDLE, amount=scene.purse * 100))
    out.append(put(setup, rng, OUR_JUNGLER, {"near": setup.camps[CAMP["red"]], "busy": setup.camps[CAMP["blue"]], "at home": home}[scene.jungler]))
    spot = {"at home": setup.fountains[1], "on the way": THEIR_SIDE, "at it": setup.camps[DRAGON]}[scene.place]
    out += [put(setup, rng, seat, spot) for seat in THEIR_FOUR[: scene.foes]]
    game.step([*out, *extra_wave(setup, MID, scene.wave), *more])
    set_camps(game, {DRAGON: scene.dragon, CAMP["raptors"]: scene.raptors})


def combination(s: Scene) -> tuple:
    return s.foes, s.dragon, int(np.sign(s.wave)), s.health < 0.5


def sends(s: Scene) -> tuple[int, ...]:
    return (() if s.jungler == "busy" else (OUR_JUNGLER,)) + THEIR_FOUR[: s.foes]


CATEGORIES = ("nobody contests", "one or two contest", "four contest", "our jungler is busy")


def category(s: Scene) -> int:
    return 3 if s.jungler == "busy" else 0 if s.foes == 0 else 1 if s.foes < 4 else 2


@cache
def dragon_price() -> float:
    """What a dragon's lasting bonus is worth in gold, measured by winning (rift_rewards/dragon_price.py)."""
    return float(json.loads((V2 / "studies" / "rift_rewards" / "results" / "dragon_price.json").read_text(encoding="utf-8"))["gold_per_dragon"])


def plans(setup: rift.RiftSetup, scenes: Sequence[Scene]) -> dict[str, Callable[[], Chooser]]:
    count, dragon, home = len(scenes), clear(DRAGON), np.array(setup.fountains[0])

    def follow(*parts: tuple[int, float]) -> Callable[[], Chooser]:
        """One job after the other, each until its second."""
        return lambda: lambda obs, left, look: np.full(count, next(job for job, until in parts if WINDOW - left[0] < until))

    def home_then(job: int) -> Callable[[], Chooser]:
        def make() -> Chooser:
            been = np.zeros(count, dtype=bool)

            def choose(obs: np.ndarray, left: np.ndarray, look: int) -> np.ndarray:
                nonlocal been
                been |= (np.hypot(*(place(obs) - home).T) < 1200.0) & (look > 0)
                return np.where(been, job, REST)
            return choose
        return make

    def dragon_then_farm(first: int, until: float) -> Callable[[], Chooser]:
        """The dragon from a second on, and back to the wave when it is gone."""
        def choose(obs: np.ndarray, left: np.ndarray, look: int) -> np.ndarray:
            clock = WINDOW - left[0]
            return np.where(clock < until, first, np.where(is_open(obs), dragon, farm(MID)))
        return lambda: choose

    return {
        "script": follow((SCRIPT, 999.0)), "farm": follow((farm(MID), 999.0)), "push": follow((push(MID), 999.0)),
        "dragon at once": dragon_then_farm(dragon, 0.0), "farm 20 s, dragon": dragon_then_farm(farm(MID), 20.0), "farm 45 s, dragon": dragon_then_farm(farm(MID), 45.0),
        "push 20 s, dragon": dragon_then_farm(push(MID), 20.0), "push 45 s, dragon": dragon_then_farm(push(MID), 45.0),
        "home, dragon": home_then(dragon), "home, farm": home_then(farm(MID)), "raptors, farm": follow((clear(CAMP["raptors"]), 30.0), (farm(MID), 999.0)),
        "push the bottom": follow((push(BOT), 999.0)), "push the top": follow((push(TOP), 999.0)), "the pit, farm": follow((clear(PIT), 50.0), (farm(MID), 999.0))}


def is_open(obs: np.ndarray) -> np.ndarray:
    """Whether the seat's team believes that the dragon is there or comes within 95 s."""
    row = obs[:, SECTION["camps"] + 5 * DRAGON : SECTION["camps"] + 5 * DRAGON + 5]
    return (row[:, 2] > 0) | ((row[:, 3] > 0) & (row[:, 4] * 60.0 < 95.0))


def simple_rules(setup: rift.RiftSetup) -> dict[str, Chooser]:
    """Rules that a player could follow, on what the learner sees. "Always the dragon" and "always farm" are plans already."""
    pit = np.array(setup.camps[DRAGON])

    def until_it_comes(obs: np.ndarray) -> np.ndarray:
        row = obs[:, SECTION["camps"] + 5 * DRAGON : SECTION["camps"] + 5 * DRAGON + 5]
        return np.where(row[:, 2] > 0, 0.0, row[:, 4] * 60.0)

    def in_time(obs: np.ndarray, left: np.ndarray, look: int) -> np.ndarray:
        """It leaves the wave when the way takes as long as the dragon needs to appear."""
        way = np.hypot(*(place(obs) - pit).T) * 1.25 / 360.0
        return np.where(is_open(obs) & (until_it_comes(obs) <= way + 5.0), clear(DRAGON), farm(MID))

    def healthy_and_in_time(obs: np.ndarray, left: np.ndarray, look: int) -> np.ndarray:
        return np.where((health(obs) < 0.4) & (until_it_comes(obs) > 25.0), REST, np.where(health(obs) < 0.4, farm(MID), in_time(obs, left, look)))

    def near_the_pit(obs: np.ndarray, rows: slice, within: float) -> np.ndarray:
        """How many of these champions the team knows within so many units of the dragon, from the last 15 s."""
        seen = obs[:, SECTION["champions"] : SECTION["champions"] + 130].reshape(-1, 10, 13)[:, rows]
        there = place(obs)[:, None] + seen[:, :, 5:7] * 7000.0
        return ((seen[:, :, 4] > 0) & (seen[:, :, 7] < 0.25) & (np.hypot(*(there - pit).transpose(2, 0, 1)) < within)).sum(1)

    def with_the_numbers(obs: np.ndarray, left: np.ndarray, look: int) -> np.ndarray:
        """It goes in time when it is healthy, our jungler is on that side, and at most two enemies are known to be there."""
        joins = (near_the_pit(obs, slice(1, 2), 4500.0) > 0) & (near_the_pit(obs, slice(5, 10), 3500.0) <= 2)
        return np.where(joins | (health(obs) < 0.4), healthy_and_in_time(obs, left, look), farm(MID))

    return {"the dragon when it is time": in_time, "the same, home when hurt": healthy_and_in_time, "the same, with the numbers": with_the_numbers}


BOOKS = {"validation": (36, 2, 500_000), "final": (96, 2, 800_000), "more": (96, 2, 2_100_000)}
"""More scenes and fewer displacements than MC1b has. In the first values nearly all of the noise came from scenes that differ and little from luck within a scene."""
PROBLEM = Problem("objective", WORK, (7.0, 14.0), draw, arrange, combination, plans, sends, BOOKS)
