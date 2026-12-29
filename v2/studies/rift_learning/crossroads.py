"""The scenes of MC1b and MC2: our mid laner has to choose, and nine scripts play on (docs/v2/mc1_mc2.md).

A scene is a moment of a scripted game with some circumstances set by hand: where our mid stands and how
healthy it is, which minions come, which camps are there and when others return, where our jungler works,
and in MC2 when the dragon appears and who is near it. Nothing says what is right. `draw_scene` draws the
circumstances independently of each other, so scenes in which a choice is easy and scenes in which it is
not come as they fall.

A plan is a fixed way to use the time, such as "raptors, then farm". The plans of `plans_of` are the
yardstick: a learner is measured against the best of them, and they were written before it was trained.
"""

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from learner import REST, Chooser, Played, Work, camp_rows, clear, farm, hunt, place, play, push

from lanesim import rift
from lanesim.rift import BOT, CAMP_NAMES, DRAGON, MID, PIT, TOP, RiftCommand, RiftGame, RiftTag, Style
from lanesim.rift.rewards import CHAMPION, TEAM, XP_IN_GOLD

V2 = Path(__file__).resolve().parents[2]
RESULTS = Path(__file__).with_name("results")
KEPT = V2.parent / "runs" / "v2" / "rift_learning"
OUR_MID, OUR_JUNGLE = 2, 1
THEIR_JUNGLE, THEIR_MID, THEIR_CARRY, THEIR_SUPPORT = 6, 7, 8, 9
CAMP = {name.removeprefix("blue_side_"): n for n, name in enumerate(CAMP_NAMES)}
OWN = tuple(range(6))
SCUTTLERS = (12, 13)
THEIRS = (CAMP["red_side_raptors"], CAMP["red_side_wolves"], CAMP["red_side_red"])
WORK = Work(seat=OUR_MID, half_life=180.0, jobs=(
    REST, farm(MID), push(MID), farm(BOT), push(BOT), farm(TOP), push(TOP),
    *(clear(c) for c in (*OWN, *SCUTTLERS, *THEIRS)), clear(DRAGON), clear(PIT), hunt(1), hunt(2), hunt(3)))
"""One list for all scenes: home, three lanes to farm or push, eleven camps, both pits, and three enemies to hunt."""
WINDOW = 120
"""Seconds that the learner decides. The scripts lead all ten afterwards."""
NEVER = 1500
TRAINED_ENEMIES = (Style.QUIET, Style.REACTIVE)
HELD_ENEMIES = (Style.AGGRESSIVE, Style.FIRST)


@dataclass(frozen=True)
class Scene:
    kind: str
    base: int
    minute: float
    stands: str
    """Where our mid is: at our tower, in the middle, forward, or at home."""
    health: float
    purse: int
    wave: int
    """Extra minions in the middle lane: ours when positive, on their half. Theirs when negative, on ours."""
    camps: tuple[int, ...]
    """For the 14 camps: 0 is there, otherwise the seconds until it is."""
    jungler: str
    """Our jungler: beside the raptors, far away, or where it was."""
    dragon: int
    """Seconds until the dragon appears, 0 when it is there."""
    enemies: str
    """Where their jungler, mid, carry and support are: as they were, on the way to the dragon, or at it."""
    shake: int = 0
    """Another small displacement of the same scene."""


SPOTS = {"tower": 0.36, "middle": 0.47, "forward": 0.56}


def along(setup: rift.RiftSetup, lane: int, share: float) -> tuple[float, float]:
    """The place at this share of the way from our end of a lane to theirs."""
    path = np.array(setup.lane_path(0, lane))
    lengths = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
    return float(np.interp(share * lengths[-1], lengths, path[:, 0])), float(np.interp(share * lengths[-1], lengths, path[:, 1]))


def draw_scene(kind: str, seed: int, bases: int) -> Scene:
    """`kind` is "crossroads" for MC1b, without an objective in reach, or "objective" for MC2."""
    rng = np.random.default_rng([2026_12_29, 40 if kind == "crossroads" else 41, seed])
    luck, times = rng.random(14), rng.integers(1, 7, 14) * 10
    there = np.where(np.arange(14) < 6, 0.5, 0.4)
    camps = np.where(luck < there, 0, np.where(luck < there + 0.3, times, NEVER))
    objective = kind == "objective"
    return Scene(
        kind=kind, base=int(rng.integers(bases)), minute=0.0,
        stands=str(rng.choice(["tower", "middle", "forward", "home"], p=[0.35, 0.35, 0.15, 0.15])), health=float(rng.choice([0.35, 0.6, 0.95], p=[0.3, 0.3, 0.4])),
        purse=int(rng.choice([0, 600, 1300])), wave=int(rng.choice([0, 6, 10, -6, -10], p=[0.3, 0.15, 0.15, 0.2, 0.2])), camps=tuple(int(c) for c in camps),
        jungler=str(rng.choice(["raptors", "far", "as it was"])), dragon=int(rng.choice([0, 20, 40, 60, 90])) if objective else NEVER,
        enemies=str(rng.choice(["as they were", "on the way", "at it"], p=[0.6, 0.2, 0.2])) if objective else "as they were")


BASE_STYLES = ((Style.REACTIVE, Style.QUIET), (Style.REACTIVE, Style.REACTIVE), (Style.QUIET, Style.QUIET), (Style.FIRST, Style.REACTIVE))


def base_states(setup: rift.RiftSetup, first: int, count: int, minutes: tuple[float, float], threads: int = 8) -> list[bytes]:
    """Moments of scripted games. Game n is played with its own seed and pair of styles to its own time, and on until everybody lives."""
    def one(n: int) -> bytes:
        rng = np.random.default_rng([2026_12_29, 42, first + n])
        game, styles = RiftGame(setup, 700_000 + first + n), BASE_STYLES[int(rng.integers(len(BASE_STYLES)))]
        game.play(int(rng.uniform(*minutes) * 1800), styles=styles)
        while not (game.champions()[:, CHAMPION["alive"]] > 0).all():
            game.play(30, styles=styles)
        return game.snapshot()
    with ThreadPoolExecutor(threads) as pool:
        return list(pool.map(one, range(count)))


OUR_SIDE_OF_THE_DRAGON, THEIR_SIDE_OF_THE_DRAGON = (1500.0, -3400.0), (3500.0, -2100.0)


def build(setup: rift.RiftSetup, scene: Scene, base: bytes) -> bytes:
    game = RiftGame(setup, 1)
    game.restore(base)
    rng = np.random.default_rng([2026_12_29, 43, scene.shake])
    champions = game.champions()

    def put(seat: int, spot: tuple[float, float]) -> RiftCommand:
        x, y = setup.nearest_open(*(np.array(spot) + rng.uniform(-60.0, 60.0, 2)))
        return RiftCommand(RiftTag.PLACE_CHAMPION, seat // 5, seat % 5, x=x, y=y)

    home = setup.fountains[0]
    out = [put(OUR_MID, home if scene.stands == "home" else along(setup, MID, SPOTS[scene.stands]))]
    out.append(RiftCommand(RiftTag.SET_HP, 0, OUR_MID, amount=int(champions[OUR_MID, CHAMPION["max_hp"]] * scene.health * 100)))
    if scene.purse:
        out.append(RiftCommand(RiftTag.GIVE_GOLD, 0, OUR_MID, amount=scene.purse * 100))
    if scene.jungler != "as it was":
        out.append(put(OUR_JUNGLE, setup.camps[CAMP["raptors" if scene.jungler == "raptors" else "gromp"]]))
    if scene.enemies != "as they were":
        out += [put(seat, THEIR_SIDE_OF_THE_DRAGON if scene.enemies == "on the way" else setup.camps[DRAGON]) for seat in (THEIR_JUNGLE, THEIR_MID, THEIR_CARRY, THEIR_SUPPORT)]
    if scene.wave:
        team, share, back = (0, 0.58, -0.004) if scene.wave > 0 else (1, 0.40, 0.004)
        count = abs(scene.wave)
        spots = [setup.nearest_open(*along(setup, MID, share + back * n)) for n in range(count)]
        out += [RiftCommand(RiftTag.PLACE_MINION, team, amount=MID * 8 + (0 if n < count // 2 else 1), x=x, y=y) for n, (x, y) in enumerate(spots)]
    game.step(out)
    now = game.tick * 1000 // 30
    alive = game.camps()[:, 0] > 0
    wanted = {c: t for c, t in enumerate(scene.camps)} | {DRAGON: scene.dragon}
    # A camp that has to be there and is not appears after a second, so that both teams know it.
    game.step([RiftCommand(RiftTag.CLEAR_CAMP, 0, serial=c) for c, t in wanted.items() if alive[c] and t > 0])
    game.step([RiftCommand(RiftTag.SET_SPAWN_TIMES, 0, serial=c, amount=int(now + max(t, 1) * 1000)) for c, t in wanted.items() if t > 0 or not alive[c]])
    return game.snapshot()


def team_lead(champions: np.ndarray) -> np.ndarray:
    """Our lead in gold and XP over all five, in gold, over any leading axes."""
    worth = champions[..., CHAMPION["gold"]] + XP_IN_GOLD * champions[..., CHAMPION["xp"]]
    return worth[..., :5].sum(-1) - worth[..., 5:].sum(-1)


def own_worth(champions: np.ndarray, seat: int = OUR_MID) -> np.ndarray:
    return champions[..., seat, CHAMPION["gold"]] + XP_IN_GOLD * champions[..., seat, CHAMPION["xp"]]


def dragon_lead(teams: np.ndarray) -> np.ndarray:
    return teams[..., 0, TEAM["dragons"]] - teams[..., 1, TEAM["dragons"]]


@dataclass(frozen=True)
class Plan:
    """Jobs one after the other. A step is a job and the second at which the plan leaves it, or None to leave it when it is done."""

    steps: tuple[tuple[int, float | None], ...]
    after: int = farm(MID)

    def chooser(self, seconds: Sequence[float]) -> Chooser:
        count, whole = len(seconds), np.asarray(seconds, dtype=float)
        at, done_from = np.zeros(count, dtype=int), np.full(count, -1)

        def choose(obs: np.ndarray, left: np.ndarray, look: int) -> np.ndarray:
            clock, rows = whole - left, camp_rows(obs)
            out = np.full(count, self.after)
            for g in range(count):
                while at[g] < len(self.steps):
                    job, until = self.steps[at[g]]
                    is_camp = clear(0) <= job < hunt(0)
                    gone = is_camp and rows[g, job - clear(0), 2] == 0 and not 0 < rows[g, job - clear(0), 4] * 60.0 < 95.0
                    finished = gone or (job == REST and done_from[g] == at[g]) if until is None else clock[g] >= until or gone
                    if not finished:
                        out[g] = job
                        done_from[g] = at[g]
                        break
                    at[g] += 1
            return out
        return choose


def plans_of(kind: str) -> dict[str, Plan]:
    camp = {n: clear(CAMP[n]) for n in ("raptors", "wolves", "blue", "red", "red_side_raptors")}
    near = {
        "farm": Plan(()), "push": Plan((), after=push(MID)), "go home, then farm": Plan(((REST, None),)),
        "raptors, then farm": Plan(((camp["raptors"], None),)), "wolves, then farm": Plan(((camp["wolves"], None),)),
        "push, then raptors": Plan(((push(MID), 20.0), (camp["raptors"], None))),
        "raptors and wolves": Plan(((camp["raptors"], None), (camp["wolves"], None))),
        "red, then farm": Plan(((camp["red"], None),)), "blue, then farm": Plan(((camp["blue"], None),)),
        "bottom scuttler, then farm": Plan(((clear(13), None),)), "their raptors, then farm": Plan(((camp["red_side_raptors"], None),)),
    }
    if kind == "crossroads":
        return near
    dragon = clear(DRAGON)
    return {n: near[n] for n in ("farm", "push", "go home, then farm", "raptors, then farm", "their raptors, then farm")} | {
        "dragon at once": Plan(((dragon, None),)), "farm 20 s, dragon": Plan(((farm(MID), 20.0), (dragon, None))), "farm 45 s, dragon": Plan(((farm(MID), 45.0), (dragon, None))),
        "push 20 s, dragon": Plan(((push(MID), 20.0), (dragon, None))), "push 45 s, dragon": Plan(((push(MID), 45.0), (dragon, None))),
        "go home, dragon": Plan(((REST, None), (dragon, None))), "raptors, dragon": Plan(((camp["raptors"], None), (dragon, None))),
        "push the bottom": Plan((), after=push(BOT)), "the pit": Plan(((clear(PIT), None),))}


def shaken(scenes: Sequence[Scene], times: int) -> list[Scene]:
    """Every scene `times` times, each a little displaced, so that a value is a mean over some luck."""
    return [replace(s, shake=k) for s in scenes for k in range(times)]


def play_all(setup: rift.RiftSetup, states: Sequence[bytes], choosers: dict[str, Callable[[], Chooser]], enemy: Style, then: float, threads: int = 8) -> dict[str, Played]:
    """Each chooser on each state against one enemy style. Our own team follows the reactive style."""
    seconds = [float(WINDOW)] * len(states)
    return {name: play(setup, WORK, states, seconds, make(), (Style.REACTIVE, enemy), then, threads) for name, make in choosers.items()}


def their_side(obs: np.ndarray) -> np.ndarray:
    """Whether our mid stands past the middle of the map."""
    return place(obs).sum(-1) > 0
