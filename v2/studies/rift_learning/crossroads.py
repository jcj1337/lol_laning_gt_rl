"""The scenes of MC1b: our jungler chooses between camps, a lane, the enemy's jungle and home (docs/v2/mc1_mc2.md section 6).

Camps lie there or come back later. In one lane a wave is on its way, to our tower or to theirs, and its laner
is there or at home. Farming that lane pays the jungler in every case. It pays the team when nobody else would
take the minions, and it costs the team when the laner is there. Nothing in the scene says so.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from learner import REST, SCRIPT, SECTION, Chooser, Work, camp_rows, clear, farm, hunt, place, push
from scenes import BOOKS, NEVER, WINDOW, Problem, along, extra_wave, put, set_camps

from lanesim import rift
from lanesim.rift import BOT, CAMP_NAMES, DRAGON, MID, PIT, TOP, RiftCommand, RiftGame, RiftRecorder, RiftTag, Task
from lanesim.rift.rewards import CHAMPION, XP_IN_GOLD

JUNGLER = 1
CAMP = {name.removeprefix("blue_side_"): n for n, name in enumerate(CAMP_NAMES)}
OWN, THEIRS, SCUTTLERS = tuple(range(6)), tuple(range(6, 12)), (12, 13)
LANERS = {TOP: (0,), MID: (2,), BOT: (3, 4)}
WORK = Work(seat=JUNGLER, half_life=180.0, hurt=0.3, jobs=(
    REST, *(farm(lane) for lane in (TOP, MID, BOT)), *(push(lane) for lane in (TOP, MID, BOT)), *(clear(c) for c in range(14)), *(hunt(enemy) for enemy in range(5))))
"""26 jobs: home, three lanes to farm or push, fourteen camps, five enemies to hunt. The pits stay empty in these scenes."""


@dataclass(frozen=True)
class Scene:
    base: int
    stands: str
    """Where our jungler is: at home, beside the raptors, beside the blue camp, or behind our tower of the lane."""
    health: float
    purse: int
    camps: tuple[int, ...]
    """For the 14 camps: 0 is there, otherwise the seconds until it is."""
    lane: int
    laner: str
    """The laner or the two laners of that lane: there or at home."""
    wave: int
    """Extra minions in that lane: ours before their tower when positive, theirs before ours when negative."""
    shake: int = 0


def draw(seed: int, bases: int) -> Scene:
    rng = np.random.default_rng([2026_12_29, 50, seed])
    luck, times = rng.random(14), rng.integers(1, 10, 14) * 10
    there = np.concatenate([np.full(6, 0.35), np.full(6, 0.3), np.full(2, 0.35)])
    camps = np.where(luck < there, 0, np.where(luck < there + 0.35, times, NEVER))
    return Scene(
        base=int(rng.integers(bases)), stands=str(rng.choice(["home", "raptors", "blue", "tower"])), health=float(rng.choice([0.35, 0.65, 0.95], p=[0.25, 0.35, 0.4])),
        purse=int(rng.choice([0, 700, 1400])), camps=tuple(int(c) for c in camps), lane=int(rng.integers(3)), laner=str(rng.choice(["there", "at home"])), wave=int(rng.choice([-10, -6, 0, 6, 10])))


def arrange(game: RiftGame | RiftRecorder, setup: rift.RiftSetup, scene: Scene, more: Sequence[RiftCommand] = ()) -> None:
    """Sets the scene's circumstances in a game that stands at its moment. `more` happens in the same tick (belief.py)."""
    rng = np.random.default_rng([2026_12_29, 51, scene.shake])
    most, home = game.champions()[:, CHAMPION["max_hp"]], setup.fountains[0]
    spot = {"home": home, "raptors": setup.camps[CAMP["raptors"]], "blue": setup.camps[CAMP["blue"]], "tower": along(setup, scene.lane, -300.0)}[scene.stands]
    out = [put(setup, rng, JUNGLER, spot), RiftCommand(RiftTag.SET_HP, 0, JUNGLER, amount=int(most[JUNGLER] * scene.health * 100))]
    if scene.purse:
        out.append(RiftCommand(RiftTag.GIVE_GOLD, 0, JUNGLER, amount=scene.purse * 100))
    for seat in LANERS[scene.lane]:
        out.append(put(setup, rng, seat, home if scene.laner == "at home" else along(setup, scene.lane, 250.0)))
        out.append(RiftCommand(RiftTag.SET_HP, 0, seat, amount=int(most[seat] * (30 if scene.laner == "at home" else 85))))
    game.step([*out, *extra_wave(setup, scene.lane, scene.wave), *more])
    set_camps(game, dict(enumerate(scene.camps)) | {DRAGON: NEVER, PIT: NEVER})


def combination(s: Scene) -> tuple:
    return s.stands, s.laner, int(np.sign(s.wave)), s.health < 0.5, sum(t == 0 for t in s.camps[:6]) >= 2


def ways(setup: rift.RiftSetup, obs: np.ndarray) -> np.ndarray:
    """About the seconds that each game's jungler walks to each of the 14 camps."""
    return np.hypot(*(place(obs)[:, None] - np.array(setup.camps[:14])[None]).transpose(2, 0, 1)) * 1.25 / 380.0


def soonest_camp(setup: rift.RiftSetup, obs: np.ndarray, allowed: Sequence[int]) -> np.ndarray:
    """The job of clearing the camp on which work can begin first, by what the team knows."""
    rows = camp_rows(obs)[:, :14]
    wait = np.where(rows[:, :, 2] > 0, 0.0, np.where(rows[:, :, 3] > 0, rows[:, :, 4] * 60.0, np.inf))
    begins = np.where(np.isin(np.arange(14), allowed), np.maximum(ways(setup, obs), wait), np.inf)
    return np.where(np.isfinite(begins.min(1)), clear(0) + begins.argmin(1), REST)


Part = Callable[[np.ndarray], np.ndarray]


def plans(setup: rift.RiftSetup, scenes: Sequence[Scene]) -> dict[str, Callable[[], Chooser]]:
    lane = np.array([s.lane for s in scenes])
    count = len(scenes)

    def camps(obs: np.ndarray) -> np.ndarray:
        return soonest_camp(setup, obs, (*OWN, *SCUTTLERS))

    def theirs(obs: np.ndarray) -> np.ndarray:
        return soonest_camp(setup, obs, THEIRS)

    def all_camps(obs: np.ndarray) -> np.ndarray:
        return soonest_camp(setup, obs, range(14))

    def follow(*parts: tuple[Part, float]) -> Callable[[], Chooser]:
        """One part after the other, each until its second."""
        def choose(obs: np.ndarray, left: np.ndarray, look: int) -> np.ndarray:
            clock = WINDOW - left[0]
            return next(part for part, until in parts if clock < until)(obs)
        return lambda: choose

    def home_then(part: Part) -> Callable[[], Chooser]:
        def make() -> Chooser:
            been = np.zeros(count, dtype=bool)

            def choose(obs: np.ndarray, left: np.ndarray, look: int) -> np.ndarray:
                # The seat is asked again when it is home and well, so the second question ends the visit.
                nonlocal been
                near = np.hypot(*(place(obs) - np.array(setup.fountains[0])).T) < 1200.0
                been |= near & (look > 0)
                return np.where(been, part(obs), REST)
            return choose
        return make

    to_farm: Part = lambda obs: farm(0) + lane
    to_push: Part = lambda obs: push(0) + lane
    script: Chooser = lambda obs, left, look: np.full(len(obs), SCRIPT)
    return {
        "script": lambda: script, "own camps": follow((camps, 999.0)), "own and their camps": follow((all_camps, 999.0)), "their camps": follow((theirs, 999.0)),
        "farm the lane": follow((to_farm, 999.0)), "push the lane": follow((to_push, 999.0)), "farm 40 s, camps": follow((to_farm, 40.0), (camps, 999.0)), "push 40 s, camps": follow((to_push, 40.0), (camps, 999.0)),
        "camps 30 s, farm the lane": follow((camps, 30.0), (to_farm, 999.0)), "camps 60 s, push the lane": follow((camps, 60.0), (to_push, 999.0)),
        "home, camps": home_then(camps), "home, farm the lane": home_then(to_farm)}


def pays_of_camps(setup: rift.RiftSetup, minute: float = 7.0) -> tuple[np.ndarray, np.ndarray]:
    """What each of the first 14 camps pays the jungler at that time of a scripted game, and the seconds it takes from the camp's edge."""
    game = RiftGame(setup, 700_000)
    game.play(int(minute * 1800), styles=(rift.Style.QUIET, rift.Style.QUIET))
    start = game.snapshot()
    pays, takes = np.zeros(14), np.zeros(14)
    for camp in range(14):
        game.restore(start)
        if game.camps()[camp, 0] > 0:
            game.step([RiftCommand(RiftTag.CLEAR_CAMP, 0, serial=camp)])
        x, y = setup.nearest_open(*setup.camps[camp])
        game.step([RiftCommand(RiftTag.PLACE_CHAMPION, 0, JUNGLER, x=x, y=y), RiftCommand(RiftTag.SPAWN_CAMP, 0, serial=camp)])
        jobs: list = [(Task.REST, 0, 0.0, 0.0)] * 10
        jobs[JUNGLER] = (Task.CLEAR, camp, 0.0, 0.0)
        before, began = game.champions()[JUNGLER].copy(), game.tick
        while game.camps()[camp, 0] > 0 and game.tick < began + 60 * 30:
            game.play(6, jobs)
        gained = game.champions()[JUNGLER] - before
        pays[camp], takes[camp] = gained[CHAMPION["gold"]] + XP_IN_GOLD * gained[CHAMPION["xp"]], (game.tick - began) / 30.0
    return pays, takes


MINION = 21.0 + XP_IN_GOLD * 40.0
"""About what the last hit on a minion pays, in gold."""


def simple_rules(setup: rift.RiftSetup) -> dict[str, Chooser]:
    """Rules that a player could follow, on what the learner sees. Each is asked whenever the learner would be. The assigned role is the plan "own camps"."""
    pays, takes = pays_of_camps(setup)
    lanes = []
    for lane in range(3):
        path = np.array(setup.lane_path(0, lane))
        lanes.append(np.concatenate([np.linspace(a, b, 60) for a, b in zip(path[:-1], path[1:], strict=True)]))
    enemy, pieces = SECTION["enemy_minions_by_lane"], (SECTION["enemy_minions_by_lane"] - SECTION["own_minions_by_lane"]) // 3

    def choose(score_camp: Callable, score_lane: Callable) -> Chooser:
        def chooser(obs: np.ndarray, left: np.ndarray, look: int) -> np.ndarray:
            there, me = camp_rows(obs)[:, :14, 2] > 0, place(obs)
            camp = np.where(there, score_camp(ways(setup, obs)), -np.inf)
            # The enemy's minions that the team sees in each lane, and the way to that lane. The observation counts in sixths.
            count = obs[:, enemy : enemy + 3 * pieces].reshape(-1, 3, pieces).sum(2) * 6.0
            way = np.stack([np.hypot(*(me[:, None] - points[None]).transpose(2, 0, 1)).min(1) for points in lanes], axis=1) / 380.0
            lane = np.where(count > 0, score_lane(way, count), -np.inf)
            nothing = ~np.isfinite(np.maximum(camp.max(1), lane.max(1)))
            return np.where(nothing, soonest_camp(setup, obs, OWN), np.where(camp.max(1) >= lane.max(1), clear(0) + camp.argmax(1), farm(0) + lane.argmax(1)))
        return chooser

    return {
        "nearest": choose(lambda way: -way, lambda way, count: -way),
        "highest value": choose(lambda way: pays - way * 1e-6, lambda way, count: MINION * count),
        "best pay per second": choose(lambda way: pays / (way + takes), lambda way, count: MINION * np.minimum(count, 8.0) / (way + 20.0)),
    }


PROBLEM = Problem("crossroads", WORK, (5.0, 11.0), draw, arrange, combination, plans, books=BOOKS | {"again": (96, 2, 1_100_000), "more": (96, 2, 2_100_000)})
"""The book "again" was the final one of the repaired learner, and "more" is the one after more training. They have more scenes and fewer displacements, because scenes differ more than repeats do."""
