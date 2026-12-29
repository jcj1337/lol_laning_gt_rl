"""What could a player have known? Hidden states that fit what the team sees (docs/v2/mc1_mc2_more.md section 6).

A player does not know where hidden enemies are, how healthy they are, who sets out for the dragon, how the enemy likes to
play, or what anybody will feel like doing next. `particles` draws complete games in which exactly these things are drawn anew. They fit what the seat's
observation says at the scene's first moment: who is seen and where, where everybody else was seen last and how long ago, the
camps, the waves and the own team.

Where the draws come from:

  a hidden enemy     from other scripted games, in which an enemy of the same role was last seen near the same place about as long ago
  who goes           from training scenes in which the team saw the same of the four enemies that a scene can send
  the enemy's style  each of the three with the same chance
  the dice           a new seed. The scripts decide by it whether they go for an objective, how bold they are and when they throw
                     (`mood_of` in rift_bots.cpp), and the engine breaks ties by it. The builds stay, because a team knows its own

None of this reads the hidden part of the true game. test_rift_learning.py holds that down: two games that differ in
what is hidden and look the same give the same draws.

What stays as it is in the true game, although a player would not know it exactly: the enemies' level, items and purse, their mana,
cooldowns, charges of Smite and buffs, their wards, what they know of us, minions in the dark, and in MC2 those camps that our team has lost sight of.
The scoreboard shows level and items, and waves follow a clock. Section 6 says what this may do.
"""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import objective
from learner import SECTION, batch, place
from scenes import BASE_STYLES, KEPT, Built, Problem, base_states, build_all, put

from lanesim import rift
from lanesim.rift import DRAGON, RiftCommand, RiftGame, RiftTag, Style
from lanesim.rift.rewards import CHAMPION

LIBRARY_GAMES, LIBRARY_SCENES, FIRST = 160, 24_000, 3_000_000
"""Games and scenes that the draws come from, and the number of the first. No study uses these numbers."""
STYLES = (Style.QUIET, Style.REACTIVE, Style.AGGRESSIVE)
JUST = 0.5 / 60.0
"""Minutes. An enemy that was seen this short a time ago has only just gone out of sight."""


@dataclass(frozen=True)
class View:
    """What the seat's team knows of the five enemies, over any leading axes."""

    seen: np.ndarray  # (..., 5) bool
    known: np.ndarray  # (..., 5) bool, whether it was ever seen
    place: np.ndarray  # (..., 5, 2), now or last
    age: np.ndarray  # (..., 5), minutes since then
    camps: np.ndarray  # (..., 16, 3), believed there, time known, minutes until then

    def __getitem__(self, n: Any) -> "View":
        return View(self.seen[n], self.known[n], self.place[n], self.age[n], self.camps[n])


def views(setup: rift.RiftSetup, problem: Problem, states: Sequence[bytes]) -> View:
    """What the seat of the problem observes in each of these games."""
    obs = batch(setup, problem.work, states, [60.0] * len(states), len(states), [(Style.REACTIVE, Style.REACTIVE)], 8).obs[:, problem.work.seat]
    rows = obs[:, SECTION["champions"] : SECTION["champions"] + 130].reshape(-1, 10, 13)[:, 5:]
    camps = obs[:, SECTION["camps"] : SECTION["camps"] + 80].reshape(-1, 16, 5)[:, :, 2:]
    return View(rows[:, :, 3] > 0, rows[:, :, 4] > 0, place(obs)[:, None] + rows[:, :, 5:7] * 7000.0, rows[:, :, 7].copy(), camps.copy())


@dataclass(frozen=True)
class Library:
    """Hidden enemies in other scripted games: what the team knew of each, and the truth."""

    role: np.ndarray
    minute: np.ndarray
    known: np.ndarray
    last: np.ndarray  # (records, 2)
    age: np.ndarray
    true: np.ndarray  # (records, 2)
    health: np.ndarray


def library(setup: rift.RiftSetup, games: int = LIBRARY_GAMES) -> Library:
    """Every 15 s of these games between 4:30 and 14:30. Kept in a file, because it takes about half a minute."""
    kept = KEPT / f"library_{games}.npz"
    if kept.exists() and str(np.load(kept)["ruleset"]) == setup.hash.hex():
        return Library(**{k: v for k, v in np.load(kept).items() if k != "ruleset"})

    def moments(n: int) -> list[tuple[bytes, np.ndarray, float]]:
        game, out = RiftGame(setup, 700_000 + FIRST + n), []
        styles = BASE_STYLES[n % len(BASE_STYLES)]
        game.play(int(4.5 * 1800), styles=styles)
        while game.tick < 14.5 * 1800:
            out.append((game.snapshot(), game.champions(), game.tick / 1800.0))
            game.play(450, styles=styles)
        return out

    parts: list[list[np.ndarray]] = []
    with ThreadPoolExecutor(8) as pool:
        for first in range(0, games, 16):
            found = [m for game in pool.map(moments, range(first, min(first + 16, games))) for m in game]
            seen, champions = views(setup, objective.PROBLEM, [m[0] for m in found]), np.array([m[1] for m in found])[:, 5:]
            hidden = ~seen.seen & (champions[..., CHAMPION["alive"]] > 0)
            moment, role = np.nonzero(hidden)
            row = champions[moment, role]
            parts.append([role, np.array([m[2] for m in found])[moment], seen.known[hidden], seen.place[hidden], seen.age[hidden], row[:, [CHAMPION["x"], CHAMPION["y"]]], row[:, CHAMPION["hp"]] / row[:, CHAMPION["max_hp"]]])
    out = Library(*(np.concatenate(p) for p in zip(*parts, strict=True)))
    KEPT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(kept, ruleset=setup.hash.hex(), **vars(out))
    return out


def draw_hidden(lib: Library, role: int, minute: float, known: bool, last: np.ndarray, age: float, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """A place and a share of HP for a hidden enemy, from one that was last seen alike. Only what the team knows goes in."""
    mine = np.flatnonzero((lib.role == role) & (lib.known == known))
    if len(mine) == 0:
        mine = np.flatnonzero(lib.role == role)
    apart = ((lib.minute[mine] - minute) / 3.0) ** 2
    if known:
        apart = apart + (np.hypot(*(lib.last[mine] - last).T) / 800.0) ** 2 + ((np.sqrt(lib.age[mine]) - np.sqrt(age)) / 0.12) ** 2
    weight = np.exp(-0.5 * (apart - apart.min()))
    pick = mine[rng.choice(len(mine), p=weight / weight.sum())]
    moved = lib.true[pick] + (last - lib.last[pick]) if known else lib.true[pick]
    return moved, float(lib.health[pick])


SPOTS = np.array([objective.THEIR_SIDE, (0.0, 0.0)])
"""Where an enemy that goes can be seen: on the way, and at the dragon, whose place `signature` fills in."""


def signature(setup: rift.RiftSetup, view: View) -> np.ndarray:
    """For each of the four enemies that a scene can send: 0 hidden for a while, 1 just gone out of sight, 2 seen on the way, 3 seen at the dragon, 4 seen elsewhere. Shape (..., 4)."""
    four = [seat - 5 for seat in objective.THEIR_FOUR]
    where = view.place[..., four, :]
    way = np.hypot(*np.moveaxis(where - np.array(setup.nearest_open(*objective.THEIR_SIDE)), -1, 0)) < 250.0
    pit = np.hypot(*np.moveaxis(where - np.array(setup.nearest_open(*setup.camps[DRAGON])), -1, 0)) < 250.0
    return np.where(view.seen[..., four], np.where(way, 2, np.where(pit, 3, 4)), np.where(view.known[..., four] & (view.age[..., four] < JUST), 1, 0))


def in_sight(setup: rift.RiftSetup, scenes: Sequence[Any], bases: Sequence[bytes]) -> np.ndarray:
    """Whether our team would see an enemy on the way to the dragon, and one at it, shape (scenes, 2). Two enemies are put there to find out, so only our own eyes matter."""
    def one(scene: Any) -> bytes:
        game, rng = RiftGame(setup, 1), np.random.default_rng(0)
        game.restore(bases[scene.base])
        objective.arrange(game, setup, replace(scene, foes=0), [put(setup, rng, 5, objective.THEIR_SIDE), put(setup, rng, 6, setup.camps[DRAGON])])
        return game.snapshot()
    with ThreadPoolExecutor(8) as pool:
        return views(setup, objective.PROBLEM, list(pool.map(one, scenes))).seen[:, :2]


MASK = 2**64 - 1


def builds_of(seed: int) -> tuple[int, ...]:
    """Which of its two builds each role follows under this seed: `draw` of rift_world.cpp with Draw::Build."""
    out = []
    for role in range(5):
        x = (seed + 0x9E3779B97F4A7C15 * ((7 << 32) + role + 1)) & MASK
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
        out.append((((x ^ (x >> 31)) >> 32) & 0xFFFFFFFF) % 2)
    return tuple(out)


def dice_at(setup: rift.RiftSetup) -> int:
    """Where the seed stands in a snapshot."""
    mark = 0x1122334455667788
    state, bytes_ = RiftGame(setup, mark).snapshot(), mark.to_bytes(8, "little")
    assert state.count(bytes_) == 1
    return state.index(bytes_)


def with_new_dice(state: bytes, at: int, rng: np.random.Generator) -> bytes:
    """The same game with another future of all that is left to chance, and the same builds."""
    builds = builds_of(int.from_bytes(state[at : at + 8], "little"))
    while True:
        seed = int(rng.integers(2**63))
        if builds_of(seed) == builds:
            return state[:at] + seed.to_bytes(8, "little") + state[at + 8 :]


PLACES = ("at home", "on the way", "at it")
STANDS = tuple(objective.SPOTS) + ("home",)
JUNGLERS = ("near", "at home", "busy")


@dataclass(frozen=True)
class WhoGoes:
    """Training scenes of MC2: what the team saw of the four, and who went from where."""

    marks: np.ndarray  # (scenes, 4)
    sight: np.ndarray  # (scenes, 2), `in_sight`
    stands: np.ndarray
    jungler: np.ndarray
    foes: np.ndarray
    place: np.ndarray

    def draw(self, mark: np.ndarray, sight: np.ndarray, stands: str, jungler: str, count: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """How many go and from where, `count` times. It asks for scenes that look the same, and for less when there are not 30 of them."""
        eyes = (self.sight == sight).all(1)
        same = (self.marks == mark).all(1) & eyes
        alike = np.where(self.marks == 1, 0, self.marks) == np.where(mark == 1, 0, mark)
        for fits in (same & (self.stands == STANDS.index(stands)) & (self.jungler == JUNGLERS.index(jungler)), same & (self.stands == STANDS.index(stands)), same, alike.all(1) & eyes, alike.all(1)):
            if fits.sum() >= 30:
                break
        if not fits.any():
            fits = alike.sum(1) == alike.sum(1).max()
        picks = rng.choice(np.flatnonzero(fits), count)
        return self.foes[picks], self.place[picks]


def who_goes(setup: rift.RiftSetup, scenes: int = LIBRARY_SCENES) -> WhoGoes:
    """Scenes as training draws them, without the rule that keeps some combinations out, because a player cannot know that rule."""
    kept, problem = KEPT / f"who_goes_{scenes}.npz", objective.PROBLEM
    if kept.exists() and str(np.load(kept)["ruleset"]) == setup.hash.hex():
        return WhoGoes(**{k: v for k, v in np.load(kept).items() if k != "ruleset"})
    bases = base_states(setup, FIRST + 1_000, 96, problem.minutes)
    marks, sights, drawn = [], [], []
    for first in range(0, scenes, 2_000):
        some = [problem.draw(FIRST + n, len(bases)) for n in range(first, min(first + 2_000, scenes))]
        marks.append(signature(setup, views(setup, problem, build_all(setup, problem, some, bases).states)))
        sights.append(in_sight(setup, some, bases))
        drawn += some
    out = WhoGoes(np.concatenate(marks), np.concatenate(sights), np.array([STANDS.index(s.stands) for s in drawn]), np.array([JUNGLERS.index(s.jungler) for s in drawn]), np.array([s.foes for s in drawn]), np.array([PLACES.index(s.place) for s in drawn]))
    KEPT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(kept, ruleset=setup.hash.hex(), **vars(out))
    return out


@dataclass(frozen=True)
class Particles:
    """`count` games for each scene, one scene after the other."""

    built: Built
    scenes: list[Any]
    enemy: list[Style]
    fits: np.ndarray
    """Whether each game looks to the team as the true one does. One that does not was drawn `TRIES` times in vain."""
    marks: np.ndarray
    """`signature` of each scene."""


SHAKES, TRIES = 1_000, 8
"""The first displacement of a drawn game. The true games use smaller numbers, so no luck is shared."""


def look_alike(true: View, drawn: View) -> np.ndarray:
    """The same enemies are seen, about where they were, and the rest was last seen at the same place and time. The own champion stands up to 85 units apart, so the places are compared with that much room."""
    place_fits = np.hypot(*np.moveaxis(true.place - drawn.place, -1, 0)) < np.where(true.seen, 250.0, 30.0)
    return ((true.seen == drawn.seen) & (true.known == drawn.known) & (place_fits | ~true.known) & (np.abs(true.age - drawn.age) < 0.01)).all(-1) & (np.abs(true.camps - drawn.camps) < 0.01).all((-2, -1))


def particles(setup: rift.RiftSetup, problem: Problem, scenes: Sequence[Any], view: View, bases: Sequence[bytes], count: int, lib: Library, goes: WhoGoes | None, seed: int = 0) -> Particles:
    """`view` is what the team sees in each scene. The hidden part of `scenes`, which is `foes` and `place` in MC2, is not read."""
    marks, sight, dice = signature(setup, view), in_sight(setup, scenes, bases) if goes is not None else None, dice_at(setup)
    minutes, most = [], []
    for scene in scenes:
        game = RiftGame(setup, 1)
        game.restore(bases[scene.base])
        minutes.append(game.tick / 1800.0)
        most.append(game.champions()[5:, CHAMPION["max_hp"]])
    rngs = [np.random.default_rng([2026_12_29, 95, seed, n]) for n in range(len(scenes))]
    total = len(scenes) * count
    drawn: list[Any] = [None] * total
    states, sent, fits = [b""] * total, np.zeros((total, rift.RIFT_SEATS), dtype=bool), np.zeros(total, dtype=bool)
    enemy = [STYLES[k % 3] for n in range(len(scenes)) for k in rngs[n].permutation(max(count, 3))[:count]]

    def one(at: int) -> None:
        n, k = divmod(at, count)
        rng, scene, v = np.random.default_rng([2026_12_29, 96, seed, n, k, tried]), scenes[n], view[n]
        scene, going = replace(scene, shake=SHAKES + k), 0
        if goes is not None:
            foes, spot = goes.draw(marks[n], sight[n], scene.stands, scene.jungler, 1, rng)
            scene, going = replace(scene, foes=int(foes[0]), place=PLACES[int(spot[0])]), int(foes[0])
        sets_out = [seat - 5 for seat in objective.THEIR_FOUR[:going]]
        more = []
        for foe in np.flatnonzero(~v.seen):
            where, health = draw_hidden(lib, int(foe), minutes[n], bool(v.known[foe]), v.place[foe], float(v.age[foe]), rng)
            if foe not in sets_out:
                more.append(put(setup, rng, 5 + int(foe), where))
            more.append(RiftCommand(RiftTag.SET_HP, 1, int(foe), amount=max(int(most[n][foe] * health * 100), 100)))
        game = RiftGame(setup, 1)
        game.restore(bases[scene.base])
        problem.arrange(game, setup, scene, more)
        drawn[at], states[at] = scene, with_new_dice(game.snapshot(), dice, rng)
        sent[at] = False
        sent[at, list(problem.sends(scene))] = True

    with ThreadPoolExecutor(8) as pool:
        for tried in range(TRIES):
            again = np.flatnonzero(~fits)
            if len(again) == 0:
                break
            list(pool.map(one, again))
            fits[again] = look_alike(view[again // count], views(setup, problem, [states[a] for a in again]))
    return Particles(Built(states, sent), drawn, enemy, fits, marks)
