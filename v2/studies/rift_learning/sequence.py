"""MC1a, the jungler's next camp: the problem, its best orders and simple rules (docs/v2/mc1_mc2.md, section on MC1a).

One jungler alone on the full map from 4:00 on, without fog. Each of 14 camps, its own six, both
scuttlers and the enemy's six, is there, comes back at a time it knows, or stays away. It has 60 to 150
seconds, and only the gold and XP it has at the end count. It may be anywhere, at level 3 to 7, with 60
to 100% HP. So a camp can be near and poor, far and rich, or not there yet, and the time that is left
says how many fit.

This file plays no learner. `best_order` searches all orders of the camps and leaves out only those that
cannot beat what it has found.

    "$LANESIM_PY" studies/rift_learning/sequence.py --check     # the search against every order, on small starts, half a minute
    "$LANESIM_PY" studies/rift_learning/sequence.py             # 128 held-out starts, their best and the rules, some minutes
    "$LANESIM_PY" studies/rift_learning/sequence.py --validation   # 48 other ones, which say when training may stop
    With --rules it keeps the searched orders on record and plays only the rules again.
"""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
from learner import INTERVAL, SECONDS, Work, camp_rows, clear, play

from lanesim import rift
from lanesim.rift import CAMP_NAMES, RiftCommand, RiftGame, RiftTag, Task
from lanesim.rift.rewards import CHAMPION, XP_IN_GOLD

V2 = Path(__file__).resolve().parents[2]
RESULTS = Path(__file__).with_name("results")
ALONE = {"game.champion_top": 0, "game.champion_mid": 0, "game.champion_carry": 0, "game.champion_support": 0, "game.lane_top": 0, "game.lane_mid": 0, "game.lane_bot": 0,
         "game.fog": 0, "game.objectives": 0}
JUNGLER, THEIRS = 1, 6
CAMPS = 14
START = 240
"""Seconds. The scuttlers have been there since 2:55."""
WORK = Work(seat=JUNGLER, jobs=tuple(clear(c) for c in range(CAMPS)), half_life=float("inf"), idle=(THEIRS,))
TRAINED_DEADLINES, HELD_DEADLINES = (60, 75, 105, 120, 150), (90, 135)
NEVER = 1800
HOLD = 12


@dataclass(frozen=True)
class Start:
    group: str
    camps: tuple[int, ...]
    """For each camp: 0 it is there, otherwise the seconds until it comes."""
    place: tuple[float, float]
    level: int
    health: float
    seconds: int


def _held_sets() -> frozenset[tuple[bool, ...]]:
    """A quarter of the 64 ways in which the own six camps can be worth going to or not. No training start has one of them."""
    rng = np.random.default_rng([2026_12_29, 21])
    return frozenset(tuple(bool(n >> c & 1) for c in range(6)) for n in rng.choice(64, 16, replace=False))


HELD_SETS = _held_sets()
GROUPS = ("like training", "other camps", "other deadlines", "from their side")


def draw(setup: rift.RiftSetup, group: str, seed: int) -> Start:
    """One start. The groups after the first differ from everything in training in the way that their name says."""
    rng = np.random.default_rng([2026_12_29, 20, GROUPS.index(group) if group in GROUPS else 9, seed])
    while True:
        seconds = int(rng.choice(HELD_DEADLINES if group == "other deadlines" else TRAINED_DEADLINES))
        there = np.concatenate([np.full(6, 0.45), np.full(2, 0.4), np.full(6, 0.15)])
        later = np.concatenate([np.full(6, 0.30), np.full(2, 0.3), np.full(6, 0.10)])
        luck, times = rng.random(CAMPS), rng.integers(2, seconds // 5 + 2, CAMPS) * 5
        camps = np.where(luck < there, 0, np.where(luck < there + later, times, NEVER))
        useful = camps < seconds - 10
        held = tuple(bool(u) for u in useful[:6]) in HELD_SETS
        if useful.sum() >= 3 and held == (group == "other camps"):
            break
    where = rng.integers(6, 12) + 2 if group == "from their side" else rng.integers(0, 9)
    # Camps 0 to 5 are its own and 6 to 11 the enemy's. The scuttlers are 12 and 13, and the last place is home.
    spots = [*setup.camps[:6], *setup.camps[12:14], setup.fountains[0], *setup.camps[6:12]]
    x, y = np.array(spots[int(where) if group != "from their side" else int(rng.integers(9, 15))]) + rng.uniform(-900.0, 900.0, 2)
    x, y = setup.nearest_open(float(x), float(y))
    order = [*range(6), 12, 13, *range(6, 12)]  # the probabilities above are listed as own, scuttlers, theirs
    in_engine = [0] * CAMPS
    for camp, value in zip(order, camps, strict=True):
        in_engine[camp] = int(value)
    return Start(group, tuple(in_engine), (x, y), int(rng.integers(3, 8)), float(rng.uniform(0.6, 1.0)), seconds)


@cache
def at_four_minutes(setup: rift.RiftSetup) -> bytes:
    game = RiftGame(setup, 1)
    game.play(START * 30, [(Task.REST, 0, 0.0, 0.0) if seat % 5 == JUNGLER else None for seat in range(10)])
    return game.snapshot()


def build(setup: rift.RiftSetup, start: Start) -> bytes:
    game = RiftGame(setup, 1)
    game.restore(at_four_minutes(setup))
    game.step([RiftCommand(RiftTag.SET_CHAMPION_LEVEL, 0, JUNGLER, amount=start.level)])
    away = [(c, t) for c, t in enumerate(start.camps) if t > 0]
    game.step([RiftCommand(RiftTag.CLEAR_CAMP, 0, serial=c) for c, _ in away])
    most = game.champions()[JUNGLER, CHAMPION["max_hp"]]
    game.step([*(RiftCommand(RiftTag.SET_SPAWN_TIMES, 0, serial=c, amount=(START + t) * 1000) for c, t in away),
               RiftCommand(RiftTag.PLACE_CHAMPION, 0, JUNGLER, x=start.place[0], y=start.place[1]), RiftCommand(RiftTag.SET_HP, 0, JUNGLER, amount=int(most * start.health * 100))])
    # One second, so that both teams have looked at the empty places.
    game.play(30, [(Task.REST, 0, 0.0, 0.0) if seat == THEIRS else (Task.GUARD, 0, *start.place) if seat == JUNGLER else None for seat in range(10)])
    return game.snapshot()


def worth(champions: np.ndarray) -> np.ndarray:
    """Gold and XP of the jungler, in gold."""
    return champions[..., JUNGLER, CHAMPION["gold"]] + XP_IN_GOLD * champions[..., JUNGLER, CHAMPION["xp"]]


@cache
def camp_facts(setup: rift.RiftSetup, level: int) -> tuple[np.ndarray, np.ndarray]:
    """What each camp pays a jungler of this level that stands in front of it, and the seconds it takes."""
    pays, takes = np.zeros(CAMPS), np.zeros(CAMPS)
    for camp in range(CAMPS):
        game = RiftGame(setup, 1)
        game.restore(build(setup, Start("", (0,) * CAMPS, setup.nearest_open(*setup.camps[camp]), level, 1.0, 60)))
        before, began = worth(game.champions()), game.tick
        while game.camps()[camp, 0] > 0 and game.tick < began + 90 * 30:
            game.play(6, jobs_for(camp))
        pays[camp], takes[camp] = worth(game.champions()) - before, (game.tick - began) / 30.0
    return pays, takes


def jobs_for(camp: int) -> list:
    jobs: list = [None] * 10
    jobs[JUNGLER], jobs[THEIRS] = (Task.CLEAR, camp, 0.0, 0.0), (Task.REST, 0, 0.0, 0.0)
    return jobs


SPEED = 420.0
"""Units a second, faster than the jungler ever walks here. Only the bound of the search uses it."""


def best_order(setup: rift.RiftSetup, state: bytes, start: Start, prune: bool = True) -> tuple[float, tuple[int, ...], int]:
    """The most that any order of the camps earns until the deadline, that order, and how many pieces were played.

    A camp is worked on until it is gone, like the learner's jobs. The search goes camp by camp. It gives
    up an order when another one has done the same camps, ended at the same camp, and is no later, no
    poorer by more than 2 gold and no weaker by more than 15% HP. It also gives up when even the best of the rest, without any detour and in the
    fastest time, could not beat the best order so far. Without `prune` it plays every order.
    """
    pays, takes = camp_facts(setup, start.level)
    game = RiftGame(setup, 1)
    game.restore(state)
    base = worth(game.champions())
    looks = start.seconds * 30 // INTERVAL
    candidates = [c for c in range(CAMPS) if start.camps[c] < start.seconds]
    way = {(a, b): setup.walking_distance(setup.nearest_open(*setup.camps[a]), setup.camps[b]) / SPEED for a in candidates for b in candidates if a != b}
    shortest = {b: min((way[a, b] for a in candidates if a != b), default=0.0) for b in candidates}
    # Work begins and ends at a look, so a camp costs whole looks.
    needs = {c: SECONDS * np.ceil(0.9 * (takes[c] + shortest[c]) / SECONDS) for c in candidates}
    by_rate = sorted(candidates, key=lambda c: -pays[c] / needs[c])
    best, best_path, played = 0.0, (), 0

    def most_from(path: tuple[int, ...], seconds: float) -> float:
        """An upper bound: camps in the order of their pay for each second, the last one in part. The first monster of a camp pays most of it."""
        total = 0.0
        seconds += 0.0 if path else max(shortest.values(), default=0.0)
        for c in by_rate:
            if c not in path:
                if needs[c] >= seconds:
                    return total + 1.05 * pays[c] * min(1.0, 1.7 * seconds / needs[c])
                total, seconds = total + 1.05 * pays[c], seconds - needs[c]
        return total

    reached = [(state, 0.0, 0, 1.0, ())]
    while reached:
        following: dict[tuple, list[tuple]] = {}
        # The most promising first, so that the bound bites early.
        for snapshot, earned, look, _, path in sorted(reached, key=lambda r: -r[1] - most_from(r[4], (looks - r[2]) * SECONDS)):
            for camp in candidates:
                if camp in path or (prune and earned + most_from(path, (looks - look) * SECONDS) <= best):
                    continue
                game.restore(snapshot)
                seen, now = False, look
                for _held in range(HOLD):
                    if now >= looks:
                        break
                    game.play(INTERVAL, jobs_for(camp))
                    now, played = now + 1, played + 1
                    there = game.camps()[camp, 0] > 0
                    seen = seen or there
                    if seen and not there:
                        break
                champions = game.champions()
                gained, hp = worth(champions) - base, champions[JUNGLER, CHAMPION["hp"]] / champions[JUNGLER, CHAMPION["max_hp"]]
                if gained > best:
                    best, best_path = gained, (*path, camp)
                if now >= looks:
                    continue
                same = following.setdefault((frozenset(path), camp), [])
                if not prune or not any(o[1] >= gained - 2.0 and o[2] <= now and o[3] >= hp - 0.15 for o in same):
                    same.append((game.snapshot(), gained, now, hp, (*path, camp)))
        reached = [r for group in following.values() for r in group]
    return best, best_path, played


def rules(setup: rift.RiftSetup, starts: list[Start]) -> dict[str, object]:
    """Simple rules that see what the learner sees. Each names a camp whenever the last one is done."""
    pays, takes = (np.array([camp_facts(setup, s.level)[k] for s in starts]) for k in (0, 1))
    camps = np.array(setup.camps[:CAMPS])

    def parts(obs: np.ndarray, left: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Whether each camp can be there in time, the seconds of the way to it, and the seconds until work on it begins."""
        rows = camp_rows(obs)[:, :CAMPS]
        x = obs[:, 2:4] * 7000.0
        way = np.array([[setup.walking_distance(setup.nearest_open(*x[g]), tuple(camps[c])) for c in range(CAMPS)] for g in range(len(obs))]) / 380.0
        wait = np.where(rows[:, :, 2] > 0, 0.0, np.where(rows[:, :, 3] > 0, rows[:, :, 4] * 60.0, NEVER))
        return wait < left[:, None], way, np.maximum(way, wait)

    def pick(score):
        def choose(obs: np.ndarray, left: np.ndarray, look: int) -> np.ndarray:
            can, way, begins = parts(obs, left)
            points = np.where(can, score(way, begins, left), -np.inf)
            return clear(0) + points.argmax(1)
        return choose

    return {
        "nearest that is there": pick(lambda way, begins, left: -way - 1000.0 * (begins > way + 5.0)),
        "nearest in time": pick(lambda way, begins, left: -begins),
        "richest": pick(lambda way, begins, left: pays - way * 0.01),
        "best pay per second": pick(lambda way, begins, left: pays / (begins + takes)),
        "best pay per second that fits": pick(lambda way, begins, left: pays * np.clip((left[:, None] - begins) / takes, 0.0, 1.0) / (begins + takes)),
        "script": lambda obs, left, look: np.zeros(len(obs), dtype=int),
    }


BOOKS = {"final": (32, 0), "validation": (12, 10_000), "again": (32, 20_000), "third": (32, 30_000), "repaired": (32, 40_000)}
"""Starts in each group and the first seed. "again", "third" and "repaired" are final books for the runs after the first."""


def held_out(setup: rift.RiftSetup, each: int, first: int = 0) -> list[Start]:
    return [draw(setup, group, first + n) for group in GROUPS for n in range(each)]


def main() -> None:
    setup = rift.load_setup(V2 / "data", ALONE)
    if "--check" in sys.argv:
        rng = np.random.default_rng(5)
        with ThreadPoolExecutor(8) as pool:
            starts = []
            while len(starts) < 16:
                s = draw(setup, "like training", 900_000 + int(rng.integers(1_000_000)))
                if s.seconds <= 105 and sum(t < s.seconds for t in s.camps) <= 6:
                    starts.append(s)
            both = list(pool.map(lambda s: [best_order(setup, build(setup, s), s, prune) for prune in (True, False)], starts))
        worse = [a[0] - b[0] for a, b in both]
        print(f"{len(starts)} small starts: the search misses at most {-min(worse):.2f} gold of the best over every order, and plays {sum(a[2] for a, _ in both) / sum(b[2] for _, b in both):.0%} of the pieces")
        sys.exit(0 if min(worse) > -0.5 else 1)
    name = next((n for n in BOOKS if f"--{n}" in sys.argv), "final")
    each, first = BOOKS[name]
    starts = held_out(setup, each, first)
    for level in range(3, 8):
        camp_facts(setup, level)
    began, target = time.perf_counter(), RESULTS / f"sequence_{name}.json"
    with ThreadPoolExecutor(10) as pool:
        states = list(pool.map(lambda s: build(setup, s), starts))
        if "--rules" in sys.argv:
            found = [(row["best"], row["order"], 0) for row in json.loads(target.read_text(encoding="utf-8"))["starts"]]
        else:
            found = list(pool.map(lambda pair: best_order(setup, *pair), zip(states, starts, strict=True)))
    print(f"{len(starts)} starts searched in {time.perf_counter() - began:.0f} s, {np.mean([f[2] for f in found]):.0f} pieces each")
    best = np.array([f[0] for f in found])
    group = np.array([s.group for s in starts])
    table = {}
    for rule, choose in rules(setup, starts).items():
        deadlines = [s.seconds for s in starts]
        got = play(setup, WORK, states, deadlines, choose)
        table[rule] = worth(got.at(deadlines)) - worth(got.champions[0])
        lost = {g: float((best - table[rule])[group == g].sum() / best[group == g].sum()) for g in GROUPS}
        print(f"{rule:32s} loses {float((best - table[rule]).sum() / best.sum()):6.1%} of the best   " + "  ".join(f"{g} {v:.1%}" for g, v in lost.items()))
    RESULTS.mkdir(exist_ok=True)
    target.write_text(json.dumps({
        "ruleset": setup.hash.hex(), "camps": CAMP_NAMES[:CAMPS],
        "starts": [{"group": s.group, "seconds": s.seconds, "best": round(f[0], 2), "order": f[1], **{n: round(float(v[k]), 2) for n, v in table.items()}} for k, (s, f) in enumerate(zip(starts, found, strict=True))]}, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
