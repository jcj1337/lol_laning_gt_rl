"""Moments of scripted games, and the tools that set a scene's circumstances in them (docs/v2/sev1.md section 2).

A scene is a real moment of a scripted game in which some things are changed with the engine's sandbox commands: who
stands where, HP, items, waves, camps. Everything that a scene does not name stays as the game had it. Mana has no
sandbox command. `with_mana` writes it into the bytes of the snapshot, as the older F0 books did with HP.
"""

import struct
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "rift_learning"), str(Path(__file__).resolve().parent)]
from playout import CHAMPIONS_AT, HOME, KEPT, THREADS, TICKS, V2, Act, Bench, Job, Now, Place, Scenario, Until, hunt  # noqa: E402
from scenes import BASE_STYLES, along, extra_wave, set_camps  # noqa: E402

from lanesim import rift  # noqa: E402
from lanesim.rift import BOT, CAMP_NAMES, DRAGON, MID, TOP, RiftCommand, RiftGame, RiftTag, Style, Task  # noqa: E402
from lanesim.rift.rewards import CHAMPION  # noqa: E402

__all__ = ["BOT", "DRAGON", "MID", "TOP", "along", "extra_wave", "set_camps"]

OUR_TOP, OUR_JUNGLE, OUR_MID, OUR_CARRY, OUR_SUPPORT = range(5)
THEIR_TOP, THEIR_JUNGLE, THEIR_MID, THEIR_CARRY, THEIR_SUPPORT = range(5, 10)
CAMP = {name.removeprefix("blue_side_"): n for n, name in enumerate(CAMP_NAMES)}
GAMES, FIRST, FRESH = 256, 1_300_000, 1_310_000
"""Scripted games that the moments come from, and the number of the first, for exploring and for confirming. No other study uses these numbers."""


def bank(setup: rift.RiftSetup, minutes: tuple[float, float], every: float, games: int = GAMES, first: int = FIRST) -> tuple[list[bytes], np.ndarray]:
    """The states of all games between two times at which everybody lives, and the game of each. Kept in a file."""
    kept = KEPT / f"moments_{minutes[0]:g}_{minutes[1]:g}_{every:g}_{first}_{games}.npz"
    if kept.exists():
        with np.load(kept) as raw:
            if str(raw["ruleset"]) == setup.hash.hex():
                return [row.tobytes() for row in raw["states"]], raw["game"]

    def one(n: int) -> list[bytes]:
        game, styles, out = RiftGame(setup, first + n), BASE_STYLES[n % len(BASE_STYLES)], []
        game.play(round(minutes[0] * 60 * TICKS), styles=styles)
        while game.tick <= minutes[1] * 60 * TICKS:
            if (game.champions()[:, CHAMPION["alive"]] > 0).all():
                out.append(game.snapshot())
            game.play(round(every * 60 * TICKS), styles=styles)
        return out

    with ThreadPoolExecutor(THREADS) as pool:
        found = list(pool.map(one, range(games)))
    states, game = [s for of in found for s in of], np.repeat(np.arange(games), [len(of) for of in found])
    kept.parent.mkdir(parents=True, exist_ok=True)
    np.savez(kept, states=np.stack([np.frombuffer(s, dtype=np.uint8) for s in states]), game=game, ruleset=setup.hash.hex())
    return states, game


UNSEEN = 30.0
"""Seconds. A jungler walks across the map in this time, so one that was not seen for so long can be anywhere."""


def jungler_unseen(setup: rift.RiftSetup, states: Sequence[bytes]) -> np.ndarray:
    """Whether our team has not seen their jungler for `UNSEEN`. The scenes put it somewhere, and an older sighting that
    contradicts the place would tell the player something false."""
    out = []
    for first in range(0, len(states), 256):
        some = list(states[first : first + 256])
        env = rift.RiftVecEnv(setup, len(some), decision_interval=30, threads=THREADS, starts=some, lengths=[60] * len(some))
        env.reset()
        row = env.obs[:, OUR_MID, CHAMPIONS_AT : CHAMPIONS_AT + 130].reshape(-1, 10, 13)[:, THEIR_JUNGLE]
        out.append((row[:, 3] == 0) & ((row[:, 4] == 0) | (row[:, 7] * 60.0 >= UNSEEN)))
    return np.concatenate(out)


def bench(scenario: Scenario, games: int = GAMES, first: int = FIRST) -> Bench:
    """The rules, and the moments that fit the scenario. A wave starts every 30 s, and steps of 24 and 6 s meet it in five phases."""
    setup, (start, end) = rift.load_setup(V2 / "data"), scenario.minutes
    states, game = bank(setup, scenario.minutes, 0.1 if end - start < 2 else 0.4, games, first)

    def fits(state: bytes) -> bool:
        at = RiftGame(setup, 1)
        at.restore(state)
        return scenario.fits(Now(at, 0))

    keep = np.array([fits(state) for state in states]) & jungler_unseen(setup, states)
    return Bench(setup, [state for state, good in zip(states, keep, strict=True) if good], game[keep])


# ------------------------------------------------------------------------------------------------ setting a scene


def put(setup: rift.RiftSetup, rng: np.random.Generator, places: Mapping[int, Place], spread: float = 100.0) -> list[RiftCommand]:
    out = []
    for seat, place in places.items():
        x, y = setup.nearest_open(*(np.array(place) + rng.uniform(-spread, spread, 2)))
        out.append(RiftCommand(RiftTag.PLACE_CHAMPION, seat // 5, seat % 5, x=x, y=y))
    return out


def outfit(game: RiftGame, seats: Sequence[int], gold: Mapping[int, int] | None = None, levels: Mapping[int, int] | None = None) -> None:
    """Sends seats to their fountain for 1.3 s. They spend what they have and what they are given here, so that a purse afterwards is what the scene says."""
    levels, gold, rows = levels or {}, gold or {}, game.champions()
    commands = []
    for seat in seats:
        x, y = game.setup.fountains[seat // 5]
        commands.append(RiftCommand(RiftTag.PLACE_CHAMPION, seat // 5, seat % 5, x=x, y=y))
        commands += purse(seat, gold.get(seat, 0))
    game.step(commands)
    more = [RiftCommand(RiftTag.SET_CHAMPION_LEVEL, s // 5, s % 5, amount=min(int(rows[s, CHAMPION["level"]]) + up, 18)) for s, up in levels.items() if up]
    if more:
        game.step(more)
    jobs: list[Job | None] = [HOME if seat in seats else None for seat in range(10)]
    game.play(40, jobs, styles=(Style.REACTIVE, Style.REACTIVE))


STRONGER = (1, 1200)
"""What being stronger means here for each champion: a level and the items for so much gold. For four of them it is a lead of 4,800 gold and four levels."""


def edges(*sides: tuple[Sequence[int], Sequence[int], int], stronger: tuple[int, int] = STRONGER) -> dict[str, dict[int, int]]:
    """Gold and levels for `outfit`. Each side is (our seats, theirs, +1 when ours are the stronger ones, -1 when theirs are, 0 for neither)."""
    better = [s for ours, theirs, side in sides for s in (ours if side > 0 else theirs if side < 0 else ())]
    return {"gold": {s: stronger[1] for s in better}, "levels": {s: stronger[0] for s in better}}


STANDARD = {OUR_TOP: (TOP, 0.44), OUR_MID: (MID, 0.44), OUR_CARRY: (BOT, 0.44), OUR_SUPPORT: (BOT, 0.445), THEIR_TOP: (TOP, 0.52), THEIR_MID: (MID, 0.52), THEIR_CARRY: (BOT, 0.52), THEIR_SUPPORT: (BOT, 0.515)}
"""Where laners stand when a scene says nothing else, as a lane and a share of the way from our end. The outer towers are at 0.37 and 0.59."""


def in_lanes(setup: rift.RiftSetup, **changed: Place) -> dict[int, Place]:
    """Places of all ten: laners on both sides of the middle, junglers at their red camps. `changed` names seats by the words of this file, such as THEIR_MID."""
    places = {seat: lane_of(setup, lane).place(share) for seat, (lane, share) in STANDARD.items()}
    places |= {OUR_JUNGLE: setup.camps[CAMP["red"]], THEIR_JUNGLE: setup.camps[CAMP["red_side_red"]]}
    return places | {globals()[name]: place for name, place in changed.items()}


def show(game: RiftGame, seat: int) -> bool:
    """Lets the other team see a champion for a moment: a teammate is carried there for a third of a second and back, and keeps its HP.
    The engine looks who sees whom only every few ticks (VISION_EVERY).
    Nobody is shown at the own fountain, which kills every visitor."""
    other, rows = 1 - seat // 5, game.champions()
    place, back = rows[seat, [CHAMPION["x"], CHAMPION["y"]]], rows[5 * other, [CHAMPION["x"], CHAMPION["y"]]]
    if np.hypot(*(place - np.array(game.setup.fountains[seat // 5]))) < 2600.0:
        return False
    x, y = game.setup.nearest_open(float(place[0]) + 300.0, float(place[1]))
    game.step([RiftCommand(RiftTag.PLACE_CHAMPION, other, 0, x=x, y=y)], 10)
    game.step([RiftCommand(RiftTag.PLACE_CHAMPION, other, 0, x=float(back[0]), y=float(back[1])), RiftCommand(RiftTag.SET_HP, other, 0, amount=int(rows[5 * other, CHAMPION["hp"]] * 100))])
    return True


def health(game: RiftGame, shares: Mapping[int, float]) -> list[RiftCommand]:
    """For those who live. In a scene that plays a few seconds first, somebody can be dead by now."""
    rows = game.champions()
    return [RiftCommand(RiftTag.SET_HP, seat // 5, seat % 5, amount=int(rows[seat, CHAMPION["max_hp"]] * share * 100)) for seat, share in shares.items() if rows[seat, CHAMPION["alive"]] > 0]


def purse(seat: int, gold: int) -> list[RiftCommand]:
    return [RiftCommand(RiftTag.GIVE_GOLD, seat // 5, seat % 5, amount=gold * 100)] if gold > 0 else []


MANA_AT, CHAMPION_SIZE = 96 + 80, 108
"""Where the mana of seat 0 stands in a snapshot (rift_state.hpp, state.hpp), and the distance to the next seat."""


def with_mana(game: RiftGame, shares: Mapping[int, float]) -> None:
    rows, state = game.champions(), bytearray(game.snapshot())
    for seat, share in shares.items():
        at = MANA_AT + seat * CHAMPION_SIZE
        if struct.unpack_from("<i", state, at)[0] != round(rows[seat, CHAMPION["mana"]] * 100):
            raise RuntimeError("the mana does not stand where this program looks for it")
        struct.pack_into("<i", state, at, int(rows[seat, CHAMPION["max_mana"]] * share * 100))
    game.restore(bytes(state))


def lay(game: RiftGame, team: int, spots: Sequence[Place]) -> int:
    """Wards of a team at these places. Teammates are carried there and back, whoever has a charge. Returns how many stand."""
    done = 0
    for x, y in spots:
        x, y = game.setup.nearest_open(x, y)
        for i in (4, 0, 3, 2, 1):
            back = game.champions()[5 * team + i, [CHAMPION["x"], CHAMPION["y"]]]
            game.step([RiftCommand(RiftTag.PLACE_CHAMPION, team, i, x=x, y=y)])
            try:
                game.step([RiftCommand(RiftTag.PLACE_WARD, team, i, x=x, y=y)])
                laid = True
            except ValueError:
                laid = False
            game.step([RiftCommand(RiftTag.PLACE_CHAMPION, team, i, x=float(back[0]), y=float(back[1]))])
            if laid:
                done += 1
                break
    return done


# ------------------------------------------------------------------------------------------------ what plans are made of


class Lane:
    """Progress along a lane, from 0 at our end to 1 at theirs."""

    def __init__(self, setup: rift.RiftSetup, lane: int) -> None:
        path = np.array(setup.lane_path(0, lane))
        lengths = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
        fine = np.linspace(0.0, lengths[-1], 400)
        self.points = np.stack([np.interp(fine, lengths, path[:, k]) for k in (0, 1)], axis=1)
        self.lane = lane
        self.our_tower, self.their_tower = (float(self.of(np.array([setup.structures(team)[lane * 3]]))[0]) for team in (0, 1))

    def of(self, places: np.ndarray) -> np.ndarray:
        return np.hypot(*(places[:, None] - self.points[None]).transpose(2, 0, 1)).argmin(1) / (len(self.points) - 1)

    def place(self, share: float) -> Place:
        x, y = self.points[round(share * (len(self.points) - 1))]
        return float(x), float(y)

    def fronts(self, minions: np.ndarray) -> tuple[float, float]:
        """How far our foremost minion of this lane is, 0 without one, and how far theirs has come, 1 without one."""
        ours, theirs = (minions[(minions[:, 0] == team) & (minions[:, 1] == self.lane)][:, 3:5] for team in (0, 1))
        return float(self.of(ours).max()) if len(ours) else 0.0, float(self.of(theirs).min()) if len(theirs) else 1.0


_LANES: dict[tuple[bytes, int], Lane] = {}


def lane_of(setup: rift.RiftSetup, lane: int) -> Lane:
    key = (setup.hash, lane)
    if key not in _LANES:
        _LANES[key] = Lane(setup, lane)
    return _LANES[key]


def crashed(lane: int, team: int = 0) -> Until:
    """The team's wave is at the enemy's outer tower, and no enemy minion stands before it."""
    def until(now: Now, seat: int) -> bool:
        way = lane_of(now.setup, lane)
        ours, theirs = way.fronts(now.minions)
        if team == 0:
            return ours > way.their_tower - 0.06 and theirs > way.their_tower - 0.04
        return theirs < way.our_tower + 0.06 and ours < way.our_tower + 0.04
    return until


def held_off(lane: int, team: int) -> Until:
    """No minion of the other team stands on this team's half of the lane."""
    def until(now: Now, seat: int) -> bool:
        way = lane_of(now.setup, lane)
        (ours, theirs), middle = way.fronts(now.minions), (way.our_tower + way.their_tower) / 2.0
        return theirs > middle if team == 0 else ours < middle
    return until


def at_home(now: Now, seat: int) -> bool:
    return now.apart(seat, now.setup.fountains[seat // 5]) < 1000.0 and now.health(seat) > 0.9 and now.mana(seat) > 0.9


def gone(camp: int) -> Until:
    """An own camp has nothing in it and nothing comes within 20 s. For camps whose state the team knows."""
    return lambda now, seat: bool(now.camps[camp, 0] == 0 and not 0 < now.camps[camp, 2] < 20.0)


def found_empty(camp: int) -> Until:
    """The champion stands at the camp and nothing is in it. From farther away nobody can tell, so the plan goes there first."""
    return lambda now, seat: bool(now.apart(seat, now.setup.camps[camp]) < 900.0 and now.camps[camp, 0] == 0)


def contest(camp: int, leaves_below: float = 0.5) -> Act:
    """Goes for a camp and minds the enemies there: turns on them when its group is not weaker, leaves when it is much weaker, and otherwise takes the camp.

    It says once more what `answer_at_objectives` of the reactive script does. That function changes only the script's own jobs,
    and a champion with an order would go on hitting the dragon while it is shot at (macro_results.md section 5).
    With `leaves_below` 0 it never leaves by this rule. The hand below still retreats when it is close to an enemy and far weaker.
    """
    def act(now: Now, seat: int) -> Job:
        team, pit = seat // 5, now.setup.camps[camp]
        foes = [f for f in now.near(1 - team, pit, 1900.0) if now.seen(f)]
        if not foes or now.apart(seat, pit) > 1700.0:
            return (Task.CLEAR, camp, 0.0, 0.0)
        ours, theirs = now.force(now.near(team, pit, 1700.0)), now.force(foes)
        if ours >= 0.8 * theirs:
            return hunt(min(foes, key=lambda f: now.apart(f, pit)) % 5)
        if ours < leaves_below * theirs:
            return away(now, team)
        return (Task.CLEAR, camp, 0.0, 0.0)
    return act


def taken(camp: int) -> Until:
    """The dragon has been killed and no enemy in sight is left at the pit. The time until it returns tells a killed one from one that has not come yet."""
    def until(now: Now, seat: int) -> bool:
        pit = now.setup.camps[camp]
        return bool(now.camps[camp, 0] == 0 and now.camps[camp, 2] > 150.0) and not any(now.seen(f) for f in now.near(1 - seat // 5, pit, 1900.0))
    return until


def away(now: Now, team: int) -> Job:
    """Walks towards the own base, and does not recall."""
    x, y = now.setup.fountains[team]
    return (Task.GUARD, 0, x, y)


class Lookout:
    """Where the two of their bottom lane are, as far as our team can tell: those in sight, and those it lost in the last seconds.

    A rule for one of our seats asks this and never the true places. At the decision itself both count as just seen,
    because the lanes face each other then. It has to look every second from there on, also while the seat does something else (`during`)."""

    KEEPS = 10
    """Seconds. Whoever steps back behind the own tower is out of sight for a moment and has not left. Whoever walks home has."""

    def __init__(self) -> None:
        self.last: dict[int, tuple[int, Place, float]] = {}

    def look(self, now: Now) -> dict[int, tuple[Place, float]]:
        """For each of the two that is thought to be near the bottom lane its place and its HP."""
        for seat in (THEIR_CARRY, THEIR_SUPPORT):
            if now.seen(seat) or (now.second == 0 and now.alive[seat]):
                self.last[seat] = (now.second, now.places[seat], float(now.rows[seat, CHAMPION["hp"]]))
        middle = lane_of(now.setup, BOT).place(0.49)
        return {seat: (place, hp) for seat, (at, place, hp) in self.last.items() if now.alive[seat] and now.second - at <= self.KEEPS and np.hypot(place[0] - middle[0], place[1] - middle[1]) < 4500.0}

    def during(self, job: Job) -> Act:
        def act(now: Now, seat: int) -> Job:
            self.look(now)
            return job
        return act

    def weaker(self, now: Now) -> int | None:
        """The one that is easier to kill."""
        there = self.look(now)
        return min(there, key=lambda seat: there[seat][1]) if there else None


def dead(seat: int) -> Until:
    return lambda now, _: not now.alive[seat]


def any_of(*rules: Until) -> Until:
    return lambda now, seat: any(rule(now, seat) for rule in rules)
