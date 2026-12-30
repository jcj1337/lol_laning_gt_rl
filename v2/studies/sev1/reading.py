"""What a book says: measures, claims and their tests, and what a player gains by looking at the circumstances (docs/v2/sev1.md section 2).

A measure is what changed between the decision and a later second. Nothing here adds gold, XP, dragons and
towers up. A `Claim` was written down before any value was computed: a hypothesis of the assignment as a
difference of two plans, or as a difference of such differences between two kinds of scenes.

Scenes that begin from one scripted game are not independent, so every interval counts games and not scenes.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from playout import NEAR, C, Book, Scenario, T


@dataclass(frozen=True)
class Claim:
    code: str
    says: str
    plan: str
    over: str
    """The claim is about how much `plan` gains over this plan."""
    where: Mapping[str, tuple] = field(default_factory=dict)
    """The scenes that count: for each named circumstance the levels that are let in."""
    against: Mapping[str, tuple] | None = None
    """When given, the claim is that the gain is greater in `where` than in these scenes."""
    measure: str = "gold"
    second: int = 300
    sign: int = 1
    """-1 when the claim says that the difference is below zero."""
    found: bool = False
    """The exploratory book suggested it, so that book is no evidence for it. The others were written before any value was computed."""


# ------------------------------------------------------------------------------------------------ measures

Values = np.ndarray


def _team(book: Book, name: str) -> Values:
    """Ours minus theirs of a sum over champions, for every mark."""
    of = book.champions[..., C[name]]
    return of[..., :5].sum(-1) - of[..., 5:].sum(-1)


def _own(name: str) -> Callable[[Book, int], Values]:
    return lambda book, seat: book.champions[..., seat, C[name]]


def _teams(name: str, theirs: int = -1, ours: int = 1) -> Callable[[Book, int], Values]:
    return lambda book, seat: ours * book.teams[..., 0, T[name]] + theirs * book.teams[..., 1, T[name]]


def _towers(book: Book, seat: int) -> Values:
    """Outer and inner towers, a damaged one by the share of its HP that is left."""
    hp = book.teams[..., T["outer_hp"]] + book.teams[..., T["inner_hp"]]
    return hp[..., 0] - hp[..., 1]


MEASURES: dict[str, Callable[[Book, int], Values]] = {
    "gold": lambda book, seat: _team(book, "gold"),
    "xp": lambda book, seat: _team(book, "xp"),
    "own gold": _own("gold"),
    "own xp": _own("xp"),
    "own minions": _own("creep_score"),
    "own deaths": _own("deaths"),
    "own kills": _own("kills"),
    "gold from minions": lambda book, seat: _team(book, "gold_minions"),
    "gold from monsters": lambda book, seat: _team(book, "gold_monsters"),
    "gold from champions": lambda book, seat: _team(book, "gold_kills") + _team(book, "gold_assists"),
    "gold from structures": lambda book, seat: _team(book, "gold_structures"),
    "our gold": lambda book, seat: book.champions[..., :5, C["gold"]].sum(-1),
    "their gold": lambda book, seat: book.champions[..., 5:, C["gold"]].sum(-1),
    "our monsters": lambda book, seat: book.champions[..., :5, C["gold_monsters"]].sum(-1),
    "their monsters": lambda book, seat: book.champions[..., 5:, C["gold_monsters"]].sum(-1),
    "kills": _teams("kills"),
    "our deaths": _teams("kills", 1, 0),
    "their deaths": _teams("kills", 0, 1),
    "dragons": _teams("dragons"),
    "our dragons": _teams("dragons", 0),
    "their dragons": _teams("dragons", 1, 0),
    "towers": _towers,
}
"""Ours minus theirs, except where the name says whose. What each one counts since the decision."""

SMALL = {"gold": 100.0, "xp": 150.0, "own gold": 50.0, "own xp": 75.0, "own minions": 1.0, "own deaths": 0.05, "own kills": 0.05, "dragons": 0.05, "our dragons": 0.05, "their dragons": 0.05, "kills": 0.1, "towers": 0.1, "their deaths": 0.05, "our monsters": 40.0, "their monsters": 40.0, "gold from monsters": 40.0}
"""A difference is called negligible when its whole interval is smaller than this. 100 gold is a third of a kill (`assumed`)."""


def gained(book: Book, seat: int, measure: str, second: int) -> Values:
    """(scenes, plans, futures): how much a measure changed from the decision to this second."""
    if measure == "advantage":  # living champions near the site, ours minus theirs, on average over the seconds until then
        near = book.near[..., : second + 1, :].astype(np.float32)
        return (near[..., 0] - near[..., 1]).mean(-1)
    values = MEASURES[measure](book, seat)
    return values[..., book.at(second)] - values[..., book.at(0)]


def arrival(book: Book, seats: Sequence[int]) -> np.ndarray:
    """(scenes, plans, futures, seats): the first second at which each seat is near the site, infinite when it never is."""
    there = book.way[..., list(seats)] <= NEAR
    return np.where(there.any(-2), there.argmax(-2), np.inf)


# ------------------------------------------------------------------------------------------------ differences and their intervals


def let_in(book: Book, where: Mapping[str, tuple]) -> np.ndarray:
    return np.array([all(s[name] in levels for name, levels in where.items()) for s in book.scenes], dtype=bool)


def lead(book: Book, seat: int, measure: str, second: int, plan: str, over: str) -> np.ndarray:
    """For each scene how much more `plan` gains than `over` in the same futures."""
    values = gained(book, seat, measure, second).mean(2)
    return values[:, book.plans.index(plan)] - values[:, book.plans.index(over)]


@dataclass(frozen=True)
class Estimate:
    value: float
    error: float
    scenes: int
    games: int

    def reach(self, z: float = 1.98) -> tuple[float, float]:
        return self.value - z * self.error, self.value + z * self.error


def estimate(values: np.ndarray, game: np.ndarray, where: np.ndarray | None = None, against: np.ndarray | None = None) -> Estimate:
    """The mean over scenes, or the difference of two means, with an error that takes each scripted game as one observation."""
    where = np.ones(len(values), dtype=bool) if where is None else where
    if where.sum() < 2 or (against is not None and against.sum() < 2):
        return Estimate(float("nan"), float("inf"), int(where.sum()), 0)
    pull = np.where(where, values - values[where].mean(), 0.0) / where.sum()
    value, used = values[where].mean(), where
    if against is not None:
        pull = pull - np.where(against, values - values[against].mean(), 0.0) / against.sum()
        value, used = value - values[against].mean(), where | against
    _, group = np.unique(game[used], return_inverse=True)
    sums = np.bincount(group, pull[used])
    count = len(sums)
    return Estimate(float(value), float(np.sqrt((sums**2).sum() * count / max(count - 1, 1))), int(used.sum()), count)


def verdict(of: Estimate, sign: int, small: float, z: float = 1.98) -> str:
    low, high = of.reach(z)
    if not np.isfinite(of.error):
        return "no scenes"
    tiny = max(abs(low), abs(high)) < small
    if sign * (low if sign > 0 else high) > 0:
        return "supported, but small" if tiny else "supported"
    if sign * (high if sign > 0 else low) < 0:
        return "contradicted, but small" if tiny else "contradicted"
    return "negligible" if tiny else "inconclusive"


def test(book: Book, seat: int, claim: Claim, game: np.ndarray) -> Estimate:
    """`game` is the scripted game of each scene of the book."""
    values = lead(book, seat, claim.measure, claim.second, claim.plan, claim.over)
    return estimate(values, game, let_in(book, claim.where), None if claim.against is None else let_in(book, claim.against))


def spread_by_game(values: np.ndarray, game: np.ndarray) -> float:
    """How many times the variance of a mean grows because scenes share games. The scenes divided by it are the effective number."""
    plain = values.var(ddof=1) / len(values)
    return max(estimate(values, game).error ** 2 / plain, 1.0) if plain > 0 else 1.0


# ------------------------------------------------------------------------------------------------ choosing by what is known

VIEWS: dict[str, tuple[str, ...]] = {"player": ("player",), "state": ("player", "state"), "orders": ("player", "state", "orders")}
"""Which circumstances a chooser may look at. `state` is perfect information about the present. `orders` adds what the enemies will do, which nobody can know."""


def features(book: Book, scenario: Scenario, view: str) -> tuple[np.ndarray, np.ndarray]:
    """What a rule may look at, as (single things, pairs of them).

    The single things are the levels of each circumstance that the view may know, the levels of the champions, and what the
    team sees of the enemies. The views `state` and `orders` get the true places and HP as well. The pairs are the products
    of the levels of two circumstances, for boundaries that depend on both."""
    columns: list[np.ndarray] = list(book.observed.T)
    groups = [[np.array([s[c.name] == level for s in book.scenes], dtype=float) for level in c.levels] for c in scenario.circumstances if c.known in VIEWS[view]]
    columns += [column for group in groups for column in group]
    start = book.champions[:, 0, 0, book.at(0)]  # the decision is the same for all plans and futures
    columns += [start[:, seat, C["level"]] - start[:, seat + 5, C["level"]] for seat in range(5)]
    if view != "player":
        columns += [start[:, seat, C[name]] / 1000.0 for seat in range(5, 10) for name in ("x", "y")]
        columns += [start[:, seat, C["hp"]] / start[:, seat, C["max_hp"]] for seat in range(5, 10)]
    pairs = [(a - a.mean()) * (b - b.mean()) for k, one in enumerate(groups) for other in groups[k + 1 :] for a in one for b in other]
    return np.stack(columns, axis=1), np.stack(pairs, axis=1)


@dataclass(frozen=True)
class Chosen:
    plan: np.ndarray
    """For each scene the plan that a rule fitted on other games chose."""
    fixed: np.ndarray
    """The plan that was best on average in those other games."""


STRENGTHS = (100.0, 300.0, 1000.0, 3000.0, 10_000.0, 1e9)
"""Penalties on the slopes. The last one leaves nothing but the averages, so a rule can always decide to ignore the scene."""
PAIRS = (0.0, 0.3, 1.0)
"""How much a pair of things counts beside a single one, 0 for not at all."""


def choose(leads: np.ndarray, known: tuple[np.ndarray, np.ndarray], game: np.ndarray, folds: int = 10) -> Chosen:
    """Linear rules with a penalty, one for each plan. Every scene is chosen for by rules that never saw its game.
    The penalty and the weight of the pairs are chosen inside the other games as well, by what the choices gain there."""
    x = np.concatenate([(part - part.mean(0)) / (part.std(0) + 1e-6) for part in known], axis=1)
    single = known[0].shape[1]
    names, group = np.unique(game, return_inverse=True)
    fold = np.random.default_rng(5).permutation(len(names))[group] % folds
    sums = [_Sums.of(x[fold == k], leads[fold == k]) for k in range(folds)]

    def predict(without: set[int], scenes: np.ndarray, option: tuple[float, float]) -> np.ndarray:
        weight, strength = option
        part = _Sums.together([sums[k] for k in range(folds) if k not in without])
        use = slice(None) if weight else slice(single)
        penalty = np.where(np.arange(x.shape[1]) < single, 1.0, 1.0 / max(weight, 1e-9))[use] * strength
        level = part.y / part.count
        slope = np.linalg.solve(part.xx[use, use] + np.diag(penalty), part.xy[use] - np.outer(part.x[use], level))
        return level + x[scenes][:, use] @ slope

    plan, fixed = np.zeros(len(leads), dtype=int), np.zeros(len(leads), dtype=int)
    options = [(weight, strength) for weight in PAIRS for strength in STRENGTHS]
    for k in range(folds):
        train = fold != k
        gains = []
        for option in options:
            picks = np.zeros(len(leads), dtype=int)
            for j in range(1, folds, 2):  # two of the other folds at a time
                pair = {(k + j) % folds, (k + j + 1) % folds} - {k}
                scenes = np.isin(fold, list(pair))
                picks[scenes] = predict({k} | pair, scenes, option).argmax(1)
            gains.append(leads[train, picks[train]].mean())
        plan[~train] = predict({k}, ~train, options[int(np.argmax(gains))]).argmax(1)
        fixed[~train] = leads[train].mean(0).argmax()
    return Chosen(plan, fixed)


@dataclass(frozen=True)
class _Sums:
    """All that a linear rule needs of some scenes. Sums of parts add up, so no fold is summed twice."""

    count: int
    x: np.ndarray
    y: np.ndarray
    xx: np.ndarray
    xy: np.ndarray

    @classmethod
    def of(cls, x: np.ndarray, y: np.ndarray) -> "_Sums":
        return cls(len(x), x.sum(0), y.sum(0), x.T @ x, x.T @ y)

    @classmethod
    def together(cls, parts: Sequence["_Sums"]) -> "_Sums":
        return cls(*(sum(getattr(p, name) for p in parts) for name in ("count", "x", "y", "xx", "xy")))


def worth_of_choosing(leads: np.ndarray, chosen: Chosen, game: np.ndarray) -> Estimate:
    """How much more the rule's plan gains than the best fixed plan, on scenes that neither was fitted on."""
    at = np.arange(len(leads))
    return estimate(leads[at, chosen.plan] - leads[at, chosen.fixed], game)


def worth_of_knowing(leads: np.ndarray, more: Chosen, less: Chosen, game: np.ndarray) -> Estimate:
    """How much more the rule gains that may look at more."""
    at = np.arange(len(leads))
    return estimate(leads[at, more.plan] - leads[at, less.plan], game)


def facts(book: Book, name: str) -> list[Any]:
    return [s[name] for s in book.scenes]
