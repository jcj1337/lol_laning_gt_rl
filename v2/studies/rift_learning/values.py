"""Values of every fixed plan on the scenes of MC1b or MC2, before anything is trained (docs/v2/mc1_mc2.md).

    "$LANESIM_PY" studies/rift_learning/values.py crossroads --look    # a few scenes, to see whether they work
    "$LANESIM_PY" studies/rift_learning/values.py crossroads           # the validation and the final book, some minutes
    "$LANESIM_PY" studies/rift_learning/values.py objective

A value is what our team gains on theirs in gold and XP from the scene on, 120 s that the plan leads and 180 s
of scripts after it. The final book is only written here. mc1b.py and mc2.py read it once, after training.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from crossroads import KEPT, V2, WINDOW, Scene, base_states, build, dragon_lead, draw_scene, own_worth, plans_of, play_all, shaken, team_lead
from learner import SECONDS, Chooser

from lanesim import rift
from lanesim.rift import Style

THEN = 180.0
MINUTES = {"crossroads": (4.5, 11.0), "objective": (6.0, 15.0)}
MEASURES = ("team", "own", "dragons", "deaths", "team at 120 s")


@dataclass(frozen=True)
class Cell:
    """A part of a book: scenes of one kind against one enemy."""

    name: str
    enemy: Style
    held: bool
    """Whether its combinations of circumstances are left out of training."""


CELLS = (Cell("like training", Style.REACTIVE, False), Cell("other scenes", Style.QUIET, True), Cell("other scenes, other enemy", Style.AGGRESSIVE, True))


def combination(s: Scene) -> tuple:
    """What a scene looks like in words. A fifth of the combinations never occur in training."""
    if s.kind == "crossroads":
        return s.stands, int(np.sign(s.wave)), s.camps[3] == 0, s.jungler, s.health < 0.5
    return s.stands == "home", int(np.sign(s.wave)), s.dragon, s.enemies, s.health < 0.5


def is_held(s: Scene) -> bool:
    text = repr(combination(s)).encode()
    return sum(b * 31**i for i, b in enumerate(text)) % 1_000_003 % 5 == 0


def draw_book(kind: str, held: bool, count: int, first: int, bases: int) -> list[Scene]:
    out, seed = [], first
    while len(out) < count:
        scene = draw_scene(kind, seed, bases)
        if is_held(scene) == held:
            out.append(scene)
        seed += 1
    return out


BOOKS = {"validation": (24, 3, 500_000), "final": (48, 4, 800_000)}
"""Scenes in each cell, displacements of each scene, and the first seed. Base games are numbered from the same seed."""


def book_states(setup: rift.RiftSetup, kind: str, name: str) -> dict[str, tuple[list[Scene], list[bytes]]]:
    count, times, first = BOOKS[name]
    bases = base_states(setup, first, 48, MINUTES[kind])
    out = {}
    with ThreadPoolExecutor(8) as pool:
        for n, cell in enumerate(CELLS):
            scenes = shaken(draw_book(kind, cell.held, count, first + 10_000 * n, len(bases)), times)
            out[cell.name] = scenes, list(pool.map(lambda s: build(setup, s, bases[s.base]), scenes))
    return out


def measure(setup: rift.RiftSetup, states: list[bytes], choosers: dict[str, object], enemy: Style, then: float = THEN) -> dict[str, np.ndarray]:
    """For each chooser an array (states, MEASURES) of what changed from the scene on."""
    out = {}
    at = int(WINDOW / SECONDS)
    for name, played in play_all(setup, states, choosers, enemy, then).items():
        team, own, dragons = team_lead(played.champions), own_worth(played.champions), dragon_lead(played.teams)
        deaths = played.champions[..., 2, rift.CHAMPION_FIELDS.index("deaths")]
        out[name] = np.stack([team[-1] - team[0], own[-1] - own[0], dragons[-1] - dragons[0], deaths[-1] - deaths[0], team[at] - team[0]], axis=1)
    return out


def plan_choosers(kind: str, count: int) -> dict[str, object]:
    out: dict[str, object] = {name: (lambda p=plan: p.chooser([float(WINDOW)] * count)) for name, plan in plans_of(kind).items()}
    script: Chooser = lambda obs, left, look: np.zeros(len(obs), dtype=int)
    return out | {"script": lambda: script}


def by_scene(values: np.ndarray, times: int) -> np.ndarray:
    """The mean over the displacements of each scene."""
    return values.reshape(-1, times, *values.shape[1:]).mean(1)


def look(setup: rift.RiftSetup, kind: str) -> None:
    bases = base_states(setup, 900_000, 12, MINUTES[kind])
    scenes = shaken(draw_book(kind, False, 24, 900_000, len(bases)), 2)
    states = [build(setup, s, bases[s.base]) for s in scenes]
    for enemy in (Style.QUIET, Style.REACTIVE):
        got = measure(setup, states, plan_choosers(kind, len(states)), enemy)
        team = np.stack([by_scene(v, 2)[:, 0] for v in got.values()])
        best = team.argmax(0)
        print(f"\nagainst {enemy.name}: spread between plans of one scene {team.std(0).mean():.0f}, between displacements {np.mean([v[:, 0].reshape(-1, 2).std(1, ddof=1).mean() for v in got.values()]):.0f}")
        for n, (name, v) in enumerate(got.items()):
            print(f"  {name:26s} team {v[:, 0].mean():+6.0f} ±{1.96 * by_scene(v, 2)[:, 0].std(ddof=1) / len(scenes) ** 0.5 * 2**0.5:4.0f}  own {v[:, 1].mean():5.0f}  dragons {v[:, 2].mean():+5.2f}  deaths {v[:, 3].mean():.2f}  best in {(best == n).sum()} of {team.shape[1]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=("crossroads", "objective"))
    parser.add_argument("--look", action="store_true")
    args = parser.parse_args()
    setup, began = rift.load_setup(V2 / "data"), time.perf_counter()
    if args.look:
        look(setup, args.kind)
        print(f"{time.perf_counter() - began:.0f} s")
        return
    KEPT.mkdir(parents=True, exist_ok=True)
    for book in BOOKS:
        kept = {}
        for name, (_, states) in book_states(setup, args.kind, book).items():
            enemy = next(c.enemy for c in CELLS if c.name == name)
            for plan, values in measure(setup, states, plan_choosers(args.kind, len(states)), enemy).items():
                kept[f"{name}|{plan}"] = values.astype(np.float32)
            print(f"{book}, {name}: {len(states)} states, {time.perf_counter() - began:.0f} s", flush=True)
        np.savez_compressed(KEPT / f"values_{args.kind}_{book}.npz", ruleset=setup.hash.hex(), **kept)


if __name__ == "__main__":
    main()
