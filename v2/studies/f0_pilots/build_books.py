"""Builds the start books of pilots P1a, P1b and P1c (docs/v2/f0_pilots.md sections 10.2 to 10.4).

    "$LANESIM_PY" v2/studies/f0_pilots/build_books.py                 # into runs/v2/f0_pilots/books
    "$LANESIM_PY" v2/studies/f0_pilots/build_books.py --smoke --out DIR

Each pilot gets a training book and two held-out books, one to stop a run by and one for
the final reading. No two books of a pilot share a start.

P1a, `p1a_one_*`: the champion at the middle of the lane and one damaged enemy minion,
before the first wave. `p1a_two_*` adds a healthy minion, nearer to the champion in half
of the scenes and farther in the other half, so the damaged one is the second row of the
unit head or the first. Every start is played through the learning environment by an
agent that gives one Attack order on the damaged minion's row and then only Continue. A
start is kept when that pays the minion's gold in an episode `VERIFY_MARGIN_TICKS` shorter
than the pilot's, and for two minions also when the same order on the other row pays
nothing. The others are dropped and counted. A two-minion book then drops scenes of the
more frequent kind until each row is the damaged one equally often, and it is refused when
an agent that always attacks the same row takes the gold in more than `FIXED_ROW_BOUND`
of its starts.

Beside every book goes `<name>_mirror.book`: the same starts with the two teams exchanged.
A scripted controller can sit only at seat 1, and the mirror book puts it where the agent
is in the book itself (`lanesim.rl.evaluate --mirror-book`). The builder checks that seat
1 of each mirrored start is shown exactly what seat 0 of the start is shown.

P1b, `p1b_*`: two waves that already fight, saved from a game without champions at
several moments after contact, with the champion then placed at a random point near the
front. The placement is random so that the book does not choose a good spot for the agent.
Every book draws from the same waves, so the splits do not differ by game time. They
differ by the moment after contact and by the placement.

P1c, `p1c_*`: ten minutes of the whole lane. Half of the training entries are the standard
start at 0:00 and the other half are the training starts of P1b. The held-out books save
the empty lane at moments before the first waves meet, with the champion at a random point
of its own half, so neither holds a start that was trained on.
"""

import argparse
import math
from pathlib import Path

import numpy as np

import lanesim
from lanesim import MinionKind, start_book
from lanesim.rl import evaluate
from lanesim.rl.ppo import Config

from common import FIELD, KIND_NAMES, REPOSITORY, RULES, RULESET_PATH, VALUES, reach

P1A_EPISODE_TICKS = 150
P1B_EPISODE_TICKS = 1200
P1C_EPISODE_TICKS = 18000
VERIFY_MARGIN_TICKS = 12
KINDS = (MinionKind.MELEE, MinionKind.CASTER, MinionKind.SIEGE)
# A level-1 champion's attack takes 54 HP from a minion without armor: up to 54 is one attack, up to 108 two.
# Distances are between centres. Those above 1 are from the champion, the others are added to the reach.
P1A_GRIDS = {
    "training": {"hp": (20, 40, 54, 60, 80, 108), "inside": (300, 450, 600), "beyond": (50, 120, 200), "angles": (0, 90, -90)},
    "held_out_stopping": {"hp": (30, 47, 70, 95), "inside": (375, 525), "beyond": (85, 160), "angles": (45, -45, 135)},
    "held_out_final": {"hp": (25, 50, 65, 100), "inside": (340, 560), "beyond": (30, 180), "angles": (30, -60, -135)},
}
P1A_SMOKE_GRIDS = {
    "training": {"hp": (40, 80), "inside": (450,), "beyond": (120,), "angles": (0, 90)},
    "held_out_stopping": {"hp": (30, 70), "inside": (375,), "beyond": (85,), "angles": (45, 135)},
    "held_out_final": {"hp": (50, 100), "inside": (340,), "beyond": (180,), "angles": (30, -135)},
}
# An agent that always attacks one row of the unit head may take the gold in at most this share of a two-minion book.
FIXED_ROW_BOUND = 0.55
# Where the healthy minion of a two-minion scene stands, as a share of the damaged minion's distance.
HEALTHY_NEARER, HEALTHY_FARTHER = 0.6, 1.4
# Every P1b book is saved from these waves. Per book: the ticks after a wave first loses HP
# at which it is saved, the placements per saved moment and the seed of the placements.
# Each held-out book has one moment early in the fight and one late in it, so that it covers
# the same stretch of a fight as the training book.
P1B_WAVES = (1, 2, 3, 4, 5, 6, 7, 8, 9)
P1B_PLANS = {
    "training": {"ticks_after_contact": (60, 180, 300, 420), "placements": 3, "seed": 101},
    "held_out_stopping": {"ticks_after_contact": (120, 360), "placements": 3, "seed": 102},
    "held_out_final": {"ticks_after_contact": (150, 390), "placements": 3, "seed": 103},
}
# The held-out books of P1c: the ticks of the game at which the lane is saved, all before the first waves meet.
P1C_PLANS = {
    "held_out_stopping": {"ticks": (150, 600, 1050, 1500), "placements": 8, "seed": 202},
    "held_out_final": {"ticks": (375, 825, 1275, 1425), "placements": 8, "seed": 203},
}


def point(distance: float, angle_degrees: float) -> tuple[float, float]:
    """A point at this distance from the lane's middle. 0 degrees is toward the enemy base.

    A point that would lie outside the lane is moved along the lane's edge to the same distance.
    """
    edge = VALUES["lane.half_width"] - 40.0
    x = distance * math.cos(math.radians(angle_degrees))
    y = distance * math.sin(math.radians(angle_degrees))
    if abs(y) > edge:
        y = math.copysign(edge, y)
        x = math.copysign(math.sqrt(distance * distance - edge * edge), x if abs(x) > 1.0e-6 else 1.0)
    return x, y


def p1a_scene(kind: MinionKind, hp: int, distance: float, angle: float, healthy: float | None, mirrored: bool = False) -> tuple[bytes, dict]:
    """The scene for the champion of team 0, or with `mirrored` the same scene for the champion of team 1.

    `healthy` puts a second, undamaged minion at that share of the damaged minion's distance, or none.
    """
    game = lanesim.Game(RULES)
    team, side = (1, -1.0) if mirrored else (0, 1.0)
    x, y = point(distance, angle)
    commands = [lanesim.place_champion(team, 0.0, 0.0), lanesim.place_minion(1 - team, kind, side * x, side * y)]
    if healthy is not None:
        other_x, other_y = point(healthy * distance, angle + 20.0)
        commands.append(lanesim.place_minion(1 - team, MinionKind.MELEE, side * other_x, side * other_y))
    game.step(commands, 1)
    minions = game.minions()
    damaged = minions[np.hypot(minions["x"] - side * x, minions["y"] - side * y).argmin()]
    game.step([lanesim.damage_minion(1 - team, int(damaged["serial"]), int(damaged["hp"]) - hp * lanesim.HP_SCALE)], 1)
    row = {"kind": KIND_NAMES[kind], "hp": hp, "distance": distance, "angle": angle, "x": round(x, 1), "y": round(y, 1),
           "minions": 1 if healthy is None else 2, "damaged_row": 1 if healthy is not None and healthy < 1.0 else 0}
    return game.snapshot(), row


class AttackOnce:
    """Seat 0 gives one Attack order on one row of the unit head at its first decision, and then only Continue."""

    def __init__(self, unit_row: int):
        self.unit_row = unit_row
        self.first = True

    def act(self, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
        actions = np.zeros((len(obs), 4), dtype=np.int32)
        if self.first:
            actions[:, 0] = int(lanesim.Verb.ATTACK)
            actions[:, 3] = self.unit_row
            self.first = False
        return actions


def gold_of_attack(snapshots: list[bytes], unit_row: int) -> np.ndarray:
    """What one Attack order on this row earns from each start, in a slightly shortened episode, through the environment."""
    cfg = Config(ruleset=str(RULESET_PATH), episode_ticks=P1A_EPISODE_TICKS - VERIFY_MARGIN_TICKS)
    book = start_book.StartBook("verify", "training", [{}] * len(snapshots), snapshots)
    env = evaluate.build_env(RULES, cfg, book, None, seed=0, threads=1)
    played = evaluate.play(env, AttackOnce(unit_row), cfg.episode_ticks, "STILL", timed=False)
    if not (played.ends == int(lanesim.EpisodeEnd.TRUNCATED)).all():
        raise RuntimeError("a P1a scene failed in the engine")
    return played.final[:, 0, FIELD["gold"]]


def mirror_of(book: start_book.StartBook, snapshots: list[bytes]) -> start_book.StartBook:
    """The book of the mirrored starts, after checking that they are shown to seat 1 as the book's own are to seat 0."""
    cfg = Config(ruleset=str(RULESET_PATH))
    mirror = start_book.StartBook(book.name + "_mirror", book.split, book.table, snapshots, {**book.about, "mirror_of": book.name})
    seen = evaluate.build_env(RULES, cfg, book, None, seed=0, threads=1).obs[:, 0]
    seen_in_mirror = evaluate.build_env(RULES, cfg, mirror, None, seed=0, threads=1).obs[:, 1]
    if not np.array_equal(seen, seen_in_mirror):
        raise RuntimeError(f"{mirror.name} is not the mirror of {book.name}")
    return mirror


def p1a_book(split: str, grid: dict, second_minion: bool) -> tuple[start_book.StartBook, start_book.StartBook, int]:
    scenes = []
    for kind in KINDS:
        distances = [*grid["inside"], *(reach(kind) + beyond for beyond in grid["beyond"])]
        for hp in grid["hp"]:
            for distance in distances:
                for angle in grid["angles"]:
                    scenes.append((kind, hp, distance, angle))
    snapshots, mirrored, rows = [], [], []
    for index, scene in enumerate(scenes):
        # Every second scene has the healthy minion nearer, so neither row of the unit head is the damaged one more often.
        healthy = None if not second_minion else (HEALTHY_NEARER if index % 2 == 0 else HEALTHY_FARTHER)
        snapshot, row = p1a_scene(*scene, healthy)
        snapshots.append(snapshot)
        mirrored.append(p1a_scene(*scene, healthy, mirrored=True)[0])
        rows.append(row)
    damaged_row = np.array([row["damaged_row"] for row in rows])
    by_row = np.stack([gold_of_attack(snapshots, 0), gold_of_attack(snapshots, 1)]) if second_minion else gold_of_attack(snapshots, 0)[None]
    at = np.arange(len(rows))
    paid = by_row[damaged_row, at]
    keep = paid > 0
    if second_minion:
        keep &= by_row[1 - damaged_row, at] == 0
        # The verification drops more scenes of one kind than of the other. The larger kind then
        # gives up as many, evenly spread over the grid, so that each row is the damaged one equally often.
        kinds = [np.flatnonzero(keep & (damaged_row == choice)) for choice in (0, 1)]
        larger, surplus = max(kinds, key=len), abs(len(kinds[0]) - len(kinds[1]))
        keep[larger[np.linspace(0, len(larger) - 1, surplus).round().astype(int)]] = False
    for row, gold in zip(rows, paid):
        row["gold"] = float(gold)
    name = f"p1a_{'two' if second_minion else 'one'}_{split}"
    about = {"pilot": "P1a", "episode_ticks": P1A_EPISODE_TICKS, "verified": "one Attack order on the damaged minion's row pays its gold"}
    if second_minion:
        # What an agent scores that attacks the same row in every scene.
        fixed_row = {f"row {choice}": float((by_row[choice, keep] > 0).mean()) for choice in (0, 1)}
        if max(fixed_row.values()) > FIXED_ROW_BOUND:
            raise RuntimeError(f"{name} can be won without reading the rows: always attacking one row takes the gold in {fixed_row} of its starts")
        about["gold_share_of_a_fixed_row"] = fixed_row
    kept = start_book.StartBook(name, split, [row for row, ok in zip(rows, keep) if ok], [s for s, ok in zip(snapshots, keep) if ok], about)
    return kept, mirror_of(kept, [s for s, ok in zip(mirrored, keep) if ok]), int((~keep).sum())


def fighting_waves(waves: tuple[int, ...], ticks_after_contact: tuple[int, ...]) -> list[tuple[bytes, dict]]:
    """A game without champions at the lane, saved at these moments after each of these waves first loses HP."""
    game = lanesim.Game(RULES)
    interval = VALUES["waves.interval_ms"] * lanesim.TICKS_PER_SECOND // 1000
    first = VALUES["waves.first_spawn_ms"] * lanesim.TICKS_PER_SECOND // 1000
    spawn_ticks = {first + (wave - 1) * interval: wave for wave in range(1, max(waves) + 2)}
    # Per wave: the highest serial given out before it spawned. Its minions have the serials above that.
    older = {}
    in_contact = set()
    due = {}
    saved = []
    while len(saved) < len(waves) * len(ticks_after_contact):
        if game.tick in spawn_ticks:
            minions = game.minions()
            older[spawn_ticks[game.tick]] = int(minions["serial"].max()) if len(minions) else 0
        if game.step(ticks=1) != 1:
            raise RuntimeError("the game failed while the waves were fought out")
        minions = game.minions()
        for wave in waves:
            if wave in older and wave not in in_contact:
                own = minions[(minions["serial"] > older[wave]) & (minions["serial"] <= older.get(wave + 1, np.inf))]
                if (own["hp"] < own["max_hp"]).any():
                    in_contact.add(wave)
                    for after in ticks_after_contact:
                        if game.tick + after in due:
                            raise RuntimeError("two waves are due to be saved on the same tick")
                        due[game.tick + after] = (wave, after)
        if game.tick in due:
            wave, after = due[game.tick]
            row = {"wave": wave, "siege": bool((minions["kind"] == int(MinionKind.SIEGE)).any()), "ticks_after_contact": after,
                   "front_x": round(float(minions[minions["team"] == 0]["x"].max()), 1)}
            saved.append((game.snapshot(), row))
    return saved


def p1b_book(split: str, plan: dict, waves: tuple[int, ...]) -> tuple[start_book.StartBook, start_book.StartBook]:
    rng = np.random.default_rng(plan["seed"])
    snapshots, mirrored, rows = [], [], []
    for fight, row in fighting_waves(waves, plan["ticks_after_contact"]):
        for _ in range(plan["placements"]):
            x = row["front_x"] + float(rng.uniform(-700.0, 150.0))
            y = float(rng.uniform(-450.0, 450.0))
            game = lanesim.Game(RULES)
            # The waves fight without champions, so their state is its own mirror image.
            for into, command in ((snapshots, lanesim.place_champion(0, x, y)), (mirrored, lanesim.place_champion(1, -x, -y))):
                game.restore(fight)
                game.step([command], 1)
                into.append(game.snapshot())
            rows.append({**row, "tick": game.tick, "champion_x": round(x, 1), "champion_y": round(y, 1)})
    about = {"pilot": "P1b", "episode_ticks": P1B_EPISODE_TICKS, "waves": list(waves),
             "placement": "uniform, 700 behind to 150 ahead of the leading allied minion, 450 to each side"}
    book = start_book.StartBook(f"p1b_{split}", split, rows, snapshots, about)
    return book, mirror_of(book, mirrored)


def p1c_training_book(fights: tuple[start_book.StartBook, start_book.StartBook]) -> tuple[start_book.StartBook, start_book.StartBook]:
    """The standard start, once for every start of P1b's training book, and that book's starts."""
    book, mirror = fights
    standard = lanesim.Game(RULES).snapshot()
    rows = [{"from": "0:00", "tick": 0}] * len(book) + [{"from": book.name, **row} for row in book.table]
    about = {"pilot": "P1c", "episode_ticks": P1C_EPISODE_TICKS, "share_from_the_standard_start": 0.5}
    mixed = start_book.StartBook("p1c_training", "training", rows, [standard] * len(book) + book.snapshots, about)
    return mixed, mirror_of(mixed, [standard] * len(book) + mirror.snapshots)


def p1c_held_out_book(split: str, plan: dict) -> tuple[start_book.StartBook, start_book.StartBook]:
    rng = np.random.default_rng(plan["seed"])
    snapshots, mirrored, rows = [], [], []
    lane = lanesim.Game(RULES)
    for tick in plan["ticks"]:
        lane.step(ticks=tick - lane.tick)
        minions = lane.minions()
        if (minions["hp"] < minions["max_hp"]).any():
            raise RuntimeError(f"the waves have already met at tick {tick}")
        for _ in range(plan["placements"]):
            x, y = float(rng.uniform(-6000.0, 0.0)), float(rng.uniform(-450.0, 450.0))
            game = lanesim.Game(RULES)
            for into, command in ((snapshots, lanesim.place_champion(0, x, y)), (mirrored, lanesim.place_champion(1, -x, -y))):
                game.restore(lane.snapshot())
                game.step([command], 1)
                into.append(game.snapshot())
            rows.append({"saved_tick": tick, "tick": game.tick, "champion_x": round(x, 1), "champion_y": round(y, 1)})
    about = {"pilot": "P1c", "episode_ticks": P1C_EPISODE_TICKS, "placement": "uniform over the champion's own half, up to 6,000 from the middle, 450 to each side"}
    book = start_book.StartBook(f"p1c_{split}", split, rows, snapshots, about)
    return book, mirror_of(book, mirrored)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(REPOSITORY / "runs" / "v2" / "f0_pilots" / "books"))
    parser.add_argument("--smoke", action="store_true", help="a few starts per book, to check that the builder runs")
    args = parser.parse_args()
    out = Path(args.out)

    books = []
    for split, grid in (P1A_SMOKE_GRIDS if args.smoke else P1A_GRIDS).items():
        for second_minion in (False, True):
            book, mirror, dropped = p1a_book(split, grid, second_minion)
            books += [(book, dropped), (mirror, 0)]
    for split, plan in P1B_PLANS.items():
        if args.smoke:
            plan = {"ticks_after_contact": plan["ticks_after_contact"][:1], "placements": 2, "seed": plan["seed"]}
        pair = p1b_book(split, plan, P1B_WAVES[:1] if args.smoke else P1B_WAVES)
        books += [(book, 0) for book in pair]
        if split == "training":
            books += [(book, 0) for book in p1c_training_book(pair)]
    for split, plan in P1C_PLANS.items():
        books += [(book, 0) for book in p1c_held_out_book(split, {**plan, "placements": 1} if args.smoke else plan)]

    for book, dropped in books:
        start_book.write(out / f"{book.name}.book", book, RULES)
        fixed_row = book.about.get("gold_share_of_a_fixed_row")
        print(f"{book.name}: {len(book)} starts" + (f", {dropped} dropped" if dropped else "")
              + (f", a fixed row takes the gold in {fixed_row}" if fixed_row else ""))
    for pilot in ("p1a_one", "p1a_two", "p1b"):
        starts = [snapshot for book, _ in books if book.name.startswith(pilot) for snapshot in book.snapshots]
        if len(set(starts)) != len(starts):
            raise RuntimeError(f"two books of {pilot} share a start")
    of_p1c = {book.name: set(book.snapshots) for book, _ in books if book.name.startswith("p1c_")}
    for name, starts in of_p1c.items():
        if any(starts & others for other, others in of_p1c.items() if other != name and "held_out" in name + other and "mirror" not in name + other):
            raise RuntimeError(f"{name} shares a start with another book of P1c")
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
