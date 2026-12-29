"""Builds the start books of the self-play run (docs/v2/f0_selfplay.md section 3).

    "$LANESIM_PY" v2/studies/f0_selfplay/build_books.py               # into runs/v2/f0_selfplay/books
    "$LANESIM_PY" v2/studies/f0_selfplay/build_books.py --smoke --out DIR

`c_training`: a third of the starts at 0:00, a third in the empty lane before the first
waves meet, with each champion at a random point of its own half, and a third at two waves
that already fight, with both champions near the front. A fighting start is made uneven on
purpose: up to three minions taken from one side, levels that differ by up to one, and a
random share of HP for each champion.

`c_held_out_stopping` and `c_held_out_final`: the same three kinds, from other moments of a
fight and other random draws. Each start is followed by itself with the two teams
exchanged, so half of the starts favour each seat and an agent that is no better than its
opponent has an expected lead of zero. The starts at 0:00 differ only by the phases.

The final book is written and checked, and nothing plays it before formal validation.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

import lanesim
from lanesim import start_book
from lanesim.rl import evaluate
from lanesim.rl.ppo import Config

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "f0_pilots"))
from build_books import P1B_WAVES, fighting_waves  # noqa: E402
from common import REPOSITORY, RULES, RULESET_PATH, VALUES  # noqa: E402
from state_layout import STATE  # noqa: E402

EPISODE_TICKS = 18000
PLANS = {
    "training": {"seed": 301, "standard": 64, "empty": 64, "fights": 64, "ticks_after_contact": (30, 150, 270, 390), "empty_ticks": (150, 1500), "mirrored": False},
    "held_out_stopping": {"seed": 302, "standard": 2, "empty": 6, "fights": 12, "ticks_after_contact": (100, 340), "empty_ticks": (150, 1500), "mirrored": True},
    "held_out_final": {"seed": 303, "standard": 2, "empty": 6, "fights": 12, "ticks_after_contact": (200, 440), "empty_ticks": (150, 1500), "mirrored": True},
}


def with_hp(snapshot: bytes, shares: tuple[float, float]) -> bytes:
    """The state with each champion's HP at this share of its maximum. No command does this, so the bytes are edited and the engine checks them."""
    state = np.frombuffer(snapshot, dtype=STATE).copy()
    for team, share in enumerate(shares):
        state["champions"]["hp"][0, team] = max(int(state["champions"]["hp"][0, team] * share), 100)
    game = lanesim.Game(RULES)
    game.restore(state.tobytes())
    return game.snapshot()


def start(state: bytes, places: list[tuple[float, float]], levels: tuple[int, int], shares: tuple[float, float], taken: tuple[int, list[int]], mirrored: bool) -> bytes:
    """One start, or the same with the teams exchanged. `state` is a lane without champions, which is its own mirror image."""
    game = lanesim.Game(RULES)
    game.restore(state)
    commands = []
    for team in (0, 1):
        seat, side = (1 - team, -1.0) if mirrored else (team, 1.0)
        x, y = places[team]
        commands += [lanesim.place_champion(seat, side * x, side * y), lanesim.set_champion_level(seat, levels[team])]
    team, serials = taken
    commands += [lanesim.remove_minion(1 - team if mirrored else team, serial) for serial in serials]
    # The levels go first: a champion that is placed and given a level in one step is refused.
    game.step(commands[1::2][:2], 1)
    game.step(commands[0:4:2] + commands[4:], 1)
    return with_hp(game.snapshot(), (shares[1], shares[0]) if mirrored else shares)


def level_at(wave: int) -> int:
    """The level of a champion that got four fifths of the experience of the waves before this one."""
    xp = 0.8 * (wave - 1) * sum(3 * VALUES[f"{kind}.xp"] for kind in ("melee", "caster"))
    level, needed = 1, VALUES["champion.xp_first_level"]
    while xp >= needed:
        xp -= needed
        needed += VALUES["champion.xp_level_step"]
        level += 1
    return level


def book(split: str, plan: dict) -> start_book.StartBook:
    rng = np.random.default_rng(plan["seed"])
    entries = []  # (arguments of `start`, table row)
    standard = lanesim.Game(RULES).snapshot()
    lane = lanesim.Game(RULES)
    for tick in sorted(int(rng.integers(*plan["empty_ticks"])) for _ in range(plan["empty"])):
        lane.step(ticks=tick - lane.tick)
        minions = lane.minions()
        if (minions["hp"] < minions["max_hp"]).any():
            raise RuntimeError(f"the waves have already met at tick {tick}")
        places = [(side * float(rng.uniform(300.0, 6000.0)), float(rng.uniform(-450.0, 450.0))) for side in (-1.0, 1.0)]
        entries.append(((lane.snapshot(), places, (1, 1), (1.0, 1.0), (0, [])), {"from": "empty lane", "tick": tick}))
    fights = fighting_waves(P1B_WAVES, plan["ticks_after_contact"])
    chosen = rng.permutation(len(fights))
    for index in range(plan["fights"]):
        state, row = fights[chosen[index % len(chosen)]]
        game = lanesim.Game(RULES)
        game.restore(state)
        minions = game.minions()
        fronts = [float(minions[minions["team"] == 0]["x"].max()), float(minions[minions["team"] == 1]["x"].min())]
        places = [(fronts[team] + side * float(rng.uniform(-150.0, 700.0)), float(rng.uniform(-450.0, 450.0))) for team, side in ((0, -1.0), (1, 1.0))]
        base = level_at(row["wave"])
        levels = tuple(max(base + int(rng.integers(-1, 1)), 1) for _ in (0, 1))
        shares = tuple(round(float(rng.uniform(0.4, 1.0)), 3) for _ in (0, 1))
        team = int(rng.integers(0, 2))
        serials = minions[minions["team"] == team]["serial"]
        gone = [int(serial) for serial in rng.choice(serials, size=int(rng.integers(0, min(4, len(serials)))), replace=False)]
        entries.append(((state, places, levels, shares, (team, gone)),
                        {"from": "fight", **row, "levels": levels, "hp_shares": shares, "minions_taken": {"team": team, "count": len(gone)}}))

    table, snapshots = [], []
    for _ in range(plan["standard"]):
        for favoured in (("as is", "mirrored") if plan["mirrored"] else ("as is",)):
            table.append({"from": "0:00", "teams": favoured})
            snapshots.append(standard)
    for arguments, row in entries:
        for favoured in (("as is", "mirrored") if plan["mirrored"] else ("as is",)):
            table.append({**row, "teams": favoured})
            snapshots.append(start(*arguments, mirrored=favoured == "mirrored"))
    about = {"study": "f0_selfplay", "episode_ticks": EPISODE_TICKS}
    made = start_book.StartBook(f"c_{split}", split, table, snapshots, about)
    if plan["mirrored"]:
        obs = evaluate.build_env(RULES, Config(ruleset=str(RULESET_PATH), random_phases=False), made, None, seed=0, threads=1).obs
        if not (np.array_equal(obs[0::2, 0], obs[1::2, 1]) and np.array_equal(obs[0::2, 1], obs[1::2, 0])):
            raise RuntimeError(f"{made.name}: a start is not the mirror of the one before it")
    return made


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(REPOSITORY / "runs" / "v2" / "f0_selfplay" / "books"))
    parser.add_argument("--smoke", action="store_true", help="a few starts per book, to check that the builder runs")
    args = parser.parse_args()
    seen = {}
    for split, plan in PLANS.items():
        made = book(split, {**plan, "standard": 1, "empty": 1, "fights": 2} if args.smoke else plan)
        start_book.write(Path(args.out) / f"{made.name}.book", made, RULES)
        kinds = [row["from"] for row in made.table]
        print(f"{made.name}: {len(made)} starts, " + ", ".join(f"{kinds.count(kind)} {kind}" for kind in ("0:00", "empty lane", "fight")))
        for snapshot, row in zip(made.snapshots, made.table):
            if row["from"] != "0:00" and seen.setdefault(snapshot, split) != split:
                raise RuntimeError(f"{made.name} shares a start with {seen[snapshot]}")
    print(f"written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
