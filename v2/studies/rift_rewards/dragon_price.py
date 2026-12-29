"""What is a dragon worth in gold, when only the win counts (docs/v2/mc1_mc2.md, section 4)?

No score of ours sees the lasting bonus that a dragon leaves. So a learner that is paid gold and XP
undervalues dragons by an unknown amount, and a study that finds "leave the dragon" may only find that.
Here one team gets a present in the middle of a scripted game, and we count how often it wins:

  gold       300 or 600 gold for each of the five
  dragons    the bonus of two or three slain dragons with different elements, or of four with the soul.
             Only the bonus. Nobody gets the gold and the XP of the kill, which our scores see already.

Both teams play the reactive style from 12:00 on, and each present goes to each side equally often. Without
a present either side wins half of the games by symmetry, so that is not played. A logistic curve through
all games gives the gold that has the effect of one dragon.

Written before the first run. We expect three dragons to be worth 1,000 to 3,000 gold for the team, and the
soul more than its four dragons apart. The price belongs to these scripts: it says what the bonus is worth
to somebody who plays like them.

A lead moves these games little (docs/v2/rewards.md section 5), so the ratio may come out useless. Also written before the first run:
if the gold's own effect is not above zero in 95% of the resamples, or the price's interval is wider than a factor of ten,
we do not use it. Then the price is `shop_price`: what a shop would ask five champions of level 10 for the same
attributes, as `prices.py` does for a level. It ignores that a bonus grows with the game, and that some
attributes help only outside a fight.

    "$LANESIM_PY" studies/rift_rewards/dragon_price.py            # from v2/, about ten minutes
    "$LANESIM_PY" studies/rift_rewards/dragon_price.py --read
"""

import json
import sys
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from prices import ABILITY_POWER, ARMOR, ATTACK, ATTACK_SPEED_PERCENT, MAGIC_RESIST, value

from lanesim import rift
from lanesim.rift import RiftCommand, RiftGame, RiftTag

V2 = Path(__file__).resolve().parents[2]
RECORD = Path(__file__).with_name("results") / "dragon_price.json"
STYLE = (rift.Style.REACTIVE, rift.Style.REACTIVE)
MINUTE, AT, LONGEST = 1800, 12, 75
PRESENTS = {"300 gold each": ("gold", 300), "600 gold each": ("gold", 600), "two dragons": ("dragons", 2), "three dragons": ("dragons", 3), "four and the soul": ("dragons", 4)}
GAMES = 240


def one_game(setup: rift.RiftSetup, start: bytes, seed: int, present: tuple[str, int]) -> tuple[float, float]:
    """1 when the team with the present wins, 0 when the other does, 0.5 without an end, and the length in minutes."""
    team, (kind, amount) = seed % 2, present
    game = RiftGame(setup, 1)
    game.restore(start)
    if kind == "gold":
        game.step([RiftCommand(RiftTag.GIVE_GOLD, team, i, amount=amount * 100) for i in range(5)])
    else:
        elements = np.random.default_rng([2026_12_29, 31, seed]).permutation(5)[:amount] + 1
        for element in elements:
            game.step([RiftCommand(RiftTag.GIVE_DRAGON, team, amount=int(element))])
    while game.winner is None and game.tick < LONGEST * MINUTE:
        game.play(MINUTE, styles=STYLE)
    if game.failure != 0:
        raise RuntimeError(f"seed {seed}: failure {game.failure}")
    return 0.5 if game.winner not in (0, 1) else float(game.winner == team), game.tick / MINUTE


def start_of(setup: rift.RiftSetup, seed: int) -> bytes:
    game = RiftGame(setup, 40_000 + seed)
    game.play(AT * MINUTE, styles=STYLE)
    return game.snapshot()


def fit(gold: np.ndarray, dragons: np.ndarray, soul: np.ndarray, won: np.ndarray) -> np.ndarray:
    """Newton's method for logit(win) = a gold + b dragons + c soul. There is no constant, by symmetry."""
    x, w = np.stack([gold, dragons, soul], axis=1), np.zeros(3)
    for _ in range(25):
        p = 1.0 / (1.0 + np.exp(-x @ w))
        w = w + np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + 1e-9 * np.eye(3), x.T @ (won - p))
    return w


def shop_price() -> dict[str, float]:
    """Gold that the five champions of a team would pay for one dragon of each element, at level 10 with 100 ability power from items.

    Haste at 50 gold a point, movement at 12 a unit, and 1 HP for each five seconds at 43 are prices of the reference
    game's basic items, `assumed` from general knowledge as those in prices.py. The ocean counts a champion that misses a quarter of its HP.
    """
    rules = tomllib.loads((V2 / "data" / "rift" / "rules.toml").read_text(encoding="utf-8"))["dragon"]
    grown = 9 * (0.7025 + 0.0175 * 9)
    attack, hp = 54.0 + 2.9 * grown, value("champion", "hp") / 100 + value("champion", "hp_per_level") / 100 * grown
    armor, resist = 25.0 + 4.0 * grown, 30.0 + 1.3 * grown
    share = value("orb", "ability_power_share") / 10_000
    orb = value("orb", "rank_5_damage") / 100 + share * 100.0
    might, stone, wind = rules["infernal_share"] / 10_000, rules["mountain_share"] / 10_000, rules["cloud_share"] / 10_000
    each = {
        "infernal": might * (attack * ATTACK + orb / share * ABILITY_POWER),
        "mountain": stone * (armor * ARMOR + resist * MAGIC_RESIST),
        "ocean": rules["ocean_missing_share"] / 10_000 * 0.25 * hp * 43.0,
        "cloud": wind * value("champion", "move_speed") * 12.0,
        "hextech": rules["hextech_attack_speed"] / 100 * ATTACK_SPEED_PERCENT + rules["hextech_haste"] * 50.0,
    }
    return {element: round(5 * gold) for element, gold in each.items()}


def main() -> None:
    if "--read" not in sys.argv:
        setup = rift.load_setup(V2 / "data")
        began = time.perf_counter()
        with ThreadPoolExecutor(9) as pool:
            starts = list(pool.map(lambda s: start_of(setup, s), range(GAMES)))
            todo = [(name, seed) for seed in range(GAMES) for name in PRESENTS]
            played = list(pool.map(lambda job: one_game(setup, starts[job[1]], job[1], PRESENTS[job[0]]), todo))
        rows = {name: {"won": [w for (n, _), (w, _) in zip(todo, played, strict=True) if n == name], "minutes": round(float(np.mean([m for (n, _), (_, m) in zip(todo, played, strict=True) if n == name])), 1)} for name in PRESENTS}
        RECORD.parent.mkdir(exist_ok=True)
        RECORD.write_text(json.dumps({"ruleset": setup.hash.hex(), "from_minute": AT, "seconds": round(time.perf_counter() - began), "presents": rows}, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    rows = json.loads(RECORD.read_text(encoding="utf-8"))["presents"]
    for name, row in rows.items():
        won = np.array(row["won"])
        print(f"{name:18s} wins {won.mean():.1%} ±{1.96 * won.std(ddof=1) / len(won) ** 0.5:.1%} of {len(won)}, {(won == 0.5).sum()} without an end, {row['minutes']} minutes")
    gold = np.concatenate([np.full(len(r["won"]), PRESENTS[n][1] * 5 / 1000 if PRESENTS[n][0] == "gold" else 0.0) for n, r in rows.items()])
    dragons = np.concatenate([np.full(len(r["won"]), PRESENTS[n][1] if PRESENTS[n][0] == "dragons" else 0.0) for n, r in rows.items()])
    soul, won = (dragons == 4).astype(float), np.concatenate([r["won"] for r in rows.values()])
    a, b, c = fit(gold, dragons, soul, won)
    rng, size = np.random.default_rng(1), len(won) // len(rows)
    again = []
    for _ in range(1000):
        pick = np.concatenate([k * size + rng.integers(size, size=size) for k in range(len(rows))])
        a_, b_, c_ = fit(gold[pick], dragons[pick], soul[pick], won[pick])
        again.append((b_ / a_ * 1000, c_ / a_ * 1000, a_))
    low, high = np.percentile(np.array(again), [2.5, 97.5], axis=0)
    shop = shop_price()
    usable = bool(low[2] > 0 and low[0] > 0 and high[0] < 10 * low[0])
    price = round(b / a * 1000) if usable else round(float(np.mean(list(shop.values()))))
    record = json.loads(RECORD.read_text(encoding="utf-8")) | {"gold_per_dragon": price, "from_wins": usable, "shop": shop, "wins_say": round(b / a * 1000), "wins_say_95": [round(low[0]), round(high[0])], "gold_of_the_soul": round(c / a * 1000), "gold_of_the_soul_95": [round(low[1]), round(high[1])]}
    RECORD.write_text(json.dumps(record, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(f"one dragon's bonus does as much as {b / a * 1000:.0f} gold for the team [{low[0]:.0f}, {high[0]:.0f}], the soul another {c / a * 1000:.0f} [{low[1]:.0f}, {high[1]:.0f}]")
    print(f"a shop would ask {shop}")
    print(f"we use {price}, from {'the wins' if usable else 'the shop, because the wins do not say it well enough'}")


if __name__ == "__main__":
    main()
