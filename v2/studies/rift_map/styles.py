"""The four script styles against each other in whole games, and what the full map's items change.

The styles are opponents and teammates for the learning studies. This asks whether they are different, whether
the reactive ones mend what the first script did wrong, and whether gold still buys something late in a game.
Whatever the scripts do is no finding about the game (docs/v2/full_map.md, section 7).

    "$LANESIM_PY" studies/rift_map/styles.py          # from v2/, about two minutes. --games N for fewer seeds
    "$LANESIM_PY" studies/rift_map/styles.py --read   # prints the record
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

from lanesim import rift
from lanesim.rift.rewards import CHAMPION, TEAM

V2 = Path(__file__).resolve().parents[2]
RECORD = Path(__file__).with_name("styles.json")
STYLES = [rift.Style.FIRST, rift.Style.REACTIVE, rift.Style.AGGRESSIVE, rift.Style.QUIET]
MOST_MINUTES = 60
LOOK_AT = (10, 15, 20, 25, 30)


def play(setup: rift.RiftSetup, seed: int, styles: tuple[rift.Style, rift.Style]) -> dict:
    game = rift.RiftGame(setup, seed)
    leads = {}
    for minute in range(5, MOST_MINUTES + 1, 5):
        game.play(minute * 1800 - game.tick, styles=styles)
        if game.winner is not None:
            break
        gold = game.champions()[:, CHAMPION["gold"]]
        if minute in LOOK_AT:
            leads[minute] = float(gold[:5].sum() - gold[5:].sum())
    champions, teams = game.champions(), game.teams()
    purse = champions[:, CHAMPION["gold_to_spend"]]
    spent = champions[:, CHAMPION["gold_spent"]]
    return {
        "winner": game.winner, "minutes": game.tick / 1800, "leads": leads,
        "kills": teams[:, TEAM["kills"]].tolist(), "dragons": teams[:, TEAM["dragons"]].tolist(), "barons": teams[:, TEAM["barons"]].tolist(),
        "purse": purse.tolist(), "spent": spent.tolist(),
        "invested_monsters": [float(champions[1, CHAMPION["gold_monsters"]]), float(champions[6, CHAMPION["gold_monsters"]])],
    }


def share(wins: list[float]) -> str:
    n = len(wins)
    p = float(np.mean(wins))
    return f"{100 * p:5.1f} ± {196 * (p * (1 - p) / n) ** 0.5:4.1f}"


def conversion(games: list[dict], minute: int) -> dict:
    """How often the team that leads in gold at this minute wins."""
    rows = [(g["leads"][minute], g["winner"]) for g in games if minute in g["leads"] and g["winner"] in (0, 1)]
    leader = [float((lead > 0) == (winner == 0)) for lead, winner in rows]
    big = [w for w, (lead, _) in zip(leader, rows, strict=True) if abs(lead) >= 3000]
    return {"games": len(leader), "leader_wins": float(np.mean(leader)) if leader else None, "with_3000": len(big), "leader_wins_with_3000": float(np.mean(big)) if big else None}


def summary(games: list[dict]) -> dict:
    return {
        "games": len(games), "unfinished": sum(g["winner"] is None for g in games), "minutes": float(np.mean([g["minutes"] for g in games])),
        "kills": float(np.mean([sum(g["kills"]) for g in games])), "dragons": float(np.mean([sum(g["dragons"]) for g in games])),
        "gold_in_purse_at_the_end": np.mean([g["purse"] for g in games], axis=0).reshape(2, 5).mean(0).round().tolist(),
        "gold_spent_at_the_end": np.mean([g["spent"] for g in games], axis=0).reshape(2, 5).mean(0).round().tolist(),
        "conversion": {str(m): conversion(games, m) for m in LOOK_AT},
    }


def show(out: dict) -> None:
    for name, row in out["pairs"].items():
        print(f"{name:28s} first one wins {row['share_text']} %   {row['minutes']:5.1f} min  {row['kills']:5.1f} kills  {row['dragons']:4.1f} dragons, dragons of each {row['dragons_of_each'][0]:.1f} {row['dragons_of_each'][1]:.1f}, kills of each {row['kills_of_each'][0]:.1f} {row['kills_of_each'][1]:.1f}, unfinished {row['unfinished']}")
    for name, row in out["same_style"].items():
        c = row["conversion"]
        print(f"{name:34s} {row['minutes']:5.1f} min, unfinished {row['unfinished']:2d}, purse {row['gold_in_purse_at_the_end']}, spent {row['gold_spent_at_the_end']}")
        print("    the leader in gold wins: " + ", ".join(f"{m}:00 {100 * v['leader_wins']:.0f}% of {v['games']} (3000 ahead {100 * (v['leader_wins_with_3000'] or 0):.0f}% of {v['with_3000']})" for m, v in c.items() if v["games"]))


def main() -> None:
    if "--read" in sys.argv:
        show(json.loads(RECORD.read_text(encoding="utf-8")))
        return
    seeds = int(sys.argv[sys.argv.index("--games") + 1]) if "--games" in sys.argv else 24
    now, before = rift.load_setup(V2 / "data"), rift.load_setup(V2 / "data", {"game.gear": 0})
    tasks = {}
    for a, b in combinations(STYLES, 2):
        for seed in range(seeds):
            tasks[("pair", a, b, seed, 0)] = (now, 1000 + seed, (a, b))
            tasks[("pair", a, b, seed, 1)] = (now, 1000 + seed, (b, a))
    for label, setup, style in [("first, with gear", now, STYLES[0]), ("first, the lane's items", before, STYLES[0]), ("reactive, with gear", now, STYLES[1]), ("reactive, the lane's items", before, STYLES[1])]:
        for seed in range(2 * seeds):
            tasks[("same", label, seed)] = (setup, 2000 + seed, (style, style))
    with ThreadPoolExecutor(10) as pool:
        played = dict(zip(tasks, pool.map(lambda job: play(*job), tasks.values()), strict=True))
    out: dict = {"ruleset": now.hash.hex(), "mechanics": rift.RIFT_MECHANICS_VERSION, "seeds": seeds, "pairs": {}, "same_style": {}}
    for a, b in combinations(STYLES, 2):
        rows = [(k[4], g) for k, g in played.items() if k[0] == "pair" and k[1:3] == (a, b)]
        wins = [0.5 if g["winner"] not in (0, 1) else float(g["winner"] == side) for side, g in rows]
        out["pairs"][f"{a.name.lower()} against {b.name.lower()}"] = {
            **{k: v for k, v in summary([g for _, g in rows]).items() if k != "conversion"}, "wins": float(np.mean(wins)), "share_text": share(wins),
            "dragons_of_each": [float(np.mean([g["dragons"][side] for side, g in rows])), float(np.mean([g["dragons"][1 - side] for side, g in rows]))],
            "kills_of_each": [float(np.mean([g["kills"][side] for side, g in rows])), float(np.mean([g["kills"][1 - side] for side, g in rows]))],
        }
    for label in dict.fromkeys(k[1] for k in played if k[0] == "same"):
        out["same_style"][label] = summary([g for k, g in played.items() if k[0] == "same" and k[1] == label])
    RECORD.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    show(out)


if __name__ == "__main__":
    main()
