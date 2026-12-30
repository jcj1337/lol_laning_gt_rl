"""Whether a lead early in the game says who wins, in 384 recorded games of scripts (docs/v2/sev1.md section 2).

    "$LANESIM_PY" studies/sev1/winning.py      # half a minute

A logistic model of four leads: gold, XP, dragons and outer and inner towers, a damaged one by its HP. It knows nothing of sides, so
equal teams stand at one half. It was meant to turn what a plan gains into a chance to win. It tells winners no
better than a coin in games that it did not see, so no decision here is judged by it.
"""

import json
import sys
from pathlib import Path

import numpy as np
from playout import KEPT, RESULTS

from lanesim.rift.rewards import CHAMPION, TEAM

sys.path.append(str(Path(__file__).resolve().parents[1] / "rift_rewards"))

LEADS = ("1,000 gold", "1,000 XP", "a dragon", "a tower")
MINUTES = tuple(range(5, 19))
"""The minutes of the recorded games that the model is fitted on. The scenes end between 7:30 and 17:00."""


def leads(champions: np.ndarray, teams: np.ndarray, c: dict[str, int], t: dict[str, int]) -> np.ndarray:
    """(..., 4) from rows (..., 10, fields) and (..., 2, fields)."""
    def of(name: str) -> np.ndarray:
        return champions[..., :5, c[name]].sum(-1) - champions[..., 5:, c[name]].sum(-1)
    towers = teams[..., t["outer_hp"]] + teams[..., t["inner_hp"]]
    return np.stack([of("gold") / 1000.0, of("xp") / 1000.0, teams[..., 0, t["dragons"]] - teams[..., 1, t["dragons"]], towers[..., 0] - towers[..., 1]], axis=-1)


def records() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Leads, whether we won, and the game, for each minute of each recorded game."""
    kept = KEPT / "win_records.npz"
    if not kept.exists():
        import games

        x, won, game = [], [], []
        for n, (champions, teams) in enumerate(games.load()):
            for minute in MINUTES:
                if minute * 6 < len(teams) - 1:
                    x.append(leads(champions[minute * 6], teams[minute * 6], CHAMPION, TEAM))
                    won.append(teams[-1, 0, TEAM["won"]] > 0)
                    game.append(n)
        np.savez(kept, x=np.array(x), won=np.array(won, dtype=float), game=np.array(game))
    with np.load(kept) as raw:
        return raw["x"], raw["won"], raw["game"]


def fit(x: np.ndarray, won: np.ndarray, weight: np.ndarray | None = None, penalty: float = 1.0) -> np.ndarray:
    """Slopes without a constant, by Newton's method. Each game is seen from both sides, which only the missing constant needs."""
    weight, slope = np.ones(len(x)) if weight is None else weight, np.zeros(x.shape[1])
    for _ in range(30):
        p = 1.0 / (1.0 + np.exp(-x @ slope))
        slope = slope + np.linalg.solve((x * (weight * p * (1 - p))[:, None]).T @ x + penalty * np.eye(x.shape[1]), x.T @ (weight * (won - p)) - penalty * slope)
    return slope


def main() -> None:
    x, won, game = records()
    rng, count = np.random.default_rng(1), game.max() + 1
    # How well it tells winners in games it was not fitted on.
    fold, held = rng.permutation(count)[game] % 8, np.zeros(len(x))
    for k in range(8):
        held[fold == k] = x[fold == k] @ fit(x[fold != k], won[fold != k])
    p = 1.0 / (1.0 + np.exp(-held))
    loss = float(-np.mean(won * np.log(p) + (1 - won) * np.log(1 - p)))
    draws = []
    for _ in range(300):
        times = np.bincount(rng.integers(count, size=count), minlength=count)
        draws.append(fit(x, won, times[game].astype(float)))
    slope, error = fit(x, won), np.std(draws, axis=0)
    out = {"games": int(count), "loss on games not seen": round(loss, 4), "loss of a coin": round(float(np.log(2)), 4), "right on games not seen": round(float(((held > 0) == (won > 0)).mean()), 3),
           "points of winning chance at even": {name: [round(25 * float(s), 2), round(25 * 1.96 * float(e), 2)] for name, s, e in zip(LEADS, slope, error, strict=True)}}
    print(json.dumps(out, indent=1))
    (RESULTS / "winning.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
