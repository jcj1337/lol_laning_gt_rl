"""What the reward variants say about recorded scripted games (docs/v2/rewards.md sections 5 and 7).

Three questions, all answered from the kept records without playing anything again:
how well the sign of a score's lead agrees with who wins later, how much of a champion's reward is the
doing of others for each team spirit, and what a small win model says that the scores do not.

    "$LANESIM_PY" studies/rift_rewards/signals.py         # from v2/, after games.py

The games are scripted self-play. A number here describes these scripts. It is not a causal effect.
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from lanesim.rift.rewards import CHAMPION, TEAM, XP_IN_GOLD, blend, score

sys.path[:0] = [str(Path(__file__).resolve().parent)]
from games import load  # noqa: E402
from variants import VARIANTS  # noqa: E402

MINUTES = (5, 10, 15, 20, 25, 30, 35, 40)
ROWS_PER_MINUTE = 6


def rank_agreement(values: np.ndarray, won: np.ndarray) -> float:
    """The chance that a random won game has the larger value than a random lost one. A tie counts half."""
    a, b = values[won], values[~won]
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    return float(((a[:, None] > b).mean() + 0.5 * (a[:, None] == b).mean()))


def error_of_difference(a: np.ndarray, b: np.ndarray, won: np.ndarray, draws: int = 400) -> float:
    """The standard error of how much better `a` ranks the winners than `b` in the same games, by drawing the games again."""
    rng = np.random.default_rng(0)
    out = []
    for _ in range(draws):
        pick = rng.integers(len(won), size=len(won))
        out.append(rank_agreement(a[pick], won[pick]) - rank_agreement(b[pick], won[pick]))
    return float(np.nanstd(out))


def lead(name: str, champions: np.ndarray, teams: np.ndarray) -> np.ndarray:
    values = score(VARIANTS[name], champions, teams)
    return values[..., :5].sum(axis=-1) - values[..., 5:].sum(axis=-1)


FEATURES = ("gold", "xp", "towers", "inhibitors", "dragons", "alive")


def features(champions: np.ndarray, teams: np.ndarray) -> np.ndarray:
    def ours(field: str) -> np.ndarray:
        c = champions[..., CHAMPION[field]]
        return c[..., :5].sum(axis=-1) - c[..., 5:].sum(axis=-1)

    def both(field: str) -> np.ndarray:
        return teams[..., 0, TEAM[field]] - teams[..., 1, TEAM[field]]

    return np.stack([ours("gold") / 1000, ours("xp") / 1000, both("towers_taken"), both("inhibitors_standing"), both("dragons"), ours("alive")], axis=-1)


def fit(x: np.ndarray, y: np.ndarray, ridge: float = 1.0) -> np.ndarray:
    """Logistic regression by Newton's method. There is no constant: with every game seen from both sides, the model is antisymmetric."""
    w = np.zeros(x.shape[1])
    for _ in range(50):
        p = 1.0 / (1.0 + np.exp(-np.clip(x @ w, -30, 30)))
        step = np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + ridge * np.eye(len(w)), x.T @ (y - p) - ridge * w)
        w += step
        if np.abs(step).max() < 1e-9:
            break
    return w


def win_model(games: list, won: np.ndarray, out: dict) -> None:
    """Five folds over games, never over moments: moments of one game share its winner."""
    folds = np.arange(len(games)) % 5
    x = [features(c, t)[ROWS_PER_MINUTE * 5 : -1] for c, t in games]
    guesses = [np.empty(0)] * len(games)
    for k in range(5):
        train = [n for n in range(len(games)) if folds[n] != k]
        both = np.concatenate([np.concatenate([x[n], -x[n]]) for n in train])
        label = np.concatenate([np.concatenate([np.full(len(x[n]), float(won[n])), np.full(len(x[n]), float(not won[n]))]) for n in train])
        scale = both.std(axis=0) + 1e-9
        w = fit(both / scale, label) / scale
        for n in np.flatnonzero(folds == k):
            guesses[n] = 1.0 / (1.0 + np.exp(-x[n] @ w))
    everything = np.concatenate(guesses)
    truth = np.concatenate([np.full(len(g), won[n]) for n, g in enumerate(guesses)])
    loss = float(-np.mean(np.where(truth, np.log(np.clip(everything, 1e-6, 1)), np.log(np.clip(1 - everything, 1e-6, 1)))))
    bins = np.clip((everything * 5).astype(int), 0, 4)
    calibration = [{"said": round(float(everything[bins == b].mean()), 2), "won": round(float(truth[bins == b].mean()), 2), "moments": int((bins == b).sum())} for b in range(5) if (bins == b).any()]
    all_x = np.concatenate([np.concatenate([v, -v]) for v in x])
    all_y = np.concatenate([np.concatenate([np.full(len(v), float(won[n])), np.full(len(v), float(not won[n]))]) for n, v in enumerate(x)])
    scale = all_x.std(axis=0)
    weights = fit(all_x / scale, all_y) / scale
    out["win_model"] = {"log_loss": round(loss, 3), "coin": round(float(np.log(2)), 3), "calibration": calibration, "weights": {f: round(float(w), 3) for f, w in zip(FEATURES, weights, strict=True)}}
    print(f"\nWin model on held-out games: log loss {loss:.3f} (a coin has {np.log(2):.3f}). Said and won: " + ", ".join(f"{c['said']:.2f} and {c['won']:.2f}" for c in calibration))
    print("  weights per 1,000 gold, 1,000 XP, tower, inhibitor, dragon, champion alive: " + ", ".join(f"{w:+.3f}" for w in weights))


def main() -> None:
    games = [g for g in load() if g[1][-1, 0, TEAM["over"]] > 0 and g[1][-1, :, TEAM["won"]].sum() == 1]
    won = np.array([t[-1, 0, TEAM["won"]] > 0 for _, t in games])
    out: dict = {"games": len(games), "won_by_blue": int(won.sum()), "agreement": {}, "ahead_of_gold": {}, "team_spirit": []}
    print(f"{len(games)} games with a winner. Chance that a later winner is ahead of a later loser, by the lead of each score at a minute:")
    print("  minute       " + "  ".join(f"{m:5d}" for m in MINUTES))
    print("  games        " + "  ".join(f"{sum(len(t) > m * ROWS_PER_MINUTE for _, t in games):5d}" for m in MINUTES))
    for name in ("gold", "gold_xp", "territory", "openai_five", "combat"):
        row, apart = [], []
        for m in MINUTES:
            live = [n for n, (_, t) in enumerate(games) if len(t) > m * ROWS_PER_MINUTE]
            values, gold = (np.array([lead(which, *(part[m * ROWS_PER_MINUTE] for part in games[n])) for n in live]) for which in (name, "gold"))
            row.append(rank_agreement(values, won[live]))
            apart.append({"by": round(row[-1] - rank_agreement(gold, won[live]), 3), "standard_error": round(error_of_difference(values, gold, won[live]), 3)})
        out["agreement"][name] = [round(v, 3) for v in row]
        print(f"  {name:12s} " + "  ".join(f"{v:5.2f}" for v in row))
        if name != "gold":
            out["ahead_of_gold"][name] = apart
            print("    against gold " + "  ".join(f"{a['by']:+.2f}±{a['standard_error']:.2f}" for a in apart))

    print("\nWhose ledger moves a champion's reward, for steps of ten seconds: share of its variance from its own, its four teammates', the enemies'")
    for name in ("gold_xp", "openai_five"):
        raw = [np.diff(score(VARIANTS[name], c, t), axis=0) for c, t in games]
        raw = np.concatenate(raw)
        for spirit in (0.0, 0.3, 0.6, 1.0):
            own, mates, foes = [], [], []
            for i in range(10):
                team = i // 5
                mine = raw[:, 5 * team : 5 * team + 5]
                own.append(np.var((1 - spirit + spirit / 5) * raw[:, i]))
                mates.append(np.var(spirit / 5 * (mine.sum(axis=1) - raw[:, i])))
                foes.append(np.var(raw[:, 5 * (1 - team) : 5 * (1 - team) + 5].mean(axis=1)))
            total = np.mean(own) + np.mean(mates) + np.mean(foes)
            shares = [float(np.mean(part) / total) for part in (own, mates, foes)]
            blended = blend(raw, spirit, True)
            out["team_spirit"].append({"reward": name, "team_spirit": spirit, "self": round(shares[0], 3), "teammates": round(shares[1], 3), "enemies": round(shares[2], 3), "spread": round(float(blended.std()), 4)})
            print(f"  {name:12s} team spirit {spirit:.1f}: {shares[0]:4.0%} {shares[1]:4.0%} {shares[2]:4.0%}")

    roles = ("top", "jungle", "mid", "carry", "support")
    out["xp_share_of_lane_pay"], out["income_share_of_support_gold"] = {}, {}
    for m in (5, 10, 20):
        rows = np.array([c[m * ROWS_PER_MINUTE] for c, _ in games if len(c) > m * ROWS_PER_MINUTE]).reshape(-1, 5, len(CHAMPION))
        gold, xp = rows[..., CHAMPION["gold"]].mean(axis=0), XP_IN_GOLD * rows[..., CHAMPION["xp"]].mean(axis=0)
        out["xp_share_of_lane_pay"][str(m)] = {roles[r]: round(float(xp[r] / (gold[r] + xp[r])), 2) for r in (0, 2, 3)}
        out["income_share_of_support_gold"][str(m)] = round(float(rows[:, 4, CHAMPION["gold_income"]].mean() / gold[4]), 2)
    print(f"\nXP in the pay of a lane, by minute: {out['xp_share_of_lane_pay']}. Income in the support's gold: {out['income_share_of_support_gold']}")
    ends = np.array([score(replace(VARIANTS["gold_xp"], team_spirit=0.0), c[min(len(c) - 1, 120)], t[min(len(t) - 1, 120)]) for c, t in games]).reshape(-1, 5).mean(axis=0)
    out["by_role_at_20_minutes"] = {r: round(float(v), 1) for r, v in zip(roles, ends, strict=True)}
    print("\nGold and XP of a role at 20 minutes, in units of 100 gold: " + ", ".join(f"{r} {v:.0f}" for r, v in zip(roles, ends, strict=True)))
    win_model(games, won, out)
    target = Path(__file__).resolve().parent / "results" / "signals.json"
    target.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
