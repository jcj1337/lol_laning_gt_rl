"""The numbers of docs/v2/sev1.md that stand in no other table of results/, most of them asked for by the review of the report.

    "$LANESIM_PY" studies/sev1/details.py       # a few seconds, writes results/details.json, plays nothing

All of them were looked at after the books were played. They explain, and none of them is a claim.
"""

import json
from typing import Any

import moments
import numpy as np
import whole
from playout import KEPT, RESULTS, Book, load
from reading import arrival, estimate, facts, gained, lead, let_in
from scenarios import SCENARIOS
from study import Z, bench_for, games_of, pair
from targeted import TARGETS, file_of
from why import Reader

CONTESTED = {"allies": ("go",), "enemies": ("go late", "go early")}
POWER = 2.8
"""Standard errors that an effect needs, so that a test at 5% finds it in 80% of the tries."""
SEED, DRAWS = 5, 4000


def small_book(name: str) -> tuple[Book, np.ndarray]:
    bench = bench_for(TARGETS[name].scenario, "confirm")
    book = load(KEPT / f"{file_of(name)}.npz", bench.ruleset)
    return book, games_of(book, bench)


def dragon() -> dict[str, Any]:
    r = Reader("priority", "confirm")
    book, plans = r.book, r.book.plans
    base, at = plans.index("farm and react"), let_in(book, CONTESTED)
    first, seen, near = arrival(book, [2])[:, :, 0, 0], book.sight[:, :, 0].astype(float), book.near[:, :, 0].astype(float)
    spawn, row = np.array([s["dragon_in"] for s in book.scenes]), np.arange(len(book.scenes))
    out: dict[str, Any] = {"contested, seconds until our mid laner is at the pit, median of those who come": {p: float(np.median(first[at, n][np.isfinite(first[at, n])])) for n, p in enumerate(plans)}}
    for plan in ("shove now", "go home"):
        n = plans.index(plan)
        out[plan] = {
            "enemies that our team sees, more than after farming": pair(estimate(seen[:, n, 0] - seen[:, base, 0], r.game), 2),
            "of ours that they see, more than after farming": pair(estimate(seen[:, n, 1] - seen[:, base, 1], r.game), 2),
            "contested, ours at the pit when the dragon comes, more than after farming": pair(estimate(near[row, n, spawn, 0] - near[row, base, spawn, 0], r.game, at), 2),
        }
    out["contested, dragons by shoving at once, ours less theirs"] = {"confirm": r.lead("shove now", "dragons", CONTESTED, digits=2)} | {
        name: pair(estimate(lead(b, 2, "dragons", 300, "shove now", "farm and react"), g, let_in(b, CONTESTED)), 2) for name in ("deep priority", "ladder") for b, g in [small_book(name)]}
    return out


def roam() -> dict[str, Any]:
    r = Reader("roam", "confirm")
    return {plan: {"kills less deaths of the team": r.lead(plan, "kills", digits=2), "deaths of our mid laner": r.lead(plan, "own deaths", digits=2), "gold from champions": r.lead(plan, "gold from champions")} for plan in ("shove, then roam", "roam now")}


def scuttler() -> dict[str, Any]:
    r = Reader("skirmish", "confirm")
    late = {"they_answer_in": (5, 10)}
    never = {"they_answer_in": (99,)}
    out: dict[str, Any] = {"going now, enemy never comes less enemy comes 6 or 11 s after us": {m: pair(estimate(lead(r.book, 2, m, 300, "go now", "stay"), r.game, let_in(r.book, never), let_in(r.book, late)), 0) for m in ("gold from champions", "gold from minions")}}
    out["coming close against staying, by the enemy jungler's HP"] = {f"{h:.0%}": r.lead("come close", "gold", {"their_jungler_health": (h,)}) for h in (0.5, 0.9)}
    out["coming close against going now, hurt enemy jungler"] = r.lead("come close", "gold", {"their_jungler_health": (0.5,)}, over="go now")
    out["best plan by the wave"] = {str(w): {m: max(r.book.plans, key=lambda p: r.alone(p, m, {"wave": (w,)})[0]) for m in ("gold", "xp")} for w in r.scenario.circumstance("wave").levels}
    out["coming close, second by second"] = {str(s): {m: r.lead("come close", m, second=s) for m in ("gold from minions", "gold from champions", "xp")} for s in (30, 60, 120, 300)}
    return out


def invasion() -> dict[str, Any]:
    r = Reader("invade", "confirm")
    blue = {"their_blue": (True,), "our_red": ("whole", "half"), "their_path": ("their blue side",)}
    out: dict[str, Any] = {"the enemy goes to its blue side, going later against going now": {m: r.lead("red first, then invade", m, blue, over="invade now") for m in ("gold", "our monsters", "their monsters", "gold from champions", "gold from minions")}}
    book, game = small_book("tracking")
    wolves, shown = np.array([v == "wolves" for v in facts(book, "their_jungler")]), np.array(facts(book, "shown"))
    saved = np.where(wolves, -lead(book, 1, "gold", 300, "invade now", "own jungle"), 0.0)
    all_scenes = estimate(saved, game)
    out["the enemy at its raptors or krugs, its own monsters, going later against going now"] = pair(estimate(lead(book, 1, "their monsters", 300, "red first, then invade", "invade now"), game, ~wolves), 0)
    pairs = (POWER * all_scenes.error * np.sqrt(all_scenes.scenes) / all_scenes.value) ** 2
    out["staying away from the wolves, gold on always invading"] = {
        "in every scene": pair(all_scenes), "where it was shown": pair(estimate(saved, game, shown)), "used only where it was shown, over all scenes": pair(estimate(np.where(shown, saved, 0.0), game)),
        "scenes in which the rule stays": round(float(wolves.mean()), 2), "pairs of games that show the first one with 80%": round(float(pairs), -2)}
    book, game = small_book("aggressive invade")
    out["aggressive script, an invasion against the own jungle, gold"] = pair(estimate(lead(book, 1, "gold", 300, "invade now", "own jungle"), game), 0)
    return out


def rooms() -> dict[str, Any]:
    """Which plans the deep books did not play, and where one of those had the best average in the confirming book."""
    out = {}
    for name in ("priority", "recall", "roam", "skirmish", "invade"):
        r = Reader(name, "confirm")
        played, gold = TARGETS[f"deep {name}"].plans, gained(r.book, r.scenario.seat, "gold", 300).mean((0, 2))
        out[name] = {"left out": [p for p in r.book.plans if p not in played], "best on average": r.book.plans[int(gold.argmax())]}
    return out


def whole_games() -> dict[str, Any]:
    """What a dragon is worth in gold when both are measured in games won, from the two books of whole games together.

    The leads and the wins are differences between the two plans of a scene. The interval draws scripted games again with
    putting back, because a ratio of two uncertain slopes has no symmetric one."""
    x, won, game = [], [], []
    for n, (which, (first, _)) in enumerate(whole.BOOKS.items()):
        bench = moments.bench(SCENARIOS["priority"], first=first)
        book = load(whole.file_of("priority", which), bench.ruleset)
        leads = whole.after_five_minutes(book, 2).reshape(len(book.scenes), 2, 3)
        x.append(leads[:, 0] - leads[:, 1])
        won.append(book.extra[:, 0, 0, 2].astype(float) - book.extra[:, 1, 0, 2])
        game.append(games_of(book, bench) + 1_000 * n)
    a = np.column_stack([np.ones(sum(map(len, x))), np.concatenate(x)])
    y = np.concatenate(won)
    names, group = np.unique(np.concatenate(game), return_inverse=True)
    squares = np.array([a[group == g].T @ a[group == g] for g in range(len(names))])
    products = np.array([a[group == g].T @ y[group == g] for g in range(len(names))])
    whole_slope = np.linalg.solve(squares.sum(0), products.sum(0))
    rng = np.random.default_rng(SEED)
    drawn = np.array([np.linalg.solve(squares[at].sum(0), products[at].sum(0)) for at in rng.integers(0, len(names), (DRAWS, len(names)))])
    ratio = np.where(drawn[:, 1] > 0, drawn[:, 3] / np.maximum(drawn[:, 1], 1e-12), np.inf)
    apart = [100 * y[group == g].sum() for g in range(len(names))]
    return {"pairs": len(y), "scripted games": len(names), "points for 1,000 gold, 1,000 XP, a dragon": [round(100 * float(v), 1) for v in whole_slope[1:]],
            "points that no lead explains": round(100 * float(whole_slope[0]), 1), "a dragon in gold": round(1000 * float(whole_slope[3] / whole_slope[1])),
            "95% of the redrawn values lie between": [round(1000 * float(v)) if np.isfinite(v) else None for v in np.quantile(ratio, (0.025, 0.975))],
            "share of redrawn differences of wins below zero": round(float(np.mean([np.sum(np.array(apart)[at]) < 0 for at in rng.integers(0, len(names), (DRAWS, len(names)))])), 3)}


def main() -> None:
    out = {"whole games": whole_games(), "half of an interval, in standard errors": Z, "dragon": dragon(), "roam": roam(), "scuttler": scuttler(), "invasion": invasion(), "plans of the deep books": rooms()}
    (RESULTS / "details.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
