"""Takes the leads of the five large books apart, to say where they come from (docs/v2/sev1.md sections 3 to 7).

    "$LANESIM_PY" studies/sev1/why.py --book confirm       # writes results/why.json, plays nothing

Gold is split by its source, and what a team gains is kept apart from what the other one loses, so nothing is counted twice:
a scuttler that we take and they do not is gold of ours and no loss of theirs.
"""

import argparse
import json
from collections.abc import Mapping
from typing import Any

import numpy as np
from playout import KEPT, RESULTS, Book, Scenario
from reading import arrival, choose, estimate, features, gained, let_in, worth_of_choosing
from scenarios import SCENARIOS
from skirmish import STAYS
from study import bench_for, games_of, pair
from targeted import price_of_a_dragon

SOURCES = ("gold", "gold from minions", "gold from monsters", "gold from champions", "gold from structures", "xp")
PRICES = (0, 400, 839, 1298, 2553)
"""Gold for a dragon: nothing, and then the lower end, our price and the middle of what is known (decision D-167). 400 lies between."""
COUNTS = ("own deaths", "their deaths", "our deaths", "our dragons", "their dragons", "our monsters", "their monsters", "our gold", "their gold")


class Reader:
    """The leads of one book over its reference plan."""

    def __init__(self, name: str, kind: str) -> None:
        self.scenario: Scenario = SCENARIOS[name]
        bench = bench_for(self.scenario, kind)
        from playout import load

        self.book: Book = load(KEPT / f"{kind}_{name}.npz", bench.ruleset)
        self.game = games_of(self.book, bench)

    def lead(self, plan: str, measure: str, where: Mapping[str, tuple] | None = None, second: int = 300, over: str | None = None, digits: int = 0) -> list[float]:
        of, plans = gained(self.book, self.scenario.seat, measure, second).mean(2), self.book.plans
        return pair(estimate(of[:, plans.index(plan)] - of[:, plans.index(over or self.scenario.base)], self.game, let_in(self.book, where or {})), digits)

    def alone(self, plan: str, measure: str, where: Mapping[str, tuple] | None = None, second: int = 300, digits: int = 0) -> list[float]:
        return pair(estimate(gained(self.book, self.scenario.seat, measure, second).mean(2)[:, self.book.plans.index(plan)], self.game, let_in(self.book, where or {})), digits)

    def parts(self, plan: str, where: Mapping[str, tuple] | None = None) -> dict[str, list[float]]:
        return {m: self.lead(plan, m, where) for m in SOURCES} | {m: self.lead(plan, m, where, digits=2) for m in COUNTS}

    def risk(self, plan: str, where: Mapping[str, tuple] | None = None) -> dict[str, list[int]]:
        """How far the team's gold spreads after a plan and after the reference plan, and its gold in the best tenth and the best thirtieth of the scenes."""
        at, gold = let_in(self.book, where or {}), gained(self.book, self.scenario.seat, "gold", 300).mean(2)
        mine, base = gold[at, self.book.plans.index(plan)], gold[at, self.book.plans.index(self.scenario.base)]
        return {"spread": [round(float(v.std(ddof=1))) for v in (mine, base)]} | {f"gold at {q:.0%}": [round(float(np.quantile(v, q))) for v in (mine, base)] for q in (0.9, 0.97)}

    def at_price(self, price: float) -> dict[str, Any]:
        """The plans when a dragon counts so much gold, ours less theirs: each one's lead, the best one, and what choosing by scene adds to it."""
        seat, base = self.scenario.seat, self.book.plans.index(self.scenario.base)
        of = (gained(self.book, seat, "gold", 300) + price * gained(self.book, seat, "dragons", 300)).mean(2)
        leads = of - of[:, [base]]
        rules = {view: choose(leads, features(self.book, self.scenario, view), self.game) for view in ("player", "state")}
        with_xp = of + gained(self.book, seat, "xp", 300).mean(2)
        return {"leads": {p: pair(estimate(leads[:, n], self.game), 0) for n, p in enumerate(self.book.plans) if n != base}, "best": self.book.plans[int(leads.mean(0).argmax())],
                "leads with XP at par": {p: pair(estimate(with_xp[:, n] - with_xp[:, base], self.game), 0) for n, p in enumerate(self.book.plans) if n != base},
                "choosing gains": {view: pair(worth_of_choosing(leads, rule, self.game), 0) for view, rule in rules.items()}, "a player's rule picks": {p: round(float((rules["player"].plan == n).mean()), 2) for n, p in enumerate(self.book.plans)}}

    @property
    def others(self) -> list[str]:
        return [p for p in self.book.plans if p != self.scenario.base]


def priority(kind: str) -> dict:
    r = Reader("priority", kind)
    go, contested = {"allies": ("go",)}, {"allies": ("go",), "enemies": ("go late", "go early")}
    out: dict[str, Any] = {"parts": {p: r.parts(p) for p in r.others}, "contested, by the strength of our team": {}, "nobody comes, our team goes": {}}
    for step in (-1, 0, 1):
        at = contested | {"team_strength": (step,)}
        row = {p: {"gold": r.lead(p, "gold", at), "xp": r.lead(p, "xp", at), "our dragons": r.lead(p, "our dragons", at, digits=2), "their dragons": r.lead(p, "their dragons", at, digits=2)} for p in r.others}
        row["we take the dragon"] = {p: r.alone(p, "our dragons", at, digits=2)[0] for p in r.book.plans}
        row["price at which conceding pays"] = price_of_a_dragon(r.book, r.scenario.seat, r.game, let_in(r.book, at))
        out["contested, by the strength of our team"][str(step)] = row
    out["nobody comes, our team goes"] = {p: {m: r.lead(p, m, go | {"enemies": ("stay",)}, digits=d) for m, d in (("gold", 0), ("xp", 0), ("our dragons", 2))} for p in r.others}
    out["the team stays away"] = {p: {m: r.lead(p, m, {"allies": ("stay",)}, digits=d) for m, d in (("gold", 0), ("xp", 0), ("their dragons", 2))} for p in r.others}
    out["by the price of a dragon"] = {str(price): r.at_price(price) for price in PRICES}
    out["a mid laner that is ahead or behind, farming and reacting"] = {str(s): {m: r.alone("farm and react", m, {"mid_strength": (s,)}) for m in ("gold", "xp", "own gold")} for s in (-1, 0, 1)}
    out["a team that is ahead or behind, farming and reacting"] = {str(s): {m: r.alone("farm and react", m, {"team_strength": (s,)}) for m in ("gold", "xp")} for s in (-1, 0, 1)}
    return out


def recall(kind: str) -> dict:
    r = Reader("recall", kind)
    hurt, whole, gone = {"their_mid": ("in lane",), "their_health": (0.35,)}, {"their_mid": ("in lane",), "their_health": (0.9,)}, {"their_mid": ("just home",)}
    out: dict[str, Any] = {"parts": {p: r.parts(p) for p in r.others}}
    out["their mid laner"] = {name: {p: {m: r.lead(p, m, at) for m in ("gold", "xp")} for p in r.others} for name, at in (("hurt", hurt), ("whole", whole), ("just home", gone))}
    out["our purse and HP, another wave"] = {f"{gold} gold, {health:.0%} HP": {m: r.lead("another wave", m, {"purse": (gold,), "health": (health,)}) for m in ("gold", "xp")} for gold in (300, 900, 1500) for health in (0.4, 0.7, 0.95)}
    out["a dragon in 75 s"] = {str(v): {p: {m: r.lead(p, m, {"dragon": (v,)}, digits=d) for m, d in (("gold", 0), ("xp", 0), ("our dragons", 2), ("their dragons", 2))} for p in r.others} for v in (False, True)}
    out["own gold after going home, by purse"] = {str(gold): {m: r.alone("home now", m, {"purse": (gold,)}) for m in ("own gold", "gold", "xp")} for gold in (300, 900, 1500)}
    return out


def roam(kind: str) -> dict:
    r = Reader("roam", kind)
    best = {"targets": ("at our tower",), "their_bot_health": (0.4,), "they_leave_in": (75,)}
    out: dict[str, Any] = {"parts": {p: r.parts(p) for p in r.others}}
    out["in the best of the drawn scenes"] = {p: {m: r.lead(p, m, best, digits=d) for m, d in (("gold", 0), ("xp", 0), ("gold from champions", 0), ("gold from minions", 0))} for p in r.others}
    out["their deaths within 120 s"] = {p: r.alone(p, "their deaths", second=120, digits=2) for p in r.book.plans}
    out["our deaths within 120 s"] = {p: r.alone(p, "our deaths", second=120, digits=2) for p in r.book.plans}
    out["risk, by the strength of our team"] = {str(step): {p: r.risk(p, {"team_strength": (step,)}) for p in r.others} for step in (-1, 0, 1)}
    out["a losing mid laner, a losing team"] = {f"mid {mid:+d}, team {team:+d}": {p: r.lead(p, "gold", {"mid_strength": (mid,), "team_strength": (team,)}) for p in r.others} for mid in (-1, 1) for team in (-1, 1)}
    out["what their mid laner does"] = {v: {p: {m: r.lead(p, m, {"their_mid": (v,)}) for m in ("gold", "xp")} for p in r.others} for v in ("farms", "pushes", "follows")}
    return out


def skirmish(kind: str) -> dict:
    r = Reader("skirmish", kind)
    out: dict[str, Any] = {"parts": {p: r.parts(p) for p in r.others}, "by the answer of their mid laner": {}}
    there = arrival(r.book, [2, 7])[:, :, 0]
    go = r.book.plans.index("go now")
    for answer in r.scenario.circumstance("they_answer_in").levels:
        at = let_in(r.book, {"they_answer_in": (answer,)})
        ours, theirs = there[at, go, 0], there[at, go, 1]
        both = np.isfinite(ours) & np.isfinite(theirs)
        gap = np.subtract(theirs[both], ours[both])
        row: dict[str, Any] = {"scenes": int(at.sum()), "our mid is there after": round(float(np.median(ours[np.isfinite(ours)]))), "theirs comes in": round(float(np.isfinite(theirs).mean()), 2),
                               "theirs after ours by (s, median)": round(float(np.median(gap))) if both.any() and answer != STAYS else None}
        for p in r.others:
            row[p] = {m: r.lead(p, m, {"they_answer_in": (answer,)}, digits=d) for m, d in (("gold", 0), ("xp", 0), ("gold from champions", 0), ("gold from minions", 0), ("their deaths", 2), ("our deaths", 2), ("our monsters", 0), ("their monsters", 0))}
            row[p]["advantage"] = r.lead(p, "advantage", {"they_answer_in": (answer,)}, second=60, digits=2)
        out["by the answer of their mid laner"][str(answer)] = row
    # What the scuttler alone moves: gold that we get and gold that they do not get are two columns, never one sum with a "denied" part.
    out["with a scuttler"] = {p: {m: r.lead(p, m, {"scuttler": (True,)}, second=60) for m in ("our monsters", "their monsters", "gold")} for p in r.others}
    return out


def invade(kind: str) -> dict:
    r = Reader("invade", kind)
    out: dict[str, Any] = {"parts": {p: r.parts(p) for p in r.others}, "their blue camp is there, by way and place": {}, "their blue camp is gone": {p: {m: r.lead(p, m, {"their_blue": (False,)}) for m in ("gold", "xp")} for p in r.others}}
    for way in ("their red side", "their blue side"):
        for place in r.scenario.circumstance("their_jungler").levels:
            at = {"their_blue": (True,), "their_path": (way,), "their_jungler": (place,)}
            out["their blue camp is there, by way and place"][f"{way}, {place}"] = {"scenes": int(let_in(r.book, at).sum())} | {p: {m: r.lead(p, m, at) for m in ("gold", "xp", "their monsters")} for p in r.others}
    out["by the strength of our jungler"] = {str(s): {p: {m: r.lead(p, m, {"jungle_strength": (s,)}) for m in ("gold", "xp")} for p in r.others} for s in (-1, 0, 1)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--book", choices=("explore", "confirm"), default="confirm")
    args = parser.parse_args()
    out = {"book": args.book} | {name: part(args.book) for name, part in (("priority", priority), ("recall", recall), ("roam", roam), ("skirmish", skirmish), ("invade", invade)) if (KEPT / f"{args.book}_{name}.npz").exists()}
    if args.book == "confirm":
        (RESULTS / "why.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    for name, part in out.items():
        if isinstance(part, dict):
            for title, rows in part.items():
                print(f"\n{name}: {title}")
                for key, row in rows.items() if isinstance(rows, dict) else ():
                    print(f"   {key}: {json.dumps(row)}")


if __name__ == "__main__":
    main()
