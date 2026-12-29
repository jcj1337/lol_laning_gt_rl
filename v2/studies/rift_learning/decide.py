"""What mc1b.py and mc2.py share: training with checks, the one reading of the final book, and the probes.

A probe changes one circumstance of a scene and nothing else, and asks whether the policy chooses otherwise.
Probes are a diagnosis. They are never paid and never part of a pass line.
"""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch
from learner import CampActor, Chooser, Pay, Settings, agent, train
from ledger import training
from scenes import CELLS, DEATHS, DRAGONS, KEPT, MEASURES, OWN_VALUE, RESULTS, TEAM_VALUE, WINDOW, Built, Problem, base_states, book_of, build_all, draw_book, measure, own_worth, play_on, team_lead
from values import interval, print_table, read, score, tested_best

from lanesim import rift
from lanesim.rift import Style
from lanesim.rift.rewards import TEAM

TRAINING_SCENES, TRAINING_GAMES = 1536, 96
TAIL = 60.0
"""Seconds of scripts after the learner's last look whose pay it still gets."""
OPPONENTS = [(Style.REACTIVE, Style.QUIET), (Style.REACTIVE, Style.REACTIVE)]


def team_pay(price: float) -> Pay:
    """The change of the team's lead in gold and XP, and the price of a dragon for each one it takes more than the enemy, in thousands."""
    def pay(champions: np.ndarray, teams: np.ndarray, champions_after: np.ndarray, teams_after: np.ndarray) -> np.ndarray:
        dragons = teams_after[..., TEAM["dragons"]] - teams[..., TEAM["dragons"]]
        return (team_lead(champions_after) - team_lead(champions) + price * (dragons[..., 0] - dragons[..., 1])) / 1000.0
    return pay


def own_pay(seat: int) -> Pay:
    def pay(champions: np.ndarray, teams: np.ndarray, champions_after: np.ndarray, teams_after: np.ndarray) -> np.ndarray:
        return (own_worth(champions_after, seat) - own_worth(champions, seat)) / 100.0
    return pay


def value_on(setup: rift.RiftSetup, problem: Problem, book: dict[str, tuple[list, Built]], choose: Chooser, times: int) -> np.ndarray:
    """(scenes of all cells, displacements, measures)"""
    return np.concatenate([measure(setup, problem, book[c.name][1], choose, c.enemy).reshape(-1, times, len(MEASURES)) for c in CELLS])


@dataclass
class Trained:
    actor: torch.nn.Module
    checks: list[dict]
    curve: list[dict]
    notes: dict


def run(setup: rift.RiftSetup, problem: Problem, name: str, limit: float, pay: Pay, price: float, goal: Callable[[np.ndarray], bool], settings: Settings, check_every: float = 3.0) -> Trained:
    """Trains one policy. It stops at the second check in a row whose values on the validation book, shape (scenes, displacements, measures), meet `goal`."""
    bases = base_states(setup, 0, TRAINING_GAMES, problem.minutes)
    starts = build_all(setup, problem, draw_book(problem, False, TRAINING_SCENES, 0, len(bases)), bases)
    book, times = book_of(setup, problem, "validation"), problem.books["validation"][1]
    checks: list[dict] = []

    def stop(actor: torch.nn.Module, iteration: int) -> bool:
        values = value_on(setup, problem, book, agent(problem.work, actor), times)
        team, own = float(score(values, price).mean()), float(values[..., OWN_VALUE].mean())
        checks.append({"iteration": iteration, "value": round(team, 1), "own": round(own, 1), "met": bool(goal(values))})
        print(f"  check {len(checks)}: {team:+.0f} for the team and {own:.0f} for itself on the validation book{', meets the goal' if checks[-1]['met'] else ''}", flush=True)
        return len(checks) >= 2 and checks[-1]["met"] and checks[-2]["met"]

    torch.manual_seed(settings.seed)
    first = CampActor(problem.work)
    with training(name, limit) as clock:
        actor, critic, log = train(setup, problem.work, starts.states, [WINDOW] * len(starts), OPPONENTS, pay, clock, settings, stop, check_every=check_every, tail=TAIL, actor=first, sent=starts.sent)
    KEPT.mkdir(parents=True, exist_ok=True)
    torch.save({"actor": actor.state_dict(), "critic": critic.state_dict()}, KEPT / f"{name}.pt")
    notes = {"minutes": round(clock.minutes(), 2), **clock.notes}
    print(f"{name}: {notes}")
    return Trained(actor, checks, log[:: max(1, len(log) // 40)], notes)


def load(problem: Problem, name: str) -> torch.nn.Module:
    actor = CampActor(problem.work)
    actor.load_state_dict(torch.load(KEPT / f"{name}.pt")["actor"])
    return actor


def judge(setup: rift.RiftSetup, problem: Problem, choosers: dict[str, Chooser], reference: str, price: float, groups: Callable[[Any], int], names: Sequence[str]) -> dict:
    """Reads the final book: the choosers and all plans on the same states. `reference` was chosen on the validation book."""
    book, times = book_of(setup, problem, "final"), problem.books["final"][1]
    plans = read(setup, problem, "final")
    values = {n: value_on(setup, problem, book, choose, times) for n, choose in choosers.items()} | plans
    print_table(plans, price)
    best = tested_best(np.stack([score(v, price) for v in plans.values()]))
    points = {n: score(v, price).mean(1) for n, v in values.items()}
    base, size = points[reference], len(best) // len(CELLS)
    group = np.array([groups(s) for c in CELLS for s in book[c.name][0][::times]])
    print(f"\nahead of '{reference}'" + " " * 12 + "over all scenes    regret    own  dragons  deaths   by cell" + " " * 18 + ", ".join(names))
    table = {}
    for n in sorted(points, key=lambda n: -points[n].mean()):
        ahead, half = interval(points[n] - base)
        cells = [round(float((points[n] - base)[k * size : (k + 1) * size].mean()), 1) for k in range(len(CELLS))]
        parts = [interval((points[n] - base)[group == g]) for g in range(len(names))]
        v = values[n]
        table[n] = {"value": round(float(points[n].mean()), 1), "ahead": round(ahead, 1), "half": round(half, 1), "regret": round(float((best - points[n]).mean()), 1), "gold_and_xp": round(float(v[..., TEAM_VALUE].mean()), 1), "own": round(float(v[..., OWN_VALUE].mean()), 1),
                    "dragons": round(float(v[..., DRAGONS].mean()), 3), "deaths": round(float(v[..., DEATHS].mean()), 3), "by_cell": cells, "by_group": [[round(x, 1) for x in p] for p in parts]}
        print(f"{n:34s}{ahead:+7.0f} ±{half:4.0f}{table[n]['regret']:14.0f}{table[n]['own']:7.0f}{table[n]['dragons']:+9.2f}{table[n]['deaths']:8.2f}   " + "  ".join(f"{c:+5.0f}" for c in cells) + "     " + "  ".join(f"{a:+5.0f} ±{h:3.0f}" for a, h in parts))
    gain, half = interval(best - base)
    np.savez_compressed(KEPT / f"final_{problem.name}.npz", **{n: v.astype(np.float32) for n, v in values.items()})
    return {"ruleset": setup.hash.hex(), "reference": reference, "price_of_a_dragon": price, "scenes": len(best), "displacements": times, "groups": list(names), "plans": list(plans), "best_plan_ahead": round(gain, 1), "best_plan_half": round(half, 1), "table": table}


Label = Callable[[int], str]


def probe(setup: rift.RiftSetup, problem: Problem, choose: Chooser, changes: dict[str, dict[str, dict]], label: Label, enemy: Style = Style.REACTIVE, count: int = 96) -> dict[str, dict[str, dict[str, float]]]:
    """The share of the first 60 s that each kind of job takes, when one circumstance of the same scenes is set to each of its values."""
    first = problem.books["final"][2] + 50_000
    bases = base_states(setup, first, 24, problem.minutes)
    scenes = draw_book(problem, False, count // 2, first, len(bases)) + draw_book(problem, True, count - count // 2, first, len(bases))
    out: dict[str, dict[str, dict[str, float]]] = {}
    for what, values in changes.items():
        out[what] = {}
        for name, change in values.items():
            there = [replace(s, **{k: v(s) if callable(v) else v for k, v in change.items()}) for s in scenes]
            jobs = play_on(setup, problem, build_all(setup, problem, there, bases), choose, enemy, 0.0).jobs[:12]
            kinds = np.vectorize(label)(jobs)
            out[what][name] = {str(k): round(float((kinds == k).mean()), 3) for k in np.unique(kinds)}
    return out


def print_probe(probes: dict[str, dict[str, dict[str, float]]]) -> None:
    for what, values in probes.items():
        shown = sorted({k for v in values.values() for k, x in v.items() if x >= 0.03})
        print(f"{what:30s}" + "".join(f"{k:>17s}" for k in shown))
        for name, shares in values.items():
            print(f"  {name:28s}" + "".join(f"{shares.get(k, 0.0):17.0%}" for k in shown))


def write(name: str, record: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(record, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
