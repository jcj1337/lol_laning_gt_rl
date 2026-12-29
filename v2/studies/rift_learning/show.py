"""Makes replays of scenes of MC1b and MC2 for the viewer: what the learner did there, and what the plan or rule did that it is compared with.

The learner chose on the env's observation, and a replay is recorded by the engine. So the choices are taken
from the env first, 24 looks of 5 s, and the recorder carries them out again. The two games have to end with
the same numbers, and this is checked. `results/shown.json` keeps the choices, so the replays can be made
again without the trained networks.

No scene is picked by eye. All final scenes are ranked by how far the learner is ahead of the plan. The
library gets the one nine tenths of the way up and the one a tenth of the way up: a good and a bad one, and neither
the best nor the worst.

    "$LANESIM_PY" studies/rift_learning/show.py --choose crossroads    # after its final evaluation: which scenes, and what each did there
    "$LANESIM_PY" studies/rift_learning/show.py --choose objective     # the same for MC2
    "$LANESIM_PY" studies/rift_learning/show.py                        # the replays from the record, into v2/viewer/public/replays/rift
"""

import argparse
import json
from collections.abc import Sequence
from typing import Any

import crossroads
import numpy as np
import objective
from decide import load
from learner import INTERVAL, REST, SCRIPT, agent, clear, farm, hunt, push
from scenes import CELLS, KEPT, RESULTS, V2, Problem, base_states, build_all, draw_book, play_on, play_to_the_moment, team_lead
from values import price_of, score

from lanesim import rift
from lanesim.rift import RiftRecorder, Style, Task

LIBRARY = V2 / "viewer" / "public" / "replays" / "rift"
RECORD = RESULTS / "shown.json"
BASES = 48
SHOWN = ((crossroads.PROBLEM, crossroads.simple_rules, "mc1b_team", "paid for the team", "mc1b_judged"), (objective.PROBLEM, objective.simple_rules, "mc2_priced", "the dragon at its price", "mc2_judged"))
"""For each problem its simple rules, the network, its name in the record of the final book, and that record."""
TITLES = {"crossroads": "The jungler's next job", "objective": "The wave or the dragon"}
AFTER = 60.0


def task_of(job: int) -> tuple | None:
    """A job of the env as the recorder takes it. None is the script."""
    if job == SCRIPT:
        return None
    if job == REST:
        return Task.REST, 0, 0.0, 0.0
    first, task = max((f, t) for f, t in ((farm(0), Task.FARM), (push(0), Task.PUSH), (clear(0), Task.CLEAR), (hunt(0), Task.HUNT)) if f <= job)
    return task, job - first, 0.0, 0.0


def record(setup: rift.RiftSetup, problem: Problem, number: int, scene: Any, jobs: Sequence[Sequence[int]], enemy: Style) -> tuple[RiftRecorder, int]:
    """Plays base game `number` to its moment, sets the scene, and carries out the jobs of the ten seats for each look. Then scripts play on for 60 s. Returns the tick of the scene."""
    game = RiftRecorder(setup, 700_000 + number)
    play_to_the_moment(game, number, problem.minutes)
    problem.arrange(game, setup, scene)
    start = game.tick
    for everybody in jobs:
        game.play(INTERVAL, [task_of(int(job)) for job in everybody], styles=(Style.REACTIVE, enemy), gather=False)
    game.play(60 * 30, styles=(Style.REACTIVE, enemy))
    return game, start


def scene_of(problem: Problem, cell: int, at: int) -> Any:
    count, _, first = problem.books["final"]
    return draw_book(problem, CELLS[cell].held, count, first + 10_000 * cell, BASES)[at]


def choose(setup: rift.RiftSetup, only: str) -> None:
    """Chooses the scenes of one problem. What was chosen for the other one stays."""
    shown = [row for row in json.loads(RECORD.read_text(encoding="utf-8"))["shown"] if row["problem"] != only] if RECORD.exists() else []
    for problem, rules, network, name, judged in SHOWN:
        if problem.name != only:
            continue
        kept = np.load(KEPT / f"final_{problem.name}.npz")
        plan = json.loads((RESULTS / f"{judged}.json").read_text(encoding="utf-8"))["reference"]
        points = {n: score(kept[n], price_of(problem)).mean(1) for n in (name, plan)}
        ahead = points[name] - points[plan]
        order = np.argsort(ahead, kind="stable")
        bases = base_states(setup, problem.books["final"][2], BASES, problem.minutes)
        for tenth in (9, 1):
            pick = int(order[len(order) * tenth // 10])
            cell, at = divmod(pick, problem.books["final"][0])
            scene = scene_of(problem, cell, at)
            states = build_all(setup, problem, [scene], bases)
            players = {name: agent(problem.work, load(problem, network)), plan: rules(setup)[plan] if plan in rules(setup) else problem.plans(setup, [scene])[plan]()}
            for who, chooser in players.items():
                played = play_on(setup, problem, states, chooser, CELLS[cell].enemy, AFTER)
                shown.append({"problem": problem.name, "cell": cell, "scene": at, "who": who, "learner": who == name, "good": tenth == 9, "value": round(float(points[who][pick])), "ahead": round(float(ahead[pick])),
                              "jobs": played.everybody[:24, 0].tolist(), "lead_at_the_end": round(float(team_lead(played.champions[-1, 0])), 1)})
    RECORD.write_text(json.dumps({"ruleset": setup.hash.hex(), "shown": shown}, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(shown)} replays chosen")


def make(setup: rift.RiftSetup) -> None:
    kept = json.loads(RECORD.read_text(encoding="utf-8"))
    if kept["ruleset"] != setup.hash.hex():
        raise SystemExit("the choices were made under other rules")
    LIBRARY.mkdir(parents=True, exist_ok=True)
    index = json.loads((LIBRARY / "index.json").read_text(encoding="utf-8")) if (LIBRARY / "index.json").exists() else []
    entries = []
    for row in kept["shown"]:
        problem = next(p for p, *_ in SHOWN if p.name == row["problem"])
        scene = scene_of(problem, row["cell"], row["scene"])
        game, start = record(setup, problem, problem.books["final"][2] + scene.base, scene, row["jobs"], CELLS[row["cell"]].enemy)
        lead = float(team_lead(game.champions()))
        if abs(lead - row["lead_at_the_end"]) > 1.0:
            raise RuntimeError(f"the replay ends {lead:.0f} ahead and the env's game ended {row['lead_at_the_end']:.0f} ahead")
        file = f"{problem.name}_{'good' if row['good'] else 'bad'}_{'learner' if row['learner'] else 'plan'}.rift"
        data = game.save()
        (LIBRARY / file).write_bytes(data)
        who = f"the learner {row['who']}" if row["learner"] else f"the plan or rule '{row['who']}'"
        result = f"The learner is {abs(row['ahead'])} gold {'ahead of' if row['ahead'] > 0 else 'behind'} it here."
        entries.append({"file": file, "title": f"{TITLES[problem.name]}, {'a good scene' if row['good'] else 'a bad scene'}: {'learner' if row['learner'] else 'plan'}",
                        "description": f"Two minutes decided by {who}, then scripts. {result}", "start_tick": start, "focus": {"team": 0, "champion": problem.work.seat}})
        print(f"{file}: {len(data) / 1e3:.0f} kB, verified {rift.verify_rift_replay(data)}")
    names = {e["file"] for e in entries}
    (LIBRARY / "index.json").write_text(json.dumps([e for e in index if e["file"] not in names] + entries, indent=1), encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--choose", choices=[problem.name for problem, *_ in SHOWN])
    args = parser.parse_args()
    setup = rift.load_setup(V2 / "data")
    if args.choose:
        choose(setup, args.choose)
    make(setup)


if __name__ == "__main__":
    main()
