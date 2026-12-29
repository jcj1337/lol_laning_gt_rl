"""Makes replays of scenes of MC1b and MC2 for the viewer, with the learner's decisions and with a plan's.

The learner chose on the env's observation, and a replay is recorded by the engine. So the choices are taken
from the env first, 24 looks of 5 s, and the recorder carries them out again. The two games have to end with
the same numbers, and this is checked. `results/shown.json` keeps the choices, so the replays can be made
again without the trained networks.

    "$LANESIM_PY" studies/rift_learning/show.py --choose    # after the final evaluation: which scenes, and what each did there
    "$LANESIM_PY" studies/rift_learning/show.py             # the replays from the record, into v2/viewer/public/replays/rift
"""

import argparse
import json
from collections.abc import Sequence
from typing import Any

import numpy as np
from learner import INTERVAL, REST, SCRIPT, clear, farm, hunt, push
from scenes import RESULTS, V2, Problem, play_to_the_moment

from lanesim import rift
from lanesim.rift import RiftRecorder, Style, Task
from lanesim.rift.rewards import CHAMPION

LIBRARY = V2 / "viewer" / "public" / "replays" / "rift"


def task_of(job: int) -> tuple | None:
    """A job of the env as the recorder takes it. None is the script."""
    if job == SCRIPT:
        return None
    if job == REST:
        return Task.REST, 0, 0.0, 0.0
    first, task = max((f, t) for f, t in ((farm(0), Task.FARM), (push(0), Task.PUSH), (clear(0), Task.CLEAR), (hunt(0), Task.HUNT)) if f <= job)
    return task, job - first, 0.0, 0.0


def record(setup: rift.RiftSetup, problem: Problem, number: int, scene: Any, jobs: Sequence[int], enemy: Style) -> tuple[RiftRecorder, int]:
    """Plays base game `number` to its moment, sets the scene, and carries out one job for each look. Then scripts play on for 60 s. Returns the tick of the scene."""
    game = RiftRecorder(setup, 700_000 + number)
    play_to_the_moment(game, number, problem.minutes)
    problem.arrange(game, setup, scene)
    start, seat = game.tick, problem.work.seat
    for job in jobs:
        everybody: list = [None] * 10
        everybody[seat] = task_of(int(job)) if game.champions()[seat, CHAMPION["alive"]] > 0 else task_of(REST)
        game.play(INTERVAL, everybody, styles=(Style.REACTIVE, enemy), gather=False)
    game.play(60 * 30, styles=(Style.REACTIVE, enemy))
    return game, start
