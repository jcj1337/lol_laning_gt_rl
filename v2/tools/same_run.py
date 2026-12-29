"""Checks that two run folders hold the same training run, as accept_f0.sh needs after a resume.

    "$LANESIM_PY" tools/same_run.py RESUMED_DIR UNBROKEN_DIR

The two checkpoints must hold the same parameters, the same running games and the same
memory of them, bit for bit, and the metrics lines must agree in everything but measured
seconds. The games must also be part-way through their episodes: a run whose games begin
again at a checkpoint would pass the comparison with a run that does the same.
"""

import json
import sys
from pathlib import Path

import torch

from lanesim.rl import checkpoint, train
from lanesim.rl.diagnostics import FIELD

WALL_CLOCK_KEYS = ("wall_s", "wall_total_s", "agent_transitions_per_s", "environment_steps_per_s")


def lines_of(folder: Path) -> list[dict]:
    lines = [json.loads(text) for text in (folder / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    return [json.dumps({key: value for key, value in line.items() if key not in WALL_CLOCK_KEYS}) for line in lines]


def main() -> int:
    first, second = (Path(arg) for arg in sys.argv[1:3])
    a = torch.load(first / "checkpoint.pt", weights_only=True)
    b = torch.load(second / "checkpoint.pt", weights_only=True)
    problems = []
    for network in ("actor", "critic"):
        if not all(torch.equal(a[network][name], b[network][name]) for name in a[network]):
            problems.append(f"the {network}s differ")
    if checkpoint.unpack_games(a["games"]) != checkpoint.unpack_games(b["games"]):
        problems.append("the saved games differ")
    if not (torch.equal(a["actor_h"], b["actor_h"]) and torch.equal(a["critic_h"], b["critic_h"])):
        problems.append("the hidden states differ")
    if lines_of(first) != lines_of(second):
        problems.append("the metrics lines differ")

    ages = train.Trainer.resume(first / "checkpoint.pt").env.info[:, 0, FIELD["ticks"]]
    if not (ages > 0).any():
        problems.append("every saved game is at the start of an episode")
    if problems:
        print("FAILED: " + "; ".join(problems))
        return 1
    print(f"the two runs are identical after {a['iteration']} iterations, and the saved games are from {int(ages.min())} to {int(ages.max())} ticks into their episodes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
