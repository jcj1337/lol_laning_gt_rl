"""Two questions asked after the values of run.py were read (docs/v2/f1_5_economy.md section 8), over the nine recalls.

    "$LANESIM_PY" v2/studies/f1_5_economy/followup.py --out runs/v2/f1_5_economy --actor WIDENED.pt

no casts: the same scripted player without the Orb, and nobody shops. Is it the Orb that makes going home worth so much?
agent: the trained agent of F1 plays on, with the same purchases or none. Does a fuller purse still raise the value?
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import ALTERNATIVES, PURSES, RECALLS, RING, SITUATIONS, STEPS_PER_SECOND, READ, cell, dressed, late, rollout  # noqa: E402
from shopper import Shopping, shop  # noqa: E402
from laner import Casting, Laner  # noqa: E402
from scripts import View  # noqa: E402

PARTS = ("no casts", "agent, no shop", "agent, shop")
CHOSEN = tuple((s, None, None) for s in SITUATIONS if s.decision == "recall") + tuple((s, purse, PURSES[0]) for s, purse in RECALLS)
NAMES = [s.name for s in SITUATIONS if s.decision == "recall"] + [f"{s.name}, {purse} gold" for s, purse in RECALLS]


class Agent:
    """The trained agent, greedy. It never learned to buy, so a script buys for it when it is at home."""

    def __init__(self, actor: str, rows: int, shops: bool):
        import torch
        from lanesim.rl import evaluate, policy
        weights = torch.load(actor, map_location="cpu", weights_only=True)
        network = policy.Actor(weights["encoder.weight"].shape[0])
        network.load_state_dict(weights)
        device = torch.device("cuda")
        self.player, self.shops = evaluate.ActorPlayer(network.to(device), rows, device, True, 5), shops

    def act(self, obs, mask):
        out = self.player.act(obs, mask)
        return shop(View(obs, mask), out) if self.shops else out


def play(part: str, variants: int, out: Path, actor: str) -> None:
    per = 2 * variants
    starts = [s for situation, ours, theirs in CHOSEN for s in dressed(situation, variants, (RING, ours), (RING, theirs))]
    got = {}
    for branch in (0, 1):
        scripts = [ALTERNATIVES["recall"][branch][1](per) for _ in CHOSEN]
        steps = int(ALTERNATIVES["recall"][2] * STEPS_PER_SECOND)
        inside = [Casting(s, "off") if part == "no casts" else Shopping(s, "shop" if part == "agent, shop" else "none") for s in scripts]
        who = Laner(2 * len(starts), "off") if part == "no casts" else Agent(actor, 2 * len(starts), part == "agent, shop")
        got["AB"[branch]] = rollout(starts, who, [(slice(i * per, (i + 1) * per), s, steps) for i, s in enumerate(inside)])[0]
    np.savez_compressed(out / f"followup {part}.npz", **got)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--actor", required=True, help="an actor of F1, widened to this interface with a low logit for the new verbs")
    parser.add_argument("--variants", type=int, default=64)
    parser.add_argument("--part", choices=PARTS)
    parser.add_argument("--read", action="store_true")
    parser.add_argument("--save")
    args = parser.parse_args()
    out = Path(args.out)
    if args.part:
        play(args.part, args.variants, out, args.actor)
        return 0
    if not args.read:
        running = [subprocess.Popen([sys.executable, __file__, "--out", args.out, "--actor", args.actor, "--variants", str(args.variants), "--part", part]) for part in PARTS]
        if any([p.wait() for p in running]):
            return 1
    result = {}
    for part in PARTS:
        data = np.load(out / f"followup {part}.npz")
        value = {q: late(data["A"], q, args.variants) - late(data["B"], q, args.variants) for q in READ}
        result[part] = {name: {q: cell(value[q][i]) for q in READ} for i, name in enumerate(NAMES)}
        for i, (s, purse, _) in enumerate(CHOSEN):
            if purse not in (None, PURSES[0]):
                base = NAMES.index(f"{s.name}, {PURSES[0]} gold")
                result[part][NAMES[i]]["against_250"] = {q: cell(value[q][i] - value[q][base]) for q in ("discounted", "gold")}
        for name, row in result[part].items():
            print(f"{part:<15} {name:<20}" + "  ".join(f"{q} {c[0]:.2f}±{c[1]:.2f}" for q, c in row.items() if q in READ)
                  + (f"  against 250: {row['against_250']}" if "against_250" in row else ""))
    if args.save:
        Path(args.save).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
