"""What a trained agent does with the Orb, and what the decisions are worth when it plays on (docs/v2/f1_orb.md section 9).

    "$LANESIM_PY" v2/studies/f1_orb/agent.py behaviour ACTOR.pt --book BOOK     # against the timed scripts, with and without casts
    "$LANESIM_PY" v2/studies/f1_orb/agent.py values ACTOR.pt                    # the situations of run.py, the agent on both sides
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from laner import ALTERNATIVES, Casting  # noqa: E402  (puts f0_decisions and f0_pilots on the path)
from rollout import build, rollout  # noqa: E402
from run import SITUATIONS, called, late, mean_and_half, Readings  # noqa: E402
from scripts import SECTION, STEPS_PER_SECOND  # noqa: E402

import lanesim  # noqa: E402
from common import FIELD, RULES  # noqa: E402
from lanesim import start_book  # noqa: E402
from lanesim.rl import evaluate, policy  # noqa: E402

SCRIPTS = ("LAST_HITTER", "PUSHER", "HARASSER")
CASTS = [int(lanesim.Verb.CAST_AT_UNIT), int(lanesim.Verb.CAST_AT_POINT)]
RADIUS = RULES.values["orb.radius"] / 1000.0


def load(path: str, rows: int, greedy: bool, seed: int = 5) -> evaluate.ActorPlayer:
    weights = torch.load(path, map_location="cpu", weights_only=True)
    actor = policy.Actor(weights["encoder.weight"].shape[0])
    actor.load_state_dict(weights)
    device = torch.device("cuda")
    return evaluate.ActorPlayer(actor.to(device), rows, device, greedy, seed)


class Watched:
    """Passes the agent's choices on, counts what stands in each of its circles when it lands, and can forbid the casts."""

    def __init__(self, player, casts: bool, rows: int):
        self.player, self.casts = player, casts
        self.landed, self.champion, self.minions = (np.zeros(rows) for _ in range(3))

    def act(self, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
        area = obs[:, SECTION["areas"]].reshape(len(obs), 2, 4)[:, 0]
        lands = (area[:, 0] > 0) & (area[:, 3] <= lanesim.SUBTICKS_PER_TICK * 4 / (30 * 1000) + 1e-6)
        foe, theirs = obs[:, SECTION["enemy_champion"]], obs[:, SECTION["enemy_minions"]].reshape(len(obs), 16, 10)
        self.landed += lands
        self.champion += lands & (foe[:, 0] > 0) & (np.hypot(foe[:, 1] - area[:, 1], foe[:, 2] - area[:, 2]) <= RADIUS + 0.065)
        near = np.hypot(theirs[..., 4] - area[:, 1, None], theirs[..., 5] - area[:, 2, None]) <= RADIUS + 0.048
        self.minions += lands * ((theirs[..., 0] > 0) & near).sum(1)
        if not self.casts:
            mask = mask.copy()
            mask[:, CASTS] = 0
        return self.player.act(obs, mask)


def behaviour(path: str, book_path: str) -> list[dict]:
    book, ticks, rows = start_book.read(book_path, RULES), 18000, []
    starts, names = book.snapshots * len(SCRIPTS), [s for s in SCRIPTS for _ in book.snapshots]
    for greedy, casts in ((True, True), (False, True), (True, False)):
        env = lanesim.VecEnv(RULES, len(starts), episode_ticks=ticks, seed=9, threads=4, starts=starts, starts_in_order=True)
        who = Watched(load(path, len(starts), greedy), casts, len(starts))
        final = evaluate.play(env, who, ticks, names, True).final
        for i, name in enumerate(SCRIPTS):
            part = slice(i * len(book.snapshots), (i + 1) * len(book.snapshots))
            f = final[part]
            lead, half = mean_and_half(f[:, 0, FIELD["gold"]] - f[:, 1, FIELD["gold"]])
            row = {"against": name, "greedy": greedy, "casts_allowed": casts, "gold_lead": round(float(lead)), "half": round(float(half))}
            row |= {k: round(float(f[:, 0, FIELD[k]].mean()), 2) for k in ("creep_score", "casts", "deaths", "kills")}
            landed = who.landed[part].sum()
            row |= {"hits_champion": round(float(who.champion[part].sum() / max(landed, 1)), 2), "minions_per_cast": round(float(who.minions[part].sum() / max(landed, 1)), 2)}
            rows.append(row)
            print(row, flush=True)
    return rows


def values(path: str, variants: int) -> dict:
    per, starts, out = 2 * variants, build(SITUATIONS, variants), {}
    for greedy in (True, False):
        got = []
        for branch in (0, 1):
            window = [(slice(i * per, (i + 1) * per), Casting(ALTERNATIVES[s.decision][branch][1](per), "mixed"), int(ALTERNATIVES[s.decision][2] * STEPS_PER_SECOND))
                      for i, s in enumerate(SITUATIONS)]
            readings = rollout(starts, load(path, 2 * len(starts), greedy, 43), window)[0].view(Readings)
            readings.variants = per
            got.append(readings)
        for i, s in enumerate(SITUATIONS):
            cells = {q: [round(float(x), 2) for x in mean_and_half(late(got[0], q)[i] - late(got[1], q)[i])] for q in ("discounted", "gold", "own_hp", "deaths", "kills")}
            out.setdefault(s.name, {})["greedy" if greedy else "sampled"] = cells | {"called": called(*cells["discounted"])}
            print(f"{s.name:<18} {'greedy' if greedy else 'sampled':<8}" + "  ".join(f"{q} {m:.2f}±{h:.2f}" for q, (m, h) in cells.items()), flush=True)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("behaviour", "values"))
    parser.add_argument("actor")
    parser.add_argument("--book")
    parser.add_argument("--variants", type=int, default=64)
    parser.add_argument("--save")
    args = parser.parse_args()
    result = behaviour(args.actor, args.book) if args.what == "behaviour" else values(args.actor, args.variants)
    if args.save:
        Path(args.save).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
