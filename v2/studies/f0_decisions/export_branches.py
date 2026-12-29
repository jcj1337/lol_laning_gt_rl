"""Saves the branches of one situation as replays for the viewer (docs/v2/f0_decisions.md section 10).

    "$LANESIM_PY" v2/studies/f0_decisions/export_branches.py trade_ahead "60M greedy" --out DIR

The situation is played again with 16 variants from both seats. Of the variants whose side
that decides sits at seat 0, the one with the median gold difference between A and B at the
end is saved, once per branch, so that the choice of the example does not favour a result.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

import lanesim

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "f0_pilots"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "f0_selfplay"))
from common import RULES, RULESET_PATH  # noqa: E402
from export_replays import commands_between  # noqa: E402
from rollout import BRANCHES, PLAYERS, QUANTITIES, player, rollout, scripts_of  # noqa: E402
from situations import SITUATIONS, Prepared, jitters, states  # noqa: E402
from state_layout import STATE, ticks_of  # noqa: E402

VARIANTS, DELAY = 16, 5


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("situation", choices=[s.name for s in SITUATIONS])
    parser.add_argument("policy", choices=PLAYERS)
    parser.add_argument("--branches", nargs="+", default=list(BRANCHES), choices=BRANCHES)
    parser.add_argument("--seconds", type=int, default=120, help="from the decision")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    situation = next(s for s in SITUATIONS if s.name == args.situation)
    starts = states(situation, VARIANTS)
    kept, ends = {}, {}
    for branch in dict.fromkeys(["A", "B", *args.branches]):
        ticks = kept[branch] = []
        readings, _ = rollout(starts, player(args.policy, len(starts), "cpu", 43), scripts_of(branch, (situation,), len(starts)), args.seconds,
                              watch=lambda env, ticks=ticks: ticks.append(ticks_of(env, DELAY)[:, ::2].copy()))
        ends[branch] = readings[-1, ::2]
    gold = ends["A"][:, QUANTITIES.index("gold")] - ends["B"][:, QUANTITIES.index("gold")]
    chosen = int(np.argsort(gold, kind="stable")[len(gold) // 2])
    prepared = Prepared(situation, mirrored=False)
    ruleset = RULESET_PATH.read_bytes().decode("utf-8")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    for branch in args.branches:
        recorder = lanesim.Recorder(ruleset)
        for commands, ticks in prepared.log:
            recorder.step(commands, ticks)
        recorder.step(prepared.place(jitters(VARIANTS)[chosen]), 1)
        before = np.frombuffer(starts[2 * chosen], dtype=STATE)[0]
        game = lanesim.Game(RULES)
        for after in np.concatenate([part[:, chosen] for part in kept[branch]]):
            recorder.step(commands_between(game, before, after), 1)
            before = after
        game.restore(before.tobytes())
        data = recorder.save()
        if recorder.digest() != game.digest() or lanesim.Player(data).run_to_end() != "finished":
            raise RuntimeError("the replay is not the branch that was played")
        path = Path(args.out) / f"{situation.name}_{args.policy.replace(' ', '_')}_{branch}.lsreplay"
        path.write_bytes(data)
        end = dict(zip(QUANTITIES, ends[branch][chosen]))
        print(f"{path.name}: decision at {starts_at(starts[2 * chosen])}, {len(data) // 1024} KB, after {args.seconds} s: gold lead {end['gold']:.0f}, "
              f"kills {end['kills']:.0f}, deaths {end['deaths']:.0f}, own HP {end['own_hp']:.2f}. A minus B {gold[chosen]:.0f}")
    return 0


def starts_at(state: bytes) -> str:
    seconds = int(np.frombuffer(state, dtype=STATE)[0]["tick"]) // lanesim.TICKS_PER_SECOND
    return f"{seconds // 60}:{seconds % 60:02d}"


if __name__ == "__main__":
    raise SystemExit(main())
