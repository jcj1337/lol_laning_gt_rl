"""Is "fight for it" the best answer only because the enemy script never turns around (docs/v2/macro_results.md section 5)?

    "$LANESIM_PY" studies/rift_macro/turn.py            # from v2/, about two minutes

run.py says that two of us beat four of them at the dragon. A trace showed why: the two throw the Orb
from the edge of the pit, and the four go on hitting the dragon. Here the same two situations are
played with one change. Their mid and their carry hunt the two of us who stand near for 40 s, and
their jungler and support stay at the dragon. Everything else is as in run.py.

Written before the first run. With two of us at home we expect that "fight for it" is no longer the best
answer when both teams play on by script. With four of us near we expect that it stays the best, by less.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
from run import EVERY, MARGIN, MEASURES, POLICIES, SUMMARY, V2, interval, play_branch
from situations import AT_THE_DRAGON, OUR_JUNGLE, OUR_SUPPORT, SITUATIONS, THEIR_CARRY, THEIR_MID, Step, base_state, hunt, situation_state

from lanesim import rift

HUNTERS = {THEIR_MID: OUR_JUNGLE, THEIR_CARRY: OUR_SUPPORT}
THEY_TURN = AT_THE_DRAGON | {seat: [Step(hunt(prey), 40.0), *AT_THE_DRAGON[seat]] for seat, prey in HUNTERS.items()}
CHOSEN = [s for s in SITUATIONS if s.name.startswith("contest__")]
LAST = 300


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants", type=int, default=48)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    setup = rift.load_setup(V2 / "data")
    out: dict = {"ruleset": setup.hash.hex(), "variants": args.variants, "seconds": LAST, "situations": []}
    with ThreadPoolExecutor(args.threads) as pool:
        bases = list(pool.map(lambda n: base_state(setup, n), range(args.variants)))
        for s in CHOSEN:
            states = [situation_state(setup, s, base, n) for n, base in enumerate(bases)]
            for enemy, steps in {"they stay at the dragon": s.enemy, "two of them turn": THEY_TURN}.items():
                changed = replace(s, enemy=steps)
                print(f"\n{s.name}, {enemy}")
                for policy in POLICIES:
                    gain = {}
                    for option in s.options:
                        rows = np.array(list(pool.map(lambda state, c=changed, o=option, p=policy: play_branch(setup, state, c, o, p, LAST), states)))
                        gain[option] = rows[:, LAST // EVERY] - rows[:, 0]
                    worth = {o: g[:, MEASURES.index("gold_xp")] for o, g in gain.items()}
                    fight, others = worth["fight for it"], {o: w for o, w in worth.items() if o != "fight for it"}
                    second = max(others, key=lambda o: others[o].mean())
                    lead, half = interval(fight - others[second])
                    verdict = "too close" if abs(lead) <= max(half, MARGIN) else "fight for it" if lead > 0 else second
                    row = {"situation": s.name, "enemy": enemy, "policy": policy, "best_other": second, "fight_ahead_by": round(lead), "half_interval": round(half), "verdict": verdict,
                           "gold_xp": {o: round(float(w.mean())) for o, w in worth.items()},
                           "kills_when_fighting": round(float(gain["fight for it"][:, MEASURES.index("kills")].mean()), 2), "dragons_when_fighting": round(float(gain["fight for it"][:, MEASURES.index("dragons")].mean()), 2)}
                    out["situations"].append(row)
                    print(f"  {policy:13s} fight {row['gold_xp']['fight for it']:+6d}, best other {second} {row['gold_xp'][second]:+6d}, ahead by {lead:+6.0f} ±{half:.0f}, kills {row['kills_when_fighting']:+.2f}, dragons {row['dragons_when_fighting']:+.2f} -> {verdict}")
    (SUMMARY.parent / "turn.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
