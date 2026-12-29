"""The repaired learner of MC1a on every final book that was ever read, beside the runs that were judged there (docs/v2/mc1_mc2_more.md section 3).

Each run of MC1a was judged on starts of its own, and books differ in how hard they are. Here the same starts are compared.
Only the book "repaired" was new to this learner's judge. The others are description. It trains nothing.

    "$LANESIM_PY" studies/rift_learning/mc1a_books.py            # half a minute, after mc1a.py --repaired
    "$LANESIM_PY" studies/rift_learning/mc1a_books.py --memory   # half a minute: is it better on the starts that it trained on than on new ones of the same kind?
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from learner import CampActor, agent, play
from mc1a import KEPT, TRAINING_STARTS, book, lost
from sequence import ALONE, GROUPS, RESULTS, V2, WORK, build, draw, rules, worth

from lanesim import rift

EARLIER = {"final": "mc1a_jobs", "again": "mc1a_again", "third": "mc1a_third"}


def memory(setup: rift.RiftSetup, net: torch.nn.Module) -> None:
    """The network against the script on all starts that it trained on, and on as many new ones of the same kind. If it were short of starts, it would be better on the old ones."""
    out, leads = {}, []
    for name, first in (("trained on", 100_000), ("new", 200_000)):
        starts = [draw(setup, "like training", first + n) for n in range(TRAINING_STARTS)]
        with ThreadPoolExecutor(8) as pool:
            states = list(pool.map(lambda s: build(setup, s), starts))
        seconds = [s.seconds for s in starts]
        got = {}
        for who, choose in (("network", agent(WORK, net)), ("script", rules(setup, starts[:1])["script"])):
            played = play(setup, WORK, states, seconds, choose, threads=8)
            got[who] = worth(played.at(seconds)) - worth(played.champions[0])
        lead = (got["network"] - got["script"]) / got["script"].mean()
        leads.append(lead)
        out[name] = {"starts": len(lead), "script earns": round(float(got["script"].mean()), 1), "ahead of the script": [round(float(x), 4) for x in (lead.mean(), 1.96 * lead.std(ddof=1) / np.sqrt(len(lead)))]}
    old, new = leads
    out["better on the old ones by"] = [round(float(x), 4) for x in (old.mean() - new.mean(), 1.96 * np.sqrt(old.var(ddof=1) / len(old) + new.var(ddof=1) / len(new)))]
    print(out)
    (RESULTS / "mc1a_memory.json").write_text(json.dumps({"ruleset": setup.hash.hex(), **out}, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    setup = rift.load_setup(V2 / "data", ALONE)
    net = CampActor(WORK)
    net.load_state_dict(torch.load(KEPT / "mc1a_repaired.pt"))
    if "--memory" in sys.argv:
        memory(setup, net)
        return
    parts: dict[str, list[np.ndarray]] = {k: [] for k in ("best", "repaired", "script", "best pay per second that fits", "group")}
    out: dict[str, dict] = {}
    with ThreadPoolExecutor(8) as pool:
        for name in (*EARLIER, "repaired"):
            starts, states, rows = book(name, setup, pool)
            seconds = [s.seconds for s in starts]
            played = play(setup, WORK, states, seconds, agent(WORK, net), threads=8)
            got = {"repaired": worth(played.at(seconds)) - worth(played.champions[0]), "group": np.array([r["group"] for r in rows])} | {k: np.array([r[k] for r in rows]) for k in ("best", "script", "best pay per second that fits")}
            for k, v in got.items():
                parts[k].append(v)
            out[name] = {k: round(lost(got["best"], got[k]), 4) for k in ("repaired", "script", "best pay per second that fits")}
            if name in EARLIER:
                before = np.array(json.loads((RESULTS / f"{EARLIER[name]}.json").read_text(encoding="utf-8"))["agent"])
                gain = got["repaired"] - before
                out[name] |= {"judged there": round(lost(got["best"], before), 4), "ahead of it, share of the best": [round(float(x), 4) for x in (gain.mean() / got["best"].mean(), 1.98 * gain.std(ddof=1) / np.sqrt(len(gain)) / got["best"].mean())]}
            print(name, out[name], flush=True)
    whole = {k: np.concatenate(v) for k, v in parts.items()}
    lead = whole["repaired"] - whole["script"]
    out["all"] = {"starts": len(lead), **{k: round(lost(whole["best"], whole[k]), 4) for k in ("repaired", "script", "best pay per second that fits")},
                  "ahead of the script, share of the best": [round(float(x), 4) for x in (lead.mean() / whole["best"].mean(), 1.98 * lead.std(ddof=1) / np.sqrt(len(lead)) / whole["best"].mean())],
                  "by group": {g: {k: round(lost(whole["best"][whole["group"] == g], whole[k][whole["group"] == g]), 4) for k in ("repaired", "script", "best pay per second that fits")} for g in GROUPS},
                  "finds the best order": round(float((whole["repaired"] > whole["best"] - 5.0).mean()), 3), "script finds it": round(float((whole["script"] > whole["best"] - 5.0).mean()), 3)}
    print("all", out["all"])
    (RESULTS / "mc1a_books.json").write_text(json.dumps({"ruleset": setup.hash.hex(), **out}, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
