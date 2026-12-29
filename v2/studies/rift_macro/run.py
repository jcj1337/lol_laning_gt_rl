"""Values the macro decisions of situations.py by playing every alternative (docs/v2/macro_results.md).

    "$LANESIM_PY" studies/rift_macro/run.py --check         # what the states hold and whether orders are carried out, no value
    "$LANESIM_PY" studies/rift_macro/run.py                 # every branch, about ten minutes, then the tables
    "$LANESIM_PY" studies/rift_macro/run.py --read          # the tables again

A branch is a situation, an alternative, a policy for each team and a variant. All branches of a variant
begin with the same bytes. The policies play whatever an alternative does not say, during it and after
it, so a value always belongs to the policies that played on.
"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from lanesim import rift
from lanesim.rift.rewards import CHAMPION, TEAM, XP_IN_GOLD, score

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "rift_rewards")]
from situations import SITUATIONS, TICKS_PER_SECOND, VARIANTS, Situation, Steps, base_state, quiet_jobs, situation_state  # noqa: E402
from variants import OPENAI_FIVE, TERRITORY  # noqa: E402

V2 = Path(__file__).resolve().parents[2]
RAW = V2.parent / "runs" / "v2" / "rift_macro" / "values.npz"
SUMMARY = V2 / "studies" / "rift_macro" / "results" / "decisions.json"

POLICIES = {"script": ("script", "script"), "quiet": ("quiet", "quiet"), "only we act": ("script", "quiet"), "only they act": ("quiet", "script")}
"""Who plays on: (we, they). The script takes objectives, fights and groups. The quiet policy farms."""
OWN = "own choice"
LAST, EVERY = 480, 10
HORIZONS = (60, 120, 180, 300, 480)
MEASURES = ("gold", "gold_xp", "territory", "openai_five", "kills", "towers", "dragons", "pit", "won")
MARGIN = 100.0
"""Gold for a team. At lane level it was 20, one melee minion (research_framework.md section 3.3). Here five champions add up. Assumed."""


def measure(game: rift.RiftGame) -> np.ndarray:
    """Our lead over them in every measure, summed over the team where a champion has it."""
    champions, teams = game.champions(), game.teams()
    ours = champions[:5].sum(axis=0) - champions[5:].sum(axis=0)
    both = teams[0] - teams[1]
    lead = {
        "gold": ours[CHAMPION["gold"]],
        "gold_xp": ours[CHAMPION["gold"]] + XP_IN_GOLD * ours[CHAMPION["xp"]],
        "kills": both[TEAM["kills"]],
        "towers": both[TEAM["towers_taken"]],
        "dragons": both[TEAM["dragons"]],
        "pit": both[TEAM["grubs"]] + both[TEAM["heralds"]] + both[TEAM["barons"]],
        "won": both[TEAM["won"]],
    }
    for spec in (TERRITORY, OPENAI_FIVE):
        scores = score(spec, champions, teams)
        lead[spec.name] = scores[:5].sum() - scores[5:].sum()
    return np.array([lead[name] for name in MEASURES])


class Orders:
    """Carries the steps of some champions and says which job each has now."""

    def __init__(self, steps: Steps) -> None:
        self.left = {seat: list(todo) for seat, todo in steps.items()}
        self.began = dict.fromkeys(steps, 0.0)
        self.seen: set[int] = set()

    def jobs(self, seconds: float, camps: np.ndarray) -> dict[int, tuple]:
        out = {}
        for seat, todo in self.left.items():
            while todo:
                step = todo[0]
                dead = step.until_dead is not None and camps[step.until_dead, 0] == 0
                if step.until_dead is not None and not dead:
                    self.seen.add(step.until_dead)
                if seconds - self.began[seat] < step.seconds and not (dead and step.until_dead in self.seen):
                    out[seat] = step.job
                    break
                todo.pop(0)
                self.began[seat] = seconds
        return out


@dataclass(frozen=True)
class Branch:
    situation: int
    option: str
    policy: str
    variant: int


def play_branch(setup: rift.RiftSetup, state: bytes, situation: Situation, option: str, policy: str, last: int = LAST, watch=None) -> np.ndarray:
    game = rift.RiftGame(setup, 1)
    game.restore(state)
    start = game.tick
    rows = [measure(game)]

    def note(second: int, now: rift.RiftGame) -> None:
        if watch is not None:
            watch(second, now)
        if second % EVERY == 0:
            rows.append(measure(now))

    go_on(game, situation, option, policy, last, note)
    if game.tick - start != last * TICKS_PER_SECOND and game.winner is None:
        raise RuntimeError(f"{situation.name}, {option}: the game stopped, failure {game.failure}")
    return np.array(rows)


def go_on(game: rift.RiftGame | rift.RiftRecorder, situation: Situation, option: str, policy: str, seconds: int, note=lambda second, game: None) -> None:
    """Plays an alternative and then the policies, and calls `note` after every second."""
    ours = Orders(situation.options.get(option, {}))
    theirs = Orders(situation.enemy)
    for second in range(seconds):
        given: list = [None] * 10
        for team, name in enumerate(POLICIES[policy]):
            if name == "quiet":
                given[5 * team : 5 * team + 5] = quiet_jobs(game, team)
        camps = game.camps()
        for seat, job in {**ours.jobs(second, camps), **theirs.jobs(second, camps)}.items():
            given[seat] = job
        game.play(TICKS_PER_SECOND, given)
        note(second + 1, game)


def branches(situation: Situation) -> list[str]:
    return [*situation.options, OWN]


def play_all(setup: rift.RiftSetup, variants: int, threads: int) -> None:
    began = time.perf_counter()
    with ThreadPoolExecutor(threads) as pool:
        bases = list(pool.map(lambda n: base_state(setup, n), range(variants)))
        states = {(k, n): situation_state(setup, s, bases[n], n) for k, s in enumerate(SITUATIONS) for n in range(variants)}
        todo = [Branch(k, option, policy, n) for k, s in enumerate(SITUATIONS) for option, policy, n in product(branches(s), POLICIES, range(variants))]
        print(f"{len(todo):,} branches of {LAST} s, states ready after {time.perf_counter() - began:.0f} s", flush=True)
        done = pool.map(lambda b: play_branch(setup, states[b.situation, b.variant], SITUATIONS[b.situation], b.option, b.policy), todo)
        rows = np.empty((len(todo), LAST // EVERY + 1, len(MEASURES)), dtype=np.float32)
        for n, values in enumerate(done):
            rows[n] = values
            if (n + 1) % 500 == 0:
                print(f"  {n + 1:,} branches after {time.perf_counter() - began:.0f} s", flush=True)
    RAW.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RAW, rows=rows, situation=[b.situation for b in todo], option=[b.option for b in todo], policy=[b.policy for b in todo], variant=[b.variant for b in todo], ruleset=setup.hash.hex())
    print(f"{len(todo) * LAST * TICKS_PER_SECOND / 1e6:.0f} million ticks in {time.perf_counter() - began:.0f} s")


def student(count: int) -> float:
    """How many standard errors a 95% interval reaches with so few values: 2.07 for 24, 1.96 for very many. A series in 1 / (count - 1)."""
    z, n = 1.959964, count - 1
    return z + (z**3 + z) / (4 * n) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * n**2)


def interval(values: np.ndarray) -> tuple[float, float]:
    """The mean and half of its 95% interval over variants."""
    return float(values.mean()), float(student(len(values)) * values.std(ddof=1) / np.sqrt(len(values)))


def read() -> dict:
    raw = np.load(RAW)
    rows, options, policies = raw["rows"].astype(float), raw["option"], raw["policy"]
    out: dict = {"ruleset": str(raw["ruleset"]), "variants": int(raw["variant"].max()) + 1, "horizons": HORIZONS, "margin_gold": MARGIN, "situations": []}
    for k, s in enumerate(SITUATIONS):
        def of(option: str, policy: str, k: int = k) -> np.ndarray:
            return rows[(raw["situation"] == k) & (options == option) & (policies == policy)]

        entry: dict = {"name": s.name, "decision": s.decision, "level": s.level, "circumstance": s.circumstance, "advice": s.advice, "expected": s.expected, "policies": {}}
        for policy in POLICIES:
            gain = {o: of(o, policy) - of(o, policy)[:, :1] for o in branches(s)}
            entry["policies"][policy] = {
                o: {str(h): {m: [round(v, 2) for v in interval(gain[o][:, h // EVERY, i])] for i, m in enumerate(MEASURES)} for h in HORIZONS} for o in branches(s)
            }
            entry["policies"][policy]["against the best"] = {
                str(h): compare(s, gain, h) for h in HORIZONS
            }
        out["situations"].append(entry)
    SUMMARY.parent.mkdir(exist_ok=True)
    # One line for each situation. An indented file of these numbers has 50,000 lines.
    head = json.dumps({k: v for k, v in out.items() if k != "situations"})[:-1]
    lines = ",\n".join(json.dumps(entry, separators=(",", ":")) for entry in out["situations"])
    SUMMARY.write_text(f'{head}, "situations": [\n{lines}\n]}}\n', encoding="utf-8", newline="\n")
    return out


def compare(s: Situation, gain: dict[str, np.ndarray], horizon: int) -> dict:
    """For each measure: the best alternative, how far the next is behind, and what the advice and the own choice lose."""
    out = {}
    for i, name in enumerate(MEASURES[:4]):
        at = {o: g[:, horizon // EVERY, i] for o, g in gain.items()}
        ranked = sorted(s.options, key=lambda o: -at[o].mean())
        lead, half = interval(at[ranked[0]] - at[ranked[1]])
        out[name] = {"best": ranked[0], "second": ranked[1], "ahead_by": round(lead, 2), "half_interval": round(half, 2),
                     "advice_loses": round(float(at[ranked[0]].mean() - at[s.advice].mean()), 2), "own_choice_loses": round(float(at[ranked[0]].mean() - at[OWN].mean()), 2)}
    return out


def show(summary: dict, horizon: int = 300) -> None:
    print(f"Earned gold and XP ahead, {horizon} s after the decision, in gold for the team ({summary['variants']} variants). * the best is ahead by more than its 95% interval and {MARGIN:.0f} gold.")
    for entry in summary["situations"]:
        print(f"\n{entry['name']} ({entry['level']}): {entry['circumstance']}. Advice: {entry['advice']}. Expected: {entry['expected']}.")
        for policy, values in entry["policies"].items():
            best = values["against the best"][str(horizon)]["gold_xp"]
            sure = best["ahead_by"] > max(best["half_interval"], MARGIN)
            cells = "  ".join(f"{o}: {v[str(horizon)]['gold_xp'][0]:+6.0f} ±{v[str(horizon)]['gold_xp'][1]:4.0f}" for o, v in values.items() if o != "against the best")
            print(f"  {policy:13s} {cells}  -> {best['best']}{'*' if sure else ''}")


def check(setup: rift.RiftSetup) -> None:
    """What a state holds and what the champions of an alternative did in the first minute. It prints no value."""
    base = base_state(setup, 0)
    game = rift.RiftGame(setup, 1)
    for s in SITUATIONS:
        state = situation_state(setup, s, base, 0)
        game.restore(state)
        champions, camps, minions = game.champions(), game.camps(), game.minions()
        print(f"\n{s.name}: {s.circumstance}")
        print("  levels", champions[:, CHAMPION["level"]].astype(int), "HP", np.round(champions[:, CHAMPION["hp"]] / champions[:, CHAMPION["max_hp"]], 2), "camps there", [rift.CAMP_NAMES[c] for c in np.flatnonzero(camps[:, 0])])
        print("  minions (top, middle, bottom) ours", [int(((minions[:, 0] == 0) & (minions[:, 1] == k)).sum()) for k in range(3)], "theirs", [int(((minions[:, 0] == 1) & (minions[:, 1] == k)).sum()) for k in range(3)])
        for option in s.options:
            notes: list[str] = []

            def watch(second: int, g: rift.RiftGame, seats: tuple[int, ...] = tuple(s.options[option]), notes: list[str] = notes) -> None:
                if second in (15, 30, 45, 60, 90):
                    c, dragon = g.champions(), g.camps()[rift.DRAGON]
                    where = " ".join(f"{rift.ROLES[k]}({c[k, CHAMPION['x']]:.0f},{c[k, CHAMPION['y']]:.0f})" if c[k, CHAMPION["alive"]] else f"{rift.ROLES[k]}(dead)" for k in seats)
                    m = g.minions()
                    mid = [int(((m[:, 0] == team) & (m[:, 1] == 1)).sum()) for team in (0, 1)]
                    notes.append(f"    {second:3d} s {where} | dragon {dragon[1]:.0f} HP | middle {mid[0]} against {mid[1]} minions")

            play_branch(setup, state, s, option, "script", 90, watch)
            print(f"  {option}")
            print("\n".join(notes))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--read", action="store_true")
    parser.add_argument("--variants", type=int, default=VARIANTS)
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--at", type=int, default=300, choices=HORIZONS)
    args = parser.parse_args()
    setup = rift.load_setup(V2 / "data")
    if args.check:
        check(setup)
        return
    if not args.read:
        play_all(setup, args.variants, args.threads)
    show(read(), args.at)


if __name__ == "__main__":
    main()
