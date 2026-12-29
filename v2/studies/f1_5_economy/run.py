"""Does gold that buys something move the value of a decision? Scripts only (docs/v2/f1_5_economy.md).

    "$LANESIM_PY" v2/studies/f1_5_economy/run.py --check                      # what each state holds, no value
    "$LANESIM_PY" v2/studies/f1_5_economy/run.py --out runs/v2/f1_5_economy   # every rollout, one process per part, then the tables
    "$LANESIM_PY" v2/studies/f1_5_economy/run.py --out runs/v2/f1_5_economy --read
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import lanesim

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "f0_selfplay")]
from shopper import ARMS, ITEM, Shopper, Shopping  # noqa: E402  (puts the folders of F0 and F1 on the path)
from laner import ALTERNATIVES  # noqa: E402
from rollout import EVERY, QUANTITIES, rollout  # noqa: E402
from scripts import ALTERNATIVES as F0_ALTERNATIVES, STEPS_PER_SECOND  # noqa: E402
from situations import SITUATIONS as F0_SITUATIONS, Situation, states  # noqa: E402
from state_layout import STATE  # noqa: E402
from common import FIELD, RULES, VALUES  # noqa: E402

ALTERNATIVES = {**ALTERNATIVES, "recall": F0_ALTERNATIVES["recall"]}
SITUATIONS = (*F0_SITUATIONS, Situation("trade_even", "trade", "60% HP on both sides, even waves", 7, 150, (0.60, 0.60), back=(300.0, 300.0)))
# The recall again, with a purse that buys nothing, one that a wave completes, and one that buys Lost Chapter.
PURSES = (250, 1150, 1300)
HEALTHY = Situation("healthy", "recall", "80% HP on both sides, even waves", 5, 150, (0.80, 0.80))
HURT = Situation("hurt", "recall", "30% HP against 70%, even waves", 5, 150, (0.30, 0.70))
RECALLS = tuple((s, purse) for s in (HEALTHY, HURT) for purse in PURSES)
RING = {"dorans_ring": 1}
# 1,200 gold in three forms: the finished item, its two parts and the rest in the purse, and unspent.
FORMS = {"item": ({**RING, "lost_chapter": 1}, 0), "parts": ({**RING, "amplifying_tome": 1, "sapphire_crystal": 1}, 500), "unspent": (RING, 1200)}
VERSUS = (("shop", "none"), ("trips", "none"), ("trips", "shop"))
VERSUS_SECONDS = 600
MARGIN, LAST = 20.0, 90
READ = ("discounted", "gold", "own_hp", "deaths", "kills")
Q = {name: index for index, name in enumerate(QUANTITIES)}
PARTS = (*ARMS, "extra")


def given(tick: int) -> int:
    """The gold everybody has been given by this tick, in hundredths."""
    paid = max(tick / lanesim.TICKS_PER_SECOND - VALUES["economy.passive_gold_start_ms"] / 1000, 0)
    return int(VALUES["economy.starting_gold"] + paid * VALUES["economy.passive_gold"] / 10)


def earned_before(wave: int) -> int:
    """Seven tenths of the gold of the waves before this one, in hundredths."""
    return int(0.7 * (wave - 1) * 3 * (VALUES["melee.gold"] + VALUES["caster.gold"]))


def outfit(snapshot: bytes, seat: int, wave: int, ours: tuple[dict, int | None], theirs: tuple[dict, int | None]) -> bytes:
    """The same state with items in both bags. A purse of None is what is left of the gold of the wave after the items.

    The champions keep their shares of HP and mana. The gold ever earned is the same for both
    sides, so that no lead is written into the state: a smaller purse has spent more.
    """
    state = np.frombuffer(snapshot, dtype=STATE).copy()
    champions = state["champions"][0]
    before = view(snapshot)
    tick = int(state["tick"][0])
    purses = {seat: ours, 1 - seat: theirs}
    cost = {t: sum(VALUES[f"item.{key}.cost"] * n for key, n in items.items()) for t, (items, _) in purses.items()}
    earned = max(earned_before(wave), *(cost[t] + 100 * (purse or 0) - given(tick) for t, (_, purse) in purses.items()))
    for t, (items, purse) in purses.items():
        natural = given(tick) + earned_before(wave) - cost[t]
        champions["gold"][t] = earned
        champions["gold_spent"][t] = given(tick) + earned - (natural if purse is None else 100 * purse)
        for key, count in items.items():
            champions["items"][t, ITEM[key]] = count
    after = view(state.tobytes())
    for t in (0, 1):
        for name in ("hp", "mana"):
            champions[name][t] = round(int(before[name][t]) * int(after[f"max_{name}"][t]) / int(before[f"max_{name}"][t]))
    return state.tobytes()


def view(snapshot: bytes) -> np.ndarray:
    game = lanesim.Game(RULES)
    game.restore(snapshot)
    return game.champions()


def dressed(situation: Situation, variants: int, ours=(RING, None), theirs=(RING, None)) -> list[bytes]:
    return [outfit(s, index % 2, situation.wave, ours, theirs) for index, s in enumerate(states(situation, variants))]


def branches(chosen: list[tuple[Situation, list[bytes]]], arm: str) -> dict:
    """Both alternatives of every situation, with this arm on both sides. Also what was spent and how often each side went home."""
    per, starts, out = len(chosen[0][1]), [s for _, group in chosen for s in group], {}
    for branch in (0, 1):
        window = [(slice(i * per, (i + 1) * per), Shopping(ALTERNATIVES[s.decision][branch][1](per), arm), int(ALTERNATIVES[s.decision][2] * STEPS_PER_SECOND))
                  for i, (s, _) in enumerate(chosen)]
        out["AB"[branch]], out["AB"[branch] + " trips"] = watched(starts, Shopper(2 * len(starts), arm), window)
    return out


def watched(starts, who, window, seconds: int = 300) -> tuple[np.ndarray, np.ndarray]:
    """The readings of a rollout, and (games, ours and theirs, gold spent and recalls) at its end."""
    last = {}

    def keep(env):
        last["env"] = env

    readings, _ = rollout(starts, who, window, seconds=seconds, watch=keep)
    info, games = last["env"].info, np.arange(len(starts))
    counts = info[:, :, [FIELD["gold_spent"], FIELD["recalls"]]]
    return readings, np.stack([counts[games, games % 2], counts[games, 1 - games % 2]], axis=1).copy()


class Two:
    """One player for our side and another for theirs. Ours sits at seat 0 of the even games and at seat 1 of the odd ones."""

    def __init__(self, games: int, ours: str, theirs: str):
        seats = np.arange(2 * games).reshape(games, 2)
        g = np.arange(games)
        self.rows = (seats[g, g % 2], seats[g, 1 - g % 2])
        self.players = (Shopper(games, ours), Shopper(games, theirs))

    def act(self, obs, mask):
        out = np.zeros((len(obs), 4), dtype=np.int32)
        for rows, who in zip(self.rows, self.players):
            out[rows] = who.act(obs[rows], mask[rows])
        return out


def play(part: str, variants: int, out: Path) -> None:
    begin, got = time.monotonic(), {}
    if part != "extra":
        chosen = [(s, dressed(s, variants)) for s in SITUATIONS]
        chosen += [(s, dressed(s, variants, (RING, purse), (RING, PURSES[0]))) for s, purse in RECALLS]
        got = branches(chosen, part)
    else:
        even = next(s for s in SITUATIONS if s.name == "wave_even")
        for name, form in FORMS.items():
            starts = dressed(even, variants, form, FORMS["unspent"])
            got[f"form {name}"] = rollout(starts, Shopper(2 * len(starts), "none"), [])[0]
        starts = dressed(even, variants)
        for ours, theirs in VERSUS:
            got[f"{ours} against {theirs}"], got[f"{ours} against {theirs} trips"] = watched(starts, Two(len(starts), ours, theirs), [], VERSUS_SECONDS)
    np.savez_compressed(out / f"{part}.npz", **got)
    print(f"{part}: {time.monotonic() - begin:.0f} s", flush=True)


def late(readings: np.ndarray, quantity: str, per: int) -> np.ndarray:
    """(situations, variants): the mean over the last 90 s and over the two seats, which are one observation."""
    kept = readings[-(LAST // EVERY + 1):, :, Q[quantity]].astype(float).mean(0)
    return kept.reshape(-1, per, 2).mean(2)


def cell(x: np.ndarray) -> list[float]:
    return [round(float(x.mean()), 2), round(float(1.96 * x.std(ddof=1) / np.sqrt(len(x))), 2)]


def called(c: list[float]) -> bool:
    return abs(c[0]) >= MARGIN and abs(c[0]) > c[1]


def tables(out: Path) -> dict:
    data = {part: np.load(out / f"{part}.npz") for part in PARTS}
    names = [s.name for s in SITUATIONS] + [f"{s.name}, {purse} gold" for s, purse in RECALLS]
    decisions = [s.decision for s in SITUATIONS] + ["recall with a purse"] * len(RECALLS)
    per = data["none"]["A"].shape[1] // len(names) // 2
    value = {arm: {q: late(data[arm]["A"], q, per) - late(data[arm]["B"], q, per) for q in READ} for arm in ARMS}
    result = {"margin": MARGIN, "averaged_over_last_s": LAST, "variants": per, "situations": {}, "purses": {}, "forms": {}, "versus": {}}
    moved = []
    print("Value of A over B, gold (discounted | undiscounted), and how far the shop moves the discounted value")
    for i, name in enumerate(names):
        row, signs = {"decision": decisions[i]}, []
        for arm in ARMS:
            row[arm] = {q: cell(value[arm][q][i]) for q in READ}
            row[arm]["spent_and_recalls"] = {b: [round(float(x), 2) for x in data[arm][f"{b} trips"][i * 2 * per:(i + 1) * 2 * per].mean(0).ravel()] for b in "AB"}
            if arm != "none":
                row[arm]["moved_by"] = cell(value[arm]["discounted"][i] - value["none"]["discounted"][i])
                signs.append(int(np.sign(row[arm]["moved_by"][0])) if called(row[arm]["moved_by"]) else 0)
        row["moves"] = abs(sum(signs)) == 2
        if row["moves"] and i < len(SITUATIONS):
            moved.append(name)
        result["situations"][name] = row
        print(f"  {name:<20}" + "  ".join(f"{arm} {row[arm]['discounted'][0]:4.0f}±{row[arm]['discounted'][1]:<2.0f}|{row[arm]['gold'][0]:4.0f}±{row[arm]['gold'][1]:<3.0f}"
              + (f"({row[arm]['moved_by'][0]:+.0f}±{row[arm]['moved_by'][1]:.0f})" if arm != "none" else "") for arm in ARMS) + ("  MOVES" if row["moves"] else ""))
    print("\nA fuller purse, against 250 gold: how far it moves the value of going home now over one wave later (discounted | undiscounted)")
    for i, (s, purse) in enumerate(RECALLS):
        if purse == PURSES[0]:
            base = len(SITUATIONS) + i
            continue
        at = len(SITUATIONS) + i
        row = {arm: {q: cell(value[arm][q][at] - value[arm][q][base]) for q in READ} for arm in ARMS}
        # What the purse is worth when the champion goes home now, against the same choice with nothing to buy.
        for arm in ARMS:
            row[arm]["at_home_now"] = {q: cell(late(data[arm]["A"], q, per)[at] - late(data[arm]["A"], q, per)[base]) for q in READ}
        result["purses"][f"{s.name}, {purse} gold"] = row
        print(f"  {s.name + ', ' + str(purse):<20}" + "  ".join(f"{arm} {row[arm]['discounted'][0]:4.0f}±{row[arm]['discounted'][1]:<2.0f}|{row[arm]['gold'][0]:4.0f}±{row[arm]['gold'][1]:<3.0f}" for arm in ARMS)
              + f"   purse itself, shop {row['shop']['at_home_now']['discounted'][0]:.0f}±{row['shop']['at_home_now']['discounted'][1]:.0f}|{row['shop']['at_home_now']['gold'][0]:.0f}±{row['shop']['at_home_now']['gold'][1]:.0f}")
    print("\n1,200 gold as Lost Chapter, as its two parts, and unspent, over 300 s in which nobody shops")
    extra = data["extra"]
    for a, b in (("item", "unspent"), ("parts", "unspent"), ("item", "parts")):
        row = {q: cell((late(extra[f"form {a}"], q, per) - late(extra[f"form {b}"], q, per))[0]) for q in READ}
        result["forms"][f"{a} over {b}"] = row
        print(f"  {a} over {b:<8} " + "  ".join(f"{q} {c[0]:.2f}±{c[1]:.2f}" for q, c in row.items()))
    print(f"\nOne arm against another over {VERSUS_SECONDS} s from wave_even: leads, then gold spent and recalls, ours and theirs")
    for ours, theirs in VERSUS:
        name = f"{ours} against {theirs}"
        row = {q: cell(late(extra[name], q, per)[0]) for q in READ}
        row["spent_and_recalls"] = [round(float(x), 2) for x in extra[f"{name} trips"].mean(0).ravel()]
        result["versus"][name] = row
        print(f"  {name:<20} " + "  ".join(f"{q} {c[0]:.2f}±{c[1]:.2f}" for q, c in row.items() if q in READ) + f"  {row['spent_and_recalls']}")
    trips = result["versus"]["trips against shop"]["gold"]
    result["gate"] = {"moved": moved, "decisions_move": len(moved) >= 2, "going_home_pays": called(trips) and trips[0] > 0}
    print(f"\ngate: {len(moved)} of {len(SITUATIONS)} situations move, two are needed; going home for an item leads by {trips[0]:.0f}±{trips[1]:.0f} undiscounted gold")
    return result


def check() -> None:
    """Prints what the states hold, and that the shares and the earned gold survive the new bag."""
    cases = [(s, (RING, None), (RING, None)) for s in SITUATIONS] + [(s, (RING, p), (RING, PURSES[0])) for s, p in RECALLS] + [(SITUATIONS[3], f, FORMS["unspent"]) for f in FORMS.values()]
    for situation, ours, theirs in cases:
        plain, full = states(situation, 1), dressed(situation, 1, ours, theirs)
        for seat in (0, 1):
            a, b = view(plain[seat]), view(full[seat])
            for name in ("hp", "mana"):
                assert np.allclose(a[name] / a[f"max_{name}"], b[name] / b[f"max_{name}"], atol=1e-4)
            assert b["gold"][0] == b["gold"][1]
        game = lanesim.Game(RULES)
        game.restore(full[0])
        c = game.champions()
        print(f"{situation.name:<18} {game.tick / 1800:.2f} min  level {c['level'][0]}  HP {c['hp'][0] / c['max_hp'][0]:.2f} {c['hp'][1] / c['max_hp'][1]:.2f}  "
              f"purses {c['spendable_gold'][0] / 100:.0f} {c['spendable_gold'][1] / 100:.0f}  items {c['items'][0].tolist()} {c['items'][1].tolist()}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out")
    parser.add_argument("--variants", type=int, default=64, help="states per situation, each played from both seats")
    parser.add_argument("--part", choices=PARTS, help="play this part only, and print no table")
    parser.add_argument("--read", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--save", help="write the tables as JSON to this file")
    args = parser.parse_args()
    if args.check or not args.out:
        check()
        return 0
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.part:
        play(args.part, args.variants, out)
        return 0
    if not args.read:
        running = [subprocess.Popen([sys.executable, __file__, "--out", args.out, "--variants", str(args.variants), "--part", part]) for part in PARTS]
        if any([p.wait() for p in running]):
            return 1
    result = tables(out)
    if args.save:
        Path(args.save).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
