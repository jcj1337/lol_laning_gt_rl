"""One function per chart. Each reads tracked records through `Records`, which remembers what it opened, and returns
the numbers docs/evidence.md quotes. `manifest()` is the traceability record: figure -> source hashes -> numbers."""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Callable, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from lanegame.paths import ARTIFACTS  # noqa: E402

OUT = os.path.join(ARTIFACTS, "evidence")

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
ARM = {"sp": ("pure self-play", BLUE), "om": ("opponent modelling", ORANGE)}
SEEDS = [str(i) for i in range(6)]

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 160, "savefig.bbox": "tight", "lines.linewidth": 2,
})


class Records:
    def __init__(self):
        self.opened: Dict[str, str] = {}

    def load(self, *parts: str):
        path = os.path.join(ARTIFACTS, *parts)
        with open(path, "rb") as f:
            raw = f.read()
        self.opened["/".join((ARTIFACTS,) + parts)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)


def _r(x, n=2):
    return round(float(x), n)


def wave_actions(rec: Records, fig) -> dict:
    """A's minion HP minus B's on the lane, turn by turn, when A plays one wave action and B last-hits."""
    traces = rec.load("reference", "examples.json")["wave_actions"]

    def lead(row):
        hp = {"A": 0, "B": 0}
        for side, n in re.findall(r"([AB])(\d+)", row["lane"]):
            hp[side] += int(n)
        return hp["A"] - hp["B"]

    series = {name: [lead(r) for r in t["rows"]] for name, t in traces.items()}
    assert series["Last Hit"] == series["Thin"]
    ax = fig.subplots()
    turns = range(len(series["Shove"]))
    for label, key, color in (("Last Hit, Thin (identical from an even start)", "Last Hit", INK2),
                              ("Slow Push", "Slow Push", AQUA), ("Shove", "Shove", BLUE)):
        ax.plot(turns, series[key], color=color, label=label, marker="o", ms=4)
    crashes = [r["turn"] for r in traces["Shove"]["rows"] if r.get("crash_hp") and r["crash_hp"][0] > 0]
    for t in crashes:
        ax.annotate("crash", (t, series["Shove"][t]), textcoords="offset points", xytext=(0, 8), ha="center",
                    color=INK)
    ax.set(title="Wave advantage by wave action, opponent on Last Hit", xlabel="turn",
           ylabel="A's minion HP minus B's on the lane")
    ax.legend(loc="upper left")
    return {"final_lead": {k: v[-1] for k, v in series.items()}, "shove_crash_turns": crashes,
            "gold_A_minus_B": {k: _r(t["totals"]["gold"][0] - t["totals"]["gold"][1], 4) for k, t in traces.items()}}


def freeze_rules(rec: Records, fig) -> dict:
    """How long a scripted freeze holds, and whether it survives one walk-up Shove."""
    ex = rec.load("reference", "examples.json")
    hold = [r for r in ex["freeze_hold"] if r["gap"] == "equal" and r["rule"] == "thin"]
    levels = sorted({r["level"] for r in hold})
    sizes = sorted({r["held_hp"] for r in hold})
    grid = np.array([[next(r["turns_held"] for r in hold if r["level"] == lv and r["held_hp"] == s)
                      for s in sizes] for lv in levels])
    left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.6]})
    left.imshow(grid, cmap="Blues", vmin=0, vmax=40, aspect="auto")
    for i in range(len(levels)):
        for j in range(len(sizes)):
            left.text(j, i, grid[i, j], ha="center", va="center", color="white" if grid[i, j] > 20 else INK)
    left.set(xticks=range(len(sizes)), xticklabels=sizes, yticks=range(len(levels)), yticklabels=levels,
             xlabel="HP of the enemy wave held", ylabel="champion level",
             title="Turns of 40 a freeze holds")
    left.grid(False)

    brk = ex["freeze_break"]
    cols = sorted({(r["L"], r["C_B"]) for r in brk})
    rows = [(h, who) for h in sorted({r["held_hp"] for r in brk}) for who in ("keep", "guard")]
    surv = np.array([[next(r[who]["survives"] for r in brk if r["held_hp"] == h and (r["L"], r["C_B"]) == c)
                      for c in cols] for h, who in rows])
    right.imshow(surv, cmap="Blues", vmin=0, vmax=1.6, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(cols)):
            right.text(j, i, "holds" if surv[i, j] == 1 else "breaks" if surv[i, j] == 0 else f"{surv[i, j]:.2f}",
                       ha="center", va="center", color=INK if surv[i, j] else INK2, fontsize=7)
    right.set(xticks=range(len(cols)), xticklabels=[f"{c}\n(L{lv})" for lv, c in cols],
              yticks=range(len(rows)),
              yticklabels=[f"{h} HP, {'guarded' if w == 'guard' else 'kept passively'}" for h, w in rows],
              xlabel="wave capacity of the breaker (its level)", title="One walk-up Shove against the freeze")
    right.grid(False)
    guard_limit = max(c for (h, w), row in zip(rows, surv) if w == "guard" for (lv, c), s in zip(cols, row) if s == 1)
    return {"turns_held_small_waves": [int(grid[:, :2].min()), int(grid[:, :2].max())],
            "turns_held_20hp_by_level": {str(lv): int(grid[i, -1]) for i, lv in enumerate(levels)},
            "guard_holds_up_to_capacity": guard_limit,
            "all_cells_are_0_or_1": bool(np.isin(surv, (0, 1)).all())}


VERDICTS = ["conditional wave management", "conditional freezing and the reply to freezes", "selective trading",
            "Recall timing", "concession under threat"]
CONTROLS = (("uniform_own", "uniform random", "s"), ("shove_own", "always Shove", "^"),
            ("early_own", "snapshot after 28,672 transitions", "D"))


def battery_verdicts(rec: Records, fig) -> dict:
    """The gap by which the best fixed alternative beats the policy, per verdict: 12 finals and 3 controls."""
    rep = rec.load("m5", "strategic_main.json")
    ctl = rec.load("audit_2026-12-10", "t4b_summary.json")
    margin = rep["rule"]["margin"]
    assert margin == ctl["margin"]
    ax = fig.subplots()
    out = {"margin": margin, "finals_holding": {}, "controls": {}}
    for i, verdict in enumerate(VERDICTS):
        for arm, dy in (("sp", -0.24), ("om", -0.08)):
            v = rep["replication"]["replication"][arm][verdict]
            gaps = [v["per_seed_gap"][s] for s in SEEDS]
            ax.scatter(gaps, [i + dy] * 6, s=28, color=ARM[arm][1], edgecolor="white", linewidth=0.8, zorder=3,
                       label=f"{ARM[arm][0]} finals (6 seeds)" if i == 0 else None)
            out["finals_holding"][f"{arm}|{verdict}"] = v["replication"]["n_holds"]
        for (key, label, marker), dy in zip(CONTROLS, (0.08, 0.2, 0.32)):
            gap = ctl["results"][key]["verdicts"][verdict]["rule_at_50_turns"]["gap"]
            ax.scatter([gap], [i + dy], s=34, marker=marker, color=INK2, edgecolor="white", linewidth=0.8, zorder=3,
                       label=f"control: {label}" if i == 0 else None)
            out["controls"][f"{label}|{verdict}"] = _r(gap)
    ax.axvline(margin, color=INK, linewidth=1, linestyle="--")
    ax.text(margin + 0.015, -0.55, f"pass line {margin}", color=INK, va="top")
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set(yticks=range(len(VERDICTS)), yticklabels=[v.replace(" and the reply", "\nand the reply") for v in VERDICTS],
           ylim=(len(VERDICTS) - 0.4, -0.7), xlabel="gold the best fixed alternative gains over the policy's own choice",
           title="Strategic battery: trained finals and three controls")
    ax.grid(axis="y", visible=False)
    fig.legend(loc="outside lower center", ncol=2)
    return out


FREEZE_FAMILIES = (("B_freeze", "Holding a freeze\n(natural states)"),
                   ("B_frozen", "Frozen on\n(natural states)"),
                   ("F_freeze_c", "Constructed freeze start"))


def freeze_alternatives(rec: Records, fig) -> dict:
    """Every fixed alternative of the three freeze families against the policy's own choice (seed mean, 95%)."""
    fam = rec.load("m5", "strategic_main.json")["family_summary"]
    axes = fig.subplots(1, 3)
    out = {}
    for ax, (key, title) in zip(axes, FREEZE_FAMILIES):
        names = list(fam[f"sp|{key}"]["candidates"])
        for arm, dy in (("sp", -0.15), ("om", 0.15)):
            cands = fam[f"{arm}|{key}"]["candidates"]
            ax.errorbar([cands[n]["mean"] for n in names], [i + dy for i in range(len(names))],
                        xerr=[cands[n]["ci"] for n in names], fmt="o", ms=5, color=ARM[arm][1], elinewidth=1.5,
                        label=ARM[arm][0])
            best = fam[f"{arm}|{key}"]["best"]
            out[f"{arm}|{key}"] = {"best": best, "mean": _r(cands[best]["mean"]), "ci": _r(cands[best]["ci"]),
                                   "seeds_positive": cands[best]["pos"]}
        ax.axvline(0, color=AXIS, linewidth=1)
        ax.axvline(0.2, color=INK, linewidth=1, linestyle="--")
        ax.set(yticks=range(len(names)), yticklabels=[n.replace("1t:", "1 turn: ").replace("plan:", "plan: ")
                                                      for n in names],
               ylim=(len(names) - 0.5, -0.5), title=title, xlabel="gold over the policy's choice")
        ax.grid(axis="y", visible=False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    return out


def selfplay_statistics(rec: Records, fig) -> dict:
    """Plain statistics of 32 self-play games of sp:0."""
    sp = rec.load("reference", "selfplay.json")
    a, b, c = fig.subplots(1, 3)
    share = sp["decisions"]["wave_share"]
    names = [("last_hit", "Last Hit"), ("thin", "Thin"), ("slow_push", "Slow Push"), ("shove", "Shove")]
    bars = a.bar([n for _, n in names], [100 * share[k] for k, _ in names], color=BLUE, width=0.6)
    a.bar_label(bars, fmt="%.0f%%", color=INK)
    a.set(title="Wave action chosen", ylabel="% of wave decisions", ylim=(0, 45))
    a.grid(axis="x", visible=False)
    cps = [t for t in sorted(sp["checkpoints"], key=int) if int(t) <= 300]
    b.plot([int(t) for t in cps], [sp["checkpoints"][t]["level"] for t in cps], color=BLUE, marker="o", ms=4)
    b.axvline(sp["L14"]["median"], color=INK, linewidth=1, linestyle="--")
    b.text(sp["L14"]["median"] + 6, 9.6, f"level 14 at turn {sp['L14']['median']:.0f}\n(median, end of the lane phase)",
           color=INK, fontsize=7)
    b.set(title="Mean champion level", xlabel="turn", ylim=(9, 18.5))
    inc = sp["income_per_turn"]
    ts = [t for t in sorted(inc, key=int) if int(t) <= 300]
    c.plot([int(t) for t in ts], [inc[t] for t in ts], color=BLUE, marker="o", ms=4)
    c.set(title="Gold earned per turn so far", xlabel="turn", ylim=(0, 0.5))
    fr = sp["decisions"]["freezes"]
    return {"games": sp["n_games"], "wave_share": {n: _r(share[k], 3) for k, n in names},
            "level_14_turn_median": sp["L14"]["median"], "income_per_turn_at_94": _r(inc["94"], 3),
            "earned_split": {k: _r(v, 3) for k, v in sp["earned_split"].items()},
            "freeze_episodes_per_100_seat_turns": _r(fr["episodes_per_100_seat_turns"]),
            "freeze_mean_length": _r(fr["mean_length"]), "freeze_four_or_more_share": _r(fr["four_or_more_share"]),
            "recall_hp_median": _r(sp["decisions"]["recalled_hp"]["median"]),
            "deaths_per_1000": _r(sp["per_1000"]["deaths"], 1)}


ENDPOINTS = (("Gain against scripted styles", (("P1", "modelling minus self-play", ORANGE),)),
             ("Cost against competent play", (("P2a", "against competent opponents", ORANGE),
                                              ("P2b", "head to head", ORANGE))),
             ("An attacker's lead over its target", (("X_sp", ARM["sp"][0], BLUE), ("X_om", ARM["om"][0], ORANGE))))


def m5_endpoints(rec: Records, fig) -> dict:
    """The registered M5 endpoints seed by seed, with the seed mean and its 95% interval."""
    ends = rec.load("m5", "analysis_main.json")["endpoints"]
    out = {}
    for ax, (title, rows) in zip(fig.subplots(1, 3), ENDPOINTS):
        for i, (key, label, color) in enumerate(rows):
            e = ends[key]
            ax.scatter([i - 0.12] * 6, [e["per_seed"][s] for s in SEEDS], s=26, color=color, edgecolor="white",
                       linewidth=0.8, zorder=3)
            ax.errorbar([i + 0.12], [e["mean"]], yerr=[e["ci"]], fmt="o", ms=6, color=INK, elinewidth=1.5, zorder=4)
            ax.annotate(f"{e['mean']:+.2f}", (i + 0.12, e["mean"]), textcoords="offset points", xytext=(8, -3),
                        color=INK)
            out[key] = {"mean": _r(e["mean"]), "L": _r(e["L"]), "U": _r(e["U"]), "seeds_positive": e["pos"],
                        "class": e.get("class")}
        ax.axhline(0, color=AXIS, linewidth=1)
        ax.set(xticks=range(len(rows)), xticklabels=[r[1].replace(" ", "\n", 1) for r in rows],
               xlim=(-0.6, len(rows) - 0.4), title=title)
        ax.grid(axis="x", visible=False)
        lo, hi = ax.get_ylim()
        ax.set_ylim(min(lo, -0.5), max(hi, 0.5))
    fig.supylabel("gold lead at turn 114", color=INK2, fontsize=9)
    return out


def learning_curves(rec: Records, fig) -> dict:
    """The monitoring curves: lead at turn 114 against the fixed panel, seed mean and 95% interval."""
    mon = rec.load("m5", "monitoring_main.json")
    ax = fig.subplots()
    out = {}
    for arm in ("sp", "om"):
        pts = sorted((int(k.split("|")[1]), v["panel mean"]) for k, v in mon["curve_summary"].items()
                     if k.startswith(arm + "|"))
        x = [n / 1e6 for n, _ in pts]
        mean = np.array([v["mean"] for _, v in pts])
        ci = np.array([v["ci"] for _, v in pts])
        ax.plot(x, mean, color=ARM[arm][1])
        ax.fill_between(x, mean - ci, mean + ci, color=ARM[arm][1], alpha=0.15, linewidth=0)
        ax.annotate(ARM[arm][0], (x[-1], mean[-1]), textcoords="offset points", xytext=(6, -3), color=INK)
        out[arm] = {"first": _r(mean[0]), "last": _r(mean[-1]),
                    "final_minus_75pct": _r(mon["convergence"][arm]["mean"]),
                    "final_minus_75pct_interval": [_r(mon["convergence"][arm]["L"]), _r(mon["convergence"][arm]["U"])],
                    "verdict": mon["convergence"][arm]["verdict"]}
    ax.set(title="Lead against the fixed monitoring panel during training",
           xlabel="training transitions (millions)", ylabel="gold lead at turn 114", xlim=(0, 41))
    return out


FIGURES: Dict[str, tuple] = {
    "fig1_wave_actions": (wave_actions, (6.4, 3.4)),
    "fig2_freeze_rules": (freeze_rules, (10.5, 3.4)),
    "fig3_battery_verdicts": (battery_verdicts, (8, 5)),
    "fig4_freeze_alternatives": (freeze_alternatives, (11, 3.9)),
    "fig5_selfplay_statistics": (selfplay_statistics, (10.5, 3)),
    "fig6_m5_endpoints": (m5_endpoints, (10, 3.4)),
    "fig7_learning_curves": (learning_curves, (6.8, 3.4)),
}


def manifest(save: Callable[[str, object], None] = lambda name, fig: None) -> dict:
    out = {}
    for name, (draw, size) in FIGURES.items():
        rec = Records()
        fig = plt.figure(figsize=size, layout="constrained")
        numbers = draw(rec, fig)
        save(name, fig)
        plt.close(fig)
        out[name] = {"file": f"{name}.png", "sources": rec.opened, "numbers": numbers}
    return out


def write() -> Dict[str, str]:
    os.makedirs(OUT, exist_ok=True)
    paths = {}

    def save(name, fig):
        paths[name] = os.path.join(OUT, name + ".png")
        fig.savefig(paths[name], metadata={"Software": None})

    data = manifest(save)
    paths["manifest"] = os.path.join(OUT, "figures.json")
    with open(paths["manifest"], "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=1)
        f.write("\n")
    return paths
