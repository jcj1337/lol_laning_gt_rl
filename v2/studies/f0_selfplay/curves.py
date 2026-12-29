"""Draws a self-play run's lead over each controller, against agent transitions and against wall-clock time.

    "$LANESIM_PY" v2/studies/f0_selfplay/curves.py RUN_DIR OUT.svg [--before PANEL.json NAME]

RUN_DIR holds the evaluation.jsonl of lanesim.rl.train. Greedy play, with 95% intervals.
`--before` adds the player NAME of a file of `panel.py` as the point before training.
"""

import argparse
import json
from pathlib import Path

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLORS = {"STILL": "#257de0", "PASSIVE": "#f47230", "LAST_HITTER": "#00b894", "PUSHER": "#f2a600"}
NAMES = {"STILL": "Still", "PASSIVE": "Passive", "LAST_HITTER": "Last-hitter", "PUSHER": "Pusher"}
WIDTH, HEIGHT, LEFT, TOP, PLOT_W, PLOT_H, GAP = 1040, 460, 70, 100, 380, 290, 120


def steps(low: float, high: float) -> list[float]:
    step = next(size for size in (1, 2, 5, 10, 20, 50, 100, 200, 250, 500, 1000) if (high - low) / size <= 7)
    first = int(-(-low // step))
    return [step * index for index in range(first, int(high // step) + 1)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("out")
    parser.add_argument("--before", nargs=2, metavar=("PANEL", "NAME"))
    parser.add_argument("--title", default="Self-play, seed 0")
    args = parser.parse_args()
    points = [json.loads(text) for text in (Path(args.run) / "evaluation.jsonl").read_text(encoding="utf-8").splitlines()]
    curves = {}
    for name in points[0]["controllers"]:
        rows = [point["by_controller"][name]["greedy"] for point in points]
        curves[name] = [(row["gold_lead_per_10_min"], 1.96 * row["gold_lead_per_10_min_se"]) for row in rows]
    transitions, minutes = [point["agent_transitions"] / 1e6 for point in points], [point["run_s"] / 60 for point in points]
    if args.before:
        panel = {row["controller"]: row for row in json.loads(Path(args.before[0]).read_text(encoding="utf-8")) if row["player"] == args.before[1]}
        for name, curve in curves.items():
            curve.insert(0, (panel[name]["gold_lead_per_10_min"], 1.96 * panel[name]["gold_lead_per_10_min_se"]))
        transitions, minutes = [0.0, *transitions], [0.0, *minutes]
    low = min(value - error for curve in curves.values() for value, error in curve) - 50
    high = max(value + error for curve in curves.values() for value, error in curve) + 50
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" font-family="sans-serif" font-size="12">',
           f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>',
           f'<text x="{LEFT}" y="26" font-size="16" fill="{INK}">{args.title}: earned-gold lead over each timed controller</text>',
           f'<text x="{LEFT}" y="80" fill="{MUTED}">gold per 10 minutes, greedy play, 40 starts per point, 95% interval</text>']
    for index, name in enumerate(curves):
        out.append(f'<circle cx="{LEFT + 5 + index * 110}" cy="50" r="4" fill="{COLORS[name]}"/><text x="{LEFT + 15 + index * 110}" y="54" fill="{INK}">{NAMES[name]}</text>')
    axes = ((transitions, "agent transitions of training, millions"),
            (minutes, "wall-clock time, minutes, evaluations included"))
    for at, (xs, label) in enumerate(axes):
        left = LEFT + at * (PLOT_W + GAP)
        def x(value): return left + PLOT_W * value / max(xs)
        def y(value): return TOP + PLOT_H * (high - value) / (high - low)
        for tick in steps(low, high):
            out.append(f'<line x1="{left}" x2="{left + PLOT_W}" y1="{y(tick):.1f}" y2="{y(tick):.1f}" stroke="{AXIS if tick == 0 else GRID}"/>')
            out.append(f'<text x="{left - 8}" y="{y(tick) + 4:.1f}" text-anchor="end" fill="{MUTED}">{tick:g}</text>')
        for tick in steps(0, max(xs)):
            out.append(f'<text x="{x(tick):.1f}" y="{TOP + PLOT_H + 18}" text-anchor="middle" fill="{MUTED}">{tick:g}</text>')
        out.append(f'<text x="{left + PLOT_W / 2}" y="{TOP + PLOT_H + 40}" text-anchor="middle" fill="{INK}">{label}</text>')
        for name, curve in curves.items():
            color = COLORS[name]
            for value, (lead, error) in zip(xs, curve):
                out.append(f'<line x1="{x(value):.1f}" x2="{x(value):.1f}" y1="{y(lead - error):.1f}" y2="{y(lead + error):.1f}" stroke="{color}" stroke-opacity="0.5"/>')
            line = " ".join(f"{x(value):.1f},{y(lead):.1f}" for value, (lead, _) in zip(xs, curve))
            out.append(f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>')
            out += [f'<circle cx="{x(value):.1f}" cy="{y(lead):.1f}" r="4" fill="{color}" stroke="#ffffff" stroke-width="2"><title>{NAMES[name]}: {lead:.0f} ± {error:.0f} at {value:.1f}</title></circle>'
                    for value, (lead, error) in zip(xs, curve)]
        # The names at the ends, moved apart where two curves end close together.
        ends = sorted((y(curve[-1][0]), name) for name, curve in curves.items())
        placed = -1e9
        for height, name in ends:
            placed = max(height, placed + 14)
            out.append(f'<text x="{left + PLOT_W + 10}" y="{placed + 4:.1f}" fill="{INK}">{NAMES[name]} {curves[name][-1][0]:.0f}</text>')
    Path(args.out).write_text("\n".join([*out, "</svg>\n"]), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
