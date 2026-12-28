"""Draws the learning curves of a pilot as one SVG: the score against agent transitions and against wall-clock time.

    "$LANESIM_PY" v2/studies/f0_pilots/learning_curves.py RUN_DIR OUT.svg --title "..." --label "..." \
        --line "pass line=0.95" --line "random policy=0.045"

RUN_DIR holds the evaluation.jsonl of lanesim.rl.train. The score is the run's own pass
score, greedy and sampled. Wall-clock time is the run's whole time, evaluations included.
"""

import argparse
import json
from pathlib import Path

from lanesim.rl.evaluate import SCORES

INK, MUTED, GRID, GREEDY, SAMPLED = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
WIDTH, HEIGHT, LEFT, TOP, PLOT_W, PLOT_H, GAP = 960, 420, 60, 104, 370, 240, 80


def ticks(largest: float) -> list[float]:
    """Round steps from 0, four to eight of them."""
    step = 1.0
    while largest / step > 8:
        step *= 10
    while largest / step < 4:
        step /= 2
    return [step * i for i in range(int(largest / step + 1e-9) + 1)]


def panel(at: int, xs: list[float], curves: list[tuple[str, list[float]]], top: float, unit: str, lines: list[tuple[str, float]]) -> list[str]:
    left = LEFT + at * (PLOT_W + GAP)
    def x(value): return left + PLOT_W * value / max(xs)
    def y(value): return TOP + PLOT_H * (1 - value / top)
    out = []
    for tick in ticks(top):
        out.append(f'<line x1="{left}" x2="{left + PLOT_W}" y1="{y(tick):.1f}" y2="{y(tick):.1f}" stroke="{GRID}"/>')
        out.append(f'<text x="{left - 8}" y="{y(tick) + 4:.1f}" text-anchor="end" fill="{MUTED}">{tick:g}</text>')
    for tick in ticks(max(xs)):
        out.append(f'<text x="{x(tick):.1f}" y="{TOP + PLOT_H + 18}" text-anchor="middle" fill="{MUTED}">{tick:g}</text>')
    out.append(f'<text x="{left + PLOT_W / 2}" y="{TOP + PLOT_H + 40}" text-anchor="middle" fill="{INK}">{unit}</text>')
    for name, value in lines:
        out.append(f'<line x1="{left}" x2="{left + PLOT_W}" y1="{y(value):.1f}" y2="{y(value):.1f}" stroke="{MUTED}" stroke-dasharray="4 4"/>')
        out.append(f'<text x="{left + PLOT_W + 8}" y="{y(value) + 4:.1f}" fill="{MUTED}">{value:g}</text>')
    for color, values in curves:
        points = " ".join(f"{x(a):.1f},{y(b):.1f}" for a, b in zip(xs, values))
        out.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>')
        out += [f'<circle cx="{x(a):.1f}" cy="{y(b):.1f}" r="4" fill="{color}" stroke="white" stroke-width="2"/>' for a, b in zip(xs, values)]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("out")
    parser.add_argument("--title", required=True)
    parser.add_argument("--label", required=True, help="what the vertical axis measures")
    parser.add_argument("--line", action="append", default=[], metavar="NAME=VALUE")
    args = parser.parse_args()
    points = [json.loads(text) for text in (Path(args.run) / "evaluation.jsonl").read_text(encoding="utf-8").splitlines()]
    score = SCORES[points[0]["score_name"]]
    curves = [(GREEDY, [score(point["greedy"]) for point in points]), (SAMPLED, [score(point["sampled"]) for point in points])]
    lines = [(name, float(value)) for name, value in (line.split("=") for line in args.line)]
    top = max(1.0, 1.1 * max(value for _, values in [*curves, *((None, [v]) for _, v in lines)] for value in values))
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" font-family="sans-serif" font-size="12">',
           f'<rect width="{WIDTH}" height="{HEIGHT}" fill="white"/>',
           f'<text x="{LEFT}" y="26" font-size="16" fill="{INK}">{args.title}</text>',
           f'<text x="{LEFT}" y="70" fill="{MUTED}">{args.label}</text>']
    if lines:
        out.append(f'<text x="{LEFT}" y="88" fill="{MUTED}">dashed lines: {", ".join(f"{name} {value:g}" for name, value in lines)}</text>')
    for index, (color, name) in enumerate(((GREEDY, "greedy play"), (SAMPLED, "sampled play"))):
        out.append(f'<circle cx="{LEFT + 5 + index * 110}" cy="46" r="4" fill="{color}"/><text x="{LEFT + 15 + index * 110}" y="50" fill="{INK}">{name}</text>')
    out += panel(0, [point["agent_transitions"] / 1e6 for point in points], curves, top, "agent transitions of training, millions", lines)
    out += panel(1, [point["run_s"] / 60 for point in points], curves, top, "wall-clock time, minutes, evaluations included", lines)
    Path(args.out).write_text("\n".join([*out, "</svg>\n"]), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
