"""Draws the value of A against B over the time from the decision, one panel per situation.

    "$LANESIM_PY" v2/studies/f0_decisions/figure.py artifacts/v2/f0/d_decisions/values.json OUT.svg
"""

import json
import sys
from pathlib import Path

from read import MARGIN, PRIMARY
from scripts import ALTERNATIVES
from situations import SITUATIONS

INK, MUTED, GRID, AXIS, BAND = "#191919", "#666666", "#e7e7e7", "#8a8a8a", "#f1f1f1"
COLORS = dict(zip(PRIMARY, ("#257de0", "#f47230", "#00b894", "#f2a600")))
WIDTH, COLUMNS, LEFT, TOP, PLOT_W, PLOT_H, GAP_X, GAP_Y = 1240, 5, 56, 96, 172, 180, 62, 84


def main() -> int:
    rows = {(row["situation"], row["policy"]): row for row in json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))}
    height = TOP + 2 * (PLOT_H + GAP_Y)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" font-family="sans-serif" font-size="12">',
           f'<rect width="{WIDTH}" height="{height}" fill="#ffffff"/>',
           f'<text x="{LEFT}" y="26" font-size="16" fill="{INK}">What alternative A is worth over B, in gold, by the time since the decision</text>']
    for index, name in enumerate(PRIMARY):
        x = LEFT + 6 + index * 130
        out.append(f'<line x1="{x - 6}" x2="{x + 12}" y1="50" y2="50" stroke="{COLORS[name]}" stroke-width="2"/><text x="{x + 18}" y="54" fill="{INK}">{name}</text>')
    out.append(f'<text x="{LEFT + 560}" y="54" fill="{MUTED}">Undiscounted, 95% interval at 300 s. Grey band: under 20 gold.</text>')
    for index, situation in enumerate(SITUATIONS):
        left, top = LEFT + index % COLUMNS * (PLOT_W + GAP_X), TOP + index // COLUMNS * (PLOT_H + GAP_Y)
        curves = {name: rows[situation.name, name]["value"]["A-B gold"] for name in PRIMARY}
        seconds = rows[situation.name, PRIMARY[0]]["seconds"]
        most = max(60.0, *(abs(v) + (half[-1] if i == len(mean) - 1 else 0) for mean, half in curves.values() for i, v in enumerate(mean)))
        size = next(s for s in (20, 50, 100, 200, 500) if most / s <= 3.4)
        def x(t): return left + PLOT_W * t / seconds[-1]
        def y(v): return top + PLOT_H * (most - v) / (2 * most)
        out.append(f'<rect x="{left}" y="{y(MARGIN):.1f}" width="{PLOT_W}" height="{y(-MARGIN) - y(MARGIN):.1f}" fill="{BAND}"/>')
        for step in range(-3, 4):
            if abs(step * size) <= most:
                out.append(f'<line x1="{left}" x2="{left + PLOT_W}" y1="{y(step * size):.1f}" y2="{y(step * size):.1f}" stroke="{AXIS if step == 0 else GRID}"/>'
                           f'<text x="{left - 6}" y="{y(step * size) + 4:.1f}" text-anchor="end" fill="{MUTED}">{step * size}</text>')
        for t in (0, 60, 120, 180, 240, 300):
            out.append(f'<text x="{x(t):.1f}" y="{top + PLOT_H + 16}" text-anchor="middle" font-size="11" fill="{MUTED}">{t}</text>')
        for name, (mean, half) in curves.items():
            line = " ".join(f"{x(t):.1f},{y(v):.1f}" for t, v in zip(seconds, mean))
            out.append(f'<polyline points="{line}" fill="none" stroke="{COLORS[name]}" stroke-width="2" stroke-linejoin="round"><title>{name}: {mean[-1]:.0f} ± {half[-1]:.0f} at 300 s</title></polyline>')
            at = x(seconds[-1]) + 3 + 4 * list(curves).index(name)
            out.append(f'<line x1="{at:.1f}" x2="{at:.1f}" y1="{y(mean[-1] + half[-1]):.1f}" y2="{y(mean[-1] - half[-1]):.1f}" stroke="{COLORS[name]}" stroke-width="2"/>')
        a, b, _ = ALTERNATIVES[situation.decision]
        out.append(f'<text x="{left}" y="{top - 10}" fill="{INK}">{situation.name}</text>')
        out.append(f'<text x="{left}" y="{top + PLOT_H + 34}" font-size="11" fill="{MUTED}">up: {a[0]}, down: {b[0].split(",")[0]}</text>')
    out.append(f'<text x="{WIDTH - 24}" y="{height - 8}" text-anchor="end" font-size="11" fill="{MUTED}">seconds from the decision</text>')
    Path(sys.argv[2]).write_text("\n".join([*out, "</svg>\n"]), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
