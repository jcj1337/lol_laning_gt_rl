"""Regenerate the SVG figures of docs/v2/architecture.md.

Run from the repository root: python docs/v2/figures/make_figures.py
The values are the assumed ones of docs/v2/design.md sections 6.1 and 12.3.
"""

from pathlib import Path

HERE = Path(__file__).parent
FONT = 'font-family="sans-serif" font-size="12"'

OUTER, INNER, SPAWN, FOUNTAIN, HALF_WIDTH = 1864, 3649, 7632, 9800, 600
TOWER_RANGE = 750
N_DIR, N_DIST = 32, 8
ORB_RANGE, ORB_RADIUS, ATTACK_RANGE = 800, 210, 550

# 32 unit vectors, written out so the figure needs no trigonometry at run time,
# as the engine's own direction table will be.
_Q = [(1.0, 0.0), (0.980785, 0.19509), (0.92388, 0.382683), (0.83147, 0.55557),
      (0.707107, 0.707107), (0.55557, 0.83147), (0.382683, 0.92388), (0.19509, 0.980785)]
DIRS = ([(c, s) for c, s in _Q] + [(-s, c) for c, s in _Q]
        + [(-c, -s) for c, s in _Q] + [(s, -c) for c, s in _Q])


def lane_geometry() -> str:
    scale, x0, y0 = 0.05, 500, 110
    px = lambda x: x0 + x * scale
    w = HALF_WIDTH * scale
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 220" {FONT}>',
           '<rect width="1000" height="220" fill="white"/>',
           f'<rect x="{px(-FOUNTAIN)}" y="{y0 - w}" width="{2 * FOUNTAIN * scale}" height="{2 * w}" '
           'fill="#f2f2f2" stroke="#555"/>',
           f'<line x1="{px(0)}" y1="{y0 - w - 8}" x2="{px(0)}" y2="{y0 + w + 8}" stroke="#555" '
           'stroke-dasharray="4 3"/>',
           f'<text x="{px(0)}" y="{y0 - w - 14}" text-anchor="middle">x = 0, the lane</text>']
    for sign, colour, team in ((-1, "#2a6fb0", "A"), (1, "#b0452a", "B")):
        for x, label in ((OUTER, "outer tower"), (INNER, "inner tower")):
            cx = px(sign * x)
            out.append(f'<circle cx="{cx}" cy="{y0}" r="{TOWER_RANGE * scale}" fill="{colour}" '
                       f'fill-opacity="0.12" stroke="{colour}" stroke-dasharray="3 3"/>')
            out.append(f'<rect x="{cx - 5}" y="{y0 - 5}" width="10" height="10" fill="{colour}"/>')
            out.append(f'<text x="{cx}" y="{y0 + w + 22}" text-anchor="middle">{label}</text>')
            out.append(f'<text x="{cx}" y="{y0 + w + 38}" text-anchor="middle">{sign * x:+d}</text>')
        sx, fx = px(sign * SPAWN), px(sign * FOUNTAIN)
        out.append(f'<line x1="{sx}" y1="{y0 - w}" x2="{sx}" y2="{y0 + w}" stroke="{colour}"/>')
        out.append(f'<text x="{sx}" y="{y0 + w + 22}" text-anchor="middle">spawn</text>')
        out.append(f'<text x="{sx}" y="{y0 + w + 38}" text-anchor="middle">{sign * SPAWN:+d}</text>')
        out.append(f'<circle cx="{fx - sign * 8}" cy="{y0}" r="7" fill="{colour}"/>')
        out.append(f'<text x="{fx - sign * 8}" y="{y0 - w - 14}" text-anchor="middle">'
                   f'fountain {team}</text>')
    out.append(f'<text x="500" y="212" text-anchor="middle">Proposed lane, to scale. Half-width '
               f'{HALF_WIDTH}. Dashed circles are tower range {TOWER_RANGE}. Positions are assumed '
               'values, measured at stage S0.</text>')
    out.append("</svg>")
    return "\n".join(out)


def aiming_grid() -> str:
    scale, c = 0.25, 250
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 500" {FONT}>',
           '<rect width="760" height="500" fill="white"/>',
           f'<circle cx="{c}" cy="{c}" r="{ORB_RANGE * scale}" fill="none" stroke="#555"/>',
           f'<circle cx="{c}" cy="{c}" r="{ATTACK_RANGE * scale}" fill="none" stroke="#999" '
           'stroke-dasharray="4 3"/>']
    for dx, dy in DIRS:
        for j in range(1, N_DIST + 1):
            r = ORB_RANGE * j / N_DIST * scale
            out.append(f'<circle cx="{c + dx * r:.1f}" cy="{c - dy * r:.1f}" r="1.6" fill="#2a6fb0"/>')
    ex = c + DIRS[2][0] * ORB_RANGE * scale
    ey = c - DIRS[2][1] * ORB_RANGE * scale
    out.append(f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="{ORB_RADIUS * scale}" fill="#b0452a" '
               'fill-opacity="0.18" stroke="#b0452a"/>')
    out.append(f'<circle cx="{c}" cy="{c}" r="5" fill="#222"/>')
    gap = ORB_RANGE * 2 * 0.098017
    notes = ["Proposed aiming grid for Orb",
             f"{N_DIR} directions x {N_DIST} distances = {N_DIR * N_DIST} points",
             f"Solid circle: cast range {ORB_RANGE}",
             f"Dashed circle: attack range {ATTACK_RANGE}",
             f"Red disc: one Orb, radius {ORB_RADIUS}, to scale",
             f"Largest gap between neighbouring directions",
             f"at full range: about {gap:.0f} units,",
             f"against an Orb diameter of {2 * ORB_RADIUS}.",
             "Stage R0 computes the exact coverage."]
    for i, line in enumerate(notes):
        out.append(f'<text x="480" y="{60 + 20 * i}">{line}</text>')
    out.append("</svg>")
    return "\n".join(out)


if __name__ == "__main__":
    (HERE / "lane_geometry.svg").write_text(lane_geometry(), encoding="utf-8")
    (HERE / "aiming_grid.svg").write_text(aiming_grid(), encoding="utf-8")
    print("wrote lane_geometry.svg and aiming_grid.svg")
