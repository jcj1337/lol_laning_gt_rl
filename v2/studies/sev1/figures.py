"""Draws the figures of docs/v2/sev1.md from the result files. It plays nothing.

    "$LANESIM_PY" studies/sev1/figures.py

matplotlib is not part of the V2 environment, so the SVG is written by hand, as in docs/v2/figures/make_figures.py.
"""

import json
from collections.abc import Callable, Sequence
from pathlib import Path

RESULTS = Path(__file__).with_name("results")
FIGURES = Path(__file__).resolve().parents[3] / "docs" / "v2" / "figures"
INK, SOFT, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
FONT = "font-family=\"system-ui, 'Segoe UI', sans-serif\""


class Sheet:
    def __init__(self, width: int, height: int, title: str) -> None:
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" {FONT} role="img" aria-label="{title}">', f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>']
        self.text(20, 26, title, size=15, weight=600)

    def text(self, x: float, y: float, what: str, size: int = 12, fill: str = INK, anchor: str = "start", weight: int = 400) -> None:
        what = what.replace("&", "&amp;").replace("<", "&lt;")
        self.parts.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{what}</text>')

    def line(self, x1: float, y1: float, x2: float, y2: float, stroke: str = GRID, width: float = 1, dash: str = "") -> None:
        self.parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{width}"' + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")

    def dot(self, x: float, y: float, fill: str) -> None:
        self.parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{fill}" stroke="{SURFACE}" stroke-width="1"/>')

    def box(self, x: float, y: float, width: float, height: float, fill: str) -> None:
        self.parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" height="{height:.1f}" rx="3" fill="{fill}"/>')

    def save(self, name: str) -> None:
        (FIGURES / name).write_text("\n".join([*self.parts, "</svg>"]) + "\n", encoding="utf-8", newline="\n")


def scale(low: float, high: float, start: float, end: float) -> Callable[[float], float]:
    return lambda v: start + (v - low) / (high - low) * (end - start)


def result(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


NAMES = {"priority": "Before a dragon", "recall": "After a crash", "roam": "Roaming", "skirmish": "At the scuttler", "invade": "Invading"}


def leads() -> None:
    """Every plan's lead over the reference plan of its experiment, in gold and in XP."""
    rows: list[tuple[str, str, dict | None]] = []
    for name, title in NAMES.items():
        out = result(f"confirm_{name}")
        rows.append((title, f"compared with: {out['reference']}", None))
        rows += [("", plan, row["lead"]) for plan, row in out["plans"].items() if "lead" in row]
    top, step = 74, 21
    sheet = Sheet(860, top + step * len(rows) + 46, "What each plan gains on the reference plan after five minutes")
    sheet.text(20, 45, "Our team's lead, ours minus theirs. Dots are means over new scenes, lines the intervals of three looks (95% in all).", fill=SOFT)
    left, bottom = {"gold": 290, "xp": 585}, top + step * len(rows)
    for measure, x0 in left.items():
        at = scale(-600, 500, x0, x0 + 255)
        sheet.text(x0 + 128, 66, {"gold": "Team gold", "xp": "Team XP"}[measure], anchor="middle", weight=600)
        for tick in range(-600, 501, 200):
            sheet.line(at(tick), top - 2, at(tick), bottom, stroke=SOFT if tick == 0 else GRID)
            sheet.text(at(tick), bottom + 16, f"{tick:+d}" if tick else "0", size=11, fill=SOFT, anchor="middle")
        for k, (_, _, lead) in enumerate(rows):
            if lead is None:
                continue
            value, half = lead[measure]["300"]
            y = top + step * k + 10
            half *= 2.289 / 1.98
            sheet.line(at(value - half), y, at(value + half), y, stroke=BLUE, width=2)
            sheet.dot(at(value), y, BLUE)
    for k, (title, label, lead) in enumerate(rows):
        y = top + step * k + 14
        if lead is None:
            sheet.text(20, y, title, weight=600)
            sheet.text(130, y, label, fill=SOFT, size=11)
        else:
            sheet.text(232, y, label, anchor="end")
    sheet.text(20, bottom + 38, "For scale: one minion wave is about 125 gold.", size=11, fill=SOFT)
    sheet.save("sev1_leads.svg")


def dragon_price() -> None:
    """What a dragon must be worth so that contesting it pays, by the strength of the team, in gold alone and with a point of XP for a point of gold."""
    rows = {int(k): v["price at which conceding pays"] for k, v in result("why")["priority"]["contested, by the strength of our team"].items()}
    rows |= {int(k): v for k, v in result("target_ladder")["price of a dragon"].items()}
    sheet = Sheet(760, 410, "How much must a dragon be worth, for contesting it to pay?")
    sheet.text(20, 45, "What conceding gains for each dragon given up. Contested dragons, five minutes, 95% intervals.", fill=SOFT)
    series = (("price", "gold alone", BLUE, -7), ("price with XP at par", "gold and XP, a point of XP as a point of gold", AQUA, 7))
    x, top = scale(-2, 2, 130, 640), max(1500, max(sum(row[key]) for row in rows.values() for key, *_ in series))
    y = scale(0, top, 350, 100)
    for tick in range(0, int(top) + 1, 250):
        sheet.line(80, y(tick), 700, y(tick), stroke=SOFT if tick == 0 else GRID)
        sheet.text(72, y(tick) + 4, f"{tick:,}", size=11, fill=SOFT, anchor="end")
    sheet.line(80, y(1298), 700, y(1298), stroke=ORANGE, width=2, dash="6 4")
    sheet.text(700, y(1298) - 7, "1,298: our assumed price of a dragon", size=11, anchor="end")
    for n, (key, label, colour, shift) in enumerate(series):
        sheet.dot(86 + 130 * n, 68, colour)
        sheet.text(96 + 130 * n, 72, label)
        for step in sorted(rows):
            value, half = rows[step][key]
            sheet.line(x(step) + shift, y(max(value - half, 0)), x(step) + shift, y(value + half), stroke=colour, width=2)
            sheet.dot(x(step) + shift, y(value), colour)
            sheet.text(x(step) + shift + (9 if shift > 0 else -9), y(value) + 4, f"{value:,}", weight=600, anchor="start" if shift > 0 else "end")
    for step in sorted(rows):
        sheet.text(x(step), 372, {-2: "two steps weaker", -1: "one step weaker", 0: "equal", 1: "one step stronger", 2: "two steps stronger"}[step], size=11, fill=SOFT, anchor="middle")
    sheet.text(20, 398, "A step is one level and 1,200 gold of items for each of four champions.", size=11, fill=SOFT)
    sheet.save("sev1_dragon_price.svg")


def answer() -> None:
    """The scuttler: what going and coming close gain, by when the enemy mid laner arrives."""
    rows = result("why")["skirmish"]["by the answer of their mid laner"]
    sheet = Sheet(720, 400, "Going to the scuttler pays least when the enemy mid laner is first")
    sheet.text(20, 45, "Team gold after five minutes over staying and pushing. 95% intervals.", fill=SOFT)
    keys = list(rows)
    x, y = scale(0, len(keys) - 1, 120, 640), scale(-400, 400, 310, 80)
    for tick in range(-400, 401, 100):
        sheet.line(80, y(tick), 680, y(tick), stroke=SOFT if tick == 0 else GRID)
        sheet.text(72, y(tick) + 4, f"{tick:+d}" if tick else "0", size=11, fill=SOFT, anchor="end")
    for plan, colour, shift in (("go now", BLUE, -5), ("come close", ORANGE, 5)):
        values = [rows[k][plan]["gold"] for k in keys]
        for k in range(len(keys) - 1):
            sheet.line(x(k) + shift, y(values[k][0]), x(k + 1) + shift, y(values[k + 1][0]), stroke=colour, width=2)
        for k, (value, half) in enumerate(values):
            sheet.line(x(k) + shift, y(value - half), x(k) + shift, y(value + half), stroke=colour, width=2)
            sheet.dot(x(k) + shift, y(value), colour)
    for n, (plan, colour) in enumerate((("go now", BLUE), ("come close, then farm", ORANGE))):
        sheet.dot(480 + 90 * n, 62, colour)
        sheet.text(490 + 90 * n, 66, plan, size=12)
    for k, key in enumerate(keys):
        gap = rows[key]["theirs after ours by (s, median)"]
        sheet.text(x(k), 332, "never comes" if gap is None else f"{abs(gap)} s {'before' if gap < 0 else 'after'} ours", size=11, fill=SOFT, anchor="middle")
    sheet.text(380, 356, "When the enemy mid laner reaches the scuttler (measured under 'go now')", size=12, anchor="middle")
    sheet.text(20, 386, "Orange is a bluff that our scripted enemy falls for: it keeps going until second 50, although ours has turned round.", size=11, fill=SOFT)
    sheet.save("sev1_scuttler.svg")


def shade(value: float, top: float) -> str:
    """Blue above zero, orange below, grey at zero."""
    middle, end = (240, 240, 240), (0x25, 0x7D, 0xE0) if value > 0 else (0xF4, 0x72, 0x30)
    share = min(abs(value) / top, 1.0)
    return "#" + "".join(f"{round(m + (e - m) * share):02x}" for m, e in zip(middle, end, strict=True))


def invasion() -> None:
    """The invasion's lead by the way and the place of the enemy jungler."""
    rows, target = result("why")["invade"]["their blue camp is there, by way and place"], result("target_tracking")["by place"]
    places = {"wolves": "wolves, 6 s from blue", "raptors": "raptors, 17 s", "krugs": "krugs, 24 s"}
    sheet = Sheet(760, 330, "What an invasion gains depends on where the enemy jungler goes next")
    sheet.text(20, 45, "Lead of invading at once over the own jungle after five minutes, with their blue camp there. 95% intervals.", fill=SOFT)
    lines = [("it goes to its red side", [rows[f"their red side, {p}"]["invade now"] for p in places]), ("it goes to its blue side", [rows[f"their blue side, {p}"]["invade now"] for p in places]), ("its script decides", [target[p]["invade now"] for p in places])]
    for n, (measure, title, top) in enumerate((("gold", "Team gold", 400.0), ("xp", "Team XP", 900.0))):
        left = 190 + 285 * n
        sheet.text(left + 135, 74, title, anchor="middle", weight=600)
        for k, label in enumerate(places.values()):
            sheet.text(left + 90 * k + 44, 94, label.split(",")[0], size=11, fill=SOFT, anchor="middle")
            sheet.text(left + 90 * k + 44, 108, label.split(",")[1].strip() if "," in label else "", size=11, fill=SOFT, anchor="middle")
        for r, (_, cells) in enumerate(lines):
            for k, cell in enumerate(cells):
                value, half = cell[measure]
                y = 118 + 54 * r + (10 if r == 2 else 0)
                sheet.box(left + 90 * k, y, 88, 52, shade(value, top))
                sheet.text(left + 90 * k + 44, y + 25, f"{value:+.0f}", size=14, anchor="middle", weight=600)
                sheet.text(left + 90 * k + 44, y + 41, f"±{half:.0f}", size=11, anchor="middle")
    for r, (label, _) in enumerate(lines):
        sheet.text(178, 118 + 54 * r + (10 if r == 2 else 0) + 30, label, anchor="end")
    sheet.text(20, 314, "Columns: where the enemy jungler stands at the decision, and how far that is from its blue camp.", size=11, fill=SOFT)
    sheet.save("sev1_invasion.svg")


def spreads() -> None:
    """How much of the spread of a lead belongs to the scene and how much to the dice."""
    rows: list[tuple[str, str, dict]] = []
    for name, title in NAMES.items():
        out = result(f"target_deep_{name}")
        rows += [(title if n == 0 else "", f"{plan} over {out['reference']}", part) for n, (plan, part) in enumerate(out["parts of gold"].items())]
    top, step = 84, 26
    sheet = Sheet(820, top + step * len(rows) + 50, "Luck moves a plan's lead far more than the scene does")
    sheet.text(20, 45, "Standard deviation of a plan's lead in team gold after five minutes. 80 scenes, 32 futures each.", fill=SOFT)
    at, bottom = scale(0, 1400, 370, 790), top + step * len(rows)
    for tick in range(0, 1401, 200):
        sheet.line(at(tick), top - 6, at(tick), bottom, stroke=SOFT if tick == 0 else GRID)
        sheet.text(at(tick), bottom + 16, f"{tick:,}", size=11, fill=SOFT, anchor="middle")
    for n, (label, colour) in enumerate((("the scene (line: at most)", BLUE), ("the dice", ORANGE))):
        sheet.dot(376 + 180 * n, 62, colour)
        sheet.text(386 + 180 * n, 66, label)
    for k, (title, label, part) in enumerate(rows):
        y = top + step * k + 8
        sheet.text(20, y + 4, title, weight=600)
        sheet.text(358, y + 4, label, anchor="end")
        sheet.line(at(part["spread by the scene"]), y, at(part["and at most"]), y, stroke=BLUE, width=2)
        sheet.dot(at(part["spread by the scene"]), y, BLUE)
        sheet.dot(at(part["spread by the dice"]), y, ORANGE)
    sheet.save("sev1_luck.svg")


def main(which: Sequence[Callable[[], None]] = (leads, dragon_price, answer, invasion, spreads)) -> None:
    for draw in which:
        try:
            draw()
        except FileNotFoundError as missing:
            print(f"{draw.__name__}: not drawn, {Path(missing.filename).name} is missing")


if __name__ == "__main__":
    main()
