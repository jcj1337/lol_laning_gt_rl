"""Writes v2/data/rift/map.toml: where everything on the full map stands.

The reference coordinates below come from the game's own map file (Community Dragon 16.22,
mapgeometry/map11/base_srx.materials.bin.json). The two halves of the reference map are nearly,
not exactly, images of each other under a half turn. The engine needs an exact image, because
"team 1 is the mirror image of team 0" is a tested property. So each point is averaged with the
half turn of its counterpart: (blue - red) / 2 is the blue point relative to a centre that
nobody has to choose. Only team 0's half is written. The engine turns it for team 1.

    python v2/tools/build_rift_map.py          # writes the file and reports what moved
"""

from __future__ import annotations

from math import hypot
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "rift" / "map.toml"
TERRAIN = OUT.with_name("terrain.txt")
CELL = 50

TOP, MID, BOT = "top", "mid", "bot"
FOUNTAIN = ((394, 461), (14340, 14391))
NEXUS = ((1550.67, 1660.32), (13243, 13235))
# (blue, red) by lane name, for outer, inner and inhibitor tower.
TOWERS = {
    TOP: [((981, 10441), (4318, 13875)), ((1512, 6699), (7943, 13411)), ((1169, 4287), (10481, 13650))],
    MID: [((5846, 6396), (8955, 8510)), ((5048, 4812), (9767, 10113)), ((3651, 3696), (11134, 11207))],
    BOT: [((10504, 1029), (13866, 4505)), ((6919, 1483), (13327, 8226)), ((4281, 1253), (13624, 10572))],
}
INHIBITORS = {
    TOP: ((1172.7, 3583.29), (11275.23, 13657.17)),
    MID: ((3210.62, 3217.53), (11593.58, 11669.57)),
    BOT: ((3468.07, 1230.95), (13599.17, 11319.92)),
}
BARRACKS = {
    TOP: ((1109, 2091), (12800, 13745)),
    MID: ((2008, 2079), (12776, 12784)),
    BOT: ((2034, 1171), (13719, 12845)),
}
# pos5 stands on the side of the top lane, pos4 on the side of the bottom lane.
NEXUS_TOWERS = {"top_side": ((1748, 2270), (13052, 12612)), "bot_side": ((2177, 1807), (12611, 13084))}
PATHS = {
    TOP: [(1508, 3597), (1382, 4910), (1170, 6715), (1207, 7787), (1229, 9072), (1285, 10423), (1508, 11601), (1968, 12459),
          (2720, 13100), (3486, 13473), (4359, 13597), (5504, 13608), (6668, 13647), (8113, 13665), (9889, 13447), (11348, 13344)],
    MID: [(2952, 3474), (3856, 4170), (4874, 5141), (5375, 5589), (5823, 5928), (6270, 6366), (6764, 6864), (7408, 7405),
          (8079, 8022), (8618, 8647), (9149, 9105), (9625, 9543), (10193, 10035), (10822, 10646), (11808, 11479)],
    BOT: [(3471, 1589), (4844, 1440), (6925, 1163), (7975, 1230), (8870, 1212), (10506, 1301), (11432, 1472), (12294, 1913),
          (13001, 2628), (13529, 3694), (13751, 4790), (13741, 5811), (13710, 7177), (13696, 8608), (13364, 10040), (13253, 11334)],
}
# Camp anchors, (blue side, red side). The small monsters stand around the large one.
CAMPS = {
    "blue": ((3893.85, 7869.83), (11031.73, 6990.84)),
    "gromp": ((2177.79, 8429.69), (12625.56, 6434.19)),
    "wolves": ((3813.45, 6466.75), (10979.8, 8356.89)),
    "raptors": ((6969, 5422), (7861, 9575)),
    "red": ((7765.24, 4020.19), (7101.87, 10900.55)),
    "krugs": ((8390, 2675), (6449, 12199)),
}
# The dragon and the Baron stand where the other one's half turn is, near enough to share a point.
SCUTTLE = ((10500, 5170), (4400, 9600))
PIT = ((9837.67, 4397.76), (5007, 10471))


def half(pair) -> tuple[int, int]:
    (bx, by), (rx, ry) = pair
    return round((bx - rx) / 2), round((by - ry) / 2)


def moved(pair) -> float:
    """How far the averaging moves a point, with the centre at the middle of the two."""
    centre = (7412, 7452)
    x, y = half(pair)
    return hypot(pair[0][0] - centre[0] - x, pair[0][1] - centre[1] - y)


def main() -> None:
    other = {TOP: BOT, MID: MID, BOT: TOP}
    # A blue structure of one lane is paired with the red one of the opposite lane.
    def pair(table, lane, i=None):
        blue = table[lane][0] if i is None else table[lane][i][0]
        red = table[other[lane]][1] if i is None else table[other[lane]][i][1]
        return blue, red

    lines = ["# Written by v2/tools/build_rift_map.py from the game's map file. Do not edit by hand.",
             "# Units relative to the centre of the map, x to the right and y up. Team 0's side only:",
             "# team 1's is the same turned by half a turn, so its top lane is the image of team 0's bottom lane.",
             'provenance = "reference"',
             'source = "Community Dragon 16.22, base_srx.materials.bin.json. Each point is averaged with the half turn of its counterpart."',
             ""]
    shifts = {}

    def point(name, p):
        shifts[name] = moved(p)
        x, y = half(p)
        return f"[{x}, {y}]"

    lines.append(f"fountain = {point('fountain', FOUNTAIN)}")
    lines.append("")
    lines.append("# Slots 0 to 8: outer, inner and inhibitor tower of the top, middle and bottom lane. 9 and 10: the")
    lines.append("# Nexus towers, on the side of the top lane first. 11 to 13: the inhibitors. 14: the Nexus.")
    lines.append("structures = [")
    for lane in (TOP, MID, BOT):
        for i, tier in enumerate(("outer", "inner", "inhibitor tower")):
            lines.append(f"  {point(f'{lane} {tier}', pair(TOWERS, lane, i))},  # {lane} {tier}")
    # Team 0's tower on the top side is the image of team 1's on the bottom side.
    lines.append(f"  {point('nexus tower, top side', NEXUS_TOWERS['top_side'])},  # Nexus tower, top side")
    lines.append(f"  {point('nexus tower, bottom side', NEXUS_TOWERS['bot_side'])},  # Nexus tower, bottom side")
    for lane in (TOP, MID, BOT):
        lines.append(f"  {point(f'{lane} inhibitor', pair(INHIBITORS, lane))},  # {lane} inhibitor")
    lines.append(f"  {point('nexus', NEXUS)},  # Nexus")
    lines.append("]")
    lines.append("")
    lines.append("# The way team 0's minions walk, from where they appear to the enemy Nexus.")
    paths = {}
    for lane in (TOP, MID, BOT):
        there, back = PATHS[lane], PATHS[other[lane]][::-1]
        start = half(pair(BARRACKS, lane))
        middle = [half((a, b)) for a, b in zip(there, back, strict=True)]
        ex, ey = half(pair(BARRACKS, other[lane]))
        nx, ny = half(NEXUS)
        paths[lane] = [start, *middle, (-ex, -ey), (-nx, -ny)]
        lines.append(f"path_{lane} = [{', '.join(f'[{x}, {y}]' for x, y in paths[lane])}]")
        for k, (a, b) in enumerate(zip(there, back, strict=True)):
            shifts[f"{lane} path {k}"] = moved((a, b))
    lines.append("")
    lines.append("# The camps of team 0's jungle, and the river: the scuttler and the pit of the lower half. The upper")
    lines.append("# scuttler and the Baron's pit are their images.")
    for name, p in CAMPS.items():
        lines.append(f"camp_{name} = {point(name, p)}")
    lines.append(f"scuttle = {point('scuttle', SCUTTLE)}")
    lines.append(f"pit = {point('pit', PIT)}")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    # Everything that a champion walks to must stand on open ground.
    rows = TERRAIN.read_text(encoding="utf-8").split()
    middle = len(rows[0]) // 2

    def is_wall(x, y):
        if y > 0:
            x, y = -x, -y
        col, row = middle + round(x / CELL), round(-y / CELL)
        return row >= len(rows) or not 0 <= col < len(rows[0]) or rows[row][col] == "#"

    for lane, points in paths.items():
        length = sum(hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:]))
        to_barracks = length - hypot(points[-1][0] - points[-2][0], points[-1][1] - points[-2][1])
        blocked = 0
        for a, b in zip(points, points[1:]):
            n = max(1, int(hypot(b[0] - a[0], b[1] - a[1]) / 25))
            blocked += sum(is_wall(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(n + 1))
        print(f"{lane}: {to_barracks:.0f} units from barracks to barracks, {blocked} blocked samples along the path")
    for name, p in {**CAMPS, "scuttle": SCUTTLE, "pit": PIT, "fountain": FOUNTAIN}.items():
        print(f"{name}: {half(p)} {'IN A WALL' if is_wall(*half(p)) else 'open'}")
    worst = sorted(shifts.items(), key=lambda kv: -kv[1])[:6]
    print("moved most by the averaging:", ", ".join(f"{k} {v:.0f}" for k, v in worst))


if __name__ == "__main__":
    main()
