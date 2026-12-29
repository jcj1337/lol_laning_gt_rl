"""Builds v2/data/rift/terrain.txt, the walkable ground of the full map, from the published minimap picture.

The reference game's navigation grid is not published. Its minimap picture is, and there
transparent pixels are walls and blue ones are river. The picture was fitted to known
coordinates (camps, towers, minion paths): its centre is the map's centre of symmetry and one
pixel is 28.8 units. Every known point then lies at least 7 pixels inside open ground.

The map in the file is exactly symmetric under a half-turn. The half with x + y < 0 (team 0's)
comes from the picture and the other half is its image, so only rows from the middle down are
stored. Brush and the walls of the bases are not in the picture. They are placed by hand below
and are `assumed`.

    curl -o minimap.png https://raw.communitydragon.org/latest/game/assets/maps/info/map11/2dlevelminimap_base_baron1.png
    python v2/tools/build_rift_terrain.py minimap.png [--picture out.png]      # needs numpy and Pillow
"""

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image

CELL = 50
CELLS = 297  # odd, so that one cell is centred on the map's centre
MIDDLE = CELLS // 2
UNITS_PER_PIXEL = 28.8
CENTRE = (7412.0, 7452.0)  # of the reference game's coordinates

# Brush patches of team 0's half in the reference game's coordinates: centre, half length, half width, angle in degrees.
BRUSH = [
    ((11000, 960), 330, 110, 5),      # bottom lane, outer wall, near the outer tower
    ((12980, 1960), 330, 110, 45),    # bottom lane, outer wall, at the bend
    ((14060, 4000), 300, 110, 90),    # bottom lane, outer wall, near the enemy's outer tower
    ((960, 11300), 300, 110, 80),     # top lane, the same three seen from this side
    ((1900, 12960), 330, 110, 45),
    ((3900, 14020), 300, 110, 0),
    ((10250, 2300), 260, 130, 20),    # the brush behind the bottom lane, on team 0's side
    ((12050, 3650), 260, 130, 120),   # where the river meets the bottom lane
    ((8650, 4750), 230, 130, 45),     # between the dragon pit and the red camp
    ((6700, 3050), 260, 120, 0),      # between the red camp and the base
    ((5700, 3500), 220, 120, 60),
    ((8050, 6300), 260, 120, 135),    # beside the middle lane, dragon side
    ((6350, 8000), 260, 120, 135),    # beside the middle lane, baron side
    ((4900, 8500), 230, 130, 45),     # river, baron side
    ((3300, 9150), 250, 130, 20),     # between the blue camp and the river
    ((2350, 9700), 230, 130, 100),    # the brush behind the top lane
    ((2850, 7250), 230, 120, 90),     # beside the blue camp
    ((3000, 11200), 260, 130, 130),   # where the river meets the top lane
    ((4750, 5900), 220, 110, 45),     # beside the wolves
    ((2350, 5300), 230, 120, 90),     # the way from the base to the blue side of the jungle
]


# The picture draws a base as a quarter disc and leaves out the wall around it. The wall and the
# places of its gates are `assumed`. The disc is measured on the picture, from the map's centre.
BASE_CORNER = (-5920.0, -5890.0)
BASE_RADIUS = 3600.0


def read_picture(path: Path) -> np.ndarray:
    """One character per cell, rows from the lowest y up: '#' wall, '.' ground, '~' river."""
    picture = np.asarray(Image.open(path).convert("RGBA")).astype(int)
    height, width = picture.shape[:2]
    grid = np.full((CELLS, CELLS), "#")
    for j in range(CELLS):
        for i in range(CELLS):
            votes, river = 0, 0
            for sx in (-0.25, 0.25):
                for sy in (-0.25, 0.25):
                    px = (width - 1) / 2 + (i - MIDDLE + sx) * CELL / UNITS_PER_PIXEL
                    py = (height - 1) / 2 - (j - MIDDLE + sy) * CELL / UNITS_PER_PIXEL
                    x, y = round(px), round(py)
                    if 0 <= x < width and 0 <= y < height and picture[y, x, 3] > 127:
                        votes += 1
                        red, _, blue = picture[y, x, :3]
                        river += int(blue - red > 70)
            if votes >= 2:
                grid[j, i] = "~" if river >= 2 else "."
    return grid


def mark_brush(grid: np.ndarray) -> None:
    for (cx, cy), half_length, half_width, angle in BRUSH:
        ux, uy = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        for j in range(CELLS):
            for i in range(CELLS):
                dx = (i - MIDDLE) * CELL - (cx - CENTRE[0])
                dy = (j - MIDDLE) * CELL - (cy - CENTRE[1])
                inside = abs(dx * ux + dy * uy) <= half_length and abs(dy * ux - dx * uy) <= half_width
                if inside and grid[j, i] != "#":
                    grid[j, i] = '"'


def mark_base_wall(grid: np.ndarray) -> None:
    """The arc between a base and its jungle, with an opening for each lane and two smaller gates."""
    openings = [(-90, 12), (25, 32), (34, 56), (58, 65), (78, 180)]
    for j in range(CELLS):
        for i in range(CELLS):
            dx, dy = (i - MIDDLE) * CELL - BASE_CORNER[0], (j - MIDDLE) * CELL - BASE_CORNER[1]
            angle = math.degrees(math.atan2(dy, dx))
            if abs(math.hypot(dx, dy) - BASE_RADIUS) <= 60 and not any(a <= angle <= b for a, b in openings):
                grid[j, i] = "#"


def make_symmetric(grid: np.ndarray) -> np.ndarray:
    turned = grid[::-1, ::-1]
    out = grid.copy()
    for j in range(CELLS):
        for i in range(CELLS):
            side = (i - MIDDLE) + (j - MIDDLE)
            if side > 0 or (side == 0 and i > MIDDLE):
                out[j, i] = turned[j, i]
    return out


def keep_connected(grid: np.ndarray) -> int:
    """Turns ground that cannot be reached from the centre into wall. Returns the number of cells changed."""
    reached = np.zeros(grid.shape, bool)
    stack = [(MIDDLE, MIDDLE)]
    reached[MIDDLE, MIDDLE] = True
    while stack:
        j, i = stack.pop()
        for nj, ni in ((j + 1, i), (j - 1, i), (j, i + 1), (j, i - 1)):
            if 0 <= nj < CELLS and 0 <= ni < CELLS and not reached[nj, ni] and grid[nj, ni] != "#":
                reached[nj, ni] = True
                stack.append((nj, ni))
    cut = (grid != "#") & ~reached
    grid[cut] = "#"
    return int(cut.sum())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("minimap", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).parents[1] / "data" / "rift" / "terrain.txt")
    parser.add_argument("--picture", type=Path, help="also write a picture of the result")
    args = parser.parse_args()

    grid = read_picture(args.minimap)
    raw = grid.copy()
    mark_base_wall(grid)
    grid = make_symmetric(grid)
    mark_brush(grid)
    grid = np.where((grid == "#") | (grid[::-1, ::-1] == "#"), "#", np.where(grid[::-1, ::-1] == '"', '"', grid))
    lost = keep_connected(grid)
    assert (grid == grid[::-1, ::-1]).all()
    moved = ((raw == "#") != (grid == "#")).mean()

    # The middle row down to the lowest, so the first line is the row through the centre.
    lines = ["".join(grid[j]) for j in range(MIDDLE, -1, -1)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")
    print(f"{CELLS} x {CELLS} cells of {CELL} units. Walkable: {(grid != '#').mean():.3f}. Brush cells: {(grid == chr(34)).sum()}. "
          f"Cells changed by the symmetry: {moved:.3f}. Unreachable cells filled: {lost}.")
    if args.picture:
        colours = {"#": (30, 30, 34), ".": (150, 155, 115), "~": (30, 125, 165), '"': (60, 120, 50)}
        image = np.array([[colours[c] for c in row] for row in grid[::-1]], dtype=np.uint8)
        Image.fromarray(image).resize((CELLS * 3, CELLS * 3), Image.NEAREST).save(args.picture)


if __name__ == "__main__":
    main()
