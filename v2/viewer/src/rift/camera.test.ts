import { describe, expect, it } from 'vitest';
import type { Viewport } from '../camera';
import { CELL_PIXELS, clampCamera, groundPixels, halfSide, toScreen, toWorld, wholeMap, zoomAround, type Colour } from './camera';

const half = halfSide({ side: 297, cell: 50 });
const vp: Viewport = { width: 1600, height: 1000, top: 70, bottom: 120, left: 420, right: 310 };

describe('the camera over the full map', () => {
  it('maps a screen point to the world and back, with y up in the world', () => {
    const cam = { x: 1200, y: -800, scale: 0.2 };
    const world = toWorld(cam, vp, 700, 300);
    const screen = toScreen(cam, vp, world.x, world.y);
    expect(screen.x).toBeCloseTo(700);
    expect(screen.y).toBeCloseTo(300);
    expect(toScreen(cam, vp, 0, 100).y).toBeLessThan(toScreen(cam, vp, 0, 0).y);
  });

  it('fits the whole map into the area that no panel covers', () => {
    const cam = wholeMap(half, vp);
    const [bottomLeft, topRight] = [toScreen(cam, vp, -half, -half), toScreen(cam, vp, half, half)];
    expect(bottomLeft.x).toBeGreaterThanOrEqual(vp.left);
    expect(bottomLeft.y).toBeLessThanOrEqual(vp.height - vp.bottom);
    expect(topRight.x).toBeLessThanOrEqual(vp.width - vp.right);
    expect(topRight.y).toBeGreaterThanOrEqual(vp.top);
  });

  it('keeps the point under the cursor still while zooming', () => {
    const cam = { x: 500, y: 900, scale: 0.15 };
    const before = toWorld(cam, vp, 900, 400);
    const zoomed = zoomAround(cam, half, vp, 900, 400, 1.7);
    const after = toWorld(zoomed, vp, 900, 400);
    expect(zoomed.scale).toBeCloseTo(0.15 * 1.7);
    expect(after.x).toBeCloseTo(before.x);
    expect(after.y).toBeCloseTo(before.y);
  });

  it('never leaves the map and never shows less than it needs to', () => {
    const cam = clampCamera({ x: 1e5, y: -1e5, scale: 1e-6 }, half, vp);
    expect([cam.x, cam.y]).toEqual([half, -half]);
    expect(cam.scale).toBe(wholeMap(half, vp).scale);
    expect(clampCamera({ x: 0, y: 0, scale: 50 }, half, vp).scale).toBeLessThan(50);
  });
});

describe('the picture of the ground', () => {
  const [open, wall, rim, river, brush]: Colour[] = [
    [1, 1, 1],
    [2, 2, 2],
    [3, 3, 3],
    [4, 4, 4],
    [5, 5, 5],
  ];
  // Two by two cells, the bottom row first: open and wall below, river and brush above.
  const pixels = groundPixels({ side: 2, ground: new Uint8Array([0, 1, 2, 3]) }, { open, wall, rim, river, brush });
  const width = 2 * CELL_PIXELS;
  const at = (x: number, y: number) => pixels[(y * width + x) * 4];

  it('puts the bottom row of cells at the bottom', () => {
    const [near, far] = [1, CELL_PIXELS + 1];
    expect(at(near, near)).toBe(4);
    expect(at(far, near)).toBe(5);
    expect(at(near, far)).toBe(1);
    expect(at(far, far)).toBe(2);
  });

  it('draws a rim where a wall meets open ground, and none at the edge of the map', () => {
    expect(at(CELL_PIXELS, CELL_PIXELS + 1)).toBe(3);
    expect(at(CELL_PIXELS + 1, CELL_PIXELS)).toBe(3);
    expect(at(width - 1, width - 1)).toBe(2);
  });
});
