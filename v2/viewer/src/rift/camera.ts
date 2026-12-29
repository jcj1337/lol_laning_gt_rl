// The camera over the full map, and the picture of its ground. Pure arithmetic, no canvas.
// In the simulation y points up, on the screen it points down.
import type { Viewport } from '../camera';
import type { RiftMap } from './engine';

export interface Camera {
  /** The world point at the centre of the free area. */
  x: number;
  y: number;
  /** Screen pixels per world unit. */
  scale: number;
}

const MARGIN = 10;
const MAX_SCALE = 1.6;

/** From the middle of the map to its edge. */
export function halfSide(map: Pick<RiftMap, 'side' | 'cell'>): number {
  return (map.side * map.cell) / 2;
}

function centre(vp: Viewport): { x: number; y: number } {
  return { x: vp.left + (vp.width - vp.left - vp.right) / 2, y: vp.top + (vp.height - vp.top - vp.bottom) / 2 };
}

export function toScreen(cam: Camera, vp: Viewport, x: number, y: number): { x: number; y: number } {
  const c = centre(vp);
  return { x: c.x + (x - cam.x) * cam.scale, y: c.y - (y - cam.y) * cam.scale };
}

export function toWorld(cam: Camera, vp: Viewport, sx: number, sy: number): { x: number; y: number } {
  const c = centre(vp);
  return { x: cam.x + (sx - c.x) / cam.scale, y: cam.y - (sy - c.y) / cam.scale };
}

export function wholeMap(half: number, vp: Viewport): Camera {
  const free = Math.min(vp.width - vp.left - vp.right, vp.height - vp.top - vp.bottom) - 2 * MARGIN;
  return { x: 0, y: 0, scale: Math.max(free / (2 * half), 0.005) };
}

export function clampCamera(cam: Camera, half: number, vp: Viewport): Camera {
  const inside = (v: number) => Math.max(-half, Math.min(half, v));
  return { x: inside(cam.x), y: inside(cam.y), scale: Math.max(wholeMap(half, vp).scale, Math.min(MAX_SCALE, cam.scale)) };
}

/** Zooms by `factor` and keeps the world point under the screen point (sx, sy) where it is. */
export function zoomAround(cam: Camera, half: number, vp: Viewport, sx: number, sy: number, factor: number): Camera {
  const anchor = toWorld(cam, vp, sx, sy);
  const { scale } = clampCamera({ ...cam, scale: cam.scale * factor }, half, vp);
  const moved = toWorld({ x: 0, y: 0, scale }, vp, sx, sy);
  return clampCamera({ x: anchor.x - moved.x, y: anchor.y - moved.y, scale }, half, vp);
}

export type Colour = readonly [number, number, number];
export interface GroundColours {
  open: Colour;
  wall: Colour;
  /** The rim of a wall, where it meets ground that can be walked on. */
  rim: Colour;
  river: Colour;
  brush: Colour;
}

/** Pixels along a side of a cell in the picture of the ground. */
export const CELL_PIXELS = 4;

/** The ground as RGBA pixels, the top row first, for an offscreen canvas of side * CELL_PIXELS. */
export function groundPixels(map: Pick<RiftMap, 'side' | 'ground'>, colours: GroundColours): Uint8ClampedArray<ArrayBuffer> {
  const { side, ground } = map;
  const width = side * CELL_PIXELS;
  const pixels = new Uint8ClampedArray(width * width * 4);
  const kinds = [colours.open, colours.wall, colours.river, colours.brush];
  const isWall = (col: number, row: number) => col < 0 || row < 0 || col >= side || row >= side || ground[row * side + col] === 1;
  for (let y = 0; y < width; y += 1) {
    const row = side - 1 - Math.floor(y / CELL_PIXELS);
    const fromTop = y % CELL_PIXELS;
    for (let x = 0; x < width; x += 1) {
      const col = Math.floor(x / CELL_PIXELS);
      const fromLeft = x % CELL_PIXELS;
      const kind = ground[row * side + col];
      const rim =
        kind === 1 &&
        ((fromLeft === 0 && !isWall(col - 1, row)) ||
          (fromLeft === CELL_PIXELS - 1 && !isWall(col + 1, row)) ||
          (fromTop === 0 && !isWall(col, row + 1)) ||
          (fromTop === CELL_PIXELS - 1 && !isWall(col, row - 1)));
      const [r, g, b] = rim ? colours.rim : kinds[kind];
      const at = (y * width + x) * 4;
      pixels[at] = r;
      pixels[at + 1] = g;
      pixels[at + 2] = b;
      pixels[at + 3] = 255;
    }
  }
  return pixels;
}
