// The camera: which part of the lane the main view shows. Pure arithmetic, no canvas.
/** The lane sizes the camera reads. */
export interface Lane {
  halfWidth: number;
  outerTowerX: number;
  fountainX: number;
}

export interface Camera {
  /** The world point at the centre of the free area. */
  x: number;
  y: number;
  /** Screen pixels per world unit. */
  scale: number;
}

/** The canvas in CSS pixels, with the bands at its edges that panels cover. */
export interface Viewport {
  width: number;
  height: number;
  top: number;
  bottom: number;
  left: number;
  right: number;
}

export type ViewName = 'lane' | 'mid';

const SIDE_MARGIN = 28;
const MAX_SCALE = 2.5;
// Room above and below the lane walls for the labels and the distance scale.
const WALL_ROOM = 44;

function centreY(vp: Viewport): number {
  return vp.top + (vp.height - vp.top - vp.bottom) / 2;
}

function centreX(vp: Viewport): number {
  return vp.left + (vp.width - vp.left - vp.right) / 2;
}

export function toScreen(cam: Camera, vp: Viewport, x: number, y: number): { x: number; y: number } {
  return { x: centreX(vp) + (x - cam.x) * cam.scale, y: centreY(vp) + (y - cam.y) * cam.scale };
}

export function toWorld(cam: Camera, vp: Viewport, sx: number, sy: number): { x: number; y: number } {
  return { x: cam.x + (sx - centreX(vp)) / cam.scale, y: cam.y + (sy - centreY(vp)) / cam.scale };
}

function scaleToFit(lane: Lane, vp: Viewport, halfLength: number): number {
  const byLength = (vp.width - vp.left - vp.right - 2 * SIDE_MARGIN) / (2 * halfLength);
  const byWidth = (vp.height - vp.top - vp.bottom - 2 * WALL_ROOM) / (2 * lane.halfWidth);
  return Math.max(Math.min(byLength, byWidth), 0.001);
}

export function minScale(lane: Lane, vp: Viewport): number {
  return scaleToFit(lane, vp, lane.fountainX);
}

export function viewOf(name: ViewName, lane: Lane, vp: Viewport): Camera {
  // The midpoint view reaches just past the outer towers, which is where the first waves meet.
  const halfLength = name === 'lane' ? lane.fountainX : lane.outerTowerX * 1.12;
  return { x: 0, y: 0, scale: scaleToFit(lane, vp, halfLength) };
}

export function clampCamera(cam: Camera, lane: Lane, vp: Viewport): Camera {
  const scale = Math.max(minScale(lane, vp), Math.min(MAX_SCALE, cam.scale));
  return {
    x: Math.max(-lane.fountainX, Math.min(lane.fountainX, cam.x)),
    y: Math.max(-lane.halfWidth, Math.min(lane.halfWidth, cam.y)),
    scale,
  };
}

/** Zooms by `factor` and keeps the world point under the screen point (sx, sy) where it is. */
export function zoomAround(cam: Camera, lane: Lane, vp: Viewport, sx: number, sy: number, factor: number): Camera {
  const anchor = toWorld(cam, vp, sx, sy);
  const scale = Math.max(minScale(lane, vp), Math.min(MAX_SCALE, cam.scale * factor));
  const zoomed = { x: 0, y: 0, scale };
  const moved = toWorld(zoomed, vp, sx, sy);
  return clampCamera({ x: anchor.x - moved.x, y: anchor.y - moved.y, scale }, lane, vp);
}

/** The step between distance marks: the smallest round number that keeps them `minPixels` apart. */
export function scaleStep(scale: number, minPixels: number): number {
  for (let magnitude = 10; magnitude <= 100_000; magnitude *= 10) {
    for (const lead of [1, 2, 5]) {
      if (lead * magnitude * scale >= minPixels) {
        return lead * magnitude;
      }
    }
  }
  return 100_000;
}
