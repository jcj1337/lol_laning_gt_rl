import { describe, expect, it } from 'vitest';
import { clampCamera, minScale, scaleStep, toScreen, toWorld, viewOf, zoomAround, type Lane, type Viewport } from './camera';

const lane: Lane = { halfWidth: 600, outerTowerX: 1864, fountainX: 9800 };
const vp: Viewport = { width: 1440, height: 900, top: 70, bottom: 130, left: 0, right: 0 };

describe('the camera', () => {
  it('maps a screen point to the world and back', () => {
    const cam = { x: 1200, y: -80, scale: 0.4 };
    const world = toWorld(cam, vp, 333, 444);
    const screen = toScreen(cam, vp, world.x, world.y);
    expect(screen.x).toBeCloseTo(333);
    expect(screen.y).toBeCloseTo(444);
  });

  it('fits the whole lane, fountain to fountain, inside the window', () => {
    const cam = viewOf('lane', lane, vp);
    expect(toScreen(cam, vp, -lane.fountainX, 0).x).toBeGreaterThanOrEqual(0);
    expect(toScreen(cam, vp, lane.fountainX, 0).x).toBeLessThanOrEqual(vp.width);
  });

  it('keeps both outer towers and both walls in the midpoint view', () => {
    const cam = viewOf('mid', lane, vp);
    expect(toScreen(cam, vp, lane.outerTowerX, 0).x).toBeLessThan(vp.width);
    expect(toScreen(cam, vp, 0, -lane.halfWidth).y).toBeGreaterThan(vp.top);
    expect(toScreen(cam, vp, 0, lane.halfWidth).y).toBeLessThan(vp.height - vp.bottom);
  });

  it('fits the midpoint view between the side panels', () => {
    const between: Viewport = { ...vp, left: 320, right: 280 };
    const cam = viewOf('mid', lane, between);
    expect(toScreen(cam, between, -lane.outerTowerX, 0).x).toBeGreaterThan(between.left);
    expect(toScreen(cam, between, lane.outerTowerX, 0).x).toBeLessThan(between.width - between.right);
    expect(toScreen(cam, between, 0, 0).x).toBeCloseTo(320 + (1440 - 600) / 2);
  });

  it('keeps the point under the cursor still while zooming', () => {
    const cam = { x: 500, y: 0, scale: 0.3 };
    const before = toWorld(cam, vp, 1000, 400);
    const zoomed = zoomAround(cam, lane, vp, 1000, 400, 1.7);
    const after = toWorld(zoomed, vp, 1000, 400);
    expect(after.x).toBeCloseTo(before.x);
    expect(after.y).toBeCloseTo(before.y);
  });

  it('never zooms out past the whole lane or pans off it', () => {
    const cam = clampCamera({ x: 99_999, y: -99_999, scale: 0.000_01 }, lane, vp);
    expect(cam).toEqual({ x: lane.fountainX, y: -lane.halfWidth, scale: minScale(lane, vp) });
  });

  it('picks round distance marks', () => {
    expect(scaleStep(0.07, 80)).toBe(2000);
    expect(scaleStep(0.35, 80)).toBe(500);
    expect(scaleStep(2, 80)).toBe(50);
  });
});
