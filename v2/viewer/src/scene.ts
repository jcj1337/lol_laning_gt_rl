// The canvas side of the page: the main view of the lane, the overview strip, and the pointer input on both.
// React never runs in here. The frame loop reads the simulation directly.
import {
  clampCamera,
  scaleStep,
  toScreen,
  toWorld,
  viewOf,
  zoomAround,
  type Camera,
  type ViewName,
  type Viewport,
} from './camera';
import type { MinionKind, Team } from './engine';
import { insideLane, type Lane, type Simulation } from './sim';

export interface Tool {
  armed: boolean;
  team: Team;
  kind: MinionKind;
}

interface Palette {
  page: string;
  lane: string;
  base: string;
  wall: string;
  grid: string;
  mark: string;
  label: string;
  mid: string;
  window: string;
  team: [string, string];
}

interface Label {
  x: number;
  text: string;
  strong: boolean;
}

const DRAG_THRESHOLD = 4;
const MIN_MINION_PIXELS = 3.6;
const LABEL_FONT = '11px system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
const MARKER_HALF = 6;

function readPalette(): Palette {
  const style = getComputedStyle(document.documentElement);
  const read = (name: string) => style.getPropertyValue(name).trim();
  return {
    page: read('--bg'),
    lane: read('--scene-lane'),
    base: read('--scene-base'),
    wall: read('--scene-wall'),
    grid: read('--scene-grid'),
    mark: read('--scene-mark'),
    label: read('--scene-label'),
    mid: read('--scene-mid'),
    window: read('--scene-window'),
    team: [read('--team-0'), read('--team-1')],
  };
}

function formatUnits(value: number): string {
  return value.toLocaleString('en-US').replace('-', '−');
}

function minionPath(ctx: CanvasRenderingContext2D, kind: MinionKind, x: number, y: number, r: number, dir: number): void {
  ctx.beginPath();
  if (kind === 0) {
    ctx.arc(x, y, r, 0, Math.PI * 2);
  } else if (kind === 1) {
    ctx.moveTo(x + dir * r * 1.05, y);
    ctx.lineTo(x - dir * r * 0.75, y - r * 0.95);
    ctx.lineTo(x - dir * r * 0.75, y + r * 0.95);
    ctx.closePath();
  } else {
    const half = r * 0.88;
    ctx.rect(x - half, y - half, half * 2, half * 2);
  }
}

export class Scene {
  private readonly ctx: CanvasRenderingContext2D;
  private readonly overviewCtx: CanvasRenderingContext2D;
  private palette = readPalette();
  private camera: Camera = { x: 0, y: 0, scale: 0.05 };
  private viewport: Viewport = { width: 0, height: 0, top: 0, bottom: 0 };
  // The quick view the camera still shows. It is re-fitted when the window changes, until the camera is moved by hand.
  private followed: ViewName | null;
  private tool: Tool = { armed: false, team: 0, kind: 0 };
  private hover: { x: number; y: number } | null = null;
  private press: { x: number; y: number; dragged: boolean } | null = null;
  private frameRequest = 0;
  private lastFrameMs: number | null = null;
  private readonly stop = new AbortController();

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly overview: HTMLCanvasElement,
    private readonly sim: Simulation,
    view: ViewName,
  ) {
    this.ctx = canvas.getContext('2d')!;
    this.overviewCtx = overview.getContext('2d')!;
    this.followed = view;

    const signal = this.stop.signal;
    canvas.addEventListener('pointerdown', this.onPointerDown, { signal });
    canvas.addEventListener('pointermove', this.onPointerMove, { signal });
    canvas.addEventListener('pointerup', this.onPointerUp, { signal });
    canvas.addEventListener('pointercancel', () => (this.press = null), { signal });
    canvas.addEventListener('pointerleave', () => (this.hover = null), { signal });
    canvas.addEventListener('wheel', this.onWheel, { signal, passive: false });
    overview.addEventListener('pointerdown', this.onOverviewPointer, { signal });
    overview.addEventListener('pointermove', this.onOverviewPointer, { signal });
    const schemes = window.matchMedia('(prefers-color-scheme: dark)');
    schemes.addEventListener('change', () => (this.palette = readPalette()), { signal });

    this.frameRequest = requestAnimationFrame(this.onFrame);
  }

  destroy(): void {
    cancelAnimationFrame(this.frameRequest);
    this.stop.abort();
  }

  setTool(tool: Tool): void {
    this.tool = tool;
    this.canvas.style.cursor = tool.armed ? 'crosshair' : 'grab';
  }

  setInsets(top: number, bottom: number): void {
    this.viewport = { ...this.viewport, top, bottom };
    this.refit();
  }

  setView(view: ViewName): void {
    this.followed = view;
    this.refit();
  }

  private refit(): void {
    if (this.viewport.width === 0) {
      return;
    }
    this.camera =
      this.followed !== null
        ? viewOf(this.followed, this.sim.lane, this.viewport)
        : clampCamera(this.camera, this.sim.lane, this.viewport);
  }

  private moveCamera(camera: Camera): void {
    this.followed = null;
    this.camera = clampCamera(camera, this.sim.lane, this.viewport);
  }

  private onFrame = (nowMs: number): void => {
    this.frameRequest = requestAnimationFrame(this.onFrame);
    this.sim.advance(this.lastFrameMs === null ? 0 : nowMs - this.lastFrameMs);
    this.lastFrameMs = nowMs;
    this.drawMain();
    this.drawOverview();
  };

  /** Sizes a canvas's bitmap to its box and the display's pixel ratio. Returns the box in CSS pixels. */
  private fit(canvas: HTMLCanvasElement, ctx: CanvasRenderingContext2D): { width: number; height: number } {
    const ratio = window.devicePixelRatio || 1;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    const bitmapWidth = Math.round(width * ratio);
    const bitmapHeight = Math.round(height * ratio);
    if (canvas.width !== bitmapWidth || canvas.height !== bitmapHeight) {
      canvas.width = bitmapWidth;
      canvas.height = bitmapHeight;
    }
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    return { width, height };
  }

  private drawMain(): void {
    const ctx = this.ctx;
    const { width, height } = this.fit(this.canvas, ctx);
    if (width !== this.viewport.width || height !== this.viewport.height) {
      this.viewport = { ...this.viewport, width, height };
      this.refit();
    }
    const lane = this.sim.lane;
    const cam = this.camera;
    const vp = this.viewport;
    const p = this.palette;
    const at = (x: number, y: number) => toScreen(cam, vp, x, y);

    const topLeft = at(-lane.fountainX, -lane.halfWidth);
    const bottomRight = at(lane.fountainX, lane.halfWidth);
    const wallTop = topLeft.y;
    const wallBottom = bottomRight.y;
    const laneHeight = wallBottom - wallTop;

    ctx.fillStyle = p.base;
    ctx.fillRect(topLeft.x, wallTop, bottomRight.x - topLeft.x, laneHeight);
    const spawnLeft = at(-lane.spawnX, 0).x;
    const spawnRight = at(lane.spawnX, 0).x;
    ctx.fillStyle = p.lane;
    ctx.fillRect(spawnLeft, wallTop, spawnRight - spawnLeft, laneHeight);

    const step = scaleStep(cam.scale, 84);
    const firstMark = Math.ceil(Math.max(toWorld(cam, vp, 0, 0).x, -lane.fountainX) / step) * step;
    const lastMark = Math.min(toWorld(cam, vp, width, 0).x, lane.fountainX);
    ctx.strokeStyle = p.grid;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = firstMark; x <= lastMark; x += step) {
      const sx = Math.round(at(x, 0).x) + 0.5;
      ctx.moveTo(sx, wallTop);
      ctx.lineTo(sx, wallBottom);
    }
    ctx.stroke();

    const crossLine = (x: number, colour: string, dash: number[], lineWidth: number) => {
      const sx = Math.round(at(x, 0).x) + 0.5;
      ctx.strokeStyle = colour;
      ctx.lineWidth = lineWidth;
      ctx.setLineDash(dash);
      ctx.beginPath();
      ctx.moveTo(sx, wallTop);
      ctx.lineTo(sx, wallBottom);
      ctx.stroke();
      ctx.setLineDash([]);
    };

    const centre = at(0, 0).y;
    for (const side of [-1, 1]) {
      const team = side === -1 ? 0 : 1;
      ctx.globalAlpha = 0.7;
      crossLine(side * lane.spawnX, p.team[team], [5, 4], 1.5);
      ctx.globalAlpha = 1;
      for (const towerX of [lane.outerTowerX, lane.innerTowerX]) {
        const sx = Math.round(at(side * towerX, 0).x) + 0.5;
        crossLine(side * towerX, p.mark, [2, 4], 1);
        ctx.fillStyle = p.lane;
        ctx.strokeStyle = p.mark;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.rect(sx - MARKER_HALF, Math.round(centre) + 0.5 - MARKER_HALF, MARKER_HALF * 2, MARKER_HALF * 2);
        ctx.fill();
        ctx.stroke();
      }
      const fountain = at(side * lane.fountainX, 0).x;
      ctx.fillStyle = p.base;
      ctx.strokeStyle = p.mark;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(fountain - side * (MARKER_HALF + 5), centre, MARKER_HALF, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
    crossLine(0, p.mid, [], 1.5);

    ctx.strokeStyle = p.wall;
    ctx.lineWidth = 1.5;
    ctx.strokeRect(topLeft.x, wallTop, bottomRight.x - topLeft.x, laneHeight);

    this.drawLabels(wallTop, wallBottom, step, firstMark, lastMark);

    const frame = this.sim.frame();
    const outline = Math.max(1, Math.min(2, cam.scale * 6));
    for (const m of frame.minions) {
      const s = at(m.x, m.y);
      const r = this.minionPixels(lane, m.kind);
      if (s.x < -r * 2 || s.x > width + r * 2) {
        continue;
      }
      const dir = m.team === 0 ? 1 : -1;
      minionPath(ctx, m.kind, s.x, s.y, r, dir);
      ctx.fillStyle = p.team[m.team];
      ctx.fill();
      ctx.strokeStyle = p.lane;
      ctx.lineWidth = outline;
      ctx.stroke();
      if (m.kind !== 1 && r >= 7) {
        // A chevron inside the body points the way the minion marches. The caster's triangle already does.
        ctx.beginPath();
        ctx.moveTo(s.x - dir * r * 0.2, s.y - r * 0.42);
        ctx.lineTo(s.x + dir * r * 0.3, s.y);
        ctx.lineTo(s.x - dir * r * 0.2, s.y + r * 0.42);
        ctx.strokeStyle = p.lane;
        ctx.lineWidth = Math.max(1.5, r * 0.16);
        ctx.lineJoin = 'round';
        ctx.lineCap = 'round';
        ctx.stroke();
      }
    }

    // Minions placed while paused exist only from the next tick, so until then they are drawn as outlines.
    ctx.setLineDash([4, 3]);
    ctx.lineWidth = 1.5;
    for (const q of frame.queued) {
      const s = at(q.x, q.y);
      minionPath(ctx, q.kind, s.x, s.y, this.minionPixels(lane, q.kind), q.team === 0 ? 1 : -1);
      ctx.strokeStyle = p.team[q.team];
      ctx.stroke();
    }
    ctx.setLineDash([]);

    if (this.tool.armed && this.hover !== null && this.press === null) {
      const world = toWorld(cam, vp, this.hover.x, this.hover.y);
      if (insideLane(lane, world.x, world.y) && this.sim.placeBlocked(this.tool.team) === null) {
        const r = this.minionPixels(lane, this.tool.kind);
        minionPath(ctx, this.tool.kind, this.hover.x, this.hover.y, r, this.tool.team === 0 ? 1 : -1);
        ctx.globalAlpha = 0.4;
        ctx.fillStyle = p.team[this.tool.team];
        ctx.fill();
        ctx.globalAlpha = 1;
      }
    }
  }

  private minionPixels(lane: Lane, kind: MinionKind): number {
    const smallest = Math.min(...lane.radius);
    return Math.max(lane.radius[kind] * this.camera.scale, (MIN_MINION_PIXELS * lane.radius[kind]) / smallest);
  }

  private drawLabels(wallTop: number, wallBottom: number, step: number, firstMark: number, lastMark: number): void {
    const ctx = this.ctx;
    const vp = this.viewport;
    const lane = this.sim.lane;
    const p = this.palette;
    const sx = (x: number) => toScreen(this.camera, vp, x, 0).x;
    ctx.font = LABEL_FONT;
    ctx.textBaseline = 'alphabetic';

    // Both rows stay inside the free area when the walls are zoomed out of it.
    const namesY = Math.max(wallTop - 9, vp.top + 16);
    const marksY = Math.min(wallBottom + 20, vp.height - vp.bottom - 8);

    const labels: Label[] = [{ x: sx(0), text: 'the lane', strong: true }];
    for (const side of [-1, 1]) {
      labels.push({ x: sx(side * lane.outerTowerX), text: 'outer tower', strong: false });
      labels.push({ x: sx(side * lane.innerTowerX), text: 'inner tower', strong: false });
      labels.push({ x: sx(side * lane.spawnX), text: 'spawn', strong: false });
      labels.push({ x: sx(side * lane.fountainX), text: 'fountain', strong: false });
    }
    const taken: Array<[number, number]> = [];
    // Text that sits on the lane, because a wall is out of view, gets a halo in the lane's colour to stay readable.
    ctx.lineJoin = 'round';
    ctx.lineWidth = 4;
    const place = (centre: number, text: string, y: number, colour: string, halo: string) => {
      const textWidth = ctx.measureText(text).width;
      const left = Math.max(6, Math.min(vp.width - 6 - textWidth, centre - textWidth / 2));
      // A label pushed far from its mark by the window edge would point at nothing.
      if (Math.abs(left + textWidth / 2 - centre) > textWidth / 2 + 4) {
        return;
      }
      if (taken.some(([from, to]) => left < to + 8 && left + textWidth > from - 8)) {
        return;
      }
      taken.push([left, left + textWidth]);
      ctx.textAlign = 'left';
      ctx.strokeStyle = halo;
      ctx.strokeText(text, left, y);
      ctx.fillStyle = colour;
      ctx.fillText(text, left, y);
    };
    const namesHalo = namesY > wallTop ? p.lane : p.page;
    const marksHalo = marksY < wallBottom ? p.lane : p.page;
    for (const label of labels) {
      place(label.x, label.text, namesY, label.strong ? p.mid : p.label, namesHalo);
    }

    taken.length = 0;
    const caption = 'x, units';
    place(12 + ctx.measureText(caption).width / 2, caption, marksY, p.label, marksHalo);
    for (let x = firstMark; x <= lastMark; x += step) {
      const markX = Math.round(sx(x)) + 0.5;
      ctx.strokeStyle = p.wall;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(markX, wallBottom);
      ctx.lineTo(markX, wallBottom + 5);
      ctx.stroke();
      ctx.lineWidth = 4;
      place(markX, formatUnits(x), marksY, p.label, marksHalo);
    }
  }

  private overviewX(width: number, worldX: number): number {
    const reach = this.sim.lane.fountainX;
    return ((worldX + reach) / (2 * reach)) * width;
  }

  private drawOverview(): void {
    const ctx = this.overviewCtx;
    const { width, height } = this.fit(this.overview, ctx);
    const lane = this.sim.lane;
    const p = this.palette;
    const x = (worldX: number) => this.overviewX(width, worldX);

    ctx.fillStyle = p.base;
    ctx.fillRect(0, 0, width, height);
    ctx.fillStyle = p.lane;
    ctx.fillRect(x(-lane.spawnX), 0, x(lane.spawnX) - x(-lane.spawnX), height);

    ctx.fillStyle = p.mark;
    for (const side of [-1, 1]) {
      for (const towerX of [lane.outerTowerX, lane.innerTowerX]) {
        ctx.fillRect(Math.round(x(side * towerX)) - 1, height / 2 - 3, 3, 6);
      }
    }
    ctx.fillStyle = p.mid;
    ctx.fillRect(Math.round(x(0)), 0, 1, height);

    // Team 0 runs along the upper half and team 1 along the lower, so two waves that pass each other stay readable.
    for (const m of this.sim.frame().minions) {
      ctx.fillStyle = p.team[m.team];
      ctx.fillRect(x(m.x) - 1.5, m.team === 0 ? height * 0.5 - 7 : height * 0.5 + 2, 3, 5);
    }

    const left = Math.max(0, x(toWorld(this.camera, this.viewport, 0, 0).x));
    const right = Math.min(width, x(toWorld(this.camera, this.viewport, this.viewport.width, 0).x));
    ctx.fillStyle = p.window;
    ctx.globalAlpha = 0.14;
    ctx.fillRect(left, 0, right - left, height);
    ctx.globalAlpha = 1;
    ctx.strokeStyle = p.window;
    ctx.lineWidth = 1.5;
    ctx.strokeRect(left + 0.75, 0.75, Math.max(2, right - left - 1.5), height - 1.5);
  }

  private onPointerDown = (event: PointerEvent): void => {
    if (event.button !== 0) {
      return;
    }
    this.canvas.setPointerCapture(event.pointerId);
    this.press = { x: event.offsetX, y: event.offsetY, dragged: false };
  };

  private onPointerMove = (event: PointerEvent): void => {
    this.hover = { x: event.offsetX, y: event.offsetY };
    const press = this.press;
    if (press === null) {
      return;
    }
    const dx = event.offsetX - press.x;
    const dy = event.offsetY - press.y;
    if (!press.dragged && Math.hypot(dx, dy) < DRAG_THRESHOLD) {
      return;
    }
    press.dragged = true;
    press.x = event.offsetX;
    press.y = event.offsetY;
    this.canvas.style.cursor = 'grabbing';
    this.moveCamera({ ...this.camera, x: this.camera.x - dx / this.camera.scale, y: this.camera.y - dy / this.camera.scale });
  };

  private onPointerUp = (event: PointerEvent): void => {
    const press = this.press;
    this.press = null;
    this.canvas.style.cursor = this.tool.armed ? 'crosshair' : 'grab';
    if (press === null || press.dragged || !this.tool.armed) {
      return;
    }
    const world = toWorld(this.camera, this.viewport, event.offsetX, event.offsetY);
    if (!insideLane(this.sim.lane, world.x, world.y)) {
      return;
    }
    this.sim.place({ team: this.tool.team, kind: this.tool.kind, x: world.x, y: world.y });
  };

  private onWheel = (event: WheelEvent): void => {
    event.preventDefault();
    const factor = Math.exp(-event.deltaY * 0.0015);
    this.followed = null;
    this.camera = zoomAround(this.camera, this.sim.lane, this.viewport, event.offsetX, event.offsetY, factor);
  };

  private onOverviewPointer = (event: PointerEvent): void => {
    if (event.type === 'pointerdown') {
      this.overview.setPointerCapture(event.pointerId);
    } else if (!this.overview.hasPointerCapture(event.pointerId)) {
      return;
    }
    const reach = this.sim.lane.fountainX;
    const worldX = (event.offsetX / this.overview.clientWidth) * 2 * reach - reach;
    this.moveCamera({ ...this.camera, x: worldX });
  };
}
