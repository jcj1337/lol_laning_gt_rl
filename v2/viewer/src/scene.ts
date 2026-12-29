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
import type { Area, Champion, Minion, MinionKind, Projectile, TargetRef, Team, Tower } from './engine';
import { minionKey } from './interpolate';
import { insideLane, type DrawFrame, type Simulation } from './sim';

export type ToolMode = 'inspect' | 'play' | 'place' | 'remove' | 'damage';

export interface Tool {
  mode: ToolMode;
  /** For the place tool. */
  team: Team;
  kind: MinionKind;
  /** False while the place tool cannot place for its team. */
  canPlace: boolean;
  /** For the damage tool: take `hp` away, or bring the minion down to `hp`. In whole hit points. */
  damage: { how: 'by' | 'to'; hp: number };
}

export interface Overlays {
  attackRange: boolean;
  acquisition: boolean;
  towerRange: boolean;
  targets: boolean;
  collision: boolean;
  windup: boolean;
  centreLine: boolean;
  grid: boolean;
}

export const DEFAULT_OVERLAYS: Overlays = {
  attackRange: false,
  acquisition: false,
  towerRange: true,
  targets: true,
  collision: false,
  windup: true,
  centreLine: true,
  grid: true,
};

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
  bad: string;
  barBack: string;
  team: [string, string];
}

interface Label {
  x: number;
  text: string;
  strong: boolean;
}

const DRAG_THRESHOLD = 4;
const MIN_MINION_PIXELS = 3.6;
const MIN_TOWER_PIXELS = 7;
const MIN_CHAMPION_PIXELS = 9;
// How much of the lane's length the view shows when it starts to follow a champion from far out.
const FOLLOW_SPAN_UNITS = 4200;
const ORDER_MARK_MS = 450;
const PICK_SLACK_PIXELS = 7;
const LABEL_FONT = '11px system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
const TAU = Math.PI * 2;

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
    bad: read('--bad'),
    barBack: read('--scene-bar-back'),
    team: [read('--team-0'), read('--team-1')],
  };
}

function formatUnits(value: number): string {
  return value.toLocaleString('en-US').replace('-', '−');
}

function minionPath(ctx: CanvasRenderingContext2D, kind: MinionKind, x: number, y: number, r: number, dir: number): void {
  ctx.beginPath();
  if (kind === 0) {
    ctx.arc(x, y, r, 0, TAU);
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
  private viewport: Viewport = { width: 0, height: 0, top: 0, bottom: 0, left: 0, right: 0 };
  // The quick view the camera still shows. It is re-fitted when the window changes, until the camera is moved by hand.
  private followed: ViewName | null;
  private tool: Tool = { mode: 'inspect', team: 0, kind: 0, canPlace: true, damage: { how: 'by', hp: 100 } };
  private overlays: Overlays = DEFAULT_OVERLAYS;
  private hover: { x: number; y: number } | null = null;
  private press: { x: number; y: number; dragged: boolean } | null = null;
  private follow = false;
  // Where the last order was clicked, for a mark that fades. The order itself is drawn from the engine's report.
  private orderMark: { x: number; y: number; attack: boolean; atMs: number } | null = null;
  private frameRequest = 0;
  private lastFrameMs: number | null = null;
  private readonly stop = new AbortController();
  // Where each minion of the frame being drawn stands, by team and serial. Refilled every frame.
  private readonly drawn = new Map<number, Minion>();

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly overview: HTMLCanvasElement,
    private readonly sim: Simulation,
    view: ViewName,
    /** Called when the camera stops following the controlled champion because the view was moved by hand. */
    private readonly onFollowEnd: () => void = () => {},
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
    // The right button gives orders, so the browser's menu must not open over the lane.
    canvas.addEventListener('contextmenu', (event) => event.preventDefault(), { signal });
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
    this.canvas.style.cursor = this.restingCursor();
  }

  setOverlays(overlays: Overlays): void {
    this.overlays = overlays;
  }

  setInsets(top: number, bottom: number, left: number, right: number): void {
    this.viewport = { ...this.viewport, top, bottom, left, right };
    this.refit();
  }

  setView(view: ViewName): void {
    this.endFollow();
    this.followed = view;
    this.refit();
  }

  /** Keeps the controlled champion in the middle of the view, or stops doing so. */
  setFollow(follow: boolean): void {
    this.follow = follow;
    if (follow && this.viewport.width > 0) {
      const free = this.viewport.width - this.viewport.left - this.viewport.right;
      this.followed = null;
      this.camera = clampCamera({ ...this.camera, scale: Math.max(this.camera.scale, free / FOLLOW_SPAN_UNITS) }, this.sim.lane, this.viewport);
    }
  }

  private endFollow(): void {
    if (this.follow) {
      this.follow = false;
      this.onFollowEnd();
    }
  }

  private followChampion(frame: DrawFrame): void {
    const team = this.sim.getStatus().control;
    if (!this.follow || team === null || this.viewport.width === 0) {
      return;
    }
    const champion = frame.champions[team];
    const lane = this.sim.lane;
    // While the whole width of the lane fits, only x follows, so the lane does not bob up and down.
    const free = this.viewport.height - this.viewport.top - this.viewport.bottom;
    const y = 2 * lane.halfWidth * this.camera.scale <= free ? 0 : champion.y;
    this.camera = clampCamera({ ...this.camera, x: champion.x, y }, lane, this.viewport);
  }

  /** Where a world point is drawn, in CSS pixels of the page. The page check uses it to click a unit. */
  screenOf(x: number, y: number): { x: number; y: number } {
    return toScreen(this.camera, this.viewport, x, y);
  }

  private restingCursor(): string {
    return this.tool.mode === 'inspect' ? 'grab' : 'crosshair';
  }

  private championPixels(): number {
    return Math.max(this.sim.lane.champion.radius * this.camera.scale, MIN_CHAMPION_PIXELS);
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
    this.endFollow();
    this.followed = null;
    this.camera = clampCamera(camera, this.sim.lane, this.viewport);
  }

  private onFrame = (nowMs: number): void => {
    this.frameRequest = requestAnimationFrame(this.onFrame);
    this.sim.advance(this.lastFrameMs === null ? 0 : nowMs - this.lastFrameMs);
    this.lastFrameMs = nowMs;
    const frame = this.sim.frame();
    this.followChampion(frame);
    this.drawMain(frame, nowMs);
    this.drawOverview(frame);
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

  private drawMain(frame: DrawFrame, nowMs: number): void {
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
    const show = this.overlays;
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
    if (show.grid) {
      ctx.strokeStyle = p.grid;
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let x = firstMark; x <= lastMark; x += step) {
        const sx = Math.round(at(x, 0).x) + 0.5;
        ctx.moveTo(sx, wallTop);
        ctx.lineTo(sx, wallBottom);
      }
      ctx.stroke();
    }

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
      const fountain = at(side * lane.fountainX, 0).x;
      ctx.fillStyle = p.base;
      ctx.strokeStyle = p.mark;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(fountain - side * 11, centre, 6, 0, TAU);
      ctx.fill();
      ctx.stroke();
    }
    // The fountain areas: a champion is healed in its own and dies in the other team's.
    ctx.save();
    ctx.beginPath();
    ctx.rect(topLeft.x, wallTop, bottomRight.x - topLeft.x, laneHeight);
    ctx.clip();
    for (const team of [0, 1] as const) {
      const spot = at(team === 0 ? -lane.fountainX : lane.fountainX, 0);
      ctx.beginPath();
      ctx.arc(spot.x, spot.y, lane.fountainRadius * cam.scale, 0, TAU);
      ctx.globalAlpha = 0.1;
      ctx.fillStyle = p.team[team];
      ctx.fill();
      ctx.globalAlpha = 0.7;
      ctx.strokeStyle = p.team[team];
      ctx.lineWidth = 1.5;
      ctx.setLineDash([3, 5]);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;
    }
    ctx.restore();
    crossLine(0, p.mid, [], 1.5);
    if (show.centreLine) {
      ctx.strokeStyle = p.mark;
      ctx.globalAlpha = 0.6;
      ctx.lineWidth = 1;
      ctx.setLineDash([8, 6]);
      ctx.beginPath();
      ctx.moveTo(spawnLeft, Math.round(centre) + 0.5);
      ctx.lineTo(spawnRight, Math.round(centre) + 0.5);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;
    }

    ctx.strokeStyle = p.wall;
    ctx.lineWidth = 1.5;
    ctx.strokeRect(topLeft.x, wallTop, bottomRight.x - topLeft.x, laneHeight);

    const drawn = this.drawn;
    drawn.clear();
    for (const m of frame.minions) {
      drawn.set(minionKey(m.team, m.serial), m);
    }
    const selected = this.sim.getStatus().inspection;
    const selectedId = selected !== null && selected.present ? selected.id : null;
    const isSelected = (team: Team, serial: number) =>
      selectedId !== null && selectedId.type === 'minion' && selectedId.team === team && selectedId.serial === serial;
    const isSelectedTower = (t: Tower) =>
      selectedId !== null && selectedId.type === 'tower' && selectedId.team === t.team && selectedId.slot === t.slot;
    const control = this.sim.getStatus().control;
    // A champion's own marks are always drawn for the controlled one and for a pinned one.
    const isMarked = (c: Champion) => c.team === control || (selectedId !== null && selectedId.type === 'champion' && selectedId.team === c.team);

    const circle = (x: number, y: number, worldRadius: number) => {
      const s = at(x, y);
      ctx.beginPath();
      ctx.arc(s.x, s.y, worldRadius * cam.scale, 0, TAU);
      ctx.stroke();
    };
    const visible = (x: number, reach: number) => {
      const sx = at(x, 0).x;
      const r = reach * cam.scale;
      return sx > -r && sx < width + r;
    };

    // Ranges. An attack range is drawn from the centre out to where the edge of a target must be:
    // the range plus the unit's own radius for a minion, the range alone for a tower.
    ctx.lineWidth = 1;
    for (const t of frame.towers) {
      if (t.alive && (show.towerRange || isSelectedTower(t)) && visible(t.x, lane.tower.attackRange)) {
        const s = at(t.x, t.y);
        ctx.beginPath();
        ctx.arc(s.x, s.y, lane.tower.attackRange * cam.scale, 0, TAU);
        ctx.globalAlpha = 0.07;
        ctx.fillStyle = p.team[t.team];
        ctx.fill();
        ctx.globalAlpha = 0.75;
        ctx.strokeStyle = p.team[t.team];
        ctx.setLineDash([6, 4]);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.globalAlpha = 1;
      }
    }
    for (const m of frame.minions) {
      const k = lane.kinds[m.kind];
      const chosen = isSelected(m.team, m.serial);
      if (!visible(m.x, k.acquisitionRange)) {
        continue;
      }
      ctx.strokeStyle = p.team[m.team];
      if (show.acquisition || chosen) {
        ctx.globalAlpha = chosen ? 0.8 : 0.22;
        ctx.setLineDash([2, 4]);
        circle(m.x, m.y, k.acquisitionRange);
        ctx.setLineDash([]);
      }
      if (show.attackRange || chosen) {
        ctx.globalAlpha = chosen ? 0.95 : 0.38;
        circle(m.x, m.y, k.attackRange + k.radius);
      }
      if (show.collision || chosen) {
        ctx.globalAlpha = chosen ? 0.9 : 0.55;
        ctx.strokeStyle = p.mid;
        circle(m.x, m.y, k.collisionRadius);
      }
      ctx.globalAlpha = 1;
    }

    for (const c of frame.champions) {
      const reach = lane.champion.attackRange + lane.champion.radius;
      if (c.alive && (show.attackRange || isMarked(c)) && visible(c.x, reach)) {
        const s = at(c.x, c.y);
        ctx.beginPath();
        ctx.arc(s.x, s.y, reach * cam.scale, 0, TAU);
        ctx.strokeStyle = p.team[c.team];
        ctx.fillStyle = p.team[c.team];
        if (isMarked(c)) {
          ctx.globalAlpha = 0.05;
          ctx.fill();
        }
        ctx.globalAlpha = isMarked(c) ? 0.95 : 0.38;
        ctx.lineWidth = isMarked(c) ? 1.5 : 1;
        ctx.stroke();
        ctx.globalAlpha = 1;
        ctx.lineWidth = 1;
      }
    }

    const targetSpot = (team: Team, target: TargetRef): { x: number; y: number } | null => {
      const enemy = team === 0 ? 1 : 0;
      if (target.kind === 'minion') {
        return drawn.get(minionKey(enemy, target.serial)) ?? null;
      }
      if (target.kind === 'tower') {
        return frame.towers.find((t) => t.team === enemy && t.slot === target.slot) ?? null;
      }
      if (target.kind === 'champion') {
        return frame.champions[enemy].alive ? frame.champions[enemy] : null;
      }
      return null;
    };
    // Target lines. Solid while the attacker winds up, dashed while it walks to its target or waits for its attack timer.
    const targetLine = (from: { x: number; y: number }, team: Team, target: TargetRef, windingUp: boolean, weight: number, strong: boolean) => {
      const to = targetSpot(team, target);
      if (to === null) {
        return;
      }
      const a = at(from.x, from.y);
      const b = at(to.x, to.y);
      ctx.strokeStyle = p.team[team];
      ctx.lineWidth = windingUp ? weight * 1.6 : weight;
      ctx.globalAlpha = strong ? 1 : windingUp ? 0.8 : 0.45;
      ctx.setLineDash(windingUp ? [] : [4, 4]);
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
      // A dot at the target's end tells the two ends apart.
      ctx.setLineDash([]);
      ctx.fillStyle = p.team[team];
      ctx.beginPath();
      ctx.arc(b.x, b.y, weight + 1, 0, TAU);
      ctx.fill();
      ctx.globalAlpha = 1;
    };
    for (const m of frame.minions) {
      const involved =
        isSelected(m.team, m.serial) ||
        (selectedId !== null &&
          selectedId.team !== m.team &&
          ((selectedId.type === 'minion' && m.target.kind === 'minion' && m.target.serial === selectedId.serial) ||
            (selectedId.type === 'tower' && m.target.kind === 'tower' && m.target.slot === selectedId.slot) ||
            (selectedId.type === 'champion' && m.target.kind === 'champion')));
      if (m.target.kind !== 'none' && (show.targets || involved)) {
        targetLine(m, m.team, m.target, m.windingUp, 1, involved);
      }
    }
    for (const t of frame.towers) {
      if (t.alive && t.target.kind !== 'none' && (show.targets || isSelectedTower(t))) {
        targetLine(t, t.team, t.target, t.windingUp, 2, true);
      }
    }
    for (const c of frame.champions) {
      if (!c.alive || !(show.targets || isMarked(c))) {
        continue;
      }
      if (c.order === 'attack') {
        targetLine(c, c.team, c.target, c.windingUp, 2, true);
      } else if (c.order === 'move') {
        // A Move order: a dashed line to a cross at the destination.
        const a = at(c.x, c.y);
        const b = at(c.destinationX, c.destinationY);
        ctx.strokeStyle = p.team[c.team];
        ctx.globalAlpha = 0.8;
        ctx.lineWidth = 1.5;
        ctx.setLineDash([2, 5]);
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.globalAlpha = 1;
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.moveTo(b.x - 5, b.y - 5);
        ctx.lineTo(b.x + 5, b.y + 5);
        ctx.moveTo(b.x + 5, b.y - 5);
        ctx.lineTo(b.x - 5, b.y + 5);
        ctx.stroke();
      }
    }
    ctx.setLineDash([]);

    this.drawTowers(frame, wallTop, wallBottom);

    const outline = Math.max(1, Math.min(2, cam.scale * 6));
    for (const m of frame.minions) {
      const s = at(m.x, m.y);
      const r = this.minionPixels(m.kind);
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
      // Zoomed far out, a ring and a bar per minion would hide the minions themselves.
      const detailed = r >= 5;
      if (show.windup && m.windingUp && detailed) {
        const windup = lane.kinds[m.kind].windup;
        const done = windup > 0 ? 1 - (m.windupEndsAt - frame.nowSubticks) / windup : 1;
        ctx.strokeStyle = p.mid;
        ctx.lineWidth = 2;
        ctx.lineCap = 'butt';
        ctx.beginPath();
        ctx.arc(s.x, s.y, r + 3, -Math.PI / 2, -Math.PI / 2 + TAU * Math.max(0.02, Math.min(1, done)));
        ctx.stroke();
      }
      if (detailed) {
        this.hpBar(s.x, s.y - r - (show.windup ? 9 : 7), Math.max(r * 2, 14), m.kind === 2 ? 4 : 3, m.hp / m.maxHp, m.doomed ? p.bad : p.team[m.team]);
      }
      if (isSelected(m.team, m.serial)) {
        ctx.strokeStyle = p.mid;
        ctx.lineWidth = 2;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.arc(s.x, s.y, r + 7, 0, TAU);
        ctx.stroke();
        ctx.setLineDash([]);
      }
    }

    for (const area of frame.areas) {
      this.drawArea(area, frame.nowSubticks);
    }

    for (const c of frame.champions) {
      this.drawChampion(c, frame.nowSubticks, c.team === control, selectedId !== null && selectedId.type === 'champion' && selectedId.team === c.team);
    }

    for (const shot of frame.projectiles) {
      this.drawProjectile(shot, selected !== null && selected.present && selected.projectile === shot);
    }

    // Minions placed while paused exist only from the next tick, so until then they are drawn as outlines.
    ctx.setLineDash([4, 3]);
    ctx.lineWidth = 1.5;
    for (const q of frame.queued) {
      const s = at(q.x, q.y);
      minionPath(ctx, q.kind, s.x, s.y, this.minionPixels(q.kind), q.team === 0 ? 1 : -1);
      ctx.strokeStyle = p.team[q.team];
      ctx.stroke();
    }
    ctx.setLineDash([]);

    this.drawOrderMark(nowMs);
    this.drawToolHint();
    this.drawLabels(wallTop, wallBottom, show.grid ? step : 0, firstMark, lastMark);
  }

  private hpBar(centreX: number, top: number, barWidth: number, barHeight: number, share: number, colour: string): void {
    const ctx = this.ctx;
    const left = Math.round(centreX - barWidth / 2);
    const y = Math.round(top);
    ctx.fillStyle = this.palette.barBack;
    ctx.fillRect(left - 1, y - 1, barWidth + 2, barHeight + 2);
    ctx.fillStyle = colour;
    ctx.fillRect(left, y, Math.max(1, barWidth * Math.max(0, Math.min(1, share))), barHeight);
  }

  /**
   * A champion: a disc in its team's colour with its level inside, larger than any minion. Around it, from the
   * inside out: the windup ring that fills while an attack winds up, the attack timer that fills until the next
   * attack may begin, and the recall ring that fills while a recall is channelled.
   */
  private drawChampion(c: Champion, nowSubticks: number, controlled: boolean, selected: boolean): void {
    const ctx = this.ctx;
    const p = this.palette;
    const s = toScreen(this.camera, this.viewport, c.x, c.y);
    const r = this.championPixels();
    if (s.x < -80 || s.x > this.viewport.width + 80) {
      return;
    }
    const subticksPerSecond = this.sim.engine.ticksPerSecond * this.sim.engine.subticksPerTick;
    const secondsUntil = (time: number) => Math.max(0, (time - nowSubticks) / subticksPerSecond).toFixed(1);
    const arc = (radius: number, share: number, colour: string, lineWidth: number) => {
      ctx.strokeStyle = colour;
      ctx.lineWidth = lineWidth;
      ctx.lineCap = 'butt';
      ctx.beginPath();
      ctx.arc(s.x, s.y, radius, -Math.PI / 2, -Math.PI / 2 + TAU * Math.max(0.02, Math.min(1, share)));
      ctx.stroke();
    };
    const caption = (text: string, y: number, colour: string) => {
      ctx.font = LABEL_FONT;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'alphabetic';
      // A champion at its fountain stands at the edge of the view, and its caption stays clear of the panels.
      const textWidth = ctx.measureText(text).width;
      const vp = this.viewport;
      const left = Math.max(vp.left + 6, Math.min(vp.width - vp.right - 6 - textWidth, s.x - textWidth / 2));
      ctx.lineJoin = 'round';
      ctx.lineWidth = 4;
      ctx.strokeStyle = p.lane;
      ctx.strokeText(text, left, y);
      ctx.fillStyle = colour;
      ctx.fillText(text, left, y);
    };

    ctx.globalAlpha = c.alive ? 1 : 0.35;
    ctx.beginPath();
    ctx.arc(s.x, s.y, r, 0, TAU);
    ctx.fillStyle = p.team[c.team];
    ctx.fill();
    ctx.strokeStyle = p.mid;
    ctx.lineWidth = controlled ? 3 : 2;
    ctx.stroke();
    ctx.font = `700 ${Math.max(10, Math.min(16, Math.round(r * 1.05)))}px system-ui, -apple-system, "Segoe UI", Roboto, sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = p.lane;
    ctx.fillText(String(c.level), s.x, s.y + 0.5);
    ctx.textAlign = 'left';
    ctx.globalAlpha = 1;

    if (!c.alive) {
      caption(`respawns in ${secondsUntil(c.respawnAt)} s`, s.y + r + 15, p.label);
      return;
    }
    const marked = controlled || selected;
    if ((this.overlays.windup || marked) && c.windingUp) {
      const length = c.windupEndsAt - c.windupBeganAt;
      arc(r + 4, length > 0 ? (nowSubticks - c.windupBeganAt) / length : 1, p.mid, 3);
    } else if (marked && c.attackReadyAt > nowSubticks && c.attackPeriod > 0) {
      arc(r + 4, 1 - (c.attackReadyAt - nowSubticks) / c.attackPeriod, p.label, 1.5);
    }
    if (c.order === 'recall') {
      const length = this.sim.lane.champion.recall;
      arc(r + 9, length > 0 ? 1 - (c.recallEndsAt - nowSubticks) / length : 1, p.window, 3);
      caption(`recall ${secondsUntil(c.recallEndsAt)} s`, s.y + r + 24, p.label);
    } else if (controlled) {
      caption('you', s.y + r + (selected ? 28 : 18), p.label);
    }
    this.hpBar(s.x, s.y - r - 16, Math.max(r * 2.6, 36), 5, c.hp / c.maxHp, p.team[c.team]);
    if (selected) {
      ctx.strokeStyle = p.mid;
      ctx.lineWidth = 2;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.arc(s.x, s.y, r + 13, 0, TAU);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  /** Where the last order was clicked: a ring that shrinks and fades. */
  private drawOrderMark(nowMs: number): void {
    const mark = this.orderMark;
    if (mark === null) {
      return;
    }
    const age = (nowMs - mark.atMs) / ORDER_MARK_MS;
    if (age >= 1) {
      this.orderMark = null;
      return;
    }
    const ctx = this.ctx;
    const s = toScreen(this.camera, this.viewport, mark.x, mark.y);
    ctx.globalAlpha = 1 - Math.max(0, age);
    ctx.strokeStyle = mark.attack ? this.palette.bad : this.palette.mid;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(s.x, s.y, 4 + 10 * (1 - Math.max(0, age)), 0, TAU);
    ctx.stroke();
    ctx.globalAlpha = 1;
  }

  private drawTowers(frame: DrawFrame, wallTop: number, wallBottom: number): void {
    const ctx = this.ctx;
    const p = this.palette;
    const lane = this.sim.lane;
    const cam = this.camera;
    const selected = this.sim.getStatus().inspection;
    ctx.font = LABEL_FONT;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';
    for (const t of frame.towers) {
      const s = toScreen(cam, this.viewport, t.x, t.y);
      const half = Math.max(lane.tower.radius * cam.scale, MIN_TOWER_PIXELS);
      if (s.x < -80 || s.x > this.viewport.width + 80) {
        continue;
      }
      // A faint line marks the tower's x across the lane, since the tower stands beside the centre line.
      ctx.strokeStyle = p.mark;
      ctx.lineWidth = 1;
      ctx.setLineDash([2, 4]);
      ctx.beginPath();
      ctx.moveTo(Math.round(s.x) + 0.5, wallTop);
      ctx.lineTo(Math.round(s.x) + 0.5, wallBottom);
      ctx.stroke();
      ctx.setLineDash([]);

      let note = '';
      if (!t.alive) {
        // Rubble: an empty dashed outline with a cross.
        ctx.strokeStyle = p.mark;
        ctx.lineWidth = 1.5;
        ctx.setLineDash([3, 3]);
        ctx.strokeRect(s.x - half, s.y - half, half * 2, half * 2);
        ctx.setLineDash([]);
        ctx.beginPath();
        ctx.moveTo(s.x - half * 0.6, s.y - half * 0.6);
        ctx.lineTo(s.x + half * 0.6, s.y + half * 0.6);
        ctx.moveTo(s.x + half * 0.6, s.y - half * 0.6);
        ctx.lineTo(s.x - half * 0.6, s.y + half * 0.6);
        ctx.stroke();
        note = 'fallen';
      } else {
        ctx.fillStyle = p.lane;
        ctx.strokeStyle = p.team[t.team];
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.rect(s.x - half, s.y - half, half * 2, half * 2);
        ctx.fill();
        ctx.stroke();
        // The core is filled while the tower can be attacked and hollow while it cannot.
        ctx.beginPath();
        ctx.arc(s.x, s.y, half * 0.45, 0, TAU);
        if (t.exposed) {
          ctx.fillStyle = p.team[t.team];
          ctx.fill();
        } else {
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }
        if (this.overlays.windup && t.windingUp) {
          const windup = lane.tower.windup;
          const done = windup > 0 ? 1 - (t.windupEndsAt - frame.nowSubticks) / windup : 1;
          ctx.strokeStyle = p.mid;
          ctx.lineWidth = 2.5;
          ctx.beginPath();
          ctx.arc(s.x, s.y, half * 1.42 + 3, -Math.PI / 2, -Math.PI / 2 + TAU * Math.max(0.02, Math.min(1, done)));
          ctx.stroke();
        }
        if (t.slot === 0) {
          this.hpBar(s.x, s.y - half - 10, Math.max(half * 2, 22), 4, t.hp / t.maxHp, p.team[t.team]);
          note = `${Math.ceil(t.hp / 100).toLocaleString('en-US')} HP`;
        } else {
          note = t.exposed ? 'exposed' : 'cannot be attacked';
        }
      }
      if (t.alive && t.ramp > 0) {
        // The hits in a row on a champion, which raise the tower's damage.
        const text = `ramp ${t.ramp}`;
        ctx.lineJoin = 'round';
        ctx.lineWidth = 4;
        ctx.strokeStyle = p.lane;
        ctx.strokeText(text, s.x, s.y - half - 16);
        ctx.fillStyle = p.bad;
        ctx.fillText(text, s.x, s.y - half - 16);
      }
      const selectedHere =
        selected !== null && selected.id.type === 'tower' && selected.id.team === t.team && selected.id.slot === t.slot;
      if (selectedHere) {
        ctx.strokeStyle = p.mid;
        ctx.lineWidth = 2;
        ctx.setLineDash([3, 3]);
        ctx.strokeRect(s.x - half - 6, s.y - half - 6, half * 2 + 12, half * 2 + 12);
        ctx.setLineDash([]);
      }
      const inFreeArea = s.x > this.viewport.left + 40 && s.x < this.viewport.width - this.viewport.right - 40;
      if (half >= 10 && inFreeArea) {
        ctx.lineJoin = 'round';
        ctx.lineWidth = 4;
        ctx.strokeStyle = p.lane;
        ctx.strokeText(note, s.x, s.y + half + 15);
        ctx.fillStyle = p.label;
        ctx.fillText(note, s.x, s.y + half + 15);
      }
    }
    ctx.textAlign = 'left';
  }

  /** An Orb on its way: the circle it will hit, to scale, with a disc inside that has grown to it when it lands. */
  private drawArea(area: Area, nowSubticks: number): void {
    const ctx = this.ctx;
    const s = toScreen(this.camera, this.viewport, area.x, area.y);
    const r = area.radius * this.camera.scale;
    const delay = this.sim.lane.champion.orbDelay;
    const done = delay > 0 ? Math.max(0, Math.min(1, 1 - (area.landsAt - nowSubticks) / delay)) : 1;
    ctx.fillStyle = this.palette.team[area.team];
    ctx.globalAlpha = 0.22;
    ctx.beginPath();
    ctx.arc(s.x, s.y, r * done, 0, TAU);
    ctx.fill();
    ctx.globalAlpha = 1;
    ctx.strokeStyle = this.palette.team[area.team];
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(s.x, s.y, r, 0, TAU);
    ctx.stroke();
  }

  /** A caster's shot is a small dot, a siege minion's a larger one, a tower's a diamond, a champion's a dot with a heavy outline. */
  private drawProjectile(shot: Projectile, selected: boolean): void {
    const ctx = this.ctx;
    const s = toScreen(this.camera, this.viewport, shot.x, shot.y);
    const grow = Math.max(1, Math.min(1.8, this.camera.scale * 5));
    const r = (shot.source === 'caster' ? 2.4 : shot.source === 'siege' ? 3.8 : shot.source === 'champion' ? 3.4 : 4.6) * grow;
    ctx.beginPath();
    if (shot.source === 'tower') {
      ctx.moveTo(s.x, s.y - r);
      ctx.lineTo(s.x + r, s.y);
      ctx.lineTo(s.x, s.y + r);
      ctx.lineTo(s.x - r, s.y);
      ctx.closePath();
    } else {
      ctx.arc(s.x, s.y, r, 0, TAU);
    }
    ctx.fillStyle = this.palette.team[shot.team];
    ctx.fill();
    ctx.strokeStyle = this.palette.mid;
    ctx.lineWidth = shot.source === 'champion' ? 2 : 1;
    ctx.stroke();
    if (selected) {
      ctx.lineWidth = 2;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.arc(s.x, s.y, r + 6, 0, TAU);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  /** What a click would do: the ghost of the minion to place, or a ring on the minion a tool would change. */
  private drawToolHint(): void {
    if (this.hover === null || this.press !== null || this.tool.mode === 'inspect') {
      return;
    }
    const ctx = this.ctx;
    const world = toWorld(this.camera, this.viewport, this.hover.x, this.hover.y);
    if (this.tool.mode === 'play') {
      // The unit a right click would order an attack on.
      const aim = this.sim.pickOrderTarget(world.x, world.y, this.pickReach);
      if (aim !== null) {
        const pixels =
          aim.target === 'champion'
            ? this.championPixels()
            : aim.target === 'tower'
              ? Math.max(aim.radius * this.camera.scale, MIN_TOWER_PIXELS) * 1.42
              : Math.max(aim.radius * this.camera.scale, MIN_MINION_PIXELS);
        const s = toScreen(this.camera, this.viewport, aim.x, aim.y);
        ctx.strokeStyle = this.palette.bad;
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.arc(s.x, s.y, pixels + 6, 0, TAU);
        ctx.stroke();
      }
      return;
    }
    if (this.tool.mode === 'place') {
      if (this.tool.canPlace && insideLane(this.sim.lane, world.x, world.y)) {
        const r = this.minionPixels(this.tool.kind);
        minionPath(ctx, this.tool.kind, this.hover.x, this.hover.y, r, this.tool.team === 0 ? 1 : -1);
        ctx.globalAlpha = 0.4;
        ctx.fillStyle = this.palette.team[this.tool.team];
        ctx.fill();
        ctx.globalAlpha = 1;
      }
      return;
    }
    const minion = this.sim.pickMinion(world.x, world.y, this.pickReach);
    const found = minion === null ? undefined : this.drawn.get(minionKey(minion.team, minion.serial));
    if (found !== undefined) {
      const s = toScreen(this.camera, this.viewport, found.x, found.y);
      ctx.strokeStyle = this.palette.bad;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(s.x, s.y, this.minionPixels(found.kind) + 5, 0, TAU);
      ctx.stroke();
    }
  }

  private minionPixels(kind: MinionKind): number {
    const kinds = this.sim.lane.kinds;
    const smallest = Math.min(kinds[0].radius, kinds[1].radius, kinds[2].radius);
    return Math.max(kinds[kind].radius * this.camera.scale, (MIN_MINION_PIXELS * kinds[kind].radius) / smallest);
  }

  /** How far from a unit's centre, in units, a click still picks it. */
  private pickReach = (radius: number): number =>
    Math.max(radius, MIN_MINION_PIXELS / this.camera.scale) + PICK_SLACK_PIXELS / this.camera.scale;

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
    const freeLeft = vp.left + 6;
    const freeRight = vp.width - vp.right - 6;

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
      const left = Math.max(freeLeft, Math.min(freeRight - textWidth, centre - textWidth / 2));
      // A label pushed far from its mark by a panel or the window edge would point at nothing.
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

    if (step === 0) {
      return;
    }
    taken.length = 0;
    const caption = 'x, units';
    place(freeLeft + 6 + ctx.measureText(caption).width / 2, caption, marksY, p.label, marksHalo);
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

  private drawOverview(frame: DrawFrame): void {
    const ctx = this.overviewCtx;
    const { width, height } = this.fit(this.overview, ctx);
    const lane = this.sim.lane;
    const p = this.palette;
    const x = (worldX: number) => this.overviewX(width, worldX);

    ctx.fillStyle = p.base;
    ctx.fillRect(0, 0, width, height);
    ctx.fillStyle = p.lane;
    ctx.fillRect(x(-lane.spawnX), 0, x(lane.spawnX) - x(-lane.spawnX), height);

    for (const t of frame.towers) {
      ctx.fillStyle = t.alive ? p.team[t.team] : p.mark;
      ctx.globalAlpha = t.alive ? 1 : 0.5;
      ctx.fillRect(Math.round(x(t.x)) - 1, height / 2 - 4, 3, 8);
    }
    ctx.globalAlpha = 1;
    ctx.fillStyle = p.mid;
    ctx.fillRect(Math.round(x(0)), 0, 1, height);

    // Team 0 runs along the upper half and team 1 along the lower, so two waves that pass each other stay readable.
    for (const m of frame.minions) {
      ctx.fillStyle = p.team[m.team];
      ctx.fillRect(x(m.x) - 1.5, m.team === 0 ? height * 0.5 - 7 : height * 0.5 + 2, 3, 5);
    }
    for (const c of frame.champions) {
      const centreY = c.team === 0 ? height * 0.5 - 4.5 : height * 0.5 + 4.5;
      ctx.globalAlpha = c.alive ? 1 : 0.35;
      ctx.beginPath();
      ctx.arc(x(c.x), centreY, 4, 0, TAU);
      ctx.fillStyle = p.team[c.team];
      ctx.fill();
      ctx.strokeStyle = p.mid;
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.globalAlpha = 1;
    }

    const left = Math.max(0, x(toWorld(this.camera, this.viewport, this.viewport.left, 0).x));
    const right = Math.min(width, x(toWorld(this.camera, this.viewport, this.viewport.width - this.viewport.right, 0).x));
    ctx.fillStyle = p.window;
    ctx.globalAlpha = 0.14;
    ctx.fillRect(left, 0, right - left, height);
    ctx.globalAlpha = 1;
    ctx.strokeStyle = p.window;
    ctx.lineWidth = 1.5;
    ctx.strokeRect(left + 0.75, 0.75, Math.max(2, right - left - 1.5), height - 1.5);
  }

  /** A right click in the play tool: one order for the controlled champion, an attack on the unit under the cursor or a move to the point. */
  private giveOrder(event: PointerEvent): void {
    const lane = this.sim.lane;
    const world = toWorld(this.camera, this.viewport, event.offsetX, event.offsetY);
    const aim = this.sim.pickOrderTarget(world.x, world.y, this.pickReach);
    if (aim !== null) {
      this.orderMark = { x: aim.x, y: aim.y, attack: true, atMs: performance.now() };
      this.sim.order({ op: 'attack', target: aim.target, serial: aim.serial });
      return;
    }
    // A click beside the lane sends the champion to the nearest point of the field.
    const x = Math.max(-lane.fountainX, Math.min(lane.fountainX, world.x));
    const y = Math.max(-lane.halfWidth, Math.min(lane.halfWidth, world.y));
    this.orderMark = { x, y, attack: false, atMs: performance.now() };
    this.sim.order({ op: 'move', x, y });
  }

  /** Casts the controlled champion's Orb at the cursor, or as near to it as its range and the field allow. */
  castAtCursor(): void {
    const team = this.sim.getStatus().control;
    if (this.hover === null || team === null) {
      return;
    }
    const lane = this.sim.lane;
    const world = toWorld(this.camera, this.viewport, this.hover.x, this.hover.y);
    const from = this.sim.getStatus().champions[team];
    const dx = Math.max(-lane.fountainX, Math.min(lane.fountainX, world.x)) - from.x;
    const dy = Math.max(-lane.halfWidth, Math.min(lane.halfWidth, world.y)) - from.y;
    // A little inside the range, so that rounding never makes the engine refuse the point.
    const share = Math.min(1, (lane.champion.orbRange * 0.999) / Math.max(1, Math.hypot(dx, dy)));
    this.sim.order({ op: 'cast', x: from.x + dx * share, y: from.y + dy * share });
  }

  private onPointerDown = (event: PointerEvent): void => {
    if (event.button === 2 && this.tool.mode === 'play' && this.sim.getStatus().control !== null) {
      this.giveOrder(event);
      return;
    }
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
    this.canvas.style.cursor = this.restingCursor();
    if (press === null || press.dragged) {
      return;
    }
    const world = toWorld(this.camera, this.viewport, event.offsetX, event.offsetY);
    const tool = this.tool;
    if (tool.mode === 'inspect' || tool.mode === 'play') {
      this.sim.selectAt(world.x, world.y, this.pickReach);
    } else if (tool.mode === 'place') {
      if (tool.canPlace && insideLane(this.sim.lane, world.x, world.y)) {
        this.sim.place({ team: tool.team, kind: tool.kind, x: world.x, y: world.y });
      }
    } else {
      const minion = this.sim.pickMinion(world.x, world.y, this.pickReach);
      if (minion === null) {
        return;
      }
      if (tool.mode === 'remove') {
        this.sim.remove(minion.team, minion.serial);
      } else if (tool.damage.how === 'by') {
        this.sim.damage(minion.team, minion.serial, tool.damage.hp * 100);
      } else {
        this.sim.damageTo(minion.team, minion.serial, tool.damage.hp * 100);
      }
    }
  };

  private onWheel = (event: WheelEvent): void => {
    event.preventDefault();
    const factor = Math.exp(-event.deltaY * 0.0015);
    this.followed = null;
    // While the view follows a champion the next frame puts it back in the middle, so this only changes the zoom.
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
