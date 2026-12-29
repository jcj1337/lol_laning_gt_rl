// The canvas side of the full map's page: the map, everything on it, and the pointer input.
// React never runs in here. The frame loop reads the playback directly.
import type { Viewport } from '../camera';
import { clock } from '../format';
import {
  CELL_PIXELS,
  clampCamera,
  groundPixels,
  halfSide,
  toScreen,
  wholeMap,
  zoomAround,
  type Camera,
  type Colour,
} from './camera';
import {
  ROLE_LETTERS,
  unitKey,
  type Camp,
  type Champion,
  type Frame,
  type Minion,
  type Monster,
  type Point,
  type RiftMap,
  type Structure,
  type Team,
  type Unit,
  type UnitId,
} from './engine';
import type { Playback } from './playback';

export interface Overlays {
  /** The team whose sight is shown, or null for everything. */
  fog: Team | null;
  targets: boolean;
  destinations: boolean;
  lanePaths: boolean;
  towerRanges: boolean;
  wards: boolean;
  camps: boolean;
}

export const DEFAULT_OVERLAYS: Overlays = {
  fog: null,
  targets: true,
  destinations: false,
  lanePaths: false,
  towerRanges: false,
  wards: true,
  camps: true,
};

interface Palette {
  open: string;
  wall: string;
  rim: string;
  river: string;
  brush: string;
  monster: string;
  text: string;
  quiet: string;
  outline: string;
  barBack: string;
  fog: string;
  team: [string, string];
}

const LABEL_FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
const TAU = Math.PI * 2;
// Shares in the rules are written in ten-thousandths.
const SHARE_SCALE = 10_000;
const DRAG_THRESHOLD = 4;
const PICK_SLACK_PIXELS = 6;
// From this scale on a camp's small monsters and unhurt minions have room for bars and labels.
const CLOSE_SCALE = 0.1;
// How much of the map the view shows across when it starts to follow a champion from far out.
const FOLLOW_SPAN_UNITS = 4500;
const MIN_PIXELS = { champion: 9, minion: 2.6, largeMinion: 4.5, tower: 6.5, nexus: 10, smallMonster: 3, largeMonster: 5, epicMonster: 8 };

const MONSTER_LETTERS: Partial<Record<Monster['kind'], string>> = {
  blue: 'B',
  gromp: 'G',
  'greater wolf': 'W',
  'crimson raptor': 'R',
  red: 'R+',
  'ancient krug': 'K',
  scuttler: 'S',
  dragon: 'Dr',
  elder: 'El',
  grub: 'g',
  herald: 'He',
  baron: 'Ba',
};
const CAMP_LABELS: Record<Camp['kind'], string> = {
  blue: 'blue',
  gromp: 'gromp',
  wolves: 'wolves',
  raptors: 'raptors',
  red: 'red',
  krugs: 'krugs',
  scuttler: 'scuttler',
  dragon: 'dragon',
  pit: 'pit',
};

function readPalette(): Palette {
  const style = getComputedStyle(document.documentElement);
  const read = (name: string) => style.getPropertyValue(name).trim();
  return {
    open: read('--rift-open'),
    wall: read('--rift-wall'),
    rim: read('--rift-rim'),
    river: read('--rift-river'),
    brush: read('--rift-brush'),
    monster: read('--rift-monster'),
    text: read('--text'),
    quiet: read('--scene-label'),
    outline: read('--rift-outline'),
    barBack: read('--rift-bar-back'),
    fog: read('--rift-fog'),
    team: [read('--team-0'), read('--team-1')],
  };
}

function rgb(hex: string): Colour {
  return [1, 3, 5].map((at) => parseInt(hex.slice(at, at + 2), 16)) as unknown as Colour;
}

function offscreen(side: number, pixels: Uint8ClampedArray<ArrayBuffer>): HTMLCanvasElement {
  const canvas = document.createElement('canvas');
  canvas.width = side;
  canvas.height = side;
  canvas.getContext('2d')!.putImageData(new ImageData(pixels, side, side), 0, 0);
  return canvas;
}

function isEpic(m: Monster): boolean {
  return m.kind === 'dragon' || m.kind === 'elder' || m.kind === 'herald' || m.kind === 'baron';
}

export class Scene {
  private readonly ctx: CanvasRenderingContext2D;
  private palette = readPalette();
  private camera: Camera = { x: 0, y: 0, scale: 0.05 };
  private viewport: Viewport = { width: 0, height: 0, top: 0, bottom: 0, left: 0, right: 0 };
  // The whole map stays fitted when the window changes, until the camera is moved by hand.
  private fitted = true;
  private overlays: Overlays = DEFAULT_OVERLAYS;
  private following = false;
  private press: { x: number; y: number; dragged: boolean } | null = null;
  private hover: { x: number; y: number } | null = null;
  private ground: { map: RiftMap; picture: HTMLCanvasElement } | null = null;
  private fog: { cells: Uint8Array; picture: HTMLCanvasElement } | null = null;
  private frameRequest = 0;
  private lastFrameMs: number | null = null;
  private readonly stop = new AbortController();
  // Where each unit is drawn in this display frame, in world units.
  private readonly drawn = new Map<string, Point>();

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly playback: Playback,
    /** Called when the camera stops following because the view was moved by hand. */
    private readonly onFollowEnd: () => void,
  ) {
    this.ctx = canvas.getContext('2d')!;
    const signal = this.stop.signal;
    canvas.addEventListener('pointerdown', this.onPointerDown, { signal });
    canvas.addEventListener('pointermove', this.onPointerMove, { signal });
    canvas.addEventListener('pointerup', this.onPointerUp, { signal });
    canvas.addEventListener('pointercancel', () => (this.press = null), { signal });
    canvas.addEventListener('pointerleave', () => (this.hover = null), { signal });
    canvas.addEventListener('wheel', this.onWheel, { signal, passive: false });
    const repaint = () => {
      this.palette = readPalette();
      this.ground = null;
      this.fog = null;
    };
    window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', repaint, { signal });
    this.frameRequest = requestAnimationFrame(this.onFrame);
  }

  destroy(): void {
    cancelAnimationFrame(this.frameRequest);
    this.stop.abort();
  }

  setOverlays(overlays: Overlays): void {
    this.overlays = overlays;
  }

  setInsets(top: number, bottom: number, left: number, right: number): void {
    this.viewport = { ...this.viewport, top, bottom, left, right };
    this.refit();
  }

  showWholeMap(): void {
    this.endFollow();
    this.fitted = true;
    this.refit();
  }

  setFollow(follow: boolean): void {
    if (follow && !this.following) {
      const free = this.viewport.width - this.viewport.left - this.viewport.right;
      this.fitted = false;
      this.camera = clampCamera({ ...this.camera, scale: Math.max(this.camera.scale, free / FOLLOW_SPAN_UNITS) }, this.half(), this.viewport);
    }
    this.following = follow;
  }

  /** Moves the view to a point of the map, close enough to see the units there. */
  lookAt(x: number, y: number, spanUnits = FOLLOW_SPAN_UNITS): void {
    const free = Math.min(this.viewport.width - this.viewport.left - this.viewport.right, this.viewport.height - this.viewport.top - this.viewport.bottom);
    this.moveCamera({ x, y, scale: free / spanUnits });
  }

  /** Where a world point is drawn, in CSS pixels of the page. The page check uses it to click a unit. */
  screenOf(x: number, y: number): Point {
    return toScreen(this.camera, this.viewport, x, y);
  }

  private half(): number {
    const map = this.playback.replay?.map;
    return map === undefined ? 7425 : halfSide(map);
  }

  private refit(): void {
    if (this.viewport.width > 0) {
      this.camera = this.fitted ? wholeMap(this.half(), this.viewport) : clampCamera(this.camera, this.half(), this.viewport);
    }
  }

  private moveCamera(camera: Camera): void {
    this.endFollow();
    this.fitted = false;
    this.camera = clampCamera(camera, this.half(), this.viewport);
  }

  private endFollow(): void {
    if (this.following) {
      this.following = false;
      this.onFollowEnd();
    }
  }

  // --------------------------------------------------------------------------------------- pointer
  private onPointerDown = (event: PointerEvent): void => {
    if (event.button === 0) {
      this.press = { x: event.clientX, y: event.clientY, dragged: false };
      this.canvas.setPointerCapture(event.pointerId);
    }
  };

  private onPointerMove = (event: PointerEvent): void => {
    this.hover = { x: event.clientX, y: event.clientY };
    const press = this.press;
    if (press === null) {
      return;
    }
    const [dx, dy] = [event.clientX - press.x, event.clientY - press.y];
    if (press.dragged || Math.hypot(dx, dy) > DRAG_THRESHOLD) {
      this.press = { x: event.clientX, y: event.clientY, dragged: true };
      this.moveCamera({ ...this.camera, x: this.camera.x - dx / this.camera.scale, y: this.camera.y + dy / this.camera.scale });
    }
  };

  private onPointerUp = (event: PointerEvent): void => {
    if (this.press !== null && !this.press.dragged) {
      this.playback.select(this.pick(event.clientX, event.clientY)?.unit ?? null);
    }
    this.press = null;
  };

  private onWheel = (event: WheelEvent): void => {
    event.preventDefault();
    const factor = Math.exp(-event.deltaY * (event.deltaMode === 1 ? 0.05 : 0.0015));
    if (this.following) {
      this.camera = clampCamera({ ...this.camera, scale: this.camera.scale * factor }, this.half(), this.viewport);
    } else {
      this.moveCamera(zoomAround(this.camera, this.half(), this.viewport, event.clientX, event.clientY, factor));
    }
  };

  /** The unit under a screen point. Champions come first, then what is fewer on the map. */
  private pick(sx: number, sy: number): Unit | null {
    const frame = this.playback.frame;
    if (frame === null) {
      return null;
    }
    const layers: ReadonlyArray<ReadonlyArray<{ u: Unit; r: number }>> = [
      this.shownChampions(frame).map((u) => ({ u, r: this.championPixels() })),
      this.shown(frame.monsters).map((u) => ({ u, r: this.monsterPixels(u) })),
      frame.structures.map((u) => ({ u, r: this.structurePixels(u) })),
      this.shown(frame.minions).map((u) => ({ u, r: this.minionPixels(u) })),
    ];
    for (const layer of layers) {
      let best: Unit | null = null;
      let nearest = Infinity;
      for (const { u, r } of layer) {
        const at = this.placeOf(u);
        const distance = Math.hypot(at.x - sx, at.y - sy);
        if (distance <= r + PICK_SLACK_PIXELS && distance < nearest) {
          best = u;
          nearest = distance;
        }
      }
      if (best !== null) {
        return best;
      }
    }
    return null;
  }

  // ---------------------------------------------------------------------------------- what is shown
  private isSeen(u: Unit): boolean {
    return this.overlays.fog === null || u.seenBy[this.overlays.fog];
  }

  private shown<T extends Unit>(units: readonly T[]): T[] {
    return units.filter((u) => this.isSeen(u));
  }

  private shownChampions(frame: Frame): Champion[] {
    return frame.champions.filter((c) => c.alive && this.isSeen(c));
  }

  private sizeOf(radius: number, least: number): number {
    return Math.max(radius * this.camera.scale, least);
  }
  private championPixels(): number {
    return this.sizeOf(this.rule('champion.radius'), MIN_PIXELS.champion);
  }
  private minionPixels(m: Minion): number {
    const key = m.kind === 'herald' ? 'herald_minion.radius' : `${m.kind}.radius`;
    return this.sizeOf(this.rule(key), m.kind === 'super' || m.kind === 'herald' ? MIN_PIXELS.largeMinion : MIN_PIXELS.minion);
  }
  private monsterPixels(m: Monster): number {
    return this.sizeOf(m.radius, isEpic(m) ? MIN_PIXELS.epicMonster : m.large ? MIN_PIXELS.largeMonster : MIN_PIXELS.smallMonster);
  }
  private structurePixels(s: Structure): number {
    return this.sizeOf(s.radius, s.kind === 'nexus' ? MIN_PIXELS.nexus : MIN_PIXELS.tower);
  }

  private rule(key: string): number {
    const value = this.playback.replay!.map.rules.get(key);
    if (value === undefined) {
      throw new Error(`the replay's rules have no value "${key}"`);
    }
    return value;
  }

  private at(p: Point): Point {
    return toScreen(this.camera, this.viewport, p.x, p.y);
  }

  private placeOf(u: Unit): Point {
    return this.at(this.drawn.get(unitKey(u.unit)) ?? u);
  }

  // --------------------------------------------------------------------------------------- drawing
  private onFrame = (nowMs: number): void => {
    this.frameRequest = requestAnimationFrame(this.onFrame);
    this.playback.advance(this.lastFrameMs === null ? 0 : nowMs - this.lastFrameMs);
    this.lastFrameMs = nowMs;
    this.draw();
  };

  private fit(): void {
    const ratio = window.devicePixelRatio || 1;
    const { clientWidth: width, clientHeight: height } = this.canvas;
    const [bitmapWidth, bitmapHeight] = [Math.round(width * ratio), Math.round(height * ratio)];
    if (this.canvas.width !== bitmapWidth || this.canvas.height !== bitmapHeight) {
      this.canvas.width = bitmapWidth;
      this.canvas.height = bitmapHeight;
    }
    this.ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    this.ctx.clearRect(0, 0, width, height);
    if (width !== this.viewport.width || height !== this.viewport.height) {
      this.viewport = { ...this.viewport, width, height };
      this.refit();
    }
  }

  private draw(): void {
    this.fit();
    const { frame, replay } = this.playback;
    if (frame === null || replay === null) {
      return;
    }
    this.drawn.clear();
    for (const units of [frame.champions, frame.monsters, frame.structures, frame.minions]) {
      for (const u of units) {
        this.drawn.set(unitKey(u.unit), this.playback.drawnAt(u));
      }
    }
    this.followSelected(frame);

    const now = frame.game.tick * this.playback.engine.subticksPerTick;
    const map = replay.map;
    this.drawGround(map);
    this.drawFog();
    if (this.overlays.lanePaths) {
      this.drawLanePaths(map);
    }
    if (this.overlays.towerRanges) {
      this.drawTowerRanges(frame);
    }
    if (this.overlays.wards) {
      this.drawWards(frame);
    }
    if (this.overlays.camps) {
      this.drawCamps(frame, now);
    }
    if (this.overlays.destinations) {
      this.drawDestinations(this.shownChampions(frame));
    }
    this.drawSelectedReach(frame);
    this.drawAreas(frame, now);
    if (this.overlays.targets) {
      this.drawTargets(frame);
    }
    frame.structures.forEach((s) => this.drawStructure(s));
    this.shown(frame.minions).forEach((m) => this.drawMinion(m));
    this.shown(frame.monsters).forEach((m) => this.drawMonster(m));
    this.drawSightings(frame, now);
    this.shownChampions(frame).forEach((c) => this.drawChampion(c, now));
    this.drawProjectiles(frame);
    this.drawSelection(frame);
  }

  private followSelected(frame: Frame): void {
    const selection = this.playback.getStatus().selection;
    if (!this.following || selection?.kind !== 'champion') {
      return;
    }
    const champion = frame.champions.find((c) => c.team === selection.team && c.slot === selection.id);
    if (champion !== undefined) {
      const at = this.drawn.get(unitKey(champion.unit))!;
      this.camera = clampCamera({ ...this.camera, x: at.x, y: at.y }, this.half(), this.viewport);
    }
  }

  private drawSquare(picture: HTMLCanvasElement, half: number, smooth: boolean): void {
    const topLeft = this.at({ x: -half, y: half });
    const side = 2 * half * this.camera.scale;
    this.ctx.imageSmoothingEnabled = smooth;
    this.ctx.imageSmoothingQuality = 'high';
    this.ctx.drawImage(picture, topLeft.x, topLeft.y, side, side);
  }

  private drawGround(map: RiftMap): void {
    if (this.ground?.map !== map) {
      const p = this.palette;
      const pixels = groundPixels(map, { open: rgb(p.open), wall: rgb(p.wall), rim: rgb(p.rim), river: rgb(p.river), brush: rgb(p.brush) });
      this.ground = { map, picture: offscreen(map.side * CELL_PIXELS, pixels) };
    }
    this.drawSquare(this.ground.picture, halfSide(map), true);
  }

  private drawFog(): void {
    const team = this.overlays.fog;
    if (team === null) {
      return;
    }
    const sight = this.playback.sight(team);
    if (this.fog?.cells !== sight.cells) {
      const [r, g, b] = rgb(this.palette.fog);
      const pixels = new Uint8ClampedArray(sight.side * sight.side * 4);
      for (let row = 0; row < sight.side; row += 1) {
        for (let col = 0; col < sight.side; col += 1) {
          const at = ((sight.side - 1 - row) * sight.side + col) * 4;
          pixels[at] = r;
          pixels[at + 1] = g;
          pixels[at + 2] = b;
          pixels[at + 3] = sight.cells[row * sight.side + col] === 1 ? 0 : 130;
        }
      }
      this.fog = { cells: sight.cells, picture: offscreen(sight.side, pixels) };
    }
    // A cell of the grid is two of the map's cells wide.
    this.drawSquare(this.fog.picture, sight.side * this.playback.replay!.map.cell, true);
  }

  private line(points: readonly Point[], colour: string, width: number, dash: number[] = [], alpha = 1): void {
    const ctx = this.ctx;
    ctx.strokeStyle = colour;
    ctx.lineWidth = width;
    ctx.globalAlpha = alpha;
    ctx.setLineDash(dash);
    ctx.beginPath();
    points.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;
  }

  /** A circle on the ground, its radius in world units. */
  private ring(centre: Point, radius: number, colour: string, dash: number[], fillAlpha = 0, strokeAlpha = 0.8): void {
    const ctx = this.ctx;
    const at = this.at(centre);
    ctx.beginPath();
    ctx.arc(at.x, at.y, radius * this.camera.scale, 0, TAU);
    if (fillAlpha > 0) {
      ctx.globalAlpha = fillAlpha;
      ctx.fillStyle = colour;
      ctx.fill();
    }
    ctx.globalAlpha = strokeAlpha;
    ctx.strokeStyle = colour;
    ctx.lineWidth = 1;
    ctx.setLineDash(dash);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;
  }

  private text(content: string, x: number, y: number, size: number, colour: string, weight = 400, halo = false): void {
    const ctx = this.ctx;
    ctx.font = `${weight} ${size}px ${LABEL_FONT}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    if (halo) {
      ctx.strokeStyle = this.palette.outline;
      ctx.lineWidth = 3;
      ctx.lineJoin = 'round';
      ctx.strokeText(content, x, y);
    }
    ctx.fillStyle = colour;
    ctx.fillText(content, x, y);
  }

  private drawLanePaths(map: RiftMap): void {
    for (const team of [0, 1] as const) {
      for (const path of map.paths[team]) {
        // The two teams walk the same way in opposite directions, so each line is moved a little to its own side.
        this.line(path.map((p) => this.at({ x: p.x + (team === 0 ? -30 : 30), y: p.y + (team === 0 ? 30 : -30) })), this.palette.team[team], 1.5, [6, 4], 0.8);
      }
    }
  }

  private drawTowerRanges(frame: Frame): void {
    const range = this.rule('tower.attack_range');
    for (const s of frame.structures) {
      if (s.alive && s.kind !== 'inhibitor' && s.kind !== 'nexus') {
        this.ring(s, range + s.radius, this.palette.team[s.team], [], 0.05, 0.6);
      }
    }
  }

  private drawWards(frame: Frame): void {
    for (const w of frame.wards) {
      // Nobody sees an enemy ward.
      if (this.overlays.fog !== null && this.overlays.fog !== w.team) {
        continue;
      }
      const colour = this.palette.team[w.team];
      this.ring(w, w.radius, colour, [3, 4], 0.04, 0.55);
      const at = this.at(w);
      this.diamond(at, 4.5, colour);
    }
  }

  private diamond(at: Point, r: number, colour: string): void {
    const ctx = this.ctx;
    ctx.beginPath();
    ctx.moveTo(at.x, at.y - r);
    ctx.lineTo(at.x + r, at.y);
    ctx.lineTo(at.x, at.y + r);
    ctx.lineTo(at.x - r, at.y);
    ctx.closePath();
    this.fillWithOutline(colour);
  }

  private fillWithOutline(colour: string, outline = this.palette.outline): void {
    this.ctx.fillStyle = colour;
    this.ctx.fill();
    this.ctx.strokeStyle = outline;
    this.ctx.lineWidth = 1.25;
    this.ctx.stroke();
  }

  /** The time until a camp returns: the truth, or what the team whose sight is shown believes. */
  private drawCamps(frame: Frame, now: number): void {
    const fog = this.overlays.fog;
    const second = this.playback.engine.ticksPerSecond * this.playback.engine.subticksPerTick;
    for (const camp of frame.camps) {
      const alive = fog === null ? camp.living > 0 : camp.believedAlive[fog];
      const spawnsAt = fog === null ? camp.spawnsAt : camp.knownSpawnAt[fog];
      const at = this.at(camp);
      const name = camp.kind === 'pit' ? frame.game.pitStage : CAMP_LABELS[camp.kind];
      if (alive) {
        // Monsters that are shown stand there themselves.
        if (!frame.monsters.some((m) => m.camp === camp.camp && this.isSeen(m))) {
          this.text(this.camera.scale >= CLOSE_SCALE ? `${name}, thought to be there` : '?', at.x, at.y, 11, this.palette.monster, 600, true);
        }
        continue;
      }
      const wait = spawnsAt > now ? clock(Math.ceil((spawnsAt - now) / second), 1) : fog === null ? null : '?';
      if (wait !== null) {
        this.text(wait, at.x, at.y, 11, this.palette.text, 600, true);
        if (this.camera.scale >= CLOSE_SCALE) {
          this.text(name, at.x, at.y + 13, 10, this.palette.quiet, 400, true);
        }
      }
    }
  }

  private drawDestinations(champions: readonly Champion[]): void {
    for (const c of champions) {
      if (c.destination === null) {
        continue;
      }
      const colour = this.palette.team[c.team];
      const way = [this.placeOf(c), ...(c.corner === null ? [] : [this.at(c.corner)]), this.at(c.destination)];
      this.line(way, colour, 1.25, [2, 4], 0.9);
      this.ctx.beginPath();
      const end = way[way.length - 1];
      this.ctx.arc(end.x, end.y, 3, 0, TAU);
      this.ctx.strokeStyle = colour;
      this.ctx.stroke();
    }
  }

  /** The selected unit always shows how far it reaches. */
  private drawSelectedReach(frame: Frame): void {
    const selected = this.playback.getStatus().selection;
    if (selected === null) {
      return;
    }
    if (selected.kind === 'champion') {
      const c = this.shownChampions(frame).find((x) => x.team === selected.team && x.slot === selected.id);
      if (c !== undefined) {
        const at = this.drawn.get(unitKey(c.unit))!;
        this.ring(at, c.attackRange + this.rule('champion.radius'), this.palette.team[c.team], [], 0.04, 0.6);
        this.drawDestinations([c]);
      }
    } else if (selected.kind === 'structure') {
      const s = frame.structures.find((x) => x.team === selected.team && x.slot === selected.id);
      if (s !== undefined && s.alive && s.kind !== 'inhibitor' && s.kind !== 'nexus') {
        this.ring(s, this.rule('tower.attack_range') + s.radius, this.palette.team[s.team], [], 0.05, 0.7);
      }
    }
  }

  private drawAreas(frame: Frame, now: number): void {
    const delay = (this.rule('orb.delay_ms') / 1000) * this.playback.engine.ticksPerSecond * this.playback.engine.subticksPerTick;
    for (const area of frame.areas) {
      if (this.isHidden(area, area.team)) {
        continue;
      }
      this.ring(area, area.radius, this.palette.team[area.team], [], 0.18, 0.9);
      // The inner disc reaches the rim when the Orb lands.
      const part = Math.max(0, Math.min(1, 1 - (area.landsAt - now) / delay));
      this.ring(area, area.radius * part, this.palette.team[area.team], [], 0.25, 0);
    }
  }

  /** Whether a shot or a marked area of the other team lies in the fog of the team whose sight is shown. */
  private isHidden(p: Point, owner: Team): boolean {
    const fog = this.overlays.fog;
    if (fog === null || fog === owner) {
      return false;
    }
    const sight = this.playback.sight(fog);
    const cell = 2 * this.playback.replay!.map.cell;
    const middle = (sight.side - 1) / 2;
    return sight.cells[(Math.round(p.y / cell) + middle) * sight.side + Math.round(p.x / cell) + middle] !== 1;
  }

  private drawTargets(frame: Frame): void {
    const visible = new Set<string>();
    for (const units of [this.shownChampions(frame), this.shown(frame.monsters), frame.structures, this.shown(frame.minions)]) {
      units.forEach((u) => visible.add(unitKey(u.unit)));
    }
    const draw = (u: Unit, colour: string, width: number, alpha: number) => {
      if (u.target === null || !visible.has(unitKey(u.target))) {
        return;
      }
      const to = this.drawn.get(unitKey(u.target));
      if (to !== undefined) {
        this.line([this.placeOf(u), this.at(to)], colour, width, [], alpha);
      }
    };
    const close = this.camera.scale >= CLOSE_SCALE;
    if (close) {
      this.shown(frame.minions).forEach((m) => draw(m, this.palette.team[m.team], 1, 0.4));
    }
    this.shown(frame.monsters).forEach((m) => draw(m, this.palette.monster, 1.25, 0.8));
    frame.structures.forEach((s) => draw(s, this.palette.team[s.team], 2, 0.9));
    this.shownChampions(frame).forEach((c) => draw(c, this.palette.team[c.team], 1.75, 0.9));
  }

  /** A health bar centred on x with its lower edge at y. `notches` are shares of its length. */
  private bar(x: number, y: number, width: number, height: number, part: number, colour: string, notches: readonly number[] = []): void {
    const ctx = this.ctx;
    const [left, top] = [Math.round(x - width / 2), Math.round(y - height)];
    ctx.fillStyle = this.palette.barBack;
    ctx.fillRect(left - 1, top - 1, width + 2, height + 2);
    ctx.fillStyle = colour;
    // What is alive always shows at least a pixel.
    ctx.fillRect(left, top, Math.max(1, width * Math.min(1, part)), height);
    ctx.fillStyle = this.palette.barBack;
    for (const share of notches) {
      ctx.fillRect(left + width * share - 0.5, top, 1, height);
    }
  }

  private drawStructure(s: Structure): void {
    const ctx = this.ctx;
    const at = this.at(s);
    const r = this.structurePixels(s);
    const colour = this.palette.team[s.team];
    if (!s.alive) {
      const d = r * 0.6;
      this.line([{ x: at.x - d, y: at.y - d }, { x: at.x + d, y: at.y + d }], colour, 2, [], 0.6);
      this.line([{ x: at.x - d, y: at.y + d }, { x: at.x + d, y: at.y - d }], colour, 2, [], 0.6);
      return;
    }
    if (s.kind === 'inhibitor') {
      this.diamond(at, r * 1.1, colour);
    } else if (s.kind === 'nexus') {
      ctx.beginPath();
      for (let i = 0; i < 6; i += 1) {
        ctx.lineTo(at.x + r * Math.cos((i * TAU) / 6), at.y + r * Math.sin((i * TAU) / 6));
      }
      ctx.closePath();
      this.fillWithOutline(colour);
    } else {
      // A tower: a square with a dark middle, so that no minion looks like one.
      ctx.beginPath();
      ctx.rect(at.x - r * 0.9, at.y - r * 0.9, r * 1.8, r * 1.8);
      this.fillWithOutline(colour);
      ctx.beginPath();
      ctx.rect(at.x - r * 0.38, at.y - r * 0.38, r * 0.76, r * 0.76);
      ctx.fillStyle = this.palette.outline;
      ctx.fill();
    }
    // Notches where the plates of a lane tower break. The fifth breaks with the tower.
    const plates = s.lane !== null && s.kind !== 'inhibitor' ? [1, 2, 3, 4].map((n) => 1 - this.rule(`structures.plate_${n}_missing`) / SHARE_SCALE) : [];
    this.bar(at.x, at.y - r - 4, Math.max(r * 2.4, 22), 3.5, s.hp / s.maxHp, colour, plates);
  }

  private drawMinion(m: Minion): void {
    const ctx = this.ctx;
    const at = this.placeOf(m);
    const r = this.minionPixels(m);
    const colour = this.palette.team[m.team];
    ctx.beginPath();
    if (m.kind === 'melee') {
      ctx.arc(at.x, at.y, r, 0, TAU);
    } else if (m.kind === 'caster') {
      ctx.moveTo(at.x, at.y - r * 1.15);
      ctx.lineTo(at.x + r * 1.05, at.y + r * 0.8);
      ctx.lineTo(at.x - r * 1.05, at.y + r * 0.8);
      ctx.closePath();
    } else if (m.kind === 'siege') {
      ctx.rect(at.x - r * 0.95, at.y - r * 0.95, r * 1.9, r * 1.9);
    } else {
      const corners = m.kind === 'super' ? 5 : 8;
      for (let i = 0; i < corners; i += 1) {
        ctx.lineTo(at.x + r * Math.sin((i * TAU) / corners), at.y - r * Math.cos((i * TAU) / corners));
      }
      ctx.closePath();
    }
    this.fillWithOutline(colour, m.strengthened ? this.palette.monster : this.palette.outline);
    if (m.kind === 'herald') {
      this.text('He', at.x, at.y, Math.max(8, r), this.palette.outline, 700);
    }
    if (m.hp < m.maxHp || this.camera.scale >= CLOSE_SCALE) {
      this.bar(at.x, at.y - r - 2, Math.max(r * 2.2, 9), this.camera.scale >= CLOSE_SCALE ? 2.5 : 1.5, m.hp / m.maxHp, colour);
    }
  }

  private drawMonster(m: Monster): void {
    const ctx = this.ctx;
    const at = this.placeOf(m);
    const r = this.monsterPixels(m);
    ctx.beginPath();
    ctx.arc(at.x, at.y, r, 0, TAU);
    this.fillWithOutline(this.palette.monster);
    const letter = MONSTER_LETTERS[m.kind];
    if (letter !== undefined && r >= 5) {
      this.text(letter, at.x, at.y + 0.5, Math.max(8, Math.min(r, 16)), this.palette.outline, 700);
    }
    if (m.hp < m.maxHp || (this.camera.scale >= CLOSE_SCALE && m.large) || isEpic(m)) {
      this.bar(at.x, at.y - r - 3, Math.max(r * 2.2, isEpic(m) ? 28 : m.large ? 18 : 10), isEpic(m) ? 4 : 3, m.hp / m.maxHp, this.palette.monster);
    }
  }

  private drawChampion(c: Champion, now: number): void {
    const ctx = this.ctx;
    const at = this.placeOf(c);
    const r = this.championPixels();
    const colour = this.palette.team[c.team];
    ctx.beginPath();
    ctx.arc(at.x, at.y, r, 0, TAU);
    ctx.fillStyle = colour;
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = this.palette.outline;
    ctx.stroke();
    this.text(ROLE_LETTERS[c.role], at.x, at.y + 0.5, Math.min(r * 1.25, 26), '#ffffff', 700);
    // Buffs and a recall as rings outside the body.
    const rings: string[] = [];
    if (c.recallEndsAt > 0) rings.push('#4cc3ff');
    if (c.baronUntil > now) rings.push('#a45cff');
    if (c.elderUntil > now) rings.push('#e8e8e8');
    if (c.blueUntil > now) rings.push('#3a6bff');
    if (c.redUntil > now) rings.push('#e2352f');
    rings.forEach((ring, i) => {
      ctx.beginPath();
      ctx.arc(at.x, at.y, r + 2.5 + i * 2, 0, TAU);
      ctx.strokeStyle = ring;
      ctx.lineWidth = 1.75;
      ctx.stroke();
    });
    const top = at.y - r - 5 - rings.length * 2;
    const width = Math.max(r * 2.4, 30);
    this.bar(at.x + 6, top, width, 5, c.hp / c.maxHp, colour);
    if (c.maxMana > 0) {
      this.bar(at.x + 6, top + 3, width, 1.5, c.mana / c.maxMana, '#6fb7e8');
    }
    // The level stands at the left end of the bar.
    ctx.fillStyle = this.palette.barBack;
    ctx.fillRect(at.x + 6 - width / 2 - 14, top - 8, 13, 12);
    this.text(String(c.level), at.x + 6 - width / 2 - 7.5, top - 1.5, 10, '#ffffff', 700);
  }

  private drawSightings(frame: Frame, now: number): void {
    const fog = this.overlays.fog;
    if (fog === null) {
      return;
    }
    const second = this.playback.engine.ticksPerSecond * this.playback.engine.subticksPerTick;
    for (const s of frame.sightings) {
      const enemy = frame.champions.find((c) => c.team !== fog && c.slot === s.champion)!;
      if (s.team !== fog || !enemy.alive || this.isSeen(enemy)) {
        continue;
      }
      const at = this.at(s);
      const r = this.championPixels();
      const colour = this.palette.team[enemy.team];
      this.ctx.beginPath();
      this.ctx.arc(at.x, at.y, r, 0, TAU);
      this.ctx.globalAlpha = 0.25;
      this.ctx.fillStyle = colour;
      this.ctx.fill();
      this.ctx.globalAlpha = 1;
      this.ctx.setLineDash([3, 3]);
      this.ctx.strokeStyle = colour;
      this.ctx.lineWidth = 1.5;
      this.ctx.stroke();
      this.ctx.setLineDash([]);
      this.text(ROLE_LETTERS[enemy.role], at.x, at.y + 0.5, Math.min(r * 1.25, 26), colour, 700, true);
      this.text(`${Math.round((now - s.at) / second)} s ago`, at.x, at.y + r + 8, 10, this.palette.text, 400, true);
    }
  }

  private drawProjectiles(frame: Frame): void {
    for (const p of frame.projectiles) {
      if (this.isHidden(p, p.team)) {
        continue;
      }
      const at = this.at(p);
      this.ctx.beginPath();
      this.ctx.arc(at.x, at.y, p.source === 'tower' ? 4 : p.source === 'champion' ? 3 : 1.75, 0, TAU);
      this.fillWithOutline(this.palette.team[p.team]);
    }
  }

  private drawSelection(frame: Frame): void {
    const selection = this.playback.getStatus().selection;
    const hovered = this.hover !== null && this.press === null ? this.pick(this.hover.x, this.hover.y) : null;
    this.canvas.style.cursor = this.press?.dragged ? 'grabbing' : hovered !== null ? 'pointer' : 'grab';
    const mark = (id: UnitId, alpha: number) => {
      const key = unitKey(id);
      const units: Array<{ u: Unit; r: number }> = [
        ...this.shownChampions(frame).map((u) => ({ u, r: this.championPixels() })),
        ...this.shown(frame.monsters).map((u) => ({ u, r: this.monsterPixels(u) })),
        ...frame.structures.map((u) => ({ u, r: this.structurePixels(u) * 1.25 })),
        ...this.shown(frame.minions).map((u) => ({ u, r: this.minionPixels(u) })),
      ];
      const found = units.find(({ u }) => unitKey(u.unit) === key);
      if (found !== undefined) {
        const at = this.placeOf(found.u);
        this.ctx.beginPath();
        this.ctx.arc(at.x, at.y, found.r + 5, 0, TAU);
        this.ctx.globalAlpha = alpha;
        this.ctx.strokeStyle = this.palette.text;
        this.ctx.lineWidth = 2;
        this.ctx.stroke();
        this.ctx.globalAlpha = 1;
      }
    };
    if (hovered !== null) {
      mark(hovered.unit, 0.5);
    }
    if (selection !== null) {
      mark(selection, 1);
    }
  }
}
