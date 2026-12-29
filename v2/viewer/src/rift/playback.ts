// The playback loop: one open replay, advanced with a fixed timestep and an accumulator, as ../sim.ts does
// for the lane. Nothing here touches the page, so the tests drive it under Node with the real engine.
import { type Item } from '../engine';
import { riftItemsOf } from './items';
import {
  RiftEngine,
  unitKey,
  type Frame,
  type PlaybackStatus,
  type Point,
  type RiftEvent,
  type RiftMap,
  type Sight,
  type Team,
  type Unit,
  type UnitId,
} from './engine';

export const SPEEDS = [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64] as const;
const DEFAULT_SPEED_INDEX = 2;
// A tab that was in the background reports one very long frame. Without a cap the loop would try to catch up.
const MAX_FRAME_MS = 250;
// How long one display frame may spend on going to another tick, and on the scan that finds the events.
const SEEK_BUDGET_MS = 14;
const SCAN_BUDGET_MS = { running: 6, paused: 12 };
const CHUNK_TICKS = 40;
// The page's text is brought up to date this often while the game runs. The map is drawn every frame.
const PUBLISH_EVERY_MS = 120;
// Further than any unit walks in a tick. What moved more was put there, by a recall or a respawn.
const LONGEST_WALK = 60;

export interface Status {
  /** Null until a replay is open. */
  name: string | null;
  tick: number;
  length: number;
  running: boolean;
  speed: number;
  /** The tick the page is on its way to, or null. */
  seeking: number | null;
  playback: PlaybackStatus;
  /** How far the events are known, and what the scan says of the whole replay. */
  scanned: number;
  scan: PlaybackStatus;
  /** The first tick at which the game was found to differ from the recorded one, or null. */
  mismatch: number | null;
  frame: Frame | null;
  events: readonly RiftEvent[];
  selection: UnitId | null;
  /** The selected unit's record, or null when it is gone. */
  selected: Unit | null;
  notice: string | null;
}

export interface OpenReplay {
  name: string;
  map: RiftMap;
  items: readonly Item[];
}

function everyUnit(frame: Frame): Unit[] {
  return [...frame.champions, ...frame.structures, ...frame.monsters, ...frame.minions];
}

export function findUnit(frame: Frame, id: UnitId): Unit | null {
  const key = unitKey(id);
  return everyUnit(frame).find((u) => unitKey(u.unit) === key) ?? null;
}

export class Playback {
  replay: OpenReplay | null = null;
  frame: Frame | null = null;

  private readonly tickMs: number;
  private running = false;
  private speedIndex = DEFAULT_SPEED_INDEX;
  private accumulatorMs = 0;
  private previous: Map<string, Point> | null = null;
  private target: number | null = null;
  private scanned = 0;
  private events: readonly RiftEvent[] = [];
  private selection: UnitId | null = null;
  private notice: string | null = null;
  private sightMemory: { tick: number; team: Team; sight: Sight } | null = null;
  private publishedMs = 0;
  private status: Status;
  private readonly listeners = new Set<() => void>();

  constructor(
    readonly engine: RiftEngine,
    private readonly now: () => number = () => performance.now(),
  ) {
    this.tickMs = 1000 / engine.ticksPerSecond;
    this.status = this.makeStatus();
  }

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  getStatus = (): Status => this.status;

  /** Opens a replay file and starts to play it. A file that is refused leaves everything as it was, with a notice. */
  open(bytes: Uint8Array, name: string): boolean {
    try {
      this.engine.openReplay(bytes);
    } catch (error) {
      this.notify(`${name} could not be opened: ${(error as Error).message}`);
      return false;
    }
    const map = this.engine.map();
    this.replay = { name, map, items: riftItemsOf(map.rules) };
    this.notice = null;
    this.selection = null;
    this.events = [];
    this.scanned = 0;
    this.target = null;
    this.running = true;
    this.arrive();
    return true;
  }

  /** Called once per display frame with the real time since the previous one. */
  advance(realMs: number): void {
    if (this.replay === null) {
      return;
    }
    if (this.target !== null) {
      this.goOn();
    } else if (this.running) {
      this.accumulatorMs += Math.min(realMs, MAX_FRAME_MS) * SPEEDS[this.speedIndex];
      const due = Math.floor(this.accumulatorMs / this.tickMs);
      if (due > 0) {
        this.accumulatorMs -= due * this.tickMs;
        this.run(due);
      }
    }
    if (this.target === null) {
      this.scanOn(this.running ? SCAN_BUDGET_MS.running : SCAN_BUDGET_MS.paused);
    }
  }

  toggleRunning(): void {
    this.setRunning(!this.running);
  }

  setRunning(running: boolean): void {
    if (this.replay === null) {
      return;
    }
    // Playing on from the end starts again from the beginning.
    if (running && this.engine.playbackStatus() === 'finished') {
      this.seek(0);
    }
    this.running = running;
    this.accumulatorMs = 0;
    this.publish();
  }

  stepOnce(): void {
    if (this.replay !== null && this.target === null) {
      this.running = false;
      this.run(1);
      this.accumulatorMs = 0;
      this.publish();
    }
  }

  stepBack(): void {
    if (this.replay !== null) {
      this.running = false;
      this.seek(this.engine.tick() - 1);
    }
  }

  setSpeed(speed: number): void {
    const index = SPEEDS.findIndex((s) => s === speed);
    this.speedIndex = index === -1 ? this.speedIndex : index;
    this.publish();
  }

  changeSpeed(by: number): void {
    this.setSpeed(SPEEDS[Math.max(0, Math.min(SPEEDS.length - 1, this.speedIndex + by))]);
  }

  /** Goes to a tick. A far one that has not been scanned yet takes several frames, and playing waits for it. */
  seek(tick: number): void {
    if (this.replay === null) {
      return;
    }
    this.target = Math.max(0, Math.min(this.engine.replayTicks(), Math.round(tick)));
    this.goOn();
  }

  skipSeconds(seconds: number): void {
    this.seek((this.target ?? this.engine.tick()) + seconds * this.engine.ticksPerSecond);
  }

  select(unit: UnitId | null): void {
    this.selection = unit;
    this.publish();
  }

  /** Where a unit is drawn now: while running, on its way from the previous tick to the current one. */
  drawnAt(u: Unit): Point {
    const from = this.running && this.target === null ? this.previous?.get(unitKey(u.unit)) : undefined;
    if (from === undefined || Math.hypot(u.x - from.x, u.y - from.y) > LONGEST_WALK) {
      return u;
    }
    const part = Math.min(this.accumulatorMs / this.tickMs, 1);
    return { x: from.x + (u.x - from.x) * part, y: from.y + (u.y - from.y) * part };
  }

  /** What a team sees at the tick on show. Computed once per tick, or less often at high speed. */
  sight(team: Team): Sight {
    const tick = this.engine.tick();
    const memory = this.sightMemory;
    if (memory === null || memory.team !== team || tick < memory.tick || tick - memory.tick >= Math.max(1, SPEEDS[this.speedIndex]) * 4 || (!this.running && tick !== memory.tick)) {
      this.sightMemory = { tick, team, sight: this.engine.sight(team) };
    }
    return this.sightMemory!.sight;
  }

  /** Shows a message until the next replay is opened. */
  notify(message: string): void {
    this.notice = message;
    this.publish();
  }

  private goOn(): void {
    const target = this.target!;
    const until = this.now() + SEEK_BUDGET_MS;
    let reached: number;
    do {
      reached = this.engine.seek(target, CHUNK_TICKS);
    } while (reached !== target && this.engine.playbackStatus() === 'playing' && this.now() < until);
    if (reached === target || this.engine.playbackStatus() !== 'playing') {
      this.target = null;
      this.arrive();
    } else {
      this.publish();
    }
  }

  /** The page stands at a tick it did not reach by playing. */
  private arrive(): void {
    this.previous = null;
    this.accumulatorMs = 0;
    this.sightMemory = null;
    this.frame = this.engine.frame();
    this.publish();
  }

  private run(ticks: number): void {
    // The last tick is played alone, so that the one before it is known and units can be drawn between the two.
    this.engine.step(ticks - 1);
    const before = ticks === 1 ? this.frame! : this.engine.frame();
    this.previous = new Map(everyUnit(before).map((u) => [unitKey(u.unit), { x: u.x, y: u.y }]));
    this.engine.step(1);
    this.frame = this.engine.frame();
    if (this.engine.playbackStatus() !== 'playing') {
      this.running = false;
    }
    if (!this.running || this.now() - this.publishedMs >= PUBLISH_EVERY_MS) {
      this.publish();
    }
  }

  private scanOn(budgetMs: number): void {
    if (this.engine.scanStatus() !== 'playing') {
      return;
    }
    const until = this.now() + budgetMs;
    do {
      this.scanned = this.engine.scan(CHUNK_TICKS);
    } while (this.engine.scanStatus() === 'playing' && this.now() < until);
    const done = this.engine.scanStatus() !== 'playing';
    if (done || this.now() - this.publishedMs >= PUBLISH_EVERY_MS) {
      this.events = this.engine.events();
      this.publish();
    }
  }

  private publish(): void {
    this.publishedMs = this.now();
    this.status = this.makeStatus();
    for (const listener of this.listeners) {
      listener();
    }
  }

  private makeStatus(): Status {
    const open = this.replay !== null;
    return {
      name: this.replay?.name ?? null,
      tick: open ? this.engine.tick() : 0,
      length: open ? this.engine.replayTicks() : 0,
      running: this.running,
      speed: SPEEDS[this.speedIndex],
      seeking: this.target,
      playback: open ? this.engine.playbackStatus() : 'playing',
      scanned: this.scanned,
      scan: open ? this.engine.scanStatus() : 'playing',
      mismatch: open ? this.engine.mismatchTick() : null,
      frame: this.frame,
      events: this.events,
      selection: this.selection,
      selected: this.selection !== null && this.frame !== null ? findUnit(this.frame, this.selection) : null,
      notice: this.notice,
    };
  }
}
