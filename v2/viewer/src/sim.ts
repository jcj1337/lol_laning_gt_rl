// The simulation loop: one engine session, advanced with a fixed timestep and an accumulator.
// Nothing here touches the page, so the tests drive it under Node with the real engine.
import { Engine, type Minion, type MinionKind, type PlaybackStatus, type Team } from './engine';
import { blend, positionsOf, type Positions } from './interpolate';

export const SPEEDS = [0.1, 0.25, 0.5, 1, 2, 4, 8, 16] as const;
const DEFAULT_SPEED_INDEX = 3;

// A tab that was in the background reports one very long frame. Without a cap the loop would try to catch up.
const MAX_FRAME_MS = 250;

export interface Lane {
  halfWidth: number;
  spawnX: number;
  outerTowerX: number;
  innerTowerX: number;
  fountainX: number;
  /** The radius of each minion kind, by kind code. */
  radius: readonly [number, number, number];
}

export interface Placement {
  team: Team;
  kind: MinionKind;
  x: number;
  y: number;
}

export interface Status {
  mode: 'live' | 'playback';
  tick: number;
  wavesStarted: number;
  /** Living minions per team, including minions queued for the next tick. */
  minions: readonly [number, number];
  failure: number;
  playback: PlaybackStatus;
  replayTicks: number;
  replayName: string;
  digest: string;
  rulesetHash: string;
  running: boolean;
  /** True when no further tick can run: the game failed, or a playback finished or diverged. */
  ended: boolean;
  speed: number;
  /** The last thing the engine refused, as its own message. */
  notice: string | null;
}

function rule(rules: Map<string, number>, key: string): number {
  const value = rules.get(key);
  if (value === undefined) {
    throw new Error(`the engine's ruleset has no value "${key}"`);
  }
  return value;
}

export function laneFromRules(rules: Map<string, number>): Lane {
  return {
    halfWidth: rule(rules, 'lane.half_width'),
    spawnX: rule(rules, 'lane.minion_spawn_x'),
    outerTowerX: rule(rules, 'lane.outer_tower_x'),
    innerTowerX: rule(rules, 'lane.inner_tower_x'),
    fountainX: rule(rules, 'lane.fountain_x'),
    radius: [rule(rules, 'minion.melee_radius'), rule(rules, 'minion.caster_radius'), rule(rules, 'minion.siege_radius')],
  };
}

export function insideLane(lane: Lane, x: number, y: number): boolean {
  return Math.abs(x) <= lane.spawnX && Math.abs(y) <= lane.halfWidth;
}

export class Simulation {
  rules: Map<string, number> = new Map();
  lane: Lane;

  private readonly tickMs: number;
  private running = true;
  private speedIndex = DEFAULT_SPEED_INDEX;
  private accumulatorMs = 0;
  private previous: Positions | null = null;
  private current: Minion[] = [];
  private queued: Placement[] = [];
  private replay: { bytes: Uint8Array; name: string } | null = null;
  private notice: string | null = null;
  private status: Status;
  private readonly listeners = new Set<() => void>();

  constructor(
    readonly engine: Engine,
    private readonly rulesetText: string,
  ) {
    this.tickMs = 1000 / engine.ticksPerSecond;
    engine.start(rulesetText);
    this.lane = this.readSession();
    this.status = this.makeStatus();
  }

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  getStatus = (): Status => this.status;

  /** Called once per display frame with the real time since the previous one. */
  advance(realMs: number): void {
    if (!this.running) {
      return;
    }
    this.accumulatorMs += Math.min(realMs, MAX_FRAME_MS) * SPEEDS[this.speedIndex];
    const due = Math.floor(this.accumulatorMs / this.tickMs);
    if (due > 0) {
      this.accumulatorMs -= due * this.tickMs;
      this.run(due);
    }
  }

  /** What to draw now: while running, each minion on its way from the previous tick to the current one. */
  frame(): { minions: Minion[]; queued: readonly Placement[] } {
    const alpha = this.running ? this.accumulatorMs / this.tickMs : 1;
    return { minions: blend(this.previous, this.current, alpha), queued: this.queued };
  }

  setRunning(running: boolean): void {
    if (running && this.status.ended) {
      return;
    }
    this.running = running;
    this.settle();
    this.publish();
  }

  toggleRunning(): void {
    this.setRunning(!this.running);
  }

  /** Runs exactly one tick. Only while paused, so that a step is never mixed into a running game. */
  stepOnce(): void {
    if (this.running || this.status.ended) {
      return;
    }
    this.run(1);
    this.settle();
  }

  /** Runs `ticks` ticks at once and leaves the true state of the last one on screen. */
  runTicks(ticks: number): void {
    if (ticks > 0) {
      this.run(ticks);
      this.settle();
    }
  }

  changeSpeed(steps: number): void {
    this.speedIndex = Math.max(0, Math.min(SPEEDS.length - 1, this.speedIndex + steps));
    this.publish();
  }

  /** Back to tick 0 of the same session: a new live game, or the same replay from its start. */
  restart(): void {
    const keepPaused = !this.running && !this.status.ended;
    if (this.replay !== null) {
      this.engine.openReplay(this.replay.bytes);
    } else {
      this.engine.start(this.rulesetText);
    }
    this.begin(!keepPaused);
  }

  newGame(): void {
    this.replay = null;
    this.engine.start(this.rulesetText);
    this.begin(true);
  }

  /** Starts the playback of a replay file. A file the engine refuses leaves the current session untouched. */
  openReplay(bytes: Uint8Array, name: string): void {
    try {
      this.engine.openReplay(bytes);
    } catch (error) {
      this.report(`${name} is not a replay this engine can play: ${(error as Error).message}`);
      return;
    }
    this.replay = { bytes, name };
    this.begin(true);
  }

  saveReplay(): Uint8Array {
    return this.engine.saveReplay();
  }

  /** Queues a minion for the next tick. Returns the reason when it cannot be placed. */
  placeBlocked(team: Team): string | null {
    if (this.status.mode === 'playback') {
      return 'A playback cannot be changed';
    }
    if (this.status.failure !== 0) {
      return 'The game has stopped';
    }
    if (this.status.minions[team] >= this.engine.minionsPerTeam) {
      return `Team ${team} is full (${this.engine.minionsPerTeam} minions)`;
    }
    return null;
  }

  place(placement: Placement): void {
    const blocked = this.placeBlocked(placement.team);
    if (blocked !== null) {
      this.report(blocked);
      return;
    }
    try {
      this.engine.placeMinion(placement.team, placement.kind, placement.x, placement.y);
    } catch (error) {
      this.report((error as Error).message);
      return;
    }
    this.queued = [...this.queued, placement];
    this.notice = null;
    this.publish();
  }

  private begin(running: boolean): void {
    this.lane = this.readSession();
    this.running = running;
    this.notice = null;
    this.settle();
    this.publish();
  }

  private readSession(): Lane {
    this.rules = this.engine.rules();
    this.queued = [];
    this.current = this.engine.minions();
    return laneFromRules(this.rules);
  }

  private run(ticks: number): void {
    // The engine applies queued minions in the first tick it runs, and drops them if that tick fails.
    this.queued = [];
    let done = ticks > 1 ? this.engine.step(ticks - 1) : 0;
    let before: Positions | null = null;
    if (done === ticks - 1) {
      before = positionsOf(this.engine.minions());
      done += this.engine.step(1);
    }
    this.previous = done === ticks ? before : null;
    this.current = this.engine.minions();
    this.publish();
    if (this.status.ended) {
      this.running = false;
      this.settle();
      this.publish();
    }
  }

  /** Drops the interpolation state, so the next frame shows the current tick exactly. */
  private settle(): void {
    this.previous = null;
    this.accumulatorMs = 0;
  }

  private report(notice: string): void {
    this.notice = notice;
    this.publish();
  }

  private makeStatus(): Status {
    const engine = this.engine;
    const counts: [number, number] = [0, 0];
    for (const m of this.current) {
      counts[m.team] += 1;
    }
    for (const q of this.queued) {
      counts[q.team] += 1;
    }
    const mode = engine.mode() === 'playback' ? 'playback' : 'live';
    const failure = engine.failure();
    const playback = engine.playbackStatus();
    return {
      mode,
      tick: engine.tick(),
      wavesStarted: engine.wavesStarted(),
      minions: counts,
      failure,
      playback,
      replayTicks: engine.replayTicks(),
      replayName: this.replay?.name ?? '',
      digest: engine.digestHex(),
      rulesetHash: engine.rulesetHashHex(),
      running: this.running,
      ended: failure !== 0 || (mode === 'playback' && playback !== 'playing'),
      speed: SPEEDS[this.speedIndex],
      notice: this.notice,
    };
  }

  private publish(): void {
    this.status = this.makeStatus();
    for (const listener of this.listeners) {
      listener();
    }
  }
}
