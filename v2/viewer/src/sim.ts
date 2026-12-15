// The simulation loop: one engine session, advanced with a fixed timestep and an accumulator.
// Nothing here touches the page, so the tests drive it under Node with the real engine.
//
// A live session is a ruleset plus two lists of commands: the scenario's script and what the hand tools did.
// Both are sent to the engine at their ticks, so any moment of the session can be rebuilt from tick 0.
import {
  Engine,
  KIND_NAMES,
  type Frame,
  type Minion,
  type MinionKind,
  type PlaybackStatus,
  type Projectile,
  type TargetRef,
  type Team,
  type Tower,
  type TowerSlot,
} from './engine';
import { fightPosition, History, SAMPLE_TICKS, waveSample } from './history';
import { blend, positionsOf, type Positions } from './interpolate';
import { applyOverrides, describeCommand, type Scenario, type ScriptCommand } from './scenario';

export const SPEEDS = [0.1, 0.25, 0.5, 1, 2, 4, 8, 16] as const;
const DEFAULT_SPEED_INDEX = 3;

// A tab that was in the background reports one very long frame. Without a cap the loop would try to catch up.
const MAX_FRAME_MS = 250;

export interface KindRules {
  /** The radius attack ranges are measured to. */
  radius: number;
  /** The radius minions push apart on. */
  collisionRadius: number;
  attackRange: number;
  acquisitionRange: number;
  /** Sub-ticks. */
  windup: number;
  missilePerTick: number;
}

export interface Lane {
  halfWidth: number;
  spawnX: number;
  outerTowerX: number;
  innerTowerX: number;
  fountainX: number;
  /** By kind code. */
  kinds: readonly [KindRules, KindRules, KindRules];
  tower: { radius: number; attackRange: number; windup: number; missilePerTick: number; outerY: number; innerY: number };
  /** The largest acquisition range: two fronts closer than this are counted as a fight in the readouts. */
  fightingDistance: number;
}

export interface Placement {
  team: Team;
  kind: MinionKind;
  x: number;
  y: number;
}

export type EntityId =
  | { type: 'minion'; team: Team; serial: number }
  | { type: 'tower'; team: Team; slot: TowerSlot }
  | { type: 'projectile'; team: Team };

/** The pinned unit: its record as last seen, and what the current tick says about it. */
export interface Inspection {
  id: EntityId;
  minion: Minion | null;
  tower: Tower | null;
  projectile: Projectile | null;
  /** On the lane (for a tower: standing) at the current tick. */
  present: boolean;
  lastSeenTick: number | null;
  /** The first tick at which it was seen to be gone. It went after lastSeenTick and by this tick. */
  goneByTick: number | null;
  target: EntityId | null;
  /** From its edge to its target's edge, in units. */
  targetGap: number | null;
  attackRange: number | null;
  targetedBy: EntityId[];
}

export interface Refusal {
  tick: number;
  origin: 'script' | 'hand';
  what: string;
  message: string;
}

export interface Numbers {
  /** Living minions by [team][kind]. */
  kinds: readonly [readonly [number, number, number], readonly [number, number, number]];
  /** Total HP per team, in hundredths. */
  hp: readonly [number, number];
  /** NaN while a team has no minion. */
  front: readonly [number, number];
  /** NaN while the fronts are further apart than the fighting distance. */
  fight: number;
  /** Ticks until the next wave starts to spawn. */
  nextWaveTicks: number;
}

export type SessionKind = { kind: 'free' } | { kind: 'scenario'; id: string } | { kind: 'replay' };

export interface Status {
  mode: 'live' | 'playback';
  session: SessionKind;
  tick: number;
  wavesStarted: number;
  /** Living minions per team, including minions queued for the next tick. */
  minions: readonly [number, number];
  numbers: Numbers;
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
  /** Commands of the script or of the hand tools that the engine refused when they were sent again. */
  refused: readonly Refusal[];
  scriptCommands: number;
  handCommands: number;
  /** Hand actions that wait for the next tick. */
  pendingHand: number;
  inspection: Inspection | null;
}

export interface DrawFrame {
  tick: number;
  /** The game time being drawn, in sub-ticks: between the previous tick and the current one while running. */
  nowSubticks: number;
  minions: Minion[];
  towers: readonly Tower[];
  projectiles: readonly Projectile[];
  queued: readonly Placement[];
}

function rule(rules: Map<string, number>, key: string): number {
  const value = rules.get(key);
  if (value === undefined) {
    throw new Error(`the engine's ruleset has no value "${key}"`);
  }
  return value;
}

export function laneFromRules(rules: Map<string, number>, ticksPerSecond: number, subticksPerTick: number): Lane {
  const subticksPerMs = (ticksPerSecond * subticksPerTick) / 1000;
  const kind = (name: string): KindRules => ({
    radius: rule(rules, `${name}.radius`),
    collisionRadius: rule(rules, `${name}.collision_radius`),
    attackRange: rule(rules, `${name}.attack_range`),
    acquisitionRange: rule(rules, `${name}.acquisition_range`),
    windup: rule(rules, `${name}.attack_windup_ms`) * subticksPerMs,
    missilePerTick: rule(rules, `${name}.missile_speed`) / ticksPerSecond,
  });
  const kinds = [kind(KIND_NAMES[0]), kind(KIND_NAMES[1]), kind(KIND_NAMES[2])] as const;
  return {
    halfWidth: rule(rules, 'lane.half_width'),
    spawnX: rule(rules, 'lane.minion_spawn_x'),
    outerTowerX: rule(rules, 'lane.outer_tower_x'),
    innerTowerX: rule(rules, 'lane.inner_tower_x'),
    fountainX: rule(rules, 'lane.fountain_x'),
    kinds,
    tower: {
      radius: rule(rules, 'tower.radius'),
      attackRange: rule(rules, 'tower.attack_range'),
      windup: rule(rules, 'tower.attack_windup_ms') * subticksPerMs,
      missilePerTick: rule(rules, 'tower.missile_speed') / ticksPerSecond,
      outerY: rule(rules, 'lane.outer_tower_y'),
      innerY: rule(rules, 'lane.inner_tower_y'),
    },
    fightingDistance: Math.max(...kinds.map((k) => k.acquisitionRange)),
  };
}

export function insideLane(lane: Lane, x: number, y: number): boolean {
  return Math.abs(x) <= lane.spawnX && Math.abs(y) <= lane.halfWidth;
}

export function sameEntity(a: EntityId | null, b: EntityId | null): boolean {
  if (a === null || b === null || a.type !== b.type || a.team !== b.team) {
    return false;
  }
  if (a.type === 'minion') {
    return a.serial === (b as typeof a).serial;
  }
  if (a.type === 'tower') {
    return a.slot === (b as typeof a).slot;
  }
  return true;
}

function sameTarget(a: TargetRef, b: TargetRef): boolean {
  return (
    a.kind === b.kind &&
    (a.kind === 'minion' ? a.serial === (b as typeof a).serial : a.kind === 'tower' ? a.slot === (b as typeof a).slot : true)
  );
}

function enemyOf(team: Team): Team {
  return team === 0 ? 1 : 0;
}

type Source = { kind: 'free' } | { kind: 'scenario'; scenario: Scenario } | { kind: 'replay'; bytes: Uint8Array; name: string };

interface Seen {
  minion: Minion | null;
  tower: Tower | null;
  projectile: Projectile | null;
  lastSeenTick: number | null;
  goneByTick: number | null;
}

const NOTHING_SEEN: Seen = { minion: null, tower: null, projectile: null, lastSeenTick: null, goneByTick: null };

export class Simulation {
  rules: Map<string, number> = new Map();
  lane: Lane;
  readonly history: History;

  private readonly tickMs: number;
  private readonly subticksPerSecond: number;
  private running = true;
  private speedIndex = DEFAULT_SPEED_INDEX;
  private accumulatorMs = 0;
  private previous: Positions | null = null;
  private current: Frame;
  private queued: Placement[] = [];
  private pendingHand = 0;
  private source: Source = { kind: 'free' };
  private sessionRuleset: string;
  private script: readonly ScriptCommand[] = [];
  private scriptIndex = 0;
  private hand: ScriptCommand[] = [];
  private handIndex = 0;
  private refused: Refusal[] = [];
  private waveDue = 0;
  private selection: EntityId | null = null;
  private seen: Seen = NOTHING_SEEN;
  private notice: string | null = null;
  private status: Status;
  private readonly listeners = new Set<() => void>();

  constructor(
    readonly engine: Engine,
    private readonly rulesetText: string,
  ) {
    this.tickMs = 1000 / engine.ticksPerSecond;
    this.subticksPerSecond = engine.ticksPerSecond * engine.subticksPerTick;
    this.history = new History(engine.ticksPerSecond);
    this.sessionRuleset = rulesetText;
    engine.start(rulesetText);
    this.current = engine.frame();
    this.lane = this.readSession();
    this.status = this.makeStatus();
  }

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  getStatus = (): Status => this.status;

  /** The scenario of the session, or null in free play and in a playback. */
  scenario(): Scenario | null {
    return this.source.kind === 'scenario' ? this.source.scenario : null;
  }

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
  frame(): DrawFrame {
    const alpha = this.running && this.previous !== null ? this.accumulatorMs / this.tickMs : 1;
    return {
      tick: this.current.tick,
      nowSubticks: (this.current.tick - 1 + Math.min(alpha, 1)) * this.engine.subticksPerTick,
      minions: blend(this.previous, this.current.minions, alpha),
      towers: this.current.towers,
      projectiles: this.current.projectiles,
      queued: this.queued,
    };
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

  /** Runs `ticks` ticks at once, without drawing them, and leaves the true state of the last one on screen. */
  runTicks(ticks: number): void {
    if (ticks > 0 && !this.status.ended) {
      this.run(ticks);
      this.settle();
    }
  }

  /** Runs silently to the tick after the next wave begins to spawn, when its first minions stand on the lane. */
  skipToNextWave(): void {
    const spawnTick = Math.ceil(this.engine.nextWaveDue() / this.engine.subticksPerTick);
    this.runTicks(Math.max(1, spawnTick + 1 - this.engine.tick()));
  }

  changeSpeed(steps: number): void {
    this.speedIndex = Math.max(0, Math.min(SPEEDS.length - 1, this.speedIndex + steps));
    this.publish();
  }

  setSpeed(speed: number): void {
    const index = SPEEDS.indexOf(speed as (typeof SPEEDS)[number]);
    if (index >= 0) {
      this.speedIndex = index;
      this.publish();
    }
  }

  /** The tick a session begins to play at: a scenario is run silently to its start time first. */
  startTick(): number {
    return this.source.kind === 'scenario' ? Math.round(this.source.scenario.startSeconds * this.engine.ticksPerSecond) : 0;
  }

  /** Back to the start of the same session without what the hand tools did. */
  restart(): void {
    const keepPaused = !this.running && !this.status.ended;
    this.hand = [];
    this.rebuild(this.startTick(), !keepPaused);
  }

  /** Back to the start of the same session, and the hand tools' commands are sent again at their ticks. */
  replayFromStart(): void {
    this.rebuild(this.startTick(), true);
  }

  /** Rebuilds the session at `tick` by running it again from tick 0. The engine is deterministic, so this is the same game. */
  seek(tick: number): void {
    const last = this.source.kind === 'replay' ? this.engine.replayTicks() : Number.MAX_SAFE_INTEGER;
    this.rebuild(Math.max(0, Math.min(Math.round(tick), last)), this.running && !this.status.ended);
  }

  /** The standard game from 0:00. */
  newGame(): void {
    this.source = { kind: 'free' };
    this.sessionRuleset = this.rulesetText;
    this.script = [];
    this.hand = [];
    this.rebuild(0, true);
  }

  /** Starts a scenario. One the engine refuses leaves the current session untouched. */
  startScenario(scenario: Scenario): void {
    let text: string;
    try {
      text = applyOverrides(this.rulesetText, scenario.ruleset);
      this.engine.start(text);
    } catch (error) {
      // Neither a failed patch nor a failed start touches the engine's session.
      this.report(`"${scenario.title}" could not start: ${(error as Error).message}`);
      return;
    }
    this.source = { kind: 'scenario', scenario };
    this.sessionRuleset = text;
    this.script = scenario.commands;
    this.hand = [];
    this.rebuild(this.startTick(), true);
  }

  /** Starts the playback of a replay file. A file the engine refuses leaves the current session untouched. */
  openReplay(bytes: Uint8Array, name: string): void {
    try {
      this.engine.openReplay(bytes);
    } catch (error) {
      this.report(`${name} is not a replay this engine can play: ${(error as Error).message}`);
      return;
    }
    this.source = { kind: 'replay', bytes, name };
    this.script = [];
    this.hand = [];
    this.rebuild(0, true);
  }

  saveReplay(): Uint8Array {
    return this.engine.saveReplay();
  }

  /** Why the hand tools cannot be used now, or null. */
  handBlocked(): string | null {
    if (this.status.mode === 'playback') {
      return 'A playback cannot be changed';
    }
    if (this.status.failure !== 0) {
      return 'The game has stopped';
    }
    return null;
  }

  /** Why no minion can be placed for `team` now, or null. */
  placeBlocked(team: Team): string | null {
    const blocked = this.handBlocked();
    if (blocked !== null) {
      return blocked;
    }
    if (this.status.minions[team] >= this.engine.minionsPerTeam) {
      return `Team ${team} is full (${this.engine.minionsPerTeam} minions)`;
    }
    return null;
  }

  /** Queues a minion for the next tick. */
  place(placement: Placement): void {
    const blocked = this.placeBlocked(placement.team);
    if (blocked !== null) {
      this.report(blocked);
      return;
    }
    if (this.sendByHand({ tick: this.engine.tick(), op: 'place', ...placement })) {
      this.queued = [...this.queued, placement];
      this.publish();
    }
  }

  /** Queues the removal of a living minion for the next tick. */
  remove(team: Team, serial: number): void {
    this.changeMinion({ tick: this.engine.tick(), op: 'remove', team, serial });
  }

  /** Queues damage to a living minion for the next tick. `amount` is in hundredths of a hit point. */
  damage(team: Team, serial: number, amount: number): void {
    const whole = Math.round(amount);
    if (!(whole >= 1)) {
      this.report('The damage must be more than 0');
      return;
    }
    this.changeMinion({ tick: this.engine.tick(), op: 'damage', team, serial, amount: whole });
  }

  /** Queues the damage that brings a living minion down to `hp` hundredths of a hit point. */
  damageTo(team: Team, serial: number, hp: number): void {
    const minion = this.current.minions.find((m) => m.team === team && m.serial === serial);
    if (minion === undefined) {
      this.report('That minion is not on the lane');
    } else if (minion.hp <= hp) {
      this.report(`That minion has ${minion.hp / 100} HP, which is not above ${hp / 100}`);
    } else {
      this.damage(team, serial, minion.hp - hp);
    }
  }

  /** A unit's name for the page, such as "team 1 caster 14". */
  describe(id: EntityId): string {
    if (id.type === 'tower') {
      return `team ${id.team} ${id.slot === 0 ? 'outer' : 'inner'} tower`;
    }
    if (id.type === 'projectile') {
      return `team ${id.team} shot`;
    }
    const minion = this.current.minions.find((m) => m.team === id.team && m.serial === id.serial);
    return `team ${id.team} ${minion === undefined ? 'minion' : KIND_NAMES[minion.kind]} ${id.serial}`;
  }

  /** Pins a unit for the inspector, or pins nothing. */
  select(id: EntityId | null): void {
    this.selection = id;
    this.seen = NOTHING_SEEN;
    this.track();
    this.publish();
  }

  /** The living minion nearest to a point, within `reach(its radius)` units of its centre. */
  pickMinion(x: number, y: number, reach: (radius: number) => number): { team: Team; serial: number; hp: number } | null {
    const found = this.nearest(x, y, reach, true);
    return found === null ? null : found.minion;
  }

  /** Pins the unit under a point. Returns false when there is none. */
  selectAt(x: number, y: number, reach: (radius: number) => number): boolean {
    const found = this.nearest(x, y, reach, false);
    if (found === null) {
      return false;
    }
    this.selection = found.id;
    // A projectile has no number of its own, so it is followed from where it was picked.
    this.seen = found.projectile === null ? NOTHING_SEEN : { ...NOTHING_SEEN, projectile: found.projectile, lastSeenTick: this.current.tick };
    this.track();
    this.publish();
    return true;
  }

  private nearest(
    x: number,
    y: number,
    reach: (radius: number) => number,
    minionsOnly: boolean,
  ): { id: EntityId; minion: Minion | null; projectile: Projectile | null } | null {
    let best: { id: EntityId; minion: Minion | null; projectile: Projectile | null } | null = null;
    let bestDistance = Number.POSITIVE_INFINITY;
    const offer = (id: EntityId, unit: { x: number; y: number }, radius: number, minion: Minion | null, projectile: Projectile | null) => {
      const distance = Math.hypot(unit.x - x, unit.y - y);
      if (distance <= reach(radius) && distance < bestDistance) {
        best = { id, minion, projectile };
        bestDistance = distance;
      }
    };
    for (const m of this.current.minions) {
      offer({ type: 'minion', team: m.team, serial: m.serial }, m, this.lane.kinds[m.kind].radius, m, null);
    }
    if (!minionsOnly) {
      for (const p of this.current.projectiles) {
        offer({ type: 'projectile', team: p.team }, p, 0, null, p);
      }
      for (const t of this.current.towers) {
        offer({ type: 'tower', team: t.team, slot: t.slot }, t, this.lane.tower.radius, null, null);
      }
    }
    return best;
  }

  private changeMinion(command: ScriptCommand): void {
    const blocked = this.handBlocked();
    if (blocked !== null) {
      this.report(blocked);
      return;
    }
    if (this.sendByHand(command)) {
      this.pendingHand += 1;
      this.publish();
    }
  }

  /** Sends a hand tool's command to the engine and, when the engine takes it, keeps it in the session. */
  private sendByHand(command: ScriptCommand): boolean {
    try {
      this.send(command);
    } catch (error) {
      this.report((error as Error).message);
      return false;
    }
    // After a seek backwards, later hand commands belong to a future that this action replaces.
    this.hand.length = this.handIndex;
    this.hand.push(command);
    this.handIndex = this.hand.length;
    this.notice = null;
    return true;
  }

  private send(command: ScriptCommand): void {
    if (command.op === 'place') {
      this.engine.placeMinion(command.team, command.kind, command.x, command.y);
    } else if (command.op === 'remove') {
      this.engine.removeMinion(command.team, command.serial);
    } else {
      this.engine.damageMinion(command.team, command.serial, command.amount);
    }
  }

  /** Sends the commands that are due at `tick`. A refused one is kept with the engine's reason, never dropped silently. */
  private feed(tick: number): void {
    const sendAll = (commands: readonly ScriptCommand[], from: number, origin: Refusal['origin']): number => {
      let at = from;
      while (at < commands.length && commands[at].tick <= tick) {
        try {
          this.send(commands[at]);
        } catch (error) {
          this.refused.push({ tick: commands[at].tick, origin, what: describeCommand(commands[at]), message: (error as Error).message });
        }
        at += 1;
      }
      return at;
    };
    this.scriptIndex = sendAll(this.script, this.scriptIndex, 'script');
    this.handIndex = sendAll(this.hand, this.handIndex, 'hand');
  }

  private nextCommandTick(): number {
    const script = this.scriptIndex < this.script.length ? this.script[this.scriptIndex].tick : Number.POSITIVE_INFINITY;
    const hand = this.handIndex < this.hand.length ? this.hand[this.handIndex].tick : Number.POSITIVE_INFINITY;
    return Math.min(script, hand);
  }

  /**
   * Steps the engine to `target`, stopping on the way at every tick that has a command to send or a history
   * sample to take. Returns false when the engine stopped early.
   */
  private stepTo(target: number): boolean {
    const engine = this.engine;
    let tick = engine.tick();
    while (tick < target) {
      this.feed(tick);
      const nextSample = (Math.floor(tick / SAMPLE_TICKS) + 1) * SAMPLE_TICKS;
      const stop = Math.min(target, this.nextCommandTick(), nextSample);
      const done = engine.step(stop - tick);
      const reached = done === stop - tick;
      tick = engine.tick();
      const due = engine.nextWaveDue();
      if (due !== this.waveDue) {
        this.history.waves.push(this.waveDue / this.subticksPerSecond);
        this.waveDue = due;
      }
      if (!reached) {
        return false;
      }
      if (tick === nextSample) {
        this.history.record(tick, engine.minions());
      }
    }
    return true;
  }

  /** Starts the session again from tick 0 and runs it silently to `target`. */
  private rebuild(target: number, running: boolean): void {
    if (this.source.kind === 'replay') {
      this.engine.openReplay(this.source.bytes);
    } else {
      this.engine.start(this.sessionRuleset);
    }
    this.scriptIndex = 0;
    this.handIndex = 0;
    this.refused = [];
    this.history.clear();
    this.lane = this.readSession();
    this.stepTo(target);
    this.current = this.engine.frame();
    this.seen = { ...this.seen, lastSeenTick: null, goneByTick: null };
    this.track();
    this.running = running;
    this.notice = null;
    this.settle();
    this.publish();
    if (this.status.ended) {
      this.running = false;
      this.publish();
    }
  }

  /** Reads what a session that has just started at tick 0 is made of. */
  private readSession(): Lane {
    this.rules = this.engine.rules();
    this.queued = [];
    this.pendingHand = 0;
    this.current = this.engine.frame();
    this.waveDue = this.engine.nextWaveDue();
    if (this.history.length === 0) {
      this.history.record(0, this.current.minions);
    }
    return laneFromRules(this.rules, this.engine.ticksPerSecond, this.engine.subticksPerTick);
  }

  private run(ticks: number): void {
    // The engine applies queued commands in the first tick it runs, and drops them if that tick fails.
    this.queued = [];
    this.pendingHand = 0;
    const target = this.engine.tick() + ticks;
    let before: Positions | null = null;
    if (this.stepTo(target - 1)) {
      before = positionsOf(this.engine.minions());
      this.stepTo(target);
    }
    this.previous = this.engine.tick() === target ? before : null;
    this.current = this.engine.frame();
    this.track();
    this.publish();
    if (this.status.ended) {
      this.running = false;
      this.settle();
      this.publish();
    }
  }

  /** Looks for the pinned unit in the current tick. */
  private track(): void {
    const id = this.selection;
    if (id === null) {
      return;
    }
    const tick = this.current.tick;
    const gone = (): void => {
      if (this.seen.goneByTick === null) {
        this.seen = { ...this.seen, goneByTick: tick };
      }
    };
    if (id.type === 'minion') {
      const minion = this.current.minions.find((m) => m.team === id.team && m.serial === id.serial);
      if (minion !== undefined) {
        this.seen = { ...NOTHING_SEEN, minion, lastSeenTick: tick };
      } else {
        gone();
      }
    } else if (id.type === 'tower') {
      const tower = this.current.towers.find((t) => t.team === id.team && t.slot === id.slot)!;
      if (tower.alive) {
        this.seen = { ...NOTHING_SEEN, tower, lastSeenTick: tick };
      } else {
        this.seen = { ...this.seen, tower: this.seen.tower ?? tower };
        gone();
      }
    } else {
      const last = this.seen.projectile;
      if (last === null || this.seen.lastSeenTick === null || this.seen.goneByTick !== null) {
        gone();
        return;
      }
      // The same shot one or more ticks later: same team, source and target, and no further than it can have flown.
      const perTick = last.source === 'tower' ? this.lane.tower.missilePerTick : this.lane.kinds[last.source === 'siege' ? 2 : 1].missilePerTick;
      const travel = (tick - this.seen.lastSeenTick) * perTick * 1.5 + 1;
      let best: Projectile | null = null;
      let bestDistance = travel;
      for (const p of this.current.projectiles) {
        const distance = Math.hypot(p.x - last.x, p.y - last.y);
        if (p.team === last.team && p.source === last.source && sameTarget(p.target, last.target) && distance <= bestDistance) {
          best = p;
          bestDistance = distance;
        }
      }
      if (best !== null) {
        this.seen = { ...NOTHING_SEEN, projectile: best, lastSeenTick: tick };
      } else {
        gone();
      }
    }
  }

  private inspect(): Inspection | null {
    const id = this.selection;
    if (id === null) {
      return null;
    }
    const { minion, tower, projectile, lastSeenTick, goneByTick } = this.seen;
    const present = goneByTick === null && lastSeenTick === this.current.tick;
    const enemy = enemyOf(id.team);
    const lane = this.lane;

    const resolve = (ref: TargetRef): { id: EntityId; x: number; y: number; radius: number } | null => {
      if (ref.kind === 'minion') {
        const m = this.current.minions.find((other) => other.team === enemy && other.serial === ref.serial);
        return m === undefined ? null : { id: { type: 'minion', team: enemy, serial: ref.serial }, x: m.x, y: m.y, radius: lane.kinds[m.kind].radius };
      }
      if (ref.kind === 'tower') {
        const t = this.current.towers.find((other) => other.team === enemy && other.slot === ref.slot)!;
        return { id: { type: 'tower', team: enemy, slot: ref.slot }, x: t.x, y: t.y, radius: lane.tower.radius };
      }
      return null;
    };

    const self = minion ?? tower ?? projectile;
    const aimed = present && self !== null ? resolve(self.target) : null;
    let targetGap: number | null = null;
    let attackRange: number | null = null;
    if (minion !== null) {
      attackRange = lane.kinds[minion.kind].attackRange;
    } else if (tower !== null) {
      attackRange = lane.tower.attackRange;
    }
    if (aimed !== null && self !== null) {
      const centres = Math.hypot(aimed.x - self.x, aimed.y - self.y);
      // A tower's range is measured from its centre, a minion's from its edge, and both to the target's edge.
      const own = minion !== null ? lane.kinds[minion.kind].radius : 0;
      targetGap = centres - own - aimed.radius;
    }

    const targetedBy: EntityId[] = [];
    if (present && id.type !== 'projectile') {
      for (const m of this.current.minions) {
        const aims =
          m.team === enemy &&
          (id.type === 'minion'
            ? m.target.kind === 'minion' && m.target.serial === id.serial
            : m.target.kind === 'tower' && m.target.slot === id.slot);
        if (aims) {
          targetedBy.push({ type: 'minion', team: m.team, serial: m.serial });
        }
      }
      if (id.type === 'minion') {
        for (const t of this.current.towers) {
          if (t.team === enemy && t.alive && t.target.kind === 'minion' && t.target.serial === id.serial) {
            targetedBy.push({ type: 'tower', team: t.team, slot: t.slot });
          }
        }
      }
    }
    return { id, minion, tower, projectile, present, lastSeenTick, goneByTick, target: aimed?.id ?? null, targetGap, attackRange, targetedBy };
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

  private numbers(): Numbers {
    const kinds: [[number, number, number], [number, number, number]] = [
      [0, 0, 0],
      [0, 0, 0],
    ];
    const hp: [number, number] = [0, 0];
    for (const m of this.current.minions) {
      kinds[m.team][m.kind] += 1;
      hp[m.team] += m.hp;
    }
    const sample = waveSample(this.current.minions);
    return {
      kinds,
      hp,
      front: [sample.front0, sample.front1],
      fight: fightPosition(sample.front0, sample.front1, this.lane.fightingDistance),
      nextWaveTicks: Math.max(0, Math.ceil(this.engine.nextWaveDue() / this.engine.subticksPerTick) - this.current.tick),
    };
  }

  private makeStatus(): Status {
    const engine = this.engine;
    const counts: [number, number] = [0, 0];
    for (const m of this.current.minions) {
      counts[m.team] += 1;
    }
    for (const q of this.queued) {
      counts[q.team] += 1;
    }
    const mode = engine.mode() === 'playback' ? 'playback' : 'live';
    const failure = engine.failure();
    const playback = engine.playbackStatus();
    const source = this.source;
    return {
      mode,
      session: source.kind === 'scenario' ? { kind: 'scenario', id: source.scenario.id } : { kind: source.kind },
      tick: engine.tick(),
      wavesStarted: engine.wavesStarted(),
      minions: counts,
      numbers: this.numbers(),
      failure,
      playback,
      replayTicks: engine.replayTicks(),
      replayName: source.kind === 'replay' ? source.name : '',
      digest: engine.digestHex(),
      rulesetHash: engine.rulesetHashHex(),
      running: this.running,
      ended: failure !== 0 || (mode === 'playback' && playback !== 'playing'),
      speed: SPEEDS[this.speedIndex],
      notice: this.notice,
      refused: this.refused,
      scriptCommands: this.script.length,
      handCommands: this.hand.length,
      pendingHand: this.pendingHand,
      inspection: this.inspect(),
    };
  }

  private publish(): void {
    this.status = this.makeStatus();
    for (const listener of this.listeners) {
      listener();
    }
  }
}
