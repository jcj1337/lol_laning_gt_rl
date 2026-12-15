// A typed wrapper over the engine's C interface (v2/bindings/wasm/exports.cpp).
//
// The module's memory can grow during any call, which detaches every view of the old buffer.
// So no view of memory.buffer is kept: each read and write makes a fresh one.

export type Team = 0 | 1;
export type MinionKind = 0 | 1 | 2;
export const TEAMS: readonly Team[] = [0, 1];
export const MINION_KINDS: readonly MinionKind[] = [0, 1, 2];
export const KIND_NAMES = ['melee', 'caster', 'siege'] as const;

/** What a unit aims at. The target is always on the other team. A tower is named by its slot. */
export type TargetRef = { kind: 'none' } | { kind: 'minion'; serial: number } | { kind: 'tower'; slot: TowerSlot };
export type TowerSlot = 0 | 1;
export const OUTER_TOWER: TowerSlot = 0;
export const INNER_TOWER: TowerSlot = 1;

/** One record of ls_collect_minions (MinionView in engine/core/view.hpp). HP in hundredths, timers in sub-ticks. */
export interface Minion {
  x: number;
  y: number;
  serial: number;
  team: Team;
  kind: MinionKind;
  hp: number;
  maxHp: number;
  attackDamage: number;
  upgrades: number;
  windingUp: boolean;
  /** True once it has begun an attack on its current target. */
  engaged: boolean;
  /** True while the last-hit grace holds it at 1 HP. */
  doomed: boolean;
  attackReadyAt: number;
  /** 0 unless winding up. */
  windupEndsAt: number;
  retargetAt: number;
  target: TargetRef;
}

export interface Tower {
  x: number;
  y: number;
  team: Team;
  slot: TowerSlot;
  alive: boolean;
  /** True when it can be attacked. */
  exposed: boolean;
  hp: number;
  maxHp: number;
  windingUp: boolean;
  attackReadyAt: number;
  windupEndsAt: number;
  target: TargetRef;
}

export type ProjectileSource = 'caster' | 'siege' | 'tower';

export interface Projectile {
  x: number;
  y: number;
  /** The team that fired. */
  team: Team;
  source: ProjectileSource;
  target: TargetRef;
}

/** Everything the page reads of one tick. */
export interface Frame {
  tick: number;
  minions: Minion[];
  towers: Tower[];
  projectiles: Projectile[];
}

export type Mode = 'none' | 'live' | 'playback';
export type PlaybackStatus = 'playing' | 'finished' | 'diverged';

const MODES: readonly Mode[] = ['none', 'live', 'playback'];
const PLAYBACK_STATUSES: readonly PlaybackStatus[] = ['playing', 'finished', 'diverged'];
const PROJECTILE_SOURCES: readonly (ProjectileSource | undefined)[] = [undefined, 'caster', 'siege', 'tower'];
// The record sizes this file decodes. Engine.load compares them with the module's own.
const MINION_RECORD_BYTES = 48;
const TOWER_RECORD_BYTES = 36;
const PROJECTILE_RECORD_BYTES = 16;
const DIGEST_BYTES = 32;

interface Exports {
  memory: WebAssembly.Memory;
  _initialize(): void;
  ls_input(size: number): number;
  ls_output(): number;
  ls_output_size(): number;
  ls_mechanics_version(): number;
  ls_ticks_per_second(): number;
  ls_subticks_per_tick(): number;
  ls_minions_per_team(): number;
  ls_start(digestInterval: number): number;
  ls_open_replay(): number;
  ls_mode(): number;
  ls_place_minion(team: number, kind: number, x: number, y: number): number;
  ls_remove_minion(team: number, serial: number): number;
  ls_damage_minion(team: number, serial: number, amount: number): number;
  ls_step(ticks: number): number;
  ls_tick(): number;
  ls_failure(): number;
  ls_playback_status(): number;
  ls_replay_ticks(): number;
  ls_waves_started(): number;
  ls_next_wave_due(): number;
  ls_digest(): number;
  ls_ruleset_hash(): number;
  ls_rule_count(): number;
  ls_rule_key(index: number): number;
  ls_rule_value(index: number): number;
  ls_collect_minions(): number;
  ls_minion_buffer(): number;
  ls_minion_view_size(): number;
  ls_collect_towers(): number;
  ls_tower_buffer(): number;
  ls_tower_view_size(): number;
  ls_collect_projectiles(): number;
  ls_projectile_buffer(): number;
  ls_projectile_view_size(): number;
  ls_save_replay(): number;
}

// The module imports four host functions. The C runtime asks for the environment at start,
// and the answer is "no variables", written into the two numbers it passes pointers to.
function hostImports(memory: () => WebAssembly.Memory): WebAssembly.Imports {
  const noEnvironment = (countPointer: number, sizePointer: number): number => {
    new Uint32Array(memory().buffer, countPointer, 1)[0] = 0;
    new Uint32Array(memory().buffer, sizePointer, 1)[0] = 0;
    return 0;
  };
  return {
    env: { emscripten_notify_memory_growth: () => 0 },
    wasi_snapshot_preview1: { fd_close: () => 0, environ_sizes_get: noEnvironment, environ_get: () => 0 },
  };
}

const HEX = Array.from({ length: 256 }, (_, byte) => byte.toString(16).padStart(2, '0'));

function targetRef(kind: number, serial: number, slot: number): TargetRef {
  if (kind === 1) {
    return { kind: 'minion', serial };
  }
  if (kind === 2) {
    return { kind: 'tower', slot: slot as TowerSlot };
  }
  return { kind: 'none' };
}

export class Engine {
  readonly mechanicsVersion: number;
  readonly ticksPerSecond: number;
  readonly subticksPerTick: number;
  readonly minionsPerTeam: number;

  private constructor(private readonly x: Exports) {
    this.mechanicsVersion = x.ls_mechanics_version();
    this.ticksPerSecond = x.ls_ticks_per_second();
    this.subticksPerTick = x.ls_subticks_per_tick();
    this.minionsPerTeam = x.ls_minions_per_team();
  }

  static async load(wasm: BufferSource): Promise<Engine> {
    let exports: Exports | null = null;
    const { instance } = await WebAssembly.instantiate(wasm, hostImports(() => exports!.memory));
    exports = instance.exports as unknown as Exports;
    exports._initialize();
    const layouts: ReadonlyArray<[string, number, number]> = [
      ['minion', exports.ls_minion_view_size(), MINION_RECORD_BYTES],
      ['tower', exports.ls_tower_view_size(), TOWER_RECORD_BYTES],
      ['projectile', exports.ls_projectile_view_size(), PROJECTILE_RECORD_BYTES],
    ];
    for (const [name, actual, expected] of layouts) {
      if (actual !== expected) {
        throw new Error(
          `the engine module writes ${name} records of ${actual} bytes and this page reads ${expected}: the module and the page are from different builds`,
        );
      }
    }
    return new Engine(exports);
  }

  /** Starts a live, recorded game at tick 0 from the ruleset's TOML text. */
  start(rulesetText: string, digestInterval = 30): void {
    this.send(new TextEncoder().encode(rulesetText));
    this.check(this.x.ls_start(digestInterval));
  }

  /** Starts the playback of a replay file at tick 0. */
  openReplay(bytes: Uint8Array): void {
    this.send(bytes);
    this.check(this.x.ls_open_replay());
  }

  mode(): Mode {
    return MODES[this.x.ls_mode()];
  }

  /** Advances up to `ticks` ticks and returns how many were completed. */
  step(ticks: number): number {
    return this.x.ls_step(ticks);
  }

  /** Queues a minion for the next step of a live game. */
  placeMinion(team: Team, kind: MinionKind, x: number, y: number): void {
    this.check(this.x.ls_place_minion(team, kind, x, y));
  }

  /** Queues the removal of a living minion for the next step of a live game. */
  removeMinion(team: Team, serial: number): void {
    this.check(this.x.ls_remove_minion(team, serial));
  }

  /** Queues damage to a living minion for the next step of a live game. `amount` is in hundredths of a hit point. */
  damageMinion(team: Team, serial: number, amount: number): void {
    this.check(this.x.ls_damage_minion(team, serial, amount));
  }

  tick(): number {
    return this.x.ls_tick();
  }

  /** The engine's failure code: 0 while the game runs. */
  failure(): number {
    return this.x.ls_failure();
  }

  playbackStatus(): PlaybackStatus {
    return PLAYBACK_STATUSES[this.x.ls_playback_status()];
  }

  replayTicks(): number {
    return this.x.ls_replay_ticks();
  }

  wavesStarted(): number {
    return this.x.ls_waves_started();
  }

  /** When the next wave starts to spawn, in sub-ticks. */
  nextWaveDue(): number {
    return this.x.ls_next_wave_due();
  }

  digestHex(): string {
    return this.hex(this.x.ls_digest());
  }

  rulesetHashHex(): string {
    return this.hex(this.x.ls_ruleset_hash());
  }

  /** Every ruleset value of the session, by its TOML key such as "lane.half_width". */
  rules(): Map<string, number> {
    const rules = new Map<string, number>();
    const count = this.x.ls_rule_count();
    for (let index = 0; index < count; index += 1) {
      this.check(this.x.ls_rule_key(index));
      rules.set(new TextDecoder().decode(this.output()), this.x.ls_rule_value(index));
    }
    return rules;
  }

  frame(): Frame {
    return { tick: this.tick(), minions: this.minions(), towers: this.towers(), projectiles: this.projectiles() };
  }

  minions(): Minion[] {
    const count = this.x.ls_collect_minions();
    const view = new DataView(this.x.memory.buffer, this.x.ls_minion_buffer(), count * MINION_RECORD_BYTES);
    const minions: Minion[] = [];
    for (let i = 0; i < count; i += 1) {
      const at = i * MINION_RECORD_BYTES;
      minions.push({
        x: view.getFloat32(at, true),
        y: view.getFloat32(at + 4, true),
        serial: view.getUint32(at + 8, true),
        hp: view.getInt32(at + 12, true),
        maxHp: view.getInt32(at + 16, true),
        attackDamage: view.getInt32(at + 20, true),
        attackReadyAt: view.getUint32(at + 28, true),
        windupEndsAt: view.getUint32(at + 32, true),
        retargetAt: view.getUint32(at + 36, true),
        team: view.getUint8(at + 40) as Team,
        kind: view.getUint8(at + 41) as MinionKind,
        windingUp: view.getUint8(at + 42) === 1,
        engaged: view.getUint8(at + 43) === 1,
        upgrades: view.getUint8(at + 44),
        target: targetRef(view.getUint8(at + 45), view.getUint32(at + 24, true), view.getUint8(at + 46)),
        doomed: view.getUint8(at + 47) === 1,
      });
    }
    return minions;
  }

  /** All four towers, fallen ones included. */
  towers(): Tower[] {
    const count = this.x.ls_collect_towers();
    const view = new DataView(this.x.memory.buffer, this.x.ls_tower_buffer(), count * TOWER_RECORD_BYTES);
    const towers: Tower[] = [];
    for (let i = 0; i < count; i += 1) {
      const at = i * TOWER_RECORD_BYTES;
      towers.push({
        x: view.getFloat32(at, true),
        y: view.getFloat32(at + 4, true),
        hp: view.getInt32(at + 8, true),
        maxHp: view.getInt32(at + 12, true),
        attackReadyAt: view.getUint32(at + 20, true),
        windupEndsAt: view.getUint32(at + 24, true),
        team: view.getUint8(at + 28) as Team,
        slot: view.getUint8(at + 29) as TowerSlot,
        alive: view.getUint8(at + 30) === 1,
        windingUp: view.getUint8(at + 31) === 1,
        // A tower only ever aims at a minion.
        target: targetRef(view.getUint8(at + 32), view.getUint32(at + 16, true), 0),
        exposed: view.getUint8(at + 33) === 1,
      });
    }
    return towers;
  }

  projectiles(): Projectile[] {
    const count = this.x.ls_collect_projectiles();
    const view = new DataView(this.x.memory.buffer, this.x.ls_projectile_buffer(), count * PROJECTILE_RECORD_BYTES);
    const projectiles: Projectile[] = [];
    for (let i = 0; i < count; i += 1) {
      const at = i * PROJECTILE_RECORD_BYTES;
      const source = PROJECTILE_SOURCES[view.getUint8(at + 13)];
      if (source === undefined) {
        throw new Error(`the engine reported a projectile from source ${view.getUint8(at + 13)}, which this page does not know`);
      }
      projectiles.push({
        x: view.getFloat32(at, true),
        y: view.getFloat32(at + 4, true),
        team: view.getUint8(at + 12) as Team,
        source,
        target: targetRef(view.getUint8(at + 14), view.getUint32(at + 8, true), view.getUint8(at + 15)),
      });
    }
    return projectiles;
  }

  /** The replay of the live game so far, as the bytes of a replay file. */
  saveReplay(): Uint8Array {
    this.check(this.x.ls_save_replay());
    return this.output();
  }

  private send(bytes: Uint8Array): void {
    const at = this.x.ls_input(bytes.length);
    new Uint8Array(this.x.memory.buffer, at, bytes.length).set(bytes);
  }

  private output(): Uint8Array {
    const at = this.x.ls_output();
    return new Uint8Array(this.x.memory.buffer, at, this.x.ls_output_size()).slice();
  }

  private check(ok: number): void {
    if (ok === 0) {
      throw new Error(new TextDecoder().decode(this.output()));
    }
  }

  private hex(at: number): string {
    const bytes = new Uint8Array(this.x.memory.buffer, at, DIGEST_BYTES);
    let text = '';
    for (const byte of bytes) {
      text += HEX[byte];
    }
    return text;
  }
}
