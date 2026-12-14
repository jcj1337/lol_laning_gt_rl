// A typed wrapper over the engine's C interface (v2/bindings/wasm/exports.cpp).
//
// The module's memory can grow during any call, which detaches every view of the old buffer.
// So no view of memory.buffer is kept: each read and write makes a fresh one.

export type Team = 0 | 1;
export type MinionKind = 0 | 1 | 2;
export const TEAMS: readonly Team[] = [0, 1];
export const MINION_KINDS: readonly MinionKind[] = [0, 1, 2];
export const KIND_NAMES = ['melee', 'caster', 'siege'] as const;

export interface Minion {
  x: number;
  y: number;
  serial: number;
  team: Team;
  kind: MinionKind;
}

export type Mode = 'none' | 'live' | 'playback';
export type PlaybackStatus = 'playing' | 'finished' | 'diverged';

const MODES: readonly Mode[] = ['none', 'live', 'playback'];
const PLAYBACK_STATUSES: readonly PlaybackStatus[] = ['playing', 'finished', 'diverged'];
const MINION_RECORD_BYTES = 16;
const DIGEST_BYTES = 32;

interface Exports {
  memory: WebAssembly.Memory;
  _initialize(): void;
  ls_input(size: number): number;
  ls_output(): number;
  ls_output_size(): number;
  ls_mechanics_version(): number;
  ls_ticks_per_second(): number;
  ls_minions_per_team(): number;
  ls_start(digestInterval: number): number;
  ls_open_replay(): number;
  ls_mode(): number;
  ls_place_minion(team: number, kind: number, x: number, y: number): number;
  ls_step(ticks: number): number;
  ls_tick(): number;
  ls_failure(): number;
  ls_playback_status(): number;
  ls_replay_ticks(): number;
  ls_waves_started(): number;
  ls_digest(): number;
  ls_ruleset_hash(): number;
  ls_rule_count(): number;
  ls_rule_key(index: number): number;
  ls_rule_value(index: number): number;
  ls_collect_minions(): number;
  ls_minion_buffer(): number;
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

export class Engine {
  readonly mechanicsVersion: number;
  readonly ticksPerSecond: number;
  readonly minionsPerTeam: number;

  private constructor(private readonly x: Exports) {
    this.mechanicsVersion = x.ls_mechanics_version();
    this.ticksPerSecond = x.ls_ticks_per_second();
    this.minionsPerTeam = x.ls_minions_per_team();
  }

  static async load(wasm: BufferSource): Promise<Engine> {
    let exports: Exports | null = null;
    const { instance } = await WebAssembly.instantiate(wasm, hostImports(() => exports!.memory));
    exports = instance.exports as unknown as Exports;
    exports._initialize();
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
        team: view.getUint8(at + 12) as Team,
        kind: view.getUint8(at + 13) as MinionKind,
      });
    }
    return minions;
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
