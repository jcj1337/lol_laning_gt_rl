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
export type TargetRef = { kind: 'none' } | { kind: 'minion'; serial: number } | { kind: 'tower'; slot: TowerSlot } | { kind: 'champion' };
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
  /** Hits in a row on a champion. */
  ramp: number;
  target: TargetRef;
}

export type Order = 'none' | 'move' | 'attack' | 'recall';

/** One record of ls_collect_champions (ChampionView in engine/core/view.hpp). Both champions are always reported. */
export interface Champion {
  x: number;
  y: number;
  /** Where a Move order leads, otherwise 0. */
  destinationX: number;
  destinationY: number;
  team: Team;
  /** False while dead. A dead champion is reported at its fountain. */
  alive: boolean;
  level: number;
  /** Hundredths. */
  hp: number;
  maxHp: number;
  attackDamage: number;
  /** Thousandths. */
  armor: number;
  /** Hundredths. */
  gold: number;
  xp: number;
  xpForNext: number;
  creepScore: number;
  order: Order;
  windingUp: boolean;
  target: TargetRef;
  /** Sub-ticks. */
  attackReadyAt: number;
  /** 0 unless winding up. */
  windupBeganAt: number;
  windupEndsAt: number;
  attackPeriod: number;
  /** 0 unless dead. */
  respawnAt: number;
  /** 0 unless recalling. */
  recallEndsAt: number;
  /** Until then enemy minions near its victim rank it first. */
  helpUntil: number;
  /** Hundredths. */
  mana: number;
  maxMana: number;
  /** 0 while the Orb is not learned. */
  orbRank: number;
  /** Hundredths. */
  orbDamage: number;
  orbMana: number;
  /** Sub-ticks. */
  orbReadyAt: number;
  /** Sub-ticks from one cast to the next. */
  orbCooldown: number;
  /** Hundredths. */
  abilityPower: number;
  /** Units per second. */
  moveSpeed: number;
  /** Hundredths: what it was given and earned, less what it spent. `gold` is what it earned. */
  spendableGold: number;
  /** How many it owns of each item, in the order of `Engine.items`. */
  items: number[];
}

/** One item on sale, with its values from the ruleset. HP, mana and ability power in hundredths. */
export interface Item {
  /** Its place in the engine's list, which an order to buy it names. */
  index: number;
  key: string;
  name: string;
  /** What it gives, in words. */
  gives: string;
}

/** One record of ls_collect_areas: an Orb on its way. It hits the other team's units in the circle when it lands. */
export interface Area {
  x: number;
  y: number;
  radius: number;
  /** Sub-ticks. */
  landsAt: number;
  /** Hundredths. */
  damage: number;
  /** The team that cast it. */
  team: Team;
}

/** The scripted controllers of engine/bots/bots.hpp, in the order of their numbers. */
export const BOT_KINDS = ['still', 'passive', 'last_hitter', 'pusher', 'harasser'] as const;
export type BotKind = (typeof BOT_KINDS)[number];

/** What a champion's Attack order may name. */
export type AttackTarget = 'minion' | 'tower' | 'champion';
const ATTACK_TARGET_KINDS: Record<AttackTarget, number> = { minion: 1, tower: 2, champion: 3 };

export type ProjectileSource = 'caster' | 'siege' | 'tower' | 'champion';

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
  areas: Area[];
  /** Team 0 first. */
  champions: [Champion, Champion];
}

export type Mode = 'none' | 'live' | 'playback';
export type PlaybackStatus = 'playing' | 'finished' | 'diverged';

const MODES: readonly Mode[] = ['none', 'live', 'playback'];
const PLAYBACK_STATUSES: readonly PlaybackStatus[] = ['playing', 'finished', 'diverged'];
const PROJECTILE_SOURCES: readonly (ProjectileSource | undefined)[] = [undefined, 'caster', 'siege', 'tower', 'champion'];
const ORDERS: readonly Order[] = ['none', 'move', 'attack', 'recall'];
// ls_bot answers this for a champion that has no controller, and ls_set_bot takes it to remove one.
const NO_BOT = 255;
// The record sizes this file decodes. Engine.load compares them with the module's own.
const MINION_RECORD_BYTES = 48;
const TOWER_RECORD_BYTES = 36;
const PROJECTILE_RECORD_BYTES = 16;
const CHAMPION_RECORD_BYTES = 132;
const ITEMS = 8;
const AREA_RECORD_BYTES = 24;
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
  ls_champion_move(team: number, x: number, y: number): number;
  ls_champion_attack(team: number, targetKind: number, serial: number): number;
  ls_champion_stop(team: number): number;
  ls_champion_recall(team: number): number;
  ls_champion_cast(team: number, x: number, y: number): number;
  ls_champion_buy(team: number, item: number): number;
  ls_price(team: number, item: number): number;
  ls_let_bots_shop(on: number): void;
  ls_place_champion(team: number, x: number, y: number): number;
  ls_set_champion_level(team: number, level: number): number;
  ls_set_bot(team: number, kind: number): number;
  ls_bot(team: number): number;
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
  ls_collect_champions(): number;
  ls_champion_buffer(): number;
  ls_champion_view_size(): number;
  ls_collect_areas(): number;
  ls_area_buffer(): number;
  ls_area_view_size(): number;
  ls_save_replay(): number;
}

// The module imports four host functions. The C runtime asks for the environment at start,
// and the answer is "no variables", written into the two numbers it passes pointers to.
export function hostImports(memory: () => WebAssembly.Memory): WebAssembly.Imports {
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
  if (kind === 3) {
    return { kind: 'champion' };
  }
  return { kind: 'none' };
}

/** The items on sale by a set of rules, in the engine's order. */
export function itemsOf(rules: Map<string, number>): Item[] {
  const keys = [...rules.keys()].filter((key) => key.startsWith('item.') && key.endsWith('.cost')).map((key) => key.split('.')[1]);
  return keys.map((key, index) => {
    const value = (field: string) => rules.get(`item.${key}.${field}`)!;
    const parts: ReadonlyArray<[number, string]> = [
      [value('ability_power') / 100, 'ability power'],
      [value('hp') / 100, 'HP'],
      [value('mana') / 100, 'mana'],
      [value('mana_regen') / 100, 'mana per 5 s'],
      [value('haste'), 'haste'],
      [value('move_speed'), 'speed'],
    ];
    const words = key.split('_').join(' ').replace('dorans', "Doran's").replace('ludens', "Luden's");
    return {
      index,
      key,
      name: words[0].toUpperCase() + words.slice(1),
      gives: parts
        .filter(([amount]) => amount !== 0)
        .map(([amount, what]) => `${amount} ${what}`)
        .join(', '),
    };
  });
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
      ['champion', exports.ls_champion_view_size(), CHAMPION_RECORD_BYTES],
      ['area', exports.ls_area_view_size(), AREA_RECORD_BYTES],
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

  /**
   * Champion orders. Each queues an order for the next step of a live game, and a later order for the same
   * champion replaces one that has not been applied yet. An order the engine refuses throws its reason.
   */
  championMove(team: Team, x: number, y: number): void {
    this.check(this.x.ls_champion_move(team, x, y));
  }

  /** `serial` is the enemy minion's serial, the enemy tower's slot, or 0 for the enemy champion. */
  championAttack(team: Team, target: AttackTarget, serial: number): void {
    this.check(this.x.ls_champion_attack(team, ATTACK_TARGET_KINDS[target], serial));
  }

  championStop(team: Team): void {
    this.check(this.x.ls_champion_stop(team));
  }

  championRecall(team: Team): void {
    this.check(this.x.ls_champion_recall(team));
  }

  /** Casts the Orb at a point, which must be in range when the next step begins. */
  championCast(team: Team, x: number, y: number): void {
    this.check(this.x.ls_champion_cast(team, x, y));
  }

  /** Buys an item for a champion in its fountain, or for a dead one. */
  championBuy(team: Team, item: number): void {
    this.check(this.x.ls_champion_buy(team, item));
  }

  /** What an item costs this champion now, in hundredths, or null when it has no room for it. */
  price(team: Team, item: number): number | null {
    const price = this.x.ls_price(team, item);
    return price < 0 ? null : price;
  }

  /** Whether the scripted controllers buy items. A new game starts with this off. */
  letBotsShop(on: boolean): void {
    this.x.ls_let_bots_shop(on ? 1 : 0);
  }

  /** Sandbox: puts a living champion at a point on the next step. */
  placeChampion(team: Team, x: number, y: number): void {
    this.check(this.x.ls_place_champion(team, x, y));
  }

  /** Sandbox: gives a living champion a level, with full HP, on the next step. */
  setChampionLevel(team: Team, level: number): void {
    this.check(this.x.ls_set_champion_level(team, level));
  }

  /** Gives a team's champion a scripted controller, or takes it away with null. It decides before every tick. */
  setBot(team: Team, kind: BotKind | null): void {
    this.check(this.x.ls_set_bot(team, kind === null ? NO_BOT : BOT_KINDS.indexOf(kind)));
  }

  bot(team: Team): BotKind | null {
    return BOT_KINDS[this.x.ls_bot(team)] ?? null;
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

  /** The items on sale, in the engine's order. */
  items(): Item[] {
    return itemsOf(this.rules());
  }

  frame(): Frame {
    return {
      tick: this.tick(),
      minions: this.minions(),
      towers: this.towers(),
      projectiles: this.projectiles(),
      areas: this.areas(),
      champions: this.champions(),
    };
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
        // A tower aims at a minion or at the champion, never at a tower, so it reports no target slot.
        target: targetRef(view.getUint8(at + 32), view.getUint32(at + 16, true), 0),
        exposed: view.getUint8(at + 33) === 1,
        ramp: view.getUint8(at + 34),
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

  /** Both champions, team 0 first, dead ones included. */
  champions(): [Champion, Champion] {
    const count = this.x.ls_collect_champions();
    if (count !== 2) {
      throw new Error(`the engine reported ${count} champions, and this page reads one per team`);
    }
    const view = new DataView(this.x.memory.buffer, this.x.ls_champion_buffer(), count * CHAMPION_RECORD_BYTES);
    const read = (at: number): Champion => ({
      x: view.getFloat32(at, true),
      y: view.getFloat32(at + 4, true),
      destinationX: view.getFloat32(at + 8, true),
      destinationY: view.getFloat32(at + 12, true),
      hp: view.getInt32(at + 16, true),
      maxHp: view.getInt32(at + 20, true),
      attackDamage: view.getInt32(at + 24, true),
      armor: view.getInt32(at + 28, true),
      gold: view.getInt32(at + 32, true),
      xp: view.getInt32(at + 36, true),
      xpForNext: view.getInt32(at + 40, true),
      creepScore: view.getUint32(at + 44, true),
      attackReadyAt: view.getUint32(at + 52, true),
      windupBeganAt: view.getUint32(at + 56, true),
      windupEndsAt: view.getUint32(at + 60, true),
      attackPeriod: view.getUint32(at + 64, true),
      respawnAt: view.getUint32(at + 68, true),
      recallEndsAt: view.getUint32(at + 72, true),
      helpUntil: view.getUint32(at + 76, true),
      mana: view.getInt32(at + 80, true),
      maxMana: view.getInt32(at + 84, true),
      orbReadyAt: view.getUint32(at + 88, true),
      orbDamage: view.getInt32(at + 92, true),
      orbMana: view.getInt32(at + 96, true),
      orbCooldown: view.getUint32(at + 100, true),
      abilityPower: view.getInt32(at + 104, true),
      moveSpeed: view.getInt32(at + 108, true),
      spendableGold: view.getInt32(at + 112, true),
      items: Array.from({ length: ITEMS }, (_, item) => view.getUint8(at + 116 + item)),
      team: view.getUint8(at + 124) as Team,
      alive: view.getUint8(at + 125) === 1,
      level: view.getUint8(at + 126),
      order: ORDERS[view.getUint8(at + 127)],
      windingUp: view.getUint8(at + 128) === 1,
      target: targetRef(view.getUint8(at + 129), view.getUint32(at + 48, true), view.getUint8(at + 130)),
      orbRank: view.getUint8(at + 131),
    });
    return [read(0), read(CHAMPION_RECORD_BYTES)];
  }

  /** The Orbs on their way, at most one per team. */
  areas(): Area[] {
    const count = this.x.ls_collect_areas();
    const view = new DataView(this.x.memory.buffer, this.x.ls_area_buffer(), count * AREA_RECORD_BYTES);
    return Array.from({ length: count }, (_, i) => {
      const at = i * AREA_RECORD_BYTES;
      return {
        x: view.getFloat32(at, true),
        y: view.getFloat32(at + 4, true),
        radius: view.getFloat32(at + 8, true),
        landsAt: view.getUint32(at + 12, true),
        damage: view.getInt32(at + 16, true),
        team: view.getUint32(at + 20, true) as Team,
      };
    });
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
