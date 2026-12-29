// A typed wrapper over the full map's C interface (v2/bindings/wasm/rift_exports.cpp). As in
// ../engine.ts, no view of the module's memory is kept, because any call can move it.
import { hostImports, type Team } from '../engine';

export type { Team };
export type LaneNumber = 0 | 1 | 2;

export const LANE_NAMES = ['top', 'mid', 'bot'] as const;
export const ROLES = ['top', 'jungle', 'mid', 'carry', 'support'] as const;
export const ROLE_LETTERS = ['T', 'J', 'M', 'C', 'S'] as const;
export const MINION_KINDS = ['melee', 'caster', 'siege', 'super', 'herald'] as const;
export type MinionKind = (typeof MINION_KINDS)[number];
export const STRUCTURE_KINDS = ['outer', 'inner', 'inhibitor tower', 'nexus tower', 'inhibitor', 'nexus'] as const;
export type StructureKind = (typeof STRUCTURE_KINDS)[number];
export const MONSTER_KINDS = [
  'blue', 'gromp', 'greater wolf', 'wolf', 'crimson raptor', 'raptor', 'red', 'ancient krug',
  'krug', 'scuttler', 'dragon', 'elder', 'grub', 'herald', 'baron',
] as const;
export type MonsterKind = (typeof MONSTER_KINDS)[number];
export const CAMP_KINDS = ['blue', 'gromp', 'wolves', 'raptors', 'red', 'krugs', 'scuttler', 'dragon', 'pit'] as const;
export type CampKind = (typeof CAMP_KINDS)[number];
export const PIT_STAGES = ['grubs', 'herald', 'baron'] as const;
export const ELEMENTS = [null, 'infernal', 'mountain', 'ocean', 'cloud', 'hextech'] as const;
export type Element = (typeof ELEMENTS)[number];
export const MOODS = ['idle', 'fighting', 'leaving'] as const;
export const ORDERS = ['none', 'move', 'attack', 'recall'] as const;
export const GOLD_SOURCES = ['minions', 'monsters', 'kills', 'assists', 'structures', 'income'] as const;
export const DAMAGE_TARGETS = ['champions', 'minions', 'monsters', 'structures'] as const;
/** `stopped`: before the replay's end, because the engine refused a recorded order or ended the game. */
export const PLAYBACK_STATUSES = ['playing', 'finished', 'stopped'] as const;
export type PlaybackStatus = (typeof PLAYBACK_STATUSES)[number];
export const EVENT_KINDS = ['kill', 'structure', 'monster', 'inhibitor back', 'over'] as const;

const NOBODY = 255;
const PROJECTILE_SOURCES = [null, 'caster', 'siege', 'tower', 'champion'] as const;

/**
 * Names one unit for a whole game. `id` is the serial of a minion or a monster, the slot of a structure or
 * a champion. Monsters belong to neither team.
 */
export type UnitId =
  | { kind: 'minion' | 'structure' | 'champion'; team: Team; id: number }
  | { kind: 'monster'; team: null; id: number };

export function unitKey(unit: UnitId): string {
  return `${unit.kind}:${unit.team}:${unit.id}`;
}

/** What every unit on the map has. HP in hundredths. */
export interface Unit {
  unit: UnitId;
  x: number;
  y: number;
  hp: number;
  maxHp: number;
  target: UnitId | null;
  /** Whether each team sees it, as of the engine's last look. A team always sees its own. */
  seenBy: readonly [boolean, boolean];
}

/** RiftChampionView in engine/rift/rift_view.hpp. Hundredths for HP, mana, gold and damage, sub-ticks for times. */
export interface Champion extends Unit {
  team: Team;
  slot: number;
  role: number;
  present: boolean;
  alive: boolean;
  level: number;
  destination: { x: number; y: number } | null;
  /** The next turn on its way around walls. */
  corner: { x: number; y: number } | null;
  mana: number;
  maxMana: number;
  attackDamage: number;
  armor: number;
  magicResist: number;
  abilityPower: number;
  orbDamage: number;
  orbRank: number;
  moveSpeed: number;
  attackRange: number;
  totalGold: number;
  spendableGold: number;
  xp: number;
  xpForNext: number;
  kills: number;
  deaths: number;
  assists: number;
  /** Minions it was credited with. Monsters are counted apart. */
  creepScore: number;
  order: (typeof ORDERS)[number];
  windupBeganAt: number;
  windupEndsAt: number;
  attackReadyAt: number;
  respawnAt: number;
  recallEndsAt: number;
  orbReadyAt: number;
  smiteReadyAt: number;
  wardReadyAt: number;
  soulReadyAt: number;
  blueUntil: number;
  redUntil: number;
  baronUntil: number;
  elderUntil: number;
  eyeUntil: number;
  revealedUntil: number;
  homeguardFrom: number;
  goldFrom: number[];
  damageTo: number[];
  damageTaken: number;
  healed: number;
  monsters: number;
  largeMonsters: number;
  epicMonsters: number;
  wardsPlaced: number;
  structures: number;
  items: number[];
  smites: number;
  wards: number;
}

export interface Minion extends Unit {
  team: Team;
  kind: MinionKind;
  lane: LaneNumber;
  windupEndsAt: number;
  strengthened: boolean;
}

export interface Structure extends Unit {
  team: Team;
  slot: number;
  kind: StructureKind;
  lane: LaneNumber | null;
  radius: number;
  alive: boolean;
  exposed: boolean;
  platesLost: number;
  ramp: number;
  windupEndsAt: number;
  /** Of a fallen inhibitor, otherwise 0. */
  backAt: number;
}

export interface Monster extends Unit {
  kind: MonsterKind;
  level: number;
  mood: (typeof MOODS)[number];
  element: Element;
  camp: number;
  large: boolean;
  radius: number;
}

export interface Camp {
  camp: number;
  x: number;
  y: number;
  kind: CampKind;
  /** The team whose jungle it is in, or null for the river. */
  side: Team | null;
  living: number;
  /** 0 while its monsters are there, and when they never come again. */
  spawnsAt: number;
  /** What each team knows. 0 for unknown. */
  knownSpawnAt: readonly [number, number];
  believedAlive: readonly [boolean, boolean];
  appeared: number;
}

export interface Ward {
  x: number;
  y: number;
  radius: number;
  expiresAt: number;
  team: Team;
  /** Whose it is, or null for the sight that a dead scuttler leaves. */
  champion: number | null;
}

export interface Projectile {
  x: number;
  y: number;
  team: Team;
  source: (typeof PROJECTILE_SOURCES)[number];
  target: UnitId | null;
}

export interface Area {
  x: number;
  y: number;
  radius: number;
  landsAt: number;
  damage: number;
  team: Team;
  champion: number;
}

/** Where `team` last saw champion `champion` of the other team. */
export interface Sighting {
  x: number;
  y: number;
  at: number;
  team: Team;
  champion: number;
}

export interface Side {
  totalGold: number;
  kills: number;
  /** Slain, by element. */
  dragons: Array<{ element: Exclude<Element, null>; count: number }>;
  soul: Element;
  grubs: number;
  heralds: number;
  barons: number;
  elders: number;
  towersTaken: number;
}

export interface Game {
  tick: number;
  wavesStarted: number;
  nextWaveDue: number;
  dragonsSlain: number;
  /** 0 while the game runs, 1 + the team that won, or 3 when both Nexus fell in one tick. */
  winner: number;
  failure: number;
  riftElement: Element;
  pitStage: (typeof PIT_STAGES)[number];
  sides: readonly [Side, Side];
}

/** Everything the page reads of one tick. */
export interface Frame {
  game: Game;
  champions: Champion[];
  minions: Minion[];
  structures: Structure[];
  monsters: Monster[];
  camps: Camp[];
  wards: Ward[];
  projectiles: Projectile[];
  areas: Area[];
  sightings: Sighting[];
}

export interface RiftEvent {
  tick: number;
  x: number;
  y: number;
  kind: (typeof EVENT_KINDS)[number];
  /** The team that did it. Null only for a game that both teams won in one tick. */
  team: Team | null;
  /** The champion that died, a structure's slot or a MONSTER_KINDS index, by `kind`. */
  subject: number;
  actor: number | null;
  element: Element;
}

export interface Point {
  x: number;
  y: number;
}

/** What never changes during a game. */
export interface RiftMap {
  /** Cells along a side of the square. */
  side: number;
  /** Units along a side of a cell. */
  cell: number;
  /** 0 open, 1 wall, 2 river, 3 brush, the bottom row first. */
  ground: Uint8Array;
  /** The patch of brush of each cell, 0 outside brush. */
  brush: Uint8Array;
  /** By [team][lane]. */
  paths: Point[][][];
  fountains: readonly [Point, Point];
  /** Every value of the replay's rules by its key. */
  rules: Map<string, number>;
}

/** Cells of 1 where a team would see an enemy champion, the bottom row first. */
export interface Sight {
  side: number;
  cells: Uint8Array;
}

interface Exports {
  memory: WebAssembly.Memory;
  _initialize(): void;
  rift_input(size: number): number;
  rift_output(): number;
  rift_output_size(): number;
  rift_mechanics_version(): number;
  rift_ticks_per_second(): number;
  rift_subticks_per_tick(): number;
  rift_open_replay(): number;
  rift_is_open(): number;
  rift_step(ticks: number): number;
  rift_seek(tick: number, most: number): number;
  rift_scan(ticks: number): number;
  rift_tick(): number;
  rift_replay_ticks(): number;
  rift_playback_status(): number;
  rift_scan_status(): number;
  rift_mismatch_tick(): number;
  rift_digest(): number;
  rift_collect(): number;
  rift_record_count(kind: number): number;
  rift_records(kind: number): number;
  rift_record_size(kind: number): number;
  rift_map_side(): number;
  rift_map_cell(): number;
  rift_ground(): number;
  rift_brush(): number;
  rift_path_points(team: number, lane: number): number;
  rift_path(team: number, lane: number): number;
  rift_fountain(team: number): number;
  rift_sight_side(): number;
  rift_sight(team: number): number;
  rift_rule_count(): number;
  rift_rule_key(index: number): number;
  rift_rule_value(index: number): number;
}

/** Reads one record field after field, in the order in which rift_view.hpp declares them. */
class Reader {
  constructor(
    private readonly view: DataView,
    private at: number,
  ) {}

  f32(): number {
    this.at += 4;
    return this.view.getFloat32(this.at - 4, true);
  }
  i32(): number {
    this.at += 4;
    return this.view.getInt32(this.at - 4, true);
  }
  u32(): number {
    this.at += 4;
    return this.view.getUint32(this.at - 4, true);
  }
  u16(): number {
    this.at += 2;
    return this.view.getUint16(this.at - 2, true);
  }
  u8(): number {
    this.at += 1;
    return this.view.getUint8(this.at - 1);
  }
  team(): Team {
    return this.u8() as Team;
  }
  flag(): boolean {
    return this.u8() === 1;
  }
  many<T>(count: number, read: () => T): T[] {
    return Array.from({ length: count }, read);
  }
}

function other(team: Team): Team {
  return team === 0 ? 1 : 0;
}

/** What a unit of `team` aims at, from the numbers of an EntityRef. */
function targetOf(team: Team, kind: number, serial: number, slot: number): UnitId | null {
  switch (kind) {
    case 1:
      return { kind: 'minion', team: other(team), id: serial };
    case 2:
      return { kind: 'structure', team: other(team), id: slot };
    case 3:
      return { kind: 'champion', team: other(team), id: slot };
    case 4:
      return { kind: 'monster', team: null, id: serial };
    default:
      return null;
  }
}

function seenBy(bits: number, own: Team | null): readonly [boolean, boolean] {
  return [own === 0 || (bits & 1) !== 0, own === 1 || (bits & 2) !== 0];
}

function readGame(r: Reader): Game {
  const [tick, wavesStarted, nextWaveDue, dragonsSlain] = [r.u32(), r.u32(), r.u32(), r.u32()];
  const [winner, failure, element, stage] = [r.u8(), r.u8(), r.u8(), r.u8()];
  const side = (): Side => {
    const [totalGold, kills] = [r.i32(), r.u32()];
    const dragons = r.many(ELEMENTS.length, () => r.u8());
    return {
      totalGold,
      kills,
      dragons: dragons.flatMap((count, index) => (index === 0 || count === 0 ? [] : [{ element: ELEMENTS[index]!, count }])),
      soul: ELEMENTS[r.u8()],
      grubs: r.u8(),
      heralds: r.u8(),
      barons: r.u8(),
      elders: r.u8(),
      towersTaken: r.u8(),
    };
  };
  return {
    tick,
    wavesStarted,
    nextWaveDue,
    dragonsSlain,
    winner,
    failure,
    riftElement: ELEMENTS[element],
    pitStage: PIT_STAGES[stage],
    sides: [side(), side()],
  };
}

function readChampion(r: Reader): Champion {
  const at = { x: r.f32(), y: r.f32() };
  const destination = { x: r.f32(), y: r.f32() };
  const corner = { x: r.f32(), y: r.f32() };
  const numbers = {
    hp: r.i32(),
    maxHp: r.i32(),
    mana: r.i32(),
    maxMana: r.i32(),
    attackDamage: r.i32(),
    armor: r.i32(),
    magicResist: r.i32(),
    abilityPower: r.i32(),
    orbDamage: r.i32(),
    moveSpeed: r.i32(),
    attackRange: r.i32(),
    totalGold: r.i32(),
    spendableGold: r.i32(),
    xp: r.i32(),
    xpForNext: r.i32(),
    kills: r.u32(),
    deaths: r.u32(),
    assists: r.u32(),
    creepScore: r.u32(),
  };
  const targetSerial = r.u32();
  const times = {
    attackReadyAt: r.u32(),
    windupBeganAt: r.u32(),
    windupEndsAt: r.u32(),
    respawnAt: r.u32(),
    recallEndsAt: r.u32(),
    orbReadyAt: r.u32(),
    smiteReadyAt: r.u32(),
    wardReadyAt: r.u32(),
    soulReadyAt: r.u32(),
    blueUntil: r.u32(),
    redUntil: r.u32(),
    baronUntil: r.u32(),
    elderUntil: r.u32(),
    eyeUntil: r.u32(),
    revealedUntil: r.u32(),
    homeguardFrom: r.u32(),
  };
  const ledger = {
    goldFrom: r.many(GOLD_SOURCES.length, () => r.i32()),
    damageTo: r.many(DAMAGE_TARGETS.length, () => r.i32()),
    damageTaken: r.i32(),
    healed: r.i32(),
    monsters: r.u32(),
    largeMonsters: r.u32(),
    epicMonsters: r.u32(),
    wardsPlaced: r.u32(),
    structures: r.u32(),
    items: r.many(36, () => r.u8()),
  };
  const [team, slot, role, present, alive, level] = [r.team(), r.u8(), r.u8(), r.flag(), r.flag(), r.u8()];
  const order = ORDERS[r.u8()];
  r.u8(); // the action, which windupEndsAt tells as well
  const [targetKind, targetSlot, orbRank, smites, wards, onWay, seen] = [r.u8(), r.u8(), r.u8(), r.u8(), r.u8(), r.flag(), r.u8()];
  return {
    unit: { kind: 'champion', team, id: slot },
    ...at,
    ...numbers,
    ...times,
    ...ledger,
    team,
    slot,
    role,
    present,
    alive,
    level,
    order,
    destination: order === 'move' ? destination : null,
    corner: onWay ? corner : null,
    target: targetOf(team, targetKind, targetSerial, targetSlot),
    orbRank,
    smites,
    wards,
    seenBy: seenBy(seen, team),
  };
}

function readMinion(r: Reader): Minion {
  const [x, y, serial, hp, maxHp, targetSerial, windupEndsAt] = [r.f32(), r.f32(), r.u32(), r.i32(), r.i32(), r.u32(), r.u32()];
  const [team, kind, lane] = [r.team(), MINION_KINDS[r.u8()], r.u8() as LaneNumber];
  r.u8(); // the action
  const target = targetOf(team, r.u8(), targetSerial, r.u8());
  return { unit: { kind: 'minion', team, id: serial }, x, y, hp, maxHp, windupEndsAt, team, kind, lane, target, strengthened: r.flag(), seenBy: seenBy(r.u8(), team) };
}

function readStructure(r: Reader): Structure {
  const [x, y, radius, hp, maxHp, targetSerial, windupEndsAt, backAt] = [r.f32(), r.f32(), r.f32(), r.i32(), r.i32(), r.u32(), r.u32(), r.u32()];
  const [team, slot, kind, lane, alive, exposed, platesLost] = [r.team(), r.u8(), STRUCTURE_KINDS[r.u8()], r.u8(), r.flag(), r.flag(), r.u8()];
  return {
    unit: { kind: 'structure', team, id: slot },
    x,
    y,
    radius,
    hp,
    maxHp,
    windupEndsAt,
    backAt,
    team,
    slot,
    kind,
    lane: lane === NOBODY ? null : (lane as LaneNumber),
    alive,
    exposed,
    platesLost,
    target: targetOf(team, r.u8(), targetSerial, r.u8()),
    ramp: r.u8(),
    seenBy: [true, true],
  };
}

function readMonster(r: Reader): Monster {
  const [x, y, radius, serial, hp, maxHp] = [r.f32(), r.f32(), r.f32(), r.u32(), r.i32(), r.i32()];
  const [kind, level, mood, element] = [MONSTER_KINDS[r.u8()], r.u8(), MOODS[r.u8()], ELEMENTS[r.u8()]];
  const [targetTeam, targetChampion, camp, large, seen] = [r.u8(), r.u8(), r.u8(), r.flag(), r.u8()];
  return {
    unit: { kind: 'monster', team: null, id: serial },
    x,
    y,
    radius,
    hp,
    maxHp,
    kind,
    level,
    mood,
    element,
    camp,
    large,
    target: targetTeam === NOBODY ? null : { kind: 'champion', team: targetTeam as Team, id: targetChampion },
    seenBy: seenBy(seen, null),
  };
}

function readCamp(r: Reader): Camp {
  const [x, y, spawnsAt] = [r.f32(), r.f32(), r.u32()];
  const knownSpawnAt = [r.u32(), r.u32()] as const;
  const believedAlive = [r.flag(), r.flag()] as const;
  const [appeared, camp, kind, side, living] = [r.u16(), r.u8(), CAMP_KINDS[r.u8()], r.u8(), r.u8()];
  return { x, y, spawnsAt, knownSpawnAt, believedAlive, appeared, camp, kind, side: side > 1 ? null : (side as Team), living };
}

function readWard(r: Reader): Ward {
  const [x, y, radius, expiresAt, team, champion] = [r.f32(), r.f32(), r.f32(), r.u32(), r.team(), r.u8()];
  return { x, y, radius, expiresAt, team, champion: champion === NOBODY ? null : champion };
}

function readProjectile(r: Reader): Projectile {
  const [x, y, targetSerial, team, source] = [r.f32(), r.f32(), r.u32(), r.team(), PROJECTILE_SOURCES[r.u8()]];
  return { x, y, team, source, target: targetOf(team, r.u8(), targetSerial, r.u8()) };
}

function readArea(r: Reader): Area {
  return { x: r.f32(), y: r.f32(), radius: r.f32(), landsAt: r.u32(), damage: r.i32(), team: r.team(), champion: r.u8() };
}

function readSighting(r: Reader): Sighting {
  return { x: r.f32(), y: r.f32(), at: r.u32(), team: r.team(), champion: r.u8() };
}

function readEvent(r: Reader): RiftEvent {
  const [tick, x, y, kind, team, subject, actor, element] = [r.u32(), r.f32(), r.f32(), EVENT_KINDS[r.u8()], r.u8(), r.u8(), r.u8(), ELEMENTS[r.u8()]];
  return { tick, x, y, kind, team: team > 1 ? null : (team as Team), subject, actor: actor === NOBODY ? null : actor, element };
}

// RecordKind of rift_exports.cpp: the place in this list is the number. `bytes` is the record's size.
const RECORDS = {
  game: { kind: 0, bytes: 60, read: readGame },
  champion: { kind: 1, bytes: 260, read: readChampion },
  minion: { kind: 2, bytes: 36, read: readMinion },
  structure: { kind: 3, bytes: 44, read: readStructure },
  monster: { kind: 4, bytes: 36, read: readMonster },
  camp: { kind: 5, bytes: 28, read: readCamp },
  ward: { kind: 6, bytes: 20, read: readWard },
  projectile: { kind: 7, bytes: 16, read: readProjectile },
  area: { kind: 8, bytes: 24, read: readArea },
  sighting: { kind: 9, bytes: 16, read: readSighting },
  event: { kind: 10, bytes: 20, read: readEvent },
} as const;

export class RiftEngine {
  readonly mechanicsVersion: number;
  readonly ticksPerSecond: number;
  readonly subticksPerTick: number;

  private constructor(private readonly x: Exports) {
    this.mechanicsVersion = x.rift_mechanics_version();
    this.ticksPerSecond = x.rift_ticks_per_second();
    this.subticksPerTick = x.rift_subticks_per_tick();
  }

  static async load(wasm: BufferSource): Promise<RiftEngine> {
    let exports: Exports | null = null;
    const { instance } = await WebAssembly.instantiate(wasm, hostImports(() => exports!.memory));
    exports = instance.exports as unknown as Exports;
    exports._initialize();
    for (const [name, record] of Object.entries(RECORDS)) {
      const actual = exports.rift_record_size(record.kind);
      if (actual !== record.bytes) {
        throw new Error(
          `the engine module writes ${name} records of ${actual} bytes and this page reads ${record.bytes}: the module and the page are from different builds`,
        );
      }
    }
    return new RiftEngine(exports);
  }

  /** Opens a replay file at tick 0. When it is refused, the replay that was open stays. */
  openReplay(bytes: Uint8Array): void {
    const at = this.x.rift_input(bytes.length);
    new Uint8Array(this.x.memory.buffer, at, bytes.length).set(bytes);
    this.check(this.x.rift_open_replay());
  }

  isOpen(): boolean {
    return this.x.rift_is_open() === 1;
  }

  /** Advances up to `ticks` ticks and returns how many were completed. */
  step(ticks: number): number {
    return this.x.rift_step(ticks);
  }

  /** Goes toward a tick, forward or back, playing at most `most` ticks. Returns the tick reached. */
  seek(tick: number, most: number): number {
    return this.x.rift_seek(tick, most);
  }

  /** Lets the second game, which finds the events, play up to `ticks` more ticks. Returns the tick it has reached. */
  scan(ticks: number): number {
    return this.x.rift_scan(ticks);
  }

  tick(): number {
    return this.x.rift_tick();
  }

  replayTicks(): number {
    return this.x.rift_replay_ticks();
  }

  playbackStatus(): PlaybackStatus {
    return PLAYBACK_STATUSES[this.x.rift_playback_status()];
  }

  /** The same for the scan, which passes every tick of the replay whatever the page shows. */
  scanStatus(): PlaybackStatus {
    return PLAYBACK_STATUSES[this.x.rift_scan_status()];
  }

  /**
   * The first tick at which this engine's game was found to differ from the recorded one, or null.
   * A null means that the recording is verified only once the scan has finished.
   */
  mismatchTick(): number | null {
    const tick = this.x.rift_mismatch_tick() >>> 0;
    return tick === 0xffffffff ? null : tick;
  }

  digestHex(): string {
    return Array.from(this.bytes(this.x.rift_digest(), 32), (byte) => byte.toString(16).padStart(2, '0')).join('');
  }

  frame(): Frame {
    this.check(this.x.rift_collect());
    return {
      game: this.records(RECORDS.game)[0],
      champions: this.records(RECORDS.champion),
      minions: this.records(RECORDS.minion),
      structures: this.records(RECORDS.structure),
      monsters: this.records(RECORDS.monster),
      camps: this.records(RECORDS.camp),
      wards: this.records(RECORDS.ward),
      projectiles: this.records(RECORDS.projectile),
      areas: this.records(RECORDS.area),
      sightings: this.records(RECORDS.sighting),
    };
  }

  /** Every event the scan has found, whatever tick is on show. */
  events(): RiftEvent[] {
    this.check(this.x.rift_collect());
    return this.records(RECORDS.event);
  }

  sight(team: Team): Sight {
    const side = this.x.rift_sight_side();
    return { side, cells: this.bytes(this.x.rift_sight(team), side * side) };
  }

  map(): RiftMap {
    const side = this.x.rift_map_side();
    const points = (at: number, count: number): Point[] => {
      const view = new DataView(this.x.memory.buffer, at, count * 8);
      return Array.from({ length: count }, (_, i) => ({ x: view.getFloat32(i * 8, true), y: view.getFloat32(i * 8 + 4, true) }));
    };
    return {
      side,
      cell: this.x.rift_map_cell(),
      ground: this.bytes(this.x.rift_ground(), side * side),
      brush: this.bytes(this.x.rift_brush(), side * side),
      paths: [0, 1].map((team) => LANE_NAMES.map((_, lane) => points(this.x.rift_path(team, lane), this.x.rift_path_points(team, lane)))),
      fountains: [points(this.x.rift_fountain(0), 1)[0], points(this.x.rift_fountain(1), 1)[0]],
      rules: this.rules(),
    };
  }

  private rules(): Map<string, number> {
    const rules = new Map<string, number>();
    const count = this.x.rift_rule_count();
    for (let index = 0; index < count; index += 1) {
      this.check(this.x.rift_rule_key(index));
      rules.set(this.outputText(), this.x.rift_rule_value(index));
    }
    return rules;
  }

  private records<T>(record: { kind: number; bytes: number; read(r: Reader): T }): T[] {
    const count = this.x.rift_record_count(record.kind);
    const view = new DataView(this.x.memory.buffer, this.x.rift_records(record.kind), count * record.bytes);
    return Array.from({ length: count }, (_, i) => record.read(new Reader(view, i * record.bytes)));
  }

  private bytes(at: number, length: number): Uint8Array {
    return new Uint8Array(this.x.memory.buffer, at, length).slice();
  }

  private outputText(): string {
    return new TextDecoder().decode(this.bytes(this.x.rift_output(), this.x.rift_output_size()));
  }

  private check(ok: number): void {
    if (ok === 0) {
      throw new Error(this.outputText());
    }
  }
}
