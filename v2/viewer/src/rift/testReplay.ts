// A small full-map replay for the tests, written in the layout that v2/engine/rift/rift_replay.hpp describes.
// It carries the rules of v2/data, so no recorded file has to be kept in step with the engine.
import { readFileSync } from 'node:fs';
import type { RiftEngine, Team } from './engine';

const data = (name: string) => readFileSync(new URL(`../../../data/${name}`, import.meta.url));

export const wasm = readFileSync(new URL('../../public/lanesim.wasm', import.meta.url));

/** RiftTag and RefKind in the engine, as far as the tests need them. */
const TAGS = { move: 4, attack: 5, placeChampion: 8, placeWard: 12, setHp: 20, removeStructure: 23 } as const;
const CHAMPION = 3;

export interface TestCommand {
  tick: number;
  tag: keyof typeof TAGS;
  team: Team;
  champion?: number;
  x?: number;
  y?: number;
  /** The enemy champion that an attack names, or a structure's slot. */
  serial?: number;
  amount?: number;
}

export const LENGTH = 900;
export const KILL_BEGINS_AT = 30;
const MID = 2;

/** Two mid champions meet beside the middle, team 0's kills the other, and team 1 loses an outer tower. */
const STORY: readonly TestCommand[] = [
  { tick: 0, tag: 'placeChampion', team: 0, champion: MID, x: -300, y: -300 },
  { tick: 0, tag: 'placeChampion', team: 1, champion: MID, x: -50, y: -50 },
  { tick: 0, tag: 'move', team: 0, champion: 1, x: -4000, y: -4000 },
  { tick: 1, tag: 'setHp', team: 1, champion: MID, amount: 100 },
  { tick: 1, tag: 'placeWard', team: 0, champion: MID, x: -300, y: -300 },
  { tick: KILL_BEGINS_AT, tag: 'attack', team: 0, champion: MID, serial: MID },
  { tick: 100, tag: 'removeStructure', team: 1, serial: 3 },
];

export interface ReplayParts {
  mechanicsVersion: number;
  tickCount: number;
  digestInterval: number;
  /** In hex: one for every `digestInterval` ticks, then the final one. */
  digests: readonly string[];
  commands?: readonly TestCommand[];
}

export function encodeReplay({ mechanicsVersion, tickCount, digestInterval, digests, commands = STORY }: ReplayParts): Uint8Array {
  const texts = ['ruleset.toml', 'rift/rules.toml', 'rift/map.toml', 'rift/terrain.txt'].map(data).concat(Buffer.alloc(0));
  const u32 = (...values: number[]) => Buffer.from(new Uint32Array(values).buffer);
  const [format, seedLow, seedHigh, outcome] = [1, 1, 0, 0];
  const header = u32(format, mechanicsVersion, seedLow, seedHigh, tickCount, outcome, digestInterval, ...texts.map((t) => t.length), commands.length, digests.length - 1);
  const orders = commands.map((c) =>
    Buffer.concat([
      u32(c.tick),
      Buffer.from([TAGS[c.tag], c.team, c.champion ?? 0, c.tag === 'attack' ? CHAMPION : 0]),
      Buffer.from(new Float32Array([c.x ?? 0, c.y ?? 0]).buffer),
      u32(c.serial ?? 0),
      Buffer.from(new Int32Array([c.amount ?? 0]).buffer),
    ]),
  );
  return new Uint8Array(Buffer.concat([Buffer.from('RFTR'), header, ...texts, ...orders, ...digests.map((d) => Buffer.from(d, 'hex'))]));
}

const NO_DIGEST = '00'.repeat(32);

/** The story with the digests that this engine gives, so that it verifies itself. */
export function recordStory(engine: RiftEngine, digestInterval = 300): ReplayParts {
  const { mechanicsVersion } = engine;
  const unchecked = { mechanicsVersion, tickCount: LENGTH, digestInterval: LENGTH + 1, digests: [NO_DIGEST] };
  engine.openReplay(encodeReplay(unchecked));
  const digests: string[] = [];
  for (let tick = digestInterval; tick <= LENGTH; tick += digestInterval) {
    engine.step(digestInterval);
    digests.push(engine.digestHex());
  }
  engine.step(LENGTH);
  return { mechanicsVersion, tickCount: LENGTH, digestInterval, digests: [...digests, engine.digestHex()] };
}
