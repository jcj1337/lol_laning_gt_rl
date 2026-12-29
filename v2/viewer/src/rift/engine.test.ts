import { beforeAll, describe, expect, it } from 'vitest';
import { ROLES, RiftEngine } from './engine';
import { encodeReplay, KILL_BEGINS_AT, LENGTH, recordStory, wasm, type ReplayParts } from './testReplay';

let engine: RiftEngine;
let story: ReplayParts;

beforeAll(async () => {
  engine = await RiftEngine.load(wasm);
  story = recordStory(engine);
});

describe('the full map in WebAssembly', () => {
  it('plays a replay to its end and verifies it', () => {
    engine.openReplay(encodeReplay(story));
    expect(engine.replayTicks()).toBe(LENGTH);
    expect(engine.playbackStatus()).toBe('playing');
    expect(engine.step(10 * LENGTH)).toBe(LENGTH);
    expect(engine.playbackStatus()).toBe('finished');
    expect(engine.mismatchTick()).toBeNull();
    expect(engine.digestHex()).toBe(story.digests.at(-1));
  });

  it('plays past a digest that does not match and says where it was', () => {
    const wrong = story.digests.map((digest, i) => (i === 1 ? '11'.repeat(32) : digest));
    engine.openReplay(encodeReplay({ ...story, digests: wrong }));
    engine.step(599);
    expect(engine.mismatchTick()).toBeNull();
    engine.step(1);
    expect(engine.mismatchTick()).toBe(600);
    engine.step(LENGTH);
    expect(engine.tick()).toBe(LENGTH);
    expect(engine.playbackStatus()).toBe('finished');
    expect(engine.mismatchTick()).toBe(600);
  });

  it('checks the final digest as well', () => {
    engine.openReplay(encodeReplay({ ...story, digests: [...story.digests.slice(0, -1), '11'.repeat(32)] }));
    engine.scan(LENGTH);
    expect(engine.scanStatus()).toBe('finished');
    expect(engine.mismatchTick()).toBe(LENGTH);
  });

  it('stops where the engine refuses a recorded order', () => {
    const commands = [{ tick: 40, tag: 'placeChampion', team: 0, champion: 0, x: 1e6, y: 0 } as const];
    engine.openReplay(encodeReplay({ ...story, commands }));
    expect(engine.step(LENGTH)).toBe(40);
    expect(engine.playbackStatus()).toBe('stopped');
    expect(engine.mismatchTick()).toBe(40);
  });

  it('refuses bytes that are no replay and keeps the open one', () => {
    engine.openReplay(encodeReplay(story));
    engine.step(10);
    expect(() => engine.openReplay(new Uint8Array(200))).toThrow('not a replay of the full map');
    expect(() => engine.openReplay(encodeReplay(story).slice(0, -1))).toThrow('truncated');
    expect(engine.tick()).toBe(10);
  });

  it('gives the same state at a tick, whichever way it was reached', () => {
    engine.openReplay(encodeReplay(story));
    const at = new Map<number, string>();
    for (const tick of [0, 1, 299, 300, 301, 650]) {
      engine.step(tick - engine.tick());
      at.set(tick, engine.digestHex());
    }
    expect(new Set(at.values()).size).toBe(at.size);
    engine.scan(LENGTH);
    for (const tick of [301, 0, 650, 299, 1, 300]) {
      expect(engine.seek(tick, LENGTH)).toBe(tick);
      expect(engine.digestHex()).toBe(at.get(tick));
    }
  });

  it('goes toward a far tick in parts', () => {
    engine.openReplay(encodeReplay(story));
    expect(engine.seek(700, 250)).toBe(250);
    expect(engine.seek(700, 250)).toBe(500);
    expect(engine.seek(700, 250)).toBe(700);
    // The snapshot of tick 600 is there now.
    expect(engine.seek(0, 0)).toBe(0);
    expect(engine.seek(700, 0)).toBe(600);
    expect(engine.seek(10 * LENGTH, LENGTH)).toBe(LENGTH);
  });

  it('decodes the units of a new game', () => {
    engine.openReplay(encodeReplay({ ...story, commands: [] }));
    const { champions, structures, minions, monsters, camps, game } = engine.frame();
    expect(champions.map((c) => ROLES[c.role])).toEqual([...ROLES, ...ROLES]);
    for (const c of champions) {
      expect(c).toMatchObject({ alive: true, level: 1, order: 'none', target: null, destination: null, kills: 0, wards: 1 });
      expect(c.hp).toBe(c.maxHp);
      expect(Math.sign(c.x)).toBe(c.team === 0 ? -1 : 1);
    }
    expect(structures).toHaveLength(30);
    expect(structures.filter((s) => s.kind === 'nexus').map((s) => [s.team, s.lane])).toEqual([
      [0, null],
      [1, null],
    ]);
    expect(structures.filter((s) => s.exposed)).toHaveLength(6);
    expect(minions).toEqual([]);
    expect(monsters).toEqual([]);
    expect(camps.length).toBeGreaterThan(12);
    expect(game).toMatchObject({ tick: 0, winner: 0, failure: 0, dragonsSlain: 0 });
  });

  it('decodes a fight: the target, the kill, the fallen tower and the ward', () => {
    engine.openReplay(encodeReplay(story));
    engine.step(KILL_BEGINS_AT + 1);
    const attacker = engine.frame().champions[2];
    expect(attacker).toMatchObject({ order: 'attack', target: { kind: 'champion', team: 1, id: 2 } });
    engine.step(LENGTH);
    const { champions, structures, wards, game } = engine.frame();
    expect(champions[2]).toMatchObject({ kills: 1, deaths: 0, wardsPlaced: 1 });
    expect(champions[7]).toMatchObject({ kills: 0, deaths: 1 });
    expect(game.sides.map((s) => s.kills)).toEqual([1, 0]);
    expect(structures.filter((s) => !s.alive).map((s) => [s.team, s.slot, s.kind, s.lane])).toEqual([[1, 3, 'outer', 1]]);
    expect(wards).toMatchObject([{ x: -300, y: -300, team: 0, champion: 2 }]);
  });

  it('finds the events of the whole replay while the game on show stands still', () => {
    engine.openReplay(encodeReplay(story));
    expect(engine.events()).toEqual([]);
    while (engine.scanStatus() === 'playing') {
      engine.scan(40);
    }
    expect(engine.tick()).toBe(0);
    const events = engine.events();
    expect(events.map((e) => [e.kind, e.team, e.subject, e.actor])).toEqual([
      ['kill', 0, 2, 2],
      ['structure', 0, 3, null],
    ]);
    expect(events[0].tick).toBeGreaterThan(KILL_BEGINS_AT);
    expect(events[1].tick).toBe(101);
  });

  it('gives a map that both teams share by turning it around the middle', () => {
    engine.openReplay(encodeReplay(story));
    const map = engine.map();
    expect(map.ground).toHaveLength(map.side * map.side);
    expect(new Set(map.ground)).toEqual(new Set([0, 1, 2, 3]));
    expect(map.brush.every((patch, i) => patch > 0 === (map.ground[i] === 3))).toBe(true);
    const [own, other] = map.fountains;
    expect([own.x, own.y]).toEqual([-other.x, -other.y]);
    for (const paths of map.paths) {
      expect(paths).toHaveLength(3);
      expect(paths.every((path) => path.length >= 2)).toBe(true);
    }
    expect(map.rules.get('champion.radius')).toBeGreaterThan(0);
    expect(map.rules.get('tower.attack_range')).toBeGreaterThan(0);
  });

  it('lights the ground around a champion for its own team only', () => {
    engine.openReplay(encodeReplay({ ...story, commands: [] }));
    engine.step(8);
    const at = (team: 0 | 1, p: { x: number; y: number }) => {
      const { side, cells } = engine.sight(team);
      const middle = (side - 1) / 2;
      return cells[(Math.round(p.y / 100) + middle) * side + Math.round(p.x / 100) + middle];
    };
    const { champions } = engine.frame();
    for (const c of champions) {
      expect([at(0, c), at(1, c)]).toEqual(c.team === 0 ? [1, 0] : [0, 1]);
      expect(c.seenBy).toEqual(c.team === 0 ? [true, false] : [false, true]);
    }
  });
});
