import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { Engine, type Minion, type Team } from './engine';
import { blend, positionsOf } from './interpolate';
import { Simulation } from './sim';

const wasm = readFileSync(new URL('../public/lanesim.wasm', import.meta.url));
const ruleset = readFileSync(new URL('../public/ruleset.toml', import.meta.url), 'utf8');

async function liveGame(): Promise<Engine> {
  const engine = await Engine.load(wasm);
  engine.start(ruleset);
  return engine;
}

function first(minions: Minion[], team: Team): Minion {
  return minions.filter((m) => m.team === team).reduce((a, b) => (a.serial < b.serial ? a : b));
}

function playToEnd(engine: Engine): void {
  while (engine.playbackStatus() === 'playing') {
    expect(engine.step(1000)).toBeGreaterThan(0);
  }
}

describe('the engine in WebAssembly', () => {
  it('starts at tick 0 and steps to the tick asked for', async () => {
    const engine = await liveGame();
    expect(engine.mode()).toBe('live');
    expect(engine.tick()).toBe(0);
    expect(engine.step(450)).toBe(450);
    expect(engine.tick()).toBe(450);
    expect(engine.minions()).toEqual([]);
    expect(engine.digestHex()).toMatch(/^[0-9a-f]{64}$/);
  });

  it('reports the ruleset it was started with', async () => {
    const engine = await liveGame();
    const rules = engine.rules();
    expect(rules.get('lane.half_width')).toBe(600);
    expect(rules.get('minion.siege_radius')).toBe(65);
    expect(rules.size).toBe(19);
  });

  it('brings the first minion of each team to the midpoint after 1,620 ticks', async () => {
    const engine = await liveGame();
    engine.step(1620);
    const minions = engine.minions();
    const left = first(minions, 0);
    const right = first(minions, 1);
    expect(Math.abs(left.x)).toBeLessThan(12);
    expect(Math.abs(right.x)).toBeLessThan(12);
    expect(left.x * right.x).toBeLessThanOrEqual(0);
    expect(engine.wavesStarted()).toBe(1);
  });

  it('turns an engine error into a thrown Error with the engine message', async () => {
    const engine = await liveGame();
    expect(() => engine.placeMinion(0, 0, 1e9, 0)).toThrow('outside the lane');
    expect(() => engine.start('not a ruleset')).toThrow();
    expect(() => engine.openReplay(new Uint8Array([1, 2, 3]))).toThrow();
  });

  it('plays a saved replay to "finished"', async () => {
    const engine = await liveGame();
    engine.step(1000);
    engine.placeMinion(1, 2, -300, 150);
    engine.step(800);
    const digest = engine.digestHex();
    const replay = engine.saveReplay();

    engine.openReplay(replay);
    expect(engine.mode()).toBe('playback');
    expect(engine.replayTicks()).toBe(1800);
    expect(engine.tick()).toBe(0);
    playToEnd(engine);
    expect(engine.playbackStatus()).toBe('finished');
    expect(engine.tick()).toBe(1800);
    expect(engine.digestHex()).toBe(digest);
  });

  it('plays a replay with a changed final digest to "diverged"', async () => {
    const engine = await liveGame();
    engine.step(1800);
    const replay = engine.saveReplay();
    replay[replay.length - 7] ^= 0x01;

    engine.openReplay(replay);
    playToEnd(engine);
    expect(engine.playbackStatus()).toBe('diverged');
  });

  it('fails the game when a team needs a 49th minion', async () => {
    const engine = await liveGame();
    expect(engine.minionsPerTeam).toBe(48);
    for (let i = 0; i < 49; i += 1) {
      engine.placeMinion(0, 0, -4000 + i * 10, 0);
    }
    expect(engine.step(1)).toBe(0);
    expect(engine.failure()).toBe(1);
  });
});

describe('interpolation', () => {
  const at = (serial: number, x: number): Minion => ({ x, y: 0, serial, team: 0, kind: 0 });

  it('draws a minion part of the way from its previous position', () => {
    const [drawn] = blend(positionsOf([at(7, 100)]), [at(7, 110)], 0.25);
    expect(drawn.x).toBeCloseTo(102.5);
  });

  it('never blends two different serials, even in the same slot', () => {
    const [drawn] = blend(positionsOf([at(7, 8000)]), [at(8, -8400)], 0.5);
    expect(drawn).toEqual(at(8, -8400));
  });

  it('keeps the serials of the two teams apart', () => {
    const other: Minion = { x: 500, y: 0, serial: 7, team: 1, kind: 0 };
    const [drawn] = blend(positionsOf([at(7, -500)]), [other], 0.5);
    expect(drawn).toEqual(other);
  });
});

describe('the simulation loop', () => {
  async function simulation(): Promise<Simulation> {
    return new Simulation(await Engine.load(wasm), ruleset);
  }

  it('runs whole ticks from accumulated time and keeps the remainder', async () => {
    const sim = await simulation();
    sim.advance(100);
    expect(sim.getStatus().tick).toBe(3);
    sim.advance(100);
    expect(sim.getStatus().tick).toBe(6);
  });

  it('interpolates while running and shows the true tick when paused', async () => {
    const sim = await simulation();
    sim.runTicks(1000);
    const before = sim.frame().minions[0].x;
    sim.advance(50);
    expect(sim.getStatus().tick).toBe(1001);
    const moving = sim.frame().minions[0].x;
    expect(moving).toBeGreaterThan(before);
    sim.setRunning(false);
    const settled = sim.frame().minions[0].x;
    expect(settled).toBeGreaterThan(moving);
    expect(settled).toBe(sim.engine.minions()[0].x);
  });

  it('steps one tick at a time only while paused', async () => {
    const sim = await simulation();
    sim.stepOnce();
    expect(sim.getStatus().tick).toBe(0);
    sim.setRunning(false);
    sim.stepOnce();
    sim.stepOnce();
    expect(sim.getStatus().tick).toBe(2);
  });

  it('refuses a placement for a full team and stops when the engine fails', async () => {
    const sim = await simulation();
    sim.setRunning(false);
    sim.runTicks(880);
    for (let i = 0; i < 48; i += 1) {
      sim.place({ team: 1, kind: 1, x: i * 20, y: 0 });
    }
    expect(sim.getStatus().minions).toEqual([0, 48]);
    expect(sim.placeBlocked(1)).toContain('full');
    expect(sim.placeBlocked(0)).toBeNull();
    sim.stepOnce();
    expect(sim.getStatus().minions).toEqual([0, 48]);
    expect(sim.getStatus().failure).toBe(0);

    // The first wave spawns at tick 900 into a team that has no free slot.
    sim.runTicks(30);
    const status = sim.getStatus();
    expect(status.failure).toBe(1);
    expect(status.ended).toBe(true);
    sim.restart();
    expect(sim.getStatus()).toMatchObject({ tick: 0, failure: 0, ended: false, running: true });
  });

  it('plays a replay back, stops at its end, and keeps the session when a file is refused', async () => {
    const sim = await simulation();
    sim.runTicks(1200);
    const replay = sim.saveReplay();
    sim.openReplay(new Uint8Array([9, 9, 9]), 'broken.lsreplay');
    expect(sim.getStatus()).toMatchObject({ mode: 'live', tick: 1200 });
    expect(sim.getStatus().notice).toContain('broken.lsreplay');

    sim.openReplay(replay, 'game.lsreplay');
    expect(sim.getStatus()).toMatchObject({ mode: 'playback', tick: 0, replayTicks: 1200, running: true });
    sim.runTicks(5000);
    expect(sim.getStatus()).toMatchObject({ tick: 1200, playback: 'finished', ended: true, running: false });
    expect(sim.placeBlocked(0)).not.toBeNull();
  });
});
