import { beforeAll, beforeEach, describe, expect, it } from 'vitest';
import { RiftEngine } from './engine';
import { Playback } from './playback';
import { encodeReplay, LENGTH, recordStory, wasm } from './testReplay';

let engine: RiftEngine;
let story: Uint8Array;
let playback: Playback;

beforeAll(async () => {
  engine = await RiftEngine.load(wasm);
  story = encodeReplay(recordStory(engine));
});

beforeEach(() => {
  playback = new Playback(engine);
  expect(playback.open(story, 'story')).toBe(true);
});

/** Display frames of `ms` each, until `done` holds. */
function until(done: () => boolean, ms = 16): void {
  for (let i = 0; i < 10_000 && !done(); i += 1) {
    playback.advance(ms);
  }
  expect(done()).toBe(true);
}

describe('the playback', () => {
  it('starts to play when a replay is opened, at the speed that is set', () => {
    expect(playback.getStatus()).toMatchObject({ name: 'story', tick: 0, length: LENGTH, running: true, speed: 1 });
    for (let i = 0; i < 10; i += 1) {
      playback.advance(100);
    }
    expect(playback.engine.tick()).toBe(30);
    playback.setSpeed(8);
    playback.advance(100);
    expect(playback.engine.tick()).toBe(54);
  });

  it('stops at the end and starts again from the beginning', () => {
    playback.setSpeed(64);
    until(() => !playback.getStatus().running, 100);
    expect(playback.getStatus()).toMatchObject({ tick: LENGTH, playback: 'finished' });
    playback.toggleRunning();
    expect(playback.getStatus()).toMatchObject({ tick: 0, running: true });
  });

  it('steps one tick on and one back, and pauses for it', () => {
    playback.seek(400);
    until(() => playback.getStatus().seeking === null);
    const here = playback.engine.digestHex();
    playback.stepOnce();
    expect(playback.getStatus()).toMatchObject({ tick: 401, running: false });
    playback.stepBack();
    expect(playback.getStatus()).toMatchObject({ tick: 400, running: false });
    expect(playback.engine.digestHex()).toBe(here);
  });

  it('keeps a seek inside the replay', () => {
    playback.seek(1e9);
    until(() => playback.getStatus().seeking === null);
    expect(playback.getStatus().tick).toBe(LENGTH);
    playback.skipSeconds(-1e6);
    until(() => playback.getStatus().seeking === null);
    expect(playback.getStatus().tick).toBe(0);
  });

  it('finds the events and the verdict while the game is paused', () => {
    playback.setRunning(false);
    until(() => playback.getStatus().scan === 'finished');
    expect(playback.getStatus()).toMatchObject({ tick: 0, scanned: LENGTH, mismatch: null });
    expect(playback.getStatus().events.map((e) => e.kind)).toEqual(['kill', 'structure']);
  });

  it('draws a unit between two ticks while running, and at its place while paused', () => {
    playback.seek(20);
    until(() => playback.getStatus().seeking === null);
    // One and a half ticks of 1/30 s.
    playback.advance(50);
    const jungler = playback.frame!.champions[1];
    const drawn = playback.drawnAt(jungler);
    const walked = Math.hypot(jungler.x - drawn.x, jungler.y - drawn.y);
    expect(walked).toBeGreaterThan(1);
    playback.setRunning(false);
    expect(playback.drawnAt(jungler)).toMatchObject({ x: jungler.x, y: jungler.y });
  });

  it('follows the selected unit through its death', () => {
    playback.select({ kind: 'champion', team: 1, id: 2 });
    expect(playback.getStatus().selected).toMatchObject({ alive: true });
    playback.seek(200);
    until(() => playback.getStatus().seeking === null);
    expect(playback.getStatus().selected).toMatchObject({ alive: false, deaths: 1 });
    playback.select({ kind: 'minion', team: 0, id: 999 });
    expect(playback.getStatus().selected).toBeNull();
  });

  it('keeps the open replay when a file is refused, and says why', () => {
    playback.advance(1000);
    const tick = playback.engine.tick();
    expect(tick).toBeGreaterThan(0);
    expect(playback.open(new Uint8Array(100), 'notes.txt')).toBe(false);
    expect(playback.getStatus()).toMatchObject({ name: 'story', tick });
    expect(playback.getStatus().notice).toContain('notes.txt could not be opened: not a replay of the full map');
  });
});
