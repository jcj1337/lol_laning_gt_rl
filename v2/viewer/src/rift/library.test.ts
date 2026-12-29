import { describe, expect, it } from 'vitest';
import { readLibrary } from './library';
import { eventText, structureName } from './words';

describe('the replay library', () => {
  it('reads entries with and without the optional fields', () => {
    const text = JSON.stringify([
      { file: 'a.rift', title: 'A', description: 'the first' },
      { file: 'b.rift', title: 'B', description: '', start_tick: 900, focus: { x: 100, y: -200 } },
      { file: 'c.rift', title: 'C', description: '', focus: { team: 1, champion: 3 } },
    ]);
    expect(readLibrary(text)).toEqual([
      { file: 'a.rift', title: 'A', description: 'the first', startTick: 0, focus: null },
      { file: 'b.rift', title: 'B', description: '', startTick: 900, focus: { x: 100, y: -200 } },
      { file: 'c.rift', title: 'C', description: '', startTick: 0, focus: { champion: { kind: 'champion', team: 1, id: 3 } } },
    ]);
  });

  it('names what it cannot read', () => {
    expect(() => readLibrary('{}')).toThrow('not a list');
    expect(() => readLibrary('[{"title": "no file"}]')).toThrow('no file or no title');
    expect(() => readLibrary('[{"file": "a", "title": "A", "focus": {"team": 2, "champion": 0}}]')).toThrow('entry a has a focus');
  });
});

describe('the words of the page', () => {
  it('names structures by their slot', () => {
    expect([0, 4, 8, 9, 10, 12, 14].map(structureName)).toEqual([
      'top outer tower',
      'mid inner tower',
      'bot inhibitor tower',
      'Nexus tower, top side',
      'Nexus tower, bottom side',
      'mid inhibitor',
      'Nexus',
    ]);
  });

  it('tells an event', () => {
    const at = { tick: 0, x: 0, y: 0, element: null };
    expect(eventText({ ...at, kind: 'kill', team: 0, subject: 2, actor: 1 })).toBe('Team 0 jungle kills Team 1 mid');
    expect(eventText({ ...at, kind: 'kill', team: 1, subject: 4, actor: null })).toBe('Team 0 support dies');
    expect(eventText({ ...at, kind: 'monster', team: 1, subject: 10, actor: null, element: 'ocean' })).toBe('Team 1 takes Ocean dragon');
    expect(eventText({ ...at, kind: 'over', team: 0, subject: 0, actor: null })).toBe('Team 0 wins');
  });
});
