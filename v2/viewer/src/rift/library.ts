// The list of recorded games that the page offers: public/replays/rift/index.json, which the command
// that records the games writes beside them.
import type { Team, UnitId } from './engine';

export interface LibraryEntry {
  file: string;
  title: string;
  description: string;
  /** Where the page starts to play. */
  startTick: number;
  /** What the page shows first: a champion to follow, or a point of the map. */
  focus: { champion: UnitId } | { x: number; y: number } | null;
}

function readFocus(value: unknown, file: string): LibraryEntry['focus'] {
  if (value === undefined || value === null) {
    return null;
  }
  const focus = value as Record<string, unknown>;
  if (typeof focus.x === 'number' && typeof focus.y === 'number') {
    return { x: focus.x, y: focus.y };
  }
  if ((focus.team === 0 || focus.team === 1) && Number.isInteger(focus.champion) && Number(focus.champion) >= 0 && Number(focus.champion) < 5) {
    return { champion: { kind: 'champion', team: focus.team as Team, id: Number(focus.champion) } };
  }
  throw new Error(`the replay library's entry ${file} has a focus that is neither {x, y} nor {team, champion}`);
}

/** Reads index.json: a list of {file, title, description, start_tick?, focus?}, focus being {x, y} or {team, champion}. */
export function readLibrary(text: string): LibraryEntry[] {
  const list: unknown = JSON.parse(text);
  if (!Array.isArray(list)) {
    throw new Error('the replay library is not a list');
  }
  return list.map((item: Record<string, unknown>) => {
    if (typeof item.file !== 'string' || typeof item.title !== 'string') {
      throw new Error('an entry of the replay library has no file or no title');
    }
    return {
      file: item.file,
      title: item.title,
      description: typeof item.description === 'string' ? item.description : '',
      startTick: typeof item.start_tick === 'number' ? item.start_tick : 0,
      focus: readFocus(item.focus, item.file),
    };
  });
}
