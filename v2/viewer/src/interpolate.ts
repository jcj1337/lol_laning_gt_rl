import type { Minion } from './engine';

export interface Point {
  x: number;
  y: number;
}

export type Positions = Map<number, Point>;

// A serial is unique within its team and never reused, so (team, serial) names one minion for the whole game.
// Slots are reused, which is why nothing here is keyed by a minion's position in the list.
export function minionKey(team: number, serial: number): number {
  return team * 2 ** 32 + serial;
}

export function positionsOf(minions: readonly Minion[]): Positions {
  const positions: Positions = new Map();
  for (const m of minions) {
    positions.set(minionKey(m.team, m.serial), { x: m.x, y: m.y });
  }
  return positions;
}

/**
 * The minions of the current tick, drawn `alpha` of the way from where each one stood a tick earlier.
 * A minion that did not exist a tick earlier is drawn where it is.
 */
export function blend(previous: Positions | null, current: readonly Minion[], alpha: number): Minion[] {
  if (previous === null || alpha >= 1) {
    return current.slice();
  }
  return current.map((m) => {
    const from = previous.get(minionKey(m.team, m.serial));
    if (from === undefined) {
      return m;
    }
    return { ...m, x: from.x + (m.x - from.x) * alpha, y: from.y + (m.y - from.y) * alpha };
  });
}
