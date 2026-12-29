import type { Champion, Item } from './engine';

export function clock(tick: number, ticksPerSecond: number): string {
  const seconds = Math.floor(tick / ticksPerSecond);
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;
}

export function count(value: number): string {
  return value.toLocaleString('en-US');
}

/** What a champion owns, in words, such as "Doran's ring, 2 Amplifying tome". */
export function ownedItems(items: readonly Item[], champion: Champion): string {
  const owned = items.filter((item) => champion.items[item.index] > 0);
  return owned.length === 0 ? 'No items' : owned.map((item) => (champion.items[item.index] > 1 ? `${champion.items[item.index]} ${item.name}` : item.name)).join(', ');
}

/** Hit points from the engine's hundredths, with a decimal only when there is one. */
export function hitPoints(hundredths: number): string {
  return (hundredths / 100).toLocaleString('en-US', { maximumFractionDigits: 1 });
}

/** A lane distance or position in whole units, with a real minus sign. "none" for a value that does not exist. */
export function units(value: number): string {
  return Number.isNaN(value) ? 'none' : Math.round(value).toLocaleString('en-US').replace('-', '−');
}

export function seconds(value: number): string {
  return `${value.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })} s`;
}

export function failureText(failure: number, minionsPerTeam: number): string {
  switch (failure) {
    case 1:
      return `a team needed a minion and all of its ${minionsPerTeam} places were taken`;
    case 2:
      return 'the game reached the last tick the engine can count';
    case 3:
      return 'a team ran out of minion serial numbers';
    case 4:
      return 'an attack had to launch a shot and its team had no place left for one';
    default:
      return `the engine reported failure ${failure}`;
  }
}
