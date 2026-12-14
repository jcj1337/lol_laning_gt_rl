export function clock(tick: number, ticksPerSecond: number): string {
  const seconds = Math.floor(tick / ticksPerSecond);
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;
}

export function count(value: number): string {
  return value.toLocaleString('en-US');
}

export function failureText(failure: number, minionsPerTeam: number): string {
  switch (failure) {
    case 1:
      return `a team needed a minion and all of its ${minionsPerTeam} places were taken`;
    case 2:
      return 'the game reached the last tick the engine can count';
    case 3:
      return 'a team ran out of minion serial numbers';
    default:
      return `the engine reported failure ${failure}`;
  }
}
