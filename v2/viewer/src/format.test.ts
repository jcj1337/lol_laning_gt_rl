import { describe, expect, it } from 'vitest';
import { clock } from './format';

describe('the game clock', () => {
  it('shows whole seconds of game time as m:ss', () => {
    expect(clock(0, 30)).toBe('0:00');
    expect(clock(899, 30)).toBe('0:29');
    expect(clock(1620, 30)).toBe('0:54');
    expect(clock(18_300, 30)).toBe('10:10');
  });
});
