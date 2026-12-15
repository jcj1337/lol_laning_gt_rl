// The wave-position history of a run: where each team's front stood and how many minions it had, sampled at a
// fixed interval from tick 0. These are readouts of the engine's state. No rule is computed here.
import type { Minion } from './engine';
import type { Trace } from './scenario';

/** One sample every this many ticks. */
export const SAMPLE_TICKS = 15;

export interface WaveSample {
  /** The x of team 0's foremost living minion (the largest x), or NaN when it has none. */
  front0: number;
  /** The x of team 1's foremost living minion (the smallest x), or NaN when it has none. */
  front1: number;
  count0: number;
  count1: number;
}

export function waveSample(minions: readonly Minion[]): WaveSample {
  let front0 = Number.NaN;
  let front1 = Number.NaN;
  let count0 = 0;
  let count1 = 0;
  for (const m of minions) {
    if (m.team === 0) {
      count0 += 1;
      front0 = front0 > m.x ? front0 : m.x;
    } else {
      count1 += 1;
      front1 = front1 < m.x ? front1 : m.x;
    }
  }
  return { front0, front1, count0, count1 };
}

/**
 * The midpoint of the two fronts while they are within `fightingDistance` of each other, otherwise NaN.
 * The page uses the largest acquisition range of the ruleset as that distance.
 */
export function fightPosition(front0: number, front1: number, fightingDistance: number): number {
  return front1 - front0 <= fightingDistance ? (front0 + front1) / 2 : Number.NaN;
}

export class History implements Trace {
  label = 'This run';
  readonly everySeconds: number;
  length = 0;
  front0 = new Float32Array(1024);
  front1 = new Float32Array(1024);
  count0 = new Float32Array(1024);
  count1 = new Float32Array(1024);
  /** The game time, in seconds, at which each wave began to spawn. */
  waves: number[] = [];

  constructor(ticksPerSecond: number) {
    this.everySeconds = SAMPLE_TICKS / ticksPerSecond;
  }

  clear(): void {
    this.length = 0;
    this.waves = [];
  }

  /** Records the sample of tick `tick`, which must be the next multiple of SAMPLE_TICKS. */
  record(tick: number, minions: readonly Minion[]): void {
    if (tick !== this.length * SAMPLE_TICKS) {
      throw new Error(`the history expected the sample of tick ${this.length * SAMPLE_TICKS} and was given tick ${tick}`);
    }
    if (this.length === this.front0.length) {
      for (const name of ['front0', 'front1', 'count0', 'count1'] as const) {
        const grown = new Float32Array(this.length * 2);
        grown.set(this[name]);
        this[name] = grown;
      }
    }
    const sample = waveSample(minions);
    this.front0[this.length] = sample.front0;
    this.front1[this.length] = sample.front1;
    this.count0[this.length] = sample.count0;
    this.count1[this.length] = sample.count1;
    this.length += 1;
  }

  /** A copy that no longer changes, to keep as a reference trace. */
  pinned(label: string): Trace {
    return {
      label,
      everySeconds: this.everySeconds,
      length: this.length,
      front0: this.front0.slice(0, this.length),
      front1: this.front1.slice(0, this.length),
      count0: this.count0.slice(0, this.length),
      count1: this.count1.slice(0, this.length),
    };
  }
}
