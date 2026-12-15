// The scenario library: the shapes of v2/data/scenarios.json and scenario_results.json, checked when they are read,
// and the patching of ruleset overrides into the base ruleset's TOML text.
import { KIND_NAMES, type MinionKind, type Team } from './engine';

/** One sandbox command of a script, applied by the step that leaves `tick`. Amounts are hundredths of a hit point. */
export type ScriptCommand =
  | { tick: number; op: 'place'; team: Team; kind: MinionKind; x: number; y: number }
  | { tick: number; op: 'remove'; team: Team; serial: number }
  | { tick: number; op: 'damage'; team: Team; serial: number; amount: number };

export interface Scenario {
  id: string;
  group: string;
  title: string;
  setup: string;
  watch: string;
  prediction: string;
  /** Ruleset values that differ from the base ruleset, by TOML key. */
  ruleset: ReadonlyArray<readonly [string, number]>;
  startSeconds: number;
  durationSeconds: number;
  /** The scenario whose recorded history is overlaid by default. */
  compareWith: string | null;
  /** In file order, which is the order commands of one tick are sent in. */
  commands: readonly ScriptCommand[];
}

/** A wave-position history sampled at a fixed interval from 0:00. A front is NaN while its team has no minion. */
export interface Trace {
  label: string;
  everySeconds: number;
  length: number;
  front0: ArrayLike<number>;
  front1: ArrayLike<number>;
  count0: ArrayLike<number>;
  count1: ArrayLike<number>;
}

export interface ScenarioResult {
  measured: string;
  verdict: string;
  history: Trace | null;
}

type Json = Record<string, unknown>;

function fail(where: string, problem: string): never {
  throw new Error(`${where}: ${problem}`);
}

function object(value: unknown, where: string): Json {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) {
    fail(where, 'expected an object');
  }
  return value as Json;
}

function text(from: Json, key: string, where: string): string {
  const value = from[key];
  if (typeof value !== 'string') {
    fail(where, `"${key}" must be text`);
  }
  return value;
}

function number(from: Json, key: string, where: string): number {
  const value = from[key];
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    fail(where, `"${key}" must be a number`);
  }
  return value;
}

function whole(from: Json, key: string, where: string): number {
  const value = number(from, key, where);
  if (!Number.isInteger(value) || value < 0) {
    fail(where, `"${key}" must be a whole number, 0 or more`);
  }
  return value;
}

function team(from: Json, where: string): Team {
  const value = from.team;
  if (value !== 0 && value !== 1) {
    fail(where, '"team" must be 0 or 1');
  }
  return value;
}

function command(value: unknown, where: string): ScriptCommand {
  const from = object(value, where);
  const tick = whole(from, 'tick', where);
  const op = text(from, 'op', where);
  if (op === 'place') {
    const kind = KIND_NAMES.indexOf(text(from, 'kind', where) as (typeof KIND_NAMES)[number]);
    if (kind < 0) {
      fail(where, `"kind" must be one of ${KIND_NAMES.join(', ')}`);
    }
    return { tick, op, team: team(from, where), kind: kind as MinionKind, x: number(from, 'x', where), y: number(from, 'y', where) };
  }
  if (op === 'remove') {
    return { tick, op, team: team(from, where), serial: whole(from, 'serial', where) };
  }
  if (op === 'damage') {
    return { tick, op, team: team(from, where), serial: whole(from, 'serial', where), amount: whole(from, 'amount', where) };
  }
  return fail(where, `"op" is "${op}", and must be place, remove or damage`);
}

function checkFormat(root: Json, file: string): void {
  if (root.format !== 1) {
    fail(file, `this page reads format 1 and the file says ${JSON.stringify(root.format)}`);
  }
}

export function parseScenarios(json: string): Scenario[] {
  const file = 'scenarios.json';
  const root = object(JSON.parse(json), file);
  checkFormat(root, file);
  if (!Array.isArray(root.scenarios)) {
    fail(file, '"scenarios" must be a list');
  }
  const seen = new Set<string>();
  return root.scenarios.map((value, index) => {
    const from = object(value, `${file}, scenario ${index + 1}`);
    const id = text(from, 'id', `${file}, scenario ${index + 1}`);
    const where = `${file}, scenario "${id}"`;
    if (seen.has(id)) {
      fail(where, 'the id is used twice');
    }
    seen.add(id);
    const overrides = Object.entries(object(from.ruleset ?? {}, `${where}, ruleset`)).map(([key, override]) => {
      if (typeof override !== 'number' || !Number.isInteger(override)) {
        fail(where, `the ruleset value "${key}" must be a whole number`);
      }
      return [key, override] as const;
    });
    if (!Array.isArray(from.commands)) {
      fail(where, '"commands" must be a list');
    }
    const commands = from.commands.map((entry, at) => command(entry, `${where}, command ${at + 1}`));
    for (let at = 1; at < commands.length; at += 1) {
      if (commands[at].tick < commands[at - 1].tick) {
        fail(`${where}, command ${at + 1}`, 'commands must be in the order of their ticks');
      }
    }
    return {
      id,
      group: text(from, 'group', where),
      title: text(from, 'title', where),
      setup: text(from, 'setup', where),
      watch: text(from, 'watch', where),
      prediction: text(from, 'prediction', where),
      ruleset: overrides,
      startSeconds: number(from, 'start_s', where),
      durationSeconds: number(from, 'duration_s', where),
      compareWith: from.compare_with === undefined ? null : text(from, 'compare_with', where),
      commands,
    };
  });
}

function column(from: Json, key: string, where: string): number[] {
  const value = from[key];
  if (!Array.isArray(value)) {
    fail(where, `"${key}" must be a list`);
  }
  return value.map((entry) => (typeof entry === 'number' ? entry : Number.NaN));
}

export function parseResults(json: string): Map<string, ScenarioResult> {
  const file = 'scenario_results.json';
  const root = object(JSON.parse(json), file);
  checkFormat(root, file);
  const results = new Map<string, ScenarioResult>();
  for (const [id, value] of Object.entries(object(root.results, `${file}, results`))) {
    const where = `${file}, result "${id}"`;
    const from = object(value, where);
    let history: Trace | null = null;
    if (from.history !== undefined && from.history !== null) {
      const h = object(from.history, `${where}, history`);
      const everySeconds = number(h, 'every_s', where);
      if (everySeconds <= 0) {
        fail(where, '"every_s" must be more than 0');
      }
      const front0 = column(h, 'front0', where);
      const columns = [front0, column(h, 'front1', where), column(h, 'count0', where), column(h, 'count1', where)];
      if (columns.some((c) => c.length !== front0.length)) {
        fail(where, 'the four history lists must have the same length');
      }
      history = { label: id, everySeconds, length: front0.length, front0, front1: columns[1], count0: columns[2], count1: columns[3] };
    }
    results.set(id, { measured: text(from, 'measured', where), verdict: text(from, 'verdict', where), history });
  }
  return results;
}

/**
 * The base ruleset's TOML text with the `value` line of each named table replaced.
 * The engine parses the result. A key the base ruleset does not have is an error, never a silent no-op.
 */
export function applyOverrides(rulesetText: string, overrides: ReadonlyArray<readonly [string, number]>): string {
  if (overrides.length === 0) {
    return rulesetText;
  }
  const lines = rulesetText.split('\n');
  for (const [key, value] of overrides) {
    if (!Number.isInteger(value)) {
      throw new Error(`the ruleset override "${key}" is ${value}, and ruleset values are whole numbers`);
    }
    const header = lines.findIndex((line) => line.trim() === `[${key}]`);
    if (header < 0) {
      throw new Error(`the ruleset has no value "${key}" to override`);
    }
    let at = header + 1;
    while (at < lines.length && !lines[at].trim().startsWith('[') && !/^\s*value\s*=/.test(lines[at])) {
      at += 1;
    }
    if (at >= lines.length || lines[at].trim().startsWith('[')) {
      throw new Error(`the ruleset table "${key}" has no value line to override`);
    }
    // A CRLF file keeps its line ending.
    lines[at] = `value = ${value}${lines[at].endsWith('\r') ? '\r' : ''}`;
  }
  return lines.join('\n');
}

export function describeCommand(c: ScriptCommand): string {
  if (c.op === 'place') {
    return `place a ${KIND_NAMES[c.kind]} minion for team ${c.team} at x ${c.x}, y ${c.y}`;
  }
  if (c.op === 'remove') {
    return `remove team ${c.team}'s minion ${c.serial}`;
  }
  return `take ${c.amount / 100} HP from team ${c.team}'s minion ${c.serial}`;
}
