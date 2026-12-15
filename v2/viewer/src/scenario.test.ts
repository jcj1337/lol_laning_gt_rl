import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { Engine } from './engine';
import { SAMPLE_TICKS } from './history';
import { applyOverrides, parseResults, parseScenarios, type Scenario } from './scenario';
import { Simulation } from './sim';

const wasm = readFileSync(new URL('../public/lanesim.wasm', import.meta.url));
const ruleset = readFileSync(new URL('../public/ruleset.toml', import.meta.url), 'utf8');
const scenariosJson = readFileSync(new URL('../public/scenarios.json', import.meta.url), 'utf8');
const resultsJson = readFileSync(new URL('../public/scenario_results.json', import.meta.url), 'utf8');

const NO_WAVES: ReadonlyArray<readonly [string, number]> = [['waves.first_spawn_ms', 3_600_000]];

function scenario(parts: Partial<Scenario>): Scenario {
  return {
    id: 'test',
    group: 'Test',
    title: 'A test scenario',
    setup: '',
    watch: '',
    prediction: '',
    ruleset: NO_WAVES,
    startSeconds: 0,
    durationSeconds: 60,
    compareWith: null,
    commands: [],
    bots: [null, null],
    playAs: null,
    ...parts,
  };
}

// One minion with no enemy: only the script changes it.
const LONE_MINION = scenario({
  commands: [
    { tick: 0, op: 'place', team: 0, kind: 0, x: -300, y: 0 },
    { tick: 90, op: 'damage', team: 0, serial: 1, amount: 20_000 },
    { tick: 150, op: 'remove', team: 0, serial: 1 },
  ],
});

async function simulation(): Promise<Simulation> {
  const sim = new Simulation(await Engine.load(wasm), ruleset);
  sim.setRunning(false);
  return sim;
}

describe('ruleset overrides', () => {
  it('replaces the value line of the named table and nothing else', () => {
    const patched = applyOverrides(ruleset, [
      ['waves.first_spawn_ms', 3_600_000],
      ['caster.acquisition_range', 500],
    ]);
    const changed = patched.split('\n').flatMap((line, index) => (line === ruleset.split('\n')[index] ? [] : [line.trim()]));
    expect(changed).toEqual(['value = 3600000', 'value = 500']);
    expect(patched.split('\n')).toHaveLength(ruleset.split('\n').length);
  });

  it('reaches the engine: the session reports the overridden values and a new ruleset hash', async () => {
    const engine = await Engine.load(wasm);
    engine.start(ruleset);
    const baseHash = engine.rulesetHashHex();
    engine.start(applyOverrides(ruleset, [['caster.acquisition_range', 500]]));
    expect(engine.rules().get('caster.acquisition_range')).toBe(500);
    expect(engine.rules().get('melee.acquisition_range')).toBe(500);
    expect(engine.rules().get('siege.hp')).toBe(75_000);
    expect(engine.rulesetHashHex()).not.toBe(baseHash);
  });

  it('keeps the line endings of a CRLF file', () => {
    const patched = applyOverrides('[a.b]\r\nvalue = 1\r\nunit = "count"\r\n', [['a.b', 7]]);
    expect(patched).toBe('[a.b]\r\nvalue = 7\r\nunit = "count"\r\n');
  });

  it('fails on a key the ruleset does not have, and on a value that is not whole', () => {
    expect(() => applyOverrides(ruleset, [['waves.no_such_value', 1]])).toThrow('no value "waves.no_such_value"');
    expect(() => applyOverrides(ruleset, [['melee.hp', 1.5]])).toThrow('whole numbers');
    expect(() => applyOverrides('[a.b]\nunit = "count"\n[c.d]\nvalue = 1\n', [['a.b', 2]])).toThrow('no value line');
  });
});

describe('the scenario files', () => {
  it('reads the scenarios and results that the page ships', () => {
    const scenarios = parseScenarios(scenariosJson);
    const results = parseResults(resultsJson);
    expect(scenarios.length).toBeGreaterThan(0);
    for (const s of scenarios) {
      expect(s.title).not.toBe('');
      expect(() => applyOverrides(ruleset, s.ruleset)).not.toThrow();
      if (s.compareWith !== null) {
        expect(scenarios.some((other) => other.id === s.compareWith)).toBe(true);
      }
    }
    for (const [id, result] of results) {
      expect(scenarios.some((s) => s.id === id)).toBe(true);
      if (result.history !== null) {
        expect(result.history.count1).toHaveLength(result.history.length);
      }
    }
  });

  it('refuses a file it cannot follow, and says where', () => {
    const file = (command: object) =>
      JSON.stringify({
        format: 1,
        scenarios: [{ id: 'a', group: 'g', title: 't', setup: '', watch: '', prediction: '', ruleset: {}, start_s: 0, duration_s: 1, commands: [command] }],
      });
    expect(() => parseScenarios(file({ tick: 0, op: 'teleport', team: 0 }))).toThrow('scenario "a", command 1');
    expect(() => parseScenarios(file({ tick: 0, op: 'place', team: 0, kind: 'dragon', x: 0, y: 0 }))).toThrow('"kind"');
    expect(() => parseScenarios(file({ tick: 0, op: 'remove', team: 2, serial: 1 }))).toThrow('"team"');
    expect(() => parseScenarios(JSON.stringify({ format: 2, scenarios: [] }))).toThrow('format 1');
    expect(() => parseResults(JSON.stringify({ format: 1, results: { a: { measured: 'm', verdict: 'v', history: { every_s: 1, front0: [1], front1: [], count0: [], count1: [] } } } }))).toThrow(
      'same length',
    );
  });

  it('reads a missing front in a recorded history as no value', () => {
    const results = parseResults(
      JSON.stringify({ format: 1, results: { a: { measured: 'm', verdict: 'v', history: { every_s: 2, front0: [null, -5], front1: [null, 5], count0: [0, 1], count1: [0, 1] } } } }),
    );
    const history = results.get('a')!.history!;
    expect(history.everySeconds).toBe(2);
    expect(history.front0[0]).toBeNaN();
    expect(history.front0[1]).toBe(-5);
  });
});

describe('the scenario runner', () => {
  const lone = (sim: Simulation) => sim.frame().minions.find((m) => m.team === 0 && m.serial === 1);

  it('applies each command in the step that leaves its tick', async () => {
    const sim = await simulation();
    sim.startScenario(LONE_MINION);
    sim.setRunning(false);
    expect(sim.getStatus()).toMatchObject({ tick: 0, session: { kind: 'scenario', id: 'test' }, scriptCommands: 3 });
    expect(sim.rules.get('waves.first_spawn_ms')).toBe(3_600_000);
    expect(lone(sim)).toBeUndefined();

    sim.stepOnce();
    const placed = lone(sim)!;
    expect(placed).toMatchObject({ kind: 0, y: 0, hp: placed.maxHp });

    sim.runTicks(89);
    expect(sim.getStatus().tick).toBe(90);
    expect(lone(sim)!.hp).toBe(placed.maxHp);
    sim.stepOnce();
    expect(lone(sim)!.hp).toBe(placed.maxHp - 20_000);

    sim.runTicks(59);
    expect(sim.getStatus().tick).toBe(150);
    expect(lone(sim)).toBeDefined();
    sim.stepOnce();
    expect(lone(sim)).toBeUndefined();
    expect(sim.getStatus().refused).toEqual([]);
  });

  it('applies the commands the same way when the ticks are run in one go', async () => {
    const sim = await simulation();
    sim.startScenario(LONE_MINION);
    sim.setRunning(false);
    sim.runTicks(120);
    expect(lone(sim)!.hp).toBe(lone(sim)!.maxHp - 20_000);
    sim.runTicks(500);
    expect(lone(sim)).toBeUndefined();
  });

  it('runs silently to the start time before it plays', async () => {
    const sim = await simulation();
    sim.startScenario(scenario({ ...LONE_MINION, startSeconds: 4 }));
    expect(sim.getStatus()).toMatchObject({ tick: 120, running: true });
    expect(lone(sim)!.hp).toBe(lone(sim)!.maxHp - 20_000);
    expect(sim.history.length).toBe(120 / SAMPLE_TICKS + 1);
  });

  it('reports a scripted command the engine refuses, and keeps running', async () => {
    const sim = await simulation();
    sim.startScenario(scenario({ commands: [{ tick: 10, op: 'remove', team: 1, serial: 99 }] }));
    sim.setRunning(false);
    sim.runTicks(30);
    const { refused, tick, failure } = sim.getStatus();
    expect(tick).toBe(30);
    expect(failure).toBe(0);
    expect(refused).toHaveLength(1);
    expect(refused[0]).toMatchObject({ tick: 10, origin: 'script', what: "remove team 1's minion 99" });
    expect(refused[0].message).toContain('not alive');
  });

  it('leaves the session alone when a scenario names a ruleset value that does not exist', async () => {
    const sim = await simulation();
    sim.runTicks(40);
    sim.startScenario(scenario({ ruleset: [['lane.no_such_value', 1]] }));
    expect(sim.getStatus()).toMatchObject({ tick: 40, session: { kind: 'free' } });
    expect(sim.getStatus().notice).toContain('no value "lane.no_such_value"');
  });

  it('gives the same state digest when a scenario is run twice', async () => {
    const shipped = parseScenarios(scenariosJson);
    for (const s of shipped) {
      const sim = await simulation();
      sim.startScenario(s);
      sim.setRunning(false);
      sim.runTicks(600);
      const tick = sim.getStatus().tick;
      const digest = sim.getStatus().digest;
      expect(digest).toMatch(/^[0-9a-f]{64}$/);

      sim.restart();
      sim.runTicks(600);
      expect(sim.getStatus()).toMatchObject({ tick, digest });

      const other = await simulation();
      other.startScenario(s);
      other.setRunning(false);
      for (let done = 0; done < 600; done += 7) {
        other.runTicks(Math.min(7, 600 - done));
      }
      expect(other.getStatus()).toMatchObject({ tick, digest });
    }
  });
});

describe('hand tools, seeking and the history', () => {
  const FIGHT = scenario({
    commands: [
      { tick: 0, op: 'place', team: 0, kind: 0, x: -200, y: 0 },
      { tick: 0, op: 'place', team: 0, kind: 1, x: -500, y: 0 },
      { tick: 0, op: 'place', team: 1, kind: 0, x: 200, y: 0 },
      { tick: 0, op: 'place', team: 1, kind: 1, x: 500, y: 0 },
    ],
  });

  it('rebuilds the same game, hand actions included, when it seeks or replays from the start', async () => {
    const sim = await simulation();
    sim.startScenario(FIGHT);
    sim.setRunning(false);
    sim.runTicks(20);
    sim.damage(1, 1, 15_000);
    sim.place({ team: 0, kind: 2, x: -400, y: 100 });
    expect(sim.getStatus()).toMatchObject({ handCommands: 2, pendingHand: 1 });
    sim.runTicks(100);
    const digest = sim.getStatus().digest;

    sim.seek(60);
    expect(sim.getStatus().tick).toBe(60);
    sim.runTicks(60);
    expect(sim.getStatus().digest).toBe(digest);

    sim.replayFromStart();
    sim.setRunning(false);
    sim.runTicks(120);
    expect(sim.getStatus()).toMatchObject({ digest, handCommands: 2, refused: [] });

    sim.restart();
    sim.runTicks(120);
    expect(sim.getStatus().handCommands).toBe(0);
    expect(sim.getStatus().digest).not.toBe(digest);
  });

  it('saves a scenario run with hand actions as a replay that plays back verified', async () => {
    const sim = await simulation();
    sim.startScenario(FIGHT);
    sim.setRunning(false);
    sim.runTicks(30);
    sim.remove(0, 2);
    sim.runTicks(200);
    const digest = sim.getStatus().digest;
    sim.openReplay(sim.saveReplay(), 'run.lsreplay');
    sim.runTicks(5000);
    expect(sim.getStatus()).toMatchObject({ tick: 230, playback: 'finished', digest });
  });

  it('samples the fronts and counts every 15 ticks, and notes when each wave spawned', async () => {
    const sim = await simulation();
    sim.runTicks(1000);
    const history = sim.history;
    expect(history.length).toBe(Math.floor(1000 / SAMPLE_TICKS) + 1);
    expect(history.front0[0]).toBeNaN();
    expect(history.count0[59]).toBe(0);
    const last = history.length - 1;
    expect(history.count0[last]).toBeGreaterThan(0);
    expect(history.front0[last]).toBeLessThan(0);
    expect(history.front1[last]).toBeCloseTo(-history.front0[last], 3);
    expect(history.waves).toEqual([30]);

    const pinned = history.pinned('reference');
    sim.restart();
    expect(history.length).toBe(1);
    expect(pinned.length).toBe(last + 1);
  });

  it('follows a pinned minion and says when it went', async () => {
    const sim = await simulation();
    sim.startScenario(LONE_MINION);
    sim.setRunning(false);
    sim.stepOnce();
    expect(sim.selectAt(-300, 0, (radius) => radius)).toBe(true);
    expect(sim.getStatus().inspection).toMatchObject({ id: { type: 'minion', team: 0, serial: 1 }, present: true, targetedBy: [] });
    sim.runTicks(149);
    expect(sim.getStatus().inspection).toMatchObject({ present: true, lastSeenTick: 150, goneByTick: null });
    sim.stepOnce();
    const inspection = sim.getStatus().inspection!;
    expect(inspection).toMatchObject({ present: false, lastSeenTick: 150, goneByTick: 151 });
    // The record stays as last seen, with the scripted damage in it.
    expect(inspection.minion!.hp).toBeLessThanOrEqual(inspection.minion!.maxHp - 20_000);
    expect(sim.selectAt(5000, 0, (radius) => radius)).toBe(false);
  });

  it('names who targets the pinned unit and how far its own target is', async () => {
    const sim = await simulation();
    sim.startScenario(FIGHT);
    sim.setRunning(false);
    sim.runTicks(45);
    sim.select({ type: 'minion', team: 1, serial: 1 });
    const inspection = sim.getStatus().inspection!;
    expect(inspection.present).toBe(true);
    expect(inspection.targetedBy.length).toBeGreaterThan(0);
    expect(inspection.targetedBy.every((id) => id.team === 0)).toBe(true);
    expect(inspection.target).toMatchObject({ type: 'minion', team: 0 });
    expect(inspection.attackRange).toBe(sim.rules.get('melee.attack_range'));
    expect(inspection.targetGap).not.toBeNull();
  });
});
