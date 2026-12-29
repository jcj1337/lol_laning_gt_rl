import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { Engine } from './engine';
import { applyOverrides, parseScenarios, readLibrary, type Scenario } from './scenario';
import { DECISION_INTERVAL_TICKS, OBSERVATION_DELAY_TICKS, Simulation } from './sim';

const wasm = readFileSync(new URL('../public/lanesim.wasm', import.meta.url));
const ruleset = readFileSync(new URL('../public/ruleset.toml', import.meta.url), 'utf8');
const NO_WAVES: ReadonlyArray<readonly [string, number]> = [['waves.first_spawn_ms', 3_600_000]];

async function liveGame(text = ruleset): Promise<Engine> {
  const engine = await Engine.load(wasm);
  engine.start(text);
  return engine;
}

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

async function simulation(): Promise<Simulation> {
  const sim = new Simulation(await Engine.load(wasm), ruleset);
  sim.setRunning(false);
  return sim;
}

// Both champions on the lane, and one enemy minion for team 0's champion to attack.
const DUEL = scenario({
  commands: [
    { tick: 0, op: 'place_champion', team: 0, x: -400, y: 0 },
    { tick: 0, op: 'place_champion', team: 1, x: 1500, y: 0 },
    { tick: 0, op: 'place', team: 1, kind: 0, x: 300, y: 200 },
  ],
});

describe('the shop in the engine module', () => {
  it('sells at the fountain, takes owned parts off the price, and refuses a purchase in the lane', async () => {
    const engine = await liveGame();
    const index = (key: string): number => engine.items().findIndex((item) => item.key === key);
    const [tome, chapter] = [index('amplifying_tome'), index('lost_chapter')];
    const whole = engine.price(0, chapter);
    engine.championBuy(0, tome);
    engine.step(1);
    expect(engine.champions()[0].items[tome]).toBe(1);
    expect(engine.champions()[0].spendableGold).toBe(10_000);
    expect(engine.price(0, chapter)).toBe((whole ?? 0) - 40_000);
    expect(engine.price(1, chapter)).toBe(whole);
    engine.placeChampion(1, 0, 0);
    engine.step(1);
    expect(() => {
      engine.championBuy(1, tome);
      engine.step(1);
    }).toThrow();
  });
});

describe('the Orb in the engine module', () => {
  it('lands after its delay on the units in its circle, and takes mana and a cooldown', async () => {
    const engine = await Engine.load(wasm);
    engine.start(applyOverrides(ruleset, NO_WAVES));
    const rules = engine.rules();
    engine.placeChampion(0, 0, 0);
    engine.placeChampion(1, 600, 0);
    engine.step(1);
    engine.championCast(0, 600, 0);
    engine.step(1);
    const [caster, victim] = engine.champions();
    expect(caster.mana).toBeLessThan(caster.maxMana);
    expect(caster.orbRank).toBe(1);
    expect(caster.orbReadyAt).toBeGreaterThan(engine.tick() * engine.subticksPerTick);
    expect(victim.hp).toBe(victim.maxHp);
    expect(engine.areas()).toMatchObject([{ x: 600, y: 0, team: 0, radius: rules.get('orb.radius'), damage: caster.orbDamage }]);
    engine.step((rules.get('orb.delay_ms')! * engine.ticksPerSecond) / 1000);
    expect(engine.areas()).toEqual([]);
    expect(engine.champions()[1].hp).toBeLessThan(victim.maxHp);
    expect(() => engine.championCast(0, 600, 0)).toThrow(/cooldown/);
  });

  it('is an order from the page, and a scripted command', async () => {
    const sim = await simulation();
    sim.startScenario(scenario({ commands: [...DUEL.commands, { tick: 3, op: 'cast', team: 1, x: 900, y: 0 }], playAs: 0 }));
    sim.runTicks(2);
    sim.order({ op: 'cast', x: 100, y: 50 });
    sim.runTicks(2);
    expect(sim.getStatus().refused).toEqual([]);
    expect(sim.frame().areas.map((area) => [area.team, area.x])).toEqual([
      [0, 100],
      [1, 900],
    ]);
  });
});

describe('champions in the engine module', () => {
  it('reports both champions at their fountains at tick 0, at level 1 with full HP and no order', async () => {
    const engine = await liveGame();
    const rules = engine.rules();
    const [left, right] = engine.champions();
    expect(left).toMatchObject({
      team: 0,
      x: -rules.get('lane.fountain_x')!,
      y: 0,
      alive: true,
      level: 1,
      hp: 58_300,
      maxHp: 58_300,
      gold: 0,
      xp: 0,
      creepScore: 0,
      order: 'none',
      windingUp: false,
      target: { kind: 'none' },
      respawnAt: 0,
      recallEndsAt: 0,
    });
    expect(left.xpForNext).toBeGreaterThan(0);
    expect(left.attackPeriod).toBeGreaterThan(0);
    expect(right).toMatchObject({ team: 1, x: 9800, y: 0, alive: true, level: 1, hp: 58_300 });
    expect(engine.frame().champions).toEqual([left, right]);
    expect(engine.towers().every((tower) => tower.ramp === 0)).toBe(true);
  });

  it('applies a move, a stop and a recall on the next step', async () => {
    const engine = await liveGame();
    const perTick = engine.rules().get('champion.move_speed')! / engine.ticksPerSecond;
    engine.championMove(0, -9000, 100);
    expect(engine.champions()[0].order).toBe('none');
    engine.step(1);
    let champion = engine.champions()[0];
    expect(champion).toMatchObject({ order: 'move', destinationX: -9000, destinationY: 100 });
    expect(Math.hypot(champion.x + 9800, champion.y)).toBeCloseTo(perTick, 3);

    engine.championStop(0);
    engine.step(1);
    champion = engine.champions()[0];
    expect(champion).toMatchObject({ order: 'none', destinationX: 0, destinationY: 0 });
    const stoppedAt = champion.x;
    engine.step(5);
    expect(engine.champions()[0].x).toBe(stoppedAt);

    engine.championRecall(0);
    engine.step(1);
    champion = engine.champions()[0];
    expect(champion.order).toBe('recall');
    expect(champion.recallEndsAt).toBe(engine.tick() * engine.subticksPerTick - engine.subticksPerTick + (engine.rules().get('champion.recall_ms')! / 1000) * engine.ticksPerSecond * engine.subticksPerTick);
    engine.step(Math.ceil(champion.recallEndsAt / engine.subticksPerTick) - engine.tick() + 1);
    expect(engine.champions()[0]).toMatchObject({ order: 'none', x: -9800, y: 0, recallEndsAt: 0 });
  });

  it('keeps the last of two orders for one champion in the same tick', async () => {
    const engine = await liveGame();
    engine.championMove(0, -9000, 0);
    engine.championRecall(0);
    engine.step(1);
    expect(engine.champions()[0].order).toBe('recall');
  });

  it('carries out an attack order: windup, a shot from the champion, and gold for the kill', async () => {
    const engine = await liveGame(applyOverrides(ruleset, NO_WAVES));
    engine.placeChampion(0, -400, 0);
    engine.placeMinion(1, 0, 300, 200);
    engine.step(1);
    const minion = engine.minions()[0];
    engine.championAttack(0, 'minion', minion.serial);
    engine.step(1);
    expect(engine.champions()[0]).toMatchObject({ order: 'attack', target: { kind: 'minion', serial: minion.serial } });

    const seen = { windup: false, shot: false };
    for (let tick = 0; tick < 1800 && engine.minions().length > 0; tick += 1) {
      engine.step(1);
      const champion = engine.champions()[0];
      if (champion.windingUp) {
        seen.windup = true;
        expect(champion.windupEndsAt).toBeGreaterThan(champion.windupBeganAt);
      }
      seen.shot ||= engine.projectiles().some((shot) => shot.source === 'champion' && shot.team === 0);
    }
    expect(seen).toEqual({ windup: true, shot: true });
    expect(engine.minions()).toEqual([]);
    const champion = engine.champions()[0];
    expect(champion.creepScore).toBe(1);
    expect(champion.gold).toBeGreaterThan(0);
    expect(champion.xp).toBeGreaterThan(0);
    engine.step(1);
    expect(engine.champions()[0].order).toBe('none');
  });

  it('refuses an order with the engine reason: a target that is not there, a point off the field, a dead champion', async () => {
    const engine = await liveGame();
    expect(() => engine.championAttack(0, 'minion', 77)).toThrow(/not alive or cannot be attacked/);
    expect(() => engine.championAttack(0, 'tower', 1)).toThrow(/cannot be attacked/);
    expect(() => engine.championMove(0, 0, 5000)).toThrow(/outside the field/);
    expect(() => engine.setChampionLevel(0, 0)).toThrow(/level that does not exist/);

    // The enemy fountain kills a champion that stands in it.
    engine.placeChampion(0, 9800, 0);
    engine.step(1);
    const dead = engine.champions()[0];
    expect(dead).toMatchObject({ alive: false, hp: 0, x: -9800 });
    expect(dead.respawnAt).toBeGreaterThan(engine.tick() * engine.subticksPerTick);
    expect(() => engine.championStop(0)).toThrow(/champion that is dead/);
    engine.step(Math.ceil(dead.respawnAt / engine.subticksPerTick) - engine.tick() + 1);
    expect(engine.champions()[0]).toMatchObject({ alive: true, hp: 58_300, respawnAt: 0 });
  });

  it('sets a level with full HP, and attacks the enemy champion when ordered', async () => {
    const engine = await liveGame(applyOverrides(ruleset, NO_WAVES));
    engine.setChampionLevel(0, 5);
    engine.placeChampion(0, -200, 0);
    engine.placeChampion(1, 200, 0);
    engine.step(1);
    const [left] = engine.champions();
    expect(left.level).toBe(5);
    expect(left.hp).toBe(left.maxHp);
    expect(left.maxHp).toBeGreaterThan(58_300);
    engine.championAttack(0, 'champion', 0);
    engine.step(60);
    expect(engine.champions()[0].target).toEqual({ kind: 'champion' });
    expect(engine.champions()[1].hp).toBeLessThan(58_300);
  });

  it('lets a scripted controller play a champion, and takes it away again', async () => {
    const engine = await liveGame();
    expect(engine.bot(0)).toBeNull();
    engine.setBot(0, 'pusher');
    engine.setBot(1, 'still');
    expect([engine.bot(0), engine.bot(1)]).toEqual(['pusher', 'still']);
    engine.step(300);
    const [pusher, still] = engine.champions();
    expect(pusher.x).toBeGreaterThan(-9800 + 1000);
    expect(still.x).toBe(9800);
    engine.setBot(0, null);
    expect(engine.bot(0)).toBeNull();
  });
});

describe('champions in a session', () => {
  it('sends scripted champion commands at their ticks and reports the ones the engine refuses', async () => {
    const sim = await simulation();
    sim.startScenario(
      scenario({
        commands: [
          ...DUEL.commands,
          { tick: 0, op: 'level', team: 1, level: 3 },
          { tick: 2, op: 'attack', team: 0, target: 'minion', serial: 1 },
          { tick: 2, op: 'move', team: 1, x: 1000, y: -100 },
          { tick: 3, op: 'attack', team: 1, target: 'tower', serial: 1 },
          { tick: 40, op: 'stop', team: 0 },
          { tick: 40, op: 'recall', team: 1 },
        ],
      }),
    );
    sim.setRunning(false);
    sim.runTicks(4);
    let status = sim.getStatus();
    expect(status.champions[0]).toMatchObject({ order: 'attack', target: { kind: 'minion', serial: 1 } });
    expect(status.champions[1]).toMatchObject({ level: 3, order: 'move', destinationX: 1000 });
    expect(status.refused).toHaveLength(1);
    expect(status.refused[0]).toMatchObject({ tick: 3, origin: 'script', what: "order team 1's champion to attack the enemy inner tower" });
    sim.runTicks(40);
    status = sim.getStatus();
    expect(status.champions[0].order).toBe('none');
    expect(status.champions[1].order).toBe('recall');
  });

  it("starts a scenario with its controllers, and keeps the controller of the played champion off until control is given back", async () => {
    const sim = await simulation();
    sim.startScenario(scenario({ bots: ['pusher', 'passive'], playAs: 0 }));
    expect(sim.getStatus()).toMatchObject({ control: 0, bots: ['pusher', 'passive'] });
    expect([sim.engine.bot(0), sim.engine.bot(1)]).toEqual([null, 'passive']);
    sim.runTicks(60);
    expect(sim.getStatus().champions[0].x).toBe(-9800);
    expect(sim.getStatus().champions[1].x).toBeLessThan(9800);

    sim.takeControl(null);
    expect(sim.engine.bot(0)).toBe('pusher');
    sim.takeControl(1);
    expect([sim.engine.bot(0), sim.engine.bot(1)]).toEqual(['pusher', null]);
    sim.setBot(0, null);
    expect(sim.engine.bot(0)).toBeNull();
    expect(sim.getStatus()).toMatchObject({ control: 1, bots: [null, 'passive'] });
  });

  it('sends an order as one command, keeps it in the session, and reports one the engine refuses', async () => {
    const sim = await simulation();
    sim.startScenario(DUEL);
    sim.setRunning(false);
    sim.order({ op: 'stop' });
    expect(sim.getStatus().notice).toMatch(/Take control/);
    expect(sim.getStatus().handCommands).toBe(0);

    sim.takeControl(0);
    sim.runTicks(1);
    sim.order({ op: 'move', x: 0, y: 50 });
    expect(sim.getStatus().handCommands).toBe(2);
    sim.runTicks(1);
    expect(sim.getStatus().champions[0]).toMatchObject({ order: 'move', destinationX: 0, destinationY: 50 });
    expect(sim.getStatus().champions[1].order).toBe('none');

    sim.order({ op: 'attack', target: 'minion', serial: 99 });
    expect(sim.getStatus().notice).toMatch(/not alive or cannot be attacked/);
    expect(sim.getStatus().handCommands).toBe(2);
  });

  it('offers the nearest enemy unit that may be attacked as the target of a click', async () => {
    const sim = await simulation();
    sim.startScenario(DUEL);
    sim.setRunning(false);
    sim.runTicks(1);
    const reach = (radius: number) => radius + 20;
    expect(sim.pickOrderTarget(300, 200, reach)).toBeNull();
    sim.takeControl(0);
    expect(sim.pickOrderTarget(310, 210, reach)).toMatchObject({ target: 'minion', serial: 1 });
    expect(sim.pickOrderTarget(1510, 0, reach)).toMatchObject({ target: 'champion', serial: 0 });
    expect(sim.pickOrderTarget(-400, 0, reach)).toBeNull();
    const outer = sim.frame().towers.find((tower) => tower.team === 1 && tower.slot === 0)!;
    const inner = sim.frame().towers.find((tower) => tower.team === 1 && tower.slot === 1)!;
    expect(sim.pickOrderTarget(outer.x, outer.y, reach)).toMatchObject({ target: 'tower', serial: 0 });
    expect(inner.exposed).toBe(false);
    expect(sim.pickOrderTarget(inner.x, inner.y, reach)).toBeNull();
  });

  it('rebuilds the same game, orders and controllers included, when it seeks or replays from the start', async () => {
    const sim = await simulation();
    sim.startScenario(DUEL);
    sim.setRunning(false);
    sim.setBot(1, 'pusher');
    sim.runTicks(10);
    sim.takeControl(0);
    sim.order({ op: 'attack', target: 'minion', serial: 1 });
    sim.runTicks(200);
    sim.order({ op: 'move', x: -900, y: -300 });
    sim.runTicks(90);
    sim.setBot(1, 'still');
    sim.runTicks(60);
    const first = sim.getStatus();
    expect(first.champions[0].creepScore + first.champions[1].hp).toBeGreaterThan(0);
    expect(first.handCommands).toBe(5);

    sim.seek(150);
    expect(sim.getStatus()).toMatchObject({ tick: 150, control: 0, bots: [null, 'pusher'] });
    expect(sim.engine.bot(1)).toBe('pusher');
    sim.seek(first.tick);
    expect(sim.getStatus()).toMatchObject({ digest: first.digest, control: 0, bots: [null, 'still'], refused: [] });

    sim.replayFromStart();
    sim.setRunning(false);
    expect(sim.getStatus()).toMatchObject({ tick: 0, control: null, bots: [null, 'pusher'] });
    sim.runTicks(first.tick);
    expect(sim.getStatus().digest).toBe(first.digest);

    sim.restart();
    expect(sim.getStatus()).toMatchObject({ handCommands: 0, control: null });
  });

  it('saves a game with orders and a controller as a replay that plays back verified', async () => {
    const sim = await simulation();
    sim.startScenario(DUEL);
    sim.setRunning(false);
    sim.setBot(1, 'pusher');
    sim.takeControl(0);
    sim.order({ op: 'attack', target: 'champion', serial: 0 });
    sim.runTicks(400);
    const digest = sim.getStatus().digest;
    sim.openReplay(sim.saveReplay(), 'duel.lsreplay');
    sim.runTicks(400);
    expect(sim.getStatus()).toMatchObject({ playback: 'finished', digest });
  });

  it('puts both champions at their outer towers for a quick start', async () => {
    const sim = await simulation();
    sim.placeChampionsAtOuterTowers();
    expect(sim.getStatus().pendingHand).toBe(2);
    sim.runTicks(1);
    const [left, right] = sim.getStatus().champions;
    expect([left.x, left.y, right.x, right.y]).toEqual([-sim.lane.outerTowerX, 0, sim.lane.outerTowerX, 0]);
  });

  it('follows a pinned champion, dead or alive, and names who targets it', async () => {
    const sim = await simulation();
    sim.startScenario(DUEL);
    sim.setRunning(false);
    sim.runTicks(1);
    sim.select({ type: 'champion', team: 1 });
    sim.takeControl(0);
    sim.order({ op: 'attack', target: 'champion', serial: 0 });
    sim.runTicks(2);
    let inspection = sim.getStatus().inspection!;
    expect(inspection).toMatchObject({ present: true, goneByTick: null, targetedBy: [{ type: 'champion', team: 0 }] });
    expect(inspection.champion).toMatchObject({ team: 1, alive: true });
    expect(sim.describe(inspection.id)).toBe('team 1 champion');

    sim.select({ type: 'champion', team: 0 });
    inspection = sim.getStatus().inspection!;
    expect(inspection).toMatchObject({ target: { type: 'champion', team: 1 }, attackRange: sim.lane.champion.attackRange });
    const [left, right] = sim.getStatus().champions;
    expect(inspection.targetGap).toBeCloseTo(right.x - left.x - 2 * sim.lane.champion.radius, 3);
  });
});

describe('agent timing', () => {
  it('draws the lane some ticks late and the panels at the current tick', async () => {
    const sim = await simulation();
    sim.startScenario(DUEL);
    sim.setRunning(false);
    sim.takeControl(0);
    // The scenario places the champion on tick 0, and a step cannot also order it.
    sim.runTicks(1);
    sim.order({ op: 'move', x: 2000, y: 0 });
    sim.runTicks(2);
    sim.setAgentTiming(true);
    expect(sim.getStatus()).toMatchObject({ agentTiming: true, tick: 3, shownTick: 0 });
    sim.runTicks(40);
    const status = sim.getStatus();
    expect(status.shownTick).toBe(status.tick - OBSERVATION_DELAY_TICKS);
    expect(sim.frame().tick).toBe(status.shownTick);
    const perTick = sim.lane.champion.movePerTick;
    expect(status.champions[0].x - sim.frame().champions[0].x).toBeCloseTo(OBSERVATION_DELAY_TICKS * perTick, 2);

    sim.seek(30);
    expect(sim.getStatus()).toMatchObject({ tick: 30, shownTick: 30 - OBSERVATION_DELAY_TICKS });
    sim.setAgentTiming(false);
    expect(sim.getStatus().shownTick).toBe(30);
    expect(sim.frame().champions[0].x).toBe(sim.getStatus().champions[0].x);
  });

  it('holds an order until the next decision tick, and sends only the latest one', async () => {
    const sim = await simulation();
    sim.startScenario(DUEL);
    sim.setRunning(false);
    sim.takeControl(0);
    sim.setAgentTiming(true);
    sim.setDecisionPhase(2);
    sim.runTicks(3);
    sim.order({ op: 'move', x: 100, y: 100 });
    sim.order({ op: 'move', x: -700, y: -200 });
    expect(sim.getStatus()).toMatchObject({ tick: 3, waitingOrder: 'move to x -700, y -200', handCommands: 1 });
    sim.runTicks(2);
    expect(sim.getStatus()).toMatchObject({ tick: 5, waitingOrder: 'move to x -700, y -200', handCommands: 1 });
    sim.runTicks(1);
    // Tick 6 is the decision tick: the order is sent there, and the step that leaves tick 6 applies it.
    expect(sim.getStatus()).toMatchObject({ tick: 6, waitingOrder: null, handCommands: 2 });
    expect(sim.getStatus().champions[0].order).toBe('none');
    sim.runTicks(1);
    expect(sim.getStatus().champions[0]).toMatchObject({ order: 'move', destinationX: -700, destinationY: -200 });
    expect(6 % DECISION_INTERVAL_TICKS).toBe(sim.getStatus().decisionPhase);

    const digest = sim.getStatus().digest;
    sim.seek(0);
    sim.seek(7);
    expect(sim.getStatus().digest).toBe(digest);
  });

  it('reaches the decision tick inside one long run, and reports an order the engine then refuses', async () => {
    const sim = await simulation();
    sim.startScenario(DUEL);
    sim.setRunning(false);
    sim.takeControl(0);
    sim.setAgentTiming(true);
    sim.runTicks(1);
    sim.order({ op: 'attack', target: 'minion', serial: 1 });
    sim.runTicks(300);
    expect(sim.getStatus().champions[0].order).toBe('attack');

    sim.remove(1, 1);
    sim.order({ op: 'attack', target: 'minion', serial: 1 });
    sim.runTicks(8);
    expect(sim.getStatus().waitingOrder).toBeNull();
    expect(sim.getStatus().notice).toMatch(/not alive or cannot be attacked/);
  });
});

describe('the scenario files of stage S3', () => {
  const base = JSON.stringify({
    format: 1,
    scenarios: [{ id: 'waves', group: 'Waves', title: 'W', setup: '', watch: '', prediction: '', start_s: 0, duration_s: 60, commands: [] }],
  });
  const baseResults = JSON.stringify({ format: 1, results: { waves: { measured: 'm', verdict: 'matches', history: null } } });
  const s3 = JSON.stringify({
    format: 1,
    scenarios: [
      {
        id: 'duel',
        group: 'Champions',
        title: 'A duel',
        setup: 's',
        watch: 'w',
        prediction: 'p',
        ruleset: { 'waves.first_spawn_ms': 3_600_000 },
        start_s: 0,
        duration_s: 90,
        bots: [null, 'last_hitter'],
        play_as: 0,
        commands: [
          { tick: 0, op: 'place_champion', team: 0, x: -1800, y: 0 },
          { tick: 0, op: 'level', team: 1, level: 4 },
          { tick: 5, op: 'move', team: 0, x: -200.5, y: 30 },
          { tick: 9, op: 'attack', team: 0, target: 'minion', serial: 3 },
          { tick: 9, op: 'attack', team: 1, target: 'champion', serial: 0 },
          { tick: 20, op: 'stop', team: 0 },
          { tick: 21, op: 'recall', team: 1 },
        ],
      },
    ],
  });
  const s3Results = JSON.stringify({
    format: 1,
    results: { duel: { measured: 'x', verdict: 'differs', history: { every_s: 1, front0: [null], front1: [null], count0: [0], count1: [0] } } },
  });
  const files = (present: Record<string, string>) => (file: string) => present[file] ?? null;

  it('reads the controllers, the played champion and the champion commands of a scenario', () => {
    const [duel] = parseScenarios(s3, 'scenarios_s3.json');
    expect(duel).toMatchObject({ bots: [null, 'last_hitter'], playAs: 0 });
    expect(duel.commands).toEqual([
      { tick: 0, op: 'place_champion', team: 0, x: -1800, y: 0 },
      { tick: 0, op: 'level', team: 1, level: 4 },
      { tick: 5, op: 'move', team: 0, x: -200.5, y: 30 },
      { tick: 9, op: 'attack', team: 0, target: 'minion', serial: 3 },
      { tick: 9, op: 'attack', team: 1, target: 'champion', serial: 0 },
      { tick: 20, op: 'stop', team: 0 },
      { tick: 21, op: 'recall', team: 1 },
    ]);
    expect(parseScenarios(base)[0]).toMatchObject({ bots: [null, null], playAs: null });
  });

  it('lists both libraries together when the second one is there', () => {
    const library = readLibrary(
      files({ 'scenarios.json': base, 'scenario_results.json': baseResults, 'scenarios_s3.json': s3, 'scenario_results_s3.json': s3Results }),
    );
    expect(library.scenarios.map((s) => s.id)).toEqual(['waves', 'duel']);
    expect(library.results.get('waves')?.history).toBeNull();
    expect(library.results.get('duel')).toMatchObject({ verdict: 'differs', history: { length: 1 } });
  });

  it('treats a missing second library as normal, with or without its results', () => {
    const alone = readLibrary(files({ 'scenarios.json': base, 'scenario_results.json': baseResults }));
    expect(alone.scenarios.map((s) => s.id)).toEqual(['waves']);
    const noResults = readLibrary(files({ 'scenarios.json': base, 'scenario_results.json': baseResults, 'scenarios_s3.json': s3 }));
    expect(noResults.scenarios.map((s) => s.id)).toEqual(['waves', 'duel']);
    expect(noResults.results.has('duel')).toBe(false);
  });

  it('stops on a missing first library, on an id used in both, and on a field it cannot follow, and says where', () => {
    expect(() => readLibrary(files({ 'scenarios.json': base }))).toThrow(/scenario_results\.json: the file is missing/);
    const twice = s3.replace('"duel"', '"waves"');
    expect(() =>
      readLibrary(files({ 'scenarios.json': base, 'scenario_results.json': baseResults, 'scenarios_s3.json': twice })),
    ).toThrow(/scenarios_s3\.json, scenario "waves": the id is already used/);
    expect(() => parseScenarios(s3.replace('"last_hitter"', '"freezer"'), 'scenarios_s3.json')).toThrow(/scenarios_s3\.json, scenario "duel": a controller/);
    expect(() => parseScenarios(s3.replace('"play_as":0', '"play_as":2'))).toThrow(/"play_as" must be 0, 1 or null/);
    expect(() => parseScenarios(s3.replace('"target":"champion"', '"target":"fountain"'))).toThrow(/command 5: "target" must be one of/);
    expect(() => parseScenarios(s3.replace('"op":"recall"', '"op":"dance"'))).toThrow(/"op" is "dance"/);
  });

  it('runs a scenario read from a file with the controller and the played champion it names', async () => {
    const sim = await simulation();
    sim.startScenario(parseScenarios(s3, 'scenarios_s3.json')[0]);
    sim.setRunning(false);
    expect(sim.getStatus()).toMatchObject({ control: 0, bots: [null, 'last_hitter'] });
    sim.runTicks(8);
    expect(sim.getStatus().champions[0]).toMatchObject({ order: 'move', destinationX: -200.5 });
    expect(sim.getStatus().champions[1].level).toBe(4);
  });
});
