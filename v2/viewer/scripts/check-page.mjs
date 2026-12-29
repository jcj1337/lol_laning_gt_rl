// Drives the real page in headless Edge over the DevTools protocol: takes the review screenshots and
// walks the controls (playing a champion with the mouse and the keys, hand tools, capacity failure, a scenario
// with its plot and inspector, replay save, load, verified and diverged playback).
// Usage: node scripts/check-page.mjs [base URL] [output folder]. The viewer must already be served.
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const viewer = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const base = process.argv[2] ?? 'http://localhost:5184/';
const out = resolve(process.argv[3] ?? join(viewer, '..', '..', 'runs', 'v2', 's3', 'viewer'));
const edge = process.env.EDGE ?? 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
const port = 9377;

mkdirSync(out, { recursive: true });
const profile = mkdtempSync(join(tmpdir(), 'lanesim-edge-'));
const downloads = mkdtempSync(join(tmpdir(), 'lanesim-downloads-'));
const browser = spawn(edge, ['--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, 'about:blank'], {
  stdio: 'ignore',
});

const sleep = (ms) => new Promise((done) => setTimeout(done, ms));
const failures = [];
const pageErrors = [];

async function until(what, check, timeoutMs = 20_000) {
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    const value = await check();
    if (value) {
      return value;
    }
    if (Date.now() > deadline) {
      throw new Error(`timed out waiting for ${what}`);
    }
    await sleep(50);
  }
}

async function connect() {
  const targets = await until('the browser', () =>
    fetch(`http://127.0.0.1:${port}/json`).then(
      (response) => response.json(),
      () => null,
    ),
  );
  const socket = new WebSocket(targets.find((target) => target.type === 'page').webSocketDebuggerUrl);
  await new Promise((done) => socket.addEventListener('open', done, { once: true }));
  let nextId = 0;
  const waiting = new Map();
  socket.addEventListener('message', (event) => {
    const message = JSON.parse(event.data);
    if (message.id !== undefined) {
      const { done, fail } = waiting.get(message.id);
      waiting.delete(message.id);
      message.error ? fail(new Error(message.error.message)) : done(message.result);
    } else if (message.method === 'Runtime.exceptionThrown') {
      pageErrors.push(message.params.exceptionDetails.exception?.description ?? message.params.exceptionDetails.text);
    } else if (message.method === 'Log.entryAdded' && message.params.entry.level === 'error') {
      pageErrors.push(message.params.entry.text);
    }
  });
  return (method, params = {}) =>
    new Promise((done, fail) => {
      nextId += 1;
      waiting.set(nextId, { done, fail });
      socket.send(JSON.stringify({ id: nextId, method, params }));
    });
}

const send = await connect();
await send('Page.enable');
await send('Runtime.enable');
await send('Log.enable');
await send('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: downloads });

async function evaluate(expression) {
  const { result, exceptionDetails } = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
  if (exceptionDetails) {
    throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text);
  }
  return result.value;
}

const frames = () => evaluate('new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(() => done(true))))');
const text = (selector) => evaluate(`document.querySelector(${JSON.stringify(selector)})?.textContent ?? null`);

async function open(query, width, height, deviceScaleFactor = 1) {
  await send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor, mobile: false });
  await send('Page.navigate', { url: `${base}?${query}` });
  await until('the page to start', () => evaluate('document.querySelector(".dock") !== null').catch(() => false));
  await frames();
}

async function shot(name) {
  await frames();
  const { data } = await send('Page.captureScreenshot', { format: 'png' });
  const path = join(out, `${name}.png`);
  writeFileSync(path, Buffer.from(data, 'base64'));
  console.log(`screenshot  ${path}`);
}

async function mouse(type, x, y, extra = {}) {
  await send('Input.dispatchMouseEvent', {
    type,
    x,
    y,
    button: 'left',
    buttons: type === 'mouseReleased' ? 0 : 1,
    clickCount: 1,
    ...extra,
  });
}

async function click(x, y) {
  await mouse('mouseMoved', x, y, { button: 'none', buttons: 0 });
  await mouse('mousePressed', x, y);
  await mouse('mouseReleased', x, y);
}

async function rightClick(x, y) {
  await mouse('mouseMoved', x, y, { button: 'none', buttons: 0 });
  await mouse('mousePressed', x, y, { button: 'right', buttons: 2 });
  await mouse('mouseReleased', x, y, { button: 'right', buttons: 0 });
}

async function clickButton(label, scope = 'body') {
  const box = await evaluate(`(() => {
    const button = [...document.querySelectorAll(${JSON.stringify(`${scope} button`)})].find((b) => (b.getAttribute('aria-label') ?? b.textContent).trim() === ${JSON.stringify(label)});
    if (!button) return null;
    button.scrollIntoView({ block: 'nearest' });
    const r = button.getBoundingClientRect();
    return { x: r.x + r.width / 2, y: r.y + r.height / 2, disabled: button.disabled };
  })()`);
  if (box === null) {
    throw new Error(`no button "${label}" in ${scope}`);
  }
  await click(box.x, box.y);
  await evaluate('document.activeElement?.blur()');
  return box;
}

async function key(keyName, code, textValue) {
  await send('Input.dispatchKeyEvent', { type: 'keyDown', key: keyName, code, text: textValue });
  await send('Input.dispatchKeyEvent', { type: 'keyUp', key: keyName, code });
}

function expect(what, ok, detail = '') {
  console.log(`${ok ? 'pass' : 'FAIL'}        ${what}${detail === '' ? '' : `  (${detail})`}`);
  if (!ok) {
    failures.push(what);
  }
}

const tickText = () => text('.clock .quiet');
const countsText = () => evaluate('[...document.querySelectorAll(".team-count")].map((e) => e.textContent).join(" ")');
const counts = async () => (await countsText()).split(' ').map(Number);
// The page publishes its simulation for this script, so it can read the engine's state and find units on screen.
const sim = (expression) => evaluate(`(() => { const { sim, scene } = window.lanesim; return ${expression}; })()`);
const state = () => sim('JSON.parse(JSON.stringify(sim.getStatus()))');
const screenOf = (x, y) => sim(`scene.screenOf(${x}, ${y})`);

async function setFile(path) {
  const { root } = await send('DOM.getDocument');
  const { nodeId } = await send('DOM.querySelector', { nodeId: root.nodeId, selector: 'input[type=file]' });
  await send('DOM.setFileInputFiles', { nodeId, files: [path] });
}

async function clickSelector(selector) {
  const box = await evaluate(`(() => { const e = document.querySelector(${JSON.stringify(selector)}); if (!e) return null; e.scrollIntoView({ block: "nearest" }); const r = e.getBoundingClientRect(); return { x: r.x + r.width / 2, y: r.y + r.height / 2 }; })()`);
  if (box === null) {
    throw new Error(`nothing matches ${selector}`);
  }
  await click(box.x, box.y);
  await evaluate('document.activeElement?.blur()');
}

// Plays team 0's champion with real mouse and key events, in one colour theme.
async function playChampion(theme) {
  const champion = (team) => sim(`JSON.parse(JSON.stringify(sim.getStatus().champions[${team}]))`);
  const step = () => key('.', 'Period', '.');
  const runUntil = async (what, condition, timeoutMs = 60_000) => {
    await key(' ', 'Space', ' ');
    await until(what, () => sim(condition), timeoutMs);
    await key(' ', 'Space', ' ');
  };

  await open(`paused=1&view=mid&theme=${theme}`, 1440, 900);
  await evaluate('window.addEventListener("contextmenu", (event) => { window.__menuPrevented = event.defaultPrevented; })');
  await clickButton('Play', '.modes');
  expect(`[${theme}] the play tool asks for a champion to control`, (await text('.hint'))?.includes('Choose the champion you control'), await text('.hint'));
  expect(`[${theme}] both champions start at their fountains`, (await champion(0)).x === -9800 && (await champion(1)).x === 9800);

  await clickButton('Team 0', '.control');
  await clickSelector('.buy-dorans_ring');
  await step();
  const bought = await champion(0);
  const ring = await sim('sim.items.findIndex((item) => item.key === "dorans_ring")');
  expect(`[${theme}] a click in the shop buys a ring at the fountain`, bought.items[ring] === 1 && bought.spendableGold === 10000, (await text('.shop summary')) ?? '');
  await shot(`play-shop-${theme}`);

  await clickSelector('.quick-start');
  await step();
  expect(`[${theme}] the shop is closed in the lane`, await evaluate('[...document.querySelectorAll(".buy")].every((button) => button.disabled)'));
  const outer = await sim('sim.lane.outerTowerX');
  const placed = [await champion(0), await champion(1)];
  expect(`[${theme}] the quick start puts both champions at their outer towers`, placed[0].x === -outer && placed[1].x === outer, `${placed[0].x}, ${placed[1].x}`);

  await clickButton('Team 0', '.control');
  expect(`[${theme}] taking control of team 0 is part of the session`, (await state()).control === 0 && (await text('.hud'))?.includes('you'), await text('.hud'));
  await evaluate('(() => { const select = document.querySelector(".bot-1"); select.value = "passive"; select.dispatchEvent(new Event("change", { bubbles: true })); })()');
  expect(`[${theme}] team 1 gets a scripted controller`, (await state()).bots[1] === 'passive' && (await sim('sim.engine.bot(1)')) === 'passive' && (await sim('sim.engine.bot(0)')) === null);

  const logged = (await state()).handCommands;
  const ground = await screenOf(-1250, 220);
  await rightClick(ground.x, ground.y);
  expect(`[${theme}] a right click on the ground records one order`, (await state()).handCommands === logged + 1, String((await state()).handCommands));
  expect(`[${theme}] the browser's menu is kept off the lane`, (await evaluate('window.__menuPrevented')) !== false, String(await evaluate('window.__menuPrevented')));
  await step();
  const ordered = await champion(0);
  expect(
    `[${theme}] the engine reports the move order and its destination`,
    ordered.order === 'move' && Math.abs(ordered.destinationX + 1250) < 8 && Math.abs(ordered.destinationY - 220) < 8,
    `${ordered.order} to ${ordered.destinationX}, ${ordered.destinationY}`,
  );
  await runUntil('the champion to walk a part of the way', `sim.getStatus().champions[0].x > ${placed[0].x + 200}`);
  await mouse('mouseMoved', ground.x + 60, ground.y - 160, { button: 'none', buttons: 0 });
  await shot(`play-move-${theme}`);
  await runUntil('the champion to arrive', 'sim.getStatus().champions[0].order === "none"');
  const arrived = await champion(0);
  expect(
    `[${theme}] the champion moved to the clicked point`,
    Math.abs(arrived.x + 1250) < 8 && Math.abs(arrived.y - 220) < 8,
    `x ${arrived.x}, y ${arrived.y}`,
  );

  await key('q', 'KeyQ', 'q');
  await step();
  const cast = await sim('sim.frame().areas.map((area) => ({ ...area }))');
  expect(`[${theme}] Q marks the ground at the cursor and pays the mana`, cast.length === 1 && cast[0].team === 0 && (await champion(0)).mana < arrived.mana, JSON.stringify(cast));
  await sim('sim.runTicks(9)');
  await shot(`play-cast-${theme}`);

  // Nothing is near yet, so no damage interrupts the recall.
  await key('b', 'KeyB', 'b');
  await step();
  expect(`[${theme}] B starts a recall`, (await champion(0)).order === 'recall' && (await champion(0)).recallEndsAt > 0);
  await runUntil('the recall to run for a while', `sim.getStatus().champions[0].recallEndsAt - sim.getStatus().tick * sim.engine.subticksPerTick < 5 * sim.engine.ticksPerSecond * sim.engine.subticksPerTick`);
  expect(`[${theme}] the recall is still channelled, and the panel counts it down`, (await champion(0)).order === 'recall' && (await text('.hud'))?.includes('At the fountain in'), await text('.hud'));
  await shot(`play-recall-${theme}`);
  await key('s', 'KeyS', 's');
  await step();
  expect(`[${theme}] S stops the champion, and the recall with it`, (await champion(0)).order === 'none' && (await champion(0)).recallEndsAt === 0 && (await champion(0)).x === arrived.x);

  await sim('sim.place({ team: 1, kind: 0, x: -700, y: 60 })');
  await sim('sim.place({ team: 1, kind: 1, x: -560, y: -90 })');
  await step();
  const victim = await sim('sim.frame().minions.find((m) => m.team === 1 && m.kind === 0)');
  const aim = await screenOf(victim.x, victim.y);
  const beforeAttack = (await state()).handCommands;
  await mouse('mouseMoved', aim.x + 3, aim.y + 2, { button: 'none', buttons: 0 });
  const hover = await sim(`(() => { const r = (radius) => radius + 30; return sim.pickOrderTarget(${victim.x}, ${victim.y}, r); })()`);
  expect(`[${theme}] the cursor over an enemy minion names it as the target`, hover?.target === 'minion' && hover.serial === victim.serial);
  await shot(`play-hover-${theme}`);
  await rightClick(aim.x + 3, aim.y + 2);
  expect(`[${theme}] a right click on a minion records one order`, (await state()).handCommands === beforeAttack + 1);
  await step();
  const attacking = await champion(0);
  expect(
    `[${theme}] the engine reports the attack order on the clicked minion`,
    attacking.order === 'attack' && attacking.target.kind === 'minion' && attacking.target.serial === victim.serial,
    JSON.stringify(attacking.target),
  );
  await runUntil('the champion to wind up', 'sim.getStatus().champions[0].windingUp');
  await shot(`play-attack-${theme}`);
  await runUntil(
    'the champion to hurt or kill the minion',
    `(() => { const m = sim.frame().minions.find((m) => m.team === 1 && m.serial === ${victim.serial}); return m === undefined || m.hp < m.maxHp; })()`,
  );
  const hud = await text('.hud');
  expect(`[${theme}] the panel shows the champion's numbers`, ['HP', 'XP', 'Gold', 'Creep score', 'Next attack', 'Mana', 'Orb', 'Order', 'Level 1'].every((part) => hud.includes(part)), hud);

  const self = await champion(0);
  const body = await screenOf(self.x, self.y);
  await click(body.x, body.y);
  await until('the inspector', () => text('.inspector'));
  const pinned = await text('.inspector');
  expect(
    `[${theme}] a click on a champion pins it with its fields`,
    pinned.includes('Team 0 champion') && ['Attack period', 'Armor', 'Creep score', 'Recall', 'Minions help against it'].every((part) => pinned.includes(part)),
    pinned.slice(0, 60),
  );
  await shot(`play-inspector-${theme}`);
  await clickButton('Unpin');
  expect(`[${theme}] the champion is unpinned again`, (await text('.inspector')) === null);
  await key('s', 'KeyS', 's');
  await step();

  await sim('sim.order({ op: "attack", target: "minion", serial: 4000 })');
  expect(`[${theme}] a refused order shows the engine's reason`, (await text('.hint'))?.includes('not alive or cannot be attacked'), await text('.hint'));

  await clickSelector('.play-check input');
  await frames();
  const followed = await champion(0);
  const where = await screenOf(followed.x, followed.y);
  const free = await evaluate('(() => { const l = document.querySelector(".side-left").getBoundingClientRect().right; const r = document.querySelector(".side-right").getBoundingClientRect().left; return (l + r) / 2; })()');
  expect(`[${theme}] the view follows the controlled champion`, Math.abs(where.x - free) < 40, `${where.x} against ${free}`);
  await shot(`play-follow-${theme}`);

  await clickSelector('.agent-timing');
  expect(`[${theme}] agent timing says that it is an approximation`, (await text('.play'))?.includes('approximation') && (await state()).agentTiming);
  const far = await screenOf(followed.x + 500, 0);
  await sim('sim.runTicks((4 - (sim.engine.tick() % 4)) % 4 + 1)');
  await rightClick(far.x, far.y);
  const held = await state();
  expect(`[${theme}] with agent timing an order waits for a decision tick`, held.waitingOrder !== null && held.tick % 4 !== held.decisionPhase, `tick ${held.tick}, ${held.waitingOrder}`);
  await sim('sim.runTicks(12)');
  const late = await state();
  expect(
    `[${theme}] the order went out, and the lane is drawn 5 ticks late`,
    late.waitingOrder === null && late.champions[0].order === 'move' && late.shownTick === late.tick - 5 && (await text('.hud'))?.includes('5 ticks late'),
    `shown ${late.shownTick} at ${late.tick}`,
  );
  await shot(`play-agent-timing-${theme}`);
  await clickSelector('.agent-timing');

  const end = await state();
  await sim('sim.replayFromStart()');
  await sim('sim.setRunning(false)');
  await sim(`sim.runTicks(${end.tick} - sim.engine.tick())`);
  const again = await state();
  expect(
    `[${theme}] replaying with the changes repeats the orders and the controllers`,
    again.digest === end.digest && again.refused.length === 0 && again.control === 0 && again.bots[1] === 'passive',
    `${again.handCommands} entries, ${JSON.stringify(again.refused)}`,
  );

  // With no minion near, the enemy outer tower aims at the champion.
  const tower = await sim('sim.frame().towers.find((t) => t.team === 1 && t.slot === 0)');
  await sim(`sim.startScenario({ id: "under-tower", group: "Check", title: "A champion under the enemy tower", setup: "", watch: "", prediction: "", ruleset: [["waves.first_spawn_ms", 3600000]], startSeconds: 0, durationSeconds: 60, compareWith: null, bots: [null, "still"], playAs: 0, commands: [{ tick: 0, op: "place_champion", team: 0, x: ${tower.x - 420}, y: 60 }] })`);
  await sim('sim.setRunning(false)');
  expect(`[${theme}] a scenario starts with the champion it lets the page control`, (await state()).control === 0 && (await state()).bots[1] === 'still');
  await runUntil('the tower to hit the champion twice in a row', 'sim.frame().towers.some((t) => t.team === 1 && t.slot === 0 && t.ramp >= 2 && t.target.kind === "champion")');
  await mouse('mouseMoved', 720, 80, { button: 'none', buttons: 0 });
  await shot(`play-tower-${theme}`);
  await clickButton('8 times speed');
  await runUntil('the champion to die', '!sim.getStatus().champions[0].alive');
  await clickButton('1 times speed');
  const dead = await champion(0);
  expect(
    `[${theme}] a dead champion waits at its fountain, and the panel counts down to its respawn`,
    dead.x === -9800 && dead.respawnAt > 0 && (await text('.hud'))?.includes('Respawns in'),
    await text('.hud'),
  );
  await sim('sim.order({ op: "stop" })');
  expect(`[${theme}] an order for a dead champion shows the engine's reason`, (await text('.hint'))?.includes('champion that is dead'), await text('.hint'));
  await clickButton('Whole lane');
  await shot(`play-dead-${theme}`);
}

// A minion of the current tick that is drawn in the free part of the lane, with where it is on screen.
async function visibleMinion(filter = 'true') {
  return sim(`(() => { const free = document.querySelector(".middle").getBoundingClientRect(); const left = document.querySelector(".side-left").getBoundingClientRect().right; const right = document.querySelector(".side-right").getBoundingClientRect().left; for (const m of sim.frame().minions) { if (!(${filter})) continue; const s = scene.screenOf(m.x, m.y); if (s.x > left + 20 && s.x < right - 20 && s.y > free.top + 20 && s.y < free.bottom - 20) return { ...m, sx: s.x, sy: s.y }; } return null; })()`);
}

try {
  const shots = [
    ['mid-light', 'tick=1800&paused=1&view=mid&theme=light', 1440, 900],
    ['mid-dark', 'tick=1800&paused=1&view=mid&theme=dark', 1440, 900],
    ['lane-light', 'tick=3000&paused=1&view=lane&theme=light', 1440, 900],
    ['lane-dark', 'tick=3000&paused=1&view=lane&theme=dark', 1440, 900],
    ['narrow-mid-dark', 'tick=1800&paused=1&view=mid&theme=dark', 900, 900],
    ['narrow-lane-light', 'tick=3000&paused=1&view=lane&theme=light', 900, 700],
    ['start-light', 'paused=1&theme=light', 1440, 900],
    ['wide-mid-dark', 'tick=1800&paused=1&view=mid&theme=dark', 1920, 1080],
    ['mid-dark-2x', 'tick=1800&paused=1&view=mid&theme=dark', 1440, 900, 2],
  ];
  for (const [name, query, width, height, deviceScaleFactor] of shots) {
    await open(query, width, height, deviceScaleFactor);
    await shot(name);
  }

  await playChampion('dark');
  await playChampion('light');

  await open('tick=1620&paused=1&view=mid&theme=dark', 1440, 900);
  expect('?tick=1620&paused=1 opens paused at tick 1,620', (await tickText()) === 'tick 1,620', await tickText());
  await sleep(300);
  expect('a paused game stays on its tick', (await tickText()) === 'tick 1,620');

  await key('.', 'Period', '.');
  expect('"." steps one tick', (await tickText()) === 'tick 1,621', await tickText());
  await key(' ', 'Space', ' ');
  await until('the game to run', async () => (await tickText()) !== 'tick 1,621');
  await key(' ', 'Space', ' ');
  const paused = await tickText();
  await sleep(200);
  expect('space plays and pauses', (await tickText()) === paused && paused !== 'tick 1,621', paused);
  await key('+', 'Equal', '+');
  await key('+', 'Equal', '+');
  expect('"+" raises the speed', (await text('.speed-value')) === '4×', await text('.speed-value'));
  await key('-', 'Minus', '-');
  expect('"-" lowers the speed', (await text('.speed-value')) === '2×', await text('.speed-value'));
  await clickButton('0.25 times speed');
  expect('a speed button sets the speed', (await text('.speed-value')) === '0.25×', await text('.speed-value'));

  const before = await counts();
  await clickButton('Place', '.modes');
  await clickButton('Team 1');
  await clickButton('Siege');
  expect('choosing a kind explains the tool', (await text('.hint'))?.includes('siege minion for team 1'), await text('.hint'));
  const spot = await screenOf(1200, 350);
  await click(spot.x, spot.y);
  expect('a minion placed while paused is counted', (await countsText()) === `${before[0]} ${before[1] + 1}`, await countsText());
  expect('the hint says the placed minion appears on the next tick', (await text('.hint'))?.includes('appears on the next tick'), await text('.hint'));
  await mouse('mouseMoved', spot.x - 150, spot.y - 60, { button: 'none', buttons: 0 });
  await shot('place-queued');
  await key('.', 'Period', '.');
  const placed = await sim('sim.frame().minions.some((m) => m.team === 1 && m.kind === 2 && Math.abs(m.y - 350) < 30)');
  expect('the placed minion is alive after one step', placed);

  await send('Input.dispatchMouseEvent', { type: 'mouseWheel', x: 720, y: 330, deltaX: 0, deltaY: -600 });
  const after = await countsText();
  await mouse('mouseMoved', 800, 330, { button: 'none', buttons: 0 });
  await mouse('mousePressed', 800, 330);
  await mouse('mouseMoved', 700, 310);
  await mouse('mouseReleased', 700, 310);
  expect('dragging the lane does not place a minion', (await countsText()) === after, await countsText());
  await shot('zoomed-dark');
  await clickButton('Midpoint');
  await key('Escape', 'Escape');

  // A team that is full when a wave is due stops the game. The wave of 1:00 spawns at tick 1,800.
  await open('tick=1797&paused=1&view=mid&theme=dark', 1440, 900);
  await sim('(() => { for (let i = 0; sim.placeBlocked(1) === null && i < 60; i += 1) sim.place({ team: 1, kind: 1, x: 2600 + i * 60, y: -300 }); })()');
  expect('team 1 fills to 48', (await counts())[1] === 48, await countsText());
  await clickButton('Place', '.modes');
  await clickButton('Team 1');
  const blocked = await evaluate('[...document.querySelectorAll(".kinds button")].every((b) => b.disabled)');
  expect(
    'the place tool is disabled with its reason when the team is full',
    blocked && (await text('.hint'))?.includes('full'),
    await text('.hint'),
  );
  await key('.', 'Period', '.');
  await shot('team-full');
  await key(' ', 'Space', ' ');
  await until('the capacity failure', () => text('.session'), 30_000);
  expect(
    'a failed game says why and offers a restart',
    (await text('.session'))?.includes('Game stopped'),
    await text('.session'),
  );
  await shot('failure');
  await clickButton('Restart');
  await until('the restart', async () => (await text('.session')) === null);
  expect('restart begins a running game near tick 0', Number((await tickText()).replace(/\D/g, '')) < 400, await tickText());

  // The scenario library: choose the first scenario, let it run, and see minions fight.
  await open('view=mid&theme=dark', 1440, 900);
  const firstScenario = await evaluate('document.querySelector(".scenario-item[data-scenario]")?.dataset.scenario ?? null');
  expect('the scenario list offers scenarios', firstScenario !== null);
  const listed = await evaluate('document.querySelectorAll(".scenario-item[data-scenario]").length');
  await clickSelector(`.scenario-item[data-scenario="${firstScenario}"]`);
  await until('the scenario to start', async () => (await state()).session.kind === 'scenario');
  const started = await state();
  const info = await text('.scenario-info');
  expect(
    'a chosen scenario shows its setup, what to watch, its prediction and the measured result',
    ['Setup', 'What to watch', 'Prediction', 'Measured'].every((part) => info.includes(part)),
    `${listed} scenarios listed`,
  );
  expect('the scenario has no refused command', started.refused.length === 0, JSON.stringify(started.refused));
  await clickButton('16 times speed');
  const fight = await until(
    'minions to fight',
    () =>
      sim(
        '(() => { const f = sim.frame(); const hurt = f.minions.some((m) => m.hp < m.maxHp); const shots = f.projectiles.length; window.__seen = window.__seen || { hurt: false, shot: false, target: false }; window.__seen.hurt ||= hurt; window.__seen.shot ||= shots > 0; window.__seen.target ||= f.minions.some((m) => m.target.kind !== "none"); return window.__seen.hurt && window.__seen.shot && window.__seen.target && hurt && shots > 0 ? window.__seen : null; })()',
      ),
    90_000,
  );
  expect('in a scenario, minions take targets, lose HP and fire shots', fight.hurt && fight.shot && fight.target);
  await key(' ', 'Space', ' ');
  await clickButton('1 times speed');
  const samples = Number(await evaluate('document.querySelector(".plot").dataset.samples'));
  const fighting = await state();
  expect('the plot has a sample for every 15 ticks', samples === Math.floor(fighting.tick / 15) + 1, `${samples} samples at tick ${fighting.tick}`);
  expect('the live numbers show both teams', (await text('.numbers'))?.includes('Team 0') && (await text('.numbers')).includes('Next wave spawns in'));
  expect('the plot readout shows this run', (await text('.plot-readout'))?.includes('This run'), await text('.plot-readout'));
  await shot('scenario-plot');

  const target = await until('a minion in view', () => visibleMinion('m.hp < m.maxHp'), 5_000).catch(() => visibleMinion());
  await click(target.sx, target.sy);
  await until('the inspector', () => text('.inspector'));
  const pinned = await text('.inspector');
  expect(
    'clicking a minion pins it in the inspector',
    pinned.toLowerCase().includes(`team ${target.team}`) && pinned.includes(String(target.serial)) && pinned.includes('HP') && pinned.includes('Next attack'),
    pinned.slice(0, 80),
  );
  await shot('inspector');

  // Zoom in on the pinned minion and switch every overlay on.
  await send('Input.dispatchMouseEvent', { type: 'mouseWheel', x: target.sx, y: target.sy, deltaX: 0, deltaY: -520 });
  await evaluate('document.querySelectorAll(".overlay-grid input").forEach((box) => { if (!box.checked) box.click(); })');
  await mouse('mouseMoved', 720, 80, { button: 'none', buttons: 0 });
  await shot('fight-overlays');
  await clickButton('Midpoint');

  // The hand tools: remove one minion, damage another, and both are commands of the session.
  const doomed = await visibleMinion();
  await clickButton('Remove', '.modes');
  await click(doomed.sx, doomed.sy);
  expect('removing waits for the next tick', (await state()).pendingHand === 1, await text('.hint'));
  await key('.', 'Period', '.');
  const stillThere = await sim(`sim.frame().minions.some((m) => m.team === ${doomed.team} && m.serial === ${doomed.serial})`);
  expect('the remove tool takes the clicked minion off the lane', !stillThere);
  const hurt = await visibleMinion('m.hp > 5000');
  await clickButton('Damage', '.modes');
  await clickButton('Down to');
  await evaluate('(() => { const input = document.querySelector(".damage-amount"); Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set.call(input, "20"); input.dispatchEvent(new Event("input", { bubbles: true })); })()');
  await click(hurt.sx, hurt.sy);
  await key('.', 'Period', '.');
  const hpAfter = await sim(`sim.frame().minions.find((m) => m.team === ${hurt.team} && m.serial === ${hurt.serial})?.hp ?? -1`);
  expect('the damage tool brings the clicked minion down to the chosen HP', hpAfter === -1 || hpAfter <= 2000, `${hpAfter}, ${await text('.hint')}`);
  expect('hand actions are counted as commands of the session', (await state()).handCommands === 2, String((await state()).handCommands));
  await key('Escape', 'Escape');

  await clickButton('Pin this run');
  expect('pinning the run overlays it on the plot', (await evaluate('document.querySelector(".plot-head select").value')) === 'pinned');
  const beforeSeek = (await state()).tick;
  const plotBox = await evaluate('(() => { const r = document.querySelector(".plot-canvas").getBoundingClientRect(); return { x: r.x, y: r.y, width: r.width, height: r.height }; })()');
  await mouse('mouseMoved', plotBox.x + 80, plotBox.y + 60, { button: 'none', buttons: 0 });
  await frames();
  expect('hovering the plot shows the values at that time', (await text('.plot-time'))?.startsWith('At'), await text('.plot-time'));
  await shot('plot-compare');
  await click(plotBox.x + 80, plotBox.y + 60);
  const afterSeek = (await state()).tick;
  expect('clicking the plot goes to that time by running the session again', afterSeek < beforeSeek && afterSeek > 0, `${beforeSeek} to ${afterSeek}`);
  expect('a seek keeps the hand actions of the session', (await state()).handCommands === 2);
  await clickButton('Replay with my changes');
  const again = await state();
  expect(
    'replaying with the changes starts the scenario again, running, with the hand actions kept',
    again.running && again.handCommands === 2 && again.tick >= started.tick && again.refused.length === 0,
    `tick ${again.tick}, ${JSON.stringify(again.refused)}`,
  );
  await clickButton('Reset');
  await until('the reset', async () => (await state()).handCommands === 0);
  expect('reset drops the hand actions and starts the scenario again', (await state()).session.kind === 'scenario');
  await clickButton('30 s');
  expect('skipping runs 30 seconds at once', (await state()).tick >= started.tick + 900, String((await state()).tick));
  await clickSelector('.scenario-item:not([data-scenario])');
  await until('free play', async () => (await state()).session.kind === 'free');
  expect('free play starts the standard game at tick 0', (await state()).tick < 400);

  await open('tick=2000&paused=1&view=lane&theme=light', 1440, 900);
  await clickButton('Save');
  const saved = await until('the replay download', () => {
    const name = readdirSync(downloads).find((file) => file.endsWith('.lsreplay'));
    return name ? join(downloads, name) : null;
  });
  expect('save downloads a .lsreplay file', saved.endsWith('lanesim-tick-2000.lsreplay'), saved);

  await setFile(saved);
  await until('the playback', async () => (await text('.session'))?.includes('Playback'));
  expect('a loaded replay shows its length', (await text('.session')).includes('2,000 ticks'), await text('.session'));
  expect(
    'the hand tools are disabled during a playback',
    await evaluate('[...document.querySelectorAll(".modes button")].slice(1).every((b) => b.disabled)'),
  );
  await shot('playback-light');
  await clickButton('16 times speed');
  await until('the playback to end', async () => (await text('.session'))?.includes('Verified'), 30_000);
  expect('the playback ends verified at its last tick', (await tickText()) === 'tick 2,000', await tickText());
  await shot('playback-verified');

  const bytes = readFileSync(saved);
  bytes[bytes.length - 5] ^= 0x01;
  const damaged = join(downloads, 'damaged.lsreplay');
  writeFileSync(damaged, bytes);
  await setFile(damaged);
  await until('the damaged playback to end', async () => (await text('.session'))?.includes('Diverged'), 30_000);
  expect('a replay with a changed digest ends diverged', true);
  await shot('playback-diverged');

  const junk = join(downloads, 'junk.lsreplay');
  writeFileSync(junk, 'not a replay');
  await setFile(junk);
  await until('the refusal', async () => (await text('.hint'))?.includes('junk.lsreplay'));
  expect('a file that is not a replay is refused with the engine message', true, await text('.hint'));

  // Set by the stage's acceptance script to a replay that the Python package recorded. Without it this check is skipped.
  const fromPython = process.env.LANESIM_PYTHON_REPLAY;
  if (fromPython) {
    await setFile(fromPython);
    await until('the Python replay to end', async () => (await text('.session'))?.includes('Verified'), 90_000);
    const length = await sim('sim.engine.replayTicks()');
    expect('a replay recorded in Python plays back verified in the page', (await state()).tick === length, await tickText());
    await shot('playback-python');
  } else {
    console.log('skip        the Python replay check: LANESIM_PYTHON_REPLAY is not set');
  }

  await clickButton('Back to a live game');
  await until('the live game', async () => (await text('.session')) === null);
  await evaluate('document.querySelector(".details-toggle").click()');
  await until('the details', () => text('.details'));
  const details = await text('.details');
  expect('details show the full digests and the ruleset', /[0-9a-f]{64}/.test(details) && details.includes('lane.half_width'));
  await key(' ', 'Space', ' ');
  await shot('details-light');

  expect('the page logged no errors', pageErrors.length === 0, pageErrors.join(' | '));
} catch (error) {
  failures.push(error.message);
  console.log(`FAIL        ${error.message}`);
  await shot('at-failure').catch(() => {});
} finally {
  browser.kill();
  await sleep(500);
  for (const folder of [profile, downloads]) {
    if (existsSync(folder)) {
      rmSync(folder, { recursive: true, force: true, maxRetries: 5 });
    }
  }
}

console.log(failures.length === 0 ? '\nall page checks passed' : `\n${failures.length} page check(s) failed`);
process.exit(failures.length === 0 ? 0 : 1);
