// Drives the real page in headless Edge over the DevTools protocol: takes the review screenshots and
// walks the controls (place tool, capacity failure, replay save, load, verified and diverged playback).
// Usage: node scripts/check-page.mjs [base URL] [output folder]. The viewer must already be served.
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const viewer = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const base = process.argv[2] ?? 'http://localhost:5184/';
const out = resolve(process.argv[3] ?? join(viewer, '..', '..', 'runs', 'v2', 's1', 'viewer'));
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

async function clickButton(label) {
  const box = await evaluate(`(() => {
    const button = [...document.querySelectorAll('button')].find((b) => (b.getAttribute('aria-label') ?? b.textContent).trim() === ${JSON.stringify(label)});
    if (!button) return null;
    const r = button.getBoundingClientRect();
    return { x: r.x + r.width / 2, y: r.y + r.height / 2, disabled: button.disabled };
  })()`);
  if (box === null) {
    throw new Error(`no button "${label}"`);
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

async function setFile(path) {
  const { root } = await send('DOM.getDocument');
  const { nodeId } = await send('DOM.querySelector', { nodeId: root.nodeId, selector: 'input[type=file]' });
  await send('DOM.setFileInputFiles', { nodeId, files: [path] });
}

try {
  const shots = [
    ['mid-light', 'tick=1620&paused=1&view=mid&theme=light', 1440, 900],
    ['mid-dark', 'tick=1620&paused=1&view=mid&theme=dark', 1440, 900],
    ['lane-light', 'tick=3000&paused=1&view=lane&theme=light', 1440, 900],
    ['lane-dark', 'tick=3000&paused=1&view=lane&theme=dark', 1440, 900],
    ['narrow-mid-dark', 'tick=1620&paused=1&view=mid&theme=dark', 900, 900],
    ['narrow-lane-light', 'tick=3000&paused=1&view=lane&theme=light', 900, 700],
    ['start-light', 'paused=1&theme=light', 1440, 900],
    ['mid-dark-2x', 'tick=1620&paused=1&view=mid&theme=dark', 1440, 900, 2],
  ];
  for (const [name, query, width, height, deviceScaleFactor] of shots) {
    await open(query, width, height, deviceScaleFactor);
    await shot(name);
  }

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

  await clickButton('Team 1');
  await clickButton('Siege');
  expect('choosing a kind explains the tool', (await text('.hint'))?.includes('siege minion for team 1'), await text('.hint'));
  await click(500, 330);
  expect('a minion placed while paused is counted', (await countsText()) === '6 7', await countsText());
  await mouse('mouseMoved', 700, 520, { button: 'none', buttons: 0 });
  await shot('place-queued');
  await key('.', 'Period', '.');
  expect('the placed minion is alive after one step', (await countsText()) === '6 7', await countsText());

  await send('Input.dispatchMouseEvent', { type: 'mouseWheel', x: 720, y: 430, deltaX: 0, deltaY: -600 });
  await mouse('mouseMoved', 900, 430, { button: 'none', buttons: 0 });
  await mouse('mousePressed', 900, 430);
  await mouse('mouseMoved', 700, 400);
  await mouse('mouseReleased', 700, 400);
  expect('dragging the lane does not place a minion', (await countsText()) === '6 7', await countsText());
  await shot('zoomed-dark');
  await clickButton('Midpoint');

  for (let i = 0; i < 41; i += 1) {
    await click(120 + i * 28, 300 + (i % 5) * 60);
  }
  expect('team 1 fills to 48', (await countsText()) === '6 48', await countsText());
  const blocked = await evaluate('[...document.querySelectorAll(".kinds button")].every((b) => b.disabled)');
  expect(
    'the place tool is disabled with its reason when the team is full',
    blocked && (await text('.hint'))?.includes('full'),
    await text('.hint'),
  );
  await key('.', 'Period', '.');
  await shot('team-full');

  for (let i = 0; i < 4; i += 1) {
    await key('+', 'Equal', '+');
  }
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
    'the place tool is disabled during a playback',
    await evaluate('[...document.querySelectorAll(".kinds button")].every((b) => b.disabled)'),
  );
  await shot('playback-light');
  for (let i = 0; i < 4; i += 1) {
    await key('+', 'Equal', '+');
  }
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

  // Set by v2/tools/accept_s1.sh to a replay that the Python package recorded.
  const fromPython = process.env.LANESIM_PYTHON_REPLAY;
  if (fromPython) {
    await setFile(fromPython);
    await until('the Python replay to end', async () => (await text('.session'))?.includes('Verified'), 90_000);
    expect('a replay recorded in Python plays back verified in the page', (await tickText()) === 'tick 6,000', await tickText());
    await shot('playback-python');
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
