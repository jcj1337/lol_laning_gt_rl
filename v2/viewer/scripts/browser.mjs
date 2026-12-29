// A headless Edge driven over the DevTools protocol, for the page checks: check-page.mjs for the lane and
// check-rift-page.mjs for the full map. It holds only what both need.
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const edge = process.env.EDGE ?? 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';

export const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

export async function until(what, check, timeoutMs = 20_000) {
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

/** Starts the browser. `ready` is a selector of the page that shows it has started. Screenshots go to `out`. */
export async function startBrowser({ base, out, ready }) {
  mkdirSync(out, { recursive: true });
  const profile = mkdtempSync(join(tmpdir(), 'lanesim-edge-'));
  const downloads = mkdtempSync(join(tmpdir(), 'lanesim-downloads-'));
  // Port 0 lets the browser choose a free one, which it writes into its profile. Two checks can run side by side.
  const browser = spawn(edge, ['--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profile}`, 'about:blank'], { stdio: 'ignore' });
  const failures = [];
  const pageErrors = [];

  const portFile = join(profile, 'DevToolsActivePort');
  const port = await until('the browser', () => existsSync(portFile) && readFileSync(portFile, 'utf8').split('\n')[0]);
  const page = await until('the first page', () =>
    fetch(`http://127.0.0.1:${port}/json`).then(
      async (response) => (await response.json()).find((target) => target.type === 'page'),
      () => null,
    ),
  );
  const socket = new WebSocket(page.webSocketDebuggerUrl);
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
  const send = (method, params = {}) =>
    new Promise((done, fail) => {
      nextId += 1;
      waiting.set(nextId, { done, fail });
      socket.send(JSON.stringify({ id: nextId, method, params }));
    });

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
    await until('the page to start', () => evaluate(`document.querySelector(${JSON.stringify(ready)}) !== null`).catch(() => false));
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

  async function setFile(path) {
    const { root } = await send('DOM.getDocument');
    const { nodeId } = await send('DOM.querySelector', { nodeId: root.nodeId, selector: 'input[type=file]' });
    await send('DOM.setFileInputFiles', { nodeId, files: [path] });
  }

  function expect(what, ok, detail = '') {
    console.log(`${ok ? 'pass' : 'FAIL'}        ${what}${detail === '' ? '' : `  (${detail})`}`);
    if (!ok) {
      failures.push(what);
    }
  }

  /** Runs the checks, closes the browser, removes its files, and ends the program with the result. */
  async function run(checks) {
    try {
      await checks();
      expect('the page logged no errors', pageErrors.length === 0, pageErrors.join(' | '));
    } catch (error) {
      failures.push(error.message);
      console.log(`FAIL        ${error.message}`);
      await shot('at-failure').catch(() => {});
    } finally {
      browser.kill();
      await sleep(500);
      for (const folder of [profile, downloads]) {
        rmSync(folder, { recursive: true, force: true, maxRetries: 20, retryDelay: 250 });
      }
    }
    console.log(failures.length === 0 ? '\nall page checks passed' : `\n${failures.length} page check(s) failed`);
    process.exit(failures.length === 0 ? 0 : 1);
  }

  return { send, evaluate, frames, text, open, shot, mouse, click, clickButton, key, setFile, expect, downloads, run };
}
