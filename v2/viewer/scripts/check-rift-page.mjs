// Drives the full map's page in headless Edge over the DevTools protocol: playback, seeking, the camera, the fog,
// the inspector and the replay file, and takes the review screenshots.
// Usage: node scripts/check-rift-page.mjs [URL of rift.html] [output folder] [replay file name].
// The viewer must already be served, with at least one replay in public/replays/rift.
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { sleep, startBrowser, until } from './browser.mjs';

const viewer = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const base = process.argv[2] ?? 'http://localhost:5184/rift.html';
const out = resolve(process.argv[3] ?? join(viewer, '..', '..', 'runs', 'v2', 'rift', 'viewer'));
const file = process.argv[4] ?? null;
const { evaluate, frames, text, open, shot, mouse, click, clickButton, key, setFile, expect, run, send } = await startBrowser({ base, out, ready: '.rift' });

// The page publishes its playback and its scene for this script.
const page = (expression) => evaluate(`(() => { const { playback, scene } = window.lanesimRift; const status = playback.getStatus(); return ${expression}; })()`);
const tick = () => page('playback.engine.tick()');
const arrived = () => until('the seek to end', () => page('status.seeking === null'));
async function goTo(target) {
  await page(`playback.seek(${target})`);
  await arrived();
  await frames();
}
async function openReplay(query) {
  await open([file === null ? '' : `replay=${file}`, 'theme=light', query].join('&'), 1600, 1000);
  await until('the replay to open', () => page('status.name !== null'));
  await arrived();
}
const wheel = (x, y, deltaY) => send('Input.dispatchMouseEvent', { type: 'mouseWheel', x, y, deltaX: 0, deltaY });
const box = (selector) => evaluate(`(() => { const r = document.querySelector(${JSON.stringify(selector)}).getBoundingClientRect(); return { x: r.x, y: r.y, width: r.width, height: r.height }; })()`);
const scale = () => page('scene.screenOf(1000, 0).x - scene.screenOf(0, 0).x');

await run(async () => {
  // Playback. The library's entry says where it starts.
  await openReplay('paused=1');
  const length = await page('status.length');
  const start = await tick();
  await key(' ', 'Space', ' ');
  await sleep(1000);
  await key(' ', 'Space', ' ');
  const played = (await tick()) - start;
  expect('plays at normal speed', played >= 20 && played <= 40, `${played} ticks in a second`);
  const here = await tick();
  await key('.', 'Period', '.');
  expect('one tick on', (await tick()) === here + 1);
  await key(',', 'Comma', ',');
  await arrived();
  expect('one tick back', (await tick()) === here);
  await until('the scan to end', () => page('status.scan !== "playing"'), 120_000);
  await clickButton('64×');
  const fast = await tick();
  await clickButton('Play');
  await sleep(1000);
  await key(' ', 'Space', ' ');
  const many = (await tick()) - fast;
  expect('plays at 64 times that', many > 1200 || (await tick()) === length, `${many} ticks in a second`);
  await clickButton('1×');
  console.log(`            ${await page('status.events.length')} events, scan ${await page('status.scan')}, first mismatch ${await page('status.mismatch')}`);

  // The timeline.
  const line = await box('.timeline');
  await click(line.x + line.width / 2, line.y + line.height / 2);
  await arrived();
  expect('a click on the timeline goes there', Math.abs((await tick()) - length / 2) < length / 200, `tick ${await tick()} of ${length}`);
  const middle = Math.round(length / 2);
  const digests = [];
  for (const from of [0, Math.round(length * 0.9), middle + 1]) {
    await goTo(from);
    await goTo(middle);
    digests.push(await page('playback.engine.digestHex()'));
  }
  expect('a tick is the same state from wherever it was reached', new Set(digests).size === 1, `digest ${digests[0].slice(0, 12)}`);

  // The whole map.
  await frames();
  await shot('1-whole-map');
  const fitted = await scale();

  // A fight: a second before a kill, where it happens.
  const kill = await page('(status.events.filter((e) => e.kind === "kill" && e.actor !== null).find((e) => e.tick > status.length / 3) ?? null)');
  if (kill !== null) {
    await goTo(kill.tick - 30);
    await page(`scene.lookAt(${kill.x}, ${kill.y}, 3200)`);
    await page(`playback.select({ kind: 'champion', team: ${kill.team}, id: ${kill.actor} })`);
    await frames();
    await shot('2-fight');
    await goTo(kill.tick);
    const kills = () => page(`status.frame.champions[${5 * kill.team + kill.actor}].kills`);
    const after = await kills();
    await goTo(kill.tick - 1);
    expect('the timeline marks the tick at which the kill is counted', after === (await kills()) + 1, `tick ${kill.tick}`);
    await key('Escape', 'Escape');
  }

  // The camera.
  await clickButton('Whole map');
  await frames();
  expect('the button shows the whole map again', Math.abs((await scale()) - fitted) < 1e-6);
  const free = await box('.scene');
  const [cx, cy] = [free.width / 2, free.height / 2];
  await wheel(cx, cy, -600);
  await frames();
  expect('the wheel zooms in', (await scale()) > 1.5 * fitted);
  const was = await page('scene.screenOf(0, 0)');
  await mouse('mousePressed', cx, cy);
  await mouse('mouseMoved', cx + 60, cy + 40);
  await mouse('mouseReleased', cx + 60, cy + 40);
  const is = await page('scene.screenOf(0, 0)');
  expect('a drag moves the map', Math.abs(is.x - was.x - 60) < 1 && Math.abs(is.y - was.y - 40) < 1);
  await clickButton('Whole map');

  // Clicks inspect.
  await frames();
  const champion = await page('(() => { const c = status.frame.champions.find((x) => x.alive); return { ...scene.screenOf(c.x, c.y), team: c.team, slot: c.slot }; })()');
  await click(champion.x, champion.y);
  expect('a click selects the champion', (await page('status.selection?.kind')) === 'champion', await text('.inspector h2'));
  await clickButton('Follow');
  await frames();
  expect('follow brings the champion near', (await scale()) > fitted);
  await clickButton('Whole map');
  await frames();
  const nexus = await page('(() => { const s = status.frame.structures.find((x) => x.kind === "nexus"); return scene.screenOf(s.x, s.y); })()');
  await click(nexus.x, nexus.y);
  expect('a click selects a structure', (await page('status.selection?.kind')) === 'structure', await text('.inspector h2'));
  await key('Escape', 'Escape');
  expect('Escape selects nothing', (await page('status.selection')) === null);

  // The fog. An enemy that team 0 does not see can no longer be clicked.
  const hidden = await until('a tick with a hidden enemy', async () => {
    const found = await page(`(() => {
      const c = status.frame.champions.find((x) => x.team === 1 && x.alive && !x.seenBy[0]
        && [...status.frame.structures, ...status.frame.monsters, ...status.frame.champions, ...status.frame.minions].every((u) => u === x || Math.hypot(u.x - x.x, u.y - x.y) > 600));
      return c === undefined ? null : scene.screenOf(c.x, c.y);
    })()`);
    if (found === null) {
      await goTo((await tick()) + 90);
    }
    return found;
  });
  await click(hidden.x, hidden.y);
  expect('without fog the unseen enemy can be selected', (await page('status.selection?.team')) === 1);
  await key('Escape', 'Escape');
  await key('v', 'KeyV', 'v');
  await frames();
  await click(hidden.x, hidden.y);
  expect('with fog it cannot', (await page('status.selection')) === null);
  await shot('3-fog-of-team-0');
  await clickButton('No fog');

  // A file that is no replay leaves the page as it was.
  const at = await tick();
  await setFile(join(viewer, 'package.json'));
  await until('the notice', async () => ((await text('.hint-notice')) ?? '').includes('could not be opened'));
  expect('a wrong file is refused with a reason', (await tick()) === at, await text('.hint-notice'));

  // Other sizes and the dark colours.
  await openReplay(`tick=${Math.round(length / 2)}&paused=1&theme=dark`);
  await shot('4-dark');
  await open(`${file === null ? '' : `replay=${file}&`}paused=1&theme=light`, 1100, 720);
  await until('the replay to open', () => page('status.name !== null'));
  await shot('5-small-window');
});
