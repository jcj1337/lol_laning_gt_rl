// Drives the browser module under Node exactly as the viewer does: through the ls_ functions
// and the module's own memory.
//
//   node check.mjs <lanesim.wasm> <ruleset.toml> record <dir>   record a session, save <dir>/wasm_node.lsreplay
//   node check.mjs <lanesim.wasm> <ruleset.toml> verify <dir>   play every *.lsreplay in <dir> and check its digests
//   node check.mjs <lanesim.wasm> <ruleset.toml> rift <dir>     the same for the full map: every file of <dir> that starts
//                                                               with "RFTR", played, checked, and gone through back and forth
import { readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const [wasmPath, rulesetPath, mode, dir] = process.argv.slice(2);
const noop = () => 0;
// The C runtime asks for the environment at start. The answer is "no variables", written
// into the two numbers it passes pointers to.
const noEnvironment = (countPointer, sizePointer) => {
  new Uint32Array(ls.memory.buffer, countPointer, 1)[0] = 0;
  new Uint32Array(ls.memory.buffer, sizePointer, 1)[0] = 0;
  return 0;
};
const { instance } = await WebAssembly.instantiate(readFileSync(wasmPath), {
  env: { emscripten_notify_memory_growth: noop },
  wasi_snapshot_preview1: { fd_close: noop, environ_sizes_get: noEnvironment, environ_get: noop },
});
const ls = instance.exports;
ls._initialize();

const send = (bytes) => new Uint8Array(ls.memory.buffer, ls.ls_input(bytes.length), bytes.length).set(bytes);
const output = () => new Uint8Array(ls.memory.buffer, ls.ls_output(), ls.ls_output_size()).slice();
const outputText = () => new TextDecoder().decode(output());
const hex = (pointer) => Buffer.from(new Uint8Array(ls.memory.buffer, pointer, 32)).toString("hex");
const champion0 = () => new Float32Array(ls.memory.buffer, ls.ls_champion_buffer(), (ls.ls_collect_champions(), 2));
const must = (ok, what) => {
  if (!ok) {
    console.error(`FAILED: ${what}: ${outputText()}`);
    process.exit(1);
  }
};

if (mode === "record") {
  send(readFileSync(rulesetPath));
  must(ls.ls_start(30), "ls_start");
  // Both champions start in their fountains. Item 4 is Doran's Ring, and a second one is refused.
  ls.ls_let_bots_shop(1);
  must(ls.ls_price(0, 4) === 40000, "ls_price");
  must(ls.ls_champion_buy(0, 4) && ls.ls_step(1) === 1, "a purchase");
  must(ls.ls_price(0, 4) === -1 && !ls.ls_champion_buy(0, 4), "a second ring must be refused");
  // Team 0's champion is driven by hand and team 1's by the pushing controller.
  must(ls.ls_place_champion(0, -1800, 0) && ls.ls_place_champion(1, 1800, 0), "ls_place_champion");
  must(ls.ls_set_bot(1, 3), "ls_set_bot");
  // A step cannot hold a placement and an order for one champion, so the placement goes first.
  must(!ls.ls_champion_stop(0), "an order on the tick of a placement must be refused");
  must(ls.ls_step(1) === 1, "ls_step");
  for (let i = 0; i < 60; i++) {
    const team = i % 2;
    const x = (team === 0 ? -1 : 1) * (i * 110.25);
    must(ls.ls_place_minion(team, i % 3, x, (i % 7) * 40.5 - 120), "ls_place_minion");
    if (new Uint8Array(ls.memory.buffer, ls.ls_champion_buffer(), ls.ls_collect_champions() * ls.ls_champion_view_size())[125] === 1) {
      // Byte 125 of a ChampionView is `alive`. Orders for a dead champion are refused.
      must(i % 5 === 4 ? ls.ls_champion_stop(0) : ls.ls_champion_move(0, -900 + (i % 9) * 200.5, (i % 5) * 60 - 120), "a champion order");
    }
    // An early cast at the point the champion stands on, which is in range wherever it stands.
    if (i === 1) must(ls.ls_champion_cast(0, ...champion0().slice(0, 2)), "a cast");
    must(ls.ls_step(100) === 100, "ls_step");
  }
  must(!ls.ls_place_minion(0, 0, 0, 601), "a placement outside the lane must be refused");
  must(!ls.ls_champion_move(0, 0, 601), "a walk off the field must be refused");
  must(!ls.ls_champion_attack(0, 1, 4000000), "an attack on a minion that does not exist must be refused");
  must(ls.ls_save_replay(), "ls_save_replay");
  writeFileSync(join(dir, "wasm_node.lsreplay"), output());
  console.log(`recorded ${ls.ls_tick()} ticks in the browser module, final digest ${hex(ls.ls_digest())}`);
} else if (mode === "verify") {
  const files = readdirSync(dir).filter((name) => name.endsWith(".lsreplay")).sort();
  must(files.length > 0, `no replays in ${dir}`);
  for (const name of files) {
    send(readFileSync(join(dir, name)));
    must(ls.ls_open_replay(), `ls_open_replay ${name}`);
    ls.ls_step(ls.ls_replay_ticks() + 1);
    if (ls.ls_playback_status() !== 1) {
      console.error(`FAILED: ${name} diverged in the browser module at tick ${ls.ls_tick()}`);
      process.exit(1);
    }
    console.log(`verified ${name}: ${ls.ls_tick()} ticks, final digest ${hex(ls.ls_digest())}`);
  }
} else if (mode === "rift") {
  const riftText = () => new TextDecoder().decode(new Uint8Array(ls.memory.buffer, ls.rift_output(), ls.rift_output_size()));
  const files = readdirSync(dir).sort().map((name) => [name, readFileSync(join(dir, name))]).filter(([, bytes]) => bytes.subarray(0, 4).toString() === "RFTR");
  must(files.length > 0, `no replays of the full map in ${dir}`);
  let failed = false;
  const report = (name, ok, what) => {
    failed ||= !ok;
    console.log(`${ok ? "pass" : "FAIL"}  ${name}: ${what}`);
  };
  for (const [name, bytes] of files) {
    new Uint8Array(ls.memory.buffer, ls.rift_input(bytes.length), bytes.length).set(bytes);
    if (ls.rift_open_replay() !== 1) {
      report(name, false, riftText());
      continue;
    }
    const length = ls.rift_replay_ticks();
    const middle = Math.floor(length / 2);
    ls.rift_step(middle);
    const played = hex(ls.rift_digest());
    ls.rift_step(length);
    const end = hex(ls.rift_digest());
    const mismatch = ls.rift_mismatch_tick() >>> 0;
    report(name, ls.rift_playback_status() === 1, `played ${ls.rift_tick()} of ${length} ticks, final digest ${end}`);
    report(name, mismatch === 0xffffffff, mismatch === 0xffffffff ? "every digest matches" : `the digests differ from tick ${mismatch} on`);
    const back = ls.rift_seek(middle, length) === middle && hex(ls.rift_digest()) === played;
    const forth = ls.rift_seek(length, length) === length && hex(ls.rift_digest()) === end;
    report(name, back && forth, `the middle and the end are the same states after going back and forth`);
    while (ls.rift_scan_status() === 0) ls.rift_scan(3000);
    ls.rift_collect();
    report(name, ls.rift_scan_status() === 1, `${ls.rift_record_count(10)} events`);
  }
  process.exit(failed ? 1 : 0);
} else {
  console.error("usage: node check.mjs <lanesim.wasm> <ruleset.toml> record|verify|rift <dir>");
  process.exit(1);
}
