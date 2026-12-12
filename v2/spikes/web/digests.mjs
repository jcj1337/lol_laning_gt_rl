// Print a state digest every 100 ticks for 30,000 ticks from the WebAssembly build.
import { readFileSync } from "node:fs";
const bytes = readFileSync(new URL("./toy_wasm.wasm", import.meta.url));
const { instance } = await WebAssembly.instantiate(bytes, {});
const w = instance.exports;
w.toy_init();
const hex = (p) => Array.from(new Uint8Array(w.memory.buffer, p, 32), (b) => b.toString(16).padStart(2, "0")).join("");
for (let i = 0; i < 300; i++) {
  w.toy_step(100);
  console.log(hex(w.toy_digest()));
}
