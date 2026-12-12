// Print a state digest every 100 ticks for 30,000 ticks from a WebAssembly build.
// Usage: node digests.mjs [toy_cpp.wasm | toy_wasm.wasm]. The default is the C++ build.
import { readFileSync } from "node:fs";
const bytes = readFileSync(new URL(process.argv[2] ?? "toy_cpp.wasm", import.meta.url));
const { instance } = await WebAssembly.instantiate(bytes, {});
const w = instance.exports;
w._initialize?.();
w.toy_init();
const hex = (p) => Array.from(new Uint8Array(w.memory.buffer, p, 32), (b) => b.toString(16).padStart(2, "0")).join("");
for (let i = 0; i < 300; i++) {
  w.toy_step(100);
  console.log(hex(w.toy_digest()));
}
