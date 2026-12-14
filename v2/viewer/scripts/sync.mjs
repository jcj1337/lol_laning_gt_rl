// Copies the engine's WebAssembly module and the base ruleset into public/, where the page and the tests load them.
import { copyFileSync, existsSync, mkdirSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const viewer = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const buildRoot = process.env.LANESIM_BUILD_ROOT ?? join(homedir(), '.cache', 'lanesim-build', 'engine');
const wasm = join(buildRoot, 'wasm-release', 'bindings', 'wasm', 'lanesim.wasm');
const ruleset = resolve(viewer, '..', 'data', 'ruleset.toml');

if (!existsSync(wasm)) {
  console.error(
    [
      `The engine module is missing: ${wasm}`,
      'Build it from the repository root in Git Bash:',
      '  source v2/env.sh',
      '  cd v2 && cmake --preset wasm-release && cmake --build --preset wasm-release',
      'Set LANESIM_BUILD_ROOT if the build root is elsewhere.',
    ].join('\n'),
  );
  process.exit(1);
}
if (!existsSync(ruleset)) {
  console.error(`The ruleset is missing: ${ruleset}`);
  process.exit(1);
}

const target = join(viewer, 'public');
mkdirSync(target, { recursive: true });
copyFileSync(wasm, join(target, 'lanesim.wasm'));
copyFileSync(ruleset, join(target, 'ruleset.toml'));
console.log(`synced lanesim.wasm and ruleset.toml into ${target}`);
