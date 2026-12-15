// Copies the engine's WebAssembly module, the base ruleset and the scenario files into public/, where the page
// and the tests load them.
import { copyFileSync, existsSync, mkdirSync, rmSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const viewer = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const buildRoot = process.env.LANESIM_BUILD_ROOT ?? join(homedir(), '.cache', 'lanesim-build', 'engine');
const wasm = join(buildRoot, 'wasm-release', 'bindings', 'wasm', 'lanesim.wasm');
const data = resolve(viewer, '..', 'data');
const dataFiles = ['ruleset.toml', 'scenarios.json', 'scenario_results.json'];
// The scenario files of stage S3. The page reads them when they are there.
const optionalFiles = ['scenarios_s3.json', 'scenario_results_s3.json'];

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
for (const name of dataFiles) {
  if (!existsSync(join(data, name))) {
    console.error(`A data file is missing: ${join(data, name)}`);
    process.exit(1);
  }
}

const target = join(viewer, 'public');
mkdirSync(target, { recursive: true });
copyFileSync(wasm, join(target, 'lanesim.wasm'));
for (const name of dataFiles) {
  copyFileSync(join(data, name), join(target, name));
}
const copied = [];
for (const name of optionalFiles) {
  if (existsSync(join(data, name))) {
    copyFileSync(join(data, name), join(target, name));
    copied.push(name);
  } else {
    // A copy from an earlier sync would be a file the data folder no longer has.
    rmSync(join(target, name), { force: true });
  }
}
console.log(`synced lanesim.wasm, ${[...dataFiles, ...copied].join(', ')} into ${target}`);
