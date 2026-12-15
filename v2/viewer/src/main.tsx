import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { App } from './App';
import type { ViewName } from './camera';
import { Engine } from './engine';
import { LIBRARY_FILES, readLibrary, type Library } from './scenario';
import { Simulation } from './sim';
import './styles.css';

// Deep links: ?scenario=ID starts a scenario, tick=N runs N more ticks before the first frame, paused=1 starts
// paused, view=lane|mid picks the camera, theme=light|dark overrides the system's colour scheme.
const params = new URLSearchParams(window.location.search);
const theme = params.get('theme');
if (theme === 'light' || theme === 'dark') {
  document.documentElement.dataset.theme = theme;
}
const view: ViewName = params.get('view') === 'lane' ? 'lane' : 'mid';
const startTick = Math.max(0, Math.floor(Number(params.get('tick') ?? 0)) || 0);

async function fetchOk(path: string): Promise<Response> {
  const response = await fetch(path);
  if (!response.ok) {
    throw new Error(`${path} could not be loaded (HTTP ${response.status})`);
  }
  return response;
}

/** The text of a file that may not be there, or null. */
async function fetchOptional(path: string): Promise<string | null> {
  const response = await fetch(path);
  // A static host answers 404 for a file it does not have. Vite's servers answer with the page itself.
  if (response.status === 404 || (response.headers.get('content-type') ?? '').includes('text/html')) {
    return null;
  }
  if (!response.ok) {
    throw new Error(`${path} could not be loaded (HTTP ${response.status})`);
  }
  return response.text();
}

async function boot(): Promise<{ sim: Simulation; library: Library }> {
  const libraryFiles: string[] = LIBRARY_FILES.flatMap((files) => [files.scenarios, files.results]);
  const [wasm, ruleset, ...libraryTexts] = await Promise.all([
    fetchOk('./lanesim.wasm').then((response) => response.arrayBuffer()),
    fetchOk('./ruleset.toml').then((response) => response.text()),
    ...libraryFiles.map((file) => fetchOptional(`./${file}`)),
  ]);
  const library = readLibrary((file) => libraryTexts[libraryFiles.indexOf(file)] ?? null);
  const sim = new Simulation(await Engine.load(wasm), ruleset);
  const wanted = params.get('scenario');
  if (wanted !== null) {
    const scenario = library.scenarios.find((s) => s.id === wanted);
    if (scenario === undefined) {
      throw new Error(`the link names the scenario "${wanted}", which no scenario file has`);
    }
    sim.startScenario(scenario);
  }
  sim.runTicks(startTick);
  if (params.get('paused') === '1') {
    sim.setRunning(false);
  }
  return { sim, library };
}

const root = createRoot(document.getElementById('root')!);
boot().then(
  ({ sim, library }) =>
    root.render(
      <StrictMode>
        <App sim={sim} view={view} library={library} />
      </StrictMode>,
    ),
  (error: Error) =>
    root.render(
      <p className="boot-error">
        The viewer did not start: {error.message}. Run <code>npm run sync</code> in v2/viewer to copy the engine module, the
        ruleset and the scenario files into place.
      </p>,
    ),
);
