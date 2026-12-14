import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { App } from './App';
import type { ViewName } from './camera';
import { Engine } from './engine';
import { Simulation } from './sim';
import './styles.css';

// Deep links: ?tick=N runs N ticks before the first frame, paused=1 starts paused,
// view=lane|mid picks the camera, theme=light|dark overrides the system's colour scheme.
const params = new URLSearchParams(window.location.search);
const theme = params.get('theme');
if (theme === 'light' || theme === 'dark') {
  document.documentElement.dataset.theme = theme;
}
const view: ViewName = params.get('view') === 'mid' ? 'mid' : 'lane';
const startTick = Math.max(0, Math.floor(Number(params.get('tick') ?? 0)) || 0);

async function fetchOk(path: string): Promise<Response> {
  const response = await fetch(path);
  if (!response.ok) {
    throw new Error(`${path} could not be loaded (HTTP ${response.status})`);
  }
  return response;
}

async function boot(): Promise<Simulation> {
  const [wasm, ruleset] = await Promise.all([
    fetchOk('./lanesim.wasm').then((response) => response.arrayBuffer()),
    fetchOk('./ruleset.toml').then((response) => response.text()),
  ]);
  const sim = new Simulation(await Engine.load(wasm), ruleset);
  sim.runTicks(startTick);
  if (params.get('paused') === '1') {
    sim.setRunning(false);
  }
  return sim;
}

const root = createRoot(document.getElementById('root')!);
boot().then(
  (sim) =>
    root.render(
      <StrictMode>
        <App sim={sim} view={view} />
      </StrictMode>,
    ),
  (error: Error) =>
    root.render(
      <p className="boot-error">
        The engine did not start: {error.message}. Run <code>npm run sync</code> in v2/viewer to copy the engine module and the
        ruleset into place.
      </p>,
    ),
);
