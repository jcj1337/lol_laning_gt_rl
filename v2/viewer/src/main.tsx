import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { App } from './App';
import type { ViewName } from './camera';
import { Engine } from './engine';
import { parseResults, parseScenarios } from './scenario';
import { Simulation } from './sim';
import type { Library } from './ui/ScenarioPanel';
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

async function boot(): Promise<{ sim: Simulation; library: Library }> {
  const [wasm, ruleset, scenarios, results] = await Promise.all([
    fetchOk('./lanesim.wasm').then((response) => response.arrayBuffer()),
    fetchOk('./ruleset.toml').then((response) => response.text()),
    fetchOk('./scenarios.json').then((response) => response.text()),
    fetchOk('./scenario_results.json').then((response) => response.text()),
  ]);
  const library: Library = { scenarios: parseScenarios(scenarios), results: parseResults(results) };
  const sim = new Simulation(await Engine.load(wasm), ruleset);
  const wanted = params.get('scenario');
  if (wanted !== null) {
    const scenario = library.scenarios.find((s) => s.id === wanted);
    if (scenario === undefined) {
      throw new Error(`the link names the scenario "${wanted}", which scenarios.json does not have`);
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
