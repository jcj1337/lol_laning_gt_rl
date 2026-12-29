import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import type { Team } from './engine';
import { RiftEngine } from './engine';
import { readLibrary, type LibraryEntry } from './library';
import { Playback } from './playback';
import { RiftApp } from './RiftApp';
import '../styles.css';
import './rift.css';

// Deep links: ?replay=FILE opens a replay of the library, tick=N starts there, paused=1 starts paused,
// fog=0|1 shows what a team sees, speed=N sets the speed, theme=light|dark overrides the system's colour scheme.
const params = new URLSearchParams(window.location.search);
const theme = params.get('theme');
if (theme === 'light' || theme === 'dark') {
  document.documentElement.dataset.theme = theme;
}
const FOLDER = './replays/rift';

/** A file that may not be there, or null. */
async function fetchOptional(path: string): Promise<Response | null> {
  const response = await fetch(path);
  // A static host answers 404 for a file it does not have. Vite's servers answer with the page itself.
  if (response.status === 404 || (response.headers.get('content-type') ?? '').includes('text/html')) {
    return null;
  }
  if (!response.ok) {
    throw new Error(`${path} could not be loaded (HTTP ${response.status})`);
  }
  return response;
}

async function boot() {
  const [wasm, index] = await Promise.all([fetchOptional('./lanesim.wasm'), fetchOptional(`${FOLDER}/index.json`)]);
  if (wasm === null) {
    throw new Error('lanesim.wasm is missing');
  }
  const library = index === null ? [] : readLibrary(await index.text());
  const playback = new Playback(await RiftEngine.load(await wasm.arrayBuffer()));

  // The engine takes about a second to build the map, and the page stands still for it. The message is
  // on the screen before that starts.
  const open = async (bytes: Uint8Array, name: string) => {
    playback.notify(`Opening ${name}`);
    await new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)));
    return playback.open(bytes, name);
  };
  const pick = async (entry: LibraryEntry) => {
    const file = await fetchOptional(`${FOLDER}/${entry.file}`);
    if (file === null) {
      playback.notify(`${entry.file} is in the library's list and not in its folder.`);
      return false;
    }
    if (!(await open(new Uint8Array(await file.arrayBuffer()), entry.file))) {
      return false;
    }
    playback.seek(entry.startTick);
    if (entry.focus !== null) {
      if ('champion' in entry.focus) {
        playback.select(entry.focus.champion);
      } else {
        window.lanesimRift?.scene?.lookAt(entry.focus.x, entry.focus.y);
      }
    }
    return true;
  };

  const start = async () => {
    const wanted = params.get('replay');
    const first = wanted === null ? library[0] : (library.find((entry) => entry.file === wanted) ?? { file: wanted, title: wanted, description: '', startTick: 0, focus: null });
    if (first !== undefined && (await pick(first))) {
      if (params.has('tick')) {
        playback.seek(Number(params.get('tick')) || 0);
      }
      playback.setSpeed(Number(params.get('speed') ?? 1));
      playback.setRunning(params.get('paused') !== '1');
    }
  };
  return { playback, library, open, pick, start };
}

const fog = params.get('fog');
const startFog = fog === '0' || fog === '1' ? (Number(fog) as Team) : null;
const root = createRoot(document.getElementById('root')!);
boot().then(
  ({ playback, library, open, pick, start }) => {
    root.render(
      <StrictMode>
        <RiftApp
          playback={playback}
          library={library}
          startFog={startFog}
          onPick={(entry) => void pick(entry)}
          onFile={(file) => void file.arrayBuffer().then((bytes) => open(new Uint8Array(bytes), file.name))}
        />
      </StrictMode>,
    );
    void start();
  },
  (error: Error) =>
    root.render(
      <p className="boot-error">
        The viewer did not start: {error.message}. Run <code>npm run sync</code> in v2/viewer to copy the engine module into place.
      </p>,
    ),
);
