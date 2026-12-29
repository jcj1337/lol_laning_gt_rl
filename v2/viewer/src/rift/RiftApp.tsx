import { useEffect, useRef, useState, useSyncExternalStore, type DragEvent } from 'react';
import { clock, count } from '../format';
import { PauseIcon, PlayIcon, StepIcon } from '../ui/icons';
import { Inspector } from './Inspector';
import type { LibraryEntry } from './library';
import { SPEEDS, type Playback, type Status } from './playback';
import { DEFAULT_OVERLAYS, Scene, type Overlays } from './scene';
import { Scoreboard } from './Scoreboard';
import { Timeline } from './Timeline';
import { eventText, thousands } from './words';

declare global {
  interface Window {
    /** For scripts/check-rift-page.mjs, which reads the playback's state to know where to click. */
    lanesimRift?: { playback: Playback; scene: Scene | null };
  }
}

const SWITCHES: ReadonlyArray<[Exclude<keyof Overlays, 'fog'>, string, string]> = [
  ['targets', 'Targets', 'A line from each attacker to its target. Lines of minions show when zoomed in.'],
  ['destinations', 'Destinations', 'Where each champion walks, around the next corner. A selected champion always shows it.'],
  ['lanePaths', 'Lane paths', 'The way minions walk'],
  ['towerRanges', 'Tower ranges', "A tower attacks a champion or minion whose edge is inside this circle"],
  ['wards', 'Wards', 'Wards and how far they see, walls and brush aside'],
  ['camps', 'Camp timers', 'When each camp returns. With fog on: what that team knows.'],
];

const KEYS: ReadonlyArray<[string, string]> = [
  ['Space', 'play or pause'],
  ['. and ,', 'one tick on or back'],
  ['← and →', '5 seconds back or on'],
  ['+ and -', 'speed'],
  ['V', 'fog: off, team 0, team 1'],
  ['F', 'follow the selected champion'],
  ['M', 'whole map'],
  ['1 to 5, 6 to 0', 'select a champion of team 0 or 1'],
  ['Esc', 'select nothing'],
];

/** How the game stands, once there is something to say. */
function outcome(status: Status, perSecond: number): { text: string; tone: string } | null {
  if (status.playback === 'stopped') {
    return { text: `The engine cannot play the recording past tick ${count(status.tick)}`, tone: 'bad' };
  }
  const { winner, failure } = status.frame!.game;
  if (failure !== 0) {
    return { text: `The engine stopped the game with failure ${failure}`, tone: 'bad' };
  }
  if (winner !== 0) {
    return { text: winner === 3 ? 'Both Nexus fell' : `Team ${winner - 1} won at ${clock(status.tick, perSecond)}`, tone: 'good' };
  }
  return null;
}

/** Whether what the page shows is the game that was recorded. */
function verdict(status: Status): { text: string; title: string } | null {
  if (status.mismatch !== null) {
    return {
      text: `Not verified: digests differ from tick ${count(status.mismatch)}`,
      title: "The page plays the recorded orders to the end. The state of this engine's game is not byte for byte the recorded one, so the two games may differ.",
    };
  }
  return status.scan === 'finished' ? { text: 'Verified', title: 'Every digest of the recording matched' } : null;
}

interface Props {
  playback: Playback;
  library: readonly LibraryEntry[];
  startFog: Overlays['fog'];
  onPick(entry: LibraryEntry): void;
  onFile(file: File): void;
}

export function RiftApp({ playback, library, startFog, onPick, onFile }: Props) {
  const status = useSyncExternalStore(playback.subscribe, playback.getStatus);
  const [overlays, setOverlays] = useState<Overlays>({ ...DEFAULT_OVERLAYS, fog: startFog });
  const [follow, setFollow] = useState(false);
  const [show, setShow] = useState({ score: window.innerWidth >= 1100, events: false, keys: false });
  const [dropping, setDropping] = useState(false);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const middleRef = useRef<HTMLDivElement>(null);
  const leftRef = useRef<HTMLDivElement>(null);
  const rightRef = useRef<HTMLDivElement>(null);
  const sceneRef = useRef<Scene | null>(null);
  const perSecond = playback.engine.ticksPerSecond;
  const championSelected = status.selection?.kind === 'champion';

  useEffect(() => {
    const scene = new Scene(canvasRef.current!, playback, () => setFollow(false));
    sceneRef.current = scene;
    window.lanesimRift = { playback, scene };
    // The map is fitted into the area that no panel covers.
    const measure = () => {
      const free = middleRef.current!.getBoundingClientRect();
      const left = leftRef.current!.getBoundingClientRect();
      const right = rightRef.current!.getBoundingClientRect();
      scene.setInsets(free.top, window.innerHeight - free.bottom, left.width > 0 ? left.right : 0, right.width > 0 ? window.innerWidth - right.left : 0);
    };
    const observer = new ResizeObserver(measure);
    for (const element of [middleRef.current!, leftRef.current!, rightRef.current!]) {
      observer.observe(element);
    }
    window.addEventListener('resize', measure);
    measure();
    return () => {
      window.removeEventListener('resize', measure);
      observer.disconnect();
      scene.destroy();
      sceneRef.current = null;
      window.lanesimRift = undefined;
    };
  }, [playback]);

  useEffect(() => sceneRef.current?.setOverlays(overlays), [overlays]);
  useEffect(() => sceneRef.current?.setFollow(follow && championSelected), [follow, championSelected]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target;
      if (event.ctrlKey || event.metaKey || event.altKey || target instanceof HTMLInputElement || target instanceof HTMLSelectElement) {
        return;
      }
      // A focused button already answers Space with its own action.
      if (event.key === ' ' && target instanceof HTMLButtonElement) {
        return;
      }
      const digit = event.key === '0' ? 10 : Number(event.key);
      if (event.key === ' ') {
        event.preventDefault();
        playback.toggleRunning();
      } else if (event.key === '.') {
        playback.stepOnce();
      } else if (event.key === ',') {
        playback.stepBack();
      } else if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') {
        event.preventDefault();
        playback.skipSeconds(event.key === 'ArrowRight' ? 5 : -5);
      } else if (event.key === '+' || event.key === '=') {
        playback.changeSpeed(1);
      } else if (event.key === '-' || event.key === '_') {
        playback.changeSpeed(-1);
      } else if (event.key === 'v' || event.key === 'V') {
        setOverlays((o) => ({ ...o, fog: o.fog === null ? 0 : o.fog === 0 ? 1 : null }));
      } else if (event.key === 'f' || event.key === 'F') {
        setFollow((on) => !on);
      } else if (event.key === 'm' || event.key === 'M') {
        sceneRef.current?.showWholeMap();
      } else if (event.key === 'Escape') {
        playback.select(null);
      } else if (digit >= 1 && digit <= 10) {
        playback.select({ kind: 'champion', team: digit <= 5 ? 0 : 1, id: (digit - 1) % 5 });
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [playback]);

  const onDrop = (event: DragEvent) => {
    event.preventDefault();
    setDropping(false);
    const file = event.dataTransfer.files[0];
    if (file !== undefined) {
      onFile(file);
    }
  };

  const { frame } = status;
  const replay = playback.replay;
  const result = frame === null ? null : outcome(status, perSecond);
  const verified = verdict(status);
  const current = library.find((entry) => entry.file === status.name);

  return (
    <div
      className="app rift"
      onDragOver={(event) => {
        event.preventDefault();
        setDropping(true);
      }}
      onDragLeave={(event) => {
        if (event.currentTarget === event.target) {
          setDropping(false);
        }
      }}
      onDrop={onDrop}
    >
      <canvas ref={canvasRef} className="scene" aria-label="The map seen from above" />

      <div className="layout">
        <div className="top">
          <div className="panel readouts">
            <div className="clock">
              <span className="clock-time">{clock(status.tick, perSecond)}</span>
              <span className="quiet">tick {count(status.tick)}</span>
            </div>
            {frame !== null && (
              <div className="readout score" title="Kills. The gold lead is of all gold given and earned.">
                <b className="team-0">{frame.game.sides[0].kills}</b>
                <span className="quiet">to</span>
                <b className="team-1">{frame.game.sides[1].kills}</b>
                <GoldLead lead={frame.game.sides[0].totalGold - frame.game.sides[1].totalGold} />
              </div>
            )}
            <label className="readout">
              <span className="quiet">Replay</span>
              <select
                aria-label="Replay"
                value={current?.file ?? ''}
                title={current?.description}
                onChange={(event) => {
                  const entry = library.find((e) => e.file === event.target.value);
                  if (entry !== undefined) {
                    onPick(entry);
                  }
                  event.target.blur();
                }}
              >
                {current === undefined && <option value="">{status.name ?? 'choose one'}</option>}
                {library.map((entry) => (
                  <option key={entry.file} value={entry.file}>
                    {entry.title}
                  </option>
                ))}
              </select>
            </label>
            <label className="file">
              Open a file
              <input
                type="file"
                onChange={(event) => {
                  const file = event.target.files?.[0];
                  if (file !== undefined) {
                    onFile(file);
                  }
                  event.target.value = '';
                  event.target.blur();
                }}
              />
            </label>
            {result !== null && <span className={`outcome ${result.tone}`}>{result.text}</span>}
            {verified !== null && (
              <span className={status.mismatch === null ? 'quiet' : 'outcome'} title={verified.title}>
                {verified.text}
              </span>
            )}
          </div>

          <div className="panel views">
            <button title="Fit the whole map (M)" onClick={() => sceneRef.current?.showWholeMap()}>
              Whole map
            </button>
            <button aria-pressed={follow && championSelected} disabled={!championSelected} title="Keep the selected champion in the middle (F)" onClick={() => setFollow(!follow)}>
              Follow
            </button>
            <button aria-pressed={show.score} onClick={() => setShow({ ...show, score: !show.score })}>
              Scoreboard
            </button>
            <button aria-pressed={show.events} onClick={() => setShow({ ...show, events: !show.events })}>
              Events
            </button>
            <button aria-pressed={show.keys} onClick={() => setShow({ ...show, keys: !show.keys })}>
              Keys
            </button>
            <a className="button" href="./index.html" title="The viewer for the single-lane simulator">
              Lane viewer
            </a>
          </div>
        </div>

        <div className="middle" ref={middleRef}>
          <div className="side-left" ref={leftRef}>
            {show.score && frame !== null && replay !== null && <Scoreboard playback={playback} status={status} replay={replay} />}
            {show.score && current !== undefined && current.description !== '' && <p className="panel side-card quiet">{current.description}</p>}
          </div>
          <div className="side-right" ref={rightRef}>
            <section className="panel side-card overlays" aria-label="Overlays">
              <h2>Overlays</h2>
              <div className="segments" role="group" aria-label="Fog">
                {([null, 0, 1] as const).map((fog) => (
                  <button key={String(fog)} aria-pressed={overlays.fog === fog} title="Show only what this team sees (V)" onClick={() => setOverlays({ ...overlays, fog })}>
                    {fog === null ? 'No fog' : `Team ${fog} sees`}
                  </button>
                ))}
              </div>
              <div className="overlay-grid">
                {SWITCHES.map(([key, label, title]) => (
                  <label key={key} title={title}>
                    <input type="checkbox" checked={overlays[key]} onChange={(event) => setOverlays({ ...overlays, [key]: event.target.checked })} />
                    {label}
                  </label>
                ))}
              </div>
            </section>
            {status.selection !== null && frame !== null && replay !== null && <Inspector playback={playback} status={status} replay={replay} />}
            {show.keys && (
              <section className="panel side-card" aria-label="Keys">
                <h2>Keys</h2>
                <table className="facts">
                  <tbody>
                    {KEYS.map(([key, what]) => (
                      <tr key={key}>
                        <th scope="row">{key}</th>
                        <td>{what}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </section>
            )}
            {show.events && (
              <section className="panel side-card events" aria-label="Events">
                <h2>Events</h2>
                <ol>
                  {status.events.map((event, i) => (
                    <li key={i} className={event.tick > status.tick ? 'later' : ''}>
                      <button
                        title="Go to five seconds before it"
                        onClick={() => {
                          playback.seek(event.tick - 5 * perSecond);
                          sceneRef.current?.lookAt(event.x, event.y);
                        }}
                      >
                        <span className="quiet">{clock(event.tick, perSecond)}</span>
                        <i className={`swatch team-${event.team ?? 'both'}`} />
                        {eventText(event)}
                      </button>
                    </li>
                  ))}
                </ol>
                {status.scan === 'playing' && <p className="quiet">Looking for events, at {clock(status.scanned, perSecond)}.</p>}
              </section>
            )}
          </div>
        </div>

        <div className="bottom">
          {status.notice !== null && (
            <p className="panel hint hint-notice" role="status">
              {status.notice}
            </p>
          )}
          {frame === null ? (
            <p className="panel side-card">Choose a replay from the list, or drop a replay file onto the page.</p>
          ) : (
            <div className="panel dock">
              <div className="dock-row">
                <div className="group transport">
                  <button className="icon" aria-label="One tick back" title="One tick back (,)" onClick={() => playback.stepBack()}>
                    <span className="mirrored">
                      <StepIcon />
                    </span>
                  </button>
                  <button className="icon primary" aria-label={status.running ? 'Pause' : 'Play'} title="Space" onClick={() => playback.toggleRunning()}>
                    {status.running ? <PauseIcon /> : <PlayIcon />}
                  </button>
                  <button className="icon" aria-label="One tick on" title="One tick on (.)" onClick={() => playback.stepOnce()}>
                    <StepIcon />
                  </button>
                </div>
                <div className="segments speeds" role="group" aria-label="Speed" title="Speed. The + and - keys change it.">
                  {SPEEDS.map((speed) => (
                    <button key={speed} aria-pressed={status.speed === speed} onClick={() => playback.setSpeed(speed)}>
                      {speed}×
                    </button>
                  ))}
                </div>
                <span className="quiet length">
                  {status.seeking !== null ? `going to ${clock(status.seeking, perSecond)}, ` : ''}of {clock(status.length, perSecond)}
                </span>
              </div>
              <Timeline playback={playback} status={status} />
            </div>
          )}
        </div>
      </div>

      {dropping && <div className="drop">Drop a replay file to play it back</div>}
    </div>
  );
}

function GoldLead({ lead }: { lead: number }) {
  if (Math.abs(lead) < 5000) {
    return <span className="quiet">even gold</span>;
  }
  return (
    <span>
      <i className={`swatch team-${lead > 0 ? 0 : 1}`} /> +{thousands(Math.abs(lead))} gold
    </span>
  );
}
