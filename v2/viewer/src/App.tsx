import { useEffect, useRef, useState, useSyncExternalStore, type DragEvent } from 'react';
import type { ViewName } from './camera';
import { KIND_NAMES } from './engine';
import { clock } from './format';
import type { Trace } from './scenario';
import { DEFAULT_OVERLAYS, Scene, type Overlays } from './scene';
import type { Simulation, Status } from './sim';
import { Details } from './ui/Details';
import { ChampionHud } from './ui/ChampionHud';
import { Dock, type ToolChoice } from './ui/Dock';
import { Inspector } from './ui/Inspector';
import { OverlayPanel } from './ui/Overlays';
import { PlayPanel } from './ui/PlayPanel';
import { PlotPanel, type CompareChoice } from './ui/PlotPanel';
import { ScenarioPanel, type Library } from './ui/ScenarioPanel';
import { TopBar, type PanelsOpen } from './ui/TopBar';

declare global {
  interface Window {
    /** For scripts/check-page.mjs, which reads the engine's state to know where to click and what to expect. */
    lanesim?: { sim: Simulation; scene: Scene | null };
  }
}

function download(bytes: Uint8Array, name: string): void {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([bytes as BlobPart], { type: 'application/octet-stream' }));
  link.download = name;
  link.click();
  URL.revokeObjectURL(link.href);
}

function hint(sim: Simulation, status: Status, tool: ToolChoice, placeBlocked: string | null): string | null {
  if (status.notice !== null) {
    return status.notice;
  }
  const when = status.running ? '' : ' It takes effect on the next tick.';
  if (status.pendingHand > 0) {
    return `${status.pendingHand} hand ${status.pendingHand === 1 ? 'action waits' : 'actions wait'} for the next tick. Step or play to apply.`;
  }
  if (tool.mode === 'play') {
    if (status.control === null) {
      return 'Choose the champion you control in the Play panel.';
    }
    return `Right click the lane to move team ${status.control}'s champion, or an enemy unit to attack it. Q casts the Orb at the cursor, S stops, B recalls.`;
  }
  if (tool.mode === 'place') {
    return placeBlocked !== null
      ? `${placeBlocked}.`
      : `Click the lane to place a ${KIND_NAMES[tool.kind]} minion for team ${tool.team}.${status.running ? '' : ' It appears on the next tick.'}`;
  }
  if (tool.mode === 'remove') {
    return `Click a minion to take it off the lane.${when}`;
  }
  if (tool.mode === 'damage') {
    return tool.damage.how === 'by'
      ? `Click a minion to take ${tool.damage.hp} HP from it.${when}`
      : `Click a minion to bring it down to ${tool.damage.hp} HP.${when}`;
  }
  const firstSpawnMs = sim.rules.get('waves.first_spawn_ms');
  if (status.mode === 'live' && status.wavesStarted === 0 && firstSpawnMs !== undefined && status.minions[0] + status.minions[1] === 0) {
    const firstTick = (firstSpawnMs / 1000) * sim.engine.ticksPerSecond;
    return `The first waves spawn at ${clock(firstTick, sim.engine.ticksPerSecond)}.`;
  }
  return null;
}

export function App({ sim, view, library }: { sim: Simulation; view: ViewName; library: Library }) {
  const status = useSyncExternalStore(sim.subscribe, sim.getStatus);
  const [tool, setTool] = useState<ToolChoice>({ mode: 'inspect', team: 0, kind: 0, damage: { how: 'by', hp: 100 } });
  const [overlays, setOverlays] = useState<Overlays>(DEFAULT_OVERLAYS);
  const [open, setOpen] = useState<PanelsOpen>(() => ({
    scenarios: window.innerWidth >= 1200,
    side: window.innerWidth >= 1200,
    plot: window.innerHeight >= 760,
    details: false,
  }));
  const [compare, setCompare] = useState<CompareChoice>({ kind: 'none' });
  const [pinned, setPinned] = useState<Trace | null>(null);
  const [dropping, setDropping] = useState(false);
  const [follow, setFollow] = useState(false);
  const modeRef = useRef<ToolChoice['mode']>('inspect');
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const overviewRef = useRef<HTMLCanvasElement>(null);
  const middleRef = useRef<HTMLDivElement>(null);
  const leftRef = useRef<HTMLDivElement>(null);
  const rightRef = useRef<HTMLDivElement>(null);
  const sceneRef = useRef<Scene | null>(null);

  const handBlocked = sim.handBlocked();
  const mode = handBlocked !== null ? 'inspect' : tool.mode;
  const placeBlocked = sim.placeBlocked(tool.team);
  const message = hint(sim, status, { ...tool, mode }, placeBlocked);
  const scenarioId = status.session.kind === 'scenario' ? status.session.id : null;

  useEffect(() => {
    const scene = new Scene(canvasRef.current!, overviewRef.current!, sim, view, () => setFollow(false));
    sceneRef.current = scene;
    window.lanesim = { sim, scene };
    const middle = middleRef.current!;
    // The lane is fitted into the area that no panel covers.
    const measure = () => {
      const free = middle.getBoundingClientRect();
      const left = leftRef.current?.getBoundingClientRect();
      const right = rightRef.current?.getBoundingClientRect();
      scene.setInsets(
        free.top,
        window.innerHeight - free.bottom,
        left !== undefined && left.width > 0 ? left.right : 0,
        right !== undefined && right.width > 0 ? window.innerWidth - right.left : 0,
      );
    };
    const observer = new ResizeObserver(measure);
    observer.observe(middle);
    for (const side of [leftRef.current, rightRef.current]) {
      if (side !== null) {
        observer.observe(side);
      }
    }
    window.addEventListener('resize', measure);
    measure();
    return () => {
      window.removeEventListener('resize', measure);
      observer.disconnect();
      scene.destroy();
      sceneRef.current = null;
      window.lanesim = undefined;
    };
  }, [sim, view]);

  useEffect(() => {
    modeRef.current = mode;
    sceneRef.current?.setTool({ mode, team: tool.team, kind: tool.kind, canPlace: placeBlocked === null, damage: tool.damage });
  }, [mode, tool, placeBlocked]);

  useEffect(() => {
    sceneRef.current?.setFollow(follow && status.control !== null);
  }, [follow, status.control]);

  useEffect(() => {
    sceneRef.current?.setOverlays(overlays);
  }, [overlays]);

  // A scenario names the recorded run it is best read against.
  useEffect(() => {
    const scenario = library.scenarios.find((s) => s.id === scenarioId);
    const other = scenario?.compareWith ?? null;
    if (other !== null && library.results.get(other)?.history != null) {
      setCompare({ kind: 'recorded', id: other });
    } else {
      setCompare((current) => (current.kind === 'recorded' ? { kind: 'none' } : current));
    }
  }, [scenarioId, library]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.ctrlKey || event.metaKey || event.altKey) {
        return;
      }
      const target = event.target;
      if (target instanceof HTMLInputElement || target instanceof HTMLSelectElement) {
        return;
      }
      // A focused button already answers Space with its own action.
      if (event.key === ' ' && target instanceof HTMLButtonElement) {
        return;
      }
      if (event.key === ' ') {
        event.preventDefault();
        sim.toggleRunning();
      } else if (event.key === '.') {
        sim.stepOnce();
      } else if (event.key === '+' || event.key === '=') {
        sim.changeSpeed(1);
      } else if (event.key === '-' || event.key === '_') {
        sim.changeSpeed(-1);
      } else if ((event.key === 's' || event.key === 'S') && modeRef.current === 'play' && sim.getStatus().control !== null) {
        sim.order({ op: 'stop' });
      } else if ((event.key === 'b' || event.key === 'B') && modeRef.current === 'play' && sim.getStatus().control !== null) {
        sim.order({ op: 'recall' });
      } else if ((event.key === 'q' || event.key === 'Q') && modeRef.current === 'play') {
        sceneRef.current?.castAtCursor();
      } else if (event.key === 'Escape') {
        setTool((current) => ({ ...current, mode: 'inspect' }));
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [sim]);

  const load = async (file: File) => {
    sim.openReplay(new Uint8Array(await file.arrayBuffer()), file.name);
  };

  const onDrop = (event: DragEvent) => {
    event.preventDefault();
    setDropping(false);
    const file = event.dataTransfer.files[0];
    if (file !== undefined) {
      void load(file);
    }
  };

  const pin = () => {
    const name = sim.scenario()?.title ?? (status.session.kind === 'replay' ? 'playback' : 'free play');
    setPinned(sim.history.pinned(`Pinned: ${name}, to ${clock(status.tick, sim.engine.ticksPerSecond)}`));
    setCompare({ kind: 'pinned' });
  };

  return (
    <div
      className="app"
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
      <canvas ref={canvasRef} className="scene" aria-label="The lane seen from above" />

      <div className="layout">
        <div className="top">
          <TopBar sim={sim} status={status} open={open} onOpen={setOpen} onView={(name) => sceneRef.current?.setView(name)} />
        </div>

        <div className="middle" ref={middleRef}>
          <div className="side-left" ref={leftRef}>
            {open.scenarios && <ScenarioPanel sim={sim} status={status} library={library} />}
          </div>
          <div className="side-right" ref={rightRef}>
            {status.inspection !== null && <Inspector sim={sim} status={status} inspection={status.inspection} damage={tool.damage} />}
            {mode === 'play' && <PlayPanel sim={sim} status={status} follow={follow} onFollow={setFollow} />}
            {open.side && <OverlayPanel overlays={overlays} onChange={setOverlays} />}
            {open.details && <Details sim={sim} status={status} />}
          </div>
        </div>

        <div className="bottom">
          {message !== null && (
            <p className={`panel hint${status.notice !== null ? ' hint-notice' : ''}`} role="status">
              {message}
            </p>
          )}
          {(mode === 'play' || status.control !== null) && <ChampionHud sim={sim} status={status} />}
          {open.plot && (
            <PlotPanel sim={sim} status={status} library={library} compare={compare} pinned={pinned} onCompare={setCompare} onPin={pin} />
          )}
          <Dock
            sim={sim}
            status={status}
            tool={{ ...tool, mode }}
            placeBlocked={placeBlocked}
            overviewRef={overviewRef}
            onTool={setTool}
            onSave={() => download(sim.saveReplay(), `lanesim-tick-${status.tick}.lsreplay`)}
            onLoad={(file) => void load(file)}
          />
        </div>
      </div>

      {dropping && <div className="drop">Drop a replay file to play it back</div>}
    </div>
  );
}
