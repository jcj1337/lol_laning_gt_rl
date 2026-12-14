import { useEffect, useRef, useState, useSyncExternalStore, type DragEvent } from 'react';
import type { ViewName } from './camera';
import { KIND_NAMES } from './engine';
import { clock } from './format';
import { Scene } from './scene';
import type { Simulation, Status } from './sim';
import { Details } from './ui/Details';
import { Dock, type ToolChoice } from './ui/Dock';
import { TopBar } from './ui/TopBar';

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
  if (tool.kind !== null && placeBlocked !== null) {
    return `${placeBlocked}.`;
  }
  if (tool.kind !== null) {
    const when = status.running ? '' : ' It appears on the next tick.';
    return `Click the lane to place a ${KIND_NAMES[tool.kind]} minion for team ${tool.team}.${when}`;
  }
  const firstSpawnMs = sim.rules.get('waves.first_spawn_ms');
  if (status.mode === 'live' && status.wavesStarted === 0 && firstSpawnMs !== undefined) {
    const firstTick = (firstSpawnMs / 1000) * sim.engine.ticksPerSecond;
    return `The first waves spawn at ${clock(firstTick, sim.engine.ticksPerSecond)}.`;
  }
  return null;
}

export function App({ sim, view }: { sim: Simulation; view: ViewName }) {
  const status = useSyncExternalStore(sim.subscribe, sim.getStatus);
  const [tool, setTool] = useState<ToolChoice>({ team: 0, kind: null });
  const [detailsOpen, setDetailsOpen] = useState(false);
  const [dropping, setDropping] = useState(false);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const overviewRef = useRef<HTMLCanvasElement>(null);
  const topRef = useRef<HTMLDivElement>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const sceneRef = useRef<Scene | null>(null);

  const placeBlocked = sim.placeBlocked(tool.team);
  const message = hint(sim, status, tool, placeBlocked);

  useEffect(() => {
    const scene = new Scene(canvasRef.current!, overviewRef.current!, sim, view);
    sceneRef.current = scene;
    const top = topRef.current!;
    const bottom = bottomRef.current!;
    const measure = () =>
      scene.setInsets(top.getBoundingClientRect().bottom, window.innerHeight - bottom.getBoundingClientRect().top);
    const observer = new ResizeObserver(measure);
    observer.observe(top);
    observer.observe(bottom);
    window.addEventListener('resize', measure);
    measure();
    return () => {
      window.removeEventListener('resize', measure);
      observer.disconnect();
      scene.destroy();
      sceneRef.current = null;
    };
  }, [sim, view]);

  useEffect(() => {
    sceneRef.current?.setTool({ armed: tool.kind !== null && placeBlocked === null, team: tool.team, kind: tool.kind ?? 0 });
  }, [tool, placeBlocked]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.ctrlKey || event.metaKey || event.altKey) {
        return;
      }
      // A focused button already answers Space with its own action.
      if (event.key === ' ' && event.target instanceof HTMLButtonElement) {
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
      } else if (event.key === 'Escape') {
        setTool((current) => ({ ...current, kind: null }));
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

      <div className="top" ref={topRef}>
        <TopBar
          sim={sim}
          status={status}
          detailsOpen={detailsOpen}
          onToggleDetails={() => setDetailsOpen((open) => !open)}
          onView={(name) => sceneRef.current?.setView(name)}
        />
      </div>
      {detailsOpen && <Details sim={sim} status={status} />}

      <div className="bottom" ref={bottomRef}>
        {message !== null && (
          <p className={`panel hint${status.notice !== null ? ' hint-notice' : ''}`} role="status">
            {message}
          </p>
        )}
        <Dock
          sim={sim}
          status={status}
          tool={tool}
          placeBlocked={placeBlocked}
          overviewRef={overviewRef}
          onTool={setTool}
          onSave={() => download(sim.saveReplay(), `lanesim-tick-${status.tick}.lsreplay`)}
          onLoad={(file) => void load(file)}
        />
      </div>

      {dropping && <div className="drop">Drop a replay file to play it back</div>}
    </div>
  );
}
