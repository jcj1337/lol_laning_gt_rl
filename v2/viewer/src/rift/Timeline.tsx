import { useRef, type PointerEvent } from 'react';
import { clock } from '../format';
import type { RiftEvent } from './engine';
import type { Playback, Status } from './playback';
import { eventText } from './words';

const SHAPES: Record<RiftEvent['kind'], string> = { kill: 'kill', structure: 'structure', monster: 'monster', 'inhibitor back': 'back', over: 'over' };

/** Team 0's events stand above the line and team 1's below it. */
export function Timeline({ playback, status }: { playback: Playback; status: Status }) {
  const track = useRef<HTMLDivElement>(null);
  const perSecond = playback.engine.ticksPerSecond;
  const share = (tick: number) => `${(100 * tick) / Math.max(status.length, 1)}%`;

  const seekTo = (event: PointerEvent) => {
    const box = track.current!.getBoundingClientRect();
    playback.seek(((event.clientX - box.left) / box.width) * status.length);
  };
  const minutes = status.length / perSecond / 60;
  const everyMinutes = minutes > 25 ? 5 : minutes > 10 ? 2 : 1;
  const labels = Array.from({ length: Math.floor(minutes / everyMinutes) + 1 }, (_, i) => i * everyMinutes);

  return (
    <div
      ref={track}
      className="timeline"
      role="slider"
      aria-label="Game time"
      aria-valuemin={0}
      aria-valuemax={status.length}
      aria-valuenow={status.tick}
      aria-valuetext={clock(status.tick, perSecond)}
      tabIndex={0}
      onPointerDown={(event) => {
        event.currentTarget.setPointerCapture(event.pointerId);
        seekTo(event);
      }}
      onPointerMove={(event) => {
        if (event.buttons === 1) {
          seekTo(event);
        }
      }}
    >
      <div className="rail" />
      <div className="scanned" style={{ width: share(status.scanned) }} title="Events are known up to here" />
      <div className="played" style={{ width: share(status.tick) }} />
      {labels.map((minute) => (
        <span key={minute} className="minute quiet" style={{ left: share(minute * 60 * perSecond) }}>
          {minute}:00
        </span>
      ))}
      {status.events.map((event, i) => (
        <i
          key={i}
          className={`mark mark-${SHAPES[event.kind]} team-${event.team ?? 'both'}`}
          style={{ left: share(event.tick) }}
          title={`${clock(event.tick, perSecond)}  ${eventText(event)}`}
        />
      ))}
      <div className="head" style={{ left: share(status.tick) }} />
    </div>
  );
}
