// The wave-position plot: lane position against game time for this run and, when chosen, a reference trace.
// A larger strip shows the two fronts and the fight position, a smaller one the minion counts.
import { fightPosition } from './history';
import type { Trace } from './scenario';
import type { Lane } from './sim';

export interface PlotModel {
  run: Trace;
  /** The game time of each wave of this run, in seconds. */
  waves: readonly number[];
  compare: Trace | null;
  nowSeconds: number;
  /** The game time at the right edge. */
  endSeconds: number;
  lane: Lane;
  /** Show the lane from spawn to spawn. Otherwise from just behind one outer tower to just behind the other. */
  wholeLane: boolean;
  hoverSeconds: number | null;
}

export interface PlotValues {
  seconds: number;
  front0: number;
  front1: number;
  fight: number;
  count0: number;
  count1: number;
}

interface Palette {
  text: string;
  quiet: string;
  line: string;
  team: [string, string];
}

const LEFT = 52;
const RIGHT = 10;
const TOP = 8;
const BOTTOM = 18;
const STRIP = 30;
const GAP = 8;
const FONT = '11px system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
const TIME_STEPS = [5, 10, 15, 30, 60, 120, 300, 600];

function readPalette(): Palette {
  const style = getComputedStyle(document.documentElement);
  const read = (name: string) => style.getPropertyValue(name).trim();
  return { text: read('--text'), quiet: read('--quiet'), line: read('--panel-line'), team: [read('--team-0'), read('--team-1')] };
}

/** The values of a trace at a game time: its nearest sample. Null outside the trace. */
export function valuesAt(trace: Trace, seconds: number, fightingDistance: number): PlotValues | null {
  const index = Math.round(seconds / trace.everySeconds);
  if (index < 0 || index >= trace.length) {
    return null;
  }
  return {
    seconds: index * trace.everySeconds,
    front0: trace.front0[index],
    front1: trace.front1[index],
    fight: fightPosition(trace.front0[index], trace.front1[index], fightingDistance),
    count0: trace.count0[index],
    count1: trace.count1[index],
  };
}

/** The game time under a horizontal position of the plot, or null outside its time axis. */
export function secondsAt(offsetX: number, width: number, endSeconds: number): number | null {
  const share = (offsetX - LEFT) / (width - LEFT - RIGHT);
  return share < 0 || share > 1 ? null : share * endSeconds;
}

function clockText(seconds: number): string {
  const whole = Math.round(seconds);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, '0')}`;
}

export function drawPlot(canvas: HTMLCanvasElement, model: PlotModel): void {
  const ctx = canvas.getContext('2d')!;
  const ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
  }
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const p = readPalette();
  const lane = model.lane;

  const plotRight = width - RIGHT;
  const stripBottom = height - BOTTOM;
  const stripTop = stripBottom - STRIP;
  const mainBottom = stripTop - GAP;
  const mainHeight = mainBottom - TOP;
  if (plotRight - LEFT < 40 || mainHeight < 30) {
    return;
  }

  // A tower reaches this far along the centre line, because it stands beside it.
  const reachOnLine = (towerY: number) => Math.sqrt(Math.max(0, lane.tower.attackRange ** 2 - towerY ** 2));
  const outerReach = reachOnLine(lane.tower.outerY);
  const extent = model.wholeLane ? lane.spawnX : lane.outerTowerX + outerReach + 250;
  const sx = (seconds: number) => LEFT + (seconds / model.endSeconds) * (plotRight - LEFT);
  // Team 1's side of the lane, positive x, is at the top.
  const sy = (x: number) => TOP + ((extent - x) / (2 * extent)) * mainHeight;

  ctx.font = FONT;
  ctx.textBaseline = 'middle';

  ctx.save();
  ctx.beginPath();
  ctx.rect(LEFT, TOP, plotRight - LEFT, mainHeight);
  ctx.clip();

  const band = (team: 0 | 1, towerX: number, reach: number) => {
    const x = team === 0 ? -towerX : towerX;
    if (Math.abs(x) - reach > extent) {
      return;
    }
    ctx.fillStyle = p.team[team];
    ctx.globalAlpha = 0.1;
    ctx.fillRect(LEFT, sy(x + reach), plotRight - LEFT, sy(x - reach) - sy(x + reach));
    ctx.globalAlpha = 0.55;
    ctx.fillRect(LEFT, Math.round(sy(x)), plotRight - LEFT, 1);
    ctx.globalAlpha = 1;
  };
  for (const team of [0, 1] as const) {
    band(team, lane.outerTowerX, outerReach);
    band(team, lane.innerTowerX, reachOnLine(lane.tower.innerY));
  }

  const gridStep = extent > 4000 ? 2000 : 1000;
  ctx.fillStyle = p.line;
  for (let x = -Math.floor(extent / gridStep) * gridStep; x <= extent; x += gridStep) {
    ctx.fillRect(LEFT, Math.round(sy(x)), plotRight - LEFT, 1);
  }
  ctx.fillStyle = p.quiet;
  ctx.globalAlpha = 0.6;
  ctx.fillRect(LEFT, Math.round(sy(0)), plotRight - LEFT, 1);
  ctx.globalAlpha = 1;

  // Wave spawn times: a tick at the top edge and a faint line down.
  ctx.fillStyle = p.quiet;
  for (const wave of model.waves) {
    const x = Math.round(sx(wave));
    ctx.globalAlpha = 0.16;
    ctx.fillRect(x, TOP, 1, mainHeight);
    ctx.globalAlpha = 0.9;
    ctx.fillRect(x, TOP, 2, 6);
  }
  ctx.globalAlpha = 1;

  const line = (trace: Trace, value: (index: number) => number, colour: string, lineWidth: number, dash: number[], alpha: number) => {
    ctx.strokeStyle = colour;
    ctx.lineWidth = lineWidth;
    ctx.globalAlpha = alpha;
    ctx.setLineDash(dash);
    ctx.lineJoin = 'round';
    ctx.beginPath();
    let drawing = false;
    for (let i = 0; i < trace.length; i += 1) {
      const v = value(i);
      if (Number.isNaN(v)) {
        drawing = false;
        continue;
      }
      const x = sx(i * trace.everySeconds);
      const y = sy(v);
      if (drawing) {
        ctx.lineTo(x, y);
      } else {
        ctx.moveTo(x, y);
        // A sample with no neighbour still leaves a mark.
        ctx.lineTo(x + 0.01, y);
        drawing = true;
      }
    }
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;
  };
  const traceLines = (trace: Trace, dash: number[], alpha: number, weight: number) => {
    line(trace, (i) => trace.front0[i], p.team[0], weight, dash, alpha);
    line(trace, (i) => trace.front1[i], p.team[1], weight, dash, alpha);
    line(trace, (i) => fightPosition(trace.front0[i], trace.front1[i], lane.fightingDistance), p.text, weight + 0.8, dash, alpha);
  };
  if (model.compare !== null) {
    traceLines(model.compare, [5, 4], 0.6, 1.1);
  }
  traceLines(model.run, [], 1, 1.5);
  ctx.restore();

  ctx.strokeStyle = p.line;
  ctx.lineWidth = 1;
  ctx.strokeRect(LEFT + 0.5, TOP + 0.5, plotRight - LEFT - 1, mainHeight - 1);
  ctx.strokeRect(LEFT + 0.5, stripTop + 0.5, plotRight - LEFT - 1, STRIP - 1);

  ctx.fillStyle = p.quiet;
  ctx.textAlign = 'right';
  for (let x = -Math.floor(extent / gridStep) * gridStep; x <= extent; x += gridStep) {
    const y = sy(x);
    if (y > TOP + 6 && y < mainBottom - 6) {
      ctx.fillText(x.toLocaleString('en-US').replace('-', '−'), LEFT - 6, y);
    }
  }

  // The count strip: minions per team, as steps.
  let most = 12;
  for (const trace of model.compare === null ? [model.run] : [model.run, model.compare]) {
    for (let i = 0; i < trace.length; i += 1) {
      most = Math.max(most, trace.count0[i], trace.count1[i]);
    }
  }
  const cy = (count: number) => stripBottom - 2 - (count / most) * (STRIP - 5);
  ctx.save();
  ctx.beginPath();
  ctx.rect(LEFT, stripTop, plotRight - LEFT, STRIP);
  ctx.clip();
  const steps = (trace: Trace, counts: ArrayLike<number>, colour: string, dash: number[], alpha: number, shift: number) => {
    ctx.strokeStyle = colour;
    ctx.lineWidth = 1.4;
    ctx.globalAlpha = alpha;
    ctx.setLineDash(dash);
    ctx.beginPath();
    for (let i = 0; i < trace.length; i += 1) {
      const x = sx(i * trace.everySeconds);
      // The two teams are drawn a pixel apart, so equal counts do not hide each other.
      const y = cy(counts[i]) + shift;
      if (i === 0) {
        ctx.moveTo(x, y);
      } else {
        ctx.lineTo(x, cy(counts[i - 1]) + shift);
        ctx.lineTo(x, y);
      }
    }
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;
  };
  if (model.compare !== null) {
    steps(model.compare, model.compare.count0, p.team[0], [4, 3], 0.6, -1);
    steps(model.compare, model.compare.count1, p.team[1], [4, 3], 0.6, 1);
  }
  steps(model.run, model.run.count0, p.team[0], [], 1, -1);
  steps(model.run, model.run.count1, p.team[1], [], 1, 1);
  ctx.restore();
  ctx.fillStyle = p.quiet;
  ctx.textAlign = 'right';
  ctx.fillText(String(most), LEFT - 6, stripTop + 6);
  ctx.fillText('0', LEFT - 6, stripBottom - 5);

  const pixelsPerSecond = (plotRight - LEFT) / model.endSeconds;
  const timeStep = TIME_STEPS.find((step) => step * pixelsPerSecond >= 56) ?? 1200;
  ctx.textAlign = 'center';
  for (let seconds = 0; seconds <= model.endSeconds; seconds += timeStep) {
    const x = sx(seconds);
    ctx.fillStyle = p.line;
    ctx.fillRect(Math.round(x), stripBottom, 1, 4);
    ctx.fillStyle = p.quiet;
    if (x > LEFT + 12 && x < plotRight - 12) {
      ctx.fillText(clockText(seconds), x, stripBottom + 10);
    } else if (seconds === 0) {
      ctx.textAlign = 'left';
      ctx.fillText('0:00', LEFT, stripBottom + 10);
      ctx.textAlign = 'center';
    }
  }

  const cursor = (seconds: number, alpha: number, dash: number[]) => {
    if (seconds < 0 || seconds > model.endSeconds) {
      return;
    }
    ctx.strokeStyle = p.text;
    ctx.globalAlpha = alpha;
    ctx.lineWidth = 1;
    ctx.setLineDash(dash);
    ctx.beginPath();
    ctx.moveTo(Math.round(sx(seconds)) + 0.5, TOP);
    ctx.lineTo(Math.round(sx(seconds)) + 0.5, stripBottom);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;
  };
  cursor(model.nowSeconds, 0.45, [2, 3]);
  if (model.hoverSeconds !== null) {
    cursor(model.hoverSeconds, 0.9, []);
  }
}
