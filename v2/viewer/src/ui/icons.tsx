import type { MinionKind } from '../engine';

const frame = { width: 16, height: 16, viewBox: '0 0 16 16', 'aria-hidden': true } as const;

export const PlayIcon = () => (
  <svg {...frame}>
    <path d="M4.5 2.8v10.4L13 8z" fill="currentColor" />
  </svg>
);

export const PauseIcon = () => (
  <svg {...frame}>
    <path d="M4 3h3v10H4zM9 3h3v10H9z" fill="currentColor" />
  </svg>
);

export const StepIcon = () => (
  <svg {...frame}>
    <path d="M3.5 3v10L10 8zM11 3h2v10h-2z" fill="currentColor" />
  </svg>
);

export const RestartIcon = () => (
  <svg {...frame}>
    <path
      d="M3.2 8a4.8 4.8 0 1 0 1.5-3.5M3 2.5v2.6h2.6"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
    />
  </svg>
);

/** The same three shapes the scene draws, so the tool and the lane read as one thing. */
export function KindIcon({ kind }: { kind: MinionKind }) {
  return (
    <svg {...frame} width={14} height={14}>
      {kind === 0 && <circle cx="8" cy="8" r="6" fill="currentColor" />}
      {kind === 1 && <path d="M14.5 8 3 1.8v12.4z" fill="currentColor" />}
      {kind === 2 && <rect x="2" y="2" width="12" height="12" fill="currentColor" />}
    </svg>
  );
}
