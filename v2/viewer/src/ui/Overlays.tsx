import type { Overlays } from '../scene';

const CHOICES: ReadonlyArray<[keyof Overlays, string, string]> = [
  ['targets', 'Target lines', 'From each attacker to its target, with a dot at the target. Solid while it winds up, dashed while it walks or waits.'],
  ['windup', 'Windup rings', 'A ring that fills while an attack winds up. The hit or the shot comes when it closes.'],
  ['towerRange', 'Tower ranges', 'A tower attacks a minion whose edge is inside this circle.'],
  ['attackRange', 'Attack ranges', 'A minion attacks a target whose edge is inside this circle: its range plus its own radius.'],
  ['acquisition', 'Acquisition ranges', 'A minion notices an enemy minion whose centre is inside this dotted circle.'],
  ['collision', 'Collision radii', 'Minions push apart when these circles overlap.'],
  ['centreLine', 'Centre line', 'The line minions march along.'],
  ['grid', 'Distance grid', 'Vertical lines with x in units along the bottom of the lane.'],
];

export function OverlayPanel({ overlays, onChange }: { overlays: Overlays; onChange(overlays: Overlays): void }) {
  return (
    <section className="panel side-card overlays" aria-label="Overlays">
      <h2>Overlays</h2>
      <div className="overlay-grid">
        {CHOICES.map(([key, label, title]) => (
          <label key={key} title={title}>
            <input type="checkbox" checked={overlays[key]} onChange={(event) => onChange({ ...overlays, [key]: event.target.checked })} />
            {label}
          </label>
        ))}
      </div>
      <p className="quiet">A pinned unit always shows its own ranges and target lines.</p>
    </section>
  );
}
