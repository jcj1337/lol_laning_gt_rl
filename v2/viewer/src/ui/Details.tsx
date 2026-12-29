import type { Simulation, Status } from '../sim';

const KEYS: ReadonlyArray<[string, string]> = [
  ['Space', 'Play or pause'],
  ['.', 'Step one tick while paused'],
  ['+ and -', 'Faster and slower'],
  ['Esc', 'Back to the inspect tool'],
  ['Right click', 'In the play tool: move, or attack the enemy unit under the cursor'],
  ['Q', 'In the play tool: cast the Orb at the cursor'],
  ['S and B', 'In the play tool: stop, and recall'],
  ['Click', 'Pin a unit, or use the chosen hand tool'],
  ['Wheel and drag', 'Zoom and pan the lane'],
];

export function Details({ sim, status }: { sim: Simulation; status: Status }) {
  return (
    <aside className="panel side-card details">
      <dl>
        <dt>State digest</dt>
        <dd className="hash">{status.digest}</dd>
        <dt>Ruleset hash</dt>
        <dd className="hash">{status.rulesetHash}</dd>
        <dt>Mechanics version</dt>
        <dd>{sim.engine.mechanicsVersion}</dd>
        <dt>Ticks per second</dt>
        <dd>{sim.engine.ticksPerSecond}</dd>
      </dl>

      <h2>Ruleset</h2>
      <table>
        <tbody>
          {[...sim.rules].map(([key, value]) => (
            <tr key={key}>
              <th scope="row">{key}</th>
              <td>{value.toLocaleString('en-US')}</td>
            </tr>
          ))}
        </tbody>
      </table>

      <h2>Keys</h2>
      <table>
        <tbody>
          {KEYS.map(([key, action]) => (
            <tr key={key}>
              <th scope="row">{key}</th>
              <td>{action}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </aside>
  );
}
