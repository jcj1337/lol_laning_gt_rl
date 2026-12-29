import type { ReactNode } from 'react';
import { clock, hitPoints, units } from '../format';
import { DAMAGE_TARGETS, GOLD_SOURCES, LANE_NAMES, type Champion, type Minion, type Monster, type Structure, type Unit } from './engine';
import type { OpenReplay, Playback, Status } from './playback';
import { championName, isChampion, isMonster, isStructure, monsterName, structureName, unitName, whole } from './words';

type Rows = Array<[string, ReactNode] | null>;

function Table({ rows }: { rows: Rows }) {
  return (
    <table className="facts">
      <tbody>
        {rows.map(
          (row) =>
            row !== null && (
              <tr key={row[0]}>
                <th scope="row">{row[0]}</th>
                <td>{row[1]}</td>
              </tr>
            ),
        )}
      </tbody>
    </table>
  );
}

export function Inspector({ playback, status, replay }: { playback: Playback; status: Status; replay: OpenReplay }) {
  const frame = status.frame!;
  const { ticksPerSecond, subticksPerTick } = playback.engine;
  const now = status.tick * subticksPerTick;
  const inSeconds = (subticks: number) => `${(subticks / subticksPerTick / ticksPerSecond).toFixed(1)} s`;
  const until = (at: number) => (at > now ? inSeconds(at - now) : 'ready');
  const target = (u: Unit) => (u.target === null ? 'nothing' : unitName(frame, u.target));
  const seen = (u: Unit) => (u.seenBy[0] && u.seenBy[1] ? 'both teams' : u.seenBy[0] ? 'team 0' : u.seenBy[1] ? 'team 1' : 'nobody');

  const champion = (c: Champion): ReactNode => {
    const buffs = (
      [
        ['blue', c.blueUntil],
        ['red', c.redUntil],
        ['Baron', c.baronUntil],
        ['Elder', c.elderUntil],
        ["Herald's eye", c.eyeUntil],
      ] as const
    ).filter(([, end]) => end > now);
    const smites = replay.map.rules.get(`role.${['top', 'jungle', 'mid', 'carry', 'support'][c.role]}.smite`) === 1;
    const items = replay.items.filter((item) => c.items[item.index] > 0);
    return (
      <>
        <Table
          rows={[
            ['State', c.alive ? (c.recallEndsAt > 0 ? `recalling, ${inSeconds(c.recallEndsAt - now)} left` : 'alive') : `dead, back in ${inSeconds(c.respawnAt - now)}`],
            ['Order', c.order === 'attack' ? `attack ${target(c)}` : c.order === 'move' ? `move to ${units(c.destination!.x)}, ${units(c.destination!.y)}` : c.order === 'none' ? 'none' : 'recall'],
            ['HP', `${hitPoints(c.hp)} of ${hitPoints(c.maxHp)}`],
            ['Mana', `${hitPoints(c.mana)} of ${hitPoints(c.maxMana)}`],
            ['Level', `${c.level}, XP ${whole(c.xp)}${c.level < 18 ? ` of ${whole(c.xpForNext)}` : ''}`],
            ['Seen by the enemy', c.seenBy[1 - c.team] ? 'yes' : 'no'],
            ['Orb', c.orbRank === 0 ? 'not learned' : `rank ${c.orbRank}, ${hitPoints(c.orbDamage)} damage, ${until(c.orbReadyAt)}`],
            smites ? ['Smite', `${c.smites} ready${c.smiteReadyAt > now ? `, next in ${inSeconds(c.smiteReadyAt - now)}` : ''}`] : null,
            ['Wards', `${c.wards} ready${c.wardReadyAt > now ? `, next in ${inSeconds(c.wardReadyAt - now)}` : ''}, ${c.wardsPlaced} placed`],
            ['Buffs', buffs.length === 0 ? 'none' : buffs.map(([name, end]) => `${name} ${inSeconds(end - now)}`).join(', ')],
            ['Items', items.length === 0 ? 'none' : items.map((item) => (c.items[item.index] > 1 ? `${c.items[item.index]} ${item.name}` : item.name)).join(', ')],
          ]}
        />
        <h3>Values</h3>
        <Table
          rows={[
            ['Attack damage', hitPoints(c.attackDamage)],
            ['Ability power', hitPoints(c.abilityPower)],
            ['Armor, magic resist', `${(c.armor / 1000).toFixed(1)}, ${(c.magicResist / 1000).toFixed(1)}`],
            ['Speed, attack range', `${c.moveSpeed}, ${c.attackRange}`],
          ]}
        />
        <h3>Since the start</h3>
        <Table
          rows={[
            ['Kills, deaths, assists', `${c.kills}, ${c.deaths}, ${c.assists}`],
            ['Minions, monsters', `${c.creepScore}, ${c.monsters} (${c.largeMonsters} large, ${c.epicMonsters} epic)`],
            ['Structures', c.structures],
            ['Gold', `${whole(c.totalGold)}, ${whole(c.spendableGold)} to spend`],
            ...GOLD_SOURCES.map((source, i): Rows[number] => (c.goldFrom[i] > 0 ? [`Gold from ${source}`, whole(c.goldFrom[i])] : null)),
            ...DAMAGE_TARGETS.map((to, i): Rows[number] => [`Damage to ${to}`, whole(c.damageTo[i])]),
            ['Damage taken', whole(c.damageTaken)],
            ['Healed', whole(c.healed)],
          ]}
        />
      </>
    );
  };

  const structure = (s: Structure): ReactNode => (
    <Table
      rows={[
        ['HP', `${hitPoints(s.hp)} of ${hitPoints(s.maxHp)}`],
        ['State', !s.alive ? (s.backAt > now ? `down, back in ${inSeconds(s.backAt - now)}` : 'destroyed') : s.exposed ? 'can be attacked' : 'protected by what stands before it'],
        s.lane !== null && s.kind !== 'inhibitor' ? ['Plates lost', `${s.platesLost} of 5`] : null,
        s.kind === 'inhibitor' || s.kind === 'nexus' ? null : ['Target', target(s)],
        s.ramp > 0 ? ['Hits in a row', s.ramp] : null,
      ]}
    />
  );

  const monster = (m: Monster): ReactNode => (
    <Table
      rows={[
        ['HP', `${hitPoints(m.hp)} of ${hitPoints(m.maxHp)}`],
        ['Level', m.level],
        ['Mood', m.mood === 'leaving' ? 'walking home' : m.mood],
        ['Target', target(m)],
        ['Seen by', seen(m)],
      ]}
    />
  );

  const minion = (m: Minion): ReactNode => (
    <Table
      rows={[
        ['HP', `${hitPoints(m.hp)} of ${hitPoints(m.maxHp)}`],
        ['Lane', LANE_NAMES[m.lane]],
        ['Target', target(m)],
        ['Seen by', seen(m)],
        m.strengthened ? ['Baron', 'strengthened'] : null,
      ]}
    />
  );

  const u = status.selected;
  const team = status.selection?.team ?? null;
  const title =
    u === null
      ? unitName(frame, status.selection!)
      : isChampion(u)
        ? championName(u.team, u.slot)
        : isStructure(u)
          ? `Team ${u.team} ${structureName(u.slot)}`
          : isMonster(u)
            ? monsterName(u)
            : unitName(frame, u.unit);
  return (
    <section className="panel side-card inspector" aria-label="Inspector">
      <h2>
        {team !== null && <i className={`swatch team-${team}`} />} {title}
        <button className="close" aria-label="Close the inspector" onClick={() => playback.select(null)}>
          ×
        </button>
      </h2>
      {u === null ? (
        <p className="quiet">Not on the map at {clock(status.tick, ticksPerSecond)}.</p>
      ) : (
        <>
          <p className="quiet">
            x {units(u.x)}, y {units(u.y)}
          </p>
          {isChampion(u) ? champion(u) : isStructure(u) ? structure(u) : isMonster(u) ? monster(u) : minion(u as Minion)}
        </>
      )}
    </section>
  );
}
