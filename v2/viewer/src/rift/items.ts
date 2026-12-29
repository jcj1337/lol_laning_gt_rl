import { itemsOf, type Item } from '../engine';

/** The lane's eight items, and after them those that only the full map sells, in the order of the champion's record. */
export function riftItemsOf(rules: Map<string, number>): Item[] {
  const lane = itemsOf(rules);
  const keys = [...rules.keys()].filter((key) => key.startsWith('gear.') && key.endsWith('.cost')).map((key) => key.split('.')[1]);
  const gear = keys.map((key, n) => {
    const value = (field: string) => rules.get(`gear.${key}.${field}`)!;
    const parts: ReadonlyArray<[number, string]> = [
      [value('attack_damage') / 100, 'attack damage'],
      [value('ability_power') / 100, 'ability power'],
      [value('attack_speed') / 100, '% attack speed'],
      [value('crit_share') / 100, '% more damage from attacks'],
      [value('hp') / 100, 'HP'],
      [value('armor') / 1000, 'armor'],
      [value('magic_resist') / 1000, 'magic resistance'],
      [value('haste'), 'haste'],
      [value('move_speed'), 'speed'],
    ];
    const words = key.split('_').join(' ');
    return {
      index: lane.length + n,
      key,
      name: words[0].toUpperCase() + words.slice(1),
      gives: parts
        .filter(([amount]) => amount !== 0)
        .map(([amount, what]) => (what.startsWith('%') ? `${amount}${what}` : `${amount} ${what}`))
        .join(', '),
    };
  });
  return [...lane, ...gear];
}
