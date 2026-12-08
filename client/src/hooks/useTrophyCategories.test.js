import { groupSpecies, makeTrophy, forceUnlocked, filterPerkMilestones } from './useTrophyCategories';
import { SPECIES } from '../domain/species';

describe('groupSpecies', () => {
  it('groups by id when group defs have one (TYPE_GROUPS/HABITAT_GROUPS/MIGRATION_GROUPS shape)', () => {
    const groupDefs = [{ id: 'even', label: 'Even' }, { id: 'odd', label: 'Odd' }];
    const idOf = new Map(SPECIES.map((s, i) => [s.id, i % 2 === 0 ? 'even' : 'odd']));

    const result = groupSpecies(groupDefs, (s) => idOf.get(s.id));

    expect(result.get('even').length + result.get('odd').length).toBe(SPECIES.length);
    expect(result.get('even').every((s) => idOf.get(s.id) === 'even')).toBe(true);
  });

  // Regression test: RARITY_TIERS entries only have {key, label, pips}, no
  // id. groupSpecies used to key its lookup map by group.id, falling back to
  // group.label when absent — so every rarity tier's key came out
  // `undefined` and every species silently vanished into a bucket nothing
  // ever read from — every rarity trophy showed 0/0 instead of its real
  // count. It now falls back to `key` instead of `label`, since `label` is
  // translated (see species.js/rarity.js) and unsafe to use as a lookup key.
  it('falls back to key as the map key when group defs have no id (RARITY_TIERS shape)', () => {
    const groupDefs = [{ key: 'Alpha', label: 'Alpha (translated)' }, { key: 'Beta', label: 'Beta (translated)' }];
    const keyOf = new Map(SPECIES.map((s, i) => [s.id, i % 2 === 0 ? 'Alpha' : 'Beta']));

    const result = groupSpecies(groupDefs, (s) => keyOf.get(s.id));

    expect(result.has(undefined)).toBe(false);
    expect(result.get('Alpha').length).toBeGreaterThan(0);
    expect(result.get('Beta').length).toBeGreaterThan(0);
    expect(result.get('Alpha').length + result.get('Beta').length).toBe(SPECIES.length);
  });

  it('skips species whose getGroupIdForSpecies returns nothing', () => {
    const groupDefs = [{ id: 'only' }];
    const result = groupSpecies(groupDefs, () => null);
    expect(result.get('only')).toHaveLength(0);
  });
});

describe('makeTrophy', () => {
  it('counts how many of the group are caught', () => {
    const species = SPECIES.slice(0, 3);
    const caughtSpeciesIds = new Set([species[0].id, species[1].id]);

    const trophy = makeTrophy('Test', 'Test', species, caughtSpeciesIds);

    expect(trophy.total).toBe(3);
    expect(trophy.caughtCount).toBe(2);
    expect(trophy.unlocked).toBe(false);
  });

  it('unlocks only when every species in the group is caught', () => {
    const species = SPECIES.slice(0, 2);
    const caughtSpeciesIds = new Set(species.map((s) => s.id));

    const trophy = makeTrophy('Test', 'Test', species, caughtSpeciesIds);

    expect(trophy.unlocked).toBe(true);
  });

  it('never unlocks an empty group', () => {
    const trophy = makeTrophy('Empty', 'Empty', [], new Set());
    expect(trophy.total).toBe(0);
    expect(trophy.unlocked).toBe(false);
  });
});

describe('filterPerkMilestones', () => {
  const categories = [
    { id: 'rarity' },
    { id: 'achievements' },
    { id: 'milestones' },
  ];

  it('keeps the trophy cabinet categories but hides perk milestones when disabled', () => {
    expect(filterPerkMilestones(categories, false).map((category) => category.id)).toEqual([
      'rarity',
      'achievements',
    ]);
  });

  it('keeps milestones available when perks are enabled', () => {
    expect(filterPerkMilestones(categories, true)).toBe(categories);
  });
});

// DEBUG_UNLOCK_EVERYTHING (config.js) support — see useTrophyCategories.js.
describe('forceUnlocked', () => {
  it('unlocks a species trophy and fills in every species as caught', () => {
    const species = SPECIES.slice(0, 3);
    const trophy = makeTrophy('Test', 'Test', species, new Set());

    const forced = forceUnlocked(trophy);

    expect(forced.unlocked).toBe(true);
    expect(forced.caughtCount).toBe(3);
    expect(species.every((s) => forced.caughtSpeciesIds.has(s.id))).toBe(true);
  });

  it('never unlocks an empty species group, even when forced', () => {
    const trophy = makeTrophy('Empty', 'Empty', [], new Set());
    expect(forceUnlocked(trophy).unlocked).toBe(false);
  });

  it('unlocks a behavior trophy and maxes out its progress counter', () => {
    const trophy = { type: 'behavior', label: 'Test', current: 2, target: 10, unlocked: false };

    const forced = forceUnlocked(trophy);

    expect(forced.unlocked).toBe(true);
    expect(forced.current).toBe(forced.target);
  });
});
