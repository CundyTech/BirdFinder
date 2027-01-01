import { timeAgo, sightingPosition } from './sightingDetails';

describe('timeAgo', () => {
  const now = new Date(2027, 0, 20, 9, 0);

  it('counts calendar days, not 24-hour spans', () => {
    expect(timeAgo(new Date(2027, 0, 20, 7, 0).toISOString(), now)).toEqual({ key: 'today', count: 0 });
    expect(timeAgo(new Date(2027, 0, 19, 23, 30).toISOString(), now)).toEqual({ key: 'yesterday', count: 1 });
    expect(timeAgo(new Date(2027, 0, 15, 12, 0).toISOString(), now)).toEqual({ key: 'days', count: 5 });
  });

  it('moves to weeks, months and years', () => {
    expect(timeAgo(new Date(2027, 0, 6).toISOString(), now)).toEqual({ key: 'weeks', count: 2 });
    expect(timeAgo(new Date(2026, 9, 20).toISOString(), now)).toEqual({ key: 'months', count: 3 });
    expect(timeAgo(new Date(2024, 11, 1).toISOString(), now)).toEqual({ key: 'years', count: 2 });
  });

  it('gives nothing for a bad or future date', () => {
    expect(timeAgo('not a date', now)).toBeNull();
    expect(timeAgo(new Date(2027, 0, 22).toISOString(), now)).toBeNull();
  });
});

describe('sightingPosition', () => {
  // Saved newest first, as the life list keeps them.
  const sightings = [
    { id: 'c', capturedAt: '2026-12-01T10:00:00.000Z' },
    { id: 'b', capturedAt: '2026-06-01T10:00:00.000Z' },
    { id: 'a', capturedAt: '2026-03-01T10:00:00.000Z' },
  ];

  it('numbers sightings oldest first', () => {
    expect(sightingPosition(sightings, 'a')).toEqual({ index: 1, count: 3 });
    expect(sightingPosition(sightings, 'c')).toEqual({ index: 3, count: 3 });
  });

  it('orders a gallery photo by when it was taken, not when it was saved', () => {
    const withOldGalleryPhoto = [{ id: 'old', capturedAt: '2025-01-01T10:00:00.000Z' }, ...sightings];
    expect(sightingPosition(withOldGalleryPhoto, 'old')).toEqual({ index: 1, count: 4 });
  });

  it('keeps saved order for sightings with the same time', () => {
    const same = [
      { id: 'second', capturedAt: '2026-01-01T10:00:00.000Z' },
      { id: 'first', capturedAt: '2026-01-01T10:00:00.000Z' },
    ];
    expect(sightingPosition(same, 'first')).toEqual({ index: 1, count: 2 });
  });

  it('gives nothing for an unknown sighting', () => {
    expect(sightingPosition(sightings, 'missing')).toBeNull();
  });
});
