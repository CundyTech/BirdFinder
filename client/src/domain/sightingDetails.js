const DAY_MS = 24 * 60 * 60 * 1000;

function startOfDay(date) {
  return new Date(date.getFullYear(), date.getMonth(), date.getDate()).getTime();
}

// How long ago a sighting was, as an i18n key under
// sightingDetails.ago plus a count: calendar days for the first week (so a
// photo from last night is "yesterday", not "today"), then weeks, months
// and years. Null for a missing or future date.
export function timeAgo(iso, now = new Date()) {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return null;
  const days = Math.round((startOfDay(now) - startOfDay(date)) / DAY_MS);
  if (days < 0) return null;
  if (days === 0) return { key: 'today', count: 0 };
  if (days === 1) return { key: 'yesterday', count: 1 };
  if (days < 7) return { key: 'days', count: days };
  if (days < 30) return { key: 'weeks', count: Math.floor(days / 7) };
  if (days < 365) return { key: 'months', count: Math.max(1, Math.floor(days / 30.44)) };
  return { key: 'years', count: Math.floor(days / 365.25) };
}

// Where one sighting falls among all of a species' sightings, oldest
// first: { index: 1, count: 3 } is the first of three. Ties keep their
// saved order. Null when the sighting isn't in the list.
export function sightingPosition(sightings, id) {
  const ordered = sightings
    .map((sighting, order) => ({ sighting, order, time: new Date(sighting.capturedAt).getTime() || 0 }))
    .sort((a, b) => a.time - b.time || b.order - a.order);
  const index = ordered.findIndex((entry) => entry.sighting.id === id);
  return index === -1 ? null : { index: index + 1, count: ordered.length };
}
