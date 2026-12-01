// EXIF dates look like "2026:10:12 07:41:03" (local time, no zone).
const EXIF_DATE = /^(\d{4}):(\d{2}):(\d{2})[ T](\d{2}):(\d{2}):(\d{2})/;

// When a chosen photo was taken, from its EXIF metadata, or null when the
// photo doesn't say (screenshots, edited or stripped images). Prefers the
// moment the shutter fired over later digitisation or edit times.
export function photoTakenAt(exif) {
  if (!exif) return null;
  const raw = exif.DateTimeOriginal || exif.DateTimeDigitized || exif.DateTime;
  const match = typeof raw === 'string' ? EXIF_DATE.exec(raw) : null;
  if (!match) return null;
  const [, y, mo, d, h, mi, s] = match.map(Number);
  const date = new Date(y, mo - 1, d, h, mi, s);
  return Number.isNaN(date.getTime()) ? null : date;
}

export function isSameLocalDay(a, b) {
  return a.getFullYear() === b.getFullYear() && a.getMonth() === b.getMonth() && a.getDate() === b.getDate();
}
