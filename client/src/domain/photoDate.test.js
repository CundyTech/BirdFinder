import { photoTakenAt, isSameLocalDay } from './photoDate';

describe('photoTakenAt', () => {
  it('reads DateTimeOriginal as local time', () => {
    const date = photoTakenAt({ DateTimeOriginal: '2026:10:12 07:41:03' });
    expect([date.getFullYear(), date.getMonth(), date.getDate(), date.getHours(), date.getMinutes()]).toEqual([2026, 9, 12, 7, 41]);
  });

  it('falls back to DateTimeDigitized, then DateTime', () => {
    expect(photoTakenAt({ DateTimeDigitized: '2025:01:02 03:04:05' }).getFullYear()).toBe(2025);
    expect(photoTakenAt({ DateTime: '2024:06:07 08:09:10' }).getMonth()).toBe(5);
  });

  it('returns null when the photo has no usable date', () => {
    expect(photoTakenAt(null)).toBeNull();
    expect(photoTakenAt({})).toBeNull();
    expect(photoTakenAt({ DateTimeOriginal: 'not a date' })).toBeNull();
    expect(photoTakenAt({ DateTimeOriginal: 20261012 })).toBeNull();
  });
});

describe('isSameLocalDay', () => {
  it('compares calendar days, ignoring the time', () => {
    expect(isSameLocalDay(new Date(2026, 10, 30, 0, 5), new Date(2026, 10, 30, 23, 55))).toBe(true);
    expect(isSameLocalDay(new Date(2026, 10, 30, 23, 59), new Date(2026, 11, 1, 0, 1))).toBe(false);
  });
});
