import { showablePhoto, creatorFromAttribution } from './birdInfoApi';

describe('showablePhoto', () => {
  const photo = (license_code) => ({
    license_code,
    medium_url: 'https://example.org/medium.jpg',
    attribution: '(c) Jane Doe, some rights reserved (CC BY)',
  });

  it('keeps CC0 and CC BY photos, with their credit', () => {
    expect(showablePhoto(photo('cc-by'))).toEqual({ url: 'https://example.org/medium.jpg', creator: 'Jane Doe', licence: 'CC BY' });
    expect(showablePhoto(photo('cc0')).licence).toBe('CC0');
  });

  it('drops non-commercial and all-rights-reserved photos', () => {
    expect(showablePhoto(photo('cc-by-nc'))).toBeNull();
    expect(showablePhoto(photo('cc-by-nc-nd'))).toBeNull();
    expect(showablePhoto(photo(null))).toBeNull();
    expect(showablePhoto(undefined)).toBeNull();
  });
});

describe('creatorFromAttribution', () => {
  it('takes the name from an iNaturalist attribution', () => {
    expect(creatorFromAttribution('(c) Jane Doe, some rights reserved (CC BY)')).toBe('Jane Doe');
    expect(creatorFromAttribution('Jane Doe, no rights reserved (CC0)')).toBe('Jane Doe');
    expect(creatorFromAttribution(null)).toBe('');
  });
});
