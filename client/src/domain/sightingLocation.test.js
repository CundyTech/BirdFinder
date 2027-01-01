import {
  isValidCoordinate,
  photoLocation,
  locationFromPosition,
  formatPlace,
  hasLocation,
  countPlaces,
  regionForLocations,
  cameraForRegion,
  directionsUrl,
} from './sightingLocation';

describe('isValidCoordinate', () => {
  it('accepts ordinary coordinates', () => {
    expect(isValidCoordinate(51.5568, -0.0312)).toBe(true);
  });

  it('rejects out-of-range, non-numeric and 0,0 values', () => {
    expect(isValidCoordinate(91, 0.5)).toBe(false);
    expect(isValidCoordinate(51, 181)).toBe(false);
    expect(isValidCoordinate(NaN, 0.5)).toBe(false);
    expect(isValidCoordinate('51', '-0.03')).toBe(false);
    expect(isValidCoordinate(0, 0)).toBe(false);
  });
});

describe('photoLocation', () => {
  it('returns null without EXIF or GPS tags', () => {
    expect(photoLocation(null)).toBeNull();
    expect(photoLocation({ DateTimeOriginal: '2026:10:12 07:41:03' })).toBeNull();
  });

  it('reads Android signed decimals, where the Ref agrees with the sign', () => {
    expect(
      photoLocation({ GPSLatitude: 51.5568, GPSLatitudeRef: 'N', GPSLongitude: -0.0312, GPSLongitudeRef: 'W' })
    ).toEqual({ latitude: 51.5568, longitude: -0.0312, accuracy: null, source: 'photo' });
  });

  it('applies the Ref to unsigned iOS values', () => {
    expect(photoLocation({ GPSLatitude: 33.86, GPSLatitudeRef: 'S', GPSLongitude: 151.2, GPSLongitudeRef: 'E' })).toMatchObject({
      latitude: -33.86,
      longitude: 151.2,
    });
  });

  it('keeps the sign of a decimal when there is no Ref', () => {
    expect(photoLocation({ GPSLatitude: 51.5, GPSLongitude: -1.25 })).toMatchObject({ latitude: 51.5, longitude: -1.25 });
  });

  it('parses degrees, minutes and seconds as an array or a rational string', () => {
    const fromArray = photoLocation({ GPSLatitude: [51, 33, 24.48], GPSLatitudeRef: 'N', GPSLongitude: [0, 1, 52.32], GPSLongitudeRef: 'W' });
    expect(fromArray.latitude).toBeCloseTo(51.5568, 4);
    expect(fromArray.longitude).toBeCloseTo(-0.0312, 4);

    const fromString = photoLocation({ GPSLatitude: '51/1,33/1,2448/100', GPSLatitudeRef: 'N', GPSLongitude: '0/1,1/1,5232/100', GPSLongitudeRef: 'W' });
    expect(fromString).toEqual(fromArray);
  });

  it('treats 0,0 and garbage as no location', () => {
    expect(photoLocation({ GPSLatitude: 0, GPSLongitude: 0 })).toBeNull();
    expect(photoLocation({ GPSLatitude: 'abc', GPSLongitude: 1 })).toBeNull();
    expect(photoLocation({ GPSLatitude: '51/0', GPSLongitude: 1 })).toBeNull();
  });
});

describe('locationFromPosition', () => {
  it('keeps the coordinates and rounds the accuracy to whole metres', () => {
    expect(locationFromPosition({ coords: { latitude: 51.55681234567, longitude: -0.0312, accuracy: 14.6 } })).toEqual({
      latitude: 51.556812,
      longitude: -0.0312,
      accuracy: 15,
      source: 'device',
    });
  });

  it('allows a missing accuracy and rejects a missing position', () => {
    expect(locationFromPosition({ coords: { latitude: 51.5, longitude: -0.1, accuracy: null } }).accuracy).toBeNull();
    expect(locationFromPosition(null)).toBeNull();
    expect(locationFromPosition({ coords: { latitude: 0, longitude: 0 } })).toBeNull();
  });
});

describe('formatPlace', () => {
  it('names the street and town, without the house number', () => {
    expect(formatPlace({ name: '12 Marsh Lane', streetNumber: '12', street: 'Marsh Lane', city: 'London' })).toBe('Marsh Lane, London');
  });

  it('falls back to the district and region', () => {
    expect(formatPlace({ district: 'Walthamstow', region: 'England' })).toBe('Walthamstow, England');
  });

  it('does not repeat a name', () => {
    expect(formatPlace({ district: 'Dunwich', city: 'Dunwich' })).toBe('Dunwich');
  });

  it('returns null when there is nothing to show', () => {
    expect(formatPlace(null)).toBeNull();
    expect(formatPlace({ country: null, street: ' ' })).toBeNull();
  });
});

describe('hasLocation and countPlaces', () => {
  const at = (latitude, longitude) => ({ location: { latitude, longitude } });

  it('only counts sightings with a usable location', () => {
    expect(hasLocation(at(51.5, -0.1))).toBe(true);
    expect(hasLocation({})).toBe(false);
    expect(hasLocation(at(0, 0))).toBe(false);
  });

  it('counts photos taken a few metres apart as one place', () => {
    expect(countPlaces([at(51.55681, -0.03121), at(51.55683, -0.03124), at(51.6, -0.2), {}])).toBe(2);
    expect(countPlaces([])).toBe(0);
  });
});

describe('regionForLocations', () => {
  it('returns null with nothing to show', () => {
    expect(regionForLocations([])).toBeNull();
    expect(regionForLocations([null, { latitude: 0, longitude: 0 }])).toBeNull();
  });

  it('centres a single pin at street level', () => {
    expect(regionForLocations([{ latitude: 51.5, longitude: -0.1 }])).toEqual({
      latitude: 51.5,
      longitude: -0.1,
      latitudeDelta: 0.01,
      longitudeDelta: 0.01,
    });
  });

  it('fits several pins with a margin', () => {
    const region = regionForLocations([
      { latitude: 51.5, longitude: -0.2 },
      { latitude: 51.7, longitude: 0.0 },
    ]);
    expect(region.latitude).toBeCloseTo(51.6);
    expect(region.longitude).toBeCloseTo(-0.1);
    expect(region.latitudeDelta).toBeCloseTo(0.3);
    expect(region.longitudeDelta).toBeCloseTo(0.3);
  });
});

describe('cameraForRegion', () => {
  it('shows a single pin at street level', () => {
    expect(cameraForRegion({ latitude: 51.5, longitude: -0.1, latitudeDelta: 0.01, longitudeDelta: 0.01 })).toEqual({
      center: { latitude: 51.5, longitude: -0.1 },
      zoom: 14,
      heading: 0,
      pitch: 0,
    });
  });

  it('zooms out to fit a wider spread, within limits', () => {
    expect(cameraForRegion({ latitude: 52, longitude: -1, latitudeDelta: 0.3, longitudeDelta: 0.3 }).zoom).toBe(9);
    expect(cameraForRegion({ latitude: 52, longitude: -1, latitudeDelta: 100, longitudeDelta: 300 }).zoom).toBe(3);
    expect(cameraForRegion(null)).toBeNull();
  });
});

describe('directionsUrl', () => {
  it('links to Google Maps directions', () => {
    expect(directionsUrl({ latitude: 51.5, longitude: -0.1 })).toBe('https://www.google.com/maps/dir/?api=1&destination=51.5,-0.1');
  });
});
