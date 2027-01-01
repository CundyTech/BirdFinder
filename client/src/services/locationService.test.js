import * as Location from 'expo-location';
import { getSightingPosition, lookUpPlaceName } from './locationService';

jest.mock('expo-location', () => ({
  Accuracy: { Balanced: 3 },
  getForegroundPermissionsAsync: jest.fn(),
  requestForegroundPermissionsAsync: jest.fn(),
  getLastKnownPositionAsync: jest.fn(),
  getCurrentPositionAsync: jest.fn(),
  reverseGeocodeAsync: jest.fn(),
}));

const POSITION = { coords: { latitude: 51.5568, longitude: -0.0312, accuracy: 12 } };

describe('getSightingPosition', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    jest.spyOn(console, 'warn').mockImplementation(() => {});
    Location.getForegroundPermissionsAsync.mockResolvedValue({ status: 'granted' });
  });

  afterEach(() => {
    jest.useRealTimers();
    console.warn.mockRestore();
  });

  it('returns null without asking when permission is not granted', async () => {
    Location.getForegroundPermissionsAsync.mockResolvedValue({ status: 'denied' });

    expect(await getSightingPosition()).toBeNull();
    expect(Location.requestForegroundPermissionsAsync).not.toHaveBeenCalled();
    expect(Location.getLastKnownPositionAsync).not.toHaveBeenCalled();
  });

  it('uses a recent last known position without waiting for a new fix', async () => {
    Location.getLastKnownPositionAsync.mockResolvedValue(POSITION);

    expect(await getSightingPosition()).toEqual({ latitude: 51.5568, longitude: -0.0312, accuracy: 12, source: 'device' });
    expect(Location.getCurrentPositionAsync).not.toHaveBeenCalled();
  });

  it('asks for a fresh fix when there is no recent position', async () => {
    Location.getLastKnownPositionAsync.mockResolvedValue(null);
    Location.getCurrentPositionAsync.mockResolvedValue(POSITION);

    expect(await getSightingPosition()).toMatchObject({ latitude: 51.5568, source: 'device' });
    expect(Location.getCurrentPositionAsync).toHaveBeenCalledWith({ accuracy: 3 });
  });

  it('gives up after the timeout', async () => {
    jest.useFakeTimers();
    Location.getLastKnownPositionAsync.mockResolvedValue(null);
    Location.getCurrentPositionAsync.mockReturnValue(new Promise(() => {}));

    const pending = getSightingPosition();
    await jest.advanceTimersByTimeAsync(10 * 1000);

    expect(await pending).toBeNull();
  });

  it('returns null instead of throwing when location services are off', async () => {
    Location.getLastKnownPositionAsync.mockRejectedValue(new Error('Location services are disabled'));

    expect(await getSightingPosition()).toBeNull();
  });
});

describe('lookUpPlaceName', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    jest.spyOn(console, 'warn').mockImplementation(() => {});
  });

  afterEach(() => console.warn.mockRestore());

  it('formats the first address found', async () => {
    Location.reverseGeocodeAsync.mockResolvedValue([{ street: 'Marsh Lane', streetNumber: '12', city: 'London' }]);

    expect(await lookUpPlaceName({ latitude: 51.5, longitude: -0.03 })).toBe('Marsh Lane, London');
    expect(Location.reverseGeocodeAsync).toHaveBeenCalledWith({ latitude: 51.5, longitude: -0.03 });
  });

  it('returns null when nothing is found or the lookup fails', async () => {
    Location.reverseGeocodeAsync.mockResolvedValue([]);
    expect(await lookUpPlaceName({ latitude: 51.5, longitude: -0.03 })).toBeNull();

    Location.reverseGeocodeAsync.mockRejectedValue(new Error('offline'));
    expect(await lookUpPlaceName({ latitude: 51.5, longitude: -0.03 })).toBeNull();
  });
});
