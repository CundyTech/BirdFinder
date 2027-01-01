import { configureStore } from '@reduxjs/toolkit';
import lifeListReducer, {
  hydrateLifeList,
  recordSighting,
  deleteSighting,
  attachSightingLocation,
  removeAllSightingLocations,
} from './lifeListSlice';
import * as lifeListStorage from '../services/lifeListStorage';
import { lookUpPlaceName } from '../services/locationService';

// Storage itself is covered by lifeListStorage.test.js — mocking it here
// isolates the reducer/thunk wiring, which is what this file is actually
// testing.
jest.mock('../services/lifeListStorage');
jest.mock('../services/locationService');

function makeStore() {
  return configureStore({ reducer: { lifeList: lifeListReducer } });
}

describe('lifeListSlice', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('starts empty and unhydrated', () => {
    const store = makeStore();
    expect(store.getState().lifeList).toEqual({ sightings: [], hydrated: false });
  });

  it('hydrateLifeList loads sightings from storage and marks the slice hydrated', async () => {
    const sightings = [{ id: '1', speciesId: 'Barn_Owl' }];
    lifeListStorage.loadSightings.mockResolvedValue(sightings);
    lifeListStorage.pruneOrphanedPhotos.mockResolvedValue(0);

    const store = makeStore();
    await store.dispatch(hydrateLifeList());
    expect(lifeListStorage.pruneOrphanedPhotos).toHaveBeenCalledWith(sightings);

    expect(store.getState().lifeList).toEqual({ sightings, hydrated: true });
  });

  it('recordSighting forwards its args to storage and replaces state with the result', async () => {
    const updated = [{ id: '2', speciesId: 'Mallard' }];
    lifeListStorage.addSighting.mockResolvedValue(updated);

    const store = makeStore();
    await store.dispatch(
      recordSighting({ speciesId: 'Mallard', confidence: 0.9, sourceUri: 'file:///a.jpg' })
    );

    expect(lifeListStorage.addSighting).toHaveBeenCalledWith({
      speciesId: 'Mallard',
      confidence: 0.9,
      sourceUri: 'file:///a.jpg',
    });
    expect(store.getState().lifeList.sightings).toEqual(updated);
  });

  it('deleteSighting forwards the id to storage and replaces state with the result', async () => {
    lifeListStorage.removeSighting.mockResolvedValue([]);

    const store = makeStore();
    await store.dispatch(deleteSighting('some-id'));

    expect(lifeListStorage.removeSighting).toHaveBeenCalledWith('some-id');
    expect(store.getState().lifeList.sightings).toEqual([]);
  });

  it('does not mark hydrated on a plain recordSighting/deleteSighting — only hydrateLifeList does', async () => {
    lifeListStorage.addSighting.mockResolvedValue([{ id: '1', speciesId: 'Barn_Owl' }]);

    const store = makeStore();
    await store.dispatch(recordSighting({ speciesId: 'Barn_Owl', confidence: 0.9, sourceUri: 'file:///a.jpg' }));

    expect(store.getState().lifeList.hydrated).toBe(false);
  });

  describe('attachSightingLocation', () => {
    const LOCATION = { latitude: 51.5, longitude: -0.03, accuracy: 10, source: 'device' };

    it('stores the pin, then the place name when one is found', async () => {
      const withPin = [{ id: '1', location: LOCATION }];
      const withPlace = [{ id: '1', location: { ...LOCATION, place: 'Marsh Lane, London' } }];
      lifeListStorage.setSightingLocation.mockResolvedValueOnce(withPin).mockResolvedValueOnce(withPlace);
      lookUpPlaceName.mockResolvedValue('Marsh Lane, London');

      const store = makeStore();
      await store.dispatch(attachSightingLocation({ id: '1', location: LOCATION }));

      expect(lifeListStorage.setSightingLocation).toHaveBeenNthCalledWith(1, '1', LOCATION);
      expect(lifeListStorage.setSightingLocation).toHaveBeenNthCalledWith(2, '1', { ...LOCATION, place: 'Marsh Lane, London' });
      expect(store.getState().lifeList.sightings).toEqual(withPlace);
    });

    it('keeps the pin without a second write when no place name is found', async () => {
      const withPin = [{ id: '1', location: LOCATION }];
      lifeListStorage.setSightingLocation.mockResolvedValue(withPin);
      lookUpPlaceName.mockResolvedValue(null);

      const store = makeStore();
      await store.dispatch(attachSightingLocation({ id: '1', location: LOCATION }));

      expect(lifeListStorage.setSightingLocation).toHaveBeenCalledTimes(1);
      expect(store.getState().lifeList.sightings).toEqual(withPin);
    });

    it('skips the lookup when the sighting was removed first', async () => {
      lifeListStorage.setSightingLocation.mockResolvedValue([]);

      const store = makeStore();
      await store.dispatch(attachSightingLocation({ id: 'gone', location: LOCATION }));

      expect(lookUpPlaceName).not.toHaveBeenCalled();
      expect(store.getState().lifeList.sightings).toEqual([]);
    });
  });

  it('removeAllSightingLocations replaces state with the cleared list', async () => {
    lifeListStorage.clearSightingLocations.mockResolvedValue([{ id: '1' }]);

    const store = makeStore();
    await store.dispatch(removeAllSightingLocations());

    expect(store.getState().lifeList.sightings).toEqual([{ id: '1' }]);
  });
});
