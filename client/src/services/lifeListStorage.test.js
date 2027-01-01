import AsyncStorage from '@react-native-async-storage/async-storage';
import * as FileSystem from 'expo-file-system';
import {
  loadSightings,
  addSighting,
  removeSighting,
  pruneOrphanedPhotos,
  setSightingLocation,
  clearSightingLocations,
} from './lifeListStorage';

// expo-file-system has no official jest mock (unlike async-storage) — this
// only needs to satisfy the calls lifeListStorage.js actually makes:
// existence checks, directory creation and listing, copy, delete. No real
// file I/O.
jest.mock('expo-file-system', () => ({
  documentDirectory: 'file:///mock-documents/',
  getInfoAsync: jest.fn(),
  makeDirectoryAsync: jest.fn(),
  copyAsync: jest.fn(),
  deleteAsync: jest.fn(),
  readDirectoryAsync: jest.fn(),
}));

describe('lifeListStorage', () => {
  beforeEach(async () => {
    await AsyncStorage.clear();
    jest.clearAllMocks();
    FileSystem.getInfoAsync.mockResolvedValue({ exists: true });
    FileSystem.copyAsync.mockResolvedValue();
    FileSystem.deleteAsync.mockResolvedValue();
    FileSystem.makeDirectoryAsync.mockResolvedValue();
  });

  describe('loadSightings', () => {
    it('returns an empty array when nothing has been saved', async () => {
      expect(await loadSightings()).toEqual([]);
    });

    it('recovers from corrupted JSON instead of throwing', async () => {
      await AsyncStorage.setItem('lifeList.sightings.v1', 'not json{');
      expect(await loadSightings()).toEqual([]);
    });

    it('recovers from a non-array stored value', async () => {
      await AsyncStorage.setItem('lifeList.sightings.v1', JSON.stringify({ not: 'an array' }));
      expect(await loadSightings()).toEqual([]);
    });
  });

  describe('addSighting', () => {
    it('creates the sightings directory only if it does not already exist', async () => {
      FileSystem.getInfoAsync.mockResolvedValue({ exists: false });

      await addSighting({ speciesId: 'Barn_Owl', confidence: 0.95, sourceUri: 'file:///cache/photo.jpg' });

      expect(FileSystem.makeDirectoryAsync).toHaveBeenCalledWith(
        expect.stringContaining('sightings/'),
        { intermediates: true }
      );
    });

    it('skips directory creation when it already exists', async () => {
      FileSystem.getInfoAsync.mockResolvedValue({ exists: true });

      await addSighting({ speciesId: 'Barn_Owl', confidence: 0.95, sourceUri: 'file:///cache/photo.jpg' });

      expect(FileSystem.makeDirectoryAsync).not.toHaveBeenCalled();
    });

    it('copies the photo into permanent storage and records the new sighting', async () => {
      const updated = await addSighting({
        speciesId: 'Barn_Owl',
        confidence: 0.95,
        sourceUri: 'file:///cache/photo.jpg',
      });

      expect(FileSystem.copyAsync).toHaveBeenCalledTimes(1);
      const { from, to } = FileSystem.copyAsync.mock.calls[0][0];
      expect(from).toBe('file:///cache/photo.jpg');
      expect(to).toMatch(/\.jpg$/);

      expect(updated).toHaveLength(1);
      expect(updated[0]).toMatchObject({ speciesId: 'Barn_Owl', confidence: 0.95, photoUri: to });
      expect(updated[0].id).toBeTruthy();
      expect(typeof updated[0].capturedAt).toBe('string');
    });

    it('preserves the source file extension', async () => {
      const updated = await addSighting({ speciesId: 'Barn_Owl', confidence: 0.9, sourceUri: 'file:///cache/photo.png' });
      expect(updated[0].photoUri).toMatch(/\.png$/);
    });

    it('falls back to .jpg when the source has no recognizable extension', async () => {
      const updated = await addSighting({ speciesId: 'Barn_Owl', confidence: 0.9, sourceUri: 'file:///cache/photo' });
      expect(updated[0].photoUri).toMatch(/\.jpg$/);
    });

    it('prepends new sightings so the most recent is first', async () => {
      await addSighting({ speciesId: 'Barn_Owl', confidence: 0.9, sourceUri: 'file:///a.jpg' });
      const updated = await addSighting({ speciesId: 'Mallard', confidence: 0.8, sourceUri: 'file:///b.jpg' });

      expect(updated.map((s) => s.speciesId)).toEqual(['Mallard', 'Barn_Owl']);
    });
  });

  describe('removeSighting', () => {
    it('removes the matching sighting and best-effort deletes its photo file', async () => {
      const [sighting] = await addSighting({ speciesId: 'Barn_Owl', confidence: 0.9, sourceUri: 'file:///a.jpg' });

      const remaining = await removeSighting(sighting.id);

      expect(remaining).toEqual([]);
      expect(FileSystem.deleteAsync).toHaveBeenCalledWith(sighting.photoUri, { idempotent: true });
    });

    it('leaves the list untouched and skips the file delete when the id does not exist', async () => {
      await addSighting({ speciesId: 'Barn_Owl', confidence: 0.9, sourceUri: 'file:///a.jpg' });

      const result = await removeSighting('does-not-exist');

      expect(result).toHaveLength(1);
      expect(FileSystem.deleteAsync).not.toHaveBeenCalled();
    });
  });

  describe('setSightingLocation', () => {
    const LOCATION = { latitude: 51.5568, longitude: -0.0312, accuracy: 12, source: 'device' };

    it('adds a location to the matching sighting only', async () => {
      await addSighting({ speciesId: 'Barn_Owl', confidence: 0.9, sourceUri: 'file:///a.jpg' });
      const [mallard] = await addSighting({ speciesId: 'Mallard', confidence: 0.8, sourceUri: 'file:///b.jpg' });

      const updated = await setSightingLocation(mallard.id, LOCATION);

      expect(updated[0]).toMatchObject({ id: mallard.id, location: LOCATION });
      expect(updated[1].location).toBeUndefined();
      expect(await loadSightings()).toEqual(updated);
    });

    it('does not bring back a sighting removed before its location arrived', async () => {
      const [sighting] = await addSighting({ speciesId: 'Barn_Owl', confidence: 0.9, sourceUri: 'file:///a.jpg' });

      // Undo and the late location land together; the queue runs them in order.
      const [afterRemove, afterLocation] = await Promise.all([
        removeSighting(sighting.id),
        setSightingLocation(sighting.id, LOCATION),
      ]);

      expect(afterRemove).toEqual([]);
      expect(afterLocation).toEqual([]);
      expect(await loadSightings()).toEqual([]);
    });
  });

  describe('clearSightingLocations', () => {
    it('removes every location and keeps the sightings', async () => {
      const [sighting] = await addSighting({ speciesId: 'Barn_Owl', confidence: 0.9, sourceUri: 'file:///a.jpg' });
      await setSightingLocation(sighting.id, { latitude: 51.5, longitude: -0.1, accuracy: null, source: 'photo' });

      const updated = await clearSightingLocations();

      expect(updated).toHaveLength(1);
      expect(updated[0].location).toBeUndefined();
      expect(updated[0].id).toBe(sighting.id);
    });
  });

  describe('pruneOrphanedPhotos', () => {
    const DIR = 'file:///mock-documents/sightings/';
    const NOW = 1_800_000_000_000;
    const old = { exists: true, modificationTime: (NOW - 60 * 60 * 1000) / 1000 };
    const fresh = { exists: true, modificationTime: (NOW - 30 * 1000) / 1000 };

    it('deletes old photos no sighting refers to and keeps the rest', async () => {
      FileSystem.readDirectoryAsync.mockResolvedValue(['kept.jpg', 'orphan.jpg', 'just-copied.jpg']);
      FileSystem.getInfoAsync.mockImplementation(async (uri) =>
        uri === DIR ? { exists: true } : uri.endsWith('just-copied.jpg') ? fresh : old
      );

      const removed = await pruneOrphanedPhotos([{ id: '1', photoUri: `${DIR}kept.jpg` }], NOW);

      expect(removed).toBe(1);
      expect(FileSystem.deleteAsync).toHaveBeenCalledTimes(1);
      expect(FileSystem.deleteAsync).toHaveBeenCalledWith(`${DIR}orphan.jpg`, { idempotent: true });
    });

    it('does nothing when there is no sightings folder yet', async () => {
      FileSystem.getInfoAsync.mockResolvedValue({ exists: false });

      expect(await pruneOrphanedPhotos([], NOW)).toBe(0);
      expect(FileSystem.readDirectoryAsync).not.toHaveBeenCalled();
    });
  });
});
