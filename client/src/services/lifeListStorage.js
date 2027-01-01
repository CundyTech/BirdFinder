import AsyncStorage from '@react-native-async-storage/async-storage';
import * as FileSystem from 'expo-file-system';
import { createSemaphore } from './asyncSemaphore';

const STORAGE_KEY = 'lifeList.sightings.v1';
const SIGHTINGS_DIR = `${FileSystem.documentDirectory}sightings/`;

// Every mutator below does read-modify-write on the same key. A location
// arrives a few seconds after its sighting is saved, so without a queue it
// could read the list, lose a race with Undo's delete, and write the
// deleted sighting back (see filmStorage.js for the same pattern).
const withLock = createSemaphore(1);

async function ensureSightingsDir() {
  const info = await FileSystem.getInfoAsync(SIGHTINGS_DIR);
  if (!info.exists) {
    await FileSystem.makeDirectoryAsync(SIGHTINGS_DIR, { intermediates: true });
  }
}

export async function loadSightings() {
  const raw = await AsyncStorage.getItem(STORAGE_KEY);
  if (!raw) return [];
  try {
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

async function saveSightings(sightings) {
  await AsyncStorage.setItem(STORAGE_KEY, JSON.stringify(sightings));
}

// Copies the photo out of ImagePicker's temp cache into permanent app
// storage (the cache can be cleared by the OS at any time), then appends a
// sighting record and persists the updated list. capturedAt is when the
// bird was seen: now for a camera photo, the photo's own date for one
// chosen from the gallery.
export function addSighting({ speciesId, confidence, sourceUri, capturedAt = new Date().toISOString() }) {
  return withLock(async () => {
    await ensureSightingsDir();

    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    const extMatch = /(\.[0-9a-z]+)$/i.exec(sourceUri.split('/').pop() || '');
    const ext = extMatch ? extMatch[1] : '.jpg';
    const destUri = `${SIGHTINGS_DIR}${id}${ext}`;

    await FileSystem.copyAsync({ from: sourceUri, to: destUri });

    const sighting = {
      id,
      speciesId,
      confidence,
      photoUri: destUri,
      capturedAt,
    };

    const sightings = await loadSightings();
    const updated = [sighting, ...sightings];
    await saveSightings(updated);
    return updated;
  });
}

// Photos are copied into SIGHTINGS_DIR before their record is saved, and a
// record can be cleared without its file (the debug Wipe All Data clears
// storage only). Files no sighting refers to are invisible in the app but
// still take space, so they're removed here. Anything modified in the last
// few minutes is left alone in case its record is still being written.
const ORPHAN_MIN_AGE_MS = 10 * 60 * 1000;

export async function pruneOrphanedPhotos(sightings, now = Date.now()) {
  const dirInfo = await FileSystem.getInfoAsync(SIGHTINGS_DIR);
  if (!dirInfo.exists) return 0;

  const referenced = new Set(sightings.map((s) => s.photoUri));
  const names = await FileSystem.readDirectoryAsync(SIGHTINGS_DIR);
  let removed = 0;

  for (const name of names) {
    const uri = `${SIGHTINGS_DIR}${name}`;
    if (referenced.has(uri)) continue;
    const info = await FileSystem.getInfoAsync(uri);
    // modificationTime is in seconds.
    if (!info.exists || now - info.modificationTime * 1000 < ORPHAN_MIN_AGE_MS) continue;
    await FileSystem.deleteAsync(uri, { idempotent: true });
    removed += 1;
  }
  return removed;
}

export function removeSighting(id) {
  return withLock(async () => {
    const sightings = await loadSightings();
    const target = sightings.find((s) => s.id === id);
    const updated = sightings.filter((s) => s.id !== id);
    await saveSightings(updated);

    if (target) {
      // Best-effort: an already-missing file shouldn't block removing the record.
      await FileSystem.deleteAsync(target.photoUri, { idempotent: true });
    }

    return updated;
  });
}

// Adds or replaces where a sighting was photographed. It usually arrives a
// few seconds after the sighting itself; if that sighting has been removed
// in the meantime (Undo), nothing changes.
export function setSightingLocation(id, location) {
  return withLock(async () => {
    const sightings = await loadSightings();
    if (!sightings.some((s) => s.id === id)) return sightings;
    const updated = sightings.map((s) => (s.id === id ? { ...s, location } : s));
    await saveSightings(updated);
    return updated;
  });
}

// Removes every saved location (Settings), keeping the sightings.
export function clearSightingLocations() {
  return withLock(async () => {
    const sightings = await loadSightings();
    const updated = sightings.map(({ location, ...rest }) => rest);
    await saveSightings(updated);
    return updated;
  });
}
