import AsyncStorage from '@react-native-async-storage/async-storage';
import { createSemaphore } from './asyncSemaphore';

// Debug builds only: a record of every identification, for tuning the
// model and the confidence threshold. Each entry keeps the model's top
// candidates and what happened next (see domain/identificationStats.js).
// It never leaves the phone unless shared from Settings.
const STORAGE_KEY = 'debug.identificationLog.v1';
const MAX_ENTRIES = 500;
const TOP_KEPT = 3;

const withLock = createSemaphore(1);

export async function loadIdentificationLog() {
  const raw = await AsyncStorage.getItem(STORAGE_KEY);
  if (!raw) return [];
  try {
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function saveLog(entries) {
  return AsyncStorage.setItem(STORAGE_KEY, JSON.stringify(entries.slice(0, MAX_ENTRIES)));
}

// Newest first. `top` is the model's ranked candidates and `band` the
// result's band; the outcome starts as the band.
export function logIdentification({ id, at = new Date().toISOString(), top, band }) {
  return withLock(async () => {
    const entry = {
      id,
      at,
      top: (top || []).slice(0, TOP_KEPT).map((p) => ({ class: p.class, score: Number(p.score) || 0 })),
      band,
      outcome: band,
    };
    const entries = await loadIdentificationLog();
    await saveLog([entry, ...entries]);
    return entry;
  });
}

// Records what the user did with a result. The latest choice wins, so
// picking again after "Not right?" replaces the first pick.
export function setIdentificationOutcome(id, outcome, pickedClass = null) {
  return withLock(async () => {
    const entries = await loadIdentificationLog();
    const index = entries.findIndex((entry) => entry.id === id);
    if (index === -1) return entries;
    const updated = [...entries];
    updated[index] = { ...updated[index], outcome, pickedClass };
    await saveLog(updated);
    return updated;
  });
}

export function clearIdentificationLog() {
  return withLock(() => AsyncStorage.removeItem(STORAGE_KEY));
}
