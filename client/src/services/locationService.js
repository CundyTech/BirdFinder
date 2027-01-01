import * as Location from 'expo-location';
import { locationFromPosition, formatPlace } from '../domain/sightingLocation';

// A position this recent is still where the photo was taken: the camera
// was open for a few seconds at most.
const LAST_KNOWN_MAX_AGE_MS = 2 * 60 * 1000;
const LAST_KNOWN_REQUIRED_ACCURACY_M = 100;
const FIX_TIMEOUT_MS = 10 * 1000;
const GEOCODE_TIMEOUT_MS = 8 * 1000;

// Resolves to null if the promise takes longer than ms. The underlying
// request keeps running, but nothing waits for it.
function withTimeout(promise, ms) {
  let timer;
  const timeout = new Promise((resolve) => {
    timer = setTimeout(() => resolve(null), ms);
  });
  return Promise.race([promise, timeout]).finally(() => clearTimeout(timer));
}

// Foreground ("while using the app") access only. BirdFinder never asks
// for background location.
export function getLocationPermission() {
  return Location.getForegroundPermissionsAsync();
}

export function requestLocationPermission() {
  return Location.requestForegroundPermissionsAsync();
}

// Where the phone is now, as a sighting location, or null: no permission,
// location services switched off, or no fix in time. Never asks for
// permission itself, and never throws, so a photo is always saved whether
// or not this works.
export async function getSightingPosition() {
  try {
    const { status } = await Location.getForegroundPermissionsAsync();
    if (status !== 'granted') return null;
    const lastKnown = await Location.getLastKnownPositionAsync({
      maxAge: LAST_KNOWN_MAX_AGE_MS,
      requiredAccuracy: LAST_KNOWN_REQUIRED_ACCURACY_M,
    });
    const position =
      lastKnown ?? (await withTimeout(Location.getCurrentPositionAsync({ accuracy: Location.Accuracy.Balanced }), FIX_TIMEOUT_MS));
    return position ? locationFromPosition(position) : null;
  } catch (err) {
    console.warn('Could not get the location for a sighting:', err?.message || err);
    return null;
  }
}

// A short place name for a location ("Marsh Lane, London"), or null.
// expo-location uses Android's built-in geocoder, which needs a network
// connection but no API key, and isn't billed.
export async function lookUpPlaceName({ latitude, longitude }) {
  try {
    const addresses = await withTimeout(Location.reverseGeocodeAsync({ latitude, longitude }), GEOCODE_TIMEOUT_MS);
    return formatPlace(addresses?.[0]);
  } catch (err) {
    console.warn('Could not look up a place name:', err?.message || err);
    return null;
  }
}
