// Where a sighting was photographed. Stored on the sighting as
//   location: { latitude, longitude, accuracy, source, place? }
// accuracy is in metres (null when the source doesn't say), source is
// 'device' (the phone's position when a camera photo came back) or 'photo'
// (GPS data inside a gallery photo), and place is an optional short name
// looked up afterwards ("Marsh Lane, London"). Sightings saved before this
// existed, or without permission, simply have no location.

const COORDINATE_DECIMALS = 6; // about 10 cm, far finer than any phone fix

function round(value) {
  const factor = 10 ** COORDINATE_DECIMALS;
  return Math.round(value * factor) / factor;
}

// Cameras without a fix sometimes write 0,0 rather than leaving the tags
// out. Nobody photographs birds in the Gulf of Guinea, so it's treated as
// missing.
export function isValidCoordinate(latitude, longitude) {
  return (
    Number.isFinite(latitude) &&
    Number.isFinite(longitude) &&
    Math.abs(latitude) <= 90 &&
    Math.abs(longitude) <= 180 &&
    !(latitude === 0 && longitude === 0)
  );
}

function parseRational(part) {
  const [num, den] = String(part).trim().split('/').map(Number);
  if (den === undefined) return num;
  return den === 0 ? NaN : num / den;
}

// EXIF GPS values come in several shapes depending on platform and
// library: a signed decimal (expo-image-picker on Android), an unsigned
// decimal plus a Ref (iOS), [deg, min, sec], or the raw rational string
// "51/1,33/1,2012/100".
function toDegrees(value) {
  if (typeof value === 'number') return value;
  let parts = null;
  if (Array.isArray(value)) parts = value.map(Number);
  else if (typeof value === 'string') parts = value.split(',').map(parseRational);
  if (!parts || parts.length === 0 || parts.some((p) => !Number.isFinite(p))) return NaN;
  const [deg, min = 0, sec = 0] = parts;
  return deg + min / 60 + sec / 3600;
}

// Android already signs the value and also sets the Ref, so the Ref
// decides the sign on its own rather than being applied on top.
function applyRef(degrees, ref, negativeRef) {
  if (typeof ref !== 'string' || ref.trim() === '') return degrees;
  const magnitude = Math.abs(degrees);
  return ref.trim().toUpperCase().startsWith(negativeRef) ? -magnitude : magnitude;
}

// Where a chosen photo was taken, from its EXIF GPS tags, or null when the
// photo doesn't say (most screenshots, edited or shared images, and photos
// whose location Android withheld).
export function photoLocation(exif) {
  if (!exif) return null;
  const latitude = applyRef(toDegrees(exif.GPSLatitude), exif.GPSLatitudeRef, 'S');
  const longitude = applyRef(toDegrees(exif.GPSLongitude), exif.GPSLongitudeRef, 'W');
  if (!isValidCoordinate(latitude, longitude)) return null;
  return { latitude: round(latitude), longitude: round(longitude), accuracy: null, source: 'photo' };
}

// A sighting location from an expo-location position.
export function locationFromPosition(position) {
  const coords = position?.coords;
  if (!coords || !isValidCoordinate(coords.latitude, coords.longitude)) return null;
  const accuracy = Number.isFinite(coords.accuracy) ? Math.round(coords.accuracy) : null;
  return { latitude: round(coords.latitude), longitude: round(coords.longitude), accuracy, source: 'device' };
}

// A short place name from a reverse-geocoded address: the street (never
// the house number) and the town. Null when the geocoder found nothing
// useful.
export function formatPlace(address) {
  if (!address) return null;
  const local = address.street || address.district || address.name;
  const area = address.city || address.subregion || address.region;
  const parts = [local, area].filter((part) => typeof part === 'string' && part.trim() !== '');
  const unique = parts.filter((part, index) => parts.indexOf(part) === index);
  return unique.length > 0 ? unique.join(', ') : null;
}

export function hasLocation(sighting) {
  const location = sighting?.location;
  return Boolean(location && isValidCoordinate(location.latitude, location.longitude));
}

// How many distinct spots a set of sightings covers, for a subtitle:
// sightings in the same cell of a roughly 100 m grid count as one place.
// A grid can split two close pins across a cell edge, which is fine for a
// count.
export function countPlaces(sightings) {
  const keys = new Set(
    sightings.filter(hasLocation).map((s) => `${s.location.latitude.toFixed(3)},${s.location.longitude.toFixed(3)}`)
  );
  return keys.size;
}

const REGION_PADDING = 1.5;
const MIN_REGION_DELTA = 0.01; // roughly 1 km: close enough to see the streets around a single pin

// A map region that shows every location with a margin, for the map's
// first frame (lite mode can't animate to fit afterwards).
export function regionForLocations(locations) {
  const valid = locations.filter((l) => l && isValidCoordinate(l.latitude, l.longitude));
  if (valid.length === 0) return null;
  const lats = valid.map((l) => l.latitude);
  const lons = valid.map((l) => l.longitude);
  const minLat = Math.min(...lats);
  const maxLat = Math.max(...lats);
  const minLon = Math.min(...lons);
  const maxLon = Math.max(...lons);
  return {
    latitude: (minLat + maxLat) / 2,
    longitude: (minLon + maxLon) / 2,
    latitudeDelta: Math.max((maxLat - minLat) * REGION_PADDING, MIN_REGION_DELTA),
    longitudeDelta: Math.max((maxLon - minLon) * REGION_PADDING, MIN_REGION_DELTA),
  };
}

// The same view as a camera with a zoom level, for lite maps, which draw
// a still image from the camera and don't reliably honour a region.
// Zoom z shows about 360 / 2^z degrees of longitude across a phone-wide
// map; latitude counts double because the preview is about half as tall
// as it is wide. Rounded down, so every pin stays in view.
export function cameraForRegion(region) {
  if (!region) return null;
  const span = Math.max(region.longitudeDelta, region.latitudeDelta * 2);
  const zoom = Math.min(17, Math.max(3, Math.floor(Math.log2(360 / span))));
  return { center: { latitude: region.latitude, longitude: region.longitude }, zoom, heading: 0, pitch: 0 };
}

// Opens turn-by-turn directions in the Google Maps app (or the browser
// when it isn't installed). A plain link: no Maps Platform API is called,
// so it costs nothing.
export function directionsUrl(location) {
  return `https://www.google.com/maps/dir/?api=1&destination=${location.latitude},${location.longitude}`;
}
