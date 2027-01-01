// Central config for API base URL.
export const API_BASE = 'https://birdfinder-api.cundytech.com';

// Must match the API_KEY env var the server was started with. Set via
// client/.env (gitignored — copy client/.env.example to get started), not
// hardcoded here, so the real value never lands in git history. Still
// extractable by anyone who unpacks the built app — this only stops
// casual/opportunistic traffic, not a determined attacker. See api/README.md.
export const API_KEY = process.env.EXPO_PUBLIC_API_KEY;
if (!API_KEY) {
  console.warn('EXPO_PUBLIC_API_KEY is not set — API requests will be rejected. Copy client/.env.example to client/.env and fill it in.');
} else {
  // Mask the key in logs: show first 6 and last 4 chars plus length
  const masked = API_KEY.length > 10 ? `${API_KEY.slice(0, 6)}…${API_KEY.slice(-4)}` : API_KEY;
  console.log(`Loaded EXPO_PUBLIC_API_KEY (masked=${masked} len=${API_KEY.length})`);
}

// The identification's top score (%) decides what happens to a photo. At
// or over LOW_CONFIDENCE_THRESHOLD it's a strong match and saved straight
// away. From UNRECOGNIZED_THRESHOLD up to that, the swipe matcher asks the
// user to pick from the likely birds before anything is saved. Under
// UNRECOGNIZED_THRESHOLD the app says it couldn't identify the photo.
// Debug builds log how these play out (Settings > Debug).
export const LOW_CONFIDENCE_THRESHOLD = 80;
export const UNRECOGNIZED_THRESHOLD = 40;

// Temporarily disables trophy rewards, streak perks, cosmetics, and the
// unlimited-Film offer. The Trophy Cabinet, Film allowance, and rewarded ads remain active.
export const PERKS_ENABLED = false;

// Minimum time the loading screen stays up, even if on-device inference
// finishes sooner. Just long enough to avoid a jarring flash between the
// camera and the result; anything longer is waiting the user can feel.
export const MIN_LOADING_DURATION_MS = 1200;

// Dev-only escape hatch: when true, every trophy/milestone shows as already
// unlocked (see useTrophyCategories.js) and the one-time unlock is treated
// as owned (see premiumSlice.js) — lets you see the "everything unlocked"
// state (frames, deep-dive lore, unlimited Film, etc.) without actually
// grinding for it. Trophy unlocks cascade into their rewards through the
// normal claim effects in App.js, so nothing else needs to know about this
// flag. Must be false in any real build.
export const DEBUG_UNLOCK_EVERYTHING = false;

// Sighting maps need a Google Maps key in client/.env (see .env.example).
// Gradle writes the same value into the Android manifest at build time;
// without one the Maps SDK crashes any screen that opens a map, so the
// maps are hidden instead. Locations are still saved either way.
export const MAPS_ENABLED = Boolean(process.env.EXPO_PUBLIC_GOOGLE_MAPS_API_KEY);
if (!MAPS_ENABLED) {
  console.warn('EXPO_PUBLIC_GOOGLE_MAPS_API_KEY is not set, so sighting maps are hidden. See client/.env.example.');
}
