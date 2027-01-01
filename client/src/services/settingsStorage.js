import AsyncStorage from '@react-native-async-storage/async-storage';

const STORAGE_KEY = 'settings.state.v1';
const VALID_THEMES = ['system', 'light', 'dark'];
// saveLocations starts off: locations are only saved once the person has
// agreed (the prompt after their first sighting, or Settings) and Android
// has granted access. locationPromptSeen stops that prompt coming back.
const DEFAULT_STATE = { theme: 'system', devUnlimitedFilm: false, saveLocations: false, locationPromptSeen: false };

function normalize(parsed) {
  return {
    theme: VALID_THEMES.includes(parsed?.theme) ? parsed.theme : DEFAULT_STATE.theme,
    devUnlimitedFilm: parsed?.devUnlimitedFilm === true,
    saveLocations: parsed?.saveLocations === true,
    locationPromptSeen: parsed?.locationPromptSeen === true,
  };
}

export async function loadSettingsState() {
  const raw = await AsyncStorage.getItem(STORAGE_KEY);
  if (!raw) return { ...DEFAULT_STATE };
  try {
    return normalize(JSON.parse(raw));
  } catch {
    return { ...DEFAULT_STATE };
  }
}

// Read-modify-write so changing one setting never resets the others.
async function updateSettings(patch) {
  const state = normalize({ ...(await loadSettingsState()), ...patch });
  await AsyncStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  return state;
}

export async function setTheme(theme) {
  return updateSettings({ theme });
}

export async function setDevUnlimitedFilm(enabled) {
  return updateSettings({ devUnlimitedFilm: enabled === true });
}

export async function setSaveLocations(enabled) {
  return updateSettings({ saveLocations: enabled === true });
}

export async function markLocationPromptSeen() {
  return updateSettings({ locationPromptSeen: true });
}
