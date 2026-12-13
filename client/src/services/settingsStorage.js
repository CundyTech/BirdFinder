import AsyncStorage from '@react-native-async-storage/async-storage';

const STORAGE_KEY = 'settings.state.v1';
const VALID_THEMES = ['system', 'light', 'dark'];
const DEFAULT_STATE = { theme: 'system', devUnlimitedFilm: false };

function normalize(parsed) {
  return {
    theme: VALID_THEMES.includes(parsed?.theme) ? parsed.theme : DEFAULT_STATE.theme,
    devUnlimitedFilm: parsed?.devUnlimitedFilm === true,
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
