import AsyncStorage from '@react-native-async-storage/async-storage';
import { loadSettingsState, setTheme, setDevUnlimitedFilm, setSaveLocations, markLocationPromptSeen } from './settingsStorage';

const LOCATION_DEFAULTS = { saveLocations: false, locationPromptSeen: false };

describe('settingsStorage', () => {
  beforeEach(async () => {
    await AsyncStorage.clear();
  });

  it('defaults when nothing is stored', async () => {
    expect(await loadSettingsState()).toEqual({ theme: 'system', devUnlimitedFilm: false, ...LOCATION_DEFAULTS });
  });

  it('reads settings saved before the dev toggle existed', async () => {
    await AsyncStorage.setItem('settings.state.v1', JSON.stringify({ theme: 'dark' }));
    expect(await loadSettingsState()).toEqual({ theme: 'dark', devUnlimitedFilm: false, ...LOCATION_DEFAULTS });
  });

  it('falls back to defaults on corrupt data', async () => {
    await AsyncStorage.setItem('settings.state.v1', '{nope');
    expect(await loadSettingsState()).toEqual({ theme: 'system', devUnlimitedFilm: false, ...LOCATION_DEFAULTS });
  });

  it('changing one setting keeps the other', async () => {
    await setTheme('light');
    expect(await setDevUnlimitedFilm(true)).toEqual({ theme: 'light', devUnlimitedFilm: true, ...LOCATION_DEFAULTS });
    expect(await setTheme('dark')).toEqual({ theme: 'dark', devUnlimitedFilm: true, ...LOCATION_DEFAULTS });
    expect(await loadSettingsState()).toEqual({ theme: 'dark', devUnlimitedFilm: true, ...LOCATION_DEFAULTS });
  });

  it('rejects an unknown theme', async () => {
    expect((await setTheme('neon')).theme).toBe('system');
  });

  it('keeps location saving off until it is turned on', async () => {
    expect((await loadSettingsState()).saveLocations).toBe(false);
    expect((await setSaveLocations(true)).saveLocations).toBe(true);
    expect((await setTheme('dark')).saveLocations).toBe(true);
    expect((await setSaveLocations(false)).saveLocations).toBe(false);
  });

  it('remembers that the location prompt was shown', async () => {
    await markLocationPromptSeen();
    expect(await loadSettingsState()).toMatchObject({ locationPromptSeen: true, saveLocations: false });
  });
});
