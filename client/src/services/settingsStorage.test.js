import AsyncStorage from '@react-native-async-storage/async-storage';
import { loadSettingsState, setTheme, setDevUnlimitedFilm } from './settingsStorage';

describe('settingsStorage', () => {
  beforeEach(async () => {
    await AsyncStorage.clear();
  });

  it('defaults when nothing is stored', async () => {
    expect(await loadSettingsState()).toEqual({ theme: 'system', devUnlimitedFilm: false });
  });

  it('reads settings saved before the dev toggle existed', async () => {
    await AsyncStorage.setItem('settings.state.v1', JSON.stringify({ theme: 'dark' }));
    expect(await loadSettingsState()).toEqual({ theme: 'dark', devUnlimitedFilm: false });
  });

  it('falls back to defaults on corrupt data', async () => {
    await AsyncStorage.setItem('settings.state.v1', '{nope');
    expect(await loadSettingsState()).toEqual({ theme: 'system', devUnlimitedFilm: false });
  });

  it('changing one setting keeps the other', async () => {
    await setTheme('light');
    expect(await setDevUnlimitedFilm(true)).toEqual({ theme: 'light', devUnlimitedFilm: true });
    expect(await setTheme('dark')).toEqual({ theme: 'dark', devUnlimitedFilm: true });
    expect(await loadSettingsState()).toEqual({ theme: 'dark', devUnlimitedFilm: true });
  });

  it('rejects an unknown theme', async () => {
    expect((await setTheme('neon')).theme).toBe('system');
  });
});
