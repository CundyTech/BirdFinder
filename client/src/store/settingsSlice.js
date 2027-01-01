import { createAsyncThunk, createSlice } from '@reduxjs/toolkit';
import {
  loadSettingsState,
  setTheme as setThemeInStorage,
  setDevUnlimitedFilm as setDevUnlimitedFilmInStorage,
  setSaveLocations as setSaveLocationsInStorage,
  markLocationPromptSeen as markLocationPromptSeenInStorage,
} from '../services/settingsStorage';

export const hydrateSettings = createAsyncThunk('settings/hydrate', async () => {
  return loadSettingsState();
});

export const setTheme = createAsyncThunk('settings/setTheme', async (theme) => {
  return setThemeInStorage(theme);
});

export const setDevUnlimitedFilm = createAsyncThunk('settings/setDevUnlimitedFilm', async (enabled) => {
  return setDevUnlimitedFilmInStorage(enabled);
});

export const setSaveLocations = createAsyncThunk('settings/setSaveLocations', async (enabled) => {
  return setSaveLocationsInStorage(enabled);
});

export const markLocationPromptSeen = createAsyncThunk('settings/markLocationPromptSeen', async () => {
  return markLocationPromptSeenInStorage();
});

const settingsSlice = createSlice({
  name: 'settings',
  initialState: {
    theme: 'system',
    devUnlimitedFilm: false,
    saveLocations: false,
    locationPromptSeen: false,
    hydrated: false,
  },
  reducers: {},
  extraReducers: (builder) => {
    builder
      .addCase(hydrateSettings.fulfilled, (state, action) => {
        state.theme = action.payload.theme;
        state.devUnlimitedFilm = action.payload.devUnlimitedFilm === true;
        state.saveLocations = action.payload.saveLocations === true;
        state.locationPromptSeen = action.payload.locationPromptSeen === true;
        state.hydrated = true;
      })
      .addCase(setTheme.fulfilled, (state, action) => {
        state.theme = action.payload.theme;
      })
      .addCase(setDevUnlimitedFilm.fulfilled, (state, action) => {
        state.devUnlimitedFilm = action.payload.devUnlimitedFilm;
      })
      .addCase(setSaveLocations.fulfilled, (state, action) => {
        state.saveLocations = action.payload.saveLocations;
      })
      .addCase(markLocationPromptSeen.fulfilled, (state, action) => {
        state.locationPromptSeen = action.payload.locationPromptSeen;
      });
  },
});

// Whether identifications currently cost nothing: the one-time unlock, or
// the debug toggle in Settings. The toggle is ignored outside __DEV__ so a
// value left in storage from a dev build can never leak into a release.
export const selectUnlimitedFilm = (state) =>
  state.premium.unlockedForever || (__DEV__ && state.settings.devUnlimitedFilm === true);

export default settingsSlice.reducer;
