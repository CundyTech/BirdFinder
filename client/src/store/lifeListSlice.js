import { createAsyncThunk, createSlice } from '@reduxjs/toolkit';
import {
  loadSightings,
  addSighting,
  removeSighting,
  pruneOrphanedPhotos,
  setSightingLocation,
  clearSightingLocations,
} from '../services/lifeListStorage';
import { lookUpPlaceName } from '../services/locationService';

export const hydrateLifeList = createAsyncThunk('lifeList/hydrate', async () => {
  const sightings = await loadSightings();
  // Housekeeping only: a failure here must never block loading the log.
  pruneOrphanedPhotos(sightings).catch((err) => {
    console.warn('Could not prune orphaned sighting photos:', err?.message || err);
  });
  return sightings;
});

export const recordSighting = createAsyncThunk(
  'lifeList/recordSighting',
  async ({ speciesId, confidence, sourceUri, capturedAt }) => {
    return addSighting({ speciesId, confidence, sourceUri, capturedAt });
  }
);

export const deleteSighting = createAsyncThunk('lifeList/deleteSighting', async (id) => {
  return removeSighting(id);
});

// Saves where a sighting was photographed, then looks up a place name for
// it. The pin is stored first so the map has it even when the lookup is
// slow or offline; the name follows in a second write if one is found.
export const attachSightingLocation = createAsyncThunk(
  'lifeList/attachSightingLocation',
  async ({ id, location }, { dispatch }) => {
    const updated = await setSightingLocation(id, location);
    if (!updated.some((s) => s.id === id) || location.place) return updated;
    const place = await lookUpPlaceName(location);
    if (!place) return updated;
    dispatch(sightingLocationSaved(updated));
    return setSightingLocation(id, { ...location, place });
  }
);

export const removeAllSightingLocations = createAsyncThunk('lifeList/removeAllSightingLocations', async () => {
  return clearSightingLocations();
});

const lifeListSlice = createSlice({
  name: 'lifeList',
  initialState: {
    sightings: [],
    hydrated: false,
  },
  reducers: {
    // The pin, shown while attachSightingLocation looks up its place name.
    sightingLocationSaved(state, action) {
      state.sightings = action.payload;
    },
  },
  extraReducers: (builder) => {
    builder
      .addCase(hydrateLifeList.fulfilled, (state, action) => {
        state.sightings = action.payload;
        state.hydrated = true;
      })
      .addCase(recordSighting.fulfilled, (state, action) => {
        state.sightings = action.payload;
      })
      .addCase(deleteSighting.fulfilled, (state, action) => {
        state.sightings = action.payload;
      })
      .addCase(attachSightingLocation.fulfilled, (state, action) => {
        state.sightings = action.payload;
      })
      .addCase(removeAllSightingLocations.fulfilled, (state, action) => {
        state.sightings = action.payload;
      });
  },
});

export const { sightingLocationSaved } = lifeListSlice.actions;

export default lifeListSlice.reducer;
