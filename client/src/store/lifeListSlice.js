import { createAsyncThunk, createSlice } from '@reduxjs/toolkit';
import { loadSightings, addSighting, removeSighting, pruneOrphanedPhotos } from '../services/lifeListStorage';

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

const lifeListSlice = createSlice({
  name: 'lifeList',
  initialState: {
    sightings: [],
    hydrated: false,
  },
  reducers: {},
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
      });
  },
});

export default lifeListSlice.reducer;
