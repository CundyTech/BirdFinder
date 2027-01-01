import React from 'react';
import renderer, { act } from 'react-test-renderer';
import { Text, Pressable, TouchableOpacity, Alert, Image } from 'react-native';
import { Provider } from 'react-redux';
import { configureStore } from '@reduxjs/toolkit';
import SightingPhotoScreen from './SightingPhotoScreen';
import settingsReducer from '../store/settingsSlice';
import lifeListReducer, { hydrateLifeList } from '../store/lifeListSlice';
import * as lifeListStorage from '../services/lifeListStorage';

jest.mock('@expo/vector-icons', () => ({ MaterialCommunityIcons: 'MaterialCommunityIcons' }));
jest.mock('../services/birdInfoApi', () => ({
  useGetSpeciesInfoQuery: () => ({ data: { commonName: 'European Robin' } }),
}));
jest.mock('../config', () => ({ ...jest.requireActual('../config'), MAPS_ENABLED: true }));
jest.mock('react-native-maps', () => {
  const React = require('react');
  const MapView = React.forwardRef((props, ref) => React.createElement('MapView', props));
  const Marker = (props) => React.createElement('Marker', props);
  return { __esModule: true, default: MapView, Marker, PROVIDER_GOOGLE: 'google' };
});

const robin = (id, extra = {}) => ({
  id,
  speciesId: 'Robin',
  photoUri: `file:///${id}.jpg`,
  capturedAt: '2026-10-12T07:41:03.000Z',
  ...extra,
});
const HACKNEY = { latitude: 51.5568, longitude: -0.0312, accuracy: 12, source: 'device', place: 'Hackney Marshes, London' };

function render(sightings, sightingId, props = {}) {
  const store = configureStore({ reducer: { settings: settingsReducer, lifeList: lifeListReducer } });
  store.dispatch(hydrateLifeList.fulfilled(sightings));
  let tree;
  act(() => {
    tree = renderer.create(
      <Provider store={store}>
        <SightingPhotoScreen sightingId={sightingId} onBack={jest.fn()} onOpenMap={jest.fn()} {...props} />
      </Provider>
    );
  });
  return { root: tree.root, store };
}

const texts = (root) => root.findAllByType(Text).map((node) => [].concat(node.props.children).join(''));

// jest-expo's native getSize mock predates RN 0.76's promise-based one.
beforeEach(() => jest.spyOn(Image, 'getSize').mockImplementation((uri, onSize) => onSize(400, 300)));
afterEach(() => jest.restoreAllMocks());

describe('SightingPhotoScreen', () => {
  it('shows when, where and how sure the ID was under the photo', () => {
    const { root } = render([robin('a', { confidence: 0.934, location: HACKNEY })], 'a');

    const shown = texts(root);
    expect(shown).toEqual(
      expect.arrayContaining(['European Robin', 'Sighting 1 of 1', 'First sighting', 'Near Hackney Marshes, London', 'Accurate to about 12 m', 'Strong match', '93% match'])
    );
    expect(shown.some((text) => /ago$/.test(text))).toBe(true);
  });

  it('numbers later sightings and flags a doubtful ID', () => {
    const { root } = render([robin('new', { capturedAt: '2026-11-01T10:00:00.000Z', confidence: 0.62 }), robin('old')], 'new');

    const shown = texts(root);
    expect(shown).toContain('Sighting 2 of 2');
    expect(shown).not.toContain('First sighting');
    expect(shown).toContain('Possible match');
    expect(shown).toContain('No location was saved with this photo.');
  });

  it('opens the full-screen map on this sighting', () => {
    const onOpenMap = jest.fn();
    const { root } = render([robin('a', { location: HACKNEY })], 'a', { onOpenMap });

    const mapButton = root.find((n) => n.type === Pressable && n.props.accessibilityLabel === 'Show this sighting on the full-screen map');
    act(() => mapButton.props.onPress());

    expect(onOpenMap).toHaveBeenCalledWith('Robin', 'a');
  });

  it('opens the photo full screen when tapped', () => {
    const { root } = render([robin('a')], 'a');

    const photo = root.find((n) => n.type === Pressable && n.props.accessibilityRole === 'imagebutton');
    act(() => photo.props.onPress());

    expect(root.find((n) => n.props.accessibilityLabel === 'Your photo of European Robin, full screen')).toBeTruthy();
  });

  it('asks before deleting, then goes back once', async () => {
    jest.spyOn(lifeListStorage, 'removeSighting').mockResolvedValue([]);
    const alert = jest.spyOn(Alert, 'alert').mockImplementation(() => {});
    const onBack = jest.fn();
    const { root } = render([robin('a')], 'a', { onBack });

    const deleteButton = root.find((n) => n.type === TouchableOpacity && n.props.accessibilityLabel === 'Delete this photo of European Robin');
    act(() => deleteButton.props.onPress());
    const destructive = alert.mock.calls[0][2].find((button) => button.style === 'destructive');
    await act(async () => destructive.onPress());

    expect(onBack).toHaveBeenCalledTimes(1);
  });
});
