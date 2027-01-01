import React from 'react';
import renderer, { act } from 'react-test-renderer';
import { Text, Pressable, TouchableOpacity } from 'react-native';
import { Provider } from 'react-redux';
import { configureStore } from '@reduxjs/toolkit';
import SpeciesGalleryScreen from './SpeciesGalleryScreen';
import settingsReducer from '../store/settingsSlice';
import lifeListReducer, { hydrateLifeList } from '../store/lifeListSlice';

jest.mock('@expo/vector-icons', () => ({ MaterialCommunityIcons: 'MaterialCommunityIcons' }));
// The facts card fetches from the network; this suite is about the photos and map.
jest.mock('../components/SpeciesFactsCard', () => () => null);
jest.mock('../services/birdInfoApi', () => ({
  useGetSpeciesInfoQuery: () => ({ data: { commonName: 'European Robin', scientificName: 'Erithacus rubecula' } }),
}));
jest.mock('../config', () => ({ ...jest.requireActual('../config'), MAPS_ENABLED: true }));
jest.mock('react-native-maps', () => {
  const React = require('react');
  const { View } = require('react-native');
  const MapView = React.forwardRef((props, ref) => React.createElement('MapView', props));
  const Marker = (props) => React.createElement('Marker', props);
  return { __esModule: true, default: MapView, Marker, PROVIDER_GOOGLE: 'google', View };
});

const located = (id, latitude, longitude) => ({
  id,
  speciesId: 'Robin',
  photoUri: `file:///${id}.jpg`,
  capturedAt: '2026-10-12T07:41:03.000Z',
  location: { latitude, longitude, accuracy: 12, source: 'device' },
});
const unlocated = (id) => ({ id, speciesId: 'Robin', photoUri: `file:///${id}.jpg`, capturedAt: '2026-08-01T10:00:00.000Z' });

function render(sightings, onOpenMap = jest.fn(), onOpenSighting = jest.fn()) {
  const store = configureStore({ reducer: { settings: settingsReducer, lifeList: lifeListReducer } });
  store.dispatch(hydrateLifeList.fulfilled(sightings));
  let tree;
  act(() => {
    tree = renderer.create(
      <Provider store={store}>
        <SpeciesGalleryScreen speciesId="Robin" onBack={() => {}} onOpenMap={onOpenMap} onOpenSighting={onOpenSighting} />
      </Provider>
    );
  });
  return tree.root;
}

const texts = (root) => root.findAllByType(Text).map((node) => [].concat(node.props.children).join(''));

describe('SpeciesGalleryScreen locations', () => {
  it('names the bird once, in the header, with its scientific name', () => {
    const root = render([]);

    expect(texts(root).filter((text) => text === 'European Robin')).toHaveLength(1);
    expect(texts(root)).toContain('Erithacus rubecula');
  });

  it('puts your sightings before the reference facts', () => {
    const order = texts(render([unlocated('a')]));

    expect(order.indexOf('Your sightings')).toBeGreaterThan(-1);
    expect(order.indexOf('Your sightings')).toBeLessThan(order.indexOf('About this bird'));
  });

  it('says when there are no photos yet', () => {
    expect(texts(render([]))).toContain("You haven't photographed this bird yet.");
  });

  it('shows no map when no photo has a location', () => {
    const root = render([unlocated('a'), unlocated('b')]);

    expect(root.findAll((n) => n.type === 'MapView')).toHaveLength(0);
    expect(texts(root)).toContain('2 photos');
  });

  it('maps the located photos and counts the places', () => {
    const root = render([located('a', 51.5568, -0.0312), located('b', 51.6, -0.2), unlocated('c')]);

    expect(root.findAll((n) => n.type === 'Marker')).toHaveLength(2);
    expect(texts(root)).toContain('3 photos · 2 places');
  });

  it('opens the full-screen map for this species', () => {
    const onOpenMap = jest.fn();
    const root = render([located('a', 51.5568, -0.0312)], onOpenMap);

    const mapButton = root.find((n) => n.type === Pressable && /^Map of where you saw/.test(n.props.accessibilityLabel || ''));
    act(() => mapButton.props.onPress());

    expect(onOpenMap).toHaveBeenCalledWith('Robin');
  });

  it('opens a photo on its own page', () => {
    const onOpenSighting = jest.fn();
    const root = render([unlocated('a'), unlocated('b')], jest.fn(), onOpenSighting);

    const tiles = root.findAll((n) => n.type === TouchableOpacity && n.props.accessibilityRole === 'imagebutton');
    act(() => tiles[1].props.onPress());

    expect(onOpenSighting).toHaveBeenCalledWith('b');
  });
});
