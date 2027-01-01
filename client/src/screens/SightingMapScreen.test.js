import React from 'react';
import renderer, { act } from 'react-test-renderer';
import { Text, TouchableOpacity } from 'react-native';
import { Provider } from 'react-redux';
import { configureStore } from '@reduxjs/toolkit';
import SightingMapScreen from './SightingMapScreen';
import LifeListScreen from './LifeListScreen';
import settingsReducer from '../store/settingsSlice';
import lifeListReducer, { hydrateLifeList } from '../store/lifeListSlice';

jest.mock('@expo/vector-icons', () => ({ MaterialCommunityIcons: 'MaterialCommunityIcons' }));
jest.mock('../config', () => ({ ...jest.requireActual('../config'), MAPS_ENABLED: true }));
// Each tile looks up its rarity over the network; the log's header is what's under test.
jest.mock('../components/SpeciesTile', () => () => null);
jest.mock('react-native-maps', () => {
  const React = require('react');
  const MapView = React.forwardRef((props, ref) => React.createElement('MapView', props));
  const Marker = (props) => React.createElement('Marker', props);
  return { __esModule: true, default: MapView, Marker, PROVIDER_GOOGLE: 'google' };
});

const sighting = (id, speciesId, location) => ({
  id,
  speciesId,
  photoUri: `file:///${id}.jpg`,
  capturedAt: '2026-10-12T07:41:03.000Z',
  ...(location ? { location: { accuracy: 12, source: 'device', ...location } } : {}),
});

const SIGHTINGS = [
  sighting('a', 'Robin', { latitude: 51.5568, longitude: -0.0312, place: 'Marsh Lane, London' }),
  sighting('b', 'Mallard', { latitude: 51.6, longitude: -0.2 }),
  sighting('c', 'Robin', { latitude: 51.7, longitude: -0.1 }),
  sighting('d', 'Barn_Owl'),
];

function render(element, sightings = SIGHTINGS) {
  const store = configureStore({ reducer: { settings: settingsReducer, lifeList: lifeListReducer } });
  store.dispatch(hydrateLifeList.fulfilled(sightings));
  let tree;
  act(() => {
    tree = renderer.create(<Provider store={store}>{element}</Provider>);
  });
  return tree.root;
}

const texts = (root) => root.findAllByType(Text).map((node) => [].concat(node.props.children).join(''));
const buttonWithText = (root, text) =>
  root.find((n) => n.type === TouchableOpacity && n.findAllByType(Text).some((t) => [].concat(t.props.children).join('') === text));

describe('SightingMapScreen', () => {
  it('maps one species on its own', () => {
    const root = render(<SightingMapScreen speciesId="Robin" onBack={() => {}} />);

    expect(root.findAll((n) => n.type === 'Marker')).toHaveLength(2);
    expect(texts(root)).toEqual(expect.arrayContaining(['Where you saw the Robin', 'Near Marsh Lane, London', 'View photo']));
  });

  it('maps every species from the sightings log and links each card to its species', () => {
    const onOpenSpecies = jest.fn();
    const root = render(<SightingMapScreen onBack={() => {}} onOpenSpecies={onOpenSpecies} />);

    expect(root.findAll((n) => n.type === 'Marker')).toHaveLength(3);
    expect(texts(root)).toEqual(expect.arrayContaining(['Map of your sightings', '3 places · 2 species', '1 of 3']));

    const speciesButton = buttonWithText(root, 'Species page');
    expect(speciesButton.props.accessibilityLabel).toBe('Open the Robin page');
    act(() => speciesButton.props.onPress());
    expect(onOpenSpecies).toHaveBeenCalledWith('Robin');
  });

  it('steps to the next sighting with the arrows', () => {
    const root = render(<SightingMapScreen onBack={() => {}} onOpenSpecies={() => {}} />);

    const next = root.find((n) => n.type === TouchableOpacity && n.props.accessibilityLabel === 'Next sighting');
    act(() => next.props.onPress());

    expect(texts(root)).toEqual(expect.arrayContaining(['2 of 3', 'Mallard']));
  });

  it('starts on the sighting it was opened for', () => {
    const root = render(<SightingMapScreen speciesId="Robin" initialSightingId="c" onBack={() => {}} />);

    expect(texts(root)).toContain('2 of 2');
    expect(root.find((n) => n.type === 'Marker' && n.props.identifier === 'c').props.pinColor).not.toBe(
      root.find((n) => n.type === 'Marker' && n.props.identifier === 'a').props.pinColor
    );
  });

  it('says so when nothing has a location yet', () => {
    const root = render(<SightingMapScreen onBack={() => {}} />, [sighting('d', 'Barn_Owl')]);

    expect(root.findAll((n) => n.type === 'MapView')).toHaveLength(0);
    expect(texts(root)).toContain('None of your sightings have a location yet.');
  });
});

describe('LifeListScreen map button', () => {
  const mapButton = (root) =>
    root.findAll((n) => n.type === TouchableOpacity && n.props.accessibilityLabel === 'Map of all your sightings');

  it('appears once a sighting has a location, and opens the map', () => {
    const onOpenMap = jest.fn();
    const root = render(<LifeListScreen onBack={() => {}} onOpenSpecies={() => {}} onOpenMap={onOpenMap} />);

    act(() => mapButton(root)[0].props.onPress());
    expect(onOpenMap).toHaveBeenCalledTimes(1);
  });

  it('is hidden while no sighting has a location', () => {
    const root = render(<LifeListScreen onBack={() => {}} onOpenSpecies={() => {}} onOpenMap={() => {}} />, [sighting('d', 'Barn_Owl')]);

    expect(mapButton(root)).toHaveLength(0);
  });
});
