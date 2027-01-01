import React from 'react';
import renderer, { act } from 'react-test-renderer';
import { Text } from 'react-native';
import { Provider } from 'react-redux';
import { configureStore } from '@reduxjs/toolkit';
import SpeciesFactsCard from './SpeciesFactsCard';
import settingsReducer from '../store/settingsSlice';
import rewardsReducer from '../store/rewardsSlice';
import { useGetSpeciesInfoQuery } from '../services/birdInfoApi';
import { BIRD_PROFILES } from '../domain/birdProfiles';

// The iNaturalist query is the only network dependency; mocking it lets
// each test pick online, loading or offline.
jest.mock('../services/birdInfoApi', () => ({ useGetSpeciesInfoQuery: jest.fn() }));
jest.mock('../hooks/useSpeciesRarity', () => jest.fn(() => null));
import useSpeciesRarity from '../hooks/useSpeciesRarity';
jest.mock('./MigrationMap', () => 'MigrationMap');
jest.mock('@expo/vector-icons', () => ({
  MaterialCommunityIcons: 'MaterialCommunityIcons',
  Feather: 'Feather',
}));

const store = configureStore({ reducer: { settings: settingsReducer, rewards: rewardsReducer } });

function render() {
  let component;
  act(() => {
    component = renderer.create(
      <Provider store={store}>
        <SpeciesFactsCard speciesId="European_Robin" speciesName="European Robin" />
      </Provider>
    );
  });
  return component;
}

function textOf(component) {
  return component.root
    .findAllByType(Text)
    .map((node) => (Array.isArray(node.props.children) ? node.props.children.join('') : node.props.children))
    .join(' | ');
}

describe('SpeciesFactsCard', () => {
  const refetch = jest.fn();

  it('credits a licensed online photo', () => {
    const info = { photoUrl: 'https://example.org/robin.jpg', photoCredit: { creator: 'Jane Doe', licence: 'CC BY' } };
    useGetSpeciesInfoQuery.mockReturnValue({ data: info, currentData: info, isLoading: false, isError: false, refetch });

    expect(textOf(render())).toContain('Photo: Jane Doe, CC BY');
  });

  it('shows the bundled photo and its credit offline', () => {
    useGetSpeciesInfoQuery.mockReturnValue({ data: undefined, isLoading: false, isError: true, refetch });

    expect(textOf(render())).toContain('Photo: Arjan Haverkamp, CC BY 4.0');
  });

  it('shows the bundled profile while offline, with a notice in place of the online details', () => {
    useGetSpeciesInfoQuery.mockReturnValue({ data: undefined, isLoading: false, isError: true, refetch });

    const text = textOf(render());

    expect(text).toContain(BIRD_PROFILES.European_Robin.fact);
    expect(text).toContain(BIRD_PROFILES.European_Robin.prey);
    expect(text).toContain("Couldn't load the family and status details");
    expect(text).not.toContain('Family');
  });

  it('shows the bundled profile while the online details load', () => {
    useGetSpeciesInfoQuery.mockReturnValue({ data: undefined, isLoading: true, isError: false, refetch });

    const text = textOf(render());

    expect(text).toContain(BIRD_PROFILES.European_Robin.fact);
    expect(text).toContain('Looking up species facts');
  });

  it('adds the online details once they arrive', () => {
    useGetSpeciesInfoQuery.mockReturnValue({
      data: { commonName: 'European Robin', scientificName: 'Erithacus rubecula', family: 'Muscicapidae', order: 'Passeriformes' },
      isLoading: false,
      isError: false,
      refetch,
    });

    const text = textOf(render());

    expect(text).toContain('Muscicapidae');
    expect(text).not.toContain("Couldn't load");
  });

  describe('rows', () => {
    afterEach(() => useSpeciesRarity.mockReturnValue(null));

    it('leads with UK rarity, and leaves the name to the screen', () => {
      useSpeciesRarity.mockReturnValue({ pips: 2, label: 'Common' });
      useGetSpeciesInfoQuery.mockReturnValue({
        data: { commonName: 'European Robin', family: 'Muscicapidae', order: 'Passeriformes' },
        isLoading: false,
        isError: false,
        refetch,
      });

      const text = textOf(render());

      expect(text).not.toContain('European Robin');
      expect(text).toContain('Muscicapidae');
      expect(text.indexOf('UK rarity')).toBeLessThan(text.indexOf('Did you know?'));
      expect(text).toContain('Common');
    });

    it('skips the rarity row until the rarity is known', () => {
      useGetSpeciesInfoQuery.mockReturnValue({ data: undefined, isLoading: true, isError: false, refetch });

      expect(textOf(render())).not.toContain('UK rarity');
    });
  });
});
