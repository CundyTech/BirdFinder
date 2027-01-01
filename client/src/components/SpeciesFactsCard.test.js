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

function render(variant) {
  let component;
  act(() => {
    component = renderer.create(
      <Provider store={store}>
        <SpeciesFactsCard speciesId="European_Robin" speciesName="European Robin" variant={variant} />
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

  it('shows the name and bundled profile while offline, with a notice in place of the online details', () => {
    useGetSpeciesInfoQuery.mockReturnValue({ data: undefined, isLoading: false, isError: true, refetch });

    const text = textOf(render());

    expect(text).toContain('European Robin');
    expect(text).toContain(BIRD_PROFILES.European_Robin.fact);
    expect(text).toContain(BIRD_PROFILES.European_Robin.prey);
    expect(text).toContain("Couldn't load the photo and family details");
    expect(text).not.toContain('Family');
  });

  it('shows the name and bundled profile while the online details load', () => {
    useGetSpeciesInfoQuery.mockReturnValue({ data: undefined, isLoading: true, isError: false, refetch });

    const text = textOf(render());

    expect(text).toContain('European Robin');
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

    expect(text).toContain('Erithacus rubecula');
    expect(text).toContain('Muscicapidae');
    expect(text).not.toContain("Couldn't load");
  });

  describe("the species page's sections layout", () => {
    afterEach(() => useSpeciesRarity.mockReturnValue(null));

    it('leads with UK rarity and leaves the name to the page header', () => {
      useSpeciesRarity.mockReturnValue({ pips: 2, label: 'Common' });
      useGetSpeciesInfoQuery.mockReturnValue({
        data: { commonName: 'European Robin', family: 'Muscicapidae', order: 'Passeriformes' },
        isLoading: false,
        isError: false,
        refetch,
      });

      const text = textOf(render('sections'));

      expect(text).not.toContain('European Robin');
      expect(text).toContain('Muscicapidae');
      expect(text.indexOf('UK rarity')).toBeLessThan(text.indexOf('Did you know?'));
      expect(text).toContain('Common');
    });

    it('skips the rarity row until the rarity is known', () => {
      useGetSpeciesInfoQuery.mockReturnValue({ data: undefined, isLoading: true, isError: false, refetch });

      expect(textOf(render('sections'))).not.toContain('UK rarity');
    });
  });
});
