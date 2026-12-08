import React from 'react';
import renderer, { act } from 'react-test-renderer';
import { Text, TouchableOpacity, View } from 'react-native';
import { Provider } from 'react-redux';
import { configureStore } from '@reduxjs/toolkit';
import OutOfFilmModal from './OutOfFilmModal';
import settingsReducer from '../store/settingsSlice';
import { useFilmRewardedAd } from '../hooks/useFilmRewardedAd';
import { usePurchases } from '../hooks/usePurchases';

jest.mock('@expo/vector-icons', () => ({ MaterialCommunityIcons: 'MaterialCommunityIcons' }));
jest.mock('./BottomSheet', () => ({ children }) => children);
jest.mock('../hooks/useFilmRewardedAd', () => ({ useFilmRewardedAd: jest.fn() }));
jest.mock('../hooks/usePurchases', () => ({ usePurchases: jest.fn() }));

const store = configureStore({ reducer: { settings: settingsReducer } });

function renderModal(props = {}) {
  let tree;
  act(() => {
    tree = renderer.create(
      <Provider store={store}>
        <OutOfFilmModal visible onClose={() => {}} {...props} />
      </Provider>
    );
  });
  return tree.root;
}

function textOf(node) {
  return Array.isArray(node.props.children) ? node.props.children.join('') : node.props.children;
}

function findByText(root, text) {
  return root.findAll((node) => node.type === Text && textOf(node) === text);
}

function findRowNamed(root, title) {
  let node = findByText(root, title)[0].parent;
  while (node && node.type !== TouchableOpacity) node = node.parent;
  return node;
}

describe('OutOfFilmModal', () => {
  beforeEach(() => {
    useFilmRewardedAd.mockReturnValue({ isLoaded: true, showAd: jest.fn() });
    usePurchases.mockClear();
  });

  it('keeps the rewarded ad and hides perk offers while perks are disabled', () => {
    const root = renderModal({ rerollTokens: 2 });

    expect(findByText(root, 'Watch an ad')).toHaveLength(1);
    expect(findByText(root, 'Use a reroll token')).toHaveLength(0);
    expect(findByText(root, 'Unlock unlimited Film')).toHaveLength(0);
    expect(usePurchases).not.toHaveBeenCalled();
  });

  it('explains when the daily ad reward cap is reached', () => {
    const root = renderModal({ canWatchAd: false });

    expect(findByText(root, "You've watched today's 5 ad rewards. Come back tomorrow.")).toHaveLength(1);
    expect(findByText(root, 'Watch an ad')).toHaveLength(0);
  });

  it('shows the rewarded ad when the user selects it', () => {
    const showAd = jest.fn();
    useFilmRewardedAd.mockReturnValue({ isLoaded: true, showAd });
    const root = renderModal();

    act(() => findRowNamed(root, 'Watch an ad').props.onPress());

    expect(showAd).toHaveBeenCalledTimes(1);
  });

  it('lets the user retry when the ad fails to load', () => {
    const retryLoad = jest.fn();
    useFilmRewardedAd.mockReturnValue({
      isLoaded: false,
      showAd: jest.fn(),
      retryLoad,
      error: new Error('ad load failed'),
    });
    const root = renderModal();

    expect(findByText(root, 'Ad unavailable. Tap to try again.')).toHaveLength(1);
    expect(findRowNamed(root, 'Watch an ad').props.disabled).toBe(false);

    act(() => findRowNamed(root, 'Watch an ad').props.onPress());

    expect(retryLoad).toHaveBeenCalledTimes(1);
  });
});