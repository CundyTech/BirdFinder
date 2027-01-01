import React from 'react';
import renderer, { act } from 'react-test-renderer';
import { Text, TouchableOpacity, Alert, DevSettings, Switch } from 'react-native';
import { Provider } from 'react-redux';
import { configureStore } from '@reduxjs/toolkit';
import AsyncStorage from '@react-native-async-storage/async-storage';
import SettingsScreen from './SettingsScreen';
import settingsReducer, { hydrateSettings, selectUnlimitedFilm } from '../store/settingsSlice';
import rewardsReducer, { hydrateRewards } from '../store/rewardsSlice';
import lifeListReducer, { hydrateLifeList } from '../store/lifeListSlice';
import * as locationService from '../services/locationService';
import * as lifeListStorage from '../services/lifeListStorage';
import useTrophyCategories from '../hooks/useTrophyCategories';

// useTrophyCategories does a network-backed rarity fetch and reads several
// redux slices — mocking it isolates the debug section's own logic from all
// of that (same reasoning as PerksModal.test.js, which this suite's debug
// tests were moved from).
jest.mock('../hooks/useTrophyCategories');
jest.mock('../services/locationService');
jest.mock('../services/lifeListStorage');

jest.mock('@expo/vector-icons', () => ({ MaterialCommunityIcons: 'MaterialCommunityIcons' }));

const MILESTONES = [
  { key: 'First Reroll', label: 'First Reroll', description: 'Save 10 sightings to earn a free reroll token.', reward: { type: 'reroll', amount: 1 } },
  { key: 'Frequent Flyer', label: 'Frequent Flyer', description: 'Save 25 sightings to unlock the Floral Frame.', reward: { type: 'frame', frameId: 'floral-frame' } },
  { key: 'Century Club', label: 'Century Club', description: 'Save 50 sightings to unlock the Polaroid Frame.', reward: { type: 'frame', frameId: 'polaroid-frame' } },
  { key: 'Locked In', label: 'Locked In', description: 'Reach a 7-day streak to earn a streak protection token.', reward: { type: 'streakProtection', amount: 1 } },
  { key: 'Dedicated Birder', label: 'Dedicated Birder', description: 'Reach a 30-day streak to unlock the Wood Frame.', reward: { type: 'frame', frameId: 'wood-frame' } },
  { key: 'Field Notes', label: 'Field Notes', description: 'Log a sighting on 30 different days to unlock the Calendar Frame.', reward: { type: 'frame', frameId: 'calendar-frame' } },
  { key: "Completionist's Notes", label: "Completionist's Notes", description: 'Complete every Rarity trophy to unlock deep-dive lore.', reward: { type: 'deepDiveLore' } },
  { key: 'Full Cabinet', label: 'Full Cabinet', description: 'Unlock every other trophy to earn the Baroque Frame.', reward: { type: 'frame', frameId: 'baroque-frame' } },
];

function makeStore({ theme = 'system', rewardsOverrides = {}, sightings = [] } = {}) {
  const store = configureStore({ reducer: { settings: settingsReducer, rewards: rewardsReducer, lifeList: lifeListReducer } });
  store.dispatch(hydrateLifeList.fulfilled(sightings));
  store.dispatch(hydrateSettings.fulfilled({ theme }));
  store.dispatch(
    hydrateRewards.fulfilled({
      rerollTokens: 0,
      streakProtectionTokens: 0,
      ownedFrameIds: [],
      equippedFrameId: null,
      deepDiveLoreUnlocked: false,
      claimedMilestoneKeys: [],
      ...rewardsOverrides,
    })
  );
  return store;
}

function renderScreen(store) {
  let tree;
  act(() => {
    tree = renderer.create(
      <Provider store={store}>
        <SettingsScreen onBack={() => {}} />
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

function switchNamed(root, label) {
  return root.find((node) => node.type === Switch && node.props.accessibilityLabel === label);
}

function pressRowNamed(root, title) {
  let node = findByText(root, title)[0].parent;
  while (node && node.type !== TouchableOpacity) node = node.parent;
  if (!node) throw new Error(`"${title}" isn't inside a pressable row`);
  act(() => {
    node.props.onPress();
  });
}

describe('SettingsScreen', () => {
  beforeEach(() => {
    useTrophyCategories.mockReturnValue([{ id: 'milestones', trophies: MILESTONES }]);
  });

  it('offers System, Light and Dark appearance options', () => {
    const root = renderScreen(makeStore());
    expect(findByText(root, 'System')).toHaveLength(1);
    expect(findByText(root, 'Light')).toHaveLength(1);
    expect(findByText(root, 'Dark')).toHaveLength(1);
  });

  it('picking a theme updates and persists the preference', async () => {
    const store = makeStore({ theme: 'system' });
    const root = renderScreen(store);

    await act(async () => {
      pressRowNamed(root, 'Dark');
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(store.getState().settings.theme).toBe('dark');
  });

  it('keeps wipe-data tools available but hides perk tools while perks are disabled', () => {
    const root = renderScreen(makeStore());
    expect(findByText(root, 'Unlock All Perks')).toHaveLength(0);
    expect(findByText(root, 'Wipe All Data')).toHaveLength(1);
  });

  it('hides the debug tools outside a __DEV__ build', () => {
    const originalDev = global.__DEV__;
    global.__DEV__ = false;
    try {
      const root = renderScreen(makeStore());
      expect(findByText(root, 'Unlock All Perks')).toHaveLength(0);
      expect(findByText(root, 'Wipe All Data')).toHaveLength(0);
    } finally {
      global.__DEV__ = originalDev;
    }
  });

  it('Unlimited Film switch persists and makes Film unlimited', async () => {
    await AsyncStorage.removeItem('settings.state.v1');
    const store = makeStore();
    const root = renderScreen(store);
    const toggle = switchNamed(root, 'Unlimited Film');
    expect(toggle.props.value).toBe(false);

    await act(async () => {
      toggle.props.onValueChange(true);
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(store.getState().settings.devUnlimitedFilm).toBe(true);
    expect(switchNamed(root, 'Unlimited Film').props.value).toBe(true);
    const stored = JSON.parse(await AsyncStorage.getItem('settings.state.v1'));
    expect(stored.devUnlimitedFilm).toBe(true);
  });

  it('Wipe All Data confirms before clearing storage and reloading', async () => {
    const alertSpy = jest.spyOn(Alert, 'alert');
    const reloadSpy = jest.spyOn(DevSettings, 'reload').mockImplementation(() => {});
    const clearSpy = jest.spyOn(AsyncStorage, 'clear').mockResolvedValue();

    const root = renderScreen(makeStore());

    act(() => {
      pressRowNamed(root, 'Wipe All Data');
    });

    expect(alertSpy).toHaveBeenCalledTimes(1);
    expect(clearSpy).not.toHaveBeenCalled();

    const buttons = alertSpy.mock.calls[0][2];
    const wipeButton = buttons.find((b) => b.text === 'Wipe');
    expect(wipeButton.style).toBe('destructive');

    await act(async () => {
      await wipeButton.onPress();
    });

    expect(clearSpy).toHaveBeenCalledTimes(1);
    expect(reloadSpy).toHaveBeenCalledTimes(1);

    alertSpy.mockRestore();
    reloadSpy.mockRestore();
    clearSpy.mockRestore();
  });
});

describe('SettingsScreen photo locations', () => {
  const flush = async () => {
    for (let i = 0; i < 5; i += 1) await Promise.resolve();
  };

  beforeEach(async () => {
    jest.clearAllMocks();
    await AsyncStorage.removeItem('settings.state.v1');
    useTrophyCategories.mockReturnValue([{ id: 'milestones', trophies: MILESTONES }]);
  });

  it('starts off, and turns on once Android grants access', async () => {
    locationService.getLocationPermission.mockResolvedValue({ status: 'undetermined', canAskAgain: true });
    locationService.requestLocationPermission.mockResolvedValue({ status: 'granted' });
    const store = makeStore();
    const root = renderScreen(store);
    expect(switchNamed(root, 'Save photo locations').props.value).toBe(false);

    await act(async () => {
      switchNamed(root, 'Save photo locations').props.onValueChange(true);
      await flush();
    });

    expect(locationService.requestLocationPermission).toHaveBeenCalledTimes(1);
    expect(store.getState().settings.saveLocations).toBe(true);
  });

  it('stays off when access is refused, and points to system settings once Android stops asking', async () => {
    const alertSpy = jest.spyOn(Alert, 'alert').mockImplementation(() => {});
    locationService.getLocationPermission.mockResolvedValue({ status: 'denied', canAskAgain: false });
    const store = makeStore();
    const root = renderScreen(store);

    await act(async () => {
      switchNamed(root, 'Save photo locations').props.onValueChange(true);
      await flush();
    });

    expect(locationService.requestLocationPermission).not.toHaveBeenCalled();
    expect(store.getState().settings.saveLocations).toBe(false);
    expect(alertSpy).toHaveBeenCalledWith('Location access is off', expect.any(String), expect.any(Array));
    alertSpy.mockRestore();
  });

  it('offers to remove saved locations only when there are some, after confirming', async () => {
    const alertSpy = jest.spyOn(Alert, 'alert');
    lifeListStorage.clearSightingLocations.mockResolvedValue([{ id: '1' }]);

    expect(findByText(renderScreen(makeStore()), 'Remove saved locations')).toHaveLength(0);

    const store = makeStore({ sightings: [{ id: '1', location: { latitude: 51.5, longitude: -0.1 } }] });
    const root = renderScreen(store);
    act(() => {
      pressRowNamed(root, 'Remove saved locations');
    });
    expect(lifeListStorage.clearSightingLocations).not.toHaveBeenCalled();

    const removeButton = alertSpy.mock.calls[0][2].find((b) => b.text === 'Remove');
    await act(async () => {
      removeButton.onPress();
      await flush();
    });

    expect(lifeListStorage.clearSightingLocations).toHaveBeenCalledTimes(1);
    expect(store.getState().lifeList.sightings).toEqual([{ id: '1' }]);
    alertSpy.mockRestore();
  });
});

describe('selectUnlimitedFilm', () => {
  const state = (unlockedForever, devUnlimitedFilm) => ({ premium: { unlockedForever }, settings: { devUnlimitedFilm } });

  it('is true with the one-time unlock or the dev toggle', () => {
    expect(selectUnlimitedFilm(state(false, false))).toBe(false);
    expect(selectUnlimitedFilm(state(true, false))).toBe(true);
    expect(selectUnlimitedFilm(state(false, true))).toBe(true);
  });

  it('ignores the dev toggle outside a __DEV__ build', () => {
    const originalDev = global.__DEV__;
    global.__DEV__ = false;
    try {
      expect(selectUnlimitedFilm(state(false, true))).toBe(false);
    } finally {
      global.__DEV__ = originalDev;
    }
  });
});
