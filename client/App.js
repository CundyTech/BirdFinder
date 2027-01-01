import React, { useEffect, useState } from 'react';
import { StatusBar, BackHandler, View } from 'react-native';
import { Provider, useDispatch, useSelector } from 'react-redux';
import './src/i18n';
import { store } from './src/store';
import { PERKS_ENABLED } from './src/config';
import { hydrateLifeList } from './src/store/lifeListSlice';
import { hydrateFilm, claimDailyRefill, claimTrophyRewards } from './src/store/filmSlice';
import { hydratePremium } from './src/store/premiumSlice';
import { hydrateStreak } from './src/store/streakSlice';
import { hydrateRewards, grantMilestoneRewards } from './src/store/rewardsSlice';
import { hydrateSettings } from './src/store/settingsSlice';
import useTrophyCategories from './src/hooks/useTrophyCategories';
import useAppStyles from './src/hooks/useAppStyles';
import useResolvedTheme from './src/hooks/useResolvedTheme';
import HomeScreen from './src/screens/HomeScreen';
import LifeListScreen from './src/screens/LifeListScreen';
import SpeciesGalleryScreen from './src/screens/SpeciesGalleryScreen';
import SightingMapScreen from './src/screens/SightingMapScreen';
import SightingPhotoScreen from './src/screens/SightingPhotoScreen';
import TrophyCabinetScreen from './src/screens/TrophyCabinetScreen';
import SettingsScreen from './src/screens/SettingsScreen';

// No routing library — a plain navigation stack of {name, ...params}
// covers this app's whole (still small) navigation surface. A stack
// (rather than one screen slot) is needed because the species gallery is
// now reachable from two different places (the life list and the trophy
// cabinet), so "back" has to return to whichever one you came from.
function RootNavigator() {
  const dispatch = useDispatch();
  const styles = useAppStyles();
  const resolvedTheme = useResolvedTheme();
  const [stack, setStack] = useState([{ name: 'home' }]);
  const screen = stack[stack.length - 1];
  const filmHydrated = useSelector((state) => state.film.hydrated);
  const rewardsHydrated = useSelector((state) => state.rewards.hydrated);
  const trophyCategories = useTrophyCategories(PERKS_ENABLED);

  useEffect(() => {
    dispatch(hydrateLifeList());
    dispatch(hydrateFilm());
    dispatch(hydratePremium());
    if (PERKS_ENABLED) {
      dispatch(hydrateStreak());
      dispatch(hydrateRewards());
    }
    dispatch(hydrateSettings());
  }, [dispatch]);

  // Daily free Film — safe to dispatch on every launch, the storage layer
  // no-ops if today's already been claimed.
  useEffect(() => {
    if (filmHydrated) dispatch(claimDailyRefill());
  }, [filmHydrated, dispatch]);

  // Trophy payouts — recomputed (and re-dispatched) whenever trophy state
  // changes; already-claimed trophies are filtered out in the storage
  // layer, so passing the full unlocked list every time is intentional,
  // not a bug. Milestones (category id 'milestones') are excluded here —
  // they grant a different, non-Film reward via a separate effect below.
  useEffect(() => {
    if (!PERKS_ENABLED || !filmHydrated) return;
    const unlockedKeys = trophyCategories
      .filter((category) => category.id !== 'milestones')
      .flatMap((category) =>
        (category.trophies || [])
          .filter((trophy) => trophy.unlocked)
          .map((trophy) => `${category.id}:${trophy.key}`)
      );
    if (unlockedKeys.length > 0) dispatch(claimTrophyRewards(unlockedKeys));
  }, [filmHydrated, trophyCategories, dispatch]);

  // Milestone payouts — same idempotent-by-diffing pattern as the Film
  // claim above, but each milestone carries its own reward spec (reroll
  // token, cosmetic frame, etc.) instead of a uniform Film amount.
  useEffect(() => {
    if (!PERKS_ENABLED || !rewardsHydrated) return;
    const milestonesCategory = trophyCategories.find((category) => category.id === 'milestones');
    const unlockedMilestones = (milestonesCategory?.trophies || [])
      .filter((trophy) => trophy.unlocked)
      .map((trophy) => ({ key: `milestones:${trophy.key}`, reward: trophy.reward }));
    if (unlockedMilestones.length > 0) dispatch(grantMilestoneRewards(unlockedMilestones));
  }, [rewardsHydrated, trophyCategories, dispatch]);

  const push = (next) => setStack((s) => [...s, next]);
  const pop = () => setStack((s) => (s.length > 1 ? s.slice(0, -1) : s));

  // Without this, Android's hardware/gesture back button exits the app from
  // any screen — there's no routing library here to intercept it. Only
  // handle it (and swallow the default exit) while there's somewhere to go
  // back to; on the home screen, fall through to the OS default so back
  // still exits normally.
  useEffect(() => {
    const onBackPress = () => {
      if (stack.length <= 1) return false;
      pop();
      return true;
    };
    const subscription = BackHandler.addEventListener('hardwareBackPress', onBackPress);
    return () => subscription.remove();
  }, [stack]);

  let activeScreen;
  if (screen.name === 'lifelist') {
    activeScreen = (
      <LifeListScreen
        onBack={pop}
        onOpenSpecies={(speciesId) => push({ name: 'species', speciesId })}
        onOpenMap={() => push({ name: 'sightingsMap' })}
      />
    );
  } else if (screen.name === 'trophies') {
    activeScreen = (
      <TrophyCabinetScreen
        onBack={pop}
        onOpenSpecies={(speciesId) => push({ name: 'species', speciesId })}
      />
    );
  } else if (screen.name === 'species') {
    activeScreen = (
      <SpeciesGalleryScreen
        speciesId={screen.speciesId}
        onBack={pop}
        onOpenMap={(speciesId) => push({ name: 'speciesMap', speciesId })}
        onOpenSighting={(sightingId) => push({ name: 'sighting', sightingId })}
      />
    );
  } else if (screen.name === 'sighting') {
    activeScreen = (
      <SightingPhotoScreen
        sightingId={screen.sightingId}
        onBack={pop}
        onOpenMap={(speciesId, sightingId) => push({ name: 'speciesMap', speciesId, sightingId })}
      />
    );
  } else if (screen.name === 'sightingsMap') {
    activeScreen = (
      <SightingMapScreen onBack={pop} onOpenSpecies={(speciesId) => push({ name: 'species', speciesId })} />
    );
  } else if (screen.name === 'speciesMap') {
    activeScreen = <SightingMapScreen speciesId={screen.speciesId} initialSightingId={screen.sightingId} onBack={pop} />;
  } else if (screen.name === 'settings') {
    activeScreen = <SettingsScreen onBack={pop} />;
  } else {
    activeScreen = (
      <HomeScreen
        onOpenLifeList={() => push({ name: 'lifelist' })}
        onOpenTrophies={() => push({ name: 'trophies' })}
        onOpenSettings={() => push({ name: 'settings' })}
      />
    );
  }

  return (
    <>
      {/* Rendered once here (not per-screen) — React Native's StatusBar
          reverts to the OS default the moment whichever component set it
          unmounts, so setting it per-screen made it flash back to a plain
          white/default bar on every navigation. An opaque backgroundColor
          matching the app's current theme (not 'transparent') is needed too —
          transparent just reveals the Android window's default light
          background behind the status bar icons. Icon color follows the
          resolved theme so they stay legible against that background in
          both light and dark mode. */}
      <StatusBar
        barStyle={resolvedTheme === 'light' ? 'dark-content' : 'light-content'}
        backgroundColor={styles.PALETTE.bg}
      />
      {/* Phone-first layouts: on a tablet or an unfolded foldable, every
          screen sits in a centred phone-width column instead of stretching
          its cards across the whole display. */}
      <View style={styles.appFrame}>
        <View style={styles.appColumn}>{activeScreen}</View>
      </View>
    </>
  );
}

export default function App() {
  return (
    <Provider store={store}>
      <RootNavigator />
    </Provider>
  );
}
