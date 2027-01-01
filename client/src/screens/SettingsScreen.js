import React from 'react';
import { SafeAreaView, ScrollView, View, Text, TouchableOpacity, Alert, DevSettings, Switch } from 'react-native';
import { MaterialCommunityIcons } from '@expo/vector-icons';
import { useDispatch, useSelector } from 'react-redux';
import { useTranslation } from 'react-i18next';
import AsyncStorage from '@react-native-async-storage/async-storage';
import useAppStyles from '../hooks/useAppStyles';
import { setTheme, setDevUnlimitedFilm, setSaveLocations } from '../store/settingsSlice';
import { removeAllSightingLocations } from '../store/lifeListSlice';
import { hasLocation } from '../domain/sightingLocation';
import useEnableLocations from '../hooks/useEnableLocations';
import { grantMilestoneRewards } from '../store/rewardsSlice';
import useTrophyCategories from '../hooks/useTrophyCategories';
import { PERKS_ENABLED } from '../config';
import IdentificationStatsCard from '../components/IdentificationStatsCard';

const THEME_OPTIONS = [
  { value: 'system', icon: 'cellphone', labelKey: 'settings.appearance.system', subKey: 'settings.appearance.systemSub' },
  { value: 'light', icon: 'white-balance-sunny', labelKey: 'settings.appearance.light' },
  { value: 'dark', icon: 'weather-night', labelKey: 'settings.appearance.dark' },
];

export default function SettingsScreen({ onBack }) {
  const { t } = useTranslation();
  const styles = useAppStyles();
  const dispatch = useDispatch();
  const theme = useSelector((state) => state.settings.theme);
  const devUnlimitedFilm = useSelector((state) => state.settings.devUnlimitedFilm);
  const saveLocations = useSelector((state) => state.settings.saveLocations);
  const hasSavedLocations = useSelector((state) => (state.lifeList?.sightings || []).some(hasLocation));
  const categories = useTrophyCategories(PERKS_ENABLED);
  const enableLocations = useEnableLocations();

  // Turning on goes through Android's permission; turning off only stops
  // new locations being saved.
  const handleSaveLocationsChange = (enabled) => {
    if (enabled) enableLocations();
    else dispatch(setSaveLocations(false));
  };

  const handleRemoveLocations = () => {
    Alert.alert(t('settings.privacy.removeConfirmTitle'), t('settings.privacy.removeConfirmMessage'), [
      { text: t('common.cancel'), style: 'cancel' },
      { text: t('settings.privacy.remove'), style: 'destructive', onPress: () => dispatch(removeAllSightingLocations()) },
    ]);
  };

  // Dev-only shortcut for testing the reward flow without actually grinding
  // for it. milestones already carries every milestone's static {key,
  // label, reward} regardless of live progress, so no separate lookup is
  // needed to grant them all.
  const handleUnlockAllPerks = () => {
    const milestones = categories.find((c) => c.id === 'milestones')?.trophies || [];
    const allMilestones = milestones.map((milestone) => ({ key: `milestones:${milestone.key}`, reward: milestone.reward }));
    dispatch(grantMilestoneRewards(allMilestones));
  };

  const handleWipeAllData = () => {
    Alert.alert(
      t('settings.debug.wipeConfirmTitle'),
      t('settings.debug.wipeConfirmMessage'),
      [
        { text: t('common.cancel'), style: 'cancel' },
        {
          text: t('settings.debug.wipe'),
          style: 'destructive',
          onPress: async () => {
            await AsyncStorage.clear();
            DevSettings.reload();
          },
        },
      ]
    );
  };

  return (
    <SafeAreaView style={styles.container}>
      <View style={styles.subHeader}>
        <TouchableOpacity
          style={styles.subHeaderBackButton}
          hitSlop={6}
          onPress={onBack}
          accessibilityRole="button"
          accessibilityLabel={t('common.back')}
        >
          <MaterialCommunityIcons name="chevron-left" size={22} color={styles.PALETTE.textOnDark} />
        </TouchableOpacity>
        <View style={styles.subHeaderTitleWrap}>
          <Text style={styles.subHeaderTitle}>{t('settings.title')}</Text>
        </View>
      </View>

      <ScrollView
        contentContainerStyle={styles.scrollContainer}
        showsVerticalScrollIndicator={false}
        style={styles.mainContent}
      >
        <View style={styles.settingsSection}>
          <Text style={styles.sectionLabel}>{t('settings.appearance.sectionLabel')}</Text>
          {THEME_OPTIONS.map((option) => {
            const selected = theme === option.value;
            return (
              <TouchableOpacity
                key={option.value}
                style={[styles.settingsRow, selected && styles.settingsRowSelected]}
                onPress={() => dispatch(setTheme(option.value))}
                activeOpacity={0.85}
                accessibilityRole="radio"
                accessibilityState={{ selected }}
              >
                <View style={styles.filmModalOptionIcon}>
                  <MaterialCommunityIcons name={option.icon} size={20} color={selected ? styles.PALETTE.primaryText : styles.PALETTE.mutedText} />
                </View>
                <View style={styles.settingsRowTextWrap}>
                  <Text style={styles.settingsRowTitle}>{t(option.labelKey)}</Text>
                  {option.subKey && <Text style={styles.settingsRowSub}>{t(option.subKey)}</Text>}
                </View>
                {selected && <MaterialCommunityIcons name="check-circle-outline" size={20} color={styles.PALETTE.primaryText} />}
              </TouchableOpacity>
            );
          })}
        </View>

        <View style={styles.settingsSection}>
          <Text style={styles.sectionLabel}>{t('settings.privacy.sectionLabel')}</Text>
          <View style={styles.settingsRow}>
            <View style={styles.settingsRowTextWrap}>
              <Text style={styles.settingsRowTitle}>{t('settings.privacy.saveLocationsTitle')}</Text>
              <Text style={styles.settingsRowSub}>{t('settings.privacy.saveLocationsSub')}</Text>
            </View>
            <Switch
              value={saveLocations}
              onValueChange={handleSaveLocationsChange}
              trackColor={{ true: styles.PALETTE.primary }}
              accessibilityLabel={t('settings.privacy.saveLocationsTitle')}
            />
          </View>
          {hasSavedLocations && (
            <TouchableOpacity
              style={styles.filmModalOption}
              onPress={handleRemoveLocations}
              activeOpacity={0.85}
              accessibilityRole="button"
            >
              <View style={[styles.filmModalOptionIcon, { backgroundColor: styles.PALETTE.dangerTint }]}>
                <MaterialCommunityIcons name="map-marker-remove-outline" size={20} color={styles.PALETTE.dangerText} />
              </View>
              <View style={styles.filmModalOptionText}>
                <Text style={styles.filmModalOptionTitle}>{t('settings.privacy.removeLocationsTitle')}</Text>
                <Text style={styles.filmModalOptionSub}>{t('settings.privacy.removeLocationsSub')}</Text>
              </View>
            </TouchableOpacity>
          )}
        </View>

        {__DEV__ && (
          <View style={styles.settingsSection}>
            <Text style={styles.sectionLabel}>{t('settings.debug.sectionLabel')}</Text>
            <IdentificationStatsCard />
            <View style={styles.filmModalOption}>
              <View style={[styles.filmModalOptionIcon, { backgroundColor: styles.PALETTE.accentTint }]}>
                <MaterialCommunityIcons name="infinity" size={20} color={styles.PALETTE.accentText} />
              </View>
              <View style={styles.filmModalOptionText}>
                <Text style={styles.filmModalOptionTitle}>{t('settings.debug.unlimitedFilmTitle')}</Text>
                <Text style={styles.filmModalOptionSub}>{t('settings.debug.unlimitedFilmSub')}</Text>
              </View>
              <Switch
                value={devUnlimitedFilm}
                onValueChange={(enabled) => dispatch(setDevUnlimitedFilm(enabled))}
                trackColor={{ true: styles.PALETTE.primary }}
                accessibilityLabel={t('settings.debug.unlimitedFilmTitle')}
              />
            </View>
            {PERKS_ENABLED && <TouchableOpacity style={styles.filmModalOption} onPress={handleUnlockAllPerks} activeOpacity={0.85} accessibilityRole="button">
              <View style={[styles.filmModalOptionIcon, { backgroundColor: styles.PALETTE.accentTint }]}>
                <MaterialCommunityIcons name="star-outline" size={20} color={styles.PALETTE.accentText} />
              </View>
              <View style={styles.filmModalOptionText}>
                <Text style={styles.filmModalOptionTitle}>{t('settings.debug.unlockAllPerksTitle')}</Text>
                <Text style={styles.filmModalOptionSub}>{t('settings.debug.unlockAllPerksSub')}</Text>
              </View>
            </TouchableOpacity>}
            <TouchableOpacity style={styles.filmModalOption} onPress={handleWipeAllData} activeOpacity={0.85} accessibilityRole="button">
              <View style={[styles.filmModalOptionIcon, { backgroundColor: styles.PALETTE.dangerTint }]}>
                <MaterialCommunityIcons name="trash-can-outline" size={20} color={styles.PALETTE.dangerText} />
              </View>
              <View style={styles.filmModalOptionText}>
                <Text style={styles.filmModalOptionTitle}>{t('settings.debug.wipeAllDataTitle')}</Text>
                <Text style={styles.filmModalOptionSub}>{t('settings.debug.wipeAllDataSub')}</Text>
              </View>
            </TouchableOpacity>
          </View>
        )}
      </ScrollView>
    </SafeAreaView>
  );
}
