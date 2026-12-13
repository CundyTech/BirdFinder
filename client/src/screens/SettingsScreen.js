import React from 'react';
import { SafeAreaView, ScrollView, View, Text, TouchableOpacity, Alert, DevSettings, Switch } from 'react-native';
import { MaterialCommunityIcons } from '@expo/vector-icons';
import { useDispatch, useSelector } from 'react-redux';
import { useTranslation } from 'react-i18next';
import AsyncStorage from '@react-native-async-storage/async-storage';
import useAppStyles from '../hooks/useAppStyles';
import { setTheme, setDevUnlimitedFilm } from '../store/settingsSlice';
import { grantMilestoneRewards } from '../store/rewardsSlice';
import useTrophyCategories from '../hooks/useTrophyCategories';
import { PERKS_ENABLED } from '../config';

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
  const categories = useTrophyCategories(PERKS_ENABLED);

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

        {__DEV__ && (
          <View style={styles.settingsSection}>
            <Text style={styles.sectionLabel}>{t('settings.debug.sectionLabel')}</Text>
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
