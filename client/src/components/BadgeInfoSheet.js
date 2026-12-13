import React from 'react';
import { View, Text, TouchableOpacity } from 'react-native';
import BottomSheet from './BottomSheet';
import { useSelector } from 'react-redux';
import { MaterialCommunityIcons } from '@expo/vector-icons';
import { useTranslation } from 'react-i18next';
import useAppStyles from '../hooks/useAppStyles';
import { DAILY_REFILL_AMOUNT, AD_REWARD_AMOUNT, AD_DAILY_CAP } from '../store/filmSlice';
import { selectUnlimitedFilm } from '../store/settingsSlice';
import { PERKS_ENABLED } from '../config';

// Opened from the header's Film and streak badges: the numbers there mean
// nothing until someone explains them, and this is the moment they ask.
// One short sheet for both, with the Perks screen one tap further.
export default function BadgeInfoSheet({ visible, onClose, onOpenPerks }) {
  const { t } = useTranslation();
  const styles = useAppStyles();
  const filmBalance = useSelector((state) => state.film.balance);
  const unlockedForever = useSelector(selectUnlimitedFilm);
  const currentStreak = useSelector((state) => state.streak.currentStreak);
  const protectionTokens = useSelector((state) => state.rewards.streakProtectionTokens);

  return (
    <BottomSheet visible={visible} onClose={onClose}>
      <Text style={styles.filmModalTitle} accessibilityRole="header">{t('components.badgeInfo.title')}</Text>

      <View style={styles.badgeInfoRow}>
        <View style={[styles.filmModalOptionIcon, styles.badgeInfoIconFilm]}>
          <MaterialCommunityIcons name="filmstrip" size={22} color={styles.PALETTE.accentText} />
        </View>
        <View style={styles.filmModalOptionText}>
          <Text style={styles.filmModalOptionTitle}>
            {unlockedForever
              ? t('components.badgeInfo.filmTitleUnlimited')
              : t('components.badgeInfo.filmTitle', { count: filmBalance })}
          </Text>
          <Text style={styles.badgeInfoBody}>
            {unlockedForever
              ? t('components.badgeInfo.filmBodyUnlimited')
              : t('components.badgeInfo.filmBody', {
                  daily: DAILY_REFILL_AMOUNT,
                  ad: AD_REWARD_AMOUNT,
                  adCap: AD_DAILY_CAP,
                })}
          </Text>
        </View>
      </View>

      {PERKS_ENABLED && <View style={styles.badgeInfoRow}>
        <View style={[styles.filmModalOptionIcon, styles.badgeInfoIconStreak]}>
          <MaterialCommunityIcons name="fire" size={22} color={styles.PALETTE.dangerText} />
        </View>
        <View style={styles.filmModalOptionText}>
          <Text style={styles.filmModalOptionTitle}>{t('components.badgeInfo.streakTitle', { count: currentStreak })}</Text>
          <Text style={styles.badgeInfoBody}>{t('components.badgeInfo.streakBody', { count: protectionTokens })}</Text>
        </View>
      </View>}

      {PERKS_ENABLED && <TouchableOpacity
        style={[styles.resultActionButtonSecondary, styles.badgeInfoPerksButton]}
        onPress={onOpenPerks}
        accessibilityRole="button"
      >
        <Text style={styles.resultActionTextSecondary}>{t('components.badgeInfo.seePerks')}</Text>
      </TouchableOpacity>}

      <TouchableOpacity style={styles.filmModalClose} onPress={onClose} accessibilityRole="button">
        <Text style={styles.filmModalCloseText}>{t('components.badgeInfo.close')}</Text>
      </TouchableOpacity>
    </BottomSheet>
  );
}
