import React from 'react';
import { Modal, View, Text, TouchableOpacity } from 'react-native';
import { useSelector } from 'react-redux';
import { MaterialCommunityIcons } from '@expo/vector-icons';
import { useTranslation } from 'react-i18next';
import useAppStyles from '../hooks/useAppStyles';
import { DAILY_REFILL_AMOUNT, TROPHY_REWARD_AMOUNT, AD_REWARD_AMOUNT } from '../store/filmSlice';

// Opened from the header's Film and streak badges: the numbers there mean
// nothing until someone explains them, and this is the moment they ask.
// One short sheet for both, with the Perks screen one tap further.
export default function BadgeInfoSheet({ visible, onClose, onOpenPerks }) {
  const { t } = useTranslation();
  const styles = useAppStyles();
  const filmBalance = useSelector((state) => state.film.balance);
  const unlockedForever = useSelector((state) => state.premium.unlockedForever);
  const currentStreak = useSelector((state) => state.streak.currentStreak);
  const protectionTokens = useSelector((state) => state.rewards.streakProtectionTokens);

  return (
    <Modal visible={visible} transparent animationType="fade" onRequestClose={onClose}>
      <View style={styles.filmModalBackdrop}>
        <View style={styles.filmModalCard}>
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
                      trophy: TROPHY_REWARD_AMOUNT,
                      ad: AD_REWARD_AMOUNT,
                    })}
              </Text>
            </View>
          </View>

          <View style={styles.badgeInfoRow}>
            <View style={[styles.filmModalOptionIcon, styles.badgeInfoIconStreak]}>
              <MaterialCommunityIcons name="fire" size={22} color={styles.PALETTE.dangerText} />
            </View>
            <View style={styles.filmModalOptionText}>
              <Text style={styles.filmModalOptionTitle}>{t('components.badgeInfo.streakTitle', { count: currentStreak })}</Text>
              <Text style={styles.badgeInfoBody}>{t('components.badgeInfo.streakBody', { count: protectionTokens })}</Text>
            </View>
          </View>

          <TouchableOpacity
            style={[styles.resultActionButtonSecondary, styles.badgeInfoPerksButton]}
            onPress={onOpenPerks}
            accessibilityRole="button"
          >
            <Text style={styles.resultActionTextSecondary}>{t('components.badgeInfo.seePerks')}</Text>
          </TouchableOpacity>

          <TouchableOpacity style={styles.filmModalClose} onPress={onClose} accessibilityRole="button">
            <Text style={styles.filmModalCloseText}>{t('components.badgeInfo.close')}</Text>
          </TouchableOpacity>
        </View>
      </View>
    </Modal>
  );
}
