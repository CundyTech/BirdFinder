import React from 'react';
import { View, ActivityIndicator, Text } from 'react-native';
import { MaterialCommunityIcons } from '@expo/vector-icons';
import { useTranslation } from 'react-i18next';
import useAppStyles from '../hooks/useAppStyles';

// spendKind mirrors HomeScreen's spend decision (Film first, then a reroll
// token only once Film is at zero, nothing at all once unlocked forever).
// The camera opens without asking first, so this badge is where the cost
// is stated, rather than leaving it to the header's Film count quietly
// changing after the fact.
const COST_BY_KIND = {
  film: { icon: 'filmstrip', color: 'accentText', bg: 'rgba(245, 158, 11, 0.14)', textKey: 'components.loadingCard.usingFilm' },
  reroll: {
    icon: 'dice-multiple-outline',
    color: 'accentText',
    bg: 'rgba(245, 158, 11, 0.14)',
    textKey: 'components.loadingCard.usingReroll',
  },
};

export default function LoadingCard({ spendKind = 'film' }) {
  const { t } = useTranslation();
  const styles = useAppStyles();
  const cost = COST_BY_KIND[spendKind];

  return (
    <View style={styles.loadingCard}>
      <View style={styles.loadingOrb}>
        <ActivityIndicator size="large" color={styles.PALETTE.primary} />
      </View>

      <Text style={styles.loadingText}>{t('components.loadingCard.scanning')}</Text>
      <Text style={styles.loadingSubtext}>{t('components.loadingCard.matchingPatterns')}</Text>

      {cost && (
        <View style={[styles.loadingCostBadge, { backgroundColor: cost.bg }]}>
          <MaterialCommunityIcons name={cost.icon} size={14} color={styles.PALETTE[cost.color]} />
          <Text style={[styles.loadingCostBadgeText, { color: styles.PALETTE[cost.color] }]}>{t(cost.textKey)}</Text>
        </View>
      )}
    </View>
  );
}
