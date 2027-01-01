import React from 'react';
import { View, Text } from 'react-native';
import { useTranslation } from 'react-i18next';
import useAppStyles from '../hooks/useAppStyles';
import { RARITY_MAX_PIPS } from '../domain/rarity';

// Shared between the full species facts card and the compact life-list
// tile — `compact` swaps in smaller pips and drops the "UK rarity" label
// (tile space is a fraction of the card's).
// `showLabel={false}` drops the "UK rarity" label where a row label
// above already says it.
export default function RarityMeter({ rarity, compact, style, showLabel = true }) {
  const { t } = useTranslation();
  const styles = useAppStyles();
  if (!rarity) return null;

  return (
    <View style={[compact ? styles.tileRarityRow : styles.rarityRow, style]}>
      {!compact && showLabel && <Text style={styles.rarityLabel}>{t('components.rarityMeter.ukRarity')}</Text>}
      <View style={compact ? styles.tileRarityPipsRow : styles.rarityPipsRow}>
        {Array.from({ length: RARITY_MAX_PIPS }).map((_, i) => (
          <View
            key={i}
            style={[
              compact ? styles.tileRarityPip : styles.rarityPip,
              i < rarity.pips && (compact ? styles.tileRarityPipFilled : styles.rarityPipFilled),
            ]}
          />
        ))}
      </View>
      <Text style={compact ? styles.tileRarityLabel : styles.rarityTierText} numberOfLines={1}>
        {rarity.label}
      </Text>
    </View>
  );
}
