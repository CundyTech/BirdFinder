import React, { useEffect, useRef } from 'react';
import { Animated, Easing, Text, AccessibilityInfo } from 'react-native';
import { MaterialCommunityIcons } from '@expo/vector-icons';
import { useTranslation } from 'react-i18next';
import useAppStyles from '../hooks/useAppStyles';
import { SPECIES_COUNT } from '../domain/species';

const PRESS_DURATION_MS = 260;
const PRESS_FROM_SCALE = 1.18;
const REDUCED_FADE_MS = 150;
// Rarity pips at or above this count stamp in amber: a rare find is
// something earned (DESIGN.md's Amber Means Earned rule).
const RARE_PIPS = 4;

// The mark a species gets the first time it enters the Sightings Log: a
// field-journal stamp rather than a celebration. It presses in once, the
// way an ink stamp lands, and then sits still. Repeat sightings never show
// it.
export default function NewSpeciesStamp({ number, rarity }) {
  const { t } = useTranslation();
  const styles = useAppStyles();
  const scale = useRef(new Animated.Value(PRESS_FROM_SCALE)).current;
  const opacity = useRef(new Animated.Value(0)).current;
  const rare = (rarity?.pips ?? 0) >= RARE_PIPS;

  useEffect(() => {
    let cancelled = false;
    AccessibilityInfo.isReduceMotionEnabled().then((reduceMotion) => {
      if (cancelled) return;
      if (reduceMotion) {
        scale.setValue(1);
        Animated.timing(opacity, { toValue: 1, duration: REDUCED_FADE_MS, useNativeDriver: true }).start();
        return;
      }
      Animated.parallel([
        Animated.timing(scale, {
          toValue: 1,
          duration: PRESS_DURATION_MS,
          easing: Easing.out(Easing.cubic),
          useNativeDriver: true,
        }),
        Animated.timing(opacity, {
          toValue: 1,
          duration: PRESS_DURATION_MS / 2,
          useNativeDriver: true,
        }),
      ]).start();
    });
    return () => {
      cancelled = true;
    };
  }, [opacity, scale]);

  const text = rare
    ? t('components.resultCard.newSpeciesStampRare', { number, total: SPECIES_COUNT, rarity: rarity.label })
    : t('components.resultCard.newSpeciesStamp', { number, total: SPECIES_COUNT });

  return (
    <Animated.View
      style={[styles.newSpeciesStamp, rare && styles.newSpeciesStampRare, { opacity, transform: [{ scale }] }]}
      accessible
      accessibilityLabel={
        rare
          ? `${t('components.resultCard.newSpeciesStampA11y', { number, total: SPECIES_COUNT })}, ${rarity.label}`
          : t('components.resultCard.newSpeciesStampA11y', { number, total: SPECIES_COUNT })
      }
    >
      <MaterialCommunityIcons
        name="check-decagram"
        size={16}
        color={rare ? styles.PALETTE.accentText : styles.PALETTE.primaryText}
      />
      <Text style={[styles.newSpeciesStampText, rare && styles.newSpeciesStampTextRare]}>{text}</Text>
    </Animated.View>
  );
}
