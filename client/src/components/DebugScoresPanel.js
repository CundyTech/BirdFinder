import React from 'react';
import { View, Text } from 'react-native';
import { useTranslation } from 'react-i18next';
import useAppStyles from '../hooks/useAppStyles';
import { getTopPredictions, toDisplayPercent, resultBand } from '../domain/prediction';
import { formatSpeciesName } from '../domain/species';
import { LOW_CONFIDENCE_THRESHOLD, UNRECOGNIZED_THRESHOLD } from '../config';

const SHOWN = 5;
const VERDICT_STYLE = { match: null, compare: 'debugScoresVerdictCompare', unrecognized: 'debugScoresVerdictLow' };

// Debug builds only (HomeScreen renders it behind __DEV__): the model's
// raw scores for the photo just identified, and which band they put it in.
export default function DebugScoresPanel({ result }) {
  const { t } = useTranslation();
  const styles = useAppStyles();
  const top = getTopPredictions(result).slice(0, SHOWN);
  if (top.length === 0) return null;
  const band = resultBand(result);

  return (
    <View style={styles.debugScores} accessibilityLabel={t('home.debugScores.a11y')}>
      <View style={styles.debugScoresHeader}>
        <Text style={styles.debugScoresTitle}>{t('home.debugScores.title')}</Text>
        <Text style={[styles.debugScoresVerdict, VERDICT_STYLE[band] && styles[VERDICT_STYLE[band]]]}>
          {t(`home.debugScores.${band}`, { high: LOW_CONFIDENCE_THRESHOLD, low: UNRECOGNIZED_THRESHOLD })}
        </Text>
      </View>
      {top.map((prediction, index) => (
        <View key={`${prediction.class}-${index}`} style={styles.debugScoresRow}>
          <Text style={[styles.debugScoresName, index === 0 && styles.debugScoresNameTop]} numberOfLines={1}>
            {formatSpeciesName(prediction.class)}
          </Text>
          <Text style={[styles.debugScoresValue, index === 0 && styles.debugScoresNameTop]}>
            {`${toDisplayPercent(prediction.score).toFixed(1)}%`}
          </Text>
        </View>
      ))}
    </View>
  );
}
