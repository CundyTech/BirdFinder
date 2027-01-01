import React, { useCallback, useEffect, useState } from 'react';
import { View, Text, TouchableOpacity, Alert, Share } from 'react-native';
import { MaterialCommunityIcons } from '@expo/vector-icons';
import { useTranslation } from 'react-i18next';
import useAppStyles from '../hooks/useAppStyles';
import { loadIdentificationLog, clearIdentificationLog } from '../services/identificationLog';
import { summarizeIdentifications, identificationsToCsv } from '../domain/identificationStats';
import { LOW_CONFIDENCE_THRESHOLD, UNRECOGNIZED_THRESHOLD } from '../config';

// Settings > Debug: totals from the debug identification log, to see how
// photos split between saved, the swipe page and "couldn't identify", and
// how the swipe page's choices went. Share sends every row as CSV for a
// spreadsheet.

function StatsTable({ rows, styles }) {
  return (
    <View style={styles.debugStatsTable}>
      {rows.map(([label, percent, count]) => (
        <View key={label} style={styles.debugStatsRow}>
          <Text style={styles.debugStatsLabel}>{label}</Text>
          <Text style={styles.debugStatsValue}>{`${percent}%`}</Text>
          <Text style={styles.debugStatsCount}>{count}</Text>
        </View>
      ))}
    </View>
  );
}
export default function IdentificationStatsCard() {
  const { t } = useTranslation();
  const styles = useAppStyles();
  const [entries, setEntries] = useState(null);

  const reload = useCallback(() => {
    loadIdentificationLog()
      .then(setEntries)
      .catch(() => setEntries([]));
  }, []);
  useEffect(reload, [reload]);

  if (entries === null) return null;
  const stats = summarizeIdentifications(entries);

  const handleShare = () => {
    Share.share({ title: t('settings.debug.stats.shareTitle'), message: identificationsToCsv(entries) }).catch(() => {});
  };

  const handleReset = () => {
    Alert.alert(t('settings.debug.stats.resetTitle'), t('settings.debug.stats.resetMessage'), [
      { text: t('common.cancel'), style: 'cancel' },
      {
        text: t('settings.debug.stats.reset'),
        style: 'destructive',
        onPress: () => clearIdentificationLog().finally(reload),
      },
    ]);
  };

  const thresholds = { high: LOW_CONFIDENCE_THRESHOLD, low: UNRECOGNIZED_THRESHOLD };
  const bandRows = [
    ...stats.bands.map(({ band, percent, count }) => [t(`settings.debug.stats.${band}`, thresholds), percent, count]),
    [t('settings.debug.stats.corrected'), stats.correctedPercent, stats.corrected],
  ];
  const comparedRows = [
    ...stats.compared.choices.map(({ choice, percent, count }) => [t(`settings.debug.stats.${choice}`), percent, count]),
  ];
  if (stats.compared.unanswered > 0) {
    comparedRows.push([
      t('settings.debug.stats.unanswered'),
      Math.round((stats.compared.unanswered / stats.compared.total) * 100),
      stats.compared.unanswered,
    ]);
  }
  const rangeRows = stats.ranges.map((range) => [
    range.min === 0
      ? t('settings.debug.stats.bandUnder', { max: range.max })
      : t('settings.debug.stats.band', { min: range.min, max: range.max }),
    range.percent,
    range.count,
  ]);

  return (
    <View style={styles.debugStats}>
      <Text style={styles.filmModalOptionTitle}>{t('settings.debug.stats.title')}</Text>
      <Text style={styles.filmModalOptionSub}>
        {stats.total === 0
          ? t('settings.debug.stats.empty')
          : t('settings.debug.stats.summary', { count: stats.total, mean: stats.meanTopPercent })}
      </Text>

      {stats.total > 0 && (
        <>
          <StatsTable rows={bandRows} styles={styles} />

          {stats.compared.total > 0 && (
            <>
              <Text style={styles.debugStatsHeading}>{t('settings.debug.stats.comparedLabel')}</Text>
              <StatsTable rows={comparedRows} styles={styles} />
            </>
          )}

          <Text style={styles.debugStatsHeading}>{t('settings.debug.stats.bandsLabel')}</Text>
          <StatsTable rows={rangeRows} styles={styles} />

          <View style={styles.debugStatsActions}>
            <TouchableOpacity style={styles.debugStatsButton} onPress={handleShare} accessibilityRole="button">
              <MaterialCommunityIcons name="share-variant-outline" size={16} color={styles.PALETTE.primaryText} />
              <Text style={styles.debugStatsButtonText}>{t('settings.debug.stats.share')}</Text>
            </TouchableOpacity>
            <TouchableOpacity style={styles.debugStatsButton} onPress={handleReset} accessibilityRole="button">
              <MaterialCommunityIcons name="restore" size={16} color={styles.PALETTE.mutedText} />
              <Text style={[styles.debugStatsButtonText, styles.debugStatsButtonTextMuted]}>{t('settings.debug.stats.reset')}</Text>
            </TouchableOpacity>
          </View>
        </>
      )}
    </View>
  );
}
