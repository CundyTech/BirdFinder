import React, { useMemo } from 'react';
import { SafeAreaView, ScrollView, View, Text, TouchableOpacity } from 'react-native';
import { useSelector } from 'react-redux';
import { MaterialCommunityIcons } from '@expo/vector-icons';
import { useTranslation } from 'react-i18next';
import useAppStyles from '../hooks/useAppStyles';
import { SPECIES, SPECIES_COUNT } from '../domain/species';
import SpeciesTile from '../components/SpeciesTile';
import { hasLocation } from '../domain/sightingLocation';
import { MAPS_ENABLED } from '../config';

export default function LifeListScreen({ onBack, onOpenSpecies, onOpenMap }) {
  const { t } = useTranslation();
  const styles = useAppStyles();
  const sightings = useSelector((state) => state.lifeList.sightings);

  const bySpecies = useMemo(() => {
    const map = new Map();
    for (const sighting of sightings) {
      const list = map.get(sighting.speciesId) || [];
      list.push(sighting);
      map.set(sighting.speciesId, list);
    }
    return map;
  }, [sightings]);

  const caughtCount = useMemo(
    () => SPECIES.filter((s) => bySpecies.has(s.id)).length,
    [bySpecies]
  );
  const progress = SPECIES_COUNT > 0 ? caughtCount / SPECIES_COUNT : 0;
  // Only offered once there's something to put on the map.
  const showMapButton = MAPS_ENABLED && Boolean(onOpenMap) && sightings.some(hasLocation);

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
          <Text style={styles.subHeaderTitle}>{t('lifeList.title')}</Text>
          <Text style={styles.subHeaderSubtitle}>{t('lifeList.subtitle', { count: caughtCount, total: SPECIES_COUNT })}</Text>
        </View>
        {showMapButton && (
          <TouchableOpacity
            style={styles.subHeaderActionButton}
            hitSlop={6}
            onPress={onOpenMap}
            accessibilityRole="button"
            accessibilityLabel={t('sightingMap.openAllMap')}
          >
            <MaterialCommunityIcons name="map-outline" size={20} color={styles.PALETTE.textOnDark} />
          </TouchableOpacity>
        )}
      </View>

      <View style={styles.progressBarTrack}>
        <View style={[styles.progressBarFill, { width: `${Math.round(progress * 100)}%` }]} />
      </View>

      <ScrollView
        contentContainerStyle={styles.scrollContainer}
        showsVerticalScrollIndicator={false}
        style={styles.mainContent}
      >
        <View style={styles.speciesGrid}>
          {SPECIES.map((species) => {
            const catches = bySpecies.get(species.id);
            const count = catches ? catches.length : 0;
            const thumbnailUri = catches ? catches[0].photoUri : null;

            return (
              <SpeciesTile
                key={species.id}
                species={species}
                count={count}
                thumbnailUri={thumbnailUri}
                onPress={onOpenSpecies}
              />
            );
          })}
        </View>
      </ScrollView>
    </SafeAreaView>
  );
}
