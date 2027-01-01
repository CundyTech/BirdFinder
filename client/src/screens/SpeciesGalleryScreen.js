import React, { useMemo, useState } from 'react';
import { SafeAreaView, ScrollView, View, Text, TouchableOpacity, Pressable, Image, Alert } from 'react-native';
import { useDispatch, useSelector } from 'react-redux';
import { MaterialCommunityIcons } from '@expo/vector-icons';
import { useTranslation } from 'react-i18next';
import useAppStyles from '../hooks/useAppStyles';
import { useGetSpeciesInfoQuery } from '../services/birdInfoApi';
import { formatSpeciesName } from '../domain/species';
import { hasLocation, countPlaces } from '../domain/sightingLocation';
import ImageLightbox from '../components/ImageLightbox';
import SpeciesFactsCard from '../components/SpeciesFactsCard';
import SightingMap from '../components/SightingMap';
import { deleteSighting } from '../store/lifeListSlice';
import { MAPS_ENABLED } from '../config';

function shortDate(iso) {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? '' : date.toLocaleDateString(undefined, { day: 'numeric', month: 'short' });
}

// A photo tile's width for how many photos there are: one photo fills the
// row, two share it, three or more make the usual grid.
function tileLayout(count) {
  if (count === 1) return { tile: 'galleryTileSingle', columns: 1 };
  if (count === 2) return { tile: 'galleryTileHalf', columns: 2 };
  return { tile: 'galleryGridTile', columns: 3 };
}

// One bird's page in the sightings log, read top to bottom as a journal
// entry: its name, then what you've collected of it (your photos, and
// where you took them), then facts about it, its UK rarity first.
export default function SpeciesGalleryScreen({ speciesId, onBack, onOpenMap }) {
  const { t } = useTranslation();
  const styles = useAppStyles();
  const dispatch = useDispatch();
  const [lightboxUri, setLightboxUri] = useState(null);
  // Shared with the facts card below: RTK Query makes this one request.
  const { data: info } = useGetSpeciesInfoQuery(speciesId, { skip: !speciesId });
  // The proper common name ("Black-headed Gull") once iNaturalist has
  // answered; the roster name until then and offline.
  const speciesName = info?.commonName || formatSpeciesName(speciesId);

  const sightings = useSelector((state) => state.lifeList.sightings);
  const catches = useMemo(() => sightings.filter((s) => s.speciesId === speciesId), [sightings, speciesId]);
  const locatedCount = useMemo(() => catches.filter(hasLocation).length, [catches]);
  const placeCount = useMemo(() => countPlaces(catches), [catches]);
  const showMap = locatedCount > 0 && MAPS_ENABLED;
  const layout = tileLayout(catches.length);

  let summary = null;
  if (catches.length > 0) {
    summary =
      locatedCount > 0
        ? t('speciesGallery.photoAndPlaceCount', {
            photos: t('speciesGallery.photoCount', { count: catches.length }),
            places: t('speciesGallery.placeCount', { count: placeCount }),
          })
        : t('speciesGallery.photoCount', { count: catches.length });
  }

  const confirmDelete = (sighting) => {
    Alert.alert(t('speciesGallery.deletePhotoTitle'), t('speciesGallery.deletePhotoMessage', { speciesName }), [
      { text: t('common.cancel'), style: 'cancel' },
      {
        text: t('speciesGallery.delete'),
        style: 'destructive',
        onPress: () => {
          if (lightboxUri === sighting.photoUri) setLightboxUri(null);
          dispatch(deleteSighting(sighting.id));
        },
      },
    ]);
  };

  return (
    <SafeAreaView style={styles.container}>
      <View style={styles.subHeader}>
        <TouchableOpacity
          style={styles.subHeaderBackButton}
          hitSlop={6}
          onPress={onBack}
          accessibilityRole="button"
          accessibilityLabel={t('speciesGallery.backToSightingsLog')}
        >
          <MaterialCommunityIcons name="chevron-left" size={22} color={styles.PALETTE.textOnDark} />
        </TouchableOpacity>
        <View style={styles.subHeaderTitleWrap}>
          <Text style={styles.subHeaderTitle} accessibilityRole="header">
            {speciesName}
          </Text>
          {info?.scientificName ? (
            <Text style={[styles.subHeaderSubtitle, styles.speciesScientificName]}>{info.scientificName}</Text>
          ) : null}
        </View>
      </View>

      <ScrollView contentContainerStyle={styles.scrollContainer} showsVerticalScrollIndicator={false} style={styles.mainContent}>
        <View style={[styles.speciesSection, styles.speciesSectionFirst]}>
          <View style={styles.speciesSectionHeader}>
            <Text style={[styles.sectionLabel, styles.speciesSectionLabel]}>{t('speciesGallery.sectionLabel')}</Text>
            {summary && <Text style={styles.speciesSectionCount}>{summary}</Text>}
          </View>

          {catches.length === 0 ? (
            <Text style={styles.speciesEmptyText}>{t('speciesGallery.emptyStateText', { speciesName })}</Text>
          ) : (
            <View style={styles.galleryGrid}>
              {catches.map((sighting) => (
                <View key={sighting.id} style={styles[layout.tile]}>
                  <TouchableOpacity
                    style={styles.galleryGridTileTouchable}
                    onPress={() => setLightboxUri(sighting.photoUri)}
                    accessibilityRole="imagebutton"
                    accessibilityLabel={t('speciesGallery.viewPhotoOf', { speciesName })}
                  >
                    <Image source={{ uri: sighting.photoUri }} style={styles.galleryGridImage} />
                  </TouchableOpacity>
                  <View style={styles.galleryLocationBadge} pointerEvents="none">
                    {hasLocation(sighting) && (
                      <MaterialCommunityIcons
                        name="map-marker"
                        size={12}
                        color={styles.PALETTE.primary}
                        style={styles.galleryLocationBadgeIcon}
                        accessibilityLabel={t('speciesGallery.hasLocation')}
                      />
                    )}
                    <Text style={styles.galleryLocationBadgeText}>{shortDate(sighting.capturedAt)}</Text>
                  </View>
                  <TouchableOpacity
                    style={styles.galleryDeleteButton}
                    onPress={() => confirmDelete(sighting)}
                    hitSlop={{ top: 8, bottom: 8, left: 8, right: 8 }}
                    accessibilityRole="button"
                    accessibilityLabel={t('speciesGallery.deletePhotoOf', { speciesName })}
                  >
                    <MaterialCommunityIcons name="trash-can-outline" size={14} color="#ffffff" />
                  </TouchableOpacity>
                </View>
              ))}
            </View>
          )}

          {showMap && (
            <Pressable
              style={styles.sightingMapPreview}
              onPress={() => onOpenMap?.(speciesId)}
              accessibilityRole="button"
              accessibilityLabel={t('speciesGallery.openMap', { speciesName, count: placeCount })}
            >
              {/* pointerEvents="none": a tap on a lite map would otherwise
                  open the Google Maps app instead of our full-screen map. */}
              <View style={styles.sightingMapFill} pointerEvents="none">
                <SightingMap sightings={catches} lite style={styles.sightingMapFill} />
              </View>
              <View style={styles.sightingMapExpandButton}>
                <MaterialCommunityIcons name="arrow-expand" size={20} color="#ffffff" />
              </View>
            </Pressable>
          )}
        </View>

        <View style={styles.speciesSection}>
          <Text style={styles.sectionLabel}>{t('speciesGallery.aboutLabel')}</Text>
          <SpeciesFactsCard speciesId={speciesId} speciesName={speciesName} variant="sections" />
        </View>
      </ScrollView>

      <ImageLightbox
        uri={lightboxUri}
        label={t('speciesGallery.photoOfFullScreen', { speciesName })}
        onClose={() => setLightboxUri(null)}
      />
    </SafeAreaView>
  );
}
