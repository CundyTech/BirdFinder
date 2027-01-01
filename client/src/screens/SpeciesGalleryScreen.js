import React, { useMemo, useState } from 'react';
import { SafeAreaView, ScrollView, View, Text, TouchableOpacity, Pressable, Image, Alert } from 'react-native';
import { useDispatch, useSelector } from 'react-redux';
import { MaterialCommunityIcons } from '@expo/vector-icons';
import { useTranslation } from 'react-i18next';
import useAppStyles from '../hooks/useAppStyles';
import { formatSpeciesName } from '../domain/species';
import ImageLightbox from '../components/ImageLightbox';
import SpeciesFactsCard from '../components/SpeciesFactsCard';
import { deleteSighting } from '../store/lifeListSlice';
import { hasLocation, countPlaces } from '../domain/sightingLocation';
import SightingMap from '../components/SightingMap';
import { MAPS_ENABLED } from '../config';

function shortDate(iso) {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? '' : date.toLocaleDateString(undefined, { day: 'numeric', month: 'short' });
}

export default function SpeciesGalleryScreen({ speciesId, onBack, onOpenMap }) {
  const { t } = useTranslation();
  const styles = useAppStyles();
  const [lightboxUri, setLightboxUri] = useState(null);
  const speciesName = formatSpeciesName(speciesId);
  const dispatch = useDispatch();

  const sightings = useSelector((state) => state.lifeList.sightings);
  const catches = useMemo(
    () => sightings.filter((s) => s.speciesId === speciesId),
    [sightings, speciesId]
  );
  const locatedCount = useMemo(() => catches.filter(hasLocation).length, [catches]);
  const placeCount = useMemo(() => countPlaces(catches), [catches]);
  // The map and the per-photo badges only appear once this species has at
  // least one located photo, so people who never turn locations on don't
  // see "No location" on every tile.
  const showLocations = locatedCount > 0;

  const confirmDelete = (sighting) => {
    Alert.alert(
      t('speciesGallery.deletePhotoTitle'),
      t('speciesGallery.deletePhotoMessage', { speciesName }),
      [
        { text: t('common.cancel'), style: 'cancel' },
        {
          text: t('speciesGallery.delete'),
          style: 'destructive',
          onPress: () => {
            if (lightboxUri === sighting.photoUri) setLightboxUri(null);
            dispatch(deleteSighting(sighting.id));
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
          accessibilityLabel={t('speciesGallery.backToSightingsLog')}
        >
          <MaterialCommunityIcons name="chevron-left" size={22} color={styles.PALETTE.textOnDark} />
        </TouchableOpacity>
        <View style={styles.subHeaderTitleWrap}>
          <Text style={styles.subHeaderTitle}>{speciesName}</Text>
          <Text style={styles.subHeaderSubtitle}>
            {showLocations
              ? t('speciesGallery.photoAndPlaceCount', {
                  photos: t('speciesGallery.photoCount', { count: catches.length }),
                  places: t('speciesGallery.placeCount', { count: placeCount }),
                })
              : t('speciesGallery.photoCount', { count: catches.length })}
          </Text>
        </View>
      </View>

      <ScrollView
        contentContainerStyle={styles.scrollContainer}
        showsVerticalScrollIndicator={false}
        style={styles.mainContent}
      >
        <SpeciesFactsCard speciesId={speciesId} speciesName={speciesName} />

        {showLocations && MAPS_ENABLED && (
          <>
            <View style={styles.sightingMapLabelRow}>
              <Text style={[styles.sectionLabel, styles.sightingMapLabel]}>{t('speciesGallery.mapSectionLabel')}</Text>
              <Text style={styles.sightingMapLabelCount}>
                {t('speciesGallery.locatedCount', { located: locatedCount, count: catches.length })}
              </Text>
            </View>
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
            <Text style={styles.sightingMapCaption}>{t('speciesGallery.mapCaption')}</Text>
          </>
        )}

        <Text style={styles.sectionLabel}>{t('speciesGallery.sectionLabel')}</Text>

        {catches.length === 0 ? (
          <Text style={styles.emptyStateText}>{t('speciesGallery.emptyStateText')}</Text>
        ) : (
          <View style={styles.galleryGrid}>
            {catches.map((sighting) => (
              <View key={sighting.id} style={styles.galleryGridTile}>
                <TouchableOpacity
                  style={styles.galleryGridTileTouchable}
                  onPress={() => setLightboxUri(sighting.photoUri)}
                  accessibilityRole="imagebutton"
                  accessibilityLabel={t('speciesGallery.viewPhotoOf', { speciesName })}
                >
                  <Image source={{ uri: sighting.photoUri }} style={styles.galleryGridImage} />
                </TouchableOpacity>
                {showLocations && (
                  <View style={styles.galleryLocationBadge} pointerEvents="none">
                    {hasLocation(sighting) ? (
                      <>
                        <MaterialCommunityIcons name="map-marker" size={12} color={styles.PALETTE.primary} />
                        <Text style={styles.galleryLocationBadgeText}>{shortDate(sighting.capturedAt)}</Text>
                      </>
                    ) : (
                      <Text style={styles.galleryLocationBadgeMuted}>{t('speciesGallery.noLocation')}</Text>
                    )}
                  </View>
                )}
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
      </ScrollView>

      <ImageLightbox
        uri={lightboxUri}
        label={t('speciesGallery.photoOfFullScreen', { speciesName })}
        onClose={() => setLightboxUri(null)}
      />
    </SafeAreaView>
  );
}
