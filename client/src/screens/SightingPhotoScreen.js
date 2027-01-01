import React, { useEffect, useMemo, useRef, useState } from 'react';
import { SafeAreaView, ScrollView, View, Text, TouchableOpacity, Pressable, Image, Alert, Linking } from 'react-native';
import { useDispatch, useSelector } from 'react-redux';
import { MaterialCommunityIcons } from '@expo/vector-icons';
import { useTranslation } from 'react-i18next';
import useAppStyles from '../hooks/useAppStyles';
import { useGetSpeciesInfoQuery } from '../services/birdInfoApi';
import { formatSpeciesName } from '../domain/species';
import { hasLocation, directionsUrl } from '../domain/sightingLocation';
import { timeAgo, sightingPosition } from '../domain/sightingDetails';
import { isLowConfidence, toDisplayPercent } from '../domain/prediction';
import { deleteSighting } from '../store/lifeListSlice';
import ImageLightbox from '../components/ImageLightbox';
import SightingMap from '../components/SightingMap';
import { MAPS_ENABLED } from '../config';

// The photo's shape on the page: its own, between 4:5 portrait and 2:1
// landscape. Taller or wider photos are cropped here and shown whole when
// tapped.
const MIN_ASPECT = 0.8;
const MAX_ASPECT = 2;

function longDate(date) {
  return date.toLocaleDateString(undefined, { weekday: 'long', day: 'numeric', month: 'long', year: 'numeric' });
}

function shortTime(date) {
  return date.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' });
}

// One of your photos as a journal entry: the photo heads a single card
// and what the app knows about it follows in the same card, in the rows
// the species page's "About this bird" uses. Tap the photo for the plain
// full-screen view.
export default function SightingPhotoScreen({ sightingId, onBack, onOpenMap }) {
  const { t } = useTranslation();
  const styles = useAppStyles();
  const dispatch = useDispatch();
  const [fullScreen, setFullScreen] = useState(false);
  const [aspectRatio, setAspectRatio] = useState(4 / 3);

  const sightings = useSelector((state) => state.lifeList.sightings);
  const sighting = sightings.find((s) => s.id === sightingId) ?? null;
  const speciesId = sighting?.speciesId ?? null;
  const { data: info } = useGetSpeciesInfoQuery(speciesId, { skip: !speciesId });
  const speciesName = info?.commonName || (speciesId ? formatSpeciesName(speciesId) : '');
  const position = useMemo(
    () => (speciesId ? sightingPosition(sightings.filter((s) => s.speciesId === speciesId), sightingId) : null),
    [sightings, speciesId, sightingId]
  );
  const uri = sighting?.photoUri ?? null;

  useEffect(() => {
    if (!uri || typeof Image.getSize !== 'function') return undefined;
    let live = true;
    Image.getSize(
      uri,
      (width, height) => {
        if (live && width > 0 && height > 0) setAspectRatio(Math.min(MAX_ASPECT, Math.max(MIN_ASPECT, width / height)));
      },
      () => {}
    );
    return () => {
      live = false;
    };
  }, [uri]);

  // Deleted (from here, or anywhere else): nothing left to show. Once
  // only, since onBack is a fresh function on every render and calling it
  // twice would go back two screens.
  const leftRef = useRef(false);
  useEffect(() => {
    if (sighting || leftRef.current) return;
    leftRef.current = true;
    onBack?.();
  }, [sighting, onBack]);
  if (!sighting) return null;

  const confirmDelete = () => {
    Alert.alert(t('speciesGallery.deletePhotoTitle'), t('speciesGallery.deletePhotoMessage', { speciesName }), [
      { text: t('common.cancel'), style: 'cancel' },
      { text: t('speciesGallery.delete'), style: 'destructive', onPress: () => dispatch(deleteSighting(sighting.id)) },
    ]);
  };

  const seen = new Date(sighting.capturedAt);
  const seenValid = !Number.isNaN(seen.getTime());
  const ago = seenValid ? timeAgo(sighting.capturedAt) : null;
  const timeLine = seenValid
    ? [shortTime(seen), ago ? t(`sightingDetails.ago.${ago.key}`, { count: ago.count }) : null].filter(Boolean).join(' · ')
    : '';

  const located = hasLocation(sighting);
  let locationDetail = null;
  if (located) {
    const { accuracy, source } = sighting.location;
    if (source === 'photo') locationDetail = t('sightingMap.fromPhoto');
    else if (Number.isFinite(accuracy)) locationDetail = t('sightingMap.accuracy', { metres: Math.round(accuracy) });
  }

  const hasConfidence = Number.isFinite(sighting.confidence);
  const low = hasConfidence && isLowConfidence(sighting.confidence);
  const first = position?.index === 1;

  return (
    <SafeAreaView style={styles.container}>
      <View style={styles.subHeader}>
        <TouchableOpacity
          style={styles.subHeaderBackButton}
          hitSlop={6}
          onPress={onBack}
          accessibilityRole="button"
          accessibilityLabel={t('sightingMap.backTo', { speciesName })}
        >
          <MaterialCommunityIcons name="chevron-left" size={22} color={styles.PALETTE.textOnDark} />
        </TouchableOpacity>
        <View style={styles.subHeaderTitleWrap}>
          <Text style={styles.subHeaderTitle} accessibilityRole="header">
            {speciesName}
          </Text>
          {position && <Text style={styles.subHeaderSubtitle}>{t('sightingDetails.position', position)}</Text>}
        </View>
      </View>

      <ScrollView style={styles.mainContent} contentContainerStyle={styles.scrollContainer} showsVerticalScrollIndicator={false}>
        <View style={[styles.aboutCard, styles.photoEntryCard]}>
          <Pressable
            style={[styles.photoEntryPhoto, { aspectRatio }]}
            onPress={() => setFullScreen(true)}
            accessibilityRole="imagebutton"
            accessibilityLabel={t('sightingDetails.openFullScreen', { speciesName })}
          >
            <Image source={{ uri }} style={styles.photoEntryImage} resizeMode="cover" />
            {first && (
              <View style={styles.photoEntryBadge} pointerEvents="none">
                <MaterialCommunityIcons name="star-four-points" size={12} color={styles.PALETTE.primary} />
                <Text style={styles.photoEntryBadgeText}>{t('sightingDetails.first')}</Text>
              </View>
            )}
            <View style={styles.photoEntryExpand} pointerEvents="none">
              <MaterialCommunityIcons name="arrow-expand" size={18} color="#ffffff" />
            </View>
          </Pressable>

          {seenValid && (
            <View style={[styles.aboutRow, styles.photoEntryRowFirst]}>
              <Text style={styles.aboutRowLabel}>{t('sightingDetails.seenLabel')}</Text>
              <Text style={styles.photoEntryValue}>{longDate(seen)}</Text>
              <Text style={styles.photoEntrySub}>{timeLine}</Text>
            </View>
          )}

          <View style={[styles.aboutRow, !seenValid && styles.photoEntryRowFirst]}>
            <Text style={styles.aboutRowLabel}>{t('sightingDetails.whereLabel')}</Text>
            {located ? (
              <>
                <Text style={styles.photoEntryValue}>
                  {sighting.location.place ? t('sightingMap.near', { place: sighting.location.place }) : t('sightingDetails.placeUnknown')}
                </Text>
                {locationDetail && <Text style={styles.photoEntrySub}>{locationDetail}</Text>}
                {MAPS_ENABLED && (
                  <Pressable
                    style={styles.photoEntryMap}
                    onPress={onOpenMap ? () => onOpenMap(sighting.speciesId, sighting.id) : undefined}
                    disabled={!onOpenMap}
                    accessibilityRole="button"
                    accessibilityLabel={t('sightingDetails.openMap')}
                  >
                    {/* pointerEvents="none": a tap on a lite map would otherwise
                        open the Google Maps app instead of our full-screen map. */}
                    <View style={styles.sightingMapFill} pointerEvents="none">
                      <SightingMap sightings={[sighting]} lite style={styles.sightingMapFill} />
                    </View>
                    {onOpenMap && (
                      <View style={styles.sightingMapExpandButton}>
                        <MaterialCommunityIcons name="arrow-expand" size={20} color="#ffffff" />
                      </View>
                    )}
                  </Pressable>
                )}
                <TouchableOpacity
                  style={styles.photoEntryLink}
                  onPress={() => Linking.openURL(directionsUrl(sighting.location))}
                  accessibilityRole="link"
                  accessibilityHint={t('sightingMap.directionsHint')}
                >
                  <MaterialCommunityIcons name="directions" size={16} color={styles.PALETTE.primaryText} />
                  <Text style={styles.photoEntryLinkText}>{t('sightingMap.directions')}</Text>
                </TouchableOpacity>
              </>
            ) : (
              <Text style={styles.photoEntrySub}>{t('sightingDetails.noLocation')}</Text>
            )}
          </View>

          {hasConfidence && (
            <View style={styles.aboutRow}>
              <Text style={styles.aboutRowLabel}>{t('sightingDetails.idLabel')}</Text>
              <View style={styles.photoEntryMatchRow}>
                <View style={[styles.photoEntryMatchChip, low && styles.photoEntryMatchChipLow]}>
                  <Text style={[styles.photoEntryMatchChipText, low && styles.photoEntryMatchChipTextLow]}>
                    {low ? t('components.resultCard.possibleMatch') : t('components.resultCard.strongMatch')}
                  </Text>
                </View>
                <Text style={styles.photoEntryMatchPercent}>
                  {t('sightingDetails.matchPercent', { percent: Math.round(toDisplayPercent(sighting.confidence)) })}
                </Text>
              </View>
            </View>
          )}
        </View>

        <TouchableOpacity
          style={styles.photoEntryDelete}
          onPress={confirmDelete}
          accessibilityRole="button"
          accessibilityLabel={t('speciesGallery.deletePhotoOf', { speciesName })}
        >
          <MaterialCommunityIcons name="trash-can-outline" size={18} color={styles.PALETTE.mutedText} />
          <Text style={styles.photoEntryDeleteText}>{t('sightingDetails.delete')}</Text>
        </TouchableOpacity>
      </ScrollView>

      <ImageLightbox
        uri={fullScreen ? uri : null}
        label={t('speciesGallery.photoOfFullScreen', { speciesName })}
        onClose={() => setFullScreen(false)}
      />
    </SafeAreaView>
  );
}
