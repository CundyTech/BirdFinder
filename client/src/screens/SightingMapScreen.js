import React, { useMemo, useRef, useState } from 'react';
import { SafeAreaView, View, Text, TouchableOpacity, Image, Linking } from 'react-native';
import { useSelector } from 'react-redux';
import { MaterialCommunityIcons } from '@expo/vector-icons';
import { useTranslation } from 'react-i18next';
import useAppStyles from '../hooks/useAppStyles';
import { formatSpeciesName } from '../domain/species';
import { hasLocation, countPlaces, regionForLocations, directionsUrl } from '../domain/sightingLocation';
import SightingMap from '../components/SightingMap';
import ImageLightbox from '../components/ImageLightbox';

function dateTime(iso) {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return '';
  return date.toLocaleString(undefined, { day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' });
}

// Located photos on an interactive map: one species' (from its page), or
// every species' when speciesId is left out (from the sightings log).
// Tapping a pin, or stepping with the arrows (which is also how TalkBack
// users move between them), shows that photo's card. On the all-species
// map the card names the species and links to its page. initialSightingId
// picks the pin shown first (a photo opened from the species page).
export default function SightingMapScreen({ speciesId = null, initialSightingId = null, onBack, onOpenSpecies }) {
  const { t } = useTranslation();
  const styles = useAppStyles();
  const mapRef = useRef(null);
  const [lightboxUri, setLightboxUri] = useState(null);
  const allSpecies = speciesId === null;
  const speciesName = allSpecies ? null : formatSpeciesName(speciesId);

  const sightings = useSelector((state) => state.lifeList.sightings);
  const catches = useMemo(
    () => (allSpecies ? sightings : sightings.filter((s) => s.speciesId === speciesId)),
    [sightings, speciesId, allSpecies]
  );
  const located = useMemo(() => catches.filter(hasLocation), [catches]);
  const [selectedId, setSelectedId] = useState(
    located.some((s) => s.id === initialSightingId) ? initialSightingId : located[0]?.id ?? null
  );
  const selectedIndex = Math.max(0, located.findIndex((s) => s.id === selectedId));
  const selected = located[selectedIndex] ?? null;
  const unlocatedCount = catches.length - located.length;
  const selectedName = selected ? formatSpeciesName(selected.speciesId) : '';
  const speciesCount = useMemo(() => new Set(located.map((s) => s.speciesId)).size, [located]);
  const places = t('speciesGallery.placeCount', { count: countPlaces(located) });
  let subtitle;
  if (allSpecies) subtitle = t('sightingMap.allSubtitle', { places, species: t('sightingMap.speciesCount', { count: speciesCount }) });
  else if (unlocatedCount > 0) subtitle = t('sightingMap.subtitleWithUnlocated', { places, count: unlocatedCount });
  else subtitle = places;

  const focusOn = (sighting) => {
    setSelectedId(sighting.id);
    mapRef.current?.animateCamera({ center: { latitude: sighting.location.latitude, longitude: sighting.location.longitude } }, { duration: 300 });
  };
  const step = (delta) => {
    if (located.length === 0) return;
    focusOn(located[(selectedIndex + delta + located.length) % located.length]);
  };
  const fitAll = () => {
    const region = regionForLocations(located.map((s) => s.location));
    if (region) mapRef.current?.animateToRegion(region, 300);
  };

  let detail = null;
  if (selected) {
    const { accuracy, source } = selected.location;
    if (source === 'photo') detail = t('sightingMap.fromPhoto');
    else if (Number.isFinite(accuracy)) detail = t('sightingMap.accuracy', { metres: accuracy });
  }

  return (
    <SafeAreaView style={styles.container}>
      <View style={styles.subHeader}>
        <TouchableOpacity
          style={styles.subHeaderBackButton}
          hitSlop={6}
          onPress={onBack}
          accessibilityRole="button"
          accessibilityLabel={allSpecies ? t('speciesGallery.backToSightingsLog') : t('sightingMap.backTo', { speciesName })}
        >
          <MaterialCommunityIcons name="chevron-left" size={22} color={styles.PALETTE.textOnDark} />
        </TouchableOpacity>
        <View style={styles.subHeaderTitleWrap}>
          <Text style={styles.subHeaderTitle}>
            {allSpecies ? t('sightingMap.allTitle') : t('sightingMap.title', { speciesName })}
          </Text>
          <Text style={styles.subHeaderSubtitle}>{subtitle}</Text>
        </View>
      </View>

      <View style={styles.mainContent}>
        {located.length === 0 ? (
          <Text style={styles.emptyStateText}>{t(allSpecies ? 'sightingMap.allEmpty' : 'sightingMap.empty')}</Text>
        ) : (
          <>
            <SightingMap
              ref={mapRef}
              sightings={located}
              selectedId={selected?.id}
              onSelectSighting={setSelectedId}
              style={styles.sightingMapFull}
            />

            <TouchableOpacity
              style={styles.sightingMapFitButton}
              onPress={fitAll}
              accessibilityRole="button"
              accessibilityLabel={t('sightingMap.fitAll')}
            >
              <MaterialCommunityIcons name="crosshairs" size={20} color={styles.PALETTE.textOnDark} />
            </TouchableOpacity>

            {selected && (
              <View style={styles.sightingMapCard}>
                <View style={styles.sightingMapCardRow}>
                  <TouchableOpacity
                    onPress={() => setLightboxUri(selected.photoUri)}
                    accessibilityRole="imagebutton"
                    accessibilityLabel={t('speciesGallery.viewPhotoOf', { speciesName: selectedName })}
                  >
                    <Image source={{ uri: selected.photoUri }} style={styles.sightingMapCardThumb} />
                  </TouchableOpacity>
                  <View style={styles.sightingMapCardText}>
                    {allSpecies && <Text style={styles.sightingMapCardTitle}>{selectedName}</Text>}
                    <Text style={allSpecies ? styles.sightingMapCardSub : styles.sightingMapCardTitle}>
                      {dateTime(selected.capturedAt)}
                    </Text>
                    {selected.location.place ? (
                      <Text style={styles.sightingMapCardSub} numberOfLines={1}>
                        {t('sightingMap.near', { place: selected.location.place })}
                      </Text>
                    ) : null}
                    {detail && <Text style={styles.sightingMapCardSub}>{detail}</Text>}
                  </View>
                </View>

                {located.length > 1 && (
                  <View style={styles.sightingMapStepper}>
                    <TouchableOpacity
                      style={styles.sightingMapStepButton}
                      onPress={() => step(-1)}
                      accessibilityRole="button"
                      accessibilityLabel={t('sightingMap.previous')}
                    >
                      <MaterialCommunityIcons name="chevron-left" size={22} color={styles.PALETTE.textOnDark} />
                    </TouchableOpacity>
                    <Text style={styles.sightingMapStepText}>
                      {t('sightingMap.position', { index: selectedIndex + 1, count: located.length })}
                    </Text>
                    <TouchableOpacity
                      style={styles.sightingMapStepButton}
                      onPress={() => step(1)}
                      accessibilityRole="button"
                      accessibilityLabel={t('sightingMap.next')}
                    >
                      <MaterialCommunityIcons name="chevron-right" size={22} color={styles.PALETTE.textOnDark} />
                    </TouchableOpacity>
                  </View>
                )}

                <View style={styles.sightingMapActions}>
                  {allSpecies && onOpenSpecies ? (
                    <TouchableOpacity
                      style={styles.resultActionButton}
                      onPress={() => onOpenSpecies(selected.speciesId)}
                      accessibilityRole="button"
                      accessibilityLabel={t('sightingMap.openSpeciesA11y', { speciesName: selectedName })}
                    >
                      <Text style={styles.resultActionText} numberOfLines={1}>
                        {t('sightingMap.openSpecies', { speciesName: selectedName })}
                      </Text>
                    </TouchableOpacity>
                  ) : (
                    <TouchableOpacity
                      style={styles.resultActionButton}
                      onPress={() => setLightboxUri(selected.photoUri)}
                      accessibilityRole="button"
                    >
                      <Text style={styles.resultActionText}>{t('sightingMap.viewPhoto')}</Text>
                    </TouchableOpacity>
                  )}
                  <TouchableOpacity
                    style={styles.resultActionButtonSecondary}
                    onPress={() => Linking.openURL(directionsUrl(selected.location))}
                    accessibilityRole="link"
                    accessibilityHint={t('sightingMap.directionsHint')}
                  >
                    <Text style={styles.resultActionTextSecondary}>{t('sightingMap.directions')}</Text>
                  </TouchableOpacity>
                </View>
              </View>
            )}
          </>
        )}
      </View>

      <ImageLightbox
        uri={lightboxUri}
        label={t('speciesGallery.photoOfFullScreen', { speciesName: selectedName })}
        onClose={() => setLightboxUri(null)}
      />
    </SafeAreaView>
  );
}
