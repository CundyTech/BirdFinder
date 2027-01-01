import React, { useEffect, useState } from 'react';
import { View, Text, Image, TouchableOpacity, useWindowDimensions } from 'react-native';
import { MaterialCommunityIcons } from '@expo/vector-icons';
import { useTranslation } from 'react-i18next';
import useAppStyles from '../hooks/useAppStyles';
import SpeciesFactsCard from './SpeciesFactsCard';
import SwipeMatcher from './SwipeMatcher';
import ImageLightbox from './ImageLightbox';
import NewSpeciesStamp from './NewSpeciesStamp';
import useSpeciesRarity from '../hooks/useSpeciesRarity';
import { useGetSpeciesInfoQuery } from '../services/birdInfoApi';
import { formatSpeciesName } from '../domain/species';
import { getTopPredictions, isLowConfidence, isUnrecognized, needsComparison } from '../domain/prediction';
import { outcomeForPick } from '../domain/identificationStats';

// Saving is driven by the parent (HomeScreen): a confident result is saved
// as soon as it arrives, and a matched candidate is saved via onSave.
// savedSpeciesId says which species, if any, this photo is currently saved
// as, so the card can show "In your Sightings Log" or offer to save again
// after an Undo. Comparing never removes a saved sighting by itself: only
// picking a different bird (which replaces it) or "None of these" does, so
// leaving the swipe page part-way keeps the original match.
// onOutcome(outcome, pickedClass) reports what the user chose in the swipe
// matcher, for the debug identification log (domain/identificationStats.js).
export default function ResultCard({ uri, result, savedSpeciesId, newSpeciesNumber, onSave, onUnsave, onOutcome, availableWidth = 0, availableHeight = 0 }) {
  const { t } = useTranslation();
  const styles = useAppStyles();
  const { width: windowWidth } = useWindowDimensions();
  const [viewerOpen, setViewerOpen] = useState(false);
  const [imageAspectRatio, setImageAspectRatio] = useState(null);
  const [messagePanelHeight, setMessagePanelHeight] = useState(0);
  // null until the user matches a candidate in the swipe matcher; falls
  // back to the model's top prediction.
  const [selectedClass, setSelectedClass] = useState(null);
  // Only set via the swipe matcher, so the profile view can tell
  // "confident from the start" apart from "resolved by comparing".
  const [matched, setMatched] = useState(false);
  // Set when the user says none of the candidates is their bird.
  const [noMatch, setNoMatch] = useState(false);
  // Set when the user doubts a confident result: the swipe matcher opens
  // with the other likely birds, just as it does for a low-confidence one.
  const [comparing, setComparing] = useState(false);

  useEffect(() => {
    let active = true;
    setImageAspectRatio(null);
    if (!uri) return undefined;
    Image.getSize(
      uri,
      (width, height) => {
        if (active && width > 0 && height > 0) setImageAspectRatio(width / height);
      },
      () => {
        if (active) setImageAspectRatio(null);
      }
    );
    return () => {
      active = false;
    };
  }, [uri]);

  const shownClass = selectedClass || getTopPredictions(result)[0]?.class;
  const rarity = useSpeciesRarity(shownClass);
  // The facts card below makes the same request; RTK Query shares it.
  const { data: info } = useGetSpeciesInfoQuery(shownClass, { skip: !shownClass });

  if (!result) return null;

  const topPredictions = getTopPredictions(result);
  const hasAlternatives = topPredictions.length > 1;
  // Too unsure to offer any bird: "couldn't identify", nothing saved.
  const unrecognizedResult = isUnrecognized(result) && !matched;
  const previewWidth = Math.max(1, (availableWidth || windowWidth) - 40);
  const previewHeight = Math.min(
    previewWidth / (imageAspectRatio || 1.3),
    Math.max(0, availableHeight - messagePanelHeight - 28)
  );

  const lightbox = (
    <ImageLightbox uri={viewerOpen ? uri : null} label={t('common.photoFullScreen')} onClose={() => setViewerOpen(false)} />
  );

  // Everything below reflects whichever candidate is selected, not just
  // the model's top guess.
  const effectiveSelectedClass = selectedClass || topPredictions[0].class;
  const selectedCandidate = topPredictions.find((p) => p.class === effectiveSelectedClass) || topPredictions[0];
  const selectedName = formatSpeciesName(effectiveSelectedClass);
  const lowConfidence = isLowConfidence(selectedCandidate.score);
  const confidenceLabel = lowConfidence ? t('components.resultCard.possibleMatch') : t('components.resultCard.strongMatch');
  const saved = savedSpeciesId === effectiveSelectedClass;

  if (noMatch || unrecognizedResult) {
    return (
      <View style={[styles.resultCard, unrecognizedResult && styles.unrecognizedResultCard]}>
        {uri && (
          <TouchableOpacity
            style={unrecognizedResult
              ? [styles.unrecognizedImageWrapper, { height: previewHeight }]
              : styles.resultHeroImageWrapper}
            onPress={() => setViewerOpen(true)}
            accessibilityRole="imagebutton"
            accessibilityLabel={t('common.viewPhotoLarger')}
          >
            <Image
              source={{ uri }}
              style={styles.resultHeroImage}
              resizeMode={unrecognizedResult ? 'contain' : 'cover'}
            />
          </TouchableOpacity>
        )}
        <View
          style={[styles.noMatchCard, unrecognizedResult && styles.noMatchCardCompact]}
          onLayout={unrecognizedResult
            ? (event) => setMessagePanelHeight(event.nativeEvent.layout.height)
            : undefined}
        >
          <MaterialCommunityIcons name="bird" size={28} color={styles.PALETTE.mutedText} accessible={false} />
          <Text style={[styles.noMatchTitle, unrecognizedResult && styles.noMatchTitleCompact]} accessibilityRole="header">{t('components.resultCard.noMatchTitle')}</Text>
          <Text style={[styles.noMatchBody, unrecognizedResult && styles.noMatchBodyCompact]}>{t('components.resultCard.noMatchBody')}</Text>
          {noMatch && (
            <TouchableOpacity
              onPress={() => {
                setNoMatch(false);
                setComparing(true);
              }}
              style={styles.noneOfTheseButton}
              accessibilityRole="button"
            >
              <Text style={styles.noneOfTheseText}>{t('components.resultCard.compareAgain')}</Text>
            </TouchableOpacity>
          )}
        </View>
        {lightbox}
      </View>
    );
  }

  // While a saved bird is being compared: say it's still saved, and let
  // the user keep it and go back without choosing again. Back on the
  // result, it reads as "matched" unless it's the confident top guess.
  const savedName = savedSpeciesId ? formatSpeciesName(savedSpeciesId) : null;
  const savedNotice = savedSpeciesId ? (
    <View style={styles.swipeSavedRow}>
      <Text style={styles.swipeSavedNote}>{t('components.resultCard.savedWhileComparing', { name: savedName })}</Text>
      <TouchableOpacity
        style={styles.swipeKeepButton}
        onPress={() => {
          setSelectedClass(savedSpeciesId);
          setMatched(needsComparison(result) || savedSpeciesId !== topPredictions[0].class);
          setComparing(false);
        }}
        accessibilityRole="button"
        accessibilityLabel={t('components.resultCard.keepSavedA11y', { name: savedName })}
      >
        <Text style={styles.swipeKeepText}>{t('components.resultCard.keepSaved', { name: savedName })}</Text>
      </TouchableOpacity>
    </View>
  ) : null;

  // The swipe matcher: straight away for an unsure result, or when the
  // user doubts a confident one.
  if ((comparing || needsComparison(result)) && !matched) {
    return (
      <View style={styles.resultCard}>
        <SwipeMatcher
          uri={uri}
          candidates={topPredictions.slice(0, 3)}
          notice={savedNotice}
          onMatch={(candidateClass) => {
            const candidate = topPredictions.find((p) => p.class === candidateClass);
            setSelectedClass(candidateClass);
            setMatched(true);
            setComparing(false);
            if (candidateClass !== savedSpeciesId) {
              if (savedSpeciesId) onUnsave?.();
              onSave?.(candidateClass, candidate?.score || 0);
            }
            onOutcome?.(outcomeForPick(topPredictions, candidateClass), candidateClass);
          }}
          onNoMatch={() => {
            setNoMatch(true);
            setComparing(false);
            if (savedSpeciesId) onUnsave?.();
            onOutcome?.('none', null);
          }}
        />
        {lightbox}
      </View>
    );
  }

  // The answer leads: the bird's name as the screen's heading, then how sure
  // the match is and whether it's new to the log, then the photo and facts.
  return (
    <View style={styles.resultCard}>
      <View style={styles.resultHeading}>
        <Text style={styles.resultName} accessibilityRole="header">
          {info?.commonName || selectedName}
        </Text>
        {info?.scientificName ? <Text style={styles.resultSciName}>{info.scientificName}</Text> : null}
      </View>
      {/* How sure the match is, the new-species stamp, and the way to
          doubt it, together under the name where the eye already is. */}
      {(!matched || (saved && newSpeciesNumber) || hasAlternatives) && (
        <View style={styles.confidenceBadgeRow}>
          {!matched && (
            <View style={[styles.confidenceBadge, lowConfidence && styles.confidenceBadgeLow]}>
              <Text style={[styles.confidenceText, lowConfidence && styles.confidenceTextLow]}>{confidenceLabel}</Text>
            </View>
          )}
          {saved && newSpeciesNumber ? <NewSpeciesStamp number={newSpeciesNumber} rarity={rarity} /> : null}
          {hasAlternatives && (
            <TouchableOpacity
              onPress={() => {
                setMatched(false);
                setComparing(true);
              }}
              accessibilityRole="button"
              accessibilityLabel={t(matched ? 'components.resultCard.notRightChooseAgain' : 'components.resultCard.notRightCompareA11y')}
              hitSlop={{ top: 10, bottom: 10, left: 8, right: 8 }}
              style={styles.resultDoubtLink}
            >
              <Text style={styles.resultDoubtLinkText}>
                {t(matched ? 'components.resultCard.notRightLink' : 'components.resultCard.notRightCompare')}
              </Text>
            </TouchableOpacity>
          )}
        </View>
      )}
      {!matched && lowConfidence && (
        <Text style={styles.resultBadgeNote}>{t('components.resultCard.possibleMatchNote')}</Text>
      )}

      {uri && (
        <TouchableOpacity
          style={styles.resultHeroImageWrapper}
          onPress={() => setViewerOpen(true)}
          accessibilityRole="imagebutton"
          accessibilityLabel={t('common.viewPhotoLarger')}
        >
          <Image source={{ uri }} style={styles.resultHeroImage} />
          <View style={styles.photoEntryExpand} pointerEvents="none">
            <MaterialCommunityIcons name="arrow-expand" size={18} color="#ffffff" />
          </View>
        </TouchableOpacity>
      )}

      <SpeciesFactsCard speciesId={effectiveSelectedClass} speciesName={selectedName} />

      {saved ? (
        <View style={styles.savedStatusRow} accessible accessibilityLabel={t('components.resultCard.inSightingsLog')}>
          <MaterialCommunityIcons name="check-circle-outline" size={18} color={styles.PALETTE.primaryText} />
          <Text style={styles.savedStatusText}>{t('components.resultCard.inSightingsLog')}</Text>
        </View>
      ) : (
        <TouchableOpacity
          style={[styles.saveButton, styles.saveButtonSaved]}
          onPress={() => onSave?.(effectiveSelectedClass, selectedCandidate.score || 0)}
          accessibilityRole="button"
          accessibilityLabel={t('components.resultCard.saveAccessibilityLabel', { name: selectedName })}
        >
          <MaterialCommunityIcons name="bookmark-outline" size={18} color={styles.PALETTE.primaryText} />
          <Text style={[styles.saveButtonText, styles.saveButtonTextSaved]}>
            {t('components.resultCard.saveAs', { name: selectedName })}
          </Text>
        </TouchableOpacity>
      )}

      {lightbox}
    </View>
  );
}
