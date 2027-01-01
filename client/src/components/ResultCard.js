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
import { formatSpeciesName } from '../domain/species';
import { getTopPredictions, isLowConfidence, isUnrecognized, needsComparison } from '../domain/prediction';
import { outcomeForPick } from '../domain/identificationStats';

// Saving is driven by the parent (HomeScreen): a confident result is saved
// as soon as it arrives, and a matched candidate is saved via onSave.
// savedSpeciesId says which species, if any, this photo is currently saved
// as, so the card can show "In your Sightings Log" or offer to save again
// after an Undo.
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

  const rarity = useSpeciesRarity(selectedClass || getTopPredictions(result)[0]?.class);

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
              onPress={() => setNoMatch(false)}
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

  // The swipe matcher: straight away for an unsure result, or when the
  // user doubts a confident one.
  if ((comparing || needsComparison(result)) && !matched) {
    return (
      <View style={styles.resultCard}>
        <SwipeMatcher
          uri={uri}
          candidates={topPredictions.slice(0, 3)}
          onMatch={(candidateClass) => {
            const candidate = topPredictions.find((p) => p.class === candidateClass);
            setSelectedClass(candidateClass);
            setMatched(true);
            onSave?.(candidateClass, candidate?.score || 0);
            onOutcome?.(outcomeForPick(topPredictions, candidateClass), candidateClass);
          }}
          onNoMatch={() => {
            setNoMatch(true);
            onOutcome?.('none', null);
          }}
        />
        {lightbox}
      </View>
    );
  }

  return (
    <View style={styles.resultCard}>
      {(!matched || (saved && newSpeciesNumber)) && (
        <View style={styles.confidenceBadgeRow}>
          {!matched && (
            <View style={[styles.confidenceBadge, lowConfidence && styles.confidenceBadgeLow]}>
              <Text style={[styles.confidenceText, lowConfidence && styles.confidenceTextLow]}>{confidenceLabel}</Text>
            </View>
          )}
          {saved && newSpeciesNumber ? <NewSpeciesStamp number={newSpeciesNumber} rarity={rarity} /> : null}
        </View>
      )}

      {uri && (
        <TouchableOpacity
          style={styles.resultHeroImageWrapper}
          onPress={() => setViewerOpen(true)}
          accessibilityRole="imagebutton"
          accessibilityLabel={t('common.viewPhotoLarger')}
        >
          <Image source={{ uri }} style={styles.resultHeroImage} />
        </TouchableOpacity>
      )}

      <SpeciesFactsCard speciesId={effectiveSelectedClass} speciesName={selectedName} showName />

      {matched && hasAlternatives && (
        <TouchableOpacity
          onPress={() => {
            onUnsave?.();
            setMatched(false);
          }}
          accessibilityRole="button"
          accessibilityLabel={t('components.resultCard.notRightChooseAgain')}
          style={styles.noneOfTheseButton}
        >
          <Text style={styles.swipeAgainLink}>{t('components.resultCard.notRightLink')}</Text>
        </TouchableOpacity>
      )}

      {/* A confident result is saved straight away, but the model can be
          confidently wrong (most often about a bird outside its 60). This
          puts the comparison one tap away instead of only behind Undo. */}
      {!matched && hasAlternatives && (
        <TouchableOpacity
          onPress={() => {
            onUnsave?.();
            setComparing(true);
          }}
          accessibilityRole="button"
          accessibilityLabel={t('components.resultCard.notRightCompareA11y')}
          style={styles.noneOfTheseButton}
        >
          <Text style={styles.swipeAgainLink}>{t('components.resultCard.notRightCompare')}</Text>
        </TouchableOpacity>
      )}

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
