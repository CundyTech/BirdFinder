import React, { useRef, useState } from 'react';
import { View, Text, Image, Animated, PanResponder, TouchableOpacity, useWindowDimensions } from 'react-native';
import { MaterialCommunityIcons } from '@expo/vector-icons';
import { useTranslation } from 'react-i18next';
import useAppStyles from '../hooks/useAppStyles';
import { useGetSpeciesInfoQuery } from '../services/birdInfoApi';
import { formatSpeciesName } from '../domain/species';

// Swipe distances scale with the current window width, which changes in
// split-screen and on foldables even with the app locked to portrait.
const SWIPE_THRESHOLD_FRACTION = 0.25;
const MAX_ROTATION_DEG = 10;
const FLING_DURATION_MS = 220;

// Reference photo for one candidate — its own small query so each card
// fetches independently (RTK Query dedupes/caches per speciesId same as
// everywhere else in the app).
function CandidateReferenceImage({ candidateId }) {
  const styles = useAppStyles();
  const { data: info, isLoading } = useGetSpeciesInfoQuery(candidateId, { skip: !candidateId });
  if (isLoading || !info?.photoUrl) {
    return (
      <View style={[styles.swipeCardImage, styles.swipeCardImagePlaceholder]}>
        <MaterialCommunityIcons name="bird" size={26} color={styles.PALETTE.mutedText} />
      </View>
    );
  }
  return <Image source={{ uri: info.photoUrl }} style={styles.swipeCardImage} />;
}

// Tinder-style card mechanics (drag → rotate → fling-or-snap-back) via
// PanResponder + Animated — deliberately not react-native-gesture-handler
// / reanimated, since this is the only place in the app that needs
// gesture tracking and plain core RN covers it without new dependencies.
// Unlike real Tinder, swipe direction here just cycles which candidate is
// shown — confirming a match is a separate explicit button tap.
export default function SwipeMatcher({ uri, candidates, onMatch, onNoMatch }) {
  const { t } = useTranslation();
  const styles = useAppStyles();
  const [index, setIndex] = useState(0);
  const pan = useRef(new Animated.ValueXY()).current;
  const { width } = useWindowDimensions();
  // The pan responder below is created once, so its handlers read the
  // width through a ref rather than the value from the first render.
  const widthRef = useRef(width);
  widthRef.current = width;

  const rotate = pan.x.interpolate({
    inputRange: [-width / 2, 0, width / 2],
    outputRange: [`-${MAX_ROTATION_DEG}deg`, '0deg', `${MAX_ROTATION_DEG}deg`],
    extrapolate: 'clamp',
  });

  const advance = (direction) => {
    Animated.timing(pan, {
      toValue: { x: direction * widthRef.current * 1.5, y: 0 },
      duration: FLING_DURATION_MS,
      useNativeDriver: false,
    }).start(() => {
      pan.setValue({ x: 0, y: 0 });
      setIndex((current) => (current + direction + candidates.length) % candidates.length);
    });
  };

  const snapBack = () => {
    Animated.spring(pan, {
      toValue: { x: 0, y: 0 },
      friction: 6,
      useNativeDriver: false,
    }).start();
  };

  const panResponder = useRef(
    PanResponder.create({
      onMoveShouldSetPanResponder: (_, gesture) => Math.abs(gesture.dx) > 8,
      onPanResponderMove: Animated.event([null, { dx: pan.x, dy: pan.y }], { useNativeDriver: false }),
      onPanResponderRelease: (_, gesture) => {
        const threshold = widthRef.current * SWIPE_THRESHOLD_FRACTION;
        if (gesture.dx < -threshold) {
          advance(1); // swiped left -> next candidate
        } else if (gesture.dx > threshold) {
          advance(-1); // swiped right -> previous candidate
        } else {
          snapBack();
        }
      },
    })
  ).current;

  const candidate = candidates[index];
  const candidateName = formatSpeciesName(candidate.class);

  return (
    <View style={styles.swipeMatcherContainer}>
      <Text style={styles.swipeMatcherTitle}>{t('components.swipeMatcher.title')}</Text>
      <Text style={styles.swipeMatcherHint}>{t('components.swipeMatcher.hint')}</Text>

      <Animated.View
        {...panResponder.panHandlers}
        style={[
          styles.swipeCard,
          { transform: [{ translateX: pan.x }, { translateY: pan.y }, { rotate }] },
        ]}
      >
        <View style={styles.swipeCardImageRow}>
          <View style={styles.swipeCardImageColumn}>
            <Image source={{ uri }} style={styles.swipeCardImage} />
            <Text style={styles.swipeCardImageCaption}>{t('components.swipeMatcher.yourPhoto')}</Text>
          </View>
          <View style={styles.swipeCardImageColumn}>
            <CandidateReferenceImage candidateId={candidate.class} />
            <Text style={styles.swipeCardImageCaption}>{t('components.swipeMatcher.reference')}</Text>
          </View>
        </View>
        <Text style={styles.swipeCardName}>{candidateName}</Text>
      </Animated.View>

      <View style={styles.swipeControlsRow}>
        <TouchableOpacity
          style={styles.swipeArrowButton}
          onPress={() => advance(-1)}
          accessibilityRole="button"
          accessibilityLabel={t('components.swipeMatcher.previousCandidate')}
        >
          <MaterialCommunityIcons name="chevron-left" size={22} color={styles.PALETTE.mutedText} />
        </TouchableOpacity>

        <TouchableOpacity
          style={styles.matchButton}
          onPress={() => onMatch(candidate.class)}
          accessibilityRole="button"
          accessibilityLabel={t('components.swipeMatcher.matchWith', { name: candidateName })}
        >
          <MaterialCommunityIcons name="check-bold" size={18} color={styles.PALETTE.onPrimary} />
          <Text style={styles.matchButtonText}>{t('components.swipeMatcher.matchButton')}</Text>
        </TouchableOpacity>

        <TouchableOpacity
          style={styles.swipeArrowButton}
          onPress={() => advance(1)}
          accessibilityRole="button"
          accessibilityLabel={t('components.swipeMatcher.nextCandidate')}
        >
          <MaterialCommunityIcons name="chevron-right" size={22} color={styles.PALETTE.mutedText} />
        </TouchableOpacity>
      </View>

      <View style={styles.swipeDotsRow}>
        {candidates.map((c, i) => (
          <View key={c.class || i} style={[styles.swipeDot, i === index && styles.swipeDotActive]} />
        ))}
      </View>

      {/* The model only knows 60 species, so the bird in the photo may
          not be any of these. Picking one anyway would put a wrong
          sighting in the collection. */}
      {onNoMatch && (
        <TouchableOpacity
          style={styles.noneOfTheseButton}
          onPress={onNoMatch}
          accessibilityRole="button"
          accessibilityLabel={t('components.swipeMatcher.noneOfTheseAccessibilityLabel')}
        >
          <Text style={styles.noneOfTheseText}>{t('components.swipeMatcher.noneOfThese')}</Text>
        </TouchableOpacity>
      )}
    </View>
  );
}
