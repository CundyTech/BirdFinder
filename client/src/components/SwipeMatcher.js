import React, { useEffect, useRef, useState } from 'react';
import { View, Text, Image, Animated, Easing, PanResponder, TouchableOpacity, AccessibilityInfo, ActivityIndicator, useWindowDimensions } from 'react-native';
import { useDispatch } from 'react-redux';
import { MaterialCommunityIcons } from '@expo/vector-icons';
import { useTranslation } from 'react-i18next';
import useAppStyles from '../hooks/useAppStyles';
import { birdInfoApi, useGetSpeciesInfoQuery } from '../services/birdInfoApi';
import { formatSpeciesName } from '../domain/species';
import { referencePhoto } from '../domain/referencePhotos';

// Swipe distances scale with the current window width, which changes in
// split-screen and on foldables even with the app locked to portrait.
const SWIPE_THRESHOLD_FRACTION = 0.25;
const MAX_ROTATION_DEG = 10;
const FLING_DURATION_MS = 220;
// The next candidate fades in after a fling, so the swap reads as a new
// card arriving rather than a pop. With Reduce Motion on there's no fling
// or rotation: the card fades out and the next one fades in.
const ARRIVE_DURATION_MS = 180;
const REDUCED_EXIT_DURATION_MS = 100;
// Reduce Motion snap-back: a short settle with no overshoot.
const REDUCED_SNAP_DURATION_MS = 150;
// A release faster than this (px/ms) keeps its speed into the fling.
const FLICK_VELOCITY = 0.3;
const MIN_FLICK_DURATION_MS = 80;

// Reference photo for one candidate — its own small query so each card
// fetches independently (RTK Query dedupes/caches per speciesId same as
// everywhere else in the app).
// currentData (not data) so a new candidate never shows the previous
// candidate's photo while its own loads. fadeDuration 0: the card's own
// arrival fade is the only motion.
// `style` sizes it: the card's large reference, or a thumbnail below.
// The iNaturalist photo when it loads; otherwise (no signal, or it fails)
// the photo bundled with the app, so comparing still works in the field.
// onSource reports which one is showing, for the credit line.
function CandidateReferenceImage({ candidateId, style, onSource }) {
  const styles = useAppStyles();
  const { currentData: info, isFetching } = useGetSpeciesInfoQuery(candidateId, { skip: !candidateId });
  const [onlineFailed, setOnlineFailed] = useState(false);
  useEffect(() => setOnlineFailed(false), [candidateId]);
  const bundled = referencePhoto(candidateId);
  const online = info?.photoUrl && !onlineFailed ? info.photoUrl : null;
  let source = null;
  if (online) source = 'online';
  else if (isFetching) source = 'loading';
  else if (bundled) source = 'bundled';
  useEffect(() => onSource?.(source), [source, onSource]);

  if (source === 'online') {
    return (
      <Image
        key={candidateId}
        source={{ uri: online }}
        style={style}
        fadeDuration={0}
        onError={() => setOnlineFailed(true)}
      />
    );
  }
  if (source === 'bundled') {
    return <Image key={`${candidateId}-bundled`} source={bundled.source} style={style} fadeDuration={0} />;
  }
  return (
    <View style={[style, styles.swipeCardImagePlaceholder]}>
      {isFetching ? (
        <ActivityIndicator size="small" color={styles.PALETTE.mutedText} />
      ) : (
        <MaterialCommunityIcons name="bird" size={26} color={styles.PALETTE.mutedText} />
      )}
    </View>
  );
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
  const opacity = useRef(new Animated.Value(1)).current;
  // True from the start of a swap until the next card is in place, so a
  // second tap or a grab can't interrupt it half-way.
  const busyRef = useRef(false);

  const dispatch = useDispatch();
  useEffect(() => {
    const subscriptions = candidates.map((c) => {
      const sub = dispatch(birdInfoApi.endpoints.getSpeciesInfo.initiate(c.class));
      sub.unwrap().then((info) => info?.photoUrl && Image.prefetch(info.photoUrl)).catch(() => {});
      return sub;
    });
    return () => subscriptions.forEach((sub) => sub.unsubscribe());
  }, [candidates, dispatch]);

  const [reduceMotion, setReduceMotion] = useState(false);
  const reduceMotionRef = useRef(false);
  reduceMotionRef.current = reduceMotion;
  useEffect(() => {
    let mounted = true;
    AccessibilityInfo.isReduceMotionEnabled().then((enabled) => mounted && setReduceMotion(enabled));
    const subscription = AccessibilityInfo.addEventListener('reduceMotionChanged', setReduceMotion);
    return () => {
      mounted = false;
      subscription.remove();
    };
  }, []);

  const rotate = pan.x.interpolate({
    inputRange: [-width / 2, 0, width / 2],
    outputRange: [`-${MAX_ROTATION_DEG}deg`, '0deg', `${MAX_ROTATION_DEG}deg`],
    extrapolate: 'clamp',
  });

  // velocity is the release speed in px/ms (0 for an arrow tap).
  const advance = (direction, velocity = 0) => {
    if (busyRef.current) return;
    busyRef.current = true;

    const showNext = () => {
      pan.setValue({ x: 0, y: 0 });
      opacity.setValue(0);
      setIndex((current) => (current + direction + candidates.length) % candidates.length);
      busyRef.current = false;
      Animated.timing(opacity, {
        toValue: 1,
        duration: ARRIVE_DURATION_MS,
        easing: Easing.out(Easing.cubic),
        useNativeDriver: false,
      }).start();
    };

    if (reduceMotionRef.current) {
      Animated.timing(opacity, {
        toValue: 0,
        duration: REDUCED_EXIT_DURATION_MS,
        useNativeDriver: false,
      }).start(showNext);
      return;
    }

    // The card leaves on the side a swipe would throw it: "next" (a left
    // swipe or the right arrow) exits left, "previous" exits right.
    const target = -direction * widthRef.current * 1.5;
    const speed = Math.abs(velocity);
    if (speed > FLICK_VELOCITY) {
      // A flick keeps its own speed off the screen instead of slowing at
      // release and speeding up again.
      const remaining = Math.abs(target - pan.x.__getValue());
      Animated.timing(pan, {
        toValue: { x: target, y: 0 },
        duration: Math.max(MIN_FLICK_DURATION_MS, Math.min(FLING_DURATION_MS, remaining / speed)),
        easing: Easing.linear,
        useNativeDriver: false,
      }).start(showNext);
      return;
    }

    // From rest (arrow tap or slow release): accelerates away, like a card
    // being thrown off the table.
    Animated.timing(pan, {
      toValue: { x: target, y: 0 },
      duration: FLING_DURATION_MS,
      easing: Easing.in(Easing.cubic),
      useNativeDriver: false,
    }).start(showNext);
  };

  // Straight to one candidate (a thumbnail tap): a quick fade, no fling.
  const goTo = (nextIndex) => {
    if (busyRef.current || nextIndex === index) return;
    busyRef.current = true;
    Animated.timing(opacity, {
      toValue: 0,
      duration: REDUCED_EXIT_DURATION_MS,
      useNativeDriver: false,
    }).start(() => {
      pan.setValue({ x: 0, y: 0 });
      setIndex(nextIndex);
      busyRef.current = false;
      Animated.timing(opacity, {
        toValue: 1,
        duration: ARRIVE_DURATION_MS,
        easing: Easing.out(Easing.cubic),
        useNativeDriver: false,
      }).start();
    });
  };

  const snapBack = () => {
    if (reduceMotionRef.current) {
      Animated.timing(pan, {
        toValue: { x: 0, y: 0 },
        duration: REDUCED_SNAP_DURATION_MS,
        easing: Easing.out(Easing.cubic),
        useNativeDriver: false,
      }).start();
      return;
    }
    Animated.spring(pan, {
      toValue: { x: 0, y: 0 },
      friction: 6,
      useNativeDriver: false,
    }).start();
  };

  const panResponder = useRef(
    PanResponder.create({
      onMoveShouldSetPanResponder: (_, gesture) => !busyRef.current && Math.abs(gesture.dx) > 8,
      onPanResponderMove: Animated.event([null, { dx: pan.x, dy: pan.y }], { useNativeDriver: false }),
      // If another view takes the gesture over, put the card back rather
      // than leaving it where the finger was.
      onPanResponderTerminate: () => snapBack(),
      onPanResponderRelease: (_, gesture) => {
        const threshold = widthRef.current * SWIPE_THRESHOLD_FRACTION;
        if (gesture.dx < -threshold) {
          advance(1, gesture.vx); // swiped left -> next candidate
        } else if (gesture.dx > threshold) {
          advance(-1, gesture.vx); // swiped right -> previous candidate
        } else {
          snapBack();
        }
      },
    })
  ).current;

  const candidate = candidates[index];
  const candidateName = formatSpeciesName(candidate.class);
  // Which reference the card is showing: 'online', 'bundled', 'loading',
  // or null (offline with no bundled photo).
  const [referenceSource, setReferenceSource] = useState(null);
  const bundledCredit = referenceSource === 'bundled' ? referencePhoto(candidate.class) : null;
  // Candidates arrive best first, so the first card is the model's top guess.
  const bestGuess = index === 0;
  const cardLabel = t(bestGuess ? 'components.swipeMatcher.cardA11yBest' : 'components.swipeMatcher.cardA11y', {
    index: index + 1,
    count: candidates.length,
    name: candidateName,
  });

  return (
    <View style={styles.swipeMatcherContainer}>
      <Text style={styles.swipeMatcherTitle}>{t('components.swipeMatcher.title')}</Text>
      <Text style={styles.swipeMatcherHint}>{t('components.swipeMatcher.hint')}</Text>

      {/* One element for TalkBack, announced as it changes, since the
          name and photos swap in place. */}
      <Animated.View
        {...panResponder.panHandlers}
        accessible
        accessibilityLabel={cardLabel}
        accessibilityLiveRegion="polite"
        style={[
          styles.swipeCard,
          {
            opacity,
            transform: reduceMotion
              ? [{ translateX: pan.x }, { translateY: pan.y }]
              : [{ translateX: pan.x }, { translateY: pan.y }, { rotate }],
          },
        ]}
      >
        <View style={styles.swipeCardImageRow}>
          <View style={styles.swipeCardImageColumn}>
            <Image source={{ uri }} style={styles.swipeCardImage} />
            <Text style={styles.swipeCardImageCaption}>{t('components.swipeMatcher.yourPhoto')}</Text>
          </View>
          <View style={styles.swipeCardImageColumn}>
            <CandidateReferenceImage candidateId={candidate.class} style={styles.swipeCardImage} onSource={setReferenceSource} />
            <Text style={styles.swipeCardImageCaption}>{t('components.swipeMatcher.reference')}</Text>
            {bundledCredit?.creator ? (
              <Text style={styles.swipeCardCredit} numberOfLines={2}>
                {t('components.swipeMatcher.referenceCredit', { creator: bundledCredit.creator, licence: bundledCredit.licence })}
              </Text>
            ) : null}
            {referenceSource === null && !bundledCredit && (
              <Text style={styles.swipeCardCredit}>{t('components.swipeMatcher.referenceOffline')}</Text>
            )}
          </View>
        </View>
        <Text style={styles.swipeCardName}>{candidateName}</Text>
        {bestGuess && (
          <View style={styles.swipeBestGuess}>
            <Text style={styles.swipeBestGuessText}>{t('components.swipeMatcher.bestGuess')}</Text>
          </View>
        )}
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

      {/* Every candidate at a glance, so comparing doesn't mean
          remembering the ones already passed. */}
      <View style={styles.swipeThumbRow}>
        {candidates.map((c, i) => (
          <TouchableOpacity
            key={c.class || i}
            style={[styles.swipeThumb, i === index && styles.swipeThumbActive]}
            onPress={() => goTo(i)}
            accessibilityRole="button"
            accessibilityState={{ selected: i === index }}
            accessibilityLabel={t('components.swipeMatcher.showCandidate', { name: formatSpeciesName(c.class) })}
          >
            <CandidateReferenceImage candidateId={c.class} style={styles.swipeThumbImage} />
          </TouchableOpacity>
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
