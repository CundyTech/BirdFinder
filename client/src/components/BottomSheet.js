import React, { useEffect, useRef } from 'react';
import { Modal, View, Pressable, Animated, Easing, AccessibilityInfo } from 'react-native';
import useAppStyles from '../hooks/useAppStyles';

const SLIDE_DISTANCE = 320;
const SLIDE_DURATION_MS = 250;

// Material-style bottom sheet for short choices and explanations (Out of
// Film, Perks, frames, the Film explainer): within thumb reach, slides up
// from the bottom edge, and closes on Back or a tap on the dimmed area.
// With Reduce Motion it appears in place.
export default function BottomSheet({ visible, onClose, children }) {
  const styles = useAppStyles();
  const translateY = useRef(new Animated.Value(SLIDE_DISTANCE)).current;

  useEffect(() => {
    if (!visible) return undefined;
    let cancelled = false;
    translateY.setValue(SLIDE_DISTANCE);
    AccessibilityInfo.isReduceMotionEnabled().then((reduceMotion) => {
      if (cancelled) return;
      if (reduceMotion) {
        translateY.setValue(0);
        return;
      }
      Animated.timing(translateY, {
        toValue: 0,
        duration: SLIDE_DURATION_MS,
        easing: Easing.out(Easing.cubic),
        useNativeDriver: true,
      }).start();
    });
    return () => {
      cancelled = true;
    };
  }, [visible, translateY]);

  return (
    <Modal visible={visible} transparent animationType="fade" onRequestClose={onClose}>
      <View style={styles.sheetBackdrop}>
        {/* The dimmed area above the sheet closes it; it isn't a focus stop
            for screen readers, which close with Back or the sheet's own
            button. */}
        <Pressable style={styles.sheetDismissArea} onPress={onClose} accessible={false} />
        <Animated.View style={[styles.sheetCard, { transform: [{ translateY }] }]}>
          <View style={styles.sheetHandle} />
          {children}
        </Animated.View>
      </View>
    </Modal>
  );
}
