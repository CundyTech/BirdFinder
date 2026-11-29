import React, { useEffect, useRef } from 'react';
import { Animated, Text, TouchableOpacity, AccessibilityInfo } from 'react-native';
import useAppStyles from '../hooks/useAppStyles';

// Long enough to read the message and reach the action one-handed; a
// message with an action (Undo) stays up longer since missing it loses
// the chance to act.
const VISIBLE_MS = 5000;
const VISIBLE_WITH_ACTION_MS = 10000;
const FADE_MS = 160;

// Brief confirmation pinned to the bottom of its container, with one
// optional action (e.g. Undo). Shown while `message` is set; it dismisses
// itself after a few seconds, and the parent clears `message` in
// onDismiss. Styled as a raised journal card (hairline, no shadow) per
// DESIGN.md rather than a floating Material bar.
export default function Snackbar({ message, actionLabel, onAction, onDismiss }) {
  const styles = useAppStyles();
  const opacity = useRef(new Animated.Value(0)).current;
  const onDismissRef = useRef(onDismiss);
  onDismissRef.current = onDismiss;

  useEffect(() => {
    if (!message) {
      opacity.setValue(0);
      return undefined;
    }
    Animated.timing(opacity, { toValue: 1, duration: FADE_MS, useNativeDriver: true }).start();
    AccessibilityInfo.announceForAccessibility(actionLabel ? `${message}. ${actionLabel} available.` : message);
    const timer = setTimeout(() => onDismissRef.current?.(), actionLabel ? VISIBLE_WITH_ACTION_MS : VISIBLE_MS);
    return () => clearTimeout(timer);
  }, [message, actionLabel, opacity]);

  if (!message) return null;

  return (
    <Animated.View style={[styles.snackbar, { opacity }]} accessibilityLiveRegion="polite">
      <Text style={styles.snackbarText}>{message}</Text>
      {actionLabel && onAction && (
        <TouchableOpacity
          onPress={onAction}
          style={styles.snackbarAction}
          hitSlop={{ top: 8, bottom: 8, left: 8, right: 8 }}
          accessibilityRole="button"
          accessibilityLabel={actionLabel}
        >
          <Text style={styles.snackbarActionText}>{actionLabel}</Text>
        </TouchableOpacity>
      )}
    </Animated.View>
  );
}
