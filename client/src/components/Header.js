import React, { useState } from 'react';
import { View, Text, Image, TouchableOpacity, useWindowDimensions } from 'react-native';
import { useSelector } from 'react-redux';
import { MaterialCommunityIcons } from '@expo/vector-icons';
import { useTranslation } from 'react-i18next';
import useAppStyles from '../hooks/useAppStyles';
import { getFrame } from '../domain/frames';
import PerksModal from './PerksModal';

// Font scale at which the header's badges move under the subtitle, and the
// window width (dp) below which they always do.
const STACK_FONT_SCALE = 1.2;
const STACK_MAX_WIDTH = 360;

export default function Header({ onOpenSettings }) {
  const { t } = useTranslation();
  const styles = useAppStyles();
  const filmBalance = useSelector((state) => state.film.balance);
  const unlockedForever = useSelector((state) => state.premium.unlockedForever);
  const currentStreak = useSelector((state) => state.streak.currentStreak);
  const equippedFrameId = useSelector((state) => state.rewards.equippedFrameId);
  const [showPerks, setShowPerks] = useState(false);

  const equippedFrame = getFrame(equippedFrameId);

  // One row normally: logo, name, status badges, settings. With a large
  // system font or a narrow screen that row can't hold the name, so the
  // badges move under the subtitle and the name keeps the full width,
  // rather than shrinking any text the user asked to be bigger.
  const { width, fontScale } = useWindowDimensions();
  const stacked = fontScale >= STACK_FONT_SCALE || width < STACK_MAX_WIDTH;

  const badges = (
    <View style={[styles.headerBadges, stacked && styles.headerBadgesStacked]}>
      {currentStreak > 0 && (
        <View
          style={styles.streakBadge}
          accessible
          accessibilityLabel={t('components.header.streak', { count: currentStreak })}
        >
          <MaterialCommunityIcons name="fire" size={14} color={styles.PALETTE.dangerText} />
          <Text style={styles.streakBadgeText}>{currentStreak}</Text>
        </View>
      )}
      <View
        style={styles.filmBadge}
        accessible
        accessibilityLabel={
          unlockedForever
            ? t('components.header.filmUnlimited')
            : t('components.header.filmBalance', { count: filmBalance })
        }
      >
        <MaterialCommunityIcons name="filmstrip" size={14} color={styles.PALETTE.accentText} />
        {unlockedForever ? (
          <MaterialCommunityIcons name="infinity" size={14} color={styles.PALETTE.accentText} />
        ) : (
          <Text style={styles.filmBadgeText}>{filmBalance}</Text>
        )}
      </View>
    </View>
  );

  return (
    <View style={styles.header}>
      <View style={[styles.brandRow, stacked && styles.brandRowStacked]}>
        <TouchableOpacity
          onPress={() => setShowPerks(true)}
          activeOpacity={0.8}
          accessibilityRole="button"
          accessibilityLabel={
            equippedFrame
              ? t('components.header.frameAccessibilityLabel', { frameLabel: equippedFrame.label })
              : t('components.header.viewPerks')
          }
        >
          <View
            style={[
              styles.logoMarkFrame,
              equippedFrame && { borderColor: equippedFrame.ringColor, backgroundColor: `${equippedFrame.ringColor}33` },
            ]}
          >
            <View style={styles.logoMark}>
              <Image source={require('../../assets/icon.png')} style={styles.logoMarkImage} />
            </View>
            {equippedFrame && (
              <View style={[styles.logoMarkBadge, { backgroundColor: equippedFrame.ringColor }]}>
                <MaterialCommunityIcons name={equippedFrame.icon} size={11} color="#0e1116" />
              </View>
            )}
          </View>
        </TouchableOpacity>
        <View style={styles.brandTextWrap}>
          <Text style={styles.brandTitle}>{t('components.header.brandTitle')}</Text>
          <Text style={styles.brandSubtitle}>{t('components.header.brandSubtitle')}</Text>
          {stacked && badges}
        </View>
        {!stacked && badges}
        <TouchableOpacity
          onPress={onOpenSettings}
          activeOpacity={0.7}
          accessibilityRole="button"
          accessibilityLabel={t('components.header.openSettings')}
          style={styles.settingsButton}
        >
          <MaterialCommunityIcons name="cog-outline" size={20} color={styles.PALETTE.mutedText} />
        </TouchableOpacity>
      </View>

      <PerksModal visible={showPerks} onClose={() => setShowPerks(false)} />
    </View>
  );
}
