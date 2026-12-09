import React, { useState } from 'react';
import { View, Text, Image, TouchableOpacity, useWindowDimensions } from 'react-native';
import { useSelector } from 'react-redux';
import { selectUnlimitedFilm } from '../store/settingsSlice';
import { MaterialCommunityIcons } from '@expo/vector-icons';
import { useTranslation } from 'react-i18next';
import useAppStyles from '../hooks/useAppStyles';
import { getFrame } from '../domain/frames';
import { PERKS_ENABLED } from '../config';
import PerksModal from './PerksModal';
import BadgeInfoSheet from './BadgeInfoSheet';

// Font scale at which the header's badges move under the subtitle, and the
// window width (dp) below which they always do.
const STACK_FONT_SCALE = 1.2;
const STACK_MAX_WIDTH = 360;
const MODAL_HANDOFF_MS = 220;
// The badges are ~28dp tall; this takes their touch area to 48dp.
const BADGE_HIT_SLOP = { top: 10, bottom: 10, left: 4, right: 4 };

export default function Header({ onOpenSettings }) {
  const { t } = useTranslation();
  const styles = useAppStyles();
  const filmBalance = useSelector((state) => state.film.balance);
  const unlockedForever = useSelector(selectUnlimitedFilm);
  const currentStreak = useSelector((state) => state.streak.currentStreak);
  const equippedFrameId = useSelector((state) => state.rewards.equippedFrameId);
  const [showPerks, setShowPerks] = useState(false);
  const [showBadgeInfo, setShowBadgeInfo] = useState(false);
  const openPerksFromInfo = () => {
    setShowBadgeInfo(false);
    // Let the info sheet finish closing before the Perks modal opens, so
    // Android doesn't stack the two.
    setTimeout(() => setShowPerks(true), MODAL_HANDOFF_MS);
  };

  const equippedFrame = PERKS_ENABLED ? getFrame(equippedFrameId) : null;

  // One row normally: logo, name, status badges, settings. With a large
  // system font or a narrow screen that row can't hold the name, so the
  // badges move under the subtitle and the name keeps the full width,
  // rather than shrinking any text the user asked to be bigger.
  const { width, fontScale } = useWindowDimensions();
  const stacked = fontScale >= STACK_FONT_SCALE || width < STACK_MAX_WIDTH;

  const badges = (
    <View style={[styles.headerBadges, stacked && styles.headerBadgesStacked]}>
      {PERKS_ENABLED && currentStreak > 0 && (
        <TouchableOpacity
          style={styles.streakBadge}
          onPress={() => setShowBadgeInfo(true)}
          activeOpacity={0.7}
          hitSlop={BADGE_HIT_SLOP}
          accessibilityRole="button"
          accessibilityLabel={t('components.header.streak', { count: currentStreak })}
          accessibilityHint={t('components.header.badgeHint')}
        >
          <MaterialCommunityIcons name="fire" size={14} color={styles.PALETTE.dangerText} />
          <Text style={styles.streakBadgeText}>{currentStreak}</Text>
        </TouchableOpacity>
      )}
      <TouchableOpacity
        style={styles.filmBadge}
        onPress={() => setShowBadgeInfo(true)}
        activeOpacity={0.7}
        hitSlop={BADGE_HIT_SLOP}
        accessibilityRole="button"
        accessibilityHint={t('components.header.badgeHint')}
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
      </TouchableOpacity>
    </View>
  );

  return (
    <View style={styles.header}>
      <View style={[styles.brandRow, stacked && styles.brandRowStacked]}>
        <TouchableOpacity
          onPress={() => setShowPerks(true)}
          disabled={!PERKS_ENABLED}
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

      {PERKS_ENABLED && <PerksModal visible={showPerks} onClose={() => setShowPerks(false)} />}
      <BadgeInfoSheet visible={showBadgeInfo} onClose={() => setShowBadgeInfo(false)} onOpenPerks={openPerksFromInfo} />
    </View>
  );
}
