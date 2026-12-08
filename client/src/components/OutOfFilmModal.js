import React from 'react';
import { View, Text, TouchableOpacity } from 'react-native';
import BottomSheet from './BottomSheet';
import { MaterialCommunityIcons } from '@expo/vector-icons';
import { useDispatch } from 'react-redux';
import { useTranslation } from 'react-i18next';
import useAppStyles from '../hooks/useAppStyles';
import { useFilmRewardedAd } from '../hooks/useFilmRewardedAd';
import { usePurchases } from '../hooks/usePurchases';
import { grantAdReward, DAILY_REFILL_AMOUNT, AD_DAILY_CAP } from '../store/filmSlice';
import { PERKS_ENABLED } from '../config';

export default function OutOfFilmModal({ visible, onClose, rerollTokens = 0, onUseReroll, canWatchAd = true }) {
  const { t } = useTranslation();
  const styles = useAppStyles();
  const dispatch = useDispatch();
  const { isLoaded: adLoaded, showAd, retryLoad, error: adError } = useFilmRewardedAd(() => dispatch(grantAdReward()));

  const handleAdPress = () => {
    if (adError) retryLoad();
    else showAd();
  };

  return (
    <BottomSheet visible={visible} onClose={onClose}>
      <Text style={styles.filmModalTitle}>{t('modals.outOfFilm.title')}</Text>
      <Text style={styles.filmModalSubtitle}>{t('modals.outOfFilm.subtitle', { count: DAILY_REFILL_AMOUNT })}</Text>

      {PERKS_ENABLED && rerollTokens > 0 && (
        <TouchableOpacity style={styles.filmModalOption} onPress={onUseReroll} activeOpacity={0.85} accessibilityRole="button">
          <View style={[styles.filmModalOptionIcon, { backgroundColor: styles.PALETTE.primaryTint }]}>
            <MaterialCommunityIcons name="dice-multiple-outline" size={22} color={styles.PALETTE.primaryText} />
          </View>
          <View style={styles.filmModalOptionText}>
            <Text style={styles.filmModalOptionTitle}>{t('modals.outOfFilm.useReroll')}</Text>
            <Text style={styles.filmModalOptionSub}>
              {t('modals.outOfFilm.rerollTokensAvailable', { count: rerollTokens })}
            </Text>
          </View>
        </TouchableOpacity>
      )}

      {canWatchAd ? <TouchableOpacity
        style={[styles.filmModalOption, !adLoaded && !adError && styles.filmModalOptionDisabled]}
        onPress={handleAdPress}
        disabled={!adLoaded && !adError}
        accessibilityRole="button"
        accessibilityState={{ disabled: !adLoaded && !adError, busy: !adLoaded && !adError }}
        activeOpacity={0.85}
      >
        <View style={[styles.filmModalOptionIcon, { backgroundColor: styles.PALETTE.primaryTint }]}>
          <MaterialCommunityIcons name="play-circle-outline" size={22} color={styles.PALETTE.primaryText} />
        </View>
        <View style={styles.filmModalOptionText}>
          <Text style={styles.filmModalOptionTitle}>{t('modals.outOfFilm.watchAd')}</Text>
          <Text style={styles.filmModalOptionSub}>
            {adError
              ? t('modals.outOfFilm.adLoadFailed')
              : adLoaded
                ? t('modals.outOfFilm.adFreeFilm')
                : t('common.loadingAd')}
          </Text>
        </View>
      </TouchableOpacity> : (
        <Text style={styles.filmModalOptionSub}>{t('modals.outOfFilm.adLimitReached', { count: AD_DAILY_CAP })}</Text>
      )}

      {PERKS_ENABLED && <UnlimitedPurchaseOption styles={styles} t={t} />}

      <TouchableOpacity style={styles.filmModalClose} onPress={onClose} accessibilityRole="button">
        <Text style={styles.filmModalCloseText}>{t('modals.outOfFilm.maybeLater')}</Text>
      </TouchableOpacity>
    </BottomSheet>
  );
}

function UnlimitedPurchaseOption({ styles, t }) {
  const { product, purchasing, purchaseUnlock } = usePurchases();

  return (
    <TouchableOpacity
      style={[styles.filmModalOption, purchasing && styles.filmModalOptionDisabled]}
      onPress={purchaseUnlock}
      disabled={purchasing}
      accessibilityRole="button"
      accessibilityState={{ disabled: purchasing, busy: purchasing }}
      activeOpacity={0.85}
    >
      <View style={[styles.filmModalOptionIcon, { backgroundColor: styles.PALETTE.accentTint }]}>
        <MaterialCommunityIcons name="infinity" size={22} color={styles.PALETTE.accentText} />
      </View>
      <View style={styles.filmModalOptionText}>
        <Text style={styles.filmModalOptionTitle}>{t('modals.outOfFilm.unlockUnlimited')}</Text>
        <Text style={styles.filmModalOptionSub}>
          {purchasing
            ? t('modals.outOfFilm.processing')
            : t('modals.outOfFilm.unlockSub', { price: product?.localizedPrice ? ` — ${product.localizedPrice}` : '' })}
        </Text>
      </View>
    </TouchableOpacity>
  );
}
