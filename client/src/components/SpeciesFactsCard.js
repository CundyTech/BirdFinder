import React from 'react';
import { View, Text, Image, ActivityIndicator, TouchableOpacity } from 'react-native';
import { MaterialCommunityIcons } from '@expo/vector-icons';
import { useSelector } from 'react-redux';
import { useTranslation } from 'react-i18next';
import useAppStyles from '../hooks/useAppStyles';
import { useGetSpeciesInfoQuery } from '../services/birdInfoApi';
import useSpeciesRarity from '../hooks/useSpeciesRarity';
import RarityMeter from './RarityMeter';
import MigrationMap from './MigrationMap';
import { BIRD_PROFILES, MIGRATION_ROUTES, DEEP_DIVE } from '../domain/birdProfiles';
import { PERKS_ENABLED } from '../config';

// One hairline card of equal rows, UK rarity first, each a small label
// over its text, so the facts read as one list rather than a stack of
// differently styled boxes. It heads with a reference photo and the
// family, order and status. showName adds the bird's name there, for the
// identification result; a species page leaves it out, since its header
// already names the bird.
export default function SpeciesFactsCard({ speciesId, speciesName, showName = false }) {
  const { t } = useTranslation();
  const styles = useAppStyles();
  const { data: info, isLoading, isError, refetch } = useGetSpeciesInfoQuery(speciesId, {
    skip: !speciesId,
  });
  const rarity = useSpeciesRarity(speciesId);
  const deepDiveLoreUnlocked = useSelector((state) => state.rewards.deepDiveLoreUnlocked);

  if (!speciesName) return null;

  // The name and the bundled profile (fun fact, prey, migration, lore)
  // ship with the app, so the card always shows them, offline included.
  // Only the photo, scientific name and family/order/status come from
  // iNaturalist; those fill in when they arrive, and a notice in their
  // place says when they couldn't be fetched.
  const stats = !info ? [] : [
    info.family && { key: 'family', label: t('components.speciesFactsCard.family'), value: info.family },
    info.order && { key: 'order', label: t('components.speciesFactsCard.order'), value: info.order },
    info.conservationStatus && {
      key: 'status',
      label: t('components.speciesFactsCard.conservationStatus'),
      value: info.conservationStatus,
      isStatus: true,
    },
  ].filter(Boolean);

  const profile = BIRD_PROFILES[speciesId];
  const migrationRoute = MIGRATION_ROUTES[speciesId];
  const deepDive = DEEP_DIVE[speciesId];

  const photo = info?.photoUrl ? (
    <Image
      source={{ uri: info.photoUrl }}
      style={styles.factsCardImage}
      accessible
      accessibilityLabel={t('components.speciesFactsCard.referencePhoto', { name: info?.commonName || speciesName })}
    />
  ) : (
    <View style={[styles.factsCardImage, styles.factsCardImagePlaceholder]}>
      {isLoading ? (
        <ActivityIndicator size="small" color={styles.PALETTE.primary} />
      ) : (
        <MaterialCommunityIcons name="bird" size={28} color={styles.PALETTE.mutedText} />
      )}
    </View>
  );

  const loadNotices = (
    <>
      {isLoading && (
        <View style={styles.factsNotice}>
          <ActivityIndicator size="small" color={styles.PALETTE.mutedText} />
          <Text style={styles.factsNoticeText}>{t('components.speciesFactsCard.loadingFacts')}</Text>
        </View>
      )}

      {isError && !info && (
        <View style={styles.factsNotice}>
          <MaterialCommunityIcons name="wifi-off" size={14} color={styles.PALETTE.mutedText} />
          <Text style={styles.factsNoticeText}>{t('components.speciesFactsCard.loadError')}</Text>
          <TouchableOpacity
            onPress={() => refetch()}
            hitSlop={{ top: 12, bottom: 12, left: 12, right: 12 }}
            accessibilityRole="button"
            accessibilityLabel={t('components.speciesFactsCard.retryAccessibilityLabel')}
          >
            <Text style={styles.referenceErrorRetry}>{t('common.retry')}</Text>
          </TouchableOpacity>
        </View>
      )}
    </>
  );

  const row = (key, label, body) => (
    <View key={key} style={styles.aboutRow}>
      <Text style={styles.aboutRowLabel}>{label}</Text>
      {typeof body === 'string' ? <Text style={styles.aboutRowText}>{body}</Text> : body}
    </View>
  );

  return (
    <View style={styles.aboutCard}>
      <View style={[styles.aboutReferenceRow, showName && styles.aboutReferenceRowNamed]}>
        {photo}
        <View style={styles.aboutReferenceStats}>
          {showName && (
            <View style={styles.aboutNameBlock}>
              <Text style={styles.aboutName} accessibilityRole="header">
                {info?.commonName || speciesName}
              </Text>
              {info?.scientificName ? <Text style={styles.aboutSciName}>{info.scientificName}</Text> : null}
            </View>
          )}
          {stats.map((stat) => (
            <View key={stat.key} style={styles.aboutStat}>
              <Text style={styles.aboutStatLabel}>{stat.label}</Text>
              <Text style={[styles.aboutStatValue, stat.isStatus && styles.referenceStatStatus]} numberOfLines={1}>
                {stat.value}
              </Text>
            </View>
          ))}
          {loadNotices}
        </View>
      </View>
      {rarity &&
        row(
          'rarity',
          t('components.rarityMeter.ukRarity'),
          <RarityMeter rarity={rarity} showLabel={false} style={styles.aboutRarityMeter} />
        )}
      {profile?.fact && row('fact', t('components.speciesFactsCard.didYouKnow'), profile.fact)}
      {profile && row('eats', t('components.speciesFactsCard.eats'), profile.prey)}
      {profile && row('eatenBy', t('components.speciesFactsCard.eatenBy'), profile.predators)}
      {row(
        'migration',
        t('components.speciesFactsCard.migration'),
        migrationRoute ? (
          <MigrationMap breeding={migrationRoute.breeding} wintering={migrationRoute.wintering} bare />
        ) : (
          t('components.speciesFactsCard.residentAllYear')
        )
      )}
      {PERKS_ENABLED && deepDiveLoreUnlocked && deepDive && row('deepDive', t('components.speciesFactsCard.deepDive'), deepDive)}
    </View>
  );
}
