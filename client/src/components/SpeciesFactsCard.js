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

// Two layouts over the same facts. 'card' (the identification result)
// leads with the bird's photo, name and rarity. 'sections' (a species
// page, whose header already names the bird) is one hairline card of
// equal rows, UK rarity first, each a small label over its text, so the
// facts read as one list rather than a stack of differently styled boxes.
export default function SpeciesFactsCard({ speciesId, speciesName, variant = 'card' }) {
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

  if (variant === 'sections') {
    const row = (key, label, body) => (
      <View key={key} style={styles.aboutRow}>
        <Text style={styles.aboutRowLabel}>{label}</Text>
        {typeof body === 'string' ? <Text style={styles.aboutRowText}>{body}</Text> : body}
      </View>
    );
    return (
      <View style={styles.aboutCard}>
        <View style={styles.aboutReferenceRow}>
          {photo}
          <View style={styles.aboutReferenceStats}>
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

  return (
    <View style={styles.factsCard}>
      <View style={styles.factsCardTopRow}>
        {photo}
        <View style={styles.factsCardHeaderText}>
          <Text style={styles.factsCardName} accessibilityRole="header">{info?.commonName || speciesName}</Text>
          {info?.scientificName && <Text style={styles.factsCardSciName}>{info.scientificName}</Text>}
        </View>
      </View>

      <RarityMeter rarity={rarity} />

      {loadNotices}

      {stats.length > 0 && (
        <View style={styles.referenceStatsGrid}>
          {stats.map((stat, i) => (
            <View
              key={stat.key}
              style={[styles.referenceStatItem, i === stats.length - 1 && styles.referenceStatItemLast]}
            >
              <Text style={styles.referenceStatLabel}>{stat.label}</Text>
              <Text style={[styles.referenceStatValue, stat.isStatus && styles.referenceStatStatus]}>
                {stat.value}
              </Text>
            </View>
          ))}
        </View>
      )}

      {profile?.fact && (
        <View style={styles.funFactBox}>
          <Text style={styles.funFactLabel}>{t('components.speciesFactsCard.didYouKnow')}</Text>
          <Text style={styles.funFactText}>{profile.fact}</Text>
        </View>
      )}

      {profile && (
        <View style={styles.preyPredatorRow}>
          <View style={styles.preyPredatorItem}>
            <View style={styles.preyPredatorLabelRow}>
              <MaterialCommunityIcons name="leaf" size={13} color={styles.PALETTE.mutedText} />
              <Text style={styles.preyPredatorLabel}>{t('components.speciesFactsCard.eats')}</Text>
            </View>
            <Text style={styles.preyPredatorValue}>{profile.prey}</Text>
          </View>
          <View style={styles.preyPredatorItem}>
            <View style={styles.preyPredatorLabelRow}>
              <MaterialCommunityIcons name="paw" size={13} color={styles.PALETTE.mutedText} />
              <Text style={styles.preyPredatorLabel}>{t('components.speciesFactsCard.eatenBy')}</Text>
            </View>
            <Text style={styles.preyPredatorValue}>{profile.predators}</Text>
          </View>
        </View>
      )}

      <View style={styles.migrationSection}>
        <Text style={styles.migrationSectionTitle}>{t('components.speciesFactsCard.migration')}</Text>
        {migrationRoute ? (
          <MigrationMap breeding={migrationRoute.breeding} wintering={migrationRoute.wintering} />
        ) : (
          <Text style={styles.migrationResidentText}>{t('components.speciesFactsCard.residentAllYear')}</Text>
        )}
      </View>

      {PERKS_ENABLED && deepDiveLoreUnlocked && deepDive && (
        <View style={styles.deepDiveBox}>
          <View style={styles.deepDiveLabelRow}>
            <MaterialCommunityIcons name="book-open-page-variant" size={13} color={styles.PALETTE.primaryText} />
            <Text style={styles.deepDiveLabel}>{t('components.speciesFactsCard.deepDive')}</Text>
          </View>
          <Text style={styles.deepDiveText}>{deepDive}</Text>
        </View>
      )}
    </View>
  );
}
