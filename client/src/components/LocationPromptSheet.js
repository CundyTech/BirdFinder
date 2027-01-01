import React from 'react';
import { View, Text, TouchableOpacity } from 'react-native';
import { MaterialCommunityIcons } from '@expo/vector-icons';
import { useTranslation } from 'react-i18next';
import BottomSheet from './BottomSheet';
import useAppStyles from '../hooks/useAppStyles';

// Asked once, after a sighting has been saved and its Undo has gone:
// never before the camera opens, because a bird won't wait for a dialog.
// Android's own permission dialog follows only if the person agrees here.
export default function LocationPromptSheet({ visible, onAllow, onNotNow }) {
  const { t } = useTranslation();
  const styles = useAppStyles();

  return (
    <BottomSheet visible={visible} onClose={onNotNow}>
      <View style={styles.locationPromptIcon}>
        <MaterialCommunityIcons name="map-marker-outline" size={30} color={styles.PALETTE.primaryText} />
      </View>
      <Text style={styles.filmModalTitle} accessibilityRole="header">
        {t('modals.locationPrompt.title')}
      </Text>
      <Text style={styles.locationPromptBody}>{t('modals.locationPrompt.body')}</Text>
      <Text style={styles.locationPromptBody}>{t('modals.locationPrompt.privacy')}</Text>
      <TouchableOpacity style={styles.locationPromptPrimary} onPress={onAllow} accessibilityRole="button">
        <Text style={styles.resultActionText}>{t('modals.locationPrompt.allow')}</Text>
      </TouchableOpacity>
      <TouchableOpacity style={styles.locationPromptSecondary} onPress={onNotNow} accessibilityRole="button">
        <Text style={styles.resultActionTextSecondary}>{t('modals.locationPrompt.notNow')}</Text>
      </TouchableOpacity>
      <Text style={styles.locationPromptFootnote}>{t('modals.locationPrompt.footnote')}</Text>
    </BottomSheet>
  );
}
