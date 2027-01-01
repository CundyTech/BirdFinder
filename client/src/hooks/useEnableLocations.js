import { useCallback } from 'react';
import { Alert, Linking } from 'react-native';
import { useDispatch } from 'react-redux';
import { useTranslation } from 'react-i18next';
import { getLocationPermission, requestLocationPermission } from '../services/locationService';
import { setSaveLocations } from '../store/settingsSlice';

// Turns location saving on: asks Android for "while using the app" access
// if needed and only switches the setting on once it's granted. When
// Android won't ask again (denied twice, or "Don't allow" with "Don't ask
// again"), points the person to the app's system settings instead.
// Resolves to whether locations will now be saved.
export default function useEnableLocations() {
  const dispatch = useDispatch();
  const { t } = useTranslation();

  return useCallback(async () => {
    try {
      let permission = await getLocationPermission();
      if (permission.status !== 'granted' && permission.canAskAgain !== false) {
        permission = await requestLocationPermission();
      }
      if (permission.status === 'granted') {
        await dispatch(setSaveLocations(true));
        return true;
      }
      if (permission.canAskAgain === false) {
        Alert.alert(t('modals.locationPrompt.accessNeededTitle'), t('modals.locationPrompt.accessNeededMessage'), [
          { text: t('common.cancel'), style: 'cancel' },
          { text: t('home.openSettings'), onPress: () => Linking.openSettings() },
        ]);
      }
      return false;
    } catch (err) {
      console.warn('Could not turn on location saving:', err?.message || err);
      return false;
    }
  }, [dispatch, t]);
}
