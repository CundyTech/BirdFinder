import { useCallback, useEffect, useRef, useState } from 'react';
import mobileAds, { useRewardedAd, TestIds } from 'react-native-google-mobile-ads';

// TODO: swap for the real AdMob rewarded ad unit ID before release.
const AD_UNIT_ID = TestIds.REWARDED;
let initializationPromise;

function initializeAds() {
  if (!initializationPromise) {
    initializationPromise = mobileAds().initialize().catch((error) => {
      initializationPromise = null;
      throw error;
    });
  }
  return initializationPromise;
}

// Wraps the SDK's useRewardedAd hook: keeps an ad preloaded, and calls
// onEarned once the user has actually earned the reward (not just closed
// the ad). What the reward grants is left to the caller: OutOfFilmModal
// uses it to top up the Film balance.
export function useFilmRewardedAd(onEarned) {
  const { isLoaded, isClosed, isEarnedReward, load, show, error: adError } = useRewardedAd(AD_UNIT_ID, {
    requestNonPersonalizedAdsOnly: true,
  });
  const earnedThisShowRef = useRef(false);
  const onEarnedRef = useRef(onEarned);
  const [initializationError, setInitializationError] = useState(null);
  onEarnedRef.current = onEarned;

  useEffect(() => {
    let active = true;
    initializeAds()
      .then(() => {
        if (active) {
          setInitializationError(null);
          load();
        }
      })
      .catch((error) => {
        if (active) setInitializationError(error);
      });
    return () => {
      active = false;
    };
  }, [load]);

  useEffect(() => {
    if (isEarnedReward) {
      earnedThisShowRef.current = true;
    }
  }, [isEarnedReward]);

  useEffect(() => {
    if (isClosed) {
      if (earnedThisShowRef.current) {
        onEarnedRef.current();
      }
      earnedThisShowRef.current = false;
      load();
    }
  }, [isClosed, load]);

  const showAd = useCallback(() => {
    if (isLoaded) {
      show();
    }
  }, [isLoaded, show]);

  const retryLoad = useCallback(() => {
    setInitializationError(null);
    initializeAds()
      .then(load)
      .catch(setInitializationError);
  }, [load]);

  return { isLoaded, showAd, retryLoad, error: adError || initializationError };
}
