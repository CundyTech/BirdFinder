import { useCallback, useEffect, useRef } from 'react';
import { useRewardedAd, TestIds } from 'react-native-google-mobile-ads';

// TODO: swap for the real AdMob rewarded ad unit ID before release.
const AD_UNIT_ID = TestIds.REWARDED;

// Wraps the SDK's useRewardedAd hook: keeps an ad preloaded, and calls
// onEarned once the user has actually earned the reward (not just closed
// the ad). What the reward grants is left to the caller: OutOfFilmModal
// uses it to top up the Film balance.
export function useFilmRewardedAd(onEarned) {
  const { isLoaded, isClosed, isEarnedReward, load, show, error } = useRewardedAd(AD_UNIT_ID, {
    requestNonPersonalizedAdsOnly: true,
  });
  const earnedThisShowRef = useRef(false);

  useEffect(() => {
    load();
  }, [load]);

  useEffect(() => {
    if (isEarnedReward) {
      earnedThisShowRef.current = true;
    }
  }, [isEarnedReward]);

  useEffect(() => {
    if (isClosed) {
      if (earnedThisShowRef.current) {
        onEarned();
      }
      earnedThisShowRef.current = false;
      load();
    }
  }, [isClosed, onEarned, load]);

  const showAd = useCallback(() => {
    if (isLoaded) {
      show();
    }
  }, [isLoaded, show]);

  return { isLoaded, showAd, error };
}
