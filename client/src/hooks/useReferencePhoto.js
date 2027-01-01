import { useState } from 'react';
import { useGetSpeciesInfoQuery } from '../services/birdInfoApi';
import { referencePhoto } from '../domain/referencePhotos';

// The reference photo to show for a species, and its credit:
//   kind 'online'  - iNaturalist's photo (already limited to CC0 / CC BY)
//   kind 'loading' - still fetching, with no bundled photo to show instead
//   kind 'bundled' - the photo shipped with the app: offline, or the
//                    online one has no showable licence or failed to load
//   kind null      - nothing to show
// source is an Image source; creator and licence fill the credit line;
// onError goes on the Image so a broken online photo falls back.
// currentData (not data), so a new species never shows the previous
// species' photo while its own loads.
export default function useReferencePhoto(speciesId) {
  const { currentData: info, isFetching } = useGetSpeciesInfoQuery(speciesId, { skip: !speciesId });
  const [failedUrl, setFailedUrl] = useState(null);
  const bundled = referencePhoto(speciesId);
  const onlineUrl = info?.photoUrl && info.photoUrl !== failedUrl ? info.photoUrl : null;

  if (onlineUrl) {
    return {
      kind: 'online',
      source: { uri: onlineUrl },
      creator: info.photoCredit?.creator || '',
      licence: info.photoCredit?.licence || '',
      onError: () => setFailedUrl(onlineUrl),
    };
  }
  if (isFetching && !info) return { kind: 'loading' };
  if (bundled) return { kind: 'bundled', ...bundled };
  return { kind: null };
}
