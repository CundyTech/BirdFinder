import React, { forwardRef, useMemo } from 'react';
import MapView, { Marker, PROVIDER_GOOGLE } from 'react-native-maps';
import useAppStyles from '../hooks/useAppStyles';
import useResolvedTheme from '../hooks/useResolvedTheme';
import { hasLocation, regionForLocations, cameraForRegion } from '../domain/sightingLocation';
import { DARK_MAP_STYLE, LIGHT_MAP_STYLE } from './mapStyle';

// A Google map with one pin per located sighting. `lite` draws a still
// image of the map (Android's lite mode): cheap enough to sit in a
// scrolling page, and it can't be dragged, so the page still scrolls.
// The full-screen map is interactive and highlights `selectedId`.
//
// Cost guard: no mapId prop, ever (see mapStyle.js).
const SightingMap = forwardRef(function SightingMap({ sightings, lite = false, selectedId = null, onSelectSighting, style }, ref) {
  const styles = useAppStyles();
  const theme = useResolvedTheme();
  const located = useMemo(() => sightings.filter(hasLocation), [sightings]);
  const region = useMemo(() => regionForLocations(located.map((s) => s.location)), [located]);

  if (!region) return null;

  return (
    <MapView
      ref={ref}
      provider={PROVIDER_GOOGLE}
      style={style}
      initialRegion={lite ? undefined : region}
      initialCamera={lite ? cameraForRegion(region) : undefined}
      customMapStyle={theme === 'light' ? LIGHT_MAP_STYLE : DARK_MAP_STYLE}
      liteMode={lite}
      toolbarEnabled={false}
      showsPointsOfInterest={false}
      rotateEnabled={false}
      pitchEnabled={false}
      scrollEnabled={!lite}
      zoomEnabled={!lite}
      moveOnMarkerPress={false}
      importantForAccessibility={lite ? 'no-hide-descendants' : 'auto'}
    >
      {located.map((sighting) => (
        <Marker
          key={sighting.id}
          identifier={sighting.id}
          coordinate={{ latitude: sighting.location.latitude, longitude: sighting.location.longitude }}
          pinColor={sighting.id === selectedId ? styles.PALETTE.accent : styles.PALETTE.primary}
          onPress={onSelectSighting ? () => onSelectSighting(sighting.id) : undefined}
          tracksViewChanges={false}
        />
      ))}
    </MapView>
  );
});

export default SightingMap;
