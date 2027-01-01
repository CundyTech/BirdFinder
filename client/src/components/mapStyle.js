// Google map styling to match the app's dark field-guide theme.
//
// Cost guard: this is passed to react-native-maps as customMapStyle (JSON
// styling). Don't replace it with a cloud-styled map ID. The Maps SDK for
// Android is free without a map ID, but maps loaded with one are billed
// per load like the JavaScript API.
export const DARK_MAP_STYLE = [
  { elementType: 'geometry', stylers: [{ color: '#161c26' }] },
  { elementType: 'labels.icon', stylers: [{ visibility: 'off' }] },
  { elementType: 'labels.text.fill', stylers: [{ color: '#9aa6b2' }] },
  { elementType: 'labels.text.stroke', stylers: [{ color: '#0e1116' }] },
  { featureType: 'administrative', elementType: 'geometry', stylers: [{ color: '#2c3645' }] },
  { featureType: 'poi', stylers: [{ visibility: 'off' }] },
  { featureType: 'poi.park', stylers: [{ visibility: 'on' }] },
  { featureType: 'poi.park', elementType: 'geometry', stylers: [{ color: '#1a2e24' }] },
  { featureType: 'poi.park', elementType: 'labels.text.fill', stylers: [{ color: '#6f8f7e' }] },
  { featureType: 'road', elementType: 'geometry', stylers: [{ color: '#2c3645' }] },
  { featureType: 'road', elementType: 'geometry.stroke', stylers: [{ color: '#1b2430' }] },
  { featureType: 'road.local', elementType: 'geometry', stylers: [{ color: '#222b37' }] },
  { featureType: 'road', elementType: 'labels.text.fill', stylers: [{ color: '#7d8995' }] },
  { featureType: 'transit', stylers: [{ visibility: 'off' }] },
  { featureType: 'water', elementType: 'geometry', stylers: [{ color: '#1c3346' }] },
  { featureType: 'water', elementType: 'labels.text.fill', stylers: [{ color: '#6f8aa6' }] },
];

// The light theme keeps Google's default look, with shops and other
// points of interest hidden so the sighting pins stand out.
export const LIGHT_MAP_STYLE = [
  { featureType: 'poi', stylers: [{ visibility: 'off' }] },
  { featureType: 'poi.park', stylers: [{ visibility: 'on' }] },
  { featureType: 'transit', stylers: [{ visibility: 'off' }] },
];
