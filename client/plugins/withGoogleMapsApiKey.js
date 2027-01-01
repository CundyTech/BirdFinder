const { withAndroidManifest, withAppBuildGradle, AndroidConfig } = require('@expo/config-plugins');

// Google Maps on Android reads its key from a <meta-data> entry in
// AndroidManifest.xml. android/ is committed, so writing the key there
// (as Expo's android.config.googleMaps.apiKey would) puts it in git. This
// writes a ${googleMapsApiKey} placeholder instead, and Gradle fills it
// in at build time from, in order: -PEXPO_PUBLIC_GOOGLE_MAPS_API_KEY,
// the EXPO_PUBLIC_GOOGLE_MAPS_API_KEY environment variable (EAS), or
// client/.env. The JS reads the same .env variable to hide the maps when
// there's no key, since the Maps SDK crashes a screen that opens a map
// without one.
const KEY_NAME = 'EXPO_PUBLIC_GOOGLE_MAPS_API_KEY';
const META_NAME = 'com.google.android.geo.API_KEY';
const PLACEHOLDER = 'googleMapsApiKey';
const MARKER = 'birdfinderMapsKey';

const GRADLE_FUNCTION = `// Filled into AndroidManifest.xml's Maps key; see plugins/withGoogleMapsApiKey.js.
def ${MARKER}() {
    def key = findProperty('${KEY_NAME}') ?: System.getenv('${KEY_NAME}')
    if (!key) {
        def envFile = rootProject.file('../.env')
        def line = envFile.exists() ? envFile.readLines().find { it.trim().startsWith('${KEY_NAME}=') } : null
        key = line ? line.substring(line.indexOf('=') + 1).trim().replaceAll(/^["']|["']$/, '') : ''
    }
    if (!key) logger.warn('${KEY_NAME} is not set, so sighting maps are hidden. See client/.env.example.')
    return key
}
`;

function withMapsKeyPlaceholder(config) {
  return withAndroidManifest(config, (config) => {
    const application = AndroidConfig.Manifest.getMainApplicationOrThrow(config.modResults);
    AndroidConfig.Manifest.addMetaDataItemToMainApplication(application, META_NAME, `\${${PLACEHOLDER}}`);
    return config;
  });
}

function withMapsKeyGradle(config) {
  return withAppBuildGradle(config, (config) => {
    let contents = config.modResults.contents;
    if (contents.includes(MARKER)) return config;
    contents = contents.replace(/\nandroid\s*{/, (match) => `\n${GRADLE_FUNCTION}${match}`);
    contents = contents.replace(
      /defaultConfig\s*{/,
      (match) => `${match}\n        manifestPlaceholders['${PLACEHOLDER}'] = ${MARKER}()`
    );
    config.modResults.contents = contents;
    return config;
  });
}

module.exports = function withGoogleMapsApiKey(config) {
  return withMapsKeyGradle(withMapsKeyPlaceholder(config));
};
