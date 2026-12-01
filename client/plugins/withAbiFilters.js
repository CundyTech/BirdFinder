const { withAppBuildGradle } = require('@expo/config-plugins');

// onnxruntime-android ships native libraries for four CPU architectures,
// and without a filter Gradle packages all of them: x86 and x86_64 alone
// were half of a 230 MB release APK. Only emulators use those two, so the
// default keeps the ARM architectures real phones use. To build for an
// x86_64 emulator, pass -PbirdfinderAbis=x86_64 (comma-separated for more).
const MARKER = 'birdfinderAbis';
const DEFAULT_ABIS = 'armeabi-v7a,arm64-v8a';

module.exports = function withAbiFilters(config) {
  return withAppBuildGradle(config, (config) => {
    if (config.modResults.contents.includes(MARKER)) {
      return config;
    }
    config.modResults.contents = config.modResults.contents.replace(
      /defaultConfig\s*{/,
      (match) =>
        `${match}\n        ndk {\n            abiFilters(*((findProperty('${MARKER}') ?: '${DEFAULT_ABIS}').split(',')))\n        }`
    );
    return config;
  });
};
