import React, { useEffect, useRef, useState } from 'react';
import { SafeAreaView, ScrollView, View, Text, TouchableOpacity, Alert, Linking, BackHandler } from 'react-native';
import * as ImagePicker from 'expo-image-picker';
import { MaterialCommunityIcons } from '@expo/vector-icons';
import { useDispatch, useSelector } from 'react-redux';
import { useTranslation } from 'react-i18next';
import useAppStyles from '../hooks/useAppStyles';
import { MIN_LOADING_DURATION_MS, PERKS_ENABLED } from '../config';
import i18n from '../i18n';
import { predictBirdOnDevice, warmLocalInference } from '../services/localInference';
import { recordSighting, deleteSighting, attachSightingLocation } from '../store/lifeListSlice';
import { getTopPredictions, isLowConfidence, isUnrecognized, resultBand } from '../domain/prediction';
import { photoTakenAt, isSameLocalDay } from '../domain/photoDate';
import { photoLocation } from '../domain/sightingLocation';
import { getSightingPosition } from '../services/locationService';
import { formatSpeciesName, SPECIES_COUNT } from '../domain/species';
import { AD_DAILY_CAP, spendFilm } from '../store/filmSlice';
import { recordActivity } from '../store/streakSlice';
import { spendReroll } from '../store/rewardsSlice';
import { selectUnlimitedFilm, markLocationPromptSeen } from '../store/settingsSlice';
import useEnableLocations from '../hooks/useEnableLocations';
import useTrophyCategories from '../hooks/useTrophyCategories';

import Header from '../components/Header';
import ImageCard from '../components/ImageCard';
import Snackbar from '../components/Snackbar';
import LoadingCard from '../components/LoadingCard';
import ResultCard from '../components/ResultCard';
import DebugScoresPanel from '../components/DebugScoresPanel';
import { logIdentification, setIdentificationOutcome } from '../services/identificationLog';
import { initialBand } from '../domain/identificationStats';
import BirdPatternBackground from '../components/BirdPatternBackground';
import OutOfFilmModal from '../components/OutOfFilmModal';
import LocationPromptSheet from '../components/LocationPromptSheet';

export default function HomeScreen({ onOpenLifeList, onOpenTrophies, onOpenSettings }) {
    const { t } = useTranslation();
    const styles = useAppStyles();
    const [imageUri, setImageUri] = useState(null);
    const [result, setResult] = useState(null);
    const [loading, setLoading] = useState(false);
    const [resultViewportWidth, setResultViewportWidth] = useState(0);
    const [resultViewportHeight, setResultViewportHeight] = useState(0);
    const [error, setError] = useState(null);
    const [showOutOfFilm, setShowOutOfFilm] = useState(false);
    // The sighting this result was saved as ({ id, speciesId }), or null
    // while unsaved: before the swipe matcher is answered, after Undo, or
    // after "Choose again".
    const [savedSighting, setSavedSightingState] = useState(null);
    const savedSightingRef = useRef(null);
    const setSavedSighting = (value) => {
        savedSightingRef.current = value;
        setSavedSightingState(value);
    };
    const [snackbar, setSnackbar] = useState(null);
    const savingRef = useRef(false);
    // Debug builds log every identification and what was chosen from it
    // (Settings > Debug shows the totals). This is the current one's id.
    const debugLogIdRef = useRef(null);
    // When the photo being identified was taken: null for a camera photo
    // (taken now), or the gallery photo's own date. Kept for the whole
    // result so Retry and a later swipe-matcher pick use it too.
    const photoTakenAtRef = useRef(null);
    // Which way an identification was started, so the Out of Film reroll
    // carries on the same way.
    const pendingSourceRef = useRef('camera');
    // Where the photo being identified was taken, kept for the whole
    // result like photoTakenAtRef. A gallery photo's comes from its GPS
    // data (null if it has none). A camera photo's is the phone's position
    // when the camera came back: a request started then, resolving to a
    // location or null, so identification never waits for a GPS fix.
    const photoSourceRef = useRef('camera');
    const photoLocationRef = useRef(null);
    const devicePositionRef = useRef(null);
    // Set when a save has qualified for the one-time location prompt; the
    // prompt opens once that save's snackbar (and its Undo) has gone.
    const locationPromptDueRef = useRef(false);
    const [showLocationPrompt, setShowLocationPrompt] = useState(false);
    const enableLocations = useEnableLocations();

    const dispatch = useDispatch();
    const sightings = useSelector((state) => state.lifeList.sightings);
    const sightingsCount = sightings.length;
    // Read inside async save handlers, which would otherwise see the list
    // from the render they were created in.
    const sightingsRef = useRef(sightings);
    sightingsRef.current = sightings;
    // Sightings removed by Undo or "Choose again" whose deletion may not
    // have reached the store yet; excluded when deciding what's new.
    const pendingRemovalIdsRef = useRef(new Set());
    // Read in async handlers too, so a change made in the prompt counts
    // for the photo already on screen.
    const saveLocations = useSelector((state) => state.settings.saveLocations);
    const saveLocationsRef = useRef(saveLocations);
    saveLocationsRef.current = saveLocations;
    const locationPromptSeen = useSelector((state) => state.settings.locationPromptSeen);
    const locationPromptSeenRef = useRef(locationPromptSeen);
    locationPromptSeenRef.current = locationPromptSeen;
    const filmBalance = useSelector((state) => state.film.balance);
    const rerollTokens = useSelector((state) => state.rewards.rerollTokens);
    const unlockedForever = useSelector(selectUnlimitedFilm);
    const adsWatchedToday = useSelector((state) => state.film.adsWatchedToday);
    const adsWatchedDate = useSelector((state) => state.film.adsWatchedDate);
    const trophyCategories = useTrophyCategories(PERKS_ENABLED);
    const allTrophies = trophyCategories.flatMap((c) => c.trophies || []);
    const unlockedTrophyCount = allTrophies.filter((trophy) => trophy.unlocked).length;
    const totalTrophyCount = allTrophies.length;
    const canWatchAd = adsWatchedDate !== new Date().toISOString().slice(0, 10) || adsWatchedToday < AD_DAILY_CAP;
    const unrecognizedResult = Boolean(result && isUnrecognized(result));
    // What this identification will actually cost — mirrors the spend
    // decision in uploadImage's success handler below (Film first, then a
    // reroll token only once Film is at zero) so the loading screen never
    // shows a different answer than what actually gets charged.
    const spendKind = unlockedForever
        ? 'unlimited'
        : filmBalance > 0
            ? 'film'
            : 'reroll';

    useEffect(() => {
        if (showOutOfFilm && (unlockedForever || filmBalance > 0)) {
            setShowOutOfFilm(false);
        }
    }, [showOutOfFilm, unlockedForever, filmBalance]);

    const openCamera = async () => {
        try {
            let permission = await ImagePicker.getCameraPermissionsAsync();
            if (permission.status !== 'granted') {
                permission = await ImagePicker.requestCameraPermissionsAsync();
            }
            if (permission.status !== 'granted') {
                if (permission.canAskAgain === false) {
                    Alert.alert(
                        t('home.cameraAccessNeededTitle'),
                        t('home.cameraAccessNeededMessage'),
                        [
                            { text: t('common.cancel'), style: 'cancel' },
                            { text: t('home.openSettings'), onPress: () => Linking.openSettings() },
                        ]
                    );
                } else {
                    Alert.alert(t('home.cameraPermissionRequiredTitle'), t('home.cameraPermissionRequiredMessage'));
                }
                return;
            }

            const result = await ImagePicker.launchCameraAsync({
                base64: false,
                quality: 0.8,
            });

            if (!result.canceled) {
                const uri = result.assets[0].uri;
                photoTakenAtRef.current = null;
                photoSourceRef.current = 'camera';
                photoLocationRef.current = null;
                devicePositionRef.current = saveLocationsRef.current ? getSightingPosition() : null;
                setImageUri(uri);
                uploadImage(uri);
            }
        } catch (error) {
            console.error('Could not open the camera:', error);
            Alert.alert(t('home.cameraErrorTitle'), t('home.cameraErrorMessage'));
        }
    };

    // The camera opens straight away while there's Film (or the unlock):
    // a bird won't wait for a dialog. The cost is still never silent: the
    // header shows the balance, and the loading card says "Using 1 Film for
    // this ID" before anything is charged. OutOfFilmModal (reroll, ad,
    // unlock) only interrupts once Film is at zero.
    // A photo from the gallery: Android's photo picker (no storage
    // permission), then its crop screen so a small, distant bird can be
    // framed; the model sees the whole image at low resolution. The date
    // the photo was taken comes from its EXIF.
    const chooseFromPhotos = async () => {
        try {
            const result = await ImagePicker.launchImageLibraryAsync({
                mediaTypes: ['images'],
                allowsEditing: true,
                exif: true,
                quality: 0.8,
            });
            if (result.canceled) return;
            const asset = result.assets[0];
            photoTakenAtRef.current = photoTakenAt(asset.exif);
            // Read even while saving locations is off, so agreeing in the
            // prompt can still place this photo.
            photoSourceRef.current = 'library';
            photoLocationRef.current = photoLocation(asset.exif);
            devicePositionRef.current = null;
            setImageUri(asset.uri);
            uploadImage(asset.uri);
        } catch (error) {
            console.error('Could not open the photo picker:', error);
            Alert.alert(t('home.photosErrorTitle'), t('home.photosErrorMessage'));
        }
    };

    const startIdentify = (source) => (source === 'library' ? chooseFromPhotos() : openCamera());

    // Called straight from onPress in places, so anything other than
    // 'library' (including a press event) means the camera.
    const pickImage = async (which) => {
        const source = which === 'library' ? 'library' : 'camera';
        if (!unlockedForever && filmBalance <= 0) {
            pendingSourceRef.current = source;
            setShowOutOfFilm(true);
            return;
        }
        await startIdentify(source);
    };

    const handleUseReroll = async () => {
        setShowOutOfFilm(false);
        await startIdentify(pendingSourceRef.current);
    };

    // Adds the photo's location to a just-saved sighting, if there is one
    // and the person has agreed to saving them. Runs after the save, so a
    // slow or failed fix never holds up the sighting or its snackbar.
    const attachLocation = async (sightingId, { fetchNow = false } = {}) => {
        if (!saveLocationsRef.current) return;
        let location = photoLocationRef.current;
        if (photoSourceRef.current === 'camera') {
            if (fetchNow && !devicePositionRef.current) devicePositionRef.current = getSightingPosition();
            location = await devicePositionRef.current;
        }
        if (location) dispatch(attachSightingLocation({ id: sightingId, location }));
    };

    const handleLocationPromptDone = async (allow) => {
        setShowLocationPrompt(false);
        dispatch(markLocationPromptSeen());
        if (!allow) return;
        const enabled = await enableLocations();
        // Seconds after the photo, the phone is still where it was taken.
        const current = savedSightingRef.current;
        if (enabled && current) {
            saveLocationsRef.current = true;
            attachLocation(current.id, { fetchNow: true });
        }
    };

    const handleSnackbarDismiss = () => {
        setSnackbar(null);
        if (locationPromptDueRef.current && savedSightingRef.current) {
            locationPromptDueRef.current = false;
            setShowLocationPrompt(true);
        }
    };

    // Saving is automatic: a sighting is the whole point of the collection,
    // so it shouldn't depend on finding a button at the bottom of the
    // facts. The snackbar's Undo covers the times it shouldn't have been
    // kept.
    const saveSighting = async (uri, speciesId, confidence) => {
        if (savingRef.current) return;
        savingRef.current = true;
        // A species the log has never had is a new page in the field
        // journal, and gets its own quiet stamp; repeat sightings don't.
        const knownSpecies = new Set(
            sightingsRef.current
                .filter((s) => !pendingRemovalIdsRef.current.has(s.id))
                .map((s) => s.speciesId)
        );
        const isNewSpecies = !knownSpecies.has(speciesId);
        const speciesNumber = knownSpecies.size + 1;
        // A gallery photo is dated when it was taken. Only a bird seen
        // today counts towards the streak, so importing old photos can't
        // build one.
        const takenAt = photoTakenAtRef.current;
        const seenToday = !takenAt || isSameLocalDay(takenAt, new Date());
        try {
            const updated = await dispatch(
                recordSighting({ speciesId, confidence, sourceUri: uri, capturedAt: (takenAt ?? new Date()).toISOString() })
            ).unwrap();
            if (PERKS_ENABLED && seenToday) dispatch(recordActivity());
            setSavedSighting({ id: updated[0].id, speciesId, isNewSpecies, speciesNumber });
            attachLocation(updated[0].id);
            if (!saveLocationsRef.current && !locationPromptSeenRef.current) locationPromptDueRef.current = true;
            const name = formatSpeciesName(speciesId);
            const date = seenToday ? null : takenAt.toLocaleDateString(undefined, { day: 'numeric', month: 'short' });
            setSnackbar({
                message: isNewSpecies
                    ? t(date ? 'home.savedNewSpeciesOnDate' : 'home.savedNewSpecies', { name, number: speciesNumber, total: SPECIES_COUNT, date })
                    : t(date ? 'home.savedToLogOnDate' : 'home.savedToLog', { name, date }),
                actionLabel: t('common.undo'),
                onAction: undoSave,
            });
        } catch (err) {
            console.error('Could not save the sighting:', err);
            setSnackbar({ message: t('home.saveFailed') });
        } finally {
            savingRef.current = false;
        }
    };

    const removeSavedSighting = () => {
        const current = savedSightingRef.current;
        if (current) {
            pendingRemovalIdsRef.current.add(current.id);
            dispatch(deleteSighting(current.id)).finally(() => pendingRemovalIdsRef.current.delete(current.id));
        }
        setSavedSighting(null);
    };

    const undoSave = () => {
        locationPromptDueRef.current = false;
        removeSavedSighting();
        setSnackbar(null);
    };

    const uploadImage = async (uri) => {
        setLoading(true);
        setResult(null);
        setError(null);
        setSavedSighting(null);
        setSnackbar(null);
        const startedAt = Date.now();
        let identified = null;
        try {
            const json = await predictBirdOnDevice(uri);
            // Only a successful identification costs anything — a failed
            // request (network/server error) didn't actually use the
            // service, so it shouldn't cost the user anything. 'unlimited'
            // costs nothing either way.
            if (spendKind === 'film') dispatch(spendFilm());
            else if (spendKind === 'reroll') dispatch(spendReroll());
            identified = json;
            setResult(json);
            if (__DEV__) {
                const top = getTopPredictions(json);
                const id = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
                debugLogIdRef.current = id;
                logIdentification({ id, top, band: initialBand(json) }).catch((err) =>
                    console.warn('Could not log the identification:', err)
                );
            }
        } catch (err) {
            // The underlying message is for developers (model or photo
            // decoding details); the user gets what to do next instead.
            console.error('Identification failed:', err);
            setError(i18n.t('home.identifyFailed'));
        } finally {
            const remaining = MIN_LOADING_DURATION_MS - (Date.now() - startedAt);
            if (remaining > 0) {
                await new Promise((resolve) => setTimeout(resolve, remaining));
            }
            setLoading(false);
        }
        // A confident answer is saved as soon as it's shown. One that needs
        // comparing waits for the user's pick in the swipe matcher, and an
        // unrecognized photo isn't saved at all. A lone unsure candidate
        // (nothing to compare it with) shows as a possible match with its
        // Save button, for the user to decide.
        if (identified && resultBand(identified) === 'match') {
            const [top] = getTopPredictions(identified);
            if (!isLowConfidence(top.score)) saveSighting(uri, top.class, top.score || 0);
        }
    };

    const resetToHome = () => {
        setImageUri(null);
        setResult(null);
        setError(null);
        setSavedSighting(null);
        setSnackbar(null);
    };

    // Android Back on a photo, result or error goes back to the home
    // screen rather than closing the app. The sighting is already saved by
    // then, so nothing is lost. While the model is still running, Back is
    // ignored so the identification it's charging for isn't abandoned.
    const showingFlow = Boolean(imageUri || result || error);
    useEffect(() => {
        if (!showingFlow && !loading) return undefined;
        const subscription = BackHandler.addEventListener('hardwareBackPress', () => {
            if (!loading) resetToHome();
            return true;
        });
        return () => subscription.remove();
    }, [showingFlow, loading]);

    useEffect(() => {
        warmLocalInference().catch((err) => {
            console.warn('Could not preload the local bird model:', err?.message || err);
        });
    }, []);

    return (
        <SafeAreaView style={styles.container}>
            <BirdPatternBackground />

            <Header
                onOpenSettings={onOpenSettings}
            />

            <View style={styles.mainContent}>
            <ScrollView
                contentContainerStyle={[
                    styles.scrollContainer,
                    unrecognizedResult && styles.unrecognizedScrollContainer,
                ]}
                onLayout={(event) => {
                    setResultViewportWidth(event.nativeEvent.layout.width);
                    setResultViewportHeight(event.nativeEvent.layout.height);
                }}
                showsVerticalScrollIndicator={false}
                style={styles.mainContent}
            >
                {__DEV__ && result && !loading && <DebugScoresPanel result={result} />}

                {/* Main result card */}
                {result && !loading && (
                    <ResultCard
                        uri={imageUri}
                        result={result}
                        availableWidth={resultViewportWidth}
                        availableHeight={resultViewportHeight}
                        savedSpeciesId={savedSighting?.speciesId ?? null}
                        newSpeciesNumber={savedSighting?.isNewSpecies ? savedSighting.speciesNumber : null}
                        onSave={(speciesId, confidence) => saveSighting(imageUri, speciesId, confidence)}
                        onOutcome={
                            __DEV__
                                ? (outcome, pickedClass) => {
                                      if (!debugLogIdRef.current) return;
                                      setIdentificationOutcome(debugLogIdRef.current, outcome, pickedClass).catch((err) =>
                                          console.warn('Could not log the outcome:', err)
                                      );
                                  }
                                : undefined
                        }
                        onUnsave={() => {
                            removeSavedSighting();
                            setSnackbar(null);
                        }}
                    />
                )}

                {/* Photo or placeholder */}
                {!result && !loading && imageUri && <ImageCard uri={imageUri} />}
                {!result && !imageUri && (
                    <>
                        <View style={styles.heroCard}>
                        <TouchableOpacity
                            style={styles.heroCameraArea}
                            onPress={pickImage}
                            activeOpacity={0.85}
                            accessibilityRole="button"
                            accessibilityLabel={t('home.heroButtonText')}
                            accessibilityHint={t('home.heroSubtitle')}
                        >
                            <View style={styles.heroIconCircle}>
                                <MaterialCommunityIcons name="camera-outline" size={32} color={styles.PALETTE.onPrimary} />
                            </View>
                            <Text style={styles.heroTitle}>{t('home.heroTitle')}</Text>
                            <Text style={styles.heroSubtitle}>{t('home.heroSubtitle')}</Text>
                            <View style={styles.heroButton}>
                                <Text style={styles.heroButtonText}>{t('home.heroButtonText')}</Text>
                            </View>
                        </TouchableOpacity>
                        <TouchableOpacity
                            style={styles.choosePhotoButton}
                            onPress={() => pickImage('library')}
                            accessibilityRole="button"
                            accessibilityHint={t('home.chooseFromPhotosHint')}
                        >
                            <MaterialCommunityIcons name="image-outline" size={18} color={styles.PALETTE.primaryText} />
                            <Text style={styles.choosePhotoText}>{t('home.chooseFromPhotos')}</Text>
                        </TouchableOpacity>
                        </View>

                        <Text style={styles.sectionLabel}>{t('home.sectionLabel')}</Text>

                        <TouchableOpacity
                            style={styles.tile}
                            onPress={onOpenTrophies}
                            activeOpacity={0.8}
                            accessibilityRole="button"
                            accessibilityLabel={t('home.trophyCabinetTileA11y', { unlocked: unlockedTrophyCount, total: totalTrophyCount })}
                        >
                            <View style={styles.tileLeft}>
                                <View style={styles.tileIcon}><MaterialCommunityIcons name="trophy" size={22} color={styles.PALETTE.primaryText} /></View>
                                <View>
                                    <Text style={styles.tileText}>{t('home.trophyCabinetTileTitle')}</Text>
                                    <Text style={styles.tileSub}>{t('home.trophyCabinetTileSub')}</Text>
                                </View>
                            </View>
                            <View style={styles.tileCountBadge}>
                                <Text style={styles.tileCountBadgeText}>{unlockedTrophyCount}/{totalTrophyCount}</Text>
                            </View>
                        </TouchableOpacity>

                        <TouchableOpacity
                            style={styles.tile}
                            onPress={onOpenLifeList}
                            activeOpacity={0.8}
                            accessibilityRole="button"
                            accessibilityLabel={t('home.lifeListTileA11y', { count: sightingsCount })}
                        >
                            <View style={styles.tileLeft}>
                                <View style={styles.tileIcon}><MaterialCommunityIcons name="book-open-variant" size={22} color={styles.PALETTE.primaryText} /></View>
                                <View>
                                    <Text style={styles.tileText}>{t('home.lifeListTileTitle')}</Text>
                                    <Text style={styles.tileSub}>{t('home.lifeListTileSub')}</Text>
                                </View>
                            </View>
                            <View style={styles.tileCountBadge}>
                                <Text style={styles.tileCountBadgeText}>{sightingsCount}</Text>
                            </View>
                        </TouchableOpacity>
                    </>
                )}

                {/* Error state */}
                {error && !loading && (
                    <View style={styles.errorCard}>
                        <Text style={styles.errorTitle}>{t('home.errorTitle')}</Text>
                        <Text style={styles.errorText}>{error}</Text>
                        <View style={styles.errorButtonRow}>
                            <TouchableOpacity style={styles.resultActionButton} accessibilityRole="button" onPress={() => uploadImage(imageUri)}>
                                <Text style={styles.resultActionText}>{t('common.retry')}</Text>
                            </TouchableOpacity>
                            <TouchableOpacity style={styles.resultActionButtonSecondary} accessibilityRole="button" onPress={pickImage}>
                                <Text style={styles.resultActionTextSecondary}>{t('home.newPhoto')}</Text>
                            </TouchableOpacity>
                        </View>
                    </View>
                )}

                {/* Loading state */}
                {loading && <LoadingCard spendKind={spendKind} />}

            </ScrollView>

            <Snackbar
                message={snackbar?.message}
                actionLabel={snackbar?.actionLabel}
                onAction={snackbar?.onAction}
                onDismiss={handleSnackbarDismiss}
            />
            </View>

            {/* Identify another bird / back to home — fixed to the bottom, like Header is fixed to the top */}
            {result && !loading && (
                <View style={styles.resultFooter}>
                    <TouchableOpacity style={styles.resultActionButton} accessibilityRole="button" onPress={pickImage}>
                        <Text style={styles.resultActionText}>{t('home.identifyAnotherBird')}</Text>
                    </TouchableOpacity>
                    <TouchableOpacity style={styles.resultActionButtonSecondary} accessibilityRole="button" onPress={resetToHome}>
                        <Text style={styles.resultActionTextSecondary}>{t('home.backToHome')}</Text>
                    </TouchableOpacity>
                </View>
            )}

            <OutOfFilmModal
                visible={showOutOfFilm}
                onClose={() => setShowOutOfFilm(false)}
                rerollTokens={PERKS_ENABLED ? rerollTokens : 0}
                onUseReroll={handleUseReroll}
                canWatchAd={canWatchAd}
            />

            <LocationPromptSheet
                visible={showLocationPrompt}
                onAllow={() => handleLocationPromptDone(true)}
                onNotNow={() => handleLocationPromptDone(false)}
            />

        </SafeAreaView>
    );
}
