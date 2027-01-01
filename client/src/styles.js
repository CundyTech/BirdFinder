import { StyleSheet } from 'react-native';

// Brand colors stay the same in both themes — only the neutral surfaces and
// text below flip. Exported on its own for the rare non-component context
// (domain/rewardDisplay.js) that needs a color without going through
// useAppStyles().
export const BRAND = {
  primary: '#1f9d6b', // forest green — the app's one signature color
  accent: '#f59e0b', // amber — reserved for caution/low-confidence states
  danger: '#f44336', // reserved strictly for real errors
};

// The brand colours above are for fills, tints, borders and graphics. As
// text they don't reach WCAG AA (4.5:1) on every surface, so text and
// solid buttons use these instead. primaryFill is a deeper Moss Green that
// carries white text in both themes; the *Text colours are tuned per theme
// to pass on that theme's backgrounds and on the brand tints.
const BRAND_TEXT = {
  light: { primaryText: '#136b4c', accentText: '#8a5200', dangerText: '#b71c1c' },
  dark: { primaryText: '#2fb37d', accentText: '#f59e0b', dangerText: '#ff6659' },
};
const PRIMARY_FILL = '#17805a';

// Widest the app's content column and dialogs get. The app is designed for
// phones held upright; wider windows centre the content at this width.
const APP_MAX_WIDTH = 560;
const MODAL_MAX_WIDTH = 440;
const ON_PRIMARY = '#ffffff';

function buildPalette(theme) {
  const brandText = {
    ...BRAND_TEXT[theme === 'light' ? 'light' : 'dark'],
    primaryFill: PRIMARY_FILL,
    onPrimary: ON_PRIMARY,
    // Brand washes behind icons, chips, badges and boxes. One strength per
    // colour so the same meaning always reads the same.
    primaryTint: 'rgba(31, 157, 107, 0.14)',
    primaryTintStrong: 'rgba(31, 157, 107, 0.28)',
    accentTint: 'rgba(245, 158, 11, 0.14)',
    dangerTint: 'rgba(244, 67, 54, 0.14)',
  };
  if (theme === 'light') {
    return {
      ...BRAND,
      ...brandText,
      bg: '#f4f6f9',
      surface: '#eef1f5',
      card: '#ffffff',
      cardAlt: '#eef1f5',
      cardBorder: '#dfe4ea',
      mutedText: '#5b6672',
      // Name is a holdover from when the app was dark-only — it's really
      // just "the primary text color," light or dark.
      textOnDark: '#12161c',
    };
  }
  // Field-guide dark theme (the app's original, and still the default).
  return {
    ...BRAND,
    ...brandText,
    bg: 'rgb(14, 17, 22)', // very dark slate
    surface: '#0f1720',
    card: '#131722', // slightly lighter card
    cardAlt: '#1b2430',
    cardBorder: '#232c38', // hairline used for elevation instead of drop shadows
    mutedText: '#9aa6b2',
    textOnDark: '#e6eef8',
  };
}

// Builds the full stylesheet for a resolved theme ('light' or 'dark') — see
// hooks/useAppStyles.js, which resolves the user's theme preference
// (including 'system') and memoizes this per theme so components re-render
// with the right colors when it changes.
export function createStyles(theme) {
  const PALETTE = buildPalette(theme);

  return StyleSheet.create({
  // Root frame and column (App.js). The column caps every screen at phone
  // width so tablets and unfolded foldables get a centred layout rather
  // than stretched cards; on a phone it is simply full width.
  appFrame: {
    flex: 1,
    backgroundColor: PALETTE.bg,
    alignItems: 'center',
  },
  appColumn: {
    flex: 1,
    width: '100%',
    maxWidth: APP_MAX_WIDTH,
  },
  container: {
    flex: 1,
    backgroundColor: PALETTE.bg,
  },
  mainContent: {
    flex: 1,
  },
  scrollContainer: {
    flexGrow: 1,
    paddingHorizontal: 20,
    paddingTop: 8,
    paddingBottom: 32,
  },
  unrecognizedScrollContainer: {
    paddingTop: 0,
    paddingBottom: 8,
  },
  header: {
    backgroundColor: 'transparent',
    paddingTop: 18,
    paddingBottom: 6,
    paddingHorizontal: 20,
    marginBottom: 8,
  },
  brandRow: {
    flexDirection: 'row',
    alignItems: 'center',
    marginBottom: 4,
  },
  // Large-text header: logo and settings align to the top of the name
  // instead of the middle of the taller text block.
  brandRowStacked: {
    alignItems: 'flex-start',
  },
  headerBadges: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
  },
  headerBadgesStacked: {
    flexWrap: 'wrap',
    marginTop: 8,
  },
  logoMark: {
    width: 40,
    height: 40,
    borderRadius: 12,
    backgroundColor: PALETTE.primary,
    alignItems: 'center',
    justifyContent: 'center',
    overflow: 'hidden',
  },
  logoMarkImage: {
    width: '100%',
    height: '100%',
  },
  logoMarkFrame: {
    padding: 3,
    borderRadius: 16,
    borderWidth: 3,
    borderColor: 'transparent',
    backgroundColor: 'transparent',
    position: 'relative',
  },
  logoMarkBadge: {
    position: 'absolute',
    right: -4,
    bottom: -4,
    width: 20,
    height: 20,
    borderRadius: 10,
    alignItems: 'center',
    justifyContent: 'center',
    borderWidth: 2,
    borderColor: PALETTE.bg,
  },
  streakBadge: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: PALETTE.dangerTint,
    borderRadius: 12,
    paddingHorizontal: 8,
    paddingVertical: 4,
    gap: 4,
  },
  streakBadgeText: {
    color: PALETTE.dangerText,
    fontSize: 13,
    fontWeight: '700',
  },
  brandTextWrap: {
    flex: 1,
    marginLeft: 12,
  },
  brandTitle: {
    fontSize: 20,
    fontWeight: '800',
    color: PALETTE.textOnDark,
    letterSpacing: 0.2,
  },
  brandSubtitle: {
    fontSize: 12,
    color: PALETTE.mutedText,
    marginTop: 2,
  },
  filmBadge: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: PALETTE.accentTint,
    borderRadius: 12,
    paddingHorizontal: 8,
    paddingVertical: 4,
    gap: 4,
  },
  filmBadgeText: {
    color: PALETTE.accentText,
    fontSize: 13,
    fontWeight: '700',
  },
  statusIndicator: {
    width: 12,
    height: 12,
    borderRadius: 6,
    marginLeft: 10,
  },
  statusHealthy: {
    backgroundColor: PALETTE.primary,
  },
  statusUnhealthy: {
    backgroundColor: PALETTE.danger,
  },
  // Settings cog: a 48dp touch area around the 20px icon. The negative
  // right margin keeps the icon where it sat against the gutter.
  settingsButton: {
    width: 48,
    height: 48,
    alignItems: 'center',
    justifyContent: 'center',
    marginLeft: -2,
    marginRight: -12,
  },
  healthBanner: {
    flexDirection: 'row',
    alignItems: 'center',
    marginTop: 4,
    marginBottom: 4,
  },
  healthBannerText: {
    color: PALETTE.mutedText,
    fontSize: 12,
    marginLeft: 8,
  },
  healthBannerError: {
    backgroundColor: PALETTE.dangerTint,
    borderRadius: 10,
    paddingVertical: 8,
    paddingHorizontal: 12,
    marginTop: 8,
    alignItems: 'center',
  },
  healthBannerErrorText: {
    color: PALETTE.dangerText,
    fontSize: 13,
    fontWeight: '600',
  },
  imageCard: {
    backgroundColor: PALETTE.cardAlt,
    borderRadius: 12,
    padding: 12,
    marginBottom: 14,
    borderWidth: 1,
    borderColor: PALETTE.cardBorder,
  },

  // Home screen hero CTA — the one thing this app does
  heroCard: {
    backgroundColor: PALETTE.cardAlt,
    borderRadius: 24,
    paddingVertical: 32,
    paddingHorizontal: 24,
    alignItems: 'center',
    marginBottom: 24,
    borderWidth: 1,
    borderColor: PALETTE.cardBorder,
  },
  // The camera action fills the hero card; "Choose from photos" sits under
  // it as a quieter, separately focusable link.
  heroCameraArea: {
    width: '100%',
    alignItems: 'center',
  },
  choosePhotoButton: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
    minHeight: 48,
    paddingHorizontal: 16,
    marginTop: 8,
    marginBottom: -12,
  },
  choosePhotoText: {
    color: PALETTE.primaryText,
    fontSize: 15,
    fontWeight: '700',
  },
  heroIconCircle: {
    width: 72,
    height: 72,
    borderRadius: 36,
    backgroundColor: PALETTE.primaryFill,
    alignItems: 'center',
    justifyContent: 'center',
    marginBottom: 16,
  },
  heroTitle: {
    fontSize: 22,
    fontWeight: '800',
    color: PALETTE.textOnDark,
    marginBottom: 6,
  },
  heroSubtitle: {
    fontSize: 14,
    color: PALETTE.mutedText,
    textAlign: 'center',
    lineHeight: 20,
    marginBottom: 20,
  },
  heroButton: {
    backgroundColor: PALETTE.primaryFill,
    paddingVertical: 14,
    borderRadius: 12,
    width: '100%',
    alignItems: 'center',
  },
  heroButtonText: {
    color: PALETTE.onPrimary,
    fontSize: 16,
    fontWeight: '700',
  },
  sectionLabel: {
    fontSize: 13,
    fontWeight: '700',
    color: PALETTE.mutedText,
    textTransform: 'uppercase',
    letterSpacing: 0.6,
    marginBottom: 10,
  },

  tileLeft: { flexDirection: 'row', alignItems: 'center' },
  tileSub: { color: PALETTE.mutedText, fontSize: 13 },

  bottomBrand: {
    alignItems: 'center',
    marginTop: 28,
    paddingVertical: 18,
  },

  errorCard: {
    backgroundColor: PALETTE.card,
    borderRadius: 12,
    padding: 20,
    marginBottom: 14,
    alignItems: 'center',
    borderWidth: 1,
    borderColor: PALETTE.cardBorder,
  },
  errorTitle: {
    color: PALETTE.dangerText,
    fontSize: 16,
    fontWeight: '700',
    marginBottom: 6,
  },
  errorText: {
    color: PALETTE.mutedText,
    fontSize: 14,
    textAlign: 'center',
    marginBottom: 16,
  },
  errorButtonRow: {
    flexDirection: 'row',
    width: '100%',
  },
  resultFooter: {
    flexDirection: 'row',
    paddingHorizontal: 20,
    paddingTop: 12,
    paddingBottom: 12,
    backgroundColor: 'transparent',
    borderTopWidth: 1,
    borderTopColor: PALETTE.cardBorder,
  },
  loadingCard: {
    backgroundColor: PALETTE.card,
    borderRadius: 16,
    paddingVertical: 24,
    paddingHorizontal: 20,
    marginBottom: 14,
    alignItems: 'center',
    borderWidth: 1,
    borderColor: PALETTE.cardBorder,
  },
  loadingOrb: {
    width: 86,
    height: 86,
    borderRadius: 43,
    backgroundColor: PALETTE.primaryTint,
    alignItems: 'center',
    justifyContent: 'center',
    borderWidth: 1,
    borderColor: PALETTE.primaryTintStrong,
    marginBottom: 14,
  },
  loadingText: {
    color: PALETTE.textOnDark,
    fontSize: 18,
    fontWeight: '700',
    textAlign: 'center',
  },
  loadingSubtext: {
    color: PALETTE.mutedText,
    fontSize: 14,
    marginTop: 6,
    textAlign: 'center',
  },
  loadingCostBadge: {
    flexDirection: 'row',
    alignItems: 'center',
    borderRadius: 12,
    paddingHorizontal: 10,
    paddingVertical: 6,
    marginTop: 14,
    gap: 6,
  },
  loadingCostBadgeText: {
    fontSize: 12,
    fontWeight: '700',
  },
  resultCard: {
    backgroundColor: 'transparent',
    padding: 14,
    marginHorizontal: -20,
    marginBottom: 14,
  },
  unrecognizedResultCard: {
    paddingTop: 6,
    paddingBottom: 0,
    marginBottom: 0,
  },
  resultHeroImageWrapper: {
    width: '100%',
    aspectRatio: 1.3,
    borderRadius: 16,
    overflow: 'hidden',
    backgroundColor: PALETTE.surface,
    marginBottom: 16,
  },
  resultHeroImage: {
    width: '100%',
    height: '100%',
    resizeMode: 'cover',
  },
  confidenceBadgeRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: 8,
    marginBottom: 12,
  },
  // First-time species stamp (NewSpeciesStamp.js): a pill with a 1.5px
  // stamp border, green by default and amber for a Rare or Very rare find.
  newSpeciesStamp: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    borderWidth: 1.5,
    borderColor: PALETTE.primary,
    backgroundColor: PALETTE.primaryTint,
    borderRadius: 20,
    paddingVertical: 5,
    paddingHorizontal: 12,
  },
  newSpeciesStampRare: {
    borderColor: PALETTE.accent,
    backgroundColor: PALETTE.accentTint,
  },
  newSpeciesStampText: {
    color: PALETTE.primaryText,
    fontSize: 13,
    fontWeight: '700',
  },
  newSpeciesStampTextRare: {
    color: PALETTE.accentText,
  },
  confidenceBadge: {
    backgroundColor: PALETTE.primaryFill,
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: 20,
  },
  confidenceText: {
    color: PALETTE.onPrimary,
    fontSize: 14,
    fontWeight: '700',
  },
  confidenceTextLow: {
    color: PALETTE.bg,
  },
  confidenceBadgeLow: {
    backgroundColor: PALETTE.accent,
  },
  // Species reference lookup (real photo + stats from iNaturalist)
  referenceLoading: {
    flexDirection: 'row',
    alignItems: 'center',
    marginBottom: 20,
  },
  referenceLoadingText: {
    color: PALETTE.mutedText,
    fontSize: 13,
    marginLeft: 8,
  },
  referenceErrorRetry: {
    color: PALETTE.primaryText,
    fontSize: 12,
    fontWeight: '700',
  },
  referenceStatsGrid: {
    marginBottom: 12,
  },
  referenceStatItem: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    paddingVertical: 8,
    borderBottomWidth: 1,
    borderBottomColor: PALETTE.cardBorder,
  },
  referenceStatItemLast: {
    borderBottomWidth: 0,
  },
  referenceStatLabel: {
    color: PALETTE.mutedText,
    fontSize: 13,
  },
  referenceStatValue: {
    color: PALETTE.textOnDark,
    fontSize: 13,
    fontWeight: '700',
  },
  referenceStatStatus: {
    color: PALETTE.accentText,
  },
  birdClass: {
    fontSize: 14,
    color: PALETTE.mutedText,
    fontStyle: 'normal',
  },
  modelInfo: {
    backgroundColor: 'transparent',
    padding: 8,
    borderRadius: 8,
    marginBottom: 6,
  },
  modelLabel: {
    fontSize: 12,
    color: PALETTE.mutedText,
    marginBottom: 4,
    letterSpacing: 0.2,
  },
  modelName: {
    fontSize: 14,
    color: PALETTE.textOnDark,
    fontWeight: '600',
  },
  resultMetaGrid: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    gap: 12,
  },
  resultMetaItem: {
    flex: 1,
    backgroundColor: PALETTE.cardAlt,
    borderRadius: 14,
    paddingVertical: 12,
    paddingHorizontal: 14,
  },
  resultMetaLabel: {
    color: PALETTE.mutedText,
    fontSize: 12,
    marginBottom: 4,
  },
  resultMetaValue: {
    color: PALETTE.textOnDark,
    fontSize: 15,
    fontWeight: '700',
  },
  resultActionButton: {
    flex: 1,
    backgroundColor: PALETTE.primaryFill,
    borderRadius: 14,
    paddingVertical: 14,
    alignItems: 'center',
    marginRight: 8,
  },
  resultActionText: {
    color: PALETTE.onPrimary,
    fontWeight: '700',
  },
  resultActionButtonSecondary: {
    flex: 1,
    backgroundColor: PALETTE.cardAlt,
    borderRadius: 14,
    paddingVertical: 14,
    alignItems: 'center',
  },
  resultActionTextSecondary: {
    color: PALETTE.textOnDark,
    fontWeight: '700',
  },
  saveButton: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: PALETTE.primaryFill,
    borderRadius: 14,
    paddingVertical: 15,
    marginBottom: 16,
  },
  saveButtonSaved: {
    backgroundColor: PALETTE.cardAlt,
    borderWidth: 1,
    borderColor: PALETTE.primary,
  },
  // Confirmation line under the facts once the sighting is in the log;
  // a status, not a button, so the footer keeps the screen's one green
  // action.
  savedStatusRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
    paddingVertical: 12,
    marginBottom: 16,
  },
  savedStatusText: {
    color: PALETTE.mutedText,
    fontSize: 14,
    fontWeight: '600',
  },

  // Bottom-of-content confirmation with an optional action (Undo).
  snackbar: {
    position: 'absolute',
    left: 20,
    right: 20,
    bottom: 12,
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: PALETTE.card,
    borderRadius: 14,
    borderWidth: 1,
    borderColor: PALETTE.cardBorder,
    paddingVertical: 6,
    paddingLeft: 16,
    paddingRight: 6,
    minHeight: 48,
  },
  snackbarText: {
    flex: 1,
    color: PALETTE.textOnDark,
    fontSize: 14,
    paddingVertical: 8,
  },
  snackbarAction: {
    minHeight: 40,
    paddingHorizontal: 12,
    justifyContent: 'center',
  },
  snackbarActionText: {
    color: PALETTE.primaryText,
    fontSize: 14,
    fontWeight: '700',
  },

  // Facts card notices (loading / couldn't load) for the online-only part
  // of the card; sits on the recessed surface so it reads inside the card.
  factsNotice: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: PALETTE.surface,
    borderRadius: 10,
    paddingVertical: 10,
    paddingHorizontal: 12,
    marginTop: 4,
    marginBottom: 12,
    gap: 8,
  },
  factsNoticeText: {
    flex: 1,
    color: PALETTE.mutedText,
    fontSize: 12,
  },

  saveButtonText: {
    color: PALETTE.onPrimary,
    fontSize: 15,
    fontWeight: '700',
    marginLeft: 8,
  },
  saveButtonTextSaved: {
    color: PALETTE.primaryText,
  },

  // Tinder-style candidate matcher (low-confidence result)
  swipeMatcherContainer: {
    marginBottom: 16,
  },
  swipeMatcherTitle: {
    fontSize: 19,
    fontWeight: '800',
    color: PALETTE.textOnDark,
    textAlign: 'center',
    marginBottom: 4,
  },
  swipeMatcherHint: {
    fontSize: 12,
    color: PALETTE.mutedText,
    textAlign: 'center',
    marginBottom: 14,
  },
  swipeCard: {
    backgroundColor: PALETTE.cardAlt,
    borderRadius: 20,
    padding: 14,
    borderWidth: 1,
    borderColor: PALETTE.cardBorder,
    marginBottom: 16,
  },
  swipeCardImageRow: {
    flexDirection: 'row',
    gap: 10,
    marginBottom: 12,
  },
  swipeCardImageColumn: {
    flex: 1,
    alignItems: 'center',
  },
  swipeCardImage: {
    width: '100%',
    aspectRatio: 1,
    borderRadius: 14,
    resizeMode: 'cover',
    backgroundColor: PALETTE.surface,
  },
  swipeCardImagePlaceholder: {
    alignItems: 'center',
    justifyContent: 'center',
  },
  swipeCardImageCaption: {
    color: PALETTE.mutedText,
    fontSize: 11,
    textTransform: 'uppercase',
    letterSpacing: 0.4,
    marginTop: 6,
  },
  swipeCardName: {
    fontSize: 20,
    fontWeight: '800',
    color: PALETTE.textOnDark,
    textAlign: 'center',
  },
  swipeControlsRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 16,
    marginBottom: 14,
  },
  swipeArrowButton: {
    width: 48,
    height: 48,
    borderRadius: 24,
    backgroundColor: PALETTE.cardAlt,
    borderWidth: 1,
    borderColor: PALETTE.cardBorder,
    alignItems: 'center',
    justifyContent: 'center',
  },
  matchButton: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: PALETTE.primaryFill,
    borderRadius: 30,
    paddingVertical: 14,
    paddingHorizontal: 22,
    gap: 8,
  },
  matchButtonText: {
    color: PALETTE.onPrimary,
    fontSize: 15,
    fontWeight: '700',
  },
  swipeDotsRow: {
    flexDirection: 'row',
    justifyContent: 'center',
    alignItems: 'center',
    gap: 6,
  },
  swipeDot: {
    width: 6,
    height: 6,
    borderRadius: 3,
    backgroundColor: PALETTE.cardBorder,
  },
  swipeDotActive: {
    width: 18,
    backgroundColor: PALETTE.primary,
  },
  swipeAgainLink: {
    color: PALETTE.primaryText,
    fontSize: 13,
    fontWeight: '600',
    textAlign: 'center',
    marginBottom: 12,
    textDecorationLine: 'underline',
  },

  // Quiet text action under the swipe matcher, and "Compare again" on the
  // no-match card. Padded to a 48dp touch target.
  noneOfTheseButton: {
    alignSelf: 'center',
    minHeight: 48,
    justifyContent: 'center',
    paddingHorizontal: 16,
    marginTop: 8,
  },
  noneOfTheseText: {
    color: PALETTE.mutedText,
    fontSize: 14,
    fontWeight: '600',
    textDecorationLine: 'underline',
  },

  // Shown after "None of these": the bird isn't one the app knows.
  noMatchCard: {
    backgroundColor: PALETTE.cardAlt,
    borderRadius: 16,
    borderWidth: 1,
    borderColor: PALETTE.cardBorder,
    paddingVertical: 20,
    paddingHorizontal: 20,
    alignItems: 'center',
    marginBottom: 16,
  },
  noMatchTitle: {
    color: PALETTE.textOnDark,
    fontSize: 18,
    fontWeight: '800',
    textAlign: 'center',
    marginTop: 12,
    marginBottom: 6,
  },
  noMatchBody: {
    color: PALETTE.mutedText,
    fontSize: 14,
    lineHeight: 20,
    textAlign: 'center',
  },
  noMatchCardCompact: {
    paddingVertical: 10,
    paddingHorizontal: 16,
    marginBottom: 0,
  },
  noMatchTitleCompact: {
    fontSize: 17,
    marginTop: 0,
    marginBottom: 4,
  },
  noMatchBodyCompact: {
    fontSize: 13,
    lineHeight: 18,
  },
  unrecognizedImageWrapper: {
    width: '100%',
    borderRadius: 12,
    overflow: 'hidden',
    backgroundColor: PALETTE.surface,
    marginBottom: 10,
  },


  // Home-screen menu tile (Trophy Cabinet, My Sightings Log)
  tile: {
    backgroundColor: PALETTE.cardAlt,
    borderRadius: 12,
    padding: 16,
    marginBottom: 12,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    borderWidth: 1,
    borderColor: PALETTE.cardBorder,
  },
  tileIcon: {
    width: 54,
    height: 54,
    borderRadius: 14,
    backgroundColor: PALETTE.primaryTint,
    alignItems: 'center',
    justifyContent: 'center',
    marginRight: 12,
  },
  tileText: { color: PALETTE.textOnDark, fontSize: 16, fontWeight: '700' },
  tileCountBadge: {
    backgroundColor: PALETTE.surface,
    borderRadius: 8,
    paddingHorizontal: 8,
    paddingVertical: 4,
  },
  tileCountBadgeText: {
    color: PALETTE.primaryText,
    fontSize: 12,
    fontWeight: '700',
  },

  // Sub-screen header (life list, species gallery) — back chevron + title,
  // distinct from the app's main brand Header.
  subHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingTop: 18,
    paddingBottom: 14,
    paddingHorizontal: 20,
  },
  subHeaderBackButton: {
    width: 36,
    height: 36,
    borderRadius: 18,
    backgroundColor: PALETTE.cardAlt,
    alignItems: 'center',
    justifyContent: 'center',
    marginRight: 12,
  },
  subHeaderTitleWrap: {
    flex: 1,
  },
  subHeaderActionButton: {
    width: 36,
    height: 36,
    borderRadius: 18,
    backgroundColor: PALETTE.cardAlt,
    alignItems: 'center',
    justifyContent: 'center',
    marginLeft: 12,
  },
  subHeaderTitle: {
    fontSize: 19,
    fontWeight: '800',
    color: PALETTE.textOnDark,
  },
  subHeaderSubtitle: {
    fontSize: 12,
    color: PALETTE.mutedText,
    marginTop: 2,
  },

  // Life list progress bar
  progressBarTrack: {
    height: 8,
    borderRadius: 4,
    backgroundColor: PALETTE.cardAlt,
    overflow: 'hidden',
    marginHorizontal: 20,
    marginBottom: 18,
  },
  progressBarFill: {
    height: '100%',
    borderRadius: 4,
    backgroundColor: PALETTE.primary,
  },

  // Species roster grid (life list)
  speciesGrid: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    justifyContent: 'space-between',
  },
  speciesTile: {
    width: '48%',
    backgroundColor: PALETTE.cardAlt,
    borderRadius: 14,
    padding: 10,
    marginBottom: 14,
    borderWidth: 1,
    borderColor: PALETTE.cardBorder,
  },
  speciesTileCaught: {
    borderColor: PALETTE.primary,
  },
  speciesTileImageWrapper: {
    width: '100%',
    aspectRatio: 1.2,
    borderRadius: 10,
    overflow: 'hidden',
    backgroundColor: PALETTE.surface,
    alignItems: 'center',
    justifyContent: 'center',
    marginBottom: 8,
  },
  speciesTileImage: {
    width: '100%',
    height: '100%',
    resizeMode: 'cover',
  },
  speciesTileName: {
    color: PALETTE.textOnDark,
    fontSize: 13,
    fontWeight: '700',
  },
  speciesTileNameUncaught: {
    color: PALETTE.mutedText,
  },
  speciesTileCountBadge: {
    position: 'absolute',
    top: 8,
    right: 8,
    backgroundColor: 'rgba(14, 17, 22, 0.75)',
    borderRadius: 10,
    paddingHorizontal: 7,
    paddingVertical: 3,
  },
  speciesTileCountBadgeText: {
    color: '#ffffff',
    fontSize: 11,
    fontWeight: '700',
  },
  tileRarityRow: {
    flexDirection: 'row',
    alignItems: 'center',
    marginTop: 5,
  },
  tileRarityPipsRow: {
    flexDirection: 'row',
    marginRight: 5,
  },
  tileRarityPip: {
    width: 11,
    height: 6,
    borderRadius: 2,
    backgroundColor: 'rgba(154, 166, 178, 0.25)',
    marginRight: 3,
  },
  tileRarityPipFilled: {
    backgroundColor: PALETTE.accent,
  },
  tileRarityLabel: {
    flexShrink: 1,
    color: PALETTE.mutedText,
    fontSize: 10,
  },

  // Trophy cabinet
  trophyCategorySection: {
    marginBottom: 26,
  },
  trophyCategoryHeader: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'baseline',
    marginBottom: 2,
  },
  trophyCategoryTitle: {
    fontSize: 19,
    fontWeight: '800',
    color: PALETTE.textOnDark,
  },
  trophyCategoryProgress: {
    fontSize: 13,
    fontWeight: '700',
    color: PALETTE.primaryText,
  },
  trophyCategoryDescription: {
    fontSize: 12,
    color: PALETTE.mutedText,
    marginBottom: 12,
  },
  trophyCard: {
    backgroundColor: PALETTE.cardAlt,
    borderRadius: 16,
    padding: 14,
    marginBottom: 14,
    borderWidth: 1,
    borderColor: PALETTE.cardBorder,
  },
  trophyCardUnlocked: {
    borderColor: PALETTE.accent,
  },
  trophyCardHeader: {
    flexDirection: 'row',
    alignItems: 'center',
  },
  trophyIconWrap: {
    marginRight: 12,
    position: 'relative',
  },
  trophyIconCircle: {
    width: 48,
    height: 48,
    borderRadius: 24,
    backgroundColor: PALETTE.surface,
    alignItems: 'center',
    justifyContent: 'center',
  },
  trophyIconCircleUnlocked: {
    backgroundColor: PALETTE.accentTint,
  },
  // Shows what a milestone trophy actually grants (frame/reroll/etc),
  // right on the trophy icon — the reward otherwise only shows up
  // elsewhere in the app (e.g. a cosmetic frame around the header logo),
  // easy to miss without a pointer back to where it was earned.
  trophyRewardBadge: {
    position: 'absolute',
    right: -4,
    bottom: -4,
    width: 22,
    height: 22,
    borderRadius: 11,
    alignItems: 'center',
    justifyContent: 'center',
    borderWidth: 2,
    borderColor: PALETTE.card,
  },
  trophyHeaderText: {
    flex: 1,
  },
  trophyLabel: {
    fontSize: 16,
    fontWeight: '800',
    color: PALETTE.textOnDark,
  },
  trophyProgressText: {
    fontSize: 12,
    color: PALETTE.mutedText,
    marginTop: 2,
  },
  trophyProgressBarTrack: {
    height: 6,
    borderRadius: 3,
    backgroundColor: PALETTE.surface,
    overflow: 'hidden',
    marginTop: 10,
  },
  trophyProgressBarFill: {
    height: '100%',
    borderRadius: 3,
    backgroundColor: PALETTE.accent,
  },
  trophyExpandedBody: {
    marginTop: 14,
  },
  trophySpeciesGrid: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 12,
  },
  trophySpeciesChip: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: PALETTE.surface,
    borderRadius: 20,
    minHeight: 36,
    paddingVertical: 6,
    paddingHorizontal: 12,
  },
  trophySpeciesChipCaught: {
    backgroundColor: PALETTE.primaryTint,
  },
  trophySpeciesChipText: {
    fontSize: 12,
    color: PALETTE.mutedText,
    marginLeft: 5,
  },
  trophySpeciesChipTextCaught: {
    color: PALETTE.textOnDark,
    fontWeight: '600',
  },

  // "Top trumps"-style species facts card (life list species gallery)
  factsCard: {
    backgroundColor: PALETTE.cardAlt,
    borderRadius: 16,
    padding: 14,
    marginBottom: 20,
    borderWidth: 1,
    borderColor: PALETTE.cardBorder,
  },
  factsCardTopRow: {
    flexDirection: 'row',
    alignItems: 'center',
    marginBottom: 14,
  },
  factsCardImage: {
    width: 64,
    height: 64,
    borderRadius: 14,
    marginRight: 14,
    backgroundColor: PALETTE.surface,
  },
  factsCardImagePlaceholder: {
    alignItems: 'center',
    justifyContent: 'center',
  },
  factsCardHeaderText: {
    flex: 1,
  },
  factsCardName: {
    fontSize: 18,
    fontWeight: '800',
    color: PALETTE.textOnDark,
  },
  factsCardSciName: {
    fontSize: 13,
    fontStyle: 'italic',
    color: PALETTE.mutedText,
    marginTop: 2,
  },
  rarityRow: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: PALETTE.surface,
    borderRadius: 10,
    paddingVertical: 10,
    paddingHorizontal: 12,
    marginBottom: 4,
  },
  rarityLabel: {
    color: PALETTE.mutedText,
    fontSize: 13,
    fontWeight: '700',
    marginRight: 10,
  },
  rarityPipsRow: {
    flexDirection: 'row',
    marginRight: 10,
  },
  // Segment-bar style rather than tiny dots — a translucent tint (instead
  // of a fixed dark hex) so the empty slots stay visible no matter what
  // background they sit on, and read clearly as "slots" against filled ones.
  rarityPip: {
    width: 18,
    height: 9,
    borderRadius: 3,
    backgroundColor: 'rgba(154, 166, 178, 0.25)',
    marginRight: 5,
  },
  rarityPipFilled: {
    backgroundColor: PALETTE.accent,
  },
  rarityTierText: {
    flex: 1,
    textAlign: 'right',
    color: PALETTE.textOnDark,
    fontSize: 13,
    fontWeight: '700',
  },

  // "Did you know?" fun fact (species facts card)
  funFactBox: {
    backgroundColor: PALETTE.accentTint,
    borderRadius: 12,
    padding: 12,
    marginBottom: 16,
  },
  funFactLabel: {
    color: PALETTE.accentText,
    fontSize: 11,
    fontWeight: '700',
    textTransform: 'uppercase',
    letterSpacing: 0.5,
    marginBottom: 4,
  },
  funFactText: {
    color: PALETTE.textOnDark,
    fontSize: 13,
    lineHeight: 19,
  },

  // Deep dive lore — unlocked as a milestone reward (rewardsSlice.js), so
  // styled distinctly (green, not amber) from the always-visible fun fact.
  deepDiveBox: {
    backgroundColor: PALETTE.primaryTint,
    borderRadius: 12,
    padding: 12,
    marginBottom: 16,
  },
  deepDiveLabelRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 5,
    marginBottom: 4,
  },
  deepDiveLabel: {
    color: PALETTE.primaryText,
    fontSize: 11,
    fontWeight: '700',
    textTransform: 'uppercase',
    letterSpacing: 0.5,
  },
  deepDiveText: {
    color: PALETTE.textOnDark,
    fontSize: 13,
    lineHeight: 19,
  },

  // Prey / predators (species facts card)
  preyPredatorRow: {
    flexDirection: 'row',
    gap: 10,
    marginBottom: 16,
  },
  preyPredatorItem: {
    flex: 1,
    backgroundColor: PALETTE.surface,
    borderRadius: 12,
    padding: 10,
  },
  preyPredatorLabelRow: {
    flexDirection: 'row',
    alignItems: 'center',
    marginBottom: 4,
    gap: 5,
  },
  preyPredatorLabel: {
    color: PALETTE.mutedText,
    fontSize: 11,
    fontWeight: '700',
    textTransform: 'uppercase',
    letterSpacing: 0.4,
  },
  preyPredatorValue: {
    color: PALETTE.textOnDark,
    fontSize: 12,
    lineHeight: 17,
  },

  // Migration (species facts card)
  migrationSection: {
    marginBottom: 4,
  },
  migrationSectionTitle: {
    color: PALETTE.textOnDark,
    fontSize: 15,
    fontWeight: '700',
    marginBottom: 10,
  },
  migrationResidentText: {
    color: PALETTE.mutedText,
    fontSize: 13,
    fontStyle: 'italic',
  },
  migrationMapBare: {
    marginTop: 2,
  },
  migrationMapCard: {
    backgroundColor: PALETTE.surface,
    borderRadius: 12,
    padding: 12,
  },
  migrationLabelRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginTop: 4,
  },
  migrationLabelItem: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
  },
  migrationDot: {
    width: 8,
    height: 8,
    borderRadius: 4,
  },
  migrationLabelCaption: {
    color: PALETTE.mutedText,
    fontSize: 10,
    textTransform: 'uppercase',
    letterSpacing: 0.3,
  },
  migrationLabelText: {
    color: PALETTE.textOnDark,
    fontSize: 12,
    fontWeight: '600',
  },

  // Per-species photo gallery
  galleryGrid: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    justifyContent: 'space-between',
  },
  galleryGridTile: {
    width: '31.5%',
    aspectRatio: 1,
    marginBottom: 10,
  },
  galleryGridTileTouchable: {
    width: '100%',
    height: '100%',
    borderRadius: 10,
    overflow: 'hidden',
    backgroundColor: PALETTE.surface,
  },
  galleryGridImage: {
    width: '100%',
    height: '100%',
    resizeMode: 'cover',
  },
  galleryDeleteButton: {
    position: 'absolute',
    top: 4,
    right: 4,
    width: 32,
    height: 32,
    borderRadius: 16,
    backgroundColor: 'rgba(14, 17, 22, 0.75)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  emptyStateText: {
    color: PALETTE.mutedText,
    fontSize: 14,
    textAlign: 'center',
    marginTop: 40,
    paddingHorizontal: 20,
  },

  // Full-screen image viewer
  lightboxBackdrop: {
    flex: 1,
    backgroundColor: 'rgba(5, 7, 10, 0.94)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  // Plain (no frame equipped) full-screen photo — the whole image shown
  // uncropped.
  lightboxImage: {
    width: '92%',
    height: '75%',
  },

  // Framed full-screen photo — sized in JS (see ImageLightbox.js) to match
  // the equipped frame's own aspect ratio exactly, so FrameBorder.js's SVG
  // art isn't stretched or letterboxed.
  framedPhotoBox: {
    position: 'relative',
  },
  framedPhotoImage: {
    position: 'absolute',
  },
  frameBorderFill: {
    position: 'absolute',
    top: 0,
    left: 0,
    right: 0,
    bottom: 0,
  },
  lightboxCloseButton: {
    position: 'absolute',
    top: 56,
    right: 20,
    width: 40,
    height: 40,
    borderRadius: 20,
    backgroundColor: 'rgba(255, 255, 255, 0.12)',
    alignItems: 'center',
    justifyContent: 'center',
    zIndex: 1,
  },

  // Out-of-Film modal
  // BottomSheet.js: dimmed backdrop, tap-to-close area, and the sheet.
  sheetBackdrop: {
    flex: 1,
    backgroundColor: 'rgba(5, 7, 10, 0.72)',
    justifyContent: 'flex-end',
  },
  sheetDismissArea: {
    flex: 1,
  },
  sheetCard: {
    width: '100%',
    maxWidth: APP_MAX_WIDTH,
    maxHeight: '88%',
    alignSelf: 'center',
    backgroundColor: PALETTE.card,
    borderTopLeftRadius: 24,
    borderTopRightRadius: 24,
    borderWidth: 1,
    borderBottomWidth: 0,
    borderColor: PALETTE.cardBorder,
    paddingHorizontal: 24,
    paddingTop: 10,
    paddingBottom: 24,
  },
  sheetHandle: {
    width: 36,
    height: 4,
    borderRadius: 2,
    backgroundColor: PALETTE.mutedText,
    opacity: 0.4,
    alignSelf: 'center',
    marginBottom: 18,
  },
  filmModalBackdrop: {
    flex: 1,
    backgroundColor: 'rgba(5, 7, 10, 0.72)',
    alignItems: 'center',
    justifyContent: 'center',
    paddingHorizontal: 24,
  },
  filmModalCard: {
    width: '100%',
    maxWidth: MODAL_MAX_WIDTH,
    backgroundColor: PALETTE.card,
    borderRadius: 20,
    borderWidth: 1,
    borderColor: PALETTE.cardBorder,
    padding: 24,
  },
  filmModalTitle: {
    fontSize: 18,
    fontWeight: '800',
    color: PALETTE.textOnDark,
    marginBottom: 6,
    textAlign: 'center',
  },
  filmModalSubtitle: {
    fontSize: 13,
    color: PALETTE.mutedText,
    textAlign: 'center',
    marginBottom: 20,
    lineHeight: 18,
  },
  filmModalOption: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: PALETTE.cardAlt,
    borderRadius: 14,
    padding: 14,
    marginBottom: 10,
  },
  filmModalOptionDisabled: {
    opacity: 0.5,
  },
  filmModalOptionIcon: {
    width: 40,
    height: 40,
    borderRadius: 12,
    alignItems: 'center',
    justifyContent: 'center',
    marginRight: 12,
  },
  filmModalOptionText: {
    flex: 1,
  },
  filmModalOptionTitle: {
    fontSize: 14,
    fontWeight: '700',
    color: PALETTE.textOnDark,
  },
  filmModalOptionSub: {
    fontSize: 12,
    color: PALETTE.mutedText,
    marginTop: 2,
  },
  filmModalClose: {
    alignItems: 'center',
    paddingVertical: 12,
    marginTop: 4,
  },
  filmModalCloseText: {
    color: PALETTE.mutedText,
    fontSize: 13,
    fontWeight: '600',
  },

  // Film and streak explainer (BadgeInfoSheet.js), opened from the header
  // badges. Reuses the Out of Film card and option layout.
  badgeInfoRow: {
    flexDirection: 'row',
    alignItems: 'flex-start',
    marginBottom: 16,
  },
  badgeInfoIconFilm: {
    backgroundColor: PALETTE.accentTint,
  },
  badgeInfoIconStreak: {
    backgroundColor: PALETTE.dangerTint,
  },
  badgeInfoBody: {
    fontSize: 14,
    lineHeight: 20,
    color: PALETTE.mutedText,
    marginTop: 4,
  },
  badgeInfoPerksButton: {
    flex: 0,
    width: '100%',
    marginTop: 4,
  },

  // Settings screen
  settingsSection: {
    marginBottom: 26,
  },
  settingsRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    backgroundColor: PALETTE.cardAlt,
    borderRadius: 14,
    padding: 14,
    marginBottom: 10,
    borderWidth: 1,
    borderColor: 'transparent',
  },
  settingsRowSelected: {
    borderColor: PALETTE.primary,
  },
  settingsRowTextWrap: {
    flex: 1,
    marginRight: 12,
  },
  settingsRowTitle: {
    fontSize: 15,
    fontWeight: '700',
    color: PALETTE.textOnDark,
  },
  settingsRowSub: {
    fontSize: 12,
    color: PALETTE.mutedText,
    marginTop: 2,
  },

  // Species page (SpeciesGalleryScreen.js): "Your sightings", then "About
  // this bird". Sections sit 28 apart; inside one, label to content is 10
  // and photo to photo 10.
  speciesScientificName: {
    fontStyle: 'italic',
  },
  speciesSection: {
    marginTop: 28,
  },
  speciesSectionFirst: {
    marginTop: 4,
  },
  speciesSectionHeader: {
    flexDirection: 'row',
    alignItems: 'baseline',
  },
  speciesSectionLabel: {
    flex: 1,
  },
  speciesSectionCount: {
    fontSize: 12,
    color: PALETTE.mutedText,
    marginLeft: 12,
  },
  speciesEmptyText: {
    fontSize: 14,
    lineHeight: 20,
    color: PALETTE.mutedText,
  },
  galleryTileSingle: {
    width: '100%',
    aspectRatio: 4 / 3,
    marginBottom: 10,
  },
  galleryTileHalf: {
    width: '48.5%',
    aspectRatio: 1,
    marginBottom: 10,
  },
  // "About this bird" (SpeciesFactsCard's 'sections' layout): one hairline
  // card of equal rows, a small label over each fact.
  aboutCard: {
    backgroundColor: PALETTE.cardAlt,
    borderWidth: 1,
    borderColor: PALETTE.cardBorder,
    borderRadius: 14,
    paddingHorizontal: 14,
  },
  aboutReferenceRow: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingVertical: 14,
  },
  aboutReferenceStats: {
    flex: 1,
  },
  aboutStat: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'baseline',
    paddingVertical: 3,
  },
  aboutStatLabel: {
    fontSize: 13,
    color: PALETTE.mutedText,
  },
  aboutStatValue: {
    flexShrink: 1,
    marginLeft: 12,
    fontSize: 13,
    fontWeight: '700',
    color: PALETTE.textOnDark,
  },
  aboutRow: {
    borderTopWidth: 1,
    borderTopColor: PALETTE.cardBorder,
    paddingVertical: 14,
  },
  aboutRowLabel: {
    fontSize: 12,
    fontWeight: '700',
    color: PALETTE.mutedText,
    textTransform: 'uppercase',
    letterSpacing: 0.6,
    marginBottom: 6,
  },
  // The rarity pips as a row of the card: no panel of their own.
  aboutRarityMeter: {
    backgroundColor: 'transparent',
    paddingVertical: 2,
    paddingHorizontal: 0,
    marginBottom: 0,
  },
  aboutRowText: {
    fontSize: 14,
    lineHeight: 21,
    color: PALETTE.textOnDark,
  },

  // Sighting locations: the map on a species page, its tile badges, the
  // full-screen map (SightingMapScreen.js) and the one-time prompt.
  sightingMapPreview: {
    height: 160,
    borderRadius: 12,
    overflow: 'hidden',
    borderWidth: 1,
    borderColor: PALETTE.cardBorder,
    backgroundColor: PALETTE.surface,
  },
  sightingMapFill: {
    ...StyleSheet.absoluteFillObject,
  },
  sightingMapExpandButton: {
    position: 'absolute',
    right: 8,
    bottom: 8,
    width: 44,
    height: 44,
    borderRadius: 22,
    backgroundColor: 'rgba(14, 17, 22, 0.82)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  galleryLocationBadge: {
    position: 'absolute',
    left: 5,
    bottom: 5,
    height: 22,
    paddingHorizontal: 7,
    borderRadius: 11,
    backgroundColor: 'rgba(14, 17, 22, 0.8)',
    flexDirection: 'row',
    alignItems: 'center',
  },
  galleryLocationBadgeIcon: {
    marginRight: 3,
  },
  galleryLocationBadgeText: {
    fontSize: 11,
    color: '#e6eef8',
  },
  sightingMapFull: {
    ...StyleSheet.absoluteFillObject,
  },
  sightingMapFitButton: {
    position: 'absolute',
    top: 16,
    right: 16,
    width: 44,
    height: 44,
    borderRadius: 22,
    backgroundColor: PALETTE.cardAlt,
    borderWidth: 1,
    borderColor: PALETTE.cardBorder,
    alignItems: 'center',
    justifyContent: 'center',
  },
  sightingMapCard: {
    position: 'absolute',
    left: 12,
    right: 12,
    bottom: 16,
    backgroundColor: PALETTE.card,
    borderWidth: 1,
    borderColor: PALETTE.cardBorder,
    borderRadius: 16,
    padding: 14,
  },
  sightingMapCardRow: {
    flexDirection: 'row',
    alignItems: 'center',
  },
  sightingMapCardThumb: {
    width: 72,
    height: 72,
    borderRadius: 10,
    backgroundColor: PALETTE.surface,
  },
  sightingMapCardText: {
    flex: 1,
    marginLeft: 12,
  },
  sightingMapCardTitle: {
    fontSize: 15,
    fontWeight: '700',
    color: PALETTE.textOnDark,
  },
  sightingMapCardSub: {
    fontSize: 13,
    color: PALETTE.mutedText,
    marginTop: 3,
  },
  sightingMapStepper: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    marginTop: 8,
  },
  sightingMapStepButton: {
    width: 44,
    height: 44,
    alignItems: 'center',
    justifyContent: 'center',
  },
  sightingMapStepText: {
    fontSize: 13,
    color: PALETTE.mutedText,
    minWidth: 56,
    textAlign: 'center',
  },
  sightingMapActions: {
    flexDirection: 'row',
    marginTop: 10,
  },

  // Debug builds only: the model's scores on a result (DebugScoresPanel.js)
  // and the identification totals in Settings (IdentificationStatsCard.js).
  debugScores: {
    backgroundColor: PALETTE.cardAlt,
    borderWidth: 1,
    borderColor: PALETTE.cardBorder,
    borderRadius: 14,
    padding: 12,
    marginBottom: 12,
  },
  debugScoresHeader: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: 6,
  },
  debugScoresTitle: {
    fontSize: 12,
    fontWeight: '700',
    color: PALETTE.mutedText,
  },
  debugScoresVerdict: {
    fontSize: 12,
    fontWeight: '700',
    color: PALETTE.primaryText,
  },
  debugScoresVerdictCompare: {
    color: PALETTE.accentText,
  },
  debugScoresVerdictLow: {
    color: PALETTE.mutedText,
  },
  debugScoresRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    paddingVertical: 2,
  },
  debugScoresName: {
    flex: 1,
    fontSize: 13,
    color: PALETTE.mutedText,
  },
  debugScoresNameTop: {
    color: PALETTE.textOnDark,
    fontWeight: '700',
  },
  debugScoresValue: {
    marginLeft: 12,
    fontSize: 13,
    fontFamily: 'monospace',
    color: PALETTE.mutedText,
  },
  debugStats: {
    backgroundColor: PALETTE.cardAlt,
    borderRadius: 14,
    padding: 14,
    marginBottom: 10,
  },
  debugStatsHeading: {
    fontSize: 12,
    fontWeight: '700',
    color: PALETTE.mutedText,
    marginTop: 12,
  },
  debugStatsTable: {
    marginTop: 6,
  },
  debugStatsRow: {
    flexDirection: 'row',
    alignItems: 'baseline',
    paddingVertical: 3,
  },
  debugStatsLabel: {
    flex: 1,
    fontSize: 13,
    color: PALETTE.textOnDark,
  },
  debugStatsValue: {
    width: 48,
    textAlign: 'right',
    fontSize: 13,
    fontWeight: '700',
    fontFamily: 'monospace',
    color: PALETTE.textOnDark,
  },
  debugStatsCount: {
    width: 40,
    textAlign: 'right',
    fontSize: 12,
    fontFamily: 'monospace',
    color: PALETTE.mutedText,
  },
  debugStatsActions: {
    flexDirection: 'row',
    marginTop: 8,
  },
  debugStatsButton: {
    flexDirection: 'row',
    alignItems: 'center',
    minHeight: 44,
    marginRight: 20,
  },
  debugStatsButtonText: {
    marginLeft: 6,
    fontSize: 14,
    fontWeight: '700',
    color: PALETTE.primaryText,
  },
  debugStatsButtonTextMuted: {
    color: PALETTE.mutedText,
  },

  // A photo's own page (SightingPhotoScreen.js): the photo heads the
  // card, bleeding to its edges, and the details follow in About rows.
  photoEntryCard: {
    overflow: 'hidden',
  },
  photoEntryPhoto: {
    marginHorizontal: -14,
    backgroundColor: PALETTE.surface,
  },
  photoEntryImage: {
    ...StyleSheet.absoluteFillObject,
  },
  photoEntryBadge: {
    position: 'absolute',
    left: 10,
    bottom: 10,
    height: 26,
    paddingHorizontal: 10,
    borderRadius: 13,
    backgroundColor: 'rgba(14, 17, 22, 0.8)',
    flexDirection: 'row',
    alignItems: 'center',
  },
  photoEntryBadgeText: {
    marginLeft: 5,
    fontSize: 12,
    fontWeight: '700',
    color: '#e6eef8',
  },
  photoEntryExpand: {
    position: 'absolute',
    right: 10,
    bottom: 10,
    width: 36,
    height: 36,
    borderRadius: 18,
    backgroundColor: 'rgba(14, 17, 22, 0.8)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  photoEntryRowFirst: {
    borderTopWidth: 0,
  },
  photoEntryValue: {
    fontSize: 15,
    fontWeight: '700',
    color: PALETTE.textOnDark,
  },
  photoEntrySub: {
    fontSize: 13,
    color: PALETTE.mutedText,
    marginTop: 3,
  },
  photoEntryMap: {
    height: 120,
    borderRadius: 10,
    overflow: 'hidden',
    borderWidth: 1,
    borderColor: PALETTE.cardBorder,
    backgroundColor: PALETTE.surface,
    marginTop: 10,
  },
  photoEntryLink: {
    flexDirection: 'row',
    alignItems: 'center',
    alignSelf: 'flex-start',
    minHeight: 44,
    marginBottom: -10,
  },
  photoEntryLinkText: {
    color: PALETTE.primaryText,
    fontSize: 14,
    fontWeight: '700',
    marginLeft: 6,
  },
  photoEntryMatchRow: {
    flexDirection: 'row',
    alignItems: 'center',
  },
  photoEntryMatchChip: {
    backgroundColor: PALETTE.primaryTint,
    borderRadius: 999,
    paddingHorizontal: 10,
    paddingVertical: 4,
    marginRight: 10,
  },
  photoEntryMatchChipLow: {
    backgroundColor: PALETTE.accentTint,
  },
  photoEntryMatchChipText: {
    color: PALETTE.primaryText,
    fontSize: 12,
    fontWeight: '700',
  },
  photoEntryMatchChipTextLow: {
    color: PALETTE.accentText,
  },
  photoEntryMatchPercent: {
    fontSize: 13,
    color: PALETTE.mutedText,
  },
  photoEntryDelete: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    alignSelf: 'center',
    minHeight: 44,
    paddingHorizontal: 16,
    marginTop: 12,
  },
  photoEntryDeleteText: {
    color: PALETTE.mutedText,
    fontSize: 14,
    fontWeight: '700',
    marginLeft: 8,
  },
  locationPromptIcon: {
    width: 64,
    height: 64,
    borderRadius: 32,
    backgroundColor: PALETTE.primaryTint,
    alignItems: 'center',
    justifyContent: 'center',
    alignSelf: 'center',
    marginBottom: 14,
  },
  locationPromptBody: {
    fontSize: 14,
    lineHeight: 21,
    color: PALETTE.mutedText,
    textAlign: 'center',
    marginBottom: 8,
  },
  locationPromptPrimary: {
    backgroundColor: PALETTE.primaryFill,
    borderRadius: 14,
    paddingVertical: 14,
    alignItems: 'center',
    marginTop: 14,
    marginBottom: 10,
  },
  locationPromptSecondary: {
    backgroundColor: PALETTE.cardAlt,
    borderRadius: 14,
    paddingVertical: 14,
    alignItems: 'center',
    marginBottom: 12,
  },
  locationPromptFootnote: {
    fontSize: 12,
    color: PALETTE.mutedText,
    textAlign: 'center',
  },

  PALETTE,
  });
}
