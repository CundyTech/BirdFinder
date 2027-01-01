---
name: Bird Finder UK
description: A pocket field journal for casual UK birders. Photograph a bird, find out what it is, and add it to your collection.
colors:
  moss-green: "#1f9d6b"
  moss-green-deep: "#17805a"
  gorse-amber: "#f59e0b"
  alert-red: "#f44336"
  night-slate: "#0e1116"
  peat: "#0f1720"
  slate-card: "#131722"
  slate-card-raised: "#1b2430"
  slate-hairline: "#232c38"
  lichen-grey: "#9aa6b2"
  pale-sky: "#e6eef8"
  mist: "#f4f6f9"
  mist-surface: "#eef1f5"
  paper: "#ffffff"
  mist-hairline: "#dfe4ea"
  stone-grey: "#5b6672"
  ink: "#12161c"
  moss-text-light: "#136b4c"
  moss-text-dark: "#2fb37d"
  gorse-text-light: "#8a5200"
  alert-text-light: "#b71c1c"
  alert-text-dark: "#ff6659"
typography:
  headline:
    fontFamily: "Roboto, system-ui, sans-serif"
    fontSize: "22px"
    fontWeight: 800
  title-large:
    fontFamily: "Roboto, system-ui, sans-serif"
    fontSize: "19px"
    fontWeight: 800
  title:
    fontFamily: "Roboto, system-ui, sans-serif"
    fontSize: "16px"
    fontWeight: 700
  body:
    fontFamily: "Roboto, system-ui, sans-serif"
    fontSize: "14px"
    fontWeight: 400
    lineHeight: 1.43
  body-small:
    fontFamily: "Roboto, system-ui, sans-serif"
    fontSize: "13px"
    fontWeight: 400
    lineHeight: 1.46
  caption:
    fontFamily: "Roboto, system-ui, sans-serif"
    fontSize: "12px"
    fontWeight: 400
  label:
    fontFamily: "Roboto, system-ui, sans-serif"
    fontSize: "11px"
    fontWeight: 700
    letterSpacing: "0.5px"
rounded:
  pip: "3px"
  xs: "8px"
  sm: "10px"
  md: "12px"
  lg: "14px"
  xl: "16px"
  2xl: "20px"
  hero: "24px"
  pill: "999px"
spacing:
  xxs: "4px"
  xs: "6px"
  sm: "8px"
  md: "12px"
  base: "14px"
  lg: "16px"
  gutter: "20px"
  xl: "24px"
  2xl: "32px"
components:
  button-primary:
    backgroundColor: "{colors.moss-green-deep}"
    textColor: "{colors.paper}"
    typography: "{typography.title}"
    rounded: "{rounded.md}"
    padding: "14px 20px"
  button-secondary:
    backgroundColor: "{colors.slate-card-raised}"
    textColor: "{colors.pale-sky}"
    typography: "{typography.title}"
    rounded: "{rounded.lg}"
    padding: "14px 20px"
  button-pill-match:
    backgroundColor: "{colors.moss-green-deep}"
    textColor: "{colors.paper}"
    rounded: "{rounded.pill}"
    padding: "14px 22px"
  card:
    backgroundColor: "{colors.slate-card-raised}"
    rounded: "{rounded.xl}"
    padding: "14px"
  card-hero:
    backgroundColor: "{colors.slate-card-raised}"
    rounded: "{rounded.hero}"
    padding: "32px 24px"
  modal-card:
    backgroundColor: "{colors.slate-card}"
    rounded: "{rounded.2xl}"
    padding: "24px"
  tile:
    backgroundColor: "{colors.slate-card-raised}"
    rounded: "{rounded.md}"
    padding: "16px"
  chip-species:
    backgroundColor: "{colors.peat}"
    textColor: "{colors.lichen-grey}"
    typography: "{typography.caption}"
    rounded: "{rounded.2xl}"
    padding: "6px 10px"
  badge-film:
    textColor: "{colors.gorse-amber}"
    rounded: "{rounded.md}"
    padding: "4px 8px"
  badge-confidence:
    backgroundColor: "{colors.moss-green-deep}"
    textColor: "{colors.paper}"
    rounded: "{rounded.2xl}"
    padding: "6px 12px"
  badge-confidence-low:
    backgroundColor: "{colors.gorse-amber}"
    textColor: "{colors.night-slate}"
    rounded: "{rounded.2xl}"
    padding: "6px 12px"
---

# Design System: Bird Finder UK

## Overview

**Creative North Star: "The Field Journal"**

It's a naturalist's notebook opened at dusk. The pages are quiet slate, the ink is moss green, and every sighting is stamped in gorse amber. The interface stays calm and lets the bird photo be the brightest thing on screen. The two brand colours are kept for the moments that matter: green for "go and identify", amber for things you've earned, things that are rare, and things to be careful about.

The journal is also a collection. Cards, tiles and trophies behave like physical things you keep. They're rounded, flat and sit on hairline borders, and when something is unlocked or caught its border changes to green or amber, like a stamp in the margin. On the home screen a faint line-drawn pattern of birds, feathers, nests and binoculars sits behind everything, like doodles at the edge of a notebook page.

Light and dark are equal partners. Every screen, texture and state is designed and checked in both, and neither theme is a derivative of the other. The journal is aimed at grown-up casual birders. It should never look cartoonish or childish, it should never look clinical or like a lab tool, and the collecting side should never feel like a casino or loot box.

**Key Characteristics:**
- Equal light and dark themes that switch only the neutral colours.
- One signature green, plus amber for rarity, rewards, Film and low confidence.
- Hairline borders instead of shadows.
- Rounded, tactile cards that change border colour when caught or unlocked.
- The system font in heavy weights. Hierarchy comes from weight, not from a display face.
- The bird photo is always the brightest thing on screen.

## Colors

Cool slate neutrals sit under one living green and one warm amber. Red is reserved for errors and the streak flame.

### Primary
- **Moss Green** (#1f9d6b): The signature colour, the same in both themes. Used for the main action on every screen (Take a Photo, Save sighting, This one), the logo mark, the confident-result badge, progress fills, caught-species borders, the selected settings row, and the Deep-Dive Lore panel. On low-opacity backgrounds it's used at 12 to 16% (`rgba(31, 157, 107, 0.12–0.16)`) for icon wells, caught chips and the loading orb.

### Secondary
- **Gorse Amber** (#f59e0b): The colour for earned and noticeable things: the Film badge, rarity pips, trophy progress, unlocked-trophy borders, the "Did you know?" label in the facts card, and the low-confidence result badge. On low-opacity backgrounds it's used at 12 to 18%.

### Brand text and fills
The brand colours are too light to use as text on every surface, so text, text-adjacent icons and solid buttons use these instead (`BRAND_TEXT`, `PRIMARY_FILL` in `client/src/styles.js`). Each passes WCAG AA (4.5:1) on its theme's backgrounds and on the brand tints.
- **Deep Moss** (#17805a): the fill for every solid green button and the confidence badge, in both themes. White text on it is 4.9:1.
- **Moss text**: #136b4c in light, #2fb37d in dark. Links, counts, the save status and other green text.
- **Gorse text**: #8a5200 in light, #f59e0b in dark. The Film badge, the "Did you know?" label and other amber text.
- **Alert text**: #b71c1c in light, #ff6659 in dark. The streak count and error titles.

### Tertiary
- **Alert Red** (#f44336): Errors (the error card title and the failed-health banner) and the streak flame badge, on a 12 to 14% tint.

### Neutral (dark)
- **Night Slate** (#0e1116): The app background. The source defines it as `rgb(14, 17, 22)`. It's also the splash background and the icon colour on badges.
- **Peat** (#0f1720): Recessed surfaces inside cards: image wells, the rarity row, prey and predator boxes, the migration map, species chips, and progress tracks.
- **Slate Card** (#131722): Modal and dialog cards, placeholder and error cards.
- **Slate Card Raised** (#1b2430): Everyday cards and tiles: the hero card, menu tiles, species tiles, trophy and facts cards, settings rows, and secondary buttons.
- **Slate Hairline** (#232c38): The 1px border that takes the place of shadows. Also used for dividers between stat rows.
- **Lichen Grey** (#9aa6b2): Muted text: subtitles, captions, section labels, and uncaught species names.
- **Pale Sky** (#e6eef8): Primary text. In code it's `textOnDark`, which is the primary text colour in either theme.

### Neutral (light)
- **Mist** (#f4f6f9): The app background.
- **Mist Surface** (#eef1f5): Recessed surfaces, and also everyday cards (`cardAlt`). In light mode, cards and wells share this colour and are told apart by the hairline.
- **Paper** (#ffffff): Modal cards, and text on Moss Green in both themes.
- **Mist Hairline** (#dfe4ea): The 1px border.
- **Stone Grey** (#5b6672): Muted text.
- **Ink** (#12161c): Primary text.

### Named Rules
**The One Green Rule.** Moss Green marks the main action and "caught" state. A screen has one solid green button. Everything else that's green is a low-opacity tint or a border.

**The Amber Means Earned Rule.** Amber is for rarity, rewards, Film and caution. It is never used for a plain action button, so its warmth keeps that meaning.

**The Brand Is Constant Rule.** The three brand colours keep the same values in light and dark for fills, tints, borders, pips and graphics (`BRAND` in `client/src/styles.js`). Text is the exception: it uses the brand text colours, which are tuned per theme so they stay readable.

**The One Wash Rule.** Brand washes behind icons, chips, badges and boxes use the palette tints (`primaryTint`, `accentTint`, `dangerTint`, 14%), never a literal rgba, so the same meaning always reads the same.

**The Text Passes Rule.** No text uses a raw brand colour. Green, amber and red text, and the icons that sit beside it, come from `primaryText`, `accentText` and `dangerText`; solid green buttons use `primaryFill` with `onPrimary` text.

## Typography

**Display Font:** none. The app uses the system face (Roboto on Android, San Francisco on iOS).
**Body Font:** the system face.

**Character:** One familiar face, set heavy. Titles go to weight 800 and body text stays at 400, so a heading reads like a confident handwritten entry heading and the notes underneath read quietly. Small uppercase labels with spaced-out letters act like the printed field names on a journal page.

### Hierarchy
- **Headline** (800, 22px): The hero title on the home screen ("Identify a Bird") and the bird's name heading an identification result.
- **Title Large** (800, 19–20px): Screen titles, brand title, trophy category titles, swipe-matcher title, and the species name on swipe cards.
- **Title** (700–800, 16–18px): Tile names, trophy names, loading headline (18), modal titles (18), and button text (15–16).
- **Body** (400, 14px, line height 20): Hero subtitle, error text, and empty states.
- **Body Small** (400, 13px, line height 19): Fun facts, lore, tile subtitles, and stat rows.
- **Caption** (400, 12px): Subtitles under titles, progress text, and modal option descriptions.
- **Label** (700, 11–13px, letter spacing 0.4–0.8px, UPPERCASE): Section labels ("YOUR COLLECTION"), the loading eyebrow, fun fact, deep-dive, prey and predator labels, and photo captions.
- **Scientific names** are 13px *italic* in muted text. Italic is used only for scientific names and for the "resident" migration note.

### Named Rules
**The Weight Carries Hierarchy Rule.** Make a heading stand out with weight (700 → 800) before size. Don't bring in a second typeface for headings.

**The Scale-With-System Rule.** Sizes are React Native font units, so they follow the user's system font-size setting. Never turn off `allowFontScaling` on text that matters.

## Layout

The layout is a single scrolling column with a 20px side gutter (`scrollContainer`, the header and sub-headers). Spacing follows a loose 4px rhythm: 4/6/8 inside components, 10/12/14 between related items, 16/20/24 between groups, and 26–32 between sections. Cards in a vertical stack sit 12–14px apart.

- **Home:** brand header, then a centred hero card (photo button), then an uppercase section label, then stacked menu tiles. The bird pattern sits behind it all.
- **Sub-screens** (Sightings Log, Species Gallery, Trophy Cabinet, Settings): a back button and title in the sub-header, then content.
- **Species page:** a journal entry, top to bottom. The sub-header names the bird once (common name, scientific name in italics below), then "Your sightings" (photos, then the map of where they were taken), then "About this bird". Sections sit 28px apart. "About this bird" is one Slate Card Raised card of equal rows separated by hairlines, each a small uppercase label over its content, with no boxes inside it: the reference photo with family and order, then UK rarity, Did you know, Eats, Eaten by and Migration. The identification result uses the same facts card, under a heading that names the bird (Headline size, scientific name in italics below) with the match badge, any new-species stamp and the "Not right? Compare" link in one row beneath it. A Possible match adds one muted line under that row saying what it asks of the user. The reference photo carries a one-line 11px muted credit ("Photo: creator, licence") under its row.
- **Grids:** species tiles in two columns (48% wide), and the photo gallery in three columns (31.5%), with one photo filling the row (4:3) and two sharing it. The trophy species list is wrapping chips with 8px gaps.
- **Result:** a full-width hero photo (aspect 1.3) that extends past the gutter, followed by badges, facts and a footer action row above a hairline.
- **Sheets:** short choices and explanations (Out of Film, Perks, frames, the Film explainer) are Material bottom sheets: they slide up from the bottom edge (250ms ease-out, or appear in place with Reduce Motion), have a grab handle and 24px top corners, sit on a 72% black backdrop that closes them when tapped, and are capped at the 560dp column width. The full-screen photo lightbox uses a 94% backdrop.

The app is locked to portrait and designed for phones. On wider windows (tablets, unfolded foldables, split-screen) every screen sits in a centred column capped at 560dp, and dialogs at 440dp, rather than stretching. Sizes that depend on the screen come from `useWindowDimensions`, never from a width read once at launch.

## Elevation & Depth

The system is flat and has no drop shadows anywhere. Depth comes from three things: tonal steps (background → raised card → recessed well), a 1px hairline border on cards and tiles, and tinted backgrounds for highlighted areas. The only overlays are modal backdrops (black at 72% for dialogs, 94% for the lightbox).

### Named Rules
**The Hairline Not Shadow Rule.** A card is raised with a 1px Slate Hairline border and one tonal step, never with `elevation` or `shadow*`.

**The Stamp Rule.** A change of state shows as a change of border colour: green when caught or selected, amber when unlocked. Don't add a glow, extra lift or a badge on top.

## Shapes

Everything is softly rounded and nothing has square corners. Radius grows with the size of the container: progress pips and bars use 2–4px, image wells and small badges 8–10px, buttons and tiles 12–14px, content cards 16px, modals and swipe cards 20px, the hero card 24px, and match buttons and chips are fully rounded pills. Images inside a card use a radius 2–6px smaller than the card so the corners nest.

Circles are used for icon wells (hero 72px, trophy 48px), round icon buttons (back, swipe arrows, lightbox close), status dots and the loading orb. Rarity is shown as small segment bars (18×9px, radius 3) rather than dots.

## Components

### Buttons
Big, solid and easy to hit with a thumb.
- **Shape:** gently rounded (12px for the hero and main action buttons, 14px for result and save buttons).
- **Primary:** Deep Moss background (#17805a), white weight-700 text, 14–16px vertical padding. Usually full width.
- **Secondary:** Slate Card Raised background with primary text, the same shape as primary. It sits next to the primary button in the result footer.
- **Saved state:** the save button turns into a raised slate card with a green 1px border and green text.
- **Match pill:** a fully rounded pill, green, with an icon and text, used in the swipe matcher.
- **Text links:** green, weight 600–700, 12–13px, used for "Retry" and "Not right? Compare". Underlined only on the compare link.
- **Round icon buttons:** circular, Slate Card Raised, optional hairline border (back 36px, swipe arrows 44px, lightbox close 40px on 12% white).
- **Pressed:** handled by React Native's default `TouchableOpacity` fade. There's no custom pressed or focus style.

### Icons
One family: Material Community Icons (`@expo/vector-icons`), using outline variants where one exists so line weights match. Icons beside text take that text's colour token.

### Chips
- **Species chip:** a pill on Peat with muted 12px text and a small icon. **Caught:** a 16% green tint, primary text at weight 600.

### Badges
- **Film badge:** a 14% amber tint with amber 13px/700 text and a film icon, 12px radius.
- **Streak badge:** the same shape on a 14% red tint with red text and a flame.
- **Confidence badge:** a green pill with white text. **Low confidence:** an amber pill with Night Slate text.
- **Count badge:** a small dark scrim (`rgba(14, 17, 22, 0.75)`) with white 11px/700 text in a corner of a photo.

### Cards / Containers
- **Corner Style:** 16px for content cards, 12px for tiles, 24px for the hero card, 20px for modals.
- **Background:** Slate Card Raised. Modals use Slate Card.
- **Shadow Strategy:** none (see Elevation & Depth).
- **Border:** 1px Slate Hairline. Green when caught or selected, amber when unlocked.
- **Internal Padding:** 14px standard, 16px for tiles, 24px for modals, 32/24px for the hero card.
- **Recessed wells:** Peat, 10–12px radius, 10–12px padding, used for stats, rarity, prey and predators, and maps.

### Navigation
- **Main header:** transparent. A 40px logo mark (green, 12px radius, which can wear an earned frame and a reward badge), title and subtitle, then the streak and Film badges and a settings icon. With a large system font (1.2x and up) or a window under 360dp, the badges move under the subtitle so the name keeps a full line; text is never shrunk to fit.
- **Sub-header:** a 36px round back button, a 19px/800 title and a caption subtitle.
- There is no bottom navigation bar. Navigation goes from the home tiles into sub-screens and back.

### Rarity Meter (signature)
Five segment pips (18×9px, radius 3, 5px gap). Filled pips are amber and empty ones are a 25% Lichen Grey tint, so they show up on any background. The tier label is right-aligned in 13px/700. A smaller version (11×6px) appears on species tiles.

### Trophy Card (signature)
A raised card with a 48px round icon well, a 16px/800 name, caption progress and a 6px amber progress bar. When unlocked, the border turns amber and the icon well gets an 18% amber tint. A 22px reward badge on the icon shows what the trophy grants. Tapping the card expands it to show a wrapping list of species chips.

### Swipe Matcher (signature)
Shown when the top guess is between 40% and 80%, or when the user doubts a result. A 20px-radius card shows your photo and a reference photo side by side (square, radius 14), with the candidate name in 20px/800. You drag it left or right with rotation. A release past 25% of the window width throws the card off on the side it was thrown: a slow release or an arrow tap accelerates away over 220ms (ease-in), a flick keeps its own speed (80–220ms, linear), and "next" always leaves left. Anything less springs back (friction 6). The next candidate fades in over 180ms (ease-out), with all candidates' reference photos prefetched so they arrive with the card. A swap in progress ignores further taps and grabs. With Reduce Motion (Remove animations) on there is no rotation or fling: the card fades out over 100ms and the next fades in, and a short drag settles back over 150ms without a bounce. The first card carries a small "Best guess" pill under the name. Under the reference photo an 11px muted line credits it ("Photo: creator, licence"), or says it needs a connection when neither an online nor a bundled photo is available. Reference photos are only ever CC0 or CC BY: iNaturalist's when its licence allows, otherwise the one bundled with the app. Below the card are round arrow buttons, a green "This one" pill and a row of 52px thumbnails of every candidate, the current one outlined in green, each tappable to jump to it. When the photo is already saved, a row under the hint says so, with an outlined "Keep {name}" pill that returns to the result unchanged.

### New Species Stamp (signature)
The mark a species gets the first time it enters the Sightings Log, and only then: a pill with a seal icon reading "New species · 4 of 60", in a 1.5px stamp border on a 12% tint. It's green, or amber with the tier appended ("· Very rare") for Rare and Very rare finds, following the Amber Means Earned rule. It presses in once (1.18× to 1× over 260ms, ease-out, no bounce) and then sits still; with Reduce Motion it fades in. The save snackbar says "New species for your log: …" at the same moment. Repeat sightings get neither, so the moment keeps its meaning. Undo or Choose again removes it along with the sighting.

**The Stamp Not Fanfare Rule.** Progress is acknowledged with a mark, not a celebration: no confetti, sound, haptics or full-screen reveal.

### Frames
Five earned SVG photo frames (floral, wood, polaroid, calendar, baroque) that wrap the photo in the full-screen lightbox, sized to each frame's own aspect ratio. They're the main decorative touch and appear only on photos the user has collected.

## Do's and Don'ts

### Do:
- **Do** design and judge every screen in both light and dark, including decorative textures like the home bird pattern, which needs a stroke colour for each theme.
- **Do** take every colour from `PALETTE` (`useAppStyles()`), so both themes resolve correctly.
- **Do** use one solid Moss Green action per screen. Make other emphasis a tint or a border.
- **Do** keep amber for rarity, rewards, Film and caution.
- **Do** raise cards with a 1px hairline and a tonal step, and show caught or unlocked state with a border colour change.
- **Do** use white (#ffffff) text on Deep Moss buttons and Night Slate text on Gorse Amber fills.
- **Do** keep heading weight at 700–800 and use uppercase spaced labels only for small field names (11–13px).
- **Do** give every touch target at least 48×48dp, padding the hit area with `hitSlop` where the visible control is smaller.
- **Do** let the bird photo be the brightest, most saturated thing on screen.

### Don't:
- **Don't** add drop shadows or Android `elevation` to cards, tiles or buttons.
- **Don't** hard-code dark-only colours (`#ffffff` text, `#2a2a2a` panels, `#b9c6dc`) in components. They break the light theme.
- **Don't** make it look cartoonish or childish: no bubbly mascots, primary-colour kids'-game styling or novelty fonts.
- **Don't** make it look clinical: no dense data tables or lab-tool layouts. Species facts stay short and friendly.
- **Don't** make rewards or Film look like a casino: no confetti storms, flashing loot reveals, countdown pressure or pushy upsell styling around the unlock.
- **Don't** bring in a second typeface. Hierarchy comes from weight within the system font.
- **Don't** use Alert Red for anything except real errors and the streak flame.
