# Product

<!-- impeccable:product-schema 1 -->

## Platform

adaptive

Android ships today (Expo / React Native, built locally to an APK). iOS is planned, and each OS should feel native when it arrives. Until then, Android conventions take priority.

Phones, portrait only: a one-handed camera app used outdoors. Tablets and foldables get the phone layout in a centred column; there are no tablet-specific layouts.

## Users

Casual UK nature-lovers: people walking in gardens, parks and the countryside who see a bird and want to know what it is. They are not experts. They enjoy building a collection of what they've seen more than producing a precise record.

## Product Purpose

BirdFinder identifies a bird from a photo taken on the phone and turns each sighting into part of a personal collection. Success means a casual walker gets a quick answer they can trust, and comes back because collecting the next bird is fun.

## Positioning

Three things together, which neighbouring apps (Merlin, iNaturalist) don't combine:

- **A collecting loop.** Rarity tiers, a trophy cabinet, daily streaks, milestone perks and photo frames make spotting birds feel like filling a collection.
- **Offline, on-device identification.** The classifier runs on the phone. It works with no signal and the photo never leaves the device.
- **UK-focused and simple.** It covers a fixed roster of 60 common UK species, so results are quick and the choice is never a global catalogue.

## Operating Context

- Used outdoors, often one-handed, often in bright light or poor signal, with the bird about to fly off.
- Photos come from the in-app camera or, via "Choose from photos", from the gallery with a crop step. A gallery sighting is dated when the photo was taken, and only photos taken today count towards the streak.
- Core flow: take a photo → loading screen (minimum 5 s) → result. When top confidence is below 90 %, a swipe matcher lets the user compare candidates and confirm the right one.
- Collection surfaces: Sightings Log (life list), Species Gallery, Trophy Cabinet, Perks, Settings.
- Light, dark and system appearance are supported.

## Capabilities and Constraints

- Identification: bundled ONNX model (`client/assets/bird_classifier_model.onnx`) with `client/assets/labels.json`, top-5 results. It works offline.
- Online enrichment: species facts and UK observation counts (which drive rarity) come from the iNaturalist API and are cached. These parts need a connection, though identification itself doesn't.
- Rarity is relative to the 60-species roster: five equal tiers of 12 (Very rare → Very common), shown as 1–5 pips.
- **Film** is the identification budget: 5 to start, 2 free per day, +5 per rewarded ad (max 5 ads/day). Reroll tokens skip the Film cost once.
- Monetisation: rewarded ads (AdMob, still on test IDs) and a one-time "unlock forever" purchase that gives unlimited Film and removes ads. No server-side receipt verification.
- Milestone rewards: reroll tokens, streak protection tokens, deep-dive lore, and five frames (floral, wood, polaroid, calendar, baroque).
- All user-facing copy is in i18n (`client/src/i18n/locales/en/`). English only for now.
- The optional Go API in `api/` is not used by the app.

## Brand Commitments

- Store name: **Bird Finder UK**. Package `com.cundytech.birdfinder`.
- Terminology to keep: "Film", "Sightings Log", "Trophy Cabinet", "Perks", "Frames", "reroll", "streak".
- Existing icon, splash and adaptive icon assets in `client/assets/`.

## Evidence on Hand

- Training data: UK bird photos from GBIF (`model/images/`).
- No testimonials, ratings, download figures or accuracy benchmarks exist. Don't invent any.

## Product Principles

1. **Quick, trustworthy answer first.** The ID flow must stay fast and honest about uncertainty. Low confidence goes to the comparison flow and is never shown as a confident result.
2. **Collecting is the reason to return.** Rarity, trophies and streaks are core product, not decoration.
3. **Respect the casual user.** Plain language, no jargon, nothing that assumes expert knowledge.
4. **Monetisation never blocks the core moment.** Ads and the unlock are offered at natural points and are always optional.
5. **Works in the field.** No connection required to identify. Usable outdoors and with one hand.
