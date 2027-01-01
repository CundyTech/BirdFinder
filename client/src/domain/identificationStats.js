import { toDisplayPercent, resultBand } from './prediction';

// Each entry in the debug identification log (services/identificationLog.js)
// has the band the result fell in and what happened after.
//
// Bands (resultBand() in prediction.js):
//   matched     strong match, saved straight away
//   compared    unsure: the swipe matcher asked the user to pick
//   unmatched   "We couldn't identify this image", nothing saved
//
// Outcomes start as the band, then record the user's choice in the swipe
// matcher (opened for an unsure result, or by doubting a strong match):
//   pickedTop   they chose the model's top guess
//   pickedOther they chose one of the other candidates
//   none        they said none of the candidates was their bird
export const BANDS = ['matched', 'compared', 'unmatched'];
const CHOICES = ['pickedTop', 'pickedOther', 'none'];

const BAND_FOR_RESULT = { match: 'matched', compare: 'compared', unrecognized: 'unmatched' };

// Top-score ranges by their lowest percent, highest first. Each runs up to
// the one above it (or 100).
export const SCORE_BANDS = [90, 80, 60, 40, 0];

export function initialBand(result) {
  return BAND_FOR_RESULT[resultBand(result)];
}

export function outcomeForPick(entryTop, pickedClass) {
  return entryTop?.[0]?.class === pickedClass ? 'pickedTop' : 'pickedOther';
}

function percentOf(count, total) {
  return total === 0 ? 0 : Math.round((count / total) * 100);
}

function choiceCounts(entries) {
  const counts = Object.fromEntries(CHOICES.map((key) => [key, 0]));
  entries.forEach((entry) => {
    if (entry.outcome in counts) counts[entry.outcome] += 1;
  });
  return counts;
}

// Totals for the Settings debug panel: how photos split across the three
// bands, how the swipe matcher's choices went, and how often a strong
// match was corrected.
export function summarizeIdentifications(entries) {
  const total = entries.length;
  const byBand = Object.fromEntries(BANDS.map((band) => [band, entries.filter((e) => e.band === band)]));
  const ranges = SCORE_BANDS.map((min, i) => ({ min, max: i === 0 ? 100 : SCORE_BANDS[i - 1], count: 0 }));
  let scoreSum = 0;

  entries.forEach((entry) => {
    const percent = toDisplayPercent(entry.top?.[0]?.score);
    scoreSum += percent;
    const range = ranges.find((r) => percent >= r.min);
    if (range) range.count += 1;
  });

  const compared = byBand.compared.length;
  const comparedChoices = choiceCounts(byBand.compared);
  const matchedChoices = choiceCounts(byBand.matched);
  const corrected = matchedChoices.pickedOther + matchedChoices.none;

  return {
    total,
    bands: BANDS.map((band) => ({ band, count: byBand[band].length, percent: percentOf(byBand[band].length, total) })),
    compared: {
      total: compared,
      choices: CHOICES.map((choice) => ({ choice, count: comparedChoices[choice], percent: percentOf(comparedChoices[choice], compared) })),
      unanswered: compared - CHOICES.reduce((sum, choice) => sum + comparedChoices[choice], 0),
    },
    corrected,
    correctedPercent: percentOf(corrected, byBand.matched.length),
    meanTopPercent: total === 0 ? 0 : Math.round((scoreSum / total) * 10) / 10,
    ranges: ranges.map((r) => ({ ...r, percent: percentOf(r.count, total) })),
  };
}

function csvField(value) {
  const text = value === null || value === undefined ? '' : String(value);
  return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

// One row per identification, oldest first, for a spreadsheet.
export function identificationsToCsv(entries) {
  const header = ['time', 'band', 'outcome', 'picked', 'top1', 'top1_pct', 'top2', 'top2_pct', 'top3', 'top3_pct'];
  const rows = [...entries].reverse().map((entry) => {
    const top = entry.top || [];
    const cells = [entry.at, entry.band, entry.outcome, entry.pickedClass || ''];
    for (let i = 0; i < 3; i += 1) {
      cells.push(top[i]?.class || '', top[i] ? toDisplayPercent(top[i].score) : '');
    }
    return cells.map(csvField).join(',');
  });
  return [header.join(','), ...rows].join('\n');
}
