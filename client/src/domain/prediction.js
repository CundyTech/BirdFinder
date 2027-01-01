import { LOW_CONFIDENCE_THRESHOLD, UNRECOGNIZED_THRESHOLD } from '../config';

function maxScore(result) {
  if (!Array.isArray(result?.scores) || result.scores.length === 0) return 0;
  return Math.max(...result.scores);
}

// The model's ranked candidates, best first. Falls back to a single
// candidate built from predicted_class when the result has no ranked list.
export function getTopPredictions(result) {
  if (!result) return [];
  if (Array.isArray(result.top_predictions) && result.top_predictions.length > 0) {
    return result.top_predictions;
  }
  return [{ class: result.predicted_class, score: maxScore(result) }];
}

// Confidence as the percentage the result screen shows, rounded the same
// way, so "is this confident?" never disagrees with the number on screen.
export function toDisplayPercent(score) {
  return Number(((score || 0) * 100).toFixed(1));
}

export function isLowConfidence(score) {
  return toDisplayPercent(score) < LOW_CONFIDENCE_THRESHOLD;
}

// True when even the top guess is too unsure to offer: the result screen
// says it couldn't identify the photo and nothing is saved.
export function isUnrecognized(result) {
  const top = getTopPredictions(result);
  return top.length === 0 || toDisplayPercent(top[0].score) < UNRECOGNIZED_THRESHOLD;
}

// True when the top guess isn't confident but isn't hopeless either, and
// there are other candidates to compare it against: the user picks the
// right one in the swipe matcher before anything is saved.
export function needsComparison(result) {
  const top = getTopPredictions(result);
  return top.length > 1 && isLowConfidence(top[0].score) && !isUnrecognized(result);
}

// Which of the three outcomes a result gets: 'match' (saved straight
// away), 'compare' (the swipe matcher) or 'unrecognized'. A lone
// candidate with no alternatives to compare is treated as a match.
export function resultBand(result) {
  if (isUnrecognized(result)) return 'unrecognized';
  return needsComparison(result) ? 'compare' : 'match';
}
