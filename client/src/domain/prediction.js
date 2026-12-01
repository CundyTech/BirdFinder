import { LOW_CONFIDENCE_THRESHOLD } from '../config';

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

// True when the top guess isn't confident and there are other candidates
// to compare it against: the user picks the right one in the swipe matcher
// before anything is saved. Otherwise the top guess is the answer.
export function needsComparison(result) {
  const top = getTopPredictions(result);
  return top.length > 1 && isLowConfidence(top[0].score);
}
