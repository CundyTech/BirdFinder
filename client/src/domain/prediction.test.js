import { getTopPredictions, isLowConfidence, isUnrecognized, needsComparison, resultBand, toDisplayPercent } from './prediction';

describe('getTopPredictions', () => {
  it('returns the ranked list when the result has one', () => {
    const top = [{ class: 'Dunnock', score: 0.8 }, { class: 'Robin', score: 0.1 }];
    expect(getTopPredictions({ predicted_class: 'Dunnock', top_predictions: top })).toBe(top);
  });

  it('falls back to predicted_class with the highest score', () => {
    expect(getTopPredictions({ predicted_class: 'Dunnock', scores: [0.2, 0.7, 0.1] })).toEqual([
      { class: 'Dunnock', score: 0.7 },
    ]);
  });

  it('returns nothing for no result', () => {
    expect(getTopPredictions(null)).toEqual([]);
  });
});

describe('confidence', () => {
  it('rounds to the one-decimal percentage shown on screen', () => {
    expect(toDisplayPercent(0.79996)).toBe(80);
    expect(isLowConfidence(0.79996)).toBe(false);
    expect(isLowConfidence(0.7994)).toBe(true);
  });
});

describe('needsComparison', () => {
  const ranked = (topScore) => ({
    predicted_class: 'Dunnock',
    top_predictions: [
      { class: 'Dunnock', score: topScore },
      { class: 'Robin', score: 0.05 },
    ],
  });

  it('is true for a low-confidence result with alternatives', () => {
    expect(needsComparison(ranked(0.6))).toBe(true);
  });

  it('is false for a confident result', () => {
    expect(needsComparison(ranked(0.95))).toBe(false);
  });

  it('is false when there is nothing to compare against', () => {
    expect(needsComparison({ predicted_class: 'Dunnock', scores: [0.5] })).toBe(false);
  });

  it('is false when even the top guess is too unsure to offer', () => {
    expect(needsComparison(ranked(0.3))).toBe(false);
  });
});

describe('resultBand', () => {
  const ranked = (topScore) => ({
    top_predictions: [
      { class: 'Dunnock', score: topScore },
      { class: 'Robin', score: 0.05 },
    ],
  });

  it('saves at 80% or more, compares from 40%, and gives up below that', () => {
    expect(resultBand(ranked(0.8))).toBe('match');
    expect(resultBand(ranked(0.7999))).toBe('match');
    expect(resultBand(ranked(0.79))).toBe('compare');
    expect(resultBand(ranked(0.4))).toBe('compare');
    expect(resultBand(ranked(0.399))).toBe('unrecognized');
  });

  it('treats a lone unsure candidate as a match unless it is under 40%', () => {
    expect(resultBand({ predicted_class: 'Dunnock', scores: [0.6] })).toBe('match');
    expect(resultBand({ predicted_class: 'Dunnock', scores: [0.2] })).toBe('unrecognized');
    expect(isUnrecognized({ predicted_class: 'Dunnock', scores: [0.2] })).toBe(true);
  });
});
