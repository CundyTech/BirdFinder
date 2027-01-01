import { initialBand, outcomeForPick, summarizeIdentifications, identificationsToCsv } from './identificationStats';

const entry = (band, scores, extra = {}) => ({
  id: `${band}-${scores[0]}-${extra.outcome || ''}`,
  at: '2027-01-01T10:00:00.000Z',
  band,
  outcome: band,
  top: scores.map((score, i) => ({ class: ['Robin', 'Dunnock', 'Wren'][i], score })),
  ...extra,
});

describe('initialBand', () => {
  it('follows the bands the result screen uses', () => {
    const result = (score) => ({ top_predictions: [{ class: 'a', score }, { class: 'b', score: 0.01 }] });
    expect(initialBand(result(0.95))).toBe('matched');
    expect(initialBand(result(0.6))).toBe('compared');
    expect(initialBand(result(0.2))).toBe('unmatched');
  });
});

describe('outcomeForPick', () => {
  it('tells keeping the top guess apart from choosing another', () => {
    const top = [{ class: 'Robin' }, { class: 'Dunnock' }];
    expect(outcomeForPick(top, 'Robin')).toBe('pickedTop');
    expect(outcomeForPick(top, 'Dunnock')).toBe('pickedOther');
  });
});

describe('summarizeIdentifications', () => {
  const entries = [
    entry('matched', [0.97]),
    entry('matched', [0.85], { outcome: 'pickedOther' }),
    entry('compared', [0.7], { outcome: 'pickedTop' }),
    entry('compared', [0.65], { outcome: 'pickedTop' }),
    entry('compared', [0.5], { outcome: 'none' }),
    entry('compared', [0.45]),
    entry('unmatched', [0.3]),
    entry('unmatched', [0.1]),
  ];

  it('splits photos across the three bands', () => {
    const stats = summarizeIdentifications(entries);
    expect(stats.total).toBe(8);
    expect(stats.bands).toEqual([
      { band: 'matched', count: 2, percent: 25 },
      { band: 'compared', count: 4, percent: 50 },
      { band: 'unmatched', count: 2, percent: 25 },
    ]);
    expect(stats.meanTopPercent).toBe(56.5);
  });

  it('breaks down the swipe page choices', () => {
    const { compared } = summarizeIdentifications(entries);
    expect(compared.total).toBe(4);
    expect(compared.choices).toEqual([
      { choice: 'pickedTop', count: 2, percent: 50 },
      { choice: 'pickedOther', count: 0, percent: 0 },
      { choice: 'none', count: 1, percent: 25 },
    ]);
    expect(compared.unanswered).toBe(1);
  });

  it('counts strong matches that were corrected', () => {
    const stats = summarizeIdentifications(entries);
    expect(stats.corrected).toBe(1);
    expect(stats.correctedPercent).toBe(50);
  });

  it('groups top scores into ranges', () => {
    const { ranges } = summarizeIdentifications(entries);
    expect(ranges.map((r) => [r.min, r.max, r.count])).toEqual([
      [90, 100, 1],
      [80, 90, 1],
      [60, 80, 2],
      [40, 60, 2],
      [0, 40, 2],
    ]);
  });

  it('is all zeros with nothing logged', () => {
    const stats = summarizeIdentifications([]);
    expect(stats.total).toBe(0);
    expect(stats.correctedPercent).toBe(0);
    expect(stats.compared.choices.every((c) => c.percent === 0)).toBe(true);
  });
});

describe('identificationsToCsv', () => {
  it('writes one row per photo, oldest first', () => {
    const csv = identificationsToCsv([
      entry('compared', [0.61, 0.25], { at: '2027-01-02T10:00:00.000Z', outcome: 'pickedOther', pickedClass: 'Dunnock' }),
      entry('unmatched', [0.3, 0.2, 0.1], { at: '2027-01-01T10:00:00.000Z' }),
    ]);

    expect(csv.split('\n')).toEqual([
      'time,band,outcome,picked,top1,top1_pct,top2,top2_pct,top3,top3_pct',
      '2027-01-01T10:00:00.000Z,unmatched,unmatched,,Robin,30,Dunnock,20,Wren,10',
      '2027-01-02T10:00:00.000Z,compared,pickedOther,Dunnock,Robin,61,Dunnock,25,,',
    ]);
  });
});
