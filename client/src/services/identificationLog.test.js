import AsyncStorage from '@react-native-async-storage/async-storage';
import { loadIdentificationLog, logIdentification, setIdentificationOutcome, clearIdentificationLog } from './identificationLog';

const top = [
  { class: 'Robin', score: 0.6 },
  { class: 'Dunnock', score: 0.3 },
  { class: 'Wren', score: 0.05 },
  { class: 'Chaffinch', score: 0.02 },
];

beforeEach(() => AsyncStorage.clear());

describe('identificationLog', () => {
  it('keeps the top three candidates, newest entry first', async () => {
    await logIdentification({ id: 'a', top, band: 'unmatched' });
    await logIdentification({ id: 'b', top, band: 'matched' });

    const entries = await loadIdentificationLog();
    expect(entries.map((e) => e.id)).toEqual(['b', 'a']);
    expect(entries[1]).toMatchObject({ band: 'unmatched', outcome: 'unmatched' });
    expect(entries[0].top.map((p) => p.class)).toEqual(['Robin', 'Dunnock', 'Wren']);
  });

  it('records what the user chose', async () => {
    await logIdentification({ id: 'a', top, band: 'matched' });
    await setIdentificationOutcome('a', 'pickedOther', 'Dunnock');

    const [entry] = await loadIdentificationLog();
    expect(entry).toMatchObject({ outcome: 'pickedOther', pickedClass: 'Dunnock' });
  });

  it('keeps two quick writes', async () => {
    await Promise.all([
      logIdentification({ id: 'a', top, band: 'matched' }),
      logIdentification({ id: 'b', top, band: 'matched' }),
    ]);
    expect(await loadIdentificationLog()).toHaveLength(2);
  });

  it('caps the log and can be cleared', async () => {
    const many = Array.from({ length: 505 }, (_, i) => ({ id: `${i}`, at: '', top: [], band: 'matched' }));
    await AsyncStorage.setItem('debug.identificationLog.v1', JSON.stringify(many));
    await logIdentification({ id: 'new', top, band: 'matched' });
    expect(await loadIdentificationLog()).toHaveLength(500);

    await clearIdentificationLog();
    expect(await loadIdentificationLog()).toEqual([]);
  });

  it('treats a damaged log as empty', async () => {
    await AsyncStorage.setItem('debug.identificationLog.v1', '{not json');
    expect(await loadIdentificationLog()).toEqual([]);
  });
});
