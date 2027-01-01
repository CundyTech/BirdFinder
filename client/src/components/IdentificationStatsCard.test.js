import React from 'react';
import renderer, { act } from 'react-test-renderer';
import { Text, TouchableOpacity, Share, Alert } from 'react-native';
import AsyncStorage from '@react-native-async-storage/async-storage';
import IdentificationStatsCard from './IdentificationStatsCard';
import DebugScoresPanel from './DebugScoresPanel';
import { logIdentification, setIdentificationOutcome } from '../services/identificationLog';

jest.mock('@expo/vector-icons', () => ({ MaterialCommunityIcons: 'MaterialCommunityIcons' }));
jest.mock('react-redux', () => ({ ...jest.requireActual('react-redux'), useSelector: (select) => select({ settings: { theme: 'dark' } }) }));

const texts = (root) => root.findAllByType(Text).map((node) => [].concat(node.props.children).join(''));
const button = (root, label) =>
  root.find((n) => n.type === TouchableOpacity && n.findAllByType(Text).some((t) => [].concat(t.props.children).join('') === label));

async function render(element) {
  let tree;
  await act(async () => {
    tree = renderer.create(element);
  });
  return tree.root;
}

beforeEach(() => AsyncStorage.clear());
afterEach(() => jest.restoreAllMocks());

describe('IdentificationStatsCard', () => {
  it('says when nothing has been identified yet', async () => {
    const root = await render(<IdentificationStatsCard />);
    expect(texts(root)).toContain('No photos identified in this build yet.');
  });

  it('splits photos across saved, the swipe page and unidentified', async () => {
    await logIdentification({ id: 'a', top: [{ class: 'Robin', score: 0.95 }], band: 'matched' });
    await logIdentification({ id: 'b', top: [{ class: 'Robin', score: 0.6 }], band: 'compared' });
    await setIdentificationOutcome('b', 'pickedTop', 'Robin');
    await logIdentification({ id: 'c', top: [{ class: 'Wren', score: 0.5 }], band: 'compared' });
    await logIdentification({ id: 'd', top: [{ class: 'Wren', score: 0.2 }], band: 'unmatched' });
    const root = await render(<IdentificationStatsCard />);

    const shown = texts(root);
    expect(shown).toContain('4 photos · average top score 56.3%');
    expect(shown).toEqual(
      expect.arrayContaining([
        'Saved straight away (80%+)',
        'Swipe page (40 to 80%)',
        "Couldn't identify (under 40%)",
        'On the swipe page',
        'Chose the top guess',
        'Left without choosing',
        '90 to 100%',
        'Under 40%',
      ])
    );
  });

  it('shares the log as CSV', async () => {
    const share = jest.spyOn(Share, 'share').mockResolvedValue({});
    await logIdentification({ id: 'a', top: [{ class: 'Robin', score: 0.95 }], band: 'matched' });
    const root = await render(<IdentificationStatsCard />);

    act(() => button(root, 'Share as CSV').props.onPress());

    expect(share.mock.calls[0][0].message).toMatch(/^time,band,outcome,picked,top1/);
  });

  it('asks before resetting', async () => {
    const alert = jest.spyOn(Alert, 'alert').mockImplementation(() => {});
    await logIdentification({ id: 'a', top: [{ class: 'Robin', score: 0.95 }], band: 'matched' });
    const root = await render(<IdentificationStatsCard />);

    act(() => button(root, 'Reset').props.onPress());
    await act(async () => alert.mock.calls[0][2].find((b) => b.style === 'destructive').onPress());

    expect(texts(root)).toContain('No photos identified in this build yet.');
  });
});

describe('DebugScoresPanel', () => {
  it("lists the model's scores against the threshold", async () => {
    const result = {
      top_predictions: [
        { class: 'European_Robin', score: 0.612 },
        { class: 'Dunnock', score: 0.25 },
      ],
    };
    const root = await render(<DebugScoresPanel result={result} />);

    expect(texts(root)).toEqual(expect.arrayContaining(['Swipe page: 40 to 80%', '61.2%', '25.0%']));
  });
});
