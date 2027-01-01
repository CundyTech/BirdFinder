import React from 'react';
import renderer, { act } from 'react-test-renderer';
import { Text, TouchableOpacity, Image } from 'react-native';
import ResultCard from './ResultCard';

jest.mock('@expo/vector-icons', () => ({ MaterialCommunityIcons: 'MaterialCommunityIcons' }));
jest.mock('react-redux', () => ({ ...jest.requireActual('react-redux'), useSelector: (select) => select({ settings: { theme: 'dark' } }) }));
jest.mock('./SpeciesFactsCard', () => () => null);
jest.mock('../services/birdInfoApi', () => ({
  useGetSpeciesInfoQuery: (id) => ({ data: id === 'European_Goldfinch' ? { commonName: 'European Goldfinch', scientificName: 'Carduelis carduelis' } : undefined }),
}));
jest.mock('./NewSpeciesStamp', () => () => null);
jest.mock('../hooks/useSpeciesRarity', () => () => null);
// The matcher's own behaviour has its own tests; here it only needs to
// report a pick or "none".
jest.mock('./SwipeMatcher', () => {
  const React = require('react');
  return (props) => React.createElement('SwipeMatcher', props, props.notice);
});

const result = (topScore) => ({
  top_predictions: [
    { class: 'European_Goldfinch', score: topScore },
    { class: 'Eurasian_Siskin', score: 0.05 },
    { class: 'Eurasian_Greenfinch', score: 0.02 },
  ],
});

function render(props) {
  let tree;
  act(() => {
    tree = renderer.create(<ResultCard uri="file:///bird.jpg" onSave={jest.fn()} onUnsave={jest.fn()} {...props} />);
  });
  return tree;
}

const texts = (root) => root.findAllByType(Text).map((node) => [].concat(node.props.children).join(''));
const press = (root, label) =>
  act(() => root.find((n) => n.type === TouchableOpacity && n.props.accessibilityLabel === label).props.onPress());
const matcher = (root) => root.find((n) => n.type === 'SwipeMatcher');

beforeEach(() => jest.spyOn(Image, 'getSize').mockImplementation((uri, onSize) => onSize(400, 300)));
afterEach(() => jest.restoreAllMocks());

describe('ResultCard comparing a saved match', () => {
  const compare = 'Not the right bird, compare it with the other likely birds';

  it('keeps the sighting saved while comparing', () => {
    const onUnsave = jest.fn();
    const tree = render({ result: result(0.95), savedSpeciesId: 'European_Goldfinch', onUnsave });

    press(tree.root, compare);

    expect(onUnsave).not.toHaveBeenCalled();
    expect(texts(tree.root)).toContain('Saved as European Goldfinch for now. Choosing another bird replaces it.');
  });

  it('keeps the saved bird and goes back to the result without choosing again', () => {
    const onSave = jest.fn();
    const onUnsave = jest.fn();
    const tree = render({ result: result(0.95), savedSpeciesId: 'European_Goldfinch', onSave, onUnsave });

    press(tree.root, compare);
    press(tree.root, 'Keep European Goldfinch and go back to the result');

    expect(tree.root.findAll((n) => n.type === 'SwipeMatcher')).toHaveLength(0);
    expect(texts(tree.root)).toContain('Strong match');
    expect(onSave).not.toHaveBeenCalled();
    expect(onUnsave).not.toHaveBeenCalled();
  });

  it('replaces the sighting when a different bird is picked', () => {
    const onSave = jest.fn();
    const onUnsave = jest.fn();
    const tree = render({ result: result(0.95), savedSpeciesId: 'European_Goldfinch', onSave, onUnsave });

    press(tree.root, compare);
    act(() => matcher(tree.root).props.onMatch('Eurasian_Siskin'));

    expect(onUnsave).toHaveBeenCalledTimes(1);
    expect(onSave).toHaveBeenCalledWith('Eurasian_Siskin', 0.05);
  });

  it('changes nothing when the saved bird is picked again', () => {
    const onSave = jest.fn();
    const onUnsave = jest.fn();
    const tree = render({ result: result(0.95), savedSpeciesId: 'European_Goldfinch', onSave, onUnsave });

    press(tree.root, compare);
    act(() => matcher(tree.root).props.onMatch('European_Goldfinch'));

    expect(onUnsave).not.toHaveBeenCalled();
    expect(onSave).not.toHaveBeenCalled();
  });

  it('removes the sighting only for "None of these", and can compare again', () => {
    const onUnsave = jest.fn();
    const tree = render({ result: result(0.95), savedSpeciesId: 'European_Goldfinch', onUnsave });

    press(tree.root, compare);
    act(() => matcher(tree.root).props.onNoMatch());
    expect(onUnsave).toHaveBeenCalledTimes(1);

    act(() => tree.root.find((n) => n.type === TouchableOpacity && texts(n).includes('Compare again')).props.onPress());
    expect(tree.root.findAll((n) => n.type === 'SwipeMatcher')).toHaveLength(1);
  });
});

describe('ResultCard confident result', () => {
  it('leads with the bird as the heading', () => {
    const tree = render({ result: result(0.95), savedSpeciesId: 'European_Goldfinch' });

    const shown = texts(tree.root);
    const heading = tree.root.find((n) => n.type === Text && n.props.accessibilityRole === 'header');
    expect([].concat(heading.props.children).join('')).toBe('European Goldfinch');
    expect(shown.indexOf('European Goldfinch')).toBeLessThan(shown.indexOf('Strong match'));
    expect(shown).toContain('Carduelis carduelis');
  });

  it('offers the comparison beside the badge, before the photo and facts', () => {
    const tree = render({ result: result(0.95), savedSpeciesId: 'European_Goldfinch' });

    const shown = texts(tree.root);
    expect(shown.indexOf('Not right? Compare')).toBe(shown.indexOf('Strong match') + 1);
  });

  it('says what a possible match asks of the user', () => {
    const lone = { top_predictions: [{ class: 'European_Goldfinch', score: 0.6 }] };
    const tree = render({ result: lone, savedSpeciesId: null });

    expect(texts(tree.root)).toContain('Possible match');
    expect(texts(tree.root)).toContain('Not certain. Check it against your photo before relying on it.');
  });
});

describe('ResultCard unsure results', () => {
  it('opens the swipe page straight away, with nothing saved yet', () => {
    const tree = render({ result: result(0.6), savedSpeciesId: null });

    expect(tree.root.findAll((n) => n.type === 'SwipeMatcher')).toHaveLength(1);
    expect(texts(tree.root).some((text) => text.startsWith('Saved as'))).toBe(false);
  });

  it('says it could not identify a very unsure photo', () => {
    const tree = render({ result: result(0.2), savedSpeciesId: null });

    expect(texts(tree.root)).toContain("We couldn't identify this photo");
  });
});
