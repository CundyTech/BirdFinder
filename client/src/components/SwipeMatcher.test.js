import React from 'react';
import renderer, { act } from 'react-test-renderer';
import { Text, TouchableOpacity, Image, Animated } from 'react-native';
import SwipeMatcher from './SwipeMatcher';
import { useGetSpeciesInfoQuery } from '../services/birdInfoApi';

jest.mock('@expo/vector-icons', () => ({ MaterialCommunityIcons: 'MaterialCommunityIcons' }));
jest.mock('react-redux', () => ({
  ...jest.requireActual('react-redux'),
  useSelector: (select) => select({ settings: { theme: 'dark' } }),
  useDispatch: () => () => ({ unwrap: () => Promise.resolve(null), unsubscribe: () => {} }),
}));
jest.mock('../services/birdInfoApi', () => ({
  birdInfoApi: { endpoints: { getSpeciesInfo: { initiate: () => ({}) } } },
  useGetSpeciesInfoQuery: jest.fn(),
}));
jest.mock('../domain/referencePhotos', () => ({
  referencePhoto: (id) => (id === 'Dunnock' ? { source: 42, creator: 'A. Birder', licence: 'CC BY 4.0' } : null),
}));

const candidates = [
  { class: 'European_Robin', score: 0.6 },
  { class: 'Dunnock', score: 0.2 },
  { class: 'Eurasian_Wren', score: 0.1 },
];

function render(props = {}) {
  let tree;
  act(() => {
    tree = renderer.create(<SwipeMatcher uri="file:///bird.jpg" candidates={candidates} onMatch={jest.fn()} onNoMatch={jest.fn()} {...props} />);
  });
  return tree;
}

const texts = (root) => root.findAllByType(Text).map((node) => [].concat(node.props.children).join(''));
const card = (root) => root.find((n) => n.type === Animated.View && n.props.accessibilityLiveRegion === 'polite');
const thumb = (root, name) => root.find((n) => n.type === TouchableOpacity && n.props.accessibilityLabel === `Show ${name}`);

beforeEach(() => {
  jest.useFakeTimers();
  useGetSpeciesInfoQuery.mockReturnValue({ currentData: undefined, isFetching: false });
});
afterEach(() => {
  jest.useRealTimers();
  jest.clearAllMocks();
});

describe('SwipeMatcher', () => {
  it('marks the first card as the best guess, for sight and TalkBack', () => {
    const tree = render();

    expect(texts(tree.root)).toContain('Best guess');
    expect(card(tree.root).props.accessibilityLabel).toMatch(/^Candidate 1 of 3: European Robin, best guess/);
  });

  it('jumps to a candidate from its thumbnail', () => {
    const tree = render();

    act(() => thumb(tree.root, 'Dunnock').props.onPress());
    act(() => jest.runAllTimers());

    expect(card(tree.root).props.accessibilityLabel).toMatch(/^Candidate 2 of 3: Dunnock/);
    expect(texts(tree.root)).not.toContain('Best guess');
    expect(thumb(tree.root, 'Dunnock').props.accessibilityState).toEqual({ selected: true });
  });

  it('falls back to the bundled photo offline, with its credit', () => {
    const tree = render();

    act(() => thumb(tree.root, 'Dunnock').props.onPress());
    act(() => jest.runAllTimers());

    const bundled = tree.root.findAll((n) => n.type === Image && n.props.source === 42);
    expect(bundled.length).toBeGreaterThan(0);
    expect(texts(tree.root)).toContain('Photo: A. Birder, CC BY 4.0');
    expect(card(tree.root).props.accessibilityLabel).toBe('Candidate 2 of 3: Dunnock. Photo: A. Birder, CC BY 4.0');
  });

  it('uses the bundled photo when the online one has no showable licence', () => {
    // birdInfoApi leaves photoUrl empty when no photo is CC0 / CC BY.
    useGetSpeciesInfoQuery.mockReturnValue({ currentData: { photoUrl: null, photoCredit: null }, isFetching: false });
    const tree = render();

    act(() => thumb(tree.root, 'Dunnock').props.onPress());
    act(() => jest.runAllTimers());

    expect(texts(tree.root)).toContain('Photo: A. Birder, CC BY 4.0');
  });

  it('credits the online photo too', () => {
    useGetSpeciesInfoQuery.mockReturnValue({
      currentData: { photoUrl: 'https://example.org/robin.jpg', photoCredit: { creator: 'Jane Doe', licence: 'CC BY' } },
      isFetching: false,
    });
    const tree = render();

    expect(texts(tree.root)).toContain('Photo: Jane Doe, CC BY');
    expect(texts(tree.root)).not.toContain('Reference photo needs a connection');
  });

  it('shows a notice under the hint', () => {
    const tree = render({ notice: <Text>Saved for now</Text> });

    const shown = texts(tree.root);
    expect(shown.indexOf('Saved for now')).toBe(shown.indexOf('Which one looks right?') + 2);
  });

  it('says when a reference needs a connection and none is bundled', () => {
    const tree = render();

    expect(texts(tree.root)).toContain('Reference photo needs a connection');
  });

  it('prefers the online photo when it loads', () => {
    useGetSpeciesInfoQuery.mockReturnValue({ currentData: { photoUrl: 'https://example.org/dunnock.jpg' }, isFetching: false });
    const tree = render();

    act(() => thumb(tree.root, 'Dunnock').props.onPress());
    act(() => jest.runAllTimers());

    expect(texts(tree.root)).not.toContain('Photo: A. Birder, CC BY 4.0');
    expect(texts(tree.root)).not.toContain('Reference photo needs a connection');
  });

  it('matches the candidate on show', () => {
    const onMatch = jest.fn();
    const tree = render({ onMatch });

    act(() => tree.root.find((n) => n.type === TouchableOpacity && n.props.accessibilityLabel === 'Match with European Robin').props.onPress());

    expect(onMatch).toHaveBeenCalledWith('European_Robin');
  });
});
