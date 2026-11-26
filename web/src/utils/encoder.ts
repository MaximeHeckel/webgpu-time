import { tokenize } from './tokenizer.ts';

export const ENCODER_VERSION = 1;
export const FEATURE_NAMES = ['spelling', 'length', 'kind', 'case'] as const;
export const FEATURE_SIZES = [1025, 33, 5, 6] as const;

// Debug names indexed by the stable kind feature ID; zero is padding.
export const KIND_NAMES = ['padding', 'letters', 'digits', 'ordinal', 'symbol'] as const;

export type FeatureIds = [number, number, number, number];

/** FNV-1a over lowercase ASCII, matching Python's uint32 arithmetic. */
export function spellingHash(token: string): number {
  let value = 2166136261;

  for (const character of token.toLowerCase()) {
    value = Math.imul(value ^ character.charCodeAt(0), 16777619) >>> 0;
  }

  return value;
}

export function encodeToken(token: string): FeatureIds {
  const tokens = tokenize(token);

  if (tokens.length !== 1 || tokens[0] !== token) {
    throw new Error(`Expected one nonempty token, got ${JSON.stringify(token)}.`);
  }

  let kind: number;

  if (/^[A-Za-z]+$/.test(token)) {
    kind = 1;
  } else if (/^[0-9]+$/.test(token)) {
    kind = 2;
  } else if (/^[0-9]+(?:st|nd|rd|th)$/.test(token)) {
    kind = 3;
  } else {
    kind = 4;
  }

  const letters = token.replace(/[^A-Za-z]/g, '');
  let casing: number;

  if (!letters) {
    casing = 5;
  } else if (/^[a-z]+$/.test(letters)) {
    casing = 1;
  } else if (/^[A-Z]+$/.test(letters)) {
    casing = 2;
  } else if (/^[A-Z][a-z]+$/.test(letters)) {
    casing = 3;
  } else {
    casing = 4;
  }

  return [1 + spellingHash(token) % 1024, Math.min(token.length, 32), kind, casing];
}

export function encodeText(text: string) {
  const tokens = tokenize(text);

  return { tokens, feature_ids: tokens.map(encodeToken) };
}
