/** Encoder v1: ASCII English; ordinals stay together, 9:15am splits. */
export function tokenize(text: string): string[] {
  if (/[^\x00-\x7f]/.test(text)) {
    throw new Error('Encoder v1 supports ASCII English text only.');
  }

  const tokens = text.match(/\d+(?:st|nd|rd|th)\b|\d+|[A-Za-z]+|[^\w\s]/g) ?? [];

  if (tokens.join('') !== text.replace(/\s/g, '')) {
    throw new Error('Text contains unsupported characters, such as underscores.');
  }

  return tokens;
}
