export type TokenLabel = { token: string; label: string };
type Highlight = { text: string; label?: string; kind?: 'date' | 'time' | 'meridiem' | 'direction' | 'quantity' | 'unit' | 'connector' };

const kinds: Record<string, Highlight['kind']> = {
  RELATIVE_DAY: 'date', MONTH: 'date', DAY_OF_MONTH: 'date', YEAR: 'date',
  HOUR: 'time', MINUTE: 'time', MERIDIEM: 'meridiem', TIME_ALIAS: 'time',
  CONNECTOR: 'connector',
  OFFSET_DIRECTION: 'direction', QUANTITY: 'quantity', UNIT: 'unit',
};

/** Preserve original spacing and punctuation; token labels never alter the input. */
export function tokenHighlights(text: string, predictions: TokenLabel[]): Highlight[] {
  const segments: Highlight[] = [];
  let cursor = 0;

  for (const { token, label } of predictions) {
    const start = text.indexOf(token, cursor);

    // Reject stale/mismatched predictions rather than coloring the wrong text.
    if (start < 0 || text.slice(cursor, start).trim()) return [{ text }];

    if (start > cursor) segments.push({ text: text.slice(cursor, start) });
    segments.push({ text: token, label, kind: kinds[label] });
    cursor = start + token.length;
  }

  if (cursor < text.length) segments.push({ text: text.slice(cursor) });

  return segments;
}
