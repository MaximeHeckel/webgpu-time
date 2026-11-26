import assert from 'node:assert/strict';
import test from 'node:test';
import { tokenHighlights } from '../src/utils/tokenHighlights.ts';

test('keeps spaces, repeated tokens, and adjacent clock punctuation in place', () => {
  const text = '  March  5 at 5:30pm ';
  const tokens = ['March', '5', 'at', '5', ':', '30', 'pm'];
  const labels = ['MONTH', 'DAY_OF_MONTH', 'CONNECTOR', 'HOUR', 'OTHER', 'MINUTE', 'MERIDIEM'];
  const result = tokenHighlights(text, tokens.map((token, index) => ({ token, label: labels[index] })));

  assert.equal(result.map(segment => segment.text).join(''), text);
  assert.deepEqual(result.filter(segment => segment.kind).map(segment => [segment.text, segment.kind]),
    [['March', 'date'], ['5', 'date'], ['at', 'connector'], ['5', 'time'], ['30', 'time'], ['pm', 'meridiem']]);
});

test('stale predictions never mark mismatched text', () => {
  assert.deepEqual(tokenHighlights('tomorrow', [{ token: 'yesterday', label: 'RELATIVE_DAY' }]), [{ text: 'tomorrow' }]);
  assert.deepEqual(tokenHighlights('new tomorrow', [{ token: 'tomorrow', label: 'RELATIVE_DAY' }]), [{ text: 'new tomorrow' }]);
  assert.deepEqual(tokenHighlights('', []), []);
});
