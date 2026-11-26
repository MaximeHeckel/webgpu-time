import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { fractionalOffsets, relativeReference } from './expressions.ts';
import { tokenize } from './tokenizer.ts';

test('weekday references are strict, including the same weekday', () => {
  const reference = new Date('2026-11-26T12:00:00Z');

  assert.equal(relativeReference(reference, 'next', 2).toISOString(), '2026-12-01T12:00:00.000Z');
  assert.equal(relativeReference(reference, 'last', 2).toISOString(), '2026-11-24T12:00:00.000Z');
  assert.equal(relativeReference(reference, 'next', 4).toISOString(), '2026-12-03T12:00:00.000Z');
  assert.equal(relativeReference(reference, 'last', 4).toISOString(), '2026-11-19T12:00:00.000Z');
  assert.equal(reference.toISOString(), '2026-11-26T12:00:00.000Z');
});

test('weeks use Monday, including Sunday and year boundaries; weekends use Saturday', () => {
  assert.equal(relativeReference(new Date('2026-12-31T12:00:00Z'), 'next', 'week').toISOString(), '2027-01-04T12:00:00.000Z');
  assert.equal(relativeReference(new Date('2027-01-01T12:00:00Z'), 'last', 'week').toISOString(), '2026-12-21T12:00:00.000Z');
  assert.equal(relativeReference(new Date('2026-11-29T12:00:00Z'), 'next', 'week').toISOString(), '2026-11-30T12:00:00.000Z');
  assert.equal(relativeReference(new Date('2026-11-28T12:00:00Z'), 'next', 'weekend').toISOString(), '2026-12-05T12:00:00.000Z');
});

test('fractional templates represent the intended elapsed duration', () => {
  const durations = fractionalOffsets.map(item => item.amount * item.milliseconds);

  assert.deepEqual(durations, [1800000, 30000, 43200000, 900000, 2700000, 5400000, 9000000,
    3600000, 60000, 86400000, 604800000]);
});

test('specification tokenization and labels agree with the unchanged vocabulary', () => {
  const data = new URL('../data/', import.meta.url);
  const vocabulary = JSON.parse(readFileSync(new URL('labels.json', data), 'utf8'));
  const names = new Set(vocabulary.labels.map((item: { name: string }) => item.name));
  const rows = readFileSync(new URL('examples.jsonl', data), 'utf8').trim().split('\n').map(line => JSON.parse(line));

  assert.equal(new Set(rows.map(row => row.id)).size, rows.length);

  for (const row of rows) {
    assert.deepEqual(tokenize(row.text), row.tokens, row.id);
    assert.equal(row.tokens.length, row.labels.length, row.id);
    assert.ok(row.labels.every((label: string) => names.has(label)), row.id);
  }
});

test('calendar year offsets clamp leap days and preserve the clock', async () => {
  const { shiftYears } = await import('./expressions.ts');
  const leap = new Date('2028-02-29T15:30:00Z');

  assert.equal(shiftYears(leap, -1).toISOString(), '2027-02-28T15:30:00.000Z');
  assert.equal(shiftYears(leap, 1).toISOString(), '2029-02-28T15:30:00.000Z');
  assert.equal(shiftYears(leap, 4).toISOString(), '2032-02-29T15:30:00.000Z');
  assert.equal(relativeReference(leap, 'last', 'year').toISOString(), '2027-01-01T15:30:00.000Z');
});
