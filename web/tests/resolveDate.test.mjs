import assert from 'node:assert/strict';
import test from 'node:test';
import { resolveDate } from '../src/utils/resolve_date.ts';

const reference = new Date(2026, 10, 26, 16, 30);
const format = date => new Intl.DateTimeFormat(undefined, {
  year: 'numeric', month: 'long', day: 'numeric', hour: '2-digit', minute: '2-digit',
  second: '2-digit', hourCycle: 'h23', timeZoneName: 'short',
}).format(date);
const predictions = groups => groups.flatMap(([text, label]) =>
  text.split(' ').map(token => ({ token, label, score: 1 })));
const check = (groups, expected, now = reference) =>
  assert.equal(resolveDate(predictions(groups), now), format(expected));

test('next and last weekdays, including same-day references and explicit clocks', () => {
  check([['next Tuesday', 'RELATIVE_DAY']], new Date(2026, 11, 1, 12));
  check([['last Tuesday', 'RELATIVE_DAY']], new Date(2026, 10, 24, 12));
  check([['next Thursday', 'RELATIVE_DAY']], new Date(2026, 11, 3, 12));
  check([['last Thursday', 'RELATIVE_DAY']], new Date(2026, 10, 19, 12));
  check([['NEXT TUESDAY', 'RELATIVE_DAY'], ['at', 'CONNECTOR'], ['3', 'HOUR'], ['pm', 'MERIDIEM']],
    new Date(2026, 11, 1, 15));
});

test('weeks use Mondays and weekends use strict Saturdays, including year boundaries', () => {
  check([['next week', 'RELATIVE_DAY']], new Date(2026, 10, 30, 12));
  check([['last week', 'RELATIVE_DAY']], new Date(2026, 10, 16, 12));
  check([['next weekend', 'RELATIVE_DAY']], new Date(2026, 10, 28, 12));
  check([['last weekend', 'RELATIVE_DAY']], new Date(2026, 10, 21, 12));
  check([['next week', 'RELATIVE_DAY']], new Date(2027, 0, 4, 12), new Date(2026, 11, 31, 23));
  check([['last week', 'RELATIVE_DAY']], new Date(2026, 11, 21, 12), new Date(2027, 0, 1, 12));
  check([['next weekend', 'RELATIVE_DAY']], new Date(2026, 11, 5, 12), new Date(2026, 10, 28, 16));
});

test('all trained fractional and article quantities resolve as elapsed time', () => {
  const cases = [
    ['half an', 'hour', 1800000], ['half a', 'minute', 30000], ['half a', 'day', 43200000],
    ['a quarter of an', 'hour', 900000], ['three quarters of an', 'hour', 2700000],
    ['one and a half', 'hours', 5400000], ['two and a half', 'hours', 9000000],
    ['an', 'hour', 3600000], ['a', 'minute', 60000], ['a', 'day', 86400000], ['a', 'week', 604800000],
  ];

  for (const [quantity, unit, elapsed] of cases) {
    for (const direction of ['in', 'from now']) {
      check([[direction, 'OFFSET_DIRECTION'], [quantity, 'QUANTITY'], [unit, 'UNIT']],
        new Date(reference.getTime() + elapsed));
    }
  }
});

test('existing next-occurrence defaults, integer offsets and explicit past dates remain intact', () => {
  check([['midnight', 'TIME_ALIAS']], new Date(2026, 10, 27));
  check([['today', 'RELATIVE_DAY'], ['midnight', 'TIME_ALIAS']], new Date(2026, 10, 26));
  check([['July', 'MONTH'], ['4th', 'DAY_OF_MONTH']], new Date(2027, 6, 4, 12));
  check([['July', 'MONTH'], ['4', 'DAY_OF_MONTH'], ['2026', 'YEAR']], new Date(2026, 6, 4, 12));
  check([['in', 'OFFSET_DIRECTION'], ['two', 'QUANTITY'], ['weeks', 'UNIT']],
    new Date(reference.getTime() + 14 * 86400000));
  check([['two', 'QUANTITY'], ['days', 'UNIT'], ['ago', 'OFFSET_DIRECTION']],
    new Date(reference.getTime() - 2 * 86400000));
});

test('local calendar references preserve noon across a DST boundary', () => {
  check([['next week', 'RELATIVE_DAY']], new Date(2026, 2, 9, 12), new Date(2026, 2, 7, 16));
  check([['next Monday', 'RELATIVE_DAY']], new Date(2026, 10, 2, 12), new Date(2026, 9, 31, 16));
});

test('invalid dates, unknown fractions, multiple dates and ranges are rejected', () => {
  for (const groups of [
    [['February', 'MONTH'], ['30', 'DAY_OF_MONTH']],
    [['in', 'OFFSET_DIRECTION'], ['half a quarter', 'QUANTITY'], ['hour', 'UNIT']],
    [['next Tuesday last Wednesday', 'RELATIVE_DAY']],
    [['last two days', 'RELATIVE_DAY']],
    [['next week', 'RELATIVE_DAY'], ['two', 'QUANTITY'], ['hours', 'UNIT']],
  ]) assert.throws(() => resolveDate(predictions(groups), reference));
});

test('years and decades use calendar arithmetic; year references mean January 1', () => {
  check([['a', 'QUANTITY'], ['year', 'UNIT'], ['ago', 'OFFSET_DIRECTION']], new Date(2025, 10, 26, 16, 30));
  check([['ten', 'QUANTITY'], ['years', 'UNIT'], ['ago', 'OFFSET_DIRECTION']], new Date(2016, 10, 26, 16, 30));
  check([['a', 'QUANTITY'], ['decade', 'UNIT'], ['ago', 'OFFSET_DIRECTION']], new Date(2016, 10, 26, 16, 30));
  check([['in', 'OFFSET_DIRECTION'], ['10', 'QUANTITY'], ['years', 'UNIT']], new Date(2036, 10, 26, 16, 30));
  check([['last year', 'RELATIVE_DAY']], new Date(2025, 0, 1, 12));
  check([['next year', 'RELATIVE_DAY']], new Date(2027, 0, 1, 12));
  check([['in', 'OFFSET_DIRECTION'], ['a', 'QUANTITY'], ['year', 'UNIT']],
    new Date(2029, 1, 28, 15, 30), new Date(2028, 1, 29, 15, 30));
  assert.throws(() => resolveDate(predictions([['in', 'OFFSET_DIRECTION'], ['half a', 'QUANTITY'], ['year', 'UNIT']]), reference));
});


test('second offsets support past, future, abbreviations and minute/day rollover', () => {
  check([['20', 'QUANTITY'], ['seconds', 'UNIT'], ['ago', 'OFFSET_DIRECTION']],
    new Date(2026, 10, 26, 16, 29, 40));
  check([['in', 'OFFSET_DIRECTION'], ['20', 'QUANTITY'], ['seconds', 'UNIT']],
    new Date(2026, 10, 26, 16, 30, 20));

  for (const unit of ['s', 'sec', 'secs', 'SECOND', 'seconds']) {
    check([['67', 'QUANTITY'], [unit, 'UNIT'], ['ago', 'OFFSET_DIRECTION']],
      new Date(2026, 10, 26, 16, 28, 53));
  }

  check([['one', 'QUANTITY'], ['second', 'UNIT'], ['from now', 'OFFSET_DIRECTION']],
    new Date(2026, 10, 27), new Date(2026, 10, 26, 23, 59, 59));
});


test('bare weekdays choose the upcoming occurrence with noon or an explicit clock', () => {
  check([['Monday', 'RELATIVE_DAY']], new Date(2026, 10, 30, 12));
  check([['Tuesday', 'RELATIVE_DAY']], new Date(2026, 11, 1, 12));
  check([['Monday', 'RELATIVE_DAY'], ['at', 'CONNECTOR'], ['2', 'HOUR']], new Date(2026, 10, 30, 2));
  check([['MONDAY', 'RELATIVE_DAY'], ['2', 'HOUR'], ['pm', 'MERIDIEM']], new Date(2026, 10, 30, 14));
  check([['Thursday', 'RELATIVE_DAY']], new Date(2026, 11, 3, 12));
  check([['Thursday', 'RELATIVE_DAY']], new Date(2026, 10, 26, 12), new Date(2026, 10, 26, 9));
  check([['Thursday', 'RELATIVE_DAY'], ['18', 'HOUR']], new Date(2026, 10, 26, 18));
  check([['Thursday', 'RELATIVE_DAY'], ['16', 'HOUR'], ['30', 'MINUTE']], new Date(2026, 11, 3, 16, 30));
  check([['Monday', 'RELATIVE_DAY']], new Date(2027, 0, 4, 12), new Date(2026, 11, 31, 16));
  check([['Monday', 'RELATIVE_DAY']], new Date(2026, 2, 9, 12), new Date(2026, 2, 7, 16));
  assert.throws(() => resolveDate(predictions([['week', 'RELATIVE_DAY']]), reference));
});
