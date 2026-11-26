import { weekdays, relativeReference, fractionalOffsets, shiftYears } from './expressions.ts';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { tokenize } from './tokenizer.ts';
import { varyCapitalization } from './capitalization.ts';

type Label = 'OTHER' | 'RELATIVE_DAY' | 'OFFSET_DIRECTION' | 'QUANTITY'
  | 'UNIT' | 'MONTH' | 'DAY_OF_MONTH' | 'YEAR' | 'HOUR' | 'MINUTE'
  | 'MERIDIEM' | 'TIME_ALIAS' | 'CONNECTOR';
type Part = { text: string; label: Label };
type Expected = { kind: 'date' | 'datetime'; value: string };
type Split = 'train' | 'validation';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const { values } = parseArgs({ options: {
  count: { type: 'string', default: '3000' },
  seed: { type: 'string', default: '42' },
  out: { type: 'string', default: resolve(root, 'data/generated') },
} });

const count = Number(values.count);
const seed = Number(values.seed);

if (!Number.isSafeInteger(count) || count < 3 || count > 100000) {
  throw new Error('--count must be an integer from 3 to 100000.');
}

if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) {
  throw new Error('--seed must be an unsigned 32-bit integer.');
}

// A seeded PRNG makes the same command produce the same records.
let state = seed;

function random(): number {
  state = (state + 0x6d2b79f5) >>> 0;
  let t = state;
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);

  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}

const integer = (max: number) => Math.floor(random() * max);
const pick = <T,>(items: readonly T[]): T => items[integer(items.length)]!;
const part = (text: string, label: Label): Part => ({ text, label });
const iso = (date: Date) => date.toISOString().replace('.000Z', 'Z');
const pad = (n: number) => String(n).padStart(2, '0');

const months = ['January', 'February', 'March', 'April', 'May', 'June',
  'July', 'August', 'September', 'October', 'November', 'December'];

const numberWords = ['one', 'two', 'three', 'four', 'five', 'six',
  'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve'];

const relativeDays = [
  { text: 'yesterday', days: -1 }, { text: 'today', days: 0 },
  { text: 'tomorrow', days: 1 }, { text: 'the day after tomorrow', days: 2 },
];

function referenceDate(): Date {
  // Include month/year boundaries and different reference times.
  return new Date(Date.UTC(2026 + integer(3), integer(12), 1 + integer(31),
    integer(24), integer(60)));
}

function clock() {
  // Sample aliases directly instead of waiting for a rare random 00:00/12:00.
  if (random() < 0.2) {
    const hour = pick([0, 12]);

    return { hour, minute: 0, parts: [part(hour === 0 ? 'midnight' : 'noon', 'TIME_ALIAS')] };
  }

  const hour = integer(24);
  const minute = random() < 0.5 ? pick([0, 15, 30, 45]) : integer(60);
  let parts: Part[];

  if (minute === 0 && (hour === 0 || hour === 12) && random() < 0.5) {
    parts = [part(hour === 0 ? 'midnight' : 'noon', 'TIME_ALIAS')];
  } else if (random() < 0.5) {
    // Use a colon even at whole hours to make 24-hour notation explicit.
    parts = [part(pad(hour), 'HOUR'), part(':', 'OTHER'), part(pad(minute), 'MINUTE')];
  } else {
    parts = [part(String(hour % 12 || 12), 'HOUR')];

    if (minute !== 0) parts.push(part(':', 'OTHER'), part(pad(minute), 'MINUTE'));
    parts.push(part(hour < 12 ? 'am' : 'pm', 'MERIDIEM'));
  }

  return { hour, minute, parts };
}

function ordinal(day: number): string {
  const suffix = day % 100 >= 11 && day % 100 <= 13 ? 'th'
    : ({ 1: 'st', 2: 'nd', 3: 'rd' } as Record<number, string>)[day % 10] ?? 'th';

  return `${day}${suffix}`;
}

// We choose the meaning first; the sentence and labels come from that meaning.
// No parser or model is used to guess training labels.
function example(category: number) {
  const reference = referenceDate();
  let parts: Part[];
  let expected: Expected;
  let family: string;

  if (category === 0) {
    const day = pick(relativeDays);

    const time = clock();
    const timed = random() < 0.8;

    const target = new Date(reference);
    target.setUTCDate(target.getUTCDate() + day.days);
    target.setUTCHours(timed ? time.hour : 0, timed ? time.minute : 0, 0, 0);

    const dateParts = [part(day.text, 'RELATIVE_DAY')];
    const timeParts = [part('at', 'CONNECTOR'), ...time.parts];
    const separator = timed && random() < 0.3 ? [part(',', 'OTHER')] : [];

    // Both splits sample both word orders; only exact sentences are held out.
    if (random() < 0.5) {
      parts = timed ? [...timeParts, ...separator, ...dateParts]
        : [part('scheduled for', 'OTHER'), ...dateParts];
      family = timed ? 'relative-time-first' : 'relative-scheduled-for';
    } else {
      parts = [...dateParts, ...separator, ...(timed ? timeParts : [])];

      family = 'relative-date-first';
    }

    // Filler also varies on timed sentences, so scheduled/for are learnable.
    const prefix = family === 'relative-time-first'
      ? pick(['', 'remind me']) : pick(['', 'remind me', 'scheduled for']);

    if (prefix && family !== 'relative-scheduled-for') parts.unshift(part(prefix, 'OTHER'));

    expected = { kind: timed ? 'datetime' : 'date',
      value: timed ? iso(target) : iso(target).slice(0, 10) };
  } else if (category === 1) {
    // Give number words comparable coverage to digits, including singular units.
    const useWords = random() < 0.5;
    const amount = 1 + integer(useWords ? 12 : 120);
    const unit = pick(['minute', 'hour', 'day', 'week'] as const);
    const quantity = useWords
      ? numberWords[amount - 1]! : String(amount);
    const body = [part(quantity, 'QUANTITY'), part(unit + (amount === 1 ? '' : 's'), 'UNIT')];

    const direction = pick(['in', 'from now', 'ago'] as const);

    if (direction !== 'in') {
      parts = [...body, part(direction, 'OFFSET_DIRECTION')];
      family = `offset-${direction.replace(' ', '-')}`;
    } else {
      parts = [part('in', 'OFFSET_DIRECTION'), ...body];

      family = 'offset-in';
    }

    if (random() < 0.5) parts.unshift(part('remind me', 'OTHER'));

    const milliseconds = { minute: 60000, hour: 3600000, day: 86400000, week: 604800000 };

    // UTC-only: day/week arithmetic is equivalent to elapsed time here, not across DST.
    expected = { kind: 'datetime', value: iso(new Date(reference.getTime() + amount * milliseconds[unit] * (direction === 'ago' ? -1 : 1))) };
  } else if (category === 3) {
    const direction = pick(['next', 'last'] as const);
    const kind = pick(['weekday', 'week', 'weekend', 'year'] as const);
    const weekday = integer(7);
    const target = relativeReference(reference, direction, kind === 'weekday' ? weekday : kind);
    const dateText = `${direction} ${kind === 'weekday' ? weekdays[weekday] : kind}`;
    const time = clock();
    const timed = random() < 0.7;
    const dateParts = [part(dateText, 'RELATIVE_DAY')];
    const timeParts = [part('at', 'CONNECTOR'), ...time.parts];

    target.setUTCHours(timed ? time.hour : 0, timed ? time.minute : 0, 0, 0);
    parts = timed && random() < 0.5
      ? [...timeParts, ...dateParts]
      : [...dateParts, ...(timed ? timeParts : [])];

    if (random() < 0.5) parts.unshift(part(pick(['remind me', 'scheduled for']), 'OTHER'));

    family = `reference-${kind}-${direction}`;
    expected = { kind: timed ? 'datetime' : 'date',
      value: timed ? iso(target) : iso(target).slice(0, 10) };
  } else if (category === 4) {
    const fraction = pick(fractionalOffsets);
    const body = [part(fraction.quantity, 'QUANTITY'), part(fraction.unit, 'UNIT')];

    const direction = pick(['in', 'from now', 'ago'] as const);

    parts = direction === 'in' ? [part(direction, 'OFFSET_DIRECTION'), ...body]
      : [...body, part(direction, 'OFFSET_DIRECTION')];
    family = `fractional-${direction.replace(' ', '-')}`;

    // Extra filler combinations keep the small fractional vocabulary diverse
    // without using capitalization alone to create distinct split sentences.
    const prefix = pick(['', 'remind me', 'please remind me', 'set a reminder',
      'schedule this', 'notify me', 'please notify me', 'send a reminder']);

    if (prefix) parts.unshift(part(prefix, 'OTHER'));

    expected = { kind: 'datetime',
      value: iso(new Date(reference.getTime() + fraction.amount * fraction.milliseconds * (direction === 'ago' ? -1 : 1))) };
  } else if (category === 5) {
    const unit = pick(['year', 'decade'] as const);
    const amount = 1 + integer(unit === 'decade' ? 5 : 30);
    const quantity = amount === 1 && random() < 0.5 ? 'a'
      : amount <= numberWords.length && random() < 0.5 ? numberWords[amount - 1]! : String(amount);
    const direction = pick(['in', 'from now', 'ago'] as const);
    const body = [part(quantity, 'QUANTITY'), part(unit + (amount === 1 ? '' : 's'), 'UNIT')];

    parts = direction === 'in' ? [part(direction, 'OFFSET_DIRECTION'), ...body]
      : [...body, part(direction, 'OFFSET_DIRECTION')];

    if (random() < 0.4) parts.unshift(part(pick(['remind me', 'scheduled for']), 'OTHER'));

    const years = amount * (unit === 'decade' ? 10 : 1) * (direction === 'ago' ? -1 : 1);

    family = `calendar-offset-${unit}-${direction.replace(' ', '-')}`;
    expected = { kind: 'datetime', value: iso(shiftYears(reference, years)) };
  } else {
    const explicitYear = random() < 0.5;
    const year = explicitYear ? 2026 + integer(5) : reference.getUTCFullYear();
    const month = integer(12);
    const daysInMonth = new Date(Date.UTC(year, month + 1, 0)).getUTCDate();
    const day = 1 + integer(daysInMonth);

    const monthPart = part(random() < 0.5 ? months[month]! : months[month]!.slice(0, 3), 'MONTH');
    const dayPart = part(random() < 0.5 ? String(day) : ordinal(day), 'DAY_OF_MONTH');
    const monthFirst = random() < 0.5;
    parts = monthFirst ? [monthPart, dayPart] : [dayPart, monthPart];

    if (explicitYear) {
      if (monthFirst && random() < 0.5) parts.push(part(',', 'OTHER'));
      parts.push(part(String(year), 'YEAR'));
    }

    const time = clock();
    const timed = random() < 0.75;

    if (timed) parts.push(part('at', 'CONNECTOR'), ...time.parts);

    if (random() < 0.5) parts.unshift(part('on', 'CONNECTOR'));
    if (random() < 0.5) parts.unshift(part('remind me', 'OTHER'));

    family = monthFirst ? 'calendar-month-first' : 'calendar-day-first';

    const target = new Date(Date.UTC(year, month, day, timed ? time.hour : 0, timed ? time.minute : 0));
    expected = { kind: timed ? 'datetime' : 'date',
      value: timed ? iso(target) : iso(target).slice(0, 10) };
  }

  // Filler is deliberately independent of the date meaning and target labels.
  if (random() < 0.35) parts.unshift(part(pick(['please', 'hey', 'okay']), 'OTHER'));
  if (random() < 0.3) parts.push(part(pick(['please', 'thanks', 'thank you']), 'OTHER'));

  // Apply case variation to every word after choosing meaning and labels.
  const casedTexts = varyCapitalization(parts.map(p => p.text), random);
  parts = parts.map((p, index) => ({ ...p, text: casedTexts[index]! }));

  // Attach punctuation and AM/PM without spaces; preserve phrase-level labels.
  const text = parts.map(p => p.text).join(' ')
    .replace(/\s*:\s*/g, ':').replace(/\s+,/g, ',').replace(/(\d)\s+(am|pm)\b/gi, '$1$2');

  const tokens = parts.flatMap(p => tokenize(p.text));
  const labels = parts.flatMap(p => tokenize(p.text).map(() => p.label));

  if (JSON.stringify(tokens) !== JSON.stringify(tokenize(text))) {
    throw new Error(`Tokenization mismatch: ${text}`);
  }

  return { category: ['relative', 'offset', 'calendar', 'relative', 'offset', 'offset'][category]!, family, text,
    context: { reference: iso(reference), timeZone: 'UTC' }, tokens, labels, expected };
}

const vocabulary = JSON.parse(await readFile(resolve(root, 'data/labels.json'), 'utf8'));
const knownLabels = new Set<string>(vocabulary.labels.map((l: { name: string }) => l.name));

// Exclude the handwritten specification sentences from both generated sets.
const specification = (await readFile(resolve(root, 'data/examples.jsonl'), 'utf8'))
  .trim().split('\n').map(line => JSON.parse(line));
// Keep the examples used to diagnose failures out of both generated splits.
const regression = JSON.parse(await readFile(resolve(root, 'data/regression-cases.json'), 'utf8'));
const seen = new Set<string>([...specification, ...regression].map(row => row.text.toLowerCase()));

function generate(split: Split, size: number) {
  const records = [];
  let attempts = 0;

  while (records.length < size) {
    if (++attempts > size * 100) throw new Error('Too many duplicate sentences; lower --count.');
    const row = example(records.length % 6);
    const key = row.text.toLowerCase();

    if (seen.has(key)) continue;

    if (row.labels.some(label => !knownLabels.has(label))) throw new Error('Unknown label.');
    seen.add(key);
    records.push({ id: `${split}-${String(records.length + 1).padStart(6, '0')}`, ...row });
  }

  return records;
}

const train = generate('train', count);
const validation = generate('validation', Math.max(3, Math.floor(count / 10)));

const out = resolve(values.out!);

// Refuse an existing directory rather than overwrite an earlier dataset.
await mkdir(dirname(out), { recursive: true });
await mkdir(out);

for (const [name, rows] of [['train', train], ['validation', validation]] as const) {
  await writeFile(resolve(out, `${name}.jsonl`), rows.map(row => JSON.stringify(row)).join('\n') + '\n', { flag: 'wx' });
}

await writeFile(resolve(out, 'manifest.json'), JSON.stringify({
  generatorVersion: 6, seed, counts: { train: train.length, validation: validation.length },
  timeZone: 'UTC', labelVocabulary: vocabulary,
  families: ['relative', 'integer-offset', 'calendar', 'weekday-week-reference', 'fractional-article-offset', 'year-decade-offset'],
  referencePolicy: 'Strict next/previous weekday; Monday-based weeks; weekend is strict next/previous Saturday.',
  capitalization: 'Original, lower, upper, title, sentence, or independently cased words; lowercase ordinal suffixes preserved.',
  splitPolicy: 'Shared phrasing families; no repeated text within or across splits; specification and regression sentences excluded.',
  limitations: ['Positive examples only', 'UTC only', 'Synthetic validation is not real-user accuracy'],
}, null, 2) + '\n', { flag: 'wx' });

console.log(`Wrote ${train.length} training and ${validation.length} validation examples to ${out}`);
