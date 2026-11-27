/** Preserve v6 verbatim and append focused bare-weekday coverage in a fresh dataset. */
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { weekdays } from './expressions.ts';
import { tokenize } from './tokenizer.ts';

const base = new URL('../data/generated-v6/', import.meta.url);
const output = new URL('../data/generated-v7/', import.meta.url);
const existing = await Promise.all(['train', 'validation'].map(split => readFile(new URL(`${split}.jsonl`, base), 'utf8')));
const seen = new Set(existing.flatMap(text => text.trim().split('\n').map(line => JSON.parse(line).text.toLowerCase())));
const reference = new Date('2026-11-26T16:30:00Z');
const counts: Record<string, number> = {};

await mkdir(output);

for (const [splitIndex, split] of ['train', 'validation'].entries()) {
  const records = [];

  for (const [weekday, name] of weekdays.entries()) {
    const clocks = split === 'train'
      ? ['', ' at noon', ' at midnight', ...Array.from({ length: 24 }, (_, hour) => ` at ${hour}`),
        ...Array.from({ length: 12 }, (_, hour) => ` at ${hour + 1}pm`)]
      : [' at 09:25', ' at 5:45pm', ' at 11:15am'];

    for (const [index, clock] of clocks.entries()) {
      const day = index % 3 === 0 ? name.toLowerCase() : index % 3 === 1 ? name.toUpperCase() : name;
      const text = day + clock;

      if (seen.has(text.toLowerCase())) throw new Error(`Duplicate: ${text}`);
      seen.add(text.toLowerCase());

      const tokens = tokenize(text);
      const labels = tokens.map((token, i) => i === 0 ? 'RELATIVE_DAY' : token === 'at' ? 'CONNECTOR'
        : token === ':' ? 'OTHER' : /^(am|pm)$/i.test(token) ? 'MERIDIEM'
        : /^(noon|midnight)$/.test(token) ? 'TIME_ALIAS' : tokens[i - 1] === ':' ? 'MINUTE' : 'HOUR');
      const target = new Date(reference);
      const numbers = clock.match(/\d+/g)?.map(Number) ?? [];
      const hour = clock.includes('midnight') ? 0 : numbers.length ? numbers[0] % (clock.includes('pm') || clock.includes('am') ? 12 : 24) + (clock.includes('pm') ? 12 : 0) : 12;

      target.setUTCDate(target.getUTCDate() + (weekday - reference.getUTCDay() + 7) % 7);
      target.setUTCHours(hour, numbers[1] ?? 0, 0, 0);
      if (target <= reference) target.setUTCDate(target.getUTCDate() + 7);

      records.push({ id: `${split}-weekday-${records.length + 1}`, category: 'relative', family: 'bare-weekday', text,
        context: { reference: reference.toISOString(), timeZone: 'UTC' }, tokens, labels,
        expected: { kind: clock ? 'datetime' : 'date', value: clock ? target.toISOString() : target.toISOString().slice(0, 10) } });
    }
  }

  counts[split] = records.length;
  await writeFile(new URL(`${split}.jsonl`, output), existing[splitIndex] + records.map(row => JSON.stringify(row)).join('\n') + '\n', { flag: 'wx' });
}

await writeFile(new URL('manifest.json', output), JSON.stringify({ base: 'generated-v6', appended: counts,
  policy: 'Preserve all v6 records; bare weekdays use the next future occurrence, defaulting to noon.',
  validation: 'Unseen clock combinations; standalone weekday cases are development regressions, not held-out accuracy.' }, null, 2) + '\n');
console.log(counts);
