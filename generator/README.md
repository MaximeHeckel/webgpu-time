# Training-data generator

Dependency-free TypeScript for Node.js with native TypeScript support. It creates labeled positive UTC examples; it does not train a model.

## How it works

1. `example()` chooses a structured meaning and renders text, labels, and expected dates together.
2. Both splits sample the same expanded phrase families: date-first/time-first relative expressions, `in`/`from now` offsets, and month-first/day-first calendar dates.
3. Filler and optional year punctuation vary. Sentence uniqueness is enforced across both splits.
4. Exact sentences in `data/examples.jsonl` are excluded. That file documents examples; the templates live in `generate.ts`.
5. The output includes training/validation JSONL and a version-3 manifest.

## Generate the next dataset

From the project root:

```sh
node generator/generate.ts --count 1500 --seed 42 --out data/generated-v3
```

This creates 1,500 training examples and 150 validation examples. The default count is now 1,500; larger counts can still exhaust finite template combinations. Output directories must be new, so old datasets cannot be overwritten. A fixed seed reproduces output with the same source and specification files.

No data was generated as part of the v3 capitalization update.

## Inspect and train

```sh
cd training
uv run --locked python inspect_data.py --train ../data/generated-v3/train.jsonl --validation ../data/generated-v3/validation.jsonl
uv run --locked python train.py --train ../data/generated-v3/train.jsonl --validation ../data/generated-v3/validation.jsonl --output runs/capitalization-v3
```

The training script defaults to the original dataset, so supply both new paths explicitly. The old generated-1500 dataset and runs/first model remain available for comparison. Validation difficulty has changed: v2 evaluates new sentences from familiar patterns, so its accuracy is not directly comparable to the old unseen-family evaluation.

## Limits

- Positive examples and UTC only; no timezone/DST or rejection coverage.
- Quantity words cover one through twelve; forms such as `an hour` and `thirty` remain specification-only.
- Validation shares phrase families with training; a separate unseen-phrasing challenge and independent final test set are still needed.
- Generation checks annotations structurally, not model accuracy or browser inference.

## Capitalization (v3)

`capitalization.ts` applies one seeded style per candidate sentence: original spelling, lowercase, uppercase, title case, sentence case, or independently chosen lower/title/uppercase words. It covers every alphabetic word, including month names, relative days, units, quantity words, connectors, filler, noon/midnight, and AM/PM. Labels and expected dates stay unchanged. `3PM` stays attached in text and splits into `3`, `PM` as before.

Numbers and lowercase ordinal suffixes (`15th`) stay unchanged to preserve encoder v1 tokenization. This does not add uppercase ordinal support or arbitrary alternating letters within words. Case variation is sampled, so a finite dataset need not contain every spelling of every word.

Case-insensitive deduplication remains enabled: casing alone cannot make the same sentence appear in both splits. Existing specification examples, generated data, and checkpoints are unchanged. Regenerate and train a fresh model to learn these variations; the current checkpoint does not change automatically.

## Coverage experiment (v4)

V4 samples noon/midnight explicitly (20% of clock choices), samples number-word quantities separately from numeric quantities, adds optional commas between relative dates and times, and varies prefix/suffix filler (`please`, `hey`, `okay`, `thanks`, `thank you`). Capitalization still varies independently of labels. Dotted AM/PM notation remains outside scope.

`data/regression-cases.json` records the development examples and expected token labels. Its exact sentences are excluded case-insensitively from both generated splits. These cases guided development, so passing them is a regression check, not an independent accuracy estimate.

The completed experiment used 1,500 training / 150 validation sentences, seed 42, and unchanged model/training settings (30 CPU epochs). Outputs are `data/generated-v4/` and `training/runs/coverage-v4/`. Best validation loss was 0.0028 at epoch 30; all 150 validation sentences and all 17 regression cases were labeled correctly. V3 had only 3 TIME_ALIAS tokens and 24 number-word quantity tokens in training; v4 has 153 and 217, respectively. Earlier datasets and checkpoints are preserved.

To repeat generation, choose a fresh output directory:

```sh
node generator/generate.ts --count 1500 --seed 42 --out data/generated-v4-repeat
```

To check the saved v4 model, from `training/`:

```sh
uv run --locked python check_predictions.py --checkpoint runs/coverage-v4/best.pt
uv run --locked python predict.py "At midnight tomorrow" --checkpoint runs/coverage-v4/best.pt
```

The prediction script's default still points to v2; always select this checkpoint explicitly. `check_predictions.py` exits with a nonzero status if any expected label differs. It does not train or modify weights.

## Weekday/week references and fractional offsets (v5)

The default count is now **2,500**, balanced across five generation families:
500 existing relative-day cases, 500 integer offsets, 500 calendar dates,
500 weekday/week references, and 500 fractional/article offsets. Validation
contains 250 examples (50 per family). All original specification records and
previous generated datasets are preserved. This update does not generate data
or train a model automatically.

New phrases include all seven weekdays with `next`/`last`, `next/last week`,
`next/last weekend`, `half an hour`, `a quarter of an hour`, `three quarters of
an hour`, `one/two and a half hours`, and `a/an` unit offsets. Both time orders,
optional clock times, filler, and capitalization vary where appropriate.

No label IDs change: the entire weekday/week phrase is `RELATIVE_DAY`, while
every token of a fractional quantity phrase is `QUANTITY`; the final unit is
`UNIT`. Consequently, the browser resolver must later read multi-token quantity
phrases instead of requiring one QUANTITY token. The current browser resolver
and weights are deliberately unchanged in this step.

Semantics:
- Next/last weekday: strictly after/before the reference day, even on that weekday.
- Next/last week: Monday of the next/previous Monday-based calendar week.
- Next/last weekend: strictly next/previous Saturday, representing a single day.
- Fractions: elapsed duration from the reference instant; `half a day` is 12 hours.
- Date-only targets remain `kind: date`; the browser supplies its noon default.
- Named timezones, dotted AM/PM, arbitrary fractions, and date ranges remain unsupported.

From the repository root, generate into a new directory:

```sh
node generator/generate.ts --count 2500 --seed 42 --out data/generated-v5
cd training
uv run --locked python inspect_data.py --train ../data/generated-v5/train.jsonl --validation ../data/generated-v5/validation.jsonl
uv run --locked python train.py --train ../data/generated-v5/train.jsonl --validation ../data/generated-v5/validation.jsonl --output runs/coverage-v5
uv run --locked python check_predictions.py --checkpoint runs/coverage-v5/best.pt
```

The regression file includes old and new phrases and is excluded from generated
splits, along with the handwritten specifications. Repeated specification text
with different reference dates documents date arithmetic; those contexts are
not inputs to the token tagger. Synthetic validation still measures familiar
patterns, not arbitrary English understanding. Inspect the new regression
results before exporting weights or extending the browser resolver.

Pure helper/annotation checks, without generating a dataset:

```sh
node --test generator/expressions.test.ts
```

## Past offsets and calendar years (v6)

V6 adds `ago` to integer and fractional offsets, `next/last year` references,
and a sixth balanced family for year/decade offsets. The default is 3,000 training
and 300 validation records, retaining roughly 500 training examples per family.
Original records and generated datasets remain intact; 13 source specifications
were appended (89 total), along with regression inputs.

- `ago` is OFFSET_DIRECTION; `year(s)` and `decade(s)` are UNIT.
- A decade is ten calendar years. Whole-year offsets preserve month/day/time,
  clamping February 29 to February 28 in a non-leap target year.
- `next/last year` is RELATIVE_DAY and resolves to January 1 of that year.
- Fractional years, date ranges such as `last two days`, and named timezones
  remain unsupported. No label IDs changed.
- The browser resolver has been prepared for v6, but the model still needs new
  training/export to label these new expressions correctly.

From the repository root (run these yourself):

```sh
node generator/generate.ts --count 3000 --seed 42 --out data/generated-v6
cd training
uv run --locked python train.py --train ../data/generated-v6/train.jsonl --validation ../data/generated-v6/validation.jsonl --output runs/coverage-v6
uv run --locked python check_predictions.py --checkpoint runs/coverage-v6/best.pt
uv run --locked python export_weights.py --checkpoint runs/coverage-v6/best.pt --out ../web/src/model/weights.json
```

No dataset generation or training was run for this update. Regression checks
should pass before exporting; high confidence alone does not demonstrate correctness.

### V7: bare weekdays

Run `node generator/add-weekdays.ts` to copy v6 records unchanged into a fresh
`data/generated-v7/` directory and append 273 training and 21 validation examples.
These cover all weekdays alone, with clock hours, AM/PM, noon and midnight.
Bare weekdays mean the next future occurrence (noon when no time is supplied).
Validation adds unseen clock combinations; standalone weekday regression cases
are development checks and overlap training phrases, not independent accuracy.

Train with the existing command using `generated-v7` and `runs/coverage-v7`, then
export that run's `best.pt`. The 30-epoch CPU run passed all 321 synthetic validation
sentences and all 75 development regression cases. Earlier datasets/checkpoints
remain intact. A browser WebGPU check confirmed `Monday` is `RELATIVE_DAY` and
resolves to the upcoming Monday at noon.
