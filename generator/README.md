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
