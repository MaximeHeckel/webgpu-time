# Token features — version 1

The encoder turns each token into four integer IDs. It uses no label vocabulary, date rules, reference timestamp, or model weights. It runs once when an example is loaded; the resulting features stay in memory and are reused across epochs. In the browser it will run on each new input sentence.

## Inspect a sentence

From `training/`:

```sh
uv run --locked python inspect_features.py "March 15th at 9:30am"
uv run --locked python inspect_data.py
uv run --locked python -m unittest -v test_dataset test_encoder
```

The cross-language test also needs Node.js 22.18+ to load the TypeScript directly. The current tests check the existing `data/generated-1500/` corpus without modifying or regenerating it.

## Read the code

- `training/encoder.py`: Python tokenizer, spelling hash, and four feature IDs.
- `browser/src/utils/encoder.ts`: matching TypeScript implementation, usable in browser code (no Node dependencies).
- `browser/src/utils/tokenizer.ts`: shared tokenizer, also re-exported by the generator's existing tokenizer entry point.
- `training/encoder-fixtures.json`: versioned reference examples and edge-case sentences.
- `training/inspect_features.py`: prints a sentence's feature IDs.
- `training/dataset.py`: computes features once in `Example.__post_init__`, then copies cached rows into padded batch tensors.

## The four columns

| Column | Real-token IDs | Rule | Future embedding table size |
| --- | --- | --- | --- |
| spelling | 1–1024 | `1 + (FNV-1a(lowercase ASCII token) % 1024)` | 1025 |
| length | 1–32 | Character count, capped at 32 | 33 |
| kind | 1–4 | Word=1, digits=2, ordinal=3, symbol=4 | 5 |
| case | 1–5 | Lowercase=1, uppercase=2, title case=3, mixed=4, no letters=5 | 6 |

IDs in different columns belong to different tables. For example, kind ID 3 means ordinal; case ID 3 means title case. They are not semantic output labels such as MONTH or HOUR.

The spelling hash starts at 2166136261, XORs each lowercase ASCII byte, then multiplies by 16777619 with unsigned 32-bit overflow. Python masks with `0xffffffff`; TypeScript uses `Math.imul` and `>>> 0`. Never use Python's built-in `hash()` here.

Case is measured on letters only: `15th` is lowercase, `:` has no letters. A single uppercase letter counts as uppercase before checking title case. Ordinals are digit sequences with lowercase st/nd/rd/th suffixes, matching the existing tokenizer. These features do not validate calendar meaning or ordinal spelling.

## Tokens and padding

Version 1 explicitly supports ASCII English only. Non-ASCII text is rejected rather than silently encoded differently across languages. Whitespace is omitted; spelling and case are preserved. `9:30am` becomes `9`, `:`, `30`, `am`; `15th` stays together. Unsupported characters dropped by the original regex, such as underscores, now cause an explicit error. Empty input produces no tokens; empty examples remain invalid for training.

Real tokens never use feature ID 0. Padding uses `[0, 0, 0, 0]`. Batches now include `feature_ids`, an integer tensor shaped `[sentences, positions, 4]`, alongside the existing mask, lengths, and labels. Labels still use `-100` for ignored targets. The future embedding tables must reserve row 0 for padding, and the future context layer must respect the mask.

## What is learned later?

None of these encoding rules are learned. The next ticket will create embedding tables: each feature ID selects a vector of trainable numbers. The network will learn how those vectors and neighboring tokens relate to labels. Embeddings must be recalculated during each forward pass as the weights change; only the fixed feature IDs are cached.

Spelling hashes can collide: different words may share one ID. This is a deliberate size tradeoff, not a unique word dictionary. Shape, case, length, and eventually sentence context provide additional information; their usefulness must be measured after training. This is our initial compact encoding design, not an exact reproduction of gpu-time's architecture.
