# Python training environment

This folder holds the Python side of the date-parser project. The first setup check verifies calculations and gradients; it does not train a model or run the data generator.

## Install and reproduce

Install uv once with Homebrew, if needed:

```sh
brew install uv
```

From the project root:

```sh
cd training
uv sync --locked
uv run --locked python check_setup.py
```

`uv sync --locked` installs the exact dependency resolution from `uv.lock` into `.venv`. uv uses the Python version in `.python-version` and can download that version if missing. An existing compatible interpreter, such as Homebrew Python, can also be used. A clean setup requires network access for packages and any missing interpreter.

`uv run` selects this environment automatically; manual activation is optional:

```sh
source .venv/bin/activate
python check_setup.py
deactivate
```

## What the check does

- Prints Python, PyTorch, and NumPy versions.
- On CPU, computes x² at x=3 and checks the result is 9 and the gradient is 6.
- Repeats that calculation and backpropagation on Apple's GPU through PyTorch's MPS backend when available. A GPU execution error fails the check; it does not silently fall back to CPU.
- Verifies conversion of a NumPy array to a PyTorch tensor.

Explicit device selection:

```sh
uv run --locked python check_setup.py --device cpu
uv run --locked python check_setup.py --device mps
```

The default `all` checks CPU and skips MPS if unavailable. Explicit `mps` fails if Apple GPU support is unavailable. PyTorch Metal execution is separate from the WebGPU browser runtime we will build later.

## Files

| File | Purpose |
| --- | --- |
| `pyproject.toml` | Project metadata and dependency requirements, similar to package.json |
| `uv.lock` | Exact resolved dependency versions, similar to pnpm-lock.yaml |
| `.python-version` | Python interpreter selection: 3.14.3 |
| `.venv/` | Generated local environment; do not commit |
| `check_setup.py` | Reusable environment and gradient check |

Keep the configuration, lockfile, README, and script in version control. The root `.gitignore` excludes virtual environments and Python bytecode. At setup time the project folder has not yet been initialized as a Git repository, so these files are ready to track rather than already tracked.

## Initial setup already performed

The environment was initialized with `uv init --bare --python 3.14.3`, followed by `uv add torch` and `uv add numpy`. For reproduction, use `uv sync --locked` instead of repeating those dependency changes.

## Load and inspect datasets (MAX-195)

The loader reads the existing data; it never runs the generator. From `training/`:

```sh
uv run --locked python inspect_data.py
uv run --locked python -m unittest -v test_dataset
```

Defaults point to `data/generated-1500/` relative to the project, independent of the current directory. Override paths or batch size when needed:

```sh
uv run --locked python inspect_data.py \
  --train ../data/generated-1500/train.jsonl \
  --validation ../data/generated-1500/validation.jsonl \
  --labels ../data/labels.json \
  --batch-size 4 \
  --seed 42
```

### Read the code

- `dataset.py`: validates records and label IDs, exposes a dataset, and assembles batches with PyTorch's DataLoader.
- `inspect_data.py`: reports counts and prints the first training and validation batches.
- `test_dataset.py`: checks malformed data, split leakage, label mapping, shuffle reproducibility, and ignored padding in a toy loss/gradient calculation.

### What a batch contains

| Field | Meaning |
| --- | --- |
| `ids` | Original example IDs for debugging |
| `tokens` | Rows of token strings, padded on the right with `None` |
| `feature_ids` | Integer tensor `[batch size, longest sentence, 4]`; padding is zero |
| `label_ids` | Integer tensor `[batch size, longest sentence]`; padded targets are `-100` |
| `lengths` | Number of real tokens in each sentence |
| `mask` | Boolean tensor of the same shape as labels: True for a real token |
| `metadata` | Reference instant, timezone, expected application result, and optional phrase family |

`OTHER` (ID 0) is a real label, not padding. The sentinel `-100` is PyTorch cross-entropy's default ignored target. Future loss code must preserve that ignore setting, and metric code must select only `mask == True` positions. The mask must also be respected by the future context layer.

Training uses seeded shuffling. Two fresh loaders with the same seed reproduce the same sequence of epoch orders; successive epochs of one training loader advance its random state. Validation stays in file order. Partial final batches are retained, and nothing is truncated.

The loader rejects duplicate IDs or sentences within each file and overlap across train/validation. It checks record structure, token/label alignment, label names, and date/time metadata syntax. This does not prove that every sentence's annotation or expected result is semantically correct, or establish complete generalization to unseen phrase families.

The current generated corpus is positive-only and UTC-only. Token strings remain available for inspection; MAX-196 adds cached numerical feature IDs. Reference dates and expected timestamps remain metadata and must not be model inputs. No model training is implemented here.

## Encode input features (MAX-196)

See [ENCODING.md](ENCODING.md) for the four feature columns, exact cross-language rules, and padding contract.

```sh
uv run --locked python inspect_features.py "tomorrow at 3pm"
uv run --locked python -m unittest -v test_dataset test_encoder
```

The loader now encodes each example once and caches feature IDs in memory. No model training is performed.

## Network, step 1: embeddings (MAX-197)

`TokenEmbeddings` in `model.py` is the first network component, built as a PyTorch `nn.Module`.

- `__init__` creates four embedding tables, one for each feature column. Each ID selects a row of 24 learnable numbers (configurable with `embedding_dim`). Row zero is reserved for padding.
- `forward` looks up the four rows for each token, sums them and divides by 2 (the square root of four) to keep the initial scale similar to a single table. It produces one 24-number vector per token.
- Input shape: `[sentences, positions, 4]`. Output shape: `[sentences, positions, 24]`. The accompanying boolean mask keeps padding at zero.
- Default storage: 25,656 parameter entries, including 96 entries in the four padding rows. Padding rows start at zero and receive no embedding gradient.
- These vectors start randomly and have not learned any meaning. Context and classifier layers follow below; the training loop is described below. The 24-dimensional width is a starting choice, not a measured optimum.

Run the focused checks:

```sh
uv run --locked python -m unittest -v test_model
```

These verify shape, masking, gradients, and CPU/MPS agreement when available. They compute test gradients without an optimizer or any weight updates.

## Network, step 2: local context (MAX-197)

`LocalContext` in `model.py` reads each token vector together with the two tokens on either side. A single learned Conv1d with a five-token window mixes all 24 input coordinates into 24 output coordinates. The same filter is reused at every sentence position. At the edges, missing neighbors count as zeros.

For example, the token `5` has identical input features in `March 5` and `at 5pm`, but its neighbors differ. The context layer can therefore produce different vectors for it. It has not yet learned what those differences mean.

- `__init__`: creates the convolution weights and a bias for each output coordinate.
- `forward`: masks input padding, swaps axes for PyTorch's Conv1d, mixes neighbors, swaps back, applies ReLU (negative values become zero), and masks output padding again.
- Input and default output shape: `[sentences, positions, 24]`. Tokens stay separate; this does not collapse a sentence into one vector.
- `TokenEncoder` connects embeddings to local context. Call `model(batch['feature_ids'], batch['mask'])` on an instance of `TokenEncoder`.
- Default context parameters: `24 × 24 × 5 + 24 = 2,904`. Combined with embeddings: 28,560 stored entries.
- A single layer sees only a radius of two tokens. Long-distance dependencies are not covered yet. This is a simple baseline, not a reproduction of gpu-time's bidirectional scan architecture.
- The operations (weighted sums, bias, ReLU, masking) can later be implemented in WGSL, but WebGPU parity has not been tested.

```sh
uv run --locked python -m unittest -v test_model test_context
```

Tests cover neighbor influence and window limits, an explicit arithmetic reference, padding and batch isolation, shape and gradient flow on a real data batch, and actual CPU/MPS agreement. No optimizer step or training is run. The classifier below turns each contextual vector into 13 label scores.

## Network, step 3: classifier (MAX-197)

`TokenTagger` in `model.py` connects the full network. `num_labels` is supplied from `len(load_labels(...))`, currently 13; output column indices follow the existing label IDs.

```python
model = TokenTagger(num_labels=len(labels))
logits = model(batch['feature_ids'], batch['mask'])
# logits: [sentences, positions, 13]
```

Its `forward` first runs embeddings and context, then applies `nn.Linear(context_dim, num_labels)` to each token's vector. One set of classifier weights is shared across positions. Each label score is a weighted sum of the 24 context coordinates plus a bias. No softmax or ReLU is applied to these raw scores (logits); they can be negative and are not probabilities.

The classifier adds `24 × 13 + 13 = 325` parameter entries. The complete default network stores **28,885** entries, including the 96 reserved embedding padding entries. Widths and context window remain configurable.

Inspect the structure and first token's random initial scores:

```sh
uv run --locked python inspect_model.py "March 5 at 3pm"
uv run --locked python inspect_model.py "March 5 at 3pm" --device mps
uv run --locked python -m unittest -v test_model test_context test_classifier
```

The inspector initializes a fresh untrained model each time with a seed (default 42), reports shapes and parameter count, and prints one score for each label. It does not train, save weights, or resolve dates.

The training loop passes raw logits to cross-entropy, using `-100` padded targets. For predictions, `logits.argmax(dim=-1)` selects label IDs, but only positions selected by the mask should be shown or scored. Padded logits are zeros; they are not valid predictions. An all-padding batch must be skipped for a mean cross-entropy loss because it contains no targets.

Focused tests verify output shape and label-column semantics, padding invariance, loss/gradient flow through every component, and CPU/MPS agreement without updating weights. Passing these checks demonstrates working calculations, not language accuracy. The training loop below adds actual weight updates and evaluation.


## Train the model

From `training/`, run:

```sh
uv run --locked python train.py
```

This starts from random weights and runs 30 epochs on CPU. An **epoch** is one complete pass through the 1,500 training sentences, in shuffled batches of 32. These defaults are a starting experiment, not tuned settings.

For every batch, `run_epoch` in `train.py`:

1. Runs the network to produce 13 raw scores per token.
2. Calculates cross-entropy against the correct labels, ignoring padding (`-100`).
3. Clears old gradients, calculates new gradients with `loss.backward()`, and updates weights with Adam's `optimizer.step()`.
4. Counts correct real tokens and sentences whose every token label is correct.

After each epoch, the same function evaluates the 150 validation sentences with no optimizer and no gradient recording. Validation does not update weights. The printed training metrics combine predictions made throughout the epoch while weights are changing; validation evaluates the final weights for that epoch.

The first run creates `training/runs/first/`:

- `best.pt`: weights from the epoch with lowest validation loss, model dimensions, label mapping, encoder contract, seed/settings, dataset hashes, and validation metrics.
- `metrics.csv`: training and validation loss, token accuracy, and whole-sentence accuracy for each epoch. Accuracy values are fractions from 0 to 1.

Lower loss is better. Higher accuracy is better. A fully correct sentence means every **token label** matches; it does not mean we resolved a date. Frequent labels can dominate token accuracy. These generated positive UTC examples do not establish performance on arbitrary English or rejected inputs.

For another run, choose a fresh output directory. Existing directories are rejected to protect earlier results:

```sh
uv run --locked python train.py --device mps --output runs/mps-first
uv run --locked python train.py --epochs 10 --batch-size 32 --learning-rate 0.001 --seed 42 --output runs/experiment-2
```

MPS uses the Apple GPU; CPU is the default because the model is small. Neither option runs WebGPU. A fixed seed makes initialization and shuffle repeatable within a compatible environment; identical results across devices or versions are not guaranteed. Each command starts a fresh model; resuming training is not implemented.

`inspect_model.py` still creates a random model. It does **not** automatically load `best.pt`. A saved checkpoint can be loaded in Python like this (illustration):

```python
checkpoint = torch.load('runs/first/best.pt', map_location='cpu', weights_only=True)
model = TokenTagger(**checkpoint['model_config'])
model.load_state_dict(checkpoint['model_state'])
model.eval()
```

Use the checkpoint's label mapping and the matching encoder version when interpreting predictions. Checkpoints currently contain model weights, not optimizer state or a browser export.

```sh
uv run --locked python -m unittest discover -v
```

The focused training tests check loss reduction on a tiny example, validation without weight changes, padding-aware metrics across differently sized batches, and identical predictions after checkpoint reload. One-epoch CLI checks on CPU and MPS used temporary output directories; a full default training run has not been performed.

## Predict with trained weights

Unlike `inspect_model.py`, `predict.py` loads your saved model. From `training/`:

```sh
uv run --locked python predict.py "March 5 at 3pm"
uv run --locked python predict.py "remind me two weeks from now"
uv run --locked python predict.py "at 11:38 tomorrow" --device mps
```

The default checkpoint is `runs/patterns-v2/best.pt`, resolved relative to this folder. To select another trained model:

```sh
uv run --locked python predict.py "March 5 at 3pm" --checkpoint runs/first/best.pt
```

The script checks encoder compatibility, rebuilds the saved architecture, loads weights and label names from the checkpoint, encodes your text, and prints each token's predicted label and softmax confidence. Confidence is not measured accuracy. No optimizer, training, saved-file changes, or date resolution occurs. English ASCII input only, following encoder v1.

Try independently written sentences and compare labels with your expected answers; this interactive inspection is not an independent accuracy benchmark.

## Export weights for the browser

From `training/`:

```sh
uv run --locked python export_weights.py
```

Defaults read `runs/coverage-v4/best.pt` and write `browser/src/model/weights.json`, both resolved relative to the repository. Running again replaces that generated JSON file. Override either path when needed:

```sh
uv run --locked python export_weights.py --checkpoint runs/coverage-v4/best.pt --out ../browser/src/model/weights.json
```

The exporter checks checkpoint compatibility and finite float32 values. It saves model dimensions, encoder version/features, label names in output-column order, source checkpoint hash/epoch, and named tensors. Each tensor has a `shape` and flat `values` in contiguous PyTorch order. No quantization or retraining occurs. JSON text is larger than the roughly 113 KiB of raw float32 values; the browser will convert arrays to `Float32Array`.

Tensor layout: embedding weights are `[rows, embeddingDim]`; convolution weights are `[contextDim, embeddingDim, windowSize]`; classifier weights are `[numLabels, contextDim]`; biases are one-dimensional. The last dimension varies fastest. The browser must reproduce embedding sum divided by sqrt(4), centered zero-padded convolution, ReLU, and the linear classifier. Exporting numbers alone does not implement WebGPU inference.
