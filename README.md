## webgpu-time

A from-scratch re-implementation of gpu-time for learning model training and browser-based inference with WebGPU.

Original project by Arik Chakma: [Repository](https://github.com/arikchakma/gpu-time) · [Website](https://gpu-time.arikko.dev/)

Requires Node.js with native TypeScript support, uv, pnpm, and a WebGPU-capable browser. Run from the repository root; use fresh dataset and training output directories for each run.

### Generate examples

```sh
node generator/generate.ts --count 3000 --seed 42 --out data/generated-v6
node generator/add-weekdays.ts

```

### Train

```sh
cd training
uv run --locked python train.py --train ../data/generated-v7/train.jsonl --validation ../data/generated-v7/validation.jsonl --output runs/coverage-v7

```

### Check predictions

```sh
uv run --locked python check_predictions.py --checkpoint runs/coverage-v7/best.pt
uv run --locked python predict.py "Tomorrow at 3pm" --checkpoint runs/coverage-v7/best.pt

```

### Export weights to the browser app

```sh
uv run --locked python export_weights.py --checkpoint runs/coverage-v7/best.pt --out ../web/src/model/weights.json

```

### Start the web app

```sh
cd ../web
pnpm install
pnpm dev
```
