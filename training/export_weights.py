"""Export trained float32 weights and their layout as browser-readable JSON."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from encoder import ENCODER_VERSION, FEATURE_NAMES, FEATURE_SIZES
from predict import load_model


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / 'training/runs/coverage-v4/best.pt'
DEFAULT_OUTPUT = ROOT / 'browser/src/model/weights.json'


def export_weights(checkpoint_path: Path, output_path: Path) -> dict:
    if checkpoint_path.resolve() == output_path.resolve():
        raise ValueError('Output must not overwrite the checkpoint.')

    # Reuse inference loading checks for the encoder, label mapping, and shapes.
    model, names, epoch = load_model(checkpoint_path, 'cpu')
    encoder = model.encoder
    tensors = {}

    for name, tensor in model.state_dict().items():
        if tensor.dtype != torch.float32 or not torch.isfinite(tensor).all().item():
            raise ValueError(f'{name}: expected finite float32 weights.')

        # Flatten in PyTorch's contiguous order; retain shapes for reconstruction.
        tensors[name] = {
            'shape': list(tensor.shape),
            'values': tensor.contiguous().reshape(-1).tolist(),
        }

    document = {
        'formatVersion': 1,
        'architecture': 'token-tagger-conv1d-v1',
        'dtype': 'float32',
        'modelConfig': {
            'numLabels': model.num_labels,
            'embeddingDim': encoder.embeddings.embedding_dim,
            'contextDim': encoder.context.context_dim,
            'windowSize': encoder.context.window_size,
        },
        'encoder': {
            'version': ENCODER_VERSION,
            'featureNames': list(FEATURE_NAMES),
            'featureSizes': list(FEATURE_SIZES),
        },
        'labels': [names[index] for index in range(model.num_labels)],
        'source': {
            'checkpointSha256': hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
            'epoch': epoch,
        },
        'tensors': tensors,
    }

    # Decimal JSON numbers round-trip to the original float32 values.
    # The browser will convert values to Float32Array before GPU upload.
    serialized = json.dumps(document, separators=(',', ':'), allow_nan=False) + '\n'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + '.tmp')
    temporary.write_text(serialized)
    temporary.replace(output_path)

    return document


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    try:
        document = export_weights(args.checkpoint, args.out)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.error(str(error))

    count = sum(len(tensor['values']) for tensor in document['tensors'].values())
    print(f'Exported {count:,} float32 parameter entries from epoch {document["source"]["epoch"]}.')
    print(f'Output: {args.out} ({args.out.stat().st_size:,} bytes of JSON)')


if __name__ == '__main__':
    main()
