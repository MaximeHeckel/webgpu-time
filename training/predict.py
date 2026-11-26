"""Load trained weights and predict one label per token, without training."""

import argparse
from pathlib import Path

import torch

from encoder import ENCODER_VERSION, FEATURE_NAMES, FEATURE_SIZES, encode_text
from model import TokenTagger


DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / 'runs/patterns-v2/best.pt'


def load_model(path: Path, device: str):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)

    if (checkpoint.get('format_version') != 1
            or checkpoint.get('encoder_version') != ENCODER_VERSION
            or checkpoint.get('feature_names') != list(FEATURE_NAMES)
            or checkpoint.get('feature_sizes') != list(FEATURE_SIZES)):
        raise ValueError('Checkpoint is incompatible with this encoder.')

    labels = checkpoint['labels']
    config = checkpoint['model_config']

    if (not isinstance(labels, dict)
            or any(not isinstance(name, str) or type(value) is not int
                   for name, value in labels.items())
            or sorted(labels.values()) != list(range(config['num_labels']))):
        raise ValueError('Checkpoint label mapping does not match its output dimensions.')

    model = TokenTagger(**config)
    model.load_state_dict(checkpoint['model_state'])
    model.to(device)
    model.eval()
    names = {identifier: name for name, identifier in labels.items()}

    return model, names, checkpoint['epoch']


def predict(model, text: str, names: dict[int, str], device: str):
    encoded = encode_text(text)

    if not encoded['tokens']:
        raise ValueError('Please provide at least one token.')

    features = torch.tensor([encoded['feature_ids']], dtype=torch.long, device=device)
    mask = torch.ones(features.shape[:2], dtype=torch.bool, device=device)

    # Inference calculates outputs only; no gradients or weight updates.
    with torch.inference_mode():
        logits = model(features, mask)
        probabilities = torch.softmax(logits, dim=-1)
        confidence, label_ids = probabilities[0].max(dim=-1)

    return [(token, names[label_id], score)
            for token, label_id, score in zip(encoded['tokens'],
                                             label_ids.cpu().tolist(),
                                             confidence.cpu().tolist())]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('text', help='Sentence to label, enclosed in quotes.')
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--device', choices=('cpu', 'mps'), default='cpu')
    args = parser.parse_args()

    if args.device == 'mps' and not torch.backends.mps.is_available():
        parser.error('Apple GPU support is unavailable.')

    try:
        model, names, epoch = load_model(args.checkpoint, args.device)
        predictions = predict(model, args.text, names, args.device)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.error(str(error))

    print(f'Checkpoint: {args.checkpoint} (epoch {epoch})')
    print(f'Device: {args.device}\n')
    print(f'{"Token":18} {"Predicted label":20} Confidence')

    for token, label, confidence in predictions:
        print(f'{token:18} {label:20} {confidence:9.1%}')

    print('\nConfidence is a model estimate, not a guarantee of correctness.')
    print('Token labels only: no date was resolved and no weights were changed.')


if __name__ == '__main__':
    main()
