"""Inspect network shapes and initial scores. This does not train a model."""

import argparse
from pathlib import Path

import torch

from dataset import load_labels
from encoder import encode_text
from model import TokenTagger


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('text', nargs='?', default='March 5 at 3pm')
    parser.add_argument('--device', choices=('cpu', 'mps'), default='cpu')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    encoded = encode_text(args.text)

    if not encoded['tokens']:
        parser.error('Please provide at least one token.')

    if args.device == 'mps' and not torch.backends.mps.is_available():
        parser.error('Apple GPU support is unavailable.')

    labels = load_labels(ROOT / 'data/labels.json')
    names = {identifier: name for name, identifier in labels.items()}
    torch.manual_seed(args.seed)
    model = TokenTagger(num_labels=len(labels)).to(args.device)
    model.eval()

    features = torch.tensor([encoded['feature_ids']], dtype=torch.long, device=args.device)
    mask = torch.ones(features.shape[:2], dtype=torch.bool, device=args.device)

    with torch.no_grad():
        embeddings = model.encoder.embeddings(features, mask)
        contextual = model.encoder.context(embeddings, mask)
        logits = model(features, mask)

    print('UNTRAINED network: these initial scores do not indicate language accuracy.')
    print('Device:', args.device)
    print('Stored parameter entries:', model.parameter_count)
    print('Feature shape:', list(features.shape))
    print('Embedding shape:', list(embeddings.shape))
    print('Context shape:', list(contextual.shape))
    print('Score shape:', list(logits.shape))
    print('\nFirst token:', encoded['tokens'][0])

    for label_id, score in enumerate(logits[0, 0].cpu().tolist()):
        print(f'  {names[label_id]:18} {score:+.4f}')

    print('\nNo weights were updated or saved. No date was resolved.')


if __name__ == '__main__':
    main()
