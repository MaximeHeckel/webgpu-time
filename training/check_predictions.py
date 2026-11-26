"""Check saved-model labels against curated regression cases, without training."""

import argparse
import json
from pathlib import Path

from predict import load_model, predict


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    args = parser.parse_args()
    model, names, epoch = load_model(args.checkpoint, 'cpu')
    cases = json.loads((ROOT / 'data/regression-cases.json').read_text())
    passed = 0

    print(f'Checkpoint: {args.checkpoint} (epoch {epoch})')

    for case in cases:
        predictions = predict(model, case['text'], names, 'cpu')
        expected = case['labels']

        if len(predictions) != len(expected):
            raise ValueError(f'Annotation length mismatch: {case["text"]}')

        correct = [label for _, label, _ in predictions] == expected
        passed += correct
        print(f'\n{"PASS" if correct else "FAIL"}: {case["text"]}')

        for (token, label, confidence), target in zip(predictions, expected):
            note = '' if label == target else f' — expected {target}'
            print(f'  {token:14} {label:20} {confidence:6.1%}{note}')

    print(f'\n{passed}/{len(cases)} sentences completely correct.')
    print('Development regression checks, not an independent generalization benchmark.')

    raise SystemExit(0 if passed == len(cases) else 1)


if __name__ == '__main__':
    main()
