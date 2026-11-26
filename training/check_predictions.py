"""Check saved-model labels against curated regression cases, without training."""

import argparse
import json
import os
import sys
from pathlib import Path

from predict import load_model, predict


ROOT = Path(__file__).resolve().parents[1]


def colorize(text: str, color: str, enabled: bool) -> str:
    return f'\033[{color}m{text}\033[0m' if enabled else text


def format_confidence(confidence: float, correct: bool, color: bool) -> str:
    # An incorrect prediction is always red, even at very high confidence.
    if not correct or confidence < 0.85:
        shade = '91'
    elif confidence < 0.90:
        shade = '38;5;208'
    elif confidence < 0.95:
        shade = '93'
    else:
        shade = '92'

    return colorize(f'{confidence:7.2%}', shade, color)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--color', choices=('auto', 'always', 'never'), default='auto',
                        help='Auto respects NO_COLOR and redirected output.')
    args = parser.parse_args()
    color = args.color == 'always' or (args.color == 'auto' and sys.stdout.isatty()
                                     and 'NO_COLOR' not in os.environ and os.environ.get('TERM') != 'dumb')
    model, names, epoch = load_model(args.checkpoint, 'cpu')
    cases = json.loads((ROOT / 'data/regression-cases.json').read_text())
    passed = 0

    print(f'Checkpoint: {args.checkpoint} (epoch {epoch})')
    print('Confidence: ' + ' | '.join(colorize(text, shade, color) for text, shade in [
        ('>=95% green', '92'), ('90–<95% yellow', '93'),
        ('85–<90% orange', '38;5;208'), ('<85% or incorrect red', '91'),
    ]))
    print('PASS/FAIL checks labels; percentages are model confidence, not accuracy.')

    for case in cases:
        predictions = predict(model, case['text'], names, 'cpu')
        expected = case['labels']

        if len(predictions) != len(expected):
            raise ValueError(f'Annotation length mismatch: {case["text"]}')

        correct = [label for _, label, _ in predictions] == expected
        passed += correct
        status = colorize('PASS' if correct else 'FAIL', '92' if correct else '91', color)
        print(f'\n{status}: {case["text"]}')

        for (token, label, confidence), target in zip(predictions, expected):
            note = '' if label == target else f' — expected {target}'
            percentage = format_confidence(confidence, label == target, color)
            print(f'  {token:14} {label:20} {percentage}{note}')

    print(f'\n{passed}/{len(cases)} sentences completely correct.')
    print('Development regression checks, not an independent generalization benchmark.')

    raise SystemExit(0 if passed == len(cases) else 1)


if __name__ == '__main__':
    main()
