"""Show fixed numerical features for a sentence; no model is involved."""

import argparse

from encoder import FEATURE_NAMES, FEATURE_SIZES, encode_text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('text', nargs='?', default='tomorrow at 3pm')
    args = parser.parse_args()
    encoded = encode_text(args.text)

    print('Feature order:', ', '.join(FEATURE_NAMES))
    print('Embedding table sizes (including padding):', FEATURE_SIZES)
    print(f'{"token":18} {"spelling":>8} {"length":>8} {"kind":>8} {"case":>8}')

    for token, features in zip(encoded['tokens'], encoded['feature_ids']):
        print(f'{token:18} ' + ' '.join(f'{value:8}' for value in features))

    print('\nThese are input features, not predicted labels or learned embeddings.')
    print('Spelling hashes can collide. Padding uses [0, 0, 0, 0].')


if __name__ == '__main__':
    main()
