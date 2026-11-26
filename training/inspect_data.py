"""Validate existing datasets and print one batch from each split."""

import argparse
from collections import Counter
from pathlib import Path

from dataset import LabeledDataset, ensure_separate, load_labels, make_loader


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, default=ROOT / 'data/generated-1500/train.jsonl')
    parser.add_argument('--validation', type=Path, default=ROOT / 'data/generated-1500/validation.jsonl')
    parser.add_argument('--labels', type=Path, default=ROOT / 'data/labels.json')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    labels = load_labels(args.labels)
    names = {label_id: name for name, label_id in labels.items()}
    train = LabeledDataset(args.train, labels)
    validation = LabeledDataset(args.validation, labels)
    ensure_separate(train, validation)

    for name, dataset, shuffle in [('train', train, True), ('validation', validation, False)]:
        print(f'\n{name}: {len(dataset)} examples')
        print(f'Categories: {dict(sorted(Counter(row.category for row in dataset).items()))}')
        print(f'Timezones: {dict(Counter(row.metadata["context"]["timeZone"] for row in dataset))}')
        print(f'Result kinds: {dict(Counter(row.metadata["expected"]["kind"] for row in dataset))}')

        loader = make_loader(dataset, batch_size=args.batch_size, shuffle=shuffle, seed=args.seed)
        batch = next(iter(loader))
        print(f'Label shape [sentences, positions]: {list(batch["label_ids"].shape)}')
        print(f'Feature shape [sentences, positions, features]: {list(batch["feature_ids"].shape)}')
        print(f'Lengths: {batch["lengths"].tolist()}')
        print(f'Mask (True = real token): {batch["mask"].tolist()}')

        for index, example_id in enumerate(batch['ids']):
            print(f'  {example_id}')

            for token, label_id in zip(batch['tokens'][index], batch['label_ids'][index].tolist()):
                print(f'    {str(token) if token is not None else "<PAD>":16} '
                      f'{label_id:4}  {names.get(label_id, "<IGNORE>")}')

    print('\nValidation passed; no shared IDs or sentences between splits.')
    print('Each real token now has 4 fixed feature IDs; padded feature rows are zero.')
    print('No files were generated or modified, and no model was trained.')


if __name__ == '__main__':
    main()
