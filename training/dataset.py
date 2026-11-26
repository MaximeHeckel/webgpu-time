"""Read labeled sentences and assemble batches; fixed features, no training yet."""

import json
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import torch
from torch.utils.data import DataLoader, Dataset

from encoder import FEATURE_NAMES, encode_tokens, tokenize


# PyTorch's cross-entropy loss ignores this target by default. OTHER (0) is
# a real label, so using 0 for padding would incorrectly teach filler tokens.
IGNORE_LABEL = -100


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_labels(path: Path) -> dict[str, int]:
    document = json.loads(path.read_text())
    require(isinstance(document, dict), 'Label vocabulary must be an object.')
    require(document.get('schemaVersion') == 1, 'Unsupported label schema version.')
    entries = document.get('labels')
    require(isinstance(entries, list) and bool(entries), 'Expected a nonempty label list.')
    mapping = {}

    for entry in entries:
        require(isinstance(entry, dict), 'Each label must be an object.')
        name, label_id = entry.get('name'), entry.get('id')
        require(isinstance(name, str) and bool(name), 'Label names must be nonempty strings.')
        require(type(label_id) is int and label_id >= 0, 'Label IDs must be nonnegative integers.')
        require(name not in mapping, f'Duplicate label name: {name}')
        mapping[name] = label_id

    require(sorted(mapping.values()) == list(range(len(mapping))),
            'Label IDs must be unique and contiguous from zero.')

    return mapping


@dataclass(frozen=True)
class Example:
    id: str
    category: str
    text: str
    tokens: tuple[str, ...]
    label_ids: tuple[int, ...]
    # Kept separately from the token targets; never fed into the model.
    metadata: dict[str, Any]
    feature_ids: tuple[tuple[int, int, int, int], ...] = field(init=False)

    def __post_init__(self) -> None:
        # Cache fixed input features once; learned embeddings are not cached.
        object.__setattr__(self, 'feature_ids', encode_tokens(self.tokens))


def parse_example(row: Any, labels: dict[str, int]) -> Example:
    require(isinstance(row, dict), 'Each record must be an object.')

    for key in ('id', 'category', 'text'):
        require(isinstance(row.get(key), str) and bool(row[key].strip()),
                f'{key} must be a nonempty string.')

    tokens, targets = row.get('tokens'), row.get('labels')
    require(isinstance(tokens, list) and bool(tokens), 'tokens must be a nonempty list.')
    require(all(isinstance(t, str) and t and not any(c.isspace() for c in t) for t in tokens),
            'Each token must be a nonempty string without whitespace.')
    require(isinstance(targets, list) and len(targets) == len(tokens),
            'There must be exactly one label per token.')
    require(all(isinstance(label, str) and label in labels for label in targets),
            'Record contains an unknown label.')
    require(''.join(tokens) == ''.join(row['text'].split()),
            'Tokens must reconstruct the text with whitespace removed.')

    require(tokenize(row['text']) == tokens, 'Tokens do not match encoder v1 tokenization.')

    context, expected = row.get('context'), row.get('expected')
    require(isinstance(context, dict), 'context must be an object.')
    require(isinstance(context.get('reference'), str), 'context.reference must be a timestamp.')
    reference = datetime.fromisoformat(context['reference'])
    require(reference.utcoffset() is not None, 'Reference timestamp needs an explicit timezone offset.')
    require(isinstance(context.get('timeZone'), str), 'context.timeZone must be a timezone name.')
    ZoneInfo(context['timeZone'])
    require(isinstance(expected, dict), 'expected must be an object.')

    if expected.get('kind') == 'date':
        value = expected.get('value')
        require(isinstance(value, str), 'Expected date must be a string.')
        require(date.fromisoformat(value).isoformat() == value, 'Expected date must use YYYY-MM-DD.')
    elif expected.get('kind') == 'datetime':
        require(isinstance(expected.get('value'), str), 'Expected datetime must be a string.')
        require(datetime.fromisoformat(expected['value']).utcoffset() is not None,
                'Expected datetime needs an explicit timezone offset.')
    elif expected.get('kind') == 'no_result':
        require(isinstance(expected.get('reason'), str) and bool(expected['reason']),
                'Rejected examples need a reason.')
    else:
        raise ValueError('Unknown expected result kind.')

    metadata = {'context': context, 'expected': expected}

    if 'family' in row:
        require(isinstance(row['family'], str) and bool(row['family']), 'family must be a nonempty string.')
        metadata['family'] = row['family']

    return Example(row['id'], row['category'], row['text'], tuple(tokens),
                   tuple(labels[label] for label in targets), metadata)


class LabeledDataset(Dataset):
    def __init__(self, path: Path, labels: dict[str, int]):
        self.examples: list[Example] = []
        seen_ids, seen_texts = set(), set()

        with path.open() as source:
            for line_number, line in enumerate(source, 1):
                try:
                    example = parse_example(json.loads(line), labels)
                    text_key = example.text.casefold()
                    require(example.id not in seen_ids, f'Duplicate ID: {example.id}')
                    require(text_key not in seen_texts, f'Duplicate sentence: {example.text}')
                except (ValueError, TypeError, KeyError) as error:
                    raise ValueError(f'{path}:{line_number}: {error}') from error

                seen_ids.add(example.id)
                seen_texts.add(text_key)
                self.examples.append(example)

        require(bool(self.examples), f'Dataset is empty: {path}')

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> Example:
        return self.examples[index]


def ensure_separate(train: LabeledDataset, validation: LabeledDataset) -> None:
    train_ids = {row.id for row in train}
    train_texts = {row.text.casefold() for row in train}

    for row in validation:
        require(row.id not in train_ids, f'ID shared across splits: {row.id}')
        require(row.text.casefold() not in train_texts, f'Sentence shared across splits: {row.text}')


def collate_examples(examples: list[Example]) -> dict[str, Any]:
    """Pad only to this batch's longest sentence, retaining every real token."""
    require(bool(examples), 'Cannot assemble an empty batch.')
    lengths = torch.tensor([len(row.tokens) for row in examples], dtype=torch.long)
    width = int(lengths.max().item())
    label_ids = torch.full((len(examples), width), IGNORE_LABEL, dtype=torch.long)
    mask = torch.arange(width).unsqueeze(0) < lengths.unsqueeze(1)
    feature_ids = torch.zeros((len(examples), width, len(FEATURE_NAMES)), dtype=torch.long)
    tokens = []

    for index, row in enumerate(examples):
        label_ids[index, :len(row.tokens)] = torch.tensor(row.label_ids, dtype=torch.long)
        feature_ids[index, :len(row.tokens)] = torch.tensor(row.feature_ids, dtype=torch.long)

        # None is padding, not a token that the model should learn.
        tokens.append([*row.tokens, *([None] * (width - len(row.tokens)))])

    return {
        'ids': [row.id for row in examples],
        'tokens': tokens,
        'label_ids': label_ids,
        'feature_ids': feature_ids,
        'lengths': lengths,
        'mask': mask,
        'metadata': [row.metadata for row in examples],
    }


def make_loader(dataset: LabeledDataset, *, batch_size: int, shuffle: bool,
                seed: int = 42) -> DataLoader:
    require(type(batch_size) is int and batch_size > 0, 'batch_size must be a positive integer.')
    generator = torch.Generator().manual_seed(seed)

    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      generator=generator, collate_fn=collate_examples,
                      num_workers=0, drop_last=False)
