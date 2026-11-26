"""Small contract checks for validation, padding, and reproducible batching."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as functional

from dataset import (
    IGNORE_LABEL,
    Example,
    LabeledDataset,
    collate_examples,
    ensure_separate,
    load_labels,
    make_loader,
    parse_example,
)


ROOT = Path(__file__).resolve().parents[1]


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.labels = load_labels(ROOT / 'data/labels.json')
        cls.row = json.loads((ROOT / 'data/examples.jsonl').read_text().splitlines()[0])

    def test_existing_numeric_ids_are_preserved(self):
        row = copy.deepcopy(self.row)
        row.update(text='tomorrow at 3pm', tokens=['tomorrow', 'at', '3', 'pm'],
                   labels=['RELATIVE_DAY', 'CONNECTOR', 'HOUR', 'MERIDIEM'])
        example = parse_example(row, self.labels)

        self.assertEqual(example.label_ids, (1, 12, 8, 10))
        self.assertEqual(example.metadata['context'], row['context'])

    def test_rejects_malformed_records_with_location(self):
        bad_rows = [
            {**self.row, 'labels': []},
            {**self.row, 'labels': ['UNKNOWN']},
            {**self.row, 'tokens': []},
            {**self.row, 'tokens': ['tomorrow']},
            {**self.row, 'context': {'reference': '2026-11-26T12:00:00', 'timeZone': 'UTC'}},
            {**self.row, 'expected': {'kind': 'date', 'value': '2027-02-30'}},
        ]

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'bad.jsonl'

            for row in bad_rows:
                with self.subTest(row=row):
                    path.write_text(json.dumps(row) + '\n')

                    with self.assertRaisesRegex(ValueError, 'bad.jsonl:1:'):
                        LabeledDataset(path, self.labels)

    def test_padding_is_excluded_from_loss_and_metrics(self):
        examples = [
            Example('a', 'relative', 'tomorrow', ('tomorrow',), (1,), {}),
            Example('b', 'offset', 'in two hours', ('in', 'two', 'hours'), (2, 3, 4), {}),
        ]
        batch = collate_examples(examples)

        self.assertEqual(batch['lengths'].tolist(), [1, 3])
        self.assertEqual(batch['mask'].tolist(), [[True, False, False], [True, True, True]])
        self.assertEqual(batch['tokens'][0], ['tomorrow', None, None])
        self.assertEqual(batch['label_ids'][0].tolist(), [1, IGNORE_LABEL, IGNORE_LABEL])

        logits = torch.zeros(2, 3, len(self.labels), requires_grad=True)
        padded_loss = functional.cross_entropy(logits.flatten(0, 1), batch['label_ids'].flatten())
        real_loss = functional.cross_entropy(logits[batch['mask']], batch['label_ids'][batch['mask']])
        torch.testing.assert_close(padded_loss, real_loss)

        padded_loss.backward()

        self.assertEqual(torch.count_nonzero(logits.grad[~batch['mask']]).item(), 0)
        predictions = batch['label_ids'].clone()
        predictions[~batch['mask']] = 0
        accuracy = (predictions[batch['mask']] == batch['label_ids'][batch['mask']]).float().mean()
        self.assertEqual(accuracy.item(), 1.0)

    def test_duplicate_sentences_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'duplicate.jsonl'
            path.write_text(json.dumps(self.row) + '\n' + json.dumps({**self.row, 'id': 'another'}) + '\n')

            with self.assertRaisesRegex(ValueError, 'Duplicate sentence'):
                LabeledDataset(path, self.labels)

    def test_cross_split_overlap_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'data.jsonl'
            path.write_text(json.dumps(self.row) + '\n')
            train = LabeledDataset(path, self.labels)
            path.write_text(json.dumps({**self.row, 'id': 'validation-other'}) + '\n')
            validation = LabeledDataset(path, self.labels)

            with self.assertRaisesRegex(ValueError, 'Sentence shared across splits'):
                ensure_separate(train, validation)

    def test_shuffling_is_repeatable_and_validation_keeps_order(self):
        examples = [Example(str(i), 'relative', 'today', ('today',), (1,), {}) for i in range(10)]

        def collect(seed, shuffle):
            loader = make_loader(examples, batch_size=4, shuffle=shuffle, seed=seed)

            return [identifier for batch in loader for identifier in batch['ids']]

        self.assertEqual(collect(42, True), collect(42, True))
        self.assertNotEqual(collect(42, True), collect(43, True))
        self.assertEqual(collect(42, False), [str(i) for i in range(10)])
        self.assertEqual(sorted(collect(42, True)), sorted(str(i) for i in range(10)))

    def test_label_vocabulary_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'labels.json'
            path.write_text(json.dumps({'schemaVersion': 1, 'labels': [
                {'id': 0, 'name': 'OTHER'}, {'id': 0, 'name': 'HOUR'},
            ]}))

            with self.assertRaisesRegex(ValueError, 'unique and contiguous'):
                load_labels(path)


if __name__ == '__main__':
    unittest.main()
