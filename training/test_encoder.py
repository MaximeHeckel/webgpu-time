"""Check the feature contract, cached batching, and Python/TypeScript parity."""

import json
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from dataset import Example, LabeledDataset, load_labels, make_loader
from encoder import ENCODER_VERSION, FEATURE_NAMES, FEATURE_SIZES, encode_text, encode_tokens, encode_token


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = json.loads((ROOT / 'training/encoder-fixtures.json').read_text())


class EncoderTests(unittest.TestCase):
    def test_fixed_reference_values(self):
        self.assertEqual(ENCODER_VERSION, FIXTURES['encoderVersion'])
        self.assertEqual(list(FEATURE_NAMES), FIXTURES['featureNames'])
        self.assertEqual(list(FEATURE_SIZES), FIXTURES['featureSizes'])

        for case in FIXTURES['cases']:
            with self.subTest(text=case['text']):
                actual = encode_text(case['text'])
                self.assertEqual(actual['tokens'], case['tokens'])
                self.assertEqual([list(row) for row in actual['feature_ids']], case['feature_ids'])

    def test_case_shape_length_and_tokenization(self):
        self.assertEqual(encode_token('March')[0], encode_token('MARCH')[0])
        self.assertEqual(encode_token('March')[1:], (5, 1, 3))
        self.assertEqual(encode_token('MARCH')[3], 2)
        self.assertEqual(encode_token('mArCh')[3], 4)
        self.assertEqual(encode_token('15th')[2], 3)
        self.assertEqual(encode_token(':')[2:], (4, 5))
        self.assertEqual(encode_token('a' * 100)[1], 32)
        self.assertEqual(encode_text('at 9:15am')['tokens'], ['at', '9', ':', '15', 'am'])

    def test_rejects_unsupported_text_and_compound_tokens(self):
        for text in FIXTURES['rejectedTexts']:
            with self.subTest(text=text), self.assertRaises(ValueError):
                encode_text(text)

        for token in ('', '9am', 'two hours', 'today '):
            with self.subTest(token=token), self.assertRaises(ValueError):
                encode_token(token)

    def test_features_do_not_depend_on_targets_or_calendar_context(self):
        first = Example('a', 'relative', 'today', ('today',), (1,), {'expected': 'one date'})
        second = Example('b', 'calendar', 'today', ('today',), (5,), {'expected': 'another date'})
        self.assertEqual(first.feature_ids, second.feature_ids)

    def test_datasets_encode_once_and_batches_pad_with_zero(self):
        labels = load_labels(ROOT / 'data/labels.json')

        for split in ('train', 'validation'):
            with self.subTest(split=split), patch('dataset.encode_tokens', wraps=encode_tokens) as encode:
                dataset = LabeledDataset(ROOT / f'data/generated-1500/{split}.jsonl', labels)
                self.assertEqual(encode.call_count, len(dataset))
                loader = make_loader(dataset, batch_size=32, shuffle=split == 'train')

                for _ in range(2):
                    total = 0

                    for batch in loader:
                        features = batch['feature_ids']
                        mask = batch['mask']
                        self.assertEqual(features.dtype, torch.long)
                        self.assertEqual(list(features.shape), [*mask.shape, len(FEATURE_NAMES)])
                        self.assertTrue(torch.all(features[~mask] == 0).item())

                        for column, size in enumerate(FEATURE_SIZES):
                            self.assertTrue(torch.all(features[:, :, column][mask] > 0).item())
                            self.assertTrue(torch.all(features[:, :, column][mask] < size).item())

                        total += len(batch['ids'])

                    self.assertEqual(total, len(dataset))

                self.assertEqual(encode.call_count, len(dataset))

    def test_typescript_matches_python_for_all_existing_sentences(self):
        texts = [case['text'] for case in FIXTURES['cases']] + FIXTURES['additionalTexts']

        for path in (ROOT / 'data/examples.jsonl', ROOT / 'data/generated-1500/train.jsonl',
                     ROOT / 'data/generated-1500/validation.jsonl'):
            for line in path.read_text().splitlines():
                row = json.loads(line)
                self.assertEqual(encode_text(row['text'])['tokens'], row['tokens'])
                texts.append(row['text'])

        script = '''
            import { pathToFileURL } from 'node:url';
            import { readFileSync } from 'node:fs';
            const encoder = await import(pathToFileURL(process.argv[1]).href);
            const input = JSON.parse(readFileSync(0, 'utf8'));
            const rejected = input.rejected.map(text => {
                try { encoder.encodeText(text); return false; }
                catch { return true; }
            });
            console.log(JSON.stringify({
                version: encoder.ENCODER_VERSION,
                names: encoder.FEATURE_NAMES,
                sizes: encoder.FEATURE_SIZES,
                cases: input.texts.map(encoder.encodeText),
                rejected,
            }));
        '''
        result = subprocess.run(
            ['node', '--input-type=module', '-e', script, str(ROOT / 'browser/src/utils/encoder.ts')],
            input=json.dumps({'texts': texts, 'rejected': FIXTURES['rejectedTexts']}),
            text=True, capture_output=True, check=True,
        )
        actual = json.loads(result.stdout)
        self.assertEqual(actual['version'], ENCODER_VERSION)
        self.assertEqual(actual['names'], list(FEATURE_NAMES))
        self.assertEqual(actual['sizes'], list(FEATURE_SIZES))
        self.assertTrue(all(actual['rejected']))

        for text, encoded in zip(texts, actual['cases'], strict=True):
            with self.subTest(text=text):
                self.assertEqual(encoded, json.loads(json.dumps(encode_text(text))))


if __name__ == '__main__':
    unittest.main()
