"""Check actual learning, validation isolation, padding, and checkpoint reload."""

import tempfile
import unittest
from pathlib import Path

import torch

from dataset import Example, collate_examples
from model import TokenTagger
from train import MODEL_CONFIG, run_epoch, save_checkpoint


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = TokenTagger(num_labels=2)
        self.batch = collate_examples([
            Example('a', 'relative', 'tomorrow', ('tomorrow',), (1,), {}),
            Example('b', 'relative', 'at noon', ('at', 'noon'), (0, 1), {}),
        ])

    def test_learning_reduces_loss_and_validation_does_not_update(self):
        before = {name: value.clone() for name, value in self.model.state_dict().items()}
        initial = run_epoch(self.model, [self.batch], 'cpu')

        for name, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]))

        self.assertTrue(all(parameter.grad is None for parameter in self.model.parameters()))
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.02)

        for _ in range(20):
            run_epoch(self.model, [self.batch], 'cpu', optimizer)

        final = run_epoch(self.model, [self.batch], 'cpu')
        self.assertLess(final['loss'], initial['loss'] / 4)
        self.assertEqual(final['sentence_accuracy'], 1.0)
        self.assertFalse(torch.equal(self.model.classifier.weight, before['classifier.weight']))

    def test_metrics_ignore_padding_and_weight_tokens_across_batches(self):
        together = run_epoch(self.model, [self.batch], 'cpu')
        separate = []

        for index, length in enumerate([1, 2]):
            separate.append({key: self.batch[key][index:index + 1, :length]
                             for key in ('feature_ids', 'label_ids', 'mask')})

        split = run_epoch(self.model, separate, 'cpu')

        for key in together:
            self.assertAlmostEqual(together[key], split[key], places=6)

        empty = {key: value.clone() for key, value in separate[0].items()}
        empty['mask'].fill_(False)
        empty['label_ids'].fill_(-100)
        self.assertEqual(together, run_epoch(self.model, [empty, self.batch], 'cpu'))

        with self.assertRaisesRegex(ValueError, 'No real tokens'):
            run_epoch(self.model, [empty], 'cpu')

    def test_checkpoint_reload_preserves_predictions(self):
        metrics = run_epoch(self.model, [self.batch], 'cpu')

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'best.pt'
            save_checkpoint(path, self.model, {'OTHER': 0, 'RELATIVE_DAY': 1},
                            1, metrics, {'seed': 42}, {})
            saved = torch.load(path, weights_only=True)

        restored = TokenTagger(**saved['model_config'])
        restored.load_state_dict(saved['model_state'])
        self.assertEqual(saved['model_config'], {'num_labels': 2, **MODEL_CONFIG})
        self.assertEqual(saved['validation'], metrics)

        with torch.no_grad():
            expected = self.model(self.batch['feature_ids'], self.batch['mask'])
            actual = restored(self.batch['feature_ids'], self.batch['mask'])

        torch.testing.assert_close(expected, actual, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
