"""Verify the full network contract without an optimizer or training run."""

import unittest
from pathlib import Path

import torch
import torch.nn.functional as functional

from dataset import LabeledDataset, load_labels, make_loader
from encoder import encode_tokens
from model import TokenTagger


ROOT = Path(__file__).resolve().parents[1]


class ClassifierTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.labels = load_labels(ROOT / 'data/labels.json')
        self.model = TokenTagger(num_labels=len(self.labels))
        self.features = torch.tensor([encode_tokens(['March', '5'])], dtype=torch.long)
        self.mask = torch.ones(1, 2, dtype=torch.bool)

    def test_output_dimensions_and_parameter_counts(self):
        self.assertEqual(tuple(self.model(self.features, self.mask).shape), (1, 2, 13))
        self.assertEqual(self.model.parameter_count, 28885)
        self.assertEqual(sum(p.numel() for p in self.model.classifier.parameters()), 325)
        smaller = TokenTagger(num_labels=7, embedding_dim=8, context_dim=12, window_size=3)
        self.assertEqual(tuple(smaller(self.features, self.mask).shape), (1, 2, 7))

        for count in (0, -1, True, 1.5):
            with self.subTest(count=count), self.assertRaises(ValueError):
                TokenTagger(num_labels=count)

    def test_scores_are_raw_and_each_column_matches_a_label_id(self):
        # Force known scores, including negatives, independently of the encoder.
        with torch.no_grad():
            self.model.classifier.weight.zero_()
            self.model.classifier.bias.copy_(torch.arange(13, dtype=torch.float32) - 8)

        logits = self.model(self.features, self.mask)
        torch.testing.assert_close(logits[0, 0], torch.arange(13, dtype=torch.float32) - 8)
        self.assertEqual(logits.argmax(dim=-1)[0, 0].item(), self.labels['CONNECTOR'])

    def test_extra_padding_does_not_change_real_scores(self):
        baseline = self.model(self.features, self.mask)
        padded = torch.cat([self.features, torch.full((1, 4, 4), 99999)], dim=1)
        mask = torch.tensor([[True, True, False, False, False, False]])
        actual = self.model(padded, mask)

        torch.testing.assert_close(actual[:, :2], baseline)
        self.assertEqual(torch.count_nonzero(actual[:, 2:]).item(), 0)

    def test_real_batch_loss_reaches_every_layer_without_weight_updates(self):
        dataset = LabeledDataset(ROOT / 'data/generated-1500/train.jsonl', self.labels)
        batch = next(iter(make_loader(dataset, batch_size=8, shuffle=True)))
        before = {name: parameter.detach().clone() for name, parameter in self.model.named_parameters()}
        logits = self.model(batch['feature_ids'], batch['mask'])
        logits.retain_grad()
        loss = functional.cross_entropy(logits.flatten(0, 1), batch['label_ids'].flatten())
        real_only = functional.cross_entropy(logits[batch['mask']], batch['label_ids'][batch['mask']])
        torch.testing.assert_close(loss, real_only)
        loss.backward()

        self.assertEqual(torch.count_nonzero(logits.grad[~batch['mask']]).item(), 0)

        for name, parameter in self.model.named_parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all().item(), name)
            self.assertGreater(torch.count_nonzero(parameter.grad).item(), 0, name)
            torch.testing.assert_close(parameter, before[name])

        for table in self.model.encoder.embeddings.tables.values():
            self.assertEqual(torch.count_nonzero(table.weight.grad[0]).item(), 0)

    @unittest.skipUnless(torch.backends.mps.is_available(), 'Apple GPU unavailable')
    def test_cpu_and_mps_full_network_loss_and_gradients_match(self):
        gpu = TokenTagger(num_labels=len(self.labels)).to('mps')
        gpu.load_state_dict(self.model.state_dict())
        targets = torch.tensor([[self.labels['MONTH'], self.labels['DAY_OF_MONTH']]])
        cpu_logits = self.model(self.features, self.mask)
        gpu_logits = gpu(self.features.to('mps'), self.mask.to('mps'))
        torch.testing.assert_close(gpu_logits.cpu(), cpu_logits, rtol=1e-4, atol=1e-5)
        cpu_loss = functional.cross_entropy(cpu_logits.flatten(0, 1), targets.flatten())
        gpu_loss = functional.cross_entropy(gpu_logits.flatten(0, 1), targets.flatten().to('mps'))
        torch.testing.assert_close(gpu_loss.cpu(), cpu_loss, rtol=1e-4, atol=1e-5)
        cpu_loss.backward()
        gpu_loss.backward()

        for cpu_parameter, gpu_parameter in zip(self.model.parameters(), gpu.parameters()):
            torch.testing.assert_close(gpu_parameter.grad.cpu(), cpu_parameter.grad,
                                       rtol=1e-4, atol=1e-5)


if __name__ == '__main__':
    unittest.main()
