"""Embedding checks only: no fitting, context layer, or label predictions."""

import unittest

import torch

from encoder import FEATURE_NAMES, encode_tokens
from model import TokenEmbeddings


class EmbeddingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = TokenEmbeddings()
        self.features = torch.tensor([encode_tokens(['March', '15th'])], dtype=torch.long)
        self.mask = torch.ones(1, 2, dtype=torch.bool)

    def test_dimensions_and_parameter_count(self):
        self.assertEqual(tuple(self.model(self.features, self.mask).shape), (1, 2, 24))
        self.assertEqual(self.model.parameter_count, 25656)
        small = TokenEmbeddings(8)
        self.assertEqual(tuple(small(self.features, self.mask).shape), (1, 2, 8))

    def test_extra_padding_cannot_change_real_token_vectors(self):
        expected = self.model(self.features, self.mask)
        padded = torch.cat([self.features, torch.full((1, 3, 4), 99999)], dim=1)
        mask = torch.tensor([[True, True, False, False, False]])
        actual = self.model(padded, mask)

        torch.testing.assert_close(actual[:, :2], expected)
        self.assertEqual(torch.count_nonzero(actual[:, 2:]).item(), 0)

    def test_gradients_reach_used_rows_but_not_padding(self):
        before = {name: table.weight.detach().clone() for name, table in self.model.tables.items()}
        features = torch.cat([self.features, torch.zeros((1, 1, 4), dtype=torch.long)], dim=1)
        mask = torch.tensor([[True, True, False]])
        output = self.model(features, mask)

        # Artificial scalar to exercise backpropagation, not a training loss.
        output.sum().backward()

        for column, name in enumerate(FEATURE_NAMES):
            table = self.model.tables[name]
            used_ids = self.features[..., column].unique()
            self.assertGreater(torch.count_nonzero(table.weight.grad[used_ids]).item(), 0)
            self.assertEqual(torch.count_nonzero(table.weight.grad[0]).item(), 0)
            self.assertEqual(torch.count_nonzero(table.weight[0]).item(), 0)
            torch.testing.assert_close(table.weight, before[name])

    def test_all_padding_produces_zero_vectors_and_zero_gradients(self):
        features = torch.zeros((2, 3, 4), dtype=torch.long)
        mask = torch.zeros((2, 3), dtype=torch.bool)
        output = self.model(features, mask)
        output.sum().backward()

        self.assertEqual(torch.count_nonzero(output).item(), 0)

        for table in self.model.tables.values():
            self.assertEqual(torch.count_nonzero(table.weight.grad).item(), 0)

    def test_checks_input_contract(self):
        for dim in (0, -1, True, 1.5):
            with self.subTest(dim=dim), self.assertRaises(ValueError):
                TokenEmbeddings(dim)

        with self.assertRaises(ValueError):
            self.model(self.features.float(), self.mask)

        with self.assertRaises(ValueError):
            self.model(self.features, self.mask.long())

        with self.assertRaises(ValueError):
            self.model(self.features[..., :3], self.mask)

    @unittest.skipUnless(torch.backends.mps.is_available(), 'Apple GPU unavailable')
    def test_apple_gpu_forward_and_gradients_match_cpu(self):
        gpu_model = TokenEmbeddings().to('mps')
        gpu_model.load_state_dict(self.model.state_dict())
        cpu = self.model(self.features, self.mask)
        gpu = gpu_model(self.features.to('mps'), self.mask.to('mps'))
        torch.testing.assert_close(gpu.cpu(), cpu, rtol=1e-5, atol=1e-6)

        cpu.sum().backward()
        gpu.sum().backward()

        for name in FEATURE_NAMES:
            torch.testing.assert_close(gpu_model.tables[name].weight.grad.cpu(),
                                       self.model.tables[name].weight.grad,
                                       rtol=1e-5, atol=1e-6)


if __name__ == '__main__':
    unittest.main()
