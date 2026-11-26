"""Check local context, padding isolation, and gradients without fitting."""

import unittest
from pathlib import Path

import torch

from dataset import LabeledDataset, load_labels, make_loader
from model import LocalContext, TokenEncoder


ROOT = Path(__file__).resolve().parents[1]


class ContextTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_neighbor_changes_center_but_distant_token_does_not(self):
        layer = LocalContext(embedding_dim=1, context_dim=1, window_size=5)

        # Controlled test weights make the five-token window easy to inspect.
        with torch.no_grad():
            layer.convolution.weight.fill_(1)
            layer.convolution.bias.zero_()

        vectors = torch.zeros(1, 7, 1)
        mask = torch.ones(1, 7, dtype=torch.bool)
        baseline = layer(vectors, mask)
        vectors[0, 2, 0] = 2  # Neighbor of center position 3.
        changed = layer(vectors, mask)

        self.assertEqual(baseline[0, 3, 0].item(), 0)
        self.assertEqual(changed[0, 3, 0].item(), 2)
        self.assertEqual(changed[0, 6, 0].item(), 0)

        vectors[0, 0, 0] = 10  # Outside position 3's radius of two.
        self.assertEqual(layer(vectors, mask)[0, 3, 0].item(), 2)

    def test_matches_explicit_weighted_sum_and_activation(self):
        layer = LocalContext(embedding_dim=2, context_dim=3, window_size=3)
        vectors = torch.randn(1, 4, 2)
        actual = layer(vectors, torch.ones(1, 4, dtype=torch.bool))
        expected = torch.zeros(1, 4, 3)

        for position in range(4):
            for output_channel in range(3):
                value = layer.convolution.bias[output_channel].detach().clone()

                for offset in range(3):
                    source = position + offset - 1

                    if 0 <= source < 4:
                        value += (vectors[0, source] *
                                  layer.convolution.weight[output_channel, :, offset].detach()).sum()

                expected[0, position, output_channel] = value.clamp_min(0)

        torch.testing.assert_close(actual, expected)

    def test_padding_and_other_sentences_cannot_change_real_outputs(self):
        layer = LocalContext(embedding_dim=2, context_dim=3)
        vectors = torch.randn(1, 3, 2)
        expected = layer(vectors, torch.ones(1, 3, dtype=torch.bool))
        padded = torch.cat([vectors, torch.full((1, 4, 2), 1000.0)], dim=1)
        batch = torch.cat([padded, torch.randn(1, 7, 2)], dim=0)
        mask = torch.tensor([[True, True, True, False, False, False, False], [True] * 7])
        actual = layer(batch, mask)

        torch.testing.assert_close(actual[0, :3], expected[0])
        self.assertEqual(torch.count_nonzero(actual[0, 3:]).item(), 0)

        batch.requires_grad_()
        layer(batch, mask)[0].sum().backward()
        self.assertEqual(torch.count_nonzero(batch.grad[0, 3:]).item(), 0)
        self.assertEqual(torch.count_nonzero(batch.grad[1]).item(), 0)

    def test_all_padding_stays_zero_even_with_bias(self):
        layer = LocalContext(embedding_dim=2, context_dim=3)

        with torch.no_grad():
            layer.convolution.bias.fill_(5)

        output = layer(torch.ones(1, 4, 2), torch.zeros(1, 4, dtype=torch.bool))
        output.sum().backward()
        self.assertEqual(torch.count_nonzero(output).item(), 0)

        for parameter in layer.parameters():
            self.assertEqual(torch.count_nonzero(parameter.grad).item(), 0)

    def test_real_batch_shape_parameters_and_gradient_flow(self):
        labels = load_labels(ROOT / 'data/labels.json')
        dataset = LabeledDataset(ROOT / 'data/generated-1500/train.jsonl', labels)
        batch = next(iter(make_loader(dataset, batch_size=4, shuffle=True)))
        model = TokenEncoder()
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        output = model(batch['feature_ids'], batch['mask'])

        self.assertEqual(list(output.shape), [*batch['mask'].shape, 24])
        self.assertEqual(model.context.parameter_count, 2904)
        self.assertEqual(model.parameter_count, 28560)
        self.assertEqual(torch.count_nonzero(output[~batch['mask']]).item(), 0)
        output.square().sum().backward()

        for name, parameter in model.named_parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all().item(), name)
            self.assertGreater(torch.count_nonzero(parameter.grad).item(), 0, name)
            torch.testing.assert_close(parameter, before[name])

    def test_configurable_width_and_input_checks(self):
        layer = LocalContext(8, 12, 3)
        self.assertEqual(tuple(layer(torch.randn(2, 6, 8), torch.ones(2, 6, dtype=torch.bool)).shape),
                         (2, 6, 12))

        for options in ({'window_size': 2}, {'window_size': 0}, {'context_dim': -1},
                        {'embedding_dim': True}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                LocalContext(**options)

        with self.assertRaises(ValueError):
            layer(torch.randn(1, 4, 9), torch.ones(1, 4, dtype=torch.bool))

        with self.assertRaises(ValueError):
            layer(torch.randn(1, 4, 8), torch.ones(1, 4))

    @unittest.skipUnless(torch.backends.mps.is_available(), 'Apple GPU unavailable')
    def test_mps_matches_cpu_forward_and_backward(self):
        cpu_model = LocalContext(4, 6)
        gpu_model = LocalContext(4, 6).to('mps')
        gpu_model.load_state_dict(cpu_model.state_dict())
        cpu_input = torch.randn(2, 7, 4, requires_grad=True)
        gpu_input = cpu_input.detach().to('mps').requires_grad_()
        mask = torch.tensor([[True] * 7, [True] * 3 + [False] * 4])
        cpu_output = cpu_model(cpu_input, mask)
        gpu_output = gpu_model(gpu_input, mask.to('mps'))
        torch.testing.assert_close(gpu_output.cpu(), cpu_output, rtol=1e-4, atol=1e-5)
        cpu_output.square().sum().backward()
        gpu_output.square().sum().backward()
        torch.testing.assert_close(gpu_input.grad.cpu(), cpu_input.grad, rtol=1e-4, atol=1e-5)

        for cpu, gpu in zip(cpu_model.parameters(), gpu_model.parameters()):
            torch.testing.assert_close(gpu.grad.cpu(), cpu.grad, rtol=1e-4, atol=1e-5)


if __name__ == '__main__':
    unittest.main()
