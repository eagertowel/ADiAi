"""Локальные unit-тесты без скачивания MNIST/CIFAR-10."""

import unittest

import torch
from torch import nn
from torch.utils.data import TensorDataset

from homework_depth_experiments import DEPTHS
from homework_width_experiments import WIDTHS
from homework_regularization_experiments import rate_schedule
from utils.experiment_utils import (
    DataBundle, evaluate, fit_model, overfitting_epoch
)
from utils.model_utils import (
    build_model, count_parameters, layer_weight_stats, set_dropout_rates
)


class ModelTests(unittest.TestCase):

    def test_depths_are_linear_counts(self):
        for depth, hidden in DEPTHS.items():
            model = build_model(28 * 28, 10, hidden)
            n_linear = sum(isinstance(m, nn.Linear) for m in model.modules())
            self.assertEqual(n_linear, depth)
            self.assertEqual(tuple(model(torch.randn(4, 1, 28, 28)).shape), (4, 10))

    def test_widths_have_three_hidden_layers(self):
        self.assertEqual(len(WIDTHS), 4)
        for hidden in WIDTHS.values():
            self.assertEqual(len(hidden), 3)

    def test_dropout_and_batchnorm(self):
        model = build_model(16, 10, [16, 8], dropout=0.1, batch_norm=True)
        self.assertEqual(sum(isinstance(m, nn.Dropout) for m in model.modules()), 2)
        self.assertEqual(sum(isinstance(m, nn.BatchNorm1d) for m in model.modules()), 2)
        actual = set_dropout_rates(model, 0.4, True)
        self.assertAlmostEqual(actual[0], 0.4)
        self.assertAlmostEqual(actual[1], 0.3)
        self.assertGreater(count_parameters(model), 0)
        self.assertEqual(len(layer_weight_stats(model)), 3)

    def test_schedule(self):
        self.assertAlmostEqual(rate_schedule(0, 5), 0.1)
        self.assertAlmostEqual(rate_schedule(4, 5), 0.5)

    def test_overfitting_detection(self):
        history = {
            "train_loss": [0.5, 0.4, 0.3],
            "val_loss": [0.5, 0.6, 0.7],
            "train_acc": [0.8, 0.85, 0.9],
            "val_acc": [0.8, 0.8, 0.82]
        }
        self.assertEqual(overfitting_epoch(history), 3)
        self.assertIsNone(overfitting_epoch({
            **history, "val_loss": [0.5, 0.4, 0.3]
        }))

    def test_training_smoke_cpu(self):
        torch.manual_seed(42)
        X = torch.randn(60, 1, 4, 4)
        y = torch.randint(0, 3, (60,))
        bundle = DataBundle(
            name="synthetic", train_dataset=TensorDataset(X[:32], y[:32]),
            val_dataset=TensorDataset(X[32:46], y[32:46]),
            test_dataset=TensorDataset(X[46:], y[46:]),
            input_size=16, num_classes=3, batch_size=8, seed=42
        )
        model = build_model(16, 3, [8, 6], dropout=0.1, batch_norm=True)
        run = fit_model(
            model, bundle, epochs=2, lr=0.001, device=torch.device("cpu"),
            dropout_schedule=rate_schedule, layerwise_dropout=True
        )
        self.assertEqual(len(run["history"]["train_acc"]), 2)
        self.assertEqual(len(run["history"]["val_acc"]), 2)
        self.assertEqual(len(run["history"]["test_acc"]), 2)
        self.assertEqual(len(run["history"]["gradient_norms"]), 3)
        self.assertGreaterEqual(run["val"]["acc"], 0)
        self.assertLessEqual(run["test"]["acc"], 1)
        self.assertAlmostEqual(run["history"]["dropout_p"][-1][0], 0.5)
        self.assertIn("acc", evaluate(model, bundle.test_loader(), torch.device("cpu")))


if __name__ == "__main__":
    unittest.main()
