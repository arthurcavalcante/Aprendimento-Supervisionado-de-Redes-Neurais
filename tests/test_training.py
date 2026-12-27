"""Treinos pequenos em CPU, com dados artificiais e sementes fixas."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse
import torch
from torch import nn
from torch.nn import functional as F

from redes_neurais.models import build_mlp
from redes_neurais.training import evaluate_model, predict, predict_proba, set_seed, train_model


class NeuralNetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        set_seed(31)
        rng = np.random.default_rng(31)
        self.X = np.concatenate((
            rng.normal((-1.5, -0.8), 0.12, size=(16, 2)),
            rng.normal((1.5, 0.8), 0.12, size=(16, 2)),
        )).astype(np.float32)
        self.y = np.repeat([0, 1], 16).astype(np.int64)

    def test_forward_accepts_image_batches_and_returns_logits(self):
        for activation in ("ReLU", "LeakyReLU", "leaky_relu", "GELU", "SiLU", "Sigmoid", "Tanh"):
            with self.subTest(activation=activation):
                model = build_mlp(4, 3, hidden_size=5, activation=activation)
                with torch.no_grad():
                    for parameter in model.parameters():
                        parameter.zero_()
                    output = model(torch.ones((2, 2, 2)))
                self.assertEqual(tuple(output.shape), (2, 3))
                # Uma saída com softmax produziria 1/3, em vez de logits zero.
                torch.testing.assert_close(output, torch.zeros((2, 3)))

    def test_invalid_model_settings_are_rejected(self):
        for options in (
            {"input_size": 0}, {"num_classes": 1}, {"hidden_size": 0},
            {"activation": "unknown"}, {"dropout": -0.1},
            {"dropout": 1.0}, {"dropout": float("nan")},
        ):
            arguments = {"input_size": 2, "num_classes": 2} | options
            with self.subTest(options=options), self.assertRaises(ValueError):
                build_mlp(**arguments)

    def test_training_reduces_loss_and_learns_separable_data(self):
        model = build_mlp(2, 2, hidden_size=8, activation="tanh")
        before = evaluate_model(model, self.X, self.y, device="cpu")
        parameters = [parameter.detach().clone() for parameter in model.parameters()]
        history = train_model(
            model, self.X, self.y, epochs=12, batch_size=8,
            learning_rate=0.03, optimizer_name="AdamW", device="cpu", seed=31,
        )
        after = evaluate_model(model, self.X, self.y, device="cpu")
        self.assertLess(after["loss"], before["loss"] * 0.35)
        self.assertGreaterEqual(after["accuracy"], 0.95)
        self.assertTrue(any(not torch.equal(old, new) for old, new in zip(parameters, model.parameters())))
        self.assertEqual(len(history), 12)
        for record in history:
            self.assertTrue(np.isfinite(record["train_loss"]))
            self.assertGreaterEqual(record["train_accuracy"], 0)
            self.assertLessEqual(record["train_accuracy"], 1)
            self.assertIsNone(record["val_loss"])
            self.assertIsNone(record["val_accuracy"])

    def test_each_supported_optimizer_updates_weights(self):
        indices = [0, 1, 2, 3, 16, 17, 18, 19]
        for optimizer in ("SGD", "RMSprop", "ASGD", "Adam", "Adamax", "Adadelta", "AdamW"):
            with self.subTest(optimizer=optimizer):
                model = build_mlp(2, 2, hidden_size=4, activation="tanh")
                before = [parameter.detach().clone() for parameter in model.parameters()]
                train_model(
                    model, self.X[indices], self.y[indices], epochs=1, batch_size=8,
                    learning_rate=0.1, optimizer_name=optimizer, device="cpu", seed=31,
                )
                self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before, model.parameters())))

    def test_evaluation_uses_given_data_and_weights_the_last_short_batch(self):
        model = nn.Linear(3, 2)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[1.0, -1.0, 0.5], [-0.5, 0.75, -0.25]]))
            model.bias.copy_(torch.tensor([0.1, -0.2]))
        features = np.array([[2, 0, 0], [-2, 0, 0], [0, 3, 0], [0, -3, 1], [0, 0, 5]], dtype=np.float32)
        labels = np.array([0, 1, 1, 0, 1], dtype=np.int64)
        with torch.no_grad():
            logits = model(torch.from_numpy(features))
            expected_loss = F.cross_entropy(logits, torch.from_numpy(labels)).item()
            expected_accuracy = float((logits.argmax(1).numpy() == labels).mean())
        actual = evaluate_model(model, features, labels, batch_size=2, device="cpu")
        np.testing.assert_allclose(actual["loss"], expected_loss, rtol=1e-6)
        self.assertEqual(actual["accuracy"], expected_accuracy)

    def test_predict_shapes_probabilities_and_mode_are_preserved(self):
        model = build_mlp(2, 2, hidden_size=6, dropout=0.7)
        observed = []
        handle = model.register_forward_pre_hook(
            lambda module, args: observed.append((module.training, torch.is_grad_enabled()))
        )
        try:
            for was_training in (True, False):
                with self.subTest(was_training=was_training):
                    model.train(was_training)
                    observed.clear()
                    probabilities = predict_proba(model, self.X[:5], batch_size=2, device="cpu")
                    repeated = predict_proba(model, self.X[:5], batch_size=2, device="cpu")
                    single = predict_proba(model, self.X[0], device="cpu")
                    labels = predict(model, self.X[:5], device="cpu")
                    single_label = predict(model, self.X[0], device="cpu")
                    self.assertEqual(probabilities.shape, (5, 2))
                    self.assertEqual(single.shape, (1, 2))
                    self.assertEqual(single_label.shape, (1,))
                    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
                    self.assertTrue(np.all((probabilities >= 0) & (probabilities <= 1)))
                    np.testing.assert_allclose(probabilities, repeated)
                    np.testing.assert_allclose(single[0], probabilities[0], atol=1e-6)
                    np.testing.assert_array_equal(labels, probabilities.argmax(axis=1))
                    self.assertEqual(model.training, was_training)
                    self.assertTrue(observed and all(mode == (False, False) for mode in observed))

                    observed.clear()
                    evaluate_model(model, self.X[:5], self.y[:5], batch_size=2, device="cpu")
                    self.assertEqual(model.training, was_training)
                    self.assertTrue(observed and all(mode == (False, False) for mode in observed))
                    with self.assertRaises(ValueError):
                        evaluate_model(model, self.X[:2], np.array([0, 2]), device="cpu")
                    self.assertEqual(model.training, was_training)

                    observed.clear()
                    train_model(model, self.X[:4], self.y[:4], epochs=1, batch_size=2, device="cpu")
                    self.assertEqual(model.training, was_training)
                    self.assertTrue(observed and all(mode == (True, True) for mode in observed))
        finally:
            handle.remove()

    def test_sparse_features_are_densified_only_after_batch_slicing(self):
        dense = np.column_stack((self.X[:13], np.zeros((13, 5), dtype=np.float32)))
        features = sparse.csr_matrix(dense)
        model = build_mlp(7, 2, hidden_size=5)
        original_toarray = sparse.csr_matrix.toarray
        batch_shapes = []

        def checked_toarray(matrix, *args, **kwargs):
            batch_shapes.append(matrix.shape)
            self.assertLessEqual(matrix.shape[0], 4, "A matriz completa não deve ser densificada.")
            return original_toarray(matrix, *args, **kwargs)

        with patch.object(sparse.csr_matrix, "toarray", checked_toarray):
            train_model(
                model, features, self.y[:13], X_val=features[:5], y_val=self.y[:5],
                epochs=2, batch_size=4, device="cpu", seed=31,
            )
            metrics = evaluate_model(model, features, self.y[:13], batch_size=4, device="cpu")
            probabilities = predict_proba(model, features, batch_size=4, device="cpu")
        self.assertTrue(batch_shapes)
        self.assertIn((1, 7), batch_shapes)
        self.assertTrue(np.isfinite(metrics["loss"]))
        expected = predict_proba(model, dense, batch_size=4, device="cpu")
        np.testing.assert_allclose(probabilities, expected, atol=1e-6)

    def test_validation_metrics_are_computed_from_supplied_validation_data(self):
        model = build_mlp(2, 2, hidden_size=5, activation="tanh")
        validation_features = self.X[:7].copy()
        validation_labels = np.ones(7, dtype=np.int64)
        history = train_model(
            model, self.X, self.y, X_val=validation_features, y_val=validation_labels,
            epochs=2, batch_size=5, learning_rate=0.02, device="cpu", seed=31,
        )
        with torch.no_grad():
            logits = model(torch.from_numpy(validation_features))
            expected_loss = F.cross_entropy(logits, torch.from_numpy(validation_labels)).item()
            expected_accuracy = float((logits.argmax(1).numpy() == validation_labels).mean())
        np.testing.assert_allclose(history[-1]["val_loss"], expected_loss, rtol=1e-6)
        self.assertEqual(history[-1]["val_accuracy"], expected_accuracy)

    def test_invalid_training_options_and_labels_are_rejected(self):
        model = build_mlp(2, 2, hidden_size=4)
        for options in (
            {"learning_rate": 0}, {"learning_rate": -0.1},
            {"learning_rate": float("nan")}, {"learning_rate": float("inf")},
            {"learning_rate": True}, {"optimizer_name": "unknown"},
            {"epochs": 0}, {"batch_size": 0}, {"patience": 1},
            {"X_val": self.X[:4]}, {"y_val": self.y[:4]},
        ):
            with self.subTest(options=list(options)), self.assertRaises(ValueError):
                train_model(model, self.X, self.y, device="cpu", **options)
        for labels in (
            np.array([0.5, 1.5]), np.array([-1, 1]), np.array([0, 2]),
            np.array([[1, 0], [0, 1]]), np.array([0]),
        ):
            with self.subTest(labels=labels.tolist()), self.assertRaises(ValueError):
                evaluate_model(model, self.X[:2], labels, device="cpu")

    def test_early_stopping_restores_weights_with_lowest_validation_loss(self):
        model = nn.Linear(1, 2, bias=False)
        with torch.no_grad():
            model.weight.zero_()
        features = np.array([[-1.0], [1.0]] * 6, dtype=np.float32)
        labels = np.array([0, 1] * 6, dtype=np.int64)
        # A validação usa classes opostas: melhorar o treino piora a validação.
        history = train_model(
            model, features, labels, X_val=features, y_val=1 - labels,
            epochs=8, batch_size=12, optimizer_name="SGD", learning_rate=0.3,
            patience=1, device="cpu", seed=31,
        )
        self.assertLess(len(history), 8)
        self.assertGreater(history[-1]["val_loss"], history[0]["val_loss"])
        restored = evaluate_model(model, features, 1 - labels, device="cpu")
        best_loss = min(record["val_loss"] for record in history)
        np.testing.assert_allclose(restored["loss"], best_loss, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
