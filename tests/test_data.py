"""Validação de CSVs artificiais: nenhum arquivo MNIST real é necessário."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from redes_neurais.data import load_mnist_csv, load_mnist_data, normalize_pixels


class MnistDataTests(unittest.TestCase):
    def test_pixel_normalization_preserves_input_and_rejects_invalid_values(self):
        original = np.array([[0, 127.5, 255], [255, 0, 63.75]], dtype=np.float64)
        before = original.copy()
        normalized = normalize_pixels(original)
        self.assertEqual(normalized.dtype, np.float32)
        np.testing.assert_allclose(normalized, [[0, 0.5, 1], [1, 0, 0.25]])
        np.testing.assert_array_equal(original, before)
        for invalid in ([], [[-1]], [[256]], [[np.nan]], [[np.inf]], [["texto"]]):
            with self.subTest(values=invalid), self.assertRaises(ValueError):
                normalize_pixels(invalid)

    def test_csv_without_header_keeps_first_image_and_supports_sample_limit(self):
        rows = np.zeros((3, 785), dtype=int)
        rows[:, 0] = [7, 2, 9]
        rows[0, 1] = 255
        rows[1, 2] = 128
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "artificial.csv"
            np.savetxt(path, rows, delimiter=",", fmt="%d")
            features, labels = load_mnist_csv(path)
            limited_features, limited_labels = load_mnist_csv(path, max_samples=2)
        self.assertEqual(features.shape, (3, 784))
        self.assertEqual(features.dtype, np.float32)
        self.assertEqual(labels.dtype, np.int64)
        np.testing.assert_array_equal(labels, [7, 2, 9])
        self.assertEqual(features[0, 0], 1)
        np.testing.assert_allclose(features[1, 1], 128 / 255)
        np.testing.assert_array_equal(limited_features, features[:2])
        np.testing.assert_array_equal(limited_labels, labels[:2])

    def test_csv_rejects_bad_shapes_labels_pixels_and_limits(self):
        valid_row = [0] * 785
        cases = {"empty": [], "wrong_columns": [[0] * 784]}
        for name, column, value in (
            ("fractional_label", 0, 1.5), ("negative_label", 0, -1),
            ("label_above_nine", 0, 10), ("text_label", 0, "label"),
            ("missing_label", 0, ""), ("missing_pixel", 10, ""),
            ("negative_pixel", 1, -1), ("pixel_above_range", 1, 256),
        ):
            row = valid_row.copy()
            row[column] = value
            cases[name] = [row]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "artificial.csv"
            for name, rows in cases.items():
                with self.subTest(case=name):
                    with path.open("w", newline="", encoding="utf-8") as stream:
                        csv.writer(stream).writerows(rows)
                    with self.assertRaises(ValueError):
                        load_mnist_csv(path)
            with path.open("w", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow(valid_row)
            for limit in (0, -1, 1.5, True):
                with self.subTest(limit=limit), self.assertRaises(ValueError):
                    load_mnist_csv(path, max_samples=limit)

    def test_validation_comes_only_from_training_and_test_csv_is_unchanged(self):
        train_rows = np.empty((30, 785), dtype=int)
        train_rows[:, 0] = np.arange(30) % 3
        train_rows[:, 1:] = np.arange(30)[:, None]
        test_rows = np.empty((6, 785), dtype=int)
        test_rows[:, 0] = np.arange(6) % 3
        test_rows[:, 1:] = (200 + np.arange(6))[:, None]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            np.savetxt(root / "mnist_train_small.csv", train_rows, delimiter=",", fmt="%d")
            np.savetxt(root / "mnist_test.csv", test_rows, delimiter=",", fmt="%d")
            splits = load_mnist_data(root, validation_size=0.2, random_state=17)
        self.assertEqual((len(splits.y_train), len(splits.y_val), len(splits.y_test)), (24, 6, 6))
        train_ids = set(np.rint(splits.X_train[:, 0] * 255).astype(int))
        val_ids = set(np.rint(splits.X_val[:, 0] * 255).astype(int))
        self.assertTrue(train_ids.isdisjoint(val_ids))
        self.assertEqual(train_ids | val_ids, set(range(30)))
        np.testing.assert_array_equal(np.bincount(splits.y_train), [8, 8, 8])
        np.testing.assert_array_equal(np.bincount(splits.y_val), [2, 2, 2])
        np.testing.assert_array_equal(splits.y_test, test_rows[:, 0])
        np.testing.assert_allclose(splits.X_test, test_rows[:, 1:] / 255, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
