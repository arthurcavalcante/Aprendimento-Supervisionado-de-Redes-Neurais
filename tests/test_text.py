"""Pré-processamento e TF-IDF sobre avaliações inteiramente artificiais."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from scipy import sparse

from redes_neurais.text import PortuguesePreprocessor, load_reviews_csv, prepare_text_data


def artificial_reviews():
    rows = []
    for index in range(50):
        marker = "termo" + chr(ord("a") + index // 26) + chr(ord("a") + index % 26)
        positive = index % 2 == 0
        text = ("gostei do filme " if positive else "não gostei do filme ") + marker
        rows.append((text, "pos" if positive else "neg"))
    return pd.DataFrame(rows, columns=["text_pt", "sentiment"])


class PortugueseTextTests(unittest.TestCase):
    def test_negations_survive_stopwords_and_stemming(self):
        stemmer = Mock()
        stemmer.stem.side_effect = lambda word: "raiz" + word
        preprocessor = PortuguesePreprocessor(
            stop_words={"e", "o", "NÃO", "nem", "nunca", "sem"}, stemmer=stemmer,
        )
        text = "NA\u0303O gostei @conta, nem nunca SEM graça; e o filme!"
        cleaned = preprocessor.preprocess(text)
        tokens = cleaned.split()
        self.assertTrue({"não", "nem", "nunca", "sem"}.issubset(tokens))
        self.assertTrue({"e", "o", "conta"}.isdisjoint(tokens))
        stemmed_words = {call.args[0] for call in stemmer.stem.call_args_list}
        self.assertTrue({"não", "nem", "nunca", "sem"}.isdisjoint(stemmed_words))
        self.assertIn("gostei", stemmed_words)
        self.assertEqual(preprocessor(text), cleaned)
        with self.assertRaises(TypeError):
            preprocessor.preprocess(None)

    def test_missing_local_nltk_resources_raise_without_starting_downloads(self):
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch("nltk.download", side_effect=AssertionError("Download proibido neste teste.")) as download,
                patch("socket.socket.connect", side_effect=AssertionError("Rede bloqueada.")) as connect,
                patch("socket.getaddrinfo", side_effect=AssertionError("DNS bloqueado.")) as resolve,
            ):
                with self.assertRaises(LookupError):
                    PortuguesePreprocessor.from_nltk(directory)
                download.assert_not_called()
                connect.assert_not_called()
                resolve.assert_not_called()

    def test_reviews_loader_removes_empty_rows_and_canonical_duplicates(self):
        frame = pd.DataFrame({
            "text_pt": ["Ótimo filme", "  ÓTIMO   filme  ", "", None, "Não gostei"],
            "sentiment": ["pos", " POS ", "neg", "pos", "neg"],
            "extra": [1, 2, 3, 4, 5],
        })
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reviews.csv"
            frame.to_csv(path, index=False)
            cleaned = load_reviews_csv(path)
        self.assertEqual(list(cleaned.columns), ["text_pt", "sentiment"])
        self.assertEqual(cleaned["text_pt"].tolist(), ["Ótimo filme", "Não gostei"])
        self.assertEqual(cleaned["sentiment"].tolist(), ["pos", "neg"])
        self.assertEqual(cleaned.attrs["duplicates_removed"], 1)
        self.assertEqual(cleaned.attrs["invalid_rows_removed"], 2)

    def test_reviews_loader_rejects_conflicting_duplicates_and_invalid_labels(self):
        frames = (
            pd.DataFrame({"text_pt": ["Mesmo texto", " mesmo   TEXTO "], "sentiment": ["pos", "neg"]}),
            pd.DataFrame({"text_pt": ["Avaliação"], "sentiment": ["neutral"]}),
            pd.DataFrame({"text_pt": ["Avaliação"], "sentiment": [1]}),
            pd.DataFrame({"text_pt": ["Avaliação"]}),
            pd.DataFrame({"text_pt": ["   "], "sentiment": ["pos"]}),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reviews.csv"
            for index, frame in enumerate(frames):
                with self.subTest(case=index):
                    frame.to_csv(path, index=False)
                    with self.assertRaises(ValueError):
                        load_reviews_csv(path)

    def test_tfidf_is_fitted_only_on_training_texts_and_splits_are_stratified(self):
        frame = artificial_reviews()
        prepared = prepare_text_data(
            frame, PortuguesePreprocessor(), max_features=1000, random_state=19,
        )
        splits = prepared.splits
        self.assertEqual((len(prepared.train_texts), len(prepared.val_texts), len(prepared.test_texts)), (30, 10, 10))
        groups = [set(prepared.train_texts), set(prepared.val_texts), set(prepared.test_texts)]
        for index, group in enumerate(groups):
            for other in groups[index + 1 :]:
                self.assertTrue(group.isdisjoint(other))
        self.assertEqual(set.union(*groups), set(frame["text_pt"]))
        vocabulary = prepared.vectorizer.vocabulary_
        for text in prepared.train_texts:
            self.assertIn(text.split()[-1], vocabulary)
        for text in (*prepared.val_texts, *prepared.test_texts):
            self.assertNotIn(text.split()[-1], vocabulary)
        self.assertIn("não", vocabulary)
        for features, labels, expected_per_class in (
            (splits.X_train, splits.y_train, 15),
            (splits.X_val, splits.y_val, 5),
            (splits.X_test, splits.y_test, 5),
        ):
            self.assertTrue(sparse.isspmatrix_csr(features))
            self.assertEqual(features.dtype, np.float32)
            self.assertEqual(features.shape, (len(labels), len(vocabulary)))
            np.testing.assert_array_equal(np.bincount(labels), [expected_per_class] * 2)
        repeated = prepare_text_data(frame, PortuguesePreprocessor(), max_features=1000, random_state=19)
        np.testing.assert_array_equal(repeated.train_texts, prepared.train_texts)

    def test_invalid_partitions_or_single_sentiment_are_rejected(self):
        frame = artificial_reviews()
        for options in (
            {"test_size": 0}, {"validation_size": 0},
            {"test_size": 0.8, "validation_size": 0.3},
            {"max_features": 0}, {"max_features": True},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                prepare_text_data(frame, PortuguesePreprocessor(), **options)
        with self.assertRaises(ValueError):
            prepare_text_data(frame.loc[frame["sentiment"].eq("pos")], PortuguesePreprocessor())


if __name__ == "__main__":
    unittest.main()
