"""Texto em português, partições estratificadas e TF-IDF sem vazamento."""

import re
import unicodedata
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from .data import DataSplits

NEGATIONS = frozenset({"não", "nem", "nunca", "sem"})
SENTIMENT_LABELS = {"neg": 0, "pos": 1}


class PortuguesePreprocessor:
    """Limpeza determinística, com stopwords e stemmer opcionais.

    Sem argumentos, faz apenas a limpeza básica. from_nltk carrega os
    recursos preparados localmente, sem iniciar downloads.
    """

    def __init__(
        self, stop_words: Collection[str] | None = None, stemmer: Any = None
    ) -> None:
        self.stop_words = frozenset(word.lower() for word in (stop_words or ())) - NEGATIONS
        self.stemmer = stemmer

    @classmethod
    def from_nltk(cls, data_dir: str | Path) -> "PortuguesePreprocessor":
        import nltk
        from nltk.corpus import stopwords
        from nltk.stem import RSLPStemmer

        root = str(Path(data_dir).resolve())
        try:
            nltk.data.find("corpora/stopwords", paths=[root])
            nltk.data.find("stemmers/rslp", paths=[root])
        except LookupError:
            raise LookupError(
                "Recursos NLTK ausentes. Execute na raiz: "
                "python scripts/prepare_nltk.py"
            ) from None
        if root not in nltk.data.path:
            nltk.data.path.insert(0, root)
        return cls(stopwords.words("portuguese"), RSLPStemmer())

    def preprocess(self, text: str) -> str:
        if not isinstance(text, str):
            raise TypeError("O texto deve ser uma string.")
        text = unicodedata.normalize("NFKC", text).lower()
        text = re.sub(r"@\w+", " ", text)
        text = re.sub(r"[\W_]+", " ", text, flags=re.UNICODE)
        words = []
        for word in text.split():
            if word in self.stop_words:
                continue
            if self.stemmer is not None and word not in NEGATIONS:
                word = self.stemmer.stem(word)
            words.append(word)
        return " ".join(words)

    def __call__(self, text: str) -> str:
        return self.preprocess(text)


def _clean_reviews(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"text_pt", "sentiment"}
    if not required.issubset(frame.columns):
        raise ValueError("O CSV deve conter as colunas text_pt e sentiment.")
    original_count = len(frame)
    clean = frame.loc[:, ["text_pt", "sentiment"]].copy()
    clean = clean.dropna(subset=["text_pt", "sentiment"])
    clean["text_pt"] = clean["text_pt"].astype(str).str.strip()
    clean["sentiment"] = clean["sentiment"].astype(str).str.strip().str.lower()
    clean = clean.loc[clean["text_pt"].ne("")].copy()
    if clean.empty:
        raise ValueError("Não há avaliações válidas no conjunto de dados.")
    if not clean["sentiment"].isin(SENTIMENT_LABELS).all():
        raise ValueError("Os rótulos de sentimento devem ser 'neg' ou 'pos'.")
    # Evita que a mesma avaliação, com variações de caixa/espaçamento,
    # seja distribuída entre treino e teste.
    clean["_key"] = clean["text_pt"].map(
        lambda value: " ".join(unicodedata.normalize("NFKC", value).casefold().split())
    )
    if (clean.groupby("_key")["sentiment"].nunique() > 1).any():
        raise ValueError("Há avaliações duplicadas com rótulos conflitantes.")
    before_dedup = len(clean)
    clean = clean.drop_duplicates("_key").drop(columns="_key").reset_index(drop=True)
    clean.attrs["duplicates_removed"] = before_dedup - len(clean)
    clean.attrs["invalid_rows_removed"] = original_count - before_dedup
    return clean


def load_reviews_csv(path: str | Path) -> pd.DataFrame:
    """Lê as avaliações; remove linhas vazias e duplicatas equivalentes."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {path}. Consulte data/README.md."
        )
    try:
        frame = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        raise ValueError("O CSV de avaliações está vazio.") from None
    return _clean_reviews(frame)


@dataclass(frozen=True)
class TextData:
    """Partições vetorizadas e os objetos usados também na inferência."""

    splits: DataSplits
    vectorizer: TfidfVectorizer
    preprocessor: PortuguesePreprocessor
    train_texts: np.ndarray
    val_texts: np.ndarray
    test_texts: np.ndarray


def prepare_text_data(
    frame: pd.DataFrame,
    preprocessor: PortuguesePreprocessor,
    *,
    max_features: int = 5000,
    test_size: float = 0.2,
    validation_size: float = 0.2,
    random_state: int = 42,
) -> TextData:
    """Separa os textos antes de aprender vocabulário e IDF.

    As duas frações são relativas ao conjunto completo: os padrões geram
    aproximadamente 60% treino, 20% validação e 20% teste.
    """
    if not (0 < test_size < 1 and 0 < validation_size < 1 and test_size + validation_size < 1):
        raise ValueError("As frações de teste e validação devem somar menos de 1.")
    if type(max_features) is not int or max_features <= 0:
        raise ValueError("max_features deve ser um inteiro positivo.")
    clean = _clean_reviews(frame)
    texts = clean["text_pt"].to_numpy()
    labels = clean["sentiment"].map(SENTIMENT_LABELS).to_numpy(dtype=np.int64)
    if np.unique(labels).size != 2:
        raise ValueError("O conjunto deve conter avaliações positivas e negativas.")
    train_val_texts, test_texts, train_val_labels, y_test = train_test_split(
        texts, labels, test_size=test_size, stratify=labels, random_state=random_state
    )
    train_texts, val_texts, y_train, y_val = train_test_split(
        train_val_texts,
        train_val_labels,
        test_size=validation_size / (1 - test_size),
        stratify=train_val_labels,
        random_state=random_state,
    )
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        dtype=np.float32,
        preprocessor=preprocessor,
        lowercase=False,
        token_pattern=r"(?u)\b\w+\b",
        ngram_range=(1, 2),
    )
    X_train = vectorizer.fit_transform(train_texts).tocsr()
    X_val = vectorizer.transform(val_texts).tocsr()
    X_test = vectorizer.transform(test_texts).tocsr()
    splits = DataSplits(X_train, X_val, X_test, y_train, y_val, y_test)
    return TextData(splits, vectorizer, preprocessor, train_texts, val_texts, test_texts)
