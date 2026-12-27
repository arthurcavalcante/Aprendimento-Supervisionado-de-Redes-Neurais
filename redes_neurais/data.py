"""Leitura dos CSVs MNIST e separação de treino, validação e teste."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

MNIST_INPUT_SIZE = 28 * 28
MNIST_NUM_CLASSES = 10


@dataclass(frozen=True)
class DataSplits:
    """Matrizes densas ou esparsas e rótulos de cada partição."""

    X_train: Any
    X_val: Any
    X_test: Any
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray


def normalize_pixels(X: np.ndarray) -> np.ndarray:
    """Converte intensidades entre 0 e 255 para float32 entre 0 e 1."""
    try:
        values = np.asarray(X, dtype=np.float32)
    except (TypeError, ValueError):
        raise ValueError("Os pixels devem ser numéricos.") from None
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Informe pixels finitos em uma matriz não vazia.")
    if values.min() < 0 or values.max() > 255:
        raise ValueError("As intensidades originais devem estar entre 0 e 255.")
    return values / np.float32(255.0)


def load_mnist_csv(
    path: str | Path, *, max_samples: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Lê CSV sem cabeçalho: rótulo seguido de 784 pixels.

    max_samples limita as primeiras linhas apenas para experimentos rápidos.
    A leitura com header=None preserva a primeira imagem do arquivo.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {path}. Consulte data/README.md."
        )
    if max_samples is not None and (
        type(max_samples) is not int or max_samples <= 0
    ):
        raise ValueError("max_samples deve ser um inteiro positivo ou None.")
    try:
        frame = pd.read_csv(path, header=None, nrows=max_samples)
    except pd.errors.EmptyDataError:
        raise ValueError("O CSV MNIST está vazio.") from None
    if frame.empty or frame.shape[1] != MNIST_INPUT_SIZE + 1:
        raise ValueError("O CSV MNIST deve ter 785 colunas: rótulo e 784 pixels.")
    try:
        values = frame.to_numpy(dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError("O CSV MNIST deve conter números e não ter cabeçalho.") from None
    if not np.isfinite(values).all():
        raise ValueError("O CSV MNIST contém valores ausentes ou não finitos.")
    labels = values[:, 0]
    if (
        not np.equal(labels, np.floor(labels)).all()
        or labels.min() < 0
        or labels.max() >= MNIST_NUM_CLASSES
    ):
        raise ValueError("Os rótulos MNIST devem ser inteiros entre 0 e 9.")
    return normalize_pixels(values[:, 1:]), labels.astype(np.int64)


def load_mnist_data(
    data_dir: str | Path,
    *,
    validation_size: float = 0.15,
    random_state: int = 42,
    max_train_samples: int | None = None,
) -> DataSplits:
    """Retira a validação do treino e mantém o CSV de teste independente."""
    if not 0 < validation_size < 1:
        raise ValueError("validation_size deve estar entre 0 e 1.")
    root = Path(data_dir)
    X, y = load_mnist_csv(root / "mnist_train_small.csv", max_samples=max_train_samples)
    X_test, y_test = load_mnist_csv(root / "mnist_test.csv")
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=validation_size, stratify=y, random_state=random_state
    )
    return DataSplits(X_train, X_val, X_test, y_train, y_val, y_test)
